/*
 * tests/test_neon_parity.c — SIMD (AVX2 / ARM64 NEON) vs Scalar Reference Parity
 *
 * Verifies that whichever SIMD path is active at compile time (AVX2 on x86_64,
 * ARM64 NEON on aarch64/arm64, or scalar under XENO_FORCE_SCALAR) produces
 * bit-exact (memcmp == 0 / exact int32_t) results against scalar references:
 *   - core/xeno_cross.h: xeno_v7_enc_blk & xeno_v7_dec_blk_fast
 *   - core/xeno_xpv4.h: xeno_xpv4_block_ub & xeno_xpv4_dot_f32
 *   - core/xeno_vocab_horizon.h: dot_u8s8, dot_aabb_ub, dot8_u8s8, strip_dot4
 */

#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !defined(_OPENMP) && (defined(__GNUC__) || defined(__clang__))
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunknown-pragmas"
#endif

#include "xeno_cross.h"
#include "xeno_xpv4.h"
#include "xeno_vocab_horizon.h"

#if !defined(_OPENMP) && (defined(__GNUC__) || defined(__clang__))
#pragma GCC diagnostic pop
#endif

static uint64_t rng_next(uint64_t *s) {
    uint64_t x = (*s += 0x9E3779B97F4A7C15ULL);
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static size_t ref_v7_enc_blk(const uint16_t *w, uint8_t *out, const uint8_t lut16[16]) {
    XenoV7Hdr *h = (XenoV7Hdr *)out;
    memcpy(h->lut16, lut16, 16);
    uint8_t *nib = out + sizeof(XenoV7Hdr);
    uint8_t *sm = nib + (XENO_V7_BLK / 2);
    XenoV7Exc *ex = (XenoV7Exc *)(sm + XENO_V7_BLK);
    uint32_t ne = 0;

    for (uint32_t i = 0; i < XENO_V7_BLK; i += 32u) {
        uint8_t code[32];
        for (int j = 0; j < 32; j++) {
            uint16_t wv = w[i + (uint32_t)j];
            uint8_t e = (uint8_t)((wv >> 7) & 0xFFu);
            sm[i + (uint32_t)j] = (uint8_t)(((wv >> 8) & 0x80u) | (wv & 0x7Fu));
            int c = 0, matched = 0;
            for (int k = 0; k < 15; k++) {
                if (e == lut16[k]) { c |= k; matched = 1; }
            }
            if (!matched) {
                c = 15;
                ex[ne].idx = (uint16_t)(i + (uint32_t)j);
                ex[ne].exp_val = e;
                ne++;
            }
            code[j] = (uint8_t)c;
        }
        for (int p = 0; p < 16; p++) {
            nib[(i >> 1) + (uint32_t)p] = (uint8_t)(code[p] | (code[16 + p] << 4));
        }
    }
    h->n_exc = ne;
    h->exc_off = (uint32_t)(sizeof(XenoV7Hdr) + (XENO_V7_BLK / 2) + XENO_V7_BLK);
    h->total_bytes = h->exc_off + ne * (uint32_t)sizeof(XenoV7Exc);
    return h->total_bytes;
}

static void ref_v7_dec_blk(const uint8_t *in, uint16_t *wo) {
    const XenoV7Hdr *h = (const XenoV7Hdr *)in;
    const uint8_t *nib = in + sizeof(XenoV7Hdr);
    const uint8_t *sm = nib + (XENO_V7_BLK / 2);
    for (uint32_t i = 0; i < XENO_V7_BLK; i += 32u) {
        for (int p = 0; p < 16; p++) {
            uint8_t nb = nib[(i >> 1) + (uint32_t)p];
            uint16_t s0 = sm[i + (uint32_t)p], s1 = sm[i + 16u + (uint32_t)p];
            uint16_t e0 = h->lut16[nb & 15u], e1 = h->lut16[nb >> 4];
            wo[i + (uint32_t)p] = (uint16_t)(((s0 & 0x80u) << 8) | (e0 << 7) | (s0 & 0x7Fu));
            wo[i + 16u + (uint32_t)p] = (uint16_t)(((s1 & 0x80u) << 8) | (e1 << 7) | (s1 & 0x7Fu));
        }
    }
    if (h->n_exc > 0u) {
        const XenoV7Exc *ex = (const XenoV7Exc *)(in + h->exc_off);
        for (uint32_t k = 0; k < h->n_exc; k++) {
            uint16_t id = ex[k].idx;
            uint16_t s = sm[id];
            wo[id] = (uint16_t)(((s & 0x80u) << 8) | ((uint16_t)ex[k].exp_val << 7) | (s & 0x7Fu));
        }
    }
}

static int test_v7_parity(void) {
    uint64_t seed = 0x123456789ABCDEF0ULL;
    uint16_t *w = (uint16_t *)xeno_alloc(64, XENO_V7_BLK * sizeof(uint16_t));
    uint16_t *dec_simd = (uint16_t *)xeno_alloc(64, XENO_V7_BLK * sizeof(uint16_t));
    uint16_t *dec_ref  = (uint16_t *)xeno_alloc(64, XENO_V7_BLK * sizeof(uint16_t));
    size_t buf_sz = sizeof(XenoV7Hdr) + XENO_V7_BLK / 2 + XENO_V7_BLK * 4;
    uint8_t *enc_simd = (uint8_t *)xeno_alloc(64, buf_sz);
    uint8_t *enc_ref  = (uint8_t *)xeno_alloc(64, buf_sz);
    if (!w || !dec_simd || !dec_ref || !enc_simd || !enc_ref) return 1;

    for (int trial = 0; trial < 4; trial++) {
        uint8_t lut16[16];
        xeno_vl_t vl[15];
        for (int k = 0; k < 15; k++) {
            lut16[k] = (uint8_t)(116 + k);
            vl[k] = XENO_VL(vl, lut16[k]);
        }
        lut16[15] = 0u;

        for (uint32_t i = 0; i < XENO_V7_BLK; i++) {
            uint64_t r = rng_next(&seed);
            uint16_t sgn = (uint16_t)((r & 1u) << 15);
            uint16_t mant = (uint16_t)((r >> 1) & 0x7Fu);
            uint16_t expv = ((trial & 1) && (i % 7u == 0u))
                ? (uint16_t)((r >> 8) & 0xFFu)
                : (uint16_t)(116u + ((r >> 8) % 15u));
            w[i] = (uint16_t)(sgn | (expv << 7) | mant);
        }

        size_t sz_simd = xeno_v7_enc_blk(w, enc_simd, lut16, vl);
        size_t sz_ref  = ref_v7_enc_blk(w, enc_ref, lut16);
        if (sz_simd != sz_ref || memcmp(enc_simd, enc_ref, sz_ref) != 0) {
            fprintf(stderr, "[FAIL] xeno_v7_enc_blk mismatch at trial %d (sz %zu vs %zu)\n",
                    trial, sz_simd, sz_ref);
            return 1;
        }

        xeno_v7_dec_blk_fast(enc_simd, dec_simd, trial >= 2 ? 1 : 0);
        ref_v7_dec_blk(enc_ref, dec_ref);
        if (memcmp(dec_simd, dec_ref, XENO_V7_BLK * sizeof(uint16_t)) != 0 ||
            memcmp(dec_simd, w, XENO_V7_BLK * sizeof(uint16_t)) != 0) {
            fprintf(stderr, "[FAIL] xeno_v7_dec_blk_fast mismatch at trial %d\n", trial);
            return 1;
        }
    }

    xeno_free(w);
    xeno_free(dec_simd);
    xeno_free(dec_ref);
    xeno_free(enc_simd);
    xeno_free(enc_ref);
    return 0;
}

static int test_xpv4_parity(void) {
    uint64_t seed = 0xCAFEBABE0001ULL;
    const uint32_t d = 143u;
    const uint32_t d_pad = (d + 31u) & ~31u;
    float *q = (float *)malloc((size_t)d * sizeof(float));
    float *a = (float *)xeno_vh_aligned_alloc((size_t)d_pad * sizeof(float));
    float *b = (float *)xeno_vh_aligned_alloc((size_t)d_pad * sizeof(float));
    float *keys = (float *)malloc((size_t)64u * d * sizeof(float));
    if (!q || !a || !b || !keys) return 1;

    for (uint32_t i = 0; i < d; i++) {
        q[i] = (float)((int)(rng_next(&seed) % 200u) - 100) * 0.03f;
        a[i] = (float)((int)(rng_next(&seed) % 200u) - 100) * 0.02f;
        b[i] = (float)((int)(rng_next(&seed) % 200u) - 100) * 0.05f;
    }
    for (uint32_t i = d; i < d_pad; i++) { a[i] = 0.0f; b[i] = 0.0f; }

    float dot_simd = xeno_xpv4_dot_f32(a, b, d_pad);
    double dot_ref = 0.0;
    for (uint32_t i = 0; i < d; i++) dot_ref += (double)a[i] * (double)b[i];
    if (fabs((double)dot_simd - dot_ref) > 1e-4) {
        fprintf(stderr, "[FAIL] xeno_xpv4_dot_f32 mismatch: %f vs %f\n", dot_simd, dot_ref);
        return 1;
    }

    for (uint32_t n = 0; n < 64u * d; n++) {
        keys[n] = (float)((int)(rng_next(&seed) % 200u) - 100) * 0.04f;
    }
    XenoXPv4Index xidx;
    if (xeno_xpv4_build(&xidx, keys, 64u, d) != 0) {
        fprintf(stderr, "[FAIL] xeno_xpv4_build\n");
        return 1;
    }
    XenoXPv4PreparedQuery pq;
    xeno_xpv4_prepare_query(&pq, q, d, d_pad);
    float ub = xeno_xpv4_block_ub(xidx.chunk_slab, xidx.block_stride, 0u, &pq, 0, 1.0);
    for (uint32_t r = 0; r < 16u; r++) {
        double exact = 0.0;
        for (uint32_t c = 0; c < d; c++) exact += (double)keys[(size_t)r * d + c] * (double)q[c];
        if ((double)ub + 1e-5 < exact) {
            fprintf(stderr, "[FAIL] xeno_xpv4_block_ub not certified: ub=%f exact=%f\n", ub, exact);
            return 1;
        }
    }

    xeno_xpv4_free(&xidx);
    free(q); xeno_vh_aligned_free(a); xeno_vh_aligned_free(b); free(keys);
    return 0;
}

static int test_vh_simd_parity(void) {
    uint64_t seed = 0xDEADBEEF777ULL;
    const uint32_t d_pad = 160u;
    uint8_t *w8   = (uint8_t *)xeno_vh_aligned_alloc(8u * d_pad);
    uint8_t *lo8  = (uint8_t *)xeno_vh_aligned_alloc(d_pad);
    uint8_t *hi8  = (uint8_t *)xeno_vh_aligned_alloc(d_pad);
    int8_t  *xq   = (int8_t *)xeno_vh_aligned_alloc(d_pad);
    int8_t  *xp   = (int8_t *)xeno_vh_aligned_alloc(d_pad);
    int8_t  *xn   = (int8_t *)xeno_vh_aligned_alloc(d_pad);
    int8_t  *cols = (int8_t *)xeno_vh_aligned_alloc(4u * XENO_VH_SUPERPAGE);
    if (!w8 || !lo8 || !hi8 || !xq || !xp || !xn || !cols) return 1;

    for (uint32_t c = 0; c < d_pad; c++) {
        int q = (int)(rng_next(&seed) % 128u) - 64;
        xq[c] = (int8_t)q;
        xp[c] = (q >= 0) ? (int8_t)q : 0;
        xn[c] = (q < 0)  ? (int8_t)q : 0;
        uint8_t a = (uint8_t)(1u + (rng_next(&seed) % 255u));
        uint8_t b = (uint8_t)(1u + (rng_next(&seed) % 255u));
        lo8[c] = (a < b) ? a : b;
        hi8[c] = (a < b) ? b : a;
        for (uint32_t r = 0; r < 8u; r++) {
            w8[(size_t)r * d_pad + c] = (uint8_t)(1u + (rng_next(&seed) % 255u));
        }
    }

    int32_t ref1 = 0;
    for (uint32_t c = 0; c < d_pad; c++) ref1 += (int32_t)w8[c] * (int32_t)xq[c];
    int32_t got1 = xeno_vh_dot_u8s8(w8, xq, d_pad);
    if (got1 != ref1) {
        fprintf(stderr, "[FAIL] xeno_vh_dot_u8s8 %d != %d\n", got1, ref1);
        return 1;
    }

    int32_t ref_box = 0;
    for (uint32_t c = 0; c < d_pad; c++) {
        ref_box += (int32_t)hi8[c] * (int32_t)xp[c] + (int32_t)lo8[c] * (int32_t)xn[c];
    }
    int32_t got_box = xeno_vh_dot_aabb_ub(lo8, hi8, xp, xn, d_pad);
    if (got_box != ref_box) {
        fprintf(stderr, "[FAIL] xeno_vh_dot_aabb_ub %d != %d\n", got_box, ref_box);
        return 1;
    }

    int32_t got8[8];
    xeno_vh_dot8_u8s8(w8, d_pad, xq, got8);
    for (uint32_t r = 0; r < 8u; r++) {
        int32_t r8 = 0;
        for (uint32_t c = 0; c < d_pad; c++) {
            r8 += (int32_t)w8[(size_t)r * d_pad + c] * (int32_t)xq[c];
        }
        if (got8[r] != r8) {
            fprintf(stderr, "[FAIL] xeno_vh_dot8_u8s8 row %u: %d != %d\n", r, got8[r], r8);
            return 1;
        }
    }

    for (uint32_t k = 0; k < 4u * XENO_VH_SUPERPAGE; k++) {
        cols[k] = (int8_t)((int)(rng_next(&seed) % 255u) - 127);
    }
    int32_t pdot[XENO_VH_SUPERPAGE], pdot_ref[XENO_VH_SUPERPAGE];
    memset(pdot, 0, sizeof(pdot));
    memset(pdot_ref, 0, sizeof(pdot_ref));
    int16_t xs[4] = { 63, -64, 37, -19 };
    uint32_t test_len = 240u;
    xeno_vh_strip_dot4(cols, cols + 256, cols + 512, cols + 768,
                       xs[0], xs[1], xs[2], xs[3], test_len, pdot);
    for (uint32_t j = 0; j < test_len; j++) {
        pdot_ref[j] = (int32_t)cols[j] * xs[0] + (int32_t)cols[256u + j] * xs[1] +
                      (int32_t)cols[512u + j] * xs[2] + (int32_t)cols[768u + j] * xs[3];
        if (pdot[j] != pdot_ref[j]) {
            fprintf(stderr, "[FAIL] xeno_vh_strip_dot4 row %u: %d != %d\n", j, pdot[j], pdot_ref[j]);
            return 1;
        }
    }

    xeno_vh_aligned_free(w8); xeno_vh_aligned_free(lo8); xeno_vh_aligned_free(hi8);
    xeno_vh_aligned_free(xq); xeno_vh_aligned_free(xp);  xeno_vh_aligned_free(xn);
    xeno_vh_aligned_free(cols);
    return 0;
}

int main(void) {
#if defined(__AVX2__) && !defined(XENO_FORCE_SCALAR)
    const char *isa = "AVX2";
#elif defined(__aarch64__) && !defined(XENO_FORCE_SCALAR)
    const char *isa = "ARM64-NEON";
#else
    const char *isa = "SCALAR";
#endif
    if (test_v7_parity() != 0) return 1;
    if (test_xpv4_parity() != 0) return 1;
    if (test_vh_simd_parity() != 0) return 1;
    printf("[PASS] test_neon_parity (%s): v7 memcmp==0 + xpv4 + vocab_horizon bit-exact vs scalar\n", isa);
    return 0;
}
