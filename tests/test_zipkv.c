/* Standalone C99 verification suite for core/xeno_zipkv.h (FTLC / GCC / Clang / ASan safe). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "xeno_zipkv.h"

static uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static uint16_t make_bf16(uint16_t sign, uint16_t exp, uint16_t mant) {
    return (uint16_t)(((sign & 1u) << 15) | ((exp & 0xFFu) << 7) | (mant & 0x7Fu));
}

static int test_splitzip_bf16(void) {
    uint32_t rng = 0x12345678u;
    const size_t n = 4097u; /* odd length */
    uint16_t *in = (uint16_t *)malloc(n * sizeof(uint16_t));
    uint16_t *out = (uint16_t *)malloc(n * sizeof(uint16_t));
    uint8_t *codes = (uint8_t *)malloc((n + 1u) / 2u);
    uint8_t *sm = (uint8_t *)malloc(n);
    uint32_t *esc_pos = (uint32_t *)malloc(n * sizeof(uint32_t));
    uint8_t *esc_exp = (uint8_t *)malloc(n);
    if (!in || !out || !codes || !sm || !esc_pos || !esc_exp) return 1;

    /* LLM-like skewed exponent distribution with rare outliers, zeros, NaN, Inf, subnormals */
    const uint16_t hot[6] = {122u, 123u, 124u, 125u, 126u, 127u};
    for (size_t i = 0u; i < n; ++i) {
        uint32_t r = xorshift32(&rng);
        uint16_t e = (r % 200u == 0u) ? (uint16_t)(r & 0xFFu) : hot[r % 6u];
        in[i] = make_bf16((uint16_t)(r >> 31), e, (uint16_t)((r >> 8) & 0x7Fu));
    }
    in[0] = 0x0000u; /* +0 */
    in[1] = 0x8000u; /* -0 */
    in[2] = 0x7F80u; /* +Inf */
    in[3] = 0xFF80u; /* -Inf */
    in[4] = 0x7FC1u; /* NaN with payload */
    in[5] = 0x0005u; /* subnormal */

    XenoSplitZipBf16Codebook cb;
    xeno_splitzip_bf16_calibrate(in, n, &cb);
    size_t esc = 0u;
    if (xeno_splitzip_bf16_encode(in, n, &cb, codes, sm, esc_pos, esc_exp, n, &esc) != 0) return 1;
    if (xeno_splitzip_bf16_decode(codes, sm, esc_pos, esc_exp, esc, &cb, n, out) != 0) return 1;
    if (memcmp(in, out, n * sizeof(uint16_t)) != 0) {
        fprintf(stderr, "FAIL: SplitZip BF16 memcmp mismatch\n");
        return 1;
    }
    double ratio = (double)((n + 1u) / 2u + n + esc * 5u) / (double)(n * 2u);
    printf("[SplitZip-BF16] n=%zu esc=%zu ratio=%.4f memcmp=0\n", n, esc, ratio);
    free(in); free(out); free(codes); free(sm); free(esc_pos); free(esc_exp);
    return (ratio < 0.78) ? 0 : 1;
}

static int test_splitzip_fp8(void) {
    uint32_t rng = 0x9E3779B9u;
    const size_t n = 4099u;
    uint8_t *in = (uint8_t *)malloc(n);
    uint8_t *out = (uint8_t *)malloc(n);
    uint8_t *dense = (uint8_t *)malloc(n);
    uint32_t *esc_pos = (uint32_t *)malloc(n * sizeof(uint32_t));
    uint8_t *esc_raw = (uint8_t *)malloc(n);
    if (!in || !out || !dense || !esc_pos || !esc_raw) return 1;

    /* Exhaustive check of all 256 byte values on both E5M2 and E4M3 */
    for (uint32_t fmt = 0u; fmt <= 1u; ++fmt) {
        for (size_t i = 0u; i < 256u; ++i) in[i] = (uint8_t)i;
        XenoSplitZipFp8Codebook cb;
        xeno_splitzip_fp8_calibrate(in, 256u, fmt, &cb);
        size_t esc = 0u;
        if (xeno_splitzip_fp8_encode(in, 256u, &cb, dense, esc_pos, esc_raw, 256u, &esc) != 0) return 1;
        if (xeno_splitzip_fp8_decode(dense, esc_pos, esc_raw, esc, &cb, 256u, out) != 0) return 1;
        if (memcmp(in, out, 256u) != 0) {
            fprintf(stderr, "FAIL: SplitZip FP8 fmt=%u exhaustive mismatch\n", fmt);
            return 1;
        }

        /* Skewed activations ratio check */
        for (size_t i = 0u; i < n; ++i) {
            uint32_t r = xorshift32(&rng);
            uint8_t e = (r % 100u == 0u) ? (uint8_t)(r & (fmt == XENO_FP8_E5M2 ? 0x1Fu : 0x0Fu))
                                         : (uint8_t)(12u + (r % 4u));
            uint8_t sm = (uint8_t)(r & (fmt == XENO_FP8_E5M2 ? 0x07u : 0x0Fu));
            in[i] = xeno_fp8_pack_raw(e, sm, fmt);
        }
        xeno_splitzip_fp8_calibrate(in, n, fmt, &cb);
        if (xeno_splitzip_fp8_encode(in, n, &cb, dense, esc_pos, esc_raw, n, &esc) != 0) return 1;
        if (xeno_splitzip_fp8_decode(dense, esc_pos, esc_raw, esc, &cb, n, out) != 0) return 1;
        if (memcmp(in, out, n) != 0) return 1;
        size_t db = xeno_zipkv_packed_bytes(n, xeno_fp8_dense_bits(fmt));
        double ratio = (double)(db + esc * 5u) / (double)n;
        printf("[SplitZip-FP8-%s] n=%zu esc=%zu ratio=%.4f memcmp=0\n",
               fmt == XENO_FP8_E5M2 ? "E5M2" : "E4M3", n, esc, ratio);
        if (ratio >= 0.95) return 1;
    }

    free(in); free(out); free(dense); free(esc_pos); free(esc_raw);
    return 0;
}

static int test_adacode_bf16(void) {
    uint32_t rng = 0xCAFEBABEu;
    const size_t n = 4096u;
    uint16_t *in = (uint16_t *)malloc(n * sizeof(uint16_t));
    uint16_t *out = (uint16_t *)malloc(n * sizeof(uint16_t));
    uint8_t *codes = (uint8_t *)malloc(n);
    uint8_t *sm = (uint8_t *)malloc(n);
    uint32_t *esc_pos = (uint32_t *)malloc(n * sizeof(uint32_t));
    uint8_t *esc_exp = (uint8_t *)malloc(n);
    if (!in || !out || !codes || !sm || !esc_pos || !esc_exp) return 1;

    /* Tight exponent band (3 values -> k=2 beats fixed k=4!) */
    for (size_t i = 0u; i < n; ++i) {
        uint32_t r = xorshift32(&rng);
        in[i] = make_bf16((uint16_t)(r >> 31), (uint16_t)(124u + (r % 3u)), (uint16_t)((r >> 4) & 0x7Fu));
    }
    XenoAdaCodePlan plan;
    xeno_adacode_bf16_select_plan(in, n, &plan);
    size_t esc = 0u;
    if (xeno_adacode_bf16_encode(in, n, &plan, codes, sm, esc_pos, esc_exp, n, &esc) != 0) return 1;
    if (xeno_adacode_bf16_decode(codes, sm, esc_pos, esc_exp, esc, &plan, n, out) != 0) return 1;
    if (memcmp(in, out, n * sizeof(uint16_t)) != 0) {
        fprintf(stderr, "FAIL: AdaCode tight memcmp mismatch\n");
        return 1;
    }
    double ratio = (double)(xeno_zipkv_packed_bytes(n, plan.k_bits) + n + esc * 5u) / (double)(n * 2u);
    printf("[AdaCode-tight] k=%u base=%u esc=%zu ratio=%.4f memcmp=0\n",
           plan.k_bits, plan.e_base, esc, ratio);
    if (plan.k_bits != 2u || esc != plan.escape_count || ratio >= 0.65) return 1;

    /* Random uniform exponents (stress escapes) */
    for (size_t i = 0u; i < n; ++i) {
        uint32_t r = xorshift32(&rng);
        in[i] = (uint16_t)(r & 0xFFFFu);
    }
    xeno_adacode_bf16_select_plan(in, n, &plan);
    if (xeno_adacode_bf16_encode(in, n, &plan, codes, sm, esc_pos, esc_exp, n, &esc) != 0) return 1;
    if (xeno_adacode_bf16_decode(codes, sm, esc_pos, esc_exp, esc, &plan, n, out) != 0) return 1;
    if (memcmp(in, out, n * sizeof(uint16_t)) != 0 || esc != plan.escape_count) {
        fprintf(stderr, "FAIL: AdaCode random memcmp/escape mismatch\n");
        return 1;
    }
    printf("[AdaCode-rand ] k=%u base=%u esc=%zu memcmp=0\n", plan.k_bits, plan.e_base, esc);

    free(in); free(out); free(codes); free(sm); free(esc_pos); free(esc_exp);
    return 0;
}

static int test_zipslab_elastic_borrowing(void) {
    XenoZipSlabPool pool;
    const uint32_t raw_pg = 4096u;
    const uint32_t compact_pg = 3276u; /* 80% */
    const uint32_t slab_bytes = 32768u;
    if (xeno_zipslab_init(&pool, 2u, raw_pg, compact_pg, 1u, 1u, 2u, 1u, slab_bytes) != 0) return 1;

    /* Fill layer 0 private compact slab (10 slots) + borrow 1 shared compact slab */
    XenoZipSlabHandle handles[16];
    for (int i = 0; i < 12; ++i) {
        if (xeno_zipslab_alloc_page(&pool, 0u, 3072u, &handles[i]) != 0) return 1;
    }
    if (!handles[10].borrowed || handles[10].slab_class != XENO_SLAB_COMPACT) return 1;

    /* Full page goes to full slab */
    XenoZipSlabHandle full_h;
    if (xeno_zipslab_alloc_page(&pool, 1u, 3900u, &full_h) != 0) return 1;
    if (full_h.slab_class != XENO_SLAB_FULL) return 1;

    XenoZipSlabStats st;
    xeno_zipslab_stats(&pool, &st);
    printf("[ZipSlab] live=%llu compact=%llu full=%llu borrowed=%u ext_frag=%llu cap_gain=%.3fx\n",
           (unsigned long long)st.live_pages,
           (unsigned long long)st.compact_pages,
           (unsigned long long)st.full_pages,
           st.borrowed_slabs,
           (unsigned long long)st.external_frag_bytes,
           st.capacity_gain);
    if (st.borrowed_slabs != 1u || st.external_frag_bytes != 0u || st.capacity_gain < 1.20) {
        xeno_zipslab_free(&pool);
        return 1;
    }

    /* Free borrowed pages -> borrowed slab returns to shared pool (0 borrowed) */
    if (xeno_zipslab_free_page(&pool, &handles[10]) != 0) return 1;
    if (xeno_zipslab_free_page(&pool, &handles[11]) != 0) return 1;
    xeno_zipslab_stats(&pool, &st);
    if (st.borrowed_slabs != 0u) {
        xeno_zipslab_free(&pool);
        return 1;
    }
    xeno_zipslab_free(&pool);
    return 0;
}

static int test_fused_nibble12_attention(void) {
    uint32_t rng = 0xDEADBEEFu;
    const uint32_t n_pages = 3u;
    const uint32_t pg_tok = 16u;
    const uint32_t d = 64u;
    const size_t total_tok = (size_t)n_pages * (size_t)pg_tok;
    const size_t pg_elems = (size_t)pg_tok * (size_t)d;

    float *q = (float *)malloc(d * sizeof(float));
    float *out_fused = (float *)malloc(d * sizeof(float));
    float *out_ref = (float *)malloc(d * sizeof(float));
    uint16_t *k_all = (uint16_t *)malloc(total_tok * d * sizeof(uint16_t));
    uint16_t *v_all = (uint16_t *)malloc(total_tok * d * sizeof(uint16_t));
    float *scores = (float *)malloc(total_tok * sizeof(float));
    if (!q || !out_fused || !out_ref || !k_all || !v_all || !scores) return 1;

    const uint16_t hot[6] = {123u, 124u, 125u, 126u, 127u, 128u};
    for (uint32_t j = 0u; j < d; ++j) {
        q[j] = ((float)(xorshift32(&rng) & 0xFFFFu) / 32768.0f) - 1.0f;
    }
    for (size_t i = 0u; i < total_tok * d; ++i) {
        uint32_t r1 = xorshift32(&rng);
        uint32_t r2 = xorshift32(&rng);
        /* Inject rare outlier exponents to verify escape handling inside fused attention */
        uint16_t ek = (r1 % 150u == 0u) ? 129u : hot[r1 % 6u];
        uint16_t ev = (r2 % 150u == 0u) ? 129u : hot[r2 % 6u];
        k_all[i] = make_bf16((uint16_t)(r1 >> 31), ek, (uint16_t)((r1 >> 8) & 0x7Fu));
        v_all[i] = make_bf16((uint16_t)(r2 >> 31), ev, (uint16_t)((r2 >> 8) & 0x7Fu));
    }

    XenoSplitZipBf16Codebook k_cb, v_cb;
    xeno_splitzip_bf16_calibrate(k_all, total_tok * d, &k_cb);
    xeno_splitzip_bf16_calibrate(v_all, total_tok * d, &v_cb);

    uint8_t *kc[3], *ks[3], *ke[3], *vc[3], *vs[3], *ve[3];
    uint32_t *kp[3], *vp[3];
    XenoZipKvPageView views[3];
    for (uint32_t p = 0u; p < n_pages; ++p) {
        kc[p] = (uint8_t *)malloc((pg_elems + 1u) / 2u);
        ks[p] = (uint8_t *)malloc(pg_elems);
        kp[p] = (uint32_t *)malloc(pg_elems * sizeof(uint32_t));
        ke[p] = (uint8_t *)malloc(pg_elems);
        vc[p] = (uint8_t *)malloc((pg_elems + 1u) / 2u);
        vs[p] = (uint8_t *)malloc(pg_elems);
        vp[p] = (uint32_t *)malloc(pg_elems * sizeof(uint32_t));
        ve[p] = (uint8_t *)malloc(pg_elems);
        size_t kesc = 0u, vesc = 0u;
        if (xeno_splitzip_bf16_encode(k_all + p * pg_elems, pg_elems, &k_cb, kc[p], ks[p], kp[p], ke[p], pg_elems, &kesc) != 0) return 1;
        if (xeno_splitzip_bf16_encode(v_all + p * pg_elems, pg_elems, &v_cb, vc[p], vs[p], vp[p], ve[p], pg_elems, &vesc) != 0) return 1;
        views[p].k_codes = kc[p]; views[p].k_sm = ks[p];
        views[p].k_esc_pos = kp[p]; views[p].k_esc_exp = ke[p]; views[p].k_esc_count = kesc;
        views[p].v_codes = vc[p]; views[p].v_sm = vs[p];
        views[p].v_esc_pos = vp[p]; views[p].v_esc_exp = ve[p]; views[p].v_esc_count = vesc;
        views[p].n_tokens = pg_tok;
    }

    float scale = 1.0f / sqrtf((float)d);
    if (xeno_zipkv_attend_nibble12_f32(q, views, n_pages, d, &k_cb, &v_cb, scale, out_fused) != 0) return 1;

    /* Exact FP32 reference over unpacked BF16 K/V */
    double max_s = -1e300;
    for (size_t t = 0u; t < total_tok; ++t) {
        double dot = 0.0;
        for (uint32_t j = 0u; j < d; ++j) dot += (double)q[j] * (double)xeno_zipkv_bf16_to_f32(k_all[t * d + j]);
        scores[t] = (float)(dot * (double)scale);
        if (scores[t] > max_s) max_s = scores[t];
    }
    double denom = 0.0;
    for (size_t t = 0u; t < total_tok; ++t) denom += exp((double)scores[t] - max_s);
    for (uint32_t j = 0u; j < d; ++j) {
        double acc = 0.0;
        for (size_t t = 0u; t < total_tok; ++t) {
            double w = exp((double)scores[t] - max_s) / denom;
            acc += w * (double)xeno_zipkv_bf16_to_f32(v_all[t * d + j]);
        }
        out_ref[j] = (float)acc;
    }

    double max_err = 0.0;
    for (uint32_t j = 0u; j < d; ++j) {
        double e = fabs((double)out_fused[j] - (double)out_ref[j]);
        if (e > max_err) max_err = e;
    }
    printf("[ZipKV-Attend] pages=%u tokens=%zu d=%u max_abs_err=%.3e\n", n_pages, total_tok, d, max_err);

    for (uint32_t p = 0u; p < n_pages; ++p) {
        free(kc[p]); free(ks[p]); free(kp[p]); free(ke[p]);
        free(vc[p]); free(vs[p]); free(vp[p]); free(ve[p]);
    }
    free(q); free(out_fused); free(out_ref); free(k_all); free(v_all); free(scores);
    return (max_err < 1e-5) ? 0 : 1;
}

static int test_splitzip_sizes_edge(void) {
    const size_t sizes[10] = {0u, 1u, 15u, 16u, 31u, 32u, 33u, 63u, 64u, 4097u};
    uint32_t rng = 0x51A71234u;
    for (int s = 0; s < 10; ++s) {
        size_t n = sizes[s];
        size_t alloc_n = (n == 0u) ? 1u : n;
        uint16_t *in = (uint16_t *)malloc(alloc_n * sizeof(uint16_t));
        uint16_t *out = (uint16_t *)malloc(alloc_n * sizeof(uint16_t));
        uint8_t *codes = (uint8_t *)malloc((alloc_n + 1u) / 2u);
        uint8_t *sm = (uint8_t *)malloc(alloc_n);
        uint32_t *esc_pos = (uint32_t *)malloc(alloc_n * sizeof(uint32_t));
        uint8_t *esc_exp = (uint8_t *)malloc(alloc_n);
        if (!in || !out || !codes || !sm || !esc_pos || !esc_exp) return 1;
        for (size_t i = 0u; i < n; ++i) {
            uint32_t r = xorshift32(&rng);
            uint16_t e = (r % 25u == 0u) ? (uint16_t)(r & 0xFFu) : (uint16_t)(122u + (r % 6u));
            in[i] = make_bf16((uint16_t)(r >> 31), e, (uint16_t)((r >> 8) & 0x7Fu));
        }
        if (n >= 4u) {
            in[0] = 0x0000u;
            in[1] = 0x8000u;
            in[2] = 0x7FC7u; /* NaN payload */
            in[3] = 0xFF80u; /* -Inf */
        }
        XenoSplitZipBf16Codebook cb;
        xeno_splitzip_bf16_calibrate(in, n, &cb);
        size_t esc = 0u;
        if (xeno_splitzip_bf16_encode(in, n, &cb, codes, sm, esc_pos, esc_exp, alloc_n, &esc) != 0) return 1;
        if (n > 0u) memset(out, 0xA5, n * sizeof(uint16_t));
        if (xeno_splitzip_bf16_decode(codes, sm, esc_pos, esc_exp, esc, &cb, n, out) != 0) return 1;
        if (n > 0u && memcmp(in, out, n * sizeof(uint16_t)) != 0) {
            fprintf(stderr, "FAIL: SplitZip edge size=%zu memcmp mismatch\n", n);
            free(in); free(out); free(codes); free(sm); free(esc_pos); free(esc_exp);
            return 1;
        }
        free(in); free(out); free(codes); free(sm); free(esc_pos); free(esc_exp);
    }
    printf("[SplitZip-Edge] 10 sizes (0..4097) memcmp=0\n");
    return 0;
}

static int test_bnb_certified_compressed_attention(void) {
    uint32_t rng = 0xBADC0FFEu;
    const uint32_t n_pages = 64u;
    const uint32_t pg_tok = 16u;
    const uint32_t d = 70u; /* non-multiple of 16 exercises AVX2 + scalar tail */
    const size_t total_tok = (size_t)n_pages * (size_t)pg_tok;
    const size_t pg_elems = (size_t)pg_tok * (size_t)d;

    float *q = (float *)malloc(d * sizeof(float));
    float *out_bnb = (float *)malloc(d * sizeof(float));
    float *out_ref = (float *)malloc(d * sizeof(float));
    uint16_t *k_all = (uint16_t *)malloc(total_tok * d * sizeof(uint16_t));
    uint16_t *v_all = (uint16_t *)malloc(total_tok * d * sizeof(uint16_t));
    float *scores = (float *)malloc(total_tok * sizeof(float));
    int8_t *k_min_buf = (int8_t *)malloc((size_t)n_pages * d);
    int8_t *k_max_buf = (int8_t *)malloc((size_t)n_pages * d);
    XenoZipKvPageBox *boxes = (XenoZipKvPageBox *)malloc((size_t)n_pages * sizeof(XenoZipKvPageBox));
    XenoZipKvPageView *views = (XenoZipKvPageView *)malloc((size_t)n_pages * sizeof(XenoZipKvPageView));
    uint8_t **bufs = (uint8_t **)calloc((size_t)n_pages * 6u, sizeof(uint8_t *));
    uint32_t **pbufs = (uint32_t **)calloc((size_t)n_pages * 2u, sizeof(uint32_t *));
    if (!q || !out_bnb || !out_ref || !k_all || !v_all || !scores ||
        !k_min_buf || !k_max_buf || !boxes || !views || !bufs || !pbufs) return 1;

    for (uint32_t j = 0u; j < d; ++j) {
        q[j] = ((float)(xorshift32(&rng) & 0xFFFFu) / 32768.0f) - 1.0f;
    }
    /* Create strongly clustered keys: pages 0..3 align strongly with +q, rest oppose q. */
    for (uint32_t p = 0u; p < n_pages; ++p) {
        float dir = (p < 4u) ? 2.5f : -1.2f;
        for (uint32_t t = 0u; t < pg_tok; ++t) {
            for (uint32_t j = 0u; j < d; ++j) {
                float noise = (((float)(xorshift32(&rng) & 0xFFFFu) / 32768.0f) - 1.0f) * 0.15f;
                float kf = q[j] * dir + noise;
                float vf = (((float)(xorshift32(&rng) & 0xFFFFu) / 32768.0f) - 1.0f) * 0.8f;
                uint32_t ku, vu;
                memcpy(&ku, &kf, sizeof(ku));
                memcpy(&vu, &vf, sizeof(vu));
                k_all[((size_t)p * pg_tok + t) * d + j] = (uint16_t)(ku >> 16);
                v_all[((size_t)p * pg_tok + t) * d + j] = (uint16_t)(vu >> 16);
            }
        }
    }

    /* Inject one rare outlier escape in page 1 to verify escape fallback inside B&B */
    k_all[(1u * pg_tok + 3u) * d + 5u] = 0x3F80u; /* 1.0f */
    v_all[(2u * pg_tok + 7u) * d + 11u] = 0x4000u; /* 2.0f */

    XenoSplitZipBf16Codebook k_cb, v_cb;
    xeno_splitzip_bf16_calibrate(k_all, total_tok * d, &k_cb);
    xeno_splitzip_bf16_calibrate(v_all, total_tok * d, &v_cb);

    uint32_t box_violations = 0u;
    for (uint32_t p = 0u; p < n_pages; ++p) {
        size_t off = (size_t)p * pg_elems;
        if (xeno_zipkv_build_page_box_bf16(
                k_all + off, v_all + off, pg_tok, d,
                k_min_buf + (size_t)p * d, k_max_buf + (size_t)p * d, &boxes[p]
            ) != 0) return 1;
        /* Touch all box fields explicitly (FTLC -Werror=unused-field) */
        if (boxes[p].k_scale < 0.0f || boxes[p].v_max_abs < 0.0f ||
            boxes[p].k_min[0] > boxes[p].k_max[0]) return 1;

        double ub = xeno_zipkv_page_box_ub_f64(q, &boxes[p], d);
        for (uint32_t t = 0u; t < pg_tok; ++t) {
            double dot = 0.0;
            for (uint32_t j = 0u; j < d; ++j) {
                dot += (double)q[j] * (double)xeno_zipkv_bf16_to_f32(k_all[off + (size_t)t * d + j]);
            }
            if (dot > ub) box_violations++;
        }

        uint8_t *kc = (uint8_t *)malloc((pg_elems + 1u) / 2u);
        uint8_t *ks = (uint8_t *)malloc(pg_elems);
        uint32_t *kp = (uint32_t *)malloc(pg_elems * sizeof(uint32_t));
        uint8_t *ke = (uint8_t *)malloc(pg_elems);
        uint8_t *vc = (uint8_t *)malloc((pg_elems + 1u) / 2u);
        uint8_t *vs = (uint8_t *)malloc(pg_elems);
        uint32_t *vp = (uint32_t *)malloc(pg_elems * sizeof(uint32_t));
        uint8_t *ve = (uint8_t *)malloc(pg_elems);
        bufs[p * 6u + 0u] = kc; bufs[p * 6u + 1u] = ks; bufs[p * 6u + 2u] = ke;
        bufs[p * 6u + 3u] = vc; bufs[p * 6u + 4u] = vs; bufs[p * 6u + 5u] = ve;
        pbufs[p * 2u + 0u] = kp; pbufs[p * 2u + 1u] = vp;
        size_t kesc = 0u, vesc = 0u;
        if (xeno_splitzip_bf16_encode(k_all + off, pg_elems, &k_cb, kc, ks, kp, ke, pg_elems, &kesc) != 0) return 1;
        if (xeno_splitzip_bf16_encode(v_all + off, pg_elems, &v_cb, vc, vs, vp, ve, pg_elems, &vesc) != 0) return 1;
        views[p].k_codes = kc; views[p].k_sm = ks;
        views[p].k_esc_pos = kp; views[p].k_esc_exp = ke; views[p].k_esc_count = kesc;
        views[p].v_codes = vc; views[p].v_sm = vs;
        views[p].v_esc_pos = vp; views[p].v_esc_exp = ve; views[p].v_esc_count = vesc;
        views[p].n_tokens = pg_tok;
    }

    float scale = 1.0f / sqrtf((float)d);
    double max_s = -1e300;
    for (size_t t = 0u; t < total_tok; ++t) {
        double dot = 0.0;
        for (uint32_t j = 0u; j < d; ++j) dot += (double)q[j] * (double)xeno_zipkv_bf16_to_f32(k_all[t * d + j]);
        scores[t] = (float)(dot * (double)scale);
        if (scores[t] > max_s) max_s = scores[t];
    }
    double denom = 0.0;
    for (size_t t = 0u; t < total_tok; ++t) denom += exp((double)scores[t] - max_s);
    for (uint32_t j = 0u; j < d; ++j) {
        double acc = 0.0;
        for (size_t t = 0u; t < total_tok; ++t) {
            acc += (exp((double)scores[t] - max_s) / denom) * (double)xeno_zipkv_bf16_to_f32(v_all[t * d + j]);
        }
        out_ref[j] = (float)acc;
    }

    const float eps_list[3] = {0.0f, 1e-4f, 1e-3f};
    int ok = (box_violations == 0u);
    for (int ei = 0; ei < 3; ++ei) {
        XenoZipKvBnbStats st;
        if (xeno_zipkv_attend_bnb_nibble12_f32(
                q, views, boxes, n_pages, d, &k_cb, &v_cb, scale, eps_list[ei], out_bnb, &st
            ) != 0) return 1;
        double max_err = 0.0;
        for (uint32_t j = 0u; j < d; ++j) {
            double e = fabs((double)out_bnb[j] - (double)out_ref[j]);
            if (e > max_err) max_err = e;
        }
        printf("[ZipKV-B&B] eps=%.1e pages=%u dec=%u prune=%u tok_dec=%u tok_prune=%u err=%.3e cert_ub=%.3e mass_ub=%.3e box_viol=%u\n",
               (double)eps_list[ei], st.pages_total, st.pages_decoded, st.pages_pruned,
               st.tokens_decoded, st.tokens_pruned, max_err, st.certified_err_ub, st.pruned_mass_ub, box_violations);
        if (st.pages_decoded + st.pages_pruned != st.pages_total) ok = 0;
        if (st.tokens_decoded + st.tokens_pruned != (uint32_t)total_tok) ok = 0;
        if (eps_list[ei] == 0.0f) {
            if (st.pages_pruned != 0u || max_err >= 1e-5) ok = 0;
        } else {
            if (st.pages_pruned == 0u) ok = 0;
            if (st.certified_err_ub > (double)eps_list[ei]) ok = 0;
            if (max_err > st.certified_err_ub + 1e-5) ok = 0;
            if (st.pruned_mass_ub < 0.0 || st.pruned_mass_ub > 1.0) ok = 0;
        }
    }

    for (uint32_t p = 0u; p < n_pages; ++p) {
        for (uint32_t k = 0u; k < 6u; ++k) free(bufs[p * 6u + k]);
        free(pbufs[p * 2u + 0u]); free(pbufs[p * 2u + 1u]);
    }
    free(bufs); free(pbufs); free(views); free(boxes);
    free(k_min_buf); free(k_max_buf);
    free(q); free(out_bnb); free(out_ref); free(k_all); free(v_all); free(scores);
    return ok ? 0 : 1;
}

static int test_fragpack_bf16_and_attention(void) {
    const uint32_t T = 13u, D = 37u; /* Non-multiples of 8 exercise tail lane strips. */
    const size_t N = (size_t)T * (size_t)D;
    uint16_t *k_raw = (uint16_t *)malloc(N * sizeof(uint16_t));
    uint16_t *v_raw = (uint16_t *)malloc(N * sizeof(uint16_t));
    uint16_t *k_rt  = (uint16_t *)malloc(N * sizeof(uint16_t));
    uint16_t *v_rt  = (uint16_t *)malloc(N * sizeof(uint16_t));
    uint8_t *kc = (uint8_t *)malloc((N + 1u) >> 1);
    uint8_t *ks = (uint8_t *)malloc(N);
    uint32_t *kp = (uint32_t *)malloc(N * sizeof(uint32_t));
    uint8_t *ke = (uint8_t *)malloc(N);
    uint8_t *vc = (uint8_t *)malloc((N + 1u) >> 1);
    uint8_t *vs = (uint8_t *)malloc(N);
    uint32_t *vp = (uint32_t *)malloc(N * sizeof(uint32_t));
    uint8_t *ve = (uint8_t *)malloc(N);
    float *q = (float *)malloc((size_t)D * sizeof(float));
    float *out_fp = (float *)malloc((size_t)D * sizeof(float));
    float *out_ref = (float *)malloc((size_t)D * sizeof(float));
    double *scores = (double *)malloc((size_t)T * sizeof(double));
    if (!k_raw || !v_raw || !k_rt || !v_rt || !kc || !ks || !kp || !ke ||
        !vc || !vs || !vp || !ve || !q || !out_fp || !out_ref || !scores) {
        free(k_raw); free(v_raw); free(k_rt); free(v_rt);
        free(kc); free(ks); free(kp); free(ke);
        free(vc); free(vs); free(vp); free(ve);
        free(q); free(out_fp); free(out_ref); free(scores);
        return 1;
    }

    uint64_t rng = 0xF4A62027ULL;
    for (size_t i = 0u; i < N; ++i) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        uint8_t e = (uint8_t)(122u + (uint8_t)((rng >> 56) % 10u));
        uint16_t s = (uint16_t)((rng >> 48) & 1u);
        uint16_t m = (uint16_t)((rng >> 40) & 0x7Fu);
        k_raw[i] = (uint16_t)((s << 15) | ((uint16_t)e << 7) | m);
        v_raw[i] = (uint16_t)((((rng >> 32) & 1u) << 15) | ((uint16_t)(121u + ((rng >> 24) % 12u)) << 7) | ((rng >> 16) & 0x7Fu));
    }
    /* Inject hostile edge-case BF16 bit patterns: -0.0, +Inf, -Inf, NaN payload, subnormal. */
    k_raw[0] = 0x8000u;
    k_raw[1] = 0x7F80u;
    k_raw[2] = 0xFF80u;
    k_raw[3] = 0x7FC5u;
    k_raw[4] = 0x0001u;

    XenoSplitZipBf16Codebook k_cb, v_cb;
    xeno_splitzip_bf16_calibrate(k_raw, N, &k_cb);
    xeno_splitzip_bf16_calibrate(v_raw, N, &v_cb);

    size_t k_esc = 0u, v_esc = 0u;
    int rc = 0;
    rc |= xeno_fragpack_bf16_encode(k_raw, T, D, &k_cb, kc, ks, kp, ke, N, &k_esc);
    rc |= xeno_fragpack_bf16_encode(v_raw, T, D, &v_cb, vc, vs, vp, ve, N, &v_esc);
    rc |= xeno_fragpack_bf16_decode(kc, ks, kp, ke, k_esc, &k_cb, T, D, k_rt);
    rc |= xeno_fragpack_bf16_decode(vc, vs, vp, ve, v_esc, &v_cb, T, D, v_rt);
    if (rc != 0 || memcmp(k_raw, k_rt, N * sizeof(uint16_t)) != 0 ||
        memcmp(v_raw, v_rt, N * sizeof(uint16_t)) != 0) {
        fprintf(stderr, "FAIL: FragPack bit-exact roundtrip mismatch\n");
        free(k_raw); free(v_raw); free(k_rt); free(v_rt);
        free(kc); free(ks); free(kp); free(ke);
        free(vc); free(vs); free(vp); free(ve);
        free(q); free(out_fp); free(out_ref); free(scores);
        return 1;
    }

    /* Replace hostile NaN/Inf slots with finite BF16 for attention parity check. */
    k_raw[0] = 0x3F80u; k_raw[1] = 0xBF00u; k_raw[2] = 0x3E80u; k_raw[3] = 0x4000u; k_raw[4] = 0x3D00u;
    xeno_splitzip_bf16_calibrate(k_raw, N, &k_cb);
    rc |= xeno_fragpack_bf16_encode(k_raw, T, D, &k_cb, kc, ks, kp, ke, N, &k_esc);
    for (uint32_t d = 0u; d < D; ++d) {
        rng = rng * 6364136223846793005ULL + 1ULL;
        q[d] = ((float)((int32_t)(rng >> 48) - 32768)) / 32768.0f;
    }
    float scale = 1.0f / sqrtf((float)D);
    rc |= xeno_fragpack_attend_f32(
        q, kc, ks, kp, ke, k_esc, &k_cb,
        vc, vs, vp, ve, v_esc, &v_cb,
        T, D, scale, out_fp
    );

    double m_max = -1e300;
    for (uint32_t t = 0u; t < T; ++t) {
        double dot = 0.0;
        for (uint32_t d = 0u; d < D; ++d) {
            dot += (double)q[d] * (double)xeno_zipkv_bf16_to_f32(k_raw[(size_t)t * D + d]);
        }
        scores[t] = dot * (double)scale;
        if (scores[t] > m_max) m_max = scores[t];
    }
    double denom = 0.0;
    for (uint32_t t = 0u; t < T; ++t) { scores[t] = exp(scores[t] - m_max); denom += scores[t]; }
    double max_err = 0.0;
    for (uint32_t d = 0u; d < D; ++d) {
        double acc = 0.0;
        for (uint32_t t = 0u; t < T; ++t) {
            acc += (scores[t] / denom) * (double)xeno_zipkv_bf16_to_f32(v_raw[(size_t)t * D + d]);
        }
        out_ref[d] = (float)acc;
        double e = fabs((double)out_fp[d] - acc);
        if (e > max_err) max_err = e;
    }
    printf("[FragPack] T=%u D=%u k_esc=%zu v_esc=%zu bit_exact=PASS attn_max_err=%.3e\n",
           T, D, k_esc, v_esc, max_err);
    int ok = (rc == 0 && max_err < 1e-5);
    free(k_raw); free(v_raw); free(k_rt); free(v_rt);
    free(kc); free(ks); free(kp); free(ke);
    free(vc); free(vs); free(vp); free(ve);
    free(q); free(out_fp); free(out_ref); free(scores);
    return ok ? 0 : 1;
}

static int test_fragpack_negative_edges(void) {
    XenoSplitZipBf16Codebook cb;
    uint16_t raw[8] = {0x3F80u, 0x3F80u, 0x4000u, 0x4000u, 0x3F80u, 0x3F80u, 0x3F80u, 0x3F80u};
    xeno_splitzip_bf16_calibrate(raw, 8u, &cb);
    uint8_t codes[4] = {0}, sm[8] = {0};
    uint16_t out_u16[8] = {0};
    uint32_t bad_unsorted[2] = {3u, 1u};
    uint32_t bad_dup[2] = {2u, 2u};
    uint32_t bad_oob[1] = {8u};
    uint8_t esc_exp[2] = {0x7Fu, 0x7Fu};
    size_t esc_cnt = 0u;
    float q[8] = {1.0f, 0, 0, 0, 0, 0, 0, 0};
    float out_f[8] = {0};

    /* Overflow / UINT32_MAX index truncation rejection. */
    if (xeno_fragpack_bf16_encode(raw, 0x10000u, 0x10000u, &cb, codes, sm, NULL, NULL, 0u, &esc_cnt) != -1) {
        fprintf(stderr, "FAIL: encode accepted UINT32_MAX+1 tile\n");
        return 1;
    }
    if (xeno_fragpack_bf16_encode(raw, UINT32_MAX, 2u, &cb, codes, sm, NULL, NULL, 0u, &esc_cnt) != -1) {
        fprintf(stderr, "FAIL: encode accepted size_t overflow tile\n");
        return 1;
    }
    if (xeno_fragpack_bf16_encode(raw, 1u, 8u, &cb, codes, sm, NULL, NULL, 1u, &esc_cnt) != -1) {
        fprintf(stderr, "FAIL: encode accepted esc_cap>0 with NULL esc buffers\n");
        return 1;
    }
    if (xeno_fragpack_bf16_decode(codes, sm, NULL, NULL, 0u, &cb, 0x10000u, 0x10000u, out_u16) != -1) {
        fprintf(stderr, "FAIL: decode accepted UINT32_MAX+1 tile\n");
        return 1;
    }
    /* Unsorted, duplicate, OOB, and count > n escape entries. */
    if (xeno_fragpack_bf16_decode(codes, sm, bad_unsorted, esc_exp, 2u, &cb, 1u, 8u, out_u16) != -1 ||
        xeno_fragpack_bf16_decode(codes, sm, bad_dup, esc_exp, 2u, &cb, 1u, 8u, out_u16) != -1 ||
        xeno_fragpack_bf16_decode(codes, sm, bad_oob, esc_exp, 1u, &cb, 1u, 8u, out_u16) != -1 ||
        xeno_fragpack_bf16_decode(codes, sm, bad_oob, esc_exp, 9u, &cb, 1u, 8u, out_u16) != -1) {
        fprintf(stderr, "FAIL: decode accepted malformed esc_pos\n");
        return 1;
    }
    if (xeno_fragpack_attend_f32(q, codes, sm, bad_unsorted, esc_exp, 2u, &cb,
                                 codes, sm, NULL, NULL, 0u, &cb, 1u, 8u, 0.0f, out_f) != -1 ||
        xeno_fragpack_attend_f32(q, codes, sm, NULL, NULL, 0u, &cb,
                                 codes, sm, bad_oob, esc_exp, 1u, &cb, 1u, 8u, 0.0f, out_f) != -1) {
        fprintf(stderr, "FAIL: attend accepted malformed esc_pos\n");
        return 1;
    }
    /* Invalid scale values. */
    if (xeno_fragpack_attend_f32(q, codes, sm, NULL, NULL, 0u, &cb,
                                 codes, sm, NULL, NULL, 0u, &cb, 1u, 8u, (float)NAN, out_f) != -1 ||
        xeno_fragpack_attend_f32(q, codes, sm, NULL, NULL, 0u, &cb,
                                 codes, sm, NULL, NULL, 0u, &cb, 1u, 8u, -1.0f, out_f) != -1 ||
        xeno_fragpack_attend_f32(q, codes, sm, NULL, NULL, 0u, &cb,
                                 codes, sm, NULL, NULL, 0u, &cb, 1u, 8u, (float)INFINITY, out_f) != -1) {
        fprintf(stderr, "FAIL: attend accepted invalid scale\n");
        return 1;
    }
    /* +Inf K key yields exact one-hot V output (zero NaNs), and NaN q returns -1. */
    uint16_t k2[16], v2[16];
    for (uint32_t i = 0u; i < 16u; ++i) { k2[i] = 0x3F80u; v2[i] = 0x3F80u; }
    k2[0] = 0x7F80u; /* +inf on token 0, dim 0 */
    v2[0] = 0x4040u; /* 3.0f on token 0, dim 0 */
    XenoSplitZipBf16Codebook kcb2, vcb2;
    xeno_splitzip_bf16_calibrate(k2, 16u, &kcb2);
    xeno_splitzip_bf16_calibrate(v2, 16u, &vcb2);
    uint8_t kc2[8], ks2[16], vc2[8], vs2[16], ke2[16], ve2[16];
    uint32_t kp2[16], vp2[16];
    size_t kesc2 = 0u, vesc2 = 0u;
    if (xeno_fragpack_bf16_encode(k2, 2u, 8u, &kcb2, kc2, ks2, kp2, ke2, 16u, &kesc2) != 0 ||
        xeno_fragpack_bf16_encode(v2, 2u, 8u, &vcb2, vc2, vs2, vp2, ve2, 16u, &vesc2) != 0) {
        fprintf(stderr, "FAIL: encode +inf test tile\n");
        return 1;
    }
    if (xeno_fragpack_attend_f32(q, kc2, ks2, kp2, ke2, kesc2, &kcb2,
                                 vc2, vs2, vp2, ve2, vesc2, &vcb2,
                                 2u, 8u, 0.0f, out_f) != 0 ||
        !(fabs((double)out_f[0] - 3.0) < 1e-6)) {
        fprintf(stderr, "FAIL: +inf softmax did not preserve +inf (got %g)\n", (double)out_f[0]);
        return 1;
    }
    q[0] = (float)NAN;
    if (xeno_fragpack_attend_f32(q, kc2, ks2, kp2, ke2, kesc2, &kcb2,
                                 vc2, vs2, vp2, ve2, vesc2, &vcb2,
                                 2u, 8u, 0.0f, out_f) != -1) {
        fprintf(stderr, "FAIL: attend accepted NaN score\n");
        return 1;
    }
    printf("[FragPack] negative_edges=PASS\n");
    return 0;
}

int main(void) {
    int rc = 0;
    rc |= test_splitzip_bf16();
    rc |= test_splitzip_sizes_edge();
    rc |= test_splitzip_fp8();
    rc |= test_adacode_bf16();
    rc |= test_zipslab_elastic_borrowing();
    rc |= test_fused_nibble12_attention();
    rc |= test_bnb_certified_compressed_attention();
    rc |= test_fragpack_bf16_and_attention();
    rc |= test_fragpack_negative_edges();
    printf(rc == 0 ? "ALL XENO ZIPKV SYNERGY TESTS PASS\n" : "FAILURE\n");
    return rc == 0 ? 0 : 1;
}
