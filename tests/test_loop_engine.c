/*
 * tests/test_loop_engine.c — Verification Suite for core/xeno_loop_engine.h
 *
 * SPDX-License-Identifier: MIT
 * Uses explicit CHECK(cond) macro (never <assert.h>, always active under -DNDEBUG).
 */

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "xeno_loop_engine.h"

static int g_checks = 0;
static int g_fails = 0;

#define CHECK(cond) do { \
    g_checks++; \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        g_fails++; \
        return; \
    } \
} while (0)

static uint64_t rng_next(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static float rng_f32_unit(uint64_t *s) {
    uint32_t r = (uint32_t)(rng_next(s) >> 40); /* 24 bits */
    return ((float)r / (float)(1u << 23)) - 1.0f;
}

static float bits_to_f32(uint32_t u) {
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static uint32_t f32_to_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

static void test_bf16_rne_and_nan(void) {
    /* Signed zeros */
    CHECK(xeno_f32_to_bf16_rne(bits_to_f32(0x00000000u)) == 0x0000u);
    CHECK(xeno_f32_to_bf16_rne(bits_to_f32(0x80000000u)) == 0x8000u);
    CHECK(f32_to_bits(xeno_bf16_to_f32(0x8000u)) == 0x80000000u);

    /* Round-to-nearest-even ties */
    CHECK(xeno_f32_to_bf16_rne(bits_to_f32(0x3F808000u)) == 0x3F80u); /* tie -> even */
    CHECK(xeno_f32_to_bf16_rne(bits_to_f32(0x3F818000u)) == 0x3F82u); /* tie -> even */
    CHECK(xeno_f32_to_bf16_rne(bits_to_f32(0x3F808001u)) == 0x3F81u); /* above tie -> up */
    CHECK(xeno_f32_to_bf16_rne(bits_to_f32(0x3F807FFFu)) == 0x3F80u); /* below tie -> down */

    /* Infinities */
    CHECK(xeno_f32_to_bf16_rne(bits_to_f32(0x7F800000u)) == 0x7F80u);
    CHECK(xeno_f32_to_bf16_rne(bits_to_f32(0xFF800000u)) == 0xFF80u);

    /* NaN safety: must never collapse into Inf and must preserve upper payload bits */
    const uint32_t nans[] = {
        0x7F800001u, /* sNaN, payload only in low 16 bits */
        0x7F80FFFFu, /* sNaN, max low-16 payload */
        0xFF800001u, /* negative sNaN, low-16 payload */
        0x7F810000u, /* sNaN, payload in upper 7 bits */
        0x7FC12345u, /* qNaN with payload */
        0xFFC2BEEFu, /* negative qNaN with payload */
        0x7FFFFFFFu, /* max qNaN */
        0xFFFFFFFFu  /* max negative qNaN */
    };
    for (size_t i = 0u; i < sizeof(nans) / sizeof(nans[0]); ++i) {
        uint16_t b = xeno_f32_to_bf16_rne(bits_to_f32(nans[i]));
        CHECK((b & 0x7F80u) == 0x7F80u);  /* exponent all 1s */
        CHECK((b & 0x007Fu) != 0u);       /* nonzero mantissa -> NaN, NOT Inf */
        CHECK((b & 0x8000u) == (uint16_t)((nans[i] >> 16) & 0x8000u)); /* sign kept */
        if (((nans[i] >> 16) & 0x007Fu) != 0u) {
            CHECK(b == (uint16_t)(nans[i] >> 16));
        }
    }

    printf("PASS [bf16_rne_nan]: ties, +-0, +-Inf, %zu NaN payloads safe\n",
           sizeof(nans) / sizeof(nans[0]));
}

static void test_bf16_split3_exact_and_gemv(void) {
    uint64_t rng = 0xCAFEBABE12345678ULL;
    const size_t n = 1024u;
    float *w = (float *)malloc(n * sizeof(float));
    float *dec = (float *)malloc(n * sizeof(float));
    uint16_t *w1 = (uint16_t *)malloc(n * sizeof(uint16_t));
    uint16_t *w2 = (uint16_t *)malloc(n * sizeof(uint16_t));
    uint16_t *w3 = (uint16_t *)malloc(n * sizeof(uint16_t));
    CHECK(w && dec && w1 && w2 && w3);

    /* Case 1: exact BF16 inputs must return n_terms == 1 */
    for (size_t i = 0u; i < n; ++i) {
        uint16_t b = (uint16_t)(rng_next(&rng) & 0xFFFFu);
        /* Avoid NaN bit comparison mismatch; test NaN separately below. */
        if ((b & 0x7F80u) == 0x7F80u && (b & 0x007Fu) != 0u) b = 0x3F80u;
        w[i] = xeno_bf16_to_f32(b);
    }
    int nt1 = xeno_bf16_split3_encode_f32(w, w1, w2, w3, n);
    CHECK(nt1 == 1);
    for (size_t i = 0u; i < n; ++i) {
        CHECK(w2[i] == 0u && w3[i] == 0u);
    }
    xeno_bf16_split3_decode_f32(w1, w2, w3, dec, n);
    for (size_t i = 0u; i < n; ++i) {
        CHECK(f32_to_bits(dec[i]) == f32_to_bits(w[i]));
    }

    /* Case 2: arbitrary finite normal FP32 values (including +-FLT_MAX, -0.0f) */
    size_t idx = 0u;
    w[idx++] = FLT_MAX;
    w[idx++] = -FLT_MAX;
    w[idx++] = bits_to_f32(0x7F7FFFFEu);
    w[idx++] = bits_to_f32(0xFF7FFFFEu);
    w[idx++] = bits_to_f32(0x80000000u);
    w[idx++] = bits_to_f32(0x00000000u);
    w[idx++] = bits_to_f32(0x3F800001u);
    w[idx++] = bits_to_f32(0x3F808181u);
    w[idx++] = bits_to_f32(0xBF7FFFFFu);
    for (; idx < n; ++idx) {
        /* Normal exponents in [-100, +100] with full 23-bit random mantissas */
        uint32_t s = (uint32_t)(rng_next(&rng) & 1u);
        uint32_t exp_b = 27u + (uint32_t)(rng_next(&rng) % 200u);
        uint32_t mant = (uint32_t)(rng_next(&rng) & 0x007FFFFFu);
        w[idx] = bits_to_f32((s << 31) | (exp_b << 23) | mant);
    }
    int nt3 = xeno_bf16_split3_encode_f32(w, w1, w2, w3, n);
    CHECK(nt3 == 3);
    xeno_bf16_split3_decode_f32(w1, w2, w3, dec, n);
    for (size_t i = 0u; i < n; ++i) {
        CHECK(f32_to_bits(dec[i]) == f32_to_bits(w[i]));
    }

    /* Case 3: dot & gemv across chunk boundary & tail sizes */
    const size_t ks[] = { 1u, 7u, 8u, 15u, 63u, 64u, 65u, 130u, 257u };
    double max_rel_err_3 = 0.0;
    double max_rel_err_1 = 0.0;
    for (size_t ki = 0u; ki < sizeof(ks) / sizeof(ks[0]); ++ki) {
        size_t k = ks[ki];
        size_t m = 11u;
        uint16_t *a = (uint16_t *)malloc(k * sizeof(uint16_t));
        float *W = (float *)malloc(m * k * sizeof(float));
        uint16_t *W1 = (uint16_t *)malloc(m * k * sizeof(uint16_t));
        uint16_t *W2 = (uint16_t *)malloc(m * k * sizeof(uint16_t));
        uint16_t *W3 = (uint16_t *)malloc(m * k * sizeof(uint16_t));
        float *y = (float *)malloc(m * sizeof(float));
        CHECK(a && W && W1 && W2 && W3 && y);

        for (size_t j = 0u; j < k; ++j) {
            a[j] = xeno_f32_to_bf16_rne(rng_f32_unit(&rng));
        }
        for (size_t r = 0u; r < m * k; ++r) {
            W[r] = rng_f32_unit(&rng);
        }
        int enc_terms = xeno_bf16_split3_encode_f32(W, W1, W2, W3, m * k);
        CHECK(enc_terms == 3);
        xeno_bf16_split3_gemv_f32(a, W1, W2, W3, y, m, k, 3);
        for (size_t r = 0u; r < m; ++r) {
            double ref = 0.0;
            for (size_t j = 0u; j < k; ++j) {
                ref += (double)xeno_bf16_to_f32(a[j]) * (double)W[r * k + j];
            }
            double err = fabs((double)y[r] - ref);
            double scale = fabs(ref) + 1e-6;
            double rel = err / scale;
            if (rel > max_rel_err_3) max_rel_err_3 = rel;
            CHECK(rel < 1e-5);
        }

        /* 1-term fast path */
        for (size_t r = 0u; r < m * k; ++r) {
            W[r] = xeno_bf16_to_f32(W1[r]);
        }
        xeno_bf16_split3_gemv_f32(a, W1, NULL, NULL, y, m, k, 1);
        for (size_t r = 0u; r < m; ++r) {
            double ref = 0.0;
            for (size_t j = 0u; j < k; ++j) {
                ref += (double)xeno_bf16_to_f32(a[j]) * (double)W[r * k + j];
            }
            double err = fabs((double)y[r] - ref);
            double scale = fabs(ref) + 1e-6;
            double rel = err / scale;
            if (rel > max_rel_err_1) max_rel_err_1 = rel;
            CHECK(rel < 1e-5);
        }

        free(a); free(W); free(W1); free(W2); free(W3); free(y);
    }

    /* Case 4: cross-chunk cancellation preserves w3 term */
    {
        size_t k = 128u;
        uint16_t *a = (uint16_t *)malloc(k * sizeof(uint16_t));
        float *wc = (float *)malloc(k * sizeof(float));
        uint16_t *c1 = (uint16_t *)malloc(k * sizeof(uint16_t));
        uint16_t *c2 = (uint16_t *)malloc(k * sizeof(uint16_t));
        uint16_t *c3 = (uint16_t *)malloc(k * sizeof(uint16_t));
        CHECK(a && wc && c1 && c2 && c3);
        for (size_t j = 0u; j < k; ++j) {
            a[j] = xeno_f32_to_bf16_rne(1.0f);
            float base = (j < 64u) ? 65536.0f : -65536.0f;
            /* 1/64 residual lives in split-3 low term relative to 65536 */
            wc[j] = base + (1.0f / 64.0f);
        }
        int ct = xeno_bf16_split3_encode_f32(wc, c1, c2, c3, k);
        CHECK(ct == 3);
        float got = xeno_bf16_split3_dot_f32(a, c1, c2, c3, k, 3);
        CHECK(fabs((double)got - 2.0) < 1e-5);
        free(a); free(wc); free(c1); free(c2); free(c3);
    }

    /* Case 5: Inf & NaN survive split3 encode/decode without corrupting Inf->NaN */
    {
        float spec[4] = { INFINITY, -INFINITY, bits_to_f32(0x7F800001u), 1.5f };
        uint16_t s1[4], s2[4], s3[4];
        float sd[4];
        (void)xeno_bf16_split3_encode_f32(spec, s1, s2, s3, 4u);
        CHECK(s2[0] == 0u && s3[0] == 0u);
        CHECK(s2[1] == 0u && s3[1] == 0u);
        CHECK(s2[2] == 0u && s3[2] == 0u);
        xeno_bf16_split3_decode_f32(s1, s2, s3, sd, 4u);
        CHECK(f32_to_bits(sd[0]) == 0x7F800000u);
        CHECK(f32_to_bits(sd[1]) == 0xFF800000u);
        CHECK(!xeno_loop_is_finite_f32(sd[2]) && sd[2] != sd[2]);
        CHECK(sd[3] == 1.5f);
    }

    free(w); free(dec); free(w1); free(w2); free(w3);
    printf("PASS [bf16_split3]: 1024/1024 bit-exact, gemv3_max_rel=%.3e, gemv1_max_rel=%.3e, backend=%s\n",
           max_rel_err_3, max_rel_err_1, XENO_LOOP_USE_AVX2 ? "AVX2" : "SCALAR");
}

static void test_depth_sort_batch(void) {
    const int32_t depths[] = { 2, 4, 2, 1, 4, 3, 2, 1 };
    const size_t B = sizeof(depths) / sizeof(depths[0]);
    int32_t s2o[8], o2s[8];
    size_t active[16];
    int32_t eff_max = -1;

    CHECK(xeno_depth_sort_batch(depths, B, 1, 4, 0, s2o, o2s, active, &eff_max) == 0);
    CHECK(eff_max == 4);

    /* Non-increasing + stability + bijection */
    for (size_t i = 0u; i < B; ++i) {
        CHECK(s2o[o2s[i]] == (int32_t)i);
        CHECK(o2s[s2o[i]] == (int32_t)i);
        if (i + 1u < B) {
            int32_t d0 = depths[s2o[i]];
            int32_t d1 = depths[s2o[i + 1u]];
            CHECK(d0 >= d1);
            if (d0 == d1) {
                CHECK(s2o[i] < s2o[i + 1u]); /* stable */
            }
        }
    }

    /* active_prefix[r] = count(depth > r) */
    for (int32_t r = 0; r < eff_max; ++r) {
        size_t ref = 0u;
        for (size_t i = 0u; i < B; ++i) {
            if (depths[i] > r) ref++;
        }
        CHECK(active[r] == ref);
    }

    /* Invalid inputs rejected */
    CHECK(xeno_depth_sort_batch(NULL, B, 1, 4, 0, s2o, o2s, active, &eff_max) == -1);
    CHECK(xeno_depth_sort_batch(depths, 0u, 1, 4, 0, s2o, o2s, active, &eff_max) == -1);
    CHECK(xeno_depth_sort_batch(depths, B, 0, 4, 0, s2o, o2s, active, &eff_max) == -1);
    CHECK(xeno_depth_sort_batch(depths, B, 4, 2, 0, s2o, o2s, active, &eff_max) == -1);
    CHECK(xeno_depth_sort_batch(depths, B, 2, 3, 0, s2o, o2s, active, &eff_max) == -1);

    /* Untrained depth allowed when allow_untrained == 1 */
    const int32_t u_depths[] = { 2, 6, 1, 6 };
    int32_t u_s2o[4], u_o2s[4];
    size_t u_active[8];
    int32_t u_max = 0;
    CHECK(xeno_depth_sort_batch(u_depths, 4u, 1, 4, 0, u_s2o, u_o2s, u_active, &u_max) == -1);
    CHECK(xeno_depth_sort_batch(u_depths, 4u, 1, 4, 1, u_s2o, u_o2s, u_active, &u_max) == 0);
    CHECK(u_max == 6);
    CHECK(u_s2o[0] == 1 && u_s2o[1] == 3 && u_s2o[2] == 0 && u_s2o[3] == 2);
    CHECK(u_active[0] == 4u && u_active[1] == 3u && u_active[2] == 2u && u_active[5] == 2u);

    /* Non-positive or extreme huge untrained depths rejected */
    const int32_t bad_zero[] = { 0, 2 };
    const int32_t bad_neg[] = { -1, 2 };
    const int32_t bad_huge[] = { 1, XENO_DEPTH_MAX_REASONABLE + 1 };
    CHECK(xeno_depth_sort_batch(bad_zero, 2u, 1, 4, 1, u_s2o, u_o2s, u_active, &u_max) == -1);
    CHECK(xeno_depth_sort_batch(bad_neg, 2u, 1, 4, 1, u_s2o, u_o2s, u_active, &u_max) == -1);
    CHECK(xeno_depth_sort_batch(bad_huge, 2u, 1, 4, 1, u_s2o, u_o2s, u_active, &u_max) == -1);

    /* Heap-allocated range > 256 */
    const int32_t wide_depths[] = { 300, 1, 150, 300, 2 };
    int32_t w_s2o[5], w_o2s[5];
    size_t *w_active = (size_t *)malloc(300u * sizeof(size_t));
    int32_t w_max = 0;
    CHECK(w_active != NULL);
    CHECK(xeno_depth_sort_batch(wide_depths, 5u, 1, 400, 0, w_s2o, w_o2s, w_active, &w_max) == 0);
    CHECK(w_max == 300);
    CHECK(w_s2o[0] == 0 && w_s2o[1] == 3 && w_s2o[2] == 2 && w_s2o[3] == 4 && w_s2o[4] == 1);
    CHECK(w_active[0] == 5u && w_active[1] == 4u && w_active[2] == 3u && w_active[299] == 2u);
    free(w_active);

    printf("PASS [depth_sort_batch]: stable O(B+R), bijection, active_prefix, untrained & bounds\n");
}

static void test_depth_head(void) {
    /* z has 4 tokens, hidden 3 */
    const float z[12] = {
        1.0f, 2.0f, 3.0f,
        3.0f, 4.0f, 5.0f,
        5.0f, 6.0f, 7.0f,
        100.0f, 200.0f, 300.0f /* excluded when max_window == 3 */
    };
    float pooled[6];
    CHECK(xeno_depth_head_pool_mean_last_f32(z, 4u, 3u, 3u, pooled) == 0);
    CHECK(fabs((double)pooled[0] - 3.0) < 1e-6);
    CHECK(fabs((double)pooled[1] - 4.0) < 1e-6);
    CHECK(fabs((double)pooled[2] - 5.0) < 1e-6);
    CHECK(fabs((double)pooled[3] - 5.0) < 1e-6);
    CHECK(fabs((double)pooled[4] - 6.0) < 1e-6);
    CHECK(fabs((double)pooled[5] - 7.0) < 1e-6);

    /* max_window == 0 uses full seq_len */
    CHECK(xeno_depth_head_pool_mean_last_f32(z, 4u, 3u, 0u, pooled) == 0);
    CHECK(fabs((double)pooled[0] - 27.25) < 1e-6);
    CHECK(fabs((double)pooled[3] - 100.0) < 1e-6);

    /* Reject non-finite inside window, allow non-finite outside window */
    float z_bad[12];
    memcpy(z_bad, z, sizeof(z));
    z_bad[9] = NAN;
    CHECK(xeno_depth_head_pool_mean_last_f32(z_bad, 4u, 3u, 3u, pooled) == 0);
    CHECK(xeno_depth_head_pool_mean_last_f32(z_bad, 4u, 3u, 0u, pooled) == -1);
    z_bad[1] = INFINITY;
    CHECK(xeno_depth_head_pool_mean_last_f32(z_bad, 4u, 3u, 3u, pooled) == -1);

    /* Invalid args */
    CHECK(xeno_depth_head_pool_mean_last_f32(NULL, 4u, 3u, 3u, pooled) == -1);
    CHECK(xeno_depth_head_pool_mean_last_f32(z, 0u, 3u, 3u, pooled) == -1);
    CHECK(xeno_depth_head_pool_mean_last_f32(z, 4u, 0u, 3u, pooled) == -1);

    /* Decide early-exit threshold */
    const size_t H = 2u;
    const float p[4] = { 1.0f, 0.0f, 0.0f, 1.0f };
    /* k_min = 2, max_loops = 5 -> 3 rows: t = 2, 3, 4 */
    const float W[12] = {
        2.0f, 0.0f, 0.0f, 0.0f,   /* dot = +2.0, + b=0  -> sig(2) ~= 0.8808 */
        0.0f, 0.0f, 0.0f, 0.0f,   /* dot =  0.0, + b=-1 -> sig(-1) ~= 0.2689 */
       -5.0f, 0.0f, 0.0f, 0.0f    /* dot = -5.0, + b=0  -> sig(-5) ~= 0.0067 */
    };
    const float b[3] = { 0.0f, -1.0f, 0.0f };
    float scores[3];
    CHECK(xeno_depth_head_decide_f32(p, W, b, H, 2, 5, 0.5f, scores) == 3);
    CHECK(fabs((double)scores[0] - (1.0 / (1.0 + exp(-2.0)))) < 1e-6);
    CHECK(fabs((double)scores[1] - (1.0 / (1.0 + exp(1.0)))) < 1e-6);
    CHECK(fabs((double)scores[2] - (1.0 / (1.0 + exp(5.0)))) < 1e-6);

    CHECK(xeno_depth_head_decide_f32(p, W, b, H, 2, 5, 0.9f, NULL) == 2);
    CHECK(xeno_depth_head_decide_f32(p, W, b, H, 2, 5, 0.001f, NULL) == 5);
    CHECK(xeno_depth_head_decide_f32(p, NULL, NULL, H, 4, 4, 0.5f, NULL) == 4);

    /* Non-finite checks in decide (even in rows after early exit) */
    float W_nan[12];
    memcpy(W_nan, W, sizeof(W));
    W_nan[10] = NAN;
    CHECK(xeno_depth_head_decide_f32(p, W_nan, b, H, 2, 5, 0.9f, scores) == -1);
    CHECK(xeno_depth_head_decide_f32(p, W, b, H, 2, 5, NAN, scores) == -1);
    CHECK(xeno_depth_head_decide_f32(p, W, b, H, 0, 5, 0.5f, scores) == -1);
    CHECK(xeno_depth_head_decide_f32(p, W, b, H, 6, 5, 0.5f, scores) == -1);

    printf("PASS [depth_head]: pool_mean_last + stable sigmoid decide + NaN/bounds guards\n");
}

static void test_state_ckpt_geometry(void) {
    const int64_t strides[] = { 1, 3, 4, 7, 8, 16, XENO_STATE_NO_CHECKPOINTS };
    const int64_t ws[] = { 0, 1, 2, 4, 9 };
    const int64_t starts[] = { 0, 1, 5, 16 };
    const int64_t ns[] = { 0, 1, 2, 5, 17, 64 };
    uint8_t mask[64];

    for (size_t si = 0u; si < sizeof(strides) / sizeof(strides[0]); ++si) {
        int64_t stride = strides[si];
        for (size_t wi = 0u; wi < sizeof(ws) / sizeof(ws[0]); ++wi) {
            int64_t w = ws[wi];
            for (size_t sti = 0u; sti < sizeof(starts) / sizeof(starts[0]); ++sti) {
                int64_t start = starts[sti];
                for (size_t ni = 0u; ni < sizeof(ns) / sizeof(ns[0]); ++ni) {
                    int64_t n = ns[ni];
                    int64_t seg_rows = xeno_state_ckpt_segment_rows_i64(stride, w, start, n);
                    int64_t body_rows = xeno_state_ckpt_body_rows_i64(stride, w, start, start + n);
                    xeno_state_ckpt_keep_mask(stride, w, start, n, mask);

                    int64_t ref_seg = 0;
                    int64_t ref_body = 0;
                    for (int64_t i = 0; i < n; ++i) {
                        int64_t pos = start + i;
                        int in_ckpt = 0;
                        if (w > 0 && stride > 0 && stride < XENO_STATE_NO_CHECKPOINTS) {
                            in_ckpt = (w >= stride || (pos % stride) >= (stride - w)) ? 1 : 0;
                        }
                        int in_tail = (w > 0 && i >= n - w) ? 1 : 0;
                        int keep = (in_ckpt || in_tail) ? 1 : 0;
                        CHECK((int)mask[i] == keep);
                        ref_seg += keep;
                        ref_body += in_ckpt;
                    }
                    CHECK(seg_rows == ref_seg);
                    CHECK(body_rows == ref_body);
                }
            }

            /* usable_prefix check */
            for (int64_t ml = 0; ml <= 40; ++ml) {
                int64_t got = xeno_state_ckpt_usable_prefix_i64(stride, w, ml);
                int64_t ref = 0;
                if (w > 0 && stride > 0 && stride < XENO_STATE_NO_CHECKPOINTS) {
                    for (int64_t m = ml; m >= 0; --m) {
                        if (m == 0) {
                            ref = 0;
                            break;
                        }
                        if ((m % stride) == 0 && m >= w) {
                            int ok = 1;
                            for (int64_t p = m - w; p < m; ++p) {
                                if (!(w >= stride || (p % stride) >= (stride - w))) {
                                    ok = 0;
                                    break;
                                }
                            }
                            if (ok) {
                                ref = m;
                                break;
                            }
                        }
                    }
                }
                CHECK(got == ref);
            }
        }
    }

    /* Large 64-bit analytical check (O(1), no loop) */
    int64_t big_stride = 1024;
    int64_t big_w = 16;
    int64_t big_b = (int64_t)1000000000000LL;
    CHECK(xeno_state_ckpt_body_rows_i64(big_stride, big_w, 0, big_stride * big_w) == big_w * big_w);
    CHECK(xeno_state_ckpt_body_rows_i64(big_stride, big_w, big_b, big_b + big_stride) == big_w);
    CHECK(xeno_state_ckpt_usable_prefix_i64(XENO_STATE_NO_CHECKPOINTS, 4, 1000) == 0);
    CHECK(xeno_state_ckpt_body_rows_i64(8, 2, 10, 5) == 0);

    printf("PASS [state_ckpt_geometry]: exhaustive mask/body/segment/usable_prefix + O(1) 64-bit\n");
}

static void test_lflash_chooser(void) {
    CHECK(xeno_lflash_chooser_bucket(-10) == 0);
    CHECK(xeno_lflash_chooser_bucket(0) == 0);
    CHECK(xeno_lflash_chooser_bucket(1) == 0);
    CHECK(xeno_lflash_chooser_bucket(2) == 1);
    CHECK(xeno_lflash_chooser_bucket(3) == 1);
    CHECK(xeno_lflash_chooser_bucket(4) == 2);
    CHECK(xeno_lflash_chooser_bucket(8) == 3);
    CHECK(xeno_lflash_chooser_bucket(1024) == 10);
    CHECK(xeno_lflash_chooser_bucket(2048) == 11);
    CHECK(xeno_lflash_chooser_bucket(1000000) == XENO_LFLASH_BUCKETS - 1);

    XenoLFlashModeChooser ch;
    xeno_lflash_chooser_init(&ch);

    /* Warmup alternates until both modes reach XENO_LFLASH_MIN_SAMPLES */
    for (int i = 0; i < 2 * XENO_LFLASH_MIN_SAMPLES; ++i) {
        int m = xeno_lflash_chooser_pick(&ch, 64);
        CHECK(m == (i % 2));
        double secs = (m == XENO_LFLASH_HIERARCHY) ? 1.0 : 2.0; /* HIERARCHY 2x faster */
        xeno_lflash_chooser_record(&ch, 64, m, 100.0, secs);
    }

    /* Exploit HIERARCHY, with periodic exploration on every XENO_LFLASH_EXPLORE call */
    int h_picks = 0, s_picks = 0;
    for (int i = 0; i < XENO_LFLASH_EXPLORE; ++i) {
        int m = xeno_lflash_chooser_pick(&ch, 64);
        if (m == XENO_LFLASH_HIERARCHY) h_picks++;
        else s_picks++;
    }
    CHECK(h_picks == XENO_LFLASH_EXPLORE - 1);
    CHECK(s_picks == 1);

    /* Invalid recordings ignored */
    xeno_lflash_chooser_record(&ch, 64, XENO_LFLASH_SINGLE, 100.0, 0.0);
    xeno_lflash_chooser_record(&ch, 64, XENO_LFLASH_SINGLE, 100.0, -1.0);
    xeno_lflash_chooser_record(&ch, 64, XENO_LFLASH_SINGLE, NAN, 1.0);
    xeno_lflash_chooser_record(&ch, 64, 99, 100.0, 1.0);

    /* Regime shift: push XENO_LFLASH_WINDOW fast SINGLE samples and slow HIERARCHY samples */
    for (int i = 0; i < XENO_LFLASH_WINDOW; ++i) {
        xeno_lflash_chooser_record(&ch, 64, XENO_LFLASH_HIERARCHY, 100.0, 10.0);
        xeno_lflash_chooser_record(&ch, 64, XENO_LFLASH_SINGLE, 100.0, 0.5);
    }
    h_picks = 0;
    s_picks = 0;
    for (int i = 0; i < XENO_LFLASH_EXPLORE; ++i) {
        int m = xeno_lflash_chooser_pick(&ch, 64);
        if (m == XENO_LFLASH_HIERARCHY) h_picks++;
        else s_picks++;
    }
    CHECK(s_picks == XENO_LFLASH_EXPLORE - 1);
    CHECK(h_picks == 1);

    /* Independent bucket (2048) is still in warmup */
    CHECK(xeno_lflash_chooser_pick(&ch, 2048) == XENO_LFLASH_HIERARCHY);

    printf("PASS [lflash_chooser]: buckets, warmup, explore=1/%d, sliding-window shift\n",
           XENO_LFLASH_EXPLORE);
}

static void test_retrofit_gate(void) {
    const size_t H = 23u; /* non-multiple of 8 tests AVX2 + tail */
    float x[23], delta[23], g_vec[23], w_tok[23], y[23];

    for (size_t i = 0u; i < H; ++i) {
        x[i] = (i % 3u == 0u) ? bits_to_f32(0x80000000u) : (float)((int)i - 10) * 0.25f;
        delta[i] = (i % 2u == 0u) ? INFINITY : -FLT_MAX;
        g_vec[i] = (i % 4u == 0u) ? bits_to_f32(0x80000000u) : 0.0f;
        w_tok[i] = 0.5f;
    }

    /* All-zero gate: bit-identical even with Inf/-FLT_MAX delta and -0.0f in x and g_vec */
    xeno_loop_retrofit_gate_f32(x, delta, g_vec, w_tok, 1.0f, 0, y, H);
    CHECK(memcmp(y, x, H * sizeof(float)) == 0);

    xeno_loop_retrofit_gate_f32(x, delta, g_vec, w_tok, 1.0f, 1, y, H);
    CHECK(memcmp(y, x, H * sizeof(float)) == 0);

    /* Mixed zero / nonzero gate */
    for (size_t i = 0u; i < H; ++i) {
        delta[i] = (i % 2u == 0u) ? INFINITY : 4.0f;
        g_vec[i] = (i % 2u == 0u) ? 0.0f : 0.5f;
    }
    xeno_loop_retrofit_gate_f32(x, delta, g_vec, w_tok, 0.0f, 0, y, H);
    for (size_t i = 0u; i < H; ++i) {
        if (i % 2u == 0u) {
            CHECK(f32_to_bits(y[i]) == f32_to_bits(x[i]));
        } else {
            CHECK(fabs((double)y[i] - ((double)x[i] + 2.0)) < 1e-6);
        }
    }

    /* Token gate active with b_tok = 0, w_tok = NULL => sigmoid(0) = 0.5 */
    xeno_loop_retrofit_gate_f32(x, delta, g_vec, NULL, 0.0f, 1, y, H);
    for (size_t i = 0u; i < H; ++i) {
        if (i % 2u == 0u) {
            CHECK(f32_to_bits(y[i]) == f32_to_bits(x[i]));
        } else {
            CHECK(fabs((double)y[i] - ((double)x[i] + 1.0)) < 1e-6);
        }
    }

    /* Token gate underflow to 0.0f must still be bit-identical even with Inf delta */
    for (size_t i = 0u; i < H; ++i) {
        delta[i] = INFINITY;
        g_vec[i] = 1.0f;
    }
    xeno_loop_retrofit_gate_f32(x, delta, g_vec, NULL, -1000.0f, 1, y, H);
    CHECK(memcmp(y, x, H * sizeof(float)) == 0);

    printf("PASS [retrofit_gate]: bit-identical g==0 (incl -0.0f & Inf delta), token gate, backend=%s\n",
           XENO_LOOP_USE_AVX2 ? "AVX2" : "SCALAR");
}

int main(void) {
    test_bf16_rne_and_nan();
    test_bf16_split3_exact_and_gemv();
    test_depth_sort_batch();
    test_depth_head();
    test_state_ckpt_geometry();
    test_lflash_chooser();
    test_retrofit_gate();

    printf("SUMMARY: %d checks, %d fails\n", g_checks, g_fails);
    return (g_fails == 0) ? 0 : 1;
}
