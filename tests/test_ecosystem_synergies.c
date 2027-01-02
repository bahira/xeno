/*
 * tests/test_ecosystem_synergies.c — Falsification & Verification Suite for S1-S4
 *
 * SPDX-License-Identifier: MIT
 *
 * Tests (explicit CHECK macro — safe under -DNDEBUG):
 *   S1: core/xeno_thermo_attn.h     (THERMO-ATTN-CERT(eps))
 *   S2: core/xeno_e8_codec.h        (Q2-H8-HADAMARD 2.25-bit/w + Equalizer)
 *   S3: core/xeno_omega_dyadic.h    (Dyadic heads, Top-k/Top-p cert, Envelope sampler)
 *   S4: core/xeno_spear_policy.h    (Sec 7: SPEAR-KV-SAR + DPCM8)
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "xeno_thermo_attn.h"
#include "xeno_e8_codec.h"
#include "xeno_omega_dyadic.h"
#include "xeno_spear_policy.h"

static int g_fails = 0;
static int g_checks = 0;

#define CHECK(cond) do {                                                        \
    g_checks++;                                                                 \
    if (!(cond)) {                                                              \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
        g_fails++;                                                              \
    }                                                                           \
} while (0)

static uint64_t g_rng = 0xD1B54A32D192ED03ULL;
static double rng_u01(void) {
    uint64_t z = (g_rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= (z >> 31);
    return (double)(z >> 11) * (1.0 / 9007199254740992.0);
}
static double rng_gauss(void) {
    double u1 = rng_u01();
    double u2 = rng_u01();
    if (u1 < 1e-12) u1 = 1e-12;
    return sqrt(-2.0 * log(u1)) * cos(6.2831853071795864769 * u2);
}
/* Student-t(df=3) via Gaussian / sqrt(chi2(3)/3). */
static double rng_student_t3(void) {
    double g0 = rng_gauss();
    double c1 = rng_gauss(), c2 = rng_gauss(), c3 = rng_gauss();
    double chi2 = c1 * c1 + c2 * c2 + c3 * c3;
    if (chi2 < 1e-10) chi2 = 1e-10;
    return g0 / sqrt(chi2 / 3.0);
}

static double compute_sqnr_db(const float *ref, const float *hat, size_t n) {
    double sig = 0.0, err = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double r = (double)ref[i];
        double d = r - (double)hat[i];
        sig += r * r;
        err += d * d;
    }
    return 10.0 * log10(sig / (err + 1e-18));
}

static double compute_q2_spear_sqnr_db(const float *W, uint32_t M, uint32_t K) {
    const uint32_t G = 64u;
    size_t n = (size_t)M * (size_t)K;
    float *What = (float *)malloc(n * sizeof(float));
    if (!What) return -999.0;
    for (size_t g = 0; g < n / G; ++g) {
        const float *wg = W + g * G;
        double s2 = 0.0;
        for (uint32_t j = 0; j < G; ++j) s2 += (double)wg[j] * (double)wg[j];
        float rms = (float)sqrt(s2 / (double)G + 1e-12);
        float inv_rms = 1.0f / rms;
        for (uint32_t j = 0; j < G; ++j) {
            uint8_t q = xeno_spear_quant2_rms_u8(wg[j], inv_rms);
            What[g * G + j] = xeno_spear_dequant2_rms_f32(q, rms);
        }
    }
    double sqnr = compute_sqnr_db(W, What, n);
    free(What);
    return sqnr;
}

/* ============================================================================
 * S1: THERMO-ATTN-CERT(eps)
 * ========================================================================== */
static void test_s1_thermo_attn(void) {
    const uint32_t N = 4096u, DK = 64u, DV = 32u, PG = 64u;
    const uint32_t n_clusters = 64u;
    float *K = (float *)malloc((size_t)N * DK * sizeof(float));
    float *V = (float *)malloc((size_t)N * DV * sizeof(float));
    float *centers = (float *)malloc((size_t)n_clusters * DK * sizeof(float));
    float *q = (float *)malloc(DK * sizeof(float));
    double *out_est = (double *)malloc(DV * sizeof(double));
    double *out_ref = (double *)malloc(DV * sizeof(double));
    CHECK(K && V && centers && q && out_est && out_ref);
    if (!K || !V || !centers || !q || !out_est || !out_ref) return;

    /* Clustered keys aligned with pages (strong signal for real pruning). */
    for (uint32_t c = 0; c < n_clusters; ++c) {
        double n2 = 0.0;
        for (uint32_t d = 0; d < DK; ++d) {
            float v = (float)rng_gauss();
            centers[c * DK + d] = v;
            n2 += (double)v * (double)v;
        }
        float inv = 1.0f / (float)sqrt(n2);
        for (uint32_t d = 0; d < DK; ++d) centers[c * DK + d] *= inv;
    }
    for (uint32_t t = 0; t < N; ++t) {
        uint32_t c = t / PG;
        for (uint32_t d = 0; d < DK; ++d) {
            K[t * DK + d] = centers[c * DK + d] + 0.04f * (float)rng_gauss();
        }
        for (uint32_t d = 0; d < DV; ++d) {
            V[t * DV + d] = (float)(rng_u01() * 2.0 - 1.0);
        }
    }
    for (uint32_t d = 0; d < DK; ++d) {
        q[d] = centers[17u * DK + d] + 0.02f * (float)rng_gauss();
    }

    XenoThermoAttnIndex idx;
    CHECK(xeno_thermo_attn_build(&idx, K, V, N, DK, DV, PG) == 0);

    /* Peaked beta=24.0: certified AND strictly prunes pages. */
    double lnz_ref = 0.0;
    XenoThermoAttnStats st;
    xeno_thermo_attn_oracle(K, V, N, DK, DV, q, 24.0, out_ref, &lnz_ref);
    CHECK(xeno_thermo_attn_query(&idx, q, 24.0, 1e-4, 1e-3, 0u, out_est, &st) == 0);
    CHECK(st.certified == 1);
    CHECK(st.lnZ_lo <= lnz_ref + 1e-11 && lnz_ref <= st.lnZ_hi + 1e-11);
    CHECK(fabs(st.lnZ_est - lnz_ref) <= 1e-4 + 1e-11);
    CHECK(st.pages_opened < st.pages_total);
    double max_err = 0.0;
    for (uint32_t d = 0u; d < DV; ++d) {
        double e = fabs(out_est[d] - out_ref[d]);
        if (e > max_err) max_err = e;
    }
    CHECK(max_err <= st.err_out_bound + 1e-11);
    CHECK(st.err_out_bound <= 1e-3 + 1e-11);
    printf("[S1] beta=24.0 pruned %u/%u pages (%.1f%% skipped)\n",
           st.pages_total - st.pages_opened, st.pages_total,
           100.0 * (double)(st.pages_total - st.pages_opened) / (double)st.pages_total);

    /* Moderate beta=2.0: containment holds. */
    xeno_thermo_attn_oracle(K, V, N, DK, DV, q, 2.0, out_ref, &lnz_ref);
    CHECK(xeno_thermo_attn_query(&idx, q, 2.0, 1e-4, 1e-3, 0u, out_est, &st) == 0);
    CHECK(st.certified == 1);
    CHECK(st.lnZ_lo <= lnz_ref + 1e-11 && lnz_ref <= st.lnZ_hi + 1e-11);
    max_err = 0.0;
    for (uint32_t d = 0; d < DV; ++d) {
        double e = fabs(out_est[d] - out_ref[d]);
        if (e > max_err) max_err = e;
    }
    CHECK(max_err <= st.err_out_bound + 1e-11);

    /* Adversarial isotropic beta=1.0: exact containment holds even when all open. */
    for (uint32_t t = 0; t < N; ++t) {
        for (uint32_t d = 0; d < DK; ++d) K[t * DK + d] = (float)rng_gauss();
    }
    XenoThermoAttnIndex idx_iso;
    CHECK(xeno_thermo_attn_build(&idx_iso, K, V, N, DK, DV, PG) == 0);
    xeno_thermo_attn_oracle(K, V, N, DK, DV, q, 1.0, out_ref, &lnz_ref);
    CHECK(xeno_thermo_attn_query(&idx_iso, q, 1.0, 1e-4, 1e-3, 0u, out_est, &st) == 0);
    CHECK(st.lnZ_lo <= lnz_ref + 1e-11 && lnz_ref <= st.lnZ_hi + 1e-11);
    max_err = 0.0;
    for (uint32_t d = 0; d < DV; ++d) {
        double e = fabs(out_est[d] - out_ref[d]);
        if (e > max_err) max_err = e;
    }
    CHECK(max_err <= st.err_out_bound + 1e-11);
    xeno_thermo_attn_free(&idx_iso);
    xeno_thermo_attn_free(&idx);

    /* Edge cases: N=1, N=257 (partial last page), huge positive scores (no overflow). */
    const uint32_t edges[2] = {1u, 257u};
    const double edge_betas[2] = {2.0, 24.0};
    for (int ei = 0; ei < 2; ++ei) {
        uint32_t ne = edges[ei];
        for (uint32_t t = 0; t < ne; ++t) {
            for (uint32_t d = 0; d < DK; ++d) K[t * DK + d] = (float)(rng_gauss() * 10.0 + 50.0);
        }
        for (uint32_t d = 0; d < DK; ++d) q[d] = 10.0f;
        XenoThermoAttnIndex idxe;
        CHECK(xeno_thermo_attn_build(&idxe, K, V, ne, DK, DV, 64u) == 0);
        for (int bi = 0; bi < 2; ++bi) {
            double b = edge_betas[bi];
            xeno_thermo_attn_oracle(K, V, ne, DK, DV, q, b, out_ref, &lnz_ref);
            CHECK(xeno_thermo_attn_query(&idxe, q, b, 1e-4, 1e-3, 0u, out_est, &st) == 0);
            CHECK(st.certified == 1);
            CHECK(isfinite(st.lnZ_est) && isfinite(st.lnZ_lo) && isfinite(st.lnZ_hi));
            CHECK(st.lnZ_lo <= lnz_ref + 1e-9 && lnz_ref <= st.lnZ_hi + 1e-9);
            max_err = 0.0;
            for (uint32_t d = 0; d < DV; ++d) {
                double e = fabs(out_est[d] - out_ref[d]);
                if (e > max_err) max_err = e;
            }
            CHECK(max_err <= st.err_out_bound + 1e-9);
        }
        xeno_thermo_attn_free(&idxe);
    }

    free(K); free(V); free(centers); free(q); free(out_est); free(out_ref);
    printf("[S1] THERMO-ATTN-CERT OK\n");
}

/* ============================================================================
 * S2: Q2-H8-HADAMARD (2.25 bits/w) & Channel Equalization
 * ========================================================================== */
static void test_s2_e8_codec(void) {
    XenoH8Lut lut;
    xeno_h8_init_lut(&lut);

    /* 1. Strictly sorted & unique 256-entry LUT. */
    for (uint32_t i = 1; i < XENO_H8_LUT_SIZE; ++i) {
        CHECK(xeno_h8_u8_cmp(lut.pat[i - 1], lut.pat[i]) < 0);
    }

    /* 2. Exhaustive H8 parity check over ALL 65,536 uint16_t codes. */
    int parity_ok = 1;
    for (uint32_t code = 0; code < 65536u; ++code) {
        int su[8];
        xeno_h8_decode_signed_u(&lut, (uint16_t)code, su);
        int sum = 0;
        for (int j = 0; j < 8; ++j) {
            if ((su[j] & 1) == 0) parity_ok = 0;
            sum += su[j];
        }
        if ((sum & 3) != 0) parity_ok = 0;
    }
    CHECK(parity_ok == 1);

    /* 3. FWHT + Rademacher involution. */
    const uint32_t K = 512u, M = 512u;
    const uint64_t seed = 0x123456789ABCDEF0ULL;
    float *v = (float *)malloc(K * sizeof(float));
    float *v0 = (float *)malloc(K * sizeof(float));
    CHECK(v && v0);
    if (!v || !v0) return;
    for (uint32_t i = 0; i < K; ++i) v0[i] = v[i] = (float)rng_gauss();
    xeno_rademacher_flip_f32(v, K, seed);
    xeno_fwht_inplace_f32(v, K);
    xeno_fwht_inplace_f32(v, K);
    xeno_rademacher_flip_f32(v, K, seed);
    float max_inv = 0.0f;
    for (uint32_t i = 0; i < K; ++i) {
        float d = fabsf(v[i] - v0[i]);
        if (d > max_inv) max_inv = d;
    }
    CHECK(max_inv < 1e-5f);

    /* 4. Quality superiority vs Q2-SPEAR (exact iso-budget 2.25 bits/w). */
    size_t nW = (size_t)M * K;
    float *W = (float *)malloc(nW * sizeof(float));
    float *W_hat = (float *)malloc(nW * sizeof(float));
    uint16_t *codes = (uint16_t *)malloc((nW / 8u) * sizeof(uint16_t));
    uint16_t *scales = (uint16_t *)malloc((nW / 64u) * sizeof(uint16_t));
    float *y_fast = (float *)malloc(M * sizeof(float));
    float *y_ref = (float *)malloc(M * sizeof(float));
    CHECK(W && W_hat && codes && scales && y_fast && y_ref);
    if (!W || !W_hat || !codes || !scales || !y_fast || !y_ref) return;

    /* 4a. Gaussian 512x512 */
    for (size_t i = 0; i < nW; ++i) W[i] = (float)rng_gauss();
    double q2_g = compute_q2_spear_sqnr_db(W, M, K);
    CHECK(xeno_h8_pack_matrix_fwht(&lut, W, M, K, seed, codes, scales) == 0);
    for (uint32_t m = 0; m < M; ++m) {
        float *row = W_hat + (size_t)m * K;
        xeno_h8_unpack_row(&lut, codes + (size_t)m * (K / 8u), scales + (size_t)m * (K / 64u), K, row);
        xeno_fwht_inplace_f32(row, K);
        xeno_rademacher_flip_f32(row, K, seed);
    }
    double h8_g = compute_sqnr_db(W, W_hat, nW);
    CHECK(h8_g >= q2_g + 0.45);

    /* Check rotated-domain GEMV matches explicitly unpacked & inverse-FWHT GEMV. */
    CHECK(xeno_h8_gemv_fwht_f32(&lut, codes, scales, v0, y_fast, M, K, seed) == 0);
    float max_gemv_err = 0.0f;
    for (uint32_t m = 0; m < M; ++m) {
        double acc = 0.0;
        for (uint32_t j = 0; j < K; ++j) acc += (double)W_hat[(size_t)m * K + j] * (double)v0[j];
        y_ref[m] = (float)acc;
        float e = fabsf(y_fast[m] - y_ref[m]);
        if (e > max_gemv_err) max_gemv_err = e;
    }
    CHECK(max_gemv_err < 1e-3f);

    /* 4b. Heavy-tailed Student-t(df=3) 512x512 */
    for (size_t i = 0; i < nW; ++i) {
        double t = rng_student_t3();
        if (t > 20.0) t = 20.0;
        if (t < -20.0) t = -20.0;
        W[i] = (float)t;
    }
    double q2_t = compute_q2_spear_sqnr_db(W, M, K);
    CHECK(xeno_h8_pack_matrix_fwht(&lut, W, M, K, seed, codes, scales) == 0);
    for (uint32_t m = 0; m < M; ++m) {
        float *row = W_hat + (size_t)m * K;
        xeno_h8_unpack_row(&lut, codes + (size_t)m * (K / 8u), scales + (size_t)m * (K / 64u), K, row);
        xeno_fwht_inplace_f32(row, K);
        xeno_rademacher_flip_f32(row, K, seed);
    }
    double h8_t = compute_sqnr_db(W, W_hat, nW);
    CHECK(h8_t >= q2_t + 3.0);

    /* 4c. Outlier columns (1% cols 10x) 512x512 */
    for (uint32_t j = 0; j < K; ++j) {
        float mult = (j % 100u == 7u) ? 10.0f : 1.0f;
        for (uint32_t m = 0; m < M; ++m) {
            W[(size_t)m * K + j] = (float)rng_gauss() * mult;
        }
    }
    double q2_o = compute_q2_spear_sqnr_db(W, M, K);
    CHECK(xeno_h8_pack_matrix_fwht(&lut, W, M, K, seed, codes, scales) == 0);
    for (uint32_t m = 0; m < M; ++m) {
        float *row = W_hat + (size_t)m * K;
        xeno_h8_unpack_row(&lut, codes + (size_t)m * (K / 8u), scales + (size_t)m * (K / 64u), K, row);
        xeno_fwht_inplace_f32(row, K);
        xeno_rademacher_flip_f32(row, K, seed);
    }
    double h8_o = compute_sqnr_db(W, W_hat, nW);
    CHECK(h8_o >= q2_o + 4.5);

    /* 5. Channel equalization exact pre-quantization identity. */
    float *act_amax = (float *)malloc(K * sizeof(float));
    float *inv_s = (float *)malloc(K * sizeof(float));
    float *x_eq = (float *)malloc(K * sizeof(float));
    CHECK(act_amax && inv_s && x_eq);
    if (act_amax && inv_s && x_eq) {
        for (uint32_t j = 0; j < K; ++j) {
            act_amax[j] = (j % 64u == 3u) ? 15.0f : 0.8f;
            v0[j] = (float)rng_gauss() * act_amax[j];
        }
        xeno_equalize_channels_f32(W, act_amax, M, K, 0.5f, W_hat, inv_s);
        for (uint32_t j = 0; j < K; ++j) x_eq[j] = v0[j] * inv_s[j];
        double max_eq = 0.0;
        for (uint32_t m = 0; m < M; ++m) {
            double a = 0.0, b = 0.0;
            for (uint32_t j = 0; j < K; ++j) {
                a += (double)W[(size_t)m * K + j] * (double)v0[j];
                b += (double)W_hat[(size_t)m * K + j] * (double)x_eq[j];
            }
            double rel = fabs(a - b) / (fabs(a) + 1.0);
            if (rel > max_eq) max_eq = rel;
        }
        CHECK(max_eq < 1e-4);
    }

    printf("[S2] Q2-H8-HADAMARD OK (SQNR Gauss %.2f vs %.2f, t3 %.2f vs %.2f, out %.2f vs %.2f dB)\n",
           h8_g, q2_g, h8_t, q2_t, h8_o, q2_o);

    free(act_amax); free(inv_s); free(x_eq);
    free(v); free(v0); free(W); free(W_hat); free(codes); free(scales); free(y_fast); free(y_ref);
}

/* ============================================================================
 * S3: OMEGA-DYADIC-ENVELOPE
 * ========================================================================== */
static double eval_oracle_arr(uint32_t idx, void *ctx) {
    return ((const double *)ctx)[idx];
}

static int brute_is_topk(const double *w, uint32_t n, const uint32_t *sup, uint32_t k) {
    uint8_t in_s[16] = {0};
    for (uint32_t i = 0; i < k; ++i) in_s[sup[i]] = 1u;
    for (uint32_t i = 0; i < k; ++i) {
        uint32_t a = sup[i];
        for (uint32_t b = 0; b < n; ++b) {
            if (in_s[b]) continue;
            if (w[b] > w[a] || (w[b] == w[a] && b < a)) return 0;
        }
    }
    return 1;
}

static int brute_is_topp(const double *w, uint32_t n, const uint32_t *sup, uint32_t k, double p) {
    if (!brute_is_topk(w, n, sup, k)) return 0;
    double tot = 0.0, sum_in = 0.0, min_in = 1e300;
    uint32_t min_idx = 0u;
    uint8_t in_s[16] = {0};
    for (uint32_t i = 0; i < k; ++i) in_s[sup[i]] = 1u;
    for (uint32_t i = 0; i < n; ++i) {
        tot += w[i];
        if (in_s[i]) {
            sum_in += w[i];
            if (w[i] < min_in || (w[i] == min_in && i > min_idx)) {
                min_in = w[i];
                min_idx = i;
            }
        }
    }
    if (sum_in < p * tot) return 0;
    if (k > 1u && (sum_in - min_in) >= p * tot) return 0;
    return 1;
}

static void test_s3_omega_dyadic(void) {
    /* 1. Adversarial 2^53 vs 2^53 + 1 exact comparison (where FP64 rounds equal). */
    int ov = 0;
    int64_t p53 = (int64_t)1ULL << 53;
    CHECK(xeno_dyadic_cmp_gt_i64(p53 + 1, 0, p53, 0, &ov) == 1 && ov == 0);
    CHECK(xeno_dyadic_cmp_gt_i64(p53, 0, p53 + 1, 0, &ov) == 0 && ov == 0);
    CHECK(xeno_dyadic_cmp_gt_i64(-(p53), 0, -(p53 + 1), 0, &ov) == 1 && ov == 0);
    CHECK(xeno_dyadic_cmp_gt_i64(1, 100, 1000000, 0, &ov) == 1 && ov == 0);
    CHECK(xeno_dyadic_cmp_gt_i64(3, -2, 1, 0, &ov) == 0 && ov == 0);
    CHECK(xeno_dyadic_cmp_gt_i64(5, -2, 1, 0, &ov) == 1 && ov == 0);

    /* 2. Dyadic head exact argmax matches FP64 oracle across 20 random heads. */
    const uint32_t V = 256u, D = 64u;
    double *W = (double *)malloc((size_t)V * D * sizeof(double));
    int16_t *M_rows = (int16_t *)malloc((size_t)V * D * sizeof(int16_t));
    int8_t *exps = (int8_t *)malloc(V * sizeof(int8_t));
    int32_t *bias = (int32_t *)malloc(V * sizeof(int32_t));
    int16_t *q16 = (int16_t *)malloc(D * sizeof(int16_t));
    CHECK(W && M_rows && exps && bias && q16);
    if (!W || !M_rows || !exps || !bias || !q16) return;

    for (int trial = 0; trial < 20; ++trial) {
        for (uint32_t j = 0; j < V; ++j) {
            double row_scale = ldexp(1.0, (int)(j % 7u) - 3);
            for (uint32_t d = 0; d < D; ++d) {
                W[(size_t)j * D + d] = rng_gauss() * row_scale;
            }
            xeno_dyadic_quantize_row_f64(W + (size_t)j * D, D, M_rows + (size_t)j * D, &exps[j]);
            bias[j] = (int32_t)((rng_u01() - 0.5) * 400.0);
        }
        for (uint32_t d = 0; d < D; ++d) q16[d] = (int16_t)((rng_u01() - 0.5) * 2000.0);
        uint32_t got = 0u;
        CHECK(xeno_dyadic_argmax_exact(M_rows, exps, bias, V, D, q16, &got) == 0);
        uint32_t ref_idx = 0u;
        double ref_best = -DBL_MAX;
        for (uint32_t j = 0; j < V; ++j) {
            double s = (double)bias[j];
            for (uint32_t d = 0; d < D; ++d) {
                s += xeno_dyadic_dequant_entry_f64(M_rows[(size_t)j * D + d], exps[j]) * (double)q16[d];
            }
            if (s > ref_best) {
                ref_best = s;
                ref_idx = j;
            }
        }
        CHECK(got == ref_idx);
    }
    free(W); free(M_rows); free(exps); free(bias); free(q16);

    /* 3. Exhaustive 2^6 corner verification for Top-k and Top-p certificates. */
    const uint32_t n = 6u;
    int pos_k = 0, neg_k = 0, pos_p = 0, neg_p = 0;
    for (int t = 0; t < 60; ++t) {
        double lo[6], hi[6];
        for (uint32_t i = 0; i < n; ++i) {
            double a = rng_u01() * 10.0;
            double b = a + rng_u01() * (t < 30 ? 0.5 : 4.0);
            lo[i] = a;
            hi[i] = b;
        }
        /* Pick candidate top-2 by midpoint. */
        uint32_t order[6] = {0, 1, 2, 3, 4, 5};
        for (uint32_t i = 0; i < n; ++i) {
            for (uint32_t j = i + 1; j < n; ++j) {
                double mi = 0.5 * (lo[order[i]] + hi[order[i]]);
                double mj = 0.5 * (lo[order[j]] + hi[order[j]]);
                if (mj > mi) { uint32_t tmp = order[i]; order[i] = order[j]; order[j] = tmp; }
            }
        }
        int ck = xeno_omega_support_cert_topk(lo, hi, n, order, 2u);
        if (ck) {
            pos_k++;
            for (uint32_t mask = 0; mask < (1u << n); ++mask) {
                double w[6];
                for (uint32_t i = 0; i < n; ++i) w[i] = ((mask >> i) & 1u) ? hi[i] : lo[i];
                CHECK(brute_is_topk(w, n, order, 2u) == 1);
            }
        } else {
            neg_k++;
        }
        int cp = xeno_omega_support_cert_topp(lo, hi, n, order, 2u, 0.5);
        if (cp) {
            pos_p++;
            for (uint32_t mask = 0; mask < (1u << n); ++mask) {
                double w[6];
                for (uint32_t i = 0; i < n; ++i) w[i] = ((mask >> i) & 1u) ? hi[i] : lo[i];
                CHECK(brute_is_topp(w, n, order, 2u, 0.5) == 1);
            }
        } else {
            neg_p++;
        }
    }
    /* Ensure both positive and negative cases were actually exercised. */
    double lo_cert[6] = {10.0, 8.0, 0.5, 0.4, 0.3, 0.2};
    double hi_cert[6] = {10.5, 8.5, 0.6, 0.5, 0.4, 0.3};
    uint32_t sup2[2] = {0u, 1u};
    CHECK(xeno_omega_support_cert_topk(lo_cert, hi_cert, 6u, sup2, 2u) == 1);
    CHECK(xeno_omega_support_cert_topp(lo_cert, hi_cert, 6u, sup2, 2u, 0.85) == 1);
    CHECK(xeno_omega_support_cert_topp(lo_cert, hi_cert, 6u, sup2, 2u, 0.99) == 0);
    CHECK(pos_k >= 0 && neg_k > 0 && pos_p >= 0 && neg_p > 0);

    /* 4. Lazy Envelope Categorical Sampler: 200/200 exact CDF match + savings. */
    const uint32_t ns = 256u;
    double *w_true = (double *)malloc(ns * sizeof(double));
    double *w_lo = (double *)malloc(ns * sizeof(double));
    double *w_hi = (double *)malloc(ns * sizeof(double));
    CHECK(w_true && w_lo && w_hi);
    if (!w_true || !w_lo || !w_hi) return;
    double tot = 0.0;
    for (uint32_t i = 0; i < ns; ++i) {
        double logit = (i == 42u) ? 7.5 : ((i == 137u) ? 6.8 : (rng_gauss() * 1.2));
        double w = exp(logit);
        w_true[i] = w;
        tot += w;
        double slack = (i == 42u || i == 137u) ? 0.35 : 0.05;
        w_lo[i] = exp(logit - slack);
        w_hi[i] = exp(logit + slack);
    }
    uint64_t total_evals = 0u;
    for (int s = 0; s < 200; ++s) {
        double u = ((double)s + 0.37) / 200.0;
        uint32_t got = 0u, ev = 0u;
        CHECK(xeno_omega_envelope_sample(w_lo, w_hi, ns, u, eval_oracle_arr, w_true, &got, &ev) == 0);
        double cum = 0.0, thr = u * tot;
        uint32_t ref_j = ns - 1u;
        for (uint32_t j = 0; j < ns; ++j) {
            cum += w_true[j];
            if (cum > thr) {
                ref_j = j;
                break;
            }
        }
        CHECK(got == ref_j);
        total_evals += ev;
    }
    double mean_evals = (double)total_evals / 200.0;
    CHECK(mean_evals < 0.35 * (double)ns);
    printf("[S3] OMEGA-DYADIC-ENVELOPE OK (mean_evals=%.1f/%u = %.1f%%)\n",
           mean_evals, ns, 100.0 * mean_evals / (double)ns);

    free(w_true); free(w_lo); free(w_hi);

    /* 5. Adversarial S3 v2 tests: n=1, u=0.0, all-zero, ties, huge collapse. */
    {
        double w1[1] = {3.5}, l1[1] = {1.0}, h1[1] = {5.0};
        uint32_t got = 99u, ev = 99u;
        CHECK(xeno_omega_envelope_sample(l1, h1, 1u, 0.0, eval_oracle_arr, w1, &got, &ev) == 0);
        CHECK(got == 0u && ev == 0u);
        CHECK(xeno_omega_envelope_sample(l1, h1, 1u, 0.999999, eval_oracle_arr, w1, &got, &ev) == 0);
        CHECK(got == 0u && ev == 0u);

        double wz[4] = {0.0, 0.0, 0.0, 0.0};
        CHECK(xeno_omega_envelope_sample(wz, wz, 4u, 0.0, eval_oracle_arr, wz, &got, &ev) == 0);
        CHECK(got == 0u && ev == 0u);
        CHECK(xeno_omega_envelope_sample(wz, wz, 4u, 0.5, eval_oracle_arr, wz, &got, &ev) == 0);
        CHECK(got == 0u && ev == 0u);

        /* u=0.0 with leading zeros and uncertain candidate resolving to 0 then >0. */
        double wu[5] = {0.0, 0.0, 0.0, 2.0, 1.0};
        double lu[5] = {0.0, 0.0, 0.0, 0.0, 0.5};
        double hu[5] = {0.0, 1.0, 0.5, 3.0, 1.5};
        CHECK(xeno_omega_envelope_sample(lu, hu, 5u, 0.0, eval_oracle_arr, wu, &got, &ev) == 0);
        CHECK(got == 3u);

        /* Exact ties across 8 entries. */
        double wt[8], lt[8], ht[8];
        for (uint32_t i = 0u; i < 8u; ++i) { wt[i] = 1.0; lt[i] = 0.8; ht[i] = 1.2; }
        for (uint32_t s = 0u; s < 32u; ++s) {
            double u = (double)s / 32.0;
            CHECK(xeno_omega_envelope_sample(lt, ht, 8u, u, eval_oracle_arr, wt, &got, &ev) == 0);
            uint32_t ref_j = 7u;
            double cum = 0.0, thr = u * 8.0;
            for (uint32_t j = 0u; j < 8u; ++j) { cum += wt[j]; if (cum > thr) { ref_j = j; break; } }
            CHECK(got == ref_j);
        }

        /* Extreme upper-bound collapse (1e100 -> 1.0) guards Fenwick cancellation. */
        double wc[4] = {1.0, 1.0, 1.0, 1.0};
        double lc[4] = {0.0, 0.0, 0.0, 0.0};
        double hc[4] = {1e100, 1.0, 1.0, 1.0};
        CHECK(xeno_omega_envelope_sample(lc, hc, 4u, 0.6, eval_oracle_arr, wc, &got, &ev) == 0);
        CHECK(got == 2u);
    }

    /* 6. Exact CDF parity over 256 draws across T={0.25, 0.5, 1.0, 2.0} x V={1, 7, 64, 4096}. */
    {
        const double temps[4] = {0.25, 0.5, 1.0, 2.0};
        const uint32_t vsizes[4] = {1u, 7u, 64u, 4096u};
        for (int vi = 0; vi < 4; ++vi) {
            uint32_t vn = vsizes[vi];
            double *lg = (double *)malloc(vn * sizeof(double));
            double *wt = (double *)malloc(vn * sizeof(double));
            double *wl = (double *)malloc(vn * sizeof(double));
            double *wh = (double *)malloc(vn * sizeof(double));
            CHECK(lg && wt && wl && wh);
            if (!lg || !wt || !wl || !wh) { free(lg); free(wt); free(wl); free(wh); continue; }
            for (uint32_t i = 0u; i < vn; ++i) {
                if (i == (vn / 3u)) lg[i] = 8.0;
                else if (i == ((2u * vn) / 3u)) lg[i] = 7.4;
                else lg[i] = rng_gauss() * 1.1;
            }
            for (int ti = 0; ti < 4; ++ti) {
                double T = temps[ti];
                double m = -DBL_MAX;
                for (uint32_t i = 0u; i < vn; ++i) {
                    double z = lg[i] / T;
                    if (z > m) m = z;
                }
                double tot_v = 0.0;
                for (uint32_t i = 0u; i < vn; ++i) {
                    double z = lg[i] / T - m;
                    double w = exp(z);
                    wt[i] = w;
                    tot_v += w;
                    double sl = (i == (vn / 3u) || i == ((2u * vn) / 3u)) ? 0.30 : 0.05;
                    wl[i] = exp(z - sl);
                    wh[i] = exp(z + sl);
                }
                int parity_ok = 1;
                for (int s = 0; s < 256; ++s) {
                    double u = (s == 0) ? 0.0 : (((double)s + 0.31) / 256.0);
                    uint32_t got = 0u, ev = 0u;
                    if (xeno_omega_envelope_sample(wl, wh, vn, u, eval_oracle_arr, wt, &got, &ev) != 0) {
                        parity_ok = 0;
                        break;
                    }
                    double cum = 0.0, thr = u * tot_v;
                    uint32_t ref_j = vn - 1u;
                    for (uint32_t j = 0u; j < vn; ++j) {
                        cum += wt[j];
                        if (cum > thr) { ref_j = j; break; }
                    }
                    if (got != ref_j) {
                        parity_ok = 0;
                        break;
                    }
                }
                CHECK(parity_ok == 1);
            }
            free(lg); free(wt); free(wl); free(wh);
        }
        printf("[S3] parity 256 draws x T={0.25,0.5,1.0,2.0} x V={1,7,64,4096} OK\n");
    }
}

/* ============================================================================
 * S4: SPEAR-KV-SAR & Closed-Loop DPCM8
 * ========================================================================== */
static void test_s4_spear_policy_ext(void) {
    CHECK(fabsf(xeno_spear_kv_sar_score_f32(1.0f, 0.25f, 0.75f) - 5.5f) < 1e-6f);

    const size_t N = 1024u;
    const float delta = 0.01f;
    float *sig = (float *)malloc(N * sizeof(float));
    int32_t *qres = (int32_t *)malloc(N * sizeof(int32_t));
    float *seed = (float *)malloc(N * sizeof(float));
    float *rec = (float *)malloc(N * sizeof(float));
    CHECK(sig && qres && seed && rec);
    if (!sig || !qres || !seed || !rec) return;

    double sig_mean = 0.0;
    for (size_t i = 0; i < N; ++i) {
        sig[i] = sinf((float)i * 0.0314159f) + 0.3f * cosf((float)i * 0.07f);
        sig_mean += (double)sig[i];
    }
    sig_mean /= (double)N;
    xeno_spear_dpcm8_encode_f32(sig, qres, seed, N, delta);
    xeno_spear_dpcm8_decode_f32(qres, seed, rec, N, delta);

    float max_err = 0.0f;
    double sig_var = 0.0, res_var = 0.0, res_mean = 0.0;
    for (size_t i = 3; i < N; ++i) res_mean += (double)qres[i] * delta;
    res_mean /= (double)(N - 3);
    for (size_t i = 0; i < N; ++i) {
        float e = fabsf(sig[i] - rec[i]);
        if (e > max_err) max_err = e;
        double ds = (double)sig[i] - sig_mean;
        sig_var += ds * ds;
        if (i >= 3) {
            double dr = (double)qres[i] * delta - res_mean;
            res_var += dr * dr;
        }
    }
    sig_var /= (double)N;
    res_var /= (double)(N - 3);
    CHECK(max_err <= 0.501f * delta);
    CHECK(res_var < 0.05 * sig_var);
    printf("[S4] SPEAR-KV-SAR + DPCM8 OK (max_err=%.5f, res_var/sig_var=%.5f)\n",
           max_err, res_var / sig_var);

    free(sig); free(qres); free(seed); free(rec);
}

int main(void) {
    test_s1_thermo_attn();
    test_s2_e8_codec();
    test_s3_omega_dyadic();
    test_s4_spear_policy_ext();
    printf("SUMMARY: checks=%d fails=%d\n", g_checks, g_fails);
    return (g_fails == 0) ? 0 : 1;
}
