/*
 * tests/test_kv_gauge.c — Strict Verification & Falsification Suite for core/xeno_kv_gauge.h
 *
 * SPDX-License-Identifier: MIT
 *
 * Uses explicit CHECK macro (safe under -DNDEBUG).
 * Covers:
 *   1. Full-RoPE (64/64) and Partial-RoPE (64/256 Qwen4, 64/512 CSA2) apply/unwind + in-place
 *   2. Exact NoPE softmax invariance under mu_NoPE subtraction
 *   3. Exact Identity-A deferred Value restore (GQA expansion, max err < 1e-5)
 *   4. Block-64 Partial-RoPE FWHT orthogonality & zero RoPE-to-NoPE leakage
 *   5. Streaming FP64 carrier mean accumulator accuracy & invalid-arg guards
 *   6. Q3-GAUSS (exact sizeof == 26 B = 3.25 bpe) & codec ladder SQNR ordering
 *      (Q4-SPEAR > Q3-GAUSS > Q2-H8 > Q2-SPEAR on Gaussian N(0,1))
 *   7. Hostile-input-safe XGV1 serialization (round-trip, 1-bit flip CRC32C trap,
 *      bad magic/version/flags, truncated/trailing bytes, oversized dims, NaN/Inf)
 *   8. Unified xeno_kv_gauge_quant_dequant_f32 with Identity-A restore_mu=0/1
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "xeno_kv_gauge.h"

static int g_checks = 0;
static int g_fails  = 0;

#define CHECK(cond) do {                                                        \
    g_checks++;                                                                 \
    if (!(cond)) {                                                              \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
        g_fails++;                                                              \
    }                                                                           \
} while (0)

static uint64_t g_rng = 0x9E3779B97F4A7C15ULL;
static double rng_u01(void) {
    uint64_t z = (g_rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= (z >> 31);
    return (double)(z >> 11) * (1.0 / 9007199254740992.0);
}
static float rng_gauss_f32(void) {
    double u1 = rng_u01();
    double u2 = rng_u01();
    if (u1 < 1e-12) u1 = 1e-12;
    return (float)(sqrt(-2.0 * log(u1)) * cos(6.2831853071795864769 * u2));
}

static double sqnr_db(const float *ref, const float *rec, size_t n) {
    double sig = 0.0, err = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        double r = (double)ref[i];
        double d = r - (double)rec[i];
        sig += r * r;
        err += d * d;
    }
    return 10.0 * log10(sig / (err + 1e-18));
}

static void test_rope_full_and_partial(void) {
    const uint32_t dims[3][2] = { {64u, 64u}, {256u, 64u}, {512u, 64u} };
    for (int c = 0; c < 3; ++c) {
        const uint32_t hd = dims[c][0];
        const uint32_t rd = dims[c][1];
        const uint32_t half = rd >> 1;
        float x[512], cos_t[64], sin_t[64], y[512], z[512];
        for (uint32_t i = 0u; i < hd; ++i) x[i] = rng_gauss_f32() * 3.0f;
        for (uint32_t i = 0u; i < half; ++i) {
            float ang = rng_gauss_f32() * 10.0f;
            cos_t[i] = cos_t[i + half] = cosf(ang);
            sin_t[i] = sin_t[i + half] = sinf(ang);
        }
        CHECK(xeno_kv_rope_apply_f32(x, cos_t, sin_t, hd, rd, y) == 0);
        CHECK(xeno_kv_rope_unwind_f32(y, cos_t, sin_t, hd, rd, z) == 0);

        float max_err = 0.0f;
        for (uint32_t i = 0u; i < hd; ++i) {
            float e = fabsf(x[i] - z[i]);
            if (e > max_err) max_err = e;
        }
        CHECK(max_err < 1e-5f);
        if (rd < hd) {
            CHECK(memcmp(x + rd, y + rd, (size_t)(hd - rd) * sizeof(float)) == 0);
            CHECK(memcmp(x + rd, z + rd, (size_t)(hd - rd) * sizeof(float)) == 0);
        }
        /* In-place test */
        memcpy(y, x, (size_t)hd * sizeof(float));
        CHECK(xeno_kv_rope_apply_f32(y, cos_t, sin_t, hd, rd, y) == 0);
        CHECK(xeno_kv_rope_unwind_f32(y, cos_t, sin_t, hd, rd, y) == 0);
        for (uint32_t i = 0u; i < hd; ++i) CHECK(fabsf(x[i] - y[i]) < 1e-5f);
    }
    /* Invalid args */
    float a[8] = {0};
    CHECK(xeno_kv_rope_apply_f32(a, a, a, 8u, 10u, a) != 0);
    CHECK(xeno_kv_rope_unwind_f32(a, a, a, 8u, 3u, a) != 0);
}

static void test_nope_softmax_invariance_and_identity_a(void) {
    const uint32_t T = 128u, hd = 256u, rd = 64u;
    const uint32_t n_q = 8u, n_kv = 2u;
    float *K = (float *)malloc((size_t)T * hd * sizeof(float));
    float *V = (float *)malloc((size_t)T * hd * sizeof(float));
    float *q = (float *)malloc((size_t)hd * sizeof(float));
    float *mu_k = (float *)calloc((size_t)hd, sizeof(float));
    float *mu_v = (float *)calloc((size_t)n_kv * hd, sizeof(float));
    CHECK(K && V && q && mu_k && mu_v);

    for (uint32_t i = 0u; i < hd; ++i) q[i] = rng_gauss_f32();
    for (uint32_t t = 0u; t < T; ++t) {
        for (uint32_t i = 0u; i < hd; ++i) {
            /* Heavy static bias on both NoPE and V */
            K[(size_t)t * hd + i] = ((i >= rd) ? 7.5f : 0.0f) + rng_gauss_f32();
            V[(size_t)t * hd + i] = 4.2f + rng_gauss_f32();
        }
    }
    /* Accumulate FP64 mean on NoPE dims only (mu_k[0..rd-1] == 0) */
    XenoKvMeanAccum acc;
    CHECK(xeno_kv_mean_accum_init(&acc, hd) == 0);
    for (uint32_t t = 0u; t < T; ++t) CHECK(xeno_kv_mean_accum_add(&acc, K + (size_t)t * hd) == 0);
    CHECK(xeno_kv_mean_accum_finalize(&acc, mu_k) == 0);
    xeno_kv_mean_accum_free(&acc);
    for (uint32_t i = 0u; i < rd; ++i) mu_k[i] = 0.0f;

    /* Compute softmax with raw K vs K - mu_NoPE */
    double s_ref[128], s_ctr[128];
    double m_ref = -1e30, m_ctr = -1e30;
    const double inv_sd = 1.0 / sqrt((double)hd);
    for (uint32_t t = 0u; t < T; ++t) {
        float kc[256];
        xeno_kv_sub_mean_f32(K + (size_t)t * hd, mu_k, hd, kc);
        double d0 = 0.0, d1 = 0.0;
        for (uint32_t i = 0u; i < hd; ++i) {
            d0 += (double)q[i] * (double)K[(size_t)t * hd + i];
            d1 += (double)q[i] * (double)kc[i];
        }
        s_ref[t] = d0 * inv_sd;
        s_ctr[t] = d1 * inv_sd;
        if (s_ref[t] > m_ref) m_ref = s_ref[t];
        if (s_ctr[t] > m_ctr) m_ctr = s_ctr[t];
    }
    double z_ref = 0.0, z_ctr = 0.0;
    for (uint32_t t = 0u; t < T; ++t) {
        s_ref[t] = exp(s_ref[t] - m_ref); z_ref += s_ref[t];
        s_ctr[t] = exp(s_ctr[t] - m_ctr); z_ctr += s_ctr[t];
    }
    double max_p_err = 0.0;
    for (uint32_t t = 0u; t < T; ++t) {
        s_ref[t] /= z_ref;
        s_ctr[t] /= z_ctr;
        double e = fabs(s_ref[t] - s_ctr[t]);
        if (e > max_p_err) max_p_err = e;
    }
    CHECK(max_p_err < 1e-6);

    /* Identity A with GQA restore */
    for (uint32_t i = 0u; i < n_kv * hd; ++i) mu_v[i] = 4.2f + rng_gauss_f32() * 0.5f;
    float *out_ref = (float *)calloc((size_t)n_q * hd, sizeof(float));
    float *out_ida = (float *)calloc((size_t)n_q * hd, sizeof(float));
    for (uint32_t h = 0u; h < n_q; ++h) {
        const uint32_t kv = h / (n_q / n_kv);
        const float *mv = mu_v + (size_t)kv * hd;
        for (uint32_t t = 0u; t < T; ++t) {
            const float *vt = V + (size_t)t * hd;
            float vc[256];
            xeno_kv_sub_mean_f32(vt, mv, hd, vc);
            for (uint32_t i = 0u; i < hd; ++i) {
                out_ref[(size_t)h * hd + i] += (float)s_ref[t] * vt[i];
                out_ida[(size_t)h * hd + i] += (float)s_ref[t] * vc[i];
            }
        }
    }
    CHECK(xeno_kv_identity_a_restore_f32(out_ida, mu_v, n_q, n_kv, hd) == 0);
    float max_v_err = 0.0f;
    for (uint32_t i = 0u; i < n_q * hd; ++i) {
        float e = fabsf(out_ref[i] - out_ida[i]);
        if (e > max_v_err) max_v_err = e;
    }
    CHECK(max_v_err < 1e-5f);

    free(K); free(V); free(q); free(mu_k); free(mu_v); free(out_ref); free(out_ida);
}

static void test_block_fwht_partial_rope_decoupling(void) {
    const uint32_t hd = 256u, bs = 64u;
    float a[256], b[256];
    for (uint32_t i = 0u; i < hd; ++i) a[i] = (i < 64u) ? (100.0f * rng_gauss_f32()) : rng_gauss_f32();
    memcpy(b, a, sizeof(a));
    /* Modify block 0 (RoPE subspace) massively; blocks 1..3 (NoPE) must remain bit-identical! */
    float a2[256];
    memcpy(a2, a, sizeof(a));
    for (uint32_t i = 0u; i < 64u; ++i) a2[i] = -9999.0f + (float)i;

    CHECK(xeno_kv_block_rot_fwd_f32(b, 1u, hd, bs, 0xCAFEBABEULL) == 0);
    CHECK(xeno_kv_block_rot_fwd_f32(a2, 1u, hd, bs, 0xCAFEBABEULL) == 0);
    CHECK(memcmp(b + 64u, a2 + 64u, (size_t)(hd - 64u) * sizeof(float)) == 0);

    CHECK(xeno_kv_block_rot_inv_f32(b, 1u, hd, bs, 0xCAFEBABEULL) == 0);
    float max_err = 0.0f;
    for (uint32_t i = 0u; i < hd; ++i) {
        float e = fabsf(a[i] - b[i]);
        if (e > max_err) max_err = e;
    }
    CHECK(max_err < 1e-3f);
    CHECK(xeno_kv_block_rot_fwd_f32(b, 1u, hd, 48u, 0u) != 0);
}

static void test_codecs_and_gauge_roundtrip(void) {
    CHECK(sizeof(XenoKvQ3Block) == 26u);
    CHECK(fabs(xeno_kv_codec_bpe(XENO_KV_CODEC_Q3_GAUSS) - 3.25) < 1e-9);
    CHECK(fabs(xeno_kv_codec_bpe(XENO_KV_CODEC_Q2_H8) - 2.25) < 1e-9);

    const uint32_t N = 256u, hd = 128u;
    float *X = (float *)malloc((size_t)N * hd * sizeof(float));
    float *Y = (float *)malloc((size_t)N * hd * sizeof(float));
    float *mu = (float *)malloc((size_t)hd * sizeof(float));
    CHECK(X && Y && mu);
    for (uint32_t i = 0u; i < hd; ++i) mu[i] = 8.0f + rng_gauss_f32() * 2.0f;
    for (uint32_t r = 0u; r < N; ++r) {
        for (uint32_t i = 0u; i < hd; ++i) {
            X[(size_t)r * hd + i] = mu[i] + rng_gauss_f32();
        }
    }

    int ids[5] = {
        XENO_KV_CODEC_Q4_SPEAR,
        XENO_KV_CODEC_Q3_GAUSS,
        XENO_KV_CODEC_Q2_H8,
        XENO_KV_CODEC_Q2_SPEAR_LSQ,
        XENO_KV_CODEC_Q2_SPEAR,
    };
    double snr[5];
    for (int k = 0; k < 5; ++k) {
        CHECK(xeno_kv_gauge_quant_dequant_f32(X, mu, Y, N, hd, ids[k], 64u, 0x58454E4FULL, 1) == 0);
        snr[k] = sqnr_db(X, Y, (size_t)N * hd);
    }
    /* Strict quality ordering at equal centering + FWHT64: Q4 > Q3 > Q2-H8 > Q2-SPEAR-LSQ >= Q2-SPEAR */
    CHECK(snr[0] > snr[1]);
    CHECK(snr[1] > snr[2]);
    CHECK(snr[2] > snr[3] + 0.35);
    CHECK(snr[3] >= snr[4] - 0.05);

    /* Verify centering beats uncentered massively when strong static bias exists */
    float *Y_nomu = (float *)malloc((size_t)N * hd * sizeof(float));
    CHECK(xeno_kv_gauge_quant_dequant_f32(X, NULL, Y_nomu, N, hd, XENO_KV_CODEC_Q2_H8, 64u, 0x58454E4FULL, 0) == 0);
    double snr_nomu = sqnr_db(X, Y_nomu, (size_t)N * hd);
    CHECK(snr[2] > snr_nomu + 10.0);

    /* Verify Identity-A restore_mu=0 matches manual subtract */
    CHECK(xeno_kv_gauge_quant_dequant_f32(X, mu, Y, N, hd, XENO_KV_CODEC_Q4_SPEAR, 64u, 0u, 0) == 0);
    CHECK(xeno_kv_gauge_quant_dequant_f32(X, mu, Y_nomu, N, hd, XENO_KV_CODEC_Q4_SPEAR, 64u, 0u, 1) == 0);
    float max_diff = 0.0f;
    for (uint32_t r = 0u; r < N; ++r) {
        for (uint32_t i = 0u; i < hd; ++i) {
            float e = fabsf((Y[(size_t)r * hd + i] + mu[i]) - Y_nomu[(size_t)r * hd + i]);
            if (e > max_diff) max_diff = e;
        }
    }
    CHECK(max_diff < 1e-5f);

    printf("  codec_snr_full: Q4=%.2f Q3=%.2f Q2-H8=%.2f Q2-LSQ=%.2f Q2-RMS=%.2f (no-mu Q2-H8=%.2f) dB\n",
           snr[0], snr[1], snr[2], snr[3], snr[4], snr_nomu);
    free(X); free(Y); free(Y_nomu); free(mu);
}

static void test_xgv1_hostile(void) {
    XenoXgv1Record recs[2];
    float k0[128], v0[128], k1[128], v1[128];
    for (uint32_t i = 0u; i < 128u; ++i) {
        k0[i] = rng_gauss_f32(); v0[i] = rng_gauss_f32();
        k1[i] = rng_gauss_f32(); v1[i] = rng_gauss_f32();
    }
    recs[0].layer_id = 3;  recs[0].n_kv = 2u; recs[0].head_dim = 64u; recs[0].mu_k = k0; recs[0].mu_v = v0;
    recs[1].layer_id = 39; recs[1].n_kv = 2u; recs[1].head_dim = 64u; recs[1].mu_k = k1; recs[1].mu_v = v1;

    XenoXgv1Table tbl;
    tbl.n_records = 2u;
    tbl.flags = XENO_XGV1_FLAG_K | XENO_XGV1_FLAG_V;
    tbl.records = recs;

    uint8_t *buf = NULL;
    size_t len = 0u;
    CHECK(xeno_xgv1_serialize(&tbl, &buf, &len) == 0);
    CHECK(buf && len == 24u + 2u * (12u + 2u * 512u));

    XenoXgv1Table out;
    CHECK(xeno_xgv1_deserialize(buf, len, &out) == 0);
    CHECK(out.n_records == 2u && out.flags == tbl.flags);
    CHECK(out.records[0].layer_id == 3 && out.records[1].layer_id == 39);
    CHECK(memcmp(out.records[0].mu_k, k0, sizeof(k0)) == 0);
    CHECK(memcmp(out.records[1].mu_v, v1, sizeof(v1)) == 0);
    xeno_xgv1_free(&out);

    /* 1-bit tamper anywhere in payload MUST fail CRC32C */
    uint8_t *bad = (uint8_t *)malloc(len);
    memcpy(bad, buf, len);
    bad[len - 17u] ^= 0x01u;
    CHECK(xeno_xgv1_deserialize(bad, len, &out) == -4);

    /* Bad magic, version, flags, truncated, trailing byte */
    memcpy(bad, buf, len); bad[0] ^= 0xFFu;
    CHECK(xeno_xgv1_deserialize(bad, len, &out) == -2);
    memcpy(bad, buf, len); bad[4] = 99u;
    CHECK(xeno_xgv1_deserialize(bad, len, &out) == -2);
    memcpy(bad, buf, len); bad[12] = 0x04u;
    CHECK(xeno_xgv1_deserialize(bad, len, &out) == -2);
    CHECK(xeno_xgv1_deserialize(buf, len - 1u, &out) == -3);
    CHECK(xeno_xgv1_deserialize(buf, 8u, &out) == -1);

    /* NaN payload with valid CRC32C MUST be rejected (-7) */
    memcpy(bad, buf, len);
    float nan_v = (float)(0.0 / 0.0);
    memcpy(bad + XENO_XGV1_HDR_SZ + XENO_XGV1_REC_HDR, &nan_v, sizeof(float));
    uint32_t new_crc = crc32c(0u, bad + XENO_XGV1_HDR_SZ, len - XENO_XGV1_HDR_SZ);
    xeno_xgv1_wr_u32(bad + 20u, new_crc);
    CHECK(xeno_xgv1_deserialize(bad, len, &out) == -7);

    free(bad);
    free(buf);
}

static void test_rope_prefix_gauge_shift(void) {
    /* 1. Gemma 4 global K=V proportional RoPE: head_dim=640, rot_dim=128, rope_dim_full=512, base=1e6 */
    const uint32_t n_rows = 4u;
    const uint32_t hd = 640u, rd = 128u, full_rd = 512u;
    const double base_g4 = 1000000.0;
    const int64_t p0 = 29, delta = 137;
    const uint32_t half = rd / 2u;

    float *raw = (float *)malloc((size_t)n_rows * hd * sizeof(float));
    float *k_p0 = (float *)malloc((size_t)n_rows * hd * sizeof(float));
    float *k_p1 = (float *)malloc((size_t)n_rows * hd * sizeof(float));
    float *k_sh = (float *)malloc((size_t)n_rows * hd * sizeof(float));
    float *k_back = (float *)malloc((size_t)n_rows * hd * sizeof(float));
    float *c0 = (float *)malloc((size_t)rd * sizeof(float));
    float *s0 = (float *)malloc((size_t)rd * sizeof(float));
    float *c1 = (float *)malloc((size_t)rd * sizeof(float));
    float *s1 = (float *)malloc((size_t)rd * sizeof(float));
    CHECK(raw && k_p0 && k_p1 && k_sh && k_back && c0 && s0 && c1 && s1);

    for (size_t i = 0u; i < (size_t)n_rows * hd; ++i) raw[i] = (float)rng_gauss_f32();
    for (uint32_t j = 0u; j < half; ++j) {
        double inv_f = pow(base_g4, -2.0 * (double)j / (double)full_rd);
        c0[j] = c0[j + half] = (float)cos((double)p0 * inv_f);
        s0[j] = s0[j + half] = (float)sin((double)p0 * inv_f);
        c1[j] = c1[j + half] = (float)cos((double)(p0 + delta) * inv_f);
        s1[j] = s1[j + half] = (float)sin((double)(p0 + delta) * inv_f);
    }
    for (uint32_t r = 0u; r < n_rows; ++r) {
        CHECK(xeno_kv_rope_apply_f32(raw + (size_t)r * hd, c0, s0, hd, rd, k_p0 + (size_t)r * hd) == 0);
        CHECK(xeno_kv_rope_apply_f32(raw + (size_t)r * hd, c1, s1, hd, rd, k_p1 + (size_t)r * hd) == 0);
    }

    CHECK(xeno_kv_shift_rope_prefix_f32(k_p0, n_rows, hd, rd, full_rd, base_g4, delta, k_sh) == 0);
    float max_err = 0.0f;
    for (uint32_t r = 0u; r < n_rows; ++r) {
        for (uint32_t j = 0u; j < rd; ++j) {
            float e = fabsf(k_sh[(size_t)r * hd + j] - k_p1[(size_t)r * hd + j]);
            if (e > max_err) max_err = e;
        }
        /* Suffix [128, 640) MUST be 100% bit-for-bit untouched */
        CHECK(memcmp(k_sh + (size_t)r * hd + rd, k_p0 + (size_t)r * hd + rd, (size_t)(hd - rd) * sizeof(float)) == 0);
    }
    CHECK(max_err < 1e-5f);

    /* In-place + exact invertibility (+delta then -delta) */
    memcpy(k_back, k_sh, (size_t)n_rows * hd * sizeof(float));
    CHECK(xeno_kv_shift_rope_prefix_f32(k_back, n_rows, hd, rd, full_rd, base_g4, -delta, k_back) == 0);
    float inv_err = 0.0f;
    for (uint32_t r = 0u; r < n_rows; ++r) {
        for (uint32_t j = 0u; j < rd; ++j) {
            float e = fabsf(k_back[(size_t)r * hd + j] - k_p0[(size_t)r * hd + j]);
            if (e > inv_err) inv_err = e;
        }
        CHECK(memcmp(k_back + (size_t)r * hd + rd, k_p0 + (size_t)r * hd + rd, (size_t)(hd - rd) * sizeof(float)) == 0);
    }
    CHECK(inv_err < 1e-5f);

    /* Zero-shift MUST be bit-exact */
    CHECK(xeno_kv_shift_rope_prefix_f32(k_p0, n_rows, hd, rd, full_rd, base_g4, 0, k_back) == 0);
    CHECK(memcmp(k_back, k_p0, (size_t)n_rows * hd * sizeof(float)) == 0);

    /* 2. Standard Partial-RoPE (rope_dim_full=0 => denom=rot_dim): Qwen4 64/256 */
    const uint32_t q_hd = 256u, q_rd = 64u, q_half = 32u;
    float q_raw[256], q_p0[256], q_p1[256], q_sh[256], qc0[64], qs0[64], qc1[64], qs1[64];
    for (uint32_t j = 0u; j < q_hd; ++j) q_raw[j] = (float)rng_gauss_f32();
    for (uint32_t j = 0u; j < q_half; ++j) {
        double inv_f = pow(10000.0, -2.0 * (double)j / (double)q_rd);
        qc0[j] = qc0[j + q_half] = (float)cos(11.0 * inv_f);
        qs0[j] = qs0[j + q_half] = (float)sin(11.0 * inv_f);
        qc1[j] = qc1[j + q_half] = (float)cos((11.0 + 73.0) * inv_f);
        qs1[j] = qs1[j + q_half] = (float)sin((11.0 + 73.0) * inv_f);
    }
    CHECK(xeno_kv_rope_apply_f32(q_raw, qc0, qs0, q_hd, q_rd, q_p0) == 0);
    CHECK(xeno_kv_rope_apply_f32(q_raw, qc1, qs1, q_hd, q_rd, q_p1) == 0);
    CHECK(xeno_kv_shift_rope_prefix_f32(q_p0, 1u, q_hd, q_rd, 0u, 10000.0, 73, q_sh) == 0);
    float q_err = 0.0f;
    for (uint32_t j = 0u; j < q_rd; ++j) {
        float e = fabsf(q_sh[j] - q_p1[j]);
        if (e > q_err) q_err = e;
    }
    CHECK(q_err < 1e-5f);
    CHECK(memcmp(q_sh + q_rd, q_p0 + q_rd, (size_t)(q_hd - q_rd) * sizeof(float)) == 0);

    /* 3. Rotated-domain shift (Block-64 FWHT + Rademacher) preserving rotated suffix bit-for-bit */
    const uint64_t seed = 0x58454E4FULL;
    float *k_rot_in = (float *)malloc((size_t)n_rows * hd * sizeof(float));
    float *k_rot_out = (float *)malloc((size_t)n_rows * hd * sizeof(float));
    CHECK(k_rot_in && k_rot_out);
    memcpy(k_rot_in, k_p0, (size_t)n_rows * hd * sizeof(float));
    CHECK(xeno_kv_block_rot_fwd_f32(k_rot_in, n_rows, hd, 64u, seed) == 0);
    CHECK(xeno_kv_shift_rope_prefix_rot_f32(k_rot_in, n_rows, hd, rd, full_rd, base_g4, delta, 64u, seed, k_rot_out) == 0);
    for (uint32_t r = 0u; r < n_rows; ++r) {
        CHECK(memcmp(k_rot_out + (size_t)r * hd + rd, k_rot_in + (size_t)r * hd + rd, (size_t)(hd - rd) * sizeof(float)) == 0);
    }
    CHECK(xeno_kv_block_rot_inv_f32(k_rot_out, n_rows, hd, 64u, seed) == 0);
    float rot_err = 0.0f;
    for (uint32_t r = 0u; r < n_rows; ++r) {
        for (uint32_t j = 0u; j < rd; ++j) {
            float e = fabsf(k_rot_out[(size_t)r * hd + j] - k_p1[(size_t)r * hd + j]);
            if (e > rot_err) rot_err = e;
        }
    }
    CHECK(rot_err < 2e-5f);

    /* 4. Hostile-arg guards */
    CHECK(xeno_kv_shift_rope_prefix_f32(k_p0, 1u, hd, hd + 2u, full_rd, base_g4, 1, k_sh) == -1);
    CHECK(xeno_kv_shift_rope_prefix_f32(k_p0, 1u, hd, 127u, full_rd, base_g4, 1, k_sh) == -1);
    CHECK(xeno_kv_shift_rope_prefix_f32(k_p0, 1u, hd, rd, full_rd, 0.0, 1, k_sh) == -1);
    CHECK(xeno_kv_shift_rope_prefix_f32(k_p0, 1u, hd, rd, 64u, base_g4, 1, k_sh) == -1);
    CHECK(xeno_kv_shift_rope_prefix_rot_f32(k_p0, 1u, hd, rd, full_rd, base_g4, 1, 96u, seed, k_sh) == -1);
    CHECK(xeno_kv_shift_rope_prefix_rot_f32(k_p0, 1u, hd, rd, full_rd, base_g4, 1, 0u, seed, k_sh) == 0);

    free(k_rot_out); free(k_rot_in);
    free(s1); free(c1); free(s0); free(c0);
    free(k_back); free(k_sh); free(k_p1); free(k_p0); free(raw);
}

static void test_fp4_e2m1_g16(void) {
    CHECK(sizeof(XenoKvFp4G16Block) == 9u);
    CHECK(fabs(xeno_kv_codec_bpe(XENO_KV_CODEC_FP4_E2M1_G16) - 4.50) < 1e-9);

    /* All 16 IEEE FP4 E2M1 nibbles */
    static const float E2M1_REF[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    for (uint8_t nib = 0u; nib < 16u; ++nib) {
        const float v = xeno_kv_e2m1_dequant_f32(nib);
        CHECK(v == E2M1_REF[nib]);
        uint32_t vb, rb;
        memcpy(&vb, &v, 4u);
        memcpy(&rb, &E2M1_REF[nib], 4u);
        CHECK(vb == rb);
        const uint8_t q = xeno_kv_e2m1_quant_u8(v);
        if ((nib & 7u) == 0u) CHECK(q == 0u);
        else CHECK(q == nib);
    }
    /* NaN, zero, negative-zero, and midpoint checks */
    const float nan_v = (float)(0.0 / 0.0);
    CHECK(xeno_kv_e2m1_quant_u8(nan_v) == 0u);
    CHECK(xeno_kv_e2m1_quant_u8(0.0f) == 0u);
    CHECK(xeno_kv_e2m1_quant_u8(-0.0f) == 0u);
    CHECK(xeno_kv_e2m1_quant_u8(-0.1f) == 0u);
    CHECK(xeno_kv_e2m1_quant_u8(-0.25f) == 9u);
    CHECK(xeno_kv_e2m1_quant_u8(0.24f) == 0u);
    CHECK(xeno_kv_e2m1_quant_u8(0.25f) == 1u);
    CHECK(xeno_kv_e2m1_quant_u8(0.75f) == 2u);
    CHECK(xeno_kv_e2m1_quant_u8(1.25f) == 3u);
    CHECK(xeno_kv_e2m1_quant_u8(1.75f) == 4u);
    CHECK(xeno_kv_e2m1_quant_u8(2.5f) == 5u);
    CHECK(xeno_kv_e2m1_quant_u8(3.5f) == 6u);
    CHECK(xeno_kv_e2m1_quant_u8(5.0f) == 7u);
    CHECK(xeno_kv_e2m1_quant_u8(-99.0f) == 15u);

    /* All 128 unsigned 7-bit E4M3 scale codes: finite, non-negative, strictly monotone */
    float prev = -1.0f;
    for (uint8_t c = 0u; c < 128u; ++c) {
        const float sc = xeno_kv_e4m3_scale_unpack_f32(c);
        CHECK(isfinite(sc) && sc >= 0.0f && sc > prev);
        prev = sc;
        if (c == 0u) CHECK(sc == 0.0f);
        if (c == 127u) CHECK(sc == 480.0f);
        if (c >= 1u) CHECK(xeno_kv_e4m3_scale_pack_u8(sc) == c);
    }
    CHECK(xeno_kv_e4m3_scale_pack_u8(0.0f) == 0u);
    CHECK(xeno_kv_e4m3_scale_pack_u8(-0.0f) == 0u);
    CHECK(xeno_kv_e4m3_scale_pack_u8(-3.0f) == 0u);
    CHECK(xeno_kv_e4m3_scale_pack_u8(nan_v) == 0u);
    CHECK(xeno_kv_e4m3_scale_pack_u8((float)(1.0 / 0.0)) == 127u);
    CHECK(xeno_kv_e4m3_scale_pack_u8(1000.0f) == 127u);
    CHECK(xeno_kv_e4m3_scale_pack_u8(1e-6f) == 1u);

    /* Pack/unpack edge cases */
    XenoKvFp4G16Block blk;
    float in16[16], out16[16];
    for (uint32_t j = 0u; j < 16u; ++j) in16[j] = (j & 1u) ? -0.0f : 0.0f;
    xeno_kv_fp4_g16_pack_block_f32(in16, &blk);
    CHECK(blk.scale_e4m3 == 0u);
    xeno_kv_fp4_g16_unpack_block_f32(&blk, out16);
    for (uint32_t j = 0u; j < 16u; ++j) CHECK(out16[j] == 0.0f);

    /* Outlier + NaN + subnormal block must stay finite */
    for (uint32_t j = 0u; j < 16u; ++j) in16[j] = 1e-38f * (float)(j + 1u);
    in16[0] = 2880.0f;
    in16[1] = -2880.0f;
    in16[2] = nan_v;
    xeno_kv_fp4_g16_pack_block_f32(in16, &blk);
    CHECK(blk.scale_e4m3 == 127u);
    xeno_kv_fp4_g16_unpack_block_f32(&blk, out16);
    CHECK(out16[0] == 2880.0f && out16[1] == -2880.0f && out16[2] == 0.0f);
    for (uint32_t j = 0u; j < 16u; ++j) CHECK(isfinite(out16[j]));

    /* Round-trip subnormal-only block stays finite */
    for (uint32_t j = 0u; j < 16u; ++j) in16[j] = (j % 2u == 0u ? 1.0f : -1.0f) * 1e-40f;
    xeno_kv_fp4_g16_pack_block_f32(in16, &blk);
    xeno_kv_fp4_g16_unpack_block_f32(&blk, out16);
    for (uint32_t j = 0u; j < 16u; ++j) CHECK(isfinite(out16[j]) && out16[j] == 0.0f);

    /* head_dim=16 valid, head_dim=20 rejected */
    float row16[16], row16_out[16], row20[20], row20_out[20];
    for (uint32_t j = 0u; j < 16u; ++j) row16[j] = rng_gauss_f32() * 2.0f;
    for (uint32_t j = 0u; j < 20u; ++j) row20[j] = rng_gauss_f32();
    CHECK(xeno_kv_gauge_quant_dequant_f32(row16, NULL, row16_out, 1u, 16u, XENO_KV_CODEC_FP4_E2M1_G16, 0u, 0u, 0) == 0);
    CHECK(xeno_kv_gauge_quant_dequant_f32(row20, NULL, row20_out, 1u, 20u, XENO_KV_CODEC_FP4_E2M1_G16, 0u, 0u, 0) == -1);

    /* Gauge round-trip SNR with/without mu + FWHT64 */
    const uint32_t N = 256u, hd = 128u;
    float *X = (float *)malloc((size_t)N * hd * sizeof(float));
    float *Y_raw = (float *)malloc((size_t)N * hd * sizeof(float));
    float *Y_rot = (float *)malloc((size_t)N * hd * sizeof(float));
    float *mu = (float *)malloc((size_t)hd * sizeof(float));
    CHECK(X && Y_raw && Y_rot && mu);
    for (uint32_t i = 0u; i < hd; ++i) mu[i] = 8.0f + rng_gauss_f32() * 2.0f;
    for (uint32_t r = 0u; r < N; ++r) {
        for (uint32_t i = 0u; i < hd; ++i) X[(size_t)r * hd + i] = mu[i] + rng_gauss_f32();
    }
    CHECK(xeno_kv_gauge_quant_dequant_f32(X, NULL, Y_raw, N, hd, XENO_KV_CODEC_FP4_E2M1_G16, 0u, 0u, 0) == 0);
    CHECK(xeno_kv_gauge_quant_dequant_f32(X, mu, Y_rot, N, hd, XENO_KV_CODEC_FP4_E2M1_G16, 64u, 0x58454E4FULL, 1) == 0);
    const double snr_raw = sqnr_db(X, Y_raw, (size_t)N * hd);
    const double snr_rot = sqnr_db(X, Y_rot, (size_t)N * hd);
    CHECK(snr_raw > 14.0);
    CHECK(snr_rot > snr_raw + 5.0);
    printf("  fp4_e2m1_g16_snr: raw=%.2f mu+FWHT64=%.2f dB\n", snr_raw, snr_rot);
    free(X); free(Y_raw); free(Y_rot); free(mu);
}

int main(void) {
    printf("=== test_kv_gauge (AVX2=%d) ===\n", XENO_KVG_USE_AVX2);
    test_rope_full_and_partial();
    test_nope_softmax_invariance_and_identity_a();
    test_block_fwht_partial_rope_decoupling();
    test_codecs_and_gauge_roundtrip();
    test_fp4_e2m1_g16();
    test_xgv1_hostile();
    test_rope_prefix_gauge_shift();
    printf("RESULTS: checks=%d fails=%d\n", g_checks, g_fails);
    return (g_fails == 0) ? 0 : 1;
}
