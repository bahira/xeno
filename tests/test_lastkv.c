/*
 * tests/test_lastkv.c — Verification & benchmark for core/xeno_lastkv.h
 * SPDX-License-Identifier: MIT
 *
 * Uses explicit CHECK() macros (never <assert.h>) so -DNDEBUG runs every check.
 * 100% portable C99 (Win32 MinGW64 / Linux / macOS).
 */

#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "xeno_lastkv.h"

static int g_fails = 0;
#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));  \
            g_fails++;                                                         \
        }                                                                      \
    } while (0)

static uint64_t g_rng = 0x123456789ABCDEF0ULL;
static float rng_f32(float lo, float hi) {
    uint64_t z = (g_rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= (z >> 31);
    return (float)((double)lo + ((double)(z >> 11) / 9007199254740992.0) * ((double)hi - (double)lo));
}

static double now_us(void) {
#if defined(_WIN32)
    return (double)clock() * 1e6 / (double)CLOCKS_PER_SEC;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
#endif
}

static void ref_materialized_attend(
    const float *q, uint32_t t_q, uint32_t d_h, float attn_scale,
    const float *old_k, const float *old_v, uint32_t n_old, float deep_v_scale,
    const float *prev_k, const float *prev_v, uint32_t n_prev,
    const float *curr_k, const float *curr_v, uint32_t n_curr,
    float *out
) {
    const uint32_t total = n_old + n_prev + n_curr;
    double *scores = (double *)malloc((size_t)total * sizeof(double));
    const uint32_t curr_off = n_curr - t_q;

    for (uint32_t r = 0u; r < t_q; ++r) {
        const float *qr = q + (size_t)r * d_h;
        double mx = -DBL_MAX;
        uint32_t pos = 0u;
        for (uint32_t t = 0u; t < n_old; ++t, ++pos) {
            double dot = 0.0;
            for (uint32_t j = 0u; j < d_h; ++j) dot += (double)qr[j] * (double)old_k[(size_t)t * d_h + j];
            scores[pos] = dot * (double)attn_scale;
            if (scores[pos] > mx) mx = scores[pos];
        }
        for (uint32_t t = 0u; t < n_prev; ++t, ++pos) {
            double dot = 0.0;
            for (uint32_t j = 0u; j < d_h; ++j) dot += (double)qr[j] * (double)prev_k[(size_t)t * d_h + j];
            scores[pos] = dot * (double)attn_scale;
            if (scores[pos] > mx) mx = scores[pos];
        }
        for (uint32_t t = 0u; t < n_curr; ++t, ++pos) {
            if (t > curr_off + r) {
                scores[pos] = -DBL_MAX;
            } else {
                double dot = 0.0;
                for (uint32_t j = 0u; j < d_h; ++j) dot += (double)qr[j] * (double)curr_k[(size_t)t * d_h + j];
                scores[pos] = dot * (double)attn_scale;
                if (scores[pos] > mx) mx = scores[pos];
            }
        }
        double sum = 0.0;
        for (uint32_t p = 0u; p < total; ++p) {
            scores[p] = (scores[p] > -DBL_MAX * 0.5) ? exp(scores[p] - mx) : 0.0;
            sum += scores[p];
        }
        for (uint32_t j = 0u; j < d_h; ++j) {
            double acc = 0.0;
            uint32_t p = 0u;
            for (uint32_t t = 0u; t < n_old; ++t, ++p)
                acc += scores[p] * ((double)deep_v_scale * (double)old_v[(size_t)t * d_h + j]);
            for (uint32_t t = 0u; t < n_prev; ++t, ++p)
                acc += scores[p] * (double)prev_v[(size_t)t * d_h + j];
            for (uint32_t t = 0u; t < n_curr; ++t, ++p)
                acc += scores[p] * (double)curr_v[(size_t)t * d_h + j];
            out[(size_t)r * d_h + j] = (float)(acc / sum);
        }
    }
    free(scores);
}

static void test_blend_and_rmsnorm(void) {
    const uint32_t dims[2] = {64u, 71u};
    const uint32_t n_tok = 19u;
    double max_err_blend = 0.0;
    double max_err_rms = 0.0;

    for (int di = 0; di < 2; ++di) {
        uint32_t D = dims[di];
        size_t n = (size_t)n_tok * D;
        float *sk = (float *)malloc(n * sizeof(float));
        float *sv = (float *)malloc(n * sizeof(float));
        float *lk = (float *)malloc(n * sizeof(float));
        float *lv = (float *)malloc(n * sizeof(float));
        float *ok = (float *)malloc(n * sizeof(float));
        float *ov = (float *)malloc(n * sizeof(float));
        for (size_t i = 0; i < n; ++i) {
            sk[i] = rng_f32(-2.0f, 2.0f);
            sv[i] = rng_f32(-2.0f, 2.0f);
            lk[i] = rng_f32(-2.0f, 2.0f);
            lv[i] = rng_f32(-2.0f, 2.0f);
        }
        float alpha_logit = 0.73f, ks = 1.42f, vs = 0.21f;
        xeno_lastkv_fused_blend_f32(sk, sv, lk, lv, alpha_logit, ks, vs, n_tok, D, ok, ov);
        double a = 1.0 / (1.0 + exp(-(double)alpha_logit));
        for (size_t i = 0; i < n; ++i) {
            double ek = a * ((double)ks * sk[i]) + (1.0 - a) * lk[i];
            double ev = a * ((double)vs * sv[i]) + (1.0 - a) * lv[i];
            double dk = fabs((double)ok[i] - ek);
            double dv = fabs((double)ov[i] - ev);
            if (dk > max_err_blend) max_err_blend = dk;
            if (dv > max_err_blend) max_err_blend = dv;
        }

        /* RMSNorm check (including zero vector) */
        float *w = (float *)malloc(D * sizeof(float));
        float *rms_out = (float *)malloc(D * sizeof(float));
        float *zeros = (float *)calloc(D, sizeof(float));
        for (uint32_t j = 0; j < D; ++j) w[j] = rng_f32(0.5f, 1.5f);
        xeno_lastkv_rmsnorm_f32(sk, w, D, 1e-5f, rms_out);
        double ss = 0.0;
        for (uint32_t j = 0; j < D; ++j) ss += (double)sk[j] * sk[j];
        double inv = 1.0 / sqrt(ss / (double)D + 1e-5);
        for (uint32_t j = 0; j < D; ++j) {
            double e = fabs((double)rms_out[j] - (double)sk[j] * inv * w[j]);
            if (e > max_err_rms) max_err_rms = e;
        }
        xeno_lastkv_rmsnorm_f32(zeros, w, D, 1e-5f, rms_out);
        for (uint32_t j = 0; j < D; ++j) CHECK(isfinite(rms_out[j]) && rms_out[j] == 0.0f, "rmsnorm zero failed");

        free(sk); free(sv); free(lk); free(lv); free(ok); free(ov);
        free(w); free(rms_out); free(zeros);
    }
    CHECK(max_err_blend < 1e-5, "fused_blend max_err >= 1e-5");
    CHECK(max_err_rms < 1e-5, "rmsnorm max_err >= 1e-5");
    printf("[OK] test_blend_and_rmsnorm: max_err_blend=%.2e max_err_rms=%.2e\n",
           max_err_blend, max_err_rms);
}

static double check_shared_v_case(
    const char *label, uint32_t t_q, uint32_t d_h,
    uint32_t n_old, uint32_t n_prev, uint32_t n_curr, float dvs
) {
    float *q = (float *)malloc((size_t)t_q * d_h * sizeof(float));
    float *ok = n_old ? (float *)malloc((size_t)n_old * d_h * sizeof(float)) : NULL;
    float *ov = n_old ? (float *)malloc((size_t)n_old * d_h * sizeof(float)) : NULL;
    float *pk = n_prev ? (float *)malloc((size_t)n_prev * d_h * sizeof(float)) : NULL;
    float *pv = n_prev ? (float *)malloc((size_t)n_prev * d_h * sizeof(float)) : NULL;
    float *ck = (float *)malloc((size_t)n_curr * d_h * sizeof(float));
    float *cv = (float *)malloc((size_t)n_curr * d_h * sizeof(float));
    float *got = (float *)malloc((size_t)t_q * d_h * sizeof(float));
    float *ref = (float *)malloc((size_t)t_q * d_h * sizeof(float));

    for (size_t i = 0; i < (size_t)t_q * d_h; ++i) q[i] = rng_f32(-1.0f, 1.0f);
    for (size_t i = 0; i < (size_t)n_old * d_h; ++i) { ok[i] = rng_f32(-1.0f, 1.0f); ov[i] = rng_f32(-1.0f, 1.0f); }
    for (size_t i = 0; i < (size_t)n_prev * d_h; ++i) { pk[i] = rng_f32(-1.0f, 1.0f); pv[i] = rng_f32(-1.0f, 1.0f); }
    for (size_t i = 0; i < (size_t)n_curr * d_h; ++i) { ck[i] = rng_f32(-1.0f, 1.0f); cv[i] = rng_f32(-1.0f, 1.0f); }

    float scale = (float)(1.0 / sqrt((double)d_h));
    int rc = xeno_lastkv_attend_shared_v_f32(
        q, t_q, d_h, scale, ok, ov, n_old, dvs, pk, pv, n_prev, ck, cv, n_curr, got
    );
    CHECK(rc == 0, "attend_shared_v returned error");
    ref_materialized_attend(
        q, t_q, d_h, scale, ok, ov, n_old, dvs, pk, pv, n_prev, ck, cv, n_curr, ref
    );
    double max_err = 0.0;
    for (size_t i = 0; i < (size_t)t_q * d_h; ++i) {
        double e = fabs((double)got[i] - (double)ref[i]);
        if (e > max_err) max_err = e;
    }
    CHECK(max_err < 1e-5, label);
    free(q); free(ok); free(ov); free(pk); free(pv); free(ck); free(cv); free(got); free(ref);
    return max_err;
}

static void test_shared_v_and_memory(void) {
    double e1 = check_shared_v_case("decode_t1", 1u, 64u, 256u, 64u, 17u, 0.18f);
    double e2 = check_shared_v_case("partial_prefill", 13u, 64u, 128u, 64u, 29u, 0.35f);
    double e3 = check_shared_v_case("first_chunk", 32u, 64u, 0u, 0u, 32u, 0.25f);
    double e4 = check_shared_v_case("neg_scale", 5u, 71u, 64u, 16u, 9u, -0.75f);
    double e5 = check_shared_v_case("zero_scale", 3u, 64u, 64u, 16u, 5u, 0.0f);
    double max_e = e1;
    if (e2 > max_e) max_e = e2;
    if (e3 > max_e) max_e = e3;
    if (e4 > max_e) max_e = e4;
    if (e5 > max_e) max_e = e5;
    printf("[OK] test_shared_v_online_softmax: max_err=%.2e\n", max_e);

    XenoLastKvMemoryStats st;
    int rc = xeno_lastkv_memory_stats(32u, 8u, 128u, 1024u, 131072u, 2u, &st);
    CHECK(rc == 0, "memory_stats failed");
    CHECK(st.standard_full_kv_bytes == 17179869184ULL, "std 128K bytes != 16 GiB");
    CHECK(st.lastkv_hot_ring_bytes == 268435456ULL, "hot ring != 256 MiB");
    CHECK(st.lastkv_cold_deep_bytes == 532676608ULL, "cold deep != 508 MiB");
    CHECK(st.cold_l4_savings_x == 32.0, "cold_l4_savings_x != 32.0");
    printf("[OK] test_memory_stats_128k: std=%.2f GiB lastkv=%.1f MiB ratio=%.2fx cold_l4=%.1fx\n",
           (double)st.standard_full_kv_bytes / (1024.0 * 1024.0 * 1024.0),
           (double)st.lastkv_total_bytes / (1024.0 * 1024.0),
           st.compression_ratio, st.cold_l4_savings_x);
}

static void run_bench(void) {
    const uint32_t D = 128u, n_old = 1024u, n_prev = 256u, n_curr = 64u;
    const uint32_t iters = 200u;
    float *sk = (float *)malloc((size_t)n_prev * D * sizeof(float));
    float *sv = (float *)malloc((size_t)n_prev * D * sizeof(float));
    float *lk = (float *)malloc((size_t)n_prev * D * sizeof(float));
    float *lv = (float *)malloc((size_t)n_prev * D * sizeof(float));
    float *okb = (float *)malloc((size_t)n_prev * D * sizeof(float));
    float *ovb = (float *)malloc((size_t)n_prev * D * sizeof(float));
    float *q = (float *)malloc((size_t)D * sizeof(float));
    float *old_k = (float *)malloc((size_t)n_old * D * sizeof(float));
    float *old_v = (float *)malloc((size_t)n_old * D * sizeof(float));
    float *curr_k = (float *)malloc((size_t)n_curr * D * sizeof(float));
    float *curr_v = (float *)malloc((size_t)n_curr * D * sizeof(float));
    float *out = (float *)malloc((size_t)D * sizeof(float));

    for (size_t i = 0; i < (size_t)n_prev * D; ++i) { sk[i] = sv[i] = lk[i] = lv[i] = rng_f32(-1.0f, 1.0f); }
    for (size_t i = 0; i < (size_t)n_old * D; ++i) { old_k[i] = old_v[i] = rng_f32(-1.0f, 1.0f); }
    for (size_t i = 0; i < (size_t)n_curr * D; ++i) { curr_k[i] = curr_v[i] = rng_f32(-1.0f, 1.0f); }
    for (uint32_t j = 0; j < D; ++j) q[j] = rng_f32(-1.0f, 1.0f);

    volatile float sink = 0.0f;
    double t0 = now_us();
    for (uint32_t i = 0; i < iters; ++i) {
        sk[0] = (float)(i & 7u) * 0.01f;
        xeno_lastkv_fused_blend_f32(sk, sv, lk, lv, 0.5f, 1.1f, 0.2f, n_prev, D, okb, ovb);
        sink += okb[i % n_prev] + ovb[i % n_prev];
    }
    double blend_us = (now_us() - t0) / (double)iters;

    float scale = (float)(1.0 / sqrt((double)D));
    t0 = now_us();
    for (uint32_t i = 0; i < iters; ++i) {
        q[0] = (float)(i & 7u) * 0.01f;
        xeno_lastkv_attend_shared_v_f32(q, 1u, D, scale, old_k, old_v, n_old, 0.2f, okb, ovb, n_prev, curr_k, curr_v, n_curr, out);
        sink += out[i % D];
    }
    double sv_us = (now_us() - t0) / (double)iters;
    (void)sink;

    double max_err = check_shared_v_case("bench_verify", 1u, D, 256u, 64u, 16u, 0.2f);
    printf("BENCH_LASTKV_C99 simd=%s blend_us=%.2f shared_v_us=%.2f max_err=%.2e\n",
           XENO_LASTKV_USE_AVX2 ? "AVX2" : "SCALAR", blend_us, sv_us, max_err);

    free(sk); free(sv); free(lk); free(lv); free(okb); free(ovb);
    free(q); free(old_k); free(old_v); free(curr_k); free(curr_v); free(out);
}

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "--bench") == 0) {
        run_bench();
        return g_fails ? 1 : 0;
    }
    test_blend_and_rmsnorm();
    test_shared_v_and_memory();
    if (g_fails == 0) {
        printf("PASS: test_lastkv (%s)\n", XENO_LASTKV_USE_AVX2 ? "AVX2" : "SCALAR");
        return 0;
    }
    fprintf(stderr, "FAIL: test_lastkv (%d failures)\n", g_fails);
    return 1;
}
