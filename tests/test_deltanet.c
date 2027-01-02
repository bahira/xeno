/*
 * tests/test_deltanet.c — Standalone verification & benchmark for core/xeno_deltanet.h
 *
 * SPDX-License-Identifier: MIT
 * No <assert.h>: explicit CHECK() macro safe under -DNDEBUG.
 */

#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "xeno_deltanet.h"

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL: %s (line %d)\n", (msg), __LINE__); \
        return 1; \
    } \
} while (0)

static double now_ms(void) {
#if defined(_WIN32)
    return (double)clock() * 1000.0 / (double)CLOCKS_PER_SEC;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
#endif
}

static uint64_t splitmix64(uint64_t *s) {
    uint64_t z = (*s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static float randf(uint64_t *s, float scale) {
    double u = (double)(splitmix64(s) >> 11) * (1.0 / 9007199254740992.0);
    return (float)((u * 2.0 - 1.0) * (double)scale);
}

/* Independent FP64 reference matching HuggingFace Qwen3_5GatedDeltaNet */
static void ref_deltanet_step_f64(
    const float *mixed_qkv,
    double      *conv_state,
    const float *conv_w,
    const float *a_in,
    const float *b_in,
    const float *A_log,
    const float *dt_bias,
    const float *z_in,
    const float *norm_w,
    double       norm_eps,
    double      *rec_state,
    double      *out,
    uint32_t     Hk,
    uint32_t     Hv,
    uint32_t     Dk,
    uint32_t     Dv,
    uint32_t     L_conv
) {
    const size_t key_dim = (size_t)Hk * (size_t)Dk;
    const size_t val_dim = (size_t)Hv * (size_t)Dv;
    const size_t D_conv = (size_t)2u * key_dim + val_dim;
    double *qkv = (double *)malloc(D_conv * sizeof(double));
    double *q = (double *)malloc((size_t)Dk * sizeof(double));
    double *k = (double *)malloc((size_t)Dk * sizeof(double));
    double *kvm = (double *)malloc((size_t)Dv * sizeof(double));
    double *del = (double *)malloc((size_t)Dv * sizeof(double));
    double *o_raw = (double *)malloc((size_t)Dv * sizeof(double));
    if (!qkv || !q || !k || !kvm || !del || !o_raw) exit(2);

    for (size_t c = 0u; c < D_conv; ++c) {
        double *st = conv_state + c * (size_t)L_conv;
        const float *w = conv_w + c * (size_t)L_conv;
        double acc = 0.0;
        for (uint32_t p = 0u; p + 1u < L_conv; ++p) {
            st[p] = st[p + 1u];
            acc += st[p] * (double)w[p];
        }
        st[L_conv - 1u] = (double)mixed_qkv[c];
        acc += (double)mixed_qkv[c] * (double)w[L_conv - 1u];
        qkv[c] = acc / (1.0 + exp(-acc));
    }

    const uint32_t group = Hv / Hk;
    const double inv_sqrt_dk = 1.0 / sqrt((double)Dk);
    for (uint32_t h = 0u; h < Hv; ++h) {
        uint32_t hk = h / group;
        const double *qr = qkv + (size_t)hk * Dk;
        const double *kr = qkv + key_dim + (size_t)hk * Dk;
        const double *vr = qkv + 2u * key_dim + (size_t)h * Dv;
        const float *zr = z_in + (size_t)h * Dv;
        double *S = rec_state + (size_t)h * Dk * Dv;

        double q_ss = 0.0, k_ss = 0.0;
        for (uint32_t i = 0u; i < Dk; ++i) {
            q_ss += qr[i] * qr[i];
            k_ss += kr[i] * kr[i];
        }
        double q_inv = (1.0 / sqrt(q_ss + 1e-6)) * inv_sqrt_dk;
        double k_inv = 1.0 / sqrt(k_ss + 1e-6);
        for (uint32_t i = 0u; i < Dk; ++i) {
            q[i] = qr[i] * q_inv;
            k[i] = kr[i] * k_inv;
        }

        double beta = 1.0 / (1.0 + exp(-(double)b_in[h]));
        double x_sp = (double)a_in[h] + (double)dt_bias[h];
        double sp = (x_sp > 20.0) ? x_sp : log1p(exp(x_sp));
        double decay = exp(-exp((double)A_log[h]) * sp);

        for (size_t idx = 0u; idx < (size_t)Dk * Dv; ++idx) S[idx] *= decay;
        for (uint32_t j = 0u; j < Dv; ++j) {
            double s = 0.0;
            for (uint32_t i = 0u; i < Dk; ++i) s += S[(size_t)i * Dv + j] * k[i];
            kvm[j] = s;
            del[j] = (vr[j] - kvm[j]) * beta;
        }
        for (uint32_t i = 0u; i < Dk; ++i) {
            for (uint32_t j = 0u; j < Dv; ++j) {
                S[(size_t)i * Dv + j] += k[i] * del[j];
            }
        }
        double ss = 0.0;
        for (uint32_t j = 0u; j < Dv; ++j) {
            double s = 0.0;
            for (uint32_t i = 0u; i < Dk; ++i) s += S[(size_t)i * Dv + j] * q[i];
            o_raw[j] = s;
            ss += s * s;
        }
        double inv_rms = 1.0 / sqrt(ss / (double)Dv + norm_eps);
        for (uint32_t j = 0u; j < Dv; ++j) {
            double zv = (double)zr[j];
            double silu_z = zv / (1.0 + exp(-zv));
            out[(size_t)h * Dv + j] = (o_raw[j] * inv_rms) * (double)norm_w[j] * silu_z;
        }
    }

    free(qkv); free(q); free(k); free(kvm); free(del); free(o_raw);
}

static int test_geometry(
    const char *label, uint32_t Hk, uint32_t Hv, uint32_t Dk, uint32_t Dv, uint32_t L_conv, int steps, uint64_t seed
) {
    const size_t key_dim = (size_t)Hk * Dk;
    const size_t val_dim = (size_t)Hv * Dv;
    const size_t D_conv = 2u * key_dim + val_dim;
    const size_t rec_n = (size_t)Hv * Dk * Dv;

    float *mixed = (float *)malloc(D_conv * sizeof(float));
    float *conv_st = (float *)malloc(D_conv * L_conv * sizeof(float));
    double *conv_st_ref = (double *)malloc(D_conv * L_conv * sizeof(double));
    float *conv_w = (float *)malloc(D_conv * L_conv * sizeof(float));
    float *a_in = (float *)malloc((size_t)Hv * sizeof(float));
    float *b_in = (float *)malloc((size_t)Hv * sizeof(float));
    float *A_log = (float *)malloc((size_t)Hv * sizeof(float));
    float *dt_bias = (float *)malloc((size_t)Hv * sizeof(float));
    float *z_in = (float *)malloc(val_dim * sizeof(float));
    float *norm_w = (float *)malloc((size_t)Dv * sizeof(float));
    float *rec_st = (float *)malloc(rec_n * sizeof(float));
    double *rec_st_ref = (double *)malloc(rec_n * sizeof(double));
    float *out = (float *)malloc(val_dim * sizeof(float));
    double *out_ref = (double *)malloc(val_dim * sizeof(double));
    CHECK(mixed && conv_st && conv_st_ref && conv_w && a_in && b_in && A_log && dt_bias &&
          z_in && norm_w && rec_st && rec_st_ref && out && out_ref, "malloc failed");

    uint64_t rng = seed;
    for (size_t i = 0; i < D_conv * L_conv; ++i) {
        conv_st[i] = randf(&rng, 0.5f);
        conv_st_ref[i] = (double)conv_st[i];
        conv_w[i] = randf(&rng, 0.2f);
    }
    for (uint32_t h = 0; h < Hv; ++h) {
        a_in[h] = randf(&rng, 1.0f);
        b_in[h] = randf(&rng, 1.0f);
        A_log[h] = randf(&rng, 0.5f) - 1.0f;
        dt_bias[h] = randf(&rng, 0.5f);
    }
    for (uint32_t j = 0; j < Dv; ++j) norm_w[j] = 1.0f + randf(&rng, 0.3f);
    for (size_t i = 0; i < rec_n; ++i) {
        rec_st[i] = randf(&rng, 0.1f);
        rec_st_ref[i] = (double)rec_st[i];
    }

    double max_out = 0.0, max_rec = 0.0, max_conv = 0.0;
    for (int st = 0; st < steps; ++st) {
        for (size_t i = 0; i < D_conv; ++i) mixed[i] = randf(&rng, 0.8f);
        for (size_t i = 0; i < val_dim; ++i) z_in[i] = randf(&rng, 1.0f);
        for (uint32_t h = 0; h < Hv; ++h) { a_in[h] = randf(&rng, 1.0f); b_in[h] = randf(&rng, 1.0f); }

        int rc = xeno_deltanet_decode_step_f32(
            mixed, conv_st, conv_w, a_in, b_in, A_log, dt_bias, z_in, norm_w,
            1e-6f, rec_st, out, Hk, Hv, Dk, Dv, L_conv
        );
        CHECK(rc == 0, "xeno_deltanet_decode_step_f32 rc != 0");

        ref_deltanet_step_f64(
            mixed, conv_st_ref, conv_w, a_in, b_in, A_log, dt_bias, z_in, norm_w,
            1e-6, rec_st_ref, out_ref, Hk, Hv, Dk, Dv, L_conv
        );

        for (size_t i = 0; i < val_dim; ++i) {
            double e = fabs((double)out[i] - out_ref[i]);
            if (e > max_out) max_out = e;
        }
        for (size_t i = 0; i < rec_n; ++i) {
            double e = fabs((double)rec_st[i] - rec_st_ref[i]);
            if (e > max_rec) max_rec = e;
        }
        for (size_t i = 0; i < D_conv * L_conv; ++i) {
            double e = fabs((double)conv_st[i] - conv_st_ref[i]);
            if (e > max_conv) max_conv = e;
        }
    }

    printf("[OK] %s (%d steps): max_out=%.3e max_rec=%.3e max_conv=%.3e\n",
           label, steps, max_out, max_rec, max_conv);
    CHECK(max_out < 1e-5, "deltanet out parity exceeded 1e-5");
    CHECK(max_rec < 1e-5, "deltanet rec_state parity exceeded 1e-5");
    CHECK(max_conv < 1e-5, "deltanet conv_state parity exceeded 1e-5");

    free(mixed); free(conv_st); free(conv_st_ref); free(conv_w);
    free(a_in); free(b_in); free(A_log); free(dt_bias);
    free(z_in); free(norm_w); free(rec_st); free(rec_st_ref);
    free(out); free(out_ref);
    return 0;
}

static int test_rmsnorm_1pw(void) {
    const uint32_t dims[2] = {1024u, 13u};
    const uint32_t rows = 8u;
    uint64_t rng = 0xcafe1234ULL;
    for (int di = 0; di < 2; ++di) {
        uint32_t d = dims[di];
        float *x = (float *)malloc((size_t)rows * d * sizeof(float));
        float *w = (float *)malloc((size_t)d * sizeof(float));
        float *y = (float *)malloc((size_t)rows * d * sizeof(float));
        CHECK(x && w && y, "malloc rmsnorm failed");
        for (size_t i = 0; i < (size_t)rows * d; ++i) x[i] = randf(&rng, 2.0f);
        for (uint32_t j = 0; j < d; ++j) w[j] = randf(&rng, 0.5f);

        int rc = xeno_deltanet_rmsnorm_1pw_f32(x, w, rows, d, 1e-6f, y);
        CHECK(rc == 0, "rmsnorm_1pw rc != 0");

        double max_err = 0.0;
        for (uint32_t r = 0; r < rows; ++r) {
            double ss = 0.0;
            for (uint32_t j = 0; j < d; ++j) {
                double v = (double)x[(size_t)r * d + j];
                ss += v * v;
            }
            double inv = 1.0 / sqrt(ss / (double)d + 1e-6);
            for (uint32_t j = 0; j < d; ++j) {
                double ref = ((double)x[(size_t)r * d + j] * inv) * (1.0 + (double)w[j]);
                double e = fabs((double)y[(size_t)r * d + j] - ref);
                if (e > max_err) max_err = e;
            }
        }
        printf("[OK] rmsnorm_1pw d=%u: max_err=%.3e\n", d, max_err);
        CHECK(max_err < 1e-5, "rmsnorm_1pw parity exceeded 1e-5");
        free(x); free(w); free(y);
    }
    return 0;
}

static int test_arg_guards(void) {
    float dummy = 0.0f;
    CHECK(xeno_deltanet_decode_step_f32(NULL, &dummy, &dummy, &dummy, &dummy, &dummy,
          &dummy, &dummy, &dummy, 1e-6f, &dummy, &dummy, 1u, 1u, 1u, 1u, 1u) == -1, "NULL guard");
    CHECK(xeno_deltanet_decode_step_f32(&dummy, &dummy, &dummy, &dummy, &dummy, &dummy,
          &dummy, &dummy, &dummy, 1e-6f, &dummy, &dummy, 0u, 4u, 4u, 4u, 4u) == -1, "Hk=0 guard");
    CHECK(xeno_deltanet_decode_step_f32(&dummy, &dummy, &dummy, &dummy, &dummy, &dummy,
          &dummy, &dummy, &dummy, 1e-6f, &dummy, &dummy, 3u, 8u, 4u, 4u, 4u) == -1, "Hv%Hk guard");
    CHECK(xeno_deltanet_decode_step_f32(&dummy, &dummy, &dummy, &dummy, &dummy, &dummy,
          &dummy, &dummy, &dummy, 1e-6f, &dummy, &dummy, 1u, 1u, 1u, 1u, 0u) == -1, "L_conv=0 guard");
    CHECK(xeno_deltanet_rmsnorm_1pw_f32(NULL, &dummy, 1u, 1u, 1e-6f, &dummy) == -1, "rmsnorm NULL guard");
    printf("[OK] arg_guards: 5/5 rejected cleanly\n");
    return 0;
}

static int run_bench(void) {
    const uint32_t Hk = 16u, Hv = 16u, Dk = 128u, Dv = 128u, L = 4u;
    const size_t D_conv = (size_t)2u * Hk * Dk + (size_t)Hv * Dv;
    const size_t val_dim = (size_t)Hv * Dv;
    const size_t rec_n = (size_t)Hv * Dk * Dv;

    float *mixed = (float *)calloc(D_conv, sizeof(float));
    float *conv_st = (float *)calloc(D_conv * L, sizeof(float));
    float *conv_w = (float *)calloc(D_conv * L, sizeof(float));
    float *a_in = (float *)calloc(Hv, sizeof(float));
    float *b_in = (float *)calloc(Hv, sizeof(float));
    float *A_log = (float *)calloc(Hv, sizeof(float));
    float *dt_bias = (float *)calloc(Hv, sizeof(float));
    float *z_in = (float *)calloc(val_dim, sizeof(float));
    float *norm_w = (float *)calloc(Dv, sizeof(float));
    float *rec_st = (float *)calloc(rec_n, sizeof(float));
    float *out = (float *)calloc(val_dim, sizeof(float));
    CHECK(mixed && conv_st && conv_w && a_in && b_in && A_log && dt_bias &&
          z_in && norm_w && rec_st && out, "bench malloc failed");

    uint64_t rng = 0x55aaULL;
    for (size_t i = 0; i < D_conv; ++i) mixed[i] = randf(&rng, 0.2f);
    for (size_t i = 0; i < D_conv * L; ++i) conv_w[i] = randf(&rng, 0.1f);
    for (uint32_t j = 0; j < Dv; ++j) norm_w[j] = 1.0f;

    /* Warmup */
    (void)xeno_deltanet_decode_step_f32(mixed, conv_st, conv_w, a_in, b_in, A_log, dt_bias,
                                        z_in, norm_w, 1e-6f, rec_st, out, Hk, Hv, Dk, Dv, L);
    volatile float sink = 0.0f;
    const int n_iters = 54; /* 3 full 18-layer decode steps */
    double t0 = now_ms();
    for (int it = 0; it < n_iters; ++it) {
        mixed[0] = (float)(it & 7) * 0.01f;
        (void)xeno_deltanet_decode_step_f32(mixed, conv_st, conv_w, a_in, b_in, A_log, dt_bias,
                                            z_in, norm_w, 1e-6f, rec_st, out, Hk, Hv, Dk, Dv, L);
        sink += out[it & 255];
    }
    double per_layer_ms = (now_ms() - t0) / (double)n_iters;
    printf("BENCH_DELTANET_C99 simd=%s layer_ms=%.4f step18L_ms=%.3f sink=%.3g\n",
           XENO_DN_USE_AVX2 ? "AVX2" : "SCALAR", per_layer_ms, per_layer_ms * 18.0, (double)sink);

    /* Qwen4-35B-A3B style one-shot edit bench: 30 layers x [Hv=32, Dk=128, Dv=128] */
    {
        const uint32_t eHv = 32u, eDk = 128u, eDv = 128u;
        const size_t en = (size_t)eHv * eDk * eDv;
        float *es = (float *)calloc(en, sizeof(float));
        float *eb = (float *)calloc(en, sizeof(float));
        float *eg = (float *)calloc((size_t)eHv * eDk, sizeof(float));
        CHECK(es && eb && eg, "edit bench malloc failed");
        for (size_t i = 0; i < en; ++i) { es[i] = 0.05f; eb[i] = 0.01f; }
        for (size_t i = 0; i < (size_t)eHv * eDk; ++i) eg[i] = 0.02f;
        (void)xeno_deltanet_state_edit_f32(es, eb, eg, eHv, eDk, eDv, 1.0f, 0.07f, 1e-12f, XENO_DN_EDIT_AFFINE);
        double te0 = now_ms();
        for (int li = 0; li < 30; ++li) {
            (void)xeno_deltanet_state_edit_f32(es, eb, eg, eHv, eDk, eDv, 1.0f, 0.07f, 1e-12f, XENO_DN_EDIT_AFFINE);
        }
        double edit30_aff_ms = now_ms() - te0;
        double te1 = now_ms();
        for (int li = 0; li < 30; ++li) {
            (void)xeno_deltanet_state_edit_f32(es, eb, eg, eHv, eDk, eDv, 1.0f, 0.07f, 1e-12f, XENO_DN_EDIT_NORM_PRESERVED);
        }
        double edit30_norm_ms = now_ms() - te1;
        printf("BENCH_DELTANET_STATE_EDIT simd=%s affine_30L_ms=%.3f norm_30L_ms=%.3f sink=%.3g\n",
               XENO_DN_USE_AVX2 ? "AVX2" : "SCALAR", edit30_aff_ms, edit30_norm_ms, (double)es[0]);
        free(es); free(eb); free(eg);
    }

    free(mixed); free(conv_st); free(conv_w); free(a_in); free(b_in);
    free(A_log); free(dt_bias); free(z_in); free(norm_w); free(rec_st); free(out);
    return 0;
}

static int test_verify_chunk_parity(void) {
    const uint32_t Hk = 4u, Hv = 8u, Dk = 64u, Dv = 70u, L = 4u; /* Dv=70 tests 32+8+scalar tail */
    const uint32_t ks[4] = {1u, 4u, 8u, 16u};
    const size_t D_conv = (size_t)2u * Hk * Dk + (size_t)Hv * Dv;
    const size_t val_dim = (size_t)Hv * Dv;
    const size_t rec_n = (size_t)Hv * Dk * Dv;

    for (int ki = 0; ki < 4; ++ki) {
        uint32_t K = ks[ki];
        float *mixed = (float *)malloc((size_t)K * D_conv * sizeof(float));
        float *conv_seq = (float *)malloc(D_conv * L * sizeof(float));
        float *conv_chk = (float *)malloc(D_conv * L * sizeof(float));
        float *conv_w = (float *)malloc(D_conv * L * sizeof(float));
        float *a_in = (float *)malloc((size_t)K * Hv * sizeof(float));
        float *b_in = (float *)malloc((size_t)K * Hv * sizeof(float));
        float *A_log = (float *)malloc((size_t)Hv * sizeof(float));
        float *dt_bias = (float *)malloc((size_t)Hv * sizeof(float));
        float *z_in = (float *)malloc((size_t)K * val_dim * sizeof(float));
        float *norm_w = (float *)malloc((size_t)Dv * sizeof(float));
        float *rec_seq = (float *)malloc(rec_n * sizeof(float));
        float *rec_chk = (float *)malloc(rec_n * sizeof(float));
        float *out_seq = (float *)malloc((size_t)K * val_dim * sizeof(float));
        float *out_chk = (float *)malloc((size_t)K * val_dim * sizeof(float));
        CHECK(mixed && conv_seq && conv_chk && conv_w && a_in && b_in &&
              A_log && dt_bias && z_in && norm_w && rec_seq && rec_chk && out_seq && out_chk, "malloc failed");

        uint64_t rng = 0x99887766ULL + (uint64_t)K;
        for (size_t i = 0; i < D_conv * L; ++i) {
            conv_seq[i] = conv_chk[i] = randf(&rng, 0.4f);
            conv_w[i] = randf(&rng, 0.2f);
        }
        for (uint32_t h = 0; h < Hv; ++h) {
            A_log[h] = randf(&rng, 0.5f) - 1.0f;
            dt_bias[h] = randf(&rng, 0.4f);
        }
        for (uint32_t j = 0; j < Dv; ++j) norm_w[j] = 1.0f + randf(&rng, 0.2f);
        for (size_t i = 0; i < rec_n; ++i) rec_seq[i] = rec_chk[i] = randf(&rng, 0.1f);
        for (size_t i = 0; i < (size_t)K * D_conv; ++i) mixed[i] = randf(&rng, 0.7f);
        for (size_t i = 0; i < (size_t)K * val_dim; ++i) z_in[i] = randf(&rng, 0.9f);
        for (size_t i = 0; i < (size_t)K * Hv; ++i) { a_in[i] = randf(&rng, 0.8f); b_in[i] = randf(&rng, 0.8f); }

        for (uint32_t t = 0u; t < K; ++t) {
            CHECK(xeno_deltanet_decode_step_f32(
                mixed + (size_t)t * D_conv, conv_seq, conv_w,
                a_in + (size_t)t * Hv, b_in + (size_t)t * Hv,
                A_log, dt_bias, z_in + (size_t)t * val_dim, norm_w, 1e-6f,
                rec_seq, out_seq + (size_t)t * val_dim, Hk, Hv, Dk, Dv, L
            ) == 0, "seq decode_step failed");
        }
        CHECK(xeno_deltanet_verify_chunk_f32(
            mixed, conv_chk, conv_w, a_in, b_in, A_log, dt_bias, z_in, norm_w, 1e-6f,
            rec_chk, out_chk, K, Hk, Hv, Dk, Dv, L
        ) == 0, "verify_chunk failed");

        double max_o = 0.0, max_r = 0.0, max_c = 0.0;
        for (size_t i = 0; i < (size_t)K * val_dim; ++i) {
            double e = fabs((double)out_chk[i] - (double)out_seq[i]);
            if (e > max_o) max_o = e;
        }
        for (size_t i = 0; i < rec_n; ++i) {
            double e = fabs((double)rec_chk[i] - (double)rec_seq[i]);
            if (e > max_r) max_r = e;
        }
        for (size_t i = 0; i < D_conv * L; ++i) {
            double e = fabs((double)conv_chk[i] - (double)conv_seq[i]);
            if (e > max_c) max_c = e;
        }
        printf("[OK] verify_chunk K=%u Dv=%u: max_o=%.3e max_r=%.3e max_c=%.3e\n", K, Dv, max_o, max_r, max_c);
        CHECK(max_o < 1e-5 && max_r < 1e-5 && max_c < 1e-5, "verify_chunk parity failed");

        free(mixed); free(conv_seq); free(conv_chk); free(conv_w);
        free(a_in); free(b_in); free(A_log); free(dt_bias);
        free(z_in); free(norm_w); free(rec_seq); free(rec_chk);
        free(out_seq); free(out_chk);
    }
    return 0;
}

static int test_state_xor_bit_exact(void) {
    const size_t n = 4097u;
    uint32_t *base = (uint32_t *)malloc(n * sizeof(uint32_t));
    uint32_t *cur = (uint32_t *)malloc(n * sizeof(uint32_t));
    uint32_t *delta = (uint32_t *)malloc(n * sizeof(uint32_t));
    uint32_t *rt = (uint32_t *)malloc(n * sizeof(uint32_t));
    CHECK(base && cur && delta && rt, "malloc xor failed");
    uint64_t rng = 0x1234ABCDULL;
    for (size_t i = 0; i < n; ++i) {
        base[i] = (uint32_t)splitmix64(&rng);
        cur[i] = (uint32_t)splitmix64(&rng);
    }
    CHECK(xeno_deltanet_state_xor_u32(base, cur, delta, n) == 0, "xor encode failed");
    CHECK(xeno_deltanet_state_xor_u32(base, delta, rt, n) == 0, "xor decode failed");
    CHECK(memcmp(cur, rt, n * sizeof(uint32_t)) == 0, "xor roundtrip mismatch");
    printf("[OK] state_xor n=%zu memcmp=0\n", n);
    free(base); free(cur); free(delta); free(rt);
    return 0;
}

static int test_state_edit_parity_and_guards(void) {
    const uint32_t hvs[2] = {32u, 4u};
    const uint32_t dks[2] = {128u, 16u};
    const uint32_t dvs[2] = {128u, 13u}; /* Dv=13 tests AVX2 + scalar tail */
    const float strength = 0.75f;
    const float scale = 0.07f;
    const float eps = 1e-12f;

    for (int ci = 0; ci < 2; ++ci) {
        uint32_t Hv = hvs[ci], Dk = dks[ci], Dv = dvs[ci];
        size_t n = (size_t)Hv * Dk * Dv;
        size_t ng = (size_t)Hv * Dk;
        float *s0 = (float *)malloc(n * sizeof(float));
        float *s_noop = (float *)malloc(n * sizeof(float));
        float *s_aff = (float *)malloc(n * sizeof(float));
        float *s_nrm = (float *)malloc(n * sizeof(float));
        float *s_bn = (float *)malloc(n * sizeof(float));
        float *B = (float *)malloc(n * sizeof(float));
        float *G = (float *)malloc(ng * sizeof(float));
        CHECK(s0 && s_noop && s_aff && s_nrm && s_bn && B && G, "state_edit malloc failed");

        uint64_t rng = 0xDE17A001ULL + (uint64_t)ci;
        for (size_t i = 0; i < n; ++i) {
            s0[i] = randf(&rng, 0.3f);
            B[i] = randf(&rng, 0.5f);
        }
        /* Zero row tests eps guard in NORM_PRESERVED mode */
        for (uint32_t v = 0u; v < Dv; ++v) s0[v] = 0.0f;
        for (size_t i = 0; i < ng; ++i) G[i] = randf(&rng, 0.3f);

        memcpy(s_noop, s0, n * sizeof(float));
        memcpy(s_aff, s0, n * sizeof(float));
        memcpy(s_nrm, s0, n * sizeof(float));
        memcpy(s_bn, s0, n * sizeof(float));

        /* strength == 0.0f -> bit-exact no-op */
        CHECK(xeno_deltanet_state_edit_f32(s_noop, B, G, Hv, Dk, Dv, 0.0f, scale, eps, XENO_DN_EDIT_AFFINE) == 0,
              "state_edit noop failed");
        CHECK(memcmp(s_noop, s0, n * sizeof(float)) == 0, "strength=0 was not bit-exact noop");

        /* Affine with gate + bias */
        CHECK(xeno_deltanet_state_edit_f32(s_aff, B, G, Hv, Dk, Dv, strength, scale, eps, XENO_DN_EDIT_AFFINE) == 0,
              "state_edit affine failed");
        /* Affine with gate=NULL */
        CHECK(xeno_deltanet_state_edit_f32(s_bn, B, NULL, Hv, Dk, Dv, strength, scale, eps, XENO_DN_EDIT_AFFINE) == 0,
              "state_edit affine gate=NULL failed");
        /* Norm-preserved with gate + bias */
        CHECK(xeno_deltanet_state_edit_f32(s_nrm, B, G, Hv, Dk, Dv, strength, scale, eps, XENO_DN_EDIT_NORM_PRESERVED) == 0,
              "state_edit norm_preserved failed");

        double max_aff_err = 0.0, max_bn_err = 0.0, max_norm_rel_err = 0.0;
        for (uint32_t h = 0u; h < Hv; ++h) {
            for (uint32_t k = 0u; k < Dk; ++k) {
                size_t row_off = ((size_t)h * Dk + k) * Dv;
                double g_ref = 1.0 + (double)strength * (double)G[(size_t)h * Dk + k];
                double b_coeff = (double)strength * (double)scale;
                double norm0_sq = 0.0, norm1_sq = 0.0;
                for (uint32_t v = 0u; v < Dv; ++v) {
                    double base_v = (double)s0[row_off + v];
                    double ref_aff = g_ref * base_v + b_coeff * (double)B[row_off + v];
                    double ref_bn = base_v + b_coeff * (double)B[row_off + v];
                    double ea = fabs((double)s_aff[row_off + v] - ref_aff);
                    double eb = fabs((double)s_bn[row_off + v] - ref_bn);
                    if (ea > max_aff_err) max_aff_err = ea;
                    if (eb > max_bn_err) max_bn_err = eb;
                    CHECK(isfinite(s_nrm[row_off + v]), "state_edit norm_preserved produced non-finite");
                    norm0_sq += base_v * base_v;
                    norm1_sq += (double)s_nrm[row_off + v] * (double)s_nrm[row_off + v];
                }
                if (norm0_sq > (double)eps * (double)eps) {
                    double n0 = sqrt(norm0_sq), n1 = sqrt(norm1_sq);
                    double rel = fabs(n1 - n0) / n0;
                    if (rel > max_norm_rel_err) max_norm_rel_err = rel;
                }
            }
        }
        printf("[OK] state_edit %ux%ux%u: max_aff=%.3e max_bn=%.3e max_norm_rel=%.3e\n",
               Hv, Dk, Dv, max_aff_err, max_bn_err, max_norm_rel_err);
        CHECK(max_aff_err < 1e-5, "state_edit affine parity exceeded 1e-5");
        CHECK(max_bn_err < 1e-5, "state_edit gate=NULL parity exceeded 1e-5");
        CHECK(max_norm_rel_err < 1e-5, "state_edit norm preservation exceeded 1e-5");

        free(s0); free(s_noop); free(s_aff); free(s_nrm); free(s_bn); free(B); free(G);
    }

    /* Argument guards */
    float dummy[4] = {0};
    CHECK(xeno_deltanet_state_edit_f32(NULL, dummy, NULL, 1u, 2u, 2u, 1.0f, 0.07f, eps, XENO_DN_EDIT_AFFINE) == -1,
          "NULL rec_state guard failed");
    CHECK(xeno_deltanet_state_edit_f32(dummy, dummy, NULL, 0u, 2u, 2u, 1.0f, 0.07f, eps, XENO_DN_EDIT_AFFINE) == -1,
          "Hv=0 guard failed");
    CHECK(xeno_deltanet_state_edit_f32(dummy, dummy, NULL, 1u, 2u, 2u, 1.0f, 0.07f, eps, 99) == -1,
          "invalid mode guard failed");
    CHECK(xeno_deltanet_state_edit_f32(dummy, dummy, NULL, 1u, 2u, 2u, NAN, 0.07f, eps, XENO_DN_EDIT_AFFINE) == -1,
          "NaN strength guard failed");
    CHECK(xeno_deltanet_state_edit_f32(dummy, dummy, NULL, 1u, 2u, 2u, 1.0f, 0.07f, -1.0f, XENO_DN_EDIT_AFFINE) == -1,
          "negative eps guard failed");
    printf("[OK] state_edit guards passed\n");
    return 0;
}

static int test_bole_tree_verify_and_commit(void) {
    const uint32_t T = 16u, Hk = 2u, Hv = 4u, Dk = 32u, Dv = 35u, L = 4u; /* Dv=35 exercises tail */
    const int32_t parent[16] = {-1, 0, 0, 0, 1, 1, 2, 2, 3, 4, 4, 6, 8, 9, 9, 13};
    const size_t D_conv = (size_t)2u * Hk * Dk + (size_t)Hv * Dv;
    const size_t val_dim = (size_t)Hv * Dv;
    const size_t rec_n = (size_t)Hv * Dk * Dv;

    float *mixed = (float *)malloc((size_t)T * D_conv * sizeof(float));
    float *conv0 = (float *)malloc(D_conv * L * sizeof(float));
    float *conv_tree = (float *)malloc(D_conv * L * sizeof(float));
    float *conv_seq = (float *)malloc(D_conv * L * sizeof(float));
    float *conv_w = (float *)malloc(D_conv * L * sizeof(float));
    float *a_in = (float *)malloc((size_t)T * Hv * sizeof(float));
    float *b_in = (float *)malloc((size_t)T * Hv * sizeof(float));
    float *A_log = (float *)malloc((size_t)Hv * sizeof(float));
    float *dt_bias = (float *)malloc((size_t)Hv * sizeof(float));
    float *z_in = (float *)malloc((size_t)T * val_dim * sizeof(float));
    float *norm_w = (float *)malloc((size_t)Dv * sizeof(float));
    float *rec0 = (float *)malloc(rec_n * sizeof(float));
    float *rec_tree = (float *)malloc(rec_n * sizeof(float));
    float *rec_seq = (float *)malloc(rec_n * sizeof(float));
    float *out_tree = (float *)malloc((size_t)T * val_dim * sizeof(float));
    float *out_mut = (float *)malloc((size_t)T * val_dim * sizeof(float));
    float *out_seq_node = (float *)malloc(val_dim * sizeof(float));
    float *u_fac = (float *)malloc((size_t)Hv * T * Dv * sizeof(float));
    float *k_fac = (float *)malloc((size_t)Hv * T * Dk * sizeof(float));
    float *ld_fac = (float *)malloc((size_t)Hv * T * sizeof(float));
    CHECK(mixed && conv0 && conv_tree && conv_seq && conv_w && a_in && b_in &&
          A_log && dt_bias && z_in && norm_w && rec0 && rec_tree && rec_seq &&
          out_tree && out_mut && out_seq_node && u_fac && k_fac && ld_fac,
          "bole malloc failed");

    uint64_t rng = 0xB01E2027ULL;
    for (size_t i = 0; i < D_conv * L; ++i) {
        conv0[i] = randf(&rng, 0.35f);
        conv_w[i] = randf(&rng, 0.2f);
    }
    for (uint32_t h = 0; h < Hv; ++h) {
        A_log[h] = randf(&rng, 0.4f) - 1.0f;
        dt_bias[h] = randf(&rng, 0.3f);
    }
    for (uint32_t j = 0; j < Dv; ++j) norm_w[j] = 1.0f + randf(&rng, 0.2f);
    for (size_t i = 0; i < rec_n; ++i) rec0[i] = randf(&rng, 0.15f);
    for (size_t i = 0; i < (size_t)T * D_conv; ++i) mixed[i] = randf(&rng, 0.6f);
    for (size_t i = 0; i < (size_t)T * val_dim; ++i) z_in[i] = randf(&rng, 0.8f);
    for (size_t i = 0; i < (size_t)T * Hv; ++i) {
        a_in[i] = randf(&rng, 0.7f);
        b_in[i] = randf(&rng, 0.7f);
    }

    memcpy(conv_tree, conv0, D_conv * L * sizeof(float));
    memcpy(rec_tree, rec0, rec_n * sizeof(float));
    CHECK(xeno_deltanet_tree_verify_f32(
        mixed, conv_tree, conv_w, a_in, b_in, A_log, dt_bias, z_in, norm_w, 1e-6f,
        rec_tree, parent, T, Hk, Hv, Dk, Dv, L, out_tree, u_fac, k_fac, ld_fac) == 0,
        "bole tree verify failed");
    /* Verify read-only contract: neither conv_state nor rec_state changed during verify. */
    CHECK(memcmp(conv_tree, conv0, D_conv * L * sizeof(float)) == 0, "verify mutated conv_state");
    CHECK(memcmp(rec_tree, rec0, rec_n * sizeof(float)) == 0, "verify mutated rec_state");

    /* Exact parity vs sequential decode_step along EVERY node's root-to-node path. */
    double max_o_err = 0.0;
    for (uint32_t leaf = 0u; leaf < T; ++leaf) {
        uint32_t path[16];
        uint32_t plen = 0u;
        int32_t cur = (int32_t)leaf;
        while (cur >= 0) {
            path[plen++] = (uint32_t)cur;
            cur = parent[cur];
        }
        memcpy(conv_seq, conv0, D_conv * L * sizeof(float));
        memcpy(rec_seq, rec0, rec_n * sizeof(float));
        for (uint32_t s = plen; s > 0u; --s) {
            uint32_t node = path[s - 1u];
            CHECK(xeno_deltanet_decode_step_f32(
                mixed + (size_t)node * D_conv, conv_seq, conv_w,
                a_in + (size_t)node * Hv, b_in + (size_t)node * Hv,
                A_log, dt_bias, z_in + (size_t)node * val_dim, norm_w, 1e-6f,
                rec_seq, out_seq_node, Hk, Hv, Dk, Dv, L) == 0, "bole seq step failed");
        }
        for (size_t d = 0; d < val_dim; ++d) {
            double e = fabs((double)out_tree[(size_t)leaf * val_dim + d] - (double)out_seq_node[d]);
            if (e > max_o_err) max_o_err = e;
        }
    }
    CHECK(max_o_err < 1e-4, "bole tree verify parity exceeded 1e-4");

    /* Sibling-isolation check: mutate node 4 -> non-descendants must have 0.0 leak. */
    float *mixed_mut = (float *)malloc((size_t)T * D_conv * sizeof(float));
    CHECK(mixed_mut != NULL, "bole mut malloc failed");
    memcpy(mixed_mut, mixed, (size_t)T * D_conv * sizeof(float));
    for (size_t c = 0; c < D_conv; ++c) mixed_mut[(size_t)4u * D_conv + c] += 50.0f;
    CHECK(xeno_deltanet_tree_verify_f32(
        mixed_mut, conv_tree, conv_w, a_in, b_in, A_log, dt_bias, z_in, norm_w, 1e-6f,
        rec_tree, parent, T, Hk, Hv, Dk, Dv, L, out_mut, u_fac, k_fac, ld_fac) == 0,
        "bole mut verify failed");
    for (uint32_t i = 0u; i < T; ++i) {
        int is_desc = 0;
        int32_t cur = (int32_t)i;
        while (cur >= 0) { if (cur == 4) { is_desc = 1; break; } cur = parent[cur]; }
        if (!is_desc) {
            CHECK(memcmp(out_mut + (size_t)i * val_dim,
                         out_tree + (size_t)i * val_dim,
                         val_dim * sizeof(float)) == 0, "bole sibling leak detected");
        }
    }
    free(mixed_mut);

    /* Re-run verify on unmutated mixed so factor arrays match accepted path, then commit. */
    CHECK(xeno_deltanet_tree_verify_f32(
        mixed, conv_tree, conv_w, a_in, b_in, A_log, dt_bias, z_in, norm_w, 1e-6f,
        rec_tree, parent, T, Hk, Hv, Dk, Dv, L, out_tree, u_fac, k_fac, ld_fac) == 0,
        "bole re-verify failed");
    const int32_t acc_path[6] = {0, 1, 4, 9, 13, 15};
    CHECK(xeno_deltanet_tree_commit_f32(
        mixed, conv_tree, k_fac, u_fac, ld_fac, parent, acc_path, 6u,
        T, Hk, Hv, Dk, Dv, L, rec_tree) == 0, "bole commit failed");

    memcpy(conv_seq, conv0, D_conv * L * sizeof(float));
    memcpy(rec_seq, rec0, rec_n * sizeof(float));
    for (uint32_t m = 0u; m < 6u; ++m) {
        uint32_t node = (uint32_t)acc_path[m];
        CHECK(xeno_deltanet_decode_step_f32(
            mixed + (size_t)node * D_conv, conv_seq, conv_w,
            a_in + (size_t)node * Hv, b_in + (size_t)node * Hv,
            A_log, dt_bias, z_in + (size_t)node * val_dim, norm_w, 1e-6f,
            rec_seq, out_seq_node, Hk, Hv, Dk, Dv, L) == 0, "bole commit ref failed");
    }
    double max_s_err = 0.0;
    for (size_t i = 0; i < rec_n; ++i) {
        double e = fabs((double)rec_tree[i] - (double)rec_seq[i]);
        if (e > max_s_err) max_s_err = e;
    }
    CHECK(max_s_err < 1e-4, "bole commit rec_state parity exceeded 1e-4");
    CHECK(memcmp(conv_tree, conv_seq, D_conv * L * sizeof(float)) == 0, "bole commit conv_state mismatch");

    /* Invalid parent cycle/order, bad path, non-finite norm_eps, and overflow guards. */
    int32_t bad_par[4] = {-1, 2, 1, 0};
    int32_t bad_path[2] = {0, 5};
    CHECK(xeno_deltanet_tree_verify_f32(
        mixed, conv0, conv_w, a_in, b_in, A_log, dt_bias, z_in, norm_w, 1e-6f,
        rec0, bad_par, 4u, Hk, Hv, Dk, Dv, L, out_tree, u_fac, k_fac, ld_fac) == -1,
        "bad parent guard failed");
    CHECK(xeno_deltanet_tree_verify_f32(
        mixed, conv0, conv_w, a_in, b_in, A_log, dt_bias, z_in, norm_w, (float)NAN,
        rec0, parent, T, Hk, Hv, Dk, Dv, L, out_tree, u_fac, k_fac, ld_fac) == -1,
        "NaN norm_eps guard failed");
    CHECK(xeno_deltanet_tree_verify_f32(
        mixed, conv0, conv_w, a_in, b_in, A_log, dt_bias, z_in, norm_w, 1e-6f,
        rec0, parent, T, 1u, UINT32_MAX, UINT32_MAX, 4u, L, out_tree, u_fac, k_fac, ld_fac) == -1,
        "verify overflow guard failed");
    CHECK(xeno_deltanet_tree_commit_f32(
        mixed, conv_tree, k_fac, u_fac, ld_fac, parent, bad_path, 2u,
        T, Hk, Hv, Dk, Dv, L, rec_tree) == -1, "bad path guard failed");
    CHECK(xeno_deltanet_tree_commit_f32(
        mixed, conv_tree, k_fac, u_fac, ld_fac, parent, acc_path, 6u,
        T, 1u, UINT32_MAX, UINT32_MAX, 4u, L, rec_tree) == -1, "commit overflow guard failed");

    printf("[OK] bole_tree T=%u Dv=%u: max_o=%.3e max_s=%.3e leak=0\n", T, Dv, max_o_err, max_s_err);

    free(mixed); free(conv0); free(conv_tree); free(conv_seq); free(conv_w);
    free(a_in); free(b_in); free(A_log); free(dt_bias); free(z_in); free(norm_w);
    free(rec0); free(rec_tree); free(rec_seq); free(out_tree); free(out_mut);
    free(out_seq_node); free(u_fac); free(k_fac); free(ld_fac);
    return 0;
}

int main(int argc, char **argv) {
    if (test_geometry("qwen35_08b_16x128", 16u, 16u, 128u, 128u, 4u, 4, 0x11223344ULL)) return 1;
    if (test_geometry("grouped_4x8x64", 4u, 8u, 64u, 64u, 4u, 4, 0x55667788ULL)) return 1;
    if (test_verify_chunk_parity()) return 1;
    if (test_state_xor_bit_exact()) return 1;
    if (test_state_edit_parity_and_guards()) return 1;
    if (test_bole_tree_verify_and_commit()) return 1;
    if (test_rmsnorm_1pw()) return 1;
    if (test_arg_guards()) return 1;
    if (argc == 2 && strcmp(argv[1], "--bench") == 0) {
        if (run_bench()) return 1;
    }
    printf("PASS: test_deltanet (%s)\n", XENO_DN_USE_AVX2 ? "AVX2" : "SCALAR");
    return 0;
}
