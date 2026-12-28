#include "xeno_exact.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t g_rng = 0x45584143543631ULL;
static uint64_t next_u64(void) {
    uint64_t z = (g_rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static uint16_t f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
static float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static int test_kulisch_cancellation(void) {
    float a[3] = { 1e18f, 3.1415927f, -1e18f };
    float b[3] = { 1.0f,  1.0f,        1.0f };
    double kdot = xeno_exact_kulisch_dot_f32(a, b, 3u);
    double err  = fabs(kdot - (double)3.1415927f);
    if (err > 1e-12) {
        fprintf(stderr, "FAIL: Kulisch cancellation dot=%.10g err=%.3e\n", kdot, err);
        return 1;
    }
    printf("[PASS] Kulisch 512-bucket: [+1e18, pi, -1e18] -> %.7f (err=%.1e, naive FP32=0.0)\n", kdot, err);
    return 0;
}

static int test_welford_bucket(void) {
    const size_t N = 4096u;
    float *x = (float *)malloc(N * sizeof(float));
    double sum_d = 0.0;
    for (size_t i = 0; i < N; i++) {
        float delta = (float)((int64_t)(next_u64() % 2001ULL) - 1000LL) * 0.001f;
        x[i] = 1e7f + delta;
        sum_d += (double)x[i];
    }
    double mean_ref = sum_d / (double)N;
    double var_ref  = 0.0;
    for (size_t i = 0; i < N; i++) {
        double d = (double)x[i] - mean_ref;
        var_ref += d * d;
    }
    var_ref /= (double)N;

    /* Naive FP32 one-pass suffers catastrophic negative variance */
    float s1 = 0.0f, s2 = 0.0f;
    for (size_t i = 0; i < N; i++) { s1 += x[i]; s2 += x[i] * x[i]; }
    float naive_var = (s2 / (float)N) - (s1 / (float)N) * (s1 / (float)N);

    double mean_wb = 0.0, var_wb = 0.0;
    xeno_exact_welford_bucket_f32(x, N, &mean_wb, &var_wb);
    double err_var = fabs(var_wb - var_ref);
    if (var_wb <= 0.0 || err_var > 1e-9) {
        fprintf(stderr, "FAIL: Welford-Bucket var=%.10g ref=%.10g err=%.3e\n", var_wb, var_ref, err_var);
        return 1;
    }
    printf("[PASS] Welford-Bucket (Joyau VII): var=%.9f vs FP64=%.9f (err=%.2e, naive FP32=%.1f)\n",
           var_wb, var_ref, err_var, (double)naive_var);
    free(x);
    return 0;
}

static int test_associative_bf16_and_int8_split(void) {
    const size_t rows = 32u, cols = 512u;
    uint16_t *w = (uint16_t *)malloc(rows * cols * sizeof(uint16_t));
    uint16_t *x = (uint16_t *)malloc(cols * sizeof(uint16_t));
    for (size_t i = 0; i < rows * cols; i++) {
        float v = (float)((int64_t)(next_u64() % 20001ULL) - 10000LL) * 1e-5f;
        w[i] = f32_to_bf16(v);
    }
    /* Inject subnormal & exact +/-0.0 edge cases */
    w[0] = 0x0000u; w[1] = 0x8000u; w[2] = 0x002Au; w[3] = 0x8015u;
    for (size_t c = 0; c < cols; c++) {
        float v = (float)((int64_t)(next_u64() % 20001ULL) - 10000LL) * 1e-4f;
        x[c] = f32_to_bf16(v);
    }
    x[2] = 0x003Fu; x[3] = 0x8000u;

    double  *y1 = (double *)malloc(rows * sizeof(double));
    double  *y4 = (double *)malloc(rows * sizeof(double));
    int64_t *m1 = (int64_t *)malloc(rows * sizeof(int64_t));
    int64_t *m4 = (int64_t *)malloc(rows * sizeof(int64_t));

    double  *y8 = (double *)malloc(rows * sizeof(double));
    int64_t *m8 = (int64_t *)malloc(rows * sizeof(int64_t));

    xeno_exact_bf16_gemv(w, x, rows, cols, 1, y1, m1);
    xeno_exact_bf16_gemv(w, x, rows, cols, 4, y4, m4);
    xeno_exact_bf16_gemv(w, x, rows, cols, 8, y8, m8);

    if (memcmp(y1, y4, rows * sizeof(double)) != 0 || memcmp(m1, m4, rows * sizeof(int64_t)) != 0) {
        fprintf(stderr, "FAIL: Associative BF16 GEMV 1T != 4T!\n");
        return 1;
    }
    if (memcmp(y1, y8, rows * sizeof(double)) != 0 || memcmp(m1, m8, rows * sizeof(int64_t)) != 0) {
        fprintf(stderr, "FAIL: Associative BF16 GEMV 1T != 8T!\n");
        return 1;
    }

    double max_err = 0.0;
    for (size_t r = 0; r < rows; r++) {
        double ref = 0.0;
        for (size_t c = 0; c < cols; c++) ref += (double)bf16_to_f32(w[r * cols + c]) * (double)bf16_to_f32(x[c]);
        double e = fabs(y1[r] - ref);
        if (e > max_err) max_err = e;
        if (e > 1e-12 * (fabs(ref) + 1.0)) {
            fprintf(stderr, "FAIL: Associative BF16 GEMV row %zu err=%.3e\n", r, e);
            return 1;
        }
        /* Verify 9-bit -> INT8 split identity matches exact mantissa dot bit-for-bit! */
        int64_t split_dot = xeno_exact_bf16_int8_split_dot(w + r * cols, x, cols);
        if (split_dot != m1[r]) {
            fprintf(stderr, "FAIL: 9-bit->INT8 split row %zu mismatch (%lld vs %lld)\n",
                    r, (long long)split_dot, (long long)m1[r]);
            return 1;
        }
    }

    printf("[PASS] Associative BF16 GEMV (1T==4T==8T bit-exact, max_err=%.2e) & 9-bit->INT8 Split (0 diff)\n", max_err);
    free(w); free(x); free(y1); free(y4); free(y8); free(m1); free(m4); free(m8);
    return 0;
}

static int test_universal_freivalds_f61(void) {
    /* 1. Matvec over F_{2^61-1} */
    const size_t R = 64u, C = 128u;
    int64_t *W = (int64_t *)malloc(R * C * sizeof(int64_t));
    int64_t *x = (int64_t *)malloc(C * sizeof(int64_t));
    int64_t *y = (int64_t *)calloc(R, sizeof(int64_t));
    for (size_t i = 0; i < R * C; i++) W[i] = (int64_t)(next_u64() % 2001ULL) - 1000LL;
    for (size_t j = 0; j < C; j++) x[j] = (int64_t)(next_u64() % 2001ULL) - 1000LL;
    for (size_t i = 0; i < R; i++) {
        int64_t acc = 0;
        for (size_t j = 0; j < C; j++) acc += W[i * C + j] * x[j];
        y[i] = acc;
    }
    if (xeno_exact_freivalds_matvec_f61(W, x, y, R, C, 12345ULL) != 1) {
        fprintf(stderr, "FAIL: Freivalds matvec rejected honest output!\n");
        return 1;
    }
    int caught_mv = 0;
    for (int t = 0; t < 100; t++) {
        size_t pos = (size_t)(next_u64() % R);
        y[pos] ^= 1LL;
        if (xeno_exact_freivalds_matvec_f61(W, x, y, R, C, (uint64_t)(1000 + t)) == 0) caught_mv++;
        y[pos] ^= 1LL;
    }

    /* 2. 1D Convolution Horner over F_{2^61-1} */
    const size_t NX = 256u, NW = 33u, NY = NX + NW - 1u;
    int64_t *cx = (int64_t *)malloc(NX * sizeof(int64_t));
    int64_t *cw = (int64_t *)malloc(NW * sizeof(int64_t));
    int64_t *cy = (int64_t *)calloc(NY, sizeof(int64_t));
    for (size_t i = 0; i < NX; i++) cx[i] = (int64_t)(next_u64() % 501ULL) - 250LL;
    for (size_t i = 0; i < NW; i++) cw[i] = (int64_t)(next_u64() % 501ULL) - 250LL;
    for (size_t i = 0; i < NX; i++)
        for (size_t j = 0; j < NW; j++) cy[i + j] += cx[i] * cw[j];
    if (xeno_exact_freivalds_conv1d_f61(cx, NX, cw, NW, cy, 67890ULL) != 1) {
        fprintf(stderr, "FAIL: Freivalds conv1d rejected honest output!\n");
        return 1;
    }
    int caught_cv = 0;
    for (int t = 0; t < 100; t++) {
        size_t pos = (size_t)(next_u64() % NY);
        cy[pos] += 1LL;
        if (xeno_exact_freivalds_conv1d_f61(cx, NX, cw, NW, cy, (uint64_t)(2000 + t)) == 0) caught_cv++;
        cy[pos] -= 1LL;
    }

    /* 3. Squared Euclidean Distance Matrix D_ij over F_{2^61-1} */
    const size_t NQ = 32u, NK = 64u, DIM = 32u;
    int64_t *Q = (int64_t *)malloc(NQ * DIM * sizeof(int64_t));
    int64_t *K = (int64_t *)malloc(NK * DIM * sizeof(int64_t));
    int64_t *D = (int64_t *)malloc(NQ * NK * sizeof(int64_t));
    for (size_t i = 0; i < NQ * DIM; i++) Q[i] = (int64_t)(next_u64() % 401ULL) - 200LL;
    for (size_t i = 0; i < NK * DIM; i++) K[i] = (int64_t)(next_u64() % 401ULL) - 200LL;
    for (size_t i = 0; i < NQ; i++) {
        for (size_t j = 0; j < NK; j++) {
            int64_t s = 0;
            for (size_t d = 0; d < DIM; d++) {
                int64_t diff = Q[i * DIM + d] - K[j * DIM + d];
                s += diff * diff;
            }
            D[i * NK + j] = s;
        }
    }
    if (xeno_exact_freivalds_dist2_f61(Q, K, D, NQ, NK, DIM, 99999ULL) != 1) {
        fprintf(stderr, "FAIL: Freivalds dist2 rejected honest matrix!\n");
        return 1;
    }
    int caught_d2 = 0;
    for (int t = 0; t < 100; t++) {
        size_t pos = (size_t)(next_u64() % (NQ * NK));
        D[pos] ^= 1LL;
        if (xeno_exact_freivalds_dist2_f61(Q, K, D, NQ, NK, DIM, (uint64_t)(3000 + t)) == 0) caught_d2++;
        D[pos] ^= 1LL;
    }

    if (caught_mv != 100 || caught_cv != 100 || caught_d2 != 100) {
        fprintf(stderr, "FAIL: Freivalds caught mv=%d cv=%d d2=%d (expected 100/100/100)\n",
                caught_mv, caught_cv, caught_d2);
        return 1;
    }
    printf("[PASS] Universal Freivalds F_{2^61-1} (Joyau IX): Matvec %d/100 | Conv1D %d/100 | Dist2 %d/100 cheats caught (eps=0)\n",
           caught_mv, caught_cv, caught_d2);

    free(W); free(x); free(y); free(cx); free(cw); free(cy); free(Q); free(K); free(D);
    return 0;
}

static int test_kulisch_f64_cancellation(void) {
    const double target_pos = 3.141592653589793;
    const double a_pos[3] = { 1e30, target_pos, -1e30 };
    const double b_one[3] = { 1.0, 1.0, 1.0 };
    double k_pos = xeno_exact_kulisch_dot_f64(a_pos, b_one, 3u);
    double err_pos = fabs(k_pos - target_pos);
    if (err_pos > 1e-15) {
        fprintf(stderr, "FAIL: Kulisch92 FP64 pos=%.17g err=%.3e\n", k_pos, err_pos);
        return 1;
    }

    const double target_neg = -2.718281828459045;
    const double a_neg[3] = { -1e30, target_neg, 1e30 };
    double k_neg = xeno_exact_kulisch_dot_f64(a_neg, b_one, 3u);
    double err_neg = fabs(k_neg - target_neg);
    if (err_neg > 1e-15) {
        fprintf(stderr, "FAIL: Kulisch92 FP64 neg=%.17g err=%.3e\n", k_neg, err_neg);
        return 1;
    }

    const double sub_min = ldexp(1.0, -1074);
    const double a_sub[1] = { sub_min };
    const double b_sub[1] = { 1.0 };
    double k_sub = xeno_exact_kulisch_dot_f64(a_sub, b_sub, 1u);
    if (k_sub != sub_min) {
        fprintf(stderr, "FAIL: Kulisch92 FP64 subnormal=%.17g expected=%.17g\n", k_sub, sub_min);
        return 1;
    }

    printf("[PASS] Kulisch92 FP64: pos_err=%.1e neg_err=%.1e subnormal_exact=YES\n", err_pos, err_neg);
    return 0;
}

static int test_bf16_freivalds_and_os_csprng(void) {
    uint64_t s1 = 0, s2 = 0;
    const char *src = NULL;
    if (xeno_exact_os_csprng_u64(&s1, &src) != 0 || !src || s1 == 0ULL) {
        fprintf(stderr, "FAIL: OS CSPRNG call 1 failed\n");
        return 1;
    }
    if (xeno_exact_os_csprng_u64(&s2, NULL) != 0 || s2 == 0ULL || s1 == s2) {
        fprintf(stderr, "FAIL: OS CSPRNG call 2 failed or repeated seed\n");
        return 1;
    }

    const size_t R = 64u, C = 128u;
    uint16_t *W = (uint16_t *)malloc(R * C * sizeof(uint16_t));
    uint16_t *x = (uint16_t *)malloc(C * sizeof(uint16_t));
    uint64_t *y = (uint64_t *)malloc(R * sizeof(uint64_t));
    if (!W || !x || !y) { free(W); free(x); free(y); return 1; }

    for (size_t i = 0; i < R * C; i++) {
        float v = (float)((int64_t)(next_u64() % 20001ULL) - 10000LL) * 1e-4f;
        W[i] = f32_to_bf16(v);
    }
    W[0] = 0x0000u; W[1] = 0x8000u; W[2] = 0x002Au; W[3] = 0x8015u;
    for (size_t j = 0; j < C; j++) {
        float v = (float)((int64_t)(next_u64() % 20001ULL) - 10000LL) * 1e-4f;
        x[j] = f32_to_bf16(v);
    }
    x[0] = 0x8000u; x[2] = 0x003Fu; x[3] = 0x8011u;

    for (size_t i = 0; i < R; i++) {
        y[i] = xeno_exact_bf16_dot_m61(W + i * C, x, C);
    }
    if (xeno_exact_freivalds_bf16_matvec_f61(W, x, y, R, C, s1) != 1 ||
        xeno_exact_freivalds_bf16_matvec_f61(W, x, y, R, C, s2) != 1) {
        fprintf(stderr, "FAIL: BF16 Freivalds rejected honest matvec\n");
        free(W); free(x); free(y);
        return 1;
    }

    int caught = 0;
    for (int t = 0; t < 100; t++) {
        size_t pos = (size_t)(next_u64() % R);
        y[pos] ^= 1ULL;
        if (xeno_exact_freivalds_bf16_matvec_f61(W, x, y, R, C, s1 + (uint64_t)t) == 0) caught++;
        y[pos] ^= 1ULL;
    }
    free(W); free(x); free(y);
    if (caught != 100) {
        fprintf(stderr, "FAIL: BF16 Freivalds caught %d/100 tampers\n", caught);
        return 1;
    }
    printf("[PASS] BF16 Freivalds F_{2^61-1} + OS CSPRNG (%s): 100/100 cheats caught\n", src);
    return 0;
}

int main(void) {
    if (test_kulisch_cancellation() != 0) return 1;
    if (test_kulisch_f64_cancellation() != 0) return 1;
    if (test_welford_bucket() != 0) return 1;
    if (test_associative_bf16_and_int8_split() != 0) return 1;
    if (test_universal_freivalds_f61() != 0) return 1;
    if (test_bf16_freivalds_and_os_csprng() != 0) return 1;
    printf("=== ALL WAVE 3A XENO-EXACT VERIFIABLE NUMERICS TESTS PASSED ===\n");
    return 0;
}
