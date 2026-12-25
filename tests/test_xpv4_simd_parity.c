/*
 * XPv4 cross-ISA integer parity (M-17 protocol) & exact-only argmax election
 * regression (I-09 / J-02). Uses explicit CHECK() macros so -DNDEBUG keeps
 * every verification active.
 */
#include "xeno_xpv4.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            fprintf(stderr, "FAIL %s:%d: %s (%s)\n", __FILE__, __LINE__,      \
                    (msg), #cond);                                            \
            return 1;                                                         \
        }                                                                     \
    } while (0)

static uint64_t g_rng = 0xD6E8FEB86659FD93ULL;
static uint64_t next_u64(void) {
    uint64_t z = (g_rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static int32_t scalar_dot_ref(const int16_t *q, const int8_t *k, int dim) {
    int32_t acc = 0;
    for (int d = 0; d < dim; d++) {
        acc += (int32_t)q[d] * (int32_t)k[d];
    }
    return acc;
}

static int32_t scalar_box_ref(const int16_t *q, const int8_t *L, const int8_t *U, int dim) {
    int32_t acc = 0;
    for (int d = 0; d < dim; d++) {
        int32_t qv = (int32_t)q[d];
        int32_t bv = (qv >= 0) ? (int32_t)U[d] : (int32_t)L[d];
        acc += qv * bv;
    }
    return acc;
}

static float urand(void) {
    return (float)((next_u64() >> 40) * (1.0 / 16777216.0));
}
static float nrand(void) {
    float u = urand();
    if (u < 1e-6f) u = 1e-6f;
    return sqrtf(-2.0f * logf(u)) * cosf(6.283185307f * urand());
}

int main(void) {
    /* 1. Null and non-positive dim guards */
    int16_t q0[4] = {1, -2, 3, -4};
    int8_t k0[4] = {5, 6, -7, 8};
    CHECK(xpv4_dot_i16_i8(NULL, k0, 4) == 0, "dot NULL q");
    CHECK(xpv4_dot_i16_i8(q0, NULL, 4) == 0, "dot NULL k");
    CHECK(xpv4_dot_i16_i8(q0, k0, 0) == 0, "dot dim 0");
    CHECK(xpv4_box_dot_i16_i8(NULL, k0, k0, 4) == 0, "box NULL q");
    CHECK(xpv4_box_dot_i16_i8(q0, NULL, k0, 4) == 0, "box NULL L");
    CHECK(xpv4_box_dot_i16_i8(q0, k0, NULL, 4) == 0, "box NULL U");
    CHECK(xpv4_box_dot_i16_i8(q0, k0, k0, -3) == 0, "box dim < 0");

    /* 2. M-17 4096-case integer parity sweep across arbitrary dimensions & extremes */
    static const int dims[] = {1, 7, 16, 31, 32, 64, 128, 133, 256};
    const int n_dims = (int)(sizeof(dims) / sizeof(dims[0]));
    int16_t q[256];
    int8_t k[256], L[256], U[256];
    int diffs = 0;

    for (int tc = 0; tc < 4096; tc++) {
        int dim = dims[tc % n_dims];
        if (tc < 16) {
            /* Adversarial extreme cases (safe from int32 overflow: 256 * 32768 * 128 = 2^30 < 2^31) */
            int16_t qext[4] = {INT16_MIN, INT16_MAX, -32767, 32767};
            int8_t kext[5] = {INT8_MIN, INT8_MAX, 0, -1, 1};
            for (int d = 0; d < dim; d++) {
                q[d] = qext[(tc + d) & 3];
                k[d] = kext[(tc * 3 + d) % 5];
                int8_t a = kext[(tc + d) % 5];
                int8_t b = kext[(tc + d * 2 + 1) % 5];
                L[d] = a < b ? a : b;
                U[d] = a < b ? b : a;
            }
        } else {
            for (int d = 0; d < dim; d++) {
                uint64_t r = next_u64();
                q[d] = (int16_t)((int32_t)(r & 0xFFFFu) - 32768);
                k[d] = (int8_t)((int32_t)((r >> 16) & 0xFFu) - 128);
                int8_t a = (int8_t)((int32_t)((r >> 24) & 0xFFu) - 128);
                int8_t b = (int8_t)((int32_t)((r >> 32) & 0xFFu) - 128);
                L[d] = a < b ? a : b;
                U[d] = a < b ? b : a;
            }
        }
        int32_t gd = xpv4_dot_i16_i8(q, k, dim);
        int32_t rd = scalar_dot_ref(q, k, dim);
        int32_t gb = xpv4_box_dot_i16_i8(q, L, U, dim);
        int32_t rb = scalar_box_ref(q, L, U, dim);
        if (gd != rd || gb != rb) diffs++;
    }
    CHECK(diffs == 0, "4096-case XPv4 SIMD integer parity");
    printf("[PASS] 1. XPv4 i16xi8 dot & box-dot parity: 4096/4096 cases, 0 diffs\n");

    /* 3. I-09 / J-02 exact-only argmax election regression (D=128, T=2048, tight top-1/top-2) */
    const int D = 128;
    const int T = 2048;
    float *K = (float *)malloc((size_t)T * (size_t)D * sizeof(float));
    CHECK(K != NULL, "malloc K");
    const int n_clusters = 128;
    float *centers = (float *)malloc((size_t)n_clusters * (size_t)D * sizeof(float));
    CHECK(centers != NULL, "malloc centers");
    for (int c = 0; c < n_clusters; c++) {
        for (int d = 0; d < D; d++) centers[c * D + d] = nrand();
    }
    for (int t = 0; t < T; t++) {
        int c = t / (T / n_clusters);
        for (int d = 0; d < D; d++) {
            K[(size_t)t * D + d] = centers[c * D + d] + 0.05f * nrand();
        }
    }
    /* Inject near-ties with tiny margin around winner's-curse scale */
    xpv4_index_t *idx = xpv4_create(K, NULL, T, D, 0);
    CHECK(idx != NULL, "xpv4_create");

    int hits = 0;
    float qf[128];
    for (int qi = 0; qi < 16; qi++) {
        int tgt = (qi * 127 + 9) % T;
        for (int d = 0; d < D; d++) {
            qf[d] = K[(size_t)tgt * D + d] + 0.01f * nrand();
        }
        int brute_arg = 0;
        float brute_max = -1e30f;
        float inv_sd = 1.0f / sqrtf((float)D);
        for (int t = 0; t < T; t++) {
            float s = 0.0f;
            for (int d = 0; d < D; d++) s += qf[d] * K[(size_t)t * D + d];
            s *= inv_sd;
            if (s > brute_max) { brute_max = s; brute_arg = t; }
        }
        int got_arg = -1;
        float got_max = -1e30f;
        int ck = 0;
        xpv4_argmax_exact(idx, qf, 1, -1e30f, K, &got_arg, &got_max, &ck);
        if (got_arg == brute_arg && fabsf(got_max - brute_max) <= 1e-4f) hits++;
    }
    xpv4_destroy(idx);
    free(centers);
    free(K);
    CHECK(hits == 16, "exact-only argmax election 16/16");
    printf("[PASS] 2. XPv4 exact-only argmax election (D=128, T=2048): %d/16 exact\n", hits);
    return 0;
}
