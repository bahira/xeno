/*
 * tests/test_hkv_l4.c — Verification & benchmark for core/xeno_hkv_l4.h
 * SPDX-License-Identifier: MIT
 *
 * Uses explicit CHECK() macros (never <assert.h>) so -DNDEBUG runs every check.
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

#if defined(_WIN32)
#include <process.h>
#endif

#include "xeno_hkv_l4.h"

static int g_fails = 0;
#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));  \
            g_fails++;                                                         \
        }                                                                      \
    } while (0)

/* Deterministic SplitMix64 PRNG */
static uint64_t g_rng = 0x9E3779B97F4A7C15ULL;
static uint64_t rng_u64(void) {
    uint64_t z = (g_rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static float rng_f32(float lo, float hi) {
    double u = (double)(rng_u64() >> 11) * (1.0 / 9007199254740992.0);
    return (float)((double)lo + u * ((double)hi - (double)lo));
}

static double now_ms(void) {
#if defined(_WIN32)
    return (double)clock() * 1000.0 / (double)CLOCKS_PER_SEC;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
#endif
}

static void make_tmp_prefix(char *out, size_t n, const char *tag) {
#if defined(_WIN32)
    const char *tmp = getenv("TEMP");
    if (!tmp || tmp[0] == '\0') tmp = ".";
    snprintf(out, n, "%s\\xeno_hkv_%s_%d", tmp, tag, _getpid());
#else
    snprintf(out, n, "/tmp/xeno_hkv_%s_%lu", tag, (unsigned long)getpid());
#endif
}

static void brute_force_topk_i8(
    const float   *k_hat,   /* [N * D] */
    const int32_t *pos,     /* [N] */
    uint32_t       N,
    uint32_t       D,
    const float   *q,       /* [D] */
    uint32_t       k,
    int32_t       *out_pos,
    float         *out_sc
) {
    XenoHkvTopItem *heap = (XenoHkvTopItem *)malloc((size_t)k * sizeof(XenoHkvTopItem));
    uint32_t hn = 0;
    for (uint32_t i = 0; i < N; ++i) {
        double acc = 0.0;
        for (uint32_t j = 0; j < D; ++j) acc += (double)q[j] * (double)k_hat[(size_t)i * D + j];
        xeno_hkv_topk_insert(heap, &hn, k, (float)acc, (uint64_t)i, pos[i]);
    }
    for (uint32_t i = 0; i < hn; ++i) {
        out_pos[i] = heap[i].pos;
        out_sc[i] = heap[i].score;
    }
    free(heap);
}

static void test_box_soundness(void) {
    const uint32_t D = 64u;
    const uint32_t B = XENO_HKV_BLOCK_TOKS;
    g_rng = 0x12345678ABCDEF01ULL;

    int violations_hat = 0;
    int violations_fp32 = 0;
    float scales[] = {1e-6f, 1e-3f, 0.01f, 1.0f, 13.7f, 1000.0f, 1e5f};
    const uint32_t n_trials = 200u;

    for (uint32_t tr = 0; tr < n_trials; ++tr) {
        float sc = scales[tr % (sizeof(scales) / sizeof(scales[0]))];
        float k_raw[16 * 64];
        int8_t k_q[16 * 64];
        float ks[16];
        double amax = 0.0;
        float max_ks = 0.0f;

        for (uint32_t t = 0; t < B; ++t) {
            for (uint32_t j = 0; j < D; ++j) {
                float v = (tr == 0u && j == 0u) ? 0.0f : rng_f32(-sc, sc);
                /* Adversarial edge: force exact +/-max to stress ceil()->128 clip bug */
                if ((tr % 7u == 3u) && (t == 0u) && (j == 1u)) v = sc;
                if ((tr % 7u == 3u) && (t == 1u) && (j == 1u)) v = -sc;
                k_raw[t * D + j] = v;
            }
            xeno_hkv_quantize_row_i8(k_raw + t * D, D, k_q + t * D, &ks[t]);
            if (ks[t] > max_ks) max_ks = ks[t];
            for (uint32_t j = 0; j < D; ++j) {
                double a = fabs((double)k_q[t * D + j] * (double)ks[t]);
                if (a > amax) amax = a;
            }
        }
        float bscale = (amax > 0.0) ? xeno_hkv_f32_up(amax / 127.0) : 0.0f;
        int8_t bmin[64], bmax[64];
        if (bscale == 0.0f) {
            memset(bmin, 0, D); memset(bmax, 0, D);
        } else {
            double bs_d = (double)bscale;
            for (uint32_t j = 0; j < D; ++j) {
                double lo = (double)k_q[j] * (double)ks[0], hi = lo;
                for (uint32_t t = 1; t < B; ++t) {
                    double v = (double)k_q[t * D + j] * (double)ks[t];
                    if (v < lo) lo = v;
                    if (v > hi) hi = v;
                }
                double ql = floor(lo / bs_d), qh = ceil(hi / bs_d);
                if (ql < -127.0) ql = -127.0;
                if (qh > 127.0)  qh = 127.0;
                while (ql * bs_d > lo && ql > -127.0) ql -= 1.0;
                while (qh * bs_d < hi && qh < 127.0)  qh += 1.0;
                bmin[j] = (int8_t)ql;
                bmax[j] = (int8_t)qh;
            }
        }

        for (uint32_t qi = 0; qi < 10u; ++qi) {
            float q[64];
            for (uint32_t j = 0; j < D; ++j) q[j] = rng_f32(-5.0f, 5.0f);
            double ub_hat = xeno_hkv_box_ub_f32(q, bmin, bmax, bscale, D);
            double ub_fp32 = xeno_hkv_box_ub_fp32_exact(q, bmin, bmax, bscale, max_ks, D);
            for (uint32_t t = 0; t < B; ++t) {
                double dot_hat = (double)xeno_hkv_dot_q_i8_f32(q, k_q + t * D, ks[t], D);
                double dot_raw = 0.0;
                for (uint32_t j = 0; j < D; ++j) dot_raw += (double)q[j] * (double)k_raw[t * D + j];
                if (ub_hat < dot_hat) violations_hat++;
                if (ub_fp32 < dot_raw) violations_fp32++;
            }
        }
    }
    CHECK(violations_hat == 0, "soundness violation: UB_hat < dot_hat");
    CHECK(violations_fp32 == 0, "soundness violation: UB_fp32 < dot_raw");
    printf("[OK] test_box_soundness: trials=%u viol_hat=%d viol_fp32=%d\n",
           n_trials, violations_hat, violations_fp32);
}

static void make_clustered_dataset(
    uint32_t N, uint32_t D, uint32_t n_clusters,
    float *k_out, float *v_out, int32_t *pos_out, float *k_hat_out
) {
    float *centers = (float *)malloc((size_t)n_clusters * D * sizeof(float));
    for (uint32_t c = 0; c < n_clusters; ++c) {
        for (uint32_t j = 0; j < D; ++j) centers[c * D + j] = rng_f32(-2.0f, 2.0f);
    }
    /* Cluster-contiguous layout yields tight block boxes just like angular KV pages */
    for (uint32_t i = 0; i < N; ++i) {
        uint32_t c = (i * n_clusters) / N;
        pos_out[i] = (int32_t)i;
        int8_t qrow[256];
        float ks = 0.0f;
        for (uint32_t j = 0; j < D; ++j) {
            k_out[(size_t)i * D + j] = centers[c * D + j] + rng_f32(-0.15f, 0.15f);
            v_out[(size_t)i * D + j] = rng_f32(-1.0f, 1.0f);
        }
        xeno_hkv_quantize_row_i8(k_out + (size_t)i * D, D, qrow, &ks);
        for (uint32_t j = 0; j < D; ++j) {
            k_hat_out[(size_t)i * D + j] = (float)qrow[j] * ks;
        }
    }
    free(centers);
}

static void test_exact_bnb_and_span_and_tamper(void) {
    const uint32_t N = 2048u;
    const uint32_t D = 64u;
    const uint32_t K = 8u;
    const uint32_t n_queries = 64u;
    g_rng = 0xDEADBEEFCAFEBABEULL;

    float *k_raw = (float *)malloc((size_t)N * D * sizeof(float));
    float *v_raw = (float *)malloc((size_t)N * D * sizeof(float));
    float *k_hat = (float *)malloc((size_t)N * D * sizeof(float));
    int32_t *pos = (int32_t *)malloc((size_t)N * sizeof(int32_t));
    make_clustered_dataset(N, D, 64u, k_raw, v_raw, pos, k_hat);

    char prefix[256];
    make_tmp_prefix(prefix, sizeof(prefix), "test");
    XenoHkvArchive arch;
    int rc = xeno_hkv_archive_open(&arch, prefix, D, XENO_HKV_FLAG_DEFAULT);
    CHECK(rc == XENO_HKV_OK, "archive_open failed");
    rc = xeno_hkv_archive_append_f32(&arch, k_raw, v_raw, pos, N);
    CHECK(rc == XENO_HKV_OK, "archive_append_f32 failed");

    uint32_t total_misses = 0u;
    uint32_t total_pruned = 0u;
    uint32_t total_blocks = 0u;
    uint32_t total_preads = 0u;
    uint32_t total_opened = 0u;

    for (uint32_t qi = 0; qi < n_queries; ++qi) {
        /* Target a specific token neighborhood to test selective pruning */
        uint32_t target = (qi * 31u) % N;
        float q[64];
        for (uint32_t j = 0; j < D; ++j) q[j] = k_hat[(size_t)target * D + j] + rng_f32(-0.05f, 0.05f);

        int32_t ref_pos[8], got_pos[8];
        float ref_sc[8], got_sc[8];
        brute_force_topk_i8(k_hat, pos, N, D, q, K, ref_pos, ref_sc);

        uint32_t out_n = 0;
        XenoHkvQueryStats st;
        rc = xeno_hkv_query_exact_topk(&arch, q, K, 0, 0, 0u, got_pos, got_sc, NULL, NULL, &out_n, K, &st);
        CHECK(rc == XENO_HKV_OK, "exact query failed");
        CHECK(out_n == K, "out_n != K");
        CHECK(st.exact_cert == 1, "exact_cert != 1");
        for (uint32_t i = 0; i < K; ++i) {
            if (got_pos[i] != ref_pos[i]) total_misses++;
        }
        total_pruned += st.blocks_pruned;
        total_blocks += st.blocks_total;
        total_preads += st.pread_calls;
        total_opened += st.blocks_opened;
    }

    CHECK(total_misses == 0u, "exact B&B had recall misses vs brute force");
    CHECK(total_pruned > 0u, "expected blocks_pruned > 0");
    CHECK(total_preads <= total_opened + n_queries, "pread coalescing check failed");
    printf("[OK] test_exact_bnb: queries=%u misses=%u pruned=%.2f%% pread_calls=%u (opened=%u)\n",
           n_queries, total_misses,
           100.0 * (double)total_pruned / (double)total_blocks,
           total_preads, total_opened);

    /* Span expansion [-1..+4] around single needle hit */
    {
        uint32_t needle_idx = 500u;
        float q[64];
        for (uint32_t j = 0; j < D; ++j) q[j] = k_hat[(size_t)needle_idx * D + j] * 10.0f;
        /* Boost needle itself to be unambiguous unique top-1 */
        int32_t exp_pos[16];
        float exp_sc[16];
        uint32_t out_n = 0;
        XenoHkvQueryStats st;
        rc = xeno_hkv_query_exact_topk(&arch, q, 1u, -1, 4, 0u, exp_pos, exp_sc, NULL, NULL, &out_n, 16u, &st);
        CHECK(rc == XENO_HKV_OK, "span query failed");
        CHECK(out_n == 6u, "span [-1..+4] for k=1 must yield 6 contiguous unique tokens");
        for (uint32_t i = 1; i < out_n; ++i) {
            CHECK(exp_pos[i] == exp_pos[i - 1] + 1, "span tokens not contiguous");
        }
        printf("[OK] test_span_expansion: out_n=%u range=[%d..%d]\n",
               out_n, exp_pos[0], exp_pos[out_n - 1]);
    }

    /* CRC32C 1-byte tamper detection */
    {
        uint8_t byte = 0;
        rc = xeno_hkv_io_pread(&arch, 0, &byte, 1u, 7u);
        CHECK(rc == XENO_HKV_OK, "read tamper byte failed");
        byte ^= 0x01u;
        rc = xeno_hkv_io_pwrite(&arch, 0, &byte, 1u, 7u);
        CHECK(rc == XENO_HKV_OK, "write tamper byte failed");

        float q[64];
        for (uint32_t j = 0; j < D; ++j) q[j] = k_hat[j];
        int32_t got_pos[8];
        uint32_t out_n = 0;
        XenoHkvQueryStats st;
        rc = xeno_hkv_query_exact_topk(&arch, q, K, 0, 0, 0u, got_pos, NULL, NULL, NULL, &out_n, K, &st);
        CHECK(rc == XENO_HKV_ERR_CORRUPT, "expected XENO_HKV_ERR_CORRUPT on tampered block");
        printf("[OK] test_crc32c_tamper: rc=%d (ERR_CORRUPT)\n", rc);
    }

    xeno_hkv_archive_close(&arch, 1);
    free(k_raw); free(v_raw); free(k_hat); free(pos);
}

static void test_gate_and_tomography(void) {
    const uint32_t L = 6u, n_exit = 4u, D = 8u;
    const uint32_t in_dim = 4u * D + XENO_HKV_FEAT_SCALARS;
    const uint32_t hid = 4u;
    float k_buf[6 * 8], v_buf[6 * 8];
    float feats[4 * (4 * 8 + 6)];
    memset(k_buf, 0, sizeof(k_buf));
    memset(v_buf, 0, sizeof(v_buf));
    /* Include zero-norm token 0 and normal tokens 1..5 */
    for (uint32_t i = 1; i < L; ++i) {
        for (uint32_t j = 0; j < D; ++j) {
            k_buf[i * D + j] = (float)(i + j) * 0.1f;
            v_buf[i * D + j] = (float)(i * 2 + j) * 0.05f;
        }
    }
    int rc = xeno_hkv_l1_exit_features_f32(k_buf, v_buf, L, n_exit, D, feats);
    CHECK(rc == XENO_HKV_OK, "l1_exit_features failed");
    for (uint32_t i = 0; i < n_exit * in_dim; ++i) {
        CHECK(isfinite(feats[i]), "non-finite feature produced");
    }
    float w1[(4 * 8 + 6) * 4];
    float b1[4] = {0.1f, -0.1f, 0.2f, 0.0f};
    float w2[4] = {0.5f, -0.3f, 0.2f, 0.4f};
    for (uint32_t i = 0; i < in_dim * hid; ++i) w1[i] = 0.01f * (float)((int)(i % 7u) - 3);
    float s0 = xeno_hkv_gate_score_f32(feats, w1, b1, w2, 0.05f, NULL, NULL, in_dim, hid);
    CHECK(isfinite(s0), "gate score non-finite");

    /* Verify tomography allocator invariants */
    float ret[8] = {0.01f, 0.02f, 0.9f, 0.8f, 0.05f, 0.03f, 0.7f, 0.01f};
    float exc[8] = {0.0f, 0.0f, 0.1f, 0.1f, 0.0f, 0.0f, 0.1f, 0.0f};
    int32_t ks[8];
    uint8_t l4[8];
    rc = xeno_hkv_allocate_groups(ret, exc, 4u, 2u, 512, 16, 256, 16, 2.0f, 1.3f, ks, 0.25f, l4);
    CHECK(rc == XENO_HKV_OK, "allocate_groups failed");
    int32_t sum_k = 0;
    int l4_cnt = 0;
    for (int i = 0; i < 8; ++i) {
        CHECK(ks[i] >= 16 && ks[i] <= 256 && (ks[i] % 16 == 0), "slot bounds/granularity violated");
        sum_k += ks[i];
        l4_cnt += (int)l4[i];
    }
    CHECK(sum_k == 512, "slot sum != total_slots");
    CHECK(l4_cnt == 2, "l4 mask count != 25% of 8");
    CHECK(l4[2] == 1u && l4[3] == 1u, "expected highest retrieval groups in L4 mask");
    printf("[OK] test_gate_and_tomography: gate_s0=%.5f sum_k=%d l4_cnt=%d\n", s0, sum_k, l4_cnt);
}

static void run_bench(void) {
    const uint32_t N = 8192u, D = 64u, K = 16u, n_q = 64u;
    g_rng = 0x51A7F00DCAFE1234ULL;
    float *k_raw = (float *)malloc((size_t)N * D * sizeof(float));
    float *v_raw = (float *)malloc((size_t)N * D * sizeof(float));
    float *k_hat = (float *)malloc((size_t)N * D * sizeof(float));
    int32_t *pos = (int32_t *)malloc((size_t)N * sizeof(int32_t));
    make_clustered_dataset(N, D, 256u, k_raw, v_raw, pos, k_hat);

    char prefix[256];
    make_tmp_prefix(prefix, sizeof(prefix), "bench");
    XenoHkvArchive arch;
    int rc = xeno_hkv_archive_open(&arch, prefix, D, XENO_HKV_FLAG_DEFAULT);
    CHECK(rc == XENO_HKV_OK, "bench open failed");
    double t0 = now_ms();
    rc = xeno_hkv_archive_append_f32(&arch, k_raw, v_raw, pos, N);
    double t_append = now_ms() - t0;
    CHECK(rc == XENO_HKV_OK, "bench append failed");

    uint32_t misses = 0, sum_pruned = 0, sum_total = 0, sum_opened = 0, sum_preads = 0;
    uint64_t sum_bytes = 0;
    t0 = now_ms();
    for (uint32_t qi = 0; qi < n_q; ++qi) {
        uint32_t target = (qi * 127u) % N;
        float q[64];
        for (uint32_t j = 0; j < D; ++j) q[j] = k_hat[(size_t)target * D + j] + rng_f32(-0.03f, 0.03f);
        int32_t ref_p[16], got_p[16];
        float ref_s[16], got_s[16];
        brute_force_topk_i8(k_hat, pos, N, D, q, K, ref_p, ref_s);
        uint32_t out_n = 0;
        XenoHkvQueryStats st;
        rc = xeno_hkv_query_exact_topk(&arch, q, K, 0, 0, 0u, got_p, got_s, NULL, NULL, &out_n, K, &st);
        CHECK(rc == XENO_HKV_OK && out_n == K && st.exact_cert == 1, "bench query failed");
        for (uint32_t i = 0; i < K; ++i) {
            if (got_p[i] != ref_p[i]) misses++;
        }
        sum_pruned += st.blocks_pruned;
        sum_total += st.blocks_total;
        sum_opened += st.blocks_opened;
        sum_preads += st.pread_calls;
        sum_bytes += st.bytes_read;
    }
    double t_query = now_ms() - t0;
    CHECK(misses == 0u, "bench exactness failed");

    printf("BENCH_HKV_C99 simd=%s N=%u D=%u K=%u queries=%u append_ms=%.2f avg_query_ms=%.3f misses=%u pruned_pct=%.2f avg_opened=%.2f avg_preads=%.2f avg_bytes=%.0f\n",
           XENO_HKV_USE_AVX2 ? "AVX2" : "SCALAR",
           N, D, K, n_q, t_append, t_query / (double)n_q, misses,
           100.0 * (double)sum_pruned / (double)sum_total,
           (double)sum_opened / (double)n_q,
           (double)sum_preads / (double)n_q,
           (double)sum_bytes / (double)n_q);

    xeno_hkv_archive_close(&arch, 1);
    free(k_raw); free(v_raw); free(k_hat); free(pos);
}

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "--bench") == 0) {
        run_bench();
        return g_fails ? 1 : 0;
    }
    test_box_soundness();
    test_exact_bnb_and_span_and_tamper();
    test_gate_and_tomography();
    if (g_fails == 0) {
        printf("PASS: test_hkv_l4 (%s)\n", XENO_HKV_USE_AVX2 ? "AVX2" : "SCALAR");
        return 0;
    }
    fprintf(stderr, "FAIL: test_hkv_l4 (%d failures)\n", g_fails);
    return 1;
}
