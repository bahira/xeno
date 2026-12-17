/*
 * benchmarks/bench_vocab_horizon.c — Verification & Benchmark Suite for Vocabulary Horizon
 *
 * Compile:
 *   gcc -O3 -march=native -ffp-contract=off -fopenmp -Wall -Wextra -Werror -std=c99 \
 *       -Icore benchmarks/bench_vocab_horizon.c -o bin/bench_vocab_horizon.exe -lm
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "xeno_vocab_horizon.h"

/* ============================================================================
 * Timing & Deterministic RNG
 * ============================================================================ */

static double now_ms(void) {
#if defined(_OPENMP)
    return omp_get_wtime() * 1000.0;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
#endif
}

typedef struct { uint64_t s; } FastRng;

static inline uint64_t rng_next(FastRng *r) {
    r->s += 0x9E3779B97F4A7C15ULL;
    uint64_t z = r->s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline float rng_f32(FastRng *r) {
    return (float)((rng_next(r) >> 40) * (1.0 / 16777216.0));
}

static inline float rng_gauss(FastRng *r) {
    float u1 = rng_f32(r);
    float u2 = rng_f32(r);
    if (u1 < 1e-7f) u1 = 1e-7f;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * u2);
}

/* ============================================================================
 * Synthetic LM-Head Weight Generators (Clustered/Semantic vs Flat Negative Control)
 * ============================================================================ */

/* Clustered semantic LM-head: rows grouped by semantic topics/subword clusters
 * (matching block-ordered vocabulary / frequency-clustered LM-heads). */
static void gen_clustered_lm_head(float *W, float *bias, uint32_t V, uint32_t D,
                                  uint32_t n_clusters, float intra_sigma, uint64_t seed) {
    FastRng rng = { seed };
    float *centers = (float *)malloc((size_t)n_clusters * D * sizeof(float));
    float inv_sqD = 1.0f / sqrtf((float)D);

    for (uint32_t c = 0; c < n_clusters; c++) {
        for (uint32_t d = 0; d < D; d++) {
            centers[(size_t)c * D + d] = rng_gauss(&rng) * inv_sqD * 2.5f;
        }
    }

    uint32_t rows_per_cluster = (V + n_clusters - 1u) / n_clusters;
    #pragma omp parallel for schedule(static)
    for (int64_t ri = 0; ri < (int64_t)V; ri++) {
        uint32_t r = (uint32_t)ri;
        FastRng lrng = { seed ^ ((uint64_t)(r + 1u) * 0x9E3779B97F4A7C15ULL) };
        uint32_t c = r / rows_per_cluster;
        if (c >= n_clusters) c = n_clusters - 1u;
        const float *mu = centers + (size_t)c * D;
        float *wr = W + (size_t)r * D;
        for (uint32_t d = 0; d < D; d++) {
            wr[d] = mu[d] + rng_gauss(&lrng) * intra_sigma * inv_sqD;
        }
        if (bias) bias[r] = rng_gauss(&lrng) * 0.25f;
    }

    free(centers);
}

/* Flat / isotropic random LM-head (negative control: unprunable) */
static void gen_flat_lm_head(float *W, float *bias, uint32_t V, uint32_t D, uint64_t seed) {
    float inv_sqD = 1.0f / sqrtf((float)D);
    #pragma omp parallel for schedule(static)
    for (int64_t ri = 0; ri < (int64_t)V; ri++) {
        uint32_t r = (uint32_t)ri;
        FastRng lrng = { seed ^ ((uint64_t)(r + 1u) * 0xBF58476D1CE4E5B9ULL) };
        float *wr = W + (size_t)r * D;
        for (uint32_t d = 0; d < D; d++) {
            wr[d] = rng_gauss(&lrng) * inv_sqD;
        }
        if (bias) bias[r] = rng_gauss(&lrng) * 0.05f;
    }
}

/* Generate a realistic peaked hidden state aligned with one target token + noise */
static void gen_peaked_query(const float *W, uint32_t V, uint32_t D,
                             uint32_t target_row, float noise_sigma,
                             float *h_out, uint64_t seed) {
    FastRng rng = { seed };
    const float *wt = W + (size_t)(target_row % V) * D;
    float inv_sqD = 1.0f / sqrtf((float)D);
    for (uint32_t d = 0; d < D; d++) {
        h_out[d] = wt[d] * 6.0f + rng_gauss(&rng) * noise_sigma * inv_sqD;
    }
}

static void dense_topk_from_logits(const float *logits, uint32_t V, uint32_t k, XenoVHPair *out) {
    uint32_t cnt = 0;
    for (uint32_t r = 0; r < V; r++) {
        xeno_vh_topk_insert(out, k, &cnt, r, logits[r]);
    }
}

/* ============================================================================
 * Part 1: Strict Correctness Verification (0-Miss Proof)
 * ============================================================================ */

static int run_correctness_suite(void) {
    printf("=== PART 1: CORRECTNESS & 0-MISS PROOF ===\n");
    int fails = 0;

    /* [1A] Bound admissibility on non-aligned V=16387, D=48 with bias */
    {
        uint32_t V = 16387u, D = 48u;
        float *W = (float *)malloc((size_t)V * D * sizeof(float));
        float *b = (float *)malloc((size_t)V * sizeof(float));
        float *h = (float *)malloc((size_t)D * sizeof(float));
        float *logits = (float *)malloc((size_t)V * sizeof(float));

        gen_clustered_lm_head(W, b, V, D, 128u, 0.25f, 1001ULL);
        XenoVHIndex idx;
        if (xeno_vh_build(&idx, W, b, V, D) != 0) {
            fprintf(stderr, "FAIL: xeno_vh_build failed\n");
            return 1;
        }

        uint64_t viol_blk_ball = 0, viol_blk_box = 0;
        uint64_t viol_pg_ball  = 0, viol_pg_box  = 0;

        for (uint32_t qi = 0; qi < 5u; qi++) {
            gen_peaked_query(W, V, D, qi * 3137u + 19u, 0.5f, h, 2000ULL + qi);
            xeno_vh_dense_logits(&idx, h, logits);
            XenoVHQuery q;
            xeno_vh_prepare_query(h, D, idx.d_pad, &q);

            for (uint32_t p = 0; p < idx.n_pages; p++) {
                double ub_ball = xeno_vh_ball_ub(&idx.pg_meta[p], idx.pg_mu + (size_t)p * idx.d_pad, &q, idx.d_pad);
                double ub_box  = xeno_vh_box_ub(&idx.pg_meta[p], idx.pg_lo + (size_t)p * idx.d_pad,
                                                idx.pg_hi + (size_t)p * idx.d_pad, &q, idx.d_pad);
                uint32_t s = idx.pg_meta[p].start, e = s + idx.pg_meta[p].len;
                for (uint32_t r = s; r < e; r++) {
                    if ((double)logits[idx.orig_id[r]] > ub_ball) viol_blk_ball++, viol_pg_ball++;
                    if ((double)logits[idx.orig_id[r]] > ub_box)  viol_pg_box++;
                }
            }
            for (uint32_t bl = 0; bl < idx.n_blocks; bl++) {
                double ub_ball = xeno_vh_ball_ub(&idx.blk_meta[bl], idx.blk_mu + (size_t)bl * idx.d_pad, &q, idx.d_pad);
                double ub_box  = xeno_vh_box_ub(&idx.blk_meta[bl], idx.blk_lo + (size_t)bl * idx.d_pad,
                                                idx.blk_hi + (size_t)bl * idx.d_pad, &q, idx.d_pad);
                uint32_t s = idx.blk_meta[bl].start, e = s + idx.blk_meta[bl].len;
                for (uint32_t r = s; r < e; r++) {
                    if ((double)logits[idx.orig_id[r]] > ub_ball) viol_blk_ball++;
                    if ((double)logits[idx.orig_id[r]] > ub_box)  viol_blk_box++;
                }
            }
            xeno_vh_free_query(&q);
        }

        int ok = (viol_blk_ball == 0 && viol_blk_box == 0 && viol_pg_ball == 0 && viol_pg_box == 0);
        printf("[1A] Bound admissibility (V=%u, D=%u, bias=YES, 5q): blk_ball=%llu blk_box=%llu pg_ball=%llu pg_box=%llu -> %s\n",
               V, D, (unsigned long long)viol_blk_ball, (unsigned long long)viol_blk_box,
               (unsigned long long)viol_pg_ball, (unsigned long long)viol_pg_box, ok ? "PASS" : "FAIL");
        if (!ok) fails++;

        /* [1B] Argmax, Top-16, Top-50 exact match on non-aligned V=16387, D=48 */
        uint32_t misses = 0;
        for (uint32_t qi = 0; qi < 10u; qi++) {
            gen_peaked_query(W, V, D, qi * 1511u + 7u, 0.4f, h, 3000ULL + qi);
            xeno_vh_dense_logits(&idx, h, logits);

            uint32_t ks[3] = { 1u, 16u, 50u };
            for (int ki = 0; ki < 3; ki++) {
                uint32_t k = ks[ki];
                XenoVHPair ref[50], got[50];
                dense_topk_from_logits(logits, V, k, ref);
                xeno_vh_topk(&idx, h, k, got, NULL);
                for (uint32_t j = 0; j < k; j++) {
                    if (ref[j].id != got[j].id || ref[j].score != got[j].score) misses++;
                }
            }
        }
        printf("[1B] Exact Argmax/Top-16/Top-50 (V=%u, D=%u, 10q x 3K): misses=%u -> %s\n",
               V, D, misses, misses == 0 ? "PASS" : "FAIL");
        if (misses != 0) fails++;

        /* [1C] Certified Top-Down Gumbel-Max Categorical Sampler vs Dense Oracle (32 seeds) */
        uint32_t samp_misses = 0;
        float temps[3] = { 0.3f, 0.7f, 1.0f };
        for (uint32_t si = 0; si < 32u; si++) {
            gen_peaked_query(W, V, D, (si * 499u) % V, 0.4f, h, 4000ULL + si);
            float T = temps[si % 3u];
            uint64_t seed = 900001ULL + (uint64_t)si * 7919ULL;
            uint32_t id_ref = 0, id_got = 0;
            double gs_ref = 0.0, gs_got = 0.0;
            xeno_vh_sample_dense_oracle(&idx, h, T, seed, &id_ref, &gs_ref);
            xeno_vh_sample_certified(&idx, h, T, seed, &id_got, &gs_got, NULL);
            if (id_ref != id_got || fabs(gs_ref - gs_got) > 1e-12) samp_misses++;
        }
        printf("[1C] Certified Gumbel-Max Sampler (clustered, 32 seeds, T=0.3/0.7/1.0): misses=%u/32 -> %s\n",
               samp_misses, samp_misses == 0 ? "PASS" : "FAIL");
        if (samp_misses != 0) fails++;

        xeno_vh_free(&idx);
        free(W); free(b); free(h); free(logits);
    }

    /* [1D] Flat negative-control (unprunable) exactness for Top-50 & Gumbel-Max */
    {
        uint32_t V = 8192u, D = 256u;
        float *W = (float *)malloc((size_t)V * D * sizeof(float));
        float *h = (float *)malloc((size_t)D * sizeof(float));
        float *logits = (float *)malloc((size_t)V * sizeof(float));
        gen_flat_lm_head(W, NULL, V, D, 5555ULL);
        XenoVHIndex idx;
        xeno_vh_build(&idx, W, NULL, V, D);

        FastRng rng = { 6666ULL };
        for (uint32_t d = 0; d < D; d++) h[d] = rng_gauss(&rng);
        xeno_vh_dense_logits(&idx, h, logits);

        XenoVHPair ref[50], got[50];
        XenoVHStats st = {0};
        dense_topk_from_logits(logits, V, 50u, ref);
        xeno_vh_topk(&idx, h, 50u, got, &st);
        uint32_t misses = 0;
        for (uint32_t j = 0; j < 50u; j++) {
            if (ref[j].id != got[j].id || ref[j].score != got[j].score) misses++;
        }

        uint32_t sm = 0;
        for (uint32_t si = 0; si < 16u; si++) {
            uint32_t id_ref = 0, id_got = 0;
            double gs_ref = 0.0, gs_got = 0.0;
            uint64_t seed = 77777ULL + si;
            xeno_vh_sample_dense_oracle(&idx, h, 0.8f, seed, &id_ref, &gs_ref);
            xeno_vh_sample_certified(&idx, h, 0.8f, seed, &id_got, &gs_got, NULL);
            if (id_ref != id_got) sm++;
        }
        printf("[1D] Flat negative-control (V=%u, D=%u, fallback=%d): top50_misses=%u, sample_misses=%u/16 -> %s\n",
               V, D, st.used_fallback, misses, sm, (misses == 0 && sm == 0) ? "PASS" : "FAIL");
        if (misses != 0 || sm != 0) fails++;

        xeno_vh_free(&idx);
        free(W); free(h); free(logits);
    }

    printf("Correctness summary: %s\n\n", fails == 0 ? "ALL PASSED (0 MISSES)" : "FAILURES DETECTED");
    return fails;
}

/* ============================================================================
 * Part 2: Live i7-7660U Benchmarks (V=32,768 and Qwen2.5-0.5B V=151,936 x D=896)
 * ============================================================================ */

static int run_bench_case(const char *label, uint32_t V, uint32_t D,
                          int is_clustered, int n_queries) {
    printf("=== BENCH: %s (V=%u, D=%u, %d queries) ===\n", label, V, D, n_queries);

    float *W = (float *)malloc((size_t)V * D * sizeof(float));
    float *h = (float *)malloc((size_t)D * sizeof(float));
    float *logits = (float *)malloc((size_t)V * sizeof(float));
    if (!W || !h || !logits) {
        fprintf(stderr, "OOM allocating V=%u D=%u\n", V, D);
        free(W); free(h); free(logits);
        return 1;
    }

    if (is_clustered) {
        uint32_t n_clusters = (V / XENO_VH_SUPERPAGE);
        if (n_clusters < 64u) n_clusters = 64u;
        gen_clustered_lm_head(W, NULL, V, D, n_clusters, 0.18f, 12345ULL + V);
    } else {
        gen_flat_lm_head(W, NULL, V, D, 54321ULL + V);
    }

    double t0 = now_ms();
    XenoVHIndex idx;
    if (xeno_vh_build(&idx, W, NULL, V, D) != 0) {
        fprintf(stderr, "xeno_vh_build failed\n");
        free(W); free(h); free(logits);
        return 1;
    }
    double build_ms = now_ms() - t0;

    double mb_w   = (double)((size_t)V * idx.d_pad) / (1024.0 * 1024.0);
    double mb_blk = (double)((size_t)idx.n_blocks * (3u * idx.d_pad + sizeof(XenoVHMeta))) / (1024.0 * 1024.0);
    double mb_pg  = (double)((size_t)idx.n_pages  * (3u * idx.d_pad + sizeof(XenoVHMeta))) / (1024.0 * 1024.0);
    printf("  Build: %.1f ms | Mem: INT8_W=%.1f MiB, Blk=%.1f MiB, L3-Pages=%.2f MiB (pages=%u, blks=%u)\n",
           build_ms, mb_w, mb_blk, mb_pg, idx.n_pages, idx.n_blocks);

    /* Generate query batch */
    float *Q = (float *)malloc((size_t)n_queries * D * sizeof(float));
    FastRng qrng = { 99999ULL + V };
    for (int qi = 0; qi < n_queries; qi++) {
        if (is_clustered) {
            uint32_t target = (uint32_t)(rng_next(&qrng) % V);
            gen_peaked_query(W, V, D, target, 0.35f, Q + (size_t)qi * D, 70000ULL + (uint64_t)qi);
        } else {
            for (uint32_t d = 0; d < D; d++) Q[(size_t)qi * D + d] = rng_gauss(&qrng);
        }
    }

    /* Warmup */
    xeno_vh_dense_logits(&idx, Q, logits);
    XenoVHPair dummy[50];
    xeno_vh_topk(&idx, Q, 16u, dummy, NULL);

    /* 1. Dense AVX2 INT8 GEMV baseline */
    double t_dense0 = now_ms();
    uint32_t *ref_argmax = (uint32_t *)malloc((size_t)n_queries * sizeof(uint32_t));
    for (int qi = 0; qi < n_queries; qi++) {
        xeno_vh_dense_logits(&idx, Q + (size_t)qi * D, logits);
        XenoVHPair top1;
        dense_topk_from_logits(logits, V, 1u, &top1);
        ref_argmax[qi] = top1.id;
    }
    double dense_ms = (now_ms() - t_dense0) / (double)n_queries;
    printf("  Dense AVX2 INT8 GEMV : %6.3f ms/tok (1.00x, 0.00%% skipped)\n", dense_ms);

    /* 2. Certified Argmax (Top-1) */
    uint64_t rows_sum = 0;
    uint32_t misses = 0;
    int fb_cnt = 0;
    double t1 = now_ms();
    for (int qi = 0; qi < n_queries; qi++) {
        uint32_t id = 0;
        float sc = 0.0f;
        XenoVHStats st = {0};
        xeno_vh_argmax(&idx, Q + (size_t)qi * D, &id, &sc, &st);
        rows_sum += st.rows_eval;
        fb_cnt += st.used_fallback;
        if (id != ref_argmax[qi]) misses++;
    }
    double ms_top1 = (now_ms() - t1) / (double)n_queries;
    double skip1 = 100.0 * (1.0 - (double)rows_sum / ((double)n_queries * (double)V));
    printf("  Certified Argmax     : %6.3f ms/tok (%5.2fx, %6.2f%% skipped, fb=%d/%d, misses=%u)\n",
           ms_top1, dense_ms / ms_top1, skip1, fb_cnt, n_queries, misses);

    /* 3. Certified Top-16 */
    rows_sum = 0; fb_cnt = 0;
    double t16 = now_ms();
    for (int qi = 0; qi < n_queries; qi++) {
        XenoVHPair top16[16];
        XenoVHStats st = {0};
        xeno_vh_topk(&idx, Q + (size_t)qi * D, 16u, top16, &st);
        rows_sum += st.rows_eval;
        fb_cnt += st.used_fallback;
        if (top16[0].id != ref_argmax[qi]) misses++;
    }
    double ms_top16 = (now_ms() - t16) / (double)n_queries;
    double skip16 = 100.0 * (1.0 - (double)rows_sum / ((double)n_queries * (double)V));
    printf("  Certified Top-16     : %6.3f ms/tok (%5.2fx, %6.2f%% skipped, fb=%d/%d, misses=%u)\n",
           ms_top16, dense_ms / ms_top16, skip16, fb_cnt, n_queries, misses);

    /* 4. Certified Top-50 */
    rows_sum = 0; fb_cnt = 0;
    double t50 = now_ms();
    for (int qi = 0; qi < n_queries; qi++) {
        XenoVHPair top50[50];
        XenoVHStats st = {0};
        xeno_vh_topk(&idx, Q + (size_t)qi * D, 50u, top50, &st);
        rows_sum += st.rows_eval;
        fb_cnt += st.used_fallback;
        if (top50[0].id != ref_argmax[qi]) misses++;
    }
    double ms_top50 = (now_ms() - t50) / (double)n_queries;
    double skip50 = 100.0 * (1.0 - (double)rows_sum / ((double)n_queries * (double)V));
    printf("  Certified Top-50     : %6.3f ms/tok (%5.2fx, %6.2f%% skipped, fb=%d/%d, misses=%u)\n",
           ms_top50, dense_ms / ms_top50, skip50, fb_cnt, n_queries, misses);

    /* 5. Certified Top-Down Gumbel-Max Sampler (T=0.7) + exact verification on first 4 queries */
    rows_sum = 0; fb_cnt = 0;
    uint32_t samp_misses = 0;
    uint32_t *got_samp = (uint32_t *)malloc((size_t)n_queries * sizeof(uint32_t));
    double ts = now_ms();
    for (int qi = 0; qi < n_queries; qi++) {
        XenoVHStats st = {0};
        double gs = 0.0;
        xeno_vh_sample_certified(&idx, Q + (size_t)qi * D, 0.7f, 424242ULL + (uint64_t)qi,
                                 &got_samp[qi], &gs, &st);
        rows_sum += st.rows_eval;
        fb_cnt += st.used_fallback;
    }
    double ms_samp = (now_ms() - ts) / (double)n_queries;
    double skip_s = 100.0 * (1.0 - (double)rows_sum / ((double)n_queries * (double)V));

    int n_verify = n_queries < 4 ? n_queries : 4;
    for (int qi = 0; qi < n_verify; qi++) {
        uint32_t ref_id = 0;
        double ref_gs = 0.0;
        xeno_vh_sample_dense_oracle(&idx, Q + (size_t)qi * D, 0.7f, 424242ULL + (uint64_t)qi,
                                    &ref_id, &ref_gs);
        if (ref_id != got_samp[qi]) samp_misses++;
    }
    printf("  Certified Sample 0.7 : %6.3f ms/tok (%5.2fx, %6.2f%% skipped, fb=%d/%d, oracle_misses=%u/%d)\n\n",
           ms_samp, dense_ms / ms_samp, skip_s, fb_cnt, n_queries, samp_misses, n_verify);

    free(got_samp);
    free(ref_argmax);
    free(Q);
    xeno_vh_free(&idx);
    free(W); free(h); free(logits);
    return (misses != 0 || samp_misses != 0) ? 1 : 0;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
#if defined(_OPENMP)
    printf("XENO Vocabulary Horizon — i7-7660U CPU-Optimal AVX2 INT8 LM-Head (OpenMP threads=%d)\n\n",
           omp_get_max_threads());
#else
    printf("XENO Vocabulary Horizon — Single-Threaded\n\n");
#endif

    int rc = 0;
    rc |= run_correctness_suite();

    printf("=== PART 2: LIVE BENCHMARKS (i7-7660U, AVX2 INT8 vpmaddubsw+vpmaddwd) ===\n\n");
    rc |= run_bench_case("Clustered-32K (Llama-class)",       32768u, 896u, 1, 20);
    rc |= run_bench_case("Flat-32K (negative control)",       32768u, 896u, 0, 10);
    rc |= run_bench_case("Clustered-152K (Qwen2.5-0.5B)",    151936u, 896u, 1, 16);
    rc |= run_bench_case("Flat-152K (negative control)",     151936u, 896u, 0, 8);

    if (rc != 0) {
        fprintf(stderr, "OVERALL: FAILED\n");
        return 1;
    }
    printf("OVERALL: ALL CHECKS & BENCHMARKS PASSED (0 MISSES)\n");
    return 0;
}
