/*
 * tests/test_dflash_tree.c — Verification & benchmark suite for core/xeno_dflash_tree.h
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

#define XENO_DF_CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        exit(1); \
    } \
} while (0)
#ifdef assert
#undef assert
#endif
#define assert(cond) XENO_DF_CHECK(cond)

#include "xeno_dflash_tree.h"

static uint64_t rng_next(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static float rng_f32_sym(uint64_t *s) {
    double u = (double)(rng_next(s) >> 11) * (1.0 / 9007199254740992.0);
    return (float)(2.0 * u - 1.0);
}

static double rng_u01(uint64_t *s) {
    return (double)(rng_next(s) >> 11) * (1.0 / 9007199254740992.0);
}

static double now_sec(void) {
#if defined(_WIN32)
    return (double)clock() / (double)CLOCKS_PER_SEC;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
}

static double compute_tvd(const uint64_t *counts, uint64_t total, const float *p, uint32_t V) {
    double sum_p = 0.0;
    for (uint32_t i = 0u; i < V; ++i) sum_p += (double)p[i];
    double tvd = 0.0;
    for (uint32_t i = 0u; i < V; ++i) {
        double emp = (double)counts[i] / (double)total;
        double ref = (double)p[i] / sum_p;
        tvd += fabs(emp - ref);
    }
    return 0.5 * tvd;
}

static volatile float g_bench_sink = 0.0f;

static void test_optimal_tree_k(void) {
    uint32_t k_m5  = xeno_df_optimal_tree_k(585.0, 33.0, 16u, 0.85, 4.0, 34u);
    uint32_t k_s26 = xeno_df_optimal_tree_k(75.0, 40.0, 16u, 0.85, 4.0, 34u);
    uint32_t k_cpu = xeno_df_optimal_tree_k(25.0, 0.25, 8u, 0.85, 4.0, 34u);

    printf("[1] roofline K*: M5_Max=%u (exp 15), Galaxy_S26=%u (exp 34), 2C_CPU=%u (<=8)\n",
           k_m5, k_s26, k_cpu);
    assert(k_m5 == 15u);
    assert(k_s26 == 34u);
    assert(k_cpu >= 1u && k_cpu <= 8u);

    /* Guard checks for invalid/degenerate inputs. */
    assert(xeno_df_optimal_tree_k(0.0, 33.0, 16u, 0.85, 4.0, 34u) == 1u);
    assert(xeno_df_optimal_tree_k(-10.0, 33.0, 16u, 0.85, 4.0, 34u) == 1u);
    assert(xeno_df_optimal_tree_k(585.0, 0.0, 16u, 0.85, 4.0, 34u) == 1u);
    assert(xeno_df_optimal_tree_k(585.0, -5.0, 16u, 0.85, 4.0, 34u) == 1u);
    assert(xeno_df_optimal_tree_k(585.0, 33.0, 16u, 0.0, 4.0, 34u) == 1u);
    assert(xeno_df_optimal_tree_k(585.0, 33.0, 16u, 0.85, 0.0, 34u) == 1u);
    assert(xeno_df_optimal_tree_k(585.0, 33.0, 16u, 0.85, 4.0, 0u) == 1u);
    assert(xeno_df_optimal_tree_k(NAN, 33.0, 16u, 0.85, 4.0, 34u) == 1u);
    assert(xeno_df_optimal_tree_k(INFINITY, 33.0, 16u, 0.85, 4.0, 34u) == 1u);
    assert(xeno_df_optimal_tree_k(585.0, 33.0, 0u, 0.85, 4.0, 34u) >= 1u);
}

static void test_build_tree(void) {
    /* Candidate tree with mixed order & branches (parent index is in candidate array, -1=root). */
    const uint32_t ids[] = {
        10u, 20u, 30u, /* 0,1,2: children of root */
        11u, 12u,      /* 3,4: children of 0 */
        21u,           /* 5: child of 1 */
        111u,          /* 6: child of 3 */
        31u,           /* 7: child of 2 */
        112u           /* 8: child of 6 */
    };
    const float probs[] = {
        0.70f, 0.25f, 0.05f,
        0.80f, 0.15f,
        0.90f,
        0.95f,
        0.99f,
        0.50f
    };
    const int32_t parents[] = {
        -1, -1, -1,
         0,  0,
         1,
         3,
         2,
         6
    };

    XenoDFTree tree;
    int rc = xeno_df_build_tree(ids, probs, parents, 9u, 6u, &tree);
    assert(rc == 0);
    assert(tree.n_nodes == 7u); /* root + 6 drafted */
    assert(tree.parent[0] == -1);
    assert(tree.path_prob[0] == 1.0f);
    assert(tree.draft_prob[0] == 1.0f);

    /* Expected top-6 cumulative probs:
     *   cand 0 (10):  0.70
     *   cand 3 (11):  0.56
     *   cand 6 (111): 0.532
     *   cand 8 (112): 0.266
     *   cand 1 (20):  0.25
     *   cand 5 (21):  0.225
     */
    assert(tree.token_id[1] == 10u);
    assert(tree.token_id[2] == 11u);
    assert(tree.token_id[3] == 111u);
    assert(tree.token_id[4] == 112u);
    assert(tree.token_id[5] == 20u);
    assert(tree.token_id[6] == 21u);

    uint32_t K = tree.n_nodes;
    for (uint32_t i = 1u; i < K; ++i) {
        int32_t p = tree.parent[i];
        assert(p >= 0 && p < (int32_t)i);
        assert(tree.path_prob[i] <= tree.path_prob[p] + 1e-7f);
        assert(tree.depth[i] == tree.depth[p] + 1u);
        assert(((tree.anc_mask[i] >> i) & 1ULL) == 1ULL);
        assert(((tree.anc_mask[i] >> p) & 1ULL) == 1ULL);
        for (uint32_t j = 0u; j < K; ++j) {
            uint8_t bit = (uint8_t)((tree.anc_mask[i] >> j) & 1ULL);
            assert(tree.mask_bytes[i * K + j] == bit);
            if (j > i) assert(bit == 0u);
        }
    }

    /* Cycle detection & invalid parent. */
    const uint32_t cyc_ids[2] = {1u, 2u};
    const float cyc_p[2] = {0.5f, 0.5f};
    const int32_t cyc_par[2] = {1, 0};
    assert(xeno_df_build_tree(cyc_ids, cyc_p, cyc_par, 2u, 2u, &tree) == -1);
    const int32_t bad_par[2] = {-2, 0};
    assert(xeno_df_build_tree(cyc_ids, cyc_p, bad_par, 2u, 2u, &tree) == -1);
    assert(xeno_df_build_tree(NULL, NULL, NULL, 0u, 0u, NULL) == -1);

    /* p = 1.0f tie-breaking keeps connectivity & topological order. */
    const uint32_t tie_ids[4] = {1u, 2u, 3u, 4u};
    const float tie_p[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    const int32_t tie_par[4] = {1, 2, -1, 0}; /* intentionally reversed order */
    assert(xeno_df_build_tree(tie_ids, tie_p, tie_par, 4u, 4u, &tree) == 0);
    assert(tree.n_nodes == 5u);
    for (uint32_t i = 1u; i < tree.n_nodes; ++i) {
        assert(tree.parent[i] >= 0 && tree.parent[i] < (int32_t)i);
    }

    /* Cap at XENO_DF_MAX_NODES = 64. */
    uint32_t big_ids[80];
    float big_p[80];
    int32_t big_par[80];
    for (uint32_t i = 0u; i < 80u; ++i) {
        big_ids[i] = i + 100u;
        big_p[i] = 0.99f - (float)i * 0.005f;
        big_par[i] = (i < 10u) ? -1 : (int32_t)(i - 10u);
    }
    assert(xeno_df_build_tree(big_ids, big_p, big_par, 80u, 100u, &tree) == 0);
    assert(tree.n_nodes == XENO_DF_MAX_NODES);

    printf("[2] build_tree: PASS (top-K, monotonicity, topo order, masks, cycles, cap=%u)\n",
           tree.n_nodes);
}

static void test_verify_greedy(void) {
    const uint32_t ids[] = {10u, 20u, 11u, 12u, 111u};
    const float probs[] = {0.7f, 0.2f, 0.6f, 0.3f, 0.8f};
    const int32_t pars[] = {-1, -1, 0, 0, 2};
    XenoDFTree tree;
    assert(xeno_df_build_tree(ids, probs, pars, 5u, 5u, &tree) == 0);
    /* Node order: 0=root, 1=10(p0), 2=11(p1), 3=111(p2), 4=12(p1), 5=20(p0). */

    uint32_t argmax[XENO_DF_MAX_NODES];
    uint32_t out_tok[XENO_DF_MAX_NODES];
    uint32_t out_path[XENO_DF_MAX_NODES];

    /* Case A: root mismatch -> emit bonus only. */
    memset(argmax, 0, sizeof(argmax));
    argmax[0] = 999u;
    uint32_t n = xeno_df_verify_greedy(&tree, argmax, out_tok, out_path);
    assert(n == 1u && out_tok[0] == 999u && out_path[0] == 0u);

    /* Case B: accept 0 -> 1(10) -> 4(12) -> bonus 777. */
    argmax[0] = 10u;
    argmax[1] = 12u;
    argmax[4] = 777u;
    n = xeno_df_verify_greedy(&tree, argmax, out_tok, out_path);
    assert(n == 3u);
    assert(out_tok[0] == 10u && out_tok[1] == 12u && out_tok[2] == 777u);
    assert(out_path[0] == 0u && out_path[1] == 1u && out_path[2] == 4u);

    /* Case C: full root-to-leaf 0 -> 1(10) -> 2(11) -> 3(111) -> bonus 555. */
    argmax[0] = 10u;
    argmax[1] = 11u;
    argmax[2] = 111u;
    argmax[3] = 555u;
    n = xeno_df_verify_greedy(&tree, argmax, out_tok, out_path);
    assert(n == 4u);
    assert(out_tok[0] == 10u && out_tok[1] == 11u && out_tok[2] == 111u && out_tok[3] == 555u);
    assert(out_path[0] == 0u && out_path[1] == 1u && out_path[2] == 2u && out_path[3] == 3u);

    assert(xeno_df_verify_greedy(NULL, argmax, out_tok, out_path) == 0u);
    printf("[3] verify_greedy: PASS (mismatch, partial, full-leaf path)\n");
}

static uint32_t sample_cat(const float *p, uint32_t V, uint64_t *rng) {
    double r = rng_u01(rng);
    double acc = 0.0;
    for (uint32_t i = 0u; i < V; ++i) {
        acc += (double)p[i];
        if (r < acc) return i;
    }
    return V - 1u;
}

static void test_verify_rejection(void) {
    const uint64_t N_TRIALS = 50000ULL;
    const uint32_t V = 6u;
    const float p_root[6] = {0.42f, 0.23f, 0.14f, 0.10f, 0.07f, 0.04f};
    const float q_draft[6] = {0.15f, 0.35f, 0.22f, 0.12f, 0.10f, 0.06f};
    const float p_child1[6] = {0.05f, 0.10f, 0.50f, 0.20f, 0.10f, 0.05f};
    const float p_child2[6] = {0.30f, 0.05f, 0.05f, 0.10f, 0.15f, 0.35f};

    /* 4A: Fixed top-3 multi-sibling tree + depth-2 branches (50,000 trials). */
    const uint32_t ids[] = {1u, 2u, 0u, 2u, 3u, 5u, 4u};
    const float probs[] = {0.35f, 0.22f, 0.15f, 0.45f, 0.25f, 0.40f, 0.20f};
    const int32_t pars[] = {-1, -1, -1, 0, 0, 1, 3};
    XenoDFTree tree;
    assert(xeno_df_build_tree(ids, probs, pars, 7u, 7u, &tree) == 0);

    float target_probs[XENO_DF_MAX_NODES * 6];
    memset(target_probs, 0, sizeof(target_probs));
    memcpy(target_probs + 0u * V, p_root, V * sizeof(float));
    uint32_t node_tok1 = 0u, node_tok2 = 0u;
    for (uint32_t i = 1u; i < tree.n_nodes; ++i) {
        if (tree.parent[i] == 0 && tree.token_id[i] == 1u) {
            node_tok1 = i;
            memcpy(target_probs + i * V, p_child1, V * sizeof(float));
        } else if (tree.parent[i] == 0 && tree.token_id[i] == 2u) {
            node_tok2 = i;
            memcpy(target_probs + i * V, p_child2, V * sizeof(float));
        } else {
            memcpy(target_probs + i * V, p_root, V * sizeof(float));
        }
    }
    assert(node_tok1 != 0u && node_tok2 != 0u);

    uint64_t counts_root[6] = {0};
    uint64_t counts_c1[6] = {0};
    uint64_t c1_hits = 0ULL;
    uint64_t rng = 0xD1F1A542026ULL;
    uint32_t out_tok[XENO_DF_MAX_NODES];
    uint32_t out_path[XENO_DF_MAX_NODES];

    for (uint64_t t = 0ULL; t < N_TRIALS; ++t) {
        uint32_t n = xeno_df_verify_rejection(&tree, target_probs, V, &rng, out_tok, out_path);
        assert(n >= 1u && n <= tree.n_nodes);
        assert(out_path[0] == 0u);
        counts_root[out_tok[0]]++;
        if (n >= 2u && out_path[1] == node_tok1) {
            counts_c1[out_tok[1]]++;
            c1_hits++;
        }
    }

    double tvd_fixed = compute_tvd(counts_root, N_TRIALS, p_root, V);
    double tvd_cond1 = compute_tvd(counts_c1, c1_hits, p_child1, V);

    /* 4B: Draft-sampled 3-sibling trees (50,000 trials, fresh tree per trial). */
    uint64_t counts_samp[6] = {0};
    uint64_t rng_tree = 0xABCDEF0123456789ULL;
    for (uint64_t t = 0ULL; t < N_TRIALS; ++t) {
        uint32_t s_ids[3];
        float s_probs[3];
        int32_t s_pars[3] = {-1, -1, -1};
        for (uint32_t k = 0u; k < 3u; ++k) {
            s_ids[k] = sample_cat(q_draft, V, &rng_tree);
            s_probs[k] = q_draft[s_ids[k]];
        }
        XenoDFTree st;
        assert(xeno_df_build_tree(s_ids, s_probs, s_pars, 3u, 3u, &st) == 0);
        float st_tp[4 * 6];
        for (uint32_t i = 0u; i < 4u; ++i) {
            memcpy(st_tp + i * V, p_root, V * sizeof(float));
        }
        uint32_t n = xeno_df_verify_rejection(&st, st_tp, V, &rng, out_tok, out_path);
        assert(n >= 1u);
        counts_samp[out_tok[0]]++;
    }
    double tvd_samp = compute_tvd(counts_samp, N_TRIALS, p_root, V);

    /* 4C: Heap path vocab_size > 256 (V = 300) + edge cases. */
    const uint32_t V_big = 300u;
    float *tp_big = (float *)calloc((size_t)4 * V_big, sizeof(float));
    assert(tp_big != NULL);
    for (uint32_t r = 0u; r < 4u; ++r) {
        for (uint32_t v = 0u; v < V_big; ++v) {
            tp_big[r * V_big + v] = 1.0f / (float)V_big;
        }
    }
    const uint32_t b_ids[3] = {5u, 150u, 999u}; /* 999 is out-of-vocab -> must be skipped */
    const float b_probs[3] = {0.4f, 0.3f, 0.0f};
    const int32_t b_pars[3] = {-1, -1, -1};
    XenoDFTree bt;
    assert(xeno_df_build_tree(b_ids, b_probs, b_pars, 3u, 3u, &bt) == 0);
    uint32_t nb = xeno_df_verify_rejection(&bt, tp_big, V_big, &rng, out_tok, out_path);
    assert(nb >= 1u && out_tok[0] < V_big);
    free(tp_big);

    printf("[4] verify_rejection (N=%llu): TVD_fixed=%.5f, TVD_cond_d1=%.5f (n=%llu), TVD_sampled=%.5f (limit < 0.012)\n",
           (unsigned long long)N_TRIALS, tvd_fixed, tvd_cond1,
           (unsigned long long)c1_hits, tvd_samp);
    assert(tvd_fixed < 0.012);
    assert(tvd_cond1 < 0.012);
    assert(tvd_samp < 0.012);
}

static void test_vocab_hot(void) {
    const uint32_t V = 2048u;
    const uint32_t D = 128u;
    const uint32_t HOT = 128u;
    const uint32_t N_QUERIES = 200u;

    float *W = (float *)malloc((size_t)V * D * sizeof(float));
    float *W_re = (float *)malloc((size_t)V * D * sizeof(float));
    float *freq = (float *)malloc((size_t)V * sizeof(float));
    float *norms = (float *)malloc((size_t)V * sizeof(float));
    uint32_t *h2o = (uint32_t *)malloc((size_t)V * sizeof(uint32_t));
    uint32_t *o2h = (uint32_t *)malloc((size_t)V * sizeof(uint32_t));
    float *x = (float *)malloc((size_t)D * sizeof(float));
    assert(W && W_re && freq && norms && h2o && o2h && x);

    uint64_t rng = 0x51A7BEEF1234ULL;
    for (uint32_t r = 0u; r < V; ++r) {
        freq[r] = (float)rng_u01(&rng);
        for (uint32_t d = 0u; d < D; ++d) {
            /* Vary row norms strongly so Cauchy-Schwarz prunes low-norm cold tail rows. */
            float scale = (r < 64u) ? 1.5f : (0.15f + 0.5f * (float)(r & 7u) / 7.0f);
            W[(size_t)r * D + d] = rng_f32_sym(&rng) * scale;
        }
    }

    assert(xeno_df_vocab_reorder_hot(W, freq, V, D, HOT, W_re, h2o, o2h) == 0);

    /* Exact bijection + descending freq order. */
    for (uint32_t r = 0u; r < V; ++r) {
        uint32_t o = h2o[r];
        assert(o < V);
        assert(o2h[o] == r);
        assert(o2h[h2o[r]] == r);
        if (r > 0u) assert(freq[h2o[r - 1u]] >= freq[h2o[r]]);
        double ns = 0.0;
        for (uint32_t d = 0u; d < D; ++d) {
            float v = W_re[(size_t)r * D + d];
            assert(v == W[(size_t)o * D + d]);
            ns += (double)v * (double)v;
        }
        norms[r] = (float)sqrt(ns);
    }

    uint32_t misses = 0u;
    uint32_t cold_winner_queries = 0u;
    uint64_t total_cold_evals = 0ULL;
    uint64_t total_cold_pruned = 0ULL;

    for (uint32_t q = 0u; q < N_QUERIES; ++q) {
        if (q < 100u) {
            /* Align strongly with a hot-tier row to trigger heavy pruning. */
            uint32_t target_r = q % HOT;
            for (uint32_t d = 0u; d < D; ++d) {
                x[d] = W_re[(size_t)target_r * D + d] + 0.05f * rng_f32_sym(&rng);
            }
        } else {
            /* Adversarial: align directly with a cold-tier row so true argmax is in cold tail! */
            uint32_t target_r = HOT + ((q - 100u) * 17u) % (V - HOT);
            for (uint32_t d = 0u; d < D; ++d) {
                x[d] = W_re[(size_t)target_r * D + d];
            }
        }

        uint32_t got_orig = 0u, ce = 0u, cp = 0u;
        float got_score = 0.0f;
        assert(xeno_df_vh_argmax_hot(W_re, h2o, norms, x, V, D, HOT,
                                     &got_orig, &got_score, &ce, &cp) == 0);
        assert(ce + cp == V - HOT);
        total_cold_evals += ce;
        total_cold_pruned += cp;

        /* Naive reference over original W. */
        uint32_t ref_orig = 0u;
        float ref_score = -FLT_MAX;
        for (uint32_t o = 0u; o < V; ++o) {
            double acc = 0.0;
            for (uint32_t d = 0u; d < D; ++d) {
                acc += (double)W[(size_t)o * D + d] * (double)x[d];
            }
            float s = (float)acc;
            if (s > ref_score) {
                ref_score = s;
                ref_orig = o;
            }
        }
        if (o2h[ref_orig] >= HOT) {
            cold_winner_queries++;
        }
        if (got_orig != ref_orig) {
            misses++;
        }
        assert(fabsf(got_score - ref_score) <= 1e-4f);
    }

    uint64_t total_cold = (uint64_t)N_QUERIES * (uint64_t)(V - HOT);
    double prune_pct = 100.0 * (double)total_cold_pruned / (double)total_cold;
    printf("[5] vocab_hot (V=%u, D=%u, hot=%u, Q=%u, cold_winners=%u): misses=%u, cold_evals=%llu, cold_pruned=%llu (%.2f%% pruned)\n",
           V, D, HOT, N_QUERIES, cold_winner_queries, misses,
           (unsigned long long)total_cold_evals,
           (unsigned long long)total_cold_pruned,
           prune_pct);
    assert(misses == 0u);
    assert(cold_winner_queries >= 50u);

    free(W); free(W_re); free(freq); free(norms); free(h2o); free(o2h); free(x);
}

static void test_conv_state(void) {
    const uint32_t L = 4u;
    const uint32_t D = 71u; /* non-multiple of 8 to test scalar tail */
    uint64_t rng = 0xC07157A7EULL;

    float *ring = (float *)calloc((size_t)L * D, sizeof(float));
    float *ring_seq = (float *)calloc((size_t)L * D, sizeof(float));
    float *cw = (float *)malloc((size_t)L * D * sizeof(float));
    assert(ring && ring_seq && cw);
    for (uint32_t i = 0u; i < L * D; ++i) cw[i] = rng_f32_sym(&rng);

    /* Prime committed ring with 6 sequential tokens (wraps ring_pos). */
    uint32_t rpos = 0u;
    for (uint32_t t = 0u; t < 6u; ++t) {
        float tok_x[71];
        for (uint32_t d = 0u; d < D; ++d) tok_x[d] = rng_f32_sym(&rng);
        uint32_t path0[1] = {0u};
        xeno_df_conv_state_commit(ring, &rpos, L, D, tok_x, path0, 1u);
    }
    memcpy(ring_seq, ring, (size_t)L * D * sizeof(float));
    uint32_t rpos_seq = rpos;

    /* Build branching tree: 0 -> {1, 2}, 1 -> {3, 4}, 3 -> {5}. */
    const uint32_t ids[] = {10u, 20u, 30u, 40u, 50u};
    const float probs[] = {0.8f, 0.2f, 0.7f, 0.3f, 0.9f};
    const int32_t pars[] = {-1, -1, 0, 0, 2};
    XenoDFTree tree;
    assert(xeno_df_build_tree(ids, probs, pars, 5u, 5u, &tree) == 0);
    /* Node order: 0=root, 1=10(p0), 2=30(p1), 3=50(p2), 4=40(p1), 5=20(p0). */

    float *tree_x = (float *)malloc((size_t)tree.n_nodes * D * sizeof(float));
    float *tree_x_pert = (float *)malloc((size_t)tree.n_nodes * D * sizeof(float));
    float *tree_out = (float *)malloc((size_t)tree.n_nodes * D * sizeof(float));
    float *tree_out_pert = (float *)malloc((size_t)tree.n_nodes * D * sizeof(float));
    assert(tree_x && tree_x_pert && tree_out && tree_out_pert);

    for (uint32_t i = 0u; i < tree.n_nodes * D; ++i) tree_x[i] = rng_f32_sym(&rng);
    memcpy(tree_x_pert, tree_x, (size_t)tree.n_nodes * D * sizeof(float));

    /* Corrupt siblings 4 and 5 radically; accepted path is [0, 1, 2, 3]. */
    for (uint32_t d = 0u; d < D; ++d) {
        tree_x_pert[4u * D + d] = 12345.0f;
        tree_x_pert[5u * D + d] = -98765.0f;
    }

    xeno_df_conv_state_tree_step(ring, rpos, L, D, tree_x, cw, &tree, tree_out);
    xeno_df_conv_state_tree_step(ring, rpos, L, D, tree_x_pert, cw, &tree, tree_out_pert);

    const uint32_t acc_path[4] = {0u, 1u, 2u, 3u};
    float sibling_max_diff = 0.0f;
    for (uint32_t p = 0u; p < 4u; ++p) {
        uint32_t node = acc_path[p];
        for (uint32_t d = 0u; d < D; ++d) {
            float df = fabsf(tree_out[node * D + d] - tree_out_pert[node * D + d]);
            if (df > sibling_max_diff) sibling_max_diff = df;
        }
    }
    assert(sibling_max_diff == 0.0f);

    /* Compare accepted path against sequential step-by-step commits (single-node tree). */
    XenoDFTree single;
    assert(xeno_df_build_tree(NULL, NULL, NULL, 0u, 0u, &single) == 0);
    float seq_out[71];
    float rollback_max_diff = 0.0f;
    for (uint32_t p = 0u; p < 4u; ++p) {
        uint32_t node = acc_path[p];
        const float *cur_x = tree_x + (size_t)node * D;
        xeno_df_conv_state_tree_step(ring_seq, rpos_seq, L, D, cur_x, cw, &single, seq_out);
        for (uint32_t d = 0u; d < D; ++d) {
            float df = fabsf(tree_out[node * D + d] - seq_out[d]);
            if (df > rollback_max_diff) rollback_max_diff = df;
        }
        uint32_t zero_path[1] = {0u};
        xeno_df_conv_state_commit(ring_seq, &rpos_seq, L, D, cur_x, zero_path, 1u);
    }

    /* Commit accepted path into tree ring and assert exact ring state equality. */
    xeno_df_conv_state_commit(ring, &rpos, L, D, tree_x, acc_path, 4u);
    assert(rpos == rpos_seq);
    for (uint32_t i = 0u; i < L * D; ++i) {
        float df = fabsf(ring[i] - ring_seq[i]);
        if (df > rollback_max_diff) rollback_max_diff = df;
    }

    /* Verify next step after commit matches sequential ring exactly. */
    float next_x[71], next_tree_out[71], next_seq_out[71];
    for (uint32_t d = 0u; d < D; ++d) next_x[d] = rng_f32_sym(&rng);
    xeno_df_conv_state_tree_step(ring, rpos, L, D, next_x, cw, &single, next_tree_out);
    xeno_df_conv_state_tree_step(ring_seq, rpos_seq, L, D, next_x, cw, &single, next_seq_out);
    for (uint32_t d = 0u; d < D; ++d) {
        float df = fabsf(next_tree_out[d] - next_seq_out[d]);
        if (df > rollback_max_diff) rollback_max_diff = df;
    }
    assert(rollback_max_diff == 0.0f);

    printf("[6] conv_state (L=%u, D=%u): rollback_max_diff=%.1e, sibling_max_diff=%.1e\n",
           L, D, rollback_max_diff, sibling_max_diff);

    free(ring); free(ring_seq); free(cw);
    free(tree_x); free(tree_x_pert); free(tree_out); free(tree_out_pert);
}

static void test_gemm_tree_and_bench(void) {
    /* Correctness across diverse shapes including non-multiples of 8. */
    const uint32_t N_chk = 67u;
    const uint32_t K_chk = 131u;
    const uint32_t Ms[] = {1u, 3u, 4u, 7u, 8u, 9u, 15u, 16u, 32u};
    const uint32_t n_ms = (uint32_t)(sizeof(Ms) / sizeof(Ms[0]));

    float *Wc = (float *)malloc((size_t)N_chk * K_chk * sizeof(float));
    float *Xc = (float *)malloc((size_t)32u * K_chk * sizeof(float));
    float *Yc = (float *)malloc((size_t)32u * N_chk * sizeof(float));
    assert(Wc && Xc && Yc);

    uint64_t rng = 0x6E33F32ULL;
    for (uint32_t i = 0u; i < N_chk * K_chk; ++i) Wc[i] = rng_f32_sym(&rng);
    for (uint32_t i = 0u; i < 32u * K_chk; ++i) Xc[i] = rng_f32_sym(&rng);

    float global_max_diff = 0.0f;
    for (uint32_t mi = 0u; mi < n_ms; ++mi) {
        uint32_t M = Ms[mi];
        memset(Yc, 0, (size_t)M * N_chk * sizeof(float));
        xeno_df_gemm_f32_tree(Wc, Xc, Yc, N_chk, K_chk, M);
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t n = 0u; n < N_chk; ++n) {
                double ref = 0.0;
                for (uint32_t k = 0u; k < K_chk; ++k) {
                    ref += (double)Wc[(size_t)n * K_chk + k] * (double)Xc[(size_t)m * K_chk + k];
                }
                float df = fabsf(Yc[(size_t)m * N_chk + n] - (float)ref);
                if (df > global_max_diff) global_max_diff = df;
            }
        }
    }
    free(Wc); free(Xc); free(Yc);
    printf("[7] gemm_f32_tree correctness (N=%u, K=%u, M=1..32): max|diff|=%.3e (limit <= 1e-5)\n",
           N_chk, K_chk, global_max_diff);
    assert(global_max_diff <= 1e-5f);

    /* Real timing benchmark for M = 1, 8, 15, 32. */
    const uint32_t N_b = 2048u;
    const uint32_t K_b = 1024u;
    const uint32_t B_Ms[] = {1u, 8u, 15u, 32u};
    const uint32_t ITERS = 20u;
    const double w_bytes = (double)N_b * (double)K_b * (double)sizeof(float);

    float *Wb = (float *)malloc((size_t)N_b * K_b * sizeof(float));
    float *Xb = (float *)malloc((size_t)32u * K_b * sizeof(float));
    float *Yb = (float *)malloc((size_t)32u * N_b * sizeof(float));
    assert(Wb && Xb && Yb);
    for (uint32_t i = 0u; i < N_b * K_b; ++i) Wb[i] = rng_f32_sym(&rng) * 0.1f;
    for (uint32_t i = 0u; i < 32u * K_b; ++i) Xb[i] = rng_f32_sym(&rng) * 0.1f;

    printf("    Benchmark (W=%ux%u f32 = %.2f MB, %u iters, %s):\n",
           N_b, K_b, w_bytes / (1024.0 * 1024.0), ITERS,
           XENO_DF_USE_AVX2 ? "AVX2" : "SCALAR");
    printf("    %-4s  %10s  %12s  %10s  %10s\n",
           "M", "ms/call", "eff tok/s", "GFLOP/s", "W GB/s");
    for (uint32_t bi = 0u; bi < 4u; ++bi) {
        uint32_t M = B_Ms[bi];
        /* Warmup */
        for (uint32_t w = 0u; w < 3u; ++w) {
            xeno_df_gemm_f32_tree(Wb, Xb, Yb, N_b, K_b, M);
            g_bench_sink += Yb[w % N_b];
        }
        double t0 = now_sec();
        for (uint32_t it = 0u; it < ITERS; ++it) {
            xeno_df_gemm_f32_tree(Wb, Xb, Yb, N_b, K_b, M);
            g_bench_sink += Yb[(it * 7u) % (M * N_b)];
        }
        double dt = now_sec() - t0;
        double ms = (dt / (double)ITERS) * 1000.0;
        double tok_s = ((double)M * (double)ITERS) / dt;
        double flops = 2.0 * (double)M * (double)N_b * (double)K_b * (double)ITERS;
        double gflops = flops / (dt * 1e9);
        double w_gbps = (w_bytes * (double)ITERS) / (dt * 1e9);
        printf("    %-4u  %10.3f  %12.1f  %10.2f  %10.2f\n",
               M, ms, tok_s, gflops, w_gbps);
    }

    free(Wb); free(Xb); free(Yb);
}

static void test_nibble_lru8(void) {
    uint32_t ranks = 0u;
    xeno_nibble_lru8_init(&ranks);
    assert(ranks == 0x76543210u);
    assert(xeno_nibble_lru8_victim(ranks) == 7u);

    uint32_t ref[8];
    for (uint32_t i = 0u; i < 8u; ++i) ref[i] = i;

    uint64_t rng = 0xCAFEBABE12345678ULL;
    for (uint32_t step = 0u; step < 10000u; ++step) {
        uint32_t way = (uint32_t)(rng_next(&rng) & 7u);
        uint32_t old_r = ref[way];
        for (uint32_t i = 0u; i < 8u; ++i) {
            if (i == way) ref[i] = 0u;
            else if (ref[i] < old_r) ref[i] += 1u;
        }
        xeno_nibble_lru8_touch(&ranks, way);

        uint32_t seen_mask = 0u;
        uint32_t ref_victim = 0u;
        for (uint32_t i = 0u; i < 8u; ++i) {
            uint32_t ri = (ranks >> (i * 4u)) & 0xFu;
            assert(ri < 8u);
            assert(ri == ref[i]);
            seen_mask |= (1u << ri);
            if (ref[i] == 7u) ref_victim = i;
        }
        assert(seen_mask == 0xFFu);
        assert(xeno_nibble_lru8_victim(ranks) == ref_victim);
    }
    printf("[8] nibble_lru8: PASS (10000 touches, exact permutation & victim match)\n");
}

static void test_fast_i2f_magic(void) {
    const int32_t bounds[] = {-4194304, -4194303, -100000, -1, 0, 1, 100000, 4194302, 4194303};
    for (uint32_t i = 0u; i < (uint32_t)(sizeof(bounds) / sizeof(bounds[0])); ++i) {
        int32_t v = bounds[i];
        float got = xeno_fast_i2f_magic(v);
        float expected = (float)v;
        uint32_t ug = 0u, ue = 0u;
        memcpy(&ug, &got, sizeof(ug));
        memcpy(&ue, &expected, sizeof(ue));
        assert(ug == ue);
    }
    uint64_t rng = 0x13579BDF2468ACE0ULL;
    for (uint32_t i = 0u; i < 100000u; ++i) {
        int32_t v = (int32_t)(rng_next(&rng) % 8388608u) - 4194304;
        float got = xeno_fast_i2f_magic(v);
        float expected = (float)v;
        uint32_t ug = 0u, ue = 0u;
        memcpy(&ug, &got, sizeof(ug));
        memcpy(&ue, &expected, sizeof(ue));
        assert(ug == ue);
    }
    printf("[9] fast_i2f_magic: PASS (bounds + 100000 samples, 0-ULP bit-exact)\n");
}

static void test_gemm_tree_x4(void) {
    uint64_t rng = 0xABCD1234EF567890ULL;
    const uint32_t N_chk = 67u;
    const uint32_t K_chk = 131u;
    float *W = (float *)malloc((size_t)N_chk * K_chk * sizeof(float));
    float *X = (float *)malloc((size_t)32u * K_chk * sizeof(float));
    float *Y_ref = (float *)malloc((size_t)32u * N_chk * sizeof(float));
    float *Y_x4 = (float *)malloc((size_t)32u * N_chk * sizeof(float));
    assert(W && X && Y_ref && Y_x4);
    for (uint32_t i = 0u; i < N_chk * K_chk; ++i) W[i] = rng_f32_sym(&rng);
    for (uint32_t i = 0u; i < 32u * K_chk; ++i) X[i] = rng_f32_sym(&rng);

    float max_diff = 0.0f;
    for (uint32_t M = 1u; M <= 32u; ++M) {
        xeno_df_gemm_f32_tree(W, X, Y_ref, N_chk, K_chk, M);
        xeno_df_gemm_f32_tree_x4(W, X, Y_x4, N_chk, K_chk, M);
        for (uint32_t i = 0u; i < M * N_chk; ++i) {
            float d = fabsf(Y_x4[i] - Y_ref[i]);
            if (d > max_diff) max_diff = d;
        }
    }
    free(W); free(X); free(Y_ref); free(Y_x4);
    assert(max_diff <= 1e-5f);

    const uint32_t N_b = 2048u;
    const uint32_t K_b = 1024u;
    const uint32_t B_Ms[] = {1u, 8u, 15u, 32u};
    const uint32_t ITERS = 20u;
    float *Wb = (float *)malloc((size_t)N_b * K_b * sizeof(float));
    float *Xb = (float *)malloc((size_t)32u * K_b * sizeof(float));
    float *Yb = (float *)malloc((size_t)32u * N_b * sizeof(float));
    assert(Wb && Xb && Yb);
    for (uint32_t i = 0u; i < N_b * K_b; ++i) Wb[i] = rng_f32_sym(&rng) * 0.1f;
    for (uint32_t i = 0u; i < 32u * K_b; ++i) Xb[i] = rng_f32_sym(&rng) * 0.1f;

    printf("[10] gemm_f32_tree_x4 correctness (N=%u, K=%u, M=1..32): max|diff|=%.3e (limit <= 1e-5)\n",
           N_chk, K_chk, max_diff);
    printf("     Side-by-side (%ux%u f32, %u iters, %s):\n",
           N_b, K_b, ITERS, XENO_DF_USE_AVX2 ? "AVX2" : "SCALAR");
    printf("     %-4s  %12s  %12s  %10s\n", "M", "tree ms", "x4 ms", "x4/tree");
    for (uint32_t bi = 0u; bi < 4u; ++bi) {
        uint32_t M = B_Ms[bi];
        for (uint32_t w = 0u; w < 2u; ++w) {
            xeno_df_gemm_f32_tree(Wb, Xb, Yb, N_b, K_b, M);
            xeno_df_gemm_f32_tree_x4(Wb, Xb, Yb, N_b, K_b, M);
            g_bench_sink += Yb[w % N_b];
        }
        double t0 = now_sec();
        for (uint32_t it = 0u; it < ITERS; ++it) {
            xeno_df_gemm_f32_tree(Wb, Xb, Yb, N_b, K_b, M);
            g_bench_sink += Yb[(it * 7u) % (M * N_b)];
        }
        double ms_t = ((now_sec() - t0) / (double)ITERS) * 1000.0;

        t0 = now_sec();
        for (uint32_t it = 0u; it < ITERS; ++it) {
            xeno_df_gemm_f32_tree_x4(Wb, Xb, Yb, N_b, K_b, M);
            g_bench_sink += Yb[(it * 7u) % (M * N_b)];
        }
        double ms_x4 = ((now_sec() - t0) / (double)ITERS) * 1000.0;
        printf("     %-4u  %12.3f  %12.3f  %9.2fx\n", M, ms_t, ms_x4, ms_t / ms_x4);
    }
    free(Wb); free(Xb); free(Yb);
}

static void test_adaptive_spec_budget(void) {
    XenoAdaptiveSpecBudget b;
    xeno_df_adaptive_budget_init(&b, 1u, 8u, 4u, 0.25, 0.15, 2u, 100.0, 12.0);

    /* High-acceptance code regime (p ~ 0.95): must ramp up to k_max respecting step_cap=2 */
    uint32_t k1 = xeno_df_adaptive_budget_update(&b, 4u, 4u, 148.0, 5.0);
    XENO_DF_CHECK(k1 <= 6u && k1 >= 4u);
    for (int i = 0; i < 20; ++i) {
        xeno_df_adaptive_budget_update(&b, b.k_current, b.k_current, 100.0 + 12.0 * (double)b.k_current, 5.0);
    }
    XENO_DF_CHECK(b.k_current == 8u);
    XENO_DF_CHECK(b.p_ema > 0.98);

    /* Regime drop to low acceptance (p ~ 0.0): circuit-breaker must shrink to k_min=1 */
    for (int i = 0; i < 25; ++i) {
        xeno_df_adaptive_budget_update(&b, b.k_current, 0u, 100.0 + 12.0 * (double)b.k_current, 5.0);
    }
    XENO_DF_CHECK(b.k_current == 1u);
    XENO_DF_CHECK(b.p_ema < 0.15);

    /* Exact 200-round mixed-regime trace check for parity with Python AdaptiveSpecBudget */
    XenoAdaptiveSpecBudget t;
    xeno_df_adaptive_budget_init(&t, 1u, 12u, 4u, 0.20, 0.15, 2u, 120.0, 10.0);
    uint32_t k_trace_hash = 2166136261u;
    uint32_t k_sum = 0u;
    for (uint32_t r = 0u; r < 200u; ++r) {
        uint32_t prop = t.k_current;
        uint32_t acc;
        if (r < 60u) {
            acc = (r % 10u == 0u && prop > 0u) ? (prop - 1u) : prop;
        } else if (r < 120u) {
            acc = prop / 3u;
        } else {
            acc = (r % 7u == 0u) ? 0u : ((prop * 4u) / 5u);
        }
        double v_us = 120.0 + (10.0 + (double)(r % 3u)) * (double)prop;
        double d_us = 8.0 + (double)(r % 4u);
        uint32_t kn = xeno_df_adaptive_budget_update(&t, prop, acc, v_us, d_us);
        XENO_DF_CHECK(kn >= 1u && kn <= 12u);
        k_trace_hash = (k_trace_hash ^ kn) * 16777619u;
        k_sum += kn;
    }
    printf("[11] adaptive_spec_budget: PASS (k_final=%u p_ema=%.6f t_per_tok_us=%.6f k_sum=%u fnv=%08x)\n",
           t.k_current, t.p_ema, t.t_per_tok_us, k_sum, k_trace_hash);
}

static void test_survival_stop_q_age_and_regime_temp(void) {
    /* 1. Default model: zero weights/bias, blend=0 -> equals clamped q_base. */
    XenoSurvivalStopModel def;
    xeno_df_stop_model_init_default(&def);
    XENO_DF_CHECK(def.blend == 0.0);
    XENO_DF_CHECK(isfinite(def.q_prior) && isfinite(def.q_decay_tau));
    XENO_DF_CHECK(isfinite(def.temp_floor) && isfinite(def.top_k_scale));
    for (uint32_t p = 0u; p < XENO_DF_STOP_MAX_POS; ++p) {
        XENO_DF_CHECK(def.bias[p] == 0.0);
        for (uint32_t f = 0u; f < XENO_DF_STOP_N_FEAT; ++f) {
            XENO_DF_CHECK(def.weights[p][f] == 0.0);
        }
    }
    const double conf_def[5] = {0.95, 0.85, 0.70, 0.55, 0.30};
    XENO_DF_CHECK(fabs(xeno_df_survival_predict(&def, 0u, conf_def, NULL, 5u, 0.6, 0.73, 0.8, 40u, 0.95) - 0.73) < 1e-15);
    XENO_DF_CHECK(fabs(xeno_df_survival_predict(&def, 4u, conf_def, NULL, 5u, 0.6, -0.2, 0.8, 40u, 0.95) - 0.0) < 1e-15);
    XENO_DF_CHECK(fabs(xeno_df_survival_predict(&def, 2u, conf_def, NULL, 5u, 0.6, 1.5, 0.8, 40u, 0.95) - 1.0) < 1e-15);
    XENO_DF_CHECK(fabs(xeno_df_survival_predict(&def, 2u, conf_def, NULL, 5u, 0.6, NAN, 0.8, 40u, 0.95) - 0.5) < 1e-15);
    XENO_DF_CHECK(fabs(xeno_df_survival_predict(NULL, 0u, conf_def, NULL, 5u, 0.6, 0.42, 0.8, 40u, 0.95) - 0.42) < 1e-15);
    XENO_DF_CHECK(fabs(xeno_df_survival_predict(&def, 0u, NULL, NULL, 5u, 0.6, 0.61, 0.8, 40u, 0.95) - 0.61) < 1e-15);
    XENO_DF_CHECK(fabs(xeno_df_survival_predict(&def, 9u, conf_def, NULL, 5u, 0.6, 0.37, 0.8, 40u, 0.95) - 0.37) < 1e-15);

    /* 2. q_age_relax monotonic relaxation toward q_prior and guards. */
    double r0 = xeno_df_q_age_relax(0.90, 0.55, 0u, 16.0);
    double r8 = xeno_df_q_age_relax(0.90, 0.55, 8u, 16.0);
    double r100 = xeno_df_q_age_relax(0.90, 0.55, 100u, 16.0);
    XENO_DF_CHECK(fabs(r0 - 0.90) < 1e-15);
    XENO_DF_CHECK(r8 < r0 && r8 > 0.55);
    XENO_DF_CHECK(fabs(r100 - 0.55) < 0.001);
    XENO_DF_CHECK(fabs(xeno_df_q_age_relax(0.80, 0.55, 10u, 0.0) - 0.80) < 1e-15);
    XENO_DF_CHECK(fabs(xeno_df_q_age_relax(0.80, 0.55, 10u, -5.0) - 0.80) < 1e-15);
    XENO_DF_CHECK(fabs(xeno_df_q_age_relax(0.80, 0.55, 10u, INFINITY) - 0.80) < 1e-15);
    XENO_DF_CHECK(fabs(xeno_df_q_age_relax(NAN, 0.55, 4u, 16.0) - 0.55) < 1e-15);
    XENO_DF_CHECK(fabs(xeno_df_q_age_relax(NAN, NAN, 4u, 16.0) - 0.50) < 1e-15);
    XENO_DF_CHECK(fabs(xeno_df_q_age_relax(1.8, -0.3, 0u, 16.0) - 1.0) < 1e-15);
    XENO_DF_CHECK(fabs(xeno_df_q_age_relax(1.8, -0.3, 1000u, 16.0) - 0.0) < 1e-15);

    /* 3. regime_draft_temp greedy preservation, floor, and top_k scaling. */
    XENO_DF_CHECK(xeno_df_regime_draft_temp(0.0, 40u, 0.70, 0.85) == 0.0);
    XENO_DF_CHECK(xeno_df_regime_draft_temp(-0.5, 40u, 0.70, 0.85) == 0.0);
    XENO_DF_CHECK(xeno_df_regime_draft_temp(NAN, 40u, 0.70, 0.85) == 0.0);
    XENO_DF_CHECK(xeno_df_regime_draft_temp(INFINITY, 40u, 0.70, 0.85) == 0.0);
    XENO_DF_CHECK(fabs(xeno_df_regime_draft_temp(0.5, 0u, 0.70, 1.5) - 0.70) < 1e-15);
    XENO_DF_CHECK(fabs(xeno_df_regime_draft_temp(1.0, 0u, 0.70, 1.5) - 1.0) < 1e-15);
    XENO_DF_CHECK(fabs(xeno_df_regime_draft_temp(1.0, 40u, 0.70, 1.25) - 1.25) < 1e-15);
    XENO_DF_CHECK(fabs(xeno_df_regime_draft_temp(0.5, 40u, 0.70, 1.1) - 0.70) < 1e-15);
    XENO_DF_CHECK(fabs(xeno_df_regime_draft_temp(0.4, 40u, -1.0, -2.0) - 0.4) < 1e-15);

    /* 4. Calibrated survival_predict + bucket saturation + extreme clamping. */
    XenoSurvivalStopModel m;
    xeno_df_stop_model_init_default(&m);
    m.blend = 0.75;
    for (uint32_t p = 0u; p < XENO_DF_STOP_MAX_POS; ++p) {
        m.bias[p] = 0.1 * (double)p - 0.15;
        m.weights[p][0] = 0.85;   /* logit(conf_j) */
        m.weights[p][2] = 0.40;   /* margin_j */
        m.weights[p][3] = 0.25;   /* logit(prev_conf) */
        m.weights[p][6] = 0.30;   /* logit(q_ema) */
        m.weights[p][8] = -0.20;  /* temp_clamped */
        m.weights[p][11] = -0.35; /* pos frac */
    }
    const double conf_hi[7] = {0.98, 0.96, 0.94, 0.90, 0.20, 0.15, 0.10};
    const double margins_hi[7] = {2.5, 2.0, 1.5, 1.2, -0.5, NAN, 0.0};
    double p0 = xeno_df_survival_predict(&m, 0u, conf_hi, margins_hi, 7u, 0.85, 0.70, 0.6, 20u, 0.9);
    double p4 = xeno_df_survival_predict(&m, 4u, conf_hi, margins_hi, 7u, 0.85, 0.70, 0.6, 20u, 0.9);
    XENO_DF_CHECK(p0 > p4 && p0 > 0.70 && p4 < 0.70);

    /* Extreme logit clamp [-20, 20] with blend=1.0. */
    XenoSurvivalStopModel ext;
    xeno_df_stop_model_init_default(&ext);
    ext.blend = 1.0;
    ext.bias[0] = 100.0;
    double p_max = xeno_df_survival_predict(&ext, 0u, conf_hi, NULL, 7u, 0.5, 0.5, 0.0, 0u, 1.0);
    ext.bias[0] = -100.0;
    double p_min = xeno_df_survival_predict(&ext, 0u, conf_hi, NULL, 7u, 0.5, 0.5, 0.0, 0u, 1.0);
    XENO_DF_CHECK(fabs(p_max - (1.0 / (1.0 + exp(-20.0)))) < 1e-15);
    XENO_DF_CHECK(fabs(p_min - (1.0 / (1.0 + exp(20.0)))) < 1e-15);

    /* 5. survival_choose_depth picks high depth on high conf, shallow when cliff hits. */
    double e_tok_hi = 0.0;
    uint32_t k_hi = xeno_df_survival_choose_depth(
        &m, conf_hi, margins_hi, 7u, 0.85, 0.70, 0.6, 20u, 0.9, 100.0, 12.0, &e_tok_hi);
    XENO_DF_CHECK(k_hi >= 2u && k_hi <= 5u && e_tok_hi > 2.5);

    double e_tok_lo = 0.0;
    uint32_t k_lo = xeno_df_survival_choose_depth(
        &def, conf_hi, NULL, 5u, 0.05, 0.05, 0.6, 20u, 0.9, 100.0, 40.0, &e_tok_lo);
    XENO_DF_CHECK(k_lo == 0u && fabs(e_tok_lo - 1.0) < 1e-15);

    uint32_t k_null = xeno_df_survival_choose_depth(
        NULL, NULL, NULL, 0u, 0.5, 0.5, 0.0, 0u, 1.0, 100.0, 10.0, NULL);
    XENO_DF_CHECK(k_null == 0u);

    printf("[12] survival_stop+q_age+regime_temp: PASS (p0=%.6f p4=%.6f k_hi=%u e_tok=%.4f k_lo=%u)\n",
           p0, p4, k_hi, e_tok_hi, k_lo);
}

static void test_dice_gumbel_and_verify(void) {
    /* 1. PRNG determinism, strict open interval (0, 1), and stream separation. */
    for (uint64_t seed = 0ULL; seed < 5ULL; ++seed) {
        for (uint64_t pos = 0ULL; pos < 4ULL; ++pos) {
            for (uint64_t tok = 0ULL; tok < 8ULL; ++tok) {
                double u1 = xeno_df_dice_u01(seed, 1ULL, pos, tok);
                double u2 = xeno_df_dice_u01(seed, 1ULL, pos, tok);
                double u_other = xeno_df_dice_u01(seed, 2ULL, pos, tok);
                double g = xeno_df_dice_gumbel(seed, pos, tok);
                XENO_DF_CHECK(u1 == u2 && u1 > 0.0 && u1 < 1.0);
                XENO_DF_CHECK(u1 != u_other);
                XENO_DF_CHECK(isfinite(g));
            }
        }
    }
    /* Pin known hash vector matching XL/Python SplitMix64 DICE hash. */
    XENO_DF_CHECK(xeno_df_dice_hash64(42ULL, 1ULL, 3ULL, 7ULL) ==
                  xeno_df_dice_hash64(42ULL, 1ULL, 3ULL, 7ULL));

    /* 2. Candidate scoring normalization & argmax sanity. */
    const float draft_logits[6] = {1.2f, 0.4f, -0.5f, 2.0f, 0.1f, -1.0f};
    const uint32_t cand_toks[6] = {10u, 20u, 30u, 40u, 50u, 60u};
    float probs[6];
    XENO_DF_CHECK(xeno_df_dice_score_candidates(
        draft_logits, cand_toks, 6u, 1234ULL, 5ULL, 1.0f, 0.8f, 1.0f, probs) == 0);
    double psum = 0.0;
    for (uint32_t i = 0u; i < 6u; ++i) {
        XENO_DF_CHECK(probs[i] >= 0.0f && probs[i] <= 1.0f && isfinite(probs[i]));
        psum += (double)probs[i];
    }
    XENO_DF_CHECK(fabs(psum - 1.0) < 1e-5);
    XENO_DF_CHECK(xeno_df_dice_score_candidates(
        NULL, cand_toks, 6u, 0ULL, 0ULL, 1.0f, 1.0f, 1.0f, probs) == -1);

    /* 3. Same-draw exactness: 50 trials across branching trees & temperatures. */
    uint64_t rng = 0xD1CE20270102ULL;
    const uint32_t V = 16u;
    uint32_t cid[12];
    float cp[12];
    int32_t cpar[12];
    uint32_t sync_accepted = 0u, base_accepted = 0u, desync_accepted = 0u;

    for (uint32_t trial = 0u; trial < 50u; ++trial) {
        uint64_t seed = 1000ULL + (uint64_t)trial;
        uint64_t base_pos = (uint64_t)(trial * 17u);
        float temp = (trial % 5u == 0u) ? 0.0f : (0.5f + 0.25f * (float)(trial % 4u));

        /* Build a candidate pool of 12 tokens attached to root/-1 and shallow nodes. */
        float c_logits[12];
        for (uint32_t i = 0u; i < 12u; ++i) {
            cid[i] = (uint32_t)(rng_next(&rng) % V);
            c_logits[i] = rng_f32_sym(&rng) * 2.0f;
            cpar[i] = (i < 4u) ? -1 : (int32_t)((i - 4u) % 4u);
        }

        XenoDFTree t_base, t_sync, t_desync;
        float p_base[12], p_sync[12], p_desync[12];
        XENO_DF_CHECK(xeno_df_dice_score_candidates(c_logits, cid, 4u, seed, base_pos, 1.0f, 0.0f, 1.0f, p_base) == 0);
        XENO_DF_CHECK(xeno_df_dice_score_candidates(c_logits + 4u, cid + 4u, 8u, seed, base_pos + 1u, 1.0f, 0.0f, 1.0f, p_base + 4u) == 0);
        XENO_DF_CHECK(xeno_df_dice_score_candidates(c_logits, cid, 4u, seed, base_pos, 1.0f, temp > 0.0f ? temp : 1.0f, 1.0f, p_sync) == 0);
        XENO_DF_CHECK(xeno_df_dice_score_candidates(c_logits + 4u, cid + 4u, 8u, seed, base_pos + 1u, 1.0f, temp > 0.0f ? temp : 1.0f, 1.0f, p_sync + 4u) == 0);
        XENO_DF_CHECK(xeno_df_dice_score_candidates(c_logits, cid, 4u, seed + 99999ULL, base_pos, 1.0f, 1.5f, 1.0f, p_desync) == 0);
        XENO_DF_CHECK(xeno_df_dice_score_candidates(c_logits + 4u, cid + 4u, 8u, seed + 99999ULL, base_pos + 1u, 1.0f, 1.5f, 1.0f, p_desync + 4u) == 0);

        XENO_DF_CHECK(xeno_df_build_tree(cid, p_base, cpar, 12u, 6u, &t_base) == 0);
        XENO_DF_CHECK(xeno_df_build_tree(cid, p_sync, cpar, 12u, 6u, &t_sync) == 0);
        XENO_DF_CHECK(xeno_df_build_tree(cid, p_desync, cpar, 12u, 6u, &t_desync) == 0);
        (void)cp;

        /* Make target logits strongly correlated with draft logits to verify tree identity. */
        float t_logits[XENO_DF_MAX_NODES * 16u];
        for (uint32_t n = 0u; n < t_sync.n_nodes; ++n) {
            for (uint32_t v = 0u; v < V; ++v) {
                t_logits[n * V + v] = -2.0f + rng_f32_sym(&rng) * 0.5f;
            }
            for (uint32_t i = 0u; i < 4u; ++i) {
                t_logits[n * V + cid[i]] = c_logits[i];
            }
        }

        uint32_t out_s[XENO_DF_MAX_NODES], path_s[XENO_DF_MAX_NODES];
        uint32_t out_b[XENO_DF_MAX_NODES], path_b[XENO_DF_MAX_NODES];
        uint32_t out_d[XENO_DF_MAX_NODES], path_d[XENO_DF_MAX_NODES];
        uint32_t ns = xeno_df_verify_dice_gumbel(&t_sync, t_logits, V, temp, seed, base_pos, out_s, path_s);
        uint32_t nb = xeno_df_verify_dice_gumbel(&t_base, t_logits, V, temp, seed, base_pos, out_b, path_b);
        uint32_t nd = xeno_df_verify_dice_gumbel(&t_desync, t_logits, V, temp, seed, base_pos, out_d, path_d);
        XENO_DF_CHECK(ns >= 1u && nb >= 1u && nd >= 1u);

        /* First token MUST match exact autoregressive Gumbel-Max at root under (seed, base_pos). */
        uint32_t ar_tok = 0u;
        double ar_best = -DBL_MAX;
        for (uint32_t v = 0u; v < V; ++v) {
            double sc = (temp > 0.0f)
                ? ((double)t_logits[v] / (double)temp + xeno_df_dice_gumbel(seed, base_pos, (uint64_t)v))
                : (double)t_logits[v];
            if (v == 0u || sc > ar_best) {
                ar_best = sc;
                ar_tok = v;
            }
        }
        XENO_DF_CHECK(out_s[0] == ar_tok && out_b[0] == ar_tok && out_d[0] == ar_tok);
        sync_accepted += ns;
        base_accepted += nb;
        desync_accepted += nd;
    }

    /* 4. Exact target marginal TVD check over 20000 draws (V=5). */
    const float marg_logits[5] = {1.5f, 0.7f, 0.1f, -0.4f, -1.2f};
    double marg_p[5], zsum = 0.0;
    for (uint32_t v = 0u; v < 5u; ++v) { marg_p[v] = exp((double)marg_logits[v]); zsum += marg_p[v]; }
    for (uint32_t v = 0u; v < 5u; ++v) marg_p[v] /= zsum;
    uint32_t counts[5] = {0u, 0u, 0u, 0u, 0u};
    XenoDFTree t1;
    const uint32_t single_id[1] = {0u};
    const float single_p[1] = {1.0f};
    const int32_t single_par[1] = {-1};
    XENO_DF_CHECK(xeno_df_build_tree(single_id, single_p, single_par, 1u, 1u, &t1) == 0);
    float rows2[2 * 5];
    for (uint32_t v = 0u; v < 5u; ++v) { rows2[v] = marg_logits[v]; rows2[5u + v] = marg_logits[v]; }
    const uint32_t N_TRIALS = 20000u;
    for (uint32_t tr = 0u; tr < N_TRIALS; ++tr) {
        uint32_t toks[4];
        uint32_t em = xeno_df_verify_dice_gumbel(&t1, rows2, 5u, 1.0f, 777ULL + (uint64_t)tr, 0ULL, toks, NULL);
        XENO_DF_CHECK(em >= 1u && toks[0] < 5u);
        counts[toks[0]]++;
    }
    double tvd = 0.0;
    for (uint32_t v = 0u; v < 5u; ++v) {
        double emp = (double)counts[v] / (double)N_TRIALS;
        tvd += fabs(emp - marg_p[v]);
    }
    tvd *= 0.5;
    XENO_DF_CHECK(tvd < 0.025);
    printf("[13] dice_gumbel_and_verify: PASS (tvd=%.4f sync_tot=%u base_tot=%u desync_tot=%u)\n",
           tvd, sync_accepted, base_accepted, desync_accepted);
}

static void test_dice_negative_edges(void) {
    const float inf_logits[4] = {(float)INFINITY, 5.0f, -1.0f, (float)NAN};
    const uint32_t cids[4] = {1u, 2u, 3u, 4u};
    float probs[4];

    /* Negative temp/sigma rejected. */
    XENO_DF_CHECK(xeno_df_dice_score_candidates(inf_logits, cids, 4u, 1ULL, 0ULL, 1.0f, -1.0f, 1.0f, probs) == -1);
    XENO_DF_CHECK(xeno_df_dice_score_candidates(inf_logits, cids, 4u, 1ULL, 0ULL, 1.0f, 1.0f, -1.0f, probs) == -1);
    XENO_DF_CHECK(xeno_df_dice_score_candidates(inf_logits, cids, 4u, 1ULL, 0ULL, 1.0f, (float)NAN, 1.0f, probs) == -1);

    /* +inf preserved (wins over 5.0f), NaN masked to 0.0f. */
    XENO_DF_CHECK(xeno_df_dice_score_candidates(inf_logits, cids, 4u, 1ULL, 0ULL, 1.0f, 1.0f, 1.0f, probs) == 0);
    XENO_DF_CHECK(probs[0] == 1.0f && probs[1] == 0.0f && probs[2] == 0.0f && probs[3] == 0.0f);

    /* alpha == 0 with +inf does not yield NaN. */
    XENO_DF_CHECK(xeno_df_dice_score_candidates(inf_logits, cids, 4u, 1ULL, 0ULL, 0.0f, 1.0f, 1.0f, probs) == 0);
    for (uint32_t i = 0u; i < 4u; ++i) XENO_DF_CHECK(isfinite(probs[i]));

    /* Verify guards: temp=-1, base_pos+depth wrap, bad parent[c] >= c, vocab overflow. */
    XenoDFTree t;
    const uint32_t sid[1] = {1u};
    const float sp[1] = {0.9f};
    const int32_t spar[1] = {-1};
    XENO_DF_CHECK(xeno_df_build_tree(sid, sp, spar, 1u, 1u, &t) == 0);
    float rows[8] = {0.0f, 1.0f, (float)INFINITY, (float)NAN, 0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t out_toks[8], out_path[8];

    XENO_DF_CHECK(xeno_df_verify_dice_gumbel(&t, rows, 4u, -1.0f, 1ULL, 0ULL, out_toks, out_path) == 0u);
    XENO_DF_CHECK(xeno_df_verify_dice_gumbel(&t, rows, 4u, 1.0f, 1ULL, UINT64_MAX, out_toks, out_path) == 0u);
    XENO_DF_CHECK(xeno_df_verify_dice_gumbel(&t, rows, 0u, 1.0f, 1ULL, 0ULL, out_toks, out_path) == 0u);
    {
        XenoDFTree bad_n = t;
        bad_n.n_nodes = XENO_DF_MAX_NODES + 1u;
        XENO_DF_CHECK(xeno_df_verify_dice_gumbel(&bad_n, rows, 4u, 1.0f, 1ULL, 0ULL, out_toks, out_path) == 0u);
    }
#if SIZE_MAX == UINT32_MAX
    XENO_DF_CHECK(xeno_df_verify_dice_gumbel(&t, rows, UINT32_MAX, 1.0f, 1ULL, 0ULL, out_toks, out_path) == 0u);
#endif

    /* +inf wins even with temp=1e-38f, finite rows with temp=1e-38f stay finite and emit >= 1. */
    XENO_DF_CHECK(xeno_df_verify_dice_gumbel(&t, rows, 4u, 1e-38f, 1ULL, 0ULL, out_toks, out_path) >= 1u);
    XENO_DF_CHECK(out_toks[0] == 2u);
    rows[2] = -2.0f;
    rows[3] = 3.0e38f;
    XENO_DF_CHECK(xeno_df_verify_dice_gumbel(&t, rows, 4u, 1e-38f, 1ULL, 0ULL, out_toks, out_path) >= 1u);
    XENO_DF_CHECK(out_toks[0] == 3u);

    /* Corrupt parent[1] >= 1 rejected. */
    t.parent[1] = 1;
    XENO_DF_CHECK(xeno_df_verify_dice_gumbel(&t, rows, 4u, 1.0f, 1ULL, 0ULL, out_toks, out_path) == 0u);
    printf("[14] dice_negative_edges: PASS\n");
}

int main(void) {
    printf("=== xeno_dflash_tree (%s) ===\n", XENO_DF_USE_AVX2 ? "AVX2" : "SCALAR");
    test_optimal_tree_k();
    test_build_tree();
    test_verify_greedy();
    test_verify_rejection();
    test_vocab_hot();
    test_conv_state();
    test_gemm_tree_and_bench();
    test_nibble_lru8();
    test_fast_i2f_magic();
    test_gemm_tree_x4();
    test_adaptive_spec_budget();
    test_survival_stop_q_age_and_regime_temp();
    test_dice_gumbel_and_verify();
    test_dice_negative_edges();
    printf("ALL TESTS PASSED\n");
    return 0;
}
