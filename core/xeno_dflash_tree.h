/*
 * core/xeno_dflash_tree.h — DFlash2 Roofline-Calibrated Speculative Tree Engine
 *
 * Self-contained, header-only, zero-dependency C99 engine with portable AVX2
 * acceleration and full scalar fallback. No AVX-512 intrinsics.
 *
 * Compile with:
 *   Native: gcc -O3 -march=native -ffp-contract=off -Wall -Wextra -Werror -std=c99 -Icore ... -lm
 *   Scalar: gcc -O2 -DXENO_FORCE_SCALAR -ffp-contract=off -Wall -Wextra -Werror -std=c99 -Icore ... -lm
 *
 * APIs:
 *   1. xeno_df_optimal_tree_k      — Roofline-calibrated draft tree size K*.
 *   2. xeno_df_build_tree          — Monotone cumulative path-prob top-K tree + ancestor masks.
 *   3. xeno_df_verify_greedy       — Exact root-to-leaf greedy path verification.
 *   4. xeno_df_verify_rejection    — Exact marginal-preserving tree rejection sampling.
 *   5. xeno_df_vocab_reorder_hot   — Tier-0 hot-vocab permutation with exact bijections.
 *      xeno_df_vh_argmax_hot       — Exact Cauchy-Schwarz outward-bound argmax (0 misses).
 *   6. xeno_df_conv_state_tree_step — Causal depthwise 1D conv over tree with ring history.
 *      xeno_df_conv_state_commit   — Commit accepted path only (zero rejected-branch leakage).
 *   7. xeno_df_gemm_f32_tree       — Blocked tree GEMM reading each W row once per tile.
 */

#ifndef XENO_DFLASH_TREE_H
#define XENO_DFLASH_TREE_H

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__) && !defined(XENO_FORCE_SCALAR)
#include <immintrin.h>
#define XENO_DF_USE_AVX2 1
#else
#define XENO_DF_USE_AVX2 0
#endif

#if defined(__cplusplus)
extern "C" {
#endif

#define XENO_DF_MAX_NODES 64u

/* ============================================================================
 * Internal helpers (deterministic PRNG, SIMD dot/hsum, heap sort)
 * ========================================================================== */

static inline uint64_t xeno_df_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

/* Uniform double in [0, 1) with 53-bit mantissa precision. */
static inline double xeno_df_rand_u01(uint64_t *state) {
    uint64_t r = xeno_df_splitmix64(state);
    return (double)(r >> 11) * (1.0 / 9007199254740992.0);
}

#if XENO_DF_USE_AVX2
static inline __m256 xeno_df_fmadd_ps(__m256 a, __m256 b, __m256 c) {
#if defined(__FMA__)
    return _mm256_fmadd_ps(a, b, c);
#else
    return _mm256_add_ps(_mm256_mul_ps(a, b), c);
#endif
}

static inline float xeno_df_hsum_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, sh);
    sh = _mm_movehl_ps(sh, s);
    s = _mm_add_ss(s, sh);
    return _mm_cvtss_f32(s);
}
#endif

static inline float xeno_df_dot_f32(const float *a, const float *b, uint32_t D) {
#if XENO_DF_USE_AVX2
    uint32_t k = 0u;
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (; k + 16u <= D; k += 16u) {
        acc0 = xeno_df_fmadd_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(b + k), acc0);
        acc1 = xeno_df_fmadd_ps(_mm256_loadu_ps(a + k + 8u), _mm256_loadu_ps(b + k + 8u), acc1);
    }
    for (; k + 8u <= D; k += 8u) {
        acc0 = xeno_df_fmadd_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(b + k), acc0);
    }
    float sum = xeno_df_hsum_ps(_mm256_add_ps(acc0, acc1));
    for (; k < D; ++k) {
        sum += a[k] * b[k];
    }
    return sum;
#else
    float sum = 0.0f;
    uint32_t k = 0u;
    for (; k < D; ++k) {
        sum += a[k] * b[k];
    }
    return sum;
#endif
}

/* Comparator helper: returns 1 if a should appear AFTER b in descending freq order
 * (i.e. a has lower priority than b, used for max-heap sift-down to sort DESC). */
static inline int xeno_df_freq_worse(const float *scores, uint32_t a, uint32_t b) {
    float sa = scores[a];
    float sb = scores[b];
    int na = isnan(sa);
    int nb = isnan(sb);
    if (na != nb) return na;
    if (sa != sb) return sa < sb;
    return a > b;
}

static inline void xeno_df_sift_down_min(
    uint32_t *idx, const float *scores, uint32_t root, uint32_t heap_size) {
    for (;;) {
        uint32_t left = 2u * root + 1u;
        if (left >= heap_size) break;
        uint32_t smallest = left;
        uint32_t right = left + 1u;
        if (right < heap_size && xeno_df_freq_worse(scores, idx[right], idx[left])) {
            smallest = right;
        }
        if (!xeno_df_freq_worse(scores, idx[smallest], idx[root])) break;
        uint32_t tmp = idx[root];
        idx[root] = idx[smallest];
        idx[smallest] = tmp;
        root = smallest;
    }
}

/* ============================================================================
 * 1. Roofline-Calibrated Draft Tree Size K*
 * ========================================================================== */

/*
 * Computes optimal number of drafted tokens K* (excluding the 1 current/root token)
 * from hardware memory bandwidth (GB/s), peak compute (TMAC/s), matrix tile row size
 * (tile_m), model weight size (GB), quantization bits-per-weight (bpw), and max_k.
 *
 *   ridge = (peak_tmac_s * 1000.0) / bw_gb_s   [MAC / byte]
 *   bpp   = bpw / 8.0                          [bytes / param]
 *   k_eff = floor(ridge * bpp)                 [effective compute-matched rows]
 *
 * If k_eff >= tile_m, k_rows is quantized down to a multiple of tile_m; otherwise
 * k_rows = k_eff. Returns clamp(max(1, k_rows - 1), 1, max_k) so (K* + 1) fills
 * the hardware tile without exceeding the compute ridge.
 */
static inline uint32_t xeno_df_optimal_tree_k(
    double bw_gb_s,
    double peak_tmac_s,
    uint32_t tile_m,
    double weight_gb,
    double bpw,
    uint32_t max_k)
{
    if (bw_gb_s <= 0.0 || peak_tmac_s <= 0.0 || weight_gb <= 0.0 ||
        bpw <= 0.0 || max_k == 0u ||
        !isfinite(bw_gb_s) || !isfinite(peak_tmac_s) ||
        !isfinite(weight_gb) || !isfinite(bpw)) {
        return 1u;
    }
    if (tile_m == 0u) {
        tile_m = 1u;
    }
    double ridge = (peak_tmac_s * 1000.0) / bw_gb_s;
    double bpp = bpw / 8.0;
    double k_eff_d = floor(ridge * bpp);
    if (!(k_eff_d >= 1.0)) {
        return 1u;
    }
    uint32_t k_eff = (k_eff_d > (double)UINT32_MAX) ? UINT32_MAX : (uint32_t)k_eff_d;
    uint32_t k_rows = (k_eff >= tile_m) ? ((k_eff / tile_m) * tile_m) : k_eff;
    uint32_t k_draft = (k_rows > 1u) ? (k_rows - 1u) : 1u;
    if (k_draft > max_k) {
        k_draft = max_k;
    }
    return k_draft;
}

/* ============================================================================
 * 2. Monotone Cumulative Path-Probability Top-K Tree Builder
 * ========================================================================== */

typedef struct {
    uint32_t n_nodes;                                      /* Total nodes including root 0. */
    uint32_t token_id[XENO_DF_MAX_NODES];                  /* Root 0 is caller-managed (0). */
    int32_t  parent[XENO_DF_MAX_NODES];                    /* parent[0] = -1; parent[i] < i. */
    float    draft_prob[XENO_DF_MAX_NODES];                /* Conditional p(v | parent(v)). */
    float    path_prob[XENO_DF_MAX_NODES];                 /* Cumulative P(v) <= P(parent(v)). */
    uint32_t depth[XENO_DF_MAX_NODES];                     /* depth[0] = 0. */
    uint64_t anc_mask[XENO_DF_MAX_NODES];                  /* Bit j set iff j anc i or j == i. */
    uint8_t  mask_bytes[XENO_DF_MAX_NODES * XENO_DF_MAX_NODES]; /* [i * n_nodes + j] in {0,1}. */
} XenoDFTree;

/*
 * Builds a connected, topologically ordered speculative draft tree (max 64 nodes).
 *
 * Candidate indexing convention:
 *   - cand_parents[c] == -1 attaches candidate c as a child of root node 0.
 *   - cand_parents[c] == p  (0 <= p < n_cand) attaches c as a child of candidate p.
 *   - cand_probs[c] is conditional p(v | parent(v)), clamped to [0, 1] (NaN -> 0).
 *
 * Uses greedy frontier expansion over cumulative P(v) = P(parent(v)) * p(v | parent(v)),
 * breaking ties by (depth ASC, candidate index ASC). Because p(v) <= 1, frontier
 * expansion produces the exact global top-K set and guarantees connectivity and
 * strict topological order parent[i] < i even when p(v) == 1.0.
 *
 * Returns 0 on success, -1 on NULL output, invalid parent index, or parent cycle.
 */
static inline int xeno_df_build_tree(
    const uint32_t *cand_ids,
    const float *cand_probs,
    const int32_t *cand_parents,
    uint32_t n_cand,
    uint32_t max_k,
    XenoDFTree *out)
{
    if (!out) {
        return -1;
    }
    if (n_cand > 0u && (!cand_ids || !cand_probs || !cand_parents)) {
        return -1;
    }

    memset(out, 0, sizeof(*out));
    out->n_nodes = 1u;
    out->token_id[0] = 0u;
    out->parent[0] = -1;
    out->draft_prob[0] = 1.0f;
    out->path_prob[0] = 1.0f;
    out->depth[0] = 0u;

    uint32_t k_limit = max_k;
    if (k_limit >= XENO_DF_MAX_NODES) {
        k_limit = XENO_DF_MAX_NODES - 1u;
    }
    if (n_cand == 0u || k_limit == 0u) {
        out->anc_mask[0] = 1ULL;
        out->mask_bytes[0] = 1u;
        return 0;
    }

    /* Validate parent graph and compute cumulative path_prob and depth with cycle check. */
    float stack_p[128], stack_q[128];
    uint32_t stack_d[128];
    uint8_t stack_state[128];
    int32_t stack_map[128];

    float *cum_prob = stack_p;
    float *cond_prob = stack_q;
    uint32_t *cand_depth = stack_d;
    uint8_t *state = stack_state;   /* 0=unvisited, 1=visiting, 2=done */
    int32_t *cand_to_node = stack_map;
    int heap_alloc = 0;

    if (n_cand > 128u) {
        cum_prob = (float *)malloc((size_t)n_cand * sizeof(float));
        cond_prob = (float *)malloc((size_t)n_cand * sizeof(float));
        cand_depth = (uint32_t *)malloc((size_t)n_cand * sizeof(uint32_t));
        state = (uint8_t *)malloc((size_t)n_cand * sizeof(uint8_t));
        cand_to_node = (int32_t *)malloc((size_t)n_cand * sizeof(int32_t));
        if (!cum_prob || !cond_prob || !cand_depth || !state || !cand_to_node) {
            free(cum_prob);
            free(cond_prob);
            free(cand_depth);
            free(state);
            free(cand_to_node);
            return -1;
        }
        heap_alloc = 1;
    }

    for (uint32_t c = 0u; c < n_cand; ++c) {
        float q = cand_probs[c];
        if (isnan(q) || q < 0.0f) q = 0.0f;
        if (q > 1.0f) q = 1.0f;
        cond_prob[c] = q;
        state[c] = 0u;
        cand_to_node[c] = -1;
        int32_t p = cand_parents[c];
        if (p < -1 || p >= (int32_t)n_cand) {
            if (heap_alloc) {
                free(cum_prob); free(cond_prob); free(cand_depth);
                free(state); free(cand_to_node);
            }
            return -1;
        }
    }

    /* Iterative chain resolution with cycle detection (no recursion depth limit). */
    for (uint32_t c = 0u; c < n_cand; ++c) {
        if (state[c] == 2u) continue;
        int32_t cur = (int32_t)c;
        while (cur >= 0 && state[cur] == 0u) {
            state[cur] = 1u;
            cur = cand_parents[cur];
        }
        if (cur >= 0 && state[cur] == 1u) {
            /* Cycle detected. */
            if (heap_alloc) {
                free(cum_prob); free(cond_prob); free(cand_depth);
                free(state); free(cand_to_node);
            }
            return -1;
        }
        /* Walk back from c along the visiting chain and fill in reverse via a local path. */
        uint32_t len = 0u;
        cur = (int32_t)c;
        while (cur >= 0 && state[cur] == 1u) {
            ++len;
            cur = cand_parents[cur];
        }
        /* Resolve from shallowest visiting ancestor downward using O(1) passes only on
         * remaining chain length; for typical trees depth is small. Use temp buffer if >128. */
        uint32_t stack_chain[128];
        uint32_t *chain = (len <= 128u) ? stack_chain
                                        : (uint32_t *)malloc((size_t)len * sizeof(uint32_t));
        if (!chain) {
            if (heap_alloc) {
                free(cum_prob); free(cond_prob); free(cand_depth);
                free(state); free(cand_to_node);
            }
            return -1;
        }
        uint32_t idx = 0u;
        cur = (int32_t)c;
        while (cur >= 0 && state[cur] == 1u) {
            chain[idx++] = (uint32_t)cur;
            cur = cand_parents[cur];
        }
        for (uint32_t t = len; t > 0u; --t) {
            uint32_t u = chain[t - 1u];
            int32_t p = cand_parents[u];
            if (p == -1) {
                cum_prob[u] = cond_prob[u];
                cand_depth[u] = 1u;
            } else {
                float cp = cum_prob[p] * cond_prob[u];
                if (cp > cum_prob[p]) cp = cum_prob[p];
                cum_prob[u] = cp;
                cand_depth[u] = cand_depth[p] + 1u;
            }
            state[u] = 2u;
        }
        if (chain != stack_chain) free(chain);
    }

    /* Greedy frontier top-K selection. */
    uint32_t to_select = (n_cand < k_limit) ? n_cand : k_limit;
    for (uint32_t step = 0u; step < to_select; ++step) {
        int32_t best = -1;
        float best_p = -1.0f;
        uint32_t best_d = UINT32_MAX;

        for (uint32_t c = 0u; c < n_cand; ++c) {
            if (cand_to_node[c] >= 0) continue;
            int32_t p = cand_parents[c];
            if (p >= 0 && cand_to_node[p] < 0) continue; /* Parent not yet selected. */

            float cp = cum_prob[c];
            uint32_t cd = cand_depth[c];
            if (best < 0 ||
                cp > best_p ||
                (cp == best_p && cd < best_d) ||
                (cp == best_p && cd == best_d && c < (uint32_t)best)) {
                best = (int32_t)c;
                best_p = cp;
                best_d = cd;
            }
        }
        if (best < 0) break;

        uint32_t node_idx = out->n_nodes++;
        int32_t p = cand_parents[best];
        int32_t parent_node = (p < 0) ? 0 : cand_to_node[p];

        cand_to_node[best] = (int32_t)node_idx;
        out->token_id[node_idx] = cand_ids[best];
        out->parent[node_idx] = parent_node;
        out->draft_prob[node_idx] = cond_prob[best];
        out->path_prob[node_idx] = cum_prob[best];
        out->depth[node_idx] = out->depth[parent_node] + 1u;
    }

    if (heap_alloc) {
        free(cum_prob);
        free(cond_prob);
        free(cand_depth);
        free(state);
        free(cand_to_node);
    }

    /* Build ancestor bitmasks and dense byte attention mask [i * n_nodes + j]. */
    uint32_t K = out->n_nodes;
    out->anc_mask[0] = 1ULL;
    out->mask_bytes[0] = 1u;
    for (uint32_t i = 1u; i < K; ++i) {
        int32_t p = out->parent[i];
        uint64_t mask = (1ULL << i) | out->anc_mask[p];
        out->anc_mask[i] = mask;
        uint8_t *row = out->mask_bytes + (size_t)i * K;
        for (uint32_t j = 0u; j <= i; ++j) {
            row[j] = (uint8_t)((mask >> j) & 1ULL);
        }
    }
    return 0;
}

/* ============================================================================
 * 3. Exact Root-to-Leaf Greedy Path Verification
 * ========================================================================== */

/*
 * Walks from root node 0 following children whose token_id matches target_argmax[cur].
 * Emits accepted token IDs followed by the bonus token target_argmax[cur_node].
 *
 * out_node_path (optional, may be NULL) receives the accepted node indices
 * [0, c_1, ..., c_accepted], length == returned token count (1 + accepted_depth).
 *
 * Returns total emitted token count (>= 1 for a valid tree, 0 on invalid args).
 */
static inline uint32_t xeno_df_verify_greedy(
    const XenoDFTree *tree,
    const uint32_t *target_argmax,
    uint32_t *out_tokens,
    uint32_t *out_node_path)
{
    if (!tree || !target_argmax || !out_tokens ||
        tree->n_nodes == 0u || tree->n_nodes > XENO_DF_MAX_NODES) {
        return 0u;
    }

    uint32_t cur = 0u;
    uint32_t n_emitted = 0u;
    if (out_node_path) {
        out_node_path[0] = 0u;
    }

    for (;;) {
        uint32_t want = target_argmax[cur];
        int32_t match = -1;
        float best_q = -1.0f;

        for (uint32_t c = cur + 1u; c < tree->n_nodes; ++c) {
            if (tree->parent[c] == (int32_t)cur && tree->token_id[c] == want) {
                if (match < 0 || tree->draft_prob[c] > best_q) {
                    match = (int32_t)c;
                    best_q = tree->draft_prob[c];
                }
            }
        }

        if (match >= 0) {
            out_tokens[n_emitted++] = want;
            cur = (uint32_t)match;
            if (out_node_path) {
                out_node_path[n_emitted] = cur;
            }
        } else {
            out_tokens[n_emitted++] = want;
            break;
        }
    }
    return n_emitted;
}

/* ============================================================================
 * 4. Exact Marginal-Preserving Tree Rejection Sampling
 * ========================================================================== */

/*
 * Exact tree verification matching the target marginal distribution p(x) at every
 * accepted node and bonus token without requiring the full draft vector q[0..V-1]:
 *
 * At node u with residual target weights p_rem[0..V-1] (sum = p_rem_sum):
 *   - Order children c of u by descending draft_prob[c] (tie-break: node index ASC).
 *   - For each child c with token tok = token_id[c] (< vocab_size):
 *       Accept c with probability p_rem[tok] / p_rem_sum (the exact conditional
 *       target probability given all previously rejected siblings).
 *       If accepted: emit tok, set u = c, and continue to depth + 1.
 *       If rejected: zero p_rem[tok] and decrement p_rem_sum (equivalent to
 *       exact renormalization over the remaining vocabulary).
 *   - If all children are rejected or u is a leaf, sample the bonus token from
 *     normalized p_rem and terminate.
 *
 * Mathematical note:
 *   When verifying a tree given only scalar draft_prob[c] (no full draft vector q),
 *   dividing by q and doing single-point subtraction p_rem[tok] -= q violates marginal
 *   preservation whenever V >= 3 (e.g. TVD ~ 0.14 on sampled trees, ~ 0.51 on fixed
 *   top-K trees). Accepting with exact residual probability p_rem[tok] / p_rem_sum
 *   yields TVD = 0 identically for BOTH fixed deterministic trees and draft-sampled
 *   trees, while achieving the optimal total acceptance mass sum_{c} p(tok_c).
 *
 * Returns total emitted token count (1 + accepted_depth), or 0 on invalid args.
 */
static inline uint32_t xeno_df_verify_rejection(
    const XenoDFTree *tree,
    const float *target_probs,
    uint32_t vocab_size,
    uint64_t *rng_state,
    uint32_t *out_tokens,
    uint32_t *out_node_path)
{
    if (!tree || !target_probs || !rng_state || !out_tokens ||
        vocab_size == 0u || tree->n_nodes == 0u || tree->n_nodes > XENO_DF_MAX_NODES) {
        return 0u;
    }

    double stack_rem[256];
    double *p_rem = stack_rem;
    int heap_alloc = 0;
    if (vocab_size > 256u) {
        p_rem = (double *)malloc((size_t)vocab_size * sizeof(double));
        if (!p_rem) {
            return 0u;
        }
        heap_alloc = 1;
    }

    uint32_t cur = 0u;
    uint32_t n_emitted = 0u;
    if (out_node_path) {
        out_node_path[0] = 0u;
    }

    for (;;) {
        const float *row = target_probs + (size_t)cur * vocab_size;
        double p_sum = 0.0;
        for (uint32_t v = 0u; v < vocab_size; ++v) {
            double pv = (double)row[v];
            if (!(pv > 0.0) || !isfinite(pv)) pv = 0.0;
            p_rem[v] = pv;
            p_sum += pv;
        }

        /* Collect children of cur. */
        uint32_t children[XENO_DF_MAX_NODES];
        uint32_t n_ch = 0u;
        for (uint32_t c = cur + 1u; c < tree->n_nodes; ++c) {
            if (tree->parent[c] == (int32_t)cur) {
                children[n_ch++] = c;
            }
        }

        /* Insertion sort children by descending draft_prob (n_ch <= 63). */
        for (uint32_t i = 1u; i < n_ch; ++i) {
            uint32_t key = children[i];
            float key_q = tree->draft_prob[key];
            uint32_t j = i;
            while (j > 0u && tree->draft_prob[children[j - 1u]] < key_q) {
                children[j] = children[j - 1u];
                --j;
            }
            children[j] = key;
        }

        int accepted = 0;
        for (uint32_t i = 0u; i < n_ch; ++i) {
            uint32_t c = children[i];
            uint32_t tok = tree->token_id[c];
            if (tok >= vocab_size || !(p_sum > 0.0)) continue;
            if (tree->draft_prob[c] <= 0.0f) continue;

            double pt = p_rem[tok];
            if (!(pt > 0.0)) continue;

            double u = xeno_df_rand_u01(rng_state);
            if (u * p_sum < pt) {
                out_tokens[n_emitted++] = tok;
                cur = c;
                if (out_node_path) {
                    out_node_path[n_emitted] = cur;
                }
                accepted = 1;
                break;
            }
            p_sum -= pt;
            if (p_sum < 0.0) p_sum = 0.0;
            p_rem[tok] = 0.0;
        }

        if (!accepted) {
            uint32_t bonus = 0u;
            if (p_sum > 0.0) {
                double r = xeno_df_rand_u01(rng_state) * p_sum;
                double acc = 0.0;
                uint32_t last_nz = 0u;
                int found = 0;
                for (uint32_t v = 0u; v < vocab_size; ++v) {
                    double pv = p_rem[v];
                    if (pv > 0.0) {
                        last_nz = v;
                        acc += pv;
                        if (r < acc) {
                            bonus = v;
                            found = 1;
                            break;
                        }
                    }
                }
                if (!found) {
                    bonus = last_nz;
                }
            } else {
                /* Degenerate fallback: argmax of original row. */
                float best = -FLT_MAX;
                for (uint32_t v = 0u; v < vocab_size; ++v) {
                    if (row[v] > best) {
                        best = row[v];
                        bonus = v;
                    }
                }
            }
            out_tokens[n_emitted++] = bonus;
            break;
        }
    }

    if (heap_alloc) {
        free(p_rem);
    }
    return n_emitted;
}

/* ============================================================================
 * 5. Hot-Tier Vocabulary Reordering & Exact Cauchy-Schwarz Argmax (0 misses)
 * ========================================================================== */

/*
 * Reorders vocabulary rows W [V x D] by descending freq_scores so the top hot_size
 * rows occupy Tier-0 [0..hot_size-1]. Produces exact inverse bijections hot_to_orig
 * and orig_to_hot.
 *
 * Returns 0 on success, -1 on invalid arguments.
 */
static inline int xeno_df_vocab_reorder_hot(
    const float *W,
    const float *freq_scores,
    uint32_t V,
    uint32_t D,
    uint32_t hot_size,
    float *W_reordered,
    uint32_t *hot_to_orig,
    uint32_t *orig_to_hot)
{
    if (!W || !freq_scores || !W_reordered || !hot_to_orig || !orig_to_hot ||
        V == 0u || D == 0u) {
        return -1;
    }
    (void)hot_size; /* Full permutation keeps Tier-0 ordered and cold tier contiguous. */

    for (uint32_t i = 0u; i < V; ++i) {
        hot_to_orig[i] = i;
    }

    /* In-place min-heap sort -> descending freq_scores order, O(V log V) worst-case. */
    if (V > 1u) {
        for (uint32_t i = V / 2u; i > 0u; --i) {
            xeno_df_sift_down_min(hot_to_orig, freq_scores, i - 1u, V);
        }
        for (uint32_t end = V - 1u; end > 0u; --end) {
            uint32_t tmp = hot_to_orig[0];
            hot_to_orig[0] = hot_to_orig[end];
            hot_to_orig[end] = tmp;
            xeno_df_sift_down_min(hot_to_orig, freq_scores, 0u, end);
        }
    }

    for (uint32_t r = 0u; r < V; ++r) {
        uint32_t orig = hot_to_orig[r];
        orig_to_hot[orig] = r;
        memcpy(W_reordered + (size_t)r * D,
               W + (size_t)orig * D,
               (size_t)D * sizeof(float));
    }
    return 0;
}

/*
 * Exact LM-head argmax over hot-reordered weights W_reordered [V x D].
 *   - row_norms[r] must hold the L2 norm of row r of W_reordered (reordered order).
 *   - Evaluates Tier-0 [0..hot_size-1] first to seed m_best high.
 *   - Scans cold tier [hot_size..V-1], skipping dot products strictly proven below
 *     m_best via Cauchy-Schwarz outward upper bound:
 *       UB = ||x||_2 * row_norms[r] * (1.0 + 1e-5)
 *   - Guarantees 0 misses even when the true argmax lies in the cold tail.
 *
 * Returns 0 on success, -1 on invalid arguments.
 */
static inline int xeno_df_vh_argmax_hot(
    const float *W_reordered,
    const uint32_t *hot_to_orig,
    const float *row_norms,
    const float *x,
    uint32_t V,
    uint32_t D,
    uint32_t hot_size,
    uint32_t *out_orig_id,
    float *out_score,
    uint32_t *out_cold_evals,
    uint32_t *out_cold_pruned)
{
    if (!W_reordered || !hot_to_orig || !row_norms || !x ||
        !out_orig_id || !out_score || V == 0u || D == 0u) {
        return -1;
    }

    if (hot_size > V) {
        hot_size = V;
    }

    double x_norm_sq = 0.0;
    for (uint32_t k = 0u; k < D; ++k) {
        double xk = (double)x[k];
        x_norm_sq += xk * xk;
    }
    double ub_scale = sqrt(x_norm_sq) * (1.0 + 1e-5);

    float m_best = -FLT_MAX;
    uint32_t best_orig = hot_to_orig[0];
    int has_best = 0;

    /* Tier 0: evaluate hot rows unconditionally to seed m_best high. */
    for (uint32_t r = 0u; r < hot_size; ++r) {
        float s = xeno_df_dot_f32(W_reordered + (size_t)r * D, x, D);
        uint32_t orig = hot_to_orig[r];
        if (!has_best || s > m_best || (s == m_best && orig < best_orig)) {
            m_best = s;
            best_orig = orig;
            has_best = 1;
        }
    }

    /* Tier 1: exact Cauchy-Schwarz pruning over cold rows. */
    uint32_t cold_evals = 0u;
    uint32_t cold_pruned = 0u;
    for (uint32_t r = hot_size; r < V; ++r) {
        double rn = (double)row_norms[r];
        double ub = ub_scale * rn;
        if (has_best && isfinite(ub) && ub < (double)m_best) {
            ++cold_pruned;
            continue;
        }
        ++cold_evals;
        float s = xeno_df_dot_f32(W_reordered + (size_t)r * D, x, D);
        uint32_t orig = hot_to_orig[r];
        if (!has_best || s > m_best || (s == m_best && orig < best_orig)) {
            m_best = s;
            best_orig = orig;
            has_best = 1;
        }
    }

    *out_orig_id = best_orig;
    *out_score = m_best;
    if (out_cold_evals) *out_cold_evals = cold_evals;
    if (out_cold_pruned) *out_cold_pruned = cold_pruned;
    return 0;
}

/* ============================================================================
 * 6. Causal Depthwise 1D Conv Over Tree & Speculative State Commit
 * ========================================================================== */

/*
 * Ring buffer convention:
 *   - comm_ring has shape [L_cache x D] storing the last L_cache committed inputs.
 *   - ring_pos in [0, L_cache) is the NEXT write slot:
 *       (ring_pos + L_cache - 1) % L_cache is the most recently committed token,
 *       (ring_pos + L_cache - k) % L_cache is k committed tokens in the past.
 *   - conv_weight has shape [L_cache x D]: conv_weight[k * D + d] is lag k (0 = self).
 *
 * For each tree node i and tap k in [0, L_cache):
 *   Walks k steps up tree->parent[...] inside the tree; once past root (parent < 0),
 *   reads chronologically from comm_ring. Zero sibling leakage by construction.
 */
static inline void xeno_df_conv_state_tree_step(
    const float *comm_ring,
    uint32_t ring_pos,
    uint32_t L_cache,
    uint32_t D,
    const float *tree_x,
    const float *conv_weight,
    const XenoDFTree *tree,
    float *tree_out)
{
    if (!tree || !tree_x || !conv_weight || !tree_out ||
        L_cache == 0u || D == 0u || tree->n_nodes == 0u ||
        tree->n_nodes > XENO_DF_MAX_NODES) {
        return;
    }

    const float *stack_taps[64];
    const float **taps = stack_taps;
    int heap_alloc = 0;
    if (L_cache > 64u) {
        taps = (const float **)malloc((size_t)L_cache * sizeof(const float *));
        if (!taps) return;
        heap_alloc = 1;
    }

    uint32_t pos = ring_pos % L_cache;
    for (uint32_t i = 0u; i < tree->n_nodes; ++i) {
        int32_t anc = (int32_t)i;
        uint32_t past = 0u;
        for (uint32_t k = 0u; k < L_cache; ++k) {
            if (anc >= 0) {
                taps[k] = tree_x + (size_t)anc * D;
                anc = tree->parent[anc];
            } else {
                ++past;
                if (comm_ring && past <= L_cache) {
                    uint32_t ridx = (pos + L_cache - past) % L_cache;
                    taps[k] = comm_ring + (size_t)ridx * D;
                } else {
                    taps[k] = NULL;
                }
            }
        }

        float *out_row = tree_out + (size_t)i * D;
#if XENO_DF_USE_AVX2
        uint32_t d = 0u;
        for (; d + 8u <= D; d += 8u) {
            __m256 acc = _mm256_setzero_ps();
            for (uint32_t k = 0u; k < L_cache; ++k) {
                if (taps[k]) {
                    __m256 xv = _mm256_loadu_ps(taps[k] + d);
                    __m256 wv = _mm256_loadu_ps(conv_weight + (size_t)k * D + d);
                    acc = xeno_df_fmadd_ps(xv, wv, acc);
                }
            }
            _mm256_storeu_ps(out_row + d, acc);
        }
        for (; d < D; ++d) {
            float acc = 0.0f;
            for (uint32_t k = 0u; k < L_cache; ++k) {
                if (taps[k]) {
                    acc += taps[k][d] * conv_weight[(size_t)k * D + d];
                }
            }
            out_row[d] = acc;
        }
#else
        for (uint32_t d = 0u; d < D; ++d) {
            float acc = 0.0f;
            for (uint32_t k = 0u; k < L_cache; ++k) {
                if (taps[k]) {
                    acc += taps[k][d] * conv_weight[(size_t)k * D + d];
                }
            }
            out_row[d] = acc;
        }
#endif
    }

    if (heap_alloc) {
        free((void *)taps);
    }
}

/*
 * Commits ONLY accepted_path[0..n_accepted-1] into comm_ring in chronological order,
 * advancing *ring_pos mod L_cache. Rejected branches leave zero trace.
 */
static inline void xeno_df_conv_state_commit(
    float *comm_ring,
    uint32_t *ring_pos,
    uint32_t L_cache,
    uint32_t D,
    const float *tree_x,
    const uint32_t *accepted_path,
    uint32_t n_accepted)
{
    if (!comm_ring || !ring_pos || !tree_x || !accepted_path ||
        L_cache == 0u || D == 0u || n_accepted == 0u) {
        return;
    }
    uint32_t pos = (*ring_pos) % L_cache;
    for (uint32_t i = 0u; i < n_accepted; ++i) {
        uint32_t node = accepted_path[i];
        memcpy(comm_ring + (size_t)pos * D,
               tree_x + (size_t)node * D,
               (size_t)D * sizeof(float));
        pos = (pos + 1u == L_cache) ? 0u : (pos + 1u);
    }
    *ring_pos = pos;
}

/* ============================================================================
 * 7. Blocked Tree GEMM (Reads Each W Row Once per Register Tile)
 * ========================================================================== */

/*
 * Computes Y [M_tree x N] = X [M_tree x K_dim] * W^T [K_dim x N] where
 * W is [N x K_dim] row-major, X is [M_tree x K_dim] row-major, and
 * Y is [M_tree x N] row-major.
 *
 * Each row of W is streamed in blocks across up to 8 tree rows simultaneously
 * in AVX2 YMM registers (or 8 scalar accumulators on fallback), amortizing
 * weight memory traffic across the speculative tree batch.
 */
static inline void xeno_df_gemm_f32_tree(
    const float *W,
    const float *X,
    float *Y,
    uint32_t N,
    uint32_t K_dim,
    uint32_t M_tree)
{
    if (!W || !X || !Y || N == 0u || K_dim == 0u || M_tree == 0u) {
        return;
    }

#if XENO_DF_USE_AVX2
    for (uint32_t n = 0u; n < N; ++n) {
        const float *w_row = W + (size_t)n * K_dim;
        uint32_t m0 = 0u;

        for (; m0 + 8u <= M_tree; m0 += 8u) {
            const float *x0 = X + (size_t)(m0 + 0u) * K_dim;
            const float *x1 = X + (size_t)(m0 + 1u) * K_dim;
            const float *x2 = X + (size_t)(m0 + 2u) * K_dim;
            const float *x3 = X + (size_t)(m0 + 3u) * K_dim;
            const float *x4 = X + (size_t)(m0 + 4u) * K_dim;
            const float *x5 = X + (size_t)(m0 + 5u) * K_dim;
            const float *x6 = X + (size_t)(m0 + 6u) * K_dim;
            const float *x7 = X + (size_t)(m0 + 7u) * K_dim;

            __m256 a0 = _mm256_setzero_ps();
            __m256 a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps();
            __m256 a3 = _mm256_setzero_ps();
            __m256 a4 = _mm256_setzero_ps();
            __m256 a5 = _mm256_setzero_ps();
            __m256 a6 = _mm256_setzero_ps();
            __m256 a7 = _mm256_setzero_ps();

            uint32_t k = 0u;
            for (; k + 8u <= K_dim; k += 8u) {
                __m256 wv = _mm256_loadu_ps(w_row + k);
                a0 = xeno_df_fmadd_ps(wv, _mm256_loadu_ps(x0 + k), a0);
                a1 = xeno_df_fmadd_ps(wv, _mm256_loadu_ps(x1 + k), a1);
                a2 = xeno_df_fmadd_ps(wv, _mm256_loadu_ps(x2 + k), a2);
                a3 = xeno_df_fmadd_ps(wv, _mm256_loadu_ps(x3 + k), a3);
                a4 = xeno_df_fmadd_ps(wv, _mm256_loadu_ps(x4 + k), a4);
                a5 = xeno_df_fmadd_ps(wv, _mm256_loadu_ps(x5 + k), a5);
                a6 = xeno_df_fmadd_ps(wv, _mm256_loadu_ps(x6 + k), a6);
                a7 = xeno_df_fmadd_ps(wv, _mm256_loadu_ps(x7 + k), a7);
            }

            float s0 = xeno_df_hsum_ps(a0);
            float s1 = xeno_df_hsum_ps(a1);
            float s2 = xeno_df_hsum_ps(a2);
            float s3 = xeno_df_hsum_ps(a3);
            float s4 = xeno_df_hsum_ps(a4);
            float s5 = xeno_df_hsum_ps(a5);
            float s6 = xeno_df_hsum_ps(a6);
            float s7 = xeno_df_hsum_ps(a7);

            for (; k < K_dim; ++k) {
                float wk = w_row[k];
                s0 += wk * x0[k];
                s1 += wk * x1[k];
                s2 += wk * x2[k];
                s3 += wk * x3[k];
                s4 += wk * x4[k];
                s5 += wk * x5[k];
                s6 += wk * x6[k];
                s7 += wk * x7[k];
            }

            Y[(size_t)(m0 + 0u) * N + n] = s0;
            Y[(size_t)(m0 + 1u) * N + n] = s1;
            Y[(size_t)(m0 + 2u) * N + n] = s2;
            Y[(size_t)(m0 + 3u) * N + n] = s3;
            Y[(size_t)(m0 + 4u) * N + n] = s4;
            Y[(size_t)(m0 + 5u) * N + n] = s5;
            Y[(size_t)(m0 + 6u) * N + n] = s6;
            Y[(size_t)(m0 + 7u) * N + n] = s7;
        }

        uint32_t rem = M_tree - m0;
        if (rem >= 4u) {
            const float *x0 = X + (size_t)(m0 + 0u) * K_dim;
            const float *x1 = X + (size_t)(m0 + 1u) * K_dim;
            const float *x2 = X + (size_t)(m0 + 2u) * K_dim;
            const float *x3 = X + (size_t)(m0 + 3u) * K_dim;
            __m256 a0 = _mm256_setzero_ps();
            __m256 a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps();
            __m256 a3 = _mm256_setzero_ps();
            uint32_t k = 0u;
            for (; k + 8u <= K_dim; k += 8u) {
                __m256 wv = _mm256_loadu_ps(w_row + k);
                a0 = xeno_df_fmadd_ps(wv, _mm256_loadu_ps(x0 + k), a0);
                a1 = xeno_df_fmadd_ps(wv, _mm256_loadu_ps(x1 + k), a1);
                a2 = xeno_df_fmadd_ps(wv, _mm256_loadu_ps(x2 + k), a2);
                a3 = xeno_df_fmadd_ps(wv, _mm256_loadu_ps(x3 + k), a3);
            }
            float s0 = xeno_df_hsum_ps(a0);
            float s1 = xeno_df_hsum_ps(a1);
            float s2 = xeno_df_hsum_ps(a2);
            float s3 = xeno_df_hsum_ps(a3);
            for (; k < K_dim; ++k) {
                float wk = w_row[k];
                s0 += wk * x0[k];
                s1 += wk * x1[k];
                s2 += wk * x2[k];
                s3 += wk * x3[k];
            }
            Y[(size_t)(m0 + 0u) * N + n] = s0;
            Y[(size_t)(m0 + 1u) * N + n] = s1;
            Y[(size_t)(m0 + 2u) * N + n] = s2;
            Y[(size_t)(m0 + 3u) * N + n] = s3;
            m0 += 4u;
            rem -= 4u;
        }
        if (rem == 3u) {
            const float *x0 = X + (size_t)(m0 + 0u) * K_dim;
            const float *x1 = X + (size_t)(m0 + 1u) * K_dim;
            const float *x2 = X + (size_t)(m0 + 2u) * K_dim;
            __m256 a0 = _mm256_setzero_ps();
            __m256 a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps();
            uint32_t k = 0u;
            for (; k + 8u <= K_dim; k += 8u) {
                __m256 wv = _mm256_loadu_ps(w_row + k);
                a0 = xeno_df_fmadd_ps(wv, _mm256_loadu_ps(x0 + k), a0);
                a1 = xeno_df_fmadd_ps(wv, _mm256_loadu_ps(x1 + k), a1);
                a2 = xeno_df_fmadd_ps(wv, _mm256_loadu_ps(x2 + k), a2);
            }
            float s0 = xeno_df_hsum_ps(a0);
            float s1 = xeno_df_hsum_ps(a1);
            float s2 = xeno_df_hsum_ps(a2);
            for (; k < K_dim; ++k) {
                float wk = w_row[k];
                s0 += wk * x0[k];
                s1 += wk * x1[k];
                s2 += wk * x2[k];
            }
            Y[(size_t)(m0 + 0u) * N + n] = s0;
            Y[(size_t)(m0 + 1u) * N + n] = s1;
            Y[(size_t)(m0 + 2u) * N + n] = s2;
            m0 += 3u;
        } else if (rem == 2u) {
            const float *x0 = X + (size_t)(m0 + 0u) * K_dim;
            const float *x1 = X + (size_t)(m0 + 1u) * K_dim;
            __m256 a0 = _mm256_setzero_ps();
            __m256 a1 = _mm256_setzero_ps();
            uint32_t k = 0u;
            for (; k + 8u <= K_dim; k += 8u) {
                __m256 wv = _mm256_loadu_ps(w_row + k);
                a0 = xeno_df_fmadd_ps(wv, _mm256_loadu_ps(x0 + k), a0);
                a1 = xeno_df_fmadd_ps(wv, _mm256_loadu_ps(x1 + k), a1);
            }
            float s0 = xeno_df_hsum_ps(a0);
            float s1 = xeno_df_hsum_ps(a1);
            for (; k < K_dim; ++k) {
                float wk = w_row[k];
                s0 += wk * x0[k];
                s1 += wk * x1[k];
            }
            Y[(size_t)(m0 + 0u) * N + n] = s0;
            Y[(size_t)(m0 + 1u) * N + n] = s1;
            m0 += 2u;
        } else if (rem == 1u) {
            Y[(size_t)m0 * N + n] = xeno_df_dot_f32(w_row, X + (size_t)m0 * K_dim, K_dim);
        }
    }
#else
    for (uint32_t n = 0u; n < N; ++n) {
        const float *w_row = W + (size_t)n * K_dim;
        uint32_t m0 = 0u;
        for (; m0 + 8u <= M_tree; m0 += 8u) {
            const float *x0 = X + (size_t)(m0 + 0u) * K_dim;
            const float *x1 = X + (size_t)(m0 + 1u) * K_dim;
            const float *x2 = X + (size_t)(m0 + 2u) * K_dim;
            const float *x3 = X + (size_t)(m0 + 3u) * K_dim;
            const float *x4 = X + (size_t)(m0 + 4u) * K_dim;
            const float *x5 = X + (size_t)(m0 + 5u) * K_dim;
            const float *x6 = X + (size_t)(m0 + 6u) * K_dim;
            const float *x7 = X + (size_t)(m0 + 7u) * K_dim;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
            for (uint32_t k = 0u; k < K_dim; ++k) {
                float wk = w_row[k];
                s0 += wk * x0[k];
                s1 += wk * x1[k];
                s2 += wk * x2[k];
                s3 += wk * x3[k];
                s4 += wk * x4[k];
                s5 += wk * x5[k];
                s6 += wk * x6[k];
                s7 += wk * x7[k];
            }
            Y[(size_t)(m0 + 0u) * N + n] = s0;
            Y[(size_t)(m0 + 1u) * N + n] = s1;
            Y[(size_t)(m0 + 2u) * N + n] = s2;
            Y[(size_t)(m0 + 3u) * N + n] = s3;
            Y[(size_t)(m0 + 4u) * N + n] = s4;
            Y[(size_t)(m0 + 5u) * N + n] = s5;
            Y[(size_t)(m0 + 6u) * N + n] = s6;
            Y[(size_t)(m0 + 7u) * N + n] = s7;
        }
        uint32_t rem = M_tree - m0;
        if (rem >= 4u) {
            const float *x0 = X + (size_t)(m0 + 0u) * K_dim;
            const float *x1 = X + (size_t)(m0 + 1u) * K_dim;
            const float *x2 = X + (size_t)(m0 + 2u) * K_dim;
            const float *x3 = X + (size_t)(m0 + 3u) * K_dim;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (uint32_t k = 0u; k < K_dim; ++k) {
                float wk = w_row[k];
                s0 += wk * x0[k];
                s1 += wk * x1[k];
                s2 += wk * x2[k];
                s3 += wk * x3[k];
            }
            Y[(size_t)(m0 + 0u) * N + n] = s0;
            Y[(size_t)(m0 + 1u) * N + n] = s1;
            Y[(size_t)(m0 + 2u) * N + n] = s2;
            Y[(size_t)(m0 + 3u) * N + n] = s3;
            m0 += 4u;
            rem -= 4u;
        }
        if (rem == 3u) {
            const float *x0 = X + (size_t)(m0 + 0u) * K_dim;
            const float *x1 = X + (size_t)(m0 + 1u) * K_dim;
            const float *x2 = X + (size_t)(m0 + 2u) * K_dim;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
            for (uint32_t k = 0u; k < K_dim; ++k) {
                float wk = w_row[k];
                s0 += wk * x0[k];
                s1 += wk * x1[k];
                s2 += wk * x2[k];
            }
            Y[(size_t)(m0 + 0u) * N + n] = s0;
            Y[(size_t)(m0 + 1u) * N + n] = s1;
            Y[(size_t)(m0 + 2u) * N + n] = s2;
        } else if (rem == 2u) {
            const float *x0 = X + (size_t)(m0 + 0u) * K_dim;
            const float *x1 = X + (size_t)(m0 + 1u) * K_dim;
            float s0 = 0.0f, s1 = 0.0f;
            for (uint32_t k = 0u; k < K_dim; ++k) {
                float wk = w_row[k];
                s0 += wk * x0[k];
                s1 += wk * x1[k];
            }
            Y[(size_t)(m0 + 0u) * N + n] = s0;
            Y[(size_t)(m0 + 1u) * N + n] = s1;
        } else if (rem == 1u) {
            Y[(size_t)m0 * N + n] = xeno_df_dot_f32(w_row, X + (size_t)m0 * K_dim, K_dim);
        }
    }
#endif
}

/* ============================================================================
 * 8-Way Packed 32-Bit Nibble LRU (Strata-inspired, zero extra pointers)
 * Each 4-bit nibble w holds recency rank of way w in [0..7] (0=MRU, 7=LRU).
 * Initial state 0x76543210u is the identity permutation.
 * ============================================================================ */

typedef struct XenoNibbleLRU8 {
    uint32_t ranks;
} XenoNibbleLRU8;

static inline void xeno_nibble_lru8_init(uint32_t *ranks) {
    if (ranks) *ranks = 0x76543210u;
}

static inline uint32_t xeno_nibble_lru8_touch(uint32_t *ranks, uint32_t way) {
    uint32_t r = *ranks;
    uint32_t shift = (way & 7u) * 4u;
    uint32_t target = (r >> shift) & 0xFu;
    uint32_t next = 0u;
    for (uint32_t i = 0u; i < 8u; ++i) {
        uint32_t s = i * 4u;
        uint32_t ri = (r >> s) & 0xFu;
        if (i == (way & 7u)) {
            ri = 0u;
        } else if (ri < target) {
            ri += 1u;
        }
        next |= (ri << s);
    }
    *ranks = next;
    return next;
}

static inline uint32_t xeno_nibble_lru8_victim(uint32_t ranks) {
    for (uint32_t i = 0u; i < 8u; ++i) {
        if (((ranks >> (i * 4u)) & 0xFu) == 7u) return i;
    }
    return 7u;
}

/* ============================================================================
 * Zero-I2F Magic-Bit Signed Int-to-Float (0-ULP exact on [-4194304, +4194303])
 * Strict-aliasing safe via memcpy. Uses IEEE-754 exponent 0x4B400000 (2^23 * 1.5).
 * ============================================================================ */

static inline float xeno_fast_i2f_magic(int32_t v) {
    uint32_t u = 0x4B400000u + (uint32_t)v;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f - 12582912.0f;
}

/* ============================================================================
 * 4-Row Blocked Tree GEMM (loads X[m,k] once for 4 weight rows W[n..n+3,k])
 * W [N x K_dim], X [M_tree x K_dim] -> Y [M_tree x N]
 * ============================================================================ */

static inline void xeno_df_gemm_f32_tree_x4(
    const float *W,
    const float *X,
    float *Y,
    uint32_t N,
    uint32_t K_dim,
    uint32_t M_tree
) {
    if (!W || !X || !Y || N == 0u || K_dim == 0u || M_tree == 0u) return;

    uint32_t n = 0u;
    for (; n + 4u <= N; n += 4u) {
        const float *w0 = W + (size_t)(n + 0u) * K_dim;
        const float *w1 = W + (size_t)(n + 1u) * K_dim;
        const float *w2 = W + (size_t)(n + 2u) * K_dim;
        const float *w3 = W + (size_t)(n + 3u) * K_dim;

        for (uint32_t m = 0u; m < M_tree; ++m) {
            const float *xm = X + (size_t)m * K_dim;
#if XENO_DF_USE_AVX2
            __m256 a0 = _mm256_setzero_ps();
            __m256 a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps();
            __m256 a3 = _mm256_setzero_ps();
            uint32_t k = 0u;
            for (; k + 8u <= K_dim; k += 8u) {
                __m256 xv = _mm256_loadu_ps(xm + k);
                a0 = xeno_df_fmadd_ps(_mm256_loadu_ps(w0 + k), xv, a0);
                a1 = xeno_df_fmadd_ps(_mm256_loadu_ps(w1 + k), xv, a1);
                a2 = xeno_df_fmadd_ps(_mm256_loadu_ps(w2 + k), xv, a2);
                a3 = xeno_df_fmadd_ps(_mm256_loadu_ps(w3 + k), xv, a3);
            }
            float s0 = xeno_df_hsum_ps(a0);
            float s1 = xeno_df_hsum_ps(a1);
            float s2 = xeno_df_hsum_ps(a2);
            float s3 = xeno_df_hsum_ps(a3);
            for (; k < K_dim; ++k) {
                float xk = xm[k];
                s0 += w0[k] * xk;
                s1 += w1[k] * xk;
                s2 += w2[k] * xk;
                s3 += w3[k] * xk;
            }
#else
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (uint32_t k = 0u; k < K_dim; ++k) {
                float xk = xm[k];
                s0 += w0[k] * xk;
                s1 += w1[k] * xk;
                s2 += w2[k] * xk;
                s3 += w3[k] * xk;
            }
#endif
            float *ym = Y + (size_t)m * N + n;
            ym[0] = s0;
            ym[1] = s1;
            ym[2] = s2;
            ym[3] = s3;
        }
    }

    for (; n < N; ++n) {
        const float *wn = W + (size_t)n * K_dim;
        for (uint32_t m = 0u; m < M_tree; ++m) {
            Y[(size_t)m * N + n] = xeno_df_dot_f32(wn, X + (size_t)m * K_dim, K_dim);
        }
    }
}

/* ============================================================================
 * Traffic-Learning Adaptive Speculative Verify Budget (online EMA + roofline)
 * Dynamically adapts verify budget K in [k_min, k_max] from observed acceptance
 * rate and measured verify/draft latencies, with floor circuit-breaker and
 * step-cap hysteresis.
 * ========================================================================== */

typedef struct XenoAdaptiveSpecBudget {
    uint32_t k_min;
    uint32_t k_max;
    uint32_t k_current;
    uint32_t step_cap;
    double ema_alpha;
    double min_accept_floor;
    double p_ema;
    double t_base_us;
    double t_per_tok_us;
    double draft_us_ema;
    uint64_t total_rounds;
    uint64_t total_proposed;
    uint64_t total_accepted;
} XenoAdaptiveSpecBudget;

static inline void xeno_df_adaptive_budget_init(
    XenoAdaptiveSpecBudget *ctx,
    uint32_t k_min,
    uint32_t k_max,
    uint32_t k_init,
    double ema_alpha,
    double min_accept_floor,
    uint32_t step_cap,
    double t_base_us,
    double t_per_tok_us
) {
    if (!ctx) return;
    if (k_min < 1u) k_min = 1u;
    if (k_max < k_min) k_max = k_min;
    if (k_init < k_min) k_init = k_min;
    if (k_init > k_max) k_init = k_max;
    if (!(ema_alpha > 0.0 && ema_alpha <= 1.0)) ema_alpha = 0.2;
    if (!(min_accept_floor >= 0.0 && min_accept_floor <= 1.0)) min_accept_floor = 0.15;
    if (step_cap < 1u) step_cap = 1u;
    if (!(t_base_us > 0.0)) t_base_us = 100.0;
    if (!(t_per_tok_us >= 0.0)) t_per_tok_us = 10.0;

    ctx->k_min = k_min;
    ctx->k_max = k_max;
    ctx->k_current = k_init;
    ctx->step_cap = step_cap;
    ctx->ema_alpha = ema_alpha;
    ctx->min_accept_floor = min_accept_floor;
    ctx->p_ema = 0.5;
    ctx->t_base_us = t_base_us;
    ctx->t_per_tok_us = t_per_tok_us;
    ctx->draft_us_ema = 0.0;
    ctx->total_rounds = 0u;
    ctx->total_proposed = 0u;
    ctx->total_accepted = 0u;
}

static inline uint32_t xeno_df_adaptive_budget_update(
    XenoAdaptiveSpecBudget *ctx,
    uint32_t proposed,
    uint32_t accepted,
    double verify_us,
    double draft_us
) {
    if (!ctx) return 1u;

    uint32_t acc_clamped = (accepted > proposed) ? proposed : accepted;
    ctx->total_rounds += 1u;
    ctx->total_proposed += (uint64_t)proposed;
    ctx->total_accepted += (uint64_t)acc_clamped;

    double alpha = ctx->ema_alpha;
    double obs_p = (proposed > 0u) ? ((double)acc_clamped / (double)proposed) : 0.0;
    if (ctx->total_rounds == 1u) {
        ctx->p_ema = obs_p;
    } else {
        ctx->p_ema = (1.0 - alpha) * ctx->p_ema + alpha * obs_p;
    }

    if (draft_us >= 0.0) {
        if (ctx->total_rounds == 1u) {
            ctx->draft_us_ema = draft_us;
        } else {
            ctx->draft_us_ema = (1.0 - alpha) * ctx->draft_us_ema + alpha * draft_us;
        }
    }

    if (verify_us > 0.0 && proposed > 0u && verify_us > ctx->t_base_us) {
        double obs_slope = (verify_us - ctx->t_base_us) / (double)proposed;
        if (obs_slope > 0.0) {
            ctx->t_per_tok_us = (1.0 - alpha) * ctx->t_per_tok_us + alpha * obs_slope;
        }
    }

    uint32_t target_k = ctx->k_min;
    if (ctx->p_ema >= ctx->min_accept_floor) {
        double best_tps = -1.0;
        double p = ctx->p_ema;
        for (uint32_t k = ctx->k_min; k <= ctx->k_max; ++k) {
            double e_tok = (p >= 0.9999)
                ? (1.0 + (double)k)
                : ((1.0 - pow(p, (double)(k + 1u))) / (1.0 - p));
            double lat = ctx->draft_us_ema + ctx->t_base_us + ctx->t_per_tok_us * (double)k;
            if (lat < 1e-6) lat = 1e-6;
            double tps = e_tok / lat;
            if (tps > best_tps) {
                best_tps = tps;
                target_k = k;
            }
        }
    }

    if (target_k > ctx->k_current) {
        uint32_t delta = target_k - ctx->k_current;
        if (delta > ctx->step_cap) delta = ctx->step_cap;
        ctx->k_current += delta;
    } else if (target_k < ctx->k_current) {
        uint32_t delta = ctx->k_current - target_k;
        if (delta > ctx->step_cap) delta = ctx->step_cap;
        ctx->k_current -= delta;
    }
    return ctx->k_current;
}

/* ============================================================================
 * Survival-Probability Early-Stop Model + q_age Relaxation + Regime Temp
 *
 * Clean-room MIT implementation providing:
 *   - XenoSurvivalStopModel / xeno_df_stop_model_init_default
 *   - xeno_df_q_age_relax        (stale EMA relaxation toward q_prior)
 *   - xeno_df_regime_draft_temp  (greedy-preserving floored draft temp)
 *   - xeno_df_survival_predict   (12-feature causal logistic survival + blend)
 *   - xeno_df_survival_choose_depth (E[tokens] / cost optimal draft depth)
 *
 * Causal 12-feature layout (bucket pos = min(step_j, XENO_DF_STOP_MAX_POS - 1)):
 *   f[0]  = logit(conf_j)      (conf_j clamped to [1e-4, 1.0 - 1e-4])
 *   f[1]  = conf_j             (clamped to [0.0, 1.0], non-finite -> 0.5)
 *   f[2]  = margin_j           (0.0 if margins == NULL, non-finite, or < 0.0)
 *   f[3]  = logit(prev_conf)   (0.0 if step_j == 0, else logit(conf[step_j-1]))
 *   f[4]  = min_conf_prefix    (min of clamped conf[0..step_j])
 *   f[5]  = mean_conf_prefix   (mean of clamped conf[0..step_j])
 *   f[6]  = logit(q_ema)       (q_ema clamped to [1e-4, 1.0 - 1e-4])
 *   f[7]  = logit(q_base)      (q_base clamped to [1e-4, 1.0 - 1e-4])
 *   f[8]  = temp_clamped       (0.0 if non-finite or <= 0.0, clamped to [0, 5])
 *   f[9]  = log1p((double)top_k)
 *   f[10] = top_p_clamped      (1.0 if non-finite, clamped to [0.0, 1.0])
 *   f[11] = (double)pos / (double)(XENO_DF_STOP_MAX_POS - 1u)
 * ========================================================================== */

#define XENO_DF_STOP_MAX_POS 5u
#define XENO_DF_STOP_N_FEAT 12u

typedef struct XenoSurvivalStopModel {
    double weights[XENO_DF_STOP_MAX_POS][XENO_DF_STOP_N_FEAT];
    double bias[XENO_DF_STOP_MAX_POS];
    double blend;
    double q_prior;
    double q_decay_tau;
    double temp_floor;
    double top_k_scale;
} XenoSurvivalStopModel;

static inline double xeno_df_stop_clamp_prob01(double p) {
    if (!isfinite(p)) return 0.5;
    if (p < 0.0) return 0.0;
    if (p > 1.0) return 1.0;
    return p;
}

static inline double xeno_df_stop_logit_clamped(double p) {
    double pc = isfinite(p) ? p : 0.5;
    if (pc < 1e-4) pc = 1e-4;
    if (pc > 1.0 - 1e-4) pc = 1.0 - 1e-4;
    return log(pc / (1.0 - pc));
}

static inline double xeno_df_stop_sigmoid_clamped(double z) {
    if (!isfinite(z)) {
        if (isnan(z)) return 0.5;
        return (z > 0.0) ? (1.0 / (1.0 + exp(-20.0))) : (1.0 / (1.0 + exp(20.0)));
    }
    if (z < -20.0) z = -20.0;
    if (z > 20.0) z = 20.0;
    return 1.0 / (1.0 + exp(-z));
}

/*
 * Initializes an uncalibrated default model with zero weights/bias and
 * blend=0.0 so survival_predict gracefully equals clamped q_base until
 * calibrated weights and non-zero blend are loaded.
 */
static inline void xeno_df_stop_model_init_default(XenoSurvivalStopModel *m) {
    if (!m) return;
    memset(m, 0, sizeof(*m));
    m->blend = 0.0;
    m->q_prior = 0.55;
    m->q_decay_tau = 16.0;
    m->temp_floor = 0.70;
    m->top_k_scale = 1.0;
}

static inline double xeno_df_q_age_relax(
    double q_ema,
    double q_prior,
    uint32_t rounds_stale,
    double tau
) {
    double qp = xeno_df_stop_clamp_prob01(q_prior);
    double qe = isfinite(q_ema) ? xeno_df_stop_clamp_prob01(q_ema) : qp;
    if (tau > 0.0 && isfinite(tau)) {
        double decay = exp(-(double)rounds_stale / tau);
        double out = qp + (qe - qp) * decay;
        if (!isfinite(out)) return qp;
        if (out < 0.0) return 0.0;
        if (out > 1.0) return 1.0;
        return out;
    }
    return qe;
}

static inline double xeno_df_regime_draft_temp(
    double req_temp,
    uint32_t top_k,
    double temp_floor,
    double top_k_scale
) {
    if (!isfinite(req_temp) || req_temp <= 0.0) return 0.0;
    double tf = (isfinite(temp_floor) && temp_floor > 0.0) ? temp_floor : 0.0;
    double sc = (isfinite(top_k_scale) && top_k_scale > 0.0) ? top_k_scale : 1.0;
    double cand = (top_k > 0u) ? (req_temp * sc) : req_temp;
    return (cand < tf) ? tf : cand;
}

static inline double xeno_df_survival_predict(
    const XenoSurvivalStopModel *m,
    uint32_t step_j,
    const double *conf,
    const double *margins,
    uint32_t n_steps,
    double q_ema,
    double q_base,
    double temp,
    uint32_t top_k,
    double top_p
) {
    double q_base_c = xeno_df_stop_clamp_prob01(q_base);
    if (!m || !conf || n_steps == 0u || step_j >= n_steps) {
        return q_base_c;
    }

    uint32_t pos = (step_j < XENO_DF_STOP_MAX_POS) ? step_j : (XENO_DF_STOP_MAX_POS - 1u);
    double conf_j = xeno_df_stop_clamp_prob01(conf[step_j]);

    double margin_j = 0.0;
    if (margins && isfinite(margins[step_j]) && margins[step_j] > 0.0) {
        margin_j = margins[step_j];
    }

    double prev_conf_logit = (step_j == 0u) ? 0.0 : xeno_df_stop_logit_clamped(conf[step_j - 1u]);

    double min_c = conf_j;
    double sum_c = 0.0;
    for (uint32_t i = 0u; i <= step_j; ++i) {
        double ci = xeno_df_stop_clamp_prob01(conf[i]);
        if (ci < min_c) min_c = ci;
        sum_c += ci;
    }
    double mean_c = sum_c / (double)(step_j + 1u);

    double temp_c = 0.0;
    if (isfinite(temp) && temp > 0.0) {
        temp_c = (temp > 5.0) ? 5.0 : temp;
    }

    double top_p_c = 1.0;
    if (isfinite(top_p)) {
        if (top_p < 0.0) top_p_c = 0.0;
        else if (top_p > 1.0) top_p_c = 1.0;
        else top_p_c = top_p;
    }

    double feat[XENO_DF_STOP_N_FEAT];
    feat[0]  = xeno_df_stop_logit_clamped(conf_j);
    feat[1]  = conf_j;
    feat[2]  = margin_j;
    feat[3]  = prev_conf_logit;
    feat[4]  = min_c;
    feat[5]  = mean_c;
    feat[6]  = xeno_df_stop_logit_clamped(q_ema);
    feat[7]  = xeno_df_stop_logit_clamped(q_base_c);
    feat[8]  = temp_c;
    feat[9]  = log1p((double)top_k);
    feat[10] = top_p_c;
    feat[11] = (double)pos / (double)(XENO_DF_STOP_MAX_POS - 1u);

    double z = isfinite(m->bias[pos]) ? m->bias[pos] : 0.0;
    for (uint32_t fi = 0u; fi < XENO_DF_STOP_N_FEAT; ++fi) {
        double w = m->weights[pos][fi];
        if (isfinite(w) && isfinite(feat[fi])) {
            z += w * feat[fi];
        }
    }

    double p_model = xeno_df_stop_sigmoid_clamped(z);
    double blend = isfinite(m->blend) ? m->blend : 0.0;
    if (blend < 0.0) blend = 0.0;
    if (blend > 1.0) blend = 1.0;

    double out = blend * p_model + (1.0 - blend) * q_base_c;
    return xeno_df_stop_clamp_prob01(out);
}

static inline uint32_t xeno_df_survival_choose_depth(
    const XenoSurvivalStopModel *m,
    const double *conf,
    const double *margins,
    uint32_t n_steps,
    double q_ema,
    double q_base,
    double temp,
    uint32_t top_k,
    double top_p,
    double base_cost_us,
    double step_cost_us,
    double *out_expected_tok
) {
    double bc = (isfinite(base_cost_us) && base_cost_us > 0.0) ? base_cost_us : 1.0;
    double sc = (isfinite(step_cost_us) && step_cost_us >= 0.0) ? step_cost_us : 0.0;

    double surv = 1.0;
    double e_tok = 1.0;
    uint32_t best_k = 0u;
    double best_e_tok = 1.0;
    double best_score = e_tok / bc;

    if (conf && n_steps > 0u) {
        for (uint32_t k = 1u; k <= n_steps; ++k) {
            double p_j = xeno_df_survival_predict(
                m, k - 1u, conf, margins, n_steps, q_ema, q_base, temp, top_k, top_p);
            surv *= p_j;
            e_tok += surv;
            double cost = bc + (double)k * sc;
            if (cost < 1e-9) cost = 1e-9;
            double score = e_tok / cost;
            if (score > best_score) {
                best_score = score;
                best_k = k;
                best_e_tok = e_tok;
            }
        }
    }

    if (out_expected_tok) {
        *out_expected_tok = best_e_tok;
    }
    return best_k;
}

/* ============================================================================
 * DICE: Draw-Informed Candidate Selection (arXiv:2611.27891v2, clean-room MIT)
 *
 * Pre-samples deterministic counter-based Gumbel draws keyed by
 * (seed, stream_id, abs_pos, token_id) so drafter and verifier share the exact
 * same perturbations across tree shapes without storing or transmitting them.
 * ========================================================================== */

static inline uint64_t xeno_df_dice_mix64(uint64_t x) {
    uint64_t z = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline uint64_t xeno_df_dice_hash64(
    uint64_t seed,
    uint64_t stream_id,
    uint64_t abs_pos,
    uint64_t token_id
) {
    uint64_t h = xeno_df_dice_mix64(seed ^ 0x9E3779B97F4A7C15ULL);
    h = xeno_df_dice_mix64(h ^ (stream_id * 0x517CC1B727220A95ULL + 0x9E3779B97F4A7C15ULL));
    h = xeno_df_dice_mix64(h ^ (abs_pos   * 0xD6E8FEB86659FD93ULL + 0xBF58476D1CE4E5B9ULL));
    h = xeno_df_dice_mix64(h ^ (token_id  * 0x94D049BB133111EBULL + 0x517CC1B727220A95ULL));
    return h;
}

/* Strict open-interval uniform in (0, 1): (2*m + 1) / 2^53. Bit-exact with XL dice_u01_f64. */
static inline double xeno_df_dice_u01(
    uint64_t seed,
    uint64_t stream_id,
    uint64_t abs_pos,
    uint64_t token_id
) {
    uint64_t h = xeno_df_dice_hash64(seed, stream_id, abs_pos, token_id);
    uint64_t m = h >> 12;
    return (double)(m * 2ULL + 1ULL) * (1.0 / 9007199254740992.0);
}

/* Standard Gumbel(0, 1) draw on stream_id=1. Guaranteed finite for all uint64 keys. */
static inline double xeno_df_dice_gumbel(
    uint64_t seed,
    uint64_t abs_pos,
    uint64_t token_id
) {
    double u = xeno_df_dice_u01(seed, 1ULL, abs_pos, token_id);
    return -log(-log(u));
}

/*
 * Scores candidate tokens using draft logits combined with synchronized Gumbel draws:
 *   score[i] = (alpha * draft_logits[i] + temp * g(seed, abs_pos, cand_tokens[i])) / sigma_eff
 * Writes numerically stable softmax probabilities to probs_out[0..n_cand-1].
 * Returns 0 on success, -1 on invalid arguments.
 */
static inline int xeno_df_dice_score_candidates(
    const float *draft_logits,
    const uint32_t *cand_tokens,
    uint32_t n_cand,
    uint64_t seed,
    uint64_t abs_pos,
    float alpha,
    float temp,
    float sigma,
    float *probs_out
) {
    if (!draft_logits || !cand_tokens || !probs_out || n_cand == 0u) {
        return -1;
    }
    if (!isfinite(alpha) || !isfinite(temp) || !isfinite(sigma) ||
        temp < 0.0f || sigma < 0.0f) {
        return -1;
    }

    double stack_sc[128];
    double *scores = stack_sc;
    int heap_alloc = 0;
    if (n_cand > 128u) {
        size_t nc = (size_t)n_cand;
        if (nc > SIZE_MAX / sizeof(double)) return -1;
        scores = (double *)malloc(nc * sizeof(double));
        if (!scores) return -1;
        heap_alloc = 1;
    }

    double sig_eff = (double)sigma;
    if (sig_eff < 1e-6) sig_eff = 1e-6;
    double t_eff = (temp > 0.0f) ? (double)temp : 0.0;
    double max_sc = -INFINITY;

    for (uint32_t i = 0u; i < n_cand; ++i) {
        double g = (t_eff > 0.0) ? xeno_df_dice_gumbel(seed, abs_pos, (uint64_t)cand_tokens[i]) : 0.0;
        double dl = (double)draft_logits[i];
        double sc;
        if (isnan(dl)) {
            sc = -INFINITY;
        } else if (isinf(dl)) {
            if ((double)alpha == 0.0) {
                sc = (t_eff > 0.0) ? (t_eff * g / sig_eff) : 0.0;
            } else {
                sc = ((dl > 0.0) == (alpha > 0.0f)) ? INFINITY : -INFINITY;
            }
        } else {
            sc = ((double)alpha * dl + ((t_eff > 0.0) ? (t_eff * g) : 0.0)) / sig_eff;
        }
        scores[i] = sc;
        if (i == 0u || sc > max_sc) {
            max_sc = sc;
        }
    }

    double denom = 0.0;
    if (isinf(max_sc) && max_sc > 0.0) {
        for (uint32_t i = 0u; i < n_cand; ++i) {
            double w = (isinf(scores[i]) && scores[i] > 0.0) ? 1.0 : 0.0;
            scores[i] = w;
            denom += w;
        }
    } else if (!isfinite(max_sc)) {
        for (uint32_t i = 0u; i < n_cand; ++i) scores[i] = 0.0;
    } else {
        for (uint32_t i = 0u; i < n_cand; ++i) {
            double w = exp(scores[i] - max_sc);
            scores[i] = w;
            denom += w;
        }
    }

    double inv_denom = (isfinite(denom) && denom > 0.0) ? (1.0 / denom) : 0.0;
    for (uint32_t i = 0u; i < n_cand; ++i) {
        probs_out[i] = (float)(scores[i] * inv_denom);
    }

    if (heap_alloc) free(scores);
    return 0;
}

/*
 * Exact same-draw Gumbel-Max tree verifier (DICE Appendix E).
 * At each node cur (logical output position base_pos + tree->depth[cur]), computes:
 *   want = argmax_v (target_logits[cur, v] / temp + xeno_df_dice_gumbel(seed, pos, v))
 * (or greedy argmax when temp == 0.0f; tie-break smallest token id v).
 * Output sequence is 100% identical to autoregressive Gumbel-Max decoding under
 * (seed, base_pos) regardless of draft tree topology.
 * Returns emitted token count (>= 1), or 0 on invalid arguments.
 */
static inline uint32_t xeno_df_verify_dice_gumbel(
    const XenoDFTree *tree,
    const float *target_logits,
    uint32_t vocab_size,
    float temp,
    uint64_t seed,
    uint64_t base_pos,
    uint32_t *out_tokens,
    uint32_t *out_node_path
) {
    if (!tree || !target_logits || !out_tokens ||
        vocab_size == 0u || tree->n_nodes == 0u || tree->n_nodes > XENO_DF_MAX_NODES ||
        !isfinite(temp) || temp < 0.0f) {
        return 0u;
    }
    {
        size_t vs = (size_t)vocab_size;
        size_t nn = (size_t)tree->n_nodes;
        if (vs > SIZE_MAX / sizeof(float) || nn > SIZE_MAX / (vs * sizeof(float))) {
            return 0u;
        }
    }
    if (tree->parent[0] != -1 || (uint64_t)tree->depth[0] > UINT64_MAX - base_pos) {
        return 0u;
    }
    for (uint32_t c = 1u; c < tree->n_nodes; ++c) {
        if (tree->parent[c] < 0 || tree->parent[c] >= (int32_t)c ||
            (uint64_t)tree->depth[c] > UINT64_MAX - base_pos) {
            return 0u;
        }
    }

    uint32_t cur = 0u;
    uint32_t n_emitted = 0u;
    if (out_node_path) {
        out_node_path[0] = 0u;
    }

    for (;;) {
        const float *row = target_logits + (size_t)cur * (size_t)vocab_size;
        uint64_t pos = base_pos + (uint64_t)tree->depth[cur];
        uint32_t want = 0u;
        double best_sc = -INFINITY;
        int has_best = 0;

        for (uint32_t v = 0u; v < vocab_size; ++v) {
            double lv = (double)row[v];
            double sc;
            if (isnan(lv)) {
                sc = -INFINITY;
            } else if (isinf(lv)) {
                sc = (lv > 0.0) ? INFINITY : -INFINITY;
            } else if (temp > 0.0f) {
                double scaled = lv / (double)temp;
                if (!isfinite(scaled)) {
                    sc = (scaled > 0.0) ? INFINITY : -INFINITY;
                } else {
                    sc = scaled + xeno_df_dice_gumbel(seed, pos, (uint64_t)v);
                }
            } else {
                sc = lv;
            }
            if (!has_best || sc > best_sc) {
                best_sc = sc;
                want = v;
                has_best = 1;
            }
        }

        int32_t match = -1;
        float best_q = -1.0f;
        for (uint32_t c = cur + 1u; c < tree->n_nodes; ++c) {
            if (tree->parent[c] == (int32_t)cur && tree->token_id[c] == want) {
                if (match < 0 || tree->draft_prob[c] > best_q) {
                    match = (int32_t)c;
                    best_q = tree->draft_prob[c];
                }
            }
        }

        if (match >= 0) {
            out_tokens[n_emitted++] = want;
            cur = (uint32_t)match;
            if (out_node_path) {
                out_node_path[n_emitted] = cur;
            }
        } else {
            out_tokens[n_emitted++] = want;
            break;
        }
    }
    return n_emitted;
}

#if defined(__cplusplus)
}
#endif

#endif /* XENO_DFLASH_TREE_H */
