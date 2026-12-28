#ifndef XENO_XPV4_SCALE_H
#define XENO_XPV4_SCALE_H

#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#  ifdef XENO_BUILDING_DLL
#    define XPV4S_API __declspec(dllexport)
#  else
#    define XPV4S_API
#  endif
#else
#  define XPV4S_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * XENO Unprecedented Scale Extensions (from papers/pdf/):
 *   1. XENO-100M-BITBUCKET : 64-bit bipolar codes (8 B/vec) + Bitmask ∩ Weighted
 *                            Hamming dual bounds + 8-byte L1 LUT + MSD Radix Sort
 *   2. XENO-GIGA-1B        : 1-byte IVF-VQ residual lattice + 256-bit presence mask
 *                            + O(256)-exp exact Histogram Softmax
 *   3. XENO-TRILLION-40Q   : Two-halves Kronecker bilinear dual bounds (Macro 4096 ->
 *                            Super-Page 256 -> Chunk 16) for exact 32Q-40Q spin glasses
 *   4. Per-Head KV Rank    : TOP10 E1+E9 effective-rank spectral profiler + adaptive bit budget
 * ============================================================================ */

/* --------------------------------------------------------------------------
 * 1. XENO-100M-BITBUCKET (64D Bipolar Exact Continuous-Query Engine)
 * -------------------------------------------------------------------------- */
typedef struct xeno_bitbucket xeno_bitbucket_t;

typedef struct {
    uint64_t best_idx;
    double   max_score;
    double   log_z;
    uint64_t chunks_opened;
    uint64_t chunks_total;
    uint64_t sp_opened;
    uint64_t sp_total;
} xeno_bb_result_t;

/* Build 64-bit bipolar index over codes[n] (or NULL + float keys[n*64] to binarize
 * & in-place MSD radix sort if sort_msd != 0). perm_out[n] records permutation if non-NULL. */
XPV4S_API xeno_bitbucket_t *xeno_bb_create(
    const uint64_t *codes,
    uint64_t n,
    int sort_msd,
    uint64_t *perm_out);

XPV4S_API void xeno_bb_destroy(xeno_bitbucket_t *bb);
XPV4S_API size_t xeno_bb_memory_bytes(const xeno_bitbucket_t *bb);

/* Precompute 8-byte L1 LUT (8 * 256 floats = 8 KiB) + query sign mask & sorted |Q|. */
XPV4S_API void xeno_bb_query_thermo(
    const xeno_bitbucket_t *bb,
    const float Q[64],
    double beta,
    double delta_cut,
    xeno_bb_result_t *out_res);

/* Expose exact Bitmask & Weighted-Hamming dual bounds for adversarial testing. */
XPV4S_API void xeno_bb_chunk_bounds(
    const xeno_bitbucket_t *bb,
    uint64_t chunk_id,
    const float Q[64],
    double *out_ub_bitmask,
    double *out_ub_hamming);

/* Entropy certificate comparing chunk free-bit count against MSD-sorted uniform floor. */
typedef struct {
    double avg_free_bits_sp;
    double avg_free_bits_chunk;
    double delta_h_bits;
    int    recommend_bb;
} xeno_bb_entropy_cert_t;

XPV4S_API void xeno_bb_entropy_certificate(
    const xeno_bitbucket_t *bb,
    xeno_bb_entropy_cert_t *out_cert);

/* Auto-dispatches to xeno_bb_query_thermo when clustered, or exact 2-pass flat scan when uniform. */
XPV4S_API void xeno_bb_query_thermo_auto(
    const xeno_bitbucket_t *bb,
    const float Q[64],
    double beta,
    double delta_cut,
    xeno_bb_result_t *out_res,
    int *used_bb_out);

/* --------------------------------------------------------------------------
 * 2. XENO-GIGA-1B (1-Byte Residual Lattice + 256-Bit Presence Mask + Histogram Softmax)
 * -------------------------------------------------------------------------- */
typedef struct xeno_giga_ivf xeno_giga_ivf_t;

typedef struct {
    uint64_t best_bucket;
    uint8_t  best_code;
    double   max_score;
    double   log_z;
    uint64_t buckets_opened;
    uint64_t buckets_total;
    uint64_t exp_evals_saved;
} xeno_giga_result_t;

/* Create 1-byte/vec residual IVF lattice:
 *   centroids[n_buckets * dim], bucket_sizes[n_buckets], codes_packed[sum(bucket_sizes)] (1 B each),
 *   residual_codebook[256 * dim] (256 shared residuals). */
XPV4S_API xeno_giga_ivf_t *xeno_giga_create(
    const float *centroids,
    uint32_t n_buckets,
    const uint32_t *bucket_sizes,
    const uint8_t *codes_packed,
    const float *residual_codebook,
    int dim);

XPV4S_API void xeno_giga_destroy(xeno_giga_ivf_t *g);
XPV4S_API size_t xeno_giga_code_bytes(const xeno_giga_ivf_t *g);

/* Exact O1 argmax (via 256-bit presence mask _tzcnt/ctzll) + O2 Histogram Softmax (<=256 exp/bucket). */
XPV4S_API void xeno_giga_query_thermo(
    const xeno_giga_ivf_t *g,
    const float *Q,
    double beta,
    double delta_cut,
    xeno_giga_result_t *out_res);

/* Entropy certificate measuring residual code density per non-empty bucket. */
typedef struct {
    double avg_support_log2;
    double avg_density;
    int    recommend_histogram;
} xeno_giga_entropy_cert_t;

XPV4S_API void xeno_giga_entropy_certificate(
    const xeno_giga_ivf_t *g,
    xeno_giga_entropy_cert_t *out_cert);

/* Auto-dispatches to 256-bin histogram when avg_density >= 2.0, else direct scan over surviving buckets. */
XPV4S_API void xeno_giga_query_thermo_auto(
    const xeno_giga_ivf_t *g,
    const float *Q,
    double beta,
    double delta_cut,
    xeno_giga_result_t *out_res,
    int *used_histogram_out);

/* --------------------------------------------------------------------------
 * 3. XENO-TRILLION-40Q (Kronecker Bounded-Cut Dual-Bound Spin Glass Solver)
 * -------------------------------------------------------------------------- */
typedef struct {
    double   min_energy;
    uint64_t best_spins_mask; /* bit i = 1 iff sigma_i = +1, else -1 */
    double   log_z;           /* ln sum_{a,b} exp(-beta * E(a,b)) inside the Gibbs window */
    double   logz_err_bound;  /* rigorous upper bound |logZ_true - log_z| (truncated Boltzmann tail) */
    double   omega_eff;       /* effective state degeneracy exp(S) */
    uint64_t chunk_pairs_eval;
    uint64_t chunk_pairs_total;
    uint64_t macro_pairs_pruned;
} xeno_kronecker_res_t;

/* Exact ground-state & partition solver for spins partitioned into Half A [0, nA) and
 * Half B [nA, nA + nB) with bounded cross-cut edges (nA <= 20, nB <= 20, d_cut <= 32).
 * Finds exact min E(a,b) (pass 0 pruning certified) and Gibbs log Z(-beta * E(a,b)).
 * logZ is accumulated only inside the window Et <= E_best + delta_cut/beta, so the Boltzmann
 * tail outside the window is truncated: log_z carries the published bound logz_err_bound
 * (rigorous upper bound of |logZ_true - log_z|). Full Gibbs without pruning/window truncation:
 * delta_cut = DBL_MAX opens every pair (logz_err_bound = 0). */
XPV4S_API int xeno_kronecker_ising_solve(
    int nA,
    int nB,
    const float *h,
    int n_edges,
    const int *edge_u,
    const int *edge_v,
    const float *edge_J,
    double beta,
    double delta_cut,
    xeno_kronecker_res_t *out_res);

/* --------------------------------------------------------------------------
 * 4. TOP10 E9+E1 Synergy: Per-Head KV Effective-Rank & Adaptive Bit Profiler
 * -------------------------------------------------------------------------- */
typedef struct {
    double effective_rank; /* Participation ratio (sum lambda)^2 / sum(lambda^2) in [1, D] */
    double entropy_bits;   /* Optimal Gaussian rate-distortion bits at given distortion target */
    int    recommended_bits; /* 4 for low-rank, 8 for medium/high-rank */
} xeno_kv_rank_info_t;

/* Compute exact spectral effective rank of K_head[n_tokens * dim] via Jacobi SVD on Gram cov. */
XPV4S_API int xeno_kv_profile_head_rank(
    const float *K_head,
    int n_tokens,
    int dim,
    double target_mse_per_coord,
    xeno_kv_rank_info_t *out_info);

#ifdef __cplusplus
}
#endif

#endif /* XENO_XPV4_SCALE_H */
