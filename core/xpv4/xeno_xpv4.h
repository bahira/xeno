#ifndef XENO_XPV4_H
#define XENO_XPV4_H

#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#  ifdef XENO_BUILDING_DLL
#    define XPV4_API __declspec(dllexport)
#  else
#    define XPV4_API
#  endif
#else
#  define XPV4_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * XPv4 — Sub-Millisecond Exact 1M-Token Vector Retrieval & Algebraic Engine
 * Implements XENO-PHOTON Master Codex v8.0 (Theorems 1-5, Parts I-IV):
 *   - Outward-rounded dual bounds: min(UB_box, UB_ball) guarded by eta=1+1e-6
 *   - 3-tier hierarchy: L3 Super-Pages (256), L2 Chunks (16), L0 INT8 / INT4
 *   - 4-level pruning + 1-pass Thermodynamic Oracle (logZ, F, <E>, S)
 *   - Zero-rebuild liftings: FGT 63D, Veronese-Plucker 10D, Dinkelbach ROCS &
 *     Sharpe, Dual XENO-OMP, XENO-SORT, Hestenes Jacobi SVD / Adjoint Plato's
 *     Key, Exact Meet-in-the-Middle QUBO (20+K), XENO-LOOP-CG
 * ============================================================================ */

#define XPV4_CHUNK_SIZE      16
#define XPV4_SUPERPAGE_SIZE  256
#define XPV4_CHUNKS_PER_SP   16
#define XPV4_MAX_DIM         516
#define XPV4_ETA_CPU         1.000001f

typedef struct xpv4_index xpv4_index_t;

typedef struct {
    int    argmax;            /* Exact argmax token index in [0, n_tokens) */
    float  max_score;         /* Exact max raw/scaled score (beta * <Q,K>/sqrt(D) or unscaled) */
    double log_z;             /* log(sum_t exp(s_t)) */
    double free_energy;       /* F(beta) = -(1/beta) * log_z */
    double mean_energy;       /* <E>_beta = sum p_t * (-s_t / beta) */
    double entropy;           /* S(beta) = beta * (<E>_beta - F(beta)) */
    int    chunks_opened;     /* Number of L0 chunks unpacked */
    int    superpages_opened; /* Number of L3 super-pages entered */
    int    superpages_skipped;/* Number of L3 super-pages zero-skipped (< m_best - 21) */
} xpv4_thermo_t;

/* --------------------------------------------------------------------------
 * Core 3-Tier Index API (compatible with test_libxpv4_real.py + extended)
 * -------------------------------------------------------------------------- */

/* Create an XPv4 index for dim=64 (ABI-compatible with legacy libxpv4.dll).
 * use_int4: 0 = INT8 Tier-0, 1 = INT4 Tier-0. */
XPV4_API xpv4_index_t *xpv4_init(const float *K, const float *V, int n_tokens, int use_int4);

/* Create an XPv4 index for arbitrary dimension dim in [1, 516] (e.g. 10, 32, 64, 128).
 * V may be NULL for key-only retrieval / optimization (argmax, QUBO, ROCS, Sharpe, OMP). */
XPV4_API xpv4_index_t *xpv4_create(const float *K, const float *V, int n_tokens, int dim, int use_int4);

XPV4_API void xpv4_destroy(xpv4_index_t *idx);
XPV4_API int  xpv4_dim(void);                    /* Legacy libxpv4 ABI: returns 64 */
XPV4_API int  xpv4_index_dim(const xpv4_index_t *idx);
XPV4_API int  xpv4_num_tokens(const xpv4_index_t *idx);
XPV4_API size_t xpv4_memory_bytes(const xpv4_index_t *idx);

/* Legacy ABI-compatible query (D=64, scaled by 1/sqrt(D), delta_cut=5.0). */
XPV4_API void xpv4_query(
    const xpv4_index_t *idx,
    const float *Q,
    float beta,
    float *out_v,
    float *out_max,
    int *out_argmax,
    int *out_chunks_opened);

/* Legacy ABI-compatible batched query (matches real-kv-validation/test_xpv4_batch.py). */
XPV4_API void xpv4_query_batch(
    const xpv4_index_t *idx,
    int B,
    const float *Q_batch,
    float beta,
    float *out_v_batch,
    float *out_max_batch,
    int *out_argmax_batch,
    int *out_chunks_opened_batch);

/* Full 4-level query with Thermodynamic Oracle.
 *   scale_inv_sqrt_d: if 1, scores are beta * <Q, K_t> / sqrt(D); if 0, beta * <Q, K_t>.
 *   delta_cut: L2/L0 threshold (default 5.0f; pass <= 0.0f for strict argmax branch-and-bound).
 *   K_raw_opt: optional FP32 K pointer [n_tokens * dim] for exact FP32 L0 tie-breaking
 *              on surviving chunks (NULL uses Tier-0 INT8/INT4).
 *   V_raw_opt: optional FP32 V pointer [n_tokens * dim] (NULL uses Tier-0 INT8/INT4 V). */
XPV4_API void xpv4_query_thermo(
    const xpv4_index_t *idx,
    const float *Q,
    float beta,
    int scale_inv_sqrt_d,
    float delta_cut,
    const float *K_raw_opt,
    const float *V_raw_opt,
    float *out_v,
    xpv4_thermo_t *out_thermo);

/* Exact Branch-and-Bound Argmax (returns exact max <Q, K_t> * scale, pruning any
 * Super-Page or Chunk with UB < max(m_best, score_floor)).
 * If K_raw_opt != NULL, surviving L0 chunks are scored in exact FP32 (0 quantization error). */
XPV4_API void xpv4_argmax_exact(
    const xpv4_index_t *idx,
    const float *Q,
    int scale_inv_sqrt_d,
    float score_floor,
    const float *K_raw_opt,
    int *out_argmax,
    float *out_max,
    int *out_chunks_opened);

/* Batched multi-query execution with Thermodynamic Oracle (Shared-KV parallel across B queries). */
XPV4_API void xpv4_query_batch_thermo(
    const xpv4_index_t *idx,
    const float *Q_batch,
    int B,
    float beta,
    int scale_inv_sqrt_d,
    float delta_cut,
    const float *K_raw_opt,
    const float *V_raw_opt,
    float *out_v_batch,
    xpv4_thermo_t *out_thermo_batch);

/* Expose per-block dual bounds for unit verification & adversarial auditing. */
XPV4_API void xpv4_chunk_bounds(
    const xpv4_index_t *idx,
    int chunk_id,
    const float *Q,
    int scale_inv_sqrt_d,
    float *out_ub_box,
    float *out_ub_ball);

/* --------------------------------------------------------------------------
 * Silicon Primitives: 15-bit __dp4a Decomposition & IEEE-754 Ordered Bijection
 * -------------------------------------------------------------------------- */

/* Exact 15-bit decomposition (Codex §2.2): q in [-16256, 16256] -> q_hi in [-127,127], q_lo in [0,127]. */
XPV4_API int32_t xpv4_dp4a_15bit_dot(const int16_t *q15, const int8_t *k8, int dim);

/* Monotone bijection float <-> uint32_t for lock-free atomicMax (Codex §2.2). */
XPV4_API uint32_t xpv4_float_to_ordered_u32(float f);
XPV4_API float    xpv4_ordered_u32_to_float(uint32_t u);

/* --------------------------------------------------------------------------
 * Part III — Zero-Rebuild Algebraic Liftings & Solvers
 * -------------------------------------------------------------------------- */

/* 3.1 Veronese-Plucker 10D Ray-Tracing Lift:
 * <Q_lift, K_lift(p)> = beta*||o_perp||^2 - beta*dist^2(p, line(o,d)) - gamma*<p,d>. */
XPV4_API void xpv4_veronese_key(float x, float y, float z, float out10[10]);
XPV4_API void xpv4_veronese_query(
    const float o[3], const float d_unit[3], float beta, float gamma, float out10[10]);

/* 3.1 Fast Gauss Transform (FGT): lift X[n * d_in] -> K_lift[n * (d_in + 1)] with
 * K_t = [x_t, -0.5 * ||x_t||_2^2], and evaluate ln(sum_t exp(-0.5*beta*||q - x_t||^2)). */
XPV4_API void xpv4_fgt_lift_keys(const float *X, int n, int d_in, float *K_lift_out);
XPV4_API double xpv4_fgt_query_logkde(
    const xpv4_index_t *idx,
    const float *K_lift_raw,
    const float *q,
    int d_in,
    float beta,
    float delta_cut,
    int *out_chunks_opened);

/* 3.1 XENO-SORT: 20 Rademacher hyperplanes -> Gray code -> 2-pass 10-bit Radix Sort O(N).
 * Writes sorted token permutation into perm_out[n]. */
XPV4_API void xpv4_simhash_gray_sort(
    const float *K, int n, int dim, uint32_t seed, int *perm_out);

/* 3.2 Exact Meet-in-the-Middle QUBO Solver (n_in <= 20, n_out <= 12):
 * Minimizes E(sigma) = sum_i h_i sigma_i + sum_e J_e sigma_{u_e} sigma_{v_e},
 * with sigma_i in {-1, +1}, n_total = n_in + n_out.
 * Edges are arrays (u[e], v[e], J[e]) of length n_edges. */
typedef struct {
    double best_energy;
    uint64_t best_spins_mask; /* bit i = 1 iff sigma_i = +1, else -1 */
    int64_t chunks_opened;
    int64_t outer_pruned;
} xpv4_qubo_result_t;

XPV4_API int xpv4_qubo_solve(
    int n_in,
    int n_out,
    const float *h,
    int n_edges,
    const int *edge_u,
    const int *edge_v,
    const float *edge_J,
    xpv4_qubo_result_t *out_res);

/* 3.3 Dinkelbach Fractional Retrieval — XENO-ROCS (Continuous 3D Tanimoto):
 * K_lift has shape [n, d_in+1] with K_lift[t] = [K_t[0..d_in-1], -||K_t||_2^2]. */
XPV4_API int xpv4_rocs_query(
    const xpv4_index_t *idx,
    const float *K_lift_raw,
    const float *q,
    int d_in,
    int max_iters,
    int *out_best_idx,
    float *out_best_rocs,
    int *out_iters,
    int *out_total_chunks);

/* 3.3 Dinkelbach Fractional Retrieval — XENO-SHARPE (Constrained Portfolio):
 * K_lift has shape [n, d_in+1] with K_lift[t] = [w_t[0..d_in-1], -sigma_t]. */
XPV4_API int xpv4_sharpe_query(
    const xpv4_index_t *idx,
    const float *K_lift_raw,
    const float *mu,
    int d_in,
    float rf,
    int max_iters,
    int *out_best_idx,
    float *out_best_sharpe,
    int *out_iters,
    int *out_total_chunks);

/* 3.4 XENO-OMP — Dual Absolute-Value Orthogonal Matching Pursuit (UB_{|.|}):
 * Recovers k_sparse atoms maximizing |<r, K_t>| with Modified Gram-Schmidt. */
XPV4_API int xpv4_omp_solve(
    const xpv4_index_t *idx,
    const float *K_raw,
    const float *signal,
    int k_sparse,
    int *out_indices,
    float *out_coefs,
    float *out_residual_norm,
    int *out_total_chunks);

/* --------------------------------------------------------------------------
 * Part IV — Hestenes Jacobi SVD, Adjoint Plato's Key & XENO-LOOP-CG
 * -------------------------------------------------------------------------- */

/* Pure C99 one-sided Hestenes Jacobi SVD of A[m x n] (m >= n): A = U * diag(S) * V^T.
 * U_out[m x n], S_out[n], V_out[n x n] (row-major). Returns 0 on success. */
XPV4_API int xpv4_jacobi_svd_f64(
    const double *A, int m, int n, int max_sweeps,
    double *U_out, double *S_out, double *V_out);

/* Orthogonal Procrustes fit (Adjoint Plato's Key):
 * Given centered anchors X_A[M x dA] and Y_B[M x dB] (dA <= dB or dB <= dA):
 * Fits R_AB[dB x dA] orthonormal (R^T R = I when dB >= dA) and scale s_AB = E[||Yc||]/E[||Xc||]. */
XPV4_API int xpv4_procrustes_fit(
    const float *X_A, const float *Y_B, int M, int dA, int dB,
    float *mu_A_out, float *mu_B_out, float *R_AB_out, float *s_AB_out);

/* Query-side Adjoint transform: Q_A_out = R_AB^T * Q_B (0 KV rebuild!). */
XPV4_API void xpv4_plato_query_adjoint(
    const float *R_AB, int dB, int dA, const float *Q_B, float *Q_A_out);

/* XENO-LOOP-CG (Mesa-Optimization In-Context):
 * Pass 1 extracts active neighborhood via XPv4 (FGT-lifted K_lift[n, d_in+1]);
 * Passes 2..n_cg_iters solve ridge-regularized weighted local linear regression via CG. */
XPV4_API int xpv4_loop_cg_solve(
    const xpv4_index_t *idx,
    const float *K_lift_raw,
    const float *y_vals,
    const float *x_query,
    int d_in,
    float beta,
    float delta_cut,
    float ridge_lambda,
    int n_cg_iters,
    float *out_nw_pred,
    float *out_cg_pred,
    int *out_chunks_opened);

/* --------------------------------------------------------------------------
 * Part V — Papers PDF Mathematical Jewels (TOP10 E1 Causal lnZ, Heston-Cov,
 *          Ricci-Dimension LID, Adaptive-Cutoff DP-Oracle)
 * -------------------------------------------------------------------------- */

/* Causal prefix XPv4 query restricting tokens to t in [0, max_token_idx] (closes TOP10 E1 gap). */
XPV4_API void xpv4_query_causal(
    const xpv4_index_t *idx,
    const float *Q,
    int max_token_idx,
    float beta,
    int scale_inv_sqrt_d,
    float delta_cut,
    const float *K_raw_opt,
    const float *V_raw_opt,
    float *out_v,
    xpv4_thermo_t *out_thermo);

/* Exact logsumexp partition merge across disjoint token windows (prefix A + local window B). */
XPV4_API void xpv4_softmax_merge(
    int dim,
    const float *v_a, double log_z_a,
    const float *v_b, double log_z_b,
    float *out_v, double *out_log_z);

/* XENO-HESTON-COV: Single-pass expectation E_beta[V] + exact query sensitivity
 * grad_Q (E_beta[V[v_col]]) = scale * beta * Cov_beta(K, V[v_col]). */
XPV4_API int xpv4_cov_grad_f64(
    const xpv4_index_t *idx,
    const float *Q,
    float beta,
    int scale_inv_sqrt_d,
    float delta_cut,
    const float *K_raw_opt,
    const float *V_raw_opt,
    int v_col,
    double *out_ev_col,
    double *out_grad_q,
    int *out_chunks_opened);

/* XENO-RICCI-DIMENSION: Dual-scale Local Intrinsic Dimension d_hat(x) =
 * (ln Z(sigma2) - ln Z(sigma1)) / ln(sigma2 / sigma1) + OOD log-density flag.
 * idx must be an FGT-lifted index built with xpv4_fgt_lift_keys (dim = d_in + 1). */
XPV4_API int xpv4_ricci_lid_f64(
    const xpv4_index_t *idx,
    const float *K_lift_raw,
    const float *x,
    int d_in,
    double sigma1,
    double sigma2,
    double *out_lid,
    double *out_log_z1,
    double *out_log_z2);

/* XENO-DP-ORACLE: Privacy-bounded Exponential Mechanism categorical sampler over
 * calibrated cutoff delta_cut = eps + ln(N / delta) with beta = eps / (2 * delta_u). */
XPV4_API int xpv4_dp_sample(
    const xpv4_index_t *idx,
    const float *Q,
    int scale_inv_sqrt_d,
    double eps,
    double delta,
    double delta_u,
    uint64_t rng_seed,
    const float *K_raw_opt,
    int *out_sampled_idx,
    double *out_delta_cut_used,
    int *out_chunks_opened);

/* Standalone exact integer XPv4 inner-product & box-bound primitives
 * (identical integer sums across AVX-512VNNI, AVX-512BW, AVX2, and scalar). */
XPV4_API int32_t xpv4_dot_i16_i8(
    const int16_t *q16,
    const int8_t *k8,
    int dim);

XPV4_API int32_t xpv4_box_dot_i16_i8(
    const int16_t *q16,
    const int8_t *L_q,
    const int8_t *U_q,
    int dim);

#ifdef __cplusplus
}
#endif

#endif /* XENO_XPV4_H */
