#ifndef XENO_ALGEBRAIC_JEWELS_H
#define XENO_ALGEBRAIC_JEWELS_H

/* ============================================================================
 * core/xeno_algebraic_jewels.h — Verified Algebraic Jewels (2026-12-28)
 *
 * Pure C99 header-only library implementing the three missing certified
 * algorithms identified in docs/XENO_XPV4_AUDIT_ET_OPPORTUNITES_2026-12-28.md:
 *
 *   1. Sign-safe outward slack & interval box |<q, k>| lower bound.
 *   2. Certified Multi-Organ Quadratic-Penalty Dinkelbach Branch-and-Bound
 *      (XENO-ACOUSTIC-SURGERY + closed-form 2x2 Gram SVD spectral-disk bound
 *       + interval box LB intersection, zero index rebuild).
 *   3. SU(2) / SU(4) Discrete-Center (Z_2 / Z_4) Gate Synthesis:
 *        - Single Tr(U) SU(2) conjugacy invariant (Chebyshev identity for m>=2)
 *        - Non-commutative SU(4) Meet-in-the-Middle operator-norm B&B
 *          ||U_A U_B - mu_A mu_B||_F <= R_A + R_B (0 false negatives)
 *        - Proven O(eps^6) Z_4 phase-gap vs continuous U(1) (Tr(H) = 0)
 *        - Zero-rebuild Dinkelbach T-count Pareto optimization
 * ============================================================================ */

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * 1. Sign-Safe Outward Rounding & Interval Box Lower Bound
 * ============================================================================ */

static inline double xeno_up_signsafe(double x, double eta_rel, double delta_abs) {
    return x + eta_rel * fabs(x) + delta_abs;
}

static inline double xeno_down_signsafe(double x, double eta_rel, double delta_abs) {
    return x - eta_rel * fabs(x) - delta_abs;
}

/* Guaranteed lower bound on |<q, k>| over k in [L, U] via interval arithmetic. */
static inline double xeno_box_abs_lb(
    const float *q, const float *L, const float *U, int dim
) {
    double lo = 0.0, hi = 0.0;
    for (int d = 0; d < dim; d++) {
        double a = (double)q[d] * (double)L[d];
        double b = (double)q[d] * (double)U[d];
        lo += (a < b) ? a : b;
        hi += (a > b) ? a : b;
    }
    if (lo > 0.0) return lo;
    if (hi < 0.0) return -hi;
    return 0.0;
}

/* Guaranteed upper bound on <q, k> over k in [L, U]. */
static inline double xeno_box_dot_ub(
    const float *q, const float *L, const float *U, int dim
) {
    double ub = 0.0;
    for (int d = 0; d < dim; d++) {
        double a = (double)q[d] * (double)L[d];
        double b = (double)q[d] * (double)U[d];
        ub += (a > b) ? a : b;
    }
    return ub;
}

/* Exact closed-form largest singular value sigma_max of 2 x D matrix [qr; qi]
 * via 2 x 2 Gram matrix G = [a, b; b, d] in O(D) + 5 FLOPs (no SVD library needed). */
static inline double xeno_mat2_sigma_max(const float *qr, const float *qi, int dim) {
    double a = 0.0, b = 0.0, d = 0.0;
    for (int i = 0; i < dim; i++) {
        double r = (double)qr[i];
        double im = qi ? (double)qi[i] : 0.0;
        a += r * r;
        b += r * im;
        d += im * im;
    }
    double diff = a - d;
    double disc = sqrt(diff * diff + 4.0 * b * b);
    double lam_max = 0.5 * (a + d + disc);
    return (lam_max > 0.0) ? sqrt(lam_max) : 0.0;
}

/* ============================================================================
 * 2. Certified Multi-Organ Quadratic-Penalty Dinkelbach Branch-and-Bound
 *
 * Solves EXACTLY (zero false negatives, zero rebuild):
 *   argmax_{t in [0, n)}  (<Q_A, K_t> + c_num) / (sum_m (|<Q_r[m], K_t>|^2 + |<Q_i[m], K_t>|^2) + c_den)
 * with c_den > 0 and arbitrary query/organ vectors at runtime.
 * ============================================================================ */

typedef enum {
    XENO_QUAD_LB_SEP_BALL = 0,  /* Paper bound: max(0,|mu.qr|-|qr|R)^2 + max(0,|mu.qi|-|qi|R)^2 */
    XENO_QUAD_LB_DISK_SVD = 1,  /* Spectral disk: max(0, ||M mu||_2 - sigma_max(M) R)^2 */
    XENO_QUAD_LB_COMBINED = 2   /* max(DISK_SVD, box_lb(qr)^2 + box_lb(qi)^2) */
} xeno_quad_lb_mode_t;

typedef struct {
    int    n;
    int    dim;
    int    block_sz;
    int    n_blocks;
    float *keys;     /* [n * dim], owned copy */
    float *blk_L;    /* [n_blocks * dim] */
    float *blk_U;    /* [n_blocks * dim] */
    float *blk_mu;   /* [n_blocks * dim] */
    double *blk_R;   /* [n_blocks], outward-rounded exact max ||K_t - mu||_2 */
} xeno_quad_index_t;

typedef struct {
    int      best_idx;
    double   best_ratio;
    double   best_num;
    double   best_den;
    int      iters;
    uint64_t blocks_opened;
    uint64_t blocks_total;
} xeno_quad_result_t;

static inline int xeno_quad_index_build(
    xeno_quad_index_t *idx, const float *keys, int n, int dim, int block_sz
) {
    if (!idx || !keys || n <= 0 || dim <= 0 || block_sz <= 0) return -1;
    memset(idx, 0, sizeof(*idx));
    int nb = (n + block_sz - 1) / block_sz;
    idx->n = n;
    idx->dim = dim;
    idx->block_sz = block_sz;
    idx->n_blocks = nb;
    idx->keys   = (float *)malloc((size_t)n * (size_t)dim * sizeof(float));
    idx->blk_L  = (float *)malloc((size_t)nb * (size_t)dim * sizeof(float));
    idx->blk_U  = (float *)malloc((size_t)nb * (size_t)dim * sizeof(float));
    idx->blk_mu = (float *)malloc((size_t)nb * (size_t)dim * sizeof(float));
    idx->blk_R  = (double *)malloc((size_t)nb * sizeof(double));
    if (!idx->keys || !idx->blk_L || !idx->blk_U || !idx->blk_mu || !idx->blk_R) {
        free(idx->keys); free(idx->blk_L); free(idx->blk_U);
        free(idx->blk_mu); free(idx->blk_R);
        memset(idx, 0, sizeof(*idx));
        return -1;
    }
    memcpy(idx->keys, keys, (size_t)n * (size_t)dim * sizeof(float));

    for (int b = 0; b < nb; b++) {
        int t0 = b * block_sz;
        int t1 = t0 + block_sz;
        if (t1 > n) t1 = n;
        int cnt = t1 - t0;
        float *L = idx->blk_L + (size_t)b * (size_t)dim;
        float *U = idx->blk_U + (size_t)b * (size_t)dim;
        float *mu = idx->blk_mu + (size_t)b * (size_t)dim;
        for (int d = 0; d < dim; d++) {
            L[d] = keys[(size_t)t0 * (size_t)dim + (size_t)d];
            U[d] = L[d];
            mu[d] = 0.0f;
        }
        for (int t = t0; t < t1; t++) {
            const float *k = keys + (size_t)t * (size_t)dim;
            for (int d = 0; d < dim; d++) {
                if (k[d] < L[d]) L[d] = k[d];
                if (k[d] > U[d]) U[d] = k[d];
                mu[d] += k[d];
            }
        }
        float inv = 1.0f / (float)cnt;
        for (int d = 0; d < dim; d++) mu[d] *= inv;
        double max_r2 = 0.0;
        for (int t = t0; t < t1; t++) {
            const float *k = keys + (size_t)t * (size_t)dim;
            double r2 = 0.0;
            for (int d = 0; d < dim; d++) {
                double df = (double)k[d] - (double)mu[d];
                r2 += df * df;
            }
            if (r2 > max_r2) max_r2 = r2;
        }
        /* Outward slack ensures IEEE-754 safety for both UB and LB */
        idx->blk_R[b] = xeno_up_signsafe(sqrt(max_r2), 1e-6, 1e-12);
    }
    return 0;
}

static inline void xeno_quad_index_free(xeno_quad_index_t *idx) {
    if (!idx) return;
    free(idx->keys); free(idx->blk_L); free(idx->blk_U);
    free(idx->blk_mu); free(idx->blk_R);
    memset(idx, 0, sizeof(*idx));
}

typedef struct { int b; double ub; } xeno_blk_order_t;
static inline int xeno_cmp_blk_desc(const void *pa, const void *pb) {
    double a = ((const xeno_blk_order_t *)pa)->ub;
    double b = ((const xeno_blk_order_t *)pb)->ub;
    return (a > b) ? -1 : ((a < b) ? 1 : 0);
}

/* Certified lower bound on sum_m (|<Q_r[m], K_t>|^2 + |<Q_i[m], K_t>|^2) over block b. */
static inline double xeno_quad_block_penalty_lb(
    const xeno_quad_index_t *idx, int b,
    int n_organs, const float *const *Q_re, const float *const *Q_im,
    const double *nr, const double *ni, const double *smax,
    xeno_quad_lb_mode_t mode
) {
    int dim = idx->dim;
    const float *L = idx->blk_L + (size_t)b * (size_t)dim;
    const float *U = idx->blk_U + (size_t)b * (size_t)dim;
    const float *mu = idx->blk_mu + (size_t)b * (size_t)dim;
    double R = idx->blk_R[b];
    double pen_lb = 0.0;

    for (int m = 0; m < n_organs; m++) {
        const float *qr = Q_re[m];
        const float *qi = Q_im ? Q_im[m] : NULL;
        double dr = 0.0, di = 0.0;
        for (int d = 0; d < dim; d++) {
            dr += (double)qr[d] * (double)mu[d];
            if (qi) di += (double)qi[d] * (double)mu[d];
        }
        double lb_m = 0.0;
        if (mode == XENO_QUAD_LB_SEP_BALL) {
            double lr = fabs(dr) - nr[m] * R;
            double li = qi ? (fabs(di) - ni[m] * R) : 0.0;
            if (lr < 0.0) lr = 0.0;
            if (li < 0.0) li = 0.0;
            lb_m = lr * lr + li * li;
        } else {
            double norm_mu = sqrt(dr * dr + di * di);
            double ld = norm_mu - smax[m] * R;
            lb_m = (ld > 0.0) ? (ld * ld) : 0.0;
            if (mode == XENO_QUAD_LB_COMBINED) {
                double bx_r = xeno_box_abs_lb(qr, L, U, dim);
                double bx_i = qi ? xeno_box_abs_lb(qi, L, U, dim) : 0.0;
                double lb_box = bx_r * bx_r + bx_i * bx_i;
                if (lb_box > lb_m) lb_m = lb_box;
            }
        }
        /* Slight downward guard so FP rounding never overestimates penalty LB */
        pen_lb += (lb_m > 0.0) ? xeno_down_signsafe(lb_m, 1e-11, 0.0) : 0.0;
        if (pen_lb < 0.0) pen_lb = 0.0;
    }
    return pen_lb;
}

static inline int xeno_quad_dinkelbach_bb(
    const xeno_quad_index_t *idx,
    const float *Q_A, double c_num,
    int n_organs, const float *const *Q_re, const float *const *Q_im,
    double c_den,
    xeno_quad_lb_mode_t mode,
    int max_iters,
    xeno_quad_result_t *out_res
) {
    if (!idx || !Q_A || !out_res || c_den <= 0.0 || n_organs < 0) return -1;
    if (n_organs > 0 && !Q_re) return -1;
    int dim = idx->dim, nb = idx->n_blocks;
    memset(out_res, 0, sizeof(*out_res));
    out_res->blocks_total = (uint64_t)nb * (uint64_t)(max_iters > 0 ? 1 : 0);

    double *nr = NULL, *ni = NULL, *smax = NULL;
    if (n_organs > 0) {
        nr   = (double *)calloc((size_t)n_organs, sizeof(double));
        ni   = (double *)calloc((size_t)n_organs, sizeof(double));
        smax = (double *)calloc((size_t)n_organs, sizeof(double));
        if (!nr || !ni || !smax) { free(nr); free(ni); free(smax); return -1; }
        for (int m = 0; m < n_organs; m++) {
            double r2 = 0.0, i2 = 0.0;
            for (int d = 0; d < dim; d++) {
                r2 += (double)Q_re[m][d] * (double)Q_re[m][d];
                if (Q_im && Q_im[m]) i2 += (double)Q_im[m][d] * (double)Q_im[m][d];
            }
            nr[m] = sqrt(r2);
            ni[m] = sqrt(i2);
            smax[m] = xeno_mat2_sigma_max(Q_re[m], Q_im ? Q_im[m] : NULL, dim);
        }
    }
    double normA = 0.0;
    for (int d = 0; d < dim; d++) normA += (double)Q_A[d] * (double)Q_A[d];
    normA = sqrt(normA);

    double *ubA = (double *)malloc((size_t)nb * sizeof(double));
    double *penLB = (double *)malloc((size_t)nb * sizeof(double));
    xeno_blk_order_t *ord = (xeno_blk_order_t *)malloc((size_t)nb * sizeof(xeno_blk_order_t));
    if (!ubA || !penLB || !ord) {
        free(nr); free(ni); free(smax); free(ubA); free(penLB); free(ord);
        return -1;
    }

    /* Precompute query-constant block bounds once across all Dinkelbach iterations! */
    for (int b = 0; b < nb; b++) {
        const float *L = idx->blk_L + (size_t)b * (size_t)dim;
        const float *U = idx->blk_U + (size_t)b * (size_t)dim;
        const float *mu = idx->blk_mu + (size_t)b * (size_t)dim;
        double dm = 0.0;
        for (int d = 0; d < dim; d++) dm += (double)Q_A[d] * (double)mu[d];
        double ub_ball = dm + normA * idx->blk_R[b];
        double ub_box = xeno_box_dot_ub(Q_A, L, U, dim);
        double u = (ub_box < ub_ball) ? ub_box : ub_ball;
        ubA[b] = xeno_up_signsafe(u, 1e-11, 1e-12) + c_num;
        penLB[b] = xeno_quad_block_penalty_lb(idx, b, n_organs, Q_re, Q_im, nr, ni, smax, mode) + c_den;
    }

    /* Warm start lam from token 0 (guaranteed valid ratio; Dinkelbach works from any feasible lam) */
    double num0 = c_num, den0 = c_den;
    for (int d = 0; d < dim; d++) num0 += (double)Q_A[d] * (double)idx->keys[d];
    for (int m = 0; m < n_organs; m++) {
        double dr = 0.0, di = 0.0;
        for (int d = 0; d < dim; d++) {
            dr += (double)Q_re[m][d] * (double)idx->keys[d];
            if (Q_im && Q_im[m]) di += (double)Q_im[m][d] * (double)idx->keys[d];
        }
        den0 += dr * dr + di * di;
    }
    double lam = num0 / den0;
    int best_idx = 0;
    double best_num = num0, best_den = den0;
    uint64_t opened_total = 0;
    int it = 0;

    for (it = 0; it < max_iters; it++) {
        for (int b = 0; b < nb; b++) {
            ord[b].b = b;
            /* Since lam can be negative when num < 0, only subtract lam * LB when lam >= 0! */
            ord[b].ub = (lam >= 0.0) ? (ubA[b] - lam * penLB[b]) : FLT_MAX;
        }
        qsort(ord, (size_t)nb, sizeof(xeno_blk_order_t), xeno_cmp_blk_desc);

        double best_sc = -DBL_MAX;
        int iter_idx = best_idx;
        double iter_num = best_num, iter_den = best_den;
        for (int i = 0; i < nb; i++) {
            if (lam >= 0.0 && ord[i].ub < best_sc) break;
            int b = ord[i].b;
            opened_total++;
            int t0 = b * idx->block_sz;
            int t1 = t0 + idx->block_sz;
            if (t1 > idx->n) t1 = idx->n;
            for (int t = t0; t < t1; t++) {
                const float *k = idx->keys + (size_t)t * (size_t)dim;
                double nm = c_num;
                for (int d = 0; d < dim; d++) nm += (double)Q_A[d] * (double)k[d];
                double dn = c_den;
                for (int m = 0; m < n_organs; m++) {
                    double dr = 0.0, di = 0.0;
                    for (int d = 0; d < dim; d++) {
                        dr += (double)Q_re[m][d] * (double)k[d];
                        if (Q_im && Q_im[m]) di += (double)Q_im[m][d] * (double)k[d];
                    }
                    dn += dr * dr + di * di;
                }
                double sc = nm - lam * dn;
                if (sc > best_sc) {
                    best_sc = sc;
                    iter_idx = t;
                    iter_num = nm;
                    iter_den = dn;
                }
            }
        }
        double nlam = iter_num / iter_den;
        best_idx = iter_idx;
        best_num = iter_num;
        best_den = iter_den;
        if (nlam <= lam + 1e-12) { lam = nlam; it++; break; }
        lam = nlam;
    }

    out_res->best_idx = best_idx;
    out_res->best_ratio = lam;
    out_res->best_num = best_num;
    out_res->best_den = best_den;
    out_res->iters = it;
    out_res->blocks_opened = opened_total;
    out_res->blocks_total = (uint64_t)nb * (uint64_t)it;

    free(nr); free(ni); free(smax); free(ubA); free(penLB); free(ord);
    return 0;
}

/* ============================================================================
 * 3. SU(2) (Z_2, single Tr(U)) & SU(4) (Z_4, O(eps^6)) Discrete-Center
 *    Gate Synthesis + Non-Commutative MITM Operator-Norm B&B + T-Count Pareto
 * ============================================================================ */

typedef struct { double re, im; } xeno_c64_t;
typedef struct { xeno_c64_t m[4]; } xeno_su2_t;   /* row-major 2x2 */
typedef struct { xeno_c64_t m[16]; } xeno_su4_t;  /* row-major 4x4 */

static inline xeno_c64_t xc_mul(xeno_c64_t a, xeno_c64_t b) {
    xeno_c64_t r = { a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re };
    return r;
}

/* SU(2) single conjugacy invariant: Tr(U) = 2 cos(theta). */
static inline double xeno_su2_trace1(const xeno_su2_t *U) {
    return U->m[0].re + U->m[3].re;
}

/* Exact Chebyshev identity for SU(2): Tr(U^m) == 2 * T_m(Tr(U) / 2) for all m >= 0.
 * Shows higher power traces m=2..10 carry zero extra conjugacy information in SU(2). */
static inline double xeno_su2_chebyshev_trace(double tr1, int m) {
    double x = 0.5 * tr1;
    if (m <= 0) return 2.0;
    if (m == 1) return tr1;
    double t0 = 1.0, t1 = x;
    for (int k = 2; k <= m; k++) {
        double tk = 2.0 * x * t1 - t0;
        t0 = t1; t1 = tk;
    }
    return 2.0 * t1;
}

static inline xeno_c64_t xeno_su2_tr_dag_mul(const xeno_su2_t *A, const xeno_su2_t *B) {
    xeno_c64_t s = {0.0, 0.0};
    for (int i = 0; i < 4; i++) {
        s.re += A->m[i].re * B->m[i].re + A->m[i].im * B->m[i].im;
        s.im += A->m[i].re * B->m[i].im - A->m[i].im * B->m[i].re;
    }
    return s;
}

/* 2-probe Z_2 = {+I, -I} SU(2) overlap: max_{z in {+1,-1}} Re(z* Tr(U_tgt^dag U)) = |Re(Tr)|. */
static inline double xeno_su2_center_overlap(const xeno_su2_t *U_tgt, const xeno_su2_t *U) {
    xeno_c64_t tr = xeno_su2_tr_dag_mul(U_tgt, U);
    return fabs(tr.re);
}

static inline xeno_su4_t xeno_su4_mul(const xeno_su4_t *A, const xeno_su4_t *B) {
    xeno_su4_t C;
    for (int r = 0; r < 4; r++) {
        for (int c = 0; c < 4; c++) {
            double sr = 0.0, si = 0.0;
            for (int k = 0; k < 4; k++) {
                xeno_c64_t a = A->m[r * 4 + k];
                xeno_c64_t b = B->m[k * 4 + c];
                sr += a.re * b.re - a.im * b.im;
                si += a.re * b.im + a.im * b.re;
            }
            C.m[r * 4 + c].re = sr;
            C.m[r * 4 + c].im = si;
        }
    }
    return C;
}

static inline xeno_c64_t xeno_su4_tr_dag_mul(const xeno_su4_t *A, const xeno_su4_t *B) {
    xeno_c64_t s = {0.0, 0.0};
    for (int i = 0; i < 16; i++) {
        s.re += A->m[i].re * B->m[i].re + A->m[i].im * B->m[i].im;
        s.im += A->m[i].re * B->m[i].im - A->m[i].im * B->m[i].re;
    }
    return s;
}

/* 4-probe Z_4 = {1, i, -1, -i} SU(4) overlap: max(|Re(Tr)|, |Im(Tr)|).
 * Near z * U_tgt, Tr(H)=0 implies phase error O(eps^3) => gap vs |Tr| is O(eps^6)! */
static inline double xeno_su4_center_overlap(const xeno_su4_t *U_tgt, const xeno_su4_t *U) {
    xeno_c64_t tr = xeno_su4_tr_dag_mul(U_tgt, U);
    double ar = fabs(tr.re), ai = fabs(tr.im);
    return (ar > ai) ? ar : ai;
}

static inline double xeno_su4_frob_dist(const xeno_su4_t *A, const xeno_su4_t *B) {
    double s = 0.0;
    for (int i = 0; i < 16; i++) {
        double dr = A->m[i].re - B->m[i].re;
        double di = A->m[i].im - B->m[i].im;
        s += dr * dr + di * di;
    }
    return sqrt(s);
}

static inline double xeno_su4_frob_dist_z(const xeno_su4_t *A, const xeno_su4_t *B, int z_idx) {
    /* z in {1, i, -1, -i} for z_idx = 0,1,2,3 */
    double s = 0.0;
    for (int i = 0; i < 16; i++) {
        double br = B->m[i].re, bi = B->m[i].im;
        double zr = br, zi = bi;
        if (z_idx == 1)      { zr = -bi; zi = br; }
        else if (z_idx == 2) { zr = -br; zi = -bi; }
        else if (z_idx == 3) { zr = bi;  zi = -br; }
        double dr = A->m[i].re - zr;
        double di = A->m[i].im - zi;
        s += dr * dr + di * di;
    }
    return sqrt(s);
}

typedef struct {
    int nA, nB, block_sz, nbA, nbB;
    const xeno_su4_t *A;
    const xeno_su4_t *B;
    xeno_su4_t *muA;
    xeno_su4_t *muB;
    double *RA;
    double *RB;
    int *min_tA;
    int *min_tB;
} xeno_su4_mitm_t;

static inline int xeno_su4_mitm_build(
    xeno_su4_mitm_t *m,
    const xeno_su4_t *A, int nA, const int *tA_opt,
    const xeno_su4_t *B, int nB, const int *tB_opt,
    int block_sz
) {
    if (!m || !A || !B || nA <= 0 || nB <= 0 || block_sz <= 0) return -1;
    memset(m, 0, sizeof(*m));
    m->A = A; m->B = B; m->nA = nA; m->nB = nB; m->block_sz = block_sz;
    m->nbA = (nA + block_sz - 1) / block_sz;
    m->nbB = (nB + block_sz - 1) / block_sz;
    m->muA = (xeno_su4_t *)calloc((size_t)m->nbA, sizeof(xeno_su4_t));
    m->muB = (xeno_su4_t *)calloc((size_t)m->nbB, sizeof(xeno_su4_t));
    m->RA  = (double *)calloc((size_t)m->nbA, sizeof(double));
    m->RB  = (double *)calloc((size_t)m->nbB, sizeof(double));
    m->min_tA = (int *)calloc((size_t)m->nbA, sizeof(int));
    m->min_tB = (int *)calloc((size_t)m->nbB, sizeof(int));
    if (!m->muA || !m->muB || !m->RA || !m->RB || !m->min_tA || !m->min_tB) {
        free(m->muA); free(m->muB); free(m->RA); free(m->RB); free(m->min_tA); free(m->min_tB);
        memset(m, 0, sizeof(*m));
        return -1;
    }
    for (int ba = 0; ba < m->nbA; ba++) {
        int i0 = ba * block_sz, i1 = i0 + block_sz; if (i1 > nA) i1 = nA;
        double inv = 1.0 / (double)(i1 - i0);
        int mt = tA_opt ? tA_opt[i0] : 0;
        for (int i = i0; i < i1; i++) {
            for (int e = 0; e < 16; e++) {
                m->muA[ba].m[e].re += A[i].m[e].re * inv;
                m->muA[ba].m[e].im += A[i].m[e].im * inv;
            }
            if (tA_opt && tA_opt[i] < mt) mt = tA_opt[i];
        }
        m->min_tA[ba] = mt;
        double mr = 0.0;
        for (int i = i0; i < i1; i++) {
            double r = xeno_su4_frob_dist(&A[i], &m->muA[ba]);
            if (r > mr) mr = r;
        }
        m->RA[ba] = xeno_up_signsafe(mr, 1e-12, 1e-14);
    }
    for (int bb = 0; bb < m->nbB; bb++) {
        int j0 = bb * block_sz, j1 = j0 + block_sz; if (j1 > nB) j1 = nB;
        double inv = 1.0 / (double)(j1 - j0);
        int mt = tB_opt ? tB_opt[j0] : 0;
        for (int j = j0; j < j1; j++) {
            for (int e = 0; e < 16; e++) {
                m->muB[bb].m[e].re += B[j].m[e].re * inv;
                m->muB[bb].m[e].im += B[j].m[e].im * inv;
            }
            if (tB_opt && tB_opt[j] < mt) mt = tB_opt[j];
        }
        m->min_tB[bb] = mt;
        double mr = 0.0;
        for (int j = j0; j < j1; j++) {
            double r = xeno_su4_frob_dist(&B[j], &m->muB[bb]);
            if (r > mr) mr = r;
        }
        m->RB[bb] = xeno_up_signsafe(mr, 1e-12, 1e-14);
    }
    return 0;
}

static inline void xeno_su4_mitm_free(xeno_su4_mitm_t *m) {
    if (!m) return;
    free(m->muA); free(m->muB); free(m->RA); free(m->RB); free(m->min_tA); free(m->min_tB);
    memset(m, 0, sizeof(*m));
}

typedef struct {
    int      best_a, best_b;
    double   best_fid;        /* max_Z4 Re(z* Tr(U_tgt^dag U_A U_B)) / 4 in [0, 1] */
    double   best_ratio;      /* Fid / (T_A + T_B + c_T) for Pareto mode */
    int      best_tcost;
    int      iters;
    uint64_t pairs_eval;
    uint64_t pairs_total;
    uint64_t blk_pairs_open;
    uint64_t blk_pairs_total;
} xeno_su4_mitm_res_t;

typedef struct { int ba, bb; double ub; } xeno_su4_bp_t;
static inline int xeno_cmp_su4_bp_desc(const void *pa, const void *pb) {
    double a = ((const xeno_su4_bp_t *)pa)->ub;
    double b = ((const xeno_su4_bp_t *)pb)->ub;
    return (a > b) ? -1 : ((a < b) ? 1 : 0);
}

/* Certified upper bound on max_{z in Z_4} Re(z* Tr(U_tgt^dag U_A U_B)) / 4
 * over block pair (ba, bb) using ||U_A U_B - mu_A mu_B||_F <= R_A + R_B. */
static inline double xeno_su4_blk_fid_ub(
    const xeno_su4_mitm_t *m, int ba, int bb, const xeno_su4_t *U_tgt
) {
    xeno_su4_t prod = xeno_su4_mul(&m->muA[ba], &m->muB[bb]);
    double rad = m->RA[ba] + m->RB[bb];
    double d_best = DBL_MAX;
    for (int z = 0; z < 4; z++) {
        double d = xeno_su4_frob_dist_z(&prod, U_tgt, z);
        if (d < d_best) d_best = d;
    }
    double d_min = d_best - rad;
    if (d_min < 0.0) d_min = 0.0;
    double fid_ub = 1.0 - 0.125 * d_min * d_min; /* (4 - 0.5*d_min^2) / 4 */
    return xeno_up_signsafe(fid_ub, 1e-12, 1e-14);
}

static inline int xeno_su4_mitm_synthesize(
    const xeno_su4_mitm_t *m, const xeno_su4_t *U_tgt, xeno_su4_mitm_res_t *out
) {
    if (!m || !U_tgt || !out) return -1;
    memset(out, 0, sizeof(*out));
    size_t nbp = (size_t)m->nbA * (size_t)m->nbB;
    xeno_su4_bp_t *bp = (xeno_su4_bp_t *)malloc(nbp * sizeof(xeno_su4_bp_t));
    if (!bp) return -1;
    size_t idx = 0;
    for (int ba = 0; ba < m->nbA; ba++) {
        for (int bb = 0; bb < m->nbB; bb++) {
            bp[idx].ba = ba; bp[idx].bb = bb;
            bp[idx].ub = xeno_su4_blk_fid_ub(m, ba, bb, U_tgt);
            idx++;
        }
    }
    qsort(bp, nbp, sizeof(xeno_su4_bp_t), xeno_cmp_su4_bp_desc);

    double best_fid = -1.0;
    int best_a = 0, best_b = 0;
    uint64_t opened = 0, peval = 0;
    for (size_t k = 0; k < nbp; k++) {
        if (bp[k].ub < best_fid) break;
        opened++;
        int ba = bp[k].ba, bb = bp[k].bb;
        int i0 = ba * m->block_sz, i1 = i0 + m->block_sz; if (i1 > m->nA) i1 = m->nA;
        int j0 = bb * m->block_sz, j1 = j0 + m->block_sz; if (j1 > m->nB) j1 = m->nB;
        for (int i = i0; i < i1; i++) {
            for (int j = j0; j < j1; j++) {
                xeno_su4_t u = xeno_su4_mul(&m->A[i], &m->B[j]);
                double fid = 0.25 * xeno_su4_center_overlap(U_tgt, &u);
                peval++;
                if (fid > best_fid) { best_fid = fid; best_a = i; best_b = j; }
            }
        }
    }
    out->best_a = best_a;
    out->best_b = best_b;
    out->best_fid = best_fid;
    out->best_ratio = best_fid;
    out->iters = 1;
    out->pairs_eval = peval;
    out->pairs_total = (uint64_t)m->nA * (uint64_t)m->nB;
    out->blk_pairs_open = opened;
    out->blk_pairs_total = (uint64_t)nbp;
    free(bp);
    return 0;
}

/* Zero-rebuild Dinkelbach T-count Pareto synthesis:
 * max_{a,b} Fid_Z4(U_A[a] U_B[b], U_tgt) / (tA[a] + tB[b] + c_T), with c_T > 0. */
static inline int xeno_su4_mitm_dinkelbach_tcount(
    const xeno_su4_mitm_t *m, const xeno_su4_t *U_tgt,
    const int *tA, const int *tB, double c_T, int max_iters,
    xeno_su4_mitm_res_t *out
) {
    if (!m || !U_tgt || !tA || !tB || !out || c_T <= 0.0) return -1;
    memset(out, 0, sizeof(*out));
    size_t nbp = (size_t)m->nbA * (size_t)m->nbB;
    double *fub = (double *)malloc(nbp * sizeof(double));
    xeno_su4_bp_t *bp = (xeno_su4_bp_t *)malloc(nbp * sizeof(xeno_su4_bp_t));
    if (!fub || !bp) { free(fub); free(bp); return -1; }
    for (int ba = 0; ba < m->nbA; ba++) {
        for (int bb = 0; bb < m->nbB; bb++) {
            fub[(size_t)ba * (size_t)m->nbB + (size_t)bb] = xeno_su4_blk_fid_ub(m, ba, bb, U_tgt);
        }
    }

    xeno_su4_t u0 = xeno_su4_mul(&m->A[0], &m->B[0]);
    double fid0 = 0.25 * xeno_su4_center_overlap(U_tgt, &u0);
    int tc0 = tA[0] + tB[0];
    double lam = fid0 / ((double)tc0 + c_T);
    int best_a = 0, best_b = 0, best_tc = tc0;
    double best_fid = fid0;
    uint64_t opened = 0, peval = 0;
    int it = 0;

    for (it = 0; it < max_iters; it++) {
        size_t idx = 0;
        for (int ba = 0; ba < m->nbA; ba++) {
            for (int bb = 0; bb < m->nbB; bb++) {
                double lb_cost = (double)(m->min_tA[ba] + m->min_tB[bb]) + c_T;
                bp[idx].ba = ba; bp[idx].bb = bb;
                bp[idx].ub = fub[idx] - lam * lb_cost;
                idx++;
            }
        }
        qsort(bp, nbp, sizeof(xeno_su4_bp_t), xeno_cmp_su4_bp_desc);
        double best_sc = -DBL_MAX;
        int ia = best_a, ib = best_b, itc = best_tc;
        double ifid = best_fid;
        for (size_t k = 0; k < nbp; k++) {
            if (bp[k].ub < best_sc) break;
            opened++;
            int ba = bp[k].ba, bb = bp[k].bb;
            int i0 = ba * m->block_sz, i1 = i0 + m->block_sz; if (i1 > m->nA) i1 = m->nA;
            int j0 = bb * m->block_sz, j1 = j0 + m->block_sz; if (j1 > m->nB) j1 = m->nB;
            for (int i = i0; i < i1; i++) {
                for (int j = j0; j < j1; j++) {
                    xeno_su4_t u = xeno_su4_mul(&m->A[i], &m->B[j]);
                    double fid = 0.25 * xeno_su4_center_overlap(U_tgt, &u);
                    int tc = tA[i] + tB[j];
                    double sc = fid - lam * ((double)tc + c_T);
                    peval++;
                    if (sc > best_sc) { best_sc = sc; ia = i; ib = j; ifid = fid; itc = tc; }
                }
            }
        }
        double nlam = ifid / ((double)itc + c_T);
        best_a = ia; best_b = ib; best_fid = ifid; best_tc = itc;
        if (nlam <= lam + 1e-12) { lam = nlam; it++; break; }
        lam = nlam;
    }

    out->best_a = best_a;
    out->best_b = best_b;
    out->best_fid = best_fid;
    out->best_ratio = lam;
    out->best_tcost = best_tc;
    out->iters = it;
    out->pairs_eval = peval;
    out->pairs_total = (uint64_t)m->nA * (uint64_t)m->nB;
    out->blk_pairs_open = opened;
    out->blk_pairs_total = (uint64_t)nbp * (uint64_t)it;
    free(fub); free(bp);
    return 0;
}

#ifdef __cplusplus
}
#endif

#endif /* XENO_ALGEBRAIC_JEWELS_H */
