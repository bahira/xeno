/*
 * core/xeno_dinkelbach_quad.h — Certified Parametric Affine & Non-Convex Quadratic Dinkelbach Engine
 *
 * SPDX-License-Identifier: MIT
 *
 * Self-contained, header-only, zero-dependency strict C99 + AVX2/scalar fallback.
 * Must be compiled with -ffp-contract=off so fused multiply-add contraction never
 * weakens outward-rounded certified bounds.
 *
 * Modes:
 *   1. Certified Affine Fractional Maximization:
 *        max_{i in [0, N)} (<a, x_i> + c0) / (<b, x_i> + d0)
 *      with positivity certificate (<b, x_i> + d0 > 0 for all i, else -3) and
 *      Dual AABB ∩ L2-Ball outward-rounded page pruning inside Dinkelbach iterations.
 *
 *   2. Certified Non-Convex Quadratic-Denominator Dinkelbach:
 *        max_{i in [0, N)} (<a, x_i> + c0) / (||M x_i||_2^2 + d0)
 *      for M in R^{r x D} (or M == NULL for identity r = D, M = I).
 *      Combines outward-rounded spectral-ball bounds
 *        LB_ball = max(0, ||M c_p||_2 - sigma_max(M) * R_p)^2
 *        UB_ball = (||M c_p||_2 + sigma_max(M) * R_p)^2
 *      intersected with interval AABB bounds on y = M x (with automatic Frobenius
 *      upper bound ||M||_2 <= ||M||_F when sigma_max_hint <= 0).
 *      Handles lambda < 0 soundly by switching to UB_quad(p) for -lambda * denom.
 */

#ifndef XENO_DINKELBACH_QUAD_H
#define XENO_DINKELBACH_QUAD_H

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__) && !defined(XENO_FORCE_SCALAR)
#include <immintrin.h>
#define XENO_DINK_HAS_AVX2 1
#else
#define XENO_DINK_HAS_AVX2 0
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Status Codes & Constants
 * ============================================================================ */

#define XENO_DINK_OK                0
#define XENO_DINK_ERR_INVALID_ARG  (-1)
#define XENO_DINK_ERR_OOM          (-2)
#define XENO_DINK_ERR_NONPOS_DENOM (-3)

#define XENO_DINK_ALIGN            32u
#define XENO_DINK_DEFAULT_ITERS    64
#define XENO_DINK_EPS_UNIT_F64     2.2204460492503131e-16 /* 2^-52 */

/* ============================================================================
 * Public Data Structures
 * ============================================================================ */

typedef struct XenoDinkPageIndex {
    uint32_t  n;
    uint32_t  d;
    uint32_t  d_pad;        /* rounded up to multiple of 8 floats (32B aligned) */
    uint32_t  page_size;
    uint32_t  n_pages;
    float    *keys;         /* [n * d_pad], 32B aligned, zero-padded tail */
    float    *k_min;        /* [n_pages * d_pad], 32B aligned */
    float    *k_max;        /* [n_pages * d_pad], 32B aligned */
    float    *k_cen;        /* [n_pages * d_pad], 32B aligned */
    double   *k_rad;        /* [n_pages], outward-rounded Euclidean radius from k_cen */
    double   *norm2_min;    /* [n_pages], outward-rounded lower bound on ||x_i||_2^2 */
    double   *norm2_max;    /* [n_pages], outward-rounded upper bound on ||x_i||_2^2 */
    uint32_t *page_start;   /* [n_pages] */
    uint32_t *page_len;     /* [n_pages] */
} XenoDinkPageIndex;

typedef struct XenoDinkQuadBounds {
    uint32_t  n_pages;
    uint32_t  r;
    uint32_t  d;
    double    sigma_max_ub; /* certified upper bound on ||M||_2 */
    double   *m_mat;        /* [r * d] row-major copy (owned), NULL if identity */
    double   *lb_quad;      /* [n_pages], outward-rounded LB on ||M x_i||_2^2 */
    double   *ub_quad;      /* [n_pages], outward-rounded UB on ||M x_i||_2^2 */
    double   *y_min;        /* [n_pages * r], interval AABB lower bounds (NULL if identity) */
    double   *y_max;        /* [n_pages * r], interval AABB upper bounds (NULL if identity) */
} XenoDinkQuadBounds;

typedef struct XenoDinkResult {
    uint32_t best_idx;
    double   lambda_star;
    int      iters;
    uint64_t pages_opened;
    uint64_t pages_total;
    uint64_t items_evaluated;
    uint64_t bound_violations;
} XenoDinkResult;

/* ============================================================================
 * Portable Strict-C99 Aligned Allocation & Overflow Helpers
 * ============================================================================ */

static inline int xeno_dink_mul_size(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > (SIZE_MAX / a)) return 0;
    *out = a * b;
    return 1;
}

static inline void *xeno_dink_aligned_alloc(size_t bytes) {
    if (bytes == 0u) bytes = XENO_DINK_ALIGN;
    const size_t align = XENO_DINK_ALIGN;
    if (bytes > SIZE_MAX - align - sizeof(void *)) return NULL;
    const size_t total = bytes + align + sizeof(void *);
    unsigned char *raw = (unsigned char *)malloc(total);
    if (!raw) return NULL;
    uintptr_t addr = (uintptr_t)(raw + sizeof(void *));
    uintptr_t aligned = (addr + (uintptr_t)(align - 1u)) & ~((uintptr_t)(align - 1u));
    void **slot = (void **)(aligned - sizeof(void *));
    *slot = (void *)raw;
    return (void *)aligned;
}

static inline void xeno_dink_aligned_free(void *ptr) {
    if (!ptr) return;
    void **slot = (void **)((uintptr_t)ptr - sizeof(void *));
    free(*slot);
}

static inline uint32_t xeno_dink_pad_d(uint32_t d) {
    uint32_t rem = d & 7u;
    if (rem == 0u) return d;
    if (d > UINT32_MAX - (8u - rem)) return 0u;
    return d + (8u - rem);
}

static inline double xeno_dink_slack_for_dim(uint32_t d) {
    /* 4x conservative envelope above Higham's gamma_d in IEEE-754 FP64. */
    double n = (double)d + 8.0;
    double s = n * (4.0 * XENO_DINK_EPS_UNIT_F64);
    if (s > 1e-3) s = 1e-3;
    return s;
}

static inline int xeno_dink_isfinite_vec_f64(const double *v, size_t n) {
    for (size_t i = 0u; i < n; ++i) {
        if (!isfinite(v[i])) return 0;
    }
    return 1;
}

/* ============================================================================
 * Dot Product & Dual-Bound Kernels (AVX2 FP64 + Strict Scalar Fallback)
 * ============================================================================ */

#if XENO_DINK_HAS_AVX2
static inline double xeno_dink_hsum_pd(__m256d v) {
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d s2 = _mm_add_pd(lo, hi);
    __m128d sh = _mm_unpackhi_pd(s2, s2);
    __m128d s1 = _mm_add_sd(s2, sh);
    return _mm_cvtsd_f64(s1);
}

static inline double xeno_dink_dot_f64_f32(
    const double *w_pad,
    const float  *x_pad,
    uint32_t      d_pad
) {
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    for (uint32_t j = 0u; j < d_pad; j += 8u) {
        __m128 xf0 = _mm_loadu_ps(x_pad + j);
        __m128 xf1 = _mm_loadu_ps(x_pad + j + 4u);
        __m256d xd0 = _mm256_cvtps_pd(xf0);
        __m256d xd1 = _mm256_cvtps_pd(xf1);
        __m256d wd0 = _mm256_loadu_pd(w_pad + j);
        __m256d wd1 = _mm256_loadu_pd(w_pad + j + 4u);
        acc0 = _mm256_add_pd(acc0, _mm256_mul_pd(wd0, xd0));
        acc1 = _mm256_add_pd(acc1, _mm256_mul_pd(wd1, xd1));
    }
    return xeno_dink_hsum_pd(_mm256_add_pd(acc0, acc1));
}

static inline double xeno_dink_norm2_f32(
    const float *x_pad,
    uint32_t     d_pad
) {
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    for (uint32_t j = 0u; j < d_pad; j += 8u) {
        __m256d xd0 = _mm256_cvtps_pd(_mm_loadu_ps(x_pad + j));
        __m256d xd1 = _mm256_cvtps_pd(_mm_loadu_ps(x_pad + j + 4u));
        acc0 = _mm256_add_pd(acc0, _mm256_mul_pd(xd0, xd0));
        acc1 = _mm256_add_pd(acc1, _mm256_mul_pd(xd1, xd1));
    }
    return xeno_dink_hsum_pd(_mm256_add_pd(acc0, acc1));
}

static inline void xeno_dink_box_ball_accum(
    const double *w_pad,
    double        w_norm_hi,
    const float  *p_min,
    const float  *p_max,
    const float  *p_cen,
    double        p_rad,
    uint32_t      d,
    uint32_t      d_pad,
    double       *lb_out,
    double       *ub_out
) {
    const __m256d zero = _mm256_setzero_pd();
    const __m256d sign_mask = _mm256_set1_pd(-0.0);
    __m256d v_ub_box = zero;
    __m256d v_lb_box = zero;
    __m256d v_dot_c  = zero;
    __m256d v_abs_b  = zero;
    __m256d v_abs_c  = zero;

    for (uint32_t j = 0u; j < d_pad; j += 4u) {
        __m256d wv  = _mm256_loadu_pd(w_pad + j);
        __m256d mn  = _mm256_cvtps_pd(_mm_loadu_ps(p_min + j));
        __m256d mx  = _mm256_cvtps_pd(_mm_loadu_ps(p_max + j));
        __m256d cn  = _mm256_cvtps_pd(_mm_loadu_ps(p_cen + j));
        __m256d neg = _mm256_cmp_pd(wv, zero, _CMP_LT_OQ);
        __m256d hi_x = _mm256_blendv_pd(mx, mn, neg);
        __m256d lo_x = _mm256_blendv_pd(mn, mx, neg);

        __m256d p_hi = _mm256_mul_pd(wv, hi_x);
        __m256d p_lo = _mm256_mul_pd(wv, lo_x);
        __m256d p_cn = _mm256_mul_pd(wv, cn);

        __m256d a_hi = _mm256_andnot_pd(sign_mask, p_hi);
        __m256d a_lo = _mm256_andnot_pd(sign_mask, p_lo);
        __m256d a_cn = _mm256_andnot_pd(sign_mask, p_cn);

        v_ub_box = _mm256_add_pd(v_ub_box, p_hi);
        v_lb_box = _mm256_add_pd(v_lb_box, p_lo);
        v_dot_c  = _mm256_add_pd(v_dot_c, p_cn);
        v_abs_b  = _mm256_add_pd(v_abs_b, _mm256_max_pd(a_hi, a_lo));
        v_abs_c  = _mm256_add_pd(v_abs_c, a_cn);
    }

    const double eps_d  = xeno_dink_slack_for_dim(d);
    const double ub_box = xeno_dink_hsum_pd(v_ub_box);
    const double lb_box = xeno_dink_hsum_pd(v_lb_box);
    const double dot_c  = xeno_dink_hsum_pd(v_dot_c);
    const double err_b  = eps_d * xeno_dink_hsum_pd(v_abs_b);
    const double err_c  = eps_d * xeno_dink_hsum_pd(v_abs_c);
    const double ball_r = w_norm_hi * p_rad * (1.0 + 4.0 * XENO_DINK_EPS_UNIT_F64);

    double ub_box_s = ub_box + err_b;
    double lb_box_s = lb_box - err_b;
    double ub_bal_s = dot_c + ball_r + err_c;
    double lb_bal_s = dot_c - ball_r - err_c;

    if (!isfinite(ub_box_s)) ub_box_s = DBL_MAX;
    if (!isfinite(ub_bal_s)) ub_bal_s = DBL_MAX;
    if (!isfinite(lb_box_s)) lb_box_s = -DBL_MAX;
    if (!isfinite(lb_bal_s)) lb_bal_s = -DBL_MAX;

    *ub_out = (ub_box_s < ub_bal_s) ? ub_box_s : ub_bal_s;
    *lb_out = (lb_box_s > lb_bal_s) ? lb_box_s : lb_bal_s;
}
#else
static inline double xeno_dink_dot_f64_f32(
    const double *w_pad,
    const float  *x_pad,
    uint32_t      d_pad
) {
    double acc = 0.0;
    for (uint32_t j = 0u; j < d_pad; ++j) {
        acc += w_pad[j] * (double)x_pad[j];
    }
    return acc;
}

static inline double xeno_dink_norm2_f32(
    const float *x_pad,
    uint32_t     d_pad
) {
    double acc = 0.0;
    for (uint32_t j = 0u; j < d_pad; ++j) {
        double v = (double)x_pad[j];
        acc += v * v;
    }
    return acc;
}

static inline void xeno_dink_box_ball_accum(
    const double *w_pad,
    double        w_norm_hi,
    const float  *p_min,
    const float  *p_max,
    const float  *p_cen,
    double        p_rad,
    uint32_t      d,
    uint32_t      d_pad,
    double       *lb_out,
    double       *ub_out
) {
    double ub_box = 0.0;
    double lb_box = 0.0;
    double dot_c  = 0.0;
    double abs_b  = 0.0;
    double abs_c  = 0.0;

    for (uint32_t j = 0u; j < d_pad; ++j) {
        double wv = w_pad[j];
        double mn = (double)p_min[j];
        double mx = (double)p_max[j];
        double cn = (double)p_cen[j];
        double p_hi = (wv >= 0.0) ? (wv * mx) : (wv * mn);
        double p_lo = (wv >= 0.0) ? (wv * mn) : (wv * mx);
        double p_cn = wv * cn;
        double a_hi = fabs(p_hi);
        double a_lo = fabs(p_lo);
        ub_box += p_hi;
        lb_box += p_lo;
        dot_c  += p_cn;
        abs_b  += (a_hi > a_lo) ? a_hi : a_lo;
        abs_c  += fabs(p_cn);
    }

    const double eps_d  = xeno_dink_slack_for_dim(d);
    const double err_b  = eps_d * abs_b;
    const double err_c  = eps_d * abs_c;
    const double ball_r = w_norm_hi * p_rad * (1.0 + 4.0 * XENO_DINK_EPS_UNIT_F64);

    double ub_box_s = ub_box + err_b;
    double lb_box_s = lb_box - err_b;
    double ub_bal_s = dot_c + ball_r + err_c;
    double lb_bal_s = dot_c - ball_r - err_c;

    if (!isfinite(ub_box_s)) ub_box_s = DBL_MAX;
    if (!isfinite(ub_bal_s)) ub_bal_s = DBL_MAX;
    if (!isfinite(lb_box_s)) lb_box_s = -DBL_MAX;
    if (!isfinite(lb_bal_s)) lb_bal_s = -DBL_MAX;

    *ub_out = (ub_box_s < ub_bal_s) ? ub_box_s : ub_bal_s;
    *lb_out = (lb_box_s > lb_bal_s) ? lb_box_s : lb_bal_s;
}
#endif

static inline double xeno_dink_vec_norm_hi(const double *w, uint32_t d) {
    double s2 = 0.0;
    for (uint32_t j = 0u; j < d; ++j) {
        s2 += w[j] * w[j];
    }
    if (!isfinite(s2) || s2 < 0.0) return DBL_MAX;
    double n = sqrt(s2);
    double hi = n * (1.0 + xeno_dink_slack_for_dim(d));
    return isfinite(hi) ? hi : DBL_MAX;
}

static inline double xeno_dink_quad_norm2_item(
    const double *m_mat,
    uint32_t      r,
    uint32_t      d,
    const float  *x_pad,
    uint32_t      d_pad
) {
    if (!m_mat) {
        return xeno_dink_norm2_f32(x_pad, d_pad);
    }
    double sum2 = 0.0;
    for (uint32_t row = 0u; row < r; ++row) {
        const double *mr = m_mat + (size_t)row * (size_t)d;
        double yj = 0.0;
        for (uint32_t j = 0u; j < d; ++j) {
            yj += mr[j] * (double)x_pad[j];
        }
        sum2 += yj * yj;
    }
    return sum2;
}

static inline double xeno_dink_quad_norm2_exact_f32(
    const double *m_mat,
    uint32_t      r,
    uint32_t      d,
    const float  *x
) {
    double sum2 = 0.0;
    if (!m_mat) {
        for (uint32_t j = 0u; j < d; ++j) {
            double v = (double)x[j];
            sum2 += v * v;
        }
        return sum2;
    }
    for (uint32_t row = 0u; row < r; ++row) {
        const double *mr = m_mat + (size_t)row * (size_t)d;
        double yj = 0.0;
        for (uint32_t j = 0u; j < d; ++j) {
            yj += mr[j] * (double)x[j];
        }
        sum2 += yj * yj;
    }
    return sum2;
}

/* ============================================================================
 * Page Index Build / Free
 * ============================================================================ */

static inline void xeno_dink_free(XenoDinkPageIndex *idx) {
    if (!idx) return;
    xeno_dink_aligned_free(idx->keys);
    xeno_dink_aligned_free(idx->k_min);
    xeno_dink_aligned_free(idx->k_max);
    xeno_dink_aligned_free(idx->k_cen);
    free(idx->k_rad);
    free(idx->norm2_min);
    free(idx->norm2_max);
    free(idx->page_start);
    free(idx->page_len);
    memset(idx, 0, sizeof(*idx));
}

static inline int xeno_dink_build(
    XenoDinkPageIndex *idx,
    const float       *keys,
    uint32_t           n,
    uint32_t           d,
    uint32_t           page_size
) {
    if (!idx || !keys || n == 0u || d == 0u || page_size == 0u) {
        return XENO_DINK_ERR_INVALID_ARG;
    }
    memset(idx, 0, sizeof(*idx));

    uint32_t d_pad = xeno_dink_pad_d(d);
    if (d_pad == 0u) return XENO_DINK_ERR_INVALID_ARG;

    uint32_t n_pages = (n - 1u) / page_size + 1u;

    size_t n_keys_el = 0u, n_keys_bytes = 0u;
    size_t n_pg_el = 0u, n_pg_bytes = 0u;
    size_t n_pg_f64 = 0u, n_pg_u32 = 0u;
    if (!xeno_dink_mul_size((size_t)n, (size_t)d_pad, &n_keys_el) ||
        !xeno_dink_mul_size(n_keys_el, sizeof(float), &n_keys_bytes) ||
        !xeno_dink_mul_size((size_t)n_pages, (size_t)d_pad, &n_pg_el) ||
        !xeno_dink_mul_size(n_pg_el, sizeof(float), &n_pg_bytes) ||
        !xeno_dink_mul_size((size_t)n_pages, sizeof(double), &n_pg_f64) ||
        !xeno_dink_mul_size((size_t)n_pages, sizeof(uint32_t), &n_pg_u32)) {
        return XENO_DINK_ERR_OOM;
    }

    idx->keys       = (float *)xeno_dink_aligned_alloc(n_keys_bytes);
    idx->k_min      = (float *)xeno_dink_aligned_alloc(n_pg_bytes);
    idx->k_max      = (float *)xeno_dink_aligned_alloc(n_pg_bytes);
    idx->k_cen      = (float *)xeno_dink_aligned_alloc(n_pg_bytes);
    idx->k_rad      = (double *)malloc(n_pg_f64);
    idx->norm2_min  = (double *)malloc(n_pg_f64);
    idx->norm2_max  = (double *)malloc(n_pg_f64);
    idx->page_start = (uint32_t *)malloc(n_pg_u32);
    idx->page_len   = (uint32_t *)malloc(n_pg_u32);

    if (!idx->keys || !idx->k_min || !idx->k_max || !idx->k_cen ||
        !idx->k_rad || !idx->norm2_min || !idx->norm2_max ||
        !idx->page_start || !idx->page_len) {
        xeno_dink_free(idx);
        return XENO_DINK_ERR_OOM;
    }

    idx->n         = n;
    idx->d         = d;
    idx->d_pad     = d_pad;
    idx->page_size = page_size;
    idx->n_pages   = n_pages;

    /* Copy keys into zero-padded 32B-aligned slab and validate finiteness. */
    for (uint32_t i = 0u; i < n; ++i) {
        const float *src = keys + (size_t)i * (size_t)d;
        float *dst = idx->keys + (size_t)i * (size_t)d_pad;
        for (uint32_t j = 0u; j < d; ++j) {
            float v = src[j];
            if (!isfinite((double)v)) {
                xeno_dink_free(idx);
                return XENO_DINK_ERR_INVALID_ARG;
            }
            dst[j] = v;
        }
        for (uint32_t j = d; j < d_pad; ++j) {
            dst[j] = 0.0f;
        }
    }

    const double eps_d = xeno_dink_slack_for_dim(d);

    for (uint32_t p = 0u; p < n_pages; ++p) {
        uint32_t start = p * page_size;
        uint32_t len = n - start;
        if (len > page_size) len = page_size;
        idx->page_start[p] = start;
        idx->page_len[p]   = len;

        float *p_min = idx->k_min + (size_t)p * (size_t)d_pad;
        float *p_max = idx->k_max + (size_t)p * (size_t)d_pad;
        float *p_cen = idx->k_cen + (size_t)p * (size_t)d_pad;

        const float *x0 = idx->keys + (size_t)start * (size_t)d_pad;
        for (uint32_t j = 0u; j < d; ++j) {
            p_min[j] = x0[j];
            p_max[j] = x0[j];
        }
        for (uint32_t j = d; j < d_pad; ++j) {
            p_min[j] = 0.0f;
            p_max[j] = 0.0f;
            p_cen[j] = 0.0f;
        }

        double min_n2 = DBL_MAX;
        double max_n2 = 0.0;

        for (uint32_t t = 0u; t < len; ++t) {
            const float *xi = idx->keys + (size_t)(start + t) * (size_t)d_pad;
            double n2 = 0.0;
            for (uint32_t j = 0u; j < d; ++j) {
                float v = xi[j];
                if (v < p_min[j]) p_min[j] = v;
                if (v > p_max[j]) p_max[j] = v;
                double dv = (double)v;
                n2 += dv * dv;
            }
            if (n2 < min_n2) min_n2 = n2;
            if (n2 > max_n2) max_n2 = n2;
        }

        /* Bounding-box midpoint as float center; radius is measured from the exact stored float. */
        for (uint32_t j = 0u; j < d; ++j) {
            p_cen[j] = (float)(0.5 * ((double)p_min[j] + (double)p_max[j]));
        }

        double max_r2 = 0.0;
        for (uint32_t t = 0u; t < len; ++t) {
            const float *xi = idx->keys + (size_t)(start + t) * (size_t)d_pad;
            double r2 = 0.0;
            for (uint32_t j = 0u; j < d; ++j) {
                double diff = (double)xi[j] - (double)p_cen[j];
                r2 += diff * diff;
            }
            if (r2 > max_r2) max_r2 = r2;
        }

        double rad_hi = sqrt(max_r2) * (1.0 + eps_d);
        double n2_lo  = min_n2 * (1.0 - eps_d);
        double n2_hi  = max_n2 * (1.0 + eps_d);
        if (n2_lo < 0.0) n2_lo = 0.0;
        if (!isfinite(rad_hi)) rad_hi = DBL_MAX;
        if (!isfinite(n2_hi))  n2_hi  = DBL_MAX;

        idx->k_rad[p]     = rad_hi;
        idx->norm2_min[p] = n2_lo;
        idx->norm2_max[p] = n2_hi;
    }

    return XENO_DINK_OK;
}

/* ============================================================================
 * Quadratic Bounds Build / Free
 * ============================================================================ */

static inline void xeno_dink_free_quad_bounds(XenoDinkQuadBounds *qb) {
    if (!qb) return;
    free(qb->m_mat);
    free(qb->lb_quad);
    free(qb->ub_quad);
    free(qb->y_min);
    free(qb->y_max);
    memset(qb, 0, sizeof(*qb));
}

static inline int xeno_dink_build_quad_bounds(
    XenoDinkQuadBounds      *qb,
    const XenoDinkPageIndex *idx,
    const double            *M,
    uint32_t                 r,
    double                   sigma_max_hint
) {
    if (!qb || !idx || !idx->keys || idx->n_pages == 0u || idx->d == 0u) {
        return XENO_DINK_ERR_INVALID_ARG;
    }
    if (!isfinite(sigma_max_hint) || sigma_max_hint < 0.0) {
        return XENO_DINK_ERR_INVALID_ARG;
    }
    memset(qb, 0, sizeof(*qb));

    const uint32_t n_pages = idx->n_pages;
    const uint32_t d = idx->d;
    const uint32_t d_pad = idx->d_pad;

    if (!M) {
        if (r != 0u && r != d) return XENO_DINK_ERR_INVALID_ARG;
        size_t pg_f64 = 0u;
        if (!xeno_dink_mul_size((size_t)n_pages, sizeof(double), &pg_f64)) {
            return XENO_DINK_ERR_OOM;
        }
        qb->lb_quad = (double *)malloc(pg_f64);
        qb->ub_quad = (double *)malloc(pg_f64);
        if (!qb->lb_quad || !qb->ub_quad) {
            xeno_dink_free_quad_bounds(qb);
            return XENO_DINK_ERR_OOM;
        }
        qb->n_pages      = n_pages;
        qb->r            = d;
        qb->d            = d;
        qb->sigma_max_ub = 1.0;
        memcpy(qb->lb_quad, idx->norm2_min, pg_f64);
        memcpy(qb->ub_quad, idx->norm2_max, pg_f64);
        return XENO_DINK_OK;
    }

    if (r == 0u) return XENO_DINK_ERR_INVALID_ARG;

    size_t m_el = 0u, m_bytes = 0u, pg_f64 = 0u, y_el = 0u, y_bytes = 0u;
    if (!xeno_dink_mul_size((size_t)r, (size_t)d, &m_el) ||
        !xeno_dink_mul_size(m_el, sizeof(double), &m_bytes) ||
        !xeno_dink_mul_size((size_t)n_pages, sizeof(double), &pg_f64) ||
        !xeno_dink_mul_size((size_t)n_pages, (size_t)r, &y_el) ||
        !xeno_dink_mul_size(y_el, sizeof(double), &y_bytes)) {
        return XENO_DINK_ERR_OOM;
    }

    qb->m_mat   = (double *)malloc(m_bytes);
    qb->lb_quad = (double *)malloc(pg_f64);
    qb->ub_quad = (double *)malloc(pg_f64);
    qb->y_min   = (double *)malloc(y_bytes);
    qb->y_max   = (double *)malloc(y_bytes);
    if (!qb->m_mat || !qb->lb_quad || !qb->ub_quad || !qb->y_min || !qb->y_max) {
        xeno_dink_free_quad_bounds(qb);
        return XENO_DINK_ERR_OOM;
    }

    double frob2 = 0.0;
    for (size_t i = 0u; i < m_el; ++i) {
        double mv = M[i];
        if (!isfinite(mv)) {
            xeno_dink_free_quad_bounds(qb);
            return XENO_DINK_ERR_INVALID_ARG;
        }
        qb->m_mat[i] = mv;
        frob2 += mv * mv;
    }

    const double eps_d = xeno_dink_slack_for_dim(d);
    const double eps_r = xeno_dink_slack_for_dim(r);
    const double eps_m = xeno_dink_slack_for_dim(d > r ? d : r) + 4.0 * XENO_DINK_EPS_UNIT_F64;

    double sigma_ub = 0.0;
    if (sigma_max_hint > 0.0) {
        sigma_ub = sigma_max_hint * (1.0 + eps_m);
    } else {
        /* Guaranteed sound: ||M||_2 <= ||M||_F. */
        double frob = (isfinite(frob2) && frob2 >= 0.0) ? sqrt(frob2) : DBL_MAX;
        sigma_ub = frob * (1.0 + eps_m);
    }
    if (!isfinite(sigma_ub)) sigma_ub = DBL_MAX;

    qb->n_pages      = n_pages;
    qb->r            = r;
    qb->d            = d;
    qb->sigma_max_ub = sigma_ub;

    for (uint32_t p = 0u; p < n_pages; ++p) {
        const float *p_min = idx->k_min + (size_t)p * (size_t)d_pad;
        const float *p_max = idx->k_max + (size_t)p * (size_t)d_pad;
        const float *p_cen = idx->k_cen + (size_t)p * (size_t)d_pad;
        double *py_min = qb->y_min + (size_t)p * (size_t)r;
        double *py_max = qb->y_max + (size_t)p * (size_t)r;

        double mc_norm2 = 0.0;
        double err_mc2  = 0.0;
        double lb_box_q = 0.0;
        double ub_box_q = 0.0;

        for (uint32_t row = 0u; row < r; ++row) {
            const double *mr = qb->m_mat + (size_t)row * (size_t)d;
            double mc_j  = 0.0;
            double abs_c = 0.0;
            double y_lo  = 0.0;
            double y_hi  = 0.0;
            double abs_b = 0.0;

            for (uint32_t j = 0u; j < d; ++j) {
                double mv = mr[j];
                double mn = (double)p_min[j];
                double mx = (double)p_max[j];
                double cn = (double)p_cen[j];
                double p_hi = (mv >= 0.0) ? (mv * mx) : (mv * mn);
                double p_lo = (mv >= 0.0) ? (mv * mn) : (mv * mx);
                double p_cn = mv * cn;
                double a_hi = fabs(p_hi);
                double a_lo = fabs(p_lo);
                mc_j  += p_cn;
                abs_c += fabs(p_cn);
                y_lo  += p_lo;
                y_hi  += p_hi;
                abs_b += (a_hi > a_lo) ? a_hi : a_lo;
            }

            double err_c_j = eps_d * abs_c;
            double err_b_j = eps_d * abs_b;
            mc_norm2 += mc_j * mc_j;
            err_mc2  += err_c_j * err_c_j;

            double lo_s = y_lo - err_b_j;
            double hi_s = y_hi + err_b_j;
            if (!isfinite(lo_s)) lo_s = -DBL_MAX;
            if (!isfinite(hi_s)) hi_s = DBL_MAX;
            py_min[row] = lo_s;
            py_max[row] = hi_s;

            double min_abs = 0.0;
            if (lo_s > 0.0) {
                min_abs = lo_s;
            } else if (hi_s < 0.0) {
                min_abs = -hi_s;
            }
            double max_abs = (fabs(lo_s) > fabs(hi_s)) ? fabs(lo_s) : fabs(hi_s);
            if (isfinite(lb_box_q)) lb_box_q += min_abs * min_abs;
            if (isfinite(ub_box_q)) ub_box_q += max_abs * max_abs;
        }

        /* Spectral-ball bounds: (max(0, ||M c_p||_2 - sigma_max * R_p))^2 and (+)^2. */
        double lb_ball_q = 0.0;
        double ub_ball_q = DBL_MAX;
        if (isfinite(mc_norm2) && isfinite(err_mc2)) {
            double mc_norm = sqrt(mc_norm2);
            double err_mc  = sqrt(err_mc2) + eps_r * mc_norm;
            double rad_y   = sigma_ub * idx->k_rad[p] * (1.0 + 4.0 * XENO_DINK_EPS_UNIT_F64);
            double mc_lo   = mc_norm - err_mc - rad_y;
            double mc_hi   = mc_norm + err_mc + rad_y;
            if (mc_lo > 0.0) {
                lb_ball_q = (mc_lo * mc_lo) * (1.0 - eps_r);
                if (lb_ball_q < 0.0) lb_ball_q = 0.0;
            }
            double ub_cand = (mc_hi * mc_hi) * (1.0 + eps_r);
            if (isfinite(ub_cand)) ub_ball_q = ub_cand;
        }

        double lb_box_s = lb_box_q * (1.0 - eps_r);
        double ub_box_s = ub_box_q * (1.0 + eps_r);
        if (lb_box_s < 0.0 || !isfinite(lb_box_s)) lb_box_s = 0.0;
        if (!isfinite(ub_box_s)) ub_box_s = DBL_MAX;

        double lb_final = (lb_ball_q > lb_box_s) ? lb_ball_q : lb_box_s;
        double ub_final = (ub_ball_q < ub_box_s) ? ub_ball_q : ub_box_s;
        if (lb_final < 0.0) lb_final = 0.0;
        if (ub_final < lb_final) {
            /* Guard against caller supplying a slightly underestimated sigma_max_hint. */
            ub_final = ub_box_s;
            lb_final = lb_box_s;
        }
        qb->lb_quad[p] = lb_final;
        qb->ub_quad[p] = ub_final;
    }

    return XENO_DINK_OK;
}

/* ============================================================================
 * Exposed Page-Bound Helpers (for direct falsification tests)
 * ============================================================================ */

static inline int xeno_dink_affine_page_bounds(
    const XenoDinkPageIndex *idx,
    uint32_t                 page,
    const double            *w,
    double                  *lb_out,
    double                  *ub_out
) {
    if (!idx || !w || !lb_out || !ub_out || page >= idx->n_pages) {
        return XENO_DINK_ERR_INVALID_ARG;
    }
    const uint32_t d = idx->d;
    const uint32_t d_pad = idx->d_pad;
    if (!xeno_dink_isfinite_vec_f64(w, d)) return XENO_DINK_ERR_INVALID_ARG;

    double *w_pad = (double *)xeno_dink_aligned_alloc((size_t)d_pad * sizeof(double));
    if (!w_pad) return XENO_DINK_ERR_OOM;
    for (uint32_t j = 0u; j < d; ++j) w_pad[j] = w[j];
    for (uint32_t j = d; j < d_pad; ++j) w_pad[j] = 0.0;

    double wn_hi = xeno_dink_vec_norm_hi(w, d);
    xeno_dink_box_ball_accum(
        w_pad, wn_hi,
        idx->k_min + (size_t)page * (size_t)d_pad,
        idx->k_max + (size_t)page * (size_t)d_pad,
        idx->k_cen + (size_t)page * (size_t)d_pad,
        idx->k_rad[page],
        d, d_pad, lb_out, ub_out
    );
    xeno_dink_aligned_free(w_pad);
    return XENO_DINK_OK;
}

static inline int xeno_dink_quad_page_bounds(
    const XenoDinkPageIndex  *idx,
    const XenoDinkQuadBounds *qb,
    uint32_t                  page,
    double                   *lb_out,
    double                   *ub_out
) {
    if (!idx || !lb_out || !ub_out || page >= idx->n_pages) {
        return XENO_DINK_ERR_INVALID_ARG;
    }
    if (!qb) {
        *lb_out = idx->norm2_min[page];
        *ub_out = idx->norm2_max[page];
        return XENO_DINK_OK;
    }
    if (qb->n_pages != idx->n_pages || qb->d != idx->d) {
        return XENO_DINK_ERR_INVALID_ARG;
    }
    *lb_out = qb->lb_quad[page];
    *ub_out = qb->ub_quad[page];
    return XENO_DINK_OK;
}

/* ============================================================================
 * Mode 1: Certified Affine Fractional Maximization
 *   max_i (<a, x_i> + c0) / (<b, x_i> + d0)
 * ============================================================================ */

static inline int xeno_dink_solve_affine(
    const XenoDinkPageIndex *idx,
    const double            *a,
    double                   c0,
    const double            *b,
    double                   d0,
    double                   eps_tol,
    double                   eps_margin,
    int                      max_iters,
    XenoDinkResult          *res
) {
    if (!idx || !idx->keys || !a || !b || !res || idx->n == 0u || idx->d == 0u) {
        return XENO_DINK_ERR_INVALID_ARG;
    }
    if (!isfinite(c0) || !isfinite(d0) || !isfinite(eps_tol) || !isfinite(eps_margin)) {
        return XENO_DINK_ERR_INVALID_ARG;
    }
    if (eps_margin < 0.0) return XENO_DINK_ERR_INVALID_ARG;
    if (eps_tol < 0.0) eps_tol = 0.0;
    if (max_iters <= 0) max_iters = XENO_DINK_DEFAULT_ITERS;

    const uint32_t n       = idx->n;
    const uint32_t d       = idx->d;
    const uint32_t d_pad   = idx->d_pad;
    const uint32_t n_pages = idx->n_pages;

    if (!xeno_dink_isfinite_vec_f64(a, d) || !xeno_dink_isfinite_vec_f64(b, d)) {
        return XENO_DINK_ERR_INVALID_ARG;
    }

    double *a_pad = (double *)xeno_dink_aligned_alloc((size_t)d_pad * sizeof(double));
    double *b_pad = (double *)xeno_dink_aligned_alloc((size_t)d_pad * sizeof(double));
    double *w_pad = (double *)xeno_dink_aligned_alloc((size_t)d_pad * sizeof(double));
    if (!a_pad || !b_pad || !w_pad) {
        xeno_dink_aligned_free(a_pad);
        xeno_dink_aligned_free(b_pad);
        xeno_dink_aligned_free(w_pad);
        return XENO_DINK_ERR_OOM;
    }
    for (uint32_t j = 0u; j < d; ++j) {
        a_pad[j] = a[j];
        b_pad[j] = b[j];
    }
    for (uint32_t j = d; j < d_pad; ++j) {
        a_pad[j] = 0.0;
        b_pad[j] = 0.0;
        w_pad[j] = 0.0;
    }

    const double b_norm_hi = xeno_dink_vec_norm_hi(b, d);
    const double eps_d = xeno_dink_slack_for_dim(d);

    /* Step 1: Positivity certificate over every page/item. */
    for (uint32_t p = 0u; p < n_pages; ++p) {
        double lb_b = 0.0, ub_b = 0.0;
        xeno_dink_box_ball_accum(
            b_pad, b_norm_hi,
            idx->k_min + (size_t)p * (size_t)d_pad,
            idx->k_max + (size_t)p * (size_t)d_pad,
            idx->k_cen + (size_t)p * (size_t)d_pad,
            idx->k_rad[p],
            d, d_pad, &lb_b, &ub_b
        );
        double den_lb = d0 + lb_b;
        double den_err = eps_d * (fabs(d0) + fabs(lb_b));
        if (den_lb - den_err > 0.0) {
            continue; /* Entire page certified strictly positive. */
        }
        uint32_t start = idx->page_start[p];
        uint32_t len   = idx->page_len[p];
        for (uint32_t t = 0u; t < len; ++t) {
            const float *xi = idx->keys + (size_t)(start + t) * (size_t)d_pad;
            double den = xeno_dink_dot_f64_f32(b_pad, xi, d_pad) + d0;
            if (!isfinite(den) || den <= 0.0) {
                xeno_dink_aligned_free(a_pad);
                xeno_dink_aligned_free(b_pad);
                xeno_dink_aligned_free(w_pad);
                return XENO_DINK_ERR_NONPOS_DENOM;
            }
        }
    }

    /* Step 2: Seed lambda_0 from a small deterministic sample (always exact & feasible). */
    uint32_t seed_ids[5] = { 0u, n / 4u, n / 2u, (n / 4u) * 3u, n - 1u };
    uint32_t best_idx = 0u;
    double lambda = -DBL_MAX;
    for (int s = 0; s < 5; ++s) {
        uint32_t id = seed_ids[s];
        const float *xi = idx->keys + (size_t)id * (size_t)d_pad;
        double num = xeno_dink_dot_f64_f32(a_pad, xi, d_pad) + c0;
        double den = xeno_dink_dot_f64_f32(b_pad, xi, d_pad) + d0;
        if (!isfinite(num) || !isfinite(den) || den <= 0.0) {
            xeno_dink_aligned_free(a_pad);
            xeno_dink_aligned_free(b_pad);
            xeno_dink_aligned_free(w_pad);
            return (!isfinite(den) || den <= 0.0) ? XENO_DINK_ERR_NONPOS_DENOM : XENO_DINK_ERR_INVALID_ARG;
        }
        double r = num / den;
        if (s == 0 || r > lambda) {
            lambda   = r;
            best_idx = id;
        }
    }

    uint64_t pages_opened = 0u;
    uint64_t items_eval   = 0u;
    uint64_t violations   = 0u;
    int iters = 0;

    for (int it = 0; it < max_iters; ++it) {
        iters = it + 1;
        for (uint32_t j = 0u; j < d; ++j) {
            w_pad[j] = a_pad[j] - lambda * b_pad[j];
        }
        const double offset   = c0 - lambda * d0;
        const double w_norm_hi = xeno_dink_vec_norm_hi(w_pad, d);
        /* Account for rounding error in forming w = a - lambda*b and offset = c0 - lambda*d0. */
        double err_form_w2 = 0.0;
        for (uint32_t j = 0u; j < d; ++j) {
            double ej = 4.0 * XENO_DINK_EPS_UNIT_F64 * (fabs(a_pad[j]) + fabs(lambda * b_pad[j]));
            err_form_w2 += ej * ej;
        }
        const double err_form_w_norm = isfinite(err_form_w2) ? sqrt(err_form_w2) : DBL_MAX;
        const double err_off = 4.0 * XENO_DINK_EPS_UNIT_F64 * (fabs(c0) + fabs(lambda * d0));

        /* Feasible incumbent achieves F(lambda) == 0 (within rounding). */
        double best_f = 0.0;
        uint32_t cand_idx = best_idx;
        double cand_ratio = lambda;

        for (uint32_t p = 0u; p < n_pages; ++p) {
            double lb_w = 0.0, ub_w = 0.0;
            xeno_dink_box_ball_accum(
                w_pad, w_norm_hi,
                idx->k_min + (size_t)p * (size_t)d_pad,
                idx->k_max + (size_t)p * (size_t)d_pad,
                idx->k_cen + (size_t)p * (size_t)d_pad,
                idx->k_rad[p],
                d, d_pad, &lb_w, &ub_w
            );
            double x_norm_hi = sqrt(idx->norm2_max[p]);
            double err_w_p = (err_form_w_norm == DBL_MAX || !isfinite(x_norm_hi))
                                 ? DBL_MAX
                                 : (err_form_w_norm * x_norm_hi);
            double ub_f = (err_w_p == DBL_MAX)
                              ? DBL_MAX
                              : (ub_w + offset + err_off + err_w_p +
                                 4.0 * XENO_DINK_EPS_UNIT_F64 * (fabs(ub_w) + fabs(offset)));
            if (!isfinite(ub_f)) ub_f = DBL_MAX;

            /* Prune strictly only when certified UB <= best_f - eps_margin. */
            if (ub_f <= best_f - eps_margin) {
                continue;
            }

            pages_opened++;
            uint32_t start = idx->page_start[p];
            uint32_t len   = idx->page_len[p];
            for (uint32_t t = 0u; t < len; ++t) {
                uint32_t id = start + t;
                const float *xi = idx->keys + (size_t)id * (size_t)d_pad;
                double num = xeno_dink_dot_f64_f32(a_pad, xi, d_pad) + c0;
                double den = xeno_dink_dot_f64_f32(b_pad, xi, d_pad) + d0;
                items_eval++;
                if (!isfinite(den) || den <= 0.0) {
                    xeno_dink_aligned_free(a_pad);
                    xeno_dink_aligned_free(b_pad);
                    xeno_dink_aligned_free(w_pad);
                    return XENO_DINK_ERR_NONPOS_DENOM;
                }
                double fval = num - lambda * den;
                /* Live self-audit: true F(lambda) must never exceed UB_page. */
                double check_slack = 8.0 * XENO_DINK_EPS_UNIT_F64 *
                                     (fabs(num) + fabs(lambda * den) + 1.0);
                if (fval > ub_f + check_slack) {
                    violations++;
                }
                double ratio = num / den;
                if (ratio > cand_ratio || (ratio == cand_ratio && id < cand_idx)) {
                    cand_ratio = ratio;
                    cand_idx   = id;
                }
                if (fval > best_f) {
                    best_f = fval;
                }
            }
        }

        int advanced = 0;
        if (cand_ratio > lambda) {
            lambda   = cand_ratio;
            best_idx = cand_idx;
            advanced = 1;
        }
        if (!advanced || best_f <= eps_tol) {
            break;
        }
    }

    xeno_dink_aligned_free(a_pad);
    xeno_dink_aligned_free(b_pad);
    xeno_dink_aligned_free(w_pad);

    res->best_idx         = best_idx;
    res->lambda_star      = lambda;
    res->iters            = iters;
    res->pages_opened     = pages_opened;
    res->pages_total      = (uint64_t)n_pages;
    res->items_evaluated  = items_eval;
    res->bound_violations = violations;
    return XENO_DINK_OK;
}

/* ============================================================================
 * Mode 2: Certified Non-Convex Quadratic-Denominator Dinkelbach
 *   max_i (<a, x_i> + c0) / (||M x_i||_2^2 + d0)
 * ============================================================================ */

static inline int xeno_dink_solve_quad(
    const XenoDinkPageIndex  *idx,
    const double             *a,
    double                    c0,
    const double             *M,
    uint32_t                  r,
    double                    d0,
    const XenoDinkQuadBounds *qb_opt,
    double                    sigma_max_hint,
    double                    eps_tol,
    double                    eps_margin,
    int                       max_iters,
    XenoDinkResult           *res
) {
    if (!idx || !idx->keys || !a || !res || idx->n == 0u || idx->d == 0u) {
        return XENO_DINK_ERR_INVALID_ARG;
    }
    if (!isfinite(c0) || !isfinite(d0) || !isfinite(sigma_max_hint) ||
        sigma_max_hint < 0.0 || !isfinite(eps_tol) || !isfinite(eps_margin)) {
        return XENO_DINK_ERR_INVALID_ARG;
    }
    if (eps_margin < 0.0) return XENO_DINK_ERR_INVALID_ARG;
    if (eps_tol < 0.0) eps_tol = 0.0;
    if (max_iters <= 0) max_iters = XENO_DINK_DEFAULT_ITERS;

    const uint32_t n       = idx->n;
    const uint32_t d       = idx->d;
    const uint32_t d_pad   = idx->d_pad;
    const uint32_t n_pages = idx->n_pages;

    if (!xeno_dink_isfinite_vec_f64(a, d)) return XENO_DINK_ERR_INVALID_ARG;

    XenoDinkQuadBounds qb_local;
    memset(&qb_local, 0, sizeof(qb_local));
    const XenoDinkQuadBounds *qb = qb_opt;
    int own_qb = 0;

    if (qb) {
        if (qb->n_pages != n_pages || qb->d != d) return XENO_DINK_ERR_INVALID_ARG;
        if (M && qb->r != r) return XENO_DINK_ERR_INVALID_ARG;
        if (!M && qb->m_mat != NULL) return XENO_DINK_ERR_INVALID_ARG;
    } else {
        int rc = xeno_dink_build_quad_bounds(&qb_local, idx, M, r, sigma_max_hint);
        if (rc != XENO_DINK_OK) return rc;
        qb = &qb_local;
        own_qb = 1;
    }

    const double *m_mat = M ? qb->m_mat : NULL;
    const uint32_t r_eff = qb->r;
    if (M && !m_mat) {
        if (own_qb) xeno_dink_free_quad_bounds(&qb_local);
        return XENO_DINK_ERR_INVALID_ARG;
    }

    double *a_pad  = (double *)xeno_dink_aligned_alloc((size_t)d_pad * sizeof(double));
    double *ub_lin = (double *)malloc((size_t)n_pages * sizeof(double));
    if (!a_pad || !ub_lin) {
        xeno_dink_aligned_free(a_pad);
        free(ub_lin);
        if (own_qb) xeno_dink_free_quad_bounds(&qb_local);
        return XENO_DINK_ERR_OOM;
    }
    for (uint32_t j = 0u; j < d; ++j) a_pad[j] = a[j];
    for (uint32_t j = d; j < d_pad; ++j) a_pad[j] = 0.0;

    const double a_norm_hi = xeno_dink_vec_norm_hi(a, d);
    const double eps_q = xeno_dink_slack_for_dim(d > r_eff ? d : r_eff);

    /* Step 1: Positivity certificate + precompute UB_page(a) once (invariant across iterations). */
    for (uint32_t p = 0u; p < n_pages; ++p) {
        double lb_q = qb->lb_quad[p];
        double den_lb = d0 + lb_q;
        double den_err = eps_q * (fabs(d0) + fabs(lb_q));
        if (den_lb - den_err <= 0.0) {
            uint32_t start = idx->page_start[p];
            uint32_t len   = idx->page_len[p];
            for (uint32_t t = 0u; t < len; ++t) {
                const float *xi = idx->keys + (size_t)(start + t) * (size_t)d_pad;
                double qv  = xeno_dink_quad_norm2_item(m_mat, r_eff, d, xi, d_pad);
                double den = qv + d0;
                if (!isfinite(den) || den <= 0.0) {
                    xeno_dink_aligned_free(a_pad);
                    free(ub_lin);
                    if (own_qb) xeno_dink_free_quad_bounds(&qb_local);
                    return XENO_DINK_ERR_NONPOS_DENOM;
                }
            }
        }
        double lb_a = 0.0, ub_a = 0.0;
        xeno_dink_box_ball_accum(
            a_pad, a_norm_hi,
            idx->k_min + (size_t)p * (size_t)d_pad,
            idx->k_max + (size_t)p * (size_t)d_pad,
            idx->k_cen + (size_t)p * (size_t)d_pad,
            idx->k_rad[p],
            d, d_pad, &lb_a, &ub_a
        );
        ub_lin[p] = ub_a;
    }

    /* Step 2: Seed lambda_0 from a small exact feasible sample. */
    uint32_t seed_ids[5] = { 0u, n / 4u, n / 2u, (n / 4u) * 3u, n - 1u };
    uint32_t best_idx = 0u;
    double lambda = -DBL_MAX;
    for (int s = 0; s < 5; ++s) {
        uint32_t id = seed_ids[s];
        const float *xi = idx->keys + (size_t)id * (size_t)d_pad;
        double num = xeno_dink_dot_f64_f32(a_pad, xi, d_pad) + c0;
        double den = xeno_dink_quad_norm2_item(m_mat, r_eff, d, xi, d_pad) + d0;
        if (!isfinite(num) || !isfinite(den) || den <= 0.0) {
            xeno_dink_aligned_free(a_pad);
            free(ub_lin);
            if (own_qb) xeno_dink_free_quad_bounds(&qb_local);
            return (!isfinite(den) || den <= 0.0) ? XENO_DINK_ERR_NONPOS_DENOM : XENO_DINK_ERR_INVALID_ARG;
        }
        double ratio = num / den;
        if (s == 0 || ratio > lambda) {
            lambda   = ratio;
            best_idx = id;
        }
    }

    uint64_t pages_opened = 0u;
    uint64_t items_eval   = 0u;
    uint64_t violations   = 0u;
    int iters = 0;

    for (int it = 0; it < max_iters; ++it) {
        iters = it + 1;
        double best_f = 0.0;
        uint32_t cand_idx = best_idx;
        double cand_ratio = lambda;
        const double lam_d0 = lambda * d0;

        for (uint32_t p = 0u; p < n_pages; ++p) {
            const double lb_q = qb->lb_quad[p];
            const double ub_q = qb->ub_quad[p];
            /* Sign-aware bound: for lambda >= 0 use LB_quad; for lambda < 0 use UB_quad. */
            const double neg_lam_q_ub = (lambda >= 0.0) ? (-lambda * lb_q) : (-lambda * ub_q);
            const double ub_a = ub_lin[p];
            const double err_f = 8.0 * XENO_DINK_EPS_UNIT_F64 *
                                 (fabs(ub_a) + fabs(c0) + fabs(lam_d0) + fabs(neg_lam_q_ub));
            double ub_f = ub_a + c0 - lam_d0 + neg_lam_q_ub + err_f;
            if (!isfinite(ub_f)) ub_f = DBL_MAX;

            if (ub_f <= best_f - eps_margin) {
                continue;
            }

            pages_opened++;
            uint32_t start = idx->page_start[p];
            uint32_t len   = idx->page_len[p];
            for (uint32_t t = 0u; t < len; ++t) {
                uint32_t id = start + t;
                const float *xi = idx->keys + (size_t)id * (size_t)d_pad;
                double num = xeno_dink_dot_f64_f32(a_pad, xi, d_pad) + c0;
                double qv  = xeno_dink_quad_norm2_item(m_mat, r_eff, d, xi, d_pad);
                double den = qv + d0;
                items_eval++;
                if (!isfinite(den) || den <= 0.0) {
                    xeno_dink_aligned_free(a_pad);
                    free(ub_lin);
                    if (own_qb) xeno_dink_free_quad_bounds(&qb_local);
                    return XENO_DINK_ERR_NONPOS_DENOM;
                }
                double fval = num - lambda * den;
                double check_slack = 8.0 * XENO_DINK_EPS_UNIT_F64 *
                                     (fabs(num) + fabs(lambda * den) + 1.0);
                if (fval > ub_f + check_slack) {
                    violations++;
                }
                double ratio = num / den;
                if (ratio > cand_ratio || (ratio == cand_ratio && id < cand_idx)) {
                    cand_ratio = ratio;
                    cand_idx   = id;
                }
                if (fval > best_f) {
                    best_f = fval;
                }
            }
        }

        int advanced = 0;
        if (cand_ratio > lambda) {
            lambda   = cand_ratio;
            best_idx = cand_idx;
            advanced = 1;
        }
        if (!advanced || best_f <= eps_tol) {
            break;
        }
    }

    xeno_dink_aligned_free(a_pad);
    free(ub_lin);
    if (own_qb) xeno_dink_free_quad_bounds(&qb_local);

    res->best_idx         = best_idx;
    res->lambda_star      = lambda;
    res->iters            = iters;
    res->pages_opened     = pages_opened;
    res->pages_total      = (uint64_t)n_pages;
    res->items_evaluated  = items_eval;
    res->bound_violations = violations;
    return XENO_DINK_OK;
}

/* ============================================================================
 * Exact FP64 Brute-Force Oracles (for built-in falsification)
 * ============================================================================ */

static inline int xeno_dink_affine_oracle(
    const float  *keys,
    uint32_t      n,
    uint32_t      d,
    const double *a,
    double        c0,
    const double *b,
    double        d0,
    uint32_t     *best_idx_out,
    double       *best_ratio_out
) {
    if (!keys || !a || !b || !best_idx_out || !best_ratio_out || n == 0u || d == 0u) {
        return XENO_DINK_ERR_INVALID_ARG;
    }
    if (!isfinite(c0) || !isfinite(d0) ||
        !xeno_dink_isfinite_vec_f64(a, d) || !xeno_dink_isfinite_vec_f64(b, d)) {
        return XENO_DINK_ERR_INVALID_ARG;
    }
    uint32_t best_idx = 0u;
    double best_ratio = -DBL_MAX;
    for (uint32_t i = 0u; i < n; ++i) {
        const float *xi = keys + (size_t)i * (size_t)d;
        double num = c0;
        double den = d0;
        for (uint32_t j = 0u; j < d; ++j) {
            double xv = (double)xi[j];
            num += a[j] * xv;
            den += b[j] * xv;
        }
        if (!isfinite(den) || den <= 0.0) return XENO_DINK_ERR_NONPOS_DENOM;
        if (!isfinite(num)) return XENO_DINK_ERR_INVALID_ARG;
        double ratio = num / den;
        if (i == 0u || ratio > best_ratio) {
            best_ratio = ratio;
            best_idx   = i;
        }
    }
    *best_idx_out   = best_idx;
    *best_ratio_out = best_ratio;
    return XENO_DINK_OK;
}

static inline int xeno_dink_quad_oracle(
    const float  *keys,
    uint32_t      n,
    uint32_t      d,
    const double *a,
    double        c0,
    const double *M,
    uint32_t      r,
    double        d0,
    uint32_t     *best_idx_out,
    double       *best_ratio_out
) {
    if (!keys || !a || !best_idx_out || !best_ratio_out || n == 0u || d == 0u) {
        return XENO_DINK_ERR_INVALID_ARG;
    }
    if (!isfinite(c0) || !isfinite(d0) || !xeno_dink_isfinite_vec_f64(a, d)) {
        return XENO_DINK_ERR_INVALID_ARG;
    }
    if (M && r == 0u) return XENO_DINK_ERR_INVALID_ARG;
    if (!M && r != 0u && r != d) return XENO_DINK_ERR_INVALID_ARG;
    if (M) {
        size_t m_el = 0u;
        if (!xeno_dink_mul_size((size_t)r, (size_t)d, &m_el) ||
            !xeno_dink_isfinite_vec_f64(M, m_el)) {
            return XENO_DINK_ERR_INVALID_ARG;
        }
    }

    uint32_t best_idx = 0u;
    double best_ratio = -DBL_MAX;
    for (uint32_t i = 0u; i < n; ++i) {
        const float *xi = keys + (size_t)i * (size_t)d;
        double num = c0;
        for (uint32_t j = 0u; j < d; ++j) {
            num += a[j] * (double)xi[j];
        }
        double qv  = xeno_dink_quad_norm2_exact_f32(M, M ? r : d, d, xi);
        double den = qv + d0;
        if (!isfinite(den) || den <= 0.0) return XENO_DINK_ERR_NONPOS_DENOM;
        if (!isfinite(num)) return XENO_DINK_ERR_INVALID_ARG;
        double ratio = num / den;
        if (i == 0u || ratio > best_ratio) {
            best_ratio = ratio;
            best_idx   = i;
        }
    }
    *best_idx_out   = best_idx;
    *best_ratio_out = best_ratio;
    return XENO_DINK_OK;
}

#ifdef __cplusplus
}
#endif

#endif /* XENO_DINKELBACH_QUAD_H */
