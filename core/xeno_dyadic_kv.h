/*
 * core/xeno_dyadic_kv.h — XENO Dyadic-KV:
 *   Certified Binary-Carry Forest + Pi_B-Split Sound RoPE Bounds
 *   + Certified Cumulant Gate g_b (Header-Only Strict C99)
 *
 * SPDX-License-Identifier: MIT
 *
 * Clean-room C99 implementation of Dyadic-Memory + Low-Freq Block-Retrieved
 * RoPE KV Attention with two certified soundness upgrades:
 *   1. Pre-RoPE Pi_B-Split Sound Block Upper Bound UB_block(q_t, b):
 *      - Low-freq pairs (theta_m * (B - 1) < pi / 2): outward-rounded pre-RoPE
 *        2D AABB evaluated via exact 1D angle-arc sinusoid maximization over
 *        the 4 box corners (NEVER drops the 1D RoPE carrier sinusoid — honors
 *        Negative Control #3 in core/xeno_kv_gauge.h), intersected with the
 *        SO(2)-invariant 2D pair norm disk bound.
 *      - High-freq pairs (theta_m * (B - 1) >= pi / 2): exact SO(2)-invariant
 *        2D pair norm r_pair_max[m] = max_{j in b} ||k_{j,m}^(0)||_2.
 *      - Guarantee: UB_block(q_t, b) >= max_{j in b} <q_t, k_j> / sqrt(d).
 *   2. Certified Cumulant Gate g_b (XENO_DKV_GATE_CERTIFIED / XENO_DKV_GATE_REM_CERTIFIED):
 *      - Each dyadic bucket maintains SO(2)-invariant r_pair_max[m] merged by
 *        max across binary carries AND outward-rounded pre-RoPE AABB
 *        k0_min/k0_max[d] merged by min/max across binary carries (valid for
 *        arbitrary bucket spans 2^l and still sound after M_t (-) U_t).
 *      - Tightened bucket bound: UB_b = (1/sqrt(d)) * sum_m min(box_arc_ub, r_q * r_k)
 *        with angle-arc AABB evaluation whenever half_span * |theta_m| < pi/2.
 *      - Gate rule:
 *          CERTIFIED (2):     g_b = 1 iff mean_logit + Delta_b <= UB_b.
 *          REM_CERTIFIED (3): g_b = 1 iff Delta_b <= rem_cap and
 *                             mean_logit + Delta_b <= UB_b, where
 *                             rem_cap = (m > 1) ? log(m) : 0.0.
 *          REM_COV1 (4):      Opt-in O(d) RoPE sinc-attenuated mean logit
 *                             (delta_b = 0, guarded <= UB_b) + exact-IE
 *                             diagonal Stein cross-moment sum_kv[i] clipped
 *                             to bucket-level [v_min, v_max].
 *
 * Zero external deps, AVX2 + scalar fallback guarded by
 * `#if defined(__AVX2__) && !defined(XENO_FORCE_SCALAR)`.
 * -Wall -Wextra -Werror -std=c99 -DNDEBUG -ffp-contract=off safe.
 */

#ifndef XENO_DYADIC_KV_H
#define XENO_DYADIC_KV_H

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__) && !defined(XENO_FORCE_SCALAR)
#include <immintrin.h>
#define XENO_DKV_USE_AVX2 1
#else
#define XENO_DKV_USE_AVX2 0
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * 1. Return Codes, Constants & Gate Modes
 * ========================================================================== */

#define XENO_DKV_OK          0
#define XENO_DKV_ERR_ARG    -1
#define XENO_DKV_ERR_NAN    -2
#define XENO_DKV_ERR_STATE  -3
#define XENO_DKV_ERR_OOM    -4

#define XENO_DKV_PI          3.14159265358979323846
#define XENO_DKV_HALF_PI     1.57079632679489661923
#define XENO_DKV_MAX_FOREST  64u

typedef enum {
    XENO_DKV_GATE_OFF           = 0,
    XENO_DKV_GATE_ALWAYS        = 1,
    XENO_DKV_GATE_CERTIFIED     = 2,
    XENO_DKV_GATE_REM_CERTIFIED = 3,
    XENO_DKV_GATE_REM_COV1      = 4
} XenoDkvGateMode;

/* ============================================================================
 * 2. Configuration & Data Structures
 * ========================================================================== */

typedef struct {
    uint32_t d;                      /* Head dimension (positive even) */
    uint32_t S;                      /* Sink token count (>= 0) */
    uint32_t B;                      /* Block size (> 0) */
    uint32_t W_B;                    /* Local window size in blocks (> 0) */
    uint32_t k;                      /* Top-k cold blocks to retrieve (>= 0) */
    double   rope_base;              /* Default 10000.0 if 0 when theta==NULL */
    const double *theta;             /* Optional [d/2] frequencies (copied) */
    int      use_quant;              /* 1: Q_nu on cold retrieved K/V & descriptors */
    int      use_retrieval;          /* 1: enable GQA block retrieval */
    int      use_memory;             /* 1: enable dyadic forest residual memory */
    int      gate_mode;              /* XenoDkvGateMode */
    int      subtract_quantized_mu;  /* 0: subtract exact mu_j from forest (default) */
    uint32_t quant_bits_kv;          /* Default 3 (supports 1..16) */
    uint32_t quant_bits_desc;        /* Default 4 (supports 1..16) */
} XenoDkvConfig;

typedef struct {
    uint32_t t;
    uint32_t S;
    uint32_t B;
    uint32_t W_B;
    uint32_t b_t;
    uint32_t s_t;
    uint32_t sink_end;      /* exclusive: min(S, t + 1) */
    uint32_t local_start;   /* s_t */
    uint32_t local_end;     /* exclusive: t + 1 if s_t <= t else s_t */
} XenoDkvPartition;

typedef struct {
    uint32_t level;
    uint32_t start;         /* inclusive */
    uint32_t end;           /* exclusive */
    uint64_t m;
    double  *sum_k;         /* [d] */
    double  *sum_v;         /* [d] */
    double   sum_p;
    double  *sum_k2;        /* [d] */
    double  *r_pair_max;    /* [d/2] SO(2)-invariant max pair norm */
    double  *k0_min;        /* [d] outward-rounded pre-RoPE AABB min */
    double  *k0_max;        /* [d] outward-rounded pre-RoPE AABB max */
    double  *sum_kv;        /* [d] optional exact-IE sum(k0_i * v_i) (mode 4) */
    double  *v_min;         /* [d] optional bucket value min (mode 4, IE-safe) */
    double  *v_max;         /* [d] optional bucket value max (mode 4, IE-safe) */
} XenoDkvBucket;

typedef struct {
    uint32_t start;         /* inclusive */
    uint32_t end;           /* exclusive */
    double  *desc;          /* [d] outer Pi_B(Q_4(mean_norm * mean_dir)) */
    double  *r_pair_max;    /* [d/2] outward-rounded max 2D pair norm */
    double  *k0_min;        /* [2 * n_low] outward-rounded pre-RoPE AABB min */
    double  *k0_max;        /* [2 * n_low] outward-rounded pre-RoPE AABB max */
} XenoDkvBlock;

typedef struct {
    uint32_t level;
    uint32_t start;
    uint32_t end;
    uint64_t m;
    double   mean_logit;
    double   delta_b;
    double   ub_b;
    double   min_raw_var;
    int      gate;
    double   logit_no_m;
} XenoDkvResidualInfo;

typedef struct {
    XenoDkvPartition partition;
    uint32_t  n_selected;
    uint32_t *selected_blocks;  /* [n_selected] block indices (sorted asc) */
    uint32_t  n_residuals;
    uint32_t  gates_active;
    uint32_t  gates_blocked;
    uint32_t  forest_size;
    uint64_t  mass_total;
    uint64_t  attended_entries;
    double    min_raw_var_global;
    double    max_delta_b;
    double    max_bucket_ub;
    double    max_block_ub;
    /* Optional per-residual diagnostics (populated if residuals_buf != NULL) */
    XenoDkvResidualInfo *residuals_buf;
    uint32_t  residuals_cap;
} XenoDkvStepStats;

typedef struct {
    XenoDkvConfig cfg;
    uint32_t  n_pairs;          /* d / 2 */
    uint32_t  n_low;            /* popcount of pair_mask */
    double   *theta;            /* [n_pairs] */
    uint8_t  *pair_mask;        /* [n_pairs] 1[theta_m * (B - 1) < pi/2] */
    int32_t  *pair_to_low;      /* [n_pairs] compact index or -1 */

    /* Token storage */
    uint32_t  len;
    uint32_t  cap;
    double   *k0_exact;         /* [cap * d] pre-RoPE FP64 exact keys */
    double   *v_exact;          /* [cap * d] FP64 exact values */
    float    *k0_q;             /* [cap * d] Q_nu pre-RoPE keys (or exact f32) */
    float    *v_q;              /* [cap * d] Q_nu values (or exact f32) */

    /* Cold block descriptors & sound bounds */
    uint32_t      n_blocks;
    uint32_t      cap_blocks;
    XenoDkvBlock *blocks;       /* [cap_blocks] dense index 0..n_blocks-1 */

    /* Online binary-carry dyadic merge forest M_t */
    uint32_t      evicted_upto;
    uint32_t      forest_len;
    XenoDkvBucket forest[XENO_DKV_MAX_FOREST];
} XenoDkvCache;

/* ============================================================================
 * 3. Low-Level FP64 Math Helpers (AVX2 + Scalar Fallback, No FMA)
 * ========================================================================== */

static inline double xeno_dkv_dot_f64(const double *a, const double *b, uint32_t d) {
    double acc = 0.0;
    uint32_t i = 0u;
#if XENO_DKV_USE_AVX2
    __m256d s0 = _mm256_setzero_pd();
    __m256d s1 = _mm256_setzero_pd();
    for (; i + 8u <= d; i += 8u) {
        __m256d a0 = _mm256_loadu_pd(a + i);
        __m256d b0 = _mm256_loadu_pd(b + i);
        __m256d a1 = _mm256_loadu_pd(a + i + 4u);
        __m256d b1 = _mm256_loadu_pd(b + i + 4u);
        s0 = _mm256_add_pd(s0, _mm256_mul_pd(a0, b0));
        s1 = _mm256_add_pd(s1, _mm256_mul_pd(a1, b1));
    }
    s0 = _mm256_add_pd(s0, s1);
    double tmp[4];
    _mm256_storeu_pd(tmp, s0);
    acc = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
#endif
    for (; i < d; ++i) {
        acc += a[i] * b[i];
    }
    return acc;
}

static inline int xeno_dkv_all_finite_f32(const float *x, uint32_t n) {
    for (uint32_t i = 0u; i < n; ++i) {
        if (!isfinite(x[i])) return 0;
    }
    return 1;
}

static inline int xeno_dkv_all_finite_f64(const double *x, uint32_t n) {
    for (uint32_t i = 0u; i < n; ++i) {
        if (!isfinite(x[i])) return 0;
    }
    return 1;
}

static inline double xeno_dkv_outward_up(double x) {
    if (!isfinite(x)) return x;
    return x + fabs(x) * 1e-12 + 1e-12;
}

static inline double xeno_dkv_outward_down(double x) {
    if (!isfinite(x)) return x;
    return x - fabs(x) * 1e-12 - 1e-12;
}

static inline double xeno_dkv_sinc_f64(double x) {
    return (fabs(x) > 1e-12) ? (sin(x) / x) : 1.0;
}

/* Exact interleaved 2D RoPE rotation R(pos) in SO(d). In-place safe. */
static inline void xeno_dkv_apply_rope_f64(
    const double *x,
    double        pos,
    const double *theta,
    uint32_t      n_pairs,
    double       *out
) {
    for (uint32_t m = 0u; m < n_pairs; ++m) {
        const double ang = pos * theta[m];
        const double c = cos(ang);
        const double s = sin(ang);
        const uint32_t i = 2u * m;
        const double x0 = x[i];
        const double x1 = x[i + 1u];
        out[i]      = c * x0 - s * x1;
        out[i + 1u] = s * x0 + c * x1;
    }
}

/* Exact projection Pi_B = direct_sum_m 1[theta_m*(B-1) < pi/2] I_2. In-place safe. */
static inline void xeno_dkv_project_pi_b_f64(
    const double  *x,
    const uint8_t *pair_mask,
    uint32_t       n_pairs,
    double        *out
) {
    for (uint32_t m = 0u; m < n_pairs; ++m) {
        const uint32_t i = 2u * m;
        if (pair_mask[m]) {
            out[i]      = x[i];
            out[i + 1u] = x[i + 1u];
        } else {
            out[i]      = 0.0;
            out[i + 1u] = 0.0;
        }
    }
}

/* Uniform scalar quantizer Q_nu (constant-vector safe when x_max == x_min). */
static inline int xeno_dkv_quantize_uniform_f64(
    const double *x,
    uint32_t      d,
    uint32_t      nu,
    double       *out
) {
    if (!x || !out || d == 0u || nu == 0u || nu > 16u) return XENO_DKV_ERR_ARG;
    double x_min = x[0];
    double x_max = x[0];
    for (uint32_t i = 1u; i < d; ++i) {
        if (x[i] < x_min) x_min = x[i];
        if (x[i] > x_max) x_max = x[i];
    }
    if (x_max == x_min) {
        if (out != x) memcpy(out, x, (size_t)d * sizeof(double));
        return XENO_DKV_OK;
    }
    const double levels = (double)((1u << nu) - 1u);
    const double delta = (x_max - x_min) / levels;
    const double inv_delta = 1.0 / delta;
    for (uint32_t i = 0u; i < d; ++i) {
        double q = floor((x[i] - x_min) * inv_delta + 0.5);
        if (q < 0.0) q = 0.0;
        else if (q > levels) q = levels;
        out[i] = delta * q + x_min;
    }
    return XENO_DKV_OK;
}

/* ============================================================================
 * 4. Partition & Compacted Position Map
 * ========================================================================== */

static inline int xeno_dkv_compute_partition(
    uint32_t          t,
    uint32_t          S,
    uint32_t          B,
    uint32_t          W_B,
    XenoDkvPartition *out
) {
    if (!out || B == 0u || W_B == 0u) return XENO_DKV_ERR_ARG;
    const uint32_t rel = (t > S) ? (t - S) : 0u;
    const uint32_t q_blk = (rel / B) + 1u;
    const uint32_t keep = (q_blk < W_B) ? q_blk : W_B;
    const uint32_t b_t = q_blk - keep;
    if (b_t > (UINT32_MAX - S) / B) return XENO_DKV_ERR_ARG;
    const uint32_t s_t = S + b_t * B;

    out->t = t;
    out->S = S;
    out->B = B;
    out->W_B = W_B;
    out->b_t = b_t;
    out->s_t = s_t;
    out->sink_end = (S < t + 1u) ? S : (t + 1u);
    out->local_start = s_t;
    out->local_end = (s_t <= t) ? (t + 1u) : s_t;
    return XENO_DKV_OK;
}

static inline uint32_t xeno_dkv_hot_count(const XenoDkvPartition *p) {
    return p->sink_end + (p->local_end - p->local_start);
}

/* Compacted position map p_tilde_t(j) for any j in H_t U U_t.
 * Guarantee: p_tilde_t(j) < S + (k + W_B) * B and
 *            p_tilde_t(t) - p_tilde_t(j) == t - j on [s_t, t]. */
static inline uint32_t xeno_dkv_pos_tilde_local(
    const XenoDkvPartition *p,
    uint32_t                n_selected,
    uint32_t                j
) {
    return p->S + n_selected * p->B + (j - p->s_t);
}

static inline uint32_t xeno_dkv_pos_tilde_block_tok(
    const XenoDkvPartition *p,
    uint32_t                rank_in_selected,
    uint32_t                offset_in_block
) {
    return p->S + rank_in_selected * p->B + offset_in_block;
}

/* ============================================================================
 * 5. Sound Upper Bounds (Pre-RoPE Pi_B-Split Block Bound & SO(2) Bucket Bound)
 * ========================================================================== */

/* Exact max_{alpha in [-delta, delta]} (a*cos(alpha) + b*sin(alpha)), 0 <= delta < pi/2. */
static inline double xeno_dkv_max_sinusoid_arc(double a, double b, double delta) {
    const double R = sqrt(a * a + b * b);
    if (R == 0.0) return 0.0;
    const double gamma = atan2(b, a);
    if (fabs(gamma) <= delta) return R;
    const double cd = cos(delta);
    const double sd = sin(delta);
    const double e1 = a * cd + b * sd;
    const double e2 = a * cd - b * sd;
    return (e1 > e2) ? e1 : e2;
}

/* Certified Upgrade 1: Pre-RoPE Pi_B-Split Sound Block Upper Bound.
 * Returns UB_block(q_t, b) >= max_{j in b} <q_t, k_j> / sqrt(d) with 0 false negatives.
 * Low-freq pairs use exact 1D angle-arc over the 4 corners of the outward-rounded
 * pre-RoPE AABB (retaining the 1D RoPE carrier sinusoid — Negative Control #3).
 * High-freq pairs use exact SO(2)-invariant 2D pair norm r_pair_max[m]. */
static inline double xeno_dkv_block_ub(
    const XenoDkvCache *cache,
    const XenoDkvBlock *blk,
    const double       *q0_t,
    uint32_t            t
) {
    const uint32_t n_pairs = cache->n_pairs;
    const double inv_sqrt_d = 1.0 / sqrt((double)cache->cfg.d);
    const double j_mid = 0.5 * (double)(blk->start + blk->end - 1u);
    const double half_span = 0.5 * (double)(blk->end - 1u - blk->start);
    double ub_sum = 0.0;

    for (uint32_t m = 0u; m < n_pairs; ++m) {
        const uint32_t i = 2u * m;
        const double q0r = q0_t[i];
        const double q0i = q0_t[i + 1u];
        const double r_q = sqrt(q0r * q0r + q0i * q0i);
        const double r_k = blk->r_pair_max[m];
        const double so2_ub = r_q * r_k;
        double pair_ub = so2_ub;

        const int32_t li = cache->pair_to_low[m];
        if (li >= 0 && r_q > 0.0) {
            const uint32_t idx = (uint32_t)li * 2u;
            const double lo0 = blk->k0_min[idx];
            const double hi0 = blk->k0_max[idx];
            const double lo1 = blk->k0_min[idx + 1u];
            const double hi1 = blk->k0_max[idx + 1u];
            const double th = cache->theta[m];
            const double delta = half_span * th;

            /* Rotate q0_t into the reference frame of block midpoint j_mid:
             * qt = R(t - j_mid) q0_t; then <q_t, k_j> = <R(-(j - j_mid)) qt, k_j^(0)>. */
            const double ang = ((double)t - j_mid) * th;
            const double ca = cos(ang);
            const double sa = sin(ang);
            const double qt0 = ca * q0r - sa * q0i;
            const double qt1 = sa * q0r + ca * q0i;

            double box_ub;
            if (delta == 0.0) {
                const double t0 = (qt0 >= 0.0) ? (qt0 * hi0) : (qt0 * lo0);
                const double t1 = (qt1 >= 0.0) ? (qt1 * hi1) : (qt1 * lo1);
                box_ub = t0 + t1;
            } else {
                const double vs[4][2] = {
                    { lo0, lo1 }, { lo0, hi1 }, { hi0, lo1 }, { hi0, hi1 }
                };
                box_ub = -DBL_MAX;
                for (int c = 0; c < 4; ++c) {
                    const double v0 = vs[c][0];
                    const double v1 = vs[c][1];
                    const double a = qt0 * v0 + qt1 * v1;
                    const double b = qt1 * v0 - qt0 * v1;
                    const double cu = xeno_dkv_max_sinusoid_arc(a, b, delta);
                    if (cu > box_ub) box_ub = cu;
                }
            }
            if (box_ub < pair_ub) pair_ub = box_ub;
        }

        const double th_abs = fabs(cache->theta[m]);
        const double slack = (1e-11 + 1e-14 * ((double)t * th_abs + 1.0)) * r_q * (r_k + 1.0) + 1e-12;
        ub_sum += pair_ub + slack;
    }
    const double ub = ub_sum * inv_sqrt_d;
    return ub + fabs(ub) * 1e-12 + 1e-12;
}

/* Certified Upgrade 2: Tightened AABB-Arc Intersected with SO(2)-Invariant Bucket UB_b.
 * Valid across arbitrary bucket spans 2^l and after inclusion-exclusion M_t (-) U_t. */
static inline double xeno_dkv_bucket_ub(
    const XenoDkvCache  *cache,
    const XenoDkvBucket *bucket,
    const double        *q0_t,
    uint32_t             t
) {
    const uint32_t n_pairs = cache->n_pairs;
    const double inv_sqrt_d = 1.0 / sqrt((double)cache->cfg.d);
    const double j_mid = 0.5 * ((double)bucket->start + (double)(bucket->end - 1u));
    const double half_span = 0.5 * (double)(bucket->end - 1u - bucket->start);
    const int has_aabb = (bucket->k0_min != NULL && bucket->k0_max != NULL);
    double sum = 0.0;
    for (uint32_t m = 0u; m < n_pairs; ++m) {
        const uint32_t i = 2u * m;
        const double q0r = q0_t[i];
        const double q0i = q0_t[i + 1u];
        const double r_q = sqrt(q0r * q0r + q0i * q0i);
        const double r_k = bucket->r_pair_max[m];
        const double so2_ub = r_q * r_k;
        double pair_ub = so2_ub;

        const double th = cache->theta[m];
        const double th_abs = fabs(th);
        const double delta = half_span * th_abs;
        if (has_aabb && r_q > 0.0 && delta < XENO_DKV_HALF_PI) {
            const double lo0 = bucket->k0_min[i];
            const double hi0 = bucket->k0_max[i];
            const double lo1 = bucket->k0_min[i + 1u];
            const double hi1 = bucket->k0_max[i + 1u];
            const double ang = ((double)t - j_mid) * th;
            const double ca = cos(ang);
            const double sa = sin(ang);
            const double qt0 = ca * q0r - sa * q0i;
            const double qt1 = sa * q0r + ca * q0i;

            double box_ub;
            if (delta == 0.0) {
                const double t0 = (qt0 >= 0.0) ? (qt0 * hi0) : (qt0 * lo0);
                const double t1 = (qt1 >= 0.0) ? (qt1 * hi1) : (qt1 * lo1);
                box_ub = t0 + t1;
            } else {
                const double vs[4][2] = {
                    { lo0, lo1 }, { lo0, hi1 }, { hi0, lo1 }, { hi0, hi1 }
                };
                box_ub = -DBL_MAX;
                for (int c = 0; c < 4; ++c) {
                    const double v0 = vs[c][0];
                    const double v1 = vs[c][1];
                    const double a = qt0 * v0 + qt1 * v1;
                    const double b = qt1 * v0 - qt0 * v1;
                    const double cu = xeno_dkv_max_sinusoid_arc(a, b, delta);
                    if (cu > box_ub) box_ub = cu;
                }
            }
            if (box_ub < pair_ub) pair_ub = box_ub;
        }

        const double slack = (1e-11 + 1e-14 * ((double)t * th_abs + 1.0)) * r_q * (r_k + 1.0) + 1e-12;
        sum += pair_ub + slack;
    }
    const double ub = sum * inv_sqrt_d;
    return ub + fabs(ub) * 1e-12 + 1e-12;
}

/* ============================================================================
 * 6. Internal Lifecycle & Memory Helpers
 * ========================================================================== */

static inline void xeno_dkv_bucket_free(XenoDkvBucket *b) {
    if (!b) return;
    free(b->sum_k);
    free(b->sum_v);
    free(b->sum_k2);
    free(b->r_pair_max);
    free(b->k0_min);
    free(b->k0_max);
    free(b->sum_kv);
    free(b->v_min);
    free(b->v_max);
    memset(b, 0, sizeof(*b));
}

static inline void xeno_dkv_block_free(XenoDkvBlock *b) {
    if (!b) return;
    free(b->desc);
    free(b->r_pair_max);
    free(b->k0_min);
    free(b->k0_max);
    memset(b, 0, sizeof(*b));
}

static inline void xeno_dkv_free(XenoDkvCache *cache) {
    if (!cache) return;
    free(cache->theta);
    free(cache->pair_mask);
    free(cache->pair_to_low);
    free(cache->k0_exact);
    free(cache->v_exact);
    free(cache->k0_q);
    free(cache->v_q);
    if (cache->blocks) {
        for (uint32_t i = 0u; i < cache->n_blocks; ++i) {
            xeno_dkv_block_free(&cache->blocks[i]);
        }
        free(cache->blocks);
    }
    for (uint32_t i = 0u; i < cache->forest_len; ++i) {
        xeno_dkv_bucket_free(&cache->forest[i]);
    }
    memset(cache, 0, sizeof(*cache));
}

static inline int xeno_dkv_init(XenoDkvCache *cache, const XenoDkvConfig *cfg_in) {
    if (!cache || !cfg_in) return XENO_DKV_ERR_ARG;
    memset(cache, 0, sizeof(*cache));

    XenoDkvConfig cfg = *cfg_in;
    if (cfg.d == 0u || (cfg.d & 1u) != 0u || cfg.B == 0u || cfg.W_B == 0u) {
        return XENO_DKV_ERR_ARG;
    }
    if (cfg.d > 16384u) return XENO_DKV_ERR_ARG;
    if (cfg.gate_mode < XENO_DKV_GATE_OFF ||
        cfg.gate_mode > XENO_DKV_GATE_REM_COV1) {
        return XENO_DKV_ERR_ARG;
    }
    if (cfg.quant_bits_kv == 0u) cfg.quant_bits_kv = 3u;
    if (cfg.quant_bits_desc == 0u) cfg.quant_bits_desc = 4u;
    if (cfg.quant_bits_kv > 16u || cfg.quant_bits_desc > 16u) return XENO_DKV_ERR_ARG;

    if (cfg.theta == NULL) {
        if (cfg.rope_base == 0.0) cfg.rope_base = 10000.0;
        if (!(cfg.rope_base > 0.0) || !isfinite(cfg.rope_base)) return XENO_DKV_ERR_ARG;
    }
    cfg.theta = NULL; /* owned copy below */

    const uint32_t n_pairs = cfg.d >> 1;
    cache->cfg = cfg;
    cache->n_pairs = n_pairs;
    cache->theta = (double *)malloc((size_t)n_pairs * sizeof(double));
    cache->pair_mask = (uint8_t *)malloc((size_t)n_pairs);
    cache->pair_to_low = (int32_t *)malloc((size_t)n_pairs * sizeof(int32_t));
    if (!cache->theta || !cache->pair_mask || !cache->pair_to_low) {
        xeno_dkv_free(cache);
        return XENO_DKV_ERR_OOM;
    }

    if (cfg_in->theta != NULL) {
        if (!xeno_dkv_all_finite_f64(cfg_in->theta, n_pairs)) {
            xeno_dkv_free(cache);
            return XENO_DKV_ERR_NAN;
        }
        memcpy(cache->theta, cfg_in->theta, (size_t)n_pairs * sizeof(double));
    } else {
        for (uint32_t m = 0u; m < n_pairs; ++m) {
            cache->theta[m] = pow(cfg.rope_base, (-2.0 * (double)m) / (double)cfg.d);
        }
    }

    uint32_t n_low = 0u;
    const double span = (double)(cfg.B - 1u);
    for (uint32_t m = 0u; m < n_pairs; ++m) {
        if (fabs(cache->theta[m]) * span < XENO_DKV_HALF_PI) {
            cache->pair_mask[m] = 1u;
            cache->pair_to_low[m] = (int32_t)n_low;
            n_low++;
        } else {
            cache->pair_mask[m] = 0u;
            cache->pair_to_low[m] = -1;
        }
    }
    cache->n_low = n_low;
    cache->evicted_upto = cfg.S;
    return XENO_DKV_OK;
}

static inline int xeno_dkv_ensure_tok_cap(XenoDkvCache *cache, uint32_t need) {
    if (need <= cache->cap) return XENO_DKV_OK;
    uint32_t ncap = cache->cap ? cache->cap : 64u;
    while (ncap < need) {
        if (ncap > UINT32_MAX / 2u) { ncap = need; break; }
        ncap *= 2u;
    }
    const size_t d = (size_t)cache->cfg.d;
    if ((size_t)ncap > SIZE_MAX / (d * sizeof(double))) return XENO_DKV_ERR_OOM;

    double *nk0 = (double *)realloc(cache->k0_exact, (size_t)ncap * d * sizeof(double));
    if (!nk0) return XENO_DKV_ERR_OOM;
    cache->k0_exact = nk0;

    double *nv = (double *)realloc(cache->v_exact, (size_t)ncap * d * sizeof(double));
    if (!nv) return XENO_DKV_ERR_OOM;
    cache->v_exact = nv;

    float *nkq = (float *)realloc(cache->k0_q, (size_t)ncap * d * sizeof(float));
    if (!nkq) return XENO_DKV_ERR_OOM;
    cache->k0_q = nkq;

    float *nvq = (float *)realloc(cache->v_q, (size_t)ncap * d * sizeof(float));
    if (!nvq) return XENO_DKV_ERR_OOM;
    cache->v_q = nvq;

    cache->cap = ncap;
    return XENO_DKV_OK;
}

static inline int xeno_dkv_push_forest_token(XenoDkvCache *cache, uint32_t j) {
    if (cache->forest_len >= XENO_DKV_MAX_FOREST) return XENO_DKV_ERR_STATE;
    const uint32_t d = cache->cfg.d;
    const uint32_t np = cache->n_pairs;
    const double *k0 = cache->k0_exact + (size_t)j * (size_t)d;
    const double *v  = cache->v_exact  + (size_t)j * (size_t)d;

    XenoDkvBucket b;
    memset(&b, 0, sizeof(b));
    b.level = 0u;
    b.start = j;
    b.end = j + 1u;
    b.m = 1u;
    b.sum_p = (double)j;
    b.sum_k = (double *)malloc((size_t)d * sizeof(double));
    b.sum_v = (double *)malloc((size_t)d * sizeof(double));
    b.sum_k2 = (double *)malloc((size_t)d * sizeof(double));
    b.r_pair_max = (double *)malloc((size_t)np * sizeof(double));
    b.k0_min = (double *)malloc((size_t)d * sizeof(double));
    b.k0_max = (double *)malloc((size_t)d * sizeof(double));
    if (cache->cfg.gate_mode == XENO_DKV_GATE_REM_COV1) {
        b.sum_kv = (double *)malloc((size_t)d * sizeof(double));
        b.v_min  = (double *)malloc((size_t)d * sizeof(double));
        b.v_max  = (double *)malloc((size_t)d * sizeof(double));
    }
    if (!b.sum_k || !b.sum_v || !b.sum_k2 || !b.r_pair_max || !b.k0_min || !b.k0_max ||
        (cache->cfg.gate_mode == XENO_DKV_GATE_REM_COV1 && (!b.sum_kv || !b.v_min || !b.v_max))) {
        xeno_dkv_bucket_free(&b);
        return XENO_DKV_ERR_OOM;
    }
    for (uint32_t i = 0u; i < d; ++i) {
        b.sum_k[i] = k0[i];
        b.sum_v[i] = v[i];
        b.sum_k2[i] = k0[i] * k0[i];
        b.k0_min[i] = xeno_dkv_outward_down(k0[i]);
        b.k0_max[i] = xeno_dkv_outward_up(k0[i]);
        if (b.sum_kv) {
            b.sum_kv[i] = k0[i] * v[i];
            b.v_min[i]  = v[i];
            b.v_max[i]  = v[i];
        }
    }
    for (uint32_t m = 0u; m < np; ++m) {
        const uint32_t i = 2u * m;
        const double rn = sqrt(k0[i] * k0[i] + k0[i + 1u] * k0[i + 1u]);
        b.r_pair_max[m] = xeno_dkv_outward_up(rn);
    }

    cache->forest[cache->forest_len++] = b;
    while (cache->forest_len >= 2u &&
           cache->forest[cache->forest_len - 1u].level ==
           cache->forest[cache->forest_len - 2u].level) {
        XenoDkvBucket *left  = &cache->forest[cache->forest_len - 2u];
        XenoDkvBucket *right = &cache->forest[cache->forest_len - 1u];
        left->level += 1u;
        left->end = right->end;
        left->m += right->m;
        left->sum_p += right->sum_p;
        for (uint32_t i = 0u; i < d; ++i) {
            left->sum_k[i]  += right->sum_k[i];
            left->sum_v[i]  += right->sum_v[i];
            left->sum_k2[i] += right->sum_k2[i];
            if (right->k0_min[i] < left->k0_min[i]) left->k0_min[i] = right->k0_min[i];
            if (right->k0_max[i] > left->k0_max[i]) left->k0_max[i] = right->k0_max[i];
            if (left->sum_kv && right->sum_kv) {
                left->sum_kv[i] += right->sum_kv[i];
                if (right->v_min[i] < left->v_min[i]) left->v_min[i] = right->v_min[i];
                if (right->v_max[i] > left->v_max[i]) left->v_max[i] = right->v_max[i];
            }
        }
        for (uint32_t m = 0u; m < np; ++m) {
            if (right->r_pair_max[m] > left->r_pair_max[m]) {
                left->r_pair_max[m] = right->r_pair_max[m];
            }
        }
        xeno_dkv_bucket_free(right);
        cache->forest_len--;
    }
    return XENO_DKV_OK;
}

static inline int xeno_dkv_build_block(XenoDkvCache *cache, uint32_t b_start, uint32_t b_end) {
    if (cache->n_blocks >= cache->cap_blocks) {
        uint32_t ncap = cache->cap_blocks ? cache->cap_blocks * 2u : 16u;
        XenoDkvBlock *nb = (XenoDkvBlock *)realloc(
            cache->blocks, (size_t)ncap * sizeof(XenoDkvBlock)
        );
        if (!nb) return XENO_DKV_ERR_OOM;
        cache->blocks = nb;
        cache->cap_blocks = ncap;
    }

    const uint32_t d = cache->cfg.d;
    const uint32_t np = cache->n_pairs;
    const uint32_t n_low = cache->n_low;
    const uint32_t n = b_end - b_start;

    XenoDkvBlock blk;
    memset(&blk, 0, sizeof(blk));
    blk.start = b_start;
    blk.end = b_end;
    blk.desc = (double *)calloc((size_t)d, sizeof(double));
    blk.r_pair_max = (double *)calloc((size_t)np, sizeof(double));
    if (n_low > 0u) {
        blk.k0_min = (double *)malloc((size_t)n_low * 2u * sizeof(double));
        blk.k0_max = (double *)malloc((size_t)n_low * 2u * sizeof(double));
    }
    double *sum_dir = (double *)calloc((size_t)d, sizeof(double));
    double *u_buf = (double *)malloc((size_t)d * sizeof(double));
    if (!blk.desc || !blk.r_pair_max || !sum_dir || !u_buf ||
        (n_low > 0u && (!blk.k0_min || !blk.k0_max))) {
        free(sum_dir);
        free(u_buf);
        xeno_dkv_block_free(&blk);
        return XENO_DKV_ERR_OOM;
    }

    for (uint32_t li = 0u; li < n_low; ++li) {
        blk.k0_min[2u * li]      = DBL_MAX;
        blk.k0_min[2u * li + 1u] = DBL_MAX;
        blk.k0_max[2u * li]      = -DBL_MAX;
        blk.k0_max[2u * li + 1u] = -DBL_MAX;
    }

    double sum_norm = 0.0;
    for (uint32_t j = b_start; j < b_end; ++j) {
        const double *k0 = cache->k0_exact + (size_t)j * (size_t)d;
        xeno_dkv_project_pi_b_f64(k0, cache->pair_mask, np, u_buf);
        const double nrm = sqrt(xeno_dkv_dot_f64(u_buf, u_buf, d));
        sum_norm += nrm;
        if (nrm > 0.0) {
            const double inv_n = 1.0 / nrm;
            for (uint32_t i = 0u; i < d; ++i) {
                sum_dir[i] += u_buf[i] * inv_n;
            }
        }
        for (uint32_t m = 0u; m < np; ++m) {
            const uint32_t i = 2u * m;
            const double c0 = k0[i];
            const double c1 = k0[i + 1u];
            const double rn = sqrt(c0 * c0 + c1 * c1);
            if (rn > blk.r_pair_max[m]) blk.r_pair_max[m] = rn;
            const int32_t li = cache->pair_to_low[m];
            if (li >= 0) {
                const uint32_t idx = (uint32_t)li * 2u;
                if (c0 < blk.k0_min[idx])      blk.k0_min[idx] = c0;
                if (c0 > blk.k0_max[idx])      blk.k0_max[idx] = c0;
                if (c1 < blk.k0_min[idx + 1u]) blk.k0_min[idx + 1u] = c1;
                if (c1 > blk.k0_max[idx + 1u]) blk.k0_max[idx + 1u] = c1;
            }
        }
    }

    /* Outward-round stored bounds */
    for (uint32_t m = 0u; m < np; ++m) {
        blk.r_pair_max[m] = xeno_dkv_outward_up(blk.r_pair_max[m]);
    }
    for (uint32_t li = 0u; li < n_low * 2u; ++li) {
        blk.k0_min[li] = xeno_dkv_outward_down(blk.k0_min[li]);
        blk.k0_max[li] = xeno_dkv_outward_up(blk.k0_max[li]);
    }

    const double inv_cnt = 1.0 / (double)n;
    const double mean_norm = sum_norm * inv_cnt;
    for (uint32_t i = 0u; i < d; ++i) {
        u_buf[i] = mean_norm * (sum_dir[i] * inv_cnt);
    }
    if (cache->cfg.use_quant) {
        /* Outer Pi_B removes non-zero quantization grid offset on masked-out dims */
        xeno_dkv_quantize_uniform_f64(u_buf, d, cache->cfg.quant_bits_desc, u_buf);
    }
    xeno_dkv_project_pi_b_f64(u_buf, cache->pair_mask, np, blk.desc);

    free(sum_dir);
    free(u_buf);
    cache->blocks[cache->n_blocks++] = blk;
    return XENO_DKV_OK;
}

/* ============================================================================
 * 7. Online Push & GQA Query
 * ========================================================================== */

static inline int xeno_dkv_push(
    XenoDkvCache *cache,
    const float  *k_t,
    const float  *v_t,
    uint32_t     *out_t
) {
    if (!cache || !cache->theta || !k_t || !v_t) return XENO_DKV_ERR_ARG;
    const uint32_t d = cache->cfg.d;
    if (!xeno_dkv_all_finite_f32(k_t, d) || !xeno_dkv_all_finite_f32(v_t, d)) {
        return XENO_DKV_ERR_NAN;
    }
    if (cache->len == UINT32_MAX) return XENO_DKV_ERR_STATE;

    int rc = xeno_dkv_ensure_tok_cap(cache, cache->len + 1u);
    if (rc != XENO_DKV_OK) return rc;

    double *tmp_in = (double *)malloc((size_t)d * sizeof(double));
    double *tmp_q  = (double *)malloc((size_t)d * sizeof(double));
    if (!tmp_in || !tmp_q) {
        free(tmp_in);
        free(tmp_q);
        return XENO_DKV_ERR_OOM;
    }

    const uint32_t t = cache->len;
    double *k0_dst = cache->k0_exact + (size_t)t * (size_t)d;
    double *v_dst  = cache->v_exact  + (size_t)t * (size_t)d;
    float  *kq_dst = cache->k0_q     + (size_t)t * (size_t)d;
    float  *vq_dst = cache->v_q      + (size_t)t * (size_t)d;

    for (uint32_t i = 0u; i < d; ++i) {
        tmp_in[i] = (double)k_t[i];
        v_dst[i]  = (double)v_t[i];
    }
    xeno_dkv_apply_rope_f64(tmp_in, -(double)t, cache->theta, cache->n_pairs, k0_dst);

    if (cache->cfg.use_quant) {
        xeno_dkv_quantize_uniform_f64(k0_dst, d, cache->cfg.quant_bits_kv, tmp_q);
        for (uint32_t i = 0u; i < d; ++i) kq_dst[i] = (float)tmp_q[i];
        xeno_dkv_quantize_uniform_f64(v_dst, d, cache->cfg.quant_bits_kv, tmp_q);
        for (uint32_t i = 0u; i < d; ++i) vq_dst[i] = (float)tmp_q[i];
    } else {
        for (uint32_t i = 0u; i < d; ++i) {
            kq_dst[i] = (float)k0_dst[i];
            vq_dst[i] = (float)v_dst[i];
        }
    }

    free(tmp_in);
    free(tmp_q);
    cache->len = t + 1u;

    XenoDkvPartition part;
    rc = xeno_dkv_compute_partition(t, cache->cfg.S, cache->cfg.B, cache->cfg.W_B, &part);
    if (rc != XENO_DKV_OK) return rc;

    while (cache->evicted_upto < part.s_t) {
        rc = xeno_dkv_push_forest_token(cache, cache->evicted_upto);
        if (rc != XENO_DKV_OK) return rc;
        cache->evicted_upto++;
    }
    while (cache->n_blocks < part.b_t) {
        const uint32_t bs = cache->cfg.S + cache->n_blocks * cache->cfg.B;
        rc = xeno_dkv_build_block(cache, bs, bs + cache->cfg.B);
        if (rc != XENO_DKV_OK) return rc;
    }

    if (out_t) *out_t = t;
    return XENO_DKV_OK;
}

typedef struct {
    uint32_t blk_idx;
    double   score;
} XenoDkvScoredBlk;

static inline int xeno_dkv_cmp_score_desc(const void *a, const void *b) {
    const XenoDkvScoredBlk *sa = (const XenoDkvScoredBlk *)a;
    const XenoDkvScoredBlk *sb = (const XenoDkvScoredBlk *)b;
    if (sa->score > sb->score) return -1;
    if (sa->score < sb->score) return 1;
    if (sa->blk_idx < sb->blk_idx) return -1;
    if (sa->blk_idx > sb->blk_idx) return 1;
    return 0;
}

static inline int xeno_dkv_cmp_u32_asc(const void *a, const void *b) {
    const uint32_t ua = *(const uint32_t *)a;
    const uint32_t ub = *(const uint32_t *)b;
    return (ua > ub) - (ua < ub);
}

static inline int xeno_dkv_query(
    const XenoDkvCache *cache,
    const float        *q_heads_t,  /* [n_q * d] */
    uint32_t            n_q,
    int64_t             t_opt,      /* -1 for most recently pushed token */
    float              *out_y,      /* [n_q * d] */
    XenoDkvStepStats   *stats       /* optional */
) {
    if (!cache || !cache->theta || !q_heads_t || !out_y || n_q == 0u) {
        return XENO_DKV_ERR_ARG;
    }
    if (cache->len == 0u) return XENO_DKV_ERR_STATE;
    const uint32_t t = (t_opt < 0) ? (cache->len - 1u) : (uint32_t)t_opt;
    if (t_opt < -1 || t_opt >= (int64_t)cache->len) return XENO_DKV_ERR_STATE;

    const uint32_t d = cache->cfg.d;
    const uint32_t np = cache->n_pairs;
    if (n_q > SIZE_MAX / (size_t)d) return XENO_DKV_ERR_ARG;
    if (!xeno_dkv_all_finite_f32(q_heads_t, n_q * d)) return XENO_DKV_ERR_NAN;

    XenoDkvPartition part;
    int rc = xeno_dkv_compute_partition(t, cache->cfg.S, cache->cfg.B, cache->cfg.W_B, &part);
    if (rc != XENO_DKV_OK) return rc;

    const double inv_sqrt_d = 1.0 / sqrt((double)d);

    /* Derotate query heads q0_h = R(-t) q_h */
    double *q0_all = (double *)malloc((size_t)n_q * (size_t)d * sizeof(double));
    double *tmp_d  = (double *)malloc((size_t)d * sizeof(double));
    if (!q0_all || !tmp_d) {
        free(q0_all);
        free(tmp_d);
        return XENO_DKV_ERR_OOM;
    }
    for (uint32_t h = 0u; h < n_q; ++h) {
        const float *qh = q_heads_t + (size_t)h * (size_t)d;
        for (uint32_t i = 0u; i < d; ++i) tmp_d[i] = (double)qh[i];
        xeno_dkv_apply_rope_f64(tmp_d, -(double)t, cache->theta, np, q0_all + (size_t)h * (size_t)d);
    }

    /* GQA max-pool block selection B_t */
    uint32_t n_sel = 0u;
    uint32_t *sel_idx = NULL;
    double max_block_ub = -DBL_MAX;
    if (cache->cfg.use_retrieval && cache->cfg.k > 0u && part.b_t > 0u) {
        XenoDkvScoredBlk *scored = (XenoDkvScoredBlk *)malloc((size_t)part.b_t * sizeof(XenoDkvScoredBlk));
        if (!scored) {
            free(q0_all);
            free(tmp_d);
            return XENO_DKV_ERR_OOM;
        }
        for (uint32_t bi = 0u; bi < part.b_t; ++bi) {
            const XenoDkvBlock *blk = &cache->blocks[bi];
            double best = -DBL_MAX;
            for (uint32_t h = 0u; h < n_q; ++h) {
                const double s = xeno_dkv_dot_f64(q0_all + (size_t)h * (size_t)d, blk->desc, d);
                if (s > best) best = s;
                const double ub = xeno_dkv_block_ub(cache, blk, q0_all + (size_t)h * (size_t)d, t);
                if (ub > max_block_ub) max_block_ub = ub;
            }
            scored[bi].blk_idx = bi;
            scored[bi].score = best;
        }
        qsort(scored, (size_t)part.b_t, sizeof(XenoDkvScoredBlk), xeno_dkv_cmp_score_desc);
        n_sel = (cache->cfg.k < part.b_t) ? cache->cfg.k : part.b_t;
        sel_idx = (uint32_t *)malloc((size_t)n_sel * sizeof(uint32_t));
        if (!sel_idx) {
            free(scored);
            free(q0_all);
            free(tmp_d);
            return XENO_DKV_ERR_OOM;
        }
        for (uint32_t r = 0u; r < n_sel; ++r) sel_idx[r] = scored[r].blk_idx;
        qsort(sel_idx, (size_t)n_sel, sizeof(uint32_t), xeno_dkv_cmp_u32_asc);
        free(scored);
    }
    if (max_block_ub == -DBL_MAX) max_block_ub = 0.0;

    /* Determine p_tilde_t(t) */
    const uint32_t p_t_tilde = (part.s_t <= t)
        ? xeno_dkv_pos_tilde_local(&part, n_sel, t)
        : t;

    /* Materialize discrete token count & vectors (hot + retrieved) */
    const uint32_t n_hot = xeno_dkv_hot_count(&part);
    const uint32_t n_ret = n_sel * cache->cfg.B;
    const uint32_t n_disc = n_hot + n_ret;

    double *k_tilde_all = (double *)malloc((size_t)n_disc * (size_t)d * sizeof(double));
    double *v_hat_all   = (double *)malloc((size_t)n_disc * (size_t)d * sizeof(double));
    if (!k_tilde_all || !v_hat_all) {
        free(k_tilde_all); free(v_hat_all);
        free(sel_idx); free(q0_all); free(tmp_d);
        return XENO_DKV_ERR_OOM;
    }

    uint32_t pos_cursor = 0u;
    /* Sinks [0, sink_end) */
    for (uint32_t j = 0u; j < part.sink_end; ++j, ++pos_cursor) {
        const double *k0 = cache->k0_exact + (size_t)j * (size_t)d;
        const double *v  = cache->v_exact  + (size_t)j * (size_t)d;
        xeno_dkv_apply_rope_f64(k0, (double)j, cache->theta, np, k_tilde_all + (size_t)pos_cursor * d);
        memcpy(v_hat_all + (size_t)pos_cursor * d, v, (size_t)d * sizeof(double));
    }
    /* Local [local_start, local_end) */
    for (uint32_t j = part.local_start; j < part.local_end; ++j, ++pos_cursor) {
        const double *k0 = cache->k0_exact + (size_t)j * (size_t)d;
        const double *v  = cache->v_exact  + (size_t)j * (size_t)d;
        const uint32_t p_j = xeno_dkv_pos_tilde_local(&part, n_sel, j);
        xeno_dkv_apply_rope_f64(k0, (double)p_j, cache->theta, np, k_tilde_all + (size_t)pos_cursor * d);
        memcpy(v_hat_all + (size_t)pos_cursor * d, v, (size_t)d * sizeof(double));
    }
    /* Retrieved cold blocks U_t */
    for (uint32_t r = 0u; r < n_sel; ++r) {
        const XenoDkvBlock *blk = &cache->blocks[sel_idx[r]];
        for (uint32_t off = 0u; off < cache->cfg.B; ++off, ++pos_cursor) {
            const uint32_t j = blk->start + off;
            const uint32_t p_j = xeno_dkv_pos_tilde_block_tok(&part, r, off);
            if (cache->cfg.use_quant) {
                const float *kq = cache->k0_q + (size_t)j * (size_t)d;
                const float *vq = cache->v_q  + (size_t)j * (size_t)d;
                for (uint32_t i = 0u; i < d; ++i) {
                    tmp_d[i] = (double)kq[i];
                    v_hat_all[(size_t)pos_cursor * d + i] = (double)vq[i];
                }
                xeno_dkv_apply_rope_f64(tmp_d, (double)p_j, cache->theta, np, k_tilde_all + (size_t)pos_cursor * d);
            } else {
                const double *k0 = cache->k0_exact + (size_t)j * (size_t)d;
                const double *v  = cache->v_exact  + (size_t)j * (size_t)d;
                xeno_dkv_apply_rope_f64(k0, (double)p_j, cache->theta, np, k_tilde_all + (size_t)pos_cursor * d);
                memcpy(v_hat_all + (size_t)pos_cursor * d, v, (size_t)d * sizeof(double));
            }
        }
    }

    /* Inclusion-exclusion residual forest M_t (-) U_t */
    const int use_cov1 = (cache->cfg.gate_mode == XENO_DKV_GATE_REM_COV1);
    uint32_t n_res = 0u;
    uint64_t mass_res = 0u;
    double *res_kbar = NULL;
    double *res_vbar = NULL;
    double *res_varpos = NULL;
    double *res_covdiag = NULL;
    double *res_vmin = NULL;
    double *res_vmax = NULL;
    double *res_pbar = NULL;
    double *res_minvar = NULL;
    uint64_t *res_m = NULL;
    uint32_t *res_lvl = NULL;
    uint32_t *res_start = NULL;
    uint32_t *res_end = NULL;
    uint32_t *res_fidx = NULL;

    if (cache->cfg.use_memory && part.s_t > cache->cfg.S && cache->forest_len > 0u) {
        const uint32_t nf = cache->forest_len;
        res_kbar   = (double *)malloc((size_t)nf * (size_t)d * sizeof(double));
        res_vbar   = (double *)malloc((size_t)nf * (size_t)d * sizeof(double));
        res_varpos = (double *)malloc((size_t)nf * (size_t)d * sizeof(double));
        if (use_cov1) {
            res_covdiag = (double *)malloc((size_t)nf * (size_t)d * sizeof(double));
            res_vmin    = (double *)malloc((size_t)nf * (size_t)d * sizeof(double));
            res_vmax    = (double *)malloc((size_t)nf * (size_t)d * sizeof(double));
        }
        res_pbar   = (double *)malloc((size_t)nf * sizeof(double));
        res_minvar = (double *)malloc((size_t)nf * sizeof(double));
        res_m      = (uint64_t *)malloc((size_t)nf * sizeof(uint64_t));
        res_lvl    = (uint32_t *)malloc((size_t)nf * sizeof(uint32_t));
        res_start  = (uint32_t *)malloc((size_t)nf * sizeof(uint32_t));
        res_end    = (uint32_t *)malloc((size_t)nf * sizeof(uint32_t));
        res_fidx   = (uint32_t *)malloc((size_t)nf * sizeof(uint32_t));
        double *sk  = (double *)malloc((size_t)d * sizeof(double));
        double *sv  = (double *)malloc((size_t)d * sizeof(double));
        double *sk2 = (double *)malloc((size_t)d * sizeof(double));
        double *skv = use_cov1 ? (double *)malloc((size_t)d * sizeof(double)) : NULL;
        if (!res_kbar || !res_vbar || !res_varpos || !res_pbar || !res_minvar ||
            !res_m || !res_lvl || !res_start || !res_end || !res_fidx ||
            !sk || !sv || !sk2 ||
            (use_cov1 && (!res_covdiag || !res_vmin || !res_vmax || !skv))) {
            free(res_kbar); free(res_vbar); free(res_varpos);
            free(res_covdiag); free(res_vmin); free(res_vmax);
            free(res_pbar); free(res_minvar); free(res_m); free(res_lvl);
            free(res_start); free(res_end); free(res_fidx);
            free(sk); free(sv); free(sk2); free(skv);
            free(k_tilde_all); free(v_hat_all);
            free(sel_idx); free(q0_all); free(tmp_d);
            return XENO_DKV_ERR_OOM;
        }

        for (uint32_t fi = 0u; fi < nf; ++fi) {
            const XenoDkvBucket *b = &cache->forest[fi];
            if (use_cov1 && (!b->sum_kv || !b->v_min || !b->v_max)) {
                free(res_kbar); free(res_vbar); free(res_varpos);
                free(res_covdiag); free(res_vmin); free(res_vmax);
                free(res_pbar); free(res_minvar); free(res_m); free(res_lvl);
                free(res_start); free(res_end); free(res_fidx);
                free(sk); free(sv); free(sk2); free(skv);
                free(k_tilde_all); free(v_hat_all);
                free(sel_idx); free(q0_all); free(tmp_d);
                return XENO_DKV_ERR_STATE;
            }
            uint64_t m_res = b->m;
            double sum_p = b->sum_p;
            memcpy(sk,  b->sum_k,  (size_t)d * sizeof(double));
            memcpy(sv,  b->sum_v,  (size_t)d * sizeof(double));
            memcpy(sk2, b->sum_k2, (size_t)d * sizeof(double));
            if (use_cov1) memcpy(skv, b->sum_kv, (size_t)d * sizeof(double));

            for (uint32_t r = 0u; r < n_sel; ++r) {
                const XenoDkvBlock *blk = &cache->blocks[sel_idx[r]];
                if (blk->end <= b->start) continue;
                if (blk->start >= b->end) break;
                const uint32_t ov_s = (b->start > blk->start) ? b->start : blk->start;
                const uint32_t ov_e = (b->end < blk->end) ? b->end : blk->end;
                for (uint32_t j = ov_s; j < ov_e; ++j) {
                    if (m_res == 0u) break;
                    m_res -= 1u;
                    sum_p -= (double)j;
                    if (cache->cfg.subtract_quantized_mu) {
                        const float *kq = cache->k0_q + (size_t)j * (size_t)d;
                        const float *vq = cache->v_q  + (size_t)j * (size_t)d;
                        for (uint32_t i = 0u; i < d; ++i) {
                            const double kd = (double)kq[i];
                            const double vd = (double)vq[i];
                            sk[i]  -= kd;
                            sv[i]  -= vd;
                            sk2[i] -= kd * kd;
                            if (use_cov1) skv[i] -= kd * vd;
                        }
                    } else {
                        const double *k0 = cache->k0_exact + (size_t)j * (size_t)d;
                        const double *v  = cache->v_exact  + (size_t)j * (size_t)d;
                        for (uint32_t i = 0u; i < d; ++i) {
                            sk[i]  -= k0[i];
                            sv[i]  -= v[i];
                            sk2[i] -= k0[i] * k0[i];
                            if (use_cov1) skv[i] -= k0[i] * v[i];
                        }
                    }
                }
            }

            if (m_res > 0u) {
                const double inv_m = 1.0 / (double)m_res;
                double *kb = res_kbar   + (size_t)n_res * d;
                double *vb = res_vbar   + (size_t)n_res * d;
                double *vp = res_varpos + (size_t)n_res * d;
                double *cd = use_cov1 ? (res_covdiag + (size_t)n_res * d) : NULL;
                double bmin = DBL_MAX;
                for (uint32_t i = 0u; i < d; ++i) {
                    kb[i] = sk[i] * inv_m;
                    vb[i] = sv[i] * inv_m;
                    const double rv = sk2[i] * inv_m - kb[i] * kb[i];
                    if (rv < bmin) bmin = rv;
                    vp[i] = (rv > 0.0) ? rv : 0.0;
                    if (cd) cd[i] = skv[i] * inv_m - kb[i] * vb[i];
                }
                if (use_cov1) {
                    memcpy(res_vmin + (size_t)n_res * d, b->v_min, (size_t)d * sizeof(double));
                    memcpy(res_vmax + (size_t)n_res * d, b->v_max, (size_t)d * sizeof(double));
                }
                res_pbar[n_res]   = sum_p * inv_m;
                res_minvar[n_res] = bmin;
                res_m[n_res]      = m_res;
                res_lvl[n_res]    = b->level;
                res_start[n_res]  = b->start;
                res_end[n_res]    = b->end;
                res_fidx[n_res]   = fi;
                mass_res += m_res;
                n_res++;
            }
        }
        free(sk);
        free(sv);
        free(sk2);
        free(skv);
    }

    /* Per-head log-sum-exp stabilized attention */
    const uint32_t n_total = n_disc + n_res;
    double *logits = (double *)malloc((size_t)n_total * sizeof(double));
    double *acc    = (double *)malloc((size_t)d * sizeof(double));
    double *q_rot  = (double *)malloc((size_t)d * sizeof(double));
    if (!logits || !acc || !q_rot) {
        free(logits); free(acc); free(q_rot);
        free(res_kbar); free(res_vbar); free(res_varpos);
        free(res_covdiag); free(res_vmin); free(res_vmax);
        free(res_pbar); free(res_minvar); free(res_m); free(res_lvl);
        free(res_start); free(res_end); free(res_fidx);
        free(k_tilde_all); free(v_hat_all);
        free(sel_idx); free(q0_all); free(tmp_d);
        return XENO_DKV_ERR_OOM;
    }

    double min_raw_var_global = DBL_MAX;
    double max_delta_b = 0.0;
    double max_bucket_ub = 0.0;
    uint32_t gates_active = 0u;
    uint32_t gates_blocked = 0u;

    for (uint32_t h = 0u; h < n_q; ++h) {
        const double *q0 = q0_all + (size_t)h * (size_t)d;
        xeno_dkv_apply_rope_f64(q0, (double)p_t_tilde, cache->theta, np, q_rot);

        double m_max = -DBL_MAX;
        for (uint32_t idx = 0u; idx < n_disc; ++idx) {
            const double lg = xeno_dkv_dot_f64(q_rot, k_tilde_all + (size_t)idx * d, d) * inv_sqrt_d;
            logits[idx] = lg;
            if (lg > m_max) m_max = lg;
        }

        for (uint32_t ri = 0u; ri < n_res; ++ri) {
            const double *kb = res_kbar   + (size_t)ri * d;
            const double *vp = res_varpos + (size_t)ri * d;
            const double pbar = res_pbar[ri];
            if (res_minvar[ri] < min_raw_var_global) min_raw_var_global = res_minvar[ri];

            xeno_dkv_apply_rope_f64(q0, (double)t - pbar, cache->theta, np, q_rot);
            const double ub_b = xeno_dkv_bucket_ub(cache, &cache->forest[res_fidx[ri]], q0, t);
            if (ub_b > max_bucket_ub) max_bucket_ub = ub_b;

            double mean_logit = 0.0;
            double delta_b = 0.0;
            double base_logit = 0.0;
            int gate = 0;

            if (use_cov1) {
                const double span = (double)(res_end[ri] - 1u - res_start[ri]);
                const double half_span = 0.5 * span;
                for (uint32_t m = 0u; m < np; ++m) {
                    const double sf = xeno_dkv_sinc_f64(half_span * fabs(cache->theta[m]));
                    const uint32_t idx = 2u * m;
                    tmp_d[idx]      = sf * q_rot[idx];
                    tmp_d[idx + 1u] = sf * q_rot[idx + 1u];
                }
                const double mean_logit_raw = xeno_dkv_dot_f64(q_rot, kb, d) * inv_sqrt_d;
                mean_logit = xeno_dkv_dot_f64(tmp_d, kb, d) * inv_sqrt_d;
                if (isfinite(mean_logit) && mean_logit <= ub_b) {
                    gate = 1;
                    base_logit = mean_logit;
                } else if (isfinite(mean_logit_raw) && mean_logit_raw <= ub_b) {
                    base_logit = mean_logit_raw;
                } else {
                    base_logit = ub_b;
                }
            } else {
                mean_logit = xeno_dkv_dot_f64(q_rot, kb, d) * inv_sqrt_d;
                double delta_cand = 0.0;
                for (uint32_t i = 0u; i < d; ++i) {
                    delta_cand += q_rot[i] * q_rot[i] * vp[i];
                }
                delta_cand *= (0.5 / (double)d);

                if (cache->cfg.gate_mode == XENO_DKV_GATE_ALWAYS) {
                    gate = 1;
                } else if (cache->cfg.gate_mode == XENO_DKV_GATE_CERTIFIED) {
                    if (isfinite(delta_cand) && isfinite(mean_logit) &&
                        (mean_logit + delta_cand <= ub_b)) {
                        gate = 1;
                    }
                } else if (cache->cfg.gate_mode == XENO_DKV_GATE_REM_CERTIFIED) {
                    const double rem_cap = (res_m[ri] > 1u) ? log((double)res_m[ri]) : 0.0;
                    if (isfinite(delta_cand) && isfinite(mean_logit) &&
                        (delta_cand <= rem_cap) && (mean_logit + delta_cand <= ub_b)) {
                        gate = 1;
                    }
                }
                delta_b = gate ? delta_cand : 0.0;
                base_logit = mean_logit + delta_b;
            }
            const double lg = log((double)res_m[ri]) + base_logit;
            logits[n_disc + ri] = lg;
            if (lg > m_max) m_max = lg;

            if (gate) gates_active++;
            else if (cache->cfg.gate_mode == XENO_DKV_GATE_CERTIFIED ||
                     cache->cfg.gate_mode == XENO_DKV_GATE_REM_CERTIFIED ||
                     use_cov1) gates_blocked++;
            if (delta_b > max_delta_b) max_delta_b = delta_b;

            if (stats && h == 0u && stats->residuals_buf && ri < stats->residuals_cap) {
                XenoDkvResidualInfo *info = &stats->residuals_buf[ri];
                info->level = res_lvl[ri];
                info->start = res_start[ri];
                info->end = res_end[ri];
                info->m = res_m[ri];
                info->mean_logit = mean_logit;
                info->delta_b = delta_b;
                info->ub_b = ub_b;
                info->min_raw_var = res_minvar[ri];
                info->gate = gate;
                info->logit_no_m = base_logit;
            }
        }

        double z = 0.0;
        memset(acc, 0, (size_t)d * sizeof(double));
        for (uint32_t idx = 0u; idx < n_disc; ++idx) {
            const double w = exp(logits[idx] - m_max);
            z += w;
            const double *v = v_hat_all + (size_t)idx * d;
            for (uint32_t i = 0u; i < d; ++i) acc[i] += w * v[i];
        }
        for (uint32_t ri = 0u; ri < n_res; ++ri) {
            const double w = exp(logits[n_disc + ri] - m_max);
            z += w;
            const double *v = res_vbar + (size_t)ri * d;
            if (use_cov1) {
                const double *cd   = res_covdiag + (size_t)ri * d;
                const double *vmin = res_vmin + (size_t)ri * d;
                const double *vmax = res_vmax + (size_t)ri * d;
                xeno_dkv_apply_rope_f64(q0, (double)t - res_pbar[ri], cache->theta, np, q_rot);
                for (uint32_t i = 0u; i < d; ++i) {
                    double ve = v[i] + inv_sqrt_d * q_rot[i] * cd[i];
                    if (!isfinite(ve)) {
                        ve = v[i];
                    } else {
                        if (ve < vmin[i]) ve = vmin[i];
                        if (ve > vmax[i]) ve = vmax[i];
                    }
                    acc[i] += w * ve;
                }
            } else {
                for (uint32_t i = 0u; i < d; ++i) acc[i] += w * v[i];
            }
        }
        const double inv_z = (z > 0.0) ? (1.0 / z) : 0.0;
        float *yh = out_y + (size_t)h * (size_t)d;
        for (uint32_t i = 0u; i < d; ++i) {
            yh[i] = (float)(acc[i] * inv_z);
        }
    }

    if (stats) {
        stats->partition = part;
        stats->n_selected = n_sel;
        if (stats->selected_blocks && n_sel > 0u) {
            memcpy(stats->selected_blocks, sel_idx, (size_t)n_sel * sizeof(uint32_t));
        }
        stats->n_residuals = n_res;
        stats->gates_active = gates_active;
        stats->gates_blocked = gates_blocked;
        stats->forest_size = cache->forest_len;
        stats->mass_total = (uint64_t)n_disc + mass_res;
        stats->attended_entries = (uint64_t)n_total;
        stats->min_raw_var_global = (min_raw_var_global == DBL_MAX) ? 0.0 : min_raw_var_global;
        stats->max_delta_b = max_delta_b;
        stats->max_bucket_ub = max_bucket_ub;
        stats->max_block_ub = max_block_ub;
    }

    free(logits); free(acc); free(q_rot);
    free(res_kbar); free(res_vbar); free(res_varpos);
    free(res_covdiag); free(res_vmin); free(res_vmax);
    free(res_pbar); free(res_minvar); free(res_m); free(res_lvl);
    free(res_start); free(res_end); free(res_fidx);
    free(k_tilde_all); free(v_hat_all);
    free(sel_idx); free(q0_all); free(tmp_d);
    return XENO_DKV_OK;
}

static inline int xeno_dkv_step(
    XenoDkvCache     *cache,
    const float      *q_heads_t,
    uint32_t          n_q,
    const float      *k_t,
    const float      *v_t,
    float            *out_y,
    XenoDkvStepStats *stats
) {
    uint32_t t = 0u;
    int rc = xeno_dkv_push(cache, k_t, v_t, &t);
    if (rc != XENO_DKV_OK) return rc;
    return xeno_dkv_query(cache, q_heads_t, n_q, (int64_t)t, out_y, stats);
}

#ifdef __cplusplus
}
#endif

#endif /* XENO_DYADIC_KV_H */
