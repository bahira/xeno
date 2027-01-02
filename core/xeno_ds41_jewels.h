/*
 * core/xeno_ds41_jewels.h — DeepSeek-V4.1 Algorithmic Jewels (Header-Only C99)
 *
 * SPDX-License-Identifier: MIT
 *
 * Pure C99 (-Wall -Wextra -Werror -std=c99 -DNDEBUG -ffp-contract=off safe),
 * portable AVX2 / scalar fallback, zero AVX-512 intrinsics, zero external deps.
 *
 * Contents:
 *   1. Split-Nibble INT8 bijection + 2-stage coarse-to-fine exact argmax.
 *   2. Philox4x32-10 integer u52 Gumbel-Max + sound Pass-1 float32 bounds
 *      (proven g_lb <= g_exact <= g_ub over ALL b in [0, 2^52-1], zero FP64 log()).
 *   3. Strictly causal Dinkelbach Dynamic-K + 1-row fork planner + XenoOcoCalib.
 *   4. MoE-TETRIS 384-bit expert-affinity marginal union & F_d-measurable allocator.
 *   5. Higham-certified sub-page pruning (never prunes when finalized == 0).
 *   6. IEEE-754 non-finite numeric guard (NaN / +-Inf, fast-math immune).
 */

#ifndef XENO_DS41_JEWELS_H
#define XENO_DS41_JEWELS_H

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__) && !defined(XENO_FORCE_SCALAR)
#include <immintrin.h>
#define XENO_DS41_USE_AVX2 1
#else
#define XENO_DS41_USE_AVX2 0
#endif

#if defined(__cplusplus)
extern "C" {
#endif

/* ============================================================================
 * Portable bit & IEEE-754 outward rounding helpers
 * ========================================================================== */

static inline uint32_t xeno_ds41_clz64(uint64_t x) {
    if (x == 0u) return 64u;
#if defined(__GNUC__) || defined(__clang__)
    return (uint32_t)__builtin_clzll(x);
#else
    uint32_t n = 0u;
    if ((x & 0xFFFFFFFF00000000ULL) == 0u) { n += 32u; x <<= 32; }
    if ((x & 0xFFFF000000000000ULL) == 0u) { n += 16u; x <<= 16; }
    if ((x & 0xFF00000000000000ULL) == 0u) { n += 8u;  x <<= 8;  }
    if ((x & 0xF000000000000000ULL) == 0u) { n += 4u;  x <<= 4;  }
    if ((x & 0xC000000000000000ULL) == 0u) { n += 2u;  x <<= 2;  }
    if ((x & 0x8000000000000000ULL) == 0u) { n += 1u; }
    return n;
#endif
}

static inline uint32_t xeno_ds41_popcount64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return (uint32_t)__builtin_popcountll(x);
#else
    x -= (x >> 1) & 0x5555555555555555ULL;
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    return (uint32_t)((x * 0x0101010101010101ULL) >> 56);
#endif
}

static inline float xeno_ds41_f32_down(double x) {
    float f = (float)x;
    if ((double)f > x) {
        uint32_t u;
        memcpy(&u, &f, sizeof(u));
        if (f > 0.0f) {
            u -= 1u;
        } else if (f < 0.0f) {
            u += 1u;
        } else {
            u = 0x80000001u; /* -min_subnormal */
        }
        memcpy(&f, &u, sizeof(f));
    }
    return f;
}

static inline float xeno_ds41_f32_up(double x) {
    float f = (float)x;
    if ((double)f < x) {
        uint32_t u;
        memcpy(&u, &f, sizeof(u));
        if (f > 0.0f) {
            u += 1u;
        } else if (f < 0.0f) {
            u -= 1u;
        } else {
            u = 0x00000001u; /* +min_subnormal */
        }
        memcpy(&f, &u, sizeof(f));
    }
    return f;
}

static inline int xeno_ds41_is_finite_f64(double x) {
    uint64_t u;
    memcpy(&u, &x, sizeof(u));
    return ((u & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL) ? 1 : 0;
}

static inline int xeno_ds41_is_finite_f32(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    return ((u & 0x7F800000u) != 0x7F800000u) ? 1 : 0;
}

/* ============================================================================
 * 1. Split-Nibble INT8 Bijection & Exact 2-Stage Coarse-to-Fine Argmax
 *    u     = (uint8_t)w ^ 0x80u
 *    hi4_q = 2 * (u >> 4) - 15      (in {-15, -13, ..., +15})
 *    lo4_q = (u & 0xFu) - 8         (in {-8, -7, ..., +7})
 *    Identity: 8 * hi4_q + lo4_q == w  for all 256 int8_t values.
 * ========================================================================== */

static inline void xeno_int8_split_nibble(int8_t w, int8_t *hi4_q, int8_t *lo4_q) {
    uint8_t u = (uint8_t)((uint8_t)w ^ 0x80u);
    int32_t hi = 2 * (int32_t)(u >> 4) - 15;
    int32_t lo = (int32_t)(u & 0x0Fu) - 8;
    if (hi4_q) *hi4_q = (int8_t)hi;
    if (lo4_q) *lo4_q = (int8_t)lo;
}

static inline int8_t xeno_int8_join_nibble(int8_t hi4_q, int8_t lo4_q) {
    int32_t v = 8 * (int32_t)hi4_q + (int32_t)lo4_q;
    return (int8_t)v;
}

static inline int64_t xeno_ds41_dot_i8_i64(const int8_t *a, const int8_t *b, uint32_t D) {
    int64_t total = 0;
    uint32_t i = 0u;
#if XENO_DS41_USE_AVX2
    while (i + 16u <= D) {
        /* Chunk every 16384 elements to eliminate any int32 lane overflow for arbitrary D */
        uint32_t limit = D;
        if (limit - i > 16384u) limit = i + 16384u;
        __m256i acc = _mm256_setzero_si256();
        for (; i + 16u <= limit; i += 16u) {
            __m128i va8 = _mm_loadu_si128((const __m128i *)(const void *)(a + i));
            __m128i vb8 = _mm_loadu_si128((const __m128i *)(const void *)(b + i));
            __m256i va16 = _mm256_cvtepi8_epi16(va8);
            __m256i vb16 = _mm256_cvtepi8_epi16(vb8);
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(va16, vb16));
        }
        int32_t lanes[8];
        _mm256_storeu_si256((__m256i *)(void *)lanes, acc);
        for (int k = 0; k < 8; ++k) total += (int64_t)lanes[k];
    }
#endif
    for (; i < D; ++i) {
        total += (int64_t)a[i] * (int64_t)b[i];
    }
    return total;
}

/*
 * Exact 2-stage coarse-to-fine argmax over V rows of dimension D:
 *   dot(w_v, q) = 8 * dot(hi4_v, q) + dot(lo4_v, q)
 *   lo4_v[d] in [-8, +7] => dot(lo4_v, q) <= sum(q[d]>0 ? 7*q[d] : -8*q[d])
 * Zero misses vs full dense int8 argmax; smallest index breaks exact ties.
 */
static inline uint32_t xeno_split_nibble_argmax_exact(
    const int8_t *hi4,
    const int8_t *lo4,
    const int8_t *q,
    uint32_t V,
    uint32_t D,
    int32_t *out_max_dot,
    uint32_t *out_exact_evals
) {
    if (!hi4 || !lo4 || !q || V == 0u) {
        if (out_max_dot) *out_max_dot = 0;
        if (out_exact_evals) *out_exact_evals = 0u;
        return 0u;
    }

    int64_t q_lo_ub = 0;
    for (uint32_t d = 0u; d < D; ++d) {
        int64_t qd = (int64_t)q[d];
        q_lo_ub += (qd >= 0) ? (7 * qd) : (-8 * qd);
    }

    int64_t stack_hi[256];
    int64_t *hi_dots = NULL;
    int heap_owned = 0;
    if (V <= 256u) {
        hi_dots = stack_hi;
    } else {
        hi_dots = (int64_t *)malloc((size_t)V * sizeof(int64_t));
        if (hi_dots) heap_owned = 1;
    }

    /* Stage 1: coarse hi4 dot products across all V rows */
    uint32_t seed_v = 0u;
    int64_t best_hi = 0;
    for (uint32_t v = 0u; v < V; ++v) {
        int64_t dh = xeno_ds41_dot_i8_i64(hi4 + (size_t)v * D, q, D);
        if (hi_dots) hi_dots[v] = dh;
        if (v == 0u || dh > best_hi) {
            best_hi = dh;
            seed_v = v;
        }
    }

    /* Stage 2: exact refinement with certified upper-bound pruning */
    int64_t best_dot = 8 * best_hi + xeno_ds41_dot_i8_i64(lo4 + (size_t)seed_v * D, q, D);
    uint32_t best_v = seed_v;
    uint32_t exact_evals = 1u;

    for (uint32_t v = 0u; v < V; ++v) {
        if (v == seed_v) continue;
        int64_t dh = hi_dots ? hi_dots[v] : xeno_ds41_dot_i8_i64(hi4 + (size_t)v * D, q, D);
        int64_t ub = 8 * dh + q_lo_ub;
        if (ub < best_dot || (ub == best_dot && v > best_v)) {
            continue; /* Certifiably cannot win or break tie */
        }
        int64_t exact = 8 * dh + xeno_ds41_dot_i8_i64(lo4 + (size_t)v * D, q, D);
        exact_evals++;
        if (exact > best_dot || (exact == best_dot && v < best_v)) {
            best_dot = exact;
            best_v = v;
        }
    }

    if (heap_owned) free(hi_dots);
    if (out_max_dot) {
        if (best_dot > 2147483647LL) best_dot = 2147483647LL;
        if (best_dot < -2147483648LL) best_dot = -2147483648LL;
        *out_max_dot = (int32_t)best_dot;
    }
    if (out_exact_evals) *out_exact_evals = exact_evals;
    return best_v;
}

/* ============================================================================
 * 2. Exact Integer Philox4x32-10 Gumbel-Max + Sound Pass-1 Float32 Bounds
 *    b in [0, 2^52 - 1]
 *    u = (2*b + 1) / 2^53   (exact IEEE-754 double, strictly in (0, 1))
 *    g_exact = -log(-log(u))
 *    xeno_gumbel_bounds_f32: ZERO FP64 log() calls, proven g_lb <= g_exact <= g_ub.
 * ========================================================================== */

static inline uint64_t xeno_philox4x32_u52(uint64_t seed, uint64_t pos, uint32_t v) {
    const uint32_t M0 = 0xD2511F53u;
    const uint32_t M1 = 0xCD9E8D57u;
    const uint32_t W0 = 0x9E3779B9u;
    const uint32_t W1 = 0xBB67AE85u;

    uint32_t k0 = (uint32_t)(seed & 0xFFFFFFFFu);
    uint32_t k1 = (uint32_t)(seed >> 32);
    uint32_t c0 = v;
    uint32_t c1 = (uint32_t)(pos & 0xFFFFFFFFu);
    uint32_t c2 = (uint32_t)(pos >> 32);
    uint32_t c3 = 0u;

    for (int r = 0; r < 10; ++r) {
        uint64_t p0 = (uint64_t)M0 * (uint64_t)c0;
        uint64_t p1 = (uint64_t)M1 * (uint64_t)c2;
        uint32_t hi0 = (uint32_t)(p0 >> 32);
        uint32_t lo0 = (uint32_t)p0;
        uint32_t hi1 = (uint32_t)(p1 >> 32);
        uint32_t lo1 = (uint32_t)p1;
        uint32_t n0 = hi1 ^ c1 ^ k0;
        uint32_t n1 = lo1;
        uint32_t n2 = hi0 ^ c3 ^ k1;
        uint32_t n3 = lo0;
        c0 = n0; c1 = n1; c2 = n2; c3 = n3;
        k0 += W0;
        k1 += W1;
    }

    uint64_t r64 = ((uint64_t)c1 << 32) | (uint64_t)c0;
    return r64 & ((1ULL << 52) - 1ULL);
}

static inline double xeno_gumbel_exact_f64(uint64_t b) {
    uint64_t bm = b & ((1ULL << 52) - 1ULL);
    /* (2*bm + 1) fits exactly in 53-bit IEEE-754 double significand */
    double u = (double)(2ULL * bm + 1ULL) * (1.0 / 9007199254740992.0);
    return -log(-log(u));
}

/* Precomputed exact IEEE-754 double values of ln(2) and ln(1 + k/64) for k=0..64 */
static inline void xeno_ds41_ln_bounds_pos_f64(double x, double *out_lo, double *out_hi) {
    static const double LN2 = 0.69314718055994529;
    static const double LN_1_PLUS_K64[65] = {
        0.0, 0.015504186535965254, 0.030771658666753687, 0.045809536031294201,
        0.06062462181643484, 0.075223421237587532, 0.089612158689687138, 0.10379679368164356,
        0.11778303565638346, 0.13157635778871926, 0.14518200984449789, 0.15860503017663857,
        0.17185025692665923, 0.18492233849401199, 0.19782574332991987, 0.21056476910734964,
        0.22314355131420976, 0.23556607131276691, 0.24783616390458124, 0.25995752443692605,
        0.27193371548364176, 0.28376817313064462, 0.2954642128938359, 0.30702503529491187,
        0.31845373111853459, 0.32975328637246798, 0.34092658697059319, 0.3519764231571782,
        0.36290549368936847, 0.37371640979358406, 0.38441169891033206, 0.39499380824086899,
        0.40546510810816438, 0.41582789514371099, 0.42608439531090003, 0.43623676677491807,
        0.44628710262841953, 0.45623743348158763, 0.46608972992459924, 0.47584590486996392,
        0.48550781578170077, 0.49507726679785152, 0.50455601075239531, 0.51394575110223428,
        0.52324814376454787, 0.53246479886947184, 0.54159728243274441, 0.5506471179526623,
        0.55961578793542266, 0.56850473535266866, 0.57731536503482361, 0.58604904500357824,
        0.59470710774669278, 0.60329085143808425, 0.61180154110599294, 0.62024040975185757,
        0.62860865942237409, 0.63690746223706918, 0.6451379613735847, 0.65330127201274568,
        0.66139848224536502, 0.66943065394262924, 0.67739882359180614, 0.68530400309891937,
        0.69314718055994529
    };

    uint64_t bits;
    memcpy(&bits, &x, sizeof(bits));
    int exp2 = (int)((bits >> 52) & 0x7FFu) - 1023;
    uint32_t j = (uint32_t)((bits >> 46) & 63u);
    double lo = (double)exp2 * LN2 + LN_1_PLUS_K64[j];
    double hi = (double)exp2 * LN2 + LN_1_PLUS_K64[j + 1u];
    const double eps = 1e-11;
    double pad_lo = eps * (1.0 + fabs(lo));
    double pad_hi = eps * (1.0 + fabs(hi));
    *out_lo = lo - pad_lo;
    *out_hi = hi + pad_hi;
}

/*
 * Sound Pass-1 Gumbel bounds using integer clz + mantissa table lookup.
 * Makes ZERO FP64 log() calls and guarantees g_lb <= g_exact <= g_ub
 * for ALL b in [0, 2^52 - 1].
 */
static inline void xeno_gumbel_bounds_f32(uint64_t b, float *g_lb, float *g_ub) {
    static const double LN2 = 0.69314718055994529;
    static const double LN_1_PLUS_K64[65] = {
        0.0, 0.015504186535965254, 0.030771658666753687, 0.045809536031294201,
        0.06062462181643484, 0.075223421237587532, 0.089612158689687138, 0.10379679368164356,
        0.11778303565638346, 0.13157635778871926, 0.14518200984449789, 0.15860503017663857,
        0.17185025692665923, 0.18492233849401199, 0.19782574332991987, 0.21056476910734964,
        0.22314355131420976, 0.23556607131276691, 0.24783616390458124, 0.25995752443692605,
        0.27193371548364176, 0.28376817313064462, 0.2954642128938359, 0.30702503529491187,
        0.31845373111853459, 0.32975328637246798, 0.34092658697059319, 0.3519764231571782,
        0.36290549368936847, 0.37371640979358406, 0.38441169891033206, 0.39499380824086899,
        0.40546510810816438, 0.41582789514371099, 0.42608439531090003, 0.43623676677491807,
        0.44628710262841953, 0.45623743348158763, 0.46608972992459924, 0.47584590486996392,
        0.48550781578170077, 0.49507726679785152, 0.50455601075239531, 0.51394575110223428,
        0.52324814376454787, 0.53246479886947184, 0.54159728243274441, 0.5506471179526623,
        0.55961578793542266, 0.56850473535266866, 0.57731536503482361, 0.58604904500357824,
        0.59470710774669278, 0.60329085143808425, 0.61180154110599294, 0.62024040975185757,
        0.62860865942237409, 0.63690746223706918, 0.6451379613735847, 0.65330127201274568,
        0.66139848224536502, 0.66943065394262924, 0.67739882359180614, 0.68530400309891937,
        0.69314718055994529
    };

    const uint64_t bm = b & ((1ULL << 52) - 1ULL);
    const uint64_t N = 2ULL * bm + 1ULL; /* in [1, 2^53 - 1] */
    const uint64_t HALF = 1ULL << 52;
    const double eps = 1e-11;

    double lb_d, ub_d;

    if (N < HALF) {
        /* Case 2: u = N * 2^-53 in (0, 0.5), x = -ln(u) in (ln(2), 53*ln(2)] */
        uint32_t k = xeno_ds41_clz64(N); /* in [12, 63], shift strictly < 64 */
        int e = 63 - (int)k;             /* in [0, 51] */
        uint64_t norm = N << k;          /* MSB at bit 63 */
        uint32_t j = (uint32_t)((norm >> 57) & 63u);

        double ln_u_lo = (double)(e - 53) * LN2 + LN_1_PLUS_K64[j];
        double ln_u_hi = (double)(e - 53) * LN2 + LN_1_PLUS_K64[j + 1u];
        ln_u_lo -= eps * (1.0 + fabs(ln_u_lo));
        ln_u_hi += eps * (1.0 + fabs(ln_u_hi));

        double x_lo = -ln_u_hi;
        double x_hi = -ln_u_lo;

        double ln_xhi_lo, ln_xhi_hi, ln_xlo_lo, ln_xlo_hi;
        xeno_ds41_ln_bounds_pos_f64(x_hi, &ln_xhi_lo, &ln_xhi_hi);
        xeno_ds41_ln_bounds_pos_f64(x_lo, &ln_xlo_lo, &ln_xlo_hi);
        (void)ln_xhi_lo;
        (void)ln_xlo_hi;

        lb_d = -ln_xhi_hi;
        ub_d = -ln_xlo_lo;
    } else {
        /* Case 1: u = 1 - t with t = M * 2^-53 in (0, 0.5), M in [1, 2^52 - 1] */
        uint64_t M = (1ULL << 53) - N;
        uint32_t k = xeno_ds41_clz64(M); /* in [12, 63] */
        int e = 63 - (int)k;             /* in [0, 51] */
        uint64_t norm = M << k;
        uint32_t j = (uint32_t)((norm >> 57) & 63u);

        /* Exact IEEE-754 power-of-two scale via exponent bits */
        uint64_t scale_bits = (uint64_t)(1023 + e - 53) << 52;
        double scale;
        memcpy(&scale, &scale_bits, sizeof(scale));

        double t_lo = (1.0 + (double)j * (1.0 / 64.0)) * scale;
        double t_hi = (1.0 + (double)(j + 1u) * (1.0 / 64.0)) * scale;

        /* 4-term Taylor sandwich for x = -ln(1 - t) on t in (0, 0.5]:
         *   t + t^2/2 + t^3/3 + t^4/4 <= -ln(1-t) <= t + t^2/2 + t^3/3 + t^4/(4*(1-t))
         * Since g = -ln(x) = -ln(t) - ln(x/t):
         *   g_lb = -ln(t_hi) - ln(1 + t_hi/2 + t_hi^2/3 + t_hi^3/(4*(1-t_hi)))
         *   g_ub = -ln(t_lo) - ln(1 + t_lo/2 + t_lo^2/3 + t_lo^3/4)
         */
        double ln_t_lo = (double)(e - 53) * LN2 + LN_1_PLUS_K64[j];
        double ln_t_hi = (double)(e - 53) * LN2 + LN_1_PLUS_K64[j + 1u];
        ln_t_lo -= eps * (1.0 + fabs(ln_t_lo));
        ln_t_hi += eps * (1.0 + fabs(ln_t_hi));

        double r_hi = t_hi * (0.5 + t_hi * ((1.0 / 3.0) + t_hi * (0.25 / (1.0 - t_hi))));
        double r_lo = t_lo * (0.5 + t_lo * ((1.0 / 3.0) + t_lo * 0.25));

        /* ln(1 + r) <= r for all r >= 0; ln(1 + r) >= r - r^2/2 for all r >= 0 */
        double ln_1pr_hi = r_hi * (1.0 + eps) + eps;
        double ln_1pr_lo = r_lo * (1.0 - 0.5 * r_lo) - eps;
        if (ln_1pr_lo < 0.0) ln_1pr_lo = 0.0;

        lb_d = -ln_t_hi - ln_1pr_hi;
        ub_d = -ln_t_lo - ln_1pr_lo;
    }

    /* Final conservative outward float32 rounding */
    lb_d -= eps * (1.0 + fabs(lb_d));
    ub_d += eps * (1.0 + fabs(ub_d));

    if (g_lb) *g_lb = xeno_ds41_f32_down(lb_d);
    if (g_ub) *g_ub = xeno_ds41_f32_up(ub_d);
}

/* ============================================================================
 * 3. Strictly Causal Dinkelbach Dynamic-K + 1-Row Fork Planner + XenoOcoCalib
 * ========================================================================== */

#define XENO_OCO_MAX_DEPTH 64u
#define XENO_OCO_TAU_MIN   0.65
#define XENO_OCO_TAU_MAX   1.50
#define XENO_OCO_BIAS_MIN  (-0.50)
#define XENO_OCO_BIAS_MAX  0.50

typedef struct XenoOcoCalib {
    double tau[XENO_OCO_MAX_DEPTH];
    double bias[XENO_OCO_MAX_DEPTH];
    double lr;
    uint32_t max_depth;
    uint64_t updates[XENO_OCO_MAX_DEPTH];
} XenoOcoCalib;

static inline double xeno_ds41_clamp_f64(double x, double lo, double hi) {
    if (!xeno_ds41_is_finite_f64(x)) return lo;
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

static inline double xeno_ds41_sigmoid_f64(double z) {
    if (z >= 0.0) {
        double ez = exp(-z);
        return 1.0 / (1.0 + ez);
    }
    double ez = exp(z);
    return ez / (1.0 + ez);
}

static inline void xeno_oco_calib_init(XenoOcoCalib *cal, uint32_t max_depth, double lr) {
    if (!cal) return;
    if (max_depth == 0u) max_depth = 1u;
    if (max_depth > XENO_OCO_MAX_DEPTH) max_depth = XENO_OCO_MAX_DEPTH;
    cal->max_depth = max_depth;
    cal->lr = (xeno_ds41_is_finite_f64(lr) && lr > 0.0) ? lr : 0.05;
    for (uint32_t j = 0u; j < XENO_OCO_MAX_DEPTH; ++j) {
        cal->tau[j] = 1.0;
        cal->bias[j] = 0.0;
        cal->updates[j] = 0u;
    }
}

static inline double xeno_oco_calib_prob(const XenoOcoCalib *cal, uint32_t depth, double raw_logit) {
    if (!cal || depth >= cal->max_depth || !xeno_ds41_is_finite_f64(raw_logit)) {
        return 0.5;
    }
    double tau = xeno_ds41_clamp_f64(cal->tau[depth], XENO_OCO_TAU_MIN, XENO_OCO_TAU_MAX);
    double bias = xeno_ds41_clamp_f64(cal->bias[depth], XENO_OCO_BIAS_MIN, XENO_OCO_BIAS_MAX);
    return xeno_ds41_sigmoid_f64(raw_logit / tau + bias);
}

static inline void xeno_oco_calib_update(XenoOcoCalib *cal, uint32_t depth, double raw_logit, double accepted) {
    if (!cal || depth >= cal->max_depth) return;
    if (!xeno_ds41_is_finite_f64(raw_logit) || !xeno_ds41_is_finite_f64(accepted)) return;
    double y = xeno_ds41_clamp_f64(accepted, 0.0, 1.0);
    double tau = xeno_ds41_clamp_f64(cal->tau[depth], XENO_OCO_TAU_MIN, XENO_OCO_TAU_MAX);
    double bias = xeno_ds41_clamp_f64(cal->bias[depth], XENO_OCO_BIAS_MIN, XENO_OCO_BIAS_MAX);
    double p = xeno_ds41_sigmoid_f64(raw_logit / tau + bias);
    double g_z = p - y;
    double g_bias = g_z;
    double g_tau = g_z * (-raw_logit / (tau * tau));

    cal->tau[depth] = xeno_ds41_clamp_f64(tau - cal->lr * g_tau, XENO_OCO_TAU_MIN, XENO_OCO_TAU_MAX);
    cal->bias[depth] = xeno_ds41_clamp_f64(bias - cal->lr * g_bias, XENO_OCO_BIAS_MIN, XENO_OCO_BIAS_MAX);
    cal->updates[depth]++;
}

/*
 * Dinkelbach fractional programming planner maximizing E[accepted(k, fork)] / C(k).
 * Strictly causal: uses only p_primary[0..k_max-1], optional p_second[0..k_max-1],
 * and optional step_cost_ms[0..k_max-1].
 *
 * Output:
 *   *out_k          in [1, k_max] (total draft tokens verified; 0 iff k_max==0)
 *   *out_fork_depth -1 for pure chain, or f in [0, k-2] for 1-row fork sibling at depth f
 * Returns optimal throughput lambda* (expected accepted tokens per ms).
 */
static inline double xeno_dinkelbach_plan_k_fork(
    const double *p_primary,
    const double *p_second,
    uint32_t k_max,
    const double *step_cost_ms,
    uint32_t *out_k,
    int32_t *out_fork_depth
) {
    if (!p_primary || k_max == 0u) {
        if (out_k) *out_k = 0u;
        if (out_fork_depth) *out_fork_depth = -1;
        return 0.0;
    }

    uint32_t best_k = 1u;
    int32_t best_fork = -1;
    double lambda = 0.0;

    for (int iter = 0; iter < 32; ++iter) {
        uint32_t cand_k = 1u;
        int32_t cand_fork = -1;
        double cand_gain = 1.0;
        double cand_cost = 1.0;
        double best_obj = -1e300;

        double surv_prev = 1.0;  /* S_{d-1}, with S_{-1} = 1 */
        double chain_exp = 1.0;  /* bonus target token */
        double best_fork_gain = 0.0;
        int32_t best_fork_idx = -1;

        for (uint32_t m = 1u; m <= k_max; ++m) {
            uint32_t d = m - 1u;
            double p1 = xeno_ds41_clamp_f64(p_primary[d], 0.0, 1.0);
            double surv_cur = surv_prev * p1;
            double cost = 1.0 + 0.05 * (double)m;
            if (step_cost_ms) {
                double c = step_cost_ms[d];
                cost = (xeno_ds41_is_finite_f64(c) && c > 0.0) ? c : 1.0;
            }

            /* Candidate A: pure chain of length m */
            double gain_chain = chain_exp + surv_cur;
            double obj_chain = gain_chain - lambda * cost;
            if (obj_chain > best_obj + 1e-15) {
                best_obj = obj_chain;
                cand_k = m;
                cand_fork = -1;
                cand_gain = gain_chain;
                cand_cost = cost;
            }

            /* Candidate B: chain of length m-1 + 1-row fork at best earlier depth f in [0, m-2] */
            if (m >= 2u && best_fork_idx >= 0 && best_fork_gain > 0.0) {
                double gain_fork = chain_exp + best_fork_gain;
                double obj_fork = gain_fork - lambda * cost;
                if (obj_fork > best_obj + 1e-15) {
                    best_obj = obj_fork;
                    cand_k = m;
                    cand_fork = best_fork_idx;
                    cand_gain = gain_fork;
                    cand_cost = cost;
                }
            }

            /* Update fork candidate pool for future budgets m' > m (strictly causal) */
            if (p_second) {
                double p2 = xeno_ds41_clamp_f64(p_second[d], 0.0, 1.0 - p1);
                double fg = surv_prev * p2;
                if (fg > best_fork_gain) {
                    best_fork_gain = fg;
                    best_fork_idx = (int32_t)d;
                }
            }

            chain_exp += surv_cur;
            surv_prev = surv_cur;
        }

        double next_lambda = cand_gain / cand_cost;
        best_k = cand_k;
        best_fork = cand_fork;
        if (fabs(best_obj) <= 1e-12 || fabs(next_lambda - lambda) <= 1e-12) {
            lambda = next_lambda;
            break;
        }
        lambda = next_lambda;
    }

    if (out_k) *out_k = best_k;
    if (out_fork_depth) *out_fork_depth = best_fork;
    return lambda;
}

/* ============================================================================
 * 4. MoE-TETRIS 384-Bit Expert-Affinity Marginal Union & F_d-Measurable Alloc
 * ========================================================================== */

typedef struct XenoMoeMask384 {
    uint64_t bits[6];
} XenoMoeMask384;

static inline XenoMoeMask384 xeno_moe_mask384_zero(void) {
    XenoMoeMask384 m;
    for (int i = 0; i < 6; ++i) m.bits[i] = 0u;
    return m;
}

static inline void xeno_moe_mask384_set(XenoMoeMask384 *m, uint32_t expert_id) {
    if (!m || expert_id >= 384u) return;
    m->bits[expert_id >> 6] |= (1ULL << (expert_id & 63u));
}

static inline XenoMoeMask384 xeno_moe_mask384_or(XenoMoeMask384 a, XenoMoeMask384 b) {
    XenoMoeMask384 r;
    for (int i = 0; i < 6; ++i) r.bits[i] = a.bits[i] | b.bits[i];
    return r;
}

static inline uint32_t xeno_moe_mask384_popcount(XenoMoeMask384 m) {
    uint32_t c = 0u;
    for (int i = 0; i < 6; ++i) c += xeno_ds41_popcount64(m.bits[i]);
    return c;
}

static inline uint32_t xeno_moe_mask384_marginal_union(XenoMoeMask384 union_so_far, XenoMoeMask384 cand) {
    uint32_t c = 0u;
    for (int i = 0; i < 6; ++i) c += xeno_ds41_popcount64(cand.bits[i] & ~union_so_far.bits[i]);
    return c;
}

/*
 * Strictly F_d-measurable greedy frontier allocator:
 * Expands depth-by-depth (d = 0..n_depths-1) so decisions at depth d NEVER read
 * surv or masks at any future depth d' > d. Prefix-closed (requires (b, d-1) selected).
 */
static inline uint32_t xeno_moe_tetris_alloc(
    const XenoMoeMask384 *masks,
    const float *surv,
    uint32_t n_seqs,
    uint32_t n_depths,
    uint32_t budget,
    float marginal_weight,
    uint8_t *out_selected,
    XenoMoeMask384 *out_union
) {
    if (out_union) *out_union = xeno_moe_mask384_zero();
    if (!masks || !surv || !out_selected || n_seqs == 0u || n_depths == 0u) return 0u;

    memset(out_selected, 0, (size_t)n_seqs * (size_t)n_depths);
    if (budget == 0u) return 0u;

    float w = (xeno_ds41_is_finite_f32(marginal_weight) && marginal_weight > 0.0f) ? marginal_weight : 0.0f;
    XenoMoeMask384 u = xeno_moe_mask384_zero();
    uint32_t total_selected = 0u;

    for (uint32_t d = 0u; d < n_depths && total_selected < budget; ++d) {
        for (;;) {
            if (total_selected >= budget) break;
            int32_t best_b = -1;
            float best_score = 0.0f;

            for (uint32_t b = 0u; b < n_seqs; ++b) {
                size_t idx = (size_t)b * (size_t)n_depths + (size_t)d;
                if (out_selected[idx]) continue;
                if (d > 0u && !out_selected[idx - 1u]) continue;
                float s = surv[idx];
                if (!xeno_ds41_is_finite_f32(s) || s <= 0.0f) continue;
                uint32_t marg = xeno_moe_mask384_marginal_union(u, masks[idx]);
                float denom = 1.0f + w * (float)marg;
                float score = s / denom;
                if (best_b < 0 || score > best_score) {
                    best_score = score;
                    best_b = (int32_t)b;
                }
            }

            if (best_b < 0) break;
            size_t bidx = (size_t)best_b * (size_t)n_depths + (size_t)d;
            out_selected[bidx] = 1u;
            u = xeno_moe_mask384_or(u, masks[bidx]);
            total_selected++;
        }
    }

    if (out_union) *out_union = u;
    return total_selected;
}

/* ============================================================================
 * 5. Higham-Certified Sub-Page Pruning
 *    gamma_D = (D * u) / (1 - D * u),  u = 2^-24 (IEEE-754 float32 unit roundoff)
 *    NEVER prunes when finalized == 0 or on any non-finite/negative bound.
 * ========================================================================== */

static inline float xeno_higham_dot_gamma_f32(uint32_t D) {
    const double u = 5.9604644775390625e-8; /* 2^-24 */
    double du = (double)D * u;
    if (du >= 1.0) return (float)HUGE_VAL;
    return xeno_ds41_f32_up(du / (1.0 - du));
}

static inline int xeno_higham_can_prune_subpage(
    float q_dot_c,
    float radius,
    float q_l2,
    float abs_q_max_k_sum,
    uint32_t D,
    float threshold,
    int finalized
) {
    if (!finalized) return 0;
    if (!xeno_ds41_is_finite_f32(q_dot_c) ||
        !xeno_ds41_is_finite_f32(radius) ||
        !xeno_ds41_is_finite_f32(q_l2) ||
        !xeno_ds41_is_finite_f32(abs_q_max_k_sum) ||
        !xeno_ds41_is_finite_f32(threshold)) {
        return 0;
    }
    if (radius < 0.0f || q_l2 < 0.0f || abs_q_max_k_sum < 0.0f) return 0;

    float gamma = xeno_higham_dot_gamma_f32(D);
    if (!xeno_ds41_is_finite_f32(gamma)) return 0;

    double rq = (double)radius * (double)q_l2;
    double err = (double)gamma * ((double)abs_q_max_k_sum + fabs((double)q_dot_c) + rq);
    double ub = (double)q_dot_c + rq + err;
    if (!xeno_ds41_is_finite_f64(ub)) return 0;
    return (ub < (double)threshold) ? 1 : 0;
}

/* ============================================================================
 * 6. Numeric Guard (fast-math-immune IEEE-754 exponent bit check)
 * ========================================================================== */

static inline int xeno_has_nonfinite_f32(const float *x, size_t n) {
    if (n == 0u) return 0;
    if (!x) return 1;
    size_t i = 0u;
#if XENO_DS41_USE_AVX2
    const __m256i exp_mask = _mm256_set1_epi32(0x7F800000);
    for (; i + 8u <= n; i += 8u) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)(x + i));
        __m256i e = _mm256_and_si256(v, exp_mask);
        __m256i bad = _mm256_cmpeq_epi32(e, exp_mask);
        if (_mm256_movemask_ps(_mm256_castsi256_ps(bad)) != 0) {
            return 1;
        }
    }
#endif
    for (; i < n; ++i) {
        if (!xeno_ds41_is_finite_f32(x[i])) return 1;
    }
    return 0;
}

#if defined(__cplusplus)
}
#endif

#endif /* XENO_DS41_JEWELS_H */
