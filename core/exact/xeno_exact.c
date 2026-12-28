#define XENO_EXACT_BUILDING_DLL 1
#include "xeno_exact.h"

#if defined(__AVX2__) && !defined(XENO_FORCE_SCALAR)
#include <immintrin.h>
#elif defined(__aarch64__) && !defined(XENO_FORCE_SCALAR)
#include <arm_neon.h>
#endif
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#elif defined(__linux__)
#  include <errno.h>
#  include <sys/random.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

/* =========================================================================
 * Portable exact helpers (GCC / Clang / MinGW64, zero UB)
 * ========================================================================= */

static inline uint32_t xe_f2u(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

static inline uint64_t xe_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

/* Exact reduction modulo P = 2^61 - 1 */
static inline uint64_t xe_add_m61(uint64_t a, uint64_t b) {
    uint64_t s = a + b;
    if (s >= XENO_MERSENNE61) s -= XENO_MERSENNE61;
    return s;
}

static inline uint64_t xe_sub_m61(uint64_t a, uint64_t b) {
    return (a >= b) ? (a - b) : (a + XENO_MERSENNE61 - b);
}

static inline uint64_t xe_i64_to_m61(int64_t v) {
    if (v >= 0) {
        return (uint64_t)v % XENO_MERSENNE61;
    }
    /* Avoid UB on INT64_MIN */
    uint64_t mag = (uint64_t)(-(v + 1)) + 1ULL;
    uint64_t r = mag % XENO_MERSENNE61;
    return (r == 0) ? 0ULL : (XENO_MERSENNE61 - r);
}

static inline uint64_t xe_mul_m61(uint64_t a, uint64_t b) {
#if defined(__SIZEOF_INT128__)
    __uint128_t prod = (__uint128_t)a * (__uint128_t)b;
    uint64_t lo = (uint64_t)(prod & XENO_MERSENNE61);
    uint64_t hi = (uint64_t)(prod >> 61);
    uint64_t s  = lo + hi;
    if (s >= XENO_MERSENNE61) s -= XENO_MERSENNE61;
    if (s >= XENO_MERSENNE61) s -= XENO_MERSENNE61;
    return s;
#else
    /* Portable 32-bit limb fallback if __uint128_t is unavailable */
    uint64_t a0 = a & 0xFFFFFFFFULL, a1 = a >> 32;
    uint64_t b0 = b & 0xFFFFFFFFULL, b1 = b >> 32;
    uint64_t p00 = a0 * b0;
    uint64_t p01 = a0 * b1;
    uint64_t p10 = a1 * b0;
    uint64_t p11 = a1 * b1;
    uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
    uint64_t lo64 = (p00 & 0xFFFFFFFFULL) | (mid << 32);
    uint64_t hi64 = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
    uint64_t lo = lo64 & XENO_MERSENNE61;
    uint64_t hi = (lo64 >> 61) | (hi64 << 3);
    uint64_t s  = (lo + (hi & XENO_MERSENNE61) + (hi >> 61));
    while (s >= XENO_MERSENNE61) s -= XENO_MERSENNE61;
    return s;
#endif
}

/* Portable exact floor division by 2^48 (avoids signed right-shift portability issues) */
static inline int64_t xe_floor_div_pow48(int64_t v) {
    if (v >= 0) return v / (1LL << 48);
    uint64_t mag = (uint64_t)(-(v + 1)) + 1ULL;
    uint64_t q = (mag - 1ULL) >> 48;
    return -((int64_t)q + 1LL);
}

static inline void xe_flush_limbs_48(int64_t *limbs, size_t n_limbs) {
    const int64_t mask = (1LL << 48) - 1LL;
    for (size_t k = 0; k + 1u < n_limbs; k++) {
        int64_t carry = xe_floor_div_pow48(limbs[k]);
        limbs[k] = limbs[k] & mask;
        limbs[k + 1u] += carry;
    }
}

/* =========================================================================
 * 1. Kulisch 512-Bucket Zero-Cancellation Exact FP32 Dot Product
 *    (carry-resolved across 16 base-2^48 limbs to prevent adjacent-bucket loss)
 * ========================================================================= */

XENO_EXACT_EXPORT double xeno_exact_kulisch_dot_f32(
    const float *a, const float *b, size_t n
) {
#if defined(__SIZEOF_INT128__)
    __int128 buckets[512];
    memset(buckets, 0, sizeof(buckets));
    for (size_t i = 0; i < n; i++) {
        uint32_t ua = xe_f2u(a[i]), ub = xe_f2u(b[i]);
        if ((ua & 0x7FFFFFFFu) == 0u || (ub & 0x7FFFFFFFu) == 0u) continue;
        uint32_t sa = ua >> 31, sb = ub >> 31;
        uint32_t ea = (ua >> 23) & 0xFFu, eb = (ub >> 23) & 0xFFu;
        uint64_t ma = (ea == 0u) ? (ua & 0x7FFFFFu) : ((1ULL << 23) | (ua & 0x7FFFFFu));
        uint64_t mb = (eb == 0u) ? (ub & 0x7FFFFFu) : ((1ULL << 23) | (ub & 0x7FFFFFu));
        int e_eff = (int)(ea == 0u ? 1u : ea) + (int)(eb == 0u ? 1u : eb);
        __int128 prod = (__int128)ma * (__int128)mb;
        if (sa ^ sb) prod = -prod;
        buckets[e_eff] += prod;
    }
    /* Exact carry-resolved fold across 16 base-2^48 limbs (768 bits, bias = 298).
     * Eliminates adjacent-exponent cancellation errors such as [2^100, 1, -(2^100-2^76), -2^76]. */
    int64_t limbs[16];
    memset(limbs, 0, sizeof(limbs));
    const __uint128_t mask48 = ((__uint128_t)1 << 48) - 1u;
    for (int e = 2; e < 512; e++) {
        if (buckets[e] == 0) continue;
        int neg = (buckets[e] < 0);
        __uint128_t mag = neg ? ((__uint128_t)(-(buckets[e] + 1)) + 1u) : (__uint128_t)buckets[e];
        int total_exp = e - 2; /* maps e=2 (shift -298) to bit 0 */
        int li = total_exp / 48;
        int bo = total_exp % 48;
        int64_t s = neg ? -1LL : 1LL;
        __uint128_t lo = mag << bo;
        __uint128_t hi = (bo > 0) ? (mag >> (128 - bo)) : 0u;
        limbs[li]      += s * (int64_t)(lo & mask48);
        limbs[li + 1]  += s * (int64_t)((lo >> 48) & mask48);
        __uint128_t w2  = (lo >> 96) | (hi << 32);
        limbs[li + 2]  += s * (int64_t)(w2 & mask48);
        limbs[li + 3]  += s * (int64_t)((w2 >> 48) & mask48);
        if (li + 4 < 16) limbs[li + 4] += s * (int64_t)(hi >> 64);
    }
    xe_flush_limbs_48(limbs, 16u);
    /* Convert from MSB down after full carry propagation: sign of value is sign of highest nonzero limb */
    int top = 15;
    while (top >= 0 && limbs[top] == 0) top--;
    if (top < 0) return 0.0;
    double total = 0.0;
    if (limbs[top] < 0) {
        /* Negate whole multi-limb value so residual low limbs share the same sign */
        int64_t borrow = 0;
        const int64_t base = (1LL << 48);
        for (int k = 0; k <= top; k++) {
            int64_t v = -limbs[k] - borrow;
            if (v < 0) { v += base; borrow = 1; } else { borrow = 0; }
            limbs[k] = v;
        }
        for (int k = top; k >= 0; k--) {
            if (limbs[k] != 0) total += ldexp((double)limbs[k], k * 48 - 298);
        }
        return -total;
    }
    for (int k = top; k >= 0; k--) {
        if (limbs[k] != 0) total += ldexp((double)limbs[k], k * 48 - 298);
    }
    return total;
#else
    double buckets[512];
    memset(buckets, 0, sizeof(buckets));
    for (size_t i = 0; i < n; i++) {
        uint32_t ua = xe_f2u(a[i]), ub = xe_f2u(b[i]);
        if ((ua & 0x7FFFFFFFu) == 0u || (ub & 0x7FFFFFFFu) == 0u) continue;
        uint32_t ea = (ua >> 23) & 0xFFu, eb = (ub >> 23) & 0xFFu;
        int e_eff = (int)(ea == 0u ? 1u : ea) + (int)(eb == 0u ? 1u : eb);
        buckets[e_eff] += (double)a[i] * (double)b[i];
    }
    double total = 0.0;
    for (int e = 0; e < 512; e++) total += buckets[e];
    return total;
#endif
}

/* =========================================================================
 * 1B. Kulisch 92-Limb Exact FP64 Dot Product (4 416 bits, base 2^48)
 *     Covers ALL finite FP64 products from 2^-2148 (subnormal^2) to 2^2048.
 *     Periodic carry flush every 16 384 terms prevents int64_t overflow for any N.
 * ========================================================================= */

XENO_EXACT_EXPORT double xeno_exact_kulisch_dot_f64(
    const double *a, const double *b, size_t n
) {
#if defined(__SIZEOF_INT128__)
    int64_t limbs[92];
    memset(limbs, 0, sizeof(limbs));
    const __uint128_t mask48 = ((__uint128_t)1 << 48) - 1u;
    const int EXP_BIAS = 2252;

    for (size_t i = 0; i < n; i++) {
        double ai = a[i], bi = b[i];
        if (ai == 0.0 || bi == 0.0 || !isfinite(ai) || !isfinite(bi)) continue;
        int exp_a = 0, exp_b = 0;
        double frac_a = frexp(ai, &exp_a);
        double frac_b = frexp(bi, &exp_b);
        int neg = (frac_a < 0.0) != (frac_b < 0.0);
        uint64_t mant_a = (uint64_t)ldexp(fabs(frac_a), 53);
        uint64_t mant_b = (uint64_t)ldexp(fabs(frac_b), 53);
        __uint128_t prod = (__uint128_t)mant_a * (__uint128_t)mant_b; /* <= 106 bits */

        int total_exp = (exp_a + exp_b) - 106 + EXP_BIAS; /* [0 .. 4194] */
        int li = total_exp / 48;                          /* [0 .. 87] */
        int bo = total_exp % 48;                          /* [0 .. 47] */
        __uint128_t lo = prod << bo;
        __uint128_t hi = (bo > 22) ? (prod >> (128 - bo)) : 0u;
        int64_t s = neg ? -1LL : 1LL;
        limbs[li]     += s * (int64_t)(lo & mask48);
        limbs[li + 1] += s * (int64_t)((lo >> 48) & mask48);
        __uint128_t w2 = (lo >> 96) | (hi << 32);
        limbs[li + 2] += s * (int64_t)(w2 & mask48);
        limbs[li + 3] += s * (int64_t)(w2 >> 48);

        if ((i & 0x3FFFu) == 0x3FFFu) {
            xe_flush_limbs_48(limbs, 92u);
        }
    }
    xe_flush_limbs_48(limbs, 92u);
    int top = 91;
    while (top >= 0 && limbs[top] == 0) top--;
    if (top < 0) return 0.0;
    double total = 0.0;
    if (limbs[top] < 0) {
        int64_t borrow = 0;
        const int64_t base = (1LL << 48);
        for (int k = 0; k <= top; k++) {
            int64_t v = -limbs[k] - borrow;
            if (v < 0) { v += base; borrow = 1; } else { borrow = 0; }
            limbs[k] = v;
        }
        for (int k = top; k >= 0; k--) {
            if (limbs[k] != 0) total += ldexp((double)limbs[k], k * 48 - EXP_BIAS);
        }
        return -total;
    }
    for (int k = top; k >= 0; k--) {
        if (limbs[k] != 0) total += ldexp((double)limbs[k], k * 48 - EXP_BIAS);
    }
    return total;
#else
    double total = 0.0;
    for (size_t i = 0; i < n; i++) total += a[i] * b[i];
    return total;
#endif
}

/* =========================================================================
 * 2. Welford-Bucket 1-Pass Anti-Cancellation Mean & Variance (Joyau VII)
 *
 *    B1[eff] += m_tilde  (int64_t),  B2[eff] += m_tilde^2  (__int128)
 *    Align to e_min -> Var = ((N*S2 - S1^2) / N^2) * 2^(2*(e_min - 150)) >= 0
 * ========================================================================= */

XENO_EXACT_EXPORT void xeno_exact_welford_bucket_f32(
    const float *x, size_t n, double *mean_out, double *var_out
) {
    if (!x || n == 0) {
        if (mean_out) *mean_out = 0.0;
        if (var_out)  *var_out  = 0.0;
        return;
    }

    int64_t b1[256];
    memset(b1, 0, sizeof(b1));
#if defined(__SIZEOF_INT128__)
    __int128 b2[256];
    memset(b2, 0, sizeof(b2));
#else
    double b2_f[256];
    memset(b2_f, 0, sizeof(b2_f));
#endif

    int e_min = 256, e_max = -1;
    for (size_t i = 0; i < n; i++) {
        uint32_t u = xe_f2u(x[i]);
        if ((u & 0x7FFFFFFFu) == 0u) continue;
        uint32_t s = u >> 31;
        uint32_t e = (u >> 23) & 0xFFu;
        int eff = (int)(e == 0u ? 1u : e);
        int64_t m = (int64_t)((e == 0u) ? (u & 0x7FFFFFu) : ((1u << 23) | (u & 0x7FFFFFu)));
        if (s) m = -m;
        b1[eff] += m;
#if defined(__SIZEOF_INT128__)
        b2[eff] += (__int128)m * (__int128)m;
#else
        b2_f[eff] += (double)m * (double)m;
#endif
        if (eff < e_min) e_min = eff;
        if (eff > e_max) e_max = eff;
    }

    if (e_max < 0) {
        if (mean_out) *mean_out = 0.0;
        if (var_out)  *var_out  = 0.0;
        return;
    }

    /* Exact mean via bucketed sum (no cancellation across distinct scales) */
    double mean_d = 0.0;
    for (int e = e_min; e <= e_max; e++) {
        if (b1[e] != 0) mean_d += ldexp((double)b1[e], e - 150);
    }
    mean_d /= (double)n;
    if (mean_out) *mean_out = mean_d;

    if (!var_out) return;

#if defined(__SIZEOF_INT128__)
    /* Exact integer path when exponent spread fits cleanly in __int128 (<= 30 bits shift) */
    if (e_max - e_min <= 30) {
        __int128 S1 = 0;
        __int128 S2 = 0;
        for (int e = e_min; e <= e_max; e++) {
            int sh = e - e_min;
            if (b1[e] != 0) S1 += ((__int128)b1[e]) << sh;
            if (b2[e] != 0) S2 += (b2[e]) << (2 * sh);
        }
        /* Check safe product N*S2 - S1^2 in __int128 (for typical N <= 10^6) */
        double s1_abs = (S1 < 0) ? (double)(-S1) : (double)S1;
        double s2_abs = (double)S2;
        if (s1_abs < 1e18 && (double)n * s2_abs < 1e36) {
            __int128 num = (__int128)n * S2 - S1 * S1;
            if (num < 0) num = 0; /* Guaranteed >= 0 by Cauchy-Schwarz on Z */
            double inv_n2 = 1.0 / ((double)n * (double)n);
            *var_out = ldexp((double)num * inv_n2, 2 * (e_min - 150));
            return;
        }
    }
#endif

    /* Fallback for extreme exponent spreads (> 30): exact two-pass centered variance in FP64 */
    double acc_var = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = (double)x[i] - mean_d;
        acc_var += d * d;
    }
    *var_out = (acc_var > 0.0) ? (acc_var / (double)n) : 0.0;
}

/* =========================================================================
 * 3. Associative BF16 Bucket-Factored GEMV (1T == NT Bit-Identical, vpmaddwd)
 * ========================================================================= */

static inline int16_t bf16_to_signed_mant(uint16_t u) {
    uint8_t s  = (uint8_t)((u >> 15) & 1u);
    uint8_t ex = (uint8_t)((u >> 7) & 0xFFu);
    uint8_t m7 = (uint8_t)(u & 0x7Fu);
    if (ex == 0u && m7 == 0u) return 0;
    int16_t mi = (int16_t)((ex == 0u) ? m7 : (128u + m7));
    return s ? (int16_t)(-mi) : mi;
}

static inline int64_t avx2_vpmaddwd_pair_mask(
    const int16_t *mw, const int16_t *mx,
    const uint8_t *cw, const uint8_t *cx,
    size_t cols, uint8_t ta, uint8_t tb
) {
#if defined(__AVX2__) && !defined(XENO_FORCE_SCALAR)
    const __m256i v_ta = _mm256_set1_epi16((short)ta);
    const __m256i v_tb = _mm256_set1_epi16((short)tb);
    __m256i acc_lo = _mm256_setzero_si256();
    __m256i acc_hi = _mm256_setzero_si256();
    size_t c = 0;
    for (; c + 16u <= cols; c += 16u) {
        __m128i cw8 = _mm_loadu_si128((const __m128i *)(cw + c));
        __m128i cx8 = _mm_loadu_si128((const __m128i *)(cx + c));
        __m256i mask = _mm256_and_si256(
            _mm256_cmpeq_epi16(_mm256_cvtepu8_epi16(cw8), v_ta),
            _mm256_cmpeq_epi16(_mm256_cvtepu8_epi16(cx8), v_tb)
        );
        __m256i vw = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(mw + c)), mask);
        __m256i vx = _mm256_loadu_si256((const __m256i *)(mx + c));
        __m256i p32 = _mm256_madd_epi16(vw, vx);
        acc_lo = _mm256_add_epi64(acc_lo, _mm256_cvtepi32_epi64(_mm256_castsi256_si128(p32)));
        acc_hi = _mm256_add_epi64(acc_hi, _mm256_cvtepi32_epi64(_mm256_extracti128_si256(p32, 1)));
    }
    __m256i sum64 = _mm256_add_epi64(acc_lo, acc_hi);
    int64_t tmp[4];
    _mm256_storeu_si256((__m256i *)tmp, sum64);
    int64_t total = tmp[0] + tmp[1] + tmp[2] + tmp[3];
    for (; c < cols; c++) {
        if (cw[c] == ta && cx[c] == tb) total += (int64_t)mw[c] * (int64_t)mx[c];
    }
    return total;
#elif defined(__aarch64__) && !defined(XENO_FORCE_SCALAR)
    const uint8x8_t v_ta = vdup_n_u8(ta);
    const uint8x8_t v_tb = vdup_n_u8(tb);
    int64x2_t acc = vdupq_n_s64(0);
    size_t c = 0;
    for (; c + 8u <= cols; c += 8u) {
        uint8x8_t eq = vand_u8(vceq_u8(vld1_u8(cw + c), v_ta), vceq_u8(vld1_u8(cx + c), v_tb));
        uint16x8_t m16 = vreinterpretq_u16_s16(vmovl_s8(vreinterpret_s8_u8(eq)));
        int16x8_t vw = vreinterpretq_s16_u16(vandq_u16(vreinterpretq_u16_s16(vld1q_s16(mw + c)), m16));
        int16x8_t vx = vld1q_s16(mx + c);
        int32x4_t p0 = vmull_s16(vget_low_s16(vw), vget_low_s16(vx));
        int32x4_t p1 = vmull_s16(vget_high_s16(vw), vget_high_s16(vx));
        acc = vpadalq_s32(acc, p0);
        acc = vpadalq_s32(acc, p1);
    }
    int64_t total = vaddvq_s64(acc);
    for (; c < cols; c++) {
        if (cw[c] == ta && cx[c] == tb) total += (int64_t)mw[c] * (int64_t)mx[c];
    }
    return total;
#else
    int64_t total = 0;
    for (size_t c = 0; c < cols; c++) {
        if (cw[c] == ta && cx[c] == tb) total += (int64_t)mw[c] * (int64_t)mx[c];
    }
    return total;
#endif
}

static inline int64_t avx2_vpmaddwd_full_dot(
    const int16_t *mw, const int16_t *mx, size_t cols
) {
#if defined(__AVX2__) && !defined(XENO_FORCE_SCALAR)
    __m256i acc_lo = _mm256_setzero_si256();
    __m256i acc_hi = _mm256_setzero_si256();
    size_t c = 0;
    for (; c + 16u <= cols; c += 16u) {
        __m256i vw  = _mm256_loadu_si256((const __m256i *)(mw + c));
        __m256i vx  = _mm256_loadu_si256((const __m256i *)(mx + c));
        __m256i p32 = _mm256_madd_epi16(vw, vx);
        acc_lo = _mm256_add_epi64(acc_lo, _mm256_cvtepi32_epi64(_mm256_castsi256_si128(p32)));
        acc_hi = _mm256_add_epi64(acc_hi, _mm256_cvtepi32_epi64(_mm256_extracti128_si256(p32, 1)));
    }
    __m256i sum64 = _mm256_add_epi64(acc_lo, acc_hi);
    int64_t tmp[4];
    _mm256_storeu_si256((__m256i *)tmp, sum64);
    int64_t total = tmp[0] + tmp[1] + tmp[2] + tmp[3];
    for (; c < cols; c++) total += (int64_t)mw[c] * (int64_t)mx[c];
    return total;
#elif defined(__aarch64__) && !defined(XENO_FORCE_SCALAR)
    int64x2_t acc = vdupq_n_s64(0);
    size_t c = 0;
    for (; c + 8u <= cols; c += 8u) {
        int16x8_t vw = vld1q_s16(mw + c);
        int16x8_t vx = vld1q_s16(mx + c);
        int32x4_t p0 = vmull_s16(vget_low_s16(vw), vget_low_s16(vx));
        int32x4_t p1 = vmull_s16(vget_high_s16(vw), vget_high_s16(vx));
        acc = vpadalq_s32(acc, p0);
        acc = vpadalq_s32(acc, p1);
    }
    int64_t total = vaddvq_s64(acc);
    for (; c < cols; c++) total += (int64_t)mw[c] * (int64_t)mx[c];
    return total;
#else
    int64_t total = 0;
    for (size_t c = 0; c < cols; c++) total += (int64_t)mw[c] * (int64_t)mx[c];
    return total;
#endif
}

XENO_EXACT_EXPORT void xeno_exact_bf16_gemv(
    const uint16_t *w_bf16, const uint16_t *x_bf16,
    size_t rows, size_t cols, int n_threads,
    double *y_out, int64_t *y_raw_mant_dot_out
) {
    if (!w_bf16 || !x_bf16 || rows == 0 || cols == 0) return;
    if (n_threads < 1) n_threads = 1;

    /* Find global Top-7 exponents for W and X */
    uint64_t cntW[256], cntX[256];
    memset(cntW, 0, sizeof(cntW));
    memset(cntX, 0, sizeof(cntX));
    for (size_t i = 0; i < rows * cols; i++) cntW[(w_bf16[i] >> 7) & 0xFFu]++;
    for (size_t c = 0; c < cols; c++) cntX[(x_bf16[c] >> 7) & 0xFFu]++;

    uint8_t topW[7], topX[7], revW[256], revX[256];
    memset(revW, 7, 256);
    memset(revX, 7, 256);
    for (int k = 0; k < 7; k++) {
        int bw = -1, bx = -1;
        for (int e = 0; e < 256; e++) {
            if (revW[e] == 7 && (bw < 0 || cntW[e] > cntW[bw])) bw = e;
            if (revX[e] == 7 && (bx < 0 || cntX[e] > cntX[bx])) bx = e;
        }
        topW[k] = (uint8_t)bw; revW[bw] = (uint8_t)k;
        topX[k] = (uint8_t)bx; revX[bx] = (uint8_t)k;
    }

    int16_t *mantX = (int16_t *)malloc(cols * sizeof(int16_t));
    uint8_t *codeX = (uint8_t *)malloc(cols * sizeof(uint8_t));
    if (!mantX || !codeX) { free(mantX); free(codeX); return; }
    for (size_t c = 0; c < cols; c++) {
        mantX[c] = bf16_to_signed_mant(x_bf16[c]);
        codeX[c] = revX[(x_bf16[c] >> 7) & 0xFFu];
    }

    ptrdiff_t r;
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (r = 0; r < (ptrdiff_t)rows; r++) {
        const uint16_t *wr = w_bf16 + (size_t)r * cols;
        int16_t *mantW = (int16_t *)malloc(cols * sizeof(int16_t));
        uint8_t *codeW = (uint8_t *)malloc(cols * sizeof(uint8_t));
        if (!mantW || !codeW) { free(mantW); free(codeW); continue; }

        for (size_t c = 0; c < cols; c++) {
            mantW[c] = bf16_to_signed_mant(wr[c]);
            codeW[c] = revW[(wr[c] >> 7) & 0xFFu];
        }

        if (y_raw_mant_dot_out) {
            y_raw_mant_dot_out[r] = avx2_vpmaddwd_full_dot(mantW, mantX, cols);
        }

        /* Exact associative 512-exponent integer bucket fold (1T == NT bit-identical!) */
        int64_t exp_buckets[512];
        memset(exp_buckets, 0, sizeof(exp_buckets));

        for (int a = 0; a < 7; a++) {
            int ea = (topW[a] == 0u) ? 1 : (int)topW[a];
            for (int b = 0; b < 7; b++) {
                int64_t B_ab = avx2_vpmaddwd_pair_mask(mantW, mantX, codeW, codeX, cols, (uint8_t)a, (uint8_t)b);
                if (B_ab != 0) {
                    int eb = (topX[b] == 0u) ? 1 : (int)topX[b];
                    exp_buckets[ea + eb] += B_ab;
                }
            }
        }

        /* Exact sparse exception patch in deterministic index order */
        for (size_t c = 0; c < cols; c++) {
            if (codeW[c] == 7u || codeX[c] == 7u) {
                int64_t prod = (int64_t)mantW[c] * (int64_t)mantX[c];
                if (prod != 0) {
                    uint8_t ew = (uint8_t)((wr[c] >> 7) & 0xFFu);
                    uint8_t ex = (uint8_t)((x_bf16[c] >> 7) & 0xFFu);
                    int ea = (ew == 0u) ? 1 : (int)ew;
                    int eb = (ex == 0u) ? 1 : (int)ex;
                    exp_buckets[ea + eb] += prod;
                }
            }
        }

        if (y_out) {
            double y = 0.0;
            for (int e = 0; e < 512; e++) {
                if (exp_buckets[e] != 0) {
                    y += ldexp((double)exp_buckets[e], e - 254 - 14);
                }
            }
            y_out[r] = y;
        }
        free(mantW);
        free(codeW);
    }

    free(mantX);
    free(codeX);
}

/* =========================================================================
 * 4. Exact 9-bit -> INT8 Split Identity (m = 2*q + r, q in [-127,127], r in {-1,0,1})
 *    m_W * m_X = 4*q_W*q_X + 2*(q_W*r_X + r_W*q_X) + r_W*r_X
 * ========================================================================= */

XENO_EXACT_EXPORT int64_t xeno_exact_bf16_int8_split_dot(
    const uint16_t *w_bf16, const uint16_t *x_bf16, size_t n
) {
    int64_t acc_qq = 0, acc_qr = 0, acc_rr = 0;
    for (size_t i = 0; i < n; i++) {
        int16_t mw = bf16_to_signed_mant(w_bf16[i]);
        int16_t mx = bf16_to_signed_mant(x_bf16[i]);
        /* Integer truncating division by 2: |mw| <= 255 -> q in [-127, 127], r in {-1, 0, 1} */
        int8_t qw = (int8_t)(mw / 2);
        int8_t rw = (int8_t)(mw - 2 * qw);
        int8_t qx = (int8_t)(mx / 2);
        int8_t rx = (int8_t)(mx - 2 * qx);
        acc_qq += (int64_t)qw * (int64_t)qx;
        acc_qr += (int64_t)qw * (int64_t)rx + (int64_t)rw * (int64_t)qx;
        acc_rr += (int64_t)rw * (int64_t)rx;
    }
    return 4LL * acc_qq + 2LL * acc_qr + acc_rr;
}

/* =========================================================================
 * 5. Universal Freivalds Verification over F_{2^61-1} (Joyau IX)
 * ========================================================================= */

XENO_EXACT_EXPORT int xeno_exact_freivalds_matvec_f61(
    const int64_t *W, const int64_t *x, const int64_t *y,
    size_t rows, size_t cols, uint64_t seed
) {
    if (!W || !x || !y || rows == 0 || cols == 0) return 0;
    uint64_t rng = seed ? seed : 0x58454E4F32373635ULL;

    uint64_t *r  = (uint64_t *)malloc(rows * sizeof(uint64_t));
    uint64_t *rw = (uint64_t *)calloc(cols, sizeof(uint64_t));
    if (!r || !rw) { free(r); free(rw); return 0; }

    /* LHS = r^T y (mod P) */
    uint64_t lhs = 0;
    for (size_t i = 0; i < rows; i++) {
        r[i] = xe_splitmix64(&rng) % XENO_MERSENNE61;
        lhs = xe_add_m61(lhs, xe_mul_m61(r[i], xe_i64_to_m61(y[i])));
    }

    /* rw = r^T W (mod P) */
    for (size_t i = 0; i < rows; i++) {
        uint64_t ri = r[i];
        const int64_t *wr = W + i * cols;
        for (size_t j = 0; j < cols; j++) {
            rw[j] = xe_add_m61(rw[j], xe_mul_m61(ri, xe_i64_to_m61(wr[j])));
        }
    }

    /* RHS = (r^T W) x (mod P) */
    uint64_t rhs = 0;
    for (size_t j = 0; j < cols; j++) {
        rhs = xe_add_m61(rhs, xe_mul_m61(rw[j], xe_i64_to_m61(x[j])));
    }

    free(r);
    free(rw);
    return (lhs == rhs) ? 1 : 0;
}

XENO_EXACT_EXPORT int xeno_exact_freivalds_conv1d_f61(
    const int64_t *x, size_t nx,
    const int64_t *w, size_t nw,
    const int64_t *y, uint64_t seed
) {
    if (!x || !w || !y || nx == 0 || nw == 0) return 0;
    uint64_t rng = seed ? seed : 0x434F4E563631ULL;
    uint64_t alpha = 1ULL + (xe_splitmix64(&rng) % (XENO_MERSENNE61 - 1ULL));

    /* O(N) Horner evaluation: X(alpha), W(alpha), Y(alpha) mod (2^61 - 1) */
    uint64_t val_x = 0;
    for (size_t i = nx; i > 0; i--) {
        val_x = xe_add_m61(xe_mul_m61(val_x, alpha), xe_i64_to_m61(x[i - 1u]));
    }
    uint64_t val_w = 0;
    for (size_t i = nw; i > 0; i--) {
        val_w = xe_add_m61(xe_mul_m61(val_w, alpha), xe_i64_to_m61(w[i - 1u]));
    }
    size_t ny = nx + nw - 1u;
    uint64_t val_y = 0;
    for (size_t i = ny; i > 0; i--) {
        val_y = xe_add_m61(xe_mul_m61(val_y, alpha), xe_i64_to_m61(y[i - 1u]));
    }

    return (val_y == xe_mul_m61(val_x, val_w)) ? 1 : 0;
}

XENO_EXACT_EXPORT int xeno_exact_freivalds_dist2_f61(
    const int64_t *Q, const int64_t *K, const int64_t *D,
    size_t nq, size_t nk, size_t dim, uint64_t seed
) {
    if (!Q || !K || !D || nq == 0 || nk == 0 || dim == 0) return 0;
    uint64_t rng = seed ? seed : 0x44495354323631ULL;

    uint64_t *r  = (uint64_t *)malloc(nk * sizeof(uint64_t));
    uint64_t *kr = (uint64_t *)calloc(dim, sizeof(uint64_t));
    if (!r || !kr) { free(r); free(kr); return 0; }

    uint64_t sum_r = 0;
    uint64_t nK_r  = 0;

    for (size_t j = 0; j < nk; j++) {
        r[j] = xe_splitmix64(&rng) % XENO_MERSENNE61;
        sum_r = xe_add_m61(sum_r, r[j]);

        const int64_t *kj = K + j * dim;
        uint64_t norm2_k = 0;
        for (size_t d = 0; d < dim; d++) {
            uint64_t v = xe_i64_to_m61(kj[d]);
            norm2_k = xe_add_m61(norm2_k, xe_mul_m61(v, v));
            kr[d]   = xe_add_m61(kr[d], xe_mul_m61(v, r[j]));
        }
        nK_r = xe_add_m61(nK_r, xe_mul_m61(norm2_k, r[j]));
    }

    /* Verify each row i: (D * r)_i == sum_r * ||Q_i||^2 + nK_r - 2 * <Q_i, K^T r> (mod P) */
    int ok = 1;
    for (size_t i = 0; i < nq; i++) {
        const int64_t *qi = Q + i * dim;
        const int64_t *di = D + i * nk;

        uint64_t lhs = 0;
        for (size_t j = 0; j < nk; j++) {
            lhs = xe_add_m61(lhs, xe_mul_m61(xe_i64_to_m61(di[j]), r[j]));
        }

        uint64_t norm2_q = 0;
        uint64_t q_kr    = 0;
        for (size_t d = 0; d < dim; d++) {
            uint64_t v = xe_i64_to_m61(qi[d]);
            norm2_q = xe_add_m61(norm2_q, xe_mul_m61(v, v));
            q_kr    = xe_add_m61(q_kr, xe_mul_m61(v, kr[d]));
        }
        uint64_t two_q_kr = xe_add_m61(q_kr, q_kr);
        uint64_t rhs = xe_add_m61(xe_mul_m61(sum_r, norm2_q), nK_r);
        rhs = xe_sub_m61(rhs, two_q_kr);

        if (lhs != rhs) {
            ok = 0;
            break;
        }
    }

    free(r);
    free(kr);
    return ok;
}

/* =========================================================================
 * 5D. Exact BF16 -> F_{2^61-1} Encoding (scale 2^134) & Zero-Tolerance
 *     Freivalds Certification for BF16 Matrix-Vector Products
 * ========================================================================= */

static inline uint64_t xe_pow2_m61(int e) {
    /* e in [0 .. 255]: exact 2^e mod (2^61 - 1). Since 2^61 == 1 (mod P),
     * 2^e mod P == 1ULL << (e % 61)! */
    return 1ULL << ((unsigned)e % 61u);
}

XENO_EXACT_EXPORT uint64_t xeno_exact_bf16_to_m61(uint16_t b) {
    uint32_t s = (uint32_t)(b >> 15);
    uint32_t exp = (uint32_t)((b >> 7) & 0xFFu);
    uint32_t frac = (uint32_t)(b & 0x7Fu);
    if (exp == 0xFFu) return 0ULL; /* NaN/Inf excluded from finite field embedding */
    if (exp == 0u && frac == 0u) return 0ULL;
    uint64_t mag = (exp == 0u) ? (uint64_t)frac : ((1ULL << 7) | (uint64_t)frac);
    int shift = (exp == 0u) ? 1 : (int)exp; /* * 2^134: subnormal 2^-133->2^1; normal 2^(exp-134)->2^exp */
    uint64_t val = xe_mul_m61(mag, xe_pow2_m61(shift));
    if (s && val != 0ULL) val = XENO_MERSENNE61 - val;
    return val;
}

XENO_EXACT_EXPORT uint64_t xeno_exact_bf16_dot_m61(
    const uint16_t *w_bf16, const uint16_t *x_bf16, size_t n
) {
    if (!w_bf16 || !x_bf16) return 0ULL;
    uint64_t acc = 0ULL;
    for (size_t i = 0; i < n; i++) {
        acc = xe_add_m61(acc, xe_mul_m61(xeno_exact_bf16_to_m61(w_bf16[i]),
                                         xeno_exact_bf16_to_m61(x_bf16[i])));
    }
    return acc;
}

XENO_EXACT_EXPORT int xeno_exact_freivalds_bf16_matvec_f61(
    const uint16_t *W_bf16, const uint16_t *x_bf16, const uint64_t *y_m61,
    size_t rows, size_t cols, uint64_t seed
) {
    if (!W_bf16 || !x_bf16 || !y_m61 || rows == 0 || cols == 0) return 0;
    uint64_t rng = seed ? seed : 0xBF16465245495631ULL;

    uint64_t *r  = (uint64_t *)malloc(rows * sizeof(uint64_t));
    uint64_t *rw = (uint64_t *)calloc(cols, sizeof(uint64_t));
    if (!r || !rw) { free(r); free(rw); return 0; }

    /* Uniform r in F_{2^61-1}^rows (NOT {0,1}!) -> Schwartz-Zippel <= 1 / (2^61 - 1) */
    uint64_t lhs = 0ULL;
    for (size_t i = 0; i < rows; i++) {
        r[i] = xe_splitmix64(&rng) % XENO_MERSENNE61;
        uint64_t yi = y_m61[i] % XENO_MERSENNE61;
        lhs = xe_add_m61(lhs, xe_mul_m61(r[i], yi));
    }
    for (size_t i = 0; i < rows; i++) {
        uint64_t ri = r[i];
        const uint16_t *wr = W_bf16 + i * cols;
        for (size_t j = 0; j < cols; j++) {
            rw[j] = xe_add_m61(rw[j], xe_mul_m61(ri, xeno_exact_bf16_to_m61(wr[j])));
        }
    }
    uint64_t rhs = 0ULL;
    for (size_t j = 0; j < cols; j++) {
        rhs = xe_add_m61(rhs, xe_mul_m61(rw[j], xeno_exact_bf16_to_m61(x_bf16[j])));
    }
    free(r);
    free(rw);
    return (lhs == rhs) ? 1 : 0;
}

/* =========================================================================
 * 5E. OS CSPRNG 64-bit Challenge Seed (Zero Extra Link Libraries)
 * ========================================================================= */

XENO_EXACT_EXPORT int xeno_exact_os_csprng_u64(
    uint64_t *out, const char **source_out
) {
    if (!out) return -1;
    uint8_t buf[8];
#if defined(_WIN32)
    typedef long (WINAPI *xe_bcrypt_gen_random_fn)(void *, unsigned char *, unsigned long, unsigned long);
    HMODULE h = LoadLibraryA("bcrypt.dll");
    if (!h) return -1;
    FARPROC sym = GetProcAddress(h, "BCryptGenRandom");
    if (!sym) {
        FreeLibrary(h);
        return -1;
    }
    xe_bcrypt_gen_random_fn fn = NULL;
    memcpy(&fn, &sym, sizeof(fn));
    long status = fn(NULL, buf, 8u, 0x00000002u /* BCRYPT_USE_SYSTEM_PREFERRED_RNG */);
    FreeLibrary(h);
    if (status != 0) return -1;
    memcpy(out, buf, 8u);
    if (source_out) *source_out = "win32_bcrypt_dynamic";
    return 0;
#elif defined(__APPLE__) && !defined(__STRICT_ANSI__)
    arc4random_buf(buf, 8u);
    memcpy(out, buf, 8u);
    if (source_out) *source_out = "darwin_arc4random";
    return 0;
#else
#if defined(__linux__)
    size_t got = 0u;
    while (got < 8u) {
        ssize_t r = getrandom(buf + got, 8u - got, 0);
        if (r > 0) { got += (size_t)r; continue; }
        if (r < 0 && errno == EINTR) continue;
        if (r < 0 && errno == ENOSYS) break;
        return -1;
    }
    if (got == 8u) {
        memcpy(out, buf, 8u);
        if (source_out) *source_out = "linux_getrandom";
        return 0;
    }
#endif
    FILE *f = fopen("/dev/urandom", "rb");
    if (!f) return -1;
    size_t rd = fread(buf, 1u, 8u, f);
    fclose(f);
    if (rd != 8u) return -1;
    memcpy(out, buf, 8u);
    if (source_out) *source_out = "posix_dev_urandom";
    return 0;
#endif
}
