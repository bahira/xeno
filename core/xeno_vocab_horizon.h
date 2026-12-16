/*
 * core/xeno_vocab_horizon.h — Vocabulary Horizon: Certified Exact AVX2 INT8 LM-Head Engine
 *
 * Self-contained, header-only, zero-dependency C99 + AVX2 + OpenMP engine.
 * Combines row-wise INT8 AVX2 (vpmaddubsw + vpmaddwd) LM-head GEMV with 2-tier
 * outward-rounded Dual AABB (int8) ∩ L2 Ball geometric pruning (Super-Pages of
 * 256 rows + L1-resident Blocks of 16 rows) and Top-Down Gumbel-Max certification.
 *
 * Compile with:
 *   gcc -O3 -march=native -ffp-contract=off -fopenmp -Wall -Wextra -Werror -std=c99
 *   (-ffp-contract=off is required so FMA contraction never breaks outward-rounded bounds.)
 *
 * Public API:
 *   - xeno_vh_build / xeno_vh_free          : Quantize W [V x D] (+ optional bias) into 2-tier index
 *   - xeno_vh_dense_logits                  : Dense AVX2 INT8 reference logits (8-row blocked)
 *   - xeno_vh_argmax                        : Exact certified Top-1 (0-miss vs dense INT8)
 *   - xeno_vh_topk                          : Exact certified Top-K (0-miss vs dense INT8)
 *   - xeno_vh_sample_certified              : Exact certified Top-Down Gumbel-Max categorical sampler
 *   - xeno_vh_sample_dense_oracle           : Dense reference Gumbel-Max sampler (same RNG tree)
 */

#ifndef XENO_VOCAB_HORIZON_H
#define XENO_VOCAB_HORIZON_H

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__) && !defined(XENO_FORCE_SCALAR)
#include <immintrin.h>
#elif defined(__aarch64__) && !defined(XENO_FORCE_SCALAR)
#include <arm_neon.h>
#endif

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(_WIN32)
#include <malloc.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Constants & Platform Helpers
 * ============================================================================ */

#define XENO_VH_BLOCK          16u
#define XENO_VH_SUPERPAGE      256u
#define XENO_VH_BLOCKS_PER_PG  (XENO_VH_SUPERPAGE / XENO_VH_BLOCK)
#define XENO_VH_ALIGN          32u
#define XENO_VH_ETA            1.0001
#define XENO_VH_EPS            1e-5
#define XENO_VH_NEG_INF        (-3.402823466e+38f)

static inline void *xeno_vh_aligned_alloc(size_t size) {
    if (size == 0) size = XENO_VH_ALIGN;
    size_t padded = (size + (XENO_VH_ALIGN - 1u)) & ~(size_t)(XENO_VH_ALIGN - 1u);
#if defined(_WIN32)
    return _aligned_malloc(padded, XENO_VH_ALIGN);
#else
    void *ptr = NULL;
    if (posix_memalign(&ptr, XENO_VH_ALIGN, padded) != 0) return NULL;
    return ptr;
#endif
}

static inline void xeno_vh_aligned_free(void *ptr) {
    if (!ptr) return;
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

static inline int xeno_vh_clamp_i32(int v, int lo, int hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

/* ============================================================================
 * AVX2 / AVX-VNNI INT8 Dot Product Primitives (u8 weight x s8 7-bit query)
 * ============================================================================ */

#if defined(__AVX2__) && !defined(XENO_FORCE_SCALAR)
static inline int32_t xeno_vh_hsum256_i32(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

#if defined(__AVXVNNI__) || (defined(__AVX512VNNI__) && defined(__AVX512VL__))
#define XENO_VH_DOT_INIT() ((void)0)
#define XENO_VH_DOT_U8S8(acc, w, x) ((acc) = _mm256_dpbusd_epi32((acc), (w), (x)))
#else
#define XENO_VH_DOT_INIT() const __m256i vh_ones = _mm256_set1_epi16(1)
#define XENO_VH_DOT_U8S8(acc, w, x) \
    ((acc) = _mm256_add_epi32((acc), _mm256_madd_epi16(_mm256_maddubs_epi16((w), (x)), vh_ones)))
#endif

static inline int32_t xeno_vh_dot_u8s8(const uint8_t *w, const int8_t *x, uint32_t d_pad) {
    XENO_VH_DOT_INIT();
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    uint32_t c = 0;
    for (; c + 64u <= d_pad; c += 64u) {
        __m256i w0 = _mm256_load_si256((const __m256i *)(w + c));
        __m256i x0 = _mm256_load_si256((const __m256i *)(x + c));
        __m256i w1 = _mm256_load_si256((const __m256i *)(w + c + 32u));
        __m256i x1 = _mm256_load_si256((const __m256i *)(x + c + 32u));
        XENO_VH_DOT_U8S8(acc0, w0, x0);
        XENO_VH_DOT_U8S8(acc1, w1, x1);
    }
    for (; c < d_pad; c += 32u) {
        __m256i w0 = _mm256_load_si256((const __m256i *)(w + c));
        __m256i x0 = _mm256_load_si256((const __m256i *)(x + c));
        XENO_VH_DOT_U8S8(acc0, w0, x0);
    }
    return xeno_vh_hsum256_i32(_mm256_add_epi32(acc0, acc1));
}

/* Dual AABB upper-bound dot: dot(hi, x_pos) + dot(lo, x_neg) in a single pass */
static inline int32_t xeno_vh_dot_aabb_ub(const uint8_t *box_lo, const uint8_t *box_hi,
                                          const int8_t *x_pos, const int8_t *x_neg,
                                          uint32_t d_pad) {
    XENO_VH_DOT_INIT();
    __m256i acc_p = _mm256_setzero_si256();
    __m256i acc_n = _mm256_setzero_si256();
    for (uint32_t c = 0; c < d_pad; c += 32u) {
        __m256i hi = _mm256_load_si256((const __m256i *)(box_hi + c));
        __m256i lo = _mm256_load_si256((const __m256i *)(box_lo + c));
        __m256i xp = _mm256_load_si256((const __m256i *)(x_pos + c));
        __m256i xn = _mm256_load_si256((const __m256i *)(x_neg + c));
        XENO_VH_DOT_U8S8(acc_p, hi, xp);
        XENO_VH_DOT_U8S8(acc_n, lo, xn);
    }
    return xeno_vh_hsum256_i32(_mm256_add_epi32(acc_p, acc_n));
}

/* 8-row register-blocked AVX2 INT8 GEMV over 8 contiguous rows */
static inline void xeno_vh_dot8_u8s8(const uint8_t *w_base, uint32_t d_pad,
                                     const int8_t *x, int32_t out_s[8]) {
    XENO_VH_DOT_INIT();
    __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
    __m256i a4 = a0, a5 = a0, a6 = a0, a7 = a0;
    for (uint32_t c = 0; c < d_pad; c += 32u) {
        __m256i xv = _mm256_load_si256((const __m256i *)(x + c));
        XENO_VH_DOT_U8S8(a0, _mm256_load_si256((const __m256i *)(w_base + (size_t)0u * d_pad + c)), xv);
        XENO_VH_DOT_U8S8(a1, _mm256_load_si256((const __m256i *)(w_base + (size_t)1u * d_pad + c)), xv);
        XENO_VH_DOT_U8S8(a2, _mm256_load_si256((const __m256i *)(w_base + (size_t)2u * d_pad + c)), xv);
        XENO_VH_DOT_U8S8(a3, _mm256_load_si256((const __m256i *)(w_base + (size_t)3u * d_pad + c)), xv);
        XENO_VH_DOT_U8S8(a4, _mm256_load_si256((const __m256i *)(w_base + (size_t)4u * d_pad + c)), xv);
        XENO_VH_DOT_U8S8(a5, _mm256_load_si256((const __m256i *)(w_base + (size_t)5u * d_pad + c)), xv);
        XENO_VH_DOT_U8S8(a6, _mm256_load_si256((const __m256i *)(w_base + (size_t)6u * d_pad + c)), xv);
        XENO_VH_DOT_U8S8(a7, _mm256_load_si256((const __m256i *)(w_base + (size_t)7u * d_pad + c)), xv);
    }
    out_s[0] = xeno_vh_hsum256_i32(a0);
    out_s[1] = xeno_vh_hsum256_i32(a1);
    out_s[2] = xeno_vh_hsum256_i32(a2);
    out_s[3] = xeno_vh_hsum256_i32(a3);
    out_s[4] = xeno_vh_hsum256_i32(a4);
    out_s[5] = xeno_vh_hsum256_i32(a5);
    out_s[6] = xeno_vh_hsum256_i32(a6);
    out_s[7] = xeno_vh_hsum256_i32(a7);
}

static inline void xeno_vh_strip_dot4(const int8_t *col0, const int8_t *col1,
                                      const int8_t *col2, const int8_t *col3,
                                      int16_t x0, int16_t x1, int16_t x2, int16_t x3,
                                      uint32_t len, int32_t *pdot) {
    const __m256i vx0 = _mm256_set1_epi16(x0);
    const __m256i vx1 = _mm256_set1_epi16(x1);
    const __m256i vx2 = _mm256_set1_epi16(x2);
    const __m256i vx3 = _mm256_set1_epi16(x3);
    for (uint32_t j = 0; j < len; j += 16u) {
        __m256i w0 = _mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(const void *)(col0 + j)));
        __m256i w1 = _mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(const void *)(col1 + j)));
        __m256i w2 = _mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(const void *)(col2 + j)));
        __m256i w3 = _mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(const void *)(col3 + j)));
        __m256i s = _mm256_mullo_epi16(w0, vx0);
        s = _mm256_add_epi16(s, _mm256_mullo_epi16(w1, vx1));
        s = _mm256_add_epi16(s, _mm256_mullo_epi16(w2, vx2));
        s = _mm256_add_epi16(s, _mm256_mullo_epi16(w3, vx3));
        __m256i p0 = _mm256_loadu_si256((const __m256i *)(const void *)(pdot + j));
        __m256i p1 = _mm256_loadu_si256((const __m256i *)(const void *)(pdot + j + 8u));
        __m256i d0 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(s));
        __m256i d1 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(s, 1));
        _mm256_storeu_si256((__m256i *)(void *)(pdot + j),      _mm256_add_epi32(p0, d0));
        _mm256_storeu_si256((__m256i *)(void *)(pdot + j + 8u), _mm256_add_epi32(p1, d1));
    }
}

static inline void xeno_vh_strip_dot2(const int8_t *col0, const int8_t *col1,
                                      int16_t x0, int16_t x1, uint32_t len,
                                      int32_t *pdot) {
    uint32_t pack_x = ((uint32_t)(uint16_t)x0) | (((uint32_t)(uint16_t)x1) << 16);
    __m256i vx01 = _mm256_set1_epi32((int)pack_x);
    for (uint32_t j = 0; j < len; j += 16u) {
        __m128i w0 = _mm_load_si128((const __m128i *)(const void *)(col0 + j));
        __m128i w1 = _mm_load_si128((const __m128i *)(const void *)(col1 + j));
        __m256i lo16 = _mm256_cvtepi8_epi16(_mm_unpacklo_epi8(w0, w1));
        __m256i hi16 = _mm256_cvtepi8_epi16(_mm_unpackhi_epi8(w0, w1));
        __m256i pd0 = _mm256_loadu_si256((const __m256i *)(const void *)(pdot + j));
        __m256i pd1 = _mm256_loadu_si256((const __m256i *)(const void *)(pdot + j + 8u));
        _mm256_storeu_si256((__m256i *)(void *)(pdot + j),      _mm256_add_epi32(pd0, _mm256_madd_epi16(lo16, vx01)));
        _mm256_storeu_si256((__m256i *)(void *)(pdot + j + 8u), _mm256_add_epi32(pd1, _mm256_madd_epi16(hi16, vx01)));
    }
}

static inline void xeno_vh_strip_dot1(const int8_t *col0, int16_t x0, uint32_t len,
                                      int32_t *pdot) {
    int32_t vx = (int32_t)x0;
    for (uint32_t j = 0; j < len; j++) pdot[j] += (int32_t)col0[j] * vx;
}
#elif defined(__aarch64__) && !defined(XENO_FORCE_SCALAR)
static inline int32_t xeno_vh_dot_u8s8(const uint8_t *w, const int8_t *x, uint32_t d_pad) {
    int32x4_t acc0 = vdupq_n_s32(0), acc1 = vdupq_n_s32(0);
    for (uint32_t c = 0; c < d_pad; c += 16u) {
        uint8x16_t wu = vld1q_u8(w + c);
        int8x16_t  xs = vld1q_s8(x + c);
        int16x8_t wlo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(wu)));
        int16x8_t whi = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(wu)));
        int16x8_t xlo = vmovl_s8(vget_low_s8(xs));
        int16x8_t xhi = vmovl_s8(vget_high_s8(xs));
        acc0 = vmlal_s16(acc0, vget_low_s16(wlo), vget_low_s16(xlo));
        acc1 = vmlal_s16(acc1, vget_high_s16(wlo), vget_high_s16(xlo));
        acc0 = vmlal_s16(acc0, vget_low_s16(whi), vget_low_s16(xhi));
        acc1 = vmlal_s16(acc1, vget_high_s16(whi), vget_high_s16(xhi));
    }
    return vaddvq_s32(vaddq_s32(acc0, acc1));
}

static inline int32_t xeno_vh_dot_aabb_ub(const uint8_t *box_lo, const uint8_t *box_hi,
                                          const int8_t *x_pos, const int8_t *x_neg,
                                          uint32_t d_pad) {
    int32x4_t acc_p0 = vdupq_n_s32(0), acc_p1 = vdupq_n_s32(0);
    int32x4_t acc_n0 = vdupq_n_s32(0), acc_n1 = vdupq_n_s32(0);
    for (uint32_t c = 0; c < d_pad; c += 16u) {
        uint8x16_t hi = vld1q_u8(box_hi + c);
        uint8x16_t lo = vld1q_u8(box_lo + c);
        int8x16_t  xp = vld1q_s8(x_pos + c);
        int8x16_t  xn = vld1q_s8(x_neg + c);

        int16x8_t h0 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(hi)));
        int16x8_t h1 = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(hi)));
        int16x8_t l0 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(lo)));
        int16x8_t l1 = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(lo)));
        int16x8_t p0 = vmovl_s8(vget_low_s8(xp)),  p1 = vmovl_s8(vget_high_s8(xp));
        int16x8_t n0 = vmovl_s8(vget_low_s8(xn)),  n1 = vmovl_s8(vget_high_s8(xn));

        acc_p0 = vmlal_s16(acc_p0, vget_low_s16(h0), vget_low_s16(p0));
        acc_p1 = vmlal_s16(acc_p1, vget_high_s16(h0), vget_high_s16(p0));
        acc_p0 = vmlal_s16(acc_p0, vget_low_s16(h1), vget_low_s16(p1));
        acc_p1 = vmlal_s16(acc_p1, vget_high_s16(h1), vget_high_s16(p1));

        acc_n0 = vmlal_s16(acc_n0, vget_low_s16(l0), vget_low_s16(n0));
        acc_n1 = vmlal_s16(acc_n1, vget_high_s16(l0), vget_high_s16(n0));
        acc_n0 = vmlal_s16(acc_n0, vget_low_s16(l1), vget_low_s16(n1));
        acc_n1 = vmlal_s16(acc_n1, vget_high_s16(l1), vget_high_s16(n1));
    }
    return vaddvq_s32(vaddq_s32(vaddq_s32(acc_p0, acc_p1), vaddq_s32(acc_n0, acc_n1)));
}

static inline void xeno_vh_dot8_u8s8(const uint8_t *w_base, uint32_t d_pad,
                                     const int8_t *x, int32_t out_s[8]) {
    int32x4_t a0 = vdupq_n_s32(0), a1 = a0, a2 = a0, a3 = a0;
    int32x4_t a4 = a0, a5 = a0, a6 = a0, a7 = a0;
    for (uint32_t c = 0; c < d_pad; c += 16u) {
        int8x16_t xs = vld1q_s8(x + c);
        int16x8_t xlo = vmovl_s8(vget_low_s8(xs));
        int16x8_t xhi = vmovl_s8(vget_high_s8(xs));
        int16x4_t xl0 = vget_low_s16(xlo), xl1 = vget_high_s16(xlo);
        int16x4_t xh0 = vget_low_s16(xhi), xh1 = vget_high_s16(xhi);

        #define XENO_VH_NEON_ROW(rk, acc) do { \
            uint8x16_t wu = vld1q_u8(w_base + (size_t)(rk) * d_pad + c); \
            int16x8_t wlo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(wu))); \
            int16x8_t whi = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(wu))); \
            (acc) = vmlal_s16((acc), vget_low_s16(wlo),  xl0); \
            (acc) = vmlal_s16((acc), vget_high_s16(wlo), xl1); \
            (acc) = vmlal_s16((acc), vget_low_s16(whi),  xh0); \
            (acc) = vmlal_s16((acc), vget_high_s16(whi), xh1); \
        } while (0)

        XENO_VH_NEON_ROW(0u, a0);
        XENO_VH_NEON_ROW(1u, a1);
        XENO_VH_NEON_ROW(2u, a2);
        XENO_VH_NEON_ROW(3u, a3);
        XENO_VH_NEON_ROW(4u, a4);
        XENO_VH_NEON_ROW(5u, a5);
        XENO_VH_NEON_ROW(6u, a6);
        XENO_VH_NEON_ROW(7u, a7);
        #undef XENO_VH_NEON_ROW
    }
    out_s[0] = vaddvq_s32(a0); out_s[1] = vaddvq_s32(a1);
    out_s[2] = vaddvq_s32(a2); out_s[3] = vaddvq_s32(a3);
    out_s[4] = vaddvq_s32(a4); out_s[5] = vaddvq_s32(a5);
    out_s[6] = vaddvq_s32(a6); out_s[7] = vaddvq_s32(a7);
}

static inline void xeno_vh_strip_dot4(const int8_t *col0, const int8_t *col1,
                                      const int8_t *col2, const int8_t *col3,
                                      int16_t x0, int16_t x1, int16_t x2, int16_t x3,
                                      uint32_t len, int32_t *pdot) {
    const int16x8_t vx0 = vdupq_n_s16(x0), vx1 = vdupq_n_s16(x1);
    const int16x8_t vx2 = vdupq_n_s16(x2), vx3 = vdupq_n_s16(x3);
    for (uint32_t j = 0; j < len; j += 16u) {
        int8x16_t w0 = vld1q_s8(col0 + j), w1 = vld1q_s8(col1 + j);
        int8x16_t w2 = vld1q_s8(col2 + j), w3 = vld1q_s8(col3 + j);

        int16x8_t slo = vmulq_s16(vmovl_s8(vget_low_s8(w0)), vx0);
        slo = vaddq_s16(slo, vmulq_s16(vmovl_s8(vget_low_s8(w1)), vx1));
        slo = vaddq_s16(slo, vmulq_s16(vmovl_s8(vget_low_s8(w2)), vx2));
        slo = vaddq_s16(slo, vmulq_s16(vmovl_s8(vget_low_s8(w3)), vx3));

        int16x8_t shi = vmulq_s16(vmovl_s8(vget_high_s8(w0)), vx0);
        shi = vaddq_s16(shi, vmulq_s16(vmovl_s8(vget_high_s8(w1)), vx1));
        shi = vaddq_s16(shi, vmulq_s16(vmovl_s8(vget_high_s8(w2)), vx2));
        shi = vaddq_s16(shi, vmulq_s16(vmovl_s8(vget_high_s8(w3)), vx3));

        vst1q_s32(pdot + j,       vaddw_s16(vld1q_s32(pdot + j),       vget_low_s16(slo)));
        vst1q_s32(pdot + j + 4u,  vaddw_s16(vld1q_s32(pdot + j + 4u),  vget_high_s16(slo)));
        vst1q_s32(pdot + j + 8u,  vaddw_s16(vld1q_s32(pdot + j + 8u),  vget_low_s16(shi)));
        vst1q_s32(pdot + j + 12u, vaddw_s16(vld1q_s32(pdot + j + 12u), vget_high_s16(shi)));
    }
}

static inline void xeno_vh_strip_dot2(const int8_t *col0, const int8_t *col1,
                                      int16_t x0, int16_t x1, uint32_t len,
                                      int32_t *pdot) {
    const int16x8_t vx0 = vdupq_n_s16(x0), vx1 = vdupq_n_s16(x1);
    for (uint32_t j = 0; j < len; j += 16u) {
        int8x16_t w0 = vld1q_s8(col0 + j), w1 = vld1q_s8(col1 + j);
        int16x8_t slo = vaddq_s16(vmulq_s16(vmovl_s8(vget_low_s8(w0)), vx0),
                                  vmulq_s16(vmovl_s8(vget_low_s8(w1)), vx1));
        int16x8_t shi = vaddq_s16(vmulq_s16(vmovl_s8(vget_high_s8(w0)), vx0),
                                  vmulq_s16(vmovl_s8(vget_high_s8(w1)), vx1));
        vst1q_s32(pdot + j,       vaddw_s16(vld1q_s32(pdot + j),       vget_low_s16(slo)));
        vst1q_s32(pdot + j + 4u,  vaddw_s16(vld1q_s32(pdot + j + 4u),  vget_high_s16(slo)));
        vst1q_s32(pdot + j + 8u,  vaddw_s16(vld1q_s32(pdot + j + 8u),  vget_low_s16(shi)));
        vst1q_s32(pdot + j + 12u, vaddw_s16(vld1q_s32(pdot + j + 12u), vget_high_s16(shi)));
    }
}

static inline void xeno_vh_strip_dot1(const int8_t *col0, int16_t x0, uint32_t len,
                                      int32_t *pdot) {
    int32_t vx = (int32_t)x0;
    for (uint32_t j = 0; j < len; j++) pdot[j] += (int32_t)col0[j] * vx;
}
#else
static inline int32_t xeno_vh_dot_u8s8(const uint8_t *w, const int8_t *x, uint32_t d_pad) {
    int32_t s = 0;
    for (uint32_t c = 0; c < d_pad; c++) s += (int32_t)w[c] * (int32_t)x[c];
    return s;
}

static inline int32_t xeno_vh_dot_aabb_ub(const uint8_t *box_lo, const uint8_t *box_hi,
                                          const int8_t *x_pos, const int8_t *x_neg,
                                          uint32_t d_pad) {
    int32_t s = 0;
    for (uint32_t c = 0; c < d_pad; c++) {
        s += (int32_t)box_hi[c] * (int32_t)x_pos[c] + (int32_t)box_lo[c] * (int32_t)x_neg[c];
    }
    return s;
}

static inline void xeno_vh_dot8_u8s8(const uint8_t *w_base, uint32_t d_pad,
                                     const int8_t *x, int32_t out_s[8]) {
    for (uint32_t k = 0; k < 8u; k++) {
        out_s[k] = xeno_vh_dot_u8s8(w_base + (size_t)k * d_pad, x, d_pad);
    }
}

static inline void xeno_vh_strip_dot4(const int8_t *col0, const int8_t *col1,
                                      const int8_t *col2, const int8_t *col3,
                                      int16_t x0, int16_t x1, int16_t x2, int16_t x3,
                                      uint32_t len, int32_t *pdot) {
    int32_t vx0 = (int32_t)x0, vx1 = (int32_t)x1, vx2 = (int32_t)x2, vx3 = (int32_t)x3;
    for (uint32_t j = 0; j < len; j++) {
        pdot[j] += (int32_t)col0[j] * vx0 + (int32_t)col1[j] * vx1 +
                   (int32_t)col2[j] * vx2 + (int32_t)col3[j] * vx3;
    }
}

static inline void xeno_vh_strip_dot2(const int8_t *col0, const int8_t *col1,
                                      int16_t x0, int16_t x1, uint32_t len,
                                      int32_t *pdot) {
    int32_t vx0 = (int32_t)x0, vx1 = (int32_t)x1;
    for (uint32_t j = 0; j < len; j++) {
        pdot[j] += (int32_t)col0[j] * vx0 + (int32_t)col1[j] * vx1;
    }
}

static inline void xeno_vh_strip_dot1(const int8_t *col0, int16_t x0, uint32_t len,
                                      int32_t *pdot) {
    int32_t vx = (int32_t)x0;
    for (uint32_t j = 0; j < len; j++) pdot[j] += (int32_t)col0[j] * vx;
}
#endif

/* ============================================================================
 * Public Data Structures
 * ============================================================================ */

typedef struct {
    float    s_mu;      /* centroid quantization scale */
    float    s_box;     /* outward-rounded AABB quantization scale */
    float    radius;    /* outward-rounded L2 radius R_B = ETA * max ||W_r - mu_hat||_2 */
    float    b_max;     /* max bias in block/page */
    float    b_min;     /* min bias in block/page */
    uint32_t start;     /* first vocabulary row in block/page */
    uint32_t len;       /* number of rows (<= 16 or <= 256) */
    uint32_t _pad;
} XenoVHMeta;

typedef struct {
    uint32_t vocab;          /* V: vocabulary size */
    uint32_t dim;            /* D: hidden dimension */
    uint32_t d_pad;          /* 32-byte aligned D */
    uint32_t n_blocks;       /* ceil(V / 16) */
    uint32_t n_pages;        /* ceil(V / 256) */
    int      has_bias;

    /* Permutation mapping internal clustered row r -> original caller token id */
    uint32_t *orig_id;       /* [V] */

    /* Strip-column-major layout + precomputed row L2 norms (for D >= 128 Coordinate Horizon) */
    int8_t   *wq_strip;      /* [n_pages * dim * XENO_VH_SUPERPAGE] */
    float    *row_qnorm;     /* [V] ETA * sqrt(sum_d q_{r,d}^2) */

    /* Row-wise INT8 weights: [V x d_pad], stored as (int8 + 128) in uint8 */
    uint8_t *wq;
    float   *wsc;            /* [V] per-row scale */
    float   *bias;           /* [V] optional bias (NULL if has_bias == 0) */

    /* Tier 2: 16-row L1-resident block bounds (all uint8 shifted by +128) */
    XenoVHMeta *blk_meta;    /* [n_blocks] */
    uint8_t    *blk_mu;      /* [n_blocks x d_pad] */
    uint8_t    *blk_lo;      /* [n_blocks x d_pad] */
    uint8_t    *blk_hi;      /* [n_blocks x d_pad] */

    /* Tier 1: 256-row L3-resident Super-Page bounds */
    XenoVHMeta *pg_meta;     /* [n_pages] */
    uint8_t    *pg_mu;       /* [n_pages x d_pad] */
    uint8_t    *pg_lo;       /* [n_pages x d_pad] */
    uint8_t    *pg_hi;       /* [n_pages x d_pad] */
} XenoVHIndex;

typedef struct {
    uint32_t id;
    float    score;
} XenoVHPair;

typedef struct {
    uint32_t pages_total;
    uint32_t pages_opened;
    uint32_t blocks_total;
    uint32_t blocks_opened;
    uint32_t rows_eval;
    int      used_fallback;
} XenoVHStats;

/* Quantized query representation (7-bit signed xq in [-64, 63]) */
typedef struct {
    int8_t  *xq;          /* [d_pad] aligned */
    int8_t  *x_pos;       /* [d_pad] max(xq, 0) */
    int8_t  *x_neg;       /* [d_pad] min(xq, 0) */
    float    xsc;         /* query scale */
    int32_t  xsum;        /* sum(xq) */
    int32_t  xsum_pos;    /* sum(x_pos) */
    int32_t  xsum_neg;    /* sum(x_neg) */
    double   norm2;       /* ||x_hat||_2 in double */
} XenoVHQuery;

/* ============================================================================
 * Deterministic SplitMix64 & Top-Down Gumbel-Max RNG Tree
 * ============================================================================ */

static inline uint64_t xeno_vh_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

/* Uniform double strictly in (0, 1) */
static inline double xeno_vh_u01(uint64_t h) {
    /* 53-bit mantissa strictly inside (2^-54, 1 - 2^-54) */
    uint64_t m = h >> 11;
    return ((double)m + 0.5) * (1.0 / 9007199254740992.0);
}

/* Sample G ~ Gumbel(ln(count), 1) */
static inline double xeno_vh_gumbel_max_n(uint64_t seed, uint64_t key, uint32_t count) {
    uint64_t h = xeno_vh_splitmix64(seed ^ (key * 0xD1B54A32D192ED03ULL));
    double u = xeno_vh_u01(h);
    return log((double)count) - log(-log(u));
}

/* Sample G_child ~ TruncGumbel(ln(child_count), g_parent) conditioned on G_child <= g_parent */
static inline double xeno_vh_trunc_gumbel(double g_parent, uint32_t child_count, uint64_t h) {
    double u = xeno_vh_u01(h);
    double t = exp(-g_parent) - log(u) / (double)child_count;
    return -log(t);
}

/* Given page max G_P, deterministically split into child block maxima G_B[0..nb-1] */
static inline void xeno_vh_split_page_gumbels(uint64_t seed, uint32_t page_id,
                                              uint32_t page_len, uint32_t nb,
                                              const XenoVHMeta *blk_meta_base,
                                              double g_page,
                                              double g_blk[XENO_VH_BLOCKS_PER_PG]) {
    uint64_t base = seed ^ ((uint64_t)(page_id + 1u) * 0x94D049BB133111EBULL);
    uint32_t pick_row = (uint32_t)(xeno_vh_splitmix64(base) % (uint64_t)page_len);
    uint32_t win_b = 0;
    uint32_t acc = 0;
    for (uint32_t b = 0; b < nb; b++) {
        acc += blk_meta_base[b].len;
        if (pick_row < acc) { win_b = b; break; }
    }
    for (uint32_t b = 0; b < nb; b++) {
        if (b == win_b) {
            g_blk[b] = g_page;
        } else {
            uint64_t h = xeno_vh_splitmix64(base + (uint64_t)(b + 1u) * 0x9E3779B97F4A7C15ULL);
            g_blk[b] = xeno_vh_trunc_gumbel(g_page, blk_meta_base[b].len, h);
        }
    }
}

/* Given block max G_B, deterministically split into row Gumbels g_row[0..blen-1] */
static inline void xeno_vh_split_block_gumbels(uint64_t seed, uint32_t blk_id,
                                               uint32_t blen, double g_blk,
                                               double g_row[XENO_VH_BLOCK]) {
    uint64_t base = seed ^ ((uint64_t)(blk_id + 1u) * 0xBF58476D1CE4E5B9ULL) ^ 0xA5A5A5A55A5A5A5AULL;
    uint32_t win_r = (uint32_t)(xeno_vh_splitmix64(base) % (uint64_t)blen);
    for (uint32_t r = 0; r < blen; r++) {
        if (r == win_r) {
            g_row[r] = g_blk;
        } else {
            uint64_t h = xeno_vh_splitmix64(base + (uint64_t)(r + 1u) * 0x9E3779B97F4A7C15ULL);
            g_row[r] = xeno_vh_trunc_gumbel(g_blk, 1u, h);
        }
    }
}

/* ============================================================================
 * Query Quantization & Bound Evaluators
 * ============================================================================ */

static inline int xeno_vh_prepare_query(const float *h, uint32_t dim, uint32_t d_pad,
                                        XenoVHQuery *q) {
    memset(q, 0, sizeof(*q));
    q->xq    = (int8_t *)xeno_vh_aligned_alloc(d_pad);
    q->x_pos = (int8_t *)xeno_vh_aligned_alloc(d_pad);
    q->x_neg = (int8_t *)xeno_vh_aligned_alloc(d_pad);
    if (!q->xq || !q->x_pos || !q->x_neg) {
        xeno_vh_aligned_free(q->xq);
        xeno_vh_aligned_free(q->x_pos);
        xeno_vh_aligned_free(q->x_neg);
        return -1;
    }
    float mx = 0.0f;
    for (uint32_t d = 0; d < dim; d++) {
        float a = fabsf(h[d]);
        if (a > mx) mx = a;
    }
    float sc = mx / 64.0f;
    if (sc <= 0.0f) sc = 1.0f;
    q->xsc = sc;

    int32_t sm = 0, smp = 0, smn = 0;
    double n2 = 0.0;
    for (uint32_t d = 0; d < dim; d++) {
        float scaled = h[d] / sc;
        int qi = (int)(scaled + (scaled < 0.0f ? -0.5f : 0.5f));
        qi = xeno_vh_clamp_i32(qi, -64, 63);
        q->xq[d] = (int8_t)qi;
        sm += qi;
        if (qi >= 0) {
            q->x_pos[d] = (int8_t)qi;
            q->x_neg[d] = 0;
            smp += qi;
        } else {
            q->x_pos[d] = 0;
            q->x_neg[d] = (int8_t)qi;
            smn += qi;
        }
        double xhat = (double)qi * (double)sc;
        n2 += xhat * xhat;
    }
    for (uint32_t d = dim; d < d_pad; d++) {
        q->xq[d] = 0;
        q->x_pos[d] = 0;
        q->x_neg[d] = 0;
    }
    q->xsum = sm;
    q->xsum_pos = smp;
    q->xsum_neg = smn;
    q->norm2 = sqrt(n2);
    return 0;
}

static inline void xeno_vh_free_query(XenoVHQuery *q) {
    if (!q) return;
    xeno_vh_aligned_free(q->xq);
    xeno_vh_aligned_free(q->x_pos);
    xeno_vh_aligned_free(q->x_neg);
    memset(q, 0, sizeof(*q));
}

/* Certified outward-rounded L2 Ball upper bound + centroid logit (1 dot) */
static inline double xeno_vh_ball_ub_and_center(const XenoVHMeta *m, const uint8_t *mu_u8,
                                               const XenoVHQuery *q, uint32_t d_pad,
                                               double *center_out) {
    int32_t raw = xeno_vh_dot_u8s8(mu_u8, q->xq, d_pad) - 128 * q->xsum;
    double center = (double)raw * (double)m->s_mu * (double)q->xsc;
    if (center_out) *center_out = center + (double)m->b_max;
    return center + (double)m->radius * q->norm2 + (double)m->b_max + XENO_VH_EPS;
}

static inline double xeno_vh_ball_ub(const XenoVHMeta *m, const uint8_t *mu_u8,
                                     const XenoVHQuery *q, uint32_t d_pad) {
    return xeno_vh_ball_ub_and_center(m, mu_u8, q, d_pad, NULL);
}

/* Certified outward-rounded Dual AABB upper bound */
static inline double xeno_vh_box_ub(const XenoVHMeta *m, const uint8_t *lo_u8,
                                    const uint8_t *hi_u8, const XenoVHQuery *q,
                                    uint32_t d_pad) {
    int32_t raw = xeno_vh_dot_aabb_ub(lo_u8, hi_u8, q->x_pos, q->x_neg, d_pad)
                  - 128 * (q->xsum_pos + q->xsum_neg);
    double u = (double)raw * (double)m->s_box * (double)q->xsc;
    return u + fabs(u) * (XENO_VH_ETA - 1.0) + (double)m->b_max + XENO_VH_EPS;
}

/* ============================================================================
 * Build & Free
 * ============================================================================ */

static inline void xeno_vh_compute_region_bounds(const XenoVHIndex *idx,
                                                 uint32_t start, uint32_t len,
                                                 XenoVHMeta *meta,
                                                 uint8_t *mu_out,
                                                 uint8_t *lo_out,
                                                 uint8_t *hi_out,
                                                 double *tmp_mu,
                                                 double *tmp_lo,
                                                 double *tmp_hi) {
    const uint32_t dim = idx->dim;
    const uint32_t d_pad = idx->d_pad;

    for (uint32_t d = 0; d < dim; d++) {
        tmp_mu[d] = 0.0;
        tmp_lo[d] =  DBL_MAX;
        tmp_hi[d] = -DBL_MAX;
    }

    float bmin = idx->has_bias ?  FLT_MAX : 0.0f;
    float bmax = idx->has_bias ? -FLT_MAX : 0.0f;

    for (uint32_t i = 0; i < len; i++) {
        uint32_t r = start + i;
        const uint8_t *wr = idx->wq + (size_t)r * d_pad;
        double sc = (double)idx->wsc[r];
        for (uint32_t d = 0; d < dim; d++) {
            double v = (double)((int)wr[d] - 128) * sc;
            tmp_mu[d] += v;
            if (v < tmp_lo[d]) tmp_lo[d] = v;
            if (v > tmp_hi[d]) tmp_hi[d] = v;
        }
        if (idx->has_bias) {
            float b = idx->bias[r];
            if (b < bmin) bmin = b;
            if (b > bmax) bmax = b;
        }
    }

    double inv_len = 1.0 / (double)len;
    double max_mu = 0.0;
    double max_box = 0.0;
    for (uint32_t d = 0; d < dim; d++) {
        tmp_mu[d] *= inv_len;
        double am = fabs(tmp_mu[d]);
        if (am > max_mu) max_mu = am;
        double alo = fabs(tmp_lo[d]);
        double ahi = fabs(tmp_hi[d]);
        if (alo > max_box) max_box = alo;
        if (ahi > max_box) max_box = ahi;
    }

    float s_mu = (max_mu > 0.0) ? (float)(max_mu / 127.0) : 1.0f;
    float s_box = (max_box > 0.0) ? (float)((max_box * XENO_VH_ETA) / 127.0) : 1.0f;
    double inv_smu = 1.0 / (double)s_mu;
    double inv_sbox = 1.0 / (double)s_box;

    for (uint32_t d = 0; d < dim; d++) {
        int qm = (int)llround(tmp_mu[d] * inv_smu);
        qm = xeno_vh_clamp_i32(qm, -127, 127);
        mu_out[d] = (uint8_t)(qm + 128);
        tmp_mu[d] = (double)qm * (double)s_mu; /* exact reconstructed centroid */

        /* Outward-rounded AABB in int8: floor for lo, ceil for hi */
        int qlo = (int)floor(tmp_lo[d] * inv_sbox);
        int qhi = (int)ceil(tmp_hi[d] * inv_sbox);
        qlo = xeno_vh_clamp_i32(qlo, -127, 127);
        qhi = xeno_vh_clamp_i32(qhi, -127, 127);
        lo_out[d] = (uint8_t)(qlo + 128);
        hi_out[d] = (uint8_t)(qhi + 128);
    }
    for (uint32_t d = dim; d < d_pad; d++) {
        mu_out[d] = 128u;
        lo_out[d] = 128u;
        hi_out[d] = 128u;
    }

    /* Outward-rounded L2 radius around reconstructed quantized centroid */
    double max_r2 = 0.0;
    for (uint32_t i = 0; i < len; i++) {
        uint32_t r = start + i;
        const uint8_t *wr = idx->wq + (size_t)r * d_pad;
        double sc = (double)idx->wsc[r];
        double r2 = 0.0;
        for (uint32_t d = 0; d < dim; d++) {
            double diff = (double)((int)wr[d] - 128) * sc - tmp_mu[d];
            r2 += diff * diff;
        }
        if (r2 > max_r2) max_r2 = r2;
    }

    meta->s_mu   = s_mu;
    meta->s_box  = s_box;
    meta->radius = (float)(sqrt(max_r2) * XENO_VH_ETA);
    meta->b_max  = bmax;
    meta->b_min  = bmin;
    meta->start  = start;
    meta->len    = len;
    meta->_pad   = 0u;
}

static inline void xeno_vh_swap_row(uint32_t *perm, float *proj, uint32_t a, uint32_t b) {
    uint32_t tp = perm[a];
    perm[a] = perm[b];
    perm[b] = tp;
    float tf = proj[a];
    proj[a] = proj[b];
    proj[b] = tf;
}

/* 3-way Dutch-National-Flag quickselect partitioning [lo, hi) at target index */
static inline void xeno_vh_nth_select(uint32_t *perm, float *proj,
                                      uint32_t lo, uint32_t hi, uint32_t target) {
    int64_t l = (int64_t)lo;
    int64_t r = (int64_t)hi - 1;
    int64_t tgt = (int64_t)target;
    while (l < r) {
        int64_t m = l + (r - l) / 2;
        float a = proj[l], b = proj[m], c = proj[r];
        float pivot;
        if ((a <= b && b <= c) || (c <= b && b <= a)) pivot = b;
        else if ((b <= a && a <= c) || (c <= a && a <= b)) pivot = a;
        else pivot = c;

        int64_t lt = l, i = l, gt = r;
        while (i <= gt) {
            float v = proj[i];
            if (v < pivot) {
                xeno_vh_swap_row(perm, proj, (uint32_t)lt, (uint32_t)i);
                lt++;
                i++;
            } else if (v > pivot) {
                xeno_vh_swap_row(perm, proj, (uint32_t)i, (uint32_t)gt);
                gt--;
            } else {
                i++;
            }
        }
        if (tgt < lt) {
            r = lt - 1;
        } else if (tgt > gt) {
            l = gt + 1;
        } else {
            break;
        }
    }
}

/* Deterministic 256/16-aligned recursive principal-axis bisection */
static inline void xeno_vh_cluster_rows(const float *W, uint32_t vocab, uint32_t dim,
                                        uint32_t *perm, float *proj, float *dir) {
    uint32_t stack_lo[64];
    uint32_t stack_hi[64];
    int sp = 0;
    stack_lo[sp] = 0u;
    stack_hi[sp] = vocab;
    sp++;

    while (sp > 0) {
        sp--;
        uint32_t lo = stack_lo[sp];
        uint32_t hi = stack_hi[sp];
        uint32_t len = hi - lo;
        if (len <= XENO_VH_BLOCK) continue;

        uint32_t align = (len > XENO_VH_SUPERPAGE) ? XENO_VH_SUPERPAGE : XENO_VH_BLOCK;
        uint32_t half = len / 2u;
        uint32_t left = (half + align / 2u) & ~(align - 1u);
        if (left < align) left = align;
        uint32_t max_left = (len - 1u) & ~(align - 1u);
        if (left > max_left) left = max_left;
        uint32_t mid = lo + left;

        /* Sample up to 32 evenly spaced rows to find an antipodal pair (a, b) */
        uint32_t s_cnt = (len < 32u) ? len : 32u;
        uint32_t samp[32];
        for (uint32_t s = 0; s < s_cnt; s++) {
            uint32_t off = (s_cnt > 1u)
                ? (uint32_t)(((uint64_t)s * (uint64_t)(len - 1u)) / (uint64_t)(s_cnt - 1u))
                : 0u;
            samp[s] = lo + off;
        }

        const float *w_seed = W + (size_t)perm[samp[0]] * dim;
        uint32_t idx_a = samp[0];
        double best_d2 = -1.0;
        for (uint32_t s = 1u; s < s_cnt; s++) {
            const float *ws = W + (size_t)perm[samp[s]] * dim;
            double d2 = 0.0;
            for (uint32_t d = 0; d < dim; d++) {
                double df = (double)ws[d] - (double)w_seed[d];
                d2 += df * df;
            }
            if (d2 > best_d2) { best_d2 = d2; idx_a = samp[s]; }
        }

        const float *wa = W + (size_t)perm[idx_a] * dim;
        uint32_t idx_b = samp[0];
        best_d2 = -1.0;
        for (uint32_t s = 0; s < s_cnt; s++) {
            const float *ws = W + (size_t)perm[samp[s]] * dim;
            double d2 = 0.0;
            for (uint32_t d = 0; d < dim; d++) {
                double df = (double)ws[d] - (double)wa[d];
                d2 += df * df;
            }
            if (d2 > best_d2) { best_d2 = d2; idx_b = samp[s]; }
        }

        const float *wb = W + (size_t)perm[idx_b] * dim;
        double n2 = 0.0;
        for (uint32_t d = 0; d < dim; d++) {
            float df = wb[d] - wa[d];
            dir[d] = df;
            n2 += (double)df * (double)df;
        }

        if (n2 <= 1e-24) {
            /* Fallback: all sampled rows look identical; push subintervals with smaller last */
            if (sp < 62) {
                uint32_t llen = mid - lo, rlen = hi - mid;
                if (llen >= rlen) {
                    if (llen > XENO_VH_BLOCK) { stack_lo[sp] = lo;  stack_hi[sp] = mid; sp++; }
                    if (rlen > XENO_VH_BLOCK) { stack_lo[sp] = mid; stack_hi[sp] = hi;  sp++; }
                } else {
                    if (rlen > XENO_VH_BLOCK) { stack_lo[sp] = mid; stack_hi[sp] = hi;  sp++; }
                    if (llen > XENO_VH_BLOCK) { stack_lo[sp] = lo;  stack_hi[sp] = mid; sp++; }
                }
            }
            continue;
        }

        float inv_n = (float)(1.0 / sqrt(n2));
        for (uint32_t d = 0; d < dim; d++) dir[d] *= inv_n;

        /* Refine principal axis via 1-step mean-difference on up to 64 samples (dir + dim scratch) */
        uint32_t s2_cnt = (len < 64u) ? len : 64u;
        float *dir2 = dir + dim;
        for (uint32_t d = 0; d < dim; d++) dir2[d] = 0.0f;
        double samp_dot[64];
        uint32_t s2_idx[64];
        double mean_dot = 0.0;
        for (uint32_t s = 0; s < s2_cnt; s++) {
            uint32_t off = (s2_cnt > 1u)
                ? (uint32_t)(((uint64_t)s * (uint64_t)(len - 1u)) / (uint64_t)(s2_cnt - 1u))
                : 0u;
            uint32_t ri = lo + off;
            s2_idx[s] = ri;
            const float *ws = W + (size_t)perm[ri] * dim;
            double dt = 0.0;
            for (uint32_t d = 0; d < dim; d++) dt += (double)ws[d] * (double)dir[d];
            samp_dot[s] = dt;
            mean_dot += dt;
        }
        mean_dot /= (double)s2_cnt;

        uint32_t n_pos = 0, n_neg = 0;
        for (uint32_t s = 0; s < s2_cnt; s++) {
            if (samp_dot[s] >= mean_dot) n_pos++;
            else n_neg++;
        }
        if (n_pos > 0u && n_neg > 0u) {
            float w_pos = 1.0f / (float)n_pos;
            float w_neg = -1.0f / (float)n_neg;
            for (uint32_t s = 0; s < s2_cnt; s++) {
                const float *ws = W + (size_t)perm[s2_idx[s]] * dim;
                float wt = (samp_dot[s] >= mean_dot) ? w_pos : w_neg;
                for (uint32_t d = 0; d < dim; d++) dir2[d] += wt * ws[d];
            }
            double rn2 = 0.0;
            for (uint32_t d = 0; d < dim; d++) rn2 += (double)dir2[d] * (double)dir2[d];
            if (rn2 > 1e-24) {
                float rinv = (float)(1.0 / sqrt(rn2));
                for (uint32_t d = 0; d < dim; d++) dir[d] = dir2[d] * rinv;
            }
        }

        /* Project all rows in [lo, hi) onto dir */
        if (len >= 4096u) {
            #pragma omp parallel for schedule(static)
            for (int64_t i = (int64_t)lo; i < (int64_t)hi; i++) {
                const float *wr = W + (size_t)perm[i] * dim;
                float s = 0.0f;
                for (uint32_t d = 0; d < dim; d++) s += wr[d] * dir[d];
                proj[i] = s;
            }
        } else {
            for (uint32_t i = lo; i < hi; i++) {
                const float *wr = W + (size_t)perm[i] * dim;
                float s = 0.0f;
                for (uint32_t d = 0; d < dim; d++) s += wr[d] * dir[d];
                proj[i] = s;
            }
        }

        xeno_vh_nth_select(perm, proj, lo, hi, mid);

        if (sp < 62) {
            uint32_t llen = mid - lo, rlen = hi - mid;
            if (llen >= rlen) {
                if (llen > XENO_VH_BLOCK) { stack_lo[sp] = lo;  stack_hi[sp] = mid; sp++; }
                if (rlen > XENO_VH_BLOCK) { stack_lo[sp] = mid; stack_hi[sp] = hi;  sp++; }
            } else {
                if (rlen > XENO_VH_BLOCK) { stack_lo[sp] = mid; stack_hi[sp] = hi;  sp++; }
                if (llen > XENO_VH_BLOCK) { stack_lo[sp] = lo;  stack_hi[sp] = mid; sp++; }
            }
        }
    }
}

static inline void xeno_vh_free(XenoVHIndex *idx) {
    if (!idx) return;
    xeno_vh_aligned_free(idx->orig_id);
    xeno_vh_aligned_free(idx->wq_strip);
    xeno_vh_aligned_free(idx->row_qnorm);
    xeno_vh_aligned_free(idx->wq);
    xeno_vh_aligned_free(idx->wsc);
    xeno_vh_aligned_free(idx->bias);
    xeno_vh_aligned_free(idx->blk_meta);
    xeno_vh_aligned_free(idx->blk_mu);
    xeno_vh_aligned_free(idx->blk_lo);
    xeno_vh_aligned_free(idx->blk_hi);
    xeno_vh_aligned_free(idx->pg_meta);
    xeno_vh_aligned_free(idx->pg_mu);
    xeno_vh_aligned_free(idx->pg_lo);
    xeno_vh_aligned_free(idx->pg_hi);
    memset(idx, 0, sizeof(*idx));
}

static inline int xeno_vh_build(XenoVHIndex *idx, const float *weights, const float *bias,
                                uint32_t vocab, uint32_t dim) {
    if (!idx || !weights || vocab == 0 || dim == 0) return -1;
    memset(idx, 0, sizeof(*idx));

    uint32_t d_pad    = (dim + (XENO_VH_ALIGN - 1u)) & ~(XENO_VH_ALIGN - 1u);
    uint32_t n_blocks = (vocab + XENO_VH_BLOCK - 1u) / XENO_VH_BLOCK;
    uint32_t n_pages  = (vocab + XENO_VH_SUPERPAGE - 1u) / XENO_VH_SUPERPAGE;

    idx->vocab    = vocab;
    idx->dim      = dim;
    idx->d_pad    = d_pad;
    idx->n_blocks = n_blocks;
    idx->n_pages  = n_pages;
    idx->has_bias = (bias != NULL) ? 1 : 0;

    idx->orig_id    = (uint32_t *)xeno_vh_aligned_alloc((size_t)vocab * sizeof(uint32_t));
    idx->row_qnorm  = (float *)xeno_vh_aligned_alloc((size_t)vocab * sizeof(float));
    idx->wq_strip   = (dim >= 128u)
        ? (int8_t *)xeno_vh_aligned_alloc((size_t)n_pages * dim * XENO_VH_SUPERPAGE)
        : NULL;
    idx->wq         = (uint8_t *)xeno_vh_aligned_alloc((size_t)vocab * d_pad);
    idx->wsc        = (float *)xeno_vh_aligned_alloc((size_t)vocab * sizeof(float));
    idx->bias       = bias ? (float *)xeno_vh_aligned_alloc((size_t)vocab * sizeof(float)) : NULL;
    idx->blk_meta   = (XenoVHMeta *)xeno_vh_aligned_alloc((size_t)n_blocks * sizeof(XenoVHMeta));
    idx->blk_mu     = (uint8_t *)xeno_vh_aligned_alloc((size_t)n_blocks * d_pad);
    idx->blk_lo     = (uint8_t *)xeno_vh_aligned_alloc((size_t)n_blocks * d_pad);
    idx->blk_hi     = (uint8_t *)xeno_vh_aligned_alloc((size_t)n_blocks * d_pad);
    idx->pg_meta    = (XenoVHMeta *)xeno_vh_aligned_alloc((size_t)n_pages * sizeof(XenoVHMeta));
    idx->pg_mu      = (uint8_t *)xeno_vh_aligned_alloc((size_t)n_pages * d_pad);
    idx->pg_lo      = (uint8_t *)xeno_vh_aligned_alloc((size_t)n_pages * d_pad);
    idx->pg_hi      = (uint8_t *)xeno_vh_aligned_alloc((size_t)n_pages * d_pad);

    if (!idx->orig_id || !idx->row_qnorm || (dim >= 128u && !idx->wq_strip) ||
        !idx->wq || !idx->wsc || (bias && !idx->bias) ||
        !idx->blk_meta || !idx->blk_mu || !idx->blk_lo || !idx->blk_hi ||
        !idx->pg_meta  || !idx->pg_mu  || !idx->pg_lo  || !idx->pg_hi) {
        xeno_vh_free(idx);
        return -1;
    }

    /* Step 0: Deterministic 256/16-aligned principal-axis clustering */
    for (uint32_t r = 0; r < vocab; r++) idx->orig_id[r] = r;
    if (vocab > XENO_VH_BLOCK) {
        float *proj = (float *)malloc((size_t)vocab * sizeof(float));
        float *dir  = (float *)malloc((size_t)dim * 2u * sizeof(float));
        if (proj && dir) {
            xeno_vh_cluster_rows(weights, vocab, dim, idx->orig_id, proj, dir);
        }
        free(proj);
        free(dir);
    }

    if (bias) {
        for (uint32_t r = 0; r < vocab; r++) {
            idx->bias[r] = bias[idx->orig_id[r]];
        }
    }

    /* Step 1: Row-wise symmetric INT8 quantization (OpenMP parallel, permuted order) */
    #pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < (int64_t)vocab; r++) {
        const float *wr = weights + (size_t)idx->orig_id[r] * dim;
        uint8_t *dst = idx->wq + (size_t)r * d_pad;
        float mx = 0.0f;
        for (uint32_t d = 0; d < dim; d++) {
            float a = fabsf(wr[d]);
            if (a > mx) mx = a;
        }
        float sc = mx / 127.0f;
        if (sc <= 0.0f) sc = 1.0f;
        idx->wsc[r] = sc;
        float inv_sc = 1.0f / sc;
        uint32_t qn2 = 0u;
        for (uint32_t d = 0; d < dim; d++) {
            float scaled = wr[d] * inv_sc;
            int q = (int)(scaled + (scaled < 0.0f ? -0.5f : 0.5f));
            q = xeno_vh_clamp_i32(q, -127, 127);
            dst[d] = (uint8_t)(q + 128);
            qn2 += (uint32_t)(q * q);
        }
        idx->row_qnorm[r] = (float)(sqrt((double)qn2) * XENO_VH_ETA);
        for (uint32_t d = dim; d < d_pad; d++) dst[d] = 128u;
    }

    /* Step 2: Build Tier 2 (16-row blocks) and Tier 1 (256-row Super-Pages) */
    #pragma omp parallel
    {
        double *t_mu = (double *)malloc((size_t)dim * sizeof(double));
        double *t_lo = (double *)malloc((size_t)dim * sizeof(double));
        double *t_hi = (double *)malloc((size_t)dim * sizeof(double));

        #pragma omp for schedule(static)
        for (int64_t b = 0; b < (int64_t)n_blocks; b++) {
            uint32_t start = (uint32_t)b * XENO_VH_BLOCK;
            uint32_t len = vocab - start;
            if (len > XENO_VH_BLOCK) len = XENO_VH_BLOCK;
            xeno_vh_compute_region_bounds(
                idx, start, len,
                &idx->blk_meta[b],
                idx->blk_mu + (size_t)b * d_pad,
                idx->blk_lo + (size_t)b * d_pad,
                idx->blk_hi + (size_t)b * d_pad,
                t_mu, t_lo, t_hi);
        }

        #pragma omp for schedule(static)
        for (int64_t p = 0; p < (int64_t)n_pages; p++) {
            uint32_t start = (uint32_t)p * XENO_VH_SUPERPAGE;
            uint32_t len = vocab - start;
            if (len > XENO_VH_SUPERPAGE) len = XENO_VH_SUPERPAGE;
            xeno_vh_compute_region_bounds(
                idx, start, len,
                &idx->pg_meta[p],
                idx->pg_mu + (size_t)p * d_pad,
                idx->pg_lo + (size_t)p * d_pad,
                idx->pg_hi + (size_t)p * d_pad,
                t_mu, t_lo, t_hi);
        }

        free(t_mu);
        free(t_lo);
        free(t_hi);
    }

    /* Step 3: Populate strip-column-major layout [n_pages x dim x 256] when dim >= 128 */
    if (idx->wq_strip) {
        #pragma omp parallel for schedule(static)
        for (int64_t p = 0; p < (int64_t)n_pages; p++) {
            uint32_t start = (uint32_t)p * XENO_VH_SUPERPAGE;
            uint32_t len = vocab - start;
            if (len > XENO_VH_SUPERPAGE) len = XENO_VH_SUPERPAGE;
            int8_t *p_strip = idx->wq_strip + (size_t)p * dim * XENO_VH_SUPERPAGE;
            for (uint32_t d = 0; d < dim; d++) {
                int8_t *col = p_strip + (size_t)d * XENO_VH_SUPERPAGE;
                for (uint32_t i = 0; i < len; i++) {
                    col[i] = (int8_t)((int)idx->wq[(size_t)(start + i) * d_pad + d] - 128);
                }
                for (uint32_t i = len; i < XENO_VH_SUPERPAGE; i++) {
                    col[i] = 0;
                }
            }
        }
    }

    return 0;
}

/* ============================================================================
 * Dense Reference AVX2 INT8 LM-Head Matvec (8-row register-blocked)
 * ============================================================================ */

static inline void xeno_vh_eval_block_logits(const XenoVHIndex *idx, const XenoVHQuery *q,
                                             uint32_t start, uint32_t len,
                                             float out_logits[XENO_VH_BLOCK]) {
    const uint32_t d_pad = idx->d_pad;
    const int32_t bias_x = 128 * q->xsum;
    const double xsc = (double)q->xsc;
    uint32_t i = 0;
    for (; i + 8u <= len; i += 8u) {
        int32_t dots[8];
        xeno_vh_dot8_u8s8(idx->wq + (size_t)(start + i) * d_pad, d_pad, q->xq, dots);
        for (uint32_t k = 0; k < 8u; k++) {
            uint32_t r = start + i + k;
            float z = (float)((double)(dots[k] - bias_x) * (double)idx->wsc[r] * xsc);
            if (idx->has_bias) z += idx->bias[r];
            out_logits[i + k] = z;
        }
    }
    for (; i < len; i++) {
        uint32_t r = start + i;
        int32_t dot = xeno_vh_dot_u8s8(idx->wq + (size_t)r * d_pad, q->xq, d_pad);
        float z = (float)((double)(dot - bias_x) * (double)idx->wsc[r] * xsc);
        if (idx->has_bias) z += idx->bias[r];
        out_logits[i] = z;
    }
}

static inline int xeno_vh_dense_logits(const XenoVHIndex *idx, const float *h, float *logits_out) {
    if (!idx || !h || !logits_out) return -1;
    XenoVHQuery q;
    if (xeno_vh_prepare_query(h, idx->dim, idx->d_pad, &q) != 0) return -1;

    const uint32_t d_pad = idx->d_pad;
    const int32_t bias_x = 128 * q.xsum;
    const double xsc = (double)q.xsc;
    const uint32_t n_blocks = idx->n_blocks;

    #pragma omp parallel for schedule(static)
    for (int64_t b = 0; b < (int64_t)n_blocks; b++) {
        uint32_t start = idx->blk_meta[b].start;
        uint32_t len   = idx->blk_meta[b].len;
        uint32_t i = 0;
        for (; i + 8u <= len; i += 8u) {
            int32_t dots[8];
            xeno_vh_dot8_u8s8(idx->wq + (size_t)(start + i) * d_pad, d_pad, q.xq, dots);
            for (uint32_t k = 0; k < 8u; k++) {
                uint32_t r = start + i + k;
                float z = (float)((double)(dots[k] - bias_x) * (double)idx->wsc[r] * xsc);
                if (idx->has_bias) z += idx->bias[r];
                logits_out[idx->orig_id[r]] = z;
            }
        }
        for (; i < len; i++) {
            uint32_t r = start + i;
            int32_t dot = xeno_vh_dot_u8s8(idx->wq + (size_t)r * d_pad, q.xq, d_pad);
            float z = (float)((double)(dot - bias_x) * (double)idx->wsc[r] * xsc);
            if (idx->has_bias) z += idx->bias[r];
            logits_out[idx->orig_id[r]] = z;
        }
    }

    xeno_vh_free_query(&q);
    return 0;
}

/* ============================================================================
 * Small Sorted Top-K Helper (deterministic tie-break: smaller id wins)
 * ============================================================================ */

static inline int xeno_vh_better(float sa, uint32_t ida, float sb, uint32_t idb) {
    return (sa > sb) || (sa == sb && ida < idb);
}

static inline void xeno_vh_topk_insert(XenoVHPair *arr, uint32_t k, uint32_t *cnt,
                                       uint32_t id, float score) {
    uint32_t n = *cnt;
    for (uint32_t j = 0; j < n; j++) {
        if (arr[j].id == id) return;
    }
    if (n < k) {
        uint32_t pos = n;
        while (pos > 0 && xeno_vh_better(score, id, arr[pos - 1u].score, arr[pos - 1u].id)) {
            arr[pos] = arr[pos - 1u];
            pos--;
        }
        arr[pos].id = id;
        arr[pos].score = score;
        *cnt = n + 1u;
    } else if (xeno_vh_better(score, id, arr[k - 1u].score, arr[k - 1u].id)) {
        uint32_t pos = k - 1u;
        while (pos > 0 && xeno_vh_better(score, id, arr[pos - 1u].score, arr[pos - 1u].id)) {
            arr[pos] = arr[pos - 1u];
            pos--;
        }
        arr[pos].id = id;
        arr[pos].score = score;
    }
}

/* ============================================================================
 * Certified 2-Stage Coordinate Horizon (for high-D anisotropic LLM heads)
 * ============================================================================ */

static inline uint32_t xeno_vh_popcnt16(uint16_t v) {
    uint32_t c = 0u;
    while (v) { v &= (uint16_t)(v - 1u); c++; }
    return c;
}

static inline void xeno_vh_eval_strip_coords(const int8_t *p_strip, const int8_t *xq,
                                             const uint32_t *order, uint32_t m_coords,
                                             uint32_t len, int32_t *pdot) {
    uint32_t t = 0u;
    for (; t + 3u < m_coords; t += 4u) {
        uint32_t c0 = order[t], c1 = order[t + 1u], c2 = order[t + 2u], c3 = order[t + 3u];
        xeno_vh_strip_dot4(
            p_strip + (size_t)c0 * XENO_VH_SUPERPAGE,
            p_strip + (size_t)c1 * XENO_VH_SUPERPAGE,
            p_strip + (size_t)c2 * XENO_VH_SUPERPAGE,
            p_strip + (size_t)c3 * XENO_VH_SUPERPAGE,
            (int16_t)xq[c0], (int16_t)xq[c1], (int16_t)xq[c2], (int16_t)xq[c3],
            len, pdot);
    }
    for (; t + 1u < m_coords; t += 2u) {
        uint32_t c0 = order[t], c1 = order[t + 1u];
        xeno_vh_strip_dot2(
            p_strip + (size_t)c0 * XENO_VH_SUPERPAGE,
            p_strip + (size_t)c1 * XENO_VH_SUPERPAGE,
            (int16_t)xq[c0], (int16_t)xq[c1], len, pdot);
    }
    if (t < m_coords) {
        uint32_t c0 = order[t];
        xeno_vh_strip_dot1(p_strip + (size_t)c0 * XENO_VH_SUPERPAGE, (int16_t)xq[c0], len, pdot);
    }
}

static inline int xeno_vh_prepare_coord_plan(const XenoVHIndex *idx, const XenoVHQuery *q,
                                             uint32_t k, uint32_t *order_out,
                                             uint32_t *nnz_out, uint32_t *m_stage_out,
                                             double *hx_tail_norm_out) {
    const uint32_t dim = idx->dim;
    if (!idx->wq_strip || dim < 128u) return 0;

    uint32_t cnt[65];
    memset(cnt, 0, sizeof(cnt));
    double tot2 = 0.0;
    uint32_t nnz = 0u;
    for (uint32_t d = 0; d < dim; d++) {
        int v = (int)q->xq[d];
        int av = (v < 0) ? -v : v;
        if (av > 64) av = 64;
        cnt[64 - av]++;
        if (v != 0) {
            nnz++;
            tot2 += (double)v * (double)v;
        }
    }
    if (nnz == 0u || tot2 <= 0.0) return 0;

    uint32_t off[65];
    uint32_t acc = 0u;
    for (uint32_t b = 0; b <= 64u; b++) {
        off[b] = acc;
        acc += cnt[b];
    }
    for (uint32_t d = 0; d < dim; d++) {
        int v = (int)q->xq[d];
        int av = (v < 0) ? -v : v;
        if (av > 64) av = 64;
        uint32_t bucket = (uint32_t)(64 - av);
        order_out[off[bucket]++] = d;
    }

    uint32_t m_min = (k == 1u) ? ((dim * 3u) / 8u) : ((dim * 7u) / 16u);
    uint32_t m_max = (k == 1u) ? (dim / 2u)        : ((dim * 9u) / 16u);
    m_min &= ~3u;
    m_max &= ~3u;
    if (m_max < 4u) m_max = 4u;
    if (m_min > nnz) m_min = nnz;
    if (m_max > nnz) m_max = nnz;

    double target_frac = (k == 1u) ? 0.010 : 0.006;
    double cum2 = 0.0;
    uint32_t chosen_m = m_max;
    double chosen_tail2 = 0.0;
    for (uint32_t t = 0; t < m_max; t++) {
        int v = (int)q->xq[order_out[t]];
        cum2 += (double)v * (double)v;
        uint32_t m = t + 1u;
        if (m >= m_min && (m == nnz || (m & 3u) == 0u)) {
            double tail2 = tot2 - cum2;
            if (tail2 < 0.0) tail2 = 0.0;
            if (tail2 <= target_frac * tot2) {
                chosen_m = m;
                chosen_tail2 = tail2;
                break;
            }
        }
        if (m == m_max) {
            chosen_tail2 = tot2 - cum2;
            if (chosen_tail2 < 0.0) chosen_tail2 = 0.0;
        }
    }
    if (m_min >= nnz) {
        chosen_m = nnz;
        chosen_tail2 = 0.0;
    }

    int active = (nnz <= (dim * 3u) / 4u) || (chosen_tail2 <= 0.06 * tot2);
    *nnz_out = nnz;
    *m_stage_out = chosen_m;
    *hx_tail_norm_out = sqrt(chosen_tail2);
    return active;
}

static inline int xeno_vh_topk_coord_horizon(const XenoVHIndex *idx, const XenoVHQuery *q,
                                             uint32_t k, XenoVHPair *out, XenoVHStats *stats,
                                             const uint32_t *order, uint32_t nnz,
                                             uint32_t m_stage, double hx_tail_norm) {
    const uint32_t n_pages  = idx->n_pages;
    const uint32_t n_blocks = idx->n_blocks;
    const uint32_t dim      = idx->dim;
    const uint32_t d_pad    = idx->d_pad;
    const int      has_bias = idx->has_bias;
    const int32_t  bias_x   = 128 * q->xsum;
    const double   xsc      = (double)q->xsc;

    int max_t = 1;
#if defined(_OPENMP)
    max_t = omp_get_max_threads();
    if (max_t < 1) max_t = 1;
#endif

    XenoVHPair *seed_top = (XenoVHPair *)malloc((size_t)k * sizeof(XenoVHPair));
    XenoVHPair *tls_top  = (XenoVHPair *)malloc((size_t)max_t * k * sizeof(XenoVHPair));
    uint32_t   *tls_cnt  = (uint32_t *)calloc((size_t)max_t, sizeof(uint32_t));
    if (!seed_top || !tls_top || !tls_cnt) {
        free(seed_top); free(tls_top); free(tls_cnt);
        return -1;
    }

    uint32_t seed_cnt = 0u;
    double tau_init = -DBL_MAX;

    /* Fast Stage-0 seeding via top-16 coordinates to warm tau* BEFORE Stage 1 */
    uint32_t m_seed = (nnz < 16u) ? nnz : 16u;
    uint32_t S_cand = 64u;
    if (hx_tail_norm > 0.0 && m_seed >= 4u) {
        XenoVHPair *cand_tls = (XenoVHPair *)malloc((size_t)max_t * S_cand * sizeof(XenoVHPair));
        uint32_t   *cand_cnt = (uint32_t *)calloc((size_t)max_t, sizeof(uint32_t));
        if (cand_tls && cand_cnt) {
            #pragma omp parallel
            {
                int tid = 0;
#if defined(_OPENMP)
                tid = omp_get_thread_num();
#endif
                XenoVHPair *my_c = cand_tls + (size_t)tid * S_cand;
                uint32_t my_n = 0u;
                float my_floor = -FLT_MAX;

                #pragma omp for schedule(static)
                for (int64_t p = 0; p < (int64_t)n_pages; p++) {
                    uint32_t start = idx->pg_meta[p].start;
                    uint32_t len   = idx->pg_meta[p].len;
                    const int8_t *p_strip = idx->wq_strip + (size_t)p * dim * XENO_VH_SUPERPAGE;
                    int32_t pdot[XENO_VH_SUPERPAGE];
                    memset(pdot, 0, sizeof(pdot));
                    xeno_vh_eval_strip_coords(p_strip, q->xq, order, m_seed, len, pdot);

                    for (uint32_t i = 0; i < len; i++) {
                        uint32_t r = start + i;
                        float cs = (float)((double)pdot[i] * (double)idx->wsc[r] * xsc);
                        if (has_bias) cs += idx->bias[r];
                        if (my_n < S_cand || cs > my_floor) {
                            xeno_vh_topk_insert(my_c, S_cand, &my_n, r, cs);
                            if (my_n == S_cand) my_floor = my_c[S_cand - 1u].score;
                        }
                    }
                }
                cand_cnt[tid] = my_n;
            }

            XenoVHPair merged_c[64];
            uint32_t mc_n = 0u;
            for (int t = 0; t < max_t; t++) {
                const XenoVHPair *src = cand_tls + (size_t)t * S_cand;
                for (uint32_t i = 0; i < cand_cnt[t]; i++) {
                    xeno_vh_topk_insert(merged_c, S_cand, &mc_n, src[i].id, src[i].score);
                }
            }
            for (uint32_t i = 0; i < mc_n; i++) {
                uint32_t r = merged_c[i].id;
                int32_t fdot = xeno_vh_dot_u8s8(idx->wq + (size_t)r * d_pad, q->xq, d_pad) - bias_x;
                float z = (float)((double)fdot * (double)idx->wsc[r] * xsc);
                if (has_bias) z += idx->bias[r];
                xeno_vh_topk_insert(seed_top, k, &seed_cnt, idx->orig_id[r], z);
            }
            if (seed_cnt == k) tau_init = (double)seed_top[k - 1u].score;
        }
        free(cand_tls);
        free(cand_cnt);
    }

    uint32_t total_pages_opened  = 0u;
    uint32_t total_blocks_opened = 0u;
    uint32_t total_rows_eval     = 0u;
    double tau_shared = tau_init;

    #pragma omp parallel reduction(+:total_pages_opened, total_blocks_opened, total_rows_eval)
    {
        int tid = 0;
#if defined(_OPENMP)
        tid = omp_get_thread_num();
#endif
        XenoVHPair *my_top = tls_top + (size_t)tid * k;
        uint32_t my_cnt = seed_cnt;
        if (seed_cnt > 0u) memcpy(my_top, seed_top, (size_t)seed_cnt * sizeof(XenoVHPair));
        double my_tau = tau_init;

        #pragma omp for schedule(dynamic, 8)
        for (int64_t p = 0; p < (int64_t)n_pages; p++) {
            uint32_t start = idx->pg_meta[p].start;
            uint32_t len   = idx->pg_meta[p].len;
            const int8_t *p_strip = idx->wq_strip + (size_t)p * dim * XENO_VH_SUPERPAGE;

            int32_t pdot[XENO_VH_SUPERPAGE];
            memset(pdot, 0, sizeof(pdot));
            xeno_vh_eval_strip_coords(p_strip, q->xq, order, m_stage, len, pdot);

            double cur_shared;
            #pragma omp atomic read
            cur_shared = tau_shared;
            if (cur_shared > my_tau) my_tau = cur_shared;

            uint16_t blk_mask = 0u;
            if (hx_tail_norm == 0.0) {
                total_pages_opened++;
                uint32_t b0 = (uint32_t)p * XENO_VH_BLOCKS_PER_PG;
                uint32_t b1 = b0 + XENO_VH_BLOCKS_PER_PG;
                if (b1 > n_blocks) b1 = n_blocks;
                total_blocks_opened += (b1 - b0);
                total_rows_eval += len;
                for (uint32_t i = 0; i < len; i++) {
                    uint32_t r = start + i;
                    float z = (float)((double)pdot[i] * (double)idx->wsc[r] * xsc);
                    if (has_bias) z += idx->bias[r];
                    if (my_cnt < k || (double)z >= my_tau) {
                        xeno_vh_topk_insert(my_top, k, &my_cnt, idx->orig_id[r], z);
                        if (my_cnt == k) {
                            double nt = (double)my_top[k - 1u].score;
                            if (nt > my_tau) my_tau = nt;
                        }
                    }
                }
            } else {
                for (uint32_t i = 0; i < len; i++) {
                    uint32_t r = start + i;
                    double wxs = (double)idx->wsc[r] * xsc;
                    double br  = has_bias ? (double)idx->bias[r] : 0.0;
                    double ub_dot = (double)pdot[i] + (double)idx->row_qnorm[r] * hx_tail_norm;
                    double ub_z = ub_dot * wxs + br + XENO_VH_EPS;
                    if (my_cnt == k && ub_z < my_tau) continue;

                    blk_mask |= (uint16_t)(1u << (i >> 4));
                    total_rows_eval++;
                    int32_t fdot = xeno_vh_dot_u8s8(idx->wq + (size_t)r * d_pad, q->xq, d_pad) - bias_x;
                    float z = (float)((double)fdot * wxs);
                    if (has_bias) z += idx->bias[r];
                    if (my_cnt < k || (double)z >= my_tau) {
                        xeno_vh_topk_insert(my_top, k, &my_cnt, idx->orig_id[r], z);
                        if (my_cnt == k) {
                            double nt = (double)my_top[k - 1u].score;
                            if (nt > my_tau) my_tau = nt;
                        }
                    }
                }
                if (blk_mask != 0u) {
                    total_pages_opened++;
                    total_blocks_opened += xeno_vh_popcnt16(blk_mask);
                }
            }

            if (my_tau > cur_shared) {
                #pragma omp atomic write
                tau_shared = my_tau;
            }
        }
        tls_cnt[tid] = my_cnt;
    }

    uint32_t out_cnt = seed_cnt;
    if (seed_cnt > 0u) memcpy(out, seed_top, (size_t)seed_cnt * sizeof(XenoVHPair));
    for (int t = 0; t < max_t; t++) {
        const XenoVHPair *src = tls_top + (size_t)t * k;
        uint32_t cnt = tls_cnt[t];
        for (uint32_t i = 0; i < cnt; i++) {
            xeno_vh_topk_insert(out, k, &out_cnt, src[i].id, src[i].score);
        }
    }

    if (total_rows_eval > idx->vocab) total_rows_eval = idx->vocab;
    if (stats) {
        stats->pages_total   = n_pages;
        stats->pages_opened  = total_pages_opened;
        stats->blocks_total  = n_blocks;
        stats->blocks_opened = total_blocks_opened;
        stats->rows_eval     = total_rows_eval;
        stats->used_fallback = 0;
    }

    free(seed_top);
    free(tls_top);
    free(tls_cnt);
    return 0;
}

static inline int xeno_vh_sample_coord_horizon(const XenoVHIndex *idx, const XenoVHQuery *q,
                                               float temperature, uint64_t seed,
                                               uint32_t *sampled_id, double *best_gscore,
                                               XenoVHStats *stats,
                                               const double *pg_g, uint32_t seed_p0,
                                               uint32_t seed_p1, uint32_t n_seed_pages,
                                               double init_tau, uint32_t init_best_id,
                                               uint32_t init_blocks, uint32_t init_rows,
                                               const uint32_t *order, uint32_t m_stage,
                                               double hx_tail_norm) {
    const double   inv_t    = 1.0 / (double)temperature;
    const uint32_t n_pages  = idx->n_pages;
    const uint32_t n_blocks = idx->n_blocks;
    const uint32_t dim      = idx->dim;
    const uint32_t d_pad    = idx->d_pad;
    const int      has_bias = idx->has_bias;
    const int32_t  bias_x   = 128 * q->xsum;
    const double   xsc      = (double)q->xsc;

    double global_best_s = init_tau;
    uint32_t global_best_id = init_best_id;
    uint32_t total_pages_opened  = n_seed_pages;
    uint32_t total_blocks_opened = init_blocks;
    uint32_t total_rows_eval     = init_rows;
    double global_tau = init_tau;

    #pragma omp parallel reduction(+:total_pages_opened, total_blocks_opened, total_rows_eval)
    {
        double my_tau = init_tau;
        double my_best_s = -DBL_MAX;
        uint32_t my_best_id = 0u;

        #pragma omp for schedule(dynamic, 8)
        for (int64_t p = 0; p < (int64_t)n_pages; p++) {
            uint32_t pid = (uint32_t)p;
            if (pid == seed_p0 || (n_seed_pages > 1u && pid == seed_p1)) continue;

            uint32_t start = idx->pg_meta[pid].start;
            uint32_t len   = idx->pg_meta[pid].len;
            const int8_t *p_strip = idx->wq_strip + (size_t)pid * dim * XENO_VH_SUPERPAGE;

            int32_t pdot[XENO_VH_SUPERPAGE];
            memset(pdot, 0, sizeof(pdot));
            xeno_vh_eval_strip_coords(p_strip, q->xq, order, m_stage, len, pdot);

            double cur_g;
            #pragma omp atomic read
            cur_g = global_tau;
            if (cur_g > my_tau) my_tau = cur_g;

            uint32_t b0 = pid * XENO_VH_BLOCKS_PER_PG;
            uint32_t b1 = b0 + XENO_VH_BLOCKS_PER_PG;
            if (b1 > n_blocks) b1 = n_blocks;
            uint32_t nb = b1 - b0;

            double g_blk[XENO_VH_BLOCKS_PER_PG];
            xeno_vh_split_page_gumbels(seed, pid, len, nb, &idx->blk_meta[b0], pg_g[pid], g_blk);

            uint16_t blk_mask = 0u;
            uint32_t row_off = 0u;
            for (uint32_t bi = 0; bi < nb; bi++) {
                uint32_t b = b0 + bi;
                uint32_t blen = idx->blk_meta[b].len;

                double row_ub_z[XENO_VH_BLOCK];
                int need_blk = (hx_tail_norm == 0.0) ? 1 : 0;
                if (hx_tail_norm > 0.0) {
                    for (uint32_t bi_r = 0; bi_r < blen; bi_r++) {
                        uint32_t i = row_off + bi_r;
                        uint32_t r = start + i;
                        double wxs = (double)idx->wsc[r] * xsc;
                        double br  = has_bias ? (double)idx->bias[r] : 0.0;
                        double ub_z = ((double)pdot[i] + (double)idx->row_qnorm[r] * hx_tail_norm) * wxs + br + XENO_VH_EPS;
                        row_ub_z[bi_r] = ub_z;
                        if (ub_z * inv_t + g_blk[bi] + 1e-9 >= my_tau) need_blk = 1;
                    }
                }
                if (!need_blk) {
                    row_off += blen;
                    continue;
                }

                double g_row[XENO_VH_BLOCK];
                xeno_vh_split_block_gumbels(seed, b, blen, g_blk[bi], g_row);

                for (uint32_t bi_r = 0; bi_r < blen; bi_r++) {
                    uint32_t i = row_off + bi_r;
                    uint32_t r = start + i;
                    uint32_t tok_id = idx->orig_id[r];
                    double wxs = (double)idx->wsc[r] * xsc;
                    float z;
                    if (hx_tail_norm == 0.0) {
                        blk_mask |= (uint16_t)(1u << bi);
                        z = (float)((double)pdot[i] * wxs);
                        if (has_bias) z += idx->bias[r];
                    } else {
                        if (row_ub_z[bi_r] * inv_t + g_row[bi_r] + 1e-9 < my_tau) continue;
                        blk_mask |= (uint16_t)(1u << bi);
                        total_rows_eval++;
                        int32_t fdot = xeno_vh_dot_u8s8(idx->wq + (size_t)r * d_pad, q->xq, d_pad) - bias_x;
                        z = (float)((double)fdot * wxs);
                        if (has_bias) z += idx->bias[r];
                    }
                    double s = (double)z * inv_t + g_row[bi_r];
                    if (s > my_best_s || (s == my_best_s && tok_id < my_best_id)) {
                        my_best_s = s;
                        my_best_id = tok_id;
                        if (s > my_tau) my_tau = s;
                    }
                }
                row_off += blen;
            }
            if (hx_tail_norm == 0.0) total_rows_eval += len;
            if (blk_mask != 0u) {
                total_pages_opened++;
                total_blocks_opened += xeno_vh_popcnt16(blk_mask);
            }

            if (my_tau > cur_g) {
                #pragma omp atomic write
                global_tau = my_tau;
            }
        }

        #pragma omp critical
        {
            if (my_best_s > global_best_s ||
                (my_best_s == global_best_s && my_best_id < global_best_id)) {
                global_best_s = my_best_s;
                global_best_id = my_best_id;
            }
        }
    }

    if (total_rows_eval > idx->vocab) total_rows_eval = idx->vocab;
    if (stats) {
        stats->pages_total   = n_pages;
        stats->pages_opened  = total_pages_opened;
        stats->blocks_total  = n_blocks;
        stats->blocks_opened = total_blocks_opened;
        stats->rows_eval     = total_rows_eval;
        stats->used_fallback = 0;
    }

    *sampled_id = global_best_id;
    if (best_gscore) *best_gscore = global_best_s;
    return 0;
}

/* ============================================================================
 * Certified Exact Top-K & Argmax with Adaptive Flat-Logit Fallback
 * ============================================================================ */

static inline int xeno_vh_topk(const XenoVHIndex *idx, const float *h, uint32_t k,
                               XenoVHPair *out, XenoVHStats *stats) {
    if (!idx || !h || !out || k == 0 || k > idx->vocab) return -1;

    XenoVHQuery q;
    if (xeno_vh_prepare_query(h, idx->dim, idx->d_pad, &q) != 0) return -1;

    const uint32_t n_pages  = idx->n_pages;
    const uint32_t n_blocks = idx->n_blocks;
    const uint32_t d_pad    = idx->d_pad;

    /* Phase 1: Score all Super-Pages by min(Ball UB, Dual AABB UB); seed by centroid score */
    double *pg_ub = (double *)malloc((size_t)n_pages * sizeof(double));
    if (!pg_ub) { xeno_vh_free_query(&q); return -1; }

    uint32_t seed_p0 = 0, seed_p1 = 0;
    double best_c0 = -DBL_MAX, best_c1 = -DBL_MAX;
    for (uint32_t p = 0; p < n_pages; p++) {
        double center_p = 0.0;
        double b_ub = xeno_vh_ball_ub_and_center(&idx->pg_meta[p], idx->pg_mu + (size_t)p * d_pad, &q, d_pad, &center_p);
        double a_ub = xeno_vh_box_ub(&idx->pg_meta[p], idx->pg_lo + (size_t)p * d_pad,
                                     idx->pg_hi + (size_t)p * d_pad, &q, d_pad);
        pg_ub[p] = (b_ub < a_ub) ? b_ub : a_ub;
        if (center_p > best_c0) {
            best_c1 = best_c0; seed_p1 = seed_p0;
            best_c0 = center_p; seed_p0 = p;
        } else if (center_p > best_c1) {
            best_c1 = center_p; seed_p1 = p;
        }
    }

    /* Seed top-K threshold from top-2 Super-Pages (<= 512 rows) */
    XenoVHPair *seed_top = (XenoVHPair *)malloc((size_t)k * sizeof(XenoVHPair));
    if (!seed_top) { free(pg_ub); xeno_vh_free_query(&q); return -1; }
    uint32_t seed_cnt = 0;
    uint32_t seed_pages[2] = { seed_p0, seed_p1 };
    uint32_t n_seed_pages = (n_pages > 1u && seed_p1 != seed_p0) ? 2u : 1u;
    uint32_t rows_seed = 0;

    for (uint32_t sp = 0; sp < n_seed_pages; sp++) {
        uint32_t p = seed_pages[sp];
        uint32_t b0 = p * XENO_VH_BLOCKS_PER_PG;
        uint32_t b1 = b0 + XENO_VH_BLOCKS_PER_PG;
        if (b1 > n_blocks) b1 = n_blocks;
        for (uint32_t b = b0; b < b1; b++) {
            float bl[XENO_VH_BLOCK];
            uint32_t start = idx->blk_meta[b].start;
            uint32_t len   = idx->blk_meta[b].len;
            xeno_vh_eval_block_logits(idx, &q, start, len, bl);
            for (uint32_t i = 0; i < len; i++) {
                xeno_vh_topk_insert(seed_top, k, &seed_cnt, idx->orig_id[start + i], bl[i]);
            }
            rows_seed += len;
        }
    }

    double tau_init = (seed_cnt == k) ? (double)seed_top[k - 1u].score : -DBL_MAX;

    /* Adaptive flat-logit check: how many Super-Pages survive min(Ball, Box) UB? */
    uint32_t surviving_pages = 0;
    for (uint32_t p = 0; p < n_pages; p++) {
        if (p == seed_p0 || (n_seed_pages > 1u && p == seed_p1)) continue;
        if (pg_ub[p] >= tau_init) surviving_pages++;
    }

    /* If >97% of Super-Pages survive Dual UB (genuinely unprunable/isotropic),
     * first try Certified Coordinate Horizon (for D >= 128 anisotropic heads)
     * before falling back to dense 8-row-blocked GEMV. */
    int use_fallback = (n_pages > 8u && surviving_pages * 100u > (n_pages - n_seed_pages) * 97u);

    if (use_fallback && idx->wq_strip != NULL && idx->dim >= 128u) {
        uint32_t *coord_ord = (uint32_t *)malloc((size_t)idx->dim * sizeof(uint32_t));
        if (coord_ord) {
            uint32_t ch_nnz = 0u, ch_m = 0u;
            double ch_tail_norm = 0.0;
            if (xeno_vh_prepare_coord_plan(idx, &q, k, coord_ord, &ch_nnz, &ch_m, &ch_tail_norm)) {
                int ch_rc = xeno_vh_topk_coord_horizon(
                    idx, &q, k, out, stats, coord_ord, ch_nnz, ch_m, ch_tail_norm);
                free(coord_ord);
                free(seed_top);
                free(pg_ub);
                xeno_vh_free_query(&q);
                return ch_rc;
            }
            free(coord_ord);
        }
    }

    int max_t = 1;
#if defined(_OPENMP)
    max_t = omp_get_max_threads();
    if (max_t < 1) max_t = 1;
#endif
    XenoVHPair *tls_top = (XenoVHPair *)malloc((size_t)max_t * k * sizeof(XenoVHPair));
    uint32_t   *tls_cnt = (uint32_t *)calloc((size_t)max_t, sizeof(uint32_t));
    if (!tls_top || !tls_cnt) {
        free(tls_top); free(tls_cnt); free(seed_top); free(pg_ub);
        xeno_vh_free_query(&q);
        return -1;
    }

    if (use_fallback) {
        const uint32_t bias_x_u = (uint32_t)(128 * q.xsum);
        const int32_t bias_x = (int32_t)bias_x_u;
        const double xsc = (double)q.xsc;

        #pragma omp parallel
        {
            int tid = 0;
#if defined(_OPENMP)
            tid = omp_get_thread_num();
#endif
            XenoVHPair *my_top = tls_top + (size_t)tid * k;
            uint32_t my_cnt = 0;
            float my_tau_f = -FLT_MAX;

            #pragma omp for schedule(static)
            for (int64_t b = 0; b < (int64_t)n_blocks; b++) {
                uint32_t start = idx->blk_meta[b].start;
                uint32_t len   = idx->blk_meta[b].len;
                uint32_t i = 0;
                for (; i + 8u <= len; i += 8u) {
                    int32_t dots[8];
                    xeno_vh_dot8_u8s8(idx->wq + (size_t)(start + i) * d_pad, d_pad, q.xq, dots);
                    for (uint32_t j = 0; j < 8u; j++) {
                        uint32_t r = start + i + j;
                        uint32_t tok_id = idx->orig_id[r];
                        float z = (float)((double)(dots[j] - bias_x) * (double)idx->wsc[r] * xsc);
                        if (idx->has_bias) z += idx->bias[r];
                        if (my_cnt < k || z >= my_tau_f) {
                            xeno_vh_topk_insert(my_top, k, &my_cnt, tok_id, z);
                            if (my_cnt == k) my_tau_f = my_top[k - 1u].score;
                        }
                    }
                }
                for (; i < len; i++) {
                    uint32_t r = start + i;
                    uint32_t tok_id = idx->orig_id[r];
                    int32_t dot = xeno_vh_dot_u8s8(idx->wq + (size_t)r * d_pad, q.xq, d_pad);
                    float z = (float)((double)(dot - bias_x) * (double)idx->wsc[r] * xsc);
                    if (idx->has_bias) z += idx->bias[r];
                    if (my_cnt < k || z >= my_tau_f) {
                        xeno_vh_topk_insert(my_top, k, &my_cnt, tok_id, z);
                        if (my_cnt == k) my_tau_f = my_top[k - 1u].score;
                    }
                }
            }
            tls_cnt[tid] = my_cnt;
        }

        uint32_t out_cnt = 0;
        for (int t = 0; t < max_t; t++) {
            const XenoVHPair *src = tls_top + (size_t)t * k;
            uint32_t cnt = tls_cnt[t];
            for (uint32_t i = 0; i < cnt; i++) {
                xeno_vh_topk_insert(out, k, &out_cnt, src[i].id, src[i].score);
            }
        }
        if (stats) {
            stats->pages_total   = n_pages;
            stats->pages_opened  = n_pages;
            stats->blocks_total  = n_blocks;
            stats->blocks_opened = n_blocks;
            stats->rows_eval     = idx->vocab;
            stats->used_fallback = 1;
        }
        free(tls_top);
        free(tls_cnt);
        free(seed_top);
        free(pg_ub);
        xeno_vh_free_query(&q);
        return 0;
    }

    uint32_t total_pages_opened  = n_seed_pages;
    uint32_t total_blocks_opened = 0;
    for (uint32_t sp = 0; sp < n_seed_pages; sp++) {
        uint32_t p = seed_pages[sp];
        uint32_t b0 = p * XENO_VH_BLOCKS_PER_PG;
        uint32_t b1 = b0 + XENO_VH_BLOCKS_PER_PG;
        if (b1 > n_blocks) b1 = n_blocks;
        total_blocks_opened += (b1 - b0);
    }
    uint32_t total_rows_eval = rows_seed;

    double tau_shared = tau_init;

    #pragma omp parallel reduction(+:total_pages_opened, total_blocks_opened, total_rows_eval)
    {
        int tid = 0;
#if defined(_OPENMP)
        tid = omp_get_thread_num();
#endif
        XenoVHPair *my_top = tls_top + (size_t)tid * k;
        uint32_t my_cnt = seed_cnt;
        memcpy(my_top, seed_top, (size_t)seed_cnt * sizeof(XenoVHPair));
        double my_tau = tau_init;

        #pragma omp for schedule(dynamic, 4)
        for (int64_t p = 0; p < (int64_t)n_pages; p++) {
            uint32_t pid = (uint32_t)p;
            if (pid == seed_p0 || (n_seed_pages > 1u && pid == seed_p1)) continue;

            if (!use_fallback) {
                if (pg_ub[pid] < my_tau) continue;
            }

            total_pages_opened++;
            uint32_t b0 = pid * XENO_VH_BLOCKS_PER_PG;
            uint32_t b1 = b0 + XENO_VH_BLOCKS_PER_PG;
            if (b1 > n_blocks) b1 = n_blocks;

            for (uint32_t b = b0; b < b1; b++) {
                if (!use_fallback) {
                    double ub_b = xeno_vh_ball_ub(&idx->blk_meta[b],
                                                  idx->blk_mu + (size_t)b * d_pad,
                                                  &q, d_pad);
                    if (ub_b < my_tau) continue;
                    double box_b = xeno_vh_box_ub(&idx->blk_meta[b],
                                                  idx->blk_lo + (size_t)b * d_pad,
                                                  idx->blk_hi + (size_t)b * d_pad,
                                                  &q, d_pad);
                    if (box_b < my_tau) continue;
                }

                total_blocks_opened++;
                float bl[XENO_VH_BLOCK];
                uint32_t start = idx->blk_meta[b].start;
                uint32_t len   = idx->blk_meta[b].len;
                xeno_vh_eval_block_logits(idx, &q, start, len, bl);
                total_rows_eval += len;

                for (uint32_t i = 0; i < len; i++) {
                    if (my_cnt < k || (double)bl[i] >= my_tau) {
                        xeno_vh_topk_insert(my_top, k, &my_cnt, idx->orig_id[start + i], bl[i]);
                        if (my_cnt == k) {
                            double nt = (double)my_top[k - 1u].score;
                            if (nt > my_tau) my_tau = nt;
                        }
                    }
                }
            }

            double cur_shared;
            #pragma omp atomic read
            cur_shared = tau_shared;
            if (my_tau > cur_shared) {
                #pragma omp critical
                {
                    if (my_tau > tau_shared) {
                        #pragma omp atomic write
                        tau_shared = my_tau;
                    } else if (tau_shared > my_tau) {
                        my_tau = tau_shared;
                    }
                }
            } else if (cur_shared > my_tau) {
                my_tau = cur_shared;
            }
        }

        tls_cnt[tid] = my_cnt;
    }

    /* Merge thread-local top-K arrays (deduplicating seed entries by id) */
    uint32_t out_cnt = seed_cnt;
    memcpy(out, seed_top, (size_t)seed_cnt * sizeof(XenoVHPair));
    for (int t = 0; t < max_t; t++) {
        const XenoVHPair *src = tls_top + (size_t)t * k;
        uint32_t cnt = tls_cnt[t];
        for (uint32_t i = 0; i < cnt; i++) {
            int dup = 0;
            for (uint32_t j = 0; j < out_cnt; j++) {
                if (out[j].id == src[i].id) { dup = 1; break; }
            }
            if (!dup) xeno_vh_topk_insert(out, k, &out_cnt, src[i].id, src[i].score);
        }
    }

    if (stats) {
        stats->pages_total   = n_pages;
        stats->pages_opened  = total_pages_opened;
        stats->blocks_total  = n_blocks;
        stats->blocks_opened = total_blocks_opened;
        stats->rows_eval     = total_rows_eval;
        stats->used_fallback = use_fallback;
    }

    free(tls_top);
    free(tls_cnt);
    free(seed_top);
    free(pg_ub);
    xeno_vh_free_query(&q);
    return 0;
}

static inline int xeno_vh_argmax(const XenoVHIndex *idx, const float *h,
                                 uint32_t *best_id, float *best_score,
                                 XenoVHStats *stats) {
    XenoVHPair p;
    if (xeno_vh_topk(idx, h, 1u, &p, stats) != 0) return -1;
    if (best_id)    *best_id = p.id;
    if (best_score) *best_score = p.score;
    return 0;
}

static inline int xeno_vh_tok_allowed(const uint64_t *allowed_mask, uint32_t tok_id) {
    if (!allowed_mask) return 1;
    return ((allowed_mask[tok_id >> 6] >> (tok_id & 63u)) & 1ULL) != 0ULL;
}

/*
 * Grammar-Masked Certified Exact Top-K:
 *   allowed_mask: packed uint64_t bitset of ceil(V/64) words indexed by original
 *   token ID (bit t set => token t is permitted; NULL => all tokens permitted).
 *   Skips whole 16-row blocks with zero allowed tokens in O(1) after a single pass,
 *   then applies dual Ball ∩ AABB pruning over active blocks with 0 misses.
 *   Returns -1 if no tokens are permitted (or invalid args).
 */
static inline int xeno_vh_masked_topk(const XenoVHIndex *idx, const float *h, uint32_t k,
                                      const uint64_t *allowed_mask,
                                      XenoVHPair *out, uint32_t *out_count,
                                      XenoVHStats *stats) {
    if (!idx || !h || !out || k == 0u) return -1;
    if (!allowed_mask) {
        if (k > idx->vocab) return -1;
        int rc = xeno_vh_topk(idx, h, k, out, stats);
        if (rc == 0 && out_count) *out_count = k;
        return rc;
    }

    const uint32_t n_pages  = idx->n_pages;
    const uint32_t n_blocks = idx->n_blocks;
    const uint32_t d_pad    = idx->d_pad;

    uint8_t *blk_active = (uint8_t *)calloc((size_t)n_blocks, 1u);
    uint8_t *pg_active  = (uint8_t *)calloc((size_t)n_pages, 1u);
    if (!blk_active || !pg_active) {
        free(blk_active); free(pg_active);
        return -1;
    }

    uint32_t n_allowed = 0u;
    for (uint32_t b = 0u; b < n_blocks; b++) {
        uint32_t start = idx->blk_meta[b].start;
        uint32_t len   = idx->blk_meta[b].len;
        uint8_t any = 0u;
        for (uint32_t i = 0u; i < len; i++) {
            if (xeno_vh_tok_allowed(allowed_mask, idx->orig_id[start + i])) {
                any = 1u;
                n_allowed++;
            }
        }
        if (any) {
            blk_active[b] = 1u;
            pg_active[b / XENO_VH_BLOCKS_PER_PG] = 1u;
        }
    }

    if (n_allowed == 0u) {
        if (stats) {
            stats->pages_total   = n_pages;
            stats->pages_opened  = 0u;
            stats->blocks_total  = n_blocks;
            stats->blocks_opened = 0u;
            stats->rows_eval     = 0u;
            stats->used_fallback = 0;
        }
        if (out_count) *out_count = 0u;
        free(blk_active); free(pg_active);
        return -1;
    }

    uint32_t k_eff = (k > n_allowed) ? n_allowed : k;
    XenoVHQuery q;
    if (xeno_vh_prepare_query(h, idx->dim, d_pad, &q) != 0) {
        free(blk_active); free(pg_active);
        return -1;
    }

    double *pg_ub = (double *)malloc((size_t)n_pages * sizeof(double));
    XenoVHPair *seed_top = (XenoVHPair *)malloc((size_t)k_eff * sizeof(XenoVHPair));
    if (!pg_ub || !seed_top) {
        free(pg_ub); free(seed_top); free(blk_active); free(pg_active);
        xeno_vh_free_query(&q);
        return -1;
    }

    uint32_t seed_p0 = UINT32_MAX, seed_p1 = UINT32_MAX;
    double best_c0 = -DBL_MAX, best_c1 = -DBL_MAX;
    for (uint32_t p = 0u; p < n_pages; p++) {
        if (!pg_active[p]) {
            pg_ub[p] = -DBL_MAX;
            continue;
        }
        double center_p = 0.0;
        double b_ub = xeno_vh_ball_ub_and_center(&idx->pg_meta[p], idx->pg_mu + (size_t)p * d_pad, &q, d_pad, &center_p);
        double a_ub = xeno_vh_box_ub(&idx->pg_meta[p], idx->pg_lo + (size_t)p * d_pad,
                                     idx->pg_hi + (size_t)p * d_pad, &q, d_pad);
        pg_ub[p] = (b_ub < a_ub) ? b_ub : a_ub;
        if (center_p > best_c0) {
            best_c1 = best_c0; seed_p1 = seed_p0;
            best_c0 = center_p; seed_p0 = p;
        } else if (center_p > best_c1) {
            best_c1 = center_p; seed_p1 = p;
        }
    }

    uint32_t seed_cnt = 0u;
    uint32_t seed_pages[2] = { seed_p0, seed_p1 };
    uint32_t n_seed_pages = (seed_p1 != UINT32_MAX && seed_p1 != seed_p0) ? 2u : 1u;
    uint32_t total_pages_opened  = n_seed_pages;
    uint32_t total_blocks_opened = 0u;
    uint32_t total_rows_eval     = 0u;

    for (uint32_t sp = 0u; sp < n_seed_pages; sp++) {
        uint32_t p = seed_pages[sp];
        uint32_t b0 = p * XENO_VH_BLOCKS_PER_PG;
        uint32_t b1 = b0 + XENO_VH_BLOCKS_PER_PG;
        if (b1 > n_blocks) b1 = n_blocks;
        for (uint32_t b = b0; b < b1; b++) {
            if (!blk_active[b]) continue;
            float bl[XENO_VH_BLOCK];
            uint32_t start = idx->blk_meta[b].start;
            uint32_t len   = idx->blk_meta[b].len;
            xeno_vh_eval_block_logits(idx, &q, start, len, bl);
            total_blocks_opened++;
            total_rows_eval += len;
            for (uint32_t i = 0u; i < len; i++) {
                uint32_t tok_id = idx->orig_id[start + i];
                if (xeno_vh_tok_allowed(allowed_mask, tok_id)) {
                    xeno_vh_topk_insert(seed_top, k_eff, &seed_cnt, tok_id, bl[i]);
                }
            }
        }
    }

    double tau_init = (seed_cnt == k_eff) ? (double)seed_top[k_eff - 1u].score : -DBL_MAX;

    int max_t = 1;
#if defined(_OPENMP)
    max_t = omp_get_max_threads();
    if (max_t < 1) max_t = 1;
#endif
    XenoVHPair *tls_top = (XenoVHPair *)malloc((size_t)max_t * k_eff * sizeof(XenoVHPair));
    uint32_t   *tls_cnt = (uint32_t *)calloc((size_t)max_t, sizeof(uint32_t));
    if (!tls_top || !tls_cnt) {
        free(tls_top); free(tls_cnt); free(seed_top); free(pg_ub);
        free(blk_active); free(pg_active);
        xeno_vh_free_query(&q);
        return -1;
    }

    double tau_shared = tau_init;

    #pragma omp parallel reduction(+:total_pages_opened, total_blocks_opened, total_rows_eval)
    {
        int tid = 0;
#if defined(_OPENMP)
        tid = omp_get_thread_num();
#endif
        XenoVHPair *my_top = tls_top + (size_t)tid * k_eff;
        uint32_t my_cnt = seed_cnt;
        if (seed_cnt > 0u) memcpy(my_top, seed_top, (size_t)seed_cnt * sizeof(XenoVHPair));
        double my_tau = tau_init;

        #pragma omp for schedule(dynamic, 4)
        for (int64_t p = 0; p < (int64_t)n_pages; p++) {
            uint32_t pid = (uint32_t)p;
            if (!pg_active[pid]) continue;
            if (pid == seed_p0 || (n_seed_pages > 1u && pid == seed_p1)) continue;
            if (pg_ub[pid] < my_tau) continue;

            total_pages_opened++;
            uint32_t b0 = pid * XENO_VH_BLOCKS_PER_PG;
            uint32_t b1 = b0 + XENO_VH_BLOCKS_PER_PG;
            if (b1 > n_blocks) b1 = n_blocks;

            for (uint32_t b = b0; b < b1; b++) {
                if (!blk_active[b]) continue;
                double ub_b = xeno_vh_ball_ub(&idx->blk_meta[b],
                                              idx->blk_mu + (size_t)b * d_pad,
                                              &q, d_pad);
                if (ub_b < my_tau) continue;
                double box_b = xeno_vh_box_ub(&idx->blk_meta[b],
                                              idx->blk_lo + (size_t)b * d_pad,
                                              idx->blk_hi + (size_t)b * d_pad,
                                              &q, d_pad);
                if (box_b < my_tau) continue;

                total_blocks_opened++;
                float bl[XENO_VH_BLOCK];
                uint32_t start = idx->blk_meta[b].start;
                uint32_t len   = idx->blk_meta[b].len;
                xeno_vh_eval_block_logits(idx, &q, start, len, bl);
                total_rows_eval += len;

                for (uint32_t i = 0u; i < len; i++) {
                    uint32_t tok_id = idx->orig_id[start + i];
                    if (!xeno_vh_tok_allowed(allowed_mask, tok_id)) continue;
                    if (my_cnt < k_eff || (double)bl[i] >= my_tau) {
                        xeno_vh_topk_insert(my_top, k_eff, &my_cnt, tok_id, bl[i]);
                        if (my_cnt == k_eff) {
                            double nt = (double)my_top[k_eff - 1u].score;
                            if (nt > my_tau) my_tau = nt;
                        }
                    }
                }
            }

            double cur_shared;
            #pragma omp atomic read
            cur_shared = tau_shared;
            if (my_tau > cur_shared) {
                #pragma omp critical
                {
                    if (my_tau > tau_shared) {
                        #pragma omp atomic write
                        tau_shared = my_tau;
                    } else if (tau_shared > my_tau) {
                        my_tau = tau_shared;
                    }
                }
            } else if (cur_shared > my_tau) {
                my_tau = cur_shared;
            }
        }

        tls_cnt[tid] = my_cnt;
    }

    uint32_t out_cnt = seed_cnt;
    if (seed_cnt > 0u) memcpy(out, seed_top, (size_t)seed_cnt * sizeof(XenoVHPair));
    for (int t = 0; t < max_t; t++) {
        const XenoVHPair *src = tls_top + (size_t)t * k_eff;
        uint32_t cnt = tls_cnt[t];
        for (uint32_t i = 0u; i < cnt; i++) {
            int dup = 0;
            for (uint32_t j = 0u; j < out_cnt; j++) {
                if (out[j].id == src[i].id) { dup = 1; break; }
            }
            if (!dup) xeno_vh_topk_insert(out, k_eff, &out_cnt, src[i].id, src[i].score);
        }
    }

    if (out_count) *out_count = out_cnt;
    if (stats) {
        stats->pages_total   = n_pages;
        stats->pages_opened  = total_pages_opened;
        stats->blocks_total  = n_blocks;
        stats->blocks_opened = total_blocks_opened;
        stats->rows_eval     = total_rows_eval;
        stats->used_fallback = 0;
    }

    free(tls_top); free(tls_cnt); free(seed_top); free(pg_ub);
    free(blk_active); free(pg_active);
    xeno_vh_free_query(&q);
    return 0;
}

static inline int xeno_vh_masked_argmax(const XenoVHIndex *idx, const float *h,
                                        const uint64_t *allowed_mask,
                                        uint32_t *best_id, float *best_score,
                                        XenoVHStats *stats) {
    XenoVHPair p;
    uint32_t cnt = 0u;
    if (xeno_vh_masked_topk(idx, h, 1u, allowed_mask, &p, &cnt, stats) != 0 || cnt == 0u) return -1;
    if (best_id)    *best_id = p.id;
    if (best_score) *best_score = p.score;
    return 0;
}

/*
 * Speculative Decoding Early-Accept via Certified Bounds:
 *   Evaluates draft_id's exact logit z_draft first, then skips any Super-Page
 *   or 16-row block whose min(Ball UB, Dual AABB UB) < z_draft. Stops immediately
 *   with *out_accepted = 0 if any surviving token beats (z_draft, draft_id).
 */
static inline int xeno_vh_verify_draft(const XenoVHIndex *idx, const float *h,
                                       uint32_t draft_id, int *out_accepted,
                                       float *out_draft_score, XenoVHStats *stats) {
    if (!idx || !h || !out_accepted || draft_id >= idx->vocab) return -1;

    uint32_t r_draft = UINT32_MAX;
    for (uint32_t r = 0u; r < idx->vocab; r++) {
        if (idx->orig_id[r] == draft_id) {
            r_draft = r;
            break;
        }
    }
    if (r_draft == UINT32_MAX) return -1;

    XenoVHQuery q;
    if (xeno_vh_prepare_query(h, idx->dim, idx->d_pad, &q) != 0) return -1;

    const uint32_t d_pad = idx->d_pad;
    const int32_t bias_x = (int32_t)(128 * q.xsum);
    int32_t fdot = xeno_vh_dot_u8s8(idx->wq + (size_t)r_draft * d_pad, q.xq, d_pad) - bias_x;
    float z_draft = (float)((double)fdot * (double)idx->wsc[r_draft] * (double)q.xsc);
    if (idx->has_bias) z_draft += idx->bias[r_draft];
    if (out_draft_score) *out_draft_score = z_draft;

    const double tau = (double)z_draft;
    const uint32_t n_pages  = idx->n_pages;
    const uint32_t n_blocks = idx->n_blocks;
    uint32_t pages_opened = 0u, blocks_opened = 0u, rows_eval = 1u;
    int accepted = 1;

    for (uint32_t p = 0u; p < n_pages && accepted; p++) {
        double center_p = 0.0;
        double b_ub = xeno_vh_ball_ub_and_center(&idx->pg_meta[p], idx->pg_mu + (size_t)p * d_pad, &q, d_pad, &center_p);
        double a_ub = xeno_vh_box_ub(&idx->pg_meta[p], idx->pg_lo + (size_t)p * d_pad,
                                     idx->pg_hi + (size_t)p * d_pad, &q, d_pad);
        double pg_ub = (b_ub < a_ub) ? b_ub : a_ub;
        if (pg_ub < tau) continue;

        pages_opened++;
        uint32_t b0 = p * XENO_VH_BLOCKS_PER_PG;
        uint32_t b1 = b0 + XENO_VH_BLOCKS_PER_PG;
        if (b1 > n_blocks) b1 = n_blocks;
        for (uint32_t b = b0; b < b1 && accepted; b++) {
            double ub_b = xeno_vh_ball_ub(&idx->blk_meta[b], idx->blk_mu + (size_t)b * d_pad, &q, d_pad);
            if (ub_b < tau) continue;
            double box_b = xeno_vh_box_ub(&idx->blk_meta[b], idx->blk_lo + (size_t)b * d_pad,
                                          idx->blk_hi + (size_t)b * d_pad, &q, d_pad);
            if (box_b < tau) continue;

            blocks_opened++;
            float bl[XENO_VH_BLOCK];
            uint32_t start = idx->blk_meta[b].start;
            uint32_t len   = idx->blk_meta[b].len;
            xeno_vh_eval_block_logits(idx, &q, start, len, bl);
            rows_eval += len;
            for (uint32_t i = 0u; i < len; i++) {
                uint32_t tok_id = idx->orig_id[start + i];
                if (bl[i] > z_draft || (bl[i] == z_draft && tok_id < draft_id)) {
                    accepted = 0;
                    break;
                }
            }
        }
    }

    *out_accepted = accepted;
    if (stats) {
        stats->pages_total   = n_pages;
        stats->pages_opened  = pages_opened;
        stats->blocks_total  = n_blocks;
        stats->blocks_opened = blocks_opened;
        stats->rows_eval     = rows_eval;
        stats->used_fallback = 0;
    }
    xeno_vh_free_query(&q);
    return 0;
}

/* ============================================================================
 * Certified Exact Top-Down Gumbel-Max Categorical Sampler
 *   Draws from the EXACT softmax(z / temperature) distribution over all V
 *   tokens, returning the 100% identical token ID to xeno_vh_sample_dense_oracle
 *   for every RNG seed while pruning blocks via U_B / T + G_B < tau.
 * ============================================================================ */

static inline int xeno_vh_sample_dense_oracle(const XenoVHIndex *idx, const float *h,
                                              float temperature, uint64_t seed,
                                              uint32_t *sampled_id, double *best_gscore) {
    if (!idx || !h || temperature <= 0.0f || !sampled_id) return -1;

    float *logits = (float *)malloc((size_t)idx->vocab * sizeof(float));
    if (!logits) return -1;
    if (xeno_vh_dense_logits(idx, h, logits) != 0) { free(logits); return -1; }

    const double inv_t = 1.0 / (double)temperature;
    const uint32_t n_pages  = idx->n_pages;
    const uint32_t n_blocks = idx->n_blocks;

    double best_s = -DBL_MAX;
    uint32_t best_r = 0;

    for (uint32_t p = 0; p < n_pages; p++) {
        uint32_t b0 = p * XENO_VH_BLOCKS_PER_PG;
        uint32_t b1 = b0 + XENO_VH_BLOCKS_PER_PG;
        if (b1 > n_blocks) b1 = n_blocks;
        uint32_t nb = b1 - b0;

        double g_page = xeno_vh_gumbel_max_n(seed, (uint64_t)(p + 1u), idx->pg_meta[p].len);
        double g_blk[XENO_VH_BLOCKS_PER_PG];
        xeno_vh_split_page_gumbels(seed, p, idx->pg_meta[p].len, nb,
                                   &idx->blk_meta[b0], g_page, g_blk);

        for (uint32_t bi = 0; bi < nb; bi++) {
            uint32_t b = b0 + bi;
            uint32_t start = idx->blk_meta[b].start;
            uint32_t len   = idx->blk_meta[b].len;
            double g_row[XENO_VH_BLOCK];
            xeno_vh_split_block_gumbels(seed, b, len, g_blk[bi], g_row);

            for (uint32_t i = 0; i < len; i++) {
                uint32_t tok_id = idx->orig_id[start + i];
                double s = (double)logits[tok_id] * inv_t + g_row[i];
                if (s > best_s || (s == best_s && tok_id < best_r)) {
                    best_s = s;
                    best_r = tok_id;
                }
            }
        }
    }

    free(logits);
    *sampled_id = best_r;
    if (best_gscore) *best_gscore = best_s;
    return 0;
}

static inline int xeno_vh_sample_certified(const XenoVHIndex *idx, const float *h,
                                           float temperature, uint64_t seed,
                                           uint32_t *sampled_id, double *best_gscore,
                                           XenoVHStats *stats) {
    if (!idx || !h || temperature <= 0.0f || !sampled_id) return -1;

    XenoVHQuery q;
    if (xeno_vh_prepare_query(h, idx->dim, idx->d_pad, &q) != 0) return -1;

    const double inv_t = 1.0 / (double)temperature;
    const uint32_t n_pages  = idx->n_pages;
    const uint32_t n_blocks = idx->n_blocks;
    const uint32_t d_pad    = idx->d_pad;

    double *pg_g     = (double *)malloc((size_t)n_pages * sizeof(double));
    double *pg_ub    = (double *)malloc((size_t)n_pages * sizeof(double));
    if (!pg_g || !pg_ub) {
        free(pg_g); free(pg_ub); xeno_vh_free_query(&q);
        return -1;
    }

    /* Phase 1: Compute Super-Page Gumbel max G_P and certified min(Ball, Box) UB / T + G_P */
    uint32_t seed_p0 = 0, seed_p1 = 0;
    double best_c0 = -DBL_MAX, best_c1 = -DBL_MAX;
    for (uint32_t p = 0; p < n_pages; p++) {
        double gp = xeno_vh_gumbel_max_n(seed, (uint64_t)(p + 1u), idx->pg_meta[p].len);
        double center_p = 0.0;
        double b_ub = xeno_vh_ball_ub_and_center(&idx->pg_meta[p], idx->pg_mu + (size_t)p * d_pad, &q, d_pad, &center_p);
        double a_ub = xeno_vh_box_ub(&idx->pg_meta[p], idx->pg_lo + (size_t)p * d_pad,
                                     idx->pg_hi + (size_t)p * d_pad, &q, d_pad);
        double ub_z = (b_ub < a_ub) ? b_ub : a_ub;
        double ub_g = ub_z * inv_t + gp;
        double cg   = center_p * inv_t + gp;
        pg_g[p]  = gp;
        pg_ub[p] = ub_g;
        if (cg > best_c0) {
            best_c1 = best_c0; seed_p1 = seed_p0;
            best_c0 = cg;      seed_p0 = p;
        } else if (cg > best_c1) {
            best_c1 = cg;      seed_p1 = p;
        }
    }

    /* Seed exact Gumbel-max threshold from top-2 Super-Pages */
    double tau_init = -DBL_MAX;
    uint32_t best_id = 0;
    uint32_t seed_pages[2] = { seed_p0, seed_p1 };
    uint32_t n_seed_pages = (n_pages > 1u && seed_p1 != seed_p0) ? 2u : 1u;
    uint32_t total_pages_opened = n_seed_pages;
    uint32_t total_blocks_opened = 0;
    uint32_t total_rows_eval = 0;

    for (uint32_t sp = 0; sp < n_seed_pages; sp++) {
        uint32_t p = seed_pages[sp];
        uint32_t b0 = p * XENO_VH_BLOCKS_PER_PG;
        uint32_t b1 = b0 + XENO_VH_BLOCKS_PER_PG;
        if (b1 > n_blocks) b1 = n_blocks;
        uint32_t nb = b1 - b0;

        double g_blk[XENO_VH_BLOCKS_PER_PG];
        xeno_vh_split_page_gumbels(seed, p, idx->pg_meta[p].len, nb,
                                   &idx->blk_meta[b0], pg_g[p], g_blk);

        for (uint32_t bi = 0; bi < nb; bi++) {
            uint32_t b = b0 + bi;
            double ub_b = xeno_vh_ball_ub(&idx->blk_meta[b],
                                          idx->blk_mu + (size_t)b * d_pad,
                                          &q, d_pad) * inv_t + g_blk[bi];
            if (ub_b + 1e-9 < tau_init) continue;

            total_blocks_opened++;
            float bl[XENO_VH_BLOCK];
            uint32_t start = idx->blk_meta[b].start;
            uint32_t len   = idx->blk_meta[b].len;
            xeno_vh_eval_block_logits(idx, &q, start, len, bl);
            total_rows_eval += len;

            double g_row[XENO_VH_BLOCK];
            xeno_vh_split_block_gumbels(seed, b, len, g_blk[bi], g_row);
            for (uint32_t i = 0; i < len; i++) {
                uint32_t tok_id = idx->orig_id[start + i];
                double s = (double)bl[i] * inv_t + g_row[i];
                if (s > tau_init || (s == tau_init && tok_id < best_id)) {
                    tau_init = s;
                    best_id = tok_id;
                }
            }
        }
    }

    /* Adaptive flat-logit fallback check */
    uint32_t surviving_pages = 0;
    for (uint32_t p = 0; p < n_pages; p++) {
        if (p == seed_p0 || (n_seed_pages > 1u && p == seed_p1)) continue;
        if (pg_ub[p] + 1e-9 >= tau_init) surviving_pages++;
    }
    int use_fallback = (n_pages > 8u && surviving_pages * 100u > (n_pages - n_seed_pages) * 97u);

    if (use_fallback && idx->wq_strip != NULL && idx->dim >= 128u) {
        uint32_t *coord_ord = (uint32_t *)malloc((size_t)idx->dim * sizeof(uint32_t));
        if (coord_ord) {
            uint32_t ch_nnz = 0u, ch_m = 0u;
            double ch_tail_norm = 0.0;
            if (xeno_vh_prepare_coord_plan(idx, &q, 1u, coord_ord, &ch_nnz, &ch_m, &ch_tail_norm)) {
                int ch_rc = xeno_vh_sample_coord_horizon(
                    idx, &q, temperature, seed, sampled_id, best_gscore, stats,
                    pg_g, seed_p0, seed_p1, n_seed_pages, tau_init, best_id,
                    total_blocks_opened, total_rows_eval,
                    coord_ord, ch_m, ch_tail_norm);
                free(coord_ord);
                free(pg_g);
                free(pg_ub);
                xeno_vh_free_query(&q);
                return ch_rc;
            }
            free(coord_ord);
        }
    }

    double global_best_s = tau_init;
    uint32_t global_best_id = best_id;
    double global_tau = tau_init;

    #pragma omp parallel reduction(+:total_pages_opened, total_blocks_opened, total_rows_eval)
    {
        double my_tau = tau_init;
        double my_best_s = -DBL_MAX;
        uint32_t my_best_id = 0u;

        #pragma omp for schedule(dynamic, 16)
        for (int64_t p = 0; p < (int64_t)n_pages; p++) {
            uint32_t pid = (uint32_t)p;
            if (pid == seed_p0 || (n_seed_pages > 1u && pid == seed_p1)) continue;

            if (!use_fallback) {
                if (pg_ub[pid] + 1e-9 < my_tau) continue;
            }

            total_pages_opened++;
            uint32_t b0 = pid * XENO_VH_BLOCKS_PER_PG;
            uint32_t b1 = b0 + XENO_VH_BLOCKS_PER_PG;
            if (b1 > n_blocks) b1 = n_blocks;
            uint32_t nb = b1 - b0;

            double g_blk[XENO_VH_BLOCKS_PER_PG];
            xeno_vh_split_page_gumbels(seed, pid, idx->pg_meta[pid].len, nb,
                                       &idx->blk_meta[b0], pg_g[pid], g_blk);

            for (uint32_t bi = 0; bi < nb; bi++) {
                uint32_t b = b0 + bi;
                if (!use_fallback) {
                    double ub_b = xeno_vh_ball_ub(&idx->blk_meta[b],
                                                  idx->blk_mu + (size_t)b * d_pad,
                                                  &q, d_pad) * inv_t + g_blk[bi];
                    if (ub_b + 1e-9 < my_tau) continue;
                    double box_b = xeno_vh_box_ub(&idx->blk_meta[b],
                                                  idx->blk_lo + (size_t)b * d_pad,
                                                  idx->blk_hi + (size_t)b * d_pad,
                                                  &q, d_pad) * inv_t + g_blk[bi];
                    if (box_b + 1e-9 < my_tau) continue;
                }

                total_blocks_opened++;
                float bl[XENO_VH_BLOCK];
                uint32_t start = idx->blk_meta[b].start;
                uint32_t len   = idx->blk_meta[b].len;
                xeno_vh_eval_block_logits(idx, &q, start, len, bl);
                total_rows_eval += len;

                double g_row[XENO_VH_BLOCK];
                xeno_vh_split_block_gumbels(seed, b, len, g_blk[bi], g_row);

                for (uint32_t i = 0; i < len; i++) {
                    uint32_t tok_id = idx->orig_id[start + i];
                    double s = (double)bl[i] * inv_t + g_row[i];
                    if (s > my_best_s || (s == my_best_s && tok_id < my_best_id)) {
                        my_best_s = s;
                        my_best_id = tok_id;
                        if (s > my_tau) my_tau = s;
                    }
                }
            }

            if (!use_fallback) {
                double cur_g;
                #pragma omp atomic read
                cur_g = global_tau;
                if (my_tau > cur_g) {
                    #pragma omp critical
                    {
                        if (my_tau > global_tau) {
                            #pragma omp atomic write
                            global_tau = my_tau;
                        } else if (global_tau > my_tau) {
                            my_tau = global_tau;
                        }
                    }
                } else if (cur_g > my_tau) {
                    my_tau = cur_g;
                }
            }
        }

        /* Merge each thread's genuine best (my_best_s, my_best_id) once at end of parallel region */
        #pragma omp critical
        {
            if (my_best_s > global_best_s ||
                (my_best_s == global_best_s && my_best_id < global_best_id)) {
                global_best_s = my_best_s;
                global_best_id = my_best_id;
            }
        }
    }

    if (stats) {
        stats->pages_total   = n_pages;
        stats->pages_opened  = total_pages_opened;
        stats->blocks_total  = n_blocks;
        stats->blocks_opened = total_blocks_opened;
        stats->rows_eval     = total_rows_eval;
        stats->used_fallback = use_fallback;
    }

    free(pg_g);
    free(pg_ub);
    xeno_vh_free_query(&q);

    *sampled_id = global_best_id;
    if (best_gscore) *best_gscore = global_best_s;
    return 0;
}

#ifdef __cplusplus
}
#endif

#endif /* XENO_VOCAB_HORIZON_H */
