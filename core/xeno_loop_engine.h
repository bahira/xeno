/*
 * core/xeno_loop_engine.h — SimpleLoop Looped-LLM Runtime Primitives (Header-Only C99)
 *
 * SPDX-License-Identifier: MIT
 *
 * Cleanroom C99 implementation (-Wall -Wextra -Werror -std=c99 -ffp-contract=off safe),
 * portable AVX2 fast-path gated by XENO_LOOP_USE_AVX2 + strict scalar fallback,
 * zero external dependencies (standard C99 headers + <math.h> + <immintrin.h> on AVX2).
 *
 * Contents:
 *   1. Split-3 BF16 exact FP32 decomposition & chunked GEMV (K_CHUNK = 64).
 *   2. Depth-sorted mixed-depth prefix batcher (stable O(B + R) counting sort).
 *   3. Request-level depth head (mean+last pooling & sigmoid early-exit threshold).
 *   4. Sparse state-checkpoint geometry (O(1) analytical body/segment/usable-prefix).
 *   5. LFlash ModeChooser sliding-window bandit with periodic exploration.
 *   6. Identity-preserving loop retrofit gate (bit-identical pass-through at g == 0).
 */

#ifndef XENO_LOOP_ENGINE_H
#define XENO_LOOP_ENGINE_H

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__) && !defined(XENO_FORCE_SCALAR)
#include <immintrin.h>
#define XENO_LOOP_USE_AVX2 1
#else
#define XENO_LOOP_USE_AVX2 0
#endif

#if defined(__cplusplus)
extern "C" {
#endif

/* ============================================================================
 * Constants
 * ========================================================================== */

#define XENO_LOOP_K_CHUNK          64u
#define XENO_DEPTH_MAX_REASONABLE  65536

#define XENO_STATE_NO_CHECKPOINTS  ((int64_t)1 << 62)

#define XENO_LFLASH_BUCKETS        12
#define XENO_LFLASH_WINDOW         32
#define XENO_LFLASH_MIN_SAMPLES    8
#define XENO_LFLASH_EXPLORE        16
#define XENO_LFLASH_HIERARCHY      0
#define XENO_LFLASH_SINGLE         1

/* ============================================================================
 * Internal IEEE-754 helpers (fast-math immune via bit patterns)
 * ========================================================================== */

static inline int xeno_loop_is_finite_f32(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    return ((u & 0x7F800000u) != 0x7F800000u) ? 1 : 0;
}

static inline int xeno_loop_is_finite_f64(double x) {
    uint64_t u;
    memcpy(&u, &x, sizeof(u));
    return ((u & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL) ? 1 : 0;
}

static inline double xeno_loop_sigmoid_f64(double z) {
    if (z >= 0.0) {
        double e = exp(-z);
        return 1.0 / (1.0 + e);
    } else {
        double e = exp(z);
        return e / (1.0 + e);
    }
}

/* ============================================================================
 * 1. Split-3 BF16 Exact FP32 Decomposition & Chunked GEMV
 * ========================================================================== */

static inline uint16_t xeno_f32_to_bf16_rne(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u) {
        uint16_t h = (uint16_t)(u >> 16);
        if ((u & 0x007FFFFFu) != 0u && (h & 0x007Fu) == 0u) {
            /* Preserve NaN class when payload lived solely in low 16 bits. */
            h = (uint16_t)(h | 0x0040u);
        }
        return h;
    }
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t bias = 0x7FFFu + lsb;
    return (uint16_t)((u + bias) >> 16);
}

#ifndef XENO_BF16_TO_F32_DEFINED
#define XENO_BF16_TO_F32_DEFINED
static inline float xeno_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}
#endif

static inline int xeno_bf16_split3_encode_f32(
    const float *w,
    uint16_t *w1,
    uint16_t *w2,
    uint16_t *w3,
    size_t n
) {
    if (n == 0u) {
        return 1;
    }
    if (w == NULL || w1 == NULL || w2 == NULL || w3 == NULL) {
        return 1;
    }
    int is_1term = 1;
    for (size_t i = 0u; i < n; ++i) {
        float v = w[i];
        if (!xeno_loop_is_finite_f32(v)) {
            w1[i] = xeno_f32_to_bf16_rne(v);
            w2[i] = 0u;
            w3[i] = 0u;
            continue;
        }
        uint16_t b1 = xeno_f32_to_bf16_rne(v);
        float f1 = xeno_bf16_to_f32(b1);
        if (!xeno_loop_is_finite_f32(f1)) {
            /* Values near +-FLT_MAX would RNE-round to +-Inf; truncate b1 instead
               so (f2 + f3) + f1 reconstructs v without Inf - Inf = NaN. */
            uint32_t u;
            memcpy(&u, &v, sizeof(u));
            b1 = (uint16_t)(u >> 16);
            f1 = xeno_bf16_to_f32(b1);
        }
        float r1 = v - f1;
        uint16_t b2 = xeno_f32_to_bf16_rne(r1);
        float f2 = xeno_bf16_to_f32(b2);
        float r2 = r1 - f2;
        uint16_t b3 = xeno_f32_to_bf16_rne(r2);
        w1[i] = b1;
        w2[i] = b2;
        w3[i] = b3;
        if (b2 != 0u || b3 != 0u) {
            is_1term = 0;
        }
    }
    return is_1term ? 1 : 3;
}

static inline void xeno_bf16_split3_decode_f32(
    const uint16_t *w1,
    const uint16_t *w2,
    const uint16_t *w3,
    float *out,
    size_t n
) {
    if (out == NULL || w1 == NULL || n == 0u) {
        return;
    }
    for (size_t i = 0u; i < n; ++i) {
        float f1 = xeno_bf16_to_f32(w1[i]);
        uint16_t b2 = (w2 != NULL) ? w2[i] : 0u;
        uint16_t b3 = (w3 != NULL) ? w3[i] : 0u;
        if (b2 == 0u && b3 == 0u) {
            /* Preserves -0.0f sign bit, +-Inf, and NaN payloads verbatim. */
            out[i] = f1;
        } else {
            float f2 = xeno_bf16_to_f32(b2);
            float f3 = xeno_bf16_to_f32(b3);
            /* Small-to-large order reconstructs near-FLT_MAX values without overflow. */
            out[i] = f1 + (f2 + f3);
        }
    }
}

#if XENO_LOOP_USE_AVX2
static inline __m256 xeno_loop_bf16x8_to_f32(__m128i b) {
    __m256i u32 = _mm256_cvtepu16_epi32(b);
    __m256i shifted = _mm256_slli_epi32(u32, 16);
    return _mm256_castsi256_ps(shifted);
}

static inline float xeno_loop_hsum_m256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, shuf);
    shuf = _mm_movehl_ps(shuf, s);
    s = _mm_add_ss(s, shuf);
    return _mm_cvtss_f32(s);
}
#endif

static inline float xeno_bf16_split3_dot_f32(
    const uint16_t *a_bf16,
    const uint16_t *w1,
    const uint16_t *w2,
    const uint16_t *w3,
    size_t k,
    int n_terms
) {
    if (a_bf16 == NULL || w1 == NULL || k == 0u) {
        return 0.0f;
    }

    if (n_terms == 1 || w2 == NULL || w3 == NULL) {
        float total1 = 0.0f;
        for (size_t base = 0u; base < k; base += XENO_LOOP_K_CHUNK) {
            size_t end = base + XENO_LOOP_K_CHUNK;
            if (end > k) {
                end = k;
            }
            float c1 = 0.0f;
            size_t j = base;
#if XENO_LOOP_USE_AVX2
            __m256 v1 = _mm256_setzero_ps();
            for (; j + 8u <= end; j += 8u) {
                __m256 va = xeno_loop_bf16x8_to_f32(_mm_loadu_si128((const __m128i *)(const void *)(a_bf16 + j)));
                __m256 vw1 = xeno_loop_bf16x8_to_f32(_mm_loadu_si128((const __m128i *)(const void *)(w1 + j)));
                v1 = _mm256_add_ps(v1, _mm256_mul_ps(va, vw1));
            }
            c1 = xeno_loop_hsum_m256(v1);
#endif
            for (; j < end; ++j) {
                float fa = xeno_bf16_to_f32(a_bf16[j]);
                float fw1 = xeno_bf16_to_f32(w1[j]);
                c1 += fa * fw1;
            }
            total1 += c1;
        }
        return total1;
    }

    float total3 = 0.0f;
    float total2 = 0.0f;
    float total1 = 0.0f;
    for (size_t base = 0u; base < k; base += XENO_LOOP_K_CHUNK) {
        size_t end = base + XENO_LOOP_K_CHUNK;
        if (end > k) {
            end = k;
        }
        float c3 = 0.0f;
        float c2 = 0.0f;
        float c1 = 0.0f;
        size_t j = base;
#if XENO_LOOP_USE_AVX2
        __m256 v3 = _mm256_setzero_ps();
        __m256 v2 = _mm256_setzero_ps();
        __m256 v1 = _mm256_setzero_ps();
        for (; j + 8u <= end; j += 8u) {
            __m256 va = xeno_loop_bf16x8_to_f32(_mm_loadu_si128((const __m128i *)(const void *)(a_bf16 + j)));
            __m256 vw3 = xeno_loop_bf16x8_to_f32(_mm_loadu_si128((const __m128i *)(const void *)(w3 + j)));
            __m256 vw2 = xeno_loop_bf16x8_to_f32(_mm_loadu_si128((const __m128i *)(const void *)(w2 + j)));
            __m256 vw1 = xeno_loop_bf16x8_to_f32(_mm_loadu_si128((const __m128i *)(const void *)(w1 + j)));
            v3 = _mm256_add_ps(v3, _mm256_mul_ps(va, vw3));
            v2 = _mm256_add_ps(v2, _mm256_mul_ps(va, vw2));
            v1 = _mm256_add_ps(v1, _mm256_mul_ps(va, vw1));
        }
        c3 = xeno_loop_hsum_m256(v3);
        c2 = xeno_loop_hsum_m256(v2);
        c1 = xeno_loop_hsum_m256(v1);
#endif
        for (; j < end; ++j) {
            float fa = xeno_bf16_to_f32(a_bf16[j]);
            c3 += fa * xeno_bf16_to_f32(w3[j]);
            c2 += fa * xeno_bf16_to_f32(w2[j]);
            c1 += fa * xeno_bf16_to_f32(w1[j]);
        }
        total3 += c3;
        total2 += c2;
        total1 += c1;
    }
    return (total3 + total2) + total1;
}

static inline void xeno_bf16_split3_gemv_f32(
    const uint16_t *a_bf16,
    const uint16_t *w1,
    const uint16_t *w2,
    const uint16_t *w3,
    float *y,
    size_t m,
    size_t k,
    int n_terms
) {
    if (y == NULL || m == 0u) {
        return;
    }
    if (a_bf16 == NULL || w1 == NULL || k == 0u) {
        for (size_t r = 0u; r < m; ++r) {
            y[r] = 0.0f;
        }
        return;
    }
    int use_1term = (n_terms == 1 || w2 == NULL || w3 == NULL) ? 1 : 0;
    for (size_t r = 0u; r < m; ++r) {
        size_t off = r * k;
        const uint16_t *rw1 = w1 + off;
        const uint16_t *rw2 = use_1term ? NULL : (w2 + off);
        const uint16_t *rw3 = use_1term ? NULL : (w3 + off);
        y[r] = xeno_bf16_split3_dot_f32(a_bf16, rw1, rw2, rw3, k, use_1term ? 1 : 3);
    }
}

/* ============================================================================
 * 2. Depth-Sorted Mixed-Depth Prefix Batcher (Stable O(B + R) Counting Sort)
 * ========================================================================== */

static inline int xeno_depth_sort_batch(
    const int32_t *depths,
    size_t batch_size,
    int32_t min_loops,
    int32_t max_loops,
    int allow_untrained,
    int32_t *sorted_to_orig,
    int32_t *orig_to_sorted,
    size_t *active_prefix_out,
    int32_t *effective_max_depth_out
) {
    if (depths == NULL || sorted_to_orig == NULL || orig_to_sorted == NULL ||
        active_prefix_out == NULL || effective_max_depth_out == NULL) {
        return -1;
    }
    if (batch_size == 0u || batch_size > (size_t)INT32_MAX) {
        return -1;
    }
    if (min_loops <= 0 || max_loops < min_loops) {
        return -1;
    }

    int32_t d_min = depths[0];
    int32_t d_max = depths[0];
    for (size_t i = 0u; i < batch_size; ++i) {
        int32_t d = depths[i];
        if (d <= 0) {
            return -1;
        }
        if (!allow_untrained) {
            if (d < min_loops || d > max_loops) {
                return -1;
            }
        } else {
            if (d > XENO_DEPTH_MAX_REASONABLE) {
                return -1;
            }
        }
        if (d < d_min) d_min = d;
        if (d > d_max) d_max = d;
    }

    int64_t range64 = (int64_t)d_max - (int64_t)d_min + 1;
    if (range64 <= 0 || range64 > (int64_t)XENO_DEPTH_MAX_REASONABLE) {
        return -1;
    }
    size_t range = (size_t)range64;

    size_t stack_counts[256];
    size_t *counts = stack_counts;
    int heap_used = 0;
    if (range > 256u) {
        counts = (size_t *)calloc(range, sizeof(size_t));
        if (counts == NULL) {
            return -1;
        }
        heap_used = 1;
    } else {
        memset(stack_counts, 0, range * sizeof(size_t));
    }

    for (size_t i = 0u; i < batch_size; ++i) {
        counts[(size_t)(depths[i] - d_min)]++;
    }

    /* Prefix offsets from d_max down to d_min for non-increasing depth order. */
    size_t pos = 0u;
    for (int32_t d = d_max; d >= d_min; --d) {
        size_t idx = (size_t)(d - d_min);
        size_t c = counts[idx];
        counts[idx] = pos;
        pos += c;
    }

    /* Forward scatter preserves relative order for equal depths (stable sort). */
    for (size_t i = 0u; i < batch_size; ++i) {
        size_t idx = (size_t)(depths[i] - d_min);
        size_t dst = counts[idx]++;
        sorted_to_orig[dst] = (int32_t)i;
        orig_to_sorted[i] = (int32_t)dst;
    }

    /* After scatter, counts[d - d_min] == count(depth >= d) == count(depth > d - 1). */
    for (int32_t r = 0; r < d_max; ++r) {
        if (r < d_min) {
            active_prefix_out[r] = batch_size;
        } else {
            active_prefix_out[r] = counts[(size_t)((r + 1) - d_min)];
        }
    }
    *effective_max_depth_out = d_max;

    if (heap_used) {
        free(counts);
    }
    return 0;
}

/* ============================================================================
 * 3. Request-Level Depth Head
 * ========================================================================== */

static inline int xeno_depth_head_pool_mean_last_f32(
    const float *z,
    size_t seq_len,
    size_t hidden,
    size_t max_window,
    float *pooled_out
) {
    if (z == NULL || pooled_out == NULL || seq_len == 0u || hidden == 0u) {
        return -1;
    }
    if (hidden > SIZE_MAX / 2u) {
        return -1;
    }
    size_t W = (max_window == 0u || max_window > seq_len) ? seq_len : max_window;
    if (W > SIZE_MAX / hidden) {
        return -1;
    }

    double stack_acc[256];
    double *acc = stack_acc;
    int heap_used = 0;
    if (hidden > 256u) {
        acc = (double *)calloc(hidden, sizeof(double));
        if (acc == NULL) {
            return -1;
        }
        heap_used = 1;
    } else {
        memset(stack_acc, 0, hidden * sizeof(double));
    }

    for (size_t t = 0u; t < W; ++t) {
        const float *row = z + t * hidden;
        for (size_t d = 0u; d < hidden; ++d) {
            float v = row[d];
            if (!xeno_loop_is_finite_f32(v)) {
                if (heap_used) free(acc);
                return -1;
            }
            acc[d] += (double)v;
        }
    }

    double inv_w = 1.0 / (double)W;
    const float *last_row = z + (W - 1u) * hidden;
    for (size_t d = 0u; d < hidden; ++d) {
        float mean_v = (float)(acc[d] * inv_w);
        if (!xeno_loop_is_finite_f32(mean_v)) {
            if (heap_used) free(acc);
            return -1;
        }
        pooled_out[d] = mean_v;
        pooled_out[hidden + d] = last_row[d];
    }

    if (heap_used) {
        free(acc);
    }
    return 0;
}

static inline int32_t xeno_depth_head_decide_f32(
    const float *pooled,
    const float *weight,
    const float *bias,
    size_t hidden,
    int32_t k_min,
    int32_t max_loops,
    float tau,
    float *scores_out
) {
    if (pooled == NULL || hidden == 0u || hidden > SIZE_MAX / 2u) {
        return -1;
    }
    if (k_min <= 0 || max_loops < k_min) {
        return -1;
    }
    if (!xeno_loop_is_finite_f32(tau)) {
        return -1;
    }

    size_t dim = 2u * hidden;
    for (size_t d = 0u; d < dim; ++d) {
        if (!xeno_loop_is_finite_f32(pooled[d])) {
            return -1;
        }
    }

    int32_t n_steps = max_loops - k_min;
    if (n_steps == 0) {
        return max_loops;
    }
    if (weight == NULL || bias == NULL) {
        return -1;
    }
    if ((size_t)n_steps > SIZE_MAX / dim) {
        return -1;
    }

    int32_t decision = -1;
    for (int32_t s = 0; s < n_steps; ++s) {
        const float *u = weight + (size_t)s * dim;
        float b = bias[s];
        if (!xeno_loop_is_finite_f32(b)) {
            return -1;
        }
        double dot = 0.0;
        for (size_t d = 0u; d < dim; ++d) {
            float w = u[d];
            if (!xeno_loop_is_finite_f32(w)) {
                return -1;
            }
            dot += (double)w * (double)pooled[d];
        }
        double logit = dot + (double)b;
        if (!xeno_loop_is_finite_f64(logit)) {
            return -1;
        }
        float c_t = (float)xeno_loop_sigmoid_f64(logit);
        if (!xeno_loop_is_finite_f32(c_t)) {
            return -1;
        }
        if (scores_out != NULL) {
            scores_out[s] = c_t;
        }
        if (decision < 0 && c_t < tau) {
            decision = k_min + s;
        }
    }
    return (decision >= 0) ? decision : max_loops;
}

/* ============================================================================
 * 4. Sparse State-Checkpoint Geometry
 * ========================================================================== */

static inline int64_t xeno_state_ckpt_upto_i64(int64_t stride, int64_t w, int64_t n) {
    if (n <= 0 || w <= 0 || stride <= 0 || stride >= XENO_STATE_NO_CHECKPOINTS) {
        return 0;
    }
    if (w >= stride) {
        return n;
    }
    int64_t full = n / stride;
    int64_t rem = n % stride;
    int64_t keep_start = stride - w;
    int64_t tail = (rem > keep_start) ? (rem - keep_start) : 0;
    return full * w + tail;
}

static inline int64_t xeno_state_ckpt_body_rows_i64(
    int64_t stride,
    int64_t w,
    int64_t a,
    int64_t b
) {
    if (b <= a || b <= 0 || w <= 0 || stride <= 0 || stride >= XENO_STATE_NO_CHECKPOINTS) {
        return 0;
    }
    if (a < 0) {
        a = 0;
    }
    return xeno_state_ckpt_upto_i64(stride, w, b) - xeno_state_ckpt_upto_i64(stride, w, a);
}

static inline int64_t xeno_state_ckpt_segment_rows_i64(
    int64_t stride,
    int64_t w,
    int64_t start,
    int64_t n
) {
    if (n <= 0 || w <= 0 || start < 0) {
        return 0;
    }
    if (w >= n) {
        return n;
    }
    if (start > INT64_MAX - n) {
        return 0;
    }
    int64_t body_end = start + (n - w);
    return xeno_state_ckpt_body_rows_i64(stride, w, start, body_end) + w;
}

static inline void xeno_state_ckpt_keep_mask(
    int64_t stride,
    int64_t w,
    int64_t start,
    int64_t n,
    uint8_t *mask_out
) {
    if (mask_out == NULL || n <= 0) {
        return;
    }
    if (w <= 0 || start < 0) {
        memset(mask_out, 0, (size_t)n);
        return;
    }
    if (w >= n) {
        memset(mask_out, 1, (size_t)n);
        return;
    }
    int64_t tail_rel = n - w;
    int has_ckpt = (stride > 0 && stride < XENO_STATE_NO_CHECKPOINTS) ? 1 : 0;
    int keep_all_ckpt = (has_ckpt && w >= stride) ? 1 : 0;
    int64_t keep_start = has_ckpt ? (stride - w) : 0;
    for (int64_t i = 0; i < n; ++i) {
        if (i >= tail_rel || keep_all_ckpt) {
            mask_out[i] = 1u;
        } else if (has_ckpt && ((start + i) % stride >= keep_start)) {
            mask_out[i] = 1u;
        } else {
            mask_out[i] = 0u;
        }
    }
}

static inline int64_t xeno_state_ckpt_usable_prefix_i64(
    int64_t stride,
    int64_t w,
    int64_t matched_len
) {
    if (matched_len <= 0 || w <= 0 || stride <= 0 || stride >= XENO_STATE_NO_CHECKPOINTS) {
        return 0;
    }
    int64_t m = (matched_len / stride) * stride;
    if (m < w) {
        return 0;
    }
    return m;
}

/* ============================================================================
 * 5. LFlash ModeChooser Sliding-Window Bandit
 * ========================================================================== */

typedef struct {
    double tok_buf[XENO_LFLASH_BUCKETS][2][XENO_LFLASH_WINDOW];
    double sec_buf[XENO_LFLASH_BUCKETS][2][XENO_LFLASH_WINDOW];
    int head[XENO_LFLASH_BUCKETS][2];
    int count[XENO_LFLASH_BUCKETS][2];
    int total_calls[XENO_LFLASH_BUCKETS];
} XenoLFlashModeChooser;

static inline void xeno_lflash_chooser_init(XenoLFlashModeChooser *chooser) {
    if (chooser == NULL) {
        return;
    }
    memset(chooser, 0, sizeof(*chooser));
}

static inline int xeno_lflash_chooser_bucket(int n) {
    if (n <= 1) {
        return 0;
    }
    uint32_t v = (uint32_t)n;
    int bit_len = 0;
    while (v > 0u) {
        bit_len++;
        v >>= 1;
    }
    int b = bit_len - 1;
    if (b < 0) return 0;
    if (b >= XENO_LFLASH_BUCKETS) return XENO_LFLASH_BUCKETS - 1;
    return b;
}

static inline int xeno_lflash_chooser_pick(XenoLFlashModeChooser *chooser, int n) {
    if (chooser == NULL) {
        return XENO_LFLASH_HIERARCHY;
    }
    int b = xeno_lflash_chooser_bucket(n);
    int c0 = chooser->count[b][XENO_LFLASH_HIERARCHY];
    int c1 = chooser->count[b][XENO_LFLASH_SINGLE];

    /* Warmup: ensure both modes reach XENO_LFLASH_MIN_SAMPLES by alternating. */
    if (c0 < XENO_LFLASH_MIN_SAMPLES || c1 < XENO_LFLASH_MIN_SAMPLES) {
        return (c0 <= c1) ? XENO_LFLASH_HIERARCHY : XENO_LFLASH_SINGLE;
    }

    double t0 = 0.0, s0 = 0.0;
    for (int i = 0; i < c0; ++i) {
        t0 += chooser->tok_buf[b][XENO_LFLASH_HIERARCHY][i];
        s0 += chooser->sec_buf[b][XENO_LFLASH_HIERARCHY][i];
    }
    double t1 = 0.0, s1 = 0.0;
    for (int i = 0; i < c1; ++i) {
        t1 += chooser->tok_buf[b][XENO_LFLASH_SINGLE][i];
        s1 += chooser->sec_buf[b][XENO_LFLASH_SINGLE][i];
    }

    double rate0 = (s0 > 0.0) ? (t0 / s0) : 0.0;
    double rate1 = (s1 > 0.0) ? (t1 / s1) : 0.0;
    int best = (rate1 > rate0) ? XENO_LFLASH_SINGLE : XENO_LFLASH_HIERARCHY;

    chooser->total_calls[b]++;
    if ((chooser->total_calls[b] % XENO_LFLASH_EXPLORE) == 0) {
        return (best == XENO_LFLASH_HIERARCHY) ? XENO_LFLASH_SINGLE : XENO_LFLASH_HIERARCHY;
    }
    return best;
}

static inline void xeno_lflash_chooser_record(
    XenoLFlashModeChooser *chooser,
    int n,
    int mode,
    double tokens,
    double seconds
) {
    if (chooser == NULL) {
        return;
    }
    if (mode != XENO_LFLASH_HIERARCHY && mode != XENO_LFLASH_SINGLE) {
        return;
    }
    if (!xeno_loop_is_finite_f64(tokens) || !xeno_loop_is_finite_f64(seconds) ||
        tokens < 0.0 || seconds <= 0.0) {
        return;
    }
    int b = xeno_lflash_chooser_bucket(n);
    int idx = chooser->head[b][mode];
    chooser->tok_buf[b][mode][idx] = tokens;
    chooser->sec_buf[b][mode][idx] = seconds;
    chooser->head[b][mode] = (idx + 1) % XENO_LFLASH_WINDOW;
    if (chooser->count[b][mode] < XENO_LFLASH_WINDOW) {
        chooser->count[b][mode]++;
    }
}

/* ============================================================================
 * 6. Identity-Preserving Loop Retrofit Gate
 * ========================================================================== */

static inline void xeno_loop_retrofit_gate_f32(
    const float *x,
    const float *delta,
    const float *g_vec,
    const float *w_tok,
    float b_tok,
    int use_token_gate,
    float *y,
    size_t hidden
) {
    if (x == NULL || y == NULL || hidden == 0u) {
        return;
    }
    if (delta == NULL || g_vec == NULL) {
        memcpy(y, x, hidden * sizeof(float));
        return;
    }

    float g_tok = 1.0f;
    if (use_token_gate != 0) {
        double logit = (double)b_tok;
        if (w_tok != NULL) {
            for (size_t i = 0u; i < hidden; ++i) {
                logit += (double)w_tok[i] * (double)x[i];
            }
        }
        g_tok = (float)xeno_loop_sigmoid_f64(logit);
    }

    size_t i = 0u;
#if XENO_LOOP_USE_AVX2
    __m256 v_zero = _mm256_setzero_ps();
    __m256 v_gtok = _mm256_set1_ps(g_tok);
    for (; i + 8u <= hidden; i += 8u) {
        __m256 vx = _mm256_loadu_ps(x + i);
        __m256 vg = _mm256_loadu_ps(g_vec + i);
        if (use_token_gate != 0) {
            __m256 gv_zero = _mm256_cmp_ps(vg, v_zero, _CMP_EQ_OQ);
            vg = _mm256_blendv_ps(_mm256_mul_ps(v_gtok, vg), v_zero, gv_zero);
        }
        __m256 is_zero = _mm256_cmp_ps(vg, v_zero, _CMP_EQ_OQ);
        __m256 vd = _mm256_loadu_ps(delta + i);
        __m256 vupd = _mm256_add_ps(vx, _mm256_mul_ps(vg, vd));
        /* Bit-identical pass-through of vx wherever g == +-0.0f (preserves -0.0f and avoids 0*Inf). */
        __m256 vy = _mm256_blendv_ps(vupd, vx, is_zero);
        _mm256_storeu_ps(y + i, vy);
    }
#endif
    for (; i < hidden; ++i) {
        float gv = g_vec[i];
        if (gv == 0.0f) {
            y[i] = x[i];
            continue;
        }
        float g = (use_token_gate != 0) ? (g_tok * gv) : gv;
        if (g == 0.0f) {
            y[i] = x[i];
            continue;
        }
        y[i] = x[i] + g * delta[i];
    }
}

#if defined(__cplusplus)
}
#endif

#endif /* XENO_LOOP_ENGINE_H */
