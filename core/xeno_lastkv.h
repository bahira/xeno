/*
 * core/xeno_lastkv.h — Clean-room LastKV Primitives & Zero-Copy shared_v Merge
 *
 * SPDX-License-Identifier: MIT
 *
 * Clean-room C99 implementation inspired by Zefan-Cai/LastKV (MIT):
 *   1. Post-RoPE Q/K RMSNorm (`xeno_lastkv_rmsnorm_f32`).
 *   2. Fused alpha-blend + per-head deep K/V scaling (`xeno_lastkv_fused_blend_f32`):
 *        a = sigmoid(alpha_logit)
 *        out_k = a * (k_scale * src_k) + (1 - a) * loc_k
 *        out_v = a * (v_scale * src_v) + (1 - a) * loc_v
 *   3. Zero-copy `shared_v` online-softmax attention merge (`xeno_lastkv_attend_shared_v_f32`):
 *      Attends directly over raw unscaled final-layer `old_k/old_v`, multiplies ONLY the
 *      unnormalized `old` numerator by `deep_v_scale`, and merges with `[prev, curr]`
 *      using exact log-sum-exp online softmax + bottom-right causal masking on `curr`.
 *   4. Exact memory accounting (`xeno_lastkv_memory_stats`) including `LastKV x HKV-L4`
 *      cold-archive savings (`cold_l4_savings_x == n_layers`).
 *
 * Pure C99 (-Wall -Wextra -Werror -std=c99 -DNDEBUG -ffp-contract=off safe),
 * portable Win32 / Linux / macOS, AVX2 + scalar fallback, zero external deps.
 */

#ifndef XENO_LASTKV_H
#define XENO_LASTKV_H

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(__AVX2__) && !defined(XENO_FORCE_SCALAR)
#include <immintrin.h>
#define XENO_LASTKV_USE_AVX2 1
#else
#define XENO_LASTKV_USE_AVX2 0
#endif

#if defined(__cplusplus)
extern "C" {
#endif

#include <stdlib.h>

static inline int xeno_lastkv_all_finite_f32(const float *x, size_t n) {
    if (n > 0u && !x) return 0;
    for (size_t i = 0u; i < n; ++i) {
        if (!isfinite(x[i])) return 0;
    }
    return 1;
}

static inline int xeno_lastkv_mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0u && b > UINT64_MAX / a) return -1;
    *out = a * b;
    return 0;
}

static inline int xeno_lastkv_mul_sz(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > SIZE_MAX / a) return -1;
    *out = a * b;
    return 0;
}

/* ============================================================================
 * 1. Post-RoPE Q/K RMSNorm
 * ========================================================================== */

static inline int xeno_lastkv_rmsnorm_f32(
    const float *x,
    const float *weight, /* NULL => unit weight */
    uint32_t     d,
    float        eps,
    float       *out
) {
    if (!x || !out || d == 0u || !isfinite(eps) || eps < 0.0f) return -1;
    if (!xeno_lastkv_all_finite_f32(x, (size_t)d)) return -1;
    if (weight && !xeno_lastkv_all_finite_f32(weight, (size_t)d)) return -1;
    double amax = 0.0;
    uint32_t i = 0u;
    for (; i < d; ++i) {
        double a = fabs((double)x[i]);
        if (a > amax) amax = a;
    }
    double ms = 0.0;
    if (amax > 0.0) {
        double inv_a = 1.0 / amax;
        double ss = 0.0;
        for (i = 0u; i < d; ++i) {
            double u = (double)x[i] * inv_a;
            ss += u * u;
        }
        ms = (ss / (double)d) * amax * amax;
    }
    double denom = ms + (double)eps;
    if (!isfinite(denom) || denom <= 0.0) return -1;
    double inv_rms = 1.0 / sqrt(denom);
    if (!isfinite(inv_rms)) return -1;
    for (i = 0u; i < d; ++i) {
        double w = weight ? (double)weight[i] : 1.0;
        out[i] = (float)((double)x[i] * inv_rms * w);
    }
    return 0;
}

/* ============================================================================
 * 2. Fused Previous-Chunk Alpha-Blend + Per-Head Deep K/V Scaling
 *    out_k = a * (k_scale * src_k) + (1 - a) * loc_k
 *    out_v = a * (v_scale * src_v) + (1 - a) * loc_v
 * ========================================================================== */

static inline int xeno_lastkv_fused_blend_f32(
    const float *src_k,
    const float *src_v,
    const float *loc_k,
    const float *loc_v,
    float        alpha_logit,
    float        k_scale,
    float        v_scale,
    uint32_t     n_tokens,
    uint32_t     d_h,
    float       *out_k,
    float       *out_v
) {
    if (!src_k || !src_v || !loc_k || !loc_v || !out_k || !out_v) return -1;
    if (!isfinite(alpha_logit) || !isfinite(k_scale) || !isfinite(v_scale)) return -1;
    size_t n = 0u;
    if (xeno_lastkv_mul_sz((size_t)n_tokens, (size_t)d_h, &n) != 0) return -2;
    if (n == 0u) return 0;
    if (!xeno_lastkv_all_finite_f32(src_k, n) || !xeno_lastkv_all_finite_f32(src_v, n) ||
        !xeno_lastkv_all_finite_f32(loc_k, n) || !xeno_lastkv_all_finite_f32(loc_v, n)) {
        return -1;
    }

    double ad = 1.0 / (1.0 + exp(-(double)alpha_logit));
    double aks_d = ad * (double)k_scale;
    double avs_d = ad * (double)v_scale;
    if (!isfinite(ad) || !isfinite(aks_d) || !isfinite(avs_d)) return -1;
    float oma = (float)(1.0 - ad);
    float aks = (float)aks_d;
    float avs = (float)avs_d;
    if (!isfinite(oma) || !isfinite(aks) || !isfinite(avs)) return -1;

    size_t i = 0u;
#if XENO_LASTKV_USE_AVX2
    const __m256 v_oma = _mm256_set1_ps(oma);
    const __m256 v_aks = _mm256_set1_ps(aks);
    const __m256 v_avs = _mm256_set1_ps(avs);
    for (; i + 8u <= n; i += 8u) {
        __m256 sk = _mm256_loadu_ps(src_k + i);
        __m256 lk = _mm256_loadu_ps(loc_k + i);
        __m256 sv = _mm256_loadu_ps(src_v + i);
        __m256 lv = _mm256_loadu_ps(loc_v + i);
        __m256 ok = _mm256_add_ps(_mm256_mul_ps(v_aks, sk), _mm256_mul_ps(v_oma, lk));
        __m256 ov = _mm256_add_ps(_mm256_mul_ps(v_avs, sv), _mm256_mul_ps(v_oma, lv));
        _mm256_storeu_ps(out_k + i, ok);
        _mm256_storeu_ps(out_v + i, ov);
    }
#endif
    for (; i < n; ++i) {
        out_k[i] = aks * src_k[i] + oma * loc_k[i];
        out_v[i] = avs * src_v[i] + oma * loc_v[i];
    }
    return 0;
}

/* ============================================================================
 * 3. Zero-Copy shared_v Online-Softmax Merge (Exact Bottom-Right Causal)
 *
 * Computes softmax(q . [old_k, prev_k, curr_k] * attn_scale) @
 *          [deep_v_scale * old_v, prev_v, curr_v]
 * WITHOUT materializing a scaled copy of old_v.
 * Bottom-right causal mask on curr: query r in [0, t_q) attends to all
 * old/prev tokens plus curr tokens c <= (n_curr - t_q) + r.
 * ========================================================================== */

static inline double xeno_lastkv_dot_f32(const float *a, const float *b, uint32_t d) {
    double acc = 0.0;
    uint32_t i = 0u;
#if XENO_LASTKV_USE_AVX2
    __m256d acc_d = _mm256_setzero_pd();
    for (; i + 8u <= d; i += 8u) {
        __m256 av = _mm256_loadu_ps(a + i);
        __m256 bv = _mm256_loadu_ps(b + i);
        __m256d a_lo = _mm256_cvtps_pd(_mm256_castps256_ps128(av));
        __m256d a_hi = _mm256_cvtps_pd(_mm256_extractf128_ps(av, 1));
        __m256d b_lo = _mm256_cvtps_pd(_mm256_castps256_ps128(bv));
        __m256d b_hi = _mm256_cvtps_pd(_mm256_extractf128_ps(bv, 1));
        acc_d = _mm256_add_pd(acc_d, _mm256_mul_pd(a_lo, b_lo));
        acc_d = _mm256_add_pd(acc_d, _mm256_mul_pd(a_hi, b_hi));
    }
    {
        double tmp[4];
        _mm256_storeu_pd(tmp, acc_d);
        acc = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
    }
#endif
    for (; i < d; ++i) {
        acc += (double)a[i] * (double)b[i];
    }
    return acc;
}

static inline void xeno_lastkv_scale_add_f32_to_f64(
    double      *acc,
    double       corr,
    const float *v,
    uint32_t     d_h
) {
    const size_t n = (size_t)d_h;
    size_t j = 0u;
#if XENO_LASTKV_USE_AVX2
    const __m256d vc = _mm256_set1_pd(corr);
    for (; j + 4u <= n; j += 4u) {
        __m256d a = _mm256_loadu_pd(acc + j);
        __m256d vv = _mm256_cvtps_pd(_mm_loadu_ps(v + j));
        _mm256_storeu_pd(acc + j, _mm256_add_pd(_mm256_mul_pd(a, vc), vv));
    }
#endif
    for (; j < n; ++j) {
        acc[j] = acc[j] * corr + (double)v[j];
    }
}

static inline void xeno_lastkv_axpy_f32_to_f64(
    double      *acc,
    double       w,
    const float *v,
    uint32_t     d_h
) {
    const size_t n = (size_t)d_h;
    size_t j = 0u;
#if XENO_LASTKV_USE_AVX2
    const __m256d vw = _mm256_set1_pd(w);
    for (; j + 4u <= n; j += 4u) {
        __m256d a = _mm256_loadu_pd(acc + j);
        __m256d vv = _mm256_cvtps_pd(_mm_loadu_ps(v + j));
        _mm256_storeu_pd(acc + j, _mm256_add_pd(a, _mm256_mul_pd(vw, vv)));
    }
#endif
    for (; j < n; ++j) {
        acc[j] += w * (double)v[j];
    }
}

static inline int xeno_lastkv_attend_shared_v_f32(
    const float *q,            /* [t_q * d_h] */
    uint32_t     t_q,
    uint32_t     d_h,
    float        attn_scale,
    const float *old_k,        /* [n_old * d_h] or NULL if n_old == 0 */
    const float *old_v,        /* [n_old * d_h] raw final-layer V */
    uint32_t     n_old,
    float        deep_v_scale, /* scalar per-(layer, kv_head) scale applied post-sum */
    const float *prev_k,       /* [n_prev * d_h] or NULL if n_prev == 0 */
    const float *prev_v,       /* [n_prev * d_h] */
    uint32_t     n_prev,
    const float *curr_k,       /* [n_curr * d_h] */
    const float *curr_v,       /* [n_curr * d_h] */
    uint32_t     n_curr,
    float       *out           /* [t_q * d_h] */
) {
    if (!q || !out || d_h == 0u || t_q == 0u || d_h > 4096u) return -1;
    if (!isfinite(attn_scale) || !isfinite(deep_v_scale)) return -1;
    if (n_curr < t_q) return -1;
    if (n_old > 0u && (!old_k || !old_v)) return -1;
    if (n_prev > 0u && (!prev_k || !prev_v)) return -1;
    if (n_curr > 0u && (!curr_k || !curr_v)) return -1;

    size_t q_n = 0u, old_n = 0u, prev_n = 0u, curr_n = 0u, scratch_bytes = 0u;
    if (xeno_lastkv_mul_sz((size_t)t_q, (size_t)d_h, &q_n) != 0 ||
        xeno_lastkv_mul_sz((size_t)n_old, (size_t)d_h, &old_n) != 0 ||
        xeno_lastkv_mul_sz((size_t)n_prev, (size_t)d_h, &prev_n) != 0 ||
        xeno_lastkv_mul_sz((size_t)n_curr, (size_t)d_h, &curr_n) != 0 ||
        xeno_lastkv_mul_sz((size_t)d_h, 2u * sizeof(double), &scratch_bytes) != 0) {
        return -2;
    }
    if (!xeno_lastkv_all_finite_f32(q, q_n) ||
        (old_n > 0u && (!xeno_lastkv_all_finite_f32(old_k, old_n) || !xeno_lastkv_all_finite_f32(old_v, old_n))) ||
        (prev_n > 0u && (!xeno_lastkv_all_finite_f32(prev_k, prev_n) || !xeno_lastkv_all_finite_f32(prev_v, prev_n))) ||
        (curr_n > 0u && (!xeno_lastkv_all_finite_f32(curr_k, curr_n) || !xeno_lastkv_all_finite_f32(curr_v, curr_n)))) {
        return -1;
    }

    double *scratch = (double *)malloc(scratch_bytes);
    if (!scratch) return -2;
    double *num_old = scratch;
    double *num_loc = scratch + (size_t)d_h;
    const double s_d = (double)attn_scale;
    const double dvs = (double)deep_v_scale;
    const uint32_t curr_offset = n_curr - t_q;

    for (uint32_t r = 0u; r < t_q; ++r) {
        const float *qr = q + (size_t)r * d_h;

        /* Segment 1: old (raw shared final-layer K/V, scale folded after reduction) */
        double m_old = -DBL_MAX;
        double l_old = 0.0;
        if (n_old > 0u) {
            memset(num_old, 0, (size_t)d_h * sizeof(double));
            for (uint32_t t = 0u; t < n_old; ++t) {
                double sc = xeno_lastkv_dot_f32(qr, old_k + (size_t)t * d_h, d_h) * s_d;
                if (!isfinite(sc)) { free(scratch); return -1; }
                if (sc > m_old) {
                    double corr = (l_old > 0.0) ? exp(m_old - sc) : 0.0;
                    l_old = l_old * corr + 1.0;
                    xeno_lastkv_scale_add_f32_to_f64(num_old, corr, old_v + (size_t)t * d_h, d_h);
                    m_old = sc;
                } else {
                    double w = exp(sc - m_old);
                    l_old += w;
                    xeno_lastkv_axpy_f32_to_f64(num_old, w, old_v + (size_t)t * d_h, d_h);
                }
            }
        }

        /* Segments 2 + 3: prev (blended) + curr (bottom-right causal) */
        double m_loc = -DBL_MAX;
        double l_loc = 0.0;
        memset(num_loc, 0, (size_t)d_h * sizeof(double));

        for (uint32_t t = 0u; t < n_prev; ++t) {
            double sc = xeno_lastkv_dot_f32(qr, prev_k + (size_t)t * d_h, d_h) * s_d;
            if (!isfinite(sc)) { free(scratch); return -1; }
            if (sc > m_loc) {
                double corr = (l_loc > 0.0) ? exp(m_loc - sc) : 0.0;
                l_loc = l_loc * corr + 1.0;
                xeno_lastkv_scale_add_f32_to_f64(num_loc, corr, prev_v + (size_t)t * d_h, d_h);
                m_loc = sc;
            } else {
                double w = exp(sc - m_loc);
                l_loc += w;
                xeno_lastkv_axpy_f32_to_f64(num_loc, w, prev_v + (size_t)t * d_h, d_h);
            }
        }

        const uint32_t curr_limit = curr_offset + r + 1u;
        for (uint32_t t = 0u; t < curr_limit; ++t) {
            double sc = xeno_lastkv_dot_f32(qr, curr_k + (size_t)t * d_h, d_h) * s_d;
            if (!isfinite(sc)) { free(scratch); return -1; }
            if (sc > m_loc) {
                double corr = (l_loc > 0.0) ? exp(m_loc - sc) : 0.0;
                l_loc = l_loc * corr + 1.0;
                xeno_lastkv_scale_add_f32_to_f64(num_loc, corr, curr_v + (size_t)t * d_h, d_h);
                m_loc = sc;
            } else {
                double w = exp(sc - m_loc);
                l_loc += w;
                xeno_lastkv_axpy_f32_to_f64(num_loc, w, curr_v + (size_t)t * d_h, d_h);
            }
        }

        /* Exact log-sum-exp merge applying deep_v_scale ONLY post-reduction */
        double m_all = m_loc;
        if (l_old > 0.0 && m_old > m_all) m_all = m_old;
        double w_old = (l_old > 0.0) ? exp(m_old - m_all) : 0.0;
        double w_loc = (l_loc > 0.0) ? exp(m_loc - m_all) : 0.0;
        double denom = w_old * l_old + w_loc * l_loc;
        double inv_denom = (denom > 0.0) ? (1.0 / denom) : 0.0;
        double scale_old = w_old * dvs;

        float *out_r = out + (size_t)r * d_h;
        if (l_old > 0.0) {
            for (uint32_t j = 0u; j < d_h; ++j) {
                out_r[j] = (float)((scale_old * num_old[j] + w_loc * num_loc[j]) * inv_denom);
            }
        } else {
            for (uint32_t j = 0u; j < d_h; ++j) {
                out_r[j] = (float)((w_loc * num_loc[j]) * inv_denom);
            }
        }
    }
    free(scratch);
    return 0;
}

/* ============================================================================
 * 4. Exact Memory Accounting (Standard vs LastKV vs LastKV x HKV-L4)
 * ========================================================================== */

typedef struct XenoLastKvMemoryStats {
    uint64_t standard_full_kv_bytes;
    uint64_t lastkv_hot_ring_bytes;
    uint64_t lastkv_cold_deep_bytes;
    uint64_t lastkv_total_bytes;
    double   compression_ratio;
    double   cold_l4_savings_x;
} XenoLastKvMemoryStats;

static inline int xeno_lastkv_memory_stats(
    uint32_t               n_layers,
    uint32_t               n_kv_heads,
    uint32_t               d_h,
    uint32_t               chunk_size,
    uint64_t               seq_len,
    uint32_t               elem_bytes,
    XenoLastKvMemoryStats *out
) {
    if (!out || n_layers == 0u || n_kv_heads == 0u || d_h == 0u || chunk_size == 0u || elem_bytes == 0u) {
        return -1;
    }
    memset(out, 0, sizeof(*out));
    uint64_t bytes_per_tok_layer = 0u;
    uint64_t bptl_all = 0u;
    uint64_t full = 0u;
    uint64_t two_chunk = 0u;
    uint64_t hot_ring = 0u;
    uint64_t cold_deep = 0u;
    if (xeno_lastkv_mul_u64(2u, (uint64_t)n_kv_heads, &bytes_per_tok_layer) != 0 ||
        xeno_lastkv_mul_u64(bytes_per_tok_layer, (uint64_t)d_h, &bytes_per_tok_layer) != 0 ||
        xeno_lastkv_mul_u64(bytes_per_tok_layer, (uint64_t)elem_bytes, &bytes_per_tok_layer) != 0 ||
        xeno_lastkv_mul_u64(bytes_per_tok_layer, (uint64_t)n_layers, &bptl_all) != 0 ||
        xeno_lastkv_mul_u64(bptl_all, seq_len, &full) != 0 ||
        xeno_lastkv_mul_u64(2u, (uint64_t)chunk_size, &two_chunk) != 0) {
        return -2;
    }
    const uint64_t ring_toks = (seq_len < two_chunk) ? seq_len : two_chunk;
    const uint64_t old_toks = (seq_len > (uint64_t)chunk_size) ? (seq_len - (uint64_t)chunk_size) : 0u;
    if (xeno_lastkv_mul_u64(bptl_all, ring_toks, &hot_ring) != 0 ||
        xeno_lastkv_mul_u64(bytes_per_tok_layer, old_toks, &cold_deep) != 0 ||
        hot_ring > UINT64_MAX - cold_deep) {
        return -2;
    }

    out->standard_full_kv_bytes = full;
    out->lastkv_hot_ring_bytes = hot_ring;
    out->lastkv_cold_deep_bytes = cold_deep;
    out->lastkv_total_bytes = hot_ring + cold_deep;
    out->compression_ratio = (out->lastkv_total_bytes > 0u)
        ? ((double)full / (double)out->lastkv_total_bytes)
        : 1.0;
    out->cold_l4_savings_x = (double)n_layers;
    return 0;
}

#if defined(__cplusplus)
}
#endif

#endif /* XENO_LASTKV_H */
