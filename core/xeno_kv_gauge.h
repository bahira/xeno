/*
 * core/xeno_kv_gauge.h — Pre-RoPE Gauge Unwind, Identity-A Value Centering,
 *                        Block-64 Partial-RoPE FWHT & Q3-GAUSS (3.25 bpe) KV Codec
 *
 * SPDX-License-Identifier: MIT
 *
 * Provenance & Measured Evidence (2026-12-30, zero-leakage disjoint calib/test):
 *   - Qwen2.5-0.5B-Instruct (24L, full RoPE, no QK-Norm, k_proj.bias=true):
 *       Q4-SPEAR (4.25 bpe): K 19.49 -> 28.84 dB (+9.35 dB), PPL 261.51 -> 32.10
 *         (FP32 oracle 31.69, delta +0.41), Top-1 37.3% -> 88.9%, Needle 76% -> 100%.
 *       Q2-H8 (2.25 bpe): Post raw PPL 17616.9 -> Post+FWHT (no mu) 1863.5
 *         -> Pre+mu+FWHT64 PPL 69.28 (Top-1 59.9%, Needle 56%), beating
 *         Gaussian 2-bit LSQ (phase_q2: 75.23 PPL, 56.0% Top-1, 48% Needle).
 *   - LiquidAI/LFM2-350M (16L hybrid conv + 6 full-attn, QK-Norm=true):
 *       Q4-SPEAR (4.25 bpe): K 19.83 -> 24.38 dB (+4.55 dB), Top-1 85.2% -> 92.2%.
 *       Q2-H8 (2.25 bpe): K 13.79 vs 13.27 dB (+0.52 dB), Top-1 76.9% vs 72.9%.
 *
 * Explicit Negative Controls (DO NOT violate):
 *   1. DO NOT center K before BITBUCKET sign clustering (kv_cluster_loss.py):
 *      removing the static carrier raises free bits from 46.28 -> 57.21 (Qwen2.5)
 *      and 53.43 -> 60.21 (LFM2).
 *   2. DO NOT use 1.125 bpe E8-240 as a default KV tier without fine-tuning:
 *      degrades Qwen2.5 Q2-H8/E8 PPL 69.28 -> 255.09 (DigAcc 56% -> 32%),
 *      LFM2 Top-1 76.9% -> 57.2%, and scalar CPU decode is 2.86x slower than Q2-H8.
 *   3. DO NOT drop the 1D RoPE carrier sinusoid Re[conj(q)*exp(i*theta*j)*mu_pre]
 *      inside exact XPv4 / THERMO-ATTN-CERT bounds: only NoPE dims cancel in softmax.
 *      (Identity A on Values IS exact: sum_j a_j (v_j - mu_V) + mu_V == sum_j a_j v_j.)
 *      CAVEAT: Identity A requires sum(alpha_j) == 1 over the centered values;
 *      it breaks when learned attention sinks absorb mass (sum(alpha_j) == 1 - alpha_sink).
 *
 * Header-only strict C99, zero external deps (reuses xeno_e8_codec.h,
 * xeno_spear_policy.h, crc32c.h). AVX2 + scalar fallback.
 * -Wall -Wextra -Werror -std=c99 -DNDEBUG -ffp-contract=off safe.
 */

#ifndef XENO_KV_GAUGE_H
#define XENO_KV_GAUGE_H

#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "crc32c.h"
#include "xeno_e8_codec.h"
#include "xeno_spear_policy.h"

#if defined(__AVX2__) && !defined(XENO_FORCE_SCALAR)
#include <immintrin.h>
#define XENO_KVG_USE_AVX2 1
#else
#define XENO_KVG_USE_AVX2 0
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * 1. Split-Half RoPE Apply & Pre-RoPE Gauge Unwind (Partial-RoPE Safe)
 *    On dims [0, rot_dim): paired with half = rot_dim / 2.
 *    On dims [rot_dim, head_dim) (NoPE): copied verbatim (identity).
 *    In-place safe (out == x allowed).
 * ========================================================================== */

static inline int xeno_kv_rope_apply_f32(
    const float *x,
    const float *cos_t,
    const float *sin_t,
    uint32_t     head_dim,
    uint32_t     rot_dim,
    float       *out
) {
    if (!x || !cos_t || !sin_t || !out || head_dim == 0u) return -1;
    if (rot_dim > head_dim || (rot_dim & 1u) != 0u) return -1;
    const uint32_t half = rot_dim >> 1;
    for (uint32_t i = 0u; i < half; ++i) {
        const float x0 = x[i];
        const float x1 = x[i + half];
        const float c0 = cos_t[i];
        const float s0 = sin_t[i];
        const float c1 = cos_t[i + half];
        const float s1 = sin_t[i + half];
        out[i]        = x0 * c0 - x1 * s0;
        out[i + half] = x1 * c1 + x0 * s1;
    }
    if (out != x && rot_dim < head_dim) {
        memcpy(out + rot_dim, x + rot_dim, (size_t)(head_dim - rot_dim) * sizeof(float));
    }
    return 0;
}

static inline int xeno_kv_rope_unwind_f32(
    const float *x,
    const float *cos_t,
    const float *sin_t,
    uint32_t     head_dim,
    uint32_t     rot_dim,
    float       *out
) {
    if (!x || !cos_t || !sin_t || !out || head_dim == 0u) return -1;
    if (rot_dim > head_dim || (rot_dim & 1u) != 0u) return -1;
    const uint32_t half = rot_dim >> 1;
    for (uint32_t i = 0u; i < half; ++i) {
        const float x0 = x[i];
        const float x1 = x[i + half];
        const float c0 = cos_t[i];
        const float s0 = sin_t[i];
        const float c1 = cos_t[i + half];
        const float s1 = sin_t[i + half];
        /* Exact inverse of split-half RoPE when c0==c1 and s0==s1 (standard RoPE) */
        out[i]        = x0 * c0 + x1 * s0;
        out[i + half] = x1 * c1 - x0 * s1;
    }
    if (out != x && rot_dim < head_dim) {
        memcpy(out + rot_dim, x + rot_dim, (size_t)(head_dim - rot_dim) * sizeof(float));
    }
    return 0;
}

/* ============================================================================
 * 2. Streaming FP64 Carrier Mean Accumulator (mu_K_pre, mu_NoPE, mu_V)
 * ========================================================================== */

typedef struct {
    double   *sum;
    uint64_t  count;
    uint32_t  dim;
} XenoKvMeanAccum;

static inline int xeno_kv_mean_accum_init(XenoKvMeanAccum *acc, uint32_t dim) {
    if (!acc || dim == 0u) return -1;
    memset(acc, 0, sizeof(*acc));
    acc->sum = (double *)calloc((size_t)dim, sizeof(double));
    if (!acc->sum) return -2;
    acc->dim = dim;
    return 0;
}

static inline void xeno_kv_mean_accum_free(XenoKvMeanAccum *acc) {
    if (!acc) return;
    free(acc->sum);
    memset(acc, 0, sizeof(*acc));
}

static inline int xeno_kv_mean_accum_add(XenoKvMeanAccum *acc, const float *row) {
    if (!acc || !acc->sum || !row) return -1;
    for (uint32_t j = 0u; j < acc->dim; ++j) {
        acc->sum[j] += (double)row[j];
    }
    acc->count++;
    return 0;
}

static inline int xeno_kv_mean_accum_finalize(const XenoKvMeanAccum *acc, float *mu_out) {
    if (!acc || !acc->sum || !mu_out || acc->count == 0u) return -1;
    const double inv_n = 1.0 / (double)acc->count;
    for (uint32_t j = 0u; j < acc->dim; ++j) {
        mu_out[j] = (float)(acc->sum[j] * inv_n);
    }
    return 0;
}

/* ============================================================================
 * 3. Centering & Identity-A Deferred Value Carrier Restore (AVX2 + Scalar)
 *    Identity A: sum_j a_j (v_j - mu_V) + mu_V == sum_j a_j v_j
 * ========================================================================== */

static inline void xeno_kv_sub_mean_f32(const float *x, const float *mu, uint32_t dim, float *out) {
    uint32_t j = 0u;
#if XENO_KVG_USE_AVX2
    for (; j + 8u <= dim; j += 8u) {
        _mm256_storeu_ps(out + j, _mm256_sub_ps(_mm256_loadu_ps(x + j), _mm256_loadu_ps(mu + j)));
    }
#endif
    for (; j < dim; ++j) out[j] = x[j] - mu[j];
}

static inline void xeno_kv_add_mean_f32(const float *x, const float *mu, uint32_t dim, float *out) {
    uint32_t j = 0u;
#if XENO_KVG_USE_AVX2
    for (; j + 8u <= dim; j += 8u) {
        _mm256_storeu_ps(out + j, _mm256_add_ps(_mm256_loadu_ps(x + j), _mm256_loadu_ps(mu + j)));
    }
#endif
    for (; j < dim; ++j) out[j] = x[j] + mu[j];
}

/* In-place deferred restore on attention output [n_q, head_dim] using GQA mu_V [n_kv, head_dim]. */
static inline int xeno_kv_identity_a_restore_f32(
    float       *attn_out,
    const float *mu_v_kv,
    uint32_t     n_q,
    uint32_t     n_kv,
    uint32_t     head_dim
) {
    if (!attn_out || !mu_v_kv || n_q == 0u || n_kv == 0u || head_dim == 0u) return -1;
    if ((n_q % n_kv) != 0u) return -1;
    const uint32_t gqa = n_q / n_kv;
    for (uint32_t h = 0u; h < n_q; ++h) {
        const uint32_t kv = h / gqa;
        float *dst = attn_out + (size_t)h * (size_t)head_dim;
        xeno_kv_add_mean_f32(dst, mu_v_kv + (size_t)kv * (size_t)head_dim, head_dim, dst);
    }
    return 0;
}

/* ============================================================================
 * 4. Block-B Partial-RoPE Decoupled Orthonormal FWHT (+ optional Rademacher)
 *    Keeping block_size == 64 aligns with both Q4-SPEAR/Q2-H8 G=64 groups and
 *    Partial-RoPE boundaries (e.g. Qwen4 64 RoPE + 192 NoPE, CSA2 64 RoPE + 448 NoPE).
 * ========================================================================== */

static inline int xeno_kv_block_rot_fwd_f32(
    float    *buf,
    uint32_t  n_rows,
    uint32_t  head_dim,
    uint32_t  block_size,
    uint64_t  seed
) {
    if (!buf || n_rows == 0u || head_dim == 0u || block_size == 0u) return -1;
    if ((block_size & (block_size - 1u)) != 0u || (head_dim % block_size) != 0u) return -1;
    for (uint32_t r = 0u; r < n_rows; ++r) {
        float *row = buf + (size_t)r * (size_t)head_dim;
        for (uint32_t off = 0u; off < head_dim; off += block_size) {
            if (seed != 0u) {
                xeno_rademacher_flip_f32(row + off, block_size, seed ^ (uint64_t)off);
            }
            if (xeno_fwht_inplace_f32(row + off, block_size) != 0) return -2;
        }
    }
    return 0;
}

static inline int xeno_kv_block_rot_inv_f32(
    float    *buf,
    uint32_t  n_rows,
    uint32_t  head_dim,
    uint32_t  block_size,
    uint64_t  seed
) {
    if (!buf || n_rows == 0u || head_dim == 0u || block_size == 0u) return -1;
    if ((block_size & (block_size - 1u)) != 0u || (head_dim % block_size) != 0u) return -1;
    for (uint32_t r = 0u; r < n_rows; ++r) {
        float *row = buf + (size_t)r * (size_t)head_dim;
        for (uint32_t off = 0u; off < head_dim; off += block_size) {
            if (xeno_fwht_inplace_f32(row + off, block_size) != 0) return -2;
            if (seed != 0u) {
                xeno_rademacher_flip_f32(row + off, block_size, seed ^ (uint64_t)off);
            }
        }
    }
    return 0;
}

/* ============================================================================
 * 4b. U(1) RoPE Prefix Gauge Shift (Cartridge / K=V Zero-Reprefill Compose)
 *     Shifts ONLY split-half RoPE prefix [0, rot_dim) by +delta_pos while
 *     leaving suffix [rot_dim, head_dim) (NoPE or fused K=V value payload)
 *     100% bit-for-bit untouched. Supports proportional RoPE (rope_dim_full >
 *     rot_dim, e.g. Gemma 4 K=V: head_dim=640, rot_dim=128, rope_dim_full=512).
 *     In-place safe (rows_out == rows_in allowed).
 * ========================================================================== */

static inline int xeno_kv_shift_rope_prefix_f32(
    const float *rows_in,
    uint32_t     n_rows,
    uint32_t     head_dim,
    uint32_t     rot_dim,
    uint32_t     rope_dim_full,
    double       freq_base,
    int64_t      delta_pos,
    float       *rows_out
) {
    if (!rows_in || !rows_out || head_dim == 0u) return -1;
    if (rot_dim > head_dim || (rot_dim & 1u) != 0u) return -1;
    if (!(freq_base > 0.0) || !isfinite(freq_base)) return -1;
    const uint32_t denom = (rope_dim_full == 0u) ? rot_dim : rope_dim_full;
    if (rot_dim > 0u && denom < rot_dim) return -1;
    if (n_rows == 0u) return 0;

    if (delta_pos == 0 || rot_dim == 0u) {
        if (rows_out != rows_in) {
            memcpy(rows_out, rows_in, (size_t)n_rows * (size_t)head_dim * sizeof(float));
        }
        return 0;
    }

    const uint32_t half = rot_dim >> 1;
    double cos_stack[512];
    double sin_stack[512];
    double *cos_t = cos_stack;
    double *sin_t = sin_stack;
    int heap_trig = 0;
    if (half > 512u) {
        cos_t = (double *)malloc((size_t)half * sizeof(double));
        sin_t = (double *)malloc((size_t)half * sizeof(double));
        if (!cos_t || !sin_t) {
            free(cos_t);
            free(sin_t);
            return -2;
        }
        heap_trig = 1;
    }

    const double inv_denom = -2.0 / (double)denom;
    const double dpos = (double)delta_pos;
    for (uint32_t j = 0u; j < half; ++j) {
        const double inv_freq = pow(freq_base, (double)j * inv_denom);
        const double theta = dpos * inv_freq;
        cos_t[j] = cos(theta);
        sin_t[j] = sin(theta);
    }

    const size_t suffix_bytes = (size_t)(head_dim - rot_dim) * sizeof(float);
    for (uint32_t r = 0u; r < n_rows; ++r) {
        const float *src = rows_in + (size_t)r * (size_t)head_dim;
        float *dst = rows_out + (size_t)r * (size_t)head_dim;
        for (uint32_t j = 0u; j < half; ++j) {
            const double x0 = (double)src[j];
            const double x1 = (double)src[j + half];
            const double c = cos_t[j];
            const double s = sin_t[j];
            dst[j]        = (float)(x0 * c - x1 * s);
            dst[j + half] = (float)(x0 * s + x1 * c);
        }
        if (dst != src && suffix_bytes > 0u) {
            memcpy(dst + rot_dim, src + rot_dim, suffix_bytes);
        }
    }

    if (heap_trig) {
        free(cos_t);
        free(sin_t);
    }
    return 0;
}

static inline int xeno_kv_shift_rope_prefix_rot_f32(
    const float *rows_in,
    uint32_t     n_rows,
    uint32_t     head_dim,
    uint32_t     rot_dim,
    uint32_t     rope_dim_full,
    double       freq_base,
    int64_t      delta_pos,
    uint32_t     rot_block,
    uint64_t     rot_seed,
    float       *rows_out
) {
    if (rot_block == 0u) {
        return xeno_kv_shift_rope_prefix_f32(
            rows_in, n_rows, head_dim, rot_dim, rope_dim_full, freq_base, delta_pos, rows_out
        );
    }
    if (!rows_in || !rows_out || head_dim == 0u) return -1;
    if (rot_dim > head_dim || (rot_dim & 1u) != 0u) return -1;
    if (!(freq_base > 0.0) || !isfinite(freq_base)) return -1;
    if ((rot_block & (rot_block - 1u)) != 0u || (rot_dim % rot_block) != 0u) return -1;
    const uint32_t denom = (rope_dim_full == 0u) ? rot_dim : rope_dim_full;
    if (rot_dim > 0u && denom < rot_dim) return -1;
    if (n_rows == 0u) return 0;

    if (delta_pos == 0 || rot_dim == 0u) {
        if (rows_out != rows_in) {
            memcpy(rows_out, rows_in, (size_t)n_rows * (size_t)head_dim * sizeof(float));
        }
        return 0;
    }

    float scratch_stack[1024];
    float *scratch = scratch_stack;
    int heap_scr = 0;
    if (rot_dim > 1024u) {
        scratch = (float *)malloc((size_t)rot_dim * sizeof(float));
        if (!scratch) return -2;
        heap_scr = 1;
    }

    const size_t prefix_bytes = (size_t)rot_dim * sizeof(float);
    const size_t suffix_bytes = (size_t)(head_dim - rot_dim) * sizeof(float);
    int rc = 0;
    for (uint32_t r = 0u; r < n_rows; ++r) {
        const float *src = rows_in + (size_t)r * (size_t)head_dim;
        float *dst = rows_out + (size_t)r * (size_t)head_dim;
        memcpy(scratch, src, prefix_bytes);
        rc = xeno_kv_block_rot_inv_f32(scratch, 1u, rot_dim, rot_block, rot_seed);
        if (rc != 0) break;
        rc = xeno_kv_shift_rope_prefix_f32(
            scratch, 1u, rot_dim, rot_dim, rope_dim_full, freq_base, delta_pos, scratch
        );
        if (rc != 0) break;
        rc = xeno_kv_block_rot_fwd_f32(scratch, 1u, rot_dim, rot_block, rot_seed);
        if (rc != 0) break;
        memcpy(dst, scratch, prefix_bytes);
        if (dst != src && suffix_bytes > 0u) {
            memcpy(dst + rot_dim, src + rot_dim, suffix_bytes);
        }
    }

    if (heap_scr) free(scratch);
    return rc;
}

/* ============================================================================
 * 5. XENO_KV_Q3_GAUSS — 3.25 bpe Optimal 8-Level Gaussian Lloyd-Max (G=64, 26 B)
 *    Bridges Q4-SPEAR (4.25 bpe) and Q2-H8 (2.25 bpe).
 * ========================================================================== */

#define XENO_KVG_Q3_GROUP 64u

typedef struct {
    uint16_t d_f16;
    uint8_t  ql[XENO_KVG_Q3_GROUP / 4u]; /* 16 B: low 2 bits */
    uint8_t  qh[XENO_KVG_Q3_GROUP / 8u]; /*  8 B: high 1 bit */
} XenoKvQ3Block; /* 26 bytes / 64 elems = 3.25 bpe */

static inline void xeno_kv_q3_pack_block_f32(const float in[64], XenoKvQ3Block *blk) {
    static const float LEVELS[8] = {
        -2.1519457f, -1.3439092f, -0.7560052f, -0.2450942f,
         0.2450942f,  0.7560052f,  1.3439092f,  2.1519457f
    };
    static const float BOUNDS[7] = {
        -1.7479274f, -1.0499572f, -0.5005497f, 0.0f,
         0.5005497f,  1.0499572f,  1.7479274f
    };
    memset(blk->ql, 0, sizeof(blk->ql));
    memset(blk->qh, 0, sizeof(blk->qh));
    double amax = 0.0;
    for (uint32_t j = 0u; j < 64u; ++j) {
        if (!isfinite(in[j])) continue;
        const double a = fabs((double)in[j]);
        if (a > amax) amax = a;
    }
    if (amax == 0.0) {
        blk->d_f16 = 0u;
        return;
    }
    const double inv_amax = 1.0 / amax;
    double sum2 = 0.0;
    for (uint32_t j = 0u; j < 64u; ++j) {
        const double u = isfinite(in[j]) ? ((double)in[j] * inv_amax) : 0.0;
        sum2 += u * u;
    }
    const double sigma_u = sqrt(sum2 * (1.0 / 64.0));
    const double inv_su = (sigma_u > 1e-12) ? (1.0 / sigma_u) : 0.0;

    double sxq_u = 0.0, sq2 = 0.0;
    for (uint32_t j = 0u; j < 64u; ++j) {
        const double u = isfinite(in[j]) ? ((double)in[j] * inv_amax) : 0.0;
        const double z = u * inv_su;
        uint32_t q = 0u;
        if (z >= (double)BOUNDS[3]) {
            q = 4u;
            if (z >= (double)BOUNDS[5]) q = (z >= (double)BOUNDS[6]) ? 7u : 6u;
            else if (z >= (double)BOUNDS[4]) q = 5u;
        } else {
            if (z >= (double)BOUNDS[1]) q = (z >= (double)BOUNDS[2]) ? 3u : 2u;
            else if (z >= (double)BOUNDS[0]) q = 1u;
        }
        const double lv = (double)LEVELS[q];
        sxq_u += u * lv;
        sq2 += lv * lv;
        blk->ql[j >> 2] |= (uint8_t)((q & 3u) << ((j & 3u) << 1));
        if (q & 4u) blk->qh[j >> 3] |= (uint8_t)(1u << (j & 7u));
    }
    double d = (sq2 > 1e-12) ? ((sxq_u / sq2) * amax) : 0.0;
    if (!isfinite(d)) d = 0.0;
    else if (d > 65504.0) d = 65504.0;
    else if (d < -65504.0) d = -65504.0;
    blk->d_f16 = xeno_h8_f32_to_f16((float)d);
}

static inline void xeno_kv_q3_unpack_block_f32(const XenoKvQ3Block *blk, float out[64]) {
    static const float LEVELS[8] = {
        -2.1519457f, -1.3439092f, -0.7560052f, -0.2450942f,
         0.2450942f,  0.7560052f,  1.3439092f,  2.1519457f
    };
    const float d = xeno_h8_f16_to_f32(blk->d_f16);
    for (uint32_t j = 0u; j < 64u; ++j) {
        const uint32_t lo = (uint32_t)((blk->ql[j >> 2] >> ((j & 3u) << 1)) & 3u);
        const uint32_t hi = (uint32_t)((blk->qh[j >> 3] >> (j & 7u)) & 1u);
        out[j] = d * LEVELS[lo | (hi << 2)];
    }
}

/* ============================================================================
 * 5b. XENO_KV_FP4_E2M1_G16 — 4.50 bpe IEEE FP4 E2M1 + Unsigned 7-bit E4M3 Scale
 *     Clean-room inspired by Mia 0184; composable with Identity-A mu + FWHT64.
 *     Layout: 1 B scale_e4m3 (codes 0..127 -> FP16 (c<<7) * 256.0f in [0, 480])
 *             + 8 B packed nibbles (lo = even lane, hi = odd lane) = 9 B / 16.
 * ========================================================================== */

#define XENO_KVG_FP4_G16_GROUP 16u

typedef struct {
    uint8_t scale_e4m3;
    uint8_t nibbles[8];
} XenoKvFp4G16Block; /* 9 bytes / 16 elems = 4.50 bpe */

static inline float xeno_kv_e2m1_dequant_f32(uint8_t nib) {
    const uint32_t m = (uint32_t)(nib & 7u);
    const uint32_t mag = (m <= 1u)
        ? (m * 0x3F000000u)
        : (((126u + (m >> 1)) << 23) | ((m & 1u) << 22));
    const uint32_t bits = mag | (((uint32_t)(nib & 8u)) << 28);
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline uint8_t xeno_kv_e2m1_quant_u8(float x) {
    if (!(x == x) || x == 0.0f) return 0u;
    const uint8_t sign = (x < 0.0f) ? 8u : 0u;
    const float a = fabsf(x);
    uint8_t m;
    if (a < 0.25f)      m = 0u;
    else if (a < 0.75f) m = 1u;
    else if (a < 1.25f) m = 2u;
    else if (a < 1.75f) m = 3u;
    else if (a < 2.5f)  m = 4u;
    else if (a < 3.5f)  m = 5u;
    else if (a < 5.0f)  m = 6u;
    else                m = 7u;
    return (m == 0u) ? 0u : (uint8_t)(sign | m);
}

static inline float xeno_kv_e4m3_scale_unpack_f32(uint8_t c) {
    const uint16_t hbits = (uint16_t)((c & 0x7Fu) << 7);
    return xeno_h8_f16_to_f32(hbits) * 256.0f;
}

static inline uint8_t xeno_kv_e4m3_scale_pack_u8(float s) {
    if (!(s == s) || s <= 0.0f) return 0u;
    if (!isfinite(s) || s >= 480.0f) return 127u;
    uint32_t lo = 1u;
    uint32_t hi = 127u;
    while (lo < hi) {
        const uint32_t mid = (lo + hi) >> 1;
        if (xeno_kv_e4m3_scale_unpack_f32((uint8_t)mid) < s) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    if (hi == 1u) return 1u;
    const float v_lo = xeno_kv_e4m3_scale_unpack_f32((uint8_t)(hi - 1u));
    const float v_hi = xeno_kv_e4m3_scale_unpack_f32((uint8_t)hi);
    return ((s - v_lo) <= (v_hi - s)) ? (uint8_t)(hi - 1u) : (uint8_t)hi;
}

/* Note: NaN lanes encode to 0.0f (code 0); +/-Inf lanes saturate scale to 480.0f and magnitude to +/-6.0f. */
static inline void xeno_kv_fp4_g16_pack_block_f32(const float in16[16], XenoKvFp4G16Block *out) {
    float amax = 0.0f;
    for (uint32_t j = 0u; j < 16u; ++j) {
        const float a = fabsf(in16[j]);
        if (a > amax) amax = a;
    }
    const uint8_t scale_code = xeno_kv_e4m3_scale_pack_u8(amax / 6.0f);
    const float sc = xeno_kv_e4m3_scale_unpack_f32(scale_code);
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    out->scale_e4m3 = scale_code;
    for (uint32_t b = 0u; b < 8u; ++b) {
        const uint8_t lo = xeno_kv_e2m1_quant_u8(in16[2u * b] * inv);
        const uint8_t hi = xeno_kv_e2m1_quant_u8(in16[2u * b + 1u] * inv);
        out->nibbles[b] = (uint8_t)((lo & 0x0Fu) | ((hi & 0x0Fu) << 4));
    }
}

static inline void xeno_kv_fp4_g16_unpack_block_f32(const XenoKvFp4G16Block *blk, float out16[16]) {
    const float sc = xeno_kv_e4m3_scale_unpack_f32(blk->scale_e4m3);
    for (uint32_t b = 0u; b < 8u; ++b) {
        const uint8_t byte = blk->nibbles[b];
        out16[2u * b]      = xeno_kv_e2m1_dequant_f32((uint8_t)(byte & 0x0Fu)) * sc;
        out16[2u * b + 1u] = xeno_kv_e2m1_dequant_f32((uint8_t)((byte >> 4) & 0x0Fu)) * sc;
    }
}

/* ============================================================================
 * 6. Unified Gauge + Block-FWHT64 + XENO Codec Round-Trip Helper
 * ========================================================================== */

typedef enum {
    XENO_KV_CODEC_FP16         = 0, /* 16.00 bpe */
    XENO_KV_CODEC_Q4_SPEAR     = 1, /*  4.25 bpe (xeno_spear_policy.h) */
    XENO_KV_CODEC_Q3_GAUSS     = 2, /*  3.25 bpe (XenoKvQ3Block) */
    XENO_KV_CODEC_Q2_SPEAR     = 3, /*  2.25 bpe RMS scale (xeno_spear_policy.h) */
    XENO_KV_CODEC_Q2_SPEAR_LSQ = 4, /*  2.25 bpe LSQ scale */
    XENO_KV_CODEC_Q2_H8        = 5, /*  2.25 bpe H8 lattice (xeno_e8_codec.h) */
    XENO_KV_CODEC_FP4_E2M1_G16 = 6  /*  4.50 bpe FP4 E2M1 + E4M3 scale (XenoKvFp4G16Block) */
} XenoKvCodecId;

static inline double xeno_kv_codec_bpe(int codec_id) {
    switch (codec_id) {
        case XENO_KV_CODEC_FP16:         return 16.00;
        case XENO_KV_CODEC_Q4_SPEAR:     return  4.25;
        case XENO_KV_CODEC_Q3_GAUSS:     return  3.25;
        case XENO_KV_CODEC_Q2_SPEAR:     return  2.25;
        case XENO_KV_CODEC_Q2_SPEAR_LSQ: return  2.25;
        case XENO_KV_CODEC_Q2_H8:        return  2.25;
        case XENO_KV_CODEC_FP4_E2M1_G16: return  4.50;
        default:                         return  0.00;
    }
}

static inline int xeno_kv_mul_size(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > SIZE_MAX / a) return -1;
    *out = a * b;
    return 0;
}

/* Round-trips [n_rows, head_dim] through:
 *   (optional) subtract mu -> (optional) block FWHT/Rademacher -> quant/dequant
 *   -> (optional) inverse block FWHT/Rademacher -> (optional) restore mu.
 * Pass restore_mu=0 for Identity-A Value paths (restore once after attn @ V). */
static inline int xeno_kv_gauge_quant_dequant_f32(
    const float *in,
    const float *mu,
    float       *out,
    uint32_t     n_rows,
    uint32_t     head_dim,
    int          codec_id,
    uint32_t     rot_block,
    uint64_t     rot_seed,
    int          restore_mu
) {
    if (!in || !out || n_rows == 0u || head_dim == 0u) return -1;
    if (codec_id == XENO_KV_CODEC_FP4_E2M1_G16) {
        if ((head_dim % 16u) != 0u) return -1;
    } else if (codec_id != XENO_KV_CODEC_FP16 && (head_dim % 64u) != 0u) {
        return -1;
    }
    if (rot_block != 0u && ((rot_block & (rot_block - 1u)) != 0u || (head_dim % rot_block) != 0u)) {
        return -1;
    }
    size_t total = 0u, total_bytes = 0u;
    if (xeno_kv_mul_size((size_t)n_rows, (size_t)head_dim, &total) != 0 ||
        xeno_kv_mul_size(total, sizeof(float), &total_bytes) != 0) {
        return -2;
    }
    float *work = (float *)malloc(total_bytes);
    if (!work) return -2;

    if (mu) {
        for (uint32_t r = 0u; r < n_rows; ++r) {
            xeno_kv_sub_mean_f32(in + (size_t)r * head_dim, mu, head_dim, work + (size_t)r * head_dim);
        }
    } else {
        memcpy(work, in, total_bytes);
    }

    if (rot_block != 0u) {
        if (xeno_kv_block_rot_fwd_f32(work, n_rows, head_dim, rot_block, rot_seed) != 0) {
            free(work);
            return -3;
        }
    }

    if (codec_id == XENO_KV_CODEC_FP16) {
        for (size_t i = 0u; i < total; ++i) {
            out[i] = xeno_h8_f16_to_f32(xeno_h8_f32_to_f16(work[i]));
        }
    } else if (codec_id == XENO_KV_CODEC_Q4_SPEAR) {
        for (size_t g = 0u; g < total; g += 64u) {
            float amax = 0.0f;
            for (uint32_t j = 0u; j < 64u; ++j) {
                const float a = fabsf(work[g + j]);
                if (a > amax) amax = a;
            }
            const float sc = xeno_h8_f16_to_f32(xeno_h8_f32_to_f16(amax));
            const float inv = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
            for (uint32_t j = 0u; j < 64u; ++j) {
                const uint8_t nib = xeno_spear_quant4_norm_u8(work[g + j], inv);
                out[g + j] = xeno_spear_dequant4_norm_f32(nib, sc);
            }
        }
    } else if (codec_id == XENO_KV_CODEC_Q3_GAUSS) {
        for (size_t g = 0u; g < total; g += 64u) {
            XenoKvQ3Block blk;
            xeno_kv_q3_pack_block_f32(work + g, &blk);
            xeno_kv_q3_unpack_block_f32(&blk, out + g);
        }
    } else if (codec_id == XENO_KV_CODEC_Q2_SPEAR || codec_id == XENO_KV_CODEC_Q2_SPEAR_LSQ) {
        for (size_t g = 0u; g < total; g += 64u) {
            float s2 = 0.0f;
            for (uint32_t j = 0u; j < 64u; ++j) s2 += work[g + j] * work[g + j];
            const float rms = sqrtf(s2 * (1.0f / 64.0f));
            const float inv = (rms > 1e-12f) ? (1.0f / rms) : 0.0f;
            if (codec_id == XENO_KV_CODEC_Q2_SPEAR) {
                const float sc = xeno_h8_f16_to_f32(xeno_h8_f32_to_f16(rms));
                for (uint32_t j = 0u; j < 64u; ++j) {
                    const uint8_t q = xeno_spear_quant2_rms_u8(work[g + j], inv);
                    out[g + j] = xeno_spear_dequant2_rms_f32(q, sc);
                }
            } else {
                uint8_t qs[64];
                float sxq = 0.0f, sq2 = 0.0f;
                for (uint32_t j = 0u; j < 64u; ++j) {
                    const uint8_t q = xeno_spear_quant2_rms_u8(work[g + j], inv);
                    qs[j] = q;
                    const float lv = xeno_spear_dequant2_rms_f32(q, 1.0f);
                    sxq += work[g + j] * lv;
                    sq2 += lv * lv;
                }
                const float d = xeno_h8_f16_to_f32(xeno_h8_f32_to_f16(sq2 > 1e-12f ? sxq / sq2 : 0.0f));
                for (uint32_t j = 0u; j < 64u; ++j) {
                    out[g + j] = xeno_spear_dequant2_rms_f32(qs[j], d);
                }
            }
        }
    } else if (codec_id == XENO_KV_CODEC_Q2_H8) {
        XenoH8Lut lut;
        xeno_h8_init_lut(&lut);
        const uint32_t n_grp = head_dim / XENO_H8_GROUP;
        const uint32_t n_blk = head_dim / 8u;
        size_t c_elems = 0u, c_bytes = 0u, s_elems = 0u, s_bytes = 0u;
        if (xeno_kv_mul_size((size_t)n_rows, (size_t)n_blk, &c_elems) != 0 ||
            xeno_kv_mul_size(c_elems, sizeof(uint16_t), &c_bytes) != 0 ||
            xeno_kv_mul_size((size_t)n_rows, (size_t)n_grp, &s_elems) != 0 ||
            xeno_kv_mul_size(s_elems, sizeof(uint16_t), &s_bytes) != 0) {
            free(work);
            return -2;
        }
        uint16_t *codes = (uint16_t *)malloc(c_bytes);
        uint16_t *scales = (uint16_t *)malloc(s_bytes);
        if (!codes || !scales) {
            free(codes);
            free(scales);
            free(work);
            return -2;
        }
        xeno_h8_pack_matrix_plain(&lut, work, n_rows, head_dim, codes, scales);
        for (uint32_t r = 0u; r < n_rows; ++r) {
            xeno_h8_unpack_row(
                &lut,
                codes + (size_t)r * (size_t)n_blk,
                scales + (size_t)r * (size_t)n_grp,
                head_dim,
                out + (size_t)r * (size_t)head_dim
            );
        }
        free(codes);
        free(scales);
    } else if (codec_id == XENO_KV_CODEC_FP4_E2M1_G16) {
        for (size_t g = 0u; g < total; g += 16u) {
            XenoKvFp4G16Block blk;
            xeno_kv_fp4_g16_pack_block_f32(work + g, &blk);
            xeno_kv_fp4_g16_unpack_block_f32(&blk, out + g);
        }
    } else {
        free(work);
        return -4;
    }

    if (rot_block != 0u) {
        if (xeno_kv_block_rot_inv_f32(out, n_rows, head_dim, rot_block, rot_seed) != 0) {
            free(work);
            return -3;
        }
    }
    if (mu && restore_mu) {
        for (uint32_t r = 0u; r < n_rows; ++r) {
            xeno_kv_add_mean_f32(out + (size_t)r * head_dim, mu, head_dim, out + (size_t)r * head_dim);
        }
    }
    free(work);
    return 0;
}

/* ============================================================================
 * 7. Hostile-Input-Safe XGV1 Calibration Blob Format (CRC32C Verified)
 *    Header (24 B, little-endian):
 *      [0..3]   magic   = "XGV1"
 *      [4..7]   version = 1
 *      [8..11]  n_rec   = number of layer records
 *      [12..15] flags   = bit0: has_mu_k, bit1: has_mu_v
 *      [16..19] pay_len = payload byte length following header
 *      [20..23] pay_crc = CRC32C(payload[0..pay_len])
 *    Each record:
 *      [int32 layer_id][uint32 n_kv][uint32 head_dim]
 *      [float mu_k[n_kv*head_dim] if bit0]
 *      [float mu_v[n_kv*head_dim] if bit1]
 * ========================================================================== */

#define XENO_XGV1_MAGIC   0x31564758u /* "XGV1" LE */
#define XENO_XGV1_VERSION 1u
#define XENO_XGV1_FLAG_K  1u
#define XENO_XGV1_FLAG_V  2u
#define XENO_XGV1_HDR_SZ  24u
#define XENO_XGV1_REC_HDR 12u
#define XENO_XGV1_MAX_REC 4096u
#define XENO_XGV1_MAX_DIM 16384u

typedef struct {
    int32_t   layer_id;
    uint32_t  n_kv;
    uint32_t  head_dim;
    float    *mu_k; /* NULL if bit0 unset */
    float    *mu_v; /* NULL if bit1 unset */
} XenoXgv1Record;

typedef struct {
    uint32_t        n_records;
    uint32_t        flags;
    XenoXgv1Record *records;
} XenoXgv1Table;

static inline void xeno_xgv1_wr_u32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static inline uint32_t xeno_xgv1_rd_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline void xeno_xgv1_free(XenoXgv1Table *tbl) {
    if (!tbl) return;
    if (tbl->records) {
        for (uint32_t i = 0u; i < tbl->n_records; ++i) {
            free(tbl->records[i].mu_k);
            free(tbl->records[i].mu_v);
        }
        free(tbl->records);
    }
    memset(tbl, 0, sizeof(*tbl));
}

static inline int xeno_xgv1_serialize(
    const XenoXgv1Table *tbl,
    uint8_t            **out_buf,
    size_t              *out_len
) {
    if (!tbl || !out_buf || !out_len) return -1;
    if (tbl->n_records > XENO_XGV1_MAX_REC) return -1;
    if (tbl->n_records > 0u && !tbl->records) return -1;
    const uint32_t flags = tbl->flags & (XENO_XGV1_FLAG_K | XENO_XGV1_FLAG_V);
    if (tbl->flags != flags) return -1;

    size_t pay_len = 0u;
    for (uint32_t i = 0u; i < tbl->n_records; ++i) {
        const XenoXgv1Record *rec = &tbl->records[i];
        if (rec->n_kv == 0u || rec->head_dim == 0u || rec->n_kv > XENO_XGV1_MAX_DIM || rec->head_dim > XENO_XGV1_MAX_DIM) {
            return -2;
        }
        const size_t ne = (size_t)rec->n_kv * (size_t)rec->head_dim;
        if (ne > (SIZE_MAX / (2u * sizeof(float)))) return -2;
        const size_t fb = ne * sizeof(float);
        size_t rb = XENO_XGV1_REC_HDR;
        if (flags & XENO_XGV1_FLAG_K) {
            if (!rec->mu_k) return -2;
            for (size_t j = 0u; j < ne; ++j) {
                if (!isfinite(rec->mu_k[j])) return -7;
            }
            rb += fb;
        }
        if (flags & XENO_XGV1_FLAG_V) {
            if (!rec->mu_v) return -2;
            for (size_t j = 0u; j < ne; ++j) {
                if (!isfinite(rec->mu_v[j])) return -7;
            }
            rb += fb;
        }
        if (pay_len > (size_t)UINT32_MAX - rb) return -2;
        pay_len += rb;
    }

    uint8_t *buf = (uint8_t *)malloc((size_t)XENO_XGV1_HDR_SZ + pay_len);
    if (!buf) return -3;
    size_t off = XENO_XGV1_HDR_SZ;
    for (uint32_t i = 0u; i < tbl->n_records; ++i) {
        const XenoXgv1Record *rec = &tbl->records[i];
        const size_t fb = (size_t)rec->n_kv * (size_t)rec->head_dim * sizeof(float);
        xeno_xgv1_wr_u32(buf + off + 0u, (uint32_t)rec->layer_id);
        xeno_xgv1_wr_u32(buf + off + 4u, rec->n_kv);
        xeno_xgv1_wr_u32(buf + off + 8u, rec->head_dim);
        off += XENO_XGV1_REC_HDR;
        if (flags & XENO_XGV1_FLAG_K) {
            memcpy(buf + off, rec->mu_k, fb);
            off += fb;
        }
        if (flags & XENO_XGV1_FLAG_V) {
            memcpy(buf + off, rec->mu_v, fb);
            off += fb;
        }
    }
    if (!crc32c_ready) crc32c_init();
    const uint32_t crc = (pay_len > 0u) ? crc32c(0u, buf + XENO_XGV1_HDR_SZ, pay_len) : 0u;
    xeno_xgv1_wr_u32(buf + 0u,  XENO_XGV1_MAGIC);
    xeno_xgv1_wr_u32(buf + 4u,  XENO_XGV1_VERSION);
    xeno_xgv1_wr_u32(buf + 8u,  tbl->n_records);
    xeno_xgv1_wr_u32(buf + 12u, flags);
    xeno_xgv1_wr_u32(buf + 16u, (uint32_t)pay_len);
    xeno_xgv1_wr_u32(buf + 20u, crc);

    *out_buf = buf;
    *out_len = (size_t)XENO_XGV1_HDR_SZ + pay_len;
    return 0;
}

static inline int xeno_xgv1_deserialize(
    const uint8_t *buf,
    size_t         len,
    XenoXgv1Table *out_tbl
) {
    if (!buf || !out_tbl || len < XENO_XGV1_HDR_SZ) return -1;
    memset(out_tbl, 0, sizeof(*out_tbl));

    const uint32_t magic   = xeno_xgv1_rd_u32(buf + 0u);
    const uint32_t version = xeno_xgv1_rd_u32(buf + 4u);
    const uint32_t n_rec   = xeno_xgv1_rd_u32(buf + 8u);
    const uint32_t flags   = xeno_xgv1_rd_u32(buf + 12u);
    const uint32_t pay_len = xeno_xgv1_rd_u32(buf + 16u);
    const uint32_t pay_crc = xeno_xgv1_rd_u32(buf + 20u);

    if (magic != XENO_XGV1_MAGIC || version != XENO_XGV1_VERSION) return -2;
    if (n_rec > XENO_XGV1_MAX_REC) return -2;
    if ((flags & ~(XENO_XGV1_FLAG_K | XENO_XGV1_FLAG_V)) != 0u) return -2;
    if ((size_t)pay_len != len - XENO_XGV1_HDR_SZ) return -3;

    if (!crc32c_ready) crc32c_init();
    const uint32_t got_crc = (pay_len > 0u) ? crc32c(0u, buf + XENO_XGV1_HDR_SZ, pay_len) : 0u;
    if (got_crc != pay_crc) return -4;

    if (n_rec == 0u) {
        if (pay_len != 0u) return -5;
        out_tbl->flags = flags;
        return 0;
    }

    XenoXgv1Record *recs = (XenoXgv1Record *)calloc((size_t)n_rec, sizeof(XenoXgv1Record));
    if (!recs) return -6;
    out_tbl->records = recs;
    out_tbl->n_records = n_rec;
    out_tbl->flags = flags;

    size_t off = XENO_XGV1_HDR_SZ;
    const size_t end = len;
    for (uint32_t i = 0u; i < n_rec; ++i) {
        if (end - off < XENO_XGV1_REC_HDR) { xeno_xgv1_free(out_tbl); return -5; }
        const int32_t  lid = (int32_t)xeno_xgv1_rd_u32(buf + off + 0u);
        const uint32_t nkv = xeno_xgv1_rd_u32(buf + off + 4u);
        const uint32_t hd  = xeno_xgv1_rd_u32(buf + off + 8u);
        off += XENO_XGV1_REC_HDR;

        if (nkv == 0u || hd == 0u || nkv > XENO_XGV1_MAX_DIM || hd > XENO_XGV1_MAX_DIM) {
            xeno_xgv1_free(out_tbl);
            return -5;
        }
        const size_t ne = (size_t)nkv * (size_t)hd;
        const size_t fb = ne * sizeof(float);
        recs[i].layer_id = lid;
        recs[i].n_kv = nkv;
        recs[i].head_dim = hd;

        if (flags & XENO_XGV1_FLAG_K) {
            if (end - off < fb) { xeno_xgv1_free(out_tbl); return -5; }
            recs[i].mu_k = (float *)malloc(fb);
            if (!recs[i].mu_k) { xeno_xgv1_free(out_tbl); return -6; }
            memcpy(recs[i].mu_k, buf + off, fb);
            for (size_t j = 0u; j < ne; ++j) {
                if (!isfinite(recs[i].mu_k[j])) { xeno_xgv1_free(out_tbl); return -7; }
            }
            off += fb;
        }
        if (flags & XENO_XGV1_FLAG_V) {
            if (end - off < fb) { xeno_xgv1_free(out_tbl); return -5; }
            recs[i].mu_v = (float *)malloc(fb);
            if (!recs[i].mu_v) { xeno_xgv1_free(out_tbl); return -6; }
            memcpy(recs[i].mu_v, buf + off, fb);
            for (size_t j = 0u; j < ne; ++j) {
                if (!isfinite(recs[i].mu_v[j])) { xeno_xgv1_free(out_tbl); return -7; }
            }
            off += fb;
        }
    }
    if (off != end) { xeno_xgv1_free(out_tbl); return -5; }
    return 0;
}

#ifdef __cplusplus
}
#endif

#endif /* XENO_KV_GAUGE_H */
