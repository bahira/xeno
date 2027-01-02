/*
 * core/xeno_deltanet.h — Fused C99 AVX2+OpenMP GatedDeltaNet Decode Step & RMSNorm(1+w)
 *
 * SPDX-License-Identifier: MIT
 *
 * Clean-room C99 single-token decode kernels matching HuggingFace Qwen3.5 hybrid
 * linear-attention layers (`Qwen3_5GatedDeltaNet` + `Qwen3_5RMSNorm`):
 *   1. `xeno_deltanet_decode_step_f32`:
 *      Fuses causal depthwise conv1d state shift + SiLU + L2-norm(q, k) +
 *      1/sqrt(Dk) query scaling + exp(g) state decay + delta-rule update +
 *      output dot + gated RMSNorm (`norm(o) * norm_w * silu(z)`).
 *   2. `xeno_deltanet_rmsnorm_1pw_f32`:
 *      `norm(x) * (1.0f + weight)` matching `Qwen3_5RMSNorm`.
 *
 * Pure C99 (-Wall -Wextra -Werror -std=c99 -DNDEBUG -ffp-contract=off safe),
 * portable Win32 / Linux / macOS, AVX2 (+ optional FMA & OpenMP) + scalar fallback,
 * zero external dependencies.
 */

#ifndef XENO_DELTANET_H
#define XENO_DELTANET_H

#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__) && !defined(XENO_FORCE_SCALAR)
#include <immintrin.h>
#define XENO_DN_USE_AVX2 1
#else
#define XENO_DN_USE_AVX2 0
#endif

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(__cplusplus)
extern "C" {
#endif

#if XENO_DN_USE_AVX2
static inline __m256 xeno_dn_fmadd_ps(__m256 a, __m256 b, __m256 c) {
#if defined(__FMA__)
    return _mm256_fmadd_ps(a, b, c);
#else
    return _mm256_add_ps(_mm256_mul_ps(a, b), c);
#endif
}

static inline float xeno_dn_hsum_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}
#endif

static inline float xeno_dn_silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

/* ============================================================================
 * 1. Qwen3.5 RMSNorm: y[r, j] = (x[r, j] / rms(x[r])) * (1.0f + weight[j])
 *    Returns 0 on success, -1 on invalid arguments.
 * ========================================================================== */

static inline int xeno_deltanet_rmsnorm_1pw_f32(
    const float *x,
    const float *weight,
    uint32_t     rows,
    uint32_t     d,
    float        eps,
    float       *out
) {
    if (!x || !weight || !out || rows == 0u || d == 0u || eps < 0.0f) {
        return -1;
    }

    for (uint32_t r = 0u; r < rows; ++r) {
        const float *xr = x + (size_t)r * (size_t)d;
        float *yr = out + (size_t)r * (size_t)d;
        float ss = 0.0f;
        uint32_t j = 0u;
#if XENO_DN_USE_AVX2
        __m256 v_ss = _mm256_setzero_ps();
        for (; j + 8u <= d; j += 8u) {
            __m256 vx = _mm256_loadu_ps(xr + j);
            v_ss = xeno_dn_fmadd_ps(vx, vx, v_ss);
        }
        ss = xeno_dn_hsum_ps(v_ss);
#endif
        for (; j < d; ++j) {
            ss += xr[j] * xr[j];
        }
        float inv_rms = 1.0f / sqrtf(ss / (float)d + eps);

        j = 0u;
#if XENO_DN_USE_AVX2
        __m256 v_inv = _mm256_set1_ps(inv_rms);
        __m256 v_one = _mm256_set1_ps(1.0f);
        for (; j + 8u <= d; j += 8u) {
            __m256 vx = _mm256_loadu_ps(xr + j);
            __m256 vw = _mm256_add_ps(v_one, _mm256_loadu_ps(weight + j));
            _mm256_storeu_ps(yr + j, _mm256_mul_ps(_mm256_mul_ps(vx, v_inv), vw));
        }
#endif
        for (; j < d; ++j) {
            yr[j] = (xr[j] * inv_rms) * (1.0f + weight[j]);
        }
    }
    return 0;
}

/* ============================================================================
 * 2. Register-Tiled Single-Head GatedDeltaNet Recurrence Step
 *    - Pass 1 (READ-ONLY S, 32-col L1-resident strip): kv_mem = S^T * k
 *    - Pass 2 (fused decay + rank-1 update + output):
 *        S = decay * S + k * delta^T;  o_raw = S^T * q
 *    Eliminates 1 full S write pass vs naive 2-write implementation.
 * ========================================================================== */

static inline void xeno_dn_head_step_f32(
    const float *qr,
    const float *kr,
    const float *vr,
    const float *zr,
    const float *norm_w,
    float        norm_eps,
    float        a_val,
    float        b_val,
    float        A_log_val,
    float        dt_bias_val,
    float        inv_sqrt_dk,
    float       *S,
    float       *oh,
    uint32_t     Dk,
    uint32_t     Dv,
    float       *q_loc,
    float       *k_loc,
    float       *delta,
    float       *o_raw
) {
    float q_ss = 0.0f;
    float k_ss = 0.0f;
    uint32_t i = 0u;
#if XENO_DN_USE_AVX2
    __m256 v_qss = _mm256_setzero_ps();
    __m256 v_kss = _mm256_setzero_ps();
    for (; i + 8u <= Dk; i += 8u) {
        __m256 vq = _mm256_loadu_ps(qr + i);
        __m256 vk = _mm256_loadu_ps(kr + i);
        v_qss = xeno_dn_fmadd_ps(vq, vq, v_qss);
        v_kss = xeno_dn_fmadd_ps(vk, vk, v_kss);
    }
    q_ss = xeno_dn_hsum_ps(v_qss);
    k_ss = xeno_dn_hsum_ps(v_kss);
#endif
    for (; i < Dk; ++i) {
        q_ss += qr[i] * qr[i];
        k_ss += kr[i] * kr[i];
    }

    const float q_inv = (1.0f / sqrtf(q_ss + 1e-6f)) * inv_sqrt_dk;
    const float k_inv = 1.0f / sqrtf(k_ss + 1e-6f);
    i = 0u;
#if XENO_DN_USE_AVX2
    const __m256 v_qi = _mm256_set1_ps(q_inv);
    const __m256 v_ki = _mm256_set1_ps(k_inv);
    for (; i + 8u <= Dk; i += 8u) {
        _mm256_storeu_ps(q_loc + i, _mm256_mul_ps(_mm256_loadu_ps(qr + i), v_qi));
        _mm256_storeu_ps(k_loc + i, _mm256_mul_ps(_mm256_loadu_ps(kr + i), v_ki));
    }
#endif
    for (; i < Dk; ++i) {
        q_loc[i] = qr[i] * q_inv;
        k_loc[i] = kr[i] * k_inv;
    }

    const float beta = 1.0f / (1.0f + expf(-b_val));
    const float x_sp = a_val + dt_bias_val;
    const float sp = (x_sp > 20.0f) ? x_sp : log1pf(expf(x_sp));
    const float decay = expf(-expf(A_log_val) * sp);

    /* Sequential row-major Pass 1 (READ-ONLY S) + Pass 2 (1 fused write to S)
     * preserves hardware stream prefetching on 64 KiB S_h while eliminating 1 full S write. */
    memset(delta, 0, (size_t)Dv * sizeof(float));
    memset(o_raw, 0, (size_t)Dv * sizeof(float));

    /* Pass 1: READ-ONLY S -> kv_mem (stored temporarily in delta[]) */
    for (uint32_t r = 0u; r < Dk; ++r) {
        const float *Sr = S + (size_t)r * (size_t)Dv;
        const float kr_val = k_loc[r];
        uint32_t j = 0u;
#if XENO_DN_USE_AVX2
        const __m256 vk = _mm256_set1_ps(kr_val);
        for (; j + 8u <= Dv; j += 8u) {
            __m256 s = _mm256_loadu_ps(Sr + j);
            __m256 kvm = _mm256_loadu_ps(delta + j);
            _mm256_storeu_ps(delta + j, xeno_dn_fmadd_ps(s, vk, kvm));
        }
#endif
        for (; j < Dv; ++j) {
            delta[j] += Sr[j] * kr_val;
        }
    }

    uint32_t j = 0u;
#if XENO_DN_USE_AVX2
    const __m256 v_decay = _mm256_set1_ps(decay);
    const __m256 v_beta = _mm256_set1_ps(beta);
    for (; j + 8u <= Dv; j += 8u) {
        __m256 kvm = _mm256_loadu_ps(delta + j);
        __m256 vv = _mm256_loadu_ps(vr + j);
        __m256 d = _mm256_mul_ps(_mm256_sub_ps(vv, _mm256_mul_ps(kvm, v_decay)), v_beta);
        _mm256_storeu_ps(delta + j, d);
    }
#endif
    for (; j < Dv; ++j) {
        delta[j] = (vr[j] - decay * delta[j]) * beta;
    }

    /* Pass 2: fused S = decay * S + k * delta^T and o_raw = S^T * q (1 write to S!) */
    for (uint32_t r = 0u; r < Dk; ++r) {
        float *Sr = S + (size_t)r * (size_t)Dv;
        const float kr_val = k_loc[r];
        const float qr_val = q_loc[r];
        j = 0u;
#if XENO_DN_USE_AVX2
        const __m256 vk = _mm256_set1_ps(kr_val);
        const __m256 vq = _mm256_set1_ps(qr_val);
        for (; j + 8u <= Dv; j += 8u) {
            __m256 d = _mm256_loadu_ps(delta + j);
            __m256 s = xeno_dn_fmadd_ps(vk, d, _mm256_mul_ps(_mm256_loadu_ps(Sr + j), v_decay));
            _mm256_storeu_ps(Sr + j, s);
            __m256 ov = _mm256_loadu_ps(o_raw + j);
            _mm256_storeu_ps(o_raw + j, xeno_dn_fmadd_ps(s, vq, ov));
        }
#endif
        for (; j < Dv; ++j) {
            float sn = Sr[j] * decay + kr_val * delta[j];
            Sr[j] = sn;
            o_raw[j] += sn * qr_val;
        }
    }

    /* Step C: Qwen3_5RMSNormGated: norm(o_raw) * norm_w * silu(z) */
    float ss = 0.0f;
    j = 0u;
#if XENO_DN_USE_AVX2
    __m256 v_ss = _mm256_setzero_ps();
    for (; j + 8u <= Dv; j += 8u) {
        __m256 vo = _mm256_loadu_ps(o_raw + j);
        v_ss = xeno_dn_fmadd_ps(vo, vo, v_ss);
    }
    ss = xeno_dn_hsum_ps(v_ss);
#endif
    for (; j < Dv; ++j) {
        ss += o_raw[j] * o_raw[j];
    }
    const float inv_rms = 1.0f / sqrtf(ss / (float)Dv + norm_eps);
    for (j = 0u; j < Dv; ++j) {
        oh[j] = (o_raw[j] * inv_rms) * norm_w[j] * xeno_dn_silu_f32(zr[j]);
    }
}

/* ============================================================================
 * 3. Fused Single-Token GatedDeltaNet Decode Step
 *    - mixed_qkv : [D_conv] where D_conv = 2*Hk*Dk + Hv*Dv
 *    - conv_state: [D_conv * L_conv] (updated in-place)
 *    - conv_w    : [D_conv * L_conv]
 *    - a_in, b_in, A_log, dt_bias: [Hv]
 *    - z_in      : [Hv * Dv]
 *    - norm_w    : [Dv]
 *    - rec_state : [Hv * Dk * Dv] (updated in-place)
 *    - out       : [Hv * Dv]
 *    Returns 0 on success, -1 on invalid args, -2 on OOM.
 * ========================================================================== */

static inline int xeno_deltanet_decode_step_f32(
    const float *mixed_qkv,
    float       *conv_state,
    const float *conv_w,
    const float *a_in,
    const float *b_in,
    const float *A_log,
    const float *dt_bias,
    const float *z_in,
    const float *norm_w,
    float        norm_eps,
    float       *rec_state,
    float       *out,
    uint32_t     Hk,
    uint32_t     Hv,
    uint32_t     Dk,
    uint32_t     Dv,
    uint32_t     L_conv
) {
    if (!mixed_qkv || !conv_state || !conv_w || !a_in || !b_in ||
        !A_log || !dt_bias || !z_in || !norm_w || !rec_state || !out) {
        return -1;
    }
    if (Hk == 0u || Hv == 0u || (Hv % Hk) != 0u ||
        Dk == 0u || Dv == 0u || L_conv == 0u || norm_eps < 0.0f) {
        return -1;
    }

    const size_t key_dim = (size_t)Hk * (size_t)Dk;
    const size_t val_dim = (size_t)Hv * (size_t)Dv;
    const size_t D_conv = (size_t)2u * key_dim + val_dim;

    float qkv_stack[8192];
    float *qkv_act = qkv_stack;
    int qkv_heap = 0;
    if (D_conv > 8192u) {
        qkv_act = (float *)malloc(D_conv * sizeof(float));
        if (!qkv_act) return -2;
        qkv_heap = 1;
    }

    /* Step A: causal depthwise conv1d state shift + dot + SiLU */
    for (size_t c = 0u; c < D_conv; ++c) {
        float *st = conv_state + c * (size_t)L_conv;
        const float *w = conv_w + c * (size_t)L_conv;
        float acc = 0.0f;
        for (uint32_t k = 0u; k + 1u < L_conv; ++k) {
            st[k] = st[k + 1u];
            acc += st[k] * w[k];
        }
        st[L_conv - 1u] = mixed_qkv[c];
        acc += mixed_qkv[c] * w[L_conv - 1u];
        qkv_act[c] = xeno_dn_silu_f32(acc);
    }

    const float *q_base = qkv_act;
    const float *k_base = qkv_act + key_dim;
    const float *v_base = qkv_act + (size_t)2u * key_dim;
    const float inv_sqrt_dk = 1.0f / sqrtf((float)Dk);
    const uint32_t group = Hv / Hk;
    const int n_heads = (int)Hv;
    int oom_err = 0;

#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) if(Hv >= 4u)
#endif
    for (int h = 0; h < n_heads; ++h) {
        const uint32_t hu = (uint32_t)h;
        const uint32_t hk = hu / group;
        float q_stack[256], k_stack[256], del_stack[256], o_stack[256];
        float *q_loc = q_stack;
        float *k_loc = k_stack;
        float *delta = del_stack;
        float *o_raw = o_stack;
        int head_heap = 0;

        if (Dk > 256u || Dv > 256u) {
            q_loc = (float *)malloc((size_t)Dk * sizeof(float));
            k_loc = (float *)malloc((size_t)Dk * sizeof(float));
            delta = (float *)malloc((size_t)Dv * sizeof(float));
            o_raw = (float *)malloc((size_t)Dv * sizeof(float));
            if (!q_loc || !k_loc || !delta || !o_raw) {
                free(q_loc); free(k_loc); free(delta); free(o_raw);
#if defined(_OPENMP)
                #pragma omp atomic write
#endif
                oom_err = 1;
                continue;
            }
            head_heap = 1;
        }

        xeno_dn_head_step_f32(
            q_base + (size_t)hk * (size_t)Dk,
            k_base + (size_t)hk * (size_t)Dk,
            v_base + (size_t)hu * (size_t)Dv,
            z_in + (size_t)hu * (size_t)Dv,
            norm_w,
            norm_eps,
            a_in[hu],
            b_in[hu],
            A_log[hu],
            dt_bias[hu],
            inv_sqrt_dk,
            rec_state + (size_t)hu * (size_t)Dk * (size_t)Dv,
            out + (size_t)hu * (size_t)Dv,
            Dk, Dv,
            q_loc, k_loc, delta, o_raw
        );

        if (head_heap) {
            free(q_loc); free(k_loc); free(delta); free(o_raw);
        }
    }

    if (qkv_heap) {
        free(qkv_act);
    }
    return oom_err ? -2 : 0;
}

/* ============================================================================
 * 4. Fused Multi-Token L1-Resident Speculative/Chunk Verify Kernel
 *    Processes K tokens per head inside ONE OpenMP parallel region, keeping
 *    rec_state[Dk, Dv] hot in private L1/L2 cache across all K draft tokens
 *    and eliminating (K - 1) OpenMP fork-join barriers.
 * ========================================================================== */

static inline int xeno_deltanet_verify_chunk_f32(
    const float *mixed_qkv,  /* [K * D_conv] */
    float       *conv_state, /* [D_conv * L_conv] (updated in-place) */
    const float *conv_w,     /* [D_conv * L_conv] */
    const float *a_in,       /* [K * Hv] */
    const float *b_in,       /* [K * Hv] */
    const float *A_log,      /* [Hv] */
    const float *dt_bias,    /* [Hv] */
    const float *z_in,       /* [K * Hv * Dv] */
    const float *norm_w,     /* [Dv] */
    float        norm_eps,
    float       *rec_state,  /* [Hv * Dk * Dv] (updated in-place) */
    float       *out,        /* [K * Hv * Dv] */
    uint32_t     K,
    uint32_t     Hk,
    uint32_t     Hv,
    uint32_t     Dk,
    uint32_t     Dv,
    uint32_t     L_conv
) {
    if (!mixed_qkv || !conv_state || !conv_w || !a_in || !b_in ||
        !A_log || !dt_bias || !z_in || !norm_w || !rec_state || !out) {
        return -1;
    }
    if (K == 0u || Hk == 0u || Hv == 0u || (Hv % Hk) != 0u ||
        Dk == 0u || Dv == 0u || L_conv == 0u || norm_eps < 0.0f) {
        return -1;
    }

    const size_t key_dim = (size_t)Hk * (size_t)Dk;
    const size_t val_dim = (size_t)Hv * (size_t)Dv;
    const size_t D_conv = (size_t)2u * key_dim + val_dim;

    float *qkv_act = (float *)malloc((size_t)K * D_conv * sizeof(float));
    if (!qkv_act) return -2;

    /* Step A: causal depthwise conv1d + SiLU over all K tokens per channel (good cache locality) */
    for (size_t c = 0u; c < D_conv; ++c) {
        float *st = conv_state + c * (size_t)L_conv;
        const float *w = conv_w + c * (size_t)L_conv;
        for (uint32_t t = 0u; t < K; ++t) {
            float x_new = mixed_qkv[(size_t)t * D_conv + c];
            float acc = 0.0f;
            for (uint32_t k = 0u; k + 1u < L_conv; ++k) {
                st[k] = st[k + 1u];
                acc += st[k] * w[k];
            }
            st[L_conv - 1u] = x_new;
            acc += x_new * w[L_conv - 1u];
            qkv_act[(size_t)t * D_conv + c] = xeno_dn_silu_f32(acc);
        }
    }

    /* Step B: single OpenMP parallel region over Hv; each thread steps through t=0..K-1 with hot S_h */
    const float inv_sqrt_dk = 1.0f / sqrtf((float)Dk);
    const uint32_t group = Hv / Hk;
    const int n_heads = (int)Hv;
    int oom_err = 0;

#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) if(Hv >= 4u)
#endif
    for (int h = 0; h < n_heads; ++h) {
        const uint32_t hu = (uint32_t)h;
        const uint32_t hk = hu / group;
        float *S = rec_state + (size_t)hu * (size_t)Dk * (size_t)Dv;

        float q_stack[256], k_stack[256], del_stack[256], o_stack[256];
        float *q_loc = q_stack;
        float *k_loc = k_stack;
        float *delta = del_stack;
        float *o_raw = o_stack;
        int head_heap = 0;

        if (Dk > 256u || Dv > 256u) {
            q_loc = (float *)malloc((size_t)Dk * sizeof(float));
            k_loc = (float *)malloc((size_t)Dk * sizeof(float));
            delta = (float *)malloc((size_t)Dv * sizeof(float));
            o_raw = (float *)malloc((size_t)Dv * sizeof(float));
            if (!q_loc || !k_loc || !delta || !o_raw) {
                free(q_loc); free(k_loc); free(delta); free(o_raw);
#if defined(_OPENMP)
                #pragma omp atomic write
#endif
                oom_err = 1;
                continue;
            }
            head_heap = 1;
        }

        const float a_log_h = A_log[hu];
        const float dt_bias_h = dt_bias[hu];
        for (uint32_t t = 0u; t < K; ++t) {
            const float *qkv_t = qkv_act + (size_t)t * D_conv;
            xeno_dn_head_step_f32(
                qkv_t + (size_t)hk * (size_t)Dk,
                qkv_t + key_dim + (size_t)hk * (size_t)Dk,
                qkv_t + (size_t)2u * key_dim + (size_t)hu * (size_t)Dv,
                z_in + (size_t)t * val_dim + (size_t)hu * (size_t)Dv,
                norm_w,
                norm_eps,
                a_in[(size_t)t * (size_t)Hv + (size_t)hu],
                b_in[(size_t)t * (size_t)Hv + (size_t)hu],
                a_log_h,
                dt_bias_h,
                inv_sqrt_dk,
                S,
                out + (size_t)t * val_dim + (size_t)hu * (size_t)Dv,
                Dk, Dv,
                q_loc, k_loc, delta, o_raw
            );
        }

        if (head_heap) {
            free(q_loc); free(k_loc); free(delta); free(o_raw);
        }
    }

    free(qkv_act);
    return oom_err ? -2 : 0;
}

/* ============================================================================
 * 5. Bit-Exact Self-Inverse AVX2 XOR-Delta for Recurrent State Checkpoints
 * ========================================================================== */

static inline int xeno_deltanet_state_xor_u32(
    const uint32_t *base,
    const uint32_t *cur,
    uint32_t       *out,
    size_t          n
) {
    if (n > 0u && (!base || !cur || !out)) return -1;
    size_t i = 0u;
#if XENO_DN_USE_AVX2
    for (; i + 8u <= n; i += 8u) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(base + i));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(cur + i));
        _mm256_storeu_si256((__m256i *)(out + i), _mm256_xor_si256(va, vb));
    }
#endif
    for (; i < n; ++i) {
        out[i] = base[i] ^ cur[i];
    }
    return 0;
}

/* ============================================================================
 * 6. One-Shot Recurrent-State Steering Edit (AVX2 + OpenMP + Scalar)
 * ============================================================================
 * Applies a single learned edit in-place to rec_state[Hv, Dk, Dv] without
 * touching model weights, conv_state, or attention KV cache.
 *   - strength == 0.0f is a guaranteed bit-exact no-op (returns 0 immediately).
 *   - Affine mode:         S'[h,k,v] = g * S[h,k,v] + (strength * scale) * B[h,k,v]
 *                          where g = gate ? (1 + strength * gate[h,k]) : 1.
 *   - Norm-preserved mode: applies the affine edit, then rescales each (h,k)
 *                          key row back to its pre-edit L2 norm when both
 *                          squared norms exceed eps * eps.
 */

#define XENO_DN_EDIT_AFFINE         0
#define XENO_DN_EDIT_NORM_PRESERVED 1

static inline int xeno_deltanet_state_edit_f32(
    float       *rec_state,
    const float *bias,
    const float *gate,
    uint32_t     Hv,
    uint32_t     Dk,
    uint32_t     Dv,
    float        strength,
    float        scale,
    float        eps,
    int          mode
) {
    if (!rec_state || Hv == 0u || Dk == 0u || Dv == 0u) return -1;
    if (mode != XENO_DN_EDIT_AFFINE && mode != XENO_DN_EDIT_NORM_PRESERVED) return -1;
    if (!isfinite(strength) || !isfinite(scale) || !isfinite(eps) || eps < 0.0f) return -1;
    if (strength == 0.0f) return 0;
    if (!bias && !gate) return 0;

    const float b_coeff = strength * scale;
    const double eps_sq = (double)eps * (double)eps;
    const size_t stride_h = (size_t)Dk * (size_t)Dv;
    int64_t hi;

#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) if (Hv >= 4u)
#endif
    for (hi = 0; hi < (int64_t)Hv; ++hi) {
        const uint32_t h = (uint32_t)hi;
        float *S_h = rec_state + (size_t)h * stride_h;
        const float *B_h = bias ? (bias + (size_t)h * stride_h) : NULL;
        const float *G_h = gate ? (gate + (size_t)h * (size_t)Dk) : NULL;

        for (uint32_t k = 0u; k < Dk; ++k) {
            float *row = S_h + (size_t)k * (size_t)Dv;
            const float *b_row = B_h ? (B_h + (size_t)k * (size_t)Dv) : NULL;
            const float g = G_h ? (1.0f + strength * G_h[k]) : 1.0f;

            double norm0_sq = 0.0;
            if (mode == XENO_DN_EDIT_NORM_PRESERVED) {
                for (uint32_t v = 0u; v < Dv; ++v) {
                    const double s0 = (double)row[v];
                    norm0_sq += s0 * s0;
                }
            }

            uint32_t v = 0u;
#if XENO_DN_USE_AVX2
            const __m256 vg = _mm256_set1_ps(g);
            const __m256 vb = _mm256_set1_ps(b_coeff);
            if (b_row) {
                for (; v + 8u <= Dv; v += 8u) {
                    __m256 vs = _mm256_loadu_ps(row + v);
                    __m256 vbr = _mm256_loadu_ps(b_row + v);
                    __m256 vn = xeno_dn_fmadd_ps(vb, vbr, _mm256_mul_ps(vg, vs));
                    _mm256_storeu_ps(row + v, vn);
                }
            } else {
                for (; v + 8u <= Dv; v += 8u) {
                    __m256 vs = _mm256_loadu_ps(row + v);
                    _mm256_storeu_ps(row + v, _mm256_mul_ps(vg, vs));
                }
            }
#endif
            if (b_row) {
                for (; v < Dv; ++v) {
                    row[v] = g * row[v] + b_coeff * b_row[v];
                }
            } else {
                for (; v < Dv; ++v) {
                    row[v] = g * row[v];
                }
            }

            if (mode == XENO_DN_EDIT_NORM_PRESERVED && norm0_sq > eps_sq) {
                double norm1_sq = 0.0;
                for (uint32_t j = 0u; j < Dv; ++j) {
                    const double s1 = (double)row[j];
                    norm1_sq += s1 * s1;
                }
                if (norm1_sq > eps_sq) {
                    const float rescale = (float)sqrt(norm0_sq / norm1_sq);
                    uint32_t j = 0u;
#if XENO_DN_USE_AVX2
                    const __m256 vr = _mm256_set1_ps(rescale);
                    for (; j + 8u <= Dv; j += 8u) {
                        __m256 vs = _mm256_loadu_ps(row + j);
                        _mm256_storeu_ps(row + j, _mm256_mul_ps(vs, vr));
                    }
#endif
                    for (; j < Dv; ++j) {
                        row[j] *= rescale;
                    }
                }
            }
        }
    }

    return 0;
}

/* ============================================================================
 * 7. Bole Closed-Form Parallel GatedDeltaNet Tree Verify & Factorized Commit
 *    (arXiv:2608.01651v1, clean-room MIT)
 *
 * Verifies an arbitrary topologically ordered speculative draft tree (T <= 64,
 * parent[0] == -1, 0 <= parent[i] < i) WITHOUT mutating conv_state or
 * rec_state and WITHOUT allocating per-node full state snapshots.
 *
 * Exact unit-lower-triangular solve along strict ancestors:
 *   gamma[i]   = gamma[parent[i]] + log_decay[i]
 *   R[i]       = beta[i] * (v[i] - exp(gamma[i]) * (S_pre^T k[i]))
 *   (I + G) U  = R,  G[i, j] = beta[i] * exp(gamma[i] - gamma[j]) * (k[i].k[j])
 *   o_raw[i]   = exp(gamma[i]) * (S_pre^T q[i])
 *                + sum_{j anc i} exp(gamma[i] - gamma[j]) * (q[i].k[j]) * U[j]
 *
 * Deferred commit updates conv_state and rec_state strictly along
 * accepted_path[0..n_accepted-1] in a single pass using factorized (k_norm, U).
 * ========================================================================== */

#define XENO_DN_TREE_MAX_NODES 64u

static inline int xeno_dn_validate_tree_parents(const int32_t *parent, uint32_t T) {
    if (!parent || T == 0u || T > XENO_DN_TREE_MAX_NODES) return -1;
    if (parent[0] != -1) return -1;
    for (uint32_t i = 1u; i < T; ++i) {
        if (parent[i] < 0 || parent[i] >= (int32_t)i) return -1;
    }
    return 0;
}

static inline float xeno_dn_dot_f32(const float *a, const float *b, uint32_t d) {
    float s = 0.0f;
    uint32_t i = 0u;
#if XENO_DN_USE_AVX2
    __m256 vacc = _mm256_setzero_ps();
    for (; i + 8u <= d; i += 8u) {
        vacc = xeno_dn_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), vacc);
    }
    s = xeno_dn_hsum_ps(vacc);
#endif
    for (; i < d; ++i) s += a[i] * b[i];
    return s;
}

static inline void xeno_dn_bole_head_verify_f32(
    const float    *qkv_act,      /* [T * D_conv] */
    size_t          D_conv,
    size_t          key_dim,
    uint32_t        hk,
    uint32_t        hu,
    const float    *a_in,         /* [T * Hv] */
    const float    *b_in,         /* [T * Hv] */
    float           a_log_h,
    float           dt_bias_h,
    const float    *z_in,         /* [T * Hv * Dv] */
    const float    *norm_w,       /* [Dv] */
    float           norm_eps,
    const float    *S_pre,        /* [Dk * Dv] READ-ONLY */
    const int32_t  *parent,       /* [T] */
    const uint64_t *anc_bits,     /* [T] */
    uint32_t        T,
    uint32_t        Hv,
    uint32_t        Dk,
    uint32_t        Dv,
    float          *out_h_base,   /* [T * Hv * Dv] (strided by Hv * Dv) */
    float          *u_head,       /* [T * Dv] */
    float          *k_head,       /* [T * Dk] */
    float          *ld_head,      /* [T] */
    float          *q_buf,        /* [T * Dk] scratch */
    float          *o_raw_buf     /* [T * Dv] scratch */
) {
    const float inv_sqrt_dk = 1.0f / sqrtf((float)Dk);
    const float neg_exp_a = -expf(a_log_h);
    const size_t val_dim = (size_t)Hv * (size_t)Dv;
    float gamma[XENO_DN_TREE_MAX_NODES];
    float beta_arr[XENO_DN_TREE_MAX_NODES];

    for (uint32_t i = 0u; i < T; ++i) {
        const float *qkv_i = qkv_act + (size_t)i * D_conv;
        const float *qr = qkv_i + (size_t)hk * (size_t)Dk;
        const float *kr = qkv_i + key_dim + (size_t)hk * (size_t)Dk;
        float *ql = q_buf + (size_t)i * (size_t)Dk;
        float *kl = k_head + (size_t)i * (size_t)Dk;

        float q_ss = xeno_dn_dot_f32(qr, qr, Dk);
        float k_ss = xeno_dn_dot_f32(kr, kr, Dk);
        float q_inv = (1.0f / sqrtf(q_ss + 1e-6f)) * inv_sqrt_dk;
        float k_inv = 1.0f / sqrtf(k_ss + 1e-6f);
        for (uint32_t r = 0u; r < Dk; ++r) {
            ql[r] = qr[r] * q_inv;
            kl[r] = kr[r] * k_inv;
        }

        float b_val = b_in[(size_t)i * (size_t)Hv + (size_t)hu];
        float a_val = a_in[(size_t)i * (size_t)Hv + (size_t)hu];
        beta_arr[i] = 1.0f / (1.0f + expf(-b_val));
        float x_sp = a_val + dt_bias_h;
        float sp = (x_sp > 20.0f) ? x_sp : log1pf(expf(x_sp));
        float ld = neg_exp_a * sp;
        ld_head[i] = ld;
        gamma[i] = (parent[i] >= 0) ? (gamma[parent[i]] + ld) : ld;
    }

    /* Compute S_pre^T * k[i] -> u_head[i] (temp) and S_pre^T * q[i] -> o_raw_buf[i]. */
    for (uint32_t i = 0u; i < T; ++i) {
        const float *kl = k_head + (size_t)i * (size_t)Dk;
        const float *ql = q_buf + (size_t)i * (size_t)Dk;
        float *ui = u_head + (size_t)i * (size_t)Dv;
        float *oi = o_raw_buf + (size_t)i * (size_t)Dv;
        memset(ui, 0, (size_t)Dv * sizeof(float));
        memset(oi, 0, (size_t)Dv * sizeof(float));
        for (uint32_t r = 0u; r < Dk; ++r) {
            const float *Sr = S_pre + (size_t)r * (size_t)Dv;
            const float kr_v = kl[r];
            const float qr_v = ql[r];
            uint32_t j = 0u;
#if XENO_DN_USE_AVX2
            const __m256 vk = _mm256_set1_ps(kr_v);
            const __m256 vq = _mm256_set1_ps(qr_v);
            for (; j + 8u <= Dv; j += 8u) {
                __m256 sv = _mm256_loadu_ps(Sr + j);
                _mm256_storeu_ps(ui + j, xeno_dn_fmadd_ps(sv, vk, _mm256_loadu_ps(ui + j)));
                _mm256_storeu_ps(oi + j, xeno_dn_fmadd_ps(sv, vq, _mm256_loadu_ps(oi + j)));
            }
#endif
            for (; j < Dv; ++j) {
                float sv = Sr[j];
                ui[j] += sv * kr_v;
                oi[j] += sv * qr_v;
            }
        }
    }

    /* Forward triangular solve (I + G) U = R and readout over strict ancestors. */
    for (uint32_t i = 0u; i < T; ++i) {
        const float *qkv_i = qkv_act + (size_t)i * D_conv;
        const float *vr = qkv_i + (size_t)2u * key_dim + (size_t)hu * (size_t)Dv;
        const float *kl_i = k_head + (size_t)i * (size_t)Dk;
        const float *ql_i = q_buf + (size_t)i * (size_t)Dk;
        float *ui = u_head + (size_t)i * (size_t)Dv;
        float *oi = o_raw_buf + (size_t)i * (size_t)Dv;
        const float gi = gamma[i];
        const float p_pre = expf(gi);
        const float bi = beta_arr[i];

        uint32_t d = 0u;
#if XENO_DN_USE_AVX2
        const __m256 vp = _mm256_set1_ps(p_pre);
        const __m256 vb = _mm256_set1_ps(bi);
        for (; d + 8u <= Dv; d += 8u) {
            __m256 r = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(vr + d),
                                                   _mm256_mul_ps(_mm256_loadu_ps(ui + d), vp)), vb);
            _mm256_storeu_ps(ui + d, r);
            _mm256_storeu_ps(oi + d, _mm256_mul_ps(_mm256_loadu_ps(oi + d), vp));
        }
#endif
        for (; d < Dv; ++d) {
            ui[d] = (vr[d] - p_pre * ui[d]) * bi;
            oi[d] *= p_pre;
        }

        const uint64_t mask = anc_bits[i];
        for (uint32_t j = 0u; j < i; ++j) {
            if (((mask >> j) & 1ULL) == 0ULL) continue;
            float diff = gi - gamma[j];
            if (diff > 0.0f) diff = 0.0f;
            float p_ij = expf(diff);
            float g_ij = bi * p_ij * xeno_dn_dot_f32(kl_i, k_head + (size_t)j * (size_t)Dk, Dk);
            const float *uj = u_head + (size_t)j * (size_t)Dv;
            d = 0u;
#if XENO_DN_USE_AVX2
            const __m256 vg = _mm256_set1_ps(g_ij);
            for (; d + 8u <= Dv; d += 8u) {
                _mm256_storeu_ps(ui + d, _mm256_sub_ps(_mm256_loadu_ps(ui + d),
                                                       _mm256_mul_ps(vg, _mm256_loadu_ps(uj + d))));
            }
#endif
            for (; d < Dv; ++d) ui[d] -= g_ij * uj[d];
        }

        for (uint32_t j = 0u; j <= i; ++j) {
            if (((mask >> j) & 1ULL) == 0ULL) continue;
            float diff = gi - gamma[j];
            if (diff > 0.0f) diff = 0.0f;
            float w_ij = expf(diff) * xeno_dn_dot_f32(ql_i, k_head + (size_t)j * (size_t)Dk, Dk);
            const float *uj = u_head + (size_t)j * (size_t)Dv;
            d = 0u;
#if XENO_DN_USE_AVX2
            const __m256 vw = _mm256_set1_ps(w_ij);
            for (; d + 8u <= Dv; d += 8u) {
                _mm256_storeu_ps(oi + d, xeno_dn_fmadd_ps(vw, _mm256_loadu_ps(uj + d),
                                                          _mm256_loadu_ps(oi + d)));
            }
#endif
            for (; d < Dv; ++d) oi[d] += w_ij * uj[d];
        }

        /* Gated RMSNorm matching Qwen3_5RMSNormGated. */
        float ss = xeno_dn_dot_f32(oi, oi, Dv);
        float inv_rms = 1.0f / sqrtf(ss / (float)Dv + norm_eps);
        const float *zr = z_in + (size_t)i * val_dim + (size_t)hu * (size_t)Dv;
        float *oh = out_h_base + (size_t)i * val_dim + (size_t)hu * (size_t)Dv;
        for (d = 0u; d < Dv; ++d) {
            oh[d] = (oi[d] * inv_rms) * norm_w[d] * xeno_dn_silu_f32(zr[d]);
        }
    }
}

static inline int xeno_dn_mul_overflow_sz(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > SIZE_MAX / a) return 1;
    *out = a * b;
    return 0;
}

static inline int xeno_dn_add_overflow_sz(size_t a, size_t b, size_t *out) {
    if (b > SIZE_MAX - a) return 1;
    *out = a + b;
    return 0;
}

static inline int xeno_deltanet_tree_verify_f32(
    const float   *mixed_qkv,     /* [T * D_conv] */
    const float   *conv_state,    /* [D_conv * L_conv] READ-ONLY */
    const float   *conv_w,        /* [D_conv * L_conv] */
    const float   *a_in,          /* [T * Hv] */
    const float   *b_in,          /* [T * Hv] */
    const float   *A_log,         /* [Hv] */
    const float   *dt_bias,       /* [Hv] */
    const float   *z_in,          /* [T * Hv * Dv] */
    const float   *norm_w,        /* [Dv] */
    float          norm_eps,
    const float   *rec_state,     /* [Hv * Dk * Dv] READ-ONLY */
    const int32_t *parent,        /* [T] */
    uint32_t       T,
    uint32_t       Hk,
    uint32_t       Hv,
    uint32_t       Dk,
    uint32_t       Dv,
    uint32_t       L_conv,
    float         *out,           /* [T * Hv * Dv] */
    float         *u_factor_out,  /* [Hv * T * Dv] */
    float         *k_norm_out,    /* [Hv * T * Dk] */
    float         *log_decay_out  /* [Hv * T] */
) {
    if (!mixed_qkv || !conv_state || !conv_w || !a_in || !b_in ||
        !A_log || !dt_bias || !z_in || !norm_w || !rec_state || !parent ||
        !out || !u_factor_out || !k_norm_out || !log_decay_out) {
        return -1;
    }
    if (Hk == 0u || Hv == 0u || Hv > (uint32_t)INT_MAX || (Hv % Hk) != 0u ||
        Dk == 0u || Dv == 0u || L_conv == 0u ||
        !isfinite(norm_eps) || norm_eps < 0.0f) {
        return -1;
    }
    if (xeno_dn_validate_tree_parents(parent, T) != 0) {
        return -1;
    }

    size_t key_dim = 0u, val_dim = 0u, two_key = 0u, D_conv = 0u;
    size_t qkv_elems = 0u, q_head_elems = 0u, o_head_elems = 0u;
    size_t q_all_elems = 0u, o_all_elems = 0u, rec_elems = 0u, conv_elems = 0u;
    size_t tmp_elems = 0u, total_elems = 0u, total_bytes = 0u;
    if (xeno_dn_mul_overflow_sz((size_t)Hk, (size_t)Dk, &key_dim) ||
        xeno_dn_mul_overflow_sz((size_t)Hv, (size_t)Dv, &val_dim) ||
        xeno_dn_mul_overflow_sz(2u, key_dim, &two_key) ||
        xeno_dn_add_overflow_sz(two_key, val_dim, &D_conv) ||
        xeno_dn_mul_overflow_sz(D_conv, (size_t)L_conv, &conv_elems) ||
        xeno_dn_mul_overflow_sz((size_t)T, D_conv, &qkv_elems) ||
        xeno_dn_mul_overflow_sz((size_t)T, (size_t)Dk, &q_head_elems) ||
        xeno_dn_mul_overflow_sz((size_t)T, (size_t)Dv, &o_head_elems) ||
        xeno_dn_mul_overflow_sz((size_t)Hv, q_head_elems, &q_all_elems) ||
        xeno_dn_mul_overflow_sz((size_t)Hv, o_head_elems, &o_all_elems) ||
        xeno_dn_mul_overflow_sz((size_t)Dk, (size_t)Dv, &tmp_elems) ||
        xeno_dn_mul_overflow_sz((size_t)Hv, tmp_elems, &rec_elems) ||
        xeno_dn_add_overflow_sz(qkv_elems, q_all_elems, &tmp_elems) ||
        xeno_dn_add_overflow_sz(tmp_elems, o_all_elems, &total_elems) ||
        xeno_dn_mul_overflow_sz(total_elems, sizeof(float), &total_bytes)) {
        return -1;
    }
    (void)conv_elems;
    (void)rec_elems;

    uint64_t anc_bits[XENO_DN_TREE_MAX_NODES];
    anc_bits[0] = 1ULL;
    for (uint32_t i = 1u; i < T; ++i) {
        anc_bits[i] = (1ULL << i) | anc_bits[parent[i]];
    }

    float *scratch = (float *)malloc(total_bytes);
    if (!scratch) return -2;
    float *qkv_act = scratch;
    float *q_all = qkv_act + qkv_elems;
    float *o_all = q_all + q_all_elems;

    /* Step A: tree-causal depthwise conv1d + SiLU (read-only on conv_state). */
    for (size_t c = 0u; c < D_conv; ++c) {
        const float *st = conv_state + c * (size_t)L_conv;
        const float *w = conv_w + c * (size_t)L_conv;
        for (uint32_t i = 0u; i < T; ++i) {
            int32_t cur = (int32_t)i;
            uint32_t past = 0u;
            float acc = 0.0f;
            for (uint32_t lag = 0u; lag < L_conv; ++lag) {
                float xv = 0.0f;
                if (cur >= 0) {
                    xv = mixed_qkv[(size_t)cur * D_conv + c];
                    cur = parent[cur];
                } else {
                    ++past;
                    if (past <= L_conv) {
                        xv = st[L_conv - past];
                    }
                }
                acc += xv * w[L_conv - 1u - lag];
            }
            qkv_act[(size_t)i * D_conv + c] = xeno_dn_silu_f32(acc);
        }
    }

    /* Step B: parallel closed-form Bole tree verification across Hv heads. */
    const uint32_t group = Hv / Hk;
    const int n_heads = (int)Hv;

#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) if(Hv >= 4u)
#endif
    for (int h = 0; h < n_heads; ++h) {
        const uint32_t hu = (uint32_t)h;
        const uint32_t hk = hu / group;
        float *q_buf = q_all + (size_t)hu * q_head_elems;
        float *o_raw_buf = o_all + (size_t)hu * o_head_elems;
        xeno_dn_bole_head_verify_f32(
            qkv_act, D_conv, key_dim, hk, hu,
            a_in, b_in, A_log[hu], dt_bias[hu], z_in, norm_w, norm_eps,
            rec_state + (size_t)hu * (size_t)Dk * (size_t)Dv,
            parent, anc_bits, T, Hv, Dk, Dv,
            out,
            u_factor_out + (size_t)hu * o_head_elems,
            k_norm_out + (size_t)hu * q_head_elems,
            log_decay_out + (size_t)hu * (size_t)T,
            q_buf, o_raw_buf
        );
    }

    free(scratch);
    return 0;
}

static inline int xeno_deltanet_tree_commit_f32(
    const float   *mixed_qkv,      /* [T * D_conv] */
    float         *conv_state,     /* [D_conv * L_conv] updated in-place */
    const float   *k_norm,         /* [Hv * T * Dk] */
    const float   *u_factor,       /* [Hv * T * Dv] */
    const float   *log_decay,      /* [Hv * T] */
    const int32_t *parent,         /* [T] */
    const int32_t *accepted_path,  /* [n_accepted] */
    uint32_t       n_accepted,
    uint32_t       T,
    uint32_t       Hk,
    uint32_t       Hv,
    uint32_t       Dk,
    uint32_t       Dv,
    uint32_t       L_conv,
    float         *rec_state       /* [Hv * Dk * Dv] updated in-place */
) {
    if (!mixed_qkv || !conv_state || !k_norm || !u_factor || !log_decay ||
        !parent || !accepted_path || !rec_state) {
        return -1;
    }
    if (Hk == 0u || Hv == 0u || Hv > (uint32_t)INT_MAX || (Hv % Hk) != 0u ||
        Dk == 0u || Dv == 0u || L_conv == 0u ||
        n_accepted == 0u || n_accepted > T) {
        return -1;
    }
    if (xeno_dn_validate_tree_parents(parent, T) != 0) {
        return -1;
    }
    if (accepted_path[0] != 0) {
        return -1;
    }
    for (uint32_t m = 1u; m < n_accepted; ++m) {
        int32_t node = accepted_path[m];
        if (node <= 0 || (uint32_t)node >= T || parent[node] != accepted_path[m - 1u]) {
            return -1;
        }
    }

    size_t key_dim = 0u, val_dim = 0u, two_key = 0u, D_conv = 0u;
    size_t conv_elems = 0u, qkv_elems = 0u, dk_dv = 0u, rec_elems = 0u;
    size_t t_dk = 0u, t_dv = 0u, k_elems = 0u, u_elems = 0u;
    if (xeno_dn_mul_overflow_sz((size_t)Hk, (size_t)Dk, &key_dim) ||
        xeno_dn_mul_overflow_sz((size_t)Hv, (size_t)Dv, &val_dim) ||
        xeno_dn_mul_overflow_sz(2u, key_dim, &two_key) ||
        xeno_dn_add_overflow_sz(two_key, val_dim, &D_conv) ||
        xeno_dn_mul_overflow_sz(D_conv, (size_t)L_conv, &conv_elems) ||
        xeno_dn_mul_overflow_sz((size_t)T, D_conv, &qkv_elems) ||
        xeno_dn_mul_overflow_sz((size_t)Dk, (size_t)Dv, &dk_dv) ||
        xeno_dn_mul_overflow_sz((size_t)Hv, dk_dv, &rec_elems) ||
        xeno_dn_mul_overflow_sz((size_t)T, (size_t)Dk, &t_dk) ||
        xeno_dn_mul_overflow_sz((size_t)T, (size_t)Dv, &t_dv) ||
        xeno_dn_mul_overflow_sz((size_t)Hv, t_dk, &k_elems) ||
        xeno_dn_mul_overflow_sz((size_t)Hv, t_dv, &u_elems)) {
        return -1;
    }
    (void)conv_elems;
    (void)qkv_elems;
    (void)rec_elems;
    (void)k_elems;
    (void)u_elems;

    /* Shift ONLY accepted path tokens into conv_state chronologically. */
    for (size_t c = 0u; c < D_conv; ++c) {
        float *st = conv_state + c * (size_t)L_conv;
        for (uint32_t m = 0u; m < n_accepted; ++m) {
            uint32_t node = (uint32_t)accepted_path[m];
            for (uint32_t k = 0u; k + 1u < L_conv; ++k) {
                st[k] = st[k + 1u];
            }
            st[L_conv - 1u] = mixed_qkv[(size_t)node * D_conv + c];
        }
    }

    /* Single-pass factorized state reconstruction along accepted path per head. */
    const int n_heads = (int)Hv;
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) if(Hv >= 4u)
#endif
    for (int h = 0; h < n_heads; ++h) {
        const uint32_t hu = (uint32_t)h;
        float *S = rec_state + (size_t)hu * (size_t)Dk * (size_t)Dv;
        const float *kh = k_norm + (size_t)hu * (size_t)T * (size_t)Dk;
        const float *uh = u_factor + (size_t)hu * (size_t)T * (size_t)Dv;
        const float *ldh = log_decay + (size_t)hu * (size_t)T;

        float gamma_p[XENO_DN_TREE_MAX_NODES];
        float g_acc = 0.0f;
        for (uint32_t m = 0u; m < n_accepted; ++m) {
            g_acc += ldh[(uint32_t)accepted_path[m]];
            gamma_p[m] = g_acc;
        }
        const float d_last = expf(g_acc);
        float weights[XENO_DN_TREE_MAX_NODES];
        for (uint32_t m = 0u; m < n_accepted; ++m) {
            float diff = g_acc - gamma_p[m];
            if (diff > 0.0f) diff = 0.0f;
            weights[m] = expf(diff);
        }

        for (uint32_t r = 0u; r < Dk; ++r) {
            float *Sr = S + (size_t)r * (size_t)Dv;
            uint32_t d = 0u;
#if XENO_DN_USE_AVX2
            const __m256 vd = _mm256_set1_ps(d_last);
            for (; d + 8u <= Dv; d += 8u) {
                __m256 sv = _mm256_mul_ps(_mm256_loadu_ps(Sr + d), vd);
                for (uint32_t m = 0u; m < n_accepted; ++m) {
                    uint32_t node = (uint32_t)accepted_path[m];
                    float wk = weights[m] * kh[(size_t)node * (size_t)Dk + (size_t)r];
                    sv = xeno_dn_fmadd_ps(_mm256_set1_ps(wk),
                                          _mm256_loadu_ps(uh + (size_t)node * (size_t)Dv + d),
                                          sv);
                }
                _mm256_storeu_ps(Sr + d, sv);
            }
#endif
            for (; d < Dv; ++d) {
                float sv = Sr[d] * d_last;
                for (uint32_t m = 0u; m < n_accepted; ++m) {
                    uint32_t node = (uint32_t)accepted_path[m];
                    float wk = weights[m] * kh[(size_t)node * (size_t)Dk + (size_t)r];
                    sv += wk * uh[(size_t)node * (size_t)Dv + d];
                }
                Sr[d] = sv;
            }
        }
    }
    return 0;
}

#if defined(__cplusplus)
}
#endif

#endif /* XENO_DELTANET_H */
