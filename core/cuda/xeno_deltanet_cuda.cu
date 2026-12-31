/*
 * core/cuda/xeno_deltanet_cuda.cu — Clean-Room CUDA Kernels for Qwen4-35B-A3B
 *                                   GatedDeltaNet Decode & Speculative verify_chunk
 *
 * SPDX-License-Identifier: MIT
 *
 * STATUS:
 *   - t4_sm75: verified_t4_sm75 (Tesla T4, driver 580.82.07, 15360 MiB, cc=7.5,
 *     git_sha 88ae98c3cee85daea1146288aab727c4ac2772e7,
 *     receipt docs/data/t4_breakthrough_receipt_2026_12_26.json,
 *     sha256 2abf715b9fb15f58ac111bf7a05de7294728cf00328f1645ddc611a0249a7432):
 *     Qwen4-35B-A3B shape (B=1, Hk=16, Hv=32, Dk=128, Dv=128, L_conv=4, D_conv=8192):
 *     K=1 30.597 us (1.000x, 137.1 GB/s), K=4 52.359 us (2.337x, 320.4 GB/s),
 *     K=8 81.985 us (2.992x, 409.3 GB/s), K=16 119.719 us (3.667x, 560.6 GB/s);
 *     max_abs_err_out <= 3.129e-07, max_abs_err_state <= 1.211e-08,
 *     state_xor_rc == 0, state_xor_diffs == 0.
 *   - gb10_sm121: verified_gb10_sm121 (NVIDIA GB10, 580.178.04, cc=12.1,
 *     receipt docs/data/gb10_breakthrough_receipt_2026_12_26.json,
 *     sha256 dd9904a93ea2e483b37acf4ee821e7d88200b5e572780e727386d8c04653bb6f):
 *     K=1 14.330 us (1.001x, 292.7 GB/s), K=4 22.546 us (2.546x, 744.1 GB/s),
 *     K=8 34.836 us (3.292x, 963.2 GB/s), K=16 57.183 us (4.021x, 1173.6 GB/s);
 *     err_out <= 3.576e-07, err_state <= 1.118e-08, state_xor_rc == 0, state_xor_diffs == 0.
 *   - state_edit_cuda: unverified_no_gpu (sm_75/sm_121 parity harness wired in
 *     XENO_DN_CUDA_MAIN for xeno_cuda_deltanet_state_edit_f32; not yet run on GPU).
 *   - Reproduce via notebooks/XENO_T4_BREAKTHROUGH_COLAB.ipynb (Cell 4c) or:
 *       nvcc -O3 -std=c++17 -arch=sm_75 -DXENO_DN_CUDA_MAIN -Icore \
 *            core/cuda/xeno_deltanet_cuda.cu -o /tmp/bench_deltanet_t4
 *
 * DGX Spark (GB10 sm_121) & CUDA Graph constraints:
 *   - zero_copy = 0: bounded cudaMalloc ONLY; NEVER cudaHostRegisterMapped.
 *   - Explicit void *stream_ptr (cudaStream_t) on every C ABI entrypoint for
 *     clean torch.cuda.CUDAGraph capture (no implicit stream 0 launches).
 *   - Zero internal cudaMalloc or cudaDeviceSynchronize inside launch wrappers.
 *
 * Math parity: matches core/xeno_deltanet.h (Qwen3_5GatedDeltaNet + RMSNorm(1+w)):
 *   1. Causal depthwise conv1d state shift + SiLU over K tokens per channel.
 *   2. L2-norm(q, k) with eps=1e-6 and q *= 1/sqrt(Dk).
 *   3. beta = sigmoid(b), decay = exp(-exp(A_log) * softplus(a + dt_bias)).
 *   4. Register-resident recurrence keeping S_h[Dk, Dv] in thread registers across
 *      all K speculative/MTP draft tokens (1 HBM read + 1 HBM write per chunk):
 *        kv_mem = S^T * k
 *        delta  = (v - decay * kv_mem) * beta
 *        S      = decay * S + k * delta^T
 *        o_raw  = S^T * q
 *   5. Gated RMSNorm: out = (o_raw / rms(o_raw)) * norm_w * silu(z).
 */

#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

__device__ __forceinline__ float xeno_dn_cuda_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float xeno_dn_cuda_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

/* ============================================================================
 * 1. Qwen3.5 RMSNorm(1 + w): y[r, j] = (x[r, j] / rms(x[r])) * (1.0f + w[j])
 *    grid=(rows), block=256
 * ========================================================================== */

extern "C" __global__ void xeno_dn_rmsnorm_1pw_kernel(
    const float *__restrict__ d_x,
    const float *__restrict__ d_weight,
    uint32_t rows,
    uint32_t d,
    float eps,
    float *__restrict__ d_out
) {
    uint32_t r = blockIdx.x;
    if (r >= rows) return;

    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;

    const float *xr = d_x + (size_t)r * (size_t)d;
    float *yr = d_out + (size_t)r * (size_t)d;

    float ss = 0.0f;
    for (uint32_t j = tid; j < d; j += 256u) {
        float v = xr[j];
        ss = fmaf(v, v, ss);
    }
    ss = xeno_dn_cuda_warp_sum(ss);

    __shared__ float s_red[8];
    if (lane == 0u) s_red[wid] = ss;
    __syncthreads();

    if (wid == 0u) {
        float wv = (lane < 8u) ? s_red[lane] : 0.0f;
        wv = xeno_dn_cuda_warp_sum(wv);
        if (lane == 0u) {
            s_red[0] = rsqrtf(wv / (float)d + eps);
        }
    }
    __syncthreads();

    float inv_rms = s_red[0];
    for (uint32_t j = tid; j < d; j += 256u) {
        yr[j] = (xr[j] * inv_rms) * (1.0f + d_weight[j]);
    }
}

/* ============================================================================
 * 2. Causal Depthwise Conv1d + State Shift + SiLU over K tokens per channel
 *    grid=((D_conv + 255) / 256, B), block=256
 *    conv_state: [B, D_conv, L_conv] (updated in-place once after K tokens)
 *    conv_w    : [D_conv, L_conv]
 *    mixed_qkv : [B, K, D_conv]
 *    qkv_act   : [B, K, D_conv]
 * ========================================================================== */

extern "C" __global__ void xeno_dn_conv1d_silu_chunk_kernel(
    const float *__restrict__ d_mixed_qkv,
    float       *__restrict__ d_conv_state,
    const float *__restrict__ d_conv_w,
    float       *__restrict__ d_qkv_act,
    uint32_t B,
    uint32_t K,
    uint32_t D_conv,
    uint32_t L_conv
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t b = blockIdx.y;
    if (c >= D_conv || b >= B) return;

    float *st_g = d_conv_state + ((size_t)b * (size_t)D_conv + (size_t)c) * (size_t)L_conv;
    const float *w_g = d_conv_w + (size_t)c * (size_t)L_conv;
    size_t bk_base = (size_t)b * (size_t)K * (size_t)D_conv + (size_t)c;

    if (L_conv <= 8u) {
        float reg_st[8];
        float reg_w[8];
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            if (k < L_conv) {
                reg_st[k] = st_g[k];
                reg_w[k] = w_g[k];
            } else {
                reg_st[k] = 0.0f;
                reg_w[k] = 0.0f;
            }
        }
        for (uint32_t t = 0u; t < K; ++t) {
            size_t idx = bk_base + (size_t)t * (size_t)D_conv;
            float x_new = d_mixed_qkv[idx];
            float acc = 0.0f;
            for (uint32_t k = 0u; k + 1u < L_conv; ++k) {
                reg_st[k] = reg_st[k + 1u];
                acc = fmaf(reg_st[k], reg_w[k], acc);
            }
            reg_st[L_conv - 1u] = x_new;
            acc = fmaf(x_new, reg_w[L_conv - 1u], acc);
            d_qkv_act[idx] = xeno_dn_cuda_silu(acc);
        }
        for (uint32_t k = 0u; k < L_conv; ++k) {
            st_g[k] = reg_st[k];
        }
    } else {
        for (uint32_t t = 0u; t < K; ++t) {
            size_t idx = bk_base + (size_t)t * (size_t)D_conv;
            float x_new = d_mixed_qkv[idx];
            float acc = 0.0f;
            for (uint32_t k = 0u; k + 1u < L_conv; ++k) {
                float sv = st_g[k + 1u];
                st_g[k] = sv;
                acc = fmaf(sv, w_g[k], acc);
            }
            st_g[L_conv - 1u] = x_new;
            acc = fmaf(x_new, w_g[L_conv - 1u], acc);
            d_qkv_act[idx] = xeno_dn_cuda_silu(acc);
        }
    }
}

/* ============================================================================
 * 3. Register-Resident Multi-Token verify_chunk Kernel (DK_FIXED in {64, 128}, Dv <= 128)
 *    grid=(Hv, B), block=128 (4 warps)
 *    Each thread j owns column j of S_h[DK_FIXED, Dv] in registers for all K tokens.
 *    Static shared memory: < 1.2 KiB (safe on sm_75 and sm_121).
 * ========================================================================== */

template <int DK_FIXED>
__global__ void xeno_dn_verify_chunk_reg_kernel(
    const float *__restrict__ d_qkv_act,   /* [B, K, D_conv] */
    const float *__restrict__ d_a_in,      /* [B, K, Hv] */
    const float *__restrict__ d_b_in,      /* [B, K, Hv] */
    const float *__restrict__ d_A_log,     /* [Hv] */
    const float *__restrict__ d_dt_bias,   /* [Hv] */
    const float *__restrict__ d_z_in,      /* [B, K, Hv, Dv] */
    const float *__restrict__ d_norm_w,    /* [Dv] */
    float norm_eps,
    float inv_sqrt_dk,
    float *__restrict__ d_rec_state,       /* [B, Hv, DK_FIXED, Dv] */
    float *__restrict__ d_out,             /* [B, K, Hv, Dv] */
    uint32_t K,
    uint32_t Hk,
    uint32_t Hv,
    uint32_t Dv
) {
    uint32_t h = blockIdx.x;
    uint32_t b = blockIdx.y;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;

    uint32_t group = Hv / Hk;
    uint32_t hk = h / group;
    size_t key_dim = (size_t)Hk * (size_t)DK_FIXED;
    size_t val_dim = (size_t)Hv * (size_t)Dv;
    size_t D_conv = 2u * key_dim + val_dim;

    float *S_h = d_rec_state + ((size_t)b * (size_t)Hv + (size_t)h) * (size_t)DK_FIXED * (size_t)Dv;

    /* Load column tid of S_h into registers ONCE. */
    float s_col[DK_FIXED];
    if (tid < Dv) {
        #pragma unroll
        for (int r = 0; r < DK_FIXED; ++r) {
            s_col[r] = S_h[(size_t)r * (size_t)Dv + (size_t)tid];
        }
    } else {
        #pragma unroll
        for (int r = 0; r < DK_FIXED; ++r) {
            s_col[r] = 0.0f;
        }
    }

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_red[8];
    __shared__ float s_beta;
    __shared__ float s_decay;
    __shared__ float s_inv_rms;

    float a_log_h = d_A_log[h];
    float dt_bias_h = d_dt_bias[h];

    for (uint32_t t = 0u; t < K; ++t) {
        size_t qkv_base = ((size_t)b * (size_t)K + (size_t)t) * D_conv;
        const float *qkv_t = d_qkv_act + qkv_base;
        const float *vr = qkv_t + 2u * key_dim + (size_t)h * (size_t)Dv;
        const float *zr = d_z_in + ((size_t)b * (size_t)K + (size_t)t) * val_dim + (size_t)h * (size_t)Dv;
        float *out_t = d_out + ((size_t)b * (size_t)K + (size_t)t) * val_dim + (size_t)h * (size_t)Dv;

        float q_raw = (tid < (uint32_t)DK_FIXED) ? qkv_t[(size_t)hk * (size_t)DK_FIXED + (size_t)tid] : 0.0f;
        float k_raw = (tid < (uint32_t)DK_FIXED) ? qkv_t[key_dim + (size_t)hk * (size_t)DK_FIXED + (size_t)tid] : 0.0f;

        float q_ss = xeno_dn_cuda_warp_sum(q_raw * q_raw);
        float k_ss = xeno_dn_cuda_warp_sum(k_raw * k_raw);
        if (lane == 0u) {
            s_red[wid] = q_ss;
            s_red[4u + wid] = k_ss;
        }
        __syncthreads();

        if (tid == 0u) {
            float q_tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
            float k_tot = s_red[4] + s_red[5] + s_red[6] + s_red[7];
            s_red[0] = rsqrtf(q_tot + 1e-6f) * inv_sqrt_dk;
            s_red[4] = rsqrtf(k_tot + 1e-6f);

            size_t ab_idx = ((size_t)b * (size_t)K + (size_t)t) * (size_t)Hv + (size_t)h;
            float a_val = d_a_in[ab_idx];
            float b_val = d_b_in[ab_idx];
            s_beta = 1.0f / (1.0f + expf(-b_val));
            float x_sp = a_val + dt_bias_h;
            float sp = (x_sp > 20.0f) ? x_sp : log1pf(expf(x_sp));
            s_decay = expf(-expf(a_log_h) * sp);
        }
        __syncthreads();

        if (tid < (uint32_t)DK_FIXED) {
            s_q[tid] = q_raw * s_red[0];
            s_k[tid] = k_raw * s_red[4];
        }
        __syncthreads();

        float decay = s_decay;
        float beta = s_beta;
        float o_raw_j = 0.0f;

        if (tid < Dv) {
            /* Pass 1 (registers only): kv_mem = S^T * k */
            float kv_mem = 0.0f;
            #pragma unroll
            for (int r = 0; r < DK_FIXED; ++r) {
                kv_mem = fmaf(s_col[r], s_k[r], kv_mem);
            }
            float delta_j = (vr[tid] - decay * kv_mem) * beta;

            /* Pass 2 (registers only): S = decay * S + k * delta^T; o_raw = S^T * q */
            #pragma unroll
            for (int r = 0; r < DK_FIXED; ++r) {
                float sn = fmaf(s_k[r], delta_j, s_col[r] * decay);
                s_col[r] = sn;
                o_raw_j = fmaf(sn, s_q[r], o_raw_j);
            }
        }

        /* Gated RMSNorm reduction across Dv */
        float o_sq = (tid < Dv) ? (o_raw_j * o_raw_j) : 0.0f;
        o_sq = xeno_dn_cuda_warp_sum(o_sq);
        if (lane == 0u) s_red[wid] = o_sq;
        __syncthreads();

        if (tid == 0u) {
            float ss = s_red[0] + s_red[1] + s_red[2] + s_red[3];
            s_inv_rms = rsqrtf(ss / (float)Dv + norm_eps);
        }
        __syncthreads();

        if (tid < Dv) {
            out_t[tid] = (o_raw_j * s_inv_rms) * d_norm_w[tid] * xeno_dn_cuda_silu(zr[tid]);
        }
        __syncthreads();
    }

    /* Write column tid of S_h back to HBM ONCE after all K tokens. */
    if (tid < Dv) {
        #pragma unroll
        for (int r = 0; r < DK_FIXED; ++r) {
            S_h[(size_t)r * (size_t)Dv + (size_t)tid] = s_col[r];
        }
    }
}

/* ============================================================================
 * 4. Generic Fallback verify_chunk Kernel (arbitrary Dk, Dv within 48 KiB SMEM)
 *    grid=(Hv, B), block=128
 *    Dynamic shared memory: (2 * Dk + 2 * Dv + 8) * sizeof(float)
 * ========================================================================== */

extern "C" __global__ void xeno_dn_verify_chunk_generic_kernel(
    const float *__restrict__ d_qkv_act,
    const float *__restrict__ d_a_in,
    const float *__restrict__ d_b_in,
    const float *__restrict__ d_A_log,
    const float *__restrict__ d_dt_bias,
    const float *__restrict__ d_z_in,
    const float *__restrict__ d_norm_w,
    float norm_eps,
    float inv_sqrt_dk,
    float *__restrict__ d_rec_state,
    float *__restrict__ d_out,
    uint32_t K,
    uint32_t Hk,
    uint32_t Hv,
    uint32_t Dk,
    uint32_t Dv
) {
    uint32_t h = blockIdx.x;
    uint32_t b = blockIdx.y;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;

    extern __shared__ float smem[];
    float *s_q = smem;
    float *s_k = s_q + Dk;
    float *s_delta = s_k + Dk;
    float *s_o = s_delta + Dv;
    float *s_red = s_o + Dv;

    __shared__ float s_beta;
    __shared__ float s_decay;
    __shared__ float s_inv_rms;

    uint32_t group = Hv / Hk;
    uint32_t hk = h / group;
    size_t key_dim = (size_t)Hk * (size_t)Dk;
    size_t val_dim = (size_t)Hv * (size_t)Dv;
    size_t D_conv = 2u * key_dim + val_dim;

    float *S_h = d_rec_state + ((size_t)b * (size_t)Hv + (size_t)h) * (size_t)Dk * (size_t)Dv;
    float a_log_h = d_A_log[h];
    float dt_bias_h = d_dt_bias[h];

    for (uint32_t t = 0u; t < K; ++t) {
        size_t qkv_base = ((size_t)b * (size_t)K + (size_t)t) * D_conv;
        const float *qkv_t = d_qkv_act + qkv_base;
        const float *qr = qkv_t + (size_t)hk * (size_t)Dk;
        const float *kr = qkv_t + key_dim + (size_t)hk * (size_t)Dk;
        const float *vr = qkv_t + 2u * key_dim + (size_t)h * (size_t)Dv;
        const float *zr = d_z_in + ((size_t)b * (size_t)K + (size_t)t) * val_dim + (size_t)h * (size_t)Dv;
        float *out_t = d_out + ((size_t)b * (size_t)K + (size_t)t) * val_dim + (size_t)h * (size_t)Dv;

        float q_ss = 0.0f;
        float k_ss = 0.0f;
        for (uint32_t i = tid; i < Dk; i += 128u) {
            float qv = qr[i];
            float kv = kr[i];
            q_ss = fmaf(qv, qv, q_ss);
            k_ss = fmaf(kv, kv, k_ss);
        }
        q_ss = xeno_dn_cuda_warp_sum(q_ss);
        k_ss = xeno_dn_cuda_warp_sum(k_ss);
        if (lane == 0u) {
            s_red[wid] = q_ss;
            s_red[4u + wid] = k_ss;
        }
        __syncthreads();

        if (tid == 0u) {
            float q_tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
            float k_tot = s_red[4] + s_red[5] + s_red[6] + s_red[7];
            s_red[0] = rsqrtf(q_tot + 1e-6f) * inv_sqrt_dk;
            s_red[4] = rsqrtf(k_tot + 1e-6f);

            size_t ab_idx = ((size_t)b * (size_t)K + (size_t)t) * (size_t)Hv + (size_t)h;
            float a_val = d_a_in[ab_idx];
            float b_val = d_b_in[ab_idx];
            s_beta = 1.0f / (1.0f + expf(-b_val));
            float x_sp = a_val + dt_bias_h;
            float sp = (x_sp > 20.0f) ? x_sp : log1pf(expf(x_sp));
            s_decay = expf(-expf(a_log_h) * sp);
        }
        __syncthreads();

        float q_inv = s_red[0];
        float k_inv = s_red[4];
        for (uint32_t i = tid; i < Dk; i += 128u) {
            s_q[i] = qr[i] * q_inv;
            s_k[i] = kr[i] * k_inv;
        }
        __syncthreads();

        float decay = s_decay;
        float beta = s_beta;
        for (uint32_t j = tid; j < Dv; j += 128u) {
            float kv_mem = 0.0f;
            for (uint32_t r = 0u; r < Dk; ++r) {
                kv_mem = fmaf(S_h[(size_t)r * (size_t)Dv + (size_t)j], s_k[r], kv_mem);
            }
            float d_val = (vr[j] - decay * kv_mem) * beta;
            s_delta[j] = d_val;
            float o_val = 0.0f;
            for (uint32_t r = 0u; r < Dk; ++r) {
                float *sp_el = S_h + (size_t)r * (size_t)Dv + (size_t)j;
                float sn = fmaf(s_k[r], d_val, (*sp_el) * decay);
                *sp_el = sn;
                o_val = fmaf(sn, s_q[r], o_val);
            }
            s_o[j] = o_val;
        }
        __syncthreads();

        float o_sq = 0.0f;
        for (uint32_t j = tid; j < Dv; j += 128u) {
            float ov = s_o[j];
            o_sq = fmaf(ov, ov, o_sq);
        }
        o_sq = xeno_dn_cuda_warp_sum(o_sq);
        if (lane == 0u) s_red[wid] = o_sq;
        __syncthreads();

        if (tid == 0u) {
            float ss = s_red[0] + s_red[1] + s_red[2] + s_red[3];
            s_inv_rms = rsqrtf(ss / (float)Dv + norm_eps);
        }
        __syncthreads();

        float inv_rms = s_inv_rms;
        for (uint32_t j = tid; j < Dv; j += 128u) {
            out_t[j] = (s_o[j] * inv_rms) * d_norm_w[j] * xeno_dn_cuda_silu(zr[j]);
        }
        __syncthreads();
    }
}

/* ============================================================================
 * 5. Self-Inverse GPU XOR-Delta Checkpoint Kernel (DeltaNetStateVault)
 * ========================================================================== */

extern "C" __global__ void xeno_dn_state_xor_u32_kernel(
    const uint32_t *__restrict__ d_base,
    const uint32_t *__restrict__ d_cur,
    uint32_t       *__restrict__ d_out,
    size_t n
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        d_out[idx] = d_base[idx] ^ d_cur[idx];
    }
}

/* ============================================================================
 * 6. C ABI Launch Wrappers (explicit stream_ptr, zero internal allocations)
 * ========================================================================== */

extern "C" int xeno_cuda_deltanet_rmsnorm_1pw_f32(
    const float *d_x,
    const float *d_weight,
    uint32_t rows,
    uint32_t d,
    float eps,
    float *d_out,
    void *stream_ptr
) {
    if (!d_x || !d_weight || !d_out || rows == 0u || d == 0u || eps < 0.0f) {
        return -1;
    }
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    xeno_dn_rmsnorm_1pw_kernel<<<rows, 256u, 0, stream>>>(
        d_x, d_weight, rows, d, eps, d_out
    );
    return (int)cudaGetLastError();
}

extern "C" int xeno_cuda_deltanet_verify_chunk_f32(
    const float *d_mixed_qkv,   /* [B, K, D_conv] */
    float       *d_conv_state,  /* [B, D_conv, L_conv] */
    const float *d_conv_w,      /* [D_conv, L_conv] */
    const float *d_a_in,        /* [B, K, Hv] */
    const float *d_b_in,        /* [B, K, Hv] */
    const float *d_A_log,       /* [Hv] */
    const float *d_dt_bias,     /* [Hv] */
    const float *d_z_in,        /* [B, K, Hv, Dv] */
    const float *d_norm_w,      /* [Dv] */
    float        norm_eps,
    float       *d_rec_state,   /* [B, Hv, Dk, Dv] */
    float       *d_out,         /* [B, K, Hv, Dv] */
    float       *d_qkv_act_ws,  /* [B, K, D_conv] caller-provided workspace */
    uint32_t     B,
    uint32_t     K,
    uint32_t     Hk,
    uint32_t     Hv,
    uint32_t     Dk,
    uint32_t     Dv,
    uint32_t     L_conv,
    void        *stream_ptr
) {
    if (!d_mixed_qkv || !d_conv_state || !d_conv_w || !d_a_in || !d_b_in ||
        !d_A_log || !d_dt_bias || !d_z_in || !d_norm_w || !d_rec_state ||
        !d_out || !d_qkv_act_ws) {
        return -1;
    }
    if (B == 0u || K == 0u || Hk == 0u || Hv == 0u || (Hv % Hk) != 0u ||
        Dk == 0u || Dv == 0u || L_conv == 0u || norm_eps < 0.0f) {
        return -1;
    }

    cudaStream_t stream = (cudaStream_t)stream_ptr;
    uint32_t D_conv = 2u * Hk * Dk + Hv * Dv;
    dim3 conv_grid((D_conv + 255u) / 256u, B);
    xeno_dn_conv1d_silu_chunk_kernel<<<conv_grid, 256u, 0, stream>>>(
        d_mixed_qkv, d_conv_state, d_conv_w, d_qkv_act_ws, B, K, D_conv, L_conv
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;

    float inv_sqrt_dk = 1.0f / sqrtf((float)Dk);
    dim3 head_grid(Hv, B);
    if (Dk == 128u && Dv <= 128u) {
        xeno_dn_verify_chunk_reg_kernel<128><<<head_grid, 128u, 0, stream>>>(
            d_qkv_act_ws, d_a_in, d_b_in, d_A_log, d_dt_bias, d_z_in,
            d_norm_w, norm_eps, inv_sqrt_dk, d_rec_state, d_out,
            K, Hk, Hv, Dv
        );
    } else if (Dk == 64u && Dv <= 128u) {
        xeno_dn_verify_chunk_reg_kernel<64><<<head_grid, 128u, 0, stream>>>(
            d_qkv_act_ws, d_a_in, d_b_in, d_A_log, d_dt_bias, d_z_in,
            d_norm_w, norm_eps, inv_sqrt_dk, d_rec_state, d_out,
            K, Hk, Hv, Dv
        );
    } else {
        size_t smem_bytes = (size_t)(2u * Dk + 2u * Dv + 8u) * sizeof(float);
        if (smem_bytes > 48u * 1024u) return -1;
        xeno_dn_verify_chunk_generic_kernel<<<head_grid, 128u, smem_bytes, stream>>>(
            d_qkv_act_ws, d_a_in, d_b_in, d_A_log, d_dt_bias, d_z_in,
            d_norm_w, norm_eps, inv_sqrt_dk, d_rec_state, d_out,
            K, Hk, Hv, Dk, Dv
        );
    }
    return (int)cudaGetLastError();
}

extern "C" int xeno_cuda_deltanet_state_xor_u32(
    const uint32_t *d_base,
    const uint32_t *d_cur,
    uint32_t       *d_out,
    size_t          n,
    void           *stream_ptr
) {
    if (n == 0u) return 0;
    if (!d_base || !d_cur || !d_out) return -1;
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    size_t blocks = (n + 255u) / 256u;
    if (blocks > 2147483647u) return -1;
    xeno_dn_state_xor_u32_kernel<<<(unsigned int)blocks, 256u, 0, stream>>>(
        d_base, d_cur, d_out, n
    );
    return (int)cudaGetLastError();
}

#ifndef XENO_DN_EDIT_AFFINE
#define XENO_DN_EDIT_AFFINE         0
#endif
#ifndef XENO_DN_EDIT_NORM_PRESERVED
#define XENO_DN_EDIT_NORM_PRESERVED 1
#endif

static __device__ __forceinline__ double xeno_dn_cuda_warp_sum_f64(double v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

extern "C" __global__ void xeno_dn_state_edit_f32_kernel(
    float       *__restrict__ d_rec_state,
    const float *__restrict__ d_bias,
    const float *__restrict__ d_gate,
    uint32_t                  Hv,
    uint32_t                  Dk,
    uint32_t                  Dv,
    float                     strength,
    float                     scale,
    float                     eps,
    int                       mode
) {
    const uint32_t row_idx = blockIdx.x;
    if (row_idx >= Hv * Dk) return;
    const size_t row_off = (size_t)row_idx * (size_t)Dv;
    float *row = d_rec_state + row_off;
    const float *b_row = d_bias ? (d_bias + row_off) : nullptr;
    const float g = d_gate ? (1.0f + strength * d_gate[row_idx]) : 1.0f;
    const float b_coeff = strength * scale;

    __shared__ double s_warp[4];
    __shared__ double s_norm0_sq;
    __shared__ double s_norm1_sq;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;

    if (mode == XENO_DN_EDIT_NORM_PRESERVED) {
        double p0 = 0.0;
        for (uint32_t v = tid; v < Dv; v += blockDim.x) {
            const double val = (double)row[v];
            p0 += val * val;
        }
        p0 = xeno_dn_cuda_warp_sum_f64(p0);
        if (lane == 0u) s_warp[warp] = p0;
        __syncthreads();
        if (tid == 0u) s_norm0_sq = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3];
        __syncthreads();
    }

    double p1 = 0.0;
    for (uint32_t v = tid; v < Dv; v += blockDim.x) {
        const float nv = b_row ? fmaf(b_coeff, b_row[v], g * row[v]) : (g * row[v]);
        row[v] = nv;
        if (mode == XENO_DN_EDIT_NORM_PRESERVED) {
            const double dn = (double)nv;
            p1 += dn * dn;
        }
    }

    if (mode == XENO_DN_EDIT_NORM_PRESERVED) {
        p1 = xeno_dn_cuda_warp_sum_f64(p1);
        if (lane == 0u) s_warp[warp] = p1;
        __syncthreads();
        if (tid == 0u) s_norm1_sq = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3];
        __syncthreads();
        const double eps_sq = (double)eps * (double)eps;
        if (s_norm0_sq > eps_sq && s_norm1_sq > eps_sq) {
            const float rescale = (float)sqrt(s_norm0_sq / s_norm1_sq);
            for (uint32_t v = tid; v < Dv; v += blockDim.x) {
                row[v] *= rescale;
            }
        }
    }
}

extern "C" int xeno_cuda_deltanet_state_edit_f32(
    float       *d_rec_state,
    const float *d_bias,
    const float *d_gate,
    uint32_t     Hv,
    uint32_t     Dk,
    uint32_t     Dv,
    float        strength,
    float        scale,
    float        eps,
    int          mode,
    void        *stream_ptr
) {
    if (!d_rec_state || Hv == 0u || Dk == 0u || Dv == 0u) return -1;
    if (mode != XENO_DN_EDIT_AFFINE && mode != XENO_DN_EDIT_NORM_PRESERVED) return -1;
    if (!isfinite(strength) || !isfinite(scale) || !isfinite(eps) || eps < 0.0f) return -1;
    if (strength == 0.0f) return 0;
    if (!d_bias && !d_gate) return 0;
    const size_t rows = (size_t)Hv * (size_t)Dk;
    if (rows > 2147483647u) return -1;
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    xeno_dn_state_edit_f32_kernel<<<(unsigned int)rows, 128u, 0, stream>>>(
        d_rec_state, d_bias, d_gate, Hv, Dk, Dv, strength, scale, eps, mode
    );
    return (int)cudaGetLastError();
}

/* ============================================================================
 * 7. Standalone T4/GB10 Verification & Benchmark Harness (-DXENO_DN_CUDA_MAIN)
 * ========================================================================== */

#ifdef XENO_DN_CUDA_MAIN

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

#include "../xeno_deltanet.h"

#define DN_CHECK(expr) do {                                                    \
    cudaError_t _e = (expr);                                                   \
    if (_e != cudaSuccess) {                                                   \
        fprintf(stderr, "CUDA error %d (%s) at %s:%d\n",                       \
                (int)_e, cudaGetErrorString(_e), __FILE__, __LINE__);          \
        return 1;                                                              \
    }                                                                          \
} while (0)

static uint64_t dn_rng_state = 0x9E3779B97F4A7C15ULL;
static float dn_rand_f32(float scale) {
    uint64_t x = (dn_rng_state += 0x9E3779B97F4A7C15ULL);
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x = x ^ (x >> 31);
    float u = (float)(x & 0xFFFFFFu) / (float)0x1000000u;
    return (u * 2.0f - 1.0f) * scale;
}

int main(void) {
    cudaDeviceProp prop;
    DN_CHECK(cudaGetDeviceProperties(&prop, 0));

    const uint32_t B = 1u;
    const uint32_t Hk = 16u;
    const uint32_t Hv = 32u;
    const uint32_t Dk = 128u;
    const uint32_t Dv = 128u;
    const uint32_t L_conv = 4u;
    const float norm_eps = 1e-6f;
    const uint32_t D_conv = 2u * Hk * Dk + Hv * Dv; /* 8192 */
    const uint32_t Ks[4] = {1u, 4u, 8u, 16u};
    const size_t state_n = (size_t)B * Hv * Dk * Dv;
    const size_t conv_n = (size_t)B * D_conv * L_conv;

    cudaStream_t stream = nullptr;
    DN_CHECK(cudaStreamCreate(&stream));

    std::vector<float> h_conv_w((size_t)D_conv * L_conv);
    std::vector<float> h_A_log(Hv), h_dt_bias(Hv), h_norm_w(Dv);
    std::vector<float> h_state_init(state_n), h_conv_init(conv_n);
    for (auto &v : h_conv_w) v = dn_rand_f32(0.25f);
    for (auto &v : h_A_log) v = dn_rand_f32(0.5f) - 1.0f;
    for (auto &v : h_dt_bias) v = dn_rand_f32(0.2f);
    for (auto &v : h_norm_w) v = 1.0f + dn_rand_f32(0.1f);
    for (auto &v : h_state_init) v = dn_rand_f32(0.05f);
    for (auto &v : h_conv_init) v = dn_rand_f32(0.1f);

    float *d_conv_w = nullptr, *d_A_log = nullptr, *d_dt_bias = nullptr, *d_norm_w = nullptr;
    float *d_state_init = nullptr, *d_conv_init = nullptr;
    float *d_state = nullptr, *d_conv = nullptr, *d_xor_buf = nullptr, *d_xor_rec = nullptr;
    DN_CHECK(cudaMalloc(&d_conv_w, h_conv_w.size() * sizeof(float)));
    DN_CHECK(cudaMalloc(&d_A_log, Hv * sizeof(float)));
    DN_CHECK(cudaMalloc(&d_dt_bias, Hv * sizeof(float)));
    DN_CHECK(cudaMalloc(&d_norm_w, Dv * sizeof(float)));
    DN_CHECK(cudaMalloc(&d_state_init, state_n * sizeof(float)));
    DN_CHECK(cudaMalloc(&d_conv_init, conv_n * sizeof(float)));
    DN_CHECK(cudaMalloc(&d_state, state_n * sizeof(float)));
    DN_CHECK(cudaMalloc(&d_conv, conv_n * sizeof(float)));
    DN_CHECK(cudaMalloc(&d_xor_buf, state_n * sizeof(float)));
    DN_CHECK(cudaMalloc(&d_xor_rec, state_n * sizeof(float)));

    DN_CHECK(cudaMemcpy(d_conv_w, h_conv_w.data(), h_conv_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    DN_CHECK(cudaMemcpy(d_A_log, h_A_log.data(), Hv * sizeof(float), cudaMemcpyHostToDevice));
    DN_CHECK(cudaMemcpy(d_dt_bias, h_dt_bias.data(), Hv * sizeof(float), cudaMemcpyHostToDevice));
    DN_CHECK(cudaMemcpy(d_norm_w, h_norm_w.data(), Dv * sizeof(float), cudaMemcpyHostToDevice));
    DN_CHECK(cudaMemcpy(d_state_init, h_state_init.data(), state_n * sizeof(float), cudaMemcpyHostToDevice));
    DN_CHECK(cudaMemcpy(d_conv_init, h_conv_init.data(), conv_n * sizeof(float), cudaMemcpyHostToDevice));

    /* Check GPU state XOR self-inverse bit-exactness */
    int rc_xor = xeno_cuda_deltanet_state_xor_u32(
        (const uint32_t *)d_state_init, (const uint32_t *)d_conv_w,
        (uint32_t *)d_xor_buf, state_n < h_conv_w.size() ? state_n : h_conv_w.size(), stream);
    size_t xor_n = state_n < h_conv_w.size() ? state_n : h_conv_w.size();
    int rc_xor2 = xeno_cuda_deltanet_state_xor_u32(
        (const uint32_t *)d_state_init, (const uint32_t *)d_xor_buf,
        (uint32_t *)d_xor_rec, xor_n, stream);
    DN_CHECK(cudaStreamSynchronize(stream));
    std::vector<uint32_t> h_cw_bits(xor_n), h_rec_bits(xor_n);
    memcpy(h_cw_bits.data(), h_conv_w.data(), xor_n * sizeof(uint32_t));
    DN_CHECK(cudaMemcpy(h_rec_bits.data(), d_xor_rec, xor_n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    uint64_t xor_diffs = 0u;
    for (size_t i = 0u; i < xor_n; ++i) {
        if (h_cw_bits[i] != h_rec_bits[i]) ++xor_diffs;
    }

    printf("{\n");
    printf("  \"status\": \"measured\",\n");
    printf("  \"device\": \"%s\",\n", prop.name);
    printf("  \"compute_cap\": \"%d.%d\",\n", prop.major, prop.minor);
    printf("  \"shape\": {\"B\": %u, \"Hk\": %u, \"Hv\": %u, \"Dk\": %u, \"Dv\": %u, \"L_conv\": %u, \"D_conv\": %u},\n",
           B, Hk, Hv, Dk, Dv, L_conv, D_conv);
    printf("  \"state_xor_rc\": %d,\n", (rc_xor == 0 && rc_xor2 == 0) ? 0 : -1);
    printf("  \"state_xor_diffs\": %llu,\n", (unsigned long long)xor_diffs);
    printf("  \"verify_chunk_results\": [\n");

    cudaEvent_t ev0, ev1;
    DN_CHECK(cudaEventCreate(&ev0));
    DN_CHECK(cudaEventCreate(&ev1));

    for (int ci = 0; ci < 4; ++ci) {
        uint32_t K = Ks[ci];
        size_t qkv_n = (size_t)B * K * D_conv;
        size_t ab_n = (size_t)B * K * Hv;
        size_t z_n = (size_t)B * K * Hv * Dv;

        std::vector<float> h_qkv(qkv_n), h_a(ab_n), h_b(ab_n), h_z(z_n);
        for (auto &v : h_qkv) v = dn_rand_f32(0.5f);
        for (auto &v : h_a) v = dn_rand_f32(0.3f);
        for (auto &v : h_b) v = dn_rand_f32(0.3f);
        for (auto &v : h_z) v = dn_rand_f32(0.5f);

        std::vector<float> h_state_ref = h_state_init;
        std::vector<float> h_conv_ref = h_conv_init;
        std::vector<float> h_out_ref(z_n, 0.0f);
        int cpu_rc = xeno_deltanet_verify_chunk_f32(
            h_qkv.data(), h_conv_ref.data(), h_conv_w.data(),
            h_a.data(), h_b.data(), h_A_log.data(), h_dt_bias.data(),
            h_z.data(), h_norm_w.data(), norm_eps,
            h_state_ref.data(), h_out_ref.data(),
            K, Hk, Hv, Dk, Dv, L_conv
        );

        float *d_qkv = nullptr, *d_a = nullptr, *d_b = nullptr, *d_z = nullptr;
        float *d_out = nullptr, *d_ws = nullptr;
        DN_CHECK(cudaMalloc(&d_qkv, qkv_n * sizeof(float)));
        DN_CHECK(cudaMalloc(&d_a, ab_n * sizeof(float)));
        DN_CHECK(cudaMalloc(&d_b, ab_n * sizeof(float)));
        DN_CHECK(cudaMalloc(&d_z, z_n * sizeof(float)));
        DN_CHECK(cudaMalloc(&d_out, z_n * sizeof(float)));
        DN_CHECK(cudaMalloc(&d_ws, qkv_n * sizeof(float)));

        DN_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), qkv_n * sizeof(float), cudaMemcpyHostToDevice));
        DN_CHECK(cudaMemcpy(d_a, h_a.data(), ab_n * sizeof(float), cudaMemcpyHostToDevice));
        DN_CHECK(cudaMemcpy(d_b, h_b.data(), ab_n * sizeof(float), cudaMemcpyHostToDevice));
        DN_CHECK(cudaMemcpy(d_z, h_z.data(), z_n * sizeof(float), cudaMemcpyHostToDevice));

        /* Accuracy run */
        DN_CHECK(cudaMemcpy(d_state, d_state_init, state_n * sizeof(float), cudaMemcpyDeviceToDevice));
        DN_CHECK(cudaMemcpy(d_conv, d_conv_init, conv_n * sizeof(float), cudaMemcpyDeviceToDevice));
        int gpu_rc = xeno_cuda_deltanet_verify_chunk_f32(
            d_qkv, d_conv, d_conv_w, d_a, d_b, d_A_log, d_dt_bias,
            d_z, d_norm_w, norm_eps, d_state, d_out, d_ws,
            B, K, Hk, Hv, Dk, Dv, L_conv, stream
        );
        DN_CHECK(cudaStreamSynchronize(stream));

        std::vector<float> h_out_gpu(z_n), h_state_gpu(state_n);
        DN_CHECK(cudaMemcpy(h_out_gpu.data(), d_out, z_n * sizeof(float), cudaMemcpyDeviceToHost));
        DN_CHECK(cudaMemcpy(h_state_gpu.data(), d_state, state_n * sizeof(float), cudaMemcpyDeviceToHost));

        float max_err_out = 0.0f, max_err_state = 0.0f;
        for (size_t i = 0u; i < z_n; ++i) {
            float e = fabsf(h_out_gpu[i] - h_out_ref[i]);
            if (e > max_err_out) max_err_out = e;
        }
        for (size_t i = 0u; i < state_n; ++i) {
            float e = fabsf(h_state_gpu[i] - h_state_ref[i]);
            if (e > max_err_state) max_err_state = e;
        }

        const int warmup = 10;
        const int iters = 50;

        /* Sequential K=1 launches */
        for (int it = 0; it < warmup; ++it) {
            for (uint32_t t = 0u; t < K; ++t) {
                xeno_cuda_deltanet_verify_chunk_f32(
                    d_qkv + (size_t)t * D_conv, d_conv, d_conv_w,
                    d_a + (size_t)t * Hv, d_b + (size_t)t * Hv,
                    d_A_log, d_dt_bias,
                    d_z + (size_t)t * Hv * Dv, d_norm_w, norm_eps,
                    d_state, d_out + (size_t)t * Hv * Dv, d_ws,
                    B, 1u, Hk, Hv, Dk, Dv, L_conv, stream
                );
            }
        }
        DN_CHECK(cudaStreamSynchronize(stream));
        DN_CHECK(cudaEventRecord(ev0, stream));
        for (int it = 0; it < iters; ++it) {
            for (uint32_t t = 0u; t < K; ++t) {
                xeno_cuda_deltanet_verify_chunk_f32(
                    d_qkv + (size_t)t * D_conv, d_conv, d_conv_w,
                    d_a + (size_t)t * Hv, d_b + (size_t)t * Hv,
                    d_A_log, d_dt_bias,
                    d_z + (size_t)t * Hv * Dv, d_norm_w, norm_eps,
                    d_state, d_out + (size_t)t * Hv * Dv, d_ws,
                    B, 1u, Hk, Hv, Dk, Dv, L_conv, stream
                );
            }
        }
        DN_CHECK(cudaEventRecord(ev1, stream));
        DN_CHECK(cudaEventSynchronize(ev1));
        float seq_ms = 0.0f;
        DN_CHECK(cudaEventElapsedTime(&seq_ms, ev0, ev1));
        float seq_us = (seq_ms * 1000.0f) / (float)iters;

        /* Fused K-token verify_chunk launch */
        for (int it = 0; it < warmup; ++it) {
            xeno_cuda_deltanet_verify_chunk_f32(
                d_qkv, d_conv, d_conv_w, d_a, d_b, d_A_log, d_dt_bias,
                d_z, d_norm_w, norm_eps, d_state, d_out, d_ws,
                B, K, Hk, Hv, Dk, Dv, L_conv, stream
            );
        }
        DN_CHECK(cudaStreamSynchronize(stream));
        DN_CHECK(cudaEventRecord(ev0, stream));
        for (int it = 0; it < iters; ++it) {
            xeno_cuda_deltanet_verify_chunk_f32(
                d_qkv, d_conv, d_conv_w, d_a, d_b, d_A_log, d_dt_bias,
                d_z, d_norm_w, norm_eps, d_state, d_out, d_ws,
                B, K, Hk, Hv, Dk, Dv, L_conv, stream
            );
        }
        DN_CHECK(cudaEventRecord(ev1, stream));
        DN_CHECK(cudaEventSynchronize(ev1));
        float fused_ms = 0.0f;
        DN_CHECK(cudaEventElapsedTime(&fused_ms, ev0, ev1));
        float fused_us = (fused_ms * 1000.0f) / (float)iters;

        /* Logical state RW bytes if done sequentially (2 * K * state_bytes) vs actual fused */
        double seq_logical_bytes = (double)K * 2.0 * (double)state_n * sizeof(float);
        double eff_bw_gbs = (seq_logical_bytes / (fused_us * 1e-6)) / 1e9;

        printf("    {\"K\": %u, \"cpu_rc\": %d, \"gpu_rc\": %d, \"seq_us\": %.3f, \"fused_us\": %.3f, "
               "\"speedup\": %.4f, \"eff_seq_state_bw_gbs\": %.3f, "
               "\"max_abs_err_out\": %.3e, \"max_abs_err_state\": %.3e}%s\n",
               K, cpu_rc, gpu_rc, seq_us, fused_us,
               (fused_us > 0.0f) ? (seq_us / fused_us) : 0.0f,
               eff_bw_gbs, max_err_out, max_err_state, (ci < 3) ? "," : "");

        cudaFree(d_qkv);
        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_z);
        cudaFree(d_out);
        cudaFree(d_ws);
    }

    printf("  ],\n");

    /* One-shot state_edit GPU vs CPU parity (affine + norm-preserved) */
    {
        std::vector<float> h_b(state_n), h_g((size_t)Hv * Dk);
        for (size_t i = 0; i < state_n; ++i) h_b[i] = dn_randf(&rng, 0.4f);
        for (size_t i = 0; i < h_g.size(); ++i) h_g[i] = dn_randf(&rng, 0.3f);
        float *d_eb = nullptr, *d_eg = nullptr;
        DN_CHECK(cudaMalloc(&d_eb, state_n * sizeof(float)));
        DN_CHECK(cudaMalloc(&d_eg, h_g.size() * sizeof(float)));
        DN_CHECK(cudaMemcpy(d_eb, h_b.data(), state_n * sizeof(float), cudaMemcpyHostToDevice));
        DN_CHECK(cudaMemcpy(d_eg, h_g.data(), h_g.size() * sizeof(float), cudaMemcpyHostToDevice));

        double max_aff_err = 0.0, max_nrm_err = 0.0;
        for (int mode = 0; mode <= 1; ++mode) {
            std::vector<float> cpu_s = h_state_init;
            std::vector<float> gpu_s(state_n);
            (void)xeno_deltanet_state_edit_f32(cpu_s.data(), h_b.data(), h_g.data(), Hv, Dk, Dv, 0.75f, 0.07f, 1e-12f, mode);
            DN_CHECK(cudaMemcpy(d_state, h_state_init.data(), state_n * sizeof(float), cudaMemcpyHostToDevice));
            int erc = xeno_cuda_deltanet_state_edit_f32(d_state, d_eb, d_eg, Hv, Dk, Dv, 0.75f, 0.07f, 1e-12f, mode, stream);
            DN_CHECK(cudaStreamSynchronize(stream));
            DN_CHECK(cudaMemcpy(gpu_s.data(), d_state, state_n * sizeof(float), cudaMemcpyDeviceToHost));
            double em = 0.0;
            if (erc == 0) {
                for (size_t i = 0; i < state_n; ++i) {
                    double d = fabs((double)gpu_s[i] - (double)cpu_s[i]);
                    if (d > em) em = d;
                }
            } else {
                em = -1.0;
            }
            if (mode == 0) max_aff_err = em; else max_nrm_err = em;
        }
        printf("  \"state_edit_max_err_affine\": %.3e,\n  \"state_edit_max_err_norm_preserved\": %.3e\n}\n",
               max_aff_err, max_nrm_err);
        cudaFree(d_eb);
        cudaFree(d_eg);
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_conv_w);
    cudaFree(d_A_log);
    cudaFree(d_dt_bias);
    cudaFree(d_norm_w);
    cudaFree(d_state_init);
    cudaFree(d_conv_init);
    cudaFree(d_state);
    cudaFree(d_conv);
    cudaFree(d_xor_buf);
    cudaFree(d_xor_rec);
    cudaStreamDestroy(stream);
    return 0;
}

#endif /* XENO_DN_CUDA_MAIN */
