/*
 * core/cuda/xeno_zipkv_cuda.cu — Clean-Room CUDA Kernels for SplitZip BF16/FP8
 *                                & ZipFusion Nibble-12b Decode Attention
 *
 * SPDX-License-Identifier: MIT
 *
 * STATUS:
 *   - v1 kernels: verified_t4_sm75 (Tesla T4, driver 580.82.07, CUDA 13.0,
 *     receipt docs/data/t4_breakthrough_receipt_2026_12_26.json,
 *     sha256 bae4e4d084755fd3e3d3f5ce7be378eb8d8891418b36679203fcec81034289f0):
 *     SplitZip BF16 67.898 GB/s enc / 71.284 GB/s dec (memcmp == 0),
 *     SplitZip FP8 E5M2 83.619 GB/s dec (memcmp == 0),
 *     single-warp Nibble-12b 4K d=128 attend 4618.30 us (max_abs_err = 1.043e-07).
 *   - v2 kernels (vec8 decode + FlashDecoding split-K attention): unverified_no_gpu
 *   - gb10_sm121: unverified_no_gpu
 *
 * DGX Spark (GB10 sm_121) constraints:
 *   - zero_copy = 0: bounded cudaMalloc staging ONLY; NEVER cudaHostRegisterMapped.
 *   - Low INT32-op budget (<= 2.5 INT32 ops/HBM byte target) using shift/mask nibble
 *     decode with offline-calibrated codebook held in constant/shared memory.
 */

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#define XENO_ZKV_ESC_BF16 15u
#define XENO_ZKV_ESC_FP8  7u

__device__ __forceinline__ float xeno_zkv_bf16_bits_to_f32(uint16_t bits) {
    return __uint_as_float(((uint32_t)bits) << 16);
}

/* Offline-calibrated SplitZip BF16 codebook (top-15 exponents -> 0..14, 15=escape). */
struct XenoZipKvCudaBf16Codebook {
    uint8_t exp_to_code[256];
    uint8_t code_to_exp[16];
};

/*
 * SplitZip BF16 encode kernel (2 elements per thread -> 1 packed code byte).
 * Sparse escape entries are appended via atomicAdd(d_esc_count, 1).
 */
extern "C" __global__ void xeno_splitzip_bf16_encode_kernel(
    const uint16_t *__restrict__ d_in,
    size_t n_elems,
    const XenoZipKvCudaBf16Codebook cb,
    uint8_t *__restrict__ d_codes,
    uint8_t *__restrict__ d_sm,
    uint32_t *__restrict__ d_esc_pos,
    uint8_t *__restrict__ d_esc_exp,
    uint32_t esc_cap,
    uint32_t *__restrict__ d_esc_count
) {
    size_t pair_idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t i0 = pair_idx * 2u;
    if (i0 >= n_elems) return;

    uint16_t u0 = d_in[i0];
    uint8_t e0 = (uint8_t)((u0 >> 7) & 0xFFu);
    uint8_t c0 = cb.exp_to_code[e0];
    d_sm[i0] = (uint8_t)(((u0 >> 8) & 0x80u) | (u0 & 0x7Fu));
    if (c0 == XENO_ZKV_ESC_BF16) {
        uint32_t slot = atomicAdd(d_esc_count, 1u);
        if (slot < esc_cap) {
            d_esc_pos[slot] = (uint32_t)i0;
            d_esc_exp[slot] = e0;
        }
    }

    uint8_t c1 = 0u;
    size_t i1 = i0 + 1u;
    if (i1 < n_elems) {
        uint16_t u1 = d_in[i1];
        uint8_t e1 = (uint8_t)((u1 >> 7) & 0xFFu);
        c1 = cb.exp_to_code[e1];
        d_sm[i1] = (uint8_t)(((u1 >> 8) & 0x80u) | (u1 & 0x7Fu));
        if (c1 == XENO_ZKV_ESC_BF16) {
            uint32_t slot = atomicAdd(d_esc_count, 1u);
            if (slot < esc_cap) {
                d_esc_pos[slot] = (uint32_t)i1;
                d_esc_exp[slot] = e1;
            }
        }
    }
    d_codes[pair_idx] = (uint8_t)((c0 & 0x0Fu) | ((c1 & 0x0Fu) << 4));
}

/*
 * SplitZip BF16 dense decode kernel followed by sparse escape scatter.
 */
extern "C" __global__ void xeno_splitzip_bf16_decode_dense_kernel(
    const uint8_t *__restrict__ d_codes,
    const uint8_t *__restrict__ d_sm,
    size_t n_elems,
    const XenoZipKvCudaBf16Codebook cb,
    uint16_t *__restrict__ d_out
) {
    size_t pair_idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t i0 = pair_idx * 2u;
    if (i0 >= n_elems) return;

    uint8_t byte = d_codes[pair_idx];
    uint8_t s0 = d_sm[i0];
    uint16_t e0 = (uint16_t)cb.code_to_exp[byte & 0x0Fu];
    d_out[i0] = (uint16_t)((((uint16_t)(s0 & 0x80u)) << 8) | (e0 << 7) | (s0 & 0x7Fu));

    size_t i1 = i0 + 1u;
    if (i1 < n_elems) {
        uint8_t s1 = d_sm[i1];
        uint16_t e1 = (uint16_t)cb.code_to_exp[byte >> 4];
        d_out[i1] = (uint16_t)((((uint16_t)(s1 & 0x80u)) << 8) | (e1 << 7) | (s1 & 0x7Fu));
    }
}

extern "C" __global__ void xeno_splitzip_bf16_apply_escapes_kernel(
    uint16_t *__restrict__ d_out,
    const uint32_t *__restrict__ d_esc_pos,
    const uint8_t *__restrict__ d_esc_exp,
    uint32_t esc_count
) {
    uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= esc_count) return;
    uint32_t idx = d_esc_pos[k];
    d_out[idx] = (uint16_t)((d_out[idx] & 0x807Fu) | (((uint16_t)d_esc_exp[k]) << 7));
}

/*
 * SplitZip FP8 E5M2 decode kernel (4 elements = 3 packed dense bytes = 24 bits).
 * Sparse escape scatter runs immediately after as a lightweight launch.
 */
extern "C" __global__ void xeno_splitzip_fp8_e5m2_decode_dense_kernel(
    const uint8_t *__restrict__ d_dense,
    size_t n_elems,
    const uint8_t *__restrict__ d_code_to_exp, /* 8 entries */
    uint8_t *__restrict__ d_out
) {
    size_t group = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t base = group * 4u;
    if (base >= n_elems) return;

    size_t bpos = group * 3u;
    uint32_t word = (uint32_t)d_dense[bpos]
                  | ((uint32_t)d_dense[bpos + 1u] << 8)
                  | ((uint32_t)d_dense[bpos + 2u] << 16);
    #pragma unroll
    for (int lane = 0; lane < 4; ++lane) {
        size_t i = base + (size_t)lane;
        if (i >= n_elems) break;
        uint32_t sym = (word >> (lane * 6)) & 0x3Fu;
        uint8_t code = (uint8_t)(sym >> 3);
        uint8_t sm = (uint8_t)(sym & 0x07u);
        uint8_t e = d_code_to_exp[code];
        d_out[i] = (uint8_t)(((sm & 0x04u) << 5) | ((e & 0x1Fu) << 2) | (sm & 0x03u));
    }
}

/*
 * ZipFusion Fused Nibble-12b Single-Query Decode Attention (1 CTA per head).
 * Decompresses K/V on the fly directly inside registers — zero HBM writeback.
 */
extern "C" __global__ void xeno_zipkv_attend_nibble12_kernel(
    const float *__restrict__ d_q,        /* [head_dim] */
    const uint8_t *__restrict__ d_k_codes,
    const uint8_t *__restrict__ d_k_sm,
    const uint8_t *__restrict__ d_v_codes,
    const uint8_t *__restrict__ d_v_sm,
    const uint8_t *__restrict__ d_k_c2e,  /* 16 entries */
    const uint8_t *__restrict__ d_v_c2e,  /* 16 entries */
    uint32_t n_tokens,
    uint32_t head_dim,
    float scale,
    float *__restrict__ d_out             /* [head_dim] */
) {
    /* Reference single-warp prototype; escape-patched pages use pre-scatter or shared lookup. */
    uint32_t lane = threadIdx.x;
    if (lane >= 32u) return;

    float m_run = -1e30f;
    float l_run = 0.0f;
    extern __shared__ float smem_out[];
    for (uint32_t d = lane; d < head_dim; d += 32u) smem_out[d] = 0.0f;
    __syncwarp();

    for (uint32_t t = 0u; t < n_tokens; ++t) {
        size_t base = (size_t)t * (size_t)head_dim;
        float partial = 0.0f;
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            size_t idx = base + d;
            uint8_t byte = d_k_codes[idx >> 1];
            uint8_t c = (idx & 1u) ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0Fu);
            uint8_t s = d_k_sm[idx];
            uint16_t bits = (uint16_t)((((uint16_t)(s & 0x80u)) << 8) | ((uint16_t)d_k_c2e[c] << 7) | (s & 0x7Fu));
            float k_val = xeno_zkv_bf16_bits_to_f32(bits);
            partial += d_q[d] * k_val;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            partial += __shfl_down_sync(0xFFFFFFFFu, partial, off);
        }
        float score = __shfl_sync(0xFFFFFFFFu, partial * scale, 0);
        float m_new = fmaxf(m_run, score);
        float alpha = (l_run == 0.0f) ? 0.0f : expf(m_run - m_new);
        float beta = expf(score - m_new);
        l_run = l_run * alpha + beta;

        for (uint32_t d = lane; d < head_dim; d += 32u) {
            size_t idx = base + d;
            uint8_t byte = d_v_codes[idx >> 1];
            uint8_t c = (idx & 1u) ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0Fu);
            uint8_t s = d_v_sm[idx];
            uint16_t bits = (uint16_t)((((uint16_t)(s & 0x80u)) << 8) | ((uint16_t)d_v_c2e[c] << 7) | (s & 0x7Fu));
            float v_val = xeno_zkv_bf16_bits_to_f32(bits);
            smem_out[d] = smem_out[d] * alpha + v_val * beta;
        }
        m_run = m_new;
    }

    float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    for (uint32_t d = lane; d < head_dim; d += 32u) {
        d_out[d] = smem_out[d] * inv_l;
    }
}

/* ============================================================================
 * v2 High-Throughput CUDA Kernels (STATUS: v2_unverified_no_gpu)
 *   1. xeno_splitzip_bf16_decode_vec8_kernel:
 *      8 elements/thread, shared-memory 16B LUT, uint32 code load, uint2 sm load,
 *      128-bit coalesced uint4 store (vs scalar uint8/uint16 loads in v1).
 *   2. xeno_zipkv_attend_nibble12_splitk_kernel + reduce:
 *      FlashDecoding-style multi-CTA Split-K (e.g. 32 CTAs x 4 warps = 4096 threads)
 *      with shared-memory Q and codebook LUTs.
 * ========================================================================== */

extern "C" __global__ void xeno_splitzip_bf16_decode_vec8_kernel(
    const uint8_t *__restrict__ d_codes,
    const uint8_t *__restrict__ d_sm,
    size_t n_elems,
    const XenoZipKvCudaBf16Codebook cb,
    uint16_t *__restrict__ d_out
) {
    __shared__ uint8_t s_c2e[16];
    if (threadIdx.x < 16u) {
        s_c2e[threadIdx.x] = cb.code_to_exp[threadIdx.x];
    }
    __syncthreads();

    size_t group = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t base = group * 8u;
    if (base >= n_elems) return;

    if (base + 8u <= n_elems) {
        uint32_t c4 = ((const uint32_t *)d_codes)[group];
        uint2 sm8 = ((const uint2 *)d_sm)[group];
        uint16_t b[8];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint8_t s0 = (uint8_t)((sm8.x >> (k * 8)) & 0xFFu);
            uint16_t e0 = (uint16_t)s_c2e[(c4 >> (k * 4)) & 0x0Fu];
            b[k] = (uint16_t)((((uint16_t)(s0 & 0x80u)) << 8) | (e0 << 7) | (s0 & 0x7Fu));

            uint8_t s1 = (uint8_t)((sm8.y >> (k * 8)) & 0xFFu);
            uint16_t e1 = (uint16_t)s_c2e[(c4 >> ((k + 4) * 4)) & 0x0Fu];
            b[k + 4] = (uint16_t)((((uint16_t)(s1 & 0x80u)) << 8) | (e1 << 7) | (s1 & 0x7Fu));
        }
        uint4 out_vec;
        out_vec.x = (uint32_t)b[0] | ((uint32_t)b[1] << 16);
        out_vec.y = (uint32_t)b[2] | ((uint32_t)b[3] << 16);
        out_vec.z = (uint32_t)b[4] | ((uint32_t)b[5] << 16);
        out_vec.w = (uint32_t)b[6] | ((uint32_t)b[7] << 16);
        ((uint4 *)d_out)[group] = out_vec;
    } else {
        for (size_t k = 0u; k < 8u; ++k) {
            size_t idx = base + k;
            if (idx >= n_elems) break;
            uint8_t byte = d_codes[idx >> 1];
            uint8_t c = (idx & 1u) ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0Fu);
            uint8_t s = d_sm[idx];
            uint16_t e = (uint16_t)s_c2e[c];
            d_out[idx] = (uint16_t)((((uint16_t)(s & 0x80u)) << 8) | (e << 7) | (s & 0x7Fu));
        }
    }
}

/*
 * Launch with blockDim.x = 128 (4 warps), gridDim.x = num_splits,
 * dynamic shared memory = (5 * head_dim) * sizeof(float).
 */
extern "C" __global__ void xeno_zipkv_attend_nibble12_splitk_kernel(
    const float *__restrict__ d_q,          /* [head_dim] */
    const uint8_t *__restrict__ d_k_codes,
    const uint8_t *__restrict__ d_k_sm,
    const uint8_t *__restrict__ d_v_codes,
    const uint8_t *__restrict__ d_v_sm,
    const uint8_t *__restrict__ d_k_c2e,    /* 16 entries */
    const uint8_t *__restrict__ d_v_c2e,    /* 16 entries */
    uint32_t n_tokens,
    uint32_t head_dim,
    float scale,
    float *__restrict__ d_partial_m,        /* [gridDim.x] */
    float *__restrict__ d_partial_l,        /* [gridDim.x] */
    float *__restrict__ d_partial_out       /* [gridDim.x * head_dim] */
) {
    extern __shared__ float smem[];
    float *s_q = smem;
    float *s_wout = smem + head_dim; /* [4 * head_dim] */
    __shared__ uint8_t s_kc2e[16];
    __shared__ uint8_t s_vc2e[16];
    __shared__ float s_wm[4];
    __shared__ float s_wl[4];

    if (threadIdx.x < 16u) {
        s_kc2e[threadIdx.x] = d_k_c2e[threadIdx.x];
        s_vc2e[threadIdx.x] = d_v_c2e[threadIdx.x];
    }
    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        s_q[d] = d_q[d];
    }
    for (uint32_t i = threadIdx.x; i < 4u * head_dim; i += blockDim.x) {
        s_wout[i] = 0.0f;
    }
    __syncthreads();

    uint32_t tok_per_split = (n_tokens + gridDim.x - 1u) / gridDim.x;
    uint32_t t_start = blockIdx.x * tok_per_split;
    uint32_t t_end = t_start + tok_per_split;
    if (t_end > n_tokens) t_end = n_tokens;

    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    float *w_out = s_wout + (size_t)warp * (size_t)head_dim;

    float m_run = -1e30f;
    float l_run = 0.0f;

    for (uint32_t t = t_start + warp; t < t_end; t += 4u) {
        size_t base = (size_t)t * (size_t)head_dim;
        float partial = 0.0f;
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            size_t idx = base + d;
            uint8_t byte = d_k_codes[idx >> 1];
            uint8_t c = (idx & 1u) ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0Fu);
            uint8_t s = d_k_sm[idx];
            uint16_t bits = (uint16_t)((((uint16_t)(s & 0x80u)) << 8) | ((uint16_t)s_kc2e[c] << 7) | (s & 0x7Fu));
            partial += s_q[d] * xeno_zkv_bf16_bits_to_f32(bits);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            partial += __shfl_down_sync(0xFFFFFFFFu, partial, off);
        }
        float score = __shfl_sync(0xFFFFFFFFu, partial * scale, 0);
        float m_new = fmaxf(m_run, score);
        float alpha = (l_run == 0.0f) ? 0.0f : expf(m_run - m_new);
        float beta = expf(score - m_new);
        l_run = l_run * alpha + beta;

        for (uint32_t d = lane; d < head_dim; d += 32u) {
            size_t idx = base + d;
            uint8_t byte = d_v_codes[idx >> 1];
            uint8_t c = (idx & 1u) ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0Fu);
            uint8_t s = d_v_sm[idx];
            uint16_t bits = (uint16_t)((((uint16_t)(s & 0x80u)) << 8) | ((uint16_t)s_vc2e[c] << 7) | (s & 0x7Fu));
            w_out[d] = w_out[d] * alpha + xeno_zkv_bf16_bits_to_f32(bits) * beta;
        }
        m_run = m_new;
    }

    if (lane == 0u) {
        s_wm[warp] = m_run;
        s_wl[warp] = l_run;
    }
    __syncthreads();

    float m_cta = -1e30f;
    for (int w = 0; w < 4; ++w) {
        if (s_wl[w] > 0.0f && s_wm[w] > m_cta) m_cta = s_wm[w];
    }
    float w_alpha[4];
    float l_cta = 0.0f;
    for (int w = 0; w < 4; ++w) {
        if (s_wl[w] > 0.0f) {
            w_alpha[w] = expf(s_wm[w] - m_cta);
            l_cta += s_wl[w] * w_alpha[w];
        } else {
            w_alpha[w] = 0.0f;
        }
    }
    if (threadIdx.x == 0u) {
        d_partial_m[blockIdx.x] = m_cta;
        d_partial_l[blockIdx.x] = l_cta;
    }
    float *dst = d_partial_out + (size_t)blockIdx.x * (size_t)head_dim;
    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int w = 0; w < 4; ++w) {
            if (w_alpha[w] > 0.0f) acc += s_wout[(size_t)w * (size_t)head_dim + d] * w_alpha[w];
        }
        dst[d] = acc;
    }
}

extern "C" __global__ void xeno_zipkv_attend_splitk_reduce_kernel(
    const float *__restrict__ d_partial_m,
    const float *__restrict__ d_partial_l,
    const float *__restrict__ d_partial_out,
    uint32_t num_splits,
    uint32_t head_dim,
    float *__restrict__ d_out
) {
    float m_tot = -1e30f;
    for (uint32_t s = 0u; s < num_splits; ++s) {
        if (d_partial_l[s] > 0.0f && d_partial_m[s] > m_tot) m_tot = d_partial_m[s];
    }
    float l_tot = 0.0f;
    for (uint32_t s = 0u; s < num_splits; ++s) {
        if (d_partial_l[s] > 0.0f) l_tot += d_partial_l[s] * expf(d_partial_m[s] - m_tot);
    }
    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t s = 0u; s < num_splits; ++s) {
            if (d_partial_l[s] > 0.0f) {
                acc += d_partial_out[(size_t)s * (size_t)head_dim + d] * expf(d_partial_m[s] - m_tot);
            }
        }
        d_out[d] = acc * inv_l;
    }
}
