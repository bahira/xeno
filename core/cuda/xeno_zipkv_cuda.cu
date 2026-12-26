/*
 * core/cuda/xeno_zipkv_cuda.cu — Clean-Room CUDA Kernels for SplitZip BF16/FP8
 *                                & ZipFusion Nibble-12b Decode Attention
 *
 * SPDX-License-Identifier: MIT
 *
 * STATUS: gpu_runtime = unverified_no_gpu
 *   Authored on CPU-only Linux host (no NVIDIA GPU / nvcc present in this VM).
 *   Do NOT quote GPU GB/s or speedup numbers until verified on real T4/H100/GB10.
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
