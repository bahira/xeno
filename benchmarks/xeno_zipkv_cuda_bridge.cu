/*
 * benchmarks/xeno_zipkv_cuda_bridge.cu
 *
 * Shared-library CUDA bridge for real-model Tesla T4 (sm_75) GQA decode
 * benchmarks comparing PyTorch FP16 SDPA vs XENO ZipKV CUDA v2 (Split-K
 * FlashDecoding with exact rare-escape lookup + zero-atomic sorted append).
 *
 * Build on Colab T4:
 *   nvcc -O3 -arch=sm_75 --shared -Xcompiler -fPIC -Icore/cuda \
 *        benchmarks/xeno_zipkv_cuda_bridge.cu -o /tmp/libxeno_zipkv_cuda.so
 *
 * Constraints: bounded cudaMalloc only, zero cudaHostRegisterMapped.
 * STATUS: unverified_no_gpu (authored on CPU-only VM; run on Colab T4).
 *
 * SPDX-License-Identifier: MIT
 */

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "xeno_zipkv_cuda.cu"

/* Sorted binary search only executed on the rare (<0.2%) escape code c == 15. */
__device__ __forceinline__ uint8_t xeno_zkv_lookup_esc(
    const uint32_t *__restrict__ pos,
    const uint8_t  *__restrict__ exp_vals,
    uint32_t count,
    uint32_t target
) {
    uint32_t lo = 0u;
    uint32_t hi = count;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        uint32_t v = pos[mid];
        if (v < target) lo = mid + 1u;
        else if (v > target) hi = mid;
        else return exp_vals[mid];
    }
    return 0u;
}

/*
 * Appends `n_new` BF16 KV tokens starting at token index `t_start` into
 * per-(b, hkv) SplitZip-12b slabs with strictly sorted escape entries via
 * warp-level __ballot_sync + __popc (zero atomics, zero host sync).
 *
 * Input layout:  d_in      [B * Hkv, n_new, D] (uint16 raw BF16)
 * Output layout: d_codes   [B * Hkv, max_seq, D/2] (uint8)
 *                d_sm      [B * Hkv, max_seq, D] (uint8)
 *                d_esc_pos [B * Hkv, esc_cap] (uint32)
 *                d_esc_exp [B * Hkv, esc_cap] (uint8)
 *                d_esc_cnt [B * Hkv] (uint32, updated in-place)
 * Launch: grid=(B * Hkv), block=(32).
 */
extern "C" __global__ void xeno_zkv_append_bf16_heads_kernel(
    const uint16_t *__restrict__ d_in,
    uint32_t n_new,
    uint32_t t_start,
    uint32_t max_seq,
    uint32_t head_dim,
    const uint8_t *__restrict__ d_exp_to_code, /* [256] */
    uint8_t  *__restrict__ d_codes,
    uint8_t  *__restrict__ d_sm,
    uint32_t *__restrict__ d_esc_pos,
    uint8_t  *__restrict__ d_esc_exp,
    uint32_t *__restrict__ d_esc_cnt,
    uint32_t esc_cap
) {
    uint32_t bh = blockIdx.x;
    uint32_t lane = threadIdx.x;
    if (lane >= 32u) return;

    __shared__ uint8_t s_e2c[256];
    for (uint32_t i = lane; i < 256u; i += 32u) {
        s_e2c[i] = d_exp_to_code[i];
    }
    __syncwarp();

    size_t head_elems = (size_t)max_seq * (size_t)head_dim;
    size_t in_head = (size_t)bh * (size_t)n_new * (size_t)head_dim;
    uint8_t *h_codes = d_codes + (size_t)bh * (head_elems >> 1);
    uint8_t *h_sm = d_sm + (size_t)bh * head_elems;
    uint32_t *h_ep = d_esc_pos + (size_t)bh * (size_t)esc_cap;
    uint8_t *h_ee = d_esc_exp + (size_t)bh * (size_t)esc_cap;
    uint32_t esc_cnt = d_esc_cnt[bh];

    uint32_t pairs_per_tok = head_dim >> 1;
    uint32_t pair_rounds = (pairs_per_tok + 15u) / 16u; /* 16 pairs = 32 elems per warp round */

    for (uint32_t nt = 0u; nt < n_new; ++nt) {
        uint32_t t = t_start + nt;
        size_t in_base = in_head + (size_t)nt * (size_t)head_dim;
        size_t dst_base = (size_t)t * (size_t)head_dim;
        size_t code_base = (size_t)t * (size_t)pairs_per_tok;

        for (uint32_t r = 0u; r < pair_rounds; ++r) {
            uint32_t d = r * 32u + lane;
            int valid = (d < head_dim);
            uint8_t c = 0u;
            uint8_t e = 0u;
            if (valid) {
                uint16_t u = d_in[in_base + d];
                e = (uint8_t)((u >> 7) & 0xFFu);
                c = s_e2c[e];
                h_sm[dst_base + d] = (uint8_t)(((u >> 8) & 0x80u) | (u & 0x7Fu));
            }
            /* Combine even/odd lanes into packed code bytes with zero race. */
            uint8_t c_odd = (uint8_t)__shfl_down_sync(0xFFFFFFFFu, (uint32_t)c, 1);
            if (valid && ((lane & 1u) == 0u)) {
                h_codes[code_base + (d >> 1)] = (uint8_t)((c & 0x0Fu) | ((c_odd & 0x0Fu) << 4));
            }
            /* Append escapes in strictly ascending index order via ballot+popc. */
            uint32_t is_esc = (uint32_t)(valid && (c == XENO_ZKV_ESC_BF16));
            uint32_t mask = __ballot_sync(0xFFFFFFFFu, is_esc);
            if (is_esc) {
                uint32_t before = (lane == 0u) ? 0u : ((1u << lane) - 1u);
                uint32_t slot = esc_cnt + (uint32_t)__popc(mask & before);
                if (slot < esc_cap) {
                    h_ep[slot] = (uint32_t)(dst_base + d);
                    h_ee[slot] = e;
                }
            }
            esc_cnt += (uint32_t)__popc(mask);
        }
    }
    if (lane == 0u) {
        d_esc_cnt[bh] = (esc_cnt < esc_cap) ? esc_cnt : esc_cap;
    }
}

/*
 * Batched GQA Split-K FlashDecoding directly on compressed SplitZip-12b KV slabs.
 * Supports rare escapes bit-exactly (0 overhead when esc_cnt == 0).
 *
 * d_q: [B * Hq, D] (FP16)
 * grid = (num_splits, B * Hq), block = (128) [4 warps]
 * smem = (5 * head_dim) * sizeof(float)
 */
extern "C" __global__ void xeno_zipkv_attend_gqa_splitk_kernel(
    const __half *__restrict__ d_q,
    const uint8_t *__restrict__ d_k_codes,
    const uint8_t *__restrict__ d_k_sm,
    const uint32_t *__restrict__ d_k_esc_pos,
    const uint8_t *__restrict__ d_k_esc_exp,
    const uint32_t *__restrict__ d_k_esc_cnt,
    const uint8_t *__restrict__ d_v_codes,
    const uint8_t *__restrict__ d_v_sm,
    const uint32_t *__restrict__ d_v_esc_pos,
    const uint8_t *__restrict__ d_v_esc_exp,
    const uint32_t *__restrict__ d_v_esc_cnt,
    const uint8_t *__restrict__ d_k_c2e, /* [16] */
    const uint8_t *__restrict__ d_v_c2e, /* [16] */
    uint32_t n_tokens,
    uint32_t max_seq,
    uint32_t head_dim,
    uint32_t Hq,
    uint32_t Hkv,
    uint32_t esc_cap,
    float scale,
    float *__restrict__ d_partial_m,   /* [B * Hq, gridDim.x] */
    float *__restrict__ d_partial_l,   /* [B * Hq, gridDim.x] */
    float *__restrict__ d_partial_out  /* [B * Hq, gridDim.x, head_dim] */
) {
    extern __shared__ float smem[];
    float *s_q = smem;
    float *s_wout = smem + head_dim; /* [4 * head_dim] */
    __shared__ uint8_t s_kc2e[16];
    __shared__ uint8_t s_vc2e[16];
    __shared__ float s_wm[4];
    __shared__ float s_wl[4];

    uint32_t bhq = blockIdx.y;
    uint32_t b = bhq / Hq;
    uint32_t hq = bhq - b * Hq;
    uint32_t g = Hq / Hkv;
    uint32_t hkv = hq / g;
    uint32_t bhkv = b * Hkv + hkv;

    if (threadIdx.x < 16u) {
        s_kc2e[threadIdx.x] = d_k_c2e[threadIdx.x];
        s_vc2e[threadIdx.x] = d_v_c2e[threadIdx.x];
    }
    const __half *q_ptr = d_q + (size_t)bhq * (size_t)head_dim;
    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        s_q[d] = __half2float(q_ptr[d]);
    }
    for (uint32_t i = threadIdx.x; i < 4u * head_dim; i += blockDim.x) {
        s_wout[i] = 0.0f;
    }
    __syncthreads();

    size_t head_elems = (size_t)max_seq * (size_t)head_dim;
    const uint8_t *k_codes = d_k_codes + (size_t)bhkv * (head_elems >> 1);
    const uint8_t *k_sm = d_k_sm + (size_t)bhkv * head_elems;
    const uint32_t *k_ep = d_k_esc_pos + (size_t)bhkv * (size_t)esc_cap;
    const uint8_t *k_ee = d_k_esc_exp + (size_t)bhkv * (size_t)esc_cap;
    uint32_t k_ec = d_k_esc_cnt[bhkv];

    const uint8_t *v_codes = d_v_codes + (size_t)bhkv * (head_elems >> 1);
    const uint8_t *v_sm = d_v_sm + (size_t)bhkv * head_elems;
    const uint32_t *v_ep = d_v_esc_pos + (size_t)bhkv * (size_t)esc_cap;
    const uint8_t *v_ee = d_v_esc_exp + (size_t)bhkv * (size_t)esc_cap;
    uint32_t v_ec = d_v_esc_cnt[bhkv];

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
            uint8_t byte = k_codes[idx >> 1];
            uint8_t c = (idx & 1u) ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0Fu);
            uint8_t s = k_sm[idx];
            uint8_t e = (c == XENO_ZKV_ESC_BF16 && k_ec > 0u)
                ? xeno_zkv_lookup_esc(k_ep, k_ee, k_ec, (uint32_t)idx)
                : s_kc2e[c];
            uint16_t bits = (uint16_t)((((uint16_t)(s & 0x80u)) << 8) | ((uint16_t)e << 7) | (s & 0x7Fu));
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
            uint8_t byte = v_codes[idx >> 1];
            uint8_t c = (idx & 1u) ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0Fu);
            uint8_t s = v_sm[idx];
            uint8_t e = (c == XENO_ZKV_ESC_BF16 && v_ec > 0u)
                ? xeno_zkv_lookup_esc(v_ep, v_ee, v_ec, (uint32_t)idx)
                : s_vc2e[c];
            uint16_t bits = (uint16_t)((((uint16_t)(s & 0x80u)) << 8) | ((uint16_t)e << 7) | (s & 0x7Fu));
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
    size_t p_idx = (size_t)bhq * (size_t)gridDim.x + (size_t)blockIdx.x;
    if (threadIdx.x == 0u) {
        d_partial_m[p_idx] = m_cta;
        d_partial_l[p_idx] = l_cta;
    }
    float *dst = d_partial_out + p_idx * (size_t)head_dim;
    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int w = 0; w < 4; ++w) {
            if (w_alpha[w] > 0.0f) acc += s_wout[(size_t)w * (size_t)head_dim + d] * w_alpha[w];
        }
        dst[d] = acc;
    }
}

extern "C" __global__ void xeno_zipkv_attend_gqa_reduce_kernel(
    const float *__restrict__ d_partial_m,
    const float *__restrict__ d_partial_l,
    const float *__restrict__ d_partial_out,
    uint32_t num_splits,
    uint32_t head_dim,
    __half *__restrict__ d_out /* [B * Hq, head_dim] */
) {
    uint32_t bhq = blockIdx.x;
    const float *pm = d_partial_m + (size_t)bhq * (size_t)num_splits;
    const float *pl = d_partial_l + (size_t)bhq * (size_t)num_splits;
    const float *po = d_partial_out + (size_t)bhq * (size_t)num_splits * (size_t)head_dim;

    float m_tot = -1e30f;
    for (uint32_t s = 0u; s < num_splits; ++s) {
        if (pl[s] > 0.0f && pm[s] > m_tot) m_tot = pm[s];
    }
    float l_tot = 0.0f;
    for (uint32_t s = 0u; s < num_splits; ++s) {
        if (pl[s] > 0.0f) l_tot += pl[s] * expf(pm[s] - m_tot);
    }
    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    __half *out = d_out + (size_t)bhq * (size_t)head_dim;
    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t s = 0u; s < num_splits; ++s) {
            if (pl[s] > 0.0f) acc += po[(size_t)s * (size_t)head_dim + d] * expf(pm[s] - m_tot);
        }
        out[d] = __float2half_rn(acc * inv_l);
    }
}

extern "C" int xeno_cuda_append_bf16_heads(
    const void *d_in_u16,
    uint32_t B_Hkv,
    uint32_t n_new,
    uint32_t t_start,
    uint32_t max_seq,
    uint32_t head_dim,
    const void *d_exp_to_code,
    void *d_codes,
    void *d_sm,
    void *d_esc_pos,
    void *d_esc_exp,
    void *d_esc_cnt,
    uint32_t esc_cap
) {
    if (B_Hkv == 0u || n_new == 0u) return 0;
    xeno_zkv_append_bf16_heads_kernel<<<B_Hkv, 32>>>(
        (const uint16_t *)d_in_u16, n_new, t_start, max_seq, head_dim,
        (const uint8_t *)d_exp_to_code,
        (uint8_t *)d_codes, (uint8_t *)d_sm,
        (uint32_t *)d_esc_pos, (uint8_t *)d_esc_exp, (uint32_t *)d_esc_cnt, esc_cap
    );
    return (int)cudaGetLastError();
}

extern "C" int xeno_cuda_attend_gqa_splitk_f16(
    const void *d_q_f16,
    const void *d_k_codes,
    const void *d_k_sm,
    const void *d_k_esc_pos,
    const void *d_k_esc_exp,
    const void *d_k_esc_cnt,
    const void *d_v_codes,
    const void *d_v_sm,
    const void *d_v_esc_pos,
    const void *d_v_esc_exp,
    const void *d_v_esc_cnt,
    const void *d_k_c2e,
    const void *d_v_c2e,
    uint32_t B,
    uint32_t Hq,
    uint32_t Hkv,
    uint32_t n_tokens,
    uint32_t max_seq,
    uint32_t head_dim,
    uint32_t esc_cap,
    uint32_t num_splits,
    float scale,
    void *d_partial_m,
    void *d_partial_l,
    void *d_partial_out,
    void *d_out_f16
) {
    dim3 grid_sk(num_splits, B * Hq);
    size_t smem_bytes = (size_t)(5u * head_dim) * sizeof(float);
    xeno_zipkv_attend_gqa_splitk_kernel<<<grid_sk, 128, smem_bytes>>>(
        (const __half *)d_q_f16,
        (const uint8_t *)d_k_codes, (const uint8_t *)d_k_sm,
        (const uint32_t *)d_k_esc_pos, (const uint8_t *)d_k_esc_exp, (const uint32_t *)d_k_esc_cnt,
        (const uint8_t *)d_v_codes, (const uint8_t *)d_v_sm,
        (const uint32_t *)d_v_esc_pos, (const uint8_t *)d_v_esc_exp, (const uint32_t *)d_v_esc_cnt,
        (const uint8_t *)d_k_c2e, (const uint8_t *)d_v_c2e,
        n_tokens, max_seq, head_dim, Hq, Hkv, esc_cap, scale,
        (float *)d_partial_m, (float *)d_partial_l, (float *)d_partial_out
    );
    xeno_zipkv_attend_gqa_reduce_kernel<<<B * Hq, 128>>>(
        (const float *)d_partial_m, (const float *)d_partial_l, (const float *)d_partial_out,
        num_splits, head_dim, (__half *)d_out_f16
    );
    return (int)cudaGetLastError();
}
