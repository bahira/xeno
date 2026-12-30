/*
 * core/cuda/xeno_dsv41_csa2_q2h8_cuda.cu — Opt-in CSA2 (448+64) Q2-H8-HADAMARD
 *   + Identity-A Latent Mean Centering (mu_c) CUDA Kernels (256 B/tok!)
 *
 * SPDX-License-Identifier: MIT
 *
 * Honest Status:
 *   - csa2_q2h8_cuda_sm75:  unverified_no_gpu
 *   - csa2_q2h8_cuda_sm121: unverified_no_gpu
 *   - CPU reference & static safety invariants verified via tests/test_dsv41_csa2_q2h8_ref.py.
 *   - Companion to certified core/cuda/xeno_dsv41_csa2_kv_cuda.cu (left untouched).
 *
 * Layout per token (EXACT 256 B/tok, cache-line aligned):
 *   - 56 x uint16_t H8 codes  (7 tiles x 8 blocks of 8D)    = 112 B
 *   -  8 x __half   scales    (7 optimal LSQ scales + 1 pad) =  16 B
 *   - 64 x uint16_t RoPE BF16 (untouched partial-RoPE dims)  = 128 B
 *   Total = 256 B/tok (0.4384x of 584 B/tok FP8 = -56.16%; 0.6957x of 368 B/tok Q4-SPEAR = -30.43%).
 *
 * Exact Absorbed-Latent Identity A + Block-64 FWHT:
 *   - On append:   c_rot = H64(D * (c_nope - mu_c)) -> pack Q2-H8 (2.25 bpe).
 *   - On query:    q_rot = H64(D * q_nope)  (no -mu_c!).
 *   - Dot product: <q_rot, c_rot> = <q_nope, c_nope> - <q_nope, mu_c>.
 *                  Because <q_nope, mu_c> is constant across all tokens t,
 *                  softmax weights are mathematically IDENTICAL.
 *   - On merge:    o_nope = D * H64(sum_t a_t * c_rot_hat[t]) + mu_c.
 *                  Because sum_t a_t == 1 and W_UV is linear, Identity A is exact.
 *
 * Safety & DGX Spark GB10 (sm_121) constraints:
 *   - zero_copy = 0: bounded cudaMalloc ONLY; NEVER cudaHostRegisterMapped.
 *   - Explicit void *stream_ptr; ZERO internal cudaMalloc / cudaDeviceSynchronize
 *     inside C-ABI launch wrappers.
 *   - Uniform __shfl_*_sync(0xFFFFFFFFu) across all 32 lanes of all 7 warps (CTA=224).
 */

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include "../xeno_e8_codec.h"

#define XENO_CSA2_H8_NOPE      448u
#define XENO_CSA2_H8_DROPE     64u
#define XENO_CSA2_H8_TILES     7u    /* 7 x 64 = 448 */
#define XENO_CSA2_H8_BLOCKS    56u   /* 448 / 8 = 56 uint16_t codes */
#define XENO_CSA2_H8_SC_HALF   8u    /* 7 FP16 scales + 1 pad FP16 = 16 B */
#define XENO_CSA2_H8_ROW_BYTES 256u  /* 112 + 16 + 128 = 256 B/tok */
#define XENO_CSA2_H8_THREADS   224u  /* 7 warps x 32 lanes */
#define XENO_CSA2_H8_GTILE     8u

__device__ __forceinline__ float xeno_csa2_h8_bf16_to_f32(uint16_t bits) {
    return __uint_as_float(((uint32_t)bits) << 16);
}

__device__ __forceinline__ float xeno_csa2_h8_sign(uint32_t j, uint64_t seed) {
    if (seed == 0ULL) return 1.0f;
    uint64_t z = seed + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    uint64_t bits = z ^ (z >> 31);
    return ((bits >> j) & 1ULL) ? -1.0f : 1.0f;
}

__device__ __forceinline__ float xeno_csa2_h8_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ void xeno_csa2_h8_warp_fwht64(float &v0, float &v1, int lane) {
    float a = v0;
    float b = v1;
    v0 = a + b;
    v1 = a - b;
    #pragma unroll
    for (int delta = 1; delta <= 16; delta <<= 1) {
        float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, delta);
        float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, delta);
        if ((lane & delta) == 0) {
            v0 = v0 + p0;
            v1 = v1 + p1;
        } else {
            v0 = p0 - v0;
            v1 = p1 - v1;
        }
    }
    v0 *= 0.125f;
    v1 *= 0.125f;
}

__device__ __forceinline__ void xeno_csa2_h8_project_d8(const float x[8], int y[8]) {
    int sum = 0;
    int best_i = 0;
    float best_abs = -1.0f;
    float best_diff = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float r = floorf(x[i] + 0.5f);
        int yi = (int)r;
        y[i] = yi;
        sum += yi;
        float d = x[i] - r;
        float ad = fabsf(d);
        if (ad > best_abs) {
            best_abs = ad;
            best_diff = d;
            best_i = i;
        }
    }
    if ((sum & 1) != 0) {
        y[best_i] += (best_diff >= 0.0f) ? 1 : -1;
    }
}

__device__ __forceinline__ void xeno_csa2_h8_project_8(const float x[8], int out_u[8]) {
    float sh[8];
    int d8[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) sh[i] = x[i] - 0.5f;
    xeno_csa2_h8_project_d8(sh, d8);
    #pragma unroll
    for (int i = 0; i < 8; ++i) out_u[i] = 2 * d8[i] + 1;
}

__device__ __forceinline__ int xeno_csa2_h8_find_pat(const uint2 *__restrict__ s_lut, const uint8_t ua[8]) {
    int lo = 0;
    int hi = (int)XENO_H8_LUT_SIZE - 1;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        uint2 p = s_lut[mid];
        uint8_t cand[8];
        cand[0] = (uint8_t)(p.x & 0xFFu);
        cand[1] = (uint8_t)((p.x >> 8) & 0xFFu);
        cand[2] = (uint8_t)((p.x >> 16) & 0xFFu);
        cand[3] = (uint8_t)((p.x >> 24) & 0xFFu);
        cand[4] = (uint8_t)(p.y & 0xFFu);
        cand[5] = (uint8_t)((p.y >> 8) & 0xFFu);
        cand[6] = (uint8_t)((p.y >> 16) & 0xFFu);
        cand[7] = (uint8_t)((p.y >> 24) & 0xFFu);
        int cmp = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (cand[i] != ua[i]) {
                cmp = (cand[i] < ua[i]) ? -1 : 1;
                break;
            }
        }
        if (cmp == 0) return mid;
        if (cmp < 0) lo = mid + 1;
        else hi = mid - 1;
    }
    return -1;
}

__device__ __forceinline__ void xeno_csa2_h8_decode_pair(
    const uint2 *__restrict__ s_lut,
    uint16_t code,
    float group_scale,
    uint32_t sub2,
    float &out0,
    float &out1
) {
    uint2 p = s_lut[code & 0xFFu];
    uint32_t s7mask = (code >> 8) & 0x7Fu;
    int u[8];
    u[0] = (int)(p.x & 0xFFu);         if (s7mask & 1u)  u[0] = -u[0];
    u[1] = (int)((p.x >> 8) & 0xFFu);  if (s7mask & 2u)  u[1] = -u[1];
    u[2] = (int)((p.x >> 16) & 0xFFu); if (s7mask & 4u)  u[2] = -u[2];
    u[3] = (int)((p.x >> 24) & 0xFFu); if (s7mask & 8u)  u[3] = -u[3];
    u[4] = (int)(p.y & 0xFFu);         if (s7mask & 16u) u[4] = -u[4];
    u[5] = (int)((p.y >> 8) & 0xFFu);  if (s7mask & 32u) u[5] = -u[5];
    u[6] = (int)((p.y >> 16) & 0xFFu); if (s7mask & 64u) u[6] = -u[6];
    int u7abs = (int)((p.y >> 24) & 0xFFu);
    int sum06 = u[0] + u[1] + u[2] + u[3] + u[4] + u[5] + u[6];
    u[7] = (((sum06 + u7abs) & 3) == 0) ? u7abs : -u7abs;
    float s = ((code & 0x8000u) ? XENO_H8_S1 : XENO_H8_S0) * 0.5f * group_scale;
    out0 = (float)u[sub2] * s;
    out1 = (float)u[sub2 + 1u] * s;
}

extern "C" __global__ void xeno_csa2_q2h8_inc_seq_kernel(int32_t *d_cur_seq, int32_t delta) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        d_cur_seq[0] += delta;
    }
}

/* ============================================================================
 * 1. Prepare rotated query: q_rot = H64(D * q_nope)  (no -mu_c subtraction!)
 *    Grid: (B * Hq, 1, 1), Block: 224 (7 warps, 1 warp per 64-dim tile)
 * ========================================================================== */
extern "C" __global__ void xeno_csa2_q2h8_prepare_q_kernel(
    const float *__restrict__ d_q_nope,
    uint64_t rot_seed,
    float *__restrict__ d_q_rot
) {
    uint32_t row = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    int lane = (int)(tid & 31u);
    uint32_t base = wid * 64u;
    uint32_t j0 = (uint32_t)(lane * 2);
    uint32_t j1 = j0 + 1u;
    const float *in = d_q_nope + (size_t)row * XENO_CSA2_H8_NOPE + base;
    float *out = d_q_rot + (size_t)row * XENO_CSA2_H8_NOPE + base;

    uint64_t tseed = (rot_seed != 0ULL) ? (rot_seed ^ (uint64_t)base) : 0ULL;
    float v0 = in[j0] * xeno_csa2_h8_sign(j0, tseed);
    float v1 = in[j1] * xeno_csa2_h8_sign(j1, tseed);
    xeno_csa2_h8_warp_fwht64(v0, v1, lane);
    out[j0] = v0;
    out[j1] = v1;
}

/* ============================================================================
 * 2. Append tokens into compact 256 B/tok CSA2 Q2-H8 cache
 *    Grid: (B, n_new, 1), Block: 224 (7 warps x 32 lanes)
 *    d_mu_c may be nullptr (disables centering).
 * ========================================================================== */
extern "C" __global__ void xeno_csa2_q2h8_append_kernel(
    const float    *__restrict__ d_in_nope,
    const uint16_t *__restrict__ d_in_kpe_bf16,
    const float    *__restrict__ d_mu_c,
    const uint2    *__restrict__ d_h8_lut,
    uint64_t rot_seed,
    uint32_t n_new,
    const int32_t  *__restrict__ d_cur_seq,
    uint32_t t_start_val,
    uint32_t max_seq,
    uint16_t       *__restrict__ d_codes,
    __half         *__restrict__ d_scales,
    uint16_t       *__restrict__ d_kpe_cache
) {
    uint32_t b = blockIdx.x;
    uint32_t k_idx = blockIdx.y;
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    int lane = (int)(tid & 31u);

    __shared__ uint2 s_lut[XENO_H8_LUT_SIZE];
    __shared__ float s_rot[XENO_CSA2_H8_TILES][64];
    __shared__ float s_rec[XENO_CSA2_H8_TILES][64];
    __shared__ float s_rms[XENO_CSA2_H8_TILES];
    __shared__ uint32_t s_t_dst;

    for (uint32_t i = tid; i < XENO_H8_LUT_SIZE; i += XENO_CSA2_H8_THREADS) {
        s_lut[i] = d_h8_lut[i];
    }
    if (tid == 0u) {
        int32_t cur = d_cur_seq ? d_cur_seq[0] : (int32_t)t_start_val;
        s_t_dst = (cur < 0) ? 0u : ((uint32_t)cur + k_idx);
    }
    __syncthreads();

    uint32_t t_dst = s_t_dst;
    if (t_dst >= max_seq) return;

    uint32_t base = wid * 64u;
    uint32_t j0 = (uint32_t)(lane * 2);
    uint32_t j1 = j0 + 1u;
    const float *in = d_in_nope + ((size_t)b * (size_t)n_new + (size_t)k_idx) * XENO_CSA2_H8_NOPE + base;
    float v0 = in[j0] - (d_mu_c ? d_mu_c[base + j0] : 0.0f);
    float v1 = in[j1] - (d_mu_c ? d_mu_c[base + j1] : 0.0f);

    uint64_t tseed = (rot_seed != 0ULL) ? (rot_seed ^ (uint64_t)base) : 0ULL;
    v0 *= xeno_csa2_h8_sign(j0, tseed);
    v1 *= xeno_csa2_h8_sign(j1, tseed);
    xeno_csa2_h8_warp_fwht64(v0, v1, lane);

    s_rot[wid][j0] = v0;
    s_rot[wid][j1] = v1;

    float sq = xeno_csa2_h8_warp_sum(v0 * v0 + v1 * v1);
    if (lane == 0) {
        s_rms[wid] = sqrtf(sq * (1.0f / 64.0f) + 1e-12f);
    }
    __syncthreads();

    /* First 56 threads encode 1 8D block each (7 tiles x 8 blocks = 56). */
    if (tid < XENO_CSA2_H8_BLOCKS) {
        uint32_t tile = tid >> 3;
        uint32_t blk = tid & 7u;
        float inv_rms = 1.0f / s_rms[tile];
        float x8[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) x8[c] = s_rot[tile][blk * 8u + (uint32_t)c] * inv_rms;

        const float scales[2] = { XENO_H8_S0, XENO_H8_S1 };
        const float shrinks[6] = { 1.0f, 0.85f, 0.70f, 0.55f, 0.40f, 0.25f };
        float best_err = 1e30f;
        uint16_t best_code = 0u;
        float best_rec[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) best_rec[c] = 0.0f;

        for (uint32_t si = 0u; si < 2u; ++si) {
            float inv_s = 1.0f / scales[si];
            int chosen_u[8] = { 1, 1, 1, 1, 1, 1, 1, 1 };
            int pat_idx = -1;
            for (int sk = 0; sk < 6; ++sk) {
                float xs[8];
                int u[8];
                uint8_t ua[8];
                int ok = 1;
                float mult = inv_s * shrinks[sk];
                #pragma unroll
                for (int c = 0; c < 8; ++c) xs[c] = x8[c] * mult;
                xeno_csa2_h8_project_8(xs, u);
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    int av = (u[c] < 0) ? -u[c] : u[c];
                    if (av > 5) { ok = 0; break; }
                    ua[c] = (uint8_t)av;
                }
                if (ok) {
                    int idx = xeno_csa2_h8_find_pat(s_lut, ua);
                    if (idx >= 0) {
                        #pragma unroll
                        for (int c = 0; c < 8; ++c) chosen_u[c] = u[c];
                        pat_idx = idx;
                        break;
                    }
                }
            }
            if (pat_idx < 0) {
                uint8_t ones[8] = { 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u };
                pat_idx = xeno_csa2_h8_find_pat(s_lut, ones);
                if (pat_idx < 0) pat_idx = 0;
                int sum06 = 0;
                #pragma unroll
                for (int c = 0; c < 7; ++c) {
                    chosen_u[c] = (x8[c] >= 0.0f) ? 1 : -1;
                    sum06 += chosen_u[c];
                }
                chosen_u[7] = (((sum06 + 1) & 3) == 0) ? 1 : -1;
            }
            uint16_t sign7 = 0u;
            #pragma unroll
            for (int c = 0; c < 7; ++c) {
                if (chosen_u[c] < 0) sign7 |= (uint16_t)(1u << c);
            }
            uint16_t code = (uint16_t)((uint16_t)pat_idx | (uint16_t)(sign7 << 8) | (uint16_t)(si << 15));
            float sf = scales[si] * 0.5f;
            float err = 0.0f;
            float rec[8];
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                rec[c] = (float)chosen_u[c] * sf;
                float diff = x8[c] - rec[c];
                err += diff * diff;
            }
            if (err < best_err) {
                best_err = err;
                best_code = code;
                #pragma unroll
                for (int c = 0; c < 8; ++c) best_rec[c] = rec[c];
            }
        }
        d_codes[((size_t)b * (size_t)max_seq + (size_t)t_dst) * XENO_CSA2_H8_BLOCKS + tid] = best_code;
        #pragma unroll
        for (int c = 0; c < 8; ++c) s_rec[tile][blk * 8u + (uint32_t)c] = best_rec[c];
    }
    /* Copy untouched BF16 RoPE dims (128 B/tok) */
    if (tid < XENO_CSA2_H8_DROPE) {
        d_kpe_cache[((size_t)b * (size_t)max_seq + (size_t)t_dst) * XENO_CSA2_H8_DROPE + tid] =
            d_in_kpe_bf16[((size_t)b * (size_t)n_new + (size_t)k_idx) * XENO_CSA2_H8_DROPE + tid];
    }
    __syncthreads();

    /* Compute optimal LSQ FP16 scale per 64-dim tile (matches xeno_h8_pack_matrix_plain). */
    float wp = xeno_csa2_h8_warp_sum(s_rot[wid][j0] * s_rec[wid][j0] + s_rot[wid][j1] * s_rec[wid][j1]);
    float pp = xeno_csa2_h8_warp_sum(s_rec[wid][j0] * s_rec[wid][j0] + s_rec[wid][j1] * s_rec[wid][j1]);
    if (lane == 0) {
        __half *sc_row = d_scales + ((size_t)b * (size_t)max_seq + (size_t)t_dst) * XENO_CSA2_H8_SC_HALF;
        sc_row[wid] = __float2half(wp / (pp + 1e-12f));
        if (wid == 0u) sc_row[7] = __float2half(0.0f);
    }
}

/* ============================================================================
 * 3. Absorbed G_TILE=8 Split-K Attention in Rotated Q2-H8 Domain
 *    Grid: (num_splits, ceil(Hq / 8), B), Block: 224 (7 warps)
 * ========================================================================== */
extern "C" __global__ void xeno_csa2_q2h8_attend_splitk_kernel(
    const float    *__restrict__ d_q_rot,
    const float    *__restrict__ d_q_pe,
    const uint16_t *__restrict__ d_codes,
    const __half   *__restrict__ d_scales,
    const uint16_t *__restrict__ d_kpe_bf16,
    const uint2    *__restrict__ d_h8_lut,
    const int32_t  *__restrict__ d_active_tokens,
    uint32_t n_active,
    const int32_t  *__restrict__ d_cur_seq,
    uint32_t seq_len_val,
    uint32_t max_seq,
    uint32_t Hq,
    uint32_t num_splits,
    float scale,
    float          *__restrict__ d_part_o_rot,
    float          *__restrict__ d_part_m,
    float          *__restrict__ d_part_l
) {
    uint32_t split_id = blockIdx.x;
    uint32_t h_base = blockIdx.y * XENO_CSA2_H8_GTILE;
    uint32_t b = blockIdx.z;
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    int lane = (int)(tid & 31u);
    uint32_t j0 = (uint32_t)(lane * 2);
    uint32_t j1 = j0 + 1u;
    uint32_t dim0 = wid * 64u + j0;
    uint32_t blk_local = (uint32_t)(lane >> 2);   /* 0..7 */
    uint32_t sub2 = (uint32_t)((lane & 3) << 1);  /* 0, 2, 4, 6 */
    uint32_t g_count = (h_base + XENO_CSA2_H8_GTILE <= Hq) ? XENO_CSA2_H8_GTILE : (Hq - h_base);

    __shared__ uint2 s_lut[XENO_H8_LUT_SIZE];
    __shared__ float s_qpe[XENO_CSA2_H8_GTILE][XENO_CSA2_H8_DROPE];
    __shared__ float s_red[XENO_CSA2_H8_TILES][XENO_CSA2_H8_GTILE];
    __shared__ float s_m[XENO_CSA2_H8_GTILE];
    __shared__ float s_l[XENO_CSA2_H8_GTILE];
    __shared__ float s_alpha[XENO_CSA2_H8_GTILE];
    __shared__ float s_beta[XENO_CSA2_H8_GTILE];
    __shared__ uint32_t s_total;

    for (uint32_t i = tid; i < XENO_H8_LUT_SIZE; i += XENO_CSA2_H8_THREADS) {
        s_lut[i] = d_h8_lut[i];
    }
    if (tid < XENO_CSA2_H8_GTILE) {
        s_m[tid] = -1e30f;
        s_l[tid] = 0.0f;
    }
    if (tid == 0u) {
        if (d_active_tokens != nullptr) {
            s_total = n_active;
        } else {
            int32_t cur = d_cur_seq ? d_cur_seq[0] : (int32_t)seq_len_val;
            uint32_t sl = (cur < 0) ? 0u : (uint32_t)cur;
            s_total = (sl > max_seq) ? max_seq : sl;
        }
    }

    float qn[XENO_CSA2_H8_GTILE][2];
    float o_acc[XENO_CSA2_H8_GTILE][2];
    #pragma unroll
    for (uint32_t g = 0u; g < XENO_CSA2_H8_GTILE; ++g) {
        if (g < g_count) {
            const float *qg = d_q_rot + ((size_t)b * (size_t)Hq + (size_t)(h_base + g)) * XENO_CSA2_H8_NOPE + dim0;
            qn[g][0] = qg[0];
            qn[g][1] = qg[1];
        } else {
            qn[g][0] = 0.0f;
            qn[g][1] = 0.0f;
        }
        if (g < g_count && tid < XENO_CSA2_H8_DROPE) {
            s_qpe[g][tid] = d_q_pe[((size_t)b * (size_t)Hq + (size_t)(h_base + g)) * XENO_CSA2_H8_DROPE + tid];
        }
        o_acc[g][0] = 0.0f;
        o_acc[g][1] = 0.0f;
    }
    __syncthreads();

    uint32_t total = s_total;
    uint32_t per_split = (total + num_splits - 1u) / num_splits;
    if (per_split == 0u) per_split = 1u;
    uint32_t i_lo = split_id * per_split;
    uint32_t i_hi = i_lo + per_split;
    if (i_hi > total) i_hi = total;

    const uint16_t *b_cd = d_codes    + (size_t)b * (size_t)max_seq * XENO_CSA2_H8_BLOCKS;
    const __half   *b_sc = d_scales   + (size_t)b * (size_t)max_seq * XENO_CSA2_H8_SC_HALF;
    const uint16_t *b_kp = d_kpe_bf16 + (size_t)b * (size_t)max_seq * XENO_CSA2_H8_DROPE;
    const int32_t  *b_act = d_active_tokens ? (d_active_tokens + (size_t)b * (size_t)n_active) : nullptr;

    for (uint32_t idx = i_lo; idx < i_hi; ++idx) {
        uint32_t t = b_act ? (uint32_t)b_act[idx] : idx;
        if (t >= max_seq) continue;

        uint16_t code = b_cd[(size_t)t * XENO_CSA2_H8_BLOCKS + wid * 8u + blk_local];
        float gsc = __half2float(b_sc[(size_t)t * XENO_CSA2_H8_SC_HALF + wid]);
        float c0 = 0.0f, c1 = 0.0f;
        xeno_csa2_h8_decode_pair(s_lut, code, gsc, sub2, c0, c1);

        float kpe_val = (tid < XENO_CSA2_H8_DROPE)
            ? xeno_csa2_h8_bf16_to_f32(b_kp[(size_t)t * XENO_CSA2_H8_DROPE + tid])
            : 0.0f;

        for (uint32_t g = 0u; g < g_count; ++g) {
            float acc = fmaf(qn[g][0], c0, qn[g][1] * c1);
            if (tid < XENO_CSA2_H8_DROPE) {
                acc = fmaf(s_qpe[g][tid], kpe_val, acc);
            }
            acc = xeno_csa2_h8_warp_sum(acc);
            if (lane == 0) s_red[wid][g] = acc;
        }
        __syncthreads();

        if (tid == 0u) {
            for (uint32_t g = 0u; g < g_count; ++g) {
                float score = (s_red[0][g] + s_red[1][g] + s_red[2][g] + s_red[3][g] +
                               s_red[4][g] + s_red[5][g] + s_red[6][g]) * scale;
                float m_old = s_m[g];
                float l_old = s_l[g];
                float m_new = fmaxf(m_old, score);
                float alpha = (l_old == 0.0f) ? 0.0f : expf(m_old - m_new);
                float beta  = expf(score - m_new);
                s_alpha[g] = alpha;
                s_beta[g]  = beta;
                s_m[g]     = m_new;
                s_l[g]     = l_old * alpha + beta;
            }
        }
        __syncthreads();

        for (uint32_t g = 0u; g < g_count; ++g) {
            float a = s_alpha[g];
            float bt = s_beta[g];
            o_acc[g][0] = fmaf(c0, bt, o_acc[g][0] * a);
            o_acc[g][1] = fmaf(c1, bt, o_acc[g][1] * a);
        }
        __syncthreads();
    }

    for (uint32_t g = 0u; g < g_count; ++g) {
        size_t h_idx = (size_t)b * (size_t)Hq + (size_t)(h_base + g);
        size_t sm_idx = h_idx * (size_t)num_splits + (size_t)split_id;
        if (tid == 0u) {
            d_part_m[sm_idx] = s_m[g];
            d_part_l[sm_idx] = s_l[g];
        }
        float *po = d_part_o_rot + sm_idx * XENO_CSA2_H8_NOPE + dim0;
        po[0] = o_acc[g][0];
        po[1] = o_acc[g][1];
    }
}

/* ============================================================================
 * 4. Merge Split-K Partials + Single Inverse FWHT_64 + Deferred Identity-A (+mu_c)
 *    Grid: (B * Hq, 1, 1), Block: 224 (7 warps)
 * ========================================================================== */
extern "C" __global__ void xeno_csa2_q2h8_merge_inv_fwht_kernel(
    const float *__restrict__ d_part_o_rot,
    const float *__restrict__ d_part_m,
    const float *__restrict__ d_part_l,
    const float *__restrict__ d_mu_c,
    uint64_t rot_seed,
    uint32_t num_splits,
    float *__restrict__ d_out_nope
) {
    uint32_t h_idx = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    int lane = (int)(tid & 31u);
    uint32_t base = wid * 64u;
    uint32_t j0 = (uint32_t)(lane * 2);
    uint32_t j1 = j0 + 1u;
    uint32_t dim0 = base + j0;

    float m_max = -1e30f;
    for (uint32_t s = 0u; s < num_splits; ++s) {
        size_t sm_idx = (size_t)h_idx * (size_t)num_splits + (size_t)s;
        if (d_part_l[sm_idx] > 0.0f) {
            m_max = fmaxf(m_max, d_part_m[sm_idx]);
        }
    }
    float o0 = 0.0f, o1 = 0.0f, l_tot = 0.0f;
    for (uint32_t s = 0u; s < num_splits; ++s) {
        size_t sm_idx = (size_t)h_idx * (size_t)num_splits + (size_t)s;
        float ls = d_part_l[sm_idx];
        if (ls > 0.0f) {
            float w = expf(d_part_m[sm_idx] - m_max);
            const float *po = d_part_o_rot + sm_idx * XENO_CSA2_H8_NOPE + dim0;
            o0 = fmaf(po[0], w, o0);
            o1 = fmaf(po[1], w, o1);
            l_tot = fmaf(ls, w, l_tot);
        }
    }
    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    o0 *= inv_l;
    o1 *= inv_l;

    /* Exact inverse: D * H64(o_rot) + mu_c (Identity A!) */
    xeno_csa2_h8_warp_fwht64(o0, o1, lane);
    uint64_t tseed = (rot_seed != 0ULL) ? (rot_seed ^ (uint64_t)base) : 0ULL;
    o0 *= xeno_csa2_h8_sign(j0, tseed);
    o1 *= xeno_csa2_h8_sign(j1, tseed);
    if (d_mu_c) {
        o0 += d_mu_c[dim0];
        o1 += d_mu_c[dim0 + 1u];
    }
    float *out = d_out_nope + (size_t)h_idx * XENO_CSA2_H8_NOPE + dim0;
    out[0] = o0;
    out[1] = o1;
}

/* ============================================================================
 * 5. C-ABI Launch Wrappers (explicit stream_ptr, zero internal allocations)
 * ========================================================================== */

extern "C" int xeno_cuda_csa2_q2h8_prepare_q(
    const float *d_q_nope,
    uint64_t rot_seed,
    uint32_t B,
    uint32_t Hq,
    float *d_q_rot,
    void *stream_ptr
) {
    if (!d_q_nope || !d_q_rot || B == 0u || Hq == 0u) return -1;
    xeno_csa2_q2h8_prepare_q_kernel<<<B * Hq, XENO_CSA2_H8_THREADS, 0, (cudaStream_t)stream_ptr>>>(
        d_q_nope, rot_seed, d_q_rot
    );
    return (int)cudaGetLastError();
}

extern "C" int xeno_cuda_csa2_q2h8_append(
    const float    *d_in_nope,
    const uint16_t *d_in_kpe_bf16,
    const float    *d_mu_c,
    const uint2    *d_h8_lut,
    uint64_t rot_seed,
    uint32_t n_new,
    int32_t  *d_cur_seq,
    uint32_t t_start_val,
    int update_cur_seq,
    uint32_t max_seq,
    uint16_t *d_codes,
    __half   *d_scales,
    uint16_t *d_kpe_cache,
    uint32_t B,
    void *stream_ptr
) {
    if (!d_in_nope || !d_in_kpe_bf16 || !d_h8_lut || !d_codes || !d_scales || !d_kpe_cache ||
        B == 0u || n_new == 0u || max_seq == 0u) {
        return -1;
    }
    dim3 grid(B, n_new, 1u);
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    xeno_csa2_q2h8_append_kernel<<<grid, XENO_CSA2_H8_THREADS, 0, stream>>>(
        d_in_nope, d_in_kpe_bf16, d_mu_c, d_h8_lut, rot_seed,
        n_new, d_cur_seq, t_start_val, max_seq,
        d_codes, d_scales, d_kpe_cache
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
    if (d_cur_seq && update_cur_seq) {
        xeno_csa2_q2h8_inc_seq_kernel<<<1u, 1u, 0, stream>>>(d_cur_seq, (int32_t)n_new);
        err = cudaGetLastError();
    }
    return (int)err;
}

extern "C" int xeno_cuda_csa2_q2h8_attend_splitk_f32(
    const float    *d_q_rot,
    const float    *d_q_pe,
    const uint16_t *d_codes,
    const __half   *d_scales,
    const uint16_t *d_kpe_bf16,
    const uint2    *d_h8_lut,
    const int32_t  *d_active_tokens,
    uint32_t n_active,
    const int32_t  *d_cur_seq,
    uint32_t seq_len_val,
    uint32_t max_seq,
    uint32_t B,
    uint32_t Hq,
    uint32_t num_splits,
    float scale,
    float *d_part_o_rot,
    float *d_part_m,
    float *d_part_l,
    void *stream_ptr
) {
    if (!d_q_rot || !d_q_pe || !d_codes || !d_scales || !d_kpe_bf16 || !d_h8_lut ||
        !d_part_o_rot || !d_part_m || !d_part_l ||
        B == 0u || Hq == 0u || num_splits == 0u || max_seq == 0u) {
        return -1;
    }
    dim3 grid(num_splits, (Hq + XENO_CSA2_H8_GTILE - 1u) / XENO_CSA2_H8_GTILE, B);
    xeno_csa2_q2h8_attend_splitk_kernel<<<grid, XENO_CSA2_H8_THREADS, 0, (cudaStream_t)stream_ptr>>>(
        d_q_rot, d_q_pe, d_codes, d_scales, d_kpe_bf16, d_h8_lut,
        d_active_tokens, n_active, d_cur_seq, seq_len_val, max_seq, Hq, num_splits, scale,
        d_part_o_rot, d_part_m, d_part_l
    );
    return (int)cudaGetLastError();
}

extern "C" int xeno_cuda_csa2_q2h8_merge_inv_fwht_f32(
    const float *d_part_o_rot,
    const float *d_part_m,
    const float *d_part_l,
    const float *d_mu_c,
    uint64_t rot_seed,
    uint32_t B,
    uint32_t Hq,
    uint32_t num_splits,
    float *d_out_nope,
    void *stream_ptr
) {
    if (!d_part_o_rot || !d_part_m || !d_part_l || !d_out_nope ||
        B == 0u || Hq == 0u || num_splits == 0u) {
        return -1;
    }
    xeno_csa2_q2h8_merge_inv_fwht_kernel<<<B * Hq, XENO_CSA2_H8_THREADS, 0, (cudaStream_t)stream_ptr>>>(
        d_part_o_rot, d_part_m, d_part_l, d_mu_c, rot_seed, num_splits, d_out_nope
    );
    return (int)cudaGetLastError();
}
