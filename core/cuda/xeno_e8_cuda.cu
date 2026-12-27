/*
 * core/cuda/xeno_e8_cuda.cu — Q2-H8-HADAMARD 2.25-bit/w CUDA Kernels
 *
 * SPDX-License-Identifier: MIT
 *
 * Provenance:
 *   GPU port of Synergy S2 (core/xeno_e8_codec.h, docs/ECOSYSTEM_SYNERGY_AUDIT_2026-12-26.md).
 *   Combines SpearVM Conway-Sloane H8 dual-scale 2.0 KiB lattice (2.25 bits/w at G=64,
 *   ratio 0.140625x vs FP16) with Block-64 warp-register orthonormal FWHT (works for ANY
 *   K multiple of 64, incl. K=896, K=4096, K=4864) and optional per-channel equalization.
 *
 * Honest Status:
 *   - q2_h8_cuda_sm75: unverified_no_gpu
 *   - q2_h8_cuda_sm121: unverified_no_gpu
 *   - gb10_sm121_diagnostic (NVIDIA GB10, 580.178.04, cc=12.1, shmem_delta_kib=0,
 *     receipt docs/data/gb10_e8_cuda_receipt_2026_12_26.json,
 *     sha256 5223e5eb159c87727a7d7751df97b7f1d1b61d1df2fb74adb1ac3a95693c403f):
 *     GO out-of-L2 (4Kx4K 30.67 us, 3.30x-3.58x, 1094 GB/s; lm_head 152Kx896 270.61 us,
 *     1006.1 GB/s; EQ outlier cos=0.9703; rel_err=0.00037-0.00040, <=1 ULP FP16);
 *     honest NO-GO on L2-warm SwiGLU 4864x896 (22.45 vs 16.90 us, 0.753x vs 24 MiB L2).
 *   - CPU reference & warp-butterfly parity verified via tests/test_e8_cuda_ref.py.
 *   - zero_copy = 0: bounded cudaMalloc ONLY; NEVER cudaHostRegisterMapped.
 *   - Reproduce:
 *       make -C core/cuda ARCH=sm_75  libxeno_e8_cuda.so bench_e8_cuda
 *       make -C core/cuda ARCH=sm_121 libxeno_e8_cuda.so bench_e8_cuda
 *       ./core/cuda/bench_e8_cuda | tee /tmp/gb10_e8_cuda.json
 *
 * Public extern "C" API (all accept CUDA stream_ptr as void *):
 *   1. xeno_cuda_h8_fwht64_f16
 *   2. xeno_cuda_rmsnorm_h8_fwht64_f16
 *   3. xeno_cuda_q2_h8_gemv_f16
 *   4. xeno_cuda_q2_h8_gemv_res_f16
 *   5. xeno_cuda_q2_h8_swiglu_gemv_f16
 */

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "../xeno_e8_codec.h"
#include "../xeno_spear_policy.h"

static uint2 *g_d_h8_lut = nullptr;
static int    g_h8_lut_dev = -1;

__host__ __device__ static inline float xeno_h8_sign_f32(uint32_t j, uint64_t seed) {
    uint64_t z = seed + (uint64_t)(j + 1u) * 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= (z >> 31);
    return (z & 1ULL) ? -1.0f : 1.0f;
}

#ifdef XENO_E8_CUDA_MAIN
__host__ static inline void xeno_h8_pack_matrix_fwht64_host(
    const XenoH8Lut *lut,
    const float     *W,
    uint32_t         M,
    uint32_t         K,
    uint64_t         seed,
    uint16_t        *out_codes,
    uint16_t        *out_scales_f16
) {
    const uint32_t n_grp = K / XENO_H8_GROUP;
    const uint32_t n_blk = K / 8u;
    float blk[XENO_H8_GROUP];
    for (uint32_t m = 0u; m < M; ++m) {
        const float *row = W + (size_t)m * (size_t)K;
        for (uint32_t g = 0u; g < n_grp; ++g) {
            uint32_t base = g * XENO_H8_GROUP;
            for (uint32_t j = 0u; j < XENO_H8_GROUP; ++j) {
                blk[j] = row[base + j] * xeno_h8_sign_f32(base + j, seed);
            }
            xeno_fwht_inplace_f32(blk, XENO_H8_GROUP);
            xeno_h8_pack_matrix_plain(
                lut, blk, 1u, XENO_H8_GROUP,
                out_codes + (size_t)m * (size_t)n_blk + (size_t)g * 8u,
                out_scales_f16 + (size_t)m * (size_t)n_grp + g
            );
        }
    }
}
#endif /* XENO_E8_CUDA_MAIN */

__host__ static inline int xeno_cuda_h8_ensure_lut(void) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return -1;
    if (g_d_h8_lut != nullptr && g_h8_lut_dev == dev) return 0;

    XenoH8Lut host_lut;
    xeno_h8_init_lut(&host_lut);
    uint2 packed[XENO_H8_LUT_SIZE];
    for (uint32_t i = 0u; i < XENO_H8_LUT_SIZE; ++i) {
        const uint8_t *p = host_lut.pat[i];
        packed[i].x = (uint32_t)p[0] | ((uint32_t)p[1] << 8)
                    | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
        packed[i].y = (uint32_t)p[4] | ((uint32_t)p[5] << 8)
                    | ((uint32_t)p[6] << 16) | ((uint32_t)p[7] << 24);
    }
    uint2 *d_ptr = nullptr;
    if (cudaMalloc(&d_ptr, sizeof(packed)) != cudaSuccess) return -2;
    if (cudaMemcpy(d_ptr, packed, sizeof(packed), cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(d_ptr);
        return -3;
    }
    if (g_d_h8_lut != nullptr && g_h8_lut_dev != dev) {
        cudaFree(g_d_h8_lut);
    }
    g_d_h8_lut = d_ptr;
    g_h8_lut_dev = dev;
    return 0;
}

__device__ __forceinline__ float xeno_warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

/* Exact orthonormal Block-64 Walsh-Hadamard transform across 1 warp (32 lanes).
 * Each lane holds v0 = x[2*lane] and v1 = x[2*lane + 1]. */
__device__ __forceinline__ void xeno_warp_fwht64_f32(float &v0, float &v1, int lane) {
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

/* Loads 2.0 KiB H8 pattern LUT into CTA shared memory (2 loads per thread at 128 threads). */
__device__ __forceinline__ void xeno_h8_load_lut_smem(
    const uint2 *__restrict__ g_lut,
    uint2 *__restrict__ s_lut
) {
    for (uint32_t i = threadIdx.x; i < XENO_H8_LUT_SIZE; i += blockDim.x) {
        s_lut[i] = g_lut[i];
    }
    __syncthreads();
}

__device__ __forceinline__ float xeno_h8_dot8_f16(
    const uint2 *__restrict__ s_lut,
    uint16_t code,
    uint4 xv
) {
    uint2 p = s_lut[code & 0xFFu];
    uint32_t s7mask = (code >> 8) & 0x7Fu;
    int u0 = (int)(p.x & 0xFFu);         if (s7mask & 1u)  u0 = -u0;
    int u1 = (int)((p.x >> 8) & 0xFFu);  if (s7mask & 2u)  u1 = -u1;
    int u2 = (int)((p.x >> 16) & 0xFFu); if (s7mask & 4u)  u2 = -u2;
    int u3 = (int)((p.x >> 24) & 0xFFu); if (s7mask & 8u)  u3 = -u3;
    int u4 = (int)(p.y & 0xFFu);         if (s7mask & 16u) u4 = -u4;
    int u5 = (int)((p.y >> 8) & 0xFFu);  if (s7mask & 32u) u5 = -u5;
    int u6 = (int)((p.y >> 16) & 0xFFu); if (s7mask & 64u) u6 = -u6;
    int u7abs = (int)((p.y >> 24) & 0xFFu);
    int sum06 = u0 + u1 + u2 + u3 + u4 + u5 + u6;
    int u7 = (((sum06 + u7abs) & 3) == 0) ? u7abs : -u7abs;

    __half2 h0 = *reinterpret_cast<const __half2 *>(&xv.x);
    __half2 h1 = *reinterpret_cast<const __half2 *>(&xv.y);
    __half2 h2 = *reinterpret_cast<const __half2 *>(&xv.z);
    __half2 h3 = *reinterpret_cast<const __half2 *>(&xv.w);

    float acc = (float)u0 * __low2float(h0);
    acc = fmaf((float)u1, __high2float(h0), acc);
    acc = fmaf((float)u2, __low2float(h1), acc);
    acc = fmaf((float)u3, __high2float(h1), acc);
    acc = fmaf((float)u4, __low2float(h2), acc);
    acc = fmaf((float)u5, __high2float(h2), acc);
    acc = fmaf((float)u6, __low2float(h3), acc);
    acc = fmaf((float)u7, __high2float(h3), acc);
    return acc * ((code & 0x8000u) ? (XENO_H8_S1 * 0.5f) : (XENO_H8_S0 * 0.5f));
}

/* ============================================================================
 * 1. Optional Equalize + Rademacher + Block-64 Warp FWHT (no RMSNorm)
 * ========================================================================== */
extern "C" __global__ void xeno_h8_fwht64_f16_kernel(
    const __half *__restrict__ x,
    const float  *__restrict__ inv_s,
    __half       *__restrict__ x_rot,
    int K,
    uint64_t seed
) {
    int g = (int)blockIdx.x * ((int)blockDim.x >> 5) + ((int)threadIdx.x >> 5);
    int n_grp = K >> 6;
    if (g >= n_grp) return;
    int lane = (int)(threadIdx.x & 31u);
    uint32_t j0 = (uint32_t)(g * 64 + lane * 2);
    uint32_t j1 = j0 + 1u;

    float v0 = __half2float(x[j0]);
    float v1 = __half2float(x[j1]);
    if (inv_s != nullptr) {
        v0 *= inv_s[j0];
        v1 *= inv_s[j1];
    }
    v0 *= xeno_h8_sign_f32(j0, seed);
    v1 *= xeno_h8_sign_f32(j1, seed);
    xeno_warp_fwht64_f32(v0, v1, lane);
    x_rot[j0] = __float2half(v0);
    x_rot[j1] = __float2half(v1);
}

/* ============================================================================
 * 2. Single-CTA Fused RMSNorm + Equalize + Rademacher + Block-64 Warp FWHT
 * ========================================================================== */
extern "C" __global__ void xeno_rmsnorm_h8_fwht64_f16_kernel(
    const __half *__restrict__ x,
    const __half *__restrict__ norm_w,
    float eps,
    const float  *__restrict__ inv_s,
    __half       *__restrict__ x_rot,
    int K,
    uint64_t seed
) {
    __shared__ float s_sum[8];
    __shared__ float s_inv_rms;
    int tid = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int n_warps = (int)blockDim.x >> 5;

    float ss = 0.0f;
    for (int j = tid; j < K; j += (int)blockDim.x) {
        float v = __half2float(x[j]);
        ss = fmaf(v, v, ss);
    }
    ss = xeno_warp_sum_f32(ss);
    if (lane == 0) s_sum[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < n_warps) ? s_sum[lane] : 0.0f;
        tot = xeno_warp_sum_f32(tot);
        if (lane == 0) s_inv_rms = rsqrtf(tot / (float)K + eps);
    }
    __syncthreads();
    float inv_rms = s_inv_rms;

    int n_grp = K >> 6;
    for (int g = warp; g < n_grp; g += n_warps) {
        uint32_t j0 = (uint32_t)(g * 64 + lane * 2);
        uint32_t j1 = j0 + 1u;
        float v0 = __half2float(x[j0]) * inv_rms;
        float v1 = __half2float(x[j1]) * inv_rms;
        if (norm_w != nullptr) {
            v0 *= __half2float(norm_w[j0]);
            v1 *= __half2float(norm_w[j1]);
        }
        if (inv_s != nullptr) {
            v0 *= inv_s[j0];
            v1 *= inv_s[j1];
        }
        v0 *= xeno_h8_sign_f32(j0, seed);
        v1 *= xeno_h8_sign_f32(j1, seed);
        xeno_warp_fwht64_f32(v0, v1, lane);
        x_rot[j0] = __float2half(v0);
        x_rot[j1] = __float2half(v1);
    }
}

/* ============================================================================
 * 3. Q2-H8-HADAMARD GEMV (B=1, 4 warps/CTA, 2.0 KiB SMEM LUT)
 * ========================================================================== */
extern "C" __global__ void xeno_q2_h8_gemv_f16_kernel(
    const uint2    *__restrict__ g_lut,
    const __half   *__restrict__ x_rot,
    const uint16_t *__restrict__ w_codes,
    const __half   *__restrict__ w_scales,
    const __half   *__restrict__ bias,
    const __half   *__restrict__ res,
    __half         *__restrict__ y,
    int M,
    int K
) {
    __shared__ uint2 s_lut[XENO_H8_LUT_SIZE];
    xeno_h8_load_lut_smem(g_lut, s_lut);

    int warp = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31u);
    int m = (int)blockIdx.x * 4 + warp;
    if (m >= M) return;

    int n_blk = K >> 3;
    int n_grp = K >> 6;
    const uint16_t *rcodes = w_codes + (size_t)m * (size_t)n_blk;
    const __half *rscales = w_scales + (size_t)m * (size_t)n_grp;
    const uint4 *x_u4 = reinterpret_cast<const uint4 *>(x_rot);

    float acc = 0.0f;
    for (int blk = lane; blk < n_blk; blk += 32) {
        uint16_t code = rcodes[blk];
        float gs = __half2float(rscales[blk >> 3]);
        acc = fmaf(gs, xeno_h8_dot8_f16(s_lut, code, x_u4[blk]), acc);
    }
    acc = xeno_warp_sum_f32(acc);
    if (lane == 0) {
        if (bias != nullptr) acc += __half2float(bias[m]);
        if (res != nullptr) acc += __half2float(res[m]);
        y[m] = __float2half(acc);
    }
}

/* ============================================================================
 * 4. Fused Q2-H8-HADAMARD SwiGLU: silu(W_gate @ x_rot) * (W_up @ x_rot)
 * ========================================================================== */
extern "C" __global__ void xeno_q2_h8_swiglu_gemv_f16_kernel(
    const uint2    *__restrict__ g_lut,
    const __half   *__restrict__ x_rot,
    const uint16_t *__restrict__ wg_codes,
    const __half   *__restrict__ wg_scales,
    const uint16_t *__restrict__ wu_codes,
    const __half   *__restrict__ wu_scales,
    __half         *__restrict__ y,
    int M,
    int K
) {
    __shared__ uint2 s_lut[XENO_H8_LUT_SIZE];
    xeno_h8_load_lut_smem(g_lut, s_lut);

    int warp = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31u);
    int m = (int)blockIdx.x * 4 + warp;
    if (m >= M) return;

    int n_blk = K >> 3;
    int n_grp = K >> 6;
    const uint16_t *gc = wg_codes + (size_t)m * (size_t)n_blk;
    const __half *gs = wg_scales + (size_t)m * (size_t)n_grp;
    const uint16_t *uc = wu_codes + (size_t)m * (size_t)n_blk;
    const __half *us = wu_scales + (size_t)m * (size_t)n_grp;
    const uint4 *x_u4 = reinterpret_cast<const uint4 *>(x_rot);

    float ag = 0.0f;
    float au = 0.0f;
    for (int blk = lane; blk < n_blk; blk += 32) {
        uint4 xv = x_u4[blk];
        int grp = blk >> 3;
        ag = fmaf(__half2float(gs[grp]), xeno_h8_dot8_f16(s_lut, gc[blk], xv), ag);
        au = fmaf(__half2float(us[grp]), xeno_h8_dot8_f16(s_lut, uc[blk], xv), au);
    }
    ag = xeno_warp_sum_f32(ag);
    au = xeno_warp_sum_f32(au);
    if (lane == 0) {
        float silu_g = ag / (1.0f + __expf(-ag));
        y[m] = __float2half(silu_g * au);
    }
}

/* ============================================================================
 * Public extern "C" launchers
 * ========================================================================== */
extern "C" int xeno_cuda_h8_fwht64_f16(
    const void *d_x,
    const void *d_inv_s,
    void       *d_x_rot,
    int         K,
    uint64_t    seed,
    void       *stream_ptr
) {
    if (!d_x || !d_x_rot || K <= 0 || (K & 63) != 0) return -1;
    int n_grp = K >> 6;
    int blocks = (n_grp + 3) / 4;
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    xeno_h8_fwht64_f16_kernel<<<blocks, 128u, 0, stream>>>(
        static_cast<const __half *>(d_x),
        static_cast<const float *>(d_inv_s),
        static_cast<__half *>(d_x_rot),
        K, seed
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

extern "C" int xeno_cuda_rmsnorm_h8_fwht64_f16(
    const void *d_x,
    const void *d_norm_w,
    float       eps,
    const void *d_inv_s,
    void       *d_x_rot,
    int         K,
    uint64_t    seed,
    void       *stream_ptr
) {
    if (!d_x || !d_x_rot || K <= 0 || (K & 63) != 0 || K > 16384) return -1;
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    xeno_rmsnorm_h8_fwht64_f16_kernel<<<1, 256u, 0, stream>>>(
        static_cast<const __half *>(d_x),
        static_cast<const __half *>(d_norm_w),
        eps,
        static_cast<const float *>(d_inv_s),
        static_cast<__half *>(d_x_rot),
        K, seed
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

extern "C" int xeno_cuda_q2_h8_gemv_f16(
    const void *d_x_rot,
    const void *d_w_codes,
    const void *d_w_scales,
    const void *d_bias,
    void       *d_y,
    int         M,
    int         K,
    void       *stream_ptr
) {
    if (!d_x_rot || !d_w_codes || !d_w_scales || !d_y || M <= 0 || K <= 0 || (K & 63) != 0) return -1;
    if (xeno_cuda_h8_ensure_lut() != 0) return -3;
    int blocks = (M + 3) / 4;
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    xeno_q2_h8_gemv_f16_kernel<<<blocks, 128u, 0, stream>>>(
        g_d_h8_lut,
        static_cast<const __half *>(d_x_rot),
        static_cast<const uint16_t *>(d_w_codes),
        static_cast<const __half *>(d_w_scales),
        static_cast<const __half *>(d_bias),
        nullptr,
        static_cast<__half *>(d_y),
        M, K
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

extern "C" int xeno_cuda_q2_h8_gemv_res_f16(
    const void *d_x_rot,
    const void *d_w_codes,
    const void *d_w_scales,
    const void *d_bias,
    const void *d_res,
    void       *d_y,
    int         M,
    int         K,
    void       *stream_ptr
) {
    if (!d_x_rot || !d_w_codes || !d_w_scales || !d_res || !d_y || M <= 0 || K <= 0 || (K & 63) != 0) return -1;
    if (xeno_cuda_h8_ensure_lut() != 0) return -3;
    int blocks = (M + 3) / 4;
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    xeno_q2_h8_gemv_f16_kernel<<<blocks, 128u, 0, stream>>>(
        g_d_h8_lut,
        static_cast<const __half *>(d_x_rot),
        static_cast<const uint16_t *>(d_w_codes),
        static_cast<const __half *>(d_w_scales),
        static_cast<const __half *>(d_bias),
        static_cast<const __half *>(d_res),
        static_cast<__half *>(d_y),
        M, K
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

extern "C" int xeno_cuda_q2_h8_swiglu_gemv_f16(
    const void *d_x_rot,
    const void *d_wg_codes,
    const void *d_wg_scales,
    const void *d_wu_codes,
    const void *d_wu_scales,
    void       *d_y,
    int         M,
    int         K,
    void       *stream_ptr
) {
    if (!d_x_rot || !d_wg_codes || !d_wg_scales || !d_wu_codes || !d_wu_scales || !d_y || M <= 0 || K <= 0 || (K & 63) != 0) return -1;
    if (xeno_cuda_h8_ensure_lut() != 0) return -3;
    int blocks = (M + 3) / 4;
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    xeno_q2_h8_swiglu_gemv_f16_kernel<<<blocks, 128u, 0, stream>>>(
        g_d_h8_lut,
        static_cast<const __half *>(d_x_rot),
        static_cast<const uint16_t *>(d_wg_codes),
        static_cast<const __half *>(d_wg_scales),
        static_cast<const uint16_t *>(d_wu_codes),
        static_cast<const __half *>(d_wu_scales),
        static_cast<__half *>(d_y),
        M, K
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

/* ============================================================================
 * Standalone GPU Benchmark & Parity Harness
 * ========================================================================== */
#ifdef XENO_E8_CUDA_MAIN

#include <vector>

static uint64_t g_e8_rng = 0x517CC1B727220A95ULL;
static double e8_u01(void) {
    uint64_t z = (g_e8_rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return (double)((z ^ (z >> 31)) >> 11) * (1.0 / 9007199254740992.0);
}
static float e8_gauss(void) {
    double u1 = e8_u01();
    if (u1 < 1e-12) u1 = 1e-12;
    return (float)(sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * e8_u01()));
}
static float e8_t3(void) {
    float g = e8_gauss(), c1 = e8_gauss(), c2 = e8_gauss(), c3 = e8_gauss();
    float ch = c1 * c1 + c2 * c2 + c3 * c3;
    return g / sqrtf((ch < 1e-8f ? 1e-8f : ch) / 3.0f);
}

static double e8_cos_f32(const float *a, const float *b, int n) {
    double ab = 0.0, aa = 0.0, bb = 0.0;
    for (int i = 0; i < n; ++i) {
        ab += (double)a[i] * (double)b[i];
        aa += (double)a[i] * (double)a[i];
        bb += (double)b[i] * (double)b[i];
    }
    return ab / (sqrt(aa * bb) + 1e-18);
}

static double e8_sqnr_db(const float *ref, const float *hat, size_t n) {
    double sig = 0.0, err = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double r = (double)ref[i], d = r - (double)hat[i];
        sig += r * r;
        err += d * d;
    }
    return 10.0 * log10(sig / (err + 1e-18));
}

__global__ static void e8_dense_gemv_f16_kernel(
    const __half *__restrict__ x,
    const __half *__restrict__ W,
    __half       *__restrict__ y,
    int M, int K
) {
    int warp = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31u);
    int m = (int)blockIdx.x * 4 + warp;
    if (m >= M) return;
    const uint4 *x4 = reinterpret_cast<const uint4 *>(x);
    const uint4 *w4 = reinterpret_cast<const uint4 *>(W + (size_t)m * (size_t)K);
    int k8 = K >> 3;
    float acc = 0.0f;
    for (int i = lane; i < k8; i += 32) {
        uint4 xv = x4[i], wv = w4[i];
        __half2 hx0 = *reinterpret_cast<const __half2 *>(&xv.x), hw0 = *reinterpret_cast<const __half2 *>(&wv.x);
        __half2 hx1 = *reinterpret_cast<const __half2 *>(&xv.y), hw1 = *reinterpret_cast<const __half2 *>(&wv.y);
        __half2 hx2 = *reinterpret_cast<const __half2 *>(&xv.z), hw2 = *reinterpret_cast<const __half2 *>(&wv.z);
        __half2 hx3 = *reinterpret_cast<const __half2 *>(&xv.w), hw3 = *reinterpret_cast<const __half2 *>(&wv.w);
        acc = fmaf(__low2float(hx0), __low2float(hw0), acc);
        acc = fmaf(__high2float(hx0), __high2float(hw0), acc);
        acc = fmaf(__low2float(hx1), __low2float(hw1), acc);
        acc = fmaf(__high2float(hx1), __high2float(hw1), acc);
        acc = fmaf(__low2float(hx2), __low2float(hw2), acc);
        acc = fmaf(__high2float(hx2), __high2float(hw2), acc);
        acc = fmaf(__low2float(hx3), __low2float(hw3), acc);
        acc = fmaf(__high2float(hx3), __high2float(hw3), acc);
    }
    acc = xeno_warp_sum_f32(acc);
    if (lane == 0) y[m] = __float2half(acc);
}

__global__ static void e8_dense_swiglu_f16_kernel(
    const __half *__restrict__ x,
    const __half *__restrict__ Wg,
    const __half *__restrict__ Wu,
    __half       *__restrict__ y,
    int M, int K
) {
    int warp = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31u);
    int m = (int)blockIdx.x * 4 + warp;
    if (m >= M) return;
    const uint4 *x4 = reinterpret_cast<const uint4 *>(x);
    const uint4 *g4 = reinterpret_cast<const uint4 *>(Wg + (size_t)m * (size_t)K);
    const uint4 *u4 = reinterpret_cast<const uint4 *>(Wu + (size_t)m * (size_t)K);
    int k8 = K >> 3;
    float ag = 0.0f, au = 0.0f;
    for (int i = lane; i < k8; i += 32) {
        uint4 xv = x4[i], gv = g4[i], uv = u4[i];
        __half2 hx0 = *reinterpret_cast<const __half2 *>(&xv.x), hg0 = *reinterpret_cast<const __half2 *>(&gv.x), hu0 = *reinterpret_cast<const __half2 *>(&uv.x);
        __half2 hx1 = *reinterpret_cast<const __half2 *>(&xv.y), hg1 = *reinterpret_cast<const __half2 *>(&gv.y), hu1 = *reinterpret_cast<const __half2 *>(&uv.y);
        __half2 hx2 = *reinterpret_cast<const __half2 *>(&xv.z), hg2 = *reinterpret_cast<const __half2 *>(&gv.z), hu2 = *reinterpret_cast<const __half2 *>(&uv.z);
        __half2 hx3 = *reinterpret_cast<const __half2 *>(&xv.w), hg3 = *reinterpret_cast<const __half2 *>(&gv.w), hu3 = *reinterpret_cast<const __half2 *>(&uv.w);
        ag = fmaf(__low2float(hx0), __low2float(hg0), ag); ag = fmaf(__high2float(hx0), __high2float(hg0), ag);
        ag = fmaf(__low2float(hx1), __low2float(hg1), ag); ag = fmaf(__high2float(hx1), __high2float(hg1), ag);
        ag = fmaf(__low2float(hx2), __low2float(hg2), ag); ag = fmaf(__high2float(hx2), __high2float(hg2), ag);
        ag = fmaf(__low2float(hx3), __low2float(hg3), ag); ag = fmaf(__high2float(hx3), __high2float(hg3), ag);
        au = fmaf(__low2float(hx0), __low2float(hu0), au); au = fmaf(__high2float(hx0), __high2float(hu0), au);
        au = fmaf(__low2float(hx1), __low2float(hu1), au); au = fmaf(__high2float(hx1), __high2float(hu1), au);
        au = fmaf(__low2float(hx2), __low2float(hu2), au); au = fmaf(__high2float(hx2), __high2float(hu2), au);
        au = fmaf(__low2float(hx3), __low2float(hu3), au); au = fmaf(__high2float(hx3), __high2float(hu3), au);
    }
    ag = xeno_warp_sum_f32(ag);
    au = xeno_warp_sum_f32(au);
    if (lane == 0) y[m] = __float2half((ag / (1.0f + __expf(-ag))) * au);
}

static void e8_check(cudaError_t err, const char *msg) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error at %s: %s\n", msg, cudaGetErrorString(err));
        exit(1);
    }
}

template <typename Fn>
static float e8_time_us(Fn fn, int warmup, int iters, cudaStream_t s) {
    for (int i = 0; i < warmup; ++i) fn();
    cudaStreamSynchronize(s);
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaEventRecord(a, s);
    for (int i = 0; i < iters; ++i) fn();
    cudaEventRecord(b, s);
    cudaEventSynchronize(b);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return (ms * 1000.0f) / (float)iters;
}

int main(void) {
    cudaDeviceProp prop;
    e8_check(cudaGetDeviceProperties(&prop, 0), "props");
    e8_check((cudaError_t)xeno_cuda_h8_ensure_lut(), "ensure_lut");
    cudaStream_t stream;
    e8_check(cudaStreamCreate(&stream), "stream");

    XenoH8Lut lut;
    xeno_h8_init_lut(&lut);
    const uint64_t seed = 0xCAFEBABE12345678ULL;

    printf("{\n");
    printf("  \"status\": \"measured\",\n");
    printf("  \"device\": \"%s\",\n", prop.name);
    printf("  \"compute_cap\": \"%d.%d\",\n", prop.major, prop.minor);
    printf("  \"zero_copy\": 0,\n");
    printf("  \"bits_per_w\": 2.25,\n");
    printf("  \"weight_ratio\": 0.140625,\n");
    printf("  \"lut_bytes\": 2048,\n");

    /* 1. Fused RMSNorm + Block-64 Warp FWHT parity & latency */
    printf("  \"rmsnorm_fwht64\": [\n");
    const int k_list[2] = {896, 4096};
    for (int ki = 0; ki < 2; ++ki) {
        int K = k_list[ki];
        std::vector<float> hx_f(K), hw_f(K), href(K);
        std::vector<__half> hx(K), hw(K), hout(K);
        double ss = 0.0;
        for (int j = 0; j < K; ++j) {
            hx_f[j] = e8_gauss();
            hw_f[j] = 1.0f + 0.1f * e8_gauss();
            hx[j] = __float2half(hx_f[j]);
            hw[j] = __float2half(hw_f[j]);
            float xf = __half2float(hx[j]);
            ss += (double)xf * (double)xf;
        }
        float inv_rms = (float)(1.0 / sqrt(ss / (double)K + 1e-6));
        for (int g = 0; g < K / 64; ++g) {
            float blk[64];
            for (int j = 0; j < 64; ++j) {
                uint32_t idx = (uint32_t)(g * 64 + j);
                blk[j] = __half2float(hx[idx]) * inv_rms * __half2float(hw[idx]) * xeno_h8_sign_f32(idx, seed);
            }
            xeno_fwht_inplace_f32(blk, 64u);
            for (int j = 0; j < 64; ++j) href[g * 64 + j] = blk[j];
        }
        __half *dx = nullptr, *dw = nullptr, *dy = nullptr;
        e8_check(cudaMalloc(&dx, K * sizeof(__half)), "dx");
        e8_check(cudaMalloc(&dw, K * sizeof(__half)), "dw");
        e8_check(cudaMalloc(&dy, K * sizeof(__half)), "dy");
        e8_check(cudaMemcpy(dx, hx.data(), K * sizeof(__half), cudaMemcpyHostToDevice), "h2d x");
        e8_check(cudaMemcpy(dw, hw.data(), K * sizeof(__half), cudaMemcpyHostToDevice), "h2d w");
        float us = e8_time_us([&]() {
            xeno_cuda_rmsnorm_h8_fwht64_f16(dx, dw, 1e-6f, nullptr, dy, K, seed, stream);
        }, 20, 200, stream);
        e8_check(cudaMemcpy(hout.data(), dy, K * sizeof(__half), cudaMemcpyDeviceToHost), "d2h");
        float max_err = 0.0f;
        for (int j = 0; j < K; ++j) {
            float e = fabsf(__half2float(hout[j]) - href[j]);
            if (e > max_err) max_err = e;
        }
        printf("    {\"K\": %d, \"us\": %.3f, \"max_abs_err\": %.6f}%s\n", K, us, max_err, (ki == 0) ? "," : "");
        cudaFree(dx); cudaFree(dw); cudaFree(dy);
    }
    printf("  ],\n");

    /* 2. GEMV 4096x4096: dense FP16 vs Q2-SPEAR (plain) vs Q2-H8-FWHT64 */
    printf("  \"q2_h8_gemv_4096x4096\": [\n");
    const char *dnames[3] = {"gaussian", "student_t3", "outlier_cols_1pct_10x"};
    for (int di = 0; di < 3; ++di) {
        const int M = 4096, K = 4096;
        size_t nW = (size_t)M * (size_t)K;
        std::vector<float> hW(nW), hW_q2(nW), hW_h8(nW), hx_f(K), y_ref(M), y_q2_cpu(M), y_h8_cpu(M), y_h8_gpu(M);
        std::vector<__half> hx(K), hW16(nW), hx_rot(K), hy(M);
        std::vector<uint16_t> hcodes(nW / 8u), hscales(nW / 64u);
        for (int j = 0; j < K; ++j) {
            hx_f[j] = e8_gauss();
            hx[j] = __float2half(hx_f[j]);
            hx_f[j] = __half2float(hx[j]);
        }
        for (int m = 0; m < M; ++m) {
            for (int j = 0; j < K; ++j) {
                float v = (di == 1) ? fmaxf(-20.0f, fminf(20.0f, e8_t3()))
                                    : (e8_gauss() * ((di == 2 && (j % 100 == 7)) ? 10.0f : 1.0f));
                hW[(size_t)m * K + j] = v;
                hW16[(size_t)m * K + j] = __float2half(v);
            }
        }
        /* Q2-SPEAR plain CPU reference */
        for (size_t g = 0; g < nW / 64u; ++g) {
            double s2 = 0.0;
            for (size_t j = 0; j < 64u; ++j) s2 += (double)hW[g * 64u + j] * (double)hW[g * 64u + j];
            float rms = (float)sqrt(s2 / 64.0 + 1e-12), inv = 1.0f / rms;
            for (size_t j = 0; j < 64u; ++j) {
                uint8_t q = xeno_spear_quant2_rms_u8(hW[g * 64u + j], inv);
                hW_q2[g * 64u + j] = xeno_spear_dequant2_rms_f32(q, rms);
            }
        }
        /* Q2-H8-FWHT64 pack + CPU unpack ref */
        xeno_h8_pack_matrix_fwht64_host(&lut, hW.data(), (uint32_t)M, (uint32_t)K, seed, hcodes.data(), hscales.data());
        for (int m = 0; m < M; ++m) {
            float *r = hW_h8.data() + (size_t)m * K;
            xeno_h8_unpack_row(&lut, hcodes.data() + (size_t)m * (K / 8), hscales.data() + (size_t)m * (K / 64), (uint32_t)K, r);
            for (int g = 0; g < K / 64; ++g) {
                xeno_fwht_inplace_f32(r + g * 64, 64u);
                for (int j = 0; j < 64; ++j) r[g * 64 + j] *= xeno_h8_sign_f32((uint32_t)(g * 64 + j), seed);
            }
            double a0 = 0.0, a1 = 0.0, a2 = 0.0;
            for (int j = 0; j < K; ++j) {
                double xv = (double)hx_f[j];
                a0 += (double)hW[(size_t)m * K + j] * xv;
                a1 += (double)hW_q2[(size_t)m * K + j] * xv;
                a2 += (double)r[j] * xv;
            }
            y_ref[m] = (float)a0; y_q2_cpu[m] = (float)a1; y_h8_cpu[m] = (float)a2;
        }
        double q2_sqnr = e8_sqnr_db(hW.data(), hW_q2.data(), nW);
        double h8_sqnr = e8_sqnr_db(hW.data(), hW_h8.data(), nW);
        double q2_cos = e8_cos_f32(y_ref.data(), y_q2_cpu.data(), M);

        __half *dx = nullptr, *dxr = nullptr, *dW16 = nullptr, *dy = nullptr, *ds = nullptr;
        uint16_t *dc = nullptr;
        e8_check(cudaMalloc(&dx, K * sizeof(__half)), "dx");
        e8_check(cudaMalloc(&dxr, K * sizeof(__half)), "dxr");
        e8_check(cudaMalloc(&dW16, nW * sizeof(__half)), "dW16");
        e8_check(cudaMalloc(&dc, (nW / 8u) * sizeof(uint16_t)), "dc");
        e8_check(cudaMalloc(&ds, (nW / 64u) * sizeof(__half)), "ds");
        e8_check(cudaMalloc(&dy, M * sizeof(__half)), "dy");
        e8_check(cudaMemcpy(dx, hx.data(), K * sizeof(__half), cudaMemcpyHostToDevice), "h2d x");
        e8_check(cudaMemcpy(dW16, hW16.data(), nW * sizeof(__half), cudaMemcpyHostToDevice), "h2d W16");
        e8_check(cudaMemcpy(dc, hcodes.data(), (nW / 8u) * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d c");
        e8_check(cudaMemcpy(ds, hscales.data(), (nW / 64u) * sizeof(__half), cudaMemcpyHostToDevice), "h2d s");

        int blocks = (M + 3) / 4;
        float dense_us = e8_time_us([&]() {
            e8_dense_gemv_f16_kernel<<<blocks, 128u, 0, stream>>>(dx, dW16, dy, M, K);
        }, 10, 100, stream);
        float h8_us = e8_time_us([&]() {
            xeno_cuda_h8_fwht64_f16(dx, nullptr, dxr, K, seed, stream);
            xeno_cuda_q2_h8_gemv_f16(dxr, dc, ds, nullptr, dy, M, K, stream);
        }, 10, 100, stream);
        e8_check(cudaMemcpy(hy.data(), dy, M * sizeof(__half), cudaMemcpyDeviceToHost), "d2h y");
        float gpu_cpu_max = 0.0f;
        float gpu_cpu_f16_max = 0.0f;
        float max_abs_y = 0.0f;
        for (int m = 0; m < M; ++m) {
            y_h8_gpu[m] = __half2float(hy[m]);
            float e = fabsf(y_h8_gpu[m] - y_h8_cpu[m]);
            float ef16 = fabsf(y_h8_gpu[m] - __half2float(__float2half(y_h8_cpu[m])));
            float ay = fabsf(y_h8_cpu[m]);
            if (e > gpu_cpu_max) gpu_cpu_max = e;
            if (ef16 > gpu_cpu_f16_max) gpu_cpu_f16_max = ef16;
            if (ay > max_abs_y) max_abs_y = ay;
        }
        float gpu_cpu_rel = gpu_cpu_max / (max_abs_y + 1e-12f);
        double h8_cos = e8_cos_f32(y_ref.data(), y_h8_gpu.data(), M);
        double eff_gbs = ((double)nW * 2.0 / 1e9) / ((double)h8_us * 1e-6);

        /* Per-channel equalization (EQ, alpha=0.5) GPU path using d_inv_s != nullptr */
        std::vector<float> act_amax(K, 1e-6f), h_inv_s(K, 1.0f), y_h8_eq_cpu(M), y_h8_eq_gpu(M);
        std::vector<float> hW_eq(nW), hW_h8_eq(nW);
        std::vector<uint16_t> hcodes_eq(nW / 8u), hscales_eq(nW / 64u);
        uint64_t eq_state = 0x517cc1b727220a95ULL + (uint64_t)di * 0x9e3779b97f4a7c15ULL;
        auto eq_u01 = [&]() -> float {
            eq_state += 0x9e3779b97f4a7c15ULL;
            uint64_t z = eq_state;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            z ^= (z >> 31);
            return ((float)(z >> 40) + 0.5f) * (1.0f / 16777216.0f);
        };
        for (int cs = 0; cs < 32; ++cs) {
            for (int j = 0; j < K; j += 2) {
                float u1 = fmaxf(eq_u01(), 1e-7f);
                float u2 = eq_u01();
                float r = sqrtf(-2.0f * logf(u1));
                float a0 = fabsf(r * cosf(6.28318530718f * u2));
                float a1 = fabsf(r * sinf(6.28318530718f * u2));
                if (a0 > act_amax[j]) act_amax[j] = a0;
                if (j + 1 < K && a1 > act_amax[j + 1]) act_amax[j + 1] = a1;
            }
        }
        xeno_equalize_channels_f32(hW.data(), act_amax.data(), (uint32_t)M, (uint32_t)K, 0.5f, hW_eq.data(), h_inv_s.data());
        xeno_h8_pack_matrix_fwht64_host(&lut, hW_eq.data(), (uint32_t)M, (uint32_t)K, seed, hcodes_eq.data(), hscales_eq.data());
        for (int m = 0; m < M; ++m) {
            float *r = hW_h8_eq.data() + (size_t)m * K;
            xeno_h8_unpack_row(&lut, hcodes_eq.data() + (size_t)m * (K / 8), hscales_eq.data() + (size_t)m * (K / 64), (uint32_t)K, r);
            for (int g = 0; g < K / 64; ++g) {
                xeno_fwht_inplace_f32(r + g * 64, 64u);
                for (int j = 0; j < 64; ++j) r[g * 64 + j] *= xeno_h8_sign_f32((uint32_t)(g * 64 + j), seed);
            }
            double aeq = 0.0;
            for (int j = 0; j < K; ++j) aeq += (double)r[j] * ((double)hx_f[j] * (double)h_inv_s[j]);
            y_h8_eq_cpu[m] = (float)aeq;
        }
        float *d_inv_s = nullptr;
        uint16_t *dc_eq = nullptr;
        __half *ds_eq = nullptr;
        e8_check(cudaMalloc(&d_inv_s, (size_t)K * sizeof(float)), "d_inv_s");
        e8_check(cudaMalloc(&dc_eq, (nW / 8u) * sizeof(uint16_t)), "dc_eq");
        e8_check(cudaMalloc(&ds_eq, (nW / 64u) * sizeof(__half)), "ds_eq");
        e8_check(cudaMemcpy(d_inv_s, h_inv_s.data(), (size_t)K * sizeof(float), cudaMemcpyHostToDevice), "h2d inv_s");
        e8_check(cudaMemcpy(dc_eq, hcodes_eq.data(), (nW / 8u) * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d c_eq");
        e8_check(cudaMemcpy(ds_eq, hscales_eq.data(), (nW / 64u) * sizeof(__half), cudaMemcpyHostToDevice), "h2d s_eq");
        float h8_eq_us = e8_time_us([&]() {
            xeno_cuda_h8_fwht64_f16(dx, d_inv_s, dxr, K, seed, stream);
            xeno_cuda_q2_h8_gemv_f16(dxr, dc_eq, ds_eq, nullptr, dy, M, K, stream);
        }, 10, 100, stream);
        e8_check(cudaMemcpy(hy.data(), dy, M * sizeof(__half), cudaMemcpyDeviceToHost), "d2h y_eq");
        float gpu_eq_cpu_max = 0.0f;
        float max_abs_y_eq = 0.0f;
        for (int m = 0; m < M; ++m) {
            y_h8_eq_gpu[m] = __half2float(hy[m]);
            float e = fabsf(y_h8_eq_gpu[m] - y_h8_eq_cpu[m]);
            float ay = fabsf(y_h8_eq_cpu[m]);
            if (e > gpu_eq_cpu_max) gpu_eq_cpu_max = e;
            if (ay > max_abs_y_eq) max_abs_y_eq = ay;
        }
        float gpu_eq_cpu_rel = gpu_eq_cpu_max / (max_abs_y_eq + 1e-12f);
        double h8_eq_cos = e8_cos_f32(y_ref.data(), y_h8_eq_gpu.data(), M);
        cudaFree(d_inv_s); cudaFree(dc_eq); cudaFree(ds_eq);

        printf("    {\"dist\": \"%s\", \"dense_us\": %.3f, \"h8_us\": %.3f, \"speedup_x\": %.4f, "
               "\"eff_fp16_bw_gbs\": %.2f, \"q2_spear_sqnr_db\": %.3f, \"h8_sqnr_db\": %.3f, "
               "\"q2_spear_cos\": %.6f, \"h8_cos\": %.6f, \"gpu_vs_cpu_max_err\": %.5f, "
               "\"gpu_vs_cpu_rel_err\": %.6f, \"gpu_vs_cpu_fp16_max_err\": %.5f, "
               "\"h8_eq_us\": %.3f, \"h8_eq_cos\": %.6f, \"gpu_eq_vs_cpu_max_err\": %.5f, "
               "\"gpu_eq_vs_cpu_rel_err\": %.6f}%s\n",
               dnames[di], dense_us, h8_us, dense_us / (h8_us + 1e-6f), eff_gbs,
               q2_sqnr, h8_sqnr, q2_cos, h8_cos, gpu_cpu_max,
               gpu_cpu_rel, gpu_cpu_f16_max,
               h8_eq_us, h8_eq_cos, gpu_eq_cpu_max,
               gpu_eq_cpu_rel, (di < 2) ? "," : "");
        cudaFree(dx); cudaFree(dxr); cudaFree(dW16); cudaFree(dc); cudaFree(ds); cudaFree(dy);
    }
    printf("  ],\n");

    /* 3. lm_head 151936x896 (K=896 non-power-of-2!) — bounded H8 packed (38.3 MiB) */
    {
        const int M = 151936, K = 896;
        size_t nW = (size_t)M * (size_t)K;
        std::vector<float> hx_f(K), hrow(K), y_ref(M), y_gpu(M);
        std::vector<__half> hx(K), hy(M);
        std::vector<uint16_t> hcodes(nW / 8u), hscales(nW / 64u);
        for (int j = 0; j < K; ++j) {
            hx_f[j] = e8_gauss();
            hx[j] = __float2half(hx_f[j]);
            hx_f[j] = __half2float(hx[j]);
        }
        for (int m = 0; m < M; ++m) {
            for (int j = 0; j < K; ++j) hrow[j] = e8_gauss() * ((j % 100 == 7) ? 5.0f : 1.0f);
            double a0 = 0.0;
            for (int j = 0; j < K; ++j) a0 += (double)hrow[j] * (double)hx_f[j];
            y_ref[m] = (float)a0;
            xeno_h8_pack_matrix_fwht64_host(&lut, hrow.data(), 1u, (uint32_t)K, seed,
                hcodes.data() + (size_t)m * (K / 8), hscales.data() + (size_t)m * (K / 64));
        }
        __half *dx = nullptr, *dxr = nullptr, *dy = nullptr, *ds = nullptr;
        uint16_t *dc = nullptr;
        e8_check(cudaMalloc(&dx, K * sizeof(__half)), "lm dx");
        e8_check(cudaMalloc(&dxr, K * sizeof(__half)), "lm dxr");
        e8_check(cudaMalloc(&dc, (nW / 8u) * sizeof(uint16_t)), "lm dc");
        e8_check(cudaMalloc(&ds, (nW / 64u) * sizeof(__half)), "lm ds");
        e8_check(cudaMalloc(&dy, M * sizeof(__half)), "lm dy");
        e8_check(cudaMemcpy(dx, hx.data(), K * sizeof(__half), cudaMemcpyHostToDevice), "lm h2d x");
        e8_check(cudaMemcpy(dc, hcodes.data(), (nW / 8u) * sizeof(uint16_t), cudaMemcpyHostToDevice), "lm h2d c");
        e8_check(cudaMemcpy(ds, hscales.data(), (nW / 64u) * sizeof(__half), cudaMemcpyHostToDevice), "lm h2d s");
        float h8_us = e8_time_us([&]() {
            xeno_cuda_h8_fwht64_f16(dx, nullptr, dxr, K, seed, stream);
            xeno_cuda_q2_h8_gemv_f16(dxr, dc, ds, nullptr, dy, M, K, stream);
        }, 10, 50, stream);
        e8_check(cudaMemcpy(hy.data(), dy, M * sizeof(__half), cudaMemcpyDeviceToHost), "lm d2h");
        for (int m = 0; m < M; ++m) y_gpu[m] = __half2float(hy[m]);
        double eff_gbs = ((double)nW * 2.0 / 1e9) / ((double)h8_us * 1e-6);
        printf("  \"q2_h8_lmhead_151936x896\": {\"M\": %d, \"K\": %d, \"h8_us\": %.3f, \"eff_fp16_bw_gbs\": %.2f, \"h8_cos\": %.6f},\n",
               M, K, h8_us, eff_gbs, e8_cos_f32(y_ref.data(), y_gpu.data(), M));
        cudaFree(dx); cudaFree(dxr); cudaFree(dc); cudaFree(ds); cudaFree(dy);
    }

    /* 4. Fused Q2-H8-FWHT64 SwiGLU 4864x896 */
    {
        const int M = 4864, K = 896;
        size_t nW = (size_t)M * (size_t)K;
        std::vector<float> hWg(nW), hWu(nW), hx_f(K), y_ref(M), y_gpu(M);
        std::vector<__half> hx(K), hWg16(nW), hWu16(nW), hy(M);
        std::vector<uint16_t> hgc(nW / 8u), hgs(nW / 64u), huc(nW / 8u), hus(nW / 64u);
        for (int j = 0; j < K; ++j) {
            hx_f[j] = e8_gauss();
            hx[j] = __float2half(hx_f[j]);
            hx_f[j] = __half2float(hx[j]);
        }
        for (size_t i = 0; i < nW; ++i) {
            hWg[i] = e8_gauss(); hWg16[i] = __float2half(hWg[i]);
            hWu[i] = e8_gauss(); hWu16[i] = __float2half(hWu[i]);
        }
        for (int m = 0; m < M; ++m) {
            double ag = 0.0, au = 0.0;
            for (int j = 0; j < K; ++j) {
                double xv = (double)hx_f[j];
                ag += (double)hWg[(size_t)m * K + j] * xv;
                au += (double)hWu[(size_t)m * K + j] * xv;
            }
            float sg = (float)(ag / (1.0 + exp(-ag)));
            y_ref[m] = sg * (float)au;
        }
        xeno_h8_pack_matrix_fwht64_host(&lut, hWg.data(), (uint32_t)M, (uint32_t)K, seed, hgc.data(), hgs.data());
        xeno_h8_pack_matrix_fwht64_host(&lut, hWu.data(), (uint32_t)M, (uint32_t)K, seed, huc.data(), hus.data());

        __half *dx = nullptr, *dxr = nullptr, *dWg16 = nullptr, *dWu16 = nullptr, *dy = nullptr, *dgs = nullptr, *dus = nullptr;
        uint16_t *dgc = nullptr, *duc = nullptr;
        e8_check(cudaMalloc(&dx, K * sizeof(__half)), "sw dx");
        e8_check(cudaMalloc(&dxr, K * sizeof(__half)), "sw dxr");
        e8_check(cudaMalloc(&dWg16, nW * sizeof(__half)), "sw dWg16");
        e8_check(cudaMalloc(&dWu16, nW * sizeof(__half)), "sw dWu16");
        e8_check(cudaMalloc(&dgc, (nW / 8u) * sizeof(uint16_t)), "sw dgc");
        e8_check(cudaMalloc(&dgs, (nW / 64u) * sizeof(__half)), "sw dgs");
        e8_check(cudaMalloc(&duc, (nW / 8u) * sizeof(uint16_t)), "sw duc");
        e8_check(cudaMalloc(&dus, (nW / 64u) * sizeof(__half)), "sw dus");
        e8_check(cudaMalloc(&dy, M * sizeof(__half)), "sw dy");
        e8_check(cudaMemcpy(dx, hx.data(), K * sizeof(__half), cudaMemcpyHostToDevice), "sw h2d x");
        e8_check(cudaMemcpy(dWg16, hWg16.data(), nW * sizeof(__half), cudaMemcpyHostToDevice), "sw h2d Wg");
        e8_check(cudaMemcpy(dWu16, hWu16.data(), nW * sizeof(__half), cudaMemcpyHostToDevice), "sw h2d Wu");
        e8_check(cudaMemcpy(dgc, hgc.data(), (nW / 8u) * sizeof(uint16_t), cudaMemcpyHostToDevice), "sw h2d gc");
        e8_check(cudaMemcpy(dgs, hgs.data(), (nW / 64u) * sizeof(__half), cudaMemcpyHostToDevice), "sw h2d gs");
        e8_check(cudaMemcpy(duc, huc.data(), (nW / 8u) * sizeof(uint16_t), cudaMemcpyHostToDevice), "sw h2d uc");
        e8_check(cudaMemcpy(dus, hus.data(), (nW / 64u) * sizeof(__half), cudaMemcpyHostToDevice), "sw h2d us");

        int blocks = (M + 3) / 4;
        float dense_us = e8_time_us([&]() {
            e8_dense_swiglu_f16_kernel<<<blocks, 128u, 0, stream>>>(dx, dWg16, dWu16, dy, M, K);
        }, 10, 100, stream);
        float h8_us = e8_time_us([&]() {
            xeno_cuda_h8_fwht64_f16(dx, nullptr, dxr, K, seed, stream);
            xeno_cuda_q2_h8_swiglu_gemv_f16(dxr, dgc, dgs, duc, dus, dy, M, K, stream);
        }, 10, 100, stream);
        e8_check(cudaMemcpy(hy.data(), dy, M * sizeof(__half), cudaMemcpyDeviceToHost), "sw d2h");
        for (int m = 0; m < M; ++m) y_gpu[m] = __half2float(hy[m]);
        double eff_gbs = ((double)nW * 4.0 / 1e9) / ((double)h8_us * 1e-6);
        printf("  \"q2_h8_swiglu_4864x896\": {\"M\": %d, \"K\": %d, \"dense_us\": %.3f, \"h8_us\": %.3f, \"speedup_x\": %.4f, \"eff_fp16_bw_gbs\": %.2f, \"h8_cos\": %.6f}\n",
               M, K, dense_us, h8_us, dense_us / (h8_us + 1e-6f), eff_gbs, e8_cos_f32(y_ref.data(), y_gpu.data(), M));
        cudaFree(dx); cudaFree(dxr); cudaFree(dWg16); cudaFree(dWu16);
        cudaFree(dgc); cudaFree(dgs); cudaFree(duc); cudaFree(dus); cudaFree(dy);
    }

    printf("}\n");
    cudaStreamDestroy(stream);
    if (g_d_h8_lut != nullptr) {
        cudaFree(g_d_h8_lut);
        g_d_h8_lut = nullptr;
    }
    return 0;
}

#endif /* XENO_E8_CUDA_MAIN */
