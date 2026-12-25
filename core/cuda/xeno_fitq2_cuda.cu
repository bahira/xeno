/*
 * xeno_fitq2_cuda.cu — FITQ 2.0 zero-LUT CUDA decoders, block-128 A8 quantizer,
 *                      and fused input_major __dp4a GEMV for DGX Spark (GB10 sm_121) & sm_75+.
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Hard GB10 rule (verified in recipes/dgx-spark/RESULTS_DGX_SPARK_GB10.md):
 *   - NEVER use cudaHostRegisterMapped (0.16 GB/s uncached collapse on GB10).
 *   - NEVER rely on cudaHostRegisterReadOnly (unsupported on GB10).
 *   - ALWAYS use bounded cudaMalloc staging (zero_copy = 0, default <= 2 GiB).
 *
 * Build shared library on DGX Spark (GB10 sm_121):
 *   nvcc -O3 -arch=sm_121 -Xcompiler -fPIC -shared -Icore -Icore/cuda \
 *     core/cuda/xeno_fitq2_cuda.cu -o recipes/fitq2-dgx-spark/build/libxeno_fitq2_cuda.so
 *
 * Build standalone self-test & benchmark binary:
 *   nvcc -O3 -arch=sm_121 -DXENO_FITQ2_CUDA_MAIN -Icore -Icore/cuda \
 *     core/cuda/xeno_fitq2_cuda.cu -lm -o recipes/fitq2-dgx-spark/build/bench_fitq2_cuda
 */
#include "xeno_fitq2_cuda.h"
#include "xeno_fitq2_cuda_math.cuh"

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define XENO_FITQ2_DEFAULT_STAGING ((size_t)2ULL * 1024ULL * 1024ULL * 1024ULL)

static inline int eff_a8_block_host(int K, int a8_block_size) {
    if (K <= 0) return 0;
    if (a8_block_size <= 0) return K;
    int lowbit = K & -K;
    return (a8_block_size < lowbit) ? a8_block_size : lowbit;
}

static inline size_t norm_staging(size_t max_staging_bytes) {
    return (max_staging_bytes == 0) ? XENO_FITQ2_DEFAULT_STAGING : max_staging_bytes;
}

#define FQ2_CU_CHECK(call, rc_val)                                                   \
    do {                                                                             \
        cudaError_t _err = (call);                                                   \
        if (_err != cudaSuccess) {                                                   \
            fprintf(stderr, "CUDA error at %s:%d: %s\n",                             \
                    __FILE__, __LINE__, cudaGetErrorString(_err));                   \
            return (rc_val);                                                         \
        }                                                                            \
    } while (0)

/* =========================================================================
 * 1. Device Kernels (zero LUTs, minimal SMEM, zero bank conflicts)
 * ========================================================================= */

/* 128 threads/CTA = 4 warps = 4 tiles/CTA (768 B SMEM). */
__global__ void k_fitq2_decode_tiles(
    int mode_id, int V, int L, int kS_c, int f_bits, int sc, int delta, int W, int W_c,
    const uint32_t *__restrict__ d_streams,
    int n_tiles,
    uint32_t *__restrict__ d_out_u32
) {
    __shared__ uint32_t s_w[4][48];
    const int wid = threadIdx.x >> 5;   /* 0..3 tile within CTA */
    const int lane = threadIdx.x & 31;   /* 0..31 within warp */
    const int tile_idx = blockIdx.x * 4 + wid;
    if (tile_idx >= n_tiles) return;

    const uint32_t *src = d_streams + (size_t)tile_idx * (size_t)W;
    for (int i = lane; i < W; i += 32) {
        s_w[wid][i] = src[i];
    }
    __syncwarp();

    const int n_steps = 256 / V;
    const int n_quads = V / 4;
    const uint32_t *wf = s_w[wid] + W_c;
    uint32_t *dst = d_out_u32 + (size_t)tile_idx * 64u;

    for (int t = lane; t < n_steps; t += 32) {
        uint32_t st = fitq2_dev_win_u32(s_w[wid], W_c, t, kS_c, L);
        uint32_t fv = (f_bits > 0) ? fitq2_dev_fine_word(wf, t, f_bits) : 0u;
        uint32_t quads[4] = {0u, 0u, 0u, 0u};
        fitq2_dev_eval_step_u32(mode_id, sc, delta, f_bits, st, t & 3, fv, quads);
        for (int q = 0; q < n_quads; q++) {
            dst[t * n_quads + q] = quads[q];
        }
    }
}

/* Grid (n_blocks, M), blockDim.x = 32. Normative FP32 ties-to-even + 1e-8f floor. */
__global__ void k_fitq2_quantize_a8(
    const float *__restrict__ d_x,
    int K,
    int b_a8,
    int n_blocks,
    int8_t *__restrict__ d_xq,
    float *__restrict__ d_xscale,
    int32_t *__restrict__ d_xsum
) {
    const int b = blockIdx.x;
    const int m = blockIdx.y;
    const int lane = threadIdx.x;
    const float *xb = d_x + (size_t)m * (size_t)K + (size_t)b * (size_t)b_a8;
    int8_t *ab = d_xq + (size_t)m * (size_t)K + (size_t)b * (size_t)b_a8;

    float amax = 0.0f;
    for (int i = lane; i < b_a8; i += 32) {
        float v = fabsf(xb[i]);
        if (v > amax) amax = v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        float other = __shfl_xor_sync(0xFFFFFFFFu, amax, off);
        if (other > amax) amax = other;
    }
    if (amax < 1e-8f) amax = 1e-8f;
    float s_inv = 127.0f / amax;
    if (lane == 0) {
        d_xscale[(size_t)m * (size_t)n_blocks + (size_t)b] = amax / 127.0f;
    }

    int32_t sm = 0;
    for (int i = lane; i < b_a8; i += 32) {
        int qi = __float2int_rn(xb[i] * s_inv);
        if (qi < -127) qi = -127;
        if (qi > 127) qi = 127;
        ab[i] = (int8_t)qi;
        sm += qi;
    }
    for (int off = 16; off > 0; off >>= 1) {
        sm += __shfl_xor_sync(0xFFFFFFFFu, sm, off);
    }
    if (lane == 0 && d_xsum != NULL) {
        d_xsum[(size_t)m * (size_t)n_blocks + (size_t)b] = sm;
    }
}

/*
 * Fused input_major [K/16, N_strip/16, W] decode + __dp4a GEMV.
 * Grid (N_strip/16, M), blockDim.x = 64 (16 rows x 4 u32 quads/row).
 * SMEM = 48*4 + 64*4 = 448 B.
 */
__global__ void k_fitq2_linear_a8_dp4a(
    int mode_id, int V, int L, int kS_c, int f_bits, int sc, int delta, int W, int W_c,
    float centre, int use_xor,
    const uint32_t *__restrict__ d_streams_strip,
    float unit,
    const float *__restrict__ d_s_row_strip,
    const int *__restrict__ d_xq4,
    const float *__restrict__ d_xscale,
    const int32_t *__restrict__ d_xsum,
    int K, int N_strip, int b_a8, int n_blocks,
    float *__restrict__ d_y_strip,
    int32_t *__restrict__ d_dot_u8_strip
) {
    __shared__ uint32_t s_w[48];
    __shared__ uint32_t s_tile32[64];

    const int ti = blockIdx.x; /* 0 .. N_strip/16 - 1 */
    const int m = blockIdx.y;
    const int tid = threadIdx.x; /* 0..63 */
    const int r = tid >> 2;      /* 0..15 row inside 16x16 tile */
    const int q4 = tid & 3;      /* 0..3 packed 4-byte quad inside row */
    const int n_ti = N_strip >> 4;
    const int tiles_per_blk = b_a8 >> 4;
    const int n_steps = 256 / V;
    const int n_quads = V / 4;
    const int K4 = K >> 2;

    const int *x4 = d_xq4 + (size_t)m * (size_t)K4;
    const float *scm = d_xscale + (size_t)m * (size_t)n_blocks;
    const int32_t *xsm = d_xsum ? (d_xsum + (size_t)m * (size_t)n_blocks) : NULL;

    double weighted_acc = 0.0;
    double weighted_sum_a = 0.0;

    for (int b = 0; b < n_blocks; b++) {
        int part_dot = 0;
        const int tj0 = b * tiles_per_blk;

        for (int lt = 0; lt < tiles_per_blk; lt++) {
            const int tj = tj0 + lt;
            const uint32_t *src = d_streams_strip + ((size_t)tj * (size_t)n_ti + (size_t)ti) * (size_t)W;
            if (tid < W) {
                s_w[tid] = src[tid];
            }
            __syncthreads();

            if (tid < n_steps) {
                const uint32_t *wf = s_w + W_c;
                uint32_t st = fitq2_dev_win_u32(s_w, W_c, tid, kS_c, L);
                uint32_t fv = (f_bits > 0) ? fitq2_dev_fine_word(wf, tid, f_bits) : 0u;
                uint32_t quads[4] = {0u, 0u, 0u, 0u};
                fitq2_dev_eval_step_u32(mode_id, sc, delta, f_bits, st, tid & 3, fv, quads);
                for (int q = 0; q < n_quads; q++) {
                    s_tile32[tid * n_quads + q] = quads[q];
                }
            }
            __syncthreads();

            uint32_t w4 = s_tile32[tid];
            if (use_xor) w4 ^= 0x80808080u;
            int a4 = x4[(tj << 2) + q4];
            part_dot = fitq2_dp4a((int)w4, a4, part_dot);
            __syncthreads();
        }

        /* 4-lane horizontal reduction inside warp (rows 0..7 in warp 0, 8..15 in warp 1). */
        part_dot += __shfl_down_sync(0xFFFFFFFFu, part_dot, 2);
        part_dot += __shfl_down_sync(0xFFFFFFFFu, part_dot, 1);

        if (q4 == 0) {
            int32_t sa = 0;
            if (xsm != NULL) {
                sa = xsm[b];
            } else {
                const int8_t *xb = (const int8_t *)x4 + (size_t)b * (size_t)b_a8;
                for (int i = 0; i < b_a8; i++) sa += (int32_t)xb[i];
            }
            double sc_b = (double)scm[b];
            weighted_sum_a += (double)sa * sc_b;
            weighted_acc += (double)part_dot * sc_b;
            if (d_dot_u8_strip != NULL) {
                int row = (ti << 4) + r;
                d_dot_u8_strip[((size_t)m * (size_t)N_strip + (size_t)row) * (size_t)n_blocks + (size_t)b] =
                    use_xor ? (part_dot + 128 * sa) : part_dot;
            }
        }
    }

    if (q4 == 0) {
        int row = (ti << 4) + r;
        double eff_centre = use_xor ? ((double)centre - 128.0) : (double)centre;
        double val = (double)d_s_row_strip[row] * (double)unit *
                     (weighted_acc - eff_centre * weighted_sum_a);
        d_y_strip[(size_t)m * (size_t)N_strip + (size_t)row] = (float)val;
    }
}

/* Direct __dp4a GEMV for plain8 [N_strip, K] uint8 weights (q = u8 - 128). */
__global__ void k_fitq2_plain8_linear_a8_dp4a(
    const uint32_t *__restrict__ d_u8_4,
    const float *__restrict__ d_s_row_strip,
    const int *__restrict__ d_xq4,
    const float *__restrict__ d_xscale,
    int K, int N_strip, int b_a8, int n_blocks,
    float *__restrict__ d_y_strip
) {
    const int ti = blockIdx.x;
    const int m = blockIdx.y;
    const int tid = threadIdx.x; /* 0..63 */
    const int r = tid >> 2;
    const int q4 = tid & 3;
    const int row = (ti << 4) + r;
    const int K4 = K >> 2;
    const int b4 = b_a8 >> 2;
    const uint32_t *wr4 = d_u8_4 + (size_t)row * (size_t)K4;
    const int *x4 = d_xq4 + (size_t)m * (size_t)K4;
    const float *scm = d_xscale + (size_t)m * (size_t)n_blocks;

    double acc = 0.0;
    for (int b = 0; b < n_blocks; b++) {
        int part = 0;
        int col0 = b * b4;
        for (int c4 = q4; c4 < b4; c4 += 4) {
            uint32_t w4 = wr4[col0 + c4] ^ 0x80808080u;
            int a4 = x4[col0 + c4];
            part = fitq2_dp4a((int)w4, a4, part);
        }
        part += __shfl_down_sync(0xFFFFFFFFu, part, 2);
        part += __shfl_down_sync(0xFFFFFFFFu, part, 1);
        if (q4 == 0) acc += (double)part * (double)scm[b];
    }
    if (q4 == 0) {
        d_y_strip[(size_t)m * (size_t)N_strip + (size_t)row] = (float)((double)d_s_row_strip[row] * acc);
    }
}

/* =========================================================================
 * 2. C ABI Host Wrappers (bounded cudaMalloc staging, zero_copy = 0)
 * ========================================================================= */

extern "C" int xeno_fitq2_cuda_device_info(int device_id, xeno_fitq2_gpu_info *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    int count = 0;
    FQ2_CU_CHECK(cudaGetDeviceCount(&count), -2);
    if (device_id < 0 || device_id >= count) return -3;
    FQ2_CU_CHECK(cudaSetDevice(device_id), -4);
    cudaDeviceProp prop;
    FQ2_CU_CHECK(cudaGetDeviceProperties(&prop, device_id), -5);
    size_t free_b = 0, total_b = 0;
    FQ2_CU_CHECK(cudaMemGetInfo(&free_b, &total_b), -6);
    snprintf(out->name, sizeof(out->name), "%s", prop.name);
    out->cc_major = prop.major;
    out->cc_minor = prop.minor;
    out->is_integrated = prop.integrated;
    out->total_mem_bytes = (uint64_t)total_b;
    out->free_mem_bytes = (uint64_t)free_b;
    out->sm_count = prop.multiProcessorCount;
    out->l2_cache_bytes = prop.l2CacheSize;
    return 0;
}

extern "C" int xeno_fitq2_cuda_decode_tiles(
    const char *code_name,
    const uint32_t *h_streams,
    int n_tiles,
    uint8_t *h_out_q,
    size_t max_staging_bytes,
    double *out_kernel_ms
) {
    int ci = fitq2_dev_code_index(code_name);
    if (ci < 0 || !h_streams || !h_out_q || n_tiles < 0) return -1;
    if (n_tiles == 0) {
        if (out_kernel_ms) *out_kernel_ms = 0.0;
        return 0;
    }
    const fitq2_dev_code_params *p = &FITQ2_DEV_CODES[ci];
    size_t staging = norm_staging(max_staging_bytes);
    size_t bytes_per_tile = (size_t)p->W * 4u + 256u;
    int chunk_tiles = (int)(staging / bytes_per_tile);
    if (chunk_tiles < 1) chunk_tiles = 1;
    if (chunk_tiles > n_tiles) chunk_tiles = n_tiles;

    uint32_t *d_in = NULL;
    uint32_t *d_out = NULL;
    FQ2_CU_CHECK(cudaMalloc(&d_in, (size_t)chunk_tiles * (size_t)p->W * 4u), -2);
    if (cudaMalloc(&d_out, (size_t)chunk_tiles * 256u) != cudaSuccess) {
        cudaFree(d_in);
        return -2;
    }
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    double total_ms = 0.0;
    int rc = 0;

    for (int off = 0; off < n_tiles; off += chunk_tiles) {
        int cur = (n_tiles - off < chunk_tiles) ? (n_tiles - off) : chunk_tiles;
        size_t in_bytes = (size_t)cur * (size_t)p->W * 4u;
        size_t out_bytes = (size_t)cur * 256u;
        if (cudaMemcpy(d_in, h_streams + (size_t)off * (size_t)p->W, in_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            rc = -3;
            break;
        }
        int grid = (cur + 3) / 4;
        cudaEventRecord(ev0);
        k_fitq2_decode_tiles<<<grid, 128>>>(
            p->mode_id, p->V, p->L, p->kS_c, p->f_bits, p->sc, p->delta, p->W, p->W_c,
            d_in, cur, d_out
        );
        cudaEventRecord(ev1);
        if (cudaEventSynchronize(ev1) != cudaSuccess || cudaGetLastError() != cudaSuccess) {
            rc = -4;
            break;
        }
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        total_ms += (double)ms;
        if (cudaMemcpy(h_out_q + (size_t)off * 256u, d_out, out_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
            rc = -5;
            break;
        }
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_out);
    cudaFree(d_in);
    if (out_kernel_ms) *out_kernel_ms = total_ms;
    return rc;
}

extern "C" int xeno_fitq2_cuda_quantize_a8(
    const float *h_x,
    int M, int K, int block_size,
    int8_t *h_xq, float *h_xscale, int32_t *h_xsum,
    double *out_kernel_ms
) {
    if (!h_x || !h_xq || !h_xscale || M <= 0 || K <= 0) return -1;
    int b_a8 = eff_a8_block_host(K, block_size);
    if (b_a8 <= 0) return -1;
    int n_blk = K / b_a8;

    float *d_x = NULL, *d_sc = NULL;
    int8_t *d_xq = NULL;
    int32_t *d_sm = NULL;
    size_t x_bytes = (size_t)M * (size_t)K * sizeof(float);
    size_t q_bytes = (size_t)M * (size_t)K;
    size_t s_bytes = (size_t)M * (size_t)n_blk * sizeof(float);
    size_t sm_bytes = (size_t)M * (size_t)n_blk * sizeof(int32_t);

    FQ2_CU_CHECK(cudaMalloc(&d_x, x_bytes), -2);
    FQ2_CU_CHECK(cudaMalloc(&d_xq, q_bytes), -2);
    FQ2_CU_CHECK(cudaMalloc(&d_sc, s_bytes), -2);
    if (h_xsum) FQ2_CU_CHECK(cudaMalloc(&d_sm, sm_bytes), -2);

    FQ2_CU_CHECK(cudaMemcpy(d_x, h_x, x_bytes, cudaMemcpyHostToDevice), -3);
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    dim3 grid(n_blk, M);
    cudaEventRecord(ev0);
    k_fitq2_quantize_a8<<<grid, 32>>>(d_x, K, b_a8, n_blk, d_xq, d_sc, d_sm);
    cudaEventRecord(ev1);
    int rc = 0;
    if (cudaEventSynchronize(ev1) != cudaSuccess || cudaGetLastError() != cudaSuccess) rc = -4;
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    if (rc == 0) {
        if (cudaMemcpy(h_xq, d_xq, q_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(h_xscale, d_sc, s_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
            (h_xsum && cudaMemcpy(h_xsum, d_sm, sm_bytes, cudaMemcpyDeviceToHost) != cudaSuccess)) {
            rc = -5;
        }
    }
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_sm);
    cudaFree(d_sc);
    cudaFree(d_xq);
    cudaFree(d_x);
    if (out_kernel_ms) *out_kernel_ms = (double)ms;
    return rc;
}

extern "C" int xeno_fitq2_cuda_linear_a8(
    const char *code_name,
    const uint32_t *h_streams_in_major,
    float unit,
    const float *h_s_row,
    const int8_t *h_xq,
    const float *h_xscale,
    const int32_t *h_xsum,
    int M, int K, int N, int block_size,
    float *h_y_rot,
    int32_t *h_dot_u8_opt,
    size_t max_staging_bytes,
    double *out_kernel_ms
) {
    int ci = fitq2_dev_code_index(code_name);
    if (ci < 0 || !h_streams_in_major || !h_s_row || !h_xq || !h_xscale || !h_y_rot) return -1;
    if (M <= 0 || K <= 0 || N <= 0 || (K & 15) || (N & 15)) return -1;
    int b_a8 = eff_a8_block_host(K, block_size);
    if (b_a8 <= 0 || (b_a8 & 15)) return -1;

    const fitq2_dev_code_params *p = &FITQ2_DEV_CODES[ci];
    const int n_blocks = K / b_a8;
    const int n_ti_total = N >> 4;
    const int n_tj = K >> 4;
    const size_t staging = norm_staging(max_staging_bytes);

    size_t xq_bytes = (size_t)M * (size_t)K;
    size_t xsc_bytes = (size_t)M * (size_t)n_blocks * sizeof(float);
    size_t xsm_bytes = (size_t)M * (size_t)n_blocks * sizeof(int32_t);
    size_t fixed_bytes = xq_bytes + xsc_bytes + (h_xsum ? xsm_bytes : 0u);
    size_t rem_bytes = (staging > fixed_bytes) ? (staging - fixed_bytes) : ((size_t)64ULL * 1024ULL * 1024ULL);
    size_t bytes_per_ti = (size_t)n_tj * (size_t)p->W * 4u + 16u * sizeof(float) +
                          (size_t)M * 16u * sizeof(float) +
                          (h_dot_u8_opt ? (size_t)M * 16u * (size_t)n_blocks * sizeof(int32_t) : 0u);
    int strip_ti = (int)(rem_bytes / bytes_per_ti);
    if (strip_ti < 1) strip_ti = 1;
    if (strip_ti > n_ti_total) strip_ti = n_ti_total;

    int8_t *d_xq = NULL;
    float *d_xsc = NULL, *d_s_row = NULL, *d_y = NULL;
    int32_t *d_xsm = NULL, *d_dot = NULL;
    uint32_t *d_st = NULL;
    uint32_t *h_strip = NULL;
    float *h_y_tmp = NULL;
    int32_t *h_dot_tmp = NULL;

    FQ2_CU_CHECK(cudaMalloc(&d_xq, xq_bytes), -2);
    FQ2_CU_CHECK(cudaMalloc(&d_xsc, xsc_bytes), -2);
    if (h_xsum) FQ2_CU_CHECK(cudaMalloc(&d_xsm, xsm_bytes), -2);
    FQ2_CU_CHECK(cudaMalloc(&d_st, (size_t)n_tj * (size_t)strip_ti * (size_t)p->W * 4u), -2);
    FQ2_CU_CHECK(cudaMalloc(&d_s_row, (size_t)strip_ti * 16u * sizeof(float)), -2);
    FQ2_CU_CHECK(cudaMalloc(&d_y, (size_t)M * (size_t)strip_ti * 16u * sizeof(float)), -2);
    if (h_dot_u8_opt) {
        FQ2_CU_CHECK(cudaMalloc(&d_dot, (size_t)M * (size_t)strip_ti * 16u * (size_t)n_blocks * sizeof(int32_t)), -2);
    }

    FQ2_CU_CHECK(cudaMemcpy(d_xq, h_xq, xq_bytes, cudaMemcpyHostToDevice), -3);
    FQ2_CU_CHECK(cudaMemcpy(d_xsc, h_xscale, xsc_bytes, cudaMemcpyHostToDevice), -3);
    if (h_xsum) FQ2_CU_CHECK(cudaMemcpy(d_xsm, h_xsum, xsm_bytes, cudaMemcpyHostToDevice), -3);

    int need_repack = (strip_ti < n_ti_total);
    if (need_repack) {
        h_strip = (uint32_t *)malloc((size_t)n_tj * (size_t)strip_ti * (size_t)p->W * 4u);
        h_y_tmp = (float *)malloc((size_t)M * (size_t)strip_ti * 16u * sizeof(float));
        if (h_dot_u8_opt) {
            h_dot_tmp = (int32_t *)malloc((size_t)M * (size_t)strip_ti * 16u * (size_t)n_blocks * sizeof(int32_t));
        }
    }

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    double total_ms = 0.0;
    int rc = 0;

    for (int ti0 = 0; ti0 < n_ti_total; ti0 += strip_ti) {
        int cur_ti = (n_ti_total - ti0 < strip_ti) ? (n_ti_total - ti0) : strip_ti;
        int cur_N = cur_ti << 4;
        const uint32_t *src_st = h_streams_in_major;
        if (need_repack) {
            for (int tj = 0; tj < n_tj; tj++) {
                memcpy(
                    h_strip + (size_t)tj * (size_t)cur_ti * (size_t)p->W,
                    h_streams_in_major + ((size_t)tj * (size_t)n_ti_total + (size_t)ti0) * (size_t)p->W,
                    (size_t)cur_ti * (size_t)p->W * 4u
                );
            }
            src_st = h_strip;
        }
        if (cudaMemcpy(d_st, src_st, (size_t)n_tj * (size_t)cur_ti * (size_t)p->W * 4u, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_s_row, h_s_row + (size_t)(ti0 << 4), (size_t)cur_N * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            rc = -3;
            break;
        }

        dim3 grid(cur_ti, M);
        cudaEventRecord(ev0);
        k_fitq2_linear_a8_dp4a<<<grid, 64>>>(
            p->mode_id, p->V, p->L, p->kS_c, p->f_bits, p->sc, p->delta, p->W, p->W_c,
            p->centre, p->needs_xor,
            d_st, unit, d_s_row, (const int *)d_xq, d_xsc, d_xsm,
            K, cur_N, b_a8, n_blocks, d_y, d_dot
        );
        cudaEventRecord(ev1);
        if (cudaEventSynchronize(ev1) != cudaSuccess || cudaGetLastError() != cudaSuccess) {
            rc = -4;
            break;
        }
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        total_ms += (double)ms;

        if (!need_repack) {
            if (cudaMemcpy(h_y_rot, d_y, (size_t)M * (size_t)cur_N * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                rc = -5; break;
            }
            if (h_dot_u8_opt &&
                cudaMemcpy(h_dot_u8_opt, d_dot, (size_t)M * (size_t)cur_N * (size_t)n_blocks * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
                rc = -5; break;
            }
        } else {
            if (cudaMemcpy(h_y_tmp, d_y, (size_t)M * (size_t)cur_N * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                rc = -5; break;
            }
            for (int m = 0; m < M; m++) {
                memcpy(h_y_rot + (size_t)m * (size_t)N + (size_t)(ti0 << 4),
                       h_y_tmp + (size_t)m * (size_t)cur_N,
                       (size_t)cur_N * sizeof(float));
            }
            if (h_dot_u8_opt) {
                if (cudaMemcpy(h_dot_tmp, d_dot, (size_t)M * (size_t)cur_N * (size_t)n_blocks * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
                    rc = -5; break;
                }
                for (int m = 0; m < M; m++) {
                    memcpy(h_dot_u8_opt + ((size_t)m * (size_t)N + (size_t)(ti0 << 4)) * (size_t)n_blocks,
                           h_dot_tmp + (size_t)m * (size_t)cur_N * (size_t)n_blocks,
                           (size_t)cur_N * (size_t)n_blocks * sizeof(int32_t));
                }
            }
        }
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    free(h_strip); free(h_y_tmp); free(h_dot_tmp);
    cudaFree(d_dot); cudaFree(d_y); cudaFree(d_s_row); cudaFree(d_st);
    cudaFree(d_xsm); cudaFree(d_xsc); cudaFree(d_xq);
    if (out_kernel_ms) *out_kernel_ms = total_ms;
    return rc;
}

extern "C" int xeno_fitq2_cuda_plain8_linear_a8(
    const uint8_t *h_u8,
    const float *h_s_row,
    const int8_t *h_xq,
    const float *h_xscale,
    int M, int K, int N, int block_size,
    float *h_y_rot,
    size_t max_staging_bytes,
    double *out_kernel_ms
) {
    if (!h_u8 || !h_s_row || !h_xq || !h_xscale || !h_y_rot) return -1;
    if (M <= 0 || K <= 0 || N <= 0 || (K & 15) || (N & 15)) return -1;
    int b_a8 = eff_a8_block_host(K, block_size);
    if (b_a8 <= 0 || (b_a8 & 3)) return -1;

    const int n_blocks = K / b_a8;
    const int n_ti_total = N >> 4;
    const size_t staging = norm_staging(max_staging_bytes);
    size_t xq_bytes = (size_t)M * (size_t)K;
    size_t xsc_bytes = (size_t)M * (size_t)n_blocks * sizeof(float);
    size_t rem_bytes = (staging > xq_bytes + xsc_bytes) ? (staging - xq_bytes - xsc_bytes) : ((size_t)64ULL * 1024ULL * 1024ULL);
    size_t bytes_per_ti = (size_t)16u * (size_t)K + 16u * sizeof(float) + (size_t)M * 16u * sizeof(float);
    int strip_ti = (int)(rem_bytes / bytes_per_ti);
    if (strip_ti < 1) strip_ti = 1;
    if (strip_ti > n_ti_total) strip_ti = n_ti_total;

    int8_t *d_xq = NULL;
    uint8_t *d_u8 = NULL;
    float *d_xsc = NULL, *d_s_row = NULL, *d_y = NULL;
    float *h_y_tmp = (strip_ti < n_ti_total) ? (float *)malloc((size_t)M * (size_t)strip_ti * 16u * sizeof(float)) : NULL;

    FQ2_CU_CHECK(cudaMalloc(&d_xq, xq_bytes), -2);
    FQ2_CU_CHECK(cudaMalloc(&d_xsc, xsc_bytes), -2);
    FQ2_CU_CHECK(cudaMalloc(&d_u8, (size_t)strip_ti * 16u * (size_t)K), -2);
    FQ2_CU_CHECK(cudaMalloc(&d_s_row, (size_t)strip_ti * 16u * sizeof(float)), -2);
    FQ2_CU_CHECK(cudaMalloc(&d_y, (size_t)M * (size_t)strip_ti * 16u * sizeof(float)), -2);

    FQ2_CU_CHECK(cudaMemcpy(d_xq, h_xq, xq_bytes, cudaMemcpyHostToDevice), -3);
    FQ2_CU_CHECK(cudaMemcpy(d_xsc, h_xscale, xsc_bytes, cudaMemcpyHostToDevice), -3);

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    double total_ms = 0.0;
    int rc = 0;

    for (int ti0 = 0; ti0 < n_ti_total; ti0 += strip_ti) {
        int cur_ti = (n_ti_total - ti0 < strip_ti) ? (n_ti_total - ti0) : strip_ti;
        int cur_N = cur_ti << 4;
        if (cudaMemcpy(d_u8, h_u8 + (size_t)(ti0 << 4) * (size_t)K, (size_t)cur_N * (size_t)K, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_s_row, h_s_row + (size_t)(ti0 << 4), (size_t)cur_N * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            rc = -3; break;
        }
        dim3 grid(cur_ti, M);
        cudaEventRecord(ev0);
        k_fitq2_plain8_linear_a8_dp4a<<<grid, 64>>>(
            (const uint32_t *)d_u8, d_s_row, (const int *)d_xq, d_xsc,
            K, cur_N, b_a8, n_blocks, d_y
        );
        cudaEventRecord(ev1);
        if (cudaEventSynchronize(ev1) != cudaSuccess || cudaGetLastError() != cudaSuccess) {
            rc = -4; break;
        }
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        total_ms += (double)ms;

        if (!h_y_tmp) {
            if (cudaMemcpy(h_y_rot, d_y, (size_t)M * (size_t)cur_N * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                rc = -5; break;
            }
        } else {
            if (cudaMemcpy(h_y_tmp, d_y, (size_t)M * (size_t)cur_N * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                rc = -5; break;
            }
            for (int m = 0; m < M; m++) {
                memcpy(h_y_rot + (size_t)m * (size_t)N + (size_t)(ti0 << 4),
                       h_y_tmp + (size_t)m * (size_t)cur_N,
                       (size_t)cur_N * sizeof(float));
            }
        }
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    free(h_y_tmp);
    cudaFree(d_y); cudaFree(d_s_row); cudaFree(d_u8); cudaFree(d_xsc); cudaFree(d_xq);
    if (out_kernel_ms) *out_kernel_ms = total_ms;
    return rc;
}

/* =========================================================================
 * 3. Standalone GB10 / CUDA CLI (--info | --self-test | --bench [--json])
 * ========================================================================= */

#ifdef XENO_FITQ2_CUDA_MAIN
#include "xeno_fitq2.h"

static uint32_t h_xorshift32(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *s = x;
    return x;
}

static void h_clear_pad(const fitq2_code_type *c, uint32_t *w) {
    int n_steps = 256 / c->V;
    int wc = 0, wf = 0;
    fitq2_ring_word_counts(c, n_steps, &wc, &wf);
    int cpad = 32 * wc - n_steps * c->kS_c;
    if (cpad > 0) w[wc - 1] &= ~((1u << cpad) - 1u);
}

static int run_info(void) {
    xeno_fitq2_gpu_info info;
    if (xeno_fitq2_cuda_device_info(0, &info) != 0) return 1;
    printf("gpu_name       : %s\n", info.name);
    printf("compute_cap    : sm_%d%d\n", info.cc_major, info.cc_minor);
    printf("is_integrated  : %d\n", info.is_integrated);
    printf("sm_count       : %d\n", info.sm_count);
    printf("l2_cache_bytes : %d\n", info.l2_cache_bytes);
    printf("total_mem_gib  : %.2f\n", (double)info.total_mem_bytes / (1024.0 * 1024.0 * 1024.0));
    printf("free_mem_gib   : %.2f\n", (double)info.free_mem_bytes / (1024.0 * 1024.0 * 1024.0));
    printf("staging_mode   : zero_copy=0 (bounded cudaMalloc)\n");
    return 0;
}

static int run_self_test(void) {
    uint32_t rng = 0xC0FFEE42u;
    const int n_tiles = 1024;
    uint32_t *st = (uint32_t *)malloc((size_t)n_tiles * 48 * 4);
    uint8_t *q_gpu = (uint8_t *)malloc((size_t)n_tiles * 256);
    uint8_t q_cpu[256];
    int fails = 0;

    printf("=== 1. CUDA vs C99 tile decode (1024 tiles x 15 codes) ===\n");
    for (int ci = 0; ci < XENO_FITQ2_NUM_CODES; ci++) {
        const fitq2_code_type *c = &FITQ2_CODE_TYPES[ci];
        for (int t = 0; t < n_tiles; t++) {
            for (int i = 0; i < c->W; i++) st[(size_t)t * c->W + i] = h_xorshift32(&rng);
            h_clear_pad(c, st + (size_t)t * c->W);
        }
        double ms = 0.0;
        if (xeno_fitq2_cuda_decode_tiles(c->name, st, n_tiles, q_gpu, 0, &ms) != 0) {
            fprintf(stderr, "FAIL decode launch %s\n", c->name);
            fails++;
            continue;
        }
        int bad = 0;
        for (int t = 0; t < n_tiles; t++) {
            fitq2_decode_tile_ref(c, st + (size_t)t * c->W, q_cpu);
            if (memcmp(q_cpu, q_gpu + (size_t)t * 256, 256) != 0) { bad = 1; break; }
        }
        printf("  %-7s %s (%.3f ms)\n", c->name, bad ? "FAIL" : "PASS memcmp=0", ms);
        fails += bad;
    }

    printf("=== 2. CUDA block-128 A8 ties-to-even + 1e-8 floor ===\n");
    float xa[256];
    memset(xa, 0, sizeof(xa));
    xa[0] = 127.0f; xa[1] = 0.5f; xa[2] = 1.5f; xa[3] = 2.5f;
    xa[4] = -0.5f; xa[5] = -1.5f; xa[6] = -2.5f; xa[7] = -127.0f;
    for (int i = 8; i < 128; i++) xa[i] = (float)(sin(i * 1.3) * 37.25);
    int8_t ac[256], ag[256];
    float sc_c[2], sc_g[2];
    int32_t sm_c[2], sm_g[2];
    fitq2_quantize_a8_block128(xa, 256, ac, sc_c, sm_c);
    if (xeno_fitq2_cuda_quantize_a8(xa, 1, 256, 128, ag, sc_g, sm_g, NULL) != 0 ||
        memcmp(ac, ag, 256) != 0 ||
        memcmp(sc_c, sc_g, sizeof(sc_c)) != 0 ||
        memcmp(sm_c, sm_g, sizeof(sm_c)) != 0) {
        fprintf(stderr, "FAIL CUDA A8 mismatch\n");
        fails++;
    } else {
        printf("  A8 ties-to-even + 1e-8 floor: PASS bit-exact\n");
    }

    printf("=== 3. CUDA __dp4a linear_a8 & plain8 vs CPU ===\n");
    const int Ks[2] = { 16, 256 };
    const int Ms[2] = { 1, 4 };
    const int N = 32;
    float s_row[32];
    for (int r = 0; r < N; r++) s_row[r] = 0.05f + 0.004f * (float)r;

    for (int ki = 0; ki < 2; ki++) {
        int K = Ks[ki];
        int b_a8 = eff_a8_block_host(K, 128);
        int n_blk = K / b_a8;
        int n_ti = N / 16, n_tj = K / 16;
        for (int mi = 0; mi < 2; mi++) {
            int M = Ms[mi];
            float *x = (float *)malloc((size_t)M * K * sizeof(float));
            int8_t *xq = (int8_t *)malloc((size_t)M * K);
            float *xsc = (float *)malloc((size_t)M * n_blk * sizeof(float));
            int32_t *xsm = (int32_t *)malloc((size_t)M * n_blk * sizeof(int32_t));
            float *yc = (float *)malloc((size_t)M * N * sizeof(float));
            float *yg = (float *)malloc((size_t)M * N * sizeof(float));
            int32_t *dc = (int32_t *)malloc((size_t)M * N * n_blk * sizeof(int32_t));
            int32_t *dg = (int32_t *)malloc((size_t)M * N * n_blk * sizeof(int32_t));
            for (int m = 0; m < M; m++) {
                for (int i = 0; i < K; i++) x[m * K + i] = ((float)(h_xorshift32(&rng) & 0xFFFFu) / 32768.0f - 1.0f) * 3.0f;
                fitq2_quantize_a8_block128(x + m * K, K, xq + m * K, xsc + m * n_blk, xsm + m * n_blk);
            }
            for (int ci = 0; ci < XENO_FITQ2_NUM_CODES; ci++) {
                const fitq2_code_type *c = &FITQ2_CODE_TYPES[ci];
                size_t sw = (size_t)n_tj * n_ti * c->W;
                uint32_t *wst = (uint32_t *)malloc(sw * 4);
                for (size_t i = 0; i < sw; i++) wst[i] = h_xorshift32(&rng);
                for (int tj = 0; tj < n_tj; tj++)
                    for (int ti = 0; ti < n_ti; ti++)
                        h_clear_pad(c, wst + ((size_t)tj * n_ti + ti) * c->W);
                float unit = fitq2_u32_to_f32(c->unit_u32);
                fitq2_linear_a8_ref(c, wst, unit, s_row, xq, xsc, xsm, M, K, N, 128, yc, dc);
                int rc = xeno_fitq2_cuda_linear_a8(c->name, wst, unit, s_row, xq, xsc, xsm, M, K, N, 128, yg, dg, 0, NULL);
                double me = 0.0;
                for (int i = 0; i < M * N; i++) {
                    double d = fabs((double)yc[i] - (double)yg[i]);
                    if (d > me) me = d;
                }
                if (rc != 0 || memcmp(dc, dg, (size_t)M * N * n_blk * 4) != 0 || me > 1e-6) {
                    fprintf(stderr, "FAIL linear_a8 %s M=%d K=%d rc=%d maxErr=%.3e\n", c->name, M, K, rc, me);
                    fails++;
                }
                free(wst);
            }
            uint8_t *p8 = (uint8_t *)malloc((size_t)N * K);
            for (int i = 0; i < N * K; i++) p8[i] = (uint8_t)(h_xorshift32(&rng) & 255u);
            fitq2_plain8_linear_a8_ref(p8, s_row, xq, xsc, M, K, N, 128, yc);
            int prc = xeno_fitq2_cuda_plain8_linear_a8(p8, s_row, xq, xsc, M, K, N, 128, yg, 0, NULL);
            double pme = 0.0;
            for (int i = 0; i < M * N; i++) {
                double d = fabs((double)yc[i] - (double)yg[i]);
                if (d > pme) pme = d;
            }
            if (prc != 0 || pme > 1e-6) {
                fprintf(stderr, "FAIL plain8 M=%d K=%d prc=%d maxErr=%.3e\n", M, K, prc, pme);
                fails++;
            }
            free(p8);
            free(x); free(xq); free(xsc); free(xsm); free(yc); free(yg); free(dc); free(dg);
        }
    }
    free(st); free(q_gpu);
    printf("CUDA self-test %s (fails=%d)\n", fails ? "FAIL" : "PASS (15/15 codes + A8 + plain8)", fails);
    return fails ? 1 : 0;
}

static int run_bench(const char *json_path) {
    xeno_fitq2_gpu_info info;
    if (xeno_fitq2_cuda_device_info(0, &info) != 0) return 1;
    uint32_t rng = 0xDEADBEEFu;
    FILE *jf = json_path ? fopen(json_path, "w") : NULL;
    if (jf) {
        fprintf(jf, "{\n  \"gpu\": {\"name\": \"%s\", \"cc\": \"sm_%d%d\", \"is_integrated\": %d, \"sm_count\": %d, \"l2_cache_bytes\": %d, \"total_mem_bytes\": %llu, \"zero_copy\": 0},\n  \"decode\": [\n",
                info.name, info.cc_major, info.cc_minor, info.is_integrated, info.sm_count, info.l2_cache_bytes,
                (unsigned long long)info.total_mem_bytes);
    }

    const int n_tiles = 65536; /* 16,777,216 weights */
    const double n_w = (double)n_tiles * 256.0;
    uint32_t *st = (uint32_t *)malloc((size_t)n_tiles * 48 * 4);
    uint8_t *q_out = (uint8_t *)malloc((size_t)n_tiles * 256);
    for (size_t i = 0; i < (size_t)n_tiles * 48; i++) st[i] = h_xorshift32(&rng);

    printf("=== GPU FITQ 2.0 Decode (16.78M weights, kernel time, zero_copy=0) ===\n");
    printf("%-7s %5s %10s %10s %12s\n", "code", "bpw", "kernel ms", "ns/w", "out GB/s");
    for (int ci = 0; ci < XENO_FITQ2_NUM_CODES; ci++) {
        const fitq2_code_type *c = &FITQ2_CODE_TYPES[ci];
        double best_ms = 1e9;
        for (int rep = 0; rep < 3; rep++) {
            double ms = 0.0;
            xeno_fitq2_cuda_decode_tiles(c->name, st, n_tiles, q_out, 0, &ms);
            if (ms < best_ms) best_ms = ms;
        }
        double ns_w = (best_ms * 1e6) / n_w;
        double gbs = n_w / (best_ms * 1e-3) / 1e9;
        double bpw = (double)(c->W * 32) / 256.0;
        printf("%-7s %5.2f %10.3f %10.4f %12.2f\n", c->name, bpw, best_ms, ns_w, gbs);
        if (jf) {
            fprintf(jf, "    {\"code\": \"%s\", \"bpw\": %.2f, \"kernel_ms\": %.4f, \"ns_per_w\": %.5f, \"out_gbs\": %.3f}%s\n",
                    c->name, bpw, best_ms, ns_w, gbs, (ci + 1 < XENO_FITQ2_NUM_CODES) ? "," : "");
        }
    }
    free(st); free(q_out);

    const int shapes[6][2] = {
        {896, 4864}, {4864, 896},       /* Qwen2.5-0.5B */
        {4096, 14336}, {14336, 4096},   /* Qwen3-8B */
        {4096, 768}, {768, 4096}        /* Mistral 5 Nano latent expert */
    };
    const int Ms[3] = { 1, 8, 16 };
    const char *codes[4] = { "fq0p5", "fq2", "fq4", "fq6" };
    if (jf) fprintf(jf, "  ],\n  \"gemv\": [\n");
    int first_g = 1;
    printf("\n=== GPU FITQ 2.0 Fused __dp4a GEMV (input_major, kernel time) ===\n");
    for (int si = 0; si < 6; si++) {
        int N = shapes[si][0], K = shapes[si][1];
        int n_ti = N / 16, n_tj = K / 16;
        int b_a8 = eff_a8_block_host(K, 128);
        int n_blk = K / b_a8;
        float *s_row = (float *)malloc((size_t)N * sizeof(float));
        for (int r = 0; r < N; r++) s_row[r] = 0.05f;
        for (int mi = 0; mi < 3; mi++) {
            int M = Ms[mi];
            int8_t *xq = (int8_t *)malloc((size_t)M * K);
            float *xsc = (float *)malloc((size_t)M * n_blk * sizeof(float));
            int32_t *xsm = (int32_t *)malloc((size_t)M * n_blk * sizeof(int32_t));
            float *yg = (float *)malloc((size_t)M * N * sizeof(float));
            for (int i = 0; i < M * K; i++) xq[i] = (int8_t)((int)(h_xorshift32(&rng) % 255) - 127);
            for (int i = 0; i < M * n_blk; i++) { xsc[i] = 0.02f; xsm[i] = 0; }
            for (int ci = 0; ci < 4; ci++) {
                const fitq2_code_type *c = fitq2_code_by_name(codes[ci]);
                size_t sw = (size_t)n_tj * n_ti * c->W;
                uint32_t *wst = (uint32_t *)malloc(sw * 4);
                for (size_t i = 0; i < sw; i++) wst[i] = h_xorshift32(&rng);
                float unit = fitq2_u32_to_f32(c->unit_u32);
                double best_ms = 1e9;
                for (int rep = 0; rep < 3; rep++) {
                    double ms = 0.0;
                    xeno_fitq2_cuda_linear_a8(c->name, wst, unit, s_row, xq, xsc, xsm, M, K, N, 128, yg, NULL, 0, &ms);
                    if (ms < best_ms) best_ms = ms;
                }
                double eff_gbs = ((double)sw * 4.0) / (best_ms * 1e-3) / 1e9;
                printf("  [%5dx%5d] M=%2d %-6s %8.3f ms  %8.2f GB/s (packed)\n", N, K, M, c->name, best_ms, eff_gbs);
                if (jf) {
                    fprintf(jf, "%s    {\"N\": %d, \"K\": %d, \"M\": %d, \"code\": \"%s\", \"kernel_ms\": %.4f, \"packed_gbs\": %.3f}",
                            first_g ? "" : ",\n", N, K, M, c->name, best_ms, eff_gbs);
                    first_g = 0;
                }
                free(wst);
            }
            free(xq); free(xsc); free(xsm); free(yg);
        }
        free(s_row);
    }
    if (jf) {
        fprintf(jf, "\n  ]\n}\n");
        fclose(jf);
        printf("\nWrote JSON receipt: %s\n", json_path);
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2 || strcmp(argv[1], "--info") == 0) return run_info();
    if (strcmp(argv[1], "--self-test") == 0) return run_self_test();
    if (strcmp(argv[1], "--bench") == 0) {
        const char *jp = (argc >= 4 && strcmp(argv[2], "--json") == 0) ? argv[3] : NULL;
        return run_bench(jp);
    }
    fprintf(stderr, "Usage: %s [--info | --self-test | --bench [--json PATH]]\n", argv[0]);
    return 2;
}
#endif /* XENO_FITQ2_CUDA_MAIN */
