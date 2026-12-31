/*
 * core/cuda/bench_dsv41_csa2_q2h8_cuda.cu — Standalone JSON Benchmark & FP32 Parity
 *   Driver for CSA2 (448+64) Q2-H8-HADAMARD + Identity-A (256 B/tok).
 *
 * SPDX-License-Identifier: MIT
 *
 * Honest Status:
 *   - csa2_q2h8_cuda_sm75:  unverified_no_gpu
 *   - csa2_q2h8_cuda_sm121: unverified_no_gpu
 *   - zero_copy = 0: bounded cudaMalloc ONLY (< 64 MiB peak VRAM);
 *     NEVER cudaHostRegisterMapped. Explicit cudaStream_t passed to all launchers.
 *
 * Build & run on NVIDIA GPU (e.g. DGX Spark GB10 sm_121):
 *   make -C core/cuda ARCH=sm_121 libxeno_dsv41_csa2_q2h8_cuda.so bench_dsv41_csa2_q2h8_cuda
 *   ./core/cuda/bench_dsv41_csa2_q2h8_cuda | tee docs/data/gb10_csa2_q2h8_receipt_2026_12_30.json
 */

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

#include "../xeno_e8_codec.h"

extern "C" int xeno_cuda_csa2_q2h8_prepare_q(
    const float *d_q_nope,
    uint64_t rot_seed,
    uint32_t B,
    uint32_t Hq,
    float *d_q_rot,
    void *stream_ptr
);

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
);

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
);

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
);

#define CSA2_H8_NOPE      448u
#define CSA2_H8_DROPE     64u
#define CSA2_H8_D         512u
#define CSA2_H8_TILES     7u
#define CSA2_H8_BLOCKS    56u
#define CSA2_H8_SC_HALF   8u
#define CSA2_H8_ROW_BYTES 256u
#define CSA2_FP8_BYTES    584u
#define CSA2_Q4_BYTES     368u

#define CSA2_H8_CHECK(expr) do { \
    cudaError_t err__ = (expr); \
    if (err__ != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__)); \
        exit(1); \
    } \
} while (0)

#define CSA2_H8_CHECK_RC(expr) do { \
    int rc__ = (expr); \
    if (rc__ != 0) { \
        fprintf(stderr, "XENO wrapper error at %s:%d: rc=%d (%s)\n", \
                __FILE__, __LINE__, rc__, \
                (rc__ > 0) ? cudaGetErrorString((cudaError_t)rc__) : "invalid_arg"); \
        exit(1); \
    } \
} while (0)

static uint32_t h8_xs32(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

static float h8_randn(uint32_t *s) {
    float u1 = ((float)(h8_xs32(s) & 0xFFFFFFu) + 1.0f) / 16777218.0f;
    float u2 = ((float)(h8_xs32(s) & 0xFFFFFFu)) / 16777216.0f;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * u2);
}

static float h8_bf16_to_f32(uint16_t bits) {
    uint32_t u = ((uint32_t)bits) << 16;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static uint16_t h8_f32_to_bf16(float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, sizeof(u));
    return (uint16_t)(u >> 16);
}

static double h8_cos_sim(const float *a, const float *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    double denom = sqrt(na * nb);
    return (denom > 0.0) ? (dot / denom) : 0.0;
}

static void h8_cpu_ref_attn(
    const float *q_nope,
    const float *q_pe,
    const float *c_nope,
    const uint16_t *k_pe_bf16,
    uint32_t T,
    uint32_t Hq,
    float scale,
    float *out_nope
) {
    std::vector<double> scores(T);
    for (uint32_t h = 0u; h < Hq; ++h) {
        const float *qn = q_nope + (size_t)h * CSA2_H8_NOPE;
        const float *qp = q_pe + (size_t)h * CSA2_H8_DROPE;
        double m = -1e300;
        for (uint32_t t = 0u; t < T; ++t) {
            const float *cn = c_nope + (size_t)t * CSA2_H8_NOPE;
            const uint16_t *kp = k_pe_bf16 + (size_t)t * CSA2_H8_DROPE;
            double acc = 0.0;
            for (uint32_t j = 0u; j < CSA2_H8_NOPE; ++j) acc += (double)qn[j] * (double)cn[j];
            for (uint32_t j = 0u; j < CSA2_H8_DROPE; ++j) acc += (double)qp[j] * (double)h8_bf16_to_f32(kp[j]);
            double s = acc * (double)scale;
            scores[t] = s;
            if (s > m) m = s;
        }
        double denom = 0.0;
        for (uint32_t t = 0u; t < T; ++t) {
            scores[t] = exp(scores[t] - m);
            denom += scores[t];
        }
        float *o = out_nope + (size_t)h * CSA2_H8_NOPE;
        for (uint32_t j = 0u; j < CSA2_H8_NOPE; ++j) {
            double acc = 0.0;
            for (uint32_t t = 0u; t < T; ++t) {
                acc += scores[t] * (double)c_nope[(size_t)t * CSA2_H8_NOPE + j];
            }
            o[j] = (float)(acc / denom);
        }
    }
}

template <typename Fn>
static float h8_time_ms(cudaStream_t stream, Fn fn, int warmup, int iters) {
    cudaEvent_t st, en;
    CSA2_H8_CHECK(cudaEventCreate(&st));
    CSA2_H8_CHECK(cudaEventCreate(&en));
    for (int i = 0; i < warmup; ++i) fn();
    CSA2_H8_CHECK(cudaGetLastError());
    CSA2_H8_CHECK(cudaStreamSynchronize(stream));
    CSA2_H8_CHECK(cudaEventRecord(st, stream));
    for (int i = 0; i < iters; ++i) fn();
    CSA2_H8_CHECK(cudaGetLastError());
    CSA2_H8_CHECK(cudaEventRecord(en, stream));
    CSA2_H8_CHECK(cudaEventSynchronize(en));
    float ms = 0.0f;
    CSA2_H8_CHECK(cudaEventElapsedTime(&ms, st, en));
    CSA2_H8_CHECK(cudaEventDestroy(st));
    CSA2_H8_CHECK(cudaEventDestroy(en));
    return ms / (float)iters;
}

/* 3-way SoA coalesced decode duel (codes[56][n_tokens], scales[7][n_tokens]):
 *   1. Q2-H8 2 KiB __shared__ LUT (single-__popc parity + sign-bit XOR)
 *   2. Iso-bitrate 2.25 bpe Q2-LUT256-half2 (2 KiB uint2[256] SMEM, __half22float2)
 *   3. Switch-free analytical 240-root E8 (input contract: codes in 0..239) */
__global__ void xeno_duel_h8_lut_2kib_kernel(
    const uint16_t *__restrict__ d_codes_soa,
    const __half   *__restrict__ d_scales_soa,
    const uint2    *__restrict__ d_lut,
    const float    *__restrict__ d_q,
    uint32_t n_tokens,
    float          *__restrict__ d_out
) {
    __shared__ uint2 s_lut[XENO_H8_LUT_SIZE];
    __shared__ float s_q[CSA2_H8_NOPE];
    for (uint32_t i = threadIdx.x; i < XENO_H8_LUT_SIZE; i += blockDim.x) {
        s_lut[i] = d_lut[i];
    }
    for (uint32_t i = threadIdx.x; i < CSA2_H8_NOPE; i += blockDim.x) {
        s_q[i] = d_q[i];
    }
    __syncthreads();

    uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_tokens) return;
    float total = 0.0f;
    for (uint32_t g = 0u; g < CSA2_H8_TILES; ++g) {
        float gsc = __half2float(d_scales_soa[(size_t)g * (size_t)n_tokens + t]);
        float g_acc0 = 0.0f;
        float g_acc1 = 0.0f;
        #pragma unroll
        for (uint32_t blk = 0u; blk < 8u; ++blk) {
            uint32_t b = g * 8u + blk;
            uint16_t code = d_codes_soa[(size_t)b * (size_t)n_tokens + t];
            uint2 p = s_lut[code & 0xFFu];
            uint32_t s7 = (code >> 8) & 0x7Fu;
            uint32_t s7_bit = (uint32_t)__popc((s7 << 2) | ((p.x ^ p.y) & 0x02020202u)) & 1u;
            uint32_t s8 = s7 | (s7_bit << 7);
            const float *qb = s_q + b * 8u;
            float dot = 0.0f;
            #pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                float v0 = __uint_as_float(__float_as_uint((float)((p.x >> (c * 8u)) & 0xFFu)) ^ (((s8 >> c) & 1u) << 31));
                float v1 = __uint_as_float(__float_as_uint((float)((p.y >> (c * 8u)) & 0xFFu)) ^ (((s8 >> (c + 4u)) & 1u) << 31));
                dot = fmaf(v0, qb[c], dot);
                dot = fmaf(v1, qb[c + 4u], dot);
            }
            if (code & 0x8000u) g_acc1 += dot;
            else                g_acc0 += dot;
        }
        total = fmaf(gsc * 0.5f, XENO_H8_S0 * g_acc0 + XENO_H8_S1 * g_acc1, total);
    }
    d_out[t] = total;
}

__global__ void xeno_duel_q2_lut256_half2_kernel(
    const uint16_t *__restrict__ d_codes_soa,
    const __half   *__restrict__ d_scales_soa,
    const uint2    *__restrict__ d_q2_lut,
    const float    *__restrict__ d_q,
    uint32_t n_tokens,
    float          *__restrict__ d_out
) {
    __shared__ uint2 s_lut[256];
    __shared__ float s_q[CSA2_H8_NOPE];
    for (uint32_t i = threadIdx.x; i < 256u; i += blockDim.x) {
        s_lut[i] = d_q2_lut[i];
    }
    for (uint32_t i = threadIdx.x; i < CSA2_H8_NOPE; i += blockDim.x) {
        s_q[i] = d_q[i];
    }
    __syncthreads();

    uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_tokens) return;
    float total = 0.0f;
    for (uint32_t g = 0u; g < CSA2_H8_TILES; ++g) {
        float gsc = __half2float(d_scales_soa[(size_t)g * (size_t)n_tokens + t]);
        float g_acc = 0.0f;
        #pragma unroll
        for (uint32_t blk = 0u; blk < 8u; ++blk) {
            uint32_t b = g * 8u + blk;
            uint16_t code = d_codes_soa[(size_t)b * (size_t)n_tokens + t];
            const float *qb = s_q + b * 8u;

            uint2 p0 = s_lut[code & 0xFFu];
            __half2 h0, h1;
            memcpy(&h0, &p0.x, sizeof(h0));
            memcpy(&h1, &p0.y, sizeof(h1));
            float2 f0 = __half22float2(h0);
            float2 f1 = __half22float2(h1);
            g_acc = fmaf(f0.x, qb[0], g_acc);
            g_acc = fmaf(f0.y, qb[1], g_acc);
            g_acc = fmaf(f1.x, qb[2], g_acc);
            g_acc = fmaf(f1.y, qb[3], g_acc);

            uint2 p1 = s_lut[(code >> 8) & 0xFFu];
            __half2 h2, h3;
            memcpy(&h2, &p1.x, sizeof(h2));
            memcpy(&h3, &p1.y, sizeof(h3));
            float2 f2 = __half22float2(h2);
            float2 f3 = __half22float2(h3);
            g_acc = fmaf(f2.x, qb[4], g_acc);
            g_acc = fmaf(f2.y, qb[5], g_acc);
            g_acc = fmaf(f3.x, qb[6], g_acc);
            g_acc = fmaf(f3.y, qb[7], g_acc);
        }
        total = fmaf(gsc, g_acc, total);
    }
    d_out[t] = total;
}

__global__ void xeno_duel_e8_branchless_kernel(
    const uint8_t *__restrict__ d_e8_codes_soa,
    const __half  *__restrict__ d_scales_soa,
    const float   *__restrict__ d_q,
    uint32_t n_tokens,
    float         *__restrict__ d_out
) {
    __shared__ float s_q[CSA2_H8_NOPE];
    for (uint32_t i = threadIdx.x; i < CSA2_H8_NOPE; i += blockDim.x) {
        s_q[i] = d_q[i];
    }
    __syncthreads();

    uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_tokens) return;
    const uint32_t s2_bits = __float_as_uint(0.7071067811865475f);
    const uint32_t s8_bits = __float_as_uint(0.3535533905932738f);
    float total = 0.0f;
    for (uint32_t g = 0u; g < CSA2_H8_TILES; ++g) {
        float gsc = __half2float(d_scales_soa[(size_t)g * (size_t)n_tokens + t]);
        float g_acc = 0.0f;
        #pragma unroll
        for (uint32_t blk = 0u; blk < 8u; ++blk) {
            uint32_t b = g * 8u + blk;
            /* Contract: d_e8_codes_soa values are strictly in 0..239. */
            uint32_t idx = (uint32_t)d_e8_codes_soa[(size_t)b * (size_t)n_tokens + t];
            uint32_t pid = idx >> 2;
            uint32_t pid_c = (pid < 28u) ? pid : 0u;
            uint32_t a = (uint32_t)(pid_c >= 7u)  + (uint32_t)(pid_c >= 13u)
                       + (uint32_t)(pid_c >= 18u) + (uint32_t)(pid_c >= 22u)
                       + (uint32_t)(pid_c >= 25u) + (uint32_t)(pid_c >= 27u);
            uint32_t bb = pid_c + a + 1u - ((a * (15u - a)) >> 1);
            uint32_t va = s2_bits | ((idx & 1u) << 31);
            uint32_t vb = s2_bits | (((idx >> 1) & 1u) << 31);
            uint32_t eq_a = 1u << a;
            uint32_t eq_b = 1u << bb;
            uint32_t m = (idx - 112u) & 0x7Fu;
            uint32_t full_mask = m | (((uint32_t)__popc(m) & 1u) << 7);
            bool is_b = (idx >= 112u);
            const float *qb = s_q + b * 8u;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                uint32_t bit = 1u << c;
                uint32_t out_a = ((eq_a & bit) ? va : 0u) | ((eq_b & bit) ? vb : 0u);
                uint32_t out_b = s8_bits | (((full_mask >> c) & 1u) << 31);
                g_acc = fmaf(__uint_as_float(is_b ? out_b : out_a), qb[c], g_acc);
            }
        }
        total = fmaf(gsc, g_acc, total);
    }
    d_out[t] = total;
}

static void h8_duel_cpu_ref(
    const uint16_t *h_codes_soa,
    const uint16_t *h_scales_soa_f16,
    const uint8_t  *h_e8_codes_soa,
    const uint2    *h_lut,
    const uint2    *h_q2_lut,
    const float    *h_q,
    uint32_t n_tokens,
    uint32_t n_check,
    float *ref_h8,
    float *ref_q2,
    float *ref_e8
) {
    for (uint32_t t = 0u; t < n_check; ++t) {
        double tot_h8 = 0.0, tot_q2 = 0.0, tot_e8 = 0.0;
        for (uint32_t g = 0u; g < CSA2_H8_TILES; ++g) {
            double gsc = (double)xeno_h8_f16_to_f32(h_scales_soa_f16[(size_t)g * (size_t)n_tokens + t]);
            double h8_a0 = 0.0, h8_a1 = 0.0, q2_a = 0.0, e8_a = 0.0;
            for (uint32_t blk = 0u; blk < 8u; ++blk) {
                uint32_t b = g * 8u + blk;
                const float *qb = h_q + b * 8u;

                uint16_t code = h_codes_soa[(size_t)b * (size_t)n_tokens + t];
                uint2 p = h_lut[code & 0xFFu];
                uint32_t s7 = (code >> 8) & 0x7Fu;
                int u[8];
                int sum06 = 0;
                for (int c = 0; c < 7; ++c) {
                    uint32_t w = (c < 4) ? p.x : p.y;
                    int val = (int)((w >> ((c & 3) * 8)) & 0xFFu);
                    if ((s7 >> c) & 1u) val = -val;
                    u[c] = val;
                    sum06 += val;
                }
                int u7a = (int)((p.y >> 24) & 0xFFu);
                u[7] = (((sum06 + u7a) & 3) == 0) ? u7a : -u7a;
                double d_h8 = 0.0;
                for (int c = 0; c < 8; ++c) d_h8 += (double)u[c] * (double)qb[c];
                if (code & 0x8000u) h8_a1 += d_h8;
                else                h8_a0 += d_h8;

                uint2 p0 = h_q2_lut[code & 0xFFu];
                uint2 p1 = h_q2_lut[(code >> 8) & 0xFFu];
                q2_a += (double)xeno_h8_f16_to_f32((uint16_t)(p0.x & 0xFFFFu)) * (double)qb[0];
                q2_a += (double)xeno_h8_f16_to_f32((uint16_t)(p0.x >> 16))      * (double)qb[1];
                q2_a += (double)xeno_h8_f16_to_f32((uint16_t)(p0.y & 0xFFFFu)) * (double)qb[2];
                q2_a += (double)xeno_h8_f16_to_f32((uint16_t)(p0.y >> 16))      * (double)qb[3];
                q2_a += (double)xeno_h8_f16_to_f32((uint16_t)(p1.x & 0xFFFFu)) * (double)qb[4];
                q2_a += (double)xeno_h8_f16_to_f32((uint16_t)(p1.x >> 16))      * (double)qb[5];
                q2_a += (double)xeno_h8_f16_to_f32((uint16_t)(p1.y & 0xFFFFu)) * (double)qb[6];
                q2_a += (double)xeno_h8_f16_to_f32((uint16_t)(p1.y >> 16))      * (double)qb[7];

                uint32_t idx = (uint32_t)h_e8_codes_soa[(size_t)b * (size_t)n_tokens + t];
                if (idx < 112u) {
                    uint32_t pid = idx >> 2;
                    uint32_t a = 0u, bb = 0u, cur = 0u;
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        for (uint32_t j = i + 1u; j < 8u; ++j) {
                            if (cur == pid) { a = i; bb = j; }
                            cur++;
                        }
                    }
                    double va = (idx & 1u) ? -0.7071067811865475 : 0.7071067811865475;
                    double vb = ((idx >> 1) & 1u) ? -0.7071067811865475 : 0.7071067811865475;
                    e8_a += va * (double)qb[a] + vb * (double)qb[bb];
                } else {
                    uint32_t m = (idx - 112u) & 0x7Fu;
                    uint32_t pop = 0u;
                    for (int c = 0; c < 7; ++c) pop += (m >> c) & 1u;
                    uint32_t full = m | ((pop & 1u) << 7);
                    for (int c = 0; c < 8; ++c) {
                        double vc = ((full >> c) & 1u) ? -0.3535533905932738 : 0.3535533905932738;
                        e8_a += vc * (double)qb[c];
                    }
                }
            }
            tot_h8 += (gsc * 0.5) * ((double)XENO_H8_S0 * h8_a0 + (double)XENO_H8_S1 * h8_a1);
            tot_q2 += gsc * q2_a;
            tot_e8 += gsc * e8_a;
        }
        ref_h8[t] = (float)tot_h8;
        ref_q2[t] = (float)tot_q2;
        ref_e8[t] = (float)tot_e8;
    }
}

int main(void) {
    cudaDeviceProp prop;
    CSA2_H8_CHECK(cudaGetDeviceProperties(&prop, 0));

    cudaStream_t stream = nullptr;
    CSA2_H8_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    const uint32_t B = 1u;
    const uint32_t T_max = 16384u;
    const uint32_t max_Hq = 128u;
    const uint32_t max_splits = 64u;
    const uint32_t n_act = 2048u;
    const uint64_t rot_seed = 0x58454E4FULL;
    const float scale = 1.0f / sqrtf((float)CSA2_H8_D);
    uint32_t rng = 0xC5A24838u;

    /* Pack XenoH8Lut into uint2[256] (little-endian p[0..3] in .x, p[4..7] in .y). */
    XenoH8Lut host_lut;
    xeno_h8_init_lut(&host_lut);
    std::vector<uint2> h_lut(XENO_H8_LUT_SIZE);
    for (uint32_t i = 0u; i < XENO_H8_LUT_SIZE; ++i) {
        const uint8_t *p = host_lut.pat[i];
        h_lut[i].x = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
        h_lut[i].y = (uint32_t)p[4] | ((uint32_t)p[5] << 8) | ((uint32_t)p[6] << 16) | ((uint32_t)p[7] << 24);
    }

    /* Synthesize heavy-tailed + mean-biased CSA2 (448+64) latents. */
    std::vector<float> h_mu_c(CSA2_H8_NOPE);
    for (uint32_t j = 0u; j < CSA2_H8_NOPE; ++j) h_mu_c[j] = h8_randn(&rng) * 2.5f;

    std::vector<float> h_c_nope((size_t)T_max * CSA2_H8_NOPE);
    std::vector<uint16_t> h_kpe((size_t)T_max * CSA2_H8_DROPE);
    for (uint32_t t = 0u; t < T_max; ++t) {
        float *row = h_c_nope.data() + (size_t)t * CSA2_H8_NOPE;
        for (uint32_t j = 0u; j < CSA2_H8_NOPE; ++j) {
            float v = h8_randn(&rng) * 0.7f;
            if ((h8_xs32(&rng) % 100u) == 0u) v *= 8.0f;
            row[j] = h_mu_c[j] + v;
        }
        uint16_t *krow = h_kpe.data() + (size_t)t * CSA2_H8_DROPE;
        for (uint32_t j = 0u; j < CSA2_H8_DROPE; ++j) {
            krow[j] = h8_f32_to_bf16(h8_randn(&rng) * 0.5f);
        }
    }

    std::vector<float> h_qn((size_t)max_Hq * CSA2_H8_NOPE);
    std::vector<float> h_qp((size_t)max_Hq * CSA2_H8_DROPE);
    for (auto &x : h_qn) x = h8_randn(&rng) * 0.4f;
    for (auto &x : h_qp) x = h8_randn(&rng) * 0.4f;

    std::vector<int32_t> h_act(n_act);
    for (uint32_t i = 0u; i < n_act; ++i) h_act[i] = (int32_t)(i * 8u + (h8_xs32(&rng) & 7u));

    /* Bounded cudaMalloc allocations only (zero_copy = 0). */
    uint2 *d_lut = nullptr;
    float *d_mu_c = nullptr, *d_in_nope = nullptr;
    uint16_t *d_in_kpe = nullptr, *d_codes = nullptr, *d_codes_nomu = nullptr;
    __half *d_scales = nullptr, *d_scales_nomu = nullptr;
    uint16_t *d_kpe_cache = nullptr, *d_kpe_nomu = nullptr;
    float *d_qn = nullptr, *d_q_rot = nullptr, *d_qp = nullptr;
    float *d_part_o = nullptr, *d_part_m = nullptr, *d_part_l = nullptr;
    float *d_out_mu = nullptr, *d_out_nomu = nullptr;
    int32_t *d_act = nullptr;

    CSA2_H8_CHECK(cudaMalloc(&d_lut, h_lut.size() * sizeof(uint2)));
    CSA2_H8_CHECK(cudaMalloc(&d_mu_c, h_mu_c.size() * sizeof(float)));
    CSA2_H8_CHECK(cudaMalloc(&d_in_nope, h_c_nope.size() * sizeof(float)));
    CSA2_H8_CHECK(cudaMalloc(&d_in_kpe, h_kpe.size() * sizeof(uint16_t)));
    CSA2_H8_CHECK(cudaMalloc(&d_codes, (size_t)T_max * CSA2_H8_BLOCKS * sizeof(uint16_t)));
    CSA2_H8_CHECK(cudaMalloc(&d_scales, (size_t)T_max * CSA2_H8_SC_HALF * sizeof(__half)));
    CSA2_H8_CHECK(cudaMalloc(&d_kpe_cache, (size_t)T_max * CSA2_H8_DROPE * sizeof(uint16_t)));
    CSA2_H8_CHECK(cudaMalloc(&d_codes_nomu, 128u * CSA2_H8_BLOCKS * sizeof(uint16_t)));
    CSA2_H8_CHECK(cudaMalloc(&d_scales_nomu, 128u * CSA2_H8_SC_HALF * sizeof(__half)));
    CSA2_H8_CHECK(cudaMalloc(&d_kpe_nomu, 128u * CSA2_H8_DROPE * sizeof(uint16_t)));
    CSA2_H8_CHECK(cudaMalloc(&d_qn, h_qn.size() * sizeof(float)));
    CSA2_H8_CHECK(cudaMalloc(&d_q_rot, h_qn.size() * sizeof(float)));
    CSA2_H8_CHECK(cudaMalloc(&d_qp, h_qp.size() * sizeof(float)));
    CSA2_H8_CHECK(cudaMalloc(&d_part_o, (size_t)max_Hq * max_splits * CSA2_H8_NOPE * sizeof(float)));
    CSA2_H8_CHECK(cudaMalloc(&d_part_m, (size_t)max_Hq * max_splits * sizeof(float)));
    CSA2_H8_CHECK(cudaMalloc(&d_part_l, (size_t)max_Hq * max_splits * sizeof(float)));
    CSA2_H8_CHECK(cudaMalloc(&d_out_mu, (size_t)max_Hq * CSA2_H8_NOPE * sizeof(float)));
    CSA2_H8_CHECK(cudaMalloc(&d_out_nomu, (size_t)max_Hq * CSA2_H8_NOPE * sizeof(float)));
    CSA2_H8_CHECK(cudaMalloc(&d_act, h_act.size() * sizeof(int32_t)));

    CSA2_H8_CHECK(cudaMemcpyAsync(d_lut, h_lut.data(), h_lut.size() * sizeof(uint2), cudaMemcpyHostToDevice, stream));
    CSA2_H8_CHECK(cudaMemcpyAsync(d_mu_c, h_mu_c.data(), h_mu_c.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CSA2_H8_CHECK(cudaMemcpyAsync(d_in_nope, h_c_nope.data(), h_c_nope.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CSA2_H8_CHECK(cudaMemcpyAsync(d_in_kpe, h_kpe.data(), h_kpe.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
    CSA2_H8_CHECK(cudaMemcpyAsync(d_qn, h_qn.data(), h_qn.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CSA2_H8_CHECK(cudaMemcpyAsync(d_qp, h_qp.data(), h_qp.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CSA2_H8_CHECK(cudaMemcpyAsync(d_act, h_act.data(), h_act.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    /* Append full T_max cache with Identity-A centering (mu_c). */
    CSA2_H8_CHECK_RC(xeno_cuda_csa2_q2h8_append(
        d_in_nope, d_in_kpe, d_mu_c, d_lut, rot_seed, T_max,
        nullptr, 0u, 0, T_max, d_codes, d_scales, d_kpe_cache, B, stream
    ));

    /* 1. FP32 parity check on T=128, Hq=8, splits=4: with_mu vs no_mu vs exact CPU reference. */
    const uint32_t p_T = 128u, p_Hq = 8u, p_splits = 4u;
    CSA2_H8_CHECK_RC(xeno_cuda_csa2_q2h8_append(
        d_in_nope, d_in_kpe, nullptr, d_lut, rot_seed, p_T,
        nullptr, 0u, 0, p_T, d_codes_nomu, d_scales_nomu, d_kpe_nomu, B, stream
    ));
    CSA2_H8_CHECK_RC(xeno_cuda_csa2_q2h8_prepare_q(d_qn, rot_seed, B, p_Hq, d_q_rot, stream));
    CSA2_H8_CHECK_RC(xeno_cuda_csa2_q2h8_attend_splitk_f32(
        d_q_rot, d_qp, d_codes, d_scales, d_kpe_cache, d_lut,
        nullptr, 0u, nullptr, p_T, T_max, B, p_Hq, p_splits, scale,
        d_part_o, d_part_m, d_part_l, stream
    ));
    CSA2_H8_CHECK_RC(xeno_cuda_csa2_q2h8_merge_inv_fwht_f32(
        d_part_o, d_part_m, d_part_l, d_mu_c, rot_seed, B, p_Hq, p_splits, d_out_mu, stream
    ));
    CSA2_H8_CHECK_RC(xeno_cuda_csa2_q2h8_attend_splitk_f32(
        d_q_rot, d_qp, d_codes_nomu, d_scales_nomu, d_kpe_nomu, d_lut,
        nullptr, 0u, nullptr, p_T, p_T, B, p_Hq, p_splits, scale,
        d_part_o, d_part_m, d_part_l, stream
    ));
    CSA2_H8_CHECK_RC(xeno_cuda_csa2_q2h8_merge_inv_fwht_f32(
        d_part_o, d_part_m, d_part_l, nullptr, rot_seed, B, p_Hq, p_splits, d_out_nomu, stream
    ));

    std::vector<float> h_ref((size_t)p_Hq * CSA2_H8_NOPE);
    std::vector<float> h_gpu_mu((size_t)p_Hq * CSA2_H8_NOPE);
    std::vector<float> h_gpu_nomu((size_t)p_Hq * CSA2_H8_NOPE);
    std::vector<uint16_t> h_codes_aos((size_t)T_max * CSA2_H8_BLOCKS);
    std::vector<uint16_t> h_scales_aos((size_t)T_max * CSA2_H8_SC_HALF);
    CSA2_H8_CHECK(cudaMemcpyAsync(h_gpu_mu.data(), d_out_mu, h_gpu_mu.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CSA2_H8_CHECK(cudaMemcpyAsync(h_gpu_nomu.data(), d_out_nomu, h_gpu_nomu.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CSA2_H8_CHECK(cudaMemcpyAsync(h_codes_aos.data(), d_codes, h_codes_aos.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
    CSA2_H8_CHECK(cudaMemcpyAsync(h_scales_aos.data(), d_scales, h_scales_aos.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
    h8_cpu_ref_attn(h_qn.data(), h_qp.data(), h_c_nope.data(), h_kpe.data(), p_T, p_Hq, scale, h_ref.data());
    CSA2_H8_CHECK(cudaStreamSynchronize(stream));

    double cos_mu = h8_cos_sim(h_ref.data(), h_gpu_mu.data(), h_ref.size());
    double cos_nomu = h8_cos_sim(h_ref.data(), h_gpu_nomu.data(), h_ref.size());
    int parity_pass = (cos_mu > cos_nomu && cos_mu >= 0.99) ? 1 : 0;

    /* 2. Benchmark standard 4 CSA2 configs (prepare_q + attend_splitk + merge_inv_fwht). */
    struct Cfg { uint32_t Hq, T, splits; int sparse; };
    Cfg cfgs[] = {
        {32u,  4096u,  32u, 0},
        {128u, 4096u,  32u, 0},
        {128u, 16384u, 64u, 0},
        {128u, 16384u, 32u, 1},
    };

    printf("{\n");
    printf("  \"status\": \"measured\",\n");
    printf("  \"device\": \"%s\",\n", prop.name);
    printf("  \"compute_cap\": \"%d.%d\",\n", prop.major, prop.minor);
    printf("  \"zero_copy\": 0,\n");
    printf("  \"layout\": \"TensorFold DeepSeek-V4.1-Flash CSA2 (NOPE=448 + RoPE=64) Q2-H8 + Identity A\",\n");
    printf("  \"bytes_per_tok\": %u,\n", CSA2_H8_ROW_BYTES);
    printf("  \"ratio_vs_fp8_584b\": %.5f,\n", (double)CSA2_H8_ROW_BYTES / (double)CSA2_FP8_BYTES);
    printf("  \"ratio_vs_q4_368b\": %.5f,\n", (double)CSA2_H8_ROW_BYTES / (double)CSA2_Q4_BYTES);
    printf("  \"parity_with_mu_attn_cos\": %.6f,\n", cos_mu);
    printf("  \"parity_no_mu_attn_cos\": %.6f,\n", cos_nomu);
    printf("  \"parity_pass\": %s,\n", parity_pass ? "true" : "false");
    printf("  \"configs\": [\n");

    for (size_t ci = 0; ci < sizeof(cfgs) / sizeof(cfgs[0]); ++ci) {
        Cfg c = cfgs[ci];
        const int32_t *act_ptr = c.sparse ? d_act : nullptr;
        uint32_t na = c.sparse ? n_act : 0u;
        int iters = (c.T >= 16384u && !c.sparse) ? 10 : 25;

        float ms = h8_time_ms(stream, [&]() {
            CSA2_H8_CHECK_RC(xeno_cuda_csa2_q2h8_prepare_q(d_qn, rot_seed, B, c.Hq, d_q_rot, stream));
            CSA2_H8_CHECK_RC(xeno_cuda_csa2_q2h8_attend_splitk_f32(
                d_q_rot, d_qp, d_codes, d_scales, d_kpe_cache, d_lut,
                act_ptr, na, nullptr, c.T, T_max, B, c.Hq, c.splits, scale,
                d_part_o, d_part_m, d_part_l, stream
            ));
            CSA2_H8_CHECK_RC(xeno_cuda_csa2_q2h8_merge_inv_fwht_f32(
                d_part_o, d_part_m, d_part_l, d_mu_c, rot_seed, B, c.Hq, c.splits, d_out_mu, stream
            ));
        }, 5, iters);

        double eff_toks = (double)(c.sparse ? n_act : c.T);
        double eff_gbs = (eff_toks * (double)CSA2_FP8_BYTES) / (ms * 1e6);
        double raw_gbs = (eff_toks * (double)CSA2_H8_ROW_BYTES) / (ms * 1e6);

        printf("    {\n");
        printf("      \"Hq\": %u, \"T\": %u, \"splits\": %u, \"sparse\": %s, \"n_active\": %u,\n",
               c.Hq, c.T, c.splits, c.sparse ? "true" : "false", c.sparse ? n_act : c.T);
        printf("      \"q2h8_256b_us\": %.3f, \"q2h8_256b_eff_gbs\": %.3f, \"q2h8_256b_raw_gbs\": %.3f\n",
               ms * 1000.0f, eff_gbs, raw_gbs);
        printf("    }%s\n", (ci + 1 < sizeof(cfgs) / sizeof(cfgs[0])) ? "," : "");
    }
    printf("  ],\n");

    /* 3. Built-in 3-way SoA coalesced decode duel (codes[56][n_tokens], scales[7][n_tokens]):
     *    Q2-H8 2 KiB LUT vs iso-bitrate 2.25 bpe Q2-LUT256-half2 vs E8-240 branchless. */
    const uint32_t duel_blocks = T_max * CSA2_H8_BLOCKS;
    const uint32_t duel_check_n = 64u;
    std::vector<uint16_t> h_codes_soa(duel_blocks);
    std::vector<uint16_t> h_scales_soa((size_t)CSA2_H8_TILES * T_max);
    for (uint32_t t = 0u; t < T_max; ++t) {
        for (uint32_t b = 0u; b < CSA2_H8_BLOCKS; ++b) {
            h_codes_soa[(size_t)b * T_max + t] = h_codes_aos[(size_t)t * CSA2_H8_BLOCKS + b];
        }
        for (uint32_t g = 0u; g < CSA2_H8_TILES; ++g) {
            h_scales_soa[(size_t)g * T_max + t] = h_scales_aos[(size_t)t * CSA2_H8_SC_HALF + g];
        }
    }
    std::vector<uint8_t> h_e8_codes_soa(duel_blocks);
    for (uint32_t i = 0u; i < duel_blocks; ++i) h_e8_codes_soa[i] = (uint8_t)(h8_xs32(&rng) % 240u);

    /* Pack 256-entry 4D FP16 codebook (2 KiB uint2[256]) via xeno_h8_f32_to_f16 (iso-bitrate 2.25 bpe). */
    static const float q2_lv[4] = { -1.5104f, -0.4528f, 0.4528f, 1.5104f };
    std::vector<uint2> h_q2_lut(256u);
    for (uint32_t i = 0u; i < 256u; ++i) {
        uint16_t h0 = xeno_h8_f32_to_f16(q2_lv[i & 3u]);
        uint16_t h1 = xeno_h8_f32_to_f16(q2_lv[(i >> 2) & 3u]);
        uint16_t h2 = xeno_h8_f32_to_f16(q2_lv[(i >> 4) & 3u]);
        uint16_t h3 = xeno_h8_f32_to_f16(q2_lv[(i >> 6) & 3u]);
        h_q2_lut[i].x = (uint32_t)h0 | ((uint32_t)h1 << 16);
        h_q2_lut[i].y = (uint32_t)h2 | ((uint32_t)h3 << 16);
    }

    uint16_t *d_codes_soa = nullptr;
    __half *d_scales_soa = nullptr;
    uint8_t *d_e8_codes_soa = nullptr;
    uint2 *d_q2_lut = nullptr;
    float *d_duel_h8 = nullptr, *d_duel_q2 = nullptr, *d_duel_e8 = nullptr;
    CSA2_H8_CHECK(cudaMalloc(&d_codes_soa, h_codes_soa.size() * sizeof(uint16_t)));
    CSA2_H8_CHECK(cudaMalloc(&d_scales_soa, h_scales_soa.size() * sizeof(__half)));
    CSA2_H8_CHECK(cudaMalloc(&d_e8_codes_soa, h_e8_codes_soa.size() * sizeof(uint8_t)));
    CSA2_H8_CHECK(cudaMalloc(&d_q2_lut, h_q2_lut.size() * sizeof(uint2)));
    CSA2_H8_CHECK(cudaMalloc(&d_duel_h8, (size_t)T_max * sizeof(float)));
    CSA2_H8_CHECK(cudaMalloc(&d_duel_q2, (size_t)T_max * sizeof(float)));
    CSA2_H8_CHECK(cudaMalloc(&d_duel_e8, (size_t)T_max * sizeof(float)));

    CSA2_H8_CHECK(cudaMemcpyAsync(d_codes_soa, h_codes_soa.data(), h_codes_soa.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
    CSA2_H8_CHECK(cudaMemcpyAsync(d_scales_soa, h_scales_soa.data(), h_scales_soa.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
    CSA2_H8_CHECK(cudaMemcpyAsync(d_e8_codes_soa, h_e8_codes_soa.data(), h_e8_codes_soa.size(), cudaMemcpyHostToDevice, stream));
    CSA2_H8_CHECK(cudaMemcpyAsync(d_q2_lut, h_q2_lut.data(), h_q2_lut.size() * sizeof(uint2), cudaMemcpyHostToDevice, stream));

    const uint32_t duel_threads = 256u;
    const uint32_t duel_grid = (T_max + duel_threads - 1u) / duel_threads;
    float h8_lut_ms = h8_time_ms(stream, [&]() {
        xeno_duel_h8_lut_2kib_kernel<<<duel_grid, duel_threads, 0, stream>>>(
            d_codes_soa, d_scales_soa, d_lut, d_qn, T_max, d_duel_h8
        );
    }, 10, 50);
    float q2_lut256_ms = h8_time_ms(stream, [&]() {
        xeno_duel_q2_lut256_half2_kernel<<<duel_grid, duel_threads, 0, stream>>>(
            d_codes_soa, d_scales_soa, d_q2_lut, d_qn, T_max, d_duel_q2
        );
    }, 10, 50);
    float e8_ana_ms = h8_time_ms(stream, [&]() {
        xeno_duel_e8_branchless_kernel<<<duel_grid, duel_threads, 0, stream>>>(
            d_e8_codes_soa, d_scales_soa, d_qn, T_max, d_duel_e8
        );
    }, 10, 50);

    std::vector<float> h_duel_h8(duel_check_n), h_duel_q2(duel_check_n), h_duel_e8(duel_check_n);
    std::vector<float> ref_h8(duel_check_n), ref_q2(duel_check_n), ref_e8(duel_check_n);
    CSA2_H8_CHECK(cudaMemcpyAsync(h_duel_h8.data(), d_duel_h8, duel_check_n * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CSA2_H8_CHECK(cudaMemcpyAsync(h_duel_q2.data(), d_duel_q2, duel_check_n * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CSA2_H8_CHECK(cudaMemcpyAsync(h_duel_e8.data(), d_duel_e8, duel_check_n * sizeof(float), cudaMemcpyDeviceToHost, stream));
    h8_duel_cpu_ref(
        h_codes_soa.data(), h_scales_soa.data(), h_e8_codes_soa.data(),
        h_lut.data(), h_q2_lut.data(), h_qn.data(),
        T_max, duel_check_n, ref_h8.data(), ref_q2.data(), ref_e8.data()
    );
    CSA2_H8_CHECK(cudaStreamSynchronize(stream));

    float duel_h8_err = 0.0f, duel_q2_err = 0.0f, duel_e8_err = 0.0f;
    for (uint32_t t = 0u; t < duel_check_n; ++t) {
        duel_h8_err = fmaxf(duel_h8_err, fabsf(h_duel_h8[t] - ref_h8[t]));
        duel_q2_err = fmaxf(duel_q2_err, fabsf(h_duel_q2[t] - ref_q2[t]));
        duel_e8_err = fmaxf(duel_e8_err, fabsf(h_duel_e8[t] - ref_e8[t]));
    }
    int duel_parity_pass = (duel_h8_err <= 1e-3f && duel_q2_err <= 1e-3f && duel_e8_err <= 1e-3f) ? 1 : 0;

    printf("  \"lut_vs_analytical_duel\": {\n");
    printf("    \"layout\": \"soa_coalesced\",\n");
    printf("    \"n_tokens\": %u,\n", T_max);
    printf("    \"n_blocks_8d\": %u,\n", duel_blocks);
    printf("    \"parity_tokens_checked\": %u,\n", duel_check_n);
    printf("    \"duel_h8_max_abs_err\": %.6e,\n", duel_h8_err);
    printf("    \"duel_q2_max_abs_err\": %.6e,\n", duel_q2_err);
    printf("    \"duel_e8_max_abs_err\": %.6e,\n", duel_e8_err);
    printf("    \"duel_parity_pass\": %s,\n", duel_parity_pass ? "true" : "false");
    printf("    \"h8_lut_2kib_us\": %.3f,\n", h8_lut_ms * 1000.0f);
    printf("    \"q2_lut256_half2_us\": %.3f,\n", q2_lut256_ms * 1000.0f);
    printf("    \"e8_branchless_analytical_us\": %.3f,\n", e8_ana_ms * 1000.0f);
    printf("    \"h8_vs_q2_lut256_speedup_x\": %.4f,\n", (double)q2_lut256_ms / (double)fmaxf(h8_lut_ms, 1e-9f));
    printf("    \"lut_speedup_vs_analytical_x\": %.4f\n", (double)e8_ana_ms / (double)fmaxf(h8_lut_ms, 1e-9f));
    printf("  }\n");
    printf("}\n");

    cudaFree(d_codes_soa); cudaFree(d_scales_soa); cudaFree(d_e8_codes_soa); cudaFree(d_q2_lut);
    cudaFree(d_duel_h8); cudaFree(d_duel_q2); cudaFree(d_duel_e8);
    cudaFree(d_lut); cudaFree(d_mu_c); cudaFree(d_in_nope); cudaFree(d_in_kpe);
    cudaFree(d_codes); cudaFree(d_scales); cudaFree(d_kpe_cache);
    cudaFree(d_codes_nomu); cudaFree(d_scales_nomu); cudaFree(d_kpe_nomu);
    cudaFree(d_qn); cudaFree(d_q_rot); cudaFree(d_qp);
    cudaFree(d_part_o); cudaFree(d_part_m); cudaFree(d_part_l);
    cudaFree(d_out_mu); cudaFree(d_out_nomu); cudaFree(d_act);
    cudaStreamDestroy(stream);
    return (parity_pass && duel_parity_pass) ? 0 : 1;
}
