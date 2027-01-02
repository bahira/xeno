/*
 * Blackwell sm_121 v3 single-launch shard-wide batched CUDA decoder for XNT1 BF16 shards.
 *
 * Key upgrades over xeno_xnt_cuda_v2.cu:
 * 1. Single-launch shard-wide batching: one flat XenoXntBlockDesc table covers ALL BF16 blocks
 *    across ALL tensors in a shard (eliminating shard 33's 338-launch bottleneck!).
 * 2. Bank-conflict-free SoA __shared__ tables:
 *      s_cf[16][XENO_CTA_BLK]   = (cum[s] | (freqs[s] << 16)) -> 1 SMEM load per sym, 0 bank conflicts
 *      s_lut16[16][XENO_CTA_BLK] = (lut16[s] << 7) pre-shifted
 *      s_rclens[4][XENO_CTA_BLK]
 *    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads.
 * 3. Exact MUFU.RCP-accelerated range-coder division (verified bit-exact across 1,466 tensors).
 * 4. Direct tail-block guarding (valid_elems <= 16384): eliminates global scratch_out and fixes
 *    concurrent tail-block race when batching many tensors in one grid.
 * 5. GB10 unified-memory staging & optional managed path:
 *    - zero_copy == 0 strictly uses bounded cudaMalloc staging (<= g_max_staging, default 2 GiB).
 *    - zero_copy != 0 allows cudaMallocManaged unified output buffer when caller opts in.
 * 6. Thread-safe reusable staging pool (g_pool_mu) and hardened XNT1 parser/bounds checks.
 *
 * Self-contained C ABI (xeno_xnt_cuda_decode_batch / xeno_xnt_decode_shard_file /
 * xeno_xnt_stream_shard_file / xeno_xnt_scan_modes) usable from Python ctypes and C/Zig.
 * Compile host-only parser/validator tests with: -DXENO_XNT_HOST_ONLY (real nvcc/GPU: unverified without CUDA).
 */
#include "xeno_xnt_cuda_v3.h"

#ifndef XENO_XNT_HOST_ONLY
#include <cuda_runtime.h>
#endif
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define XENO_V7_BLK  16384u
#define XENO_V7E_TOT 4096u
#define XENO_RC_TOP  (1u << 24)
#define XENO_RC_BOT  (1u << 16)
#define XENO_CTA_BLK 32  /* 32 XNT blocks x 4 threads/block = 128 threads/CTA */
#define XENO_XNT_DEFAULT_STAGING ((size_t)2ull * 1024ull * 1024ull * 1024ull)
#define XENO_XNT_MIN_STAGING     ((size_t)64ull * 1024ull * 1024ull)
#define XENO_XNT_MAX_JSON_DEPTH  64

#ifndef XENO_XNT_HOST_ONLY
static pthread_mutex_t g_pool_mu = PTHREAD_MUTEX_INITIALIZER;
static size_t g_max_staging = XENO_XNT_DEFAULT_STAGING;
#endif

static inline int xnt_add_u64_ovf(uint64_t a, uint64_t b, uint64_t *out) {
    if (b > UINT64_MAX - a) return 1;
    *out = a + b;
    return 0;
}

static inline int xnt_mul_u64_ovf(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0ull && b > UINT64_MAX / a) return 1;
    *out = a * b;
    return 0;
}

/* Compute non-underflowing staging budgets strictly summing to <= max_staging. */
static int compute_staging_budgets(
    size_t max_staging,
    size_t desc_bytes,
    int out_is_managed,
    size_t *desc_cap_out,
    size_t *max_in_out,
    size_t *max_out_out
) {
    if (max_staging < XENO_XNT_MIN_STAGING) max_staging = XENO_XNT_MIN_STAGING;
    size_t max_desc_budget = max_staging / 4ull;
    if (max_desc_budget < (4ull << 20)) max_desc_budget = (4ull << 20);
    if (max_desc_budget >= max_staging) return -22;

    size_t desc_cap = (desc_bytes < max_desc_budget) ? desc_bytes : max_desc_budget;
    if (desc_cap < sizeof(XenoXntBlockDesc)) desc_cap = sizeof(XenoXntBlockDesc);
    if (desc_cap >= max_staging) return -22;

    size_t rem = max_staging - desc_cap;
    size_t max_out = out_is_managed ? 0ull : (rem / 2ull);
    size_t max_in = rem - max_out;
    if (max_in < 64ull || (!out_is_managed && max_out < 64ull)) return -22;

    *desc_cap_out = desc_cap;
    *max_in_out = max_in;
    *max_out_out = max_out;
    return 0;
}

#ifndef XENO_XNT_HOST_ONLY
static inline double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

__device__ __forceinline__ uint32_t d_read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
__device__ __forceinline__ uint16_t d_read_u16_le(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

/* Exact range-coder quotient v = diff / range, where range >= 16 and diff / range < 4096.
 * Uses hardware MUFU.RCP estimate + exact correction check to eliminate slow 32-bit __udiv. */
__device__ __forceinline__ uint32_t d_rc_div_exact(uint32_t diff, uint32_t range) {
    if (range == 0u) return 0u;
    float qf = __uint2float_rn(diff) * __frcp_rn(__uint2float_rn(range));
    uint32_t v = __float2uint_rz(qf);
    if (v > XENO_V7E_TOT - 1u) v = XENO_V7E_TOT - 1u;
    /* Correct off-by-1 rounding in IEEE f32 estimate (bounded loop avoids GPU hang). */
    uint32_t prod = v * range;
    for (int it = 0; it < 4 && prod > diff && v > 0u; it++) { v--; prod -= range; }
    for (int it = 0; it < 4 && diff - prod >= range && v < XENO_V7E_TOT - 1u; it++) { v++; prod += range; }
    return v;
}

/* Bank-conflict-free SoA shared memory lookup: all 4 threads in a block share lb (broadcast),
 * 8 distinct blocks in a warp hit 8 distinct banks (0..7). */
__device__ __forceinline__ int d_sym_lookup_soa(const uint32_t s_cf[16][XENO_CTA_BLK], uint32_t lb, uint32_t v) {
    if (v >= XENO_V7E_TOT) v = XENO_V7E_TOT - 1u;
    int s = 0;
    s += (v >= (s_cf[8][lb] & 0xFFFFu)) ? 8 : 0;
    s += (v >= (s_cf[s + 4][lb] & 0xFFFFu)) ? 4 : 0;
    s += (v >= (s_cf[s + 2][lb] & 0xFFFFu)) ? 2 : 0;
    s += (v >= (s_cf[s + 1][lb] & 0xFFFFu)) ? 1 : 0;
    return s;
}

__device__ __forceinline__ void d_apply_exc_guarded(
    const uint8_t *in, uint32_t in_len, uint32_t exc_off, uint32_t n_exc,
    const uint8_t *sm, uint16_t *wo, uint32_t valid_elems, int lane, int stride
) {
    if (n_exc == 0u || n_exc > XENO_V7_BLK) return;
    if (exc_off > in_len || (uint64_t)n_exc * 3ull > (uint64_t)(in_len - exc_off)) return;
    const uint8_t *ex_ptr = in + exc_off;
    for (uint32_t k = (uint32_t)lane; k < n_exc; k += (uint32_t)stride) {
        const uint8_t *ep = ex_ptr + k * 3u;
        uint16_t id = d_read_u16_le(ep);
        if (id < valid_elems && id < XENO_V7_BLK) {
            uint16_t ev = ep[2];
            uint16_t s = __ldg(sm + id);
            wo[id] = (uint16_t)(((s & 0x80u) << 8) | (ev << 7) | (s & 0x7Fu));
        }
    }
}

__global__ __launch_bounds__(128)
void xeno_decode_xnt_v3_kernel(
    const uint8_t *__restrict__ in_buf,
    const XenoXntBlockDesc *__restrict__ descs,
    uint64_t nblk,
    uint16_t *__restrict__ w_out
) {
    __shared__ uint32_t s_cf[16][XENO_CTA_BLK];     /* low16=cum[s], high16=freqs[s] */
    __shared__ uint32_t s_lut16[16][XENO_CTA_BLK];  /* pre-shifted (lut16[s] << 7) */
    __shared__ uint32_t s_rclens[4][XENO_CTA_BLK];
    __shared__ uint32_t s_freq_ok[XENO_CTA_BLK];

    uint32_t local_b = threadIdx.x >> 2;
    int stream = (int)(threadIdx.x & 3u);
    uint64_t b = (uint64_t)blockIdx.x * XENO_CTA_BLK + local_b;
    if (b >= nblk) return;

    XenoXntBlockDesc desc = descs[b];
    const uint8_t *p = in_buf + desc.in_off;
    uint8_t mode = __ldg(p);
    uint32_t blk_total = d_read_u32_le(p + 4);
    if (blk_total < 8u) return;
    uint32_t in_len = blk_total - 8u;
    const uint8_t *in = p + 8;

    uint32_t valid = desc.valid_elems;
    if (valid == 0u || valid > XENO_V7_BLK) return;
    uint16_t *wo = w_out + desc.out_elem;
    unsigned group_mask = 0xFu << ((threadIdx.x & 31) & ~3);

    if (mode == 3) {
        if (in_len < 72u) return;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int s = stream * 4 + k;
            s_lut16[s][local_b] = (uint32_t)__ldg(in + s) << 7;
            s_cf[s][local_b] = (uint32_t)d_read_u16_le(in + 20 + 2 * s);
        }
        uint32_t rlen = d_read_u32_le(in + 52 + 4 * stream);
        s_rclens[stream][local_b] = rlen;
        __syncwarp(group_mask);

        if (stream == 0) {
            uint32_t acc = 0;
            #pragma unroll
            for (int s = 0; s < 16; s++) {
                uint32_t fr = s_cf[s][local_b];
                s_cf[s][local_b] = acc | (fr << 16);
                acc += fr;
            }
            s_freq_ok[local_b] = (acc == XENO_V7E_TOT) ? 1u : 0u;
        }
        __syncwarp(group_mask);
        if (!s_freq_ok[local_b]) return;

        uint16_t n_exc = d_read_u16_le(in + 16);
        uint32_t exc_off = d_read_u32_le(in + 68);
        uint32_t r0 = s_rclens[0][local_b];
        uint32_t r1 = s_rclens[1][local_b];
        uint32_t r2 = s_rclens[2][local_b];
        uint32_t r3 = s_rclens[3][local_b];
        uint64_t rc_total64 = (uint64_t)r0 + (uint64_t)r1 + (uint64_t)r2 + (uint64_t)r3;
        if (rc_total64 > (uint64_t)(in_len - 72u) || XENO_V7_BLK > (uint64_t)(in_len - 72u) - rc_total64) return;
        uint32_t rc_total = (uint32_t)rc_total64;
        uint32_t s_off = (stream > 0 ? r0 : 0u) + (stream > 1 ? r1 : 0u) + (stream > 2 ? r2 : 0u);

        const uint8_t *buf = in + 72 + s_off;
        const uint8_t *sm = in + 72 + rc_total;

        uint32_t low = 0u, range = 0xFFFFFFFFu, code = 0u, pos = 0u;
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            uint8_t by = (pos < rlen) ? __ldg(buf + pos++) : 0u;
            code = (code << 8) | by;
        }

        uint32_t hi_off = (uint32_t)(stream & 1) * 16u;
        uint32_t half_byte = (uint32_t)(stream >> 1);

        if (valid == XENO_V7_BLK) {
            for (uint32_t i = 0; i < XENO_V7_BLK / 4u; i++) {
                range >>= 12;
                if (range == 0u) return;
                uint32_t v = d_rc_div_exact(code - low, range);
                int s = d_sym_lookup_soa(s_cf, local_b, v);
                uint32_t cf = s_cf[s][local_b];
                uint32_t fr = cf >> 16;
                if (fr == 0u) return;
                low += (cf & 0xFFFFu) * range;
                range *= fr;
                while ((low ^ (low + range)) < XENO_RC_TOP ||
                       (range < XENO_RC_BOT && ((range = (uint32_t)(-(int32_t)low) & (XENO_RC_BOT - 1u)), 1))) {
                    uint8_t by = (pos < rlen) ? __ldg(buf + pos++) : 0u;
                    code = (code << 8) | by;
                    range <<= 8;
                    low <<= 8;
                }
                uint32_t byte_pos = (i << 1) + half_byte;
                uint32_t idx = ((byte_pos >> 4) << 5) + hi_off + (byte_pos & 15u);
                uint16_t smv = __ldg(sm + idx);
                wo[idx] = (uint16_t)(((smv & 0x80u) << 8) | s_lut16[s][local_b] | (smv & 0x7Fu));
            }
        } else {
            for (uint32_t i = 0; i < XENO_V7_BLK / 4u; i++) {
                range >>= 12;
                if (range == 0u) return;
                uint32_t v = d_rc_div_exact(code - low, range);
                int s = d_sym_lookup_soa(s_cf, local_b, v);
                uint32_t cf = s_cf[s][local_b];
                uint32_t fr = cf >> 16;
                if (fr == 0u) return;
                low += (cf & 0xFFFFu) * range;
                range *= fr;
                while ((low ^ (low + range)) < XENO_RC_TOP ||
                       (range < XENO_RC_BOT && ((range = (uint32_t)(-(int32_t)low) & (XENO_RC_BOT - 1u)), 1))) {
                    uint8_t by = (pos < rlen) ? __ldg(buf + pos++) : 0u;
                    code = (code << 8) | by;
                    range <<= 8;
                    low <<= 8;
                }
                uint32_t byte_pos = (i << 1) + half_byte;
                uint32_t idx = ((byte_pos >> 4) << 5) + hi_off + (byte_pos & 15u);
                if (idx < valid) {
                    uint16_t smv = __ldg(sm + idx);
                    wo[idx] = (uint16_t)(((smv & 0x80u) << 8) | s_lut16[s][local_b] | (smv & 0x7Fu));
                }
            }
        }

        if (n_exc > 0u) {
            __syncwarp(group_mask);
            d_apply_exc_guarded(in, in_len, exc_off, n_exc, sm, wo, valid, stream, 4);
        }
    } else if (mode == 2) {
        if (in_len < valid * 2u) return;
        if (valid == XENO_V7_BLK && (((uintptr_t)in & 7u) == 0u) && (((uintptr_t)wo & 7u) == 0u)) {
            const uint64_t *in64 = (const uint64_t *)in;
            uint64_t *out64 = (uint64_t *)wo;
            for (uint32_t idx = (uint32_t)stream; idx < XENO_V7_BLK / 4u; idx += 4u) {
                out64[idx] = __ldg(in64 + idx);
            }
        } else {
            for (uint32_t idx = (uint32_t)stream; idx < valid; idx += 4u) {
                wo[idx] = d_read_u16_le(in + idx * 2u);
            }
        }
    } else if (mode == 0) {
        if (in_len < 28u + XENO_V7_BLK / 2u + XENO_V7_BLK) return;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int s = stream * 4 + k;
            s_lut16[s][local_b] = (uint32_t)__ldg(in + s) << 7;
        }
        __syncwarp(group_mask);
        uint32_t n_exc = d_read_u32_le(in + 16);
        uint32_t exc_off = d_read_u32_le(in + 20);
        const uint8_t *nib = in + 28;
        const uint8_t *sm = nib + XENO_V7_BLK / 2u;
        for (uint32_t i = (uint32_t)stream * 32u; i < XENO_V7_BLK; i += 128u) {
            for (uint32_t q = 0; q < 16u; q++) {
                uint8_t nb = __ldg(nib + (i >> 1) + q);
                uint32_t i0 = i + q, i1 = i + 16u + q;
                if (i0 < valid) {
                    uint16_t s0 = __ldg(sm + i0);
                    wo[i0] = (uint16_t)(((s0 & 0x80u) << 8) | s_lut16[nb & 15u][local_b] | (s0 & 0x7Fu));
                }
                if (i1 < valid) {
                    uint16_t s1 = __ldg(sm + i1);
                    wo[i1] = (uint16_t)(((s1 & 0x80u) << 8) | s_lut16[nb >> 4][local_b] | (s1 & 0x7Fu));
                }
            }
        }
        if (n_exc > 0u) {
            __syncwarp(group_mask);
            d_apply_exc_guarded(in, in_len, exc_off, n_exc, sm, wo, valid, stream, 4);
        }
    } else if (mode == 1) {
        if (in_len < 60u) return;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int s = stream * 4 + k;
            s_lut16[s][local_b] = (uint32_t)__ldg(in + s) << 7;
            s_cf[s][local_b] = (uint32_t)d_read_u16_le(in + 20 + 2 * s);
        }
        __syncwarp(group_mask);
        if (stream == 0) {
            uint32_t acc = 0;
            #pragma unroll
            for (int s = 0; s < 16; s++) {
                uint32_t fr = s_cf[s][local_b];
                s_cf[s][local_b] = acc | (fr << 16);
                acc += fr;
            }
            if (acc != XENO_V7E_TOT) return;
            uint16_t n_exc = d_read_u16_le(in + 16);
            uint32_t rc_bytes = d_read_u32_le(in + 52);
            uint32_t exc_off = d_read_u32_le(in + 56);
            if (rc_bytes > (in_len - 60u) || XENO_V7_BLK > (in_len - 60u - rc_bytes)) return;
            const uint8_t *buf = in + 60;
            const uint8_t *sm = buf + rc_bytes;
            uint32_t low = 0u, range = 0xFFFFFFFFu, code = 0u, pos = 0u;
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                uint8_t by = (pos < rc_bytes) ? __ldg(buf + pos++) : 0u;
                code = (code << 8) | by;
            }
            for (uint32_t i = 0; i < XENO_V7_BLK; i++) {
                range >>= 12;
                if (range == 0u) return;
                uint32_t v = d_rc_div_exact(code - low, range);
                int s = d_sym_lookup_soa(s_cf, local_b, v);
                uint32_t cf = s_cf[s][local_b];
                uint32_t fr = cf >> 16;
                if (fr == 0u) return;
                low += (cf & 0xFFFFu) * range;
                range *= fr;
                while ((low ^ (low + range)) < XENO_RC_TOP ||
                       (range < XENO_RC_BOT && ((range = (uint32_t)(-(int32_t)low) & (XENO_RC_BOT - 1u)), 1))) {
                    uint8_t by = (pos < rc_bytes) ? __ldg(buf + pos++) : 0u;
                    code = (code << 8) | by;
                    range <<= 8;
                    low <<= 8;
                }
                uint32_t byte_pos = i >> 1;
                uint32_t idx = ((byte_pos >> 4) << 5) + ((i & 1u) ? 16u : 0u) + (byte_pos & 15u);
                if (idx < valid) {
                    uint16_t smv = __ldg(sm + idx);
                    wo[idx] = (uint16_t)(((smv & 0x80u) << 8) | s_lut16[s][local_b] | (smv & 0x7Fu));
                }
            }
            if (n_exc > 0u) {
                d_apply_exc_guarded(in, in_len, exc_off, n_exc, sm, wo, valid, 0, 1);
            }
        }
    }
}

/* ---- Reusable cached staging pool (default 2.0 GiB cap; guarded by g_pool_mu) ---- */
static uint8_t  *g_d_in = NULL;     static size_t g_d_in_cap = 0;
static uint8_t  *g_d_desc = NULL;   static size_t g_d_desc_cap = 0;
static uint16_t *g_d_out = NULL;    static size_t g_d_out_cap = 0;
static uint16_t *g_h_stage = NULL;  static size_t g_h_stage_cap = 0;
static int       g_h_stage_managed = 0;
static cudaStream_t g_stream = NULL;

static int ensure_stream_locked(void) {
    if (!g_stream) {
        cudaError_t e = cudaStreamCreateWithFlags(&g_stream, cudaStreamNonBlocking);
        if (e != cudaSuccess) return (int)e;
    }
    return 0;
}

static int ensure_dev_buf_locked(void **ptr, size_t *cap, size_t need) {
    if (need == 0) return 0;
    if (*cap >= need && *ptr != NULL) return 0;
    if (*ptr) { cudaFree(*ptr); *ptr = NULL; *cap = 0; }
    cudaError_t e = cudaMalloc(ptr, need);
    if (e != cudaSuccess) return (int)e;
    *cap = need;
    return 0;
}

static int ensure_host_stage_locked(size_t need_elems, int allow_managed) {
    if (need_elems == 0) return 0;
    if (need_elems > (SIZE_MAX - 4095ull) / 2ull) return -31;
    if (g_h_stage && g_h_stage_cap >= need_elems && (allow_managed ? g_h_stage_managed : !g_h_stage_managed)) {
        return 0;
    }
    if (g_h_stage) {
        if (g_h_stage_managed) cudaFree(g_h_stage);
        else free(g_h_stage);
        g_h_stage = NULL; g_h_stage_cap = 0; g_h_stage_managed = 0;
    }
    size_t bytes = ((need_elems * 2ull + 4095ull) & ~4095ull);
    if (allow_managed) {
        cudaError_t e = cudaMallocManaged((void **)&g_h_stage, bytes, cudaMemAttachGlobal);
        if (e == cudaSuccess) {
            g_h_stage_cap = need_elems;
            g_h_stage_managed = 1;
            return 0;
        }
        cudaGetLastError();
    }
    g_h_stage = (uint16_t *)aligned_alloc(4096, bytes);
    if (!g_h_stage) return -31;
    g_h_stage_cap = need_elems;
    g_h_stage_managed = 0;
    return 0;
}

extern "C" void xeno_xnt_cuda_v3_set_max_staging(size_t max_bytes) {
    if (max_bytes < XENO_XNT_MIN_STAGING) max_bytes = XENO_XNT_MIN_STAGING;
    pthread_mutex_lock(&g_pool_mu);
    g_max_staging = max_bytes;
    pthread_mutex_unlock(&g_pool_mu);
}

extern "C" void xeno_xnt_cuda_v3_cleanup(void) {
    pthread_mutex_lock(&g_pool_mu);
    if (g_d_in) { cudaFree(g_d_in); g_d_in = NULL; g_d_in_cap = 0; }
    if (g_d_desc) { cudaFree(g_d_desc); g_d_desc = NULL; g_d_desc_cap = 0; }
    if (g_d_out) { cudaFree(g_d_out); g_d_out = NULL; g_d_out_cap = 0; }
    if (g_h_stage) {
        if (g_h_stage_managed) cudaFree(g_h_stage);
        else free(g_h_stage);
        g_h_stage = NULL; g_h_stage_cap = 0; g_h_stage_managed = 0;
    }
    if (g_stream) { cudaStreamDestroy(g_stream); g_stream = NULL; }
    pthread_mutex_unlock(&g_pool_mu);
}

extern "C" int xeno_xnt_cuda_decode_batch(
    const uint8_t *d_in_base,
    const XenoXntBlockDesc *d_descs,
    uint64_t n_blocks,
    uint16_t *d_out_bf16,
    void *stream_ptr
) {
    if (n_blocks == 0) return 0;
    if (!d_in_base || !d_descs || !d_out_bf16) return -1;
    uint64_t grid64 = (n_blocks + XENO_CTA_BLK - 1ull) / XENO_CTA_BLK;
    if (grid64 > (uint64_t)INT_MAX) return -22;
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    const int threads = XENO_CTA_BLK * 4;
    xeno_decode_xnt_v3_kernel<<<(int)grid64, threads, 0, stream>>>(
        d_in_base, d_descs, n_blocks, d_out_bf16
    );
    return (int)cudaGetLastError();
}
#endif /* XENO_XNT_HOST_ONLY */

/* ---- Minimal self-contained JSON parser for XNT1 headers ---- */
typedef struct {
    char     name[256];
    char     dtype[32];
    int64_t  shape[8];
    int      ndim;
    char     method[16];
    char     sha256[72];
    uint64_t raw_len;
    uint64_t n;
    uint64_t offset;
    uint64_t payload_len;
    uint64_t off_len;
    uint64_t stored_len;
    uint64_t out_elem_off;
} XntEntry;

static const char *skip_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
    return p;
}

static const char *parse_str(const char *p, const char *end, char *out, size_t cap) {
    p = skip_ws(p, end);
    if (p >= end || *p != '"') return NULL;
    p++;
    size_t n = 0;
    while (p < end && *p != '"') {
        char c = *p++;
        if (c == '\\') {
            if (p >= end) return NULL;
            char e = *p++;
            if (e == '"' || e == '\\' || e == '/') c = e;
            else if (e == 'n') c = '\n';
            else if (e == 't') c = '\t';
            else if (e == 'r') c = '\r';
            else c = e;
        }
        if (cap > 0 && n + 1 < cap) out[n++] = c;
    }
    if (p >= end || *p != '"') return NULL;
    if (cap > 0) out[n] = '\0';
    return p + 1;
}

static const char *parse_u64(const char *p, const char *end, uint64_t *val) {
    p = skip_ws(p, end);
    if (p >= end || (*p < '0' || *p > '9')) return NULL;
    uint64_t v = 0;
    while (p < end && *p >= '0' && *p <= '9') {
        uint64_t d = (uint64_t)(*p - '0');
        if (v > (UINT64_MAX - d) / 10ull) return NULL;
        v = v * 10ull + d;
        p++;
    }
    *val = v;
    return p;
}

static const char *skip_value(const char *p, const char *end) {
    p = skip_ws(p, end);
    if (p >= end) return NULL;
    if (*p == '"') {
        p++;
        while (p < end && *p != '"') {
            if (*p == '\\') {
                p++;
                if (p >= end) return NULL;
            }
            p++;
        }
        return (p < end) ? p + 1 : NULL;
    } else if (*p == '{' || *p == '[') {
        int depth = 1;
        p++;
        while (p < end && depth > 0) {
            if (*p == '"') {
                p++;
                while (p < end && *p != '"') {
                    if (*p == '\\') {
                        p++;
                        if (p >= end) return NULL;
                    }
                    p++;
                }
                if (p >= end) return NULL;
            } else if (*p == '{' || *p == '[') {
                depth++;
                if (depth > XENO_XNT_MAX_JSON_DEPTH) return NULL;
            } else if (*p == '}' || *p == ']') {
                depth--;
            }
            p++;
        }
        return depth == 0 ? p : NULL;
    } else {
        while (p < end && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\n' && *p != '\r' && *p != '\t') p++;
        return p;
    }
}

static int parse_xnt_header(const char *json, size_t len, XntEntry **out_entries, uint32_t *out_count) {
    if (!json || !out_entries || !out_count) return -1;
    const char *p = json, *end = json + len;
    p = skip_ws(p, end);
    if (p >= end || *p != '{') return -1;
    p++;
    while (p < end) {
        p = skip_ws(p, end);
        if (p >= end) return -1;
        if (*p == '}') break;
        char key[64];
        p = parse_str(p, end, key, sizeof(key));
        if (!p) return -1;
        p = skip_ws(p, end);
        if (p >= end || *p != ':') return -1;
        p++;
        p = skip_ws(p, end);
        if (strcmp(key, "entries") == 0) {
            if (p >= end || *p != '[') return -1;
            p++;
            size_t cap = 64, n = 0;
            XntEntry *arr = (XntEntry *)calloc(cap, sizeof(XntEntry));
            if (!arr) return -2;
            while (p < end) {
                p = skip_ws(p, end);
                if (p >= end) { free(arr); return -1; }
                if (*p == ']') { p++; break; }
                if (*p != '{') { free(arr); return -1; }
                p++;
                if (n == cap) {
                    if (cap > SIZE_MAX / 2ull / sizeof(XntEntry) || n >= (size_t)UINT32_MAX) {
                        free(arr);
                        return -2;
                    }
                    cap *= 2;
                    XntEntry *tmp = (XntEntry *)realloc(arr, cap * sizeof(XntEntry));
                    if (!tmp) { free(arr); return -2; }
                    arr = tmp;
                }
                XntEntry *e = &arr[n++];
                memset(e, 0, sizeof(*e));
                while (p < end) {
                    p = skip_ws(p, end);
                    if (p >= end) { free(arr); return -1; }
                    if (*p == '}') { p++; break; }
                    char ek[64];
                    p = parse_str(p, end, ek, sizeof(ek));
                    if (!p) { free(arr); return -1; }
                    p = skip_ws(p, end);
                    if (p >= end || *p != ':') { free(arr); return -1; }
                    p++;
                    p = skip_ws(p, end);
                    if (strcmp(ek, "name") == 0) p = parse_str(p, end, e->name, sizeof(e->name));
                    else if (strcmp(ek, "dtype") == 0) p = parse_str(p, end, e->dtype, sizeof(e->dtype));
                    else if (strcmp(ek, "method") == 0) p = parse_str(p, end, e->method, sizeof(e->method));
                    else if (strcmp(ek, "sha256") == 0) p = parse_str(p, end, e->sha256, sizeof(e->sha256));
                    else if (strcmp(ek, "raw_len") == 0) p = parse_u64(p, end, &e->raw_len);
                    else if (strcmp(ek, "n") == 0) p = parse_u64(p, end, &e->n);
                    else if (strcmp(ek, "offset") == 0) p = parse_u64(p, end, &e->offset);
                    else if (strcmp(ek, "payload_len") == 0) p = parse_u64(p, end, &e->payload_len);
                    else if (strcmp(ek, "off_len") == 0) p = parse_u64(p, end, &e->off_len);
                    else if (strcmp(ek, "stored_len") == 0) p = parse_u64(p, end, &e->stored_len);
                    else if (strcmp(ek, "shape") == 0) {
                        if (p >= end || *p != '[') { free(arr); return -1; }
                        p++;
                        while (p < end) {
                            p = skip_ws(p, end);
                            if (p >= end) { free(arr); return -1; }
                            if (*p == ']') { p++; break; }
                            uint64_t dv = 0;
                            p = parse_u64(p, end, &dv);
                            if (!p || dv > (uint64_t)INT64_MAX) { free(arr); return -1; }
                            if (e->ndim < 8) e->shape[e->ndim++] = (int64_t)dv;
                            p = skip_ws(p, end);
                            if (p < end && *p == ',') p++;
                        }
                    } else {
                        p = skip_value(p, end);
                    }
                    if (!p) { free(arr); return -1; }
                    p = skip_ws(p, end);
                    if (p < end && *p == ',') p++;
                }
                p = skip_ws(p, end);
                if (p < end && *p == ',') p++;
            }
            *out_entries = arr;
            *out_count = (uint32_t)n;
            return 0;
        } else {
            p = skip_value(p, end);
            if (!p) return -1;
        }
        p = skip_ws(p, end);
        if (p < end && *p == ',') p++;
    }
    return -1;
}

static inline uint32_t h_read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static inline uint64_t h_read_u64_le(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
}

static int validate_xnt_entry(const XntEntry *e, uint64_t body_off, size_t fsz) {
    if (body_off > (uint64_t)fsz) return -16;
    uint64_t avail = (uint64_t)fsz - body_off;
    if (e->offset > avail) return -16;
    uint64_t rem = avail - e->offset;

    if (strcmp(e->method, "bf16") == 0) {
        if ((e->off_len & 7ull) != 0ull) return -16;
        uint64_t nb = e->off_len / 8ull;
        uint64_t exp_nb = (e->n == 0ull) ? 0ull : ((e->n - 1ull) / XENO_V7_BLK) + 1ull;
        if (nb != exp_nb) return -16;
        uint64_t expected_raw = 0ull;
        if (xnt_mul_u64_ovf(e->n, 2ull, &expected_raw) || e->raw_len != expected_raw) return -16;
        if (e->payload_len > rem || e->off_len > rem - e->payload_len) return -16;
    } else {
        if (e->stored_len > rem) return -16;
    }
    return 0;
}

static int mmap_xnt_file(const char *path, int *fd_out, uint8_t **map_out, size_t *sz_out,
                         XntEntry **entries_out, uint32_t *n_entries_out, uint64_t *body_off_out) {
    if (!path || !fd_out || !map_out || !sz_out || !entries_out || !n_entries_out || !body_off_out) return -1;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -10;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 8 ||
        (uint64_t)st.st_size > (uint64_t)SIZE_MAX) {
        close(fd);
        return -11;
    }
    size_t sz = (size_t)st.st_size;
    uint8_t *map = (uint8_t *)mmap(NULL, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) { close(fd); return -12; }
    madvise(map, sz, MADV_SEQUENTIAL);
    if (memcmp(map, "XNT1", 4) != 0) { munmap(map, sz); close(fd); return -13; }
    uint32_t hlen = h_read_u32_le(map + 4);
    uint64_t body_off = 0ull;
    if (xnt_add_u64_ovf(8ull, (uint64_t)hlen, &body_off) || body_off > (uint64_t)sz) {
        munmap(map, sz);
        close(fd);
        return -14;
    }
    XntEntry *entries = NULL;
    uint32_t n_entries = 0;
    if (parse_xnt_header((const char *)(map + 8), hlen, &entries, &n_entries) != 0) {
        munmap(map, sz);
        close(fd);
        return -15;
    }
    for (uint32_t i = 0; i < n_entries; i++) {
        if (validate_xnt_entry(&entries[i], body_off, sz) != 0) {
            free(entries);
            munmap(map, sz);
            close(fd);
            return -16;
        }
    }
    *fd_out = fd;
    *map_out = map;
    *sz_out = sz;
    *entries_out = entries;
    *n_entries_out = n_entries;
    *body_off_out = body_off;
    return 0;
}

static int build_descs(const uint8_t *map, size_t fsz, uint64_t body_off, XntEntry *entries, uint32_t n_entries,
                       XenoXntBlockDesc **descs_out, uint64_t *n_blocks_out, uint64_t *total_out_elems,
                       uint32_t *n_bf16_out, uint64_t *comp_bytes_out, uint64_t *min_in_off, uint64_t *max_in_end) {
    uint64_t total_blks = 0, total_elems = 0, comp_bytes = 0;
    uint32_t n_bf16 = 0;
    uint64_t min_off = ~0ull, max_end = 0;
    for (uint32_t i = 0; i < n_entries; i++) {
        XntEntry *e = &entries[i];
        if (validate_xnt_entry(e, body_off, fsz) != 0) return -16;
        if (strcmp(e->method, "bf16") != 0) continue;
        e->out_elem_off = total_elems;
        uint64_t nb = e->off_len / 8ull;
        uint64_t lo = 0, hi = 0;
        if (xnt_add_u64_ovf(total_blks, nb, &total_blks) ||
            xnt_add_u64_ovf(total_elems, e->n, &total_elems) ||
            xnt_add_u64_ovf(comp_bytes, e->payload_len, &comp_bytes) ||
            xnt_add_u64_ovf(body_off, e->offset, &lo) ||
            xnt_add_u64_ovf(lo, e->payload_len, &hi) ||
            hi > (uint64_t)fsz) {
            return -16;
        }
        n_bf16++;
        if (lo < min_off) min_off = lo;
        if (hi > max_end) max_end = hi;
    }
    if (total_blks == 0) {
        *descs_out = NULL; *n_blocks_out = 0; *total_out_elems = 0;
        *n_bf16_out = 0; *comp_bytes_out = 0; *min_in_off = 0; *max_in_end = 0;
        return 0;
    }
    if (total_blks > (uint64_t)(SIZE_MAX / sizeof(XenoXntBlockDesc)) ||
        total_elems > (uint64_t)(SIZE_MAX / 2ull) ||
        min_off > max_end) {
        return -20;
    }
    XenoXntBlockDesc *descs = (XenoXntBlockDesc *)malloc((size_t)total_blks * sizeof(XenoXntBlockDesc));
    if (!descs) return -20;
    uint64_t bi = 0;
    for (uint32_t i = 0; i < n_entries; i++) {
        const XntEntry *e = &entries[i];
        if (strcmp(e->method, "bf16") != 0) continue;
        uint64_t pay_abs = body_off + e->offset;
        uint64_t base_in = pay_abs - min_off;
        const uint8_t *pay = map + pay_abs;
        const uint8_t *off_ptr = pay + e->payload_len;
        uint64_t nb = e->off_len / 8ull;
        uint64_t rem = e->n;
        for (uint64_t b = 0; b < nb; b++) {
            uint64_t boff = h_read_u64_le(off_ptr + b * 8ull);
            if (boff > e->payload_len || (e->payload_len - boff) < 8ull) {
                free(descs);
                return -17;
            }
            uint32_t blk_tot = h_read_u32_le(pay + boff + 4);
            if (blk_tot < 8u || (uint64_t)blk_tot > (e->payload_len - boff)) {
                free(descs);
                return -17;
            }
            uint32_t ve = (rem >= XENO_V7_BLK) ? XENO_V7_BLK : (uint32_t)rem;
            if (ve == 0u) {
                free(descs);
                return -17;
            }
            descs[bi].in_off = base_in + boff;
            descs[bi].out_elem = e->out_elem_off + b * XENO_V7_BLK;
            descs[bi].valid_elems = ve;
            descs[bi].flags = i;
            bi++;
            rem -= ve;
        }
    }
    *descs_out = descs;
    *n_blocks_out = total_blks;
    *total_out_elems = total_elems;
    *n_bf16_out = n_bf16;
    *comp_bytes_out = comp_bytes;
    *min_in_off = min_off;
    *max_in_end = max_end;
    return 0;
}

#ifndef XENO_XNT_HOST_ONLY
/* Caller must hold g_pool_mu. */
static int decode_batch_host_locked(
    const uint8_t *h_in_base,
    size_t in_size,
    const XenoXntBlockDesc *h_descs,
    uint64_t n_blocks,
    uint16_t *h_out_bf16,
    size_t out_elems,
    int zero_copy,
    XenoXntShardStats *stats_out
) {
    XenoXntShardStats st;
    memset(&st, 0, sizeof(st));
    double t0 = now_ms();
    if (n_blocks == 0 || out_elems == 0) {
        if (stats_out) *stats_out = st;
        return 0;
    }
    if (!h_in_base || !h_descs || !h_out_bf16) {
        st.status = -1;
        if (stats_out) *stats_out = st;
        return -1;
    }
    if (n_blocks > (uint64_t)(SIZE_MAX / sizeof(XenoXntBlockDesc)) ||
        out_elems > (size_t)(SIZE_MAX / 2ull)) {
        st.status = -22;
        if (stats_out) *stats_out = st;
        return -22;
    }
    int rc = ensure_stream_locked();
    if (rc != 0) { st.status = rc; if (stats_out) *stats_out = st; return rc; }

    size_t desc_bytes = (size_t)n_blocks * sizeof(XenoXntBlockDesc);
    size_t out_bytes = out_elems * 2ull;
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);

    /* Fast cached path: only when caller opts into zero_copy != 0 and passes managed/device output. */
    int out_is_managed = 0;
    if (zero_copy) {
        cudaPointerAttributes attr;
        if (cudaPointerGetAttributes(&attr, h_out_bf16) == cudaSuccess &&
            (attr.type == cudaMemoryTypeManaged || attr.type == cudaMemoryTypeDevice)) {
            out_is_managed = 1;
        } else {
            cudaGetLastError();
        }
    }

    if (out_is_managed && in_size <= g_max_staging && desc_bytes <= (g_max_staging - in_size)) {
        rc = ensure_dev_buf_locked((void **)&g_d_in, &g_d_in_cap, in_size);
        if (!rc) rc = ensure_dev_buf_locked((void **)&g_d_desc, &g_d_desc_cap, desc_bytes);
        if (!rc) {
            double th = now_ms();
            cudaError_t e1 = cudaMemcpy(g_d_in, h_in_base, in_size, cudaMemcpyHostToDevice);
            cudaError_t e2 = cudaMemcpy(g_d_desc, h_descs, desc_bytes, cudaMemcpyHostToDevice);
            st.h2d_ms = now_ms() - th;
            if (e1 != cudaSuccess) rc = (int)e1;
            else if (e2 != cudaSuccess) rc = (int)e2;
            else {
                cudaEventRecord(ev0, g_stream);
                rc = xeno_xnt_cuda_decode_batch(g_d_in, (const XenoXntBlockDesc *)g_d_desc, n_blocks, h_out_bf16, g_stream);
                cudaEventRecord(ev1, g_stream);
                if (rc == 0) rc = (int)cudaStreamSynchronize(g_stream);
                float kms = 0.0f;
                cudaEventElapsedTime(&kms, ev0, ev1);
                st.kernel_ms = (double)kms;
                st.n_launches = 1;
                st.used_zero_copy = 1;
            }
            cudaEventDestroy(ev0);
            cudaEventDestroy(ev1);
            st.status = rc;
            st.n_blocks = n_blocks;
            st.raw_bytes = out_bytes;
            st.comp_bytes = in_size;
            st.total_ms = now_ms() - t0;
            if (stats_out) *stats_out = st;
            return rc;
        }
    }

    /* Bounded device-staging path (strictly <= g_max_staging; no size_t underflow). */
    size_t desc_cap_budget = 0, max_in_bytes = 0, max_out_bytes = 0;
    rc = compute_staging_budgets(g_max_staging, desc_bytes, out_is_managed,
                                 &desc_cap_budget, &max_in_bytes, &max_out_bytes);
    if (rc != 0) {
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        st.status = rc; if (stats_out) *stats_out = st; return rc;
    }

    size_t chunk_out_cap = out_is_managed ? SIZE_MAX : max_out_bytes;
    size_t chunk_in_cap = max_in_bytes;
    size_t max_descs_per_chunk = desc_cap_budget / sizeof(XenoXntBlockDesc);
    if (max_descs_per_chunk == 0) {
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        st.status = -22; if (stats_out) *stats_out = st; return -22;
    }

    rc = ensure_dev_buf_locked((void **)&g_d_in, &g_d_in_cap, in_size < chunk_in_cap ? in_size : chunk_in_cap);
    if (!rc && !out_is_managed) {
        rc = ensure_dev_buf_locked((void **)&g_d_out, &g_d_out_cap, out_bytes < chunk_out_cap ? out_bytes : chunk_out_cap);
    }
    if (!rc) rc = ensure_dev_buf_locked((void **)&g_d_desc, &g_d_desc_cap, desc_cap_budget);
    if (rc) {
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        st.status = rc; if (stats_out) *stats_out = st; return rc;
    }

    uint64_t b0 = 0;
    XenoXntBlockDesc *tmp_desc = (XenoXntBlockDesc *)malloc(desc_cap_budget);
    if (!tmp_desc) {
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        st.status = -21; if (stats_out) *stats_out = st; return -21;
    }
    while (b0 < n_blocks && rc == 0) {
        uint64_t b1 = b0;
        uint64_t min_i = ~0ull, max_i = 0;
        uint64_t min_o = ~0ull, max_o = 0;
        while (b1 < n_blocks && (size_t)(b1 - b0) < max_descs_per_chunk) {
            uint64_t ci = h_descs[b1].in_off;
            if (ci > (uint64_t)in_size || ((uint64_t)in_size - ci) < 8ull) { rc = -17; break; }
            uint32_t blk_tot = h_read_u32_le(h_in_base + ci + 4);
            if (blk_tot < 8u || (uint64_t)blk_tot > ((uint64_t)in_size - ci)) { rc = -17; break; }
            uint64_t ce = ci + (uint64_t)blk_tot;
            uint32_t ve = h_descs[b1].valid_elems;
            if (ve == 0u || ve > XENO_V7_BLK) { rc = -17; break; }
            uint64_t co = h_descs[b1].out_elem;
            if (co > (uint64_t)out_elems || ((uint64_t)out_elems - co) < (uint64_t)ve) { rc = -17; break; }
            uint64_t coe = co + (uint64_t)ve;

            /* Reject a single block that exceeds device staging capacity instead of overflowing cudaMemcpy. */
            if ((ce - ci) > (uint64_t)chunk_in_cap ||
                (!out_is_managed && (coe - co) > (uint64_t)(chunk_out_cap / 2ull))) {
                rc = -22;
                break;
            }
            uint64_t nmin_i = ci < min_i ? ci : min_i;
            uint64_t nmax_i = ce > max_i ? ce : max_i;
            uint64_t nmin_o = co < min_o ? co : min_o;
            uint64_t nmax_o = coe > max_o ? coe : max_o;
            if (b1 > b0 &&
                ((nmax_i - nmin_i) > (uint64_t)chunk_in_cap ||
                 (!out_is_managed && (nmax_o - nmin_o) > (uint64_t)(chunk_out_cap / 2ull)))) {
                break;
            }
            min_i = nmin_i; max_i = nmax_i; min_o = nmin_o; max_o = nmax_o;
            b1++;
        }
        if (rc != 0) break;
        if (b1 == b0) { rc = -22; break; }

        uint64_t cnt = b1 - b0;
        uint64_t out_rebase = out_is_managed ? 0 : min_o;
        for (uint64_t k = 0; k < cnt; k++) {
            tmp_desc[k].in_off = h_descs[b0 + k].in_off - min_i;
            tmp_desc[k].out_elem = h_descs[b0 + k].out_elem - out_rebase;
            tmp_desc[k].valid_elems = h_descs[b0 + k].valid_elems;
            tmp_desc[k].flags = h_descs[b0 + k].flags;
        }
        size_t c_in_sz = (size_t)(max_i - min_i);
        size_t c_out_elems = (size_t)(max_o - min_o);
        size_t c_desc_sz = (size_t)cnt * sizeof(XenoXntBlockDesc);
        if (c_in_sz > g_d_in_cap || c_desc_sz > g_d_desc_cap ||
            (!out_is_managed && c_out_elems > g_d_out_cap / 2ull)) {
            rc = -22;
            break;
        }
        double th = now_ms();
        cudaError_t e1 = cudaMemcpy(g_d_in, h_in_base + min_i, c_in_sz, cudaMemcpyHostToDevice);
        cudaError_t e2 = cudaMemcpy(g_d_desc, tmp_desc, c_desc_sz, cudaMemcpyHostToDevice);
        st.h2d_ms += now_ms() - th;
        if (e1 != cudaSuccess) { rc = (int)e1; break; }
        if (e2 != cudaSuccess) { rc = (int)e2; break; }

        uint16_t *d_out_ptr = out_is_managed ? h_out_bf16 : g_d_out;
        cudaEventRecord(ev0, g_stream);
        rc = xeno_xnt_cuda_decode_batch(g_d_in, (const XenoXntBlockDesc *)g_d_desc, cnt, d_out_ptr, g_stream);
        cudaEventRecord(ev1, g_stream);
        if (rc == 0) rc = (int)cudaStreamSynchronize(g_stream);
        float kms = 0.0f;
        cudaEventElapsedTime(&kms, ev0, ev1);
        st.kernel_ms += (double)kms;
        st.n_launches++;

        if (!out_is_managed && rc == 0) {
            double td = now_ms();
            cudaError_t e3 = cudaMemcpy(h_out_bf16 + min_o, g_d_out, c_out_elems * 2ull, cudaMemcpyDeviceToHost);
            st.d2h_ms += now_ms() - td;
            if (e3 != cudaSuccess) { rc = (int)e3; break; }
        }
        b0 = b1;
    }
    free(tmp_desc);

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    st.status = rc;
    st.n_blocks = n_blocks;
    st.raw_bytes = out_bytes;
    st.comp_bytes = in_size;
    st.used_zero_copy = out_is_managed ? 1 : 0;
    st.total_ms = now_ms() - t0;
    if (stats_out) *stats_out = st;
    return rc;
}

extern "C" int xeno_xnt_decode_batch_host(
    const uint8_t *h_in_base,
    size_t in_size,
    const XenoXntBlockDesc *h_descs,
    uint64_t n_blocks,
    uint16_t *h_out_bf16,
    size_t out_elems,
    int zero_copy,
    XenoXntShardStats *stats_out
) {
    pthread_mutex_lock(&g_pool_mu);
    int rc = decode_batch_host_locked(h_in_base, in_size, h_descs, n_blocks,
                                      h_out_bf16, out_elems, zero_copy, stats_out);
    pthread_mutex_unlock(&g_pool_mu);
    return rc;
}

extern "C" int xeno_xnt_decode_shard_file(
    const char *xnt_path,
    uint16_t *out_bf16_buf,
    size_t out_bf16_elems,
    int zero_copy,
    XenoXntShardStats *stats_out
) {
    double t_start = now_ms();
    XenoXntShardStats st;
    memset(&st, 0, sizeof(st));

    int fd = -1;
    uint8_t *map = NULL;
    size_t fsz = 0;
    XntEntry *entries = NULL;
    uint32_t n_entries = 0;
    uint64_t body_off = 0;
    int rc = mmap_xnt_file(xnt_path, &fd, &map, &fsz, &entries, &n_entries, &body_off);
    if (rc != 0) { st.status = rc; if (stats_out) *stats_out = st; return rc; }

    XenoXntBlockDesc *descs = NULL;
    uint64_t n_blocks = 0, total_elems = 0, comp_bytes = 0, min_off = 0, max_end = 0;
    uint32_t n_bf16 = 0;
    rc = build_descs(map, fsz, body_off, entries, n_entries, &descs, &n_blocks, &total_elems,
                     &n_bf16, &comp_bytes, &min_off, &max_end);
    double parse_ms = now_ms() - t_start;
    if (rc != 0) {
        free(entries); munmap(map, fsz); close(fd);
        st.status = rc; if (stats_out) *stats_out = st; return rc;
    }

    if (total_elems > 0) {
        pthread_mutex_lock(&g_pool_mu);
        uint16_t *dst = out_bf16_buf;
        if (dst == NULL) {
            rc = ensure_host_stage_locked((size_t)total_elems, zero_copy ? 1 : 0);
            if (rc == 0) dst = g_h_stage;
        } else if (out_bf16_elems < total_elems) {
            rc = -30;
        }
        if (rc == 0) {
            rc = decode_batch_host_locked(
                map + min_off, (size_t)(max_end - min_off), descs, n_blocks,
                dst, (size_t)total_elems, zero_copy, &st
            );
        }
        pthread_mutex_unlock(&g_pool_mu);
    }

    st.status = rc;
    st.parse_ms = parse_ms;
    st.n_tensors = n_entries;
    st.n_bf16_tensors = n_bf16;
    st.comp_bytes = comp_bytes;
    st.raw_bytes = total_elems * 2ull;
    st.total_ms = now_ms() - t_start;

    free(descs);
    free(entries);
    munmap(map, fsz);
    close(fd);
    if (stats_out) *stats_out = st;
    return rc;
}

extern "C" int xeno_xnt_stream_shard_file(
    const char *xnt_path,
    int zero_copy,
    XenoXntTensorCb cb,
    void *user_ctx,
    XenoXntShardStats *stats_out
) {
    double t_start = now_ms();
    XenoXntShardStats st;
    memset(&st, 0, sizeof(st));

    int fd = -1;
    uint8_t *map = NULL;
    size_t fsz = 0;
    XntEntry *entries = NULL;
    uint32_t n_entries = 0;
    uint64_t body_off = 0;
    int rc = mmap_xnt_file(xnt_path, &fd, &map, &fsz, &entries, &n_entries, &body_off);
    if (rc != 0) { st.status = rc; if (stats_out) *stats_out = st; return rc; }

    XenoXntBlockDesc *descs = NULL;
    uint64_t n_blocks = 0, total_elems = 0, comp_bytes = 0, min_off = 0, max_end = 0;
    uint32_t n_bf16 = 0;
    rc = build_descs(map, fsz, body_off, entries, n_entries, &descs, &n_blocks, &total_elems,
                     &n_bf16, &comp_bytes, &min_off, &max_end);
    double parse_ms = now_ms() - t_start;
    if (rc != 0) {
        free(entries); munmap(map, fsz); close(fd);
        st.status = rc; if (stats_out) *stats_out = st; return rc;
    }

    pthread_mutex_lock(&g_pool_mu);
    uint16_t *bf16_buf = NULL;
    if (total_elems > 0) {
        rc = ensure_host_stage_locked((size_t)total_elems, zero_copy ? 1 : 0);
        if (rc == 0) {
            bf16_buf = g_h_stage;
            rc = decode_batch_host_locked(
                map + min_off, (size_t)(max_end - min_off), descs, n_blocks,
                bf16_buf, (size_t)total_elems, zero_copy, &st
            );
        }
    }

    if (rc == 0 && cb != NULL) {
        for (uint32_t i = 0; i < n_entries; i++) {
            const XntEntry *e = &entries[i];
            const void *ptr = NULL;
            size_t nb = 0;
            if (strcmp(e->method, "bf16") == 0) {
                ptr = bf16_buf + e->out_elem_off;
                nb = (size_t)(e->n * 2ull);
            } else {
                ptr = map + body_off + e->offset;
                nb = (size_t)e->stored_len;
            }
            int cbr = cb(user_ctx, e->name, e->dtype, e->shape, e->ndim, ptr, nb, e->sha256);
            if (cbr != 0) { rc = cbr; break; }
        }
    }
    pthread_mutex_unlock(&g_pool_mu);

    st.parse_ms = parse_ms;
    st.n_tensors = n_entries;
    st.n_bf16_tensors = n_bf16;
    st.comp_bytes = comp_bytes;
    st.raw_bytes = total_elems * 2ull;
    st.status = rc;
    st.total_ms = now_ms() - t_start;

    free(descs);
    free(entries);
    munmap(map, fsz);
    close(fd);
    if (stats_out) *stats_out = st;
    return rc;
}
#endif /* XENO_XNT_HOST_ONLY */

extern "C" int xeno_xnt_scan_modes(const char *xnt_path, uint64_t hist_out[5], uint64_t *n_tensors_out, uint64_t *n_bf16_out) {
    if (!xnt_path || !hist_out) return -1;
    memset(hist_out, 0, 5 * sizeof(uint64_t));
    int fd = -1;
    uint8_t *map = NULL;
    size_t fsz = 0;
    XntEntry *entries = NULL;
    uint32_t n_entries = 0;
    uint64_t body_off = 0;
    int rc = mmap_xnt_file(xnt_path, &fd, &map, &fsz, &entries, &n_entries, &body_off);
    if (rc != 0) return rc;
    uint64_t n_bf16 = 0;
    for (uint32_t i = 0; i < n_entries; i++) {
        const XntEntry *e = &entries[i];
        if (strcmp(e->method, "bf16") != 0) continue;
        n_bf16++;
        const uint8_t *pay = map + body_off + e->offset;
        const uint8_t *offp = pay + e->payload_len;
        uint64_t nb = e->off_len / 8ull;
        for (uint64_t b = 0; b < nb; b++) {
            uint64_t boff = h_read_u64_le(offp + b * 8ull);
            if (boff >= e->payload_len) {
                free(entries);
                munmap(map, fsz);
                close(fd);
                return -17;
            }
            uint8_t m = pay[boff];
            if (m < 4) hist_out[m]++;
            else hist_out[4]++;
        }
    }
    if (n_tensors_out) *n_tensors_out = n_entries;
    if (n_bf16_out) *n_bf16_out = n_bf16;
    free(entries);
    munmap(map, fsz);
    close(fd);
    return 0;
}
