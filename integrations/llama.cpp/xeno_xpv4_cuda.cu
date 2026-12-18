// XENO #61 - exact XPv4 block pruning of the LM-head inside ggml-cuda.
//
// The LM-head mul_mat [V, d] x [d, 1] is evaluated 64 rows at a time. Every
// chunk gets a dual bound from the per-column min/max of its weights:
//
//     UB(c) = sum_j max(q_j * lo[c, j], q_j * hi[c, j])  >=  max_row (q . w)
//
// Chunks are visited by decreasing UB and skipped once UB <= m - delta, where
// m is the best logit found so far: no row within delta of the maximum can be
// lost. Skipped chunks hold -inf logits, which the sampler never selects
// (relative probability < exp(-delta)).
//
// Opt-in at runtime: XENO_CUDA_XPV4=1, XENO_CUDA_DELTA (default 28 nats).
// Applies to F16/BF16 weights, F32 activations, single-token decode, and
// V >= 32768 (the LM-head, not the attention KQV).
//
// Portability: the bounds/UB kernels are plain CUDA; HIP and MUSA fall back
// to the dense path. This file has not been compiled or run outside the T4
// notebook papers/notebooks/XENO_T4_61_LLAMACPP_XNT.ipynb.

#include "common.cuh"
#include "convert.cuh"
#include "ggml.h"
#include "mmvf.cuh"
#include "xeno_xpv4_cuda.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <numeric>
#include <unordered_map>
#include <vector>

#define XENO_XPV4_BLK      64
#define XENO_XPV4_MIN_ROWS 32768
#define XENO_XPV4_THREADS  256

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

struct xeno_xpv4_bounds {
    float * lo      = nullptr;
    float * hi      = nullptr;
    float * ub      = nullptr;
    int64_t nchunks = 0;
};

// One cache per weight tensor (keyed by its device pointer). The entries live
// until the process ends, like the other per-weight caches in ggml-cuda.
static std::mutex g_xeno_xpv4_mu;
static std::unordered_map<const void *, xeno_xpv4_bounds> g_xeno_xpv4_cache;

template <typename T>
static __global__ void xeno_xpv4_bounds_kernel(
        const T * __restrict__ w, float * __restrict__ lo, float * __restrict__ hi,
        const int64_t nrows, const int64_t d) {
    const int64_t chunk = blockIdx.x;
    const int64_t r0    = chunk * XENO_XPV4_BLK;
    const int64_t n     = r0 + XENO_XPV4_BLK <= nrows ? XENO_XPV4_BLK : nrows - r0;
    for (int64_t c = threadIdx.x; c < d; c += blockDim.x) {
        float mn = FLT_MAX;
        float mx = -FLT_MAX;
        for (int64_t r = 0; r < n; ++r) {
            const float v = ggml_cuda_cast<float>(w[(r0 + r) * d + c]);
            mn = fminf(mn, v);
            mx = fmaxf(mx, v);
        }
        lo[chunk * d + c] = mn;
        hi[chunk * d + c] = mx;
    }
}

static __global__ void xeno_xpv4_ub_kernel(
        const float * __restrict__ q, const float * __restrict__ lo, const float * __restrict__ hi,
        float * __restrict__ ub, const int64_t d) {
    const int64_t chunk = blockIdx.x;
    float acc = 0.0f;
    for (int64_t c = threadIdx.x; c < d; c += blockDim.x) {
        const float qc = q[c];
        acc += fmaxf(qc * lo[chunk * d + c], qc * hi[chunk * d + c]);
    }
#pragma unroll
    for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, off, WARP_SIZE);
    }
    __shared__ float smem[XENO_XPV4_THREADS / WARP_SIZE];
    const int lane = threadIdx.x % WARP_SIZE;
    const int wid  = threadIdx.x / WARP_SIZE;
    if (lane == 0) {
        smem[wid] = acc;
    }
    __syncthreads();
    if (wid == 0) {
        acc = lane < (XENO_XPV4_THREADS / WARP_SIZE) ? smem[lane] : 0.0f;
#pragma unroll
        for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
            acc += __shfl_xor_sync(0xffffffffu, acc, off, WARP_SIZE);
        }
        if (lane == 0) {
            ub[chunk] = acc;
        }
    }
}

static __global__ void xeno_xpv4_fill_neg_inf_kernel(float * __restrict__ dst, const int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = -INFINITY;
    }
}

static bool xeno_xpv4_env_on() {
    static const bool on = [] {
        const char * e = getenv("XENO_CUDA_XPV4");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

static float xeno_xpv4_delta() {
    const char * e = getenv("XENO_CUDA_DELTA");
    return e ? (float) atof(e) : 28.0f;
}

bool xeno_xpv4_lmhead_try(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                         const ggml_tensor * src1, ggml_tensor * dst) {
    if (!xeno_xpv4_env_on()) {
        return false;
    }
    if (src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_BF16) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src1->ne[1] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (dst->ne[1] != 1 || dst->ne[0] != src0->ne[1]) {
        return false;
    }
    if (src0->ne[1] < XENO_XPV4_MIN_ROWS || src0->ne[0] < 256) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (src0->buffer == nullptr || dst->buffer == nullptr || src1->buffer == nullptr) {
        return false;
    }

    const int64_t d       = src0->ne[0];
    const int64_t nrows   = src0->ne[1];
    const int64_t nchunks = (nrows + XENO_XPV4_BLK - 1) / XENO_XPV4_BLK;
    cudaStream_t stream   = ctx.stream();

    xeno_xpv4_bounds b;
    {
        std::lock_guard<std::mutex> lock(g_xeno_xpv4_mu);
        auto it = g_xeno_xpv4_cache.find(src0->data);
        if (it == g_xeno_xpv4_cache.end()) {
            xeno_xpv4_bounds nb;
            nb.nchunks = nchunks;
            CUDA_CHECK(cudaMalloc(&nb.lo, nchunks * d * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&nb.hi, nchunks * d * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&nb.ub, nchunks * sizeof(float)));
            if (src0->type == GGML_TYPE_F16) {
                xeno_xpv4_bounds_kernel<half><<<nchunks, XENO_XPV4_THREADS, 0, stream>>>(
                    (const half *) src0->data, nb.lo, nb.hi, nrows, d);
            } else {
                xeno_xpv4_bounds_kernel<nv_bfloat16><<<nchunks, XENO_XPV4_THREADS, 0, stream>>>(
                    (const nv_bfloat16 *) src0->data, nb.lo, nb.hi, nrows, d);
            }
            it = g_xeno_xpv4_cache.emplace(src0->data, nb).first;
        }
        b = it->second;
    }

    // -inf everywhere; the surviving chunks overwrite their range below.
    xeno_xpv4_fill_neg_inf_kernel<<<(nrows + XENO_XPV4_THREADS - 1) / XENO_XPV4_THREADS,
                                   XENO_XPV4_THREADS, 0, stream>>>((float *) dst->data, nrows);

    xeno_xpv4_ub_kernel<<<nchunks, XENO_XPV4_THREADS, 0, stream>>>(
        (const float *) src1->data, b.lo, b.hi, b.ub, d);

    std::vector<float> ub(nchunks);
    CUDA_CHECK(cudaMemcpyAsync(ub.data(), b.ub, nchunks * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<int32_t> order(nchunks);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int32_t x, int32_t y) { return ub[x] > ub[y]; });

    const float delta     = xeno_xpv4_delta();
    const size_t per_call = XENO_XPV4_BLK * sizeof(float);
    std::vector<float> cmax(XENO_XPV4_THREADS * XENO_XPV4_BLK);
    float best = -FLT_MAX;
    size_t pos = 0;

    while (pos < (size_t) nchunks && ub[order[pos]] > best - delta) {
        // The first batch is a single chunk so that `best` becomes real before
        // deciding how many more chunks can still matter.
        const size_t max_batch = pos == 0 ? 1 : XENO_XPV4_THREADS;
        std::vector<int32_t> batch;
        while (pos < (size_t) nchunks && batch.size() < max_batch && ub[order[pos]] > best - delta) {
            batch.push_back(order[pos]);
            ++pos;
        }

        ggml_init_params ip = { 1 << 18, nullptr, /*no_alloc =*/ true };
        ggml_context * tmp = ggml_init(ip);
        for (size_t i = 0; i < batch.size(); ++i) {
            const int32_t ch = batch[i];
            ggml_tensor * s0 = ggml_view_2d(tmp, (ggml_tensor *) src0, d, XENO_XPV4_BLK, src0->nb[1],
                                           (size_t) ch * XENO_XPV4_BLK * src0->nb[1]);
            ggml_tensor * dv = ggml_view_1d(tmp, dst, XENO_XPV4_BLK, (size_t) ch * per_call);
            ggml_cuda_mul_mat_vec_f(ctx, s0, src1, nullptr, dv);
            CUDA_CHECK(cudaMemcpyAsync(cmax.data() + i * XENO_XPV4_BLK, dv->data, per_call,
                                       cudaMemcpyDeviceToHost, stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        for (size_t i = 0; i < batch.size(); ++i) {
            for (int64_t r = 0; r < XENO_XPV4_BLK; ++r) {
                best = fmaxf(best, cmax[i * XENO_XPV4_BLK + r]);
            }
        }
        ggml_free(tmp);
    }
    return true;
}

#else

bool xeno_xpv4_lmhead_try(ggml_backend_cuda_context &, const ggml_tensor *,
                         const ggml_tensor *, ggml_tensor *) {
    return false;
}

#endif
