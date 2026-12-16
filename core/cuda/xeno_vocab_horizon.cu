// XENO-2765 v1.0-M1 — Standalone Fused CUDA VocabHorizon Exact LM-Head Kernel (sm_75)
// Geometry: Qwen2.5-0.5B LM-head (V = 151,936 = 2,374 super-pages x 64 rows, D = 896)
// Exact dual-stage AABB branch-and-bound: 0 argmax drift vs dense brute-force oracle.
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#include <float.h>

#define D 896
#define D4 (D / 4)
#define TILE 64
#define NP 2374
#define V (NP * TILE)

__device__ static inline float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, o);
    return v;
}

// Atomic float max for non-negative or general floats via ordered int encoding
__device__ static inline void atomicMaxFloat(int* addr, float val) {
    int bits = __float_as_int(val);
    int ord = (bits >= 0) ? bits : (bits ^ 0x7FFFFFFF);
    atomicMax(addr, ord);
}

__device__ static inline float orderedIntToFloat(int ord) {
    int bits = (ord >= 0) ? ord : (ord ^ 0x7FFFFFFF);
    return __int_as_float(bits);
}

// Dense brute-force LM-head GEMV (1 block of 64 threads = 1 super-page of 64 rows)
__global__ void vh_bf(const float4* __restrict__ W4, const float4* __restrict__ Q4,
                      float* __restrict__ logits, int np) {
    int p = blockIdx.x;
    if (p >= np) return;
    int r = threadIdx.x; // 0..63
    const float4* row = W4 + ((size_t)p * TILE + r) * D4;
    float acc = 0.0f;
    for (int i = 0; i < D4; i++) {
        float4 w = row[i], q = Q4[i];
        acc += w.x * q.x + w.y * q.y + w.z * q.z + w.w * q.w;
    }
    logits[(size_t)p * TILE + r] = acc;
}

// Stage 1: compute exact AABB upper bound per super-page (1 warp per page)
__global__ void vh_aabb_bounds(const float4* __restrict__ Lo4, const float4* __restrict__ Hi4,
                               const float4* __restrict__ Q4, float* __restrict__ ub,
                               unsigned long long* __restrict__ best_ub_pack, int np) {
    int p = blockIdx.x;
    if (p >= np) return;
    int t = threadIdx.x; // 0..31
    const float4* lo = Lo4 + (size_t)p * D4;
    const float4* hi = Hi4 + (size_t)p * D4;
    float s = 0.0f;
    for (int i = t; i < D4; i += 32) {
        float4 l = lo[i], h = hi[i], q = Q4[i];
        s += fmaxf(q.x * l.x, q.x * h.x)
           + fmaxf(q.y * l.y, q.y * h.y)
           + fmaxf(q.z * l.z, q.z * h.z)
           + fmaxf(q.w * l.w, q.w * h.w);
    }
    s = warp_sum(s);
    if (t == 0) {
        ub[p] = s;
        int bits = __float_as_int(s);
        unsigned int ord = (unsigned int)((bits >= 0) ? (bits ^ 0x80000000) : (~bits));
        unsigned long long pack = ((unsigned long long)ord << 32) | (unsigned int)p;
        atomicMax(best_ub_pack, pack);
    }
}

// Stage 1b: evaluate the top-UB seed page to establish a tight exact lower bound tau
__global__ void vh_seed_page(const float4* __restrict__ W4, const float4* __restrict__ Q4,
                             const unsigned long long* __restrict__ best_ub_pack,
                             int* __restrict__ tau_ord, int* __restrict__ best_id) {
    int p = (int)(*best_ub_pack & 0xFFFFFFFFu);
    int r = threadIdx.x; // 0..63
    const float4* row = W4 + ((size_t)p * TILE + r) * D4;
    float acc = 0.0f;
    for (int i = 0; i < D4; i++) {
        float4 w = row[i], q = Q4[i];
        acc += w.x * q.x + w.y * q.y + w.z * q.z + w.w * q.w;
    }
    __shared__ float s_val[TILE];
    __shared__ int s_idx[TILE];
    s_val[r] = acc;
    s_idx[r] = p * TILE + r;
    __syncthreads();
    for (int stride = TILE / 2; stride > 0; stride >>= 1) {
        if (r < stride && s_val[r + stride] > s_val[r]) {
            s_val[r] = s_val[r + stride];
            s_idx[r] = s_idx[r + stride];
        }
        __syncthreads();
    }
    if (r == 0) {
        atomicMaxFloat(tau_ord, s_val[0]);
        *best_id = s_idx[0];
    }
}

// Stage 2: fused exact VocabHorizon argmax — skips every super-page with ub[p] < tau
__global__ void vh_fused_argmax(const float4* __restrict__ W4, const float4* __restrict__ Q4,
                                const float* __restrict__ ub, int* __restrict__ tau_ord,
                                unsigned long long* __restrict__ best_pack,
                                int* __restrict__ active_pages, int np) {
    int p = blockIdx.x;
    if (p >= np) return;
    float tau = orderedIntToFloat(*tau_ord);
    if (ub[p] < tau) return; // exact prune: zero weight DRAM reads!

    int r = threadIdx.x; // 0..63
    if (r == 0) atomicAdd(active_pages, 1);

    const float4* row = W4 + ((size_t)p * TILE + r) * D4;
    float acc = 0.0f;
    for (int i = 0; i < D4; i++) {
        float4 w = row[i], q = Q4[i];
        acc += w.x * q.x + w.y * q.y + w.z * q.z + w.w * q.w;
    }
    __shared__ float s_val[TILE];
    __shared__ int s_idx[TILE];
    s_val[r] = acc;
    s_idx[r] = p * TILE + r;
    __syncthreads();
    for (int stride = TILE / 2; stride > 0; stride >>= 1) {
        if (r < stride && s_val[r + stride] > s_val[r]) {
            s_val[r] = s_val[r + stride];
            s_idx[r] = s_idx[r + stride];
        }
        __syncthreads();
    }
    if (r == 0) {
        float v = s_val[0];
        atomicMaxFloat(tau_ord, v);
        int bits = __float_as_int(v);
        unsigned int ord = (unsigned int)((bits >= 0) ? (bits ^ 0x80000000) : (~bits));
        unsigned long long pack = ((unsigned long long)ord << 32) | (unsigned int)s_idx[0];
        atomicMax(best_pack, pack);
    }
}

static inline float rsym(uint32_t* r) {
    *r = (*r) * 1664525u + 1013904223u;
    return (float)((int32_t)(*r)) / 2147483648.0f;
}

int main(void) {
    const int n_clusters = 512;
    size_t w_elems = (size_t)V * D;
    size_t b_elems = (size_t)NP * D;

    float* hC = (float*)malloc((size_t)n_clusters * D * sizeof(float));
    float* hW = (float*)malloc(w_elems * sizeof(float));
    float* hLo = (float*)malloc(b_elems * sizeof(float));
    float* hHi = (float*)malloc(b_elems * sizeof(float));
    float hQ[D];

    uint32_t rng = 2765u;
    for (int c = 0; c < n_clusters; c++)
        for (int d = 0; d < D; d++) hC[(size_t)c * D + d] = rsym(&rng) * 3.0f;
    for (int d = 0; d < D; d++) hQ[d] = hC[(size_t)42 * D + d] + 0.01f * rsym(&rng);

    // Co-located sorted cluster layout (matches .xnt / VocabHorizon super-page layout)
    for (int p = 0; p < NP; p++) {
        int c = (p * n_clusters) / NP;
        for (int d = 0; d < D; d++) { hLo[(size_t)p * D + d] = FLT_MAX; hHi[(size_t)p * D + d] = -FLT_MAX; }
        for (int r = 0; r < TILE; r++) {
            float* dst = hW + ((size_t)p * TILE + r) * D;
            for (int d = 0; d < D; d++) {
                float v = hC[(size_t)c * D + d] + 0.05f * rsym(&rng);
                dst[d] = v;
                if (v < hLo[(size_t)p * D + d]) hLo[(size_t)p * D + d] = v;
                if (v > hHi[(size_t)p * D + d]) hHi[(size_t)p * D + d] = v;
            }
        }
    }

    float4 *dW, *dLo, *dHi, *dQ;
    float *dLogits, *dUb;
    unsigned long long *dBestUb, *dBestPack;
    int *dTau, *dBestId, *dAct;

    cudaMalloc(&dW, w_elems * sizeof(float));
    cudaMalloc(&dLo, b_elems * sizeof(float));
    cudaMalloc(&dHi, b_elems * sizeof(float));
    cudaMalloc(&dQ, D * sizeof(float));
    cudaMalloc(&dLogits, (size_t)V * sizeof(float));
    cudaMalloc(&dUb, (size_t)NP * sizeof(float));
    cudaMalloc(&dBestUb, sizeof(unsigned long long));
    cudaMalloc(&dBestPack, sizeof(unsigned long long));
    cudaMalloc(&dTau, sizeof(int));
    cudaMalloc(&dBestId, sizeof(int));
    cudaMalloc(&dAct, sizeof(int));

    cudaMemcpy(dW, hW, w_elems * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dLo, hLo, b_elems * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dHi, hHi, b_elems * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dQ, hQ, D * sizeof(float), cudaMemcpyHostToDevice);

    // Dense oracle
    vh_bf<<<NP, TILE>>>(dW, dQ, dLogits, NP);
    cudaDeviceSynchronize();
    float* hLogits = (float*)malloc((size_t)V * sizeof(float));
    cudaMemcpy(hLogits, dLogits, (size_t)V * sizeof(float), cudaMemcpyDeviceToHost);
    int bf_id = 0; float bf_max = -FLT_MAX;
    for (int i = 0; i < V; i++) if (hLogits[i] > bf_max) { bf_max = hLogits[i]; bf_id = i; }

    // Warmup VocabHorizon (0x807FFFFF decodes to exact -INFINITY in orderedIntToFloat)
    int neg_inf_ord = (int)0x807FFFFF;
    unsigned long long zero64 = 0ULL;
    cudaMemcpy(dTau, &neg_inf_ord, sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(dBestUb, &zero64, sizeof(unsigned long long), cudaMemcpyHostToDevice);
    cudaMemcpy(dBestPack, &zero64, sizeof(unsigned long long), cudaMemcpyHostToDevice);
    cudaMemset(dAct, 0, sizeof(int));
    vh_aabb_bounds<<<NP, 32>>>(dLo, dHi, dQ, dUb, dBestUb, NP);
    vh_seed_page<<<1, TILE>>>(dW, dQ, dBestUb, dTau, dBestId);
    vh_fused_argmax<<<NP, TILE>>>(dW, dQ, dUb, dTau, dBestPack, dAct, NP);
    cudaDeviceSynchronize();

    unsigned long long hBestPack = 0;
    int hAct = 0;
    cudaMemcpy(&hBestPack, dBestPack, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    cudaMemcpy(&hAct, dAct, sizeof(int), cudaMemcpyDeviceToHost);
    int vh_id = (int)(hBestPack & 0xFFFFFFFFu);

    // Benchmark 50 reps
    cudaEvent_t s0, s1; cudaEventCreate(&s0); cudaEventCreate(&s1);
    cudaEventRecord(s0);
    for (int i = 0; i < 50; i++) vh_bf<<<NP, TILE>>>(dW, dQ, dLogits, NP);
    cudaEventRecord(s1); cudaEventSynchronize(s1);
    float ms_bf = 0; cudaEventElapsedTime(&ms_bf, s0, s1); ms_bf /= 50.0f;

    cudaEventRecord(s0);
    for (int i = 0; i < 50; i++) {
        cudaMemsetAsync(dBestUb, 0, sizeof(unsigned long long));
        cudaMemsetAsync(dBestPack, 0, sizeof(unsigned long long));
        cudaMemcpyAsync(dTau, &neg_inf_ord, sizeof(int), cudaMemcpyHostToDevice);
        vh_aabb_bounds<<<NP, 32>>>(dLo, dHi, dQ, dUb, dBestUb, NP);
        vh_seed_page<<<1, TILE>>>(dW, dQ, dBestUb, dTau, dBestId);
        vh_fused_argmax<<<NP, TILE>>>(dW, dQ, dUb, dTau, dBestPack, dAct, NP);
    }
    cudaEventRecord(s1); cudaEventSynchronize(s1);
    float ms_vh = 0; cudaEventElapsedTime(&ms_vh, s0, s1); ms_vh /= 50.0f;

    double pruned_pct = 100.0 * (1.0 - (double)hAct / (double)NP);
    double gb = (double)w_elems * 4.0 / 1e9;
    printf("CUDA VocabHorizon Fused LM-Head (V=%d, D=%d, NP=%d):\n", V, D, NP);
    printf("  Exact argmax: BF=%d (%.4f) vs VH=%d | Match=%s | Pruned=%.2f%% (%d/%d pages opened)\n",
           bf_id, bf_max, vh_id, (bf_id == vh_id) ? "TRUE" : "FALSE", pruned_pct, hAct, NP);
    printf("  Dense=%.3f ms (%.1f GB/s) | VocabHorizon=%.3f ms -> Speedup x%.2f\n",
           ms_bf, gb / (ms_bf * 1e-3), ms_vh, ms_bf / ms_vh);
    return (bf_id == vh_id) ? 0 : 1;
}
