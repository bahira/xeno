// XENO-2765 v1.1 (#68) — Fused 2-Stage Coordinate Horizon CUDA Kernel (sm_75+)
// Supports real LM-head geometries: D=896 (Qwen2.5-0.5B) & D=2048 (Qwen2.5-3B).
//
// Two provably exact pruning gates (0 argmax drift vs dense FP32 oracle):
//   Gate 1 (Super-Page, 64 rows):
//     U_1(p) = min( q . c_p + ||q||_2 * r_p ,
//                   sum_{j in S_M} max(q_j * lo_{p,j}, q_j * hi_{p,j})
//                   + q_tail . c_{p,tail} + ||q_tail||_2 * r_p )
//     Any super-page with U_1(p) < tau performs ZERO weight DRAM reads.
//   Gate 2 (Row-Level Coordinate Horizon on surviving pages):
//     Each thread evaluates the M hot query coordinates S_M first (acc_head, ||w_head||_2^2).
//     Since ||w_tail||_2 = sqrt(max(0, ||w||_2^2 - ||w_head||_2^2)),
//     U_row(r) = acc_head + ||q_tail||_2 * ||w_tail||_2 * (1 + 1e-5).
//     Rows with U_row(r) < tau skip reading the remaining D - M weight floats.
//
// Usage:
//   ./xeno_vocab_horizon_2stage [--dim 896|2048] [--vocab 151936] [--head-m 128]
//                               [--weights-bin path.f32] [--query-bin path.f32]
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>

#define TILE 64
#define OUTWARD_EPS 1.00002f

__device__ static inline float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, o);
    return v;
}

__device__ static inline void atomicMaxFloat(int* addr, float val) {
    int bits = __float_as_int(val);
    int ord = (bits >= 0) ? bits : (bits ^ 0x7FFFFFFF);
    atomicMax(addr, ord);
}

__device__ static inline float orderedIntToFloat(int ord) {
    int bits = (ord >= 0) ? ord : (ord ^ 0x7FFFFFFF);
    return __int_as_float(bits);
}

// Dense brute-force LM-head GEMV reference (float4 vectorized, D must be multiple of 4)
__global__ void vh2_bf(const float4* __restrict__ W4, const float4* __restrict__ Q4,
                       float* __restrict__ logits, int np, int d4) {
    int p = blockIdx.x;
    if (p >= np) return;
    int r = threadIdx.x; // 0..63
    const float4* row = W4 + ((size_t)p * TILE + r) * d4;
    float acc = 0.0f;
    for (int i = 0; i < d4; i++) {
        float4 w = row[i], q = Q4[i];
        acc += w.x * q.x + w.y * q.y + w.z * q.z + w.w * q.w;
    }
    logits[(size_t)p * TILE + r] = acc;
}

// Stage 1: Exact Dual (L2-Ball n 2-Stage Coordinate Horizon) super-page upper bound
// 1 warp (32 threads) per super-page.
// Layout: W, C, Lo, Hi, Q are permuted so the M hot query coordinates come first [0..M-1],
// followed by the D-M tail coordinates [M..D-1]. Both M and D are multiples of 4.
__global__ void vh2_stage1_bounds(
    const float4* __restrict__ C4,
    const float4* __restrict__ Lo4,
    const float4* __restrict__ Hi4,
    const float*  __restrict__ Radius,
    const float4* __restrict__ Q4,
    float q_norm,
    float q_tail_norm,
    float* __restrict__ ub,
    unsigned long long* __restrict__ best_ub_pack,
    int np, int d4, int m4
) {
    int p = blockIdx.x;
    if (p >= np) return;
    int t = threadIdx.x; // 0..31

    const float4* c_row  = C4  + (size_t)p * d4;
    const float4* lo_row = Lo4 + (size_t)p * d4;
    const float4* hi_row = Hi4 + (size_t)p * d4;

    float head_aabb = 0.0f;
    float head_cdot = 0.0f;
    for (int i = t; i < m4; i += 32) {
        float4 l = lo_row[i], h = hi_row[i], c = c_row[i], q = Q4[i];
        head_aabb += fmaxf(q.x * l.x, q.x * h.x)
                   + fmaxf(q.y * l.y, q.y * h.y)
                   + fmaxf(q.z * l.z, q.z * h.z)
                   + fmaxf(q.w * l.w, q.w * h.w);
        head_cdot += q.x * c.x + q.y * c.y + q.z * c.z + q.w * c.w;
    }

    float tail_cdot = 0.0f;
    for (int i = m4 + t; i < d4; i += 32) {
        float4 c = c_row[i], q = Q4[i];
        tail_cdot += q.x * c.x + q.y * c.y + q.z * c.z + q.w * c.w;
    }

    head_aabb = warp_sum(head_aabb);
    head_cdot = warp_sum(head_cdot);
    tail_cdot = warp_sum(tail_cdot);

    if (t == 0) {
        float rad = Radius[p];
        float u_ball = (head_cdot + tail_cdot) + q_norm * rad;
        float u_ch   = head_aabb + tail_cdot + q_tail_norm * rad;
        float u      = fminf(u_ball, u_ch);
        u = u + fabsf(u) * (OUTWARD_EPS - 1.0f) + 1e-5f;
        ub[p] = u;

        int bits = __float_as_int(u);
        unsigned int ord = (unsigned int)((bits >= 0) ? (bits ^ 0x80000000) : (~bits));
        unsigned long long pack = ((unsigned long long)ord << 32) | (unsigned int)p;
        atomicMax(best_ub_pack, pack);
    }
}

// Stage 1b: Evaluate the top-UB seed super-page to initialize exact lower bound tau
__global__ void vh2_seed_page(
    const float4* __restrict__ W4,
    const float4* __restrict__ Q4,
    const unsigned long long* __restrict__ best_ub_pack,
    int* __restrict__ tau_ord,
    unsigned long long* __restrict__ best_pack,
    int d4
) {
    int p = (int)(*best_ub_pack & 0xFFFFFFFFu);
    int r = threadIdx.x; // 0..63
    const float4* row = W4 + ((size_t)p * TILE + r) * d4;
    float acc = 0.0f;
    for (int i = 0; i < d4; i++) {
        float4 w = row[i], q = Q4[i];
        acc += w.x * q.x + w.y * q.y + w.z * q.z + w.w * q.w;
    }
    __shared__ float s_val[TILE];
    __shared__ int   s_idx[TILE];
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

// Stage 2: Fused 2-Stage Coordinate Horizon exact argmax
//   - Page gate: skip entire super-page if ub[p] < tau
//   - Row gate : compute M hot coords first; skip tail D-M floats if acc_head + ||q_tail|| * ||w_tail|| < tau
__global__ void vh2_fused_2stage_argmax(
    const float4* __restrict__ W4,
    const float*  __restrict__ RowNormSq,
    const float4* __restrict__ Q4,
    float q_tail_norm,
    const float*  __restrict__ ub,
    int* __restrict__ tau_ord,
    unsigned long long* __restrict__ best_pack,
    int* __restrict__ active_pages,
    int* __restrict__ tail_eval_rows,
    int np, int d4, int m4
) {
    int p = blockIdx.x;
    if (p >= np) return;
    float tau = orderedIntToFloat(*tau_ord);
    if (ub[p] < tau) return; // Gate 1: exact super-page prune (zero DRAM weight reads)

    int r = threadIdx.x; // 0..63
    if (r == 0) atomicAdd(active_pages, 1);

    int global_row = p * TILE + r;
    const float4* row = W4 + (size_t)global_row * d4;

    // Evaluate M hot coordinates first
    float acc_head = 0.0f;
    float head_sq  = 0.0f;
    for (int i = 0; i < m4; i++) {
        float4 w = row[i], q = Q4[i];
        acc_head += w.x * q.x + w.y * q.y + w.z * q.z + w.w * q.w;
        head_sq  += w.x * w.x + w.y * w.y + w.z * w.z + w.w * w.w;
    }

    // Exact row-level residual L2 bound
    float rem_sq = RowNormSq[global_row] - head_sq;
    float w_tail_norm = (rem_sq > 0.0f) ? sqrtf(rem_sq) : 0.0f;
    float row_ub = acc_head + q_tail_norm * w_tail_norm * OUTWARD_EPS + 1e-5f;

    float final_val = -FLT_MAX;
    tau = orderedIntToFloat(*tau_ord);
    if (row_ub >= tau) {
        atomicAdd(tail_eval_rows, 1);
        float acc_tail = 0.0f;
        for (int i = m4; i < d4; i++) {
            float4 w = row[i], q = Q4[i];
            acc_tail += w.x * q.x + w.y * q.y + w.z * q.z + w.w * q.w;
        }
        final_val = acc_head + acc_tail;
    }

    __shared__ float s_val[TILE];
    __shared__ int   s_idx[TILE];
    s_val[r] = final_val;
    s_idx[r] = global_row;
    __syncthreads();
    for (int stride = TILE / 2; stride > 0; stride >>= 1) {
        if (r < stride && s_val[r + stride] > s_val[r]) {
            s_val[r] = s_val[r + stride];
            s_idx[r] = s_idx[r + stride];
        }
        __syncthreads();
    }
    if (r == 0 && s_val[0] > -FLT_MAX * 0.5f) {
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

typedef struct { int idx; float mag; } CoordMag;
static int cmp_coord_desc(const void* a, const void* b) {
    float ma = ((const CoordMag*)a)->mag;
    float mb = ((const CoordMag*)b)->mag;
    return (mb > ma) - (mb < ma);
}

int main(int argc, char** argv) {
    int D = 896;
    int V = 151936;
    int M = 128;
    const char* w_path = NULL;
    const char* q_path = NULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--dim") == 0 && i + 1 < argc) D = atoi(argv[++i]);
        else if (strcmp(argv[i], "--vocab") == 0 && i + 1 < argc) V = atoi(argv[++i]);
        else if (strcmp(argv[i], "--head-m") == 0 && i + 1 < argc) M = atoi(argv[++i]);
        else if (strcmp(argv[i], "--weights-bin") == 0 && i + 1 < argc) w_path = argv[++i];
        else if (strcmp(argv[i], "--query-bin") == 0 && i + 1 < argc) q_path = argv[++i];
    }
    if (D % 4 != 0 || M % 4 != 0 || M <= 0 || M >= D) {
        fprintf(stderr, "Error: D (%d) and M (%d) must be multiples of 4 with 0 < M < D.\n", D, M);
        return 1;
    }
    int NP = V / TILE;
    V = NP * TILE;
    int d4 = D / 4;
    int m4 = M / 4;

    size_t w_elems = (size_t)V * D;
    size_t b_elems = (size_t)NP * D;
    float* hW_raw = (float*)malloc(w_elems * sizeof(float));
    float* hQ_raw = (float*)malloc((size_t)D * sizeof(float));

    if (w_path && q_path) {
        FILE* fw = fopen(w_path, "rb");
        FILE* fq = fopen(q_path, "rb");
        if (!fw || !fq) { fprintf(stderr, "Failed to open weight/query bin.\n"); return 1; }
        size_t nrw = fread(hW_raw, sizeof(float), w_elems, fw);
        size_t nrq = fread(hQ_raw, sizeof(float), (size_t)D, fq);
        fclose(fw); fclose(fq);
        if (nrw != w_elems || nrq != (size_t)D) {
            fprintf(stderr, "Short read: got W=%zu/%zu Q=%zu/%d\n", nrw, w_elems, nrq, D);
            return 1;
        }
    } else {
        // Realistic spiked hidden-state + clustered LM-head benchmark fixture
        const int n_clusters = 512;
        float* hC = (float*)malloc((size_t)n_clusters * D * sizeof(float));
        uint32_t rng = 2765u;
        for (int c = 0; c < n_clusters; c++)
            for (int d = 0; d < D; d++) hC[(size_t)c * D + d] = rsym(&rng) * 0.4f;
        for (int d = 0; d < D; d++) {
            float scale = (d < M) ? 3.5f : 0.15f; // realistic LLM outlier/spiked hidden channels
            hQ_raw[d] = (hC[(size_t)42 * D + d] + 0.02f * rsym(&rng)) * scale;
        }
        for (int p = 0; p < NP; p++) {
            int c = (p * n_clusters) / NP;
            for (int r = 0; r < TILE; r++) {
                float* dst = hW_raw + ((size_t)p * TILE + r) * D;
                for (int d = 0; d < D; d++)
                    dst[d] = hC[(size_t)c * D + d] + 0.08f * rsym(&rng);
            }
        }
        free(hC);
    }

    // Permute coordinates so top-M largest |q_j| are contiguous in [0..M-1]
    CoordMag* cm = (CoordMag*)malloc((size_t)D * sizeof(CoordMag));
    for (int d = 0; d < D; d++) { cm[d].idx = d; cm[d].mag = fabsf(hQ_raw[d]); }
    qsort(cm, (size_t)D, sizeof(CoordMag), cmp_coord_desc);
    int* perm = (int*)malloc((size_t)D * sizeof(int));
    float* hQ = (float*)malloc((size_t)D * sizeof(float));
    double q_sq = 0.0, q_tail_sq = 0.0;
    for (int d = 0; d < D; d++) {
        perm[d] = cm[d].idx;
        hQ[d] = hQ_raw[perm[d]];
        q_sq += (double)hQ[d] * hQ[d];
        if (d >= M) q_tail_sq += (double)hQ[d] * hQ[d];
    }
    float q_norm = (float)sqrt(q_sq);
    float q_tail_norm = (float)sqrt(q_tail_sq);

    float* hW = (float*)malloc(w_elems * sizeof(float));
    float* hC = (float*)calloc(b_elems, sizeof(float));
    float* hLo = (float*)malloc(b_elems * sizeof(float));
    float* hHi = (float*)malloc(b_elems * sizeof(float));
    float* hRad = (float*)malloc((size_t)NP * sizeof(float));
    float* hRowNormSq = (float*)malloc((size_t)V * sizeof(float));

    for (int p = 0; p < NP; p++) {
        float* cp  = hC  + (size_t)p * D;
        float* lop = hLo + (size_t)p * D;
        float* hip = hHi + (size_t)p * D;
        for (int d = 0; d < D; d++) { lop[d] = FLT_MAX; hip[d] = -FLT_MAX; }
        for (int r = 0; r < TILE; r++) {
            const float* src = hW_raw + ((size_t)p * TILE + r) * D;
            float* dst = hW + ((size_t)p * TILE + r) * D;
            double rsq = 0.0;
            for (int d = 0; d < D; d++) {
                float v = src[perm[d]];
                dst[d] = v;
                cp[d] += v;
                if (v < lop[d]) lop[d] = v;
                if (v > hip[d]) hip[d] = v;
                rsq += (double)v * v;
            }
            hRowNormSq[(size_t)p * TILE + r] = (float)rsq;
        }
        for (int d = 0; d < D; d++) cp[d] /= (float)TILE;
        double max_r2 = 0.0;
        for (int r = 0; r < TILE; r++) {
            const float* row = hW + ((size_t)p * TILE + r) * D;
            double d2 = 0.0;
            for (int d = 0; d < D; d++) {
                double diff = (double)row[d] - (double)cp[d];
                d2 += diff * diff;
            }
            if (d2 > max_r2) max_r2 = d2;
        }
        hRad[p] = (float)(sqrt(max_r2) * 1.00002);
    }

    float4 *dW, *dC, *dLo, *dHi, *dQ;
    float *dRad, *dRowNormSq, *dLogits, *dUb;
    unsigned long long *dBestUb, *dBestPack;
    int *dTau, *dActPages, *dTailRows;

    cudaMalloc(&dW, w_elems * sizeof(float));
    cudaMalloc(&dC, b_elems * sizeof(float));
    cudaMalloc(&dLo, b_elems * sizeof(float));
    cudaMalloc(&dHi, b_elems * sizeof(float));
    cudaMalloc(&dQ, (size_t)D * sizeof(float));
    cudaMalloc(&dRad, (size_t)NP * sizeof(float));
    cudaMalloc(&dRowNormSq, (size_t)V * sizeof(float));
    cudaMalloc(&dLogits, (size_t)V * sizeof(float));
    cudaMalloc(&dUb, (size_t)NP * sizeof(float));
    cudaMalloc(&dBestUb, sizeof(unsigned long long));
    cudaMalloc(&dBestPack, sizeof(unsigned long long));
    cudaMalloc(&dTau, sizeof(int));
    cudaMalloc(&dActPages, sizeof(int));
    cudaMalloc(&dTailRows, sizeof(int));

    cudaMemcpy(dW, hW, w_elems * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dC, hC, b_elems * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dLo, hLo, b_elems * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dHi, hHi, b_elems * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dQ, hQ, (size_t)D * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dRad, hRad, (size_t)NP * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dRowNormSq, hRowNormSq, (size_t)V * sizeof(float), cudaMemcpyHostToDevice);

    // Dense oracle
    vh2_bf<<<NP, TILE>>>(dW, dQ, dLogits, NP, d4);
    cudaDeviceSynchronize();
    float* hLogits = (float*)malloc((size_t)V * sizeof(float));
    cudaMemcpy(hLogits, dLogits, (size_t)V * sizeof(float), cudaMemcpyDeviceToHost);
    int bf_id = 0; float bf_max = -FLT_MAX;
    for (int i = 0; i < V; i++) if (hLogits[i] > bf_max) { bf_max = hLogits[i]; bf_id = i; }

    // Warmup & exactness check
    int neg_inf_ord = (int)0x807FFFFF;
    unsigned long long zero64 = 0ULL;
    cudaMemcpy(dTau, &neg_inf_ord, sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(dBestUb, &zero64, sizeof(unsigned long long), cudaMemcpyHostToDevice);
    cudaMemcpy(dBestPack, &zero64, sizeof(unsigned long long), cudaMemcpyHostToDevice);
    cudaMemset(dActPages, 0, sizeof(int));
    cudaMemset(dTailRows, 0, sizeof(int));

    vh2_stage1_bounds<<<NP, 32>>>(dC, dLo, dHi, dRad, dQ, q_norm, q_tail_norm, dUb, dBestUb, NP, d4, m4);
    vh2_seed_page<<<1, TILE>>>(dW, dQ, dBestUb, dTau, dBestPack, d4);
    vh2_fused_2stage_argmax<<<NP, TILE>>>(dW, dRowNormSq, dQ, q_tail_norm, dUb, dTau, dBestPack, dActPages, dTailRows, NP, d4, m4);
    cudaDeviceSynchronize();

    unsigned long long hBestPack = 0;
    int hActPages = 0, hTailRows = 0;
    cudaMemcpy(&hBestPack, dBestPack, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    cudaMemcpy(&hActPages, dActPages, sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(&hTailRows, dTailRows, sizeof(int), cudaMemcpyDeviceToHost);
    int vh_id = (int)(hBestPack & 0xFFFFFFFFu);

    // Benchmark 50 reps
    cudaEvent_t s0, s1; cudaEventCreate(&s0); cudaEventCreate(&s1);
    cudaEventRecord(s0);
    for (int i = 0; i < 50; i++) vh2_bf<<<NP, TILE>>>(dW, dQ, dLogits, NP, d4);
    cudaEventRecord(s1); cudaEventSynchronize(s1);
    float ms_bf = 0; cudaEventElapsedTime(&ms_bf, s0, s1); ms_bf /= 50.0f;

    cudaEventRecord(s0);
    for (int i = 0; i < 50; i++) {
        cudaMemsetAsync(dBestUb, 0, sizeof(unsigned long long));
        cudaMemsetAsync(dBestPack, 0, sizeof(unsigned long long));
        cudaMemcpyAsync(dTau, &neg_inf_ord, sizeof(int), cudaMemcpyHostToDevice);
        vh2_stage1_bounds<<<NP, 32>>>(dC, dLo, dHi, dRad, dQ, q_norm, q_tail_norm, dUb, dBestUb, NP, d4, m4);
        vh2_seed_page<<<1, TILE>>>(dW, dQ, dBestUb, dTau, dBestPack, d4);
        vh2_fused_2stage_argmax<<<NP, TILE>>>(dW, dRowNormSq, dQ, q_tail_norm, dUb, dTau, dBestPack, dActPages, dTailRows, NP, d4, m4);
    }
    cudaEventRecord(s1); cudaEventSynchronize(s1);
    float ms_vh = 0; cudaEventElapsedTime(&ms_vh, s0, s1); ms_vh /= 50.0f;

    double page_pruned_pct = 100.0 * (1.0 - (double)hActPages / (double)NP);
    double tail_pruned_pct = 100.0 * (1.0 - (double)hTailRows / (double)V);
    printf("{\"kernel\":\"xeno_vocab_horizon_2stage\",\"V\":%d,\"D\":%d,\"M\":%d,"
           "\"bf_id\":%d,\"vh_id\":%d,\"exact_match\":%s,"
           "\"active_pages\":%d,\"total_pages\":%d,\"page_pruned_pct\":%.2f,"
           "\"tail_eval_rows\":%d,\"tail_pruned_pct\":%.2f,"
           "\"bf_ms\":%.4f,\"vh2_ms\":%.4f,\"speedup\":%.2f}\n",
           V, D, M, bf_id, vh_id, (bf_id == vh_id) ? "true" : "false",
           hActPages, NP, page_pruned_pct, hTailRows, tail_pruned_pct,
           ms_bf, ms_vh, ms_bf / (ms_vh > 1e-6f ? ms_vh : 1e-6f));

    return (bf_id == vh_id) ? 0 : 2;
}
