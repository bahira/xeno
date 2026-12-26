/*
 * benchmarks/bench_zipkv_t4.cu — Side-by-side CUDA v1 vs v2 (vec8 + Split-K)
 * benchmark for core/cuda/xeno_zipkv_cuda.cu on Tesla T4 (sm_75).
 * SPDX-License-Identifier: MIT
 */
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "xeno_zipkv_cuda.cu"

#define CUDA_CHECK(call) do { \
    cudaError_t err_ = (call); \
    if (err_ != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err_)); \
        return 1; \
    } \
} while (0)

static uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static uint16_t make_bf16(uint16_t s, uint16_t e, uint16_t m) {
    return (uint16_t)(((s & 1u) << 15) | ((e & 0xFFu) << 7) | (m & 0x7Fu));
}

static void calibrate_bf16(const uint16_t *in, size_t n, XenoZipKvCudaBf16Codebook *cb) {
    uint64_t hist[256];
    uint8_t used[256];
    memset(hist, 0, sizeof(hist));
    memset(used, 0, sizeof(used));
    memset(cb->exp_to_code, XENO_ZKV_ESC_BF16, sizeof(cb->exp_to_code));
    memset(cb->code_to_exp, 0, sizeof(cb->code_to_exp));
    for (size_t i = 0; i < n; ++i) hist[(in[i] >> 7) & 0xFFu]++;
    for (uint32_t code = 0; code < XENO_ZKV_ESC_BF16; ++code) {
        uint64_t best = 0;
        int best_e = -1;
        for (int e = 0; e < 256; ++e) {
            if (!used[e] && hist[e] > best) { best = hist[e]; best_e = e; }
        }
        if (best_e < 0) {
            for (int e = 0; e < 256; ++e) if (!used[e]) { best_e = e; break; }
        }
        if (best_e >= 0) {
            used[best_e] = 1;
            cb->exp_to_code[best_e] = (uint8_t)code;
            cb->code_to_exp[code] = (uint8_t)best_e;
        }
    }
}

static void calibrate_fp8_e5m2(const uint8_t *in, size_t n, uint8_t exp_to_code[32], uint8_t code_to_exp[8]) {
    uint64_t hist[32];
    uint8_t used[32];
    memset(hist, 0, sizeof(hist));
    memset(used, 0, sizeof(used));
    memset(exp_to_code, XENO_ZKV_ESC_FP8, 32);
    memset(code_to_exp, 0, 8);
    for (size_t i = 0; i < n; ++i) hist[(in[i] >> 2) & 0x1Fu]++;
    for (uint32_t code = 0; code < XENO_ZKV_ESC_FP8; ++code) {
        uint64_t best = 0;
        int best_e = -1;
        for (int e = 0; e < 32; ++e) {
            if (!used[e] && hist[e] > best) { best = hist[e]; best_e = e; }
        }
        if (best_e < 0) {
            for (int e = 0; e < 32; ++e) if (!used[e]) { best_e = e; break; }
        }
        if (best_e >= 0) {
            used[best_e] = 1;
            exp_to_code[best_e] = (uint8_t)code;
            code_to_exp[code] = (uint8_t)best_e;
        }
    }
}

static float bf16_to_f32_host(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

int main(void) {
    const int warm = 10, iters = 100;
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    /* --- 1. SplitZip BF16 (32 MiB raw, memcmp == 0) --- */
    const size_t n_bf16 = 16u * 1024u * 1024u;
    const size_t pairs = (n_bf16 + 1u) / 2u;
    const uint32_t esc_cap = (uint32_t)(n_bf16 / 4u);
    uint16_t *h_in = (uint16_t *)malloc(n_bf16 * sizeof(uint16_t));
    uint16_t *h_out = (uint16_t *)malloc(n_bf16 * sizeof(uint16_t));
    if (!h_in || !h_out) return 2;

    uint32_t rng = 0x20261226u;
    const uint16_t hot[6] = {122u, 123u, 124u, 125u, 126u, 127u};
    for (size_t i = 0; i < n_bf16; ++i) {
        uint32_t r = xorshift32(&rng);
        uint16_t e = (r % 500u == 0u) ? (uint16_t)(r & 0xFFu) : hot[r % 6u];
        h_in[i] = make_bf16((uint16_t)(r >> 31), e, (uint16_t)((r >> 8) & 0x7Fu));
    }
    h_in[0] = 0x0000u; h_in[1] = 0x8000u; h_in[2] = 0x7FC1u;
    h_in[3] = 0x7F80u; h_in[4] = 0xFF80u; h_in[5] = 0x0005u;

    XenoZipKvCudaBf16Codebook cb;
    calibrate_bf16(h_in, 262144u, &cb);

    uint16_t *d_in = NULL, *d_out = NULL;
    uint8_t *d_codes = NULL, *d_sm = NULL, *d_esc_exp = NULL;
    uint32_t *d_esc_pos = NULL, *d_esc_cnt = NULL;
    CUDA_CHECK(cudaMalloc(&d_in, n_bf16 * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_out, n_bf16 * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_codes, pairs));
    CUDA_CHECK(cudaMalloc(&d_sm, n_bf16));
    CUDA_CHECK(cudaMalloc(&d_esc_pos, (size_t)esc_cap * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_esc_exp, esc_cap));
    CUDA_CHECK(cudaMalloc(&d_esc_cnt, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, n_bf16 * sizeof(uint16_t), cudaMemcpyHostToDevice));

    int threads = 256;
    int blocks_pair = (int)((pairs + (size_t)threads - 1u) / (size_t)threads);

    for (int i = 0; i < warm; ++i) {
        CUDA_CHECK(cudaMemsetAsync(d_esc_cnt, 0, sizeof(uint32_t)));
        xeno_splitzip_bf16_encode_kernel<<<blocks_pair, threads>>>(
            d_in, n_bf16, cb, d_codes, d_sm, d_esc_pos, d_esc_exp, esc_cap, d_esc_cnt);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < iters; ++i) {
        CUDA_CHECK(cudaMemsetAsync(d_esc_cnt, 0, sizeof(uint32_t)));
        xeno_splitzip_bf16_encode_kernel<<<blocks_pair, threads>>>(
            d_in, n_bf16, cb, d_codes, d_sm, d_esc_pos, d_esc_exp, esc_cap, d_esc_cnt);
    }
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_enc = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_enc, ev0, ev1));

    uint32_t h_esc_cnt = 0;
    CUDA_CHECK(cudaMemcpy(&h_esc_cnt, d_esc_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    if (h_esc_cnt > esc_cap) { fprintf(stderr, "esc overflow %u\n", h_esc_cnt); return 2; }
    int blocks_esc = (int)((h_esc_cnt + (uint32_t)threads - 1u) / (uint32_t)threads);
    if (blocks_esc < 1) blocks_esc = 1;

    for (int i = 0; i < warm; ++i) {
        xeno_splitzip_bf16_decode_dense_kernel<<<blocks_pair, threads>>>(d_codes, d_sm, n_bf16, cb, d_out);
        if (h_esc_cnt > 0u) xeno_splitzip_bf16_apply_escapes_kernel<<<blocks_esc, threads>>>(d_out, d_esc_pos, d_esc_exp, h_esc_cnt);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < iters; ++i) {
        xeno_splitzip_bf16_decode_dense_kernel<<<blocks_pair, threads>>>(d_codes, d_sm, n_bf16, cb, d_out);
        if (h_esc_cnt > 0u) xeno_splitzip_bf16_apply_escapes_kernel<<<blocks_esc, threads>>>(d_out, d_esc_pos, d_esc_exp, h_esc_cnt);
    }
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_dec = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_dec, ev0, ev1));

    CUDA_CHECK(cudaMemcpy(h_out, d_out, n_bf16 * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    int bf16_exact = (memcmp(h_in, h_out, n_bf16 * sizeof(uint16_t)) == 0);
    double raw_bf16_gb = (double)(n_bf16 * 2u) / 1e9;
    double bf16_ratio = (double)(pairs + n_bf16 + (size_t)h_esc_cnt * 5u) / (double)(n_bf16 * 2u);
    double bf16_enc_gbps = raw_bf16_gb / ((double)ms_enc * 1e-3 / (double)iters);
    double bf16_dec_gbps = raw_bf16_gb / ((double)ms_dec * 1e-3 / (double)iters);

    /* v2 vectorized vec8 BF16 decode (uint4 128-bit store + shared LUT) */
    size_t n_groups8 = (n_bf16 + 7u) / 8u;
    int blocks_vec8 = (int)((n_groups8 + (size_t)threads - 1u) / (size_t)threads);
    for (int i = 0; i < warm; ++i) {
        xeno_splitzip_bf16_decode_vec8_kernel<<<blocks_vec8, threads>>>(d_codes, d_sm, n_bf16, cb, d_out);
        if (h_esc_cnt > 0u) xeno_splitzip_bf16_apply_escapes_kernel<<<blocks_esc, threads>>>(d_out, d_esc_pos, d_esc_exp, h_esc_cnt);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < iters; ++i) {
        xeno_splitzip_bf16_decode_vec8_kernel<<<blocks_vec8, threads>>>(d_codes, d_sm, n_bf16, cb, d_out);
        if (h_esc_cnt > 0u) xeno_splitzip_bf16_apply_escapes_kernel<<<blocks_esc, threads>>>(d_out, d_esc_pos, d_esc_exp, h_esc_cnt);
    }
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_dec_v2 = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_dec_v2, ev0, ev1));
    CUDA_CHECK(cudaMemcpy(h_out, d_out, n_bf16 * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    int bf16_v2_exact = (memcmp(h_in, h_out, n_bf16 * sizeof(uint16_t)) == 0);
    double bf16_v2_dec_gbps = raw_bf16_gb / ((double)ms_dec_v2 * 1e-3 / (double)iters);

    cudaFree(d_in); cudaFree(d_out); cudaFree(d_codes); cudaFree(d_sm);
    cudaFree(d_esc_pos); cudaFree(d_esc_exp); cudaFree(d_esc_cnt);
    free(h_in); free(h_out);

    /* --- 2. SplitZip FP8 E5M2 decode (16 MiB raw, memcmp == 0) --- */
    const size_t n_fp8 = 16u * 1024u * 1024u; /* divisible by 4 */
    const size_t dense_bytes = (n_fp8 / 4u) * 3u;
    uint8_t *h_f8 = (uint8_t *)malloc(n_fp8);
    uint8_t *h_f8_out = (uint8_t *)malloc(n_fp8);
    uint8_t *h_dense = (uint8_t *)calloc(dense_bytes, 1);
    uint32_t *h_f8_ep = (uint32_t *)malloc(n_fp8 * sizeof(uint32_t));
    uint8_t *h_f8_ev = (uint8_t *)malloc(n_fp8);
    if (!h_f8 || !h_f8_out || !h_dense || !h_f8_ep || !h_f8_ev) return 2;
    for (size_t i = 0; i < n_fp8; ++i) {
        uint32_t r = xorshift32(&rng);
        uint8_t e = (r % 200u == 0u) ? (uint8_t)(r & 0x1Fu) : (uint8_t)(12u + (r % 4u));
        uint8_t sm = (uint8_t)(r & 0x07u);
        h_f8[i] = (uint8_t)(((sm & 0x04u) << 5) | ((e & 0x1Fu) << 2) | (sm & 0x03u));
    }
    uint8_t e2c[32], c2e[8];
    calibrate_fp8_e5m2(h_f8, 262144u, e2c, c2e);
    uint32_t f8_esc = 0;
    for (size_t g = 0; g < n_fp8 / 4u; ++g) {
        uint32_t word = 0u;
        for (int l = 0; l < 4; ++l) {
            size_t idx = g * 4u + (size_t)l;
            uint8_t raw = h_f8[idx];
            uint8_t e = (uint8_t)((raw >> 2) & 0x1Fu);
            uint8_t sm = (uint8_t)(((raw >> 5) & 0x04u) | (raw & 0x03u));
            uint8_t c = e2c[e];
            if (c == XENO_ZKV_ESC_FP8) { h_f8_ep[f8_esc] = (uint32_t)idx; h_f8_ev[f8_esc] = raw; f8_esc++; }
            word |= ((((uint32_t)c << 3) | (uint32_t)sm) << (l * 6));
        }
        h_dense[g * 3u + 0u] = (uint8_t)(word & 0xFFu);
        h_dense[g * 3u + 1u] = (uint8_t)((word >> 8) & 0xFFu);
        h_dense[g * 3u + 2u] = (uint8_t)((word >> 16) & 0xFFu);
    }

    uint8_t *d_dense = NULL, *d_c2e = NULL, *d_f8_out = NULL;
    CUDA_CHECK(cudaMalloc(&d_dense, dense_bytes));
    CUDA_CHECK(cudaMalloc(&d_c2e, 8));
    CUDA_CHECK(cudaMalloc(&d_f8_out, n_fp8));
    CUDA_CHECK(cudaMemcpy(d_dense, h_dense, dense_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_c2e, c2e, 8, cudaMemcpyHostToDevice));
    int blocks_f8 = (int)(((n_fp8 / 4u) + (size_t)threads - 1u) / (size_t)threads);

    for (int i = 0; i < warm; ++i)
        xeno_splitzip_fp8_e5m2_decode_dense_kernel<<<blocks_f8, threads>>>(d_dense, n_fp8, d_c2e, d_f8_out);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < iters; ++i)
        xeno_splitzip_fp8_e5m2_decode_dense_kernel<<<blocks_f8, threads>>>(d_dense, n_fp8, d_c2e, d_f8_out);
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_f8 = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_f8, ev0, ev1));
    CUDA_CHECK(cudaMemcpy(h_f8_out, d_f8_out, n_fp8, cudaMemcpyDeviceToHost));
    for (uint32_t k = 0; k < f8_esc; ++k) h_f8_out[h_f8_ep[k]] = h_f8_ev[k];
    int fp8_exact = (memcmp(h_f8, h_f8_out, n_fp8) == 0);
    double fp8_dec_gbps = ((double)n_fp8 / 1e9) / ((double)ms_f8 * 1e-3 / (double)iters);

    cudaFree(d_dense); cudaFree(d_c2e); cudaFree(d_f8_out);
    free(h_f8); free(h_f8_out); free(h_dense); free(h_f8_ep); free(h_f8_ev);

    /* --- 3. ZipFusion Fused Nibble-12b Attention (4096 tokens, head_dim=128, 0-escape) --- */
    const uint32_t T = 4096u, D = 128u;
    const size_t TD = (size_t)T * (size_t)D;
    float *h_q = (float *)malloc(D * sizeof(float));
    float *h_aout = (float *)malloc(D * sizeof(float));
    float *h_ref = (float *)malloc(D * sizeof(float));
    uint16_t *h_k = (uint16_t *)malloc(TD * sizeof(uint16_t));
    uint16_t *h_v = (uint16_t *)malloc(TD * sizeof(uint16_t));
    uint8_t *h_kc = (uint8_t *)malloc(TD / 2u);
    uint8_t *h_ks = (uint8_t *)malloc(TD);
    uint8_t *h_vc = (uint8_t *)malloc(TD / 2u);
    uint8_t *h_vs = (uint8_t *)malloc(TD);
    if (!h_q || !h_aout || !h_ref || !h_k || !h_v || !h_kc || !h_ks || !h_vc || !h_vs) return 2;

    for (uint32_t j = 0; j < D; ++j) h_q[j] = ((float)(xorshift32(&rng) & 0xFFFFu) / 32768.0f) - 1.0f;
    for (size_t i = 0; i < TD; ++i) {
        uint32_t r1 = xorshift32(&rng), r2 = xorshift32(&rng);
        h_k[i] = make_bf16((uint16_t)(r1 >> 31), hot[r1 % 6u], (uint16_t)((r1 >> 8) & 0x7Fu));
        h_v[i] = make_bf16((uint16_t)(r2 >> 31), hot[r2 % 6u], (uint16_t)((r2 >> 8) & 0x7Fu));
    }
    XenoZipKvCudaBf16Codebook kcb, vcb;
    calibrate_bf16(h_k, TD, &kcb);
    calibrate_bf16(h_v, TD, &vcb);
    for (size_t i = 0; i < TD; i += 2u) {
        uint8_t kc0 = kcb.exp_to_code[(h_k[i] >> 7) & 0xFFu];
        uint8_t kc1 = kcb.exp_to_code[(h_k[i + 1u] >> 7) & 0xFFu];
        h_kc[i >> 1] = (uint8_t)(kc0 | (kc1 << 4));
        h_ks[i] = (uint8_t)(((h_k[i] >> 8) & 0x80u) | (h_k[i] & 0x7Fu));
        h_ks[i + 1u] = (uint8_t)(((h_k[i + 1u] >> 8) & 0x80u) | (h_k[i + 1u] & 0x7Fu));
        uint8_t vc0 = vcb.exp_to_code[(h_v[i] >> 7) & 0xFFu];
        uint8_t vc1 = vcb.exp_to_code[(h_v[i + 1u] >> 7) & 0xFFu];
        h_vc[i >> 1] = (uint8_t)(vc0 | (vc1 << 4));
        h_vs[i] = (uint8_t)(((h_v[i] >> 8) & 0x80u) | (h_v[i] & 0x7Fu));
        h_vs[i + 1u] = (uint8_t)(((h_v[i + 1u] >> 8) & 0x80u) | (h_v[i + 1u] & 0x7Fu));
    }

    float scale = 1.0f / sqrtf((float)D);
    double max_s = -1e300;
    double *scores = (double *)malloc(T * sizeof(double));
    for (uint32_t t = 0; t < T; ++t) {
        double dot = 0.0;
        for (uint32_t j = 0; j < D; ++j) dot += (double)h_q[j] * (double)bf16_to_f32_host(h_k[(size_t)t * D + j]);
        scores[t] = dot * (double)scale;
        if (scores[t] > max_s) max_s = scores[t];
    }
    double denom = 0.0;
    for (uint32_t t = 0; t < T; ++t) denom += exp(scores[t] - max_s);
    for (uint32_t j = 0; j < D; ++j) {
        double acc = 0.0;
        for (uint32_t t = 0; t < T; ++t) acc += (exp(scores[t] - max_s) / denom) * (double)bf16_to_f32_host(h_v[(size_t)t * D + j]);
        h_ref[j] = (float)acc;
    }
    free(scores);

    float *d_q = NULL, *d_aout = NULL;
    uint8_t *d_kc = NULL, *d_ks = NULL, *d_vc = NULL, *d_vs = NULL, *d_kc2e = NULL, *d_vc2e = NULL;
    CUDA_CHECK(cudaMalloc(&d_q, D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_aout, D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_kc, TD / 2u));
    CUDA_CHECK(cudaMalloc(&d_ks, TD));
    CUDA_CHECK(cudaMalloc(&d_vc, TD / 2u));
    CUDA_CHECK(cudaMalloc(&d_vs, TD));
    CUDA_CHECK(cudaMalloc(&d_kc2e, 16));
    CUDA_CHECK(cudaMalloc(&d_vc2e, 16));
    CUDA_CHECK(cudaMemcpy(d_q, h_q, D * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kc, h_kc, TD / 2u, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ks, h_ks, TD, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vc, h_vc, TD / 2u, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vs, h_vs, TD, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kc2e, kcb.code_to_exp, 16, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vc2e, vcb.code_to_exp, 16, cudaMemcpyHostToDevice));

    for (int i = 0; i < warm; ++i)
        xeno_zipkv_attend_nibble12_kernel<<<1, 32, D * sizeof(float)>>>(d_q, d_kc, d_ks, d_vc, d_vs, d_kc2e, d_vc2e, T, D, scale, d_aout);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < iters; ++i)
        xeno_zipkv_attend_nibble12_kernel<<<1, 32, D * sizeof(float)>>>(d_q, d_kc, d_ks, d_vc, d_vs, d_kc2e, d_vc2e, T, D, scale, d_aout);
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_att = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_att, ev0, ev1));
    CUDA_CHECK(cudaMemcpy(h_aout, d_aout, D * sizeof(float), cudaMemcpyDeviceToHost));
    double max_err = 0.0;
    for (uint32_t j = 0; j < D; ++j) {
        double e = fabs((double)h_aout[j] - (double)h_ref[j]);
        if (e > max_err) max_err = e;
    }

    /* v2 FlashDecoding Split-K attention (32 CTAs x 4 warps = 4096 threads) */
    const uint32_t num_splits = 32u;
    float *d_pm = NULL, *d_pl = NULL, *d_pout = NULL;
    CUDA_CHECK(cudaMalloc(&d_pm, num_splits * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pl, num_splits * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pout, (size_t)num_splits * D * sizeof(float)));
    size_t smem_bytes = (size_t)(5u * D) * sizeof(float);
    for (int i = 0; i < warm; ++i) {
        xeno_zipkv_attend_nibble12_splitk_kernel<<<num_splits, 128, smem_bytes>>>(
            d_q, d_kc, d_ks, d_vc, d_vs, d_kc2e, d_vc2e, T, D, scale, d_pm, d_pl, d_pout);
        xeno_zipkv_attend_splitk_reduce_kernel<<<1, 128>>>(d_pm, d_pl, d_pout, num_splits, D, d_aout);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < iters; ++i) {
        xeno_zipkv_attend_nibble12_splitk_kernel<<<num_splits, 128, smem_bytes>>>(
            d_q, d_kc, d_ks, d_vc, d_vs, d_kc2e, d_vc2e, T, D, scale, d_pm, d_pl, d_pout);
        xeno_zipkv_attend_splitk_reduce_kernel<<<1, 128>>>(d_pm, d_pl, d_pout, num_splits, D, d_aout);
    }
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_splitk = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_splitk, ev0, ev1));
    CUDA_CHECK(cudaMemcpy(h_aout, d_aout, D * sizeof(float), cudaMemcpyDeviceToHost));
    double max_err_sk = 0.0;
    for (uint32_t j = 0; j < D; ++j) {
        double e = fabs((double)h_aout[j] - (double)h_ref[j]);
        if (e > max_err_sk) max_err_sk = e;
    }
    double att_v1_us = (double)ms_att * 1e3 / (double)iters;
    double att_sk_us = (double)ms_splitk * 1e3 / (double)iters;

    printf("{\n");
    printf("  \"splitzip_bf16_32mib\": {\"ratio\": %.6f, \"esc\": %u, \"memcmp_zero\": %s, \"enc_gbps\": %.3f, \"dec_gbps\": %.3f, \"v2_vec8_memcmp_zero\": %s, \"v2_vec8_dec_gbps\": %.3f, \"v2_vec8_speedup_x\": %.2f},\n",
           bf16_ratio, h_esc_cnt, bf16_exact ? "true" : "false", bf16_enc_gbps, bf16_dec_gbps,
           bf16_v2_exact ? "true" : "false", bf16_v2_dec_gbps, bf16_v2_dec_gbps / bf16_dec_gbps);
    printf("  \"splitzip_fp8_e5m2_16mib\": {\"esc\": %u, \"memcmp_zero\": %s, \"dec_gbps\": %.3f},\n",
           f8_esc, fp8_exact ? "true" : "false", fp8_dec_gbps);
    printf("  \"zipkv_attend_nibble12_4k_d128\": {\"tokens\": %u, \"head_dim\": %u, \"v1_1warp_us\": %.2f, \"v1_max_abs_err\": %.3e, \"v2_splitk32_us\": %.2f, \"v2_splitk_max_abs_err\": %.3e, \"v2_splitk_speedup_x\": %.2f}\n",
           T, D, att_v1_us, max_err, att_sk_us, max_err_sk, att_v1_us / att_sk_us);
    printf("}\n");

    cudaFree(d_pm); cudaFree(d_pl); cudaFree(d_pout);
    cudaFree(d_q); cudaFree(d_aout); cudaFree(d_kc); cudaFree(d_ks);
    cudaFree(d_vc); cudaFree(d_vs); cudaFree(d_kc2e); cudaFree(d_vc2e);
    free(h_q); free(h_aout); free(h_ref); free(h_k); free(h_v);
    free(h_kc); free(h_ks); free(h_vc); free(h_vs);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    return (bf16_exact && bf16_v2_exact && fp8_exact && max_err < 1e-4 && max_err_sk < 1e-4) ? 0 : 1;
}
