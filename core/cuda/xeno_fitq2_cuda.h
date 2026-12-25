/*
 * xeno_fitq2_cuda.h — C ABI for XENO FITQ 2.0 CUDA kernels (DGX Spark GB10 sm_121 & sm_75+).
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Hard GB10 rule:
 *   All APIs use bounded cudaMalloc staging (zero_copy = 0).
 *   NEVER uses cudaHostRegisterMapped or cudaHostRegisterReadOnly.
 */
#ifndef XENO_FITQ2_CUDA_H
#define XENO_FITQ2_CUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    char name[128];
    int cc_major;
    int cc_minor;
    int is_integrated;
    uint64_t total_mem_bytes;
    uint64_t free_mem_bytes;
    int sm_count;
    int l2_cache_bytes;
} xeno_fitq2_gpu_info;

/* Query CUDA device telemetry (0 on success, negative on error). */
int xeno_fitq2_cuda_device_info(int device_id, xeno_fitq2_gpu_info *out);

/* Batch decode FITQ 2.0 tiles [n_tiles, W] -> [n_tiles, 256] uint8 using bounded cudaMalloc staging. */
int xeno_fitq2_cuda_decode_tiles(
    const char *code_name,
    const uint32_t *h_streams,
    int n_tiles,
    uint8_t *h_out_q,
    size_t max_staging_bytes,
    double *out_kernel_ms
);

/* Normative block-128 dynamic A8 quantization on GPU (IEEE ties-to-even, 1e-8f floor). */
int xeno_fitq2_cuda_quantize_a8(
    const float *h_x,
    int M,
    int K,
    int block_size,
    int8_t *h_xq,
    float *h_xscale,
    int32_t *h_xsum,
    double *out_kernel_ms
);

/* Fused input_major [K/16, N/16, W] decode + __dp4a GEMV on GPU (zero_copy = 0, strip-staged). */
int xeno_fitq2_cuda_linear_a8(
    const char *code_name,
    const uint32_t *h_streams_in_major,
    float unit,
    const float *h_s_row,
    const int8_t *h_xq,
    const float *h_xscale,
    const int32_t *h_xsum,
    int M,
    int K,
    int N,
    int block_size,
    float *h_y_rot,
    int32_t *h_dot_u8_opt,
    size_t max_staging_bytes,
    double *out_kernel_ms
);

/* Direct __dp4a linear kernel for plain8 [N, K] uint8 weights (q = u8 - 128). */
int xeno_fitq2_cuda_plain8_linear_a8(
    const uint8_t *h_u8,
    const float *h_s_row,
    const int8_t *h_xq,
    const float *h_xscale,
    int M,
    int K,
    int N,
    int block_size,
    float *h_y_rot,
    size_t max_staging_bytes,
    double *out_kernel_ms
);

#ifdef __cplusplus
}
#endif

#endif /* XENO_FITQ2_CUDA_H */
