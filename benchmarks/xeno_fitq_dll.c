/* Thin DLL export for calling XENO FITQ v1.0 & FITQ 2.0 AVX2 decoders, A8 quantizer, GEMV & encoder from Python. */
#include <stdint.h>
#include "xeno_fitq.h"
#include "xeno_fitq2.h"

/* --- FITQ v1.0 exports (preserved for backward compatibility) --- */

int xeno_fitq_decode_tiles_avx2(const char *code_name, const uint32_t *streams, int n_tiles, uint8_t *out_q) {
    const fitq_code_type *c = fitq_code_by_name(code_name);
    if (!c || n_tiles < 0) return -1;
    const int W = c->W;
    for (int t = 0; t < n_tiles; t++) {
        fitq_decode_tile_avx2(c, streams + (size_t)t * W, out_q + (size_t)t * 256);
    }
    return 0;
}

int xeno_fitq_linear_avx2(const char *code_name, const uint32_t *streams, float unit,
                          const uint16_t *s_row, const float *x, int M, int cols, int rows, float *y) {
    const fitq_code_type *c = fitq_code_by_name(code_name);
    if (!c || M <= 0 || rows <= 0 || cols <= 0 || (rows & 15) || (cols & 31)) return -1;
    fitq_linear_avx2(c, streams, unit, s_row, x, M, cols, rows, y);
    return 0;
}

/* --- FITQ 2.0 exports --- */

int xeno_fitq2_decode_tiles_avx2(const char *code_name, const uint32_t *streams, int n_tiles, uint8_t *out_q) {
    const fitq2_code_type *c = fitq2_code_by_name(code_name);
    if (!c || !streams || !out_q || n_tiles < 0) return -1;
    const int W = c->W;
    for (int t = 0; t < n_tiles; t++) {
        fitq2_decode_tile_avx2(c, streams + (size_t)t * W, out_q + (size_t)t * 256);
    }
    return 0;
}

int xeno_fitq2_decode_ring_ref(const char *code_name, const uint32_t *words, int ring_vals, uint8_t *out_q) {
    const fitq2_code_type *c = fitq2_code_by_name(code_name);
    if (!c || !words || !out_q) return -1;
    if (fitq2_check_pad_bits(c, words, ring_vals) != 0) return -2;
    fitq2_decode_ring_ref(c, words, ring_vals, out_q);
    return 0;
}

int xeno_fitq2_quantize_a8_block128(
    const float *x, int M, int K, int block_size,
    int8_t *a_out, float *scale_out, int32_t *sum_out
) {
    if (!x || !a_out || !scale_out || M <= 0 || K <= 0) return -1;
    int b_a8 = fitq2_effective_a8_block(K, block_size);
    if (b_a8 <= 0) return -1;
    int n_blk = K / b_a8;
    for (int m = 0; m < M; m++) {
        fitq2_quantize_a8_blocks(
            x + (size_t)m * K, K, block_size,
            a_out + (size_t)m * K,
            scale_out + (size_t)m * n_blk,
            sum_out ? (sum_out + (size_t)m * n_blk) : NULL
        );
    }
    return 0;
}

int xeno_fitq2_linear_a8_avx2(
    const char *code_name, const uint32_t *streams_in_major, float unit, const float *s_row,
    const int8_t *xq, const float *xscale, const int32_t *xsum,
    int M, int K, int N, int block_size, float *y_rot, int32_t *dot_u8_out
) {
    const fitq2_code_type *c = fitq2_code_by_name(code_name);
    if (!c) return -1;
    return fitq2_linear_a8_avx2(
        c, streams_in_major, unit, s_row, xq, xscale, xsum,
        M, K, N, block_size, y_rot, dot_u8_out
    );
}

int xeno_fitq2_linear_e2e_f32(
    const char *code_name, const uint32_t *streams_in_major, float unit, const float *s_row,
    const uint32_t *sign_in, int rot_in, const uint32_t *sign_out, int rot_out,
    const float *x, int M, int K, int N, int a8_block_size, float *y
) {
    const fitq2_code_type *c = fitq2_code_by_name(code_name);
    if (!c) return -1;
    return fitq2_linear_e2e_f32(
        c, streams_in_major, unit, s_row, sign_in, rot_in, sign_out, rot_out,
        x, M, K, N, a8_block_size, y
    );
}

int xeno_fitq2_encode_tile_cpu(
    const char *code_name, const float target[256], int keep, int starts,
    uint32_t *out_w, float *out_mse
) {
    const fitq2_code_type *c = fitq2_code_by_name(code_name);
    if (!c) return -1;
    return fitq2_encode_tile_cpu(c, target, keep, starts, out_w, out_mse);
}
