/* Thin DLL export for calling XENO FITQ AVX2 decoder & direct-INT8 GEMV from Python. */
#include <stdint.h>
#include "xeno_fitq.h"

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
