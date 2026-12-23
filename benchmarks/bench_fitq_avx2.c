/*
 * bench_fitq_avx2.c — Benchmark & parity suite for XENO FITQ (t2..t6) C99/AVX2
 *                     and direct-INT8 fused GEMV vs xeno_int8_gemv.c.
 *
 * Build (Windows MinGW):
 *   gcc -O3 -mavx2 -mfma -std=c99 -Wall -Wextra -Icore benchmarks/bench_fitq_avx2.c benchmarks/xeno_int8_gemv.c -o benchmarks/bench_fitq_avx2.exe
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>

#ifdef _WIN32
#include <windows.h>
static double now_sec(void) {
    LARGE_INTEGER f, t;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart / (double)f.QuadPart;
}
#else
static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
#endif

#include "xeno_fitq.h"

extern void xeno_int8_linear_m(const uint8_t *wq, const float *wsc, const float *x,
                               int M, int K, int rows, float *y);
extern void xeno_int8_linear_m8b(const uint8_t *wq, const float *wsc, const float *x,
                                 int M, int K, int rows, float *y);

static uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static void ref_dequant_fp32_dot(const fitq_code_type *c, const uint32_t *streams, float unit,
                                 const uint16_t *s_row, const float *x, int M, int cols, int rows, float *y) {
    const int n_ti = rows >> 4;
    const int n_tj = cols >> 4;
    uint8_t q[256];
    float *wmat = (float *)malloc((size_t)rows * (size_t)cols * sizeof(float));
    for (int ti = 0; ti < n_ti; ti++) {
        for (int tj = 0; tj < n_tj; tj++) {
            fitq_decode_tile_ref(c, streams + ((size_t)ti * n_tj + tj) * c->W, q);
            for (int r = 0; r < 16; r++) {
                int row = (ti << 4) + r;
                float sr = fitq_f16_to_f32(s_row[row]);
                float centre = (float)(c->centre256 / 256.0);
                for (int col = 0; col < 16; col++) {
                    wmat[(size_t)row * cols + (tj << 4) + col] = ((float)q[(r << 4) + col] - centre) * unit * sr;
                }
            }
        }
    }
    for (int m = 0; m < M; m++) {
        const float *xm = x + (size_t)m * cols;
        float *ym = y + (size_t)m * rows;
        for (int r = 0; r < rows; r++) {
            const float *wr = wmat + (size_t)r * cols;
            double acc = 0.0;
            for (int col = 0; col < cols; col++) acc += (double)wr[col] * (double)xm[col];
            ym[r] = (float)acc;
        }
    }
    free(wmat);
}

static void ref_int8_quant7_dot(const fitq_code_type *c, const uint32_t *streams, float unit,
                                const uint16_t *s_row, const float *x, int M, int cols, int rows, float *y) {
    const int n_ti = rows >> 4;
    const int n_tj = cols >> 4;
    const double centre = (double)c->centre256 / 256.0;
    uint8_t *wmat = (uint8_t *)malloc((size_t)rows * (size_t)cols);
    int8_t *xq = (int8_t *)malloc((size_t)cols);
    for (int ti = 0; ti < n_ti; ti++) {
        for (int tj = 0; tj < n_tj; tj++) {
            uint8_t q[256];
            fitq_decode_tile_ref(c, streams + ((size_t)ti * n_tj + tj) * c->W, q);
            for (int r = 0; r < 16; r++) {
                memcpy(wmat + (size_t)((ti << 4) + r) * cols + (tj << 4), q + (r << 4), 16);
            }
        }
    }
    for (int m = 0; m < M; m++) {
        float xsc;
        int32_t xsum;
        fitq_quant7(x + (size_t)m * cols, cols, xq, &xsc, &xsum);
        float *ym = y + (size_t)m * rows;
        for (int r = 0; r < rows; r++) {
            int32_t s = 0;
            const uint8_t *wr = wmat + (size_t)r * cols;
            for (int col = 0; col < cols; col++) s += (int)wr[col] * (int)xq[col];
            double val = ((double)s - centre * (double)xsum) * (double)unit * (double)fitq_f16_to_f32(s_row[r]) * (double)xsc;
            ym[r] = (float)val;
        }
    }
    free(wmat);
    free(xq);
}

int main(void) {
    static const float UNITS[7] = {
        0.01878814958035946f, 0.020539404824376106f, 0.02089974470436573f,
        0.14546477794647217f, 0.12019883841276169f,  0.033017490059137344f,
        0.036778420209884644f
    };

    printf("=== 1. AVX2 vs C99 ref tile decode parity (1000 random tiles/code) & speed ===\n");
    const int n_tiles_bench = 16384; /* 4,194,304 weights */
    const int n_weights = n_tiles_bench * 256;
    uint32_t *buf = (uint32_t *)malloc((size_t)n_tiles_bench * 48 * sizeof(uint32_t));
    uint8_t *out_ref = (uint8_t *)malloc(256);
    uint8_t *out_avx = (uint8_t *)malloc(256);
    uint8_t *sink = (uint8_t *)malloc((size_t)n_weights);
    if (!buf || !out_ref || !out_avx || !sink) return 1;

    uint32_t rng = 0xCAFEBABEu;
    for (size_t i = 0; i < (size_t)n_tiles_bench * 48; i++) buf[i] = xorshift32(&rng);

    printf("%-6s %5s %10s %10s %8s %10s %8s\n", "code", "bpw", "ref ns/w", "avx2 ns/w", "speedup", "avx2 GB/s", "parity");
    for (int ci = 0; ci < 7; ci++) {
        const fitq_code_type *c = &FITQ_CODE_TYPES[ci];
        int ok = 1;
        for (int t = 0; t < 1000; t++) {
            const uint32_t *wt = buf + (size_t)t * c->W;
            fitq_decode_tile_ref(c, wt, out_ref);
            fitq_decode_tile_avx2(c, wt, out_avx);
            if (memcmp(out_ref, out_avx, 256) != 0) { ok = 0; break; }
        }
        if (!ok) {
            printf("%-6s PARITY FAIL!\n", c->name);
            return 2;
        }

        double best_ref = 1e9, best_avx = 1e9;
        int ref_tiles = 2048; /* keep scalar ref fast while stable */
        for (int rep = 0; rep < 3; rep++) {
            double t0 = now_sec();
            for (int t = 0; t < ref_tiles; t++) {
                fitq_decode_tile_ref(c, buf + (size_t)t * c->W, sink + (size_t)t * 256);
            }
            double dt = now_sec() - t0;
            if (dt < best_ref) best_ref = dt;
        }
        for (int rep = 0; rep < 5; rep++) {
            double t0 = now_sec();
            for (int t = 0; t < n_tiles_bench; t++) {
                fitq_decode_tile_avx2(c, buf + (size_t)t * c->W, sink + (size_t)t * 256);
            }
            double dt = now_sec() - t0;
            if (dt < best_avx) best_avx = dt;
        }
        double ref_ns = (best_ref * 1e9) / (double)(ref_tiles * 256);
        double avx_ns = (best_avx * 1e9) / (double)n_weights;
        double gbs = (double)n_weights / best_avx / 1e9; /* decoded uint8 GB/s */
        double bpw = (double)(c->W * 32) / 256.0;
        printf("%-6s %5.1f %10.3f %10.3f %7.2fx %10.2f %8s\n",
               c->name, bpw, ref_ns, avx_ns, ref_ns / avx_ns, gbs, "memcmp=0");
        fflush(stdout);
    }

    printf("\n=== 2. Direct-INT8 fused fitq_linear_avx2 vs xeno_int8_gemv (Qwen2.5-0.5B shapes) ===\n");
    const int shapes[2][2] = { {896, 4864}, {4864, 896} };
    const int Ms[2] = { 1, 16 };
    const char *test_codes[4] = { "t2", "t3", "t4", "t6" };

    for (int si = 0; si < 2; si++) {
        int rows = shapes[si][0], cols = shapes[si][1];
        int n_ti = rows >> 4, n_tj = cols >> 4;
        uint16_t *s_row = (uint16_t *)malloc((size_t)rows * sizeof(uint16_t));
        uint8_t *w_i8 = (uint8_t *)malloc((size_t)rows * (size_t)cols);
        float *wsc_i8 = (float *)malloc((size_t)rows * sizeof(float));
        for (int r = 0; r < rows; r++) { s_row[r] = 0x3555u; wsc_i8[r] = 0.02f; }
        for (size_t i = 0; i < (size_t)rows * (size_t)cols; i++) w_i8[i] = (uint8_t)(xorshift32(&rng) & 255u);

        for (int mi = 0; mi < 2; mi++) {
            int M = Ms[mi];
            float *x = (float *)malloc((size_t)M * (size_t)cols * sizeof(float));
            float *y_fitq = (float *)malloc((size_t)M * (size_t)rows * sizeof(float));
            float *y_ref7 = (float *)malloc((size_t)M * (size_t)rows * sizeof(float));
            float *y_i8 = (float *)malloc((size_t)M * (size_t)rows * sizeof(float));
            for (size_t i = 0; i < (size_t)M * (size_t)cols; i++) {
                x[i] = ((float)(xorshift32(&rng) & 0xFFFFu) / 32768.0f - 1.0f) * 1.5f;
            }

            /* Baseline xeno_int8_gemv timings (m7=4row, m8b=8row) */
            int reps = (M == 1) ? 20 : 5;
            double best_m7 = 1e9, best_m8b = 1e9;
            for (int r = 0; r < reps; r++) {
                double t0 = now_sec();
                xeno_int8_linear_m(w_i8, wsc_i8, x, M, cols, rows, y_i8);
                double dt = now_sec() - t0;
                if (dt < best_m7) best_m7 = dt;
            }
            for (int r = 0; r < reps; r++) {
                double t0 = now_sec();
                xeno_int8_linear_m8b(w_i8, wsc_i8, x, M, cols, rows, y_i8);
                double dt = now_sec() - t0;
                if (dt < best_m8b) best_m8b = dt;
            }
            printf("\nShape [%d x %d], M=%d | xeno_int8 m7=%.3f ms  m8b=%.3f ms\n",
                   rows, cols, M, best_m7 * 1e3, best_m8b * 1e3);
            printf("  %-5s %10s %10s %12s %12s\n", "code", "ms", "vs m8b", "int8 maxErr", "packed MB");

            for (int ti = 0; ti < 4; ti++) {
                const fitq_code_type *c = fitq_code_by_name(test_codes[ti]);
                int ci = (int)(c - FITQ_CODE_TYPES);
                size_t stream_words = (size_t)n_ti * (size_t)n_tj * (size_t)c->W;
                uint32_t *streams = (uint32_t *)malloc(stream_words * sizeof(uint32_t));
                for (size_t i = 0; i < stream_words; i++) streams[i] = xorshift32(&rng);

                double best_f = 1e9;
                for (int r = 0; r < reps; r++) {
                    double t0 = now_sec();
                    fitq_linear_avx2(c, streams, UNITS[ci], s_row, x, M, cols, rows, y_fitq);
                    double dt = now_sec() - t0;
                    if (dt < best_f) best_f = dt;
                }
                double max_err = 0.0;
                if (M == 1 && si == 0) {
                    ref_int8_quant7_dot(c, streams, UNITS[ci], s_row, x, M, cols, rows, y_ref7);
                    for (int i = 0; i < M * rows; i++) {
                        double d = fabs((double)y_fitq[i] - (double)y_ref7[i]);
                        if (d > max_err) max_err = d;
                    }
                    /* Also check vs exact FP32 dequant dot on t4 */
                    if (strcmp(c->name, "t4") == 0) {
                        float *y_fp = (float *)malloc((size_t)M * (size_t)rows * sizeof(float));
                        ref_dequant_fp32_dot(c, streams, UNITS[ci], s_row, x, M, cols, rows, y_fp);
                        double fp_err = 0.0, fp_norm = 0.0;
                        for (int i = 0; i < rows; i++) {
                            double d = fabs((double)y_fitq[i] - (double)y_fp[i]);
                            if (d > fp_err) fp_err = d;
                            fp_norm += (double)y_fp[i] * (double)y_fp[i];
                        }
                        printf("  (check t4 vs FP32 dequant: maxAbs=%.3e, relL2=%.3e)\n",
                               fp_err, fp_err / sqrt(fp_norm / rows + 1e-12));
                        free(y_fp);
                    }
                }
                printf("  %-5s %10.3f %9.2fx %12.3e %11.2f MB\n",
                       c->name, best_f * 1e3, best_m8b / best_f, max_err,
                       (double)(stream_words * 4) / (1024.0 * 1024.0));
                fflush(stdout);
                free(streams);
            }
            free(x); free(y_fitq); free(y_ref7); free(y_i8);
        }
        free(s_row); free(w_i8); free(wsc_i8);
    }

    free(buf); free(out_ref); free(out_avx); free(sink);
    return 0;
}
