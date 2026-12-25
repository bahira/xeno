/*
 * bench_fitq2_avx2.c — Benchmark & parity suite for XENO FITQ 2.0 (fq0p5..fq6)
 *                      C99/AVX2 tile decoders and input_major direct-INT8 fused GEMV.
 *
 * Build (Linux/GCC):
 *   gcc -O3 -mavx2 -mfma -std=c99 -Wall -Wextra -Werror -Icore benchmarks/bench_fitq2_avx2.c -lm -o /tmp/bench_fitq2_avx2
 */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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

#include "xeno_fitq2.h"

static uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

int main(void) {
    printf("=== 1. FITQ 2.0 AVX2 vs C99 ref tile decode parity (1000 tiles/code) & speed ===\n");
    const int n_tiles_bench = 16384; /* 4,194,304 weights */
    const int n_weights = n_tiles_bench * 256;
    uint32_t *buf = (uint32_t *)malloc((size_t)n_tiles_bench * 48 * sizeof(uint32_t));
    uint8_t *out_ref = (uint8_t *)malloc(256);
    uint8_t *out_avx = (uint8_t *)malloc(256);
    uint8_t *sink = (uint8_t *)malloc((size_t)n_weights);
    if (!buf || !out_ref || !out_avx || !sink) return 1;

    uint32_t rng = 0xCAFEBABEu;
    for (size_t i = 0; i < (size_t)n_tiles_bench * 48; i++) buf[i] = xorshift32(&rng);

    printf("%-7s %5s %10s %10s %8s %10s %8s\n", "code", "bpw", "ref ns/w", "avx2 ns/w", "speedup", "avx2 GB/s", "parity");
    for (int ci = 0; ci < XENO_FITQ2_NUM_CODES; ci++) {
        const fitq2_code_type *c = &FITQ2_CODE_TYPES[ci];
        int ok = 1;
        for (int t = 0; t < 1000; t++) {
            const uint32_t *wt = buf + (size_t)t * c->W;
            fitq2_decode_tile_ref(c, wt, out_ref);
            fitq2_decode_tile_avx2(c, wt, out_avx);
            if (memcmp(out_ref, out_avx, 256) != 0) { ok = 0; break; }
        }
        if (!ok) {
            printf("%-7s PARITY FAIL!\n", c->name);
            return 2;
        }
        double best_ref = 1e9, best_avx = 1e9;
        int ref_tiles = 2048;
        for (int rep = 0; rep < 3; rep++) {
            double t0 = now_sec();
            for (int t = 0; t < ref_tiles; t++) {
                fitq2_decode_tile_ref(c, buf + (size_t)t * c->W, sink + (size_t)t * 256);
            }
            double dt = now_sec() - t0;
            if (dt < best_ref) best_ref = dt;
        }
        for (int rep = 0; rep < 5; rep++) {
            double t0 = now_sec();
            for (int t = 0; t < n_tiles_bench; t++) {
                fitq2_decode_tile_avx2(c, buf + (size_t)t * c->W, sink + (size_t)t * 256);
            }
            double dt = now_sec() - t0;
            if (dt < best_avx) best_avx = dt;
        }
        double ref_ns = (best_ref * 1e9) / (double)(ref_tiles * 256);
        double avx_ns = (best_avx * 1e9) / (double)n_weights;
        double gbs = (double)n_weights / best_avx / 1e9;
        double bpw = (double)(c->W * 32) / 256.0;
        printf("%-7s %5.2f %10.3f %10.3f %7.2fx %10.2f %8s\n",
               c->name, bpw, ref_ns, avx_ns, ref_ns / avx_ns, gbs, "memcmp=0");
        fflush(stdout);
    }

    printf("\n=== 2. Direct-INT8 input_major fitq2_linear_a8_avx2 (Qwen2.5-0.5B shapes) ===\n");
    const int shapes[2][2] = { {896, 4864}, {4864, 896} };
    const int Ms[2] = { 1, 16 };
    const char *test_codes[6] = { "fq0p5", "fq1", "fq2", "fq4", "fq5", "fq6" };

    for (int si = 0; si < 2; si++) {
        int N = shapes[si][0], K = shapes[si][1];
        int n_ti = N >> 4, n_tj = K >> 4;
        int b_a8 = fitq2_effective_a8_block(K, 128);
        int n_blk = K / b_a8;
        float *s_row = (float *)malloc((size_t)N * sizeof(float));
        for (int r = 0; r < N; r++) s_row[r] = 0.05f;

        for (int mi = 0; mi < 2; mi++) {
            int M = Ms[mi];
            float *x = (float *)malloc((size_t)M * K * sizeof(float));
            int8_t *xq = (int8_t *)malloc((size_t)M * K);
            float *xsc = (float *)malloc((size_t)M * n_blk * sizeof(float));
            int32_t *xsm = (int32_t *)malloc((size_t)M * n_blk * sizeof(int32_t));
            float *y_avx = (float *)malloc((size_t)M * N * sizeof(float));
            float *y_ref = (float *)malloc((size_t)M * N * sizeof(float));
            for (int m = 0; m < M; m++) {
                for (int i = 0; i < K; i++) {
                    x[m * K + i] = ((float)(xorshift32(&rng) & 0xFFFFu) / 32768.0f - 1.0f) * 1.5f;
                }
                fitq2_quantize_a8_block128(
                    x + m * K, K, xq + m * K, xsc + m * n_blk, xsm + m * n_blk
                );
            }
            printf("\nShape [%d x %d], M=%d, b_a8=%d\n", N, K, M, b_a8);
            printf("  %-7s %10s %10s %12s %11s\n", "code", "ms", "GB/s eff", "maxErr", "packed MB");
            int reps = (M == 1) ? 10 : 5;
            for (int ti = 0; ti < 6; ti++) {
                const fitq2_code_type *c = fitq2_code_by_name(test_codes[ti]);
                size_t sw = (size_t)n_tj * (size_t)n_ti * (size_t)c->W;
                uint32_t *st = (uint32_t *)malloc(sw * sizeof(uint32_t));
                for (size_t i = 0; i < sw; i++) st[i] = xorshift32(&rng);
                float unit = fitq2_u32_to_f32(c->unit_u32);
                double best_t = 1e9;
                for (int r = 0; r < reps; r++) {
                    double t0 = now_sec();
                    fitq2_linear_a8_avx2(c, st, unit, s_row, xq, xsc, xsm, M, K, N, 128, y_avx, NULL);
                    double dt = now_sec() - t0;
                    if (dt < best_t) best_t = dt;
                }
                double max_err = 0.0;
                if (M == 1 && si == 0) {
                    fitq2_linear_a8_ref(c, st, unit, s_row, xq, xsc, xsm, M, K, N, 128, y_ref, NULL);
                    for (int i = 0; i < N; i++) {
                        double d = fabs((double)y_avx[i] - (double)y_ref[i]);
                        if (d > max_err) max_err = d;
                    }
                }
                double eff_gbs = ((double)N * K * M) / best_t / 1e9;
                printf("  %-7s %10.3f %10.2f %12.3e %8.2f MB\n",
                       c->name, best_t * 1e3, eff_gbs, max_err, (double)(sw * 4) / (1024.0 * 1024.0));
                fflush(stdout);
                free(st);
            }
            free(x); free(xq); free(xsc); free(xsm); free(y_avx); free(y_ref);
        }
        free(s_row);
    }

    free(buf); free(out_ref); free(out_avx); free(sink);
    return 0;
}
