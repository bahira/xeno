/*
 * test_fitq2_cuda_math.c — Host-emulation parity test verifying core/cuda/xeno_fitq2_cuda_math.cuh
 *                          against core/xeno_fitq2.h without requiring nvcc or a GPU.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "xeno_fitq2.h"
#include "cuda/xeno_fitq2_cuda_math.cuh"

static int g_checks = 0;
static int g_fails = 0;

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        g_checks++;                                                           \
        if (!(cond)) {                                                        \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg));   \
            g_fails++;                                                        \
        }                                                                     \
    } while (0)

static uint32_t xorshift32(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

static void clear_pad(const fitq2_code_type *c, uint32_t *w) {
    int n_steps = 256 / c->V;
    int wc = 0, wf = 0;
    fitq2_ring_word_counts(c, n_steps, &wc, &wf);
    int cpad = 32 * wc - n_steps * c->kS_c;
    if (cpad > 0) w[wc - 1] &= ~((1u << cpad) - 1u);
}

static void test_code_index_and_table_parity(void) {
    static const char *const BAD[] = { NULL, "", "t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6", "fq7", "plain8" };
    for (size_t i = 0; i < sizeof(BAD) / sizeof(BAD[0]); i++) {
        CHECK(fitq2_dev_code_index(BAD[i]) == -1, "legacy or unknown code rejected");
    }
    for (int ci = 0; ci < XENO_FITQ2_NUM_CODES; ci++) {
        const fitq2_code_type *c = &FITQ2_CODE_TYPES[ci];
        const fitq2_dev_code_params *p = &FITQ2_DEV_CODES[ci];
        CHECK(fitq2_dev_code_index(c->name) == ci, "code index match");
        CHECK(strcmp(c->name, p->name) == 0, "name match");
        CHECK(c->mode_id == p->mode_id && c->V == p->V && c->L == p->L, "V/L/mode match");
        CHECK(c->kS_c == p->kS_c && c->f_bits == p->f_bits && c->sc == p->sc && c->delta == p->delta, "split params match");
        CHECK(c->W == p->W && c->unit_u32 == p->unit_u32, "W/unit match");
        CHECK(fitq2_needs_signed_xor(c) == p->needs_xor, "needs_xor match");
    }
}

static void test_tile_decode_and_dp4a_emul(void) {
    uint32_t rng = 0x51A7BEEFu;
    uint32_t w[48], tile32[64];
    uint8_t q_cpu[256], q_dev[256];

    const int M = 4, K = 256, N = 32;
    const int n_ti = N / 16, n_tj = K / 16;
    const int b_a8 = 128, n_blk = K / b_a8;
    float s_row[32];
    for (int r = 0; r < N; r++) s_row[r] = 0.04f + 0.005f * (float)r;

    float *x = (float *)malloc((size_t)M * K * sizeof(float));
    int8_t *xq = (int8_t *)malloc((size_t)M * K);
    float *xsc = (float *)malloc((size_t)M * n_blk * sizeof(float));
    int32_t *xsm = (int32_t *)malloc((size_t)M * n_blk * sizeof(int32_t));
    float *y_cpu = (float *)malloc((size_t)M * N * sizeof(float));
    float *y_dev = (float *)malloc((size_t)M * N * sizeof(float));
    int32_t *d_cpu = (int32_t *)malloc((size_t)M * N * n_blk * sizeof(int32_t));
    int32_t *d_dev = (int32_t *)malloc((size_t)M * N * n_blk * sizeof(int32_t));

    for (int m = 0; m < M; m++) {
        for (int i = 0; i < K; i++) {
            x[m * K + i] = ((float)(xorshift32(&rng) & 0xFFFFu) / 32768.0f - 1.0f) * 3.0f;
        }
        fitq2_quantize_a8_block128(x + m * K, K, xq + m * K, xsc + m * n_blk, xsm + m * n_blk);
    }
    /* Stress extreme [-127, 127] lane values */
    xq[0] = 127; xq[1] = -127; xq[2] = 127; xq[3] = -127;
    xsm[0] = 0;
    for (int i = 0; i < b_a8; i++) xsm[0] += xq[i];

    for (int ci = 0; ci < XENO_FITQ2_NUM_CODES; ci++) {
        const fitq2_code_type *c = &FITQ2_CODE_TYPES[ci];
        const fitq2_dev_code_params *p = &FITQ2_DEV_CODES[ci];

        int tile_ok = 1;
        for (int t = 0; t < 1000; t++) {
            for (int i = 0; i < c->W; i++) w[i] = xorshift32(&rng);
            clear_pad(c, w);
            fitq2_decode_tile_ref(c, w, q_cpu);
            fitq2_dev_decode_tile_to_u32(p, w, tile32);
            memcpy(q_dev, tile32, 256);
            if (memcmp(q_cpu, q_dev, 256) != 0) { tile_ok = 0; break; }
        }
        CHECK(tile_ok, "1000 random tiles device math == CPU ref");

        size_t sw = (size_t)n_tj * n_ti * c->W;
        uint32_t *st = (uint32_t *)malloc(sw * 4);
        for (size_t i = 0; i < sw; i++) st[i] = xorshift32(&rng);
        for (int tj = 0; tj < n_tj; tj++)
            for (int ti = 0; ti < n_ti; ti++)
                clear_pad(c, st + ((size_t)tj * n_ti + ti) * c->W);

        float unit = fitq2_u32_to_f32(c->unit_u32);
        CHECK(fitq2_linear_a8_ref(c, st, unit, s_row, xq, xsc, xsm, M, K, N, b_a8, y_cpu, d_cpu) == 0, "cpu ref rc");

        /* Emulate k_fitq2_linear_a8_dp4a exactly on host */
        for (int m = 0; m < M; m++) {
            const int8_t *xm = xq + (size_t)m * K;
            const float *scm = xsc + (size_t)m * n_blk;
            const int32_t *sm = xsm + (size_t)m * n_blk;
            for (int ti = 0; ti < n_ti; ti++) {
                double wacc[16] = {0};
                double wsum = 0.0;
                for (int b = 0; b < n_blk; b++) {
                    int bdot[16] = {0};
                    int tj0 = b * (b_a8 / 16);
                    for (int lt = 0; lt < (b_a8 / 16); lt++) {
                        int tj = tj0 + lt;
                        fitq2_dev_decode_tile_to_u32(p, st + ((size_t)tj * n_ti + ti) * p->W, tile32);
                        for (int r = 0; r < 16; r++) {
                            for (int q4 = 0; q4 < 4; q4++) {
                                uint32_t w4 = tile32[r * 4 + q4];
                                if (p->needs_xor) w4 ^= 0x80808080u;
                                int a4 = 0;
                                memcpy(&a4, xm + tj * 16 + q4 * 4, 4);
                                bdot[r] = fitq2_dp4a_emul((int)w4, a4, bdot[r]);
                            }
                        }
                    }
                    double scb = (double)scm[b];
                    wsum += (double)sm[b] * scb;
                    for (int r = 0; r < 16; r++) {
                        int row = ti * 16 + r;
                        d_dev[((size_t)m * N + row) * n_blk + b] = p->needs_xor ? (bdot[r] + 128 * sm[b]) : bdot[r];
                        wacc[r] += (double)bdot[r] * scb;
                    }
                }
                double eff_c = p->needs_xor ? ((double)p->centre - 128.0) : (double)p->centre;
                for (int r = 0; r < 16; r++) {
                    int row = ti * 16 + r;
                    y_dev[(size_t)m * N + row] = (float)((double)s_row[row] * (double)unit * (wacc[r] - eff_c * wsum));
                }
            }
        }

        CHECK(memcmp(d_cpu, d_dev, (size_t)M * N * n_blk * 4) == 0, "dp4a emul dot_u8 exact match");
        double max_err = 0.0;
        for (int i = 0; i < M * N; i++) {
            double d = fabs((double)y_cpu[i] - (double)y_dev[i]);
            if (d > max_err) max_err = d;
        }
        CHECK(max_err <= 1e-6, "dp4a emul y_rot parity <= 1e-6");
        free(st);
    }

    free(x); free(xq); free(xsc); free(xsm); free(y_cpu); free(y_dev); free(d_cpu); free(d_dev);
}

int main(void) {
    test_code_index_and_table_parity();
    test_tile_decode_and_dp4a_emul();
    printf("test_fitq2_cuda_math: %d checks, %d fails\n", g_checks, g_fails);
    return g_fails ? 1 : 0;
}
