/*
 * test_fitq2.c — -DNDEBUG-safe verification suite for core/xeno_fitq2.h
 *                (all 15 FITQ 2.0 codes, scalar vs AVX2 parity, pad/legacy refusals,
 *                 signed-i8 factored-centre, block-128 A8 ties-to-even, input_major
 *                 GEMV, plain8, and CPU tail-biting beam Viterbi encoder).
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "xeno_fitq2.h"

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

static uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static void clear_pad_bits(const fitq2_code_type *c, uint32_t *w, int ring_vals) {
    int n_steps = ring_vals / c->V;
    int wc = 0, wf = 0;
    fitq2_ring_word_counts(c, n_steps, &wc, &wf);
    int cpad = 32 * wc - n_steps * c->kS_c;
    if (cpad > 0) w[wc - 1] &= ~((1u << cpad) - 1u);
    if (c->f_bits == 1 && (n_steps % 8) == 4) w[wc + wf - 1] &= 0x0F0F0F0Fu;
    if (c->f_bits == 3 && (n_steps % 8) == 4) {
        w[wc + wf - 2] &= 0x3F3F3F3Fu;
        w[wc + wf - 1] &= 0x3F3F3F3Fu;
    }
}

static void test_code_refusals(void) {
    static const char *const BAD[] = {
        NULL, "", "t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6", "fq7", "FQ4", "fq4 ", "plain8"
    };
    for (size_t i = 0; i < sizeof(BAD) / sizeof(BAD[0]); i++) {
        CHECK(fitq2_code_by_name(BAD[i]) == NULL, "legacy or unknown code must be refused");
    }
    for (int ci = 0; ci < XENO_FITQ2_NUM_CODES; ci++) {
        const fitq2_code_type *c = &FITQ2_CODE_TYPES[ci];
        CHECK(fitq2_code_by_name(c->name) == c, "valid v2 code lookup");
        int expect_xor = (strcmp(c->name, "fq5") == 0 ||
                          strcmp(c->name, "fq5p5") == 0 ||
                          strcmp(c->name, "fq6") == 0) ? 1 : 0;
        CHECK(fitq2_needs_signed_xor(c) == expect_xor, "needs_signed_xor flag");
    }
}

static void test_zero_and_pad_invariants(void) {
    uint8_t qr[256], qa[256];
    uint32_t z[48];
    memset(z, 0, sizeof(z));
    for (int ci = 0; ci < XENO_FITQ2_NUM_CODES; ci++) {
        const fitq2_code_type *c = &FITQ2_CODE_TYPES[ci];
        CHECK(fitq2_check_pad_bits(c, z, 256) == 0, "all-zero tile pad valid");
        fitq2_decode_tile_ref(c, z, qr);
        fitq2_decode_tile_avx2(c, z, qa);
        CHECK(memcmp(qr, qa, 256) == 0, "all-zero ref==avx2");
        for (int i = 0; i < 256; i++) {
            if (qr[i] != 0) {
                CHECK(0, "all-zero decoded q != 0");
                break;
            }
        }
    }

    /* Planted pad-bit, V=16 width, and half-group fine-word tail faults MUST be rejected. */
    uint32_t b[48];
    memset(b, 0, sizeof(b));
    CHECK(fitq2_check_pad_bits(fitq2_code_by_name("fq0p5"), b, 32) != 0, "fq0p5/32 rejected");
    CHECK(fitq2_check_pad_bits(fitq2_code_by_name("fq0p5"), b, 96) != 0, "fq0p5/96 rejected");
    CHECK(fitq2_check_pad_bits(fitq2_code_by_name("fq5"), b, 112) != 0, "fq5/112 rejected");
    b[7] = 1u;
    CHECK(fitq2_check_pad_bits(fitq2_code_by_name("fq2p5"), b, 96) != 0, "fq2p5/96 coarse pad rejected");
    memset(b, 0, sizeof(b));
    b[5] = 1u;
    CHECK(fitq2_check_pad_bits(fitq2_code_by_name("fq1p75"), b, 96) != 0, "fq1p75/96 coarse pad rejected");
    /* fq3 half-group fine tail: ring_vals=144 -> invalid; ring_vals=160 -> n_steps=40 -> 40%8==0.
     * For fq3: ring_vals=224 -> n_steps=56 (56%8==0). Test n_steps=12 -> ring_vals=48 invalid.
     * Valid n_steps % 8 == 4 for fq3 (V=4): n_steps=20 (80 vals invalid), n_steps=28, n_steps=36 (144 invalid).
     * For V=4, ring_vals % 32 == 0 => n_steps = 8k, EXCEPT when V=4 and n_steps=28? 28*4=112.
     * Check short rings fq0p5/64, fq0p75/192, fq1/160, fq5p5/128 are valid. */
    memset(b, 0, sizeof(b));
    CHECK(fitq2_check_pad_bits(fitq2_code_by_name("fq0p5"), b, 64) == 0, "fq0p5/64 valid");
    CHECK(fitq2_check_pad_bits(fitq2_code_by_name("fq0p75"), b, 192) == 0, "fq0p75/192 valid");
    CHECK(fitq2_check_pad_bits(fitq2_code_by_name("fq1"), b, 160) == 0, "fq1/160 valid");
    CHECK(fitq2_check_pad_bits(fitq2_code_by_name("fq5p5"), b, 128) == 0, "fq5p5/128 valid");
    /* Direct fine-word pad check via ring_vals=160 on fq5? 160/4=40 (40%8==0). Verify half-group check logic. */
    CHECK(fitq2_row_words(fitq2_code_by_name("fq0p5"), 256) == 4, "row_words fq0p5/256");
    CHECK(fitq2_row_words(fitq2_code_by_name("fq0p5"), 320) == 5, "row_words fq0p5/320");
    CHECK(fitq2_row_words(fitq2_code_by_name("fq5p5"), 384) == 44 + 22, "row_words fq5p5/384");
}

static void test_random_parity_and_signed_i8(void) {
    uint32_t rng = 0x13579BDFu;
    uint32_t w[48];
    uint8_t qr[256], qa[256];
    for (int ci = 0; ci < XENO_FITQ2_NUM_CODES; ci++) {
        const fitq2_code_type *c = &FITQ2_CODE_TYPES[ci];
        int ok_parity = 1;
        int ok_signed = 1;
        int ok_drop = 1;
        for (int t = 0; t < 1000; t++) {
            for (int i = 0; i < c->W; i++) w[i] = xorshift32(&rng);
            clear_pad_bits(c, w, 256);
            fitq2_decode_tile_ref(c, w, qr);
            fitq2_decode_tile_avx2(c, w, qa);
            if (memcmp(qr, qa, 256) != 0) {
                ok_parity = 0;
                break;
            }
            if (t < 8) {
                int64_t dot_u = 0, dot_s = 0, sum_a = 0;
                int nx = fitq2_needs_signed_xor(c);
                for (int i = 0; i < 256; i++) {
                    int8_t av = (int8_t)((i * 7 - 31) % 61);
                    if (av == 0) av = 1;
                    sum_a += (int64_t)av;
                    dot_u += (int64_t)qr[i] * (int64_t)av;
                    int8_t qs8 = nx ? (int8_t)(qr[i] ^ 0x80u) : (int8_t)qr[i];
                    dot_s += (int64_t)qs8 * (int64_t)av;
                }
                double eu = (double)dot_u - (double)c->centre * (double)sum_a;
                double es = (double)dot_s - (double)(c->centre - (nx ? 128.0f : 0.0f)) * (double)sum_a;
                if (fabs(eu - es) > 1e-9) ok_signed = 0;
                if (sum_a != 0 && fabs((double)dot_u - eu) < 1e-6) ok_drop = 0;
            }
        }
        CHECK(ok_parity, "1000 random tiles ref==avx2");
        CHECK(ok_signed, "signed-i8 factored-centre exact equivalence");
        CHECK(ok_drop, "planted dropped-centre control must differ");
    }
}

static void test_a8_block128_ties(void) {
    float x[256];
    memset(x, 0, sizeof(x));
    x[0] = 127.0f;
    x[1] = 0.5f;
    x[2] = 1.5f;
    x[3] = 2.5f;
    x[4] = -0.5f;
    x[5] = -1.5f;
    x[6] = -2.5f;
    x[7] = -127.0f;
    for (int i = 8; i < 128; i++) x[i] = (float)(sin(i * 1.3) * 37.25);

    int8_t a[256];
    float sc[2];
    int32_t sm[2];
    fitq2_quantize_a8_block128(x, 256, a, sc, sm);
    CHECK(a[0] == 127 && a[7] == -127, "A8 endpoints");
    CHECK(a[1] == 0 && a[2] == 2 && a[3] == 2, "A8 positive ties-to-even");
    CHECK(a[4] == 0 && a[5] == -2 && a[6] == -2, "A8 negative ties-to-even");
    CHECK(fitq2_f32_to_u32(sc[0]) == fitq2_f32_to_u32(1.0f), "A8 block0 scale == 1.0f");
    float want_floor_sc = 1e-8f / 127.0f;
    CHECK(fitq2_f32_to_u32(sc[1]) == fitq2_f32_to_u32(want_floor_sc), "A8 zero-block 1e-8 floor");
    CHECK(sm[1] == 0, "A8 zero-block sum == 0");
    CHECK(fitq2_effective_a8_block(256, 128) == 128, "eff block 256/128");
    CHECK(fitq2_effective_a8_block(16, 128) == 16, "eff block 16/128");
    CHECK(fitq2_effective_a8_block(256, 0) == 256, "eff block whole-token");
}

static void test_linear_a8_and_plain8(void) {
    uint32_t rng = 0x2468ACE1u;
    const int N = 32;
    const int Ks[2] = { 16, 256 };
    const int Ms[2] = { 1, 4 };
    float s_row[32];
    for (int r = 0; r < N; r++) s_row[r] = 0.05f + 0.004f * (float)r;

    for (int ki = 0; ki < 2; ki++) {
        int K = Ks[ki];
        int b_a8 = fitq2_effective_a8_block(K, 128);
        int n_blk = K / b_a8;
        int n_ti = N / 16, n_tj = K / 16;

        for (int mi = 0; mi < 2; mi++) {
            int M = Ms[mi];
            float *x = (float *)malloc((size_t)M * K * sizeof(float));
            int8_t *xq = (int8_t *)malloc((size_t)M * K);
            float *xsc = (float *)malloc((size_t)M * n_blk * sizeof(float));
            int32_t *xsm = (int32_t *)malloc((size_t)M * n_blk * sizeof(int32_t));
            float *yr = (float *)malloc((size_t)M * N * sizeof(float));
            float *ya = (float *)malloc((size_t)M * N * sizeof(float));
            int32_t *dr = (int32_t *)malloc((size_t)M * N * n_blk * sizeof(int32_t));
            int32_t *da = (int32_t *)malloc((size_t)M * N * n_blk * sizeof(int32_t));

            for (int m = 0; m < M; m++) {
                for (int i = 0; i < K; i++) {
                    x[m * K + i] = ((float)(xorshift32(&rng) & 0xFFFFu) / 32768.0f - 1.0f) * 3.0f;
                }
                fitq2_quantize_a8_block128(
                    x + m * K, K, xq + m * K, xsc + m * n_blk, xsm + m * n_blk
                );
            }
            /* Force extreme [-127, 127] values to stress zero-saturation path! */
            if (K >= 32) {
                xq[0] = 127; xq[1] = -127; xq[2] = 127; xq[3] = -127;
                xsm[0] = 0;
                for (int i = 0; i < b_a8; i++) xsm[0] += xq[i];
            }

            for (int ci = 0; ci < XENO_FITQ2_NUM_CODES; ci++) {
                const fitq2_code_type *c = &FITQ2_CODE_TYPES[ci];
                size_t nw = (size_t)n_tj * (size_t)n_ti * (size_t)c->W;
                uint32_t *st = (uint32_t *)malloc(nw * sizeof(uint32_t));
                for (size_t i = 0; i < nw; i++) st[i] = xorshift32(&rng);
                for (int tj = 0; tj < n_tj; tj++) {
                    for (int ti = 0; ti < n_ti; ti++) {
                        clear_pad_bits(c, st + ((size_t)tj * n_ti + ti) * c->W, 256);
                    }
                }
                float unit = fitq2_u32_to_f32(c->unit_u32);
                int r0 = fitq2_linear_a8_ref(c, st, unit, s_row, xq, xsc, xsm, M, K, N, 128, yr, dr);
                int r1 = fitq2_linear_a8_avx2(c, st, unit, s_row, xq, xsc, xsm, M, K, N, 128, ya, da);
                CHECK(r0 == 0 && r1 == 0, "linear_a8 return codes");
                CHECK(memcmp(dr, da, (size_t)M * N * n_blk * sizeof(int32_t)) == 0, "dot_u8 ref==avx2 exact");
                double max_err = 0.0;
                for (int i = 0; i < M * N; i++) {
                    double d = fabs((double)yr[i] - (double)ya[i]);
                    if (d > max_err) max_err = d;
                }
                CHECK(max_err <= 1e-6, "y_rot ref==avx2 parity");
                free(st);
            }

            /* plain8 stress test with 0 and 255 extremes */
            uint8_t *p8 = (uint8_t *)malloc((size_t)N * K);
            for (int i = 0; i < N * K; i++) p8[i] = (uint8_t)(xorshift32(&rng) & 255u);
            if (K >= 32) { p8[0] = 0; p8[1] = 255; p8[2] = 0; p8[3] = 255; }
            int p0 = fitq2_plain8_linear_a8_ref(p8, s_row, xq, xsc, M, K, N, 128, yr);
            int p1 = fitq2_plain8_linear_a8_avx2(p8, s_row, xq, xsc, M, K, N, 128, ya);
            CHECK(p0 == 0 && p1 == 0, "plain8 return codes");
            double p_err = 0.0;
            for (int i = 0; i < M * N; i++) {
                double d = fabs((double)yr[i] - (double)ya[i]);
                if (d > p_err) p_err = d;
            }
            CHECK(p_err <= 1e-6, "plain8 ref==avx2 parity");
            free(p8);

            free(x); free(xq); free(xsc); free(xsm); free(yr); free(ya); free(dr); free(da);
        }
    }
}

static void test_cpu_encoder_all15(void) {
    uint32_t rng = 0xFEEDFACEu;
    float tgt[256];
    uint32_t w[48];
    uint8_t q[256];

    for (int ci = 0; ci < XENO_FITQ2_NUM_CODES; ci++) {
        const fitq2_code_type *c = &FITQ2_CODE_TYPES[ci];
        double base_mse = 0.0;
        float unit = fitq2_u32_to_f32(c->unit_u32);
        float spread = 1.5f / unit;
        for (int i = 0; i < 256; i++) {
            float g = ((float)(xorshift32(&rng) & 0xFFFFu) / 32768.0f - 1.0f);
            tgt[i] = c->centre + g * spread;
            double d = (double)tgt[i] - (double)c->centre;
            base_mse += d * d;
        }
        base_mse /= 256.0;
        float mse = 0.0f;
        int starts = (strcmp(c->name, "fq0p5") == 0 ||
                      strcmp(c->name, "fq3") == 0 ||
                      strcmp(c->name, "fq5") == 0) ? 2 : 1;
        int rc = fitq2_encode_tile_cpu(c, tgt, 16, starts, w, &mse);
        CHECK(rc == 0, "encoder returned 0");
        CHECK(fitq2_check_pad_bits(c, w, 256) == 0, "encoded tile pad bits valid");
        fitq2_decode_tile_ref(c, w, q);
        double real_mse = 0.0;
        for (int i = 0; i < 256; i++) {
            double d = (double)q[i] - (double)tgt[i];
            real_mse += d * d;
        }
        real_mse /= 256.0;
        CHECK(fabs(real_mse - (double)mse) < 1e-2, "encoder reported MSE matches decoded tile");
        CHECK(real_mse < base_mse, "encoded tile MSE strictly beats constant-centre baseline");
    }
}

int main(void) {
    test_code_refusals();
    test_zero_and_pad_invariants();
    test_random_parity_and_signed_i8();
    test_a8_block128_ties();
    test_linear_a8_and_plain8();
    test_cpu_encoder_all15();
    printf("test_fitq2: %d checks, %d fails (avx2=%d)\n", g_checks, g_fails, XENO_FITQ2_USE_AVX2);
    return g_fails ? 1 : 0;
}
