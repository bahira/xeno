// dump_layer.c - bundle for the pure-asm layer kernel + C reference.
// Bundle: u64 rows | u64 cols | u32 nesc | u32 pad | u8 lut[16]
//         | stream[12*rows*cols/8] | x[cols*4] | u32 esc_idx[nesc] | u8 esc_e[nesc]
// C reference: y = W x (double), softmax, argmax, categorical sample (same PRNG).
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

typedef struct { uint8_t exp_lut[16]; uint8_t lmap[256]; } lut_t;
static void build_lut(lut_t *L, const uint16_t *bf, size_t n) {
    uint32_t cnt[256] = {0};
    for (size_t i = 0; i < n; i++) cnt[(bf[i] >> 7) & 0xFF]++;
    memset(L->lmap, 15, 256); memset(L->exp_lut, 0, 16);
    for (int c = 0; c < 15; c++) {
        int best = -1; uint32_t bc = 0;
        for (int e = 0; e < 256; e++)
            if (L->lmap[e] == 15 && (best < 0 || cnt[e] > bc)) { best = e; bc = cnt[e]; }
        L->lmap[best] = c; L->exp_lut[c] = best;
    }
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "down0.bf16";
    int ROWS = argc > 2 ? atoi(argv[2]) : 64;
    int COLS = argc > 3 ? atoi(argv[3]) : 512;
    const char *out = argc > 4 ? argv[4] : "layer.bin";
    FILE *f = fopen(path, "rb");
    if (!f) { perror("open"); return 1; }
    fseek(f, 0, SEEK_END); size_t bytes = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
    size_t n0 = bytes / 2;
    uint16_t *bf0 = malloc(n0 * 2);
    if (fread(bf0, 2, n0, f) != n0) return 1;
    fclose(f);
    size_t n = (size_t)ROWS * COLS;
    if (n > n0) { fprintf(stderr, "tensor too small\n"); return 1; }
    uint16_t *bf = bf0;   // first ROWS*COLS weights

    lut_t L; build_lut(&L, bf, n);

    size_t groups = n / 8;
    uint8_t *stream = malloc(groups * 12 + 64);
    uint32_t *esc_idx = malloc(n * 4);
    uint8_t *esc_e = malloc(n);
    size_t nesc = 0;
    for (size_t g = 0; g < groups; g++) {
        uint8_t *p = stream + g * 12;
        memset(p, 0, 4);
        for (int j = 0; j < 8; j++) {
            uint16_t u = bf[g * 8 + j];
            uint8_t e = (u >> 7) & 0xFF, s = (u >> 15) & 1, m = u & 0x7F;
            uint8_t c = L.lmap[e];
            p[j >> 1] |= (uint8_t)(c << ((j & 1) * 4));
            p[4 + j] = (uint8_t)((s << 7) | m);
            if (c == 15) { esc_idx[nesc] = (uint32_t)(g * 8 + j); esc_e[nesc] = e; nesc++; }
        }
    }

    float *x = malloc(COLS * 4);
    uint64_t rs = 0x1234567ULL;
    for (int j = 0; j < COLS; j++) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; x[j] = (float)((int64_t)(rs >> 40) - (1 << 23)) / (float)(1 << 23); }

    FILE *o = fopen(out, "wb");
    if (!o) { perror("out"); return 1; }
    uint64_t rr = ROWS, cc = COLS; uint32_t ne = (uint32_t)nesc, pad = 0;
    fwrite(&rr, 8, 1, o); fwrite(&cc, 8, 1, o); fwrite(&ne, 4, 1, o); fwrite(&pad, 4, 1, o);
    fwrite(L.exp_lut, 1, 16, o);
    fwrite(stream, 1, groups * 12, o);
    fwrite(x, 4, COLS, o);
    fwrite(esc_idx, 4, nesc, o);
    fwrite(esc_e, 1, nesc, o);
    fclose(o);

    // C reference (double)
    double *y = malloc(ROWS * sizeof(double));
    for (int r = 0; r < ROWS; r++) {
        double s = 0;
        for (int j = 0; j < COLS; j++) {
            uint32_t w = (uint32_t)bf[r * COLS + j] << 16; float g; memcpy(&g, &w, 4);
            s += (double)g * (double)x[j];
        }
        y[r] = s;
    }
    double m = y[0]; int amax = 0;
    for (int r = 1; r < ROWS; r++) if (y[r] > m) { m = y[r]; amax = r; }
    double *e = malloc(ROWS * sizeof(double)), sum = 0;
    for (int r = 0; r < ROWS; r++) { e[r] = exp(y[r] - m); sum += e[r]; }
    double *p = malloc(ROWS * sizeof(double)), psum = 0;
    for (int r = 0; r < ROWS; r++) { p[r] = e[r] / sum; psum += p[r]; }
    uint32_t st = 0x12345678u;
    st ^= st << 13; st ^= st >> 17; st ^= st << 5;
    double u = (double)(st >> 8) * (1.0 / 16777216.0);
    double target = u * psum;
    int samp = ROWS - 1; double acc = 0;
    for (int r = 0; r < ROWS; r++) { acc += p[r]; if (acc >= target) { samp = r; break; } }

    printf("rows=%d cols=%d nesc=%zu bundle=%zu B\n", ROWS, COLS, nesc, (size_t)(40 + groups * 12 + COLS * 4 + nesc * 5));
    printf("C: argmax=%d sample=%d psum=%.9f p[sample]=%.9f u=%.9f\n", amax, samp, psum, p[samp], u);
    free(bf0); free(stream); free(esc_idx); free(esc_e); free(x); free(y); free(e); free(p);
    return 0;
}
