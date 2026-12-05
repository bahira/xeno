// dump_block.c - bundle for the asm MLP block + double-precision C reference.
// Block: h = LN(x) * gamma + beta ; g = W1 h ; g = GELU(g) ; y = W2 g ; out = x + y
// Bundle: u64 d | u64 dff | u32 nesc | u32 pad | u8 lut[16] | stream(W1 then W2)
//         | x[d*4] | gamma[d*4] | beta[d*4] | u32 esc_idx[nesc] | u8 esc_e[nesc]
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
    int D = argc > 2 ? atoi(argv[2]) : 32;
    int DF = argc > 3 ? atoi(argv[3]) : 64;
    const char *out = argc > 4 ? argv[4] : "block.bin";
    FILE *f = fopen(path, "rb");
    if (!f) { perror("open"); return 1; }
    fseek(f, 0, SEEK_END); size_t bytes = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
    size_t n0 = bytes / 2;
    uint16_t *bf0 = malloc(n0 * 2);
    if (fread(bf0, 2, n0, f) != n0) return 1;
    fclose(f);
    size_t n = (size_t)(D * DF + D * DF);   // W1 (DF x D) + W2 (D x DF)
    if (n > n0) { fprintf(stderr, "tensor too small\n"); return 1; }
    uint16_t *bf = bf0;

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

    uint64_t rs = 0x1234567ULL;
    float *x = malloc(D * 4), *ga = malloc(D * 4), *be = malloc(D * 4);
    for (int j = 0; j < D; j++) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; x[j] = (float)((int64_t)(rs >> 40) - (1 << 23)) / (float)(1 << 23); }
    for (int j = 0; j < D; j++) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; ga[j] = 0.5f + 0.5f * (float)((int64_t)(rs >> 40) - (1 << 23)) / (float)(1 << 23); }
    for (int j = 0; j < D; j++) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; be[j] = 0.1f * (float)((int64_t)(rs >> 40) - (1 << 23)) / (float)(1 << 23); }

    FILE *o = fopen(out, "wb");
    if (!o) { perror("out"); return 1; }
    uint64_t dd = D, df = DF; uint32_t ne = (uint32_t)nesc, pad = 0;
    fwrite(&dd, 8, 1, o); fwrite(&df, 8, 1, o); fwrite(&ne, 4, 1, o); fwrite(&pad, 4, 1, o);
    fwrite(L.exp_lut, 1, 16, o);
    fwrite(stream, 1, groups * 12, o);
    fwrite(x, 4, D, o); fwrite(ga, 4, D, o); fwrite(be, 4, D, o);
    fwrite(esc_idx, 4, nesc, o); fwrite(esc_e, 1, nesc, o);
    fclose(o);

    // C reference (double)
    double h[256]; double mean = 0, var = 0;
    for (int j = 0; j < D; j++) mean += x[j];
    mean /= D;
    for (int j = 0; j < D; j++) { double d = x[j] - mean; var += d * d; }
    var /= D;
    double inv = 1.0 / sqrt(var + 1e-5);
    for (int j = 0; j < D; j++) h[j] = (x[j] - mean) * inv * ga[j] + be[j];
    double g[256];
    for (int o2 = 0; o2 < DF; o2++) {
        double s = 0;
        for (int j = 0; j < D; j++) { uint32_t w = (uint32_t)bf[o2 * D + j] << 16; float v; memcpy(&v, &w, 4); s += (double)v * h[j]; }
        g[o2] = s / (1.0 + exp(-1.702 * s));
    }
    double y[256];
    for (int o2 = 0; o2 < D; o2++) {
        double s = 0;
        for (int j = 0; j < DF; j++) { uint32_t w = (uint32_t)bf[D * DF + o2 * DF + j] << 16; float v; memcpy(&v, &w, 4); s += (double)v * g[j]; }
        y[o2] = s;
    }
    double sum = 0, mn = 1e30, mx = -1e30; int amax = 0;
    for (int j = 0; j < D; j++) { double v = x[j] + y[j]; sum += v; if (v < mn) mn = v; if (v > mx) { mx = v; amax = j; } }
    printf("d=%d dff=%d nesc=%zu bundle=%zu B\n", D, DF, nesc, (size_t)(40 + groups * 12 + D * 12 + nesc * 5));
    printf("C: sum=%.9f min=%.9f max=%.9f argmax=%d\n", sum, mn, mx, amax);
    free(bf0); free(stream); free(esc_idx); free(esc_e); free(x); free(ga); free(be);
    return 0;
}
