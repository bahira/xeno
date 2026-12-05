// dump_attn.c - bundle for the asm multi-head attention + C reference (double).
// out = X + (softmax(Q K^T / sqrt(hd)) V) Wo^T, Q = X Wq^T, K = X Wk^T, V = X Wv^T
// Bundle: u64 S | u64 d | u64 H | u64 nesc | u8 lut[16] | stream(4*d*d)
//         | X[S*d*4] | u32 esc_idx[nesc] | u8 esc_e[nesc]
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
    int S = argc > 2 ? atoi(argv[2]) : 4;
    int D = argc > 3 ? atoi(argv[3]) : 32;
    int H = argc > 4 ? atoi(argv[4]) : 2;
    const char *out = argc > 5 ? argv[5] : "attn.bin";
    FILE *f = fopen(path, "rb");
    if (!f) { perror("open"); return 1; }
    fseek(f, 0, SEEK_END); size_t bytes = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
    size_t n0 = bytes / 2;
    uint16_t *bf0 = malloc(n0 * 2);
    if (fread(bf0, 2, n0, f) != n0) return 1;
    fclose(f);
    size_t n = (size_t)(4 * D * D);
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
    float *X = malloc((size_t)S * D * 4);
    for (int i = 0; i < S * D; i++) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; X[i] = (float)((int64_t)(rs >> 40) - (1 << 23)) / (float)(1 << 23); }

    FILE *o = fopen(out, "wb");
    if (!o) { perror("out"); return 1; }
    uint64_t ss = S, dd = D, hh = H, ne = nesc;
    fwrite(&ss, 8, 1, o); fwrite(&dd, 8, 1, o); fwrite(&hh, 8, 1, o); fwrite(&ne, 8, 1, o);
    fwrite(L.exp_lut, 1, 16, o);
    fwrite(stream, 1, groups * 12, o);
    fwrite(X, 4, (size_t)S * D, o);
    fwrite(esc_idx, 4, nesc, o);
    fwrite(esc_e, 1, nesc, o);
    fclose(o);

    // C reference (double)
    int hd = D / H;
    double *Q = calloc((size_t)S * D, sizeof(double)), *K = calloc((size_t)S * D, sizeof(double)), *V = calloc((size_t)S * D, sizeof(double));
    double *O = calloc((size_t)S * D, sizeof(double)), *Y = calloc((size_t)S * D, sizeof(double));
    for (int i = 0; i < S; i++) for (int o2 = 0; o2 < D; o2++) {
        double sq = 0, sk = 0, sv = 0;
        for (int j = 0; j < D; j++) {
            uint32_t wq = (uint32_t)bf[o2 * D + j] << 16, wk = (uint32_t)bf[D * D + o2 * D + j] << 16, wv = (uint32_t)bf[2 * D * D + o2 * D + j] << 16;
            float fq, fk, fv; memcpy(&fq, &wq, 4); memcpy(&fk, &wk, 4); memcpy(&fv, &wv, 4);
            sq += (double)fq * X[i * D + j]; sk += (double)fk * X[i * D + j]; sv += (double)fv * X[i * D + j];
        }
        Q[i * D + o2] = sq; K[i * D + o2] = sk; V[i * D + o2] = sv;
    }
    for (int h = 0; h < H; h++) for (int i = 0; i < S; i++) {
        double sc[256], mx = -1e30;
        for (int j = 0; j < S; j++) {
            double s = 0;
            for (int t = 0; t < hd; t++) s += Q[i * D + h * hd + t] * K[j * D + h * hd + t];
            sc[j] = s / sqrt((double)hd); if (sc[j] > mx) mx = sc[j];
        }
        double sum = 0;
        for (int j = 0; j < S; j++) { sc[j] = exp(sc[j] - mx); sum += sc[j]; }
        for (int j = 0; j < S; j++) sc[j] /= sum;
        for (int t = 0; t < hd; t++) {
            double acc = 0;
            for (int j = 0; j < S; j++) acc += sc[j] * V[j * D + h * hd + t];
            O[i * D + h * hd + t] = acc;
        }
    }
    for (int i = 0; i < S; i++) for (int o2 = 0; o2 < D; o2++) {
        double s = 0;
        for (int j = 0; j < D; j++) { uint32_t w = (uint32_t)bf[3 * D * D + o2 * D + j] << 16; float v; memcpy(&v, &w, 4); s += (double)v * O[i * D + j]; }
        Y[i * D + o2] = s;
    }
    double sum = 0, mn = 1e30, mx = -1e30; int amax = 0;
    for (int i = 0; i < S * D; i++) { double v = X[i] + Y[i]; sum += v; if (v < mn) mn = v; if (v > mx) { mx = v; amax = i; } }
    printf("S=%d d=%d H=%d hd=%d nesc=%zu bundle=%zu B\n", S, D, H, hd, nesc, (size_t)(48 + groups * 12 + S * D * 4 + nesc * 5));
    printf("C: sum=%.9f min=%.9f max=%.9f argmax=%d\n", sum, mn, mx, amax);
    free(bf0); free(stream); free(esc_idx); free(esc_e); free(X);
    return 0;
}
