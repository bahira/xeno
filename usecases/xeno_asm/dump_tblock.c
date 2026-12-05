// dump_tblock.c - bundle for the asm transformer block + token loop, and the
// double-precision C reference.
// Per token: h=LN1(x); q=Wq h; k=Wk h; v=Wv h; cache k,v; per head softmax(q K^T/sqrt(hd)) V;
//            x += Wo o; h=LN2(x); g=W1 h; g=GELU(g); x += W2 g
// Bundle: u64 T | u64 d | u64 H | u64 dff | u64 nesc | u8 lut[16] | stream
//         | x0[d] | g1[d] b1[d] g2[d] b2[d] | u32 esc_idx | u8 esc_e
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

// same polynomial exp as the asm kernel (float)
static float expf_poly(float x) {
    float t = x * 1.4426950408889634f;
    int n = (int)lrintf(t);
    float f;
    if (n < -126) { n = -126; f = 0.0f; }
    else if (n > 127) { n = 127; f = 0.0f; }
    else f = t - (float)n;
    float p = 0.0013333558146428f;
    p = p * f + 0.0096181291076285f;
    p = p * f + 0.0555041086648216f;
    p = p * f + 0.2402265069591007f;
    p = p * f + 0.6931471805599453f;
    p = p * f + 1.0f;
    uint32_t bits = (uint32_t)(n + 127) << 23;
    float scale; memcpy(&scale, &bits, 4);
    return p * scale;
}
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
    int T = argc > 2 ? atoi(argv[2]) : 4;
    int D = argc > 3 ? atoi(argv[3]) : 32;
    int H = argc > 4 ? atoi(argv[4]) : 2;
    int DF = argc > 5 ? atoi(argv[5]) : 64;
    int NB = argc > 6 ? atoi(argv[6]) : 2;
    int P = argc > 7 ? atoi(argv[7]) : 2;
    unsigned char prompt[256]; for (int i = 0; i < P && i < 256; i++) prompt[i] = (unsigned char)(('A' + i) % D);
    const char *out = argc > 8 ? argv[8] : "tblock.bin";
    FILE *f = fopen(path, "rb");
    if (!f) { perror("open"); return 1; }
    fseek(f, 0, SEEK_END); size_t bytes = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
    size_t n0 = bytes / 2;
    uint16_t *bf0 = malloc(n0 * 2);
    if (fread(bf0, 2, n0, f) != n0) return 1;
    fclose(f);
    size_t n = (size_t)NB * (4 * D * D + 2 * D * DF);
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
    float *x0 = malloc(D * 4);
    for (int i = 0; i < D; i++) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; x0[i] = (float)((int64_t)(rs >> 40) - (1 << 23)) / (float)(1 << 23); }
    float *g1 = malloc((size_t)NB * D * 4), *b1 = malloc((size_t)NB * D * 4), *g2 = malloc((size_t)NB * D * 4), *b2 = malloc((size_t)NB * D * 4);
    float *E = malloc((size_t)D * D * 4);
    for (int i = 0; i < D * D; i++) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; E[i] = (float)((int64_t)(rs >> 40) - (1 << 23)) / (float)(1 << 23); }
    for (int i = 0; i < NB * D; i++) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; g1[i] = 0.5f + 0.5f * (float)((int64_t)(rs >> 40) - (1 << 23)) / (float)(1 << 23); }
    for (int i = 0; i < NB * D; i++) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; b1[i] = 0.1f * (float)((int64_t)(rs >> 40) - (1 << 23)) / (float)(1 << 23); }
    for (int i = 0; i < NB * D; i++) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; g2[i] = 0.5f + 0.5f * (float)((int64_t)(rs >> 40) - (1 << 23)) / (float)(1 << 23); }
    for (int i = 0; i < NB * D; i++) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; b2[i] = 0.1f * (float)((int64_t)(rs >> 40) - (1 << 23)) / (float)(1 << 23); }

    FILE *o = fopen(out, "wb");
    if (!o) { perror("out"); return 1; }
    uint64_t tt = T, dd = D, hh = H, df = DF, nb = NB, ne = nesc, pp = P;
    fwrite(&tt, 8, 1, o); fwrite(&dd, 8, 1, o); fwrite(&hh, 8, 1, o); fwrite(&df, 8, 1, o); fwrite(&nb, 8, 1, o); fwrite(&ne, 8, 1, o); fwrite(&pp, 8, 1, o);
    fwrite(L.exp_lut, 1, 16, o);
    fwrite(stream, 1, groups * 12, o);
    fwrite(x0, 4, D, o); fwrite(g1, 4, (size_t)NB * D, o); fwrite(b1, 4, (size_t)NB * D, o); fwrite(g2, 4, (size_t)NB * D, o); fwrite(b2, 4, (size_t)NB * D, o);
    fwrite(E, 4, (size_t)D * D, o);
    fwrite(prompt, 1, P, o);
    fwrite(esc_idx, 4, nesc, o); fwrite(esc_e, 1, nesc, o);
    fclose(o);

    // ---- C reference (double) ----
    int hd = D / H;
    double *x = malloc(D * sizeof(double));
    for (int i = 0; i < D; i++) x[i] = x0[i];
    double *Kc = calloc((size_t)NB * T * D, sizeof(double)), *Vc = calloc((size_t)NB * T * D, sizeof(double));
    double h[256], q[256], k[256], v[256], o2[256], g[256], p[256];
    uint32_t rng = 0x12345678u;
    int seq[256];
    for (int t = 0; t < T; t++) {
    for (int b = 0; b < NB; b++) {
        int bw = b * (4 * D * D + 2 * D * DF);
        // LN1
        double mean = 0, var = 0;
        for (int j = 0; j < D; j++) mean += x[j];
        mean /= D;
        for (int j = 0; j < D; j++) { double d = x[j] - mean; var += d * d; }
        var /= D; double inv = 1.0 / sqrt(var + 1e-5);
        for (int j = 0; j < D; j++) h[j] = (x[j] - mean) * inv * g1[b * D + j] + b1[b * D + j];
        for (int r = 0; r < D; r++) {
            double sq = 0, sk = 0, sv = 0;
            for (int j = 0; j < D; j++) {
                uint32_t wq = (uint32_t)bf[bw + r * D + j] << 16, wk = (uint32_t)bf[bw + D * D + r * D + j] << 16, wv = (uint32_t)bf[bw + 2 * D * D + r * D + j] << 16;
                float fq, fk, fv; memcpy(&fq, &wq, 4); memcpy(&fk, &wk, 4); memcpy(&fv, &wv, 4);
                sq += (double)fq * h[j]; sk += (double)fk * h[j]; sv += (double)fv * h[j];
            }
            q[r] = sq; Kc[(b * T + t) * D + r] = sk; Vc[(b * T + t) * D + r] = sv;
        }
        for (int hh2 = 0; hh2 < H; hh2++) {
            double mx = -1e30;
            for (int j = 0; j <= t; j++) {
                double s = 0;
                for (int u = 0; u < hd; u++) s += q[hh2 * hd + u] * Kc[(b * T + j) * D + hh2 * hd + u];
                p[j] = s / sqrt((double)hd); if (p[j] > mx) mx = p[j];
            }
            double sum = 0;
            for (int j = 0; j <= t; j++) { p[j] = exp(p[j] - mx); sum += p[j]; }
            for (int j = 0; j <= t; j++) p[j] /= sum;
            for (int u = 0; u < hd; u++) {
                double acc = 0;
                for (int j = 0; j <= t; j++) acc += p[j] * Vc[(b * T + j) * D + hh2 * hd + u];
                o2[hh2 * hd + u] = acc;
            }
        }
        for (int r = 0; r < D; r++) {
            double s = 0;
            for (int j = 0; j < D; j++) { uint32_t w = (uint32_t)bf[bw + 3 * D * D + r * D + j] << 16; float fv; memcpy(&fv, &w, 4); s += (double)fv * o2[j]; }
            x[r] += s;
        }
        // LN2 + MLP
        mean = 0; var = 0;
        for (int j = 0; j < D; j++) mean += x[j];
        mean /= D;
        for (int j = 0; j < D; j++) { double d = x[j] - mean; var += d * d; }
        var /= D; inv = 1.0 / sqrt(var + 1e-5);
        for (int j = 0; j < D; j++) h[j] = (x[j] - mean) * inv * g2[b * D + j] + b2[b * D + j];
        for (int r = 0; r < DF; r++) {
            double s = 0;
            for (int j = 0; j < D; j++) { uint32_t w = (uint32_t)bf[bw + (4 * D * D) + r * D + j] << 16; float fv; memcpy(&fv, &w, 4); s += (double)fv * h[j]; }
            g[r] = s / (1.0 + exp(-1.702 * s));
        }
        for (int r = 0; r < D; r++) {
            double s = 0;
            for (int j = 0; j < DF; j++) { uint32_t w = (uint32_t)bf[bw + (4 * D * D + D * DF) + r * DF + j] << 16; float fv; memcpy(&fv, &w, 4); s += (double)fv * g[j]; }
            x[r] += s;
        }
    }
    for (int j = 0; j < D; j++) x[j] = (float)x[j];  // emulate the asm's float32 hidden state
    // sample from the final hidden state, then embed the token for the next step
    float mxf = (float)x[0];
    for (int j = 1; j < D; j++) if ((float)x[j] > mxf) mxf = (float)x[j];
    float e2[256], s2 = 0;
    for (int j = 0; j < D; j++) { e2[j] = expf_poly((float)x[j] - mxf); s2 += e2[j]; }
    float ps = 0;
    for (int j = 0; j < D; j++) { e2[j] /= s2; ps += e2[j]; }
    int tok = D - 1;
    if (t < P) { tok = prompt[t]; }
    else {
    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
    float u = (float)(rng >> 8) * (1.0f / 16777216.0f);
    float target = u * ps, acc = 0;
    if (t == P) {
        float fs = 0, fmn = (float)x[0], fmx = (float)x[0];
        double ds = 0, dmn = x[0], dmx = x[0];
        for (int j = 0; j < D; j++) { float v = (float)x[j]; fs += v; if (v < fmn) fmn = v; if (v > fmx) fmx = v; ds += x[j]; if (x[j] < dmn) dmn = x[j]; if (x[j] > dmx) dmx = x[j]; }
        fprintf(stderr, "hidden float: sum=%.9g min=%.9g max=%.9g | double: sum=%.9g min=%.9g max=%.9g\n", fs, fmn, fmx, ds, dmn, dmx);
        float best = 1e9f, acc2 = 0;
        for (int j = 0; j < D; j++) { acc2 += e2[j]; float dd = fabsf(acc2 - target); if (dd < best) best = dd; }
        fprintf(stderr, "first sample: target=%.9f nearest_CDF_boundary=%.3e relative=%.3e\n", target, best, best / (ps > 0 ? ps : 1));
    }
    for (int j = 0; j < D; j++) { acc += e2[j]; if (acc >= target) { tok = j; break; } }
    }
    seq[t] = tok;
    for (int j = 0; j < D; j++) x[j] = E[tok * D + j];
    }
    printf("T=%d d=%d H=%d dff=%d NB=%d hd=%d nesc=%zu\n", T, D, H, DF, NB, hd, nesc);
    printf("C text:");
    for (int t = P; t < T; t++) printf("%02x", seq[t] & 0xFF);
    printf("\n");
    free(bf0); free(stream); free(esc_idx); free(esc_e); free(x0); free(g1); free(b1); free(g2); free(b2); free(E);
    return 0;
}
