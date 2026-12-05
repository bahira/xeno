// dump_stream.c - write the XENO in-register GEMV bundle for the pure-asm kernel.
// Bundle: u64 n | u32 nesc | u32 pad | u8 lut[16] | stream[12*n/8] | x[n*4]
//         | u32 esc_idx[nesc] | u8 esc_e[nesc]
// Also prints the C AVX2 dot as 8 hex digits of the float bits (the asm must match).
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <immintrin.h>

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
    int SCALE = argc > 2 ? atoi(argv[2]) : 1;
    const char *out = argc > 3 ? argv[3] : "bundle.bin";
    FILE *f = fopen(path, "rb");
    if (!f) { perror("open"); return 1; }
    fseek(f, 0, SEEK_END); size_t bytes = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
    size_t n0 = bytes / 2;
    uint16_t *bf0 = malloc(n0 * 2);
    if (fread(bf0, 2, n0, f) != n0) return 1;
    fclose(f);
    size_t n = (n0 * SCALE) & ~(size_t)31;
    uint16_t *bf = malloc(n * 2);
    for (size_t i = 0; i < n; i++) bf[i] = bf0[i % n0];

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

    float *x = malloc(n * 4);
    uint64_t rs = 0x1234567ULL;
    for (size_t i = 0; i < n; i++) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; x[i] = (float)((int64_t)(rs >> 40) - (1 << 23)) / (float)(1 << 23); }

    // C reference: exact same loop as ingemv_final.c
    const __m256i exp_lut_v = _mm256_setr_epi8(
        L.exp_lut[0],L.exp_lut[1],L.exp_lut[2],L.exp_lut[3],L.exp_lut[4],L.exp_lut[5],L.exp_lut[6],L.exp_lut[7],
        L.exp_lut[8],L.exp_lut[9],L.exp_lut[10],L.exp_lut[11],L.exp_lut[12],L.exp_lut[13],L.exp_lut[14],L.exp_lut[15],
        L.exp_lut[0],L.exp_lut[1],L.exp_lut[2],L.exp_lut[3],L.exp_lut[4],L.exp_lut[5],L.exp_lut[6],L.exp_lut[7],
        L.exp_lut[8],L.exp_lut[9],L.exp_lut[10],L.exp_lut[11],L.exp_lut[12],L.exp_lut[13],L.exp_lut[14],L.exp_lut[15]);
    const __m256i hi_bytes = _mm256_set1_epi32((int)0x80808000u);
    const __m256i m80 = _mm256_set1_epi32(0x80), m7f = _mm256_set1_epi32(0x7F);

    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    const uint8_t *p = stream;
    for (size_t i = 0; i + 32 <= n; i += 32, p += 48) {
        for (int h = 0; h < 4; h++) {
            const uint8_t *q = p + h * 12;
            __m256i m32 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(q + 4)));
            __m128i c4 = _mm_cvtsi32_si128(*(const int *)q);
            __m128i lo8 = _mm_and_si128(c4, _mm_set1_epi8(0x0F));
            __m128i hi8 = _mm_and_si128(_mm_srli_epi16(c4, 4), _mm_set1_epi8(0x0F));
            __m256i code8 = _mm256_cvtepu8_epi32(_mm_unpacklo_epi8(lo8, hi8));
            __m256i e = _mm256_shuffle_epi8(exp_lut_v, _mm256_or_si256(code8, hi_bytes));
            __m256i u = _mm256_or_si256(_mm256_or_si256(_mm256_slli_epi32(_mm256_and_si256(m32, m80), 24), _mm256_slli_epi32(e, 23)), _mm256_slli_epi32(_mm256_and_si256(m32, m7f), 16));
            __m256 wv = _mm256_castsi256_ps(u);
            size_t j = i + h * 8;
            if (h == 0) a0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x + j), a0);
            else if (h == 1) a1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x + j), a1);
            else if (h == 2) a2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x + j), a2);
            else a3 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x + j), a3);
        }
    }
    __m256 s = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
    float tmp[8]; _mm256_storeu_ps(tmp, s);
    float a = 0; for (int k = 0; k < 8; k++) a += tmp[k];
    for (size_t k = 0; k < nesc; k++) {
        uint32_t idx = esc_idx[k];
        uint8_t mm = stream[(idx / 8) * 12 + 4 + (idx % 8)];
        uint32_t uw = ((uint32_t)(mm >> 7) << 31) | ((uint32_t)(mm & 0x7F) << 16);
        uint32_t ur = uw | ((uint32_t)esc_e[k] << 23);
        float wrong, right; memcpy(&wrong, &uw, 4); memcpy(&right, &ur, 4);
        a += (right - wrong) * x[idx];
    }
    uint32_t abits; memcpy(&abits, &a, 4);
    double ref = 0; for (size_t i = 0; i < n; i++) { uint32_t w = (uint32_t)bf[i] << 16; float g; memcpy(&g, &w, 4); ref += (double)g * (double)x[i]; }

    // write the bundle
    FILE *o = fopen(out, "wb");
    if (!o) { perror("out"); return 1; }
    uint64_t nn = n; uint32_t ne = (uint32_t)nesc, pad = 0;
    fwrite(&nn, 8, 1, o); fwrite(&ne, 4, 1, o); fwrite(&pad, 4, 1, o);
    fwrite(L.exp_lut, 1, 16, o);
    fwrite(stream, 1, groups * 12, o);
    fwrite(x, 4, n, o);
    fwrite(esc_idx, 4, nesc, o);
    fwrite(esc_e, 1, nesc, o);
    fclose(o);

    printf("n=%zu nesc=%zu bundle=%zu B  C_avx_bits=%08x  C_avx=%.6f  double_ref=%.6f  |avx-ref|=%.2e\n",
           n, nesc, (size_t)(32 + groups * 12 + n * 4 + nesc * 5), abits, (double)a, ref, fabs((double)a - ref) / fabs(ref));
    free(bf0); free(bf); free(stream); free(esc_idx); free(esc_e); free(x);
    return 0;
}
