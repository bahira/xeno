// Generates the inputs of benchmarks/gemv_bench.c: raw.bin (synthetic BF16 weights),
// payload.bin (XENO v7, single mode: gemv_bench only decodes v7 blocks) and offs.bin (one uint64 offset per block).
// Deterministic (fixed seed), so a CI run is comparable with a later one.
// Build: gcc -O3 -mavx2 -mfma -mbmi2 -fopenmp gemv_gen.c -I core -o gemv_gen -lm
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "xeno_cross.h"

// Mirrors XENO_V7_BLK from xeno_core.h: the two headers redefine the same symbols,
// so only the codec header is included here and the v7 block size is restated.
#define GEMV_BLK 16384u

static uint64_t rs = 0x9E3779B97F4A7C15ull;
static uint64_t next(void) {
    rs ^= rs << 13;
    rs ^= rs >> 7;
    rs ^= rs << 17;
    return rs;
}

int main(int argc, char **argv) {
    uint32_t nblk = argc > 1 ? (uint32_t)atoi(argv[1]) : 512;
    uint32_t cols = argc > 2 ? (uint32_t)atoi(argv[2]) : 512;
    const char *dir = argc > 3 ? argv[3] : ".";
    size_t n = (size_t)nblk * GEMV_BLK;
    if (cols == 0 || GEMV_BLK % cols) {
        fprintf(stderr, "cols must divide %d\n", GEMV_BLK);
        return 1;
    }
    uint16_t *w = malloc(n * sizeof(uint16_t));
    uint8_t *pay = malloc(n * 2 + (size_t)nblk * 64);
    size_t *off = malloc(((size_t)nblk + 1) * sizeof(size_t));
    if (!w || !pay || !off) {
        fprintf(stderr, "oom\n");
        return 1;
    }
    // BF16 with a realistic exponent spread around 2^-7..2^-1 and random signs/mantissas.
    for (size_t i = 0; i < n; i++) {
        uint16_t e = (uint16_t)(120 + (int)(next() % 7) - 3);
        uint16_t m = (uint16_t)(next() & 0x7F);
        uint16_t s = (uint16_t)((next() >> 32) & 1);
        w[i] = (uint16_t)((s << 15) | (e << 7) | m);
    }
    size_t pn = xeno_compress_bf16(w, n, pay, off);

    char p[1024];
    FILE *f;
    snprintf(p, sizeof p, "%s/raw.bin", dir);
    if (!(f = fopen(p, "wb"))) { perror(p); return 1; }
    fwrite(w, sizeof(uint16_t), n, f);
    fclose(f);
    snprintf(p, sizeof p, "%s/payload.bin", dir);
    if (!(f = fopen(p, "wb"))) { perror(p); return 1; }
    fwrite(pay, 1, pn, f);
    fclose(f);
    // gemv_bench derives nb = file_bytes / 8: exactly nblk uint64 offsets, no sentinel.
    uint64_t *off64 = malloc((size_t)nblk * sizeof(uint64_t));
    for (uint32_t b = 0; b < nblk; b++) off64[b] = (uint64_t)off[b];
    snprintf(p, sizeof p, "%s/offs.bin", dir);
    if (!(f = fopen(p, "wb"))) { perror(p); return 1; }
    fwrite(off64, sizeof(uint64_t), nblk, f);
    fclose(f);
    printf("blocks=%u cols=%u weights=%zu raw=%.1fMB v7=%.1fMB (%.2f%%)\n",
           nblk, cols, n, n * 2 / 1e6, pn / 1e6, 100.0 * pn / (n * 2.0));
    return 0;
}
