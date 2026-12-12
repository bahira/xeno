/* Isolated microbenchmark for xeno_xpv4_eval_chunk (the hot dot-product loop).
 * Times only the changed function so a 5-10% SIMD effect is visible above the
 * noise of the full pipeline. Reports the minimum ns per 16-key chunk over many
 * reps. Compile against a given core/xeno_xpv4.h; compare baseline vs variant.
 *
 *   gcc -O3 -mavx2 -mfma -ffp-contract=off -std=c99 -Icore \
 *       benchmarks/bench_eval_chunk.c -o bench_eval_chunk -lm
 */
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "xeno_xpv4.h"

int main(void) {
    const uint32_t d_pad = 64, len = XENO_XPV4_CHUNK; /* 16 keys */
    XenoXPv4Index idx;
    for (size_t i = 0; i < sizeof(idx); i++) ((unsigned char *)&idx)[i] = 0;
    idx.d_pad = d_pad;
    idx.keys  = (float *)xeno_xpv4_aligned_alloc((size_t)len * d_pad * sizeof(float));
    idx.k_norm2 = (float *)xeno_xpv4_aligned_alloc(len * sizeof(float));
    float q_pad[64];
    for (uint32_t i = 0; i < len * d_pad; i++) idx.keys[i] = (float)((int)(i * 2654435761u % 1000) - 500) / 500.0f;
    for (uint32_t i = 0; i < len; i++) idx.k_norm2[i] = 1.0f + (float)(i % 5);
    for (uint32_t i = 0; i < d_pad; i++) q_pad[i] = (float)((int)(i * 40503u % 200) - 100) / 100.0f;

    float scores[XENO_XPV4_CHUNK];
    double best = 1e30;
    for (int trial = 0; trial < 8; trial++) {
        const int reps = 2000000;
        clock_t t0 = clock();
        float acc = 0.0f;
        for (int r = 0; r < reps; r++) {
            xeno_xpv4_eval_chunk(&idx, 0, len, q_pad, 0, 1.0f, scores);
            acc += scores[r & (len - 1)];
        }
        clock_t t1 = clock();
        if (acc == 12345.0f) puts("unreachable"); /* keep the loop from being optimised out */
        double ns = (double)(t1 - t0) * 1e9 / ((double)CLOCKS_PER_SEC * (double)reps);
        if (ns < best) best = ns;
    }
    printf("eval_chunk(16 keys, d=64): min %.2f ns/chunk  (%.3f ns/key)\n", best, best / len);
    xeno_xpv4_aligned_free(idx.keys);
    xeno_xpv4_aligned_free(idx.k_norm2);
    return 0;
}
