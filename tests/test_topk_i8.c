/* Exactness test for xeno_xpv4_topk_i8 (INT8 pre-filter + exact re-rank) against
 * the reference xeno_xpv4_topk. Both must return the same top-k (same indices,
 * scores within 1e-4). Header-only; compile with:
 *   gcc -O3 -mavx2 -mfma -ffp-contract=off -fopenmp -std=c99 -Icore \
 *       tests/test_topk_i8.c -o bin/test_topk_i8.exe -lm
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "xeno_xpv4.h"

int main(void) {
    int fails = 0, checks = 0;
    const uint32_t N = 6000, D = 64;
    int k = 8;
    float *K = (float *)malloc((size_t)N * D * sizeof(float));
    for (uint32_t t = 0; t < N; t++)
        for (uint32_t j = 0; j < D; j++) {
            float u = (float)rand() / (float)RAND_MAX - 0.5f;
            /* mix clustered (every 3rd) with uniform to exercise both regimes */
            K[(size_t)t * D + j] = (t % 3 == 0) ? ((float)(t % 7) * 0.5f + u * 0.1f) : u * 4.0f;
        }

    XenoXPv4Index idx;
    if (xeno_xpv4_build(&idx, K, N, D) != 0) { printf("build failed\n"); return 1; }
    if (xeno_xpv4_build_i8(&idx) != 0) { printf("build_i8 failed\n"); return 1; }

    for (int gamma = 0; gamma <= 1; gamma++) {
        for (int rep = 0; rep < 200; rep++) {
            float Q[64];
            for (uint32_t j = 0; j < D; j++) Q[j] = (float)rand() / (float)RAND_MAX - 0.5f;
            XenoXPv4Hit a[16], b[16];
            int na = xeno_xpv4_topk(&idx, Q, k, gamma, 0.0f, a, NULL);
            int nb = xeno_xpv4_topk_i8(&idx, Q, k, gamma, 0.0f, b, NULL);
            checks++;
            if (na != nb) { fails++; continue; }
            for (int i = 0; i < na; i++)
                if (a[i].idx != b[i].idx || fabsf(a[i].score - b[i].score) > 1e-4f) { fails++; break; }
        }
    }
    printf("topk vs topk_i8: %d checks, %d mismatches -- %s\n", checks, fails, fails ? "FAIL" : "PASS");
    xeno_xpv4_free(&idx);
    free(K);

    /* ---- non-multiple-of-8 dimension & k > 64 fallback regression check ---- */
    {
        const uint32_t Nu = 512, Du = 35;
        float *Ku = (float *)malloc((size_t)Nu * Du * sizeof(float));
        for (uint32_t t = 0; t < Nu; t++)
            for (uint32_t j = 0; j < Du; j++)
                Ku[(size_t)t * Du + j] = ((float)rand() / (float)RAND_MAX - 0.5f) * 3.0f;
        XenoXPv4Index uidx;
        if (xeno_xpv4_build(&uidx, Ku, Nu, Du) != 0 || xeno_xpv4_build_i8(&uidx) != 0) {
            printf("unaligned build failed\n");
            free(Ku);
            return 1;
        }
        int ufails = 0;
        for (int gamma = 0; gamma <= 1; gamma++) {
            for (int rep = 0; rep < 32; rep++) {
                float Qu[35];
                for (uint32_t j = 0; j < Du; j++) Qu[j] = (float)rand() / (float)RAND_MAX - 0.5f;
                XenoXPv4Hit a[80], b[80];
                int na = xeno_xpv4_topk(&uidx, Qu, 8, gamma, 0.0f, a, NULL);
                int nb = xeno_xpv4_topk_i8(&uidx, Qu, 8, gamma, 0.0f, b, NULL);
                if (na != nb) { ufails++; continue; }
                for (int i = 0; i < na; i++)
                    if (a[i].idx != b[i].idx || fabsf(a[i].score - b[i].score) > 1e-4f) { ufails++; break; }
                int ka = xeno_xpv4_topk(&uidx, Qu, 80, gamma, 0.0f, a, NULL);
                int kb = xeno_xpv4_topk_i8(&uidx, Qu, 80, gamma, 0.0f, b, NULL);
                if (ka != 80 || kb != 80) { ufails++; continue; }
                for (int i = 0; i < 80; i++)
                    if (a[i].idx != b[i].idx || fabsf(a[i].score - b[i].score) > 1e-4f) { ufails++; break; }
            }
        }
        printf("unaligned D=35 + k=80 fallback: %s\n", ufails ? "FAIL" : "PASS");
        fails += ufails;
        xeno_xpv4_free(&uidx);
        free(Ku);
    }

    /* ---- timing at a larger N: parallel topk vs serial topk_i8 ---- */
    {
        const uint32_t M = 1u << 20;
        float *L = (float *)malloc((size_t)M * D * sizeof(float));
        for (uint32_t t = 0; t < M; t++)
            for (uint32_t j = 0; j < D; j++) L[(size_t)t * D + j] = (float)rand() / (float)RAND_MAX - 0.5f;
        XenoXPv4Index big;
        xeno_xpv4_build(&big, L, M, D);
        xeno_xpv4_build_i8(&big);
        float Q[64]; for (uint32_t j = 0; j < D; j++) Q[j] = (float)rand() / (float)RAND_MAX - 0.5f;
        XenoXPv4Hit h[16];
        double tb = 1e30, ti = 1e30;
        for (int r = 0; r < 8; r++) {
            clock_t t0 = clock(); xeno_xpv4_topk(&big, Q, k, 0, 0.0f, h, NULL); clock_t t1 = clock();
            if ((double)(t1 - t0) < tb) tb = (double)(t1 - t0);
            t0 = clock(); xeno_xpv4_topk_i8(&big, Q, k, 0, 0.0f, h, NULL); t1 = clock();
            if ((double)(t1 - t0) < ti) ti = (double)(t1 - t0);
        }
        double ms = 1000.0 / (double)CLOCKS_PER_SEC;
        printf("timing N=%u: topk(parallel)=%.1f ms | topk_i8(parallel)=%.1f ms | speedup=%.2fx\n",
               M, tb * ms, ti * ms, tb / ti);
        xeno_xpv4_free(&big);
        free(L);
    }
    return fails ? 1 : 0;
}
