// Fused SiLU kernel: SPEAR fast slot vs exact, AVX2, in C (no torch overhead).
//
//   exact: x / (1 + expf(-x))        - one libm expf per element (scalar)
//   fast : 1.016356*max(x,0) - 0.15849 - pure AVX2 max/mul/sub, no exp
//
// Also reports the max error of the fast slot on the sampled range, so speed
// and accuracy are read together.
//
// Build: gcc -O3 -mavx2 -mfma bench_silu_kernel.c -o bench_silu_kernel.exe -lm

#include <immintrin.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "xeno_act_certified.h"

#define N (1 << 24)

static double now(void) { return (double)clock() / CLOCKS_PER_SEC; }

static void silu_exact(const float *x, float *y, int n) {
    for (int i = 0; i < n; i++) y[i] = x[i] / (1.0f + expf(-x[i]));
}

static void silu_fast(const float *x, float *y, int n) {
    const __m256 a = _mm256_set1_ps(1.016356f), b = _mm256_set1_ps(0.15848979f), z = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        _mm256_storeu_ps(y + i, _mm256_fmsub_ps(a, _mm256_max_ps(v, z), b));
    }
    for (; i < n; i++) y[i] = 1.016356f * (x[i] > 0 ? x[i] : 0) - 0.15848979f;
}

// certified Chebyshev polynomial (core/xeno_act_certified.h, proved bound XEN_ACT_SILU_BOUND)
static void silu_certified(const float *x, float *y, int n) {
    for (int i = 0; i < n; i++) y[i] = (float)xen_act_silu((double)x[i]);
}

int main(void) {
    float *x = _mm_malloc(N * 4, 64), *y = _mm_malloc(N * 4, 64);
    unsigned s = 12345;
    for (int i = 0; i < N; i++) {  // activation-like range: N(0, 1.5)
        s = s * 1103515245u + 12345u;
        float u1 = ((s >> 8) + 0.5f) / 16777216.0f;
        s = s * 1103515245u + 12345u;
        float u2 = ((s >> 8) + 0.5f) / 16777216.0f;
        x[i] = 1.5f * sqrtf(-2 * logf(u1)) * cosf(6.2831853f * u2);
    }
    double best_e = 1e9, best_f = 1e9, best_c = 1e9;
    for (int r = 0; r < 9; r++) {
        double t0 = now(); silu_exact(x, y, N); double te = now() - t0;
        if (te < best_e) best_e = te;
        t0 = now(); silu_fast(x, y, N); double tf = now() - t0;
        if (tf < best_f) best_f = tf;
        t0 = now(); silu_certified(x, y, N); double tc = now() - t0;
        if (tc < best_c) best_c = tc;
    }
    float *ye = malloc(N * 4);
    silu_exact(x, ye, N);
    silu_fast(x, y, N);
    float maxe = 0;
    for (int i = 0; i < N; i++) { float d = fabsf(y[i] - ye[i]); if (d > maxe) maxe = d; }
    printf("exact %6.2f ns/el | fast %6.2f ns/el | speedup %5.2fx | max abs err %.3e\n",
           best_e * 1e9 / N, best_f * 1e9 / N, best_e / best_f, maxe);
    silu_certified(x, y, N);
    double maxc = 0;
    long outside = 0;
    for (int i = 0; i < N; i++) {
        // the certificate only covers |x| <= 4 (the domain the generator certified);
        // compare in double - the float storage alone adds 1 ulp (~4.8e-7 at 4.0)
        double xd = (double)x[i];
        if (fabs(xd) > 4.0) { outside++; continue; }
        double d = fabs(xen_act_silu(xd) - xd / (1.0 + exp(-xd))); if (d > maxc) maxc = d;
    }
    printf("certified %6.2f ns/el | speedup vs exact %5.2fx | max abs err in-domain %.3e (proved %.3e) | outside domain %.1f%%\n",
           best_c * 1e9 / N, best_e / best_c, maxc, (double)XEN_ACT_SILU_BOUND, 100.0 * outside / N);
    // self-check: the in-domain error must stay inside the proved bound (timings are never asserted)
    return (maxc > (double)XEN_ACT_SILU_BOUND) ? 1 : 0;
}
