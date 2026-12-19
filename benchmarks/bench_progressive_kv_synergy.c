#define _POSIX_C_SOURCE 199309L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint32_t xorshift32(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

static float rand_sym(uint32_t *s) {
    return ((float)(xorshift32(s) & 0xFFFFFFu) / 8388608.0f) - 1.0f;
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

static int test_progressive_bf16(size_t n) {
    uint16_t *w = (uint16_t *)malloc(n * sizeof(uint16_t));
    uint8_t *l0 = (uint8_t *)malloc(n);
    uint8_t *l1 = (uint8_t *)malloc(n);
    uint16_t *rec = (uint16_t *)malloc(n * sizeof(uint16_t));
    if (!w || !l0 || !l1 || !rec) { free(w); free(l0); free(l1); free(rec); return 0; }
    uint32_t rng = 0xC0FFEE11u;
    for (size_t i = 0; i < n; i++) {
        uint16_t exp = (uint16_t)(118u + (xorshift32(&rng) % 14u));
        uint16_t mant = (uint16_t)(xorshift32(&rng) & 0x7Fu);
        uint16_t sign = (uint16_t)(xorshift32(&rng) & 1u);
        w[i] = (uint16_t)((sign << 15) | (exp << 7) | mant);
        l0[i] = (uint8_t)(w[i] >> 8);
        l1[i] = (uint8_t)(w[i] & 0xFFu);
    }
    for (size_t i = 0; i < n; i++) {
        rec[i] = (uint16_t)(((uint16_t)l0[i] << 8) | (uint16_t)l1[i]);
    }
    int ok = (memcmp(w, rec, n * sizeof(uint16_t)) == 0);
    free(w); free(l0); free(l1); free(rec);
    return ok;
}

static int test_cvec_overhead(int dim, int layers, int runs, double *med_ms, double *max_orth) {
    float *v = (float *)malloc((size_t)layers * (size_t)dim * sizeof(float));
    float *h = (float *)malloc((size_t)dim * sizeof(float));
    float *h0 = (float *)malloc((size_t)dim * sizeof(float));
    float *h_orig = (float *)malloc((size_t)dim * sizeof(float));
    double *timings = (double *)malloc((size_t)runs * sizeof(double));
    if (!v || !h || !h0 || !h_orig || !timings) { free(v); free(h); free(h0); free(h_orig); free(timings); return 0; }
    uint32_t rng = 0x12345678u;
    for (int l = 0; l < layers; l++) {
        float *vl = v + (size_t)l * (size_t)dim;
        double ns = 0.0;
        for (int j = 0; j < dim; j++) { vl[j] = rand_sym(&rng); ns += (double)vl[j] * vl[j]; }
        float inv = (float)(1.0 / sqrt(ns));
        for (int j = 0; j < dim; j++) vl[j] *= inv;
    }
    for (int j = 0; j < dim; j++) h_orig[j] = rand_sym(&rng);
    memcpy(h0, h_orig, (size_t)dim * sizeof(float));
    for (int j = 0; j < dim; j++) h0[j] -= 0.0f * v[j];
    int noop_ok = (memcmp(h0, h_orig, (size_t)dim * sizeof(float)) == 0);
    double worst = 0.0;
    volatile float sink = 0.0f;
    for (int r = 0; r < runs; r++) {
        memcpy(h, h_orig, (size_t)dim * sizeof(float));
        double t0 = now_ms();
        for (int l = 0; l < layers; l++) {
            const float *vl = v + (size_t)l * (size_t)dim;
            float dot = 0.0f;
            for (int j = 0; j < dim; j++) dot += h[j] * vl[j];
            for (int j = 0; j < dim; j++) h[j] -= dot * vl[j];
            if (r == 0) {
                double res = 0.0;
                for (int j = 0; j < dim; j++) res += (double)h[j] * (double)vl[j];
                if (fabs(res) > worst) worst = fabs(res);
            }
        }
        timings[r] = now_ms() - t0;
        sink += h[0];
    }
    (void)sink;
    qsort(timings, (size_t)runs, sizeof(double), cmp_double);
    *med_ms = timings[runs / 2];
    *max_orth = worst;
    free(v); free(h); free(h0); free(h_orig); free(timings);
    return noop_ok && (worst < 1e-4);
}

static int test_xpv4_kv_pruning(double *pruned_ratio_out) {
    const int D = 128, CHUNK = 16, NCH = 256, N = CHUNK * NCH, K = 8, QN = 16;
    float *kv = (float *)malloc((size_t)N * (size_t)D * sizeof(float));
    float *bmin = (float *)malloc((size_t)NCH * (size_t)D * sizeof(float));
    float *bmax = (float *)malloc((size_t)NCH * (size_t)D * sizeof(float));
    float *cen = (float *)malloc((size_t)NCH * (size_t)D * sizeof(float));
    float *rad = (float *)malloc((size_t)NCH * sizeof(float));
    if (!kv || !bmin || !bmax || !cen || !rad) { free(kv); free(bmin); free(bmax); free(cen); free(rad); return 0; }
    uint32_t rng = 0x99ABCDEFu;
    for (int c = 0; c < NCH; c++) {
        float anchor[128];
        for (int d = 0; d < D; d++) anchor[d] = rand_sym(&rng) * 2.0f;
        for (int i = 0; i < CHUNK; i++) {
            float *row = kv + (size_t)(c * CHUNK + i) * (size_t)D;
            for (int d = 0; d < D; d++) row[d] = anchor[d] + rand_sym(&rng) * 0.15f;
        }
        float *mn = bmin + (size_t)c * D, *mx = bmax + (size_t)c * D, *cn = cen + (size_t)c * D;
        for (int d = 0; d < D; d++) { mn[d] = 1e30f; mx[d] = -1e30f; cn[d] = 0.0f; }
        for (int i = 0; i < CHUNK; i++) {
            const float *row = kv + (size_t)(c * CHUNK + i) * D;
            for (int d = 0; d < D; d++) {
                if (row[d] < mn[d]) mn[d] = row[d];
                if (row[d] > mx[d]) mx[d] = row[d];
                cn[d] += row[d];
            }
        }
        for (int d = 0; d < D; d++) cn[d] /= (float)CHUNK;
        float mr = 0.0f;
        for (int i = 0; i < CHUNK; i++) {
            const float *row = kv + (size_t)(c * CHUNK + i) * D;
            double s2 = 0.0;
            for (int d = 0; d < D; d++) { double df = (double)row[d] - (double)cn[d]; s2 += df * df; }
            float r = (float)sqrt(s2);
            if (r > mr) mr = r;
        }
        rad[c] = mr;
    }
    int skipped = 0, exact_ok = 1;
    for (int qi = 0; qi < QN; qi++) {
        float q[128];
        double qn2 = 0.0;
        for (int d = 0; d < D; d++) { q[d] = rand_sym(&rng); qn2 += (double)q[d] * q[d]; }
        float qnorm = (float)sqrt(qn2);
        float top_s[8]; int top_i[8];
        for (int k = 0; k < K; k++) { top_s[k] = -1e30f; top_i[k] = -1; }
        for (int n = 0; n < N; n++) {
            const float *row = kv + (size_t)n * D;
            float sc = 0.0f;
            for (int d = 0; d < D; d++) sc += q[d] * row[d];
            if (sc > top_s[K - 1]) {
                int p = K - 1;
                while (p > 0 && sc > top_s[p - 1]) { top_s[p] = top_s[p - 1]; top_i[p] = top_i[p - 1]; p--; }
                top_s[p] = sc; top_i[p] = n;
            }
        }
        float pt_s[8]; int pt_i[8];
        for (int k = 0; k < K; k++) { pt_s[k] = -1e30f; pt_i[k] = -1; }
        for (int c = 0; c < NCH; c++) {
            const float *mn = bmin + (size_t)c * D, *mx = bmax + (size_t)c * D, *cn = cen + (size_t)c * D;
            float ub_box = 0.0f, dc = 0.0f;
            for (int d = 0; d < D; d++) {
                ub_box += q[d] >= 0.0f ? q[d] * mx[d] : q[d] * mn[d];
                dc += q[d] * cn[d];
            }
            float ub_ball = dc + qnorm * rad[c];
            float ub = ub_box < ub_ball ? ub_box : ub_ball;
            float ub_safe = ub + (fabsf(ub) * 1e-4f) + 1e-4f;
            if (pt_i[K - 1] >= 0 && ub_safe < pt_s[K - 1]) { skipped++; continue; }
            for (int i = 0; i < CHUNK; i++) {
                int n = c * CHUNK + i;
                const float *row = kv + (size_t)n * D;
                float sc = 0.0f;
                for (int d = 0; d < D; d++) sc += q[d] * row[d];
                if (sc > pt_s[K - 1]) {
                    int p = K - 1;
                    while (p > 0 && sc > pt_s[p - 1]) { pt_s[p] = pt_s[p - 1]; pt_i[p] = pt_i[p - 1]; p--; }
                    pt_s[p] = sc; pt_i[p] = n;
                }
            }
        }
        for (int k = 0; k < K; k++) if (top_i[k] != pt_i[k]) exact_ok = 0;
    }
    *pruned_ratio_out = (double)skipped / (double)(QN * NCH);
    free(kv); free(bmin); free(bmax); free(cen); free(rad);
    return exact_ok;
}

int main(void) {
    int prog_ok = test_progressive_bf16(1048576u);
    double cvec_med_ms = 0.0, cvec_orth = 0.0;
    int cvec_ok = test_cvec_overhead(6656, 51, 10, &cvec_med_ms, &cvec_orth);
    double pruned_ratio = 0.0;
    int xpv4_ok = test_xpv4_kv_pruning(&pruned_ratio);
    int all_ok = prog_ok && cvec_ok && xpv4_ok;
    printf("{\n"
           "  \"progressive_l0_l1_bit_exact\": %s,\n"
           "  \"cvec_51x6656_ok\": %s,\n"
           "  \"cvec_cpu_median_ms\": %.3f,\n"
           "  \"cvec_max_orth_residual\": %.9f,\n"
           "  \"xpv4_d128_exact_topk_match\": %s,\n"
           "  \"xpv4_chunk_pruned_ratio\": %.4f,\n"
           "  \"status\": \"%s\"\n"
           "}\n",
           prog_ok ? "true" : "false",
           cvec_ok ? "true" : "false",
           cvec_med_ms,
           cvec_orth,
           xpv4_ok ? "true" : "false",
           pruned_ratio,
           all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 1;
}
