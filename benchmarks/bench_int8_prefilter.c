/* INT8 pre-filter with exact FP32 re-rank -- validated prototype.
 *
 * Idea: the isotropic top-k scan is memory-bandwidth bound reading FP32 keys
 * (4 bytes/coord). Scan an INT8 copy (1 byte/coord) instead, keep every vector
 * whose *rigorous* quantized upper bound can still beat the current k-th exact
 * score, then re-rank only those candidates on the FP32 keys. The re-rank is
 * exact, so the final top-k is identical to brute force.
 *
 * Upper bound (per row t), with q = qq*sq + eq, k = kk*sk + ek, |eq|<=sq/2,
 * |ek|<=sk/2 and dot = sum q_d k_d:
 *     |dot - (qq.kk)*sq*sk| <= sq*sk/2*(SAq + SAk_t) + D*sq*sk/4
 * where SAq = sum|qq|, SAk_t = sum|kk_t|. So
 *     ub_t = (qq.kk)*sq*sk + sq*sk/2*(SAq+SAk_t) + D*sq*sk/4  >= dot_t.
 * For gamma=1 (L2/RBF) the score is dot - 0.5*||k||^2 and the second term is
 * exact, so ub_t - 0.5*kn2_t is still a valid upper bound.
 *
 * Build:  gcc -O3 -mavx2 -mfma -ffp-contract=off -fopenmp -std=c99 \
 *             benchmarks/bench_int8_prefilter.c -o bin/bench_int8_prefilter.exe -lm
 */
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if defined(_WIN32)
#include <malloc.h>
#endif
#if defined(__AVX2__)
#include <immintrin.h>
#endif

#define ALIGN 64

static void *al(int n) {
#if defined(_WIN32)
    return _aligned_malloc(n, ALIGN);
#else
    void *p = NULL;
    if (posix_memalign(&p, ALIGN, (size_t)n) != 0) return NULL;
    return p;
#endif
}
static void fr(void *p) {
#if defined(_WIN32)
    _aligned_free(p);
#else
    free(p);
#endif
}

/* ---------- index ---------- */
typedef struct {
    int n, d, d_pad;
    int8_t *kq;     /* [n*d_pad] */
    float  *ks;     /* [n] scale */
    int32_t *ksa;   /* [n] sum|kk| */
    float  *kn2;    /* [n] ||k||^2 */
} Idx;

static int build_idx(Idx *ix, const float *K, int n, int d) {
    int d_pad = (d + 31) & ~31;
    ix->n = n; ix->d = d; ix->d_pad = d_pad;
    ix->kq  = (int8_t *)al((size_t)n * d_pad);
    ix->ks  = (float  *)al((size_t)n * sizeof(float));
    ix->ksa = (int32_t *)al((size_t)n * sizeof(int32_t));
    ix->kn2 = (float  *)al((size_t)n * sizeof(float));
    if (!ix->kq || !ix->ks || !ix->ksa || !ix->kn2) return -1;
    for (int t = 0; t < n; t++) {
        const float *k = K + (size_t)t * d;
        float mx = 0.0f, n2 = 0.0f;
        for (int j = 0; j < d; j++) { float a = fabsf(k[j]); if (a > mx) mx = a; n2 += k[j]*k[j]; }
        float sk = (mx > 0.0f) ? mx / 127.0f : 1.0f;
        ix->ks[t] = sk; ix->kn2[t] = n2;
        int32_t sa = 0;
        int8_t *dst = ix->kq + (size_t)t * d_pad;
        for (int j = 0; j < d; j++) {
            int v = (int)lrintf(k[j] / sk);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            dst[j] = (int8_t)v; sa += v < 0 ? -v : v;
        }
        for (int j = d; j < d_pad; j++) dst[j] = 0;
        ix->ksa[t] = sa;
    }
    return 0;
}
static void free_idx(Idx *ix) { fr(ix->kq); fr(ix->ks); fr(ix->ksa); fr(ix->kn2); }

/* ---------- quantization of the query ---------- */
typedef struct { int16_t q16[1024]; int8_t qq[1024]; float sq; int32_t saq; int d_pad; } QQ;

static void prep_query(QQ *q, const float *Q, int d, int d_pad) {
    float mx = 0.0f;
    for (int j = 0; j < d; j++) { float a = fabsf(Q[j]); if (a > mx) mx = a; }
    float sq = (mx > 0.0f) ? mx / 127.0f : 1.0f;
    q->sq = sq; q->d_pad = d_pad;
    int32_t sa = 0;
    for (int j = 0; j < d; j++) {
        int v = (int)lrintf(Q[j] / sq);
        if (v > 127) v = 127;
            if (v < -127) v = -127;
        q->qq[j] = (int8_t)v; q->q16[j] = (int16_t)v; sa += v < 0 ? -v : v;
    }
    for (int j = d; j < d_pad; j++) { q->qq[j] = 0; q->q16[j] = 0; }
    q->saq = sa;
}

static inline int32_t dot_qq_kk(const QQ *q, const int8_t *kk) {
    int32_t acc = 0;
#if defined(__AVX2__)
    __m256i v8 = _mm256_setzero_si256();
    for (int d = 0; d < q->d_pad; d += 16) {
        __m128i k8 = _mm_loadu_si128((const __m128i *)(kk + d));
        __m256i k16 = _mm256_cvtepi8_epi16(k8);
        __m256i q16 = _mm256_loadu_si256((const __m256i *)(q->q16 + d));
        v8 = _mm256_add_epi32(v8, _mm256_madd_epi16(q16, k16));
    }
    __m128i lo = _mm256_castsi256_si128(v8);
    __m128i hi = _mm256_extracti128_si256(v8, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_hadd_epi32(s, s); s = _mm_hadd_epi32(s, s);
    acc = _mm_cvtsi128_si32(s);
#else
    for (int d = 0; d < q->d_pad; d++) acc += (int32_t)q->q16[d] * (int32_t)kk[d];
#endif
    return acc;
}

/* Four rows at once: 4 independent accumulator chains, then the four horizontal
 * reductions are interleaved so their latency overlaps instead of serialising. */
static inline void dot_qq_kk4(const QQ *q, const int8_t *k0, const int8_t *k1,
                              const int8_t *k2, const int8_t *k3, int32_t out[4]) {
#if defined(__AVX2__)
    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
    __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
    for (int d = 0; d < q->d_pad; d += 16) {
        __m256i q16 = _mm256_loadu_si256((const __m256i *)(q->q16 + d));
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(q16, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(k0 + d)))));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(q16, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(k1 + d)))));
        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(q16, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(k2 + d)))));
        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(q16, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(k3 + d)))));
    }
    __m128i l0 = _mm256_castsi256_si128(a0), h0 = _mm256_extracti128_si256(a0, 1);
    __m128i l1 = _mm256_castsi256_si128(a1), h1 = _mm256_extracti128_si256(a1, 1);
    __m128i l2 = _mm256_castsi256_si128(a2), h2 = _mm256_extracti128_si256(a2, 1);
    __m128i l3 = _mm256_castsi256_si128(a3), h3 = _mm256_extracti128_si256(a3, 1);
    __m128i s0 = _mm_add_epi32(l0, h0), s1 = _mm_add_epi32(l1, h1);
    __m128i s2 = _mm_add_epi32(l2, h2), s3 = _mm_add_epi32(l3, h3);
    s0 = _mm_hadd_epi32(s0, s1); s2 = _mm_hadd_epi32(s2, s3);
    s0 = _mm_hadd_epi32(s0, s2);
    out[0] = _mm_cvtsi128_si32(s0);
    out[1] = _mm_cvtsi128_si32(_mm_shuffle_epi32(s0, _MM_SHUFFLE(1,1,1,1)));
    out[2] = _mm_cvtsi128_si32(_mm_shuffle_epi32(s0, _MM_SHUFFLE(2,2,2,2)));
    out[3] = _mm_cvtsi128_si32(_mm_shuffle_epi32(s0, _MM_SHUFFLE(3,3,3,3)));
#else
    out[0] = dot_qq_kk(q, k0); out[1] = dot_qq_kk(q, k1);
    out[2] = dot_qq_kk(q, k2); out[3] = dot_qq_kk(q, k3);
#endif
}

static inline float dot_f32(const float *a, const float *b, int d) {
#if defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    int j = 0;
    for (; j + 8 <= d; j += 8)
        acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(a + j), _mm256_loadu_ps(b + j)));
    __m128 lo = _mm256_castps256_ps128(acc), hi = _mm256_extractf128_ps(acc, 1);
    __m128 s4 = _mm_add_ps(lo, hi); s4 = _mm_hadd_ps(s4, s4); s4 = _mm_hadd_ps(s4, s4);
    float s = _mm_cvtss_f32(s4);
    for (; j < d; j++) s += a[j] * b[j];
    return s;
#else
    float s = 0.0f;
    for (int j = 0; j < d; j++) s += a[j] * b[j];
    return s;
#endif
}

/* ---------- top-k min-heap ---------- */
typedef struct { float score; int idx; } Hit;
static inline int worse(Hit a, Hit b) { return a.score != b.score ? a.score < b.score : a.idx > b.idx; }
static void hpush(Hit *h, int *hn, int k, float sc, int id) {
    Hit c = { sc, id };
    if (*hn < k) { int i = (*hn)++; h[i] = c; while (i > 0) { int p = (i-1)>>1; if (!worse(h[i], h[p])) break; Hit t=h[p];h[p]=h[i];h[i]=t; i=p; } return; }
    if (worse(h[0], c)) {
        h[0] = c;
        for (int i = 0;;) { int l=(i<<1)+1, r=l+1, m=i; if (l<k && worse(h[l],h[m])) m=l; if (r<k && worse(h[r],h[m])) m=r; if (m==i) break; Hit t=h[m];h[m]=h[i];h[i]=t; i=m; }
    }
}

/* ---------- exact top-k via INT8 prefilter ---------- */
typedef struct { long candidates, scanned; } PCount;

static int topk_prefilter(const Idx *ix, const float *Q, const float *Kfp32, int k,
                          int gamma, Hit *out, PCount *pc) {
    int d = ix->d, d_pad = ix->d_pad;
    QQ q; prep_query(&q, Q, d, d_pad);
    Hit heap[64]; int hn = 0; assert(k <= 64);
    float thr = -INFINITY;
    long cand = 0;
    int t = 0;
    for (; t + 4 <= ix->n; t += 4) {
        int32_t dq[4];
        dot_qq_kk4(&q, ix->kq + (size_t)(t+0) * d_pad, ix->kq + (size_t)(t+1) * d_pad,
                   ix->kq + (size_t)(t+2) * d_pad, ix->kq + (size_t)(t+3) * d_pad, dq);
        for (int r = 0; r < 4; r++) {
            int tt = t + r;
            float sk = ix->ks[tt];
            float s_hat = (float)dq[r] * q.sq * sk;
            float eps = 0.5f * q.sq * sk * (float)(q.saq + ix->ksa[tt]) + 0.25f * (float)d * q.sq * sk;
            float ub = s_hat + eps;
            if (gamma) ub -= 0.5f * ix->kn2[tt];
            if (hn >= k && ub < thr) continue;
            cand++;
            float s = dot_f32(Q, Kfp32 + (size_t)tt * d, d);
            if (gamma) s -= 0.5f * ix->kn2[tt];
            hpush(heap, &hn, k, s, tt);
            if (hn >= k) thr = heap[0].score;
        }
    }
    for (; t < ix->n; t++) {
        float sk = ix->ks[t];
        int32_t dotq = dot_qq_kk(&q, ix->kq + (size_t)t * d_pad);
        float s_hat = (float)dotq * q.sq * sk;
        float eps = 0.5f * q.sq * sk * (float)(q.saq + ix->ksa[t]) + 0.25f * (float)d * q.sq * sk;
        float ub = s_hat + eps;
        if (gamma) ub -= 0.5f * ix->kn2[t];
        if (hn >= k && ub < thr) continue;
        cand++;
        float s = dot_f32(Q, Kfp32 + (size_t)t * d, d);
        if (gamma) s -= 0.5f * ix->kn2[t];
        hpush(heap, &hn, k, s, t);
        if (hn >= k) thr = heap[0].score;
    }
    /* sort desc */
    for (int i = 1; i < hn; i++) { Hit key = heap[i]; int j = i - 1; while (j >= 0 && worse(heap[j], key)) { heap[j+1] = heap[j]; j--; } heap[j+1] = key; }
    for (int i = 0; i < hn; i++) out[i] = heap[i];
    if (pc) { pc->candidates = cand; pc->scanned = ix->n; }
    return hn;
}

/* brute force exact */
static int topk_brute(const float *K, int n, int d, const float *Q, int k, int gamma, Hit *out) {
    Hit heap[64]; int hn = 0; for (int t = 0; t < n; t++) {
        float s = dot_f32(Q, K + (size_t)t * d, d);
        if (gamma) { float n2 = 0.0f; const float *kk = K + (size_t)t*d; for (int j=0;j<d;j++) n2+=kk[j]*kk[j]; s -= 0.5f*n2; }
        hpush(heap, &hn, k, s, t);
    }
    for (int i = 1; i < hn; i++) { Hit key = heap[i]; int j = i - 1; while (j >= 0 && worse(heap[j], key)) { heap[j+1] = heap[j]; j--; } heap[j+1] = key; }
    for (int i = 0; i < hn; i++) out[i] = heap[i];
    return hn;
}

static double now_s(void) { return (double)clock() / (double)CLOCKS_PER_SEC; }

int main(void) {
    int d = 64, n_test = 5000, k = 8;
    int fails = 0;

    /* ---- exactness test on several distributions, gamma 0 and 1 ---- */
    const char *names[] = { "uniform", "clustered", "gaussian" };
    for (int dist = 0; dist < 3; dist++) {
        int n = n_test;
        float *K = (float *)al((size_t)n * d * sizeof(float));
        for (int t = 0; t < n; t++) for (int j = 0; j < d; j++) {
            float u = (float)rand() / (float)RAND_MAX - 0.5f;
            if (dist == 0) K[(size_t)t*d+j] = u * 4.0f;
            else if (dist == 1) { int c = t % 7; K[(size_t)t*d+j] = (float)c * 0.5f + u * 0.1f; }
            else K[(size_t)t*d+j] = (u + (float)((rand()%1000)/1000.0)) ;
        }
        Idx ix; build_idx(&ix, K, n, d);
        for (int gamma = 0; gamma <= 1; gamma++) {
            for (int rep = 0; rep < 20; rep++) {
                float Q[64]; for (int j = 0; j < d; j++) Q[j] = (float)rand() / (float)RAND_MAX - 0.5f;
                Hit a[64], b[64];
                int na = topk_prefilter(&ix, Q, K, k, gamma, a, NULL);
                int nb = topk_brute(K, n, d, Q, k, gamma, b);
                for (int i = 0; i < k; i++) if (a[i].idx != b[i].idx || fabsf(a[i].score - b[i].score) > 1e-3f) { fails++; break; }
                (void)na; (void)nb;
            }
        }
        printf("exactness [%-9s] gamma 0/1 x20 queries: %s\n", names[dist], fails ? "FAIL" : "OK (0 mismatch)");
        free_idx(&ix); fr(K);
    }

    /* ---- streaming benchmark: large working set, min over reps ---- */
    int N = 1 << 20; /* 1M vectors, D=64 -> 256 MB FP32 > L3 */
    float *K = (float *)al((size_t)N * d * sizeof(float));
    for (int t = 0; t < N; t++) for (int j = 0; j < d; j++) K[(size_t)t*d+j] = (float)rand()/(float)RAND_MAX - 0.5f;
    Idx ix; build_idx(&ix, K, N, d);
    float Q[64]; for (int j = 0; j < d; j++) Q[j] = (float)rand()/(float)RAND_MAX - 0.5f;

    double best_brute = 1e30, best_pre = 1e30; long cand = 0;
    for (int trial = 0; trial < 5; trial++) {
        Hit h[64];
        double t0 = now_s(); topk_brute(K, N, d, Q, k, 0, h); double t1 = now_s();
        if (t1 - t0 < best_brute) best_brute = t1 - t0;
        PCount pc;
        t0 = now_s(); topk_prefilter(&ix, Q, K, k, 0, h, &pc); t1 = now_s();
        if (t1 - t0 < best_pre) best_pre = t1 - t0;
        cand = pc.candidates;
    }
    double fp32_bytes = (double)N * d * 4.0;
    double int8_bytes = (double)N * d * 1.0 + (double)N * 4.0 /*scale*/ + (double)N * 4.0 /*sa*/;
    printf("\n--- streaming, N=1M, D=64, k=8, gamma=0 ---\n");
    printf("brute FP32   : %.1f ms  (%.0f MB read)\n", best_brute * 1e3, fp32_bytes / 1e6);
    printf("INT8+rerank  : %.1f ms  (%.0f MB scan + %ld candidates re-ranked)\n", best_pre * 1e3, int8_bytes / 1e6, cand);
    printf("candidate fraction: %.3f %% of vectors re-ranked\n", 100.0 * (double)cand / (double)N);
    printf("key-bytes ratio (INT8 scan vs FP32): %.2fx less\n", fp32_bytes / int8_bytes);
    printf("speedup: %.2fx\n", best_brute / best_pre);

    free_idx(&ix); fr(K);
    printf("\n%s\n", fails ? "EXACTNESS: FAIL" : "EXACTNESS: PASS (INT8 prefilter + FP32 re-rank == brute force)");
    return fails ? 1 : 0;
}
