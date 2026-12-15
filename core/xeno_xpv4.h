/*
 * core/xeno_xpv4.h — XPv4 Exact Vector Retrieval, O2 Softmax, Dinkelbach & Active-Mask Engine
 *
 * Self-contained, header-only, zero-dependency C99 + AVX2/BMI2 + OpenMP engine.
 * Designed for CPU-optimal exact geometric pruning with certified 0-miss bounds.
 *
 * Compile with: -O3 -march=native -ffp-contract=off -fopenmp -lm
 *   (-ffp-contract=off is required so FMA contraction never breaks outward-rounded bounds.)
 *
 * Features:
 *   1. XenoXPv4Index: 2-tier (256-vec L3-resident Super-Pages + 16-vec L1-resident Chunks)
 *      outward-rounded Quantized Dual AABB (int8) ∩ Isometric L2 Ball index, 32-byte aligned D_pad.
 *   2. xeno_xpv4_topk: Exact Top-K / O1 retrieval (gamma=0 IP, gamma=1 isometric L2/RBF), 0-miss.
 *   3. xeno_xpv4_softmax_o2: Exact Two-Pass Thermal Window O2 Softmax (E_beta[V], ln Z, S, N_eff).
 *   4. xeno_xpv4_dinkelbach: Exact Parametric Dinkelbach Fractional Lifting max_t <Q_A,K_t>/(<Q_B,K_t>+c).
 *   5. xeno_xpv4_masked_topk: Zero-rebuild Active-Mask Sub-Query Marginalization via bitmask.
 *   6. 2C/4T-tuned OpenMP (single-barrier parallel region, schedule(dynamic, 16)).
 */

#ifndef XENO_XPV4_H
#define XENO_XPV4_H

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if (defined(__AVX2__) || defined(__BMI__) || defined(__BMI2__)) && !defined(XENO_FORCE_SCALAR)
#include <immintrin.h>
#elif defined(__aarch64__) && !defined(XENO_FORCE_SCALAR)
#include <arm_neon.h>
#endif

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(_WIN32)
#include <malloc.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Constants & Platform Helpers
 * ============================================================================ */

#define XENO_XPV4_CHUNK          16u
#define XENO_XPV4_SUPERPAGE      256u
#define XENO_XPV4_CHUNKS_PER_PG  (XENO_XPV4_SUPERPAGE / XENO_XPV4_CHUNK)
#define XENO_XPV4_ALIGN          32u
#define XENO_XPV4_MAX_D          512u
#define XENO_XPV4_ETA            1.00001
#define XENO_XPV4_NEG_INF        (-3.402823466e+38f)

static inline void *xeno_xpv4_aligned_alloc(size_t size) {
    if (size == 0) size = XENO_XPV4_ALIGN;
    size_t padded = (size + (XENO_XPV4_ALIGN - 1u)) & ~(size_t)(XENO_XPV4_ALIGN - 1u);
#if defined(_WIN32)
    return _aligned_malloc(padded, XENO_XPV4_ALIGN);
#else
    void *ptr = NULL;
    if (posix_memalign(&ptr, XENO_XPV4_ALIGN, padded) != 0) return NULL;
    return ptr;
#endif
}

static inline void xeno_xpv4_aligned_free(void *ptr) {
    if (!ptr) return;
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

static inline uint32_t xeno_xpv4_tzcnt64(uint64_t x) {
#if defined(__BMI__) && (defined(__GNUC__) || defined(__clang__) || defined(_MSC_VER)) && !defined(XENO_FORCE_SCALAR)
    return (uint32_t)_tzcnt_u64(x);
#elif defined(__GNUC__) || defined(__clang__)
    return (uint32_t)__builtin_ctzll(x);
#else
    uint32_t c = 0;
    while ((x & 1ULL) == 0ULL) { x >>= 1; c++; }
    return c;
#endif
}

static inline uint64_t xeno_xpv4_blsr64(uint64_t x) {
#if defined(__BMI__) && (defined(__GNUC__) || defined(__clang__) || defined(_MSC_VER)) && !defined(XENO_FORCE_SCALAR)
    return _blsr_u64(x);
#else
    return x & (x - 1ULL);
#endif
}

static inline int xeno_xpv4_clamp_i32(int v, int lo, int hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

/* ============================================================================
 * Public Data Structures
 * ============================================================================ */

typedef struct {
    float    s_box;     /* outward-rounded AABB quantization scale */
    float    s_mu;      /* centroid quantization scale */
    float    radius;    /* outward-rounded R_B = ETA * max_{t in B} ||K_t - mu_hat||_2 */
    float    mu_norm2;  /* ||mu_hat||_2^2 */
    float    bmax;      /* max_{t in B} (-0.5 * ||K_t||_2^2) */
    uint32_t start;     /* first vector index in block */
    uint32_t len;       /* number of vectors in block (<= 16 or <= 256) */
    uint32_t _pad;
} XenoXPv4BlockMeta;

typedef struct {
    uint32_t n;            /* number of indexed vectors */
    uint32_t d;            /* logical dimension D (1..512) */
    uint32_t d_pad;        /* 32-aligned dimension for unmasked AVX2 loads */
    uint32_t n_chunks;     /* ceil(n / 16) */
    uint32_t n_pages;      /* ceil(n / 256) */
    size_t   block_stride; /* byte stride of one contiguous block record (meta + Lq + Uq + muq) */

    float   *keys;         /* [n * d_pad], 32-byte aligned, zero-padded in [d, d_pad) */
    float   *k_norm2;      /* [n], ||K_t||_2^2 */
    uint8_t *page_slab;    /* [n_pages * block_stride], L3-resident Tier-2 Super-Pages */
    uint8_t *chunk_slab;   /* [n_chunks * block_stride], Tier-1 16-vec Chunks */

    /* Optional INT8 pre-filter tier (built by xeno_xpv4_build_i8, opt-in):
     * a 1-byte/coord copy of the keys plus a per-row scale and sum|k| so the
     * top-k scan can read 4x fewer bytes and re-rank only survivors exactly. */
    int8_t  *kq8;          /* [n * d_pad] or NULL */
    float   *ks8;          /* [n] per-row scale or NULL */
    int32_t *ksa8;         /* [n] sum|k_int8| or NULL */
    int      use_i8;       /* 1 once the tier is built */
} XenoXPv4Index;

typedef struct {
    float    score;
    uint32_t idx;
} XenoXPv4Hit;

typedef struct {
    uint64_t pages_total;
    uint64_t pages_opened;
    uint64_t chunks_total;
    uint64_t chunks_opened;
    uint64_t vecs_evaluated;
} XenoXPv4Stats;

typedef struct {
    float    m_star;         /* exact max score O1 */
    uint32_t best_idx;       /* exact argmax index */
    double   ln_z;           /* exact log partition function ln Z(beta) */
    double   entropy;        /* exact Shannon entropy S = -sum p_t ln p_t */
    double   n_eff;          /* exact effective sample size exp(S) */
    uint64_t surviving_vecs; /* number of vectors inside thermal window */
} XenoXPv4SoftmaxResult;

typedef struct {
    uint32_t best_idx;       /* exact argmax index */
    double   best_ratio;     /* exact max_t <Q_A, K_t> / (<Q_B, K_t> + c) */
    int      iterations;     /* number of linear Dinkelbach iterations */
} XenoXPv4DinkelbachResult;

/* ============================================================================
 * Internal Block Accessors
 * ============================================================================ */

static inline const XenoXPv4BlockMeta *xeno_xpv4_block_meta(
    const uint8_t *slab, size_t stride, uint32_t idx)
{
    return (const XenoXPv4BlockMeta *)(const void *)(slab + (size_t)idx * stride);
}

static inline XenoXPv4BlockMeta *xeno_xpv4_block_meta_mut(
    uint8_t *slab, size_t stride, uint32_t idx)
{
    return (XenoXPv4BlockMeta *)(void *)(slab + (size_t)idx * stride);
}

static inline const int8_t *xeno_xpv4_block_lq(
    const uint8_t *slab, size_t stride, uint32_t idx)
{
    return (const int8_t *)(slab + (size_t)idx * stride + sizeof(XenoXPv4BlockMeta));
}

static inline const int8_t *xeno_xpv4_block_uq(
    const uint8_t *slab, size_t stride, uint32_t idx, uint32_t d_pad)
{
    return (const int8_t *)(slab + (size_t)idx * stride + sizeof(XenoXPv4BlockMeta) + d_pad);
}

static inline const int8_t *xeno_xpv4_block_muq(
    const uint8_t *slab, size_t stride, uint32_t idx, uint32_t d_pad)
{
    return (const int8_t *)(slab + (size_t)idx * stride + sizeof(XenoXPv4BlockMeta) + 2u * d_pad);
}

/* ============================================================================
 * Internal SIMD Kernels (AVX2 + Scalar Fallback, -ffp-contract=off safe)
 * ============================================================================ */

typedef struct {
    float    q_pad[XENO_XPV4_MAX_D];
    int16_t  q_q[XENO_XPV4_MAX_D];
    int8_t   q_sign[XENO_XPV4_MAX_D]; /* -1 (0xFF) if q_q[d] < 0, else 0 */
    double   q_scale;
    double   eps_q1;
    double   q_norm;
    double   q_norm2;
    uint32_t d;
    uint32_t d_pad;
} XenoXPv4PreparedQuery;

static inline void xeno_xpv4_prepare_query(
    XenoXPv4PreparedQuery *pq,
    const float *query,
    uint32_t d,
    uint32_t d_pad)
{
    pq->d = d;
    pq->d_pad = d_pad;
    double q_max = 0.0;
    double q_norm2 = 0.0;
    for (uint32_t i = 0; i < d; i++) {
        float v = query[i];
        pq->q_pad[i] = v;
        double dv = (double)v;
        double av = fabs(dv);
        if (av > q_max) q_max = av;
        q_norm2 += dv * dv;
    }
    for (uint32_t i = d; i < d_pad; i++) {
        pq->q_pad[i] = 0.0f;
        pq->q_q[i] = 0;
        pq->q_sign[i] = 0;
    }

    double q_scale = (q_max > 0.0) ? ((q_max / 32767.0) * XENO_XPV4_ETA) : 1.0;
    double eps_q1 = 0.0;
    for (uint32_t i = 0; i < d; i++) {
        double dv = (double)pq->q_pad[i];
        int qv = xeno_xpv4_clamp_i32((int)llround(dv / q_scale), -32767, 32767);
        pq->q_q[i] = (int16_t)qv;
        pq->q_sign[i] = (qv < 0) ? (int8_t)-1 : (int8_t)0;
        eps_q1 += fabs(dv - (double)qv * q_scale);
    }
    pq->q_scale = q_scale;
    pq->eps_q1 = eps_q1 * XENO_XPV4_ETA;
    pq->q_norm2 = q_norm2;
    pq->q_norm = sqrt(q_norm2);
}

#if defined(__AVX2__) && !defined(XENO_FORCE_SCALAR)
static inline int32_t xeno_xpv4_hsum_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
    return _mm_cvtsi128_si32(s);
}

static inline float xeno_xpv4_hsum_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, shuf);
    shuf = _mm_movehl_ps(shuf, s);
    s = _mm_add_ss(s, shuf);
    return _mm_cvtss_f32(s);
}
#endif

/* Compute certified upper bound UB(B) for a Super-Page or Chunk */
static inline float xeno_xpv4_block_ub(
    const uint8_t *slab,
    size_t stride,
    uint32_t block_idx,
    const XenoXPv4PreparedQuery *pq,
    int gamma,
    double score_scale)
{
    const XenoXPv4BlockMeta *m = xeno_xpv4_block_meta(slab, stride, block_idx);
    const int8_t *lq  = xeno_xpv4_block_lq(slab, stride, block_idx);
    const int8_t *uq  = xeno_xpv4_block_uq(slab, stride, block_idx, pq->d_pad);
    const int8_t *muq = xeno_xpv4_block_muq(slab, stride, block_idx, pq->d_pad);

    int32_t dot_box = 0;
    int32_t dot_mu  = 0;

#if defined(__AVX2__) && !defined(XENO_FORCE_SCALAR)
    uint32_t d_pad = pq->d_pad;
    __m256i acc_box = _mm256_setzero_si256();
    __m256i acc_mu  = _mm256_setzero_si256();
    for (uint32_t d = 0; d < d_pad; d += 32u) {
        __m256i vlq   = _mm256_load_si256((const __m256i *)(const void *)(lq + d));
        __m256i vuq   = _mm256_load_si256((const __m256i *)(const void *)(uq + d));
        __m256i vmuq  = _mm256_load_si256((const __m256i *)(const void *)(muq + d));
        __m256i vsign = _mm256_loadu_si256((const __m256i *)(const void *)(pq->q_sign + d));

        /* q_sign == 0xFF when q_q < 0 -> select Lq; else select Uq */
        __m256i vbstar = _mm256_blendv_epi8(vuq, vlq, vsign);

        __m256i vq_lo = _mm256_loadu_si256((const __m256i *)(const void *)(pq->q_q + d));
        __m256i vq_hi = _mm256_loadu_si256((const __m256i *)(const void *)(pq->q_q + d + 16u));

        __m256i vb_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(vbstar));
        __m256i vb_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(vbstar, 1));
        acc_box = _mm256_add_epi32(acc_box, _mm256_madd_epi16(vq_lo, vb_lo));
        acc_box = _mm256_add_epi32(acc_box, _mm256_madd_epi16(vq_hi, vb_hi));

        __m256i vm_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(vmuq));
        __m256i vm_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(vmuq, 1));
        acc_mu = _mm256_add_epi32(acc_mu, _mm256_madd_epi16(vq_lo, vm_lo));
        acc_mu = _mm256_add_epi32(acc_mu, _mm256_madd_epi16(vq_hi, vm_hi));
    }
    dot_box = xeno_xpv4_hsum_epi32(acc_box);
    dot_mu  = xeno_xpv4_hsum_epi32(acc_mu);
#elif defined(__aarch64__) && !defined(XENO_FORCE_SCALAR)
    uint32_t d_pad = pq->d_pad;
    int32x4_t acc_box0 = vdupq_n_s32(0), acc_box1 = vdupq_n_s32(0);
    int32x4_t acc_mu0  = vdupq_n_s32(0), acc_mu1  = vdupq_n_s32(0);
    for (uint32_t d = 0; d < d_pad; d += 16u) {
        int8x16_t vlq   = vld1q_s8(lq + d);
        int8x16_t vuq   = vld1q_s8(uq + d);
        int8x16_t vmuq  = vld1q_s8(muq + d);
        uint8x16_t vsgn = vreinterpretq_u8_s8(vld1q_s8(pq->q_sign + d));
        int8x16_t vbstar = vbslq_s8(vsgn, vlq, vuq);

        int16x8_t vq0 = vld1q_s16(pq->q_q + d);
        int16x8_t vq1 = vld1q_s16(pq->q_q + d + 8u);
        int16x8_t vb0 = vmovl_s8(vget_low_s8(vbstar));
        int16x8_t vb1 = vmovl_s8(vget_high_s8(vbstar));
        acc_box0 = vmlal_s16(acc_box0, vget_low_s16(vq0), vget_low_s16(vb0));
        acc_box1 = vmlal_s16(acc_box1, vget_high_s16(vq0), vget_high_s16(vb0));
        acc_box0 = vmlal_s16(acc_box0, vget_low_s16(vq1), vget_low_s16(vb1));
        acc_box1 = vmlal_s16(acc_box1, vget_high_s16(vq1), vget_high_s16(vb1));

        int16x8_t vm0 = vmovl_s8(vget_low_s8(vmuq));
        int16x8_t vm1 = vmovl_s8(vget_high_s8(vmuq));
        acc_mu0 = vmlal_s16(acc_mu0, vget_low_s16(vq0), vget_low_s16(vm0));
        acc_mu1 = vmlal_s16(acc_mu1, vget_high_s16(vq0), vget_high_s16(vm0));
        acc_mu0 = vmlal_s16(acc_mu0, vget_low_s16(vq1), vget_low_s16(vm1));
        acc_mu1 = vmlal_s16(acc_mu1, vget_high_s16(vq1), vget_high_s16(vm1));
    }
    dot_box = vaddvq_s32(vaddq_s32(acc_box0, acc_box1));
    dot_mu  = vaddvq_s32(vaddq_s32(acc_mu0, acc_mu1));
#else
    for (uint32_t d = 0; d < pq->d; d++) {
        int32_t qv = (int32_t)pq->q_q[d];
        int32_t bv = (qv >= 0) ? (int32_t)uq[d] : (int32_t)lq[d];
        dot_box += qv * bv;
        dot_mu  += qv * (int32_t)muq[d];
    }
#endif

    double s_box = (double)m->s_box;
    double s_mu  = (double)m->s_mu;
    double ub_box = (double)dot_box * pq->q_scale * s_box + 127.0 * pq->eps_q1 * s_box;
    double ub_mu  = (double)dot_mu  * pq->q_scale * s_mu  + 127.0 * pq->eps_q1 * s_mu;
    double ub_ball = ub_mu + pq->q_norm * (double)m->radius;

    double ub_ip = (ub_box < ub_ball) ? ub_box : ub_ball;
    /* Outward rounding guard to absorb FP32 L0 accumulation differences */
    double guard_ip = 1e-5 * (1.0 + fabs(ub_ip) + pq->q_norm * (double)m->radius);
    ub_ip += guard_ip;

    if (gamma == 0) {
        return (float)(ub_ip * score_scale);
    }

    /* Theorem 4: Isometric Euclidean Triangle Bound (gamma = 1)
     * score = (dot(Q, K_t) - 0.5 * ||K_t||^2) * score_scale
     *       = (0.5 * ||Q||^2 - 0.5 * ||Q - K_t||^2) * score_scale
     */
    double ub_sep = ub_ip + (double)m->bmax;
    double dist_c2 = pq->q_norm2 - 2.0 * ub_mu + (double)m->mu_norm2;
    double d_min = (dist_c2 > 0.0) ? (sqrt(dist_c2) - (double)m->radius) : 0.0;
    if (d_min < 0.0) d_min = 0.0;
    double ub_ball_l2 = 0.5 * pq->q_norm2 - 0.5 * d_min * d_min;

    double ub_l2 = (ub_sep < ub_ball_l2) ? ub_sep : ub_ball_l2;
    ub_l2 += 1e-5 * (1.0 + pq->q_norm2 + fabs(ub_l2));
    return (float)(ub_l2 * score_scale);
}

/* Exact FP32 dot product of one vector (AVX2, no FMA contraction) */
static inline float xeno_xpv4_dot_f32(const float *a, const float *b, uint32_t d_pad) {
#if defined(__AVX2__) && !defined(XENO_FORCE_SCALAR)
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    uint32_t d = 0;
    for (; d + 16u <= d_pad; d += 16u) {
        __m256 a0 = _mm256_loadu_ps(a + d);
        __m256 b0 = _mm256_load_ps(b + d);
        __m256 a1 = _mm256_loadu_ps(a + d + 8u);
        __m256 b1 = _mm256_load_ps(b + d + 8u);
        s0 = _mm256_add_ps(s0, _mm256_mul_ps(a0, b0));
        s1 = _mm256_add_ps(s1, _mm256_mul_ps(a1, b1));
    }
    for (; d + 8u <= d_pad; d += 8u) {
        __m256 a0 = _mm256_loadu_ps(a + d);
        __m256 b0 = _mm256_load_ps(b + d);
        s0 = _mm256_add_ps(s0, _mm256_mul_ps(a0, b0));
    }
    float sum = xeno_xpv4_hsum_ps(_mm256_add_ps(s0, s1));
    for (; d < d_pad; d++) sum += a[d] * b[d];
    return sum;
#elif defined(__aarch64__) && !defined(XENO_FORCE_SCALAR)
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    uint32_t d = 0;
    for (; d + 8u <= d_pad; d += 8u) {
        s0 = vaddq_f32(s0, vmulq_f32(vld1q_f32(a + d),      vld1q_f32(b + d)));
        s1 = vaddq_f32(s1, vmulq_f32(vld1q_f32(a + d + 4u), vld1q_f32(b + d + 4u)));
    }
    for (; d + 4u <= d_pad; d += 4u) {
        s0 = vaddq_f32(s0, vmulq_f32(vld1q_f32(a + d), vld1q_f32(b + d)));
    }
    float sum = vaddvq_f32(vaddq_f32(s0, s1));
    for (; d < d_pad; d++) sum += a[d] * b[d];
    return sum;
#else
    float sum = 0.0f;
    for (uint32_t d = 0; d < d_pad; d++) sum += a[d] * b[d];
    return sum;
#endif
}

/* 4-vector unrolled L0 chunk scorer (maximizes query register reuse) */
static inline void xeno_xpv4_eval_chunk(
    const XenoXPv4Index *idx,
    uint32_t start,
    uint32_t len,
    const float *q_pad,
    int gamma,
    float score_scale,
    float *out_scores)
{
    uint32_t d_pad = idx->d_pad;
    const float *keys = idx->keys + (size_t)start * d_pad;
    const float *kn2  = idx->k_norm2 + start;
    uint32_t j = 0;

#if defined(__AVX2__) && !defined(XENO_FORCE_SCALAR)
    for (; j + 4u <= len; j += 4u) {
        const float *k0 = keys + (size_t)(j + 0u) * d_pad;
        const float *k1 = keys + (size_t)(j + 1u) * d_pad;
        const float *k2 = keys + (size_t)(j + 2u) * d_pad;
        const float *k3 = keys + (size_t)(j + 3u) * d_pad;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        for (uint32_t d = 0; d < d_pad; d += 8u) {
            __m256 vq = _mm256_loadu_ps(q_pad + d);
            a0 = _mm256_add_ps(a0, _mm256_mul_ps(vq, _mm256_load_ps(k0 + d)));
            a1 = _mm256_add_ps(a1, _mm256_mul_ps(vq, _mm256_load_ps(k1 + d)));
            a2 = _mm256_add_ps(a2, _mm256_mul_ps(vq, _mm256_load_ps(k2 + d)));
            a3 = _mm256_add_ps(a3, _mm256_mul_ps(vq, _mm256_load_ps(k3 + d)));
        }
        float d0 = xeno_xpv4_hsum_ps(a0);
        float d1 = xeno_xpv4_hsum_ps(a1);
        float d2 = xeno_xpv4_hsum_ps(a2);
        float d3 = xeno_xpv4_hsum_ps(a3);
        if (gamma) {
            d0 -= 0.5f * kn2[j + 0u];
            d1 -= 0.5f * kn2[j + 1u];
            d2 -= 0.5f * kn2[j + 2u];
            d3 -= 0.5f * kn2[j + 3u];
        }
        out_scores[j + 0u] = d0 * score_scale;
        out_scores[j + 1u] = d1 * score_scale;
        out_scores[j + 2u] = d2 * score_scale;
        out_scores[j + 3u] = d3 * score_scale;
    }
#endif
    for (; j < len; j++) {
        float dot = xeno_xpv4_dot_f32(q_pad, keys + (size_t)j * d_pad, d_pad);
        if (gamma) dot -= 0.5f * kn2[j];
        out_scores[j] = dot * score_scale;
    }
}

/* ============================================================================
 * Internal Min-Heap for Top-K (root = smallest score among top-K)
 * ============================================================================ */

static inline int xeno_xpv4_hit_worse(XenoXPv4Hit a, XenoXPv4Hit b) {
    /* returns 1 if a is strictly worse than b (lower score, or tie with higher idx) */
    if (a.score != b.score) return a.score < b.score;
    return a.idx > b.idx;
}

static inline void xeno_xpv4_heap_up(XenoXPv4Hit *h, int i) {
    while (i > 0) {
        int p = (i - 1) >> 1;
        if (!xeno_xpv4_hit_worse(h[i], h[p])) break;
        XenoXPv4Hit tmp = h[p]; h[p] = h[i]; h[i] = tmp;
        i = p;
    }
}

static inline void xeno_xpv4_heap_down(XenoXPv4Hit *h, int n, int i) {
    for (;;) {
        int l = (i << 1) + 1;
        int r = l + 1;
        int m = i;
        if (l < n && xeno_xpv4_hit_worse(h[l], h[m])) m = l;
        if (r < n && xeno_xpv4_hit_worse(h[r], h[m])) m = r;
        if (m == i) break;
        XenoXPv4Hit tmp = h[m]; h[m] = h[i]; h[i] = tmp;
        i = m;
    }
}

static inline void xeno_xpv4_heap_push(
    XenoXPv4Hit *h, int *hn, int k, float score, uint32_t idx)
{
    XenoXPv4Hit cand;
    cand.score = score;
    cand.idx = idx;
    if (*hn < k) {
        h[*hn] = cand;
        xeno_xpv4_heap_up(h, (*hn)++);
    } else if (xeno_xpv4_hit_worse(h[0], cand)) {
        h[0] = cand;
        xeno_xpv4_heap_down(h, k, 0);
    }
}

static inline void xeno_xpv4_sort_hits_desc(XenoXPv4Hit *h, int n) {
    for (int i = 1; i < n; i++) {
        XenoXPv4Hit key = h[i];
        int j = i - 1;
        while (j >= 0 && xeno_xpv4_hit_worse(h[j], key)) {
            h[j + 1] = h[j];
            j--;
        }
        h[j + 1] = key;
    }
}

/* Forward declaration: topk_i8 falls back to topk, which is defined later. */
static inline int xeno_xpv4_topk(
    const XenoXPv4Index *idx, const float *query, int k, int gamma,
    float score_scale, XenoXPv4Hit *out_hits, XenoXPv4Stats *stats);

/* INT8 dot: sum q16[d]*kk[d] over d_pad (q16 int16, kk int8). */
static inline int32_t xeno_xpv4_i8_dot(const int16_t *q16, const int8_t *kk, uint32_t d_pad) {
    int32_t acc = 0;
#if defined(__AVX2__) && !defined(XENO_FORCE_SCALAR)
    __m256i v = _mm256_setzero_si256();
    for (uint32_t d = 0; d < d_pad; d += 16) {
        __m256i k16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(kk + d)));
        __m256i q   = _mm256_loadu_si256((const __m256i *)(const void *)(q16 + d));
        v = _mm256_add_epi32(v, _mm256_madd_epi16(q, k16));
    }
    __m128i lo = _mm256_castsi256_si128(v), hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_hadd_epi32(s, s); s = _mm_hadd_epi32(s, s);
    acc = _mm_cvtsi128_si32(s);
#else
    for (uint32_t d = 0; d < d_pad; d++) acc += (int32_t)q16[d] * (int32_t)kk[d];
#endif
    return acc;
}

/* 4-row unrolled INT8 dot product to hide horizontal-reduction latency. */
static inline void xeno_xpv4_i8_dot4(
    const int16_t *q16,
    const int8_t *k0, const int8_t *k1, const int8_t *k2, const int8_t *k3,
    uint32_t d_pad, int32_t out[4])
{
#if defined(__AVX2__) && !defined(XENO_FORCE_SCALAR)
    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
    __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
    for (uint32_t d = 0; d < d_pad; d += 16u) {
        __m256i q = _mm256_loadu_si256((const __m256i *)(const void *)(q16 + d));
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(q, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(k0 + d)))));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(q, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(k1 + d)))));
        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(q, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(k2 + d)))));
        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(q, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(k3 + d)))));
    }
    __m128i s0 = _mm_add_epi32(_mm256_castsi256_si128(a0), _mm256_extracti128_si256(a0, 1));
    __m128i s1 = _mm_add_epi32(_mm256_castsi256_si128(a1), _mm256_extracti128_si256(a1, 1));
    __m128i s2 = _mm_add_epi32(_mm256_castsi256_si128(a2), _mm256_extracti128_si256(a2, 1));
    __m128i s3 = _mm_add_epi32(_mm256_castsi256_si128(a3), _mm256_extracti128_si256(a3, 1));
    s0 = _mm_hadd_epi32(s0, s1);
    s2 = _mm_hadd_epi32(s2, s3);
    s0 = _mm_hadd_epi32(s0, s2);
    out[0] = _mm_cvtsi128_si32(s0);
    out[1] = _mm_cvtsi128_si32(_mm_shuffle_epi32(s0, _MM_SHUFFLE(1, 1, 1, 1)));
    out[2] = _mm_cvtsi128_si32(_mm_shuffle_epi32(s0, _MM_SHUFFLE(2, 2, 2, 2)));
    out[3] = _mm_cvtsi128_si32(_mm_shuffle_epi32(s0, _MM_SHUFFLE(3, 3, 3, 3)));
#else
    out[0] = xeno_xpv4_i8_dot(q16, k0, d_pad);
    out[1] = xeno_xpv4_i8_dot(q16, k1, d_pad);
    out[2] = xeno_xpv4_i8_dot(q16, k2, d_pad);
    out[3] = xeno_xpv4_i8_dot(q16, k3, d_pad);
#endif
}

static inline void xeno_xpv4_i8_eval_row(
    const XenoXPv4Index *idx, const float *q_pad, float sq, int32_t saq,
    int64_t t, int32_t dq, int k, int gamma,
    XenoXPv4Hit *my_heap, int *my_hn, float *thr, uint64_t *cand)
{
    uint32_t d = idx->d, d_pad = idx->d_pad;
    float sk = idx->ks8[t];
    float s_hat = (float)dq * sq * sk;
    float eps = 0.5f * sq * sk * (float)(saq + idx->ksa8[t]) + 0.25f * (float)d * sq * sk;
    float guard = 1e-5f * (fabsf(s_hat) + eps) + 1e-6f;
    float ub = s_hat + eps + guard;
    if (gamma) ub -= 0.5f * idx->k_norm2[t];
    if (*my_hn >= k && ub < *thr) return;
    (*cand)++;
    float s = xeno_xpv4_dot_f32(q_pad, idx->keys + (size_t)t * d_pad, d_pad);
    if (gamma) s -= 0.5f * idx->k_norm2[t];
    xeno_xpv4_heap_push(my_heap, my_hn, k, s, (uint32_t)t);
    if (*my_hn >= k) *thr = my_heap[0].score;
}

/* Exact Top-K through the optional INT8 pre-filter tier.
 *
 * Scans the 1-byte/coord INT8 keys (4 rows at a time), keeps every vector whose
 * rigorous quantized upper bound can still beat the current k-th exact score,
 * and re-ranks only those survivors on the FP32 keys. The bound ub_t >= dot_t
 * is derived from |eq|<=sq/2, |ek|<=sk/2 (with outward-rounded scales and FP32
 * guard), so the returned top-k matches xeno_xpv4_topk. Falls back cleanly to
 * xeno_xpv4_topk if the tier was not built or k > 64. */
static inline int xeno_xpv4_topk_i8(
    const XenoXPv4Index *idx, const float *query, int k, int gamma,
    float score_scale, XenoXPv4Hit *out_hits, XenoXPv4Stats *stats)
{
    if (!idx || !query || !out_hits || k <= 0 || idx->n == 0u) return -1;
    if (!idx->use_i8 || k > 64) {
        return xeno_xpv4_topk(idx, query, k, gamma, score_scale, out_hits, stats);
    }
    if ((uint32_t)k > idx->n) k = (int)idx->n;
    uint32_t d = idx->d, d_pad = idx->d_pad;
    float scale_f = (score_scale > 0.0f) ? score_scale : (float)(1.0 / sqrt((double)d));

    float q_pad[XENO_XPV4_MAX_D];
    int16_t q16[XENO_XPV4_MAX_D];
    float mx = 0.0f;
    for (uint32_t j = 0; j < d; j++) {
        q_pad[j] = query[j];
        float a = fabsf(query[j]);
        if (a > mx) mx = a;
    }
    for (uint32_t j = d; j < d_pad; j++) q_pad[j] = 0.0f;

    float sq = (mx > 0.0f) ? (mx / 127.0f) : 1.0f;
    if (mx > 0.0f && (double)sq * 127.0 < (double)mx) {
        sq = nextafterf(sq, FLT_MAX);
    }
    int32_t saq = 0;
    for (uint32_t j = 0; j < d; j++) {
        int v = (int)lrintf(q_pad[j] / sq);
        if (v > 127) v = 127; else if (v < -127) v = -127;
        q16[j] = (int16_t)v; saq += v < 0 ? -v : v;
    }
    for (uint32_t j = d; j < d_pad; j++) q16[j] = 0;

    int max_threads = 1;
#if defined(_OPENMP)
    max_threads = omp_get_max_threads();
    if (max_threads < 1) max_threads = 1;
#endif
    XenoXPv4Hit *t_heaps = (XenoXPv4Hit *)malloc((size_t)max_threads * (size_t)k * sizeof(XenoXPv4Hit));
    int *t_hn = (int *)calloc((size_t)max_threads, sizeof(int));
    if (!t_heaps || !t_hn) { free(t_heaps); free(t_hn); return -2; }
    uint64_t cand = 0;
    int64_t n_quads = (int64_t)(idx->n >> 2);
    int64_t n_tail_start = n_quads * 4;

    #pragma omp parallel reduction(+:cand)
    {
        int tid = 0;
#if defined(_OPENMP)
        tid = omp_get_thread_num();
#endif
        XenoXPv4Hit *my_heap = t_heaps + (size_t)tid * (size_t)k;
        int my_hn = 0;
        float thr = XENO_XPV4_NEG_INF;

        #pragma omp for schedule(static) nowait
        for (int64_t b = 0; b < n_quads; b++) {
            int64_t t = b * 4;
            int32_t dq[4];
            xeno_xpv4_i8_dot4(
                q16,
                idx->kq8 + (size_t)(t + 0) * d_pad,
                idx->kq8 + (size_t)(t + 1) * d_pad,
                idx->kq8 + (size_t)(t + 2) * d_pad,
                idx->kq8 + (size_t)(t + 3) * d_pad,
                d_pad, dq);
            for (int r = 0; r < 4; r++) {
                xeno_xpv4_i8_eval_row(
                    idx, q_pad, sq, saq, t + r, dq[r], k, gamma,
                    my_heap, &my_hn, &thr, &cand);
            }
        }

        #pragma omp for schedule(static)
        for (int64_t t = n_tail_start; t < (int64_t)idx->n; t++) {
            int32_t dq = xeno_xpv4_i8_dot(q16, idx->kq8 + (size_t)t * d_pad, d_pad);
            xeno_xpv4_i8_eval_row(
                idx, q_pad, sq, saq, t, dq, k, gamma,
                my_heap, &my_hn, &thr, &cand);
        }
        t_hn[tid] = my_hn;
    }

    int on = 0;
    for (int t = 0; t < max_threads; t++)
        for (int i = 0; i < t_hn[t]; i++)
            xeno_xpv4_heap_push(out_hits, &on, k, t_heaps[(size_t)t * k + i].score, t_heaps[(size_t)t * k + i].idx);
    xeno_xpv4_sort_hits_desc(out_hits, on);
    for (int i = 0; i < on; i++) out_hits[i].score *= scale_f;
    free(t_heaps);
    free(t_hn);
    if (stats) {
        stats->pages_total    = idx->n_pages;
        stats->pages_opened   = 0;
        stats->chunks_total   = idx->n_chunks;
        stats->chunks_opened  = 0;
        stats->vecs_evaluated = cand;
    }
    return on;
}

/* ============================================================================
 * 1. Index Construction & Destruction
 * ============================================================================ */

static void xeno_xpv4_build_block(
    const XenoXPv4Index *idx,
    uint8_t *slab,
    uint32_t block_idx,
    uint32_t start,
    uint32_t len)
{
    uint32_t d = idx->d;
    uint32_t d_pad = idx->d_pad;
    XenoXPv4BlockMeta *m = xeno_xpv4_block_meta_mut(slab, idx->block_stride, block_idx);
    int8_t *lq  = (int8_t *)(slab + (size_t)block_idx * idx->block_stride + sizeof(XenoXPv4BlockMeta));
    int8_t *uq  = lq + d_pad;
    int8_t *muq = uq + d_pad;

    double mn[XENO_XPV4_MAX_D];
    double mx[XENO_XPV4_MAX_D];
    double sum[XENO_XPV4_MAX_D];
    double mu_hat[XENO_XPV4_MAX_D];

    for (uint32_t i = 0; i < d; i++) {
        mn[i] = DBL_MAX;
        mx[i] = -DBL_MAX;
        sum[i] = 0.0;
    }

    double max_abs = 0.0;
    double bmax = -DBL_MAX;
    for (uint32_t j = 0; j < len; j++) {
        const float *kv = idx->keys + (size_t)(start + j) * d_pad;
        double n2 = (double)idx->k_norm2[start + j];
        double bval = -0.5 * n2;
        if (bval > bmax) bmax = bval;
        for (uint32_t i = 0; i < d; i++) {
            double v = (double)kv[i];
            if (v < mn[i]) mn[i] = v;
            if (v > mx[i]) mx[i] = v;
            sum[i] += v;
            double av = fabs(v);
            if (av > max_abs) max_abs = av;
        }
    }

    /* Outward-rounded box scale */
    float s_box = 1.0f;
    if (max_abs > 0.0) {
        double sb = (max_abs / 127.0) * XENO_XPV4_ETA;
        s_box = (float)sb;
        if ((double)s_box * 127.0 < max_abs) {
            s_box = nextafterf(s_box, FLT_MAX);
        }
    }
    double sb_exact = (double)s_box;

    /* Outward-rounded box endpoints Lq, Uq */
    for (uint32_t i = 0; i < d; i++) {
        int lqi = xeno_xpv4_clamp_i32((int)floor(mn[i] / sb_exact), -127, 127);
        if ((double)lqi * sb_exact > mn[i] && lqi > -127) lqi--;
        int uqi = xeno_xpv4_clamp_i32((int)ceil(mx[i] / sb_exact), -127, 127);
        if ((double)uqi * sb_exact < mx[i] && uqi < 127) uqi++;
        lq[i] = (int8_t)lqi;
        uq[i] = (int8_t)uqi;
    }

    /* Quantized centroid mu_hat and exact radius R_B centered on mu_hat */
    double inv_len = (len > 0u) ? (1.0 / (double)len) : 0.0;
    double mu_max = 0.0;
    for (uint32_t i = 0; i < d; i++) {
        sum[i] *= inv_len;
        double av = fabs(sum[i]);
        if (av > mu_max) mu_max = av;
    }
    float s_mu = (mu_max > 0.0) ? (float)((mu_max / 127.0) * XENO_XPV4_ETA) : 1.0f;
    double sm_exact = (double)s_mu;
    double mu_n2 = 0.0;
    for (uint32_t i = 0; i < d; i++) {
        int mqi = xeno_xpv4_clamp_i32((int)llround(sum[i] / sm_exact), -127, 127);
        muq[i] = (int8_t)mqi;
        mu_hat[i] = (double)mqi * sm_exact;
        mu_n2 += mu_hat[i] * mu_hat[i];
    }

    /* Zero pad [d, d_pad) */
    for (uint32_t i = d; i < d_pad; i++) {
        lq[i] = 0;
        uq[i] = 0;
        muq[i] = 0;
    }

    double max_r2 = 0.0;
    for (uint32_t j = 0; j < len; j++) {
        const float *kv = idx->keys + (size_t)(start + j) * d_pad;
        double r2 = 0.0;
        for (uint32_t i = 0; i < d; i++) {
            double diff = (double)kv[i] - mu_hat[i];
            r2 += diff * diff;
        }
        if (r2 > max_r2) max_r2 = r2;
    }

    m->s_box    = s_box;
    m->s_mu     = s_mu;
    m->radius   = (float)(sqrt(max_r2) * XENO_XPV4_ETA + 1e-7);
    m->mu_norm2 = (float)mu_n2;
    m->bmax     = (float)bmax;
    m->start    = start;
    m->len      = len;
    m->_pad     = 0u;
}

static inline int xeno_xpv4_build(
    XenoXPv4Index *idx,
    const float *keys_in,
    uint32_t n,
    uint32_t d)
{
    if (!idx || !keys_in || n == 0u || d == 0u || d > XENO_XPV4_MAX_D) {
        return -1;
    }
    memset(idx, 0, sizeof(*idx));

    uint32_t d_pad = (d + (XENO_XPV4_ALIGN - 1u)) & ~(XENO_XPV4_ALIGN - 1u);
    uint32_t n_chunks = (n + XENO_XPV4_CHUNK - 1u) / XENO_XPV4_CHUNK;
    uint32_t n_pages  = (n + XENO_XPV4_SUPERPAGE - 1u) / XENO_XPV4_SUPERPAGE;
    size_t raw_stride = sizeof(XenoXPv4BlockMeta) + 3u * (size_t)d_pad;
    size_t block_stride = (raw_stride + (XENO_XPV4_ALIGN - 1u)) & ~(size_t)(XENO_XPV4_ALIGN - 1u);

    idx->n = n;
    idx->d = d;
    idx->d_pad = d_pad;
    idx->n_chunks = n_chunks;
    idx->n_pages = n_pages;
    idx->block_stride = block_stride;

    idx->keys       = (float *)xeno_xpv4_aligned_alloc((size_t)n * d_pad * sizeof(float));
    idx->k_norm2    = (float *)xeno_xpv4_aligned_alloc((size_t)n * sizeof(float));
    idx->page_slab  = (uint8_t *)xeno_xpv4_aligned_alloc((size_t)n_pages * block_stride);
    idx->chunk_slab = (uint8_t *)xeno_xpv4_aligned_alloc((size_t)n_chunks * block_stride);

    if (!idx->keys || !idx->k_norm2 || !idx->page_slab || !idx->chunk_slab) {
        xeno_xpv4_aligned_free(idx->keys);
        xeno_xpv4_aligned_free(idx->k_norm2);
        xeno_xpv4_aligned_free(idx->page_slab);
        xeno_xpv4_aligned_free(idx->chunk_slab);
        memset(idx, 0, sizeof(*idx));
        return -2;
    }

    /* Copy & pad keys + precompute ||K_t||_2^2 */
    #pragma omp parallel for schedule(dynamic, 16)
    for (int64_t p = 0; p < (int64_t)n_pages; p++) {
        uint32_t start = (uint32_t)p * XENO_XPV4_SUPERPAGE;
        uint32_t len = (start + XENO_XPV4_SUPERPAGE <= n) ? XENO_XPV4_SUPERPAGE : (n - start);
        for (uint32_t j = 0; j < len; j++) {
            uint32_t t = start + j;
            const float *src = keys_in + (size_t)t * d;
            float *dst = idx->keys + (size_t)t * d_pad;
            double n2 = 0.0;
            for (uint32_t i = 0; i < d; i++) {
                float v = src[i];
                dst[i] = v;
                n2 += (double)v * (double)v;
            }
            for (uint32_t i = d; i < d_pad; i++) dst[i] = 0.0f;
            idx->k_norm2[t] = (float)n2;
        }

        /* Build Tier-2 Super-Page */
        xeno_xpv4_build_block(idx, idx->page_slab, (uint32_t)p, start, len);

        /* Build Tier-1 Chunks inside this Super-Page */
        uint32_t c_start = (uint32_t)p * XENO_XPV4_CHUNKS_PER_PG;
        uint32_t c_end   = c_start + XENO_XPV4_CHUNKS_PER_PG;
        if (c_end > n_chunks) c_end = n_chunks;
        for (uint32_t c = c_start; c < c_end; c++) {
            uint32_t cs = c * XENO_XPV4_CHUNK;
            uint32_t cl = (cs + XENO_XPV4_CHUNK <= n) ? XENO_XPV4_CHUNK : (n - cs);
            xeno_xpv4_build_block(idx, idx->chunk_slab, c, cs, cl);
        }
    }

    return 0;
}

static inline void xeno_xpv4_free(XenoXPv4Index *idx) {
    if (!idx) return;
    xeno_xpv4_aligned_free(idx->keys);
    xeno_xpv4_aligned_free(idx->k_norm2);
    xeno_xpv4_aligned_free(idx->page_slab);
    xeno_xpv4_aligned_free(idx->chunk_slab);
    xeno_xpv4_aligned_free(idx->kq8);
    xeno_xpv4_aligned_free(idx->ks8);
    xeno_xpv4_aligned_free(idx->ksa8);
    memset(idx, 0, sizeof(*idx));
}

/* Build the optional INT8 pre-filter tier from the FP32 keys already stored.
 * Opt-in: default memory is unchanged until this is called. Returns 0 on
 * success, negative on allocation failure. */
static inline int xeno_xpv4_build_i8(XenoXPv4Index *idx) {
    if (!idx || !idx->keys || idx->use_i8) return idx && idx->use_i8 ? 0 : -1;
    uint32_t n = idx->n, d = idx->d, d_pad = idx->d_pad;
    idx->kq8  = (int8_t  *)xeno_xpv4_aligned_alloc((size_t)n * d_pad);
    idx->ks8  = (float   *)xeno_xpv4_aligned_alloc((size_t)n * sizeof(float));
    idx->ksa8 = (int32_t *)xeno_xpv4_aligned_alloc((size_t)n * sizeof(int32_t));
    if (!idx->kq8 || !idx->ks8 || !idx->ksa8) {
        xeno_xpv4_aligned_free(idx->kq8); xeno_xpv4_aligned_free(idx->ks8);
        xeno_xpv4_aligned_free(idx->ksa8);
        idx->kq8 = NULL; idx->ks8 = NULL; idx->ksa8 = NULL;
        return -2;
    }
    #pragma omp parallel for schedule(static)
    for (int64_t t = 0; t < (int64_t)n; t++) {
        const float *k = idx->keys + (size_t)t * d_pad;
        float mx = 0.0f;
        for (uint32_t j = 0; j < d; j++) { float a = fabsf(k[j]); if (a > mx) mx = a; }
        float sk = (mx > 0.0f) ? (mx / 127.0f) : 1.0f;
        if (mx > 0.0f && (double)sk * 127.0 < (double)mx) {
            sk = nextafterf(sk, FLT_MAX);
        }
        idx->ks8[t] = sk;
        int32_t sa = 0;
        int8_t *dst = idx->kq8 + (size_t)t * d_pad;
        for (uint32_t j = 0; j < d; j++) {
            int v = (int)lrintf(k[j] / sk);
            if (v > 127) v = 127; else if (v < -127) v = -127;
            dst[j] = (int8_t)v; sa += v < 0 ? -v : v;
        }
        for (uint32_t j = d; j < d_pad; j++) dst[j] = 0;
        idx->ksa8[t] = sa;
    }
    idx->use_i8 = 1;
    return 0;
}

/* ============================================================================
 * 2. Exact Top-K / O1 Retrieval (0-miss Certified Dual-Bound Pruning)
 * ============================================================================ */

static inline int xeno_xpv4_topk(
    const XenoXPv4Index *idx,
    const float *query,
    int k,
    int gamma,
    float score_scale,
    XenoXPv4Hit *out_hits,
    XenoXPv4Stats *stats)
{
    if (!idx || !query || !out_hits || k <= 0 || idx->n == 0u) return -1;
    if ((uint32_t)k > idx->n) k = (int)idx->n;

    double scale_d = (score_scale > 0.0f) ? (double)score_scale : (1.0 / sqrt((double)idx->d));
    float  scale_f = (float)scale_d;

    XenoXPv4PreparedQuery pq;
    xeno_xpv4_prepare_query(&pq, query, idx->d, idx->d_pad);

    uint32_t n_pages = idx->n_pages;
    float *page_ub = (float *)xeno_xpv4_aligned_alloc((size_t)n_pages * sizeof(float));
    uint64_t n_vis_words = ((uint64_t)n_pages + 63ULL) >> 6;
    uint64_t *visited = (uint64_t *)calloc((size_t)n_vis_words, sizeof(uint64_t));
    if (!page_ub || !visited) {
        xeno_xpv4_aligned_free(page_ub);
        free(visited);
        return -2;
    }

    int max_threads = 1;
#if defined(_OPENMP)
    max_threads = omp_get_max_threads();
    if (max_threads < 1) max_threads = 1;
#endif

    XenoXPv4Hit *t_heaps = (XenoXPv4Hit *)malloc((size_t)max_threads * (size_t)k * sizeof(XenoXPv4Hit));
    int *t_hn = (int *)calloc((size_t)max_threads, sizeof(int));
    if (!t_heaps || !t_hn) {
        xeno_xpv4_aligned_free(page_ub);
        free(visited);
        free(t_heaps);
        free(t_hn);
        return -2;
    }

    /* Probe top-P pages in Phase 2 to seed a tight initial threshold */
    int probe_count = (k <= 4) ? 2 : 4;
    if ((uint32_t)probe_count > n_pages) probe_count = (int)n_pages;
    XenoXPv4Hit probe_pages[8];
    int probe_n = 0;

    float global_thr = XENO_XPV4_NEG_INF;
    int global_full = 0;
    uint64_t total_pages_opened = 0;
    uint64_t total_chunks_opened = 0;
    uint64_t total_vecs_eval = 0;

    #pragma omp parallel reduction(+:total_pages_opened,total_chunks_opened,total_vecs_eval)
    {
        int tid = 0;
#if defined(_OPENMP)
        tid = omp_get_thread_num();
#endif
        XenoXPv4Hit *my_heap = t_heaps + (size_t)tid * (size_t)k;
        int my_hn = 0;

        /* Phase 1: Parallel L3-resident Super-Page bound scan */
        XenoXPv4Hit loc_top[8];
        int loc_n = 0;
        #pragma omp for schedule(dynamic, 16)
        for (int64_t p = 0; p < (int64_t)n_pages; p++) {
            float ub = xeno_xpv4_block_ub(
                idx->page_slab, idx->block_stride, (uint32_t)p, &pq, gamma, scale_d);
            page_ub[p] = ub;
            xeno_xpv4_heap_push(loc_top, &loc_n, probe_count, ub, (uint32_t)p);
        }

        #pragma omp critical
        {
            for (int i = 0; i < loc_n; i++) {
                xeno_xpv4_heap_push(probe_pages, &probe_n, probe_count, loc_top[i].score, loc_top[i].idx);
            }
        }
        #pragma omp barrier

        /* Phase 2: Single-thread probe of top Super-Pages to establish tight global_thr */
        #pragma omp single
        {
            xeno_xpv4_sort_hits_desc(probe_pages, probe_n);
            float scores[XENO_XPV4_CHUNK];
            for (int pi = 0; pi < probe_n; pi++) {
                uint32_t p = probe_pages[pi].idx;
                if (my_hn >= k && page_ub[p] < my_heap[0].score) break;
                visited[p >> 6] |= (1ULL << (p & 63u));
                total_pages_opened++;

                uint32_t c_start = p * XENO_XPV4_CHUNKS_PER_PG;
                uint32_t c_end   = c_start + XENO_XPV4_CHUNKS_PER_PG;
                if (c_end > idx->n_chunks) c_end = idx->n_chunks;
                for (uint32_t c = c_start; c < c_end; c++) {
                    if (my_hn >= k) {
                        float cub = xeno_xpv4_block_ub(
                            idx->chunk_slab, idx->block_stride, c, &pq, gamma, scale_d);
                        if (cub < my_heap[0].score) continue;
                    }
                    total_chunks_opened++;
                    const XenoXPv4BlockMeta *cm = xeno_xpv4_block_meta(idx->chunk_slab, idx->block_stride, c);
                    xeno_xpv4_eval_chunk(idx, cm->start, cm->len, pq.q_pad, gamma, scale_f, scores);
                    total_vecs_eval += cm->len;
                    for (uint32_t j = 0; j < cm->len; j++) {
                        xeno_xpv4_heap_push(my_heap, &my_hn, k, scores[j], cm->start + j);
                    }
                }
            }
            if (my_hn >= k) {
                global_thr = my_heap[0].score;
                global_full = 1;
            }
        }

        /* Phase 3: Parallel pruned verification of all remaining Super-Pages */
        float local_thr = global_thr;
        int local_full = global_full;
        float scores[XENO_XPV4_CHUNK];

        #pragma omp for schedule(dynamic, 16)
        for (int64_t p = 0; p < (int64_t)n_pages; p++) {
            uint32_t pu = (uint32_t)p;
            if ((visited[pu >> 6] >> (pu & 63u)) & 1ULL) continue;

            if (local_full && page_ub[pu] < local_thr) continue;

            /* Refresh threshold from shared global_thr */
            float g_thr;
            #pragma omp atomic read
            g_thr = global_thr;
            if (g_thr > local_thr) { local_thr = g_thr; local_full = 1; }
            if (local_full && page_ub[pu] < local_thr) continue;

            total_pages_opened++;
            uint32_t c_start = pu * XENO_XPV4_CHUNKS_PER_PG;
            uint32_t c_end   = c_start + XENO_XPV4_CHUNKS_PER_PG;
            if (c_end > idx->n_chunks) c_end = idx->n_chunks;

            for (uint32_t c = c_start; c < c_end; c++) {
                float cub = xeno_xpv4_block_ub(
                    idx->chunk_slab, idx->block_stride, c, &pq, gamma, scale_d);
                if (local_full && cub < local_thr) continue;

                total_chunks_opened++;
                const XenoXPv4BlockMeta *cm = xeno_xpv4_block_meta(idx->chunk_slab, idx->block_stride, c);
                xeno_xpv4_eval_chunk(idx, cm->start, cm->len, pq.q_pad, gamma, scale_f, scores);
                total_vecs_eval += cm->len;

                for (uint32_t j = 0; j < cm->len; j++) {
                    if (!local_full || scores[j] >= local_thr) {
                        xeno_xpv4_heap_push(my_heap, &my_hn, k, scores[j], cm->start + j);
                        if (my_hn >= k && my_heap[0].score > local_thr) {
                            local_thr = my_heap[0].score;
                            local_full = 1;
                        }
                    }
                }
            }

            if (local_full) {
                float cur_g;
                #pragma omp atomic read
                cur_g = global_thr;
                if (local_thr > cur_g) {
                    #pragma omp critical
                    {
                        if (local_thr > global_thr) {
                            #pragma omp atomic write
                            global_thr = local_thr;
                            global_full = 1;
                        }
                    }
                }
            }
        }
        t_hn[tid] = my_hn;
    }

    /* Merge thread-local heaps */
    int out_n = 0;
    for (int t = 0; t < max_threads; t++) {
        const XenoXPv4Hit *th = t_heaps + (size_t)t * (size_t)k;
        for (int i = 0; i < t_hn[t]; i++) {
            xeno_xpv4_heap_push(out_hits, &out_n, k, th[i].score, th[i].idx);
        }
    }
    xeno_xpv4_sort_hits_desc(out_hits, out_n);

    if (stats) {
        stats->pages_total    = idx->n_pages;
        stats->pages_opened   = total_pages_opened;
        stats->chunks_total   = idx->n_chunks;
        stats->chunks_opened  = total_chunks_opened;
        stats->vecs_evaluated = total_vecs_eval;
    }

    xeno_xpv4_aligned_free(page_ub);
    free(visited);
    free(t_heaps);
    free(t_hn);
    return out_n;
}

/* ============================================================================
 * 3. Exact Two-Pass Thermal Window O2 Softmax
 * ============================================================================ */

static inline int xeno_xpv4_softmax_o2(
    const XenoXPv4Index *idx,
    const float *query,
    const float *values,       /* [n * dv] row-major, or NULL to alias idx->keys (dv = idx->d) */
    uint32_t dv,               /* value dimension (ignored if values == NULL) */
    double beta,               /* inverse temperature (> 0) */
    double delta_cut,          /* thermal cutoff in nats (e.g. 28.0..32.0; <=0 => 28.0) */
    int gamma,
    float score_scale,
    float *ev_out,             /* [dv] output E_beta[V], may be NULL */
    XenoXPv4SoftmaxResult *res,
    XenoXPv4Stats *stats)
{
    if (!idx || !query || !res || beta <= 0.0 || idx->n == 0u) return -1;
    if (delta_cut <= 0.0) delta_cut = 28.0;
    uint32_t eff_dv = values ? dv : idx->d;
    uint32_t v_stride = values ? dv : idx->d_pad;
    const float *v_base = values ? values : idx->keys;

    double scale_d = (score_scale > 0.0f) ? (double)score_scale : (1.0 / sqrt((double)idx->d));
    float  scale_f = (float)scale_d;

    /* Pass 1: Exact O1 global argmax m* */
    XenoXPv4Hit top1;
    XenoXPv4Stats st1;
    memset(&st1, 0, sizeof(st1));
    int rc = xeno_xpv4_topk(idx, query, 1, gamma, score_scale, &top1, &st1);
    if (rc <= 0) return -1;

    double m_star = (double)top1.score;
    double score_cut = m_star - (delta_cut / beta);

    /* Pass 2: Pruned exact thermal window accumulation */
    XenoXPv4PreparedQuery pq;
    xeno_xpv4_prepare_query(&pq, query, idx->d, idx->d_pad);

    int max_threads = 1;
#if defined(_OPENMP)
    max_threads = omp_get_max_threads();
    if (max_threads < 1) max_threads = 1;
#endif

    double *t_ev = NULL;
    if (ev_out && eff_dv > 0u) {
        t_ev = (double *)calloc((size_t)max_threads * (size_t)eff_dv, sizeof(double));
        if (!t_ev) return -2;
    }

    double sum_z = 0.0;
    double sum_wdiff = 0.0;
    uint64_t surviving = 0;
    uint64_t p2_pages_opened = 0;
    uint64_t p2_chunks_opened = 0;
    uint64_t p2_vecs_eval = 0;

    #pragma omp parallel reduction(+:sum_z,sum_wdiff,surviving,p2_pages_opened,p2_chunks_opened,p2_vecs_eval)
    {
        int tid = 0;
#if defined(_OPENMP)
        tid = omp_get_thread_num();
#endif
        double *my_ev = t_ev ? (t_ev + (size_t)tid * (size_t)eff_dv) : NULL;
        float scores[XENO_XPV4_CHUNK];

        #pragma omp for schedule(dynamic, 16)
        for (int64_t p = 0; p < (int64_t)idx->n_pages; p++) {
            float pub = xeno_xpv4_block_ub(
                idx->page_slab, idx->block_stride, (uint32_t)p, &pq, gamma, scale_d);
            if ((double)pub < score_cut) continue;

            p2_pages_opened++;
            uint32_t c_start = (uint32_t)p * XENO_XPV4_CHUNKS_PER_PG;
            uint32_t c_end   = c_start + XENO_XPV4_CHUNKS_PER_PG;
            if (c_end > idx->n_chunks) c_end = idx->n_chunks;

            for (uint32_t c = c_start; c < c_end; c++) {
                float cub = xeno_xpv4_block_ub(
                    idx->chunk_slab, idx->block_stride, c, &pq, gamma, scale_d);
                if ((double)cub < score_cut) continue;

                p2_chunks_opened++;
                const XenoXPv4BlockMeta *cm = xeno_xpv4_block_meta(idx->chunk_slab, idx->block_stride, c);
                xeno_xpv4_eval_chunk(idx, cm->start, cm->len, pq.q_pad, gamma, scale_f, scores);
                p2_vecs_eval += cm->len;

                for (uint32_t j = 0; j < cm->len; j++) {
                    double diff = beta * ((double)scores[j] - m_star);
                    if (diff >= -delta_cut) {
                        double w = exp(diff);
                        sum_z += w;
                        sum_wdiff += w * diff;
                        surviving++;
                        if (my_ev) {
                            const float *vt = v_base + (size_t)(cm->start + j) * v_stride;
                            for (uint32_t i = 0; i < eff_dv; i++) {
                                my_ev[i] += w * (double)vt[i];
                            }
                        }
                    }
                }
            }
        }
    }

    if (sum_z <= 0.0) {
        /* Fallback safety: at least top1 is always at diff == 0 => w == 1 */
        sum_z = 1.0;
        sum_wdiff = 0.0;
    }

    double inv_z = 1.0 / sum_z;
    if (ev_out && t_ev) {
        for (uint32_t i = 0; i < eff_dv; i++) {
            double acc = 0.0;
            for (int t = 0; t < max_threads; t++) {
                acc += t_ev[(size_t)t * (size_t)eff_dv + i];
            }
            ev_out[i] = (float)(acc * inv_z);
        }
    }
    free(t_ev);

    double ln_z_shifted = log(sum_z);
    double entropy = ln_z_shifted - (sum_wdiff * inv_z);
    if (entropy < 0.0) entropy = 0.0;

    res->m_star         = top1.score;
    res->best_idx       = top1.idx;
    res->ln_z           = beta * m_star + ln_z_shifted;
    res->entropy        = entropy;
    res->n_eff          = exp(entropy);
    res->surviving_vecs = surviving;

    if (stats) {
        stats->pages_total    = idx->n_pages;
        stats->pages_opened   = st1.pages_opened + p2_pages_opened;
        stats->chunks_total   = idx->n_chunks;
        stats->chunks_opened  = st1.chunks_opened + p2_chunks_opened;
        stats->vecs_evaluated = st1.vecs_evaluated + p2_vecs_eval;
    }
    return 0;
}

/* ============================================================================
 * 4. Parametric Dinkelbach Fractional Lifting
 *    Exact max_t <Q_A, K_t> / (<Q_B, K_t> + c), assuming <Q_B, K_t> + c > 0
 * ============================================================================ */

static inline double xeno_xpv4_dot_f64(const float *a, const float *b, uint32_t d) {
    double s = 0.0;
    for (uint32_t i = 0; i < d; i++) s += (double)a[i] * (double)b[i];
    return s;
}

static inline int xeno_xpv4_dinkelbach(
    const XenoXPv4Index *idx,
    const float *q_a,
    const float *q_b,
    double c_offset,
    int max_iters,
    XenoXPv4DinkelbachResult *res,
    XenoXPv4Stats *stats)
{
    if (!idx || !q_a || !q_b || !res || idx->n == 0u) return -1;
    if (max_iters <= 0) max_iters = 16;

    uint32_t d = idx->d;
    uint32_t d_pad = idx->d_pad;
    float q_lin[XENO_XPV4_MAX_D];

    /* Seed lambda_0 from index 0 */
    uint32_t best_idx = 0u;
    double num0 = xeno_xpv4_dot_f64(q_a, idx->keys, d);
    double den0 = xeno_xpv4_dot_f64(q_b, idx->keys, d) + c_offset;
    if (den0 <= 0.0) return -3;
    double lambda = num0 / den0;

    XenoXPv4Stats agg;
    memset(&agg, 0, sizeof(agg));
    agg.pages_total  = idx->n_pages;
    agg.chunks_total = idx->n_chunks;

    int iters = 0;
    for (int it = 0; it < max_iters; it++) {
        iters = it + 1;
        for (uint32_t i = 0; i < d; i++) {
            q_lin[i] = (float)((double)q_a[i] - lambda * (double)q_b[i]);
        }

        /* Retrieve top-4 linear hits to break any FP32 tie cleanly in FP64 */
        XenoXPv4Hit hits[4];
        int k_probe = (idx->n >= 4u) ? 4 : (int)idx->n;
        XenoXPv4Stats st;
        int got = xeno_xpv4_topk(idx, q_lin, k_probe, 0, 1.0f, hits, &st);
        if (got <= 0) return -1;

        agg.pages_opened   += st.pages_opened;
        agg.chunks_opened  += st.chunks_opened;
        agg.vecs_evaluated += st.vecs_evaluated;

        /* Pick candidate with highest F(lambda) = num - lambda * den */
        double best_f = -DBL_MAX;
        uint32_t cand_idx = hits[0].idx;
        double cand_ratio = lambda;
        for (int h = 0; h < got; h++) {
            const float *kt = idx->keys + (size_t)hits[h].idx * d_pad;
            double num = xeno_xpv4_dot_f64(q_a, kt, d);
            double den = xeno_xpv4_dot_f64(q_b, kt, d) + c_offset;
            if (den <= 0.0) continue;
            double fval = num - lambda * den;
            if (fval > best_f) {
                best_f = fval;
                cand_idx = hits[h].idx;
                cand_ratio = num / den;
            }
        }

        double tol = 1e-6 * (1.0 + fabs(lambda));
        if (cand_ratio > lambda) {
            lambda = cand_ratio;
            best_idx = cand_idx;
        }
        if (best_f <= tol) {
            break;
        }
    }

    res->best_idx   = best_idx;
    res->best_ratio = lambda;
    res->iterations = iters;
    if (stats) *stats = agg;
    return 0;
}

/* ============================================================================
 * 5. Active-Mask Sub-Query Marginalization (Zero Index Rebuild)
 * ============================================================================ */

/* Certified upper bound for masked L2:
 * score_A(Q, K_t) = -0.5 * sum_{d in A} (Q[d] - K_t[d])^2 * score_scale
 * Intersects exact active-box lower bound with projected-ball lower bound.
 */
static inline float xeno_xpv4_masked_l2_block_ub(
    const uint8_t *slab,
    size_t stride,
    uint32_t block_idx,
    const float *q_pad,
    const uint64_t *active_mask,
    uint32_t d,
    uint32_t d_pad,
    double score_scale)
{
    const XenoXPv4BlockMeta *m = xeno_xpv4_block_meta(slab, stride, block_idx);
    const int8_t *lq  = xeno_xpv4_block_lq(slab, stride, block_idx);
    const int8_t *uq  = xeno_xpv4_block_uq(slab, stride, block_idx, d_pad);
    const int8_t *muq = xeno_xpv4_block_muq(slab, stride, block_idx, d_pad);

    double sb = (double)m->s_box;
    double sm = (double)m->s_mu;
    double d2_box = 0.0;
    double d2_mu  = 0.0;

    uint32_t n_words = (d + 63u) >> 6;
    for (uint32_t w = 0; w < n_words; w++) {
        uint64_t bits = active_mask[w];
        uint32_t base = w << 6;
        while (bits) {
            uint32_t bit = xeno_xpv4_tzcnt64(bits);
            bits = xeno_xpv4_blsr64(bits);
            uint32_t i = base + bit;
            if (i >= d) break;

            double qv = (double)q_pad[i];
            double lo = (double)lq[i] * sb;
            double hi = (double)uq[i] * sb;
            double dd = 0.0;
            if (qv < lo) dd = lo - qv;
            else if (qv > hi) dd = qv - hi;
            d2_box += dd * dd;

            double dm = qv - (double)muq[i] * sm;
            d2_mu += dm * dm;
        }
    }

    /* Projected-ball lower bound: ||Q_A - K_{t,A}||_2 >= max(0, ||Q_A - mu_A||_2 - R_B) */
    double d_ball = sqrt(d2_mu) - (double)m->radius;
    double d2_ball = (d_ball > 0.0) ? (d_ball * d_ball) : 0.0;
    double d2_min = (d2_box > d2_ball) ? d2_box : d2_ball;

    double ub = -0.5 * d2_min + 1e-5 * (1.0 + d2_min);
    return (float)(ub * score_scale);
}

static inline void xeno_xpv4_eval_masked_l2_chunk(
    const XenoXPv4Index *idx,
    uint32_t start,
    uint32_t len,
    const float *q_pad,
    const uint32_t *mask_u32,
    float score_scale,
    float *out_scores)
{
    uint32_t d_pad = idx->d_pad;
    const float *keys = idx->keys + (size_t)start * d_pad;
    for (uint32_t j = 0; j < len; j++) {
        const float *kt = keys + (size_t)j * d_pad;
#if defined(__AVX2__) && !defined(XENO_FORCE_SCALAR)
        __m256 acc = _mm256_setzero_ps();
        for (uint32_t d = 0; d < d_pad; d += 8u) {
            __m256 vq = _mm256_loadu_ps(q_pad + d);
            __m256 vk = _mm256_load_ps(kt + d);
            __m256 vm = _mm256_castsi256_ps(_mm256_loadu_si256((const __m256i *)(const void *)(mask_u32 + d)));
            __m256 df = _mm256_and_ps(_mm256_sub_ps(vq, vk), vm);
            acc = _mm256_add_ps(acc, _mm256_mul_ps(df, df));
        }
        float d2 = xeno_xpv4_hsum_ps(acc);
#else
        float d2 = 0.0f;
        for (uint32_t d = 0; d < idx->d; d++) {
            if (mask_u32[d]) {
                float df = q_pad[d] - kt[d];
                d2 += df * df;
            }
        }
#endif
        out_scores[j] = (-0.5f * d2) * score_scale;
    }
}

/*
 * Active-Mask Top-K:
 *   active_mask: array of ceil(D/64) uint64_t words (bit d set => dim d is active).
 *   gamma == 0: exact top-K of sum_{d in A} Q[d]*K_t[d] * score_scale
 *   gamma == 1: exact top-K of -0.5 * sum_{d in A} (Q[d] - K_t[d])^2 * score_scale
 */
static inline int xeno_xpv4_masked_topk(
    const XenoXPv4Index *idx,
    const float *query,
    const uint64_t *active_mask,
    int k,
    int gamma,
    float score_scale,
    XenoXPv4Hit *out_hits,
    XenoXPv4Stats *stats)
{
    if (!idx || !query || !active_mask || !out_hits || k <= 0 || idx->n == 0u) return -1;
    if ((uint32_t)k > idx->n) k = (int)idx->n;

    uint32_t d = idx->d;
    uint32_t d_pad = idx->d_pad;

    /* For gamma == 0 (inner product), zeroing inactive Q coords is exact and reuses xeno_xpv4_topk */
    if (gamma == 0) {
        float q_masked[XENO_XPV4_MAX_D];
        for (uint32_t i = 0; i < d; i++) {
            int on = (int)((active_mask[i >> 6] >> (i & 63u)) & 1ULL);
            q_masked[i] = on ? query[i] : 0.0f;
        }
        return xeno_xpv4_topk(idx, q_masked, k, 0, score_scale, out_hits, stats);
    }

    /* gamma == 1: exact masked Euclidean distance */
    double scale_d = (score_scale > 0.0f) ? (double)score_scale : (1.0 / sqrt((double)d));
    float  scale_f = (float)scale_d;

    float    q_pad[XENO_XPV4_MAX_D];
    uint32_t mask_u32[XENO_XPV4_MAX_D];
    for (uint32_t i = 0; i < d; i++) {
        int on = (int)((active_mask[i >> 6] >> (i & 63u)) & 1ULL);
        q_pad[i] = on ? query[i] : 0.0f;
        mask_u32[i] = on ? 0xFFFFFFFFu : 0u;
    }
    for (uint32_t i = d; i < d_pad; i++) {
        q_pad[i] = 0.0f;
        mask_u32[i] = 0u;
    }

    uint32_t n_pages = idx->n_pages;
    float *page_ub = (float *)xeno_xpv4_aligned_alloc((size_t)n_pages * sizeof(float));
    uint64_t n_vis_words = ((uint64_t)n_pages + 63ULL) >> 6;
    uint64_t *visited = (uint64_t *)calloc((size_t)n_vis_words, sizeof(uint64_t));
    if (!page_ub || !visited) {
        xeno_xpv4_aligned_free(page_ub);
        free(visited);
        return -2;
    }

    int max_threads = 1;
#if defined(_OPENMP)
    max_threads = omp_get_max_threads();
    if (max_threads < 1) max_threads = 1;
#endif
    XenoXPv4Hit *t_heaps = (XenoXPv4Hit *)malloc((size_t)max_threads * (size_t)k * sizeof(XenoXPv4Hit));
    int *t_hn = (int *)calloc((size_t)max_threads, sizeof(int));
    if (!t_heaps || !t_hn) {
        xeno_xpv4_aligned_free(page_ub);
        free(visited);
        free(t_heaps);
        free(t_hn);
        return -2;
    }

    int probe_count = (k <= 4) ? 2 : 4;
    if ((uint32_t)probe_count > n_pages) probe_count = (int)n_pages;
    XenoXPv4Hit probe_pages[8];
    int probe_n = 0;

    float global_thr = XENO_XPV4_NEG_INF;
    int global_full = 0;
    uint64_t total_pages_opened = 0;
    uint64_t total_chunks_opened = 0;
    uint64_t total_vecs_eval = 0;

    #pragma omp parallel reduction(+:total_pages_opened,total_chunks_opened,total_vecs_eval)
    {
        int tid = 0;
#if defined(_OPENMP)
        tid = omp_get_thread_num();
#endif
        XenoXPv4Hit *my_heap = t_heaps + (size_t)tid * (size_t)k;
        int my_hn = 0;

        XenoXPv4Hit loc_top[8];
        int loc_n = 0;
        #pragma omp for schedule(dynamic, 16)
        for (int64_t p = 0; p < (int64_t)n_pages; p++) {
            float ub = xeno_xpv4_masked_l2_block_ub(
                idx->page_slab, idx->block_stride, (uint32_t)p,
                q_pad, active_mask, d, d_pad, scale_d);
            page_ub[p] = ub;
            xeno_xpv4_heap_push(loc_top, &loc_n, probe_count, ub, (uint32_t)p);
        }

        #pragma omp critical
        {
            for (int i = 0; i < loc_n; i++) {
                xeno_xpv4_heap_push(probe_pages, &probe_n, probe_count, loc_top[i].score, loc_top[i].idx);
            }
        }
        #pragma omp barrier

        #pragma omp single
        {
            xeno_xpv4_sort_hits_desc(probe_pages, probe_n);
            float scores[XENO_XPV4_CHUNK];
            for (int pi = 0; pi < probe_n; pi++) {
                uint32_t p = probe_pages[pi].idx;
                if (my_hn >= k && page_ub[p] < my_heap[0].score) break;
                visited[p >> 6] |= (1ULL << (p & 63u));
                total_pages_opened++;

                uint32_t c_start = p * XENO_XPV4_CHUNKS_PER_PG;
                uint32_t c_end   = c_start + XENO_XPV4_CHUNKS_PER_PG;
                if (c_end > idx->n_chunks) c_end = idx->n_chunks;
                for (uint32_t c = c_start; c < c_end; c++) {
                    if (my_hn >= k) {
                        float cub = xeno_xpv4_masked_l2_block_ub(
                            idx->chunk_slab, idx->block_stride, c,
                            q_pad, active_mask, d, d_pad, scale_d);
                        if (cub < my_heap[0].score) continue;
                    }
                    total_chunks_opened++;
                    const XenoXPv4BlockMeta *cm = xeno_xpv4_block_meta(idx->chunk_slab, idx->block_stride, c);
                    xeno_xpv4_eval_masked_l2_chunk(idx, cm->start, cm->len, q_pad, mask_u32, scale_f, scores);
                    total_vecs_eval += cm->len;
                    for (uint32_t j = 0; j < cm->len; j++) {
                        xeno_xpv4_heap_push(my_heap, &my_hn, k, scores[j], cm->start + j);
                    }
                }
            }
            if (my_hn >= k) {
                global_thr = my_heap[0].score;
                global_full = 1;
            }
        }

        float local_thr = global_thr;
        int local_full = global_full;
        float scores[XENO_XPV4_CHUNK];

        #pragma omp for schedule(dynamic, 16)
        for (int64_t p = 0; p < (int64_t)n_pages; p++) {
            uint32_t pu = (uint32_t)p;
            if ((visited[pu >> 6] >> (pu & 63u)) & 1ULL) continue;
            if (local_full && page_ub[pu] < local_thr) continue;

            float g_thr;
            #pragma omp atomic read
            g_thr = global_thr;
            if (g_thr > local_thr) { local_thr = g_thr; local_full = 1; }
            if (local_full && page_ub[pu] < local_thr) continue;

            total_pages_opened++;
            uint32_t c_start = pu * XENO_XPV4_CHUNKS_PER_PG;
            uint32_t c_end   = c_start + XENO_XPV4_CHUNKS_PER_PG;
            if (c_end > idx->n_chunks) c_end = idx->n_chunks;

            for (uint32_t c = c_start; c < c_end; c++) {
                float cub = xeno_xpv4_masked_l2_block_ub(
                    idx->chunk_slab, idx->block_stride, c,
                    q_pad, active_mask, d, d_pad, scale_d);
                if (local_full && cub < local_thr) continue;

                total_chunks_opened++;
                const XenoXPv4BlockMeta *cm = xeno_xpv4_block_meta(idx->chunk_slab, idx->block_stride, c);
                xeno_xpv4_eval_masked_l2_chunk(idx, cm->start, cm->len, q_pad, mask_u32, scale_f, scores);
                total_vecs_eval += cm->len;
                for (uint32_t j = 0; j < cm->len; j++) {
                    if (!local_full || scores[j] >= local_thr) {
                        xeno_xpv4_heap_push(my_heap, &my_hn, k, scores[j], cm->start + j);
                        if (my_hn >= k && my_heap[0].score > local_thr) {
                            local_thr = my_heap[0].score;
                            local_full = 1;
                        }
                    }
                }
            }

            if (local_full) {
                float cur_g;
                #pragma omp atomic read
                cur_g = global_thr;
                if (local_thr > cur_g) {
                    #pragma omp critical
                    {
                        if (local_thr > global_thr) {
                            #pragma omp atomic write
                            global_thr = local_thr;
                            global_full = 1;
                        }
                    }
                }
            }
        }
        t_hn[tid] = my_hn;
    }

    int out_n = 0;
    for (int t = 0; t < max_threads; t++) {
        const XenoXPv4Hit *th = t_heaps + (size_t)t * (size_t)k;
        for (int i = 0; i < t_hn[t]; i++) {
            xeno_xpv4_heap_push(out_hits, &out_n, k, th[i].score, th[i].idx);
        }
    }
    xeno_xpv4_sort_hits_desc(out_hits, out_n);

    if (stats) {
        stats->pages_total    = idx->n_pages;
        stats->pages_opened   = total_pages_opened;
        stats->chunks_total   = idx->n_chunks;
        stats->chunks_opened  = total_chunks_opened;
        stats->vecs_evaluated = total_vecs_eval;
    }

    xeno_xpv4_aligned_free(page_ub);
    free(visited);
    free(t_heaps);
    free(t_hn);
    return out_n;
}

#ifdef __cplusplus
}
#endif

#endif /* XENO_XPV4_H */
