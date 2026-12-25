#define XENO_BUILDING_DLL
#include "xeno_xpv4.h"
#include "../bf16/xeno_platform.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if (defined(__AVX2__) || defined(__AVX512F__)) && !defined(XENO_FORCE_SCALAR)
#include <immintrin.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

/* ============================================================================
 * Internal Layouts (64-byte aligned, L3-resident Super-Pages)
 * ============================================================================ */

typedef struct {
    int16_t q16[XPV4_MAX_DIM + 32]; /* Quantized query in [-32767, 32767], padded to 32 */
    float   q_s;                    /* Query quantization scale */
    float   eps_q1;                 /* eta * sum_d |Q[d] - q16[d]*q_s| */
    float   q_norm2;                /* ||Q||_2 */
    float   inv_sqrt_d;             /* 1/sqrt(D) or 1.0f */
    int     dim;
    int     d_pad;                  /* Multiple of 32 >= dim */
} xpv4_qquant_t;

struct xpv4_index {
    int dim;
    int d_pad;          /* Multiple of 32 >= dim (for AVX2) */
    int n_tokens;
    int n_chunks;
    int n_sp;
    int use_int4;
    int has_v;

    /* Tier-2 Super-Pages (n_sp entries, stride d_pad) */
    int8_t *sp_L;       /* [n_sp * d_pad] */
    int8_t *sp_U;       /* [n_sp * d_pad] */
    int8_t *sp_mu;      /* [n_sp * d_pad] */
    int8_t *sp_vmean;   /* [n_sp * d_pad] (NULL if !has_v) */
    float  *sp_sB;      /* [n_sp] */
    float  *sp_smu;     /* [n_sp] */
    float  *sp_RB;      /* [n_sp] */
    float  *sp_sv;      /* [n_sp] */

    /* Tier-1 Chunks (n_chunks entries, stride d_pad) */
    int8_t *ck_L;       /* [n_chunks * d_pad] */
    int8_t *ck_U;       /* [n_chunks * d_pad] */
    int8_t *ck_mu;      /* [n_chunks * d_pad] */
    int8_t *ck_vmean;   /* [n_chunks * d_pad] */
    float  *ck_sB;      /* [n_chunks] */
    float  *ck_smu;     /* [n_chunks] */
    float  *ck_RB;      /* [n_chunks] */
    float  *ck_sv;      /* [n_chunks] */

    /* Tier-0 Tokens:
     * INT8: K_q[n_tokens * d_pad], V_q[n_tokens * d_pad]
     * INT4: K_q[n_tokens * (d_pad/2)], V_q[n_tokens * (d_pad/2)] (2 signed nibbles/byte) */
    int8_t *K_q;
    int8_t *V_q;
    float  *K_sc;       /* [n_tokens] per-token K scale */
    float  *V_sc;       /* [n_tokens] per-token V scale */

    size_t  total_bytes;
};

static inline int clamp_i(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline int round_pad32(int d) {
    return (d + 31) & ~31;
}

/* ============================================================================
 * Silicon Primitives: 15-bit __dp4a Decomposition & Ordered Float Bijection
 * ============================================================================ */

XPV4_API int32_t xpv4_dp4a_15bit_dot(const int16_t *q15, const int8_t *k8, int dim) {
    int32_t acc_hi = 0;
    int32_t acc_lo = 0;
    for (int d = 0; d < dim; d++) {
        int32_t q = (int32_t)q15[d];
        /* Portable exact floor division by 128: q_hi in [-127, 127], q_lo in [0, 127] */
        int32_t q_hi = (q >= 0) ? (q >> 7) : -(((-q) + 127) >> 7);
        int32_t q_lo = q - (q_hi * 128);
        int32_t kv   = (int32_t)k8[d];
        acc_hi += q_hi * kv;
        acc_lo += q_lo * kv;
    }
    return (acc_hi * 128) + acc_lo;
}

XPV4_API uint32_t xpv4_float_to_ordered_u32(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, sizeof(u));
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

XPV4_API float xpv4_ordered_u32_to_float(uint32_t u) {
    uint32_t bits = (u & 0x80000000u) ? (u & 0x7FFFFFFFu) : ~u;
    float f = 0.0f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

/* ============================================================================
 * Query Quantization & AVX2/Scalar Dual Bound Evaluation (Theorems 1-3)
 * ============================================================================ */

static void quantize_query(const float *Q, int dim, int d_pad, int scale_inv_sqrt_d, xpv4_qquant_t *qq) {
    float max_abs = 0.0f;
    double norm2_sq = 0.0;
    for (int d = 0; d < dim; d++) {
        float a = fabsf(Q[d]);
        if (a > max_abs) max_abs = a;
        norm2_sq += (double)Q[d] * (double)Q[d];
    }
    qq->dim = dim;
    qq->d_pad = d_pad;
    qq->q_norm2 = (float)sqrt(norm2_sq);
    qq->inv_sqrt_d = scale_inv_sqrt_d ? (1.0f / sqrtf((float)dim)) : 1.0f;

    if (max_abs == 0.0f) {
        qq->q_s = 1.0f;
        qq->eps_q1 = 0.0f;
        memset(qq->q16, 0, (size_t)d_pad * sizeof(int16_t));
        return;
    }
    float qs = (max_abs / 32767.0f) * XPV4_ETA_CPU;
    double eps = 0.0;
    for (int d = 0; d < dim; d++) {
        int qv = clamp_i((int)lrintf(Q[d] / qs), -32767, 32767);
        qq->q16[d] = (int16_t)qv;
        eps += fabs((double)Q[d] - (double)qv * (double)qs);
    }
    for (int d = dim; d < d_pad; d++) {
        qq->q16[d] = 0;
    }
    qq->q_s = qs;
    qq->eps_q1 = (float)(eps * (double)XPV4_ETA_CPU);
}

static inline void eval_dual_ub_block(
    const xpv4_qquant_t *qq,
    const int8_t *L_q,
    const int8_t *U_q,
    const int8_t *mu_q,
    float s_B,
    float s_mu,
    float R_B,
    float *out_ub_box,
    float *out_ub_ball,
    float *out_mean_score)
{
    int32_t dot_box = 0;
    int32_t dot_mu  = 0;

#if defined(__AVX512F__) && defined(__AVX512BW__) && !defined(XENO_FORCE_SCALAR)
    __m512i vzero = _mm512_setzero_si512();
    __m512i acc_box = _mm512_setzero_si512();
    __m512i acc_mu  = _mm512_setzero_si512();
    for (int d = 0; d < qq->d_pad; d += 32) {
        __m512i q16 = _mm512_loadu_si512((const void *)(qq->q16 + d));
        __m256i l8  = _mm256_loadu_si256((const __m256i *)(L_q + d));
        __m256i u8  = _mm256_loadu_si256((const __m256i *)(U_q + d));
        __m256i m8  = _mm256_loadu_si256((const __m256i *)(mu_q + d));

        __m512i l16 = _mm512_cvtepi8_epi16(l8);
        __m512i u16 = _mm512_cvtepi8_epi16(u8);
        __m512i m16 = _mm512_cvtepi8_epi16(m8);

        __mmask32 neg_mask = _mm512_cmplt_epi16_mask(q16, vzero);
        __m512i b16        = _mm512_mask_blend_epi16(neg_mask, u16, l16);

#  ifdef __AVX512VNNI__
        acc_box = _mm512_dpwssd_epi32(acc_box, q16, b16);
        acc_mu  = _mm512_dpwssd_epi32(acc_mu,  q16, m16);
#  else
        acc_box = _mm512_add_epi32(acc_box, _mm512_madd_epi16(q16, b16));
        acc_mu  = _mm512_add_epi32(acc_mu,  _mm512_madd_epi16(q16, m16));
#  endif
    }
    dot_box = _mm512_reduce_add_epi32(acc_box);
    dot_mu  = _mm512_reduce_add_epi32(acc_mu);
#elif defined(__AVX2__) && !defined(XENO_FORCE_SCALAR)
    __m256i vzero = _mm256_setzero_si256();
    __m256i acc_box = _mm256_setzero_si256();
    __m256i acc_mu  = _mm256_setzero_si256();
    for (int d = 0; d < qq->d_pad; d += 16) {
        __m256i q16 = _mm256_loadu_si256((const __m256i *)(qq->q16 + d));
        __m128i l8  = _mm_loadu_si128((const __m128i *)(L_q + d));
        __m128i u8  = _mm_loadu_si128((const __m128i *)(U_q + d));
        __m128i m8  = _mm_loadu_si128((const __m128i *)(mu_q + d));

        __m256i l16 = _mm256_cvtepi8_epi16(l8);
        __m256i u16 = _mm256_cvtepi8_epi16(u8);
        __m256i m16 = _mm256_cvtepi8_epi16(m8);

        /* sign_mask = 0xFFFF where q16 < 0, else 0x0000 */
        __m256i neg_mask = _mm256_cmpgt_epi16(vzero, q16);
        __m256i b16      = _mm256_blendv_epi8(u16, l16, neg_mask);

        acc_box = _mm256_add_epi32(acc_box, _mm256_madd_epi16(q16, b16));
        acc_mu  = _mm256_add_epi32(acc_mu,  _mm256_madd_epi16(q16, m16));
    }
    /* Horizontal sum of 8 x int32 lanes */
    __m128i lo_b = _mm256_castsi256_si128(acc_box);
    __m128i hi_b = _mm256_extracti128_si256(acc_box, 1);
    __m128i sb   = _mm_add_epi32(lo_b, hi_b);
    sb = _mm_add_epi32(sb, _mm_shuffle_epi32(sb, _MM_SHUFFLE(1, 0, 3, 2)));
    sb = _mm_add_epi32(sb, _mm_shuffle_epi32(sb, _MM_SHUFFLE(2, 3, 0, 1)));
    dot_box = _mm_cvtsi128_si32(sb);

    __m128i lo_m = _mm256_castsi256_si128(acc_mu);
    __m128i hi_m = _mm256_extracti128_si256(acc_mu, 1);
    __m128i sm   = _mm_add_epi32(lo_m, hi_m);
    sm = _mm_add_epi32(sm, _mm_shuffle_epi32(sm, _MM_SHUFFLE(1, 0, 3, 2)));
    sm = _mm_add_epi32(sm, _mm_shuffle_epi32(sm, _MM_SHUFFLE(2, 3, 0, 1)));
    dot_mu = _mm_cvtsi128_si32(sm);
#else
    for (int d = 0; d < qq->dim; d++) {
        int32_t qv = (int32_t)qq->q16[d];
        int32_t bv = (qv >= 0) ? (int32_t)U_q[d] : (int32_t)L_q[d];
        dot_box += qv * bv;
        dot_mu  += qv * (int32_t)mu_q[d];
    }
#endif

    double inv_sd = (double)qq->inv_sqrt_d;
    double qs     = (double)qq->q_s;
    double eq1    = (double)qq->eps_q1;

    /* Outward-rounded guard factor on FP arithmetic itself (2 ULPs) */
    double box_raw  = ((double)dot_box * qs * (double)s_B + 127.0 * eq1 * (double)s_B) * inv_sd;
    double mean_raw = ((double)dot_mu  * qs * (double)s_mu) * inv_sd;
    double ball_raw = (mean_raw + (127.0 * eq1 * (double)s_mu + (double)qq->q_norm2 * (double)R_B) * inv_sd);

    /* Ensure strict outward float rounding via nextafterf */
    *out_ub_box     = nextafterf((float)box_raw, FLT_MAX);
    *out_ub_ball    = nextafterf((float)ball_raw, FLT_MAX);
    *out_mean_score = (float)mean_raw;
}

static inline float dot_q16_k8(const xpv4_qquant_t *qq, const int8_t *k8, float k_sc) {
    int32_t acc = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__) && !defined(XENO_FORCE_SCALAR)
    __m512i vacc = _mm512_setzero_si512();
    for (int d = 0; d < qq->d_pad; d += 32) {
        __m512i q16 = _mm512_loadu_si512((const void *)(qq->q16 + d));
        __m256i kv8 = _mm256_loadu_si256((const __m256i *)(k8 + d));
        __m512i k16 = _mm512_cvtepi8_epi16(kv8);
#  ifdef __AVX512VNNI__
        vacc = _mm512_dpwssd_epi32(vacc, q16, k16);
#  else
        vacc = _mm512_add_epi32(vacc, _mm512_madd_epi16(q16, k16));
#  endif
    }
    acc = _mm512_reduce_add_epi32(vacc);
#elif defined(__AVX2__) && !defined(XENO_FORCE_SCALAR)
    __m256i vacc = _mm256_setzero_si256();
    for (int d = 0; d < qq->d_pad; d += 16) {
        __m256i q16 = _mm256_loadu_si256((const __m256i *)(qq->q16 + d));
        __m128i kv8 = _mm_loadu_si128((const __m128i *)(k8 + d));
        __m256i k16 = _mm256_cvtepi8_epi16(kv8);
        vacc = _mm256_add_epi32(vacc, _mm256_madd_epi16(q16, k16));
    }
    __m128i lo = _mm256_castsi256_si128(vacc);
    __m128i hi = _mm256_extracti128_si256(vacc, 1);
    __m128i s  = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    acc = _mm_cvtsi128_si32(s);
#else
    for (int d = 0; d < qq->dim; d++) {
        acc += (int32_t)qq->q16[d] * (int32_t)k8[d];
    }
#endif
    return (float)((double)acc * (double)qq->q_s * (double)k_sc * (double)qq->inv_sqrt_d);
}

XPV4_API int32_t xpv4_dot_i16_i8(const int16_t *q16, const int8_t *k8, int dim) {
    if (!q16 || !k8 || dim <= 0) return 0;
    int32_t acc = 0;
    int d = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__) && !defined(XENO_FORCE_SCALAR)
    __m512i vacc = _mm512_setzero_si512();
    for (; d + 32 <= dim; d += 32) {
        __m512i qv = _mm512_loadu_si512((const void *)(q16 + d));
        __m256i kv8 = _mm256_loadu_si256((const __m256i *)(k8 + d));
        __m512i kv = _mm512_cvtepi8_epi16(kv8);
#  ifdef __AVX512VNNI__
        vacc = _mm512_dpwssd_epi32(vacc, qv, kv);
#  else
        vacc = _mm512_add_epi32(vacc, _mm512_madd_epi16(qv, kv));
#  endif
    }
    acc = _mm512_reduce_add_epi32(vacc);
#elif defined(__AVX2__) && !defined(XENO_FORCE_SCALAR)
    __m256i vacc = _mm256_setzero_si256();
    for (; d + 16 <= dim; d += 16) {
        __m256i qv = _mm256_loadu_si256((const __m256i *)(q16 + d));
        __m128i kv8 = _mm_loadu_si128((const __m128i *)(k8 + d));
        __m256i kv = _mm256_cvtepi8_epi16(kv8);
        vacc = _mm256_add_epi32(vacc, _mm256_madd_epi16(qv, kv));
    }
    __m128i lo = _mm256_castsi256_si128(vacc);
    __m128i hi = _mm256_extracti128_si256(vacc, 1);
    __m128i s  = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    acc = _mm_cvtsi128_si32(s);
#endif
    for (; d < dim; d++) {
        acc += (int32_t)q16[d] * (int32_t)k8[d];
    }
    return acc;
}

XPV4_API int32_t xpv4_box_dot_i16_i8(const int16_t *q16, const int8_t *L_q, const int8_t *U_q, int dim) {
    if (!q16 || !L_q || !U_q || dim <= 0) return 0;
    int32_t acc = 0;
    int d = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__) && !defined(XENO_FORCE_SCALAR)
    __m512i vzero = _mm512_setzero_si512();
    __m512i vacc = _mm512_setzero_si512();
    for (; d + 32 <= dim; d += 32) {
        __m512i qv = _mm512_loadu_si512((const void *)(q16 + d));
        __m256i l8 = _mm256_loadu_si256((const __m256i *)(L_q + d));
        __m256i u8 = _mm256_loadu_si256((const __m256i *)(U_q + d));
        __m512i l16 = _mm512_cvtepi8_epi16(l8);
        __m512i u16 = _mm512_cvtepi8_epi16(u8);
        __mmask32 neg_mask = _mm512_cmplt_epi16_mask(qv, vzero);
        __m512i b16 = _mm512_mask_blend_epi16(neg_mask, u16, l16);
#  ifdef __AVX512VNNI__
        vacc = _mm512_dpwssd_epi32(vacc, qv, b16);
#  else
        vacc = _mm512_add_epi32(vacc, _mm512_madd_epi16(qv, b16));
#  endif
    }
    acc = _mm512_reduce_add_epi32(vacc);
#elif defined(__AVX2__) && !defined(XENO_FORCE_SCALAR)
    __m256i vzero = _mm256_setzero_si256();
    __m256i vacc = _mm256_setzero_si256();
    for (; d + 16 <= dim; d += 16) {
        __m256i qv = _mm256_loadu_si256((const __m256i *)(q16 + d));
        __m128i l8 = _mm_loadu_si128((const __m128i *)(L_q + d));
        __m128i u8 = _mm_loadu_si128((const __m128i *)(U_q + d));
        __m256i l16 = _mm256_cvtepi8_epi16(l8);
        __m256i u16 = _mm256_cvtepi8_epi16(u8);
        __m256i neg_mask = _mm256_cmpgt_epi16(vzero, qv);
        __m256i b16 = _mm256_blendv_epi8(u16, l16, neg_mask);
        vacc = _mm256_add_epi32(vacc, _mm256_madd_epi16(qv, b16));
    }
    __m128i lo = _mm256_castsi256_si128(vacc);
    __m128i hi = _mm256_extracti128_si256(vacc, 1);
    __m128i s  = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    acc = _mm_cvtsi128_si32(s);
#endif
    for (; d < dim; d++) {
        int32_t qv = (int32_t)q16[d];
        int32_t bv = (qv >= 0) ? (int32_t)U_q[d] : (int32_t)L_q[d];
        acc += qv * bv;
    }
    return acc;
}

static inline float dot_q16_k4(const xpv4_qquant_t *qq, const int8_t *k4, float k_sc) {
    int32_t acc = 0;
    int half = qq->d_pad >> 1;
    for (int b = 0; b < half; b++) {
        uint8_t byte = (uint8_t)k4[b];
        int32_t lo = (int32_t)((int8_t)((uint8_t)(byte << 4)) >> 4);
        int32_t hi = (int32_t)((int8_t)byte >> 4);
        acc += (int32_t)qq->q16[2 * b]     * lo;
        acc += (int32_t)qq->q16[2 * b + 1] * hi;
    }
    return (float)((double)acc * (double)qq->q_s * (double)k_sc * (double)qq->inv_sqrt_d);
}

static inline float dot_f32_exact(const float *Q, const float *K, int dim, float inv_sqrt_d) {
    double acc = 0.0;
    for (int d = 0; d < dim; d++) {
        acc += (double)Q[d] * (double)K[d];
    }
    return (float)(acc * (double)inv_sqrt_d);
}

/* ============================================================================
 * Build 3-Tier Index (L3 Super-Pages, L2 Chunks, L0 INT8 / INT4)
 * ============================================================================ */

static void build_block_envelope(
    const float *K, const float *V,
    int t_start, int t_end, int dim, int d_pad,
    int8_t *L_out, int8_t *U_out, int8_t *mu_out, int8_t *vmean_out,
    float *sB_out, float *smu_out, float *RB_out, float *sv_out)
{
    float kmin[XPV4_MAX_DIM];
    float kmax[XPV4_MAX_DIM];
    double ksum[XPV4_MAX_DIM];
    double vsum[XPV4_MAX_DIM];

    int count = t_end - t_start;
    if (count <= 0) {
        memset(L_out, 0, (size_t)d_pad);
        memset(U_out, 0, (size_t)d_pad);
        memset(mu_out, 0, (size_t)d_pad);
        if (vmean_out) memset(vmean_out, 0, (size_t)d_pad);
        *sB_out = 1.0f; *smu_out = 1.0f; *RB_out = 0.0f;
        if (sv_out) *sv_out = 1.0f;
        return;
    }

    const float *k0 = K + (size_t)t_start * (size_t)dim;
    for (int d = 0; d < dim; d++) {
        kmin[d] = k0[d];
        kmax[d] = k0[d];
        ksum[d] = 0.0;
        vsum[d] = 0.0;
    }

    float max_abs_k = 0.0f;
    for (int t = t_start; t < t_end; t++) {
        const float *kt = K + (size_t)t * (size_t)dim;
        for (int d = 0; d < dim; d++) {
            float v = kt[d];
            if (v < kmin[d]) kmin[d] = v;
            if (v > kmax[d]) kmax[d] = v;
            float av = fabsf(v);
            if (av > max_abs_k) max_abs_k = av;
            ksum[d] += (double)v;
        }
        if (V) {
            const float *vt = V + (size_t)t * (size_t)dim;
            for (int d = 0; d < dim; d++) {
                vsum[d] += (double)vt[d];
            }
        }
    }

    /* Theorem 1: outward-rounded AABB */
    float s_B = (max_abs_k > 0.0f) ? ((max_abs_k / 127.0f) * XPV4_ETA_CPU) : 1.0f;
    *sB_out = s_B;
    for (int d = 0; d < dim; d++) {
        int lq = clamp_i((int)floorf(kmin[d] / s_B), -127, 127);
        int uq = clamp_i((int)ceilf(kmax[d] / s_B),  -127, 127);
        /* Extra 1-step safety check against float division rounding */
        while (lq > -127 && (double)lq * (double)s_B > (double)kmin[d]) lq--;
        while (uq <  127 && (double)uq * (double)s_B < (double)kmax[d]) uq++;
        L_out[d] = (int8_t)lq;
        U_out[d] = (int8_t)uq;
    }
    for (int d = dim; d < d_pad; d++) {
        L_out[d] = 0;
        U_out[d] = 0;
    }

    /* Theorem 2: centroid-quantized ball centered on mu_hat = mu_q * s_mu */
    float mu_f[XPV4_MAX_DIM];
    float max_abs_mu = 0.0f;
    double inv_c = 1.0 / (double)count;
    for (int d = 0; d < dim; d++) {
        mu_f[d] = (float)(ksum[d] * inv_c);
        float a = fabsf(mu_f[d]);
        if (a > max_abs_mu) max_abs_mu = a;
    }
    float s_mu = (max_abs_mu > 0.0f) ? ((max_abs_mu / 127.0f) * XPV4_ETA_CPU) : 1.0f;
    *smu_out = s_mu;
    float mu_hat[XPV4_MAX_DIM];
    for (int d = 0; d < dim; d++) {
        int mq = clamp_i((int)lrintf(mu_f[d] / s_mu), -127, 127);
        mu_out[d] = (int8_t)mq;
        mu_hat[d] = (float)((double)mq * (double)s_mu);
    }
    for (int d = dim; d < d_pad; d++) {
        mu_out[d] = 0;
    }

    double max_r2 = 0.0;
    for (int t = t_start; t < t_end; t++) {
        const float *kt = K + (size_t)t * (size_t)dim;
        double r2 = 0.0;
        for (int d = 0; d < dim; d++) {
            double diff = (double)kt[d] - (double)mu_hat[d];
            r2 += diff * diff;
        }
        if (r2 > max_r2) max_r2 = r2;
    }
    *RB_out = nextafterf((float)(sqrt(max_r2) * (double)XPV4_ETA_CPU), FLT_MAX);

    /* Mean value vector for L2/L3 fallback */
    if (V && vmean_out && sv_out) {
        float vm[XPV4_MAX_DIM];
        float max_v = 0.0f;
        for (int d = 0; d < dim; d++) {
            vm[d] = (float)(vsum[d] * inv_c);
            float a = fabsf(vm[d]);
            if (a > max_v) max_v = a;
        }
        float sv = (max_v > 0.0f) ? (max_v / 127.0f) : 1.0f;
        *sv_out = sv;
        for (int d = 0; d < dim; d++) {
            vmean_out[d] = (int8_t)clamp_i((int)lrintf(vm[d] / sv), -127, 127);
        }
        for (int d = dim; d < d_pad; d++) {
            vmean_out[d] = 0;
        }
    }
}

XPV4_API xpv4_index_t *xpv4_create(const float *K, const float *V, int n_tokens, int dim, int use_int4) {
    if (!K || n_tokens <= 0 || dim <= 0 || dim > XPV4_MAX_DIM) return NULL;

    xpv4_index_t *idx = (xpv4_index_t *)calloc(1, sizeof(xpv4_index_t));
    if (!idx) return NULL;

    int d_pad    = round_pad32(dim);
    int n_chunks = (n_tokens + XPV4_CHUNK_SIZE - 1) / XPV4_CHUNK_SIZE;
    int n_sp     = (n_tokens + XPV4_SUPERPAGE_SIZE - 1) / XPV4_SUPERPAGE_SIZE;
    int has_v    = (V != NULL) ? 1 : 0;

    idx->dim      = dim;
    idx->d_pad    = d_pad;
    idx->n_tokens = n_tokens;
    idx->n_chunks = n_chunks;
    idx->n_sp     = n_sp;
    idx->use_int4 = use_int4 ? 1 : 0;
    idx->has_v    = has_v;

    size_t sp_vec_bytes = (size_t)n_sp * (size_t)d_pad;
    size_t ck_vec_bytes = (size_t)n_chunks * (size_t)d_pad;
    size_t t0_stride    = use_int4 ? (size_t)(d_pad >> 1) : (size_t)d_pad;
    size_t t0_bytes     = (size_t)n_tokens * t0_stride;

    idx->sp_L   = (int8_t *)xeno_aligned_alloc(64, sp_vec_bytes);
    idx->sp_U   = (int8_t *)xeno_aligned_alloc(64, sp_vec_bytes);
    idx->sp_mu  = (int8_t *)xeno_aligned_alloc(64, sp_vec_bytes);
    idx->sp_sB  = (float  *)xeno_aligned_alloc(64, (size_t)n_sp * sizeof(float));
    idx->sp_smu = (float  *)xeno_aligned_alloc(64, (size_t)n_sp * sizeof(float));
    idx->sp_RB  = (float  *)xeno_aligned_alloc(64, (size_t)n_sp * sizeof(float));

    idx->ck_L   = (int8_t *)xeno_aligned_alloc(64, ck_vec_bytes);
    idx->ck_U   = (int8_t *)xeno_aligned_alloc(64, ck_vec_bytes);
    idx->ck_mu  = (int8_t *)xeno_aligned_alloc(64, ck_vec_bytes);
    idx->ck_sB  = (float  *)xeno_aligned_alloc(64, (size_t)n_chunks * sizeof(float));
    idx->ck_smu = (float  *)xeno_aligned_alloc(64, (size_t)n_chunks * sizeof(float));
    idx->ck_RB  = (float  *)xeno_aligned_alloc(64, (size_t)n_chunks * sizeof(float));

    idx->K_q    = (int8_t *)xeno_aligned_alloc(64, t0_bytes);
    idx->K_sc   = (float  *)xeno_aligned_alloc(64, (size_t)n_tokens * sizeof(float));

    size_t bytes = 3 * sp_vec_bytes + 3 * (size_t)n_sp * sizeof(float)
                 + 3 * ck_vec_bytes + 3 * (size_t)n_chunks * sizeof(float)
                 + t0_bytes + (size_t)n_tokens * sizeof(float);

    if (has_v) {
        idx->sp_vmean = (int8_t *)xeno_aligned_alloc(64, sp_vec_bytes);
        idx->sp_sv    = (float  *)xeno_aligned_alloc(64, (size_t)n_sp * sizeof(float));
        idx->ck_vmean = (int8_t *)xeno_aligned_alloc(64, ck_vec_bytes);
        idx->ck_sv    = (float  *)xeno_aligned_alloc(64, (size_t)n_chunks * sizeof(float));
        idx->V_q      = (int8_t *)xeno_aligned_alloc(64, t0_bytes);
        idx->V_sc     = (float  *)xeno_aligned_alloc(64, (size_t)n_tokens * sizeof(float));
        bytes += sp_vec_bytes + (size_t)n_sp * sizeof(float)
               + ck_vec_bytes + (size_t)n_chunks * sizeof(float)
               + t0_bytes + (size_t)n_tokens * sizeof(float);
    }
    idx->total_bytes = bytes;

    if (!idx->sp_L || !idx->sp_U || !idx->sp_mu || !idx->sp_sB || !idx->sp_smu || !idx->sp_RB ||
        !idx->ck_L || !idx->ck_U || !idx->ck_mu || !idx->ck_sB || !idx->ck_smu || !idx->ck_RB ||
        !idx->K_q  || !idx->K_sc ||
        (has_v && (!idx->sp_vmean || !idx->sp_sv || !idx->ck_vmean || !idx->ck_sv || !idx->V_q || !idx->V_sc))) {
        xpv4_destroy(idx);
        return NULL;
    }

    /* Build Tier-0 quantized tokens */
    #pragma omp parallel for schedule(static) if(n_tokens >= 4096)
    for (int t = 0; t < n_tokens; t++) {
        const float *kt = K + (size_t)t * (size_t)dim;
        float max_k = 0.0f;
        for (int d = 0; d < dim; d++) {
            float a = fabsf(kt[d]);
            if (a > max_k) max_k = a;
        }
        if (!use_int4) {
            float sk = (max_k > 0.0f) ? (max_k / 127.0f) : 1.0f;
            idx->K_sc[t] = sk;
            int8_t *dst = idx->K_q + (size_t)t * (size_t)d_pad;
            for (int d = 0; d < dim; d++) {
                dst[d] = (int8_t)clamp_i((int)lrintf(kt[d] / sk), -127, 127);
            }
            for (int d = dim; d < d_pad; d++) dst[d] = 0;
        } else {
            float sk = (max_k > 0.0f) ? (max_k / 7.0f) : 1.0f;
            idx->K_sc[t] = sk;
            int8_t *dst = idx->K_q + (size_t)t * (size_t)(d_pad >> 1);
            for (int d = 0; d < d_pad; d += 2) {
                int v0 = (d < dim)     ? clamp_i((int)lrintf(kt[d]     / sk), -7, 7) : 0;
                int v1 = (d + 1 < dim) ? clamp_i((int)lrintf(kt[d + 1] / sk), -7, 7) : 0;
                uint8_t packed = (uint8_t)(((uint8_t)(v0 & 0x0F)) | ((uint8_t)((v1 & 0x0F) << 4)));
                dst[d >> 1] = (int8_t)packed;
            }
        }

        if (has_v) {
            const float *vt = V + (size_t)t * (size_t)dim;
            float max_v = 0.0f;
            for (int d = 0; d < dim; d++) {
                float a = fabsf(vt[d]);
                if (a > max_v) max_v = a;
            }
            if (!use_int4) {
                float sv = (max_v > 0.0f) ? (max_v / 127.0f) : 1.0f;
                idx->V_sc[t] = sv;
                int8_t *dst = idx->V_q + (size_t)t * (size_t)d_pad;
                for (int d = 0; d < dim; d++) {
                    dst[d] = (int8_t)clamp_i((int)lrintf(vt[d] / sv), -127, 127);
                }
                for (int d = dim; d < d_pad; d++) dst[d] = 0;
            } else {
                float sv = (max_v > 0.0f) ? (max_v / 7.0f) : 1.0f;
                idx->V_sc[t] = sv;
                int8_t *dst = idx->V_q + (size_t)t * (size_t)(d_pad >> 1);
                for (int d = 0; d < d_pad; d += 2) {
                    int v0 = (d < dim)     ? clamp_i((int)lrintf(vt[d]     / sv), -7, 7) : 0;
                    int v1 = (d + 1 < dim) ? clamp_i((int)lrintf(vt[d + 1] / sv), -7, 7) : 0;
                    uint8_t packed = (uint8_t)(((uint8_t)(v0 & 0x0F)) | ((uint8_t)((v1 & 0x0F) << 4)));
                    dst[d >> 1] = (int8_t)packed;
                }
            }
        }
    }

    /* Build Tier-1 Chunks */
    #pragma omp parallel for schedule(static) if(n_chunks >= 256)
    for (int c = 0; c < n_chunks; c++) {
        int t0 = c * XPV4_CHUNK_SIZE;
        int t1 = t0 + XPV4_CHUNK_SIZE;
        if (t1 > n_tokens) t1 = n_tokens;
        size_t off = (size_t)c * (size_t)d_pad;
        build_block_envelope(
            K, V, t0, t1, dim, d_pad,
            idx->ck_L + off, idx->ck_U + off, idx->ck_mu + off,
            has_v ? (idx->ck_vmean + off) : NULL,
            &idx->ck_sB[c], &idx->ck_smu[c], &idx->ck_RB[c],
            has_v ? &idx->ck_sv[c] : NULL);
    }

    /* Build Tier-2 Super-Pages */
    #pragma omp parallel for schedule(static) if(n_sp >= 64)
    for (int p = 0; p < n_sp; p++) {
        int t0 = p * XPV4_SUPERPAGE_SIZE;
        int t1 = t0 + XPV4_SUPERPAGE_SIZE;
        if (t1 > n_tokens) t1 = n_tokens;
        size_t off = (size_t)p * (size_t)d_pad;
        build_block_envelope(
            K, V, t0, t1, dim, d_pad,
            idx->sp_L + off, idx->sp_U + off, idx->sp_mu + off,
            has_v ? (idx->sp_vmean + off) : NULL,
            &idx->sp_sB[p], &idx->sp_smu[p], &idx->sp_RB[p],
            has_v ? &idx->sp_sv[p] : NULL);
    }

    return idx;
}

XPV4_API xpv4_index_t *xpv4_init(const float *K, const float *V, int n_tokens, int use_int4) {
    return xpv4_create(K, V, n_tokens, 64, use_int4);
}

XPV4_API void xpv4_destroy(xpv4_index_t *idx) {
    if (!idx) return;
    xeno_aligned_free(idx->sp_L);
    xeno_aligned_free(idx->sp_U);
    xeno_aligned_free(idx->sp_mu);
    xeno_aligned_free(idx->sp_vmean);
    xeno_aligned_free(idx->sp_sB);
    xeno_aligned_free(idx->sp_smu);
    xeno_aligned_free(idx->sp_RB);
    xeno_aligned_free(idx->sp_sv);
    xeno_aligned_free(idx->ck_L);
    xeno_aligned_free(idx->ck_U);
    xeno_aligned_free(idx->ck_mu);
    xeno_aligned_free(idx->ck_vmean);
    xeno_aligned_free(idx->ck_sB);
    xeno_aligned_free(idx->ck_smu);
    xeno_aligned_free(idx->ck_RB);
    xeno_aligned_free(idx->ck_sv);
    xeno_aligned_free(idx->K_q);
    xeno_aligned_free(idx->V_q);
    xeno_aligned_free(idx->K_sc);
    xeno_aligned_free(idx->V_sc);
    free(idx);
}

XPV4_API int xpv4_dim(void) {
    return 64;
}

XPV4_API int xpv4_index_dim(const xpv4_index_t *idx) {
    return idx ? idx->dim : 0;
}

XPV4_API int xpv4_num_tokens(const xpv4_index_t *idx) {
    return idx ? idx->n_tokens : 0;
}

XPV4_API size_t xpv4_memory_bytes(const xpv4_index_t *idx) {
    return idx ? idx->total_bytes : 0u;
}

XPV4_API void xpv4_chunk_bounds(
    const xpv4_index_t *idx, int chunk_id, const float *Q, int scale_inv_sqrt_d,
    float *out_ub_box, float *out_ub_ball)
{
    if (!idx || !Q || chunk_id < 0 || chunk_id >= idx->n_chunks) return;
    xpv4_qquant_t qq;
    quantize_query(Q, idx->dim, idx->d_pad, scale_inv_sqrt_d, &qq);
    size_t off = (size_t)chunk_id * (size_t)idx->d_pad;
    float mean_s = 0.0f;
    eval_dual_ub_block(&qq,
        idx->ck_L + off, idx->ck_U + off, idx->ck_mu + off,
        idx->ck_sB[chunk_id], idx->ck_smu[chunk_id], idx->ck_RB[chunk_id],
        out_ub_box, out_ub_ball, &mean_s);
}

/* ============================================================================
 * 4-Level Hierarchical Pruning + 1-Pass Thermodynamic Oracle (Theorem 4)
 * ============================================================================ */

static inline float eval_token_score(
    const xpv4_index_t *idx, const xpv4_qquant_t *qq, const float *Q,
    const float *K_raw_opt, int t)
{
    if (K_raw_opt) {
        return dot_f32_exact(Q, K_raw_opt + (size_t)t * (size_t)idx->dim, idx->dim, qq->inv_sqrt_d);
    }
    if (!idx->use_int4) {
        return dot_q16_k8(qq, idx->K_q + (size_t)t * (size_t)idx->d_pad, idx->K_sc[t]);
    }
    return dot_q16_k4(qq, idx->K_q + (size_t)t * (size_t)(idx->d_pad >> 1), idx->K_sc[t]);
}

static inline void accum_token_v(
    const xpv4_index_t *idx, const float *V_raw_opt, int t, double w, double *v_acc)
{
    int dim = idx->dim;
    if (V_raw_opt) {
        const float *vt = V_raw_opt + (size_t)t * (size_t)dim;
        for (int d = 0; d < dim; d++) v_acc[d] += w * (double)vt[d];
        return;
    }
    if (!idx->has_v) return;
    double sv = (double)idx->V_sc[t] * w;
    if (!idx->use_int4) {
        const int8_t *vq = idx->V_q + (size_t)t * (size_t)idx->d_pad;
        for (int d = 0; d < dim; d++) v_acc[d] += sv * (double)vq[d];
    } else {
        const int8_t *vq = idx->V_q + (size_t)t * (size_t)(idx->d_pad >> 1);
        for (int d = 0; d < dim; d++) {
            uint8_t byte = (uint8_t)vq[d >> 1];
            int32_t nib = (d & 1) ? (int32_t)((int8_t)byte >> 4)
                                  : (int32_t)((int8_t)((uint8_t)(byte << 4)) >> 4);
            v_acc[d] += sv * (double)nib;
        }
    }
}

static inline void accum_mean_v(const int8_t *vmean, float sv, int dim, double w, double *v_acc) {
    double scale = w * (double)sv;
    for (int d = 0; d < dim; d++) {
        v_acc[d] += scale * (double)vmean[d];
    }
}

XPV4_API void xpv4_query_thermo(
    const xpv4_index_t *idx,
    const float *Q,
    float beta,
    int scale_inv_sqrt_d,
    float delta_cut,
    const float *K_raw_opt,
    const float *V_raw_opt,
    float *out_v,
    xpv4_thermo_t *out_thermo)
{
    if (!idx || !Q) return;
    if (beta <= 0.0f) beta = 1.0f;

    xpv4_qquant_t qq;
    quantize_query(Q, idx->dim, idx->d_pad, scale_inv_sqrt_d, &qq);

    int n_sp = idx->n_sp;
    float *sp_ub   = (float *)malloc((size_t)n_sp * sizeof(float));
    float *sp_mean = (float *)malloc((size_t)n_sp * sizeof(float));
    if (!sp_ub || !sp_mean) {
        free(sp_ub); free(sp_mean);
        return;
    }

    /* Phase 1: L3 Super-Page dual bound scan */
    #pragma omp parallel for schedule(static) if(n_sp >= 1024)
    for (int p = 0; p < n_sp; p++) {
        size_t off = (size_t)p * (size_t)idx->d_pad;
        float ub_box = 0.0f, ub_ball = 0.0f, mscore = 0.0f;
        eval_dual_ub_block(&qq,
            idx->sp_L + off, idx->sp_U + off, idx->sp_mu + off,
            idx->sp_sB[p], idx->sp_smu[p], idx->sp_RB[p],
            &ub_box, &ub_ball, &mscore);
        sp_ub[p]   = (ub_box < ub_ball) ? ub_box : ub_ball;
        sp_mean[p] = mscore;
    }

    /* Find Top-8 Super-Pages by UB(p) for Phase-2 warmstart */
    int top_k = n_sp < 8 ? n_sp : 8;
    int top_sp[8];
    float top_val[8];
    for (int i = 0; i < top_k; i++) { top_sp[i] = -1; top_val[i] = -FLT_MAX; }
    for (int p = 0; p < n_sp; p++) {
        float u = sp_ub[p];
        if (u > top_val[top_k - 1]) {
            int pos = top_k - 1;
            while (pos > 0 && u > top_val[pos - 1]) {
                top_val[pos] = top_val[pos - 1];
                top_sp[pos]  = top_sp[pos - 1];
                pos--;
            }
            top_val[pos] = u;
            top_sp[pos]  = p;
        }
    }

    /* Phase 2: Probe Top-8 Super-Pages (strictly best chunk inside each top SP first)
     * to discover global m_best rapidly without opening unnecessary chunks. */
    float m_best = -FLT_MAX;
    int best_tok = 0;
    for (int i = 0; i < top_k; i++) {
        int p = top_sp[i];
        if (p < 0) continue;
        int c0 = p * XPV4_CHUNKS_PER_SP;
        int c1 = c0 + XPV4_CHUNKS_PER_SP;
        if (c1 > idx->n_chunks) c1 = idx->n_chunks;
        /* Pick the single best chunk in this super-page by UB(g) */
        int best_c = c0;
        float best_cu = -FLT_MAX;
        for (int c = c0; c < c1; c++) {
            size_t off = (size_t)c * (size_t)idx->d_pad;
            float ubox = 0.0f, uball = 0.0f, ms = 0.0f;
            eval_dual_ub_block(&qq,
                idx->ck_L + off, idx->ck_U + off, idx->ck_mu + off,
                idx->ck_sB[c], idx->ck_smu[c], idx->ck_RB[c],
                &ubox, &uball, &ms);
            float cu = ubox < uball ? ubox : uball;
            if (cu > best_cu) { best_cu = cu; best_c = c; }
        }
        int t0 = best_c * XPV4_CHUNK_SIZE;
        int t1 = t0 + XPV4_CHUNK_SIZE;
        if (t1 > idx->n_tokens) t1 = idx->n_tokens;
        for (int t = t0; t < t1; t++) {
            float sc = beta * eval_token_score(idx, &qq, Q, K_raw_opt, t);
            if (sc > m_best) { m_best = sc; best_tok = t; }
        }
    }

    /* Phase 3: Single-pass 4-level hierarchical traversal */
    double gm = (double)m_best;
    double gl = 0.0;
    double e_acc = 0.0;
    double v_acc[XPV4_MAX_DIM];
    int want_v = (out_v != NULL && (idx->has_v || V_raw_opt != NULL));
    if (want_v) {
        for (int d = 0; d < idx->dim; d++) v_acc[d] = 0.0;
    }

    int chunks_opened = 0;
    int sp_opened = 0;
    int sp_skipped = 0;
    float l3_thresh = (delta_cut > 0.0f) ? (delta_cut + 7.0f) : 0.0f;

    for (int p = 0; p < n_sp; p++) {
        float ub_p = beta * sp_ub[p];
        int t_start_p = p * XPV4_SUPERPAGE_SIZE;
        int t_end_p   = t_start_p + XPV4_SUPERPAGE_SIZE;
        if (t_end_p > idx->n_tokens) t_end_p = idx->n_tokens;
        int cnt_p = t_end_p - t_start_p;

        /* Level 0: Zero-Skip (256 * exp(-21) = 1.94e-7) */
        if (ub_p < (float)gm - 21.0f) {
            sp_skipped++;
            continue;
        }
        /* Level 1: L3 Super-Page Fallback */
        if (delta_cut > 0.0f && ub_p < (float)gm - l3_thresh) {
            double sbar = (double)beta * (double)sp_mean[p];
            if (sbar > gm) {
                double r = exp(gm - sbar);
                gl *= r; e_acc *= r;
                if (want_v) for (int d = 0; d < idx->dim; d++) v_acc[d] *= r;
                gm = sbar;
            }
            double w = (double)cnt_p * exp(sbar - gm);
            gl += w;
            e_acc += w * (-sbar / (double)beta);
            if (want_v && idx->sp_vmean) {
                accum_mean_v(idx->sp_vmean + (size_t)p * (size_t)idx->d_pad, idx->sp_sv[p], idx->dim, w, v_acc);
            }
            continue;
        }

        sp_opened++;
        int c0 = p * XPV4_CHUNKS_PER_SP;
        int c1 = c0 + XPV4_CHUNKS_PER_SP;
        if (c1 > idx->n_chunks) c1 = idx->n_chunks;

        for (int c = c0; c < c1; c++) {
            size_t off = (size_t)c * (size_t)idx->d_pad;
            float ubox = 0.0f, uball = 0.0f, mscore = 0.0f;
            eval_dual_ub_block(&qq,
                idx->ck_L + off, idx->ck_U + off, idx->ck_mu + off,
                idx->ck_sB[c], idx->ck_smu[c], idx->ck_RB[c],
                &ubox, &uball, &mscore);
            float ub_c = beta * ((ubox < uball) ? ubox : uball);

            int t0 = c * XPV4_CHUNK_SIZE;
            int t1 = t0 + XPV4_CHUNK_SIZE;
            if (t1 > idx->n_tokens) t1 = idx->n_tokens;
            int cnt_c = t1 - t0;

            if (ub_c < (float)gm - 21.0f) {
                continue;
            }
            /* Level 2: L2 Chunk Fallback */
            if (delta_cut > 0.0f && ub_c < (float)gm - delta_cut) {
                double sbar = (double)beta * (double)mscore;
                if (sbar > gm) {
                    double r = exp(gm - sbar);
                    gl *= r; e_acc *= r;
                    if (want_v) for (int d = 0; d < idx->dim; d++) v_acc[d] *= r;
                    gm = sbar;
                }
                double w = (double)cnt_c * exp(sbar - gm);
                gl += w;
                e_acc += w * (-sbar / (double)beta);
                if (want_v && idx->ck_vmean) {
                    accum_mean_v(idx->ck_vmean + off, idx->ck_sv[c], idx->dim, w, v_acc);
                }
                continue;
            }
            if (delta_cut <= 0.0f && ub_c < (float)m_best) {
                continue;
            }

            /* Level 3: Exact L0 Token Evaluation */
            chunks_opened++;
            for (int t = t0; t < t1; t++) {
                float sc = beta * eval_token_score(idx, &qq, Q, K_raw_opt, t);
                if (sc > m_best) {
                    m_best = sc;
                    best_tok = t;
                }
                double sd = (double)sc;
                if (sd > gm) {
                    double r = exp(gm - sd);
                    gl *= r; e_acc *= r;
                    if (want_v) for (int d = 0; d < idx->dim; d++) v_acc[d] *= r;
                    gm = sd;
                }
                double w = exp(sd - gm);
                gl += w;
                e_acc += w * (-sd / (double)beta);
                if (want_v) {
                    accum_token_v(idx, V_raw_opt, t, w, v_acc);
                }
            }
        }
    }

    if (want_v && gl > 0.0) {
        double inv_gl = 1.0 / gl;
        for (int d = 0; d < idx->dim; d++) {
            out_v[d] = (float)(v_acc[d] * inv_gl);
        }
    } else if (out_v) {
        memset(out_v, 0, (size_t)idx->dim * sizeof(float));
    }

    if (out_thermo) {
        double log_z = (gl > 0.0) ? (gm + log(gl)) : gm;
        double F     = -log_z / (double)beta;
        double E_bar = (gl > 0.0) ? (e_acc / gl) : (-gm / (double)beta);
        double S     = (double)beta * (E_bar - F);
        if (S < 0.0 && S > -1e-9) S = 0.0;

        out_thermo->argmax             = best_tok;
        out_thermo->max_score          = m_best;
        out_thermo->log_z              = log_z;
        out_thermo->free_energy        = F;
        out_thermo->mean_energy        = E_bar;
        out_thermo->entropy            = S;
        out_thermo->chunks_opened      = chunks_opened;
        out_thermo->superpages_opened  = sp_opened;
        out_thermo->superpages_skipped = sp_skipped;
    }

    free(sp_ub);
    free(sp_mean);
}

XPV4_API void xpv4_query(
    const xpv4_index_t *idx, const float *Q, float beta,
    float *out_v, float *out_max, int *out_argmax, int *out_chunks_opened)
{
    xpv4_thermo_t th;
    memset(&th, 0, sizeof(th));
    xpv4_query_thermo(idx, Q, beta, 1, 5.0f, NULL, NULL, out_v, &th);
    if (out_max)           *out_max           = th.max_score;
    if (out_argmax)        *out_argmax        = th.argmax;
    if (out_chunks_opened) *out_chunks_opened = th.chunks_opened;
}

XPV4_API void xpv4_argmax_exact(
    const xpv4_index_t *idx, const float *Q, int scale_inv_sqrt_d,
    float score_floor, const float *K_raw_opt,
    int *out_argmax, float *out_max, int *out_chunks_opened)
{
    if (!idx || !Q) return;
    xpv4_qquant_t qq;
    quantize_query(Q, idx->dim, idx->d_pad, scale_inv_sqrt_d, &qq);

    int n_sp = idx->n_sp;
    float *sp_ub = (float *)malloc((size_t)n_sp * sizeof(float));
    if (!sp_ub) return;

    for (int p = 0; p < n_sp; p++) {
        size_t off = (size_t)p * (size_t)idx->d_pad;
        float ubox = 0.0f, uball = 0.0f, ms = 0.0f;
        eval_dual_ub_block(&qq,
            idx->sp_L + off, idx->sp_U + off, idx->sp_mu + off,
            idx->sp_sB[p], idx->sp_smu[p], idx->sp_RB[p],
            &ubox, &uball, &ms);
        sp_ub[p] = (ubox < uball) ? ubox : uball;
    }

    /* Warmstart: probe the best super-page's best chunk first */
    int best_p = 0;
    float best_pu = -FLT_MAX;
    for (int p = 0; p < n_sp; p++) {
        if (sp_ub[p] > best_pu) { best_pu = sp_ub[p]; best_p = p; }
    }

    float best_sc = score_floor;
    int best_tok  = -1;
    int chunks_opened = 0;

    if (best_pu >= best_sc) {
        int c0 = best_p * XPV4_CHUNKS_PER_SP;
        int c1 = c0 + XPV4_CHUNKS_PER_SP;
        if (c1 > idx->n_chunks) c1 = idx->n_chunks;
        int bc = c0;
        float bcu = -FLT_MAX;
        for (int c = c0; c < c1; c++) {
            size_t off = (size_t)c * (size_t)idx->d_pad;
            float ubox = 0.0f, uball = 0.0f, ms = 0.0f;
            eval_dual_ub_block(&qq,
                idx->ck_L + off, idx->ck_U + off, idx->ck_mu + off,
                idx->ck_sB[c], idx->ck_smu[c], idx->ck_RB[c],
                &ubox, &uball, &ms);
            float cu = ubox < uball ? ubox : uball;
            if (cu > bcu) { bcu = cu; bc = c; }
        }
        int t0 = bc * XPV4_CHUNK_SIZE;
        int t1 = t0 + XPV4_CHUNK_SIZE;
        if (t1 > idx->n_tokens) t1 = idx->n_tokens;
        chunks_opened++;
        for (int t = t0; t < t1; t++) {
            float sc = eval_token_score(idx, &qq, Q, K_raw_opt, t);
            if (sc > best_sc || best_tok < 0) {
                if (sc > best_sc) { best_sc = sc; best_tok = t; }
            }
        }
    }

    /* Exact Branch-and-Bound pass over all Super-Pages */
    for (int p = 0; p < n_sp; p++) {
        if (sp_ub[p] < best_sc) continue;
        int c0 = p * XPV4_CHUNKS_PER_SP;
        int c1 = c0 + XPV4_CHUNKS_PER_SP;
        if (c1 > idx->n_chunks) c1 = idx->n_chunks;
        for (int c = c0; c < c1; c++) {
            size_t off = (size_t)c * (size_t)idx->d_pad;
            float ubox = 0.0f, uball = 0.0f, ms = 0.0f;
            eval_dual_ub_block(&qq,
                idx->ck_L + off, idx->ck_U + off, idx->ck_mu + off,
                idx->ck_sB[c], idx->ck_smu[c], idx->ck_RB[c],
                &ubox, &uball, &ms);
            float cu = ubox < uball ? ubox : uball;
            if (cu < best_sc) continue;
            chunks_opened++;
            int t0 = c * XPV4_CHUNK_SIZE;
            int t1 = t0 + XPV4_CHUNK_SIZE;
            if (t1 > idx->n_tokens) t1 = idx->n_tokens;
            for (int t = t0; t < t1; t++) {
                float sc = eval_token_score(idx, &qq, Q, K_raw_opt, t);
                if (sc > best_sc) {
                    best_sc = sc;
                    best_tok = t;
                }
            }
        }
    }

    free(sp_ub);
    if (out_argmax)        *out_argmax        = best_tok;
    if (out_max)           *out_max           = best_sc;
    if (out_chunks_opened) *out_chunks_opened = chunks_opened;
}

XPV4_API void xpv4_query_batch_thermo(
    const xpv4_index_t *idx, const float *Q_batch, int B, float beta,
    int scale_inv_sqrt_d, float delta_cut,
    const float *K_raw_opt, const float *V_raw_opt,
    float *out_v_batch, xpv4_thermo_t *out_thermo_batch)
{
    if (!idx || !Q_batch || B <= 0) return;
    #pragma omp parallel for schedule(dynamic, 1) if(B >= 2)
    for (int b = 0; b < B; b++) {
        xpv4_query_thermo(
            idx,
            Q_batch + (size_t)b * (size_t)idx->dim,
            beta, scale_inv_sqrt_d, delta_cut,
            K_raw_opt, V_raw_opt,
            out_v_batch ? (out_v_batch + (size_t)b * (size_t)idx->dim) : NULL,
            out_thermo_batch ? &out_thermo_batch[b] : NULL);
    }
}

XPV4_API void xpv4_query_batch(
    const xpv4_index_t *idx, int B, const float *Q_batch, float beta,
    float *out_v_batch, float *out_max_batch, int *out_argmax_batch, int *out_chunks_opened_batch)
{
    if (!idx || !Q_batch || B <= 0) return;
    #pragma omp parallel for schedule(dynamic, 1) if(B >= 2)
    for (int b = 0; b < B; b++) {
        xpv4_thermo_t th;
        memset(&th, 0, sizeof(th));
        xpv4_query_thermo(
            idx,
            Q_batch + (size_t)b * (size_t)idx->dim,
            beta, 1, 5.0f, NULL, NULL,
            out_v_batch ? (out_v_batch + (size_t)b * (size_t)idx->dim) : NULL,
            &th);
        if (out_max_batch)           out_max_batch[b]           = th.max_score;
        if (out_argmax_batch)        out_argmax_batch[b]        = th.argmax;
        if (out_chunks_opened_batch) out_chunks_opened_batch[b] = th.chunks_opened;
    }
}

/* ============================================================================
 * Part III — Algebraic Liftings & Solvers
 * ============================================================================ */

XPV4_API void xpv4_veronese_key(float x, float y, float z, float out10[10]) {
    out10[0] = x;
    out10[1] = y;
    out10[2] = z;
    out10[3] = x * x;
    out10[4] = y * y;
    out10[5] = z * z;
    out10[6] = x * y;
    out10[7] = x * z;
    out10[8] = y * z;
    out10[9] = x * x + y * y + z * z;
}

XPV4_API void xpv4_veronese_query(
    const float o[3], const float d_unit[3], float beta, float gamma, float out10[10])
{
    float od = o[0] * d_unit[0] + o[1] * d_unit[1] + o[2] * d_unit[2];
    float op0 = o[0] - od * d_unit[0];
    float op1 = o[1] - od * d_unit[1];
    float op2 = o[2] - od * d_unit[2];

    out10[0] = 2.0f * beta * op0 - gamma * d_unit[0];
    out10[1] = 2.0f * beta * op1 - gamma * d_unit[1];
    out10[2] = 2.0f * beta * op2 - gamma * d_unit[2];
    out10[3] = beta * d_unit[0] * d_unit[0];
    out10[4] = beta * d_unit[1] * d_unit[1];
    out10[5] = beta * d_unit[2] * d_unit[2];
    out10[6] = 2.0f * beta * d_unit[0] * d_unit[1];
    out10[7] = 2.0f * beta * d_unit[0] * d_unit[2];
    out10[8] = 2.0f * beta * d_unit[1] * d_unit[2];
    out10[9] = -beta;
}

XPV4_API void xpv4_fgt_lift_keys(const float *X, int n, int d_in, float *K_lift_out) {
    int d_out = d_in + 1;
    for (int t = 0; t < n; t++) {
        const float *xt = X + (size_t)t * (size_t)d_in;
        float *kt       = K_lift_out + (size_t)t * (size_t)d_out;
        double n2 = 0.0;
        for (int d = 0; d < d_in; d++) {
            kt[d] = xt[d];
            n2 += (double)xt[d] * (double)xt[d];
        }
        kt[d_in] = (float)(-0.5 * n2);
    }
}

XPV4_API double xpv4_fgt_query_logkde(
    const xpv4_index_t *idx, const float *K_lift_raw, const float *q, int d_in,
    float beta, float delta_cut, int *out_chunks_opened)
{
    int D = d_in + 1;
    float Q_lift[XPV4_MAX_DIM];
    double qn2 = 0.0;
    for (int d = 0; d < d_in; d++) {
        Q_lift[d] = q[d];
        qn2 += (double)q[d] * (double)q[d];
    }
    Q_lift[d_in] = 1.0f;
    (void)D;

    xpv4_thermo_t th;
    memset(&th, 0, sizeof(th));
    /* scale_inv_sqrt_d=0: score = beta * (<q, x_t> - 0.5*||x_t||^2) */
    xpv4_query_thermo(idx, Q_lift, beta, 0, delta_cut, K_lift_raw, NULL, NULL, &th);
    if (out_chunks_opened) *out_chunks_opened = th.chunks_opened;
    return th.log_z - 0.5 * (double)beta * qn2;
}

/* 3.1 XENO-SORT: 20 Rademacher hyperplanes -> Gray code -> 2-pass 10-bit Radix Sort */
XPV4_API void xpv4_simhash_gray_sort(
    const float *K, int n, int dim, uint32_t seed, int *perm_out)
{
    if (!K || !perm_out || n <= 0 || dim <= 0) return;

    int8_t planes[20][XPV4_MAX_DIM];
    uint32_t s = seed ? seed : 0xDEADBEEFu;
    for (int b = 0; b < 20; b++) {
        for (int d = 0; d < dim; d++) {
            s = s * 1664525u + 1013904223u;
            planes[b][d] = (s & 0x80000000u) ? (int8_t)1 : (int8_t)-1;
        }
    }

    uint32_t *codes = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    int      *tmp_p = (int      *)malloc((size_t)n * sizeof(int));
    uint32_t *tmp_c = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    if (!codes || !tmp_p || !tmp_c) {
        free(codes); free(tmp_p); free(tmp_c);
        return;
    }

    for (int t = 0; t < n; t++) {
        const float *kt = K + (size_t)t * (size_t)dim;
        uint32_t c = 0;
        for (int b = 0; b < 20; b++) {
            float dot = 0.0f;
            for (int d = 0; d < dim; d++) dot += kt[d] * (float)planes[b][d];
            if (dot >= 0.0f) c |= (1u << b);
        }
        /* Gray code conversion */
        codes[t]    = c ^ (c >> 1);
        perm_out[t] = t;
    }

    /* 2-pass 10-bit Radix Sort O(N) */
    uint32_t cnt[1024];
    /* Pass 0: bits [0..9] */
    memset(cnt, 0, sizeof(cnt));
    for (int i = 0; i < n; i++) cnt[codes[i] & 1023u]++;
    uint32_t sum = 0;
    for (int b = 0; b < 1024; b++) { uint32_t v = cnt[b]; cnt[b] = sum; sum += v; }
    for (int i = 0; i < n; i++) {
        uint32_t k = codes[i] & 1023u;
        uint32_t dst = cnt[k]++;
        tmp_c[dst] = codes[i];
        tmp_p[dst] = perm_out[i];
    }
    /* Pass 1: bits [10..19] */
    memset(cnt, 0, sizeof(cnt));
    for (int i = 0; i < n; i++) cnt[(tmp_c[i] >> 10) & 1023u]++;
    sum = 0;
    for (int b = 0; b < 1024; b++) { uint32_t v = cnt[b]; cnt[b] = sum; sum += v; }
    for (int i = 0; i < n; i++) {
        uint32_t k = (tmp_c[i] >> 10) & 1023u;
        uint32_t dst = cnt[k]++;
        perm_out[dst] = tmp_p[i];
    }

    free(codes);
    free(tmp_p);
    free(tmp_c);
}

/* 3.2 Exact Meet-in-the-Middle QUBO Solver (n_in <= 20, n_out <= 12) */
typedef struct {
    int    o;
    double lb;
    double e_out;
} qubo_outer_t;

static int cmp_qubo_outer(const void *a, const void *b) {
    double da = ((const qubo_outer_t *)a)->lb;
    double db = ((const qubo_outer_t *)b)->lb;
    return (da < db) ? -1 : (da > db ? 1 : 0);
}

XPV4_API int xpv4_qubo_solve(
    int n_in, int n_out, const float *h,
    int n_edges, const int *edge_u, const int *edge_v, const float *edge_J,
    xpv4_qubo_result_t *out_res)
{
    if (!h || !out_res || n_in < 1 || n_in > 20 || n_out < 0 || n_out > 12) return -1;

    /* Partition edges into in-in, cross, out-out */
    int in_u[64], in_v[64];
    float in_J[64];
    int n_in_edges = 0;

    int cross_i[256], cross_a[256];
    float cross_J[256];
    int n_cross = 0;

    int out_u[256], out_v[256];
    float out_J[256];
    int n_out_edges = 0;

    for (int e = 0; e < n_edges; e++) {
        int u = edge_u[e], v = edge_v[e];
        if (u == v) continue;
        if (u < n_in && v < n_in) {
            if (n_in_edges >= 64 - n_in) return -2;
            in_u[n_in_edges] = u;
            in_v[n_in_edges] = v;
            in_J[n_in_edges] = edge_J[e];
            n_in_edges++;
        } else if (u >= n_in && v >= n_in) {
            if (n_out_edges < 256) {
                out_u[n_out_edges] = u - n_in;
                out_v[n_out_edges] = v - n_in;
                out_J[n_out_edges] = edge_J[e];
                n_out_edges++;
            }
        } else {
            int ii = (u < n_in) ? u : v;
            int aa = (u < n_in) ? (v - n_in) : (u - n_in);
            if (n_cross < 256) {
                cross_i[n_cross] = ii;
                cross_a[n_cross] = aa;
                cross_J[n_cross] = edge_J[e];
                n_cross++;
            }
        }
    }

    int dim = n_in + n_in_edges;
    if (dim > 64) return -2;
    int n_states_in  = 1 << n_in;
    int n_states_out = 1 << n_out;

    /* Build inner feature matrix K_in [2^n_in x dim] with entries in {-1, +1} */
    float *K_in = (float *)malloc((size_t)n_states_in * (size_t)dim * sizeof(float));
    if (!K_in) return -3;

    #pragma omp parallel for schedule(static) if(n_states_in >= 4096)
    for (int st = 0; st < n_states_in; st++) {
        float *row = K_in + (size_t)st * (size_t)dim;
        for (int i = 0; i < n_in; i++) {
            row[i] = ((st >> i) & 1) ? 1.0f : -1.0f;
        }
        for (int e = 0; e < n_in_edges; e++) {
            row[n_in + e] = row[in_u[e]] * row[in_v[e]];
        }
    }

    xpv4_index_t *idx = xpv4_create(K_in, NULL, n_states_in, dim, 0);
    if (!idx) { free(K_in); return -4; }

    /* Compute outer lower bounds E_out(o) - ||Q(o)||_1 and sort ascending */
    qubo_outer_t *outers = (qubo_outer_t *)malloc((size_t)n_states_out * sizeof(qubo_outer_t));
    if (!outers) { xpv4_destroy(idx); free(K_in); return -5; }

    double in_edge_l1 = 0.0;
    for (int e = 0; e < n_in_edges; e++) in_edge_l1 += fabs((double)in_J[e]);

    for (int o = 0; o < n_states_out; o++) {
        double eo = 0.0;
        for (int a = 0; a < n_out; a++) {
            double sa = ((o >> a) & 1) ? 1.0 : -1.0;
            eo += (double)h[n_in + a] * sa;
        }
        for (int e = 0; e < n_out_edges; e++) {
            double su = ((o >> out_u[e]) & 1) ? 1.0 : -1.0;
            double sv = ((o >> out_v[e]) & 1) ? 1.0 : -1.0;
            eo += (double)out_J[e] * su * sv;
        }
        double h_eff[20];
        for (int i = 0; i < n_in; i++) h_eff[i] = (double)h[i];
        for (int e = 0; e < n_cross; e++) {
            double sa = ((o >> cross_a[e]) & 1) ? 1.0 : -1.0;
            h_eff[cross_i[e]] += (double)cross_J[e] * sa;
        }
        double q_l1 = in_edge_l1;
        for (int i = 0; i < n_in; i++) q_l1 += fabs(h_eff[i]);

        outers[o].o     = o;
        outers[o].e_out = eo;
        outers[o].lb    = eo - q_l1;
    }
    qsort(outers, (size_t)n_states_out, sizeof(qubo_outer_t), cmp_qubo_outer);

    double best_E = 1e300;
    uint64_t best_mask = 0;
    int64_t total_chunks = 0;
    int64_t outer_pruned = 0;

    for (int oi = 0; oi < n_states_out; oi++) {
        /* Global exact cut: remaining outer states have lb >= best_E */
        if (outers[oi].lb >= best_E - 1e-6) {
            outer_pruned += (int64_t)(n_states_out - oi);
            break;
        }
        int o = outers[oi].o;
        double eo = outers[oi].e_out;

        float Q[64];
        for (int i = 0; i < n_in; i++) Q[i] = -h[i];
        for (int e = 0; e < n_cross; e++) {
            float sa = ((o >> cross_a[e]) & 1) ? 1.0f : -1.0f;
            Q[cross_i[e]] -= cross_J[e] * sa;
        }
        for (int e = 0; e < n_in_edges; e++) Q[n_in + e] = -in_J[e];

        /* We need <Q, K_in> > eo - best_E to beat best_E */
        float floor_sc = (best_E < 1e200) ? (float)(eo - best_E) - 1e-4f : -FLT_MAX;
        int arg_in = -1;
        float max_dot = -FLT_MAX;
        int ck = 0;
        xpv4_argmax_exact(idx, Q, 0, floor_sc, K_in, &arg_in, &max_dot, &ck);
        total_chunks += ck;

        if (arg_in >= 0) {
            /* Recompute exact energy in FP64 */
            double e_exact = eo;
            const float *row = K_in + (size_t)arg_in * (size_t)dim;
            for (int d = 0; d < dim; d++) e_exact -= (double)Q[d] * (double)row[d];
            if (e_exact < best_E) {
                best_E = e_exact;
                best_mask = ((uint64_t)o << n_in) | (uint64_t)arg_in;
            }
        }
    }

    out_res->best_energy     = best_E;
    out_res->best_spins_mask = best_mask;
    out_res->chunks_opened   = total_chunks;
    out_res->outer_pruned    = outer_pruned;

    free(outers);
    xpv4_destroy(idx);
    free(K_in);
    return 0;
}

/* 3.3 Dinkelbach Fractional Retrieval: XENO-ROCS (Continuous 3D Tanimoto) */
XPV4_API int xpv4_rocs_query(
    const xpv4_index_t *idx, const float *K_lift_raw, const float *q, int d_in,
    int max_iters, int *out_best_idx, float *out_best_rocs, int *out_iters, int *out_total_chunks)
{
    if (!idx || !K_lift_raw || !q || d_in <= 0 || idx->dim != d_in + 1) return -1;
    if (max_iters <= 0) max_iters = 10;

    double qn2 = 0.0;
    for (int d = 0; d < d_in; d++) qn2 += (double)q[d] * (double)q[d];

    /* Warmstart tau_0 via linear inner product (tau = 0.5) */
    double tau = 0.5;
    int best_idx = 0;
    int total_ck = 0;
    int iters = 0;
    float Q_tau[XPV4_MAX_DIM];

    for (int it = 0; it < max_iters; it++) {
        iters++;
        for (int d = 0; d < d_in; d++) Q_tau[d] = (float)((1.0 + tau) * (double)q[d]);
        Q_tau[d_in] = (float)tau;

        /* Only candidates with <Q_tau, K_lift> > tau * ||Q||^2 improve tau */
        float floor_sc = (it == 0) ? -FLT_MAX : (float)(tau * qn2) - 1e-5f;
        int cand = -1;
        float max_val = -FLT_MAX;
        int ck = 0;
        xpv4_argmax_exact(idx, Q_tau, 0, floor_sc, K_lift_raw, &cand, &max_val, &ck);
        total_ck += ck;
        if (cand < 0) break;

        /* Compute exact Tanimoto ROCS(q, K_cand) in FP64 */
        const float *kc = K_lift_raw + (size_t)cand * (size_t)(d_in + 1);
        double dot = 0.0;
        for (int d = 0; d < d_in; d++) dot += (double)q[d] * (double)kc[d];
        double kn2 = -(double)kc[d_in];
        double denom = qn2 + kn2 - dot;
        double new_tau = (denom > 1e-12) ? (dot / denom) : 0.0;

        if (it == 0 || new_tau > tau + 1e-6) {
            tau = new_tau;
            best_idx = cand;
        } else {
            if (new_tau > tau) { tau = new_tau; best_idx = cand; }
            break;
        }
    }

    if (out_best_idx)     *out_best_idx     = best_idx;
    if (out_best_rocs)    *out_best_rocs    = (float)tau;
    if (out_iters)        *out_iters        = iters;
    if (out_total_chunks) *out_total_chunks = total_ck;
    return 0;
}

/* 3.3 Dinkelbach Fractional Retrieval: XENO-SHARPE (Constrained Portfolio) */
XPV4_API int xpv4_sharpe_query(
    const xpv4_index_t *idx, const float *K_lift_raw, const float *mu, int d_in,
    float rf, int max_iters, int *out_best_idx, float *out_best_sharpe, int *out_iters, int *out_total_chunks)
{
    if (!idx || !K_lift_raw || !mu || d_in <= 0 || idx->dim != d_in + 1) return -1;
    if (max_iters <= 0) max_iters = 10;

    double lam = 0.0;
    int best_idx = 0;
    int total_ck = 0;
    int iters = 0;
    float Q_lam[XPV4_MAX_DIM];

    for (int it = 0; it < max_iters; it++) {
        iters++;
        for (int d = 0; d < d_in; d++) Q_lam[d] = mu[d];
        Q_lam[d_in] = (float)lam;

        /* Need <mu, w_t> - lam * sigma_t > rf */
        float floor_sc = (it == 0) ? -FLT_MAX : (rf - 1e-5f);
        int cand = -1;
        float max_val = -FLT_MAX;
        int ck = 0;
        xpv4_argmax_exact(idx, Q_lam, 0, floor_sc, K_lift_raw, &cand, &max_val, &ck);
        total_ck += ck;
        if (cand < 0) break;

        const float *kc = K_lift_raw + (size_t)cand * (size_t)(d_in + 1);
        double ret = 0.0;
        for (int d = 0; d < d_in; d++) ret += (double)mu[d] * (double)kc[d];
        double sigma = -(double)kc[d_in];
        double new_lam = (sigma > 1e-12) ? ((ret - (double)rf) / sigma) : -1e30;

        if (it == 0 || new_lam > lam + 1e-6) {
            lam = new_lam;
            best_idx = cand;
        } else {
            if (new_lam > lam) { lam = new_lam; best_idx = cand; }
            break;
        }
    }

    if (out_best_idx)     *out_best_idx     = best_idx;
    if (out_best_sharpe)  *out_best_sharpe  = (float)lam;
    if (out_iters)        *out_iters        = iters;
    if (out_total_chunks) *out_total_chunks = total_ck;
    return 0;
}

/* 3.4 XENO-OMP — Dual Absolute-Value Orthogonal Matching Pursuit (UB_{|.|} + MGS) */
static void omp_argmax_abs(
    const xpv4_index_t *idx, const float *K_raw, const float *r,
    int *out_best_idx, float *out_best_abs, int *out_ck)
{
    xpv4_qquant_t qq_pos, qq_neg;
    float r_neg[XPV4_MAX_DIM];
    for (int d = 0; d < idx->dim; d++) r_neg[d] = -r[d];
    quantize_query(r,     idx->dim, idx->d_pad, 0, &qq_pos);
    quantize_query(r_neg, idx->dim, idx->d_pad, 0, &qq_neg);

    int n_sp = idx->n_sp;
    float *sp_ub = (float *)malloc((size_t)n_sp * sizeof(float));
    if (!sp_ub) return;

    int best_p = 0;
    float best_pu = -1.0f;
    for (int p = 0; p < n_sp; p++) {
        size_t off = (size_t)p * (size_t)idx->d_pad;
        float ubox_p, uball_p, ms_p, ubox_n, uball_n, ms_n;
        eval_dual_ub_block(&qq_pos, idx->sp_L + off, idx->sp_U + off, idx->sp_mu + off,
            idx->sp_sB[p], idx->sp_smu[p], idx->sp_RB[p], &ubox_p, &uball_p, &ms_p);
        eval_dual_ub_block(&qq_neg, idx->sp_L + off, idx->sp_U + off, idx->sp_mu + off,
            idx->sp_sB[p], idx->sp_smu[p], idx->sp_RB[p], &ubox_n, &uball_n, &ms_n);
        float box_abs  = (ubox_p > ubox_n) ? ubox_p : ubox_n;
        float ball_abs = (uball_p > uball_n) ? uball_p : uball_n;
        float ub = (box_abs < ball_abs) ? box_abs : ball_abs;
        sp_ub[p] = ub;
        if (ub > best_pu) { best_pu = ub; best_p = p; }
    }

    float best_abs = -1.0f;
    int best_tok = 0;
    int ck_open = 0;

    /* Warmstart on best super-page */
    {
        int t0 = best_p * XPV4_SUPERPAGE_SIZE;
        int t1 = t0 + XPV4_CHUNK_SIZE;
        if (t1 > idx->n_tokens) t1 = idx->n_tokens;
        for (int t = t0; t < t1; t++) {
            float a = fabsf(dot_f32_exact(r, K_raw + (size_t)t * (size_t)idx->dim, idx->dim, 1.0f));
            if (a > best_abs) { best_abs = a; best_tok = t; }
        }
        ck_open++;
    }

    for (int p = 0; p < n_sp; p++) {
        if (sp_ub[p] < best_abs) continue;
        int c0 = p * XPV4_CHUNKS_PER_SP;
        int c1 = c0 + XPV4_CHUNKS_PER_SP;
        if (c1 > idx->n_chunks) c1 = idx->n_chunks;
        for (int c = c0; c < c1; c++) {
            size_t off = (size_t)c * (size_t)idx->d_pad;
            float ubox_p, uball_p, ms_p, ubox_n, uball_n, ms_n;
            eval_dual_ub_block(&qq_pos, idx->ck_L + off, idx->ck_U + off, idx->ck_mu + off,
                idx->ck_sB[c], idx->ck_smu[c], idx->ck_RB[c], &ubox_p, &uball_p, &ms_p);
            eval_dual_ub_block(&qq_neg, idx->ck_L + off, idx->ck_U + off, idx->ck_mu + off,
                idx->ck_sB[c], idx->ck_smu[c], idx->ck_RB[c], &ubox_n, &uball_n, &ms_n);
            float box_abs  = (ubox_p > ubox_n) ? ubox_p : ubox_n;
            float ball_abs = (uball_p > uball_n) ? uball_p : uball_n;
            float ub = (box_abs < ball_abs) ? box_abs : ball_abs;
            if (ub < best_abs) continue;

            ck_open++;
            int t0 = c * XPV4_CHUNK_SIZE;
            int t1 = t0 + XPV4_CHUNK_SIZE;
            if (t1 > idx->n_tokens) t1 = idx->n_tokens;
            for (int t = t0; t < t1; t++) {
                float a = fabsf(dot_f32_exact(r, K_raw + (size_t)t * (size_t)idx->dim, idx->dim, 1.0f));
                if (a > best_abs) { best_abs = a; best_tok = t; }
            }
        }
    }

    free(sp_ub);
    *out_best_idx = best_tok;
    *out_best_abs = best_abs;
    *out_ck       = ck_open;
}

XPV4_API int xpv4_omp_solve(
    const xpv4_index_t *idx, const float *K_raw, const float *signal, int k_sparse,
    int *out_indices, float *out_coefs, float *out_residual_norm, int *out_total_chunks)
{
    if (!idx || !K_raw || !signal || k_sparse <= 0 || k_sparse > 64) return -1;
    int dim = idx->dim;

    float r[XPV4_MAX_DIM];
    for (int d = 0; d < dim; d++) r[d] = signal[d];

    /* Modified Gram-Schmidt orthonormal basis Q_gs[k][dim] & upper-triangular R_gs[k][k] */
    double Q_gs[64][XPV4_MAX_DIM];
    double R_gs[64][64];
    memset(R_gs, 0, sizeof(R_gs));

    int total_ck = 0;
    int selected = 0;

    for (int k = 0; k < k_sparse; k++) {
        int best_idx = 0, ck = 0;
        float best_abs = 0.0f;
        omp_argmax_abs(idx, K_raw, r, &best_idx, &best_abs, &ck);
        total_ck += ck;
        out_indices[k] = best_idx;

        /* Orthogonalize new atom against existing basis */
        double v[XPV4_MAX_DIM];
        const float *atom = K_raw + (size_t)best_idx * (size_t)dim;
        for (int d = 0; d < dim; d++) v[d] = (double)atom[d];
        for (int j = 0; j < k; j++) {
            double proj = 0.0;
            for (int d = 0; d < dim; d++) proj += Q_gs[j][d] * v[d];
            R_gs[j][k] = proj;
            for (int d = 0; d < dim; d++) v[d] -= proj * Q_gs[j][d];
        }
        double nrm = 0.0;
        for (int d = 0; d < dim; d++) nrm += v[d] * v[d];
        nrm = sqrt(nrm);
        if (nrm < 1e-12) break;
        R_gs[k][k] = nrm;
        for (int d = 0; d < dim; d++) Q_gs[k][d] = v[d] / nrm;
        selected++;

        /* Update residual r = signal - sum_{j<=k} <Q_gs[j], signal> Q_gs[j] */
        double q_dot_r = 0.0;
        for (int d = 0; d < dim; d++) q_dot_r += Q_gs[k][d] * (double)r[d];
        for (int d = 0; d < dim; d++) r[d] = (float)((double)r[d] - q_dot_r * Q_gs[k][d]);
    }

    /* Back-substitution R_gs * coefs = Q_gs^T * signal */
    double rhs[64], sol[64];
    for (int j = 0; j < selected; j++) {
        double s = 0.0;
        for (int d = 0; d < dim; d++) s += Q_gs[j][d] * (double)signal[d];
        rhs[j] = s;
    }
    for (int j = selected - 1; j >= 0; j--) {
        double s = rhs[j];
        for (int l = j + 1; l < selected; l++) s -= R_gs[j][l] * sol[l];
        sol[j] = s / R_gs[j][j];
    }
    for (int j = 0; j < k_sparse; j++) out_coefs[j] = (j < selected) ? (float)sol[j] : 0.0f;

    double rn = 0.0;
    for (int d = 0; d < dim; d++) rn += (double)r[d] * (double)r[d];
    if (out_residual_norm) *out_residual_norm = (float)sqrt(rn);
    if (out_total_chunks)  *out_total_chunks  = total_ck;
    return 0;
}

/* ============================================================================
 * Part IV — One-Sided Hestenes Jacobi SVD, Adjoint Plato's Key & XENO-LOOP-CG
 * ============================================================================ */

XPV4_API int xpv4_jacobi_svd_f64(
    const double *A, int m, int n, int max_sweeps,
    double *U_out, double *S_out, double *V_out)
{
    if (!A || !U_out || !S_out || !V_out || m < n || n <= 0) return -1;
    if (max_sweeps <= 0) max_sweeps = 14;

    /* Store W column-major [n][m] for fast column dot products, V column-major [n][n] */
    double *W = (double *)malloc((size_t)n * (size_t)m * sizeof(double));
    double *V = (double *)calloc((size_t)n * (size_t)n, sizeof(double));
    if (!W || !V) { free(W); free(V); return -2; }

    for (int j = 0; j < n; j++) {
        for (int i = 0; i < m; i++) W[(size_t)j * (size_t)m + (size_t)i] = A[(size_t)i * (size_t)n + (size_t)j];
        V[(size_t)j * (size_t)n + (size_t)j] = 1.0;
    }

    for (int sw = 0; sw < max_sweeps; sw++) {
        int rotated = 0;
        for (int p = 0; p < n - 1; p++) {
            double *wp = W + (size_t)p * (size_t)m;
            double *vp = V + (size_t)p * (size_t)n;
            for (int q = p + 1; q < n; q++) {
                double *wq = W + (size_t)q * (size_t)m;
                double *vq = V + (size_t)q * (size_t)n;

                double alpha = 0.0, beta_v = 0.0, gamma = 0.0;
                for (int i = 0; i < m; i++) {
                    alpha  += wp[i] * wp[i];
                    beta_v += wq[i] * wq[i];
                    gamma  += wp[i] * wq[i];
                }
                if (fabs(gamma) <= 1e-15 * sqrt(alpha * beta_v)) continue;

                rotated = 1;
                double zeta = (beta_v - alpha) / (2.0 * gamma);
                double t = ((zeta >= 0.0) ? 1.0 : -1.0) / (fabs(zeta) + sqrt(1.0 + zeta * zeta));
                double c = 1.0 / sqrt(1.0 + t * t);
                double s = c * t;

                for (int i = 0; i < m; i++) {
                    double a = wp[i], b = wq[i];
                    wp[i] = c * a - s * b;
                    wq[i] = s * a + c * b;
                }
                for (int i = 0; i < n; i++) {
                    double a = vp[i], b = vq[i];
                    vp[i] = c * a - s * b;
                    vq[i] = s * a + c * b;
                }
            }
        }
        if (!rotated) break;
    }

    double *norms = (double *)malloc((size_t)n * sizeof(double));
    int    *order = (int    *)malloc((size_t)n * sizeof(int));
    if (!norms || !order) { free(norms); free(order); free(W); free(V); return -3; }

    for (int j = 0; j < n; j++) {
        double *wj = W + (size_t)j * (size_t)m;
        double s2 = 0.0;
        for (int i = 0; i < m; i++) s2 += wj[i] * wj[i];
        norms[j] = sqrt(s2);
        order[j] = j;
    }
    /* Sort descending by singular value */
    for (int i = 0; i < n - 1; i++) {
        int best = i;
        for (int j = i + 1; j < n; j++) {
            if (norms[order[j]] > norms[order[best]]) best = j;
        }
        int tmp = order[i]; order[i] = order[best]; order[best] = tmp;
    }

    for (int k = 0; k < n; k++) {
        int j = order[k];
        double sig = norms[j];
        S_out[k] = sig;
        double *wj = W + (size_t)j * (size_t)m;
        double *vj = V + (size_t)j * (size_t)n;
        double inv_s = (sig > 1e-15) ? (1.0 / sig) : 0.0;
        for (int i = 0; i < m; i++) U_out[(size_t)i * (size_t)n + (size_t)k] = wj[i] * inv_s;
        for (int i = 0; i < n; i++) V_out[(size_t)i * (size_t)n + (size_t)k] = vj[i];
    }

    free(order);
    free(norms);
    free(W);
    free(V);
    return 0;
}

XPV4_API int xpv4_procrustes_fit(
    const float *X_A, const float *Y_B, int M, int dA, int dB,
    float *mu_A_out, float *mu_B_out, float *R_AB_out, float *s_AB_out)
{
    if (!X_A || !Y_B || !R_AB_out || M <= 0 || dA <= 0 || dB <= 0) return -1;

    double *muA = (double *)calloc((size_t)dA, sizeof(double));
    double *muB = (double *)calloc((size_t)dB, sizeof(double));
    double *C   = (double *)calloc((size_t)dA * (size_t)dB, sizeof(double));
    if (!muA || !muB || !C) { free(muA); free(muB); free(C); return -2; }

    for (int k = 0; k < M; k++) {
        for (int i = 0; i < dA; i++) muA[i] += (double)X_A[(size_t)k * (size_t)dA + (size_t)i];
        for (int j = 0; j < dB; j++) muB[j] += (double)Y_B[(size_t)k * (size_t)dB + (size_t)j];
    }
    for (int i = 0; i < dA; i++) { muA[i] /= (double)M; if (mu_A_out) mu_A_out[i] = (float)muA[i]; }
    for (int j = 0; j < dB; j++) { muB[j] /= (double)M; if (mu_B_out) mu_B_out[j] = (float)muB[j]; }

    double sum_nx = 0.0, sum_ny = 0.0;
    for (int k = 0; k < M; k++) {
        const float *xk = X_A + (size_t)k * (size_t)dA;
        const float *yk = Y_B + (size_t)k * (size_t)dB;
        double nx2 = 0.0, ny2 = 0.0;
        for (int i = 0; i < dA; i++) { double v = (double)xk[i] - muA[i]; nx2 += v * v; }
        for (int j = 0; j < dB; j++) { double v = (double)yk[j] - muB[j]; ny2 += v * v; }
        sum_nx += sqrt(nx2);
        sum_ny += sqrt(ny2);
        for (int i = 0; i < dA; i++) {
            double xc = (double)xk[i] - muA[i];
            for (int j = 0; j < dB; j++) {
                C[(size_t)i * (size_t)dB + (size_t)j] += xc * ((double)yk[j] - muB[j]);
            }
        }
    }
    if (s_AB_out) *s_AB_out = (sum_nx > 1e-12) ? (float)(sum_ny / sum_nx) : 1.0f;

    /* R_AB = V * U^T in R^{dB x dA} where C = Xc^T Yc = U * S * V^T */
    int rc = 0;
    if (dA >= dB) {
        double *U = (double *)malloc((size_t)dA * (size_t)dB * sizeof(double));
        double *S = (double *)malloc((size_t)dB * sizeof(double));
        double *V = (double *)malloc((size_t)dB * (size_t)dB * sizeof(double));
        if (!U || !S || !V) { free(U); free(S); free(V); free(muA); free(muB); free(C); return -3; }
        rc = xpv4_jacobi_svd_f64(C, dA, dB, 20, U, S, V);
        if (rc == 0) {
            for (int r = 0; r < dB; r++) {
                for (int c = 0; c < dA; c++) {
                    double acc = 0.0;
                    for (int k = 0; k < dB; k++) {
                        acc += V[(size_t)r * (size_t)dB + (size_t)k] * U[(size_t)c * (size_t)dB + (size_t)k];
                    }
                    R_AB_out[(size_t)r * (size_t)dA + (size_t)c] = (float)acc;
                }
            }
        }
        free(U); free(S); free(V);
    } else {
        /* C^T is [dB x dA] with dB > dA: C^T = V * S * U^T */
        double *CT = (double *)malloc((size_t)dB * (size_t)dA * sizeof(double));
        double *V  = (double *)malloc((size_t)dB * (size_t)dA * sizeof(double));
        double *S  = (double *)malloc((size_t)dA * sizeof(double));
        double *U  = (double *)malloc((size_t)dA * (size_t)dA * sizeof(double));
        if (!CT || !V || !S || !U) { free(CT); free(V); free(S); free(U); free(muA); free(muB); free(C); return -3; }
        for (int i = 0; i < dA; i++)
            for (int j = 0; j < dB; j++)
                CT[(size_t)j * (size_t)dA + (size_t)i] = C[(size_t)i * (size_t)dB + (size_t)j];
        rc = xpv4_jacobi_svd_f64(CT, dB, dA, 20, V, S, U);
        if (rc == 0) {
            for (int r = 0; r < dB; r++) {
                for (int c = 0; c < dA; c++) {
                    double acc = 0.0;
                    for (int k = 0; k < dA; k++) {
                        acc += V[(size_t)r * (size_t)dA + (size_t)k] * U[(size_t)c * (size_t)dA + (size_t)k];
                    }
                    R_AB_out[(size_t)r * (size_t)dA + (size_t)c] = (float)acc;
                }
            }
        }
        free(CT); free(V); free(S); free(U);
    }

    free(muA);
    free(muB);
    free(C);
    return rc;
}

XPV4_API void xpv4_plato_query_adjoint(
    const float *R_AB, int dB, int dA, const float *Q_B, float *Q_A_out)
{
    for (int c = 0; c < dA; c++) {
        double acc = 0.0;
        for (int r = 0; r < dB; r++) {
            acc += (double)R_AB[(size_t)r * (size_t)dA + (size_t)c] * (double)Q_B[r];
        }
        Q_A_out[c] = (float)acc;
    }
}

/* 4.3 XENO-LOOP-CG: 1-pass XPv4 neighborhood extraction + Conjugate Gradient */
XPV4_API int xpv4_loop_cg_solve(
    const xpv4_index_t *idx, const float *K_lift_raw, const float *y_vals,
    const float *x_query, int d_in, float beta, float delta_cut,
    float ridge_lambda, int n_cg_iters,
    float *out_nw_pred, float *out_cg_pred, int *out_chunks_opened)
{
    if (!idx || !K_lift_raw || !y_vals || !x_query || d_in <= 0 || d_in > 128 || idx->dim != d_in + 1)
        return -1;
    if (n_cg_iters <= 0) n_cg_iters = 16;

    float Q_lift[129];
    for (int d = 0; d < d_in; d++) Q_lift[d] = x_query[d];
    Q_lift[d_in] = 1.0f;

    /* Pass 1: find m_best & active neighborhood chunks using XPv4 dual bounds */
    xpv4_qquant_t qq;
    quantize_query(Q_lift, idx->dim, idx->d_pad, 0, &qq);

    int arg_best = 0, dummy_ck = 0;
    float best_raw = -FLT_MAX;
    xpv4_argmax_exact(idx, Q_lift, 0, -FLT_MAX, K_lift_raw, &arg_best, &best_raw, &dummy_ck);
    double m_best = (double)beta * (double)best_raw;

    /* Collect active tokens & build normal equations A * theta = b (theta = [theta_b, theta_w]) */
    int P = d_in + 1;
    double *A = (double *)calloc((size_t)P * (size_t)P, sizeof(double));
    double *b = (double *)calloc((size_t)P, sizeof(double));
    if (!A || !b) { free(A); free(b); return -2; }

    double w_sum = 0.0, wy_sum = 0.0;
    int chunks_opened = 0;
    double phi[129];

    for (int p = 0; p < idx->n_sp; p++) {
        size_t sp_off = (size_t)p * (size_t)idx->d_pad;
        float ubox, uball, ms;
        eval_dual_ub_block(&qq, idx->sp_L + sp_off, idx->sp_U + sp_off, idx->sp_mu + sp_off,
            idx->sp_sB[p], idx->sp_smu[p], idx->sp_RB[p], &ubox, &uball, &ms);
        float ub_p = beta * (ubox < uball ? ubox : uball);
        if ((double)ub_p < m_best - (double)delta_cut) continue;

        int c0 = p * XPV4_CHUNKS_PER_SP;
        int c1 = c0 + XPV4_CHUNKS_PER_SP;
        if (c1 > idx->n_chunks) c1 = idx->n_chunks;
        for (int c = c0; c < c1; c++) {
            size_t off = (size_t)c * (size_t)idx->d_pad;
            eval_dual_ub_block(&qq, idx->ck_L + off, idx->ck_U + off, idx->ck_mu + off,
                idx->ck_sB[c], idx->ck_smu[c], idx->ck_RB[c], &ubox, &uball, &ms);
            float ub_c = beta * (ubox < uball ? ubox : uball);
            if ((double)ub_c < m_best - (double)delta_cut) continue;

            chunks_opened++;
            int t0 = c * XPV4_CHUNK_SIZE;
            int t1 = t0 + XPV4_CHUNK_SIZE;
            if (t1 > idx->n_tokens) t1 = idx->n_tokens;
            for (int t = t0; t < t1; t++) {
                const float *kt = K_lift_raw + (size_t)t * (size_t)idx->dim;
                double sc = (double)beta * (double)dot_f32_exact(Q_lift, kt, idx->dim, 1.0f);
                if (sc < m_best - (double)delta_cut - 2.0) continue;
                double w = exp(sc - m_best);
                double yt = (double)y_vals[t];
                w_sum  += w;
                wy_sum += w * yt;

                phi[0] = 1.0;
                for (int d = 0; d < d_in; d++) phi[d + 1] = (double)kt[d] - (double)x_query[d];
                for (int i = 0; i < P; i++) {
                    double wp = w * phi[i];
                    b[i] += wp * yt;
                    for (int j = i; j < P; j++) {
                        A[(size_t)i * (size_t)P + (size_t)j] += wp * phi[j];
                    }
                }
            }
        }
    }

    double nw_pred = (w_sum > 0.0) ? (wy_sum / w_sum) : 0.0;
    if (out_nw_pred) *out_nw_pred = (float)nw_pred;

    /* Symmetrize A and add ridge regularization to weights (not intercept) */
    for (int i = 0; i < P; i++) {
        for (int j = 0; j < i; j++) A[(size_t)i * (size_t)P + (size_t)j] = A[(size_t)j * (size_t)P + (size_t)i];
        if (i > 0) A[(size_t)i * (size_t)P + (size_t)i] += (double)ridge_lambda;
        else       A[0] += 1e-12;
    }

    /* Loops 2..n_cg_iters: Conjugate Gradient solving A * theta = b */
    double theta[129], r_cg[129], p_cg[129], Ap[129];
    for (int i = 0; i < P; i++) { theta[i] = 0.0; r_cg[i] = b[i]; p_cg[i] = b[i]; }
    theta[0] = nw_pred;
    /* Recompute initial residual r = b - A*theta */
    for (int i = 0; i < P; i++) {
        r_cg[i] = b[i] - A[(size_t)i * (size_t)P] * theta[0];
        p_cg[i] = r_cg[i];
    }
    double rs_old = 0.0;
    for (int i = 0; i < P; i++) rs_old += r_cg[i] * r_cg[i];

    for (int it = 0; it < n_cg_iters && rs_old > 1e-22; it++) {
        double pAp = 0.0;
        for (int i = 0; i < P; i++) {
            double s = 0.0;
            const double *Ai = A + (size_t)i * (size_t)P;
            for (int j = 0; j < P; j++) s += Ai[j] * p_cg[j];
            Ap[i] = s;
            pAp += p_cg[i] * s;
        }
        if (pAp <= 1e-24) break;
        double alpha = rs_old / pAp;
        double rs_new = 0.0;
        for (int i = 0; i < P; i++) {
            theta[i] += alpha * p_cg[i];
            r_cg[i]  -= alpha * Ap[i];
            rs_new   += r_cg[i] * r_cg[i];
        }
        double beta_cg = rs_new / rs_old;
        for (int i = 0; i < P; i++) p_cg[i] = r_cg[i] + beta_cg * p_cg[i];
        rs_old = rs_new;
    }

    if (out_cg_pred)       *out_cg_pred       = (float)theta[0];
    if (out_chunks_opened) *out_chunks_opened = chunks_opened;

    free(A);
    free(b);
    return 0;
}

/* ============================================================================
 * Part V — Papers PDF Math Jewels (Causal lnZ, Heston-Cov, Ricci LID, DP)
 * ============================================================================ */

XPV4_API void xpv4_query_causal(
    const xpv4_index_t *idx, const float *Q, int max_token_idx,
    float beta, int scale_inv_sqrt_d, float delta_cut,
    const float *K_raw_opt, const float *V_raw_opt,
    float *out_v, xpv4_thermo_t *out_thermo)
{
    if (!idx || !Q || max_token_idx < 0) return;
    if (max_token_idx >= idx->n_tokens - 1) {
        xpv4_query_thermo(idx, Q, beta, scale_inv_sqrt_d, delta_cut, K_raw_opt, V_raw_opt, out_v, out_thermo);
        return;
    }
    if (beta <= 0.0f) beta = 1.0f;
    int n_limit = max_token_idx + 1;

    xpv4_qquant_t qq;
    quantize_query(Q, idx->dim, idx->d_pad, scale_inv_sqrt_d, &qq);

    int n_sp_act = (n_limit + XPV4_SUPERPAGE_SIZE - 1) / XPV4_SUPERPAGE_SIZE;
    int n_ck_act = (n_limit + XPV4_CHUNK_SIZE - 1) / XPV4_CHUNK_SIZE;
    float *sp_ub   = (float *)malloc((size_t)n_sp_act * sizeof(float));
    float *sp_mean = (float *)malloc((size_t)n_sp_act * sizeof(float));
    if (!sp_ub || !sp_mean) { free(sp_ub); free(sp_mean); return; }

    for (int p = 0; p < n_sp_act; p++) {
        size_t off = (size_t)p * (size_t)idx->d_pad;
        float ubox, uball, ms;
        eval_dual_ub_block(&qq, idx->sp_L + off, idx->sp_U + off, idx->sp_mu + off,
            idx->sp_sB[p], idx->sp_smu[p], idx->sp_RB[p], &ubox, &uball, &ms);
        sp_ub[p]   = ubox < uball ? ubox : uball;
        sp_mean[p] = ms;
    }

    int top_k = n_sp_act < 8 ? n_sp_act : 8;
    int top_sp[8];
    float top_val[8];
    for (int i = 0; i < top_k; i++) { top_sp[i] = -1; top_val[i] = -FLT_MAX; }
    for (int p = 0; p < n_sp_act; p++) {
        float u = sp_ub[p];
        if (u > top_val[top_k - 1]) {
            int pos = top_k - 1;
            while (pos > 0 && u > top_val[pos - 1]) {
                top_val[pos] = top_val[pos - 1];
                top_sp[pos]  = top_sp[pos - 1];
                pos--;
            }
            top_val[pos] = u;
            top_sp[pos]  = p;
        }
    }

    float m_best = -FLT_MAX;
    int best_tok = 0;
    for (int i = 0; i < top_k; i++) {
        int p = top_sp[i];
        int c0 = p * XPV4_CHUNKS_PER_SP;
        int c1 = c0 + XPV4_CHUNKS_PER_SP;
        if (c1 > n_ck_act) c1 = n_ck_act;
        int bc = c0;
        float bcu = -FLT_MAX;
        for (int c = c0; c < c1; c++) {
            size_t off = (size_t)c * (size_t)idx->d_pad;
            float ubox, uball, ms;
            eval_dual_ub_block(&qq, idx->ck_L + off, idx->ck_U + off, idx->ck_mu + off,
                idx->ck_sB[c], idx->ck_smu[c], idx->ck_RB[c], &ubox, &uball, &ms);
            float cu = ubox < uball ? ubox : uball;
            if (cu > bcu) { bcu = cu; bc = c; }
        }
        int t0 = bc * XPV4_CHUNK_SIZE;
        int t1 = t0 + XPV4_CHUNK_SIZE;
        if (t1 > n_limit) t1 = n_limit;
        for (int t = t0; t < t1; t++) {
            float sc = beta * eval_token_score(idx, &qq, Q, K_raw_opt, t);
            if (sc > m_best) { m_best = sc; best_tok = t; }
        }
    }

    double gm = (double)m_best, gl = 0.0, e_acc = 0.0;
    double v_acc[XPV4_MAX_DIM];
    int want_v = (out_v != NULL && (idx->has_v || V_raw_opt != NULL));
    if (want_v) for (int d = 0; d < idx->dim; d++) v_acc[d] = 0.0;

    int chunks_opened = 0, sp_opened = 0, sp_skipped = 0;
    float l3_thresh = (delta_cut > 0.0f) ? (delta_cut + 7.0f) : 0.0f;

    for (int p = 0; p < n_sp_act; p++) {
        int t_start_p = p * XPV4_SUPERPAGE_SIZE;
        int t_end_p   = t_start_p + XPV4_SUPERPAGE_SIZE;
        int is_partial_sp = (t_end_p > n_limit);
        if (is_partial_sp) t_end_p = n_limit;
        int cnt_p = t_end_p - t_start_p;
        float ub_p = beta * sp_ub[p];

        if (ub_p < (float)gm - 21.0f) { sp_skipped++; continue; }
        /* Never take coarse L3/L2 fallback on a boundary partial block containing future tokens! */
        if (!is_partial_sp && delta_cut > 0.0f && ub_p < (float)gm - l3_thresh) {
            double sbar = (double)beta * (double)sp_mean[p];
            if (sbar > gm) {
                double r = exp(gm - sbar);
                gl *= r; e_acc *= r;
                if (want_v) for (int d = 0; d < idx->dim; d++) v_acc[d] *= r;
                gm = sbar;
            }
            double w = (double)cnt_p * exp(sbar - gm);
            gl += w; e_acc += w * (-sbar / (double)beta);
            if (want_v && idx->sp_vmean) {
                accum_mean_v(idx->sp_vmean + (size_t)p * (size_t)idx->d_pad, idx->sp_sv[p], idx->dim, w, v_acc);
            }
            continue;
        }

        sp_opened++;
        int c0 = p * XPV4_CHUNKS_PER_SP;
        int c1 = c0 + XPV4_CHUNKS_PER_SP;
        if (c1 > n_ck_act) c1 = n_ck_act;

        for (int c = c0; c < c1; c++) {
            int t0 = c * XPV4_CHUNK_SIZE;
            int t1 = t0 + XPV4_CHUNK_SIZE;
            int is_partial_ck = (t1 > n_limit);
            if (is_partial_ck) t1 = n_limit;
            int cnt_c = t1 - t0;

            size_t off = (size_t)c * (size_t)idx->d_pad;
            float ubox, uball, ms;
            eval_dual_ub_block(&qq, idx->ck_L + off, idx->ck_U + off, idx->ck_mu + off,
                idx->ck_sB[c], idx->ck_smu[c], idx->ck_RB[c], &ubox, &uball, &ms);
            float ub_c = beta * (ubox < uball ? ubox : uball);

            if (ub_c < (float)gm - 21.0f) continue;
            if (!is_partial_ck && delta_cut > 0.0f && ub_c < (float)gm - delta_cut) {
                double sbar = (double)beta * (double)ms;
                if (sbar > gm) {
                    double r = exp(gm - sbar);
                    gl *= r; e_acc *= r;
                    if (want_v) for (int d = 0; d < idx->dim; d++) v_acc[d] *= r;
                    gm = sbar;
                }
                double w = (double)cnt_c * exp(sbar - gm);
                gl += w; e_acc += w * (-sbar / (double)beta);
                if (want_v && idx->ck_vmean) {
                    accum_mean_v(idx->ck_vmean + off, idx->ck_sv[c], idx->dim, w, v_acc);
                }
                continue;
            }
            if (delta_cut <= 0.0f && ub_c < (float)m_best) continue;

            chunks_opened++;
            for (int t = t0; t < t1; t++) {
                float sc = beta * eval_token_score(idx, &qq, Q, K_raw_opt, t);
                if (sc > m_best) { m_best = sc; best_tok = t; }
                double sd = (double)sc;
                if (sd > gm) {
                    double r = exp(gm - sd);
                    gl *= r; e_acc *= r;
                    if (want_v) for (int d = 0; d < idx->dim; d++) v_acc[d] *= r;
                    gm = sd;
                }
                double w = exp(sd - gm);
                gl += w; e_acc += w * (-sd / (double)beta);
                if (want_v) accum_token_v(idx, V_raw_opt, t, w, v_acc);
            }
        }
    }

    if (want_v && gl > 0.0) {
        double inv_gl = 1.0 / gl;
        for (int d = 0; d < idx->dim; d++) out_v[d] = (float)(v_acc[d] * inv_gl);
    } else if (out_v) {
        memset(out_v, 0, (size_t)idx->dim * sizeof(float));
    }

    if (out_thermo) {
        double log_z = (gl > 0.0) ? (gm + log(gl)) : gm;
        double F     = -log_z / (double)beta;
        double E_bar = (gl > 0.0) ? (e_acc / gl) : (-gm / (double)beta);
        double S     = (double)beta * (E_bar - F);
        if (S < 0.0 && S > -1e-9) S = 0.0;
        out_thermo->argmax             = best_tok;
        out_thermo->max_score          = m_best;
        out_thermo->log_z              = log_z;
        out_thermo->free_energy        = F;
        out_thermo->mean_energy        = E_bar;
        out_thermo->entropy            = S;
        out_thermo->chunks_opened      = chunks_opened;
        out_thermo->superpages_opened  = sp_opened;
        out_thermo->superpages_skipped = sp_skipped;
    }
    free(sp_ub);
    free(sp_mean);
}

XPV4_API void xpv4_softmax_merge(
    int dim, const float *v_a, double log_z_a,
    const float *v_b, double log_z_b, float *out_v, double *out_log_z)
{
    if (!v_a || !v_b || dim <= 0) return;
    double m  = (log_z_a > log_z_b) ? log_z_a : log_z_b;
    double wa = exp(log_z_a - m);
    double wb = exp(log_z_b - m);
    double wsum = wa + wb;
    if (out_log_z) *out_log_z = m + log(wsum);
    if (out_v && wsum > 0.0) {
        double inv = 1.0 / wsum;
        for (int d = 0; d < dim; d++) {
            out_v[d] = (float)((wa * (double)v_a[d] + wb * (double)v_b[d]) * inv);
        }
    }
}

XPV4_API int xpv4_cov_grad_f64(
    const xpv4_index_t *idx, const float *Q, float beta, int scale_inv_sqrt_d,
    float delta_cut, const float *K_raw_opt, const float *V_raw_opt, int v_col,
    double *out_ev_col, double *out_grad_q, int *out_chunks_opened)
{
    if (!idx || !Q || (!idx->has_v && !V_raw_opt) || v_col < 0 || v_col >= idx->dim) return -1;
    if (beta <= 0.0f) beta = 1.0f;

    xpv4_qquant_t qq;
    quantize_query(Q, idx->dim, idx->d_pad, scale_inv_sqrt_d, &qq);

    int arg_best = 0, dummy_ck = 0;
    float best_raw = -FLT_MAX;
    xpv4_argmax_exact(idx, Q, scale_inv_sqrt_d, -FLT_MAX, K_raw_opt, &arg_best, &best_raw, &dummy_ck);
    double m_best = (double)beta * (double)best_raw;

    double w_sum = 0.0, wv_sum = 0.0;
    double wk_sum[XPV4_MAX_DIM];
    double wkv_sum[XPV4_MAX_DIM];
    for (int d = 0; d < idx->dim; d++) { wk_sum[d] = 0.0; wkv_sum[d] = 0.0; }

    int chunks_opened = 0;
    for (int p = 0; p < idx->n_sp; p++) {
        size_t sp_off = (size_t)p * (size_t)idx->d_pad;
        float ubox, uball, ms;
        eval_dual_ub_block(&qq, idx->sp_L + sp_off, idx->sp_U + sp_off, idx->sp_mu + sp_off,
            idx->sp_sB[p], idx->sp_smu[p], idx->sp_RB[p], &ubox, &uball, &ms);
        float ub_p = beta * (ubox < uball ? ubox : uball);
        if ((double)ub_p < m_best - (double)delta_cut) continue;

        int c0 = p * XPV4_CHUNKS_PER_SP;
        int c1 = c0 + XPV4_CHUNKS_PER_SP;
        if (c1 > idx->n_chunks) c1 = idx->n_chunks;
        for (int c = c0; c < c1; c++) {
            size_t off = (size_t)c * (size_t)idx->d_pad;
            eval_dual_ub_block(&qq, idx->ck_L + off, idx->ck_U + off, idx->ck_mu + off,
                idx->ck_sB[c], idx->ck_smu[c], idx->ck_RB[c], &ubox, &uball, &ms);
            float ub_c = beta * (ubox < uball ? ubox : uball);
            if ((double)ub_c < m_best - (double)delta_cut) continue;

            chunks_opened++;
            int t0 = c * XPV4_CHUNK_SIZE;
            int t1 = t0 + XPV4_CHUNK_SIZE;
            if (t1 > idx->n_tokens) t1 = idx->n_tokens;
            for (int t = t0; t < t1; t++) {
                double sc = (double)beta * (double)eval_token_score(idx, &qq, Q, K_raw_opt, t);
                double w  = exp(sc - m_best);
                double vt = V_raw_opt
                    ? (double)V_raw_opt[(size_t)t * (size_t)idx->dim + (size_t)v_col]
                    : (double)idx->V_sc[t] * (double)idx->V_q[(size_t)t * (size_t)idx->d_pad + (size_t)v_col];

                w_sum  += w;
                wv_sum += w * vt;
                for (int d = 0; d < idx->dim; d++) {
                    double kd = K_raw_opt
                        ? (double)K_raw_opt[(size_t)t * (size_t)idx->dim + (size_t)d]
                        : (double)idx->K_sc[t] * (double)idx->K_q[(size_t)t * (size_t)idx->d_pad + (size_t)d];
                    wk_sum[d]  += w * kd;
                    wkv_sum[d] += w * kd * vt;
                }
            }
        }
    }

    if (w_sum <= 0.0) return -2;
    double ev = wv_sum / w_sum;
    if (out_ev_col) *out_ev_col = ev;
    if (out_grad_q) {
        double coeff = (double)beta * (double)qq.inv_sqrt_d;
        for (int d = 0; d < idx->dim; d++) {
            double ek  = wk_sum[d]  / w_sum;
            double ekv = wkv_sum[d] / w_sum;
            out_grad_q[d] = coeff * (ekv - ek * ev);
        }
    }
    if (out_chunks_opened) *out_chunks_opened = chunks_opened;
    return 0;
}

XPV4_API int xpv4_ricci_lid_f64(
    const xpv4_index_t *idx, const float *K_lift_raw, const float *x, int d_in,
    double sigma1, double sigma2, double *out_lid, double *out_log_z1, double *out_log_z2)
{
    if (!idx || !x || d_in <= 0 || sigma1 <= 0.0 || sigma2 <= sigma1 || idx->dim != d_in + 1)
        return -1;
    double beta1 = 1.0 / (sigma1 * sigma1);
    double beta2 = 1.0 / (sigma2 * sigma2);
    int ck1 = 0, ck2 = 0;
    double lz1 = xpv4_fgt_query_logkde(idx, K_lift_raw, x, d_in, (float)beta1, 20.0f, &ck1);
    double lz2 = xpv4_fgt_query_logkde(idx, K_lift_raw, x, d_in, (float)beta2, 20.0f, &ck2);
    if (out_log_z1) *out_log_z1 = lz1;
    if (out_log_z2) *out_log_z2 = lz2;
    if (out_lid)    *out_lid    = (lz2 - lz1) / log(sigma2 / sigma1);
    return 0;
}

XPV4_API int xpv4_dp_sample(
    const xpv4_index_t *idx, const float *Q, int scale_inv_sqrt_d,
    double eps, double delta, double delta_u, uint64_t rng_seed,
    const float *K_raw_opt, int *out_sampled_idx, double *out_delta_cut_used, int *out_chunks_opened)
{
    if (!idx || !Q || eps <= 0.0 || delta <= 0.0 || delta >= 1.0 || delta_u <= 0.0) return -1;

    double beta = eps / (2.0 * delta_u);
    /* Calibrated DP adaptive cutoff (XENO-DP-ORACLE §1): avoids Ne^{-delta_cut} tail breach */
    double dcut = eps + log((double)idx->n_tokens / delta);
    if (out_delta_cut_used) *out_delta_cut_used = dcut;

    xpv4_qquant_t qq;
    quantize_query(Q, idx->dim, idx->d_pad, scale_inv_sqrt_d, &qq);

    int arg_best = 0, dummy_ck = 0;
    float best_raw = -FLT_MAX;
    xpv4_argmax_exact(idx, Q, scale_inv_sqrt_d, -FLT_MAX, K_raw_opt, &arg_best, &best_raw, &dummy_ck);
    double m_best = beta * (double)best_raw;

    /* Level 1 prefix weights over active chunks + Level 2 exact token draw */
    double *ck_wsum = (double *)calloc((size_t)idx->n_chunks, sizeof(double));
    if (!ck_wsum) return -2;

    double total_w = 0.0;
    int chunks_opened = 0;
    for (int p = 0; p < idx->n_sp; p++) {
        size_t sp_off = (size_t)p * (size_t)idx->d_pad;
        float ubox, uball, ms;
        eval_dual_ub_block(&qq, idx->sp_L + sp_off, idx->sp_U + sp_off, idx->sp_mu + sp_off,
            idx->sp_sB[p], idx->sp_smu[p], idx->sp_RB[p], &ubox, &uball, &ms);
        double ub_p = beta * (double)(ubox < uball ? ubox : uball);
        if (ub_p < m_best - dcut) continue;

        int c0 = p * XPV4_CHUNKS_PER_SP;
        int c1 = c0 + XPV4_CHUNKS_PER_SP;
        if (c1 > idx->n_chunks) c1 = idx->n_chunks;
        for (int c = c0; c < c1; c++) {
            size_t off = (size_t)c * (size_t)idx->d_pad;
            eval_dual_ub_block(&qq, idx->ck_L + off, idx->ck_U + off, idx->ck_mu + off,
                idx->ck_sB[c], idx->ck_smu[c], idx->ck_RB[c], &ubox, &uball, &ms);
            double ub_c = beta * (double)(ubox < uball ? ubox : uball);
            if (ub_c < m_best - dcut) continue;

            chunks_opened++;
            int t0 = c * XPV4_CHUNK_SIZE;
            int t1 = t0 + XPV4_CHUNK_SIZE;
            if (t1 > idx->n_tokens) t1 = idx->n_tokens;
            double cw = 0.0;
            for (int t = t0; t < t1; t++) {
                double sc = beta * (double)eval_token_score(idx, &qq, Q, K_raw_opt, t);
                if (sc >= m_best - dcut) cw += exp(sc - m_best);
            }
            ck_wsum[c] = cw;
            total_w += cw;
        }
    }

    if (total_w <= 0.0) {
        free(ck_wsum);
        return -3;
    }

    /* SplitMix64 uniform u in [0, 1) */
    uint64_t z = rng_seed + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    double u = (double)(z >> 11) * (1.0 / 9007199254740992.0);
    double target = u * total_w;

    double run = 0.0;
    int chosen_chunk = idx->n_chunks - 1;
    for (int c = 0; c < idx->n_chunks; c++) {
        if (ck_wsum[c] <= 0.0) continue;
        run += ck_wsum[c];
        if (run >= target) { chosen_chunk = c; target -= (run - ck_wsum[c]); break; }
    }

    int t0 = chosen_chunk * XPV4_CHUNK_SIZE;
    int t1 = t0 + XPV4_CHUNK_SIZE;
    if (t1 > idx->n_tokens) t1 = idx->n_tokens;
    int sampled = t0;
    double trun = 0.0;
    for (int t = t0; t < t1; t++) {
        double sc = beta * (double)eval_token_score(idx, &qq, Q, K_raw_opt, t);
        if (sc >= m_best - dcut) {
            trun += exp(sc - m_best);
            if (trun >= target) { sampled = t; break; }
        }
    }

    free(ck_wsum);
    if (out_sampled_idx)   *out_sampled_idx   = sampled;
    if (out_chunks_opened) *out_chunks_opened = chunks_opened;
    return 0;
}
