#define XENO_BUILDING_DLL
#include "xeno_xpv4_scale.h"
#include "xeno_xpv4.h"
#include "../bf16/xeno_platform.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

static inline int ctz64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctzll(x);
#else
    int n = 0;
    if ((x & 0xFFFFFFFFULL) == 0ULL) { n += 32; x >>= 32; }
    if ((x & 0xFFFFULL) == 0ULL)     { n += 16; x >>= 16; }
    if ((x & 0xFFULL) == 0ULL)       { n += 8;  x >>= 8;  }
    if ((x & 0xFULL) == 0ULL)        { n += 4;  x >>= 4;  }
    if ((x & 0x3ULL) == 0ULL)        { n += 2;  x >>= 2;  }
    if ((x & 0x1ULL) == 0ULL)        { n += 1; }
    return n;
#endif
}

static inline int popcnt64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(x);
#else
    x -= (x >> 1) & 0x5555555555555555ULL;
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    return (int)((x * 0x0101010101010101ULL) >> 56);
#endif
}

/* ============================================================================
 * 1. XENO-100M-BITBUCKET (64-bit Bipolar Dual Bitmask ∩ Weighted Hamming)
 * ============================================================================ */

#define BB_CK_SIZE 16
#define BB_SP_SIZE 256
#define BB_CK_PER_SP 16

typedef struct {
    uint64_t and_mask;  /* bits = 1 iff ALL items in block have 1 */
    uint64_t or_mask;   /* bits = 1 iff ANY item in block has 1 */
    uint64_t maj_cent;  /* majority centroid bit d */
    uint8_t  r_h;       /* max Hamming distance from maj_cent within block */
    uint8_t  pad[7];
} bb_block_t;

struct xeno_bitbucket {
    uint64_t    n;
    uint64_t    n_chunks;
    uint64_t    n_sp;
    uint64_t   *codes;    /* [n] sorted (8 bytes per vector!) */
    bb_block_t *chunks;   /* [n_chunks] */
    bb_block_t *sps;      /* [n_sp] */
    size_t      total_bytes;
};

static void bb_build_block(const uint64_t *codes, uint64_t t0, uint64_t t1, bb_block_t *blk) {
    uint64_t a = ~0ULL;
    uint64_t o = 0ULL;
    uint32_t cnt1[64];
    memset(cnt1, 0, sizeof(cnt1));
    uint64_t count = t1 - t0;

    for (uint64_t t = t0; t < t1; t++) {
        uint64_t c = codes[t];
        a &= c;
        o |= c;
        uint64_t m = c;
        while (m) {
            int b = ctz64(m);
            cnt1[b]++;
            m &= m - 1ULL;
        }
    }
    uint64_t maj = 0ULL;
    uint32_t half = (uint32_t)(count >> 1);
    for (int d = 0; d < 64; d++) {
        if (cnt1[d] > half) maj |= (1ULL << d);
    }
    int rh = 0;
    for (uint64_t t = t0; t < t1; t++) {
        int hd = popcnt64(codes[t] ^ maj);
        if (hd > rh) rh = hd;
    }
    blk->and_mask = a;
    blk->or_mask  = o;
    blk->maj_cent = maj;
    blk->r_h      = (uint8_t)rh;
}

typedef struct {
    float lut[8][256];      /* 8 KiB L1-resident exact byte LUT */
    uint64_t q_pos_mask;    /* bit d = 1 iff Q[d] >= 0 */
    float abs_q_desc[64];   /* |Q[d]| sorted descending */
    uint8_t abs_ord[64];    /* dimension index of abs_q_desc[i] */
} bb_query_ctx_t;

static void bb_prepare_query(const float Q[64], bb_query_ctx_t *ctx) {
    uint64_t qpos = 0ULL;
    for (int d = 0; d < 64; d++) {
        if (Q[d] >= 0.0f) qpos |= (1ULL << d);
        ctx->abs_q_desc[d] = fabsf(Q[d]);
        ctx->abs_ord[d]    = (uint8_t)d;
    }
    ctx->q_pos_mask = qpos;

    /* 8-byte exact LUT */
    for (int b = 0; b < 8; b++) {
        const float *qb = Q + b * 8;
        for (int v = 0; v < 256; v++) {
            float acc = 0.0f;
            for (int j = 0; j < 8; j++) {
                acc += ((v >> j) & 1) ? qb[j] : -qb[j];
            }
            ctx->lut[b][v] = acc;
        }
    }

    /* Sort |Q| descending (64 elements, insertion sort is <1 us) */
    for (int i = 1; i < 64; i++) {
        float av = ctx->abs_q_desc[i];
        uint8_t oi = ctx->abs_ord[i];
        int j = i - 1;
        while (j >= 0 && ctx->abs_q_desc[j] < av) {
            ctx->abs_q_desc[j + 1] = ctx->abs_q_desc[j];
            ctx->abs_ord[j + 1]    = ctx->abs_ord[j];
            j--;
        }
        ctx->abs_q_desc[j + 1] = av;
        ctx->abs_ord[j + 1]    = oi;
    }
}

static inline double bb_score_lut(const bb_query_ctx_t *ctx, uint64_t code) {
    double s = 0.0;
    s += (double)ctx->lut[0][(code)       & 0xFFu];
    s += (double)ctx->lut[1][(code >> 8)  & 0xFFu];
    s += (double)ctx->lut[2][(code >> 16) & 0xFFu];
    s += (double)ctx->lut[3][(code >> 24) & 0xFFu];
    s += (double)ctx->lut[4][(code >> 32) & 0xFFu];
    s += (double)ctx->lut[5][(code >> 40) & 0xFFu];
    s += (double)ctx->lut[6][(code >> 48) & 0xFFu];
    s += (double)ctx->lut[7][(code >> 56) & 0xFFu];
    return s;
}

static inline void bb_eval_dual_ub(
    const bb_query_ctx_t *ctx, const bb_block_t *blk,
    double *out_ub_bitmask, double *out_ub_hamming, double *out_ub_min)
{
    /* Single-expression bitwise optimal corner: k_opt = (q_pos & o) | (~q_pos & a) */
    uint64_t k_opt = (ctx->q_pos_mask & blk->or_mask) | ((~ctx->q_pos_mask) & blk->and_mask);
    double ub_bm = bb_score_lut(ctx, k_opt) + 1e-4;

    /* Weighted Hamming-Ball Bound: flip up to r_h highest-|Q| bits where centroid disagrees */
    double base = bb_score_lut(ctx, blk->maj_cent);
    uint64_t diff_mask = blk->maj_cent ^ ctx->q_pos_mask;
    int rh = (int)blk->r_h;
    double gain = 0.0;
    for (int i = 0; i < 64 && rh > 0; i++) {
        uint8_t d = ctx->abs_ord[i];
        if ((diff_mask >> d) & 1ULL) {
            gain += 2.0 * (double)ctx->abs_q_desc[i];
            rh--;
        }
    }
    double ub_hm = base + gain + 1e-4;

    if (out_ub_bitmask) *out_ub_bitmask = ub_bm;
    if (out_ub_hamming) *out_ub_hamming = ub_hm;
    if (out_ub_min)     *out_ub_min     = (ub_bm < ub_hm) ? ub_bm : ub_hm;
}

/* 3-pass 8-bit MSD Radix Sort on top bits (bits [40..63]) to cluster SimHash codes */
static void bb_msd_radix_sort(uint64_t *codes, uint64_t *perm, uint64_t n) {
    uint64_t *tmp_c = (uint64_t *)xeno_aligned_alloc(64, (size_t)n * sizeof(uint64_t));
    uint64_t *tmp_p = perm ? (uint64_t *)xeno_aligned_alloc(64, (size_t)n * sizeof(uint64_t)) : NULL;
    if (!tmp_c || (perm && !tmp_p)) {
        xeno_aligned_free(tmp_c);
        xeno_aligned_free(tmp_p);
        return;
    }

    /* 3 LSD passes on the top 24 bits [40..63] = stable MSD clustering */
    for (int pass = 0; pass < 3; pass++) {
        int shift = 40 + pass * 8;
        uint64_t cnt[256];
        memset(cnt, 0, sizeof(cnt));
        for (uint64_t i = 0; i < n; i++) cnt[(codes[i] >> shift) & 0xFFu]++;
        uint64_t off[256];
        uint64_t sum = 0;
        for (int b = 0; b < 256; b++) { off[b] = sum; sum += cnt[b]; }
        for (uint64_t i = 0; i < n; i++) {
            uint32_t k = (uint32_t)((codes[i] >> shift) & 0xFFu);
            uint64_t dst = off[k]++;
            tmp_c[dst] = codes[i];
            if (perm) tmp_p[dst] = perm[i];
        }
        memcpy(codes, tmp_c, (size_t)n * sizeof(uint64_t));
        if (perm) memcpy(perm, tmp_p, (size_t)n * sizeof(uint64_t));
    }

    xeno_aligned_free(tmp_c);
    xeno_aligned_free(tmp_p);
}

XPV4S_API xeno_bitbucket_t *xeno_bb_create(
    const uint64_t *codes, uint64_t n, int sort_msd, uint64_t *perm_out)
{
    if (!codes || n == 0) return NULL;
    xeno_bitbucket_t *bb = (xeno_bitbucket_t *)calloc(1, sizeof(xeno_bitbucket_t));
    if (!bb) return NULL;

    bb->n        = n;
    bb->n_chunks = (n + BB_CK_SIZE - 1) / BB_CK_SIZE;
    bb->n_sp     = (n + BB_SP_SIZE - 1) / BB_SP_SIZE;

    bb->codes  = (uint64_t   *)xeno_aligned_alloc(64, (size_t)n * sizeof(uint64_t));
    bb->chunks = (bb_block_t *)xeno_aligned_alloc(64, (size_t)bb->n_chunks * sizeof(bb_block_t));
    bb->sps    = (bb_block_t *)xeno_aligned_alloc(64, (size_t)bb->n_sp * sizeof(bb_block_t));
    if (!bb->codes || !bb->chunks || !bb->sps) {
        xeno_bb_destroy(bb);
        return NULL;
    }

    memcpy(bb->codes, codes, (size_t)n * sizeof(uint64_t));
    if (perm_out) {
        for (uint64_t i = 0; i < n; i++) perm_out[i] = i;
    }
    if (sort_msd) {
        bb_msd_radix_sort(bb->codes, perm_out, n);
    }

    #pragma omp parallel for schedule(static) if(bb->n_chunks >= 256)
    for (int64_t c = 0; c < (int64_t)bb->n_chunks; c++) {
        uint64_t t0 = (uint64_t)c * BB_CK_SIZE;
        uint64_t t1 = t0 + BB_CK_SIZE;
        if (t1 > n) t1 = n;
        bb_build_block(bb->codes, t0, t1, &bb->chunks[c]);
    }

    #pragma omp parallel for schedule(static) if(bb->n_sp >= 64)
    for (int64_t p = 0; p < (int64_t)bb->n_sp; p++) {
        uint64_t t0 = (uint64_t)p * BB_SP_SIZE;
        uint64_t t1 = t0 + BB_SP_SIZE;
        if (t1 > n) t1 = n;
        bb_build_block(bb->codes, t0, t1, &bb->sps[p]);
    }

    bb->total_bytes = (size_t)n * sizeof(uint64_t)
                    + (size_t)bb->n_chunks * sizeof(bb_block_t)
                    + (size_t)bb->n_sp * sizeof(bb_block_t);
    return bb;
}

XPV4S_API void xeno_bb_destroy(xeno_bitbucket_t *bb) {
    if (!bb) return;
    xeno_aligned_free(bb->codes);
    xeno_aligned_free(bb->chunks);
    xeno_aligned_free(bb->sps);
    free(bb);
}

XPV4S_API size_t xeno_bb_memory_bytes(const xeno_bitbucket_t *bb) {
    return bb ? bb->total_bytes : 0u;
}

XPV4S_API void xeno_bb_chunk_bounds(
    const xeno_bitbucket_t *bb, uint64_t chunk_id, const float Q[64],
    double *out_ub_bitmask, double *out_ub_hamming)
{
    if (!bb || !Q || chunk_id >= bb->n_chunks) return;
    bb_query_ctx_t ctx;
    bb_prepare_query(Q, &ctx);
    bb_eval_dual_ub(&ctx, &bb->chunks[chunk_id], out_ub_bitmask, out_ub_hamming, NULL);
}

XPV4S_API void xeno_bb_query_thermo(
    const xeno_bitbucket_t *bb, const float Q[64], double beta, double delta_cut,
    xeno_bb_result_t *out_res)
{
    if (!bb || !Q || !out_res) return;
    if (beta <= 0.0) beta = 1.0;

    bb_query_ctx_t ctx;
    bb_prepare_query(Q, &ctx);

    double *sp_ub = (double *)malloc((size_t)bb->n_sp * sizeof(double));
    if (!sp_ub) return;

    #pragma omp parallel for schedule(static) if(bb->n_sp >= 1024)
    for (int64_t p = 0; p < (int64_t)bb->n_sp; p++) {
        double ub = 0.0;
        bb_eval_dual_ub(&ctx, &bb->sps[p], NULL, NULL, &ub);
        sp_ub[p] = ub;
    }

    /* Phase 2 warmstart: probe best SP's best chunk */
    uint64_t best_p = 0;
    double best_pu = -1e300;
    for (uint64_t p = 0; p < bb->n_sp; p++) {
        if (sp_ub[p] > best_pu) { best_pu = sp_ub[p]; best_p = p; }
    }
    double m_best = -1e300;
    uint64_t best_idx = 0;
    {
        uint64_t c0 = best_p * BB_CK_PER_SP;
        uint64_t c1 = c0 + BB_CK_PER_SP;
        if (c1 > bb->n_chunks) c1 = bb->n_chunks;
        uint64_t bc = c0;
        double bcu = -1e300;
        for (uint64_t c = c0; c < c1; c++) {
            double cu = 0.0;
            bb_eval_dual_ub(&ctx, &bb->chunks[c], NULL, NULL, &cu);
            if (cu > bcu) { bcu = cu; bc = c; }
        }
        uint64_t t0 = bc * BB_CK_SIZE;
        uint64_t t1 = t0 + BB_CK_SIZE;
        if (t1 > bb->n) t1 = bb->n;
        for (uint64_t t = t0; t < t1; t++) {
            double sc = beta * bb_score_lut(&ctx, bb->codes[t]);
            if (sc > m_best) { m_best = sc; best_idx = t; }
        }
    }

    /* Phase 3 dual-bound branch-and-bound + Gibbs partition */
    double gm = m_best;
    double gl = 0.0;
    uint64_t ck_open = 0, sp_open = 0;

    for (uint64_t p = 0; p < bb->n_sp; p++) {
        if (beta * sp_ub[p] < gm - delta_cut) continue;
        sp_open++;
        uint64_t c0 = p * BB_CK_PER_SP;
        uint64_t c1 = c0 + BB_CK_PER_SP;
        if (c1 > bb->n_chunks) c1 = bb->n_chunks;
        for (uint64_t c = c0; c < c1; c++) {
            double ub_c = 0.0;
            bb_eval_dual_ub(&ctx, &bb->chunks[c], NULL, NULL, &ub_c);
            if (beta * ub_c < gm - delta_cut) continue;
            ck_open++;
            uint64_t t0 = c * BB_CK_SIZE;
            uint64_t t1 = t0 + BB_CK_SIZE;
            if (t1 > bb->n) t1 = bb->n;
            for (uint64_t t = t0; t < t1; t++) {
                double sc = beta * bb_score_lut(&ctx, bb->codes[t]);
                if (sc > m_best) { m_best = sc; best_idx = t; }
                if (sc > gm) {
                    gl *= exp(gm - sc);
                    gm = sc;
                }
                gl += exp(sc - gm);
            }
        }
    }

    free(sp_ub);
    out_res->best_idx      = best_idx;
    out_res->max_score     = m_best;
    out_res->log_z         = (gl > 0.0) ? (gm + log(gl)) : gm;
    out_res->chunks_opened = ck_open;
    out_res->chunks_total  = bb->n_chunks;
    out_res->sp_opened     = sp_open;
    out_res->sp_total      = bb->n_sp;
}

XPV4S_API void xeno_bb_entropy_certificate(
    const xeno_bitbucket_t *bb, xeno_bb_entropy_cert_t *out_cert)
{
    if (!out_cert) return;
    memset(out_cert, 0, sizeof(*out_cert));
    if (!bb || bb->n_chunks == 0 || bb->n_sp == 0) return;

    double sum_sp = 0.0, sum_ck = 0.0;
    for (uint64_t p = 0; p < bb->n_sp; p++) {
        sum_sp += (double)popcnt64(bb->sps[p].or_mask ^ bb->sps[p].and_mask);
    }
    for (uint64_t c = 0; c < bb->n_chunks; c++) {
        sum_ck += (double)popcnt64(bb->chunks[c].or_mask ^ bb->chunks[c].and_mask);
    }
    out_cert->avg_free_bits_sp    = sum_sp / (double)bb->n_sp;
    out_cert->avg_free_bits_chunk = sum_ck / (double)bb->n_chunks;
    out_cert->delta_h_bits        = out_cert->avg_free_bits_sp - out_cert->avg_free_bits_chunk;

    /* Compare against MSD-sorted uniform-entropy floor (64 - log2(n_chunks)). */
    double unif_floor = 64.0 - log2((double)bb->n_chunks);
    if (unif_floor < 0.0) unif_floor = 0.0;
    out_cert->recommend_bb = (out_cert->avg_free_bits_chunk < unif_floor - 3.0) ? 1 : 0;
}

XPV4S_API void xeno_bb_query_thermo_auto(
    const xeno_bitbucket_t *bb, const float Q[64], double beta, double delta_cut,
    xeno_bb_result_t *out_res, int *used_bb_out)
{
    if (!bb || !Q || !out_res) return;
    xeno_bb_entropy_cert_t cert;
    xeno_bb_entropy_certificate(bb, &cert);
    if (cert.recommend_bb) {
        if (used_bb_out) *used_bb_out = 1;
        xeno_bb_query_thermo(bb, Q, beta, delta_cut, out_res);
        return;
    }

    if (used_bb_out) *used_bb_out = 0;
    if (beta <= 0.0) beta = 1.0;

    bb_query_ctx_t ctx;
    bb_prepare_query(Q, &ctx);

    double m_best = -1e300;
    uint64_t best_idx = 0;
    for (uint64_t t = 0; t < bb->n; t++) {
        double sc = beta * bb_score_lut(&ctx, bb->codes[t]);
        if (sc > m_best) {
            m_best = sc;
            best_idx = t;
        }
    }
    double gl = 0.0;
    for (uint64_t t = 0; t < bb->n; t++) {
        double sc = beta * bb_score_lut(&ctx, bb->codes[t]);
        gl += exp(sc - m_best);
    }

    out_res->best_idx      = best_idx;
    out_res->max_score     = m_best;
    out_res->log_z         = (gl > 0.0) ? (m_best + log(gl)) : m_best;
    out_res->chunks_opened = bb->n_chunks;
    out_res->chunks_total  = bb->n_chunks;
    out_res->sp_opened     = bb->n_sp;
    out_res->sp_total      = bb->n_sp;
}

/* ============================================================================
 * 2. XENO-GIGA-1B (1-Byte Residual Lattice + 256-Bit Presence Mask + Histogram)
 * ============================================================================ */

struct xeno_giga_ivf {
    int       dim;
    uint32_t  n_buckets;
    uint64_t  n_total;
    float    *centroids;    /* [n_buckets * dim] */
    float    *codebook;     /* [256 * dim] */
    uint32_t *bkt_offsets;  /* [n_buckets + 1] */
    uint64_t *masks;        /* [n_buckets * 4] 256-bit presence mask per bucket */
    uint8_t  *codes;        /* [n_total] 1 byte per vector */
};

XPV4S_API xeno_giga_ivf_t *xeno_giga_create(
    const float *centroids, uint32_t n_buckets, const uint32_t *bucket_sizes,
    const uint8_t *codes_packed, const float *residual_codebook, int dim)
{
    if (!centroids || !bucket_sizes || !codes_packed || !residual_codebook || n_buckets == 0 || dim <= 0)
        return NULL;

    xeno_giga_ivf_t *g = (xeno_giga_ivf_t *)calloc(1, sizeof(xeno_giga_ivf_t));
    if (!g) return NULL;
    g->dim       = dim;
    g->n_buckets = n_buckets;

    uint64_t tot = 0;
    for (uint32_t b = 0; b < n_buckets; b++) tot += bucket_sizes[b];
    g->n_total = tot;

    g->centroids   = (float    *)xeno_aligned_alloc(64, (size_t)n_buckets * (size_t)dim * sizeof(float));
    g->codebook    = (float    *)xeno_aligned_alloc(64, 256u * (size_t)dim * sizeof(float));
    g->bkt_offsets = (uint32_t *)xeno_aligned_alloc(64, (size_t)(n_buckets + 1u) * sizeof(uint32_t));
    g->masks       = (uint64_t *)xeno_aligned_alloc(64, (size_t)n_buckets * 4u * sizeof(uint64_t));
    g->codes       = (uint8_t  *)xeno_aligned_alloc(64, (size_t)tot);

    if (!g->centroids || !g->codebook || !g->bkt_offsets || !g->masks || !g->codes) {
        xeno_giga_destroy(g);
        return NULL;
    }

    memcpy(g->centroids, centroids, (size_t)n_buckets * (size_t)dim * sizeof(float));
    memcpy(g->codebook, residual_codebook, 256u * (size_t)dim * sizeof(float));
    memcpy(g->codes, codes_packed, (size_t)tot);
    memset(g->masks, 0, (size_t)n_buckets * 4u * sizeof(uint64_t));

    uint32_t off = 0;
    for (uint32_t b = 0; b < n_buckets; b++) {
        g->bkt_offsets[b] = off;
        uint32_t sz = bucket_sizes[b];
        uint64_t *m = g->masks + (size_t)b * 4u;
        for (uint32_t i = 0; i < sz; i++) {
            uint8_t c = codes_packed[off + i];
            m[c >> 6] |= (1ULL << (c & 63u));
        }
        off += sz;
    }
    g->bkt_offsets[n_buckets] = off;
    return g;
}

XPV4S_API void xeno_giga_destroy(xeno_giga_ivf_t *g) {
    if (!g) return;
    xeno_aligned_free(g->centroids);
    xeno_aligned_free(g->codebook);
    xeno_aligned_free(g->bkt_offsets);
    xeno_aligned_free(g->masks);
    xeno_aligned_free(g->codes);
    free(g);
}

XPV4S_API size_t xeno_giga_code_bytes(const xeno_giga_ivf_t *g) {
    return g ? (size_t)g->n_total : 0u;
}

XPV4S_API void xeno_giga_query_thermo(
    const xeno_giga_ivf_t *g, const float *Q, double beta, double delta_cut,
    xeno_giga_result_t *out_res)
{
    if (!g || !Q || !out_res) return;
    if (beta <= 0.0) beta = 1.0;

    int dim = g->dim;
    /* 1. Precompute f_dot[256] = <Q, F_c> once per query */
    double f_dot[256];
    for (int c = 0; c < 256; c++) {
        const float *fc = g->codebook + (size_t)c * (size_t)dim;
        double d = 0.0;
        for (int j = 0; j < dim; j++) d += (double)Q[j] * (double)fc[j];
        f_dot[c] = d;
    }

    uint32_t nb = g->n_buckets;
    double  *bkt_max = (double  *)malloc((size_t)nb * sizeof(double));
    double  *bkt_cs  = (double  *)malloc((size_t)nb * sizeof(double));
    uint8_t *bkt_bc  = (uint8_t *)malloc((size_t)nb * sizeof(uint8_t));
    if (!bkt_max || !bkt_cs || !bkt_bc) {
        free(bkt_max); free(bkt_cs); free(bkt_bc);
        return;
    }

    /* 2. Exact bucket maxima via _tzcnt / ctz64 over 256-bit presence mask */
    #pragma omp parallel for schedule(static) if(nb >= 1024)
    for (int64_t b = 0; b < (int64_t)nb; b++) {
        const float *cb = g->centroids + (size_t)b * (size_t)dim;
        double cs = 0.0;
        for (int j = 0; j < dim; j++) cs += (double)Q[j] * (double)cb[j];
        bkt_cs[b] = cs;

        double best_fd = -1e300;
        uint8_t best_c = 0;
        const uint64_t *m = g->masks + (size_t)b * 4u;
        for (int w = 0; w < 4; w++) {
            uint64_t bits = m[w];
            while (bits) {
                int bit = ctz64(bits);
                uint8_t c = (uint8_t)((w << 6) | bit);
                if (f_dot[c] > best_fd) { best_fd = f_dot[c]; best_c = c; }
                bits &= bits - 1ULL;
            }
        }
        bkt_max[b] = (g->bkt_offsets[b + 1] > g->bkt_offsets[b]) ? (beta * (cs + best_fd)) : -1e300;
        bkt_bc[b]  = best_c;
    }

    double m_best = -1e300;
    uint64_t best_b = 0;
    uint8_t  best_c = 0;
    for (uint32_t b = 0; b < nb; b++) {
        if (bkt_max[b] > m_best) {
            m_best = bkt_max[b];
            best_b = b;
            best_c = bkt_bc[b];
        }
    }

    /* 3. O(256)-exp Histogram Softmax over surviving buckets */
    double gl = 0.0;
    uint64_t buckets_opened = 0;
    uint64_t exp_saved = 0;

    for (uint32_t b = 0; b < nb; b++) {
        uint32_t off = g->bkt_offsets[b];
        uint32_t end = g->bkt_offsets[b + 1];
        uint32_t sz  = end - off;
        if (sz == 0) continue;
        if (bkt_max[b] < m_best - delta_cut) {
            exp_saved += sz;
            continue;
        }
        buckets_opened++;

        uint32_t hist[256];
        memset(hist, 0, sizeof(hist));
        const uint8_t *bcodes = g->codes + off;
        for (uint32_t i = 0; i < sz; i++) {
            hist[bcodes[i]]++;
        }

        double cs = bkt_cs[b];
        const uint64_t *m = g->masks + (size_t)b * 4u;
        uint32_t active_exp = 0;
        for (int w = 0; w < 4; w++) {
            uint64_t bits = m[w];
            while (bits) {
                int bit = ctz64(bits);
                uint8_t c = (uint8_t)((w << 6) | bit);
                double sc = beta * (cs + f_dot[c]);
                gl += (double)hist[c] * exp(sc - m_best);
                active_exp++;
                bits &= bits - 1ULL;
            }
        }
        if (sz > active_exp) exp_saved += (sz - active_exp);
    }

    free(bkt_max);
    free(bkt_cs);
    free(bkt_bc);

    out_res->best_bucket     = best_b;
    out_res->best_code       = best_c;
    out_res->max_score       = m_best;
    out_res->log_z           = (gl > 0.0) ? (m_best + log(gl)) : m_best;
    out_res->buckets_opened  = buckets_opened;
    out_res->buckets_total   = nb;
    out_res->exp_evals_saved = exp_saved;
}

XPV4S_API void xeno_giga_entropy_certificate(
    const xeno_giga_ivf_t *g, xeno_giga_entropy_cert_t *out_cert)
{
    if (!out_cert) return;
    memset(out_cert, 0, sizeof(*out_cert));
    if (!g || g->n_buckets == 0) return;

    double sum_log2 = 0.0, sum_dens = 0.0;
    uint64_t non_empty = 0;
    for (uint32_t b = 0; b < g->n_buckets; b++) {
        uint64_t bsz = (uint64_t)(g->bkt_offsets[b + 1u] - g->bkt_offsets[b]);
        if (bsz == 0) continue;
        const uint64_t *mb = g->masks + (size_t)b * 4u;
        int supp = popcnt64(mb[0]) + popcnt64(mb[1]) + popcnt64(mb[2]) + popcnt64(mb[3]);
        if (supp < 1) supp = 1;
        sum_log2 += log2((double)supp);
        sum_dens += (double)bsz / (double)supp;
        non_empty++;
    }
    if (non_empty == 0) return;
    out_cert->avg_support_log2    = sum_log2 / (double)non_empty;
    out_cert->avg_density         = sum_dens / (double)non_empty;
    out_cert->recommend_histogram = (out_cert->avg_density >= 2.0) ? 1 : 0;
}

XPV4S_API void xeno_giga_query_thermo_auto(
    const xeno_giga_ivf_t *g, const float *Q, double beta, double delta_cut,
    xeno_giga_result_t *out_res, int *used_histogram_out)
{
    if (!g || !Q || !out_res) return;
    xeno_giga_entropy_cert_t cert;
    xeno_giga_entropy_certificate(g, &cert);
    if (cert.recommend_histogram) {
        if (used_histogram_out) *used_histogram_out = 1;
        xeno_giga_query_thermo(g, Q, beta, delta_cut, out_res);
        return;
    }

    if (used_histogram_out) *used_histogram_out = 0;
    if (beta <= 0.0) beta = 1.0;

    int dim = g->dim;
    double f_dot[256];
    for (int c = 0; c < 256; c++) {
        const float *fc = g->codebook + (size_t)c * (size_t)dim;
        double d = 0.0;
        for (int j = 0; j < dim; j++) d += (double)Q[j] * (double)fc[j];
        f_dot[c] = d;
    }

    uint32_t nb = g->n_buckets;
    double  *bkt_max = (double  *)malloc((size_t)nb * sizeof(double));
    double  *bkt_cs  = (double  *)malloc((size_t)nb * sizeof(double));
    uint8_t *bkt_bc  = (uint8_t *)malloc((size_t)nb * sizeof(uint8_t));
    if (!bkt_max || !bkt_cs || !bkt_bc) {
        free(bkt_max); free(bkt_cs); free(bkt_bc);
        return;
    }

    #pragma omp parallel for schedule(static) if(nb >= 1024)
    for (int64_t b = 0; b < (int64_t)nb; b++) {
        const float *cb = g->centroids + (size_t)b * (size_t)dim;
        double cs = 0.0;
        for (int j = 0; j < dim; j++) cs += (double)Q[j] * (double)cb[j];
        bkt_cs[b] = cs;

        double best_fd = -1e300;
        uint8_t best_c = 0;
        const uint64_t *m = g->masks + (size_t)b * 4u;
        for (int w = 0; w < 4; w++) {
            uint64_t bits = m[w];
            while (bits) {
                int bit = ctz64(bits);
                uint8_t c = (uint8_t)((w << 6) | bit);
                if (f_dot[c] > best_fd) { best_fd = f_dot[c]; best_c = c; }
                bits &= bits - 1ULL;
            }
        }
        bkt_max[b] = (g->bkt_offsets[b + 1] > g->bkt_offsets[b]) ? (beta * (cs + best_fd)) : -1e300;
        bkt_bc[b]  = best_c;
    }

    double m_best = -1e300;
    uint64_t best_b = 0;
    uint8_t  best_c = 0;
    for (uint32_t b = 0; b < nb; b++) {
        if (bkt_max[b] > m_best) {
            m_best = bkt_max[b];
            best_b = b;
            best_c = bkt_bc[b];
        }
    }

    double gl = 0.0;
    uint64_t buckets_opened = 0;
    uint64_t exp_saved = 0;
    for (uint32_t b = 0; b < nb; b++) {
        uint32_t off = g->bkt_offsets[b];
        uint32_t end = g->bkt_offsets[b + 1];
        uint32_t sz  = end - off;
        if (sz == 0) continue;
        if (bkt_max[b] < m_best - delta_cut) {
            exp_saved += sz;
            continue;
        }
        buckets_opened++;
        double cs = bkt_cs[b];
        const uint8_t *bcodes = g->codes + off;
        for (uint32_t i = 0; i < sz; i++) {
            double sc = beta * (cs + f_dot[bcodes[i]]);
            gl += exp(sc - m_best);
        }
    }

    free(bkt_max);
    free(bkt_cs);
    free(bkt_bc);

    out_res->best_bucket     = best_b;
    out_res->best_code       = best_c;
    out_res->max_score       = m_best;
    out_res->log_z           = (gl > 0.0) ? (m_best + log(gl)) : m_best;
    out_res->buckets_opened  = buckets_opened;
    out_res->buckets_total   = nb;
    out_res->exp_evals_saved = exp_saved;
}

/* ============================================================================
 * 3. XENO-TRILLION-40Q (Kronecker Two-Halves Bilinear Dual-Bounds up to 40Q)
 * ============================================================================ */

#define K40_MAX_CUT  32
#define K40_CK_SZ    16
#define K40_SP_SZ    256
#define K40_MAC_SZ   4096

typedef struct {
    double   E;
    uint32_t mask;
} k40_state_t;

typedef struct {
    double E_min;
    double E_max;
    float  L[K40_MAX_CUT];
    float  U[K40_MAX_CUT];
    float  mu[K40_MAX_CUT];
    float  mu_norm2;
    float  R_B;
} k40_block_t;

typedef struct {
    int          n_spins;
    int          d_cut;
    int          n_states;
    int          n_ck;
    int          n_sp;
    int          n_mac;
    k40_state_t *states;  /* sorted ascending by internal E */
    float       *feats;   /* [n_states * d_cut] */
    k40_block_t *ck;
    k40_block_t *sp;
    k40_block_t *mac;
} k40_half_t;

static int cmp_k40_state(const void *a, const void *b) {
    double ea = ((const k40_state_t *)a)->E;
    double eb = ((const k40_state_t *)b)->E;
    return (ea < eb) ? -1 : (ea > eb ? 1 : 0);
}

static void k40_build_block(
    const k40_state_t *states, const float *feats, int i0, int i1, int d_cut, k40_block_t *blk)
{
    double emin = states[i0].E, emax = states[i0].E;
    double sum[K40_MAX_CUT];
    for (int d = 0; d < d_cut; d++) {
        float v = feats[(size_t)i0 * (size_t)d_cut + (size_t)d];
        blk->L[d] = v;
        blk->U[d] = v;
        sum[d] = 0.0;
    }
    for (int i = i0; i < i1; i++) {
        if (states[i].E < emin) emin = states[i].E;
        if (states[i].E > emax) emax = states[i].E;
        const float *f = feats + (size_t)i * (size_t)d_cut;
        for (int d = 0; d < d_cut; d++) {
            float v = f[d];
            if (v < blk->L[d]) blk->L[d] = v;
            if (v > blk->U[d]) blk->U[d] = v;
            sum[d] += (double)v;
        }
    }
    double inv_c = 1.0 / (double)(i1 - i0);
    double mn2 = 0.0;
    for (int d = 0; d < d_cut; d++) {
        float m = (float)(sum[d] * inv_c);
        blk->mu[d] = m;
        mn2 += (double)m * (double)m;
    }
    blk->mu_norm2 = (float)sqrt(mn2);
    double max_r2 = 0.0;
    for (int i = i0; i < i1; i++) {
        const float *f = feats + (size_t)i * (size_t)d_cut;
        double r2 = 0.0;
        for (int d = 0; d < d_cut; d++) {
            double df = (double)f[d] - (double)blk->mu[d];
            r2 += df * df;
        }
        if (r2 > max_r2) max_r2 = r2;
    }
    blk->E_min = emin;
    blk->E_max = emax;
    blk->R_B   = (float)(sqrt(max_r2) * 1.00001);
}

static inline double k40_bilinear_lb(const k40_block_t *A, const k40_block_t *B, int d_cut) {
    /* Conjunction max(LB_box, LB_ball) of <Phi_A, Psi_B> */
    double lb_box = 0.0;
    double dot_mu = 0.0;
    for (int d = 0; d < d_cut; d++) {
        double p0 = (double)A->L[d] * (double)B->L[d];
        double p1 = (double)A->L[d] * (double)B->U[d];
        double p2 = (double)A->U[d] * (double)B->L[d];
        double p3 = (double)A->U[d] * (double)B->U[d];
        double m = p0 < p1 ? p0 : p1;
        if (p2 < m) m = p2;
        if (p3 < m) m = p3;
        lb_box += m;
        dot_mu += (double)A->mu[d] * (double)B->mu[d];
    }
    double lb_ball = dot_mu
                   - (double)A->mu_norm2 * (double)B->R_B
                   - (double)B->mu_norm2 * (double)A->R_B
                   - (double)A->R_B * (double)B->R_B;
    double lb_cross = (lb_box > lb_ball) ? lb_box : lb_ball;
    return A->E_min + B->E_min + lb_cross - 1e-6;
}

static int k40_build_half(
    int n_spins, int offset, const float *h,
    int n_in_edges, const int *eu, const int *ev, const float *eJ,
    int d_cut, const int *cut_spins, const float *cut_scale, int sort_states, k40_half_t *half)
{
    int ns = 1 << n_spins;
    half->n_spins  = n_spins;
    half->d_cut    = d_cut;
    half->n_states = ns;
    half->n_ck     = (ns + K40_CK_SZ - 1) / K40_CK_SZ;
    half->n_sp     = (ns + K40_SP_SZ - 1) / K40_SP_SZ;
    half->n_mac    = (ns + K40_MAC_SZ - 1) / K40_MAC_SZ;

    half->states = (k40_state_t *)malloc((size_t)ns * sizeof(k40_state_t));
    half->feats  = d_cut ? (float *)malloc((size_t)ns * (size_t)d_cut * sizeof(float)) : NULL;
    half->ck     = (k40_block_t *)malloc((size_t)half->n_ck  * sizeof(k40_block_t));
    half->sp     = (k40_block_t *)malloc((size_t)half->n_sp  * sizeof(k40_block_t));
    half->mac    = (k40_block_t *)malloc((size_t)half->n_mac * sizeof(k40_block_t));
    if (!half->states || (d_cut && !half->feats) || !half->ck || !half->sp || !half->mac) return -1;

    #pragma omp parallel for schedule(static) if(ns >= 4096)
    for (int st = 0; st < ns; st++) {
        double E = 0.0;
        for (int i = 0; i < n_spins; i++) {
            double s = ((st >> i) & 1) ? 1.0 : -1.0;
            E += (double)h[offset + i] * s;
        }
        for (int e = 0; e < n_in_edges; e++) {
            double su = ((st >> eu[e]) & 1) ? 1.0 : -1.0;
            double sv = ((st >> ev[e]) & 1) ? 1.0 : -1.0;
            E += (double)eJ[e] * su * sv;
        }
        half->states[st].E    = E;
        half->states[st].mask = (uint32_t)st;
    }

    if (sort_states) qsort(half->states, (size_t)ns, sizeof(k40_state_t), cmp_k40_state);

    if (d_cut > 0) {
        #pragma omp parallel for schedule(static) if(ns >= 4096)
        for (int idx = 0; idx < ns; idx++) {
            uint32_t st = half->states[idx].mask;
            float *f = half->feats + (size_t)idx * (size_t)d_cut;
            for (int c = 0; c < d_cut; c++) {
                float s = ((st >> cut_spins[c]) & 1u) ? 1.0f : -1.0f;
                f[c] = cut_scale ? (cut_scale[c] * s) : s;
            }
        }
    }

    #pragma omp parallel for schedule(static) if(half->n_ck >= 256)
    for (int c = 0; c < half->n_ck; c++) {
        int i0 = c * K40_CK_SZ;
        int i1 = i0 + K40_CK_SZ;
        if (i1 > ns) i1 = ns;
        k40_build_block(half->states, half->feats, i0, i1, d_cut, &half->ck[c]);
    }
    for (int p = 0; p < half->n_sp; p++) {
        int i0 = p * K40_SP_SZ;
        int i1 = i0 + K40_SP_SZ;
        if (i1 > ns) i1 = ns;
        k40_build_block(half->states, half->feats, i0, i1, d_cut, &half->sp[p]);
    }
    for (int m = 0; m < half->n_mac; m++) {
        int i0 = m * K40_MAC_SZ;
        int i1 = i0 + K40_MAC_SZ;
        if (i1 > ns) i1 = ns;
        k40_build_block(half->states, half->feats, i0, i1, d_cut, &half->mac[m]);
    }
    return 0;
}

static void k40_free_half(k40_half_t *half) {
    free(half->states);
    free(half->feats);
    free(half->ck);
    free(half->sp);
    free(half->mac);
}

XPV4S_API int xeno_kronecker_ising_solve(
    int nA, int nB, const float *h, int n_edges,
    const int *edge_u, const int *edge_v, const float *edge_J,
    double beta, double delta_cut, xeno_kronecker_res_t *out_res)
{
    if (!h || !out_res || nA < 1 || nA > 20 || nB < 1 || nB > 20) return -1;
    if (beta <= 0.0) beta = 1.0;

    int a_u[256], a_v[256]; float a_J[256]; int na_e = 0;
    int b_u[256], b_v[256]; float b_J[256]; int nb_e = 0;
    int c_a[K40_MAX_CUT], c_b[K40_MAX_CUT]; float c_J[K40_MAX_CUT]; int d_cut = 0;

    for (int e = 0; e < n_edges; e++) {
        int u = edge_u[e], v = edge_v[e];
        if (u == v) continue;
        if (u < nA && v < nA) {
            if (na_e < 256) { a_u[na_e] = u; a_v[na_e] = v; a_J[na_e] = edge_J[e]; na_e++; }
        } else if (u >= nA && v >= nA) {
            if (nb_e < 256) { b_u[nb_e] = u - nA; b_v[nb_e] = v - nA; b_J[nb_e] = edge_J[e]; nb_e++; }
        } else {
            int sa = (u < nA) ? u : v;
            int sb = (u < nA) ? (v - nA) : (u - nA);
            if (d_cut >= K40_MAX_CUT) return -2;
            c_a[d_cut] = sa;
            c_b[d_cut] = sb;
            c_J[d_cut] = edge_J[e];
            d_cut++;
        }
    }

    k40_half_t A = {0}, B = {0};
    if (k40_build_half(nA, 0,  h, na_e, a_u, a_v, a_J, d_cut, c_a, c_J,  1, &A) != 0 ||
        k40_build_half(nB, nA, h, nb_e, b_u, b_v, b_J, d_cut, c_b, NULL, 1, &B) != 0) {
        k40_free_half(&A); k40_free_half(&B);
        return -3;
    }

    /* Phase 1: Warmstart E_best from top sorted macro pair (ma=0, mb=0) -> top chunks */
    double E_best = 1e300;
    uint64_t best_mask = 0;
    {
        int na_probe = A.n_states < 64 ? A.n_states : 64;
        int nb_probe = B.n_states < 64 ? B.n_states : 64;
        for (int ia = 0; ia < na_probe; ia++) {
            const float *fa = d_cut ? (A.feats + (size_t)ia * (size_t)d_cut) : NULL;
            double ea = A.states[ia].E;
            for (int ib = 0; ib < nb_probe; ib++) {
                const float *fb = d_cut ? (B.feats + (size_t)ib * (size_t)d_cut) : NULL;
                double cross = 0.0;
                for (int d = 0; d < d_cut; d++) cross += (double)fa[d] * (double)fb[d];
                double Et = ea + B.states[ib].E + cross;
                if (Et < E_best) {
                    E_best = Et;
                    best_mask = ((uint64_t)B.states[ib].mask << nA) | (uint64_t)A.states[ia].mask;
                }
            }
        }
    }

    /* Phase 2: Two-pass 4-level Kronecker branch-and-bound:
     *   Pass 1 resolves exact global ground state E_best with tight pruning E_best.
     *   Pass 2 evaluates all chunk pairs inside thermal window LB <= E_best + delta_cut/beta for exact ln Z! */
    double margin_E = (delta_cut > 0.0) ? (delta_cut / beta) : 0.0;
    uint64_t chunk_pairs_eval = 0;
    uint64_t macro_pruned = 0;
    double gm = -beta * E_best;
    double gl = 0.0, e_acc = 0.0;
    double mass_out_bound = 0.0;   /* upper bound on excluded Boltzmann mass (pass 1), rel. gm0 */
    uint64_t n_excl_window = 0ULL; /* states skipped by the frozen window edge */

    for (int pass = 0; pass < 2; pass++) {
        if (pass == 1 && delta_cut <= 0.0) break;
        double e_cut = (pass == 0) ? E_best : (E_best + margin_E);
        double E_ref = E_best;   /* frozen window edge for pass 1 (logZ bound soundness) */
        if (pass == 1) {
            gm = -beta * E_best;
            gl = 0.0;
            e_acc = 0.0;
            chunk_pairs_eval = 0;
            macro_pruned = 0;
            mass_out_bound = 0.0;
            n_excl_window = 0ULL;
        }

        for (int ma = 0; ma < A.n_mac; ma++) {
            for (int mb = 0; mb < B.n_mac; mb++) {
                double lb_mac = k40_bilinear_lb(&A.mac[ma], &B.mac[mb], d_cut);
                if (lb_mac > e_cut) {
                    macro_pruned++;
                    if (pass == 1) {
                        int64_t cA = A.n_states - ma * K40_MAC_SZ; if (cA > K40_MAC_SZ) cA = K40_MAC_SZ; if (cA < 0) cA = 0;
                        int64_t cB = B.n_states - mb * K40_MAC_SZ; if (cB > K40_MAC_SZ) cB = K40_MAC_SZ; if (cB < 0) cB = 0;
                        mass_out_bound += (double)cA * (double)cB * exp(beta * (E_ref - lb_mac));
                    }
                    continue;
                }

                int pa0 = ma * (K40_MAC_SZ / K40_SP_SZ), pa1 = pa0 + (K40_MAC_SZ / K40_SP_SZ);
                if (pa1 > A.n_sp) pa1 = A.n_sp;
                int pb0 = mb * (K40_MAC_SZ / K40_SP_SZ), pb1 = pb0 + (K40_MAC_SZ / K40_SP_SZ);
                if (pb1 > B.n_sp) pb1 = B.n_sp;

                for (int pa = pa0; pa < pa1; pa++) {
                    for (int pb = pb0; pb < pb1; pb++) {
                        double lb_sp = k40_bilinear_lb(&A.sp[pa], &B.sp[pb], d_cut);
                        if (lb_sp > e_cut) {
                            if (pass == 1) {
                                int64_t cA = A.n_states - pa * K40_SP_SZ; if (cA > K40_SP_SZ) cA = K40_SP_SZ; if (cA < 0) cA = 0;
                                int64_t cB = B.n_states - pb * K40_SP_SZ; if (cB > K40_SP_SZ) cB = K40_SP_SZ; if (cB < 0) cB = 0;
                                mass_out_bound += (double)cA * (double)cB * exp(beta * (E_ref - lb_sp));
                            }
                            continue;
                        }

                        int ca0 = pa * (K40_SP_SZ / K40_CK_SZ), ca1 = ca0 + (K40_SP_SZ / K40_CK_SZ);
                        if (ca1 > A.n_ck) ca1 = A.n_ck;
                        int cb0 = pb * (K40_SP_SZ / K40_CK_SZ), cb1 = cb0 + (K40_SP_SZ / K40_CK_SZ);
                        if (cb1 > B.n_ck) cb1 = B.n_ck;

                        for (int ca = ca0; ca < ca1; ca++) {
                            for (int cb = cb0; cb < cb1; cb++) {
                                double lb_ck = k40_bilinear_lb(&A.ck[ca], &B.ck[cb], d_cut);
                                if (lb_ck > e_cut) {
                                    if (pass == 1) {
                                        int64_t cA = A.n_states - ca * K40_CK_SZ; if (cA > K40_CK_SZ) cA = K40_CK_SZ; if (cA < 0) cA = 0;
                                        int64_t cB = B.n_states - cb * K40_CK_SZ; if (cB > K40_CK_SZ) cB = K40_CK_SZ; if (cB < 0) cB = 0;
                                        mass_out_bound += (double)cA * (double)cB * exp(beta * (E_ref - lb_ck));
                                    }
                                    continue;
                                }

                                chunk_pairs_eval++;
                                int ia0 = ca * K40_CK_SZ, ia1 = ia0 + K40_CK_SZ;
                                if (ia1 > A.n_states) ia1 = A.n_states;
                                int ib0 = cb * K40_CK_SZ, ib1 = ib0 + K40_CK_SZ;
                                if (ib1 > B.n_states) ib1 = B.n_states;

                                for (int ia = ia0; ia < ia1; ia++) {
                                    const float *fa = d_cut ? (A.feats + (size_t)ia * (size_t)d_cut) : NULL;
                                    double ea = A.states[ia].E;
                                    for (int ib = ib0; ib < ib1; ib++) {
                                        const float *fb = d_cut ? (B.feats + (size_t)ib * (size_t)d_cut) : NULL;
                                        double cross = 0.0;
                                        for (int d = 0; d < d_cut; d++) cross += (double)fa[d] * (double)fb[d];
                                        double Et = ea + B.states[ib].E + cross;
                                        if (Et < E_best) {
                                            E_best = Et;
                                            best_mask = ((uint64_t)B.states[ib].mask << nA) | (uint64_t)A.states[ia].mask;
                                            if (pass == 0) e_cut = E_best;
                                        }
                                        if (pass == 1 && Et <= e_cut) {
                                            double sc = -beta * Et;
                                            if (sc > gm) {
                                                double r = exp(gm - sc);
                                                gl *= r; e_acc *= r;
                                                gm = sc;
                                            }
                                            double w = exp(sc - gm);
                                            gl += w;
                                            e_acc += w * Et;
                                        } else if (pass == 1) {
                                            n_excl_window++;   /* Et > frozen window edge e_cut */
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    double log_z = (gl > 0.0) ? (gm + log(gl)) : gm;
    double F = -log_z / beta;
    double E_bar = (gl > 0.0) ? (e_acc / gl) : E_best;
    double S = beta * (E_bar - F);
    if (S < 0.0) S = 0.0;

    /* Published truncated-mass bound: every excluded state (bound-pruned region or outside the
     * frozen window edge e_cut) has sc < gm0 - delta_cut <= gm - delta_cut, so its weight relative
     * to the final normalization is < exp(-delta_cut); region refinements use lb per region.
     * logZ_true in [log_z, log_z + logz_err_bound]. Full Gibbs (delta_cut = DBL_MAX) gives 0. */
    double mob = mass_out_bound + (double)n_excl_window * exp(-delta_cut);
    double logz_err_bound = (gl > 0.0) ? log1p(mob / gl) : HUGE_VAL;

    out_res->min_energy         = E_best;
    out_res->best_spins_mask    = best_mask;
    out_res->log_z              = log_z;
    out_res->logz_err_bound     = logz_err_bound;
    out_res->omega_eff          = exp(S);
    out_res->chunk_pairs_eval   = chunk_pairs_eval;
    out_res->chunk_pairs_total  = (uint64_t)A.n_ck * (uint64_t)B.n_ck;
    out_res->macro_pairs_pruned = macro_pruned;

    k40_free_half(&A);
    k40_free_half(&B);
    return 0;
}

/* ============================================================================
 * 4. TOP10 E9+E1 Synergy: Per-Head KV Effective-Rank & Adaptive Bit Profiler
 * ============================================================================ */

XPV4S_API int xeno_kv_profile_head_rank(
    const float *K_head, int n_tokens, int dim, double target_mse_per_coord,
    xeno_kv_rank_info_t *out_info)
{
    if (!K_head || !out_info || n_tokens <= 1 || dim <= 0 || dim > 256) return -1;
    if (target_mse_per_coord <= 0.0) target_mse_per_coord = 1e-4;

    double mean[256] = {0};
    for (int t = 0; t < n_tokens; t++) {
        const float *kt = K_head + (size_t)t * (size_t)dim;
        for (int d = 0; d < dim; d++) mean[d] += (double)kt[d];
    }
    for (int d = 0; d < dim; d++) mean[d] /= (double)n_tokens;

    /* Centered covariance matrix Sigma = (1/(n-1)) X_c^T X_c [dim x dim] */
    double *Cov = (double *)calloc((size_t)dim * (size_t)dim, sizeof(double));
    double *U   = (double *)malloc((size_t)dim * (size_t)dim * sizeof(double));
    double *S   = (double *)malloc((size_t)dim * sizeof(double));
    double *V   = (double *)malloc((size_t)dim * (size_t)dim * sizeof(double));
    if (!Cov || !U || !S || !V) { free(Cov); free(U); free(S); free(V); return -2; }

    double inv_nm1 = 1.0 / (double)(n_tokens - 1);
    for (int t = 0; t < n_tokens; t++) {
        const float *kt = K_head + (size_t)t * (size_t)dim;
        for (int i = 0; i < dim; i++) {
            double xi = (double)kt[i] - mean[i];
            for (int j = i; j < dim; j++) {
                Cov[(size_t)i * (size_t)dim + (size_t)j] += xi * ((double)kt[j] - mean[j]);
            }
        }
    }
    for (int i = 0; i < dim; i++) {
        for (int j = 0; j < i; j++) Cov[(size_t)i * (size_t)dim + (size_t)j] = Cov[(size_t)j * (size_t)dim + (size_t)i];
    }
    for (int i = 0; i < dim * dim; i++) Cov[i] *= inv_nm1;

    /* Symmetric PSD covariance eigenvalues via Jacobi SVD */
    int rc = xpv4_jacobi_svd_f64(Cov, dim, dim, 14, U, S, V);
    if (rc == 0) {
        double sum_l = 0.0, sum_l2 = 0.0, bits = 0.0;
        for (int i = 0; i < dim; i++) {
            double lam = S[i] > 0.0 ? S[i] : 0.0;
            sum_l  += lam;
            sum_l2 += lam * lam;
            if (lam > target_mse_per_coord) {
                bits += 0.5 * log(lam / target_mse_per_coord) / log(2.0);
            }
        }
        double erank = (sum_l2 > 1e-24) ? ((sum_l * sum_l) / sum_l2) : 1.0;
        out_info->effective_rank = erank;
        out_info->entropy_bits   = bits;
        /* Adaptive threshold: <= 10.0 eff_rank or <= 2.5 bits/coord fits INT4/low-rank cleanly */
        out_info->recommended_bits = (bits <= (double)dim * 3.2) ? 4 : 8;
    }

    free(Cov); free(U); free(S); free(V);
    return rc;
}
