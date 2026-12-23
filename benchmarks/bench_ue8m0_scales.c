/*
 * bench_ue8m0_scales.c — Bit-exact CPU comparison of:
 *   1. XNF8_SC_PALETTE   (core/xeno_fp8.c, group/row palette 1..16 unique scales)
 *   2. XNF8_SC_DELTA_SPAN (core/xeno_fp8.c, min_exp + 1b/2b deltas when span <= 3)
 *   3. s2_col_s2         (andginja/spark.cu src/kernels_sparse_w2.cuh, MIT:
 *                         per-row base + 0xFF outlier sentinel + transposed 2b deltas
 *                         + embedded 32b outlier index + exact outlier table)
 *
 * All three encoders are verified bit-exact (memcmp == 0) against the input UE8M0 matrix.
 * Exported as a DLL for Python real-weight benchmarking (`bench_ue8m0_real.py`).
 */
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#ifdef _WIN32
#include <windows.h>
static double now_ns(void) {
    LARGE_INTEGER f, t;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart * 1e9 / (double)f.QuadPart;
}
#else
#include <time.h>
static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}
#endif

/* ---- Exact port of core/xeno_fp8.c scale_encode/scale_decode (XNF8 modes 0/1/3) ---- */
static size_t xnf8_scale_encode_one(const uint8_t *sc, size_t n_sc, uint8_t *dst, uint8_t *out_mode) {
    uint8_t pal[16];
    uint8_t map[256];
    memset(map, 0xFF, sizeof(map));
    int k = 0;
    uint8_t mn = 255u, mx = 0u;
    for (size_t i = 0; i < n_sc; i++) {
        uint8_t v = sc[i];
        if (v < mn) mn = v;
        if (v > mx) mx = v;
        if (map[v] == 0xFFu) {
            if (k < 16) { map[v] = (uint8_t)k; pal[k++] = v; }
            else k = 17;
        }
    }
    size_t best_len = n_sc;
    uint8_t best_mode = 0u; /* RAW */
    int pal_bits = 0;
    size_t pal_packed = 0u;
    if (k <= 16) {
        pal_bits = (k <= 1) ? 0 : (k <= 2) ? 1 : (k <= 4) ? 2 : 4;
        pal_packed = (pal_bits == 0) ? 0u : ((n_sc * (size_t)pal_bits + 7u) / 8u);
        size_t pal_total = 1u + (size_t)k + pal_packed;
        if (pal_total < best_len) { best_len = pal_total; best_mode = 1u; }
    }
    uint8_t dbits = 0u;
    size_t dpacked = 0u;
    if (n_sc > 0u && (uint32_t)(mx - mn) <= 3u) {
        dbits = ((uint32_t)(mx - mn) <= 1u) ? 1u : 2u;
        dpacked = (n_sc * (size_t)dbits + 7u) / 8u;
        size_t dtotal = 2u + dpacked;
        if (dtotal < best_len) { best_len = dtotal; best_mode = 3u; }
    }
    if (best_mode == 3u) {
        dst[0] = mn; dst[1] = dbits;
        uint8_t *p = dst + 2u;
        memset(p, 0, dpacked);
        if (dbits == 1u) {
            for (size_t i = 0; i < n_sc; i++) p[i >> 3] |= (uint8_t)(((uint32_t)(sc[i] - mn)) << (i & 7u));
        } else {
            for (size_t i = 0; i < n_sc; i++) p[i >> 2] |= (uint8_t)(((uint32_t)(sc[i] - mn)) << ((i & 3u) * 2u));
        }
    } else if (best_mode == 1u) {
        dst[0] = (uint8_t)k;
        memcpy(dst + 1u, pal, (size_t)k);
        uint8_t *p = dst + 1u + (size_t)k;
        if (pal_packed) memset(p, 0, pal_packed);
        if (pal_bits == 1) {
            for (size_t i = 0; i < n_sc; i++) p[i >> 3] |= (uint8_t)(map[sc[i]] << (i & 7u));
        } else if (pal_bits == 2) {
            for (size_t i = 0; i < n_sc; i++) p[i >> 2] |= (uint8_t)(map[sc[i]] << ((i & 3u) * 2u));
        } else if (pal_bits == 4) {
            for (size_t i = 0; i < n_sc; i++) p[i >> 1] |= (uint8_t)(map[sc[i]] << ((i & 1u) * 4u));
        }
    } else {
        memcpy(dst, sc, n_sc);
    }
    *out_mode = best_mode;
    return best_len;
}

static int xnf8_scale_decode_one(uint8_t mode, const uint8_t *src, size_t n_sc, uint8_t *dst) {
    if (mode == 0u) { memcpy(dst, src, n_sc); return 0; }
    if (mode == 1u) {
        int k = (int)src[0];
        if (k < 1 || k > 16) return -1;
        int bits = (k <= 1) ? 0 : (k <= 2) ? 1 : (k <= 4) ? 2 : 4;
        const uint8_t *pal = src + 1u;
        const uint8_t *p = pal + k;
        if (bits == 0) memset(dst, pal[0], n_sc);
        else if (bits == 1) for (size_t i = 0; i < n_sc; i++) dst[i] = pal[(p[i >> 3] >> (i & 7u)) & 1u];
        else if (bits == 2) for (size_t i = 0; i < n_sc; i++) dst[i] = pal[(p[i >> 2] >> ((i & 3u) * 2u)) & 3u];
        else for (size_t i = 0; i < n_sc; i++) dst[i] = pal[(p[i >> 1] >> ((i & 1u) * 4u)) & 15u];
        return 0;
    }
    if (mode == 3u) {
        uint8_t base = src[0], bits = src[1];
        const uint8_t *p = src + 2u;
        if (bits == 1u) for (size_t i = 0; i < n_sc; i++) dst[i] = (uint8_t)(base + ((p[i >> 3] >> (i & 7u)) & 1u));
        else if (bits == 2u) for (size_t i = 0; i < n_sc; i++) dst[i] = (uint8_t)(base + ((p[i >> 2] >> ((i & 3u) * 2u)) & 3u));
        else return -1;
        return 0;
    }
    return -1;
}

/* ---- Exact CPU port of spark.cu S2ColS2Table (embedded outlier index when kg4_stride >= 4) ---- */
typedef struct {
    uint8_t *base;        /* [rows] */
    uint8_t *deltas;      /* [kg4_stride, rows] transposed */
    uint8_t *outliers;    /* [num_outliers, KG] */
    int32_t *outlier_idx; /* NULL if kg4_stride >= 4 (embedded), else [rows] */
    int rows;
    int KG;
    int kg4_stride;
    int num_outliers;
} S2ColS2Cpu;

static size_t s2_col_s2_bytes(const S2ColS2Cpu *t) {
    size_t b = (size_t)t->rows * (1u + (size_t)t->kg4_stride);
    b += (size_t)t->num_outliers * (size_t)t->KG;
    if (t->outlier_idx) b += (size_t)t->rows * sizeof(int32_t);
    return b;
}

static void s2_col_s2_pack(const uint8_t *mat, int rows, int KG, S2ColS2Cpu *t) {
    int kg4_stride = (KG + 3) >> 2;
    t->rows = rows;
    t->KG = KG;
    t->kg4_stride = kg4_stride;
    t->base = (uint8_t *)malloc((size_t)rows);
    t->deltas = (uint8_t *)calloc((size_t)kg4_stride * (size_t)rows, 1);
    t->outlier_idx = (kg4_stride < 4) ? (int32_t *)malloc((size_t)rows * sizeof(int32_t)) : NULL;
    t->outliers = (uint8_t *)malloc((size_t)rows * (size_t)KG);
    int n_out = 0;

    for (int d = 0; d < rows; d++) {
        const uint8_t *row = mat + (size_t)d * KG;
        uint8_t mn = row[0], mx = row[0];
        for (int kg = 1; kg < KG; kg++) {
            if (row[kg] < mn) mn = row[kg];
            if (row[kg] > mx) mx = row[kg];
        }
        if ((uint32_t)(mx - mn) <= 3u && mn != 0xFFu) {
            t->base[d] = mn;
            if (t->outlier_idx) t->outlier_idx[d] = -1;
            for (int kg4 = 0; kg4 < kg4_stride; kg4++) {
                int k0 = kg4 << 2;
                uint8_t d0 = (k0 + 0 < KG) ? (uint8_t)(row[k0 + 0] - mn) : 0u;
                uint8_t d1 = (k0 + 1 < KG) ? (uint8_t)(row[k0 + 1] - mn) : 0u;
                uint8_t d2 = (k0 + 2 < KG) ? (uint8_t)(row[k0 + 2] - mn) : 0u;
                uint8_t d3 = (k0 + 3 < KG) ? (uint8_t)(row[k0 + 3] - mn) : 0u;
                t->deltas[(size_t)kg4 * rows + d] = (uint8_t)(d0 | (d1 << 2) | (d2 << 4) | (d3 << 6));
            }
        } else {
            uint32_t oidx = (uint32_t)n_out++;
            t->base[d] = 0xFFu;
            if (t->outlier_idx) t->outlier_idx[d] = (int32_t)oidx;
            else {
                t->deltas[(size_t)0 * rows + d] = (uint8_t)(oidx & 0xFFu);
                t->deltas[(size_t)1 * rows + d] = (uint8_t)((oidx >> 8) & 0xFFu);
                t->deltas[(size_t)2 * rows + d] = (uint8_t)((oidx >> 16) & 0xFFu);
                t->deltas[(size_t)3 * rows + d] = (uint8_t)((oidx >> 24) & 0xFFu);
            }
            memcpy(t->outliers + (size_t)oidx * KG, row, (size_t)KG);
        }
    }
    t->num_outliers = n_out;
}

static void s2_col_s2_decode(const S2ColS2Cpu *t, uint8_t *out) {
    int rows = t->rows, KG = t->KG, kg4_stride = t->kg4_stride;
    for (int d = 0; d < rows; d++) {
        uint8_t b = t->base[d];
        uint8_t *dst = out + (size_t)d * KG;
        if (b != 0xFFu) {
            for (int kg4 = 0; kg4 < kg4_stride; kg4++) {
                uint8_t packed = t->deltas[(size_t)kg4 * rows + d];
                int k0 = kg4 << 2;
                if (k0 + 0 < KG) dst[k0 + 0] = (uint8_t)(b + (packed & 3u));
                if (k0 + 1 < KG) dst[k0 + 1] = (uint8_t)(b + ((packed >> 2) & 3u));
                if (k0 + 2 < KG) dst[k0 + 2] = (uint8_t)(b + ((packed >> 4) & 3u));
                if (k0 + 3 < KG) dst[k0 + 3] = (uint8_t)(b + ((packed >> 6) & 3u));
            }
        } else {
            uint32_t oidx;
            if (t->outlier_idx) oidx = (uint32_t)t->outlier_idx[d];
            else {
                oidx = (uint32_t)t->deltas[(size_t)0 * rows + d]
                     | ((uint32_t)t->deltas[(size_t)1 * rows + d] << 8)
                     | ((uint32_t)t->deltas[(size_t)2 * rows + d] << 16)
                     | ((uint32_t)t->deltas[(size_t)3 * rows + d] << 24);
            }
            memcpy(dst, t->outliers + (size_t)oidx * KG, (size_t)KG);
        }
    }
}

static void s2_col_s2_free(S2ColS2Cpu *t) {
    free(t->base); free(t->deltas); free(t->outliers); free(t->outlier_idx);
}

/* Exported benchmark entry point: evaluates 3 codecs on a [rows, KG] uint8 UE8M0 matrix.
 * out_stats[0..14]:
 *   raw_b, grp_b, grp_enc_ns, grp_dec_ns, grp_mode,
 *   row_b, row_enc_ns, row_dec_ns, row_n_delta, row_n_pal, row_n_raw,
 *   s2_b, s2_enc_ns, s2_dec_ns, s2_outliers
 * Returns 0 iff all 3 decode memcmp == 0. */
int bench_ue8m0_matrix(const uint8_t *mat, int rows, int KG, int group_rows, int reps, double *out_stats) {
    const size_t raw_b = (size_t)rows * (size_t)KG;
    uint8_t *dec = (uint8_t *)malloc(raw_b);
    uint8_t *tmp = (uint8_t *)malloc((size_t)group_rows * (size_t)KG + 64u);
    if (!dec || !tmp) { free(dec); free(tmp); return -1; }

    /* 1. XNF8 group-level (matches XNF8_DEFAULT_GROUP packets) */
    size_t n_grp = ((size_t)rows + (size_t)group_rows - 1u) / (size_t)group_rows;
    uint8_t **grp_bufs = (uint8_t **)calloc(n_grp, sizeof(uint8_t *));
    uint8_t *grp_modes = (uint8_t *)calloc(n_grp, 1);
    size_t *grp_lens = (size_t *)calloc(n_grp, sizeof(size_t));
    size_t grp_total = 0;
    for (size_t g = 0; g < n_grp; g++) {
        size_t r0 = g * (size_t)group_rows;
        size_t gr = ((r0 + (size_t)group_rows) <= (size_t)rows) ? (size_t)group_rows : ((size_t)rows - r0);
        grp_bufs[g] = (uint8_t *)malloc(gr * (size_t)KG + 64u);
        grp_lens[g] = xnf8_scale_encode_one(mat + r0 * (size_t)KG, gr * (size_t)KG, grp_bufs[g], &grp_modes[g]);
        grp_total += grp_lens[g] + 1u; /* +1 byte mode tag */
        if (xnf8_scale_decode_one(grp_modes[g], grp_bufs[g], gr * (size_t)KG, dec + r0 * (size_t)KG) != 0) return -2;
    }
    if (memcmp(dec, mat, raw_b) != 0) return -3;
    double best_grp_enc = 1e18, best_grp_dec = 1e18;
    for (int rp = 0; rp < reps; rp++) {
        double t0 = now_ns();
        for (size_t g = 0; g < n_grp; g++) {
            size_t r0 = g * (size_t)group_rows;
            size_t gr = ((r0 + (size_t)group_rows) <= (size_t)rows) ? (size_t)group_rows : ((size_t)rows - r0);
            uint8_t md;
            (void)xnf8_scale_encode_one(mat + r0 * (size_t)KG, gr * (size_t)KG, tmp, &md);
        }
        double dt = now_ns() - t0;
        if (dt < best_grp_enc) best_grp_enc = dt;
        t0 = now_ns();
        for (size_t g = 0; g < n_grp; g++) {
            size_t r0 = g * (size_t)group_rows;
            size_t gr = ((r0 + (size_t)group_rows) <= (size_t)rows) ? (size_t)group_rows : ((size_t)rows - r0);
            (void)xnf8_scale_decode_one(grp_modes[g], grp_bufs[g], gr * (size_t)KG, dec + r0 * (size_t)KG);
        }
        dt = now_ns() - t0;
        if (dt < best_grp_dec) best_grp_dec = dt;
    }

    /* 2. XNF8 row-level (per-row auto mode 0/1/3 + 2-bit mode tag overhead = ceil(rows/4)) */
    uint8_t *row_modes = (uint8_t *)malloc((size_t)rows);
    size_t *row_offs = (size_t *)malloc((size_t)rows * sizeof(size_t));
    uint8_t *row_blob = (uint8_t *)malloc(raw_b + (size_t)rows * 4u);
    size_t row_pos = 0, n_delta = 0, n_pal = 0, n_raw = 0;
    for (int r = 0; r < rows; r++) {
        row_offs[r] = row_pos;
        size_t l = xnf8_scale_encode_one(mat + (size_t)r * KG, (size_t)KG, row_blob + row_pos, &row_modes[r]);
        row_pos += l;
        if (row_modes[r] == 3u) n_delta++;
        else if (row_modes[r] == 1u) n_pal++;
        else n_raw++;
        if (xnf8_scale_decode_one(row_modes[r], row_blob + row_offs[r], (size_t)KG, dec + (size_t)r * KG) != 0) return -4;
    }
    if (memcmp(dec, mat, raw_b) != 0) return -5;
    size_t row_total = row_pos + (((size_t)rows * 2u + 7u) / 8u); /* 2-bit mode tag per row */
    double best_row_enc = 1e18, best_row_dec = 1e18;
    for (int rp = 0; rp < reps; rp++) {
        double t0 = now_ns();
        for (int r = 0; r < rows; r++) {
            uint8_t md;
            (void)xnf8_scale_encode_one(mat + (size_t)r * KG, (size_t)KG, tmp, &md);
        }
        double dt = now_ns() - t0;
        if (dt < best_row_enc) best_row_enc = dt;
        t0 = now_ns();
        for (int r = 0; r < rows; r++) {
            (void)xnf8_scale_decode_one(row_modes[r], row_blob + row_offs[r], (size_t)KG, dec + (size_t)r * KG);
        }
        dt = now_ns() - t0;
        if (dt < best_row_dec) best_row_dec = dt;
    }

    /* 3. spark.cu s2_col_s2 */
    S2ColS2Cpu s2;
    s2_col_s2_pack(mat, rows, KG, &s2);
    memset(dec, 0, raw_b);
    s2_col_s2_decode(&s2, dec);
    if (memcmp(dec, mat, raw_b) != 0) { s2_col_s2_free(&s2); return -6; }
    size_t s2_total = s2_col_s2_bytes(&s2);
    double best_s2_enc = 1e18, best_s2_dec = 1e18;
    for (int rp = 0; rp < reps; rp++) {
        S2ColS2Cpu s2t;
        double t0 = now_ns();
        s2_col_s2_pack(mat, rows, KG, &s2t);
        double dt = now_ns() - t0;
        s2_col_s2_free(&s2t);
        if (dt < best_s2_enc) best_s2_enc = dt;
        t0 = now_ns();
        s2_col_s2_decode(&s2, dec);
        dt = now_ns() - t0;
        if (dt < best_s2_dec) best_s2_dec = dt;
    }

    out_stats[0]  = (double)raw_b;
    out_stats[1]  = (double)grp_total;
    out_stats[2]  = best_grp_enc / (double)raw_b;
    out_stats[3]  = best_grp_dec / (double)raw_b;
    out_stats[4]  = (double)grp_modes[0];
    out_stats[5]  = (double)row_total;
    out_stats[6]  = best_row_enc / (double)raw_b;
    out_stats[7]  = best_row_dec / (double)raw_b;
    out_stats[8]  = (double)n_delta;
    out_stats[9]  = (double)n_pal;
    out_stats[10] = (double)n_raw;
    out_stats[11] = (double)s2_total;
    out_stats[12] = best_s2_enc / (double)raw_b;
    out_stats[13] = best_s2_dec / (double)raw_b;
    out_stats[14] = (double)s2.num_outliers;

    for (size_t g = 0; g < n_grp; g++) free(grp_bufs[g]);
    free(grp_bufs); free(grp_modes); free(grp_lens);
    free(row_modes); free(row_offs); free(row_blob);
    s2_col_s2_free(&s2);
    free(dec); free(tmp);
    return 0;
}
