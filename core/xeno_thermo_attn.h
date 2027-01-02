/*
 * core/xeno_thermo_attn.h — THERMO-ATTN-CERT(eps): Certified Anytime Attention & Log-Z
 *
 * SPDX-License-Identifier: MIT
 *
 * Provenance:
 *   Combines bahira/xpv4-quantum-d128 (experiments/ising_zero_mat.c — max-heap
 *   THERMO_CERTIFIED(eps) bracket narrowing on z_hi - z_lo) with bahira/xeno
 *   (core/xeno_xpv4.h — Dual AABB ∩ L2 Ball outward-rounded page bounds).
 *
 * Guarantees:
 *   - For every query q, beta > 0, and arbitrary (eps_lnz, eps_out):
 *       lnZ_lo <= lnZ_exact <= lnZ_hi
 *       |out_vec[d] - out_exact[d]| <= err_out_bound   (for every d in 0..d_v-1)
 *   - Overflow-free: shifts every exponent by m_ref = max_p UB_p >= max_t <q, K_t>,
 *     so beta * (s_t - m_ref) <= 0.0 everywhere.
 *   - Anytime certified stop: pops the unexpanded page with maximum gap
 *     (z_hi[p] - z_lo[p]) until log(Z_hi / Z_lo) <= eps_lnz AND
 *     max_d (o_hi[d] - o_lo[d]) * 0.5 <= eps_out (or max_pages budget reached).
 *   - Header-only strict C99, zero external deps, AVX2 + scalar fallback,
 *     -Wall -Wextra -Werror -std=c99 -DNDEBUG -ffp-contract=off safe.
 */

#ifndef XENO_THERMO_ATTN_H
#define XENO_THERMO_ATTN_H

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__) && !defined(XENO_FORCE_SCALAR)
#include <immintrin.h>
#define XENO_THERMO_USE_AVX2 1
#else
#define XENO_THERMO_USE_AVX2 0
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t start;
    uint32_t len;
    float   *k_min;
    float   *k_max;
    float   *k_cen;
    double   k_rad;
    float   *v_min;
    float   *v_max;
    double   v_abs_max;
} XenoThermoAttnPage;

typedef struct {
    uint32_t            n;
    uint32_t            d_k;
    uint32_t            d_v;
    uint32_t            page_size;
    uint32_t            n_pages;
    float              *K;
    float              *V;
    XenoThermoAttnPage *pages;
} XenoThermoAttnIndex;

typedef struct {
    double   lnZ_lo;
    double   lnZ_hi;
    double   lnZ_est;
    double   err_out_bound;
    uint32_t pages_opened;
    uint32_t pages_total;
    uint32_t tokens_eval;
    int      certified;
} XenoThermoAttnStats;

typedef struct {
    uint32_t page_id;
    double   gap;
} XenoThermoHeapItem;

typedef struct {
    XenoThermoHeapItem *data;
    uint32_t            size;
    uint32_t            cap;
} XenoThermoMaxHeap;

static inline double xeno_thermo_dot_f32_f64(const float *a, const float *b, uint32_t d) {
    double acc = 0.0;
#if XENO_THERMO_USE_AVX2
    __m256d s0 = _mm256_setzero_pd();
    __m256d s1 = _mm256_setzero_pd();
    uint32_t i = 0u;
    for (; i + 8u <= d; i += 8u) {
        __m256d a0 = _mm256_cvtps_pd(_mm_loadu_ps(a + i));
        __m256d b0 = _mm256_cvtps_pd(_mm_loadu_ps(b + i));
        __m256d a1 = _mm256_cvtps_pd(_mm_loadu_ps(a + i + 4u));
        __m256d b1 = _mm256_cvtps_pd(_mm_loadu_ps(b + i + 4u));
        s0 = _mm256_add_pd(s0, _mm256_mul_pd(a0, b0));
        s1 = _mm256_add_pd(s1, _mm256_mul_pd(a1, b1));
    }
    s0 = _mm256_add_pd(s0, s1);
    double tmp[4];
    _mm256_storeu_pd(tmp, s0);
    acc = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
    for (; i < d; ++i) {
        acc += (double)a[i] * (double)b[i];
    }
#else
    for (uint32_t i = 0u; i < d; ++i) {
        acc += (double)a[i] * (double)b[i];
    }
#endif
    return acc;
}

static inline void xeno_thermo_heap_push(XenoThermoMaxHeap *h, uint32_t page_id, double gap) {
    uint32_t i = h->size++;
    h->data[i].page_id = page_id;
    h->data[i].gap = gap;
    while (i > 0u) {
        uint32_t p = (i - 1u) >> 1;
        if (h->data[p].gap >= gap) break;
        XenoThermoHeapItem tmp = h->data[p];
        h->data[p] = h->data[i];
        h->data[i] = tmp;
        i = p;
    }
}

static inline XenoThermoHeapItem xeno_thermo_heap_pop(XenoThermoMaxHeap *h) {
    XenoThermoHeapItem top = h->data[0];
    XenoThermoHeapItem last = h->data[--h->size];
    if (h->size > 0u) {
        uint32_t i = 0u;
        for (;;) {
            uint32_t l = (i << 1) + 1u;
            if (l >= h->size) break;
            uint32_t r = l + 1u;
            uint32_t best = l;
            if (r < h->size && h->data[r].gap > h->data[l].gap) best = r;
            if (last.gap >= h->data[best].gap) break;
            h->data[i] = h->data[best];
            i = best;
        }
        h->data[i] = last;
    }
    return top;
}

static inline void xeno_thermo_attn_free(XenoThermoAttnIndex *idx) {
    if (!idx) return;
    if (idx->pages) {
        if (idx->n_pages > 0u) {
            /* Contiguous slabs rooted at pages[0].k_min and pages[0].v_min. */
            free(idx->pages[0].k_min);
            free(idx->pages[0].v_min);
        }
        free(idx->pages);
    }
    free(idx->K);
    free(idx->V);
    memset(idx, 0, sizeof(*idx));
}

static inline int xeno_thermo_attn_build(
    XenoThermoAttnIndex *idx,
    const float         *K,
    const float         *V,
    uint32_t             n,
    uint32_t             d_k,
    uint32_t             d_v,
    uint32_t             page_size
) {
    if (!idx || !K || !V || n == 0u || d_k == 0u || d_v == 0u || page_size == 0u) {
        return -1;
    }
    memset(idx, 0, sizeof(*idx));
    uint32_t n_pages = (n + page_size - 1u) / page_size;
    size_t k_stride = (size_t)d_k * 3u;
    size_t v_stride = (size_t)d_v * 2u;
    if ((size_t)n > (SIZE_MAX / sizeof(float)) / (size_t)d_k ||
        (size_t)n > (SIZE_MAX / sizeof(float)) / (size_t)d_v ||
        (size_t)n_pages > (SIZE_MAX / sizeof(float)) / k_stride ||
        (size_t)n_pages > (SIZE_MAX / sizeof(float)) / v_stride) {
        return -2;
    }

    idx->n = n;
    idx->d_k = d_k;
    idx->d_v = d_v;
    idx->page_size = page_size;
    idx->n_pages = n_pages;

    idx->K = (float *)malloc((size_t)n * (size_t)d_k * sizeof(float));
    idx->V = (float *)malloc((size_t)n * (size_t)d_v * sizeof(float));
    idx->pages = (XenoThermoAttnPage *)calloc((size_t)n_pages, sizeof(XenoThermoAttnPage));
    float *k_slab = (float *)malloc((size_t)n_pages * k_stride * sizeof(float));
    float *v_slab = (float *)malloc((size_t)n_pages * v_stride * sizeof(float));
    double *cen_d = (double *)malloc((size_t)d_k * sizeof(double));
    if (!idx->K || !idx->V || !idx->pages || !k_slab || !v_slab || !cen_d) {
        free(k_slab);
        free(v_slab);
        free(cen_d);
        xeno_thermo_attn_free(idx);
        return -2;
    }
    memcpy(idx->K, K, (size_t)n * (size_t)d_k * sizeof(float));
    memcpy(idx->V, V, (size_t)n * (size_t)d_v * sizeof(float));

    for (uint32_t p = 0u; p < n_pages; ++p) {
        XenoThermoAttnPage *pg = &idx->pages[p];
        pg->start = p * page_size;
        pg->len = (pg->start + page_size <= n) ? page_size : (n - pg->start);
        pg->k_min = k_slab + (size_t)p * k_stride;
        pg->k_max = pg->k_min + d_k;
        pg->k_cen = pg->k_max + d_k;
        pg->v_min = v_slab + (size_t)p * v_stride;
        pg->v_max = pg->v_min + d_v;

        for (uint32_t d = 0u; d < d_k; ++d) {
            pg->k_min[d] = FLT_MAX;
            pg->k_max[d] = -FLT_MAX;
            pg->k_cen[d] = 0.0f;
            cen_d[d] = 0.0;
        }
        for (uint32_t d = 0u; d < d_v; ++d) {
            pg->v_min[d] = FLT_MAX;
            pg->v_max[d] = -FLT_MAX;
        }
        double inv_len = 1.0 / (double)pg->len;
        double v_abs_max = 0.0;
        for (uint32_t t = 0u; t < pg->len; ++t) {
            const float *kt = idx->K + (size_t)(pg->start + t) * (size_t)d_k;
            const float *vt = idx->V + (size_t)(pg->start + t) * (size_t)d_v;
            for (uint32_t d = 0u; d < d_k; ++d) {
                float kv = kt[d];
                if (kv < pg->k_min[d]) pg->k_min[d] = kv;
                if (kv > pg->k_max[d]) pg->k_max[d] = kv;
                cen_d[d] += (double)kv;
            }
            for (uint32_t d = 0u; d < d_v; ++d) {
                float vv = vt[d];
                if (vv < pg->v_min[d]) pg->v_min[d] = vv;
                if (vv > pg->v_max[d]) pg->v_max[d] = vv;
                double av = fabs((double)vv);
                if (av > v_abs_max) v_abs_max = av;
            }
        }
        for (uint32_t d = 0u; d < d_k; ++d) {
            pg->k_cen[d] = (float)(cen_d[d] * inv_len);
        }
        double max_r2 = 0.0;
        for (uint32_t t = 0u; t < pg->len; ++t) {
            const float *kt = idx->K + (size_t)(pg->start + t) * (size_t)d_k;
            double r2 = 0.0;
            for (uint32_t d = 0u; d < d_k; ++d) {
                double diff = (double)kt[d] - (double)pg->k_cen[d];
                r2 += diff * diff;
            }
            if (r2 > max_r2) max_r2 = r2;
        }
        pg->k_rad = sqrt(max_r2) * (1.0 + 1e-12) + 1e-12;
        pg->v_abs_max = v_abs_max;
    }
    free(cen_d);
    return 0;
}

static inline void xeno_thermo_eval_brackets(
    const double *num_lo,
    const double *num_hi,
    double        Z_lo,
    double       *Z_hi_io,
    uint32_t      dv,
    int           has_unexp,
    double       *out_vec,
    double       *out_err_bound,
    double       *out_lnz_gap
) {
    if (Z_lo <= 0.0) {
        *out_lnz_gap = DBL_MAX;
        *out_err_bound = DBL_MAX;
        if (out_vec) {
            for (uint32_t d = 0u; d < dv; ++d) out_vec[d] = 0.0;
        }
        return;
    }
    double Z_hi = *Z_hi_io;
    if (Z_hi < Z_lo) {
        Z_hi = Z_lo;
        *Z_hi_io = Z_hi;
    }
    *out_lnz_gap = has_unexp ? log(Z_hi / Z_lo) : 0.0;

    double max_half = 0.0;
    for (uint32_t d = 0u; d < dv; ++d) {
        double n_lo = num_lo[d];
        double n_hi = num_hi[d];
        if (!has_unexp || n_hi < n_lo) {
            double mid = 0.5 * (n_lo + n_hi);
            n_lo = mid;
            n_hi = mid;
        }
        double o_lo = (n_lo >= 0.0) ? (n_lo / Z_hi) : (n_lo / Z_lo);
        double o_hi = (n_hi >= 0.0) ? (n_hi / Z_lo) : (n_hi / Z_hi);
        if (o_hi < o_lo) {
            double mid = 0.5 * (o_lo + o_hi);
            o_lo = mid;
            o_hi = mid;
        }
        if (out_vec) out_vec[d] = 0.5 * (o_lo + o_hi);
        double half = has_unexp ? (0.5 * (o_hi - o_lo)) : 0.0;
        if (half > max_half) max_half = half;
    }
    *out_err_bound = max_half;
}

static inline int xeno_thermo_recompute_bounds_exact(
    const uint8_t            *expanded,
    const double             *page_log_zlo,
    const double             *page_log_zhi,
    const double             *page_m_ex,
    const double             *page_z_ex,
    const double             *page_num_ex,
    const XenoThermoAttnPage *pages,
    uint32_t                  np,
    uint32_t                  dv,
    double                    beta,
    double                   *num_lo,
    double                   *num_hi,
    double                   *c_zlo,
    double                   *c_zhi,
    double                   *out_m_shift,
    double                   *out_Z_lo,
    double                   *out_Z_hi,
    double                   *out_vec,
    double                   *out_err_bound,
    double                   *out_lnz_gap
) {
    /* Zero-malloc exact resync in log-Z space: eliminates accumulated FP drift
     * and guarantees the largest active upper bound has exp == 1.0. */
    double log_shift = -DBL_MAX;
    int has_unexp = 0;
    for (uint32_t p = 0u; p < np; ++p) {
        double lp;
        if (expanded[p]) {
            lp = beta * page_m_ex[p] + log(page_z_ex[p] > 0.0 ? page_z_ex[p] : 1e-300);
        } else {
            lp = page_log_zhi[p];
            has_unexp = 1;
        }
        if (lp > log_shift) log_shift = lp;
    }

    double Z_lo = 0.0, Z_hi = 0.0;
    memset(num_lo, 0, (size_t)dv * sizeof(double));
    memset(num_hi, 0, (size_t)dv * sizeof(double));

    for (uint32_t p = 0u; p < np; ++p) {
        if (expanded[p]) {
            double fac = exp(beta * page_m_ex[p] - log_shift);
            double ze = page_z_ex[p] * fac;
            Z_lo += ze;
            Z_hi += ze;
            c_zlo[p] = 0.0;
            c_zhi[p] = 0.0;
            const double *ne = page_num_ex + (size_t)p * (size_t)dv;
            for (uint32_t d = 0u; d < dv; ++d) {
                double nd = ne[d] * fac;
                num_lo[d] += nd;
                num_hi[d] += nd;
            }
        } else {
            double dlo = page_log_zlo[p] - log_shift;
            double dhi = page_log_zhi[p] - log_shift;
            double zlo = (dlo > -745.0) ? exp(dlo) : 0.0;
            double zhi = (dhi > -745.0) ? exp(dhi) : 0.0;
            c_zlo[p] = zlo;
            c_zhi[p] = zhi;
            Z_lo += zlo;
            Z_hi += zhi;
            if (zhi > 0.0) {
                const XenoThermoAttnPage *pg = &pages[p];
                for (uint32_t d = 0u; d < dv; ++d) {
                    double vmin = (double)pg->v_min[d];
                    double vmax = (double)pg->v_max[d];
                    num_lo[d] += (vmin >= 0.0) ? (zlo * vmin) : (zhi * vmin);
                    num_hi[d] += (vmax >= 0.0) ? (zhi * vmax) : (zlo * vmax);
                }
            }
        }
    }

    *out_m_shift = log_shift;
    *out_Z_lo = Z_lo;
    *out_Z_hi = Z_hi;
    xeno_thermo_eval_brackets(num_lo, num_hi, Z_lo, out_Z_hi, dv, has_unexp, out_vec, out_err_bound, out_lnz_gap);
    return has_unexp ? 1 : 0;
}

static inline int xeno_thermo_attn_query(
    const XenoThermoAttnIndex *idx,
    const float               *q,
    double                     beta,
    double                     eps_lnz,
    double                     eps_out,
    uint32_t                   max_pages,
    double                    *out_vec,
    XenoThermoAttnStats       *stats
) {
    if (!idx || !idx->pages || !q || !out_vec || !stats || !(beta > 0.0) || !isfinite(beta)) {
        return -1;
    }
    const uint32_t np = idx->n_pages;
    const uint32_t dk = idx->d_k;
    const uint32_t dv = idx->d_v;
    const uint32_t limit = (max_pages == 0u || max_pages > np) ? np : max_pages;

    /* Preallocate all scratch buffers once per query (zero in-loop allocation). */
    size_t dbl_np_cnt = (size_t)np * 6u + (size_t)dv * 2u + (size_t)idx->page_size;
    double *scratch = (double *)malloc(dbl_np_cnt * sizeof(double));
    double *page_num_ex = (double *)malloc((size_t)np * (size_t)dv * sizeof(double));
    uint8_t *expanded = (uint8_t *)calloc((size_t)np, 1u);
    XenoThermoMaxHeap heap;
    heap.data = (XenoThermoHeapItem *)malloc((size_t)np * sizeof(XenoThermoHeapItem));
    heap.size = 0u;
    heap.cap = np;

    if (!scratch || !page_num_ex || !expanded || !heap.data) {
        free(scratch);
        free(page_num_ex);
        free(expanded);
        free(heap.data);
        return -2;
    }

    double *page_log_zlo = scratch;
    double *page_log_zhi = page_log_zlo + np;
    double *page_m_ex = page_log_zhi + np;
    double *page_z_ex = page_m_ex + np;
    double *c_zlo = page_z_ex + np;
    double *c_zhi = c_zlo + np;
    double *num_lo = c_zhi + np;
    double *num_hi = num_lo + dv;
    double *scores_buf = num_hi + dv;

    double q_norm2 = 0.0;
    for (uint32_t d = 0u; d < dk; ++d) {
        double qd = (double)q[d];
        q_norm2 += qd * qd;
    }
    double q_norm = sqrt(q_norm2);

    double max_log_zhi = -DBL_MAX;
    for (uint32_t p = 0u; p < np; ++p) {
        const XenoThermoAttnPage *pg = &idx->pages[p];
        double box_lb = 0.0, box_ub = 0.0;
        for (uint32_t d = 0u; d < dk; ++d) {
            double qd = (double)q[d];
            double a = qd * (double)pg->k_min[d];
            double b = qd * (double)pg->k_max[d];
            if (a <= b) {
                box_lb += a;
                box_ub += b;
            } else {
                box_lb += b;
                box_ub += a;
            }
        }
        double ball_mid = xeno_thermo_dot_f32_f64(q, pg->k_cen, dk);
        double ball_rad = q_norm * pg->k_rad;
        double ball_lb = ball_mid - ball_rad;
        double ball_ub = ball_mid + ball_rad;
        double margin = 1e-6 * (fabs(ball_mid) + ball_rad + 1.0) + 1e-12;
        double p_ub = (box_ub < ball_ub ? box_ub : ball_ub) + margin;
        double p_lb = (box_lb > ball_lb ? box_lb : ball_lb) - margin;
        if (p_lb > p_ub) {
            double mid = 0.5 * (p_lb + p_ub);
            p_lb = mid;
            p_ub = mid;
        }
        double log_len = log((double)pg->len);
        page_log_zlo[p] = log_len + beta * p_lb;
        page_log_zhi[p] = log_len + beta * p_ub;
        if (page_log_zhi[p] > max_log_zhi) max_log_zhi = page_log_zhi[p];
    }

    /* Anchor cur_shift at max_p page_log_zhi[p] and initialize bounds in O(P * Dv). */
    double cur_shift = max_log_zhi;
    double Z_lo = 0.0, Z_hi = 0.0;
    memset(num_lo, 0, (size_t)dv * sizeof(double));
    memset(num_hi, 0, (size_t)dv * sizeof(double));

    for (uint32_t p = 0u; p < np; ++p) {
        double dlo = page_log_zlo[p] - cur_shift;
        double dhi = page_log_zhi[p] - cur_shift;
        double zlo = (dlo > -745.0) ? exp(dlo) : 0.0;
        double zhi = (dhi > -745.0) ? exp(dhi) : 0.0;
        c_zlo[p] = zlo;
        c_zhi[p] = zhi;
        Z_lo += zlo;
        Z_hi += zhi;
        if (zhi > 0.0) {
            const XenoThermoAttnPage *pg = &idx->pages[p];
            for (uint32_t d = 0u; d < dv; ++d) {
                double vmin = (double)pg->v_min[d];
                double vmax = (double)pg->v_max[d];
                num_lo[d] += (vmin >= 0.0) ? (zlo * vmin) : (zhi * vmin);
                num_hi[d] += (vmax >= 0.0) ? (zhi * vmax) : (zlo * vmax);
            }
        }
        /* Key max-heap by shifted gap (monotonic with z_hi - z_lo, never underflows peak). */
        double gap = zhi - zlo;
        double key = (gap > 0.0) ? gap : 0.0;
        if (key == 0.0 && page_log_zhi[p] > max_log_zhi - 700.0) key = 1e-300;
        xeno_thermo_heap_push(&heap, p, key);
    }

    uint32_t pages_opened = 0u;
    uint32_t tokens_eval = 0u;
    uint32_t remaining_unexp = np;
    double err_out_bound = DBL_MAX, lnZ_gap = DBL_MAX;
    int certified = 0;

    xeno_thermo_eval_brackets(num_lo, num_hi, Z_lo, &Z_hi, dv, 1, out_vec, &err_out_bound, &lnZ_gap);

    for (;;) {
        if (lnZ_gap <= eps_lnz && err_out_bound <= eps_out) {
            /* Mandatory exact verification gate before certifying. */
            int still_unexp = xeno_thermo_recompute_bounds_exact(
                expanded, page_log_zlo, page_log_zhi,
                page_m_ex, page_z_ex, page_num_ex,
                idx->pages, np, dv, beta,
                num_lo, num_hi, c_zlo, c_zhi,
                &cur_shift, &Z_lo, &Z_hi, out_vec, &err_out_bound, &lnZ_gap
            );
            if (!still_unexp || (lnZ_gap <= eps_lnz && err_out_bound <= eps_out)) {
                certified = 1;
                break;
            }
        }
        if (remaining_unexp == 0u || pages_opened >= limit) {
            int still_unexp = xeno_thermo_recompute_bounds_exact(
                expanded, page_log_zlo, page_log_zhi,
                page_m_ex, page_z_ex, page_num_ex,
                idx->pages, np, dv, beta,
                num_lo, num_hi, c_zlo, c_zhi,
                &cur_shift, &Z_lo, &Z_hi, out_vec, &err_out_bound, &lnZ_gap
            );
            if (!still_unexp) certified = 1;
            break;
        }

        XenoThermoHeapItem item = xeno_thermo_heap_pop(&heap);
        uint32_t p = item.page_id;
        const XenoThermoAttnPage *pg = &idx->pages[p];

        double mp = -DBL_MAX;
        for (uint32_t t = 0u; t < pg->len; ++t) {
            double s = xeno_thermo_dot_f32_f64(q, idx->K + (size_t)(pg->start + t) * (size_t)dk, dk);
            scores_buf[t] = s;
            if (s > mp) mp = s;
        }
        double z_ex = 0.0;
        double *ne = page_num_ex + (size_t)p * (size_t)dv;
        memset(ne, 0, (size_t)dv * sizeof(double));
        for (uint32_t t = 0u; t < pg->len; ++t) {
            double w = exp(beta * (scores_buf[t] - mp));
            z_ex += w;
            const float *vt = idx->V + (size_t)(pg->start + t) * (size_t)dv;
            for (uint32_t d = 0u; d < dv; ++d) ne[d] += w * (double)vt[d];
        }
        double lp_ex = beta * mp + log(z_ex > 0.0 ? z_ex : 1e-300);

        double old_zlo = c_zlo[p];
        double old_zhi = c_zhi[p];
        page_m_ex[p] = mp;
        page_z_ex[p] = z_ex;
        expanded[p] = 1u;
        remaining_unexp--;
        pages_opened++;
        tokens_eval += pg->len;

        int need_resync = (Z_lo <= 0.0) || (Z_hi < 1e-6) || (lp_ex > cur_shift) ||
                          (old_zhi > 0.5 * Z_hi) || (old_zlo > 0.5 * Z_lo) ||
                          ((pages_opened & 63u) == 0u) || (remaining_unexp == 0u);

        if (need_resync) {
            (void)xeno_thermo_recompute_bounds_exact(
                expanded, page_log_zlo, page_log_zhi,
                page_m_ex, page_z_ex, page_num_ex,
                idx->pages, np, dv, beta,
                num_lo, num_hi, c_zlo, c_zhi,
                &cur_shift, &Z_lo, &Z_hi, out_vec, &err_out_bound, &lnZ_gap
            );
        } else {
            double fac_arg = beta * mp - cur_shift;
            double fac = (fac_arg > -745.0) ? exp(fac_arg) : 0.0;
            double ze = z_ex * fac;
            Z_lo += ze - old_zlo;
            Z_hi += ze - old_zhi;
            c_zlo[p] = 0.0;
            c_zhi[p] = 0.0;
            for (uint32_t d = 0u; d < dv; ++d) {
                double vmin = (double)pg->v_min[d];
                double vmax = (double)pg->v_max[d];
                double old_nlo = (vmin >= 0.0) ? (old_zlo * vmin) : (old_zhi * vmin);
                double old_nhi = (vmax >= 0.0) ? (old_zhi * vmax) : (old_zlo * vmax);
                double nd = ne[d] * fac;
                num_lo[d] += nd - old_nlo;
                num_hi[d] += nd - old_nhi;
            }
            if (Z_lo <= 0.0 || Z_hi <= 0.0 || Z_hi < Z_lo * (1.0 - 1e-12)) {
                (void)xeno_thermo_recompute_bounds_exact(
                    expanded, page_log_zlo, page_log_zhi,
                    page_m_ex, page_z_ex, page_num_ex,
                    idx->pages, np, dv, beta,
                    num_lo, num_hi, c_zlo, c_zhi,
                    &cur_shift, &Z_lo, &Z_hi, out_vec, &err_out_bound, &lnZ_gap
                );
            } else {
                xeno_thermo_eval_brackets(num_lo, num_hi, Z_lo, &Z_hi, dv, 1, NULL, &err_out_bound, &lnZ_gap);
            }
        }
    }

    stats->lnZ_lo = (Z_lo > 0.0) ? (cur_shift + log(Z_lo)) : -DBL_MAX;
    stats->lnZ_hi = (Z_hi > 0.0) ? (cur_shift + log(Z_hi)) : -DBL_MAX;
    stats->lnZ_est = (Z_lo > 0.0 && Z_hi > 0.0) ? (0.5 * (stats->lnZ_lo + stats->lnZ_hi)) : stats->lnZ_hi;
    stats->err_out_bound = err_out_bound;
    stats->pages_opened = pages_opened;
    stats->pages_total = np;
    stats->tokens_eval = tokens_eval;
    stats->certified = certified;

    free(scratch);
    free(page_num_ex);
    free(expanded);
    free(heap.data);
    return 0;
}

static inline void xeno_thermo_attn_oracle(
    const float *K,
    const float *V,
    uint32_t     n,
    uint32_t     d_k,
    uint32_t     d_v,
    const float *q,
    double       beta,
    double      *out_vec,
    double      *out_lnz
) {
    double m = -DBL_MAX;
    double *scores = (double *)malloc((size_t)n * sizeof(double));
    if (!scores) return;
    for (uint32_t t = 0u; t < n; ++t) {
        double s = xeno_thermo_dot_f32_f64(q, K + (size_t)t * (size_t)d_k, d_k);
        scores[t] = s;
        if (s > m) m = s;
    }
    memset(out_vec, 0, (size_t)d_v * sizeof(double));
    double z = 0.0;
    for (uint32_t t = 0u; t < n; ++t) {
        double w = exp(beta * (scores[t] - m));
        z += w;
        const float *vt = V + (size_t)t * (size_t)d_v;
        for (uint32_t d = 0u; d < d_v; ++d) {
            out_vec[d] += w * (double)vt[d];
        }
    }
    double inv_z = 1.0 / z;
    for (uint32_t d = 0u; d < d_v; ++d) {
        out_vec[d] *= inv_z;
    }
    if (out_lnz) *out_lnz = beta * m + log(z);
    free(scores);
}

#ifdef __cplusplus
}
#endif

#endif /* XENO_THERMO_ATTN_H */
