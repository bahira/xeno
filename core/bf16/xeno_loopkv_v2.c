#define XENO_BUILDING_DLL 1
#include "xeno_bf16_v3.h"

#include <immintrin.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * XENO-LoopKV v2 (Wave 2C):
 *   1. SPEAR Causal KV Eviction Score (4.5*S + A + R, SPEAR-FAST-SLOTS.md §10.2)
 *   2. Temporal Isometric L2 Page Index + 1-Spike Peel (XPv4 Thm 4 + Joyau V)
 *   3. 1-Pass Thermodynamics: ln Z, S, N_eff, C_V, d_int & Flat-Attention Guard
 *      (XENO-SCHRÖDINGER-FLOW.md + monographie.html Joyau VI)
 * ========================================================================= */

static inline float l2_dist2_avx2(const float *a, const float *b, size_t dim) {
    __m256 acc = _mm256_setzero_ps();
    size_t d = 0;
    for (; d + 8u <= dim; d += 8u) {
        __m256 diff = _mm256_sub_ps(_mm256_loadu_ps(a + d), _mm256_loadu_ps(b + d));
        acc = _mm256_fmadd_ps(diff, diff, acc);
    }
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(lo);
    lo = _mm_add_ps(lo, sh);
    sh = _mm_movehl_ps(sh, lo);
    float sum = _mm_cvtss_f32(_mm_add_ss(lo, sh));
    for (; d < dim; d++) {
        float diff = a[d] - b[d];
        sum += diff * diff;
    }
    return sum;
}

static inline float dot_avx2(const float *a, const float *b, size_t dim) {
    __m256 acc = _mm256_setzero_ps();
    size_t d = 0;
    for (; d + 8u <= dim; d += 8u) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + d), _mm256_loadu_ps(b + d), acc);
    }
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(lo);
    lo = _mm_add_ps(lo, sh);
    sh = _mm_movehl_ps(sh, lo);
    float sum = _mm_cvtss_f32(_mm_add_ss(lo, sh));
    for (; d < dim; d++) sum += a[d] * b[d];
    return sum;
}

/* 1. SPEAR Causal KV Eviction: score[t] = 4.5*S_t + A_t + R_t */
XENO_V3_EXPORT void xeno_loopkv_evict_scores_f32(
    const float *attn_sum, const float *attn_recent,
    size_t seq_len, size_t sink_tokens, size_t recent_window,
    float *scores_out
) {
    if (!scores_out || seq_len == 0) return;

    float max_a = 1e-12f;
    float max_r = 1e-12f;
    for (size_t t = 0; t < seq_len; t++) {
        if (attn_sum && attn_sum[t] > max_a) max_a = attn_sum[t];
        if (attn_recent && attn_recent[t] > max_r) max_r = attn_recent[t];
    }
    const float inv_a = 1.0f / max_a;
    const float inv_r = 1.0f / max_r;
    const size_t recent_start = (seq_len > recent_window) ? (seq_len - recent_window) : 0u;

    for (size_t t = 0; t < seq_len; t++) {
        float s_term = (t < sink_tokens) ? 4.5f : 0.0f;
        float a_term = attn_sum ? (attn_sum[t] * inv_a) : 0.0f;
        float r_term = 0.0f;
        if (t >= recent_start) {
            r_term = attn_recent ? (1.0f + attn_recent[t] * inv_r) : 1.0f;
        } else if (attn_recent) {
            r_term = attn_recent[t] * inv_r;
        }
        scores_out[t] = s_term + a_term + r_term;
    }
}

typedef struct {
    float  score;
    size_t idx;
} xeno_score_idx_t;

static int cmp_score_desc(const void *pa, const void *pb) {
    const xeno_score_idx_t *a = (const xeno_score_idx_t *)pa;
    const xeno_score_idx_t *b = (const xeno_score_idx_t *)pb;
    if (a->score > b->score) return -1;
    if (a->score < b->score) return 1;
    return (a->idx < b->idx) ? -1 : (a->idx > b->idx ? 1 : 0);
}

static int cmp_size_asc(const void *pa, const void *pb) {
    size_t a = *(const size_t *)pa;
    size_t b = *(const size_t *)pb;
    return (a < b) ? -1 : (a > b ? 1 : 0);
}

XENO_V3_EXPORT size_t xeno_loopkv_select_topk(
    const float *scores, size_t seq_len, size_t k, size_t *out_indices
) {
    if (!scores || !out_indices || seq_len == 0 || k == 0) return 0;
    if (k > seq_len) k = seq_len;

    xeno_score_idx_t *arr = (xeno_score_idx_t *)malloc(seq_len * sizeof(xeno_score_idx_t));
    if (!arr) return 0;
    for (size_t i = 0; i < seq_len; i++) {
        arr[i].score = scores[i];
        arr[i].idx   = i;
    }
    qsort(arr, seq_len, sizeof(xeno_score_idx_t), cmp_score_desc);
    for (size_t i = 0; i < k; i++) out_indices[i] = arr[i].idx;
    free(arr);
    /* Preserve temporal causal order for downstream KV attention */
    qsort(out_indices, k, sizeof(size_t), cmp_size_asc);
    return k;
}

/* 2. Build temporal-order Isometric L2 pages with 1-Spike Peel (Joyau V) */
XENO_V3_EXPORT void xeno_loopkv_build_l2_pages(
    const float *keys, size_t n_keys, size_t dim, size_t page_size,
    float *centroids_out, xeno_kv_page_meta_t *meta_out
) {
    if (!keys || !centroids_out || !meta_out || n_keys == 0 || dim == 0 || page_size == 0) return;

    const float eta = 1.00001f;
    size_t n_pages = (n_keys + page_size - 1u) / page_size;

    for (size_t p = 0; p < n_pages; p++) {
        size_t start = p * page_size;
        size_t cnt   = (start + page_size <= n_keys) ? page_size : (n_keys - start);
        float *mu    = centroids_out + p * dim;
        memset(mu, 0, dim * sizeof(float));

        for (size_t i = 0; i < cnt; i++) {
            const float *k = keys + (start + i) * dim;
            for (size_t d = 0; d < dim; d++) mu[d] += k[d];
        }
        float inv_cnt = 1.0f / (float)cnt;
        for (size_t d = 0; d < dim; d++) mu[d] *= inv_cnt;

        float mu_norm2 = dot_avx2(mu, mu, dim);

        /* Find farthest outlier spike & second-farthest radius (1-Spike Peel) */
        float max1_d2 = -1.0f;
        float max2_d2 = 0.0f;
        size_t spike_idx = 0;

        for (size_t i = 0; i < cnt; i++) {
            float d2 = l2_dist2_avx2(keys + (start + i) * dim, mu, dim);
            if (d2 > max1_d2) {
                max2_d2 = (max1_d2 > 0.0f) ? max1_d2 : 0.0f;
                max1_d2 = d2;
                spike_idx = i;
            } else if (d2 > max2_d2) {
                max2_d2 = d2;
            }
        }

        meta_out[p].centroid_norm2  = mu_norm2;
        meta_out[p].r_full          = eta * sqrtf(max1_d2 > 0.0f ? max1_d2 : 0.0f);
        meta_out[p].r_peeled        = eta * sqrtf(max2_d2 > 0.0f ? max2_d2 : 0.0f);
        meta_out[p].spike_local_idx = spike_idx;
        meta_out[p].count           = cnt;
    }
}

/* 3. Isometric L2 + 1-Spike Peel Pruning + 1-Pass Thermodynamics (N_eff, C_V, d_int) */
XENO_V3_EXPORT size_t xeno_loopkv_prune_l2_pages(
    const float *query, const float *keys,
    size_t n_keys, size_t dim, size_t page_size,
    const float *centroids, const xeno_kv_page_meta_t *meta,
    float sigma, float delta_cut,
    size_t *selected_pages, xeno_thermo_audit_t *thermo_out
) {
    if (!query || !keys || !centroids || !meta || !selected_pages || n_keys == 0 || dim == 0 || page_size == 0) {
        return 0;
    }
    if (sigma <= 1e-7f) sigma = 1e-7f;
    if (delta_cut <= 0.0f) delta_cut = 28.0f;

    const size_t n_pages = (n_keys + page_size - 1u) / page_size;
    const double beta = 1.0 / ((double)sigma * (double)sigma);
    const double q_norm2 = (double)dot_avx2(query, query, dim);

    double *page_ub = (double *)malloc(n_pages * sizeof(double));
    if (!page_ub) return 0;

    /* Phase 1: Compute exact Isometric L2 + 1-Spike Peel upper bound per page */
    size_t best_page = 0;
    double best_ub   = -1e300;
    for (size_t p = 0; p < n_pages; p++) {
        const float *mu = centroids + p * dim;
        double q_mu = (double)dot_avx2(query, mu, dim);
        double dist_mu2 = q_norm2 - 2.0 * q_mu + (double)meta[p].centroid_norm2;
        if (dist_mu2 < 0.0) dist_mu2 = 0.0;
        double dist_mu = sqrt(dist_mu2);

        /* Peeled bulk bound: UB(B \ {k*}) */
        double d_min_bulk = dist_mu - (double)meta[p].r_peeled;
        if (d_min_bulk < 0.0) d_min_bulk = 0.0;
        double ub_bulk = -0.5 * beta * d_min_bulk * d_min_bulk;

        /* Exact peeled spike score: s(Q, k*) */
        size_t spike_global = p * page_size + meta[p].spike_local_idx;
        double d2_spike = (double)l2_dist2_avx2(query, keys + spike_global * dim, dim);
        double s_spike  = -0.5 * beta * d2_spike;

        /* Joyau V: max_{t in B} s(Q, K_t) <= max(s(Q, k*), UB(B \ {k*})) */
        double ub = (s_spike > ub_bulk) ? s_spike : ub_bulk;
        page_ub[p] = ub;
        if (ub > best_ub) {
            best_ub   = ub;
            best_page = p;
        }
    }

    /* Phase 2: Probe best page to establish exact lower bound m_best */
    double m_best = -1e300;
    {
        size_t start = best_page * page_size;
        size_t cnt   = meta[best_page].count;
        for (size_t i = 0; i < cnt; i++) {
            double d2 = (double)l2_dist2_avx2(query, keys + (start + i) * dim, dim);
            double s  = -0.5 * beta * d2;
            if (s > m_best) m_best = s;
        }
    }

    /* Phase 3: Select all pages with UB >= m_best - delta_cut, updating m_best */
    size_t n_sel = 0;
    for (size_t p = 0; p < n_pages; p++) {
        if (page_ub[p] >= m_best - (double)delta_cut) {
            selected_pages[n_sel++] = p;
            if (p != best_page) {
                size_t start = p * page_size;
                size_t cnt   = meta[p].count;
                for (size_t i = 0; i < cnt; i++) {
                    double d2 = (double)l2_dist2_avx2(query, keys + (start + i) * dim, dim);
                    double s  = -0.5 * beta * d2;
                    if (s > m_best) m_best = s;
                }
            }
        }
    }

    /* Tight second pass filter using tightened m_best + 1-pass thermodynamics */
    size_t n_final = 0;
    double W = 0.0, sum_dE = 0.0, sum_dE2 = 0.0;
    /* Garde-fou par defaut (P2 item 3): l'audit thermodynamique tourne toujours,
     * meme quand l'appelant passe NULL, pour armer le court-circuit flat-attention. */
    xeno_thermo_audit_t local_audit;
    memset(&local_audit, 0, sizeof(local_audit));
    xeno_thermo_audit_t *th = thermo_out ? thermo_out : &local_audit;
    for (size_t idx = 0; idx < n_sel; idx++) {
        size_t p = selected_pages[idx];
        if (page_ub[p] < m_best - (double)delta_cut) continue;
        selected_pages[n_final++] = p;

        { /* toujours: l'audit arme le garde-fou flat-attention meme si thermo_out==NULL */
            size_t start = p * page_size;
            size_t cnt   = meta[p].count;
            for (size_t i = 0; i < cnt; i++) {
                double d2 = (double)l2_dist2_avx2(query, keys + (start + i) * dim, dim);
                double s  = -0.5 * beta * d2;
                double dE = m_best - s;
                if (dE < 0.0) dE = 0.0;
                double w  = exp(-dE);
                W        += w;
                sum_dE   += w * dE;
                sum_dE2  += w * dE * dE;
            }
        }
    }

    { /* bloc audit (toujours execute) */
        if (W > 0.0) {
            double dE_avg = sum_dE / W;
            double dE2_avg = sum_dE2 / W;
            double cv = dE2_avg - dE_avg * dE_avg;
            if (cv < 0.0) cv = 0.0;
            double S = log(W) + dE_avg;
            double neff = exp(S);
            th->ln_z              = m_best + log(W);
            th->entropy_s         = S;
            th->n_eff             = neff;
            th->c_v               = cv;
            th->d_int             = 2.0 * cv;
            th->is_flat_attention = (neff > 0.25 * (double)n_keys) ? 1 : 0;
        } else {
            memset(th, 0, sizeof(*th));
        }
    }

    /* Court-circuit flat-attention par defaut: attention plate => garder TOUTES les
     * pages (brute force exact), le pruning par bornes n'y sert a rien (reel:
     * N_eff sharp 13.7 vs flat 1023.7, real-kv-validation).
     * shortcut: selected_pages doit pouvoir contenir n_pages entrees; si un caller
     * alloue moins, passer un buffer de taille n_pages avant d'appeler. */
    if (th->is_flat_attention) {
        for (size_t p = 0; p < n_pages; p++) selected_pages[p] = p;
        free(page_ub);
        return n_pages;
    }

    free(page_ub);
    return n_final;
}

/* =========================================================================
 * 4. Fixed-capacity KV cache with SPEAR eviction (4.5*S + A + R)
 *
 * Slots hold KV pairs; a global position counter keeps the temporal order.
 * On overflow the slot with the lowest score from xeno_loopkv_evict_scores_f32
 * is dropped, using the accumulated attention mass (attn_sum) and the mass
 * received while inside the recent window (attn_recent). Sink tokens and the
 * recent window get their bonus from the same formula that was measured
 * offline on real KV (+2.77 pts over H2O at keep=256).
 *
 * shortcut: eviction sorts the slots (O(len log len)) per append - fine for a
 * few thousand tokens; move to a heap if the cache must scale further.
 * ========================================================================= */
struct xeno_kvcache {
    size_t   capacity, dim, sink, recent, len;
    int      policy;
    uint64_t next_pos;      /* global position of the next appended token */
    size_t   evictions;
    float   *k, *v;         /* capacity x dim */
    float   *attn_sum;      /* per slot: accumulated attention mass */
    float   *attn_tail;     /* per slot: decayed mass from the recent queries (TAIL policy) */
    float   *attn_dec;      /* per slot: aging mass A_dec (DECAY policy) */
    float    gamma;         /* DECAY: decay per query */
    float   *attn_recent;   /* per slot: mass while inside the recent window */
    uint64_t *pos;          /* per slot: global position */
    float   *tmp;           /* scratch: probabilities / scores (capacity) */
    size_t  *ord;           /* scratch: slot order (capacity) */
    float   *tmp_as, *tmp_ar;
    float   *last_p;        /* INFLUENCE: normalized probabilities of the last attention */
    float   *last_o;        /* INFLUENCE: output of the last attention */
    int      has_last;
};

XENO_V3_EXPORT xeno_kvcache_t *xeno_kvcache_new(
    size_t capacity, size_t dim, size_t sink_tokens, size_t recent_window, int policy
) {
    if (capacity == 0 || dim == 0) return NULL;
    if (sink_tokens + recent_window > capacity) return NULL;
    xeno_kvcache_t *c = (xeno_kvcache_t *)calloc(1, sizeof *c);
    if (!c) return NULL;
    c->capacity = capacity; c->dim = dim;
    c->sink = sink_tokens; c->recent = recent_window;
    c->policy = policy;
    c->gamma = 0.85f;
    if (policy == XENO_KV_POLICY_DECAY) {
        const char *ev = getenv("XENO_KV_DECAY_GAMMA");
        if (ev && ev[0]) {
            float g = (float)atof(ev);
            if (g > 0.0f && g <= 1.0f) c->gamma = g;
        }
    }
    c->k         = (float *)malloc(capacity * dim * sizeof(float));
    c->v         = (float *)malloc(capacity * dim * sizeof(float));
    c->attn_sum  = (float *)calloc(capacity, sizeof(float));
    c->attn_tail = (float *)calloc(capacity, sizeof(float));
    c->attn_dec  = (float *)calloc(capacity, sizeof(float));
    c->attn_recent = (float *)calloc(capacity, sizeof(float));
    c->pos       = (uint64_t *)calloc(capacity, sizeof(uint64_t));
    c->tmp       = (float *)malloc(capacity * sizeof(float));
    c->ord       = (size_t *)malloc(capacity * sizeof(size_t));
    c->tmp_as    = (float *)malloc(capacity * sizeof(float));
    c->tmp_ar    = (float *)malloc(capacity * sizeof(float));
    c->last_p    = (float *)calloc(capacity, sizeof(float));
    c->last_o    = (float *)calloc(dim, sizeof(float));
    if (!c->k || !c->v || !c->attn_sum || !c->attn_tail || !c->attn_dec || !c->attn_recent || !c->pos ||
        !c->tmp || !c->ord || !c->tmp_as || !c->tmp_ar || !c->last_p || !c->last_o) {
        xeno_kvcache_free(c);
        return NULL;
    }
    return c;
}

XENO_V3_EXPORT void xeno_kvcache_free(xeno_kvcache_t *c) {
    if (!c) return;
    free(c->k); free(c->v); free(c->attn_sum); free(c->attn_tail); free(c->attn_dec); free(c->attn_recent);
    free(c->pos); free(c->tmp); free(c->ord); free(c->tmp_as); free(c->tmp_ar);
    free(c->last_p); free(c->last_o);
    free(c);
}

XENO_V3_EXPORT size_t xeno_kvcache_len(const xeno_kvcache_t *c) { return c ? c->len : 0; }
XENO_V3_EXPORT size_t xeno_kvcache_evictions(const xeno_kvcache_t *c) { return c ? c->evictions : 0; }

static size_t kvcache_pick_victim(xeno_kvcache_t *c) {
    const size_t n = c->len;
    if (c->policy == XENO_KV_POLICY_LRU) {
        size_t oldest = 0;
        for (size_t i = 1; i < n; i++) if (c->pos[i] < c->pos[oldest]) oldest = i;
        return oldest;
    }
    if (c->policy == XENO_KV_POLICY_DECAY) {
        /* aging: raw score 4.5*S + A_dec, smallest wins, ties -> oldest pos (item 8) */
        size_t best = 0;
        float bs = INFINITY;
        for (size_t i = 0; i < n; i++) {
            float sc = (c->pos[i] < c->sink) ? 4.5f : 0.0f;
            sc += c->attn_dec[i];
            if (sc < bs - 1e-9f || (fabsf(sc - bs) <= 1e-9f && c->pos[i] < c->pos[best])) { bs = sc; best = i; }
        }
        return best;
    }
    if (c->policy == XENO_KV_POLICY_INFLUENCE && c->has_last) {
        /* exact leave-one-out: removing s changes the output by -p_s/(1-p_s)*(v_s - o) */
        size_t best = 0;
        float best_inf = INFINITY;
        for (size_t s = 0; s < n; s++) {
            float p = c->last_p[s];
            if (p > 0.999f) p = 0.999f;
            if (p <= 0.0f) return s;               /* never attended: zero influence */
            float infl = (p / (1.0f - p)) * sqrtf(l2_dist2_avx2(c->v + s * c->dim, c->last_o, c->dim));
            if (infl < best_inf) { best_inf = infl; best = s; }
        }
        return best;
    }
    for (size_t i = 0; i < n; i++) c->ord[i] = i;
    /* insertion sort by position (slots are few; order is nearly sorted) */
    for (size_t i = 1; i < n; i++) {
        size_t x = c->ord[i];
        size_t j = i;
        while (j > 0 && c->pos[c->ord[j-1]] > c->pos[x]) { c->ord[j] = c->ord[j-1]; j--; }
        c->ord[j] = x;
    }
    for (size_t j = 0; j < n; j++) {
        c->tmp_as[j] = (c->policy == XENO_KV_POLICY_SPEAR_TAIL || c->policy == XENO_KV_POLICY_HYBRID) ? c->attn_tail[c->ord[j]] : c->attn_sum[c->ord[j]];
        c->tmp_ar[j] = c->attn_recent[c->ord[j]];
    }
    /* Temporal view: the j-th oldest slot is treated as position j. True sink
     * tokens are never evicted (4.5 dominates), so the bonus mapping holds. */
    xeno_loopkv_evict_scores_f32(c->tmp_as, c->tmp_ar, n, c->sink, c->recent, c->tmp);
    size_t worst = 0;
    for (size_t j = 1; j < n; j++) if (c->tmp[j] < c->tmp[worst]) worst = j;
    if (c->policy == XENO_KV_POLICY_HYBRID && c->has_last) {
        /* two different signals: recent mass (future usefulness) + local sensitivity.
         * Each is normalized to its max, then summed - equal weight, no magic lambda. */
        float maxs = 0.0f, maxi = 0.0f;
        for (size_t j = 0; j < n; j++) {
            float p = c->last_p[c->ord[j]];
            if (p > 0.999f) p = 0.999f;
            c->tmp_ar[j] = (p / (1.0f - p)) * sqrtf(l2_dist2_avx2(c->v + c->ord[j] * c->dim, c->last_o, c->dim));
            if (c->tmp[j] > maxs) maxs = c->tmp[j];
            if (c->tmp_ar[j] > maxi) maxi = c->tmp_ar[j];
        }
        if (maxs > 0.0f && maxi > 0.0f) {
            worst = 0;
            float best = c->tmp[0] / maxs + c->tmp_ar[0] / maxi;
            for (size_t j = 1; j < n; j++) {
                float comb = c->tmp[j] / maxs + c->tmp_ar[j] / maxi;
                if (comb < best) { best = comb; worst = j; }
            }
        }
    }
    return c->ord[worst];
}

XENO_V3_EXPORT size_t xeno_kvcache_append(xeno_kvcache_t *c, const float *k, const float *v) {
    if (!c || !k || !v) return 0;
    size_t evicted = 0, slot;
    if (c->len == c->capacity) {
        slot = kvcache_pick_victim(c);
        c->evictions++;
        evicted = 1;
    } else {
        slot = c->len++;
    }
    memcpy(c->k + slot * c->dim, k, c->dim * sizeof(float));
    memcpy(c->v + slot * c->dim, v, c->dim * sizeof(float));
    c->attn_sum[slot] = 0.0f;
    c->attn_tail[slot] = 0.0f;
    c->attn_dec[slot] = 0.0f;
    c->attn_recent[slot] = 0.0f;
    c->pos[slot] = c->next_pos++;
    return evicted;
}

XENO_V3_EXPORT size_t xeno_kvcache_attention(xeno_kvcache_t *c, const float *q, float *out) {
    if (!c || !q || !out) return 0;
    memset(out, 0, c->dim * sizeof(float));
    const size_t n = c->len;
    if (n == 0) return 0;

    const float scale = 1.0f / sqrtf((float)c->dim);
    float mx = -INFINITY;
    for (size_t s = 0; s < n; s++) {
        c->tmp[s] = dot_avx2(q, c->k + s * c->dim, c->dim) * scale;
        if (c->tmp[s] > mx) mx = c->tmp[s];
    }
    double sum = 0.0;
    for (size_t s = 0; s < n; s++) {
        float p = expf(c->tmp[s] - mx);
        c->tmp[s] = p;
        sum += (double)p;
    }
    const float inv = (float)(1.0 / sum);
    const uint64_t recent_start = (c->next_pos > c->recent) ? c->next_pos - c->recent : 0u;
    /* TAIL policy: approximate sliding window over the recent queries.
     * shortcut: exponential decay (effective window ~ recent_window) instead of
     * an exact ring (which would cost recent_window x capacity floats per cache);
     * upgrade to the exact ring if the bias ever changes an eviction decision. */
    const float decay = (c->recent > 1) ? 1.0f - 1.0f / (float)c->recent : 0.0f;
    for (size_t s = 0; s < n; s++) {
        const float w = c->tmp[s] * inv;
        const float *vs = c->v + s * c->dim;
        for (size_t d = 0; d < c->dim; d++) out[d] += w * vs[d];
        c->attn_sum[s] += w;
        if (c->policy == XENO_KV_POLICY_DECAY) c->attn_dec[s] = c->gamma * (c->attn_dec[s] + w);
        c->attn_tail[s] = decay * c->attn_tail[s] + w;
        c->last_p[s] = w;
        if (c->pos[s] >= recent_start) c->attn_recent[s] += w;
    }
    memcpy(c->last_o, out, c->dim * sizeof(float));
    c->has_last = 1;
    return n;
}
