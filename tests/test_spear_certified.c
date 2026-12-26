/* Standalone verification suite for core/xeno_spear_certified.h (P1 + P2). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "xeno_spear_certified.h"

static size_t ref_lower_bound_f32(const float *keys, size_t n, float q, size_t *cmps_out) {
    size_t lo = 0u, hi = n, cmps = 0u;
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        ++cmps;
        if (keys[mid] < q) lo = mid + 1u;
        else hi = mid;
    }
    if (cmps_out != NULL) *cmps_out = cmps;
    return lo;
}

static size_t ref_lower_bound_u64(const uint64_t *keys, size_t n, uint64_t q, size_t *cmps_out) {
    size_t lo = 0u, hi = n, cmps = 0u;
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        ++cmps;
        if (keys[mid] < q) lo = mid + 1u;
        else hi = mid;
    }
    if (cmps_out != NULL) *cmps_out = cmps;
    return lo;
}

static uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static int test_p1_certified_filter(void) {
    const size_t grid_n = 200001u;
    double min_margin = 1e30;
    size_t false_neg = 0u;

    for (size_t i = 0u; i < grid_n; ++i) {
        float x = -3.0f + 6.0f * (float)i / (float)(grid_n - 1u);
        float exact = expf(-(x * x));
        float ub = xeno_spear_rbf_upper_bound_f32(x);
        double margin = (double)ub - (double)exact;
        if (margin < min_margin) min_margin = margin;
        if (ub < exact) ++false_neg;
    }

    /* Out-of-range & special IEEE values */
    const float specials[] = {-10.0f, -3.0001f, 3.0001f, 10.0f, (float)-INFINITY, (float)INFINITY};
    for (size_t i = 0u; i < sizeof(specials) / sizeof(specials[0]); ++i) {
        float x = specials[i];
        float exact = expf(-(x * x));
        float ub = xeno_spear_rbf_upper_bound_f32(x);
        if (ub < exact) ++false_neg;
    }
    if (!isinf(xeno_spear_rbf_upper_bound_f32((float)NAN))) {
        fprintf(stderr, "FAIL: NaN upper bound must be +INFINITY\n");
        return 1;
    }
    if (false_neg != 0u) {
        fprintf(stderr, "FAIL: P1 filter had %zu false negatives (min_margin=%.3e)\n", false_neg, min_margin);
        return 1;
    }

    /* Batch fast-reject check across 16,384 points and 3 thresholds */
    const size_t n = 16384u;
    float *xs = (float *)malloc(n * sizeof(float));
    uint8_t *mask = (uint8_t *)malloc(n * sizeof(uint8_t));
    if (!xs || !mask) {
        free(xs);
        free(mask);
        return 1;
    }
    for (size_t i = 0u; i < n; ++i) {
        xs[i] = -3.0f + 6.0f * (float)i / (float)(n - 1u);
    }

    const float thresholds[] = {0.1f, 0.5f, 0.9f};
    double prune_05 = 0.0;
    for (size_t t = 0u; t < 3u; ++t) {
        size_t pruned = 0u;
        xeno_spear_topk_fast_reject_f32(xs, n, thresholds[t], mask, &pruned);
        for (size_t i = 0u; i < n; ++i) {
            float exact = expf(-(xs[i] * xs[i]));
            if (exact >= thresholds[t] && mask[i] == 0u) ++false_neg;
        }
        double pct = 100.0 * (double)pruned / (double)n;
        if (t == 1u) prune_05 = pct;
        printf("[P1] thr=%.1f pruned=%zu/%zu (%.2f%%) false_neg=%zu\n",
               thresholds[t], pruned, n, pct, false_neg);
    }

    /* NaN threshold keeps all */
    size_t nan_pruned = 99u;
    xeno_spear_topk_fast_reject_f32(xs, n, (float)NAN, mask, &nan_pruned);
    if (nan_pruned != 0u) {
        fprintf(stderr, "FAIL: NaN threshold must keep all\n");
        free(xs);
        free(mask);
        return 1;
    }

    free(xs);
    free(mask);
    printf("[P1] grid=%zu min_margin=%.3e false_neg=%zu prune@0.5=%.2f%%\n",
           grid_n, min_margin, false_neg, prune_05);
    if (false_neg != 0u || prune_05 <= 40.0) {
        fprintf(stderr, "FAIL: P1 invariants violated\n");
        return 1;
    }
    return 0;
}

static int test_p2_float_index(void) {
    uint32_t rng = 0xC0FFEE42u;
    const size_t n = 8192u;
    float *skew = (float *)malloc(n * sizeof(float));
    float *unif = (float *)malloc(n * sizeof(float));
    float *dups = (float *)malloc(1024u * sizeof(float));
    if (!skew || !unif || !dups) {
        free(skew);
        free(unif);
        free(dups);
        return 1;
    }

    for (size_t i = 0u; i < n; ++i) {
        float t = (float)i / (float)(n - 1u);
        skew[i] = t * t * 100.0f;
        unif[i] = t * 100.0f;
    }
    for (size_t i = 0u; i < 1024u; ++i) {
        dups[i] = (float)(i / 8u) * 0.5f;
    }

    size_t err_skew = xeno_spear_learned_compute_err_f32(skew, n, XENO_SPEAR_CDF_SQRT);
    size_t err_unif = xeno_spear_learned_compute_err_f32(unif, n, XENO_SPEAR_CDF_LINEAR);
    size_t err_dups = xeno_spear_learned_compute_err_f32(dups, 1024u, XENO_SPEAR_CDF_LINEAR);

    size_t mismatches = 0u, ref_cmps_s = 0u, lrn_cmps_s = 0u, ref_cmps_u = 0u, lrn_cmps_u = 0u;
    const size_t qn = 10000u;
    for (size_t i = 0u; i < qn; ++i) {
        size_t idx = (size_t)(xorshift32(&rng) % n);
        float q_s = skew[idx];
        float q_u = unif[idx];
        if (i % 5u == 0u && idx + 1u < n) {
            q_s = 0.5f * (skew[idx] + skew[idx + 1u]);
            q_u = 0.5f * (unif[idx] + unif[idx + 1u]);
        } else if (i % 100u == 1u) {
            q_s = -5.0f;
            q_u = 105.0f;
        }
        size_t rc = 0u, lc = 0u;
        size_t r_pos = ref_lower_bound_f32(skew, n, q_s, &rc);
        size_t l_pos = xeno_spear_learned_lower_bound_f32(skew, n, q_s, err_skew, XENO_SPEAR_CDF_SQRT, &lc);
        if (r_pos != l_pos) ++mismatches;
        ref_cmps_s += rc;
        lrn_cmps_s += lc;

        rc = 0u; lc = 0u;
        r_pos = ref_lower_bound_f32(unif, n, q_u, &rc);
        l_pos = xeno_spear_learned_lower_bound_f32(unif, n, q_u, err_unif, XENO_SPEAR_CDF_LINEAR, &lc);
        if (r_pos != l_pos) ++mismatches;
        ref_cmps_u += rc;
        lrn_cmps_u += lc;
    }

    for (size_t i = 0u; i < 2048u; ++i) {
        float q = (float)(xorshift32(&rng) % 140u) * 0.5f - 2.0f;
        size_t r_pos = ref_lower_bound_f32(dups, 1024u, q, NULL);
        size_t l_pos = xeno_spear_learned_lower_bound_f32(dups, 1024u, q, err_dups, XENO_SPEAR_CDF_LINEAR, NULL);
        if (r_pos != l_pos) ++mismatches;
    }

    printf("[P2-f32-sqrt] N=%zu max_err=%zu mismatches=%zu avg_cmp=%.2f->%.2f\n",
           n, err_skew, mismatches, (double)ref_cmps_s / (double)qn, (double)lrn_cmps_s / (double)qn);
    printf("[P2-f32-lin ] N=%zu max_err=%zu mismatches=%zu avg_cmp=%.2f->%.2f\n",
           n, err_unif, mismatches, (double)ref_cmps_u / (double)qn, (double)lrn_cmps_u / (double)qn);

    free(skew);
    free(unif);
    free(dups);
    if (mismatches != 0u || lrn_cmps_s >= ref_cmps_s || lrn_cmps_u >= ref_cmps_u) {
        fprintf(stderr, "FAIL: P2 float index invariants violated\n");
        return 1;
    }
    return 0;
}

static int test_p2_u64_offset_index(void) {
    uint32_t rng = 0x51A7F00Du;
    const size_t n_lin = 16384u;
    const size_t n_sq = 8192u;
    uint64_t *offs_lin = (uint64_t *)malloc(n_lin * sizeof(uint64_t));
    uint64_t *offs_sq = (uint64_t *)malloc(n_sq * sizeof(uint64_t));
    if (!offs_lin || !offs_sq) {
        free(offs_lin);
        free(offs_sq);
        return 1;
    }

    /* Simulate .xnt variable block offsets (~16KB compressed blocks, +/- ~2KB jitter) */
    offs_lin[0] = 0u;
    for (size_t i = 1u; i < n_lin; ++i) {
        uint64_t step = 12000u + (uint64_t)(xorshift32(&rng) % 512u);
        offs_lin[i] = offs_lin[i - 1u] + step;
    }
    for (size_t i = 0u; i < n_sq; ++i) {
        offs_sq[i] = (uint64_t)i * (uint64_t)i * 64u;
    }

    size_t err_lin = xeno_spear_learned_compute_err_u64(offs_lin, n_lin, XENO_SPEAR_CDF_LINEAR);
    size_t err_sq = xeno_spear_learned_compute_err_u64(offs_sq, n_sq, XENO_SPEAR_CDF_SQRT);

    size_t mismatches = 0u, ref_cmps_l = 0u, lrn_cmps_l = 0u, ref_cmps_s = 0u, lrn_cmps_s = 0u;
    const size_t qn = 10000u;
    for (size_t i = 0u; i < qn; ++i) {
        size_t idx_l = (size_t)(xorshift32(&rng) % n_lin);
        uint64_t ql = offs_lin[idx_l];
        if (i % 4u == 0u) ql += (uint64_t)(xorshift32(&rng) % 64u);
        else if (i == 1u) ql = offs_lin[n_lin - 1u] + 1000u;
        size_t rc = 0u, lc = 0u;
        size_t rp = ref_lower_bound_u64(offs_lin, n_lin, ql, &rc);
        size_t lp = xeno_spear_learned_lower_bound_u64(offs_lin, n_lin, ql, err_lin, XENO_SPEAR_CDF_LINEAR, &lc);
        if (rp != lp) ++mismatches;
        ref_cmps_l += rc;
        lrn_cmps_l += lc;

        size_t idx_s = (size_t)(xorshift32(&rng) % n_sq);
        uint64_t qs = offs_sq[idx_s];
        if (i % 4u == 0u) qs += (uint64_t)(xorshift32(&rng) % 32u);
        rc = 0u; lc = 0u;
        rp = ref_lower_bound_u64(offs_sq, n_sq, qs, &rc);
        lp = xeno_spear_learned_lower_bound_u64(offs_sq, n_sq, qs, err_sq, XENO_SPEAR_CDF_SQRT, &lc);
        if (rp != lp) ++mismatches;
        ref_cmps_s += rc;
        lrn_cmps_s += lc;
    }

    printf("[P2-u64-lin ] N=%zu max_err=%zu mismatches=%zu avg_cmp=%.2f->%.2f\n",
           n_lin, err_lin, mismatches, (double)ref_cmps_l / (double)qn, (double)lrn_cmps_l / (double)qn);
    printf("[P2-u64-sqrt] N=%zu max_err=%zu mismatches=%zu avg_cmp=%.2f->%.2f\n",
           n_sq, err_sq, mismatches, (double)ref_cmps_s / (double)qn, (double)lrn_cmps_s / (double)qn);

    free(offs_lin);
    free(offs_sq);
    if (mismatches != 0u || lrn_cmps_l >= ref_cmps_l || lrn_cmps_s >= ref_cmps_s) {
        fprintf(stderr, "FAIL: P2 u64 offset index invariants violated\n");
        return 1;
    }
    return 0;
}

int main(void) {
    int rc = 0;
    rc |= test_p1_certified_filter();
    rc |= test_p2_float_index();
    rc |= test_p2_u64_offset_index();
    printf(rc == 0 ? "ALL XENO SPEAR CERTIFIED PRIMITIVES PASS\n" : "FAILURE\n");
    return rc == 0 ? 0 : 1;
}
