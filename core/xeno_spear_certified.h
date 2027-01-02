/*
 * core/xeno_spear_certified.h — Certified Exact Primitives from bahira/superspear
 *
 * Provenance: bahira/superspear@5956f33
 *   - include/usecases/spear_certified_filter.h (interval B&B upper envelope)
 *   - include/usecases/spear_learned_index.h    (exact-window learned CDF index)
 *
 * Zero-dependency, header-only, strict C99. Compile with:
 *   gcc -O3 -ffp-contract=off -Wall -Wextra -Werror -std=c99 -Icore ... -lm
 *
 * Guarantees (enforced by tests/test_spear_certified.c):
 *   1. P1 Fast-Reject Filter: xeno_spear_rbf_upper_bound_f32(x) >= expf(-(x*x))
 *      on [-3, 3] (interval B&B certified, minMargin >= 9.783e-7); NaN never pruned;
 *      0 false negatives.
 *   2. P2 Exact-Window Learned CDF Index (float & uint64_t):
 *      Identical output to binary-search lower_bound on every sorted array
 *      (0 mismatches guaranteed via exactness fallback guards).
 */

#ifndef XENO_SPEAR_CERTIFIED_H
#define XENO_SPEAR_CERTIFIED_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * P1: Certified Interval Branch-and-Bound Fast-Reject Filter for exp(-x^2)
 * ============================================================================ */

static inline float xeno_spear_rbf_upper_bound_f32(float x) {
    if (isnan(x)) return (float)INFINITY;
    if (x < -3.0f || x > 3.0f) return expf(-(x * x));
    const float x2 = x * x;
    const float m = (x2 < 2.51041600f) ? x2 : 2.51041600f;
    return (-0.673499660f * sqrtf(m)) + 1.18451900f;
}

static inline void xeno_spear_topk_fast_reject_f32(
    const float * restrict x,
    size_t n,
    float threshold,
    uint8_t * restrict keep_mask,
    size_t * restrict pruned_out
) {
    if (n > 0u && (x == NULL || keep_mask == NULL)) {
        if (pruned_out != NULL) *pruned_out = 0u;
        return;
    }
    if (isnan(threshold)) {
        for (size_t i = 0u; i < n; ++i) {
            keep_mask[i] = 1u;
        }
        if (pruned_out != NULL) *pruned_out = 0u;
        return;
    }

    size_t pruned = 0u;
    for (size_t i = 0u; i < n; ++i) {
        if (xeno_spear_rbf_upper_bound_f32(x[i]) < threshold) {
            keep_mask[i] = 0u;
            ++pruned;
        } else {
            keep_mask[i] = 1u;
        }
    }
    if (pruned_out != NULL) *pruned_out = pruned;
}

/* ============================================================================
 * P2: Exact-Window Learned CDF Index (float & uint64_t monotonic offset tables)
 * ============================================================================ */

typedef enum XenoSpearCdfModel {
    XENO_SPEAR_CDF_LINEAR = 0,
    XENO_SPEAR_CDF_SQRT   = 1
} XenoSpearCdfModel;

static inline float xeno_spear_cdf_eval_f32(float u, XenoSpearCdfModel model) {
    if (u <= 0.0f) return 0.0f;
    if (u >= 1.0f) return 1.0f;
    if (model == XENO_SPEAR_CDF_SQRT) return sqrtf(u);
    return u;
}

static inline double xeno_spear_cdf_eval_f64(double u, XenoSpearCdfModel model) {
    if (u <= 0.0) return 0.0;
    if (u >= 1.0) return 1.0;
    if (model == XENO_SPEAR_CDF_SQRT) return sqrt(u);
    return u;
}

/* --- float keys API --- */

static inline size_t xeno_spear_learned_predict_pos_f32(
    float q,
    float kmin,
    float kmax,
    size_t n,
    XenoSpearCdfModel model
) {
    if (n <= 1u || isnan(q) || isnan(kmin) || isnan(kmax) || kmax <= kmin || q <= kmin) return 0u;
    if (q >= kmax) return n - 1u;
    const double span = (double)kmax - (double)kmin;
    if (!isfinite(span) || span <= 0.0) return 0u;
    double u = ((double)q - (double)kmin) / ((span > 1.0e-12) ? span : 1.0e-12);
    if (!isfinite(u) || u <= 0.0) return 0u;
    if (u >= 1.0) return n - 1u;
    double p_norm = xeno_spear_cdf_eval_f64(u, model);
    if (!isfinite(p_norm) || p_norm <= 0.0) return 0u;
    if (p_norm >= 1.0) return n - 1u;
    const double pos = p_norm * (double)(n - 1u);
    if (!isfinite(pos) || pos <= 0.0) return 0u;
    if (pos >= (double)(n - 1u)) return n - 1u;
    size_t pred = (size_t)llround(pos);
    return (pred >= n) ? (n - 1u) : pred;
}

static inline size_t xeno_spear_learned_compute_err_f32(
    const float * restrict keys,
    size_t n,
    XenoSpearCdfModel model
) {
    if (n <= 1u || keys == NULL) return 0u;
    const float kmin = keys[0];
    const float kmax = keys[n - 1u];
    size_t max_err = 0u;
    for (size_t i = 0u; i < n; ++i) {
        const size_t pred = xeno_spear_learned_predict_pos_f32(keys[i], kmin, kmax, n, model);
        const size_t err = (pred > i) ? (pred - i) : (i - pred);
        if (err > max_err) max_err = err;
    }
    return max_err;
}

static inline size_t xeno_spear_learned_lower_bound_f32(
    const float * restrict keys,
    size_t n,
    float q,
    size_t exact_err,
    XenoSpearCdfModel model,
    size_t * restrict cmp_out
) {
    size_t cmps = 0u;
    if (n == 0u || keys == NULL || isnan(q) || isnan(keys[0]) || isnan(keys[n - 1u]) || q <= keys[0]) {
        if (cmp_out != NULL) *cmp_out = 0u;
        return 0u;
    }
    if (q > keys[n - 1u]) {
        if (cmp_out != NULL) *cmp_out = 0u;
        return n;
    }
    const size_t pred_raw = xeno_spear_learned_predict_pos_f32(q, keys[0], keys[n - 1u], n, model);
    const size_t pred = (pred_raw >= n) ? (n - 1u) : pred_raw;
    size_t lo = (pred > exact_err) ? (pred - exact_err) : 0u;
    size_t hi = (exact_err < n - pred - 1u) ? (pred + exact_err + 1u) : n;

    /* Exactness fallback guards: preserve exact lower_bound on absent/duplicate/unsampled keys */
    if (lo > 0u) {
        ++cmps;
        if (keys[lo - 1u] >= q) lo = 0u;
    }
    if (hi < n) {
        ++cmps;
        if (keys[hi] < q) hi = n;
    }
    while (lo < hi) {
        const size_t mid = lo + ((hi - lo) >> 1);
        ++cmps;
        if (keys[mid] < q) lo = mid + 1u;
        else hi = mid;
    }
    if (cmp_out != NULL) *cmp_out = cmps;
    return lo;
}

/* --- uint64_t monotonic offset-table API (.xnt / xeno_container / osfs chunks) --- */

static inline size_t xeno_spear_learned_predict_pos_u64(
    uint64_t q,
    uint64_t kmin,
    uint64_t kmax,
    size_t n,
    XenoSpearCdfModel model
) {
    if (n <= 1u || kmax <= kmin || q <= kmin) return 0u;
    if (q >= kmax) return n - 1u;
    const uint64_t span = kmax - kmin;
    if (span == 0u) return 0u;
    double u = (double)(q - kmin) / (double)span;
    if (!isfinite(u) || u <= 0.0) return 0u;
    if (u >= 1.0) return n - 1u;
    double p_norm = xeno_spear_cdf_eval_f64(u, model);
    if (!isfinite(p_norm) || p_norm <= 0.0) return 0u;
    if (p_norm >= 1.0) return n - 1u;
    const double pos = p_norm * (double)(n - 1u);
    if (!isfinite(pos) || pos <= 0.0) return 0u;
    if (pos >= (double)(n - 1u)) return n - 1u;
    size_t pred = (size_t)llround(pos);
    return (pred >= n) ? (n - 1u) : pred;
}

static inline size_t xeno_spear_learned_compute_err_u64(
    const uint64_t * restrict keys,
    size_t n,
    XenoSpearCdfModel model
) {
    if (n <= 1u || keys == NULL) return 0u;
    const uint64_t kmin = keys[0];
    const uint64_t kmax = keys[n - 1u];
    size_t max_err = 0u;
    for (size_t i = 0u; i < n; ++i) {
        const size_t pred = xeno_spear_learned_predict_pos_u64(keys[i], kmin, kmax, n, model);
        const size_t err = (pred > i) ? (pred - i) : (i - pred);
        if (err > max_err) max_err = err;
    }
    return max_err;
}

static inline size_t xeno_spear_learned_lower_bound_u64(
    const uint64_t * restrict keys,
    size_t n,
    uint64_t q,
    size_t exact_err,
    XenoSpearCdfModel model,
    size_t * restrict cmp_out
) {
    size_t cmps = 0u;
    if (n == 0u || keys == NULL || q <= keys[0]) {
        if (cmp_out != NULL) *cmp_out = 0u;
        return 0u;
    }
    if (q > keys[n - 1u]) {
        if (cmp_out != NULL) *cmp_out = 0u;
        return n;
    }
    const size_t pred_raw = xeno_spear_learned_predict_pos_u64(q, keys[0], keys[n - 1u], n, model);
    const size_t pred = (pred_raw >= n) ? (n - 1u) : pred_raw;
    size_t lo = (pred > exact_err) ? (pred - exact_err) : 0u;
    size_t hi = (exact_err < n - pred - 1u) ? (pred + exact_err + 1u) : n;

    /* Exactness fallback guards: preserve exact lower_bound on absent/duplicate/unsampled keys */
    if (lo > 0u) {
        ++cmps;
        if (keys[lo - 1u] >= q) lo = 0u;
    }
    if (hi < n) {
        ++cmps;
        if (keys[hi] < q) hi = n;
    }
    while (lo < hi) {
        const size_t mid = lo + ((hi - lo) >> 1);
        ++cmps;
        if (keys[mid] < q) lo = mid + 1u;
        else hi = mid;
    }
    if (cmp_out != NULL) *cmp_out = cmps;
    return lo;
}

#ifdef __cplusplus
}
#endif

#endif /* XENO_SPEAR_CERTIFIED_H */
