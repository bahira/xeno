/*
 * tests/test_dinkelbach_quad.c — Strict Verification & Benchmark Suite for core/xeno_dinkelbach_quad.h
 *
 * SPDX-License-Identifier: MIT
 *
 * Uses explicit CHECK macro (NO <assert.h>, safe under -DNDEBUG).
 * Pass --bench-json to emit measured C99 benchmark metrics as JSON on stdout.
 */

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "xeno_dinkelbach_quad.h"

static int g_checks = 0;
static int g_fails  = 0;

#define CHECK(cond) do {                                                        \
    g_checks++;                                                                 \
    if (!(cond)) {                                                              \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
        g_fails++;                                                              \
    }                                                                           \
} while (0)

static uint64_t g_rng = 0x9E3779B97F4A7C15ULL;

static void rng_seed(uint64_t seed) {
    g_rng = seed;
}

static double rng_u01(void) {
    uint64_t z = (g_rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= (z >> 31);
    return (double)(z >> 11) * (1.0 / 9007199254740992.0);
}

static double rng_gauss(void) {
    double u1 = rng_u01();
    double u2 = rng_u01();
    if (u1 < 1e-12) u1 = 1e-12;
    return sqrt(-2.0 * log(u1)) * cos(6.2831853071795864769 * u2);
}

static double now_ms(void) {
#if defined(_POSIX_C_SOURCE) && _POSIX_C_SOURCE >= 199309L && defined(CLOCK_MONOTONIC)
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
        return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
    }
#endif
    return (double)clock() * (1000.0 / (double)CLOCKS_PER_SEC);
}

/* Fill contiguous localized clusters so each page has tight AABB & ball bounds. */
static void fill_clustered(
    float   *keys,
    uint32_t n,
    uint32_t d,
    uint32_t page_size,
    double   spread,
    double   center_scale
) {
    double *center = (double *)malloc((size_t)d * sizeof(double));
    if (!center) return;
    uint32_t n_pages = (n - 1u) / page_size + 1u;
    for (uint32_t p = 0u; p < n_pages; ++p) {
        for (uint32_t j = 0u; j < d; ++j) {
            center[j] = rng_gauss() * center_scale;
        }
        uint32_t start = p * page_size;
        uint32_t len = n - start;
        if (len > page_size) len = page_size;
        for (uint32_t t = 0u; t < len; ++t) {
            float *xi = keys + (size_t)(start + t) * (size_t)d;
            for (uint32_t j = 0u; j < d; ++j) {
                xi[j] = (float)(center[j] + rng_gauss() * spread);
            }
        }
    }
    free(center);
}

static void fill_isotropic(float *keys, uint32_t n, uint32_t d, double scale) {
    size_t total = (size_t)n * (size_t)d;
    for (size_t i = 0u; i < total; ++i) {
        keys[i] = (float)(rng_gauss() * scale);
    }
}

static void fill_positive_rocs(
    float   *keys,
    uint32_t n,
    uint32_t d,
    uint32_t page_size,
    int      clustered
) {
    if (clustered) {
        double *center = (double *)malloc((size_t)d * sizeof(double));
        if (!center) return;
        uint32_t n_pages = (n - 1u) / page_size + 1u;
        for (uint32_t p = 0u; p < n_pages; ++p) {
            for (uint32_t j = 0u; j < d; ++j) {
                center[j] = 0.2 + 2.0 * rng_u01();
            }
            uint32_t start = p * page_size;
            uint32_t len = n - start;
            if (len > page_size) len = page_size;
            for (uint32_t t = 0u; t < len; ++t) {
                float *xi = keys + (size_t)(start + t) * (size_t)d;
                for (uint32_t j = 0u; j < d; ++j) {
                    double v = center[j] + (rng_u01() - 0.5) * 0.08;
                    xi[j] = (float)(v > 0.01 ? v : 0.01);
                }
            }
        }
        free(center);
    } else {
        size_t total = (size_t)n * (size_t)d;
        for (size_t i = 0u; i < total; ++i) {
            keys[i] = (float)(0.2 + 2.0 * rng_u01());
        }
    }
}

static int approx_eq_rel(double a, double b, double rel, double abs_tol) {
    double diff = fabs(a - b);
    double scale = fabs(a) > fabs(b) ? fabs(a) : fabs(b);
    return diff <= (abs_tol + rel * scale);
}

static uint64_t check_all_affine_bounds(
    const XenoDinkPageIndex *idx,
    const float             *keys,
    const double            *w
) {
    uint64_t viol = 0u;
    const uint32_t d = idx->d;
    for (uint32_t p = 0u; p < idx->n_pages; ++p) {
        double lb = 0.0, ub = 0.0;
        if (xeno_dink_affine_page_bounds(idx, p, w, &lb, &ub) != XENO_DINK_OK) {
            return UINT64_MAX;
        }
        uint32_t start = idx->page_start[p];
        uint32_t len   = idx->page_len[p];
        for (uint32_t t = 0u; t < len; ++t) {
            const float *xi = keys + (size_t)(start + t) * (size_t)d;
            double dot = 0.0;
            for (uint32_t j = 0u; j < d; ++j) dot += w[j] * (double)xi[j];
            if (dot < lb || dot > ub) viol++;
        }
    }
    return viol;
}

static uint64_t check_all_quad_bounds(
    const XenoDinkPageIndex  *idx,
    const XenoDinkQuadBounds *qb,
    const float              *keys,
    const double             *M,
    uint32_t                  r
) {
    uint64_t viol = 0u;
    const uint32_t d = idx->d;
    for (uint32_t p = 0u; p < idx->n_pages; ++p) {
        double lb = 0.0, ub = 0.0;
        if (xeno_dink_quad_page_bounds(idx, qb, p, &lb, &ub) != XENO_DINK_OK) {
            return UINT64_MAX;
        }
        if (lb > ub || lb < 0.0) viol++;
        uint32_t start = idx->page_start[p];
        uint32_t len   = idx->page_len[p];
        for (uint32_t t = 0u; t < len; ++t) {
            const float *xi = keys + (size_t)(start + t) * (size_t)d;
            double qv = xeno_dink_quad_norm2_exact_f32(M, M ? r : d, d, xi);
            if (qv < lb || qv > ub) viol++;
        }
    }
    return viol;
}

static void test_hostile_args(void) {
    XenoDinkPageIndex idx;
    XenoDinkQuadBounds qb;
    XenoDinkResult res;
    float keys[16] = {
        1.0f, 2.0f, 3.0f, 4.0f,
        5.0f, 6.0f, 7.0f, 8.0f,
        2.0f, 1.0f, 0.5f, 0.25f,
        0.1f, 0.2f, 0.3f, 0.4f
    };
    double a[4] = { 1.0, 0.0, 0.0, 0.0 };
    double b[4] = { 0.0, 1.0, 0.0, 0.0 };
    double bad_nan = 0.0 / 0.0;
    double bad_inf = 1.0 / 0.0;
    uint32_t oidx = 0u;
    double orat = 0.0;

    CHECK(xeno_dink_build(NULL, keys, 4u, 4u, 2u) == XENO_DINK_ERR_INVALID_ARG);
    CHECK(xeno_dink_build(&idx, NULL, 4u, 4u, 2u) == XENO_DINK_ERR_INVALID_ARG);
    CHECK(xeno_dink_build(&idx, keys, 0u, 4u, 2u) == XENO_DINK_ERR_INVALID_ARG);
    CHECK(xeno_dink_build(&idx, keys, 4u, 0u, 2u) == XENO_DINK_ERR_INVALID_ARG);
    CHECK(xeno_dink_build(&idx, keys, 4u, 4u, 0u) == XENO_DINK_ERR_INVALID_ARG);

    float keys_nan[4] = { 1.0f, (float)bad_nan, 0.0f, 0.0f };
    CHECK(xeno_dink_build(&idx, keys_nan, 1u, 4u, 1u) == XENO_DINK_ERR_INVALID_ARG);

    CHECK(xeno_dink_build(&idx, keys, 4u, 4u, 2u) == XENO_DINK_OK);
    CHECK(xeno_dink_solve_affine(&idx, a, 0.0, b, 1.0, 0.0, -1e-6, 16, &res) == XENO_DINK_ERR_INVALID_ARG);
    CHECK(xeno_dink_solve_affine(&idx, a, bad_nan, b, 1.0, 0.0, 0.0, 16, &res) == XENO_DINK_ERR_INVALID_ARG);
    CHECK(xeno_dink_solve_affine(&idx, a, 0.0, b, bad_inf, 0.0, 0.0, 16, &res) == XENO_DINK_ERR_INVALID_ARG);

    double M_bad[4] = { 1.0, bad_nan, 0.0, 1.0 };
    CHECK(xeno_dink_build_quad_bounds(&qb, &idx, M_bad, 1u, 0.0) == XENO_DINK_ERR_INVALID_ARG);
    CHECK(xeno_dink_build_quad_bounds(&qb, &idx, NULL, 3u, 0.0) == XENO_DINK_ERR_INVALID_ARG);
    CHECK(xeno_dink_build_quad_bounds(&qb, &idx, NULL, 0u, -1.0) == XENO_DINK_ERR_INVALID_ARG);

    double M_ok[4] = { 1.0, 0.0, 0.0, 1.0 };
    CHECK(xeno_dink_build_quad_bounds(&qb, &idx, M_ok, 1u, 0.0) == XENO_DINK_OK);
    /* Passing non-identity qb_opt when M == NULL must be rejected. */
    CHECK(xeno_dink_solve_quad(&idx, a, 0.0, NULL, 4u, 1.0, &qb, 0.0, 0.0, 0.0, 16, &res) == XENO_DINK_ERR_INVALID_ARG);
    xeno_dink_free_quad_bounds(&qb);

    /* Non-positive denominator tests. */
    float keys_zero_den[8] = { 1.0f, 2.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f };
    XenoDinkPageIndex idx2;
    CHECK(xeno_dink_build(&idx2, keys_zero_den, 2u, 4u, 2u) == XENO_DINK_OK);
    CHECK(xeno_dink_solve_affine(&idx2, a, 1.0, b, 0.0, 0.0, 0.0, 16, &res) == XENO_DINK_ERR_NONPOS_DENOM);
    CHECK(xeno_dink_affine_oracle(keys_zero_den, 2u, 4u, a, 1.0, b, 0.0, &oidx, &orat) == XENO_DINK_ERR_NONPOS_DENOM);

    float keys_zero_norm[8] = { 1.0f, 2.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    XenoDinkPageIndex idx_zn;
    CHECK(xeno_dink_build(&idx_zn, keys_zero_norm, 2u, 4u, 2u) == XENO_DINK_OK);
    CHECK(xeno_dink_solve_quad(&idx_zn, a, 1.0, NULL, 4u, 0.0, NULL, 0.0, 0.0, 0.0, 16, &res) == XENO_DINK_ERR_NONPOS_DENOM);
    CHECK(xeno_dink_quad_oracle(keys_zero_norm, 2u, 4u, a, 1.0, NULL, 4u, 0.0, &oidx, &orat) == XENO_DINK_ERR_NONPOS_DENOM);
    xeno_dink_free(&idx_zn);

    /* Negative d0 making only one item non-positive. */
    CHECK(xeno_dink_solve_quad(&idx2, a, 1.0, NULL, 4u, -1.5, NULL, 0.0, 0.0, 0.0, 16, &res) == XENO_DINK_ERR_NONPOS_DENOM);
    CHECK(xeno_dink_quad_oracle(keys_zero_den, 2u, 4u, a, 1.0, NULL, 4u, -1.5, &oidx, &orat) == XENO_DINK_ERR_NONPOS_DENOM);

    /* One item has <b,x> + d0 < 0 inside a page whose overall max is positive. */
    double b_neg[4] = { 0.0, -1.0, 0.0, 0.0 };
    CHECK(xeno_dink_solve_affine(&idx2, a, 1.0, b_neg, 1.0, 0.0, 0.0, 16, &res) == XENO_DINK_ERR_NONPOS_DENOM);
    CHECK(xeno_dink_affine_oracle(keys_zero_den, 2u, 4u, a, 1.0, b_neg, 1.0, &oidx, &orat) == XENO_DINK_ERR_NONPOS_DENOM);

    xeno_dink_free(&idx2);
    xeno_dink_free(&idx);
}

static void test_shapes_and_edge_cases(void) {
    /* Non-multiple-of-8 dimensions & non-multiple-of-page_size N. */
    const uint32_t dims[] = { 1u, 5u, 13u, 63u };
    const uint32_t ns[]   = { 1u, 17u, 1000u };

    for (size_t di = 0; di < sizeof(dims) / sizeof(dims[0]); ++di) {
        for (size_t ni = 0; ni < sizeof(ns) / sizeof(ns[0]); ++ni) {
            uint32_t d = dims[di];
            uint32_t n = ns[ni];
            float *keys = (float *)malloc((size_t)n * (size_t)d * sizeof(float));
            double *a   = (double *)malloc((size_t)d * sizeof(double));
            double *b   = (double *)malloc((size_t)d * sizeof(double));
            CHECK(keys && a && b);
            if (!keys || !a || !b) { free(keys); free(a); free(b); return; }

            rng_seed(0x1000ULL + (uint64_t)d * 31ULL + (uint64_t)n);
            fill_isotropic(keys, n, d, 0.5);
            for (uint32_t j = 0u; j < d; ++j) {
                a[j] = rng_gauss();
                b[j] = 0.1 * rng_gauss();
            }
            double d0 = 10.0 * (double)d + 5.0;

            XenoDinkPageIndex idx;
            memset(&idx, 0, sizeof(idx));
            CHECK(xeno_dink_build(&idx, keys, n, d, 32u) == XENO_DINK_OK);
            CHECK(check_all_affine_bounds(&idx, keys, a) == 0u);

            uint32_t oidx = 0u;
            double orat = 0.0;
            XenoDinkResult res;

            CHECK(xeno_dink_affine_oracle(keys, n, d, a, 0.25, b, d0, &oidx, &orat) == XENO_DINK_OK);
            CHECK(xeno_dink_solve_affine(&idx, a, 0.25, b, d0, 0.0, 1e-12, 64, &res) == XENO_DINK_OK);
            CHECK(res.best_idx == oidx);
            CHECK(approx_eq_rel(res.lambda_star, orat, 1e-12, 1e-12));
            CHECK(res.bound_violations == 0u);

            /* Identity quad mode. */
            CHECK(check_all_quad_bounds(&idx, NULL, keys, NULL, d) == 0u);
            CHECK(xeno_dink_quad_oracle(keys, n, d, a, -0.5, NULL, d, 1.0, &oidx, &orat) == XENO_DINK_OK);
            CHECK(xeno_dink_solve_quad(&idx, a, -0.5, NULL, d, 1.0, NULL, 0.0, 0.0, 1e-12, 64, &res) == XENO_DINK_OK);
            CHECK(res.best_idx == oidx);
            CHECK(approx_eq_rel(res.lambda_star, orat, 1e-12, 1e-12));
            CHECK(res.bound_violations == 0u);

            /* Zero matrix M = 0 (singular) with d0 > 0. */
            uint32_t r = (d >= 3u) ? 3u : 1u;
            double *M_zero = (double *)calloc((size_t)r * (size_t)d, sizeof(double));
            CHECK(M_zero != NULL);
            if (M_zero) {
                CHECK(xeno_dink_quad_oracle(keys, n, d, a, 0.0, M_zero, r, 2.5, &oidx, &orat) == XENO_DINK_OK);
                CHECK(xeno_dink_solve_quad(&idx, a, 0.0, M_zero, r, 2.5, NULL, 0.0, 0.0, 1e-12, 64, &res) == XENO_DINK_OK);
                CHECK(res.best_idx == oidx);
                CHECK(approx_eq_rel(res.lambda_star, orat, 1e-12, 1e-12));
                CHECK(res.bound_violations == 0u);
                free(M_zero);
            }

            xeno_dink_free(&idx);
            free(keys);
            free(a);
            free(b);
        }
    }

    /* Exact tie-breaking (smallest index wins). */
    float tie_keys[16] = {
        1.0f, 1.0f, 1.0f, 1.0f,
        2.0f, 2.0f, 2.0f, 2.0f,
        2.0f, 2.0f, 2.0f, 2.0f,
        1.0f, 1.0f, 1.0f, 1.0f
    };
    double a_t[4] = { 1.0, 0.0, 0.0, 0.0 };
    double b_t[4] = { 0.0, 0.0, 0.0, 0.0 };
    XenoDinkPageIndex tidx;
    XenoDinkResult tres;
    uint32_t toidx = 0u;
    double torat = 0.0;
    CHECK(xeno_dink_build(&tidx, tie_keys, 4u, 4u, 2u) == XENO_DINK_OK);
    CHECK(xeno_dink_affine_oracle(tie_keys, 4u, 4u, a_t, 0.0, b_t, 1.0, &toidx, &torat) == XENO_DINK_OK);
    CHECK(xeno_dink_solve_affine(&tidx, a_t, 0.0, b_t, 1.0, 0.0, 0.0, 16, &tres) == XENO_DINK_OK);
    CHECK(toidx == 1u && tres.best_idx == 1u);
    xeno_dink_free(&tidx);

    /* Near-zero denominator with tiny positive d0. */
    float nz_keys[12] = {
        0.0f, 0.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f, 0.0f,
        0.01f, 0.0f, 0.0f, 0.0f
    };
    double a_nz[4] = { 0.0, 0.0, 0.0, 0.0 };
    XenoDinkPageIndex nzidx;
    XenoDinkResult nzres;
    CHECK(xeno_dink_build(&nzidx, nz_keys, 3u, 4u, 2u) == XENO_DINK_OK);
    CHECK(xeno_dink_quad_oracle(nz_keys, 3u, 4u, a_nz, 1.0, NULL, 4u, 1e-12, &toidx, &torat) == XENO_DINK_OK);
    CHECK(xeno_dink_solve_quad(&nzidx, a_nz, 1.0, NULL, 4u, 1e-12, NULL, 0.0, 0.0, 0.0, 16, &nzres) == XENO_DINK_OK);
    CHECK(nzres.best_idx == 0u && nzres.best_idx == toidx);
    CHECK(approx_eq_rel(nzres.lambda_star, torat, 1e-12, 1e-12));
    CHECK(nzres.bound_violations == 0u);
    xeno_dink_free(&nzidx);
}

static void test_affine_and_quad_comprehensive(int emit_json) {
    const uint32_t d = 64u;
    const uint32_t r = 16u;
    const uint32_t page_size = 64u;
    const uint32_t n_small = 16384u;
    const uint32_t n_bench = emit_json ? 65536u : 16384u;
    const int bench_reps = emit_json ? 5 : 1;

    /* Arrays for JSON output */
    struct BenchRow {
        const char *name;
        const char *mode;
        const char *dist;
        uint32_t    n;
        uint32_t    d;
        uint32_t    r;
        double      oracle_ms;
        double      dink_ms;
        double      speedup_x;
        int         iters;
        uint64_t    pages_opened;
        uint64_t    pages_total;
        uint64_t    bound_violations;
        int         argmax_match;
        double      lambda_star;
    } rows[12];
    int n_rows = 0;

    /* 1. Affine Mode (ROCS/Tanimoto + Sharpe + Negative optimal lambda) */
    for (int clustered = 0; clustered <= 1; ++clustered) {
        const uint32_t n = n_bench;
        float *keys = (float *)malloc((size_t)n * (size_t)d * sizeof(float));
        double *a   = (double *)malloc((size_t)d * sizeof(double));
        double *b   = (double *)malloc((size_t)d * sizeof(double));
        CHECK(keys && a && b);
        if (!keys || !a || !b) { free(keys); free(a); free(b); return; }

        rng_seed(clustered ? 0xA11CE001ULL : 0xB0B00002ULL);
        fill_positive_rocs(keys, n, d, page_size, clustered);
        for (uint32_t j = 0u; j < d; ++j) {
            a[j] = 0.3 + rng_u01();
            b[j] = 0.5 + 0.5 * rng_u01();
        }
        /* Make one planted ROCS hit stand out cleanly in clustered mode too. */
        double c0 = 0.0;
        double d0 = 1.0;

        XenoDinkPageIndex idx;
        CHECK(xeno_dink_build(&idx, keys, n, d, page_size) == XENO_DINK_OK);

        /* Exhaustive linear bound check on a query vector w = a - b. */
        double w[64];
        for (uint32_t j = 0u; j < d; ++j) w[j] = a[j] - b[j];
        CHECK(check_all_affine_bounds(&idx, keys, w) == 0u);

        uint32_t oidx = 0u;
        double orat = 0.0;
        XenoDinkResult res;
        memset(&res, 0, sizeof(res));

        /* Warmup */
        CHECK(xeno_dink_affine_oracle(keys, n, d, a, c0, b, d0, &oidx, &orat) == XENO_DINK_OK);
        CHECK(xeno_dink_solve_affine(&idx, a, c0, b, d0, 0.0, 1e-12, 64, &res) == XENO_DINK_OK);

        double t0 = now_ms();
        for (int rep = 0; rep < bench_reps; ++rep) {
            CHECK(xeno_dink_affine_oracle(keys, n, d, a, c0, b, d0, &oidx, &orat) == XENO_DINK_OK);
        }
        double oracle_ms = (now_ms() - t0) / (double)bench_reps;

        t0 = now_ms();
        for (int rep = 0; rep < bench_reps; ++rep) {
            CHECK(xeno_dink_solve_affine(&idx, a, c0, b, d0, 0.0, 1e-12, 64, &res) == XENO_DINK_OK);
        }
        double dink_ms = (now_ms() - t0) / (double)bench_reps;

        int match = (res.best_idx == oidx) && approx_eq_rel(res.lambda_star, orat, 1e-12, 1e-12);
        CHECK(match);
        CHECK(res.bound_violations == 0u);

        rows[n_rows].name = clustered ? "affine_rocs_clustered" : "affine_rocs_isotropic";
        rows[n_rows].mode = "affine";
        rows[n_rows].dist = clustered ? "clustered" : "isotropic";
        rows[n_rows].n = n;
        rows[n_rows].d = d;
        rows[n_rows].r = 0u;
        rows[n_rows].oracle_ms = oracle_ms;
        rows[n_rows].dink_ms = dink_ms;
        rows[n_rows].speedup_x = (dink_ms > 0.0) ? (oracle_ms / dink_ms) : 0.0;
        rows[n_rows].iters = res.iters;
        rows[n_rows].pages_opened = res.pages_opened;
        rows[n_rows].pages_total = res.pages_total;
        rows[n_rows].bound_violations = res.bound_violations;
        rows[n_rows].argmax_match = match;
        rows[n_rows].lambda_star = res.lambda_star;
        n_rows++;

        /* Affine negative-optimal lambda* < 0 check (Sharpe-like negative excess return). */
        double c0_neg = -500.0;
        CHECK(xeno_dink_affine_oracle(keys, n, d, a, c0_neg, b, d0, &oidx, &orat) == XENO_DINK_OK);
        CHECK(orat < 0.0);
        CHECK(xeno_dink_solve_affine(&idx, a, c0_neg, b, d0, 0.0, 1e-12, 64, &res) == XENO_DINK_OK);
        CHECK(res.best_idx == oidx && approx_eq_rel(res.lambda_star, orat, 1e-12, 1e-12));
        CHECK(res.bound_violations == 0u);

        xeno_dink_free(&idx);
        free(keys);
        free(a);
        free(b);
    }

    /* 2. Quadratic Mode (M == NULL identity, clustered & isotropic) */
    for (int clustered = 0; clustered <= 1; ++clustered) {
        const uint32_t n = n_bench;
        float *keys = (float *)malloc((size_t)n * (size_t)d * sizeof(float));
        double *a   = (double *)malloc((size_t)d * sizeof(double));
        CHECK(keys && a);
        if (!keys || !a) { free(keys); free(a); return; }

        rng_seed(clustered ? 0xC1A57001ULL : 0x15070002ULL);
        if (clustered) {
            fill_clustered(keys, n, d, page_size, 0.08, 1.5);
        } else {
            fill_isotropic(keys, n, d, 1.0);
        }
        for (uint32_t j = 0u; j < d; ++j) a[j] = rng_gauss();

        XenoDinkPageIndex idx;
        CHECK(xeno_dink_build(&idx, keys, n, d, page_size) == XENO_DINK_OK);
        CHECK(check_all_quad_bounds(&idx, NULL, keys, NULL, d) == 0u);

        uint32_t oidx = 0u;
        double orat = 0.0;
        XenoDinkResult res;
        memset(&res, 0, sizeof(res));

        /* Warmup */
        CHECK(xeno_dink_quad_oracle(keys, n, d, a, 0.0, NULL, d, 1.0, &oidx, &orat) == XENO_DINK_OK);
        CHECK(xeno_dink_solve_quad(&idx, a, 0.0, NULL, d, 1.0, NULL, 0.0, 0.0, 1e-12, 64, &res) == XENO_DINK_OK);

        double t0 = now_ms();
        for (int rep = 0; rep < bench_reps; ++rep) {
            CHECK(xeno_dink_quad_oracle(keys, n, d, a, 0.0, NULL, d, 1.0, &oidx, &orat) == XENO_DINK_OK);
        }
        double oracle_ms = (now_ms() - t0) / (double)bench_reps;

        t0 = now_ms();
        for (int rep = 0; rep < bench_reps; ++rep) {
            CHECK(xeno_dink_solve_quad(&idx, a, 0.0, NULL, d, 1.0, NULL, 0.0, 0.0, 1e-12, 64, &res) == XENO_DINK_OK);
        }
        double dink_ms = (now_ms() - t0) / (double)bench_reps;

        int match = (res.best_idx == oidx) && approx_eq_rel(res.lambda_star, orat, 1e-12, 1e-12);
        CHECK(match);
        CHECK(res.bound_violations == 0u);

        rows[n_rows].name = clustered ? "quad_identity_clustered" : "quad_identity_isotropic";
        rows[n_rows].mode = "quad_identity";
        rows[n_rows].dist = clustered ? "clustered" : "isotropic";
        rows[n_rows].n = n;
        rows[n_rows].d = d;
        rows[n_rows].r = d;
        rows[n_rows].oracle_ms = oracle_ms;
        rows[n_rows].dink_ms = dink_ms;
        rows[n_rows].speedup_x = (dink_ms > 0.0) ? (oracle_ms / dink_ms) : 0.0;
        rows[n_rows].iters = res.iters;
        rows[n_rows].pages_opened = res.pages_opened;
        rows[n_rows].pages_total = res.pages_total;
        rows[n_rows].bound_violations = res.bound_violations;
        rows[n_rows].argmax_match = match;
        rows[n_rows].lambda_star = res.lambda_star;
        n_rows++;

        /* Negative-optimal lambda* < 0 check (exercises UB_quad branch for -lambda * denom). */
        double c0_neg = -1000.0;
        CHECK(xeno_dink_quad_oracle(keys, n, d, a, c0_neg, NULL, d, 1.0, &oidx, &orat) == XENO_DINK_OK);
        CHECK(orat < 0.0);
        CHECK(xeno_dink_solve_quad(&idx, a, c0_neg, NULL, d, 1.0, NULL, 0.0, 0.0, 1e-12, 64, &res) == XENO_DINK_OK);
        int neg_match = (res.best_idx == oidx) && approx_eq_rel(res.lambda_star, orat, 1e-12, 1e-12);
        CHECK(neg_match);
        CHECK(res.bound_violations == 0u);

        if (clustered) {
            rows[n_rows].name = "quad_identity_neg_lambda_clustered";
            rows[n_rows].mode = "quad_identity_neg_lambda";
            rows[n_rows].dist = "clustered";
            rows[n_rows].n = n;
            rows[n_rows].d = d;
            rows[n_rows].r = d;
            rows[n_rows].oracle_ms = oracle_ms;
            rows[n_rows].dink_ms = 0.0;
            rows[n_rows].speedup_x = 0.0;
            rows[n_rows].iters = res.iters;
            rows[n_rows].pages_opened = res.pages_opened;
            rows[n_rows].pages_total = res.pages_total;
            rows[n_rows].bound_violations = res.bound_violations;
            rows[n_rows].argmax_match = neg_match;
            rows[n_rows].lambda_star = res.lambda_star;
            n_rows++;
        }

        xeno_dink_free(&idx);
        free(keys);
        free(a);
    }

    /* 3. Quadratic Mode — General dense M (r=16, D=64) & Diagonal M (r=D=64) */
    for (int clustered = 0; clustered <= 1; ++clustered) {
        const uint32_t n = n_bench;
        float *keys = (float *)malloc((size_t)n * (size_t)d * sizeof(float));
        double *a   = (double *)malloc((size_t)d * sizeof(double));
        double *M   = (double *)malloc((size_t)r * (size_t)d * sizeof(double));
        CHECK(keys && a && M);
        if (!keys || !a || !M) { free(keys); free(a); free(M); return; }

        rng_seed(clustered ? 0xDEADBEEFULL : 0xCAFEBABEULL);
        if (clustered) {
            fill_clustered(keys, n, d, page_size, 0.04, 1.5);
        } else {
            fill_isotropic(keys, n, d, 1.0);
        }
        for (uint32_t j = 0u; j < d; ++j) a[j] = rng_gauss();
        for (size_t i = 0u; i < (size_t)r * (size_t)d; ++i) {
            M[i] = rng_gauss() / sqrt((double)d);
        }

        XenoDinkPageIndex idx;
        XenoDinkQuadBounds qb;
        CHECK(xeno_dink_build(&idx, keys, n, d, page_size) == XENO_DINK_OK);
        /* Build with sigma_max_hint=0.0 => guaranteed Frobenius upper bound ||M||_F. */
        CHECK(xeno_dink_build_quad_bounds(&qb, &idx, M, r, 0.0) == XENO_DINK_OK);
        CHECK(check_all_quad_bounds(&idx, &qb, keys, M, r) == 0u);

        uint32_t oidx = 0u;
        double orat = 0.0;
        XenoDinkResult res;
        memset(&res, 0, sizeof(res));

        /* Warmup */
        CHECK(xeno_dink_quad_oracle(keys, n, d, a, 0.0, M, r, 1.0, &oidx, &orat) == XENO_DINK_OK);
        CHECK(xeno_dink_solve_quad(&idx, a, 0.0, M, r, 1.0, &qb, 0.0, 0.0, 1e-12, 64, &res) == XENO_DINK_OK);

        double t0 = now_ms();
        for (int rep = 0; rep < bench_reps; ++rep) {
            CHECK(xeno_dink_quad_oracle(keys, n, d, a, 0.0, M, r, 1.0, &oidx, &orat) == XENO_DINK_OK);
        }
        double oracle_ms = (now_ms() - t0) / (double)bench_reps;

        t0 = now_ms();
        for (int rep = 0; rep < bench_reps; ++rep) {
            CHECK(xeno_dink_solve_quad(&idx, a, 0.0, M, r, 1.0, &qb, 0.0, 0.0, 1e-12, 64, &res) == XENO_DINK_OK);
        }
        double dink_ms = (now_ms() - t0) / (double)bench_reps;

        int match = (res.best_idx == oidx) && approx_eq_rel(res.lambda_star, orat, 1e-12, 1e-12);
        CHECK(match);
        CHECK(res.bound_violations == 0u);

        rows[n_rows].name = clustered ? "quad_dense_m_clustered" : "quad_dense_m_isotropic";
        rows[n_rows].mode = "quad_dense_m";
        rows[n_rows].dist = clustered ? "clustered" : "isotropic";
        rows[n_rows].n = n;
        rows[n_rows].d = d;
        rows[n_rows].r = r;
        rows[n_rows].oracle_ms = oracle_ms;
        rows[n_rows].dink_ms = dink_ms;
        rows[n_rows].speedup_x = (dink_ms > 0.0) ? (oracle_ms / dink_ms) : 0.0;
        rows[n_rows].iters = res.iters;
        rows[n_rows].pages_opened = res.pages_opened;
        rows[n_rows].pages_total = res.pages_total;
        rows[n_rows].bound_violations = res.bound_violations;
        rows[n_rows].argmax_match = match;
        rows[n_rows].lambda_star = res.lambda_star;
        n_rows++;

        /* Also verify negative optimal lambda with dense M. */
        double c0_neg = -1000.0;
        CHECK(xeno_dink_quad_oracle(keys, n, d, a, c0_neg, M, r, 1.0, &oidx, &orat) == XENO_DINK_OK);
        CHECK(orat < 0.0);
        CHECK(xeno_dink_solve_quad(&idx, a, c0_neg, M, r, 1.0, &qb, 0.0, 0.0, 1e-12, 64, &res) == XENO_DINK_OK);
        CHECK(res.best_idx == oidx && approx_eq_rel(res.lambda_star, orat, 1e-12, 1e-12));
        CHECK(res.bound_violations == 0u);

        xeno_dink_free_quad_bounds(&qb);
        xeno_dink_free(&idx);
        free(keys);
        free(a);
        free(M);
    }

    /* 4. Diagonal M (r = D = 64) with explicit tight spectral norm upper bound. */
    {
        float *keys = (float *)malloc((size_t)n_small * (size_t)d * sizeof(float));
        double *a   = (double *)malloc((size_t)d * sizeof(double));
        double *M   = (double *)calloc((size_t)d * (size_t)d, sizeof(double));
        CHECK(keys && a && M);
        if (keys && a && M) {
            rng_seed(0xD1A60042ULL);
            fill_clustered(keys, n_small, d, page_size, 0.05, 1.5);
            double sigma_max = 0.0;
            for (uint32_t j = 0u; j < d; ++j) {
                a[j] = rng_gauss();
                double diag_v = 0.2 + 2.5 * rng_u01();
                M[(size_t)j * (size_t)d + j] = diag_v;
                if (diag_v > sigma_max) sigma_max = diag_v;
            }
            XenoDinkPageIndex idx;
            XenoDinkQuadBounds qb;
            CHECK(xeno_dink_build(&idx, keys, n_small, d, page_size) == XENO_DINK_OK);
            CHECK(xeno_dink_build_quad_bounds(&qb, &idx, M, d, sigma_max) == XENO_DINK_OK);
            CHECK(check_all_quad_bounds(&idx, &qb, keys, M, d) == 0u);

            uint32_t oidx = 0u;
            double orat = 0.0;
            XenoDinkResult res;
            CHECK(xeno_dink_quad_oracle(keys, n_small, d, a, 0.0, M, d, 1.0, &oidx, &orat) == XENO_DINK_OK);
            CHECK(xeno_dink_solve_quad(&idx, a, 0.0, M, d, 1.0, &qb, sigma_max, 0.0, 1e-12, 64, &res) == XENO_DINK_OK);
            CHECK(res.best_idx == oidx && approx_eq_rel(res.lambda_star, orat, 1e-12, 1e-12));
            CHECK(res.bound_violations == 0u);

            /* Also verify on-the-fly qb_opt == NULL path. */
            XenoDinkResult res2;
            CHECK(xeno_dink_solve_quad(&idx, a, 0.0, M, d, 1.0, NULL, sigma_max, 0.0, 1e-12, 64, &res2) == XENO_DINK_OK);
            CHECK(res2.best_idx == oidx && res2.bound_violations == 0u);

            xeno_dink_free_quad_bounds(&qb);
            xeno_dink_free(&idx);
        }
        free(keys);
        free(a);
        free(M);
    }

    if (emit_json) {
        printf("{\n");
        printf("  \"simd_avx2\": %s,\n", XENO_DINK_HAS_AVX2 ? "true" : "false");
        printf("  \"checks\": %d,\n", g_checks);
        printf("  \"fails\": %d,\n", g_fails);
        printf("  \"benchmarks\": [\n");
        for (int i = 0; i < n_rows; ++i) {
            const struct BenchRow *br = &rows[i];
            printf("    {\n");
            printf("      \"name\": \"%s\",\n", br->name);
            printf("      \"mode\": \"%s\",\n", br->mode);
            printf("      \"dist\": \"%s\",\n", br->dist);
            printf("      \"n\": %u,\n", br->n);
            printf("      \"d\": %u,\n", br->d);
            printf("      \"r\": %u,\n", br->r);
            printf("      \"oracle_ms\": %.4f,\n", br->oracle_ms);
            printf("      \"dink_ms\": %.4f,\n", br->dink_ms);
            printf("      \"speedup_x\": %.3f,\n", br->speedup_x);
            printf("      \"iters\": %d,\n", br->iters);
            printf("      \"pages_opened\": %llu,\n", (unsigned long long)br->pages_opened);
            printf("      \"pages_total\": %llu,\n", (unsigned long long)br->pages_total);
            printf("      \"bound_violations\": %llu,\n", (unsigned long long)br->bound_violations);
            printf("      \"argmax_match\": %s,\n", br->argmax_match ? "true" : "false");
            printf("      \"lambda_star\": %.12g\n", br->lambda_star);
            printf("    }%s\n", (i + 1 < n_rows) ? "," : "");
        }
        printf("  ]\n");
        printf("}\n");
    } else {
        for (int i = 0; i < n_rows; ++i) {
            const struct BenchRow *br = &rows[i];
            printf("[BENCH] %-34s n=%u d=%u r=%u oracle=%.3fms dink=%.3fms speedup=%.2fx iters=%d pages=%llu/%llu viol=%llu match=%d\n",
                   br->name, br->n, br->d, br->r, br->oracle_ms, br->dink_ms, br->speedup_x,
                   br->iters, (unsigned long long)br->pages_opened, (unsigned long long)br->pages_total,
                   (unsigned long long)br->bound_violations, br->argmax_match);
        }
    }
}

int main(int argc, char **argv) {
    int emit_json = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--bench-json") == 0) {
            emit_json = 1;
        }
    }
    test_hostile_args();
    test_shapes_and_edge_cases();
    test_affine_and_quad_comprehensive(emit_json);
    if (!emit_json) {
        printf("[DINKELBACH-QUAD] avx2=%d checks=%d fails=%d\n", XENO_DINK_HAS_AVX2, g_checks, g_fails);
    }
    return (g_fails == 0) ? 0 : 1;
}
