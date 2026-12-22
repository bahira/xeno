/*
 * tests/test_ds41_jewels.c — Exhaustive Verification for core/xeno_ds41_jewels.h
 *
 * SPDX-License-Identifier: MIT
 * Uses explicit CHECK(cond) macro (never <assert.h>, always active under -DNDEBUG).
 */

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "xeno_ds41_jewels.h"

static int g_checks = 0;
static int g_fails = 0;

#define CHECK(cond) do { \
    g_checks++; \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        g_fails++; \
        return; \
    } \
} while (0)

static uint64_t rng_next(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void test_split_nibble_bijection(void) {
    for (int w = -128; w <= 127; ++w) {
        int8_t hi = 0, lo = 0;
        xeno_int8_split_nibble((int8_t)w, &hi, &lo);
        CHECK(hi >= -15 && hi <= 15 && (hi & 1) != 0);
        CHECK(lo >= -8 && lo <= 7);
        int8_t joined = xeno_int8_join_nibble(hi, lo);
        CHECK((int)joined == w);
        CHECK(8 * (int)hi + (int)lo == w);
    }

    /* Exact 2-stage argmax over random matrices (including non-multiple-of-16 tail D) */
    uint64_t rng = 0x123456789ABCDEF0ULL;
    const uint32_t dims[] = { 1u, 15u, 16u, 33u, 128u, 257u };
    int misses = 0;
    uint64_t total_evals = 0u, total_rows = 0u;
    for (size_t di = 0u; di < sizeof(dims) / sizeof(dims[0]); ++di) {
        uint32_t D = dims[di];
        uint32_t V = 300u; /* > 256 exercises heap path too */
        int8_t *W = (int8_t *)malloc((size_t)V * D);
        int8_t *H = (int8_t *)malloc((size_t)V * D);
        int8_t *L = (int8_t *)malloc((size_t)V * D);
        int8_t *q = (int8_t *)malloc(D);
        CHECK(W && H && L && q);

        for (uint32_t v = 0u; v < V; ++v) {
            for (uint32_t d = 0u; d < D; ++d) {
                int8_t w = (int8_t)((int32_t)(rng_next(&rng) & 0xFFu) - 128);
                W[(size_t)v * D + d] = w;
                xeno_int8_split_nibble(w, &H[(size_t)v * D + d], &L[(size_t)v * D + d]);
            }
        }
        for (int trial = 0; trial < 20; ++trial) {
            for (uint32_t d = 0u; d < D; ++d) {
                q[d] = (int8_t)((int32_t)(rng_next(&rng) & 0xFFu) - 128);
            }
            /* Reference dense int8 argmax */
            int64_t ref_best = 0;
            uint32_t ref_v = 0u;
            for (uint32_t v = 0u; v < V; ++v) {
                int64_t dot = 0;
                for (uint32_t d = 0u; d < D; ++d) {
                    dot += (int64_t)W[(size_t)v * D + d] * (int64_t)q[d];
                }
                if (v == 0u || dot > ref_best) {
                    ref_best = dot;
                    ref_v = v;
                }
            }
            int32_t got_dot = 0;
            uint32_t evals = 0u;
            uint32_t got_v = xeno_split_nibble_argmax_exact(H, L, q, V, D, &got_dot, &evals);
            if (got_v != ref_v || (int64_t)got_dot != ref_best) misses++;
            total_evals += evals;
            total_rows += V;
        }
        free(W); free(H); free(L); free(q);
    }
    CHECK(misses == 0);
    printf("PASS [split_nibble]: 256/256 bijection, argmax misses=0, exact_evals=%llu/%llu (%.1f%%)\n",
           (unsigned long long)total_evals, (unsigned long long)total_rows,
           100.0 * (double)total_evals / (double)total_rows);
}

static void test_philox_gumbel_bounds(void) {
    const uint64_t MAX_B = (1ULL << 52) - 1ULL;
    const uint64_t HALF_B = 1ULL << 51;
    const uint64_t extremes[] = {
        0ULL, 1ULL, 2ULL, 63ULL, 64ULL, 65ULL,
        1ULL << 20,
        HALF_B - 2ULL, HALF_B - 1ULL, HALF_B, HALF_B + 1ULL,
        MAX_B - 64ULL, MAX_B - 1ULL, MAX_B
    };
    double max_width = 0.0;
    for (size_t i = 0u; i < sizeof(extremes) / sizeof(extremes[0]); ++i) {
        uint64_t b = extremes[i];
        double exact = xeno_gumbel_exact_f64(b);
        float lb = 0.0f, ub = 0.0f;
        xeno_gumbel_bounds_f32(b, &lb, &ub);
        CHECK(xeno_ds41_is_finite_f64(exact));
        CHECK(xeno_ds41_is_finite_f32(lb) && xeno_ds41_is_finite_f32(ub));
        CHECK((double)lb <= exact);
        CHECK(exact <= (double)ub);
        double w = (double)ub - (double)lb;
        if (w > max_width) max_width = w;
    }

    /* 50,000 Philox4x32-10 samples across seeds/positions/vocab */
    uint64_t violations = 0u;
    double sum_width = 0.0;
    uint64_t max_b_seen = 0u;
    const uint32_t N = 50000u;
    for (uint32_t i = 0u; i < N; ++i) {
        uint64_t b = xeno_philox4x32_u52(0xC0FFEE123456789BULL, (uint64_t)(i >> 8), i & 0xFFFFu);
        CHECK(b <= MAX_B);
        if (b > max_b_seen) max_b_seen = b;
        double exact = xeno_gumbel_exact_f64(b);
        float lb = 0.0f, ub = 0.0f;
        xeno_gumbel_bounds_f32(b, &lb, &ub);
        if ((double)lb > exact || exact > (double)ub) violations++;
        double w = (double)ub - (double)lb;
        sum_width += w;
        if (w > max_width) max_width = w;
    }
    /* Determinism check */
    uint64_t d1 = xeno_philox4x32_u52(42ULL, 7ULL, 12345u);
    uint64_t d2 = xeno_philox4x32_u52(42ULL, 7ULL, 12345u);
    uint64_t d3 = xeno_philox4x32_u52(42ULL, 7ULL, 12346u);
    CHECK(d1 == d2 && d1 != d3);
    CHECK(violations == 0u);
    printf("PASS [philox_gumbel]: %u samples + %zu extremes, violations=0, avg_w=%.5f, max_w=%.5f\n",
           N, sizeof(extremes) / sizeof(extremes[0]), sum_width / (double)N, max_width);
}

static void test_dinkelbach_and_oco(void) {
    /* Pure chain with rising latency stops early */
    const double p1_decay[] = { 0.90, 0.85, 0.80, 0.40, 0.15, 0.05 };
    const double costs_rise[] = { 10.0, 11.0, 12.5, 16.0, 24.0, 40.0 };
    uint32_t k = 0u;
    int32_t fork_d = -1;
    double lam = xeno_dinkelbach_plan_k_fork(p1_decay, NULL, 6u, costs_rise, &k, &fork_d);
    CHECK(k >= 1u && k <= 6u);
    CHECK(fork_d == -1);
    CHECK(lam > 0.0);

    /* Verify exact optimality against brute-force enumeration */
    double ref_lam = 0.0;
    double s_prev = 1.0, c_exp = 1.0;
    for (uint32_t m = 1u; m <= 6u; ++m) {
        s_prev *= p1_decay[m - 1u];
        c_exp += s_prev;
        double r = c_exp / costs_rise[m - 1u];
        if (r > ref_lam) ref_lam = r;
    }
    CHECK(fabs(lam - ref_lam) < 1e-11);

    /* High p_second at depth 0 triggers a 1-row fork at depth 0 */
    const double p1_split[] = { 0.50, 0.40, 0.20, 0.10 };
    const double p2_split[] = { 0.45, 0.02, 0.01, 0.01 };
    const double costs_flat[] = { 10.0, 10.0, 10.0, 10.0 };
    uint32_t kf = 0u;
    int32_t fdepth = -1;
    double lam_f = xeno_dinkelbach_plan_k_fork(p1_split, p2_split, 4u, costs_flat, &kf, &fdepth);
    CHECK(kf == 4u && fdepth == 0);
    CHECK(lam_f > (1.0 + 0.50 + 0.20 + 0.04 + 0.004) / 10.0);

    /* Edge case: k_max == 0 */
    uint32_t k0 = 9u;
    int32_t f0 = 9;
    CHECK(xeno_dinkelbach_plan_k_fork(p1_split, p2_split, 0u, costs_flat, &k0, &f0) == 0.0);
    CHECK(k0 == 0u && f0 == -1);

    /* OCO calibration bounds and adaptation under overconfident regime */
    XenoOcoCalib cal;
    xeno_oco_calib_init(&cal, 8u, 0.10);
    double p_before = xeno_oco_calib_prob(&cal, 2u, 2.0);
    for (int i = 0; i < 200; ++i) {
        xeno_oco_calib_update(&cal, 2u, 2.0, (i % 4 == 0) ? 1.0 : 0.0);
        CHECK(cal.tau[2] >= XENO_OCO_TAU_MIN && cal.tau[2] <= XENO_OCO_TAU_MAX);
        CHECK(cal.bias[2] >= XENO_OCO_BIAS_MIN && cal.bias[2] <= XENO_OCO_BIAS_MAX);
    }
    double p_after = xeno_oco_calib_prob(&cal, 2u, 2.0);
    CHECK(p_after < p_before);
    CHECK(cal.updates[2] == 200u);
    CHECK(cal.updates[0] == 0u);
    /* NaN update ignored cleanly */
    double tau_keep = cal.tau[2];
    xeno_oco_calib_update(&cal, 2u, (double)NAN, 1.0);
    CHECK(cal.tau[2] == tau_keep);

    printf("PASS [dinkelbach_oco]: k=%u fork=%d lam=%.4f, fork_at=%d, oco p=%.3f->%.3f (tau=%.3f bias=%.3f)\n",
           k, fork_d, lam, fdepth, p_before, p_after, cal.tau[2], cal.bias[2]);
}

static void test_moe_tetris_causal(void) {
    const uint32_t B = 4u, D = 4u;
    XenoMoeMask384 masks[16];
    float surv[16];
    for (uint32_t i = 0u; i < 16u; ++i) masks[i] = xeno_moe_mask384_zero();

    /* Seq 0 and Seq 1 share experts 0, 70, 383 across 384-bit boundary */
    xeno_moe_mask384_set(&masks[0 * D + 0], 0u);
    xeno_moe_mask384_set(&masks[0 * D + 0], 383u);
    xeno_moe_mask384_set(&masks[1 * D + 0], 0u);
    xeno_moe_mask384_set(&masks[1 * D + 0], 383u);
    /* Seq 2 introduces 4 brand-new experts at depth 0 */
    xeno_moe_mask384_set(&masks[2 * D + 0], 64u);
    xeno_moe_mask384_set(&masks[2 * D + 0], 128u);
    xeno_moe_mask384_set(&masks[2 * D + 0], 192u);
    xeno_moe_mask384_set(&masks[2 * D + 0], 256u);
    /* Seq 3 shares expert 70 */
    xeno_moe_mask384_set(&masks[3 * D + 0], 70u);

    CHECK(xeno_moe_mask384_popcount(masks[2 * D + 0]) == 4u);
    CHECK(xeno_moe_mask384_marginal_union(masks[0 * D + 0], masks[1 * D + 0]) == 0u);
    CHECK(xeno_moe_mask384_marginal_union(masks[0 * D + 0], masks[2 * D + 0]) == 4u);

    for (uint32_t b = 0u; b < B; ++b) {
        for (uint32_t d = 0u; d < D; ++d) {
            xeno_moe_mask384_set(&masks[b * D + d], (b * 13u + d * 7u) % 384u);
            surv[b * D + d] = 0.9f - 0.15f * (float)d - 0.02f * (float)b;
        }
    }

    uint8_t sel_ref[16], sel_p0[16], sel_p1[16], sel_pnan[16];
    XenoMoeMask384 u_ref;
    uint32_t n_ref = xeno_moe_tetris_alloc(masks, surv, B, D, 6u, 0.5f, sel_ref, &u_ref);
    CHECK(n_ref == 6u);
    CHECK(xeno_moe_mask384_popcount(u_ref) > 0u);

    /* Perturb future depths d >= 2 to 0, 1, NaN — depths 0..1 MUST be identical (F_d-measurable) */
    float surv_mod[16];
    memcpy(surv_mod, surv, sizeof(surv));
    for (uint32_t b = 0u; b < B; ++b) { surv_mod[b * D + 2] = 0.0f; surv_mod[b * D + 3] = 0.0f; }
    xeno_moe_tetris_alloc(masks, surv_mod, B, D, 6u, 0.5f, sel_p0, NULL);
    for (uint32_t b = 0u; b < B; ++b) { surv_mod[b * D + 2] = 1.0f; surv_mod[b * D + 3] = 1.0f; }
    xeno_moe_tetris_alloc(masks, surv_mod, B, D, 6u, 0.5f, sel_p1, NULL);
    for (uint32_t b = 0u; b < B; ++b) { surv_mod[b * D + 2] = (float)NAN; surv_mod[b * D + 3] = (float)NAN; }
    xeno_moe_tetris_alloc(masks, surv_mod, B, D, 6u, 0.5f, sel_pnan, NULL);

    for (uint32_t b = 0u; b < B; ++b) {
        for (uint32_t d = 0u; d < 2u; ++d) {
            CHECK(sel_ref[b * D + d] == sel_p0[b * D + d]);
            CHECK(sel_ref[b * D + d] == sel_p1[b * D + d]);
            CHECK(sel_ref[b * D + d] == sel_pnan[b * D + d]);
        }
    }
    printf("PASS [moe_tetris]: 384-bit marginal union + F_d-measurability (0/1/NaN future invariant) OK\n");
}

static void test_higham_and_nonfinite_guard(void) {
    float g128 = xeno_higham_dot_gamma_f32(128u);
    CHECK(g128 > 0.0f && xeno_ds41_is_finite_f32(g128));
    double expected_g128 = (128.0 * 5.9604644775390625e-8) / (1.0 - 128.0 * 5.9604644775390625e-8);
    CHECK((double)g128 >= expected_g128);
    /* Singularity guard */
    CHECK(!xeno_ds41_is_finite_f32(xeno_higham_dot_gamma_f32(16777216u)));

    /* NEVER prune when finalized == 0 */
    CHECK(xeno_higham_can_prune_subpage(-1000.0f, 0.0f, 1.0f, 1.0f, 128u, 0.0f, 0) == 0);
    /* Prune safely when finalized == 1 and certified upper bound < threshold */
    CHECK(xeno_higham_can_prune_subpage(-10.0f, 1.0f, 2.0f, 100.0f, 128u, -5.0f, 1) == 1);
    /* Refuse to prune when Higham error term pushes bound >= threshold */
    CHECK(xeno_higham_can_prune_subpage(0.0f, 0.0f, 1.0f, 1000.0f, 128u, 1e-6f, 1) == 0);
    /* Fail-closed on NaN / Inf / negative radius */
    CHECK(xeno_higham_can_prune_subpage((float)NAN, 0.0f, 1.0f, 1.0f, 128u, 100.0f, 1) == 0);
    CHECK(xeno_higham_can_prune_subpage(-10.0f, -0.1f, 1.0f, 1.0f, 128u, 0.0f, 1) == 0);
    CHECK(xeno_higham_can_prune_subpage(-10.0f, 0.0f, 1.0f, 1.0f, 20000000u, 0.0f, 1) == 0);

    /* Non-finite guard (tests AVX2 8-wide path and scalar tail) */
    float buf[19];
    for (int i = 0; i < 19; ++i) buf[i] = (float)i * 0.25f;
    CHECK(xeno_has_nonfinite_f32(buf, 19u) == 0);
    CHECK(xeno_has_nonfinite_f32(NULL, 0u) == 0);
    CHECK(xeno_has_nonfinite_f32(NULL, 4u) == 1);

    buf[17] = (float)NAN; /* tail element */
    CHECK(xeno_has_nonfinite_f32(buf, 19u) == 1);
    buf[17] = 1.0f;
    buf[5] = (float)HUGE_VAL; /* AVX2 lane element */
    CHECK(xeno_has_nonfinite_f32(buf, 19u) == 1);
    buf[5] = -(float)HUGE_VAL;
    CHECK(xeno_has_nonfinite_f32(buf, 19u) == 1);
    printf("PASS [higham_guard]: gamma(128)=%.3e, finalized=0 guard, nonfinite AVX2/scalar OK\n", (double)g128);
}

int main(void) {
    test_split_nibble_bijection();
    test_philox_gumbel_bounds();
    test_dinkelbach_and_oco();
    test_moe_tetris_causal();
    test_higham_and_nonfinite_guard();

    if (g_fails != 0) {
        fprintf(stderr, "DS41 JEWELS FAILED: %d/%d checks failed\n", g_fails, g_checks);
        return 1;
    }
    printf("ALL DS41 JEWELS TESTS PASSED (%d checks)\n", g_checks);
    return 0;
}
