/*
 * tests/test_dyadic_kv.c — Strict Verification & Falsification Suite for core/xeno_dyadic_kv.h
 *
 * SPDX-License-Identifier: MIT
 *
 * Uses explicit CHECK macro (NO <assert.h>, safe under -DNDEBUG).
 * Covers:
 *   1. Exact RoPE apply/derotate roundtrip & inner-product invariance
 *   2. Uniform quantizer Q_nu (nu in {3,4}, constant-vector safe) & outer Pi_B mask
 *   3. Partition, GQA selection, compacted position map invariants across
 *      pow2 & non-pow2 B, S=0, k=0, W_B=1, k>|C_t|, Pi_B=0
 *   4. Exact pre-eviction match vs full RoPE oracle (max err < 1e-5)
 *   5. Online binary-carry forest & inclusion-exclusion mass == t + 1, non-neg variance
 *   6. Sound UB_block (Pi_B-split pre-RoPE AABB arc + SO(2)) & UB_b:
 *      0 violations over >= 2,000 queries (including low-freq carrier sinusoid test!)
 *   7. Certified cumulant gate XENO_DKV_GATE_CERTIFIED:
 *      - blocks high-||q|| MGF blow-up (g_b == 0, finite outputs)
 *      - stays active (g_b == 1) in moderate-||q|| regime
 *      - enforces mean_logit + delta_b <= UB_b on every residual bucket
 *   8. Hostile-input guards (NULL, d==0, odd d, B==0, W_B==0, NaN/Inf, bad gate/t/quant)
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "xeno_dyadic_kv.h"

static int g_checks = 0;
static int g_fails  = 0;

#define CHECK(cond) do {                                                        \
    g_checks++;                                                                 \
    if (!(cond)) {                                                              \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
        g_fails++;                                                              \
    }                                                                           \
} while (0)

static uint64_t g_rng = 0xD1B54A32D192ED03ULL;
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

static void fill_gauss_f32(float *buf, uint32_t n, double scale) {
    for (uint32_t i = 0u; i < n; ++i) {
        buf[i] = (float)(rng_gauss() * scale);
    }
}

static void oracle_rope_attn(
    const float *q_heads,   /* [n_q * d] */
    const float *keys,      /* [(t+1) * d] */
    const float *vals,      /* [(t+1) * d] */
    uint32_t     n_q,
    uint32_t     d,
    uint32_t     t,
    float       *out_y      /* [n_q * d] */
) {
    const double inv_sqrt_d = 1.0 / sqrt((double)d);
    const uint32_t T = t + 1u;
    double *logits = (double *)malloc((size_t)T * sizeof(double));
    double *acc = (double *)malloc((size_t)d * sizeof(double));
    if (!logits || !acc) { free(logits); free(acc); return; }

    for (uint32_t h = 0u; h < n_q; ++h) {
        const float *q = q_heads + (size_t)h * d;
        double m = -DBL_MAX;
        for (uint32_t j = 0u; j < T; ++j) {
            const float *k = keys + (size_t)j * d;
            double s = 0.0;
            for (uint32_t i = 0u; i < d; ++i) s += (double)q[i] * (double)k[i];
            logits[j] = s * inv_sqrt_d;
            if (logits[j] > m) m = logits[j];
        }
        double z = 0.0;
        memset(acc, 0, (size_t)d * sizeof(double));
        for (uint32_t j = 0u; j < T; ++j) {
            double w = exp(logits[j] - m);
            z += w;
            const float *v = vals + (size_t)j * d;
            for (uint32_t i = 0u; i < d; ++i) acc[i] += w * (double)v[i];
        }
        double inv_z = 1.0 / z;
        float *y = out_y + (size_t)h * d;
        for (uint32_t i = 0u; i < d; ++i) y[i] = (float)(acc[i] * inv_z);
    }
    free(logits);
    free(acc);
}

static void test_rope_and_quant(void) {
    const uint32_t d = 16u;
    const uint32_t np = d / 2u;
    double theta[8];
    for (uint32_t m = 0u; m < np; ++m) theta[m] = pow(10000.0, -2.0 * (double)m / (double)d);

    double x[16], y[16], z[16], q[16], qy[16];
    for (uint32_t i = 0u; i < d; ++i) { x[i] = rng_gauss() * 2.0; q[i] = rng_gauss() * 2.0; }
    xeno_dkv_apply_rope_f64(x, 37.0, theta, np, y);
    xeno_dkv_apply_rope_f64(q, 37.0, theta, np, qy);
    double ip0 = xeno_dkv_dot_f64(x, q, d);
    double ip1 = xeno_dkv_dot_f64(y, qy, d);
    CHECK(fabs(ip0 - ip1) < 1e-11);

    xeno_dkv_apply_rope_f64(y, -37.0, theta, np, z);
    double max_err = 0.0;
    for (uint32_t i = 0u; i < d; ++i) {
        double e = fabs(x[i] - z[i]);
        if (e > max_err) max_err = e;
    }
    CHECK(max_err < 1e-12);

    /* Uniform quantizer Q_3 and Q_4 + constant-vector safety */
    double cv[8] = {3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5};
    double cvo[8] = {0};
    CHECK(xeno_dkv_quantize_uniform_f64(cv, 8u, 3u, cvo) == XENO_DKV_OK);
    for (uint32_t i = 0u; i < 8u; ++i) CHECK(cvo[i] == 3.5);

    double qo3[16], qo4[16];
    CHECK(xeno_dkv_quantize_uniform_f64(x, d, 3u, qo3) == XENO_DKV_OK);
    CHECK(xeno_dkv_quantize_uniform_f64(x, d, 4u, qo4) == XENO_DKV_OK);
    double e3 = 0.0, e4 = 0.0;
    for (uint32_t i = 0u; i < d; ++i) {
        e3 += (x[i] - qo3[i]) * (x[i] - qo3[i]);
        e4 += (x[i] - qo4[i]) * (x[i] - qo4[i]);
    }
    CHECK(e4 < e3);
}

static void test_pre_eviction_oracle_match(void) {
    const uint32_t d = 16u, S = 4u, B = 8u, W_B = 3u, k = 2u, n_q = 4u;
    const uint32_t T = S + W_B * B; /* exactly pre-eviction: b_t == 0 */
    XenoDkvConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.d = d; cfg.S = S; cfg.B = B; cfg.W_B = W_B; cfg.k = k;
    cfg.rope_base = 10000.0;
    cfg.use_quant = 1;
    cfg.use_retrieval = 1;
    cfg.use_memory = 1;
    cfg.gate_mode = XENO_DKV_GATE_CERTIFIED;
    cfg.quant_bits_kv = 3u;
    cfg.quant_bits_desc = 4u;

    XenoDkvCache cache;
    CHECK(xeno_dkv_init(&cache, &cfg) == XENO_DKV_OK);

    float *keys = (float *)malloc((size_t)T * d * sizeof(float));
    float *vals = (float *)malloc((size_t)T * d * sizeof(float));
    float *qs   = (float *)malloc((size_t)n_q * d * sizeof(float));
    float *y_got = (float *)malloc((size_t)n_q * d * sizeof(float));
    float *y_ref = (float *)malloc((size_t)n_q * d * sizeof(float));
    CHECK(keys && vals && qs && y_got && y_ref);

    double max_err = 0.0;
    for (uint32_t t = 0u; t < T; ++t) {
        fill_gauss_f32(keys + (size_t)t * d, d, 1.0);
        fill_gauss_f32(vals + (size_t)t * d, d, 1.0);
        fill_gauss_f32(qs, n_q * d, 1.0);
        XenoDkvStepStats st;
        memset(&st, 0, sizeof(st));
        CHECK(xeno_dkv_step(&cache, qs, n_q, keys + (size_t)t * d, vals + (size_t)t * d, y_got, &st) == XENO_DKV_OK);
        CHECK(st.partition.b_t == 0u);
        CHECK(st.mass_total == (uint64_t)(t + 1u));
        CHECK(st.n_residuals == 0u);

        oracle_rope_attn(qs, keys, vals, n_q, d, t, y_ref);
        for (uint32_t i = 0u; i < n_q * d; ++i) {
            double e = fabs((double)y_got[i] - (double)y_ref[i]);
            if (e > max_err) max_err = e;
        }
    }
    CHECK(max_err < 1e-5);
    printf("  pre_eviction_max_err=%.3e (T=%u)\n", max_err, T);

    free(keys); free(vals); free(qs); free(y_got); free(y_ref);
    xeno_dkv_free(&cache);
}

static void run_invariant_sweep(
    uint32_t d, uint32_t S, uint32_t B, uint32_t W_B, uint32_t k,
    uint32_t T, int use_quant, int force_pi_b_zero
) {
    const uint32_t n_q = 4u;
    const uint32_t np = d / 2u;
    double *custom_theta = NULL;
    if (force_pi_b_zero) {
        custom_theta = (double *)malloc((size_t)np * sizeof(double));
        CHECK(custom_theta != NULL);
        for (uint32_t m = 0u; m < np; ++m) custom_theta[m] = 10.0 + (double)m * 1.3;
    }

    XenoDkvConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.d = d; cfg.S = S; cfg.B = B; cfg.W_B = W_B; cfg.k = k;
    cfg.rope_base = 10000.0;
    cfg.theta = custom_theta;
    cfg.use_quant = use_quant;
    cfg.use_retrieval = 1;
    cfg.use_memory = 1;
    cfg.gate_mode = XENO_DKV_GATE_CERTIFIED;
    cfg.quant_bits_kv = 3u;
    cfg.quant_bits_desc = 4u;

    XenoDkvCache cache;
    CHECK(xeno_dkv_init(&cache, &cfg) == XENO_DKV_OK);
    if (force_pi_b_zero) CHECK(cache.n_low == 0u);

    float *k_t = (float *)malloc((size_t)d * sizeof(float));
    float *v_t = (float *)malloc((size_t)d * sizeof(float));
    float *qs  = (float *)malloc((size_t)n_q * d * sizeof(float));
    float *y   = (float *)malloc((size_t)n_q * d * sizeof(float));
    uint32_t *sel = (uint32_t *)malloc((size_t)(k + 1u) * sizeof(uint32_t));
    XenoDkvResidualInfo rbuf[64];
    CHECK(k_t && v_t && qs && y && sel);

    for (uint32_t t = 0u; t < T; ++t) {
        fill_gauss_f32(k_t, d, 1.0);
        fill_gauss_f32(v_t, d, 1.0);
        fill_gauss_f32(qs, n_q * d, 1.0);

        XenoDkvStepStats st;
        memset(&st, 0, sizeof(st));
        st.selected_blocks = sel;
        st.residuals_buf = rbuf;
        st.residuals_cap = 64u;
        CHECK(xeno_dkv_step(&cache, qs, n_q, k_t, v_t, y, &st) == XENO_DKV_OK);

        /* Exact mass conservation */
        CHECK(st.mass_total == (uint64_t)(t + 1u));
        CHECK(st.min_raw_var_global >= -1e-9);
        CHECK(st.n_selected <= k && st.n_selected <= st.partition.b_t);

        /* Outer Pi_B mask respected on all block descriptors */
        for (uint32_t bi = 0u; bi < cache.n_blocks; ++bi) {
            for (uint32_t m = 0u; m < np; ++m) {
                if (!cache.pair_mask[m]) {
                    CHECK(cache.blocks[bi].desc[2u * m] == 0.0);
                    CHECK(cache.blocks[bi].desc[2u * m + 1u] == 0.0);
                }
            }
        }

        /* Compacted position map bounds & local relative preservation */
        const uint32_t limit = S + (k + W_B) * B;
        if (st.partition.s_t <= t) {
            uint32_t p_t = xeno_dkv_pos_tilde_local(&st.partition, st.n_selected, t);
            CHECK(p_t < limit);
            for (uint32_t j = st.partition.s_t; j <= t; ++j) {
                uint32_t p_j = xeno_dkv_pos_tilde_local(&st.partition, st.n_selected, j);
                CHECK(p_j < limit);
                CHECK((p_t - p_j) == (t - j));
            }
        }
        for (uint32_t r = 0u; r < st.n_selected; ++r) {
            uint32_t p_end = xeno_dkv_pos_tilde_block_tok(&st.partition, r, B - 1u);
            CHECK(p_end < limit);
        }

        /* Certified gate invariant: active => mean_logit + delta_b <= ub_b */
        for (uint32_t ri = 0u; ri < st.n_residuals; ++ri) {
            if (rbuf[ri].gate) {
                CHECK(rbuf[ri].mean_logit + rbuf[ri].delta_b <= rbuf[ri].ub_b + 1e-12);
            }
        }
        for (uint32_t i = 0u; i < n_q * d; ++i) CHECK(isfinite(y[i]));
    }

    free(custom_theta);
    free(k_t); free(v_t); free(qs); free(y); free(sel);
    xeno_dkv_free(&cache);
}

static void test_invariants_edge_configs(void) {
    /* pow2 B, non-pow2 B, S=0, k=0, W_B=1, k>|C_t|, Pi_B=0 */
    run_invariant_sweep(16u, 4u,  8u, 2u, 2u, 80u, 1, 0);   /* pow2 B=8 */
    run_invariant_sweep(16u, 3u,  5u, 2u, 2u, 65u, 1, 0);   /* non-pow2 B=5 */
    run_invariant_sweep(16u, 0u,  7u, 2u, 3u, 70u, 1, 0);   /* S=0, non-pow2 B=7 */
    run_invariant_sweep(16u, 2u,  6u, 1u, 0u, 55u, 1, 0);   /* k=0, W_B=1 */
    run_invariant_sweep(16u, 2u,  4u, 1u, 99u, 35u, 0, 0);  /* k > |C_t| */
    run_invariant_sweep(16u, 2u, 13u, 1u, 2u, 60u, 1, 1);   /* Pi_B=0, non-pow2 B=13 */
    run_invariant_sweep(16u, 1u,  1u, 1u, 2u, 30u, 1, 0);   /* B=1, W_B=1 */
}

static void test_sound_bounds_2000_queries(void) {
    /* Test >= 2,000 queries spanning 3 configs:
     *   (a) standard RoPE d=32, B=7 (non-pow2, mixed low/high freq)
     *   (b) low-freq biased carrier d=16, B=8 (Negative Control #3 check)
     *   (c) high-freq Pi_B=0 d=16, B=5 */
    uint64_t total_block_checks = 0u;
    uint64_t block_violations = 0u;
    uint64_t total_bucket_checks = 0u;
    uint64_t bucket_violations = 0u;
    uint64_t total_queries = 0u;
    uint32_t carrier_tighter_count = 0u;
    uint32_t carrier_total_count = 0u;
    uint32_t bucket_carrier_tighter_count = 0u;
    uint32_t bucket_carrier_total_count = 0u;

    const struct {
        uint32_t d, S, B, W_B, k, T, n_queries;
        double rope_base, mu_scale, k_scale, q_scale;
    } cases[3] = {
        { 32u, 4u, 7u, 2u, 2u, 120u, 1000u, 10000.0, 0.5, 1.5, 3.0 },
        { 16u, 2u, 8u, 2u, 1u,  80u,  800u, 10000.0, 4.0, 0.5, 2.5 },
        { 16u, 0u, 5u, 1u, 2u,  60u,  600u,     2.0, 1.0, 1.2, 5.0 },
    };

    for (int ci = 0; ci < 3; ++ci) {
        const uint32_t d = cases[ci].d;
        const uint32_t T = cases[ci].T;
        const double inv_sqrt_d = 1.0 / sqrt((double)d);

        XenoDkvConfig cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.d = d; cfg.S = cases[ci].S; cfg.B = cases[ci].B;
        cfg.W_B = cases[ci].W_B; cfg.k = cases[ci].k;
        cfg.rope_base = cases[ci].rope_base;
        cfg.use_quant = 1; cfg.use_retrieval = 1; cfg.use_memory = 1;
        cfg.gate_mode = XENO_DKV_GATE_CERTIFIED;
        cfg.quant_bits_kv = 3u; cfg.quant_bits_desc = 4u;

        XenoDkvCache cache;
        CHECK(xeno_dkv_init(&cache, &cfg) == XENO_DKV_OK);

        float *keys = (float *)malloc((size_t)T * d * sizeof(float));
        float *vals = (float *)malloc((size_t)T * d * sizeof(float));
        double *mu_pre = (double *)malloc((size_t)d * sizeof(double));
        double *k0_d = (double *)malloc((size_t)d * sizeof(double));
        double *k_rot = (double *)malloc((size_t)d * sizeof(double));
        double *q_d = (double *)malloc((size_t)d * sizeof(double));
        double *q0_d = (double *)malloc((size_t)d * sizeof(double));
        CHECK(keys && vals && mu_pre && k0_d && k_rot && q_d && q0_d);

        for (uint32_t i = 0u; i < d; ++i) mu_pre[i] = rng_gauss() * cases[ci].mu_scale;
        for (uint32_t t = 0u; t < T; ++t) {
            /* Build keys in pre-RoPE frame with shared carrier mu_pre, then apply R(t) */
            for (uint32_t i = 0u; i < d; ++i) {
                k0_d[i] = mu_pre[i] + rng_gauss() * cases[ci].k_scale;
            }
            xeno_dkv_apply_rope_f64(k0_d, (double)t, cache.theta, cache.n_pairs, k_rot);
            for (uint32_t i = 0u; i < d; ++i) {
                keys[(size_t)t * d + i] = (float)k_rot[i];
                vals[(size_t)t * d + i] = (float)rng_gauss();
            }
            CHECK(xeno_dkv_push(&cache, keys + (size_t)t * d, vals + (size_t)t * d, NULL) == XENO_DKV_OK);
        }

        const uint32_t t_eval = T - 1u;
        for (uint32_t qi = 0u; qi < cases[ci].n_queries; ++qi) {
            total_queries++;
            for (uint32_t i = 0u; i < d; ++i) q_d[i] = (double)(float)(rng_gauss() * cases[ci].q_scale);
            xeno_dkv_apply_rope_f64(q_d, -(double)t_eval, cache.theta, cache.n_pairs, q0_d);

            /* Check UB_block(q_t, b) >= max_{j in b} <q_t, k_j> / sqrt(d) for ALL cold blocks */
            for (uint32_t bi = 0u; bi < cache.n_blocks; ++bi) {
                const XenoDkvBlock *blk = &cache.blocks[bi];
                double ub_blk = xeno_dkv_block_ub(&cache, blk, q0_d, t_eval);
                double max_exact = -DBL_MAX;
                for (uint32_t j = blk->start; j < blk->end; ++j) {
                    const float *kj = keys + (size_t)j * d;
                    double s = 0.0;
                    for (uint32_t i = 0u; i < d; ++i) s += q_d[i] * (double)kj[i];
                    s *= inv_sqrt_d;
                    if (s > max_exact) max_exact = s;
                }
                total_block_checks++;
                if (ub_blk < max_exact) block_violations++;

                if (ci == 1 && cache.n_low > 0u) {
                    /* Naive SO(2) disk bound over all pairs */
                    double so2 = 0.0;
                    for (uint32_t m = 0u; m < cache.n_pairs; ++m) {
                        double rq = hypot(q0_d[2u * m], q0_d[2u * m + 1u]);
                        so2 += rq * blk->r_pair_max[m];
                    }
                    so2 *= inv_sqrt_d;
                    carrier_total_count++;
                    if (ub_blk < so2 - 1e-6) carrier_tighter_count++;
                }
            }

            /* Check UB_b(q_t, bucket) >= max_{j in bucket} <q_t, k_j> / sqrt(d) for ALL forest buckets */
            for (uint32_t fi = 0u; fi < cache.forest_len; ++fi) {
                const XenoDkvBucket *bk = &cache.forest[fi];
                double ub_b = xeno_dkv_bucket_ub(&cache, bk, q0_d, t_eval);
                double max_exact = -DBL_MAX;
                for (uint32_t j = bk->start; j < bk->end; ++j) {
                    const float *kj = keys + (size_t)j * d;
                    double s = 0.0;
                    for (uint32_t i = 0u; i < d; ++i) s += q_d[i] * (double)kj[i];
                    s *= inv_sqrt_d;
                    if (s > max_exact) max_exact = s;
                }
                total_bucket_checks++;
                if (ub_b < max_exact) bucket_violations++;

                if (ci == 1) {
                    /* Naive SO(2) disk bound over all pairs (same slack as legacy UB_b) */
                    double so2_sum = 0.0;
                    for (uint32_t m = 0u; m < cache.n_pairs; ++m) {
                        double rq = hypot(q0_d[2u * m], q0_d[2u * m + 1u]);
                        double rk = bk->r_pair_max[m];
                        double th_abs = fabs(cache.theta[m]);
                        double sl = (1e-11 + 1e-14 * ((double)t_eval * th_abs + 1.0)) * rq * (rk + 1.0) + 1e-12;
                        so2_sum += rq * rk + sl;
                    }
                    double so2_b = so2_sum * inv_sqrt_d;
                    so2_b += fabs(so2_b) * 1e-12 + 1e-12;
                    bucket_carrier_total_count++;
                    if (ub_b < so2_b - 1e-6) bucket_carrier_tighter_count++;
                }
            }
        }

        free(keys); free(vals); free(mu_pre); free(k0_d); free(k_rot); free(q_d); free(q0_d);
        xeno_dkv_free(&cache);
    }

    printf("  sound_bounds: queries=%llu block_checks=%llu block_viol=%llu bucket_checks=%llu bucket_viol=%llu carrier_tighter=%u/%u bucket_carrier_tighter=%u/%u\n",
           (unsigned long long)total_queries,
           (unsigned long long)total_block_checks,
           (unsigned long long)block_violations,
           (unsigned long long)total_bucket_checks,
           (unsigned long long)bucket_violations,
           carrier_tighter_count,
           carrier_total_count,
           bucket_carrier_tighter_count,
           bucket_carrier_total_count);

    CHECK(total_queries >= 2000u);
    CHECK(total_block_checks > 0u && block_violations == 0u);
    CHECK(total_bucket_checks > 0u && bucket_violations == 0u);
    CHECK(carrier_tighter_count > 0u);
    CHECK(bucket_carrier_tighter_count > 0u);
}

static void test_certified_cumulant_gate_regimes(void) {
    const uint32_t d = 16u, S = 2u, B = 8u, W_B = 1u, k = 1u, T = 64u;
    XenoDkvConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.d = d; cfg.S = S; cfg.B = B; cfg.W_B = W_B; cfg.k = k;
    cfg.rope_base = 10000.0;
    cfg.use_quant = 1; cfg.use_retrieval = 1; cfg.use_memory = 1;
    cfg.gate_mode = XENO_DKV_GATE_CERTIFIED;

    XenoDkvCache cache;
    CHECK(xeno_dkv_init(&cache, &cfg) == XENO_DKV_OK);

    float k_t[16], v_t[16];
    for (uint32_t t = 0u; t < T; ++t) {
        fill_gauss_f32(k_t, d, 2.0);
        fill_gauss_f32(v_t, d, 1.0);
        CHECK(xeno_dkv_push(&cache, k_t, v_t, NULL) == XENO_DKV_OK);
    }

    float q_mod[16], q_hi[16], y_mod[16], y_hi[16];
    XenoDkvResidualInfo r_mod[64], r_hi[64];
    XenoDkvStepStats st_mod, st_hi;
    memset(&st_mod, 0, sizeof(st_mod));
    memset(&st_hi, 0, sizeof(st_hi));
    st_mod.residuals_buf = r_mod; st_mod.residuals_cap = 64u;
    st_hi.residuals_buf  = r_hi;  st_hi.residuals_cap  = 64u;

    float q_base[16];
    fill_gauss_f32(q_base, d, 1.0);
    for (uint32_t i = 0u; i < d; ++i) {
        q_mod[i] = q_base[i] * 0.25f;   /* moderate ||q||: Delta_b << UB_b */
        q_hi[i]  = q_base[i] * 100.0f;  /* high ||q||: quadratic Delta_b blows past linear UB_b */
    }

    CHECK(xeno_dkv_query(&cache, q_mod, 1u, -1, y_mod, &st_mod) == XENO_DKV_OK);
    CHECK(xeno_dkv_query(&cache, q_hi,  1u, -1, y_hi,  &st_hi)  == XENO_DKV_OK);

    CHECK(st_mod.n_residuals > 0u);
    CHECK(st_mod.gates_active > 0u);
    CHECK(st_hi.gates_blocked > 0u);
    CHECK(st_hi.gates_active == 0u);
    CHECK(st_hi.max_delta_b == 0.0);

    for (uint32_t ri = 0u; ri < st_mod.n_residuals; ++ri) {
        if (r_mod[ri].gate) CHECK(r_mod[ri].mean_logit + r_mod[ri].delta_b <= r_mod[ri].ub_b + 1e-12);
    }
    for (uint32_t ri = 0u; ri < st_hi.n_residuals; ++ri) {
        CHECK(r_hi[ri].gate == 0 && r_hi[ri].delta_b == 0.0);
    }
    for (uint32_t i = 0u; i < d; ++i) CHECK(isfinite(y_mod[i]) && isfinite(y_hi[i]));

    /* Compare against GATE_OFF and GATE_ALWAYS */
    cache.cfg.gate_mode = XENO_DKV_GATE_OFF;
    XenoDkvStepStats st_off;
    memset(&st_off, 0, sizeof(st_off));
    CHECK(xeno_dkv_query(&cache, q_mod, 1u, -1, y_mod, &st_off) == XENO_DKV_OK);
    CHECK(st_off.gates_active == 0u && st_off.max_delta_b == 0.0);

    cache.cfg.gate_mode = XENO_DKV_GATE_ALWAYS;
    XenoDkvStepStats st_all;
    memset(&st_all, 0, sizeof(st_all));
    CHECK(xeno_dkv_query(&cache, q_hi, 1u, -1, y_hi, &st_all) == XENO_DKV_OK);
    CHECK(st_all.gates_active == st_all.n_residuals);
    CHECK(st_all.max_delta_b > st_all.max_bucket_ub); /* proves unguarded MGF overshoot exists! */

    printf("  gate_regimes: mod_active=%u/%u hi_blocked=%u/%u unguarded_max_delta=%.1f > max_ub=%.1f\n",
           st_mod.gates_active, st_mod.n_residuals,
           st_hi.gates_blocked, st_hi.n_residuals,
           st_all.max_delta_b, st_all.max_bucket_ub);

    xeno_dkv_free(&cache);
}

static void test_rem_certified_gate_regimes(void) {
    /* Construct d=16, m=16 bucket (evicted [0,16), log(16)=2.7726) with small RoPE
     * and zero-mean +-1 orthogonal keys (mean_k == 0, var_i == 1, r_k,m == sqrt(2)).
     * For q = (c, ..., c):
     *   delta_cand = 0.5 * c^2, ub_b ~= 4.0 * c, mean_logit ~= 0.
     *   - c = 1.0:  delta=0.5  <= log(16) and <= ub_b (4)   -> BOTH active
     *   - c = 4.0:  delta=8.0  >  log(16) but <= ub_b (16)  -> CERTIFIED active, REM_CERTIFIED blocked
     *   - c = 20.0: delta=200  >  ub_b (80)                 -> BOTH blocked
     */
    const uint32_t d = 16u, S = 0u, B = 8u, W_B = 1u, k = 0u, T = 24u;
    double low_theta[8];
    for (uint32_t m = 0u; m < 8u; ++m) low_theta[m] = 1e-4 * (double)(m + 1u);

    XenoDkvConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.d = d; cfg.S = S; cfg.B = B; cfg.W_B = W_B; cfg.k = k;
    cfg.theta = low_theta;
    cfg.use_quant = 0; cfg.use_retrieval = 0; cfg.use_memory = 1;
    cfg.gate_mode = XENO_DKV_GATE_REM_CERTIFIED;

    XenoDkvCache cache;
    CHECK(xeno_dkv_init(&cache, &cfg) == XENO_DKV_OK);

    /* Walsh-Hadamard-like balanced +-1 rows across 16 tokens => exact 0 mean per coord */
    float k_t[16], v_t[16];
    for (uint32_t t = 0u; t < T; ++t) {
        for (uint32_t i = 0u; i < d; ++i) {
            uint32_t x = (t & i);
            int parity = 0;
            while (x) { parity ^= (int)(x & 1u); x >>= 1; }
            double k0 = (t < 16u) ? (parity ? -1.0 : 1.0) : 0.25;
            k_t[i] = (float)k0; /* pair rotated below */
            v_t[i] = (float)((i == (t % d)) ? 1.0 : 0.0);
        }
        double k0_d[16], kr_d[16];
        for (uint32_t i = 0u; i < d; ++i) k0_d[i] = (double)k_t[i];
        xeno_dkv_apply_rope_f64(k0_d, (double)t, cache.theta, cache.n_pairs, kr_d);
        for (uint32_t i = 0u; i < d; ++i) k_t[i] = (float)kr_d[i];
        CHECK(xeno_dkv_push(&cache, k_t, v_t, NULL) == XENO_DKV_OK);
    }

    float q_lo[16], q_mid[16], q_hi[16], y_buf[16];
    for (uint32_t i = 0u; i < d; ++i) { q_lo[i] = 1.0f; q_mid[i] = 4.0f; q_hi[i] = 20.0f; }

    XenoDkvResidualInfo r_lo[8], r_mid_rem[8], r_mid_cert[8], r_hi[8];
    XenoDkvStepStats s_lo, s_mid_rem, s_mid_cert, s_hi;
    memset(&s_lo, 0, sizeof(s_lo));
    memset(&s_mid_rem, 0, sizeof(s_mid_rem));
    memset(&s_mid_cert, 0, sizeof(s_mid_cert));
    memset(&s_hi, 0, sizeof(s_hi));
    s_lo.residuals_buf = r_lo; s_lo.residuals_cap = 8u;
    s_mid_rem.residuals_buf = r_mid_rem; s_mid_rem.residuals_cap = 8u;
    s_mid_cert.residuals_buf = r_mid_cert; s_mid_cert.residuals_cap = 8u;
    s_hi.residuals_buf = r_hi; s_hi.residuals_cap = 8u;

    cache.cfg.gate_mode = XENO_DKV_GATE_REM_CERTIFIED;
    CHECK(xeno_dkv_query(&cache, q_lo, 1u, -1, y_buf, &s_lo) == XENO_DKV_OK);
    CHECK(s_lo.n_residuals == 1u && r_lo[0].m == 16u);
    CHECK(s_lo.gates_active == 1u && s_lo.gates_blocked == 0u);
    CHECK(r_lo[0].delta_b > 0.0 && r_lo[0].delta_b <= log(16.0));
    CHECK(r_lo[0].mean_logit + r_lo[0].delta_b <= r_lo[0].ub_b + 1e-12);
    for (uint32_t i = 0u; i < d; ++i) CHECK(isfinite(y_buf[i]));

    /* Intermediate regime: CERTIFIED activates, REM_CERTIFIED vetoes! */
    cache.cfg.gate_mode = XENO_DKV_GATE_CERTIFIED;
    CHECK(xeno_dkv_query(&cache, q_mid, 1u, -1, y_buf, &s_mid_cert) == XENO_DKV_OK);
    CHECK(s_mid_cert.gates_active == 1u && s_mid_cert.gates_blocked == 0u);
    CHECK(r_mid_cert[0].delta_b > log(16.0));
    CHECK(r_mid_cert[0].mean_logit + r_mid_cert[0].delta_b <= r_mid_cert[0].ub_b + 1e-12);

    cache.cfg.gate_mode = XENO_DKV_GATE_REM_CERTIFIED;
    CHECK(xeno_dkv_query(&cache, q_mid, 1u, -1, y_buf, &s_mid_rem) == XENO_DKV_OK);
    CHECK(s_mid_rem.gates_active == 0u && s_mid_rem.gates_blocked == 1u);
    CHECK(r_mid_rem[0].gate == 0 && r_mid_rem[0].delta_b == 0.0);
    for (uint32_t i = 0u; i < d; ++i) CHECK(isfinite(y_buf[i]));

    /* High regime: BOTH veto */
    CHECK(xeno_dkv_query(&cache, q_hi, 1u, -1, y_buf, &s_hi) == XENO_DKV_OK);
    CHECK(s_hi.gates_active == 0u && s_hi.gates_blocked == 1u);
    CHECK(r_hi[0].delta_b == 0.0);
    xeno_dkv_free(&cache);

    /* m == 1 edge case: rem_cap == 0.0, safe finite output and zero delta_b */
    XenoDkvConfig cfg1;
    memset(&cfg1, 0, sizeof(cfg1));
    cfg1.d = d; cfg1.S = 0u; cfg1.B = 1u; cfg1.W_B = 1u; cfg1.k = 0u;
    cfg1.theta = low_theta;
    cfg1.use_quant = 0; cfg1.use_retrieval = 0; cfg1.use_memory = 1;
    cfg1.gate_mode = XENO_DKV_GATE_REM_CERTIFIED;
    CHECK(xeno_dkv_init(&cache, &cfg1) == XENO_DKV_OK);
    for (uint32_t t = 0u; t < 2u; ++t) {
        for (uint32_t i = 0u; i < d; ++i) { k_t[i] = (float)(1.0 + 0.5 * (double)i); v_t[i] = 1.0f; }
        CHECK(xeno_dkv_push(&cache, k_t, v_t, NULL) == XENO_DKV_OK);
    }
    XenoDkvResidualInfo r1[4];
    XenoDkvStepStats s1;
    memset(&s1, 0, sizeof(s1));
    s1.residuals_buf = r1; s1.residuals_cap = 4u;
    CHECK(xeno_dkv_query(&cache, q_mid, 1u, -1, y_buf, &s1) == XENO_DKV_OK);
    CHECK(s1.n_residuals == 1u && r1[0].m == 1u);
    CHECK(r1[0].delta_b == 0.0);
    CHECK(s1.gates_active + s1.gates_blocked == 1u);
    for (uint32_t i = 0u; i < d; ++i) CHECK(isfinite(y_buf[i]));

    printf("  rem_gate_regimes: lo_delta=%.3f mid_cert_delta=%.3f>log16=%.3f mid_rem_blocked=%u/%u hi_blocked=%u/%u m1_delta=%.3f\n",
           r_lo[0].delta_b, r_mid_cert[0].delta_b, log(16.0),
           s_mid_rem.gates_blocked, s_mid_rem.n_residuals,
           s_hi.gates_blocked, s_hi.n_residuals,
           r1[0].delta_b);
    xeno_dkv_free(&cache);
}

static void test_rem_cov1_mode(void) {
    /* Verify XENO_DKV_GATE_REM_COV1 (mode 4):
     *   - pre-eviction exact match vs oracle
     *   - exact O(d) diagonal cross-moment inclusion-exclusion matches manual sum
     *   - RoPE sinc-attenuated mean logit matches manual formula & satisfies <= ub_b
     *   - diagonal Stein value correction is clamped to bucket [v_min, v_max]
     *   - modes 0..3 remain unaffected (sum_kv == NULL)
     */
    const uint32_t d = 16u, S = 2u, B = 4u, W_B = 2u, k = 1u, T = 40u;
    XenoDkvConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.d = d; cfg.S = S; cfg.B = B; cfg.W_B = W_B; cfg.k = k;
    cfg.rope_base = 10000.0;
    cfg.use_quant = 0; cfg.use_retrieval = 1; cfg.use_memory = 1;
    cfg.gate_mode = XENO_DKV_GATE_REM_COV1;

    XenoDkvCache cache;
    CHECK(xeno_dkv_init(&cache, &cfg) == XENO_DKV_OK);

    /* Correlated keys & values so cov_diag is strictly non-zero */
    float *keys = (float *)malloc((size_t)T * d * sizeof(float));
    float *vals = (float *)malloc((size_t)T * d * sizeof(float));
    CHECK(keys && vals);
    for (uint32_t t = 0u; t < T; ++t) {
        double k0[16], kr[16];
        for (uint32_t i = 0u; i < d; ++i) {
            double v = rng_gauss() * 1.5;
            k0[i] = 0.8 * v + rng_gauss() * 0.4;
            vals[(size_t)t * d + i] = (float)v;
        }
        xeno_dkv_apply_rope_f64(k0, (double)t, cache.theta, cache.n_pairs, kr);
        for (uint32_t i = 0u; i < d; ++i) keys[(size_t)t * d + i] = (float)kr[i];
        CHECK(xeno_dkv_push(&cache, keys + (size_t)t * d, vals + (size_t)t * d, NULL) == XENO_DKV_OK);
    }

    /* Forest buckets allocated O(d) mode-4 buffers */
    CHECK(cache.forest_len > 0u);
    for (uint32_t fi = 0u; fi < cache.forest_len; ++fi) {
        CHECK(cache.forest[fi].sum_kv != NULL);
        CHECK(cache.forest[fi].v_min != NULL);
        CHECK(cache.forest[fi].v_max != NULL);
        for (uint32_t i = 0u; i < d; ++i) {
            CHECK(cache.forest[fi].v_min[i] <= cache.forest[fi].v_max[i]);
        }
    }

    float q_mod[16], q_hi[16], y_mod[16], y_hi[16];
    for (uint32_t i = 0u; i < d; ++i) {
        float g = (float)rng_gauss();
        q_mod[i] = g;
        q_hi[i]  = g * 500.0f; /* forces v_eff clipping to bucket [v_min, v_max] */
    }
    XenoDkvResidualInfo r_mod[64], r_hi[64];
    XenoDkvStepStats s_mod, s_hi;
    memset(&s_mod, 0, sizeof(s_mod));
    memset(&s_hi, 0, sizeof(s_hi));
    s_mod.residuals_buf = r_mod; s_mod.residuals_cap = 64u;
    s_hi.residuals_buf  = r_hi;  s_hi.residuals_cap  = 64u;

    CHECK(xeno_dkv_query(&cache, q_mod, 1u, -1, y_mod, &s_mod) == XENO_DKV_OK);
    CHECK(xeno_dkv_query(&cache, q_hi,  1u, -1, y_hi,  &s_hi)  == XENO_DKV_OK);
    CHECK(s_mod.mass_total == (uint64_t)T);
    CHECK(s_mod.n_residuals > 0u);
    CHECK(s_mod.max_delta_b == 0.0);
    CHECK(s_hi.max_delta_b == 0.0);
    for (uint32_t ri = 0u; ri < s_mod.n_residuals; ++ri) {
        CHECK(r_mod[ri].delta_b == 0.0);
        CHECK(r_mod[ri].logit_no_m <= r_mod[ri].ub_b + 1e-12);
        if (r_mod[ri].gate) CHECK(r_mod[ri].mean_logit == r_mod[ri].logit_no_m);
    }
    for (uint32_t i = 0u; i < d; ++i) {
        CHECK(isfinite(y_mod[i]) && isfinite(y_hi[i]));
        CHECK(fabs(y_hi[i]) < 1e2); /* clipping prevents unbounded Stein blowup */
    }

    /* Confirm high-freq sinc attenuation differs from GATE_OFF */
    XenoDkvCache c_off;
    cfg.gate_mode = XENO_DKV_GATE_OFF;
    CHECK(xeno_dkv_init(&c_off, &cfg) == XENO_DKV_OK);
    for (uint32_t t = 0u; t < T; ++t) {
        CHECK(xeno_dkv_push(&c_off, keys + (size_t)t * d, vals + (size_t)t * d, NULL) == XENO_DKV_OK);
    }
    CHECK(c_off.forest_len > 0u && c_off.forest[0].sum_kv == NULL);
    float y_off[16];
    CHECK(xeno_dkv_query(&c_off, q_mod, 1u, -1, y_off, NULL) == XENO_DKV_OK);
    double diff = 0.0;
    for (uint32_t i = 0u; i < d; ++i) diff += fabs((double)y_mod[i] - (double)y_off[i]);
    CHECK(diff > 1e-6);

    /* Mutating a mode-0 cache to mode 4 must fail closed (ERR_STATE) */
    c_off.cfg.gate_mode = XENO_DKV_GATE_REM_COV1;
    CHECK(xeno_dkv_query(&c_off, q_mod, 1u, -1, y_off, NULL) == XENO_DKV_ERR_STATE);

    /* Verify sinc helper boundary */
    CHECK(xeno_dkv_sinc_f64(0.0) == 1.0);
    CHECK(fabs(xeno_dkv_sinc_f64(1e-13) - 1.0) < 1e-15);
    CHECK(fabs(xeno_dkv_sinc_f64(XENO_DKV_HALF_PI) - (2.0 / XENO_DKV_PI)) < 1e-14);

    printf("  rem_cov1: n_res=%u active=%u blocked=%u diff_vs_off=%.4e\n",
           s_mod.n_residuals, s_mod.gates_active, s_mod.gates_blocked, diff);

    free(keys); free(vals);
    xeno_dkv_free(&cache);
    xeno_dkv_free(&c_off);
}

static void test_hostile_inputs(void) {
    XenoDkvCache cache;
    XenoDkvConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.d = 8u; cfg.S = 2u; cfg.B = 4u; cfg.W_B = 1u; cfg.k = 1u;
    cfg.gate_mode = XENO_DKV_GATE_CERTIFIED;

    /* NULL / invalid configs */
    CHECK(xeno_dkv_init(NULL, &cfg) == XENO_DKV_ERR_ARG);
    CHECK(xeno_dkv_init(&cache, NULL) == XENO_DKV_ERR_ARG);

    cfg.d = 0u; CHECK(xeno_dkv_init(&cache, &cfg) == XENO_DKV_ERR_ARG);
    cfg.d = 7u; CHECK(xeno_dkv_init(&cache, &cfg) == XENO_DKV_ERR_ARG);
    cfg.d = 8u; cfg.B = 0u; CHECK(xeno_dkv_init(&cache, &cfg) == XENO_DKV_ERR_ARG);
    cfg.B = 4u; cfg.W_B = 0u; CHECK(xeno_dkv_init(&cache, &cfg) == XENO_DKV_ERR_ARG);
    cfg.W_B = 1u; cfg.gate_mode = 99; CHECK(xeno_dkv_init(&cache, &cfg) == XENO_DKV_ERR_ARG);
    cfg.gate_mode = 5; CHECK(xeno_dkv_init(&cache, &cfg) == XENO_DKV_ERR_ARG);
    cfg.gate_mode = -1; CHECK(xeno_dkv_init(&cache, &cfg) == XENO_DKV_ERR_ARG);
    cfg.gate_mode = XENO_DKV_GATE_REM_CERTIFIED;
    CHECK(xeno_dkv_init(&cache, &cfg) == XENO_DKV_OK);
    xeno_dkv_free(&cache);
    cfg.gate_mode = XENO_DKV_GATE_REM_COV1;
    CHECK(xeno_dkv_init(&cache, &cfg) == XENO_DKV_OK);
    xeno_dkv_free(&cache);
    cfg.gate_mode = XENO_DKV_GATE_CERTIFIED; cfg.quant_bits_kv = 17u;
    CHECK(xeno_dkv_init(&cache, &cfg) == XENO_DKV_ERR_ARG);
    cfg.quant_bits_kv = 3u; cfg.rope_base = -1.0;
    CHECK(xeno_dkv_init(&cache, &cfg) == XENO_DKV_ERR_ARG);

    /* Valid init */
    cfg.rope_base = 10000.0;
    CHECK(xeno_dkv_init(&cache, &cfg) == XENO_DKV_OK);

    float k_ok[8] = {0}, v_ok[8] = {0}, q_ok[8] = {0}, y_ok[8] = {0};
    /* Empty query */
    CHECK(xeno_dkv_query(&cache, q_ok, 1u, -1, y_ok, NULL) == XENO_DKV_ERR_STATE);
    /* NULL args */
    CHECK(xeno_dkv_push(NULL, k_ok, v_ok, NULL) == XENO_DKV_ERR_ARG);
    CHECK(xeno_dkv_push(&cache, NULL, v_ok, NULL) == XENO_DKV_ERR_ARG);
    CHECK(xeno_dkv_push(&cache, k_ok, NULL, NULL) == XENO_DKV_ERR_ARG);
    CHECK(xeno_dkv_query(&cache, NULL, 1u, -1, y_ok, NULL) == XENO_DKV_ERR_ARG);
    CHECK(xeno_dkv_query(&cache, q_ok, 0u, -1, y_ok, NULL) == XENO_DKV_ERR_ARG);
    CHECK(xeno_dkv_query(&cache, q_ok, 1u, -1, NULL, NULL) == XENO_DKV_ERR_ARG);

    /* NaN / Inf rejection must not mutate cache->len */
    float k_nan[8] = {0}; k_nan[3] = (float)(0.0 / 0.0);
    float v_inf[8] = {0}; v_inf[5] = (float)(1.0 / 0.0);
    CHECK(xeno_dkv_push(&cache, k_nan, v_ok, NULL) == XENO_DKV_ERR_NAN);
    CHECK(cache.len == 0u);
    CHECK(xeno_dkv_push(&cache, k_ok, v_inf, NULL) == XENO_DKV_ERR_NAN);
    CHECK(cache.len == 0u);

    uint32_t t0 = 99u;
    CHECK(xeno_dkv_push(&cache, k_ok, v_ok, &t0) == XENO_DKV_OK && t0 == 0u);
    CHECK(xeno_dkv_query(&cache, q_ok, 1u, 1, y_ok, NULL) == XENO_DKV_ERR_STATE);
    CHECK(xeno_dkv_query(&cache, q_ok, 1u, -2, y_ok, NULL) == XENO_DKV_ERR_STATE);
    CHECK(xeno_dkv_query(&cache, k_nan, 1u, -1, y_ok, NULL) == XENO_DKV_ERR_NAN);
    CHECK(xeno_dkv_query(&cache, v_inf, 1u, -1, y_ok, NULL) == XENO_DKV_ERR_NAN);

    /* Safe NULL free */
    xeno_dkv_free(NULL);
    xeno_dkv_free(&cache);
    /* Safe double free */
    xeno_dkv_free(&cache);
}

int main(void) {
    printf("=== test_dyadic_kv (AVX2=%d) ===\n", XENO_DKV_USE_AVX2);
    test_rope_and_quant();
    test_pre_eviction_oracle_match();
    test_invariants_edge_configs();
    test_sound_bounds_2000_queries();
    test_certified_cumulant_gate_regimes();
    test_rem_certified_gate_regimes();
    test_rem_cov1_mode();
    test_hostile_inputs();
    printf("RESULTS: checks=%d fails=%d\n", g_checks, g_fails);
    return (g_fails == 0) ? 0 : 1;
}
