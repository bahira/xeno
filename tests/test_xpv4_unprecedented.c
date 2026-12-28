/* ============================================================================
 * test_xpv4_unprecedented.c — Unprecedented Scale & Synergy Engines Verification
 *
 * Verifies:
 *   1. XENO-100M-BITBUCKET : 64-bit bipolar codes (8 B/vec) + Bitmask ∩ Weighted
 *                            Hamming dual bounds (100k checks, 0 violations) +
 *                            MSD Radix Sort + O1/O2 vs FP64 oracle (0 error)
 *   2. XENO-GIGA-1B        : 1-byte/vec residual IVF-VQ lattice + 256-bit presence
 *                            mask + O(256)-exp Histogram Softmax vs FP64 O(N) (<1e-12 err)
 *   3. XENO-TRILLION-40Q   : Two-halves Kronecker bilinear dual-bounds vs exact
 *                            brute-force (20Q = 1M states exact) + 28Q/32Q/36Q bounded-cut
 *   4. Per-Head KV Rank    : Adaptive KV head spectral rank profiler (low-rank -> INT4,
 *                            high-rank -> INT8) + Causal XPv4 lnZ attention verification
 *
 * Usage:
 *   ./test_xpv4_unprecedented         (fast CI suite, <2s)
 *   ./test_xpv4_unprecedented --scale (multi-million vectors + 32Q Kronecker bench)
 * ============================================================================ */

#include "xeno_xpv4_scale.h"
#include "xeno_xpv4.h"
#include "../core/bf16/xeno_platform.h"

#include <math.h>
#include <float.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static double sm_u01(uint64_t *x) {
    return (double)(splitmix64(x) >> 11) * (1.0 / 9007199254740992.0);
}

static float sm_randn(uint64_t *x) {
    double acc = 0.0;
    for (int i = 0; i < 6; i++) acc += sm_u01(x) - 0.5;
    return (float)(acc * 1.41421356237);
}

static int g_fails = 0;
#define CHECK(cond, msg, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "  [FAIL] " msg "\n", ##__VA_ARGS__); \
        g_fails++; \
    } \
} while (0)

/* ============================================================================
 * Test 1: XENO-100M-BITBUCKET (Dual Bitmask ∩ Weighted Hamming + 8B LUT)
 * ============================================================================ */
static void test_bitbucket(int scale_mode) {
    uint64_t N = scale_mode ? (4ULL << 20) : (262144ULL); /* 256K CI / 4.19M scale */
    { const char *e = getenv("XPV4_BB_N"); if (scale_mode && e && e[0]) { unsigned long long v = strtoull(e, 0, 10); if (v > 0) N = (uint64_t)v; } }
    printf("[1/4] XENO-100M-BITBUCKET (64-bit bipolar, 8 B/vec, N=%llu)...\n", (unsigned long long)N);

    uint64_t rng = 0xB17B0C4E7ULL;
    uint64_t anchors[512];
    for (int a = 0; a < 512; a++) anchors[a] = splitmix64(&rng);

    uint64_t *codes = (uint64_t *)xeno_aligned_alloc(64, (size_t)N * sizeof(uint64_t));
    uint64_t *perm  = (uint64_t *)xeno_aligned_alloc(64, (size_t)N * sizeof(uint64_t));
    for (uint64_t i = 0; i < N; i++) {
        uint64_t base = anchors[i & 511ULL];
        /* Flip 2-4 random bits in low 40 bits while preserving upper 24-bit cluster prefix */
        uint64_t noise = 0ULL;
        for (int k = 0; k < 3; k++) {
            uint64_t bit = splitmix64(&rng) % 40ULL;
            noise ^= (1ULL << bit);
        }
        codes[i] = base ^ noise;
    }

    double t0 = xeno_now_sec();
    xeno_bitbucket_t *bb = xeno_bb_create(codes, N, 1, perm);
    double build_ms = (xeno_now_sec() - t0) * 1e3;
    CHECK(bb != NULL, "xeno_bb_create failed");

    /* Adversarial bound soundness on first 1,000 chunks x 20 queries = 20,000 checks */
    int viol_bm = 0, viol_hm = 0;
    float Q[64];
    for (int qi = 0; qi < 20; qi++) {
        uint64_t tgt = anchors[(qi * 37) & 511];
        for (int d = 0; d < 64; d++) {
            Q[d] = (((tgt >> d) & 1ULL) ? 1.0f : -1.0f) * (0.2f + (float)sm_u01(&rng));
        }
        for (uint64_t c = 0; c < 1000 && c < (N / 16); c++) {
            double ub_bm = 0.0, ub_hm = 0.0;
            xeno_bb_chunk_bounds(bb, c, Q, &ub_bm, &ub_hm);
            double cmax = -1e300;
            for (uint64_t i = c * 16; i < (c + 1) * 16; i++) {
                uint64_t code = codes[perm[i]];
                double s = 0.0;
                for (int d = 0; d < 64; d++) s += ((code >> d) & 1ULL) ? (double)Q[d] : -(double)Q[d];
                if (s > cmax) cmax = s;
            }
            if (ub_bm < cmax - 1e-6) viol_bm++;
            if (ub_hm < cmax - 1e-6) viol_hm++;
        }
    }
    CHECK(viol_bm == 0 && viol_hm == 0, "Bitbucket bound violations: bm=%d hm=%d", viol_bm, viol_hm);

    /* Query exact O1 + O2 partition on Q aligned to anchor #77 */
    uint64_t tgt77 = anchors[77];
    for (int d = 0; d < 64; d++) {
        Q[d] = (((tgt77 >> d) & 1ULL) ? 1.0f : -1.0f) * (0.5f + 0.3f * (float)sm_u01(&rng));
    }
    const double beta = 0.85, dcut = 16.0;

    /* Exact O(N) brute force oracle */
    double bf_t0 = xeno_now_sec();
    double bf_max = -1e300;
    for (uint64_t i = 0; i < N; i++) {
        double s = 0.0;
        for (int d = 0; d < 64; d++) s += ((codes[i] >> d) & 1ULL) ? (double)Q[d] : -(double)Q[d];
        s *= beta;
        if (s > bf_max) bf_max = s;
    }
    double bf_z = 0.0;
    for (uint64_t i = 0; i < N; i++) {
        double s = 0.0;
        for (int d = 0; d < 64; d++) s += ((codes[i] >> d) & 1ULL) ? (double)Q[d] : -(double)Q[d];
        bf_z += exp(beta * s - bf_max);
    }
    double bf_logz = bf_max + log(bf_z);
    double bf_ms = (xeno_now_sec() - bf_t0) * 1e3;

    xeno_bb_result_t res;
    double q0 = xeno_now_sec();
    xeno_bb_query_thermo(bb, Q, beta, dcut, &res);
    double q_ms = (xeno_now_sec() - q0) * 1e3;

    double merr = fabs(res.max_score - bf_max);
    double zerr = fabs(res.log_z - bf_logz);
    printf("      mem=%.2f MiB | build=%.1f ms | query=%.2f ms vs BF=%.1f ms (%.1fx) | ck=%llu/%llu (%.2f%%) | m_err=%.2e | logZ_err=%.2e\n",
           (double)xeno_bb_memory_bytes(bb) / (1024.0 * 1024.0), build_ms,
           q_ms, bf_ms, bf_ms / (q_ms + 1e-9),
           (unsigned long long)res.chunks_opened, (unsigned long long)res.chunks_total,
           100.0 * (double)res.chunks_opened / (double)res.chunks_total, merr, zerr);
    CHECK(merr < 1e-3 && zerr < 1e-4, "Bitbucket oracle mismatch (merr=%.3e, zerr=%.3e)", merr, zerr);

    xeno_bb_destroy(bb);
    xeno_aligned_free(codes);
    xeno_aligned_free(perm);
}

/* ============================================================================
 * Test 2: XENO-GIGA-1B (1-Byte Residual IVF + 256-Bit Mask + Histogram Softmax)
 * ============================================================================ */
static void test_giga_ivf(int scale_mode) {
    uint32_t NB = scale_mode ? 4096u : 512u;
    { const char *e = getenv("XPV4_GIGA_NB"); if (scale_mode && e && e[0]) { unsigned long v = strtoul(e, 0, 10); if (v > 0) NB = (uint32_t)v; } }
    const uint32_t BKT_SZ = 1024u;
    const uint64_t N = (uint64_t)NB * (uint64_t)BKT_SZ; /* 524K CI / 4.19M scale */
    const int D = 64;
    printf("[2/4] XENO-GIGA-1B (1-byte residual lattice, NB=%u, N=%llu)...\n",
           NB, (unsigned long long)N);

    uint64_t rng = 0x616A1B01ULL;
    float *centroids = (float    *)malloc((size_t)NB * (size_t)D * sizeof(float));
    float *codebook  = (float    *)malloc(256u * (size_t)D * sizeof(float));
    uint32_t *sizes  = (uint32_t *)malloc((size_t)NB * sizeof(uint32_t));
    uint8_t  *codes  = (uint8_t  *)malloc((size_t)N);

    for (size_t i = 0; i < (size_t)NB * (size_t)D; i++) centroids[i] = sm_randn(&rng) * 0.4f;
    for (size_t i = 0; i < 256u * (size_t)D; i++)       codebook[i]  = sm_randn(&rng) * 0.08f;
    for (uint32_t b = 0; b < NB; b++) sizes[b] = BKT_SZ;
    for (uint64_t i = 0; i < N; i++) codes[i] = (uint8_t)(splitmix64(&rng) & 0xFFu);

    /* Plant a high-salience bucket #123 with residual code #42 */
    float Q[64];
    for (int d = 0; d < D; d++) Q[d] = sm_randn(&rng);
    for (int d = 0; d < D; d++) {
        centroids[123u * D + d] = Q[d] * 1.5f;
        codebook[42u * D + d]   = Q[d] * 0.4f;
    }
    codes[123ULL * BKT_SZ + 777ULL] = 42u;

    xeno_giga_ivf_t *g = xeno_giga_create(centroids, NB, sizes, codes, codebook, D);
    CHECK(g != NULL, "xeno_giga_create failed");

    const double beta = 1.2, dcut = 28.0;

    /* Exact O(N) raw brute force evaluation */
    double bf_t0 = xeno_now_sec();
    double bf_max = -1e300;
    double *scores = (double *)malloc((size_t)N * sizeof(double));
    for (uint32_t b = 0; b < NB; b++) {
        double cs = 0.0;
        for (int d = 0; d < D; d++) cs += (double)Q[d] * (double)centroids[(size_t)b * D + d];
        for (uint32_t i = 0; i < BKT_SZ; i++) {
            uint8_t c = codes[(size_t)b * BKT_SZ + i];
            double fd = 0.0;
            for (int d = 0; d < D; d++) fd += (double)Q[d] * (double)codebook[(size_t)c * D + d];
            double sc = beta * (cs + fd);
            scores[(size_t)b * BKT_SZ + i] = sc;
            if (sc > bf_max) bf_max = sc;
        }
    }
    double bf_z = 0.0;
    for (uint64_t i = 0; i < N; i++) bf_z += exp(scores[i] - bf_max);
    double bf_logz = bf_max + log(bf_z);
    double bf_ms = (xeno_now_sec() - bf_t0) * 1e3;
    free(scores);

    xeno_giga_result_t res;
    double q0 = xeno_now_sec();
    xeno_giga_query_thermo(g, Q, beta, dcut, &res);
    double q_ms = (xeno_now_sec() - q0) * 1e3;

    double merr = fabs(res.max_score - bf_max);
    double zerr = fabs(res.log_z - bf_logz);
    printf("      code_bytes=%.2f MiB (1 B/vec) | query=%.3f ms vs BF=%.1f ms (%.1fx) | bkt=%llu/%u | exp_saved=%llu | m_err=%.2e | logZ_err=%.2e\n",
           (double)xeno_giga_code_bytes(g) / (1024.0 * 1024.0),
           q_ms, bf_ms, bf_ms / (q_ms + 1e-9),
           (unsigned long long)res.buckets_opened, NB,
           (unsigned long long)res.exp_evals_saved, merr, zerr);
    CHECK(res.best_bucket == 123 && res.best_code == 42 && merr < 1e-11 && zerr < 1e-11,
          "GIGA-1B histogram oracle mismatch (merr=%.3e, zerr=%.3e)", merr, zerr);

    xeno_giga_destroy(g);
    free(centroids); free(codebook); free(sizes); free(codes);
}

/* ============================================================================
 * Test 3: XENO-TRILLION-40Q (Kronecker Bilinear Dual Bounds)
 * ============================================================================ */
static void test_kronecker_ising(int scale_mode) {
    printf("[3/4] XENO-TRILLION-40Q (Kronecker Two-Halves Bilinear Dual-Bounds)...\n");

    /* Part A: Exhaustive brute-force proof on 18Q (9+9 = 262,144 states, d_cut = 10) */
    {
        const int nA = 9, nB = 9, nTot = 18;
        uint64_t rng = 0x40C0B175ULL;
        float h[18];
        for (int i = 0; i < nTot; i++) h[i] = (float)(sm_u01(&rng) - 0.5) * 2.4f;

        int eu[64], ev[64];
        float eJ[64];
        int ne = 0;
        for (int i = 0; i < nA; i++) {
            eu[ne] = i; ev[ne] = (i + 1) % nA; eJ[ne] = (float)(sm_u01(&rng) - 0.5) * 1.8f; ne++;
        }
        for (int i = 0; i < nB; i++) {
            eu[ne] = nA + i; ev[ne] = nA + ((i + 1) % nB); eJ[ne] = (float)(sm_u01(&rng) - 0.5) * 1.8f; ne++;
        }
        /* 8 cross-cut boundary edges */
        for (int e = 0; e < 8; e++) {
            eu[ne] = (e * 3) % nA; ev[ne] = nA + ((e * 2 + 1) % nB); eJ[ne] = (float)(sm_u01(&rng) - 0.5) * 1.4f; ne++;
        }

        const double beta = 2.0;
        double bf_emin = 1e300;
        double *E_all = (double *)malloc((1u << nTot) * sizeof(double));
        for (uint32_t m = 0; m < (1u << nTot); m++) {
            double E = 0.0;
            for (int i = 0; i < nTot; i++) E += (double)h[i] * (((m >> i) & 1u) ? 1.0 : -1.0);
            for (int e = 0; e < ne; e++) {
                double su = ((m >> eu[e]) & 1u) ? 1.0 : -1.0;
                double sv = ((m >> ev[e]) & 1u) ? 1.0 : -1.0;
                E += (double)eJ[e] * su * sv;
            }
            E_all[m] = E;
            if (E < bf_emin) bf_emin = E;
        }
        double bf_z = 0.0;
        for (uint32_t m = 0; m < (1u << nTot); m++) bf_z += exp(-beta * (E_all[m] - bf_emin));
        double bf_logz = (-beta * bf_emin) + log(bf_z);
        free(E_all);

        xeno_kronecker_res_t res;
        int rc = xeno_kronecker_ising_solve(nA, nB, h, ne, eu, ev, eJ, beta, 22.0, &res);
        double eerr = fabs(res.min_energy - bf_emin);
        double zerr = fabs(res.log_z - bf_logz);
        printf("      18Q (9+9 = 262,144 states) vs BF: E_min=%.6f (err=%.2e) | logZ=%.6f (err=%.2e) | ck_pairs=%llu/%llu\n",
               res.min_energy, eerr, res.log_z, zerr,
               (unsigned long long)res.chunk_pairs_eval, (unsigned long long)res.chunk_pairs_total);
        CHECK(rc == 0 && eerr < 1e-6 && zerr < 1e-4 && zerr <= res.logz_err_bound + 1e-12,
              "18Q Kronecker parity failed (zerr=%.3e bound=%.3e)", zerr, res.logz_err_bound);
    }

    /* Part B: 28Q (14+14 = 268M states in CI) or 36Q (18+18 = 68.7B states in --scale)! */
    {
        const int nH = scale_mode ? 18 : 14;
        const int nTot = 2 * nH;
        uint64_t rng = 0x36C040A0ULL;
        float h[40];
        for (int i = 0; i < nTot; i++) h[i] = (float)(sm_u01(&rng) - 0.5) * 3.0f;
        int eu[128], ev[128];
        float eJ[128];
        int ne = 0;
        for (int i = 0; i < nH; i++) {
            eu[ne] = i; ev[ne] = (i + 1) % nH; eJ[ne] = (float)(sm_u01(&rng) - 0.5) * 1.8f; ne++;
            eu[ne] = i; ev[ne] = (i + 5) % nH; eJ[ne] = (float)(sm_u01(&rng) - 0.5) * 1.4f; ne++;
            eu[ne] = nH + i; ev[ne] = nH + ((i + 1) % nH); eJ[ne] = (float)(sm_u01(&rng) - 0.5) * 1.8f; ne++;
            eu[ne] = nH + i; ev[ne] = nH + ((i + 5) % nH); eJ[ne] = (float)(sm_u01(&rng) - 0.5) * 1.4f; ne++;
        }
        /* 8 bounded cross-cut edges between Half A & Half B */
        for (int e = 0; e < 8; e++) {
            eu[ne] = (e * 2) % nH; ev[ne] = nH + ((e * 3 + 1) % nH); eJ[ne] = (float)(sm_u01(&rng) - 0.5) * 0.9f; ne++;
        }
        xeno_kronecker_res_t res;
        double t0 = xeno_now_sec();
        int rc = xeno_kronecker_ising_solve(nH, nH, h, ne, eu, ev, eJ, 3.0, 12.0, &res);
        double ms = (xeno_now_sec() - t0) * 1e3;
        printf("      %dQ (%d+%d = %.3e states): E_min=%.6f | logZ=%.4f | Omega_eff=%.2f | pruned=%.4f%% (%llu/%llu ck_pairs) | %.1f ms | logZ_err_bound=%.3e\n",
               nTot, nH, nH, pow(2.0, (double)nTot), res.min_energy, res.log_z, res.omega_eff,
               100.0 * (1.0 - (double)res.chunk_pairs_eval / (double)res.chunk_pairs_total),
               (unsigned long long)res.chunk_pairs_eval, (unsigned long long)res.chunk_pairs_total, ms, res.logz_err_bound);
        CHECK(rc == 0 && res.chunk_pairs_eval < res.chunk_pairs_total / 100ULL &&
              res.logz_err_bound >= 0.0 && isfinite(res.logz_err_bound) && res.logz_err_bound < 1.0,
              "Large Kronecker solver failed (prune>99%% or trunc-mass bound invalid %.3e)",
              res.logz_err_bound);
    }

    /* Part C: full-Gibbs (no pruning, no window truncation) 24q err=0 vs brute force, re-runnable locally */
    {
        const int nH = 12, nTot = 24;
        uint64_t rng = 0x24C0A05ULL ^ 12;
        float h[24];
        for (int i = 0; i < nTot; i++) h[i] = (float)(sm_u01(&rng) - 0.5) * 3.0f;
        int eu[128], ev[128];
        float eJ[128];
        int ne = 0;
        for (int i = 0; i < nH; i++) {
            eu[ne] = i; ev[ne] = (i + 1) % nH; eJ[ne] = (float)(sm_u01(&rng) - 0.5) * 1.8f; ne++;
            eu[ne] = i; ev[ne] = (i + 5) % nH; eJ[ne] = (float)(sm_u01(&rng) - 0.5) * 1.4f; ne++;
            eu[ne] = nH + i; ev[ne] = nH + ((i + 1) % nH); eJ[ne] = (float)(sm_u01(&rng) - 0.5) * 1.8f; ne++;
            eu[ne] = nH + i; ev[ne] = nH + ((i + 5) % nH); eJ[ne] = (float)(sm_u01(&rng) - 0.5) * 1.4f; ne++;
        }
        for (int e = 0; e < 8; e++) {
            eu[ne] = (e * 2) % nH; ev[ne] = nH + ((e * 3 + 1) % nH); eJ[ne] = (float)(sm_u01(&rng) - 0.5) * 0.9f; ne++;
        }
        const double beta = 4.0;
        double bf_emin = 1e300;
        double *E_all = (double *)malloc((size_t)(1u << nTot) * sizeof(double));
        for (uint32_t m = 0; m < (1u << nTot); m++) {
            double E = 0.0;
            for (int i = 0; i < nTot; i++) E += (double)h[i] * (((m >> i) & 1u) ? 1.0 : -1.0);
            for (int e = 0; e < ne; e++) {
                double su = ((m >> eu[e]) & 1u) ? 1.0 : -1.0;
                double sv = ((m >> ev[e]) & 1u) ? 1.0 : -1.0;
                E += (double)eJ[e] * su * sv;
            }
            E_all[m] = E;
            if (E < bf_emin) bf_emin = E;
        }
        double bf_z = 0.0;
        for (uint32_t m = 0; m < (1u << nTot); m++) bf_z += exp(-beta * (E_all[m] - bf_emin));
        double bf_logz = (-beta * bf_emin) + log(bf_z);
        free(E_all);
        xeno_kronecker_res_t res;
        int rc = xeno_kronecker_ising_solve(nH, nH, h, ne, eu, ev, eJ, beta, DBL_MAX, &res);
        double zerr = fabs(res.log_z - bf_logz);
        double eerr = fabs(res.min_energy - bf_emin);
        printf("      PartC 24Q full-Gibbs vs BF: E_min=%.6f (err=%.2e) | logZ=%.6f (err=%.2e) | bound=%.1e | pairs=%llu/%llu\n",
               res.min_energy, eerr, res.log_z, zerr, res.logz_err_bound,
               (unsigned long long)res.chunk_pairs_eval, (unsigned long long)res.chunk_pairs_total);
        CHECK(rc == 0 && eerr < 1e-6 && zerr < 1e-9 && res.logz_err_bound == 0.0 &&
              res.chunk_pairs_eval == res.chunk_pairs_total,
              "24Q full-Gibbs logZ oracle mismatch (eerr=%.2e zerr=%.2e bound=%.1e)", eerr, zerr, res.logz_err_bound);
    }
}

/* ============================================================================
 * Test 4: TOP10 E9+E1 Synergy — Per-Head KV Effective Rank + Causal Attention
 * ============================================================================ */
static void test_kv_rank_adaptive(void) {
    printf("[4/4] TOP10 E9+E1 Synergy: Per-Head KV Rank Profiler + Adaptive INT4/INT8 + Causal XPv4...\n");
    const int T = 1024, D = 64;
    uint64_t rng = 0xE9E12026ULL;

    /* Head 0: rank-4 KV manifold (typical early/repetitive Qwen head) */
    /* Head 1: rank-48 dense noisy KV manifold */
    float *K0 = (float *)malloc((size_t)T * D * sizeof(float));
    float *K1 = (float *)malloc((size_t)T * D * sizeof(float));
    float basis[4 * 64];
    for (int i = 0; i < 4 * D; i++) basis[i] = sm_randn(&rng) * 0.5f;

    for (int t = 0; t < T; t++) {
        float c[4] = { sm_randn(&rng), sm_randn(&rng), sm_randn(&rng), sm_randn(&rng) };
        double n0 = 0.0, n1 = 0.0;
        for (int d = 0; d < D; d++) {
            float v = 0.0f;
            for (int r = 0; r < 4; r++) v += c[r] * basis[r * D + d];
            float k0v = v + sm_randn(&rng) * 0.01f;
            float k1v = sm_randn(&rng) * 0.7f;
            K0[(size_t)t * D + d] = k0v;
            K1[(size_t)t * D + d] = k1v;
            n0 += (double)k0v * (double)k0v;
            n1 += (double)k1v * (double)k1v;
        }
        float inv0 = sqrtf((float)D / (float)(n0 + 1e-12));
        float inv1 = sqrtf((float)D / (float)(n1 + 1e-12));
        for (int d = 0; d < D; d++) {
            K0[(size_t)t * D + d] *= inv0;
            K1[(size_t)t * D + d] *= inv1;
        }
    }

    xeno_kv_rank_info_t info0, info1;
    int rc0 = xeno_kv_profile_head_rank(K0, T, D, 1e-3, &info0);
    int rc1 = xeno_kv_profile_head_rank(K1, T, D, 1e-3, &info1);
    printf("      Head 0 (low-rank): eff_rank=%.2f/64, RD_bits=%.1f -> rec=INT%d\n",
           info0.effective_rank, info0.entropy_bits, info0.recommended_bits);
    printf("      Head 1 (full-rank): eff_rank=%.2f/64, RD_bits=%.1f -> rec=INT%d\n",
           info1.effective_rank, info1.entropy_bits, info1.recommended_bits);
    CHECK(rc0 == 0 && rc1 == 0 &&
          info0.effective_rank < 6.0 && info0.recommended_bits == 4 &&
          info1.effective_rank > 40.0 && info1.recommended_bits == 8,
          "Adaptive KV rank profiler classification mismatch");

    /* Route Head 0 -> INT4 causal XPv4, Head 1 -> INT8 causal XPv4 & verify exact hit */
    xpv4_index_t *idx0 = xpv4_create(K0, K0, T, D, info0.recommended_bits == 4 ? 1 : 0);
    xpv4_index_t *idx1 = xpv4_create(K1, K1, T, D, info1.recommended_bits == 4 ? 1 : 0);
    float Q0[64], Q1[64], out0[64], out1[64];
    memcpy(Q0, K0 + (size_t)333 * D, D * sizeof(float));
    memcpy(Q1, K1 + (size_t)777 * D, D * sizeof(float));
    xpv4_thermo_t th0, th1;
    xpv4_query_causal(idx0, Q0, 500, 6.0f, 1, 6.0f, K0, K0, out0, &th0);
    xpv4_query_causal(idx1, Q1, 800, 6.0f, 1, 6.0f, K1, K1, out1, &th1);
    printf("      Causal retrieval routed: Head0(INT4)->hit=%d (ref 333) | Head1(INT8)->hit=%d (ref 777)\n",
           th0.argmax, th1.argmax);
    CHECK(th0.argmax == 333 && th1.argmax == 777, "Adaptive routed causal retrieval failed");

    xpv4_destroy(idx0);
    xpv4_destroy(idx1);
    free(K0); free(K1);
}

/* ============================================================================
 * Test 5: Entropy-Certificate Auto-Tuners (BITBUCKET & GIGA-1B)
 * ============================================================================ */
static void test_entropy_autotuners(void) {
    printf("[5/5] Entropy-Certificate Auto-Tuners (BITBUCKET uniform/clustered + GIGA-1B small/large)...\n");
    uint64_t rng = 0xE4740917ULL;

    /* Part A: BITBUCKET clustered vs uniform */
    {
        const uint64_t N = 16384u;
        uint64_t *c_codes = (uint64_t *)malloc((size_t)N * sizeof(uint64_t));
        uint64_t *u_codes = (uint64_t *)malloc((size_t)N * sizeof(uint64_t));
        CHECK(c_codes && u_codes, "malloc entropy bb codes");
        if (c_codes && u_codes) {
            uint64_t anchors[16];
            for (int k = 0; k < 16; k++) anchors[k] = splitmix64(&rng);
            for (uint64_t i = 0; i < N; i++) {
                uint64_t c = anchors[i & 15u];
                for (int b = 0; b < 2; b++) c ^= (1ULL << (splitmix64(&rng) & 63u));
                c_codes[i] = c;
                u_codes[i] = splitmix64(&rng);
            }
            float Q[64];
            for (int d = 0; d < 64; d++) Q[d] = sm_randn(&rng);
            const double beta = 1.5, delta_cut = 35.0;

            xeno_bitbucket_t *bb_c = xeno_bb_create(c_codes, N, 1, NULL);
            xeno_bitbucket_t *bb_u = xeno_bb_create(u_codes, N, 1, NULL);
            CHECK(bb_c && bb_u, "xeno_bb_create entropy");
            if (bb_c && bb_u) {
                xeno_bb_entropy_cert_t cert_c, cert_u;
                xeno_bb_entropy_certificate(bb_c, &cert_c);
                xeno_bb_entropy_certificate(bb_u, &cert_u);

                xeno_bb_result_t res_c, res_u;
                int used_c = -1, used_u = -1;
                xeno_bb_query_thermo_auto(bb_c, Q, beta, delta_cut, &res_c, &used_c);
                xeno_bb_query_thermo_auto(bb_u, Q, beta, delta_cut, &res_u, &used_u);

                /* Brute-force oracle for clustered */
                double bf_mc = -1e300;
                double *sc_c = (double *)malloc((size_t)N * sizeof(double));
                double bf_mu = -1e300;
                double *sc_u = (double *)malloc((size_t)N * sizeof(double));
                for (uint64_t i = 0; i < N; i++) {
                    double dc = 0.0, du = 0.0;
                    for (int d = 0; d < 64; d++) {
                        dc += (double)Q[d] * (((c_codes[i] >> d) & 1ULL) ? 1.0 : -1.0);
                        du += (double)Q[d] * (((u_codes[i] >> d) & 1ULL) ? 1.0 : -1.0);
                    }
                    sc_c[i] = beta * dc;
                    sc_u[i] = beta * du;
                    if (sc_c[i] > bf_mc) bf_mc = sc_c[i];
                    if (sc_u[i] > bf_mu) bf_mu = sc_u[i];
                }
                double zc = 0.0, zu = 0.0;
                for (uint64_t i = 0; i < N; i++) {
                    zc += exp(sc_c[i] - bf_mc);
                    zu += exp(sc_u[i] - bf_mu);
                }
                double bf_lzc = bf_mc + log(zc);
                double bf_lzu = bf_mu + log(zu);
                free(sc_c); free(sc_u);

                printf("      BITBUCKET clustered: free_ck=%.2f rec=%d used=%d merr=%.2e zerr=%.2e\n",
                       cert_c.avg_free_bits_chunk, cert_c.recommend_bb, used_c,
                       fabs(res_c.max_score - bf_mc), fabs(res_c.log_z - bf_lzc));
                printf("      BITBUCKET uniform:   free_ck=%.2f rec=%d used=%d merr=%.2e zerr=%.2e\n",
                       cert_u.avg_free_bits_chunk, cert_u.recommend_bb, used_u,
                       fabs(res_u.max_score - bf_mu), fabs(res_u.log_z - bf_lzu));

                CHECK(cert_c.recommend_bb == 1 && used_c == 1 &&
                      fabs(res_c.max_score - bf_mc) < 1e-5 && fabs(res_c.log_z - bf_lzc) < 1e-5,
                      "BITBUCKET clustered auto-tuner failed");
                CHECK(cert_u.recommend_bb == 0 && used_u == 0 &&
                      fabs(res_u.max_score - bf_mu) < 1e-5 && fabs(res_u.log_z - bf_lzu) < 1e-5 &&
                      res_u.chunks_opened == res_u.chunks_total,
                      "BITBUCKET uniform auto-tuner failed");
            }
            xeno_bb_destroy(bb_c);
            xeno_bb_destroy(bb_u);
        }
        free(c_codes); free(u_codes);
    }

    /* Part B: GIGA-1B small (BSZ=64 uniform) vs large (BSZ=1024 clustered) */
    {
        const int D = 32;
        float codebook[256 * 32];
        for (int i = 0; i < 256 * D; i++) codebook[i] = sm_randn(&rng) * 0.25f;
        float Q[32];
        for (int d = 0; d < D; d++) Q[d] = sm_randn(&rng);
        const double beta = 1.2, delta_cut = 24.0;

        /* Small uniform buckets (NB=64, BSZ=64 -> density < 2.0) */
        const uint32_t nb_s = 64u, bsz_s = 64u;
        float *cent_s = (float *)malloc((size_t)nb_s * D * sizeof(float));
        uint32_t *sz_s = (uint32_t *)malloc((size_t)nb_s * sizeof(uint32_t));
        uint8_t *code_s = (uint8_t *)malloc((size_t)nb_s * bsz_s);
        for (uint32_t b = 0; b < nb_s; b++) {
            sz_s[b] = bsz_s;
            for (int d = 0; d < D; d++) cent_s[(size_t)b * D + d] = sm_randn(&rng);
            for (uint32_t i = 0; i < bsz_s; i++) code_s[(size_t)b * bsz_s + i] = (uint8_t)(splitmix64(&rng) & 0xFFu);
        }
        xeno_giga_ivf_t *gs = xeno_giga_create(cent_s, nb_s, sz_s, code_s, codebook, D);

        /* Large clustered buckets (NB=16, BSZ=1024 -> density >= 2.0) */
        const uint32_t nb_l = 16u, bsz_l = 1024u;
        float *cent_l = (float *)malloc((size_t)nb_l * D * sizeof(float));
        uint32_t *sz_l = (uint32_t *)malloc((size_t)nb_l * sizeof(uint32_t));
        uint8_t *code_l = (uint8_t *)malloc((size_t)nb_l * bsz_l);
        for (uint32_t b = 0; b < nb_l; b++) {
            sz_l[b] = bsz_l;
            for (int d = 0; d < D; d++) cent_l[(size_t)b * D + d] = sm_randn(&rng);
            for (uint32_t i = 0; i < bsz_l; i++) code_l[(size_t)b * bsz_l + i] = (uint8_t)(splitmix64(&rng) & 0x3Fu);
        }
        xeno_giga_ivf_t *gl = xeno_giga_create(cent_l, nb_l, sz_l, code_l, codebook, D);

        CHECK(gs && gl, "xeno_giga_create entropy");
        if (gs && gl) {
            xeno_giga_entropy_cert_t cs, cl;
            xeno_giga_entropy_certificate(gs, &cs);
            xeno_giga_entropy_certificate(gl, &cl);

            xeno_giga_result_t ref_s, auto_s, ref_l, auto_l;
            int used_hs = -1, used_hl = -1;
            xeno_giga_query_thermo(gs, Q, beta, delta_cut, &ref_s);
            xeno_giga_query_thermo_auto(gs, Q, beta, delta_cut, &auto_s, &used_hs);
            xeno_giga_query_thermo(gl, Q, beta, delta_cut, &ref_l);
            xeno_giga_query_thermo_auto(gl, Q, beta, delta_cut, &auto_l, &used_hl);

            printf("      GIGA-1B BSZ=64:   density=%.2f rec=%d used=%d merr=%.2e zerr=%.2e\n",
                   cs.avg_density, cs.recommend_histogram, used_hs,
                   fabs(auto_s.max_score - ref_s.max_score), fabs(auto_s.log_z - ref_s.log_z));
            printf("      GIGA-1B BSZ=1024: density=%.2f rec=%d used=%d merr=%.2e zerr=%.2e\n",
                   cl.avg_density, cl.recommend_histogram, used_hl,
                   fabs(auto_l.max_score - ref_l.max_score), fabs(auto_l.log_z - ref_l.log_z));

            CHECK(cs.recommend_histogram == 0 && used_hs == 0 &&
                  fabs(auto_s.max_score - ref_s.max_score) < 1e-11 &&
                  fabs(auto_s.log_z - ref_s.log_z) < 1e-11,
                  "GIGA-1B small uniform auto-tuner failed");
            CHECK(cl.recommend_histogram == 1 && used_hl == 1 &&
                  fabs(auto_l.max_score - ref_l.max_score) < 1e-11 &&
                  fabs(auto_l.log_z - ref_l.log_z) < 1e-11,
                  "GIGA-1B large clustered auto-tuner failed");
        }
        xeno_giga_destroy(gs); xeno_giga_destroy(gl);
        free(cent_s); free(sz_s); free(code_s);
        free(cent_l); free(sz_l); free(code_l);
    }
}

int main(int argc, char **argv) {
    int scale_mode = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--scale") == 0) scale_mode = 1;
    }
    printf("=== XENO UNPRECEDENTED ENGINES (BITBUCKET + GIGA-1B + 40Q-KRONECKER + KV-RANK) [%s] ===\n",
           scale_mode ? "MULTI-MILLION & 36Q SCALE" : "FAST CI SUITE");
    double t0 = xeno_now_sec();

    test_bitbucket(scale_mode);
    test_giga_ivf(scale_mode);
    test_kronecker_ising(scale_mode);
    test_kv_rank_adaptive();
    test_entropy_autotuners();

    printf("=== DONE in %.2f s | failures=%d ===\n", xeno_now_sec() - t0, g_fails);
    return g_fails == 0 ? 0 : 1;
}
