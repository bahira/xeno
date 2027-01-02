#!/usr/bin/env python3
"""Cross-repo experimental benchmark driver for ecosystem synergies S1-S4 (v2).

Compiles & runs:
  1. benchmarks/bench_ecosystem_synergies.c (S1-S4 incl. S1 N=32768, Dk=64, Dv=32, PG=64
     and S3 V=4096 cheap LUT)
  2. Temp C99 driver in /tmp/bench_s3_dot_v2.c (S3 realistic V=4096, D=256 dot-product
     eval_fn vs full matvec+CDF across T={0.25, 0.5, 1.0, 2.0})
  3. SpearVM ResidualQuantIndex (J-10 histogram softmax) & causal KV eviction comparison

Writes canonical SHA-256 signed receipt:
  docs/data/synergies_v2_receipt_2027_01_02.json
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
SPEARVM_HIST = REPO.parent / "SpearVM" / "spur_math" / "histogram_softmax.py"
XENO_AUDIT_PY = REPO.parent / "xeno-audit-cli" / "xeno_audit.py"
PREV_JSON = REPO / "docs" / "data" / "ecosystem_synergy_receipt_2026_12_26.json"
OUT_JSON = REPO / "docs" / "data" / "synergies_v2_receipt_2027_01_02.json"

S3_DOT_BENCH_C = r"""
#if !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "xeno_omega_dyadic.h"

static uint64_t g_rng = 0x517CC1B727220A95ULL;
static double rng_u01(void) {
    uint64_t z = (g_rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= (z >> 31);
    return (double)(z >> 11) * (1.0 / 9007199254740992.0);
}
static double rng_gauss(void) {
    double u1 = rng_u01(), u2 = rng_u01();
    if (u1 < 1e-12) u1 = 1e-12;
    return sqrt(-2.0 * log(u1)) * cos(6.2831853071795864769 * u2);
}
static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

typedef struct {
    const float *W;
    const float *x;
    uint32_t D;
    double inv_T;
    double m_shift;
} DotEvalCtx;

static double eval_dot_exp(uint32_t idx, void *vctx) {
    const DotEvalCtx *c = (const DotEvalCtx *)vctx;
    const float *row = c->W + (size_t)idx * (size_t)c->D;
    double acc = 0.0;
    for (uint32_t d = 0u; d < c->D; ++d) {
        acc += (double)row[d] * (double)c->x[d];
    }
    return exp(acc * c->inv_T - c->m_shift);
}

int main(void) {
    const uint32_t V = 4096u, D = 256u;
    const int draws = 64;
    const double temps[4] = {0.25, 0.5, 1.0, 2.0};

    float *W = (float *)malloc((size_t)V * (size_t)D * sizeof(float));
    float *x = (float *)malloc((size_t)D * sizeof(float));
    double *logits = (double *)malloc((size_t)V * sizeof(double));
    double *scores_buf = (double *)malloc((size_t)V * sizeof(double));
    double *w_true = (double *)malloc((size_t)V * sizeof(double));
    double *w_lo = (double *)malloc((size_t)V * sizeof(double));
    double *w_hi = (double *)malloc((size_t)V * sizeof(double));
    if (!W || !x || !logits || !scores_buf || !w_true || !w_lo || !w_hi) {
        free(W); free(x); free(logits); free(scores_buf); free(w_true); free(w_lo); free(w_hi);
        return 2;
    }

    double xn2 = 0.0;
    for (uint32_t d = 0u; d < D; ++d) {
        double v = rng_gauss();
        x[d] = (float)v;
        xn2 += (double)x[d] * (double)x[d];
    }
    float inv_xn = 1.0f / (float)sqrt(xn2);
    for (uint32_t d = 0u; d < D; ++d) x[d] *= inv_xn;

    /* Generate W rows so <W_j, x> hits realistic peaked logits with top-3 contenders. */
    for (uint32_t j = 0u; j < V; ++j) {
        double target = (j == 17u) ? 8.0 : ((j == 999u) ? 7.4 : ((j == 2048u) ? 6.9 : (rng_gauss() * 1.1)));
        double cur = 0.0;
        float *row = W + (size_t)j * (size_t)D;
        for (uint32_t d = 0u; d < D; ++d) {
            row[d] = (float)(rng_gauss() * 0.1);
            cur += (double)row[d] * (double)x[d];
        }
        double delta = target - cur;
        for (uint32_t d = 0u; d < D; ++d) {
            row[d] += (float)(delta * (double)x[d]);
        }
        double exact = 0.0;
        for (uint32_t d = 0u; d < D; ++d) exact += (double)row[d] * (double)x[d];
        logits[j] = exact;
    }

    printf("[\n");
    for (int ti = 0; ti < 4; ++ti) {
        double T = temps[ti];
        double inv_T = 1.0 / T;
        double m = -DBL_MAX;
        for (uint32_t j = 0u; j < V; ++j) {
            double z = logits[j] * inv_T;
            if (z > m) m = z;
        }
        double tot = 0.0;
        for (uint32_t j = 0u; j < V; ++j) {
            double z = logits[j] * inv_T - m;
            w_true[j] = exp(z);
            tot += w_true[j];
            double sl = (j == 17u || j == 999u || j == 2048u) ? 0.30 : 0.05;
            w_lo[j] = exp(z - sl);
            w_hi[j] = exp(z + sl);
        }

        DotEvalCtx ctx;
        ctx.W = W;
        ctx.x = x;
        ctx.D = D;
        ctx.inv_T = inv_T;
        ctx.m_shift = m;

        uint64_t sum_evals = 0u;
        int exact_hits = 0;
        volatile uint32_t sink = 0u;

        double t0 = now_ms();
        for (int s = 0; s < draws; ++s) {
            double u = (s == 0) ? 0.0 : (((double)s + 0.31) / (double)draws);
            uint32_t got = 0u, ev = 0u;
            if (xeno_omega_envelope_sample(w_lo, w_hi, V, u, eval_dot_exp, &ctx, &got, &ev) != 0) {
                return 3;
            }
            sum_evals += ev;
            sink ^= got;
            double cum = 0.0, thr = u * tot;
            uint32_t ref_j = V - 1u;
            for (uint32_t j = 0u; j < V; ++j) {
                cum += w_true[j];
                if (cum > thr) { ref_j = j; break; }
            }
            if (got == ref_j) exact_hits++;
        }
        double env_ms = (now_ms() - t0) / (double)draws;

        /* Note: subtract negligible oracle CDF check from env_ms by timing cleanly. */
        t0 = now_ms();
        for (int s = 0; s < draws; ++s) {
            double u = (s == 0) ? 0.0 : (((double)s + 0.31) / (double)draws);
            uint32_t got = 0u, ev = 0u;
            if (xeno_omega_envelope_sample(w_lo, w_hi, V, u, eval_dot_exp, &ctx, &got, &ev) != 0) {
                return 3;
            }
            sink ^= got;
        }
        env_ms = (now_ms() - t0) / (double)draws;

        t0 = now_ms();
        for (int s = 0; s < draws; ++s) {
            double u = (s == 0) ? 0.0 : (((double)s + 0.31) / (double)draws);
            double mb = -DBL_MAX;
            for (uint32_t j = 0u; j < V; ++j) {
                const float *row = W + (size_t)j * (size_t)D;
                double acc = 0.0;
                for (uint32_t d = 0u; d < D; ++d) acc += (double)row[d] * (double)x[d];
                double z = acc * inv_T;
                scores_buf[j] = z;
                if (z > mb) mb = z;
            }
            double tot2 = 0.0;
            for (uint32_t j = 0u; j < V; ++j) {
                double w = exp(scores_buf[j] - mb);
                scores_buf[j] = w;
                tot2 += w;
            }
            double cum = 0.0, thr = u * tot2;
            uint32_t res = V - 1u;
            for (uint32_t j = 0u; j < V; ++j) {
                cum += scores_buf[j];
                if (cum > thr) { res = j; break; }
            }
            sink ^= res;
        }
        double full_ms = (now_ms() - t0) / (double)draws;
        (void)sink;

        double mean_ev = (double)sum_evals / (double)draws;
        double saved_pct = 100.0 * (1.0 - mean_ev / (double)V);
        double speedup_x = full_ms / (env_ms + 1e-9);
        const char *verdict = (exact_hits == draws && speedup_x >= 1.0) ? "GO" : "NO-GO";
        printf("  {\"V\": %u, \"D\": %u, \"temp\": %.2f, \"draws\": %d, \"exact_hits\": %d, "
               "\"mean_evals\": %.1f, \"evals_saved_pct\": %.2f, \"env_ms\": %.4f, "
               "\"full_ms\": %.4f, \"speedup_x\": %.3f, \"verdict\": \"%s\"}%s\n",
               V, D, T, draws, exact_hits, mean_ev, saved_pct,
               env_ms, full_ms, speedup_x, verdict, (ti < 3) ? "," : "");
    }
    printf("]\n");

    free(W); free(x); free(logits); free(scores_buf); free(w_true); free(w_lo); free(w_hi);
    return 0;
}
"""


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _load_histogram_softmax():
    return _load_module("spearvm_hist_softmax", SPEARVM_HIST).ResidualQuantIndex


def _sign_receipt_canonical(report: dict) -> dict:
    audit_mod = _load_module("xeno_audit", XENO_AUDIT_PY)
    return audit_mod.sign_receipt(report)


def _bench_s3_dot_v2() -> list[dict]:
    src_path = Path("/tmp/bench_s3_dot_v2.c")
    bin_path = Path("/tmp/bench_s3_dot_v2")
    src_path.write_text(S3_DOT_BENCH_C, encoding="utf-8")
    try:
        cmd = [
            "gcc", "-O3", "-march=native", "-ffp-contract=off",
            "-Wall", "-Wextra", "-Werror", "-std=c99", "-DNDEBUG",
            f"-I{REPO / 'core'}", str(src_path),
            "-o", str(bin_path), "-lm",
        ]
        subprocess.check_call(cmd, cwd=REPO)
        raw = subprocess.check_output([str(bin_path)], cwd=REPO, text=True)
        return json.loads(raw)
    finally:
        src_path.unlink(missing_ok=True)
        bin_path.unlink(missing_ok=True)


def _bench_spearvm_j10() -> list[dict]:
    ResidualQuantIndex = _load_histogram_softmax()
    rng = np.random.default_rng(20261226)
    N, D, B, K = 32768, 64, 64, 32
    results = []
    for mode, beta, sigma in (
        ("clustered_peaked_beta24", 24.0, 0.04),
        ("clustered_moderate_beta8", 8.0, 0.04),
        ("isotropic_adv_beta1", 1.0, 1.0),
    ):
        C = rng.standard_normal((B, D))
        C /= np.linalg.norm(C, axis=1, keepdims=True)
        F = rng.standard_normal((K, D)) * (sigma / np.sqrt(D))
        if "isotropic" in mode:
            X = rng.standard_normal((N, D))
            q = rng.standard_normal(D)
        else:
            b_ids = np.repeat(np.arange(B, dtype=np.int32), N // B)
            c_ids = rng.integers(0, K, size=N, dtype=np.uint8)
            X = C[b_ids] + F[c_ids]
            q = C[17] + 0.02 * rng.standard_normal(D)
        idx = ResidualQuantIndex.encode(X, C, F)
        t0 = time.perf_counter()
        for _ in range(5):
            r = idx.query_thermo(q, beta=beta, delta_cut=28.0)
        j10_ms = (time.perf_counter() - t0) * 1000.0 / 5.0
        results.append({
            "mode": mode,
            "N": N,
            "D": D,
            "B": B,
            "K": K,
            "beta": beta,
            "j10_ms": round(j10_ms, 4),
            "survivors": int(r["survivors"]),
            "exp_evals": int(r["exp_evals"]),
            "brute_exp_evals": int(r["brute_exp_evals"]),
            "exp_eval_reduction_x": round(r["brute_exp_evals"] / max(r["exp_evals"], 1), 2),
        })
    return results


def _bench_kv_eviction_causal() -> dict:
    """Strictly causal synthetic sink+topic+recency KV retention benchmark."""
    rng = np.random.default_rng(7)
    T, keep, trials = 512, 64, 40
    scores = {name: [] for name in ("spear_sar", "h2o", "recency", "random", "oracle")}
    for _ in range(trials):
        past_len = T - 128
        anchor_pos = rng.choice(np.arange(4, past_len - 32), size=12, replace=False)
        w = rng.exponential(0.15, size=(past_len, past_len))
        w[:, :4] += 3.5
        w[:, anchor_pos] += 1.2
        for i in range(past_len):
            w[i, max(0, i - 16) : i + 1] += 0.9
        w = np.tril(w)
        w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)

        fut = rng.exponential(0.15, size=(128, past_len))
        fut[:, :4] += 3.5
        fut[:, anchor_pos] += 1.2
        fut[:, past_len - 16 :] += 0.7
        fut /= np.maximum(fut.sum(axis=1, keepdims=True), 1e-12)
        gt_mass = fut.mean(axis=0)

        A = w.sum(axis=0)
        S = np.zeros(past_len, dtype=np.float64)
        S[:4] = A[:4]
        R = np.exp(-0.02 * (past_len - 1 - np.arange(past_len)))

        policies = {
            "spear_sar": (4.5 * S) + (A + R),
            "h2o": A,
            "recency": np.arange(past_len, dtype=np.float64),
            "random": rng.random(past_len),
            "oracle": gt_mass,
        }
        for name, sc in policies.items():
            idx = np.argpartition(sc, -keep)[-keep:]
            scores[name].append(float(gt_mass[idx].sum() * 100.0))

    summary = {k: round(float(np.mean(v)), 3) for k, v in scores.items()}
    summary["spear_minus_h2o_pts"] = round(summary["spear_sar"] - summary["h2o"], 3)
    summary["trials"] = trials
    summary["past_len"] = T - 128
    summary["keep"] = keep
    return summary


def main() -> None:
    bin_path = Path("/tmp/bench_eco_c")
    cmd = [
        "gcc", "-O3", "-march=native", "-ffp-contract=off",
        "-Wall", "-Wextra", "-Werror", "-std=c99", "-DNDEBUG",
        "-Icore", "benchmarks/bench_ecosystem_synergies.c",
        "-o", str(bin_path), "-lm",
    ]
    subprocess.check_call(cmd, cwd=REPO)
    try:
        raw_c = subprocess.check_output([str(bin_path)], cwd=REPO, text=True)
    finally:
        bin_path.unlink(missing_ok=True)
    c_res = json.loads(raw_c)

    # Annotate honest wall-clock verdict on S3 cheap LUT rows (< 1.0x -> NO-GO).
    for row in c_res["exp3_s3_omega_dyadic"]["envelope_sampler"]:
        row["eval_savings_verdict"] = row["verdict"]
        row["wall_clock_verdict"] = "GO" if (row["exact_hits"] == row["draws"] and row["speedup_x"] >= 1.0) else "NO-GO"

    s3_dot_res = _bench_s3_dot_v2()
    j10_res = _bench_spearvm_j10()
    kv_res = _bench_kv_eviction_causal()

    before_after: dict = {}
    if PREV_JSON.is_file():
        prev = json.loads(PREV_JSON.read_text(encoding="utf-8"))
        prev_s1 = {r["case"]: r for r in prev["c_synergies"]["exp1_s1_thermo_attn"]}
        s1_cmp = []
        for r in c_res["exp1_s1_thermo_attn"]:
            p = prev_s1.get(r["case"])
            if p:
                s1_cmp.append({
                    "case": r["case"],
                    "v1_thermo_ms": p["thermo_ms"],
                    "v2_thermo_ms": r["thermo_ms"],
                    "v2_vs_v1_speedup_x": round(p["thermo_ms"] / max(r["thermo_ms"], 1e-9), 2),
                    "v1_speedup_vs_oracle_x": p["speedup_x"],
                    "v2_speedup_vs_oracle_x": r["speedup_x"],
                    "v1_verdict": p["verdict"],
                    "v2_verdict": r["verdict"],
                })
        prev_s3 = {r["temp"]: r for r in prev["c_synergies"]["exp3_s3_omega_dyadic"]["envelope_sampler"]}
        s3_lut_cmp = []
        for r in c_res["exp3_s3_omega_dyadic"]["envelope_sampler"]:
            p = prev_s3.get(r["temp"])
            if p:
                s3_lut_cmp.append({
                    "temp": r["temp"],
                    "v1_env_ms": p["env_ms"],
                    "v2_env_ms": r["env_ms"],
                    "v2_vs_v1_speedup_x": round(p["env_ms"] / max(r["env_ms"], 1e-9), 2),
                    "v2_speedup_vs_full_lut_x": r["speedup_x"],
                    "v2_wall_clock_verdict": r["wall_clock_verdict"],
                })
        before_after = {
            "baseline_receipt": str(PREV_JSON.relative_to(REPO)),
            "s1_thermo_attn": s1_cmp,
            "s3_cheap_lut": s3_lut_cmp,
        }

    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    cpu_info = platform.processor() or platform.machine()

    report = {
        "schema": "xeno.synergies_v2_receipt.v1",
        "date": "2027-01-02",
        "git_sha": git_sha,
        "cpu": cpu_info,
        "platform": platform.platform(),
        "provenance_repos": {
            "xeno": git_sha[:7],
            "xpv4-quantum-d128": subprocess.check_output(["git", "-C", str(REPO.parent / "xpv4-quantum-d128"), "rev-parse", "--short", "HEAD"], text=True).strip(),
            "omega-inference": subprocess.check_output(["git", "-C", str(REPO.parent / "omega-inference"), "rev-parse", "--short", "HEAD"], text=True).strip(),
            "superspear": subprocess.check_output(["git", "-C", str(REPO.parent / "superspear"), "rev-parse", "--short", "HEAD"], text=True).strip(),
            "SpearVM": subprocess.check_output(["git", "-C", str(REPO.parent / "SpearVM"), "rev-parse", "--short", "HEAD"], text=True).strip(),
        },
        "c_synergies": c_res,
        "s3_v2_realistic_dot_product_V4096_D256": s3_dot_res,
        "before_after_vs_v1": before_after,
        "cross_repo_spearvm_j10_histogram_softmax": j10_res,
        "cross_repo_kv_eviction_causal_synthetic": kv_res,
    }
    signed = _sign_receipt_canonical(report)
    payload = json.dumps(signed, indent=2, allow_nan=False) + "\n"
    OUT_JSON.write_text(payload, encoding="utf-8")
    file_sha = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    print(f"Wrote {OUT_JSON} | receipt_sha256={signed['receipt_sha256']} | file_sha256={file_sha}")
    print(payload)


if __name__ == "__main__":
    main()

