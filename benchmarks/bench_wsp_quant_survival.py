#!/usr/bin/env python3
"""Reproducible benchmark & real-GGUF experiment for XENO-FRONTIER WSP & Quantization Survival.

Measures:
  1. Closed-form null-space WSP rank-1/2 synthesis latency & exact FP64 leak across
     (512, 512), (2048, 2048), and DeepSeek-V4.1 wo_b (5120, 8192).
  2. Norm-matched doubly orthogonal placebo control fidelity (rel norm diff & inner products).
  3. Analytical SNR + real simulated quantization roundtrip cosine retention across
     BF16, FP8_E4M3, Q8_0, Q4_0, and IQ4_XS at relative edit norms 0.1%, 0.25%, and 1.0%.
  4. Optional real-world GGUF experiment (--gguf <path>): inspects a live F32 .lora.gguf v3
     adapter (e.g. DeepSeek-V4.1-Flash-1214-Thinkingless-F32-LoRA.gguf), verifies bit-exact
     bundle roundtrip + Ed25519 receipt, constructs a 10-layer orthogonal placebo, and runs
     quantization-survival audits with ready-to-use ignored_layers & llama-quantize flags.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xeno_frontier.lora_purify import load_lora_gguf
from xeno_frontier.spec import is_kv_invariant_module, is_moe_routing_invariant_module
from xeno_frontier.wsp import (
    delta_frobenius_norm,
    delta_singular_values,
    export_wsp_bundle,
    fit_wsp_rank_k,
    generate_orthogonal_placebo,
    quantization_survival_audit,
)

FORMATS = ("bf16", "fp8_e4m3", "q8_0", "q4_0", "iq4_xs")


def bench_synthesis_and_placebo(*, seed: int = 42, iters: int = 5) -> list[dict[str, Any]]:
    """Benchmark rank-1 and rank-2 closed-form WSP synthesis + placebo across shapes."""
    shapes = [
        ("small_512x512", 512, 512),
        ("mid_2048x2048", 2048, 2048),
        ("ds41_wo_b_5120x8192", 5120, 8192),
    ]
    rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(seed)

    for label, d_out, d_in in shapes:
        n_tgt = 8
        n_prot = 16
        prot_in = rng.standard_normal((n_prot, d_in))
        tgt_in = 0.7 * (rng.standard_normal((n_tgt, n_prot)) @ prot_in) + 0.3 * rng.standard_normal((n_tgt, d_in))
        tgt_dir = rng.standard_normal((n_tgt, d_out))

        for rank in (1, 2):
            # Warmup
            a_f32, b_f32, diag = fit_wsp_rank_k(
                tgt_in, tgt_dir, protected_inputs=prot_in, rank=rank, alpha=1.5, ridge=1e-4
            )
            fit_times_ms: list[float] = []
            for _ in range(iters):
                t0 = time.perf_counter()
                a_f32, b_f32, diag = fit_wsp_rank_k(
                    tgt_in, tgt_dir, protected_inputs=prot_in, rank=rank, alpha=1.5, ridge=1e-4
                )
                fit_times_ms.append((time.perf_counter() - t0) * 1000.0)

            mod = "blk.20.attn_output_b.weight"
            t0 = time.perf_counter()
            _, p_stats = generate_orthogonal_placebo(
                {mod: (a_f32, b_f32)},
                seed=seed + rank,
                protected_inputs={mod: prot_in},
            )
            placebo_ms = (time.perf_counter() - t0) * 1000.0

            rows.append(
                {
                    "shape": label,
                    "d_out": d_out,
                    "d_in": d_in,
                    "rank": rank,
                    "fit_median_ms": round(statistics.median(fit_times_ms), 3),
                    "fit_min_ms": round(min(fit_times_ms), 3),
                    "placebo_ms": round(placebo_ms, 3),
                    "input_leak_frob": diag["input_leak_frob"],
                    "input_leak_max": diag["input_leak_max"],
                    "delta_frob": diag["delta_frob"],
                    "effective_rank": round(diag["effective_rank"], 4),
                    "placebo_rel_norm_diff": p_stats["max_rel_norm_diff"],
                    "placebo_col_inner": p_stats["max_col_inner"],
                    "placebo_row_inner": p_stats["max_row_inner"],
                    "placebo_prot_leak": p_stats["max_protected_leak_frob"],
                }
            )
    return rows


def bench_quant_survival_sweep(
    *,
    rel_norms: tuple[float, ...] = (0.001, 0.0025, 0.01),
    base_rms: float = 0.02,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Sweep relative edit Frobenius norm (0.1%, 0.25%, 1.0%) across all quantization formats."""
    rng = np.random.default_rng(seed + 100)
    d_out, d_in = 5120, 8192
    base_frob = base_rms * math.sqrt(float(d_out * d_in))
    tgt_in = rng.standard_normal((4, d_in))
    tgt_dir = rng.standard_normal((4, d_out))

    sweep: list[dict[str, Any]] = []
    for rel in rel_norms:
        a_f32, b_f32, _ = fit_wsp_rank_k(
            tgt_in, tgt_dir, rank=2, alpha=1.5, ridge=1e-4, output_norm=rel * base_frob
        )
        audit = quantization_survival_audit(
            {"blk.20.attn_output_b.weight": (a_f32, b_f32)},
            base_weight_rms=base_rms,
            formats=FORMATS,
            simulate_dense_dims=(256, 256),
            seed=seed,
        )
        sweep.append(
            {
                "rel_edit_norm": rel,
                "rel_edit_pct": round(rel * 100.0, 4),
                "delta_frob": round(rel * base_frob, 6),
                "formats": audit["summary"]["formats"],
            }
        )
    return sweep


def run_real_gguf_experiment(gguf_path: str | Path, *, seed: int = 42) -> dict[str, Any]:
    """Run live inspection, bit-exact bundle roundtrip, placebo, and survival audit on real GGUF."""
    p = Path(gguf_path)
    if not p.is_file():
        raise FileNotFoundError(f"GGUF file not found: {p}")

    t0 = time.perf_counter()
    adapter, info = load_lora_gguf(p)
    load_ms = (time.perf_counter() - t0) * 1000.0

    ranks = sorted({int(a.shape[0]) for a, _ in adapter.values()})
    lora_alpha = float(info.get("lora_alpha", 1.0))
    lora_scale = lora_alpha / float(ranks[0]) if len(ranks) == 1 else 1.0

    per_layer_inspect: dict[str, dict[str, Any]] = {}
    for mod, (a_m, b_m) in sorted(adapter.items()):
        s_vals = delta_singular_values(a_m, b_m)
        per_layer_inspect[mod] = {
            "A_shape": list(a_m.shape),
            "B_shape": list(b_m.shape),
            "delta_frob": round(delta_frobenius_norm(a_m, b_m), 6),
            "singular_values": [round(float(v), 6) for v in s_vals],
            "kv_invariant": is_kv_invariant_module(mod),
            "moe_invariant": is_moe_routing_invariant_module(mod),
        }

    # Orthogonal placebo across ALL real layers
    t0 = time.perf_counter()
    _, placebo_stats = generate_orthogonal_placebo(adapter, seed=seed)
    placebo_ms = (time.perf_counter() - t0) * 1000.0

    # Bit-exact GGUF v3 bundle export + reload + optional Ed25519 receipt verification
    receipt_verified: bool | None = None
    with tempfile.TemporaryDirectory() as tmp:
        env_key = "XENO_BENCH_WSP_TMP_KEY"
        old_val = os.environ.get(env_key)
        pub_b64 = ""
        sign_env: str | None = None
        try:
            try:
                from xeno_frontier.receipts import generate_ed25519_keypair, verify_receipt

                priv_b64, pub_b64 = generate_ed25519_keypair()
                os.environ[env_key] = priv_b64
                sign_env = env_key
            except RuntimeError:
                sign_env = None

            bundle = export_wsp_bundle(
                adapter,
                tmp,
                architecture=str(info.get("architecture", "deepseek2")),
                lora_alpha=lora_alpha,
                kv_invariant=all(is_kv_invariant_module(m) for m in adapter),
                moe_invariant=all(is_moe_routing_invariant_module(m) for m in adapter),
                sign_key_env=sign_env,
                base_weight_rms=0.02,
            )
            reloaded, reload_info = load_lora_gguf(Path(tmp) / "wsp_adapter.lora.gguf")
            max_abs_diff = 0.0
            for mod, (a_orig, b_orig) in adapter.items():
                a_rel, b_rel = reloaded[mod]
                max_abs_diff = max(
                    max_abs_diff,
                    float(np.max(np.abs(a_orig - a_rel))),
                    float(np.max(np.abs(b_orig - b_rel))),
                )
            if sign_env is not None and bundle["receipt"] is not None:
                vr = verify_receipt(bundle["receipt"], expected_public_key_b64=pub_b64)
                receipt_verified = bool(vr["valid"])
            exported_bytes = int(bundle["gguf"]["size_bytes"])
        finally:
            if old_val is None:
                os.environ.pop(env_key, None)
            else:
                os.environ[env_key] = old_val

    # Quantization survival audits at standard base_rms=0.02 and high-norm wo_b base_rms=0.50
    audit_rms_002 = quantization_survival_audit(
        adapter,
        base_weight_rms=0.02,
        formats=FORMATS,
        simulate_dense_dims=(256, 256),
        seed=seed,
        lora_scale=lora_scale,
    )
    audit_rms_050 = quantization_survival_audit(
        adapter,
        base_weight_rms=0.50,
        formats=FORMATS,
        simulate_dense_dims=(256, 256),
        seed=seed,
        lora_scale=lora_scale,
    )

    return {
        "gguf_path": str(p),
        "file_size_bytes": int(p.stat().st_size),
        "load_ms": round(load_ms, 3),
        "gguf_version": info["gguf_version"],
        "architecture": info["architecture"],
        "lora_alpha": lora_alpha,
        "lora_scale": lora_scale,
        "ranks": ranks,
        "num_layers": len(adapter),
        "kv_invariant_all": all(is_kv_invariant_module(m) for m in adapter),
        "moe_invariant_all": all(is_moe_routing_invariant_module(m) for m in adapter),
        "roundtrip": {
            "exported_size_bytes": exported_bytes,
            "reload_gguf_version": reload_info["gguf_version"],
            "max_abs_diff": max_abs_diff,
            "bit_exact": max_abs_diff == 0.0,
            "ed25519_receipt_verified": receipt_verified,
        },
        "placebo": {
            "elapsed_ms": round(placebo_ms, 3),
            "max_rel_norm_diff": placebo_stats["max_rel_norm_diff"],
            "max_col_inner": placebo_stats["max_col_inner"],
            "max_row_inner": placebo_stats["max_row_inner"],
            "max_frobenius_inner": placebo_stats["max_frobenius_inner"],
        },
        "per_layer": per_layer_inspect,
        "quant_audit_rms_0_02": {
            "summary": audit_rms_002["summary"],
            "quantization_config": audit_rms_002["quantization_config"],
            "llama_quantize_cli_str": audit_rms_002["llama_quantize_cli_str"],
        },
        "quant_audit_rms_0_50": {
            "summary": audit_rms_050["summary"],
        },
    }


def _print_human_report(report: dict[str, Any]) -> None:
    print("=== 1. Closed-Form Null-Space WSP Synthesis & Orthogonal Placebo ===")
    print(
        f"{'Shape':22s} {'r':>2s} {'Fit(ms)':>9s} {'Plac(ms)':>9s} "
        f"{'InLeakFrob':>11s} {'PlacNormDiff':>13s} {'PlacColIn':>11s} {'PlacRowIn':>11s}"
    )
    for row in report["synthesis_benchmark"]:
        print(
            f"{row['shape']:22s} {row['rank']:2d} {row['fit_median_ms']:9.3f} {row['placebo_ms']:9.3f} "
            f"{row['input_leak_frob']:11.2e} {row['placebo_rel_norm_diff']:13.2e} "
            f"{row['placebo_col_inner']:11.2e} {row['placebo_row_inner']:11.2e}"
        )

    print("\n=== 2. Quantization Survival Sweep (Rank-2 WSP on 5120x8192, base_rms=0.02) ===")
    for item in report["quant_survival_sweep"]:
        print(f"\n  Relative Edit Norm: {item['rel_edit_pct']:.2f}% (||dW||_F = {item['delta_frob']:.4f})")
        print(f"    {'Format':10s} {'Verdict':9s} {'SNR':>8s} {'DeltaCos':>10s} {'ActionCos':>10s}")
        for fmt in FORMATS:
            fs = item["formats"][fmt]
            print(
                f"    {fmt:10s} {fs['worst_verdict']:9s} {fs['mean_snr']:8.3f} "
                f"{fs.get('mean_delta_cosine', 0.0):10.4f} {fs.get('mean_action_cosine', 0.0):10.4f}"
            )

    if "real_gguf_experiment" in report:
        rg = report["real_gguf_experiment"]
        print(f"\n=== 3. Real GGUF Experiment: {rg['gguf_path']} ===")
        print(
            f"  GGUF v{rg['gguf_version']} | arch={rg['architecture']} | alpha={rg['lora_alpha']} "
            f"| ranks={rg['ranks']} | layers={rg['num_layers']} | size={rg['file_size_bytes']} B "
            f"| load={rg['load_ms']:.2f} ms"
        )
        print(
            f"  Invariants: kv_invariant_all={rg['kv_invariant_all']}, "
            f"moe_invariant_all={rg['moe_invariant_all']}"
        )
        rt = rg["roundtrip"]
        print(
            f"  Roundtrip: bit_exact={rt['bit_exact']} (max_abs_diff={rt['max_abs_diff']:.1e}), "
            f"exported={rt['exported_size_bytes']} B, ed25519_verified={rt['ed25519_receipt_verified']}"
        )
        pl = rg["placebo"]
        print(
            f"  10-Layer Placebo ({pl['elapsed_ms']:.2f} ms): "
            f"rel_norm_diff={pl['max_rel_norm_diff']:.2e}, "
            f"col_inner={pl['max_col_inner']:.2e}, row_inner={pl['max_row_inner']:.2e}, "
            f"frob_inner={pl['max_frobenius_inner']:.2e}"
        )

        for label, key in (
            ("base_rms=0.02 (standard projection scale)", "quant_audit_rms_0_02"),
            ("base_rms=0.50 (high-norm MLA wo_b ~0.23% regime)", "quant_audit_rms_0_50"),
        ):
            qs = rg[key]["summary"]
            print(
                f"\n  Quant Survival @ {label} "
                f"(mean_rel_frob={qs['mean_relative_frob']:.4%}, "
                f"range=[{qs['min_relative_frob']:.4%}, {qs['max_relative_frob']:.4%}]):"
            )
            print(f"    {'Format':10s} {'Worst':9s} {'MinSNR':>8s} {'MeanSNR':>8s} {'DeltaCos':>10s} {'ActionCos':>10s}")
            for fmt in FORMATS:
                fs = qs["formats"][fmt]
                print(
                    f"    {fmt:10s} {fs['worst_verdict']:9s} {fs['min_snr']:8.3f} "
                    f"{fs['mean_snr']:8.3f} {fs.get('mean_delta_cosine', 0.0):10.4f} "
                    f"{fs.get('mean_action_cosine', 0.0):10.4f}"
                )

        print(f"\n  llama-quantize pin flags:\n    {rg['quant_audit_rms_0_02']['llama_quantize_cli_str']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", default="", help="Optional path to a live F32 .lora.gguf v3 adapter")
    parser.add_argument("--iters", type=int, default=5, help="Timing iterations per shape/rank (default: 5)")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic PRNG seed (default: 42)")
    parser.add_argument("--json", action="store_true", help="Print JSON report instead of human table")
    args = parser.parse_args(argv)

    report: dict[str, Any] = {
        "synthesis_benchmark": bench_synthesis_and_placebo(seed=args.seed, iters=args.iters),
        "quant_survival_sweep": bench_quant_survival_sweep(seed=args.seed),
    }
    if args.gguf:
        report["real_gguf_experiment"] = run_real_gguf_experiment(args.gguf, seed=args.seed)

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        _print_human_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
