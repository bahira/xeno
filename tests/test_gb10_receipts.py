"""Regression tests for verify_gb10.py, eval_gb10_receipt.py, and eval_csa2_q2h8_receipt.py (IM031, IM032)."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "recipes" / "fitq2-dgx-spark"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _valid_gb10():
    return {
        "backend": "cuda",
        "gpu": "GB10",
        "sm": "sm_121",
        "zero_copy": 0,
        "free_mib": 100000.0,
        "total_mib": 120000.0,
        "peak_gbs_ref": 273.0,
        "pass": True,
        "workloads": [
            {
                "name": "bench_a",
                "kind": "bench",
                "status": "OK",
                "base_ms": 2.0,
                "opt_ms": 1.0,
                "speedup": 2.0,
                "eff_gbs": 120.0,
                "max_err": 1e-6,
                "max_err_bound": 1e-5,
                "mismatches": 0,
                "false_neg": 0,
            }
        ],
    }


def _valid_csa2():
    return {
        "status": "ok",
        "device": "GB10",
        "compute_cap": "12.1",
        "zero_copy": 0,
        "layout": "csa2_q2h8_256b",
        "bytes_per_tok": 256,
        "ratio_vs_fp8_584b": 256.0 / 584.0,
        "ratio_vs_q4_368b": 256.0 / 368.0,
        "parity_with_mu_attn_cos": 0.999,
        "parity_no_mu_attn_cos": 0.90,
        "parity_pass": True,
        "configs": [
            {
                "Hq": 8,
                "T": 1024,
                "splits": 4,
                "sparse": False,
                "n_active": 1024,
                "q2h8_256b_us": 10.0,
                "q2h8_256b_eff_gbs": 100.0,
                "q2h8_256b_raw_gbs": 110.0,
            }
        ],
        "lut_vs_analytical_duel": {
            "layout": "h8",
            "n_tokens": 128,
            "n_blocks_8d": 16,
            "parity_tokens_checked": 128,
            "duel_h8_max_abs_err": 0.0,
            "duel_q2_max_abs_err": 0.0,
            "duel_e8_max_abs_err": 0.0,
            "duel_parity_pass": True,
            "h8_lut_2kib_us": 10.0,
            "q2_lut256_half2_us": 5.0,
            "e8_branchless_analytical_us": 20.0,
            "h8_vs_q2_lut256_speedup_x": 0.5,
            "lut_speedup_vs_analytical_x": 2.0,
        },
    }


def test_eval_gb10_rejects_bypass_receipts(tmp_path: Path) -> None:
    ev = _load("eval_gb10_receipt", RECIPE / "eval_gb10_receipt.py")
    assert ev.evaluate_receipt(_valid_gb10(), print_table=False)["ok"] is True

    # zero_copy=False
    bad = copy.deepcopy(_valid_gb10())
    bad["zero_copy"] = False
    assert ev.evaluate_receipt(bad, print_table=False)["ok"] is False

    # zero_copy=0.5
    bad = copy.deepcopy(_valid_gb10())
    bad["zero_copy"] = 0.5
    assert ev.evaluate_receipt(bad, print_table=False)["ok"] is False

    # workloads=[]
    bad = copy.deepcopy(_valid_gb10())
    bad["workloads"] = []
    assert ev.evaluate_receipt(bad, print_table=False)["ok"] is False

    # max_err=-5, base_ms=-1, opt_ms=-1, mismatches=False, false_neg=0.9
    bad = copy.deepcopy(_valid_gb10())
    bad["workloads"][0].update(
        {"base_ms": -1.0, "opt_ms": -1.0, "max_err": -5.0, "mismatches": False, "false_neg": 0.9}
    )
    assert ev.evaluate_receipt(bad, print_table=False)["ok"] is False

    # JSON NaN rejected on CLI loader
    nan_path = tmp_path / "nan.json"
    nan_path.write_text('{"a": NaN}', encoding="utf-8")
    assert ev.evaluate_file(nan_path) == 1


def test_eval_csa2_rejects_tampered_ratios_device_and_ptxas() -> None:
    ev = _load("eval_csa2_q2h8_receipt", RECIPE / "eval_csa2_q2h8_receipt.py")
    assert ev.evaluate_csa2_q2h8_receipt(_valid_csa2(), print_table=False)["ok"] is True

    # Spoofed duel speedup
    bad = copy.deepcopy(_valid_csa2())
    bad["lut_vs_analytical_duel"]["h8_vs_q2_lut256_speedup_x"] = 999.0
    assert ev.evaluate_csa2_q2h8_receipt(bad, print_table=False)["ok"] is False

    # Bad bytes_per_tok
    bad = copy.deepcopy(_valid_csa2())
    bad["bytes_per_tok"] = 9999
    assert ev.evaluate_csa2_q2h8_receipt(bad, print_table=False)["ok"] is False

    # ref_kv device mismatch
    ref = {
        "device": "OTHER_GPU",
        "compute_cap": "12.1",
        "zero_copy": 0,
        "configs": [{"Hq": 8, "T": 1024, "n_active": 1024, "splits": 4, "fp8_584b_us": 20.0, "q4_spear_368b_us": 15.0}],
    }
    assert ev.evaluate_csa2_q2h8_receipt(_valid_csa2(), ref_kv_data=ref, print_table=False)["ok"] is False

    # ref_kv splits mismatch
    ref_ok_dev = copy.deepcopy(ref)
    ref_ok_dev["device"] = "GB10"
    ref_ok_dev["configs"][0]["splits"] = 8
    assert ev.evaluate_csa2_q2h8_receipt(_valid_csa2(), ref_kv_data=ref_ok_dev, print_table=False)["ok"] is False

    # Incomplete ptxas log (< 5/5 Q2H8_KERNEL_NAMES)
    ptx_partial = (
        "ptxas info : Compiling entry function 'xeno_csa2_q2h8_inc_seq_kernel'\n"
        "ptxas info : 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
    )
    assert ev.evaluate_csa2_q2h8_receipt(_valid_csa2(), ptxas_log_text=ptx_partial, print_table=False)["ok"] is False

    # Complete 5/5 ptxas log passes
    ptx_full = "\n".join(
        f"ptxas info : Compiling entry function '{name}'\n"
        "ptxas info : 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads"
        for name in sorted(ev.Q2H8_KERNEL_NAMES)
    )
    assert ev.evaluate_csa2_q2h8_receipt(_valid_csa2(), ptxas_log_text=ptx_full, print_table=False)["ok"] is True


def test_verify_gb10_build_receipt_no_fake_speedup_or_max_err() -> None:
    vg = _load("verify_gb10", RECIPE / "verify_gb10.py")
    ev = _load("eval_gb10_receipt", RECIPE / "eval_gb10_receipt.py")
    report = {
        "cuda_lib_loaded": True,
        "hardware": {
            "zero_copy": 0,
            "cuda_device": {"name": "GB10", "cc": "sm_121", "free_mem_gib": 90.0, "total_mem_gib": 120.0},
        },
        "vectors_v2": {"max_y_rot_err": 1e-6},
        "synthetic_roundtrip": {"gpu_checked": False},
        "checkpoint": {"results": [{"name": "layer0.w", "kernel_ms": 2.0, "wall_ms": 10.0, "packed_gbs_kernel": 50.0}]},
    }
    rcpt = vg._build_gb10_receipt(report)
    by_name = {w["name"]: w for w in rcpt["workloads"]}
    assert by_name["fitq2_vectors_v2_parity"]["kind"] == "parity"
    assert by_name["fitq2_synthetic_roundtrip"]["max_err"] is None
    assert by_name["fitq2_synthetic_roundtrip"]["max_err_bound"] is None
    assert by_name["layer0.w"]["max_err"] is None
    assert by_name["layer0.w"]["checked"] is False
    assert by_name["layer0.w"]["speedup"] == 0.0
    assert by_name["layer0.w"]["host_overhead_ratio"] == pytest.approx(5.0)
    # Must validate cleanly under strict eval_gb10_receipt
    eval_res = ev.evaluate_receipt(rcpt, print_table=False)
    assert eval_res["ok"] is True
    assert eval_res["go"] == 0
    _ = json.dumps(rcpt, allow_nan=False)
