"""Validation suite for docs/data/dyadic_cov_study_2026_12_31.json (zero HF downloads)."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
JSON_PATH = REPO / "docs" / "data" / "dyadic_cov_study_2026_12_31.json"
SCRIPT_PATH = REPO / "benchmarks" / "bench_dyadic_cov_study.py"
HEADER_PATH = REPO / "core" / "xeno_dyadic_kv.h"

EXPECTED_MODELS = {
    "Qwen/Qwen2.5-0.5B-Instruct",
    "LiquidAI/LFM2-350M",
}
EXPECTED_ALPHAS = ["1.0", "2.0", "4.0", "8.0"]
REQUIRED_METHODS = {
    "gate_off",
    "rem_certified",
    "oracle_vbar_true_lse",
    "oracle_vtrue_gate_off",
    "oracle_vtrue_rem_cert",
    "oracle_fullcov_rem_cert",
    "oracle_fullcov_true_lse",
    "diag_cov_rem_cert",
    "diag_cov_gate_off",
    "diag_cov_gate_off_bktbox",
    "rope_sinc2_rem_cert",
    "rope_sinc2_diag_cov",
    "rope_phaseavg_rem_cert",
    "rope_phaseavg_diag_cov",
    "rope_sinc_mean_off",
    "rope_sinc_mean_diag_cov",
    "compaction_floor_oracle",
}
REQUIRED_METRIC_KEYS = {
    "n_head_queries",
    "n_res_head_pairs",
    "mean_rel_l2",
    "p95_rel_l2",
    "max_rel_l2",
    "mean_cos",
    "mgf_over_ub",
    "mgf_over_true_max",
    "mgf_over_true_lse",
    "ub_violations",
    "false_cert_vs_ub",
    "nonfinite_count",
}


def _load_study() -> dict:
    assert JSON_PATH.exists(), f"Missing study JSON: {JSON_PATH}"
    return json.loads(JSON_PATH.read_text(encoding="utf-8"))


def test_lf_only_and_payload_sha256() -> None:
    raw = JSON_PATH.read_bytes()
    assert b"\r" not in raw, "Study JSON must be LF-only (CR=0)"

    data = json.loads(raw.decode("utf-8"))
    recorded_digest = data["payload_sha256"]
    body = {k: v for k, v in data.items() if k != "payload_sha256"}
    recomputed = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert recorded_digest == recomputed

    assert data["script_sha256"] == hashlib.sha256(SCRIPT_PATH.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    assert data["schema"] == "xeno.dyadic_cov_study.v1"
    assert data["seed"] == 20261231
    assert data["environment"]["local_files_only"] is True
    assert data["environment"]["device"] == "cpu_fp32"


def test_models_alphas_methods_and_parity() -> None:
    data = _load_study()
    models = data["models"]
    assert {m["model_id"] for m in models} == EXPECTED_MODELS

    for md in models:
        assert md["config"]["total_kv_heads_eval"] == 48
        assert md["config"]["seq_len"] == 512
        assert md["config"]["rope_theta"] == 1_000_000.0
        assert md["config"]["use_quant"] == 0

        pg = md["pre_eviction_gate"]
        assert pg["passed"] is True
        assert pg["max_abs_err_vs_fp64_sdpa"] < 1e-5
        assert pg["max_abs_err_vs_fp32_sdpa"] < 1e-4

        cp = md["c99_python_parity"]
        assert cp["all_counts_exact"] is True
        assert cp["max_abs_diff_mean_rel_l2"] < 1e-5
        assert cp["max_abs_diff_max_rel_l2"] < 1e-4
        for method_lbl in ("gate_off", "rem_certified"):
            for alpha_s in EXPECTED_ALPHAS:
                row = cp["by_method_alpha"][method_lbl][alpha_s]
                assert row["diff_mgf_over_true_lse"] == 0
                assert row["diff_mgf_over_true_max"] == 0
                assert row["diff_gates_active"] == 0
                assert row["diff_ub_violations"] == 0

        assert set(md["by_alpha"].keys()) == set(EXPECTED_ALPHAS)
        for alpha_s in EXPECTED_ALPHAS:
            methods = md["by_alpha"][alpha_s]["methods"]
            assert REQUIRED_METHODS.issubset(methods.keys())
            for mname, metrics in methods.items():
                assert REQUIRED_METRIC_KEYS.issubset(metrics.keys()), f"Missing keys in {mname}"
                assert metrics["ub_violations"] == 0, f"UB violation in {md['model_id']} {alpha_s} {mname}"
                assert metrics["false_cert_vs_ub"] == 0
                assert metrics["nonfinite_count"] == 0
                assert math.isfinite(metrics["mean_rel_l2"])
                assert math.isfinite(metrics["p95_rel_l2"])
                assert math.isfinite(metrics["max_rel_l2"])
                assert -1.0 <= metrics["mean_cos"] <= 1.0

            # True-LSE oracles must never exceed true max or true LSE.
            for ora in ("oracle_vbar_true_lse", "oracle_fullcov_true_lse", "compaction_floor_oracle"):
                assert methods[ora]["mgf_over_true_max"] == 0
                assert methods[ora]["mgf_over_true_lse"] == 0


def test_honest_go_nogo_decision_rule() -> None:
    data = _load_study()
    verdict = data["verdict"]
    candidates = data["candidate_od_methods"]
    by_model = {m["model_id"]: m["by_alpha"]["1.0"]["methods"] for m in data["models"]}

    recomputed_qualifying = []
    for mname in candidates:
        ok_all = True
        for mid in EXPECTED_MODELS:
            ms = by_model[mid]
            c = ms[mname]
            r_cert = ms["rem_certified"]
            r_off = ms["gate_off"]
            sound = (c["ub_violations"] == 0 and c["false_cert_vs_ub"] == 0 and c["nonfinite_count"] == 0)
            passes = sound and (c["mean_rel_l2"] < r_cert["mean_rel_l2"]) and (c["mean_rel_l2"] < r_off["mean_rel_l2"])
            assert verdict["candidates"][mname]["per_model"][mid]["passes"] is passes
            if not passes:
                ok_all = False
        assert verdict["candidates"][mname]["passes_both_models_alpha_1"] is ok_all
        if ok_all:
            recomputed_qualifying.append(mname)

    assert verdict["qualifying_od_methods_alpha_1"] == recomputed_qualifying
    expected_decision = "GO" if recomputed_qualifying else "NO-GO"
    assert verdict["decision"] == expected_decision

    if verdict["decision"] == "GO":
        assert verdict["promoted_mode"] == "XENO_DKV_GATE_REM_COV1 = 4"
        assert verdict["promoted_study_method"] in recomputed_qualifying
        assert verdict["core_header_modified"] is True
        assert verdict["post_promotion_core_header_sha256"] == hashlib.sha256(HEADER_PATH.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        # Verify promoted method strictly beats both baselines and cuts MGF overshoots vs both baselines.
        pm = verdict["promoted_study_method"]
        for mid in EXPECTED_MODELS:
            ms = by_model[mid]
            assert ms[pm]["mean_rel_l2"] < ms["rem_certified"]["mean_rel_l2"]
            assert ms[pm]["mean_rel_l2"] < ms["gate_off"]["mean_rel_l2"]
            assert ms[pm]["mgf_over_true_lse"] < ms["gate_off"]["mgf_over_true_lse"]
            assert ms[pm]["mgf_over_ub"] == 0
    else:
        assert verdict["core_header_modified"] is False
