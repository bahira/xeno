"""Schema, integrity, parity, and honesty tests for Mia v1.7.0 real-model receipt.

Pure stdlib/pytest — NO Hugging Face downloads, NO model loading, NO network access.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
RECEIPT_PATH = REPO / "docs" / "data" / "mia_v170_real_receipt_2026_12_31.json"


def _load_receipt() -> tuple[bytes, dict[str, Any]]:
    raw = RECEIPT_PATH.read_bytes()
    data = json.loads(raw.decode("utf-8"))
    return raw, data


def test_receipt_exists_lf_only_and_payload_sha256() -> None:
    raw, data = _load_receipt()
    assert RECEIPT_PATH.is_file()
    assert b"\r" not in raw, "Receipt JSON must be LF-only (CR=0)"
    assert raw.endswith(b"\n")

    assert data["schema"] == "xeno.mia_v170_real.v1"
    assert data["seed"] == 20261231
    assert data["environment"]["local_files_only"] is True
    assert data["environment"]["device"] == "cpu_fp32"
    assert data["environment"]["gpu_present"] is False
    assert data["model_ids"] == ["Qwen/Qwen2.5-0.5B-Instruct", "LiquidAI/LFM2-350M"]

    recorded_sha = data["receipt_payload_sha256"]
    assert isinstance(recorded_sha, str) and len(recorded_sha) == 64
    body = {k: v for k, v in data.items() if k != "receipt_payload_sha256"}
    canon = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    assert hashlib.sha256(canon).hexdigest() == recorded_sha


def test_source_hashes_and_caveats_present() -> None:
    _, data = _load_receipt()
    src = data["source_sha256"]
    for rel in (
        "benchmarks/bench_mia_v170_real.py",
        "core/xeno_kv_gauge.h",
        "xeno_py/xeno_py/kv_gauge.py",
        "xeno_py/xeno_py/fitq2.py",
        "xeno_py/xeno_py/dflash_tree.py",
    ):
        assert rel in src
        assert len(src[rel]) == 64
    caveats = data["summary"]["caveats"]
    assert isinstance(caveats, list) and len(caveats) >= 4
    joined = " ".join(caveats).lower()
    assert "cpu fp32" in joined
    assert "no git" in joined


def test_pillar1_fp4_parity_xgc1_and_cartridge_bounds() -> None:
    _, data = _load_receipt()
    assert data["summary"]["all_c99_python_codec_and_rot_byte_exact"] is True
    assert data["summary"]["all_xgc1_roundtrip_and_tamper_passed"] is True

    p1 = data["pillar1_fp4_kv_cartridge"]
    assert len(p1) == 2
    for m in p1:
        par = m["c99_python_parity"]
        assert par["fp4_g16_sizeof_bytes"] == 9
        assert par["q3_block_sizeof_bytes"] == 26
        assert par["fp4_g16_bpe_c99"] == 4.5
        assert par["fp4_g16_bpe_py"] == 4.5
        assert par["rot_fwd_byte_exact"] is True
        assert par["rot_inv_byte_exact"] is True
        assert par["fp4_k_centered_rot"]["pack_byte_exact"] is True
        assert par["fp4_k_centered_rot"]["unpack_byte_exact"] is True
        assert par["fp4_v_raw"]["pack_byte_exact"] is True
        assert par["fp4_v_raw"]["unpack_byte_exact"] is True
        assert par["fp4_full_roundtrip_byte_exact"] is True
        assert par["q3_pack_byte_exact"] is True
        assert par["q3_unpack_byte_exact"] is True
        assert par["all_codec_and_rot_byte_exact"] is True
        assert par["shift_rope_prefix_max_abs_err"] < 1e-5

        codecs = m["xgc1_roundtrip"]["codecs"]
        assert set(codecs.keys()) == {"fp4_e2m1_g16", "q4_spear", "q3_gauss"}
        for cname, cd in codecs.items():
            assert len(cd["sha256_a"]) == 64
            assert len(cd["sha256_b"]) == 64
            assert cd["repack_byte_exact"] is True
            assert cd["tamper_1bit_rejected"] is True
            assert cd["composed_n_tokens"] == cd["expected_composed_n_tokens"]
            assert cd["bytes_a"] > 0 and cd["bytes_b"] > 0
            if cname == "fp4_e2m1_g16":
                assert cd["bpe_nominal"] == 4.5
                assert cd["unpack_k_pre_cos_a"] > 0.98

        by_cond = {r["condition"]: r for r in m["results"]}
        expected_conds = {
            "fresh_prefill_oracle",
            "gauge_shift_rot_fp4",
            "pre_mu_shifted_fp4",
            "pre_mu_shifted_q4",
            "pre_mu_shifted_q3",
        }
        assert set(by_cond.keys()) == expected_conds
        assert by_cond["fresh_prefill_oracle"]["macro_delta_nll"] == 0.0
        assert by_cond["fresh_prefill_oracle"]["macro_top1_all_pct"] == 100.0
        assert by_cond["pre_mu_shifted_fp4"]["bpe"] == 4.5
        assert by_cond["pre_mu_shifted_fp4"]["mu_centered"] is True
        assert by_cond["gauge_shift_rot_fp4"]["mu_centered"] is False


def test_pillar2_hessian_and_hot_cold_zero_misses() -> None:
    _, data = _load_receipt()
    assert data["summary"]["hot_cold_cs_top1_misses_total"] == 0
    assert data["summary"]["hot_cold_cs_top5_exact_misses_total"] == 0

    p2 = data["pillar2_fitq2_hessian_and_hot_cold"]
    assert len(p2) == 2
    expected_vocab = {
        "Qwen/Qwen2.5-0.5B-Instruct": 151936,
        "LiquidAI/LFM2-350M": 65536,
    }
    for m in p2:
        assert m["vocab_size"] == expected_vocab[m["model_id"]]
        hc = m["hot_cold_vocab_full"]
        assert hc["full_vocab_size"] == expected_vocab[m["model_id"]]
        assert hc["n_eval_tokens"] > 0
        assert len(hc["plans"]) >= 1
        for pl in hc["plans"]:
            assert pl["cs_top1_misses"] == 0
            assert pl["cs_top5_exact_misses"] == 0
            assert 0.0 <= pl["cs_top1_cold_skip_pct"] <= 100.0
            assert 0.0 <= pl["cs_top5_exact_cold_skip_pct"] <= 100.0
            assert pl["hot_size"] + pl["cold_size"] == pl["vocab_size"]

        for key in ("lm_head_hessian", "down_proj_hessian"):
            block = m[key]
            assert block["n_calib_tokens"] > 0 and block["n_eval_tokens"] > 0
            by_m = {r["method"]: r for r in block["results"]}
            for required in (
                "raw_sym_int4_g16",
                "raw_e2m1_g16",
                "cs_e2m1_g16",
                "ldlq_e2m1_g16",
                "ldlq_svh_e2m1_g16",
                "cs_ldlq_svh_e2m1_g16",
                "raw_q4_spear",
                "cs_ldlq_svh_q4_spear",
            ):
                assert required in by_m
                assert -1.0 <= by_m[required]["eval_logit_cos"] <= 1.0001
                assert 0.0 <= by_m[required]["eval_top1_agree_pct"] <= 100.0
            # SVH row-scale refit uses auto-revert so calib H-MSE must never worsen vs LDLQ
            assert by_m["ldlq_svh_e2m1_g16"]["calib_h_mse"] <= by_m["ldlq_e2m1_g16"]["calib_h_mse"] + 1e-18


def test_pillar3_json_shadow_and_survival_stop() -> None:
    _, data = _load_receipt()
    p3 = data["pillar3_dflash_tree_real"]
    assert len(p3) == 2
    for m in p3:
        js = m["json_shadow_suffix"]
        assert js["shadow_lazy_initially_false"] is True
        assert js["shadow_lazy_still_false_when_json_false"] is True
        assert js["shadow_built_after_json_auto"] is True
        by_mode = {r["mode"]: r for r in js["results"]}
        assert set(by_mode.keys()) == {
            "raw_sam",
            "shadow_drafter_json_false",
            "json_shadow_auto",
            "json_shadow_true",
        }
        for r in by_mode.values():
            assert r["n_queries"] > 0
            assert 0.0 <= r["hit_rate_pct"] <= 100.0
            assert 0.0 <= r["top1_exact_match_recovery_pct"] <= 100.0

        ss = m["survival_stop"]
        assert ss["json_roundtrip_exact"] is True
        assert ss["n_calib_windows"] > 0 and ss["n_eval_windows"] > 0
        assert len(ss["survival_eval"]) == 3
        for r in ss["survival_eval"]:
            assert 0.0 <= r["brier"] <= 1.0
            assert r["log_loss"] >= 0.0
            assert 0.0 <= r["mean_chosen_depth"] <= 5.0

        relax = ss["q_age_relax_from_eval_prompt0"]
        vals = [relax["by_rounds_stale"][str(k)] for k in (0, 4, 8, 16, 32, 64)]
        # Exponential relaxation moves monotonically toward q_prior
        dists = [abs(v - relax["q_prior"]) for v in vals]
        assert all(dists[i + 1] <= dists[i] + 1e-6 for i in range(len(dists) - 1))

        tgrid = ss["regime_draft_temp_grid"]
        for row in tgrid:
            if row["req_temp"] <= 0.0:
                assert row["eff_temp"] == 0.0
            else:
                assert row["eff_temp"] >= 0.70
