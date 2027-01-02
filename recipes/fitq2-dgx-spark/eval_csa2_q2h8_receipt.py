#!/usr/bin/env python3
"""Evaluate a CSA2 (448+64) Q2-H8-HADAMARD + Identity-A (256 B/tok) GPU JSON receipt.

Matches the exact JSON schema emitted by core/cuda/bench_dsv41_csa2_q2h8_cuda.cu
and optionally compares against baseline receipts from bench_dsv41_csa2_kv_cuda
(core/cuda/xeno_dsv41_csa2_kv_cuda.cu) plus nvcc -Xptxas=-v logs.

Honest Status:
  - csa2_q2h8_cuda_sm75:  unverified_no_gpu
  - csa2_q2h8_cuda_sm121: unverified_no_gpu

Hard-fails (ok=False, exit 1) on:
  - missing required top-level / config / duel fields or invalid types
  - non-finite numeric fields (NaN / Inf) or non-positive timings
  - zero_copy != 0
  - parity_pass != True
  - parity_with_mu_attn_cos < 0.99 or parity_with_mu_attn_cos <= parity_no_mu_attn_cos
  - lut_vs_analytical_duel.duel_parity_pass != True or non-finite duel timings/errors
  - unmatched or malformed baseline rows when ref_kv_data is provided
  - when ptxas_log_text is provided: 0 parsed kernel lines for
    xeno_dsv41_csa2_q2h8_cuda.cu OR any stack_frame / spill_stores / spill_loads > 0

Classifies every config explicitly as GO, NO-GO, or FAIL without hiding regressions:
  - Any config slower than FP8 584 B/tok or Q4-SPEAR 368 B/tok (speedup < 1.0x)
    is classified as NO-GO (with ok=True if all correctness invariants pass).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

REQUIRED_TOP = (
    "status",
    "device",
    "compute_cap",
    "zero_copy",
    "layout",
    "bytes_per_tok",
    "ratio_vs_fp8_584b",
    "ratio_vs_q4_368b",
    "parity_with_mu_attn_cos",
    "parity_no_mu_attn_cos",
    "parity_pass",
    "configs",
    "lut_vs_analytical_duel",
)

REQUIRED_CFG = (
    "Hq",
    "T",
    "splits",
    "sparse",
    "n_active",
    "q2h8_256b_us",
    "q2h8_256b_eff_gbs",
    "q2h8_256b_raw_gbs",
)

REQUIRED_DUEL = (
    "layout",
    "n_tokens",
    "n_blocks_8d",
    "parity_tokens_checked",
    "duel_h8_max_abs_err",
    "duel_q2_max_abs_err",
    "duel_e8_max_abs_err",
    "duel_parity_pass",
    "h8_lut_2kib_us",
    "q2_lut256_half2_us",
    "e8_branchless_analytical_us",
    "h8_vs_q2_lut256_speedup_x",
    "lut_speedup_vs_analytical_x",
)

REQUIRED_REF_CFG = (
    "Hq",
    "T",
    "n_active",
    "fp8_584b_us",
    "q4_spear_368b_us",
)

Q2H8_KERNEL_NAMES = frozenset(
    (
        "xeno_csa2_q2h8_inc_seq_kernel",
        "xeno_csa2_q2h8_prepare_q_kernel",
        "xeno_csa2_q2h8_append_kernel",
        "xeno_csa2_q2h8_attend_splitk_kernel",
        "xeno_csa2_q2h8_merge_inv_fwht_kernel",
    )
)

_RE_COMPILING = re.compile(r"ptxas\s+info\s*:\s*Compiling\s+entry\s+function\s+'([^']+)'")
_RE_PROPS = re.compile(r"ptxas\s+info\s*:\s*Function\s+properties\s+for\s+(\S+)")
_RE_SPILL = re.compile(
    r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads"
)


def _is_strict_int(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, int)


def _is_finite_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(float(value))


def _is_q2h8_kernel(name: str) -> bool:
    return name in Q2H8_KERNEL_NAMES or "xeno_csa2_q2h8_" in name


def _parse_ptxas_log(log_text: str) -> Dict[str, Any]:
    kernels: List[Dict[str, Any]] = []
    ignored_count = 0
    current_kernel: Optional[str] = None
    current_in_scope = False

    for line in log_text.splitlines():
        m_comp = _RE_COMPILING.search(line)
        if m_comp:
            current_kernel = m_comp.group(1)
            current_in_scope = _is_q2h8_kernel(current_kernel)

        m_props = _RE_PROPS.search(line)
        if m_props:
            current_kernel = m_props.group(1).strip("'\"")
            current_in_scope = _is_q2h8_kernel(current_kernel)

        m_spill = _RE_SPILL.search(line)
        if m_spill and current_kernel is not None:
            stack_frame = int(m_spill.group(1))
            spill_stores = int(m_spill.group(2))
            spill_loads = int(m_spill.group(3))
            if current_in_scope:
                kernels.append(
                    {
                        "kernel": current_kernel,
                        "stack_frame": stack_frame,
                        "spill_stores": spill_stores,
                        "spill_loads": spill_loads,
                    }
                )
            else:
                ignored_count += 1
            current_kernel = None
            current_in_scope = False

    failures: List[str] = []
    if not kernels:
        failures.append(
            "ptxas log contained 0 parsed kernel lines for xeno_dsv41_csa2_q2h8_cuda.cu"
        )
    else:
        seen_names = {entry["kernel"] for entry in kernels}
        missing_kernels = sorted(Q2H8_KERNEL_NAMES - seen_names)
        if missing_kernels:
            failures.append(
                f"ptxas log missing required Q2H8 kernel(s): {missing_kernels}"
            )
    max_stack = 0
    max_stores = 0
    max_loads = 0
    for entry in kernels:
        sf = entry["stack_frame"]
        ss = entry["spill_stores"]
        sl = entry["spill_loads"]
        if sf > max_stack:
            max_stack = sf
        if ss > max_stores:
            max_stores = ss
        if sl > max_loads:
            max_loads = sl
        if sf > 0 or ss > 0 or sl > 0:
            failures.append(
                f"ptxas spill/stack in {entry['kernel']}: "
                f"stack_frame={sf}B, spill_stores={ss}B, spill_loads={sl}B"
            )

    return {
        "checked": True,
        "ok": len(failures) == 0,
        "kernel_count": len(kernels),
        "ignored_kernel_count": ignored_count,
        "max_stack_frame_bytes": max_stack,
        "max_spill_stores_bytes": max_stores,
        "max_spill_loads_bytes": max_loads,
        "kernels": kernels,
        "failures": failures,
    }


def _index_ref_kv(
    ref_kv_data: Dict[str, Any],
) -> Tuple[Optional[Dict[Tuple[int, int, int], Dict[str, Any]]], List[str]]:
    errors: List[str] = []
    if not isinstance(ref_kv_data, dict):
        return None, ["ref_kv_data must be a JSON object"]
    if "zero_copy" in ref_kv_data:
        if not _is_strict_int(ref_kv_data["zero_copy"]) or ref_kv_data["zero_copy"] != 0:
            errors.append(f"ref_kv_data zero_copy={ref_kv_data['zero_copy']!r} (must be integer 0)")
    ref_cfgs = ref_kv_data.get("configs")
    if not isinstance(ref_cfgs, list) or not ref_cfgs:
        errors.append("ref_kv_data.configs must be a non-empty list")
        return None, errors

    indexed: Dict[Tuple[int, int, int], Dict[str, Any]] = {}
    for idx, row in enumerate(ref_cfgs):
        if not isinstance(row, dict):
            errors.append(f"ref_kv_data.configs[{idx}] must be an object")
            continue
        missing = [k for k in REQUIRED_REF_CFG if k not in row]
        if missing:
            errors.append(f"ref_kv_data.configs[{idx}] missing field(s): {missing}")
            continue
        if not all(_is_strict_int(row[k]) and row[k] > 0 for k in ("Hq", "T", "n_active")):
            errors.append(f"ref_kv_data.configs[{idx}] has invalid Hq/T/n_active")
            continue
        fp8_us = row["fp8_584b_us"]
        q4_us = row["q4_spear_368b_us"]
        if not _is_finite_number(fp8_us) or float(fp8_us) <= 0.0:
            errors.append(f"ref_kv_data.configs[{idx}] invalid fp8_584b_us={fp8_us!r}")
            continue
        if not _is_finite_number(q4_us) or float(q4_us) <= 0.0:
            errors.append(f"ref_kv_data.configs[{idx}] invalid q4_spear_368b_us={q4_us!r}")
            continue
        key = (int(row["Hq"]), int(row["T"]), int(row["n_active"]))
        if key in indexed:
            errors.append(f"ref_kv_data contains duplicate config key {key}")
            continue
        indexed[key] = row
    return indexed, errors


def _extract_inline_speedup(
    cfg: Dict[str, Any],
    q2h8_us: float,
    speedup_keys: Tuple[str, ...],
    us_key: str,
    label: str,
) -> Tuple[Optional[float], Optional[float], Optional[str]]:
    base_us: Optional[float] = None
    if us_key in cfg:
        raw_us = cfg[us_key]
        if not _is_finite_number(raw_us) or float(raw_us) <= 0.0:
            return None, None, f"invalid {us_key}={raw_us!r}"
        base_us = float(raw_us)
    for key in speedup_keys:
        if key in cfg:
            raw_sp = cfg[key]
            if not _is_finite_number(raw_sp) or float(raw_sp) <= 0.0:
                return None, base_us, f"invalid {key}={raw_sp!r} for {label}"
            sp = float(raw_sp)
            if base_us is not None:
                computed = base_us / q2h8_us
                if abs(sp - computed) > 1e-2:
                    return None, base_us, f"{key}={sp:.6f} disagrees with computed {computed:.6f} (>1e-2)"
            return sp, base_us, None
    if base_us is not None:
        return base_us / q2h8_us, base_us, None
    return None, None, None


def _fmt_num(val: Optional[float], fmt: str, suffix: str = "") -> str:
    if val is None or not math.isfinite(val):
        return "-"
    return f"{val:{fmt}}{suffix}"


def _load_gb10_health() -> Any:
    health_path = Path(__file__).resolve().parent / "gb10_health.py"
    spec = importlib.util.spec_from_file_location("xeno_gb10_health", health_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to load gb10_health module from {health_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant not allowed: {token!r}")


def evaluate_csa2_q2h8_receipt(
    data: Dict[str, Any],
    *,
    ref_kv_data: Optional[Dict[str, Any]] = None,
    ptxas_log_text: Optional[str] = None,
    health_before: Optional[Dict[str, Any]] = None,
    health_after: Optional[Dict[str, Any]] = None,
    print_table: bool = True,
) -> Dict[str, Any]:
    """Validate a CSA2 Q2-H8 receipt dict against correctness, baseline, ptxas, and health invariants."""
    errors: List[str] = []
    verdicts: List[Dict[str, Any]] = []
    duel_summary: Optional[Dict[str, Any]] = None
    ptxas_summary: Optional[Dict[str, Any]] = None
    health_summary: Optional[Dict[str, Any]] = None

    def _emit_fail(msg: str) -> Dict[str, Any]:
        if print_table:
            print(f"FAIL: {msg}", file=sys.stderr)
        return {
            "ok": False,
            "go": 0,
            "nogo": 0,
            "fail": 1,
            "verdicts": verdicts,
            "duel": duel_summary,
            "ptxas": ptxas_summary,
            "health": health_summary,
            "error": msg,
        }

    if not isinstance(data, dict):
        return _emit_fail("receipt root must be a JSON object")

    missing_top = [k for k in REQUIRED_TOP if k not in data]
    if missing_top:
        return _emit_fail(f"missing top-level field(s): {missing_top}")

    zero_copy = data["zero_copy"]
    if not _is_strict_int(zero_copy) or zero_copy != 0:
        errors.append(f"GB10 rule violated: zero_copy={zero_copy!r} (must be integer 0)")

    bpt = data["bytes_per_tok"]
    if not _is_strict_int(bpt) or bpt != 256:
        errors.append(f"invalid bytes_per_tok={bpt!r} (expected integer 256)")

    top_float_fields = (
        "ratio_vs_fp8_584b",
        "ratio_vs_q4_368b",
        "parity_with_mu_attn_cos",
        "parity_no_mu_attn_cos",
    )
    for field in top_float_fields:
        if not _is_finite_number(data[field]):
            errors.append(f"non-finite or invalid top-level field {field}={data[field]!r}")

    if _is_strict_int(bpt) and bpt > 0:
        if _is_finite_number(data["ratio_vs_fp8_584b"]):
            exp_fp8 = float(bpt) / 584.0
            exp_fp8_inv = 584.0 / float(bpt)
            got_fp8 = float(data["ratio_vs_fp8_584b"])
            if min(abs(got_fp8 - exp_fp8), abs(got_fp8 - exp_fp8_inv)) > 1e-2:
                errors.append(
                    f"ratio_vs_fp8_584b={got_fp8:.6f} disagrees with {exp_fp8:.6f} (or {exp_fp8_inv:.6f})"
                )
        if _is_finite_number(data["ratio_vs_q4_368b"]):
            exp_q4 = float(bpt) / 368.0
            exp_q4_inv = 368.0 / float(bpt)
            got_q4 = float(data["ratio_vs_q4_368b"])
            if min(abs(got_q4 - exp_q4), abs(got_q4 - exp_q4_inv)) > 1e-2:
                errors.append(
                    f"ratio_vs_q4_368b={got_q4:.6f} disagrees with {exp_q4:.6f} (or {exp_q4_inv:.6f})"
                )

    parity_pass = data["parity_pass"]
    if not isinstance(parity_pass, bool) or parity_pass is not True:
        errors.append(f"parity_pass={parity_pass!r} (must be boolean true)")

    cos_mu = float(data["parity_with_mu_attn_cos"]) if _is_finite_number(data["parity_with_mu_attn_cos"]) else float("nan")
    cos_nomu = float(data["parity_no_mu_attn_cos"]) if _is_finite_number(data["parity_no_mu_attn_cos"]) else float("nan")
    if math.isfinite(cos_mu) and cos_mu < 0.99:
        errors.append(f"parity_with_mu_attn_cos={cos_mu:.6f} < 0.99")
    if math.isfinite(cos_mu) and math.isfinite(cos_nomu) and cos_mu <= cos_nomu:
        errors.append(
            f"parity_with_mu_attn_cos={cos_mu:.6f} <= parity_no_mu_attn_cos={cos_nomu:.6f}"
        )

    duel = data["lut_vs_analytical_duel"]
    if not isinstance(duel, dict):
        errors.append("lut_vs_analytical_duel must be a JSON object")
    else:
        missing_duel = [k for k in REQUIRED_DUEL if k not in duel]
        if missing_duel:
            errors.append(f"lut_vs_analytical_duel missing field(s): {missing_duel}")
        else:
            for k in ("n_tokens", "n_blocks_8d", "parity_tokens_checked"):
                if not _is_strict_int(duel[k]) or duel[k] <= 0:
                    errors.append(f"lut_vs_analytical_duel.{k}={duel[k]!r} (must be positive int)")
            duel_pass = duel["duel_parity_pass"]
            if not isinstance(duel_pass, bool) or duel_pass is not True:
                errors.append(f"lut_vs_analytical_duel.duel_parity_pass={duel_pass!r} (must be boolean true)")

            duel_err_fields = ("duel_h8_max_abs_err", "duel_q2_max_abs_err", "duel_e8_max_abs_err")
            duel_time_fields = ("h8_lut_2kib_us", "q2_lut256_half2_us", "e8_branchless_analytical_us")
            duel_ratio_fields = ("h8_vs_q2_lut256_speedup_x", "lut_speedup_vs_analytical_x")
            duel_nums_ok = True
            for k in duel_err_fields:
                if not _is_finite_number(duel[k]) or float(duel[k]) < 0.0:
                    errors.append(f"invalid lut_vs_analytical_duel.{k}={duel[k]!r}")
                    duel_nums_ok = False
            for k in duel_time_fields:
                if not _is_finite_number(duel[k]) or float(duel[k]) <= 0.0:
                    errors.append(f"non-finite or non-positive lut_vs_analytical_duel.{k}={duel[k]!r}")
                    duel_nums_ok = False
            for k in duel_ratio_fields:
                if not _is_finite_number(duel[k]) or float(duel[k]) <= 0.0:
                    errors.append(f"non-finite or non-positive lut_vs_analytical_duel.{k}={duel[k]!r}")
                    duel_nums_ok = False

            if duel_nums_ok:
                h8_us = float(duel["h8_lut_2kib_us"])
                q2_us = float(duel["q2_lut256_half2_us"])
                e8_us = float(duel["e8_branchless_analytical_us"])
                decl_h8_q2 = float(duel["h8_vs_q2_lut256_speedup_x"])
                decl_lut_e8 = float(duel["lut_speedup_vs_analytical_x"])
                comp_h8_q2 = q2_us / h8_us
                comp_h8_e8 = e8_us / h8_us
                comp_q2_e8 = e8_us / q2_us
                if abs(decl_h8_q2 - comp_h8_q2) > 1e-2:
                    errors.append(
                        f"lut_vs_analytical_duel.h8_vs_q2_lut256_speedup_x={decl_h8_q2:.6f} "
                        f"disagrees with computed q2/h8={comp_h8_q2:.6f} (>1e-2)"
                    )
                if min(abs(decl_lut_e8 - comp_h8_e8), abs(decl_lut_e8 - comp_q2_e8)) > 1e-2:
                    errors.append(
                        f"lut_vs_analytical_duel.lut_speedup_vs_analytical_x={decl_lut_e8:.6f} "
                        f"disagrees with computed e8/h8={comp_h8_e8:.6f} or e8/q2={comp_q2_e8:.6f} (>1e-2)"
                    )
                duel_summary = {
                    "layout": str(duel["layout"]),
                    "n_tokens": int(duel["n_tokens"]),
                    "n_blocks_8d": int(duel["n_blocks_8d"]),
                    "parity_tokens_checked": int(duel["parity_tokens_checked"]),
                    "duel_parity_pass": duel_pass is True,
                    "duel_h8_max_abs_err": float(duel["duel_h8_max_abs_err"]),
                    "duel_q2_max_abs_err": float(duel["duel_q2_max_abs_err"]),
                    "duel_e8_max_abs_err": float(duel["duel_e8_max_abs_err"]),
                    "h8_lut_2kib_us": h8_us,
                    "q2_lut256_half2_us": q2_us,
                    "e8_branchless_analytical_us": e8_us,
                    "h8_vs_q2_lut256_speedup_x": decl_h8_q2,
                    "lut_speedup_vs_analytical_x": decl_lut_e8,
                    "e8_vs_q2_lut256_ratio_x": comp_q2_e8,
                    "computed_h8_vs_q2_lut256_x": comp_h8_q2,
                    "computed_h8_vs_e8_x": comp_h8_e8,
                }

    ref_map: Optional[Dict[Tuple[int, int, int], Dict[str, Any]]] = None
    if ref_kv_data is not None:
        ref_map, ref_errors = _index_ref_kv(ref_kv_data)
        errors.extend(ref_errors)
        if isinstance(ref_kv_data, dict):
            if "device" in ref_kv_data and ref_kv_data["device"] != data["device"]:
                errors.append(
                    f"ref_kv device mismatch: receipt={data['device']!r} vs ref_kv={ref_kv_data['device']!r}"
                )
            if "compute_cap" in ref_kv_data and ref_kv_data["compute_cap"] != data["compute_cap"]:
                errors.append(
                    f"ref_kv compute_cap mismatch: receipt={data['compute_cap']!r} vs ref_kv={ref_kv_data['compute_cap']!r}"
                )

    if ptxas_log_text is not None:
        ptxas_summary = _parse_ptxas_log(ptxas_log_text)
        if not ptxas_summary["ok"]:
            errors.extend(ptxas_summary["failures"])

    if health_before is not None or health_after is not None:
        if health_before is None or health_after is None:
            msg = "both health_before and health_after must be supplied together"
            health_summary = {
                "ok": False,
                "roles": [],
                "checks": {},
                "errors": [msg],
            }
            errors.append(f"health: {msg}")
        else:
            try:
                health_mod = _load_gb10_health()
                health_summary = health_mod.evaluate_gb10_health(health_before, health_after)
            except Exception as exc:  # fail-closed on loader or evaluator failure
                msg = f"gb10_health evaluation failed: {exc}"
                health_summary = {
                    "ok": False,
                    "roles": [],
                    "checks": {},
                    "errors": [msg],
                }
            if not health_summary.get("ok", False):
                for h_err in health_summary.get("errors", ["health check failed"]):
                    errors.append(f"health: {h_err}")

    configs = data["configs"]
    go_count = 0
    nogo_count = 0
    fail_rows = 0

    if not isinstance(configs, list) or not configs:
        errors.append("configs must be a non-empty list")
    else:
        for idx, cfg in enumerate(configs):
            if not isinstance(cfg, dict):
                errors.append(f"configs[{idx}] must be an object")
                fail_rows += 1
                continue
            missing_cfg = [k for k in REQUIRED_CFG if k not in cfg]
            if missing_cfg:
                errors.append(f"configs[{idx}] missing field(s): {missing_cfg}")
                fail_rows += 1
                continue
            ints_ok = all(_is_strict_int(cfg[k]) and cfg[k] > 0 for k in ("Hq", "T", "splits", "n_active"))
            sparse_ok = isinstance(cfg["sparse"], bool)
            q2h8_us_raw = cfg["q2h8_256b_us"]
            eff_gbs_raw = cfg["q2h8_256b_eff_gbs"]
            raw_gbs_raw = cfg["q2h8_256b_raw_gbs"]
            nums_ok = (
                _is_finite_number(q2h8_us_raw)
                and float(q2h8_us_raw) > 0.0
                and _is_finite_number(eff_gbs_raw)
                and float(eff_gbs_raw) >= 0.0
                and _is_finite_number(raw_gbs_raw)
                and float(raw_gbs_raw) >= 0.0
            )
            if not (ints_ok and sparse_ok and nums_ok):
                errors.append(f"configs[{idx}] has invalid or non-finite field(s)")
                fail_rows += 1
                verdicts.append(
                    {
                        "Hq": cfg.get("Hq"),
                        "T": cfg.get("T"),
                        "splits": cfg.get("splits"),
                        "sparse": cfg.get("sparse"),
                        "n_active": cfg.get("n_active"),
                        "verdict": "FAIL",
                        "reason": "invalid_or_non_finite_config",
                    }
                )
                continue

            hq = int(cfg["Hq"])
            t_len = int(cfg["T"])
            splits = int(cfg["splits"])
            sparse = bool(cfg["sparse"])
            n_active = int(cfg["n_active"])
            q2h8_us = float(q2h8_us_raw)
            eff_gbs = float(eff_gbs_raw)
            raw_gbs = float(raw_gbs_raw)

            fp8_us: Optional[float] = None
            q4_us: Optional[float] = None
            fp8_sp: Optional[float] = None
            q4_sp: Optional[float] = None
            row_err: Optional[str] = None

            if ref_kv_data is not None:
                key = (hq, t_len, n_active)
                ref_row = ref_map.get(key) if ref_map is not None else None
                if ref_row is None:
                    row_err = f"no matching ref_kv config for (Hq={hq}, T={t_len}, n_active={n_active})"
                elif "sparse" in ref_row and isinstance(ref_row["sparse"], bool) and ref_row["sparse"] != sparse:
                    row_err = f"sparse flag mismatch for {key}: q2h8={sparse} vs ref_kv={ref_row['sparse']}"
                elif "splits" in ref_row and _is_strict_int(ref_row["splits"]) and ref_row["splits"] != splits:
                    row_err = f"splits mismatch for {key}: q2h8={splits} vs ref_kv={ref_row['splits']}"
                else:
                    fp8_us = float(ref_row["fp8_584b_us"])
                    q4_us = float(ref_row["q4_spear_368b_us"])
                    fp8_sp = fp8_us / q2h8_us
                    q4_sp = q4_us / q2h8_us
            else:
                fp8_sp, fp8_us, e_fp8 = _extract_inline_speedup(
                    cfg,
                    q2h8_us,
                    ("speedup_vs_fp8_x", "fp8_speedup_x"),
                    "fp8_584b_us",
                    "FP8",
                )
                q4_sp, q4_us, e_q4 = _extract_inline_speedup(
                    cfg,
                    q2h8_us,
                    ("speedup_vs_q4_x", "q4_speedup_x"),
                    "q4_spear_368b_us",
                    "Q4-SPEAR",
                )
                if e_fp8 or e_q4:
                    row_err = "; ".join(x for x in (e_fp8, e_q4) if x)

            if row_err is not None:
                errors.append(f"configs[{idx}]: {row_err}")
                verdict = "FAIL"
                reason = row_err
                fail_rows += 1
            elif fp8_sp is None and q4_sp is None:
                verdict = "NO-GO"
                reason = "no_baseline_ref"
                nogo_count += 1
            elif fp8_sp is not None and fp8_sp < 1.0 and q4_sp is not None and q4_sp < 1.0:
                verdict = "NO-GO"
                reason = "slower_than_fp8_and_q4_spear"
                nogo_count += 1
            elif fp8_sp is not None and fp8_sp < 1.0:
                verdict = "NO-GO"
                reason = "slower_than_fp8"
                nogo_count += 1
            elif q4_sp is not None and q4_sp < 1.0:
                verdict = "NO-GO"
                reason = "slower_than_q4_spear"
                nogo_count += 1
            elif fp8_sp is None:
                verdict = "NO-GO"
                reason = "missing_fp8_baseline"
                nogo_count += 1
            elif q4_sp is None:
                verdict = "NO-GO"
                reason = "missing_q4_baseline"
                nogo_count += 1
            else:
                verdict = "GO"
                reason = "beats_or_matches_fp8_and_q4_spear"
                go_count += 1

            verdicts.append(
                {
                    "Hq": hq,
                    "T": t_len,
                    "splits": splits,
                    "sparse": sparse,
                    "n_active": n_active,
                    "q2h8_256b_us": q2h8_us,
                    "q2h8_256b_eff_gbs": eff_gbs,
                    "q2h8_256b_raw_gbs": raw_gbs,
                    "fp8_584b_us": fp8_us,
                    "q4_spear_368b_us": q4_us,
                    "speedup_vs_fp8_x": fp8_sp,
                    "speedup_vs_q4_x": q4_sp,
                    "verdict": verdict,
                    "reason": reason,
                }
            )

    hard_fail = len(errors) > 0 or fail_rows > 0

    if print_table:
        for err in errors:
            print(f"FAIL: {err}", file=sys.stderr)
        ratio_fp8 = float(data["ratio_vs_fp8_584b"]) if _is_finite_number(data["ratio_vs_fp8_584b"]) else float("nan")
        ratio_q4 = float(data["ratio_vs_q4_368b"]) if _is_finite_number(data["ratio_vs_q4_368b"]) else float("nan")
        print(
            f"=== CSA2 Q2-H8 Receipt: {data['device']} (sm_{data['compute_cap']}) | "
            f"status={data['status']} | zero_copy={data['zero_copy']} | "
            f"{data['bytes_per_tok']} B/tok ({ratio_fp8:.4f}x FP8, {ratio_q4:.4f}x Q4) ==="
        )
        print(
            f"Parity: with_mu_cos={cos_mu:.6f} no_mu_cos={cos_nomu:.6f} "
            f"parity_pass={data['parity_pass']}"
        )
        print(
            f"{'Config (Hq/T/act/sp)':<24} {'Q2H8 us':>9} {'eff-GB/s':>9} {'raw-GB/s':>9} "
            f"{'FP8 us':>9} {'vs FP8':>8} {'Q4 us':>9} {'vs Q4':>8} {'Verdict':>7}  Reason"
        )
        print("-" * 124)
        for v in verdicts:
            if "q2h8_256b_us" not in v:
                print(f"{str(v.get('Hq')):<24} {'-':>9} {'-':>9} {'-':>9} {'-':>9} {'-':>8} {'-':>9} {'-':>8} {v['verdict']:>7}  {v['reason']}")
                continue
            sp_tag = "S" if v["sparse"] else "D"
            cfg_label = f"{v['Hq']}/{v['T']}/{v['n_active']}/{sp_tag}"
            print(
                f"{cfg_label:<24} {v['q2h8_256b_us']:9.3f} {v['q2h8_256b_eff_gbs']:9.3f} "
                f"{v['q2h8_256b_raw_gbs']:9.3f} {_fmt_num(v['fp8_584b_us'], '9.3f'):>9} "
                f"{_fmt_num(v['speedup_vs_fp8_x'], '7.3f', 'x'):>8} "
                f"{_fmt_num(v['q4_spear_368b_us'], '9.3f'):>9} "
                f"{_fmt_num(v['speedup_vs_q4_x'], '7.3f', 'x'):>8} "
                f"{v['verdict']:>7}  {v['reason']}"
            )
        if duel_summary is not None:
            print("-" * 124)
            print(
                "3-Way Duel "
                f"({duel_summary['layout']}, {duel_summary['n_tokens']} tok / {duel_summary['n_blocks_8d']} 8D blocks, "
                f"parity_pass={duel_summary['duel_parity_pass']}): "
                f"Q2-H8 2 KiB LUT={duel_summary['h8_lut_2kib_us']:.3f} us | "
                f"Q2-LUT256-half2={duel_summary['q2_lut256_half2_us']:.3f} us | "
                f"E8-240 branchless={duel_summary['e8_branchless_analytical_us']:.3f} us"
            )
            print(
                "Duel Ratios: "
                f"H8 vs Q2-LUT256-half2={duel_summary['h8_vs_q2_lut256_speedup_x']:.4f}x | "
                f"H8 vs E8-240={duel_summary['lut_speedup_vs_analytical_x']:.4f}x | "
                f"Q2-LUT256-half2 vs E8-240={duel_summary['e8_vs_q2_lut256_ratio_x']:.4f}x | "
                f"max_abs_err(h8/q2/e8)="
                f"{duel_summary['duel_h8_max_abs_err']:.2e}/"
                f"{duel_summary['duel_q2_max_abs_err']:.2e}/"
                f"{duel_summary['duel_e8_max_abs_err']:.2e}"
            )
        if ptxas_summary is not None:
            print("-" * 124)
            ptx_status = "PASS" if ptxas_summary["ok"] else "FAIL"
            print(
                f"ptxas audit [{ptx_status}]: kernels={ptxas_summary['kernel_count']} "
                f"(ignored_other={ptxas_summary['ignored_kernel_count']}) "
                f"max_stack={ptxas_summary['max_stack_frame_bytes']}B "
                f"max_spill_stores={ptxas_summary['max_spill_stores_bytes']}B "
                f"max_spill_loads={ptxas_summary['max_spill_loads_bytes']}B"
            )
            for k in ptxas_summary["kernels"]:
                print(
                    f"  - {k['kernel']}: stack={k['stack_frame']}B, "
                    f"spill_stores={k['spill_stores']}B, spill_loads={k['spill_loads']}B"
                )
        if health_summary is not None:
            print("-" * 124)
            h_status = "PASS" if health_summary.get("ok") else "FAIL"
            print(
                f"GB10 health [{h_status}]: roles={health_summary.get('roles', [])} "
                f"errors={len(health_summary.get('errors', []))}"
            )
        print("-" * 124)
        print(f"SUMMARY: GO={go_count} NO-GO={nogo_count} FAIL={1 if hard_fail else 0}")

    result: Dict[str, Any] = {
        "ok": not hard_fail,
        "go": go_count,
        "nogo": nogo_count,
        "fail": 1 if hard_fail else 0,
        "verdicts": verdicts,
        "duel": duel_summary,
        "ptxas": ptxas_summary,
        "health": health_summary,
    }
    if errors:
        result["error"] = "; ".join(errors)
    return result


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate a CSA2 (448+64) Q2-H8-HADAMARD 256 B/tok GPU JSON receipt."
    )
    parser.add_argument("receipt", type=Path, help="Path to q2h8 JSON receipt")
    parser.add_argument(
        "--ref-kv",
        type=Path,
        default=None,
        help="Optional baseline receipt JSON from bench_dsv41_csa2_kv_cuda",
    )
    parser.add_argument(
        "--ptxas-log",
        type=Path,
        default=None,
        help="Optional nvcc -Xptxas=-v log for xeno_dsv41_csa2_q2h8_cuda.cu",
    )
    parser.add_argument(
        "--health-before",
        type=Path,
        default=None,
        help="Optional gb10_health.py before snapshot JSON (requires --health-after)",
    )
    parser.add_argument(
        "--health-after",
        type=Path,
        default=None,
        help="Optional gb10_health.py after snapshot JSON (requires --health-before)",
    )
    args = parser.parse_args(argv)

    try:
        data = json.loads(args.receipt.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
        ref_kv_data = (
            json.loads(args.ref_kv.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
            if args.ref_kv is not None
            else None
        )
        ptxas_log_text = (
            args.ptxas_log.read_text(encoding="utf-8")
            if args.ptxas_log is not None
            else None
        )
        health_before = (
            json.loads(args.health_before.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
            if args.health_before is not None
            else None
        )
        health_after = (
            json.loads(args.health_after.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
            if args.health_after is not None
            else None
        )
    except (OSError, ValueError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1

    if (args.health_before is None) != (args.health_after is None):
        print("FAIL: both --health-before and --health-after must be supplied together", file=sys.stderr)
        return 1

    res = evaluate_csa2_q2h8_receipt(
        data,
        ref_kv_data=ref_kv_data,
        ptxas_log_text=ptxas_log_text,
        health_before=health_before,
        health_after=health_after,
        print_table=True,
    )
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
