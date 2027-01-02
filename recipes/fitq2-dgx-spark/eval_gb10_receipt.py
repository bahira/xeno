#!/usr/bin/env python3
"""Evaluate a DGX Spark (GB10 sm_121) JSON receipt with strict GO / NO-GO / FAIL verdicts.

Provenance: adapted from bahira/superspear@5956f33 scripts/eval-gb10-receipt.py.

Hard-fails (exit 1) on:
  - missing required schema fields or non-true `pass`
  - violation of GB10 staging rule (`zero_copy != 0`)
  - any `mismatches > 0` or `false_neg > 0`
  - non-finite `base_ms` / `opt_ms` / `speedup` / `eff_gbs` / `max_err`
  - `max_err > max_err_bound` (when `max_err_bound` is provided)

Classifies passing workloads with `speedup >= 1.05x` as `GO`, otherwise `NO-GO`
without hiding non-gains.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any, Dict

REQUIRED_TOP = ("backend", "gpu", "sm", "zero_copy", "free_mib", "total_mib", "workloads", "pass")
REQUIRED_ROW = (
    "name",
    "status",
    "base_ms",
    "opt_ms",
    "speedup",
    "eff_gbs",
    "max_err",
    "mismatches",
    "false_neg",
)


def _is_strict_int(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, int)


def _is_finite_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(float(value))


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant not allowed: {token!r}")


def evaluate_receipt(data: Dict[str, Any], *, print_table: bool = True) -> Dict[str, Any]:
    """Validate a GB10 receipt dict (or wrapper dict with `gb10_receipt`)."""
    if not isinstance(data, dict):
        msg = "FAIL: receipt root must be a JSON object"
        if print_table:
            print(msg, file=sys.stderr)
        return {"ok": False, "error": msg, "go": 0, "nogo": 0, "fail": 1, "verdicts": []}
    receipt = data["gb10_receipt"] if isinstance(data.get("gb10_receipt"), dict) else data

    missing_top = [k for k in REQUIRED_TOP if k not in receipt]
    if missing_top:
        msg = f"FAIL: missing top-level field(s): {missing_top}"
        if print_table:
            print(msg, file=sys.stderr)
        return {"ok": False, "error": msg, "go": 0, "nogo": 0, "fail": 1, "verdicts": []}

    hard_fail = not isinstance(receipt["pass"], bool) or receipt["pass"] is not True
    if not _is_strict_int(receipt["zero_copy"]) or receipt["zero_copy"] != 0:
        hard_fail = True
        if print_table:
            print(
                f"FAIL: GB10 rule violated (zero_copy={receipt['zero_copy']!r}; must be integer 0)",
                file=sys.stderr,
            )

    peak_raw = receipt.get("peak_gbs_ref", 273.0)
    peak = float(peak_raw) if _is_finite_number(peak_raw) else 0.0
    if not _is_finite_number(receipt["free_mib"]) or not _is_finite_number(receipt["total_mib"]):
        hard_fail = True
    go_count = 0
    nogo_count = 0
    fail_rows = 0
    verdicts = []

    workloads = receipt["workloads"]
    if not isinstance(workloads, list) or len(workloads) == 0:
        msg = "FAIL: workloads must be a non-empty list"
        if print_table:
            print(msg, file=sys.stderr)
        return {"ok": False, "error": msg, "go": 0, "nogo": 0, "fail": 1, "verdicts": []}

    if print_table:
        free_disp = float(receipt["free_mib"]) if _is_finite_number(receipt["free_mib"]) else float("nan")
        tot_disp = float(receipt["total_mib"]) if _is_finite_number(receipt["total_mib"]) else float("nan")
        print(
            f"=== GB10 Receipt: {receipt['gpu']} ({receipt['sm']}) | "
            f"backend={receipt['backend']} | zero_copy={receipt['zero_copy']} | "
            f"free={free_disp:.1f} / {tot_disp:.1f} MiB ==="
        )
        print(
            f"{'Workload':<30} {'Base ms':>9} {'Opt ms':>9} {'Speedup':>8} "
            f"{'eff-GB/s':>9} {'%273':>6} {'Err':>9} {'Verdict':>7}"
        )
        print("-" * 96)

    for row in workloads:
        if not isinstance(row, dict):
            msg = f"FAIL: workload entry must be an object: {row!r}"
            if print_table:
                print(msg, file=sys.stderr)
            return {"ok": False, "error": msg, "go": go_count, "nogo": nogo_count, "fail": fail_rows + 1, "verdicts": verdicts}
        missing_row = [k for k in REQUIRED_ROW if k not in row]
        if missing_row:
            msg = f"FAIL: workload missing field(s) {missing_row}: {row}"
            if print_table:
                print(msg, file=sys.stderr)
            return {"ok": False, "error": msg, "go": go_count, "nogo": nogo_count, "fail": fail_rows + 1, "verdicts": verdicts}

        name = str(row["name"])
        kind = str(row.get("kind", "bench"))
        mm_raw = row["mismatches"]
        fn_raw = row["false_neg"]
        ints_ok = _is_strict_int(mm_raw) and _is_strict_int(fn_raw)
        mm = int(mm_raw) if ints_ok else -1
        fn = int(fn_raw) if ints_ok else -1

        nums_ok = all(
            _is_finite_number(row[k])
            for k in ("base_ms", "opt_ms", "speedup", "eff_gbs")
        )
        err_raw = row["max_err"]
        err_checked = err_raw is not None
        err_ok = (not err_checked) or (_is_finite_number(err_raw) and float(err_raw) >= 0.0)
        base_ms = float(row["base_ms"]) if _is_finite_number(row["base_ms"]) else float("nan")
        opt_ms = float(row["opt_ms"]) if _is_finite_number(row["opt_ms"]) else float("nan")
        sp = float(row["speedup"]) if _is_finite_number(row["speedup"]) else float("nan")
        gbs = float(row["eff_gbs"]) if _is_finite_number(row["eff_gbs"]) else float("nan")
        err = float(err_raw) if (err_checked and _is_finite_number(err_raw)) else float("nan")
        bound = row.get("max_err_bound")
        pct = (gbs / peak * 100.0) if (peak > 0 and math.isfinite(gbs)) else 0.0

        range_ok = nums_ok and gbs >= 0.0 and err_ok
        if kind == "parity":
            range_ok = range_ok and base_ms >= 0.0 and opt_ms >= 0.0 and sp >= 0.0
        else:
            range_ok = range_ok and base_ms > 0.0 and opt_ms > 0.0 and sp > 0.0

        bound_ok = True
        if bound is not None:
            if not _is_finite_number(bound) or float(bound) < 0.0:
                bound_ok = False
            elif not err_checked:
                bound_ok = False
            else:
                bound_ok = math.isfinite(err) and err <= float(bound)

        exact_ok = (
            row["status"] in ("OK", "PASS")
            and ints_ok
            and range_ok
            and bound_ok
            and mm == 0
            and fn == 0
        )
        if not exact_ok:
            verdict = "FAIL"
            hard_fail = True
            fail_rows += 1
        elif kind == "parity":
            verdict = "PASS"
        elif sp >= 1.05:
            verdict = "GO"
            go_count += 1
        else:
            verdict = "NO-GO"
            nogo_count += 1

        verdicts.append({"name": name, "verdict": verdict, "speedup": sp, "max_err": None if not err_checked else err})
        if print_table:
            err_disp = f"{err:9.2e}" if (err_checked and math.isfinite(err)) else f"{'N/A':>9}"
            print(
                f"{name:<30} {base_ms:9.4f} {opt_ms:9.4f} {sp:7.2f}x "
                f"{gbs:9.2f} {pct:5.1f}% {err_disp} {verdict:>7}"
            )

    if print_table:
        print("-" * 96)
        print(f"SUMMARY: GO={go_count} NO-GO={nogo_count} FAIL={1 if hard_fail else 0}")

    return {
        "ok": not hard_fail,
        "go": go_count,
        "nogo": nogo_count,
        "fail": 1 if hard_fail else 0,
        "verdicts": verdicts,
    }


def evaluate_file(path: Path) -> int:
    try:
        data = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
    except ValueError as exc:
        print(f"FAIL: invalid JSON receipt: {exc}", file=sys.stderr)
        return 1
    res = evaluate_receipt(data, print_table=True)
    return 0 if res["ok"] else 1


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: python3 recipes/fitq2-dgx-spark/eval_gb10_receipt.py <receipt.json>", file=sys.stderr)
        return 2
    return evaluate_file(Path(sys.argv[1]))


if __name__ == "__main__":
    raise SystemExit(main())
