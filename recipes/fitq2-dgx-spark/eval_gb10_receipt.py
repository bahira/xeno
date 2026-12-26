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


def evaluate_receipt(data: Dict[str, Any], *, print_table: bool = True) -> Dict[str, Any]:
    """Validate a GB10 receipt dict (or wrapper dict with `gb10_receipt`)."""
    receipt = data["gb10_receipt"] if isinstance(data.get("gb10_receipt"), dict) else data

    missing_top = [k for k in REQUIRED_TOP if k not in receipt]
    if missing_top:
        msg = f"FAIL: missing top-level field(s): {missing_top}"
        if print_table:
            print(msg, file=sys.stderr)
        return {"ok": False, "error": msg, "go": 0, "nogo": 0, "fail": 1, "verdicts": []}

    hard_fail = not bool(receipt["pass"])
    if int(receipt["zero_copy"]) != 0:
        hard_fail = True
        if print_table:
            print(
                f"FAIL: GB10 rule violated (zero_copy={receipt['zero_copy']}; must be 0)",
                file=sys.stderr,
            )

    peak = float(receipt.get("peak_gbs_ref", 273.0))
    go_count = 0
    nogo_count = 0
    fail_rows = 0
    verdicts = []

    if print_table:
        print(
            f"=== GB10 Receipt: {receipt['gpu']} ({receipt['sm']}) | "
            f"backend={receipt['backend']} | zero_copy={receipt['zero_copy']} | "
            f"free={float(receipt['free_mib']):.1f} / {float(receipt['total_mib']):.1f} MiB ==="
        )
        print(
            f"{'Workload':<30} {'Base ms':>9} {'Opt ms':>9} {'Speedup':>8} "
            f"{'eff-GB/s':>9} {'%273':>6} {'Err':>9} {'Verdict':>7}"
        )
        print("-" * 96)

    workloads = receipt["workloads"]
    if not isinstance(workloads, list):
        msg = "FAIL: workloads must be a list"
        if print_table:
            print(msg, file=sys.stderr)
        return {"ok": False, "error": msg, "go": 0, "nogo": 0, "fail": 1, "verdicts": []}

    for row in workloads:
        missing_row = [k for k in REQUIRED_ROW if k not in row]
        if missing_row:
            msg = f"FAIL: workload missing field(s) {missing_row}: {row}"
            if print_table:
                print(msg, file=sys.stderr)
            return {"ok": False, "error": msg, "go": go_count, "nogo": nogo_count, "fail": fail_rows + 1, "verdicts": verdicts}

        name = str(row["name"])
        base_ms = float(row["base_ms"])
        opt_ms = float(row["opt_ms"])
        sp = float(row["speedup"])
        gbs = float(row["eff_gbs"])
        err = float(row["max_err"])
        mm = int(row["mismatches"])
        fn = int(row["false_neg"])
        bound = row.get("max_err_bound")
        pct = (gbs / peak * 100.0) if peak > 0 else 0.0

        finite_ok = all(math.isfinite(v) for v in (base_ms, opt_ms, sp, gbs, err))
        bound_ok = True
        if bound is not None:
            bf = float(bound)
            bound_ok = math.isfinite(bf) and err <= bf

        exact_ok = row["status"] == "OK" and finite_ok and bound_ok and mm == 0 and fn == 0
        if not exact_ok:
            verdict = "FAIL"
            hard_fail = True
            fail_rows += 1
        elif sp >= 1.05:
            verdict = "GO"
            go_count += 1
        else:
            verdict = "NO-GO"
            nogo_count += 1

        verdicts.append({"name": name, "verdict": verdict, "speedup": sp, "max_err": err})
        if print_table:
            print(
                f"{name:<30} {base_ms:9.4f} {opt_ms:9.4f} {sp:7.2f}x "
                f"{gbs:9.2f} {pct:5.1f}% {err:9.2e} {verdict:>7}"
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
    data = json.loads(path.read_text(encoding="utf-8"))
    res = evaluate_receipt(data, print_table=True)
    return 0 if res["ok"] else 1


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: python3 recipes/fitq2-dgx-spark/eval_gb10_receipt.py <receipt.json>", file=sys.stderr)
        return 2
    return evaluate_file(Path(sys.argv[1]))


if __name__ == "__main__":
    raise SystemExit(main())
