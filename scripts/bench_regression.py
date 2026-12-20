#!/usr/bin/env python3
"""Compare two benchmark runs and report speed regressions beyond a budget.

The Benchmarks workflow archives every raw log under ``runs/<run_id>/`` on the
``bench-data`` branch. This tool diffs the current run against the previous one
using only the stable, machine-parseable metrics XENO itself owns: ``XPv4=%7.3f ms``
and ``Speedup=%6.2fx`` lines of the XPv4 benchmarks, plus the machine-stable
T3-vs-base-243 pack/unpack ratios printed by ``benchmarks/bench_t3.c``
(absolute MB/s there is machine-dependent and never compared).

Honest by construction:
- runs from different CPUs are not compared (the runner can change silently);
- a metric missing on one side is reported, never assumed;
- the exit code is non-zero only for a regression beyond ``--budget``.

Usage:
  python scripts/bench_regression.py --current /tmp/bench-results --previous /tmp/prev/runs/123
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

_MS = re.compile(r"XPv4=\s*([0-9.]+)\s*ms")
_SPEEDUP = re.compile(r"Speedup=\s*([0-9.]+)x")
_MODEL = re.compile(r"Model name:\s*(.+)")
_T3PACK = re.compile(r"base-243 is\s+([0-9.]+)x faster to pack")
_T3UNPACK = re.compile(r"faster to pack,\s*([0-9.]+)x to unpack")


def _key(line: str) -> str:
    """Stable identity of a metric line: the text before the first metric."""
    head = line.split("XPv4=")[0]
    return re.sub(r"\s+", " ", head).strip(" :|")


def parse_metrics(text: str) -> dict[str, dict[str, float]]:
    """Extract {key: {'ms': float, 'speedup': float}} from benchmark output."""
    metrics: dict[str, dict[str, float]] = {}
    for line in text.splitlines():
        mp, mu = _T3PACK.search(line), _T3UNPACK.search(line)
        if mp or mu:
            # bench_t3: only the T3-vs-base-243 ratios are stable across machines
            # (the bench header says so); absolute MB/s is machine-dependent and
            # is deliberately not asserted.
            if mp:
                metrics.setdefault("bench_t3_pack_ratio", {})["ratio"] = float(mp.group(1))
            if mu:
                metrics.setdefault("bench_t3_unpack_ratio", {})["ratio"] = float(mu.group(1))
            continue
        ms = _MS.search(line)
        sp = _SPEEDUP.search(line)
        if not ms and not sp:
            continue
        key = _key(line)
        if not key:
            continue
        entry = metrics.setdefault(key, {})
        if ms:
            entry["ms"] = float(ms.group(1))
        if sp:
            entry["speedup"] = float(sp.group(1))
    return metrics


def parse_model(text: str) -> str | None:
    m = _MODEL.search(text)
    return m.group(1).strip() if m else None


def compare(
    current: dict[str, dict[str, float]],
    previous: dict[str, dict[str, float]],
    budget: float = 0.25,
) -> list[tuple[str, str, float, float, float, str]]:
    """Return (key, metric, prev, cur, ratio, status) rows; ratio > 1 is slower.

    For ``ms`` and the bench_t3 ``ratio`` a value ratio > 1 + budget is a
    REGRESSION; for ``speedup`` a ratio below 1 / (1 + budget) is one.
    Everything else is OK or MISSING.
    """
    rows = []
    for key in sorted(set(current) | set(previous)):
        cur, prev = current.get(key, {}), previous.get(key, {})
        for metric in ("ms", "speedup", "ratio"):
            if metric not in cur or metric not in prev:
                if metric in cur or metric in prev:
                    rows.append((key, metric, prev.get(metric, float("nan")),
                                 cur.get(metric, float("nan")), float("nan"), "MISSING"))
                continue
            ratio = cur[metric] / prev[metric] if prev[metric] else float("inf")
            if metric == "speedup":
                bad = ratio < 1 / (1 + budget)
            else:
                # ms and bench_t3 ratios: higher is worse (slower / base-243
                # relatively faster means the T3 codec regressed)
                bad = ratio > 1 + budget
            rows.append((key, metric, prev[metric], cur[metric], ratio,
                         "REGRESSION" if bad else "OK"))
    return rows


def _read_dir(path: Path) -> tuple[dict[str, dict[str, float]], str | None]:
    metrics: dict[str, dict[str, float]] = {}
    model = None
    for f in sorted(path.glob("*.txt")):
        text = f.read_text(encoding="utf-8", errors="replace")
        model = model or parse_model(text)
        for key, entry in parse_metrics(text).items():
            metrics.setdefault(key, {}).update(entry)
    return metrics, model


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--current", type=Path, required=True)
    ap.add_argument("--previous", type=Path, required=True)
    ap.add_argument("--budget", type=float, default=0.25, help="allowed slowdown (0.25 = 25%%)")
    cfg = ap.parse_args(argv)

    cur, cur_model = _read_dir(cfg.current)
    prev, prev_model = _read_dir(cfg.previous)
    if cur_model and prev_model and cur_model != prev_model:
        print(f"SKIP: different CPUs ({prev_model!r} -> {cur_model!r}); no comparison")
        return 0
    if not cur or not prev:
        print(f"SKIP: no metrics to compare (current={len(cur)}, previous={len(prev)})")
        return 0

    regressions = 0
    for key, metric, p, c, ratio, status in compare(cur, prev, cfg.budget):
        if status == "OK" and ratio == 1.0:
            continue
        print(f"{status:10s} {key[:48]:48s} {metric:7s} {p:9.3f} -> {c:9.3f}  x{ratio:6.2f}")
        regressions += status == "REGRESSION"
    print(f"\n{regressions} regression(s) beyond a {cfg.budget * 100:.0f}% budget")
    return 1 if regressions else 0


if __name__ == "__main__":
    sys.exit(main())
