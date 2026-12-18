#!/usr/bin/env python3
"""SSS-D3: every archived claim must be self-describing, in range and unique.

Reads docs/data/claims_*.json (see docs/data/README.md), no dependencies.
Runs both as `python tests/test_bench_regression.py` and under pytest.
"""
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "docs", "data")
REQUIRED_DOC = ("date", "machine", "entries")
REQUIRED_ENTRY = ("metric", "value", "unit", "command", "output", "expected_range")


def check_manifests():
    """Returns (failures, metrics_checked, manifests_checked)."""
    failures = []
    metrics = {}
    paths = sorted(glob.glob(os.path.join(DATA, "claims_*.json")))
    for path in paths:
        name = os.path.basename(path)
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
        for key in REQUIRED_DOC:
            if key not in doc:
                failures.append(f"{name}: manifest missing '{key}'")
        for e in doc.get("entries", []):
            metric = e.get("metric", "?")
            missing = [k for k in REQUIRED_ENTRY if k not in e]
            if missing:
                failures.append(f"{name}: {metric}: missing {missing}")
                continue
            lo, hi = e["expected_range"]
            if not lo <= e["value"] <= hi:
                failures.append(
                    f"{name}: {metric} = {e['value']} outside {e['expected_range']} - "
                    f"re-run `{e['command']}` and update the range if the change is intended")
            if metric in metrics:
                failures.append(f"{name}: duplicate metric {metric} (also in {metrics[metric]})")
            metrics[metric] = name
    return failures, len(metrics), len(paths)


def test_claims_manifest():
    failures, _, _ = check_manifests()
    assert not failures, "\n".join(failures)


if __name__ == "__main__":
    import sys
    failures, n_metrics, n_manifests = check_manifests()
    if failures:
        print("\n".join(failures))
        sys.exit(1)
    print(f"OK: {n_metrics} claims verified across {n_manifests} manifest(s)")
