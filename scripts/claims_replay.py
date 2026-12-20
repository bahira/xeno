#!/usr/bin/env python3
"""Doc-drift gate: the bundle's headline chiffres must still match the committed claims manifests.

P1.5, minimal version of the omega-inference benchmarks/repro_manifest.py pattern:
every pinned headline chiffre is (re)read from the doc that cites it and compared
against the committed evidence in docs/data/claims_*.json (value, raw output paste,
expected_range). Exit 1 on any stale doc, drifted number or stale manifest.

Timed numbers are never checked: the manifests hold deterministic claims only.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "docs" / "data"

# (doc, regex with one capture group, manifest metric)
CHECKS = [
    ("docs/goal/M5-ledger.md",
     r"`xeno t README\.md` -> ratio \*\*[\d.]+x\*\*, archived ([\d.]+), range",
     "cli_text_ratio_readme"),
    ("docs/goal/M5-ledger.md",
     r"`xeno t LICENSE` -> ratio \*\*[\d.]+x\*\*, archived ([\d.]+), range",
     "cli_text_ratio_license"),
    ("docs/XENO_PAPERS_GAP_ANALYSIS.md",
     r"8b PPL 31\.387 -> ([\d.]+), 1\.027x, top-1 0\.891",
     "int8_gemv_ppl_8b"),
    ("docs/XENO_PAPERS_GAP_ANALYSIS.md",
     r"8b PPL 31\.387 -> 32\.231, 1\.027x, top-1 ([\d.]+)",
     "int8_gemv_top1_8b"),
    ("docs/SSS_TOP25_STATUS_2026-12-18.md",
     r"Unified-4K weight ratio ([\d.]+)% on Qwen2\.5-0\.5B",
     "xeno_unified4k_weight_ratio_qwen05"),
    ("README.md",
     r"Multi-Shard `attach_xnt_model`\*\* \| \*\*`([\d.]+)%`\*\* live linear RAM",
     "xnt_linear_ram_pct"),
    ("papers/XENO_2765_WHITEPAPER_2026.md",
     r"Eager `XenoInfLinear` \(`([\d.]+)%` RAM\)",
     "xnt_linear_ram_pct"),
    ("benchmarks/RESULTS_XPV4_INT8_MMAP.md",
     r"disk vs `([\d.]+) KiB` RAM",
     "xpv4_mmap_ram_superpage_kib"),
    ("docs/make_demo_gif.py",
     r"XPv4Mmap 262K: ([\d.]+) MiB disk",
     "xpv4_mmap_disk_mib"),
]


def load_manifests() -> dict[str, dict]:
    metrics: dict[str, dict] = {}
    for path in sorted(DATA.glob("claims_*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        for e in doc.get("entries", []):
            metrics[e["metric"]] = e  # last manifest wins; metrics are unique per SSS-D3
    return metrics


def main() -> int:
    manifests = load_manifests()
    failures = 0
    for doc_rel, rx, metric in CHECKS:
        path = ROOT / doc_rel
        entry = manifests.get(metric)
        if entry is None:
            print(f"FAIL {doc_rel} / {metric}: metric absent from docs/data/claims_*.json (stale manifest)")
            failures += 1
            continue
        lo, hi = entry["expected_range"]
        if not lo <= entry["value"] <= hi:
            print(f"FAIL {doc_rel} / {metric}: manifest value {entry['value']} outside {entry['expected_range']}")
            failures += 1
        out = entry.get("output", "")
        if str(entry["value"]) not in out:
            print(f"FAIL {doc_rel} / {metric}: manifest output no longer pastes the value (stale evidence)")
            failures += 1
        text = path.read_text(encoding="utf-8", errors="replace")
        m = re.search(rx, text)
        if not m:
            print(f"FAIL {doc_rel} / {metric}: doc no longer cites the headline (stale doc)")
            failures += 1
            continue
        cited = float(m.group(1))
        if abs(cited - float(entry["value"])) > 1e-9:
            print(f"FAIL {doc_rel} / {metric}: doc cites {cited}, manifest commits {entry['value']} (drift)")
            failures += 1
        else:
            print(f"OK   {doc_rel} / {metric}: {cited} == manifest {entry['value']}")
    print(f"\nclaims_replay: {len(CHECKS) - failures}/{len(CHECKS)} checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
