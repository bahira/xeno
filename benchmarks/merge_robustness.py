"""Merge per-shard robustness JSONs into the final RESULTS_SAFETENSORS_ROBUSTNESS.md."""
import json
import re
import statistics
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARTS = ["shard17.json", "shard08.json"]  # per-shard results from robustness_safetensors.py
OUT = HERE / "RESULTS_SAFETENSORS_ROBUSTNESS.md"

shards = []
for p in PARTS:
    f = HERE / p
    if f.exists():
        shards.append(json.loads(f.read_text()))
if not shards:
    raise SystemExit("no per-shard JSONs found")

rows = []
for s in shards:
    for r in s["rows"]:
        r2 = dict(r)
        r2["shard"] = s["shard"]
        rows.append(r2)

raw = sum(r["raw_bytes"] for r in rows)
stored = sum(r["stored_bytes"] for r in rows)
ratios = [r["ratio_pct"] for r in rows]
n_ok = sum(r["sha256_match"] for r in rows)

md = [
    "# Robustness on real Qwen4 safetensors weights (issue #14)",
    "",
    f"- Date: {time.strftime('%Y-%m-%d %H:%M')}",
    "- Source: Qwen/Qwen4-35B-A3B (Apache-2.0), real shards downloaded from HF:",
    "",
]
for s in shards:
    m = re.search(r"model-(\d{5})-of", s["shard"]) or re.search(r"sample-(\d{2})", s["shard"])
    tag = f"shard {int(m.group(1))}" if m else s["shard"]
    md.append(f"  - {tag} copy: `{s['shard']}` ({s['raw_bytes']/1e9:.2f} GB sampled, "
              f"{s['sha256_exact']} sha256-exact, band {s['per_tensor_ratio_pct']['min']}-{s['per_tensor_ratio_pct']['max']}%)")
md += [
    "",
    "- Method: XENO BF16 codec (`xeno_py.compress_bf16` / `decompress_bf16`, core/xeno_core.h), "
    "the exact per-tensor path used by `xnt.py pack` for the HF upload.",
    f"- Sample: {len(rows)} real tensors across {len(shards)} shards, {raw/1e9:.2f} GB raw.",
    "- Machine: i7-7660U 2C/4T, no GPU; CPU shared with the concurrent HF upload/pack process "
    "(timings noisy, ratios deterministic).",
    "",
    "## Roundtrip verification (primary)",
    "",
    f"**sha256-exact: {n_ok}/{len(rows)} tensors.**",
    "",
    "Per tensor: compress -> decompress -> sha256(reconstructed bytes) == sha256(original bytes), "
    "plus `np.array_equal` as a second check.",
    "",
    "## Compression ratio (band)",
    "",
    f"- Aggregate over sample: **{100*stored/raw:.2f}%** of raw ({stored/1e9:.2f} GB / {raw/1e9:.2f} GB)",
    f"- Per-tensor band: **min {min(ratios):.2f}% / median {statistics.median(ratios):.2f}% / max {max(ratios):.2f}%**",
    "",
    "Per-shard aggregates:",
    "",
]
for s in shards:
    md.append(f"- `{s['shard']}`: {s['aggregate_ratio_pct']}% aggregate, "
              f"band {s['per_tensor_ratio_pct']['min']}-{s['per_tensor_ratio_pct']['max']}% "
              f"({s['sha256_exact']} exact)")
md += [
    "",
    "## Per-tensor detail",
    "",
    "| shard | tensor | numel | raw MB | stored MB | ratio % | sha256 |",
    "|---|---|---|---|---|---|---|",
]
for r in rows:
    m = re.search(r"model-(\d{5})-of", r["shard"]) or re.search(r"sample-(\d{2})", r["shard"])
    tag = f"shard {int(m.group(1))}" if m else r["shard"]
    md.append(f"| {tag} | {r['name'][:55]} | {r['numel']} | "
              f"{r['raw_bytes']/1e6:.1f} | {r['stored_bytes']/1e6:.2f} | "
              f"{r['ratio_pct']:.2f} | {'OK' if r['sha256_match'] else 'FAIL'} |")
md += [
    "",
    "## Notes",
    "",
    "- Shard 17 was copied aside from `qwen4-work/` before the `--publish` uploader deleted the raw file;",
    "  shard 8 was downloaded independently (already-published range, no lock contention).",
    "- Shard 17 is an MoE-expert shard (5 huge tensors); shard 8 is PLE n-gram embedding shards "
    "(12 identical-shape tensors, 4 sampled). Sizes not multiples of the 16384-element codec block "
    "exercise the padding path.",
    "- Reproduce: `python benchmarks/robustness_safetensors.py --src <shard> --out-prefix <tag>`; "
    "merge with `python benchmarks/merge_robustness.py`.",
    "- Raw per-shard data: `benchmarks/shard17.json`, `benchmarks/shard08.json`.",
]
OUT.write_text("\n".join(md) + "\n")
print(f"merged {len(rows)} tensors, {n_ok}/{len(rows)} sha256-exact, "
      f"aggregate {100*stored/raw:.2f}%, band {min(ratios):.2f}-{max(ratios):.2f}% -> {OUT.name}")
