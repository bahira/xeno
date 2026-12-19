"""Issue #14: robustness of the XENO BF16 codec on real Qwen4 safetensors weights.

Waits for shard 1 to land in qwen4-work/ (the --publish uploader deletes raw
shards after upload), copies it aside, then runs the codec on a sample of real
tensors and verifies sha256-exact roundtrip. Writes benchmarks/RESULTS_SAFETENSORS_ROBUSTNESS.md.

Usage: python benchmarks/robustness_safetensors.py [--shard 1] [--max-bytes 600e6]
"""
import argparse
import hashlib
import json
import shutil
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

REPO = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(REPO))
import xeno_py.xeno_py as xp

WORK = REPO / "qwen4-work"
OUT_MD = REPO / "benchmarks" / "RESULTS_SAFETENSORS_ROBUSTNESS.md"
OUT_JSON = REPO / "benchmarks" / "results_safetensors_robustness.json"


def out_paths(prefix: str):
    if not prefix:
        return OUT_MD, OUT_JSON
    return (REPO / "benchmarks" / f"{prefix}.md", REPO / "benchmarks" / f"{prefix}.json")
TOTAL_SHARDS = 33


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def wait_for_shard(n: int, timeout_s: int = 3600) -> Path:
    """Wait until shard n exists in qwen4-work and its size is stable."""
    p = WORK / f"model-{n:05d}-of-{TOTAL_SHARDS:05d}.safetensors"
    t0 = time.time()
    last = -1
    while time.time() - t0 < timeout_s:
        if p.exists():
            sz = p.stat().st_size
            if sz > 0 and sz == last:
                return p
            last = sz
        time.sleep(3)
    raise TimeoutError(f"{p} did not appear within {timeout_s}s")


def copy_aside(src: Path) -> Path:
    """Copy the shard before the uploader deletes it. Verify size matches."""
    dst = WORK / f"robustness-sample-{src.name}"
    shutil.copyfile(src, dst)
    if dst.stat().st_size != src.stat().st_size:
        raise RuntimeError("copy size mismatch")
    return dst


def pick_sample(f, budget_bytes: float):
    """Deterministic sample of bf16 tensors spanning the shard: small, mid, large.

    Includes tensors whose numel is not a multiple of the 16384 codec block
    (padding path) when available.
    """
    cands = []
    for name in f.keys():
        sl = f.get_slice(name)
        if sl.get_dtype() != "BF16":
            continue
        numel = int(np.prod(sl.get_shape()))
        cands.append((name, numel * 2, numel % 16384 != 0))
    cands.sort(key=lambda c: c[1])
    if not cands:
        return []
    # spread: every k-th candidate, then top up with odd-size tensors
    k = max(1, len(cands) // 16)
    picked = [c for i, c in enumerate(cands) if i % k == 0]
    odd = [c for c in cands if c[2] and c not in picked][:4]
    picked = picked + odd
    out, total = [], 0
    for name, sz, _ in picked:
        if total + sz > budget_bytes and out:
            break
        out.append(name)
        total += sz
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=1)
    ap.add_argument("--src", help="use this safetensors file directly (skip wait/copy)")
    ap.add_argument("--out-prefix", default="", help="prefix for result filenames")
    ap.add_argument("--max-bytes", type=float, default=600e6)
    args = ap.parse_args()

    if args.src:
        shard = Path(args.src)
        if not shard.exists():
            raise SystemExit(f"{shard} not found")
    else:
        src = wait_for_shard(args.shard)
        print(f"shard {args.shard} present: {src.stat().st_size / 1e9:.2f} GB", flush=True)
        shard = copy_aside(src)
    print(f"using: {shard.name} ({shard.stat().st_size / 1e9:.2f} GB)", flush=True)

    rows, t_start = [], time.time()
    with safe_open(str(shard), "pt") as f:
        names = pick_sample(f, args.max_bytes)
        print(f"sampled {len(names)} tensors", flush=True)
        for name in names:
            t = f.get_tensor(name).contiguous()
            w = t.view(torch.uint16).flatten().numpy()
            buf = w.tobytes()
            orig_sha = sha256(buf)
            t0 = time.perf_counter()
            payload, off = xp.compress_bf16(w)
            t_comp = time.perf_counter() - t0
            t0 = time.perf_counter()
            back = xp.decompress_bf16(payload, off, w.size)
            t_decomp = time.perf_counter() - t0
            recon_sha = sha256(back.tobytes())
            ok = recon_sha == orig_sha and np.array_equal(back, w)
            stored = len(payload) + len(off)
            rows.append({
                "name": name, "numel": w.size, "raw_bytes": len(buf),
                "stored_bytes": stored, "ratio_pct": 100 * stored / len(buf),
                "sha256_match": ok, "orig_sha256": orig_sha,
                "compress_s": round(t_comp, 3), "decompress_s": round(t_decomp, 3),
            })
            print(f"  {name[:55]:55s} {len(buf)/1e6:8.1f} MB -> {stored/1e6:7.2f} MB "
                  f"({100*stored/len(buf):6.2f}%)  sha256 {'OK' if ok else 'FAIL'}", flush=True)

    raw = sum(r["raw_bytes"] for r in rows)
    stored = sum(r["stored_bytes"] for r in rows)
    ratios = [r["ratio_pct"] for r in rows]
    n_ok = sum(r["sha256_match"] for r in rows)
    summary = {
        "shard": shard.name,
        "n_tensors": len(rows),
        "sha256_exact": f"{n_ok}/{len(rows)}",
        "raw_bytes": raw,
        "stored_bytes": stored,
        "aggregate_ratio_pct": round(100 * stored / raw, 2),
        "per_tensor_ratio_pct": {
            "min": round(min(ratios), 2),
            "median": round(statistics.median(ratios), 2),
            "max": round(max(ratios), 2),
        },
        "wall_s": round(time.time() - t_start, 1),
        "rows": rows,
    }
    out_md, out_json = out_paths(args.out_prefix)
    out_json.write_text(json.dumps(summary, indent=2))

    md = [
        "# Robustness on real Qwen4 safetensors weights (issue #14)",
        "",
        f"- Date: {time.strftime('%Y-%m-%d %H:%M')}",
        f"- Source: Qwen/Qwen4-35B-A3B, shard {args.shard} ({shard.name}, {shard.stat().st_size/1e9:.2f} GB)",
        f"- Method: XENO BF16 codec (`xeno_py.compress_bf16` / `decompress_bf16`, core/xeno_core.h), "
        f"same path as xnt.py pack",
        f"- Sample: {len(rows)} real tensors, {raw/1e9:.2f} GB raw (deterministic spread across the shard)",
        f"- Machine: i7-7660U 2C/4T, no GPU, shared with the concurrent HF upload/pack process",
        "",
        "## Roundtrip verification (primary)",
        "",
        f"**sha256-exact: {n_ok}/{len(rows)} tensors.**",
        "",
        "Each tensor: compress -> decompress -> sha256(reconstructed) == sha256(original bytes).",
        "",
        "## Compression ratio (band)",
        "",
        f"- Aggregate: {100*stored/raw:.2f}% of raw ({stored/1e9:.2f} GB / {raw/1e9:.2f} GB)",
        f"- Per-tensor band: min {min(ratios):.2f}% / median {statistics.median(ratios):.2f}% / max {max(ratios):.2f}%",
        "",
        "## Per-tensor detail",
        "",
        "| tensor | numel | raw MB | stored MB | ratio % | sha256 |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        md.append(f"| {r['name'][:60]} | {r['numel']} | {r['raw_bytes']/1e6:.1f} | "
                  f"{r['stored_bytes']/1e6:.2f} | {r['ratio_pct']:.2f} | "
                  f"{'OK' if r['sha256_match'] else 'FAIL'} |")
    md += [
        "",
        "## Notes",
        "",
        "- Shard was copied aside before the `--publish` uploader deleted the raw file.",
        "- Speeds are noisy here (CPU shared with the concurrent pack/upload); ratios are deterministic.",
        "- Sample includes tensors with numel not a multiple of the 16384-element codec block (padding path).",
    ]
    out_md.write_text("\n".join(md) + "\n")
    print(f"\nsha256-exact {n_ok}/{len(rows)}  aggregate {100*stored/raw:.2f}%  "
          f"band {min(ratios):.2f}-{max(ratios):.2f}%  -> {out_md.name}", flush=True)


if __name__ == "__main__":
    main()
