"""Header-only safetensors audit & UE8M0 scale bench planner for Mistral 5 Nano on DGX Spark.

Pure Python stdlib (+ optional numpy/safetensors for scale benchmark).
Does NOT load tensors into RAM/VRAM unless `--eval-ue8m0` is passed.
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path


def parse_safetensors_header(path: Path) -> dict:
    with path.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) < 8:
            raise ValueError(f"Truncated safetensors file: {path}")
        hlen = struct.unpack("<Q", raw_len)[0]
        header = json.loads(fh.read(hlen).decode("utf-8"))
    header.pop("__metadata__", None)
    return header


def audit_checkpoint(model_dir: Path) -> dict:
    shards = sorted(model_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors shards found in {model_dir}")
    dtype_counts: dict[str, int] = {}
    dtype_bytes: dict[str, int] = {}
    vision_bytes = 0
    expert_u8_bytes = 0
    total_bytes = 0
    total_tensors = 0

    for sh in shards:
        hdr = parse_safetensors_header(sh)
        for name, meta in hdr.items():
            dt = meta["dtype"]
            s0, s1 = meta["data_offsets"]
            nb = int(s1 - s0)
            total_tensors += 1
            total_bytes += nb
            dtype_counts[dt] = dtype_counts.get(dt, 0) + 1
            dtype_bytes[dt] = dtype_bytes.get(dt, 0) + nb
            if name.startswith(("vision_encoder.", "patch_merger.")):
                vision_bytes += nb
            elif dt == "U8" and ("experts" in name or "w1" in name or "w2" in name):
                expert_u8_bytes += nb

    return {
        "model_dir": str(model_dir),
        "shards": len(shards),
        "total_tensors": total_tensors,
        "total_bytes": total_bytes,
        "text_only_bytes": total_bytes - vision_bytes,
        "vision_bytes": vision_bytes,
        "expert_u8_bytes": expert_u8_bytes,
        "dtype_counts": dtype_counts,
        "dtype_bytes": dtype_bytes,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit Mistral 5 Nano checkpoint headers (zero weight RAM).")
    ap.add_argument("model_dir", type=Path, help="Path to NemoChonk-Nano-95B-A7B-Preview directory")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    args = ap.parse_args()
    rep = audit_checkpoint(args.model_dir)
    text = json.dumps(rep, indent=2)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
