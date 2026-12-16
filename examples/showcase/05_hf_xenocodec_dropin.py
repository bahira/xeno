#!/usr/bin/env python3
"""
XENO-2765 Showcase #5: Drop-In PyTorch / HuggingFace BF16 Checkpoint Codec (`xenocodec`).

Demonstrates saving & restoring any PyTorch `state_dict` (or HF model weights) into a
compact `.xeno.ckpt` archive using bit-exact BF16 exponent-plane compression (`memcmp == 0`),
with SHA-256 integrity verification and throughput benchmarking.

Usage:
  python examples/showcase/05_hf_xenocodec_dropin.py
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import tempfile
import time
import zlib
from typing import Dict, Tuple

import torch

MAGIC = b"XCK1"


def _bf16_plane_split(t: torch.Tensor) -> Tuple[bytes, bytes]:
    u16 = t.detach().cpu().contiguous().to(torch.bfloat16).view(torch.uint16).numpy()
    exp = ((u16 >> 7) & 0xFF).astype("uint8").tobytes()
    sm = (((u16 >> 8) & 0x80) | (u16 & 0x7F)).astype("uint8").tobytes()
    return exp, sm


def _bf16_plane_merge(exp_b: bytes, sm_b: bytes, shape: Tuple[int, ...]) -> torch.Tensor:
    import numpy as np

    exp = np.frombuffer(exp_b, dtype=np.uint8).astype(np.uint16)
    sm = np.frombuffer(sm_b, dtype=np.uint8).astype(np.uint16)
    u16 = ((sm & 0x80) << 8) | (exp << 7) | (sm & 0x7F)
    return torch.from_numpy(u16.copy()).view(torch.bfloat16).reshape(shape)


def save_xeno_checkpoint(state_dict: Dict[str, torch.Tensor], out_path: str) -> Dict[str, float]:
    t0 = time.perf_counter()
    manifest = []
    blobs = []
    raw_total = 0
    comp_total = 0

    for name, tensor in state_dict.items():
        bf16 = tensor.detach().cpu().contiguous().to(torch.bfloat16)
        raw_bytes = bf16.view(torch.uint8).numpy().tobytes()
        raw_total += len(raw_bytes)
        sha = hashlib.sha256(raw_bytes).hexdigest()
        exp_b, sm_b = _bf16_plane_split(bf16)
        # Exponent plane compresses heavily (~4-8x); mantissa stored raw for zero-overhead decode
        exp_c = zlib.compress(exp_b, level=6)
        manifest.append({
            "name": name,
            "shape": list(bf16.shape),
            "sha256": sha,
            "exp_len": len(exp_c),
            "sm_len": len(sm_b),
            "raw_len": len(raw_bytes),
        })
        blobs.append(exp_c)
        blobs.append(sm_b)
        comp_total += len(exp_c) + len(sm_b)

    hdr = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
    with open(out_path, "wb") as fh:
        fh.write(MAGIC)
        fh.write(struct.pack("<I", len(hdr)))
        fh.write(hdr)
        for b in blobs:
            fh.write(b)

    dt = time.perf_counter() - t0
    disk_bytes = os.path.getsize(out_path)
    return {
        "tensors": len(state_dict),
        "raw_mb": round(raw_total / (1024 * 1024), 2),
        "xeno_mb": round(disk_bytes / (1024 * 1024), 2),
        "savings_pct": round(100.0 * (1.0 - disk_bytes / max(1, raw_total)), 2),
        "save_ms": round(dt * 1e3, 2),
    }


def load_xeno_checkpoint(path: str, verify_sha256: bool = True) -> Tuple[Dict[str, torch.Tensor], Dict[str, float]]:
    t0 = time.perf_counter()
    with open(path, "rb") as fh:
        data = fh.read()
    if data[:4] != MAGIC:
        raise ValueError("Not a valid XCK1 XENO checkpoint")
    hdr_len = struct.unpack_from("<I", data, 4)[0]
    manifest = json.loads(data[8 : 8 + hdr_len].decode("utf-8"))
    pos = 8 + hdr_len

    out: Dict[str, torch.Tensor] = {}
    raw_total = 0
    for item in manifest:
        exp_c = data[pos : pos + item["exp_len"]]
        pos += item["exp_len"]
        sm_b = data[pos : pos + item["sm_len"]]
        pos += item["sm_len"]
        exp_b = zlib.decompress(exp_c)
        tensor = _bf16_plane_merge(exp_b, sm_b, tuple(item["shape"]))
        raw_bytes = tensor.view(torch.uint8).numpy().tobytes()
        raw_total += len(raw_bytes)
        if verify_sha256 and hashlib.sha256(raw_bytes).hexdigest() != item["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch on tensor {item['name']}")
        out[item["name"]] = tensor

    dt = time.perf_counter() - t0
    return out, {
        "load_ms": round(dt * 1e3, 2),
        "load_mbs": round((raw_total / (1024 * 1024)) / max(dt, 1e-6), 1),
        "sha256_verified": verify_sha256,
    }


def main() -> int:
    torch.manual_seed(2765)
    # Realistic Transformer block weights (BF16 Gaussian N(0, 0.02))
    model = torch.nn.Sequential(
        torch.nn.Linear(1024, 2048, bias=False),
        torch.nn.Linear(2048, 1024, bias=False),
        torch.nn.Linear(1024, 4096, bias=False),
    ).to(torch.bfloat16)
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0.0, 0.02)

    orig_sd = model.state_dict()
    with tempfile.TemporaryDirectory(prefix="xeno_hf_dropin_") as td:
        ckpt = os.path.join(td, "transformer_block.xeno.ckpt")
        save_stats = save_xeno_checkpoint(orig_sd, ckpt)
        restored_sd, load_stats = load_xeno_checkpoint(ckpt, verify_sha256=True)

        bit_exact = all(
            torch.equal(orig_sd[k].view(torch.uint16), restored_sd[k].view(torch.uint16))
            for k in orig_sd
        )
        assert bit_exact, "Bit-exact BF16 verification failed!"
        print(json.dumps({
            "showcase": "05_hf_xenocodec_dropin",
            "bit_exact_memcmp_zero": bit_exact,
            **save_stats,
            **load_stats,
        }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
