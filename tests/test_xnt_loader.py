#!/usr/bin/env python3
"""Regression test for xnt.iter_xnt_tensors: bit-exact streaming load + mmap cleanup.

Builds a one-tensor synthetic XNT1 shard, loads it with verify=True, and closes
the generator while it is suspended to prove the mmap is released (this raised
BufferError before the numpy views were dropped).
"""
import hashlib
import json
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from xnt import MAGIC, iter_xnt_tensors  # noqa: E402
from xnt import _xp  # noqa: E402  (repo layout falls back to `import xeno_py`)

xp = _xp()


def make_shard(path: Path, n: int = 32768) -> np.ndarray:
    rng = np.random.default_rng(7)
    w = (rng.standard_normal(n).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    payload, off = xp.compress_bf16(w)
    raw = w.tobytes()
    entry = {"name": "test.weight", "dtype": "bfloat16", "shape": [n], "raw_len": len(raw),
             "sha256": hashlib.sha256(raw).hexdigest(), "method": "bf16", "n": n,
             "payload_len": len(payload), "off_len": len(off), "offset": 0,
             "stored_len": len(payload) + len(off)}
    header = json.dumps({"shard": "synthetic", "entries": [entry]}).encode()
    path.write_bytes(MAGIC + struct.pack("<I", len(header)) + header + payload.tobytes() + off)
    return w


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "synthetic.safetensors.xnt"
        w = make_shard(p)

        loaded = [t.view(torch.uint16).numpy() for _, t in iter_xnt_tensors(p, verify=True)]
        assert len(loaded) == 1 and np.array_equal(loaded[0], w), "streaming load mismatch"

        gen = iter_xnt_tensors(p, verify=True)
        next(gen)
        gen.close()  # must not raise BufferError from the mmap
    print("PASS: XNT streaming load is bit-exact and closes its mmap cleanly")
    return 0


if __name__ == "__main__":
    sys.exit(main())
