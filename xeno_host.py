"""XENO HOST - shard-by-shard .xnt host with mandatory critics + Plato alignment.

A "host" that can:
  - inventory(root)   : read every .xnt shard header (no decode), list tensors/sizes.
  - plan(budget)      : pick which shards fit in a memory budget (mini-part on small machines).
  - critic_verify()   : MANDATORY critic - SHA-256 per tensor (bit-exact) via the loader.
  - procrustes(X, Y)  : Plato's Key - orthogonal rotation R + scale s aligning donor latent X to Y.

Honest scope: inventory / plan / procrustes run anywhere (tested on CPU). critic_verify needs the
XENO codec + real shards. Running a *coherent* model from an arbitrary shard subset is NOT claimed:
partial shards give partial state, which the host reports as such (a critic, not a lie).
"""
from __future__ import annotations
import json
import struct
from pathlib import Path

MAGIC = b"XNT1"


def _header(path):
    """Parse an XNT1 header without decoding (works on any arch)."""
    with open(path, "rb") as f:
        head = f.read(8)
        if head[:4] != MAGIC:
            raise ValueError(f"{path}: bad magic {head[:4]!r}")
        hlen = struct.unpack("<I", head[4:8])[0]
        entries = json.loads(f.read(hlen))["entries"]
    return entries


def inventory(root):
    """List every .xnt shard under `root` with tensor count and raw/stored bytes (no decode)."""
    rows = []
    for p in sorted(Path(root).rglob("*.xnt")):
        try:
            entries = _header(p)
        except Exception as exc:  # keep going on a corrupt shard, but report it
            rows.append({"shard": p.name, "error": str(exc)})
            continue
        raw = sum(int(e.get("raw_len", 0)) for e in entries)
        stored = sum(int(e.get("stored_len", 0)) for e in entries)
        bf16 = sum(1 for e in entries if e.get("method") == "bf16")
        rows.append({"shard": p.name, "tensors": len(entries), "bf16": bf16,
                     "raw_bytes": raw, "stored_bytes": stored,
                     "ratio_pct": (100.0 * stored / raw) if raw else 0.0})
    return rows


def plan(root, budget_bytes):
    """Greedy: which shards fit in a memory budget (the 'mini parts' a small machine can hold).

    Shards are taken in order until the budget is exhausted. Returns (kept, skipped, used_bytes).
    The ratio of kept/total is the honest coverage of the model you can actually hold.
    """
    rows = [r for r in inventory(root) if "error" not in r]
    kept, skipped, used = [], [], 0
    for r in rows:
        # decoded BF16 weight bytes dominate memory when loaded
        need = r["raw_bytes"]
        if used + need <= budget_bytes:
            kept.append(r["shard"]); used += need
        else:
            skipped.append(r["shard"])
    return kept, skipped, used


def critic_verify(shard_path, device="cpu"):
    """MANDATORY critic: decode every tensor and check its SHA-256 (bit-exact). Needs the codec.

    Returns (n_tensors, raw_bytes) or raises on a mismatch.
    """
    from xnt import iter_xnt_tensors
    n = raw = 0
    for _name, t in iter_xnt_tensors(shard_path, device=device, verify=True):
        n += 1
        raw += t.numel() * t.element_size()
    return n, raw


def procrustes(X, Y):
    """Plato's Key: find scale s and orthogonal R minimizing ||s * X @ R - Y||.

    X: donor latents [n, d] (float64), Y: receiver latents [n, d]. Returns (R, s) with
    R = U V^T from the SVD of Y^T X, and s = trace(S) / ||X||_F^2. Apply as s * X @ R ~= Y.
    Pure linear algebra: runs anywhere.
    """
    import numpy as np
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    M = Y.T @ X                      # [d, d]
    U, S, Vt = np.linalg.svd(M)
    R = Vt.T @ U.T                 # maximise trace(M R) -> R = V U^T (orthogonal)
    denom = float((X * X).sum())
    s = float(S.sum() / denom) if denom else 1.0
    return R, s
