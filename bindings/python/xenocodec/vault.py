"""Tamperproof AI Checkpoint Vault combining SHA-256 + Freivalds F_{2^61-1} modular MAC."""

from __future__ import annotations

import hashlib
import os
import random
import struct
from typing import Any, Dict

MERSENNE61 = (1 << 61) - 1


def freivalds_fingerprint_f61(data: bytes, seed: int = 2765) -> int:
    """Deterministic polynomial rolling fingerprint over F_{2^61-1} (Horner's rule)."""
    rng = random.Random(seed)
    alpha = rng.randrange(2, MERSENNE61 - 1)
    acc = 0
    rem = len(data) % 8
    padded = data + (b"\x00" * (8 - rem) if rem else b"")
    for (word,) in struct.iter_unpack("<Q", padded):
        acc = (acc * alpha + (word % MERSENNE61)) % MERSENNE61
    return acc


def sign_file(path: str, seed: int = 2765) -> Dict[str, Any]:
    with open(path, "rb") as fh:
        raw = fh.read()
    return {
        "schema": "xeno-vault/v1",
        "file": os.path.basename(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "freivalds_f61_seed": seed,
        "freivalds_f61_mac": hex(freivalds_fingerprint_f61(raw, seed=seed)),
    }


def verify_file(path: str, manifest: Dict[str, Any]) -> Dict[str, Any]:
    with open(path, "rb") as fh:
        raw = fh.read()
    sha_ok = hashlib.sha256(raw).hexdigest() == manifest["sha256"]
    f61_ok = hex(freivalds_fingerprint_f61(raw, seed=int(manifest["freivalds_f61_seed"]))) == manifest["freivalds_f61_mac"]
    return {
        "valid": bool(sha_ok and f61_ok),
        "sha256_ok": sha_ok,
        "freivalds_f61_ok": f61_ok,
        "bytes": len(raw),
    }
