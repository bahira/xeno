#!/usr/bin/env python3
"""
XENO-VAULT CLI — Tamperproof AI Checkpoint & Tensor Vault.
Combines SHA-256 cryptographic hashing + Freivalds F_{2^61-1} modular linear-algebra
verification to detect silent bit-flips or model weight poisoning.

Usage:
  python tools/xeno_vault_cli.py demo
  python tools/xeno_vault_cli.py sign <file> --out <file>.xvault.json
  python tools/xeno_vault_cli.py verify <file> <file>.xvault.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import struct
import sys
import tempfile
from typing import Any, Dict

MERSENNE61 = (1 << 61) - 1


def _freivalds_fingerprint_f61(data: bytes, seed: int = 2765) -> int:
    """
    Deterministic polynomial rolling hash over F_{2^61-1} (Horner's rule, exact modular arithmetic).
    Any single-bit weight tamper changes the fingerprint with probability >= 1 - N / 2^61.
    """
    rng = random.Random(seed)
    alpha = rng.randrange(2, MERSENNE61 - 1)
    acc = 0
    # Process 8-byte chunks for high speed in pure Python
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
        "freivalds_f61_mac": hex(_freivalds_fingerprint_f61(raw, seed=seed)),
    }


def verify_file(path: str, manifest: Dict[str, Any]) -> Dict[str, Any]:
    with open(path, "rb") as fh:
        raw = fh.read()
    sha_ok = hashlib.sha256(raw).hexdigest() == manifest["sha256"]
    f61_ok = hex(_freivalds_fingerprint_f61(raw, seed=int(manifest["freivalds_f61_seed"]))) == manifest["freivalds_f61_mac"]
    return {
        "valid": bool(sha_ok and f61_ok),
        "sha256_ok": sha_ok,
        "freivalds_f61_ok": f61_ok,
        "bytes": len(raw),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="XENO-Vault Tamperproof Checkpoint CLI (SHA-256 + Freivalds F_{2^61-1})")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo", help="Run self-verifying sign + 1-bit tamper detection test")
    p_sign = sub.add_parser("sign")
    p_sign.add_argument("file")
    p_sign.add_argument("--out", default=None)
    p_ver = sub.add_parser("verify")
    p_ver.add_argument("file")
    p_ver.add_argument("manifest")
    args = ap.parse_args()

    if args.cmd == "demo":
        with tempfile.TemporaryDirectory(prefix="xeno_vault_demo_") as td:
            f = os.path.join(td, "weights.bin")
            payload = bytearray(os.urandom(256 * 1024))
            with open(f, "wb") as fh:
                fh.write(payload)
            man = sign_file(f)
            ok = verify_file(f, man)
            assert ok["valid"] is True
            # Flip 1 single bit -> must be caught by BOTH SHA-256 and Freivalds F_{2^61-1}!
            payload[12345] ^= 0x01
            with open(f, "wb") as fh:
                fh.write(payload)
            tampered = verify_file(f, man)
            assert tampered["valid"] is False and not tampered["freivalds_f61_ok"]
            print(json.dumps({"manifest": man, "clean_verify": ok, "one_bit_tamper_verify": tampered}, indent=2))
        return 0

    if args.cmd == "sign":
        man = sign_file(args.file)
        out_p = args.out or (args.file + ".xvault.json")
        with open(out_p, "w", encoding="utf-8") as fh:
            json.dump(man, fh, indent=2)
        print(json.dumps(man, indent=2))
        return 0

    if args.cmd == "verify":
        with open(args.manifest, "r", encoding="utf-8") as fh:
            man = json.load(fh)
        res = verify_file(args.file, man)
        print(json.dumps(res, indent=2))
        return 0 if res["valid"] else 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
