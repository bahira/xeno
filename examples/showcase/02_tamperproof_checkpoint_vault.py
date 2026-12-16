#!/usr/bin/env python3
"""
XENO Showcase 02 — Tamper-Proof Lossless BF16 Checkpoint Vault (XENO-TFQ + Freivalds Ledger)
============================================================================================
Real-world problem:
  1. Storing & shipping BF16 model weights wastes ~33% of disk/egress bandwidth.
  2. You want fast progressive 4-bit loading for previews, AND bit-exact BF16 restoration
     (memcmp == 0) for certified inference — from ONE container (XENO-TFQ).
  3. Supply-chain tampering or silent bit-flips in checkpoints/matmuls must be caught
     cryptographically (SHA-256 Merkle root + Freivalds F_{2^61-1} matmul certificate).

Run:
  python examples/showcase/02_tamperproof_checkpoint_vault.py
"""
import hashlib
import os
import sys
import time
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "xeno_py"))

from xeno_py.tfq import encode_tfq, decode_tfq_tier1, decode_tfq_exact
from xeno_py.proof_ledger import (
    freivalds_certify_matmul,
    merkle_root_sha256,
    build_inference_certificate,
)


def make_realistic_bf16_weights(shape, seed=42) -> np.ndarray:
    """Generate realistic neural-net BF16 weight bits (uint16, concentrated exponents)."""
    rng = np.random.default_rng(seed)
    w_f32 = (rng.standard_normal(shape) * 0.025).astype(np.float32)
    return (w_f32.view(np.uint32) >> 16).astype(np.uint16)


def main() -> None:
    print("=" * 74)
    print("XENO SHOWCASE 02: Tamper-Proof Lossless BF16 Vault (TFQ + Freivalds)")
    print("=" * 74)

    # 1) Pack 4 BF16 weight shards into Dual-Tier XENO-TFQ containers
    n_shards = 4
    shape = (512, 512)
    blobs = []
    shard_hashes = []
    raw_bytes = 0
    tfq_bytes = 0

    t0 = time.perf_counter()
    for i in range(n_shards):
        w_u16 = make_realistic_bf16_weights(shape, seed=100 + i)
        blob = encode_tfq(w_u16, seed=2765 + i)
        # Tier-1 fast progressive 4-bit preview
        w_t1 = decode_tfq_tier1(blob)
        # Tier-2 exact BF16 restoration
        w_exact = decode_tfq_exact(blob)
        assert np.array_equal(w_u16, w_exact), f"Shard {i} bit-exact mismatch!"

        raw_bytes += w_u16.nbytes
        tfq_bytes += len(blob)
        blobs.append(blob)
        shard_hashes.append(hashlib.sha256(blob).hexdigest())
    dt_ms = (time.perf_counter() - t0) * 1e3

    w0_f32 = (make_realistic_bf16_weights(shape, seed=100).astype(np.uint32) << 16).view(np.float32)
    w0_t1 = decode_tfq_tier1(blobs[0]).reshape(shape)
    t1_rmse = float(np.sqrt(np.mean((w0_f32 - w0_t1) ** 2)))

    print(f"\n[1] Dual-Tier XENO-TFQ Vault ({n_shards} BF16 shards, {raw_bytes/1024:.1f} KiB raw):")
    print(f"    Tier-1 (4-bit FWHT)   : RMSE = {t1_rmse:.5f} (fast progressive preview)")
    print(f"    Tier-2 (exact BF16)   : 4/4 shards verified memcmp == 0")
    print(f"    Vault size            : {tfq_bytes/1024:.1f} KiB ({100.0*tfq_bytes/raw_bytes:.2f}% of raw BF16) in {dt_ms:.1f} ms")

    # 2) Merkle SHA-256 root + Freivalds F_{2^61-1} matmul certificate
    root_hex = merkle_root_sha256([b for b in blobs])
    rng = np.random.default_rng(7)
    A = rng.integers(-64, 64, size=(128, 128), dtype=np.int64)
    B = rng.integers(-64, 64, size=(128, 128), dtype=np.int64)
    C_clean = A @ B

    res_clean = freivalds_certify_matmul(A, B, C_clean, rounds=4, seed=2765)
    cert = build_inference_certificate(
        shard_hashes=shard_hashes,
        freivalds_result=res_clean,
        model_id="xeno-demo-bf16-vault",
        extra={"merkle_root": root_hex},
    )
    assert res_clean["verified"] is True

    print(f"\n[2] Cryptographic Integrity Ledger:")
    print(f"    Merkle SHA-256 root   : {root_hex[:32]}...")
    print(f"    Freivalds F_(2^61-1)  : verified={res_clean['verified']} | false_accept <= {res_clean['false_accept_bound']}")
    print(f"    Certificate keys      : {list(cert.keys())}")

    # 3) Adversarial 1-bit tamper test (flip 1 LSB in C_clean[63, 63])
    C_tampered = C_clean.copy()
    C_tampered[63, 63] ^= 1
    res_bad = freivalds_certify_matmul(A, B, C_tampered, rounds=4, seed=2765)
    assert res_bad["verified"] is False

    tampered_blob = bytearray(blobs[0])
    tampered_blob[len(tampered_blob) // 2] ^= 0x01
    bad_root = merkle_root_sha256([bytes(tampered_blob)] + blobs[1:])
    assert bad_root != root_hex

    print(f"\n[3] 1-Bit Tamper Detection:")
    print(f"    Matmul 1-bit flip     : verified={res_bad['verified']} (REJECTED immediately)")
    print(f"    Checkpoint 1-bit flip : Merkle root changed={bad_root != root_hex} (REJECTED immediately)")
    print("\nPASS: Lossless BF16 vault + cryptographic tamper rejection verified.")


if __name__ == "__main__":
    main()
