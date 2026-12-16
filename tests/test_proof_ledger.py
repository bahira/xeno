import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "xeno_py"))

from xeno_py.proof_ledger import (
    MERSENNE_61,
    build_inference_certificate,
    freivalds_certify_matmul,
    merkle_root_sha256,
)


def test_freivalds_certification_and_1bit_tamper_detection():
    rng = np.random.default_rng(2026)
    A = rng.integers(-10000, 10000, size=(32, 48), dtype=np.int64)
    B = rng.integers(-10000, 10000, size=(48, 24), dtype=np.int64)
    C = (A @ B) % MERSENNE_61

    ok = freivalds_certify_matmul(A, B, C, rounds=4, seed=42)
    assert ok["verified"] is True
    assert ok["failed_round"] is None
    assert ok["false_accept_bound"] == "2^-244"

    # Negative control: 1-element / 1-bit tamper must be caught in round 1
    C_bad = C.copy()
    C_bad[11, 7] ^= 1
    bad = freivalds_certify_matmul(A, B, C_bad, rounds=4, seed=42)
    assert bad["verified"] is False
    assert bad["failed_round"] == 1


def test_merkle_root_and_inference_certificate_tamper_detection():
    shards = [f"sha256-shard-{i}" for i in range(5)]
    root_a = merkle_root_sha256([s.encode("utf-8") for s in shards])
    root_b = merkle_root_sha256([s.encode("utf-8") for s in shards])
    assert root_a == root_b

    shards_tampered = list(shards)
    shards_tampered[2] = "sha256-shard-2-tampered"
    root_t = merkle_root_sha256([s.encode("utf-8") for s in shards_tampered])
    assert root_t != root_a

    cert = build_inference_certificate(
        shards, {"verified": True, "rounds": 4}, model_id="LiquidAI/LFM3-1.7B"
    )
    assert cert["weights_merkle_sha256"] == root_a
    assert len(cert["certificate_sha256"]) == 64
