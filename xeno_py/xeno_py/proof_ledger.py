"""Cryptographic Model-Integrity & Freivalds F_{2^61-1} Proof Ledger.

Verifies matrix multiplications in the prime field F_{2^61 - 1} in O(k * N^2)
time (error probability <= 2^{-61 * k}) and binds shard hashes into a
deterministic SHA-256 Merkle root for auditable local AI inference outputs.
"""
import hashlib
import json
import time

import numpy as np

__all__ = [
    "MERSENNE_61",
    "freivalds_certify_matmul",
    "merkle_root_sha256",
    "build_inference_certificate",
]

MERSENNE_61 = (1 << 61) - 1


def _matvec_mod_p(M: np.ndarray, v: list[int], p: int) -> list[int]:
    rows, cols = M.shape
    out = [0] * rows
    # Exact Python arbitrary-precision inner sum avoids int64 overflow over 2^61-1
    for i in range(rows):
        row = M[i]
        acc = 0
        for j in range(cols):
            acc += (int(row[j]) % p) * v[j]
        out[i] = acc % p
    return out


def freivalds_certify_matmul(
    A_i64: np.ndarray,
    B_i64: np.ndarray,
    C_i64: np.ndarray,
    rounds: int = 4,
    seed: int = 2026,
) -> dict:
    """Verify A @ B == C over F_{2^61 - 1} using k Freivalds trials (error <= 2^{-61*k})."""
    A = np.asarray(A_i64, dtype=np.int64)
    B = np.asarray(B_i64, dtype=np.int64)
    C = np.asarray(C_i64, dtype=np.int64)
    if A.ndim != 2 or B.ndim != 2 or C.ndim != 2:
        raise ValueError("A, B, C must be 2D matrices")
    m, n = A.shape
    n2, p_cols = B.shape
    if n != n2 or C.shape != (m, p_cols):
        raise ValueError(f"Incompatible shapes: A{A.shape}, B{B.shape}, C{C.shape}")

    rng = np.random.default_rng(int(seed))
    p = MERSENNE_61
    mismatch_round = None
    for rnd in range(1, int(rounds) + 1):
        r = [int(x) % p for x in rng.integers(1, p, size=p_cols, dtype=np.int64)]
        br = _matvec_mod_p(B, r, p)
        abr = _matvec_mod_p(A, br, p)
        cr = _matvec_mod_p(C, r, p)
        if abr != cr:
            mismatch_round = rnd
            break

    passed = mismatch_round is None
    return {
        "field": "F_{2^61-1}",
        "rounds": int(rounds),
        "false_accept_bound": f"2^-{61 * int(rounds)}",
        "verified": passed,
        "failed_round": mismatch_round,
        "shape": [int(m), int(n), int(p_cols)],
    }


def merkle_root_sha256(chunks: list[bytes]) -> str:
    """Compute a binary SHA-256 Merkle root over an ordered list of byte chunks/hashes."""
    if not chunks:
        return hashlib.sha256(b"").hexdigest()
    level = [hashlib.sha256(b"\x00" + c).digest() for c in chunks]
    while len(level) > 1:
        nxt = []
        for i in range(0, len(level), 2):
            left = level[i]
            right = level[i + 1] if i + 1 < len(level) else left
            nxt.append(hashlib.sha256(b"\x01" + left + right).digest())
        level = nxt
    return level[0].hex()


def build_inference_certificate(
    shard_hashes: list[str],
    freivalds_result: dict,
    model_id: str,
    extra: dict | None = None,
) -> dict:
    """Bind model weights Merkle root and Freivalds computation verdict into a single JSON cert."""
    root = merkle_root_sha256([h.encode("utf-8") for h in shard_hashes])
    payload = {
        "model_id": model_id,
        "shard_count": len(shard_hashes),
        "weights_merkle_sha256": root,
        "freivalds": freivalds_result,
        "timestamp_utc": int(time.time()),
    }
    if extra:
        payload["extra"] = extra
    canon = json.dumps(payload, sort_keys=True).encode("utf-8")
    payload["certificate_sha256"] = hashlib.sha256(canon).hexdigest()
    return payload
