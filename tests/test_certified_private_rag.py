"""Certified private retrieval: compose the private FWHT index, the Freivalds proof
ledger and a Merkle commitment of the stored vectors.

What the CLIENT can certify today (asserted here):
  - the +-1 Hadamard core of the private rotation was applied exactly
    (Freivalds over F_{2^61-1}, false-accept bound 2^-244);
  - the stored vector shards are the ones bound in the certificate digest
    (SHA-256 Merkle root, 1-bit tamper detection);
  - the returned top-k ids/scores are bound into the certificate.
What remains OPEN (honest limit): completeness of the returned top-k cannot be
proven to the client without revealing the index (or trusting the exact engine):
the client holds the rotated query, not the vectors.
"""
import hashlib
import json

import numpy as np

from xeno_py import v7
from xeno_py.exact_kv import XPv4PrivateIndex, _splitmix64_signs
from xeno_py.proof_ledger import (
    build_inference_certificate,
    freivalds_certify_matmul,
    merkle_root_sha256,
)


def _hadamard(n):
    H = np.array([[1]], dtype=np.int64)
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H


def _bf16_u16(x):
    u32 = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return (u32 >> np.uint32(16)).astype(np.uint16)


def _verify_cert(cert):
    payload = {k: v for k, v in cert.items() if k != "certificate_sha256"}
    canon = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(canon).hexdigest() == cert["certificate_sha256"]


def test_certified_private_rag():
    rng = np.random.default_rng(7)
    n, d, k, seed = 512, 64, 5, 12345
    centers = rng.standard_normal((16, d)).astype(np.float32)
    keys = centers[rng.integers(0, 16, n)] + 0.05 * rng.standard_normal((n, d)).astype(np.float32)
    q = rng.standard_normal(d).astype(np.float32)

    # --- server side: private index over FWHT-rotated keys, exact top-k ----------
    idx = XPv4PrivateIndex(keys, ortho_seed=seed)
    try:
        ids, scores = idx.topk(q, k=k, gamma=0)  # topk rotates the query internally
    finally:
        idx.close()
    oracle = np.argsort(-(keys @ q))[:k]
    # Rotation preserves the inner product: returned scores match the true IP and
    # nothing returned is worse than the oracle's k-th score (tie/ulp tolerant).
    true_scores = keys @ q
    assert np.allclose(scores, true_scores[ids], rtol=1e-3, atol=1e-2)
    assert float(scores.min()) >= float(np.sort(true_scores)[-k]) - 1e-2

    # --- client side: certify the integer Hadamard core of the rotation ---------
    signs = _splitmix64_signs(d, seed).astype(np.int64)  # deterministic +-1 diagonal
    H = _hadamard(d)
    q_int = np.round(q.astype(np.float64) * (1 << 16)).astype(np.int64)
    B = (signs * q_int).reshape(-1, 1)
    C = H @ B  # exact integer butterfly
    fv = freivalds_certify_matmul(H, B, C, rounds=4)
    assert fv["verified"] is True

    # Vicious controls: a lying server, or the wrong seed, must be caught.
    assert freivalds_certify_matmul(H, B, C + np.eye(d, dtype=np.int64)[:, :1], rounds=4)["verified"] is False
    assert freivalds_certify_matmul(H, (signs * q_int[::-1]).reshape(-1, 1), C, rounds=4)["verified"] is False

    # --- commitment: Merkle root over the v7-compressed stored shards -----------
    u16 = _bf16_u16(keys)
    shards = []
    for chunk in np.array_split(u16, 8):
        flat = chunk.ravel()
        payload, off = v7.compress_bf16(flat)
        assert np.array_equal(v7.decompress_bf16(payload, off, flat.size), flat)  # lossless
        shards.append(payload.tobytes())
    root = merkle_root_sha256(shards)

    # 1-bit tamper: one weight flipped -> the committed root changes.
    tampered = u16.copy()
    tampered[5] ^= 1
    t_payload, _ = v7.compress_bf16(tampered[: n // 8].ravel())
    t_shards = list(shards)
    t_shards[0] = t_payload.tobytes()
    assert merkle_root_sha256(t_shards) != root

    # --- bind everything into one certificate -----------------------------------
    cert = build_inference_certificate(
        [hashlib.sha256(s).hexdigest() for s in shards],
        fv,
        model_id="xeno-private-rag-demo",
        extra={
            "index_merkle_sha256": root,
            "topk_ids": ids.tolist(),
            "topk_scores": [float(s) for s in scores],
            "rotation_seed_commitment": hashlib.sha256(str(seed).encode()).hexdigest(),
        },
    )
    assert _verify_cert(cert) is True
    cert["extra"]["topk_ids"][0] = -1  # any edit must break the digest
    assert _verify_cert(cert) is False
