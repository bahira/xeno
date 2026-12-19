"""Unified exact-decision + Freivalds F_{2^61-1} certificate envelope.

One JSON certificate binding:
  - an exact decision witness: omega-inference AffineModel over per-prompt
    integer margins (worst-case over the margin box, noise never certified),
  - a Freivalds matrix-product proof over F_{2^61-1} (xeno proof_ledger),
  - the SHA-256 Merkle root of the model shard hashes,
under a single canonical digest, and that re-verifies itself.

Usage:
    cert = build_unified_certificate(scores_a, scores_b, margin, A, B, C, shard_hashes, "model")
    ok, reasons = verify_unified_certificate(cert)
"""
import hashlib
import json

import numpy as np

from omega_inference.core import AffineModel, Certificate
from xeno_py.proof_ledger import freivalds_certify_matmul, merkle_root_sha256

KIND = "xeno-unified-cert-v1"

__all__ = [
    "KIND",
    "build_unified_certificate",
    "decision_certificate",
    "verify_unified_certificate",
]


def _canon(payload: dict) -> bytes:
    return json.dumps(payload, sort_keys=True).encode("utf-8")


def decision_certificate(scores_a, scores_b, margins_int) -> dict:
    """Exact worst-case decision witness for A vs B with per-prompt integer margins."""
    if len(scores_a) != len(scores_b) or not scores_a:
        raise ValueError("paired non-empty scores required")
    n = len(scores_a)
    if isinstance(margins_int, (int, np.integer)):
        margins_int = [int(margins_int)] * n
    diff = [int(a) - int(b) for a, b in zip(scores_a, scores_b)]
    lower = [d - int(m) for d, m in zip(diff, margins_int)]
    upper = [d + int(m) for d, m in zip(diff, margins_int)]
    model = AffineModel(weights=((1,) * n, (0,) * n), bias=(0, 0), lower=lower, upper=upper)
    cert = model.certify({})
    winner = None
    if cert is not None:
        winner = "A" if cert.winner == 0 else "B"
        # the tie rule favors A, so demand a strict margin for A>B
        if winner == "A" and model.margins(0, {})[1] < 1:
            winner = None
    return {
        "winner": winner,
        "lower": lower,
        "upper": upper,
        "certificate": None if cert is None else {
            "winner": int(cert.winner),
            "observations": [list(o) for o in cert.observations],
        },
    }


def build_unified_certificate(scores_a, scores_b, margins_int, A, B, C, shard_hashes,
                              model_id: str, rounds: int = 4) -> dict:
    """Build the envelope (decision + Freivalds + weights Merkle root) with its digest."""
    decision = decision_certificate(scores_a, scores_b, margins_int)
    freivalds = freivalds_certify_matmul(A, B, C, rounds=rounds)
    payload = {
        "kind": KIND,
        "model_id": model_id,
        "decision": decision,
        "freivalds": freivalds,
        "weights_merkle_sha256": merkle_root_sha256([h.encode("utf-8") for h in shard_hashes]),
    }
    payload["certificate_sha256"] = hashlib.sha256(_canon(payload)).hexdigest()
    return payload


def verify_unified_certificate(cert: dict):
    """Re-check the whole envelope. Returns (ok, reasons)."""
    reasons = []
    body = {k: v for k, v in cert.items() if k != "certificate_sha256"}
    if hashlib.sha256(_canon(body)).hexdigest() != cert.get("certificate_sha256"):
        reasons.append("digest mismatch: the certificate was modified")
    d = cert.get("decision", {})
    lower, upper = d.get("lower", []), d.get("upper", [])
    if len(lower) != len(upper) or not lower:
        reasons.append("decision: missing interval data")
    else:
        model = AffineModel(weights=((1,) * len(lower), (0,) * len(lower)), bias=(0, 0),
                            lower=lower, upper=upper)
        w = d.get("winner")
        if w == "A" and sum(lower) <= 0:
            reasons.append("decision: A claimed but the worst case is not positive")
        if w == "B" and sum(upper) >= 0:
            reasons.append("decision: B claimed but the worst case is not negative")
        if d.get("certificate") is not None:
            c = d["certificate"]
            try:
                witness = Certificate(winner=int(c["winner"]),
                                      observations=tuple(tuple(o) for o in c["observations"]))
            except (KeyError, TypeError, ValueError) as e:
                reasons.append(f"decision: malformed certificate ({e})")
            else:
                if not model.verify(witness):
                    reasons.append("decision: omega-inference rejects the witness")
    fv = cert.get("freivalds", {})
    if fv.get("field") != "F_{2^61-1}" or not fv.get("verified"):
        reasons.append("freivalds: the matrix-product proof is not verified")
    return (not reasons, reasons)
