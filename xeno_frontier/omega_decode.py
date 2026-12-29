"""Certified exact-integer top-k & envelope sampling bridge to omega-inference (MIT).

Uses ``bahira/omega-inference`` directly when installed (Apache-2.0 optional dep),
and otherwise provides a self-contained arbitrary-precision Python ``int``
fallback implementing the same exact integer margin certificate and exact
envelope categorical sampling contracts.
"""
from __future__ import annotations

import random
from typing import Any, Callable, Sequence

import numpy as np

try:
    import omega_inference as _omega  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - optional dependency
    _omega = None


def has_upstream_omega() -> bool:
    """Return True if the ``omega-inference`` package is importable."""
    return _omega is not None


def _quantize_exact_int(logits: np.ndarray, scale_bits: int = 16) -> tuple[list[int], int]:
    if scale_bits < 1 or scale_bits > 30:
        raise ValueError("scale_bits must be in [1, 30]")
    arr = np.asarray(logits, dtype=np.float64).ravel()
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("logits must be non-empty and finite")
    scale = 1 << scale_bits
    scaled = np.rint(arr * scale)
    if float(np.max(np.abs(scaled))) >= float(1 << 62):
        raise ValueError(f"logits overflow int64 at scale_bits={scale_bits}")
    return scaled.astype(np.int64).tolist(), scale


def _fallback_certified_topk(
    lo_int: Sequence[int],
    hi_int: Sequence[int],
    exact_fn: Callable[[int], int],
    k: int,
) -> tuple[list[int], int]:
    """Exact integer branch-and-bound top-k support certificate.

    Returns ``(support_indices, exact_evals)`` such that the true top-k indices
    are provably contained in ``support_indices``.
    """
    n = len(lo_int)
    if k < 1 or k > n:
        raise ValueError(f"k={k} out of range [1, {n}]")
    lo_cur = [int(x) for x in lo_int]
    hi_cur = [int(x) for x in hi_int]
    evals = 0

    while True:
        kth_lb = max(lo_cur) if k == 1 else sorted(lo_cur, reverse=True)[k - 1]
        active = [i for i in range(n) if hi_cur[i] >= kth_lb]
        if len(active) <= k:
            return sorted(active, key=lambda i: (-lo_cur[i], i)), evals
        # If every active item is already exact, handle ties deterministically.
        unresolved = [i for i in active if lo_cur[i] < hi_cur[i]]
        if not unresolved:
            return sorted(active, key=lambda i: (-lo_cur[i], i)), evals
        # Evaluate the unresolved candidate with the highest upper bound (widest tie-breaker).
        pick = max(unresolved, key=lambda i: (hi_cur[i], hi_cur[i] - lo_cur[i], -i))
        val = int(exact_fn(pick))
        lo_cur[pick] = val
        hi_cur[pick] = val
        evals += 1


def certify_logits_topk(
    logits: np.ndarray,
    *,
    k: int = 1,
    scale_bits: int = 16,
    slack_bits: int = 0,
) -> dict[str, Any]:
    """Certify the top-k support of a logit vector using exact integer arithmetic.

    When ``slack_bits == 0``, bounds are tight (``lo == hi == quantized``) so
    the certificate proves top-k membership with ``0`` lazy re-evaluations,
    matching the ``K = 1`` exact-head regime in ``omega-inference``.
    When ``slack_bits > 0``, each candidate starts with a symmetric integer box
    ``[q - 2^slack_bits, q + 2^slack_bits]`` and lazy exact reads resolve only
    the frontier.
    """
    q_int, scale = _quantize_exact_int(logits, scale_bits=scale_bits)
    n = len(q_int)
    if k < 1 or k > n:
        raise ValueError(f"k={k} out of range [1, {n}]")
    slack = (1 << slack_bits) if slack_bits > 0 else 0
    lo_int = [v - slack for v in q_int]
    hi_int = [v + slack for v in q_int]

    backend = "exact_int_fallback"
    support, evals = _fallback_certified_topk(lo_int, hi_int, q_int.__getitem__, k)

    # Independent certificate verification against ground-truth integer ordering.
    true_sorted = sorted(range(n), key=lambda i: (-q_int[i], i))
    kth_true = q_int[true_sorted[k - 1]]
    required = {i for i in range(n) if q_int[i] >= kth_true}
    top_k_covered = set(true_sorted[:k]).issubset(set(support))
    exact_argmax = int(np.argmax(np.asarray(logits, dtype=np.float64)))
    cert_argmax = int(support[0])

    # Margin between k-th winning quantized score and best excluded score.
    excluded = [q_int[i] for i in range(n) if i not in set(support)]
    margin_int = (kth_true - max(excluded)) if excluded else 0

    return {
        "backend": backend,
        "upstream_omega_installed": _omega is not None,
        "n": n,
        "k": k,
        "scale": scale,
        "slack": slack,
        "support": [int(i) for i in support],
        "support_size": len(support),
        "evals_used": int(evals),
        "margin_int": int(margin_int),
        "margin_float": float(margin_int) / float(scale),
        "argmax_cert": cert_argmax,
        "argmax_exact": exact_argmax,
        "argmax_match": bool(q_int[cert_argmax] == q_int[exact_argmax]),
        "top_k_covered": bool(top_k_covered),
        "all_ties_covered": bool(required.issubset(set(support))),
        "verified": bool(top_k_covered and q_int[cert_argmax] == q_int[exact_argmax]),
    }


def certified_envelope_sample(
    lo_weights: Sequence[int],
    hi_weights: Sequence[int],
    exact_weights: Sequence[int],
    rng: random.Random | None = None,
) -> tuple[int, int]:
    """Exact categorical sampling under non-negative integer weight envelopes.

    Draws ``idx ~ P(i) = exact_weights[i] / sum(exact_weights)`` while lazily
    reading ``exact_weights[i]`` only when the cumulative envelope interval
    cannot resolve the draw ``u`` unambiguously. Returns ``(idx, weights_read)``.
    """
    n = len(lo_weights)
    if n == 0 or len(hi_weights) != n or len(exact_weights) != n:
        raise ValueError("lo_weights, hi_weights, and exact_weights must have equal non-zero length")

    lo = [int(x) for x in lo_weights]
    hi = [int(x) for x in hi_weights]
    exact = [int(x) for x in exact_weights]
    for i in range(n):
        if lo[i] < 0 or not (lo[i] <= exact[i] <= hi[i]):
            raise ValueError(f"envelope invariant violated at index {i}")

    if rng is None:
        rng = random.Random()

    if _omega is not None and hasattr(_omega, "envelope_sample"):
        # omega_inference.envelope_sample accepts (lo, hi, oracle) directly.
        try:
            idx, seen = _omega.envelope_sample(lo, hi, exact.__getitem__)
            return int(idx), int(seen)
        except Exception:
            pass

    # Self-contained exact rejection/envelope sampler using arbitrary-precision ints.
    total_hi = sum(hi)
    if total_hi <= 0:
        raise ValueError("sum(hi_weights) must be > 0")
    resolved = [False] * n
    reads = 0

    while True:
        u = rng.randrange(total_hi)
        acc = 0
        for i in range(n):
            acc += hi[i]
            if u < acc:
                prev_acc = acc - hi[i]
                offset = u - prev_acc
                if offset < lo[i]:
                    return i, reads
                if not resolved[i]:
                    val = exact[i]
                    lo[i] = val
                    hi[i] = val
                    resolved[i] = True
                    reads += 1
                    total_hi = sum(hi)
                if offset < hi[i]:
                    return i, reads
                break
