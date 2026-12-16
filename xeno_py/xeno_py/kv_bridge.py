"""Adjoint Plato's Key KV-cache bridge (model A cache, model B queries).

A frozen KV cache (K_A, V_A) produced by model A is reused by model B without
recomputing the prefill: B's queries are mapped into A's key space with the
rectangular Procrustes adjoint fitted on paired anchors,

    B ~= mu_B + s * (A - mu_A) @ R^T          (R: d_B x d_A, R^T R = I)
    q_A_hat = R^T (q_B - mu_B) / s + mu_A

and attention runs over the untouched A cache. The cache arrays are never
rewritten, which is the structural "0 re-prefill" property. What this module
does NOT establish is language-model quality: it measures attention-output
fidelity against the oracle attention that model A's own query would give.
"""
import math

import numpy as np

__all__ = ["KVBridge", "fit_kv_bridge", "bridged_attention"]


class KVBridge:
    """Fitted rectangular Procrustes map from space B queries into space A keys."""

    def __init__(self, mu_a, mu_b, R, s, orth_err):
        self.mu_a = np.asarray(mu_a, dtype=np.float64)
        self.mu_b = np.asarray(mu_b, dtype=np.float64)
        self.R = np.asarray(R, dtype=np.float64)  # [d_B, d_A]
        self.s = float(s)
        self.orth_err = float(orth_err)
        self.d_b, self.d_a = self.R.shape

    def adjoint_query(self, q_b):
        """Map a space-B query to the A-key space: R^T (q_B - mu_B) / s + mu_A."""
        q = np.asarray(q_b, dtype=np.float64)
        if q.shape[-1] != self.d_b:
            raise ValueError(f"query dim {q.shape[-1]} != d_B {self.d_b}")
        inv_s = 1.0 / self.s if self.s > 0.0 else 1.0
        return ((q - self.mu_b) @ self.R) * inv_s + self.mu_a


def fit_kv_bridge(anchors_a, anchors_b):
    """Fit the bridge from paired anchors (rows i of A and B describe the same item)."""
    A = np.asarray(anchors_a, dtype=np.float64)
    B = np.asarray(anchors_b, dtype=np.float64)
    if A.ndim != 2 or B.ndim != 2 or A.shape[0] != B.shape[0]:
        raise ValueError(f"anchors must be 2D with equal rows, got {A.shape} and {B.shape}")
    if A.shape[0] < A.shape[1]:
        raise ValueError(f"need at least d_A={A.shape[1]} anchors, got {A.shape[0]}")
    mu_a = A.mean(axis=0)
    mu_b = B.mean(axis=0)
    Ac = A - mu_a
    Bc = B - mu_b
    U, S, Vt = np.linalg.svd(Bc.T @ Ac, full_matrices=False)  # [d_B, d_A]
    R = U @ Vt
    s = float(S.sum()) / max(float((Ac * Ac).sum()), 1e-12)
    if R.shape[0] >= R.shape[1]:
        gram, eye = R.T @ R, np.eye(R.shape[1])
    else:
        gram, eye = R @ R.T, np.eye(R.shape[0])
    return KVBridge(mu_a, mu_b, R, s, np.linalg.norm(gram - eye, ord="fro"))


def bridged_attention(keys_a, values_a, q_b, bridge, scale=None, engine="numpy"):
    """softmax((K_A @ q_A_hat) * scale) @ V_A over the frozen A cache.

    engine="numpy" uses a stable float64 softmax; engine="exact" routes through
    XenoExactKVHead (thermal-window exact attention). Returns the output vector.
    """
    K = np.ascontiguousarray(keys_a, dtype=np.float32)
    V = np.ascontiguousarray(values_a, dtype=np.float32)
    q_hat = bridge.adjoint_query(q_b).astype(np.float32)
    eff_scale = (1.0 / math.sqrt(K.shape[1])) if scale is None else float(scale)
    if engine == "exact":
        from .exact_kv import XenoExactKVHead

        with XenoExactKVHead(K, V) as head:
            return np.asarray(head.attend(q_hat, scale=eff_scale), dtype=np.float32)
    if engine != "numpy":
        raise ValueError(f"engine must be 'numpy' or 'exact', got {engine!r}")
    z = (K.astype(np.float64) @ q_hat.astype(np.float64)) * eff_scale
    z -= z.max()
    w = np.exp(z)
    w /= w.sum()
    return (w @ V.astype(np.float64)).astype(np.float32)
