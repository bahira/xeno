import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "xeno_py"))

from xeno_py.kv_bridge import bridged_attention, fit_kv_bridge


def _cos(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))


def _setup(seed=11, d_a=64, d_b=128, t=2048, dv=32, n_anchor=1024):
    rng = np.random.default_rng(seed)
    q_qr, _ = np.linalg.qr(rng.standard_normal((d_b, d_a)), mode="reduced")
    R_true = q_qr
    mu_a = rng.standard_normal(d_a) * 0.5
    mu_b = rng.standard_normal(d_b) * 0.25
    s_true = 1.85

    def to_b(a):
        return mu_b + s_true * ((a - mu_a) @ R_true.T)

    anchors_a = rng.standard_normal((n_anchor, d_a))
    anchors_b = to_b(anchors_a) + rng.standard_normal((n_anchor, d_b)) * 0.01
    keys = rng.standard_normal((t, d_a)).astype(np.float32)
    values = rng.standard_normal((t, dv)).astype(np.float32)
    return rng, to_b, anchors_a, anchors_b, keys, values, s_true


def _attn_oracle(keys, values, q_a):
    scale = 1.0 / np.sqrt(keys.shape[1])
    z = (keys.astype(np.float64) @ q_a.astype(np.float64)) * scale
    z -= z.max()
    w = np.exp(z)
    w /= w.sum()
    return (w @ values.astype(np.float64)), int(np.argmax(w))


def test_kv_bridge_matches_oracle_without_touching_cache():
    rng, to_b, anc_a, anc_b, keys, values, s_true = _setup()
    bridge = fit_kv_bridge(anc_a, anc_b)
    assert bridge.orth_err < 1e-9
    assert abs(bridge.s - s_true) < 0.02

    keys_before, values_before = keys.copy(), values.copy()
    n_q, cos_sum, top1_ok = 20, 0.0, 0
    for _ in range(n_q):
        j = int(rng.integers(0, keys.shape[0]))
        q_a = keys[j] * 3.0  # peaked attention on item j
        q_b = to_b(q_a) + rng.standard_normal(bridge.d_b) * 0.01
        ref, ref_top = _attn_oracle(keys, values, q_a)
        out = bridged_attention(keys, values, q_b, bridge)
        cos_sum += _cos(out, ref)
        z = (keys.astype(np.float64) @ bridge.adjoint_query(q_b)) / np.sqrt(keys.shape[1])
        top1_ok += int(int(np.argmax(z)) == ref_top)

    assert top1_ok == n_q
    assert cos_sum / n_q > 0.999
    # Structural zero re-prefill: the cache is bit-for-bit untouched.
    assert np.array_equal(keys, keys_before)
    assert np.array_equal(values, values_before)


def test_kv_bridge_negative_control_shuffled_anchors_fail():
    rng, to_b, anc_a, anc_b, keys, values, _ = _setup(seed=12)
    bad = fit_kv_bridge(anc_a, anc_b[rng.permutation(anc_b.shape[0])])  # broken pairing
    n_q, top1_ok = 20, 0
    for _ in range(n_q):
        j = int(rng.integers(0, keys.shape[0]))
        q_a = keys[j] * 3.0
        q_b = to_b(q_a)
        _, ref_top = _attn_oracle(keys, values, q_a)
        z = keys.astype(np.float64) @ bad.adjoint_query(q_b)
        top1_ok += int(int(np.argmax(z)) == ref_top)
    assert top1_ok <= n_q // 2, f"negative control unexpectedly recovered {top1_ok}/{n_q}"


def test_kv_bridge_exact_engine_agrees_with_numpy_engine():
    rng, to_b, anc_a, anc_b, keys, values, _ = _setup(seed=13, t=1024)
    bridge = fit_kv_bridge(anc_a, anc_b)
    j = 321
    q_b = to_b(keys[j] * 3.0)
    out_np = bridged_attention(keys, values, q_b, bridge, engine="numpy")
    out_ex = bridged_attention(keys, values, q_b, bridge, engine="exact")
    assert _cos(out_np, out_ex) > 0.9999
