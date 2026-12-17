"""Unit tests for cross-size Adjoint Plato KV Bridge (e.g. Qwen2.5-0.5B 24L/64D -> 1.5B 28L/128D, issue #71)."""
import importlib.util
import os
import sys

import numpy as np
import pytest

pytest.importorskip("transformers")


def _load_bench_module():
    path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "real-kv-validation",
        "bench_real_kv_bridge.py",
    )
    spec = importlib.util.spec_from_file_location("bench_real_kv_bridge", path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "xeno_py"))
    spec.loader.exec_module(mod)
    return mod


def test_cross_size_layer_mapping_and_rectangular_procrustes():
    mod = _load_bench_module()

    # Verify monotone mapping for Qwen2.5-0.5B (24 layers) -> Qwen2.5-1.5B (28 layers)
    mapped = [mod.map_index(lb, 28, 24) for lb in range(28)]
    assert mapped[0] == 0 and mapped[-1] == 23
    assert all(mapped[i] <= mapped[i + 1] for i in range(27))

    # Build a synthetic cross-dimension cache: A = (2 layers, 2 kv_heads, T=128, d=64),
    # B = (3 layers, 2 kv_heads, T=128, d=128) linked by an isometric embedding (T > d for full rank).
    rng = np.random.default_rng(2765)
    Q_iso, _ = np.linalg.qr(rng.standard_normal((128, 64)))
    Q_iso = Q_iso.astype(np.float32)  # [128, 64], Q_iso.T @ Q_iso = I_64

    cache_a, cache_b = {}, {}
    for la in range(2):
        ka = rng.standard_normal((2, 128, 64)).astype(np.float32)
        va = rng.standard_normal((2, 128, 64)).astype(np.float32)
        cache_a[la] = (ka, va)
    for lb in range(3):
        la = mod.map_index(lb, 3, 2)
        ka, va = cache_a[la]
        kb = ka @ Q_iso.T
        vb = va @ Q_iso.T
        cache_b[lb] = (kb, vb)

    key_b, val_b, layer_map = mod.fit_bridges(cache_a, cache_b, shuffle=False)
    assert len(key_b) == 3 and len(val_b) == 3
    assert layer_map == {0: 0, 1: 0, 2: 1} or layer_map == {0: 0, 1: 1, 2: 1}

    # Check exact inner-product preservation on rectangular 64D <-> 128D bridge
    ha, kb = key_b[0][0]
    q_b = rng.standard_normal((8, 128)).astype(np.float32) @ (Q_iso @ Q_iso.T)
    q_a = kb.adjoint_query(q_b)
    scores_bridged = q_a @ cache_a[layer_map[0]][0][ha].T
    scores_true = q_b @ cache_b[0][0][0].T
    max_err = float(np.max(np.abs(scores_bridged - scores_true)))
    assert max_err < 1e-3, f"Rectangular KV bridge score error too large: {max_err}"

    # Check value inverse mapping recovers B-space output
    _, vb = val_b[0][0]
    out_a = cache_a[layer_map[0]][1][ha][:4]
    out_b_rec = mod.vb_inverse(vb, out_a)
    out_b_true = cache_b[0][1][0][:4]
    assert float(np.max(np.abs(out_b_rec - out_b_true))) < 1e-3
