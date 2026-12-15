"""Tests for orthogonal rotation, XPv4PrivateIndex, and XenoExactKVHead."""
import os
import sys

import pytest

pytest.importorskip("numpy")
import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_XENO_PY_DIR = os.path.join(_REPO, "xeno_py")
if _XENO_PY_DIR not in sys.path:
    sys.path.insert(0, _XENO_PY_DIR)

from xeno_py.exact_kv import (
    XPv4PrivateIndex,
    XenoExactKVHead,
    next_pow2,
    orthogonal_rotate,
)


def _make_clustered_kv(t, d, dv=32, n_clusters=16, cluster_std=0.25, center_norm=20.0, seed=123):
    """Generate a realistic multi-cluster structured KV cache."""
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((n_clusters, d)).astype(np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    centers *= np.float32(center_norm)

    # Contiguous blocks per cluster as in semantic/temporal KV attention pages.
    assign = np.repeat(np.arange(n_clusters), (t + n_clusters - 1) // n_clusters)[:t]
    noise = rng.standard_normal((t, d)).astype(np.float32) * np.float32(cluster_std)
    keys = np.ascontiguousarray(centers[assign] + noise, dtype=np.float32)
    values = np.ascontiguousarray(rng.standard_normal((t, dv)).astype(np.float32))
    return keys, values, centers


def _fp64_attention_oracle(keys, values, query, scale=None):
    d = keys.shape[1]
    eff_scale = (1.0 / np.sqrt(d)) if scale is None else float(scale)
    logits = (keys.astype(np.float64) @ query.astype(np.float64)) * eff_scale
    m_star = float(np.max(logits))
    w = np.exp(logits - m_star)
    z = float(np.sum(w))
    p = w / z
    ln_z = m_star + np.log(z)
    entropy = float(-np.sum(p * np.where(p > 0.0, np.log(np.maximum(p, 1e-300)), 0.0)))
    n_eff = float(np.exp(entropy))
    out = (p @ values.astype(np.float64)).astype(np.float32)
    return out, ln_z, n_eff


def _fp64_topk_oracle(keys, query, k, gamma=0, score_scale=1.0):
    d = keys.shape[1]
    eff_scale = (1.0 / np.sqrt(d)) if (score_scale is None or score_scale <= 0.0) else float(score_scale)
    dots = keys.astype(np.float64) @ query.astype(np.float64)
    if gamma == 1:
        kn2 = np.sum(keys.astype(np.float64) ** 2, axis=1)
        scores = (dots - 0.5 * kn2) * eff_scale
    else:
        scores = dots * eff_scale
    order = np.argsort(-scores, kind="stable")[:k]
    return order.astype(np.uint32), scores[order].astype(np.float32)


def test_next_pow2_and_validation():
    assert next_pow2(1) == 1
    assert next_pow2(2) == 2
    assert next_pow2(3) == 4
    assert next_pow2(48) == 64
    assert next_pow2(64) == 64
    assert next_pow2(65) == 128

    for bad in (0, -4, True, 1.5, "64"):
        with pytest.raises(ValueError):
            next_pow2(bad)


@pytest.mark.parametrize("d", [48, 64])
def test_orthogonal_rotate_preserves_dots_and_norms(d):
    rng = np.random.default_rng(1000 + d)
    x = rng.standard_normal((128, d)).astype(np.float32)
    y = rng.standard_normal((64, d)).astype(np.float32)

    rx = orthogonal_rotate(x, seed=42)
    ry = orthogonal_rotate(y, seed=42)

    assert rx.dtype == np.float32
    assert rx.shape == (128, next_pow2(d))
    assert ry.shape == (64, next_pow2(d))

    # Deterministic for same seed, distinct for different seed
    rx_again = orthogonal_rotate(x, seed=42)
    assert np.array_equal(rx, rx_again)
    rx_other = orthogonal_rotate(x, seed=43)
    assert not np.allclose(rx, rx_other)

    # Pairwise dot products preserved to < 1e-4
    ref_dots = x.astype(np.float64) @ y.astype(np.float64).T
    rot_dots = rx.astype(np.float64) @ ry.astype(np.float64).T
    max_dot_err = float(np.max(np.abs(rot_dots - ref_dots)))
    assert max_dot_err < 1e-4, f"D={d}: max_dot_err={max_dot_err}"

    # L2 norms preserved to < 1e-4
    ref_norms = np.linalg.norm(x.astype(np.float64), axis=1)
    rot_norms = np.linalg.norm(rx.astype(np.float64), axis=1)
    max_norm_err = float(np.max(np.abs(rot_norms - ref_norms)))
    assert max_norm_err < 1e-4, f"D={d}: max_norm_err={max_norm_err}"

    # 1D query rotation works seamlessly too
    q1d = x[0]
    rq1d = orthogonal_rotate(q1d, seed=42)
    assert rq1d.shape == (next_pow2(d),)
    assert np.allclose(rq1d, rx[0])


def test_xpv4_private_index_lifecycle_and_validation():
    rng = np.random.default_rng(7)
    keys = rng.standard_normal((100, 48)).astype(np.float32)

    for bad_seed in (0, None, False, 1.5):
        with pytest.raises(ValueError):
            XPv4PrivateIndex(keys, ortho_seed=bad_seed)

    with XPv4PrivateIndex(keys, ortho_seed=42, prefilter="off") as idx:
        assert not idx.closed
        assert idx.n == 100
        assert idx.d == 48
        assert idx.d_rot == 64
        assert idx._index.d == 64

        # Rebuild in-place via .build(...)
        new_keys = rng.standard_normal((80, 64)).astype(np.float32)
        idx.build(new_keys, ortho_seed=99, prefilter="off")
        assert idx.n == 80
        assert idx.d == 64
        assert idx.d_rot == 64
        got_idx, _ = idx.topk(new_keys[3], k=1, gamma=1)
        assert int(got_idx[0]) == 3

    assert idx.closed
    with pytest.raises(RuntimeError):
        idx.topk(new_keys[0], k=1)

    # Classmethod .build(...) also works
    with XPv4PrivateIndex.build(keys, ortho_seed=77, prefilter="off") as idx2:
        got_idx, _ = idx2.topk(keys[5], k=1, gamma=1)
        assert int(got_idx[0]) == 5


@pytest.mark.parametrize("d", [48, 64])
def test_xpv4_private_index_zero_miss_gamma0_and_gamma1(d):
    n = 2048
    keys, _, centers = _make_clustered_kv(n, d, n_clusters=16, cluster_std=0.06, center_norm=1.0, seed=200 + d)
    rng = np.random.default_rng(300 + d)
    values = rng.standard_normal((n, 24)).astype(np.float32)

    with XPv4PrivateIndex(keys, ortho_seed=42, prefilter="off") as idx:
        for qi in range(3):
            q = (centers[(qi * 5) % len(centers)] + rng.standard_normal(d).astype(np.float32) * 0.03).astype(np.float32)
            for gamma in (0, 1):
                for score_scale in (1.0, None):
                    got_idx, got_scr = idx.topk(q, k=16, gamma=gamma, score_scale=score_scale)
                    ref_idx, ref_scr = _fp64_topk_oracle(keys, q, k=16, gamma=gamma, score_scale=score_scale)
                    misses = len(set(ref_idx.tolist()) - set(got_idx.tolist()))
                    assert misses == 0, f"D={d}, gamma={gamma}, scale={score_scale}: {misses} misses"
                    max_scr_err = float(np.max(np.abs(got_scr.astype(np.float64) - ref_scr.astype(np.float64))))
                    assert max_scr_err < 1e-4

        # Verify softmax_o2 (explicit values & aliased None) and dinkelbach
        q = (centers[2] * 16.0 + rng.standard_normal(d).astype(np.float32) * 0.1).astype(np.float32)
        out_v = idx.softmax_o2(q, values=values, beta=1.0, delta_cut=28.0, gamma=0, score_scale=None, return_stats=True)
        ref_v, ref_lnz, ref_neff = _fp64_attention_oracle(keys, values, q, scale=None)
        assert float(np.max(np.abs(out_v["ev"].astype(np.float64) - ref_v.astype(np.float64)))) < 1e-4
        assert abs(out_v["ln_z"] - ref_lnz) < 1e-4
        assert abs(out_v["n_eff"] - ref_neff) / max(1.0, ref_neff) < 1e-4

        out_k = idx.softmax_o2(q, values=None, beta=1.0, delta_cut=28.0, gamma=0, score_scale=None)
        ref_k, _, _ = _fp64_attention_oracle(keys, keys, q, scale=None)
        assert out_k["ev"].shape == (d,)
        assert float(np.max(np.abs(out_k["ev"].astype(np.float64) - ref_k.astype(np.float64)))) < 1e-4

        qa = (centers[4] + rng.standard_normal(d).astype(np.float32) * 0.04).astype(np.float32)
        qb = (0.3 * centers[9] + rng.standard_normal(d).astype(np.float32) * 0.05).astype(np.float32)
        dens = keys.astype(np.float64) @ qb.astype(np.float64)
        c_offset = float(-np.min(dens) + 2.0)
        ratios = (keys.astype(np.float64) @ qa.astype(np.float64)) / (dens + c_offset)
        ref_best = int(np.argmax(ratios))
        got_dk = idx.dinkelbach(qa, qb, c_offset=c_offset, max_iters=16)
        assert got_dk["best_idx"] == ref_best
        assert abs(got_dk["best_ratio"] - float(ratios[ref_best])) < 1e-4


@pytest.mark.parametrize("t,d,ortho_seed", [
    (1000, 64, 0),
    (1000, 64, 42),
    (4096, 64, 0),
    (4096, 64, 42),
    (1000, 48, 42),
])
def test_xeno_exact_kv_head_clustered_parity_and_pruning(t, d, ortho_seed):
    keys, values, centers = _make_clustered_kv(
        t=t, d=d, dv=48, n_clusters=16, cluster_std=0.25, center_norm=20.0, seed=500 + t + d
    )
    rng = np.random.default_rng(700 + t + d)
    # Query aligned to one semantic cluster so other clusters fall outside 28-nat window
    q = np.ascontiguousarray(centers[3] + rng.standard_normal(d).astype(np.float32) * 0.1, dtype=np.float32)

    ref_out, ref_lnz, ref_neff = _fp64_attention_oracle(keys, values, q, scale=None)

    with XenoExactKVHead(keys, values, ortho_seed=ortho_seed) as head:
        out_only = head.attend(q, scale=None, delta_cut=28.0, return_stats=False)
        out, stats = head.attend(q, scale=None, delta_cut=28.0, return_stats=True)

    assert np.array_equal(out_only, out)
    max_abs_err = float(np.max(np.abs(out.astype(np.float64) - ref_out.astype(np.float64))))
    assert max_abs_err < 1e-4, f"T={t}, D={d}, seed={ortho_seed}: max_abs_err={max_abs_err}"
    assert stats["prune_ratio"] > 0.5, f"T={t}, D={d}, seed={ortho_seed}: prune_ratio={stats['prune_ratio']}"
    assert abs(stats["ln_z"] - ref_lnz) < 1e-4
    assert abs(stats["n_eff"] - ref_neff) / max(1.0, ref_neff) < 1e-4
    assert 1 <= stats["surviving_vecs"] <= t


def test_xeno_exact_kv_head_arbitrary_small_t_and_custom_scale():
    rng = np.random.default_rng(999)
    for t in (1, 7, 257):
        keys = rng.standard_normal((t, 32)).astype(np.float32)
        values = rng.standard_normal((t, 16)).astype(np.float32)
        q = rng.standard_normal(32).astype(np.float32)
        for ortho_seed in (0, 42):
            ref_out, ref_lnz, _ = _fp64_attention_oracle(keys, values, q, scale=0.5)
            with XenoExactKVHead(keys, values, ortho_seed=ortho_seed) as head:
                out, stats = head.attend(q, scale=0.5, delta_cut=28.0, return_stats=True)
            assert float(np.max(np.abs(out.astype(np.float64) - ref_out.astype(np.float64)))) < 1e-4
            assert abs(stats["ln_z"] - ref_lnz) < 1e-4
