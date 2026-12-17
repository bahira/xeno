"""Tests for #69: Clustered post-RoPE KV super-pages for deep transformer layers (L6-L23)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "xeno_py"))
from xeno_py.clustered_kv_pages import ClusteredKVSuperPages  # noqa: E402


def _apply_rope(x: np.ndarray, base: float = 10000.0) -> np.ndarray:
    T, D = x.shape
    half = D // 2
    inv_freq = 1.0 / (base ** (np.arange(0, half, dtype=np.float32) / half))
    pos = np.arange(T, dtype=np.float32)[:, None]
    angles = pos * inv_freq[None, :]
    c, s = np.cos(angles), np.sin(angles)
    x1, x2 = x[:, :half], x[:, half:]
    return np.concatenate([x1 * c - x2 * s, x1 * s + x2 * c], axis=1).astype(np.float32)


def test_clustered_post_rope_kv_exact_and_beats_chronological():
    rng = np.random.default_rng(2765)
    T, D = 4096, 64
    half = D // 2
    # Realistic deep-layer RoPE spectrum: energy concentrated in low-frequency
    # semantic channels (last quarter of pairs) + lower-amplitude high-freq channels.
    freq_weight = np.linspace(0.08, 2.0, half, dtype=np.float32)
    chan_scale = np.concatenate([freq_weight, freq_weight])[None, :]

    n_modes = 16
    modes = rng.standard_normal((n_modes, D)).astype(np.float32) * chan_scale
    assign = rng.integers(0, n_modes, size=T)
    pre_rope = modes[assign] + rng.standard_normal((T, D)).astype(np.float32) * 0.08
    keys = _apply_rope(pre_rope)

    idx_chrono = ClusteredKVSuperPages.build(keys, page_size=64, clustered=False)
    idx_clust = ClusteredKVSuperPages.build(keys, page_size=64, clustered=True, n_iters=10)

    k = 16
    chrono_pruned, clust_pruned = [], []
    for qi in range(8):
        q = keys[(qi * 503) % T] + rng.standard_normal(D).astype(np.float32) * 0.05
        gt_scores = keys @ q
        gt_ids = set(np.argsort(-gt_scores)[:k].tolist())

        ids_c, _, p_c = idx_chrono.exact_topk(q, k=k)
        ids_k, _, p_k = idx_clust.exact_topk(q, k=k)
        assert set(ids_c.tolist()) == gt_ids, "Chronological index missed exact Top-K!"
        assert set(ids_k.tolist()) == gt_ids, "Clustered index missed exact Top-K!"
        chrono_pruned.append(p_c)
        clust_pruned.append(p_k)

    mean_chrono = float(np.mean(chrono_pruned))
    mean_clust = float(np.mean(clust_pruned))
    assert mean_clust > mean_chrono + 20.0, (
        f"Expected clustered post-RoPE pages to prune much more than chronological: "
        f"clustered={mean_clust:.1f}% vs chrono={mean_chrono:.1f}%"
    )
    assert mean_clust >= 45.0, f"Expected >=45% pruning on clustered post-RoPE KV, got {mean_clust:.1f}%"
