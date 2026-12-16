"""Tests for Vocabulary Horizon C ABI and Python bindings (xeno_py.vocab_horizon)."""
import gc
import os
import sys

import numpy as np
import pytest

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_XENO_PY_DIR = os.path.join(_REPO, "xeno_py")
if _XENO_PY_DIR not in sys.path:
    sys.path.insert(0, _XENO_PY_DIR)

from xeno_py.vocab_horizon import VocabHorizon, XenoVHStats, load_vocab_horizon_lib  # noqa: E402


def _make_clustered_weights(vocab, dim, n_clusters=32, cluster_std=0.05, seed=42):
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((n_clusters, dim)).astype(np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    assign = np.repeat(np.arange(n_clusters), (vocab + n_clusters - 1) // n_clusters)[:vocab]
    noise = rng.standard_normal((vocab, dim)).astype(np.float32) * cluster_std
    scales = rng.uniform(0.7, 1.3, size=(vocab, 1)).astype(np.float32)
    weights = np.ascontiguousarray((centers[assign] + noise) * scales, dtype=np.float32)
    return weights, centers


def _assert_topk_exact(vh, x, k):
    logits = vh.dense_logits(x)
    assert logits.shape == (vh.vocab,)
    assert logits.dtype == np.float32

    k_eff = min(k, vh.vocab)
    ref_ids = np.argsort(-logits.astype(np.float64), kind="stable")[:k_eff].astype(np.uint32)
    ref_scores = logits[ref_ids]

    got_ids, got_scores, stats = vh.topk(x, k=k, return_stats=True)
    assert got_ids.dtype == np.uint32
    assert got_scores.dtype == np.float32
    assert set(got_ids.tolist()) == set(ref_ids.tolist())
    assert np.array_equal(got_ids, ref_ids)
    assert np.array_equal(got_scores, ref_scores)
    assert stats["rows_eval"] <= vh.vocab
    return logits, stats


def test_library_cached_and_loaded():
    lib1 = load_vocab_horizon_lib()
    lib2 = load_vocab_horizon_lib()
    assert lib1 is lib2


def test_aligned_v512_d64_with_bias():
    rng = np.random.default_rng(101)
    v, d = 512, 64
    weights = rng.standard_normal((v, d)).astype(np.float32)
    bias = rng.standard_normal(v).astype(np.float32) * 0.5

    with VocabHorizon(weights, bias=bias) as vh:
        assert not vh.closed
        assert vh.vocab == v
        assert vh.dim == d
        assert vh.has_bias

        for qi in range(4):
            x = rng.standard_normal(d).astype(np.float32)
            logits, _ = _assert_topk_exact(vh, x, k=16)

            best_id, best_score, arg_stats = vh.argmax(x, return_stats=True)
            assert best_id == int(np.argmax(logits))
            assert best_score == float(logits[best_id])
            assert arg_stats["rows_eval"] <= v

            for temp in (0.5, 1.0, 2.0):
                for seed in (0, 1, 42, 123456789):
                    c_res = vh.sample_certified(x, seed=seed, temperature=temp)
                    o_res = vh.sample_dense_oracle(x, seed=seed, temperature=temp)
                    assert c_res == o_res, f"Mismatch at qi={qi}, temp={temp}, seed={seed}"

    assert vh.closed


@pytest.mark.parametrize("use_bias", [False, True])
def test_non_aligned_v1025_d35(use_bias):
    rng = np.random.default_rng(202 + int(use_bias))
    v, d = 1025, 35
    weights = rng.standard_normal((v, d)).astype(np.float32)
    bias = (rng.standard_normal(v).astype(np.float32) * 0.3) if use_bias else None

    with VocabHorizon(weights, bias=bias) as vh:
        assert vh.has_bias is use_bias
        for qi in range(4):
            x = rng.standard_normal(d).astype(np.float32)
            logits, _ = _assert_topk_exact(vh, x, k=10)
            _assert_topk_exact(vh, x, k=300)  # exercises heap top-k path (> 256)

            best_id, best_score = vh.argmax(x)
            assert best_id == int(np.argmax(logits))
            assert best_score == float(logits[best_id])

            for temp in (0.3, 1.0, 1.7):
                for seed in (0, 7, 99999):
                    c_id, c_gs, s_stats = vh.sample_certified(
                        x, seed=seed, temperature=temp, return_stats=True
                    )
                    o_id, o_gs = vh.sample_dense_oracle(x, seed=seed, temperature=temp)
                    assert (c_id, c_gs) == (o_id, o_gs)
                    assert s_stats["rows_eval"] <= v


def test_clustered_v4096_d128_pruning_and_parity():
    v, d = 4096, 128
    # 16 clusters -> 256 rows per cluster, matching XENO_VH_SUPERPAGE = 256 so page bounds are tight
    weights, centers = _make_clustered_weights(v, d, n_clusters=16, cluster_std=0.04, seed=303)
    rng = np.random.default_rng(404)
    bias = rng.uniform(-0.2, 0.2, size=v).astype(np.float32)

    with VocabHorizon(weights, bias=bias) as vh:
        pruned_any = False
        sample_pruned_any = False
        for qi in range(5):
            x = (centers[(qi * 3) % len(centers)] + rng.standard_normal(d).astype(np.float32) * 0.02).astype(
                np.float32
            )
            logits, tk_stats = _assert_topk_exact(vh, x, k=10)
            if tk_stats["rows_eval"] < v and not tk_stats["used_fallback"]:
                pruned_any = True
                assert tk_stats["prune_ratio"] > 0.0

            best_id, best_score, am_stats = vh.argmax(x, return_stats=True)
            assert best_id == int(np.argmax(logits))
            assert best_score == float(logits[best_id])
            assert am_stats["rows_eval"] < v

            for temp in (0.25, 0.7, 1.0, 1.5):
                for seed in (0, 17, 2026, (1 << 40) + 9):
                    c_id, c_gs, sc_stats = vh.sample_certified(
                        x, seed=seed, temperature=temp, return_stats=True
                    )
                    o_id, o_gs = vh.sample_dense_oracle(x, seed=seed, temperature=temp)
                    assert (c_id, c_gs) == (o_id, o_gs)
                    if sc_stats["rows_eval"] < v:
                        sample_pruned_any = True

        assert pruned_any, "Expected geometric pruning on clustered V=4096, D=128"
        assert sample_pruned_any, "Expected sampling pruning on clustered V=4096, D=128"


def test_lifecycle_validation_and_edge_cases():
    rng = np.random.default_rng(505)
    weights = rng.standard_normal((64, 16)).astype(np.float32)
    x = rng.standard_normal(16).astype(np.float32)

    # Non-contiguous and float64 inputs should be normalized cleanly to contiguous float32
    w_nc = rng.standard_normal((64, 32)).astype(np.float64)[:, ::2]
    b_nc = rng.standard_normal(128).astype(np.float64)[::2]
    x_nc = rng.standard_normal(32).astype(np.float64)[::2]
    with VocabHorizon(w_nc, bias=b_nc) as vh_nc:
        logits = vh_nc.dense_logits(x_nc)
        bid, bscore = vh_nc.argmax(x_nc)
        assert bid == int(np.argmax(logits))
        assert bscore == float(logits[bid])
        # k > vocab clamps safely
        ids, scores = vh_nc.topk(x_nc, k=200)
        assert len(ids) == 64 and len(scores) == 64

    # Invalid constructor arguments
    with pytest.raises(ValueError):
        VocabHorizon(np.zeros((16,), dtype=np.float32))
    with pytest.raises(ValueError):
        VocabHorizon(np.zeros((0, 16), dtype=np.float32))
    with pytest.raises(ValueError):
        VocabHorizon(weights, bias=np.zeros(32, dtype=np.float32))
    with pytest.raises(ValueError):
        VocabHorizon(weights, bias=np.zeros((64, 1), dtype=np.float32))

    # Invalid query/method arguments & closed lifecycle
    vh = VocabHorizon(weights)
    with pytest.raises(ValueError):
        vh.dense_logits(np.zeros((1, 16), dtype=np.float32))
    with pytest.raises(ValueError):
        vh.argmax(np.zeros(15, dtype=np.float32))
    with pytest.raises(ValueError):
        vh.topk(x, k=0)
    with pytest.raises(ValueError):
        vh.sample_certified(x, temperature=0.0)
    with pytest.raises(ValueError):
        vh.sample_dense_oracle(x, temperature=-1.0)
    with pytest.raises(ValueError):
        vh.sample_certified(x, seed=-1)

    vh.close()
    assert vh.closed
    vh.close()  # idempotent
    with pytest.raises(RuntimeError):
        vh.dense_logits(x)
    with pytest.raises(RuntimeError):
        vh.argmax(x)
    with pytest.raises(RuntimeError):
        vh.topk(x, k=5)
    with pytest.raises(RuntimeError):
        vh.sample_certified(x)
    with pytest.raises(RuntimeError):
        vh.sample_dense_oracle(x)

    # __del__ cleanup
    vh2 = VocabHorizon(weights)
    assert isinstance(XenoVHStats().to_dict(64), dict)
    del vh2
    gc.collect()


def test_flat_unprunable_fallback_exactness():
    """Verify the static-OMP 8-row-blocked dense fallback (used_fallback=True) returns exact topk/argmax/sample."""
    rng = np.random.default_rng(777)
    v, d = 4096, 64  # 16 super-pages -> >8 pages, i.i.d. Gaussian triggers flat fallback
    weights = rng.standard_normal((v, d)).astype(np.float32) * 0.1
    bias = rng.standard_normal(v).astype(np.float32) * 0.01
    x = rng.standard_normal(d).astype(np.float32)
    with VocabHorizon(weights, bias=bias) as vh:
        logits, tk_stats = _assert_topk_exact(vh, x, k=10)
        assert tk_stats["used_fallback"] is True
        assert tk_stats["rows_eval"] == v
        bid, bscore, am_stats = vh.argmax(x, return_stats=True)
        assert am_stats["used_fallback"] is True
        assert bid == int(np.argmax(logits))
        assert bscore == float(logits[bid])
        cid, cgs = vh.sample_certified(x, seed=123, temperature=0.7)
        oid, ogs = vh.sample_dense_oracle(x, seed=123, temperature=0.7)
        assert (cid, cgs) == (oid, ogs)


def test_shuffled_clusters_reordered_and_pruned():
    """Shuffled clustered weights must still prune >30% via principal-axis bisection with 0 misses."""
    rng = np.random.default_rng(2026)
    v, d = 4096, 64
    weights, centers = _make_clustered_weights(v, d, n_clusters=32, cluster_std=0.04, seed=2026)
    bias = rng.standard_normal(v).astype(np.float32) * 0.05
    perm = rng.permutation(v)
    weights = np.ascontiguousarray(weights[perm])
    bias = np.ascontiguousarray(bias[perm])

    with VocabHorizon(weights, bias=bias) as vh:
        for ci in range(4):
            x = (centers[ci] + rng.standard_normal(d).astype(np.float32) * 0.02).astype(np.float32)
            logits, tk_stats = _assert_topk_exact(vh, x, k=10)
            assert tk_stats["prune_ratio"] > 0.30, f"Expected >30% pruning after shuffle, got {tk_stats}"
            bid, bscore, am_stats = vh.argmax(x, return_stats=True)
            assert bid == int(np.argmax(logits))
            assert bscore == float(logits[bid])
            assert am_stats["prune_ratio"] > 0.30
            for seed in (0, 42, 999):
                cid, cgs = vh.sample_certified(x, seed=seed, temperature=0.7)
                oid, ogs = vh.sample_dense_oracle(x, seed=seed, temperature=0.7)
                assert (cid, cgs) == (oid, ogs)


def test_degenerate_all_equal_rows():
    """All-equal weights must not stall quickselect and must tie-break to smallest original token ID."""
    v, d = 512, 32
    weights = np.ones((v, d), dtype=np.float32) * 0.25
    x = np.ones(d, dtype=np.float32) * 0.5
    with VocabHorizon(weights) as vh:
        logits, _ = _assert_topk_exact(vh, x, k=10)
        bid, bscore = vh.argmax(x)
        assert bid == 0
        assert bscore == float(logits[0])
        ids, _ = vh.topk(x, k=5)
        assert np.array_equal(ids, np.arange(5, dtype=np.uint32))
        cid, cgs = vh.sample_certified(x, seed=7, temperature=1.0)
        oid, ogs = vh.sample_dense_oracle(x, seed=7, temperature=1.0)
        assert (cid, cgs) == (oid, ogs)


def test_anisotropic_high_d_coord_horizon_exactness():
    """High-D anisotropic query (LLM outlier channels) activates Coordinate Horizon with pruning & 0 misses."""
    rng = np.random.default_rng(2027)
    v, d = 4096, 256
    weights = rng.standard_normal((v, d)).astype(np.float32) * 0.03
    bias = rng.standard_normal(v).astype(np.float32) * 0.01

    with VocabHorizon(weights, bias=bias) as vh:
        for qi in range(10):
            x = rng.standard_normal(d).astype(np.float32) * 0.5
            # Inject 8 outlier channels carrying ~85%+ of query squared norm (like Qwen2.5-0.5B hidden states)
            outlier_cols = rng.choice(d, size=8, replace=False)
            x[outlier_cols] += rng.choice([-1.0, 1.0], size=8).astype(np.float32) * 18.0

            logits, tk_stats = _assert_topk_exact(vh, x, k=10)
            bid, bscore, am_stats = vh.argmax(x, return_stats=True)
            assert bid == int(np.argmax(logits)), f"qi={qi} argmax mismatch"
            assert bscore == float(logits[bid])
            assert am_stats["used_fallback"] is False
            assert am_stats["prune_ratio"] > 0.50, f"Expected >50% Coordinate Horizon pruning, got {am_stats}"
            assert tk_stats["used_fallback"] is False
            assert tk_stats["prune_ratio"] > 0.25, f"Expected >25% top-10 Coordinate Horizon pruning, got {tk_stats}"

            for seed in (0, 1, 7, 42):
                cid, cgs = vh.sample_certified(x, seed=seed, temperature=0.7)
                oid, ogs = vh.sample_dense_oracle(x, seed=seed, temperature=0.7)
                assert (cid, cgs) == (oid, ogs)


def test_grammar_masked_argmax_and_topk_exactness():
    """Grammar-masked VocabHorizon must skip disallowed blocks in O(1) with 0 misses."""
    rng = np.random.default_rng(2028)
    v, d = 4096, 64
    weights, centers = _make_clustered_weights(v, d, n_clusters=32, cluster_std=0.04, seed=2028)
    bias = rng.standard_normal(v).astype(np.float32) * 0.05

    with VocabHorizon(weights, bias=bias) as vh:
        x = (centers[5] + rng.standard_normal(d).astype(np.float32) * 0.02).astype(np.float32)
        dense = vh.dense_logits(x)

        for frac in (0.01, 0.05, 0.25):
            mask = rng.random(v) < frac
            if not mask.any():
                mask[0] = True
            allowed_ids = np.flatnonzero(mask)
            ref_sorted = allowed_ids[np.argsort(-dense[allowed_ids], kind="mergesort")]

            bid, bscore, ast = vh.masked_argmax(x, mask, return_stats=True)
            assert bid == int(ref_sorted[0])
            assert bscore == float(dense[bid])
            assert ast["used_fallback"] is False
            if frac <= 0.05:
                assert ast["blocks_opened"] < ast["blocks_total"]

            k = min(10, allowed_ids.size)
            tids, tscores, tst = vh.masked_topk(x, k=k, allowed_mask=mask, return_stats=True)
            assert set(int(i) for i in tids) == set(int(i) for i in ref_sorted[:k])
            assert np.allclose(tscores, dense[tids], atol=0.0, rtol=0.0)
            assert tst["used_fallback"] is False

        # Single-token mask when requested k > allowed count returns 1 item cleanly
        single_mask = np.zeros(v, dtype=bool)
        single_mask[1234] = True
        sids, sscores = vh.masked_topk(x, k=10, allowed_mask=single_mask)
        assert list(map(int, sids)) == [1234]
        assert float(sscores[0]) == float(dense[1234])

        # Empty mask raises ValueError / RuntimeError cleanly
        empty_mask = np.zeros(v, dtype=bool)
        with pytest.raises(RuntimeError):
            vh.masked_argmax(x, empty_mask)


def test_speculative_verify_draft_early_accept_and_reject():
    """verify_draft must accept exact argmax (with block pruning) and reject non-argmax cleanly."""
    rng = np.random.default_rng(2029)
    v, d = 4096, 64
    weights, centers = _make_clustered_weights(v, d, n_clusters=32, cluster_std=0.04, seed=2029)
    bias = rng.standard_normal(v).astype(np.float32) * 0.05

    with VocabHorizon(weights, bias=bias) as vh:
        x = (centers[9] + rng.standard_normal(d).astype(np.float32) * 0.02).astype(np.float32)
        dense = vh.dense_logits(x)
        oracle_order = np.argsort(-dense, kind="mergesort")
        true_top = int(oracle_order[0])
        runner_up = int(oracle_order[1])
        weak_tok = int(oracle_order[-1])

        acc, z_d, st_acc = vh.verify_draft(x, true_top, return_stats=True)
        assert acc is True
        assert z_d == float(dense[true_top])
        assert st_acc["prune_ratio"] > 0.40

        acc_2, _, _ = vh.verify_draft(x, runner_up, return_stats=True)
        assert acc_2 is False

        acc_weak, _, st_rej = vh.verify_draft(x, weak_tok, return_stats=True)
        assert acc_weak is False
        assert st_rej["rows_eval"] < v
