"""Comprehensive correctness & benchmark suite for xeno_py XPv4 native integration.

Verifies 0-miss parity vs NumPy brute-force for:
  1. Top-K IP (gamma=0) & Isometric L2 (gamma=1), aligned & non-aligned D
  2. O2 Softmax (E[V], ln Z, S, N_eff) vs FP64 oracle (aliased & explicit V)
  3. Parametric Dinkelbach fractional lifting vs FP64 oracle
  4. Active-Mask Top-K (gamma=0 & gamma=1; bool, uint64, and int masks)
  5. VectorDB backward compatibility (engine="numpy") & parity + speedup (engine="xpv4")

Run:
  python tests/test_xeno_py_xpv4.py
"""
import gc
import os
import sys
import tempfile
import time

import pytest  # noqa: E402
pytest.importorskip("numpy")
pytest.importorskip("torch")
import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_XENO_PY_DIR = os.path.join(_REPO, "xeno_py")
if _XENO_PY_DIR not in sys.path:
    sys.path.insert(0, _XENO_PY_DIR)

import xeno_py
from xeno_py import VectorDB, XPv4Index, XPv4Mmap


def make_clustered_keys(n, d, n_clusters=64, cluster_std=0.06, seed=42):
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((n_clusters, d)).astype(np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    # Assign contiguous blocks per cluster so 2-tier Super-Pages/Chunks are tight
    assign = np.repeat(np.arange(n_clusters), (n + n_clusters - 1) // n_clusters)[:n]
    noise = rng.standard_normal((n, d)).astype(np.float32) * cluster_std
    keys = centers[assign] + noise
    # Add varied norms to stress-test gamma=0 vs gamma=1
    scales = rng.uniform(0.7, 1.4, size=(n, 1)).astype(np.float32)
    return np.ascontiguousarray(keys * scales, dtype=np.float32), centers


def numpy_topk_oracle(keys, query, k, gamma=0, score_scale=1.0):
    scale = (1.0 / np.sqrt(keys.shape[1])) if (score_scale is None or score_scale <= 0.0) else float(score_scale)
    dots = keys.astype(np.float64) @ query.astype(np.float64)
    if gamma == 1:
        kn2 = np.sum(keys.astype(np.float64) ** 2, axis=1)
        scores = (dots - 0.5 * kn2) * scale
    else:
        scores = dots * scale
    order = np.argsort(-scores, kind="stable")[:k]
    return order.astype(np.uint32), scores[order].astype(np.float32)


def numpy_softmax_o2_oracle(keys, query, values, beta, gamma=0, score_scale=1.0):
    scale = (1.0 / np.sqrt(keys.shape[1])) if (score_scale is None or score_scale <= 0.0) else float(score_scale)
    dots = keys.astype(np.float64) @ query.astype(np.float64)
    if gamma == 1:
        kn2 = np.sum(keys.astype(np.float64) ** 2, axis=1)
        scores = (dots - 0.5 * kn2) * scale
    else:
        scores = dots * scale
    best_idx = int(np.argmax(scores))
    m_star = float(scores[best_idx])
    diff = beta * (scores - m_star)
    w = np.exp(diff)
    z = float(np.sum(w))
    p = w / z
    ln_z = beta * m_star + np.log(z)
    entropy = float(-np.sum(p * np.where(p > 0.0, np.log(np.maximum(p, 1e-300)), 0.0)))
    n_eff = float(np.exp(entropy))
    v_mat = keys if values is None else values
    ev = (p @ v_mat.astype(np.float64)).astype(np.float32)
    return {
        "ev": ev,
        "m_star": m_star,
        "best_idx": best_idx,
        "ln_z": float(ln_z),
        "entropy": entropy,
        "n_eff": n_eff,
    }


def assert_topk_exact(got_idx, got_scr, ref_idx, ref_scr, label):
    assert len(got_idx) == len(ref_idx), f"{label}: len mismatch {len(got_idx)} != {len(ref_idx)}"
    # Verify 0 misses on indices and tight score agreement
    misses = len(set(ref_idx.tolist()) - set(got_idx.tolist()))
    max_diff = float(np.max(np.abs(got_scr.astype(np.float64) - ref_scr.astype(np.float64))))
    assert misses == 0, f"{label}: {misses} misses! got={got_idx[:8]} ref={ref_idx[:8]}"
    assert np.array_equal(got_idx, ref_idx) or max_diff < 1e-4, (
        f"{label}: order mismatch without tie! max_diff={max_diff}"
    )
    assert max_diff < 1e-4, f"{label}: score diff too large ({max_diff})"


def test_lifecycle_and_validation():
    print("[1] Lifecycle, context-manager, __del__, and input validation...")
    keys = np.random.default_rng(1).standard_normal((128, 32)).astype(np.float32)
    with XPv4Index(keys) as idx:
        assert not idx.closed
        assert idx.n == 128 and idx.d == 32
        inds, scrs = idx.topk(keys[0], k=5)
        assert inds[0] == 0 and len(scrs) == 5
    assert idx.closed
    try:
        idx.topk(keys[0], k=5)
        raise AssertionError("Expected RuntimeError on closed index")
    except RuntimeError:
        pass

    # __del__ cleanup
    idx2 = XPv4Index(keys)
    del idx2
    gc.collect()

    # Invalid inputs
    for bad in [np.zeros((10,), np.float32), np.zeros((0, 16), np.float32), np.zeros((4, 600), np.float32)]:
        try:
            XPv4Index(bad)
            raise AssertionError(f"Expected ValueError for shape {bad.shape}")
        except ValueError:
            pass
    print("    PASS")


def test_topk_parity():
    print("[2] Top-K IP (gamma=0) & Isometric L2 (gamma=1) 0-miss parity...")
    for n, d in [(32771, 64), (8195, 48)]:
        keys, centers = make_clustered_keys(n, d, n_clusters=64, cluster_std=0.06, seed=100 + d)
        rng = np.random.default_rng(200 + d)
        with XPv4Index(keys) as idx:
            for qi in range(4):
                q = (centers[qi * 7 % len(centers)] + rng.standard_normal(d).astype(np.float32) * 0.03).astype(np.float32)
                for gamma in (0, 1):
                    for k in (1, 8, 16):
                        for scale in (1.0, None):
                            got_idx, got_scr, st = idx.topk(q, k=k, gamma=gamma, score_scale=scale, return_stats=True)
                            ref_idx, ref_scr = numpy_topk_oracle(keys, q, k=k, gamma=gamma, score_scale=scale)
                            assert_topk_exact(got_idx, got_scr, ref_idx, ref_scr, f"N={n},D={d},g={gamma},k={k},s={scale}")
                            assert st["vecs_evaluated"] <= n
        print(f"    N={n}, D={d}: 0 misses across all gamma/k/scale configs (last prune={st['prune_ratio']*100:.1f}%) PASS")


def test_softmax_o2_parity():
    print("[3] O2 Softmax (E[V], ln Z, S, N_eff) parity vs FP64 NumPy oracle...")
    n, d, dv = 32768, 64, 32
    keys, centers = make_clustered_keys(n, d, n_clusters=64, cluster_std=0.05, seed=303)
    rng = np.random.default_rng(304)
    values = rng.standard_normal((n, dv)).astype(np.float32)
    q = (centers[5] + rng.standard_normal(d).astype(np.float32) * 0.02).astype(np.float32)

    with XPv4Index(keys) as idx:
        for gamma, beta, scale in [(0, 20.0, None), (1, 80.0, None), (0, 40.0, 1.0), (1, 40.0, 1.0)]:
            for use_v in (True, False):
                v_arg = values if use_v else None
                got = idx.softmax_o2(
                    q, values=v_arg, beta=beta, delta_cut=28.0, gamma=gamma, score_scale=scale, return_stats=True
                )
                ref = numpy_softmax_o2_oracle(keys, q, v_arg, beta=beta, gamma=gamma, score_scale=scale)
                ev_err = float(np.max(np.abs(got["ev"].astype(np.float64) - ref["ev"].astype(np.float64))))
                lnz_err = abs(got["ln_z"] - ref["ln_z"])
                s_err = abs(got["entropy"] - ref["entropy"])
                neff_rel = abs(got["n_eff"] - ref["n_eff"]) / max(1.0, abs(ref["n_eff"]))
                assert got["best_idx"] == ref["best_idx"], f"best_idx mismatch {got['best_idx']} != {ref['best_idx']}"
                assert ev_err < 1e-4, f"ev_err={ev_err}"
                assert lnz_err < 1e-4, f"lnz_err={lnz_err}"
                assert s_err < 1e-4, f"s_err={s_err}"
                assert neff_rel < 1e-4, f"neff_rel={neff_rel}"
                print(
                    f"    gamma={gamma} beta={beta:.0f} scale={scale} V={'explicit' if use_v else 'aliased'}: "
                    f"max|dEV|={ev_err:.2e} |dlnZ|={lnz_err:.2e} |dS|={s_err:.2e} "
                    f"rel|dNeff|={neff_rel:.2e} (surv={got['surviving_vecs']}, prune={got['stats']['prune_ratio']*100:.1f}%) PASS"
                )


def test_dinkelbach_parity():
    print("[4] Parametric Dinkelbach fractional lifting parity vs FP64 oracle...")
    n, d = 32768, 64
    keys, centers = make_clustered_keys(n, d, n_clusters=64, cluster_std=0.06, seed=404)
    rng = np.random.default_rng(405)
    q_a = (centers[11] + rng.standard_normal(d).astype(np.float32) * 0.04).astype(np.float32)
    q_b = (0.3 * centers[23] + rng.standard_normal(d).astype(np.float32) * 0.05).astype(np.float32)
    # Ensure denominator <q_b, K_t> + c_offset is strictly positive for all t
    dens = keys.astype(np.float64) @ q_b.astype(np.float64)
    c_offset = float(-np.min(dens) + 2.0)

    nums = keys.astype(np.float64) @ q_a.astype(np.float64)
    ratios = nums / (dens + c_offset)
    ref_idx = int(np.argmax(ratios))
    ref_ratio = float(ratios[ref_idx])

    with XPv4Index(keys) as idx:
        got = idx.dinkelbach(q_a, q_b, c_offset=c_offset, max_iters=16, return_stats=True)

    ratio_err = abs(got["best_ratio"] - ref_ratio)
    assert got["best_idx"] == ref_idx, f"Dinkelbach idx mismatch: got {got['best_idx']} != ref {ref_idx}"
    assert ratio_err < 1e-9, f"Dinkelbach ratio error too large: {ratio_err}"
    print(
        f"    exact idx=#{got['best_idx']} ratio={got['best_ratio']:.8f} err={ratio_err:.2e} "
        f"iters={got['iterations']} vecs_eval={got['stats']['vecs_evaluated']} PASS"
    )


def test_masked_topk_parity():
    print("[5] Active-Mask Top-K (gamma=0 & gamma=1; bool/uint64/int masks)...")
    n, d = 32768, 64
    keys, centers = make_clustered_keys(n, d, n_clusters=64, cluster_std=0.06, seed=505)
    rng = np.random.default_rng(506)
    q = (centers[3] + rng.standard_normal(d).astype(np.float32) * 0.03).astype(np.float32)

    bool_mask_32 = np.zeros(d, dtype=bool)
    bool_mask_32[:32] = True
    u64_mask_16 = np.array([0x0000FFFF00000000], dtype=np.uint64)
    int_mask_8 = 0xFF  # dims 0..7

    mask_cases = [
        ("bool-32", bool_mask_32, np.arange(0, 32)),
        ("uint64-16", u64_mask_16, np.arange(32, 48)),
        ("int-8", int_mask_8, np.arange(0, 8)),
    ]

    with XPv4Index(keys) as idx:
        for name, mask_obj, active_dims in mask_cases:
            for gamma in (0, 1):
                got_idx, got_scr, st = idx.masked_topk(q, mask_obj, k=8, gamma=gamma, score_scale=1.0, return_stats=True)
                ka = keys[:, active_dims].astype(np.float64)
                qa = q[active_dims].astype(np.float64)
                if gamma == 0:
                    scores = ka @ qa
                else:
                    diff = ka - qa[None, :]
                    scores = -0.5 * np.sum(diff * diff, axis=1)
                ref_idx = np.argsort(-scores, kind="stable")[:8].astype(np.uint32)
                ref_scr = scores[ref_idx].astype(np.float32)
                assert_topk_exact(got_idx, got_scr, ref_idx, ref_scr, f"mask={name},g={gamma}")
                print(f"    {name} gamma={gamma}: 0 misses (prune={st['prune_ratio']*100:.1f}%) PASS")


def test_vectordb_compat_and_parity():
    print("[6] VectorDB backward compatibility (numpy) & parity (xpv4)...")
    rng = np.random.default_rng(606)
    d = 64
    n = 1024
    vecs = rng.standard_normal((n, d)).astype(np.float32)
    names = [f"doc_{i}" for i in range(n)]
    q = (vecs[42] + rng.standard_normal(d).astype(np.float32) * 0.05).astype(np.float32)

    # Legacy API: VectorDB(dim) with add(), commit(), search()
    db_np = VectorDB(d)
    for i in range(32):
        db_np.add(names[i], vecs[i])
    db_np.add_batch(names[32:], vecs[32:])

    db_xp = VectorDB(d, engine="xpv4")
    db_xp.add_batch(names, vecs)

    hits_np = db_np.search(q, k=10)
    hits_xp_g0, st_g0 = db_xp.search(q, k=10, gamma=0, return_stats=True)
    hits_xp_g1, st_g1 = db_xp.search(q, k=10, gamma=1, return_stats=True)

    assert [h[0] for h in hits_np] == [h[0] for h in hits_xp_g0], "In-memory VectorDB gamma=0 mismatch"
    assert [h[0] for h in hits_np] == [h[0] for h in hits_xp_g1], "In-memory VectorDB gamma=1 mismatch"
    max_sdiff_g0 = max(abs(a[1] - b[1]) for a, b in zip(hits_np, hits_xp_g0))
    max_sdiff_g1 = max(abs(a[1] - b[1]) for a, b in zip(hits_np, hits_xp_g1))
    assert max_sdiff_g0 < 1e-5 and max_sdiff_g1 < 1e-4

    # Test commit() + search() from compressed BF16 blob
    with tempfile.TemporaryDirectory() as td:
        blob = os.path.join(td, "vecs.xeno")
        db_np.commit(blob)
        db_xp.commit(blob)
        c_np = db_np.search(q, k=10)
        c_xp = db_xp.search(q, k=10)
        assert [h[0] for h in c_np] == [h[0] for h in c_xp], "Committed VectorDB mismatch"
        max_cdiff = max(abs(a[1] - b[1]) for a, b in zip(c_np, c_xp))
        assert max_cdiff < 1e-5, f"Committed score diff too large: {max_cdiff}"

    db_xp.close()
    print(f"    in-memory & committed parity 0-miss (max_diff_g0={max_sdiff_g0:.2e}, max_diff_g1={max_sdiff_g1:.2e}) PASS")


def test_topk_i8_unaligned_and_fallback():
    print("[6b] INT8 pre-filter on unaligned D=35/63 & k>64 fallback...")
    rng = np.random.default_rng(901)
    for d in (35, 63):
        n = 2048
        keys = (rng.standard_normal((n, d)).astype(np.float32) * 0.8)
        q = rng.standard_normal(d).astype(np.float32)
        with XPv4Index(keys, prefilter="auto") as idx:
            assert not idx.has_i8
            for gamma in (0, 1):
                for k in (1, 8, 16, 80):
                    got_idx, got_scr, st = idx.topk(q, k=k, gamma=gamma, score_scale=None, return_stats=True, prefilter="i8")
                    ref_idx, ref_scr = numpy_topk_oracle(keys, q, k=k, gamma=gamma, score_scale=None)
                    assert_topk_exact(got_idx, got_scr, ref_idx, ref_scr, f"i8 D={d},g={gamma},k={k}")
                    if k <= 64:
                        assert st["pages_opened"] == 0 and st["chunks_opened"] == 0
                    else:
                        assert st["vecs_evaluated"] <= n
            assert idx.has_i8
            assert not idx._use_i8_for_topk
    print("    unaligned D=35/63 + k=80 fallback 0-miss PASS")


def test_auto_prefilter_promotion():
    print("[6c] Auto INT8 pre-filter stays off on clustered, promotes on diffuse...")
    rng = np.random.default_rng(902)
    ckeys, centers = make_clustered_keys(32768, 32, n_clusters=128, cluster_std=0.04, seed=903)
    cq = (centers[9] + rng.standard_normal(32).astype(np.float32) * 0.02).astype(np.float32)
    with XPv4Index(ckeys, prefilter="auto") as cidx:
        cidx.topk(cq, k=8)
        assert not cidx.has_i8, "Clustered index should not build INT8 tier automatically"

    dkeys = rng.uniform(-1.0, 1.0, size=(16384, 32)).astype(np.float32)
    dq = rng.uniform(-1.0, 1.0, size=32).astype(np.float32)
    ref_idx, ref_scr = numpy_topk_oracle(dkeys, dq, k=8, gamma=0, score_scale=1.0)
    with XPv4Index(dkeys, prefilter="auto") as didx:
        i1, s1, st1 = didx.topk(dq, k=8, gamma=0, score_scale=1.0, return_stats=True)
        assert_topk_exact(i1, s1, ref_idx, ref_scr, "auto-diffuse-q1")
        assert st1["vecs_evaluated"] > 0.55 * 16384
        assert didx.has_i8, "Diffuse index should lazily promote to INT8 pre-filter"
        i2, s2, st2 = didx.topk(dq, k=8, gamma=0, score_scale=1.0, return_stats=True)
        assert_topk_exact(i2, s2, ref_idx, ref_scr, "auto-diffuse-q2")
        assert st2["pages_opened"] == 0 and st2["chunks_opened"] == 0
    print("    auto-promotion policy 0-miss PASS")


def test_xpv4_mmap_roundtrip_and_i8():
    print("[6d] Out-of-core XPv4Mmap parity, INT8 persistence & corruption guards...")
    n, d = 4099, 35
    keys, centers = make_clustered_keys(n, d, n_clusters=32, cluster_std=0.06, seed=904)
    rng = np.random.default_rng(905)
    q = (centers[4] + rng.standard_normal(d).astype(np.float32) * 0.02).astype(np.float32)
    qb = (0.2 * centers[11] + rng.standard_normal(d).astype(np.float32) * 0.03).astype(np.float32)
    dens = keys.astype(np.float64) @ qb.astype(np.float64)
    c_off = float(-np.min(dens) + 2.0)

    with tempfile.TemporaryDirectory() as td:
        p_plain = os.path.join(td, "idx_plain.xpv4")
        p_i8 = os.path.join(td, "idx_i8.xpv4")

        with XPv4Index(keys, prefilter="off") as idx:
            idx.save(p_plain)
            ref_top, ref_scr = idx.topk(q, k=8, gamma=1, score_scale=None)
            ref_sm = idx.softmax_o2(q, beta=20.0, gamma=0, score_scale=None)
            ref_dk = idx.dinkelbach(q, qb, c_offset=c_off)
            ref_mk, ref_ms = idx.masked_topk(q, 0x555555555, k=8, gamma=1)

            idx.build_i8()
            idx.save(p_i8)

        with XPv4Index.open_mmap(p_plain, prefilter="off") as mm:
            assert not mm.closed
            assert mm.n == n and mm.d == d
            assert mm.file_size > mm.ram_header_bytes > 0
            assert not mm.has_i8
            got_top, got_scr = mm.topk(q, k=8, gamma=1, score_scale=None)
            assert_topk_exact(got_top, got_scr, ref_top, ref_scr, "mmap-plain-topk")
            got_sm = mm.softmax_o2(q, beta=20.0, gamma=0, score_scale=None)
            assert got_sm["best_idx"] == ref_sm["best_idx"]
            assert abs(got_sm["ln_z"] - ref_sm["ln_z"]) < 1e-8
            got_dk = mm.dinkelbach(q, qb, c_offset=c_off)
            assert got_dk["best_idx"] == ref_dk["best_idx"]
            got_mk, got_ms = mm.masked_topk(q, 0x555555555, k=8, gamma=1)
            assert_topk_exact(got_mk, got_ms, ref_mk, ref_ms, "mmap-plain-masked")

            # Dynamic INT8 build on an already-opened mmap + clean close
            mm.build_i8()
            assert mm.has_i8
            i8_top, i8_scr, st_i8 = mm.topk_i8(q, k=8, gamma=1, score_scale=None, return_stats=True)
            assert_topk_exact(i8_top, i8_scr, ref_top, ref_scr, "mmap-dynamic-i8")
            assert st_i8["pages_opened"] == 0
        assert mm.closed

        with XPv4Mmap(p_i8, prefilter="auto") as mm_i8:
            assert mm_i8.has_i8
            # Clustered data keeps 2-tier pruning under prefilter="auto"
            got_top, got_scr, st_auto = mm_i8.topk(q, k=8, gamma=1, score_scale=None, return_stats=True)
            assert_topk_exact(got_top, got_scr, ref_top, ref_scr, "mmap-persisted-auto")
            assert st_auto["pages_opened"] > 0
            # Explicit prefilter="i8" uses the mapped INT8 tier directly (0 pages opened)
            i8_top, i8_scr, st_i8 = mm_i8.topk(q, k=8, gamma=1, score_scale=None, return_stats=True, prefilter="i8")
            assert_topk_exact(i8_top, i8_scr, ref_top, ref_scr, "mmap-persisted-i8")
            assert st_i8["pages_opened"] == 0

        # Missing & truncated files must fail cleanly
        try:
            XPv4Mmap(os.path.join(td, "missing.xpv4"))
            raise AssertionError("Expected OSError for missing .xpv4")
        except OSError:
            pass
        bad_path = os.path.join(td, "bad.xpv4")
        with open(bad_path, "wb") as f:
            f.write(b"NOT_XPV4")
        try:
            XPv4Mmap(bad_path)
            raise AssertionError("Expected OSError for corrupt .xpv4")
        except OSError:
            pass
    print("    mmap parity, persisted & dynamic INT8, and guards PASS")


def test_vectordb_i8_and_mmap():
    print("[6e] VectorDB save_xpv4 / open_xpv4 / build_i8 parity...")
    rng = np.random.default_rng(906)
    d, n = 64, 1024
    vecs = rng.standard_normal((n, d)).astype(np.float32)
    names = [f"item_{i}" for i in range(n)]
    q = (vecs[17] + rng.standard_normal(d).astype(np.float32) * 0.04).astype(np.float32)

    db_np = VectorDB(d, engine="numpy")
    db_np.add_batch(names, vecs)
    ref_hits = db_np.search(q, k=8)

    with tempfile.TemporaryDirectory() as td:
        xpv4_path = os.path.join(td, "vecdb.xpv4")
        with VectorDB(d, engine="xpv4") as db_xp:
            db_xp.add_batch(names, vecs)
            db_xp.save_xpv4(xpv4_path, build_i8=True)
            i8_hits = db_xp.search(q, k=8, prefilter="i8")
            assert [h[0] for h in i8_hits] == [h[0] for h in ref_hits]

        with VectorDB(d) as db_mm:
            mm = db_mm.open_xpv4(xpv4_path, names=names)
            assert mm.has_i8
            mm_hits_g0 = db_mm.search(q, k=8, gamma=0)
            mm_hits_g1 = db_mm.search(q, k=8, gamma=1)
            assert [h[0] for h in mm_hits_g0] == [h[0] for h in ref_hits]
            assert [h[0] for h in mm_hits_g1] == [h[0] for h in ref_hits]
    print("    VectorDB INT8 + mmap parity 0-miss PASS")


def benchmark_vectordb_and_xpv4():
    print("\n[7] Live i7-7660U Python Benchmark (VectorDB & XPv4Index vs NumPy brute-force)...")
    d = 64
    for n in (65536, 262144):
        keys, centers = make_clustered_keys(n, d, n_clusters=256, cluster_std=0.05, seed=700 + n)
        # Unit-normalize for VectorDB cosine benchmark
        norms = np.linalg.norm(keys, axis=1, keepdims=True)
        unit_keys = np.ascontiguousarray(keys / norms, dtype=np.float32)
        names = [f"v{i}" for i in range(n)]
        rng = np.random.default_rng(800 + n)
        queries = [
            np.ascontiguousarray(
                (centers[i * 13 % len(centers)] + rng.standard_normal(d).astype(np.float32) * 0.02),
                dtype=np.float32,
            )
            for i in range(10)
        ]

        # VectorDB(numpy) vs VectorDB(xpv4) in-memory and committed
        db_np = VectorDB(d, engine="numpy")
        db_np.add_batch(names, unit_keys)
        db_xp = VectorDB(d, engine="xpv4")
        db_xp.add_batch(names, unit_keys)

        t0 = time.perf_counter()
        db_xp.build_index()
        build_ms = (time.perf_counter() - t0) * 1000.0

        # Warmup
        db_np.search(queries[0], k=8)
        db_xp.search(queries[0], k=8, gamma=1)

        t0 = time.perf_counter()
        ref_hits = [db_np.search(q, k=8) for q in queries]
        np_ms = (time.perf_counter() - t0) * 1000.0 / len(queries)

        t0 = time.perf_counter()
        xp_hits = []
        prunes = []
        for q in queries:
            h, st = db_xp.search(q, k=8, gamma=1, return_stats=True)
            xp_hits.append(h)
            prunes.append(st["prune_ratio"])
        xp_ms = (time.perf_counter() - t0) * 1000.0 / len(queries)

        # Verify 0 misses across all benchmark queries
        for r, x in zip(ref_hits, xp_hits):
            assert [a[0] for a in r] == [b[0] for b in x], "Benchmark VectorDB mismatch!"

        # Also measure committed BF16 decompression + BLAS vs cached XPv4
        with tempfile.TemporaryDirectory() as td:
            blob = os.path.join(td, "db.xeno")
            db_np.commit(blob)
            db_xp.commit(blob)
            db_xp.build_index()  # one-time load + index build
            t0 = time.perf_counter()
            for q in queries[:5]:
                db_np.search(q, k=8)
            np_disk_ms = (time.perf_counter() - t0) * 1000.0 / 5.0
            t0 = time.perf_counter()
            for q in queries[:5]:
                db_xp.search(q, k=8, gamma=1)
            xp_disk_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

        db_xp.close()
        print(
            f"    Clustered-{n//1024}K (D={d}, k=8, 0 misses):\n"
            f"      XPv4 index build           : {build_ms:7.1f} ms\n"
            f"      VectorDB(numpy) in-memory  : {np_ms:7.2f} ms/q\n"
            f"      VectorDB(xpv4)  in-memory  : {xp_ms:7.2f} ms/q  ({np_ms/xp_ms:5.2f}x speedup, {np.mean(prunes)*100:.2f}% pruned)\n"
            f"      VectorDB(numpy) committed  : {np_disk_ms:7.2f} ms/q  (decompress+BLAS)\n"
            f"      VectorDB(xpv4)  committed  : {xp_disk_ms:7.2f} ms/q  ({np_disk_ms/xp_disk_ms:5.2f}x speedup)"
        )


def main():
    print(f"xeno_py {xeno_py.__version__} — XPv4 Native DLL + Python Integration Test Suite")
    test_lifecycle_and_validation()
    test_topk_parity()
    test_softmax_o2_parity()
    test_dinkelbach_parity()
    test_masked_topk_parity()
    test_vectordb_compat_and_parity()
    test_topk_i8_unaligned_and_fallback()
    test_auto_prefilter_promotion()
    test_xpv4_mmap_roundtrip_and_i8()
    test_vectordb_i8_and_mmap()
    benchmark_vectordb_and_xpv4()
    print("\nALL TESTS PASSED (0 misses, 100% PASS)")


if __name__ == "__main__":
    main()
