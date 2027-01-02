"""Falsification tests for xeno_py.loop_runtime."""

from pathlib import Path
import sys

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "xeno_py"))

from xeno_py.loop_runtime import (
    FIRST_GLOBAL_WINDOW,
    LAST_LOOP,
    NO_CHECKPOINTS,
    PER_LOOP,
    SHARE_PREV,
    CacheLayout,
    DepthHead,
    DepthHeadConfig,
    DepthNamespacedRadixKVCache,
    LoopSpec,
    StateCheckpoints,
    WindowFamilySpec,
    body_rows,
    decode_loop_kv,
    encode_loop_kv,
    gemv_split3_bf16,
    parse_kv_policy,
    sort_batch,
    split3_bf16,
)
from xeno_py.prefix_kv_cache import bf16_u16_to_f32, f32_to_bf16_u16


# ---------------------------------------------------------------------------
# 1. Policy parsing & LoopSpec
# ---------------------------------------------------------------------------

def test_parse_kv_policy_valid_and_invalid():
    assert parse_kv_policy(PER_LOOP) == (PER_LOOP, None)
    assert parse_kv_policy(LAST_LOOP) == (LAST_LOOP, None)
    assert parse_kv_policy(SHARE_PREV) == (SHARE_PREV, None)
    assert parse_kv_policy("share_prev(1)") == (SHARE_PREV, 1)
    assert parse_kv_policy("share_prev(4)") == (SHARE_PREV, 4)
    assert parse_kv_policy("first_global_window(32)") == (FIRST_GLOBAL_WINDOW, 32)

    bad_policies = [
        "",
        "unknown",
        "per_loop(2)",
        "last_loop(1)",
        "share_prev()",
        "share_prev(0)",
        "share_prev(-1)",
        "share_prev(02)",
        "share_prev(1.5)",
        "share_prev(abc)",
        "first_global_window",
        "first_global_window(0)",
        "first_global_window(-4)",
        " first_global_window(4)",
        "per_loop ",
        None,
        123,
        True,
    ]
    for bad in bad_policies:
        with pytest.raises(ValueError):
            parse_kv_policy(bad)  # type: ignore[arg-type]


def test_loop_spec_strict_rejections_and_fixed():
    spec = LoopSpec(
        default_loops=3,
        min_loops=2,
        max_loops=4,
        kv_policies=(PER_LOOP, "share_prev(2)"),
        has_exit_gate=True,
    )
    assert spec.default_kv_policy == PER_LOOP
    assert spec.check_loops(2) == 2
    assert spec.check_loops(4) == 4
    assert spec.check_loops(np.int64(3)) == 3
    assert spec.check_loops(6, allow_untrained=True) == 6
    assert spec.check_kv_policy("share_prev(2)") == "share_prev(2)"
    assert spec.check_kv_policy(LAST_LOOP, allow_untrained=True) == LAST_LOOP

    for bad_depth in (True, False, 2.0, 3.5, 0, -2, "3", None):
        with pytest.raises(ValueError):
            spec.check_loops(bad_depth)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            spec.check_loops(bad_depth, allow_untrained=True)  # type: ignore[arg-type]

    for untrained in (1, 5):
        with pytest.raises(ValueError):
            spec.check_loops(untrained)

    with pytest.raises(ValueError):
        spec.check_kv_policy(LAST_LOOP)
    with pytest.raises(ValueError):
        spec.check_kv_policy("share_prev(0)", allow_untrained=True)

    # Invalid constructor bounds & bare string kv_policies
    with pytest.raises(ValueError):
        LoopSpec(default_loops=5, min_loops=2, max_loops=4)
    with pytest.raises(ValueError):
        LoopSpec(default_loops=True, min_loops=1, max_loops=2)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        LoopSpec(default_loops=2, min_loops=2, max_loops=2, kv_policies=PER_LOOP)  # type: ignore[arg-type]

    fixed = LoopSpec.fixed(3, kv_policies=(LAST_LOOP,))
    assert fixed.min_loops == fixed.default_loops == fixed.max_loops == 3
    assert fixed.default_kv_policy == LAST_LOOP


# ---------------------------------------------------------------------------
# 2. CacheLayout across all 4 policies
# ---------------------------------------------------------------------------

def test_cache_layout_all_four_policies_and_state_slots():
    L, R, H, D, VD, SD = 3, 4, 2, 64, 32, 16

    # per_loop: L * R slots, no extra_reads
    lay_per = CacheLayout.from_policy(L, R, PER_LOOP, H, D, v_head_dim=VD, state_dim=SD, state_window=8)
    assert len(lay_per.slots) == L * R
    assert len(lay_per.state_slots) == L * R
    slot_ids = {lay_per.slot(l, r) for l in range(L) for r in range(R)}
    assert len(slot_ids) == L * R
    for l in range(L):
        for r in range(R):
            s = lay_per.slot(l, r)
            assert lay_per.writes(l, r) == (s,)
            assert lay_per.extra_reads(l, r) == ()
            st = lay_per.state_slot(l, r, "recurrent")
            assert lay_per.state_slots[st].state_window == 8
    assert lay_per.bytes_per_token(2) == L * R * (H * (D + VD) * 2 + SD * 2)

    # last_loop: L shared slots, all loops map to same slot per layer
    lay_last = CacheLayout.from_policy(L, R, LAST_LOOP, H, D, v_head_dim=VD, state_dim=SD)
    assert len(lay_last.slots) == L
    assert len(lay_last.state_slots) == L
    for l in range(L):
        s0 = lay_last.slot(l, 0)
        st0 = lay_last.state_slot(l, 0, "recurrent")
        for r in range(R):
            assert lay_last.slot(l, r) == s0
            assert lay_last.writes(l, r) == (s0,)
            assert lay_last.extra_reads(l, r) == ()
            assert lay_last.state_slot(l, r, "recurrent") == st0
    assert lay_last.bytes_per_token(2) == L * (H * (D + VD) * 2 + SD * 2)

    # share_prev (default k=1) and share_prev(2)
    lay_sp1 = CacheLayout.from_policy(L, R, SHARE_PREV, H, D)
    assert len(lay_sp1.slots) == L * R
    for l in range(L):
        assert lay_sp1.extra_reads(l, 0) == ()
        for r in range(1, R):
            assert lay_sp1.writes(l, r) == (lay_sp1.slot(l, r),)
            assert lay_sp1.extra_reads(l, r) == (lay_sp1.slot(l, r - 1),)

    lay_sp2 = CacheLayout.from_policy(L, R, "share_prev(2)", H, D)
    assert len(lay_sp2.slots) == L * R
    for l in range(L):
        assert lay_sp2.extra_reads(l, 0) == ()
        assert lay_sp2.extra_reads(l, 1) == (lay_sp2.slot(l, 0),)
        assert lay_sp2.extra_reads(l, 2) == (lay_sp2.slot(l, 0), lay_sp2.slot(l, 1))
        assert lay_sp2.extra_reads(l, 3) == (lay_sp2.slot(l, 1), lay_sp2.slot(l, 2))

    # first_global_window(w): loop 0 full global, loops 1..R-1 windowed + extra read loop 0
    lay_fgw = CacheLayout.from_policy(L, R, "first_global_window(16)", H, D)
    assert len(lay_fgw.slots) == L * R
    for l in range(L):
        sg = lay_fgw.slot(l, 0)
        assert lay_fgw.slots[sg].window is None
        assert lay_fgw.slots[sg].family == 0
        assert lay_fgw.writes(l, 0) == (sg,)
        assert lay_fgw.extra_reads(l, 0) == ()
        for r in range(1, R):
            sw = lay_fgw.slot(l, r)
            assert lay_fgw.slots[sw].window == 16
            assert lay_fgw.slots[sw].family == 1
            assert lay_fgw.writes(l, r) == (sw,)
            assert lay_fgw.extra_reads(l, r) == (sg,)

    # Manual bind with write=False
    manual = CacheLayout()
    s_a = manual.add_slot(2, 16)
    manual.bind(0, 0, s_a, write=False)
    assert manual.slot(0, 0) == s_a
    assert manual.writes(0, 0) == ()


# ---------------------------------------------------------------------------
# 3. StateCheckpoints O(1) vs brute-force mask
# ---------------------------------------------------------------------------

def test_state_checkpoints_o1_matches_bruteforce_mask():
    cases = [
        (16, 0, (4, 1, 16, 24), False),
        (16, 32, (4, 6), False),
        (7, 10, (3, 7), True),
        (NO_CHECKPOINTS, 0, (4, 8), True),
        (NO_CHECKPOINTS, 50, (4,), False),
    ]
    for stride, dense_tokens, windows, always in cases:
        ckpt = StateCheckpoints(stride=stride, dense_tokens=dense_tokens, windows=windows, always=always)
        for g, w in enumerate(windows):
            for start in (0, 1, 5, 16, 23):
                for n in (0, 1, 3, 4, 7, 15, 16, 17, 32, 65):
                    positions = np.arange(start, start + n, dtype=np.int64)
                    seg_end = start + n
                    mask = ckpt.keep_mask(g, positions, seg_end)
                    assert mask.dtype == bool
                    assert ckpt.segment_rows(g, start, n) == int(mask.sum())
                    # Verify body_rows directly against brute-force modulo predicate.
                    if stride < NO_CHECKPOINTS:
                        bf_body = sum(1 for p in positions if (int(p) % stride) >= (stride - w))
                    else:
                        bf_body = 0
                    assert body_rows(stride, w, start, start + n) == bf_body
                    assert StateCheckpoints.body_rows(stride, w, start, start + n) == bf_body
                    # forward_rows must be an exact match for 1 request at boundaries or >= segment_rows
                    assert ckpt.forward_rows(g, n, 1) >= ckpt.segment_rows(g, 0, n)

            # usable_prefix_len checks
            if stride < NO_CHECKPOINTS:
                assert ckpt.usable_prefix_len(g, 0) == 0
                for ml in (1, 15, 16, 31, 32, 50, 99):
                    u = ckpt.usable_prefix_len(g, ml)
                    assert 0 <= u <= ml
                    if ckpt.sparse(ml):
                        if u > 0:
                            assert u % stride == 0
                            assert u >= w
                            # All rows in [u - w .. u - 1] must be kept by keep_mask.
                            win_pos = np.arange(u - w, u, dtype=np.int64)
                            assert bool(np.all(ckpt.keep_mask(g, win_pos, ml)))
                        else:
                            next_m = (ml // stride) * stride
                            assert next_m < w
                    else:
                        assert u == ml
            else:
                assert ckpt.usable_prefix_len(g, 100) == (0 if ckpt.sparse(100) else 100)

    # Packed multi-request keep_mask test
    ckpt = StateCheckpoints(stride=8, dense_tokens=0, windows=(3,), always=True)
    pos = np.array([0, 1, 2, 5, 6, 7, 8, 9, 0, 1, 2, 3, 4], dtype=np.int64)
    ends = np.array([10] * 8 + [5] * 5, dtype=np.int64)
    mask = ckpt.keep_mask(0, pos, ends)
    expected = np.array([False, False, False, True, True, True, True, True, False, False, True, True, True])
    assert np.array_equal(mask, expected)


# ---------------------------------------------------------------------------
# 4. DepthSortedBatch stability & unsort round-trip
# ---------------------------------------------------------------------------

def test_depth_sorted_batch_stability_and_unsort():
    spec = LoopSpec(default_loops=2, min_loops=1, max_loops=4)
    depths = [2, 4, 2, 1, 4, 3, 2]
    batch = sort_batch(depths, spec)

    assert batch.batch_size == len(depths)
    assert batch.depths == (4, 4, 3, 2, 2, 2, 1)
    assert batch.effective_max_depth == 4
    # Ties preserve original index order!
    assert batch.sorted_to_orig.tolist() == [1, 4, 5, 0, 2, 6, 3]
    assert [batch.active_prefix(r) for r in range(5)] == [7, 6, 3, 2, 0]

    # Exact unsort round-trip for both Python lists and 2D NumPy arrays.
    labels = [f"req-{i}-d{d}" for i, d in enumerate(depths)]
    sorted_labels = [labels[int(i)] for i in batch.sorted_to_orig]
    assert batch.unsort(sorted_labels) == labels

    mat = np.arange(len(depths) * 5, dtype=np.float32).reshape(len(depths), 5)
    mat_sorted = mat[batch.sorted_to_orig]
    assert np.array_equal(batch.unsort(mat_sorted), mat)

    rec = batch.schedule_record()
    assert rec["effective_max_depth"] == 4
    assert rec["active_prefixes"] == [7, 6, 3, 2]

    with pytest.raises(ValueError):
        sort_batch([], spec)
    with pytest.raises(ValueError):
        sort_batch([2, 5], spec)
    assert sort_batch([2, 5], spec, allow_untrained=True).effective_max_depth == 5


# ---------------------------------------------------------------------------
# 5. DepthHead pooling, scores, depth choice, window mismatch
# ---------------------------------------------------------------------------

def test_depth_head_pooling_scores_and_mismatch():
    cfg = DepthHeadConfig(hidden_size=4, k_min=2, max_loops=5, tau=0.5, max_window=4)
    w = np.zeros((3, 8), dtype=np.float32)
    b = np.array([2.0, -2.0, 5.0], dtype=np.float32)  # gates at t=2 (>tau), t=3 (<tau), t=4 (>tau)
    head = DepthHead(cfg, w, b)

    z = np.arange(24, dtype=np.float32).reshape(6, 4)
    pooled = head.pool_mean_last(z)
    assert np.allclose(pooled[:4], z[:4].mean(axis=0))
    assert np.allclose(pooled[4:], z[3])
    # Pool ignores tokens past max_window=4
    z_mod = z.copy()
    z_mod[4:] = 9999.0
    assert np.array_equal(head.pool_mean_last(z_mod), pooled)

    scores = head.predict_continue_scores(pooled)
    assert scores.shape == (3,)
    assert scores[0] > 0.5 and scores[1] < 0.5 and scores[2] > 0.5
    assert head.choose_depth(z) == 3

    # Extreme logits produce finite 0.0 / 1.0 without overflow warnings
    extreme = DepthHead(cfg, np.zeros((3, 8), dtype=np.float32), np.array([1000.0, -1000.0, 1000.0], dtype=np.float32))
    sc_ext = extreme.predict_continue_scores(pooled)
    assert np.all(np.isfinite(sc_ext))
    assert sc_ext[0] == 1.0 and sc_ext[1] == 0.0

    # window_mismatch checks
    assert head.window_mismatch(4) is False
    assert head.window_mismatch(8) is False
    assert head.window_mismatch(3) is True

    unbounded = DepthHead(
        DepthHeadConfig(hidden_size=4, k_min=2, max_loops=3, tau=0.5, max_window=None),
        np.zeros((1, 8), dtype=np.float32),
        np.zeros((1,), dtype=np.float32),
    )
    assert unbounded.window_mismatch(64) is True

    # Non-finite input inside pooled window rejected
    z_nan = z.copy()
    z_nan[1, 0] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        head.pool_mean_last(z_nan)


# ---------------------------------------------------------------------------
# 6. DepthNamespacedRadixKVCache isolation, windowed rollback, LoopKV XOR+v7
# ---------------------------------------------------------------------------

def test_radix_namespace_isolation_and_windowed_rollback():
    tokens = list(range(1, 21))  # 20 tokens

    cache = DepthNamespacedRadixKVCache(
        block_tokens=1,
        families={
            1: WindowFamilySpec(window=4, win_stride=4),
            2: WindowFamilySpec(window=6, win_stride=6),
        },
        keep_window_tails=True,
    )
    cache.insert(PER_LOOP, 2, tokens)

    # Zero cross-depth and cross-policy reuse poisoning
    assert cache.match(PER_LOOP, 3, tokens)["hit"] is False
    assert cache.match(PER_LOOP, 3, tokens)["matched_tokens"] == 0
    assert cache.match(LAST_LOOP, 2, tokens)["hit"] is False
    assert cache.match("share_prev(1)", 2, tokens)["hit"] is False

    # Same namespace: matched=20, but deepest m aligned to BOTH stride=4 and stride=6 is 12!
    m = cache.match(PER_LOOP, 2, tokens)
    assert m["matched_tokens"] == 20
    assert m["usable_tokens"] == 12
    assert m["hit"] is True

    # Single-family cache with head-before-tail eviction
    c1 = DepthNamespacedRadixKVCache(
        block_tokens=1,
        families={1: WindowFamilySpec(window=4, win_stride=4)},
        keep_window_tails=True,
    )
    t16 = list(range(100, 116))  # 16 tokens: head=[0..11], tail=[12..15]
    c1.insert(PER_LOOP, 4, t16)
    assert c1.match(PER_LOOP, 4, t16)["usable_tokens"] == 16

    # Requesting eviction of all 16 only evicts the 12 head positions; tail [12..15] stays protected!
    ev = c1.evict_window_head(PER_LOOP, 4, t16, family_id=1, count=16)
    assert ev == 12
    assert c1.match(PER_LOOP, 4, t16)["usable_tokens"] == 16
    # Shorter prefix ending at 12 has its window [8..11] evicted -> rolls back cleanly to 0!
    assert c1.match(PER_LOOP, 4, t16[:12])["matched_tokens"] == 12
    assert c1.match(PER_LOOP, 4, t16[:12])["usable_tokens"] == 0

    # Contrast: keep_window_tails=False evicts tail first -> immediate rollback to 12!
    c_no_tail = DepthNamespacedRadixKVCache(
        block_tokens=1,
        families={1: WindowFamilySpec(window=4, win_stride=4)},
        keep_window_tails=False,
    )
    c_no_tail.insert(PER_LOOP, 4, t16)
    assert c_no_tail.evict_window_head(PER_LOOP, 4, t16, family_id=1, count=1) == 1
    assert c_no_tail.match(PER_LOOP, 4, t16)["usable_tokens"] == 12


def test_loop_kv_xor_delta_v7_bit_exact_ratio_and_tamper():
    rng = np.random.default_rng(2026)
    # Shape [R=4, T=16, Hkv=4, D=256] -> each loop plane = 16*4*256 = 16,384 uint16 elems (v7 BLK).
    R, T, Hkv, D = 4, 16, 4, 256
    base = rng.standard_normal((T, Hkv, D), dtype=np.float32) * 0.25
    loops_f32 = np.empty((R, T, Hkv, D), dtype=np.float32)
    loops_f32[0] = base
    # Simulate iterative loop refinement: small residual updates between consecutive loops.
    for r in range(1, R):
        loops_f32[r] = loops_f32[r - 1] + rng.standard_normal((T, Hkv, D), dtype=np.float32) * 0.002
    kv_u16 = f32_to_bf16_u16(loops_f32)

    tokens = list(range(500, 500 + T))
    cache = DepthNamespacedRadixKVCache(block_tokens=1, compress=True)
    ins = cache.insert_loop_kv(PER_LOOP, R, tokens, kv_u16)
    assert ins["xor_delta"] is True
    assert ins["stored_bytes"] <= ins["raw_bytes"]
    assert ins["compression_ratio"] < 0.65, f"expected strong LoopKV ratio < 0.65, got {ins['compression_ratio']:.4f}"
    assert all(c == "v7" for c in ins["codecs"])

    # Compare vs non-XOR independent compression to prove XOR-delta adds real savings.
    rec_no_xor = encode_loop_kv(kv_u16, compress=True, xor_delta=False)
    assert ins["stored_bytes"] < rec_no_xor.stored_bytes

    got = cache.fetch_loop_kv(PER_LOOP, R, tokens, verify_hash=True)
    assert got is not None and np.array_equal(got, kv_u16)
    # Cross-depth isolation on LoopKV fetch
    assert cache.fetch_loop_kv(PER_LOOP, R - 1, tokens) is None
    assert cache.fetch_loop_kv(LAST_LOOP, R, tokens) is None

    # FP32 input converts via RNE BF16 and round-trips identically to kv_u16
    tokens_f = list(range(900, 900 + T))
    cache.insert_loop_kv(PER_LOOP, R, tokens_f, loops_f32)
    got_f = cache.fetch_loop_kv(PER_LOOP, R, tokens_f, verify_hash=True)
    assert got_f is not None and np.array_equal(got_f, kv_u16)

    # Small tensor (< 16384 elems per plane) falls back cleanly to raw with stored_bytes == raw_bytes
    small_u16 = f32_to_bf16_u16(rng.standard_normal((2, 4, 2, 16), dtype=np.float32))
    rec_small = encode_loop_kv(small_u16, compress=True, xor_delta=True)
    assert all(p.codec == "raw" for p in rec_small.planes)
    assert rec_small.stored_bytes == rec_small.raw_bytes
    assert np.array_equal(decode_loop_kv(rec_small, verify_hash=True), small_u16)

    # 1-bit tamper on loop 2 payload raises ValueError
    rec = cache.get_loop_kv_record(PER_LOOP, R, tokens)
    assert rec is not None
    bad = bytearray(rec.planes[2].payload)
    bad[0] ^= 0x01
    rec.planes[2].payload = bytes(bad)
    with pytest.raises(ValueError, match="integrity check failed"):
        cache.fetch_loop_kv(PER_LOOP, R, tokens, verify_hash=True)

    print(
        f"loop_kv_xor_ratio={ins['compression_ratio']:.4f} "
        f"no_xor_ratio={rec_no_xor.compression_ratio:.4f} "
        f"raw={ins['raw_bytes']} xor_stored={ins['stored_bytes']} no_xor_stored={rec_no_xor.stored_bytes}"
    )


# ---------------------------------------------------------------------------
# 7. Split-3 BF16 exact decomposition & chunked GEMV
# ---------------------------------------------------------------------------

def test_split3_bf16_1term_3term_exact_and_gemv():
    rng = np.random.default_rng(77)

    # Exact BF16 input -> auto 1-term optimization
    w_exact_f32 = bf16_u16_to_f32(f32_to_bf16_u16(rng.standard_normal((16, 130), dtype=np.float32)))
    terms1, n1 = split3_bf16(w_exact_f32)
    assert n1 == 1 and len(terms1) == 1
    assert np.array_equal(bf16_u16_to_f32(terms1[0]), w_exact_f32)

    # Arbitrary FP32 input -> 3-term bit-exact reconstruction
    w_f32 = rng.standard_normal((32, 193), dtype=np.float32) * 0.5
    # Include precision-stress values (ULP boundaries)
    w_f32[0, 0] = np.float32(1.0) + np.float32(np.ldexp(1.0, -23))
    w_f32[0, 1] = np.float32(1.0) - np.float32(np.ldexp(1.0, -24))
    w_f32[0, 2] = np.float32(-123.456789)
    terms3, n3 = split3_bf16(w_f32)
    assert n3 == 3 and len(terms3) == 3
    w1, w2, w3 = (bf16_u16_to_f32(t) for t in terms3)
    recon = ((w3 + w2) + w1).astype(np.float32)
    assert np.array_equal(recon, w_f32), "3-term BF16 failed bit-exact FP32 reconstruction"

    # GEMV accuracy (1D and 2D, non-multiple of K=64) vs FP64 reference
    x_f32 = rng.standard_normal((193,), dtype=np.float32)
    x_bf16 = f32_to_bf16_u16(x_f32)
    x_dec = bf16_u16_to_f32(x_bf16)

    y_3 = gemv_split3_bf16(x_bf16, terms3)
    ref_3 = (w_f32.astype(np.float64) @ x_dec.astype(np.float64)).astype(np.float32)
    np.testing.assert_allclose(y_3, ref_3, rtol=1e-6, atol=1e-6)

    # Compare 1-term GEMV against FP64 reference
    y_1 = gemv_split3_bf16(x_bf16[:130], terms1)
    ref_1 = (w_exact_f32.astype(np.float64) @ x_dec[:130].astype(np.float64)).astype(np.float32)
    np.testing.assert_allclose(y_1, ref_1, rtol=1e-6, atol=1e-6)

    # 2D batched activation support
    x_batch = f32_to_bf16_u16(rng.standard_normal((5, 193), dtype=np.float32))
    y_b = gemv_split3_bf16(x_batch, terms3)
    ref_b = (bf16_u16_to_f32(x_batch).astype(np.float64) @ w_f32.T.astype(np.float64)).astype(np.float32)
    assert y_b.shape == (5, 32)
    np.testing.assert_allclose(y_b, ref_b, rtol=1e-6, atol=1e-6)

    # Invalid term count rejected
    with pytest.raises(ValueError):
        gemv_split3_bf16(x_bf16, (terms3[0], terms3[1]))


def test_split3_bf16_extreme_and_gemv_order_im027() -> None:
    flt_max = np.float32(np.finfo(np.float32).max)
    vals = np.array(
        [
            flt_max,
            -flt_max,
            np.nextafter(flt_max, np.float32(0.0)),
            np.float32(-0.0),
            np.float32(np.inf),
            np.float32(-np.inf),
            np.float32(np.nan),
        ],
        dtype=np.float32,
    )
    terms, n_t = split3_bf16(vals)
    assert n_t == 3
    w1, w2, w3 = (bf16_u16_to_f32(t) for t in terms)
    for i in (0, 1, 2):
        assert np.isfinite(w1[i]) and np.isfinite(w2[i]) and np.isfinite(w3[i])
        recon = np.float32(w1[i] + np.float32(w2[i] + w3[i]))
        assert recon == vals[i]
    # -0.0 preserves sign bit with zero residuals
    assert w1[3].view(np.uint32) == np.uint32(0x80000000)
    assert w2[3] == 0.0 and w3[3] == 0.0
    # +-inf and nan preserved in w1 with zero residuals
    assert np.isposinf(w1[4]) and w2[4] == 0.0 and w3[4] == 0.0
    assert np.isneginf(w1[5]) and w2[5] == 0.0 and w3[5] == 0.0
    assert np.isnan(w1[6]) and w2[6] == 0.0 and w3[6] == 0.0

    # Verify (total3 + total2) + total1 matches C xeno_bf16_split3_dot_f32 across >1 chunk
    rng = np.random.default_rng(321)
    k = 192
    w_mat = rng.standard_normal((2, k), dtype=np.float32) * np.float32(0.25)
    t3, _ = split3_bf16(w_mat)
    x_bf = f32_to_bf16_u16(rng.standard_normal((k,), dtype=np.float32))
    got = gemv_split3_bf16(x_bf, t3, chunk_k=64)
    xf = bf16_u16_to_f32(x_bf)
    w1f, w2f, w3f = (bf16_u16_to_f32(t) for t in t3)
    tot3 = np.zeros(2, dtype=np.float32)
    tot2 = np.zeros(2, dtype=np.float32)
    tot1 = np.zeros(2, dtype=np.float32)
    for k0 in range(0, k, 64):
        k1 = k0 + 64
        tot3 = (tot3 + (xf[k0:k1] @ w3f[:, k0:k1].T).astype(np.float32)).astype(np.float32)
        tot2 = (tot2 + (xf[k0:k1] @ w2f[:, k0:k1].T).astype(np.float32)).astype(np.float32)
        tot1 = (tot1 + (xf[k0:k1] @ w1f[:, k0:k1].T).astype(np.float32)).astype(np.float32)
    exp = ((tot3 + tot2).astype(np.float32) + tot1).astype(np.float32)
    assert np.array_equal(got.view(np.uint32), exp.view(np.uint32))

