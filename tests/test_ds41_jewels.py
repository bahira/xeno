"""Unit tests for xeno_py.tage_ras and xeno_py.ds41_jewels."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

_PKG_PARENT = str(Path(__file__).resolve().parents[1] / "xeno_py")
if _PKG_PARENT not in sys.path:
    sys.path.insert(0, _PKG_PARENT)

from xeno_py.dflash_tree import DraftTree, ancestor_mask
from xeno_py.ds41_jewels import (
    MoeTetrisAllocator,
    NumericalFaultError,
    NumericQuarantineGuard,
    OcoDepthCalibrator,
    SplitNibbleCertHead,
    dinkelbach_plan_k_fork,
    gumbel_bounds_f32,
    gumbel_exact_f64,
    higham_can_prune_subpage,
    higham_dot_gamma_f32,
    int8_join_nibble,
    int8_split_nibble,
    philox4x32_u52,
)
from xeno_py.prefix_kv_cache import XenoPrefixKVCache, bf16_u16_to_f32, f32_to_bf16_u16
from xeno_py.tage_ras import (
    GEOMETRIC_HISTORY_LENGTHS,
    RAS_MAX_DEPTH,
    GeometricTagePredictor,
    StructuralRas,
    TageRasDrafter,
)


def _assert_valid_draft_tree(tree: DraftTree, max_k: int) -> None:
    assert isinstance(tree, DraftTree)
    n = len(tree)
    assert 1 <= n <= max_k
    assert int(tree.parents[0]) == -1
    assert np.isclose(tree.path_probs[0], 1.0)
    assert np.isclose(tree.draft_probs[0], 1.0)
    for i in range(1, n):
        p = int(tree.parents[i])
        assert 0 <= p < i
        assert 0.0 <= float(tree.draft_probs[i]) <= 1.0
        assert 0.0 <= float(tree.path_probs[i]) <= float(tree.path_probs[p]) + 1e-12
        assert np.isclose(
            float(tree.path_probs[i]),
            float(tree.path_probs[p]) * float(tree.draft_probs[i]),
        )
    assert np.array_equal(tree.anc_mask, ancestor_mask(tree.parents))


# ---------------------------------------------------------------------------
# 1. Split-Nibble INT8 Bijection & Certified 2-Stage Argmax
# ---------------------------------------------------------------------------


def test_int8_split_join_bijection_all_256() -> None:
    vals = np.arange(-128, 128, dtype=np.int8)
    hi, lo = int8_split_nibble(vals)
    assert hi.dtype == np.int8 and int(hi.min()) == -8 and int(hi.max()) == 7
    assert lo.dtype == np.uint8 and int(lo.min()) == 0 and int(lo.max()) == 15
    assert len({(int(h), int(l)) for h, l in zip(hi, lo)}) == 256
    reconstructed = int8_join_nibble(hi, lo)
    assert reconstructed.dtype == np.int8
    assert np.array_equal(reconstructed, vals)
    assert np.array_equal(hi.astype(np.int16) * 16 + lo.astype(np.int16), vals.astype(np.int16))


def test_split_nibble_cert_head_zero_misses() -> None:
    rng = np.random.default_rng(2026)
    vocab, dim = 512, 64
    weights = rng.integers(-128, 128, size=(vocab, dim), dtype=np.int16).astype(np.int8)
    # Inject deliberate tie rows and extreme-range rows.
    weights[10] = weights[400]
    weights[0] = np.full(dim, -128, dtype=np.int8)
    weights[1] = np.full(dim, 127, dtype=np.int8)
    head = SplitNibbleCertHead(weights)

    w_i64 = weights.astype(np.int64)
    misses = 0
    for q_idx in range(100):
        if q_idx == 0:
            q = np.full(dim, -128, dtype=np.int8)
        elif q_idx == 1:
            q = np.full(dim, 127, dtype=np.int8)
        elif q_idx == 2:
            q = np.zeros(dim, dtype=np.int8)
        else:
            q = rng.integers(-128, 128, size=dim, dtype=np.int16).astype(np.int8)
        ref_scores = w_i64 @ q.astype(np.int64)
        ref_idx = int(np.argmax(ref_scores))
        got_idx, stats = head.argmax(q, return_stats=True)
        if got_idx != ref_idx:
            misses += 1
        assert stats["exact_score"] == int(ref_scores[ref_idx])
    assert misses == 0


# ---------------------------------------------------------------------------
# 2. Philox4x32-u52 & Sound Gumbel Bounds (50,000 samples + boundaries)
# ---------------------------------------------------------------------------


def test_philox4x32_and_gumbel_bounds_soundness() -> None:
    u52_max = (1 << 52) - 1
    samples = np.empty(50_000, dtype=np.int64)
    for i in range(50_000):
        u = philox4x32_u52((0x12345678, 0x9ABCDEF0), (i, 1, 2, 3))
        assert 0 <= u <= u52_max
        samples[i] = u

    # Deterministic check
    assert philox4x32_u52((0x12345678, 0x9ABCDEF0), (0, 1, 2, 3)) == int(samples[0])
    # Rough uniformity sanity check across [0, 2^52 - 1]
    assert 0.45 < float(np.mean(samples / float(1 << 52))) < 0.55

    # Vectorized soundness across 50,000 Philox samples
    g_exact = gumbel_exact_f64(samples)
    g_lb, g_ub = gumbel_bounds_f32(samples)
    assert g_lb.dtype == np.float32 and g_ub.dtype == np.float32
    assert np.all(np.isfinite(g_exact))
    assert np.all(np.isfinite(g_lb)) and np.all(np.isfinite(g_ub))
    assert np.all(g_lb.astype(np.float64) <= g_exact)
    assert np.all(g_exact <= g_ub.astype(np.float64))

    # Extreme boundary checks (scalar and array)
    boundaries = [
        0,
        1,
        2,
        63,
        64,
        65,
        127,
        128,
        (1 << 26) - 1,
        1 << 26,
        (1 << 51) - 1,
        1 << 51,
        (1 << 51) + 1,
        u52_max - 128,
        u52_max - 64,
        u52_max - 63,
        u52_max - 1,
        u52_max,
    ]
    for b in boundaries:
        ge = gumbel_exact_f64(b)
        lb, ub = gumbel_bounds_f32(b)
        assert math.isfinite(ge) and math.isfinite(float(lb)) and math.isfinite(float(ub))
        assert float(lb) <= ge <= float(ub), f"Unsound bound at u={b}: [{lb}, {ub}] vs {ge}"

    with pytest.raises(ValueError):
        gumbel_bounds_f32(-1)
    with pytest.raises(ValueError):
        gumbel_bounds_f32(1 << 52)


# ---------------------------------------------------------------------------
# 3. GeometricTagePredictor: Strict Causality & Learning Curve
# ---------------------------------------------------------------------------


def test_geometric_tage_strict_causality_and_learning() -> None:
    pred = GeometricTagePredictor(table_size=1024, aging_period=200)
    assert pred.HISTORY_LENGTHS == GEOMETRIC_HISTORY_LENGTHS == (1, 2, 3, 5, 8, 13, 21, 34)

    # Cold-start read-only query does not mutate state.
    snap0 = pred.snapshot_state()
    p0 = pred.query_draft([1, 2, 3, 4])
    assert pred.snapshot_state() == snap0
    assert p0.token is None

    # Train on a repeating 18-token pattern requiring long history (> 8) to disambiguate
    # repeated short sub-ngrams (e.g., [1, 2, 1, 2]).
    pattern = [1, 2, 1, 2, 3, 1, 2, 1, 2, 4, 1, 2, 1, 2, 5, 6, 7, 8]
    stream = pattern * 25  # 450 tokens

    early_hits = 0
    late_hits = 0
    window = len(pattern) * 4

    for idx, tok in enumerate(stream):
        if idx >= 1:
            ctx = stream[max(0, idx - 40) : idx]
            snap_before = pred.snapshot_state()
            q1 = pred.query_draft(ctx)
            q2 = pred.query_draft(ctx)
            # Zero mutation and TVD = 0.0 between repeated read-only draft queries.
            assert pred.snapshot_state() == snap_before
            assert q1 == q2
            hit = int(q1.token == tok)
            if idx <= window:
                early_hits += hit
            elif idx >= len(stream) - window:
                late_hits += hit
        pred.on_tokens_committed([tok])

    # Every tagged entry obeys Seznec counter bounds ctr in [-4..+3] and u in [0..3].
    for tbl in pred.tables:
        for e in tbl:
            if e.valid:
                assert -4 <= e.ctr <= 3
                assert 0 <= e.u <= 3

    early_acc = early_hits / float(window)
    late_acc = late_hits / float(window)
    assert late_acc > early_acc
    assert late_acc >= 0.90
    assert pred.stats()["aging_events"] >= 1


# ---------------------------------------------------------------------------
# 4. StructuralRas: 200-Token Gap Matching & Exact Undo-Log Rollback
# ---------------------------------------------------------------------------


def test_structural_ras_200_token_gap_and_exact_rollback() -> None:
    ras = StructuralRas(max_depth=RAS_MAX_DEPTH)
    assert ras.max_depth == 64

    # Nested scopes covering every required delimiter family.
    prefix = [
        "<think>",
        "```python",
        "\\begin{proof}",
        "<invoke>",
        "{",
        "[",
        "(",
    ]
    gap = [f"tok_{i}" for i in range(200)]
    ras.push_tokens(prefix)
    ras.push_tokens(gap)
    assert ras.peek_expected_close() == ")"
    stack_at_gap = ras.stack_of()
    assert len(stack_at_gap) == len(prefix)

    # Close innermost bracket across 200-token gap.
    ras.push_token(")")
    assert ras.peek_expected_close() == "]"
    ras.push_token("]")
    assert ras.peek_expected_close() == "}"
    ras.push_token("}")
    assert ras.peek_expected_close() == "</invoke>"

    # Rewind restores popped frames in exact original order.
    ras.rollback(3)
    assert ras.stack_of() == stack_at_gap
    assert ras.peek_expected_close() == ")"

    # Close all remaining scopes including LaTeX env, fence, and XML tags.
    closers = [")", "]", "}", "</invoke>", "\\end{proof}", "```", "</think>"]
    ras.push_tokens(closers)
    assert ras.stack_of() == ()
    assert ras.peek_expected_close() is None

    # Rollback past all closers + 100 gap tokens + 2 openers restores exact intermediate state.
    ras.rollback(len(closers) + 100)
    assert ras.stack_of() == stack_at_gap

    ras.rollback(100 + 2)  # removes 100 remaining gap tokens + "[" and "("
    assert ras.peek_expected_close() == "}"
    assert len(ras.stack_of()) == len(prefix) - 2

    # Unwind rollback: unclosed "{" inside "<think>" closed by "</think>", then rolled back.
    ras.reset_slot(1)
    ras.push_tokens(["<think>", "{", "[", "x"], slot_id=1)
    before_unwind = ras.stack_of(slot_id=1)
    ras.push_token("</think>", slot_id=1)
    assert ras.stack_of(slot_id=1) == ()
    ras.rollback(1, slot_id=1)
    assert ras.stack_of(slot_id=1) == before_unwind

    # Overflow + rollback restores dropped bottom frame exactly.
    ras.reset_slot(2)
    ras.push_tokens(["{"] * 64, slot_id=2)
    snap_64 = ras.stack_of(slot_id=2)
    ras.push_token("[", slot_id=2)
    assert len(ras.stack_of(slot_id=2)) == 64
    assert ras.peek_expected_close(slot_id=2) == "]"
    ras.rollback(1, slot_id=2)
    assert ras.stack_of(slot_id=2) == snap_64


# ---------------------------------------------------------------------------
# 5. TageRasDrafter: Valid DraftTree Invariants
# ---------------------------------------------------------------------------


def test_tage_ras_drafter_valid_draft_tree() -> None:
    id_to_tok = {1: "{", 2: "}", 3: "<think>", 4: "</think>", 10: "a", 11: "b", 12: "c"}
    tage = GeometricTagePredictor(table_size=512)
    ras = StructuralRas(id_to_token=id_to_tok)
    drafter = TageRasDrafter(tage=tage, ras=ras, ras_boost=0.4, max_branches=3, max_depth=5)

    train_seq = [3, 1, 10, 11, 12, 2, 4] * 10
    drafter.on_tokens_committed(train_seq)
    # Leave an open "{" scope.
    drafter.on_tokens_committed([3, 1, 10])

    snap_tage = tage.snapshot_state()
    snap_ras = ras.stack_of()

    tree = drafter.draft([3, 1, 10], k=12)
    _assert_valid_draft_tree(tree, max_k=12)
    assert len(tree) >= 2
    assert int(tree.token_ids[0]) == 10
    # RAS closing brace token (2) should be drafted among direct children of root.
    root_children = [int(tree.token_ids[c]) for c in tree.children_map()[0]]
    assert 2 in root_children

    # Drafting must not mutate TAGE or RAS.
    assert tage.snapshot_state() == snap_tage
    assert ras.stack_of() == snap_ras


# ---------------------------------------------------------------------------
# 6. OcoDepthCalibrator Regime Shift & dinkelbach_plan_k_fork Optimality
# ---------------------------------------------------------------------------


def test_oco_depth_calibrator_regime_shift_and_dinkelbach() -> None:
    cal = OcoDepthCalibrator(max_depth=8, lr_tau=0.08, lr_bias=0.12)
    raw_p = 0.8

    # Regime 1: low acceptance (y=0 mostly) -> bias drops, tau rises within bounds.
    for _ in range(120):
        tau_j, bias_j = cal.update(0, raw_p, 0.0)
        assert 0.65 <= tau_j <= 1.50
        assert -0.50 <= bias_j <= 0.50
    p_low = cal.predict_prob(0, raw_p)
    assert p_low < 0.70

    # Regime 2: sudden shift to high acceptance (y=1) -> calibrated probability rebounds.
    for _ in range(120):
        tau_j, bias_j = cal.update(0, raw_p, 1.0)
        assert 0.65 <= tau_j <= 1.50
        assert -0.50 <= bias_j <= 0.50
    p_high = cal.predict_prob(0, raw_p)
    assert p_high > p_low + 0.15

    # Exact brute-force parity for dinkelbach_plan_k_fork.
    depth_probs = [0.92, 0.85, 0.72, 0.60, 0.45, 0.30, 0.20, 0.10]
    c_base, c_token, max_fork = 1.0, 0.08, 4
    plan = dinkelbach_plan_k_fork(
        depth_probs, max_fork=max_fork, c_base=c_base, c_token=c_token
    )
    assert plan.converged

    best_tp = -1.0
    best_pair = (1, 1)
    for f in range(1, max_fork + 1):
        cum = 1.0
        exp_t = 1.0
        for k in range(1, len(depth_probs) + 1):
            cum *= 1.0 - (1.0 - depth_probs[k - 1]) ** f
            exp_t += cum
            cost = c_base + c_token * (1 + (k - 1) * f)
            tp = exp_t / cost
            if tp > best_tp:
                best_tp = tp
                best_pair = (k, f)
    assert (plan.k, plan.fork) == best_pair
    assert abs(plan.throughput - best_tp) < 1e-12


# ---------------------------------------------------------------------------
# 7. MoeTetrisAllocator: 384-bit Mask & Strict F_d-Measurability
# ---------------------------------------------------------------------------


def test_moe_tetris_allocator_future_perturbation_invariance() -> None:
    alloc = MoeTetrisAllocator(num_experts=384, budget=12)
    m = alloc.indices_to_mask

    # Include high expert indices near bit 383 to exercise the full 384-bit mask.
    expert_masks = [
        [m([0, 1, 2, 383]), m([10, 11]), m([200, 201])],
        [m([0, 1, 5, 6]), m([12, 13]), m([202, 203])],
        [m([100, 101, 102, 103, 104, 105, 106, 107, 108, 109]), m([14]), m([204])],
        [m([0, 1]), m([15]), m([205])],
    ]
    surv_base = [
        [0.9, 0.5, 0.4],
        [0.85, 0.6, 0.3],
        [0.95, 0.7, 0.2],
        [0.7, 0.8, 0.1],
    ]

    ref = alloc.allocate_depth(0, expert_masks, surv_base, active_mask=0)
    assert ref.added_experts <= 12
    assert (ref.new_mask >> 383) & 1 == 1

    # Perturb all future depths surv[b][1:] to 0, 1, and NaN -> allocation at d=0 is identical.
    for val in (0.0, 1.0, float("nan")):
        surv_pert = [[row[0], val, val] for row in surv_base]
        got = alloc.allocate_depth(0, expert_masks, surv_pert, active_mask=0)
        assert got == ref


# ---------------------------------------------------------------------------
# 8. Higham Error Bound & Finalized Subpage Pruning Guard
# ---------------------------------------------------------------------------


def test_higham_gamma_and_finalized_guard() -> None:
    u = 2.0 ** -24
    assert higham_dot_gamma_f32(0) == 0.0
    g128 = higham_dot_gamma_f32(128)
    assert math.isclose(g128, (128 * u) / (1.0 - 128 * u), rel_tol=1e-15)
    assert math.isinf(higham_dot_gamma_f32(1 << 24))

    # NEVER prune when finalized=False even with huge apparent gap.
    assert higham_can_prune_subpage(-1000.0, 1000.0, 128, 1.0, finalized=False) is False
    # Prune allowed when finalized=True and ub + gamma*abs_dot_bound < threshold.
    assert higham_can_prune_subpage(1.0, 1.0 + 10.0 * g128, 128, 1.0, finalized=True) is True
    # Margin too tight -> do NOT prune.
    assert higham_can_prune_subpage(1.0, 1.0 + 0.5 * g128, 128, 1.0, finalized=True) is False
    # Non-finite input -> fail-closed (never prune).
    assert higham_can_prune_subpage(float("nan"), 10.0, 128, 1.0, finalized=True) is False


# ---------------------------------------------------------------------------
# 9. NumericQuarantineGuard + XenoPrefixKVCache Isolation
# ---------------------------------------------------------------------------


def test_numeric_quarantine_guard_isolates_faulted_slot() -> None:
    cache = XenoPrefixKVCache(block_tokens=16, compress=False)
    guard = NumericQuarantineGuard()

    rng = np.random.default_rng(7)
    healthy_tokens = np.arange(0, 32, dtype=np.int64)
    fault_tokens = np.arange(100, 132, dtype=np.int64)

    k_ok = [rng.standard_normal((16, 8)).astype(np.float32) for _ in range(2)]
    v_ok = [rng.standard_normal((16, 8)).astype(np.float32) for _ in range(2)]
    k_bad = [rng.standard_normal((16, 8)).astype(np.float32) for _ in range(2)]
    v_bad = [rng.standard_normal((16, 8)).astype(np.float32) for _ in range(2)]
    k_bad[1][3, 2] = np.nan
    v_bad[0][0, 0] = np.inf

    slot_states = {0: {"step": 5, "ok": True}, 1: {"step": 9, "ok": False}}

    # Slot 0 (healthy) parks cleanly.
    res0 = guard.park_prefix(cache, 0, healthy_tokens, k_ok, v_ok)
    assert res0["inserted_blocks"] == 2
    blocks_before = set(cache.blocks.keys())

    # Slot 1 (NaN/Inf) is blocked before touching cache.
    with pytest.raises(NumericalFaultError):
        guard.park_prefix(cache, 1, fault_tokens, k_bad, v_bad)

    assert guard.is_quarantined(1) is True
    assert guard.is_quarantined(0) is False
    assert set(cache.blocks.keys()) == blocks_before

    # Quarantined slot cannot share/fetch or park even clean data until reset.
    with pytest.raises(NumericalFaultError):
        guard.fetch_shared_prefix(cache, 1, healthy_tokens)
    with pytest.raises(NumericalFaultError):
        guard.park_prefix(cache, 1, fault_tokens, k_ok, v_ok)

    # Also detect BF16 uint16 NaN bit patterns directly.
    bf16_nan = f32_to_bf16_u16(np.array([1.0, float("nan")], dtype=np.float32))
    with pytest.raises(NumericalFaultError):
        guard.park_prefix(cache, 2, fault_tokens, [bf16_nan, bf16_nan], [bf16_nan, bf16_nan])
    assert guard.is_quarantined(2) is True

    # Reset ONLY faulted slot 1; healthy slot 0 and its cached KV stay untouched.
    guard.reset_slot(1, slot_states=slot_states)
    assert guard.is_quarantined(1) is False
    assert 1 not in slot_states
    assert slot_states[0] == {"step": 5, "ok": True}

    k_got, v_got, _, info = guard.fetch_shared_prefix(cache, 0, healthy_tokens)
    assert info["matched_blocks"] == 2
    assert k_got is not None and v_got is not None
    assert np.allclose(bf16_u16_to_f32(k_got[:16]), bf16_u16_to_f32(f32_to_bf16_u16(k_ok[0])))
    assert np.allclose(bf16_u16_to_f32(v_got[:16]), bf16_u16_to_f32(f32_to_bf16_u16(v_ok[0])))
