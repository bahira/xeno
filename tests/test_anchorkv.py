"""Tests for clean-room AnchorKV planner and bit-exact session vault (zero PyTorch)."""

from __future__ import annotations

import itertools
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "xeno_py"))

from xeno_py.anchorkv import (  # noqa: E402
    AnchorKVSessionVault,
    cascade_cost,
    compute_breakeven_spacing,
    plan_anchor_layers,
    rope_apply_f32,
)
from xeno_py.prefix_kv_cache import bf16_u16_to_f32, f32_to_bf16_u16  # noqa: E402


def test_proposition_1_breakeven_spacing():
    # rho_layer = d_model / (2 * n_kv * d_head), s_min = floor(rho) + 1
    cases = [
        # (name, d_model, n_kv, d_head, expected_rho, expected_smin)
        ("Qwen2.5-0.5B", 896, 2, 64, 896 / 256.0, 4),
        ("Gemma-3-1B", 1152, 1, 256, 1152 / 512.0, 3),
        ("Llama-3-8B", 4096, 8, 128, 4096 / 2048.0, 3),
        ("SmolLM2-135M", 576, 3, 64, 576 / 384.0, 2),
    ]
    for name, d_model, n_kv, d_head, exp_rho, exp_smin in cases:
        rho, s_min = compute_breakeven_spacing(d_model, n_kv, d_head)
        assert rho == pytest.approx(exp_rho), f"{name}: {rho} != {exp_rho}"
        assert s_min == exp_smin, f"{name}: {s_min} != {exp_smin}"
        assert rho < s_min <= rho + 1.0
        plan_save = plan_anchor_layers(
            4 * s_min, 4, list(range(4 * s_min)), d_model=d_model, n_kv=n_kv, d_head=d_head
        )
        assert plan_save.storage_ratio == pytest.approx(rho / s_min)
        assert plan_save.storage_ratio < 1.0
        assert plan_save.saves_storage is True
        if s_min > 1:
            plan_no_save = plan_anchor_layers(
                4 * (s_min - 1),
                4,
                list(range(4 * (s_min - 1))),
                d_model=d_model,
                n_kv=n_kv,
                d_head=d_head,
            )
            assert plan_no_save.storage_ratio >= 1.0
            assert plan_no_save.saves_storage is False

    with pytest.raises(ValueError):
        compute_breakeven_spacing(0, 2, 64)


def test_proposition_2_uniform_demand_cost_invariance():
    for L in (8, 16, 26):
        for k in (1, 2, 4, L):
            plan = plan_anchor_layers(L, k, demand_layers=None)
            assert len(plan.anchors) == k
            assert plan.anchors[0] == 0
            assert plan.cascade_executions == L - k
            assert plan.uniform_executions == L - k
            assert cascade_cost(L, range(L), plan.anchors) == L - k


def test_proposition_3_gemma3_nonuniform_global_demand():
    # Gemma-3-1B: L=26, global layers S={5, 11, 17, 23}, k=4
    s_1b = [5, 11, 17, 23]
    plan_1b = plan_anchor_layers(26, 4, s_1b, d_model=1152, n_kv=1, d_head=256)
    assert plan_1b.cascade_executions == 0
    assert list(plan_1b.anchors) == s_1b
    assert plan_1b.uniform_executions == 18
    assert cascade_cost(26, s_1b, [0, 6, 13, 19]) == 18

    # Gemma-3-4B: L=34, global layers S={5, 11, 17, 23, 29}, k=5
    s_4b = [5, 11, 17, 23, 29]
    plan_4b = plan_anchor_layers(34, 5, s_4b, d_model=2560, n_kv=4, d_head=256)
    assert plan_4b.cascade_executions == 0
    assert list(plan_4b.anchors) == s_4b


def test_dp_matches_bruteforce_c10_3():
    L, k = 10, 3
    rng = np.random.default_rng(123)
    for _ in range(12):
        mask = rng.random(L) < 0.55
        demand = [i for i in range(L) if mask[i]]
        if not demand:
            demand = [L - 1]
        plan = plan_anchor_layers(L, k, demand)
        bf_best = 10**9
        for comb in itertools.combinations(range(L), k):
            if comb[0] > demand[0]:
                continue
            c = cascade_cost(L, demand, comb)
            if c < bf_best:
                bf_best = c
        assert plan.cascade_executions == bf_best
        assert cascade_cost(L, demand, plan.anchors) == bf_best


def test_vault_bit_exact_cascade_replay_and_v7_compression():
    rng = np.random.default_rng(77)
    L = 12
    T = 16
    d_model = 32
    n_kv = 2
    d_head = 16
    demand = [2, 5, 8, 11]  # Interleaved SWA (skipped) + global (demanded) layers
    thetas = [10000.0 if (l in demand) else 1000000.0 for l in range(L)]
    positions = np.arange(5, 5 + T, dtype=np.int32)

    # Deterministic per-layer transform & K/V projections.
    w_step = [rng.normal(0.0, 0.1, (d_model, d_model)).astype(np.float32) for _ in range(L)]
    w_k = [rng.normal(0.0, 0.2, (d_model, n_kv * d_head)).astype(np.float32) for _ in range(L)]
    w_v = [rng.normal(0.0, 0.2, (d_model, n_kv * d_head)).astype(np.float32) for _ in range(L)]

    def step_f32(l: int, h: np.ndarray) -> np.ndarray:
        return np.tanh(h + h @ w_step[l]).astype(np.float32)

    def proj_f32(l: int, h: np.ndarray, pos: np.ndarray, theta: float | None):
        k = (h @ w_k[l]).reshape(T, n_kv, d_head).astype(np.float32)
        v = (h @ w_v[l]).reshape(T, n_kv, d_head).astype(np.float32)
        if theta is not None:
            k = rope_apply_f32(k, pos, theta)
        return k, v

    h0 = rng.normal(0.0, 1.0, (T, d_model)).astype(np.float32)
    h_by_layer = {0: h0}
    ref_kv_f32 = {}
    h = h0
    for l in range(L):
        h_by_layer[l] = h
        if l in demand:
            ref_kv_f32[l] = proj_f32(l, h, positions, thetas[l])
        h = step_f32(l, h)

    # k=4 anchors at exact demanded layers -> 0 cascade executions.
    plan_exact = plan_anchor_layers(L, 4, demand, d_model=d_model, n_kv=n_kv, d_head=d_head)
    vault_f32 = AnchorKVSessionVault(plan_exact, layer_rope_theta=thetas, compress_v7=False)
    vault_f32.capture(h_by_layer, positions)
    got_kv, execs = vault_f32.cascade_replay(step_f32, proj_f32)
    assert execs == 0
    for l in demand:
        assert np.array_equal(got_kv[l][0], ref_kv_f32[l][0])
        assert np.array_equal(got_kv[l][1], ref_kv_f32[l][1])

    # k=2 anchors -> multi-layer cascade replay still bit-exact.
    plan_sparse = plan_anchor_layers(L, 2, demand, d_model=d_model, n_kv=n_kv, d_head=d_head)
    vault_sparse = AnchorKVSessionVault(plan_sparse, layer_rope_theta=thetas, compress_v7=False)
    vault_sparse.capture(h_by_layer, positions)
    got_sparse, execs_sp = vault_sparse.cascade_replay(step_f32, proj_f32)
    assert execs_sp == plan_sparse.cascade_executions > 0
    for l in demand:
        assert np.array_equal(got_sparse[l][0], ref_kv_f32[l][0])
        assert np.array_equal(got_sparse[l][1], ref_kv_f32[l][1])

    # BF16 uint16 + lossless v7 roundtrip (enough elements >= v7.BLK).
    T_big = 64
    d_big = 64
    pos_big = np.arange(T_big, dtype=np.int32)
    h0_bf16_u16 = f32_to_bf16_u16(
        rng.normal(0.0, 0.5, (T_big, d_big)).astype(np.float32)
    )
    h_big_by_layer = {a: h0_bf16_u16 for a in plan_sparse.anchors}
    vault_v7 = AnchorKVSessionVault(plan_sparse, layer_rope_theta=thetas, compress_v7=True)
    vault_v7.capture(h_big_by_layer, pos_big)
    for a in plan_sparse.anchors:
        restored = vault_v7.load_anchor(a)
        assert restored.dtype == np.uint16
        assert np.array_equal(restored, h0_bf16_u16)
    assert vault_v7.stored_bytes <= vault_v7.raw_bytes + pos_big.nbytes


def test_anchorkv_zero_pytorch_import():
    code = (
        "import sys; sys.modules['torch'] = None; "
        f"sys.path.insert(0, {str(REPO / 'xeno_py')!r}); "
        "import xeno_py; "
        "assert hasattr(xeno_py, 'AnchorKVPlan'); "
        "assert hasattr(xeno_py, 'AnchorKVSessionVault'); "
        "assert hasattr(xeno_py, 'compute_breakeven_spacing'); "
        "assert hasattr(xeno_py, 'plan_anchor_layers'); "
        "assert hasattr(xeno_py, 'cascade_cost')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
