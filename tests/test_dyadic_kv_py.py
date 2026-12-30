"""Pytest suite for zero-PyTorch xeno_py.dyadic_kv."""

from __future__ import annotations

import math
from pathlib import Path
import random
import subprocess
import sys

import pytest

from xeno_py.dyadic_kv import (
    DyadicKVCache,
    DyadicKVConfig,
    GateMode,
    apply_rope,
    dot,
    exact_rope_attention,
    quantize_uniform,
)


def _rand_vec(rng: random.Random, d: int, scale: float = 1.0) -> list[float]:
    return [rng.gauss(0.0, scale) for _ in range(d)]


def test_no_torch_imported() -> None:
    module_path = Path(__file__).resolve().parents[1] / "xeno_py" / "xeno_py" / "dyadic_kv.py"
    code = (
        "import importlib.util, sys; "
        f"spec = importlib.util.spec_from_file_location('dyadic_kv_isolated', {str(module_path)!r}); "
        "mod = importlib.util.module_from_spec(spec); "
        "sys.modules[spec.name] = mod; "
        "spec.loader.exec_module(mod); "
        "assert 'torch' not in sys.modules"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0


def test_quantize_constant_vector_safe() -> None:
    assert quantize_uniform([2.5, 2.5, 2.5, 2.5], 3) == [2.5, 2.5, 2.5, 2.5]
    assert quantize_uniform([], 4) == []


def test_pre_eviction_exact_oracle() -> None:
    rng = random.Random(42)
    d, S, B, W_B, k = 16, 4, 8, 3, 2
    cache = DyadicKVCache(DyadicKVConfig(d=d, S=S, B=B, W_B=W_B, k=k))
    keys, vals = [], []
    for t in range(S + W_B * B):
        kt = _rand_vec(rng, d)
        vt = _rand_vec(rng, d)
        qs = [_rand_vec(rng, d) for _ in range(3)]
        keys.append(kt)
        vals.append(vt)
        res = cache.step(qs, kt, vt)
        assert res.partition.b_t == 0
        assert res.mass_total == t + 1
        ref = exact_rope_attention(qs, keys, vals, t)
        max_err = max(abs(a - b) for h_o, h_r in zip(res.outputs, ref) for a, b in zip(h_o, h_r))
        assert max_err < 1e-11


@pytest.mark.parametrize(
    "S,B,W_B,k,T,custom_theta",
    [
        (4, 8, 2, 2, 64, None),
        (3, 5, 2, 2, 55, None),
        (0, 7, 2, 3, 50, None),
        (2, 6, 1, 0, 40, None),
        (2, 4, 1, 99, 30, None),
        (2, 13, 1, 2, 45, [10.0 + m for m in range(8)]),  # Pi_B == 0
    ],
)
def test_invariants_edge_configs(S: int, B: int, W_B: int, k: int, T: int, custom_theta) -> None:
    rng = random.Random(100 + B + S)
    d = 16
    cache = DyadicKVCache(DyadicKVConfig(d=d, S=S, B=B, W_B=W_B, k=k, theta=custom_theta))
    if custom_theta is not None:
        assert not any(cache.pair_mask)
    limit = S + (k + W_B) * B
    for t in range(T):
        res = cache.step([_rand_vec(rng, d), _rand_vec(rng, d)], _rand_vec(rng, d), _rand_vec(rng, d))
        assert res.mass_total == t + 1
        assert res.min_raw_var_global >= -1e-9
        assert all(p < limit for p in res.pos_map.values())
        if res.partition.s_t <= t:
            pt = res.pos_map[t]
            for j in range(res.partition.s_t, t + 1):
                assert pt - res.pos_map[j] == t - j
        for blk in cache.blocks.values():
            for m, keep in enumerate(cache.pair_mask):
                if not keep:
                    assert blk.desc[2 * m] == 0.0 and blk.desc[2 * m + 1] == 0.0
        for rb in res.residual_buckets:
            if rb.gate:
                assert rb.mean_logit + rb.delta_b <= rb.ub_b + 1e-12


def test_sound_bounds_zero_violations() -> None:
    rng = random.Random(2026)
    d, S, B, W_B, k, T = 16, 2, 7, 2, 2, 70
    inv_sqrt_d = 1.0 / math.sqrt(d)
    cache = DyadicKVCache(DyadicKVConfig(d=d, S=S, B=B, W_B=W_B, k=k))
    mu_pre = _rand_vec(rng, d, 3.0)
    keys = []
    for t in range(T):
        k0 = [mu_pre[i] + rng.gauss(0.0, 0.8) for i in range(d)]
        kt = apply_rope(k0, t, cache.theta)
        keys.append(kt)
        cache.push(kt, _rand_vec(rng, d))

    t_eval = T - 1
    tighter = 0
    for _ in range(500):
        q = _rand_vec(rng, d, 2.5)
        q0 = apply_rope(q, -t_eval, cache.theta)
        for blk in cache.blocks.values():
            ub = cache.block_upper_bound(blk, q0, t_eval)
            exact_max = max(dot(q, keys[j]) * inv_sqrt_d for j in range(blk.start, blk.end))
            assert ub >= exact_max
            so2 = sum(
                math.hypot(q0[2 * m], q0[2 * m + 1]) * blk.r_pair_max[m]
                for m in range(d // 2)
            ) * inv_sqrt_d
            if ub < so2 - 1e-6:
                tighter += 1
        for bk in cache.forest:
            ub_b = cache.bucket_upper_bound(bk, q0, t_eval)
            exact_max = max(dot(q, keys[j]) * inv_sqrt_d for j in range(bk.start, bk.end))
            assert ub_b >= exact_max
    assert tighter > 0


def test_certified_cumulant_gate_blocks_blowup() -> None:
    rng = random.Random(7)
    d = 16
    cache = DyadicKVCache(
        DyadicKVConfig(d=d, S=2, B=8, W_B=1, k=1, gate_mode=GateMode.CERTIFIED)
    )
    for _ in range(64):
        cache.push(_rand_vec(rng, d, 2.0), _rand_vec(rng, d, 1.0))

    q_base = _rand_vec(rng, d, 1.0)
    res_mod = cache.query([[x * 0.25 for x in q_base]])
    res_hi = cache.query([[x * 100.0 for x in q_base]])

    assert res_mod.gates_active > 0
    assert res_hi.gates_blocked > 0
    assert res_hi.gates_active == 0
    assert res_hi.max_delta_b == 0.0
    assert all(math.isfinite(v) for v in res_hi.outputs[0])


def test_hostile_inputs() -> None:
    with pytest.raises(ValueError):
        DyadicKVConfig(d=0, S=0, B=4, W_B=1, k=1) and DyadicKVCache(DyadicKVConfig(d=0, S=0, B=4, W_B=1, k=1))
    with pytest.raises(ValueError):
        DyadicKVCache(DyadicKVConfig(d=7, S=0, B=4, W_B=1, k=1))
    with pytest.raises(ValueError):
        DyadicKVCache(DyadicKVConfig(d=8, S=0, B=0, W_B=1, k=1))
    with pytest.raises(ValueError):
        DyadicKVCache(DyadicKVConfig(d=8, S=0, B=4, W_B=0, k=1))

    cache = DyadicKVCache(DyadicKVConfig(d=8, S=2, B=4, W_B=1, k=1))
    with pytest.raises(ValueError):
        cache.push([float("nan")] + [0.0] * 7, [0.0] * 8)
    with pytest.raises(ValueError):
        cache.push([0.0] * 8, [float("inf")] + [0.0] * 7)
    with pytest.raises(ValueError):
        cache.query([[0.0] * 8])
