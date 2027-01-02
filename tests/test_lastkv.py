"""Tests for xeno_py.lastkv and LastKV x XENO-HKV L4 synergy.

SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from xeno_py.hkv_tier import DirectIOL4Archive, quantize_rows_i8
from xeno_py.lastkv import LastKVConfig, LastKVStack
from xeno_py.prefix_kv_cache import f32_to_bf16_u16


def test_full_vs_chunked_vs_incremental_parity() -> None:
    cfg = LastKVConfig(
        num_layers=4, num_heads=4, num_kv_heads=2, head_dim=16, chunk_size=16
    )
    stack = LastKVStack(cfg, seed=7)
    rng = np.random.default_rng(123)
    x = rng.normal(0.0, 0.5, (53, cfg.num_heads * cfg.head_dim)).astype(np.float32)

    # (a) 1-shot full prefill
    out_full, c_full = stack.forward(x, shared_v=True)
    assert c_full.seen_tokens == 53

    # (b) Uneven chunked prefill crossing 3 chunk boundaries
    c_chunk = stack.new_cache()
    parts = []
    pos = 0
    for step in (7, 19, 11, 16):
        o, c_chunk = stack.forward(x[pos : pos + step], cache=c_chunk, shared_v=True)
        parts.append(o)
        pos += step
    out_chunk = np.concatenate(parts, axis=0)
    assert np.max(np.abs(out_full - out_chunk)) < 1e-4

    # (c) 1-token-at-a-time incremental decode
    c_inc = stack.new_cache()
    inc_parts = []
    for t in range(x.shape[0]):
        o, c_inc = stack.forward(x[t : t + 1], cache=c_inc, shared_v=True)
        inc_parts.append(o)
    out_inc = np.concatenate(inc_parts, axis=0)
    assert np.max(np.abs(out_full - out_inc)) < 1e-4


def test_shared_v_vs_materialized_eager_parity() -> None:
    cfg = LastKVConfig(
        num_layers=4, num_heads=4, num_kv_heads=2, head_dim=16, chunk_size=16
    )
    stack = LastKVStack(cfg, seed=21)
    rng = np.random.default_rng(99)
    x = rng.normal(0.0, 0.4, (45, cfg.num_heads * cfg.head_dim)).astype(np.float32)

    out_sv, _ = stack.forward(x, shared_v=True)
    out_mat, _ = stack.forward(x, shared_v=False)
    assert np.max(np.abs(out_sv - out_mat)) < 1e-5


def test_lastkv_x_hkv_l4_synergy(tmp_path: Path) -> None:
    cfg = LastKVConfig(
        num_layers=4, num_heads=4, num_kv_heads=2, head_dim=32, chunk_size=16
    )
    stack = LastKVStack(cfg, seed=5)
    rng = np.random.default_rng(31)
    n_tok = 80  # 5 full chunks -> 4 older chunks offloaded to L4
    x = rng.normal(0.0, 0.4, (n_tok, cfg.num_heads * cfg.head_dim)).astype(np.float32)

    # Test int8 L4 offload + exact B&B recall + tamper rejection
    archives_i8 = [
        DirectIOL4Archive(cfg.head_dim, tmp_path / f"i8_h{h}", block_size=16, mode="int8")
        for h in range(cfg.num_kv_heads)
    ]
    try:
        cache = stack.new_cache(l4_archives=archives_i8)
        out, cache = stack.forward(x, cache=cache, shared_v=True, l4_top_k=8)
        assert out.shape == x.shape and np.all(np.isfinite(out))
        assert cache._deep_offloaded_tokens == 64  # 4 chunks * 16 tokens
        rep = cache.kv_memory_report(cfg.num_kv_heads, cfg.head_dim, elem_bytes=2)
        assert rep["cold_l4_savings_x"] == float(cfg.num_layers)
        # Disk footprint is ~4x smaller than L separate L4 archives
        assert rep["lastkv_cold_l4_disk_bytes"] > 0

        # Exact B&B top-k recall check on head 0
        arch0 = archives_i8[0]
        assert arch0.n_tok == 64
        q_probe = rng.normal(0.0, 1.0, cfg.head_dim).astype(np.float32)
        got_p, _gs, _gk, _gv, st = arch0.query_exact_topk(q_probe, k=4)
        assert st.exact_cert and got_p.size == 4

        # 1-byte CRC32C tamper check on block 0
        raw = bytearray(arch0.blk_path.read_bytes())
        raw[16] ^= 0x01
        arch0.blk_path.write_bytes(bytes(raw))
        with pytest.raises(ValueError, match="CRC32C"):
            arch0.query_exact_topk(q_probe, k=4)
    finally:
        for a in archives_i8:
            a.close()

    # Test lossless bf16_v7 L4 bit-exact uint16 round-trip
    with DirectIOL4Archive(cfg.head_dim, tmp_path / "v7_h0", block_size=16, mode="bf16_v7") as arch_v7:
        k_u16 = f32_to_bf16_u16(rng.normal(0.0, 1.0, (32, cfg.head_dim)).astype(np.float32))
        v_u16 = f32_to_bf16_u16(rng.normal(0.0, 1.0, (32, cfg.head_dim)).astype(np.float32))
        arch_v7.append(k_u16, v_u16, np.arange(32, dtype=np.int32))
        q = rng.normal(0.0, 1.0, cfg.head_dim).astype(np.float32)
        gp, _gs, gk, gv, st = arch_v7.query_exact_topk(q, k=4)
        assert st.exact_cert
        assert np.array_equal(gk, k_u16[gp])
        assert np.array_equal(gv, v_u16[gp])


def test_zero_pytorch_import() -> None:
    xeno_py_dir = str(Path(__file__).resolve().parents[1] / "xeno_py")
    env = dict(os.environ)
    env["PYTHONPATH"] = xeno_py_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    res = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; sys.modules['torch'] = None; "
                "import xeno_py, xeno_py.lastkv; "
                "assert hasattr(xeno_py, 'LastKVStack')"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr


def test_lastkv_im098_partial_commit_and_l4_multitoken(tmp_path: Path) -> None:
    cfg = LastKVConfig(num_layers=2, num_heads=2, num_kv_heads=1, head_dim=16, chunk_size=8)
    stack = LastKVStack(cfg, seed=11)
    rng = np.random.default_rng(12)
    x = rng.normal(0.0, 0.3, (5, cfg.num_heads * cfg.head_dim)).astype(np.float32)

    cache = stack.new_cache()
    stack.forward(x, cache=cache)
    with pytest.raises(ValueError, match="partial chunk"):
        cache.commit_chunk()

    # Corrupt cache with deep populated while previous[layer_idx] is None
    bad_cache = stack.new_cache()
    bad_cache.deep = (
        np.zeros((1, 8, 16), dtype=np.float32),
        np.zeros((1, 8, 16), dtype=np.float32),
    )
    with pytest.raises(ValueError, match="previous"):
        stack.forward(x[:2], cache=bad_cache)

    # Multi-token query with L4 archive runs cleanly per query token
    arch = DirectIOL4Archive(cfg.head_dim, tmp_path / "l4_mt", block_size=8, mode="int8")
    try:
        c = stack.new_cache(l4_archives=[arch])
        x_full = rng.normal(0.0, 0.3, (28, cfg.num_heads * cfg.head_dim)).astype(np.float32)
        out, c = stack.forward(x_full, cache=c, shared_v=True, l4_top_k=4)
        assert out.shape == x_full.shape and np.all(np.isfinite(out))
        assert c._deep_offloaded_tokens == 16
    finally:
        arch.close()

