"""Tests for XENO-HKV tiered KV cache, sound Direct-I/O L4, and KV extensions.

SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from xeno_py.clustered_kv_pages import ClusteredKVSuperPages
from xeno_py.hkv_tier import (
    DirectIOL4Archive,
    HorizonTieredKVCache,
    TomographyAllocator,
    ZeroStateL1ExitGate,
    box_upper_bound,
    compute_sound_box,
    quantize_rows_i8,
)
from xeno_py.prefix_kv_cache import XenoPrefixKVCache, bf16_u16_to_f32, f32_to_bf16_u16


def _make_clustered(n: int, d: int, n_clusters: int, seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, 1.5, (n_clusters, d)).astype(np.float32)
    keys = np.empty((n, d), dtype=np.float32)
    vals = rng.normal(0.0, 1.0, (n, d)).astype(np.float32)
    for i in range(n):
        c = (i * n_clusters) // n
        keys[i] = centers[c] + rng.normal(0.0, 0.12, d).astype(np.float32)
    return keys, vals


def test_sound_box_no_violations() -> None:
    rng = np.random.default_rng(42)
    for scale in (1e-6, 1e-2, 1.0, 13.7, 1e4):
        k_raw = rng.uniform(-scale, scale, (16, 64)).astype(np.float32)
        k_raw[0, 1] = scale
        k_raw[1, 1] = -scale
        kq, ks = quantize_rows_i8(k_raw)
        k_hat = kq.astype(np.float32) * ks[:, None]
        bmin, bmax, bscale, max_ks = compute_sound_box(k_hat, float(ks.max()))
        q = rng.uniform(-5.0, 5.0, (16, 64)).astype(np.float32)
        ub_hat = box_upper_bound(q, bmin, bmax, bscale)
        ub_raw = box_upper_bound(q, bmin, bmax, bscale, max_kscale=max_ks)
        dots_hat = q.astype(np.float64) @ k_hat.astype(np.float64).T
        dots_raw = q.astype(np.float64) @ k_raw.astype(np.float64).T
        assert np.all(ub_hat >= dots_hat.max(axis=1))
        assert np.all(ub_raw >= dots_raw.max(axis=1))


def test_l4_exact_bnb_int8_and_tamper(tmp_path: Path) -> None:
    keys, vals = _make_clustered(512, 64, 32, seed=11)
    pos = np.arange(512, dtype=np.int32)
    kq, ks = quantize_rows_i8(keys)
    k_hat = kq.astype(np.float32) * ks[:, None]

    with DirectIOL4Archive(64, tmp_path / "l4_i8", block_size=16, mode="int8") as arch:
        arch.append(keys, vals, pos)
        rng = np.random.default_rng(123)
        pruned_total = 0
        blocks_total = 0
        for target in range(0, 512, 32):
            q = k_hat[target] + rng.normal(0.0, 0.04, 64).astype(np.float32)
            got_p, got_s, _gk, _gv, st = arch.query_exact_topk(q, k=8, use_decode_cache=False)
            assert st.exact_cert
            ref_scores = k_hat.astype(np.float64) @ q.astype(np.float64)
            ref_top = np.argsort(-ref_scores, kind="stable")[:8]
            assert np.array_equal(got_p, pos[ref_top])
            assert np.allclose(got_s, ref_scores[ref_top], atol=1e-4)
            pruned_total += st.blocks_pruned
            blocks_total += st.blocks_total
        assert pruned_total > 0
        assert blocks_total > 0

        # Span expansion [-1..+4]
        q_needle = k_hat[200] * 10.0
        exp_p, _s, _k, _v, _st = arch.query_exact_topk(q_needle, k=1, expand_lo=-1, expand_hi=4)
        assert exp_p.size == 6
        assert np.array_equal(exp_p, np.arange(exp_p[0], exp_p[0] + 6, dtype=np.int32))

        # Decode cache refresh interval
        arch.refresh_interval = 3
        arch.query_exact_topk(q_needle, k=4, use_decode_cache=True)
        _, _, _, _, st_hit = arch.query_exact_topk(q_needle, k=4, use_decode_cache=True)
        assert st_hit.cache_hit
        assert arch.decode_cache_hits == 1

        # 1-byte tamper detection must raise ValueError (flip inside block 12, where token 200 lives)
        target_blk = 200 // arch.block_size
        target_off = arch._blk_meta[target_blk][0] + 20
        data = bytearray(arch.blk_path.read_bytes())
        data[target_off] ^= 0x01
        arch.blk_path.write_bytes(bytes(data))
        with pytest.raises(ValueError, match="CRC32C"):
            arch.query_exact_topk(q_needle, k=4, use_decode_cache=False)


def test_l4_lossless_bf16_v7_roundtrip(tmp_path: Path) -> None:
    keys, vals = _make_clustered(256, 64, 16, seed=99)
    k_u16 = f32_to_bf16_u16(keys)
    v_u16 = f32_to_bf16_u16(vals)
    pos = np.arange(256, dtype=np.int32)

    with DirectIOL4Archive(64, tmp_path / "l4_v7", block_size=16, mode="bf16_v7") as arch:
        arch.append(k_u16, v_u16, pos)
        q = bf16_u16_to_f32(k_u16[100])
        got_p, _got_s, got_k, got_v, st = arch.query_exact_topk(q, k=6)
        assert st.exact_cert
        # Bit-exact uint16 BF16 recovery!
        assert np.array_equal(got_k, k_u16[got_p])
        assert np.array_equal(got_v, v_u16[got_p])
        assert got_k.dtype == np.uint16


def test_tiered_cache_strict_disjointness(tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    gate = ZeroStateL1ExitGate.random_init(n_groups=1, d_h=32, hidden=16, seed=3)
    with DirectIOL4Archive(32, tmp_path / "tier_l4", block_size=16, mode="int8") as l4:
        cache = HorizonTieredKVCache(
            32, l0_sink=8, l1_hot=16, l1_med=32, l2_ep=24, l2_hh=24, l4_archive=l4, gate=gate
        )
        n = 1024
        keys = rng.normal(0.0, 1.0, (n, 32)).astype(np.float32)
        vals = rng.normal(0.0, 1.0, (n, 32)).astype(np.float32)
        cache.append(keys, vals)
        assert cache.verify_disjointness()
        assert cache.hot_token_count() + l4.n_tok == n
        assert cache.hot_token_count() <= 8 + 16 + 32 + 24 + 24
        pos, kk, vv, _st = cache.gather_attention_kv(keys[100], l4_top_k=8, expand_lo=-1, expand_hi=4)
        assert len(set(pos.tolist())) == len(pos)
        assert kk.shape[0] == pos.shape[0] == vv.shape[0]

    # Gate npz save/load parity
    npz_path = tmp_path / "gate.npz"
    gate.save_npz(npz_path)
    gate2 = ZeroStateL1ExitGate.load_npz(npz_path)
    feats = gate.build_features(keys[:4], vals[:4], n_exit=2)
    assert np.allclose(gate.score(feats), gate2.score(feats), atol=1e-6)


def test_tomography_allocator_and_extensions(tmp_path: Path) -> None:
    # 8 groups: only 2 are strong retrieval groups
    ret = [[0.01, 0.90], [0.02, 0.01], [0.85, 0.03], [0.01, 0.02]]
    exc = [[0.0, 0.2], [0.0, 0.0], [0.2, 0.0], [0.0, 0.0]]
    plan = TomographyAllocator.allocate_slots(
        ret, exc, total_group_slots=512, min_k=16, max_k=256, granularity=16, top_l4_frac=0.25
    )
    assert plan["total_group_slots"] == 512
    flat_mask = [m for row in plan["l4_mask"] for m in row]
    assert sum(flat_mask) == 2  # 4x fewer L4 groups!
    assert plan["l4_mask"][0][1] and plan["l4_mask"][2][0]

    # ClusteredKVSuperPages extensions
    keys, vals = _make_clustered(256, 32, 16, seed=19)
    sp = ClusteredKVSuperPages.build(keys, page_size=32, clustered=True)
    exp_ids, core_ids, _sc, pruned_pct = sp.exact_topk_with_span(keys[100], k=2, expand_lo=-1, expand_hi=4)
    assert set(core_ids.tolist()).issubset(set(exp_ids.tolist()))
    assert pruned_pct >= 0.0
    with sp.to_l4_archive(vals, str(tmp_path / "sp_l4")) as arch:
        assert arch.n_tok == 256

    # XenoPrefixKVCache tomography mask & dontneed save/load
    pkv = XenoPrefixKVCache(block_tokens=16, compress=True, tomography_active_groups=flat_mask)
    assert pkv.should_cache_group(1) is True
    assert pkv.should_cache_group(0) is False
    toks = list(range(32))
    k_blks = [np.zeros((16, 16), dtype=np.float32), np.ones((16, 16), dtype=np.float32)]
    v_blks = [np.zeros((16, 16), dtype=np.float32), np.ones((16, 16), dtype=np.float32)]
    pkv.insert_prefix(toks, k_blks, v_blks)
    vp = tmp_path / "pkv.xpkv"
    pkv.save(vp, dontneed=True)
    pkv2 = XenoPrefixKVCache.load(vp, verify_hash=True, dontneed=True)
    assert len(pkv2.blocks) == len(pkv.blocks)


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
                "import xeno_py, xeno_py.hkv_tier; "
                "assert hasattr(xeno_py, 'HorizonTieredKVCache')"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr


def test_async_l4_store_pipeline_and_rotating_buffers(tmp_path: Path) -> None:
    from xeno_py.hkv_tier import AsyncL4StorePipeline

    n_blocks = 6
    blk_sz = 16
    d_h = 32
    keys, vals = _make_clustered(n_blocks * blk_sz, d_h, 8, seed=321)
    pos = np.arange(n_blocks * blk_sz, dtype=np.int32)

    with DirectIOL4Archive(d_h, tmp_path / "async_l4", block_size=blk_sz, mode="int8") as arch:
        with AsyncL4StorePipeline(arch, max_queue=16, n_load_buffers=4) as pipe:
            tickets = []
            for b in range(n_blocks):
                s = b * blk_sz
                e = s + blk_sz
                tickets.append(pipe.submit_block_async(keys[s:e], vals[s:e], pos[s:e]))
            # Concurrent query succeeds without blocking on background compression.
            q_pos, _, _, _, _ = arch.query_exact_topk(keys[0], k=2, use_decode_cache=False)
            assert q_pos.ndim == 1
            pipe.flush_async()
            for t in tickets:
                assert t.done
                assert t.error is None
                assert t.block_id >= 0
                assert t.compressed_bytes > 0

            # Rotating 4-slot load buffer ring across 6 blocks (> ring size).
            loaded = [pipe.load_block_rotating(b) for b in range(n_blocks)]
            assert len(loaded) == n_blocks
            for b, (kb, vb, pb) in enumerate(loaded):
                assert kb.shape == (blk_sz, d_h)
                assert vb.shape == (blk_sz, d_h)
                assert np.array_equal(pb, pos[b * blk_sz : (b + 1) * blk_sz])

            st = pipe.stats()
            assert st["submitted"] == n_blocks
            assert st["completed"] == n_blocks
            assert st["committed_blocks"] == n_blocks
            assert st["load_buffer_slots"] == 4

        # Flip 1 byte in block 2 to verify CRC32C tamper detection.
        target_off = arch._blk_meta[2][0] + 12
        raw = bytearray(arch.blk_path.read_bytes())
        raw[target_off] ^= 0x01
        arch.blk_path.write_bytes(bytes(raw))
        with pytest.raises(ValueError, match="CRC32C"):
            arch.query_exact_topk(keys[2 * blk_sz], k=4, use_decode_cache=False)


def test_async_l4_load_unblocked_during_slow_pwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading
    import xeno_py.hkv_tier as hkv_mod
    from xeno_py.hkv_tier import AsyncL4StorePipeline

    blk_sz = 16
    d_h = 32
    keys, vals = _make_clustered(2 * blk_sz, d_h, 4, seed=404)
    pos = np.arange(2 * blk_sz, dtype=np.int32)

    orig_pwrite = hkv_mod._pwrite_all
    block1_entered = threading.Event()
    release_block1 = threading.Event()
    write_calls = 0
    write_lock = threading.Lock()

    def slow_pwrite(fd: int, data: bytes, offset: int) -> None:
        nonlocal write_calls
        with write_lock:
            write_calls += 1
            call_idx = write_calls
        # Calls 1,2 are block 0 (blk + box); call 3 is block 1 blk write.
        if call_idx == 3:
            block1_entered.set()
            assert release_block1.wait(timeout=5.0), "timed out waiting to release stalled write"
        orig_pwrite(fd, data, offset)

    monkeypatch.setattr(hkv_mod, "_pwrite_all", slow_pwrite)

    with DirectIOL4Archive(d_h, tmp_path / "async_l4_slow", block_size=blk_sz, mode="int8") as arch:
        pipe = AsyncL4StorePipeline(arch, max_queue=8, n_load_buffers=2)
        try:
            t0 = pipe.submit_block_async(keys[:blk_sz], vals[:blk_sz], pos[:blk_sz])
            pipe.flush_async()
            assert t0.done and t0.error is None and t0.block_id == 0

            t1 = pipe.submit_block_async(keys[blk_sz:], vals[blk_sz:], pos[blk_sz:])
            assert block1_entered.wait(timeout=5.0)

            # Urgent rotating load & stats MUST complete while block 1 pwrite is stalled.
            _kb, _vb, pb = pipe.load_block_rotating(0)
            assert np.array_equal(pb, pos[:blk_sz])
            st = pipe.stats()
            assert st["committed_blocks"] == 1
            assert st["submitted"] == 2
        finally:
            release_block1.set()
            pipe.close()

        assert t1.done and t1.error is None and t1.block_id == 1
        with pytest.raises(RuntimeError, match="closed"):
            pipe.submit_block_async(keys[:blk_sz], vals[:blk_sz], pos[:blk_sz])
        pipe.close()
