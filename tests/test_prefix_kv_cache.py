"""Falsification tests for xeno_py.prefix_kv_cache."""

from pathlib import Path
import sys

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "xeno_py"))

from xeno_py.prefix_kv_cache import (
    XenoPrefixKVCache,
    bf16_u16_to_f32,
    block_hash,
    f32_to_bf16_u16,
)


def _make_kv_blocks(n_blocks: int, block_tokens: int, dim: int, seed: int):
    rng = np.random.default_rng(seed)
    k_blocks = [
        f32_to_bf16_u16(rng.standard_normal((block_tokens, dim), dtype=np.float32) * 0.25)
        for _ in range(n_blocks)
    ]
    v_blocks = [
        f32_to_bf16_u16(rng.standard_normal((block_tokens, dim), dtype=np.float32) * 0.25)
        for _ in range(n_blocks)
    ]
    return k_blocks, v_blocks


def test_bf16_v7_bit_exact_roundtrip_and_compression_ratio():
    # block_tokens=16, dim=512 -> K+V per block = 16*512*2 = 16,384 uint16 elements (v7 native BLK).
    block_tokens = 16
    dim = 512
    n_blocks = 4
    tokens = np.arange(n_blocks * block_tokens, dtype=np.int64)
    k_blocks, v_blocks = _make_kv_blocks(n_blocks, block_tokens, dim, seed=42)

    cache = XenoPrefixKVCache(block_tokens=block_tokens, compress=True)
    ins = cache.insert_prefix(tokens, k_blocks, v_blocks)
    assert ins["inserted_blocks"] == n_blocks
    assert ins["reused_blocks"] == 0
    assert ins["ratio"] < 0.85, f"expected real v7 compression < 0.85, got {ins['ratio']:.4f}"
    assert all(b.kv_codec == "v7" for b in cache.blocks.values())

    k_got, v_got, conv_got, info = cache.fetch_prefix(tokens, verify_hash=True)
    assert conv_got is None
    assert info["matched_tokens"] == n_blocks * block_tokens
    assert np.array_equal(k_got, np.concatenate(k_blocks, axis=0))
    assert np.array_equal(v_got, np.concatenate(v_blocks, axis=0))
    # Sanity check BF16 round-trip helper preserves finite values.
    f32 = bf16_u16_to_f32(k_got)
    assert np.all(np.isfinite(f32))
    print(f"v7_prefix_ratio={ins['ratio']:.4f} raw={ins['raw_bytes']} comp={ins['compressed_bytes']}")


def test_chained_sha256_prefix_match_and_mutation_invalidation():
    block_tokens = 16
    dim = 128
    shared = np.arange(256, dtype=np.int64)  # 16 full blocks
    k_s, v_s = _make_kv_blocks(16, block_tokens, dim, seed=1)

    cache = XenoPrefixKVCache(block_tokens=block_tokens, compress=True)
    cache.insert_prefix(shared, k_s, v_s)

    # Divergent subagent suffixes share exact 256-token hit.
    for agent_id in range(3):
        suffix = np.arange(10000 + agent_id * 100, 10000 + agent_id * 100 + 37, dtype=np.int64)
        query = np.concatenate([shared, suffix])
        info = cache.match_prefix(query)
        assert info["matched_tokens"] == 256
        assert info["matched_blocks"] == 16

    # Mutate 1 token inside block 1 (index 31): block 0 still hits, blocks 1..15 miss.
    mutated = shared.copy()
    mutated[31] += 1
    info_mut = cache.match_prefix(mutated)
    assert info_mut["matched_tokens"] == 16
    assert info_mut["matched_blocks"] == 1

    # Tenant salt isolation prevents cross-tenant hits on identical tokens.
    assert cache.match_prefix(shared, salt=b"tenant-b")["matched_tokens"] == 0
    assert block_hash(None, shared[:16]) != block_hash(None, shared[:16], salt=b"tenant-b")


def test_leaf_first_lru_eviction_never_orphans_children():
    block_tokens = 16
    dim = 512  # ~21.7 KB compressed per block under v7
    trunk = np.arange(32, dtype=np.int64)  # 2 blocks: B0 -> B1
    branch_a = np.concatenate([trunk, np.arange(100, 116, dtype=np.int64)])  # B0 -> B1 -> A
    branch_b = np.concatenate([trunk, np.arange(200, 216, dtype=np.int64)])  # B0 -> B1 -> B

    ka, va = _make_kv_blocks(3, block_tokens, dim, seed=10)
    kb, vb = _make_kv_blocks(3, block_tokens, dim, seed=20)
    # Share exact trunk K/V tensors.
    kb[0], vb[0], kb[1], vb[1] = ka[0], va[0], ka[1], va[1]

    # Measure uncompressed-budget-free size of 3 blocks to cap tightly at 3 blocks.
    probe = XenoPrefixKVCache(block_tokens=block_tokens, compress=True)
    probe.insert_prefix(branch_a, ka, va)
    budget_3_blocks = probe.stats()["compressed_bytes"]

    cache = XenoPrefixKVCache(
        block_tokens=block_tokens, max_compressed_bytes=budget_3_blocks, compress=True
    )
    cache.insert_prefix(branch_a, ka, va)
    h_a = cache.match_prefix(branch_a)["block_hashes"][-1]
    h_b0, h_b1 = cache.match_prefix(trunk)["block_hashes"]

    # Insert branch_b: forces eviction of leaf A first, preserving shared trunk B0->B1!
    ins_b = cache.insert_prefix(branch_b, kb, vb)
    assert ins_b["reused_blocks"] == 2
    assert ins_b["inserted_blocks"] == 1
    assert ins_b["evicted_blocks"] >= 1
    assert cache.stats()["compressed_bytes"] <= budget_3_blocks
    assert h_a not in cache.blocks
    assert h_b0 in cache.blocks and h_b1 in cache.blocks
    # Zero dangling parent or child pointers.
    for d, blk in cache.blocks.items():
        if blk.parent is not None:
            assert blk.parent in cache.blocks
            assert d in cache.blocks[blk.parent].children
        for ch in blk.children:
            assert ch in cache.blocks
            assert cache.blocks[ch].parent == d


def test_hybrid_conv_checkpoint_attached_per_block():
    block_tokens = 16
    dim = 128
    n_blocks = 3
    tokens = np.arange(n_blocks * block_tokens, dtype=np.int64)
    k_blocks, v_blocks = _make_kv_blocks(n_blocks, block_tokens, dim, seed=7)
    rng = np.random.default_rng(7)
    conv_states = [
        f32_to_bf16_u16(rng.standard_normal((3, dim), dtype=np.float32))
        for _ in range(n_blocks)
    ]
    cache = XenoPrefixKVCache(block_tokens=block_tokens, compress=True)
    cache.insert_prefix(tokens, k_blocks, v_blocks, conv_states=conv_states)

    _, _, c2, info = cache.fetch_prefix(tokens[: 2 * block_tokens], verify_hash=True)
    assert info["matched_blocks"] == 2
    assert c2 is not None and np.array_equal(c2, conv_states[1])

    _, _, c3, info3 = cache.fetch_prefix(tokens, verify_hash=True)
    assert info3["matched_blocks"] == 3
    assert c3 is not None and np.array_equal(c3, conv_states[2])


def test_disk_vault_persistence_and_1bit_corruption_trap(tmp_path: Path):
    block_tokens = 16
    dim = 512
    tokens = np.arange(64, dtype=np.int64)
    k_blocks, v_blocks = _make_kv_blocks(4, block_tokens, dim, seed=99)

    cache = XenoPrefixKVCache(block_tokens=block_tokens, compress=True)
    cache.insert_prefix(tokens, k_blocks, v_blocks)
    vault = tmp_path / "prefix_vault.xpkv"
    cache.save(vault)

    loaded = XenoPrefixKVCache.load(vault, verify_hash=True)
    k_got, v_got, _, info = loaded.fetch_prefix(tokens, verify_hash=True)
    assert info["matched_tokens"] == 64
    assert np.array_equal(k_got, np.concatenate(k_blocks, axis=0))
    assert np.array_equal(v_got, np.concatenate(v_blocks, axis=0))

    # Flip 1 bit in vault file -> load(verify_hash=True) must reject it.
    raw = bytearray(vault.read_bytes())
    raw[-1] ^= 0x01
    bad_vault = tmp_path / "bad_vault.xpkv"
    bad_vault.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="SHA-256"):
        XenoPrefixKVCache.load(bad_vault, verify_hash=True)

    # Flip 1 bit in live in-memory block payload -> fetch_prefix must reject it.
    target = next(iter(loaded.blocks.values()))
    p_bad = bytearray(target.kv_payload)
    p_bad[0] ^= 0x01
    target.kv_payload = bytes(p_bad)
    with pytest.raises(ValueError, match="integrity check failed"):
        loaded.fetch_prefix(tokens, verify_hash=True)


def test_multi_agent_swarm_hit_rate_and_cost_savings():
    block_tokens = 16
    dim = 512
    shared_tokens = np.arange(512, dtype=np.int64)  # 32 blocks shared repo+system prompt
    ks, vs = _make_kv_blocks(32, block_tokens, dim, seed=123)

    cache = XenoPrefixKVCache(block_tokens=block_tokens, compress=True)
    cache.insert_prefix(shared_tokens, ks, vs)

    for i in range(5):
        suffix = np.arange(50000 + i * 200, 50000 + i * 200 + 64, dtype=np.int64)
        cache.match_prefix(np.concatenate([shared_tokens, suffix]))

    st = cache.stats()
    savings = cache.estimate_cost_savings(input_price_per_m=0.30, cached_price_per_m=0.006)
    assert abs(st["token_hit_rate"] - (512 / 576)) < 1e-12
    assert st["token_hit_rate"] > 0.70
    assert st["compression_ratio"] < 0.85
    assert savings["savings_ratio"] > 0.85
    print(
        f"swarm_hit_rate={st['token_hit_rate']:.4f} "
        f"ratio={st['compression_ratio']:.4f} "
        f"cost_savings={savings['savings_ratio']:.4f}"
    )
