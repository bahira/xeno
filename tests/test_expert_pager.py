import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "xeno_py"))

from xeno_py.expert_pager import CompressedExpertStore, ExpertPager


def _bf16_bits(arr):
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    return ((u32 + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype(np.uint16)


def _make_store(n_experts=8, shape=(64, 256), seed=5):
    rng = np.random.default_rng(seed)
    store = CompressedExpertStore()
    originals = {}
    for e in range(n_experts):
        w = _bf16_bits(rng.standard_normal(shape).astype(np.float32) * 0.05)
        store.add(e, w)
        originals[e] = w
    return store, originals


def test_pager_bit_exact_budget_never_exceeded_and_lru_eviction():
    store, originals = _make_store()
    expert_bytes = originals[0].nbytes
    budget = 3 * expert_bytes
    with ExpertPager(store, budget_bytes=budget) as pager:
        for e in range(8):
            got = pager.get(e)
            assert np.array_equal(got, originals[e])  # memcmp == 0
            assert pager.resident <= budget
        s = pager.stats()
        assert s["peak_resident_bytes"] <= budget
        assert s["evictions"] == 8 - 3
        assert s["misses"] == 8 and s["hits"] == 0

        # The 3 most recent experts are resident: re-reading them is a hit
        for e in (5, 6, 7):
            assert np.array_equal(pager.get(e), originals[e])
        assert pager.stats()["hits"] == 3
        # An evicted expert is a fresh miss but still bit-exact
        assert np.array_equal(pager.get(0), originals[0])
        assert pager.stats()["misses"] == 9


def test_pager_prefetch_turns_next_access_into_hit():
    store, originals = _make_store()
    budget = 4 * originals[0].nbytes
    with ExpertPager(store, budget_bytes=budget) as pager:
        assert pager.prefetch([2, 5]) == 2
        assert pager.prefetch([2]) == 0  # already in flight or resident
        pager.wait_prefetch()
        assert np.array_equal(pager.get(2), originals[2])
        assert np.array_equal(pager.get(5), originals[5])
        s = pager.stats()
        assert s["hits"] == 2 and s["misses"] == 0


def test_pager_rejects_expert_larger_than_budget_and_store_compresses():
    store, originals = _make_store(n_experts=4)
    raw = sum(store.raw_bytes(e) for e in store.ids())
    comp = sum(store.compressed_bytes(e) for e in store.ids())
    assert comp < raw  # gaussian BF16 weights are losslessly compressible

    with ExpertPager(store, budget_bytes=originals[0].nbytes // 2) as pager:
        with pytest.raises(MemoryError):
            pager.get(0)


def test_packed_nibble_lru8_matches_reference():
    from xeno_py.expert_pager import PackedNibbleLRU8Set

    lru = PackedNibbleLRU8Set()
    assert lru.ranks == 0x76543210
    assert lru.victim() == 7
    ref = list(range(8))
    rng = np.random.default_rng(7)
    for _ in range(500):
        way = int(rng.integers(0, 8))
        old_r = ref[way]
        for i in range(8):
            if i == way:
                ref[i] = 0
            elif ref[i] < old_r:
                ref[i] += 1
        lru.touch(way)
        got_ranks = [(lru.ranks >> (i * 4)) & 0xF for i in range(8)]
        assert got_ranks == ref
        assert lru.victim() == ref.index(7)


def test_seed_from_prefill_warms_turn1_hits():
    store, originals = _make_store(n_experts=8)
    budget = 3 * originals[0].nbytes
    routing = {0: 2, 1: 1, 2: 50, 3: 5, 4: 40, 5: 3, 6: 60, 7: 0}
    with ExpertPager(store, budget_bytes=budget) as pager:
        seeded = pager.seed_from_prefill(routing)
        assert seeded == [6, 2, 4]
        assert pager.resident <= budget
        misses_before = pager.stats()["misses"]
        hits_before = pager.stats()["hits"]
        for eid in (6, 2, 4):
            assert np.array_equal(pager.get(eid), originals[eid])
        assert pager.stats()["misses"] == misses_before
        assert pager.stats()["hits"] == hits_before + 3


def test_pin_cache_complement_handles_zero_and_nonzero_vram_slots():
    store, originals = _make_store(n_experts=6)
    budget = 3 * originals[0].nbytes

    # 0 VRAM slots (the Strata #10531 cliff): still pins full host complement!
    with ExpertPager(store, budget_bytes=budget) as pager:
        pinned = pager.pin_cache_complement(set())
        assert pinned == [0, 1, 2]
        assert pager.resident == budget
        assert np.array_equal(pager.get(0), originals[0])

    # Non-empty VRAM set {0, 1}: pins strictly non-VRAM complement experts.
    with ExpertPager(store, budget_bytes=budget) as pager:
        pinned2 = pager.pin_cache_complement({0, 1})
        assert pinned2 == [2, 3, 4]
        assert 0 not in pinned2 and 1 not in pinned2
        assert pager.resident == budget

