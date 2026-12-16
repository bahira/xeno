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
