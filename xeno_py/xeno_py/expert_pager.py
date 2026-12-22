"""Budgeted lazy expert pager over losslessly compressed BF16 weights.

Cold experts live as `xeno_py.v7` compressed blobs. A fixed decoded-RAM budget
holds the hot set (LRU); a worker pool decodes ahead of use. The v7 decoder is
a ctypes call, which releases the GIL, so a prefetch decode overlaps compute
running in the caller's thread. Decoded arrays are bit-exact (memcmp == 0).

Scope: this is a userspace CPU pager. It is not the xeno-osfs PROT_NONE/SIGSEGV
path and it does not issue pinned host-to-device copies.
"""
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import v7

__all__ = ["CompressedExpertStore", "ExpertPager", "PackedNibbleLRU8Set"]


class PackedNibbleLRU8Set:
    """8-way packed 32-bit nibble LRU matching C99 ``XenoNibbleLRU8`` bit-for-bit."""

    def __init__(self, initial_ranks: int = 0x76543210) -> None:
        self.ranks: int = int(initial_ranks) & 0xFFFFFFFF

    def touch(self, way: int) -> int:
        w = int(way) & 7
        r = self.ranks
        target = (r >> (w * 4)) & 0xF
        nxt = 0
        for i in range(8):
            ri = (r >> (i * 4)) & 0xF
            if i == w:
                ri = 0
            elif ri < target:
                ri += 1
            nxt |= ri << (i * 4)
        self.ranks = nxt & 0xFFFFFFFF
        return self.ranks

    def victim(self) -> int:
        r = self.ranks
        for i in range(8):
            if ((r >> (i * 4)) & 0xF) == 7:
                return i
        return 7


class CompressedExpertStore:
    """Holds experts as lossless v7 blobs keyed by integer id."""

    def __init__(self):
        self._items = {}

    def add(self, expert_id, w_bf16_u16):
        w = np.ascontiguousarray(w_bf16_u16, dtype=np.uint16)
        payload, off = v7.compress_bf16(w.ravel())
        self._items[int(expert_id)] = (payload, off, int(w.size), tuple(w.shape))

    def ids(self):
        return sorted(self._items)

    def raw_bytes(self, expert_id):
        return self._items[int(expert_id)][2] * 2

    def compressed_bytes(self, expert_id):
        payload, off, _, _ = self._items[int(expert_id)]
        return int(len(payload) + len(off))

    def decode(self, expert_id):
        payload, off, n, shape = self._items[int(expert_id)]
        return v7.decompress_bf16(payload, off, n).reshape(shape).copy()


class ExpertPager:
    """LRU decoded-expert cache with a hard residency budget and async prefetch."""

    def __init__(self, store, budget_bytes, prefetch_workers=1):
        if budget_bytes <= 0:
            raise ValueError(f"budget_bytes must be > 0, got {budget_bytes}")
        self.store = store
        self.budget = int(budget_bytes)
        self._cache = OrderedDict()
        self._inflight = {}
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=max(1, int(prefetch_workers)))
        self.resident = 0
        self.peak_resident = 0
        self.hits = 0
        self.misses = 0
        self.prefetch_waits = 0
        self.evictions = 0

    def _insert_locked(self, eid, arr):
        need = int(arr.nbytes)
        if need > self.budget:
            raise MemoryError(f"expert {eid} needs {need} B > budget {self.budget} B")
        while self.resident + need > self.budget:
            _, old = self._cache.popitem(last=False)
            self.resident -= int(old.nbytes)
            self.evictions += 1
        self._cache[eid] = arr
        self.resident += need
        self.peak_resident = max(self.peak_resident, self.resident)

    def _load(self, eid):
        try:
            arr = self.store.decode(eid)
            with self._lock:
                self._insert_locked(eid, arr)
            return arr
        finally:
            with self._lock:
                self._inflight.pop(eid, None)

    def get(self, expert_id):
        """Return the decoded expert (blocks on an in-flight prefetch if needed)."""
        eid = int(expert_id)
        with self._lock:
            arr = self._cache.get(eid)
            if arr is not None:
                self._cache.move_to_end(eid)
                self.hits += 1
                return arr
            fut = self._inflight.get(eid)
            if fut is None:
                self.misses += 1
                fut = self._pool.submit(self._load, eid)
                self._inflight[eid] = fut
            else:
                self.prefetch_waits += 1
        return fut.result()

    def prefetch(self, expert_ids):
        """Start background decodes for ids that are neither resident nor in flight."""
        started = 0
        for e in expert_ids:
            eid = int(e)
            with self._lock:
                if eid in self._cache or eid in self._inflight:
                    continue
                self._inflight[eid] = self._pool.submit(self._load, eid)
                started += 1
        return started

    def wait_prefetch(self):
        """Block until every in-flight decode has finished."""
        with self._lock:
            futs = list(self._inflight.values())
        for f in futs:
            f.result()

    def stats(self):
        return {
            "budget_bytes": self.budget,
            "resident_bytes": self.resident,
            "peak_resident_bytes": self.peak_resident,
            "hits": self.hits,
            "misses": self.misses,
            "prefetch_waits": self.prefetch_waits,
            "evictions": self.evictions,
        }

    def seed_from_prefill(self, routing_counts):
        """Decode and cache top-routed prefill experts up to ``self.budget``.

        Warns Turn-1 decode by eliminating cold-expert decode stalls for the
        hottest experts identified during prefill. Returns list of seeded IDs.
        """
        ranked = sorted(
            ((int(cnt), int(eid)) for eid, cnt in dict(routing_counts).items() if cnt > 0),
            key=lambda item: (-item[0], item[1]),
        )
        seeded = []
        used = 0
        for _, eid in ranked:
            need = self.store.raw_bytes(eid)
            if used + need > self.budget:
                continue
            self.get(eid)
            used += need
            seeded.append(eid)
            if used >= self.budget:
                break
        return seeded

    def pin_cache_complement(self, vram_resident_ids, priority_order=None):
        """Pin host-RAM complement experts even when VRAM holds 0 expert slots.

        Fixes the 0-slot cliff where empty ``vram_resident_ids`` would otherwise
        skip host pinning and thrash cold storage on Turn-1.
        """
        in_vram = {int(e) for e in vram_resident_ids}
        order = (
            [int(e) for e in priority_order]
            if priority_order is not None
            else self.store.ids()
        )
        pinned = []
        used = 0
        for eid in order:
            if eid in in_vram:
                continue
            need = self.store.raw_bytes(eid)
            if used + need > self.budget:
                continue
            self.get(eid)
            used += need
            pinned.append(eid)
            if used >= self.budget:
                break
        return pinned

    def close(self):
        self._pool.shutdown(wait=True)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False
