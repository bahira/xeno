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

__all__ = [
    "CompressedExpertStore",
    "ExpertPager",
    "PackedNibbleLRU8Set",
    "EcoSpecSignatureTable",
]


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


class EcoSpecSignatureTable:
    """EcoSpec 64-bit token-to-expert signature table & POPCNT tie-breaker.

    Direct CPU port of ``andginja/spark.cu`` ``src/kernels_peagle3_v9.cuh`` §7 (MIT):
    32,768 entries x 8 B = 256 KiB exact signature table, scoring marginal unique
    experts via hardware ``POPCNT`` (Python ``int.bit_count()`` == ``__popcll``).
    """

    DEFAULT_ENTRIES = 32768

    def __init__(self, entries: int = DEFAULT_ENTRIES) -> None:
        if entries <= 0 or (entries & (entries - 1)) != 0:
            raise ValueError(f"entries must be a positive power of two, got {entries}")
        self.entries = int(entries)
        self._mask = self.entries - 1
        self.table = [0] * self.entries

    @staticmethod
    def marginal_experts(active_mask: int, cand_sig: int) -> int:
        """Count newly activated expert bits: popcount(cand_sig & ~active_mask)."""
        return (int(cand_sig) & ~int(active_mask)).bit_count()

    def set_sig(self, tok_id: int, sig64: int) -> None:
        self.table[int(tok_id) & self._mask] = int(sig64) & 0xFFFFFFFFFFFFFFFF

    def lookup(self, tok_id: int) -> int:
        return self.table[int(tok_id) & self._mask]

    @classmethod
    def from_token_experts(cls, token_to_experts, entries: int = DEFAULT_ENTRIES) -> "EcoSpecSignatureTable":
        """Build signatures from a mapping ``{tok_id: iterable_of_expert_ids}`` (mod 64 bitset)."""
        inst = cls(entries=entries)
        for tok_id, eids in dict(token_to_experts).items():
            sig = 0
            for eid in eids:
                sig |= 1 << (int(eid) & 63)
            inst.set_sig(int(tok_id), sig)
        return inst

    def tiebreak_and_prune(
        self,
        init_active_mask: int,
        top1_tok,
        top1_logp,
        top2_tok=None,
        top2_logp=None,
        tie_eps: float = 0.15,
        max_marginal_cost=None,
    ):
        """Select near-tie drafts minimizing marginal unique experts and optionally flag prunes.

        Matches ``k_p3_ecospec_tiebreak_and_prune`` semantics:
        for slot ``m``, if ``(logp1 - logp2) <= tie_eps`` and ``c2 < c1``, picks ``top2_tok[m]``.
        Returns ``(chosen_tok, marginal_cost, final_mask, keep_flags)``.
        """
        mask = int(init_active_mask) & 0xFFFFFFFFFFFFFFFF
        chosen = []
        costs = []
        keep = []
        has_t2 = top2_tok is not None and top2_logp is not None
        for m in range(len(top1_tok)):
            t1 = int(top1_tok[m])
            p1 = float(top1_logp[m])
            s1 = self.lookup(t1)
            c1 = self.marginal_experts(mask, s1)
            pick, pick_sig, pick_cost = t1, s1, c1
            if has_t2:
                t2 = int(top2_tok[m])
                p2 = float(top2_logp[m])
                if (p1 - p2) <= float(tie_eps):
                    s2 = self.lookup(t2)
                    c2 = self.marginal_experts(mask, s2)
                    if c2 < c1:
                        pick, pick_sig, pick_cost = t2, s2, c2
            chosen.append(pick)
            costs.append(pick_cost)
            is_kept = True if max_marginal_cost is None else (pick_cost <= int(max_marginal_cost))
            keep.append(is_kept)
            if is_kept:
                mask |= pick_sig
        return chosen, costs, mask, keep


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

    def score_draft_overlap(self, candidate_expert_ids):
        """EcoSpec helper: count ``(hits, cold_misses)`` against currently resident experts."""
        with self._lock:
            resident = set(self._cache.keys())
        hits = 0
        misses = 0
        seen = set()
        for eid in candidate_expert_ids:
            k = int(eid)
            if k in seen:
                continue
            seen.add(k)
            if k in resident:
                hits += 1
            else:
                misses += 1
        return hits, misses

    def close(self):
        self._pool.shutdown(wait=True)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False
