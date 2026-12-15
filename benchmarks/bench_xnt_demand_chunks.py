#!/usr/bin/env python3
"""Demand-chunk experiment for .xnt: what cache policy actually pays?

Builds a synthetic MoE transformer in BF16, packs it into a real XNT1 shard
with the real XENO codec, then replays a token trace under several policies:

  resident    : decode everything once, keep it all (today's loader)
  lru         : one plain LRU over the whole working set (the naive idea)
  ring        : pinned embed/lm_head + a ring of `slots` stages (double buffer)
  ring+experts: ring for dense weights + a separate LRU for MoE experts
  + prefetch  : one-stage lookahead decode on a worker thread

Reported per policy: bytes decoded (the real I/O+decode cost), hit rate,
per-token decoded bytes and wall time. Every cached tensor is checked
bit-exact against the original.

Run: python benchmarks/bench_xnt_demand_chunks.py --quick
"""
import argparse
import os
import random
import sys
import tempfile
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "xeno_py"))

import qwen4_xnt as q  # noqa: E402


def build_shard(path, layers, hidden, vocab, experts, seed=0):
    """Write one real XNT1 shard of a synthetic MoE transformer; return the tensors."""
    g = torch.Generator().manual_seed(seed)

    def t(*shape):
        return torch.randn(*shape, generator=g, dtype=torch.bfloat16).contiguous()

    tensors = {"model.embed_tokens.weight": t(vocab, hidden)}
    for layer in range(layers):
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            tensors[f"model.layers.{layer}.self_attn.{proj}.weight"] = t(hidden, hidden)
        for e in range(experts):
            tensors[f"model.layers.{layer}.mlp.experts.{e}.gate.weight"] = t(hidden, hidden)
            tensors[f"model.layers.{layer}.mlp.experts.{e}.down.weight"] = t(hidden, hidden)
    tensors["lm_head.weight"] = t(vocab, hidden)

    w = q.XntShardWriter(path, shard="synthetic")
    for name, tensor in tensors.items():
        w.add_bf16(name, tensor)
    w.close()
    return tensors


def _stage_of(name):
    if ".layers." not in name:
        return None  # embed / lm_head: pinned
    return int(name.split(".layers.")[1].split(".")[0])


class DemandChunkCache:
    """Two-tier cache over one .xnt shard: stage ring + expert LRU (+ prefetch)."""

    def __init__(self, path, policy="ring", slots=2, expert_slots=0, prefetch=0):
        self._fp, self._mm, self._mv, entries, self._body = q._open_shard(path)
        self._native = q._native()
        self._by_name = {e["name"]: e for e in entries}
        self.policy = policy
        self.slots = int(slots)
        self._expert_cap = int(expert_slots)   # in expert tensors, not bytes
        self._expert_count = 0
        self._pinned = {}
        self._stages = OrderedDict()      # stage -> {name: (tensor, nbytes)}
        self._experts = OrderedDict()     # name -> (tensor, nbytes)
        self._expert_used = 0
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=prefetch) if prefetch else None
        self._pending = set()
        self.stats = {"hits": 0, "misses": 0, "bytes_decoded": 0, "evictions": 0}

    def _decode(self, name):
        e = self._by_name[name]
        lo = self._body + e["offset"]
        hi = lo + e["stored_len"]
        if e["method"] != "bf16":
            raise ValueError(f"unsupported method {e['method']!r} in this experiment")
        return q._decode_into(self._mv[lo:lo + e["payload_len"]],
                              self._mv[lo + e["payload_len"]:hi], e, native=self._native)

    def _lookup(self, name):
        """Return the cached tensor or None (caller holds the lock)."""
        stage = _stage_of(name)
        if stage is None:
            return self._pinned.get(name)
        if name in self._experts:
            self._experts.move_to_end(name)
            return self._experts[name][0]
        bucket = self._stages.get(stage)
        if bucket and name in bucket:
            self._stages.move_to_end(stage)
            return bucket[name][0]
        return None

    def _insert(self, name, tensor):
        nbytes = tensor.numel() * tensor.element_size()
        stage = _stage_of(name)
        if stage is None:
            self._pinned[name] = tensor
        elif ".experts." in name and self._expert_cap > 0:
            while self._expert_count >= self._expert_cap and self._experts:
                _, (_, ev) = self._experts.popitem(last=False)
                self._expert_count -= 1
                self.stats["evictions"] += 1
            self._experts[name] = (tensor, nbytes)
            self._expert_count += 1
        else:
            self._stages.setdefault(stage, {})[name] = (tensor, nbytes)
            self._stages.move_to_end(stage)
            while len(self._stages) > self.slots:
                _, evicted = self._stages.popitem(last=False)
                self.stats["evictions"] += len(evicted)

    def get(self, name, _background=False):
        with self._lock:
            hit = self._lookup(name)
            if hit is not None:
                if not _background:
                    self.stats["hits"] += 1
                return hit
        tensor = self._decode(name)
        with self._lock:
            if not _background:
                self.stats["misses"] += 1
            else:
                self.stats["prefetch_misses"] = self.stats.get("prefetch_misses", 0) + 1
            self.stats["bytes_decoded"] += tensor.numel() * tensor.element_size()
            self._insert(name, tensor)
        return tensor

    def prefetch(self, names):
        if self._pool is None:
            return
        with self._lock:
            todo = [n for n in names if self._lookup(n) is None and n not in self._pending]
            self._pending.update(todo)
        for n in todo:
            self._pool.submit(self.get, n, True).add_done_callback(lambda _f, n=n: self._done(n))

    def _done(self, name):
        with self._lock:
            self._pending.discard(name)

    def drain(self):
        if self._pool is None:
            return
        while True:
            with self._lock:
                if not self._pending:
                    return
            time.sleep(0.001)

    def close(self):
        self.drain()
        if self._pool is not None:
            self._pool.shutdown()
        q._close_mmap(self._mv, self._mm, self._fp)


def trace_groups(layers, experts, top_k, steps, skew, seed=0):
    """Per-token activation trace, grouped by pipeline stage (one group per layer)."""
    rng = random.Random(seed)
    weights = [1.0 / (r + 1) ** skew for r in range(experts)]
    groups = []
    for _ in range(steps):
        groups.append(["model.embed_tokens.weight"])
        for layer in range(layers):
            g = [f"model.layers.{layer}.self_attn.{p}.weight" for p in ("q_proj", "k_proj", "v_proj", "o_proj")]
            for e in rng.choices(range(experts), weights=weights, k=top_k):
                g.append(f"model.layers.{layer}.mlp.experts.{e}.gate.weight")
                g.append(f"model.layers.{layer}.mlp.experts.{e}.down.weight")
            groups.append(g)
        groups.append(["lm_head.weight"])
    return groups


def run_trace(cache, groups, originals, prefetch):
    errors = 0
    t0 = time.perf_counter()
    for i, group in enumerate(groups):
        if prefetch and i + 1 < len(groups):
            cache.prefetch(groups[i + 1])
        for name in group:
            if not torch.equal(cache.get(name), originals[name]):
                errors += 1
    cache.drain()
    return errors, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="CI sizes")
    ap.add_argument("--steps", type=int, default=0, help="tokens in the trace")
    cfg = ap.parse_args()

    layers, hidden, vocab, experts, top_k = (4, 64, 256, 4, 2) if cfg.quick else (8, 128, 1024, 8, 2)
    steps = cfg.steps or (8 if cfg.quick else 32)

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "model-00001-of-00001.xnt"
        originals = build_shard(path, layers, hidden, vocab, experts)
        shard_bytes = path.stat().st_size
        resident_bytes = sum(t.numel() * t.element_size() for t in originals.values())
        groups = trace_groups(layers, experts, top_k, steps, skew=1.0)
        requests = sum(len(g) for g in groups)
        layer_bytes = sum(v.numel() * v.element_size() for k, v in originals.items() if ".layers.0." in k)
        expert_bytes = hidden * hidden * 2
        print(f"one stage = {layer_bytes/1e6:.3f} MB, one expert tensor = {expert_bytes/1e3:.1f} KB")
        print(f"shard={shard_bytes/1e6:.2f} MB  resident={resident_bytes/1e6:.2f} MB  "
              f"layers={layers} experts={experts} top_k={top_k} tokens={steps} requests={requests}")

        variants = [
            ("resident (all)  ", dict(slots=layers + 1, expert_slots=layers * experts * 2), False),
            ("lru 1-slot      ", dict(slots=1, expert_slots=0), False),
            ("ring 2          ", dict(slots=2, expert_slots=0), False),
            ("ring 2 + E-half ", dict(slots=2, expert_slots=layers * experts), False),
            ("ring 2 + E-half + prefetch", dict(slots=2, expert_slots=layers * experts), True),
        ]
        for label, kwargs, prefetch in variants:
            cache = DemandChunkCache(path, prefetch=1 if prefetch else 0, **kwargs)
            errs, elapsed = run_trace(cache, groups, originals, prefetch)
            st = cache.stats
            cache.close()
            assert errs == 0, f"{label}: {errs} tensors are not bit-exact"
            assert st["hits"] + st["misses"] == requests, f"{label}: accounting lost requests"
            hit = 100.0 * st["hits"] / requests
            per_tok = st["bytes_decoded"] / steps / 1e6
            pre = f"  (prefetch misses: {st.get('prefetch_misses', 0)})" if prefetch else ""
            print(f"{label:26s}: {elapsed*1e3:7.1f} ms  hit={hit:5.1f}%  "
                  f"decoded={st['bytes_decoded']/1e6:6.2f} MB ({per_tok:5.3f} MB/token)  "
                  f"evictions={st['evictions']:4d}{pre}")

        # isolating the expert tier: LRU hit rate vs capacity on skewed routing
        weights = [1.0 / (r + 1) for r in range(experts)]
        rng = random.Random(0)
        trace = [rng.choices(range(experts), weights=weights, k=top_k) for _ in range(2000)]
        total = sum(len(t) for t in trace)
        for cap in sorted({1, 2, max(1, experts // 2), experts}):
            lru, hits = OrderedDict(), 0
            for touched in trace:
                for e in touched:
                    if e in lru:
                        hits += 1
                        lru.move_to_end(e)
                    else:
                        lru[e] = None
                        if len(lru) > cap:
                            lru.popitem(last=False)
            print(f"expert LRU cap={cap:2d}/{experts}: hit {100.0 * hits / total:5.1f}% over {total} touches")


if __name__ == "__main__":
    main()
