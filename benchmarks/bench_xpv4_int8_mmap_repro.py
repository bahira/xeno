#!/usr/bin/env python3
"""Reproducible CPU proof harness for XPv4 INT8 pre-filter, XPv4Mmap, and attach_xnt_model.

Runs offline with deterministic seeds and prints exact verified metrics + 0-miss checks.
Usage:
    python benchmarks/bench_xpv4_int8_mmap_repro.py
"""
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "xeno_py"))

import qwen4_xnt as q  # noqa: E402
from xeno_py import VectorDB, XPv4Index, XPv4Mmap, xeno_inf as xi  # noqa: E402


def _bf16(shape, seed=0, scale=0.02):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(shape, dtype=np.float32) * scale
    u = x.view(np.uint32)
    raw = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    return torch.from_numpy(raw.view(np.int16)).view(torch.bfloat16).reshape(shape)


def _oracle_topk(keys, qvec, k, gamma=0):
    dots = keys.astype(np.float64) @ qvec.astype(np.float64)
    if gamma == 1:
        scores = dots - 0.5 * np.sum(keys.astype(np.float64) ** 2, axis=1)
    else:
        scores = dots
    idx = np.argsort(-scores, kind="stable")[:k].astype(np.uint32)
    return idx, scores[idx].astype(np.float32)


def _bench_ms(fn, reps=7):
    times = []
    out = None
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        times.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(times)), float(min(times)), out


def run_xpv4_clustered_vs_diffuse():
    print("\n[1] XPv4Index auto INT8 pre-filter (N=262,144, D=64, k=8)")
    n, d, k = 262144, 64, 8
    rng = np.random.default_rng(20261215)

    # 1a. Clustered data -> stays on 2-tier Super-Page+Chunk tree
    centers = rng.standard_normal((256, d)).astype(np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    assign = np.repeat(np.arange(256), n // 256)
    ckeys = np.ascontiguousarray(centers[assign] + rng.standard_normal((n, d)).astype(np.float32) * 0.04)
    cq = np.ascontiguousarray(centers[19] + rng.standard_normal(d).astype(np.float32) * 0.01)
    cref_i, _ = _oracle_topk(ckeys, cq, k, gamma=0)

    np_med, _, _ = _bench_ms(lambda: _oracle_topk(ckeys, cq, k, gamma=0), reps=5)
    with XPv4Index(ckeys, prefilter="auto") as cidx:
        cidx.topk(cq, k=k, score_scale=1.0)  # warmup / check auto
        assert not cidx.has_i8, "Clustered index unexpectedly allocated INT8 tier"
        xp_med, xp_min, (gi, gs, st) = _bench_ms(
            lambda: cidx.topk(cq, k=k, score_scale=1.0, return_stats=True), reps=7
        )
        assert set(gi.tolist()) == set(cref_i.tolist()), "Clustered top-k miss!"
    print(
        f"  Clustered: NumPy={np_med:.2f} ms | XPv4-auto(2-tier)={xp_med:.3f} ms (min {xp_min:.3f} ms) "
        f"| speedup={np_med / xp_med:.2f}x | pruned={st['prune_ratio']*100:.2f}% | has_i8={cidx.has_i8 if not cidx.closed else False} | misses=0"
    )

    # 1b. Diffuse/uniform data -> lazy promotion to INT8 pre-filter
    dkeys = rng.uniform(-1.0, 1.0, size=(n, d)).astype(np.float32)
    dq = rng.uniform(-1.0, 1.0, size=d).astype(np.float32)
    dref_i, _ = _oracle_topk(dkeys, dq, k, gamma=0)

    with XPv4Index(dkeys, prefilter="off") as idx_off:
        off_med, off_min, (oi, _, ost) = _bench_ms(
            lambda: idx_off.topk(dq, k=k, score_scale=1.0, return_stats=True), reps=5
        )
        assert set(oi.tolist()) == set(dref_i.tolist())

    with XPv4Index(dkeys, prefilter="auto") as idx_auto:
        i1, _, st1 = idx_auto.topk(dq, k=k, score_scale=1.0, return_stats=True)
        assert set(i1.tolist()) == set(dref_i.tolist())
        assert idx_auto.has_i8, "Diffuse index should lazily promote to INT8"
        i8_med, i8_min, (i2, _, st2) = _bench_ms(
            lambda: idx_auto.topk(dq, k=k, score_scale=1.0, return_stats=True), reps=5
        )
        assert set(i2.tolist()) == set(dref_i.tolist())
        assert st2["pages_opened"] == 0
    print(
        f"  Diffuse  : 2-tier(off)={off_med:.2f} ms (eval={ost['vecs_evaluated']}/{n}) | "
        f"INT8-prefilter={i8_med:.2f} ms (min {i8_min:.2f} ms, reranked={st2['vecs_evaluated']}/{n}) | "
        f"speedup={off_med / i8_med:.2f}x | misses=0"
    )


def run_xpv4_mmap_repro():
    print("\n[2] Out-of-Core XPv4Mmap (N=262,144, D=64, persisted INT8)")
    n, d, k = 262144, 64, 8
    rng = np.random.default_rng(20261216)
    centers = rng.standard_normal((256, d)).astype(np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    assign = np.repeat(np.arange(256), n // 256)
    keys = np.ascontiguousarray(centers[assign] + rng.standard_normal((n, d)).astype(np.float32) * 0.04)
    qvec = np.ascontiguousarray(centers[42] + rng.standard_normal(d).astype(np.float32) * 0.01)
    ref_i, _ = _oracle_topk(keys, qvec, k, gamma=1)

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "repro_256k.xpv4"
        with XPv4Index(keys, prefilter="i8") as idx:
            idx.save(p)
        with XPv4Mmap(p, prefilter="auto") as mm:
            mm.topk(qvec, k=k, gamma=1, score_scale=1.0)
            mm_med, mm_min, (mi, _, mst) = _bench_ms(
                lambda: mm.topk(qvec, k=k, gamma=1, score_scale=1.0, return_stats=True), reps=7
            )
            assert set(mi.tolist()) == set(ref_i.tolist())
            i8_med, _, (mi8, _, mst_i8) = _bench_ms(
                lambda: mm.topk_i8(qvec, k=k, gamma=1, score_scale=1.0, return_stats=True), reps=5
            )
            assert set(mi8.tolist()) == set(ref_i.tolist())
            disk_mib = mm.file_size / (1024 * 1024)
            ram_kib = mm.ram_header_bytes / 1024
            ratio = mm.file_size / mm.ram_header_bytes
            pg_untouched = 100.0 * (1.0 - mst["pages_opened"] / mst["pages_total"])
    print(
        f"  Disk={disk_mib:.2f} MiB | RAM-SuperPage={ram_kib:.1f} KiB ({ratio:.1f}x smaller) | "
        f"warm 2-tier={mm_med:.3f} ms (min {mm_min:.3f} ms, pages_untouched={pg_untouched:.2f}%) | "
        f"mapped-INT8={i8_med:.2f} ms (reranked={mst_i8['vecs_evaluated']}/{n}) | misses=0"
    )


def run_multishard_xnt_streaming():
    print("\n[3] Multi-shard attach_xnt_model + MoE hot_modules (bit-exact Mode 0x07)")
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        tensors_s1 = {
            "embed.weight": _bf16((512, 1024), seed=1),
            "layers.0.attn_q.weight": _bf16((1024, 1024), seed=2),
            "layers.0.moe.experts.0.weight": _bf16((1024, 1024), seed=3),  # hot
            "layers.0.moe.experts.1.weight": _bf16((1024, 1024), seed=4),  # cold
        }
        tensors_s2 = {
            "layers.1.attn_q.weight": _bf16((1024, 1024), seed=5),
            "layers.1.moe.experts.2.weight": _bf16((1024, 1024), seed=6),  # cold
            "lm_head.weight": _bf16((512, 1024), seed=7),
        }
        for idx, ts in enumerate((tensors_s1, tensors_s2), 1):
            w = q.XntShardWriter(d / f"model-{idx:05d}-of-00002.safetensors.xnt", shard=f"s{idx}")
            for name, t in ts.items():
                w.add_bf16(name, t)
            w.close()

        class ToyMoE(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = torch.nn.Embedding(512, 1024, dtype=torch.bfloat16)
                self.layers = torch.nn.ModuleList([torch.nn.Module(), torch.nn.Module()])
                self.layers[0].attn_q = torch.nn.Linear(1024, 1024, bias=False, dtype=torch.bfloat16)
                self.layers[0].moe = torch.nn.Module()
                self.layers[0].moe.experts = torch.nn.ModuleList([
                    torch.nn.Linear(1024, 1024, bias=False, dtype=torch.bfloat16),
                    torch.nn.Linear(1024, 1024, bias=False, dtype=torch.bfloat16),
                ])
                self.layers[1].attn_q = torch.nn.Linear(1024, 1024, bias=False, dtype=torch.bfloat16)
                self.layers[1].moe = torch.nn.Module()
                self.layers[1].moe.experts = torch.nn.ModuleList([
                    torch.nn.Linear(1024, 1024, bias=False, dtype=torch.bfloat16),
                    torch.nn.Linear(1024, 1024, bias=False, dtype=torch.bfloat16),
                    torch.nn.Linear(1024, 1024, bias=False, dtype=torch.bfloat16),
                ])
                self.lm_head = torch.nn.Linear(1024, 512, bias=False, dtype=torch.bfloat16)

        m = ToyMoE().eval()
        stats = q.attach_xnt_model(
            m, d, min_features=512, hot_modules=("experts.0",),
            verify=True, exact_check=True, row_chunk=256,
        )
        assert type(m.layers[0].moe.experts[0]) is torch.nn.Linear
        assert type(m.layers[0].moe.experts[1]) is xi.XenoInfLinear
        assert type(m.layers[1].moe.experts[2]) is xi.XenoInfLinear
        ratio = 100.0 * stats["packed_linear_bytes"] / stats["raw_linear_bytes"]
        with torch.inference_mode():
            x = torch.randn(4, 1024, dtype=torch.bfloat16)
            got = m.layers[0].moe.experts[1](x)
            want = torch.nn.functional.linear(x, tensors_s1["layers.0.moe.experts.1.weight"])
            max_err = float((got.float() - want.float()).abs().max())
        assert max_err < 1e-2
    print(
        f"  shards={stats['shards']} | packed_layers={stats['packed_layers']} | "
        f"linear_ram={stats['raw_linear_bytes']/1e6:.2f} MB -> {stats['packed_linear_bytes']/1e6:.2f} MB ({ratio:.2f}%) | "
        f"exact_check=PASS | forward_max_err={max_err:.2e}"
    )


def main():
    print("XENO Reproducible Proof Suite — XPv4 INT8 / XPv4Mmap / Multi-Shard XNT")
    run_xpv4_clustered_vs_diffuse()
    run_xpv4_mmap_repro()
    run_multishard_xnt_streaming()
    print("\nALL REPRO CHECKS PASSED (0 misses, SHA-256 + memcmp == 0 verified)")


if __name__ == "__main__":
    main()
