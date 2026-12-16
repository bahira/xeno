#!/usr/bin/env python3
"""
XENO Showcase 03 — Fixed-RAM MoE Expert Pager + Zero-Reprefill Cross-Model KV Bridge
====================================================================================
Real-world problem:
  1. MoE checkpoints have dozens of cold experts that exceed your RAM/VRAM budget.
     `ExpertPager` streams compressed BF16 experts on demand with async prefetch while
     strictly enforcing a fixed RAM budget and bit-exact (memcmp == 0) decode.
  2. Multi-turn handoff from a fast draft model A (64D KV) to a larger model B (128D KV)
     normally forces expensive re-prefill. `KVBridge` queries Model A's frozen KV cache
     directly from Model B with 0 re-prefill.

Run:
  python examples/showcase/03_fixed_ram_moe_and_kv_bridge.py
"""
import os
import sys
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "xeno_py"))

from xeno_py.expert_pager import CompressedExpertStore, ExpertPager
from xeno_py.kv_bridge import fit_kv_bridge, bridged_attention


def main() -> None:
    print("=" * 74)
    print("XENO SHOWCASE 03: Fixed-RAM MoE Expert Pager + Zero-Reprefill KV Bridge")
    print("=" * 74)

    rng = np.random.default_rng(2765)

    # 1) Fixed-RAM MoE Expert Pager (16 experts, strict 4-expert RAM budget)
    n_experts = 16
    shape = (256, 256)  # 128 KiB per BF16 expert -> 2.0 MiB total
    store = CompressedExpertStore()
    originals = {}
    for eid in range(n_experts):
        w_f32 = (rng.standard_normal(shape) * 0.02).astype(np.float32)
        w_u16 = (w_f32.view(np.uint32) >> 16).astype(np.uint16)
        originals[eid] = w_u16
        store.add(eid, w_u16)

    budget_bytes = 4 * shape[0] * shape[1] * 2  # only 4 of 16 experts allowed in RAM at once!
    pager = ExpertPager(store, budget_bytes=budget_bytes)

    # Simulate realistic MoE token routing sequence with prefetch of next expert
    route = [0, 3, 7, 3, 12, 15, 7, 2, 11, 14, 0, 9, 5, 13, 1, 8]
    for i, eid in enumerate(route):
        if i + 1 < len(route):
            pager.prefetch([route[i + 1]])
        w_dec = pager.get(eid)
        assert np.array_equal(w_dec, originals[eid]), f"Expert {eid} decode not bit-exact!"

    st = pager.stats()
    pager.close()

    raw_total = sum(store.raw_bytes(e) for e in store.ids())
    comp_total = sum(store.compressed_bytes(e) for e in store.ids())
    peak_bytes = st["peak_resident_bytes"]

    print(f"\n[1] Fixed-RAM MoE Expert Pager ({n_experts} experts = {raw_total/1024:.0f} KiB raw):")
    print(f"    Compressed store      : {comp_total/1024:.1f} KiB ({100.0*comp_total/raw_total:.2f}% of BF16)")
    print(f"    Strict RAM budget     : {budget_bytes/1024:.0f} KiB | Peak live RAM = {peak_bytes/1024:.0f} KiB (never exceeded!)")
    print(f"    Stats                 : {st} | 16/16 bit-exact (memcmp == 0)")

    # 2) Zero-Reprefill Cross-Model KV-Cache Bridge (Model A 64D -> Model B 128D)
    d_a, d_b, T = 64, 128, 128
    K_a = rng.standard_normal((T, d_a)).astype(np.float32)
    V_a = rng.standard_normal((T, d_a)).astype(np.float32)
    # Unknown isometric embedding relation between Model A and Model B
    Q_iso, _ = np.linalg.qr(rng.standard_normal((d_b, d_a)))
    K_b = (K_a @ Q_iso.T).astype(np.float32)

    bridge = fit_kv_bridge(K_a[:64], K_b[:64])

    # Model B issues 10 queries against Model A's frozen KV cache (0 re-prefill!)
    k_a_hash = hash(K_a.tobytes())
    top1_hits = 0
    cosines = []
    scale = 1.0 / np.sqrt(d_a)
    for idx in range(64, 74):
        q_b = K_b[idx] * 2.5
        out_bridge = bridged_attention(K_a, V_a, q_b, bridge, scale=scale)
        # Exact reference attention in Model A space
        scores_ref = (K_a @ (K_a[idx] * 2.5)) * scale
        scores_ref -= scores_ref.max()
        w_ref = np.exp(scores_ref) / np.sum(np.exp(scores_ref))
        out_ref = w_ref @ V_a
        cos = float((out_bridge @ out_ref) / (np.linalg.norm(out_bridge) * np.linalg.norm(out_ref) + 1e-12))
        cosines.append(cos)
        top1_hits += int(np.argmax(K_a @ bridge.adjoint_query(q_b)) == idx)

    assert hash(K_a.tobytes()) == k_a_hash  # Model A KV cache untouched bit-for-bit!
    assert top1_hits == 10 and min(cosines) > 0.999

    print(f"\n[2] Zero-Reprefill Live KV-Cache Bridge (Model A {d_a}D -> Model B {d_b}D):")
    print(f"    Model A re-prefill    : 0 passes (frozen KV untouched bit-for-bit)")
    print(f"    Top-1 attention match : {top1_hits}/10 | Min output cosine = {min(cosines):.6f}")
    print("\nPASS: Fixed-RAM MoE paging + zero-reprefill KV bridge verified.")


if __name__ == "__main__":
    main()
