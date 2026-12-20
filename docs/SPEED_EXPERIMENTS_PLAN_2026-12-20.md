# Speed experiments - protocols for the top 10 (2026-12-20)

Each item: hypothesis, harness (all offline on the real KV already extracted, or
the existing CI workflows), falsification criterion, cost. One item at a time,
numbers with their run ID, negatives kept.

1. Shared cross-head KV pool
   - H: the measured per-head spread (0.176 at 8x, run 50583967906) can be
     reallocated: one pool, eviction by the globally normalized minimum.
   - Harness: `real-kv-validation/test_kv_cache_spear.py`, policy `POOL`.
   - Falsified if: mean cosine does not move past +-0.005 vs hybrid 0.9016.
   - Cost: block-allocator rewrite of the cache (~1 session).

2. XNT-native VFS entry (per-tensor units, no double decode)
   - H: serving each `.xnt` blob as one VFS unit removes the outer `.xeno`
     decode; the `.xnt` path through XVM is already proven bit-exact
     (run 50590911480) but pays two decoders.
   - Harness: `xnt.py` + the `xvm-b243` XNT step; compare wall time of
     .xnt-through-.xeno vs XNT-unit serving.
   - Falsified if: wall time does not improve by > 10 %.
   - Cost: JSON header parse + entry type in libxenofs (~1 session).

3. KV spill served by XVM (two virtual files)
   - H: KV that does not fit in RAM can live in a second container; proven
     that two virtual files work in one process (run 50604242645).
   - Harness: a decode loop that appends KV to a `.xeno`-backed file.
   - Falsified if: KV reads through the VFS cost more than the eviction it
     replaces saves.
   - Cost: decode-loop harness (~1 session).

4. Index compression by softmax pooling, exact recall check
   - H: 4x pooling of the index keys keeps top-k recall where XPv4's bounds
     leave 96-100 % chunks open on real attention.
   - Harness: real KV npz, oracle = exact top-k; measure recall at 4x/8x.
   - Falsified if: recall at 4x < 0.95 on any layer.
   - Cost: one Python script, one CI run.

5. Sensitivity-driven chunk pruning (replace delta_cut)
   - H: a chunk's exact influence on log Z (W, sum w*dE, sum w*dE^2 are already
     accumulated) prunes better than a fixed delta_cut at equal bound.
   - Harness: `xpv4_real_peel.py` (0 missed required).
   - Falsified if: chunks opened do not drop below 96 % with 0 missed.
   - Cost: expose logz_ub in the thermo struct + adaptive loop (~1 session).

6. Tail warm-up in a real decode loop with eviction
   - H: the offline tail gain (+4.5/+5.1) survives online stitching
     (hybrid measured +1.1/+1.2 vs spear).
   - Harness: the KV cache test extended to a multi-step generation loop.
   - Falsified if: online tail <= online spear.
   - Cost: loop harness (~half session).

7. Fused ternary decode-attention
   - H: decoding the ternary stream straight into the attention dot removes
     the q8 activation materialization that caps pp16 at parity.
   - Harness: xeno_b243.c bench + the t3-llamacpp hook.
   - Falsified if: pp16 does not exceed 1.05x of stock.
   - Cost: kernel work (~2 sessions).

8. Batch-aware CPU/GPU dispatch
   - H: the measured T4 crossover (0.50x at batch 1, 4.12x at 16, 20.09x at
     128) makes routing by batch size a real gain with no new kernel.
   - Harness: the T4 notebook path; compare tok/s with the dispatch.
   - Falsified if: end-to-end tok/s does not improve at batch >= 16.
   - Cost: one scheduler change (~half session), GPU runner needed.

9. Phase split of the XVM overhead (wired now, run in flight)
   - H: the fault cost is dominated by one phase (prefill scans vs decode).
   - Harness: `llama-bench pp16/tg8` under XVM at 8/64 MiB + eager, in the
     `xvm-b243` sweep step.
   - Falsified if: pp16 and tg8 show the same slowdown (then no phase-specific
     tuning can help).

10. AVX-VNNI in the B243 hook
   - H: the VNNI kernel wins the paired bench (run in flight, bench.yml job
     `avxvnni`).
   - Falsified if: VNNI Mw/s <= AVX2 on the same runner - then it stays a bench
     negative like the AVX-512 zext kernel.
   - Cost: hook wiring only after a positive bench.

Order of execution: 9 and 10 are running; then 4, 6 (harness already exists),
then 5, 2, 3, 1, 7, 8.

## Third wave, mined from the second paper batch (2026-12-20)

A. Non-temporal stores in the VFS fault path (XENOTRUEPAPER 4.3): cached stores
   pay Read-For-Ownership ((2+alpha)N vs (1+alpha)N); vmovntdq measured 1.72x
   DRAM speedup (13.72 -> 23.61 GB/s at 128 MiB). Our fault handler decodes a
   unit then writes it into the memfd - exactly that pattern. Harness: the
   xvm-b243 sweep with a non-temporal write variant behind XENO_OS_NT=1, paired
   on one runner. Falsified if the wall time at window 8 MiB does not improve.

B. Histogram softmax (GIGA-1B): when scores live on a quantized lattice,
   accumulate a byte histogram and replace 16k exp() by <=256 weighted terms
   hist[c]*exp(dE). Applies to our O2 inner loop on the B243 q8 activations.
   Falsified if lnZ / E[V] differ or it is not faster in the paired bench.

C. Per-head KV allocation (TOP10 E9): int8 spends 512 bits where 344.8 reach
   the same distortion (67.4%), int4 256 vs 86.1 (33.6%), effective rank 20.6
   of 64. Combine with our winning aging policy: per-head budgets, not one
   KEEP for all heads. The R(D) curve is the allocation oracle.

D. Return lnZ from the XPv4 binding (TOP10 E1): without it the kernel cannot
   be made causal; the same API change also feeds the certified sensitivity
   bound (item 5 earlier). One change, two experiments unlocked.

E. Exact early-break with sorted bounds (transfer-tensor): sort surviving
   chunk bounds, break when the rest cannot beat mbest - 32; sort in double to
   avoid float-tie misordering. Small, exactness-preserving.
