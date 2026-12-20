# Breakthrough plan - 20 novel experiments (2026-12-20)

Each item names the measured wall it attacks, the hypothesis, the harness and
the falsification criterion. Nothing here repeats an already-falsified idea
(window size, readahead, unit size, LFU without aging, shared pool, index
pooling, tail/prior online, per-head allocation by entropy, Hölder bound,
sensitivity prune). Grounded facts: decode is 25.7x slower under XVM (prefill
8.1x), aging KV policy wins (+12.5 pt at gamma 0.85), B243 pp16 is 0.95x
(ALU-bound per the L3/DRAM law), the index opens 96-100 % on real attention.

## A. XVM fault path (the decode wall)

1. **Transparent huge pages for the window.** `madvise(MADV_HUGEPAGE)` on the
   memfd ring: a 2 MiB fault covers 512 units instead of paying 512 faults.
   Harness: xvm-b243 sweep, paired. Falsified if wall time at window 8 MiB
   does not drop.
2. **userfaultfd instead of SIGSEGV+mprotect.** Signal delivery costs per
   fault; `osfs/linux/test_xeno_uffd.c` already exists. A/B same workload,
   same runner. Falsified if no wall-time gain.
3. **Aging-LFU in the VFS.** The KV lesson applied to XVM: LFU failed without
   decay (52.61 s vs 30.53 s); evict by `fcnt * gamma^(now - last_use)`.
   Falsified if not faster than FIFO at window 8 MiB.
4. **Phase-aware policy.** Detect long sequential runs (prefill) and bypass
   ring bookkeeping; keep aging-LFU for scattered decode accesses. Falsified
   if no split gain on the phase-split bench.
5. **Non-temporal stores via a mapped write path.** Decode the unit straight
   into the mapping (we execute the store) with `vmovntdq`, replacing
   `pwrite`. Upstream measured 1.72x DRAM on exactly this pattern.
6. **Batched eviction.** Evict k units at once instead of one per fault to
   amortize ring operations. Falsified if wall unchanged.
7. **Kernel reclaim as eviction.** `madvise(MADV_PAGEOUT/MADV_COLD)` on the
   cold tail instead of our ring. Falsified if the ring wins.

## B. KV cache (the aging direction that works)

8. **Port aging into the C KV cache** (`xeno_kvcache_*`) and validate against
   the Python harness (gamma 0.85: 0.62/0.82/0.42). Falsified if C != Python
   or slower than spear on the same requests.
9. **Gamma sweep at 4x/8x budgets + output cosine with real v** (CI
   extraction): 0.70/0.80/0.85/0.90. Falsified if the cosine ranking differs
   from the mass ranking or gamma 0.85 is not near-optimal.
10. **Quantized (int8 planes) KV with aging.** Equal bytes -> 4x more slots
    retained: capacity and policy multiply. Falsified if fidelity < aging on
    fp KV at equal bytes.
11. **Chunk-granular pooled KV with aging** at the block level (pool slots
    across a block instead of per token). Falsified if no gain over per-token.

## C. Index / B243 (the ALU-bound side)

12. **vpshufb-based B243 plane unpack.** The Codex's Top7-3Bit decode (4 AVX2
    instructions, no vpsrlvd) is the fast LUT path; pp16 is ALU-bound.
    Falsified if pp16 does not improve in the paired bench.
13. **Fused ternary decode-attention** (decode the ternary stream directly
    into the attention dot; no q8 materialization).
14. **Histogram softmax in the softmax hook** (quantized lattice: <=256
    weighted terms instead of 16k exp).
15. **`lnZ` from the XPv4 binding** - one API change, unblocks causality and
    the certified sensitivity bound.
16. **Sorted exact early-break** (`ub` array stored and sorted per query,
    double precision to avoid float-tie misordering).

## D. Capacity and end-to-end

17. **KV spill on XVM** (two virtual files, weights + KV) with the aging
    policy - the "> RAM" story applied to the real wall of long sessions.
18. **Decode-resident pinning crossover.** If the whole model fits in the
    window, pin it: measure the model size where decode stops faulting.
    Falsified if no crossover below 2x the window.
19. **Per-layer window.** Early layers stream once (prefill-like), late
    layers are re-read every token: give layers different windows.
20. **Wire the aging policy into the llama.cpp KV hook** and measure tg8/pp16
    vs stock, same runner - the only item that turns any of this into an
    end-to-end speedup.
