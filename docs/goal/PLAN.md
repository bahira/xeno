# Goal: finish what is missing on XENO-2765

Objective (restated): complete the outstanding work from the last session -
the INT8 pre-filter with exact FP32 re-rank (the only change with real
headroom on the bandwidth-bound isotropic case), the full 33-shard
verification of the HF repo (cancelled by a server restart), and keep the
repo ledger coherent. No unproven change is shipped into the exactness-
critical engine; the INT8 idea is proven as a validated prototype first.

## Milestones

1. **M1 - restart shard verification** (quick win): re-run
   `scripts/verify_all_shards.py` for all 33 shards in the background.
   Done = all 33 verify, total tensors == 1466, 0 SHA-256 mismatch.

2. **M2 - INT8 pre-filter prototype** (core work): a self-contained module
   that stores INT8 keys + per-row scale, scans INT8 to a candidate set
   whose quantized upper bound beats the k-th score, and re-ranks those
   candidates exactly on FP32 keys. Done = compiles, runs.

3. **M3 - exactness proof**: on real + synthetic data, the INT8+re-rank
   top-k matches brute-force FP32 top-k exactly (0 mismatch), including
   gamma=0 (IP) and gamma=1 (L2). Done = test passes, 0 mismatch.

4. **M4 - measure the bandwidth win**: streaming benchmark (large working
   set, not L1-resident) comparing bytes touched and time: FP32 full scan
   vs INT8 scan + FP32 re-rank. Done = reported numbers, min over reps.

5. **M5 - document + commit**: findings in `docs/OPT_XPV4_FINDINGS.md`
   (append), keep the prototype + test in the repo, commit to main
   (already approved). Done = pushed.

## Status

- [~] M1 - 33-shard verification: re-running in the background (not finished)
- [x] M2 - INT8 pre-filter prototype: `benchmarks/bench_int8_prefilter.c`
- [x] M3 - exactness: 0 mismatch (uniform/clustered/gaussian, gamma 0 and 1)
- [x] M4 - bandwidth win: 2.30x vs SIMD brute, 3.56x fewer key bytes (1M x 64)
- [x] M5 - documented in `docs/OPT_XPV4_FINDINGS.md`, committed
- [x] M6 - integrated additively into `core/xeno_xpv4.h` (`build_i8` + parallel
      `topk_i8`), exactness 400/400, no regression, committed
- [x] M7 - XPV4 benchmarks + exactness test wired into CMake/ctest, CHANGELOG
      updated, documented 1M figure (1.50x), committed
- [x] M8 - full regression: complete build + all **23/23 ctest tests pass**
      (134 s) after the header changes, committed

Remaining: M1 finishes on its own (network sweep). Integration speed at small N
is noise-dominated; the clear win is the 1M prototype (2.30x).

## Constraints

- Never ship an unproven change into `core/xeno_xpv4.h`. The prototype is
  separate until it is proven exact AND faster.
- This machine is noisy: only isolated/streaming microbenchmarks below ~10 %
  are trustworthy. Min over many reps, interleaved runs.
- No push to `rabdelaal.github.io` without explicit approval (it carries a
  commit of the user's own).
