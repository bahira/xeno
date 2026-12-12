# XPv4 optimization pass: what was measured, what was rejected, what is left

Date: 2026-12-12. Machine: Intel Haswell (AVX2/FMA), MinGW gcc, 4 OpenMP threads.

Goal from the request: "100x speedup and 99.9 % reductions". This document records
what is actually reachable, with numbers, instead of assuming it.

## The ceiling is real, and it is data-dependent

Native measurements (`RESULTS_XPV4_NATIVE_MINGW.{md,log}`), Top-8, D=64, all `EXACT`:

| N | data | speedup vs SIMD brute | chunks pruned |
|---|------|---------------------:|--------------:|
| 1M | clustered | 10-15x | 99.90 % |
| 1M | isotropic | 0.88-1.05x | 0.00 % |

- On **structured** data XPv4 already delivers the "99.9 % reduction" (99.90 % of
  chunks pruned) and a 10-15x speedup. The 100x headline is not reached, but the
  pruning target is.
- On **isotropic** data an exact top-k search must touch every vector. The 1M
  scan moves ~256 MB; at ~41 GB/s that is memory-bandwidth bound. **No exact
  algorithm can be 100x faster there** - the only lever is reading fewer bytes,
  i.e. a smaller representation, not a smarter loop.

## Rejected: 8-wide SIMD dot in `xeno_xpv4_eval_chunk`

Idea: process 8 keys per pass (halves query loads, 8 independent FMA chains).

Measured with `benchmarks/bench_eval_chunk.c` (isolated `eval_chunk`, min over
many reps, baseline vs variant interleaved on the same machine):

| variant | min ns / 16-key chunk |
|---------|---------------------:|
| baseline 4-wide | 172 |
| 8-wide | 219 |

**0.78x - a regression.** On Haswell the 8 accumulators plus the 8 key loads spill
the 16 ymm registers. Reverted; the header is unchanged.

## The change that actually has headroom (not yet done)

Isotropic search is bandwidth bound reading FP32 keys (4 bytes/coord). An **INT8
pre-filter with exact FP32 re-rank** would read 4x fewer bytes:

1. store an INT8 copy of the keys (per-row scale),
2. scan INT8 to keep a candidate set whose quantized upper bound beats the
   current k-th score,
3. re-rank only those candidates on the FP32 keys (exact).

This preserves exactness (re-rank is FP32) and cuts bandwidth up to 4x on the
isotropic case - the only place with real room. It is a large, correctness-
sensitive change to the index layout and is not attempted here without a
deliberate go-ahead.

## Bottom line

- Real, already delivered: 99.9 % pruning + 10-15x on structured data.
- Impossible as stated: 100x on isotropic exact search (bandwidth bound).
- Tried and rejected: 8-wide SIMD (measured regression, reverted).
- Next real lever if wanted: INT8 pre-filter + exact re-rank (up to ~4x on the
  isotropic case), a bigger change that needs its own validation pass.
