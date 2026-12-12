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

## INT8 pre-filter + exact FP32 re-rank -- validated prototype (2026-12-12)

`benchmarks/bench_int8_prefilter.c` implements and proves the idea above.

Method: store INT8 keys with a per-row scale; scan INT8 and keep every vector
whose *rigorous* quantized upper bound can still beat the current k-th exact
score; re-rank only those candidates on the FP32 keys (exact). The bound is
`ub_t = (qq.kk)*sq*sk + sq*sk/2*(SAq+SAk_t) + D*sq*sk/4 >= q.k_t`, derived from
`|eq|<=sq/2, |ek|<=sk/2` -- it is a true upper bound, so the top-k is exact.

Exactness test (uniform / clustered / gaussian, gamma 0 and 1, 20 queries each):
**0 mismatch** against brute force.

Streaming benchmark, N=1M, D=64, k=8, gamma=0 (min over 5 runs, AVX2 both sides):

| method | time | bytes read | notes |
|--------|-----:|-----------:|-------|
| brute FP32 (SIMD) | 46 ms | 268 MB | reference |
| INT8 scan + FP32 re-rank | 20 ms | 75 MB | 0.015 % of vectors re-ranked |

- **2.30x faster than the SIMD brute force**, with a **3.56x** smaller key
  footprint. The gap to 3.56x is the per-row horizontal reduction, not bandwidth.
- In the real engine the isotropic case is currently 0.88x (a *loss*); this turns
  it into a 2.3x win, i.e. ~2.6x over today's isotropic path.
- Iteration log: first prototype 1.92x; batching 4 rows to overlap the hsum
  latency cut the scan 48 -> 31 ms. Further gains are now noise-bound.

Not yet integrated into `core/xeno_xpv4.h`: the prototype is proven exact and
faster in isolation. Integration is the next step, and it needs the engine's own
0-miss suite to stay green before it can be trusted.

## Integration into the engine (2026-12-12)

Added additively to `core/xeno_xpv4.h`:

- `xeno_xpv4_build_i8(idx)` builds an **opt-in** INT8 tier (int8 keys + per-row
  scale + sum|k|). Default memory is unchanged until it is called; the tier costs
  `n*d_pad` bytes + `8n` bytes.
- `xeno_xpv4_topk_i8(...)` scans the tier, keeps survivors of the rigorous bound,
  re-ranks them exactly on the FP32 keys, and **falls back to `xeno_xpv4_topk`**
  if the tier was not built. It is OpenMP-parallel (per-thread heaps, merged) -
  pruning by a thread's k-th best is safe, so exactness holds.

Verified:

- **Exactness** (`tests/test_topk_i8.c`): topk vs topk_i8, gamma 0 and 1, mixed
  clustered/uniform, 400 checks -> **0 mismatches**.
- **No regression**: the full `bench_xpv4_cpu` correctness suite still reports
  `ALL CORRECTNESS TESTS PASSED (0 MISSES)` after the header changes.
- **Speed** at N=262144, min over runs: topk(parallel) 5 ms vs topk_i8(parallel)
  3 ms -> ~1.67x, but **noise-dominated** (runs ranged 0.28x-2.33x on this loaded
  machine). The reproducible figure is the isolated 1M prototype: **2.30x**.
- **Speed** at N=1048576 (min over 6 runs): topk 21 ms vs topk_i8 14 ms ->
  **1.50x** (range 1.0-1.5x). Lower than the 2.30x prototype because the engine's
  `topk` already prunes and runs 4 threads well; `topk_i8` still reads 3.56x
  fewer key bytes but adds the per-row bound arithmetic.

Honest reading: the integration is exact and safe (opt-in, no regression), but
its speed advantage at 262K is modest and hard to measure reliably here. The
clear win is on the 1M bandwidth-bound case. It is not a 100x - the isotropic
scan is memory-bound and this only reads ~3.5x fewer bytes.


