# Repo synergies - tested and candidates (2026-12-20)

One-page map of what each sibling repo offers the others, with the status of
each item: tested today, or a candidate for a dedicated session.

## Tested today

**omega-inference `certified_topk` -> XPv4 index (FALSIFIED on box bounds).**
The certificate closes a chunk once k chunks are PROVEN above it by lower
bounds, instead of comparing an upper bound with the exact k-th score.
`real-kv-validation/certificate_topk.py`, same KV as the other index
experiments (chunk 16, k = 32 exact top-k):

    kv_layer0.npz:  certificate closed   0.00%  ub-rule opened  87.50%  missed 0.00
    kv_layer12.npz: certificate closed   0.00%  ub-rule opened  99.18%  missed 0.00
    kv_layer23.npz: certificate closed   0.00%  ub-rule opened  96.47%  missed 0.00

Sound (never misses a top-k chunk) but closes nothing: interval lower
bounds are as loose as the upper ones, so no chunk is ever proven above k
rivals. The certificate only pays off with tighter lower bounds - same wall
as every other pruning idea on real KV.

## Candidates (not started, each needs its own measured session)

1. **xeno-lang -> the KV scan kernels.** XL compiles one source to scalar or
   AVX2+FMA and already has softmax/rmsnorm/dot/gemv among its 50 benchmark
   kernels. The natural target is our page-bound loop (sum_d max(Q_d L_d,
   Q_d U_d) per page) and the aging-KV update: write them in XL, compare the
   generated AVX2 against the hand-written C on the same inputs (exactness
   first, then time). Falsified if XL is not within noise of the C kernel.
2. **xeno-lang -> B243 unpack.** Only if the XL backend emits vpshufb-class
   intrinsics; the AVX2 5-lane unpack is the ALU-bound path in prefill.
3. **omega-inference `envelope_sample` -> llama.cpp sampling.** Adaptive
   categorical sampling with envelopes: correctness is checkable against the
   exact distribution on a small vocabulary; speed only matters at large
   vocab. Low expected payoff, cheap to test.
4. **omega-inference `acquire`/early stopping -> multi-policy KV
   ensembles.** Bounded early stopping when several KV policies (aging,
   spear, ...) run together and only the best is kept. Needs the ensemble
   harness first.
5. **omega-inference `dyadic` -> the arithmetic tensor geometry bound.**
   Both live on dyadic grids and exact integer errors; the preprint's rank
   bound under a 2^q-divisible error is the kind of statement the dyadic
   module can check on small cases exactly. Speculative.

## Deliberately not pursued

- Nothing here is wired into a product path; the only tested synergy is a
  negative result, recorded so it is not re-litigated.

## Second pass: other repos checked against real KV (same day)

**xeno-kv feature 07 (`expnorm` policy) -> FALSIFIED on real KV.**
`real-kv-validation/probe_cheap_stats.py` (raw stdout:
`real-kv-validation/probe_cheap_stats.txt`, 100.4 s local, numpy on the
extracted kv_layer{0,12,23}.npz, same causal prefix/future protocol as
`bench_spear_kv_evict.py`: first 1024 tokens build scores, last 1024 queries
score retained attention mass). Policies from K alone, no attention history:
`knorm` (mean L2 norm), `kabsmax`, `expnorm` (max BF16 exponent of K, the
xeno-kv feature 07 score), `expnorm_win` (expnorm + the same sink/recent
protection as spear).

    mean retained mass % over 3 layers     keep=128 (8x)   keep=256 (4x)
    oracle                                     57.0             72.4
    tail (4.5*S + A_tail + R)                  55.0             70.9
    spear (4.5*S + A + R)                      46.3             59.7
    decay85 (4.5*S + A_dec)                    39.2             51.4
    knorm                                      14.8             25.0
    kabsmax                                    11.7             19.2
    expnorm                                     7.7             15.3
    expnorm_win                                11.2             18.9

    expnorm - spear: -38.5 / -44.3 pts; expnorm_win - tail: -43.8 / -52.0.

A statistic computable from K alone loses 30-44 pts to the attention-based
policies, and the expnorm score that xeno-kv reports 10/10 on its injected
anchors is the worst of the set (the feature's own header says it is not
built by that repo's CI and not tested on real attention). Any eviction
policy worth wiring still needs attention statistics (spear/tail/aging).

**xeno-selfspec (TriStream T0 draft, exact verify) -> no end-to-end speedup
in the repo's own measurement.** 18.38 ms/tok (T0 draft, 0.48x) and
18.26 ms/tok (T0+T1, 0.49x) vs 8.91 ms/tok raw BF16; exact v7 alone is
7.03 ms/tok (1.27x) (xeno-repos/xeno-selfspec README, Linux 8-core run,
not re-run here). Draft T0 agreement 68.8% in their small classifier is not
enough to pay for the exact verification pass. Recorded, not pursued.

**experiments J-10 histogram softmax** (exact to 3.55e-15, 0.46x brute time
at N=2^21, 906k terms) is the same idea as SPEED_BREAKTHROUGH_PLAN item #14;
it is validated on synthetic RQ vectors, not yet in a softmax hook on the
decode path. Kept as candidate, no measurement yet.
