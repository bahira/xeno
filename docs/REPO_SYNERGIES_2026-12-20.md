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
