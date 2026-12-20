# Weak-weight detection and adjoint boosting across small models - plan (2026-12-20)

Status: plan only. Nothing below is measured yet except the items marked
(verified) - each phase names its falsification criterion up front, so a
negative result closes the idea instead of being re-litigated.

## The idea, mapped to things that are real

"Plato's key" is a result we already track: an orthogonal Procrustes rotation
plus one global scalar, fit on <5000 shared facts, aligns two frozen models'
hidden states (Hazy Research, Nov 2026; 41 % median 1-hop transfer). Our XPv4
paper pairs it with the adjoint identity: rotate only the query, the frozen
index is untouched (verified implementation: `xpv4_plato_search_mmap`,
`xeno_py/kv_bridge.py::adjoint_query`).

In optimization terms the two "keys" are the two sides of one bracket:

- forward map (JVP): what a weight perturbation does to the output;
- pullback / adjoint (VJP): what the loss wants from that output;
- their pairing <JVP dtheta, VJP> is the first-order predicted loss change.

That bracket is exactly what `experiments/fast_slots` already validated with
patched forwards (a one-backward ranking of head slots, verified against
measured single-slot drops). "Boosting weak weights" = rank parameter groups
by adjoint sensitivity, keep the groups that are high-leverage but small in
magnitude, update only those on a calibration set, and re-measure. The
"cyborg" part is the closed loop with a stopping rule, not a magic step.

## What is already verified and gets reused

- `tools/deadweight_scan.py`: exact-zero/dead-neuron/head/rank scan with a
  self-tested exact prune (CI run 50650895233: cos 1.000000000).
- `fast_slots`: one-backward slot ranking, Spearman-checked against patched
  forwards.
- Aging KV policy (gamma 0.85, +12.5 pt retained mass vs spear) for the
  long-context phase at fixed budget.
- XVM lazy window (+ THP knob), `.xnt` containers, B243 ternary codec.
- XPv4 index + Plato adjoint query for the cross-model anchor selection.
- Falsified, so NOT reused: Hoelder bound on real KV, shared KV pool, LFU
  without aging, per-head entropy allocation, index pooling, tail/prior
  online policies, block-uniform dead pruning (nothing is block-uniform).

## The tool: `tools/weakweight_boost.py`

Architecture-agnostic (state-dict patterns, like deadweight_scan), CPU
float32, one file, four subcommands:

1. `scan` - per parameter group (MLP neuron, attention head, expert, row of
   any 2D tensor): magnitude, activation energy on calibration text, VJP
   gradient norm (one backward), Fisher diagonal, and the first-order score
   `|g . theta|`. Output: ranked JSON.
2. `boost` - subspace update `theta <- theta - eta * Pi_k(g)` where `Pi_k`
   keeps the top-k groups by score; controls: random-k subspace with the
   same step count and the same eta, 3 seeds. Output: CE on held-out text,
   task metrics, per-round history (detect -> update -> re-detect until no
   group improves or the budget caps).
3. `plato` - fit the Procrustes map between two models on anchor hidden
   states, then restrict the boost calibration to facts both models represent
   (cross-model anchors). This is the only place the Plato machinery enters
   the boost; it selects *where* to measure, it does not edit weights.
4. `bench` - forward ms median (prefill/decode shapes), GGUF tg/pp via
   llama.cpp, XVM load time single vs multi instance.

## Phases and falsification

- **P0 - detector honesty.** Spearman between the `scan` ranking and measured
  single-group ablation dCE, on one model, 20 groups. Falsified if < 0.5:
  then the ranking is noise and boosting must not proceed.
- **P1 - boost on one model** (Qwen3-0.6B or LFM2.5-350M). Boost must beat
  the random-subspace control by more than 3-seed noise on held-out CE.
  Falsified otherwise; report both.
- **P2 - the matrix.** Same harness on every model below; the claim is only
  ever per model, never "small models improve".
- **P3 - speed.** XVM single vs multi instance load, tg/pp before vs after
  surgery. Surgery that wins quality but loses > 5 % speed must say so.
- **P4 - long context.** Aging KV at fixed budget on a 32K-context model
  (LFM2.5) vs the default policy: CE at increasing distance. Falsified if no
  gain beyond noise.

## Model matrix (CI, CPU)

Tier A (< 1B, cheapest to run first): LFM2.5-230M, LFM2.5-350M, Qwen3-0.6B,
Qwen3.5-0.5B (id must resolve on the Hub), LFM2-350M (already in CI),
Gemma-3-270m, Llama-3.2-1B.
Tier B (1-2B): LFM2.5-1.2B, LFM3-1.7B (already downloaded in frontier8 CI),
Qwen3.5-1.7B, Phi-4-mini.
Tier C: skipped in CI (does not fit the CPU budget).

Constraints to handle per model: architecture support in the CI transformers
version (skip with an explicit line if unsupported), HF_TOKEN for gated
repos, and fp32 RAM (1.7B fp32 ~ 7 GB - the runner has it, frontier8 proves
the download path works).

## XVM and "running it fast"

Concretely: every job loads weights through XVM (lazy window over the
weights file or `.xnt`), and the matrix runs as parallel jobs - one XVM
instance per model process. On <= 1.7B models that fit in RAM, XVM's honest
benefit is load time and shared page cache, not inference magic; the speed
numbers that count are llama.cpp tg/pp on the GGUF, measured before vs after
surgery. The THP knob exists but was falsified at 8 MiB window (17.17 vs
17.02 s), so nothing is expected from it here.

## What I expect, honestly

- P0 and the exact-prune side: high confidence, the machinery is self-tested.
- P1 boost: plausible but easy to lose to the random control - pretrained
  weights are already near a local minimum, and a few gradient steps on the
  top-1 % subspace mostly re-learn the calibration text. The value is the
  measured answer, positive or negative.
- Plato-restricted anchors: the most speculative part. Plato's Key transfers
  hidden states for recall between *frozen* models; using it to pick where to
  boost is one step beyond what was shown, and the paper's own limits
  (blog post, base models, one-hop recall) apply.
- P4 aging KV: the best-supported bet, already +12.5 pt on mass at gamma 0.85.

## Suggested order

P0 on LFM2.5-350M -> P1 on the same model -> P0/P1 on Qwen3.5-0.5B ->
P4 (best-supported) -> P2 matrix -> P3 speed. One CI run per cell, each
documented with its run id.
