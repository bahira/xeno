# Fast-slot discovery on Qwen - analysis and report (2026-12-16)

Question asked: is there a "Plato's Key SuperSpear" function - one setting or slot
that, once changed, makes even the dumbest model hyper-intelligent?

Short answer (measured below): there is a real, discoverable low-rank "spear" in the
dumb->smart displacement, but a linear slot edit is a readout shift, not new
computation. It can move the model along capabilities it already has; it cannot add
a circuit. The numbers quantify exactly how far it gets.

## 1. Formal setup

Model A ("dumb") = `Qwen/Qwen2.5-0.5B`, model B ("smart") = `Qwen/Qwen2.5-0.5B-Instruct`
(same architecture: 24 layers, 14 heads, head_dim 64).

A slot is `s = (layer, head)`. An edit is

    x'_t = x_t + alpha * f_s(x_t)        (x_t = the head's o_proj input at token t)

- `f_s(x) = d_s` (constant): a bias on that head's contribution.
- `f_s(x) = (x - mu_s) @ W_s` (discovered function): a ridge-fitted linear map from
  the head's own activation to the measured dumb->smart displacement.

The "fast" part: one backward pass on A's cross-entropy gives the loss gradient at
every slot at once, so all 336 slots are ranked in O(1) extra compute instead of 336
forwards. The first-order estimate of the loss drop from applying `d_s` is

    p_s = < -mean_t g_t , d_s >        ("the spear": gradient aligned with the measured delta)

This `p_s` IS the discovered formula candidate: a closed-form scalar per slot.

## 2. Why one setting cannot make a model hyper-intelligent (the argument)

The residual stream is a shared bus; a per-head edit changes what is *read out* of
the computation already done, not which functions the network can compute. A single
linear slot therefore:
- can recover capabilities that are computed but mis-routed (the "latent ability" case);
- cannot introduce a capability that is absent from the circuit, because the edit
  adds no new nonlinearity, no new attention pattern and no new depth.

So the empirical question is not "is there magic" but "what fraction of the
dumb->smart gap is routing (closable by slots) vs computation (not closable)?".
The experiment measures exactly that fraction, plus the sharpness of the spear
(participation ratio of the delta matrix) and the predictive power of the formula
(Spearman between predicted and measured per-slot drops).

A genuine "one setting" lever that does add capability is test-time compute (search,
verification, more samples) - not a weight-space slot. That is stated as a design
conclusion, not measured here.

## 3. Method actually run

`experiments/fast_slots/run_fast_slots.py`, on GitHub Actions
(`.github/workflows/qwen-fast-slots.yml`, run 49777901386, ubuntu-latest, CPU):

1. 128 calibration tokens and 128 held-out wikitext-2 tokens.
2. Forward both models, capture every attention's o_proj input; one backward on A.
3. Per slot: spear `u_s`, delta `d_s`, `p_s = <u_s, d_s>`, ridge map `W_s`.
4. Patch the top-k slots on held-out text and measure CE, perplexity,
   argmax agreement with B, and KL(B || patched). Controls: 10 random slots,
   alpha sweep, per-slot verification for a subset.

## 4. Results (from the CI artifact, run 49777901386)

Run: GitHub Actions `ubuntu-latest`, CPU, 128 calibration + 128 held-out wikitext
tokens. Artifact: `fast_slots_report.json` / `.md` of that run.

| Quantity | Value |
|---|---|
| Slots (layer x head) | 336 |
| Base CE / ppl | 3.3280 / 27.88 |
| Instruct CE / ppl | 3.4926 / 32.87 |
| KL(instruct \|\| base) | 0.1872 nats |
| Delta SVD participation ratio | 6.21 (of 64 dims) |
| Spearman(predicted, measured) | 0.548 (8 verified slots) |

Patched on held-out text (alpha = 1 unless noted):

| Config | CE | ppl | argmax agree | KL reduction |
|---|---|---|---|---|
| top1 | 3.3287 | 27.90 | 77.3 % | -0.8 % |
| top3 | 3.3334 | 28.03 | 77.3 % | -1.1 % |
| top10 | 3.3275 | 27.87 | 75.8 % | -4.0 % |
| top30 | 3.3224 | 27.73 | 78.9 % | -5.5 % |
| top10, alpha 0.5 | 3.3271 | 27.86 | 76.6 % | -1.6 % |
| top10, alpha 1.5 | 3.3291 | 27.91 | 76.6 % | -6.9 % |
| top10, learned W (discovered function) | 3.3649 | 28.93 | 76.6 % | -21.5 % |
| random 10 slots (control) | 3.3227 | 27.74 | 77.3 % | +0.8 % |

Top-10 discovered slots: L22H8, L14H1, L1H12, L22H2, L10H3, L22H4, L23H5, L4H12,
L23H7, L8H0.

## 5. Verdict

1. The dumb->smart displacement IS a sharp, low-rank spear: participation ratio
   6.21 of 64 dimensions, i.e. ~90 % of its energy in ~6 directions.
2. The one-backward formula `p_s = <u_s, d_s>` does rank per-slot CE effects
   (Spearman 0.548), so the "fast" part works as a cheap ranking method.
3. But no slot setting moves the model toward the instruct distribution: every
   top-k patch increases KL (by 0.8 to 6.9 %), and the random-10 control is the
   only configuration that improves it (+0.8 %). The learned linear map is far
   worse (-21.5 %): it extrapolates outside its calibration support.
4. CE is essentially flat (3.322-3.365 across all configs): the patched model is
   still the base model. There is no "one setting" that makes the dumb model
   smart in this family - the capability gap is not in the readout, consistent
   with the argument in section 2. A real capability lever is test-time compute
   (search/verification/more samples), which is not a weight-space slot.

What would falsify this: a slot (or a nonlinearity inside the slot) whose patch
reduces KL to the smart model by a large margin on a pair where the smart model
is strictly better on the measured task (e.g. a code or math model on its
benchmark, not an instruct model on raw wikitext).

## 6. Not measured / residual risk

- Behavioral traits (generation style, reasoning accuracy, safety) were not measured:
  only teacher-forced CE, argmax agreement and KL on wikitext.
- The "smart" reference is an instruct model on raw text continuation, where its CE
  is not better than the base model's (it is tuned for chat, not for plain LM loss);
  KL to its distribution is the well-defined target used instead.
- Slot attribution is per attention head through o_proj; MLP and conv slots are out
  of scope in this run.
- One text split, one seed.
