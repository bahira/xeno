# Weak-weight detector and boost - measured results (2026-12-20)

Every number with its run id. The harness is `tools/weakweight_boost.py`
(workflow `weakweight.yml`); held-out CE is on repo text, 128 calibration and
128 held-out tokens, MLP neuron groups only.

## Run 50652436014 (first cell: validate 12, eta 1e-3, 3 steps, 3 seeds)

| Model | Spearman(pred, measured dCE) | held-out CE before | after boost | random control |
|---|---:|---:|---:|---:|
| LFM2.5-350M | 0.455 | 5.6602 | 7.3879 | 5.9074 +- 0.1111 |
| Qwen3.5-0.8B | 0.266 | 1.6440 | 2.3261 | 1.6577 +- 0.0099 |

Verdicts against the plan's criteria:

- **P0 detector: FAILED both** (needs Spearman >= 0.5). Caveat: 12 ablations
  is a noisy estimate of the correlation.
- **P1 boost: FAILED hard both.** The boost made the held-out CE much worse
  than the random control (LFM2.5 +1.73 vs +0.25; Qwen3.5 +0.68 vs +0.01):
  eta = 1e-3 overshoots. As configured, the boost is rejected.

Both models loaded and ran in CI (Qwen3.5-0.8B resolves as a causal LM), so
the harness itself is proven end to end.

## Run 50653040896 (refined cell: validate 24, eta 1e-4, 3 steps, 3 seeds)

| Model | Spearman 1st order | Spearman 2nd order (Fisher) | held-out CE before | after boost | random control |
|---|---:|---:|---:|---:|---:|
| LFM2.5-350M | 0.598 | 0.103 | 5.6602 | 5.8588 | 5.6781 +- 0.0064 |
| Qwen3.5-0.8B | 0.240 | 0.038 | 1.6440 | 1.6498 | 1.6446 +- 0.0002 |

- P0 detector: PASSES on LFM2.5 (0.598 >= 0.5), FAILS on Qwen3.5 (0.240).
  The Fisher 2nd-order correction makes it worse, not better.
- P1 boost: FAILED on both even at eta 1e-4 - the boost is worse than the
  random control (5.8588 vs 5.6781; 1.6498 vs 1.6446). The weak-subspace
  gradient step does not beat random updates on this harness.
