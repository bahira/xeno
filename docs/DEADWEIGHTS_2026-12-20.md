# Dead-weight audit - Qwen2.5-0.5B and LFM2-350M (2026-12-20)

Tool: `tools/deadweight_scan.py` (CI: `.github/workflows/deadweights.yml`,
run 50648883048 on `133ce3f`). A claim circulated that a large MoE carries
33.2 GiB of exact zeros (37.3 % dead neurons, -0.0 half the zeros, no
all-dead 32-blocks). Those numbers are about a model we cannot inspect; what
we can do is measure the same phenomena on models we have. All numbers below
are from the run log and the uploaded `deadweight_report.json`.

## Qwen2.5-0.5B (630,167,424 params)

| Measure | Result |
|---|---|
| Exact zeros (IEEE, catches +0.0 and -0.0) | 2203 of 630.2M (0.00035 %) |
| Of which -0.0 | 0 |
| Largest zero tensors | embed_tokens 526, lm_head 526 (tied: same storage), then ~23 per MLP matrix |
| Exactly dead MLP neurons | 0 of 116,736 (24 units x 4864) |
| Exact-zero attention heads | 0 of 24 o_proj matrices (min head norm 1.914, median 3.053 on layer 0) |
| Effective rank, 99 % energy | median 584 of 896 dims (65 %); max 866 |
| Effective rank, 99.9 % / 99.99 % | median 738 (82 %) / 821 (92 %) |
| Duplicate tensors | embed_tokens == lm_head (tied) |
| Output check (no-op prune) | max abs delta logit 0, cos 1.000000000, PPL 4.2594 unchanged, forward 2133 -> 2119 ms |

## LFM2-350M (421,592,832 params)

| Measure | Result |
|---|---|
| Exact zeros | 0 |
| Exactly dead MLP neurons | 0 of 73,728 (16 units x 4608) |
| Exact-zero heads | 0 of 16 out_proj matrices (min head norm 6.379, median 6.49 on layer 0) |
| Effective rank, 99 % / 99.9 % / 99.99 % | median 958 (94 %) / 1014 (99 %) / 1023 (99.9 %) |
| Duplicate tensors | embed_tokens == lm_head (tied) |
| Output check (no-op prune) | max abs delta logit 0, cos 1.000000000, PPL 8.3594 unchanged, forward 1558 -> 1556 ms |

## Qwen3.5-0.8B (1,006,672,704 params) and LFM2.5-350M (421,592,832 params)

Run 50653097201, same harness:

| Measure | Qwen3.5-0.8B | LFM2.5-350M |
|---|---|---|
| Exact zeros (IEEE, incl. -0.0) | 0 | 0 |
| Exactly dead MLP neurons | 0 of 86,016 | 0 of 73,728 |
| Exact-zero heads | 0 | 0 |
| Effective rank at 99 % energy | median 925 | median 949 |
| Duplicate tensors | embed == lm_head (tied) | embed == lm_head (tied) |
| Self-test (inject / find / cos) | 72/72, 1.000000000 PASS | 48/48, 1.000000000 PASS |

The picture is the same on every model we can run: no exactly-dead
structure to remove, tied embeddings as the only duplication, and rank as
the only compressible axis.

## What it means

- **The exact-zero story does not reproduce here.** On both dense models
  there is literally no exactly-dead MLP neuron or head to remove, and the
  zero count (Qwen) is 0.00035 % of parameters, all +0.0. Whatever produced
  37.3 % dead neurons in the circulating claim, it is not a property of
  these architectures - or it lives in experts, which neither model has.
- **The -0.0 trap changes nothing on these models** (0 negative zeros), but
  the tool counts it explicitly, so it would not silently miss them.
- **What is left is rank, not zeros.** Qwen needs a median 584 of 896 dims
  for 99 % energy - real but not free compression; LFM2 is essentially
  full-rank (1014 of 1024 at 99.9 %), i.e. not compressible this way.
- Tied embeddings are the only duplicated storage in both models.

## Self-test of the prune path

The first run had nothing dead, so the prune was a no-op and proved nothing;
a self-test now injects 3 zero gate rows per MLP unit, checks the scan finds
exactly those 72, prunes them and compares the logits against the injected
(not the original) model:

    python tools/deadweight_scan.py --model Qwen/Qwen2.5-0.5B-Instruct --tokens 64 --self-test 3
    self-test: injected 72, found 72, cos 1.000000000, max|dlogit| 4.721e-05  PASS

Confirmed in CI (run 50650895233): Qwen2.5-0.5B 72/72 PASS, LFM2-350M 48/48
PASS, cos 1.000000000 on both (residual ~6-7e-05 = fp32 reduction order).

(The first version of the self-test compared against the original model and
FAILed at cos 0.9959 - correctly, because zeroing live neurons does change
the logits; the prune itself is exact against the injected forward, the
residual 4.7e-05 is fp32 reduction-order noise. The CI step also got
`set -o pipefail`: the FAIL had been masked by `| tee` and the job was green.)

## Not measured

- MoE models with per-expert ragged compaction (needs an MoE small enough
  for CI; neither model here has experts).
- Whether low-rank truncation at these ranks keeps the output (only the
  energy profile was measured, not a truncated forward).
