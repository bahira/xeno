# XENO-FRONTIER — Hybrid General Model Roadmap

**Status:** implementation scaffold; no frontier model has been trained.

## Strategy
- Hybrid origin: begin from an upstream open-weight causal LM; investigate XENO-native architecture separately.
- General-purpose multilingual objective.
- Frontier ambition is a target to measure, not a capability claim.
- Keep upstream weights/runtime as the reference until every XENO substitution passes parity and quality gates.

## Architecture
```text
Licensed data + tokenizer audit
          |
Open-weight causal LM (immutable baseline)
          |
      LoRA / SFT
          |
  +-------+------------------+
  |                          |
XENO integrity hooks     XENO runtime
codec / receipts         XVM / SPEAR / CUDA
  |                          |
  +------------+-------------+
               |
 multilingual / reasoning / code / robustness evaluation
```

## Backbone gate
Initial candidate: `Qwen/Qwen3.5-35B-A3B-Base`. Its exact repository, immutable revision, license, Transformers compatibility and target-module names must be verified before use. Do not enable `trust_remote_code` implicitly. A 35B-A3B model is not a Tesla T4 training target; use a smaller compatible checkpoint for smoke tests.

## Integration gates
| Component | Role | Required gate |
|---|---|---|
| XENO lossless codec | checkpoint archive | bit-exact round trip + independent hash |
| CRC32C / Freivalds / Lazarus | integrity | fault injection; no silent corruption |
| XVM | execution | output parity + memory/latency benchmark |
| SPEAR kernels | tensor acceleration | numerical parity + end-to-end speedup |
| custom attention / quantization | later optimization | predeclared quality tolerance on broad evaluations |

Lossless BF16 storage is not lossy quantization. Report effective bits, exceptions, error distribution and task-level quality separately.

## Training progression
1. Pin and audit a compatible base checkpoint and tokenizer.
2. Establish baseline generation and perplexity on licensed, fixed evaluation data.
3. Add LoRA/SFT with deduplication, source/license metadata and contamination checks.
4. Add preference optimization only after a stable SFT baseline.
5. Consider XENO-native student distillation only after teacher quality and data rights are established.
6. Scale pretraining only with a documented multi-GPU compute and recovery plan.

## Reproducibility
Record model/revision/hash, tokenizer revision, dataset SHA-256, code commit, seed, device, precision, tokens, wall time, peak VRAM and evaluation versions. Minimum suite: multilingual knowledge, math/reasoning, code, instruction following, long context, tool-use reliability, calibration, robustness and contamination checks. Synthetic microbenchmarks do not establish frontier language capability.

## Included foundation
- `xeno_frontier/spec.py`: dependency-light validated model/training contract.
- `xeno_frontier/inspect_checkpoint.py`: inspect HF config without loading weights.
- `xeno_frontier/dataset.py`: strict JSONL validation and SHA-256.
- `configs/xeno_frontier_hybrid.yaml`: initial experiment config.
- `tests/test_xeno_frontier_spec.py`: unit tests.

Dataset validation does not establish ownership, licensing, decontamination or quality. These remain mandatory gates.
