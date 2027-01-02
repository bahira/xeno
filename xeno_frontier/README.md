# XENO-FRONTIER

Hybrid general-model research foundation for XENO (`v0.2.0`).

**Status:** verified LoRA SFT/eval/archive/receipt pipeline; not a trained frontier model.

- Open-weight causal/conditional-generation LM backbone remains the immutable reference.
- LoRA/SFT adaptation is optional and separate from base weights.
- XENO v7 lossless BF16 adapter archiving (`XV7A-v2-packed`) and Ed25519 receipt envelopes are built in and verified.
- Custom attention and CUDA kernels remain disabled until independently validated.

## Verified Backbones (HF Hub API, zero weights downloaded)

| Model | Revision | Arch | License | Gated |
|---|---|---|---|---|
| `Qwen/Qwen3.5-35B-A3B-Base` | `0f0813072d2358973511097385626f21fcb6d422` | `Qwen3_5MoeForConditionalGeneration` (`text_config`, 30 `linear_attention` + 10 `full_attention`) | `apache-2.0` | `false` |
| `Qwen/Qwen2.5-0.5B-Instruct` | `7ae557604adf67be50417f59c2c2f167def9a775` | `Qwen2ForCausalLM` (24 layers, hidden 896) | `apache-2.0` | `false` |
| `HuggingFaceTB/SmolLM2-135M-Instruct` | `12fd25f77366fa6b3b4b768ec3050bf629380bac` | `LlamaForCausalLM` (30 layers, hidden 576) | `apache-2.0` | `false` |

## Commands

Run stdlib unit tests:

```bash
PYTHONPATH=. python3 -m unittest discover -s tests -p 'test_xeno_frontier_spec.py' -v
PYTHONPATH=. python3 -m unittest discover -s tests -p 'test_xeno_frontier_v02.py' -v
```

Run full suite (with `numpy`, `cryptography`, `pytest`):

```bash
PYTHONPATH=.:xeno_py pytest tests/test_xeno_frontier_spec.py tests/test_xeno_frontier_e2e.py tests/test_xeno_frontier_v02.py -v
```

Inspect a remote HF checkpoint without downloading weights:

```bash
PYTHONPATH=. python3 -m xeno_frontier.inspect_checkpoint Qwen/Qwen3.5-35B-A3B-Base
```

Run LoRA smoke training (`SmolLM2-135M-Instruct`, CPU or GPU):

```bash
PYTHONPATH=.:xeno_py python3 -m xeno_frontier.train_lora \
  --config configs/xeno_frontier_smol135m.yaml \
  --dataset xeno_frontier/data/sft_starter_v02.jsonl \
  --eval-dataset xeno_frontier/data/eval_bench_v02.jsonl \
  --output-dir runs/smol135m-v02
```

## LoRA Purification & Native `.lora.gguf` v3 (`lora_purify.py`)

Added [`xeno_frontier/lora_purify.py`](lora_purify.py) with tests in [`tests/test_xeno_frontier_lora_purify.py`](../tests/test_xeno_frontier_lora_purify.py) (`22 passed` with `numpy` + `cryptography` in CI):

- `qr_svd_purify_lora()` — QR-SVD rank truncation / soft-shrinkage with protected subspace shielding and optional low-rank Woodbury Fisher preconditioning.
- `merge_orthogonal_loras()` — sequential Gram-Schmidt orthogonal multi-LoRA merge (`orthonormalize_columns()`).
- `load_lora_gguf()` / `save_lora_gguf()` — native `.lora.gguf` v3 adapter I/O alongside `load_lora_npz()` / `save_lora_npz()`.
- `purify_adapter_bundle()` — CLI flags `--damp-layers` and `--sign-key-env` (Ed25519 receipt signing).
- `spec.py` & `train_lora.py` — `kv_invariant` target preset (`--kv-invariant`) and integrated purification flags (`--purify-rank`, `--purify-soft-shrink`).

See `docs/XENO_FRONTIER.md` for architecture, smoke-run numbers, hardware constraints, and milestones.