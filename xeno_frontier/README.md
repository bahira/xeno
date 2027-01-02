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

## Weight-Space Programming (WSP) & Quantization-Survival Guards (`wsp.py`)

Added [`xeno_frontier/wsp.py`](wsp.py) (pure NumPy + stdlib; zero PyTorch required) with tests in [`tests/test_xeno_frontier_wsp.py`](../tests/test_xeno_frontier_wsp.py) and reproducible benchmarks in [`benchmarks/bench_wsp_quant_survival.py`](../benchmarks/bench_wsp_quant_survival.py):

- `fit_wsp_rank_k()` — closed-form ridge-regularized rank-`k` WSP synthesis with two-pass FP64 economy-QR input null-space protection (`||A @ U_protect||_F < 1e-11`, `max_abs(B @ A @ U_protect) < 1e-11`) and optional output-side shielding (`Q_prot_out^T B = 0`), without materializing dense `d_out x d_in` weights.
- `generate_orthogonal_placebo()` — norm-matched doubly orthogonal placebo control (`rel_norm_diff < 1e-11`, `B_p^T B == 0`, `A_p A^T == 0`, plus optional `protected_inputs` orthogonality).
- `quantization_survival_audit()` — exact `O(r^2 (d_in + d_out))` Gram Frobenius norm `sqrt(tr((B^T B)(A A^T)))`, analytical noise floor `sigma_q` & SNR, real simulated dense roundtrip cosine retention (`bf16`, `fp8_e4m3`, `q8_0`, `q4_0`, `iq4_xs`), and ready-to-use `quantization_config.ignored_layers` + `llama-quantize --tensor-type` BF16 pin flags + external F32 `.lora.gguf` recommendation.
- `export_wsp_bundle()` — writes native F32 `wsp_adapter.lora.gguf` v3, `adapter_config.json`, `ignored_layers.json`, `wsp_quant_survival.json`, and optional RFC 8032 Ed25519 receipt (`wsp_receipt.json`).
- `spec.py` — MoE-routing-invariant guards (`MOE_FORBIDDEN_MODULE_SUBSTRINGS`, `is_moe_routing_invariant_module()`, `AdapterSpec.moe_invariant`) and presets (`AdapterSpec.from_preset` / `adapter_preset`: `"kv_invariant"`, `"ds41_wo_b"`, `"moe_shared_down"`).

CLI usage:

```bash
PYTHONPATH=. python3 -m xeno_frontier.wsp --demo-experiment --emit-ignored-layers
PYTHONPATH=. python3 -m xeno_frontier.wsp --inspect-gguf adapter.lora.gguf --quant-audit --emit-ignored-layers --json
python3 benchmarks/bench_wsp_quant_survival.py --gguf adapter.lora.gguf
```

### Verified Measurements (`benchmarks/bench_wsp_quant_survival.py`)

Synthesis & orthogonal placebo (8 target / 16 protected states, rank 2):

| Shape | Fit (ms) | Placebo (ms) | FP64 Input Leak | Placebo Rel Norm Diff | Placebo Col/Row Inner |
|---|---:|---:|---:|---:|---:|
| `512 x 512` | `0.69` | `1.31` | `6.08e-15` | `0.00e+00` | `2.78e-16` / `1.01e-16` |
| `2048 x 2048` | `2.90` | `3.37` | `1.16e-14` | `0.00e+00` | `1.34e-16` / `3.47e-17` |
| `5120 x 8192` (DS4.1 `wo_b`) | `10.20` | `10.70` | `2.23e-14` | `1.56e-16` | `1.47e-16` / `9.37e-17` |

Quantization survival on micro-norm `0.25%` Frobenius rank-2 WSP edit (`5120 x 8192`, `base_rms=0.02`):

| Format | Verdict | Analytical SNR | Sim Delta Cosine | Sim Action Cosine |
|---|---|---:|---:|---:|
| `bf16` | `SURVIVES` | `1.497` | `0.7827` | `0.9970` |
| `q8_0` | `MARGINAL` | `0.466` | `0.4329` | `0.9752` |
| `fp8_e4m3` | `ERASED` | `0.104` | `0.2193` | `0.9101` |
| `iq4_xs` | `ERASED` | `0.031` | `0.1082` | `0.7319` |
| `q4_0` | `ERASED` | `0.029` | `0.1067` | `0.7174` |

Live MIT `DeepSeek-V4.1-Flash-1214-Thinkingless-F32-LoRA.gguf` (`v3`, `deepseek2`, `alpha=2.0`, `r=2`, 10 `blk.{20..35}.attn_output_b.weight` layers, `1,066,624 B`): `kv_invariant_all=True`, `moe_invariant_all=True`, bit-exact `.lora.gguf` v3 bundle roundtrip (`max_abs_diff=0.0`, Ed25519 receipt verified), 10-layer doubly orthogonal placebo in `28.03 ms` (`rel_norm_diff=2.22e-16`, `frob_inner=6.43e-32`), with `Q4_0`/`IQ4_XS` dropping to `MARGINAL` (`MinSNR=0.384/0.404`, `DeltaCos=0.524/0.537`) at `base_rms=0.02` and `ERASED` (`MinSNR=0.015/0.016`, `DeltaCos=0.103/0.094`) at high-norm MLA `base_rms=0.50` (`mean_rel_frob=0.233%`).

See `docs/XENO_FRONTIER.md` for architecture, smoke-run numbers, hardware constraints, and milestones.