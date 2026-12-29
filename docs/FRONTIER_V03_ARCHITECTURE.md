# XENO-FRONTIER v0.3 — Technical Architecture

**Package version:** `0.3.0` (`xeno_frontier/__init__.py`)
**Target branch:** `feature/frontier-v03`

XENO-FRONTIER v0.3 turns the v0.2 LoRA smoke harness into a reproducible, hardware-aware model engineering platform:

```
PRETRAINED MODEL
   │
   ▼
[hardware.py + spec.py]       ── runtime CPU/CUDA probe, precision selection (auto/bf16/fp16/fp32)
   │
   ▼
[eval_suite.py]               ── baseline eval (loss, PPL, accuracy, exact match, tok/s, TTFT, RAM/VRAM, KV bytes, leakage check)
   │
   ▼
[train_lora.py]               ── reproducible PEFT LoRA SFT (grad accum, grad ckpt, seed, checkpoint save & resume, merged export)
   │
   ├──► [distill.py]          ── optional real teacher/student KD (tokenizer + logit alignment guards, T² KL + hard CE)
   │
   ├──► [hybrid.py]           ── optional HybridBackboneWrapper + isolated zero-init SparseTopKMoELayer + parity gate
   │
   ▼
[eval_suite.py]               ── post-training / post-distillation eval & before/after deltas
   │
   ▼
[optimizations.py / benchmark.py] ── XV7, SplitZip BF16/FP8, AdaCode, ZipSlab, Nibble-12b/BnB, DeltaNet, LastKV, HKV-L4, CUDA probe
   │
   ▼
[Export & Crypto Receipt]     ── final-adapter/, optional merged-model/, XV7A-v2-packed archive, SHA-256 export_hashes, Ed25519 v2 receipt
```

---

## 1. Dependency-Light Core Design

Lightweight CI (`.github/workflows/ci.yml`) installs only `numpy`, `pytest`, and `cryptography`. Every core module (`spec.py`, `dataset.py`, `hardware.py`, `receipts.py`, `eval_suite.py` grading/comparison, `optimizations.py` registry) is importable with stdlib only and lazy-imports `torch`, `transformers`, `peft`, `datasets`, `yaml`, and `numpy` inside function bodies.

---

## 2. Modules

### 2.1 `xeno_frontier/hardware.py`
- `detect_cuda_runtime()` probes `torch.cuda.is_available()`, `nvcc`, `nvidia-smi`, compute capability (`sm_XX`), VRAM, BF16/FP16 support. Never fabricates GPU availability; returns `status="cpu_only"` and `cuda_benchmarks_status="unverified_no_gpu"` when no CUDA device exists.
- `detect_hardware()` returns OS, platform, arch, CPU model (`/proc/cpuinfo`), core count, total RAM MiB, and `cuda`.
- `collect_software_versions()` reports installed package versions via `importlib.metadata` (zero heavy imports).
- `measure_memory_mb()` reads live process RSS (`/proc/self/status` `VmRSS` fallback `ru_maxrss`) plus CUDA allocated/peak VRAM.
- `select_precision()` resolves `auto | bf16 | fp16 | fp32`:
  - CPU (`has_cuda=False`): selects `fp32` (explicit `fp16` falls back cleanly with `fallback_reason`).
  - NVIDIA T4 (`sm_75`, `bf16_supported=False`, `fp16_supported=True`): `auto` selects `fp16`.
  - Ampere/Hopper (`bf16_supported=True`): `auto` selects `bf16`.
  - Explicit `bf16` on non-BF16 CUDA raises `ValueError`.

### 2.2 `xeno_frontier/spec.py`
- `ALLOWED_OBJECTIVES = {"general", "general-v0.2", "general-v0.3"}`.
- `TrainingSpec`: adds `fp16`, `precision`, `resume_from_checkpoint`, `export_merged` (rejects simultaneous `bf16=True` & `fp16=True`).
- `DistillationSpec`: `enabled`, `teacher_model_id`, `teacher_revision`, `temperature > 0`, `alpha_kd >= 0`, `alpha_ce >= 0`, `alpha_kd + alpha_ce > 0`.
- `HybridSpec`: `inference_backend` (`upstream`, `xeno_zipkv`, `xeno_deltanet`, `xeno_lastkv`, `xeno_hkv_l4`, `xeno_cuda_auto`), `enable_experimental_moe` (default `False`), `num_experts >= 2`, `1 <= top_k <= num_experts`, `moe_layer_indices`, `require_parity_check`.
- `xeno_features["custom_attention"] = True` remains rejected until parity tests pass.

### 2.3 `xeno_frontier/train_lora.py`
- Exposes reusable programmatic `run_training(...)` and CLI `python -m xeno_frontier.train_lora`.
- Supports `--resume-from-checkpoint`, `--precision {auto,bf16,fp16,fp32}`, `--seed`, `--export-merged`, `--run-xeno-benchmarks`.
- Deterministic seeding across `random`, `numpy`, `torch`, and `torch.cuda.manual_seed_all`.
- Export order prevents RAM duplication: saves `final-adapter/`, archives lossless `adapter_v7.xeno` (`XV7A-v2-packed`, bit-exact verified), runs post-training eval, optionally runs XENO benchmarks, then runs `merge_and_unload()` into `merged-model/` if requested, and computes SHA-256 `export_hashes` for every exported file.
- Emits both `xeno_run_manifest.json` and signed `xeno_run_receipt.json` (v2 envelope).

### 2.4 `xeno_frontier/distill.py`
Real teacher/student knowledge distillation — zero fabricated logits:
- `validate_tokenizer_compatibility()` verifies matching `vocab_size`, `len(tokenizer)`, `eos_token_id`, `bos_token_id`, and exact token-ID sequences on 3 deterministic probes; raises `DistillationCompatibilityError` on mismatch (e.g., `SmolLM2` `49152` vs `Qwen2.5` `151643/151665`).
- `validate_logit_alignment()` verifies matching 3D `[B, T, V]` shapes, finite values (no NaN/Inf), and `valid_tokens >= 1` after causal shift (`labels[:, 1:] != -100`).
- Objective over valid shifted assistant positions:
  $$\mathcal{L} = \alpha_{\text{KD}} \cdot T^2 \cdot D_{\text{KL}}\!\left(\text{softmax}(z_t / T)\;\|\;\text{softmax}(z_s / T)\right) + \alpha_{\text{CE}} \cdot \text{CE}(z_s, y)$$
- Evaluates teacher, baseline student, and distilled student on held-out eval records and writes `xeno_distill_receipt.json` (v2 envelope).

### 2.5 `xeno_frontier/hybrid.py`
- `inspect_architecture_capabilities()` detects GQA, hybrid `layer_types`, native MoE, LoRA adapters, and compatible XENO backends.
- `SparseTopKMoELayer` is strictly isolated and opt-in (`enable_experimental_moe=False` by default). Its learnable `residual_gate` initializes to `0.0`, guaranteeing exact initial parity (`max_abs_err == 0.0`) with the pretrained backbone, and exposes Switch-style load-balancing `last_aux_loss`.
- `HybridBackboneWrapper` attaches optional isolated MoE hooks cleanly (removable via `remove_hooks()`), resolves runtime backends safely, and delegates `eval()`/`train()`/`forward()`.
- `verify_backend_parity()` compares candidate logits vs upstream baseline via `evaluate_numerical_deviation(...)`.

### 2.6 `xeno_frontier/optimizations.py` & `xeno_frontier/benchmark.py`
Connects `xeno_frontier` to all 9 XENO technologies with strict CPU/GPU separation:
1. `xv7_bf16` (`xeno_py.v7`) — lossless BF16 weight archive (`bit_exact`).
2. `splitzip_bf16` (`xeno_py.zipkv.SplitZipBf16Codec`) — lossless BF16 KV codec.
3. `splitzip_fp8_e4m3` (`xeno_py.zipkv.SplitZipFp8Codec`) — lossless FP8 uint8 KV codec.
4. `adacode_bf16` (`xeno_py.zipkv.AdaCodeBf16Codec`) — adaptive bitwidth BF16 codec.
5. `zipslab_kv_pool` (`xeno_py.zipkv.ZipSlabKVCache`) — zero-fragmentation elastic slab pool.
6. `nibble12_attention` (`zipkv_attend_nibble12`, `zipkv_attend_bnb_nibble12`) — fused compressed-KV attention vs dense FP32 SDPA reference.
7. `deltanet` (`xeno_py.deltanet`) — sequential vs chunk verify parity + `DeltaNetStateVault` XOR+v7 rollback.
8. `lastkv` (`xeno_py.lastkv`) — shared-V chunked KV memory report vs materialized full-KV baseline.
9. `hkv_l4` (`xeno_py.hkv_tier`) — `DirectIOL4Archive` + `HorizonTieredKVCache` disjointness + exact top-k B&B query.
10. `xeno_zipkv_cuda_bridge` (`benchmarks/xeno_zipkv_cuda_bridge.cu`) — runtime-gated CUDA check returning `status="unverified_no_gpu"` on CPU-only hosts.

When passed a loaded HF model (`--model-id`), `extract_model_bf16_and_kv_sample()` extracts **real BF16 weights and real KV-cache tensors** for `xv7_bf16`, `splitzip_bf16`, `splitzip_fp8_e4m3`, and `adacode_bf16`.

### 2.7 `xeno_frontier/eval_suite.py`
Measures and records:
- `eval_loss`, `perplexity` (token-weighted assistant-only cross-entropy)
- `task_accuracy` (deterministic rubric grading: `exact_answer`, `must_contain_all`, `json_fields`)
- `exact_match` (whitespace-normalized, case-insensitive strict equality)
- `tokens_per_sec`, `decode_tokens_per_sec`, `ttft_ms` (greedy KV-cached decode timing)
- `model_size_bytes`, `param_count`, `kv_cache_bytes_per_token`, `kv_cache_bytes_at_seq_len`, `ram_rss_mb`, `vram_allocated_mb`, `vram_peak_mb`
- `compression_ratio`, `numerical_deviation` (`max_abs_err`, `mean_abs_err`, `rmse`, `cosine_sim`, `top1_agreement`)
- `leakage_check_passed`, `dataset_hashes`, `hardware`, `software_versions`, `seed`, `config`.

### 2.8 `xeno_frontier/receipts.py`
- Preserves v1 (`xeno-frontier-receipt-envelope/v1`, domain `xeno-frontier-receipt/v1`) for backward compatibility.
- Adds v2 (`xeno-frontier-receipt-envelope/v2`, domain `xeno-frontier-receipt/v2`) enforcing required fields:
  `schema`, `model_id`, `revision`, `dataset_hashes`, `training_config`, `seed`, `software_versions`, `hardware`, `baseline_metrics`, `final_metrics`, `export_hashes`, `benchmark_results`.
- Recursive secret-leak guard rejects secret-like keys (`private_key`, `secret_key`, `hf_token`, `api_key`, `access_token`, `password`), PEM headers, `ghp_`, `github_pat_`, and real HF tokens (`\bhf_[A-Za-z0-9]{20,}\b`).
- CLI verifier: `python3 -m xeno_frontier.receipts verify <path> [--expected-fingerprint <hex>]`.
