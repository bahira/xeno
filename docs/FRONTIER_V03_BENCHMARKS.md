# XENO-FRONTIER v0.3 — Measured Benchmark & Compatibility Report

**No fabricated numbers.** Every measurement below was produced live on the host below using `/tmp/frontier_venv` on branch `feature/frontier-v03`. GPU/CUDA benchmarks are explicitly marked **`unverified_no_gpu`** because no NVIDIA GPU is present on this host.

---

## 1. Execution Environment

- **CPU:** `INTEL(R) XEON(R) PLATINUM 8581C CPU @ 2.10GHz` (`4` cores, `x86_64`)
- **OS:** `Linux-6.18.65-x86_64-with-glibc2.39`
- **RAM:** `16009.63 MiB` total
- **GPU / CUDA:** **None** (`cuda_available: false`, `nvcc_available: false`, `nvidia_smi_available: false`, `cuda_benchmarks_status: "unverified_no_gpu"`)
- **Software versions:**
  - `python 3.12.16`, `xeno_frontier 0.3.0`
  - `torch 2.16.0+cpu`, `transformers 5.27.1`, `peft 0.22.0`, `datasets 5.2.0`, `accelerate 1.16.0`, `safetensors 0.8.0`
  - `numpy 2.6.0`, `cryptography 51.0.1`, `pyyaml 6.0.5`
- **Datasets (strictly disjoint, leakage check passed):**
  - Train: `xeno_frontier/data/sft_starter_v02.jsonl` (`48` rows, SHA-256 `3a4f9769de1026c809eaa27809e94477728013d4f4b5fdaadde89676ea12ec45`)
  - Eval: `xeno_frontier/data/eval_bench_v02.jsonl` (`15` rows, SHA-256 `0678f296304a17f844068ffe12ff23f901229423eec06025f0d617b561178037`)

---

## 2. Pretrained Model Compatibility & LoRA Runs (CPU, `fp32`)

### 2.1 `HuggingFaceTB/SmolLM2-135M-Instruct` (`12fd25f77366fa6b3b4b768ec3050bf629380bac`)
Verified **load → baseline eval → LoRA train (steps 1–2, saved `checkpoint-2`) → resume from `checkpoint-2` (steps 3–4) → post-train eval → merged export → XV7A-v2 archive → v2 Ed25519 receipt verify**:

- Config: `configs/xeno_frontier_v03_smol135m.yaml` (`rank=8`, `alpha=16`, `target_modules=[q_proj,k_proj,v_proj,o_proj]`, `sequence_length=256`, `micro_batch_size=2`, `grad_accum=2`, `lr=2e-4`, `precision=fp32`)
- Trainable params: `921,600 / 135,436,608` (`0.6805%`)
- Trainer resume: `global_step=4`, `eval_loss` step 2 `1.805314` → step 4 `1.803275`, `train_runtime_s=3.266`, `wall_time_s=28.663`
- Merged export: `merged-model/model.safetensors` SHA-256 `5b9436174febcbd2ed796e3faee0c416ddc033607b82ab91da79f25bd18e8561`
- XV7 archive (`adapter_v7.xeno`): `1,843,200` B raw → `1,272,959` B compressed (`1,303,595` B file), `ratio=0.690624`, `240` tensors, `v7_bit_exact: true`, SHA-256 `efbc1b7b8c06eccb43dedfd6c630f475eb6b15c0540b1d312045f736cd0a513f`
- Ed25519 v2 receipt: `valid: true`, `signature_verification_status: "verified"`, `payload_sha256: c82e3dcab8bcfad1c2a96b311f2ec19f2a47baf58eddfa2b16e1e9ed9fa2130a`

| Metric | Baseline | After (step 4, resumed) | Delta |
|---|---:|---:|---:|
| `eval_loss` (84 tokens, 15 items) | `2.890988` | `2.819383` | `-0.071605` |
| `perplexity` | `18.011088` | `16.766506` | `-1.244582` |
| `task_accuracy` | `0.466667` (`7/15`) | `0.466667` (`7/15`) | `0.0` |
| `exact_match` | `0.0` (`0/15`) | `0.0` (`0/15`) | `0.0` |
| `tokens_per_sec` / `decode_tokens_per_sec` | `42.516` / `44.774` | `29.938` / `31.599` | — |
| `ttft_ms` | `41.311` | `59.747` | — |
| `model_size_mb` (`param_count`) | `513.134` (`134,515,008`) | `516.65` (`135,436,608`) | — |
| `kv_cache_mb_at_seq_len` (2048, FP32) | `90.0` (`94,371,840` B) | `90.0` (`94,371,840` B) | — |
| `ram_rss_mb` | `1084.25` | `1445.31` | — |

### 2.2 `Qwen/Qwen2.5-0.5B-Instruct` (`7ae557604adf67be50417f59c2c2f167def9a775`)
Verified **load → baseline eval → LoRA train (2 steps, `gradient_checkpointing=True`, `seq_len=256`) → post-train eval → XV7A-v2 archive → v2 Ed25519 receipt verify**:

- Config: `configs/xeno_frontier_v03_qwen25_05b.yaml` (`rank=16`, `alpha=32`, `micro_batch_size=1`, `grad_accum=8`, `lr=5e-5`, `precision=fp32`, `gradient_checkpointing=true`)
- Trainable params: `2,162,688 / 496,195,456` (`0.4359%`)
- `global_step=2`, `train_runtime_s=12.994`, `wall_time_s=80.376`
- XV7 archive (`adapter_v7.xeno`): `4,325,376` B raw → `2,834,192` B compressed (`2,859,143` B file), `ratio=0.655248`, `192` tensors, `v7_bit_exact: true`, SHA-256 `0f6faf0231a2cce7074a2e414abadd301771b2a99ee7b689fe06bde6c8c0b969`
- Ed25519 v2 receipt: `valid: true`, `signature_verification_status: "verified"`, `payload_sha256: c73a0114bc5952f9bec8fde2a75518e3b02e8e8c62f137599f223b3b6f064ea5`

| Metric | Baseline | After (step 2) | Delta |
|---|---:|---:|---:|
| `eval_loss` (83 tokens, 15 items) | `2.022013` | `1.704667` | `-0.317346` |
| `perplexity` | `7.553517` | `5.499552` | `-2.053965` |
| `task_accuracy` | `0.8` (`12/15`) | `0.8` (`12/15`) | `0.0` |
| `exact_match` | `0.0` (`0/15`) | `0.066667` (`1/15`) | `+0.066667` |
| `tokens_per_sec` / `decode_tokens_per_sec` | `16.523` / `18.463` | `14.886` / `16.55` | — |
| `ttft_ms` | `130.501` | `141.485` | — |
| `model_size_mb` (`param_count`) | `1884.585` (`494,032,768`) | `1892.835` (`496,195,456`) | — |
| `kv_cache_mb_at_seq_len` (2048, FP32) | `48.0` (`50,331,648` B) | `48.0` (`50,331,648` B) | — |
| `ram_rss_mb` | `2599.82` | `2638.2` | — |

*(Note: `Qwen/Qwen3.5-35B-A3B-Base` remains metadata-only / `unverified` for weight execution on this 15 GiB CPU host.)*

---

## 3. Knowledge Distillation Verification (CPU, `fp32`)

### 3.1 Tokenizer Mismatch Guard
Verified live with `validate_tokenizer_compatibility(SmolLM2-135M, Qwen2.5-0.5B)`:
```text
DistillationCompatibilityError: tokenizer vocabulary mismatch:
  teacher(vocab_size=49152, len=49152) vs student(vocab_size=151643, len=151665)
```

### 3.2 Real Teacher → Student Distillation (`SmolLM2-135M-Instruct` LoRA Teacher → Fresh LoRA Student)
- Teacher: `SmolLM2-135M-Instruct` + step-4 LoRA adapter (`/tmp/frontier_v03_runs/smol135m/final-adapter`)
- Hyperparams: `temperature=2.0`, `alpha_kd=0.5`, `alpha_ce=0.5`, `lr=2e-4`, `max_steps=4`, `micro_batch_size=1`, `grad_accum=2`, `sequence_length=256`, `wall_time_s=41.126`
- Alignment verified: `vocab_size=49152`, `probes_verified=3`, sample batch `[1, 75, 49152]`, `valid_tokens=40`
- KL / CE loss trajectory:
  - Step 1: `total=0.585834`, `kl=0.000803`, `ce=1.170865`
  - Step 2: `total=0.449786`, `kl=0.000433`, `ce=0.899139`
  - Step 3: `total=0.872928`, `kl=0.000237`, `ce=1.745619`
  - Step 4: `total=1.082713`, `kl=0.000389`, `ce=2.165036`
- XV7 archive (`student_adapter_v7.xeno`): `1,843,200` B → `1,310,558` B (`ratio=0.711023`, `v7_bit_exact: true`)
- Ed25519 v2 receipt: `valid: true`, `signature_verification_status: "verified"`, `payload_sha256: a8d78193a5c082372b36f4bd5faab7b9e364aadbbeda56d300b1cdde5679faad`

| Role | `eval_loss` | `perplexity` | `task_accuracy` | `exact_match` | `ram_rss_mb` |
|---|---:|---:|---:|---:|---:|
| Teacher (LoRA step 4) | `2.819383` | `16.766506` | `0.466667` (`7/15`) | `0.0` | `1528.83` |
| Student baseline | `2.890988` | `18.011088` | `0.466667` (`7/15`) | `0.0` | `1517.11` |
| **Student distilled** | **`2.802975`** (`-0.088013`) | **`16.493644`** (`-1.517444`) | `0.466667` (`7/15`) | `0.0` | `1814.92` |

---

## 4. Independent XENO Optimization Benchmarks (CPU Verified)

Command: `python -m xeno_frontier.benchmark --model-id HuggingFaceTB/SmolLM2-135M-Instruct --revision 12fd25f77366fa6b3b4b768ec3050bf629380bac --sign-receipt`
Receipt verified: `valid: true`, `schema: xeno-frontier-receipt-envelope/v2`, `payload_sha256: 3d70506c4b2a386cffe96f0e09c6c64098c590c4f3a6fb8daa420d353a296d8a`.

### 4.1 Real `SmolLM2-135M-Instruct` Weights & KV Tensors

| Optimization | Baseline | Source | Raw B | Compressed B | Ratio (Savings) | Exact / Error | Timing (ms) | Status |
|---|---|---|---:|---:|---:|---|---|---|
| `xv7_bf16` | `raw_bf16_weights` | `model.layers.0.self_attn.q_proj.weight` | `524,288` | `358,715` | `0.684195` (`31.58%`) | `bit_exact=true` (`0.0`) | enc `1.572` / dec `0.648` (`771.68` MiB/s) | `verified_cpu` |
| `splitzip_bf16` | `raw_bf16_kv` | live KV cache layer 0 | `5,760` | `4,325` | `0.750868` (`24.91%`) | `bit_exact=true` (`0.0`) | enc `0.036` / dec `0.024` | `verified_cpu` |
| `splitzip_fp8_e4m3` | `raw_fp8_uint8` | live KV high bytes | `2,880` | `2,520` | `0.875` (`12.50%`) | `bit_exact=true` (`0.0`) | enc `0.026` / dec `0.013` | `verified_cpu` |
| `adacode_bf16` | `raw_bf16_kv` | live KV cache layer 0 (`k_bits=4`) | `5,760` | `4,325` | `0.750868` (`24.91%`) | `bit_exact=true` (`0.0`) | enc `0.035` / dec `0.023` | `verified_cpu` |

### 4.2 Architectural & Tiered KV Benchmarks (Controlled CPU Reference)

| Optimization | Baseline | Key Measured Result | Error / Certification | Timing (ms) | Status |
|---|---|---|---|---|---|
| `zipslab_kv_pool` | `dense_bf16_paged_kv` | `65,536` B → `49,807` B (`ratio=0.759995`), `capacity_gain=1.1562`, `borrowed_slabs=5`, `external_frag_bytes=0` | `live_pages=16` | — | `verified_cpu` |
| `nibble12_attention` | `dense_fp32_sdpa` | `bnb_pages_pruned=12/16` | `max_abs_err=0.0`, `bnb_max_abs_err=0.0`, `bnb_certified_err_ub=0.0` | ref `0.1292` / nib `0.7509` / bnb `0.8000` | `verified_cpu` |
| `deltanet` | `sequential_fp32_deltanet_state` | `vault_compression_ratio=0.934628` | `chunk_vs_seq_max_abs_err=0.0`, `vault_bit_exact_restore=true` | seq `0.532` / chunk `0.057` (`9.3x`) | `verified_cpu` |
| `lastkv` | `materialized_full_kv` | `32,768` B → `24,576` B logical (`1.333333x` savings, `4.0x` cold L4 savings factor) | `shared_v_vs_eager_max_abs_err=2.4e-07` | eager `3.848` / shared-V `15.888` | `verified_cpu` |
| `hkv_l4` | `dense_fp32_all_hot_kv` | `104/512` hot (`hot_ram_fraction=0.2031`), `l4_archived_tokens=408`, `l4_compression_ratio=0.296154` | `disjointness_verified=true`, `l4_exact_cert=true`, `topk=8` | L4 query `4.602` | `verified_cpu` |

*(Note: CPU Nibble-12b and LastKV shared-V prioritize exact memory reduction and Python-level verification; scalar/small-batch CPU latency is expected to exceed dense BLAS SDPA on 16 pages.)*

---

## 5. GPU / CUDA Benchmarks (`unverified_no_gpu`)

| Component | Runtime Status | Reason | Next Step |
|---|---|---|---|
| `xeno_zipkv_cuda_bridge` (`benchmarks/xeno_zipkv_cuda_bridge.cu`, PR #110) | **`unverified_no_gpu`** | No NVIDIA CUDA GPU, `nvcc`, or `nvidia-smi` present on this VM (`cpu_fallback_active: true`) | Execute `notebooks/XENO_FRONTIER_V03_COLAB.ipynb` on Google Colab Tesla T4 (`sm_75`) |
| `core/cuda/xeno_zipkv_cuda.cu` (`sm_75` BF16 fix, PR #107) | **`unverified_no_gpu`** | Same CPU-only host | Execute on real T4 (`sm_75`) |

---

## 6. Test Suite Results

- **Full ML environment (`/tmp/frontier_venv`, 9 files):**
  `93 passed, 0 failed in 7.26s` (`test_xeno_frontier_{spec,v02,e2e,v03}.py`, `test_{zipkv,deltanet,lastkv,hkv_tier}.py`, `test_notebooks_syntax.py`)
- **Lightweight CI mode (system `python3`, zero `torch`/`transformers`/`peft`/`yaml`/`numpy`):**
  `38 ran, 0 failed, 5 skipped cleanly in 0.053s` (`test_xeno_frontier_{spec,v02,v03}.py`)
