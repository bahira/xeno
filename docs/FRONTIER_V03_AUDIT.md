# XENO-FRONTIER v0.3 — Audit of Existing Implementation

**Audit baseline:** `bahira/xeno` `main` @ `34cae22` (branch point for `feature/frontier-v03`)
**Audit host:** Linux x86_64, 4-core `Intel(R) Xeon(R) Platinum 8581C CPU @ 2.10GHz`, 15 GiB RAM, **no NVIDIA GPU** (`nvidia-smi` and `nvcc` absent).

This audit classifies the pre-v0.3 state of PRs `#98`, `#103`, `#105`, `#107`, and `#110` into:
- **Fully implemented** — complete, working code in the repo
- **Partially implemented** — working core, missing required v0.3 capabilities
- **Scaffolding only / missing** — declared, stubbed, or absent from `xeno_frontier/`
- **Actually tested** — covered by real automated tests executed in CI or locally
- **Unverified** — never executed end-to-end on real target models or hardware

---

## 1. Pull Requests Reviewed

| PR | Merge Commit | Title | Key Files |
|---|---|---|---|
| **#98** | `430ad1dec3aeaffc99abd7b1fc06b95c6d2f48ca` | `feat(frontier): bootstrap XENO-FRONTIER hybrid model foundation` | `xeno_frontier/{__init__,spec,dataset,inspect_checkpoint,train_lora}.py`, `configs/xeno_frontier_hybrid.yaml`, `docs/XENO_FRONTIER.md`, `tests/test_xeno_frontier_spec.py`, `xeno_frontier/README.md` |
| **#103** | `cdff270530de3c84616d867fa5eafd21039e7bc7` | `feat(frontier): implement v0.2 training, eval, packed XENO v7 archive, and Ed25519 receipts` | `xeno_frontier/{eval_suite,receipts}.py`, `xeno_frontier/data/{sft_starter_v02,eval_bench_v02}.jsonl`, `configs/xeno_frontier_{smol135m,qwen25_05b}.yaml`, `tests/test_xeno_frontier_{v02,e2e}.py`, `.github/workflows/{ci,ci-xeno-spear}.yml` |
| **#105** | `603e07424bd1b091f4dba912ede114c84743aa2a` | `feat(zipkv): add SplitZip BF16/FP8, AdaCode, ZipSlab pool, and fused Nibble-12b attention` | `core/xeno_zipkv.h`, `core/xeno_zipkv_dll.c`, `core/cuda/xeno_zipkv_cuda.cu`, `xeno_py/xeno_py/zipkv.py`, `tests/test_zipkv.{c,py}`, `benchmarks/bench_zipkv_synergy.py`, `docs/ZIPKV_SYNERGY_REPORT_2026-12-26.md` |
| **#107** | `ab13c8bfa51cead0086e288171c7c294838765e9` | `feat(colab): add T4 (sm_75) ZipKV CUDA + breakthrough validation notebook (#107)` | `core/cuda/xeno_zipkv_cuda.cu`, `notebooks/XENO_T4_BREAKTHROUGH_COLAB.ipynb` |
| **#110** | `fc8c81c81dc397663b5ea04bcab656befad58705` | `feat(t4): add batched GQA Split-K CUDA bridge and tok/s vs PyTorch SDPA benchmark (#110)` | `benchmarks/bench_t4_tok_s_vs_baseline.py`, `benchmarks/xeno_zipkv_cuda_bridge.cu`, `notebooks/XENO_T4_BREAKTHROUGH_COLAB.ipynb` |

---

## 2. Classification Matrix (Pre-v0.3 State at `34cae22`)

### 2.1 Fully Implemented

| Component | Source | Notes |
|---|---|---|
| Spec validation & HF config inspection | `xeno_frontier/spec.py` | Frozen dataclasses (`BackboneSpec`, `AdapterSpec`, `TrainingSpec`, `XenoFrontierSpec`), nested `text_config` support for `*ForConditionalGeneration`, `layer_types_summary`, `trust_remote_code=False` enforcement. |
| Remote checkpoint metadata inspector | `xeno_frontier/inspect_checkpoint.py` | Stdlib `urllib` inspector for HF Hub API / `config.json` / `tokenizer_config.json` without downloading weights. |
| SFT dataset validator, deduplication & leakage gate | `xeno_frontier/dataset.py` | Strict JSONL chat-SFT parser, SHA-256 + normalized text dedup, deterministic split, zero-overlap gate (`record_fingerprint` + `prompt_fingerprint`), assistant-only `-100` masking, `PadSFTCollator`. |
| Starter & held-out evaluation datasets | `xeno_frontier/data/{sft_starter_v02,eval_bench_v02}.jsonl` | 48 train rows (`coding`/`language`/`reasoning`, 16 each) and 15 eval rows (5 each), disjoint. |
| Ed25519 envelope signing & verification (v1) | `xeno_frontier/receipts.py` | Domain-separated `xeno-frontier-receipt-envelope/v1`, raw 32-byte base64 keys (zero PEM headers), payload SHA-256, key fingerprint pinning, tamper detection. |
| Standalone XENO v7 BF16 codec | `xeno_py/xeno_py/v7.py` | Lossless BF16 compress/decompress with auto-build fallback via `gcc`. |
| Standalone ZipKV suite (PR #105) | `core/xeno_zipkv.h`, `xeno_py/xeno_py/zipkv.py` | `SplitZipBf16Codec`, `SplitZipFp8Codec`, `AdaCodeBf16Codec`, `ZipSlabKVCache`, `zipkv_attend_nibble12`, `zipkv_attend_bnb_nibble12`. |
| Standalone DeltaNet / LastKV / HKV-L4 modules | `xeno_py/xeno_py/{deltanet,lastkv,hkv_tier}.py` | CPU implementations and ctypes bindings exist independently of `xeno_frontier/`. |

### 2.2 Partially Implemented

| Component | Source | Gap vs v0.3 Mission |
|---|---|---|
| LoRA training runner | `xeno_frontier/train_lora.py` | Hardcodes `fp16: False` (breaks automatic FP16 on T4 `sm_75`), lacks `--resume-from-checkpoint`, lacks `precision` selector (`auto\|bf16\|fp16\|fp32`), lacks merged weight export (`--export-merged`) and `export_hashes` map, lacks `hardware`/`software_versions`/`benchmark_results` metadata, lacks reusable programmatic `run_training(...)` entry point. |
| Training spec | `xeno_frontier/spec.py` | Only allows `{"general", "general-v0.2"}`; `TrainingSpec` has no `fp16`, `precision`, `resume_from_checkpoint`, or `export_merged` fields; no `DistillationSpec` or `HybridSpec`. |
| Evaluation suite | `xeno_frontier/eval_suite.py` | Measures `eval_loss`, `perplexity`, and rubric-based `task_accuracy` (`exact_answer`, `must_contain_all`, `json_fields`). Missing: strict `exact_match`, `tokens_per_sec`, `ttft_ms`, RAM/VRAM consumption, model size bytes, KV-cache memory bytes, compression ratio, numerical deviation, and hardware/software JSON metadata. |
| Receipt schema | `xeno_frontier/receipts.py` | Signs arbitrary dicts; lacks enforced v0.3 payload schema (`model_id`, `revision`, `dataset_hashes`, `training_config`, `seed`, `software_versions`, `hardware`, `baseline_metrics`, `final_metrics`, `export_hashes`, `benchmark_results`), lacks secret/private-key leak scanner, and lacks CLI verifier (`python -m xeno_frontier.receipts verify`). |
| Colab T4 notebook (PR #107/#110) | `notebooks/XENO_T4_BREAKTHROUGH_COLAB.ipynb` | Validates CUDA ZipKV microbenchmarks and Split-K bridge; NOT a full 12-step XENO-FRONTIER v0.3 model engineering workflow (missing baseline/post-train eval, distillation, full export hashes, v2 receipt check). |

### 2.3 Scaffolding Only / Missing

| Feature | Current State | Required Action in v0.3 |
|---|---|---|
| Knowledge distillation pipeline | **Absent** (no `distill.py`) | Build real teacher/student distillation (`xeno_frontier/distill.py`) with temperature-scaled KL + hard CE, tokenizer & logit alignment validation, teacher vs baseline vs distilled comparison. |
| Hardware & CUDA runtime detector | **Absent** (inline `torch.cuda.is_available()` only) | Add `xeno_frontier/hardware.py` (CPU, RAM, OS, software versions, CUDA/nvcc/nvidia-smi probe, `sm_XX`, `select_precision()`, live RSS/VRAM telemetry). |
| Hybrid architecture & optional MoE | **Scaffolding only** (`inspect_hf_config` reports `layer_types`; `custom_attention: True` raises) | Add `xeno_frontier/hybrid.py` with `HybridBackboneWrapper`, isolated opt-in `SparseTopKMoELayer` (zero-init residual gate for exact initial parity), configurable inference backend registry, and parity checker. |
| Frontier ↔ XENO optimization bridge | **Missing** (only `v7.py` called in `train_lora.py`) | Add `xeno_frontier/optimizations.py` & `xeno_frontier/benchmark.py` connecting XV7, SplitZip BF16/FP8, AdaCode, ZipSlab, Nibble-12b, DeltaNet, LastKV, HKV-L4, and runtime-gated CUDA bridge. |
| Dedicated v0.3 Colab T4 notebook | **Missing** | Create `notebooks/XENO_FRONTIER_V03_COLAB.ipynb` covering all 12 required steps targeting `sm_75` with graceful CPU fallback. |

### 2.4 Actually Tested (Pre-v0.3)

| Test Suite | Coverage | Execution Environment |
|---|---|---|
| `tests/test_xeno_frontier_spec.py` | Spec validation, HF config parsing, JSONL digest | Lightweight CI (`numpy pytest cryptography`) |
| `tests/test_xeno_frontier_v02.py` | Starter/eval dataset integrity, dedup, split, masking, grading, config parsing, mocked inspector | Lightweight CI |
| `tests/test_xeno_frontier_e2e.py` | Ed25519 sign/verify/tamper/pin, synthetic trainer e2e (skipped in lightweight CI when `torch` absent) | Receipt tests in CI; ML test requires `torch`/`peft`/`transformers` |
| `tests/test_zipkv.c`, `tests/test_zipkv.py` | SplitZip BF16/FP8, AdaCode, ZipSlab, Nibble-12b CPU parity | CI (C + Python) |
| `tests/test_deltanet.py`, `tests/test_lastkv.py`, `tests/test_hkv_tier.py` | Standalone CPU module tests | CI / local CPU |

### 2.5 Unverified (Pre-v0.3)

| Target | Reason Unverified at `34cae22` | v0.3 Plan |
|---|---|---|
| `HuggingFaceTB/SmolLM2-135M-Instruct` (`12fd25f77366fa6b3b4b768ec3050bf629380bac`) | No v0.3 training/resume/distill/export run recorded | Execute real CPU end-to-end pipeline in Step 7 (load → eval → LoRA train → checkpoint resume → distill → XENO bench → export → receipt verify) |
| `Qwen/Qwen2.5-0.5B-Instruct` (`7ae557604adf67be50417f59c2c2f167def9a775`) | Previously metadata-inspected only via HF Hub API; never loaded/executed | Execute real CPU load, baseline eval, LoRA training, export, and receipt verification in Step 7 |
| `Qwen/Qwen3.5-35B-A3B-Base` | Metadata-only inspection via `configs/xeno_frontier_hybrid.yaml`; too large for 15 GiB CPU VM | Remains `unverified` for weight execution on this host |
| `core/cuda/xeno_zipkv_cuda.cu` (`sm_75` BF16 fix, PR #107) | No NVIDIA T4 / CUDA GPU in this CI/devbox environment | Remains `unverified_no_gpu` until run on real T4 (`sm_75`) via `notebooks/XENO_FRONTIER_V03_COLAB.ipynb` |
| `benchmarks/xeno_zipkv_cuda_bridge.cu` & `bench_t4_tok_s_vs_baseline.py` (PR #110) | No NVIDIA T4 / CUDA GPU in this CI/devbox environment | Remains `unverified_no_gpu`; runtime detector honestly reports `unverified_no_gpu` |
| `xeno_frontier` tokenizer compatibility (`SmolLM2` vs `Qwen2.5`) | Not checked before v0.3 | Verify rejection (`49152` vs `151936`) via `DistillationCompatibilityError` |

---

## 3. Known Technical Constraints

1. **Lightweight CI Job:** `.github/workflows/ci.yml` installs only `numpy pytest cryptography` (no `torch`, `transformers`, `peft`, `pyyaml`). All core `xeno_frontier` modules must remain importable with stdlib only (lazy-import ML/YAML/NumPy dependencies), and heavy unit tests must gate with `skipUnless` / `importorskip`.
2. **Ecosystem Parity:** Shared `xeno <-> xeno-osfs` files and `ABI 0x00040101u` (`core/xpv4/xl_v04_bucket_xpv4.h`) must remain untouched.
3. **No Paid GPU / No Fabricated Numbers:** This VM is CPU-only (`4` cores, `15 GiB` RAM). CUDA performance must never be reported as verified without a physical GPU.
4. **No Committed Weights or Secrets:** `.xeno`, `.safetensors`, `.bin`, `.pt`, private keys, and `runs/` must never be committed to git.
