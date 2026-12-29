# XENO-FRONTIER

Hybrid general-model engineering platform for XENO (`v0.3.0`).

**Status:** verified CPU end-to-end pipeline (`SmolLM2-135M-Instruct` train/resume/distill + `Qwen2.5-0.5B-Instruct` LoRA run + XENO CPU optimizations + v2 Ed25519 receipts). CUDA/T4 (`sm_75`) kernels remain `unverified_no_gpu` on CPU-only hosts.

## Modules
- `hardware.py` — runtime CPU/CUDA probe, software versions, live RAM/VRAM telemetry, safe precision resolver (`auto|bf16|fp16|fp32`).
- `spec.py` — validated config contracts (`general`, `general-v0.2`, `general-v0.3`, `DistillationSpec`, `HybridSpec`).
- `dataset.py` — strict JSONL chat-SFT loader, SHA-256 deduplication, deterministic split, zero-overlap leakage gate, assistant-only masking.
- `train_lora.py` — reproducible PEFT/LoRA runner with checkpoint save & resume, merged export, lossless XV7A-v2 archive, `export_hashes`, and v2 Ed25519 receipts.
- `distill.py` — real teacher/student knowledge distillation (`T² * KL + CE`) with tokenizer & logit alignment validation.
- `hybrid.py` — `HybridBackboneWrapper`, isolated opt-in zero-init `SparseTopKMoELayer`, backend parity checker.
- `optimizations.py` & `benchmark.py` — bridges XV7, SplitZip BF16/FP8, AdaCode, ZipSlab, Nibble-12b/BnB, DeltaNet, LastKV, HKV-L4, and runtime-gated CUDA probe.
- `eval_suite.py` — loss, perplexity, rubric accuracy, exact match, TTFT, tok/s, model & KV-cache memory, numerical deviation.
- `receipts.py` — v1/v2 domain-separated Ed25519 envelopes with secret-leak guard and CLI verifier.

## Commands

```bash
# Stdlib + lightweight tests (no torch required)
PYTHONPATH=. python3 -m unittest tests/test_xeno_frontier_spec.py tests/test_xeno_frontier_v02.py tests/test_xeno_frontier_v03.py -v

# Full ML + XENO test suite
PYTHONPATH=.:xeno_py pytest tests/test_xeno_frontier_spec.py tests/test_xeno_frontier_v02.py tests/test_xeno_frontier_e2e.py tests/test_xeno_frontier_v03.py tests/test_zipkv.py tests/test_deltanet.py tests/test_lastkv.py tests/test_hkv_tier.py -v

# LoRA training (supports --resume-from-checkpoint, --export-merged, --precision auto|bf16|fp16|fp32)
python3 -m xeno_frontier.train_lora \
  --config configs/xeno_frontier_v03_smol135m.yaml \
  --dataset xeno_frontier/data/sft_starter_v02.jsonl \
  --eval-dataset xeno_frontier/data/eval_bench_v02.jsonl \
  --output-dir runs/smol135m-v03

# Real teacher/student distillation
python3 -m xeno_frontier.distill \
  --teacher-model-id HuggingFaceTB/SmolLM2-135M-Instruct \
  --teacher-adapter-dir runs/smol135m-v03/final-adapter \
  --student-model-id HuggingFaceTB/SmolLM2-135M-Instruct \
  --dataset xeno_frontier/data/sft_starter_v02.jsonl \
  --eval-dataset xeno_frontier/data/eval_bench_v02.jsonl \
  --output-dir runs/smol135m-distill

# Independent XENO optimization benchmarks (CPU vs GPU separated)
python3 -m xeno_frontier.benchmark \
  --model-id HuggingFaceTB/SmolLM2-135M-Instruct \
  --revision 12fd25f77366fa6b3b4b768ec3050bf629380bac \
  --output runs/bench_smol135m.json --sign-receipt

# Verify Ed25519 receipt
python3 -m xeno_frontier.receipts verify runs/smol135m-v03/final-adapter/xeno_run_receipt.json
```

## Documentation
- [`docs/FRONTIER_V03_AUDIT.md`](../docs/FRONTIER_V03_AUDIT.md) — audit of PRs `#98`/`#103`/`#105`/`#107`/`#110`
- [`docs/FRONTIER_V03_ARCHITECTURE.md`](../docs/FRONTIER_V03_ARCHITECTURE.md) — v0.3 architecture
- [`docs/FRONTIER_V03_BENCHMARKS.md`](../docs/FRONTIER_V03_BENCHMARKS.md) — measured CPU benchmarks & GPU `unverified_no_gpu` report
- [`notebooks/XENO_FRONTIER_V03_COLAB.ipynb`](../notebooks/XENO_FRONTIER_V03_COLAB.ipynb) — 12-step Colab T4 (`sm_75`) notebook