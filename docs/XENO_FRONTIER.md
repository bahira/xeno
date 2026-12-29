# XENO-FRONTIER — Hybrid General Model Roadmap

**Status:** v0.2 pipeline implemented and smoke-verified on CPU (`SmolLM2-135M-Instruct`); no frontier model has been trained.

## Strategy
- Hybrid origin: begin from an upstream open-weight causal LM; investigate XENO-native architecture separately.
- General-purpose bilingual/multilingual objective (`general`, `general-v0.2`).
- Frontier ambition is a target to measure, not a capability claim.
- Keep upstream weights/runtime as the reference until every XENO substitution passes parity and quality gates.

## Verified Backbones (HF Hub API, `gated=false`, `has_chat_template=true`)
| Model | Pinned Revision | Architecture | Key Dimensions | License |
|---|---|---|---|---|
| `Qwen/Qwen3.5-35B-A3B-Base` | `0f0813072d2358973511097385626f21fcb6d422` | `Qwen3_5MoeForConditionalGeneration` (`config_source: text_config`) | 40 layers (`30 linear_attention` + `10 full_attention`), hidden `2048`, vocab `248320`, max_pos `262144` | `apache-2.0` |
| `Qwen/Qwen2.5-0.5B-Instruct` | `7ae557604adf67be50417f59c2c2f167def9a775` | `Qwen2ForCausalLM` (`config_source: root`) | 24 layers, hidden `896`, vocab `151936`, max_pos `32768` | `apache-2.0` |
| `HuggingFaceTB/SmolLM2-135M-Instruct` | `12fd25f77366fa6b3b4b768ec3050bf629380bac` | `LlamaForCausalLM` (`config_source: root`) | 30 layers, hidden `576`, vocab `49152`, max_pos `8192` | `apache-2.0` |

Do not enable `trust_remote_code` implicitly. `Qwen3.5-35B-A3B-Base` is not a Tesla T4 training target; use `configs/xeno_frontier_smol135m.yaml` (CPU/T4 smoke) or `configs/xeno_frontier_qwen25_05b.yaml` (T4 pilot).

## Modules (`xeno_frontier/` v0.2.0)
- `xeno_frontier/spec.py`: validated model/training contract (`general`, `general-v0.2`, nested `text_config`, `ForConditionalGeneration`, hybrid `layer_types_summary`).
- `xeno_frontier/inspect_checkpoint.py`: stdlib `urllib` HF Hub inspector (resolves SHA, license, gated, chat template without downloading weights; `--local` uses `AutoConfig`).
- `xeno_frontier/dataset.py`: legacy `text` validator + v0.2 `messages` schema validation, SHA-256 deduplication, deterministic split, zero-overlap gate, assistant-only `-100` masking, and `PadSFTCollator`.
- `xeno_frontier/eval_suite.py`: deterministic grading (`exact_answer`, `must_contain_all`, `json_fields`), token-weighted perplexity, greedy task accuracy, and before/after delta comparison.
- `xeno_frontier/receipts.py`: domain-separated Ed25519 receipt envelopes (`xeno-frontier-receipt/v1`, raw 32-byte base64 keys, zero PEM headers) with tamper/key-pin verification.
- `xeno_frontier/train_lora.py`: CPU/CUDA LoRA runner (`transformers` v4/v5 compat), zero-overlap gate, before/after eval, packed XENO v7 lossless BF16 adapter roundtrip (`XV7A-v2-packed`), and Ed25519 receipt output.

## Starter & Held-Out Datasets (MIT, original bilingual FR/EN)
- `xeno_frontier/data/sft_starter_v02.jsonl`: 48 rows (16 `reasoning`, 16 `coding`, 16 `language`), SHA-256 `3a4f9769de1026c809eaa27809e94477728013d4f4b5fdaadde89676ea12ec45`.
- `xeno_frontier/data/eval_bench_v02.jsonl`: 15 strictly disjoint held-out rows (5/domain) with deterministic `eval` specs, SHA-256 `0678f296304a17f844068ffe12ff23f901229423eec06025f0d617b561178037`.

Dataset validation does not establish broad capability, decontamination against external benchmarks, or production readiness.

## Smoke Run Verification (`SmolLM2-135M-Instruct`, CPU `float32`, 24 steps)
Observed from `configs/xeno_frontier_smol135m.yaml` on `main@b39bf75` (`wall_time_s=112.256`, `train_runtime_s=42.96`, trainable `921,600 / 135,436,608` = `0.6805%`):

| Metric | Before | After | Delta |
|---|---:|---:|---:|
| `eval_loss` (84 assistant tokens, 15 items) | `2.890988` | `2.286306` | `-0.604682` (`loss_improved: true`) |
| `perplexity` | `18.011088` | `9.838527` | `-8.172561` |
| `task_accuracy` (greedy, 15 items) | `0.466667` (`7/15`) | `0.533333` (`8/15`) | `+0.066666` (`coding 5/5`, `language 2/5`, `reasoning 0/5 -> 1/5`) |
| Trainer `eval_loss` (steps 8 / 16 / 24) | — | `1.769` → `1.723` → `1.706` | — |
| XENO v7 BF16 adapter (`XV7A-v2-packed`, 240 tensors) | `1,843,200` B raw | `1,312,780` B (`1,343,416` B file) | `ratio=0.712229`, `v7_bit_exact: true` |
| Ed25519 receipt | — | `valid: true` (`ephemeral_key: true`) | `sha256: 39454d20…ae064cc` |

Ephemeral Ed25519 keys guarantee envelope integrity/non-malleability; long-term provenance requires pinning an external signing key via `--signing-key-env`.

## Integration Gates
| Component | Role | Required gate |
|---|---|---|
| XENO lossless codec | checkpoint/adapter archive | bit-exact round trip + independent hash |
| CRC32C / Freivalds / Lazarus | integrity | fault injection; no silent corruption |
| XVM | execution | output parity + memory/latency benchmark |
| SPEAR kernels | tensor acceleration | numerical parity + end-to-end speedup |
| custom attention / quantization | later optimization | predeclared quality tolerance on broad evaluations |

Lossless BF16 storage is not lossy quantization. Report effective bits, exceptions, error distribution, and task-level quality separately.

## v0.3 Status (`feature/frontier-v03`, `xeno_frontier v0.3.0`)
XENO-FRONTIER v0.3 extends the v0.2 smoke harness with:
- Full audit of PRs `#98`/`#103`/`#105`/`#107`/`#110`: [`docs/FRONTIER_V03_AUDIT.md`](FRONTIER_V03_AUDIT.md)
- Technical architecture (training, resume, distillation, hybrid/MoE, optimization bridge, v2 receipts): [`docs/FRONTIER_V03_ARCHITECTURE.md`](FRONTIER_V03_ARCHITECTURE.md)
- Measured CPU benchmarks & compatibility (`SmolLM2-135M-Instruct` train/resume/distill + `Qwen2.5-0.5B-Instruct` LoRA run + XENO optimizations; GPU `unverified_no_gpu`): [`docs/FRONTIER_V03_BENCHMARKS.md`](FRONTIER_V03_BENCHMARKS.md)
- 12-step Colab T4 (`sm_75`) notebook: [`notebooks/XENO_FRONTIER_V03_COLAB.ipynb`](../notebooks/XENO_FRONTIER_V03_COLAB.ipynb)
- Test suite: [`tests/test_xeno_frontier_v03.py`](../tests/test_xeno_frontier_v03.py) (`93/93` passed in full ML venv; `38` ran / `0` failed / `5` skipped cleanly in lightweight CI mode)

## Next Milestones
1. Execute `notebooks/XENO_FRONTIER_V03_COLAB.ipynb` on a physical NVIDIA T4 (`sm_75`) to verify FP16 training and CUDA bridge benchmarks (`unverified_no_gpu` → `verified_gpu`).
2. Scale licensed multilingual SFT corpus and broaden held-out evaluation suite.
3. Run pinned-key long-run training for `configs/xeno_frontier_v03_qwen25_05b.yaml`.
4. Evaluate `Qwen/Qwen3.5-35B-A3B-Base` on multi-GPU hardware only with documented compute/recovery plan.
