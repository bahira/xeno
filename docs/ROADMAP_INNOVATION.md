# XENO roadmap: Top 10 / 25 / 50 must-haves

Date: 2026-12-13. Ranking criterion: impact on adoption x feasibility, with the machine
constraints below applied. Status legend: DONE (verified this session or earlier),
PARTIAL (exists but incomplete), NOT DONE, BLOCKED HERE (cannot be done on this machine,
with the reason).

## Machine constraints (why some items are blocked)

| Constraint | Consequence |
|---|---|
| Intel Haswell: AVX2/FMA, **no AVX-512** | AVX-512 VNNI kernels can be compiled/CI-checked, never run here |
| **No GPU** (Intel iGPU only) | all CUDA work is unverifiable locally; T4 notebooks are syntax-validated only |
| ~2 physical cores, shared noisy host | effects under ~10% on the full path are not measurable; use min over runs |
| No lean/lake installed (elan attempt still pending) | Lean 4.36.0 installed on 2026-12-13 (`~/.elan`); proofs can now be type-checked |
| HF access + gated models | only models already cached can be loaded (Qwen2.5-0.5B*) |

## Top 10 - entry blockers

| # | Item | Why it matters | Status |
|---|---|---|---|
| 1 | Streaming full-model loader that fits a 7B on a 16 GiB T4 (layer-wise offload + pinned double buffer) | the single biggest adoption blocker: only per-shard streaming is proven | PARTIAL (`load_xnt_into_model` streams shards; layer offload unverified) |
| 2 | `GGML_TYPE_XENO` in llama.cpp | direct bridge into the whole GGUF ecosystem | NOT DONE (`bahira/xeno-llamacpp` exists, "not implemented yet") |
| 3 | Unified `xeno` CLI (`run`, `convert`, `bench`, `serve`) | one-liner onboarding instead of separate scripts | PARTIAL (`xeno` CLI exists with `pack`/`verify`/`info` only, `bindings/python/xenocodec/cli.py`) |
| 4 | HF `library_name: xeno` backend (registered `XenoForCausalLM`) | models load with plain `AutoModel.from_pretrained` | NOT DONE |
| 5 | Bit-exact parity across model families (Llama-3.2, Mistral, Gemma-2, Phi-3) | only Qwen2.5 290/290 tensors verified so far | NOT DONE |
| 6 | Published equal-quality comparison vs llama.cpp/GGUF (perplexity vs size) | the only honest comparison axis; token/s alone compares engines | PARTIAL (`benchmarks/RESULTS_LLAMACPP_VS_XENO.md`: PPL vs size measured in CI for fp16/q8_0/q6_k/q4_k_m/q2_k; ARC accuracy in CI; task eval still incomplete) |
| 7 | Prebuilt `.xnt` conversions of popular models on the Hub | users should not have to convert anything | PARTIAL (one weight repo published) |
| 8 | Real GPU CI (self-hosted T4 runner or triggered Colab job) | every CUDA path is currently proven only by notebooks | NOT DONE |
| 9 | MoE-aware streaming: hot experts in VRAM, cold ones compressed | Qwen4-35B-A3B has 3B active of 35B - the one design that can run a 35B on 16 GiB | NOT DONE (precursor idea) |
| 10 | 5-minute quickstart + measured FAQ + static docs site | onboarding friction | PARTIAL (README quickstart exists) |

## 11-25 - strong differentiators

| # | Item | Status |
|---|---|---|
| 11 | Compressed KV cache with XPv4 routing (268-byte summary + hot chunks, from `xpv4-kv-router`) | NOT DONE |
| 12 | `xnt-gpu`: GPU decode of `.xnt` verified bit-exact on T4 | PARTIAL (M1 prototype, never run on a GPU) |
| 13 | `xpv4-cuda-d128` compiled and run on a T4 | NOT DONE (COMPILE-UNVERIFIED) |
| 14 | INT8 pre-filter exposed by default where it wins | PARTIAL (opt-in; 1.50x measured at N=1M) |
| 15 | AVX-512 VNNI bounds from `xpv4-avx512` | BLOCKED HERE (no AVX-512; compile-only possible) |
| 16 | Plato's Key alignment for quantized students | PARTIAL (`XENO_PLATO_QUANT_T4.ipynb` written; real-anchor experiment running) |
| 17 | KD-aware requantization pipeline (dequant -> KD -> requant -> ppl eval) | NOT DONE |
| 18 | SHA-256 manifest verified at load time | PARTIAL (`verify_all_shards.py` + `publish_sha256_manifest.py` exist) |
| 19 | `XenoV3Linear` compressed-RAM compute inside vLLM | NOT DONE |
| 20 | Tensor dedup across checkpoints (shared tensors in `.xnt` shards) | NOT DONE |
| 21 | Statistically rigorous bench harness (interleaved runs, min over N, intervals) | PARTIAL (done ad hoc in several benchmarks) |
| 22 | Exact floating-free oracle in tests (Freivalds F_{2^61-1}) | DONE in `xeno-u`; PARTIAL in xeno-2765 |
| 23 | Vocab Horizon as a standalone package (4.59x measured) | PARTIAL (engine only) |
| 24 | WebAssembly decoder (browser demo) | NOT DONE |
| 25 | Multi-platform wheels with prebuilt native code | PARTIAL (`publish-pypi.yml` builds wheels on `ubuntu-latest` only - no Windows/macOS/arm64 wheel; the Windows native build is verified locally; tracked in issue #49) |

## 26-50 - depth and ecosystem

| # | Item | Status |
|---|---|---|
| 26 | Rust bindings | NOT DONE |
| 27 | ONNX export of the decode path | NOT DONE |
| 28 | Drop-in safetensors backend (`load_xnt` as a safetensors-compatible reader) | NOT DONE |
| 29 | Hub integration (`library_name: xeno` metadata + auto-load) | NOT DONE |
| 30 | Dataset-free evaluation suite for the lossless claims | NOT DONE |
| 31 | Perplexity parity harness vs quantized baselines | PARTIAL (`.github/workflows/ppl.yml`: llama.cpp prebuilt + official GGUFs + wikitext-2, fp32 torch reference, ARC accuracy) |
| 32 | NVMe-direct streaming with pinned double buffering | NOT DONE |
| 33 | Multi-GPU sharded loader | NOT DONE |
| 34 | Windows ARM64 build (DGX Spark recipe exists) | BLOCKED HERE (x86 only); PARTIAL (`recipes/dgx-spark`) |
| 35 | NEON Arm64 kernels | NOT DONE (scalar fallback exists, bit-exact) |
| 36 | Mobile decode prototype (Android/iOS) | NOT DONE |
| 37 | Long-context compressed KV cache | NOT DONE |
| 38 | Speculative decoding with a compressed draft (Prompt-Lookup 1.85x on CPU exists) | PARTIAL |
| 39 | Runtime CPU<->GPU switch mid-session | NOT DONE |
| 40 | Weight signing + supply chain (sigstore / minisign) | NOT DONE |
| 41 | libFuzzer fuzzing of the codec | NOT DONE |
| 42 | Differential tests vs the Python reference decoder | PARTIAL (bit-exact checks exist) |
| 43 | Lean proof of the decoder roundtrip (`Init`-only) | DONE (`proofs/AegisV10.lean`: slack, AABB-L2, obstacle, nulling, 1T==8T fold, Mersenne 2^61-1 and the 48-bit rANS reciprocal division all type-checked in CI by `lean.yml`, Lean v4.36.0) |
| 44 | CI benchmarks with regression budgets | NOT DONE |
| 45 | Model-card generator from measurements | NOT DONE |
| 46 | Static docs site | NOT DONE |
| 47 | Colab notebook gallery, syntax-validated in CI | NOT DONE (notebooks exist, not in CI) |
| 48 | Container format versioning + backward compatibility | NOT DONE |
| 49 | Per-tensor CRC at load time | PARTIAL (`verify=True` checks hashes) |
| 50 | Community benchmark leaderboard | NOT DONE |

## Execution log (this session, 2026-12-13)

| Item | What was done | Evidence |
|---|---|---|
| Repo survey | all 50 XPv4/Plato/experiments repos inventoried, shortlist CPU + GPU | `docs/XPv4_REPOS_INTEGRATION_SURVEY.md` |
| #48 | llama.cpp CPU baseline measured (pp128 44.95 t/s max, tg64 15.59 max / 10.21 median, 4 threads, Q4_K_M) | session log; `benchmarks/RESULTS_LLAMACPP_VS_XENO.md` written |
| #47 | notebook gallery syntax check wired into CI | `tests/test_notebooks_syntax.py` (19 notebooks, all code cells compile) |
| #16 | T4 notebook for Plato-key + KD + the two unverified CUDA guests | `papers/notebooks/XENO_PLATO_QUANT_T4.ipynb` |
| Plato key | real-anchor Procrustes experiment (teacher vs 2/4-bit student) | subagent workstream |
| Low-bit | XENO on already-quantized weights (complementary or redundant?) | subagent workstream |

Everything above is limited by the constraints table: the trusting claim is "measured here",
never "proven everywhere".
