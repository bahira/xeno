# XENO ecosystem roadmap

This roadmap separates verified capabilities from research targets. A green CI means the checks in that workflow pass; it does not imply production readiness or independent replication of every published benchmark.

## Top 10 priorities

1. **Reproducible CI** — GCC/Clang builds, sanitizers, deterministic fixtures, and retained machine-readable reports for every satellite repository.
2. **Reference parity** — compare codec outputs, tensor metadata, and numerical kernels against independent reference implementations.
3. **Real-model validation** — publish model-level storage, load-time, peak-RAM, throughput, and quality measurements with exact model revisions and commands.
4. **Codec quality gates** — keep lossy Q6/Q8 experiments out of inference paths until held-out perplexity and task-quality regressions meet explicit acceptance thresholds.
5. **GGUF interoperability** — maintain lossless sidecar roundtrips and test metadata/tensor alignment, corruption handling, and multiple real GGUF variants.
6. **XPv4 robustness** — validate exact top-M results against exhaustive oracles across distributions, dimensions, expert counts, tie cases, and adversarial bounds.
7. **JEPA implementation honesty** — distinguish the implemented Python predictor and XPv4 world-memory engine from the not-yet-implemented native C JEPA predictor.
8. **GPU reproducibility** — provide Colab T4 notebooks with pinned target architecture, correctness assertions, hardware/software manifests, and downloadable raw outputs (JEPA and core CUDA validation notebooks now committed).
9. **Stable developer experience** — versioned APIs, install/build instructions, minimal examples, and compatibility matrices.
10. **Research-grade reporting** — archive raw logs, hardware/software manifests, seeds, confidence intervals, negative results, and limitations.

## Current known blockers

| Area | Verified state | Next action |
|---|---|---|
| XENO core (bahira/xeno) | Existing CI, `ppl.yml`, `lean.yml`, XPv4 INT8 pre-filter + out-of-core `XPv4Mmap` (`xpv4_mmap_parity` + `xeno_fuzz_standalone` under ASAN/UBSAN), `VocabHorizon` Python bindings, private FWHT exact search (`ortho_seed` in `xeno-xpv4-mcp` & `XPv4PrivateIndex`), `XenoExactKVHead`, and multi-shard `attach_xnt_model` verified; this roadmap is a planning document, not a new benchmark result. | Keep the core as the canonical source of truth, run T4 real-model GPU validation, and extend layer-wise/MoE T4 offload + `xeno` unified CLI. |
| XL (bahira/xeno-lang) | Pages deployment workflow was changed to use a run-and-attempt-specific artifact name. The first run after the change completed successfully. | Monitor the other CI jobs from the same commit and ensure later Pages runs remain green. |
| JEPA (bahira/xeno-jepa) | Python two-layer predictor (`XenoJepaPredictor`) and native XPv4 world-memory engine exist; native C on `xeno-jepa` `main` includes BF16-input / FP32-weight two-layer forward with GELU (scalar + AVX2), inference-only native `xeno_jepa_sigreg_bf16`, and Python-to-C forward dispatch with PyTorch fallback (oracle-tested under ASan/UBSan). Native training/gradients remain unimplemented (PyTorch keeps differentiable `sigreg_loss`). Colab T4 / GB10 notebooks are published; fresh GPU result receipts remain `unverified` until executed on GPU hardware. | Execute/archive T4 & GB10 GPU receipts; keep native training/gradients explicitly out of scope until designed. |
| llama.cpp (bahira/xeno-llamacpp) | Lossless GGUF sidecar is the usable path documented today. Q6/Q8 quality measurements are not suitable for inference; no upstream ggml registration patch exists. | Improve quantization design and quality before attempting runtime registration. |
| XPv4 MoE (bahira/xpv4-moe-d128) | Synthetic exact top-64 benchmark (`8/8` experts exact, `34.1 ms` vs `896.2 ms`) and `XPv4 MoE D=128 CI` workflow (GCC/Clang strict validation + sanitizers) are live and passing. | Broaden adversarial/real-router oracle tests and validate on trained MoE routing traces. |

## Acceptance gates

- **Correctness:** exact byte equality for lossless formats; numerical tolerances stated per kernel; exhaustive oracle agreement for exact pruning.
- **Quality:** publish perplexity and task metrics on held-out data; no inference claim based only on weight cosine similarity.
- **Performance:** compare against a named baseline on the same hardware, with warm-up, repeated trials, variance, and end-to-end measurements.
- **Reproducibility:** pinned dependencies, model/tokenizer revisions, seeds, hardware details, scripts, and raw outputs.
- **Release:** versioned artifacts, changelog, license, security contact, and a tested installation path.

## Non-goals until gates pass

- Do not claim native C JEPA support before its implementation and tests exist.
- Do not advertise XENO Q6/Q8 as inference-ready while the measured perplexity regression remains severe.
- Do not call synthetic XPv4 results proof of performance on a trained MoE model.
- Do not call the GGUF sidecar compressed-domain inference; it is a lossless storage/transfer path that restores the original GGUF.
