# Survey - bahira GitHub repos (read-only harvest)

Survey date: 2026-12-19. Account: `bahira`. Method: `gh` CLI (authenticated), README first, then docs/ and a sample of key source files. Nothing was executed or downloaded; every number below is **repo-published** (README, docs or committed output) and the file it comes from is named.

State convention: **active** = pushed within 72 h of the survey date; **stale** = older push; **archived** = `isArchived` true. All 12 repos are unarchived. Pushes were read with `gh repo view --json pushedAt,isArchived`.

Scope note: only the 12 listed repos were read. Docs inside them that describe other repos (e.g. SpearVM's `docs/goal/survey-xeno-family.md`, xeno-lang's `docs/XPv4_CONTEXT.md`) are treated as in-scope text, not as additional repos surveyed.

---

### experiments - Python, last push 2026-12-19
- Purpose: a reproducible CPU-laptop laboratory for XENO weight compression, XPv4 attention indexing, Plato's Key latent transfer, plus one-file science experiments (finance, control, physics, biology) - every number from a real run, negative results kept.
- State: active.
- What exists: `README.md`; `docs/CODEX.md` (56 KB generated codex), `docs/feed.json` + `docs/feed.schema.json` + `docs/index.html` (static dashboard), `docs/NEGATIVE-RESULTS.md`, `docs/INDEX.md`, `docs/MASTER.md`, `docs/PARTICIPATE.md`, `docs/check_feed.py`, `docs/marginals.py`, `docs/gen_chart.py`, `docs/gen_master.py`, per-experiment reports (`I-*.md`, `J-*.md`, `M-*.md`, `G-*.md`, ...); `science/` (~50 self-contained experiments, e.g. `j52_dos_spinglass.py`, `j55_twin_selectivity.py`, `j31_les_turbulence.py`, `r1_lid.py`); `tools/` (`feed_query.py`, `repro_check.py`, `build_codex.py`, `ecosystem.py`, `spec_crosscheck.py`, `tensor_stats.py`); `bench/` (`e07_weight_compression.py`, `e08_ratio_invariance.py`, `i04_zipnn_baseline.py`, `n09_ratio_model.py`); `plato/` (`m06_plato_real_d.py`, `plato_crossfamily.py`, `plato_braimmri.py`, `c/`); `xpv4/` (`xp_d128_gqa.c` 51 KB, `make_bin.py`, committed QKV `.npz`); `tests/` (`test_feed.py`, `test_ecosystem.py`); `.github/workflows/` with `ci.yml`, `bench.yml`, `plato.yml`, `xpv4.yml`; `colab/`, `notebooks/`.
- Reusable pieces:
  - `docs/feed.schema.json` + `docs/index.html` + `tools/feed_query.py` + `docs/check_feed.py`: a backend-free experiment registry - one JSON feed, a static dashboard that polls it, a dependency-free query tool, and a CI validator (schema, ids, domains/agents, report files, README links).
  - `tools/repro_check.py`: re-runs a science script locally and diffs it against the CI capture with timing tokens masked and optional `--rtol/--atol`; exit 0/1/2 - a ready-made local-vs-CI comparator.
  - `.github/workflows/bench.yml` dispatch pattern: heavy scripts run on free runners and their stdout is committed under `docs/bench/actions/<script>.txt` (`repeats` input for noisy runners, `args` for env assignments).
  - `science/*.py`: the one-file experiment template (seeded, self-contained, report next to it).
  - `xpv4/xp_d128_gqa.c` + committed QKV npz + sha256-checked regeneration: a real-data harness for a C attention index.
  - `docs/NEGATIVE-RESULTS.md`: a consolidated negative-results ledger format (French), each row claim/measured/verdict/proof.
- Measured claims (repo-published, `README.md` headline table): XENO bf16 ratio 0.6664 vs zstd-19 0.7714 and lzma-9 0.7078 on Qwen2.5-0.5B; ZipNN baseline 0.6661 @ 296 MB/s; XPv4 argmax 4/16 int8 -> 16/16 with FP32 rerank (5.6x); XPv4 long context cos 0.994773 stable at T=2048..8960, cost 6.6 -> 9.9 ms; Plato same-family cos 0.9968 / top-8 99.8%, cross-family -0.003 -> 0.854; flow matching energy 0.0057 vs 0.236; Heston closed 8.6378 vs MC 8.6698 +/- 0.018; spin-glass exact at 28 qubits, 6.1 GB peak; Lorenz-96 Koopman cos 0.996 but no speedup; twin selectivity x10.6. `docs/CODEX.md` summary: 93 experiments in the feed, 10 domains; XENO ratio model predicts 11 sources within 0.0011; XPv4 speedup 1.0x (T=2048) -> 3.0x (T=8960).
- Negative results / dead ends (`README.md`, `docs/NEGATIVE-RESULTS.md`): dual-bound pruning 6.8-16.6x slower than brute force; LES grid convergence non-monotone; XPv4 pure int8 stays at 4/16; J-03 factorized pruning all REJECT rows; J-06 FMM only 1.0x at D=64; J-16 RADIANCE opens 48.4% blocks vs the 6.3% claimed; J-18 local KRR loses ~10x to an MLP; J-26 FBA lift is +3.0% not +60%; J-27 CRISPR exact but slower than brute force; J-31 LES criteria FAIL (2.099% retained > 1%, 1.763 ms > 1 ms); J-32 protein loop loses to 1-NN; J-33 40-qubit logZ not exact; I-06 L3-vs-DRAM claim not confirmed; K=16 top-K shortlist gives 0/16 on a second dataset.
- Harvest idea: adopt the feed schema + static dashboard + `check_feed.py`/`marginals.py` as the capstone's experiment registry, and `repro_check.py` as the local-vs-CI gate for its numbers.

### brainlab - Python, last push 2026-12-19
- Purpose: an "honesty lab" around results on Qwen2.5-0.5B (CPU): certified eval gate, power tables, controls, abliteration/weight surgery, Plato's Key transfer - every result a validated JSON artifact.
- State: active.
- What exists: `gate.py`, `calib_gate.py`, `power.py`, `controls.py`, `artifacts.py`, `report.py`, `plato_key_real.py`, `transfer.py`, `ablate.py`, `xpv4_index.py`, `kernel_local.py`, `omp_rff.py`, `plato_adjoint.py`, `gibbs_pauli.py`, `sparse_qsim.py`, `text_corpus.py`, `repro.ps1`; `sft/` (`extract_logs.py`, `analyze.py`, `train_lora.py`, `PLAN.md`); `docs/` (`REPORT.md` 27 KB generated, `FINDINGS.md`, `STATUS.md`, `PLAN-TOP10.md`, `TOP25-TOP50.md`, `XENO-OSFS-WINDOWS.md`, `PROMPTS-SYNTHESIS.md`); `artifacts/` (36 JSON files); `tests_*.py`; `.github/workflows/ci.yml` (fast + kernels jobs, models job manual).
- Reusable pieces:
  - `artifacts.py` + `report.py`: results are validated JSON artifacts and `docs/REPORT.md` is generated from them, never hand-written - a reusable evidence pipeline.
  - `gate.py`: certified pairwise eval gate (exact integer margin certificate via omega-inference, paired-bootstrap fallback, noise never certified).
  - `calib_gate.py`: calibration harness scoring certificate vs bootstrap against a known effect (coverage/abstention/false positives).
  - `power.py`: McNemar exact power table ("how many prompts to detect this effect").
  - `controls.py`: noise floor, dimension-permutation control, bit-for-bit determinism.
  - `xpv4_index.py`: compact exact index over ~1M keys - dual box/ball bounds, outward rounding, masked queries, certified e^-28 softmax tail, byte-histogram lnZ bracket, Neff, kernel-covariance gradient, exact top-k. Self-contained (~200 lines, numpy only).
  - `plato_key_real.py` + `transfer.py`: orthogonal rotation+scale fit between hidden states with identity and random-rotation controls, square or rectangular.
- Measured claims (repo-published, `README.md` / `docs/REPORT.md` / `docs/FINDINGS.md`): 36 artifacts, 36 valid; certified gate precision 100% when it fires (1 error in 800), abstention 25-40%; paired bootstrap coverage 88.8% at n=8 vs a 95% target (under-covers); power 0.1%/1.1% at 8 prompts for 20%/30% effects, 83.8% at 40 prompts/20%; Q8 `pshufb` vs `i32gather` 1.48x bit-identical (0.66 -> 0.98 Gweight/s); XENO_Q6 relative L2 10.96%/35.80% vs 2.19%/3.49% for 6-bit per-block at equal budget; local corpus 20 conversations / 454 messages / 203,216 tokens.
- Negative results / dead ends: `ablate-layer23-null` - real weight edit (2.88%/3.29% Frobenius) yet refusal unchanged 0.875 -> 0.875 and ppl 4.629 -> 4.626; XENO_Q6 is not a Q6 (bit allocation, not the escape path); local kernel ridge loses to global ridge on a spiral (global uncomputable at 1M points); bootstrap under-coverage at small n is reported as a limit.
- Harvest idea: lift `xpv4_index.py` into the capstone as its exact retrieval core, and adopt the artifact -> generated-report discipline so every capstone claim is traceable to a JSON run record.

### omega-inference - Python, last push 2026-12-16
- Purpose: pure-Python reference implementations of exact integer decision certificates, bounded ensemble early stopping and adaptive categorical sampling, with machine-checkable guarantees (Apache-2.0, on PyPI).
- State: active (3 days).
- What exists: `src/omega_inference/core.py` (28 KB: `AffineModel`, `Certificate`, `certify`/`verify`, `acquire` with fixed/impact/greedy strategies, `erasure_resistant`, `expert_argmax`, `certified_topk`, `cdf_cert`, `support_cert`, `envelope_sample`/`EnvelopeSampler`), `src/omega_inference/dyadic.py` (OCH1 head format), `tests/`; `benchmarks/` (`repro_manifest.py`, `freivalds_verify.py`, `kulisch_numpy.py`, `topk_real.py`, `decode_tps.py`, `real_model_*.py`, `xl/`, `data/`); `bench-results/` (committed raw CI output); `docs/research.md` (experiment ledger), `docs/goal/M*.md` (one note per experiment), `docs/PUBLICATION.md`; `papers/` (3 LaTeX+PDF papers); `demo/` (browser WASM CDF verifier); `examples/` (`on_device_exact_sampling.py`, `chat_compare.py`); `notebooks/`; `CHANGELOG.md`, `RELEASE_CHECKLIST.md`, `RELATED_WORK.md`.
- Reusable pieces:
  - `core.py` certificate pattern: a `Certificate` dataclass + `verify()` that re-checks itself against the model - cheap, portable exactness.
  - `core.py` margin table: exact int arithmetic with an optional numpy int64 fast path guarded by a proven overflow bound (identical results).
  - `acquire`: adaptive observation through a callback, retained/invalidated reads, erasure resistance.
  - `envelope_sample`/`EnvelopeSampler`: exact integer-weight sampling law under envelopes with a shared CDF.
  - `dyadic.py`: OCH1 (`magic | V | H | int32 e[V] | int32 mb[V] | int16 m[V*H]`) where `w = m*2^e` dequantizes exactly in float64 - a quantized head the certificate can prove directly.
  - `benchmarks/repro_manifest.py`: re-checks 25 headline claims against committed raw outputs and exits 1 on any stale doc number - a doc-drift gate.
  - `benchmarks/core_microbench.py --baseline --check`: CI gate on deterministic counters (reads/evals), never on timings.
- Measured claims (repo-published, `README.md` / `docs/research.md`): 23 unit tests pass; manifest 25/25; certified top-1 on the real Qwen2.5-0.5B head exact with 0 expert evaluations, 22 ms/token; certified top-k 22/31/31 ms (k=1/10/100) at K=1 vs 190/468/400 ms at K=8; OCH1 head 8.04e-6 relative L2 vs 9.36e-3 for the 11-bit head; exact sampler chi2 14.9 (runner) / 18.7 at 200k draws vs critical 28.9/42.4; GGUF Q8_0 head exact, 0.55% L2; decode tok/s float 6.98 / certified 7.09 / dense int 5.90; XL margin table 167-177x over pure Python (11-29x over numpy); full-vocabulary Kulisch argmax exact in 2,133 s (450 s with numpy buckets); certificate proof rate 15/24 at S*Sx=2^22, 18/24 at 2^24, winner = float64 argmax 24/24.
- Negative results / dead ends: center-ball bound gains no shard and costs 6-30x; speculative decoding rejected (verifier evaluates every shard per draft); int64 batching only 1.10-1.14x; exact BLAS at B=1 is 0.08x (1 GB limb conversions); weight-only envelopes prune 0 of 151,936 tokens; the LFM3-1.7B certificate is blocked (`KeyError: 'linear_attention'`); small synthetic-head timings moved 11-35x between runs and are declared non-citable.
- Harvest idea: port `certified_topk` + the OCH1 dyadic head into any sampling/decoding path the capstone needs, and reuse `repro_manifest.py`'s pattern to pin every headline number in the capstone docs.

### kernel-forge - Python, last push 2026-12-15
- Purpose: certified minimax kernels in a bytecode VM - Chebyshev proposal, exact rational Bernstein-hull certificates over the whole input range, three interchangeable VM semantics, exact bucket accumulation.
- State: stale (4 days; small, self-contained project).
- What exists: `kernelforge/interval.py`, `minimax.py`, `bernstein.py`, `expr.py`, `vm.py`, `audit.py`, `exact.py`, `__init__.py`; `demo.py`; `tests/test_kernel.py` (11 tests); `docs/MEASURED.md`; `pyproject.toml`.
- Reusable pieces:
  - `kernelforge/bernstein.py`: `hull()` - exact Bernstein control points with degree elevation; a rigorous sup-norm bound with no interval dependency problem. Also `_exp_series`/`_erf_series` with closed-form remainder terms.
  - `kernelforge/interval.py`: rational intervals and rigorous power-series enclosures (`exp`, `erf`, `log`, `sqrt`, `tanh`, `gelu`).
  - `kernelforge/vm.py`: the same bytecode run under float64, `Fraction` and interval semantics - a differential-testing pattern for math kernels.
  - `kernelforge/exact.py`: exact accumulation by exponent buckets (associative, order independent).
- Measured claims (repo-published, `docs/MEASURED.md`): erf on [0,2], degree 14 - Bernstein certificate 2.683e-10 vs plain interval 5.911e-01 vs measured max 2.468e-10; composite `exp(-x*x)*erf(x/2)` - propagated certificate 1.985e-06, float path within 1.6 ulps of exact bytecode, measured error 7.263e-09; exact accumulation - naive sum takes 24 distinct values over 50 orderings, exact takes 1; 11 tests pass.
- Negative results / dead ends: only `exp` and `erf` have the tight Bernstein certificate (other kernels fall back to the loose subdivision bound, 9 orders worse); the Chebyshev proposal is near-minimax, not minimax; pure-Python VM speed is not a goal; nothing GPU or against a production kernel library.
- Harvest idea: reuse the three-semantics VM as a differential oracle for any fast-math kernel the capstone ships, and the Bernstein hull as the certificate that an approximation is within a provable bound.

### SpearVM - Python (with C kernels), last push 2026-12-18
- Purpose: a small CPU-only numerical runtime in C and Python - SIMD transcendental kernels, tiled GEMM, fused attention, MiniGPT variants, BPE tokenizer, training recipe, mmap checkpoint container, portable x64 JIT (PyPI `spur-math`).
- State: active.
- What exists: `src/spur_kernels.c` (84 KB), `src/spur.c`, `src/spur_posix.c`, `src/spear_ledger_v2.c`; `spur_math/` (32 modules incl. `transformer.py` 37 KB, `margins.py`, `certify.py`, `exact.py`, `checkpoint.py`, `gguf.py`, `gguf_sidecar.py`, `xnt.py`, `safetensors.py`, `sampling.py`, `support_cert.py`, `stats.py`, `spectral.py`, `counters.py`, `kv8.py`, `photon.py`, `linear_attn.py`, `spec_decode.py`, `activations.py`, `certified.py`, `bf16_codec.py`, `quality.py`, `shortlist.py`, `moe.py`, `graph.py`, `fwht.py`, `train.py`, `tokenizer.py`, `nn.py`, `_jit.py`); `tests/` (~55 files incl. `test_margins.py`, `test_checkpoint.py`, `test_stats.py`, `test_gguf.py`); `docs/` (`MINI-GPT.md`, `HALL_OF_FAME.md`, `USECASES.md`, `BENCH_ENCODER_E2E.md`, `AUDIT-F32-TRAINING.md`, `CHAMPIONS_SUPERSPEAR.md`, `goal/findings.md` + `survey-*.md` + `mapping.md` + `combos.md`); `examples/` (14 bench scripts); `Makefile`; `build_package.py`; `CHAMPIONS.md`.
- Reusable pieces:
  - `spur_math/margins.py`: exact integer margin certificates with a re-checkable `verify()` and a `certify_box`/`acquire` API - small and dependency-free.
  - `spur_math/checkpoint.py`: CRC32 mmap checkpoint container (64-byte header, JSON index, zero-copy `np.memmap` views, corruption/truncation detection).
  - `spur_math/certify.py`: exact rational intervals, erf series enclosure, Bernstein-hull certificate.
  - `spur_math/exact.py`: exponent-bucket exact sums/dots + Freivalds check.
  - `spur_math/xnt.py`: XNT1 container read/write with zero-copy mmap (interop with the xeno shard format).
  - `spur_math/stats.py`: paired sign-flip permutation, Haar orthogonal null, Holm-Bonferroni, Wilson CI, exact McNemar.
  - `spur_math/counters.py`: CI gate on deterministic counters instead of timings.
  - `docs/goal/findings.md`: a worked template for cross-ecosystem technique synthesis (survey -> mapping -> ranked combos -> measured prototypes with residual risks).
- Measured claims (repo-published, `README.md` and `docs/goal/findings.md`): fused C attention 6.59x forward and 12.94x cached decode vs numpy; linear attention 25.53x vs numpy, C scan 1432x; KV cache 1.10x/1.26x/1.69x/2.86x at ctx 32/64/128/256; RoPE sliding-window cache 6.55x; GQA/MQA KV cache 2x/4x smaller; int8 KV 3.56x smaller with 75% certified argmax and 0 disagreements; BPE encode 1486 kB/s (84x naive scan); 0.1M-param char-LM quality rows (e.g. softmax 2.8056 vs linear 3.6037); ~1M-param bench 6262 tok/s at 12 steps; CI 381 passed / 2 skipped (findings.md).
- Negative results / dead ends: speculative decoding loses (0.57x/0.43x/0.24x uncached, 0.37x/0.28x/0.16x cached) even with a better draft; MLA latent cache is a memory win with no CPU speed win (51.0 ms full vs 55.4/56.7 absorbed); trained MLA bases do not beat fixed ones at this budget; linear layers dominate loss in hybrid stacks; int8 KV is numpy-only, not wired into inference; bf16 storage/GEMM/backward unimplemented because no `avx512_bf16` hardware exists to verify them; PHOTON full hierarchy has a slower forward (28.4 vs 18.6 ms).
- Harvest idea: reuse `checkpoint.py` + `margins.py` + `stats.py` as the capstone's small utility layer, and `docs/goal/findings.md` as the structural template for the capstone synthesis document.

### superspear - TypeScript, last push 2026-12-18
- Purpose: SPEAR - symbolic regression (seeded GP + NSGA-II Pareto selection) that discovers closed-form math kernels and exports them as WASM / MISRA-C99 (CUDA) / PyTorch, with a per-kernel audit ledger (npm `spear-kernels`).
- State: active.
- What exists: `src/lib/spear/` (`engine.ts` 53 KB, `loop.ts` 44 KB, `presets.ts`, `wasm.ts`, `ledger.ts`, `heritage.ts`, `xpv4-index.ts`, `math-utils.ts`, `tasks/`); `ledger/` (92 per-kernel JSON records); `packages/spear-kernels/` (published npm package); `spear-rs/` (Rust runtime); `c99/` (standalone translation units); `validation/` (`kv_multiscale.py`, `kv_real_validate.py`, `gelu_swap_perplexity.py`, `kv-multiscale-results.json`, `kv_policy_generated.py`, `gelu_policy_generated.py`); `integrations/` (3DSPEAR shader kit, PySR comparison); `scripts/`; `docs/`; `PAPER.md`; `RESEARCH-REFERENCE.md` (36 KB); `spear-hall-of-fame.json` (1.5 MB generated bundle); `LAUNCH_POST.md`; `RELEASE_NOTES.md`; `wasm-smoke.test.ts`.
- Reusable pieces:
  - Ledger record schema, one JSON per task (`ledger/a_weighting.json` is a concrete sample): `taskId`, `metric`, `holdout`, `level`, `formula`, `seed`, `iteration`, `speed` (formulaCost/exactCost/measured harness), and the full expression `tree` (o/c/v/n AST). A ready data format for an audited kernel catalog.
  - `src/lib/spear/ledger.ts`: the single-writer ledger pattern - per-task files are the source of truth, one generated compatibility bundle is rebuilt atomically.
  - `PAPER.md` methodology: four difficulty regimes (R1-R4), triple-backend parity pipeline with denominator floor/clamp rails, and explicit withdrawal of invalid solver speedups.
  - `validation/`: real-model KV-cache policy and GELU-swap checks against actual attention traces.
  - `c99/` exports + `wasm.ts` codegen: three-backend parity as a CI invariant.
- Measured claims (repo-published, `README.md` / `PAPER.md`): 111 tasks registered, 92 audited kernels, 61 solved MSE < 1e-30 (44 exactly 0), 56 validated fast slots, 36 faster in the ALU/SFU cost model; MISRA-C lint 100%; WASM<->C parity <= 1e-3 (1e-4 default); KV policy retains 80.31% of future attention mass vs H2O 80.20% and StreamingLLM 80.07% (oracle 90.85%, 72 layer-prompt samples); WASM replacement of SiLU 2.12x and GELU 2.32x per element, full FFN block 10.2% faster.
- Negative results / dead ends: swapping distilgpt2's fused GELU for the discovered form raises perplexity by 0.56 and lowers CPU throughput 9.2%; ONNX Runtime's fused erf-GELU is 10.2 ns/elem vs 20.3 for the algebraic chain (0.50x); the ACES hand-fit resisted 8000 iterations; Bessel-family tasks resist current depths; earlier Gaussian-CDF x1840 and Kerr x185 solver speedups were withdrawn as strawman comparisons (`PAPER.md` 4.3). The `a_weighting` record also shows an audited kernel whose measured speedup is 0.9747 - i.e. slower than the exact reference, kept in the ledger.
- Harvest idea: adopt the ledger JSON schema for the capstone's kernel catalog and `PAPER.md`'s R1-R4 regime taxonomy + withdrawal discipline when writing capstone claims.

### xeno-lang - Python, last push 2026-12-15
- Purpose: XL - a small, statically shaped, AI-native language with tensor shapes in the type system that compiles to C99, with SIMD/AVX2 and CUDA/WGSL codegen and a 77-kernel parity/benchmark suite (pip `xl-lang`).
- State: stale (4 days; the largest codebase in this set).
- What exists: `xlc.py` (136 KB compiler), `xlc_gpu.py` (44 KB), `runtime/` (`xl_runtime.h`, `xl_v04.h`); `lib/` (`xeno.xl` codec, `xpv4.xl` exact retrieval, `tensor.xl`, `autodiff.xl`, `spear.xl`, `xl.c`, `xl.h`, `xenopy.py`, `xpv4py.py`, `build_libxl.py`); `bench/` (`kernels.xl` 77 kernels, `cref.c`, `asm_kernels.c`, `run_bench.py`, `verify_codex.py`, `fuzz_smoke.py`); `tests/`; `docs/` (`VERIFIED.md`, `RESULTS_50.md`, `LANGUAGE.md`, `API.md`, `XPv4_CONTEXT.md`, `INFERENCE.md`, `PLATO_XL.md`, `CI.md`, `HF_TINY1M.md`, `v1.0/` GPU docs, `codegraph/`, `goal/`, `audits/`, `plans/`, `showcase/`); `examples/`; `dist/`.
- Reusable pieces:
  - `lib/xpv4.xl` + `lib/xpv4py.py`: exact top-k retrieval with branch-and-bound page pruning - proven f64 AABB bound that includes the f32 dot rounding error (Higham), M61 hashing, Hamming sketch, IVF reorder + index mapping.
  - `lib/xeno.xl`: 9-bit block weight codec (bf16 exponent byte per 8 weights) with an explicit absolute-error bound.
  - `docs/VERIFIED.md`: a claim registry format - exact command, exact output, and an explicit "Not verified" section (this is the discipline, not just the numbers).
  - `bench/run_bench.py` + `bench/cref.c`: parity + benchmark harness against an independent C reference.
  - `docs/XPv4_CONTEXT.md`: a worked cross-repo analysis of where a box bound prunes and why layout, not bound tightness, decides.
- Measured claims (repo-published, `README.md` / `docs/VERIFIED.md` / `docs/XPv4_CONTEXT.md`): 77 kernels, 0 parity failures; 65 compiler tests; 5.69x geomean vs C -O2 (75/77 win) and 1.61x at equal flags; attention_f32 14.73x, gemm_f32 19.05x, softmax_f32 8.63x vs -O2; HF tiny1m max abs err 6.91414e-06, cosine 0.999999940; T4 GPU elementwise max diff 4.8e-07 and 118-122x vs CPU; XPv4 on Qwen keys: 16/16 argmax matches, 0% prune on contiguous pages, 65% after k-means clustering; prepared IVF top-k 2.60x wall clock vs flat scan (0.88x unclustered); Python binding 21x vs numpy only with an ideal IVF layout.
- Negative results / dead ends (`docs/VERIFIED.md`, `docs/XPv4_CONTEXT.md`): the local "Not verified" list is explicit (ASan/UBSan impossible on MinGW, clang absent, GPU targets only generated as text locally, ARM/NEON untested, full benchmark not re-measured); AABB never prunes on contiguous pages even at 16 rows/page (high-D box corner ~sqrt(D) too loose); the unclustered prepared index is slower than a flat scan; WebGPU reduction stays 23-37x behind CPU (single workgroup); the 3-kernel asm comparison is indicative only; `test_spear` shows XL slower at -O2 (0.73-0.89x) even though much faster at its own flags.
- Harvest idea: port `lib/xpv4.xl`/`xpv4py.py` as a bit-exact oracle for the capstone retrieval index, and copy the `VERIFIED.md` registry discipline (claims, commands, outputs, explicit unknowns).

### xeno-papers - Jupyter Notebook (documents), last push 2026-12-15
- Purpose: the written record of XENO - the Codex v2.0 monograph, the v3.0 GPU addendum, and the T4 re-run journal with its archived notebook.
- State: stale (documents only; no code).
- What exists: `XENO_PAPER_CODEX_v2.md` (40 KB), `XENO_PAPER_CODEX_v3.md` (15 KB), `XENO_T4_RERUN_2026-12-04.md` (6 KB), `notebooks/XENOCLEAN_T4_2026-12-04.ipynb`.
- Reusable pieces: the T4 re-run journal format - a table of `Codex v3.0 number | re-run number | reading`, an explicit section "Écarts à ne pas masquer" (discrepancies not hidden), and the note that exactness gates reproduce while throughput does not. Also the Codex chapters themselves as design notes on tANS, bucket-factored IEEE-754, Kulisch, W^X JIT and SIGSEGV arenas.
- Measured claims (repo-published, `XENO_T4_RERUN_2026-12-04.md`, Tesla T4): tANS-11 ratio 47.64% with `memcmp == 0` PASS, decode 0.52 GiB/s 1T / 0.71 GiB/s OMP; Kulisch cancellation `3.140625` exact; `__dp4a` down_proj Run1==Run2 and max|dy| 8.181e-08 vs FP64; Top7-3Bit GPU 0.209 ms, 222.17 GB/s VRAM (320.38 GB/s BF16 eff.); eager Qwen FP16 24.7 tok/s vs XENO Top15-4Bit 17.9 tok/s (Exact 68/68, -24.7% VRAM); CUDA-graph XENO 148.1 / 13,566.4 / 15,356.0 tok/s at B=1/512/1024; Hölder KV pruning 97.50% pruned with 100% recall, 1.582 -> 0.096 ms (x16.48); XENO-WAVE 3D 98.61% pruned, 24.3 MiB, x55.67, `memcmp == 0`; SIGSEGV arena 500/500 exact at 80.7 us/fault. Codex v2 also reports a negative: AVX2 rANS **encoding** degrades 134.2 -> 90.6 MiB/s because the renormalization loop breaks SIMD lockstep.
- Negative results / dead ends: the eager XENO inference throughput did not reproduce (17.9 vs 27.44 tok/s, -35%, cause not isolated); the notebook does not replay the whole v3 campaign (no FP16 CUDA-graph baseline, no B=256, no INT8 engine); some numbers are data-dependent random draws.
- Harvest idea: reuse the re-run journal format as the capstone's results-verification appendix, and mine the Codex chapters for the exact BF16/tANS/Kulisch design notes before re-implementing anything.

### xeno-bench - Python, last push 2026-12-15
- Purpose: reproducible benchmarks of XENO against zlib/lzma/FFV1/x264-style baselines on real corpora, plus an honest list of what is missing.
- State: stale (small utility repo).
- What exists: `bench_py.py`, `bench_js.mjs`, `bench_video.py`, `player.py`, `xeno_decode.js`, `data/screen.mp4`, `web/points.bf16`, `web/points.xv7`.
- Reusable pieces:
  - `xeno_decode.js`: dependency-free XENO v7 BF16 block decoder with progressive tiers (`T0` exponents-only preview, `T1` skip exceptions, `T2` bit-exact); writes F32 bits straight into a `Uint32Array` view (no per-element float conversion) and can reuse the output buffer across decodes.
  - `bench_py.py`: the harness asserts the roundtrip is bit-exact (`memcmp == 0`) before printing any ratio - "exact before timing" as a habit.
  - Vendored real data (`data/screen.mp4`, `web/points.{bf16,xv7}`) so the benches run offline.
- Measured claims (repo-published, `README.md`): gaussian BF16 XENO 66.17% vs zlib-9 79.46% vs lzma 71.76%; uniform random 100.05% (raw escape); screen video 3.60% of raw vs FFV1 16.2%; web point cloud T2 577 KiB (75.1% of BF16), T1/T2 exact, T0 cos 1.00000 maxErr 1.15e-4, T2 vs raw convert 0.64x; screen.mp4 640x480: 9.17%, enc 28.4 ms, dec 20.0 ms, EXACT.
- Negative results / dead ends: the honest missing list - real model corpora (Qwen2.5-0.5B, Llama-3.2-1B), end-to-end perplexity for Q6/Q8 (notebook cell never executed), a public 3DGS/ScanNet/Mixamo shootout, GPU benchmarks (no GPU).
- Harvest idea: reuse the progressive-tier decoder design in the capstone's weight loader (preview while decoding, exact when done) and copy the exact-before-timing harness shape.

### xeno-exact-numerics - C, last push 2026-12-15
- Purpose: exact, associative and verifiable BF16 arithmetic - bucket factoring, Kulisch accumulation, dual-blind matmul and Freivalds-verified inference, as 40 small C prototypes.
- State: stale (research prototypes).
- What exists: `usecases/xeno_bucket/` (`README.md`, `xeno_bucket_common.h`, `bucket1.c`-`bucket4.c`) and `usecases/xeno_plusultra/` (`README.md`, `plus_ultra1.c`-`plus_ultra4.c`).
- Reusable pieces: the bucket-factoring identity (BF16 = exact 9-bit integer mantissa x 2^e, so a dot product is a sum of exact int64 bucket terms - associative and order independent); the dual-blind matmul protocol (server computes without seeing exponents, returns 392 B); Freivalds verification over GF(2^61-1); the AVX2 `vpmaddwd` BF16 GEMV with zero float instructions.
- Measured claims (repo-published, `README.md` and the two sub-READMEs): 1T == 8T bit-identical; cancellation `+1e18, 3.141593, -1e18` sums to `3.141593` where f32 gives `-4.08e13`; AVX2 GEMV `|y - gt| = 0.00e+00`; exponent-space meta-learning MSE 1.81 -> 9.84e-30; Freivalds failure probability 2^-61; all 20+20 prototype runs RC=0.
- Negative results / dead ends: bucket representation costs memory and integer ALU work - slower than plain BF16 on a bandwidth-bound CPU unless exactness/verifiability is the point; exactness holds over BF16 inputs only; prototypes are not hardened. Real port bugs are documented (FMA contraction caused a false FAIL in `bucket4.c` #19; a Linux `jb` displacement copied from the Windows variant hung `plus_ultra4`; two Windows ModRM encodings were wrong; MinGW `aligned_alloc`).
- Harvest idea: port the bucket accumulator as the capstone's exact-dot path, and use dual-blind + Freivalds as the verification story wherever compute is outsourced or untrusted.

### Vaektor - C, last push 2026-12-18
- Purpose: SE(3) exponential/logarithm maps in Float64 - JavaScript, C99 and freestanding WASM (experimental).
- State: active.
- What exists: `release/` (`vaektor.c`, `vaektor.h`, `index.mjs`, `index.cjs`, `index.d.ts`, `vaektor_noalloc.cjs`, `vaektor.wasm`, `native_test.c`, `test_edge.cjs`, `test_invalid.cjs`, `test_jacobian.mjs`, `test_pi_pose.cjs`, `test_stress.cjs`, `test_contract.mjs`, `fair_bench.cjs`, `fair-results.json`, `validate_bench.cjs`, `REPORT-v3.5..v3.10.md`); `originals/` (complete history v0.6 -> v3.10, SPEAR-Lie32, PRIMEBORNE); `consumer/` (TypeScript ESM/CJS examples); `media/`; `CODEX.md` (18 KB full reference); `AUDIT.md`; `SHA256SUMS` (293 archived files); `vaektor-3.11.0.tgz`.
- Reusable pieces: `release/vaektor.c` + `vaektor.h` - a small dependency-free SE(3) exp/log plus 6x6 left Jacobian and its inverse, with series expansions near singular angles and deterministic half-turn sign handling; the API surface in `index.d.ts` (`exp`, `log`, `expBatch`, `logBatch`, `expInto`, `logInto`, `jacobian`, `jacobianInverse`); `AUDIT.md`'s 10 indispensable + 10 complement checklist (each item with its verification or its scope); the archive discipline (`SHA256SUMS` + `originals/` by version).
- Measured claims (repo-published, `README.md` / `AUDIT.md` / `CODEX.md`): SE(3) pose codec 7x smaller with 0.0042 deg max error; geodesic S^3 filter 9.01 -> 1.87 deg RMS; 16,384 comparisons and all regression suites pass on the Clang 24 WASM rebuild; audit 10/10 indispensable and 10/10 complements delivered; benchmark numbers are single-machine and indicative only.
- Negative results / dead ends: explicitly experimental, not production-certified; at exactly theta = pi the logarithm is non-unique and JS vs C may return different but pose-equivalent coordinates; **UNLICENSED - all rights reserved**, which is a hard constraint on code reuse.
- Harvest idea: reuse the math (exp/log/Jacobian identities, series cutoffs, half-turn rules) as a reference for any 3D/robotics component of the capstone - but the license forbids copying the code, so re-derive from `CODEX.md`; `AUDIT.md` is a good reusable audit checklist.

### unicross - no language, last push 2026-12-15
- Purpose: nothing yet - the README is just `# unicross` (10 bytes).
- State: stale (empty scaffold).
- What exists: `README.md` (10 bytes) and `.github/workflows/community.yml` (400 bytes).
- Reusable pieces: `community.yml` - a repo delegates its community automation to a central workflow (`uses: bahira/.github/.github/workflows/community.yml@main`) instead of copying YAML into every repo; a reusable org-level CI pattern.
- Measured claims: none.
- Negative results / dead ends: there is no code at all - do not expect anything here.
- Harvest idea: only the centralized-workflow pattern is harvestable; nothing else.

---

## Top harvestable (ranked)

1. **brainlab - `xpv4_index.py`.** A compact, self-contained exact top-k / lnZ index (dual box/ball bounds, outward rounding, masked queries, certified e^-28 tail, Neff, gradient). It is the single most directly reusable algorithm in the account and needs only numpy.
2. **omega-inference - `src/omega_inference/core.py` + `dyadic.py` + `benchmarks/repro_manifest.py`.** Exact integer certificates with self-verifying certificates, an exactly-dequantizable head format (OCH1), and a doc-drift gate that fails CI when a headline number goes stale.
3. **SpearVM - `spur_math/checkpoint.py` + `spur_math/margins.py` + `spur_math/stats.py`.** Three small, tested, dependency-light utilities: a CRC32 mmap checkpoint container, exact margin certificates, and honest statistics - the capstone's utility layer without reinventing it.
4. **experiments - `docs/feed.schema.json` + `tools/feed_query.py` + `docs/check_feed.py` + `tools/repro_check.py`.** A backend-free experiment registry with validator and a local-vs-CI output comparator; process infrastructure that scales to any number of capstone experiments.
5. **kernel-forge - `kernelforge/bernstein.py` + `kernelforge/vm.py`.** Exact Bernstein-hull sup-norm certificates (immune to the interval dependency problem) plus one bytecode executed under float/exact/interval semantics - a ready differential oracle for any shipped approximation.

Residual notes for the harvester: Vaektor is UNLICENSED (math readable, code not reusable); experiments/brainlab/SpearVM/superspear/xeno-lang docs are a mix of French and English; several repos document absolute paths and private codecs in their scripts, so code often needs adaptation rather than direct import.

---

## Socratic review (by the orchestrator)

- **Q: What exactly did you verify?** A: READMEs, docs and sampled sources of the 12
  in-scope repos; every number attributed to its file; nothing executed.
- **Q: What would falsify this?** A: a top-5 anchor path that does not exist, or a
  number contradicting its source.
- **Q: Which number comes from a run and which from text?** A: none from a run here -
  all repo-published, marked as such.
- **Q: What did you not check?** A: large docs read in slices, numbers not re-run;
  Vaektor is UNLICENSED so its code is flagged not reusable.
- **Resolution:** ACCEPTED. The orchestrator checked 8 anchor paths of the top-5 via
  the GitHub API - all exist: `kernel-forge/kernelforge/{bernstein,vm}.py`,
  `omega-inference/src/omega_inference/{core,dyadic}.py`,
  `omega-inference/benchmarks/repro_manifest.py`, `SpearVM/spur_math/{margins,checkpoint}.py`,
  `experiments/tools/repro_check.py`.
