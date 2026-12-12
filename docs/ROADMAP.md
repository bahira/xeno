# Roadmap

This roadmap follows the project's one rule (`CONTRIBUTING.md`): **every number
is measured, and every claim says what it does not cover.** Items are labelled:

- **[measured]** — a number exists in a results file or test in this repo.
- **[built]** — the code exists and passes tests, but no external comparison
  has been run.
- **[not measured]** — planned work. No number is claimed, and none should be
  quoted until it is in a `RESULTS_*.md`.

Current release: `0.9.1` (`CHANGELOG.md`, `pyproject.toml`).

---

## Done

### XPv4 exact vector search

- **[measured]** Exact top-k search with pruning: `0.129 ms` at 1M vectors
  (`1,085×`) in the Codex v8.0 suite (`README.md`, "XPv4 Codex v8.0" row).
- **[measured]** On clustered data, 10-15× at 99.9 % pruned; on isotropic data
  only 0.58-1.23× (`benchmarks/RESULTS_XPV4_NATIVE_MINGW.md`, summarised in
  `CHANGELOG.md`). The honest boundary: pruning pays on clustered data, not on
  isotropic data.
- **[measured]** INT8 pre-filter with exact re-rank on FP32 survivors:
  400/400 exact vs the FP32 top-k, 1.50× at N=1M (min over runs), 3.56× fewer
  key bytes (`CHANGELOG.md`, `tests/test_topk_i8.c`). **This is in the
  `Unreleased` section, not yet in a published version**; it is opt-in and the
  default memory is unchanged unless the tier is built.

### Packaging and archival

- **[measured]** PyPI package `xenocodec` `0.9.1` (sdist + win_amd64 wheel,
  `CHANGELOG.md` 0.9.1).
- **[built]** Compressed HF model `ichibanm/Qwen4-35B-A3B-XENO` (33/33 shards,
  referenced in `index.html` and `README.md`).
- **[built]** Zenodo archive of the release (`CITATION.cff`). *Caveat: the DOI
  recorded in `CITATION.cff` differs from the badge in `README.md`; reconcile
  them before citing.*
- **[measured]** CI: full CTest suite and the Python suite pass on the
  maintained platforms (`docs/NEXT_STEPS_PLAN.md`, 2026-12-12 snapshot).

### Core codec

- **[measured]** BF16 storage `66.40 %`, live RAM `72.54 %`, 290/290 real
  tensors `memcmp == 0` on Qwen2.5-0.5B (`README.md`).
- **[measured]** `.xnt` streaming loader, bit-exact with SHA-256 checks
  (`README.md`, `CHANGELOG.md` 0.9.0).

---

## Next (prioritized)

### P0 - Reproducibility

- **Dockerfile** - **[not measured]** There is no Dockerfile in the repository
  today. Goal: one command reproduces the C build, CTest and the Python tests
  on a clean machine.
- **SHA-256 manifest for the HF shards** - **[not measured]** The 33-shard
  sweep is in progress with 0 mismatches so far (`docs/NEXT_STEPS_PLAN.md`),
  but no published manifest exists yet. Goal: a checksum file next to the HF
  release so a download can be verified independently.

### P1 - Robustness

- **ASAN/UBSAN in CI** - **[measured]** already run on Linux for the XPv4 and
  CTest suites (`README.md`); keep it and extend coverage to new code.
- **macOS CI** - **[not measured]** No `macos-latest` job exists. The Python
  build uses `-mavx2 -mbmi2 -mfma` and would fail as-is on Apple Silicon
  (`docs/NEXT_STEPS_PLAN.md`); the arm64 scalar fallback must be validated
  first. No macOS benchmark is claimed.

### P2 - Community and trust docs

- **[built]** This roadmap, `SECURITY.md`, `CODE_OF_CONDUCT.md`. Docs are not a
  measurement; they make the existing numbers easier to audit.

### P3 - External comparisons

- **Benchmarks vs references** - **[not measured]** No head-to-head has been
  run against `llama.cpp`/GGUF as a compression baseline or against
  `bitnet.cpp`. What exists is a `llama.cpp` integration with prefill parity
  (`96.9 %`, `README.md`), which is not a compression comparison. Until a
  `RESULTS_*.md` file exists, no ratio or speedup against these projects should
  be claimed.
- **arXiv paper** - **[not measured]** Not submitted. The technical reports in
  `papers/` are the current citable material.

---

## Known limits (not roadmap items, but worth stating)

- x86_64 AVX2/AVX-512 is the optimized path; the full CMake suite is x86-only,
  and NEON is not implemented (`README.md`).
- The CUDA kernels are validated on `sm_75` (Tesla T4), not on newer
  architectures (`README.md`).
- The v7e range decoder is ~0.70 GB/s; further speedup needs a different
  entropy family, not a micro-tune (`docs/NEXT_STEPS_PLAN.md`).
- Open hardware-blocked issues: #10 (Windows ProjFS) and #11 (WGSL GEMV on a
  real GPU) (`docs/NEXT_STEPS_PLAN.md`).
