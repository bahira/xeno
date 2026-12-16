# XENO v1.0.0 Release Checklist

Target release: `v1.0.0` (2026-12-16)  
Package: `xenocodec`

## 1. CI Gates (Required Green Before Tagging)

- [ ] **Main CI (`.github/workflows/ci.yml`)**:
  - `linux`: CLI (`-Wall`), no-OpenMP Windows-config build, `-Werror` header diagnostics (`xeno_cross.h`, `core/xeno_lib.c`), roundtrip & CLI, Core v7 32 MiB bit-exact, XENO-OS v2/v3 eager & lazy, XL, and AVX2 v7 assembly decoder.
  - `llm-asm`: NASM decoder, BF16/XNF2 loader, upstream non-regression.
  - `windows`: MSYS2 UCRT64 build & roundtrip.
  - `asan-ubsan`: `xpv4_codex_v8_verification`, `xpv4_unprecedented_engines`, `xpv4_topk_i8_exactness`, `xpv4_mmap_parity`, `xeno_fuzz_standalone`.
  - `arm64-neon` (`ubuntu-24.04-arm`): CMake `-DXENO_WARNINGS_AS_ERRORS=ON`, `test_neon_parity` + scalar fallback, Python NEON + `test_vocab_horizon.py` + `xeno_py` wheel.
  - `macos-arm64` (`macos-latest`): CMake OpenMP-off `-DXENO_WARNINGS_AS_ERRORS=ON`, `test_neon_parity` + scalar fallback, `xeno_py` + `xenocodec` wheel smoke.
  - `python` (3.10, 3.11, 3.12): `core/libxeno_xpv4.so` build, pytest suite, demand-chunk `.xnt` microbench (`3.12`), all 3 real-world showcase demos (`examples/showcase/01..03`), and bench regression-budget parser.
- [ ] **Auxiliary CI workflows**:
  - `ci-xeno-spear.yml`, `frontier8-lfm3.yml`, `lean.yml` (if modified) green on release commit.
- [ ] **Version & Docs Hygiene**:
  - `CHANGELOG.md` updated with `[1.0.0] - 2026-12-16`.
  - `pyproject.toml` / `xeno_py/pyproject.toml` versions aligned to `1.0.0`.
  - Annotated git tag `v1.0.0` created on verified release commit.

## 2. PyPI Packaging & Verification (`.github/workflows/publish-pypi.yml`)

- [ ] Dry-run dispatch (`publish_pypi: false`) succeeds across all jobs:
  - `build-sdist`: `python -m build --sdist` + `twine check dist/*` passes.
  - `build-wheels` 4-OS matrix (`cp310`, `cp311`, `cp312`):
    - `ubuntu-latest` (`manylinux` x86_64)
    - `ubuntu-24.04-arm` (`manylinux` aarch64)
    - `macos-latest` (`arm64`, OpenMP off)
    - `windows-latest` (`win_amd64`, OpenMP off)
- [ ] Spot-check wheel install in a clean venv (`pip install xenocodec==1.0.0` from artifact/TestPyPI) and verify import + roundtrip.
- [ ] Production publish dispatch (`publish_pypi: true`) completes via `PYPI_API_TOKEN` / Trusted Publishing.
- [ ] Verify `xenocodec 1.0.0` appears on PyPI with sdist + all 4 OS wheels.

## 3. Hardware-Gated Verification (Manual / GPU / Multi-Model Sign-Off)

- [ ] **CUDA `sm_75` (T4) Standalone Kernels**:
  - `xeno_vocab_horizon.cu`: `0.126 ms`, `50.17x`, `99.79%` pruned on 512-cluster control.
  - `Top7`: `0.209 ms`; `Holder KV`: `19.60x`; `Wave3D`: `61.86x`.
- [ ] **Frontier Wave 2 (10/10 Verified)**:
  - Frontier 8 LFM3: `64/64` argmax / `6,144/6,144` Top-1 exact.
  - Real KV Bridge (`0.5B -> 1.5B`): `86.99%` Top-10 agreement with `0` re-prefill.
  - Pinned H2D Expert Pager: `199.5 MB` streamed in `16.62 MB` VRAM at `11.15 GB/s`.
- [ ] **Post-RoPE Real-KV Pruning (`T=8192`)**:
  - `78.91%` (m18) / `86.33%` (m10) peak-head pruning, `0` false negatives, `max|diff| = 1.49e-8`.
- [ ] **Real-Model & PPL Sanity** (optional manual dispatch):
  - `.github/workflows/real-model.yml` and `.github/workflows/ppl.yml` verified if weights/codec changed.
