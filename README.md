# XENO — Bit-Exact Lossless BF16 Compression & Compressed-Domain Compute

[![CI](https://github.com/bahira/xeno/actions/workflows/ci.yml/badge.svg)](https://github.com/bahira/xeno/actions/workflows/ci.yml)
[![XENO-SPEAR CI](https://github.com/bahira/xeno/actions/workflows/ci-xeno-spear.yml/badge.svg)](https://github.com/bahira/xeno/actions/workflows/ci-xeno-spear.yml)
[![PyPI](https://img.shields.io/pypi/v/xenocodec.svg)](https://pypi.org/project/xenocodec/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25122211.svg)](https://doi.org/10.5281/zenodo.25122211)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Canonical repository: **`https://github.com/bahira/xeno`** (successor to `bahira/xeno-2765`) · Interactive hub & proof ledger: **[`https://bahira.github.io/xeno/`](https://bahira.github.io/xeno/)**

XENO is a lossless `BF16` codec and compressed-domain compute toolkit written in C99 with `AVX2`/`AVX-512` and standalone `CUDA` (`sm_75+`) paths. It stores and streams `BF16` tensors bit-exactly (`memcmp == 0`) while exposing compressed layouts directly to inference, retrieval, and exact-arithmetic kernels.

---

## Architecture & Components

| Component | Path / Artifact | Role |
| :--- | :--- | :--- |
| **C99 / SIMD Core** | `core/`, `CMakeLists.txt` | Lossless `BF16` codecs, `XENO-SIMD v7` (`vpshufb`), `XENO-CPU v6` (`tANS`), and `24` CTest suites (`ASAN`/`UBSAN` audited, incl. `xpv4_mmap_parity`) |
| **XPv4 Exact Pruning & Mmap** | `core/xeno_xpv4.h`, `core/xeno_xpv4_mmap.h`, `bench_repro.sh` | Dual-bound (`UB_box` / `UB_ball`) pruning, 4-row unrolled `INT8` pre-filter (`2.09x` at 1M), and 4 KiB-paged out-of-core `.xpv4` mmap |
| **CUDA Kernels** | `core/cuda/` | 6 standalone `sm_75+` kernels validated on Tesla T4 |
| **`xenocodec` (PyPI)** | `pip install xenocodec` | Published Python distribution for lossless `BF16` storage (`pack_bf16_storage` / `.xnt` container) |
| **`xeno_py` (In-Repo Bindings)** | `xeno_py/` | In-repo Python/PyTorch extension: `XPv4Index` (`prefilter="auto"`), `XPv4Mmap`, `VectorDB`, `XenoInfLinear`, and streaming `.xnt` loader |
| **CLI & Model Tools** | `cli/`, `qwen4_xnt.py`, `scripts/` | `.xnt` packer/unpacker, multi-shard `attach_xnt_model` (cold compressed + hot MoE experts), and `SHA-256` shard verification |

> **Distribution distinction (`xenocodec` vs `xeno_py`):** `xenocodec` is the published PyPI package for standalone `BF16` packing/unpacking, whereas `xeno_py` is the in-repo native extension providing PyTorch integration and zero-disk `mmap` `.xnt` streaming. See `docs/BUILD.md` for build instructions and dependencies.

---

## Measured & Verified Results

| Benchmark / Model | Measured Result | Verification Method |
| :--- | :--- | :--- |
| **`Qwen4-35B-A3B` (MoE, 33 shards)** | `113.65 GB` -> `75.38 GB` (`66.32%` storage) | Per-tensor `SHA-256` + `memcmp == 0` across 33/33 shards ([`ichibanm/Qwen4-35B-A3B-XENO`](https://huggingface.co/ichibanm/Qwen4-35B-A3B-XENO)) |
| **`Qwen2.5-0.5B` (`BF16`, dense)** | `66.40%` storage (`942 -> 626 MiB`), `72.54%` live RAM | `290/290` tensors verified `memcmp == 0` |
| **`Qwen2.5-0.5B-Instruct` PPL vs GGUF** | XENO sidecar `663 MB` with **PPL = `fp16` (`14.4849`)** vs `q4_k_m` (`15.00`) / `q2_k` (`16.52`) | [RESULTS_LLAMACPP_VS_XENO.md](benchmarks/RESULTS_LLAMACPP_VS_XENO.md) ([`ppl.yml` CI](https://github.com/bahira/xeno/actions/runs/49299917132)) |
| **XPv4 `INT8` Pre-Filter & `XPv4Mmap`** | Clustered 262K: `0.827 ms` locally (`0.19 ms/q` / `107.6x` on CI AVX-512) · Diffuse 1M: `2.09x` (x86) & `4.34x` (AppleClang scalar) · Mmap 1M/2M: `314x` RAM cut (`0.88`/`1.75 MiB`), `0` misses | [RESULTS_XPV4_INT8_MMAP.md](benchmarks/RESULTS_XPV4_INT8_MMAP.md) ([`CI` #49556611856](https://github.com/bahira/xeno/actions/runs/49556611856)) |
| **Multi-Shard `attach_xnt_model`** | `71.71%` live linear RAM (`Mode 0x07`), `hot_modules` dense, `0` SHA-256 mismatches | `tests/test_xeno_inf.py` (`exact_check=True`) |
| **C99 Core & Python Suites** | `8/8` `ci.yml` jobs (`asan-ubsan` 4/4, `macos-scalar`, Python `3.10–3.12`) + `5/5` `ci-xeno-spear.yml` jobs (`ctest` + `71` local Python tests) | [`ci.yml` #49556611856](https://github.com/bahira/xeno/actions/runs/49556611856) · [`spear` #49556611438](https://github.com/bahira/xeno/actions/runs/49556611438) |
| **Formal proofs (`proofs/AegisV10.lean`)** | Decoder invariants (slack, AABB-L2, obstacle, nulling, `1T==8T` fold, Mersenne `2^61-1` and 48-bit `rANS` reciprocal division) type-check | [`lean.yml` CI](https://github.com/bahira/xeno/actions/runs/49173785450), Lean v4.36.0 pinned in `proofs/lean-toolchain` |

---

## Quickstart & Reproducibility

### 1. Install PyPI Codec
```bash
pip install xenocodec
```

### 2. Run Local Reproducibility Scripts
```bash
bash bench_repro.sh
python benchmarks/bench_xpv4_int8_mmap_repro.py
```
**What `bench_repro.sh` actually reproduces:** It compiles and runs **three XPv4 pruning benchmarks** and **one Python codec round-trip test**. It does **not** download or re-benchmark the 33-shard `Qwen4-35B-A3B` checkpoint (use `scripts/verify_all_shards.py` against [`ichibanm/Qwen4-35B-A3B-XENO`](https://huggingface.co/ichibanm/Qwen4-35B-A3B-XENO) to verify Hugging Face shards sequentially with ~3 GB peak disk).

---

## Scope, Compatibility & Honest Limits

- **Lossless vs Lossy:** `BF16` payloads round-trip bit-exactly (`memcmp == 0`). It does not quantize, abliterate, or alter model weights.
- **Container Compatibility:** `.xnt` (`XNT1`) is XENO's native container and is not directly readable by stock `vLLM`, `SGLang`, or `ExLlamaV3` without streaming via `load_xnt_into_model()` or unpacking back to `.safetensors` (`python qwen4_xnt.py unpack --shards 1-33`).
- **CPU & GPU Support:** `x86_64` (`AVX2`/`AVX-512`) is the optimized CPU path; `Arm64` runs via a bit-exact scalar fallback (`NEON` not yet implemented, full CTest suite is `x86_64`-only). Standalone `CUDA` kernels (`sm_75+`) were benchmarked on Tesla T4; newer architectures such as `sm_121` are not covered by published runs.
- **Negative Controls:** Spectral pruning on `lm_head` weights measured at `0.91x` (slower than baseline) and is documented as a negative result.

---

## Satellite Ecosystem & Support

- **Canonical Core:** [`bahira/xeno`](https://github.com/bahira/xeno)
- **AI-Native Compiler (`XL`):** [`bahira/xeno-lang`](https://github.com/bahira/xeno-lang)
- **Symbolic Kernels & MCP:** [`bahira/superspear`](https://github.com/bahira/superspear)
- **llama.cpp Integration:** [`bahira/xeno-llamacpp`](https://github.com/bahira/xeno-llamacpp)
- **Audit CLI:** [`bahira/xeno-audit-cli`](https://github.com/bahira/xeno-audit-cli)
- **Sponsorship & Engineering Audits:** [Ko-fi (`ko-fi.com/bahira`)](https://ko-fi.com/bahira)

## Reproducible GPU validation

The [Tesla T4 Colab notebook](papers/notebooks/XENO_T4_REPRODUCIBILITY.ipynb) rebuilds the CUDA targets for `sm_75`, runs three standalone correctness/performance probes, and exports raw logs plus a hardware/software manifest. See [ROADMAP.md](ROADMAP.md) for the prioritized top-10 plan, verified implementation status, blockers, and release acceptance gates.

## License & Citation

Released under the [MIT License](LICENSE). If you use XENO in research, cite DOI [`10.5281/zenodo.25122211`](https://doi.org/10.5281/zenodo.25122211).
