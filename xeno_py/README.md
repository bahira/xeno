<div align="center">

# `xeno_py` / `xenocodec`

**Python & PyTorch Bindings for Lossless `BF16` Storage, Out-of-Core `XPv4Mmap`, and Streamed Inference**

[![PyPI](https://img.shields.io/pypi/v/xenocodec?color=3fb950&label=PyPI%20xenocodec)](https://pypi.org/project/xenocodec/)
[![Python](https://img.shields.io/badge/Python-3.9%2B-3776ab?logo=python&logoColor=white)](https://pypi.org/project/xenocodec/)
[![Roundtrip](https://img.shields.io/badge/BF16-memcmp%20%3D%3D%200-3fb950)](#what-it-is-honestly)
[![CI](https://github.com/bahira/xeno/actions/workflows/ci.yml/badge.svg)](https://github.com/bahira/xeno/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](../LICENSE)

**[XENO Root](../README.md)** · **[Interactive Hub](https://bahira.github.io/xeno/)** · **[XPv4 Benchmarks](../benchmarks/RESULTS_XPV4_INT8_MMAP.md)** · **[Streaming Load](../benchmarks/RESULTS_XNT_STREAM_LOAD.md)**

PyPI distribution: **`xenocodec`** (`pip install xenocodec`, then `import xeno_py`).

</div>

Python bindings for the XENO `BF16` codec (`core/xeno_cross.h`), out-of-core exact Top-K retrieval (`core/xeno_xpv4.h`, `core/xeno_xpv4_mmap.h`), compressed vector indexing (`VectorDB`), and optional PyTorch weight packing (`XenoInfLinear`, `attach_xnt_model`).

---

## Quickstart

### Lossless `BF16` Container

```python
import numpy as np, xeno_py

w = np.random.randn(16384 * 4).astype(np.float32)   # any float32 tensor
xeno_py.save("w.xn16", w)                            # BF16 + XENO, bit-exact on BF16
back = xeno_py.load("w.xn16")                        # float32 (BF16 projection)
```

### Exact `XPv4` Search (`INT8` Pre-Filter & 4 KiB Out-of-Core `XPv4Mmap`)

```python
from xeno_py import XPv4Index, XPv4Mmap

# In-memory exact dual-bound search (4-row unrolled INT8 pre-filter enabled automatically)
idx = XPv4Index.build(vectors)
ids, scores = idx.search(query, k=10, prefilter="auto")

# Out-of-core 4 KiB-paged .xpv4 mmap (314x lower resident RAM at 1M/2M vectors, 0 misses)
with XPv4Mmap.build(vectors, "vectors.xpv4") as mmap_idx:
    ids, scores = mmap_idx.search(query, k=10, prefilter="auto")
```

### Compressed Weights in RAM (`XenoInfLinear` & Multi-Shard `attach_xnt_model`)

```python
from xeno_py import XenoInfLinear, replace_linear_with_xeno
from qwen4_xnt import attach_xnt_shard, attach_xnt_model

replace_linear_with_xeno(model, min_features=512)   # nn.Linear -> Mode 0x07 packed (71.71% dense RAM)

# Or stream directly from a single/multi-shard .xnt checkpoint without dense peak RAM:
attach_xnt_model(model, shard_paths, hot_modules=("lm_head", "embed_tokens"), exact_check=True)
```

---

## What It Is, Honestly

| Property / Mode | Measured Reality |
| :--- | :--- |
| **`compress_bf16` / `decompress_bf16`** | Strictly **lossless on the `BF16` payload**: round-trip is `memcmp == 0` on `uint16` BF16 bits. |
| **`save` / `load`** | Converts `float32` → `BF16` first (round-to-nearest-even), returning its `BF16` projection—the same bijection as C core. |
| **Per-block auto-mode (`16,384` weights)** | Picks smallest of **v7** (fixed 4-bit exponent codes), **v7e** (16-symbol stream range-coded per block), or **raw** (`<= 100.05%`; incompressible data never expands). |
| **Compression vs baselines (`2 MiB`)** | Gaussian weights: **`66.17%`** vs `zlib -9` `79.46%` / `lzma` `71.76%` (near `65.38%` BF16 Shannon bound, Codex v2.0 §4.1); `v7` alone `75.13%`. Uniform random BF16: `100.05%` (`v7`: `216.21%`). `proof.png`: `100.05%` (`v7`: `186.09%`). |
| **Mode 1 vs Mode 3 throughput** | Mode 1 single-stream decodes at `~0.35 GB/s` (2 threads) vs `~3.8 GB/s` for `v7`. **Mode 3** (`XENO_V7E_NS = 4`) decodes at **`~0.70 GB/s`** (**`2.0–2.2×`** faster) for `+0.06 pt` (`74.08%` vs `74.02%`) while staying backward-compatible with Mode 1 files. |
| **`VectorDB`, `XPv4Index`, `XPv4Mmap`** | `VectorDB` stores normalized vectors compressed on disk and materializes them per search pass; **`XPv4Index`** and **`XPv4Mmap`** provide native exact dual-bound pruning with `INT8` pre-filtering (`0` misses vs brute force). |
| **`XenoInfLinear` trade-off** | `memcmp == 0` on weights (**`71.71%`** dense RAM), forward equivalent to `F.linear` (`<= 1–3 ULP`, not bitwise identical), and slower on CPU than `oneDNN` (`0.24–0.58×`). Numbers in [`benchmarks/RESULTS_XENO_INF_LINEAR.md`](../benchmarks/RESULTS_XENO_INF_LINEAR.md). |

---

## Packaging, Fallbacks & Streaming Load

- **No compiler required for wheels:** Windows ships prebuilt `xeno_core.dll`; Linux/macOS wheels bundle `libxeno_core.so` compiled from header-only `xeno_cross.h` (`xeno_py/setup.py`). On Windows source checkouts, `_dll.py` registers DLL search paths and loads the MinGW/MSVC artifact reliably.
- **Compiler fallback:** If no prebuilt shared library is found, import falls back to `gcc` (`AVX2` + OpenMP on `x86_64`, portable scalar on `Arm64` such as DGX Spark) and caches in the package or temp directory, or falls back to repo `core/`.
- **Optional PyTorch:** `pip install xenocodec` provides the codec, `VectorDB`, `XPv4Index`, and `XPv4Mmap`; `pip install "xenocodec[torch]"` enables `XenoInfLinear` / `replace_linear_with_xeno` (explicit `ImportError` without Torch).
- **Zero-copy `.xnt` streaming (`qwen4_xnt.py`, `v0.4.1`):** `iter_xnt_tensors` and `load_xnt_into_model` decode `.xnt` shards **in place** into `torch.bfloat16` via `mmap` `memoryview` slices (using `native.decompress_to_uint16`, `native.decompressor()`, `decompress_bf16_into()`) and verify `SHA-256` directly over `memoryview`. Numbers in [`benchmarks/RESULTS_XNT_STREAM_LOAD.md`](../benchmarks/RESULTS_XNT_STREAM_LOAD.md).

---

## Build & Verify

```bash
pip install ./xeno_py                                   # source install (requires numpy)
python -m pytest tests/ xeno_py/tests -q                # full root + xeno_py test suites
python xeno_py/benchmarks/bench.py                      # bit-exactness + ratio vs zlib -9 & lzma
```
