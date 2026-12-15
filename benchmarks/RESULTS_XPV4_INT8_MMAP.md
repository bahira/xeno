# RESULTS — XPv4 INT8 Pre-Filter, Out-of-Core Mmap & Multi-Shard XNT Streaming

Date: 2026-12-15 · Machine: Windows x86_64, MinGW-w64 GCC 15.2.0 (`-O3 -march=native -ffp-contract=off -fopenmp`), Python 3.10.4, NumPy 2.2.6, PyTorch 2.9.1+cpu.  
Every number below was measured directly on this machine with `0` misses and `memcmp == 0` / SHA-256 verification.

---

## 1. What Was Built & Hardened

1. **XPv4 INT8 Pre-Filter (`core/xeno_xpv4.h`, `core/xeno_xpv4_dll.c`, `xeno_py/xpv4.py`, `xeno_py/vectordb.py`)**
   - Fixed `xeno_xpv4_dot_f32` AVX2 tail handling (`d_pad % 8 != 0`) and `xeno_xpv4_topk_i8` caller padding (`q_pad` with `d_pad`), eliminating silent coordinate drops and potential out-of-bounds reads on unaligned dimensions (`D=35`, `D=63`).
   - Added 4-row unrolled `xeno_xpv4_i8_dot4`, outward-rounded `nextafterf` scale guards, FP32 rounding margin, and `k > 64` fallback to `xeno_xpv4_topk`.
   - Exported `xpv4_build_i8`, `xpv4_has_i8`, `xpv4_topk_i8` in `xeno_xpv4_dll.c` and added `prefilter="auto" | "i8" | "off"` in `XPv4Index` and `VectorDB`:
     - **Clustered keys**: stays on the 2-tier Super-Page+Chunk tree (`0` extra RAM).
     - **Diffuse/uniform keys** (`N >= 16384`, `vecs_evaluated > 0.55 * N`, `k <= 64`): lazily promotes to the INT8 pre-filter with exact FP32 re-ranking.

2. **Out-of-Core `.xpv4` Mmap Hardening & Persistence (`core/xeno_xpv4_mmap.h`, `xeno_py/xpv4.py`)**
   - Added `xeno_xpv4_mmap_validate_header` (strict `d_pad`, `n_chunks`, `n_pages`, `block_stride`, alignment, overflow-safe `uint64_t` offsets/sizes within `file_size`), 64-bit `xeno_xpv4_mmap_seek`, and bounded `MapViewOfFile` mapping.
   - Added backward-compatible INT8 tier persistence (`XENO_XPV4_MMAP_FLAG_I8`), dynamic `xeno_xpv4_mmap_build_i8`, and leak-free cleanup in `xeno_xpv4_mmap_close`.
   - Exposed `XPv4Mmap` (`XPv4Index.save`, `XPv4Index.open_mmap`, `VectorDB.save_xpv4`, `VectorDB.open_xpv4`) + added [tests/test_xpv4_mmap.c](file:///c:/Users/Yuri/Documents/XENO-2765/tests/test_xpv4_mmap.c) to `CMakeLists.txt` (`xpv4_mmap_parity`) and `.github/workflows/ci.yml` (`asan-ubsan`).

3. **Windows `xeno_spear_v3.dll` Fix & Multi-Shard MoE Streaming (`xeno_py/_dll.py`, `xeno_inf.py`, `qwen4_xnt.py`)**
   - Unified Windows MinGW DLL directory registration (`_dll.py`) across `xpv4.py` and `xeno_inf.py`, fixing `test_xeno_inf.py` on Windows (`8 passed`).
   - Added `attach_xnt_model(model, shard_dir, ..., hot_modules=(), device=...)` in `qwen4_xnt.py` with cross-shard bias resolution and `skip_names` deduplication so cold Linears stay compressed in host RAM (`XenoInfLinear`) while hot MoE experts, embeddings, and `lm_head` stream to `device`.

---

## 2. Measured Results (Reproducible Locally)

### A. Python Repro Suite (`python benchmarks/bench_xpv4_int8_mmap_repro.py`)

| Benchmark | Workload | Measured Result | Verification |
|---|---|---|---|
| **XPv4 Clustered (`262,144 x 64D, k=8`)** | `XPv4Index(..., prefilter="auto")` vs NumPy | `0.827 ms` median (`0.693 ms` min) vs `236.03 ms` (**`285.55x`**) | `99.61%` pruned, `has_i8=False`, `0` misses |
| **XPv4 Diffuse/Uniform (`262,144 x 64D, k=8`)** | `prefilter="auto"` (INT8) vs 2-tier `"off"` | `4.78 ms` median (`4.34 ms` min) vs `7.74 ms` (**`1.62x`**) | `382/262,144` re-ranked, `0` misses |
| **Out-of-Core `XPv4Mmap` (`262,144 x 64D`)** | Persisted `.xpv4` + `FLAG_I8` (`gamma=1`) | `86.72 MiB` disk vs `224.0 KiB` RAM (**`396.4x` RAM cut**), `99.61%` pages untouched | `0` misses; `13.63 ms` min 2-tier vs `64.67 ms` mapped-INT8 (clustered stays 2-tier) |
| **Multi-shard `attach_xnt_model` (`2` shards + MoE)** | Cold Linears packed (`Mode 0x07`), `experts.0` hot dense | `8.39 MB -> 6.02 MB` (**`71.71%`** live linear RAM) | `exact_check=PASS`, SHA-256 verified, `forward_max_err=0.00e+00` |

### B. C99 / AVX2 Benchmarks (`-Wall -Wextra -Werror -std=c99`)

1. **`tests/test_topk_i8.c` (`N = 1,048,576, D = 64, k = 8`)**:
   - `topk vs topk_i8`: `400 checks, 0 mismatches -- PASS`
   - `unaligned D=35 + k=80 fallback`: `PASS`
   - Uniform `N=1,048,576`: `topk(parallel)=23.0 ms | topk_i8(parallel)=11.0 ms | speedup=2.09x`
2. **`tests/test_xpv4_mmap.c` (AVX2+OpenMP & scalar `-O2`)**:
   - `test_xpv4_mmap: PASS` (covers `D=35`, `N=4099`, persisted & dynamic INT8, Softmax O2, Dinkelbach, Active-Mask, and 4 header corruption guards).
3. **`benchmarks/bench_xpv4_mmap.c` (Win32 `MapViewOfFile`, 4 threads)**:
   - `Mmap-Clustered-1M` (`N=1,048,576, D=64`): `274.9 MiB` disk vs `0.88 MiB` RAM (`314x`), Top-8 IP `1.394 ms` cold / `1.170 ms` warm (`99.95%` pages untouched, `EXACT`).
   - `Mmap-Clustered-2M` (`N=2,097,152, D=64`): `549.8 MiB` disk vs `1.75 MiB` RAM (`314x`), Top-8 IP `2.003 ms` cold / `1.702 ms` warm (`99.95%` pages untouched, `EXACT`).

---

## 3. Reproduction Commands

```bash
# 1. Build shared library + run C tests
gcc -O3 -march=native -ffp-contract=off -fopenmp -Wall -Wextra -Werror -std=c99 -shared -Icore core/xeno_xpv4_dll.c -o core/xeno_xpv4.dll -lm
gcc -O3 -mavx2 -mfma -ffp-contract=off -fopenmp -Wall -Wextra -Werror -std=c99 -Icore tests/test_xpv4_mmap.c -o bin/test_xpv4_mmap.exe -lm && ./bin/test_xpv4_mmap.exe
gcc -O3 -mavx2 -mfma -ffp-contract=off -fopenmp -Wall -Wextra -Werror -std=c99 -Icore tests/test_topk_i8.c -o bin/test_topk_i8.exe -lm && ./bin/test_topk_i8.exe

# 2. Run Python integration, XNT streaming & repro benchmarks
python tests/test_xeno_py_xpv4.py
python benchmarks/bench_xpv4_int8_mmap_repro.py
python -m pytest tests/test_xeno_py_xpv4.py tests/test_xeno_inf.py tests/test_qwen4_xnt_stream.py tests/test_qwen4_xnt_generic.py tests/test_notebooks_syntax.py xeno_py/tests -q
```

---

## 4. Verified GitHub Actions CI Runs (Commit `0ad6b41`)

All jobs passed on public GitHub Actions runners:

- **Main CI (`ci.yml`) — [Run #49556611856](https://github.com/bahira/xeno/actions/runs/49556611856)** (`8/8` jobs `success`: `linux`, `llm-asm`, `windows`, `asan-ubsan`, `macos-scalar`, `python 3.10/3.11/3.12`):
  - **`asan-ubsan`** (`-fsanitize=address,undefined`, leak detection enabled): `100% tests passed out of 4` (`xpv4_codex_v8_verification` `1.55 sec`, `xpv4_unprecedented_engines` `0.95 sec`, `xpv4_topk_i8_exactness` `2.58 sec`, `xpv4_mmap_parity` `0.02 sec`).
  - **`macos-scalar`** (`AppleClang 21.0.0`, no `-mavx2`, scalar path): `topk vs topk_i8: 400 checks, 0 mismatches -- PASS`, `unaligned D=35 + k=80 fallback: PASS`, `N=1048576: topk(parallel)=29.0 ms | topk_i8(parallel)=6.7 ms | speedup=4.34x`.
- **XENO-SPEAR v3–v6 CI (`ci-xeno-spear.yml`) — [Run #49556611438](https://github.com/bahira/xeno/actions/runs/49556611438)** (`5/5` jobs `success`: `ubuntu-gcc`, `ubuntu-clang`, `windows-mingw64`, `PyTorch CPU Bindings, CLI & Mini-LLaMA Parity`, `xeno_py wheel`):
  - **`PyTorch CPU Bindings` (`[ISA] AVX-512`)**:
    - `pytest tests/`: `61 passed, 1 skipped in 5.12s` (`test_qwen4_xnt_generic.py` skipped without `safetensors`; `test_xeno_inf.py` including `test_attach_xnt_model_multishard_and_hot_experts` passed) + `pytest xeno_py/tests`: `9 passed in 0.97s`.
    - `test_xeno_py_xpv4.py`: `ALL TESTS PASSED (0 misses, 100% PASS)` — `Clustered-64K`: `VectorDB(xpv4) 0.05 ms/q` (**`92.25x`** vs in-memory NumPy `4.56 ms/q`, **`536.13x`** vs committed `28.92 ms/q`); `Clustered-256K`: `VectorDB(xpv4) 0.19 ms/q` (**`107.59x`** vs in-memory `20.76 ms/q`, **`419.33x`** vs committed `116.87 ms/q` at `0.28 ms/q`), `99.61%` pruned.
    - `Mini-LLaMA`: `[CI PASS] ratio=71.0% | max_loss_diff=5.70e-05`.

