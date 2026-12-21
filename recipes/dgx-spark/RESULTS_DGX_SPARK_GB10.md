# DGX Spark (GB10) Results — Qwen4-35B-A3B-XENO (`mode 3` + Batched `sm_121` CUDA)

Measured on `sparks-1` (`NVIDIA DGX Spark`, Grace Blackwell `GB10`, 20-core Armv9.2 `10× Cortex-X925 + 10× Cortex-A725`, `121 GiB` usable unified LPDDR5X, `Swap: 0B`, Blackwell `sm_121`, CUDA `13.0.2`, Ubuntu 24.04 `aarch64`).

## 1. Full 33-Shard Audit & Mode-1 → Mode-3 Repack

Source checkpoint: `ichibanm/Qwen4-35B-A3B-XENO` (`113.6467 GB` raw safetensors, `113.6441 GB` BF16 payload, `1,466` tensors, `978` BF16 tensors, `3,468,182` blocks of `16,384` BF16 elements).

In the published `.xnt` shards, `96.62%` of blocks (`shards 02..33`) were still encoded with legacy single-stream `mode 1` (`v7e`) and only `shard 01` used 4-stream `mode 3` (`v7e4`). Re-packing `shards 02..33` with direct `mode 3` (`XENO_PREFER_V7E4=1`, `mode 2` raw fallback when incompressible) yields:

| Artifact | Compressed Size | Ratio vs Raw BF16 | `mode 0` | `mode 1` (`v7e`) | `mode 2` (`raw`) | `mode 3` (`v7e4`) | SHA-256 Mismatches |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original `.xnt` | `75,378,111,023 B` (`75.378 GB`) | `66.33%` | `0` | `3,350,936` | `54` | `117,192` | `0 / 1,466` |
| Repacked `mode 3` | `75,451,673,985 B` (`75.452 GB`) | `66.39%` (`+0.0976%`) | `0` | **`0`** | `54` | **`3,468,128`** | **`0 / 1,466`** (CPU & GPU) |

## 2. Full 33-Shard Decode Throughput (`113.6441 GB` BF16)

| Decoder Path | Total Time (33 shards) | Avg Throughput | Speedup vs Stock CPU | Notes |
|---|---:|---:|---:|---|
| Stock CPU (`xeno_cross.h`, orig `mode 1`) | `35.693 s` | `3.184 GB/s` | `1.00×` | Baseline |
| Opt CPU (`dynamic,4`, zero-copy `xeno_v7_dec_ptrs`, `>> 12`, orig `mode 1`) | `27.267 s` | `4.168 GB/s` | `1.31×` | Eliminates `16 KiB` copy + `24.6 KiB` stack buffer per block |
| Opt CPU (same, new `mode 3`) | **`19.517 s`** | **`5.823 GB/s`** | **`1.83×`** | `+39.7%` from 4-stream `v7e4` |
| `xeno_xnt_cuda_v3` GPU kernel (orig `mode 1`) | `8.504 s` | `13.364 GB/s` | `4.20×` | Batched shard-wide grid (`2–3` launches/shard) |
| **`xeno_xnt_cuda_v3` GPU kernel (new `mode 3`)** | **`2.945 s`** | **`38.586 GB/s`** | **`12.12×`** | Peak **`40.26 GB/s`** (shard 23); `ptxas`: `0 B` stack, `0 B` spill, `40` regs, `4608 B` SoA smem |
| `xeno_xnt_cuda_v3` wall incl. unpinned mmap H2D+D2H (`mode 1`) | `48.456 s` | `2.345 GB/s` | `0.74×` | I/O + host-copy bound |
| `xeno_xnt_cuda_v3` wall incl. unpinned mmap H2D+D2H (`mode 3`) | `42.823 s` | `2.654 GB/s` | `0.83×` | I/O + host-copy bound |

**Shard 33 highlight** (`338` BF16 tensors, `1.775 GB`, `54,161` blocks):
- Per-tensor serial CUDA launches (`mode 1`, `338` launches): `0.989 GB/s`
- `xeno_xnt_cuda_v3` batched kernel (`mode 1`, `2` launches): **`12.83 GB/s`** (`13.0×`)
- `xeno_xnt_cuda_v3` batched kernel (`mode 3`, `2` launches): **`38.59 GB/s`** (**`39.0×`**)

## 3. Honest Negative Results & GB10 Hardware Limits

- **`cudaHostRegisterReadOnly`** returns `operation not supported` on DGX Spark GB10 (CUDA `13.0.2`).
- **`cudaHostRegisterMapped` (RW)** bypasses GPU L1/L2 caches on GB10 unified memory, dropping `shard 01` decode throughput to **`0.16 GB/s`**. Use `zero_copy = 0` (bounded `cudaMalloc` staging, `< 3 GiB`) for full `38.59 GB/s` kernel and `~45.8 GB/s` warm H2D/D2H bandwidth.
- **Unpinned mmap H2D+D2H wall time** (`42.82 s` / `2.65 GB/s`) is dominated by host-side page faults / copies when decoding shard files directly from disk into pageable buffers.

## 4. Reproduce

```bash
# Build batched sm_121 CUDA decoder
export PATH=/usr/local/cuda-13.0/bin:$PATH
nvcc -O3 -arch=sm_121 --ptxas-options=-v -shared -Xcompiler -fPIC \
  recipes/dgx-spark/xeno_xnt_cuda_v3.cu -o libxeno_xnt_cuda_v3.so

# Pack a shard directly in mode 3 (v7e4, raw fallback if incompressible)
python3 xnt.py pack --work ./qwen4-work --mode3 --shards 1-33

# Python test suite (with torch)
python3 -m pytest tests/test_xnt_generic.py tests/test_xnt_rows.py \
  tests/test_xnt_stream.py tests/test_xeno_inf.py -q
```
