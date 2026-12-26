# XENO Speed Breakthroughs Report — AVX2 `vpshufb` × Certified B&B ZipKV × DeltaNet Chunk Verify (2026-12-26)

**Status:** `[measured]` on CPU (Linux `x86_64`, 4× vCPU, GCC 13.3, `-ffp-contract=off`, no GPU); CUDA kernels remain `unverified_no_gpu`.
**Claims Receipt:** [`docs/data/breakthroughs_2026_12_26.json`](data/breakthroughs_2026_12_26.json) (`sha256`: `27592b7798672a6a6cd6c9ef6056bf069537da8efe4de2d16290a7c2fe9946de`).

## 1. Breakthroughs Shipped
1. **AVX2 `vpshufb` 32-Lane In-Register SplitZip Decode & Zero-Writeback Fused Nibble-12b Attention** ([`core/xeno_zipkv.h`](../core/xeno_zipkv.h)):
   - Broadcasts the 16-byte `code_to_exp[16]` LUT into one YMM register (`_mm256_broadcastsi128_si256`), decodes 32 BF16 exponents per iteration via `_mm256_shuffle_epi8`, and reassembles linear BF16 output bit-exactly (`memcmp == 0` across sizes `0..4097`, NaN payloads, `±Inf`, `±0`, subnormals).
   - Zero-escape rows inside attention bypass intermediate `k_row`/`v_row` buffers entirely using in-register 16-lane `vpshufb` widen-to-FP32 fused K-dot (`xeno_zipkv_dot_nibble12_fast_f32`) and V-axpby (`xeno_zipkv_axpby_nibble12_fast_f32`).
   - 8-element unrolled branch-minimized `xeno_splitzip_bf16_encode` indexed by element `i` (clean under GCC 13 `-O3 -Werror`).
2. **Certified Exact B&B-Pruned Compressed-KV Attention (`HKV-L4 Outward-Rounded INT8 Page Boxes × ZipKV SplitZip-12b`)** ([`core/xeno_zipkv.h`](../core/xeno_zipkv.h), [`xeno_py/xeno_py/zipkv.py`](../xeno_py/xeno_py/zipkv.py)):
   - Attaches sound IEEE-754 outward-rounded per-page INT8 bounding boxes (`k_scale = f32_up(amax/127)`, `k_min = floor`, `k_max = ceil`, `v_max_abs = f32_up(max|V|)`) to SplitZip-12b pages.
   - Evaluates `UB(q, page)` in `double` with AVX2 + conservative rounding slack, sorts pages descending by `UB`, and stops **without decompressing remaining pages** once certified `L_inf` output error satisfies `err_ub <= eps_cert` (with `w_tight` refinement throttled to `(idx & 15u) == 0u` to avoid `O(P^2)` `exp()` spikes).
3. **Read-Only Pass-1 `GatedDeltaNet` + Multi-Token L1-Resident `verify_chunk` + Bit-Exact `DeltaNetStateVault`** ([`core/xeno_deltanet.h`](../core/xeno_deltanet.h), [`xeno_py/xeno_py/deltanet.py`](../xeno_py/xeno_py/deltanet.py)):
   - Refactored `xeno_dn_head_step_f32` to sequential row-major Pass-1 (read-only `S`, 0 writes) + Pass-2 (fused decay + rank-1 + output, 1 write to `S`), eliminating 1 full `S` write pass while preserving hardware stream prefetching.
   - Note: an earlier 32-col strided tiling experiment regressed `18L` CPU latency (`0.1145–0.1302 ms` → `0.1457–0.1499 ms`) due to strided L2 accesses and was discarded after quiet A/B measurement.
   - Added `xeno_deltanet_verify_chunk_f32` (`K` tokens per head inside one OpenMP region, `max_err = 0.0` vs sequential `decode_step`) and AVX2 `xeno_deltanet_state_xor_u32` + `DeltaNetStateVault` (byte-transposed `zlib` XOR-delta checkpoints, `memcmp == 0` rollback).

## 2. Raw Measured CPU Results (`docs/data/breakthroughs_2026_12_26.json`)

### A. SplitZip BF16 Codec (16 MiB skewed LLM-like KV, `ratio = 0.754171`, `esc = 13,994`, `memcmp == 0`)
| Path | Encode (GB/s) | Decode (GB/s) | Speedup vs Scalar |
|---|---:|---:|---:|
| Scalar (`-DXENO_FORCE_SCALAR`) | `0.734` | `1.491` | `1.00×` |
| **AVX2 `vpshufb`** | `0.749` | **`7.495`** | **`5.03×`** (`16.92×` vs PR #105 `0.443 GB/s`) |

### B. Dense BF16 vs Fused Nibble-12b vs Certified B&B-Pruned AVX2 Nibble-12b (clustered KV, `page_size = 16`, `0` box violations)
| Case (`tokens`, `d`, `ratio`) | Dense BF16 (`us`) | Scalar ZipKV (`us`) | AVX2 ZipKV Full (`us`, `err`) | B&B `eps=1e-4` (`us`, pruned, `err`, `vs Dense`) | B&B `eps=1e-3` (`us`, pruned, `err`, `vs Dense`) |
|---|---:|---:|---:|---:|---:|
| `4096, d=64` (`0.7503`) | `214.70` | `1633.21` | `318.88` (`3.73e-08`) | `406.78` (`1.17%`, `7.26e-06`, `0.53×`) | `401.45` (`12.50%`, `5.01e-05`, `0.53×`) |
| `16384, d=64` (`0.7503`) | `882.38` | `6708.62` | `1357.76` (`2.89e-08`, **`4.94×` vs scalar**) | `1742.92` (`0.68%`, `4.64e-06`, `0.51×`) | `1766.28` (`7.42%`, `3.20e-05`, `0.50×`, **`3.80×` vs scalar**) |
| **`4096, d=128` (`0.7502`)** | `397.91` | `3203.27` | `523.35` (`4.28e-08`, **`6.12×` vs scalar**) | **`91.76`** (**`90.62%`**, `2.79e-06`, **`4.34×`**) | **`107.60`** (**`90.62%`**, `2.79e-06`, **`3.70×`**) |

- **Honest boundary:** B&B pruning pays off massively on sharp long-context attention (`4K d=128`: **`90.62%` pages skipped**, **`4.34×` faster than uncompressed dense BF16**, **`34.91×` faster than scalar ZipKV**), and adds box-sort overhead when `q·k` gaps are small (`d=64`, `0.7%–12.5%` pruned) or contexts are tiny (`SmolLM2` 8 pages: `0` pruned).
- **Real `HuggingFaceTB/SmolLM2-135M-Instruct` BF16 KV (`layer 0, head 0`, `128×64`, `8` pages):** `ratio = 0.752136`, `memcmp == 0`, `box_violations = 0`, `full_err = 4.47e-08`, `bnb_1e3_err = 2.98e-08`, `pages_pruned = 0/8`.

### C. `GatedDeltaNet` (`Qwen3.5` `Hk=16, Hv=16, Dk=128, Dv=128, L_conv=4`) & `DeltaNetStateVault`
| `K` | Scalar `seq -> chunk` (`us/tok`, `×`) | AVX2+OMP `seq -> chunk` (`us/tok`, `×`) | `max_err` | `DeltaNetStateVault` ratio (`memcmp == 0`) |
|---:|---:|---:|---:|---:|
| `1` | `294.66 -> 284.63` (`1.035×`) | `334.87 -> 140.65` (`2.381×`) | `0.0` | `0.8140` (`933,577 / 1,146,880 B`) |
| `4` | `292.67 -> 270.67` (`1.081×`) | `270.98 -> 249.36` (`1.087×`) | `0.0` | `0.8431` (`966,991 / 1,146,880 B`) |
| `8` | `258.06 -> 227.97` (`1.132×`) | `204.40 -> 187.37` (`1.091×`) | `0.0` | `0.8569` (`982,772 / 1,146,880 B`) |
| `16` | `265.00 -> 250.77` (`1.057×`) | `196.69 -> 130.68` (`1.505×`) | `0.0` | cumulative `0.8785` |

### D. Real Tesla T4 (`sm_75`) CUDA Validation (`docs/data/t4_breakthrough_receipt_2026_12_26.json`)
- **Hardware:** `Tesla T4, driver 580.82.07, 15360 MiB, cc=7.5` · `CUDA 13.0` · `git_sha: 9c93f14eec4225fc8747279828ac7648a9518897` · `sha256: e80301c2d6954af5dd40e1a617362469d90fcd6b64021b2aec8c3103f51eabb9`.
- **Colab Xeon CPU (`bench_breakthroughs_2026_12_26.py`, Cell 4 PASS):** SplitZip BF16 AVX2 `vpshufb` decode **`10.157 GB/s`** (**`6.52×`** vs scalar), fused attention `16K d=64` **`4.93×`** vs scalar, B&B `1e-3` **`3.81×`** vs scalar (`memcmp == 0`).

| Kernel (`core/cuda/xeno_zipkv_cuda.cu` v1) | Ratio / Size | Throughput / Latency (`9c93f14`) | Prior Run (`ab13c8b`) | Invariant |
|---|---:|---:|---:|---|
| `SplitZip BF16` encode (`32 MiB`, `28,237` esc) | `0.754208` | **`89.247 GB/s`** (`110.2×` vs Colab CPU) | `67.898 GB/s` | `memcmp == 0` |
| `SplitZip BF16` decode (`32 MiB`, `28,237` esc) | `0.754208` | **`81.852 GB/s`** (`8.06×` vs Colab AVX2) | `71.284 GB/s` | `memcmp == 0` |
| `SplitZip FP8 E5M2` decode (`16 MiB`, `20,834` esc) | — | **`91.191 GB/s`** | `83.619 GB/s` | `memcmp == 0` |
| `ZipFusion Nibble-12b` 1-warp (`4096×128`) | — | `4674.83 us` (single-warp baseline) | `4618.30 us` | `max_abs_err = 1.043e-07` |
| Real `SmolLM2-135M-Instruct` KV on T4 (`512×64`, `32p`, `131,072 B`) | SplitZip `0.751831`, AdaCode `0.751549` | `0/32` pruned | `0/32` pruned | `memcmp == 0`, `0` viol., `err = 2.05e-08` |

- **Status:** v1 CUDA kernels **`verified_t4_sm75`**; v2 kernels (`xeno_splitzip_bf16_decode_vec8_kernel` & FlashDecoding `splitk` multi-CTA attention, now driven from tracked [`benchmarks/bench_zipkv_t4.cu`](../benchmarks/bench_zipkv_t4.cu)) and `GB10 sm_121` remain honestly tagged `unverified_no_gpu`.

## 3. Verification Matrix
- **GCC 13.3 `-O3 -mavx2 -mfma -ffp-contract=off -Wall -Wextra -Werror -std=c99 -DNDEBUG`**: `tests/test_zipkv.c` PASS, `tests/test_deltanet.c` PASS.
- **GCC 13.3 `-O3 -DXENO_FORCE_SCALAR -ffp-contract=off -Wall -Wextra -Werror`**: `tests/test_zipkv.c` PASS, `tests/test_deltanet.c` PASS.
- **ASan + UBSan**: `tests/test_zipkv.c` PASS, `tests/test_deltanet.c` PASS.
- **FTLC 0.4.23 (`-O3 -std=c99 -DNDEBUG -Wall -Wextra -Werror`)**: 6/6 suites PASS (`test_lastkv`, `test_hkv_l4`, `test_deltanet`, `test_zipkv`, `test_ds41_jewels`, `test_loop_engine`).
- **CMake + CTest**: `38/38` PASS (`31.79 s`).
- **Pytest (freshly compiled `.so`, incl. `sys.modules['torch'] = None; import xeno_py`)**: `14/14` PASS (`test_zipkv.py`, `test_deltanet.py`).
