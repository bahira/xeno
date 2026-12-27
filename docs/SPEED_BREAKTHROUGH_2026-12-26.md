# XENO Speed Breakthroughs Report — AVX2 `vpshufb` × Certified B&B ZipKV × DeltaNet Chunk Verify (2026-12-26)

**Status:** `[measured]` on CPU (Linux `x86_64`, 4× vCPU, GCC 13.3, `-ffp-contract=off`), Tesla T4 (`sm_75`, Receipt `(9)` `26/26` PASS incl. Full-Stack v4 + MAX-SPEED + **ULTRA-SPEED v2 Turbo `335.45 tok/s` / `Q2 781.97 GB/s`**), **and NVIDIA DGX Spark GB10 (`sm_121`, standalone `21/21` invariants PASS / `GO=25 NO-GO=9 FAIL=0` + PyTorch E2E `Qwen2.5-0.5B-Instruct` `CUDAGraph` `10/10` invariants PASS: Full-Stack v4 `123.58 / 880.34 tok/s`, MAX-SPEED `204.55 tok/s`, ULTRA-SPEED v2 Turbo `400.15 tok/s`)**. `ultra_v2_gb10_sm121: verified_gb10_sm121`.
**Claims Receipt (CPU):** [`docs/data/breakthroughs_2026_12_26.json`](data/breakthroughs_2026_12_26.json) (`sha256`: `27592b7798672a6a6cd6c9ef6056bf069537da8efe4de2d16290a7c2fe9946de`).
**Claims Receipt (T4 `sm_75`):** [`docs/data/t4_breakthrough_receipt_2026_12_26.json`](data/t4_breakthrough_receipt_2026_12_26.json) (`git_sha`: `f34bae497f357734ebe072061d05da3f6b7fd788`, `sha256`: `f59144dd5aa2dcadbd7f56d1baa280197e8f24cadf60136a21d59f9c54080027`).
**Claims Receipt (GB10 `sm_121`, standalone v1 & v2 Turbo):** [`docs/data/gb10_breakthrough_receipt_2026_12_26.json`](data/gb10_breakthrough_receipt_2026_12_26.json) (`base_git_sha`: `b9bf7c180330bc7a13c5c23d6a9b3d1d01d4b965`, `sha256`: `35c853076b206f88c786c261f39c785239553a3fd5844fe0a79ce77a70c0543d`).
**Claims Receipt (GB10 `sm_121`, PyTorch E2E `Qwen2.5-0.5B-Instruct` `CUDAGraph`):** [`docs/data/gb10_e2e_qwen_receipt_2026_12_26.json`](data/gb10_e2e_qwen_receipt_2026_12_26.json) (`base_git_sha`: `578c082684249dff59143f52f7a2326edfa88b3d`, `sha256`: `13426dbf594d4a2a9dda7ee314fbb9e1654e710c45c3436e817cbbe7dd713239`).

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
4. **Qwen4 `GatedDeltaNet` & DeepSeek-V4.1 Absorbed MLA `c_KV` CUDA Kernels** ([`core/cuda/xeno_deltanet_cuda.cu`](../core/cuda/xeno_deltanet_cuda.cu), [`core/cuda/xeno_mla_zipkv_cuda.cu`](../core/cuda/xeno_mla_zipkv_cuda.cu)):
   - Clean-room MIT `sm_75/sm_121` kernels with explicit `stream_ptr`, `d_cur_seq`, bounded `cudaMalloc` only (zero `cudaHostRegisterMapped`), verified on Tesla T4 `sm_75` via Colab Cell 4c.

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

### D. Real Tesla T4 (`sm_75`) CUDA Validation — Receipt `(6)` (`18/18` PASS)
- **Hardware:** `Tesla T4, driver 580.82.07, 15360 MiB, cc=7.5` · `PyTorch 2.14.1+cu130` · `git_sha: 88ae98c3cee85daea1146288aab727c4ac2772e7` · `sha256: 2abf715b9fb15f58ac111bf7a05de7294728cf00328f1645ddc611a0249a7432`.
- **Colab Xeon CPU (`bench_breakthroughs_2026_12_26.py`, Cell 3 PASS):** SplitZip BF16 AVX2 `vpshufb` decode **`11.154 GB/s`** (**`13.99×`** vs scalar; `0.336 GB/s` enc = `0.75×`), fused attention `16K d=64` **`14.14×`** vs scalar, B&B `1e-3` **`10.84×`** vs scalar (`memcmp == 0`).

| Kernel (`core/cuda/xeno_zipkv_cuda.cu` v1 & v2) | Ratio / Size | v1 (`88ae98c`) | **v2 (`88ae98c`)** | Invariant |
|---|---:|---:|---:|---|
| `SplitZip BF16` encode (`32 MiB`, `28,237` esc) | `0.754208` | `76.902 GB/s` | — | `memcmp == 0` |
| `SplitZip BF16` decode (`32 MiB`, `28,237` esc) | `0.754208` | `75.995 GB/s` | **`115.473 GB/s`** (`1.52×` vs v1, `10.35×` vs Colab AVX2) | `memcmp == 0` |
| `SplitZip FP8 E5M2` decode (`16 MiB`, `20,834` esc) | — | `84.372 GB/s` | — | `memcmp == 0` |
| `ZipFusion Nibble-12b` (`4096×128`) | — | `4925.44 us` (1-warp, `err = 1.043e-07`) | **`45.40 us`** (Split-K 32, **`108.49×`** vs v1, `err = 5.588e-09`) | `max_abs_err = 5.588e-09` |
| Real `SmolLM2-135M-Instruct` KV on T4 (`512×64`, `32p`, `131,072 B`) | SplitZip `0.751831`, AdaCode `0.751549` | `0/32` pruned | — | `memcmp == 0`, `0` viol., `full_err = 1.49e-08`, `bnb_1e3_err = 2.05e-08` |

#### D.1 Full-Stack v4 GQA Decode Micro-Benchmark (`per_hq_vec` vs `shared` vs PyTorch `2.14.1+cu130` FP16 SDPA)
| Geometry | `B`, `Hq/Hkv`, `D`, `T`, `splits` | FP16 SDPA (`us`) | **`per_hq_vec` (`us`, `×`)** | `shared` (`us`, `×`) | `holder` (`us`, `×`, prn) | `box_v` / `ovf` | `kv_ratio` | `max_abs_err` |
|---|---|---:|---:|---:|---:|---|---:|---:|
| `Qwen2.5-0.5B` | `1, 14/2, 64, 512, 16` | `69.79` | **`31.13`** (**`2.242×`**) | `85.76` (`0.814×`) | `95.33` (`0.732×`, `0.0%`) | `0 / false` | `0.7505` | `2.44e-04` |
| `Qwen2.5-0.5B` | `1, 14/2, 64, 4096, 32` | `489.55` | **`141.49`** (**`3.460×`**) | `253.64` (`1.930×`) | `264.12` (`1.854×`, `0.0%`) | `0 / false` | `0.7504` | `6.10e-05` |
| `Qwen2.5-0.5B` | `8, 14/2, 64, 2048, 16` | `408.67` | `430.21` (`0.950×`) | `1383.98` (`0.295×`) | `1354.88` (`0.302×`, `0.0%`) | `0 / false` | `0.7504` | `6.10e-05` |
| `Llama-8B-GQA` | `1, 32/8, 128, 4096, 32` | `239.53` | **`218.63`** (**`1.096×`**) | `482.09` (`0.497×`) | `485.63` (`0.493×`, `0.0%`) | `0 / false` | `0.7504` | `6.10e-05` |
| `Llama-8B-GQA` | `1, 32/8, 128, 8192, 32` | `480.86` | `499.07` (`0.964×`) | `925.39` (`0.520×`) | `895.14` (`0.537×`, `0.0%`) | `0 / false` | `0.7504` | `6.10e-05` |
| `Llama-8B-GQA` | `4, 32/8, 128, 4096, 16` | `684.98` | `1104.69` (`0.620×`) | `1632.72` (`0.420×`) | `1638.76` (`0.418×`, `0.0%`) | `0 / false` | `0.7504` | `6.10e-05` |
| `Llama-8B-GQA-clustered` | `1, 32/8, 128, 4096, 32` | `245.56` | `256.56` (`0.957×`) | `443.42` (`0.554×`) | `454.05` (`0.541×`, `0.0%`) | `0 / false` | `0.7523` | `1.22e-04` |

#### D.2 Standalone `XENO-VOCAB-HORIZON` (`TILE=64`, 1-Stage L2 Ball) vs Dense cuBLAS FP16 `lm_head`
| `B` | `V × D` | Dense FP16 (`us`) | VH Argmax (`us`) | Speedup (`×`) | VH Pruned | Exact (`B`) / Sweep |
|---:|---|---:|---:|---:|---:|---|
| `1` | `151,936 × 896` | `1402.66` | `1885.65` | `0.744×` | `1.60%` | `1/1` / **`32/32`** |
| `8` | `151,936 × 896` | `1392.41` | `14453.65` | `0.096×` | `1.63%` | `8/8` / **`32/32`** |

#### D.3 Real-Model E2E `Qwen/Qwen2.5-0.5B-Instruct` Full-Stack T4 v4 (`tok/s` & Peak Decode VRAM)
| Config (`B`, `P`, `gen`) | SDPA (`tok/s`) | Eager (`tok/s`, `×`, match) | **Graph (`tok/s`, `×`, match)** | `vh_active` / `holder_active` | KV Used / Raw (`ratio`) | Peak Decode VRAM (Graph vs SDPA) |
|---|---:|---:|---:|---|---:|---:|
| `B=1, P=512, +63` | `36.38` | `38.49` (`1.058×`, `64/64`) | **`124.17`** (**`3.413×`**, **`64/64`**) | `false / false` | `5.06 / 6.74 MB` (`0.7512`) | **`992.5 vs 1114.0 MB`** (`-121.5 MB`) |
| `B=1, P=2048, +63` | `37.11` | `31.61` (`0.852×`, `64/64`) | **`113.67`** (**`3.063×`**, **`64/64`**) | `false / false` | `18.58 / 24.74 MB` (`0.7512`) | **`1040.2 vs 1596.8 MB`** (`-556.6 MB`) |
| `B=1, P=4096, +63` | `33.89` | `39.45` (`1.164×`, `64/64`) | **`101.92`** (**`3.008×`**, **`64/64`**) | `false / false` | `36.61 / 48.74 MB` (`0.7512`) | **`1106.8 vs 2250.1 MB`** (`-1143.3 MB`) |
| `B=8, P=512, +47` | `286.00` | `303.22` (`1.060×`, `384/384`) | **`785.07`** (**`2.745×`**, **`384/384`**) | `false / false` | `39.37 / 52.41 MB` (`0.7512`) | **`1115.8 vs 2294.8 MB`** (`-1179.0 MB`) |

*(v4 auto-gate freed `vh_perm_mb = 0.0 MB` and removed the v3 `B=8` bottleneck, jumping **`311.06 → 785.07 tok/s`** (`2.52×` vs v3, `2.745×` vs FP16 SDPA). Prior run Receipt `(5)` on `66fa360`, `sha256: 54bb7daf...`, replicated `123.26 / 112.25 / 101.08 / 772.31 tok/s`.)*

#### D.4 Qwen4-35B-A3B `GatedDeltaNet` CUDA (`core/cuda/xeno_deltanet_cuda.cu`, `B=1, Hk=16, Hv=32, Dk=128, Dv=128, L_conv=4, D_conv=8192`)
| `K` | Seq (`us`) | Fused (`us`) | Speedup (`×`) | Eff. Seq State BW (`GB/s`) | `max_abs_err_out` | `max_abs_err_state` |
|---:|---:|---:|---:|---:|---:|---:|
| `1` | `30.597` | `30.597` | `1.0000×` | `137.082` | `2.086e-07` | `7.451e-09` |
| `4` | `122.348` | `52.359` | **`2.3367×`** | `320.426` | `2.533e-07` | `1.211e-08` |
| `8` | `245.309` | `81.985` | **`2.9921×`** | `409.277` | `3.129e-07` | `8.382e-09` |
| `16` | `438.952` | `119.719` | **`3.6665×`** | `560.553` | `2.384e-07` | `7.451e-09` |

*(`state_xor_rc = 0`, `state_xor_diffs = 0`.)*

#### D.5 DeepSeek-V4.1 Absorbed MLA `c_KV` SplitZip-12b CUDA (`core/cuda/xeno_mla_zipkv_cuda.cu`, `d_c=512, d_rope=64, G_TILE=8`)
| `Hq`, `T`, `splits` | `c_KV` / Comb. Ratio | `memcmp_zero` / `ovf` / `box_v` | Dense BF16 (`us`) | XENO Exact (`us`, `×`, `err`) | XENO B&B `14.0` (`us`, prn, `err`) |
|---|---|---|---:|---:|---:|
| `32, 4096, 32` | `0.75041 / 0.77814` | `true / false / 0` | `1568.082` | `1568.834` (`0.9995×`, **`0.0`**) | `1568.098` (`0.0%`, **`0.0`**) |
| `32, 16384, 64` | `0.75041 / 0.77814` | `true / false / 0` | `13016.437` | **`12879.462`** (**`1.0106×`**, **`0.0`**) | `13156.347` (`0.0%`, **`0.0`**) |
| `128, 4096, 32` | `0.75042 / 0.77815` | `true / false / 0` | `12820.785` | **`12626.968`** (**`1.0153×`**, **`0.0`**) | `12993.725` (`0.0%`, **`0.0`**) |

#### D.6 Opt-In MAX-SPEED SuperSpear CUDA & E2E — Receipt `(7)` (`367c188`, `22/22` PASS, `sha256: 19c606932aa69309d794ca6984fc779403cc61e70a82f36fbd84ae5033418862`)
| Kernel / Config (`core/cuda/xeno_maxspeed_cuda.cu` + `bench_t4_maxspeed_e2e.py`) | Baseline | MAX-SPEED | Speedup (`×`) | Quality / Footprint |
|---|---:|---:|---:|---|
| `Q4-SPEAR GEMV 4K×4K, B=1` | `617.335 us` | **`198.930 us`** | **`3.103×`** | `cos=0.9958`, `168.7 GB/s` |
| `Q4-SPEAR GEMV 4K×4K, B=8` | `910.426 us` | `1155.072 us` | `0.788×` | `cos=0.9956` *(cuBLAS at `B>=4`)* |
| `Fused Q4 SwiGLU 4864×896, B=1` | `252.186 us` | **`88.065 us`** | **`2.864×`** | `cos=0.9911`, `198.0 GB/s` |
| `MLA Q4 c_KV` (`Hq=32/128, T=4K/16K`, `evict50`) | `1895/12843/12752 us` | **`1004/6435/6389 us`** | **`1.887×–1.996×`** | `0.2656× / 0.3472×`, `cos=0.9965–0.9980` |
| `DeltaNet BF16-state` (`K=1/4/8/16`) | `21.3/35.7/55.9/99.9 us` | **`14.0/21.7/32.2/54.1 us`** | **`1.53×–1.85×`** (`6.35×` vs seq) | `1.0 MiB`, `cos=0.999988–0.999991` |
| **`Learned CDF u32` (`262K` keys)** | `33.449 us` | **`10.587 us`** | **`3.160×`** | **`0` mismatches (100% exact)** |
| `E2E Qwen2.5-0.5B B=1 P=512/2K/4K` | `36.01/37.67/29.31` | **`152.14/137.99/120.36 tok/s`** | **`4.225×/3.663×/4.107×`** | `100.0%` greedy agree, `logit_cos=0.968–0.976` |
| `E2E Qwen2.5-0.5B B=8 P=512` | `285.80` | `495.29 tok/s` | `1.733×` *(v4: `785.07`)* | `100.0%` greedy agree, `-1,157.4 MB` |

- **Honest boundaries (Receipts `(6)` & `(7)`):**
  1. **1-stage L2-ball `Vocab-Horizon`:** prunes only `1.60%–1.63%` on `Qwen2.5-0.5B` (`0.744×` `B=1`, `0.096×` `B=8` vs cuBLAS FP16); v4 auto-gates it off (`vh_active: false`), unlocking **`785.07 tok/s`** at `B=8` (vs `311.06 tok/s` in v3).
  2. **`per_hq_vec` vs `shared`:** vectorized per-`Hq` Split-K beat `shared` across **all 7** T4 micro geometries (incl. `Llama-8B-GQA 4K` `218.63` vs `482.09 us`, **`1.096×`** vs SDPA, and `Qwen2.5-0.5B 4K` **`3.460×`**). Batched `Llama-8B-GQA B=4 T=4096` remains `0.620×` vs Flash/cuDNN FP16 SDPA.
  3. **Pruning on isotropic data:** both `Holder-KV` (`cutoff=20.0`) and MLA `576-d` box pruning (`cutoff=14.0` on isotropic test data) prune `0.0%` while maintaining `box_violations = 0`.
  4. **Q4-SPEAR batch crossover:** W4A16 shines at `B=1` (**`4.225×`** E2E, `3.103×` GEMV) while `B=8` GEMV drops to `0.788×` vs dense (`495.29` vs `785.07 tok/s` v4 cuBLAS); dispatch W4A16 at `B<=2` and cuBLAS FP16 at `B>=4`.
- **Status:** v1, v2, Full-Stack v3/v4, `xeno_deltanet_cuda.cu`, `xeno_mla_zipkv_cuda.cu`, and `xeno_maxspeed_cuda.cu` (incl. **ULTRA-SPEED v1 + v2 Turbo**) are **`verified_t4_sm75`** (Receipt `(9)` `f34bae4`, `26/26` PASS, `ultra_q4_full 335.45 tok/s 9.421×`, `Q2 4K×4K 781.97 GB/s 8.615×`), and all standalone C++/CUDA v1 + **v2 Turbo** suites (plus `xeno_dsv41_csa2_kv_cuda.cu`) **and PyTorch E2E `Qwen2.5-0.5B-Instruct` `CUDAGraph`** are **`verified_gb10_sm121`** (standalone: **`21/21` invariants PASS**, `eval_gb10_receipt.py`: **`GO=25 NO-GO=9 FAIL=0`**, `Q4 GEMV 23.75 us 9.651×`, `Q2 lm_head 197.58 us 6.819×`, `lm_head b1_q4_us 304.67 us 4.650×`, [`docs/data/gb10_breakthrough_receipt_2026_12_26.json`](data/gb10_breakthrough_receipt_2026_12_26.json); **E2E `CUDAGraph`: `10/10` invariants PASS**, Full-Stack v4 **`123.58 / 112.83 / 105.50 / 880.34 tok/s`**, MAX-SPEED **`204.55 / 188.57 / 169.32 / 652.81 tok/s`**, ULTRA-SPEED v2 Turbo `ultra_q4_full` **`400.15 / 300.72 / 230.77 tok/s`**, [`docs/data/gb10_e2e_qwen_receipt_2026_12_26.json`](data/gb10_e2e_qwen_receipt_2026_12_26.json), `sha256: 13426dbf594d4a2a9dda7ee314fbb9e1654e710c45c3436e817cbbe7dd713239`). **`ultra_v2_gb10_sm121: verified_gb10_sm121`**.

## 3. Verification Matrix
- **GCC 13.3 `-O3 -mavx2 -mfma -ffp-contract=off -Wall -Wextra -Werror -std=c99 -DNDEBUG`**: `tests/test_zipkv.c` PASS, `tests/test_deltanet.c` PASS.
- **GCC 13.3 `-O3 -DXENO_FORCE_SCALAR -ffp-contract=off -Wall -Wextra -Werror`**: `tests/test_zipkv.c` PASS, `tests/test_deltanet.c` PASS.
- **ASan + UBSan**: `tests/test_zipkv.c` PASS, `tests/test_deltanet.c` PASS.
- **FTLC 0.4.23 (`-O3 -std=c99 -DNDEBUG -Wall -Wextra -Werror`)**: 6/6 suites PASS (`test_lastkv`, `test_hkv_l4`, `test_deltanet`, `test_zipkv`, `test_ds41_jewels`, `test_loop_engine`).
- **CMake + CTest**: `38/38` PASS (`31.79 s`).
- **Pytest (freshly compiled `.so`, incl. `sys.modules['torch'] = None; import xeno_py`)**: `41/41` PASS (`test_mla_zipkv_ref.py`, `test_zipkv.py`, `test_deltanet.py`, `test_ds41_jewels.py`, `test_dflash_tree.py`).
- **Colab Tesla T4 (`sm_75`, Receipt `(6)`, `88ae98c`)**: **`18/18` PASS** (`verification_pass: true`).
