<div align="center">

# XENO CUDA Kernels (`core/cuda/`)

**Standalone, Auditable `sm_75+` CUDA Sources Verified on Tesla T4**

[![CUDA](https://img.shields.io/badge/CUDA-sm__75%2B%20T4-76b900?logo=nvidia&logoColor=white)](#kernels)
[![Colab T4](https://img.shields.io/badge/Colab-XENO__T4__REPRODUCIBILITY-f9ab00?logo=googlecolab&logoColor=white)](../../papers/notebooks/XENO_T4_REPRODUCIBILITY.ipynb)
[![Audit](https://img.shields.io/badge/Gap%20Closure-Notebook%20Extracted-3fb950)](../../docs/XENO_PAPERS_GAP_ANALYSIS.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](../../LICENSE)

**[XENO Root](../../README.md)** · **[T4 Reproducibility Notebook](../../papers/notebooks/XENO_T4_REPRODUCIBILITY.ipynb)** · **[T4 Rerun Audit](../../papers/XENO_T4_RERUN_2026-12-04.md)** · **[Codex v8 XPv4 Audit](../../docs/research/CODEX_V8_XPV4_VERIFICATION.md)**

</div>

Standalone CUDA kernel sources extracted verbatim from [`papers/notebooks/XENOCLEAN_T4_2026-12-04.ipynb`](../../papers/notebooks/XENOCLEAN_T4_2026-12-04.ipynb) (closing the "notebook-only GPU source" gap flagged in [`docs/XENO_PAPERS_GAP_ANALYSIS.md`](../../docs/XENO_PAPERS_GAP_ANALYSIS.md)).

---

## Kernels

| File | Kernels | Target & Verified T4 (`sm_75`) Numbers |
| :--- | :--- | :--- |
| [`xeno_top7_3bit_v2.cu`](xeno_top7_3bit_v2.cu) | `gemv_top7_3bit_v2`, `gemv_bf16_raw_u4` | Warp-coalesced 1024-weight super-tile + 64-bit register `lut64` (`0` spill). T4 rerun: **`0.209 ms`** (**`320.38 GB/s`** effective vs `0.685 ms` raw `uint4`). |
| [`xeno_dp4a_exact.cu`](xeno_dp4a_exact.cu) | `bucket_dp4a_kernel` | Exact 9-bit → INT8 `__dp4a` split on Turing `sm_75`. Verified on real `Qwen2.5-0.5B down_proj`: `Run1 == Run2` bit-exact, `max|dy| = 6.77e-8..8.18e-8` vs FP64. |
| [`xeno_qwen_top15.cu`](xeno_qwen_top15.cu) | `gemv_t15_1w`, `gemv_t15_sk`, `embed_t15`, `unpack_t15` | Lossless Top15-4Bit (**`−24.7%` VRAM**, **`68/68` exact tokens**) + FP16 scratchpad unpack for hybrid cuBLAS prefill. |
| [`xeno_holder_kv.cu`](xeno_holder_kv.cu) | `kv_hf`, `kv_bf` | Fused Hölder exponent-envelope KV pruning (`524,288` tokens): **`97.50%`** pruned, **`100%` recall** (`2136 == 2136`), **`16.48×–19.15×`** on T4. |
| [`xeno_wave3d.cu`](xeno_wave3d.cu) | `wave3d_xeno_step`, `xeno_mark`, `xeno_init`, `verify_3d` | Compressed-space 3D wave PDE (`512^3 = 134.2M` voxels): **`98.61%`** pruned, `1536 → 24.3 MiB`, **`0` diffs** (`--fmad=false`), **`55.67×–60.78×`**. |
| [`xeno_xpv4_dp4a.cu`](xeno_xpv4_dp4a.cu) | `xpv4_quantize_query_kernel`, `xpv4_dual_ub_dp4a_kernel`, `xpv4_l0_argmax_dp4a_kernel` | Codex v8.0 XPv4 15-bit `__dp4a` dual `min(UB_box, UB_ball)` + branchless `b4` + lock-free 64-bit `atomicMax` `phi(f)` + `extern "C"` ABI for `ctypes.CDLL` (`~1.7 s` build, T4 `D=64`: **`0.908 ms`** `B=1` / **`2.105 ms`** `B=16`). |
| [`xeno_vocab_horizon.cu`](xeno_vocab_horizon.cu) | `vh_aabb_bounds`, `vh_seed_page`, `vh_fused_argmax`, `vh_bf` | `v1.0-M1` (`#58`): Fused exact AABB branch-and-bound LM-head (`V=151,936`, `D=896`, `2,374` super-pages of `64` rows, 512-cluster control). **Verified T4 (`sm_75`, CUDA 13.0, [`t4_repro_2026-12-16.json`](../../docs/data/t4_repro_2026-12-16.json))**: **`0.126 ms`** vs `6.339 ms` `vh_bf` (**`50.17×`**, `~17.8×` vs cuBLAS `2.244 ms`), **`99.79%`** pruned (`5/2374` pages opened), **`Match=TRUE`** (`argmax 12605 == 12605`). |
| [`xeno_zipkv_cuda.cu`](xeno_zipkv_cuda.cu) | `xeno_splitzip_bf16_decode_vec8_kernel`, `xeno_zipkv_attend_nibble12_splitk_kernel` | **Verified T4 (`sm_75`, Receipt `(6)` `88ae98c`, [`t4_breakthrough_receipt_2026_12_26.json`](../../docs/data/t4_breakthrough_receipt_2026_12_26.json))**: BF16 `vec8` **`115.473 GB/s`** (`1.52×` vs v1, `memcmp == 0`), FP8 E5M2 `84.372 GB/s`, Nibble-12b `4K×128` Split-K **`45.40 us`** (**`108.49×`**, `err = 5.588e-09`); Full-Stack v4 E2E `Qwen2.5-0.5B` Graph **`124.17 / 113.67 / 101.92 / 785.07 tok/s`**. **`verified_gb10_sm121`** ([`gb10_breakthrough_receipt_2026_12_26.json`](../../docs/data/gb10_breakthrough_receipt_2026_12_26.json), [`gb10_e2e_qwen_receipt_2026_12_26.json`](../../docs/data/gb10_e2e_qwen_receipt_2026_12_26.json) `sha256: 13426dbf594d4a2a9dda7ee314fbb9e1654e710c45c3436e817cbbe7dd713239`): BF16 `vec8` **`127.411 GB/s`** (`136.870 GB/s` enc, `memcmp == 0`), FP8 E5M2 **`137.564 GB/s`**, Split-K **`49.19 us`** (**`102.96×`**, `err = 5.588e-09`); **Full-Stack v4 E2E `Qwen2.5-0.5B` Graph `123.58 / 112.83 / 105.50 / 880.34 tok/s`** (**`1.352× / 1.137× / 1.097× / 1.144×`** vs SDPA, `64/64` & `384/384` exact, `-73.8 to -1,133.8 MB` VRAM; micro `per_hq_vec` trails GB10 Flash/cuDNN SDPA `0.187×–0.744×`). |
| [`xeno_deltanet_cuda.cu`](xeno_deltanet_cuda.cu) | `xeno_dn_conv1d_silu_chunk_kernel`, `xeno_dn_verify_chunk_reg_kernel`, `xeno_dn_rmsnorm_1pw_kernel`, `xeno_dn_state_xor_u32_kernel`, `xeno_dn_state_edit_f32_kernel` | **Verified T4 (`sm_75`) & GB10 (`sm_121`)**: Qwen4-35B-A3B shape (`B=1, Hk=16, Hv=32, Dk=128, Dv=128, L_conv=4`). T4: `K=4/8/16` **`2.337× / 2.992× / 3.667×`** (`320.4–560.6 GB/s`). **GB10 `sm_121`**: `K=4/8/16` **`22.55 / 34.84 / 57.18 us`** (**`2.546× / 3.292× / 4.021×`**, **`744.1–1,173.6 GB/s`**, `err_out <= 3.58e-07`, `err_state <= 1.12e-08`, `xor_diffs = 0`). `state_edit_cuda` (`xeno_cuda_deltanet_state_edit_f32`): **`unverified_no_gpu`**. |
| [`xeno_mla_zipkv_cuda.cu`](xeno_mla_zipkv_cuda.cu) | `xeno_mla_append_ckv_bf16_kernel`, `xeno_mla_decode_ckv_bf16_kernel`, `xeno_mla_attend_absorbed_splitk_kernel`, `xeno_mla_attend_reduce_kernel` | **Verified T4 (`sm_75`) & GB10 (`sm_121`)**: DeepSeek MLA `c_KV` (`d_c=512, d_rope=64, G_TILE=8`, `memcmp == 0`, `0` box viol., `0` ovf., `0.75041×` / `0.77814×` comb., `max_abs_err = 0.0`). T4: `0.9995×–1.0153×`. **GB10 `sm_121`**: `Hq=32/4K` **`678.51 us`** (`1.020×`), `Hq=32/16K` `2,223.38 us` (`0.979×`), `Hq=128/4K` **`3,101.02 us`** (`1.026×`). |
| [`xeno_maxspeed_cuda.cu`](xeno_maxspeed_cuda.cu) | `xeno_q4_spear_gemv_f16_kernel`, `xeno_q4_spear_swiglu_gemv_f16_kernel`, `xeno_mla_q4_spear_attend_splitk_kernel`, `xeno_dn_verify_chunk_bf16state_kernel`, `xeno_learned_cdf_lookup_u32_kernel`, + **ULTRA-SPEED v1/v2** (`xeno_{q4,q2}_spear_*_b1_kernel`, `xeno_rmsnorm_f16_kernel`, `xeno_rope_qk_f16_kernel`, `xeno_{q4,q2}_spear_gemv_res_f16_kernel`, `xeno_gqa_q4_spear_{append,attend_splitk}_*`) | **Verified T4 (`sm_75`, Receipt `(9)` `f34bae4`, `26/26` PASS, `sha256: f59144dd...0027`)**: **v2 Turbo** Q4 GEMV **`95.23 us` (`6.641×`, `352.35 GB/s`)**, SwiGLU **`54.82 us` (`4.597×`)**, Q2 GEMV `4K×4K` **`42.91 us` (`8.615×`, `781.97 GB/s`)**, `lm_head b1_q4_us` **`867.91 us` (`3.780×`)**, GQA Q4 win576 **`3.291× / 4.525×`**, MAX-SPEED E2E **`173.93 / 155.86 / 134.48 / 490.71 tok/s`**, `ultra_q4_full` **`335.45 / 274.32 / 223.00 tok/s`** (`9.421× / 7.469× / 7.536×`, greedy `75% / 100% / 100%`), `ultra_q4_win576` **`330.43 / 324.60 / 325.59 tok/s`**. **GB10 (`sm_121`) standalone v1 & v2 Turbo + PyTorch E2E (`verified_gb10_sm121`, `GO=25 NO-GO=9 FAIL=0`, [`gb10_e2e_qwen_receipt_2026_12_26.json`](../../docs/data/gb10_e2e_qwen_receipt_2026_12_26.json) `sha256: 13426dbf594d4a2a9dda7ee314fbb9e1654e710c45c3436e817cbbe7dd713239`)**: Q4 GEMV `B=1` **`23.75 us` (`9.651×`, `1,412.9 GB/s`)** (`B=8` `0.977×`), SwiGLU **`17.06 us` (`4.668×`, `1,022.0 GB/s`)**, Q2 **`24.30 / 197.58 us` (`7.888× / 6.819×`, `1,380.8 / 1,378.0 GB/s`)**, `lm_head b1_q4_us` **`304.67 us` (`4.650×`, `893.7 GB/s`)**, QKV **`4.701× / 4.077×`**, GQA Q4 win576 **`2.942× / 2.948×`**, Learned CDF **`2.284×`**; **E2E `Qwen2.5-0.5B` Graph**: MAX-SPEED **`204.55 / 188.57 / 169.32 / 652.81 tok/s`** (`2.175× / 1.905× / 1.750× / 0.834×`, `100.0%` greedy), **`ultra_q4_full` `400.15 / 300.72 / 230.77 tok/s`** (**`4.257× / 3.016× / 2.380×`**, **`100.0%` greedy**), `ultra_q4_win576` **`399.72 / 389.05 / 396.86 tok/s`** (raw PTQ `mix`/`q2` honest `NO-GO`). |
| [`xeno_dsv41_csa2_kv_cuda.cu`](xeno_dsv41_csa2_kv_cuda.cu) | `xeno_csa2_fp8_attend_splitk_kernel`, `xeno_csa2_splitzip_fp8_append/decode/attend_kernel`, `xeno_csa2_q4_spear_append/attend_kernel` | **`verified_gb10_sm121`** ([`gb10_breakthrough_receipt_2026_12_26.json`](../../docs/data/gb10_breakthrough_receipt_2026_12_26.json)): Matches TensorFold DeepSeek-V4.1-Flash CSA2 (`NOPE=448 + RoPE=64`, `584 B/tok`). **Opt-in Q4-SPEAR `368 B/tok`**: **`0.63014×` (`-37.0%` KV UMA)**, **`1.025×–1.072×`** (`GO` `3/4`, sparse `n_active=2048`: **`1.0720×`**, `cos=0.9949–0.9969`). Honest `NO-GO`: lossless `SplitZip-FP8 E4M3` (`memcmp == 0`, `err == 0.0`) hits `3.26%` escape rate on tile-scaled E4M3 (`1.029×` size, `0.36×–0.97×`). |
| [`xeno_dsv41_csa2_q2h8_cuda.cu`](xeno_dsv41_csa2_q2h8_cuda.cu) + [`bench_dsv41_csa2_q2h8_cuda.cu`](bench_dsv41_csa2_q2h8_cuda.cu) | `xeno_csa2_q2h8_prepare_q_kernel`, `xeno_csa2_q2h8_append_kernel`, `xeno_csa2_q2h8_attend_splitk_kernel`, `xeno_csa2_q2h8_merge_inv_fwht_kernel` | **`csa2_q2h8_cuda_sm75: unverified_no_gpu`**, **`csa2_q2h8_cuda_sm121: unverified_no_gpu`**. Opt-in companion (`256 B/tok`: **`-56.16%`** vs `584 B/tok` FP8, **`-30.43%`** vs `368 B/tok` Q4-SPEAR) using absorbed-latent Identity A (`mu_c`) + Block-64 FWHT. CPU ref ([`tests/test_dsv41_csa2_q2h8_ref.py`](../../tests/test_dsv41_csa2_q2h8_ref.py)): `cos=0.9839`, `attn_cos=0.9993` (`zero_copy=0`, explicit `stream_ptr`, uniform `0xFFFFFFFFu` shuffles). |
| [`xeno_e8_cuda.cu`](xeno_e8_cuda.cu) | `xeno_h8_fwht64_f16_kernel`, `xeno_rmsnorm_h8_fwht64_f16_kernel`, `xeno_q2_h8_gemv_f16_kernel`, `xeno_q2_h8_swiglu_gemv_f16_kernel` (`5` `extern "C" int` launchers) | **`q2_h8_cuda_sm75: unverified_no_gpu`**, **`q2_h8_cuda_sm121: unverified_no_gpu`**. GPU port of Synergy S2 [`core/xeno_e8_codec.h`](../xeno_e8_codec.h) (`2.25 bits/w`, `0.140625×`, `2.0 KiB` `__shared__` H8 LUT, Block-64 warp-register FWHT for any `K % 64 == 0` incl. `K=896`). CPU parity & SQNR (`10.04–10.12 dB`) verified via [`tests/test_e8_cuda_ref.py`](../../tests/test_e8_cuda_ref.py). **GB10 (`sm_121`) Phase 1 diagnostic receipt** ([`gb10_e8_cuda_receipt_2026_12_26.json`](../../docs/data/gb10_e8_cuda_receipt_2026_12_26.json), `sha256: 5223e5eb159c87727a7d7751df97b7f1d1b61d1df2fb74adb1ac3a95693c403f`, `shmem_delta_kib=0`): out-of-L2 `4K×4K` **`30.67 us` (`3.30×–3.58×`, `1,094 GB/s`)**, `lm_head 152K×896` **`270.61 us` (`1,006.1 GB/s`)**, `EQ` outlier **`cos=0.9703`** (`+5.93 dB`), FP16 `rel_err = 0.00037–0.00040` (`<= 1` ULP FP16); honest `NO-GO` on L2-warm `SwiGLU 4864×896` (`22.45` vs `16.90 us`, **`0.753×`** vs `24 MiB` L2). |

---

## Reproducible Colab T4 Run & Local Build

Open [`papers/notebooks/XENO_T4_REPRODUCIBILITY.ipynb`](../../papers/notebooks/XENO_T4_REPRODUCIBILITY.ipynb) in Google Colab, select a Tesla T4 runtime, and run all cells. It rebuilds the checked-in CUDA targets for `sm_75`, executes Top7 GEMV, Hölder KV pruning, and Wave3D, checks runtime assertions, and exports raw logs plus a hardware/software manifest. Fresh notebook outputs—not historical README figures—are the acceptance evidence.

```bash
cd core/cuda
make ARCH=sm_75   # Tesla T4 (use sm_86/sm_89/sm_90 for Ampere/Ada/Hopper, sm_121 for DGX Spark GB10)
```

### 2026-12-15 T4 Verification (`XENO_T4_NEXT_2026_12_15.ipynb`)

Archived raw telemetry: [`docs/data/t4_next_2026-12-15.json`](../../docs/data/t4_next_2026-12-15.json) · Notebook (Cell 14 fixed for Cells 14–18): [`papers/notebooks/XENO_T4_NEXT_2026_12_15.ipynb`](../../papers/notebooks/XENO_T4_NEXT_2026_12_15.ipynb).

- **`Top7-3Bit`** (`4096×8192`): `0.200 ms` vs `0.464 ms` (`2.32×`, **`335.84 GB/s`** eff. BF16, `max|dy|=2.615e-05`).
- **`Hölder KV`** (`524,288` tokens): `97.50%` pruned, `2136/2136` hits (`100%` recall), `0.081 ms` vs `1.572 ms` (**`19.41×`**).
- **`XENO-WAVE 3D`** (`512³`): `98.61%` pruned, `1536.0 → 24.3 MiB` (`63.1×`), `1.47 ms` vs `91.87 ms` (**`62.65×`**), `0` diffs.
- **Throttling diagnostic**: under sustained load (`~68 W`, `64 °C`), T4 SM clock throttles to `780–870 MHz` (median `810` of `1590 MHz`).
- **2-Pass Reduction & Pinned H2D**: `reduce2pass` **`39.13×–85.01×`** (`263.5 GB/s` at 67M elems) and pinned H2D `5.494 ms` vs `14.672 ms` (`2.67×`, **`98.8%`** overlapped with matmul).

---

## Honest Caveats

- These files are **not built in CPU-only CI** (no NVIDIA GPU on GitHub Actions CPU runners).
- In the 2026-12-04 T4 control rerun ([`papers/XENO_T4_RERUN_2026-12-04.md`](../../papers/XENO_T4_RERUN_2026-12-04.md)), eager Top15-4Bit inference dropped from `27.44` to `17.9 tok/s` (`−35%`) while `Exact=68/68` and `−24.7%` VRAM reproduced identically; root cause remains open.
- Never fuse WMMA with on-the-fly decompression at large batch (`B=256` collapsed to **`0.14×`** vs cuBLAS); always unpack via `unpack_t15` into an FP16 scratchpad + cuBLAS.
