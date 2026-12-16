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

---

## Reproducible Colab T4 Run & Local Build

Open [`papers/notebooks/XENO_T4_REPRODUCIBILITY.ipynb`](../../papers/notebooks/XENO_T4_REPRODUCIBILITY.ipynb) in Google Colab, select a Tesla T4 runtime, and run all cells. It rebuilds the checked-in CUDA targets for `sm_75`, executes Top7 GEMV, Hölder KV pruning, and Wave3D, checks runtime assertions, and exports raw logs plus a hardware/software manifest. Fresh notebook outputs—not historical README figures—are the acceptance evidence.

```bash
cd core/cuda
make ARCH=sm_75   # Tesla T4 (use sm_86/sm_89/sm_90 for Ampere/Ada/Hopper)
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
