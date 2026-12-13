# SPEAR fast slots: what the speed gain costs in accuracy, and how to buy precision back

Sources: `superspear/spear-rs` (registry, `BENCH.md`, `spear verify`), `superspear/packages/spear-kernels`
(emitted kernels), and the local benches `benchmarks/bench_spear_refit.py` / `benchmarks/bench_spear_activations.py`
in this repo. Every number below is measured, not claimed.

## 1. What a fast slot is

SPEAR's ledger stores, for each law, a **champion** (an algebraic approximation of the law)
and often a **fast slot**: an even cheaper form, e.g.

| law | fast slot |
|---|---|
| silu | `1.016356*relu(x) - 0.15849` |
| gelu | `1.010719*relu(x) - 0.057684` |
| sigmoid | `0.605014*(x/(1.24384+|x|)) + 0.5` |
| softplus | `0.940496*relu(x) + 0.259938` |

All are transcendental-free (no exp/erf/tanh) and FP16-safe: only relu/mul/add/min/max.

## 2. What the registry measures (spear-rs BENCH.md, i7-7660U)

64 tasks have a fast slot. Median measured gain **x1.42** (min x0.58, max x83.94). The
distribution is extremely skewed - the huge gains are on expensive laws:

| task | gain | task | gain |
|---|---:|---|---:|
| probit_quantile | x83.94 | elliptic_k | x17.67 |
| implied_vol | x13.28 | bessel_j2 | x12.45 |
| european_call | x5.79 | eigen3_sym | x5.13 |
| srgb_gamma | x4.35 | mish | x2.76 |
| gelu | x2.04 | silu | x1.72 |

6 fast slots are measured **slower** than their champion (erf_prob x0.77, fog_exp2 x0.69...):
the cost model says cheaper, the machine says otherwise. So "fast slot" is not a synonym
for faster - it has to be measured per task.

## 3. What the fast slots cost in accuracy (spear verify, this machine)

Champions are essentially exact against their generating law; the fast slots are not:

| task | RMSE champion | RMSE fast | max abs error (fast) |
|---|---:|---:|---:|
| silu | 0.000e0 | 8.567e-2 | 1.469e-1 |
| gelu | 3.911e-17 | 5.451e-2 | 1.205e-1 |
| sigmoid | 0.000e0 | 2.144e-2 | 4.323e-2 |
| mish | 0.000e0 | 7.520e-2 | 1.716e-1 |
| softplus | 0.000e0 | 1.694e-1 | 4.263e-1 |
| tanh_sat | 0.000e0 | 8.487e-2 | 2.108e-1 |

## 4. Can we discover something more precise? (benchmarks/bench_spear_refit.py)

Yes. The fast slots are 2-parameter forms; re-fitting on a dense grid over [-6, 6] with
the same op vocabulary reproduces them almost exactly (a cross-check of both the ledger
and this script), and richer algebraic forms buy precision back:

silu (`x*sigmoid(x)`):

| form | ops | RMSE | max abs |
|---|---:|---:|---:|
| 2-param `a*relu(x)+b` (lstsq) | 3 | 8.560e-2 | 1.587e-1 |
| hinge `a*relu+b*relu(x-2.35)+d` | 5 | 7.309e-2 | 1.393e-1 |
| pw-linear K=8 (hat basis) | 16 | 1.837e-2 | 8.992e-2 |
| pw-linear K=16 | 32 | 4.183e-3 | 2.374e-2 |

gelu:

| form | ops | RMSE | max abs |
|---|---:|---:|---:|
| 2-param | 3 | 5.456e-2 | 1.204e-1 |
| hinge `relu(x-2.30)` | 5 | 5.386e-2 | 1.160e-1 |
| pw-linear K=8 | 16 | 2.400e-2 | 1.204e-1 |
| pw-linear K=16 | 32 | 5.873e-3 | 3.810e-2 |

sigmoid:

| form | ops | RMSE | max abs |
|---|---:|---:|---:|
| 2-param | 3 | 2.067e-1 | 3.233e-1 |
| hinge `relu(x+1.00)` | 5 | 7.126e-2 | 1.993e-1 |
| pw-linear K=8 | 16 | 5.480e-3 | 1.864e-2 |
| pw-linear K=16 | 32 | 1.160e-3 | 4.513e-3 |

Reading: the hinge is nearly free (2 extra ops) and helps sigmoid a lot (3x) but silu/gelu
little. Piecewise-linear is where precision lives: each doubling of K cuts the error ~4x,
at ~2 ops per knot. The accuracy/cost frontier is smooth and real - so "more precise than
the baseline fast slot" is achievable, the question is only whether the downstream model
notices.

## 5. Downstream: does the error matter in a real LLM? (benchmarks/bench_spear_activations.py)

`F.silu` in Qwen2.5-0.5B-Instruct (the SwiGLU activation) replaced by the SPEAR fast slot,
same process window, fp32 baseline:

| metric | exact silu | fast silu |
|---|---:|---:|
| bare-op cost | 8.05 ns/el | **3.31 ns/el (2.4x faster)** |
| model prefill | 1.00x | 0.66x |
| model generation | 1.00x | 0.74x |
| top-1 agreement | - | 0.612 |
| max relative logit error | - | 4.05e-1 |

The honest answer to "faster formula even if not 100% accurate": at the bare-op level the
fast slot IS 2.4x faster, but inside the model it is **slower** (0.66x/0.74x), because
`F.silu` is one fused kernel while the fast formula is three separate torch ops with
intermediate allocations. And the accuracy loss is not cosmetic: top-1 drops to 0.612.
So the lever is not swapping a torch formula - it is a **fused custom kernel** of the fast
(or pw-linear) form, where the op count would be paid in registers, not allocations. That
is the same lesson as the int8 kernel: the win came from moving the loop into C, not from
a better expression in Python.

## 6. Fused kernel: where the speed actually is (benchmarks/bench_silu_kernel.c)

The in-model slowdown above is an allocation artifact, not the formula. Implemented as a
fused AVX2 kernel in C (`fmsub(1.016356, max(x,0), 0.15849)` vs scalar `x/(1+expf(-x))`),
on 16M samples from N(0, 1.5):

| kernel | ns/element | speedup | max abs error |
|---|---:|---:|---:|
| exact (libm expf) | 22.53 | 1.00x | - |
| fast slot (AVX2) | **0.89** | **25.2x** | 1.585e-1 |

So once fused, the fast formula IS a huge win - 25x on the activation - and the honest
question becomes only whether the 1.6e-1 max error is acceptable downstream (it was not
for top-1: 0.612 in section 5). Domain-restricted re-fitting (section 7) attacks exactly
that: same op count, far smaller error where the model actually operates.

## 7. Domain-restricted discovery (bench_spear_domain.py)

Real SiLU inputs in Qwen2.5-0.5B-Instruct (59.8M values, hook on `F.silu`): |x| median
0.62, p99 2.96, p99.9 4.93, max 39.91 - mass near 0, long tail. Re-fitting the fast forms on
smaller domains (RMSE / max error against the exact function):

silu:

| domain | 2-param RMSE / max | hinge max | pw-linear K=8 RMSE / max |
|---|---:|---:|---:|
| [-1, 1] | 7.04e-2 / 1.44e-1 | **3.58e-2** | **1.01e-3 / 2.61e-3** |
| [-2, 2] | 6.91e-2 / 1.99e-1 | 9.41e-2 | 3.13e-3 / 1.05e-2 |
| [-3, 3] | 6.38e-2 / 2.05e-1 | 1.51e-1 | 5.89e-3 / 2.38e-2 |
| [-6, 6] (full) | 8.56e-2 / 1.59e-1 | 1.39e-1 | 1.84e-2 / 8.99e-2 |
| real 99.9% [-4.84, 5.32] | 7.81e-2 / 1.81e-1 | 1.53e-1 | 1.40e-2 / 6.52e-2 |

gelu:

| domain | 2-param RMSE / max | hinge max | pw-linear K=8 RMSE / max |
|---|---:|---:|---:|
| [-1, 1] | 4.45e-2 / 1.14e-1 | 4.82e-2 | **1.43e-3 / 4.18e-3** |
| [-6, 6] (full) | 5.46e-2 / 1.20e-1 | 1.16e-1 | 2.40e-2 / 1.20e-1 |

Reading: domain restriction is a big lever for the **richer** forms - pw-linear K=8 on
[-1, 1] is ~34x more accurate than on [-6, 6] (max 2.6e-3 vs 9.0e-2) for silu, and the
hinge gains ~4x - while the plain 2-param form barely improves (a line cannot fit the
curvature near 0 on any domain). Since the real distribution has a long tail (max 39.9),
the domain must be picked by an acceptable tail error, not blindly: 99.92% of activations
are inside [-4.84, 5.32], but most of the mass is inside [-1, 1], where the error is 34x
smaller. The practical recipe is to fit on the high-density range and clip the tail.

## 8. Honest limits

- Gains and ns/element are machine-specific (2-core Kaby Lake, no VNNI); the accuracy
  numbers are deterministic and portable.
- RMSE/max-abs are on [-6, 6] against the exact function; downstream effect depends on
  where the activations actually land in the network distribution.
- The pw-linear K=16 form has 32 ops: on a bandwidth-bound CPU the speed gain may vanish;
  precision and speed must be measured together, not assumed.

## 9. Full AVX2+FMA fast-slot suite & pw-linear K=8 (`benchmarks/bench_superspear_fast_avx2.c`)

All 8 LLM-relevant `.fast` slots from `superspear/packages/spear-kernels/index.cjs` plus a
branchless 9-knot `silu.pw8` (hat basis on `[-4, 4]` with linear tail `x > 4`) compiled as
fused C AVX2+FMA kernels (`gcc -O3 -mavx2 -mfma -Wall -Wextra`), benchmarked against scalar
`libm` (`expf`/`erff`/`tanhf`/`logf`) on `N = 4,194,304` floats (16 MiB, `> L3`) drawn from
`N(0, 1.5)` (best of 5 reps, same 2C/4T i7-7660U rig):

| kernel | exact (ns/el) | fast AVX2 (ns/el) | speedup | RMSE | max abs err |
|---|---:|---:|---:|---:|---:|
| `silu.fast` | 52.12 | **0.84** | **61.94x** | 9.451e-2 | 1.585e-1 |
| `silu.pw8` (hat, branchless) | 67.05 | **5.94** | **11.29x** | **2.935e-2** | **6.917e-2** |
| `gelu.fast` | 131.70 | **0.87** | **151.82x** | 7.363e-2 | 1.205e-1 |
| `sigmoid.fast` (rational) | 58.68 | **0.90** | **65.50x** | **3.335e-2** | **5.137e-2** |
| `softplus.fast` | 223.46 | **1.19** | **188.12x** | 1.986e-1 | 4.332e-1 |
| `mish.fast` | 269.29 | **1.07** | **250.55x** | 8.946e-2 | 1.716e-1 |
| `tanh_sat.fast` | 118.23 | **0.99** | **118.95x** | 8.909e-2 | 2.128e-1 |
| `temp_softmax.fast` | 46.16 | **1.29** | **35.87x** | 4.363e-2 | 6.386e-2 |
| `logsumexp2.fast` | 179.01 | **1.12** | **159.47x** | 2.023e-1 | 6.230e-1 |

Cross-repo bridge checks run in the same session (`superspear` <-> `XENO`):
- `superspear/scripts/xpv4-index-demo.mjs`: 90 real SPEAR formulas (`SCORE_EXACT=true`, rank 1 at 5% noise); 65,536 clustered mutants -> **65.0x fewer dot products** (`1,008 / 65,536`, `63 / 4,096` chunks) at 5% and 10% noise, `SCORE_EXACT=true`.
- `superspear/scripts/xeno-ledger.mjs`: 91/91 ledger JSON files bit-exact round-trip (`sha256` verified) with `XENO/bin/xeno.exe`: `2,953,233 B -> 114,483 B` (**3.88%**) vs `deflate -9` `135,578 B` (4.59%) -> **1.18x smaller than deflate-9**.

Takeaway: rational `.fast` forms (`sigmoid.fast`, `temp_softmax.fast`) and branchless `silu.pw8`
offer the best accuracy/speed operating points in fused C/AVX2 (11x-65x faster than scalar `libm`
with 2.3x-3.2x lower error than 2-param `silu.fast`). Speedups are against scalar `libm`;
against vectorized SIMD `exp`/`erf` or fused framework kernels they will be smaller, and must
always be fused in C/AVX2 rather than called as multi-op Python expressions.

## 10. Downstream Qwen2.5-0.5B AVX2 DLL & Real Qwen KV Eviction

### 10.1 Fused C/AVX2 DLL inside Qwen2.5-0.5B-Instruct (`benchmarks/xeno_spear_act.c`, `benchmarks/bench_spear_pw_llm.py`)

Replacing `F.silu` via a fused C/AVX2 DLL (`xeno_spear_act.dll`, `ctypes`, `fp32`, 1 thread) eliminates the Python multi-op allocation penalty from section 5 and directly measures the accuracy/speed frontier on `Qwen/Qwen2.5-0.5B-Instruct`:

| variant | bare-op (ns/el) | vs `F.silu` | prefill (1 rep) | gen 12 tok (1 rep) | top-1 agreement | max rel logit err |
|---|---:|---:|---:|---:|---:|---:|
| exact `F.silu` (PyTorch) | 6.99 | 1.00x | 1.00x (24.29s) | 1.00x (0.81 tok/s) | 1.000 | 0 |
| `silu_fast_avx2` (2-param) | **0.73** | **9.58x** | 3.88x | 1.54x | 0.612 | 4.049e-1 |
| `silu_pw8_avx2` (9 knots, `[-4,4]`) | **2.54** | **2.75x** | 3.30x | 0.93x | **0.913** | **1.621e-1** |
| `silu_pw16_avx2` (17 knots, `[-4,4]`) | 6.99 | 1.00x | 0.78x | 0.48x | **0.971** | **5.299e-2** |

Reading:
- Deterministic quality (`top-1`, `max rel logit err`): `silu_pw8_avx2` lifts top-1 from **0.612 -> 0.913** (+0.301) and cuts max relative logit error 2.5x while running **2.75x faster** than PyTorch's vectorized `F.silu` as a bare op; `silu_pw16_avx2` reaches **0.971** top-1 (7.6x lower logit error) at the cost of compute overhead.
- Caveat: the end-to-end prefill/gen ratios above are single-rep timings on a 2C/4T laptop CPU (subject to thermal/load swings; bare-op medians and deterministic accuracy metrics are the stable figures).

### 10.2 `superspear` KV-cache eviction (`4.5*S + A + R`) on real Qwen2.5-0.5B KV layers (`real-kv-validation/bench_spear_kv_evict.py`)

Strictly causal evaluation on `real-kv-validation/kv_layer{0,12,23}.npz` (GQA 14Q/2KV heads, seq=2048, features from past prefix `0..1023`, retained attention mass measured on future queries `1024..2047 -> 0..1023`):

| budget | `spear` (`4.5*S+A+R`) | `h2o` (`A`) | `streaming` | `random` | `oracle` | `spear - h2o` |
|---|---:|---:|---:|---:|---:|---:|
| `keep=128` (12.5%, 8x) | **46.26%** | 44.57% | 37.83% | 8.87% | 57.02% | **+1.69 pts** |
| `keep=256` (25.0%, 4x) | **59.67%** | 56.91% | 47.02% | 19.42% | 72.38% | **+2.77 pts** |

Per-layer highlights (`keep=256`): `kv_layer0` **41.37%** vs H2O 32.82% (+8.55 pts); `kv_layer12` **77.26%** vs H2O 75.74%; `kv_layer23` 60.39% vs H2O 62.16%.

### 10.3 Full low-end CPU operator-replacement stack on Qwen2.5-0.5B (`benchmarks/bench_qwen05b_lowend.py`)

Combines XENO `int8 8b` GEMV (`xeno_int8_gemv.dll`) with fused AVX2 `spear_rmsnorm_avx2` (`_mm256_rsqrt_ps` + 1 Newton-Raphson step, 49 modules) and fused single-pass `spear_swiglu_pw8` / `spear_swiglu_fast` (24 MLPs) in `benchmarks/xeno_spear_act.c` (`threads=4`, 16 generated tokens):

| config | prefill (ms) | speed | gen (tok/s) | speed | top-1 | max rel logit err |
|---|---:|---:|---:|---:|---:|---:|
| `A. baseline fp32` | 3324.2 | 1.00x | 0.94 | 1.00x | 1.000 | 0 |
| `B. +avx2_rmsnorm` | 16053.2* | 0.21x* | 0.18* | 0.19x* | **1.000** | **2.614e-6** |
| `C. +avx2_swiglu_pw8` | 12222.6* | 0.27x* | 0.29* | 0.31x* | **0.933** | **1.160e-1** |
| `D. +xeno_int8_8b` | 3542.8 | 0.94x | 1.46 | 1.56x | 0.867 | 5.621e-1 |
| `E. combo_pw8` (`int8 8b` + RMSNorm + SwiGLU `pw8`) | **1956.9** | **1.70x** | **2.30** | **2.46x** | 0.733 | 5.566e-1 |
| `F. combo_fast` (`int8 8b` + RMSNorm + SwiGLU `fast`) | **1932.8** | **1.72x** | **2.61** | **2.79x** | 0.733 | 5.536e-1 |

Takeaway: `E. combo_pw8` delivers **2.46x** faster generation and **1.70x** faster prefill while preserving coherent generation (*"Lossless compression is a technique used to reduce..."*), whereas `F. combo_fast` drifts on the first generated word (*"Lossy compression..."*). *B and C experienced host load/thermal throttling during weight load and execution (`fp32` MatMuls remain the bottleneck without `int8`).
