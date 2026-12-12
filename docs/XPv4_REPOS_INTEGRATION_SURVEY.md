# XPv4 repo survey and integration shortlist

Date: 2026-12-13. Method: `gh repo list bahira` filtered to `xpv4-*`, `plato`, `experiments`,
`xnt-gpu`, `xeno-audit-cli` (50 repositories), every README fetched and read. All numbers
below are quoted from each repository's own README, measured on its own machine
(i7-7660U, 2 cores, WSL, unless stated otherwise) - **nothing here was re-run on this
machine**. Treat them as the repos' claims, not as fresh measurements.

## Why the family exists

Each `xpv4-*-d128` repo is a domain demo of the same engine: build a page (256) / chunk (16)
hierarchy over 2^18-2^20 points in R^128, prune with the exact dual bound
`UB(B) = min(sum_d max(Q_d L_B[d], Q_d U_B[d]), <Q,mu_B> + |Q| R_B)`, and check the answer
against a brute-force FP32 oracle. The domain changes (CRISPR, sonar, Hopfield, portfolios,
Shannon decoding, splats, ...), the engine does not. The non-template repos are the
interesting ones: `xpv4-avx512`, `xpv4-cuda-d128`, `xnt-gpu`, `xpv4-kv-router`,
`xpv4-exact-vecdb`, `xpv4-xenosort`, `xpv4-plato-*`, `xpv4-quantum-d128`, `experiments`.

## Inventory (verified numbers from the READMEs)

### Engine, backends, index

| repo | what | key measured result (README) | state |
|---|---|---|---|
| `xpv4-avx512` | AVX-512 VNNI kernels for the box bound (`_mm512_dpwssd_epi32`) + exact `float x int8` L0 dot | bit-identical to AVX2 by construction (same int16 query) | standalone, testable |
| `xpv4-cuda-d128` | CUDA port of the D=128 search: one block per page, packed `atomicMax` | **COMPILE-UNVERIFIED** - never compiled, never run | needs a GPU |
| `xnt-gpu` | GPU compressed-space inference for `.xnt`: one CUDA block per XENO block, decode + fused multiply | **M1 prototype, unverified** - no CUDA hardware at authoring time | needs a GPU |
| `xpv4-d128` | GQA attention at D=128 over 1M keys | 7.065 ms vs 90.82 ms FP32 (12.9x, batch 1); 16/16 hits; index 299 MiB vs 1024 MiB (3.42x) | verified CPU |
| `xpv4-exact-vecdb` | zero-build exact vector search, dual AABB/ball B&B | Top-1 0.255/0.315 ms vs 27.48 ms brute force; 100% recall; 3.3x smaller index | verified CPU |
| `xpv4-xenosort` | Gray-code SimHash ordering vs the XPv4 hierarchy | 4.5x at mid signal, **0.8x (slower) at strong signal** | honest negative kept |
| `xpv4-kv-router` | KV cache in CPU RAM, GPU gets hot chunks + a 268-byte summary | 4,396 B vs 512 MiB (3,816x smaller transfer), `cos_vs_GT` 0.999917 on a strong needle | CPU reference, no GPU |

### Science / domain demos (same engine, different oracle)

| repo | measured (README) |
|---|---|
| `xpv4-crispr` | 0.596 ms min vs 32.65 ms brute force (**54.8x**), 0.79% chunks unpacked, bit-exact |
| `xpv4-ising-20q` | 0.812 ms min vs 965.41 ms (**1,188.6x**), 0.11% chunks, exact ground state |
| `xpv4-qubo-verify` | 24Q and 30Q branch-and-bound E_min equal the independent full-scan reference |
| `xpv4-rocs` | 2.365 ms min vs 452.66 ms (**191.4x**), 0.0244% chunks, Dinkelbach |
| `xpv4-sharpe` | 6.941 ms min vs 313.16 ms (**45.1x**), 3 Dinkelbach iterations |
| `xpv4-splat-ray` | 15.523 ms min vs 275.49 ms (**17.7x**), 9.82% chunks |
| `xpv4-symreg` | 1.001 ms min vs 18.74 ms (**18.7x**) |
| `xpv4-sonar-3d` | 0.375 ms vs 69.62 ms at beta=10 |
| `xpv4-fgt-63d` | 5.912 ms vs 83.89 ms exact GT at sigma=0.5 |
| `xpv4-hopfield-thermo` | F and `<E>` match GT at low beta; **coarse-graining not exact at high beta** (logged) |
| `xpv4-shannon-map` | MAP BER 1.000% vs hard-decision 15.850% at 0 dB |
| `xpv4-lattice-sieve` | 21.137 ms min vs 165.78 ms at min_dot=9000 |
| `xpv4-omp` | 86.742 ms vs 272.25 ms brute force; **OMP recovers 1/8 planted atoms** (honest) |
| `xpv4-coulomb` | **0.1x - slower than direct sqrt** (controlled negative) |
| `xpv4-quantum-d128` | ground state + Gibbs (F, `<E>`, S) over 2^20 Pauli-Z vertices, XPv4 pruning, oracle |
| `xpv4-grain-audio` | exact grain keeps the attack; the 16:1 compressed path does not |

### Cross-cutting

| repo | what it gives |
|---|---|
| `xpv4-plato-telepathy` | Plato's Key `(R, s)` fitted by Procrustes polar factor; adjoint query mapping, zero index rebuild; chain retention 100% A->B->C; **anchors are synthetic**, final cosine 0.997358 |
| `xpv4-plato-d128` | same at D=128 on 2^18 memories; `s = 1.85000` exact, orthogonality error 1.7e-12, top-1 retrieval agrees, 0 bound violations |
| `experiments` | measured experiments + live dashboard: XENO 0.6664 vs zstd-19 0.7714, lzma-9 0.7078; ZipNN ties at 0.6661 but is faster -> scope the claim to zstd/lzma; XPv4 argmax on real QKV 4/16 (int8) -> **0/16 (int4)** -> 16/16 (FP32), cause = tier-0 quantization |
| `xeno-audit-cli` | standalone XENO/XPv4 readiness audit + parity profiler + benchmark showcase |

## Integration shortlist

### On this machine (xeno-2765, CPU)

1. **`xpv4-avx512`** - add the VNNI bound kernels as an optional build target guarded by
   `__AVX512VNNI__`. This Haswell box cannot run them (no AVX-512), but the repo's point is
   bit-identity with AVX2, so it can be a CI/compile check here and a speed check elsewhere.
2. **`xpv4-kv-router`** - promote the CPU reference to a benchmark: it is the clearest
   statement of the project's memory-bandwidth thesis (268-byte summary + hot chunks instead
   of 512 MiB per step), and it runs on this machine.
3. **`xpv4-exact-vecdb`** - compare its 3.3x-smaller index against the XPv4 index already in
   `xeno-2765` on the same point cloud; keep whichever footprint wins at equal recall.
4. **`xpv4-quantum-d128` + `xpv4-qubo-verify`** - a Gibbs/ground-state bench whose oracle is
   independent (full scan), which is exactly the kind of cross-check the CTest suite likes.
5. **`experiments`** - reconcile its head-to-head table with `benchmarks/RESULTS_HEAD_TO_HEAD.md`
   (experiments: ratio 0.6664 on 169 tensors; here: 66.40 % on 290 tensors / 988.1 MB - close,
   different payloads); adopt its ZipNN scoping note.

### In the T4 GPU notebook

1. **`xpv4-cuda-d128`** - compile and run on `sm_75`, compare the GPU argmax with the host
   FP32 oracle. It is the ideal guest: written blind, never compiled.
2. **`xnt-gpu`** - build the `.xnt` block decoder on GPU and check bit-exact decode against
   the CPU path (same shard, same tensor, `memcmp == 0`).
3. **`xpv4-d128` GQA attention** - run the 1M-key attention on GPU and check hits/`min_cos`
   against FP32 softmax.
4. **Plato's Key alignment** - fit `(R, s)` per layer between a BF16 teacher and a 2-bit
   student, measure residual error before/after, then optional KD LoRA (the notebook
   `XENO_PLATO_QUANT_T4.ipynb`).
5. **`xpv4-avx512`** is not applicable on a T4 (x86 AVX-512 kernels, ARM/x86 host only).

## Caveats

- All numbers are the repos' own README claims; none were re-run here.
- The `-d128` family shares one template; integrating one means integrating the engine, not
  seventeen separate programs.
- `xpv4-cuda-d128` and `xnt-gpu` are unverified code - a T4 run is the first real proof, not
  a regression check.
- `experiments` shows that at int4 the XPv4 argmax on real QKV collapses (0/16): the pruning
  is sound, the tier-0 key quantization is the failure - relevant when wiring XPv4 into a
  quantized model path.
