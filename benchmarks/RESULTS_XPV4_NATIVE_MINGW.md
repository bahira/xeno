# XPv4 native kernel: compiled and measured on this machine

Date: 2026-12-12. Machine: Intel Haswell (AVX2/FMA, no AVX-512), Windows,
MinGW64 gcc, OpenMP 4 threads. Full log: `RESULTS_XPV4_NATIVE_MINGW.log`.

This answers an audit that could not clone or compile the repo elsewhere: the
sources are local here, so the real C kernel was built and run.

## Build

```
cmake -S . -B build-mingw -G "MinGW Makefiles" -DCMAKE_C_COMPILER=gcc -DCMAKE_BUILD_TYPE=Release
cmake --build build-mingw --target test_xpv4_codex_v8 test_xpv4_unprecedented --parallel 4
gcc -O3 -mavx2 -mfma -fopenmp -std=c99 -Icore benchmarks/bench_xpv4_cpu.c \
    -Lbuild-mingw/lib -lxeno_xpv4_codex -o build-mingw/bin/bench_xpv4_cpu.exe -lm
```

`bench_xpv4_cpu` is not a CMake target, hence the manual gcc line. It includes
`core/xeno_xpv4.h` (the one with `XENO_XPV4_CHUNK`), while the DLL is built from
`core/xpv4/xeno_xpv4.h`; the two headers differ (54.6 KB vs 13.6 KB) but the
`xpv4_*` ABI links fine.

## Test suites

| binary | result |
|---|---|
| `test_xpv4_codex_v8` | 17/17 sections, **failures=0**, 5.38 s |
| `test_xpv4_unprecedented` | 4/4, **failures=0**, 0.69 s (GIGA-1B 152.6x, 40Q 99.9975 % pruned) |

## Benchmark, D=64, Top-8 (INT8/Top-8 path), all `EXACT`

| N | data | Top-8 IP | Top-8 L2 | pruned |
|---|------|---------:|---------:|-------:|
| 64K | clustered | 1.44x | 1.96x | 99.61 % |
| 64K | isotropic | 0.58x | 1.23x | 0.00 % |
| 256K | clustered | 3.92x | 7.82x | 99.90 % |
| 256K | isotropic | 0.86x | 0.86x | 0.00 % |
| 1M | clustered | 10.03x | 15.00x | 99.90 % |
| 1M | isotropic | 0.88x | 1.05x | 0.00 % |

Softmax / Dinkelbach stay faster on isotropic data (1.4-2.5x) because they are
compared against a FP64 brute force, not the SIMD one.

## Honest reading

- **Exactness holds everywhere**: every line is `EXACT` and the correctness
  suite passes with 0 misses (`bound admissibility viol=0`, Dinkelbach err 1.7e-16).
- **The speedup is data-dependent, and that is the whole story.** On clustered
  data the bounds prune 99.9 % of chunks and the gain grows with N (1.4x at 64K
  to 10-48x at 1M). On isotropic data nothing is pruned and XPv4 is often
  **slower** than the SIMD brute force (0.58-1.23x). This matches the concern
  raised by the audit, now measured on the native kernel.
- The headline 1M numbers in the docs come from structured synthetic data; they
  do not generalise to isotropic embeddings. Real embeddings sit in between and
  must be measured.
- INT4 was not exercised by this driver (INT8 Tier-0 path).
