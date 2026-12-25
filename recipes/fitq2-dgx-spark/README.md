# DGX Spark (`GB10`) Recipe: FITQ 2.0 (`fq0p5`–`fq6` + `plain8`)

**Target hardware:** NVIDIA DGX Spark (`GB10` Grace Blackwell, `sm_121` / `sm_121a`, 128 GB unified LPDDR5X @ 273 GB/s, 20-core Armv9.2 `aarch64`, 24 MiB L2, CUDA 13.0).  
**Stack:** [`core/xeno_fitq2.h`](../../core/xeno_fitq2.h), [`core/cuda/xeno_fitq2_cuda_math.cuh`](../../core/cuda/xeno_fitq2_cuda_math.cuh), [`core/cuda/xeno_fitq2_cuda.{h,cu}`](../../core/cuda/xeno_fitq2_cuda.cu), [`xeno_py/xeno_py/fitq2.py`](../../xeno_py/xeno_py/fitq2.py), and [`verify_gb10.py`](verify_gb10.py).

> **Status:** Prepared and host-verified on CPU (`x86_64` AVX2 + scalar C99 + CUDA device-math host emulation + upstream `Morrowmake/fitq` `vectors_v2/` parity).  
> **CUDA kernel runtime numbers on physical `GB10` (`sm_121`) have NOT yet been executed.**

---

## 1. Hard DGX Spark (`GB10`) Constraints

1. **Bounded `cudaMalloc` staging ONLY (`zero_copy = 0`, default `<= 2 GiB`).**
   - **NEVER** use `cudaHostRegisterMapped` (RW) — collapses throughput to `0.16 GB/s` on GB10 unified memory (see [`../dgx-spark/RESULTS_DGX_SPARK_GB10.md`](../dgx-spark/RESULTS_DGX_SPARK_GB10.md)).
   - **NEVER** rely on `cudaHostRegisterReadOnly` (unsupported on GB10).
   - `xeno_fitq2_cuda_linear_a8` automatically strip-tiles along `N` (16 rows/strip) so arbitrarily large layers stay inside `max_staging_bytes`.
2. **`nvidia-smi` reports `[N/A]` VRAM on GB10.**
   - [`verify_gb10.py`](verify_gb10.py) detects unified memory (`GB10` / `[N/A]`) and reports effective capacity from `/proc/meminfo` (`MemTotal` / `MemAvailable`).
3. **`aarch64` host build.**
   - [`run.sh`](run.sh) automatically omits `-mavx2 -mfma` on `aarch64` and compiles portable scalar C99 + `-ffp-contract=off` for the CPU reference path while compiling CUDA kernels for `-arch=sm_121` (overrideable via `CUDA_ARCH=sm_120`, etc.).

---

## 2. Turnkey Commands on DGX Spark

```bash
cd ~/xeno/recipes/fitq2-dgx-spark

# One-shot end-to-end: check -> build (CPU + CUDA) -> fetch vectors_v2 -> test -> bench
./run.sh all

# Or step-by-step:
./run.sh check          # Verify GPU, unified RAM, /dev/shm, nvcc, sm_121
./run.sh build          # Build CPU + libxeno_fitq2_cuda.so + bench_fitq2_cuda
./run.sh fetch-vectors  # Download Morrowmake/fitq vectors_v2/ via curl (no gh needed)
./run.sh test           # CPU tests + pytest + check_xeno_spec + GPU --self-test + vectors_v2
./run.sh bench          # GPU decode & __dp4a GEMV sweep -> results/gb10_fitq2_bench.json

# Test against any real FITQ 2.0 checkpoint (e.g. converted with Morrowmake/fitq)
CHECKPOINT_DIR=/path/to/Qwen3-8B-FITQ-3.5bpw STAGING_MIB=2048 MAX_TENSORS=16 BATCH_M=1 \
  ./run.sh bench-ckpt
```

Generated receipts land in `recipes/fitq2-dgx-spark/results/` (gitignored):
- `results/gb10_verify.json`: hardware telemetry, `vectors_v2` GPU/CPU `dot_u8_sha256` & `max_y_rot_err`, synthetic quantize/heal roundtrip.
- `results/gb10_fitq2_bench.json`: 15-code GPU decode (`ns/w`, `out GB/s`) + fused `__dp4a` GEMV on Qwen2.5-0.5B (`[896×4864]`, `[4864×896]`), Qwen3-8B (`[4096×14336]`, `[14336×4096]`), and Mistral 5 Nano latent expert (`[4096×768]`, `[768×4096]`) for `M ∈ {1, 8, 16}`.
- `results/gb10_ckpt_bench.json`: per-tensor kernel & wall time on a real `fitq_manifest.json` + `.safetensors` checkpoint.

---

## 3. What Is Verified Locally vs Pending on GB10

| Check | Status | Result |
|---|---|---|
| C99 `core/xeno_fitq2.h` scalar `-DNDEBUG` & AVX2 | **Verified locally** | `387/387` checks, `0 fails` |
| CUDA device math `xeno_fitq2_cuda_math.cuh` host emulation vs CPU | **Verified locally** | `15/15` codes × `1000` random tiles (`memcmp=0`), `dp4a` `dot_u8` exact |
| Upstream `Morrowmake/fitq` `vectors_v2/` (`single`, `sharded`, `e2e_256x512`) | **Verified locally (CPU)** | `33/33` tensors, `15/15` `dot_u8_sha256`, `max_y_rot=0.00e+00`, `max_y_a8=0.00e+00` |
| `bench_fitq2_cuda --self-test` on `sm_121` | **Pending GB10** | Run `./run.sh test` on Spark |
| `bench_fitq2_cuda --bench` throughput (`ns/w`, `GB/s`) | **Pending GB10** | Run `./run.sh bench` on Spark |
| Real FITQ 2.0 model checkpoint (`Qwen3-8B` / `Qwen3-30B-A3B`) | **Pending GB10** | Run `CHECKPOINT_DIR=... ./run.sh bench-ckpt` |

---

## 4. Generating Real Checkpoints with Upstream `Morrowmake/fitq` on GB10

```bash
git clone https://github.com/Morrowmake/fitq.git
cd fitq && pip install -e ".[cuda]"
fitq probe
fitq convert Qwen/Qwen3-8B /models/Qwen3-8B-FITQ-3.5bpw --bpw 3.5 --fast-conversion -y
fitq verify /models/Qwen3-8B-FITQ-3.5bpw
```

Then point `CHECKPOINT_DIR=/models/Qwen3-8B-FITQ-3.5bpw ./run.sh bench-ckpt` to validate `XENO` `Fitq2Reader` + `GB10` CUDA `__dp4a` kernels directly on the converted checkpoint.
