# DGX Spark recipe: Qwen4-35B-A3B-XENO

**Target hardware:** NVIDIA DGX Spark (GB10 Grace Blackwell, 128 GB unified LPDDR5X, 273 GB/s,
20-core Arm CPU, Blackwell GPU `sm_121`, DGX OS / Ubuntu arm64).
**Artifact:** [ichibanm/Qwen4-35B-A3B-XENO](https://huggingface.co/ichibanm/Qwen4-35B-A3B-XENO)
(33/33 `.xnt` shards, `113.65 → 75.38 GB`, `66.32 %`, bit-exact).

This recipe is honest about one hard fact first, then gives you everything that runs today.

---

## Status on DGX Spark

| Path | Runs on DGX Spark today? | Why |
|---|---|---|
| **Inspect the `.xnt` artifact** (headers, per-shard ratios, integrity) | ✅ yes | `inspect_xnt.py` is pure Python, no AVX2 needed |
| **Serve Qwen4 with vLLM + full benchmark + charts** | ✅ yes | vLLM supports GB10 (`sm_121`) on arm64 since the 2026 releases |
| **Native XNT streaming decode** (`load_xnt_into_model`) | ✅ yes | `xeno_cross.h` uses portable Arm64 decode (`-mcpu=native`, `schedule(dynamic, 4)`, zero-copy `xeno_v7_dec_ptrs`, `>> 12`): **5.82 GB/s** on `mode 3` across all 33 shards, bit-exact (`0` SHA-256 mismatches); see [`RESULTS_DGX_SPARK_GB10.md`](RESULTS_DGX_SPARK_GB10.md) |
| **Batched CUDA `sm_121` XNT1 decode** (`xeno_xnt_cuda_v3.cu`) | ✅ yes | Single-grid batched shard decoder (`0 B` spill, `40` regs): **38.59 GB/s** kernel (`2.95 s` for `113.64 GB` `mode 3`, peak `40.26 GB/s`, shard 33 `39.0×` vs serial launches); see [`RESULTS_DGX_SPARK_GB10.md`](RESULTS_DGX_SPARK_GB10.md) |
| **Unpack `.xnt` → `.safetensors` on the Spark** | ✅ yes | Same bit-exact path; unpack now defaults to `shard_name(n)` so `model.safetensors.index.json` resolves directly |
| **NEON-optimized CPU decode** | ✅ done (portable path) | NEON kernels in `xeno_cross.h` (commits `d5a3fbf`/`92f6e7b`): parity `20/20` on aarch64, 128 MB bench **8.54 GB/s dec** vs 7.99 scalar, enc 4.58 vs 2.68, cross-decode bit-exact; OpenMP 1t 0.56 → 16t 5.16 GB/s |

The `.xnt` format and payloads are unchanged. On x86_64 the AVX2 path is used exactly
as before; on Arm64 the scalar/NEON fallback decodes the same bytes bit-exactly. On GB10
the optimized Arm64 path decodes at **5.82 GB/s** and the `sm_121` CUDA batched kernel at
**38.59 GB/s** (measured, see [`RESULTS_DGX_SPARK_GB10.md`](RESULTS_DGX_SPARK_GB10.md)).

---

## Hardware facts (checked against NVIDIA's docs)

| Spec | DGX Spark |
|---|---|
| Superchip | GB10 Grace Blackwell |
| CPU | 20-core Arm (10× Cortex-X925 + 10× Cortex-A725) |
| GPU | Blackwell, 5th-gen Tensor Cores, `sm_121`, 6,144 CUDA cores |
| Memory | 128 GB LPDDR5X unified (CPU+GPU), 256-bit, **273 GB/s** |
| AI compute | up to 1 PFLOP FP4 (sparse) |
| OS | NVIDIA DGX OS (Ubuntu arm64) |

Roofline for this model on one Spark: a dense read of all `113.65 GB` of BF16 weights per
token caps decode at **~2.4 tok/s**; with MoE routing (`A3B` ≈ 3 B active params ≈ 6 GB read
per token) the bandwidth bound is **~45 tok/s**. These are ceilings, not measurements.

---

## Quick start

```bash
# 0. prerequisites: DGX OS, python3, pip, git
git clone https://github.com/bahira/xeno-2765.git
cd xeno-2765/recipes/dgx-spark
pip install -r requirements.txt

# 1. audit the compressed artifact (works on Arm64)
hf download ichibanm/Qwen4-35B-A3B-XENO --repo-type model --local-dir ./Qwen4-35B-A3B-XENO
./run.sh inspect ./Qwen4-35B-A3B-XENO

# 2. serve + benchmark a runnable checkpoint (see "Serving" below)
./run.sh serve <model-dir-or-id> -- --max-model-len 4096 --gpu-memory-utilization 0.90
./run.sh bench --model <served-model-name> --concurrency 1 2 4 8

# 3. charts
./run.sh charts
```

`run.sh check` prints the machine, the arch verdict for the XNT decoder, and the GPU status.

---

## Serving Qwen4 on the Spark

The BF16 weights are `113.65 GB` on a `128 GB` unified-memory box, and DGX OS + CUDA +
vLLM need memory too. **BF16 full-context serving is at the edge of OOM**; options that
actually fit:

1. A quantized checkpoint (AWQ/GPTQ/NVFP4) of the same model, served by vLLM.
2. BF16 with a short context (`--max-model-len 2048..4096`, `--enforce-eager`,
   `--gpu-memory-utilization 0.92`), accepting a small KV cache.
3. Two Sparks pooled (256 GB) for BF16 + long context.

`./run.sh serve` is a thin wrapper around `vllm serve`; it does not hide flags:

```bash
./run.sh serve Qwen/Qwen4-35B-A3B \
  -- --max-model-len 4096 --gpu-memory-utilization 0.90 --enforce-eager
```

To serve the XENO artifact specifically, rebuild safetensors first (on the Spark it
works through the scalar path, slowly; on x86_64 it uses AVX2):

```bash
python xnt.py unpack --shards 1-33   # ~114 GB disk
```

---

## Benchmark

`bench_vllm.py` talks to any OpenAI-compatible endpoint and measures, per concurrency
level (`1 2 4 8` by default): TTFT, TPOT (ms/token), output tok/s, request/s, and GPU
memory via `nvidia-smi`. Results go to `results/bench.json`.

```bash
./run.sh bench --model my-served-name --concurrency 1 2 4 8 --max-tokens 128
```

`inspect_xnt.py` parses every `.xnt` header (no decode) and reports per-shard raw size,
stored size, ratio, tensor counts and offset integrity → `results/inspect.json`.

`charts.py` turns both JSON files into PNG + SVG: throughput vs concurrency, TTFT/TPOT,
per-shard ratio distribution, GPU memory. Output in `results/charts/`.

Everything is file-based: delete `results/` and re-run to regenerate.

---

## Files

| File | Role |
|---|---|
| `run.sh` | dispatcher: `check`, `inspect`, `serve`, `bench`, `charts`, `all` |
| `inspect_xnt.py` | Arm64-safe `.xnt` header audit → `results/inspect.json` |
| `bench_vllm.py` | OpenAI-compatible load benchmark → `results/bench.json` |
| `charts.py` | JSON → `results/charts/*.png/.svg` |
| `requirements.txt` | numpy, matplotlib, huggingface_hub (vLLM installed separately on DGX OS) |

---

## Arm64 status

The codec in `xeno_py/xeno_py/xeno_cross.h` used to be AVX2-only (unguarded `_mm256_*`
intrinsics, `-mavx2 -mbmi2 -mfma` hardcoded in `v7.py`). It now has a portable scalar
fallback selected automatically when `__AVX2__` is undefined (Arm64) or when
`-DXENO_FORCE_SCALAR` is set. `v7.py` drops the x86 flags on non-x86 hosts.

Correctness is checked by `xeno_py/tests/test_portable_parity.py`: both builds encode the
same payload byte-for-byte, and each decoder decodes the other's payload bit-exactly
(v7 and v7e modes, gaussian/uniform/constant-exponent/zeros/few-symbols workloads).

The scalar path is the correct reference, not a tuned kernel: on GB10 it now
measures **5.82 GB/s** on `mode 3` after tuning (`schedule(dynamic,4)`,
zero-copy `xeno_v7_dec_ptrs`, `>> 12`), and the batched `sm_121` CUDA decoder
reaches **38.59 GB/s** (see [`RESULTS_DGX_SPARK_GB10.md`](RESULTS_DGX_SPARK_GB10.md)).
The next step is a hand-tuned NEON implementation of the v7 decode/encode block
loops (the v7e range coder is already scalar and portable), validated against
the same parity test, then measured with `bench_vllm.py` and the loader timing.

If you need the AVX2 speed today, decode once on an x86_64 machine and ship
`.safetensors`; the Spark then only serves the model.

---

## Honest limits

- Every benchmark number must come from your Spark run; none is hardcoded here.
- `inspect_xnt.py` validates headers and offsets, not tensor contents (that requires the full decoder). §2 notebook (`XENO_DGX_Spark.ipynb`) quick mode validated on GB10: 3 shards, 634 tensors, 8.84 GB raw decoded, 0 SHA-256 mismatch (`docs/data/claims_2026-12-25.json`); only 3 of 33 shards downloaded, full 75.38 GB model not held in RAM, cell 6 (`RUN_FULL`) not run.
- CPU decode on GB10 is measured (5.82 GB/s tuned scalar, 38.59 GB/s CUDA); NEON decode 8.54 GB/s (128 MB bench). `xpv4-d128` GQA NEON port measured (B=1 0.396 ms, 2,372 q/s).
- vLLM on GB10 is a fast-moving stack: pin versions in your environment and record them in the JSON.
- The 273 GB/s bandwidth is shared by CPU and GPU; concurrent CPU work (e.g. a running `inspect`) steals from decode.
