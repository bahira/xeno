# DGX Spark Recipe: Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)

**Target hardware:** NVIDIA DGX Spark (`GB10` Grace Blackwell, `sm_121a`, 128 GB unified LPDDR5X @ 273 GB/s, 20-core Armv9.2, 24 MiB L2 / 18 MiB persisting L2, CUDA 13.0).  
**Companion upstream engine:** [`andginja/spark.cu`](https://github.com/andginja/spark.cu) (`v9.0`, MIT license) + [`andginja/Mistral-5-Nano-95B-A7B-EAGLE3-3Tap`](https://huggingface.co/andginja/Mistral-5-Nano-95B-A7B-EAGLE3-3Tap) (*Mistral 5 Ecosystem Open-Weight License*).

> **Status:** Prepared for future DGX Spark validation (**not yet executed on GB10 for Mistral 5 Nano**).  
> Numbers attributed to `spark.cu` below are **source-reported** from its README/headers, not locally reproduced on this CPU-only machine.

---

## 1. Hard DGX Spark (`GB10`) Constraint (Verified by XENO)

From [`../dgx-spark/RESULTS_DGX_SPARK_GB10.md`](../dgx-spark/RESULTS_DGX_SPARK_GB10.md) (measured on `sparks-1`, CUDA 13.0.2):
- **NEVER use `cudaHostRegisterMapped` (RW)** — bypasses GPU L1/L2 caches on GB10 unified memory and collapses throughput to **`0.16 GB/s`**.
- **NEVER rely on `cudaHostRegisterReadOnly`** — returns `operation not supported` on GB10.
- **ALWAYS use bounded `cudaMalloc` staging (`zero_copy = 0`, `< 3 GiB`)** — delivers **`38.586 GB/s`** kernel decode (`mode 3` `xeno_xnt_cuda_v3.cu`, peak `40.26 GB/s`) and `~45.8 GB/s` warm H2D/D2H.

---

## 2. Architecture & Checkpoint Geometry (from `spark.cu/ARCHITECTURE.md`)

`mistralai/NemoChonk-Nano-95B-A7B-Preview` (`95.2B` total / `~6.7B` active, `63,283,851,710 B` / `58.94 GiB` across 4 safetensors shards, `60,861` tensors, 1M context):

| Component | On-disk format | Size | Notes |
|---|---|---:|---|
| Routed MoE Experts (`29 × 512`, `top_k=10`, `latent=768`, `h=4096`) | Packed `U8` MXFP4 E2M1 + `U8` UE8M0 (`1×32`) | `49.63 GB` | **`relu²` clamped** (high activation sparsity) |
| GDP Linear Attention (`32` layers) | `BF16` (`no qscale_weight`) | `3.95 GB` | State `[24, 64, 128]` FP32 (`768 KiB/layer`) + conv `[16896, 3]` BF16 |
| Latent projections & routers (`29` layers) | `BF16` + `F32` `router_biases` | `0.36 GB` | |
| Shared experts (`29`), Dense MLP (`4`), DSA (`9`), `mtp_linear` | `BF16` + `F32` `qscale_weight` | `1.34 GB` *(FP8)* | Converted on load to FP8 E4M3 + UE8M0 |
| `tok_embeddings` + `output` (`262,144 × 3,072`) | `BF16` | `3.22 GB` | Untied; eligible for Cauchy-Schwarz pruning |
| Vision tower (`vision_encoder.*`, `patch_merger.*`, `274` tensors) | `BF16` | `~1.7 GB` | Skipped on text-only serving |

### ReLU² vs SwiGLU Architecture Bias Warning
- **Mistral 5 Nano** uses **clamped `relu²`**, producing high activation sparsity that drives `spark.cu`'s `kernels_sparse_w2.cuh` and `spectral_w1_v9.cuh` gains.
- **Qwen4-35B-A3B** uses **`SwiGLU`** (rarely exact-zero activations). Do **not** assume Mistral 5 Nano sparse-MLP speedups transfer to Qwen4 without direct measurement.

---

## 3. Lossless / Exact vs Approximate Matrix

| Technique | Class | Exact / KL impact | Notes for XENO |
|---|---|---|---|
| `XNT1` (`mode 3` `v7e4`) / `XNF8` | **Lossless** | `memcmp == 0` | Apply to BF16/FP8 tensors; `XNF8_SC_DELTA_SPAN` won 5/6 real Qwen UE8M0 layers below. |
| `s2_col_s2` (2-bit UE8M0 + outlier table) | **Lossless** | `memcmp == 0` (`0.00000 KL`) | `O(1)` GPU fixed-stride access (`KG >= 16`); `1.5–1.7×` faster decode than `XNF8-row` on CPU. |
| `vmm_slab.hpp` (dynamic Driver VMM, no `-lcuda`) | **Exact / infra** | N/A | Clean elastic GPU slab allocator (`kVmmDriverApiVersion = 12000u`). |
| `SKV8` (`kv_disk_store.hpp`) | **Lossless persistence** | CRC32 + FNV-1a 128b | Stores `gdp_states`, `conv_states`, `kv_pages`, `last_hidden`, `last_taps`; compare to `.xpkv` (+ `v7`). |
| Dead-row `W1` skip (`alpha_n < 0`) | **Exact** | `0.000 KL` | Safe exact skip for dead `relu²` rows. |
| Spectral `W1` early-exit (`c = 4.5, tau = 0.0`) | **Approximate (conformal)** | Not worst-case 0-miss | Must stay behind an explicit non-certified flag unless a hard bound is used. |
| `Q2_NL` / `Q3_NL` (`PRMT.B32` Lloyd-Max) | **Lossy** | Quantized Tier-1 | Optional Tier-1 candidate alongside FITQ `t2`–`t6`. |
| Adaptive `top-k` MoE (`k = 6..10`) | **Lossy** | Routing drift | Not bit-exact; requires KL + eval gate. |

---

## 4. Local CPU Baseline Already Measured (`s2_col_s2` vs `XNF8_SC_DELTA_SPAN`)

Measured locally (Win64 CPU, GCC 15.2 `-O3 -std=c99`, `memcmp == 0` on every codec) via [`benchmarks/bench_ue8m0_scales.c`](../../benchmarks/bench_ue8m0_scales.c) and [`benchmarks/bench_ue8m0_real.py`](../../benchmarks/bench_ue8m0_real.py):

| Dataset (UE8M0 `block=32`) | Raw B | `XNF8-grp` (dec) | `XNF8-row` (dec, D/P/R) | `s2_col_s2` (dec, out%) | Smaller |
|---|---:|---:|---:|---:|---|
| Qwen L0 `down_proj` (`KG=152`) | 136,192 | 2.54× (0.93 ns) | **3.97×** (0.96 ns, 884/12/0) | 3.70× (0.58 ns, 1.3%) | `XNF8-row` |
| Qwen L0 `gate_proj` (`KG=28`) | 136,192 | 3.28× (0.93 ns) | **4.13×** (0.89 ns, 4578/286/0) | 3.49× (0.61 ns, 0.1%) | `XNF8-row` |
| Qwen L12 `down_proj` (`KG=152`) | 136,192 | 2.00× (0.93 ns) | 3.82× (0.97 ns, 893/3/0) | **3.85×** (0.58 ns, 0.3%) | `s2_col_s2` |
| Qwen L0 `gate_proj.T` (`KG=152`) | 136,192 | 2.24× (0.93 ns) | **4.69×** (0.91 ns, 890/6/0) | 3.80× (0.58 ns, 0.7%) | `XNF8-row` |
| Synth `KG=128`, 0% outliers | 524,288 | 1.99× (0.93 ns) | 3.74× (0.93 ns, 4096/0/0) | **3.88×** (0.63 ns, 0.0%) | `s2_col_s2` |
| Synth `KG=128`, 2% outliers | 524,288 | 1.99× (0.93 ns) | **3.66×** (1.04 ns, 4014/82/0) | 3.60× (0.65 ns, 2.0%) | `XNF8-row` |
| Synth `KG=128`, 10% outliers | 524,288 | 1.93× (0.95 ns) | **3.38×** (1.05 ns, 3686/410/0) | 2.79× (0.61 ns, 10.0%) | `XNF8-row` |
| Synth `KG=8` (Engram), 2% out | 65,536 | **1.91×** (0.95 ns) | 1.86× (1.23 ns, 7910/195/87) | 1.12× (0.74 ns, 2.0%) | `XNF8-grp` |
| Synth `KG=8` (Engram), 0% `span<=1` | 65,536 | 1.93× (1.00 ns) | **2.47×** (0.94 ns, 8127/65/0) | 1.14× (0.70 ns, 0.0%) | `XNF8-row` |

**Takeaway:**
- **`XNF8-row`** (per-row 1b/2b `DELTA_SPAN` + `PALETTE`) wins **storage ratio** on 5/6 real Qwen layers (up to **`4.69×`**) and crushes `s2_col_s2` on `KG=8` Engram rows (where `s2_col_s2` needs a 4 B/row external `outlier_idx`).
- **`s2_col_s2`** reproduces its upstream **`~3.86×`** figure when `KG=128` and outliers are `<= 0.3%`, decodes **`1.5–1.7×` faster** (`0.58–0.65 ns/scale` vs `0.89–1.05 ns/scale`), and needs **no variable-length offset table** (`O(1)` GPU indexing when `KG >= 16`).

---

## 5. Reference Benchmarks (Source-Attributed — NOT Measured Here)

| Metric | Value (source-reported) | Origin |
|---|---:|---|
| `spark.cu v9-lossless` C1 median (Tech2Wild, exact `k=10` + EAGLE-3 20K) | `116.8 tok/s` (`0.00926` KL) | `andginja/spark.cu` README |
| `spark.cu v9-lossless-turbo` C1 median | `123.4 tok/s` (`0.01164` KL) | `andginja/spark.cu` README |
| Cold 8K / Warm 8K prefill | `8,045 tok/s` / `5.53 ms` | `andginja/spark.cu` README |
| `s2_col_s2` size reduction vs raw `s2_col` | `3.86×` | `kernels_sparse_w2.cuh` header |
| XENO `mode 3` `xeno_xnt_cuda_v3` on Qwen4 (`sm_121`) | **`38.586 GB/s`** (`0` SHA-256 mismatch) | **XENO verified** (`RESULTS_DGX_SPARK_GB10.md`) |

---

## 6. DGX Spark Test Protocol (When Hardware Is Available)

```bash
# Phase 0 — Hardware check & header-only audit (zero weight RAM)
./recipes/mistral5-nano-dgx-spark/run.sh check
MODEL_DIR=./models/NemoChonk-Nano-95B-A7B-Preview ./recipes/mistral5-nano-dgx-spark/run.sh inspect

# Phase 1 — UE8M0 scale benchmark on real Mistral 5 Nano routed expert scales (s2_col_s2 vs XNF8-row)
./recipes/mistral5-nano-dgx-spark/run.sh bench-scales
# Compare against KG=128 (4096/32) MXFP4 expert scale slabs; save JSON under results/.

# Phase 2 — spark.cu v9-lossless baseline (MIT engine; Mistral 5 Open-Weight model license)
git clone https://github.com/andginja/spark.cu.git && cd spark.cu && make -j
hf download andginja/Mistral-5-Nano-95B-A7B-EAGLE3-3Tap \
  eagle3_v9_stock_20k.safetensors spectral_w1_hw1_v9.bin --local-dir ./models
MODEL_DIR=../models/NemoChonk-Nano-95B-A7B-Preview \
EAGLE3_FILE=./models/eagle3_v9_stock_20k.safetensors \
SPECTRAL_HFILE=./models/spectral_w1_hw1_v9.bin \
  ./scripts/launch.sh v9-lossless 8080

# Phase 3 — Parity & speed suite (record exact JSON + commit SHA)
python3 benchmarks/test_parity.py --base-url http://127.0.0.1:8080 --needle-tokens 35000
python3 benchmarks/eval_suite.py --url http://127.0.0.1:8080 --suite tech2wild --levels 1
```

### Follow-up XENO Integration Checks on GB10
1. Verify `drafter.target` binding (`xeno_py.pack_store.verify_drafter_pair`) against `config.json` SHA-256 and `weights_sha256` before loading `eagle3_v9_stock_20k.safetensors`.
2. Benchmark **`SKV8`** vs **`XenoPrefixKVCache` (`.xpkv` + `v7`)** on hybrid GDP+DSA state snapshots.
3. Benchmark **EcoSpec (`EcoSpecSignatureTable`)** on real Mistral 5 Nano `top_k=10` router traces vs Qwen4 `top_k=8` traces.
4. Keep `zero_copy = 0` (bounded `cudaMalloc` staging) on every custom CUDA kernel (`xeno_xnf8_cuda.cu`, `xeno_xnt_cuda_v3.cu`).

## 7. Licensing
- `andginja/spark.cu` engine code: **MIT**.
- `NemoChonk-Nano-95B-A7B-Preview` weights & derived `EAGLE3-3Tap` / `spectral_w1_hw1_v9.bin`: **Mistral 5 Ecosystem Open-Weight License** (review redistribution terms before publishing derived packs).
