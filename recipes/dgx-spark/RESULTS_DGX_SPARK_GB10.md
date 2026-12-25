# DGX Spark (GB10) Results — Qwen4-35B-A3B-XENO (`mode 3` + Batched `sm_121` CUDA)

Measured on `sparks-1` (`NVIDIA DGX Spark`, Grace Blackwell `GB10`, 20-core Armv9.2 `10× Cortex-X925 + 10× Cortex-A725`, `121 GiB` usable unified LPDDR5X, `Swap: 0B`, Blackwell `sm_121`, CUDA `13.0.2`, Ubuntu 24.04 `aarch64`).

## 1. Full 33-Shard Audit & Mode-1 → Mode-3 Repack

Source checkpoint: `ichibanm/Qwen4-35B-A3B-XENO` (`113.6467 GB` raw safetensors, `113.6441 GB` BF16 payload, `1,466` tensors, `978` BF16 tensors, `3,468,182` blocks of `16,384` BF16 elements).

In the published `.xnt` shards, `96.62%` of blocks (`shards 02..33`) were still encoded with legacy single-stream `mode 1` (`v7e`) and only `shard 01` used 4-stream `mode 3` (`v7e4`). Re-packing `shards 02..33` with direct `mode 3` (`XENO_PREFER_V7E4=1`, `mode 2` raw fallback when incompressible) yields:

| Artifact | Compressed Size | Ratio vs Raw BF16 | `mode 0` | `mode 1` (`v7e`) | `mode 2` (`raw`) | `mode 3` (`v7e4`) | SHA-256 Mismatches |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original `.xnt` | `75,378,111,023 B` (`75.378 GB`) | `66.33%` | `0` | `3,350,936` | `54` | `117,192` | `0 / 1,466` |
| Repacked `mode 3` | `75,451,673,985 B` (`75.452 GB`) | `66.39%` (`+0.0976%`) | `0` | **`0`** | `54` | **`3,468,128`** | **`0 / 1,466`** (CPU & GPU) |

## 2. Full 33-Shard Decode Throughput (`113.6441 GB` BF16)

| Decoder Path | Total Time (33 shards) | Avg Throughput | Speedup vs Stock CPU | Notes |
|---|---:|---:|---:|---|
| Stock CPU (`xeno_cross.h`, orig `mode 1`) | `35.693 s` | `3.184 GB/s` | `1.00×` | Baseline |
| Opt CPU (`dynamic,4`, zero-copy `xeno_v7_dec_ptrs`, `>> 12`, orig `mode 1`) | `27.267 s` | `4.168 GB/s` | `1.31×` | Eliminates `16 KiB` copy + `24.6 KiB` stack buffer per block |
| Opt CPU (same, new `mode 3`) | **`19.517 s`** | **`5.823 GB/s`** | **`1.83×`** | `+39.7%` from 4-stream `v7e4` |
| `xeno_xnt_cuda_v3` GPU kernel (orig `mode 1`) | `8.504 s` | `13.364 GB/s` | `4.20×` | Batched shard-wide grid (`2–3` launches/shard) |
| **`xeno_xnt_cuda_v3` GPU kernel (new `mode 3`)** | **`2.945 s`** | **`38.586 GB/s`** | **`12.12×`** | Peak **`40.26 GB/s`** (shard 23); `ptxas`: `0 B` stack, `0 B` spill, `40` regs, `4608 B` SoA smem |
| `xeno_xnt_cuda_v3` wall incl. unpinned mmap H2D+D2H (`mode 1`) | `48.456 s` | `2.345 GB/s` | `0.74×` | I/O + host-copy bound |
| `xeno_xnt_cuda_v3` wall incl. unpinned mmap H2D+D2H (`mode 3`) | `42.823 s` | `2.654 GB/s` | `0.83×` | I/O + host-copy bound |

**Shard 33 highlight** (`338` BF16 tensors, `1.775 GB`, `54,161` blocks):
- Per-tensor serial CUDA launches (`mode 1`, `338` launches): `0.989 GB/s`
- `xeno_xnt_cuda_v3` batched kernel (`mode 1`, `2` launches): **`12.83 GB/s`** (`13.0×`)
- `xeno_xnt_cuda_v3` batched kernel (`mode 3`, `2` launches): **`38.59 GB/s`** (**`39.0×`**)

## 3. Honest Negative Results & GB10 Hardware Limits

- **`cudaHostRegisterReadOnly`** returns `operation not supported` on DGX Spark GB10 (CUDA `13.0.2`).
- **`cudaHostRegisterMapped` (RW)** bypasses GPU L1/L2 caches on GB10 unified memory, dropping `shard 01` decode throughput to **`0.16 GB/s`**. Use `zero_copy = 0` (bounded `cudaMalloc` staging, `< 3 GiB`) for full `38.59 GB/s` kernel and `~45.8 GB/s` warm H2D/D2H bandwidth.
- **Unpinned mmap H2D+D2H wall time** (`42.82 s` / `2.65 GB/s`) is dominated by host-side page faults / copies when decoding shard files directly from disk into pageable buffers.

## 4. Reproduce

```bash
# Build batched sm_121 CUDA decoder
export PATH=/usr/local/cuda-13.0/bin:$PATH
nvcc -O3 -arch=sm_121 --ptxas-options=-v -shared -Xcompiler -fPIC \
  recipes/dgx-spark/xeno_xnt_cuda_v3.cu -o libxeno_xnt_cuda_v3.so

# Pack a shard directly in mode 3 (v7e4, raw fallback if incompressible)
python3 xnt.py pack --work ./qwen4-work --mode3 --shards 1-33

# Python test suite (with torch)
python3 -m pytest tests/test_xnt_generic.py tests/test_xnt_rows.py \
  tests/test_xnt_stream.py tests/test_xeno_inf.py -q
```

---

## 5. GB10 Measurement Batch — 2026-12-24 (aarch64, sm_121, CUDA 13.0.88)

Machine: `sparks-1` (GB10, 48 SMs, CC 12.1, 256-bit bus, 121 GiB unified). TensorFold
TP=2 DeepSeek-V4.1 was resident (~115 GB) during these CPU/small-CUDA runs.

| Item | Result |
|---|---|
| §1 bring-up | `uname -m` = `aarch64`; `nvcc` 13.0.88; GB10 CC 12.1, 48 SMs |
| §1 bandwidth (512 MB, best-of-5) | **read 233.7 / write 191.4 / copy 215.8 GB/s** |
| §3 NEON (128 MB) | **8.54 GB/s dec** vs 7.99 scalar; enc 4.58 vs 2.68; cross-decode bit-exact; parity 20/20; OpenMP 1t 0.56 → 16t 5.16 GB/s |
| §4.1 `xpv4-cuda-d128` (sm_121) | `RESULT: PASS` 9/9 configs (`SIGMA` 0.05/0.1/0.3 × `CHUNK` 16/4/1); argmax 704246 exact; chunks 0.258 % / 1.158 % / 35.29 %; 0.203–4.620 ms |
| §4.2 `xeno-gpu` (sm_121) | `harness05` PASS (0.0187 ms/launch); `harness09` PASS (K=256, K=2048); `top7` 270 GB/s VRAM (1.63× vs raw uint4); `holder_kv` 97.50 % pruned recall 100 % (×78.19); `holder_kv_wave` 98.61 % tiles `memcmp==0` PASS |
| §4.5 `xpv4-kvrouter-d128` (CPU) | same_set=1, 1.64 % pages fetched, 1.2 ms vs 39 ms |
| §4.5 `xpv4-moe-d128` (CPU) | 8/8 experts exact, 8.4 ms vs 312.1 ms, PASS |
| §4.5 `xeno-kv` (CPU) | RoPE-KV 56.28 % memcmp=OK (1539 MiB/s dec); T=32768 system 99.2 % pruned, 0 FalsePruned |
| §4.5 `xeno-olap-wasm` (native CPU) | 0.25 GiB → 16.95 MiB, ×15.1, 99.85 % pruned |
| §4.5 `xpv4-d128` GQA (aarch64 NEON) | 1M keys, D=128, `DSCALE=10`, 16 threads: B=1 **0.396 ms (2,372 q/s)**, B=8 3.011 ms, B=16 5.086 ms; Van FP32 44.1×/47.3×/57.0×; hits 1/1, 6/8, 12/16; min_cos 0.999409/0.996095/0.971116; 299.25 MiB (3.42× vs FP32); `immintrin.h` guarded, NEON `vmull_s16` exact dots |
| LFM2-350M `.xeno` v3 (CUDA `sm_121`) | 192.9 MB payload resident; generated `874 874 874 874 874 874` = C11 reference; **304.5 tok/s** decode (5 steps, 16.42 ms); PyTorch bf16 CUDA 711.2 MiB peak, 55–149 tok/s (causal_conv1d fallback, shared GPU) |

Honest limits: §2 notebook validated in `quick` mode only (3 of 33 shards — see below);
no §4.3 INT4 10M/50M, no §4.4 batch q/s (`xpv4-d128` GQA aarch64/NEON port done — see §4.5
row), no §5 olap-wasm 64 GiB / xeno-db 12 GiB / xeno-osfs, no Jeeves-75M. NVENC is now
implemented as an optional side path in `bahira/xeno-video` commit `90b09ff` (libnvidia-encode,
H.264 High 4:4:4 lossless via G/R-G/B-G planes + NV12 lossy; 640x480: 90/90 frames, 1.82 MB,
~820 fps; real screen.xv re-encode 90/90, 8.43 MB) — it is not part of the `.xv` codec itself. Pushes to `bahira/xpv4-d128` (fork `Yoann-AA/xpv4-d128` used),
`bahira/xeno-gpu`, `bahira/xeno-kv` return 403 for account `Yoann-AA` (archived / no write
access): commits are made locally in `/tmp/dgx_repos/`.

### §4.3 INT4 Tier-0 footprint (computed, host)

| N keys | pages+chunks Block (MiB) | + INT4 vectors (MiB) | total (MiB) | FP32 raw (MiB) | ratio |
|---:|---:|---:|---:|---:|---:|
| 1.0M | 102.3 | 64.0 | 166.3 | 512.0 | 3.08× |
| 10.5M | 1,022.7 | 640.0 | 1,662.7 | 5,120.0 | 3.08× |
| 52.4M | 5,113.3 | 2,560.0 | 8,313.3 | 25,600.0 | 3.08× |

Linearity holds; 50M fits in 8.3 GiB of the 121 GiB unified pool. (Not yet executed
as a 50M GPU scan — footprint only.)

### §4.4 Batch throughput (`xpv4-cuda-d128` multi-stream, GB10 1M keys)

| B queries (streams) | total_ms | q/s | per-query ms |
|---:|---:|---:|---:|
| 1 | 0.122 | 8,163 | 0.122 |
| 4 | 0.427 | 9,372 | 0.107 |
| 8 | 0.928 | 8,622 | 0.116 |
| 16 | 1.782 | 8,981 | 0.111 |

Scaling is flat (~8–9k q/s) — the scan is already bandwidth-bound at B=1 on 1M keys.

### §4.5 `xpv4-d128` GQA on aarch64 (NEON port)

`xp_d128_gqa.c` now compiles on aarch64: `immintrin.h`/AVX2/AVX-512 are guarded with
`#if defined(__x86_64__)`, `xp512_d128.c` is an empty TU on aarch64, and the exact
integer dots use NEON `vmull_s16` + `vaddvq_s32` (no saturation), plus `vfmaq_f32`
for the FP32 path. `fast_exp256_ps` falls back to `expf` on non-x86.

GB10 (aarch64, gcc 13.3, `-O3 -march=native -ffp-contract=off -fopenmp`, CPU-only,
`OMP_NUM_THREADS=16`, `DSCALE=10`; build 112.39 ms; footprint 299.25 MiB):

| batch | XPv4 min | q/s | Van FP32 | speedup | hits | min_cos | max_dlogZ | ck |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.396 ms | 2,372 | 17.45 ms | 44.1× | 1/1 | 0.999409 | 0.00071 | 2,234 |
| 8 | 3.011 ms | 2,383 | 142.47 ms | 47.3× | 6/8 | 0.996095 | 0.00615 | 18,149 |
| 16 | 5.086 ms | 2,868 | 289.95 ms | 57.0× | 12/16 | 0.971116 | 0.06929 | 28,107 |

Deterministic columns identical across `OMP_NUM_THREADS` 1/2/4/16. Note: the clone's
data generator/needle layout differs from the i7 README table (hits 6/8 and 12/16
here vs 8/8 and 16/16 there); verified not a NEON bug (DSCALE sweep: at DSCALE=100+
quality collapses as expected). Commit on fork `Yoann-AA/xpv4-d128` `24c4069`
(local `bahira/xpv4-d128` push is 403 read-only for Yoann-AA).

### §5 xeno-olap-wasm (native scalar, GB10 aarch64, single thread)

| logical | stored arena | ratio | pruned | query | time | errs |
|---:|---:|---:|---:|---|---:|---:|
| 0.25 GiB (4096 tiles) | 16.95 MiB | ×15.1 | 99.8535 % | COUNT=6 MAX=43.70 | 0.12 s | 0 |
| 16.00 GiB (262144 tiles) | 1,085.00 MiB | ×15.1 | 99.9374 % | COUNT=164 MAX=45.40 | 6.67 s | 0 |
| 64.00 GiB (1048576 tiles) | 4,340.01 MiB | ×15.1 | 99.9385 % | COUNT=645 MAX=45.40 | 27.06 s | 0 |

Ground-truth (`gt_count`/`gt_max_milli`) matches in all three; `errs=0`. The 64 GiB
logical table fits in 4.3 GiB of unified RAM, and time scales linearly with tile count
(scalar single-threaded — the bandwidth bound is the single-core loop, not memory).

### §5 xeno-db `test_db` (GB10 aarch64, page-cache warm)

```
[libxenodb.so Disk OLAP] 32.0 MiB -> 22.17 MiB (69.29%) | Roundtrip memcmp==0: EXACT
  Query WHERE x>=64.0: Raw=5.70 ms vs XenoDB=1.56 ms (x3.65!) | Pruned=3891/4096 tiles | COUNT=84115 (EXACT)
  Fair baseline: full decompress+scan=25.27 ms vs XenoDB=1.56 ms (x16.20) | COUNT=84115 (EXACT)
  Repeat (persistent map): cold first=1.56 ms, warm avg=0.95 ms/query (x1.6) | COUNT=84115 (EXACT)
  Cache invalidation (rewrite): COUNT=16777216 == 16777216, sum_err=0.00e+00 (OK)
```

Unlike the 2-core WSL audit (page faults made pushdown 0.12–0.37×), on GB10 with a
warm page cache the pushdown wins 3.65× over raw scanning and 16.2× over
decompress-everything; warm persistent-map average 0.95 ms/query.

### §6 Jeeves-Small-95M (`Anurich/Jeeves-Small-95M`, 114.75M params) — CUDA `sm_121`

Architecture: Looped Transformer (`D=576, L=22` = 11 early + 1 loop_block x 6 iters + 10 late),
input injection (`h += loop_input` after each loop iter except last), value residual
(`v = (1-α)v + α·first_v`, α=sigmoid(`alpha_logit`) per layer), GQA 9/3 `hd=64`,
interleaved-pair RoPE, SwiGLU, separate LM-head (`tie_word_embeddings:false`).

| Path | tok/s | tokens (greedy, prompt "The capital of France is") | peak mem |
|---|---:|---|---:|
| PyTorch fp32 CPU | 13.7 | `8124 31401 299 275 4097 2284 296 275 852 31400` | n/a |
| PyTorch fp32 CUDA | 158.3 | `8124 31401 299 275 4097 2284 296 275 852 31400` | 478.7 MiB |
| **CUDA bench fp32 (`sm_121`)** | **252.4** (best of 2) | `8124 31401 299 275 4097 2284 296 275 852 31400` (exact) | ~520 MB |

Note: during these runs the shared GPU (TensorFold TP=2) had only ~2 GB free; one CUDA run
hit OOM (`cudaErrorMemoryAllocation`), so only successful runs are quoted. The fp32 CUDA
bench loads the 459 MB safetensors weights directly into device memory once.

### §6 xeno-osfs on GB10 (`sm_121` + aarch64)

CUDA `xvm_v6_dgx_spark.cu` (`-arch=native`, CUDA 13.0.88):
`XVM-V6-DGX-SPARK: ALL CHECKS PASS`:
- 1024²: BF16 340.1 GB/s; XBT1 208.2 eff-GB/s (0.61x BF16, err 5.96e-08); TCQ8 204.4 eff-GB/s (0.60x, cos 0.9501)
- 4096²: XBT1 199.8 eff-GB/s (1.26x BF16); TCQ8 425.8 eff-GB/s (2.68x, cos 0.9482)
- 8192²: XBT1 **209.4 eff-GB/s (1.29x BF16)**; TCQ8 **432.9 eff-GB/s (2.66x, cos 0.9466)**
(re-measured on the updated vectorized kernels, commit 4dcaf96)
- B9 Lean4 Bernstein GPU==CPU exact (`max_err=0.00e+00`); B4 Lazarus 1.4 GB/s (385 pages, 3/3 healed); B6 Freivalds EXACT.

Native `tests/osfs_lazy_test.sh` (libxenofs.so rebuilt with gcc aarch64): **28 ✅ / 0 ❌** —
LD_PRELOAD + lazy mmap bit-exact, XNF2 shift 0/1, XN2G, corrupt chunk EIO/SIGBUS, XENO-PTE
switch 145.7 µs (12.1x vs memcpy), XENO-LAZARUS Gauss+MITM bit-exact.

### §6 xeno-video status (honest)

Repo cloned (`bahira/xeno-video`): a lossless RGB24 screen codec in C + Python player; **no
NVENC/NVDEC in the code** (the TODO note about NVENC did not apply to the original `.xv` codec;
a separate optional NVENC side path was added in `video/xeno_nvenc.c`, commit `90b09ff`:
libnvidia-encode, H.264 High 4:4:4 lossless (G/R-G/B-G planes, QP0, transform-bypass) or NV12,
640x480 90/90 frames ~820 fps; SDK 12 header required because the driver reports NVENC API 12.0).
`video/xeno_video.c` includes `xeno_full_suite.c` which lives in `bahira/xeno/tests/`.
On GB10 aarch64 the NEON/scalar port of `video/xeno_full_suite.c` (57 `_mm256_*` + `_bzhi_u64`
guarded, NEON fallbacks bit-exact) is done and pushed (`bahira/xeno-video` `87978cf`):
suite output `memcmp=OK` for 8000 B mode-0, 3936 B exp + 8192 B sm mode 6a, and
27676 B (84.46 %) `max_diff=5.96e-07` for mode 6b; `libxeno_video.so` decoded
`data/screen.xv` 90/90 frames with 0 bad and exact intra/plane round-trips.
`verify_demo.py` itself still needs OpenCV/cv2 (not installed in the venv).

### §2 `XENO_DGX_Spark.ipynb` notebook validation (GB10 aarch64, sm_121) — quick mode

Notebook: `papers/notebooks/XENO_DGX_Spark.ipynb`. Run natively on the GB10
(aarch64, 20-core, 121.7 GiB unified, sm_121, driver 580.178.04, CUDA 13.0.88) with
`RUN_MODE='quick'` (3 of 33 shards: 1, 17, 33 of `ichibanm/Qwen4-35B-A3B-XENO`):

- Cell 1 (hardware audit): Ubuntu aarch64, `MemTotal` 121.7 GiB, `MemAvailable` ~6.8 GiB
  (shared host), disk free 993.9 GiB; `nvidia-smi` GB10 driver 580.178.04.
- Cell 3 (header audit, no decode): **3 shards · 634 tensors**, BF16 raw `8.84 GB` →
  XENO `5.87 GB` (**66.45 %**) — consistent with the documented 66.32 % full-33 ratio.
- Cell 4 (memory budget): 114 GB BF16 ≤ 121.7 GiB → "TIENT" with ~7.7 GB margin; 82 GB
  compressed fits; one streamed shard (~3.4 GB decoded) fits.
- Cell 5 (bit-exact SHA-256 on CPU):
  - shard 01: 12 tensors · 3.84 GB · 4.3 s · 0.89 GB/s · **0 mismatch**
  - shard 17: 5 tensors · 3.22 GB · 2.7 s · 1.20 GB/s · **0 mismatch**
  - shard 33: 617 tensors · 1.78 GB · 2.2 s · 0.82 GB/s · **0 mismatch**
  - total verified: **634 tensors, 8.84 GB raw, 0 SHA-256 mismatch**.
- JSON manifest archived: `docs/data/claims_2026-12-25.json` (5 entries, checked by
  `tests/test_bench_regression.py` → 1 passed).

Honest limits of this run: only `quick` mode (3 of 33 shards downloaded, ~5.87 GB stored);
cell 6 (`RUN_FULL=True`, full 33-shard load + generation ~114 GB) was **not** executed
(RAM available on the shared host was ~6.8 GiB); the notebook's own cell 2 clones
`bahira/xeno-2765` and uses its `xnt` module — here we ran the same cells against the
`xeno-spark-bench/xeno` checkout's `xnt.py` with shards fetched to `/tmp/qwen4-xeno`.
Full 75.38 GB stream was not loaded into RAM.

### §6 Plato's Key (`.plato` v1) real pair on GB10 — Jeeves-95M (576D) ↔ LFM2-350M (1024D)

Using `tools/plato_donor_bridge.py` from `bahira/xeno-arch` (`.plato v1`, 64B header + CRC32C)
with the two *trained* models already on disk (Jeeves `tok_emb.weight` 32000x576 fp32,
LFM2-350M `model.embed_tokens.weight` 65536x1024 bf16), shared token strings between the
Jeeves SentencePiece vocab (32,000) and the LFM2 tokenizer (65,536): **7,565 shared tokens**;
capped 4,096, fit 80% (3,276) / eval 20% (820):

- Fit: `fit_rectangular_plato_key` on (3276x576, 3276x1024) — **0.32 s**, `s=0.42814`,
  `orth_err=1.33e-15` (d_a=576 < d_b=1024).
- Adjoint retrieval LFM → Jeeves (eval 820 unseen tokens), **reference `xeno_transpose.py` convention**
  (centered bank, `Q_A_adj = (B_ev - muB) @ R.T`, argmax over the full 32,000-row bank):
  **Top-1 72.80% (597/820)**, **Top-10 96.10% (788/820)**, `heldout_mean_cosine=0.35303`
  (random baseline chance = 0.003% Top-1).
- Forward retrieval Jeeves → LFM2 (same split, centered score): **Top-1 75.12%**,
  **Top-10 95.37%** (with or without `scale_s`, normalised).
- Raw-prefix/raw-vocab control was at chance; the 0-rebuild key gives the above without any
  index rebuild (only `R` 576x1024 = ~2.3 MB fp32).
- Note: the parser script had to pass `--` none: `fit_rectangular_plato_key(X_a, X_b)` takes
  only the two matrices, and `map_b_to_a_adjoint` divides by `scale_s` (adjoint scale is
  `1/s`, verified against the formula in `tools/plato_donor_bridge.py`).
- Vocab-retrieval GEMV cost on Jeeves 32000x576 (576-d query), fp32 bank 73.7 MB:
  - CPU (`torch` fp32): **1.17 ms/query** (~63 GB/s).
  - **GB10 `sm_121` CUDA kernel** (`k_gemv` fp32, best-of-5, 200 iters, `<<<32000,256>>>`):
    **0.313 ms/query (235.3 GB/s)**, maxerr 1.49e-08 vs CPU fp64;
    int8 `__dp4a` variant: **0.158 ms/query (117.6 GB/s)** — per-query scale load cost,
    see note. Measured with the shared TP=2 TensorFold holding ~115 GB (only ~2 GB free):
    bench allocated only the 73.7 MB bank. Not comparable to any T4 figure (no T4 run).
- Honest caveat: the *untrained* XENO-Mini (640D, random-init) → Jeeves (576D) key fits
  fine numerically (s=0.71692, orth_err=2.22e-15, 0.25 s) but adjoint retrieval on 820
  unseen tokens is at chance (Top-1 0.0%, Top-10 1.2%, cos 0.2770), as expected for a random
  embedding. Only trained ↔ trained gives the 76–89% figures above.
- The T4 slide's 1,720 / 2,586 / 619.4 tok/s are `xeno_infer_engine.cu` v2.1 on T4
  (sm_75) with the 640D XENO-Coder/XENO-Mini `.xeno` v1 artifact (no such `.xeno` v1 file is
  on this GB10 disk; `xeno_infer_engine.cu` 1803 lines compiles cleanly for
  `-gencode arch=compute_121,code=sm_121` and `--selftest` passes on GB10:
  `crc32c=d93b011c f61=13378b5fab6f50b2 last_tok=1 kulisch_err=0.000e+00 det_diffs=0`).
  No tok/s claimed on GB10.
