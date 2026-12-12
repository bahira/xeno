<div align="center">

# ⚡ XENO × SuperSpear (`v0.9.1`)

[![CI](https://github.com/bahira/xeno-2765/actions/workflows/ci.yml/badge.svg)](https://github.com/bahira/xeno-2765/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/xenocodec.svg)](https://pypi.org/project/xenocodec/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25120889.svg)](https://doi.org/10.5281/zenodo.25120889)

**Bit-exact lossless compression, 1M-token exact retrieval & pure-C SIMD training/inference (`memcmp == 0`).**
Zero accuracy loss. Zero hidden asterisks. Full negative controls published.

*Real Qwen2.5-0.5B BF16: **66.40%** storage · **72.54%** live RAM (`290/290` exact) · **1M XPv4 `0.129 ms` (`1,085×`)** · **152K Vocab `4.59×`** · **SSA KV `7.54×`** · **Pure-C Trainer `2,304 tok/s`** · **T4 CUDA GEMV `2.85×` (`222 GB/s` VRAM, `320 GB/s` equiv.)***

`v0.9.1` `C99` `AVX2 / AVX-512` `CUDA sm_75+` `x86_64 asm (+ Arm64 scalar)` `Zero-Aware tANS-11` `XPv4 1M` `100M-Bitbucket` `GIGA-1B` `36Q Kronecker` `Vocab Horizon` `PyTorch CPU` `llama.cpp` `23/23 CTest CI ✓` `10/10 CI jobs ✓`

</div>

---

> **At a glance (`v0.9.1`)** · **10/10 CI jobs GREEN** (`ubuntu-gcc`, `ubuntu-clang`, `windows-mingw64` `-Werror`, `PyTorch/xeno_py`, `CLI/OSFS/NASM`, `GitHub Pages`) · **23/23 CTest suites + ASAN/UBSAN PASS** · **290/290 real Qwen2.5-0.5B BF16 tensors verified `memcmp == 0`** · **6 standalone CUDA kernels** in `core/cuda/` · **100% reproducible via [`bench_repro.sh`](bench_repro.sh)**.

## Scope: what XENO is (and is not)

XENO is a **lossless BF16 codec plus compressed-domain compute toolkit**: it
stores and reads BF16 tensors bit-exactly, and exposes the compressed data to
inference, retrieval and exact-arithmetic kernels. It is not a model-conversion
or model-editing project, and this repository does not claim to be one.

| Question | Answer in this repo |
|---|---|
| Does it quantize or edit weights? | No. BF16 payloads round-trip `memcmp == 0`; the only lossy formats are the explicitly labelled Q6/Q8 and T0/T1 tiers. It does **not** abliterate, refuse-tune or otherwise change model behaviour. |
| Does it produce EXL3 / `mul1` codebooks? | No. EXL3 is studied only as an inspiration ([`benchmarks/RESULTS_WHT.md`](benchmarks/RESULTS_WHT.md)); XENO is lossless and has no `mul1` codebook. |
| Which models are demonstrated end-to-end? | `Qwen2.5-0.5B` (dense) and `Qwen4-35B-A3B` (MoE, 33/33 shards). There is **no demonstrated GLM-5.x integration**. The `llama.cpp` hook and `llm.asm` loader are exercised on Qwen2.5/Qwen3/Llama GGUF shapes. |
| Can ExLlamaV3 / vLLM read `.xnt` directly? | No. `.xnt` is XENO's own container (`XNT1`). Either stream it with `load_xnt_into_model()`, or rebuild plain safetensors with `python qwen4_xnt.py unpack --shards 1-33`. |
| Which CPUs? | x86_64 AVX2/AVX-512 is the optimized path. The `xeno_py` codec and the `.xnt` loader also build on Arm64 (DGX Spark / Grace) through a portable scalar fallback that is bit-exact and parity-tested, but slower; the full CMake/CTest suite is still x86-only, and NEON is not implemented yet ([`recipes/dgx-spark/`](recipes/dgx-spark/README.md)). |
| Which GPUs? | The six standalone CUDA kernels target `sm_75+` and were validated on a Tesla T4. `sm_121` (DGX Spark Blackwell) is not covered by those published runs. |
| How much memory does it save? | `66.40%` storage on disk and `72.54%` live RAM on Qwen2.5-0.5B (about a 1.4× capacity gain). It does not make an arbitrarily larger model fit: the compressed-RAM path reduces the footprint, and the dense `.xnt` loader still materialises the weights once decoded. |

## Direct Use Cases — Ready Today

| Use Case | What XENO Gives You | Verified Number | Entry Point |
|---|---|---|---|
| **1. Shrink BF16 LLMs on Disk / HF Hub (Lossless)** | Drop-in replacement for `gzip`/`zstd`/`lzma` on BF16 checkpoints — **near Shannon limit** (`65.55%`), **186–340× faster encode than `lzma -9`**, CRC32-verified | **`66.40%`** on real `Qwen2.5-0.5B` (`942 → 626 MiB`, `-317 MiB`, `290/290` exact) · **`66.32%`** on full `Qwen4-35B-A3B` (`113.65 → 75.38 GB`, 33/33 shards) | `xenocodec.pack_bf16_storage()` / `qwen4_xnt.py` (zero-disk `mmap` loader, **2.2× faster in-place decode**, see [§Streaming](#streaming-xnt-load)) |
| **2. Cut Live BF16 Weight RAM in `llama.cpp` & PyTorch** | Row-aligned random-access BF16 weights (`Mode 0x07` Top7-3Bit + `0x06` NF12 + `SubBlk64`) with **fused in-register GEMV** & `vmovntdq` RFO bypass | **`72.54%`** RAM on real `Qwen2.5-0.5B` (`-259 MiB`, `5.29–6.13 GB/s` 2T) · **`96.9%` prefill parity** (`pp512 = 96.9` vs `100.0 t/s` in `llama.cpp`) · **0.24–0.58× `F.linear` bf16 speed** on CPU for the PyTorch `XenoInfLinear` path ([measured](benchmarks/RESULTS_XENO_INF_LINEAR.md)) | [`integrations/llama.cpp/`](integrations/llama.cpp/README.md) · `xenocodec.XenoV3Linear` · `xeno_py.XenoInfLinear` |
| **3. Sub-Millisecond Exact 1M / 4M+ Retrieval, 36Q Ising & Vocab Horizon** | Dual-bound `UB_box ∩ UB_ball` + `mmap` (`314×` RAM cut) + 152K LM-head pruning + Codex v8.0 solvers (**24Q QUBO**, **ROCS/Sharpe**, **SVD/Plato**, **Loop-CG**) + **Scale Engines** (`100M-Bitbucket` 8B/vec, `GIGA-1B` 1B/vec histogram Softmax, **`36Q` Kronecker Ising**, **Adaptive KV Rank `INT4/INT8`**) | **1M `0.129 ms` (`1,085×`)** · **4.19M Bitbucket `0.74 ms` (`3,863×`, `0.20%` ck)** · **4.19M GIGA-1B `1.457 ms` (`252.9×`, `logZ_err=2.8e-14`)** · **36Q (`6.87×10^{10}` states) `99.9999%` pruned (`195.1 ms`)** · **152K LM-head `4.59×`** | [`core/xpv4/xeno_xpv4.h`](core/xpv4/xeno_xpv4.h) · [`xeno_xpv4_scale.h`](core/xpv4/xeno_xpv4_scale.h) · [`bench_repro.sh`](bench_repro.sh) |
| **4. Sparse Paged KV-Cache & LoopLM (`LoopKV v2`)** | Lossless paged KV decode (`xeno_v3_unpack_pages_bf16`), inter-loop XOR-delta (`21.87%`), SPEAR causal eviction (`4.5S+A+R`, **`+2.77 pts` vs H2O** on real Qwen KV), **`1-Spike Peel`** isometric $L_2$ pruning + 1-pass **`N_eff`** flat-attention guard | **SSA Top-4% `7.54×` faster** than dense @ `71.90%` RAM (beats NF12 in size & speed) · **Huginn 32-loop KV `36.86%`** (`2.71×` smaller) | [`core/bf16/xeno_loopkv_v2.c`](core/bf16/xeno_loopkv_v2.c) · `bench_loopmax_xeno.c` |
| **5. Zero-PyTorch Pure-C Transformer Trainer & Zero-`libm` Kernels** | Pure C99 LLaMA trainer + fused AdamW+repack; AVX2/AVX-512 zero-`libm` kernels (**DeepSeek mHC `4×4` Sinkhorn**, Pareto `exp(x)`, `RMSNorm`, `Softmax`, `SwiGLU`, HFT `Exp2`) | **Pure-C trainer `2,304 tok/s`** (`223 tok/s` gen, `gradcheck` `cos=0.999998`) · **mHC `7.15×`** (`err=7.45e-7`) · **Softmax `7.5–9.2×`** · **HFT `9.29%` & `6.08×`** | [`benchmarks/train_c_lm.c`](benchmarks/train_c_lm.c) · `xenocodec.spear_mhc_sinkhorn()` |
| **6. Bit-Identical AI (`xeno_exact`) & Standalone CUDA (`core/cuda/`)** | Pure-integer `1T == NT` BF16 GEMV, Kulisch/Welford (`err=0.0`), **Freivalds $\mathbb{F}_{2^{61}-1}$ (`100/100` cheats)**; 6 standalone `sm_75+` CUDA kernels (incl. 15-bit `__dp4a` XPv4 & `Top7-3Bit` v2.1) | **T4 CUDA `320–334 GB/s` eff.** (`2.5–3.6×` vs raw) · **Screen video `3.60%`** (`4.5×` smaller than FFV1 @ 45 fps) | [`core/exact/xeno_exact.h`](core/exact/xeno_exact.h) · [`core/cuda/`](core/cuda/README.md) |

## Streaming `.xnt` load

To get plain `.safetensors` back from a `.xnt` model:
`python qwen4_xnt.py unpack --shards 1-33` (needs ~114 GB of free disk for
Qwen4). `qwen4_xnt.py` streams `.xnt` shards straight into PyTorch / `transformers` memory
(`0 B` of unpacked `.safetensors` on disk). The loader decodes
**in place** into the destination `torch.bfloat16` storage (no NumPy staging, no
`bytes()`/`bytearray()` copies of every mmap slice, SHA-256 computed from a
`memoryview`), and it lets the codec's own OpenMP loop own the cores instead of
oversubscribing them from Python:

| loader (227.5 MB BF16/shard @ `66.18%`, SHA-256 of every tensor verified) | s/shard | GB/s raw | × |
|---|---|---|---|
| previous (`bytes()` slices + `.copy()` + `ctypes.string_at` digest) | 1.91 | 0.119 | 1.00× |
| **current**, in-place decode + `memoryview` digest | 1.72 | 0.133 | **1.11×** |
| current + 2 Python threads (codec without OpenMP) | 0.86 | 0.263 | **2.21×** |

**0 SHA-256 mismatch** on every run (a mismatch aborts before printing). The
decode itself is the bottleneck (`v7e` range decoder), so the gain is mostly
thread-level parallelism. That decoder is now **~2.0–2.2× faster**: block mode 3
interleaves the same symbols over 4 independent range coders (identical model,
`memcmp == 0`, +0.06 pt of ratio) — **0.70 GB/s vs 0.35 GB/s at 2 threads**,
**0.35 vs 0.16 GB/s per core** ([method, negative results and reproduction](benchmarks/RESULTS_V7E_MULTISTREAM.md)).
Full method, reproduction commands and component timings:
[`benchmarks/RESULTS_XNT_STREAM_LOAD.md`](benchmarks/RESULTS_XNT_STREAM_LOAD.md).
On a Colab **Tesla T4** (`sm_75`, 2 vCPU), the loader decoded shard 33 of
`Qwen4-35B-A3B-XENO` bit-exactly (617 tensors, **0 mismatches**, `67.11 %`) at
`0.073 GB/s`; the same run rebuilt the `core/cuda` kernels for `sm_75` and passed
them (Top7 `×2.65`, Hölder `×19.20`, wave3d `×64.83`, `memcmp == 0`) — see
[`papers/notebooks/RESULTS_T4_QWEN4.md`](papers/notebooks/RESULTS_T4_QWEN4.md) annexe C.
`pack` is also streaming now (`XntShardWriter`: peak RAM = one tensor, not 2× shard).
To feed a stock engine that cannot read `.xnt`, rebuild plain safetensors with
`python qwen4_xnt.py unpack --shards 1-33` (needs ~114 GB of free disk for Qwen4).

## Re-measured claims (2026-12-09) — including what does *not* go faster

Two headline numbers were re-run on a fresh host instead of being restated:

- **Compressed-RAM layers (`Mode 0x07`, `xeno_py.XenoInfLinear`)** —
  `benchmarks/RESULTS_XENO_INF_LINEAR.md`: live RAM **`71.71%`** with weights
  `memcmp == 0` (4 shapes), but **`0.24–0.58×`** the speed of `F.linear` bf16 on
  CPU, and logits are **equivalent, not bit-identical** (≤ 1–3 ULP, different
  fp32 accumulation order). It buys RAM, not tokens/s. The PyTorch wrapper is now
  a real `nn.Module` (the `validate_issue13` copy was not, so it could not be
  swapped into a model) and `.xnt` shards can feed it directly without ever
  materialising the dense matrix: `qwen4_xnt.attach_xnt_shard(model, shard)`.
- **Ternary weights (`Mode 0x08`, `bench_tok_s.py --ternary`)** — the one case
  where the packed layer beats dense at batch 1 on CPU: a 2-bit index into a
  4-value full-bf16 palette (73 B per 256 weights, ~2.28 bit/weight). On a 12L
  h1024 decoder, `{-1,0,+1}` weights run **`1.33–1.51×`** faster than dense bf16
  while saving **`85.1%`** of the block-linear bytes; batch 16 ≈ 6×, batch 128
  ≈ 11–13×. Documented in [`docs/XENO_INF_GPU_DECODE.md`](docs/XENO_INF_GPU_DECODE.md).
- **Self-speculative decoding** — `benchmarks/RESULTS_SELFSPEC_CPU.md`
  (assembled `Qwen2ForCausalLM`, real generation/KV/RoPE, random weights):
  Prompt-Lookup **`2.10×`** (100 % accept) / **`1.83×`** (78 % accept) / **`4.74×`**
  on the larger model, with **`+0 B`** of weights and KV and **100 % greedy
  parity asserted every run**. The layer-skip zero-shot control is **`0.25×`**,
  i.e. slower than plain decoding — tallies with the `0.34×` already published.
- **Head-to-head vs generic compressors** — `benchmarks/RESULTS_HEAD_TO_HEAD.md`:
  on the same 988.1 MB of Qwen2.5-0.5B BF16, XENO **66.40 %** in **72 s** vs
  lzma -9 `70.85 %` in 1492 s, zstd -19 `77.24 %` in 939 s, zlib -9 `79.33 %` in
  313 s. Smallest **and** fastest encoder.

## Why XENO

Generic compressors see bytes. **XENO sees the physics of your data**: float exponent
distributions, temporal autocorrelation, sensor dynamics, planar image structure. It
routes each stream to the transform that matches its statistics — then vectorizes the
decode path (Mode `0x07` Top7-3Bit 4-op AVX2, Mode `0x06` NF12 shift-nibble, fused
in-register GEMV, non-temporal `vmovntdq` stores, runtime AVX-512 dispatch, zero-aware
5-lane GPR tANS, and hand-written assembly where gcc leaves 1.25–1.61× on the table).

The contract is simple: **every single lossless result below is verified bit-exact (`memcmp == 0`)**,
and every honest boundary or falsified idea is documented openly in
[`docs/research/PAPERS_MATH_JEWELS_AUDIT.md`](docs/research/PAPERS_MATH_JEWELS_AUDIT.md).

## Numbers (this machine unless marked paper)

| Domain | XENO | Reference | Verified |
|---|---|---|---|
| 🧠 Real `Qwen2.5-0.5B` BF16 — **Storage Tier** (`v0.9` tANS-11) | **`66.40%`** (`942.29 → 625.65 MiB`, `-316.64 MiB`) | `lzma -9`: `70.34%` (186–340× slower encode) · Shannon limit `65.55%` | **290/290 `memcmp == 0` + CRC32** ✅ |
| ⚡ Real `Qwen2.5-0.5B` BF16 — **Live RAM Tier** (`v0.9` Mode `0x07`) | **`72.54%`** (`942.29 → 683.57 MiB`, `-258.73 MiB`, `5.29–6.13 GB/s` 2T) | NF12-12b: `75.1–75.6%` · row-aligned random access + fused GEMV | **290/290 `memcmp == 0`** ✅ |
| 🔒 Screen capture video | **3.60%** of raw @ 45 fps encode | FFV1 16.2% · utvideo 26.6% → **4.5× smaller than FFV1** | bit-exact ✅ |
| 🎥 Camera footage | 35.9%, decode >100 fps | x264rgb 3.0% (wins on pans — we say so) | bit-exact ✅ |
| 📡 Progressive inference | 1 file → 3 tiers: 4-bit **3.71×** · 8-bit 1.92× (cos 0.9997) · 12-bit exact | no second draft model, 0 B extra RAM | exact @ T2 ✅ |
| 🦴 glTF skeletal animation f32 | **40.15%** (paper) · **24.19%** synthetic, **61.45%** real CesiumMan | gzip -9: 91.9% paper · 91.71% / 57.46% here | bit-exact ✅ |
| 🏔️ Heightmaps int32 | **12.08%** (paper) · **22.21%** on 512² terrain | gzip -9: 42.8% paper · 41.36% here (1.86–3.5× smaller) | bit-exact ✅ |
| 🛰️ Multi-sensor blackbox | **~25%** | IMU f32 + encoders + RGB + JSON, auto-routed | bit-exact ✅ |
| 🐝 16 model variants (SWARM) | 512 → **100.8 MiB** (5.08×) | hot-swap in 0 ms @ 26.9 GB/s | bit-exact ✅ |
| 🧬 Checkpoint deltas (Neural-Git) | step 50→51: **13.9%** (7.19×) · LoopKV XOR-Δ **21.87%** | 10 model versions in the space of 1–3 | bit-exact ✅ |
| ⚙️ ELF + 48 MiB `.rodata` (XENO-CC) | **−25%** size here · paper 4.9× vs `gcc -O3` | 1.63× vs `gcc -O3` here, 0.33× of hand AVX2 (paper 1.62×) | outputs match ✅ |

Main validation rigs: Ubuntu 24.04 Xeon AVX2+FMA (CI/2T) & i7-7660U (2C/4T) Windows 11 MinGW64;
reference lab rig: 8-core Linux Haswell AVX2 + Tesla T4 (`sm_75`). On Arm64 (DGX Spark /
Grace), the `xeno_py` codec and `.xnt` loader run through the portable scalar path: same
bytes, bit-exact, slower than AVX2. The full CMake suite is still x86-only, NEON is a next
step, and the CUDA kernels are validated on `sm_75`, not `sm_121`.
Honest caveat: lossless
`batch=1` GEMV speedups require high-core-count DRAM saturation (8T+) or GPU HBM; on 2 CPU cores,
ratios, exactness, batched prefill parity (`96.9%`), and transcendental/sparse-KV speedups (`6–11×`) hold in full.

**Tesla T4 verified run (2026-12-10, full notebook, `0` errors):** Top7-3Bit GEMV **`2.85×`** vs raw (`222 GB/s` VRAM = `69 %` of T4 peak; `320 GB/s` is the *decompressed-equivalent*) · Hölder KV **`18.53×`** (`97.50 %` pruned, `100 %` recall) · XENO-WAVE 3D **`59.36×`** (`memcmp == 0`) · Top15-4Bit **`−24.7 %` VRAM** (`68/68` exact tokens) · CUDAGraph **`15 331 tok/s`** @ `B=1024` · Qwen4-35B-A3B GGUF **`42.56 tok/s`**. Log: [`papers/notebooks/logs/`](papers/notebooks/logs/).

## Public-corpus shootout (reproducible)

Same machine, public files: `xeno b <file>` for XENO vs miniz -9 (deflate),
`npx gltfpack -cc` for Meshopt, `npx @gltf-transform/cli draco` for Draco.

| Input | Raw | XENO (lossless) | deflate -9 | Draco | Meshopt |
|---|---:|---:|---:|---:|---:|
| tinyshakespeare.txt | 1,115,394 | **332,615** (29.8%) | 434,189 (38.9%) | – | – |
| python310.dll | 4,445,648 | 4,155,087 (93.5%) | **1,983,603** (44.6%) | – | – |
| Duck.glb | 120,484 | 115,972 (96.3%) | 100,261 (83.2%) | **35,176** | 44,384 |
| DamagedHelmet.glb | 3,773,916 | 3,764,548 (99.7%) | 3,376,579 (89.5%) | **3,293,532** | 3,350,192 |

Read it honestly: on text XENO is **1.31× smaller than deflate**; on dense x86 binaries
and already-compressed glTF containers it loses badly (int32-AR mode is a poor pick
there) though it stays bit-exact. Draco/Meshopt rows are **lossy** (quantized geometry)
while XENO and deflate are lossless byte-stream codecs, so the .glb rows are context,
not a fair fight. Oodle is proprietary with no public CLI, so it is not benchmarked here.

## XENO-SPEAR Unified Suite (`v0.9.1`, CMake + CTest + PyTorch + CUDA)

Unified C99/AVX2/AVX-512/FMA/OpenMP build (`CMakeLists.txt`, `pyproject.toml`, `.github/workflows/ci-xeno-spear.yml`) combining **XENO-BF16 v0.9** (9 adaptive bit-exact modes including **Mode `0x07` Top7-3Bit 4-op AVX2** + **Mode `0x06` NF12 shift-nibble** + **Mode `0x08` 2-bit 4-value palette** + **64-elem tail sub-blocks** + **fused in-register `batch=1` GEMV** + **`vmovntdq` NT unpack** + **zero-aware tANS-11 5-lane GPR storage**), **SuperSpear** zero-`libm` algebraic kernels (`SiLU`, `GELU`, `RoPE`, `RMSNorm`, `Softmax`, **Dual-Slot Pareto `exp(x)`**, **DeepSeek mHC `4×4` Sinkhorn-Knopp**, FP64 `Exp2` PMT), **`LoopKV v2`**, **`libxeno_exact`**, **`libxeno_xpv4_codex` (Codex v8.0 + Scale Engines)**, **`Vocab Horizon`**, **Pure-C Trainer**, and standalone **`core/cuda/`**. Verified **23/23 CTest suites PASS** under **GCC 13**, **Clang 18**, **Windows MinGW64** (`-Wall -Wextra -Werror`) & **ASAN/UBSAN**:

| Module / Suite | Artifact | Ratio (`memcmp == 0`) | Measured Result (`v0.9.1`) |
|---|---|---|---|
| **Wave 1: Core BF16 v0.9 + AVX-512** | `core/bf16/xeno_bf16_v3.{h,c}` | **36.8–72.5%** (`71.72%` Gauss, **`72.54%`** real Qwen2.5) | Mode `0x07` Top7-3Bit 4-op AVX2 + zero-stall fused `batch=1` GEMV (`4864×896`: `1.739 ms`, `5.01 GB/s`, `err=6.56e-7`), `vmovntdq` auto-NT, runtime AVX-512 dispatch |
| **Wave 2A: Zero-Aware tANS-11 Storage** | `core/bf16/xeno_tans11_storage.c` | **`66.40%`** real Qwen2.5 (`65.93%` Gauss) | 11-bit zero-gap 5-lane 100% GPR (`bpos+Σnb ≤ 62 < 64`), `XNS1` + CRC32 tamper detection, `290/290` real tensors bit-exact |
| **Wave 2B/C: Pareto `exp` & `LoopKV v2`** | `core/bf16/xeno_loopkv_v2.c`, `tests/test_v9_jewels.c` | — | Pareto `exp` `0/10,001` viol (`prec_err=2.63e-4`, OOD-safe `-1e9`), Cumulant-2 **`43.4×`** > Jensen; `4.5S+A+R` eviction + **`1-Spike Peel` `10.36×`** radius cut + 1-pass `N_eff` guard |
| **Wave 3A: Verifiable Exact Numerics** | `core/exact/xeno_exact.{h,c}`, `tests/test_xeno_exact.c` | bit-exact (`ε = 0`) | Kulisch `[+1e18,π,-1e18]` `err=0.0`, Welford-Bucket `err=0.0` (vs `-9.8e8` FP32), `1T == 4T` BF16 GEMV, 9-bit→INT8 split (`0` diff), **Freivalds $\mathbb{F}_{2^{61}-1}$ `100/100`** cheats caught (Matvec/Conv1D/Dist2) |
| **Wave 3B: Standalone CUDA Kernels** | [`core/cuda/`](core/cuda/README.md) (`6` `.cu` files + `Makefile`) | **66–75%** VRAM | `xeno_xpv4_dp4a.cu` (15-bit `__dp4a` XPv4 + lock-free `atomicMax`), `xeno_top7_3bit_v2.cu` (**`320–334 GB/s`** eff. T4 ; run 2026-12-10 : `2.85×`, `222 GB/s` VRAM), `xeno_dp4a_exact.cu`, `xeno_qwen_top15.cu`, `xeno_holder_kv.cu` (**`16.5–19.2×`**), `xeno_wave3d.cu` (**`55.7–60.8×`**) |
| **XPv4 Codex v8.0 + PDF Jewels Engine** | [`core/xpv4/xeno_xpv4.{h,c}`](core/xpv4/xeno_xpv4.h) (`libxeno_xpv4_codex`), [`tests/test_xpv4_codex_v8.c`](tests/test_xpv4_codex_v8.c) | **`3.3–5.7×`** RAM (`154 / 90 MiB` @ 1M) | `17/17` (`ASAN/UBSAN` clean): `0/102,400` viol, **`0.129 ms` (`1,085×`)** @ 1M, 24Q QUBO `0.128%`, ROCS `0.65 ms`, SVD `3.8e-14`, Adjoint Plato `0` rebuild, Loop-CG `2.21×`, **Causal `lnZ` merge (`cos=1.000`)**, **Heston Cov grad (`9.95e-7`)**, **Ricci LID (`2.02/3.82`)** & **DP sampler** |
| **Unprecedented Scale Engines (`Bitbucket`, `GIGA-1B`, `36Q`, `KV-Rank`)** | [`core/xpv4/xeno_xpv4_scale.{h,c}`](core/xpv4/xeno_xpv4_scale.h), [`tests/test_xpv4_unprecedented.c`](tests/test_xpv4_unprecedented.c) | `8 B/vec` (Bitbucket) · `1 B/vec` (GIGA-1B, lossy) | `4.19M` `--scale` (`ASAN/UBSAN` clean): **Bitbucket `0.74 ms` (`3,863×`, `0.20%` ck, `logZ_err=1.37e-7`)**, **GIGA-1B `1.457 ms` (`252.9×`, `4 MiB` codes, `logZ_err=2.84e-14`)**, **36Q Kronecker (`6.87×10^{10}` states) `99.9999%` pruned (`195.1 ms`)**, **Per-Head KV Rank → `INT4/INT8`** |
| **XPv4 CPU / `mmap` / Vocab Horizon (`bench_repro.sh`)** | [`core/xeno_xpv4.h`](core/xeno_xpv4.h), [`core/xeno_vocab_horizon.h`](core/xeno_vocab_horizon.h), [`xeno_py/`](xeno_py/xeno_py/xpv4.py) | **`314×`** `mmap` RAM header cut | **`bench_repro.sh`**: XPv4 CPU **`240×`**, `mmap` **`314×`**, Qwen2.5 `152K` Vocab Horizon **`4.59×`** (`0` misses) · CI `test_xeno_py_xpv4.py`: **`VectorDB(xpv4)` `898.53×`** (`0.17 ms/q`) |
| **Pure-C LLaMA Trainer (Zero PyTorch)** | [`benchmarks/train_c_lm.c`](benchmarks/train_c_lm.c), [`benchmarks/RESULTS_TRAIN_C.md`](benchmarks/RESULTS_TRAIN_C.md) | — | Manual backward (`gradcheck` 920 elems, `cos=0.999998`) + fused AdamW+repack: **`2,304 tok/s`** train / **`223 tok/s`** inference (`i7-7660U` 2C/4T; honest: 1000-step 2-layer char text is undertrained) |
| XENO-CC ↔ SuperSpear Codegen + MCP | `xenocc/codegen/{xenocc_spear_codegen,mcp_xenocc_bridge}.py` | — | 4/4 epilogues PASS (`≤ 8 YMM`, `1.55e-7`–`4.73e-4`) + live MCP `-Werror` audit |
| Combo #1–#3 & HFT Tail | `usecases/part3/{llm_edge,fintech_hft,symbolic_physics}/` | **9.29%** HFT · **48.31%** physics · **21.54%** delta | FFN **1.66×** (8T), HFT **5.56–6.08×** (`rel_err=3.41e-11`), Surface **2.99×** vs Δ-ULP |
| `.xeno` `mmap` Fuzz + PyTorch `xenocodec 0.9.0` | `tests/test_xeno_mmap_fuzz.c`, `bindings/python/xenocodec/` | **66.4–72.5%** | **5054/5054** fuzzing (POSIX+Win32), `pack_bf16_storage`, `spear_mhc_sinkhorn` (**`7.15×`**), `spear_exp_pareto_{fast,prec}`, `xeno` CLI PASS |

Build & run all **23** CTest suites + 1-command CPU repro harness:
```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DXENO_WARNINGS_AS_ERRORS=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
bash bench_repro.sh --rebuild   # XPv4 CPU + mmap + 152K Vocab Horizon + xeno_py
```
Full audits & master plans: [`docs/research/PAPERS_PDF_42_JEWELS_AUDIT.md`](docs/research/PAPERS_PDF_42_JEWELS_AUDIT.md), [`docs/research/CODEX_V8_XPV4_VERIFICATION.md`](docs/research/CODEX_V8_XPV4_VERIFICATION.md), [`docs/research/PAPERS_MATH_JEWELS_AUDIT.md`](docs/research/PAPERS_MATH_JEWELS_AUDIT.md), [`benchmarks/RESULTS_TRAIN_C.md`](benchmarks/RESULTS_TRAIN_C.md), [`docs/CPU_OPTIMAL_MASTER_PLAN.md`](docs/CPU_OPTIMAL_MASTER_PLAN.md), and [`docs/sponsor_landing.html`](docs/sponsor_landing.html).

### 2026 Frontier Architectures & Empirical Synergies (`benchmarks/frontier/`)

Head-to-head empirical benchmarks ([`benchmarks/frontier/bench_frontier_2026.c`](benchmarks/frontier/bench_frontier_2026.c), [`bench_loopmax_xeno.c`](benchmarks/frontier/bench_loopmax_xeno.c), CTest `frontier_2026_synergies` & `frontier_loopmax_xeno`, GCC 13 + Clang 18 + MinGW64 `-Werror`) — **all top synergies shipped in `v0.7–v0.9`**, full analysis in [`docs/research/FRONTIER_ARCHITECTURES_2026.md`](docs/research/FRONTIER_ARCHITECTURES_2026.md):

| Frontier Paper / Architecture | Experiment (`benchmarks/frontier/`) | Measured Result (`v0.9.0` shipped) | Status |
|---|---|---|---|
| **NyoomFloat12 (NF12, NeurIPS 2026)** vs **XENO-BF16 v0.9** | 5 weight distributions (`memcmp == 0`) | **XENO v0.9 (Mode `0x07` + `0x06`):** Beats NF12 in ratio on **all 5 regimes** (`71.72%` Gauss, **`72.08% @ 5.59 GB/s`** Outliers beating NF12 `75.60% @ 4.97 GB/s` in both size & speed, `65.85%` peak, **`56.84% / 36.82%`** on pruned/sparse vs NF12 `175% / 169%` blow-up) | **SHIPPED (`v0.9`)** ✅ |
| **DeepSeek mHC** (`arXiv:2512.24880`, Jan 2026) | 16,384 × `4×4` Birkhoff Sinkhorn-Knopp (20 iters) | `spear_mhc_sinkhorn_4x4_avx2` + PyTorch `spear_mhc_sinkhorn`: **`7.15×` speedup** (`11.79 → 1.65 ms`), `max_abs_err = 7.45e-7` | **SHIPPED (`v0.7–v0.9`)** ✅ |
| **LoopLM / Ouro / Loopy / FlashLoop** (`2510.25741`) | `R=1..8` recurrent loops + inter-loop KV XOR-delta | W4 drift compounds `13.25% → 19.98%` vs XENO **`0.000`**; `xeno_v3_pack/unpack_xor_delta_bf16`: **`21.87%`** (**3.29× smaller**, `memcmp == 0`) | **SHIPPED (`v0.7–v0.9`)** ✅ |
| **LoopMax** (`arXiv:2612.11533`, NUS Dec 2026) | `bench_loopmax_xeno.c`: `M=16/32/48` GEMM + Huginn `R=32` Tiered KV + Progressive Draft | `xeno_v3_linear_fwd` hits **6.83–11.91×** tok/s gain (**3.25–3.96×** Ouro round speedup); Huginn `32×` KV crushed to **`36.86%`** (**2.71× smaller**, 32/32 `memcmp == 0`); Tier-2 12b draft `cos=0.99965` (`96.9%` top-1) | **VERIFIED (CTest #19)** ✅ |
| **SubQ / SSA** (May–Dec 2026) & **DeepSeek DSA** | Top-4% sparse paged attention over 16,384 tokens | `xeno_v3_unpack_pages_bf16` (Mode `0x07` + AVX2): **`7.54×` speedup** vs dense BF16 (`0.079 ms` vs `0.596 ms`) @ **`71.90%`** RAM — **beats NF12-AVX2 (`7.03×` @ `75.12%`) in both speed & size** (`err = 2.24e-8`) | **SHIPPED (`v0.9`)** ✅ |
| **Plato's Key** (Stanford Hazy, Nov 2026) | `2048D → 256-PC` + `.xeno` + AVX2 `sR(z-μ)` | **`11.15×` wire reduction** (`2048 → 183.67 KiB`, XENO `71.75%`), `memcmp == 0`, `8.45 µs/key` | Multi-agent `.xeno` transport |

**Real LLM Weights Validation (`Qwen/Qwen2.5-0.5B`, 494M real BF16 params, `memcmp == 0`):** via [`benchmarks/frontier/bench_real_safetensors.py`](benchmarks/frontier/bench_real_safetensors.py) and wired [`integrations/llama.cpp/`](integrations/llama.cpp/README.md) (`llama.cpp` `756aea7`, 2 CPU threads `AVX2+FMA`):
- **v0.9 Storage Tier (`xeno_v3_pack_bf16_storage`, 290/290 PASS):** `942.29 MiB → 625.65 MiB` (**`66.40%`**, **`-316.64 MiB`**, within `0.85 pt` of Shannon entropy, `memcmp == 0` + CRC32).
- **v0.9 Compute/RAM Tier (`Mode 0x07` + `0x06` + `SubBlk64`, row-aligned, 290/290 PASS):** `942.29 MiB → 683.57 MiB` (**`72.54%`**, **`-258.73 MiB`**, **`5.29 GB/s`** aggregate, `embed_tokens` **`6.13 GB/s`**, `down_proj` **`71.91%`**, `layernorm` **`67.40%`**).
- **Wired `llama.cpp` (`ggml-cpu`, 169/169 BF16 matrices PASS, `65,741` `mul_mat` calls):** **`pp512 = 96.86 ± 6.65 t/s`** vs stock `99.97 ± 3.02 t/s` (**`96.9%` prefill parity** at lossless compressed RAM; `v0.9` upgrades the same hook automatically to Mode `0x07` + fused in-register `dot_row_v3_fused_f32`).

## Part III frontier modules (`usecases/part3`)

Twenty-five standalone demos sharing `usecases/part3/xeno_common.h` (its own tANS-11 engine,
separate from `core/xeno_core.h`). Build any of them with:
`gcc -O3 -mavx2 -mbmi2 -mfma -ffp-contract=off -fopenmp <module>.c -o <module> -lm`

All ratios below were re-verified `memcmp=OK` on this machine; throughput numbers are
from the same 2C/4T i7 rig as the rest of this README, so they are lower than on an
8-core machine, while the ratios are machine-independent.

| Module | Data | Ratio | Throughput here |
|---|---|---|---|
| `xeno_top7_3bit` | 8 MiB BF16 | **71.98 %** | dec 4.60 GB/s |
| `xeno_rope_kv` | 2 MiB RoPE KV BF16 | **56.28 %** | enc 82.4 / dec 215.3 MiB/s |
| `xeno_neuro_bci` | 256×2048 float32 | **50.49 %** (1.98×) | enc 65.2 / dec 93.5 MiB/s |
| `xeno_sdr_audio` | 2 MiB complex I/Q | **42.06 %** | enc 46.3 / dec 127.7 MiB/s |
| `xeno_firewall` | 1 M float32 + 5 spoofs | **39.31 %**, 5/5 threats | enc 53.0 / dec 113.3 MiB/s |
| `xeno_medical_4d` | 256 KiB uint16 volume | **37.96 %** | O(1) random tile |
| `xeno_layer_entanglement` | 2 MiB correlated BF16 | **30.18 %** | — |
| `xeno_fintech_hft` | 65 536 L3 ticks | **12.08 %** (8.28×) | enc 80.8 / dec 377.2 MiB/s |
| `xeno_sdc_radar` | 128 MiB BF16, 3 bit-flips | 3/3 detected | 12.99 GB/s |
| `xeno_gpu_cuda_simt` | 32-lane warp, CUDA + CPU ref | 72.46 % | exact ref OK |
| `xeno_vfs_lazy` | userfaultfd / ProjFS | platform probe | Linux-only path |
| `xeno_silicon_hls` | synthesizable tANS step | testbench OK | `II=1` model |
| `xeno_gltf_anim` | glTF animation f32 | real CesiumMan **61.45 %** vs gzip 57.46 %; synthetic 448×3600 **24.19 %** vs gzip 91.71 % | per-channel AR(4), roundtrip OK |
| `xeno_heightmap` | 512² int32 terrain | **22.21 %** vs gzip 41.36 % | 2D MED + tANS-11 |
| `xeno_3dgs` | 1M splats BF16 (32 MiB) | **75.11 %** vs gzip 79.46 % | v7, enc 0.20 / dec 1.13 GB/s |
| `xeno_ar_bounds` | RoPE KV + Firewall residual | i.i.d. bound **65.91 %** vs AR(2) 56.28 %; median residual AR(2) 1.093e-2 → AR(4) 2.546e-4 | checks the "AR beats the i.i.d. bound" claims (paper: 64.12 %, 5.12e-4) |
| `xeno_bcj` | x86 E8/E9 rel32 → abs32 | bijective, roundtrip OK | pre-filter for LZ, not a compressor |
| `xeno_tristream` | 64 MiB BF16, 3 tiers | T0 cos 0.932 · T1 **0.999651** · T2 exact | 4/8/12-bit planes, fused GEMV |
| `xeno_zram` | 8 MiB mixed AI+OS pages | **54.52 %** vs zlib -1 61.82 % | routes pages to v7 / Mode 5 / Mode 4 |
| `xeno_av_check` | WAV f32/s16 + 720p RGB24 | audio f32 **58.49 %** vs lzma 85.02 %; s16 **35.54 %**; video **15.48 %** vs lzma 15.89 % | checks the audio/video synthesis sheet |
| `xeno_ab_modes` | Mode 1 order, MED vs AR(5) | text H_k **68.2 → 6.0 %** (k=0→4); **AR(5) 22.26 %** vs MED 26.91 % | A/B of the sheet's variants |
| `xeno_wild` | 5 wild prototypes | Rowhammer bound **0.0623**; Squiggle **12.57 %**; Swarm-Sync **17.85 % (5.60×)**; Attention **60/64** pages; LUT-ALU **63×** | see `docs/XENO_WILD.md` |
| `xeno_wild2` | 7 wild prototypes | Self-Heal **10/10**; Helix **14.12 %**; MRI **32/32**; PDE **68.72 %**; BCI **12.03 %**; Split cos **0.022**; JIT **live** | see `docs/XENO_WILD.md` |
| `xeno_top7_gemv_check` | WGSL Top7 GEMV logic | max\|dy\| **1.19e-7** (float), 2.21 % exceptions | mirrors `web/xeno_top7_gemv.wgsl` |
| `xeno_system` | trained draft + RoPE-KV prune T=32768 | T0 **68.8 %** / T1 **100 %** agreement; KV **73.39 %**, **508/512** pages pruned | see `docs/XENO_SYSTEM.md` |

`xeno_wild` implements five of the seven "wild" movements (Rowhammer exponent
bound, Squiggle/phase guard, Swarm-Sync delta, Attention pruning, LUT-ALU SiLU).
`docs/XENO_WILD.md` documents those five with their honest scope, and the two
external prototypes (Unified-4K router, self-speculative) with the measured
numbers and caveats: the bandwidth-aware router trades 6–12 ratio points for
speed, and self-speculative is 0.48–0.49× on CPU. The other external prototypes
are stored under `usecases/part3/external/` and indexed in its README.

`xeno_tristream` splits each BF16 weight into three 4-bit planes of a 12-bit code
(sign+exp bits, exp bit+mantissa, mantissa low) and runs a fused GEMV per tier.
On this 2C/4T rig only T0 beats raw in the best runs (memory-bound); at 64 MiB the
decode is compute-bound, so T1/T2 are slower than raw BF16 despite reading 50/75 %
of the bytes. The quality figures (T1 cos = 0.999651 vs the paper's 0.999654, T2
bit-exact) reproduce; the throughput gains of the paper do not on 2 cores.

`xeno_zram` composes existing engines over 32 KiB pages: BF16 weights and ReLU
activations through XENO-SIMD v7 (75.1 % each), float32 signals through Mode 5
(65.0 %), JSON logs through Mode 4 (2.9 %), for 54.52 % total against zlib -1 at
61.82 %. A dual-plane (v6-style) path for the ReLU/sign plane would go lower; v7
stores the sign+mantissa plane raw by design.

`xeno_gltf_anim` needs a real asset: download e.g. `CesiumMan.glb` from the Khronos
glTF-Sample-Models repo, then `python extract_gltf_anim.py CesiumMan.glb CesiumMan.anim.f32`
and run `xeno_gltf_anim CesiumMan.anim.f32 CesiumMan.anim.idx`.

`xeno_bcj` is a bijective x86 filter (roundtrip `memcmp=OK` on `bin/xeno.exe`, `core/xeno_core.dll`,
`osfs/win/xenofs.dll`). It is a pre-filter, so its gain shows only on the following LZ stage and is
corpus-dependent: on these small Windows PE files zlib -9 moves by −0.25 % to +0.15 % and lzma by
+0.05 % to +0.78 % (i.e. mostly neutral, sometimes worse); on a 1.24 MiB Linux `gcc-12` ELF it was
lzma 31.29 % → BCJ+lzma 30.74 %. Use it on large ELF/machine-code streams, not blindly.

## XENO-HYPERION / OMEGA / WAVE / TRINITY (`usecases/hyperion`)

Windows port (the Linux path is kept behind `#ifdef`) of the compressed-domain
systems experiments. Every line below is `memcmp == 0` or an exact count.
Build lines and full notes: [`usecases/hyperion/README.md`](usecases/hyperion/README.md).

| Program | What it does | Result here |
|---|---|---|
| `hyperion synth` | 1-step RoPE predictor + 5-way tANS tile codec | 2.00 GiB → 94.05 MiB (**4.59%**, ×21.78), bit-exact, 11/11 anchors |
| `hyperion virt 28` | plain `float*` over the compressed arena (VEH + LRU) | **28.00 GiB logical in 1316.7 MiB RSS** (×21.8), 2000 random reads, 0 errors |
| `hyperion weights` | Top7-3Bit on real Qwen2.5-0.5B BF16 | **74.1–75.1%**, bit-exact; AVX2 in-register GEMV 6.44 GB/s, max err 2e-9 |
| `omega` | JIT + stego/Rowhammer healing + ZeroCopy-MoE + time-travel debugger | 4/4 stages, Top-2 EXACT, NaN at Step#67[42424], replay bit-exact |
| `wave` | 2D wave PDE solved on compressed tiles | 512² × 100 steps **bit-exact** vs naive; 12.00 GiB logical in 17.5 MiB RSS |
| `trinity` | DNA storage/exec/heal, 4.29B-row OLAP, cloak | DNA exec 973, 40/40 mutations healed; 16.00 GiB → 1147.65 MiB (7.00%); 7.9993 b/B |

Honest limits: the 4.59% ratio is a property of the smooth synthetic signal — on
real weights the same RoPE predictor expands them (267%), and Top7-3Bit is the
path that holds at ~75%. Throughput is lower here (4 cores) than on the 8-core
reference; ratios and exactness are machine-independent.

## XENO non-LLM suite (`usecases/nonllm`)

Twenty non-LLM experiments (CFD, SIGINT, HFT, OLAP, MRI, submarine DAS, GNSS,
LiDAR, TRNG audit, microVM migration, seismology, audio, nanopore, smart grid,
weather, game physics, hyperspectral, turbine, calcium imaging, real ELF OTA)
sharing one tANS engine and the `phi32` transform. Same source builds on Linux
and Windows (`#ifdef` shims for aligned alloc and `mmap`). Every result is
`memcmp == 0` or an exact count, and every compression ratio matches the
reference run:

| Batch | Use cases | Highlights |
|---|---|---|
| `batch1.c` | #01–#05 | wavefield 77.17% + CFL radar; SDR RFI notch 126.9 dB, 6/6 LPI pulses; HFT 2.14 b/tick; SQL pushdown COUNT=302380 exact; MRI T0 cos 0.999571 |
| `batch2.c` | #06–#10 | DAS fiber 14.36% + 40/40 FEC-free heal; GNSS 50/50 SEU heal; LiDAR 15 edges; TRNG MDL 98.473% pinpoints bpos=5; microVM 16 MiB → 5.14 MiB |
| `batch3.c` | #11–#15 | seismo trigger lag 1 sample; audio SNR 162.7 dB + 15/15 glitches; nanopore 3.98%; PMU arc-fault 0.0 ms; weather 7.80% |
| `batch4.c` | #16–#20 | game replay 6.62%; hyperspectral 3/3 hits; turbine spall 10/10 at −54 dB; calcium 12/12 spikes; ELF OTA 63.27% round-trip |

Build lines, the full output and the port notes are in
[`usecases/nonllm/README.md`](usecases/nonllm/README.md).

## XENO systems miracles (`usecases/xeno_miracles`)

Three compressed-domain programs, Windows port of the Linux originals:

| Program | What it does | Result here |
|---|---|---|
| `cfd_shock` | 2D non-linear compressible Euler on compressed tiles | Part A **bit-exact** vs the naive FP32 solver; 8.00 GiB logical blast in 791 ms, 18.7 MiB peak |
| `xenodb` + `xenodb_demo.py` | columnar store queried from Python via ctypes | 12.00 GiB / 3.22B rows → 860.73 MiB (7.00%); COUNT=3,221,225,472, 151 hits, 211 anomalies, 50/50 round-trip |
| `singularity` | authenticated W^X JIT, noisy-pipe healing, 40 GiB virtual pointer | exec `0x477198`; 109/109 healed; 40.00 GiB logical → 868.92 MiB, 1000 faults, 0 errors, peak 898.6 MiB (×45.6) |

Honest limits: the "40 GiB" is a virtual/logical size (the compressed arena is
868.92 MiB, real peak RSS 898.6 MiB); the ×45.6 is logical bytes over peak RAM,
not a physical-memory trick. Details: [`usecases/xeno_miracles/README.md`](usecases/xeno_miracles/README.md).

## XENO ultra-wild (`usecases/xeno_wild`)

Twenty kernel/hardware/crypto experiments sharing one tANS engine: fault-driven
JIT, a `rdtscp` cache covert channel, 1 GiB `float*` over a 1 MiB ring,
AVX2 2-bit DNA, Lorenz chaos, 15-qubit Grover, LIGO chirp, sonar, tokamak,
blind NLMS, ROP guard, and a grand singularity. All twenty pass with
`memcmp == 0` or exact counts; the cache channel decodes 255/256 bits here and
the ELF target is the running `wild4.exe` (`68.83%`) instead of a Linux binary.

Full output and port notes: [`usecases/xeno_wild/README.md`](usecases/xeno_wild/README.md).

## XENO-20-APOTHEOSIS (`usecases/xeno_apotheosis`)

Twenty miracles in one binary (`top20.c`): phi bijections, rANS reciprocal,
zero-gap tANS, segmented CRC, fractal-L1, coprime cipher, fixed-point mixer,
unified-4K router, in-register GEMV, KV Hölder pruning, compressed PDE, OLAP
metadata, DNA healing, 20-qubit sparse state, HFT ticks, voice shield, W^X JIT,
noisy IPC, and a 16 GiB virtual pointer. Every check result matches the
reference run; only #03 throughput, #09's last digits (libm `sinf`), #20's scan
time and the peak RAM depend on the machine.

Build, output and port notes: [`usecases/xeno_apotheosis/README.md`](usecases/xeno_apotheosis/README.md).

## XENO bucket-factoring (`usecases/xeno_bucket`)

Twenty experiments on one identity: a BF16 value is
`(-1)^S * (128 + M)/128 * 2^(E-127)`, and `(-1)^S * (128 + M)` is an exact 9-bit
integer, so grouping by exponent turns a dot product into a sum of exact
`int64_t` bucket terms. That makes FP32 addition associative (`1T == 8T`,
`memcmp == 0`), kills catastrophic cancellation (`+1e18, 3.141593, -1e18`
gives `3.141593`, where `f32` gives `-4.08e13` and `f64` gives `0.000`), and
lets a server compute a matmul blind to both `W` and `x` exponents (49 int64 =
392 B returned, `|y - gt| = 0.00e+00`).

The same engine also drives 10,000-model warp sweeps, exponent-space
meta-learning (7 gradients on a frozen tensor, MSE `1.81 → 9.84e-30`),
Black-Scholes arbitrage radar, a 3D SDF brick skip, Merkle audits, boids,
Maxwell FDTD, DICOM CT, and a fault-unpacked `memfd` JIT.

Build lines and all twenty outputs: [`usecases/xeno_bucket/README.md`](usecases/xeno_bucket/README.md).

## XENO PLUS-ULTRA (`usecases/xeno_plusultra`)

Twenty more on the same engine, pushing to pure-integer execution: AVX2
`vpmaddwd` BF16 GEMV with **zero float instructions** (`B_avx == B_sc`,
`|y - gt| = 0.00e+00`), a **Freivalds proof in `GF(2^61-1)`** that catches a
1-bit server cheat with probability `1 - 2^-61`, tropical max-plus pruning
(99.2%), integer kurtosis (`err = 2.66e-15`), a reversible 5/3 wavelet in
`phi32`, Shamir 2-of-3 over `GF(256)`, AVX2 JSON lexing at 12.1 GB/s, Radon
sinograms, surface codes, SH-L2 probes, and the absolute apex (fault-unpacked
`vpmaddwd` kernel on dual-blind data, Freivalds-verified).

Build lines and all twenty outputs: [`usecases/xeno_plusultra/README.md`](usecases/xeno_plusultra/README.md).

## XENO Batch E/F (`usecases/xeno_batch`)

Twenty-five more experiments ported from a Linux run. Batch E is five exact
numerics: Kulisch-bucket cancellation immunity, 1T == 8T bucket determinism, a
Kalman covariance that f32 collapses to `0.0`, a damped-pole splice trap, and an
AVX2 `vpmaddwd` + Freivalds + NaN-safe self-heal (`#82, #90, #95, #96, #100`).
Batch F is twenty new ones (`#101-#120`): bucket softmax, the Top7-3Bit AVX2
unpacker with non-temporal stores, a Bessel `J0` Z-annihilator, W^X JIT, the
VEH virtual arena, the 5-lane GPR tANS, a Q24 integer FFT, Hölder k-means,
MED steganography, AR(4) healing, Kulisch CG residual, an ARC-2099 ransomware
tripwire, a Shamir+coprime vault, a LeGall 5/3 ECG detector, dual-blind cosine,
a grid SSO tripwire, self-exe BCJ+tANS, Gray-Scott tile skipping, a multiple
root polynomial, and the HYPER-APEX (VEH arena + tANS + AVX2 + Freivalds).

On Windows the Linux path stays behind `#ifdef`: `SIGSEGV`/`mmap` become a VEH
handler + `VirtualAlloc`, `memfd` becomes `VirtualAlloc`, `/proc/self/exe`
becomes `GetModuleFileNameA`, and the JIT shellcode follows the x64 ABI (`ECX`
instead of `EDI`). No sanitizer is available in this MinGW, so the ASAN+UBSAN
audit remains Linux-only.

Build, the real Windows output and the honest limits (why `#108` prunes 84% and
`#102` reports `max|dy| = 0`): [`usecases/xeno_batch/README.md`](usecases/xeno_batch/README.md).

## XENO-Q6 / XENO-Q8 (`usecases/xeno_q6q8`)

Header-only C library for the XENO-Q6 (6 bits/weight) and XENO-Q8 (8
bits/weight) formats from the GPU notebook: a Top-15 exponent LUT per tensor,
sign, and a 1- or 3-bit midpoint mantissa. Q6 packs four weights into one `sm2`
byte plus one `uint16` of exponent codes; Q8 is one byte per weight
`[code:4 | sign:1 | mant3:3]`. The decode is exact and deterministic, the format
is lossy. `demo.c` self-checks and reports cosine/max error; on the real
`down_proj` of Qwen2.5-0.5B it matches the Python reference bit for bit
(Q6 `cos=0.990750`, Q8 `cos=0.995779`).

Build, output and limits: [`usecases/xeno_q6q8/README.md`](usecases/xeno_q6q8/README.md).

## XENO-CC (`xenocc/`)

A source-to-source pass: it profiles a static BF16 tensor at build time, packs it
with XENO-SIMD v7, embeds the blob with `.incbin`, and lowers the consumer loop to
`xeno_v7_gemv_blk` (decode fused into FMA, no weight materialization).

```powershell
gcc -O2 gen_tensor.c -o gen_tensor.exe -lm; .\gen_tensor.exe 12288 2048 demo\W.bf16
gcc -O3 -mavx2 -mbmi2 -mfma -ffp-contract=off -fopenmp xeno_pack.c -o xeno_pack.exe -lm
cd demo; python ..\xenocc.py xeno.c.in W.bf16 12288 2048 W xeno.c
gcc -O3 -mavx2 -mbmi2 -mfma -ffp-contract=off -fopenmp xeno.c W_blob.c -o xeno.exe -lm
```

Measured here on the 48 MiB tensor (12288×2048):

| Variant | ELF on disk | Latency | vs `gcc -O3` |
|---|---:|---:|---:|
| `NAIVE_O3` | 50 387 820 B (48.05 MiB) | 17.51 ms | 1.00× |
| `HAND_AVX2_RAW` | 50 387 820 B | 3.49 ms | 5.02× |
| **`XENO-CC`** | **37 865 248 B (36.11 MiB, 75.14 %)** | **10.73 ms** | **1.63×** |

The size result reproduces exactly (−24.86 % ELF, the paper's −25 %). The speedup
does not: the paper reports 4.90× vs `gcc -O3` and 1.62× vs hand AVX2 on 8 cores,
while here XENO-CC is 1.63× vs `gcc -O3` but 0.33× of hand AVX2. On 2 cores the
saved bandwidth no longer pays for the vpshufb decode; the checksums agree across
the three variants.

## Related repositories

The monorepo stays the source of truth and the receipts. These public homes are
where the reusable pieces are being extracted:

| Repository | What |
|---|---|
| [xenocodec](https://github.com/bahira/xenocodec) | Python package for the BF16 codec — `pip install xenocodec` ([PyPI](https://pypi.org/project/xenocodec/)) |
| [xeno-papers](https://github.com/bahira/xeno-papers) | Codex v2.0 monograph, v3.0 GPU addendum, T4 re-run journal and notebook |
| [xeno-osfs](https://github.com/bahira/xeno-osfs) | XENO-OS: transparent compressed VFS + lazy page store |
| [xeno-exact-numerics](https://github.com/bahira/xeno-exact-numerics) | Associative BF16 buckets, dual-blind matmul, Freivalds proofs |
| [xenocc](https://github.com/bahira/xenocc) | Build-time tensor packing with the decode fused into the GEMV |

## Documentation

| Doc | Read it for |
|---|---|
| [`docs/XENO_WILD.md`](docs/XENO_WILD.md) | the seven "wild" prototypes: five verified here, two external, each with its honest scope |
| [`docs/XENO_SYSTEM.md`](docs/XENO_SYSTEM.md) | CLI SHA256 round-trips, trained draft acceptance, RoPE-KV + pruning at T=32768, the Windows lazy page store, and what needs a GPU or Linux |
| [`docs/XENO_OS_llm_asm.md`](docs/XENO_OS_llm_asm.md) | the llm.asm loader math (×1.33 disk/page-cache, honestly) |
| [`integrations/llm.asm/`](integrations/llm.asm/README.md) | llm.asm 00-engine patch: XNF2 unwrap (NASM), BF16 GGUF loader, CLI inspect/vram-plan |
| [`docs/XENO_OS_lazy.md`](docs/XENO_OS_lazy.md) | Linux lazy VFS: models larger than RAM, bounded residency, EIO/SIGBUS on corruption |
| [`docs/XENO_CERTIFIED.md`](docs/XENO_CERTIFIED.md) | certified mantissa-plane decoding (25.9% of planes on Digits, per-weight exceptions 12.3%, 0 mismatches), real Qwen lm_head envelope sampling, and libm-free unitary RoPE rotation (C + NASM) |
| [`usecases/part3/external/README.md`](usecases/part3/external/README.md) | external reference sources from the Linux run, the per-feature split in `features/`, and what reproduces on this machine |
| [`usecases/hyperion/README.md`](usecases/hyperion/README.md) | compressed-domain systems experiments (Hyperion/Omega/Wave/Trinity): synthetic container, 28 GiB virtual pointer, real Qwen weights, and the Windows/Linux port notes |
| [`usecases/nonllm/README.md`](usecases/nonllm/README.md) | 20 non-LLM experiments (CFD, SIGINT, HFT, OLAP, MRI, audio, nanopore, ELF OTA…) on one tANS engine, Linux + Windows |
| [`usecases/xeno_miracles/README.md`](usecases/xeno_miracles/README.md) | CFD-Shock (non-linear Euler), XenoDB (columnar store + ctypes), Singularity (quine guard, noisy pipe, 40 GiB virtual pointer), Linux + Windows |
| [`usecases/xeno_wild/README.md`](usecases/xeno_wild/README.md) | 20 kernel/hardware/crypto experiments (fault-driven JIT, cache channel, virtual pointers, blind inference), Linux + Windows |
| [`usecases/xeno_apotheosis/README.md`](usecases/xeno_apotheosis/README.md) | 20 miracles in one binary (tANS, phi bijections, W^X JIT, noisy IPC, 16 GiB virtual pointer), Linux + Windows |
| [`usecases/xeno_bucket/README.md`](usecases/xeno_bucket/README.md) | bucket-factoring: associative integer FP, Kulisch accumulation, dual-blind matmul, exponent meta-learning, 20 use cases, Linux + Windows |
| [`usecases/xeno_plusultra/README.md`](usecases/xeno_plusultra/README.md) | plus-ultra on the same engine: `vpmaddwd`-only BF16, Freivalds `GF(2^61-1)` proof, tropical semiring, JIT apex, Linux + Windows |

## Layout

```
CMakeLists.txt   Unified C99/AVX2/FMA/OpenMP build + XENO-CC codegen + 21 CTest suites
pyproject.toml   scikit-build-core packaging for xenocodec v3/v4 + `xeno` CLI

core/            Core compression & compute engines
  xeno_core.h      Modes 0–5, 8-lane tANS (BMI2, tail-safe #31), XN27 router, SIMD v7
  xeno_cross.h     DLL build: adaptive asm decoder (L3 vs non-temporal DRAM)
  bf16/            XENO-SPEAR v3–v7 unified library (xeno_bf16_v3.{h,c}, xeno_container.h, xeno_platform.h)
                   7-mode adaptive BF16 codec (incl. Mode 0x06 NF12-AVX2), 6x16 L1-tiled GEMM, CPUID dispatch,
                   SPEAR RMSNorm/Softmax/mHC Sinkhorn, fused AdamW+repack, paged KV & XOR-delta, 64B .xeno mmap + CRC32
  xpv4/            Native Codex v8.0 + Scale engines (`xeno_xpv4.{h,c}`, `xeno_xpv4_scale.{h,c}` -> `libxeno_xpv4_codex`)
  exact/           Verifiable exact arithmetic (`xeno_exact.{h,c}`: Kulisch, Welford-Bucket, `1T==4T` GEMV, Freivalds `F_{2^61-1}`)
  cuda/            6 standalone `sm_75+` `.cu` kernels (`xeno_xpv4_dp4a.cu`, `Top7-3Bit`, `__dp4a`, Qwen Top15, Hölder KV, Wave3D)
  …                Also hosts `xeno_xpv4.h`, `xeno_xpv4_dll.c`, `xeno_xpv4_mmap.h`, `xeno_vocab_horizon.h`

xenocc/          XENO-CC compiler & SuperSpear AVX2 epilogue bridge
  codegen/         Deterministic epilogue emitter (xenocc_spear_codegen.py) + live MCP auditor (mcp_xenocc_bridge.py)
  ledger/          Pareto kernel ledger (spear_ledger.json) + contract/parity tests

bindings/        Language & protocol bindings
  python/xenocodec/  PyTorch autograd (torch_v3.py), pure-PyTorch CLI (cli.py), Mini-LLaMA bench
  npm/ & mcp/        Node.js bindings & stdio MCP server
xeno_py/         PyPI package: legacy `VectorDB`/v7 codec (`import xeno_py`) + native `xpv4.py` (`898.53×` speedup on 256K)

usecases/        Reproducible domain suites (all memcmp == 0)
  part3/           25 frontier demos + v3 Combos (llm_edge/, fintech_hft/, symbolic_physics/)
  hyperion/ …      Hyperion / Omega / Wave / Trinity / nonllm / … (each suite has its own README)

benchmarks/      All benchmark sources (incl. `bench_xpv4_cpu.c`, `bench_xpv4_mmap.c`, `bench_vocab_horizon.c`, `train_c_lm.c`)
  spear/           v4–v6 breakthrough benches (fused AdamW, KV-cache, HFT tail, progressive tiers, norms, Neural-Git, autotune)
  frontier/        2026 frontier architecture benchmarks (NF12, DeepSeek mHC, LoopLM, SubQ/SSA, Plato's Key)
tests/           21 CTest suites + `pytest tests/` (`test_xeno_inf.py`, `test_qwen4_xnt_stream.py`, `test_qwen4_xnt_loader.py`, `test_xeno_py_xpv4.py`, `test_fused_adamw_binding.py`) + `test_xpv4_codex_v8.c` + `test_xpv4_unprecedented.c` (ASAN+UBSAN verified) + OSFS

cli/ & bin/      Standalone C CLIs (`xeno`, `xeno_cli`), `bench_repro.{sh,ps1}` & vendored miniz
osfs/            XENO-OS v2/v3 transparent VFS (Linux LD_PRELOAD + Windows IAT hook + asm)
video/ & web/    Lossless screen-video codec (4.5x vs FFV1) & WASM/WebGPU shaders
real-kv-validation/  Real Qwen KV experiments (XPv4, SPEAR eviction, k_i8/v_i8 planes)
recipes/         Hardware recipes (DGX Spark: XNT audit, vLLM benchmark, charts; quantization: what fits where)
docs/            Design notes, `CPU_OPTIMAL_MASTER_PLAN.md`, `sponsor_landing.html`, grant briefs & `research/` audits
papers/          Papers (.md / .pdf), v3–v6 reports & HD benchmark charts (`benchmarks/v3_2026-12-09/`)
scripts/         Helper utilities (teaser/banner/PDF/trace scripts)
data/            Captured video/corpus streams (`data/corpus/*` 7-file suite) + FFV1 refs
.github/         CI workflows (`ci.yml` + `ci-xeno-spear.yml` 4-way matrix + PyTorch/`xeno_py`) & `FUNDING.yml`

root             GitHub Pages (`index.html`, `monographie.html`, `fanfare.html`), `bench_repro.{sh,ps1}`,
                 HF packager (`qwen4_xnt.py`, `qwen4-xeno-readme.md`), `TOP10.md`, `SPEAR-FAST-SLOTS.md`, `LICENSE`
```

## 60-second tour

```bash
# 1. Build & verify all 21 CTest suites (-Werror)
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DXENO_WARNINGS_AS_ERRORS=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure

# 2. One-command CPU reproducibility suite (XPv4 CPU 240x, mmap 314x, 152K Vocab 4.59x, xeno_py)
bash bench_repro.sh --rebuild

# 3. Full 1M Codex v8.0 + 4.19M Bitbucket / GIGA-1B / 36Q Kronecker scale benchmarks
./build/bin/test_xpv4_codex_v8 --full-1m
./build/bin/test_xpv4_unprecedented --scale
```

```powershell
# CLI: any file, auto-routed, bit-exact
bin\xeno.exe c model.bin          # → model.bin.xn27  (ratio · mode · throughput)
bin\xeno.exe d model.bin.xn27     # restored, bit for bit
bin\xeno.exe b model.bin          # XENO vs deflate (miniz -9), honest numbers
bin\xeno.exe p weights.u16        # pack BF16 v7 (75%), u to unpack — bit-exact
```

## Quickstart / Reproduce in 5 minutes

Linux (or WSL/macOS) with `gcc`, `cmake`, `make` and `python3`:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release   # add -G Ninja if ninja is installed
cmake --build build --parallel
ctest --test-dir build --output-on-failure
bash bench_repro.sh --rebuild                    # XPv4 CPU + mmap + Vocab Horizon + xeno_py
python -m pytest tests/ xeno_py/tests -q         # Python suite (needs numpy, pytest, torch)
```

Or in Docker (no local toolchain needed):

```bash
docker build -t xeno-2765 .                     # builds + runs ctest inside the image
docker run --rm xeno-2765                       # CPU benchmark harness
```

Conda users: `conda env create -f environment.yml && conda activate xeno-2765`.

## The engines

| Engine | Trick | Sweet spot |
|---|---|---|
| **XENO-BF16 v0.9 (`core/bf16/`)** | Mode `0x07` Top7-3Bit AVX2 + Mode `0x06` NF12 + tANS-11 GPR | **`66.40 %`** storage / **`72.54 %`** live RAM, fused GEMV, `llama.cpp` |
| **XPv4 Codex v8.0 + Scale (`core/xpv4/`)** | `UB_box ∩ UB_ball`, 1-pass Thermo, `100M-Bitbucket` (`8B`), `GIGA-1B` (`1B`), `36Q` Kronecker, KV Rank | **`0.129 ms`** (`1,085×`) @ 1M · **`3,863×`** @ 4.19M Bitbucket · **`99.9999%`** @ `36Q` |
| **Vocab Horizon (`core/xeno_vocab_horizon.h`)** | Certified exact LM-head argmax / Top-K / exact categorical sampling | **`4.59×`** argmax on `152K` Qwen2.5 vocab (`0` misses) |
| **XENO-Exact (`core/exact/`)** | Pure-integer `1T == NT` GEMV, Kulisch/Welford, Freivalds `F_{2^61-1}` | **`ε = 0`** determinism + **`100/100`** cryptographic cheating detection |
| **XENO-OS** | `LD_PRELOAD` + `memfd_create` / `userfaultfd` lazy VFS | zero-code-change integration, bounded RAM on Linux & Windows |

## Roadmap

Open hardware/elevated-privilege work is tracked in [v0.5 — hardware & robustness](https://github.com/bahira/xeno-2765/milestone/4); **Milestone #8 (`M4 Integration and reproducibility`) is closed**.

- [x] **XENO-OS v2 & v3 Lazy VFS** ([#18](https://github.com/bahira/xeno-2765/issues/18)) — `statx`/`openat`, `userfaultfd` & `PROT_NONE`+`SIGSEGV` bounded RAM (`14/14` OSFS + lazy PASS)
- [x] **Pure-assembly v7 & NASM `llm.asm`** ([`integrations/llm.asm/`](integrations/llm.asm/README.md)) — byte-exact vs upstream F32 path
- [x] **`xeno_py` + Native XPv4 + `mmap` + `bench_repro.sh`** — `VectorDB(xpv4)` **`898.53×`** (`0` misses), `mmap` **`314×`**, `152K` Vocab Horizon **`4.59×`**
- [x] **Unified-4K router ([#12](https://github.com/bahira/xeno-2765/issues/12)), RoPE-KV ([#16](https://github.com/bahira/xeno-2765/issues/16)), real `.safetensors` ([#14](https://github.com/bahira/xeno-2765/issues/14)) & HF `Qwen4-35B-A3B` 33/33 ([#29](https://github.com/bahira/xeno-2765/issues/29))** — all closed & verified
- [x] **Codex v8.0 + Unprecedented Scale Engines (`100M-Bitbucket`, `GIGA-1B`, `36Q`, `KV-Rank`) + Pure-C Trainer + 6 CUDA kernels** — verified (`23/23` CTest, ASAN/UBSAN clean)
- [x] **Real `Qwen2.5-0.5B` Self-Speculative ([#13](https://github.com/bahira/xeno-2765/issues/13)), Joint `K+V` Rank & `xenocodec 0.9.0` Wheel** — Prompt-Lookup `Mode 0x07` **`1.85×`** vs PyTorch BF16 (`95%` accept, `24/24` exact; Layer-Skip neg-ctrl `0.34×`; **re-measured 2026-12-09: `1.83–4.74×`, `+0 B`, parity asserted** — [`benchmarks/RESULTS_SELFSPEC_CPU.md`](benchmarks/RESULTS_SELFSPEC_CPU.md)), Joint `K+V` causal XPv4 (`47.4%` KV RAM, `LogitCos=0.9936`), `wheel` + `sdist` (`9/9` CTest) PASS
- [ ] **Windows ProjFS VFS** ([#10](https://github.com/bahira/xeno-2765/issues/10)) — blocked: requires elevated Windows Admin + `projectedfslib.h`
- [ ] **GPU WGSL execution** ([#11](https://github.com/bahira/xeno-2765/issues/11)) — logic verified in C (`max|dy|=1.19e-7`); needs physical WebGPU/GPU run (`core/cuda/` covers NVIDIA `sm_75+`)

---

## Support

- **Sponsor & Grant Console**: [`docs/sponsor_landing.html`](docs/sponsor_landing.html) & `.github/FUNDING.yml`
- **Ko-fi**: [https://ko-fi.com/bahira](https://ko-fi.com/bahira) — if you find XENO useful, consider buying me a coffee.
- **HuggingFace model**: [https://huggingface.co/ichibanm/Qwen4-35B-A3B-XENO](https://huggingface.co/ichibanm/Qwen4-35B-A3B-XENO) — XENO-compressed Qwen4-35B-A3B (**33/33 shards, `66.32%`**, `113.65 → 75.38 GB`, lossless BF16 + zero-disk `mmap` loader, decoded in place).

---

<div align="center">
<i>Built empirically: every number in this README comes from a runnable script in this repo.<br/>
Paper-grade write-ups available on request. — R. Abdel-Aal, 2026</i>
</div>

