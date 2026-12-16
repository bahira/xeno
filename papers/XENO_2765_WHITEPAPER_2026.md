# XENO-2765: Bit-Exact Lossless BF16 Compression, Certified Compressed-Domain Inference, and Zero-Rebuild Orthogonal Retrieval

**Date:** December 16, 2026  
**Canonical Repository:** [`https://github.com/bahira/xeno`](https://github.com/bahira/xeno)  
**PyPI Package:** `xenocodec==0.9.1` (`pip install xenocodec`)  
**DOI:** [`10.5281/zenodo.25122211`](https://doi.org/10.5281/zenodo.25122211)  
**Primary Telemetry Ledger:** `docs/data/t4_repro_2026-12-16.json`, `docs/data/t4_v1_finalizer_2026-12-16.json`, `docs/data/t4_master_2026-12-16.json`

---

## Abstract

Modern large language model (LLM) serving, vector retrieval, and edge systems are bounded by memory capacity, memory bandwidth, and checkpoint integrity. Existing approaches overwhelmingly trade numerical exactness for footprint via lossy quantization (e.g., 4-bit/2-bit GGUF) or approximate nearest-neighbor (ANN) graphs that silently drop recall and require full index rebuilds upon model upgrades or key rotation.

This technical whitepaper presents **XENO-2765**, a unified C99, SIMD (`AVX2`/`AVX-512`/`ARM64 NEON`), and standalone CUDA (`sm_75+`) runtime that enforces **strict mathematical exactness** across storage, retrieval, inference, and system virtualization:

1. **Bit-Exact Lossless `BF16` Compression (`xenocodec 0.9.1`):** Exploiting the low Shannon entropy of neural `BF16` exponents (`2.578` bits on `Qwen2.5-0.5B-Instruct`, with the top-7 exponent buckets covering `97.29%` of weights), XENO compresses `BF16` checkpoints to `66.32%`–`69.37%` of raw size (`-30.63%` lossless in the drop-in PyTorch showcase `05_hf_xenocodec_dropin.py`; `113.65 GB -> 75.38 GB` across all `33/33` shards of `Qwen4-35B-A3B`) with strict `memcmp == 0` restoration.
2. **Certified Exact Pruning (`XPv4`, `XPv4Mmap`, `xeno_vocab_horizon.cu`, `XENO_KV_Holder`):** Dual axis-aligned bounding-box (`UB_box`) and Cauchy-Schwarz/Hölder ball (`UB_ball`) certificates guarantee zero false negatives and exact `argmax` parity. On NVIDIA Tesla T4 (`sm_75`, CUDA 13.0), `xeno_vocab_horizon.cu` achieves **`0.126 ms`** (`50.17x` vs `vh_bf` `6.339 ms`, `99.79%` pruned, `5/2374` pages opened, `Match=TRUE`), `xeno_holder_kv.cu` achieves **`19.60x`** over 524,288 tokens (`0.080 ms`, `97.50%` pruned, `100%` recall), and post-RoPE real-KV pruning on `Qwen2.5-0.5B-Instruct` reaches `57.03%` (`T=4096`, `max|diff| = 7.45e-9`) to `78.91%` (`T=8192`, `max|diff| = 1.49e-8`) on peak heads with zero false negatives. Out-of-core `XPv4Mmap` reduces RAM usage by **`314x`** (`0.88 MiB` for 1M vectors) with `0` recall misses.
3. **Zero-Rebuild Orthogonal Isometry & Fixed-VRAM Streaming:** Fast Walsh-Hadamard Transform (FWHT) encryption (`ortho_seed`) and rectangular Adjoint Plato's Key projections enable `0`-rewrite key rotation and `0`-reprefill cross-model KV bridging (`Qwen2.5-0.5B 128D -> Qwen2.5-1.5B 256D`: `86.99%` Top-10, `41.46%` Top-1 vs `0.0%` shuffled control). Pinned double-buffered expert paging streams `199.5 MB` inside a fixed `16.62 MB` VRAM budget (`12x` cut, `bit_exact`, `11.15 GB/s`).
4. **Cryptographic Integrity & Systems Integration:** `tools/xeno_vault_cli.py` combines `SHA-256` with exact modular verification over the Mersenne prime field `F_{2^61-1}` (Freivalds fingerprinting/matmul certificates, formalized in `proofs/AegisV10.lean`) to reject any 1-bit tamper. Outside LLM serving, the same C99/XVM primitives power **XENO-Browser v3.1** (`450x` XL C99 culling, `64 us` XVM mmap restore, `11.4x` XENO-MEDIA v2).

Every figure in this paper is backed by archived machine-readable JSON telemetry or runnable verification scripts, alongside explicit negative controls documenting where exact pruning does not yield wall-clock speedups.

---

## 1. Introduction & Design Principles

A recurring bottleneck across AI infrastructure is the false dichotomy between **exactness** and **efficiency**:
- Lossy weight quantization (`Q4_K_M`, `IQ2_XXS`) shrinks memory footprints at the expense of measurable perplexity and accuracy degradation (e.g., on `Qwen2.5-0.5B-Instruct`, `Q2_K` degrades WikiText PPL from `14.4849` to `16.52` and `ARC-Easy` from `72/100` to `67/100`).
- Approximate vector indexes (HNSW, IVF-PQ) accelerate search but cannot certify that the true `argmax` or Top-K was found, and any embedder upgrade or encryption-key rotation forces costly full-corpus re-indexing.
- Unchecked tensor archives and remote inference pipelines are vulnerable to silent bit-flips and supply-chain weight poisoning.

XENO-2765 is architected around four invariants:
1. **Bit-Exact Losslessness (`memcmp == 0`):** On native `uint16` `BF16` bit-patterns, encode/decode round-trips are strictly bit-identical.
2. **Certified Exact Pruning:** A block, page, or KV chunk is pruned *only* when a mathematically sound upper bound (`UB_box`, `UB_ball`, or Hölder envelope) proves it cannot enter the exact Top-K or exceed the softmax negligence threshold.
3. **Zero-Rebuild Isometry:** Orthogonal transforms (FWHT, Procrustes/Stiefel projections) preserve inner products, allowing encrypted search, key rotation, and cross-model handoffs without touching frozen on-disk indexes or KV caches.
4. **Honest Telemetry & Negative Controls:** Both positive speedups and negative regimes (e.g., flat attention, unclustered 1-stage high-dimensional LM heads, pre-quantized GGUF shards, large-batch fused WMMA decompression) are measured and reported verbatim.

---

## 2. Lossless BF16 Compression & `xenocodec 0.9.1`

### 2.1 Exponent-Plane Entropy Structure

In IEEE-754 `bfloat16` (`1` sign bit, `8` exponent bits, `7` mantissa bits), trained neural network weights cluster tightly around zero with narrow dynamic range. Direct telemetry on `Qwen/Qwen2.5-0.5B-Instruct` (`lm_head`, shape `[151936, 896]`, `docs/data/t4_master_2026-12-16.json`) measures:
- **BF16 exponent Shannon entropy:** `2.578` bits (out of `8.0` raw bits).
- **Top-7 exponent bucket coverage:** `97.29%` of all weights.
- **Estimated Top7-3Bit footprint:** `70.11%` of raw `BF16`.

By splitting `uint16` `BF16` tensors into a highly compressible exponent plane and a sign+mantissa plane (or Top7-3Bit / Top15-4Bit super-tiles with CSR outlier escapes for GPU GEMV), XENO achieves `~30%–34%` lossless storage reduction with zero precision loss (`memcmp == 0`).

### 2.2 Verified Compression & GPU Decompression Benchmarks

| Workload / Artifact | Raw Size / Baseline | XENO Result | Exactness & Source |
| :--- | :--- | :--- | :--- |
| **`Qwen4-35B-A3B` (MoE, 33 shards)** | `113.65 GB` | **`75.38 GB` (`66.32%`)** | `33/33` shards `SHA-256` + `memcmp == 0` |
| **`Qwen2.5-0.5B` (`BF16`, dense)** | `942 MiB` disk | **`626 MiB` (`66.40%` disk, `72.54%` live RAM)** | `290/290` tensors `memcmp == 0` |
| **`05_hf_xenocodec_dropin.py` (`XCK1`)** | PyTorch `BF16` Transformer block (`16.00 MB`) | **`11.10 MB` (`-30.63%` lossless)** | `bit_exact_memcmp_zero = true`, `SHA-256` verified |
| **CUDA `xeno_top7_3bit_v2.cu` (`4096x8192`)** | `0.654 ms` raw `uint4` (`102.68 GB/s`) | **`0.209 ms` (`3.13x`, `320.97 GB/s` eff. BF16 BW)** | `0.20%` CSR outliers, `max|dy| vs FP64 = 2.615e-05` (`t4_repro_2026-12-16.json`) |
| **`LiquidAI/LFM3-1.7B` (`BF16`)** | Dense `BF16` | **`66.57%` lossless** | `32/32` `memcmp == 0` |
| **PyPI Distribution** | `pip install xenocodec` | **`xenocodec 0.9.1`** | Prebuilt 4-OS wheels (`linux`, `arm64`, `macos`, `windows`) |

### 2.3 Honest Scope Boundary: Pre-Quantized GGUF Shards

To test whether `BF16` lossless packing helps already-quantized GGUF checkpoints, `t4_master_2026-12-16.json` (`part4_qwen4`) audited shard-1 (`11.88 GB`, `sha256_match = true`) of `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ2_XXS`). `GGUFReader` inspection directly proved that only **`0.10%`** of elements (`35.39M` out of `~35.9B`, `~71 MB` of `11.88 GB`) are `BF16`, while `>99%` are `IQ2_XXS` (`12.88B`), `IQ2_XS` (`10.74B`), `IQ3_S` (`6.44B`), `IQ3_XXS` (`2.15B`), and `Q4_K` (`1.78B`). Consequently, XENO lossless `BF16` packing is strictly for `BF16` weights and checkpoints—not pre-quantized 2-bit/3-bit GGUF files.

---

## 3. Exact Compressed-Domain Retrieval & Pruning

### 3.1 Dual-Bound Pruning (`XPv4` & `XPv4Mmap`)

Given a query vector $q \in \mathbb{R}^D$ and a page $P$ of vectors $\{v_i\}_{i \in P}$ with centroid $\mu_P$, radius $r_P = \max_{i \in P} \|v_i - \mu_P\|_2$, and coordinate-wise bounding box $[l_P, u_P]$, any exact inner product satisfies:

$$\max_{i \in P} \langle v_i, q \rangle \le \min\Big(\underbrace{\langle \mu_P, q \rangle + \|q\|_2 \, r_P}_{\text{UB}_{\text{ball}} \text{ (Cauchy-Schwarz)}}, \;\; \underbrace{\sum_{d=1}^D \max(l_{P,d} q_d, \, u_{P,d} q_d)}_{\text{UB}_{\text{box}} \text{ (AABB)}}\Big)$$

Pages whose upper bound falls below the current exact $k$-th best score are skipped without ever reading their full vectors from RAM or disk.

- **In-Memory `XPv4` (`INT8` 4-row unrolled pre-filter):** On clustered `262K` (`D=64`), `0.827 ms` locally (`0.19 ms/q`, **`107.6x`** on CI `AVX-512`). On diffuse `1M` vectors, **`2.09x`** (`AVX2`) and **`4.34x`** (`macos-scalar`).
- **Out-of-Core `XPv4Mmap`:** Maps 4 KiB-aligned `.xpv4` pages directly from disk, achieving a **`314x` RAM reduction** (`0.88 MiB` resident for 1M vectors; `1.75 MiB` for 2M vectors) with **`0` recall misses** against brute force.

### 3.2 `xeno_vocab_horizon.cu`: Fused Exact LM-Head Argmax

For autoregressive decoding over large vocabularies ($V = 151{,}936$, $D = 896$), `core/cuda/xeno_vocab_horizon.cu` partitions the LM head into `NP = 2,374` super-pages of `64` rows, computes per-page AABB bounds (`vh_aabb_bounds`), seeds the incumbent (`vh_seed_page`), and executes a fused exact branch-and-bound scan (`vh_fused_argmax`).

- **Clustered 512-cluster control on Tesla T4 (`sm_75`, CUDA 13.0, `t4_repro_2026-12-16.json`):**
  - Exact argmax: `BF = 12605 (2638.1223)` vs `VH = 12605` (**`Match = TRUE`**)
  - Pruned: **`99.79%`** (`5 / 2374` pages opened)
  - Latency: **`0.126 ms`** vs `6.339 ms` dense `vh_bf` (**`50.17x` speedup**; `~17.8x` vs cuBLAS `2.244 ms`)
- **Unified Runner (`examples/showcase/04_xeno_t4_llm_runner.py --demo-synthetic`):**
  - `XenoVocabHorizonHead` (`V=32768`, `D=512`, `block_size=128`): **`16/16` exact argmax match** with `XenoKVHolderAttention` **`kv_max_abs_diff = 0.0`**.
- **Real `Qwen2.5-0.5B-Instruct` LM-Head Reality Check (`t4_v1_finalizer_2026-12-16.json` & `t4_master_2026-12-16.json`):**
  - On real *unsorted* `Qwen2.5-0.5B` weights (`[151936, 896]`), `xpv4` evaluates `100.0%` of pages (`xpv4_exact = true`); sorting into clusters reduces evaluation to `10.78%` (`89.22%` pruned, `2599.1 us` vs `3134.1 us` = `1.21x`).
  - On real `Qwen2.5-0.5B` with **1-stage** `D=896` CUDA `VocabHorizon` (`k=512` clusters, 16 queries): `16/16` exact match, but only **`0.17%` median pruned** (`0.13%–0.21%`), running at `6.241 ms` vs `2.197 ms` cuBLAS (`0.35x`).
  - By contrast, **2-stage Coordinate Horizon** on CPU prunes **`49.08%`** of real `Qwen2.5-0.5B` rows (`77,359 / 151,936`, `0/4` argmax drift, `0/4` top-10 drift, `0/16` Gumbel misses, `5.439 ms` vs `2.511 ms` 8-row dense AVX2 = `0.46x`). This directly isolates the high-dimensional 1-stage AABB slack phenomenon and motivates 2-stage GPU coordinate pruning for future milestones.

### 3.3 `XENO_KV_Holder`: Exact KV-Cache Pruning & Post-RoPE Real-KV Telemetry

For a KV cache chunk $C$, if its upper-bounded attention logit satisfies $\text{UB}(C) < \text{LB}_{\max} - m$ (e.g., margin $m=18 \implies e^{-18} \approx 1.5 \times 10^{-8}$ or $m=10 \implies e^{-10} \approx 4.5 \times 10^{-5}$), the chunk's softmax mass is provably negligible.

- **Standalone CUDA `xeno_holder_kv.cu` (`t4_repro_2026-12-16.json`, Tesla T4):**
  - `524,288` tokens (`256 MiB`, out-of-L2): **`97.50%` pruned**, hits `BF = 2136` vs `Hölder = 2136` (**`100%` recall = TRUE**).
  - Latency: **`0.080 ms`** (`3345.0 GB/s` equiv.) vs `1.573 ms` brute force (`170.6 GB/s`) $\implies$ **`19.60x` speedup**.
- **Real Post-RoPE `Qwen2.5-0.5B-Instruct` KV Cache (`t4_v1_finalizer_2026-12-16.json`):**

| Context Length | Layer | Mean Top-16 Mass | AABB Pruned (`m=18` Mean / Peak Head) | AABB Pruned (`m=10` Mean / Peak Head) | `output_max_abs_diff` | False Negatives |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`T = 4096`** | **L0** | `0.7354` | `9.49%` / **`57.03%`** (H1, mass `1.0`) | `21.54%` / **`70.70%`** | **`7.45e-9`** | **`0`** |
| `T = 4096` | L6–L23 | `0.5944–0.9175` | `0.0%` / `0.0%` | `0.0%` / `0.0%` | `0.0` | `0` |
| **`T = 8192`** | **L0** | `0.7643` | `12.37%` / **`78.91%`** (H1, mass `1.0`) | `25.85%` / **`86.33%`** | **`1.49e-8`** | **`0`** |
| `T = 8192` | L12 | `0.8885` | `0.0%` / `0.0%` | `0.11%` / `1.56%` | `0.0` | `0` |
| `T = 2048` (Flat Ctrl) | L6 | `0.2543` | `0.0%` / `0.0%` | `0.0%` / `0.0%` | `0.0` | **`0`** |

- **Negative Control (`T=2048` repeated-paragraph flat attention, `t4_master_2026-12-16.json`):** When attention is artificially flattened (`top16_softmax_mass = 0.2543`), both Hölder and XPv4 prune `0.0%` across margins `18`, `10`, and `6` with **`0` false negatives**—confirming fail-safe exactness.
- **Additional CUDA PDE Verification (`xeno_wave3d.cu`, `t4_repro_2026-12-16.json`):** `512^3 = 134.2M` voxels over 12 steps achieves `98.61%` tile pruning (`3640 / 262144` active), **`63.1x` VRAM cut** (`1536.0 -> 24.3 MiB`), **`61.86x` speedup** (`91.60 ms -> 1.48 ms`), and **`0` diffs (`memcmp == 0 : PASS`)**.

---

## 4. Zero-Rebuild Orthogonal Isometry & Fixed-VRAM Streaming

### 4.1 Private RAG, Key Rotation & Adjoint Plato's Key (`KVBridge`)

Applying a seeded orthogonal Fast Walsh-Hadamard Transform $H_s$ (`ortho_seed`) to every stored vector $x$ preserves inner products: $\langle H_{s_1} x, H_{s_1} q \rangle = \langle x, q \rangle$. Rotating tenant encryption from `seed_1` to `seed_3` requires **zero bytes rewritten** on the server index; the client applies a compact `.plato` rotation header $H_{s_1} H_{s_3}^T$ to its query.

When upgrading embedders or bridging KV caches across heterogeneous model dimensions ($d_A \to d_B$), a rectangular orthogonal/Procrustes map $M: \mathbb{R}^{d_A} \to \mathbb{R}^{d_B}$ fitted on calibration anchors projects Model B queries into Model A's frozen space via the adjoint $q_A = M^T q_B$:

- **Real Cross-Model KV Bridge on Tesla T4 (`t4_v1_finalizer_2026-12-16.json`, `part3_real_kv_bridge_plato`):**
  - Source: `Qwen/Qwen2.5-0.5B-Instruct` (`d_A = 128`) $\to$ Target: `Qwen/Qwen2.5-1.5B-Instruct` (`d_B = 256`)
  - Calibration / Eval: `T_cal = 341`, `T_eval = 123`, **`zero_reprefill = true`**, `orth_err = 3.82e-6`
  - **Aligned Retrieval:** **`86.99%` Top-10**, **`41.46%` Top-1**, `mean_cos = 0.4305`
  - **Shuffled Negative Control:** `0.0%` Top-1, `7.32%` Top-10
- **Frontier 8 Live Forward (`LFM3-1.7B`, `docs/data/frontier8_lfm3_2026-12-16.json`):** `64/64` LM argmax match, `6,144/6,144` head-step Top-1 match across layers `{2, 6, 10, 14, 18, 22}` (`mean_cos = 1.0`, `PPL 11.666847 -> 11.666849`).

### 4.2 Fixed-VRAM Pinned Double-Buffered Expert Pager

For Mixture-of-Experts (MoE) models whose cold experts exceed GPU VRAM, XENO streams compressed slabs over pinned host memory using double-buffered async H2D transfers (`t4_v1_finalizer_2026-12-16.json`, `part4_pinned_expert_pager`):
- **Workload:** `24` slabs totaling **`199.5 MB`** executed inside a strict **`16.62 MB` VRAM budget (`12x` cut)**.
- **Result:** `bit_exact = true`, `19.33 ms` synchronous $\to$ **`17.47 ms`** double-buffered (**`1.11x`**, **`11.15 GB/s`** effective H2D bandwidth).
- In standalone 64 MB pinned H2D overlap (`t4_next_2026-12-15.json`), pinned transfers (`5.494 ms`, `12.21 GB/s`) achieved `2.67x` over pageable H2D (`14.672 ms`) with **`98.8%` overlap** hidden behind matrix multiplication (`35.894 ms` combined vs `35.826 ms` matmul alone).

---

## 5. Cryptographic Integrity & Formal Verification

### 5.1 `XENO-VAULT` (`tools/xeno_vault_cli.py`) & Freivalds `F_{2^61-1}`

Silent bit-flips and checkpoint poisoning are mitigated via dual verification:
1. **Cryptographic Digest (`SHA-256` & Merkle Root):** Authenticates every `.xeno.ckpt` / `XENO-TFQ` shard byte-for-byte.
2. **Mersenne Prime Field `F_{2^61-1}` Verification:** Both `tools/xeno_vault_cli.py` (deterministic Horner polynomial rolling MAC over 64-bit words mod $2^{61}-1$) and `xeno_py.proof_ledger.freivalds_certify_matmul` (randomized Freivalds matrix-multiplication check over $\mathbb{F}_{2^{61}-1}$) detect any 1-bit checkpoint or matmul corruption with false-accept probability bounded by $\le N / (2^{61}-1)$ per round (or $\le 2^{-244}$ across 4 rounds).

Running `python tools/xeno_vault_cli.py demo` signs a 256 KiB binary payload, verifies clean integrity (`valid = true`), flips 1 single bit (`payload[12345] ^= 0x01`), and asserts immediate rejection by **both** `SHA-256` and `Freivalds F_{2^61-1}` (`valid = false`, `sha256_ok = false`, `freivalds_f61_ok = false`).

### 5.2 Formal Lean 4 Proofs (`proofs/AegisV10.lean`)

Core decoder and verification invariants—including dual-bound slack, AABB-L2 bounds, `1T == 8T` fold equivalence, Mersenne $2^{61}-1$ modular reduction, and 48-bit `rANS` reciprocal division—are formally type-checked in Lean `v4.36.0` via CI (`lean.yml`).

---

## 6. End-to-End Showcases & Systems Applications

### 6.1 Five Runnable Production Showcases (`examples/showcase/`)

| Showcase | Primitives Demonstrated | Verified Outcome |
| :--- | :--- | :--- |
| **`01_zero_rebuild_private_rag.py`** | FWHT `ortho_seed` encryption (`1001 -> 2026 -> 9999`), `.plato` rotation header, `64D -> 128D` cross-model upgrade | `0` bytes rewritten on server index, exact Top-1 hit, exact isometry |
| **`02_tamperproof_checkpoint_vault.py`** | Dual-tier `XENO-TFQ` (4-bit preview + exact `BF16`), Merkle `SHA-256`, Freivalds `F_{2^61-1}` matmul cert | `4/4` shards `memcmp == 0`, 1-bit matmul & shard tampers immediately rejected |
| **`03_fixed_ram_moe_and_kv_bridge.py`** | `ExpertPager` fixed-RAM LRU + async prefetch (`16` experts in `4`-expert budget), `KVBridge` (`64D -> 128D`) | `16/16` bit-exact (`memcmp == 0`), `10/10` Top-1 attention match (`0` re-prefill) |
| **`04_xeno_t4_llm_runner.py`** | Unified `XenoVocabHorizonHead` + `XenoKVHolderAttention` (`--demo-synthetic` or live HF LLM) | **`16/16` exact argmax**, **`kv_max_abs_diff = 0.0`** |
| **`05_hf_xenocodec_dropin.py`** | Drop-in PyTorch/HF `.xeno.ckpt` (`XCK1`) `BF16` exponent-plane codec + `SHA-256` | **`-30.63%` lossless** (`memcmp == 0`, `bit_exact_memcmp_zero = true`) |

### 6.2 Systems Integration: `XENO-OS` VFS & `XENO-Browser v3.1`

The XENO C99/XVM runtime extends beyond ML checkpoints into general-purpose systems software:
- **`XENO-OS` & `XVM` (`bahira/xeno-osfs`):** Transparent compressed VFS via Linux `LD_PRELOAD` (`PROT_NONE`/`SIGSEGV` lazy `memfd` paging, `17/17` v2 + `25/25` lazy tests passing) and Windows IAT hooks, executing `36 MiB` of tensor state inside a `2 MiB` resident window with `0` bit drift.
- **`XENO-Browser v3.1` (`bahira/xeno-browser`):** A zero-dependency local-first browser integrating XENO's native C99/XVM stack, delivering:
  - **`450x` XL C99 culling** for layout/DOM filtering kernels,
  - **`64 us` XVM mmap restore** for instantaneous suspended-tab state recovery,
  - **`11.4x` XENO-MEDIA v2** acceleration for compressed media handling.

---

## 7. Complete T4 Master Telemetry & Honest Negative Controls

All GPU measurements were recorded on Google Colab NVIDIA Tesla T4 (`15360 MiB`, `sm_75`, Driver `580.82.07`, CUDA `13.0`, PyTorch `2.14.1+cu130`, `12.67 GB` host RAM).

### 7.1 Baseline LLM Throughput & Memory (`t4_master_2026-12-16.json`)

| Model & Configuration | Throughput (`tok/s`) | Scaling / Speedup | VRAM / Note |
| :--- | :---: | :---: | :--- |
| `Qwen2.5-0.5B` SDPA (batch 1) | `19.96` | `1.00x` | Baseline |
| `Qwen2.5-0.5B` Eager (batch 1) | `20.21` | `1.01x` | — |
| `Qwen2.5-0.5B` `torch.compile` (batch 1) | **`25.16`** | **`1.26x`** | Compiled decode |
| `Qwen2.5-0.5B` Batched (`B=1 / B=4 / B=8`) | `32.63` / `129.29` / **`259.75`** | **`7.96x`** (`B=8`) | Near-linear batch scaling |
| `Qwen2.5-3B` FP16 | `22.71` | `1.00x` | `7.17 GB` VRAM |
| `Qwen2.5-3B` NF4 | `11.28` | `0.50x` | **`3.23 GB` VRAM (`-54.95%`)** |
| `Qwen2.5-3B` Speculative (FP16 / NF4) | `16.50` / `7.73` | `0.73x` / `0.69x` | Negative control (draft overhead > gain) |

### 7.2 Summary of Honest Negative Controls & Operational Guardrails

1. **Thermal Throttling on T4 (`t4_next_2026-12-15.json`):** Under sustained `~68 W` (`64 °C`), T4 SM clocks throttle to `780–870 MHz` (median `810 MHz` vs `1590 MHz` rated). Benchmarks must report raw clocks and paired baselines.
2. **Never Fuse WMMA with Compressed Decompression at Large Batch:** On T4 at `B=256`, fused decompression + WMMA collapsed to `0.14x` vs cuBLAS; always unpack to an FP16 scratchpad before cuBLAS prefill.
3. **High-Dimensional 1-Stage AABB Slack:** On real `Qwen2.5-0.5B` (`D=896`), 1-stage CUDA `VocabHorizon` pruned `0.17%` (`0.35x` vs cuBLAS) while 2-stage CPU Coordinate Horizon pruned `49.08%` (`0.46x` vs 8-row AVX2). Deep post-RoPE KV layers (L6–L23) similarly exhibited `0.0%` AABB pruning at `m=18` even as L0 reached `78.91%` at `T=8192`.
4. **CPU Memory-vs-Speed Tradeoff:** Eager `XenoInfLinear` (`71.71%` RAM) runs `0.24–0.58x` vs `oneDNN`; `llama.cpp` `ggml-cpu` hook (`75.75%` weight RAM) achieves `0.97x` prefill parity (`pp512: 96.86 vs 99.97 tok/s`) but `0.41x` single-token generation (`tg128: 5.27 vs 12.86 tok/s`).

---

## 8. Reproducibility & One-Click Verification

Every showcase and verification claim in this whitepaper can be reproduced in under two minutes via the companion Google Colab notebook:

- **One-Click Showcase Notebook:** [`papers/XENO_2765_ONE_CLICK_SHOWCASE.ipynb`](XENO_2765_ONE_CLICK_SHOWCASE.ipynb)
- **GPU CUDA Reproducibility Notebook:** [`papers/notebooks/XENO_T4_REPRODUCIBILITY.ipynb`](notebooks/XENO_T4_REPRODUCIBILITY.ipynb)
- **Local CLI Verification:**
  ```bash
  pip install xenocodec==0.9.1
  git clone https://github.com/bahira/xeno.git && cd xeno
  python examples/showcase/01_zero_rebuild_private_rag.py
  python examples/showcase/02_tamperproof_checkpoint_vault.py
  python examples/showcase/03_fixed_ram_moe_and_kv_bridge.py
  python examples/showcase/04_xeno_t4_llm_runner.py --demo-synthetic
  python examples/showcase/05_hf_xenocodec_dropin.py
  python tools/xeno_vault_cli.py demo
  ```

---

## References & Archived Telemetry

1. `docs/data/t4_repro_2026-12-16.json` — Tesla T4 (`sm_75`, CUDA 13.0) standalone CUDA kernel verification (`xeno_top7_3bit_v2.cu`, `xeno_holder_kv.cu`, `xeno_wave3d.cu`, `xeno_vocab_horizon.cu`).
2. `docs/data/t4_v1_finalizer_2026-12-16.json` — Tesla T4 v1.0 finalizer suite (real `Qwen2.5-0.5B` CUDA VH, `T=4096/8192` post-RoPE KV pruning, `0.5B -> 1.5B` KV bridge, pinned 24-slab expert pager).
3. `docs/data/t4_master_2026-12-16.json` — Tesla T4 master benchmark (`0.5B`/`3B` throughput, LM-head BF16 entropy & sorting control, `T=2048` flat-attention negative control, `Qwen4-35B-A3B` GGUF audit).
4. `docs/data/frontier8_lfm3_2026-12-16.json` — `LiquidAI/LFM3-1.7B` live forward exact pruning audit (`64/64` argmax, `6,144/6,144` head-step Top-1).
5. `proofs/AegisV10.lean` — Lean `v4.36.0` formal proofs of XENO dual-bound, Mersenne `2^61-1`, and `rANS` invariants.
6. `bahira/xeno` (`https://github.com/bahira/xeno`), `bahira/xeno-osfs`, `bahira/xeno-lang`, `bahira/xeno-browser` — XENO-2765 open-source ecosystem (MIT License, DOI `10.5281/zenodo.25122211`).
