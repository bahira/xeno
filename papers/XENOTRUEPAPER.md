# XENO: Bit-Exact Exponent-Factored Arithmetic, Sub-Byte SIMD Unpacking, and L1-Resident Entropy Coding for BF16 Weights and Continuous Tensors

**Author:** Romain Abdel-Aal  
**Date:** December 2026  

---

> **Machine profile (bench-data runner format).** CPU: 8-core `x86_64` AVX2/BMI2/FMA (Intel Haswell per consolidated env `papers/XENO_PAPER_CODEX_v2.md`); OS: Linux; compiler: `GCC 12.2.0`; date: December 2026.

## Abstract

General-purpose lossless compressors (e.g., `zlib`, `zstd`, `lzma`) ignore IEEE-754 bit structure and impose sequential decoding dependencies that prevent direct execution over compressed streams. Conversely, recent lossless neural-weight formats such as DFloat11, ZipNN, and ZipServ compress BFloat16 (BF16) exponents efficiently for storage or GPU Tensor Cores, yet leave open three systems problems: (i) achieving bit-exact, associative reproducibility across parallel CPU threads; (ii) enabling algebraic verification of compressed matrix-vector products without floating-point error tolerances; and (iii) supporting register-only (`GPR`) entropy decoding for kernel spaces alongside sub-byte SIMD unpacking for out-of-cache CPU compute.

We present **XENO**, a unified lossless compression and computation framework built from three composable layers:
1. **Exponent-Factored BF16 Integer Arithmetic:** By rewriting normal BF16 values as exact signed 9-bit integer mantissas scaled by powers of two, $w_i = 2^{E_i - 134}\tilde{m}_i$, dot products factor into pure `int64_t` exponent-bucket sums $B_{a,b}$. This yields strict single- vs. multi-thread associative reproducibility (`1T == 8T`), immunity to catastrophic floating-point cancellation (`0.0` error on `[+1e18, 3.141593, -1e18]`), pure-integer AVX2 `vpmaddwd` execution without FMA units, and exact Freivalds matrix-multiplication verification in $\mathbb{F}_{2^{61}-1}$ with zero floating-point tolerance.
2. **Dual-Regime BF16 Coding (`v6` GPR-tANS & `v7`/`Top7-3Bit` AVX2):** An 11-bit zero-gap 5-lane interleaved tANS codec (`v6`) using an 8 KiB L1 table and `_bzhi_u64` reaches `65.98%–66.22%` ratio (near the `65.38%` Shannon bound on $\mathcal{N}(0, 0.02^2)$) at `5.93–6.86 GiB/s` using zero FPU/SIMD registers. For DRAM-bound execution, `Top7-3Bit` (`71.94%`) unpacks eight 3-bit exponent codes in 4 AVX2 instructions (`vpshufb`, `vpmullw`, `vpsrlw`, `vpand`) without `vpsrlvd`, pairing with non-temporal `vmovntdq` stores (`1.72×` RFO reduction, `19.32–23.88 GB/s` DRAM decode) and an adaptive 4,096-weight tile router (`Unified-4K`).
3. **UB-Safe Modular Bijections & Harmonic Attractors:** An unsigned-safe order-preserving bijection $\phi_{32}$ over $\mathbb{Z}/2^{32}\mathbb{Z}$ (verified across all $2^{32}$ bit patterns with `0` errors) pairs with reversible 5/3 lifting wavelets, Z-transform harmonic annihilation $\text{AR}(2k)$, a 1-step coupled $SO(2)$ rotation predictor for smooth RoPE trajectories (lifting `0-ULP` residuals from `38.5%–48.0%` to `60.3%–73.1%`), and `NaN`-safe algebraic anomaly healing.

We also document negative results and physical boundaries observed on 8-core AVX2 hardware: SIMD lockstep degradation in carryless range encoding, cache-residency crossovers where raw BF16 outperforms SIMD unpacking inside L3, and noise amplification of $\text{AR}(2)$ on uncorrelated token keys.

---

## 1. Introduction

Memory capacity and DRAM bandwidth—rather than raw arithmetic throughput—govern both CPU inference of foundation models and high-rate continuous telemetry. Storing BFloat16 (BF16) weights or 32-bit floating-point (`float32`) physical streams uncompressed wastes substantial memory bandwidth, while standard LZ77/LZMA codecs fail to exploit low exponent entropy and cannot execute arithmetic directly on compressed payloads.

Recent domain-specific codecs address subsets of this problem. For AI weights, ZipNN [1], DFloat11 [2], ZipServ [3], and Unweight [4] exploit the skewed exponent distribution of BF16 (~`2.55` bits of entropy vs. `8` allocated bits) to achieve ~`30%–34%` lossless size reduction. For floating-point time series, Gorilla [5], Chimp [6], and ALP [7] accelerate streaming storage via XOR residuals or decimal scaling. However, existing designs leave critical gaps:
* **Floating-point non-associativity and unverifiability:** Parallel reductions over decoded `float32` values remain order-dependent (`(a+b)+c != a+(b+c)`), preventing bit-identical `1T == 8T` execution and forcing approximate $\epsilon$-tolerances in algebraic checks such as Freivalds' algorithm.
* **SIMD/Kernel dichotomy:** Entropy coders that reach Shannon bounds often rely on branchy variable-length bitstreams (incompatible with wide SIMD) or vector registers (requiring `kernel_fpu_begin()` in OS kernels such as Linux `zram`).
* **Unbounded UB and NaN hazards in predictive codecs:** Naive signed-integer floating-point mappings and `fabs(x - pred) > tau` guards silently break on `INT32_MIN` (`-NaN`) or bit-30 exponent bit-flips.

**Contributions.** This paper makes four cohesive, experimentally verified contributions on `x86_64` AVX2/BMI2/FMA silicon:
1. **Bucket-Factored BF16 Algebra (§3):** An exact decomposition of BF16 inner products into signed integer mantissa buckets $B_{a,b} \in \mathbb{Z}$, enabling bit-identical parallel reductions, Kulisch-style cancellation immunity, integer-only AVX2 `vpmaddwd` kernels, and exact Freivalds verification over $\mathbb{F}_{2^{61}-1}$.
2. **L1-Resident GPR-Only tANS & 3-Bit AVX2 Unpacking (§4):** A zero-gap 5-lane 11-bit tANS decoder bounded strictly within one 64-bit read ($7 + 5 \times 11 = 62 < 64$) using zero FPU/vector registers, paired with a `vpsrlvd`-free 3-bit AVX2 unpacker (`Top7-3Bit`), exact exception-masking proofs, `vmovntdq` RFO bypass, and `Unified-4K` adaptive tiling.
3. **UB-Safe IEEE-754 Bijections & Harmonic Annihilation (§5):** Exhaustively verified modular bijections $\phi_{32}$ over $\mathbb{Z}/2^{32}\mathbb{Z}$, a 1-step $SO(2)$ rotation predictor for smooth RoPE signals, `NaN`-safe self-healing without FEC overhead, and exact analytical bounds for Subbotin termination and 128-bit reciprocal rANS division.
4. **Controlled Physical Boundaries & Negative Results (§6):** Explicit quantification of where compression helps vs. hurts—including L3 vs. DRAM crossovers, multi-lane range-coder divergence, and uncorrelated RoPE noise amplification.

---

## 2. Background and Related Work

* **Lossless Neural Weight Compression:** ZipNN [1] splits BF16 exponent and sign/mantissa planes and compresses exponents via Huffman/ANS/zstd, saving ~`33%` on Llama-3/Mistral checkpoints. DFloat11 [2] applies Huffman coding with GPU SRAM lookup tables for bit-exact ~`30%` reduction. ZipServ [3] introduces fixed-length Tensor-Core-Aware Triple Bitmap Encoding (`TCA-TBE`) to eliminate thread divergence in fused GPU GEMM (`ZipGEMM`). Unweight [4] targets Hopper `WGMMA` shared-memory swizzling. XENO differs by providing (a) a pure-GPR L1-resident tANS decoder for CPU/kernel workloads, (b) a 4-instruction 3-bit AVX2 unpacker without `vpsrlvd`, and (c) exact exponent-bucket integer factorization for associative reproducibility and $\mathbb{F}_{2^{61}-1}$ Freivalds verification.
* **Floating-Point Stream Compression:** Gorilla [5] and Chimp [6] encode XOR differences of consecutive IEEE-754 values, while ALP [7] adapts decimal-to-integer scaling for analytical database scans. Our Mode 5 (`AR + φ32`) targets continuous oscillatory/smooth `float32` signals via exact modular differences in an order-preserving integer ring coupled with Z-transform harmonic annihilation.
* **Entropy Coding Foundations:** Asymmetric Numeral Systems (rANS/tANS) [8] approach Shannon entropy with table-driven state transitions, while carryless range coding [9] avoids carry propagation over 32-bit unsigned intervals. We derive exact hardware bit-width invariants for both.

---

## 3. Bucket-Factored BF16 Arithmetic

### 3.1 Exact Signed-Mantissa Decomposition (Normal & Subnormal Safe)

In IEEE-754 BFloat16 ($S_1 E_8 M_7$), every normal number ($E \in [1, 254]$) equals:
$$w_i = (-1)^{S_i} \left(1 + \frac{M_i}{128}\right) 2^{E_i - 127} = \frac{\tilde{m}_{W,i}}{128} \, 2^{E_i - 127}, \qquad \tilde{m}_{W,i} = (-1)^{S_i}(128 + M_i) \in [-255, -128] \cup [128, 255]$$

**Zero and Subnormal Guard ($E = 0$):** The implicit leading `1` bit holds strictly for $E > 0$. Whenever $E_i = 0$, the implicit bit is `0` ($\tilde{m}_{W,i} = (-1)^{S_i} M_i$ at exponent $-126$); in particular, $\pm 0.0$ has $M_i = 0 \implies \tilde{m}_{W,i} = 0$. All bucket kernels mask $E_i = 0$ into a zero/subnormal guard before accumulating normal buckets.

Grouping normal weights $W$ into Top-7 exponents $\{E_a\}_{a=0}^6$ (covering `97.87%` of $\mathcal{N}(0, 0.02^2)$ weights) and normal activations $x$ into exponent buckets $\{F_b\}_{b=0}^6$ (plus sparse exception lists $\mathcal{E}$), any dot product factors as:
$$\langle W, x \rangle = \sum_{a=0}^{6}\sum_{b=0}^{6} 2^{E_a + F_b - 268} \underbrace{\left(\sum_{i \in (a,b)} \tilde{m}_{W,i} \cdot \tilde{m}_{X,i}\right)}_{B_{a,b} \in \mathbb{Z}} + \text{Exc}$$
where $2^{-127-7} \cdot 2^{-127-7} = 2^{-268}$ is exact.

### 3.2 Four Verified Algebraic Corollaries

1. **Associative Parallel Determinism (`1T == 8T`):** Because each bucket sum $B_{a,b}$ is accumulated strictly in `int64_t` integer arithmetic, addition is associative and commutative. Single-threaded and 8-threaded reductions produce bit-identical results, eliminating standard `float32` reduction drift (e.g., `12.086049` at `1T` vs. `12.085970` at `8T`).
2. **Pure-Integer AVX2 `vpmaddwd` Execution (0 FMA):** Since $|\tilde{m}_{W,i}|, |\tilde{m}_{X,i}| \le 255$, each term fits in `int16_t` and each pairwise product sum in `_mm256_madd_epi16` is bounded by $2 \times 255^2 = 130\,050 \ll 2^{31}-1$ (safe in `int32_t` for up to $16\,513$ pairs before widening to `int64_t`). This allows exact BF16 dot-product accumulation on integer-only ALUs (`64K` MACs in `5.9 µs`, `B_avx == B_sc`).
3. **Kulisch-Style Cancellation Immunity:** Values with different exponents never mix prior to final bucket scaling. On `[+1e18, 3.141593, -1e18]` in `float32` (using 256 `float32` exponent buckets with $\tilde{m}_i = (-1)^{S_i}(2^{23} + M_i)$), standard `float32` and `float64` (53-bit significand) both lose `3.141593` (`0.000000`), whereas bucketed integer accumulation cancels `+1e18` and `-1e18` identically inside their shared exponent bucket and recovers `3.141593` with **`0.000e+00`** error.
4. **Exact Freivalds Verification over $\mathbb{F}_{2^{61}-1}$:** Standard Freivalds' algorithm ($r^\top(Wx) \stackrel{?}{=} (r^\top W)x$) requires fuzzy $\epsilon$-tolerances on IEEE-754 outputs. Scaling each normal BF16 entry by $2^{134}$ maps $w_i \mapsto \tilde{m}_{W,i} \cdot 2^{E_i} \in \mathbb{Z}$, making $2^{268}(Wx)$ an exact integer matrix-vector product. Evaluating both sides modulo the Mersenne prime $p = 2^{61} - 1$ (via `__uint128_t` with fast `(hi + lo)` reduction) yields zero-tolerance verification: honest outputs verify identically (`1/1`), while any 1-bit forgery in $y$ is detected with failure probability $\le 1/p$.

**Security Scope of Scale-Blinding:** Permuting the 7 bucket indices $(\pi_W, \pi_X)$ hides the scales $2^{E_a}, 2^{F_b}$ from an untrusted compute server (`392 B` returned across $49$ `int64_t` buckets), but still exposes the exponent equivalence classes (which indices share an exponent) and bucket frequencies. We therefore classify this primitive strictly as *scale-blinding*, not IND-CPA encryption.

---

## 4. Dual-Regime BF16 Coding: GPR-Only tANS (`v6`) and Sub-Byte SIMD (`v7` / `Top7-3Bit`)

BF16 weights are split into an exponent plane $P_{\text{exp}}[i] = (w_i \gg 7) \,\&\, \text{0xFF}$ and a packed sign+mantissa plane $P_{\text{sm}}[i] = ((w_i \gg 8) \,\&\, \text{0x80}) \mid (w_i \,\&\, \text{0x7F})$. On $5 \times 10^6$ weights drawn from $\mathcal{N}(0, 0.02^2)$, empirical entropies are $H(E) = 2.546\text{ bits}$ and $H(S+M \mid E) = 7.915\text{ bits}$, giving an information-theoretic bound of **$65.38\%$**; the Top-15 exponents cover **`99.985%`** and the Top-7 cover **`97.87%`**.

### 4.1 `XENO-CPU v6`: 11-bit Zero-Gap $\times 5$ tANS in Pure GPR Registers

* **Bijective State Table:** With $\text{TLOG} = 11$ ($L = 2048$ states in $[2048, 4095]$) and spread step $\Delta = \frac{L}{2} + \frac{L}{8} + 3 = 1283$, $\gcd(1283, 2048) = 1$ guarantees a full bijection on $[0, 2047]$. Each entry packs `newStateIdx = (sub << nb) - 2048` (`12` bits), `nb` (`4` bits), and symbol `s` (`8` bits) into one `uint32_t`, keeping the entire decoding table in **8,192 bytes** (L1-resident).
* **Zero-Gap Invariant & Single 64-Bit Read Bound:** The backward encoder shifts bits MSB-first and aligns any $k \in [1, 7]$ leftover bits to the high bits of the initial byte (`leftover << (8 - k)`), emitting nothing if $k = 0$. The 5-lane interleaved decoder starts at `bpos = (8 - k) & 7 <= 7`, issues one unaligned little-endian load `win = *(uint64_t*)(stream + byte_pos)`, and extracts 5 symbols via `_bzhi_u64(win >> bpos, nb)`. Since $n_b \le 11$, total bit consumption is bounded by:
  $$b_{\text{pos}} + \sum_{w=0}^{4} n_{b,w} \le 7 + 5 \times 11 = 62 < 64$$
  proving 5 lanes is the exact mathematical maximum for `TLOG = 11` within a single 64-bit load without refill branches.
* **Worst-Case Buffer Rule:** When a rare symbol has $F_s = 1$, $n_b = 11$ (`1.375×` expansion); encoding buffers must allocate at least `2 * CHUNK + 2048` bytes plus `16` tail guard bytes.
* **Kernel Advantage:** Decoding uses exclusively 64-bit GPRs (`uint64_t`, `_bzhi_u64`, and L1 LUT loads) with zero FPU/XMM/YMM instructions, enabling deployment inside Linux kernel `zram`/`zcomp` modules without `kernel_fpu_begin()`.

### 4.2 `XENO-Top7-3Bit` & `XENO-v7`: `vpsrlvd`-Free AVX2 Unpacking & Exception Guards

For DRAM-bandwidth-bound execution, `XENO-v7` encodes Top-15 exponents as 4-bit nibbles (`75.02%–75.11%`) decoded in one `_mm256_shuffle_epi8` (`vpshufb`) lookup plus CSR exception patching. To push compression further to **`71.94%`** (`2.12%` exceptions) without variable-shift `vpsrlvd` overhead, **`XENO-Top7-3Bit`** packs eight 3-bit codes $(c_0 \dots c_7)$ into 24 bits at bit offsets $s_j = (3j) \bmod 8 = \{0, 3, 6, 1, 4, 7, 2, 5\}$ and decodes in 4 AVX2 instructions:
1. `vpshufb` places the straddling 2-byte window of each code into eight `uint16_t` lanes.
2. `vpmullw` multiplies lane $j$ by $2^{7 - s_j} \in \{128, 16, 2, 64, 8, 1, 32, 4\}$ (no 16-bit overflow on bits $0..9$).
3. `vpsrlw 7` shifts each 3-bit code to bits $0..2$.
4. **`vpand 0x07` (Mandatory):** Clears neighboring bits $3..8$ before the 8-byte `vpshufb` exponent LUT.

**Mandatory Exception Masking (`code == 7` / `code == 15`):** Setting the escape entry in the exponent LUT to `0` is insufficient because non-zero $(S+M)$ produces a subnormal float during Pass 1. Pass 1 must explicitly zero escaped lanes via `_mm_cmpeq_epi16` + `vandnps` before Pass 2 adds the exact CSR exceptions—reducing GEMV error `max|dy|` from `0.597` to `9.54e-07` (`v7`) and `2.80e-08` (`Top7-3Bit`).

### 4.3 `Unified-4K`, `TriStream`, and Non-Temporal RFO Bypass (`vmovntdq`)

* **`Unified-4K` Adaptive Tile Router:** On 4,096-weight tiles, a lightweight cost check selects `v6-tANS` if $R_{\text{est,v6}} < 0.82\, R_{\text{SIMD}}$ or $\epsilon_{15} > 4\%$, and $\min(\text{Top7-3Bit}, \text{v7-4Bit})$ otherwise. This prevents exception explosion on Adam second moments (`78.25%` via `v7`) while capturing `50%`-sparse ReLU activations (`43.23%` via `v6`), yielding `64.90%` (`memcmp == 0`) on mixed workloads.
* **`TriStream` Progressive Layout (`75.08%`):** Splitting sorted Top-15 codes and mantissa bits into $T_0 = [S_1 \mid C_{3:1}]$ (4b), $T_1 = [C_0 \mid M_{6:4}]$ (4b, forming an 8-bit FP8 proxy with `cos = 0.999654`), and $T_2 = [M_{3:0}] + \mathcal{E}_{\text{exc}}$ (4b) exposes three precision levels from one bit-exact archive.
* **RFO Bypass (`vmovntdq`):** Decoding out-of-L3 triggers Read-For-Ownership traffic `(2 + alpha) * N` with cached stores vs. `(1 + alpha) * N` with non-temporal `vmovntdq` (measured `1.72×` DRAM speedup: `13.72 -> 23.61 GB/s` at 128 MiB), while fused GEMV reads only `alpha * N`.

---

## 5. UB-Safe IEEE-754 Bijections, Harmonic Annihilation, and Entropy Bounds

### 5.1 UB-Safe Modular Ring $\phi_{32}$ and Wavelet Lifting

For raw `uint32_t u` (`u31 = u >> 31`, `m = u & 0x7FFFFFFFu`), $\phi_{32}(u) = m$ if $u_{31} = 0$ and $-m - 1$ otherwise preserves strict float ordering (`-0.0f -> -1 < 0 <- +0.0f`). In C99/C11, computing `-v - 1` or `d << 1` in signed arithmetic triggers Undefined Behavior on `v == INT32_MIN` (`u = 0xFFFFFFFF`, `-NaN`). Using two's-complement identity $-v - 1 \equiv \sim v$ in unsigned arithmetic:
$$\phi_{32}^{-1}(v) = \begin{cases} (\text{uint32\_t})v & \text{if } v \ge 0 \\ \text{0x80000000u} \mid \sim(\text{uint32\_t})v & \text{if } v < 0 \end{cases}, \qquad Z(d) = \bigl((\text{uint32\_t})d \ll 1\bigr) \oplus \bigl(0\text{u} - ((\text{uint32\_t})d \gg 31)\bigr)$$
eliminates all UBSan faults. Modular prediction residuals $\Delta_u = (\phi_{32}(u_t) - \phi_{32}(\hat{u}_t)) \bmod 2^{32}$ with explicit `fmaf` and `-ffp-contract=off` achieve exact invertibility across all **$2^{32} = 4\,294\,967\,296$** 32-bit bit patterns (`0` errors in `2.06 s`). Integer LeGall `5/3` lifting (`int64_t`) directly over $\phi_{32}(u_i)$ preserves `memcmp == 0` roundtrip reversibility.

### 5.2 Harmonic Annihilation & 1-Step $SO(2)$ RoPE Rotation

Any sum of $k$ damped or undamped harmonics $r_m^t \cos(\omega_m t + \varphi_m)$ is annihilated by the Z-transform operator $\prod_{m=1}^k (1 - 2r_m \cos(\omega_m) q^{-1} + r_m^2 q^{-2}) x_t = 0$ (verified to `2.55e-15` residual at $r=0.992$).

**1-Step Coupled Rotation vs. 2-Step `AR(2)`:** On `float32` Rotary Position Embedding (RoPE) pairs $(x_t, y_t)$, 2-step `AR(2)` ($2\cos\theta\, x_{t-1} - x_{t-2}$) compounds quantization rounding across two delays (`0-ULP` exactness `38.45%` in `float32`, `47.96%` in tuned runs). Applying the exact 1-step $SO(2)$ rotation matrix $\begin{pmatrix}\cos\theta & -\sin\theta \\ \sin\theta & \cos\theta\end{pmatrix}\begin{pmatrix}x_{t-1}\\ y_{t-1}\end{pmatrix}$ eliminates two-delay error amplification, lifting `0-ULP` residuals to **`60.30%`** in `float32` (**`97.20% <= 1 ULP`**) and **`73.09%`** (`98.71% <= 1 ULP`) with `vfmadd231pd` FP64 intermediates, while halving predictor seed state (`256 B` vs. `512 B`).

### 5.3 `NaN`-Safe Algebraic Self-Healing & Coder Invariants

* **`NaN`-Safe Anomaly Predicate:** A bit-flip on bit 30 of a `float32` with $|x| \in [1, 2)$ sets exponent `0xFF`, producing `NaN`. In IEEE-754, `fabs(x[t] - pred) > tau` evaluates to `false` on `NaN`, silently leaking corrupted values. The required predicate is **`!(fabs((double)x[t] - pred) <= tau)`**, which traps `NaN`, `±Inf`, and jumps identically (`54/54` healed via $\text{AR}(4)$ without FEC). *Physical limit:* consecutive bursts ($\ge 2$ adjacent flips) propagate into the recurrence unless anchored periodically, and near zero-crossings ($|x| \le 10^{-8}$) physical amplitude thresholding must replace raw ULP thresholds.
* **Subbotin Carryless Termination & 128-Bit rANS Domain:** In unsigned 32-bit carryless range coding, whenever $(L \oplus (L+R)) \ge 2^{24}$ while $R < 2^{16}$, a carry crosses `0x01000000`, forcing $(L \,\&\, \text{0xFFFF}) \neq 0$; thus $R_{\text{new}} = (-L) \,\&\, \text{0xFFFF} \ge 1$ guarantees termination in at most 2 shifts (verified on `L=0x00FFFFF0, R=0x0020`). In rANS ($M=2^{12}$), writing $\lceil 2^{48}/F_s \rceil = (2^{48}+r)/F_s$ ($0 \le r < F_s$) shows $\lfloor x \lceil 2^{48}/F_s \rceil / 2^{48} \rfloor \equiv \lfloor x / F_s \rfloor$ whenever $x \cdot r < 2^{48}$—exact for all $F_s \le 4096$ up to $x < 2^{36}$ (exhaustively verified to `0` errors).

---

## 6. Experimental Evaluation and Physical Boundaries

Benchmarks were executed on 8-core `x86_64` AVX2/BMI2/FMA Linux systems (`GCC 12.2.0 -O3 -march=native -ffp-contract=off -fopenmp`, `MemTotal = 2.0 GiB`), audited under `-fsanitize=address,undefined` (`0` errors) and verified bit-exact (`memcmp == 0`, `SHA-256`, or exact numerical reference).

### 6.1 Summary of Verified Kernels and Throughput

| Component / Benchmark | Configuration & Scale | Ratio / Footprint | Measured Throughput / Metric | Verification |
| :--- | :--- | :---: | :--- | :--- |
| **Bucket-Factored Kulisch** | `[+1e18, 3.141593, -1e18]` | 256 exp buckets | `err = 0.000e+00` (vs `f32`/`f64 = 0.0`) | Exact `int64_t` ✅ |
| **Bucket Freivalds $\mathbb{F}_{2^{61}-1}$** | `64×64` BF16 matmul | Exact mod $2^{61}-1$ | Honest `1/1`, 1-bit cheat caught `1/1` | 0 FP tolerance ✅ |
| **`XENO-CPU v6` (tANS 11b)** | `128 MiB` BF16 $\mathcal{N}(0,0.02^2)$ | **65.98%–66.22%** | Enc `440–1,662 MiB/s` \| Dec **`5.93–6.86 GiB/s`** | `memcmp == 0` ✅ |
| **`XENO-SIMD v7` (`vpshufb`)** | `2 MiB` (L2/L3) / `128 MiB` (DRAM) | **75.02%–75.11%** | **`113.62 GB/s`** (L2/L3) \| **`19.32–23.61 GB/s`** (`vmovntdq` DRAM) | `memcmp == 0` ✅ |
| **`XENO-Top7-3Bit` (3b AVX2)** | `32 MiB` / `1.41 GiB` BF16 | **71.94%** (`2.12%` exc) | `23.88 GB/s` NT dec \| `15.34 GB/s` VM GEMV | `max\|dy\| = 2.8e-8` ✅ |
| **`Unified-4K` Router** | Dense / Adam $v$ / ReLU / Mixed | `73.2%` / `78.3%` / `43.2%` / **`64.90%`** | `18.95` / `13.73` / `2.97` / `7.30 GB/s` | `memcmp == 0` ✅ |
| **`XENO-GEMV v7` (Cold DRAM)** | `8192×8192` BF16 (`128 MiB`) | `96.1 MiB` read | **`2.85 ms` (`47.14 GB/s`)** vs 4-acc Raw `2.99 ms` (`44.91 GB/s`, **`1.05×`**) | `max\|dy\| = 5.9e-7` ✅ |
| **`XENO-2765-C` + `BCJ mod 2^32`** | Mixed corpus (`73.4 KB`) / `gcc-12` ELF | `32.65%` (vs `lzma 44.39%`) / `30.74%` (`BCJ+lzma`) | `907 MiB/s` enc / `2.29 GiB/s` dec (`32 MiB f32`) | `memcmp == 0` / `SHA-256` ✅ |
| **Base-3 $\to$ Base-4 DNA** | `98,376 nt` + 40 mutations | 0 homopolymers | `40/40` self-healed via `AR(4)` (0 FEC) | `memcmp == 0` ✅ |

### 6.2 Controlled Negative Results and Physical Boundaries

1. **Roofline Ceiling & L3 vs. DRAM Crossover in GEMV:** Because `v7` reduces BF16 traffic by `25%`, the hard physical speedup ceiling in purely DRAM-bound regimes is $1 / 0.75 = \mathbf{1.33\times}$ minus AVX2 unpacking ALU latency (`~8–10` cycles for `vpmullw`). On cold flushed `128 MiB` DRAM against a 4-accumulator FMA `Raw BF16` baseline, we measure **`1.05×`** (`2.85 ms` vs. `2.99 ms`; up to `1.13×–1.27×` on lower-bandwidth configurations). Inside warm L3 cache (`< 8–72 MiB`), raw `cvtepu16_epi32 + slli 16` remains faster (`4.01 ms/tok` vs. `6.62 ms/tok` for `v7`).
2. **Carryless Range Coder SIMD Divergence:** Across 8 interleaved AVX2 lanes (`4M` symbols), decoding accelerates `1.28×` (`46.4 -> 59.6 MiB/s`), but encoding slows from `134.2 -> 90.6 MiB/s` because the data-dependent renormalization `while` loop breaks SIMD lockstep—quantifying why `tANS` dominates `CPU` throughput.
3. **RoPE `AR(2)` Noise Amplification on Uncorrelated Keys:** While 1-step rotation and `AR(2)` reduce residual variance by `36×` (`std: 1.017 -> 0.028`) on slowly drifting analytical RoPE trajectories (`~56%` compressed size), applying $1 - 2\cos\theta\,q^{-1} + q^{-2}$ to uncorrelated token-to-token keys (`std = 0.693`) **amplifies** residual standard deviation by **`1.73×`** (`1.197`). Thus, `AR(2)` RoPE compression is effective only on low-frequency/sink channels or smooth trajectories, not arbitrary high-variance attention heads.
4. **Distributed Gradient Sync (`10 GbE`) Breakeven:** At `10 GbE` (`1.25 GB/s`), CPU encode+decode latency (`15.9 ms`) exceeds the network time saved by `25%` byte reduction (`6.7 ms`), making CPU-side compression worthwhile only for slower links, `Dual-Plane` sparse gradients (`~43%`), or GPU HBM3 kernels.

---

## 7. Threats to Validity and Future Work

* **Real Model & Corpus Benchmarking:** Our BF16 evaluations used $\mathcal{N}(0, 0.02^2)$ weights, AdamW MLP training traces, and real OS ELF binaries (`/usr/bin/gcc-12`, `/usr/bin/python3`, `libc.so.6`). Systematic evaluation of `Unified-4K` and `Bucket-Factored` kernels on production `.safetensors` checkpoints (e.g., Llama-3 / Qwen2.5 `embed_tokens`, `down_proj`, real long-context KV caches) directly against `ZipNN` [1] and `ALP` [7] on standard time-series benchmarks is the immediate next step.
* **Hardware Ports:** Moving `Top7-3Bit`, `TriStream`, and `Bucket-Factored` integer GEMM onto GPU HBM3 (`Triton` / `CUDA` `dp4a` / WebGPU `WGSL`, where initial `f64` logic tests show `max|dy| = 1.11e-16`) will unlock higher arithmetic intensity where `1.33×–2.0×` memory traffic reductions are not offset by CPU unpacking latency, while upstreaming the 100%-GPR `v6` tANS decoder into Linux `zram` avoids `kernel_fpu_begin()`.

---

## 8. Conclusion

XENO demonstrates that lossless compression can serve simultaneously as a bandwidth amplifier, a deterministic integer arithmetic substrate, and a formal verification boundary. By combining exact exponent-bucket mantissa factoring (`1T == 8T`, Kulisch anti-cancellation, Freivalds $\mathbb{F}_{2^{61}-1}$), pure-GPR L1-resident tANS (`6.86 GiB/s`), `vpsrlvd`-free 3-bit AVX2 unpacking (`71.94%`), and UB-safe modular IEEE-754 bijections ($\phi_{32}$, 1-step $SO(2)$ RoPE), the framework establishes bit-exact reproducibility (`memcmp == 0`) while cleanly delineating its physical limits across L3/DRAM boundaries and signal correlation regimes.

---

## References

[1] M. Hershcovitch, L. Choshen, A. Wood, et al., "ZipNN: Lossless Compression for AI Models," *IEEE Cloud / arXiv:2411.05239*, 2024/2025.  
[2] T. Zhang, Y. Sui, S. Zhong, V. Chaudhary, X. Hu, and A. Shrivastava, "70% Size, 100% Accuracy: Lossless LLM Compression for Efficient GPU Inference via Dynamic-Length Float (DFloat11)," *Advances in Neural Information Processing Systems (NeurIPS)*, 2025.  
[3] R. Fan, X. Yu, X. Pan, Z. Li, W. Luo, Q. Wang, W. Wang, and X. Chu, "ZipServ: Fast and Memory-Efficient LLM Inference with Hardware-Aware Lossless Compression," *Proceedings of ACM ASPLOS*, 2026.  
[4] I. Nikulin, "Unweight: Lossless MLP Weight Compression for LLM Inference," *Cloudflare Technical Report Cf-TR-2026.04.v1*, 2026.  
[5] T. Pelkonen, S. Franklin, P. Cavallaro, Q. Huang, J. Meza, J. Teller, and K. Veeraraghavan, "Gorilla: A Fast, Scalable, In-Memory Time Series Database," *PVLDB*, vol. 8, no. 12, pp. 1816–1827, 2015.  
[6] P. Liakos, K. Papakonstantinopoulou, and Y. Kotidis, "Chimp: Efficient Lossless Floating Point Compression for Time Series Databases," *PVLDB*, vol. 15, no. 11, pp. 3058–3070, 2022.  
[7] A. Afroozeh, L. Kuffó, and P. Boncz, "ALP: Adaptive Lossless Floating-Point Compression," *ACM SIGMOD*, 2024.  
[8] J. Duda, "Asymmetric Numeral Systems: Entropy Coding Combining Speed of Huffman Coding with Compression Rate of Arithmetic Coding," *arXiv:1311.2540*, 2013.  
[9] D. Subbotin, "Carryless Range Coder," 1999.  