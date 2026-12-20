# XPv4: Sub-Millisecond Exact 1M-Token Vector Retrieval via Quantized Dual AABB $\cap$ Ball Pruning, Isometric L2 Bounds, and Parametric Dinkelbach Lifting

**Author:** Romain Abdel-Aal  
**Date:** December 2026  

---

## Abstract

Long-context autoregressive decoding is constrained by key-value (KV) cache memory bandwidth, motivating hierarchical latent pooling (e.g., Fujitsu PHOTON) and geometric range-search indexing. However, three foundational obstacles limit current designs: (i) unweighted coarse pooling dilutes isolated high-salience tokens ("needles") by the pooling factor and contaminates retrieved values; (ii) purely isotropic ball bounds suffer catastrophic collapse under batched multi-query execution when orthogonal needles expand bounding radii; and (iii) appending $-\frac{1}{2}\|K_t\|_2^2$ as an extra lifted coordinate for Euclidean or Gaussian kernels distorts bounding-ball radii $R_B$ when norms vary.

We present **XPv4**, a training-free, exact-or-bounded vector retrieval engine scaling to $N = 2^{20} = 1\,048\,576$ vectors ($D \in \{32, 64, 128\}$) on `x86_64` AVX2 silicon and Turing GPUs (`__dp4a`). XPv4 introduces four tightly coupled mechanisms:
1. **Outward-Rounded Quantized Dual Bounds ($\text{UB}_{\text{box}} \cap \text{UB}_{\text{ball}}$):** Intersecting a directional signed-interval Hölder bound with a centroid-quantized Cauchy-Schwarz ball bound over `int16_t` queries (`[-32767, 32767]` AVX2; `[-16256, 16256]` 15-bit `__dp4a`) and `int8_t` block envelopes guarded by $\eta = 1 + 10^{-5}$ (`0` violations across `80,000` adversarial tests; `int32_t`-overflow-free up to $D = 516$).
2. **Isometric Euclidean Triangle Bound ($\text{UB}_{\text{ball,L2}}$, $\gamma = 1$):** By bounding $\|Q - K_t\|_2 \ge \max(0, \|Q - \hat{\mu}_B\|_2 - R_B)$ directly in $\mathbb{R}^D$ using an outward-rounded lower bound on $\|Q - \hat{\mu}_B\|_2^2$, a single frozen index serves both inner-product ($\gamma = 0$) and exact Euclidean/RBF ($\gamma = 1$) queries with zero norm-coordinate distortion.
3. **L3-Resident Single-Barrier Architecture & KD-Quickselect:** Partitioning data into `4,096` `320 B` Super-Pages (`1.250 MiB` at $D=64$, wholly resident in `8 MiB` L3 cache; `11.6 µs` Phase-1 scan on 8 cores) within one OpenMP parallel region, with optional `INT4` Tier-0 compression (`82.25–82.75 MiB`, `6.19×–6.23×` vs. `512 MiB` FP32).
4. **Zero-Rebuild Algebraic Extensions:** Supporting Dinkelbach parametric fractional retrieval (bilinear selectivity, continuous 3D Tanimoto `ROCS`, constrained Sharpe), dual absolute-value `OMP`, Veronese-Plücker 10D ray queries (`0.0` algebraic error), $\mathcal{O}(2^{M/2})$ Meet-in-the-Middle `32Q` QUBO (`4.295 × 10^9` states), $\mathbb{Z}_4$-invariant $SU(4)$ circuit synthesis (`1.78e-15` phase exactness), and cross-model query-side orthogonal adjoints (`Adjoint Plato's Key`).

On clustered `1M`-token benchmarks with planted needles, XPv4 achieves **`25–35 µs`** (`B=1`, `D=64`, `0.0015%` chunks opened, `~750×–1,029×` vs. `26.1 ms` FP32 scan) and **`0.507 ms`** (`B=16`, `~75×–80×` over a fair register-reused batched AVX2+FMA FP32 baseline). We also report five controlled negative boundaries—multi-agent ball collapse, flat-attention degradation, loose-cluster lifted-norm degradation, `D=128` SimHash+Gray sorting (`2.47%` radius reduction, `100%` open), and `D=128` energy-subspace truncation (`0` argmax agreement)—to establish the exact operational envelope of geometric pruning.

---

> **Machine profile (bench-data runner format).** CPU: Intel Haswell 8-core `x86_64` AVX2/BMI2/FMA (`8 MiB` L3); OS: Linux; compiler: `GCC 12.2.0`; GPU adjunct: `sm_75` Tesla T4 (`CUDA 13.0`); date: December 2026.

## 1. Introduction

At sequence length $T = 1\,048\,576$ and head dimension $D = 64$, exact autoregressive attention streams $2 T D \cdot 4 = 512.0\text{ MiB}$ of FP32 KV state per head per decode step (`1,024.0 MiB` at $D = 128$). Hierarchical compression architectures such as Fujitsu PHOTON [1] reduce bandwidth via learned bottom-up/top-down latent pooling, while recent training-free geometric methods model sparse attention as Axis-Aligned Bounding Box (AABB) and Ball range searching over fixed-size token groups [2].

Deploying exact geometric retrieval at `1M`-token scale exposes five concrete failure modes that we diagnose and solve:
1. **Needle Dilution in Unweighted Pooling:** Averaging 16 tokens into a coarse level $L_2$ attenuates isolated needle logits by $16\times$ (e.g., `14.7000 -> 1.0273`) and contaminates retrieved values (`cos_vs_GT = 0.0262`).
2. **Multi-Agent Orthogonal Collapse:** When $B \in \{8, 16\}$ concurrent queries share an index, isotropic $\text{UB}_{\text{ball}}$ bounds alone collapse (`327,683` chunks unpacked, `20.51 ms`), because a needle aligned with query $q_1$ inflates page radius $R_p$ for orthogonal queries $q_2 \dots q_B$.
3. **Quantization 1-ULP Underflow vs. Slack Blowup:** Quantizing boxes to `int8_t` without outward IEEE-754 slack causes silent `-127` clamp underflows and false pruning; conversely, naive double-`127×` slack forces `100%` chunk unpacking.
4. **Lifted-Norm Distortion in Euclidean/RBF Queries:** Appending $-\frac{1}{2}\|K_t\|_2^2$ as an extra coordinate inflates $R_p$ whenever norms vary across a page, collapsing pruning on loose clusters.
5. **High-Dimensional Curse at $D = 128$:** Attempting to induce spatial locality on isotropic `128D` keys via 20-bit SimHash sorting or top-energy coordinate truncation fails analytically due to unconstrained $\chi^2$ tails.

**Contributions.**
* We prove outward-rounded quantized dual bounds ($\text{UB}_{\text{box}} \cap \text{UB}_{\text{ball}}$) with `int32_t` safety up to $D = 516$ and derive an isometric Euclidean triangle bound ($\text{UB}_{\text{ball,L2}}$, $\gamma = 1$) requiring zero norm coordinates (§3).
* We design a single-barrier L3-resident AVX2 (`INT8`/`INT4`) kernel (`11.6 µs` Phase-1 scan; `25–35 µs` at `1M` tokens, `B=1`) with True-L0 argmax tracking and evaluate it fairly against both unbatched and register-reused batched AVX2+FMA FP32 baselines (§4, §6).
* We unify zero-rebuild algebraic liftings over the same frozen BVH: Dinkelbach fractional retrieval, `OMP`, Veronese 10D ray queries, Meet-in-the-Middle `32Q` QUBO, $\mathbb{Z}_4$-invariant $SU(4)$ synthesis, and query-side orthogonal adjoints (§5).
* We extend the same frozen index with dimension-selective (Active-Mask) queries and an exact parametric read-out of $\ln Z$, entropy, and tilted expected values on one traversal (§3.5, §4.2).
* We document five reproducible negative boundaries delineating where exact geometric pruning degrades (§6.2).

---

## 2. Related Work

* **Hierarchical & Geometric KV-Cache Retrieval:** Fujitsu PHOTON (`arXiv:2512.20687`) [1] trains a hierarchical encoder-decoder to compress long sequences. Closer to our training-free setting, Dehghankar and Asudeh (*NeurIPS 2026*, `arXiv:2605.06763`) [2] formulate sparse attention as geometric range searching over token groups enclosed by Balls and AABBs. XPv4 complements [2] by providing (i) outward-rounded `int16 × int8` quantized dual bounds with explicit IEEE-754 1-ULP guards, (ii) an isometric $\gamma = 1$ triangle bound preserving one index for inner-product and L2 kernels, (iii) an L3-resident `320 B` single-barrier SIMD implementation reaching `25–35 µs`, and (iv) empirical characterization of multi-agent orthogonal collapse.
* **Fractional & Sparse Optimization:** Dinkelbach's parametric method [3] solves fractional ratios via sequences of linear subproblems; Orthogonal Matching Pursuit (OMP) [4] greedily selects maximum-magnitude dictionary atoms.
* **Cross-Model Latent Alignment:** *Plato's Key* (Hazy Research, Nov. 2026) [5] shows that an orthogonal Procrustes rotation plus one global scalar, fit in closed form on fewer than 5 000 shared facts, lets one frozen LLM use another's hidden-state keys for factual recall: `41%` median single-hop transfer across 12 base models (eight families, 1.5B–27B) against a `55%` self-swap ceiling (`73%` of it retained), with random/shuffled controls at most `2.2%`; a chained A→B→C rotation keeps `99%` of the direct map, `256` principal components per model keep `74%`, and a rotated donor key unlocks `18%` of the recipient's *dark memories* (facts it stores but cannot recall; `267` of `1 463`). An independent check [6] stresses three limits we inherit: it is a blog post with no released paper, code or data, it covers base (not instruct) models, and only one-hop factual recall — multi-hop reasoning and post-trained models are the authors' stated future work. We combine its Procrustes operator with the adjoint identity on XPv4 keys so only queries are rotated.

---

## 3. Dual-Bound Algebra, Quantization Safety, and Isometric L2 Bounds

Given $N = 2^{20}$ keys $K_t \in \mathbb{R}^D$ partitioned into `4,096` Super-Pages ($256$ tokens each) and `65,536` Chunks ($16$ tokens each)—optionally constructed via parallel OpenMP KD-Quickselect ($\mathcal{O}(N)$ per tree level)—XPv4 computes exact argmax $t^* = \arg\max_t \langle Q, K_t\rangle$ and Gibbs partition sums $\ln Z(\beta, Q) = \ln \sum_{t=0}^{N-1} e^{\beta(\langle Q, K_t\rangle - \frac{\gamma}{2}\|K_t\|_2^2)/\sqrt{D}}$ ($\gamma \in \{0, 1\}$).

### 3.1 Theorem 1 — Outward-Rounded Directional Box Bound ($\text{UB}_{\text{box}}$)

For any block $B \subset \{0, \dots, N-1\}$ with IEEE-754 guard $\eta = 1 + 10^{-5}$ (the reference kernel's `ETA = 1.00001`) and the convention $s_B = 1$ for an all-zero block:
$$s_B = \frac{\max_{t \in B} \|K_t\|_\infty}{127}\,\eta \;\; (\text{or } 1 \text{ if } B \text{ is all-zero}), \quad L_q[d] = \operatorname{clamp}_{[-127,127]}\!\left(\left\lfloor \frac{\min_{t\in B} K_t[d]}{s_B} \right\rfloor\right), \quad U_q[d] = \operatorname{clamp}_{[-127,127]}\!\left(\left\lceil \frac{\max_{t\in B} K_t[d]}{s_B} \right\rceil\right)$$
Because $\eta > 1$ enforces $|K_t[d]|/s_B < 127$ strictly, clamping never clips any coordinate ($L_q[d]s_B \le K_t[d] \le U_q[d]s_B$). Quantizing query $Q$ to `int16_t` on $[-M_Q, M_Q]$ ($M_Q = 32767$ on AVX2; $M_Q = 16256 = 127 \times 128$ for 15-bit split CUDA Turing `__dp4a`) with $q_s = \frac{\|Q\|_\infty}{M_Q}\eta$ (or $1$ if $Q = 0$), $Q_d^q = \operatorname{round}_{[-M_Q,M_Q]}(Q[d]/q_s)$, and $\epsilon_{Q,1} = \eta\sum_{d=0}^{D-1}|Q[d] - Q_d^q q_s|$, selecting $B^*[d] = U_q[d]$ if $Q_d^q \ge 0$ else $L_q[d]$ (`_mm256_blendv_epi8`) gives:
$$\frac{\langle Q, K_t \rangle}{\sqrt{D}} \le \text{UB}_{\text{box}}(B) = \left(\sum_{d=0}^{D-1} Q_d^q B^*[d]\right)\frac{q_s s_B}{\sqrt{D}} + \frac{127\,\epsilon_{Q,1}\,s_B}{\sqrt{D}}$$

**`int32_t` Safety:** $|\sum_d Q_d^q B^*[d]| \le D \cdot 32767 \cdot 127$, equaling $2.66 \times 10^8$ ($D=64$) and $5.33 \times 10^8$ ($D=128$), strictly below $2^{31}-1$ (overflow-free up to $D = 516$).

### 3.2 Theorem 2 — Centroid-Quantized Ball Bound ($\text{UB}_{\text{ball}}$)

Let $\hat{\mu}_B = \mu_q \cdot s_\mu$ be the quantized `int8_t` centroid of block $B$, and $R_B = \eta \max_{t \in B} \|K_t - \hat{\mu}_B\|_2$ be the exact Euclidean radius **centered on $\hat{\mu}_B$** (absorbing centroid quantization error into $R_B$). By Hölder's inequality and Cauchy-Schwarz:
$$\frac{\langle Q, K_t \rangle}{\sqrt{D}} \le \text{UB}_{\text{ball}}(B) = \left(\sum_{d=0}^{D-1} Q_d^q \mu_q[d]\right)\frac{q_s s_\mu}{\sqrt{D}} + \frac{127\,\epsilon_{Q,1}\,s_\mu}{\sqrt{D}} + \frac{\|Q\|_2 \, R_B}{\sqrt{D}}$$

### 3.3 Theorem 3 — Dual Anti-Collapse Conjunction ($\text{UB}(B) = \min(\text{UB}_{\text{box}}(B), \text{UB}_{\text{ball}}(B))$)

Under batched multi-query execution ($B \in \{8, 16\}$), $\text{UB}_{\text{ball}}$ alone collapses (`327,683` chunks unpacked, `20.51 ms`): any outlier needle inflates $R_p$ isotropically, admitting orthogonal queries. Conversely, $\text{UB}_{\text{box}}$ rejects orthogonal needles coordinate-wise, while $\text{UB}_{\text{ball}}$ eliminates hypercube corner looseness on smooth blocks (cutting `strength=6.0` unpacking from `1,890` to `670` chunks). Their intersection preserves `1`-chunk-per-query selectivity under batching.

### 3.4 Theorem 4 — Isometric Euclidean Triangle Bound ($\text{UB}_{\text{ball,L2}}$, $\gamma = 1$)

To support exact Euclidean distance and Gaussian RBF kernels ($\gamma = 1$) **without** storing $-\frac{1}{2}\|K_t\|_2^2$ as a $(D+1)$-th coordinate that distorts $R_B$, observe that:
$$\langle Q, K_t\rangle - \frac{1}{2}\|K_t\|_2^2 = \frac{1}{2}\|Q\|_2^2 - \frac{1}{2}\|Q - K_t\|_2^2$$
By the reverse triangle inequality over $K_t \in \text{Ball}(\hat{\mu}_B, R_B)$, $\|Q - K_t\|_2 \ge \max(0, \|Q - \hat{\mu}_B\|_2 - R_B)$. Using the outward-rounded quantized upper bound $\text{UB}_\mu(Q) \ge \langle Q, \hat{\mu}_B\rangle$ from Theorem 2 (with precomputed $\|\hat{\mu}_B\|_2^2$), we obtain a guaranteed lower bound on centroid distance:
$$d_{\min}(Q, B) = \max\!\left(0,\; \sqrt{\max\!\big(0,\, \|Q\|_2^2 - 2\,\text{UB}_\mu(Q) + \|\hat{\mu}_B\|_2^2\big)} - R_B\right)$$
$$\implies \max_{t \in B}\left(\langle Q, K_t\rangle - \frac{1}{2}\|K_t\|_2^2\right) \le \text{UB}_{\text{ball,L2}}(B) = \frac{1}{2}\|Q\|_2^2 - \frac{1}{2} d_{\min}(Q, B)^2$$
Thus, a single frozen `D`-dimensional index executes both inner-product ($\gamma = 0$) and exact Euclidean/Gaussian ($\gamma = 1$) queries with zero norm-coordinate inflation.

In the reference kernel the $\gamma = 1$ branch additionally intersects $\text{UB}_{\text{ball,L2}}$ with a separation bound: since $-\frac{\gamma}{2}\|K_t\|_2^2 \le \gamma\, b_{\max}$ with $b_{\max} = \max_{t \in B}\left(-\frac{1}{2}\|K_t\|_2^2\right)$ (precomputed per block as `bmax`), one has $\text{UB}_{\text{sep}}(B) = \text{UB}(B) + \gamma\, b_{\max}$, and the returned bound is $\min(\text{UB}_{\text{sep}}, \text{UB}_{\text{ball,L2}})$. Rounding guards of $10^{-8}$ (inner product) and $10^{-6}$ (L2) are added before the final outward scaling by $1/\sqrt{D}$.

### 3.5 Dimension-Selective Queries (Active-Mask)

When some sensors or embedding coordinates are missing at query time, the kernel accepts a boolean `active_mask` of length $D$ (consolidating the Active-Mask extension). Inactive coordinates are zeroed before quantization, so they contribute nothing to $\langle Q, K_t\rangle$, and the box bound reduces to the active coordinates only. For $\gamma = 1$ the kernel bypasses quantization and computes the exact squared distance to the block's quantized box over the active set $\mathcal{A}$:
$$d^2_{\min}(Q, B) = \sum_{d \in \mathcal{A}} \operatorname{dist}\!\big(Q[d],\, [L_q[d]\,s_B,\, U_q[d]\,s_B]\big)^2, \qquad \max_{t \in B}\left(-\frac{1}{2}\|Q - K_t\|_2^2\right) \le -\frac{1}{2}\, d^2_{\min}(Q, B)$$
so pruning remains exact under masking instead of inflating radii with zero-padded coordinates. The per-token score uses the same masked squared distance, keeping bound and evaluation consistent.

---

## 4. L3-Resident Architecture & Single-Barrier Protocol

### 4.1 Cache-Aligned 3-Tier Memory Hierarchy ($T = 1\,048\,576$)

| Configuration | Tier 2 (`4,096` Super-Pages) | Tier 1 (`65,536` Chunks) | Tier 0 (`1,048,576` Tokens) | Total Footprint (vs. FP32) |
| :--- | :--- | :--- | :--- | :--- |
| **`XPv4-D64-i8`** | `320 B`/page = **`1.250 MiB`** (L3-resident) | `272 B`/chunk = `17.000 MiB` | `128.50 MiB` (`INT8`) | **`146.75 MiB`** (`3.49×` vs. `512 MiB`) |
| **`XPv4-D64-i4`** | `320 B`/page = **`1.250 MiB`** (L3-resident) | `272 B`/chunk = `17.000 MiB` | `64.50 MiB` (`INT4` nibbles) | **`82.75 MiB`** (`6.19×`; `82.25 MiB` shared scales) |
| **`XPv4-D128-i8`** | `576 B`/page = **`2.250 MiB`** (L3-resident) | `528 B`/chunk = `33.000 MiB` | `264.00 MiB` (`INT8` + scales) | **`299.25 MiB`** (`3.42×` vs. `1,024 MiB`) |

Parallel index construction on 8 cores takes `732.4 ms` (`INT8`), `668.1 ms` (`INT4`), and `743.7 ms` with KD-Quickselect partitioning.

### 4.2 Single-Barrier 4-Path Decoding & True-L0 Argmax

Executing Phases 1–3 inside a single `#pragma omp parallel` block eliminates `~30–40 µs` of redundant OpenMP fork/join overhead:
1. **Phase 1 (Parallel L3 Scan):** Threads stream contiguous `320 B` Super-Pages through L3 cache, evaluate $\text{UB}(p)$ via `_mm256_cvtepi8_epi16` + `_mm256_blendv_epi8` + `_mm256_madd_epi16`, and maintain thread-local Top-8 heaps.
2. **Phase 2 (`#pragma omp single` Probe):** Merges Top-8 pages, probes active chunks to establish global peak lower bound $m_{\text{best}}$, and sets $\Delta_{\text{cut}} = 5.0$.
3. **Phase 3 (4-Path Decode):**
   * *Zero-Skip* ($\text{UB}(p) < m_{\text{best}} - 21.5$): tail contribution $\le 256 e^{-21.5} = 1.18 \times 10^{-7} < \varepsilon_{\text{FP32}}$, skipped with zero DRAM reads.
   * *L3 / L2 Fallbacks*: Jensen mean approximations ($\bar{s}_{L3} + \ln 256$ for $\text{UB} < m_{\text{best}} - (\Delta_{\text{cut}} + 7.0)$; $\bar{s}_{L2} + \ln 16$ for $\text{UB} < m_{\text{best}} - \Delta_{\text{cut}}$).
   * *Exact L0 Vectorized Core*: 4-token AVX2 dot products with degree-6 SIMD `fast_exp256_ps` (`max_rel_err = 3.38e-8`) and **True-L0 Global Argmax Tracking** (resolving `XPv2`'s diffuse-signal desync where Phase 2 missed global peak `#77470`).

**Parametric read-out.** For $\beta > 0$ the same barrier accumulates the Gibbs weights over surviving chunks (threshold $m_{\text{best}} - \Delta_{\text{cut}}$ with $\Delta_{\text{cut}} = -\ln \varepsilon_{\text{cut}}/\beta$), yielding $\ln Z = \beta\, m_{\text{best}} + \ln \sum_t w_t$ with $w_t = e^{\beta(s_t - m_{\text{best}})}$, the tilted entropy $\ln \sum_t w_t - \frac{\sum_t w_t \ln w_t}{\sum_t w_t}$, and the tilted expectation of the value vectors, $\mathbb{E}[V] = \sum_t w_t V_t / \sum_t w_t$ (`EV_out`) — i.e. the exact attention output over the same traversal, with no second pass. When $D = D_{\text{pad}}$ the value buffer aliases the key buffer (`v_alias_k`), so the read-out costs no extra memory.

---

## 5. Zero-Rebuild Algebraic Extensions

An immutable XPv4 BVH natively supports five broader mathematical operators without rebuilding the `1M`-vector index:

1. **Dinkelbach Parametric Fractional Retrieval:** To maximize $\tau^* = \max_t \frac{N(Q, K_t)}{D(Q, K_t)}$ with $D(Q, K_t) > 0$, Dinkelbach's algorithm [3] iterates linear queries $Q(\tau_k) = Q_{\text{num}} - \tau_k Q_{\text{den}}$ until `arg` stabilizes (`1–3` iterations):
   * *Bilinear Selectivity (`On/Off-Target`):* $Q(\lambda) = Q_{\text{on}} - \lambda Q_{\text{off}}$ against untouched $K_t$ (requiring $\langle Q_{\text{off}}, K_t\rangle + c_0 > 0$).
   * *Continuous 3D Tanimoto (`XENO-ROCS`):* Lifting $K_t^{\text{lift}} = [K_t[0..62], -\|K_t\|_2^2]$ and $Q(\tau) = [(1+\tau)Q, \tau]$ gives $\langle Q(\tau), K_t^{\text{lift}}\rangle > \tau\|Q\|_2^2 \iff \text{ROCS}(Q, K_t) > \tau$, with unconditionally positive denominator $\frac{1}{2}(\|Q\|_2^2 + \|K_t\|_2^2 + \|Q-K_t\|_2^2) > 0$.
   * *Constrained Sharpe Ratio:* $K_t^{\text{lift}} = [w_t, -\sigma_t]$, $Q(\lambda) = [\mu, \lambda]$ ($\sigma_t > 0$).
2. **Dual Absolute-Value Sparse Pursuit (`XENO-OMP`):** Evaluates $|\langle r_k, \Phi_t\rangle|$ via $\text{UB}_{|\cdot|}(B) = \min\big(\max(\text{UB}_{\text{box}}(+r_k), \text{UB}_{\text{box}}(-r_k)), |\langle r_k, \hat{\mu}_B\rangle| + 127\epsilon_{r,1}s_\mu + \|r_k\|_2 R_B\big)$ with Gram-Schmidt orthogonalization [4].
3. **Veronese-Plücker 10D Ray Queries & Meet-in-the-Middle `32Q` QUBO:**
   * Lifting 3D points $p=(x,y,z)$ to $K(p) = [x,y,z, x^2,y^2,z^2, xy,xz,yz, \|p\|_2^2]$ and rays $(o,d)$ to $Q(o,d) = [2\beta o_\perp - \gamma d, \beta d^{\circ 2}, 2\beta d_\times, -\beta]$ satisfies $\langle Q, K(p)\rangle = \beta\|o_\perp\|_2^2 - \beta\,\text{dist}^2(p, \text{line}(o,d)) - \gamma\langle p,d\rangle$ identically.
   * Splitting $M = 20 + K$ Ising spins ($K \in \{4, 10, 12\}$; up to $M = 32$, $4.295 \times 10^9$ states) indexes $2^{20}$ internal configurations once ($s_B = 1.0$) and prunes external batches `o` via `UB(o, p) <= E_out[o] - E_best` ($\mathcal{O}(2^{M/2})$ memory).
4. **$\mathbb{Z}_4$-Invariant $SU(4)$ Quantum Circuit Synthesis:** Representing normalized 2-qubit operators $U \in SU(4)$ ($\det U = +1$) in $\mathbb{R}^{32}$ ($\operatorname{Re}(U), \operatorname{Im}(U)$) makes Hilbert-Schmidt overlap $\operatorname{Re}\operatorname{Tr}(U_{\text{target}}^\dagger U_t) = \langle u_{\text{target}}, u_t\rangle_{\mathbb{R}^{32}}$ exact. Because $\det(e^{i\phi} I_4) = e^{4i\phi} = 1$, global phase equivalence over $SU(4)$ reduces **exactly** to four probes over the discrete center $\mathbb{Z}_4 = \{1, i, -1, -i\}$, while appending T-gate count on coordinate `32` enables zero-rebuild Dinkelbach T-count Pareto optimization and Meet-in-the-Middle depth doubling ($U_{\text{deep}} U_B^\dagger$).
5. **Cross-Model Query Adjoints (`Adjoint Plato's Key`):** Given an orthogonal Procrustes map $(R_{AB} \in O(D), s_{AB} > 0)$ fitted via Jacobi SVD on $<5\,000$ anchor states between frozen models $A$ and $B$ [5], the adjoint identity $\langle Q_B,\, s_{AB} R_{AB} K_A\rangle = \langle s_{AB} R_{AB}^T Q_B,\, K_A\rangle$ transforms only query $Q_B$ ($\sim 8\,192$ FLOPs) while leaving $A$'s `1M`-entry index untouched (`0` rebuild). This targets Procrustes-aligned *semantic hidden-state banks*, not mismatched post-RoPE attention keys.

---

## 6. Empirical Evaluation & Controlled Negative Boundaries

Experiments ran on `x86_64` 8-core Intel Haswell (`AVX2/BMI2/FMA`, `8 MiB` L3, `GCC 12.2.0 -O3 -march=native -ffp-contract=off -fopenmp`, `2.0 GiB` RAM, audited `-fsanitize=address,undefined` clean), complemented by independent 8-core `AVX2` C verification suites (†) and `sm_75` Tesla T4 (`CUDA 13.0`) runs.

### 6.1 Core Retrieval & Algebraic Benchmarks ($N = 1\,048\,576$)

| Benchmark / Regime | Reference Baseline | XPv4 Measured | Speedup / Pruning | Exactness / Fidelity |
| :--- | :--- | :--- | :--- | :--- |
| **Theorems 1–3 Safety** (`80K` tests, $M_Q=16256$)† | Unprotected `int8` | `viol_box=0, viol_ball=0` | `0` false negatives | Exact up to $D = 516$ ✅ |
| **LLM `D=64, B=1`** (Needle `#742193`, `14.70`) | FP32 `26.135 ms` / `XPv2` `0.316 ms` | **`0.025–0.035 ms`** (`11.6 µs` Ph.1†) | **`747×–1,029×`** (`12.4×` vs `v2`) | `#742193`, `cos=0.99999`, `1` ck (`0.0015%`) ✅ |
| **LLM `D=64, B=16` (`INT8`)** | Unbatched `1,506 ms` / Batched AVX2 `~40 ms`† | **`0.507 ms`** (`31,530 q/s`) | **`~75×–80×`** vs batched AVX2 | `16/16` hits, `cos=0.99998`, `16` ck ✅ |
| **LLM `D=64, B=16` (`INT4`)** | `512.0 MiB` FP32 | **`0.693 ms`** (`82.25 MiB`) | `6.23×` mem reduction | `16/16` hits, `cos=0.99460` ✅ |
| **LLM GQA `D=128, B=8`** | Unbatched `1,722 ms` / Batched `654.6 ms`† | **`5.203 ms`** (`0.916 ms` argmax†) | **`126×–714×`** | `8/8` hits, `cos=0.99998`, `ΔlnZ=0.0059` ✅ |
| **Tesla T4 (`D=64, B=1`)** (`__dp4a` 15-bit) | cuBLAS FP16 (`~4.0 ms`) | **`0.908 ms`** | **`4.4×`** vs cuBLAS FP16 | `1–43` chunks opened ✅ |
| **$\text{UB}_{\text{ball,L2}}$ ($\gamma=1$, `1M × 64D` torus)**† | FP64 brute-force | `743.7 ms` build; `8.51–19.6 ms` | `6.5%–8.2%` ck (`0.061%` tight) | `logZ_err <= 4.9e-6`, `D*_err <= 1.0e-8` ✅ |
| **Dinkelbach `ROCS` (`1M`, tight $\sigma=0.02$)** | Brute-force (`8.63 ms`† / `485 ms` `B=8`) | **`1.010 ms`**† (`2.367 ms` `B=8`) | `8.5×`†–`205.0×` (`1–2` iters) | Exact (`#5000`, `rocs=0.99846`) ✅ |
| **Dinkelbach `Twin-Selectivity` / `Sharpe`** | Brute-force `492.6 ms` (`B=8`) | `3.05 ms` (`B=1`†) / `6.30 ms` (`B=8`) | `78.2×` (`B=8`) | Exact (`100%` argmax match) ✅ |
| **`OMP` (`64×1M`, 8-sparse)** | Brute-force `249.89 ms` | **`22.105 ms`** (`37.33%` ck) | **`11.3×`** | `8/8` identical atoms ✅ |
| **Veronese 10D Ray Identity** (`10K` rays)† | Direct 3D line-point `dist^2` | `0.0` algebraic error† | `66.6×` (`1M` splats, `9.55%` ck) | `PSNR = 45.19 dB` ✅ |
| **QUBO `32Q` (`4.295 × 10^9` states)** | Exhaustive $2^{32}$ | `10.99 ms` (AVX2) / `41.8–112.8 ms`† | `0.0017%–0.091%` states eval | Exact $E_{\min}$ (biased & SK glass) ✅ |
| **$SU(4)$ $\mathbb{Z}_4$-Synth & Dinkelbach-T** | Unsorted Clifford+T (`1M × 32D`) | **`1.97 ms`** ($O_1$), `7.22 ms` (T-Opt) | `1.442%` ck ($\mathbb{Z}_4$ $O_1$) | `1.78e-15` $\mathbb{Z}_4$†; `4->1` T-gate; `1.000` MITM ✅ |

*(† Independently verified in our 8-core C/AVX2 test suite; batched `B=16` FP32 dot scan measured here is `18.54 ms`, i.e., `~35–45 ms` with full softmax.)*

### 6.2 Controlled Negative Results & Operational Envelope

1. **Flat-Attention / No-Needle Collapse:** Verified here at `N=256K, D=64`: without a salient logit peak, `clustered NO needle` ($\sigma=0.1$) opens **`95.66%`** of chunks (`1.00×`, zero speedup) and `i.i.d. flat` opens **`100.00%`**. Exact pruning requires peak-to-background separation exceeding $\|Q\|_2 R_p / \sqrt{D}$.
2. **Loose-Cluster Lifted-Norm Sensitivity:** Using the $\gamma=0$ lifted-norm coordinate $-\|K_t\|_2^2$ on loose clusters ($\sigma=0.08$) stretches $R_p$, degrading `XENO-ROCS` pruning from `0.0488%` to **`99.34%`** (`0.8×` vs. brute-force)—directly motivating Theorem 4's isometric $\text{UB}_{\text{ball,L2}}$ formulation.
3. **`D=128` SimHash+Gray Reordering (`XENO-SORT-D128`):** On `1M` i.i.d. Gaussian keys in $\mathbb{R}^{128}$, 20-bit Rademacher SimHash + Gray-code sorting reduces average page radius by only **`2.47%`** (`13.31 -> 12.98`), leaving `100%` of chunks open due to the $\sigma^2 \chi^2_{108}$ Euclidean tail of unconstrained dimensions.
4. **`D=128` Energy-Weighted Subspace Pruning (`TriStream-D128`):** Selecting the top `T0 = 32` dimensions by energy $e_d = q_d^2 \sum_t x_{td}^2$ captures **`67.61%`** of energy on dense Gaussian keys ($\sigma=0.1$), yet produces **`0`** argmax agreement with the full `128D` exact scan ($\Delta \ln Z = 4.055$, `cos_softmax_weights = 0.0031`).
5. **Low-Dimensional Singular $1/r$ Potentials:** On 3D Coulomb $1/r$ (`1M` particles, `14`-Gaussian expansion), `98.28%` of chunks open (`5.96–9.17 ms`), losing to direct vectorized `1/sqrt(r^2 + eps^2)` (`1.75–1.96 ms`, `0.2×–0.3×`).

---

## 7. Threats to Validity and Future Work

* **Real-World LLM KV Caches:** Production deployment requires evaluating `XPv4-D128` on extracted pre- and post-RoPE $(Q, K, V)$ tensors from real `Qwen2.5` / `Llama-3` GQA checkpoints across RULER and LongBench workloads (where attention sinks and temporal locality differ from synthetic Gaussians).
* **Cross-Family End-to-End Evaluation:** Consistent with *Plato's Key* (`41%` median 1-hop swap accuracy on base models) [5], cross-family adjoint retrieval should be benchmarked on downstream QA/reasoning tasks using aligned hidden-state memory banks.

---

## 8. Conclusion

XPv4 demonstrates that outward-rounded quantized dual bounds ($\text{UB}_{\text{box}} \cap \text{UB}_{\text{ball}}$) paired with an isometric Euclidean triangle bound ($\text{UB}_{\text{ball,L2}}$) eliminate hierarchical needle dilution, multi-agent orthogonal ball collapse, and lifted-norm radius distortion. On `1M`-vector workloads, the L3-resident single-barrier AVX2 kernel reaches `25–35 µs` (`B=1`) and `0.507 ms` (`B=16`) while supporting zero-rebuild Dinkelbach fractional optimization, `OMP`, 10D ray queries, `32Q` Meet-in-the-Middle QUBO, $\mathbb{Z}_4$-invariant $SU(4)$ synthesis, and query-side orthogonal adjoints—alongside five controlled negative experiments that sharply define its geometric boundaries.

---

## References

[1] Y. Ichikawa et al., "PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation," *arXiv:2512.20687*, 2025 (ACL 2026).  
[2] M. Dehghankar and A. Asudeh, "Sparse Attention as a Range Searching Problem: Towards an Inference-Efficient Index for KV Cache," *Advances in Neural Information Processing Systems (NeurIPS)*, *arXiv:2605.06763*, 2026.  
[3] W. Dinkelbach, "On Nonlinear Fractional Programming," *Management Science*, vol. 13, no. 7, pp. 492–498, 1967.  
[4] Y. C. Pati, R. Rezaiifar, and P. S. Krishnaprasad, "Orthogonal Matching Pursuit: Recursive Function Approximation with Applications to Wavelet Decomposition," *Asilomar Conference on Signals, Systems and Computers*, 1993.  
[5] V. Cheng, J. Liu, M. Yau, and C. Ré (Hazy Research), "Plato's Key," blog post, Stanford, 25 Nov. 2026, `hazyresearch.stanford.edu/blog/2026-11-25-platos-key`.  
[6] G. Green, "Plato's Key Checked: A Stanford Lab Lets One AI Use Another's Memory With a 1966 Formula," Novel Cognition, 27 Nov. 2026, `platoskey.novcog.us.com` (independent analysis; not affiliated with Hazy Research).  

---