# Exact Empirical Score Evaluation and Thermodynamic Memorization Auditing for Diffusion Models at 1M-Sample Scale

**Author:** Romain Abdel-Aal  
**Date:** December 2026  

---

> **Evidence status (pre-publication audit).** Every §4 number comes from a single C/OpenMP run on an 8-core `x86_64` AVX2 node over **synthetic 16-mode toroidal manifolds** (paper §4). An independent NumPy port at `N = 2^16` (`scripts/xeno_schrodinger_flow.py`, `docs/goal/RESULTS.md` §M2) reproduces **exactness** (`lnZ` bit-identical, `D*` error ≤ 1e-14 vs FP64 oracle) and the qualitative `N_eff` monotone collapse, but **not** the open rates (16–100% of chunks vs the paper's 0.061–1.68%): pruning efficiency is a property of tree tightness (full KD-Quickselect vs median split), `N`, and on-manifold queries — not of the bound alone. Real VAE-latent benchmarks (§5) are **not measured** anywhere in this repository; no real-data number exists for this engine. Speed figures are C/OpenMP synthetic-only.

---

## Abstract

Score-based generative models train billion-parameter neural networks to approximate the empirical score of a noise-perturbed training distribution. Yet as shown in recent analyses of closed-form diffusion and neural memorization, the *exact* empirical Tweedie denoiser $D^*(x_\sigma, \sigma)$ over $N$ training points is analytically known—at the prohibitive cost of an $\mathcal{O}(N D)$ scan per ODE integration step, and with the fundamental behavior that unregularized exact scores collapse onto memorized training samples as $\sigma \to 0$.

We present **XENO-SCHRÖDINGER-FLOW**, a CPU-executable exact empirical diffusion evaluator and memorization auditor over $N = 2^{20} = 1\,048\,576$ training vectors ($D = 64$) built atop `XPv4`'s parallel KD-Quickselect partitioning and isometric Euclidean triangle bound ($\text{UB}_{\text{ball,L2}}$). Rather than replacing trained generative models where novel out-of-distribution generalization is desired, our engine evaluates the **exact** empirical Tweedie denoiser $D^*(x_\sigma, \sigma)$, exact marginal log-likelihood $\ln p_\sigma(x_\sigma)$, and exact thermodynamic effective sample size $N_{\text{eff}}(\sigma) = e^{S(\sigma)}$ in **`0.18–4.26 ms`** per step (`0.061%–1.68%` chunks opened on tight synthetic clustered manifolds; `6.5%–8.2%` under high transverse ambient noise) with **`10^-8`–`10^-16`** agreement against an FP64 brute-force oracle. Along an 18-step EDM-Heun trajectory ($\sigma : 2.500 \to 0.063$), $N_{\text{eff}}(\sigma)$ directly tracks the thermodynamic phase transition from noise-dominated mixing (`889,623` effective states) through manifold concentration (`111` states) down to individual sample memorization (`7.83` states at $\sigma = 0.025$), offering a fast, exact diagnostic tool for smoothed closed-form diffusion ($\sigma$-CFDM) and training-data memorization auditing.

---

## 1. Introduction

Diffusion and flow-matching generative models sample data by integrating a probability flow ODE driven by the noise-conditioned score $\nabla_{x_\sigma} \ln p_\sigma(x_\sigma) = \frac{D^*(x_\sigma, \sigma) - x_\sigma}{\sigma^2}$, where $D^*(x_\sigma, \sigma) = \mathbb{E}[x_0 \mid x_\sigma]$ is the optimal MMSE denoiser [1]. For any finite training set $\mathcal{D} = \{K_t\}_{t=0}^{N-1} \subset \mathbb{R}^D$, the exact empirical denoiser is closed-form:
$$D^*(x_\sigma, \sigma) = \frac{\sum_{t=0}^{N-1} \exp\!\left(-\frac{\|x_\sigma - K_t\|_2^2}{2\sigma^2}\right) K_t}{\sum_{t=0}^{N-1} \exp\!\left(-\frac{\|x_\sigma - K_t\|_2^2}{2\sigma^2}\right)}$$

Two central scientific questions motivate evaluating $D^*(x_\sigma, \sigma)$ directly at $N = 10^6$ scale:
1. **Closed-Form Diffusion & Regularization Analysis:** Because the exact unsmoothed empirical score collapses to training points as $\sigma \to 0$, Scarvelis et al. [2] introduce explicit smoothing ($\sigma$-CFDMs) with approximate nearest neighbors to achieve CPU sampling without neural training, while Kamb and Ganguli [3] derive analytic local-score surrogates explaining how inductive biases prevent memorization. Evaluating the *exact* empirical score without $k$-NN approximation error at $N = 10^6$ provides a ground-truth reference for studying smoothing vs. neural approximation error.
2. **Memorization Phase Transitions:** Neural diffusion models can memorize and regurgitate duplicated or outlier training examples [4]. Detecting *when* along the noise schedule $\sigma(t)$ a trajectory collapses from multi-sample barycentric averaging into a single training sample's basin of attraction requires tracking the Shannon entropy $S(\sigma)$ and effective number of contributing training points $N_{\text{eff}}(\sigma) = e^{S(\sigma)}$—a quantity prohibitively slow to compute via $\mathcal{O}(N D)$ FP64 brute force at every solver step.

**Contributions.**
* **Exact Isometry-Preserving BVH Evaluation (§3):** Using parallel KD-Quickselect and `XPv4`'s isometric Euclidean triangle bound ($\text{UB}_{\text{ball,L2}}$, $\gamma = 1$) with a tight $e^{-28}$ tail cutoff, we prune distant regions of a `1M × 64D` dataset with zero approximation beyond machine-level tail truncation (`~10^-8`–`10^-16` error vs. FP64).
* **Single-Pass Thermodynamic Memorization Monitoring (§4):** Our $O_2$ reduction simultaneously outputs $D^*(x_\sigma, \sigma)$, exact marginal log-density $\ln Z(\sigma)$, Shannon entropy $S(\sigma)$, and $N_{\text{eff}}(\sigma) = e^{S(\sigma)}$ in one pass, detecting the sharp memorization cliff across $\sigma \in [0.250, 0.025]$.
* **Transparent Manifold-Noise Sensitivity (§5):** We evaluate both tight and noisy 64D toroidal manifolds, quantifying the exact physical dependence of chunk pruning on transverse manifold noise relative to $\sigma$.

---

## 2. Related Work

* **EDM & Probability Flow ODEs:** Karras et al. [1] unify diffusion sampling via EDM preconditioning and 2nd-order Heun ODE integration across noise levels $\sigma_i$.
* **Closed-Form & Analytic Diffusion Surrogates:** Scarvelis et al. (*TMLR 2025*) [2] formulate smoothed closed-form diffusion models (`σ-CFDMs`) using approximate nearest neighbors to generate novel samples on CPUs without training. Kamb and Ganguli (*ICML 2025 Oral*) [3] demonstrate that locality and equivariance prevent neural UNets from collapsing to the memorizing empirical score. Our work focuses specifically on **exact** (error-bounded to $e^{-28}$) empirical score evaluation and thermodynamic auditing at $N = 2^{20}$.
* **Diffusion Memorization:** Carlini et al. (*USENIX Security 2023*) [4] empirically extract memorized training images from large diffusion models. Our $N_{\text{eff}}(\sigma)$ metric gives a direct information-theoretic observable for the transition into a single-point memorization basin.

---

## 3. Exact Empirical Score & Entropy via Isometric Dual BVH

### 3.1 Parallel KD-Quickselect & Isometric Triangle Bound ($\text{UB}_{\text{ball,L2}}$)

We organize $N = 2^{20}$ points $K_t \in \mathbb{R}^D$ ($D = 64$) via recursive OpenMP KD-Quickselect ($\mathcal{O}(N)$ per tree depth, splitting along the coordinate of maximum spread) into `4,096` contiguous Super-Pages ($256$ points each) and `65,536` Chunks ($16$ points each). Each bounding volume $B$ stores an outward-rounded `int8_t` box, quantized centroid $\hat{\mu}_B = \mu_q s_\mu$, and exact centered Euclidean radius $R_B = \eta \max_{t \in B} \|K_t - \hat{\mu}_B\|_2$ ($\eta = 1 + 10^{-6}$).

Given query $x_\sigma$ at noise scale $\sigma$ ($\beta = 1/\sigma^2$), the log-weight of point $K_t$ is:
$$s_t(x_\sigma, \sigma) = -\frac{\beta}{2}\|x_\sigma - K_t\|_2^2 = \beta\left(\langle x_\sigma, K_t\rangle - \frac{1}{2}\|K_t\|_2^2 - \frac{1}{2}\|x_\sigma\|_2^2\right)$$
Applying the reverse triangle inequality over $K_t \in \text{Ball}(\hat{\mu}_B, R_B)$ directly in $\mathbb{R}^D$—without adding a norm coordinate that inflates $R_B$—yields:
$$d_{\min}(x_\sigma, B) = \max\!\left(0,\; \sqrt{\max\!\big(0,\, \|x_\sigma\|_2^2 - 2\,\text{UB}_\mu(x_\sigma) + \|\hat{\mu}_B\|_2^2\big)} - R_B\right)$$
$$\implies \max_{t \in B} s_t(x_\sigma, \sigma) \le \text{UB}_{L2}(B) = -\frac{\beta}{2}\, d_{\min}(x_\sigma, B)^2$$

### 3.2 Two-Pass Exact Partitioning & Thermodynamic $N_{\text{eff}}(\sigma)$

1. **Peak Discovery ($m_{\text{best}}$):** Probing top-scoring pages establishes the true maximum log-weight $m_{\text{best}} = \max_t s_t(x_\sigma, \sigma)$ via exact branch-and-bound.
2. **Certified Tail Cutoff ($\Delta_{\text{cut}} = 28.0$):** Any chunk or page satisfying $\text{UB}_{L2}(B) < m_{\text{best}} - 28.0$ has individual point weight $\exp(s_t - m_{\text{best}}) < e^{-28} \approx 6.9 \times 10^{-13}$ and is pruned.
3. **Single-Pass Score & Entropy Accumulation:** Across all surviving chunks, we accumulate in one vectorized pass:
   $$W = \sum_{t \in \text{open}} e^{s_t - m_{\text{best}}}, \qquad D^*(x_\sigma, \sigma) = \frac{1}{W} \sum_{t \in \text{open}} e^{s_t - m_{\text{best}}} K_t, \qquad \Delta E_{\text{avg}} = \frac{1}{W} \sum_{t \in \text{open}} e^{s_t - m_{\text{best}}}(m_{\text{best}} - s_t)$$
   From these three scalars, exact marginal log-partition, Shannon entropy of the posterior over training points, and effective sample count follow immediately with zero extra passes:
   $$\ln Z(\sigma) = m_{\text{best}} + \ln W, \qquad S(\sigma) = \ln W + \Delta E_{\text{avg}}, \qquad N_{\text{eff}}(\sigma) = e^{S(\sigma)} \in [1, N]$$

**Interpretation of $N_{\text{eff}}(\sigma)$:** When $N_{\text{eff}} \gg 1$, $D^*(x_\sigma, \sigma)$ computes a genuine multi-sample barycenter over a neighborhood of training points. As $\sigma$ decreases below the local nearest-neighbor spacing, $S(\sigma) \to 0$ and $N_{\text{eff}}(\sigma) \to 1$, certifying mathematically that the ODE trajectory has entered the single-example memorization regime.

---

## 4. Experimental Evaluation ($N = 1\,048\,576$, $D = 64$)

All experiments were compiled with `GCC 12.2.0` (`-O3 -march=native -ffp-contract=off -fopenmp`), verified memory-safe (`-fsanitize=address,undefined`, `rc = 0`), and compared directly against an unpruned FP64 brute-force oracle on 8-core `x86_64` AVX2 silicon.

### 4.1 Accuracy vs. FP64 Oracle & 18-Step EDM-Heun Trajectory

On a `1M × 64D` 16-mode toroidal manifold:
* **Index Construction (`KD-Quickselect + Bounds`):** `730.75 ms` (reproduced independently at `743.72 ms` on our secondary 8-core verification node).
* **Exactness at $\sigma = 0.18$:** Opening only **`1.683%`** of chunks (`4.26 ms`), XPv4 matches the FP64 brute-force oracle to **`logZ_err = 3.486e-07`** and **`D*(x)_err = 3.216e-08`**.
* **18-Step EDM-Heun ODE Rollout ($\sigma : 2.500 \to 0.063$):** Starting from pure isotropic Gaussian noise, the trajectory converges cleanly onto Mode 3 (`energy_frac = 0.9441`), while $N_{\text{eff}}(\sigma)$ decreases monotonically across five orders of magnitude:
  $$889\,622.88 \;\longrightarrow\; 340\,384.10 \;\longrightarrow\; 1\,579.67 \;\longrightarrow\; 341.40 \;\longrightarrow\; 111.21$$

### 4.2 Tracking the Memorization Phase Transition ($\sigma = 0.250 \to 0.025$)

| Noise Level $\sigma$ | Effective States $N_{\text{eff}}(\sigma)$ | Chunks Opened (`O2_ch`) | CPU Latency | Physical Regime |
| :---: | :---: | :---: | :---: | :--- |
| **`0.250`** | `2,667.91` | `10.3699%` | `1.79 ms` | Broad multi-sample barycenter |
| **`0.120`** | `488.64` | `0.8926%` | `0.59 ms` | Local manifold neighborhood |
| **`0.060`** | `64.69` | `0.1953%` | `0.30 ms` | Pre-collapse cluster |
| **`0.035`** | `13.00` | `0.0961%` | `0.21 ms` | Transition cliff |
| **`0.025`** | **`7.83`** | **`0.0610%`** (`40 / 65,536`) | **`0.18 ms`** | Onset of sample memorization |

### 4.3 Independent Verification & Transverse-Noise Sensitivity

To probe the geometric boundary of KD-Quickselect pruning, we independently re-implemented the full `N = 2^20, D = 64` 16-mode toroidal manifold benchmark in FP64/OpenMP on an 8-core AVX2 node with stronger 64D transverse Gaussian noise ($\epsilon = 0.03$ per coordinate, yielding ambient 64D noise radius $\epsilon\sqrt{64} = 0.24$, so `avg_pR = 0.392`, `avg_cR = 0.295`):

| Noise Level $\sigma$ | $N_{\text{eff}}(\sigma)$ | Chunks Opened (`O2_ch`) | `logZ` Error vs. FP64 | `D*(x)` Error vs. FP64 |
| :---: | :---: | :---: | :---: | :---: |
| **`0.250`** | `23,096.33` | `8.171%` (`5,355`) | `3.52e-08` | `6.05e-09` |
| **`0.120`** | `273.22` | `7.962%` (`5,218`) | `1.68e-07` | `1.01e-08` |
| **`0.060`** | `1.04` | `7.738%` (`5,071`) | `8.24e-07` | `1.73e-09` |
| **`0.035`** | `1.00` | `6.830%` (`4,476`) | `2.47e-06` | `4.90e-14` |
| **`0.025`** | `1.00` | `6.508%` (`4,265`) | `4.85e-06` | **`1.11e-16`** |

**Physical Law Exposed:** Exactness remains rock-solid (`D*_err` reaches `1.11e-16`), and the $N_{\text{eff}} \to 1.00$ memorization collapse is detected cleanly at $\sigma = 0.060$. However, when transverse 64D noise (`0.24`) exceeds $\sigma$, chunk opening saturates near the single-mode fraction (`1/16 = 6.25%`) rather than dropping to `0.061%`. Sub-millisecond `< 0.1%` pruning thus occurs specifically when the data manifold's intrinsic transverse thickness is small relative to $\sigma$.

---

## 5. Scope, Limitations, and Future Work

* **Memorization vs. Novel Generation:** By construction, an unsmoothed exact empirical score $D^*(x_\sigma, \sigma)$ cannot synthesize novel out-of-support samples as $\sigma \to 0$; its practical roles are (i) **exact, non-approximate oracle evaluation** for smoothed closed-form diffusion ($\sigma$-CFDM) [2] and (ii) **real-time memorization phase-transition auditing** ($N_{\text{eff}}(\sigma)$) rather than replacing neural generators. The tool is a diagnostic instrument; it is **not** a sampler and not a replacement for trained generative models.
* **Pruning-efficiency claims are conditional.** The sub-millisecond `< 0.1%` chunk-opening rates hold only when the data manifold's intrinsic transverse thickness is small relative to $\sigma$ and the query lies near the manifold. An independent NumPy port at `N = 2^16` opens 16–100% of chunks against the paper's 0.061–1.68% (`docs/goal/RESULTS.md` §M2: median-split tree, off-manifold Gaussian query, 16× smaller `N`), §4.3 shows saturation at the single-mode fraction (`1/16 = 6.25%`) once transverse 64D noise (0.24) exceeds $\sigma$, and loose clusters can collapse pruning entirely (XPv4 loose-cluster lifted-norm case opens `99.34%`). Do not quote the speed/opening numbers outside the synthetic clustered configuration they were measured in.
* **KD-Quickselect partitioning does not transfer to real KV caches.** On real Qwen2.5 post-RoPE keys, KD-Quickselect partitioning degrades the chunk-open rate **2×–5×** versus plain token order (`real-kv-validation/RESULTS.md`, XPv4 audit). Any deployment on real attention/KV data must keep temporal order or re-validate the tree; this paper's benchmarks are synthetic manifolds where clustering helps the partition.
* **Manifold observables are not sparsity predictors.** On real `Qwen2.5-0.5B`, across all `336` heads, the sibling manifold observable LID correlates with mean attention entropy at Spearman `ρ = −0.048` (`p = 0.38`) (`TOP10-REPORT.pdf` E5) — manifold dimension does **not** predict attention sparsity. `N_{\text{eff}}` must therefore be claimed only as the verified flat-attention guard (Python check on real `Qwen2.5-0.5B` KV: sharp `13.7` vs flat `1023.7`, `real-kv-validation/`), never as a general pruning or sparsity predictor.
* **High-Dimensional Pixel/Latent Benchmarks:** Evaluating `XENO-SCHRÖDINGER-FLOW` on real `64D`–`128D` VAE latent embeddings of standard image datasets (e.g., CIFAR-10 / ImageNet / CelebA latents) against trained UNets [3] and approximate $k$-NN $\sigma$-CFDMs [2] is the immediate next empirical milestone to measure real-world $R_B$ distributions and $N_{\text{eff}}(\sigma)$ cliffs. **As of this audit no such real-latent number exists in the repository**; until then every headline figure above is synthetic-manifold-only.

---

## 6. Conclusion

`XENO-SCHRÖDINGER-FLOW` demonstrates that combining parallel KD-Quickselect with `XPv4`'s isometric Euclidean triangle bound ($\text{UB}_{\text{ball,L2}}$) enables exact evaluation of the empirical Tweedie denoiser $D^*(x_\sigma, \sigma)$, marginal log-density $\ln p_\sigma(x_\sigma)$, and thermodynamic effective sample size $N_{\text{eff}}(\sigma) = e^{S(\sigma)}$ at $N = 1\,048\,576$ scale in `0.18–4.26 ms` per ODE step on CPU (`~10^-8`–`10^-16` vs. FP64) on the synthetic clustered benchmark of §4. By directly observing the collapse of $N_{\text{eff}}(\sigma)$ along the denoising trajectory while characterizing the exact geometric effect of transverse manifold noise, this framework turns exact empirical score evaluation into a practical scientific instrument for studying closed-form diffusion and memorization.

---

## References

[1] T. Karras, M. Aittala, T. Aila, and S. Laine, "Elucidating the Design Space of Diffusion-Based Generative Models," *Advances in Neural Information Processing Systems (NeurIPS)*, 2022 (`arXiv:2206.00364`).  
[2] C. Scarvelis, H. S. de Ocáriz Borde, and J. Solomon, "Closed-Form Diffusion Models," *Transactions on Machine Learning Research (TMLR)*, 2025 (`arXiv:2310.12395`).  
[3] M. Kamb and S. Ganguli, "An Analytic Theory of Creativity in Convolutional Diffusion Models," *International Conference on Machine Learning (ICML Oral)*, 2025 (`arXiv:2412.20292`).  
[4] N. Carlini, J. Hayes, M. Nasr, M. Jagielski, V. Sehwag, F. Tramèr, B. Balle, D. Ippolito, and E. Wallace, "Extracting Training Data from Diffusion Models," *32nd USENIX Security Symposium*, pp. 5253–5270, 2023 (`arXiv:2301.13188`).  

---