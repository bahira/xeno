# Audit Exhaustif des Papers XENO-2765 — Joyaux Mathématiques, Preuves Empiriques & Feuille de Route `v0.9`

**Date :** 2026-12-09 · **Commit de référence :** `b17a94f` (`v0.8`, 17/17 CTest verts sur Linux GCC/Clang, Windows MinGW64, PyTorch CPU)  
**Contrat d'honnêteté empirique :** chaque formule et métrique ci-dessous sépare strictement *(a)* le **vérifié bit-exact sur poids/données réels**, *(b)* le **prouvé sur banc synthétique contrôlé**, et *(c)* le **réfuté / régime étroit**.

---

## 1. Diagnostic de départ : nos 4 goulots mesurés en `v0.8` (`b17a94f`)

Avant de choisir quels joyaux mathématiques extraire des papers, voici les **4 plafonds concrets** mesurés sur la stack unifiée [`core/bf16/xeno_bf16_v3.c`](../../core/bf16/xeno_bf16_v3.c) + [`integrations/llama.cpp/xeno_ggml_hook.c`](../../integrations/llama.cpp/xeno_ggml_hook.c) + [`bindings/python/xenocodec`](../../bindings/python/xenocodec/__init__.py) :

| Axe | Mesure actuelle (`v0.8` sur `Qwen2.5-0.5B` réel) | Plafond théorique / déjà prouvé dans les papers | Écart à combler |
|---|---|---|---|
| **1. `llama.cpp` `tg128` (`batch=1`)** | `5.27 ± 0.59` vs `12.86 t/s` stock (**`0.41×`**) | Decode→FMA **fusionné en registres** (`v7` = `0.64–0.71×` sur 2T, `1.05–1.33×` sur 8T+ DRAM-bound) | `xeno_v3_linear_fwd_rows` (`L1062–1082`) fait 2 passes via `stack_buf[8192]` + 1 branche/32 éléments |
| **2. Ratio BF16 lossless (`core/bf16/`)** | **`75.60%`** (`--flat256`) / **`75.75%`** (`llama.cpp` row-aligned) via Mode `0x06` | **`71.94–72.79%`** (`Top7-3Bit` AVX2) · **`66.29–66.65%`** (`v6` zero-aware tANS, limite Shannon `65.55%`) | `core/bf16/` n'a ni Mode `0x07` (`Top7-3Bit`), ni palier stockage `v6` tANS |
| **3. Débit Unpack hors-L3 & AVX-512** | `5.77–6.06 GB/s` (2T, `_mm256_storeu_si256` cachée) · `XENO_ISA_AVX512` sans corps dédié | **`1.58×` (2T) / `1.72×` (8C)** via bypass RFO `vmovntdq` · AVX-512 16×16 déjà codé dans [`xeno_spear_core.c`](../../xeno_spear_core.c) | Traffic RFO `(2+α)N` au lieu de `(1+α)N` + kernel AVX-512 non unifié dans `core/bf16/` |
| **4. Pruning KV exact & déterminisme** | `XENO-LoopKV` = pages + XOR-delta seulement ; pas de filtre dynamique ni d'audit `1T == 8T` | `UB_ball,L2` + `1-Spike Peel` + `4.5S+A+R` (`+2.77 pts` vs H2O réel) + `C_V/N_eff` + `libxeno_bucket`/Freivalds $\mathbb{F}_{2^{61}-1}$ | Dispersé dans `papers/`, `monographie.html` et `usecases/` |

---

## 2. Corpus intégral audité

1. [`monographie.html`](../../monographie.html) — Monographie des **10 Joyaux Mathématiques Élite** (`Joyaux I–X`) et 4 Grands Combos.
2. [`papers/XENOTRUEPAPER.md`](../../papers/XENOTRUEPAPER.md) — Algèbre de buckets bit-exacte, tANS 11-bit 5-lanes GPR, `Top7-3Bit`, `vmovntdq`, $\phi_{32}$ UB-safe, RoPE $SO(2)$, auto-réparation NaN-safe.
3. [`papers/XPv4.md`](../../papers/XPv4.md) — Dual AABB $\cap$ Ball pruning, borne isométrique $L_2$, lifting paramétrique de Dinkelbach et 5 extensions algébriques (`ROCS`, `OMP`, `Veronese-Plücker`, `QUBO 32Q`, `$SU(4)/\mathbb{Z}_4$`, `Adjoint Plato's Key`).
4. [`papers/XENO_PAPER_CODEX_v2.md`](../../papers/XENO_PAPER_CODEX_v2.md), [`papers/XENO_PAPER_CODEX_v3.md`](../../papers/XENO_PAPER_CODEX_v3.md) & [`papers/XENO_T4_RERUN_2026-12-04.md`](../../papers/XENO_T4_RERUN_2026-12-04.md) — Monographie CPU v2, addendum CUDA/T4 v3 (`Top7-3Bit` v2.1 `lut64`, `__dp4a`, WMMA roofline, `Q6/Q8`, CUDAGraph), et contre-expertise T4.
5. [`papers/XENO-MPPI.md`](../../papers/XENO-MPPI.md) & [`papers/XENO-SCHRÖDINGER-FLOW.md`](../../papers/XENO-SCHRÖDINGER-FLOW.md) — Contrôle Path-Integral 1M rollouts et score empirique exact de Tweedie / thermodynamique de mémorisation.
6. [`papers/XENO_SPEAR_v6.md`](../../papers/XENO_SPEAR_v6.md), [`docs/XENO_CERTIFIED.md`](../XENO_CERTIFIED.md), [`SPEAR-FAST-SLOTS.md`](../../SPEAR-FAST-SLOTS.md), [`TOP10.md`](../../TOP10.md), [`docs/XENO_PAPERS_GAP_ANALYSIS.md`](../XENO_PAPERS_GAP_ANALYSIS.md).
7. Journaux de vérification/falsification empirique : [`real-kv-validation/RESULTS.md`](../../real-kv-validation/RESULTS.md), [`benchmarks/RESULTS_WHT.md`](../../benchmarks/RESULTS_WHT.md), [`benchmarks/RESULTS_RANS_VALIDATION.md`](../../benchmarks/RESULTS_RANS_VALIDATION.md), [`benchmarks/RESULTS_DINKELBACH.md`](../../benchmarks/RESULTS_DINKELBACH.md), [`benchmarks/RESULTS_SPEAR_KERNELS.md`](../../benchmarks/RESULTS_SPEAR_KERNELS.md), [`benchmarks/RESULTS_SAFETENSORS_ROBUSTNESS.md`](../../benchmarks/RESULTS_SAFETENSORS_ROBUSTNESS.md), [`usecases/xeno_spear/verify_spear.py`](../../usecases/xeno_spear/verify_spear.py).

---

## 3. Tier 1 — Les 6 Joyaux Mathématiques à Fort ROI (Priorité `v0.9`)

Ce sont les **seules** techniques des papers ayant un **gain mathématique vérifié, bit-exact (ou à borne certifiée)** et un impact direct sur notre stack active (`core/bf16/`, `integrations/llama.cpp/`, `xenocodec`).

### Joyau #1 — Decode→FMA fusionné en registres + Bypass RFO `vmovntdq` + `Top7-3Bit` 4-Ops AVX2 (Mode `0x07`)

* **Sources :** [`XENOTRUEPAPER.md`](../../papers/XENOTRUEPAPER.md) (§4.2–4.3), [`XENO_PAPER_CODEX_v2.md`](../../papers/XENO_PAPER_CODEX_v2.md) (Ch. IV), [`usecases/part3/xeno_top7_3bit.c`](../../usecases/part3/xeno_top7_3bit.c), [`real-kv-validation/RESULTS.md`](../../real-kv-validation/RESULTS.md).
* **Mathématiques clés :**
  1. **Unpack 3-bit sans `vpsrlvd` (4 instructions AVX2) :** 8 codes 3-bit (Top-7 exposants couvrant `97.3–97.9%` des poids BF16 réels + code escape `7`) sont empaquetés dans 24 bits aux décalages $s_j = (3j)\bmod 8 \in \{0,3,6,1,4,7,2,5\}$ :
     - `vpshufb` extrait les fenêtres de 2 octets chevauchantes dans 8 voies `uint16_t` ;
     - `vpmullw` multiplie par $2^{7-s_j} \in \{128,16,2,64,8,1,32,4\}$ (sans overflow sur les bits $0..9$) ;
     - `vpsrlw 7` puis **`vpand 0x07` obligatoire** (nettoie les bits voisins $3..8$ avant la LUT).
  2. **Invariant critique de masquage d'escape (`code == 7` / `15`) :** mettre `lut[escape] = 0` ne suffit pas car $(S+M) \neq 0$ crée un sous-normal non nul (`max|dy| = 0.597`). Il faut masquer les voies échappées (`_mm_cmpeq_epi16` + `vandnps`) avant le patch CSR (ou patcher directement l'exposant en registre quand `n_esc == 0` est testé **hors boucle** par bloc de 256!).
  3. **Équation du trafic DRAM RFO :**
     $$\text{Traffic}_{\text{cached}} = (2+\alpha)N, \qquad \text{Traffic}_{\text{vmovntdq}} = (1+\alpha)N, \qquad \text{Traffic}_{\text{fused GEMV}} = \alpha N$$
     Passer `xeno_v3_unpack_bf16` en stores non-temporels `_mm256_stream_si256` dès que la matrice dépasse L3 élimine le *Read-For-Ownership* (gain mesuré indépendamment sur poids réels : **`1.58×` médian sur 2C, `1.72×` sur 8C**).
* **Impact drastique attendu sur `v0.8` :**
  - **Enlever le tampon intermédiaire `w_buf`** dans `xeno_v3_linear_fwd_rows(batch == 1)` (`L1062–1082`) + boucle fast-path `if (n_esc == 0)` (97–99% des blocs Mode `0x06`) : fait passer `llama.cpp` `tg128` de **`0.41×` (`5.27 t/s`) → ~`0.65–0.85×`** sur 2 cœurs et **`>1.05×`** sur 8+ cœurs saturés DRAM (plafond roofline honnête : $1/0.72 = 1.39\times$ moins ALU).
  - **Mode `0x07` (`Top7-3Bit`)** dans `plan_block_v3` : abaisse le stockage RAM lossless de **`75.75% → ~72.0–72.8%`** (`memcmp == 0`, −35 MiB supplémentaires sur `Qwen2.5-0.5B`, −2.5 GiB sur `Qwen4-35B`).
  - **`vmovntdq`** dans `xeno_v3_unpack_bf16` : accélère immédiatement le décompactage hors-L3 de **`+50% à +60%`** (`~5.8 → ~9 GB/s` sur 2T).

---

### Joyau #2 — `XENO-CPU v6` : tANS 11-bit Zero-Gap 5-Lanes 100% GPR **Zero-Aware** (Palier Stockage `66.3%`)

* **Sources :** [`XENOTRUEPAPER.md`](../../papers/XENOTRUEPAPER.md) (§4.1), [`XENO_PAPER_CODEX_v2.md`](../../papers/XENO_PAPER_CODEX_v2.md) (Ch. I), [`real-kv-validation/RESULTS.md`](../../real-kv-validation/RESULTS.md), [`benchmarks/RESULTS_SAFETENSORS_ROBUSTNESS.md`](../../benchmarks/RESULTS_SAFETENSORS_ROBUSTNESS.md).
* **Mathématiques clés :**
  - Séparation de plans BF16 : $P_{\text{exp}}[i] = (w_i \gg 7)\,\&\,0\text{xFF}$, $P_{\text{sm}}[i] = ((w_i \gg 8)\,\&\,0\text{x80}) \mid (w_i\,\&\,0\text{x7F})$. Sur `Qwen2.5-0.5B` réel, la borne de Shannon $R_{\min} = \frac{H(E) + H(S+M\mid E)}{16}$ vaut **`65.55%`**.
  - **Théorème du Single 64-Bit Load Bound :** avec $\text{TLOG} = 11$ ($L = 2048$ états, pas $\Delta = 1283$ premier avec $2048$, LUT L1 de exactement `8,192 B`) et alignement zero-gap ($b_{\text{pos}} = (8-k)\,\&\,7 \le 7$) :
    $$b_{\text{pos}} + \sum_{w=0}^{4} n_{b,w} \le 7 + 5 \times 11 = 62 < 64$$
    Prouve que **5 voies** est l'optimum mathématique exact tenant dans une seule lecture `uint64_t` + `_bzhi_u64` sans aucun branchement de recharge ni registre SIMD/FPU.
  - **Découverte empirique `zero-aware` (`real-kv-validation/RESULTS.md`) :** ne pas réserver $F_s \ge 1$ pour les symboles absents fait passer le plan exposant réel de `34.49% → 32.21%` (**`67.53% → 66.39%` total**, soit **+1.14 pt gratuit** à seulement `0.84 pt` de Shannon!).
* **Impact drastique attendu sur `v0.8` :**
  - Unifier ce palier **`XENO_PACK_STORAGE` (tANS-11 zero-aware sur $P_{\text{exp}}$ + $P_{\text{sm}}$ brut + option `BiDir-CRC16` 93.8% de récupération d'erreur)** directement dans `core/bf16/` et la wheel PyPI `xenocodec` :
    - **Palier Compute/RAM (`Mode 0x06/0x07`) :** `72.0–75.6%`, accès aléatoire par ligne, `9–24 GB/s` AVX2.
    - **Palier Archive/HF/Disque (`v6 zero-aware tANS`) :** **`66.3–66.6%`** (`10.6 bpw`, bat `lzma -9` `70.34%` à **`186×–340×`** la vitesse d'encodage, `0.7–6.8 GiB/s` au décodage), économisant **`−90 MiB`** sur `Qwen2.5-0.5B` et **`−7+ GiB`** sur `Qwen4-35B` par rapport au mode `0x06`.

---

### Joyau #3 — Enveloppe `exp(x)` Pareto Asymétrique Dual-Slot + `ln Z` Cumulant-2 (`monographie.html` Joyau IV)

* **Sources :** [`monographie.html`](../../monographie.html) (`L1426–1469`, `L1833–1910`).
* **Mathématiques clés :**
  - **Fast-Slot Safe Upper Envelope (6 ALU, 0 violation sur $[-28, 0]$, 0 explosion OOD) :**
    $$\hat{e}_{\text{fast}}(x) = (1 - 0.24103\,x + 0.04144\,x^2)^{-4} \ge e^x \quad \forall x \in [-28, 0] \qquad (\text{MSE} = 1.333\times 10^{-6})$$
  - **Precise-Slot Rational (9 ALU, strictement monotone $\to 0$ quand $x \to -\infty$) :**
    $$\hat{e}_{\text{prec}}(x) = \left(1 + t + \frac{t^2}{2} + \frac{t^3}{6}\right)^{-8}, \quad t = -\frac{x}{8} \qquad (\text{MSE} = 8.182\times 10^{-9},\; \max|\text{err}| = 2.628\times 10^{-4})$$
    Avantage majeur sur un polynôme classique : **zéro branchement de range-reduction, zéro overflow/underflow** sur les grands logits négatifs (masques causaux `-1e9`, Softmax, Sinkhorn!).
  - **Encadrement certifié + Estimateur Cumulant-2 pour les pages non ouvertes :**
    $$256\,e^{\bar{s}_p} \le Z_p \le 256\,e^{\text{UB}_p}, \qquad \hat{Z}_p = 256\,\exp\!\left(\bar{s}_p + \frac{1}{2}\sigma_{s,p}^2\right)$$
    Erreur de partition divisée par **`474.9×`** vs Jensen (`5.859e-2 → 1.234e-4` sur testbed). *(Caveat honnête : seul `[LB_Z, UB_Z]` est garanti sur pages bimodales.)*
* **Impact drastique attendu sur `v0.8` :**
  - Option ultra-rapide / branchless dans `spear_softmax_avx2` et `spear_mhc_sinkhorn_4x4_avx2` (et dans le codegen `xenocc/`), plus estimation de queue quasi-exacte pour le pruning de pages `XENO-LoopKV` / `Dinkelbach`.

---

### Joyau #4 — Unification AVX-512 16×16 (`xeno_spear_core.c`) dans `core/bf16/xeno_bf16_v3.c`

* **Sources :** [`xeno_spear_core.c`](../../xeno_spear_core.c) (`L572–1335`, fusionné par PR `#35`), [`core/bf16/xeno_bf16_v3.h`](../../core/bf16/xeno_bf16_v3.h) (`L97–115`).
* **Constat :** `xeno_detect_isa()` dans `core/bf16/xeno_bf16_v3.h` expose déjà `XENO_ISA_AVX512`, mais **`core/bf16/xeno_bf16_v3.c` n'a aucun noyau AVX-512**, alors que `xeno_spear_core.c` (à la racine, non lié à `xenocodec` ni à `llama.cpp`) contient déjà :
  - une transposition 16×16 `float` en registres (`xeno_transpose16`),
  - un forward 16 lignes × 4 batchs, un backward `dX` 16×8 et un `dW` 8×32 avec pool TLS et boucle hybride `cols > rows`.
* **Impact drastique attendu :** Sur Xeon / Ryzen Zen 4–5 / Colab Xeon AVX-512, porter ce micro-noyau dans `core/bf16/xeno_bf16_v3.c` derrière `#ifdef __AVX512F__` (+ dispatch CPUID runtime) double la largeur SIMD (`16` vs `8` FP32/cycle) et le fichier de registres (`32` vs `16` ZMM — éliminant le spill observé en 2-row AVX2!) pour `llama.cpp` et PyTorch.

---

### Joyau #5 — `XPv4` Isométrique $L_2$ + `1-Spike Peel` + `Spear-Slab` (`Joyau V`) + Thermodynamique 1-Passe (`Joyau VI`) + Éviction SPEAR `4.5S+A+R`

* **Sources :** [`papers/XPv4.md`](../../papers/XPv4.md) (Thm 4), [`papers/XENO-SCHRÖDINGER-FLOW.md`](../../papers/XENO-SCHRÖDINGER-FLOW.md), [`monographie.html`](../../monographie.html) (`L1470–1542`), [`SPEAR-FAST-SLOTS.md`](../../SPEAR-FAST-SLOTS.md) (§10.2), [`real-kv-validation/RESULTS.md`](../../real-kv-validation/RESULTS.md).
* **Mathématiques clés (filtrées par nos résultats sur KV réels de `Qwen2.5-0.5B`) :**
  1. **Borne Isométrique $L_2$ ($\text{UB}_{\text{ball,L2}}$) en ordre temporel :**
     $$d_{\min}(Q, B) = \max\!\left(0,\; \sqrt{\max\!\big(0, \|Q\|_2^2 - 2\,\text{UB}_\mu(Q) + \|\hat{\mu}_B\|_2^2\big)} - R_B\right), \quad \max_{t\in B} s_t \le -\frac{\beta}{2} d_{\min}^2$$
     C'est la **seule** borne XPv4 qui a réellement élagué les clés post-RoPE réelles de Qwen (`0.78%` L0, `3.26%` L12, `21.48%` L23 à $\sigma=0.025$). **Règle empirique impérative :** garder l'**ordre temporel des tokens** (NE PAS utiliser KD-Quickselect sur un KV-cache réel — il dégrade le taux d'ouverture de `2× à 5×`!).
  2. **1-Spike Peel (`Joyau V`) :**
     $$\max_{t\in B} s(Q, K_t) \le \max\!\Big(s(Q, k^*),\; \text{UB}(B \setminus \{k^*\})\Big)$$
     Corrige exactement le défaut mortel des pages KV réelles contenant 1 *attention sink* / outlier : réduit le rayon $R_B$ de **`6.72×`** (`7.97 → 1.19`) et supprime l'effondrement isotrope.
  3. **Spear-Slab (`Joyau V`) :** décompose la distance sur $r$ axes tangents $U_r$ ($R_{\text{tan}}$) + épaisseur orthogonale ($R_\perp$) : $d_{\text{slab}} = \sqrt{\max(0, d_{\text{tan}}-R_{\text{tan}})^2 + \max(0, d_\perp-R_\perp)^2}$ (`93.8%` de serrage là où la boule seule donne `0.000`).
  4. **Thermodynamique 1-Passe (`Joyau VI`, 2 scalaires en plus) :**
     $$S(\sigma) = \ln W + \Delta E_{\text{avg}},\quad N_{\text{eff}} = e^{S(\sigma)},\quad C_V(\sigma) = \Delta E_2 - (\Delta E_{\text{avg}})^2,\quad d_{\text{int}} \approx 2 C_V$$
     Donne un **détecteur automatique d'attention plate** : si $N_{\text{eff}}$ est élevé, court-circuiter immédiatement le pruning vers le scan SIMD dense (évite le ralentissement `0.3×` observé sur attention plate!).
  5. **Score d'éviction KV causal SPEAR `4.5·S + A + R` (`SPEAR-FAST-SLOTS.md` §10.2) :** vérifié supérieur à H2O sur **vrai KV-cache `Qwen2.5-0.5B`** (`+1.69 pts` à 8×, `+2.77 pts` à 4×, **`+8.55 pts` sur Layer 0** où `ExpNorm` dégénère!).
* **Impact drastique attendu :** Transforme `XENO-LoopKV` (`xeno_v3_unpack_pages_bf16`) d'un simple décodeur de pages en un **moteur KV-cache complet** (compression `69.4–75.6%` / `21.9%` XOR-delta + éviction `4.5S+A+R` + pruning exact `UB_L2 + 1-Spike Peel` + garde-fou thermodynamique `N_eff`).

---

### Joyau #6 — Module optionnel `xeno_exact` : Déterminisme `1T == 8T == GPU`, Welford-Bucket (`Joyau VII`) & Freivalds $\mathbb{F}_{2^{61}-1}$ (`Joyau IX`)

* **Sources :** [`XENOTRUEPAPER.md`](../../papers/XENOTRUEPAPER.md) (§3), [`XENO_PAPER_CODEX_v3.md`](../../papers/XENO_PAPER_CODEX_v3.md) (§II.4), [`monographie.html`](../../monographie.html) (`L1351–1388`, `L1543–1645`), [`usecases/xeno_suite/xeno_bucket.c`](../../usecases/xeno_suite/xeno_bucket.c).
* **Mathématiques clés :**
  1. **Factorisation BF16 exacte (garde sous-normaux $E_i=0$) :**
     $$\langle W, x\rangle = \sum_{a,b} 2^{E_a + F_b - 268} \underbrace{\left(\sum_{i\in(a,b)} \tilde{m}_{W,i}\tilde{m}_{X,i}\right)}_{B_{a,b} \in \mathbb{Z}} + \text{Exc}, \quad \tilde{m} = (-1)^S(128+M)$$
     Garantit **`1T == 8T` bit-identique** et immunité Kulisch totale (`0.000e+00` sur `[+1e18, π, -1e18]`).
  2. **Identité exacte 9-bit $\to$ INT8 (`__dp4a` / AVX-512 VNNI) :** $\tilde{m} = 128s + m'$ (ou $2q + r$, $q \in [-127,127], r\in\{-1,0,1\}$) :
     $$\tilde{m}_W \tilde{m}_X = 4 q_W q_X + 2(q_W r_X + r_W q_X) + r_W r_X$$
     Émule un GEMM BF16 **bit-exact** sur matériel INT8 (`sm_75` T4 / CPU VNNI) : validé sur `Qwen2.5-0.5B down_proj` réel (`Run1 == Run2`, `max|dy| = 6.77e-8` vs FP64).
  3. **Welford-Bucket 1-Passe (`Joyau VII`) :** accumule `B1[eff]` (`int64_t`) et `B2[eff]` (`__int128`) sur 256 buckets d'exposant $\implies \operatorname{Var}(X) = \frac{N S_2 - S_1^2}{N^2} 2^{2(e_{\min}-150)} \ge 0$ par Cauchy-Schwarz entier (impossible d'obtenir une variance négative catastrophique comme `-8.01e6` en FP32!).
  4. **Freivalds Universel sur $\mathbb{F}_{2^{61}-1}$ (`Joyau IX`) :** vérifie $2^{268}(Wx)$, convolutions 1D/2D ($Y(\alpha) \equiv X(\alpha)W(\alpha)$ par Horner) et matrices de distances $D_{ij}$ en $O(N)$ avec $P_{\text{miss}} \le 2^{-61}$ et **tolérance flottante strictement nulle ($\varepsilon = 0$)**.
* **Positionnement honnête impératif :** Sur CPU sans VNNI, le GEMV par buckets tourne à **`0.040×`** (`25×` plus lent que BF16 brut à cause des 49 passes masquées). Ce module doit donc être promu comme **option d'audit / reproductibilité / inférence vérifiable** (`libxeno_exact`), jamais comme accélérateur de latence CPU.

---

## 4. Tier 2 — Joyaux Spécialisés / Secondaires (Forte valeur dans leur niche)

| Joyau | Source | Équation / Propriété clé | Statut & Usage cible |
|---|---|---|---|
| **Plans de mantisse BF16 certifiés** | [`docs/XENO_CERTIFIED.md`](../XENO_CERTIFIED.md) | $\epsilon = (2^{7-k}-1)2^{e-134}$, certificat `pair`/`exc` sans erreur d'argmax (`0` désaccord ; `71.7%` certifié dès `k=3` sur Digits, `45.8–54.2%` plans décodés sur vrai `lm_head` Qwen top-64) | Synergie directe avec **LoopMax / Progressive 3-Tier** : certifier l'argmax dès Tier-1/2 sans décompresser les bits bas |
| **CUDA `Top7-3Bit` v2.1 (`lut64`+`SELP`) & Hybrid Unpack+cuBLAS** | [`XENO_PAPER_CODEX_v3.md`](../../papers/XENO_PAPER_CODEX_v3.md), [`XENO_T4_RERUN_2026-12-04.md`](../../papers/XENO_T4_RERUN_2026-12-04.md) | Super-bloc 1024 poids, 2×`uint4` + 3×`uint32` branchless, LUT 7 entrées dans 1 registre `uint64_t` (`0` spill) $\to$ **`320–334 GB/s` effectifs sur T4 (`2.53–3.60×` vs raw)** | **Piégé dans le notebook Colab** (`papers/notebooks/XENOCLEAN_T4_2026-12-04.ipynb`) : à extraire dans `core/cuda/` (et diagnostiquer la baisse inexpliquée `27.44 → 17.9 t/s` en eager) |
| **SPEAR-$\phi_{32}$ 0-FPU + LeGall 5/3 + NaN-Safe `!(err <= tau)`** | [`monographie.html`](../../monographie.html) (Joyau I), [`XENOTRUEPAPER.md`](../../papers/XENOTRUEPAPER.md) (§5) | $\hat{\phi}_{32}(x_t) = (\phi_{32}(x_{t-1})+K)\bmod 2^{32}$ et $\Delta^3 \phi_{32}\equiv 0$ (0 FPU, prouvé bit-exact sur tous les $2^{32}$ uint32) + piège NaN bit-30 (`!(fabs(err) <= tau)`) | **HFT, télémétrie, capteurs, physique** (`combo2`/`combo3` : `6×` à `40,665×` de réduction ULP). **Jamais** sur poids LLM denses |
| **Complex Bucket-Karatsuba (`ΔE ≤ 2`)** | [`monographie.html`](../../monographie.html) (Joyau II) | Alignement sur $e_w=\min(E_a,E_b)$ : `|m̃_a'+m̃_b'| ≤ 1275 < 2^15` $\implies$ 3 MACs au lieu de 4 (`-17.67%` MACs sur `70.65%` des paires RoPE, `err=0`) | FFT/RoPE complexes exactes en mode `libxeno_exact` |
| **RoPE Paeth 3-Shears (Q16.16) & Rationnelle Unitaire `P(iθ)/P(-iθ)`** | [`monographie.html`](../../monographie.html) (Joyau VIII), [`docs/XENO_CERTIFIED.md`](../XENO_CERTIFIED.md) | Bijection `det=1` sur $\mathbb{Z}^2$ (`x86==ARM64==WASM`) / rationnelle unitaire sans `libm` ni table (`m=4`, err phase `6.6e-6`, `300×` > table BF16) | `xeno_asm` bare-metal / parité cross-ISA (la version rationnelle reste plus lente que `glibc sin+cos` : `56 ns` vs `34 ns`) |
| **Évasion PDE Affine (`MED==0 ⇒ Δu≡0`)** | [`monographie.html`](../../monographie.html) (Joyau X) | Sur rampe affine, MED annule le résidu et $\Delta_h u \equiv 0 \implies u^{n+1}=2u^n-u^{n-1}$ (`91.22%` tuiles sautées bit-exact vs `0%` pour constant-tile) | Solveurs PDE/CFD (`usecases/xeno_frontiers/cfd3d.c`, `wave.c`) |
| **SPEAR-MPPI Split-Bound + Gain LQR 100 kHz** | [`papers/XENO-MPPI.md`](../../papers/XENO-MPPI.md), [`monographie.html`](../../monographie.html) (Joyau III) | Surrogat RK4 34–45 ALU (`15×` build), `UB_hybrid` sans rebuild BVH quand $\alpha(t)$ change, $K_{\text{LQR}} = +\beta\,\text{Cov}_p(u_0, x_0)$ (`10.4×` > ZOH ; facteur **non re-runnable chiffre-à-chiffre**, bench absent — protocole propre re-run 2026-12-20 : direction favorable 24.7–28.2×, voir `MPPI_RE-RUN_2026-12-20.md` §3 J4 ; identité $K_{\text{LQR}}$ et soundness Split-Bound reproduites) | Robotique / contrôle bas-DOF uniquement ($d \le 6\text{–}8$) |
| **rANS 128-bit Reciprocal (`M=2^12`)** | [`XENOTRUEPAPER.md`](../../papers/XENOTRUEPAPER.md) (§5), [`RESULTS_RANS_VALIDATION.md`](../../benchmarks/RESULTS_RANS_VALIDATION.md) | Exact ssi $x\cdot r < 2^{48}$ (prouvé `0` erreur pour tous $F_s \in [1,4096]$ et $x < 2^{36}$) | Utile si un futur décodeur rANS vectorisé est validé roundtrip (actuellement statut D) |

---

## 5. Matrice Complète d'Audit (Monographie + Papers vs Codebase `b17a94f`)

| # | Concept / Joyau | Source | Statut Code (`b17a94f`) | Preuve Empirique | Action `v0.9` |
|---|---|---|---|---|---|
| **M-I** | `SPEAR-φ32` Log-Add/Log-Quad 0-FPU | `monographie.html` | Paper + `phi32` vérifié $2^{32}$ | Synthétique (`6×–40665×` ULP) | Niche physique/HFT uniquement |
| **M-II** | Bucket-Karatsuba + INT8 `__dp4a` BF16 | `monographie.html`, `Codex v3` | `__dp4a` dans notebook T4 ; Karatsuba paper | `__dp4a` **réel Qwen** (`Run1==Run2`, `6.8e-8`) | **Intégrer** dans `xeno_exact` + `core/cuda/` |
| **M-III** | `SPEAR-MPPI` Surrogat + Split-Bound + LQR | `monographie.html`, `XENO-MPPI.md` | Paper-only | Synthétique 2D pendule (`15×` build) | Garder module robotique séparé ($d\le 8$) |
| **M-IV** | Dual-Slot Pareto `exp(x)` + Cumulant-2 | `monographie.html` | Paper-only | Synthétique (`0` viol, `474.9×` vs Jensen) | **Intégrer** dans `core/bf16/` + `xenocc/` |
| **M-V** | `Spear-Slab` + `1-Spike Peel` (`XPv4`) | `monographie.html`, `XPv4.md` | `UB_L2` en Python (`real-kv-validation`) | `UB_L2` **réel Qwen KV** ; Peel/Slab synth. | **Intégrer** dans `XENO-LoopKV` |
| **M-VI** | Thermodynamique 1-Passe (`C_V, d_int, N_eff`) | `monographie.html`, `SCHRÖDINGER-FLOW.md` | `N_eff` en Python (`real-kv-validation`) | `N_eff` **réel Qwen KV** ; `C_V/div` synth. | **Intégrer** comme garde-fou flat-attention |
| **M-VII** | Welford-Bucket 1-Passe Anti-Cancellation | `monographie.html` | Paper-only (`B1/B2` trivial sur `xeno_bucket`) | Synthétique (`0.0` vs `-8e6` FP32) | **Intégrer** dans `xeno_exact` |
| **M-VIII** | Paeth 3-Shears Integer $SO(2)$ RoPE | `monographie.html` | `benchmarks/` (`200k/200k` bijection) | Synthétique (`Q16.16` floor `0.984`) | Option `xeno_asm` / cross-ISA |
| **M-IX** | Universal Freivalds $\mathbb{F}_{2^{61}-1}$ | `monographie.html`, `XENOTRUEPAPER` | Matmul dans `usecases/xeno_suite/xeno_bucket.c` | Vérifié (`100/100` cheats caught, `ε=0`) | **Promouvoir** dans `xeno_exact` |
| **M-X** | Affine Quiescence PDE (`MED==0 ⇒ Δu≡0`) | `monographie.html` | Constant-tile dans `wave.c`/`cfd3d.c` | Synthétique (`91.22%` tuiles sautées) | Optionnel (`usecases/xeno_frontiers/`) |
| **P-1** | `Top7-3Bit` 4-Op AVX2 + Escape Mask | `XENOTRUEPAPER`, `Codex v2` | `usecases/part3/xeno_top7_3bit.c` (isolé) | **Réel Qwen** `72.79%`, `memcmp==0` | **Intégrer (Mode `0x07`)** dans `core/bf16/` |
| **P-2** | Fused In-Reg Decode→FMA + `vmovntdq` | `XENOTRUEPAPER`, `xeno_spear_core.c` | `vmovntdq` en démo ; `v3` fait 2 passes | **Réel Qwen** `vmovntdq` `1.58–1.72×` | **Intégrer P0** (`llama.cpp` `tg128` + unpack) |
| **P-3** | `v6` Zero-Aware 11-bit 5-Lane GPR tANS | `XENOTRUEPAPER`, `real-kv-validation` | `cli/xeno_cli.c` / `wild4.c` (séparé) | **Réel Qwen2.5/Qwen4** `66.29–66.65%` | **Unifier** palier stockage dans `core/bf16/` |
| **P-4** | AVX-512 `16×16` + 16-Row Fwd/Bwd | `xeno_spear_core.c` (PR `#35`) | Racine `xeno_spear_core.c` (hors `v3`) | Compilé/testé PR `#35` | **Unifier** dans `core/bf16/xeno_bf16_v3.c` |
| **P-5** | SPEAR KV Eviction `4.5·S + A + R` | `SPEAR-FAST-SLOTS.md` §10.2 | `real-kv-validation/bench_spear_kv_evict.py` | **Réel Qwen KV** `+1.69/+2.77 pts` vs H2O | **Intégrer** dans `XENO-LoopKV` |
| **P-6** | Mode `0x06` NF12 + SubBlk64 + mHC + LoopKV | `FRONTIER_ARCHITECTURES_2026.md` | **Déjà intégré** (`v0.7–v0.8`, `b17a94f`) | **Réel Qwen2.5** `75.60%`, 17/17 CTest | Maintenir & optimiser |

---

## 6. Tier 4 — Pièges & Hypothèses Empiriquement Réfutés (À NE PAS INTÉGRER)

Cette liste est notre **bouclier anti-régression** : chaque technique ci-dessous a déjà été testée et **réfutée ou bornée** dans ce dépôt.

1. **Rotation Hadamard WHT-128 / `phi` monotone + Delta / Haar3 sur BF16 lossless** ([`benchmarks/RESULTS_WHT.md`](../../benchmarks/RESULTS_WHT.md)) : même en borne supérieure *lossy*, WHT-128 ne gagne que **`0.10 pt`** (`66.39% → 66.29%`) ; les bijections exactes `phi+delta` / `phi+Haar3` détruisent les plans d'exposants (**`100.05%`**).
2. **Fractal-L1 tANS 4 tables sur poids LLM réels** ([`real-kv-validation/RESULTS.md`](../../real-kv-validation/RESULTS.md) §8) : le gain synthétique de `−24.6 pts` (`55.96% → 31.34%`) s'effondre à **`0.01–0.12 pt`** sur les poids réels de Qwen (exposants stationnaires).
3. **Bucket-Factored GEMV comme accélérateur CPU** ([`real-kv-validation/RESULTS.md`](../../real-kv-validation/RESULTS.md) §6) : **`0.040×`** (`261.2 ms` vs `10.4 ms`, **25× plus lent** + `150%` RAM). Strictement réservé à l'audit/déterminisme (`xeno_exact`).
4. **Formats lossy `XENO-Q6` / `XENO-Q8` sur toutes les couches LLM** ([`docs/NEXT_STEPS_PLAN.md`](../NEXT_STEPS_PLAN.md) D1, [`usecases/xeno_q6q8`](../../usecases/xeno_q6q8/README.md)) : malgré un cosinus de `0.996`, la perplexité de `Qwen2.5-0.5B` explose **`14.86×` / `22.50×`** (`PPL ~700–1300` vs `32`) car la LUT coupe les exposants hors `[112, 126]`.
5. **SPEAR `silu.fast` (`1.016·relu(x) - 0.158`) en inférence LLM** ([`SPEAR-FAST-SLOTS.md`](../../SPEAR-FAST-SLOTS.md) §5, §10) : fait chuter le top-1 à **`0.612`** et provoque une inversion sémantique dès le 1er mot (*"Lossy"* au lieu de *"Lossless"*). Toujours utiliser `spear_silu_f32_v3` minimax-5 (`err = 1.66e-6`) ou au minimum `pw8/pw16`.
6. **`XPv4` produit scalaire ($\gamma=0$), KD-Quickselect & rotation privée sur KV-cache réel** ([`real-kv-validation/RESULTS.md`](../../real-kv-validation/RESULTS.md)) : ouvre **`100%`** des chunks à `T=2048` ; est **`0.3×`** vs BLAS à `196k` clés ; KD-Quickselect aggrave l'ouverture $L_2$ de `2× à 5×` vs l'ordre temporel ; la rotation secrète ralentit les requêtes de **`19.2×`** ; `ExpNorm` dégénère sur Layer 0.
7. **Prédicteur `AR(2)` / RoPE 1-step sur poids ou KV décorrélés** ([`XENOTRUEPAPER.md`](../../papers/XENOTRUEPAPER.md) §6.2, [`usecases/hyperion`](../../usecases/hyperion/README.md)) : amplifie l'écart-type des clés KV réelles de **`1.73×`** et dilate les poids réels Qwen à **`267%`** (le `4.59%` est strictement spécifique aux orbites synthétiques pures).
8. **Sampling par enveloppe de rejet avec bornes bon marché (`lm_head` $D=896$)** ([`docs/XENO_CERTIFIED.md`](../XENO_CERTIFIED.md) §3) : Cauchy-Schwarz / boule centrée exigent **`10^114` à `10^119`** tentatives/échantillon (intractable sans borne de rang faible stockée par bloc).
9. **WMMA décompression à la volée sur GPU (`B=256`)** ([`XENO_PAPER_CODEX_v3.md`](../../papers/XENO_PAPER_CODEX_v3.md)) : s'effondre à **`0.14×`** vs cuBLAS (`1245` vs `170 µs`). Toujours utiliser la stratégie hybride *unpack scratchpad FP16 + cuBLAS*.
10. **Subbotin 8-way SIMD encode (`0.52–0.68×`), DDP 10GbE CPU (`0.74×`), Self-Speculative TriStream CPU (`0.32–0.54×`), OMP 64D (`0.26–0.35×`), Coulomb 3D (`0.2–0.3×`)** : tous confirmés inférieurs au baseline CPU.
11. **Gains de stabilité pendule `GROUNDED-SPEAR` `(kp=1.7222, kd=8.0402)`** ([`usecases/xeno_spear/verify_spear.py`](../../usecases/xeno_spear/verify_spear.py)) : falsifiés empiriquement (`58/260` états violent $\dot{V} \le 0$).
12. **Compression XENO sur tenseurs déjà quantifiés INT4 / INT8** ([`TOP10.md`](../../TOP10.md)) : INT4 = **`100.01%`** (incompressible), INT8 = plancher **`91.3–91.7%`**. L'avantage XENO vit sur les formats flottants à exposant (`BF16`, `FP16`, `FP32`, `FP8`).

---

## 7. Feuille de Route d'Intégration `v0.9` (3 Vagues Ordonnées par ROI)

| Vague | Cibles exactes | Gain quantitatif attendu | Risque |
|---|---|---|---|
| **Vague 1 — Vitesse & Ratio `core/bf16/` + `llama.cpp`** | 1. Fused in-register `decode→FMA` dans `xeno_v3_linear_fwd_rows(batch==1)` avec fast-path `n_esc==0`<br>2. Bypass RFO `_mm256_stream_si256` (`vmovntdq`) dans `xeno_v3_unpack_bf16` hors-L3<br>3. Ajout Mode **`0x07` (`Top7-3Bit` 4-op AVX2)** dans `plan_block_v3` / décodeurs<br>4. Unification du chemin AVX-512 de `xeno_spear_core.c` derrière `#ifdef __AVX512F__` | • `llama.cpp` `tg128` : **`0.41× → ~0.65–0.85×`** (2T) / **`>1.05×`** (8T+)<br>• Unpack hors-L3 : **`+50–60%`** (`5.8 → ~9 GB/s` 2T)<br>• Ratio RAM lossless : **`75.75% → ~72.0–72.8%`** (`memcmp==0`) | Faible (100% couvert par CTest + `XENO_GGML_VERIFY=1`) |
| **Vague 2 — Palier Stockage `66.3%` & `XENO-LoopKV v2`** | 1. Ajouter `xeno_v3_pack/unpack_tans11_bf16` (**zero-aware 5-lane GPR**) dans `core/bf16/` + CLI `xenocodec`<br>2. Intégrer **Dual-Slot Pareto `exp(x)`** (`Joyau IV`) dans `spear_softmax` / `mhc_sinkhorn`<br>3. Ajouter dans `XENO-LoopKV` : score d'éviction **`4.5S+A+R`**, pruning **`UB_ball,L2 + 1-Spike Peel`**, et garde-fou **`N_eff / C_V`** | • Stockage `.xeno`/HF unifié : **`75.6% → 66.3%`** (`−90 MiB` sur 0.5B, `−7 GiB` sur 35B)<br>• Softmax/Sinkhorn sans `libm` ni OOD blow-up<br>• Éviction KV `+1.7–2.8 pts` vs H2O + pruning sûr | Faible à moyen |
| **Vague 3 — `libxeno_exact` & Extraction CUDA** | 1. Promouvoir `libxeno_bucket` + **Welford-Bucket (`Joyau VII`)** + **Freivalds $\mathbb{F}_{2^{61}-1}$ (`Joyau IX`)** + **INT8 `__dp4a`/VNNI exact split** en module `core/exact/`<br>2. Extraire les noyaux CUDA `Top7-3Bit` v2.1 (`lut64`) et `__dp4a` du notebook Colab vers `core/cuda/` + ouvrir l'enquête sur la régression eager `27.44 → 17.9 t/s` | • Inférence `1T == 8T == GPU` bit-identique & vérifiable ($\varepsilon = 0$, $P_{\text{miss}} \le 2^{-61}$)<br>• Noyaux GPU `320+ GB/s` enfin auditables en source C++/CUDA | Moyen (nécessite GPU T4/Ada pour CI CUDA) |

---

## 8. Bilan d'Implémentation `v0.9` (Vagues 1, 2 & 3 — Vérifié Empiriquement)

Toutes les trois vagues ont été implémentées, compilées sans avertissement sous **GCC 13.3 `-Werror`** et **Clang 18.1 `-Werror`** (**19/19 CTest PASS**), et validées bit-exact (`memcmp == 0`) sur les **290 tenseurs BF16 réels de `Qwen/Qwen2.5-0.5B` (`494,032,768` paramètres, `942.29 MiB`)**.

### Résultats mesurés sur `Qwen/Qwen2.5-0.5B` réel (VM Xeon AVX2 2T)

| Palier (`v0.9`, 290/290 tenseurs BF16) | Taille stockée | Ratio (`memcmp == 0`) | Économie vs `942.29 MiB` | Débit Unpack |
|---|---:|---:|---:|---:|
| `v0.7` (Mode `0x06` row-aligned) | `738.30 MiB` | `78.35%` | `204.00 MiB` | `5.77 GB/s` (2T) |
| `v0.8` (Mode `0x06` + `SubBlk64`) | `713.66 MiB` | `75.75%` | `228.63 MiB` | `5.77 GB/s` (2T) |
| **`v0.9` Compute/RAM (`Mode 0x07` Top7-3Bit + `0x06` + `SubBlk64`)** | **`683.57 MiB`** | **`72.54%`** (`down_proj` `71.91%`, `layernorm` `67.40%`) | **`258.73 MiB`** | **`5.29 GB/s`** (`186.8 ms` complet, `embed_tokens` `6.13 GB/s`) |
| **`v0.9` Storage/Archive (Zero-Aware tANS-11 5-Lane GPR + CRC32)** | **`625.65 MiB`** | **`66.40%`** (à `0.85 pt` de Shannon `65.55%`) | **`316.64 MiB`** | `67.2 MB/s` (1T pure GPR, 0 FPU/SIMD, `290/290` CRC32 OK) |

### Composants livrés & vérifiés
- **Vague 1 ([`core/bf16/xeno_bf16_v3.c`](../../core/bf16/xeno_bf16_v3.c)) :**
  - Mode `0x07` (`Top7-3Bit` 4-op AVX2, `362 + n_esc B/blk`) + boucles déroulées sans stall store-to-load (`bench_frontier_2026` : LLM Outliers `72.08% @ 5.59 GB/s` bat NF12 `75.60% @ 4.97 GB/s` en taille ET en vitesse ; SSA Top-4% **`7.54×`** vs dense à `71.90%`, battant NF12 `7.03×` à `75.12%`).
  - `dot_row_v3_fused_f32` (decode→FMA en registres sans tampon `w_buf`, masquage escape `_mm_andnot_si128` sans stall : `4864×896` Qwen FFN `1.739 ms/call`, `5.01 GB/s` eff., `max_err = 6.56e-7`), câblé automatiquement dans `xeno_v3_linear_fwd` et `xeno_v3_linear_fwd_rows` (`llama.cpp`).
  - Bypass RFO `_mm256_stream_si256` (`vmovntdq`) auto-engagé au-delà de `4 MiB` alignés + API explicite `xeno_v3_unpack_bf16_nt`.
  - Noyaux AVX-512 multi-versionnés (`__attribute__((target("avx512f,avx512bw")))`) : `xeno_bf16_gemv_avx512` + `microkernel_6x16_f32_avx512` reliés à `xeno_detect_isa()`.
- **Vague 2 ([`core/bf16/xeno_tans11_storage.c`](../../core/bf16/xeno_tans11_storage.c), [`core/bf16/xeno_loopkv_v2.c`](../../core/bf16/xeno_loopkv_v2.c), [`tests/test_v9_jewels.c`](../../tests/test_v9_jewels.c)) :**
  - Palier stockage `XNS1` zero-aware tANS-11 5-lane GPR (`66.40%` sur Qwen2.5 réel, `290/290` `memcmp==0` + détection CRC32, garde `nb == 0` vérifiée sur Layernorm quasi-constants).
  - Dual-Slot Pareto `exp(x)` (`0/10,001` violations sur `[-28, 0]`, `prec_err = 2.63e-4`, OOD-safe à `-1e9`) + `xeno_cumulant2_page_bounds` (`43.4×` plus serré que Jensen).
  - `XENO-LoopKV v2` : éviction causale SPEAR `4.5S+A+R`, index temporel isométrique $L_2$ avec `1-Spike Peel` (`10.36×` de réduction de rayon sur pages avec outlier, `1/64` page ouverte), et audit thermodynamique 1-passe (`N_eff` sharp=`13.7` vs flat=`1023.7`).
- **Vague 3 ([`core/exact/xeno_exact.{h,c}`](../../core/exact/xeno_exact.h), [`tests/test_xeno_exact.c`](../../tests/test_xeno_exact.c), [`core/cuda/`](../../core/cuda/README.md)) :**
  - Bibliothèque `libxeno_exact` : Kulisch 512-bucket (`err = 0.0` sur `[+1e18, π, -1e18]`), Welford-Bucket (`err = 0.0` vs `-9.81e8` FP32 naïf), GEMV BF16 associatif `1T == 4T` (`err = 0.0`), identité exacte 9-bit $\to$ INT8 `m = 2q + r` (`0` diff), et Freivalds Universel $\mathbb{F}_{2^{61}-1}$ (`100/100` cheats attrapés sur Matvec, Conv1D Horner et Dist2 $D_{ij}$, $\varepsilon = 0$).
  - Extraction complète des 5 sources CUDA autonomes du notebook T4 dans [`core/cuda/`](../../core/cuda/README.md) (`xeno_top7_3bit_v2.cu`, `xeno_dp4a_exact.cu`, `xeno_qwen_top15.cu`, `xeno_holder_kv.cu`, `xeno_wave3d.cu` + `Makefile`).

