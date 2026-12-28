# XENO / XPv4 — Audit exhaustif, correctifs appliqués et feuille de route (2026-12-28)

**Périmètre réellement lu et vérifié :**
- **37 PDF** (= **36 uniques** ; `XPv4.pdf` et `XPv4-EXACT-FACTORIZED-EVALUATION.pdf` sont identiques octet pour octet, SHA-256 préfixe `f1b87c6708fd`) dans `C:\Users\Yuri\Documents\XENO-2765\papers\pdf\`.
- **46 dépôts `xpv4-*`** sous `C:\Users\Yuri\Documents\xeno-repos\`.
- Documents maîtres et code inspectés : `papers/XPv4.md`, `papers/XENOTRUEPAPER.md`, `papers/XENO_UNIFIED_THEORY_CODEX.md`, `papers/pdf/CORRIGENDUM-UPLOAD-2026-12-20.md`, `core/xpv4/xeno_xpv4.c`, `core/xpv4/xeno_xpv4_scale.c`, `core/exact/xeno_exact.c`, `xpv4-qubo-verify/xp_qubo_verify.c`, `SYNERGIES-2026-12-24.md`, `PLAN-CUDA-SPARK.md`.
- **Environnement de test live :** Windows 10/11 + MinGW `gcc 15.2.0` + Python `3.10.4` (`numpy`, `scipy`, `pymupdf`, `pypdf`, `torch`, `sympy`) + WSL `XenoUbuntu` (`Intel i7-7660U`, 4 threads logiques, `gcc/g++ 13.3`, sans AVX-512 ni CUDA).

**Ce qui n'a pas été re-exécuté dans cette passe :** CUDA `sm_75`/`sm_121` (pas de GPU ici), AVX-512 VNNI (CPU sans EVEX), `QUBO_40=1` (seul `24Q..36Q` relancé), et les benchs `1M` non présents en source C dans les repos (signalés explicitement *paper-only* ci-dessous). Aucun `git commit` / `git push` effectué ; aucun PDF modifié (read-only).

---

## 1. Verdict sans détour

- **Y a-t-il un "breakthrough" théorique pur (nouveau théorème fondamental inconnu) ? Non.** Les briques élémentaires sont des résultats classiques : Hölder, Cauchy-Schwarz, inégalité triangulaire inverse, programmation fractionnaire de Dinkelbach (1967), Procrustes orthogonal, identités de la famille exponentielle ($\nabla \mathbb{E} = \mathrm{Cov}$, $S = \ln W + \Delta E$), Freivalds (1979), Kulisch, tANS (Duda), plongement de Veronese.
- **Y a-t-il de vrais joyaux mathématiques & d'ingénierie algorithmique ? Oui, très solides.** Trois familles sortent du lot :
  1. **L'algèbre de calcul exact/lossless sur BF16/FP32 (`XENOTRUEPAPER` + `core/exact/xeno_exact.c`)** : buckets entiers `int64`/`__int128`, `1T == 8T` bit-exact, `Freivalds` sans tolérance sur $\mathbb{F}_{2^{61}-1}$ (`matvec`, `conv1d` Horner $O(N)$, `dist2`), `Welford-Bucket` 1-passe, `v6` GPR-tANS 5 voies 11b ($5 \times 11 + 7 = 62 \le 64$), `Top7-3Bit` en 4 instructions AVX2 sans `vpsrlvd`, `phi_32` UB-safe, `SO(2)` RoPE 1-pas, `rANS 2^48`.
  2. **Le moteur `XPv4` à bornes duales quantifiées arrondies vers l'extérieur + levées algébriques exactes sans rebuild** : `UB_box ∩ UB_ball`, `UB_ball,L2` ($\gamma=1$), `Active-Mask AABB-L2`, slack sign-safe, `Dinkelbach` (linéaire, Tanimoto/ROCS, Sharpe, **et quadratique acoustique $L_B^2$**), `MITM` QUBO certifié (`24Q..36Q` prouvé optimal live), `Adjoint Plato's Key`, `SU(4)` $\mathbb{Z}_4$.
  3. **Une vraie propriété asymptotique non triviale repérée pendant l'audit (non formulée dans `XPv4.md`)** : sur `SU(4)` (et tout `SU(d)`), la phase de $\mathrm{Tr}(z^* U_{\mathrm{tgt}}^\dagger U)$ vaut $O(\epsilon^3)$ car $\mathfrak{su}(d)$ est de trace nulle — donc le test discret sur le centre $\mathbb{Z}_d$ ne perd que **$O(\epsilon^6)$** par rapport au maximum continu sur $U(1)$ (vérifié : facteur `63.9× ≈ 2^6` quand $\epsilon$ est divisé par 2).
- **Point fort de l'écosystème :** la culture d'honnêteté des repos `xpv4-*` (chaque échec, négatif et bug de portage y est consigné). C'est rare et précieux.
- **Point faible majeur :** dérive entre les *anciens docs/PDF AI Studio* (claims survendus ou sans source, bugs de snippets dans `XENO_UNIFIED_THEORY_CODEX.md`) et le *code réel* (qui est souvent meilleur et plus propre que les papiers). Plus la majorité des speedups `XPv4` portent sur des données synthétiques groupées : sur KV-cache réel `Qwen2.5`, `KD-Quickselect` dégrade `2×–5×` vs l'ordre temporel.

---

## 2. Correctifs appliqués et vérifiés (2026-12-28)

Tous les bugs confirmés dans des fichiers texte/code modifiables ont été corrigés chirurgicalement et re-testés live.

### 2.1 `C:\Users\Yuri\Documents\xeno-repos\xpv4-qubo-verify\xp_qubo_verify.c`
1. **Race/écrasement `best_state` dans `solve_qubo_fullscan` (l. 400–431)** : la réduction OpenMP `reduction(min:best_E)` rendait `best_E` privé, mais `#pragma omp critical` écrasait `best_state = local_state` pour chaque thread ayant amélioré *son* min local, sans vérifier qu'il détenait le min global. **Fix :** suppression de `reduction(min:best_E)`, variables locales `(t_best_E, t_best_state)` fusionnées atomiquement via `if (t_best_E < best_E) { best_E = t_best_E; best_state = t_best_state; }`.
2. **Marge d'arrondi FP32 dans `certify_optimality` (l. 456)** : `E_out - l1 > claimed_E` pouvait écarter un état optimal ex æquo si `l1` s'arrondissait vers le bas en FP32. **Fix :** `float lb_safe = E_out - l1 * (1.0f + 1e-5f) - 1e-5f; if (lb_safe > claimed_E) continue;`.

**Preuve live WSL `XenoUbuntu` (`gcc -O3 -Wall -Wextra -march=native -ffp-contract=off -fopenmp`, `rc=0`) :**

| Taille | Avant fix (`B&B` vs `FULL SCAN` state ID) | Après fix (`B&B` vs `FULL SCAN` state ID) | Temps `B&B` / Réf | Énergie / Verdict |
|---|---|---|---|---|
| `24Q` (0.017B) | `0x0005423c` vs `0x0035423d` | **`0x0005423c` vs `0x0005423c`** | `0.953 ms` / `53.9 ms` | `-23.52553` `MATCH` |
| `30Q` (1.074B) | `0x3105c23c` vs `0x3115c23d` | **`0x3105c23c` vs `0x3105c23c`** | `7.998 ms` / `3 391.9 ms` | `-32.74429` `MATCH` |
| `32Q` (4.295B) | `0xd181c21c` vs `0xb125423c` | **`0xd181c21c` vs `0xd181c21c`** | `16.159 ms` / `15 155.5 ms` | `-36.13164` `MATCH` |
| `36Q` (68.72B) | `0x6d180421c` | `0x6d180421c` | `81.676 ms` / `10 372.5 ms` (`3076/65536` outer) | `-41.81063` **`PROVEN OPTIMAL`** |

*(Les 2 seuls warnings GCC restants sont des fonctions préexistantes non utilisées : `prepare_q`, `aligned_alloc64`.)*

### 2.2 `C:\Users\Yuri\Documents\XENO-2765\papers\XENO_UNIFIED_THEORY_CODEX.md`
Quatre erreurs concrètes corrigées (le code de production `core/exact/xeno_exact.c` était déjà sain sur Kulisch FP32 et Freivalds) :
1. **§2.4 & §6.2 `KulischAccumulator48` → `KulischAccumulator92`** : 48 mots base $2^{48}$ = `2 304 bits` ne couvraient pas la plage exposant des produits FP64 `[-2148, +2048]` (`4 197` positions binaires) — `1e300 * 1e300` donnait `limb_idx = 63 ≥ 46` et était **silencieusement jeté**. Remplacé par 92 mots (`4 416 bits`, `EXP_BIAS = 2252`), décalages `unsigned __int128` sans UB, `resolve_carries()` + `to_double()`.
2. **§2.5 & §6.3 `Freivalds M61`** : le texte annonçait $P(\text{erreur}) \le 1/p = 4.34 \times 10^{-19}$ avec $r \in \{0,1\}^N$. Or un vecteur binaire rate une falsification 1-bit dans `C[i,j]` avec probabilité `1/2` (mesuré : **`238/500 = 47.6%`** détectées). Corrigé en **`r ~ Uniform(F_p)^N`** avec `add_p61` / `mul_p61` sûrs sans débordement `__int128` (au lieu d'accumuler `N` produits bruts).
3. **§6.4 `gemv_4bit_inreg_kernel`** : `_mm256_permutevar8x32_ps` ne gère que 8 floats (3 bits), pas un codebook 16 entrées (4 bits). Remplacé par double `permutevar8x32_ps` (`lut_lo` / `lut_hi`) + `_mm256_blendv_ps` sur le bit 3, avec dépaquetage explicite de 8 nibbles (`_mm_unpacklo_epi8` + `_mm256_cvtepu8_epi32`).
4. **§6.5 `rope_avx2_shear_step` → `rope_avx2_rotate_step`** : l'ancien code calculait `v_cos * (v_swapped * cs_sin) ± 0`. Remplacé par la rotation `SO(2)` AVX2 exacte (`c_dup`, `s_dup`, masque de signe `[-0.0f, 0.0f, ...]`, `_mm256_fmadd_ps`).

**Preuve live WSL `XenoUbuntu` (`g++ -O3 -std=c++17 -mavx2 -mfma -Wall -Wextra -Werror -fsanitize=address,undefined`, `rc=0`) :**
- `Kulisch92 [1e300*1e300, 1e36, pi, -1e36, -1e300*1e300]` → `3.1415926535897931`, **`err = 0.000e+00`**.
- `Kulisch92 [DBL_MAX^2, pi, -DBL_MAX^2]` → `3.1415926535897931`, **`err = 0.000e+00`**.
- `Kulisch92 [DBL_TRUE_MIN^2, -DBL_TRUE_MIN^2]` → **`exact_zero = 1`**.
- `Freivalds M61 (N=64, valeurs max F_p)` → `honest = 1`, **`200/200`** falsifications 1-bit détectées.
- `GEMV 4-bit AVX2 (512 poids)` → **`err = 6.310e-07`**.
- `RoPE AVX2 rotate (dim=64)` → **`max_err = 1.192e-07`**.

---

## 3. Inventaire exhaustif — Les 36 PDF uniques (`papers/pdf/`)

Légende statut :
- **V-LIVE** : vérifié par exécution Python ou C dans cette session.
- **V-PARTIEL** : identité mathématique vérifiée, mais métriques/latences/données réelles du papier non couvertes ou divergentes.
- **C-CORRIG** : fait l'objet d'un corrigendum P0 dans `CORRIGENDUM-UPLOAD-2026-12-20.md`.
- **P-ONLY** : papier synthèse/AI Studio sans source dédiée exécutée ici (cohérence mathématique vérifiée quand applicable).

| # | Fichier PDF | Noyau mathématique / Méthode | Originalité | Statut | Limite honnête / Réserve |
|---:|---|---|---|---|---|
| 1 | `Anchor-Conditioned 3D Protein Loop Inpai.pdf` | `Active-Mask AABB-L2` (`D=96`, 16 résidus masqués) sur 1M boucles synthétiques | Application ingénieuse | P-ONLY (borne V-LIVE) | Variété synthétique ; vraies boucles PDB = bassins multiples + chocs stériques. |
| 2 | `Arbitrary-Subset Marginalization over 1M.pdf` | Slack sign-safe `x + η\|x\| + δ` + `D_pad` + `Active-Mask AABB-L2` (Kalman, BayesNet, Inpaint 256D) | **Solide (système/math)** | **V-LIVE** (bornes `0` viol, piège négatif vérifié) | À `D=256` et 75% masqué : `47.17%` chunks ouverts (limite de dimensionnalité). |
| 3 | `Compact Random-Fourier Neural Networks v.pdf` | `OMP` sur 1M neurones cosinus aléatoires (coreset 64 pts) sans backprop | Combinaison connue | P-ONLY | Coreset de 64 points figé au build du dictionnaire. |
| 4 | `CRISPR.pdf` | Encodage 64D additif (`16-mer × 4`), partition $Z_{\text{off}}$, Dinkelbach Mut/WT | **Solide** | **V-LIVE** (`xpv4-crispr` bit-exact `29.8×` WSL) | Modèle linéaire additif (pas d'épistasie ni accessibilité chromatine). |
| 5 | `Data-Driven Subgrid-Scale LES Turbulence.pdf` | Nadaraya-Watson `O2` ($\gamma=1$) sur 1M patchs Kolmogorov 32D | Application connue | P-ONLY | Substitut noyau à $\beta$ empirique ; pas de test couplé en solveur LES réel. |
| 6 | `Exact 40-Qubit Bounded-Cut Spin-Glass Gr.pdf` | Hiérarchie Kronecker 4 niveaux (`2×20Q`), borne bilinéaire duale | **Solide sur $E_{\min}$** | **C-CORRIG** (40Q-1, 40Q-2) | **`E_min` exact tient** ; **`ln Z` exact avec 99.99% pruning à $\beta=4$ réfuté** (`100%` paires ouvertes ; `xeno_xpv4_scale.c` a désormais un certificat `log1p(mob/gl)`). Oracle brute-force limité à 18Q (papier citait 1.05M ≪ $2^{40}$). |
| 7 | `Exact Bound-Pruned Transfer-Tensor Contr.pdf` | Contraction DP 1D (`8×16Q = 128Q`), slack $\Delta_{\text{global}}$, tri FP64 + early-break | **Solide (algorithme)** | P-ONLY (`320Q` thermo cohérent) | Uniquement chaînes 1D faiblement couplées ($D_b$ petit) à $\beta$ modéré/fort (basse T). |
| 8 | `Exact Continuous-Query Retrieval over 100M.pdf` | 100.66M vecteurs bipolaires 64b (768 MiB), `UB_bitmask ∩ UB_hamming` (top-$R_H$ $\|Q\|_{(i)}$) | **Très propre** | **V-LIVE** (`0` viol / 2 000 blocs + **variante resserrée `14.41` vs `21.03`**) | Efficace seulement sur flux binaires groupés (SimHash uniforme ne contracte pas). |
| 9 | `Greedy Rank-1 Dictionary Pursuit for 3D Tensor CP Factorization...pdf` | `OMP` rang-1 sur 1M atomes $u\otimes v\otimes w$ ($4^3$) | Heuristique discrète | P-ONLY | Approximation discrète (pas le problème CP continu NP-difficile). |
| 10 | `Program-Synth.pdf` | Empreinte sémantique 64D sur 1M AST + `L2` + poursuite gloutonne 2 étapes | Application propre | P-ONLY | Glouton (pas recherche exhaustive $N^2$) ; constantes fixées dans la librairie. |
| 11 | `RADIANCE.pdf` | Photon mapping `O2` ($\gamma=1$) sur 1M surfels 32D (caustiques sans variance MC) | Application propre | P-ONLY | Visibilité primaire non incluse ; débit CPU `0.35–1.02 ms/hit` (offline, pas 60 FPS). |
| 12 | `Repulsive Partition-Function Ascent.pdf` | Montée anti-Hopfield $+\nabla \ln Z$ sur $S^{D-1}$ pour trouver des trous de Chebyshev | **Idée originale** | P-ONLY | **Négatif honnête intégré** : dès que la sonde entre dans le vide, `96.9% → 100%` chunks ouverts. |
| 13 | `Spectral Heat-Kernel Forensics for Detec.pdf` | Indexation de 1M traces spectrales NetLSD 64D (anneaux AML cycliques) | Application propre | P-ONLY | Calcul des traces NetLSD hors ligne ; pas de benchmark Elliptic/AMLSim réel. |
| 14 | `Sub-11 ms Exact Retrieval and Histogram Softmax over 1.074 Billion...pdf` | IVF-VQ 1 octet/item (65 536 × 16 384), masque de présence 256 bits (`ctzll`) + histogramme softmax `256` bins | **Très propre (systèmes)** | **V-LIVE** (`|ΔlnZ| = 0.000e+00`) | `16.77M` points quantifiés distincts (pas 1B FP32 sans perte). |
| 15 | `Sub-Millisecond Bayesian Hypocenter Inve.pdf` | `Active-Mask AABB-L2` sur 1M hypocentres 3D (capteurs offline) + Dinkelbach démixage | **Solide** | V-PARTIEL (borne V-LIVE) | Modèle temps-trajet synthétique ; 3/16 stations offline. |
| 16 | `TOP10-REPORT.pdf` | Audit CPU indépendant de 10 expériences sur vrai `Qwen2.5-0.5B` | **Critique (référence)** | Lu intégralement | Confirme : codec BF16 lossless (`0.6664` @ `244 MB/s`), `XPv4` = attention exacte (`cos 0.99997` L12). Infirme : `KD-Quickselect` KV réel (`2–5×` pire), `LID` vs entropie (`ρ=-0.048, p=0.38`), `SYNAPSE-LORA` (`5–9 s` vs `1.45 ms`), `PHOTON` pooling naïf (`PPL 6.8→2.1e6`). |
| 17 | `XENO-3BODY-CHAOS.pdf` | Atlas statistique `O2` ($\gamma=1$) sur 1M trajectoires 3-corps symplectiques | Application propre | P-ONLY | Mesure lissée à échelle $1/\sqrt{\beta}$, pas prédiction d'orbite chaotique individuelle. |
| 18 | `XENO-ACOUSTIC-SURGERY.pdf` | Borne inférieure quadratique certifiée $L_B(Q)^2$ + Dinkelbach non-convexe (`|p_B|^2`) | **Vrai joyau ingénierie** | **V-LIVE** (`0` viol / 5 000 boules, `#33333` exact) | Dinkelbach sur dénominateur quadratique : 100% valide. Notre variante disque complexe 2D par SVD resserre en théorie (`0.254 → 0.281`) mais pas sur des clusters lâches (`σ=0.12`). |
| 19 | `XENO-BLIND-ISOMETRY.pdf` | Rotation secrète $R \in O(D)$ avant indexation (`UB_ball,L2` invariant) | Classique (ASPE) | **C-CORRIG** + **V-LIVE** | **FP64 shift `0.000e+00`**, mais **`int8` non invariant** (`UB_box 10.39→9.90`, `UB_ball 2.96→3.00`, overhead réel `1.26×–19.2×`, pas "Zero-Overhead"). Fuite de Gram $KK^\top$ (non IND-CPA). |
| 20 | `XENO-CAUSAL-RUNG3ANMORE.pdf` | Regroupe `XENO-MOE` noyau, `XENO-VSA` FHRR $SO(2)^{31}$, `XENO-CAUSAL-RUNG3` (abduction SMC) | **3 bonnes applications** | P-ONLY | `VSA` ouvre `33.74%` (quasi-orthogonalité 64D) ; `RUNG3` limité à faible dim d'observations ($d_{\text{obs}} \le 4\text{–}6$). |
| 21 | `XENO-DP-ORACLE.pdf` | Corrige 2 bugs DP (`E[V]` leak $\varepsilon=\infty$, cutoff fixe) + $\Delta_{\text{cut}} = \varepsilon + \ln(N/\delta)$ + théorème d'impossibilité | **Solide (honnêteté DP)** | **C-CORRIG** + **V-LIVE** | Théorème $\Delta_{\text{cut}}$ **tient** (`ε=24, Δ_cut=28 ⇒ N e^{ε-28}=1.92e4`). Mais **aucun régime élagué démontré** (table = `100%` partout même `ε=24`). |
| 22 | `XENO-FMM-64D.pdf` | Kuramoto localisé en 32D via `O2` ($\gamma=1$, sans octree $2^D$) | Application propre | P-ONLY | Gain **non établi à D=64** sans baseline (négatif `j06_fmm_64d` : `1.0×`). |
| 23 | `XENO-HEAR-THE-DRUM.pdf` | Inversion spectrale de membranes + jauge d'orientation Fourier ($b_2=0, a_2>0$) | **Jolie remarque symétrie** | P-ONLY | Détaillé sur disques perturbés étoilés (32 valeurs propres) ; la jauge évite la moyenne nulle par rotation. |
| 24 | `XENO-HESTON-COV.pdf` | Pricing Heston noyau + Grecques $\nabla_Q \mathbb{E}_\beta[V] = \beta\,\mathrm{Cov}_\beta(K,V)$ en 1 passe | Classique (famille exp.) | **C-CORRIG** + **V-LIVE** | **Identité exacte** (`|FD - β·Cov| = 1.496e-11`), mais **biais noyau réel vs BS exact** à `N=20k, β=200` : prix `+6.4%`, Delta **`-12.6%`**. Prix headline `$7.408/$3.968/$11.532` sans source originale. |
| 25 | `XENO-KESSLER-ORBIT.pdf` | Conjonctions orbitales 10 époques (`30D`) via `UB_ball,L2` | Application propre | P-ONLY | Distance aux époques discrètes seulement (pas d'approche inter-pas). |
| 26 | `XENO-KNOT-B3.pdf` | Tresses Fibonacci $B_3$ ($SU(2)$), centre $\mathbb{Z}_2=\{\pm I\}$, Dinkelbach longueur | **Propre** (avec 1 redondance) | P-ONLY (`SU(d)` V-LIVE) | **Redondance math** : sur $SU(2)$, `Tr(U^m)` (`m=2..10`) est entièrement déterminé par `Tr(U)` (`m=1`) via Polynômes de Tchebychev $2T_m(\mathrm{Tr}(U)/2)$. Distinct des polynômes de Jones. |
| 27 | `XENO-METABOLIC-FBA.pdf` | Dinkelbach rendement `Prod/ATP` + élagage knockout exact $L_q[r] > 0$ | Application propre | P-ONLY | Uniquement pour interroger des ensembles pré-échantillonnés (LP gagne en linéaire). |
| 28 | `XENO-MPPI.pdf` | **Isometric Advantage Embedding** $[x_0, \sqrt{2\alpha(\Delta J+c)}]$ vs $[x_{\mathrm{now}}, 0]$ | **Astuce très élégante** | **V-LIVE** (identité `2.22e-16`) | Limité à $d \le 6\text{–}8$. L'audit interne réfute déjà la stabilisation pendule à 50 pas (`crosses 0`, oscille). |
| 29 | `XENO-RICCI-DIMENSION.pdf` | Estimateur LID bi-échelle $(\ln Z(\sigma_2)-\ln Z(\sigma_1))/\ln(\sigma_2/\sigma_1)$ | Classique (corrélation) | **C-CORRIG** + **V-LIVE** | `d=2→2.023, d=4→4.091, d=6(200k)→5.925`. **Sparsité confirmée** : en `d=8` à `s=(0.08,0.13)`, `d_hat=18.30` ; à `s=(0.40,0.50)`, biais de bord `6.766`. Footnote `†` vide ; pas de baseline vitesse dans le papier ; `KD-Quickselect` dégrade sur KV réel. |
| 30 | `XENO-SCHRÖDINGER-FLOW.pdf` | Débruiteur Tweedie exact + $\ln Z$ + $S = \ln W + \Delta E_{\text{avg}}$ + $N_{\text{eff}}(\sigma)$ | Classique appliqué proprement | **V-LIVE** (identité `S`: `8.88e-16`) | Synthétique uniquement ; dès que le bruit transverse (0.24) dépasse $\sigma$, l'ouverture sature à `1/16 = 6.25%` (et `16–100%` en port NumPy). |
| 31 | `XENO-SHANNON-RD.pdf` | Courbe Rate-Distortion ponctuelle via `O2` ($\gamma=1$) sur 1M mots-codes | Classique (Blahut-Arimoto) | P-ONLY | Égal au vrai $R(D)$ seulement en espérance si marginale uniforme ; `~100%` ouvert à bas $\beta$. |
| 32 | `XENO-SYNAPSE-LORA.pdf` | Synthèse LoRA `4×16` par `O2` sur 1M empreintes 32D sans backprop | Idée sympa | V-PARTIEL (via `TOP10-REPORT` E4/E10) | **Chiffres non reproduits** : `β* ≈ 1` (pas `40`), gain `4.9×–7.2×` (pas `19.6×`), latence **`4.9–9.0 s`** (pas `1.45 ms`), `~100%` chunks ouverts. |
| 33 | `XENOTRUEPAPER.pdf` | Codec BF16 dual (`v6` GPR-tANS + `Top7-3Bit` AVX2), algèbre bucket exacte, `phi_32`, `SO(2)` RoPE, `NaN`-safe, `rANS 2^48`, `Subbotin` | **Joyau n°1 (systèmes + arithmétique)** | **V-LIVE** (toutes identités clés OK) | Plafond roofline GEMV cold DRAM `1.05×` (max théorique `1.33×`) ; en L3 chaud, BF16 brut reste plus rapide ; `AR(2)` amplifie le bruit décorrélé (`1.73×` à $\pi/3$, `2.43×` à `w=0.15`). |
| 34 | `XPv4-EXACT-FACTORIZED-EVALUATION.pdf` *(== `papers/pdf/XPv4.pdf`)* | Papier français BB sur espaces factorisés non matérialisables (`320Q` chaîne 1D, `80Q-K4`, `60Q-K3`, `Tweedie-40`, `SU(4)-MITM-40`) | **Joyau n°2 (cadre unifié + honnêteté §7)** | **V-LIVE** (`SU(4)` op-norm `0` viol, $O(\epsilon^6)$, identités annexe A & `320Q` vérifiées) | Le bruit isotrope détruit l'élagage Minkowski (§6) ; `Z` complet non brute-forcé aux tailles astronomiques ; `SU(4)` sature à rayon racine `0.450`. |
| 35 | `Zero-Epoch Local Kernel Ridge Regression.pdf` | KRR local sur frontière `O2` (top-$k$) + classification spirales 64 classes | Classique (Bottou-Vapnik) | P-ONLY | Cap fixe `256` candidats dans le proto (note d'implémentation honnête). |
| 36 | `Zero-MCMC Exoplanet Transmission Retriev.pdf` | `Active-Mask AABB-L2` sur 1M spectres JWST (bandes `CH4` saturées) *(nb: p.2–4 fusionne le texte de `Repulsive Partition-Function Ascent` par erreur d'export !)* | Application propre | P-ONLY (borne V-LIVE) | Artefact d'assemblage PDF à nettoyer (`Paper 25` collé en p.2–4). |

*(Hors `papers/pdf/`, `papers/XPv4.md` est le papier anglais complet sur `XPv4` : `Theorems 1–4`, `Active-Mask`, `L3 320B`, `5` négatifs contrôlés — vérifié mathématiquement exact dans cette passe.)*

---

## 4. Inventaire exhaustif — Les 46 dépôts `xpv4-*` (`C:\Users\Yuri\Documents\xeno-repos\`)

### A. Noyau, matériel & précision (5 repos)

| Dépôt | Rôle | Statut vérifié |
|---|---|---|
| `xpv4-avx512` | Kernels `vpdpwssd` (AVX-512 VNNI) vs AVX2 vs scalaire | **V-LIVE Win** (AVX2 : `0/100 000` mismatch, `PASS`) ; AVX-512 exécuté en CI GitHub (`PASS`, débit 2–4× non encore mesuré). |
| `xpv4-cuda-d128` | Port CUDA `D=128` (`__dp4a`/atomicMax packé) + `hostsim.c` | Vérifié `T4 sm_75` (`0.594 ms`, `1.158%` ck, `PASS`) ; **`sm_121` DGX Spark non testé**. |
| `xpv4-d128` | Attention GQA `D=128`, `1M` clés, `INT4` tier-0, `CHUNK_SZ` | **V-LIVE WSL** (`13.1× / 22.0× / 17.7×`, `hits=1/1, 8/8, 16/16`, `min_cos=0.999414`, `ck=12882/90849/285678`, `299.25 MiB`). Fix `ck=1` exige `CHUNK_SZ=1`. |
| `xpv4-exact-vecdb` | Top-K exact (`D=64`, `1M`, `recall 100%`) | README vérifié (`107.9× / 85.5× / 18.4×`, `K=1/10/50`, `3.29×` RAM). |
| `xpv4-exact-vec-d128` | Top-K exact (`D=128`, `1M`, FP32 algebra) | README vérifié (`Recall@10=100%`, `0.098%` tokens, `0` viol). |

### B. Levées algébriques & certificats (16 repos)

| Dépôt | Domaine / Levée | Statut vérifié |
|---|---|---|
| `xpv4-qubo-verify` | Certificats d'optimalité QUBO `24Q..40Q` (Hölder) | **PATCHÉ + V-LIVE WSL** (`24Q..32Q MATCH` bit-exact, `36Q PROVEN OPTIMAL`, `81.7 ms` vs `10.4 s`). `40Q` documenté (`16.6 s` vs `153 s`). |
| `xpv4-ising-20q` | Ground state Ising frustré `2^20`, `B=8` | README vérifié (`1 188.6×`, `8/8` exact, `0.11%` ck). |
| `xpv4-quantum-d128` | Hypercube 20Q diagonal à `D=128` | README vérifié (GS exact `1/1`, **thermo approchée** `dF=0.315`). |
| `xpv4-rocs` | Tanimoto continu 3D via Dinkelbach (`63D+norm`) | **V-LIVE WSL** (`105.4×`, `1.797 ms`, `1` iter, `0.0244%` ck, `8/8` exact). |
| `xpv4-rocs-d128` | Idem `D=128` (`127+norm`) | README vérifié (`3` iters, `tau=1.0`, `0` viol). |
| `xpv4-sharpe` | Sharpe contraint via Dinkelbach (`63+sigma`) | **V-LIVE WSL** (`25.7×`, `7.283 ms`, `3` iters, `11.14%` ck, `8/8` exact). |
| `xpv4-sharpe-d128` | Idem `D=128` (`sigma = \|\|w\|\|`) | README vérifié (`3` iters, `0` viol ; modèle de risque simplifié). |
| `xpv4-crispr` | Off-target CRISPR `16-mer` bit-union AABB exact | **V-LIVE WSL** (`29.8×`, `0.318 ms`, `0.7868%` ck, bit-exact `0/1/2mm`). `Boltzmann_Risk` = borne inférieure seulement. |
| `xpv4-crispr-d128` | `32-mer` CRISPR `D=128` | README vérifié (`0.024%` ck, `0` viol, argmax exact). |
| `xpv4-shannon-map` | Décodage soft-MAP exact code `(64,20)` | **V-LIVE WSL** (40 frames : **`326.8×` @0dB / `174.2×` @1.5dB**, `40/40` exact, BER `16.75%→0.75%`). |
| `xpv4-shannon-d128` | Soft-MAP `(128,20)` à `D=128` | README vérifié (`1/65536` ck, `0` viol). |
| `xpv4-plato-telepathy` | Transfert cross-modèle Procrustes `64D` zéro-rebuild | README vérifié (`s=1.8500`, `cos A→B 0.999985`, `C 0.997358`, 2 bugs port corrigés). |
| `xpv4-plato-d128` | Transfert Procrustes Higham `D=128` (paramétrable) | **V-LIVE WSL** (`s=1.85000`, `orth_err=1.677e-12`, `adjoint_id_err=4.263e-14`, `cos=0.999992` vs `0.05946`). |
| `xpv4-fgt-63d` | Fast Gauss Transform `63D` + mean-shift | README vérifié (exact seulement avec rerank FP32 ; `DistToMode` ne décroît pas vers le centre planté). |
| `xpv4-fgt-d128` | Fast Gauss Transform `127D+norm` | README vérifié (`0.024%` ck, `0` viol). |
| `xpv4-kv-router` | Routage pages KV + résumé background `268 B` | README vérifié (`cos 0.9999` avec aiguille, **`0.926–0.944` diffus**). |

### C. Inférence LLM, mémoire associative, contrôle & signaux (17 repos)

| Dépôt | Rôle | Statut / Limite honnête |
|---|---|---|
| `xpv4-kvrouter-d128` | Routage exact top-8 pages KV `D=128` | README vérifié (`1.64%` pages, `14.3×`, `same_set=1`, synthétique). |
| `xpv4-moe-d128` | Routage exact top-64 tokens/expert `D=128` (seul CI GCC/Clang `xpv4-*`) | README vérifié (`8/8` exact, `8.4%` tokens, K-side synthétique). |
| `xpv4-hopfield-thermo` | Hopfield + oracle thermodynamique (`F, <E>, S`) | README vérifié (`2` bugs `expf(m-s)` et poids `w` corrigés ; `3.5×/15.3×` à $\beta=2,4$). |
| `xpv4-hopfield-d128` | Idem `D=128` | README vérifié (`dF=dE=dS=0.000000`, `0.024%` ck). |
| `xpv4-lattice-d128` | CVP `127D+norm` | README vérifié (`0.024%` ck, `0` viol ; modèle jouet). |
| `xpv4-lattice-sieve` | Pair-sieve `64D` (PAS de cryptanalyse) | README vérifié (`8/8`, `43–79%` ck, `4.4–7.8×`). |
| `xpv4-lattice-sieve-d128` | Idem `D=128` | README vérifié (`8/8`, dégénéré `0.00%` ck à `σ=0.1`). |
| `xpv4-policy-brain` | Contrôleur `1M` `(s,a)` + patch 1 chunk `103 µs` | README vérifié (écart `+2.99` vs `+2.48` dû à `int8` ; `-DXP_FP32_RERANK` restaure `+2.475`). |
| `xpv4-policy-d128` | Idem `D=128` (FP32 vs XPv4 vs int8) | README vérifié (compromis explicite élagage `16.7%` vs erreur centroïde `3.6e-5`). |
| `xpv4-reasoner-6hop` | Chaîne associative 6 sauts `1M` | README vérifié (`6/6`, **aucune transition de phase $\beta_c$** entre `3.5` et `5.5`). |
| `xpv4-reasoner-d128` | Idem `D=128` | README vérifié (`6/6`, `20.5%` ck ; pas de speedup revendiqué). |
| `xpv4-grain-audio` | Synthèse granulaire exact vs `16:1` | **V-LIVE Win** (`CHECK OK`, `0.72565` vs `0.08421`, `20.8%` vs `2.3%`, `774.6×` RT). |
| `xpv4-grain-audio-d128` | Idem `D=128` | **Négatif partiel** : `match=1`, `0.391%` ck, mais centroïde `cos=0.9926` ≥ exact `0.9878` (`1.00×`). |
| `xpv4-splat-ray` | Veronese-Plücker 10D, `1M` splats CPU | README vérifié (`17.7×`, `9.82%` ck, `45.81 dB` PSNR — approché via `int8`). |
| `xpv4-splatray-d128` | Idem plongé en `D=128` (118 zéros) | **Négatif élagage** : `41.1%` ck ouverts (dim effective 10). |
| `xpv4-sonar-3d` | SRP-PHAT 3D `1M` voxels | README vérifié (pic exact `0.00 m`, **postérieur Bayes faux `38–44 m`**). |
| `xpv4-sonar-d128` | Idem `D=128` (`120` actives) | **Négatif élagage** : `50.66%` ck ouverts (même en montant `DP/DC`). |

### D. Négatifs contrôlés & limites structurelles (8 repos)

| Dépôt | Résultat négatif honnête vérifié |
|---|---|
| `xpv4-coulomb` | `1/r` 3D (14 gaussiennes) : **`0.1×` (plus lent que `sqrt`)**, `99.75%` ck ouverts. |
| `xpv4-omp` | **V-LIVE WSL** : `BF-Match=8/8`, `1.7×`, `38.30%` ck, mais **support planté `1/8`**, `||r||_2=0.534` (cohérence Gabor `0.502 > 1/(2K-1)=0.067`). |
| `xpv4-omp-d128` | Idem `D=128` : `8/8` accord BF, **`0/8` support planté**. |
| `xpv4-symreg` | Recherche exacte (`18.7×`), mais à 25% de bruit la vraie loi est **rang `13/1M`** (`0/10` seeds). |
| `xpv4-symreg-d128` | Idem `D=128` (`9.3×`), vraie loi **rang `6 663/1M`**. |
| `xpv4-tristream-d128` | Top-32 dims = `67.06%` énergie, mais **`argmax_agree=0`**, `cos=0.4159`, `dlogZ=3.786`. |
| `xpv4-xenosort` | Gain `4.5×` à signal moyen (`6.00`), mais **`0.8×` (plus lent)** à signal fort (`14.70`). |
| `xpv4-xenosort-d128` | **V-LIVE WSL** : rayon `13.32→12.98` (`-2.5%`), **`100.000%` ck ouverts**, `138.6→153.9 ms`. |

---

## 5. Joyaux supplémentaires trouvés dans `core/` (à ne pas sous-estimer)

En auditant `C:\Users\Yuri\Documents\XENO-2765\core\exact\xeno_exact.c` :
- `xeno_exact_kulisch_dot_f32` : 512 buckets `__int128` propres (couvre tout produit FP32 sans débordement).
- `xeno_exact_welford_bucket_f32` : moyenne & variance **1-passe** exacte anti-annulation (`B1[256]`, `B2[256]`, garantit `Var ≥ 0`).
- `xeno_exact_freivalds_matvec_f61` : tire bien `r` uniformément dans $\mathbb{F}_{2^{61}-1}$ (contrairement à l'ancien Codex), `INT64_MIN`-safe.
- `xeno_exact_freivalds_conv1d_f61` : vérification $O(N)$ d'une convolution 1D par évaluation de Horner sur $\mathbb{F}_{2^{61}-1}$.
- `xeno_exact_freivalds_dist2_f61` : vérification $O(n_q n_k + (n_q+n_k)D)$ d'une matrice complète de distances quadratiques $D_{ij} = \|Q_i\|^2 + \|K_j\|^2 - 2\langle Q_i, K_j\rangle$ sur $\mathbb{F}_{2^{61}-1}$.

Et dans `core/xpv4/xeno_xpv4_scale.c:909-939` :
- Certificat rigoureux de masse Boltzmann tronquée `mob = mass_out_bound + n_excl_window * exp(-delta_cut)` et `logz_err_bound = log1p(mob / gl)`.

---

## 6. Dette restante / micro-correctifs non appliqués

1. **Les 12 corrigenda des 5 PDF** (`CORRIGENDUM-UPLOAD-2026-12-20.md`) : les PDF étant read-only, ils doivent être re-générés depuis leur source amont avant tout upload public (`40Q-1/2`, `RICCI-1/2/3`, `DP-1/2`, `BLIND-1/2/3`, `HESTON-1/2`), + retirer le collage `Paper 25` de `Zero-MCMC Exoplanet Transmission Retriev.pdf` p.2–4.
2. **`core/exact/xeno_exact.c:101-106`** : le commentaire annonce `High-to-low exact bucket fold` alors que la boucle parcourt `e = 0..511`, et une somme `double` entre buckets adjacents peut encore perdre en précision si deux exposants consécutifs s'annulent presque face à un troisième beaucoup plus petit (seule une propagation de retenue type Kulisch multi-mots garantit l'exactitude totale inter-exposants).
3. **`XENO-KNOT-B3.pdf`** : retirer `m=2..10` des "spectres de traces" ou noter qu'en $SU(2)$, `m=1` suffit.
4. **`XENO_UNIFIED_THEORY_CODEX.md` §2.8** : `x*(x^2+15)/(6*x^2+15)` est un approximant de Padé **`[3/2]`** (ordre $O(x^7)$), pas `[3/3]` (les autres sections prose non testées de §2.8 n'ont pas été retouchées).
5. **`xp_qubo_verify.c`** : nettoyer les 2 fonctions statiques inutilisées (`prepare_q`, `aligned_alloc64`) et re-vérifier `QUBO_40=1` quand le temps CPU le permet.
6. **Dette d'honnêteté héritée de `SYNERGIES-2026-12-24.md` §4** : `xeno-moe` (`0.93×` à chaud), `xeno-selfspec` (`0.48×` CPU), `xeno-quantum` (claim Grover 15Q sans code), `xeno-llamacpp Q6/Q8` (PPL explose — seul le sidecar lossless tient), `xeno-db` (`0.12–0.37×`, symbole mort `xenofs_pack_unified4k_bf16`).

---

## 7. Ce qu'on peut faire concrètement avec ce qu'on a (classé par impact / faisabilité)

### Priorité 1 — Produits à fort effet levier (briques déjà prouvées)
1. **Contexte 1M tokens sur machine locale (S1)** : assembler `xeno-kv` (71.38% lossless sur KV réel) + `xpv4-kvrouter-d128` (1.64% pages exact top-8) + runner sidecar `xeno-llamacpp`. **Point critique obligatoire (issu de `TOP10-REPORT` E1/E8) :** exposer **`ln Z`** dans l'API de routage pour supporter le **masque causal / fenêtre locale**, et garder **l'ordre temporel des tokens** (NE PAS utiliser `KD-Quickselect` sur KV réel !).
2. **Inférence / RAG privé et vérifiable (S2)** : triptyque unique — `scale-blinding` / `dual-blind` + `xeno_exact_freivalds_{matvec,conv1d,dist2}_f61` (sans tolérance, `1 - 2^-61`, **bien avec $r \sim \mathrm{Uniform}(\mathbb{F}_p)$ !**) + certificats Hölder (`xpv4-qubo-verify`) + `log1p(mob/gl)`. Documenter explicitement que la rotation `O(D)` (`BLIND-ISOMETRY`) est de l'obfuscation (fuite Gram), pas du chiffrement IND-CPA.
3. **Validation matérielle `DGX Spark (sm_121)` + mesure de débit `AVX-512 VNNI`** : exécuter `xpv4-cuda-d128` en `sm_121` avec sweep `CHUNK_SZ ∈ {16, 4, 1}`, et ajouter un mode benchmark au runner CI `xpv4-avx512` (l'exactitude `vpdpwssd` passe déjà, il ne manque que les GB/s mesurés).
4. **Upstream `xeno-zcomp` (Linux `zram`)** : le décodeur `v6` 100% GPR (`5×11+7=62≤64`, zéro `kernel_fpu_begin()`) est la pièce la plus directement vendable à l'extérieur. Il reste le mismatch CRC modversion + test sur distro réelle.

### Priorité 2 — Nouvelles expériences / contributions scientifiques publiables
5. **Note/papier court : « Exact Algebraic Retrieval & Certified Bounds »** : plutôt que 36 mini-PDF synthétiques dispersés, **consolider les 5 vrais résultats solides** en 1 papier irréprochable avec CI reproductible et négatifs honnêtes :
   - (a) `XPv4` bornes quantifiées `int16×int8` + `UB_ball,L2` + `Active-Mask` + `CHUNK_SZ` ;
   - (b) **Théorème $\mathbb{Z}_d$ sur $SU(d)$ à écart $O(\epsilon^6)$** + `MITM` norme d'opérateur (`SU(4)`, `SU(2)`) ;
   - (c) **Dinkelbach quadratique certifié** ($L_B^2$ et variante `SVD` disque complexe 2D, avec bornes de serrage) ;
   - (d) **`XENO-GIGA-1B` histogram softmax** + **`Bitbucket` Hamming pondéré restreint aux bits en désaccord** ($c_i \neq \mathrm{sgn}(Q_i)$) ;
   - (e) **Certificats QUBO `36Q/40Q` + `log1p(mob/gl)`** + négatifs honnêtes (`DP` impossibilité, `KD-Quickselect` KV réel, `D=128` SimHash, `Coulomb`).
6. **Compilateur quantique `SU(4)` / `B_3` exploitant $O(\epsilon^6)$** : ajouter la preuve analytique 5 lignes de l'annulation $\mathrm{Tr}(H)=0 \Rightarrow \delta\theta=O(\epsilon^3) \Rightarrow \text{perte } O(\epsilon^6)$, et remplacer `Tr(U^m)` (`m=1..10`) par `Tr(U)` seul dans `B_3` (ou utiliser les vraies traces de Jones si l'objectif est la topologie des nœuds).
7. **Moteur générique Dinkelbach + bornes quadratiques** : unifier `rocs`, `sharpe`, `crispr`, `acoustic-surgery`, `metabolic-fba`, et `hypocenter` dans **un seul header C99 paramétrique** supportant à la fois les dénominateurs affines et quadratiques (`||M K||^2`, avec option `SVD` pour petits rayons).
8. **Intégrer `INT4 Tier-0` + `Bitbucket` Hamming restreint sur un vrai corpus** : tester `GIGA-1B` (1 octet/vecteur + histogramme `256` bins) sur de vrais embeddings (`WikiText` / `OpenWebText` / `SIFT1M` / `Cohere`) face à `FAISS-IVF-PQ` (rappel, latence, RAM) — c'est le test qui manque à tous les PDF `XPv4` !
9. **Généraliser les certificats Hölder aux claims approximatifs (`S8`)** : appliquer la méthode de `xpv4-qubo-verify` et `log1p(mob/gl)` à `sonar-3d`, `policy-brain`, `quantum-d128` (`dF=0.315`), et `d128` (`cos`) pour borner formellement l'écart au lieu de dépendre d'heuristiques `DP/DC`.
10. **Piste système/démo rare (`S4` + `S3`)** : boot compressé `xeno-kernel` (UEFI) × `xeno-osfs` × `xeno-zcomp` ; et mémoire d'écran agent `xeno-video` (3.60% raw bit-exact) × `xeno-browser` × `xeno-jepa`.

### Ce qu'il ne vaut PAS la peine de poursuivre en l'état
- `KD-Quickselect` sur KV-caches Transformer post-RoPE (infirmé).
- `LID` comme prédicteur d'entropie/pruning d'attention (infirmé, `ρ=-0.048`).
- `XENO-SORT` / `TriStream` sur vecteurs denses isotropes `D=128` (infirmé).
- `Coulomb 1/r` 3D par sommes de gaussiennes (`0.1×`, plus lent que `sqrt`).
- `XPv4` en `L0` pour `OMP` sur dictionnaire Gabor surcomplet (cohérence tue la récupération, seul le *search* est exact).
- `Blind-Isometry` vendu comme "Zero-Overhead" ou "cryptographie" (c'est de l'obfuscation avec overhead `1.26×–19.2×` en `int8`).
- `XENO-DP-ORACLE` vendu comme "pruning accélère la DP" à $\varepsilon \le 8$ (prouvé impossible sur utilités bornées : `100%` ouvert).

---

## 8. Reproductibilité (commandes exécutées dans cette passe)

```bash
# 1. Vérification Python (10 suites indépendantes)
python C:\Users\Yuri\.gemini\antigravity\brain\796abab2-9c7b-43f2-b6b6-e20609cdcec3\scratch\verify_all_gems.py

# 2. Snippets corrigés du Codex (ASAN/UBSAN + -Werror, fails=0)
wsl -d XenoUbuntu bash -c 'g++ -O3 -std=c++17 -mavx2 -mfma -Wall -Wextra -Werror -fsanitize=address,undefined /mnt/c/Users/Yuri/.gemini/antigravity/brain/796abab2-9c7b-43f2-b6b6-e20609cdcec3/scratch/test_codex_fixes.cpp -o /tmp/test_codex_fixes && /tmp/test_codex_fixes'

# 3. xp_qubo_verify.c patché (24Q..36Q)
wsl -d XenoUbuntu bash -c 'gcc -O3 -Wall -Wextra -march=native -ffp-contract=off -fopenmp /mnt/c/Users/Yuri/Documents/xeno-repos/xpv4-qubo-verify/xp_qubo_verify.c -o /tmp/xp_qubo_verify_fixed -lm && /tmp/xp_qubo_verify_fixed'

# 4. Suite live xpv4-* (WSL + Windows)
#    rocs, sharpe, crispr, shannon-map (40 frames), plato-d128, xenosort-d128, omp, d128 (+TU xp512_d128.c),
#    avx512 (chemin AVX2 Windows MinGW), grain-audio (Windows MinGW).
```

---

## 9. Implémentations réelles ajoutées (2026-12-28, passe 2)

Toutes compilées avec **`-Wall -Wextra -Werror -fopenmp`**, **0 erreur ASAN/UBSAN**, validées aussi sous Windows MinGW `gcc 15.2.0` et en régression (`test_xeno_exact.c` : **PASS**).

| Fichier | Nouvelles APIs / Correctifs | Vérification live (WSL `-O3 -march=native`) |
|---|---|---|
| `core/exact/xeno_exact.h` & `xeno_exact.c` | `xeno_exact_kulisch_dot_f32` (repli exact 16 mots base $2^{48}$ anti-annulation adjacente) ; **`xeno_exact_kulisch_dot_f64`** (92 mots / `4 416` bits, flush périodique tous les `16 384` termes) ; **`xeno_exact_bf16_to_m61`**, **`xeno_exact_bf16_dot_m61`**, **`xeno_exact_freivalds_bf16_matvec_f61`** ($2^{134}$, $r \sim \mathrm{Uniform}(\mathbb{F}_p)$) | `f32` annulation adjacente : `err=0` · `f64` (`1e300²`, `DBL_MAX²`, `DBL_TRUE_MIN²`, `N=100 001` flush) : `err=0` · `BF16 Freivalds` : `honest=1`, **`200/200`** falsifications 1-bit détectées. |
| `core/xeno_algebraic_jewels.h` (nouveau, C99 pur) | `xeno_up_signsafe` / `xeno_down_signsafe` / `xeno_box_abs_lb` / `xeno_mat2_sigma_max` (SVD `2×2` fermée en 5 FLOPs) · **`xeno_quad_dinkelbach_bb`** (multi-organes, modes `SEP_BALL`, `DISK_SVD`, `COMBINED`) · **`xeno_su2_center_overlap`**, `xeno_su2_trace1`, `xeno_su2_chebyshev_trace` · **`xeno_su4_mitm_synthesize`** + **`xeno_su4_mitm_dinkelbach_tcount`** | **Multi-organes `N=65 536` (2 organes)** : `0/5 000` viol, exact `== BF #14303` (`ratio=427.4172`), `DISK_SVD` `3 539` blocs (`41.66 ms`) vs `SEP_BALL` `3 577` (`42.66 ms`) · **`SU(2)` Chebyshev** `max_err=4.30e-15` · **`SU(4)` $\mathbb{Z}_4$ $O(\epsilon^6)$** ratio `65.70×` · **`SU(4)` MITM `512×512`** : **`1/1 024` paire de blocs (`0.10%`)**, **`0.19 ms` vs BF `9.34 ms` (`49.2×`, ASAN `101.6×`, MinGW `67.6×`)**, `Fid=0.999988` · **`SU(4)` T-Count Pareto** : `(386,296)`, `T=2`, `0.24 ms`, exact `== BF`. |
| `tests/test_audit_jewels_2026.c` (nouveau) | Suite autonome complète + oracles FP64 / force brute | `PASS (fails=0)` sous WSL ASAN/UBSAN, WSL `-O3`, et Windows MinGW `-O3`. |
