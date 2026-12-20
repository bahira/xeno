# Re-run pré-upload XENO-MPPI — audit claim par claim (2026-12-20)

**Contexte :** préparation de `papers/XENO-MPPI.md` (+ `papers/pdf/XENO-MPPI.pdf`, exists, 318 033 o, 13/12) pour upload public (alphaxiv).
Audit précédent : `docs/research/PAPERS_MATH_JEWELS_AUDIT.md` L144 (joyau M-III « paper-only ») et matrice M-III L155.
**Machine du re-run :** Windows 10 x64, Intel i7-7660U (Famille 6 Modèle 142), `C:\Python310\python.exe` 3.10, NumPy 2.2.6, MinGW GCC 15.2.0 dispo. **Aucun fichier du repo modifié** ; benches copiés dans `C:\Users\Yuri\AppData\Local\Temp\opencode\mppi_rerun/`.

Verdicts uniquement sur ce qui a été **exécuté ou lu** ; chaque verdict cite sa source. NON-RERUNABLE = code/bench/matériel absent sur cette machine (GPU/Colab/Linux-only/toolchain).

---

## 1. Re-runs lancés (stdout capturé)

| # | Commande | Résultat clé |
|---|---|---|
| R1 | `C:\Python310\python.exe scripts/xeno_mppi_pendulum.py` | N=65536, 4096 chunks ; `u_pruned`==`u_brute` à **5.7e-15 / 9.2e-16 / 8.9e-16 / 8.9e-16**, chunks ouverts **3.17–4.98 %**, closed loop 50 pas θ **+2.350 → −1.665 rad**, min\|θ\|=0.0173 (croise 0), **93.3 ms/pas** |
| R2 | `C:\Python310\python.exe usecases/xeno_spear/verify_spear.py` | Pendule gains expédiés kp=1.7222 kd=8.0402 : **116/260** états convergés à T=8 s (README `usecases/xeno_spear/README.md` L38 : 116/260 @8 s, 140/260 @40 s, **58 états loin**) ; Cardano f32 max err **1.456e-05** vs papier 1.696e-13 (README L18 idem) |
| R3 | benchA_klqr_fd.py (temp) | **K_LQR = ∇_x u\* = +β Cov_p(u0,x0) : REPRODUIT** — FD vs formule-code max \|grad−K\| = **5.69e-10** ; formule-code vs βCov **≤1.24e-13** sur 5 états |
| R4 | benchB_splitbound.py (temp) | **Split-Bound UB_hybrid : 0 violation / 15360** contrôles bloc×query (α balayé [0.01, 0.5] sur arbre construit en α0=0.05, **0 rebuild**) ; u\* pruned-vs-brute max err **2.61e-13** ; borne lâche : garde un sur-ensemble (58/60 mismatch vs cutoff exact, superset sûr) |
| R5 | benchC_lqr_zoh.py (temp) | Protocole propre (BVH 1 kHz, contrôle 100 kHz, erreur de commande vs BVH exact au sous-pas) : RMS err **ZOH 1.04e-2 vs LQR 4.2e-4 → ratio 24.7×**, mean\|err\| **28.2×** |
| R6 | benchD_cl60.py (temp) | Boucle fermée 60 pas repo-port depuis (+2.35,−1.8) : final **(−1.9914 rad, −0.2530 rad/s)** ; Joyau III RK4 claim (−0.6581, −0.2344) |

R1 confirme exactement `docs/goal/RESULTS.md` §M3 L39–51 (mêmes chiffres : 5.7e-15, 3.17 %, θ 2.350→−1.665, min\|θ\| 0.0173 ; ms/pas machine ici 93.3 vs 52 documentés).

---

## 2. Table claim / verdict (paper `papers/XENO-MPPI.md`)

| # | Claim (source paper : ligne) | Verdict | Preuve |
|---|---|---|---|
| P1 | Contrôleur CPU exact boucle fermée **333–6 186 Hz** sur N=2²⁰=1 048 576 rollouts RK4 pré-intégrés (abstract L6-18 ; §4 L1386-1461 ; conclusion L1553) | **NON-RERUNABLE** | Bench C/OpenMP absent du repo (grep `mppi` *.c → seulement `xl/parity_driver.c` N=256 et kernels XL N=256) ; matériel réclamé Linux 8-core AVX2 GCC 12.2.0 `-O3 -march=native -ffp-contract=off -fopenmp`, 2.0 GiB RAM — machine Windows/Intel ici |
| P2 | Table §4 : broad-kernel **2.999 ms/pas (333 Hz, 3.454 % chunks, min 0.78 ms)** ; sharp β=180 **0.598 ms (1 672 Hz, 0.646 % = 423/65 536)** et **0.162 ms (6 186 Hz, 3.156 % = 2 068/65 536)** | **NON-RERUNABLE** (timings C/OpenMP Linux) ; **fréquences/chunk-counts arithmétique cohérente** (423/65536=0.6456 %, 2068/65536=3.156 %) | Même bench absent ; `papers/XENO-MPPI.md` L1448-1461 |
| P3 | Offline build 1 048 576 rollouts + BVH bounds = **1 748.38 ms** sur 8 cœurs (L1461) | **NON-RERUNABLE** | idem ; port Python mono-cœur N=2¹⁶ build 94.9 s (R1) — non comparable |
| P4 | « verified memory-safe (-fsanitize=address,undefined, rc = 0) » GCC 12.2.0 Linux (L1386) | **NON-RERUNABLE** | Toolchain Linux GCC12 absent ; bench C absent du repo |
| P5 | Pruning BVH e⁻²⁸ élimine **96.5 %–99.35 %** des rollouts/cycle, « zero approximation error beyond machine-precision tail truncation » (L378, L1331-1345) | **REPRODUIT (exactitude)** / **efficacité NON REPRODUITE à l'échelle du port** | Exactitude : R1 1e-15 pruned==brute ; R4 u\* err 2.6e-13 (< e⁻²⁸·échelle). Efficacité : port ouvre **3.17–4.98 %** chunks même état (+2.35,−1.8) vs papier 0.646 % ; docs/goal/RESULTS.md L29-33 & L48-51 documentent déjà l'écart (arbre médian-split lâche, N 16× plus petit) |
| P6 | Embedding isométrique : une seule Softmax euclidienne γ=1 = couplage locality + Boltzmann exact (abstract L113-162, §3.1 L1035-1084) | **REPRODUIT** | R1 : u pruned == brute Boltzmann mean à 1e-15 sur 4 états ; docs/goal/RESULTS.md M3 L48 |
| P7 | Closed-loop sharp β=180 Reference : **« Stabilized »** (table L1454) | **REFUTE / NON REPRODUIT** | R1 : 50 pas depuis (+2.35,−1.8) θ→−1.665 rad, min\|θ\| 0.0173 : **croise zéro mais ne se stabilise pas** ; docs/goal M3 L49-51 idem (« swing crosses zero but does not settle »). Papier lui-même L1460 : 50-step verification final **−0.3247 rad « crossed 0 »** = non stabilisé à 50 pas |
| P8 | Table final states : broad **1.1599 rad (transient)** ; sharp ref **Stabilized** ; 50-step **−0.3247 rad** (L1448-1461) | **NON REPRODUIT (réalisation-dépendant)** | R1 port 50 pas : **−1.665 rad** ≠ −0.3247 ; RNG/seed du bench C non publié → chiffres non reproductibles bit-à-bit ; docs M3 note ~100× latence Python vs C |
| P9 | « prunes … e⁻²⁸ ≈ 6.9e-13 par rollout » (L1331-1344), η=1+10⁻⁵ (L1180), 4 096 Super-Pages ×256 / 65 536 Chunks ×16 (L1107-1111) | **REPRODUIT (arithmétique/structure)** | 2²⁰=4096·256=65536·16 ✓ ; e⁻²⁸=6.9e-13 ✓ ; R4 borne avec η=1+1e-5 sound |
| P10 | Régime d≤6–8 sépare indexing offline dense vs online GPU MPPI (§5 L1486-1522) | **NON-RERUNABLE (analytic scope, pas de bench dans repo)** | Aucun bench dimensionnel dans repo ; claim de cadrage, pas de chiffre re-runnable |
| P11 | Broad-kernel row : config (β, α) non spécifiée dans le papier (L1448) | **NON-RERUNABLE** | Paramètres broad-kernel absents → irreproductible tel quel |

---

## 3. Table claim / verdict — Joyau III monographie (audit M-III, L144/L155)

Sources : `monographie.html` L1391-1425, combo L1227 ; audit L144.

| # | Claim | Verdict | Preuve |
|---|---|---|---|
| J1 | Surrogate SPEAR O(1) rollouts RK4 : build **56.19 ms → 3.75 ms (15.0× réel, 32.9× ALU)** ; Fast Slot 34 ALU R²_holdout **0.96901** OOD **0.93017** ; Precise 45 ALU R²_holdout **0.99897** RMSE 0.166 OOD **0.99547** ; cert « R² OOD 0.99547 • 0 viol. » | **NON-RERUNABLE** | Formule/coefficients du surrogate **absents du repo** (grep 0.96901/0.99897/3.75 ms/56.19 → monographie.html seulement) ; MCP `spear-kernels` registry `damped_pendulum` = autre cible (état terminal vs **Euler-Cromer 60 pas**, speedup 32.6×, cost 46/21 ALU, formule mono-var t) ≠ surrogate RK4-10-pas Joyau III → ne peut servir de proxy |
| J2 | `UB_hybrid(B) = −β/2 dmin(x_now,B)² + UB_box(−βα(t), B_J)` **(0 rebuild quand α(t) varie)** ; Split-Bound **0 violation** (L1405, L1421) | **REPRODUIT (structure + soundness)** | R4 : arbre α0=0.05 réutilisé pour α∈[0.01,0.5] : **0/15360 violations** borne ≥ max_t s_t ; pruning sûr u\* err 2.6e-13. Limite mesurée : borne lâche (sur-ensemble de chunks gardés 58/60 vs cutoff exact) — « 0 violation » = soundness ✓, pas « tightness » |
| J3 | `K_LQR = ∇_x u\*(x) = +β Cov_p(u0, x0)` ⇒ `u(x) = u\* + K_LQR(x−x_now)` (L1406-1407) | **REPRODUIT (identité exacte)** | R3 benchA : FD ∇u\* == formule-code K_lqr (L1413-1414) max 5.7e-10 (bruit FD) ; formule-code == βCov_p ≤1.2e-13. Dérivation algébrique : ∂u\*/∂x = +β Cov_p(u0,x0) compte tenu de ∂s_t/∂x=−β(x−x0,t) |
| J4 | **Gain LQR 100 kHz « 10.4× plus précis que ZOH »** (L1400, L1421 ; audit L144 titre) | **PARTIEL — direction REPRODUIT, facteur 10.4× NON REPRODUIT** | R5 benchC protocole propre (BVH 1 kHz + interp 100 kHz, erreur vs BVH exact au sous-pas) : LQR **24.7×** (RMS) / **28.2×** (mean\|err\|) plus précis que ZOH. Protocole exact du papier (bench, métrique, th_ref) absent du repo → le facteur 10.4× n'est ni confirmé ni infirmé chiffre-à-chiffre |
| J5 | Boucle fermée 60 pas : surrogate converge **(−0.6026, −0.1028)** vs RK4 **(−0.6581, −0.2344)** (L1399, L1421) | **NON-RERUNABLE (surrogate absent) ; côté RK4 NON REPRODUIT tel quel** | R6 benchD repo-port 60 pas depuis (+2.35,−1.8) : **(−1.99, −0.25)** ≠ (−0.6581,−0.2344) ; état initial/cost/variant Joyau III non spécifiés dans repo → chiffres non reproductibles |
| J6 | Split-Bound 0 viol. boucle fermée ; LQR 100 kHz dans combo (L1227, L1421) | cf J2/J4 | — |
| J7 | « Surrogat RK4 34–45 ALU (15× build) » audit L144 col. Équation | **NON-RERUNABLE** | cf J1 |

---

## 4. Falsification adjacente confirmée (audit L186)

- `usecases/xeno_spear/verify_spear.py` pendule, gains expédiés **kp=1.7222, kd=8.0402** : re-run R2 → **116/260** convergés à T=8 s. README L25-46 : Vdot = θdot(5.11 sinθ − 32.16 θdot) **pas ≤ 0 partout** (papier prouvait avec u=−(3.0 sinθ+1.6 θdot), Vdot=−6.4 θdot²≤0) ; à 40 s **140/260**, **58 états loin**, certains \|θdot\| jusqu'à 8 depuis 3 → **REFUTE (gains non globalement stabilisants)**. ⚠️ Ceci concerne le contrôleur **GROUNDED-SPEAR** (`usecases/xeno_spear`), **pas** le contrôleur XENO-MPPI du paper — mais le paper XENO-MPPI ne doit pas s'appuyer sur ces gains (P7 déjà REFUTE pour « Stabilized »).
- Cardano f32 : **1.456e-05** vs papier 1.696e-13 (sous résolution f32) — hors scope MPPI, rappel README L18.

---

## 5. Delta : ce qui doit changer dans le paper avant upload public

1. **« Stabilized » (sharp reference, table L1454)** : retirer ou reformuler (« oscille autour de zéro, croise 0 à 50 pas ») — le port repo (R1, docs/goal M3) montre croisement sans stabilisation à 50 pas ; le papier lui-même note « crossed 0 » pour la row 50-step.
2. **Chiffres de timing/fréquences (333–6 186 Hz, 2.999/0.162–0.598 ms, build 1748.38 ms, ASAN/UBSAN Linux GCC 12.2.0 8-core AVX2)** : garder **uniquement avec le profil machine exact** ; bench C/OpenMP absent du repo → tout lecteur alphaxiv ne peut re-run ; risque de contestation. Idem « 96.5–99.35 % pruned / 0.65–3.16 % chunks » : non reproduit à l'échelle port (3–5 % chunks, tree-dépendant) → ajouter la dépendance à la construction de l'arbre ou re-run C avant upload.
3. **Rows final-states (−0.3247, 1.1599, Stabilized)** : seed/RNG du bench non publié → chiffres non reproductibles ; soit publier le bench+seed, soit les retirer des headline.
4. **Joyau III / monographie (hors paper md mais cité audit M-III)** : surrogate RK4 (J1/J7), closed-loop 60 pas (J5), **10.4× LQR** (J4) : coefficients/bench absents → **avant upload, soit attacher le surrogate + bench de reproduction, soit rétracter ces chiffres** ; l'identité K_LQR=+βCov_p et la soundness Split-Bound 0-rebuild sont elles **reproduites** (R3/R4) et peuvent rester.
5. **Pas de dépendance aux gains GROUNDED-SPEAR kp=1.7222/kd=8.0402** dans XENO-MPPI (réfutés, §4).
6. `papers/pdf/XENO-MPPI.pdf` : exists (13/12, 318 033 o) ; **non différencié vs md dans cet audit** (bibliographie vérifiée L1559 du md).

## 6. Non re-runnable sur cette machine (résumé)

GPU/Colab (aucun claim MPPI GPU dans ce paper), Linux GCC12 ASAN/UBSAN 8-core AVX2, bench C/OpenMP 1M rollouts absent, surrogate SPEAR coefficients absents. Rien de destructeur exécuté ; benches de re-run dans temp `mppi_rerun/` (benchA/B/C/D + commandes R1/R2 repo, stdout ci-dessus).
