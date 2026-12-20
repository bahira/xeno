# P0 code fixes + P4 exécutables localement — rapport 2026-12-20

**Date:** 2026-12-20 · **Chantier:** P0 côté code/tests + P4 items exécutables localement (correctifs papers texte PDF-only → corrigenda à la place).
**Payload atomique:** `{status: OK, evidence_ref: docs/P0_CODE_FIXES_2026-12-20.md (+ docs/RICCI_BASELINE_BRUTE_FORCE_2026-12-20.md, docs/RICCI_ESTIMATOR_GAP_2026-12-20.md, papers/pdf/CORRIGENDUM-UPLOAD-2026-12-20.md), delta: 5 items, residual_risk: voir §6}`.
Rien n'a été poussé GitHub (aucune commande push exécutée); arbre de travail local uniquement.

---

## 1. 40Q logZ — borne de masse tronquée publiée (P0.1) — FAIT, CTest vert

**Correctif exigé** (plan P0.1): fenêtre `Et<=E_best+margin_E` (`core/xpv4/xeno_xpv4_scale.c:882` pré-édition) tronque la queue Boltzmann pour logZ. Deux options admises: publier borne de masse tronquée OU désactiver élagage Gibbs par défaut pour logZ. **Option choisie: borne supérieure publiée** (première option listée; préserve l'élagage et la vitesse, et rend le claim scorable au lieu de le désactiver). Full-Gibbs reste disponible et vérifié (ci-dessous).

### Changements code (`core/xpv4/xeno_xpv4_scale.c`, `core/xpv4/xeno_xpv4_scale.h`)
1. **Fenêtre gelée** pour pass 1: `E_ref = E_best` capturé au début de chaque pass; le test d'accumulation Gibbs passe de `Et <= E_best + margin_E` (variable, pouvait rétrécir mid-pass-1) à `Et <= e_cut` (bord de fenêtre figé = `E_best+margin_E` évalué une fois au début du pass 1). Tous les états exclus ont alors `sc < gm0 − delta_cut ≤ gm − delta_cut` **rigoureusement** (gm monotone croissant), indépendamment des mises à jour `E_best` du pass 1.
2. **Borne de masse exclue** accumulée pendant pass 1, par région de pruning (macro / super-page / chunk, disjoints et couvrants: un pruning au niveau N compte exactement les états du sous-arbre, sans double-compte) + états hors fenêtre dans les chunks ouverts comptés un par un (`n_excl_window`):
   - région prunée: `countA·countB·exp(β(E_ref−lb_region))` (lb sound ≤ tout Et de la région → majorant de `Σ exp(sc−gm0)`);
   - états hors fenêtre: chacun `< exp(−delta_cut)` rel. gm0 → `n_excl·exp(−delta_cut)`.
3. **Borne publiée** `out_res->logz_err_bound = log1p(mob/gl)` (champ nouveau `double logz_err_bound` dans `xeno_kronecker_res_t`): **`logZ_true ∈ [log_z, log_z + logz_err_bound]`** rigoureux (unilatéral, borne sup de l'erreur par troncature). Full-Gibbs `delta_cut = DBL_MAX` → `mob=0` → bound `0.0`, toutes paires ouvertes.
4. Header API re-scopé: commentaire `xeno_kronecker_ising_solve` porte le caveat logZ-fenêtré + bound + full-Gibbs `DBL_MAX`.

### Changements tests (`tests/test_xpv4_unprecedented.c`)
- **Part B 28Q/36Q**: le CHECK faible `:313` (`>99% pruned only, aucun oracle 36Q`) devient `rc==0 && prune>99% && logz_err_bound >= 0 && isfinite && < 1.0` + affichage de la borne. **Borne mesurée: 28Q 5.863e-02, 36Q 7.301e-01** (mêmes E_min/logZ qu'avant le correctif: 28Q `E_min=-30.288986 logZ=91.8917`, 36Q `E_min=-36.193199 logZ=111.2113`, pruned 99.9975%/99.9999% inchangés).
- **Part A 18Q**: CHECK `zerr <= res.logz_err_bound + 1e-12` ajouté — **auto-vérification de la borne contre l'oracle brute-force** (erreur réelle 5.96e-07 ≤ borne publiée; contre-test minimal qui casserait la borne si elle était sous-estimée).
- **Part C nouveau — full-Gibbs 24q err=0 re-runnable localement** (j33 24q CI: Gibbs 100% paires ouvertes lnZ err=0 → reproductible): instance 12+12 β=4.0 (famille papier ln Z(4.0)), brute-force 2^24 exhaustif vs solve `delta_cut=DBL_MAX`. **Mesuré: `E_min err=0.00e+00, logZ err=4.26e-14, bound=0.0e+00, pairs 65536/65536`** (CHECK tol zerr<1e-9, bound==0, all pairs open). Reproduit le constat j33: full-Gibbs seul donne lnZ exact.
- `#include <float.h>` ajouté (DBL_MAX).

### CTest
`ctest -R unprecedented` dans `build-win`: **Passed (100%)**; build complet `build-win` + `build-werror` propres (werror: aucune warning). Tests non construits (`xpv4_topk_i8_exactness` etc. Not Run) pré-existants (binaires absents de la config, inchangés). Test #7 `xpv4_codex_v8_verification` Passed.

---

## 2. Ricci baseline brute-force (P0.2) — FAIT (workstream dédié)

`docs/RICCI_BASELINE_BRUTE_FORCE_2026-12-20.md` écrit. Résumé vérifié:
- Paper `XENO-RICCI-DIMENSION.pdf` extrait (pypdf, read-only): claims vitesse 6.48–7.36 ms/query dual @ N=1 048 576 64D, chunks 20.96–25.00 %, OOD void lnZ(s1)=−173.81 en 3.01 ms; moteur correspondant `xpv4_ricci_lid_f64` = 2× `xpv4_fgt_query_logkde` delta_cut=20, test #16 `tests/test_xpv4_codex_v8.c:1090-1130` CHECK lâche (ms/chunks/6D-8D non assertés).
- `exp3/science/r1_lid.py` **mesure Levina-Bickel LID Qwen, PAS Ricci brute-force** → CI dispatch `bench.yml` **NON lancé au nom de Ricci** (règle respectée; aucun script Ricci brute-force dans exp3).
- Baseline mesurée localement (<10 min): scan intégral paper-scale **344–452 ms/bandwidth, 690–903 ms/query dual** vs moteur élagué local **134–354 ms/query dual @ chunks 21.5–25.0 %** (fraction papier reproduite), ratio brute/pruned **2.4–6.7×**, lnZ engine == brute bit-stable. Claim absolu 6.48–7.36 ms **non reproductible localement** (machine i7-7660U 2C/4T Windows gcc15.2 vs paper C/Linux 8-core GCC12, écart ~20–40×) → à publier avec fingerprint machine + baseline nommée.

## 3. Corrigenda 4 FIX papers (P0) — FAIT, aucun PDF modifié

`papers/pdf/CORRIGENDUM-UPLOAD-2026-12-20.md` écrit: **10 corrigenda** — 40Q 2 · Ricci 3 · DP-Oracle 2 · Blind 3, chacun: paper / claim réfuté ou à scoper (citation `p<page>L<ligne>`) / correctif exact fichier:ligne papier / preuve crosscheck chemin:ligne. **Aucun PDF touché** (read-only vérifié). Accompagnement: ligne jewel #7 de `docs/research/PAPERS_PDF_42_JEWELS_AUDIT.md` scopée « log Z exact verified only ≤18Q » (exigé par `JEWELS_CROSSCHECK_SCALE_2026-12-20.md` §3 avant publication).

## 4. P4.3 Estimator Ricci vs Levina-Bickel — FAIT (documenté, RIEN modifié)

`docs/RICCI_ESTIMATOR_GAP_2026-12-20.md` écrit: script `exp3/science/r1_lid.py:27-38` = Levina-Bickel k-NN MLE `m̂=(k−1)/Σ ln(T_k/T_j)` k=10 vs paper/spec Ricci = dual-scale Gaussian partition `d̂=(lnZ(σ2)−lnZ(σ1))/(lnσ2−lnσ1)` σ1=0.08<σ2=0.13 via XPv4 FGT/KD-Quickselect; substitution portée par `exp3:docs/feed.json:297-306` (J-13 scope reduction :302); chiffres paper non couverts listés; correctif minimal recommandé (B) scope feed status done→scoped d'abord, (A) Ricci exact repo C `xpv4_ricci_lid_f64` non câblé à exp3/science; AUCUN script Ricci exact dans exp3. Script et paper non modifiés.

## 5. P4.2 Machine fingerprint root papers md — FAIT

Profil machine minimal ajouté dans header evidence **si absent** (vérifié absent avant): `papers/XENOTRUEPAPER.md` L8 (8-core x86_64 AVX2/BMI2/FMA, Linux, GCC 12.2.0, Dec 2026) et `papers/XPv4.md` L22 (+ Haswell 8 MiB L3, T4 sm_75 CUDA 13.0). Modèle = bench-data runner profile (`.github/workflows/bench.yml` machine.txt). Root papers seulement (XENOTRUEPAPER.md, XPv4.md); grep post-édition = 1 bloc/paper, pas de duplication. Aucun PDF touché.

---

## Fichiers (working tree, workstreams de ce chantier)
- `core/xpv4/xeno_xpv4_scale.c`, `core/xpv4/xeno_xpv4_scale.h` (item 1)
- `tests/test_xpv4_unprecedented.c` (item 1)
- `papers/pdf/CORRIGENDUM-UPLOAD-2026-12-20.md` (item 3, nouveau)
- `docs/RICCI_BASELINE_BRUTE_FORCE_2026-12-20.md` (item 2, nouveau)
- `docs/RICCI_ESTIMATOR_GAP_2026-12-20.md` (item 4, nouveau)
- `papers/XENOTRUEPAPER.md`, `papers/XPv4.md` (item 5)
- `docs/research/PAPERS_PDF_42_JEWELS_AUDIT.md` (scoping jewel #7 exigé par l'audit amont)
- **Pré-existants sales avant ce chantier (autres workstreams, NON touchés par nous):** `.github/workflows/bench.yml`, `.github/workflows/ci.yml`, `core/bf16/xeno_loopkv_v2.c`, `benchmarks/validate_kv_rank_qwen.py`, `docs/research/PAPERS_MATH_JEWELS_AUDIT.md`, `papers/XENO-MPPI.*`, `papers/XENO-SCHRÖDINGER-FLOW.*`, `real-kv-validation/test_xpv4_rotation.py`, `scripts/bench_regression.py`, `tests/test_xeno_exact.c`, untracked docs/scripts divers. PDF sales (MPPI/SCHRÖDINGER) constatés avant notre passage.

## Résidu / risques
- Borne 36Q = 7.3e-01 (28Q 5.9e-02): publiée mais lâche à grande échelle; le claim paper « logZ exact avec élagage » reste à scoper via corrigendum (full-Gibbs ou bound), β=4 J-33 réfutation inchangée.
- Part B CHECK `< 1.0` sur la borne: valeur déterministe instance-dépendante (5.9e-02/7.3e-01 ici); si instance CI changeait, le seuil est à re-calibrer (borne reste assertée ≥0/finie).
- Corrigenda citent la couche texte pypdf: formules-images non OCRables (Ricci † partiel, Blind ΔlnZ/ΔE[V], équations 40Q) — correctifs fichier:ligne papier à appliquer par l'agent amont selon le corrigendum.
- Timings machine-dépendants (laptop ±40 %); fingerprint machine paper = Dec 2026 consolidé, run-dates exacts par paper non publiés dans le repo (P4.2 « publier bench+profile » reste ouvert).
