# CI outputs r1_lid (J-13) + j15_blind_isometry (J-15) — runs verts 2026-12-20 04:03–04:05Z

Commit `01b64df` « bench: Actions results for r1_lid j15_blind_isometry » sur bahira/experiments main (run 04:03:39Z success, repeats=3, outputs `docs/bench/actions/{r1_lid,j15_blind_isometry}.run{1,2,3}.txt`).

## r1_lid (Levina-Bickel LID, Qwen2.5-0.5B hidden states, T=4096 K=10)
Reproductible run1..run3 (wall 19–24 s) : LID mean par layer min **2.46 (L24)** max **809.36 (L3**, médiane layer 2.16 — outlier à creuser), médiane globale **5.88** ; multi-k last layer k=5/10/20 → mean 3.02/2.46/2.26 stable décroissant ; « embedding dim 896 → LID far lower ». **Caveat inchangé** : estimateur Levina-Bickel k-NN ≠ estimateur Ricci dual-scale Gaussian partition du paper (`docs/RICCI_ESTIMATOR_GAP_2026-12-20.md`) — ce CI couvre l'expérience J-13 du feed, pas les chiffres paper Ricci (d̂ 1.99/3.97/5.97/7.62, OOD −173.81).

## j15_blind_isometry (real Qwen hidden states PCA 64D, N=1024)
Reproductible : **argmax identical under rotation True (2 == 2)** ; **UB_ball shift 8.41e-2 (rel 2.89e-8)** — pas 0.00e+00 au sens float, confirme que « 0.00e+00 bound shift » du paper est à re-qualifier ; **UB_box shift 12.3285 non-invariant attendu** ; **Procrustes recovery ||R_rec−R||=3.55e-12 cos=1.000000 → R recoverable**, confirme la boundary « obfuscation, pas IND-CPA ».
Couverture CI Blind : exactness argmax + boundary OK ; overhead/sélectivité (1.26×–19.2×, 3.136 vs 3.130 %) toujours non couvert — FIX titre/overhead inchangé.

## Conséquence verdicts
- Ricci-DIMENSION : le gap CI « aucun output commité » est **fermé pour J-13** (mais estimateur ≠ paper → paper FIX †/baseline/KD-caveat inchangé).
- Blind-Isometry : gap CI J-15 **fermé** (exactness+boundary verts) ; FIX titre/0.00e+00/|ΔlnZ|/|ΔE[V]| inchangé.
