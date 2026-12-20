# Écart estimateur : script `science/r1_lid.py` (Levina-Bickel) vs paper XENO-RICCI-DIMENSION (dual-scale Gaussian partition) — P4.3

**Date :** 2026-12-20 · **Périmètre :** réconciliation script/paper avant upload Ricci (plan `docs/IMPROVEMENT_PLAN_FROM_AUDITS_2026-12-20.md:34`, P4.3).
**Règle :** rien modifié ailleurs (repo XENO-2765 et clone exp3 lus seuls) ; correctif documenté, non appliqué.

Convention preuve : `exp3:science/r1_lid.py:NN` = clone lecture `C:\Users\Yuri\AppData\Local\Temp\opencode\exp3` ; `paper p.X:NN` = page X de `papers/pdf/XENO-RICCI-DIMENSION.pdf`, ligne NN de mon extraction pypdf (`C:\Users\Yuri\AppData\Local\Temp\opencode\ricci_extract/paper.txt`) ; `spec:NN` = `C:\Users\Yuri\Desktop\PROMPTS\XENO-RICCI-DIMENSION.md` (formules-images du PDF non OCRisables, `docs/research/JEWELS_CROSSCHECK_FINANCE_2026-12-20.md:159` ; la spec texte porte les mêmes formules).

---

## 1. Estimateur implémenté par `exp3:science/r1_lid.py` — Levina-Bickel k-NN MLE

Fichier `exp3:science/r1_lid.py` (55 lignes). Docstring :3-4 « Levina-Bickel MLE … ratio of the k-th neighbor distance to each nearer neighbor ».

Implémentation exacte (`levina_bickel(X, k=K)` aux :27-38) :

- distances euclidiennes **brutes par paires** : `D = sq[:,None]+sq[None,:]-2(X@X.T)` (:29-30), diagonale `inf` (:31, soi exclu), sqrt (:32), **tri par ligne** (:33) ;
- `r = D[:, :k]` : les k plus proches voisins ; `T_k = r[:, k-1]` (:34, floor `1e-12` sur les dupes) ;
- ratios `logs = ln(T_k / T_j)`, **j = 1..k−1** voisins 1-based (:35 : `r[:,k-1][:,None]/r[:,:k-1]`) ;
- `denom = Σ_{j=1}^{k-1} ln(T_k/T_j)` (:36) ; `m = (k−1)/denom` (:37), NaN si denom ≤ 0 ;
- agrégation : **moyenne et médiane par point** (:38, `np.nanmean`/`np.nanmedian`) ;

soit, par point :

```
m̂_LB(x) = (k−1) / Σ_{j=1}^{k−1} ln( T_k(x) / T_j(x) )   =  [ (1/(k−1)) Σ_{j=1}^{k−1} ln(T_k/T_j) ]^{-1}
```

c'est le MLE Levina-Bickel [ref paper:103-104, NeurIPS 17:777-784] : statistiques d'ordre des k distances aux k-NN, k=10 par défaut (:13 `T,K = 4096,10`), sweep **k ∈ {5,10,20} couche dernière seulement** (:14, :51-54), dédoublonnage `np.unique(axis=0)` **avant** le MLE (:43, :51), texte 80× répété, Qwen2.5-0.5B états cachés par couche (:18-24). Voisinage = **k-NN euclidiens parmi le nuage lui-même (soi exclu), nuage dédupliqué**.

Chiffres livrés (J-13) : LID 809.33 (L3) → 2.46 (L24), médiane 5.88, 1921 tokens, dim 896 (`exp3:docs/feed.json:301` ; `exp3:docs/J-batch10-partial-completion.md:22-25` : k=5/10/20 dernière couche 3.02/2.46/2.26 moyenne).

## 2. Estimateur revendiqué par le paper `papers/pdf/XENO-RICCI-DIMENSION.pdf` — dual-scale Gaussian partition

Formules (images dans le PDF p.1:15-17, p.2:44-45 ; texte identique `spec:12-14,30-35`) :

```
Z(σ,x) = Σ_{t=0}^{N-1} exp( −||x − K_t||₂² / (2σ²) )          (spec:12 ; noyau vérifié repo `core/xpv4/xeno_xpv4.h:164-165`, `.c:1110`)
d̂(x)  = ( ln Z(σ₂,x) − ln Z(σ₁,x) ) / ( ln σ₂ − ln σ₁ )  →  d   (spec:13, paper p.2:34)
```

- **deux évaluations** de la partition gaussienne isométrique de XPv4 `ln Z(σ,x)` à **bandes passantes voisines σ₁ < σ₂** (abstract p.1:15-17) ; dérivation : `Z ≈ ρ(x)(2π)^{d/2}σ^d` annule ρ et (2π)^{d/2} par différence de log à deux échelles (paper p.2:41-45, spec:30-35) ;
- σ₁ = **0.08**, σ₂ = **0.13** (`spec:41`, paper p.2 table) ; fenêtre requise δ_nn ≪ σ₁ < σ₂ ≪ R_curv (paper p.2:42-43, spec:30,53) ;
- OOD : `ln Z(σ₁,x)` indicateur log-densité, collapse `ln Z(s1) = −173.81` en 3.01 ms (spec:14,49 ; PDF p.2 lignes 81-86 de l'extraction) ;
- **clarification terminologique paper p.2:38 / spec:24** : « d̂(x) estime la dimension locale corrélation/intrinsèque [1,2] ; la **courbure scalaire Ricci n'entre que comme correction sous-dominante O(σ²)** à ln Z ». Donc le paper ne revendique **pas** un estimateur de courbure Ricci : « estimateur Ricci » = dual-scale Gaussian-partition LID ; Ricci = terme sous-dominant seulement.

Implémentation repo exacte : `core/xpv4/xeno_xpv4.c:2223-2238` `xpv4_ricci_lid_f64`, formule :2236 `*out_lid = (lz2 − lz1)/log(sigma2/sigma1)` ; `ln Z` = `xpv4_fgt_query_logkde` = `ln Σ_t exp(−0.5·β·||q−x_t||²)`, β = 1/σ² (`xeno_xpv4.c:1110`, `.h:164-165`) ⇔ noyau `exp(−||x−K_t||²/(2σ²))` de la spec — **cohérent** (vérifié : −0.5β‖q−x‖² = −‖q−x‖²/(2σ²)). API `.h:319-331`.

## 3. feed.json J-13 scope reduction (chemin exact + ligne)

- **`exp3:docs/feed.json:297-306`** — id J-13 :297, title « XENO-RICCI-DIMENSION (LID per layer) » :298, status **"done"** :300, metric :301 (chiffres LB), **detail :302** : « Scope: this is the **Levina-Bickel LID, not the Ricci-curvature dimension estimator the spec describes** (XENO-RICCI-DIMENSION.md) - **the substitution is a scope reduction**. » report :303 `J-batch10-partial-completion.md`.
- Miroirs : `exp3:docs/MASTER.md:174-176`, `exp3:docs/CODEX.md:164-165`, `exp3:docs/bench/prompt-bench/fixtures/feed_n2_frozen.json:74`, `exp3:docs/COMPENDIUM.md:148`.
- **Repo XENO-2765 : aucun `feed.json`** (glob `**/feed.json` 0 hit) ; J-13 cité `docs/IMPROVEMENT_PLAN_FROM_AUDITS_2026-12-20.md:34`, `docs/research/CI_COVERAGE_MATRIX_2026-12-20.md:120,146,150`.
- Tension déjà notée par `exp3:docs/consolidation/SPEC-part5.md:21` : verdict **ECART NON DOCUMENTE** (« substitution non signalée, J-13 marqué TRUE sans caveat », preuve spec:12-14 / R1-lid.md:3 / M19-lid-2models.md:4) et :138-139 ; `exp3:docs/CONSOLIDATION-39-PAPERS.md:62` groupe 5 « substitution d'estimateur Ricci marquée TRUE sans réserve ». **La note de scope existe (feed.json:302) mais le status `done`/header `-- TRUE` (`J-batch10-partial-completion.md:20`) ne porte pas le caveat** — d'où le FIX-AVANT-UPLOAD.

## 4. Écart exact script vs paper

| | script `r1_lid.py` | paper/spec Ricci |
|---|---|---|
| forme | `(k−1)/Σ_{j=1}^{k−1} ln(T_k/T_j)` statistiques d'ordre k-NN (:35-37) | `(lnZ(σ₂)−lnZ(σ₁))/(lnσ₂−lnσ₁)` différence finie d lnZ/d lnσ (spec:13) |
| entrée | k distances aux k-NN seulement (k=10, sweep 5/10/20 dernière couche) | **tous les N points** pondérés Gauss `exp(−‖x−K_t‖²/2σ²)`, 2 bandes σ₁=0.08<σ₂=0.13 |
| mécanisme | MLE modèle Poisson des distances voisines ; ρ annulé par ratios T_k/T_j intra-point | scaling `Z≈ρ(2π)^{d/2}σ^d` ; ρ et (2π)^{d/2} annulés par différence d'échelles ; biais O(σ²) courbure/Ricci sous-dominant (paper p.2:38) |
| voisinage/indice | brute-force paires O(n²) numpy (:29-32), nuage dédupliqué (:43) | index KD-Quickselect gelé + FGT lift, pruning chunks O2_ch 20.96-25.00%, β arbitraire (paper p.2:33-37, spec:22) |
| OOD | aucun | `ln Z(σ₁)` collapse (spec:49) |
| latence/sanitizers | aucune mesure | 6.48-7.36 ms/query, OOD 3.01 ms, ASAN/UBSAN rc=0 (spec:14,43-49 ; tableau PDF p.2 lignes 51-86) |

**Où le script substitue** : le mapping de livraison `exp3:tools/spec_crosscheck.py:49` attache `r1_lid.py` aux claims de `XENO-RICCI-DIMENSION.md` [J-13, R-1, M-19] ; les rapports R-1 (`exp3:docs/R1-lid.md:3` « Levina-Bickel MLE per layer ») et M-19 (`exp3:docs/M19-lid-2models.md:4` « même procédure exacte (Levina-Bickel MLE … K=10) ») mesurent LB ; le feed titre l'expérience « XENO-RICCI-DIMENSION » (:298). **Le script lui-même ne mentionne jamais Ricci/partition/XPv4/sigma** (grep `r1_lid.py` : 0 hit) : la substitution est invisible dans le code, portée par le mapping + le titre.

**Conséquence : quels chiffres du paper deviennent non couverts** (aucun chiffre paper n'est reproduit par J-13/R-1/M-19) :

| claim paper/spec | cible | livré par script | verdict |
|---|---|---|---|
| récupération d̂={1.99,3.97,5.97,7.62}, 4 sous-variétés d∈{2,4,6,8}⊂R⁶⁴, N=1 048 576 (spec:14,41-48 ; tableau PDF p.2 lignes 51-86 de l'extraction) | synthétique 1M | LID réel Qwen par couche 809→2.46 | **NON COUVERT** (expérience ≠) |
| latence 6.48-7.36 ms/query, OOD 3.01 ms (spec:14,43-49) | ms | aucune latence | **NON COUVERT** |
| chunks O2_ch 20.96-25.00% pruning (spec:14,45-48) | BVH/FGT | brute-force numpy, aucun chunk | **NON COUVERT** |
| OOD void ln Z(s1)=−173.81 (spec:14,49 ; PDF p.2 lignes 81-86) | collapse lnZ | aucune mesure OOD | **NON COUVERT** |
| stress sparsity d̂=11.455, lnZ(0.08)=−7.31 vs lnZ(0.13)=−1.75 (paper p.2:89-93, spec:14,53) | fenêtre δ_nn | sweep k LB seulement | **NON COUVERT** |
| ASAN/UBSAN clean (spec:14) | C sanitizers | Python torch/numpy | **NON COUVERT** |
| mécanisme central : 2 évaluations FGT sur index gelé (paper p.2:33-37, spec:22) | XPv4 | jamais touché | **NON COUVERT** |

Seule parenté : paper p.1:12-13 / spec:10 cite Levina-Bickel comme **baseline classique à dépasser** (« O(N) scans per query ») — livrer LB revient à livrer la baseline que le paper remplace. Aussi `CI_COVERAGE_MATRIX_2026-12-20.md:120` : aucun output CI commité de r1_lid (`docs/bench/actions/` sans r1_lid.txt), runs locaux seulement.

## 5. Correctif minimal (documenté, NON appliqué — ni script ni paper modifiés)

**(A) côté script — estimateur Ricci exact.** Remplacer `levina_bickel` par le dual-scale : `Z(σ,x)=Σ_t exp(−‖x−x_t‖²/(2σ²))` sur le nuage (query séparé ou point lui-même), `d̂=(lnZ(σ₂)−lnZ(σ₁))/(lnσ₂−lnσ₁)`, σ₁=0.08 σ₂=0.13 (`spec:41`) ; OOD = `lnZ(σ₁)`. Soit réimplémentation numpy brute (OK à 1921 tokens), soit wrapper ctypes de `xpv4_ricci_lid_f64` + `xpv4_fgt_lift_keys` déjà exportés (`core/xpv4/xeno_xpv4.c:2223-2238`, `.h:165,322-331`). **Limite** : le tableau paper N=1M R⁶⁴ quatre variétés reste hors CI même après — CI test #16 (`tests/test_xpv4_codex_v8.c:1090-1126`, CHECK lâche `0.25/0.35/<−50` :1125) ne couvre que d=2→2.015, d=4→3.820, N=16384, σ par variété 0.14/0.24 et 0.24/0.34 ≠ paper ; 6D/8D/ms/† non testés (`docs/UPLOAD_BUNDLE_BRIEF_2026-12-20.md:53,67,71`). `shortcut: le correctif A seul ne couvre pas les chiffres 1M du paper ; il faut le run CI à l'échelle du paper ou scoper le tableau p.2 aux variétés testées (2,4) + caveat 6/8.`
**(B) côté paper/feed — scoper le claim.** J-13 titre « XENO-RICCI-DIMENSION » → « LID per layer (Levina-Bickel) » ; status `feed.json:300` done → scoped/caveat porté par le status (pas seulement :302) ; header `J-batch10-partial-completion.md:20` `-- TRUE` → `-- SCOPED (Levina-Bickel, non Ricci)` ; miroirs MASTER.md:174-176, CODEX.md:164-165 ; upload Ricci exclut J-13/R-1/M-19 de la validation de l'estimateur dual-scale et ne cite pas 809→2.46 comme vérification Ricci. La phrase de scope existe déjà (:302) — B = la hisser au status.
**Minimal recommandé** : B d'abord (flips de status/header, zéro code, upload déjà bloqué par P0.2 † vide p.2) ; A seulement si le tableau p.2 doit être re-mesuré avant upload — auquel cas A sans le run 1M ne suffit pas.

## 6. Existe-t-il un script Ricci exact dans exp3 ? — NON

- `exp3/science/` : grep `Ricci|ricci|xpv4_ricci` **0 hit** ; `exp3/bench/` grep `ricci` **0 hit** ; hits Ricci exp3-wide seulement docs/tools (`tools/build_codex_page.py:323` note « Ricci estimator substitution marked TRUE with no caveat », docs de consolidation). Les « partition » de `science/j27_crispr.py` sont CRISPR BVH, sans rapport.
- L'estimateur Ricci **exact existe dans le repo XENO-2765 en C** : `core/xpv4/xeno_xpv4.c:2223-2238` + CI `tests/test_xpv4_codex_v8.c:1090-1126` (test #16) + live crosscheck `docs/UPLOAD_BUNDLE_BRIEF_2026-12-20.md:53` (d=2→2.015, d=4→3.820, OOD lnZ₁=−1142.39 vs +5.54, CHECK lâche) — mais **non câblé à exp3/science** : aucun script Python Ricci dans le clone, J-13 reste LB.

---

**Payload :** status OK · evidence_ref : ci-dessus (paper pypdf `ricci_extract/paper.txt`, spec Desktop PROMPTS, exp3 clone lecture seule) · delta : écart estimatoriel LB≠dual-scale documenté §4 + correctifs A/B §5 non appliqués · residual_risk : formules du PDF en images (OCR impossible) — les formules paper sont citées via spec texte + code repo cohérent (`xeno_xpv4.c:2236` vs spec:13) ; chiffres paper p.2 table lus dans extraction pypdf (colonnes décalées possibles) ; rien modifié, rien poussé.
