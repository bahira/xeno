# Cross-check finance jewels (paper-by-paper) — XENO-HESTON-COV, XENO-RICCI-DIMENSION, XENO-DP-ORACLE, XENO-BLIND-ISOMETRY

**Date:** 2026-12-20 · **Méthode:** extraction pypdf 6.19.0 + PyMuPDF (formules = images, non OCRables) → `C:\Users\Yuri\AppData\Local\Temp\opencode\pdftext2/` ; re-compilation locale `gcc -O2 tests/test_xpv4_codex_v8.c core/xpv4/xeno_xpv4.c` et exécution **live** (stdout ci-dessous) ; re-run live `real-kv-validation/test_xpv4_rotation.py 20` (libxpv4.dll). Aucun paper modifié, rien publié.

## Run live `test_xpv4_codex_v8` (sorties #14–#17, failures=0)

```
[14/17] causal arg=1500 (ref 1500, future decoy 3000 ignored) | |dlnZ|=2.25e-06 | cos=1.000000
[15/17] ev=-0.14311 | grad[0]=0.339991 (FD 0.340047, err=5.64e-05) | grad[1]=0.005956 (FD 0.005957, err=9.95e-07) | ck=256/256
[16/17] Manifold d=2 -> d_hat=2.015 (lnZ1=5.54) | Manifold d=4 -> d_hat=3.820 (lnZ1=4.26) | OOD void lnZ1=-1142.39
[17/17] delta_cut=21.361 (ref 21.361) | empirical P(top)=0.8780 vs exact DP=0.8808 (diff=0.0028)
=== DONE in 6.72 s | failures=0 ===
```

→ **tous les chiffres de `docs/research/PAPERS_PDF_42_JEWELS_AUDIT.md:15-18` sont fidèles au run live** (2.25e-6/1.000000 ; 0.339991/0.340047/0.005956/0.005957 err 9.95e-7 ; 2.015/3.820/lnZ1=5.54/OOD −1142.39 ; 21.361/0.8780/0.8808 diff 0.0028). Deux omissions d'audit signalées plus bas (tolérances CHECK lâches, grad[0] err 5.64e-5 non cité).

---

## 1. XENO-HESTON-COV.pdf — **UPLOAD-READY** (réserve : pricing/latency = claims sans source repo)

Headline quantitatifs papier (extrait p.1-7) : 3 prix simultanés Asian $7.408 / Up-and-Out Barrier $3.968 / Vanilla $11.532 en **3.02 ms/quote** ; identity Cov **FD = 0.56693733 vs beta·Cov = 0.56693733, diff = 3.02e-13** vérifiée NumPy p.7 ; ASAN/UBSAN rc=0 ; scope contract (strike/barrier/maturity/κ,θ,ξ figés au build) p.7 honnête.

Croisé :
- **tests/test_xpv4_codex_v8.c:1024-1085 (#15)** : CHECK réel = `rc==0 && err0<1e-4 && err1<1e-4` vs FD centré eps=1e-4 sur N=4096 synthétique payoff `sin(2k0)+0.5k1²`. Live : err0=**5.64e-5** (56 % de la tolérance), err1=9.95e-7, **ck=256/256 chunks ouverts** (delta_cut=20 ne élague rien ici). L'audit cite err=9.95e-7 (grad[1] seulement) — fidèle mais omet err0 5.64e-5 et le 100 % chunks.
- **Ce que #15 n'asserte pas** : aucun prix (7.408/3.968/11.532), aucun 3.02 ms, aucun N=1M Heston, aucun rc ASAN. `grep` repo : ces chiffres n'apparaissent nulle part ailleurs ; `docs/VERIFIED.md:253` : « Tous les blocs AI Studio absents du repo (… Heston …) : sans source, ils restent des claims ».
- Négatifs applicables : aucun ne réfute (bahira « Heston closed 8.6378 vs MC 8.6698±0.018 », survey-research.md:22, autre méthode) ; « dual-bound pruning 6.8-16.6x » non revendiqué par ce papier ; pas de bootstrap/KRR ici.
- Verdict : le jewel intégré (grad Cov single-pass) est **vérifié live sous CHECK** ; pricing/latency papier = auto-déclaré AI Studio sans source repo → **publier avec la caveat VERIFIED.md:253** ou basculer ces lignes en claims. Rien de réfuté → UPLOAD-READY avec réserve obligatoire.

## 2. XENO-RICCI-DIMENSION.pdf — **FIX-AVANT-UPLOAD** (citation † vide p.2) + caveat KD-Quickselect réel

Headline papier : N=1 048 576, 4 sous-variétés 262 144 pts : d̂ = 1.99 (2.018†) / 3.97 (3.872†) / 5.97 / 7.62 pour vrais 2/4/6/8 ; OOD void **ln Z(s1) = −173.81 en 3.01 ms** ; stress sparsity biais **11.45** (ln Z(0.08)=−7.31 vs ln Z(0.13)=−1.75) ; 6.48–7.36 ms/query, chunks 20.96–25.00 %, ASAN/UBSAN rc=0.

Croisé :
- **test #16 (tests/test_xpv4_codex_v8.c:1090-1129)** : N=16384, lift FGT 63→64D, 2 variétés seulement (2D c=+3 coord10, 4D c=−3), bandwidths (0.14,0.24)/(0.24,0.34), OOD coord10=0/coord20=6. **CHECK réel** : `fabs(lid2-2)<0.25 && fabs(lid4-4)<0.35 && lz_ood1 < lz_d2_1 - 50`. Live 2.015/3.820/−1142.39 vs +5.54 → passe mais tolérances lâches (4→3.820 à 0.18/0.35 de la marge) ; **variétés 6D/8D, ms, chunks %, sparsity 11.45, † ne sont pas assertés**. Audit :16 fidèle aux chiffres, omet la lâcheté des CHECK.
- **Divergence papier↔test** : papier table 1.99/3.97 + † 2.018/3.872 « Independent verification in ; » — **la cible de citation † est vide** (extrait p.2 footnote, références [1][2] seulement, pas de [3]) ; les valeurs † (2.018/3.872) diffèrent du run repo (2.015/3.820) sans source identifiable. OOD papier −173.81 vs test −1142.39 : configs différentes (N, sonde), direction collapse confirmée, non contradictoire.
- **Négatifs applicables** : (a) KD-Quickselect dégrade l'open-rate **2×–5×** sur KV réel vs ordre temporel — `real-kv-validation/README.md:127-139` Result 8 (L0 0.78 %→2.27 %, L12 3.12 %→15.04 %, L23 21.09 %→42.58 %) ; règle impérative `docs/research/PAPERS_MATH_JEWELS_AUDIT.md:105` ; or le papier indexe sur « single frozen **KD-Quickselect** index » (p.2 §1) et vise « neural representation spaces » réels → **caveat transfert obligatoire avant upload** (papier benchmark synthétique honnête §3). (b) J-06 « FMM only 1.0x at D=64 » (survey-research.md:23) : le papier ne donne **aucune baseline brute-force** pour ses 6.48–7.36 ms → gain FGT à D=64 non établi. (c) E5 LID ρ=−0.048 p=0.38 336 têtes (déjà vérifié, JEWELS_CROSSCHECK_SCALE_2026-12-20.md:53) : papier ne revendique pas LID→entropie → non réfutant. ExpNorm Layer0 (RESULTS.md:550-558) : non applicable (politique d'éviction KV).
- **Correctif exigé fichier:ligne** : papier p.2 footnote « *(† Independent verification in ; …)* » → citer la source ou retirer † ; ajouter baseline brute-force ou borner le claim vitesse ; porter la caveat KD-Quickselect réel.

## 3. XENO-DP-ORACLE.pdf — **FIX-AVANT-UPLOAD** (claim « pruning accélère » non étayé, table 100 % chunks partout)

Headline : bugs DP corrigés (Eβ[V] déterministe leak 80.77 vs 81.04 ; cutoff fixe δ_tail = Ne^{ε−Δcut} inacceptable) ; cutoff calibré **Δcut(ε,δ)=ε+ln(N/δ)** ; théorème impossibilité : budgets réalistes ⇒ **100 % chunks ouverts** ; « BVH pruning accélère seulement régimes high-ε ou wide-utility-range une fois Δcut calibré » ; vérif live C/OpenMP N=1 048 576 vecteurs 16D **26–139 ms, 0 erreurs**, table ε=0.5/2/8/24 : 26.46/25.98/139.46/58.82 ms, **100.00 % chunks toutes lignes**, tail 9.31e-7/1.97e-6/3.96e-5/1.18e-1 (« requires larger Δcut »).

Croisé :
- **test #17 (tests/test_xpv4_codex_v8.c:1135-1167)** : N=256 jouet 2 clusters u=4/u=2, eps=2, delta=1e-6, DRAWS=2000. **CHECK réel** : `fabs(dcut_used-dcut_ref)<1e-6` (live 21.361=ref exact ✓ formule ε+ln(N/δ) assertée) **et** `fabs(emp_p−p_expected)<0.035` — tolérance **lâche** (≈4.8σ binomiale à 2000 tirages) ; live diff=0.0028 passe. Chunks ouverts (`ck_last`) **calculés mais non assertés** ; « exact categorical draw within TV Ne^{−Δcut} » non asserté ; rien à 1M, aucun ms.
- **Négatifs applicables** : « dual-bound pruning 6.8–16.6x plus lent que brute force » (`docs/goal/survey-research.md:23`, bahira J-rows) — le papier lui-même prouve 100 % chunks aux budgets réalistes ; sa propre table montre **100.00 % chunks même à ε=24** (cutoff fixe) donc **aucun régime élagué n'est démontré dans le papier**, aucune baseline brute-force EM pour les 26–139 ms : le claim « pruning accélère … high-ε » est asserté sans preuve et en tension avec le négatif. Théorème DP (tail Ne^{ε−Δcut}≤δ ⇒ Δcut=ε+ln(N/δ)) cohérent avec code core/xpv4/xeno_xpv4.c:2247-2249 et CHECK live — non réfuté.
- Correctif fichier:ligne : papier p.2-3 (abstract « pruning accelerates only high-ε … » + §2 table) → supprimer/qualifier le claim accélération (ou publier baseline brute-force + fraction élaguée mesurée) ; audit :18 fidèle mais omet tolérance 0.035 et non-assertion chunks.

## 4. XENO-BLIND-ISOMETRY.pdf — **FIX-AVANT-UPLOAD** (titre « Zero-Overhead » + « 0.00e+00 bound shift » contredits par la mesure ; valeurs |ΔlnZ|/|ΔE[V]| illisibles)

Headline : rotation secrète O(D) sur 1 048 576 keys avant indexation XPv4 ; **UB_ball,L2 « identiquement invariant (0.00e+00 bound shift) sans accès à R »** ; argmax bit-for-bit **(720203 == 720203)** ; « achieves |Δ ln Z| et |Δ E[V]| » — **les deux valeurs sont absentes de la couche texte** (rendues en images p.1, non OCRables : `achieves I ∆ ln Z I and I ∆ E V I ,` sans chiffres) ; sélectivité pruning **(3.136 % vs 3.130 % chunks ; 2.25 ms vs 1.37 ms)** ; UB_box AABB non rotation-invariant (honnête) ; boundary sécurité honnête (leak Gram KK⊤, inversion Procrustes si paires clair/chiffré compromises, pas IND-CPA) = fidèle audit :45 et Wong ASPE.

Croisé :
- **Exactness vérifiée live** : `real-kv-validation/test_xpv4_rotation.py 20` (mon re-run) : plain 0.402 ms / rotated 1.887 ms, chunks **1/65536 les deux**, argmax **77 exact les deux**, rotated==plain True → mécanique bit-exact confirmée (le 720203 propre au papier non reproductible, même loi).
- **Surcharge réelle, bande mesurée** : `real-kv-validation/RESULTS.md:855-871` : rotated **18.176 ms = 19.2x slower**, « int8 quantization is NOT rotation-invariant, per-page bounds looser » ; `RESULTS.md:916-924` (2026-12-09) : **1.26x**, « int8 dual bounds stay tight » — **contradiction interne du repo** ; mon live : **4.69x** (build 5.79→7.09 s). Donc overhead réel 1.26x–19.2x selon run/état machine ; le papier lui-même : 2.25 vs 1.37 ms = **1.64x**.
- **Contradictions papier** : titre « **Zero-Overhead** » vs toute mesure ≥1.26x incl. ses propres chiffres ; « 0.00e+00 bound shift » vs docstring du test (`real-kv-validation/test_xpv4_rotation.py:7-8` « int8 quantisation is NOT rotation invariant ») et RESULTS.md:866-869 (per-page bounds looser) ; « preserves pruning selectivity 3.136 vs 3.130 % » = déjà non-identique, et la sélectivité *page* se dégrade (latence) même quand chunks finaux égaux.
- Négatifs J-rows : aucun direct ; audit :45 déjà honnête sur la boundary.
- Correctif exigé fichier:ligne : papier p.1 titre + abstract → renommer/qualifier (« overhead mesuré 1.3x–19x selon index quantifié »), remplacer « 0.00e+00 bound shift » par le constat quantifié (bounds page relâchés en int8), **réinsérer les valeurs |ΔlnZ|/|ΔE[V]| en texte** (actuellement images illisibles). Exactness et boundary sécurité tiennent → pas HOLD.

---

## Synthèse décision alphaxiv

| Paper | Verdict | Blocage / correctif (fichier:ligne) |
|---|---|---|
| XENO-HESTON-COV | UPLOAD-READY (réserve) | pricing/latency sans source repo → caveat `docs/VERIFIED.md:253` ; grad identity vérifiée live err0 5.64e-5 / err1 9.95e-7 < CHECK 1e-4, ck 256/256 |
| XENO-RICCI-DIMENSION | FIX-AVANT-UPLOAD | citation † vide papier p.2 footnote ; baseline brute-force manquante (J-06) ; caveat KD-Quickselect réel 2–5x (`real-kv-validation/README.md:127-139`, règle `PAPERS_MATH_JEWELS_AUDIT.md:105`) |
| XENO-DP-ORACLE | FIX-AVANT-UPLOAD | claim « pruning accélère high-ε » non étayé (table 100 % chunks toutes lignes, pas de baseline ; négatif 6.8–16.6x survey-research.md:23) ; test #17 tolérance freq 0.035 lâche, chunks non assertés |
| XENO-BLIND-ISOMETRY | FIX-AVANT-UPLOAD | titre Zero-Overhead + 0.00e+00 bound shift vs overhead mesuré 1.26x–19.2x (live 4.69x, RESULTS.md:864/920, papier 1.64x) ; valeurs |ΔlnZ|/|ΔE[V]| en images illisibles p.1 |

Fidélité audit `PAPERS_PDF_42_JEWELS_AUDIT.md:15-18` : chiffres exacts vs live ; à corriger en passant : :16 omet err0=5.64e-5 et ck=256/256 ; :17 omet tolérance CHECK 0.25/0.35/−50 lâche et variétés 6/8 non testées ; :18 omet tolérance 0.035 et non-assertion chunks. Aucun paper modifié, rien publié ; résidus : OCR impossible sur formules-images (ΔlnZ/ΔE[V] Blind p.1, N Heston p.6, chiffres † Ricci p.2 partiellement), ASAN/UBSAN non re-runt localement (CI selon audit).
