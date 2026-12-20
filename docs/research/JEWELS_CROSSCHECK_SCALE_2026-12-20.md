# Cross-check scale/quantum jewels PDF vs negative results — pre-alphaxiv gate

**Date:** 2026-12-20 · **Scope:** `papers/pdf/` jewels `Exact Continuous-Query Retrieval over 100M.pdf` (XENO-100M-BITBUCKET), `Sub-11 ms … 1.074 Billion … 1 GiB RAM.pdf` (XENO-GIGA-1B), `Exact 40-Qubit Bounded-Cut Spin-Glass Gr.pdf` (XENO-TRILLION-40Q), `TOP10-REPORT.pdf` (E5/E8/E9/E10). Negative sources: repo CTest #21 `tests/test_xpv4_unprecedented.c` + `core/xpv4/xeno_xpv4_scale.c` (re-read, and **re-run live `--scale` on this machine, failures=0**), `docs/goal/survey-research.md:23`, `docs/XENO_PAPERS_GAP_ANALYSIS.md` §3, `bahira/experiments` `README.md` + `docs/NEGATIVE-RESULTS.md` (J-02/J-03/J-33) + CI outputs `docs/bench/actions/{j09_bitbucket,j10_histogram_softmax,j33_spinglass,j04_dual_bounds}.txt` + `docs/J33-scaleup.md`, `docs/J03-pruned-kernel.md`, `benchmarks/RESULTS_XPV4_NATIVE_MINGW.md`. PDF extraction: pypdf 6.19.0 → `C:\Users\Yuri\AppData\Local\Temp\opencode\xcheck/`. Audit only: no paper modified, nothing published.

**Live re-run of CTest #21 `--scale` (build-mingw, this box, 2026-12-20):** Bitbucket N=4.19M `mem=40.50 MiB | ck=512/262144 (0.20%) | m_err=1.52e-07 | logZ_err=1.37e-07` (query 18.17 ms vs BF 8257 ms = 454.6× ici; audit doc ligne 19 annonce 0.74 ms / 2865.7 ms / 3863.3× sur la machine d'audit — ratio machine-dépendant, erreurs bit-à-bit identiques) ; GIGA `bkt=1/4096 | exp_saved=4194054 | m_err=0.00e+00 | logZ_err=2.84e-14` (audit ligne 20 : mêmes erreurs) ; 40Q `18Q E_min=-14.091814 err=0.00e+00 logZ err=5.96e-07 | 36Q E_min=-36.193199 pruned=99.9999% (222/268435456 ck_pairs) 508.6 ms` (audit ligne 21 : mêmes valeurs, 195.1 ms machine d'audit) ; KV-rank `Head0 eff_rank=3.88/64 27.9b→INT4 hit=333 | Head1 60.35/64 317.5b→INT8 hit=777` (audit ligne 22 identique). `failures=0`. **Ce que le test ASSERTE vraiment** est listé par paper ci-dessous — c'est plus étroit que le tableau de l'audit.

---

## 1. XENO-100M-BITBUCKET — `papers/pdf/Exact Continuous-Query Retrieval over 100M.pdf`

**Headline claims (paper p.2) :** exact argmax O1 + Gibbs O2 sur 100 663 296 vecteurs bipolaires 64-bit (768 MiB codes) ; 3.108 % chunks ouverts en 41.61 ms 8-core ; `m_err = 0.00, logZ_err = 1.42e-14` vs brute force non élagué ; ASAN/UBSAN clean ; **caveat honnête dans le papier même** (p.2–3) : élagage valable sur variétés binaires clusterisées, « uniform random 64-bit streams cannot be substantially contracted by MSD sorting ».

**Ce que le test asserté :** `tests/test_xpv4_unprecedented.c:106` viol bm/hm == 0 sur 20 000 checks adversariaux (bornes duales sound) ; `:145` CHECK seulement `merr < 1e-3 && zerr < 1e-4` vs oracle FP64 O(N) — pas bit-exact, pas de CHECK d'argmax explicite (couvert indirectement par merr). `core/xpv4/xeno_xpv4_scale.c:163` ub_bm porte un slack `+1e-4`, `:177` ub_hm slack `+1e-4` (conservatif, sound). N testé : 262 144 (CI) / 4.19M (`--scale`, `:59`) — **jamais 100.66M dans le repo**.

**Négatifs croisés :** CI `bahira/experiments docs/bench/actions/j09_bitbucket.txt` N=16M : `argmax exact=True` **clustered ET uniform random**, Gibbs(β=10) 17.47 %/46.38 % ouverts, `logZ err=0.0e+00 (pruned-mass bound 1e-16)` — exactitude reproduite à 16M, taux d'ouverture config-dépendant (9.91 % argmax blocs à 16M vs 3.108 % papier à 100M, ancres/perturbations différents) ; rien ne réfute. Négatif « dual-bound pruning kernel 6.8–16.6× slower than brute force FALSE » (`experiments README.md` headline table) = noyau **Python/numpy** XPv4-factorisé (`docs/J03-pruned-kernel.md §5` : borne seule coûte 2.3–12.8× le bruteforce numpy) — **non applicable au kernel C99/AVX2 du repo**, mais alerte : le coût de la borne domine dès que le taux d'ouverture est haut ; sur données réelles non clusterisées le gain peut s'inverser (cf. `benchmarks/RESULTS_XPV4_NATIVE_MINGW.md:48-55` : isotrope 0.00 % pruned, 0.58–1.23×).

**Verdict : UPLOAD-READY**, avec deux réserves à porter dans le bundle : (1) l'échelle 100.66M / 3.108 % / 41.61 ms n'est re-vérifiée nulle part dans le repo (repo 4.19M, CI 16M) ; (2) le ratio 3863× est machine/baseline-dépendant (454.6× mesuré ici, même code, mêmes erreurs). Le papier porte lui-même le caveat uniform-random.

---

## 2. XENO-GIGA-1B — `papers/pdf/Sub-11 ms … 1 GiB RAM.pdf`

**Headline claims (paper p.2) :** N=1.074B (65 536 buckets × 16 384) en 1.00 GiB codes 1 B/vec ; maxima exacts par bucket sur le lattice quantifié via masques 256-bit ctz64 ; histogram Softmax 256-bin réduit 16 384 exp() à ≤256 termes ; « Verified exact to 1.78e-15 (m_best, lnZ) against raw O(N) at 4.19M » ; requête O1+O2 1.074B ouvre 1/65 536 buckets (0.002 %) en **10.39 ms 8-core** ; **caveat honnête dans le papier même** (p.2) : exact lookup sur lattice quantifié 65 536×256 = 16.77M points distincts, « not lossless storage of 1B unquantized FP32 vectors ».

**Ce que le test asserté :** `tests/test_xpv4_unprecedented.c:222` CHECK `best_bucket == 123 && best_code == 42 && merr < 1e-11 && zerr < 1e-11` (bucket planté #123 code #42 retrouvé) ; `core/xpv4/xeno_xpv4_scale.c:524` fenêtre `bkt_max[b] < m_best - delta_cut` → skip bucket + `exp_saved += sz` (élagage Gibbs sound car maxima bucket exacts calculés sur **tous** les buckets avant, `:499`). Live : `m_err=0.00e+00, logZ_err=2.84e-14`, bucket 1/4096 ouvert, 4 194 054 exp sauvés — CHECK passe, `failures=0`.

**Négatifs croisés :** CI `docs/bench/actions/j10_histogram_softmax.txt` N=8.4M : `|m_best − m_ref| max = 0.00e+00`, `|lnZ_hist − lnZ_ref| max = 1.78e-15`, `top-1 bucket agreement = 100.0 %`, `exp() calls/query ≤ 1 047 649 vs N=8 388 608` ; `time ratio O1+O2 / brute = 0.09×` (s1 1.259 + s2 3.682 ms vs brute 56.454 ms) → **4.94 ms < 11 ms, le titre tient**, mais le gain vs brute vectorisé n'est que ~11× ici (252.9× audit vs BF scalaire C) : baseline-dépendant, exactitude non réfutée. J-02 (int8 argmax 4/16) et « K=16 top-K shortlist 0/16 second dataset » (`experiments README.md`) visent le moteur XPv4 top-K shortlist, **pas** GIGA-1B (O1+O2 sans shortlist) — hors scope des 4 papers, à reporter seulement si le bundle alphaxiv embarque `XPv4-EXACT-FACTORIZED-EVALUATION.pdf`.

**Verdict : UPLOAD-READY.** « Exact » = exact sur le lattice 1-byte quantifié, correctement disclaimeré dans le papier ; exactitude reproduite repo (live) + CI 8.4M ; latence sub-11 ms confirmée en CI. Réserve : ratio de vitesse vs BF à publier avec le baseline nommé (scalaire vs vectorisé change 252×→11×).

---

## 3. XENO-TRILLION-40Q — `papers/pdf/Exact 40-Qubit Bounded-Cut Spin-Glass Gr.pdf`

**Headline claims (paper p.3) :** 40 qubits (2×20, M=2^20 états par moitié), hiérarchie Macro 4096→Super-Page 256→Chunk 16 ; « prunes 99.99128 % des 4 294 967 296 chunk-pairs — evaluating only 374 584 pairs to resolve **both exact ground-state energy** (−E_min = 28.049337) **and exact partition function** (ln Z(4.0) = 113.543826, Ω_eff) over all coupled states in 860.85 ms 8 cores (E_min_err = 0.00, logZ_err = 1.35e-09 **on 1.05M-state brute-force verification**) » ; caveat : bounded-cut sparsity requis, dense all-to-all loosens ball bounds.

**Ce que le test asserté :** `tests/test_xpv4_unprecedented.c:282` CHECK 18Q vs brute force exhaustif `rc==0 && eerr<1e-6 && zerr<1e-4` (live : err=0.00e+00, logZ err=5.96e-07) ; **Part B 36Q `:313` CHECK seulement `rc == 0 && chunk_pairs_eval < total/100` (élagage >99 %) — AUCUN oracle de E_min ni logZ à 36Q** (brute infaisable) ; `core/xpv4/xeno_xpv4_scale.c:840-861` élagage par LB > e_cut sound si borne sound (vérifiée exhaustive 18Q + J-04 CI `j04_dual_bounds.txt` : dual bound valid slack ≥0, rotation-invariant, TRUE) ; `:882` pass 2 n'accumule que `Et <= E_best + margin_E` → **queue de Boltzmann tronquée au-delà de la fenêtre** : logZ « exact » seulement si la masse hors fenêtre est négligeable — jamais assertée au-delà de 18Q.

**Négatifs croisés (le cœur du gate) :**
- `bahira/experiments docs/NEGATIVE-RESULTS.md` J-33 : « à 24q, Emin exact, 99.96 % élagué, **mais logZ non exact** » — verdict partiel ; preuve `roadmap/ISSUES.md` (J-33 statut M) + `docs/J33-scaleup.md` : **« The Gibbs/logZ pruning is still ineffective at β=4 (100 % of pairs opened at every size 24/26/28q), matching the registry note `logZ non` »** ; CI `docs/bench/actions/j33_spinglass.txt` 24q : `Gibbs: pairs opened 100.00 % lnZ err = 0.00e+00` — i.e. **pour lnZ err=0 il faut ouvrir 100 % des paires** ; tout élagage Gibbs <100 % donne logZ non exact dans cette famille, β=4 exactement le β du papier (ln Z(4.0)).
- `docs/goal/survey-research.md:23` : « J-33 40-qubit logZ not exact » — confirmé.
- README headline : « spin-glass ground state (bounded cut) exact at 28 qubits … TRUE **for bounded-cut pruning** » — **Emin seulement**.
- Gap analysis `docs/XENO_PAPERS_GAP_ANALYSIS.md §7` GPU notebook-only : hors scope (paper CPU).

**Verdict : FIX-AVANT-UPLOAD.** Ce qui tient : **E_min exact** (18Q repo err=0.0 live ; J-33 24/26/28q `Emin match=True` 99.96–99.997 % pruned ; papier caveat dense honnête). Ce qui est **réfuté sans correctif dans le papier** : « exact partition function … prunes 99.99128 % … 374 584 pairs » — même régime β=4 mesuré 24–28q : l'élagage Gibbs est inefficace (100 % paires ouvertes pour lnZ err=0), registre « logZ non exact ». Correctif exigé avant upload : restreindre le claim logZ à (a) évaluation **full Gibbs sans élagage** (100 % chunk-pairs, lnZ err=0 mesuré 24q), ou (b) fenêtre avec borne de masse tronquée publiée ; garder E_min-exact-avec-élagage (vérifié). Accessoirement `docs/research/PAPERS_PDF_42_JEWELS_AUDIT.md:21` jewel #7 « exact 18Q–40Q … ground state **& log Z** » sur-claim au-delà de 18Q vérifié — corriger la ligne avant toute publication du tableau.

---

## 4. TOP10-REPORT.pdf — E5 / E8 / E9 / E10 (chiffres et contexte)

Extraction `TOP10.txt` ; tous les chiffres demandés **vérifiés exacts, contexte correct** :

- **E5** (`TOP10.txt:180`) : 336 heads, LID mean 2.43 (range 1.31–6.35), entropy mean 0.355, **Spearman rho = −0.048 (p = 0.38)** ✓. Contexte exact : l'hypothèse « LID tells you where pruning can work before testing it » **n'est pas supportée** (`:182-185`) ; paper-claim column « LID predicts pruning » = réfuté comme prédicteur d'entropie ; low LID = propriété de la représentation, pas de la concentration attention. Audit `PAPERS_PDF_42_JEWELS_AUDIT.md:42` reproduit fidèlement (ρ=−0.048 p=0.38, 336 têtes).
- **E8** (`:256-274`) : wikitext PPL exact (x1) **6.83** ; **pool x2 → 2 124 796** ✓ (needle NLL 5.87) ; pool x4 2 250 ; random drop x2 **26.0** ✓, x4 50.3. Contexte exact : « negative reproduction of **the naive reading**, not a refutation of the paper » (PHOTON) ; « keeping exact keys and dropping half is 80 000× better than pooling » (2 124 796/26 ≈ 8.2e4 ✓ cohérent). Audit `:40` fidèle.
- **E9** (`:278-281`) : int8 512 bits/vector vs **344.8 needed (67.4 %)** ✓ ; int4 256 vs **86.1 (33.6 %)** ✓ ; effective rank (participation ratio) **20.6/64 avg, range 3.6–29.6** ✓. Contexte : Gaussian R(D) from covariance eigenvalues vs distortion of int8/int4 **scalar** quantization, 512-token keys, 24 layers × 2 KV heads ; conclusion per-head adaptive allocation, « effective rank 20.6 the number any low-rank KV method should target » ✓. Audit `:41` fidèle (344.8/67.4 %, 86.1/33.6 %).
- **E4/E10 SYNAPSE-LORA** (`:147-174, :283-294, :300`) : E4 latency **6.6–9.0 s/query à N=1M (papier : 1.45–1.93 ms) ~3000× gap** ✓ ; chunks ouverts ~100 % (papier 7.24 %) ; best beta ~1 pas 40 ; avantage 4.9× pas 19.6× ; kNN-16 meilleur (0.320/0.323 vs 1.006/2.260). E10 : synthèse **4.9 s à N=1M** ✓ (« Latency is seconds, not milliseconds » `:294`) ; MSE 0.142 vs Adam 1.022 (7.2×) ; PPL aval non informatif (synth 16.854 / Adam 16.828 / true 16.830 / base 16.833) ; « adapter family too small relative to the model ». Conclusions `:300` : « Latency claims (1.45–1.93 ms at N=1M) do not reproduce : 5–9 s measured (E4, E10) » ✓ = le 4.9 s vs 1.45 ms du task. Audit `:44` fidèle (4.9–7.2× MSE, 4.9 s vs 1.45 ms, PPL non décalé).

Négatifs croisés adjacents : J-39 SYNAPSE-LORA `9.7×` variété 8D mais `1.2×` plein-rang (partiel) ; J-02 int8-only argmax 4/16 FALSE (`experiments README`) → tout claim « exact int8 sans rerank » du bundle doit porter ce verdict ; E1 blocker log-partition est **corrigé dans le repo** (`core/xpv4/xeno_xpv4.c` `xpv4_query_causal` + `xpv4_softmax_merge`, test #14 audit `:15`), pas dans le PDF.

**Verdict : UPLOAD-READY** — TOP10-REPORT est lui-même le registre de contrôles négatifs ; E5/E8/E9/E10 vérifiés chiffre-à-chiffre, contextes exacts (naive-reading E8 ≠ refutation PHOTON ; E5 ≠ prédicteur d'élagage). Publier tel quel **avec** sa propre table « Paper claim vs measured » ; ne pas utiliser ses lignes comme claims positifs sans le delta (E4 19.6×@β40 non reproduit).

---

## Synthèse pour la décision alphaxiv

| Paper | Verdict | Blocage / correctif |
|---|---|---|
| XENO-100M-BITBUCKET | UPLOAD-READY | réserve échelle 100M non re-runt repo + ratio machine-dépendant (454× ici vs 3863× audit) |
| XENO-GIGA-1B | UPLOAD-READY | publier baseline du ratio (scalaire 252× vs vectorisé ~11×) ; « exact » = lattice quantifié (disclaimeré) |
| XENO-TRILLION-40Q | **FIX-AVANT-UPLOAD** | claim « exact partition function with 99.99 % pair-pruning » réfuté famille-mesurée β=4 (J-33 logZ non exact, Gibbs 100 % paires) ; E_min exact tient ; corriger aussi `PAPERS_PDF_42_JEWELS_AUDIT.md:21` « & log Z » 18Q–40Q |
| TOP10-REPORT.pdf | UPLOAD-READY | E5/E8/E9/E10 exacts & contextes corrects ; garder colonne paper-claim |

Non applicables aux 4 papers (signalés pour le bundle seulement) : J-27 CRISPR, J-16 RADIANCE (48.4 % vs 6.3 %), K=16 top-K shortlist 0/16 (moteur XPv4 shortlist), GPU notebook-only (`docs/XENO_PAPERS_GAP_ANALYSIS.md §3`).
