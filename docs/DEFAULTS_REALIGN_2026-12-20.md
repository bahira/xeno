# P2 — Réalignement des defaults sur les négatifs mesurés (2026-12-20)

Chantier P2 du plan `docs/IMPROVEMENT_PLAN_FROM_AUDITS_2026-12-20.md`. Items 1–5.
Méthode : lire P2, vérifier chaque default dans le code (pas seulement les docs), changer le minimum,
tests verts après chaque changement (ctest local / gcc direct / run script réel).

---

## Item 1 — Ordre temporel par défaut sur KV réel (KD-Quickselect)

**Fait : CONFORME déjà — aucun default KD-Quickselect sur KV réel nulle part ; vérification fichier:ligne + flag-off du seul site sans flag.**

Preuves (audit sous-agent `explore`, recoupé ici) :
- `core/xpv4/xeno_xpv4.c:392` `xpv4_create` : super-pages `t0 = p*256` (`:531-538`), chunks `t0 = c*16` (`:516-528`) **contigus temporels**, aucun réordonnancement, signature sans paramètre KD (`core/xpv4/xeno_xpv4.h:62`).
- `core/xeno_xpv4.h:893-923` `xeno_xpv4_build` : « Copy & pad keys » dans l'ordre d'entrée.
- `core/bf16/xeno_loopkv_v2.c:122-127` : « Preserve temporal causal order », pages temporelles contiguës `:137-140` ; aucun KD dans `core/bf16/` (grep néant).
- `benchmarks/validate_kv_rank_qwen.py:162` index `xpv4_create(K_h,...)` en ordre temporel sur Qwen réel ; `xl/xeno_kernels.xl:142-169` top-k temporel.
- Aucune implémentation C/OpenMP du KD-Quickselect n'existe dans le repo (le papier `papers/XPv4.md:52` dit « optionally » ; code absent) ; le KD n'existe qu'en Python mesure : `real-kv-validation/papers_upgrade.py:131-145` (`kd_order`, split médian max-spread, feuille 16) et `scripts/xeno_schrodinger_flow.py:28-58` / `scripts/xeno_mppi_pendulum.py:53-73` (**synthétique**, pas KV réel).
- Règle déjà codifiée : `docs/research/PAPERS_MATH_JEWELS_AUDIT.md:105`, `papers/XENO-SCHRÖDINGER-FLOW.md:111`, `docs/UPLOAD_BUNDLE_BRIEF_2026-12-20.md:40`.

**Changement appliqué (le seul site KD-sur-réel sans flag) :** `real-kv-validation/papers_upgrade.py` §4 passé **derrière `--kd`, OFF par défaut** (KD_OFF guard `:129-131`, exécution wrapée `:146-160`) ; README Result 8 annoté opt-in (`real-kv-validation/README.md:139-141`) et table `:25`. Le négatif mesuré (Result 8 : ouvertures L0 0.78→2.27 %, L12 3.12→15.04 %, L23 21.09→42.58 %) reste reproductible avec `python papers_upgrade.py --kd`.

Tests dépendant du KD par défaut : **aucun** (grep tests/) ; au contraire les tests verrouillent l'ordre temporel (`tests/test_v9_jewels.c:288` « topk not strictly temporal », `tests/test_xpv4_codex_v8.c:483-490` identité d'index). Rien ne casse.
Faux amis écartés : `XENO_FWD_ORDER` = ordre GEMM ; `clustered_kv_pages.build(clustered=True)` = k-means angulaire **explicite dans les tests seuls** (`tests/test_clustered_post_rope_kv.py:37-38`), jamais branché sur KV réel par défaut ; `xpv4_simhash_gray_sort` opt-in test-only.

## Item 2 — Rerank int8→FP32 par défaut en batch

**Fait : rerank (K_raw/V_raw) câblé par défaut ON sur le chemin KV réel du repo ; exactness vérifiée run réel PASS.**

- Code du rerank : `core/xpv4/xeno_xpv4.c:613-624` `eval_token_score` → `dot_f32_exact` dès que `K_raw_opt != NULL` (probe `:742` et chunk pass `:838` déjà exacts avec raw) ; `accum_token_v` V exact `:626-634`. Le correctif J-02 « élire sur les scores exacts » est déjà dans le repo (probe exact quand raw passé, élection `sc > m_best` sur scores exacts) ; le verdict « int8-seul n'est jamais exact sur réel » (`docs/research/xeno-u/experiments-repo.md:32-34`, J-02 4/16) s'appliquait au chemin `NULL,NULL`.
- **Changement :** `benchmarks/validate_kv_rank_qwen.py:169-172` (remplacement réel de `Qwen2Attention` par `xpv4_query_causal` sur Qwen2.5-0.5B-Instruct, modes int8/adaptive/int4) passe désormais `K_h.ctypes.data_as(fp), V_h.ctypes.data_as(fp)` au lieu de `None, None` → rerank ON par défaut, Tier-0 int8/int4 ne porte plus que les bornes.
- **Test vert (run local, seq=64, CPU) :** `PASS: Real Qwen2.5-0.5B-Instruct KV-Rank + Causal XPv4 routing verified.` — LogitCos 0.999978, AttnCos 0.999880, Top1Agree 95.74 %, asserts `results["int8"][2] > 0.995` et adaptatif ≥ int4 verts ; les trois modes (int8/adaptive/int4) donnent des sorties rerank-exactes identiques (DeltaPPL +0.0234 chacun vs baseline BF16), exactness gardée quel que soit Tier-0 — cohérent avec « hits 16/16 avec rerank » CI (`xpv4_rerank_T4096.txt` : B=1 1/1, B=8 8/8, B=16 16/16, min_cos 1.000000).
- Entrée batch `xpv4_query_batch_thermo(idx,Q_batch,B,...,K_raw_opt,V_raw_opt,...)` (`core/xpv4/xeno_xpv4.c:1000-1017`) : rerank déjà disponible par paramètres ; le flag de rerank du harnais CI (`-DXP_FP32_RERANK`, workflow `rerank=0/1`) vit dans bahira/experiments (clone read-only, hors repo) — signalé, non modifié ici.

## Item 3 — Garde-fous par défaut dans XENO-LoopKV v2

**Fait : éviction `4.5S+A+R` déjà par défaut où câblée ; court-circuit flat-attention `N_eff` activé par défaut dans `xeno_loopkv_prune_l2_pages` (tests verts).**

- Éviction : `xeno_loopkv_evict_scores_f32` + `xeno_loopkv_select_topk` appelés **inconditionnellement** dès que le cache dépasse le budget dans le seul intégrateur réel `benchmarks/validate_issue13_selfspec_qwen.py:124-162,255-257,355-357` (`loopkv_budget=48/72`, sink=4, recent=24) — pas de flag optionnel, déjà défaut. Preuve négatif : `SPEAR-FAST-SLOTS.md:219-224` spear vs H2O +1.69 pts@8× / +2.77 pts@4× réel (`real-kv-validation/RESULTS_SPEAR_KV_EVICT.log`).
- Court-circuit flat-attention : avant ce chantier, `is_flat_attention` n'était **qu'un drapeau** calculé dans `xeno_loopkv_prune_l2_pages.c:292` (`neff > 0.25*n_keys`), jamais court-circuité, et l'audit thermo était sauté quand `thermo_out==NULL`.
- **Changement `core/bf16/xeno_loopkv_v2.c` :** l'audit thermodynamique 1-passe tourne **toujours** (buffer local quand l'appelant passe NULL, `:258-262`), et **dès `is_flat_attention==1` la fonction retourne toutes les pages** (`:308-312`, brute force exact, pruning par bornes inutile en régime plat : réel sharp N_eff 13.7 vs flat 1023.7, `docs/UPLOAD_BUNDLE_BRIEF_2026-12-20.md:42`). `shortcut:` commenté (`:306-307` : buffer caller doit contenir n_pages).
- **Tests verts :** `tests/test_v9_jewels.c` recompilé gcc direct (mingw) → `=== ALL v0.9 WAVE 1 & WAVE 2 MATHEMATICAL JEWEL TESTS PASSED ===`, Wave 2C « 4.5S+A+R OK | 1-Spike Peel 10.36x | 1/64 pages | N_eff sharp=13.7 vs flat=1023.7 » ; sharp `is_flat==0` et flat `is_flat==1` inchangés. Compile propre `-Wall -Wextra` (0 warning).

## Item 4 — Réfutés non réintroduits : vérifié, aucun default en défaut

| réfuté | vérification | verdict |
|---|---|---|
| `silu.fast` (top-1 0.612, inversion sémantique) | `spear_silu_fast` défini seulement dans `benchmarks/xeno_spear_act.c:50` + benches ; production `core/bf16/xeno_bf16_v3.c:1928-1937` `spear_swiglu_fwd` = sigmoïde Taylor deg5 + RCP-NR ; erreur max mesurée (replication fp64 des coeffs `:1906-1926`) : **max abs err silu 7.3e-7, rel 3.7e-6** (vs silu.fast 4.05e-1) ; `spear_silu_f32_v3` minimax-5 (err 1.66e-6 < 2e-6 PASS) présent seulement dans `xenocc/tests/test_codegen_parity.c:15,33` + ledger | CONFORME, silu.fast absent des defaults |
| Q6/Q8 lossy (PPL ×14.86–22.50) | `xq6_pack/xq8_pack` seulement `usecases/xeno_q6q8/{demo.c,xeno_q6q8.h}` ; `xnt.py` aucun Q6/Q8 ; intégration llama.cpp « not started » (`docs/XENO_PAPERS_GAP_ANALYSIS.md:117`) | CONFORME non-default |
| bucket-GEMV CPU (0.040×, 25× lent) | `xeno_bucket_gemv_vpmaddwd_avx2` seulement `usecases/xeno_suite/{xeno_bucket.c,test_bucket.c,xeno_bucket.py}` audit/déterminisme ; core/exact bucket = exact associatif opt-in ; aucun default inference ne l'appelle | CONFORME réservé audit |
| Fractal-L1 poids réels +0.01–0.12 pt | `04_fractal_l1_tans.c` prototype usecase ; grep `core/` fractal = 0 hit ; codec default = bf16 v3/tANS11 lossless | CONFORME non-default |

Aucun correctif nécessaire (item 4 = vérification).

## Item 5 — 17.9 vs 27.44 tok/s eager (−35 %) : documentation seule, aucun code GPU touché

`docs/GPU_EAGER_REGRESSION_STATUS_2026-12-20.md` écrit (état de l'issue, pistes fichier:ligne, rien exécuté sur GPU) : composante machine (FP16 eager −16 % sur le même rerun), dtype bf16-vs-fp16 du modèle XENO dans `run_eager` (notebook cellule 9), eager-vs-graph (CUDAGraph XENO lui plus rapide au rerun), kernels CUDA notebook-only non extraits. Pistes : `papers/XENO_T4_RERUN_2026-12-04.md:73-89`, `papers/notebooks/XENOCLEAN_T4_2026-12-04.ipynb` cellule 9 (+ cellule 8 markdown), `core/cuda/README.md:50,58`, `docs/XENO_PAPERS_GAP_ANALYSIS.md:124-126,192-193`, `papers/XENO_PAPER_CODEX_v3.md:93`, `docs/research/xeno-u/tok-s-top10-top25.md:47`. Dérivation 0.94×→0.72× rel-FP16 = arithmétique des deux tables, pas mesure nouvelle.

---

## Fichiers modifiés (working tree, rien pushé)

- `core/bf16/xeno_loopkv_v2.c` — court-circuit flat-attention par défaut + audit toujours armé
- `benchmarks/validate_kv_rank_qwen.py` — rerank ON par défaut (raw K/V au lieu de NULL)
- `real-kv-validation/papers_upgrade.py` — §4 KD derrière `--kd` OFF par défaut
- `real-kv-validation/README.md` — annotation opt-in Result 8 + table ligne 25
- `docs/GPU_EAGER_REGRESSION_STATUS_2026-12-20.md` — nouveau (item 5)
- `docs/DEFAULTS_REALIGN_2026-12-20.md` — ce rapport
- artifacts locaux non commités : `build/lib/xeno_xpv4_codex.dll` + mingw runtime dlls copiées pour le run script (dépendances de test local, pas du repo)

Résidu : item 2 « batch B≥8 » n'a pas de batch API C/Python dans ce repo au-delà de `xpv4_query_batch_thermo` (rerank par paramètres, caller = test seul) ; le flag `rerank=0/1` du workflow CI vit dans bahira/experiments (clone read-only) — signalé au parent pour décision. Item 5 non exécutable sans GPU ici.
