# Améliorer XENO grâce aux audits CI/crosschecks — plan priorisé (2026-12-20)

Sources : `docs/UPLOAD_BUNDLE_BRIEF_2026-12-20.md`, `CI_COVERAGE_MATRIX_2026-12-20.md`, crosschecks du 2026-12-20,
registres négatifs (`bahira/experiments` NEGATIVE-RESULTS, `real-kv-validation/RESULTS.md`).

---

## P0 — Ce qui bloque l'upload (correctifs papers, déjà listés)
1. 40Q : scoper logZ (full-Gibbs ou borne de masse tronquée) ; code `xeno_xpv4_scale.c:882` fenêtre `Et<=E_best+margin_E` — publier la masse tronquée ou désactiver l'élagage Gibbs par défaut pour logZ.
2. Ricci : † à citer/retirer ; baseline brute-force à mesurer (CI j22-style) ; caveat KD-Quickselect réel.
3. DP-Oracle : mesurer baseline brute-force + fraction élaguée avant de revendiquer « pruning accélère ».
4. Blind : titre/abstract à re-qualifier ; valeurs |ΔlnZ|/|ΔE[V]| à réinsérer en texte (aujourd'hui images illisibles).

## P1 — Trouer les preuves CI (code, petit effort, gros gain de crédibilité)
1. **Asserts sur les benches qui impriment sans vérifier** : `benchmarks/bench_t3.c` (throughput imprimé seulement) → budget de régression comme `scripts/bench_regression.py --budget 0.25` déjà en place pour bench_xpv4_cpu. Étendre le pattern à tANS/Top7-3Bit GiB/s et RFO ratios (machine-fingerprint commité dans bench-data, comparaisons cross-day propres).
2. **CTest chiffré pour 1T==8T / Freivalds / bucket** : aujourd'hui aucun test CI reproduit le chiffre (`grep tests/ 0 hit « 1T==8T »`) alors que `core/exact/` existe et tourne local — un test CTest suffit.
3. **phi32 exhaustif en CI** : repo = phi16 exhaustif + edge cases phi32 seulement ; soit générer le sweep 2^32 en CI job dédié (quelques minutes) soit scoper le claim paper à phi16+edge.
4. **Wiring `real-kv-validation/test_xpv4_rotation.py` dans CI** (exactness rotation vérifiée live 77/77 mais hors workflows) + `tests/test_private_key_rotation.py` déjà vert.
5. **Doc-drift gate sur les headline papers** : pattern `omega-inference benchmarks/repro_manifest.py` (25/25) — pin chaque chiffre bundle à un output CI commité, exit 1 sur stale.

## P2 — Réaligner les defaults sur les négatifs mesurés (performance réelle)
1. **Ordre temporel par défaut sur KV réel** : KD-Quickselect dégrade l'open-rate 2–5× (`real-kv-validation/README.md:127-139`) — garder KD-tree seulement synthétique/clusterisé ou derrière flag.
2. **Rerank par défaut en batch B≥8** : CI réel QKV D128 T4096 = 0.8× sans rerank, hits 16/16 avec (`xpv4_rerank_T4096.txt`) → le claim paper B=16 75–80× ne tient que synthétique clusterisé ; default rerank.
3. **Garde-fous déjà validés à câbler par défaut** : `N_eff` flat-attention short-circuit (sharp 13.7 vs flat 1023.7 réel), `4.5S+A+R` éviction (+2.77 pts vs H2O réel) dans LoopKV v2 existant — vérifier activation par défaut, pas optionnelle.
4. **Ne pas réintroduire les réfutés** : silu.fast garde minimax-5 (top-1 0.612 sinon), Q6/Q8 lossy jamais par défaut (PPL ×14.86–22.50), bucket-GEMV CPU réservé audit (`0.040×`), Fractal-L1 poids réels +0.01–0.12 pt seulement.
5. **17.9 vs 27.44 tok/s eager (−35 %) inexpliqué** : issue ouverte prioritaire — tant qu'il n'est pas isolé, aucun claim speedup eager publiable (gap analysis §4).

## P3 — Extraire les sources manquantes (claims → reproductibles)
`docs/VERIFIED.md:253` liste les blocs AI Studio absents du repo (v6 tANS, XENO-LOCAL-KRR, XENO-SYNAPSE-LORA, MPPI, Heston pricing, CRISPR…) : extraire dans le repo les blocs derrière les claims papers du bundle (Heston 3 prix/3.02 ms, SYNAPSE-LORA latence) — sinon basculer ces lignes en « claims » avec caveat, pas en résultats.

## P4 — Process
1. **Rescheduler bench experiments** : aucun run bench depuis le 12-15 (run 29) ; outputs du bundle datés 12-13/12-15 — cron hebdo + dispatch r1_lid/j15 déjà lancé (02:46Z).
2. **Machine fingerprint dans les papers** : timings C/Linux 8-core GCC12 cités sans bench publié → publier bench+profile ou retirer (MPPI P1–P4) ; bench-data runner profile = modèle.
3. **Estimator Ricci vs feed J-13** : feed substitue Levina-Bickel ≠ Ricci paper (scope reduction signalée) — réconcilier script/paper avant upload Ricci.
4. **DOI Zenodo** : réconcilier les 3 valeurs (25120890/25120889/25122211) à la source avant toute citation paper.

Priorité courte : P0 débloque l'upload ; P1 transforme « run vert » en « paper prouvé » ; P2 récupère la perf réelle que les négatifs ont déjà mesurée ; P3 ferme les claims sans source ; P4 évite la dérive.