# Top 10 must-haves #3 - 2026-12-19 (nuit)

Quatrième vague, disjointe des listes précédentes (grep des docs avant chaque
ligne : `docs/TOP10-MUSTHAVES*.md`, `docs/TOP25-NEXT-2026-12-19.md`,
`docs/ROADMAP_INNOVATION.md`, `docs/SSS_TOP25_STATUS*.md`). Rien ici n'est
implémenté : chaque ligne est une piste avec son levier. Les items #1, #7, #12,
#21, #23, #24, #25 du Top 25 ayant été livrés cette nuit, cette liste vise les
trous restants - sécurité du store, preuve du log, flux borné en mémoire.

| # | Item | Levier | Effort |
|---|---|---|---|
| 1 | `xeno_cdc verify-store` : audit du store contre les noms SHA | La corruption silencieuse d'un chunk est indétectable aujourd'hui tant qu'aucun manifest ne le relit ; un audit complet rend le store auto-vérifiable. | S |
| 2 | Recherche multi-aiguilles (Aho-Corasick) dans `xeno_stream search` | Une passe décode les blocs une fois pour N aiguilles au lieu de N passes ; se combine au filtre bottom-k. | M |
| 3 | Compaction de `xeno_log` avec preuve de continuité | Réécrire un log (entrées retenues, nouvelles positions) en publiant une preuve que la nouvelle tête prolonge l'ancienne : rétention sans casser l'auditabilité. | M |
| 4 | `xeno_audio` stéréo mid/side | Sur la musique, prédire (L+R)/2 et (L-R) au lieu de L et R séparés : gain attendu sur les fichiers corrélés stéréo. | S |
| 5 | Fuzzing différentiel continu du décodeur XN27 en CI | Corpus golden + mutations, gcc vs clang, ASAN/UBSAN : le décodeur hostile est déjà durci, le fuzz continu prouve qu'il le reste. | M |
| 6 | Reprise d'encodage après crash (`xeno_stream encode` reprenable) | Un `.part` garde les blocs déjà compressés et vérifiés : un encode de 10 GB interrompu ne repart pas de zéro. | M |
| 7 | `xeno_log repair` : tronquer une queue non commitée | Le format promet que la queue non commitée est ignorée à la reprise ; aucun outil ne la nettoie ni ne la prouve aujourd'hui. | S |
| 8 | Harnais de conformité XN27 (`xeno_conform`) | Rejoue vecteurs golden + cas hostiles sur une implémentation tierce : la spec (`docs/XN27-SPEC.md`) devient exécutable, pas seulement lisible. | M |
| 9 | `xeno_seal` en flux borné en mémoire | Sceller/vérifier un fichier plus gros que la RAM (lecture par blocs), là où tout le reste du parc lit en RAM. | M |
| 10 | Tableau de ratios reproductible en CI (artefact) | Un tableau stable par corpus et par outil (jamais de ms de runner) publié comme artefact : les régressions de ratio deviennent visibles commit par commit. | S |

## Statut

- #1 livré : `xeno_cdc verify-store` (store propre PASS, chunk corrompu nommé et FAIL).
- #2 livré : `xeno_stream search --needles` (Aho-Corasick compact, une passe, OOM-clean).
- #4 livré : mid/side stéréo par bloc, choix exact (corrélé 2x plus petit, jamais de perte).
- #5 livré : fuzz différentiel semé en CI (300 cas gcc vs clang identiques au bit près).
- #6 livré : `xeno_stream encode --resume` (journal `.part.idx` vérifié, `--stop-after`).
- #7 livré : `xeno_log repair` (queue non commitée ou en-tête déchiré reconstruit).
- #8 livré (partiel) : paires (entrée, XN27) réelles dans `tests/vectors/`, re-diffées en CI.
- #10 livré : `tests/xeno_ratio_table.py` + `tests/ratio_table.json`, gate CI sur les
  tailles exactes (jamais de ms).
- #3 livré : `xeno_log compact` (sous-ensemble re-chaîné derrière un enregistrement
  d'ancrage XLC1 qui commet l'ancien head ; source non vérifiée refusée).
- #9 livré : `xeno_seal verify --stream` (front de Merkle O(log n) mémoire, prouvé
  égal à `merkle_root` pour n = 0..512 par `xeno_seal selftest`).
- Les 10 items de cette liste sont livrés ; les suites sont dans
  `docs/TOP25-NEXT-2026-12-19.md`.

## Notes

- #1 est le pendant lecture du store : `xeno_cdc get` vérifie déjà chaque chunk
  qu'il relit ; l'audit vérifie ce que personne ne relit.
- #2 réutilise le sidecar SKT1 livré cette nuit (le filtre reste valable pour
  chaque aiguille).
- #5 est adjacent au fuzz existant (`tests/fuzz_xeno.c`) mais en CI continue
  avec comparaison croisée des compilateurs, pas un fuzz one-shot.
- #7 complète l'ancrage XLA1 : un log réparé doit toujours vérifier contre son
  anchor (sinon la réparation est refusée).
- #9 est distinct de `mini` (vérification seule) : ici c'est le scellement qui
  écrit, en flux.
