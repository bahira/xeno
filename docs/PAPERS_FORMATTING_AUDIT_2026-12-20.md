# Rapport — audit & correction des formules cassées dans le corpus papers (2026-12-20)

## Méthode
1. **Détection** (`audit_papers.py`) : pour chaque PDF de `papers/pdf/` + `papers/` (~50 fichiers), extraction de la couche texte pypdf et comptage de deux signatures de l'artefact « dump de formules vertical » : `drops` = lignes plates égales, après normalisation, à la concaténation du run de tokens juste avant (doublon **prouvable**) ; `frag` = lignes-fragments ≤ 10 caractères. Matching basename PDF ↔ MD sur 6 dossiers sources de la machine.
2. **Correction** (`merge_math.py` + `fix_batch.py`) : règle conservatrice, sans interprétation —
   - une ligne aplatie n'est supprimée **que si** elle égale exactement (normalisée) la concaténation du run précédent ;
   - recollage des runs de formules sans séparateur, prose reflowée paragraphe par paragraphe ;
   - titres/listes/tables/code fences préservés ligne par ligne.
3. **Vérification** par paper : chaque mot > 40 caractères de prose de l'ancien texte doit être présent dans le nouveau (modulo whitespace). Statut OK = 0 manquant.

## Résultat global
- 21 papers flaggés ; **19 corrigés, 19/19 statut OK** (aucune prose perdue).
- 7 papers exclus volontairement car leur MD repo est déjà propre et leur PDF sain (`pdf drops = 0`) : XENOTRUEPAPER, XPv4, XENO-MPPI, XENO-SCHRÖDINGER-FLOW, XENO_PAPER_CODEX_v2, XENO_PAPER_CODEX_v3, XENO_T4_RERUN.
- Déjà corrigé au tour précédent : `Arbitrary-Subset Marginalization over 1M` (7 pages → 2, 16 doublons).

## Papers corrigés (19) — doublons exacts retirés
CRISPR (8) · Data-Driven Subgrid-Scale LES Turbulence (12) · Exact Continuous-Query Retrieval over 100M (8) · Program-Synth (10) · RADIANCE (16) · Spectral Heat-Kernel Forensics (13) · Sub-Millisecond Bayesian Hypocenter (10) · XENO-3BODY-CHAOS (10) · XENO-ACOUSTIC-SURGERY (15) · XENO-BLIND-ISOMETRY (10) · XENO-CAUSAL-RUNG3ANMORE (16) · XENO-DP-ORACLE (25) · XENO-HEAR-THE-DRUM (5) · XENO-HESTON-COV (20) · XENO-KESSLER-ORBIT (3) · XENO-KNOT-B3 (7) · XENO-METABOLIC-FBA (6) · XENO-SHANNON-RD (12) · XPv4-EXACT-FACTORIZED-EVALUATION (7)

## Livrables
- PDFs corrigés **en place** : `papers/pdf/<nom>.pdf` (+ `papers/<nom>.pdf` quand la copie existe).
- MD nettoyés : `papers/<nom>.md` (aucun n'existait dans le repo pour ces papers PDF-only).
- **Originaux intacts** : `C:\Users\Yuri\AppData\Local\Temp\opencode\papers_backup\` (38 PDFs + les .clean.md/.clean.pdf + REPORT.txt).
- Vérification visuelle : pages 1 re-rendues et inspectées sur échantillon (Heston-COV, CRISPR, Arbitrary) → prose continue, formules inline lisibles.

## Réserves honnêtes
- **Pagination changée** : les versions corrigées font moins de pages (ex. Heston 7 → 2) car les piles verticales disparaissent. Les citations `p<page>L<ligne>` du `CORRIGENDUM-UPLOAD-2026-12-20.md` se réfèrent aux **PDF originaux** (sauvegardés) — le contenu est préservé (vérifié mot à mot) mais pas la numérotation.
- Quelques copies partielles de formules restent dupliquées inline (le dump entrelace des copies non exactement égales) : non retirées car cela demanderait d'interpréter les mathématiques.
- `TOP10-REPORT` : pas de MD correspondant sur la machine → non touché.
- Non corrigés (seuil non atteint : drops ≤ 2 et faible frag) : Exact 40-Qubit, Exact Bound-Pruned TT, Greedy Rank-1 CP, Repulsive Ascent, Sub-11 ms GIGA-1B, XENO-FMM-64D, XENO-RICCI-DIMENSION, XENO-SYNAPSE-LORA, Zero-Epoch KRR, Zero-MCMC Exoplanet, Compact RFF, Anchor-Conditioned Protein Loop, XENO-HESTON... (voir table d'audit). Repassables sur demande avec le même outillage.
