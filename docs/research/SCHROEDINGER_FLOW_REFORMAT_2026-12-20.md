# Reformat XENO-SCHRÖDINGER-FLOW pour upload alphaxiv — journal (2026-12-20)

**Décision** (issue : reformater le paper en outil de diagnostic avec ses limites avant upload alphaxiv).

## Ce qui a changé dans `papers/XENO-SCHRÖDINGER-FLOW.md`

1. **Bloc « Evidence status »** sous l'en-tête : provenance des chiffres §4 (un seul run C/OpenMP 8-core AVX2, manifolds toroïdaux synthétiques 16 modes), re-run indépendant NumPy `N=2^16` (`scripts/xeno_schrodinger_flow.py`, `docs/goal/RESULTS.md` §M2) qui reproduit l'exactitude (`lnZ` bit-identique, err `D*` ≤ 1e-14) et le collapse qualitatif `N_eff` **mais pas** les taux d'ouverture (16–100% vs 0.061–1.68%) ; benchmarks réels VAE-latents **non mesurés** nulle part dans le repo.
2. **§5 Limitations durcies** (4 nouveaux points) :
   - **Pruning-efficiency conditionnelle** : taux < 0.1% / sub-ms seulement si épaisseur transverse ≪ σ et requête près du manifold ; saturation 1/16 sous bruit transverse (§4.3), collapse loose-cluster 99.34% (XPv4), port NumPy 16–100%.
   - **KD-Quickselect ne transfère pas aux KV caches réels** : dégradation du taux d'ouverture 2×–5× vs ordre temporel sur clés Qwen post-RoPE réelles (`real-kv-validation/RESULTS.md`) ; garder l'ordre temporel ou re-valider l'arbre.
   - **Observables de manifold ≠ prédicteurs de sparsité** : LID vs entropie d'attention Spearman ρ = −0.048 (p = 0.38) sur 336 têtes Qwen2.5 réelles (`TOP10-REPORT.pdf` E5) ; `N_eff` revendiqué seulement comme garde-fou flat-attention vérifié (Python KV réel Qwen2.5-0.5B : sharp 13.7 vs flat 1023.7, `real-kv-validation/`).
   - **Milestone réel non mesuré** : aucun chiffre sur latents VAE réels (CIFAR/ImageNet/CelebA) dans le repo ; headline = synthétique seulement jusqu'à nouvel ordre.
3. **Abstract + Conclusion** : qualificatifs « synthetic clustered manifolds/benchmark » ajoutés sur les claims de vitesse/ouverture.

## PDF regénéré

`scripts/md2pdf.py papers/XENO-SCHRÖDINGER-FLOW.md papers/XENO-SCHRÖDINGER-FLOW.pdf` → 518 KiB, 242 formules, OK. Copie syncopée vers `papers/pdf/XENO-SCHRÖDINGER-FLOW.pdf` (530 183 o) pour garder la collection des 42 à jour.

## Vérifié / non vérifié

- Vérifié : les re-runs M2 cités existent bien dans `docs/goal/RESULTS.md` lignes 6–34 (lu avant édition) ; `scripts/xeno_schrodinger_flow.py` existe (ligne 1 du docstring référence le paper).
- Non re-vérifié dans ce journal : le chiffre exact ρ = −0.048 dans `TOP10-REPORT.pdf` E5 (lecture PDF en cours par sous-agent scale/quantum) ; la citation « sharp 13.7 vs flat 1023.7 » provient de `docs/research/PAPERS_MATH_JEWELS_AUDIT.md` ligne 223, fichier source `real-kv-validation` non re-ouvert ligne par ligne.
- Risque résiduel : si le sous-agent scale corrige le contexte E5 (ex. p-valeur ou n têtes différent), propager la correction dans le bloc §5 avant upload.
