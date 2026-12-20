# GPU eager regression 27.44 -> 17.9 tok/s (-35%) — état de l'issue (2026-12-20)

**Issue ouverte prioritaire (P2 item 5 du plan `docs/IMPROVEMENT_PLAN_FROM_AUDITS_2026-12-20.md`).**
Tant qu'elle n'est pas isolée, **aucun claim speedup eager n'est publiable** (`docs/XENO_PAPERS_GAP_ANALYSIS.md` §4, §7).
Ce document ne fait **que** l'état des lieux : aucun code GPU n'a été touché ni exécuté ici (pas de GPU dans ce chantier).

## 1. Le chiffre et ses deux sources

| run | eager FP16 | eager XENO Top15-4Bit | source |
|---|---|---|---|
| campagne v3.0 | 29.27 tok/s | **27.44 tok/s** (36.45 ms/tok, 709.2 MiB, 68/68) | `papers/XENO_PAPER_CODEX_v3.md:93` |
| rerun contrôle 2026-12-04 (T4) | 24.7 tok/s | **17.9 tok/s** (709.2 MiB, -24.7% VRAM, 68/68) | `papers/XENO_T4_RERUN_2026-12-04.md` §3 (`:74`, `:86`) |

Ce qui **reproduit à l'identique** : `Exact=68/68`, `-24.7%` VRAM, texte généré identique → la régression n'est **pas** une erreur de correction ni un bug d'exactitude.
Ce qui **ne se reproduit pas** : le débit eager XENO lui-même (-35%), et déjà l'eager FP16 (-16% : 29.27 -> 24.7).

## 2. Pistes existantes (fichier:ligne, non exécutées ici)

1. **Composante machine/hôte** : l'eager FP16 baseline a lui-même chuté 29.27 -> 24.7 tok/s (-16%) sur la même T4 rerun
   (`papers/XENO_T4_RERUN_2026-12-04.md:73`). Rapporté au FP16 du même run, XENO passe de 0.94x (v3.0) à **0.72x**
   (rerun) : une partie du -35% est donc un ralentissement toutes-charges de la T4/hôte (thermal/load),
   le reste (-22% rel.) est spécifique au chemin eager XENO. Hypothèse à départager par un rerun avec monitoring SM-clock
   (`core/cuda/README.md:50` : throttle diagnostiqué 780-870 MHz vs 1590 MHz sous charge soutenue ~68 W / 64 °C).
2. **dtype du modèle XENO** : le rerun charge `torch_dtype=torch.bfloat16` pour le modèle XENO alors que la baseline FP16 est
   `float16` (`papers/notebooks/XENOCLEAN_T4_2026-12-04.ipynb` cellule 9, `run_eager` : `m_f` fp16 vs `m_x` bf16 + couches
   `XenoT15Linear`). Sur T4 (Turing), bf16 n'est pas le chemin tensor-core natif : les matmuls bf16 peuvent dégrader le débit
   eager indépendamment des poids Top15-4Bit. À rejouer en fp16 strict pour départager.
3. **Ordonnancement du graphe eager** : le rerun lui-même liste « charge de la T4, version PyTorch, ordonnancement du graphe eager »
   comme causes non isolables avec ce notebook (`papers/XENO_T4_RERUN_2026-12-04.md:86`). `run_eager` alterne `m(nxt, past_key_values=pkv)`
   avec des `XenoT15Linear` customs : tout surcoût Python/hôte par step (pack/unpack CSR exceptions par step, `lm_head` remplacé)
   frappe le débit eager et disparaît en CUDAGraph — or **le CUDAGraph XENO, lui, est plus rapide au rerun** (148.1 vs 144.8 tok/s B=1,
   `:75`). La régression est donc spécifique au mode eager.
4. **Kernels encore notebook-only** : `Top7-3Bit` v2.1 (`lut64`+`SELP`) CUDA n'est pas extrait dans `core/cuda/` — piégé dans
   `papers/notebooks/XENOCLEAN_T4_2026-12-04.ipynb` (`docs/research/PAPERS_MATH_JEWELS_AUDIT.md:139`) ; le rerun ne rejoue pas
   toute la campagne v3 (pas de baseline FP16 CUDAGraph, pas de B=256, pas de moteur INT8) `:87`. Sans source CUDA repo,
   aucune des deux mesures eager n'est re-runnable indépendamment.

## 3. Où chercher ensuite (sans GPU ici)

- `papers/notebooks/XENOCLEAN_T4_2026-12-04.ipynb` **cellule 9** : `run_eager(m, n_new=64)` (FP16 vs XENO Top15-4Bit, 68/68) puis le bench CUDAGraph B=1/512/1024 ; **cellule 8** (markdown) décrit le setup bout-en-bout.
- `papers/XENO_T4_RERUN_2026-12-04.md` §2-§4 : tableau run-vs-run (`:70-:80`) et écarts à ne pas masquer (`:86-:89`).
- `papers/XENO_PAPER_CODEX_v3.md:93` : le chiffre v3.0 d'origine (27.44 tok/s).
- `core/cuda/README.md:58` : enregistrement de l'écart, root cause ouverte ; `:50` throttle diagnostic.
- `docs/XENO_PAPERS_GAP_ANALYSIS.md:124-126,192-193` : issue ouverte, aucun claim speedup eager publiable.
- `docs/research/xeno-u/tok-s-top10-top25.md:47` : 27.44 eager -> 144.8 tok/s graph B=1 (re-run) ; `t4-tokens-per-second.md:33` contexte 3B.
- `papers/notebooks/XENO_T4_NEXT_2026_12_15.ipynb` (cellule ~298) et `archive/XENO_T4_NEXT_2026_12-15.ipynb:101` : reprises de l'issue.

## 4. Ce qu'il faudrait pour la fermer (prochaine session GPU)

1. Rejouer `run_eager` FP16 vs XENO **en fp16 strict** sur la même T4, 3 répétitions, avec `nvidia-smi` SM-clock loggé.
2. Baseline FP16 **CUDAGraph** (absente du rerun) pour séparer eager-vs-graph par dtype.
3. `torch.profiler` sur 16 steps eager XENO pour localiser le step coûteux (hôte vs noyau).
4. Extraire les noyaux CUDA Top15-4Bit/Top7-3Bit de la cellule 9 vers `core/cuda/` pour un re-run hors notebook.

Résidu : rien n'a été exécuté sur GPU dans ce chantier (aucun GPU disponible ici) ; toutes les pistes ci-dessus sont des lectures
fichier:ligne, à confirmer sur T4. Le chiffre 0.94x -> 0.72x (rel. FP16 même run) est une dérivation arithmétique des deux tables,
pas une mesure nouvelle.
