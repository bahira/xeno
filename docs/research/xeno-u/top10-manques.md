# Top 10 de ce qui nous manque (incontournable) - tok/s

Mis à jour le 18/12/2026 (v3), après le run combos. Statut : FAIT / NOTEBOOK (prêt à lancer)
/ BLOQUÉ (ressource externe) / OUVERT (pas encore tranché).

| # | Manque | Pourquoi c'est incontournable | Ce qui le tranche | Statut |
|---|---|---|---|---|
| 1 | Lancer `xeno_t4_gaps.ipynb` | 4 questions en un run : SDPA contrôlé, graph+manuel, spec gamma sweep, XPv4 sur vrai KV long. Jamais exécuté. | Le run lui-même. | NOTEBOOK |
| 2 | Le run comparatif unique des kernels | lm_head 1.11x vs 0.66x, cuBLAS 1.26x vs 0.54x restent en désaccord. | Un processus, mêmes données, compteurs séparés. | OUVERT (harnais C à écrire ; `gemv_bench` segfault sous MinGW mais tourne en CI Linux) |
| 3 | Parité fp16 avec HF | Le graph gagne 3.4-6.4x mais `exact=False` à tous les B (ordre d'accumulation). C'est la limite de ce que "plus rapide" veut dire. | Variante graph+SDPA mesurée (dans l'apothéose v2, pas encore relancée) + documenter la limite. | OUVERT |
| 4 | Qwen4 High-RAM + MTP-2 | Les références 38.46-61.63 tok/s existent mais n'ont pas été reproduites dans nos runs (15.87 sans High-RAM). | Champion partie II avec High-RAM et `--spec-type` si supporté. | OUVERT |
| 5 | Le mode-3 exploité par le loader `.xnt` | Le fix (5.62x bit-exact) est dans le kernel ; le chargement de modèles passe-t-il par ce chemin ? | Vérifier `qwen4_xnt` / `xeno_inf` et mesurer un chargement réel. | OUVERT |
| 6 | Upload du ledger HF | Dry run fait (49 ajouts + 3 modifiés) ; l'écriture publique attend l'accord. | Accord explicite. | BLOQUÉ |
| 7 | Publication PyPI du CLI | Action publique. | Accord explicite. | BLOQUÉ |
| 8 | Qwen4 IQ1_S sans High-RAM | Le plus petit quant (21.27 GB) jamais mesuré en paging. | Champion `QUANT="UD-IQ1_S"`. | NOTEBOOK |
| 9 | La ligne "manuel" re-mesurée | Le run combos avait un bug (lambda vide) ; le notebook est corrigé mais pas relancé. | Run des combos v2. | NOTEBOOK |
| 10 | XPv4 sortie complète avec rerank FP32 | Le probe d'argmax donne 30.5x (T=8960) mais notre XenoExactKVHead donne 1.0x/0.3x sur la sortie - même données, mesures différentes. | XenoExactKVHead + rerank, même T. | OUVERT |

## Fermé récemment

- Mode-3 `.xnt` : corrigé et confirmé sur T4 - bit-exact dans les deux modes,
  **5.62x** plus rapide (3.858 vs 0.687 GB/s).
- Graph + batch : se multiplient - **1851.16 tok/s à B=16** (3.37x), meilleur débit.
- Graph + boucle maison : 124.54 tok/s (3.65x) à B=1.
- Batch seul : 15.56x à B=16. SDPA : 1.23-1.24x (reproduit 3 fois).
- Qwen4 sans High-RAM : 15.87 tok/s (ncmoe=8), 3.50 au split par défaut.
- VocabHorizon : vérificateur uniquement (0.25x en boucle réelle, 46-48x en op isolé).
- Attention linéaire : exacte sur T4, ne gagne qu'au-delà de ~2-4K tokens.
