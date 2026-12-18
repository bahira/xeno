# Combos T4 : ce qui se multiplie quand on empile les leviers

Source : `notebooks/xeno_t4_combos.ipynb` exécuté sur Colab T4 (torch 2.14.1+cu130,
transformers 5.24.1), `bahira/xeno` à `0490761` (v1) et `c442770` (v2). Chiffres recopiés
des cellules.

## A. CUDA graph + batch : ils se multiplient (la question du run)

Run v2 (ligne "manuel" corrigée), entre parenthèses le run v1 quand il diffère :

| B | `generate` tok/s | manuel tok/s | graph tok/s | graph vs generate |
|---:|---:|---:|---:|---:|
| 1 | 34.95 (20.09) | 24.22 (bug) | 129.07 (128.79) | **3.69x** (6.41x) |
| 4 | 137.40 | 94.78 | 501.18 | 3.65x |
| 8 | 269.22 | 189.04 | 959.19 | 3.56x |
| 16 | 545.22 | 387.92 | **1844.24** | **3.38x** |

Le multiplicateur du graph ne s'effondre pas quand le batch grandit : 3.4-3.7x à chaque
taille (le 6.41x du run v1 à B=1 venait d'une baseline instable à 20.09 tok/s). La boucle
manuelle seule perd partout contre `generate` (0.69-0.71x). **1844-1851 tok/s à B=16 est
le meilleur débit jamais enregistré** (vs 543.18 au champion sans graph ; le 15.3k des
papers est un autre runner à B=1024).

Honnête caveat : `exact: False` à tous les B - comme à B=1, le pas manuel en fp16 diverge
des kernels de HF après quelques tokens (ordre d'accumulation), donc le gain est celui
d'une implémentation numériquement équivalente, pas bit-identique.

Défaut du run v1 corrigé : la ligne "manuel" (2.2M tok/s) chronométrait une lambda vide ;
le v2 appelle vraiment `manual_run` et donne 24.22 / 94.78 / 189.04 / 387.92 tok/s.

## B. Graph du corps + tête LM

Run v1 (v2 : dense 123.97, VH 30.12 = 0.24x) :

| tête | tok/s |
|---|---:|
| dense | 124.83 |
| VocabHorizon certifiée | 31.11 |
| ratio | **0.25x** |

La tête exacte coûte 4x plus qu'une tête dense dans une vraie boucle (le prune ne compense
pas son coût en Python) : la décision "vérificateur uniquement" est confirmée en conditions
réelles.

## C. Ce qui ne peut pas se combiner

Documenté dans le notebook : spec + graph (contrôle de flux dynamique), kernels CUDA
autonomes dans un graph torch, Hölder KV dans l'attention torch (pas d'op custom).

## Verdict

- **Graph + batch = le duo gagnant** : ~1850 tok/s à B=16, 3.4-3.7x au-dessus de
  `generate`, sans cannibalisation.
- La tête exacte VH perd en pratique (0.25x) - à garder comme vérificateur.
- Toujours un fp16 : pas de parité bit-exacte avec HF.
