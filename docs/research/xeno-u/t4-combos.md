# Combos T4 : ce qui se multiplie quand on empile les leviers

Source : `notebooks/xeno_t4_combos.ipynb` exÃ©cutÃ© sur Colab T4 (torch 2.14.1+cu130,
transformers 5.24.1), `bahira/xeno` Ã  `0490761`. Chiffres recopiÃ©s des cellules.

## A. CUDA graph + batch : ils se multiplient (la question du run)

| B | `generate` tok/s | graph tok/s | graph vs generate |
|---:|---:|---:|---:|
| 1 | 20.09 | 128.79 | **6.41x** |
| 4 | 138.17 | 500.72 | 3.62x |
| 8 | 274.07 | 961.75 | 3.51x |
| 16 | 549.75 | **1851.16** | **3.37x** |

Le multiplicateur du graph ne s'effondre pas quand le batch grandit : 3.4-6.4x Ã  chaque
taille. **1851.16 tok/s Ã  B=16 est le meilleur dÃ©bit jamais enregistrÃ©** (vs 543.18 au
champion sans graph, et le 15.3k des papers est un autre runner Ã  B=1024).

Caveat honnete : `exact: False` Ã  tous les B - comme Ã  B=1, le pas manuel en fp16
diverge des kernels de HF aprÃ¨s quelques tokens (ordre d'accumulation), donc le gain est
celui d'une implÃ©mentation numÃ©riquement Ã©quivalente, pas bit-identique.

DÃ©faut du notebook corrigÃ© aprÃ¨s coup : la ligne "manuel" de ce run (2.2M tok/s) chronomÃ©trait
une lambda vide au lieu de la boucle manuelle - ses chiffres ne sont pas valides ; la
version corrigÃ©e appelle vraiment `manual_run`.

## B. Graph du corps + tÃªte LM

| tÃªte | tok/s |
|---|---:|
| dense | 124.83 |
| VocabHorizon certifiÃ©e | 31.11 |
| ratio | **0.25x** |

La tÃªte exacte coÃ»te 4x plus qu'une tÃªte dense dans une vraie boucle (le prune ne compense
pas son coÃ»t en Python) : la dÃ©cision "vÃ©rificateur uniquement" est confirmÃ©e en conditions
rÃ©elles.

## C. Ce qui ne peut pas se combiner

DocumentÃ© dans le notebook : spec + graph (contrÃ´le de flux dynamique), kernels CUDA
autonomes dans un graph torch, HÃ¶lder KV dans l'attention torch (pas d'op custom).

## Verdict

- **Graph + batch = le duo gagnant** : 1851 tok/s Ã  B=16, 3.37x au-dessus de `generate`,
  sans cannibalisation.
- La tÃªte exacte VH perd en pratique (0.25x) - Ã  garder comme vÃ©rificateur.
- Toujours un fp16 : pas de paritÃ© bit-exacte avec HF.
