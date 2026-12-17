# T4 champion run - tous les leviers + Qwen4 IQ2_XXS

Source : `notebooks/xeno_t4_champion.ipynb` exécuté sur Colab T4 (torch 2.14.1+cu130,
transformers 5.24.1, 2 vCPU, 12.7 GB RAM), `bahira/xeno` à `f9d0c13`. Tous les chiffres
sortent des cellules.

## Partie I - Qwen2.5-0.5B, leviers validés

| section | verdict | chiffres |
|---|---|---|
| I.3b latence B=1 | **FAIL** (bug du notebook) | HF 13.90 tok/s (SDPA), eager 28.57 tok/s -> SDPA = **0.49x** ; le code manuel a planté sur `index_copy_` (dtype fp32 vs fp16). Cause : `cos/sin` du rotary sortent en fp32 et promeuvent q/k. Corrigé : cast fp16 après RoPE. |
| I.4 batch | PASS | B=1 35.19 / B=4 117.87 / B=8 276.94 / B=16 **551.29 tok/s** = **15.67x** vs B=1 ; par séquence 35.19 / 29.47 / 34.62 / 34.46. |
| I.5 self-speculation exacte | PASS | AR manuel 27.36 -> spec **46.16 tok/s = 1.32x**, exact=True, acceptance 0.2 (45 draftés, 9 acceptés, 11 steps). **Premier run GPU du vérificateur batché : il gagne.** |
| I.6 kernels CUDA | PASS | Hölder : 0.082 vs 1.570 ms = **19.25x**, 97.50 % élagué, recall 100 %. Top7 : 0.191 ms, 243.26 GB/s VRAM (350.78 eff), raw 0.372 ms (180.32) -> **1.95x**, max|dy| 2.615e-05. VocabHorizon : 0.128 vs 6.210 ms = **48.36x**, 99.79 % élagué (5/2374 pages), argmax exact TRUE. |
| I.7 pinned H2D | PASS | 64 MiB : pageable 16.14 ms -> pinned 5.664 ms = **2.85x** (11.85 GB/s). |
| I.8 XenoInfLinear au batch (CPU 2 vCPU) | PASS (mais perd) | B=1 0.31x / B=8 0.41x / B=32 0.50x. Le batch améliore le ratio mais reste < 1 : sur un CPU faible, jamais pour la vitesse. |
| I.9 KV exact | PASS | cos 1.0, top-1 exact, 1024/2048 vecteurs survivants. |

## Partie II - Qwen4-35B-A3B UD-IQ2_XXS

**Bloquée par le gate** : 12.7 GB de RAM (High-RAM non activé) ; le notebook refuse de
télécharger 23.4 GB avant d'avoir la RAM. Rien n'a été téléchargé ni exécuté.
À relancer avec Runtime -> T4 GPU + High-RAM.

### Quants disponibles (tailles de l'API HF, 17/12/2026)

| quant | shard 1 | shard 2 | total |
|---|---:|---:|---:|
| UD-IQ1_S | 9.75 GB | 11.52 GB | **21.27 GB** |
| UD-IQ1_M | 10.83 GB | 11.52 GB | 22.35 GB |
| UD-IQ2_XXS | 11.88 GB | 11.52 GB | 23.40 GB |
| UD-IQ2_XS | 12.95 GB | 11.52 GB | 24.47 GB |

Le shard 2 est identique dans tous les quants (même oid LFS) : changer de quant ne
re-télécharge que le shard 1. Même le plus petit (21.27 GB) dépasse les 12.7 GB de RAM
d'une T4 standard : un run sans High-RAM tourne nécessairement en mmap/paging depuis le
disque (ce qui a déjà été fait), lentement. Le gate du notebook est maintenant paramétrable
(`QUANT`) et n'arrête plus sous 28 GB (avertissement + paging), avec un plancher dur à 10 GB.


## Notes de fiabilité

- La contradiction SDPA/eager s'aggrave : 1.24x (run du 17/12 matin) -> **0.49x** (ce run).
  Même modèle, même T4. À trancher par un run comparatif unique avec les deux implémentations
  dans le même processus et des repeats.
- Top7 : le ratio "vs raw" bouge encore (1.95x ici avec raw 180.32 GB/s, 3.13-3.43x avant
  avec raw ~100 GB/s) - cohérent avec la contradiction #4 : seul le Top7 absolu
  (0.19 ms, 222-249 GB/s) est stable.
- Le `del model` ne libérait que partiellement la VRAM (958.9 MiB encore alloués par torch) :
  les sous-modules étaient encore référencés ; corrigé en supprimant aussi layers/emb/lm/norm_f.
