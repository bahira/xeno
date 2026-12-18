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


## Second run (18/12) - même notebook corrigé, T4 standard 12.7 GB sans High-RAM

Source : `xeno_t4_champion (1).ipynb`, `bahira/xeno` à `c14c82a`.

**Partie I** (les chiffres qui comptent, tous reproduits) :
- SDPA **17.03** vs eager **13.82 tok/s = 1.23x** : la contradiction SDPA est tranchée
  (1.23-1.24x sur 2 runs sur 3 ; le 0.49x était un accident).
- Boucle manuelle (sync) : **33.06 tok/s = 1.94x** de `generate` - mais tokens != HF,
  dû à un bug : après le prefill le premier token est déjà produit et la boucle le
  re-engendrait en réinjectant le dernier token du prompt. Vérifié sur un petit Qwen2
  local : la boucle corrigée reproduit `generate` exactement, et le premier token doit
  être compté avant les pas. Corrigé dans les deux notebooks.
- Le reste reproduit le premier run : batch 36.30 -> **543.18 tok/s à B=16 (14.96x)**,
  selfspec **1.29x** exact, Hölder **19.27x**, Top7 2.01x, VocabHorizon **48.49x**,
  pinned 2.54x, XenoInfLinear 0.27-0.47x (perd), KV exact PASS.
- La cellule résumé plantait sur `RESULTS["sha256_match"]` (bool) - corrigé.

**Partie II - Qwen4-35B-A3B UD-IQ2_XXS sur T4 standard, réussi :**
- Build llama.cpp sm_75 : 4972 s (~83 min).
- Téléchargement des 2 shards : sha256 conformes aux checksums communautaires.
- Sanity run : génère (1.8 t/s prompt, 1.3 t/s génération) - lent, c'est le paging
  depuis le disque avec 12.7 GB de RAM pour 23.4 GB de poids.
- **Sweep `--n-cpu-moe` (llama-bench, p512/n128)** :

| ncmoe | prefill tok/s | decode tok/s |
|---:|---:|---:|
| 41 | 29.07 | 3.50 |
| 32 | 26.99 | 5.44 |
| 24 | 43.03 | 6.96 |
| 16 | 63.22 | 9.40 |
| **8** | **84.17** | **15.87** |

Verdict : le 35B tourne sur une T4 nue à **15.87 tok/s** au meilleur split (8 couches
d'experts en RAM), 4.5x mieux que le split par défaut 41. Loin des 38.46 tok/s du run
High-RAM tout-GPU, mais réel et sans High-RAM. Le prefill suit la même tendance (84.17).

## Run 3 (18/12) - tous les leviers de la partie I PASS

Source : `xeno_t4_champion (2).ipynb`, `bahira/xeno` à `48b58c8`.

- **Latence B=1 (enfin PASS après le cast fp16 du RoPE)** : `generate` SDPA 33.15 |
  eager 27.78 (1.19x) | manuel sync 31.95 (0.96x) | manuel async 11.83 | **graph 129.85
  tok/s = 3.92x** | replay pur 125.85. Le graph est à 124.5-129.9 sur **sept runs** -
  notre chiffre le plus stable.
- Batch : 33.89 / 130.13 / 223.76 / **529.31 tok/s à B=16 (15.62x)**.
- Self-spec : 33.28 vs 33.52 = 1.01x, exact, acceptance 0.2 (bruit - pas un gain fiable).
- Hölder / Top7 / VocabHorizon : PASS. Pinned H2D : 2.56x. KV exact : PASS.
- XenoInfLinear au batch sur 2 vCPU : 0.29x / 0.34x / 0.54x - perd partout.
- Partie II : gate franchi avec avertissement (12.7 GB < 28), non relancée (Qwen4 déjà
  mesuré à 15.87 tok/s au run précédent).

## Notes de fiabilité

- La contradiction SDPA/eager s'aggrave : 1.24x (run du 17/12 matin) -> **0.49x** (ce run).
  Même modèle, même T4. À trancher par un run comparatif unique avec les deux implémentations
  dans le même processus et des repeats.
- Top7 : le ratio "vs raw" bouge encore (1.95x ici avec raw 180.32 GB/s, 3.13-3.43x avant
  avec raw ~100 GB/s) - cohérent avec la contradiction #4 : seul le Top7 absolu
  (0.19 ms, 222-249 GB/s) est stable.
- Le `del model` ne libérait que partiellement la VRAM (958.9 MiB encore alloués par torch) :
  les sous-modules étaient encore référencés ; corrigé en supprimant aussi layers/emb/lm/norm_f.
