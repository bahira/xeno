# T4 : les assets CUDA jamais exécutés - premier run réel

Source : `xeno_t4_unused_assets.ipynb` exécuté sur Colab T4 (14.56 GiB, sm_75,
torch 2.14.1+cu130, CUDA 13.0, 2 vCPU), sorties renvoyées par l'utilisateur.
Notebook : `notebooks/xeno_t4_unused_assets.ipynb` (copie dans `bahira/xeno`
`papers/notebooks/`). Tous les chiffres sortent des cellules, aucun n'est estimé.

## 1. `bahira/xeno`, `core/cuda` : tout compile et tourne

Build `make -k -j2 ARCH=sm_75` : **rc=0 en 14 s** (8 cibles, aucun échec).

| kernel | mesure du run | relevé de l'auteur |
|---|---|---|
| VocabHorizon fusionné (V=151936, D=896, 2374 pages) | **0.122 ms**, argmax 12605 = BF, 99.79 % élagué (5/2374) | 0.126 ms, 50.17x |
| - dense `vh_bf` | 6.171 ms (88.2 GB/s) -> **50.54x** | 6.339 ms, 50.17x |
| - vs cuBLAS | 2.244 ms (chiffre de l'auteur, pas de ce run) -> **~18.4x** | ~17.8x |
| VocabHorizon 2 passes | **0.0955 ms** vs 6.2145 ms = **65.10x**, exact_match=true, 5/2374 pages, queue 19 lignes (99.99 % de la queue élaguée) | 85.01x |
| Hölder KV (524288 tokens) | **0.079 ms** vs 1.578 ms = **19.91x**, 97.50 % élagué, recall 100 % | 19.60x |
| WAVE 3D (512^3, 12 pas) | **1.45 ms** vs 91.03 ms = **62.62x**, 98.61 % de tuiles, VRAM 1536 -> 24.3 MiB, 0 diff | 61.86x |
| Top7-3Bit v2 | **0.187 ms**, 249.21 GB/s VRAM (359.36 eff), 1.58x vs raw, max\|dy\| 2.615e-05 | 0.209 ms, 222.58 / 320.97 |

Le LM-head exact fusionné est **reproduit** : 50.54x contre son baseline dense, ~18x
contre cuBLAS. C'est la réponse au 0.245x de notre XPv4 par chunks (2374 lancements) :
même problème, même GPU, un kernel fusionné, et le gain est réel.

La version 2 passes donne **65.10x** ici contre 85.01x au relevé de l'auteur : même nature
de gain, pas le même chiffre (config ou version), non tranché.

## 2. `bahira/xpv4-cuda-d128` : première compilation - elle échoue

`make ARCH=-arch=sm_75` : **rc=2**.

```
xp_d128.cu(197): error: calling a __device__ function("f2key(float)") from a __host__ function("main") is not allowed
xp_d128.cu(217): error: calling a __device__ function("_Z5key2f1?") from a __host__ function("main") is not allowed
```

`f2key` et `key2f` (lignes 42 et 46) sont déclarées `__device__ __forceinline__` mais
appelées depuis le `main` hôte (lignes 197 et 217). Correctif minimal attendu :
`__host__ __device__ __forceinline__` sur les deux - ce sont des transformations de bits
pures, sans rien de spécifique au device. Non appliqué ici : je ne peux pas compiler CUDA
localement, donc je ne peux pas prétendre qu'il suffit.

L'oracle hôte, lui, **passe** : `RESULT: PASS`, arg 704246 identique au bruteforce,
88/4096 pages et 759/65536 chunks ouverts (1.158 %), 0 violation de borne, 3.2 ms.
L'algorithme est donc validé ; il ne reste que la plomberie CUDA, qui ne compile pas.

## 3. `bahira/xeno-gpu`, `cuda/` : tout compile, trois kernels tournent

| kernel | résultat |
|---|---|
| 07_top7_gemv_2 | compile, tourne : 0.209 ms, **222.77 GB/s VRAM (321.25 eff)**, 3.43x vs raw |
| 11_holder_kv_4 | compile, tourne : **18.08x** (1.561 -> 0.086 ms), recall 100 % |
| 11_holder_kv_5 | compile, tourne : **76.39x** (114.99 -> 1.51 ms), 0 diff |
| 05_bucket_dp4a_1, 09_qwen_inference_3 | compilent (`nvcc -c`, rc=0) ; pas de `main`, pas exécutables |

## Ce que ce run tranche

- La contradiction Top7 (222.2 GB/s ancien vs 76.75 GB/s récent, `t4-contradictions.md` #1) :
  le kernel de `xeno-gpu` reproduit **222.77 GB/s VRAM et 321.25 eff**, exactement l'ancien
  chiffre. Les 76.75 GB/s venaient d'un autre chemin (décodage seul, dans xeno-u). Les deux
  sont vrais, pour des kernels différents.
- Le baseline « raw » n'est pas stable d'un run à l'autre : 0.296 ms (xeno) vs 0.717 ms
  (xeno-gpu) pour le même kernel uint4, et 91.03 vs 114.99 ms pour WAVE. La T4 Colab est
  partagée, comme le CPU. Les temps XENO absolus (0.122 / 0.187 / 0.209 / 0.079 / 1.45 /
  1.51 ms) sont plus stables que les ratios « vs raw ».

### Résolu au troisième run : le kernel CUDA tourne et matche l'oracle

Les quatre correctifs (deux qualificatifs + deux casts de bits par union) compilent enfin, et
le kernel s'exécute :

```
CUDA XPv4 : 0.594 ms | arg=704246 match=1 | pages 88/4096 chunks 759/65536 (1.158%) | score=39.35788
RESULT: PASS
```

arg 704246, 88/4096 pages, 759/65536 chunks et score 39.35788 : **identiques à l'oracle hôte**
(`hostsim.c`, `RESULT: PASS`). Le port CUDA est donc correct sur ce cas. Correctif poussé dans
`bahira/xpv4-cuda-d128` (`2152867`), vérifié sur T4.

### Quatrième run : la variante du README, et elle sert à quelque chose

Le dépôt étant corrigé, le build initial passe directement (2.0 s) et les 18 cibles sont
PASS. Les deux configs tournent :

| config | temps | pages | chunks | score | verdict |
|---|---:|---:|---:|---:|---|
| défaut (SIGMA=0.1, DP=3, DC=1) | 0.315 ms | 88/4096 | 759/65536 (1.158 %) | 39.35788 | PASS, match=1 |
| variante (SIGMA=0.3, DP=2, DC=1) | 4.240 ms | **2176/4096** | **23126/65536 (35.287 %)** | 44.99420 | PASS, match=1 |

C'est l'intérêt de la variante : la porte plus serrée et les données plus larges ouvrent
**25x plus de chunks** (35.3 % au lieu de 1.16 %) et 25x plus de pages, donc le chemin
d'élagage est réellement exercé - et l'argmax reste exact dans les deux cas. Un défaut d'un
cran dans la porte se serait vu ici bien plus sûrement qu'à 1.16 %.

Le temps GPU absolu, lui, varie : 0.594 ms puis 0.315 ms pour le même kernel par défaut
(1.9x). Les compteurs d'élagage sont stables, seul le temps bouge - même conclusion que sur
le reste de la T4.

## Second run (même notebook, après le premier correctif `[1A]`)

Le clone T4 est à `121480b` : le correctif `[1A]` y est bien arrivé. `core/cuda` : 8/8 compilent
(13.5 s), 5/5 tournent - VocabHorizon **0.124 ms** (50.44x), Hölder KV **19.85x**,
WAVE 3D **61.50x**, Top7 v2 0.185 ms. Le LM-head fusionné est stable à ~0.12 ms.

VocabHorizon 2 passes : **58.88x** cette fois (0.0969 ms), 65.10x au run précédent
(0.0955 ms), 85.01x au relevé de l'auteur. Le temps absolu du kernel est stable
(0.0955-0.0969 ms) ; c'est le baseline dense qui bouge (6.21 -> 5.70 ms), donc le ratio
n'est pas citable, seul le temps l'est.

`xpv4-cuda-d128` : le retry avec `__host__ __device__` seul échoue un cran plus loin -
`__float_as_uint` / `__uint_as_float` sont eux aussi `__device__`. Le notebook applique
maintenant les quatre correctifs (qualificatifs + cast de bits par union, légal en C hôte
et device) et reconstruit ; la compilation réelle reste non vérifiée tant qu'un run ne
l'a pas montrée.

## Verdicts

- `core/cuda` de `xeno` : **PASS**, 8/8 compilent, 5/5 tournent, LM-head fusionné reproduit.
- `xpv4-cuda-d128` (CUDA) : **PASS** - ne compilait pas, corrigé en 4 lignes (qualificatifs + union, poussé en `2152867`), puis `match=1` sur la config par défaut **et** sur la variante `SIGMA=0.3 DP=2 DC=1` (35.3 % de chunks ouverts, 25x plus qu'à 1.16 %, argmax toujours exact).
- `xeno-gpu/cuda` : **PASS** - 5/5 compilent, 3/3 exécutables tournent.
