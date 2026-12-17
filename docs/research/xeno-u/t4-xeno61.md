# XENO #61 sur T4 : llama.cpp XENO-BF16 + streaming `.xnt` + XPv4 (run réel)

Source : `XENO_T4_61_LLAMACPP_XNT_fixed.ipynb` exécuté sur Colab T4 (14.56 GiB, sm_75,
torch 2.14.1+cu130, 2 vCPU), llama.cpp épinglé à `756aea7`, `bahira/xeno` cloné à l'époque
du run. Tous les chiffres ci-dessous sortent des cellules du notebook, aucun n'est estimé.

## Build

CUDA `sm_75`, `llama-bench` construit en **4676.8 s (77.9 min)** - cohérent avec l'estimation
40-90 min sur 2 vCPU. `llama-cli` n'a pas pu être construit à ce commit (la raison exacte
n'est pas dans la sortie conservée) ; le notebook bascule alors sur `llama-bench` seul, donc
la cellule 3b (égalité gloutonne dense vs XPv4) est sautée.

## llama-bench (Qwen2.5-0.5B-Instruct BF16, p512, n128, r3)

| config | pp512 tok/s | tg128 tok/s | lecture |
|---|---:|---:|---|
| stock CPU | 1221.76 | 6.18 | référence CPU |
| XENO-BF16 CPU | 1431.77 | 3.29 | prefill **1.17x**, décodage **0.53x** |
| stock GPU (`-ngl 99`) | 4744.01 | 151.37 | référence T4 |
| XENO-BF16 GPU | 4784.04 | 149.81 | **1.01x / 0.99x** : le hook ne touche pas le chemin GPU |
| XPv4 GPU | SEGFAULT | SEGFAULT | crash dans `llama_context::decode` |

Le hook XENO sur CPU a réellement compressé : 169 tenseurs BF16, 942.16 MiB -> 683.48 MiB
(**72.54 %**, 258.68 MiB économisés), `verify=ON (fails=0)` sur 65 081 `mul_mat`. Le prefilled
est 17 % plus rapide, mais le décodage token par token est presque deux fois plus lent : le
surcoût de décodage par appel dépasse le gain de bande passante quand la matrice est petite.

## Streaming `.xnt` : PASS

290 tenseurs, 942 MiB -> 630 MiB (66.9 %), streamé et rechargé en 9.8 s (**96 MiB/s**),
SHA-256 vérifié, **0 mismatch** sur les 290 tenseurs.

## LM-head exact XPv4 sur GPU : argmax juste, mais 4x plus lent

LM-head 151936 x 896 (519 MB fp32) : argmax dense **2.15 ms**, argmax XPv4 exact **identique**,
avec seulement **1.6 %** des chunks évalués (2374/151936), mais **8.76 ms** - soit **0.245x**
du dense. Le branch-and-bound épargne 98.4 % du travail mais le coût fixe par chunk
(lancements kernel, synchronisations) domine à cette taille.

## Les deux gates qui n'ont pas pu tourner

`decode_rows` et `exact_kv` : `ModuleNotFoundError: No module named 'xeno_py.xeno_inf'` /
`'xeno_py.exact_kv'`. Cause : le notebook met `REPO` sur `sys.path`, mais le paquet est en
réalité à `REPO/xeno_py/xeno_py/` - il faut `sys.path.insert(0, REPO + "/xeno_py")`.

## Second run (17/12/2026, après les correctifs d'import et de clone)

Le clone est rafraîchi (HEAD affiché : `e816a2b`) et `xeno_py` s'importe. Build 4729.5 s.

| mesure | run 1 | run 2 |
|---|---:|---:|
| stock CPU pp512 / tg128 | 1221.76 / 6.18 | **391.92 / 7.02** |
| XENO-BF16 CPU pp512 / tg128 | 1431.77 / 3.29 | **1456.14 / 3.73** |
| stock GPU pp512 / tg128 | 4744.01 / 151.37 | 4464.35 / 143.47 |
| XENO-BF16 GPU pp512 / tg128 | 4784.04 / 149.81 | 4154.43 / 141.97 |

La référence CPU varie de **3.1x** entre deux runs du même notebook (1221.76 -> 391.92 tok/s) :
la machine Colab est trop bruitée pour comparer deux runs entre eux. Ce qui tient : le ratio de
**décodage** XENO/dense vaut 0.53x dans les deux runs (3.29/6.18 et 3.73/7.02) - c'est le seul
chiffre stable, et il est négatif. Le gain en prefill, lui, passe de 1.17x à 3.7x selon le run,
donc il n'est pas chiffrable. Sur GPU, XENO est neutre à -7 % (le hook ne touche pas ce chemin).

### `decode_rows` sur T4 : bit-exact mais 137x plus lent que l'hôte

`model.layers.0.mlp.down_proj.weight` (896, 4864), 8.7 MB -> 6.3 MB (71.93 %) :

| chemin | temps |
|---|---:|
| hôte, C (AVX2) | 2.7 ms |
| T4, `decode_rows` | **372.0 ms** |

Bit-exact : True. C'est cohérent avec les autres mesures GPU du codec XENO (kernel correct,
débit dominé par les lancements) : 0.0073x du CPU, donc ce chemin n'a aucune valeur pratique
aujourd'hui.

### KV exact : TypeError dans le harnais, pas dans la bibliothèque

`grab.<locals>.h() missing 1 required positional argument: 'out'` : le hook était déclaré
`h(mod, args, kwargs, out)` alors que `register_forward_hook` appelle `(module, args, output)`
- le `kwargs` n'arrive que si on passe `with_kwargs=True`. Corrigé dans le notebook (le hook
RoPE voisin, lui, était correct). Rien à voir avec `XenoExactKVHead`.

## Verdicts

- Gate (a), streaming `.xnt` sans perte : **PASS**, chiffré (96 puis 98 MiB/s).
- Gate (b), LM-head exact GPU : **PASS pour la correction** (argmax identique), **FALSE pour le
  bénéfice** (0.245x du dense).
- Gate (b), decode GPU bit-exact : **PASS pour la correction**, **FALSE pour le débit**
  (0.0073x du C hôte).
- Gate (b), KV exact sur vrai KV : **UNVERIFIABLE** - deux runs, deux bugs de harnais (mauvais
  import, puis mauvaise signature de hook), tous deux corrigés.
- Hook XENO dans llama.cpp : vraie compression (72.54 %) et vrai gain en prefill (1.17x),
  **perte en décodage** (0.53x) sur CPU ; **neutre** sur GPU (1.01x/0.99x).
- XPv4 CUDA dans llama.cpp : **crash** (segfault), à réparer contre `xeno_xpv4_cuda.cu` qui
  existe bien à `origin/HEAD` de `bahira/xeno` (nous avions conclu le contraire depuis un
  clone vieux de 54 commits - voir `repo-survey.md`).
- LM-head exact : notre XPv4 par chunks fait 0.245x du dense, mais le kernel **fusionné**
  `core/cuda/xeno_vocab_horizon.cu` du même dépôt annonce 17.8x vs cuBLAS sur T4
  (0.126 ms, 99.79 % élagué, argmax exact). Chiffre de l'auteur, pas encore reproduit ici.
