# T4 tokens/s : ce qui multiplie réellement le débit

Source : `notebooks/xeno_t4_tokens_per_second.ipynb` exécuté sur Colab T4 (torch 2.14.1+cu130,
transformers 5.24.1), 17/12/2026. Tous les chiffres sortent du run.

## Profil d'un token (Qwen2.5-0.5B fp16, B=1)

| composant | temps | part |
|---|---:|---:|
| total | **28.15 ms** (35.52 tok/s) | 100 % |
| corps (24 couches + embeddings + normes) | 25.71 ms | 91.3 % |
| - MLP seul (24) | 4.15 ms | 14.7 % |
| - reste (attention, projections q/k/v/o, normes, embeddings) | 21.56 ms | 76.6 % |
| LM-head | 2.44 ms | 8.7 % |

Plancher de bande passante : 1 GB de poids fp16 / 320 GB/s = **3.12 ms/token**, soit 320 tok/s
maximum théorique. Mesuré : **9.0x au-dessus du plancher** - donc le décode B=1 est dominé par
le surcoût par opération, pas par la mémoire. Le MLP a 4x plus de MACs que les projections
attention mais coûte 5x moins de temps : les petites matrices 896x896 sont limitées par les
lancements de kernel, pas par le calcul.

## Les leviers, mesurés

| levier | 0.5B | verdict |
|---|---:|---|
| baseline SDPA | 17.17 tok/s | référence |
| eager | 13.89 tok/s | SDPA = **1.24x** |
| `torch.compile(reduce-overhead)` | 16.18 tok/s | **0.94x** - ne pas l'utiliser |
| batch B=1 | 21.83 tok/s | référence (prompt différent) |
| batch B=4 | 67.18 tok/s | 3.1x total, 16.79 par séquence |
| batch B=8 | **282.14 tok/s** | **12.9x total**, 35.27 par séquence - gratuit |

Modèles plus gros sur la même T4 : 3B fp16 **17.95 tok/s** à 7.17 GB de VRAM, 3B NF4
**11.23 tok/s** à 3.23 GB (**0.63x** en vitesse pour 2.2x moins de VRAM).

Spéculatif (0.5B draft, 3B NF4 vérifie) : 4.68 vs 12.29 tok/s = **0.38x** - il perd, comme
sur CPU.

## L'écart entre les deux mesures de B=1 : ~38 % de Python

Le forward d'un token prend 28.15 ms (profil), mais `generate` donne 21.83 tok/s, soit
45.8 ms par token. L'écart, ~17.6 ms, est la boucle `generate` de HF elle-même (échantillonnage,
préparation d'inputs, synchronisations) : plus d'un tiers du temps à B=1 n'est pas sur le GPU.
Une boucle de décodage maison est la deuxième piste après le batch.

## Verdicts

- Le batch est le seul multiplicateur important : **12.9x à B=8**, et la latence par séquence
  y est *meilleure* qu'à B=1.
- À B=1, le plancher mémoire est à 3.12 ms et on en est à 28 ms : l'overhead domine, pas la bande passante.
- SDPA : 1.24x. `compile` : non (0.94x). NF4 : oui si la VRAM est la contrainte, non si la vitesse l'est.
  Spéculatif : non (0.38x).
- Le LM-head ne pèse que 8.7 % : même à 0 ms, le token ne gagnerait que 8.7 %.

## Ce que SpearVM apporte ici

Rien : c'est un runtime CPU sans primitive de décodage (pas de GEMV, softmax, RoPE, attention),
et il ne tourne pas sur GPU. Détail dans `repo-survey.md`.
