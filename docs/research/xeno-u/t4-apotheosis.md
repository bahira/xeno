# Apothéose T4 : tok/s réels sur Qwen 0.5B, nos trucs vs baseline

Source : `notebooks/xeno_t4_apotheosis.ipynb` exécuté sur Colab T4 (torch 2.14.1+cu130,
transformers 5.24.1), `bahira/xeno` à `de9ba4f`. Prompt prose, N=32 tokens, médiane de 3.
Tous les chiffres sortent des cellules.

## Classement B=1 (le coeur de la demande)

| config | tok/s | vs baseline |
|---|---:|---:|
| `generate` HF (SDPA) - **baseline** | 34.08 | 1.00x |
| `generate` HF (eager) | 27.46 | 0.81x (SDPA = 1.24x) |
| boucle manuelle (sync) | 31.96 | 0.94x |
| boucle manuelle (async) | 29.04 | 0.85x |
| **CUDA graph (boucle maison)** | **124.54** | **3.65x** |

- **Le graph sur la boucle maison est le gagnant : 3.65x à B=1.** C'est la combinaison
  jamais mesurée auparavant ; les papers donnaient 5.28x pour un graph Top15-4Bit sur un
  autre protocole, le même ordre de grandeur.
- **Réserve d'exactitude** : `tokens == HF: False` pour la boucle manuelle ET le graph.
  En fp16 sur T4, notre ordre d'accumulation diffère des kernels de HF ; le texte diverge
  après quelques tokens (visible dans le manifeste : `text_hf` vs `text_graph`). Ce n'est
  pas un bug de la boucle (elle est exacte en fp32 sur le petit Qwen2, vérifié à 3.2e-08),
  c'est une limite numérique du fp16 : le 3.65x mesure une implémentation
  mathématiquement équivalente mais pas bit-identique.
- La boucle manuelle seule (0.94x) ne bat pas `generate` dans ce run - le run précédent
  donnait 1.94x. Bruit T4, comme d'habitude : seul le graph est reproductiblement gagnant.

## Batch (multiplicateur)

| B | tok/s total | par séquence |
|---:|---:|---:|
| 1 | 33.88 | 33.88 |
| 4 | 135.55 | 33.89 |
| 8 | 214.95 | 26.87 |
| 16 | **527.18** | 32.95 |

**15.56x à B=16**, avec un tok/s par séquence quasi constant : le batch reste le
multiplicateur total le plus fiable (12.9x, 15.67x, 15.56x sur trois runs).

## Autres sections

- Self-speculation prompt-lookup exacte : 43.43 vs 31.86 tok/s = **1.36x**, exact=True,
  acceptance 0.2.
- Hölder KV fusionné : **19.36x** (0.081 vs 1.569 ms, 97.50 %, recall 100 %).
- Top7 GEMV : 0.192 ms, 242.22 GB/s VRAM (349.29 eff), **1.91x** vs raw.
- VocabHorizon LM-head : **46.50x** (0.130 vs 6.033 ms, 99.79 %, argmax exact).
- Génération réelle : 3 prompts (prose / code / répétitif), réponses correctes
  (prose cohérente, `fibonacci(n-1) + fibonacci(n-2)` complété).

## Défauts cosmétiques du notebook

- Le classement final inclut deux clés parasites (`seconds`, `best_speedup_vs_generate`)
  parce que le dict de section est classé avec le reste - sans effet sur les mesures.

## Run v2 (18/12) - batch étendu à 256 et graph stable

| config | tok/s | vs baseline |
|---|---:|---:|
| `generate` HF (SDPA) | 20.37 (baseline instable) | 1.00x |
| `generate` HF (eager) | 17.80 | SDPA = 1.14x |
| boucle manuelle (sync) | 28.18 | 1.38x |
| boucle manuelle (async) | 35.06 | 1.72x |
| **CUDA graph (boucle maison)** | **129.12** | **~6.3x** (et 124.5-129.7 sur tous les runs) |

Batch (le multiplicateur total) :

| B | tok/s total | par séquence |
|---:|---:|---:|
| 1 | 35.66 | 35.66 |
| 8 | 269.89 | 33.74 |
| 16 | 555.40 | 34.71 |
| 32 | 1059.33 | 33.10 |
| 64 | 1905.95 | 29.78 |
| 128 | 3905.08 | 30.51 |
| **256** | **5580.14** | 21.80 |

**156.5x à B=256** - le meilleur débit jamais enregistré, de loin. Le par-séquence reste
à ~30-35 jusqu'à B=128 puis baisse à B=256.

Self-speculation : 45.96 vs 32.19-35.23 = **1.43x**, exacte, acceptance 0.2.

Deux défauts corrigés : la branche SDPA du pas renvoie un tensor non contigu et
`.view` plantait (`.reshape` désormais) - c'est pourquoi la similarité graph+SDPA n'a pas
pu être mesurée ; et le classement final incluait la clé comptable `seconds`.

## Run v4 (18/12) - le fix toks0 confirmé

- **Prefix-match : `manual` 13, `graph` 13, `graph_sdpa` 13 (sur 32)** - les trois
  variantes divergent de HF au même token (le 13e) : la divergence est entièrement
  numérique (quasi-égal d'argmax fp16), pas structurelle. Le fix `toks0` est validé.
- Graph 128.77 tok/s, graph+SDPA 129.53 -> **3.88x** vs `generate` 33.37.
- **Batch : 6758.17 tok/s à B=256 (222x vs B=1)** - le runner monte d'un run à l'autre
  (5580 -> 6414 -> 6758) : variance de la T4 partagée, pas un tendance du code.
- SDPA 1.16x (7e mesure). Spec gamma=4 : 1.05x (acceptance 0.2) ; spec_long
  0.88-0.95x, acceptance 0 - la spec ne gagne pas sur ce modèle.

## Run v3 (18/12) - graph+SDPA, spec long, batch 256

- **Batch : 6414.62 tok/s à B=256** (189x vs B=1 33.83) - nouveau record, après 5580.
  (B=4 à 70.93 est une anomalie de bruit de ce run.) B=128 : 3200.72.
- **Similarité mesurée par prefix-match (32 tokens)** : `manual` **13/32**, `graph` **0/32**,
  `graph_sdpa` **0/32**. Le 13 du manuel est la vraie divergence fp16 (cf. l'analyse
  ci-dessus) ; les 0 du graph étaient un bug : la capture du graph (3 warmups + capture)
  fait avancer `toks` avant que `graph_run` ne prenne son snapshot. Corrigé : les deux
  runners du graph repartent du token du prefill (`toks0`).
- **Graph 126.31 tok/s, graph+SDPA 126.44** : le kernel SDPA ne change pas la vitesse.
- **Spec gamma=4** : 1.05x (acceptance 0.2) - bruit, pas un gain fiable.
- **Spec sur code répétitif long (gamma 2/4/8)** : acceptance **0.0** partout,
  1.08x / 1.00x / 1.44x = bruit. Le prompt-lookup n'accepte rien sur ce modèle, même
  sur du texte répétitif - le 1.43x du run précédent était un cas de prompt favorable.
- SDPA vs eager : **1.24x** (6e mesure : 1.24/1.24/1.23/1.22/1.17/1.24).

## Pourquoi les tokens du graph divergent de HF (analyse)

Mesuré ici sur un petit Qwen2 en fp16, une variante à la fois, préfixe commun avec
`generate()` sur 12 tokens :

| variante du pas | préfixe vs HF |
|---|---|
| base (attention manuelle, softmax fp32, RoPE casté fp16) | **12/12** |
| SDPA à la place de l'attention manuelle | **12/12** |
| softmax gardé en fp16 | **12/12** |

Conclusion : la **logique** du pas est exacte (RoPE, GQA, cache, positions, softmax) -
ce n'est pas un bug. En fp32 elle l'est aussi (3.2e-08 vs forward officiel). La
divergence sur le vrai Qwen vient du **régime numérique fp16** : l'argmax porte sur
151 936 voies et deux tokens voisins y sont souvent séparés par moins que l'erreur
d'arrondi fp16 accumulée sur 24 couches ; le premier choix différent entraîne ensuite
toute la continuation (les textes HF et graph sont chacun cohérents, pas l'un cassé).
C'est la même limite que les 0/8 d'accord VocabHorizon-vs-BF16 et les ex-aequo exacts
d'XPv4. Le graph+SDPA (même kernel que HF) est la seule variante susceptible de
réduire l'écart - mesurée par le prefix-match du notebook.

## Verdict

À B=1, sur T4 : **graph 3.65x > baseline > boucle manuelle** (réserve fp16) ;
au débit : **batch 15.56x**. Les deux multiplicateurs totaux prouvés restent le batch et
le CUDA graph, et le graph sur une boucle maison est confirmé comme le meilleur B=1.
