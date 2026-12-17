# CI `toks` : mesures CPU du runner (18/12/2026)

Source : workflow `toks.yml` de `bahira/xeno` (branche `bench/toks`), run `50184095688`
sur `be02ded`. Runner ubuntu-latest, CPU-only, 4 threads. Chiffres recopiés des logs,
aucun estimé.

## Batch : Qwen2.5-0.5B fp32 (B, s, tok/s/séquence, agrégat)

| B | s | tok/s/séq | agrégat |
|---:|---:|---:|---:|
| 1 | 2.80 | 8.56 | 8.56 |
| 8 | 5.04 | 4.77 | 38.13 |
| 32 | 11.57 | 2.07 | 66.39 |
| 64 | 20.52 | 1.17 | **74.86** (8.74x vs B=1) |

## Batch : Qwen2.5-0.5B int8-dynamic

| B | s | tok/s/séq | agrégat |
|---:|---:|---:|---:|
| 64 | 10.58 | 2.27 | **145.24** |
| 128 | 20.41 | 1.18 | 150.54 |
| 256 | 40.25 | 0.60 | **152.63** (plateau) |

À B=1, int8 = **23.25 tok/s vs 8.56 fp32 = 2.72x** ; à B=64, 145.24 vs 74.86 = **1.94x**.
Mais int8 n'est pas exact : sur 48 tokens gloutons, **4/48 identiques** - les kernels
int8 dynamiques arrondissent différemment en GEMM batché vs mono-token, l'argmax bascule
sur les quasi-égalités (avertissement du bench lui-même).

## Batch : SmolLM2-135M int8-dynamic

| B | s | tok/s/séq | agrégat |
|---:|---:|---:|---:|
| 1 | 0.70 | 34.42 | 34.42 |
| 32 | 2.05 | 11.69 | 374.07 |
| 64 | 3.50 | 6.85 | 438.64 |
| 128 | 6.50 | 3.69 | **472.86** (13.7x vs B=1, plateau) |
| 256 | 13.29 | 1.81 | 462.38 |

`torch.compile` sur le même modèle : 435.51 / 466.01 / 457.40 à B=64/128/256 =
**0.99x** (neutre à légèrement négatif) - cohérent avec nos 0.91-0.94x sur T4.

## XL vs C sur la boucle chaude GEMV (`xl_vs_c.py`, 7 reps)

| candidat | meilleur s | médiane s |
|---|---:|---:|
| XL | 0.162 | 0.163 |
| C -O3 | 1.418 | 1.419 |
| C -O3 -ffast-math | 0.151 | 0.153 |

**XL vs C -O3 : 8.76x ; XL vs C -O3 -ffast-math : 0.93x.** XL gagne largement contre C
standard sur cette boucle, mais perd 7 % contre le C en fast-math - la réponse à
"peut-on rendre tout plus rapide avec xeno-lang" est donc : oui contre C -O3, non contre
du code C déjà optimisé numériquement.

## Self-speculation prompt-lookup, exacte vs non

| modèle | AR tok/s | prompt-lookup | x | acceptance | exact |
|---|---:|---:|---:|---:|---|
| Qwen2 synthétique 24x896 | 19.15 | 34.55 | **1.80x** | 93.3 % | 32/32 oui |
| Qwen2.5-0.5B fp32 réel | 8.27 | 8.81 | **1.07x** | 19.6 % | 48/48 oui |
| Qwen2.5-0.5B int8 réel | 23.25 | 41.19 | **1.77x** | 54.7 % | **4/48 NON** |

Lecture : sur un modèle synthétique répétitif la speculation paie (1.80x, 93 %). Sur le vrai
Qwen fp32, l'acceptance est basse (19.6 %) et le gain quasi nul (1.07x) - cohérent avec
notre 1.32x à 20 % sur T4. Sur int8 le gain est gros (1.77x) mais **l'exactitude est
cassée par l'arrondi int8**, pas par la speculation.

## Ce qu'on intègre

- La courbe batch CPU monte jusqu'à B=64 (0.5B fp32) / B=128-256 (int8, SmolLM2) :
  le batch est encore le levier le plus fort sur CPU, plateau plus tôt sur 0.5B int8.
- `gguf_to_hf.py` (commits 72e90d0) : reconstruction d'un modèle HF depuis un GGUF via
  le parseur CORTEX - la brique `gguf_xray` qu'on avait repérée est maintenant utilisée
  dans le bench PPL int8.
- int8-dynamic : 2.7x à B=1, mais non exact - à réserver aux mesures de débit, pas à la
  génération de référence.
- `torch.compile` : neutre sur CPU comme sur T4.
