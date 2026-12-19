# Croisement superspear x xeno - 2026-12-19

Enquête sur ce qui est récupérable de `bahira/superspear` (release 1.12.0 : 143 kernels,
90 fast slots) pour accélérer xeno. Toutes les entrées sont rejouables : registre via le
serveur MCP `spear-kernels` (`list_kernels`, `get_kernel`, `discover`), ledger local dans
`C:\Users\Yuri\Documents\superspear\ledger\`.

## Vocabulaire (les mots se ressemblent, les objets non)

- **champion** (superspear) : le meilleur kernel découvert pour une tâche. Quand il est
  « exact », c'est souvent simplement la loi mathématique de départ (flag
  `champion-is-seeded-law`) - aucune accélération.
- **fast slot** (superspear) : une seconde forme validée, moins chère mais **approchée**
  (MSE > 0 par construction). Les ratios annoncés sont en partie des prédictions du
  modèle de coût.
- **fast slot** (xeno, `qwen-fast-slots.yml` / `experiments/fast_slots/run_fast_slots.py`) :
  rien à voir - ce sont des slots (couche, tête) d'attention dont l'édition rapproche un
  modèle « bête » d'un modèle « intelligent ».

## Les kernels qui touchent nos chemins chauds (registre MCP, 2026-12-19)

| kernel | champion (exact) | fast slot | verdict pour xeno |
|---|---|---|---|
| `silu` | `x/(1+exp(-x))`, speedup 1.0 | `1.016356*relu(x) - 0.15849`, MSE 7.3e-3 | NON - notre SiLU AVX2 exacte mesure 90.75x ; la slot est lossy et plus lente |
| `gelu` | `x/2*(1+erf(x/sqrt2))`, speedup 1.0 | rampe linéaire, MSE 3.0e-3 | NON - lossy, casserait les gates bit-exacts |
| `swiglu_fused` | `u*g/(1+exp(-g))`, speedup 1.0 | `u*(1.020356*relu(g) - 0.198136)`, MSE 7.6e-3 | NON - lossy |
| `rope_rot` | `x*cos - y*sin`, speedup 0.98 | simple réordonnancement | NON - plus lent |
| `temperature_softmax` | `1/(1+exp(-da/t))`, speedup 1.01 | rationnel, MSE 1.2e-3 | NON - rien à gagner |
| `gemv4` | cellule 4-lanes exacte, **mesuré 0.50x** | - | NON - plus lent que la référence |
| `nf4_dequant` | `(1/7)*q*absmax`, coût 2 vs 5 (modèle) | - | DÉJÀ FAIT chez nous : `tfq.py` précalcule `step` par ligne, constante hoistée |

Les fast slots mesurées au banc (`REPORTS/fast-slots-bench.md`, superspear) confirment des
gains réels (mish ~16x, logsumexp2 ~9x, gelu ~6.5x, silu ~5.3x) mais avec une erreur non
nulle - inacceptables derrière nos gates (`memcmp == 0`, PPL Δ=0, vecteurs golden).

## Ce qui est déjà intégré dans xeno

- **Chebyshev minimax certifié (#72) : FAIT.** `core/xeno_act_certified.h` (généré par
  `benchmarks/gen_certified_activations.py` depuis les certificats `bahira/kernel-forge`)
  fournit exp sur [-4, 4] (degré 14, borne de Bernstein 8.606e-8), erf sur [0, 2]
  (2.547e-10), et gelu/silu dérivés avec bornes prouvées (3.602e-10 / 3.442e-07).
  Testé par `tests/test_act_certified.c` en CI.
- **Déquantification 4-bit : le gain du modèle de coût est déjà appliqué** (`step`
  précalculé, cf. ci-dessus).
- **Modèle de coût (1 transcendantale = 20 ALU)** : c'est la même logique que nos choix
  de dispatch. Notre mesure SiLU AVX2 exacte (90.75x) montre que sur x86 le vecteur exact
  bat largement une formule approchée - le modèle sert surtout à choisir quelles
  expressions méritent un kernel dédié, pas à justifier une approximation.

## Runs `discover` faits aujourd'hui (MCP `spear-kernels`)

| cible | domaine | résultat |
|---|---|---|
| `exp(x)` | [-4, 4] | retrouve `exp(x)` elle-même : R²=1, coût 20 = coût cible, speedup 1.0 - aucun gain, cohérent avec notre Chebyshev certifié |
| `1/sqrt(x)` | [0.25, 4] | rejeté par le gate de validité : R² 0.7806 < 0.9 (candidat `acos(sqrt(abs(x*-0.21137)))`) - le GP ne bat pas une itération de Newton sur cette cible |

## Règle d'import proposée

Un kernel de superspear n'entre dans xeno que si (a) il est exact (MSE = 0) et plus rapide
que ce qu'on a, ou (b) il est approché **avec une borne d'erreur certifiée** qu'on peut
propager dans les bornes d'élagage (on gonfle la borne : l'élagage reste exact). Un MSE
mesuré ne suffit jamais. C'est exactement ce que fait #72 pour les activations.

## Verdicts

| Élément | Verdict |
|---|---|
| Fast slots utilisables dans nos chemins exacts | NON (approchées ; gain mesuré nul ou négatif sur nos hot paths) |
| `nf4_dequant` apporte une accélération encore à prendre | NON - constante déjà hoistée dans `tfq.py` |
| Chebyshev certifié (#72) | OUI, déjà livré et testé (`xeno_act_certified.h`) |
| `discover` utile pour trouver des formes fermées sur nos cibles | À ce jour NON sur nos cibles testées (exp : identité ; rsqrt : gate rejeté) ; reste pertinent sur des cibles composites sans forme connue |

## Applicabilité GPU du modèle de coût (vérifié 2026-12-19)

Le modèle 20 ALU/transcendantale est un modèle CPU : sur NVIDIA, `exp` passe par le SFU
(≈ 4 ALU-équivalents, pipe séparé qui se recouvre avec les FMA). Superspear le sait :
`transcendentalCost` est documenté « set to 1 for bandwidth-bound GPUs ». Relancé avec
`transcendentalCost: 1` sur `exp(x)`, `discover` retrouve `exp(x)` et le coût affiché
reste 20 - le paramètre influence la recherche, pas l'affichage (aucune preuve mesurée
d'un effet).

Dérivation roof-line sur nos données T4 (`docs/data/t4_v11_vh2stage_2026-12-17.json`) :
un GEMV lm_head fp16 (V=151936, D=896) lit 259.7 MiB et fait 272.3 MFLOP par token,
soit une intensité arithmétique de exactement 1.00 FLOP/octet. Le point de crête de la T4
(320 GB/s) est 203.1 FLOP/octet en tensor fp16 et 25.4 en cœur fp32 : la charge est
memory-bound de 25 à 200x par construction, et ne contient aucune transcendantale.

| mesure T4 | temps | % du pic bande passante (plancher 0.851 ms) |
|---|---|---|
| cuBLAS fp16 | 2.007 ms | 42.4 % |
| cuBLAS fp32 | 2.132 ms | 39.9 % |
| vh2 (7.67 % élagué, ~251 MB lus) | 5.097 ms | 15.4 % |

L'écart avec cuBLAS est donc un écart d'efficacité mémoire (motif d'accès, occupation),
pas d'arithmétique. Le synthétique D896_M128 le confirme : 5/2374 pages lues (ratio
d'octets 475x) donne 58.57x - l'élagage convertit les octets en temps, partiellement
(latence et queue non éliminées).

Rejeu local des fast slots sur nos domaines certifiés (silu |x|<=4, gelu |x|<=2sqrt2) :

| fast slot | erreur max mesurée | borne certifiée xeno | écart |
|---|---|---|---|
| silu `1.016356*relu(x)-0.15849` | 1.585e-01 | 3.442e-07 | 4.6e5 x pire |
| gelu `1.010719*relu(x)-0.057684` | 1.205e-01 | 3.602e-10 | 3.3e8 x pire |

Confirmation chiffrée qu'elles ne peuvent pas entrer dans nos chemins exacts.
