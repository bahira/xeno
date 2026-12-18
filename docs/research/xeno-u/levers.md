# Ce que tout ça permet concrètement : plus vite, moins de RAM

Synthèse au 17/12/2026, uniquement avec des chiffres mesurés (chaque ligne renvoie à son
ledger). Question posée : avec tout cet écosystème, peut-on faire tourner des modèles plus
vite ou avec moins de RAM ?

## Réponse courte

- **Moins de RAM : oui, mesuré.** Compression sans perte des poids BF16 (66-75 % de la
  taille), streaming `.xnt`, KV compressé à 56-73 %, poids 3 bits pour le GEMV.
- **Plus vite : oui sur des composants précis, non de bout en bout.** Le LM-head exact
  fusionné va ~18x plus vite que cuBLAS sur T4, l'attention KV Hölder ~20x, le GEMV Top7
  1.6-3.4x. Mais l'intégration dans llama.cpp est **neutre sur GPU et 0.53x en décodage
  CPU** : aucune accélération de modèle complet n'a été démontrée.
- **Le cas d'usage réaliste** : décodage limité par la bande passante mémoire. Là, plus de
  poids dans la même VRAM (3 bits, KV compressé) et des têtes exactes qui élaguent 98-99 %
  des pages donnent plus de contexte et un LM-head moins cher, pas magiquement plus de tok/s.

## Top 10 des leviers prouvés

| # | levier | gain mesuré | où | statut |
|---|---|---|---|---|
| 1 | LM-head exact fusionné (VocabHorizon CUDA) | 0.122-0.130 ms vs 5.9-6.25 ms dense = **45-51x** ; ~**18x** vs cuBLAS (2.244 ms) ; argmax exact, 99.79 % élagué | T4 | re-mesuré 4 fois |
| 2 | Attention KV Hölder fusionnée | **19.6-19.9x**, 97.50 % élagué, recall 100 % | T4 | re-mesuré 4 fois |
| 3 | Compression sans perte des poids BF16 (sidecar) | 942 -> 683 MiB = **72.54 %** (-27.5 % de RAM/VRAM), `fails=0` sur 65 081 mul_mat | llama.cpp CPU | mesuré, mais décodage 0.53x |
| 4 | Streaming `.xnt` | 942 -> 630 MiB (66.9 %), **96-98 MiB/s**, SHA-256, 0 mismatch | T4 | PASS répété |
| 5 | KV compressé (`xeno-kv`) | 56-73 % de la taille KV, 508/512 pages élaguées, FalsePruned=0, éviction 0/10 vs 10/10 | CPU | re-vérifié |
| 6 | GEMV Top7-3Bit | 0.185-0.210 ms, **221-251 GB/s VRAM** (319-362 eff), 1.57-3.43x vs BF16 brut | T4 | stable |
| 7 | LM-head certifié AVX2 INT8 (CPU) | 32K : 7.65 -> 0.45 ms = **16.67x** (binaire committé) ; 152K : ~6x ; 0 miss | CPU | bornes corrigées, cf. `[1A]` |
| 8 | Super-pages KV post-RoPE clusterisées | top-k exact, **0 recall miss** vs bruteforce, bornes plus serrées dans les couches profondes | CPU | 1 test passé |
| 9 | Tête certifiée `omega-inference` | 22.4 ms vs 24.7 ms float, vs 50.9 ms dense int (**2.3-3.8x vs dense int**), support top-k exact | CPU (runner) | 23/23 tests |
| 10 | Tête dyadique OCH1 + échantillonneur exact (`omega`) | erreur relative **8.04e-6** (11 bits : 9.36e-3), 0 évaluation ; chi2 14.9 (df 18) à 20k tirages, crit 28.9 | CPU | mesuré |

## 11-25 : secondaires ou conditionnels

| # | levier | ce qu'on sait | statut |
|---|---|---|---|
| 11 | `xenocc` (poids empaqueté au build, décodé dans la FMA) | ELF **75.14 %**, 2.64x vs `gcc -O3`, mais **0.31x du AVX2 manuel** | CPU |
| 12 | `xeno-unified4k` (routeur par tuile) | ratios 66.9 % entropie / 73.2 % bande passante sur dense ; le routeur choisit tout v6 sur ces entrées | CPU |
| 13 | `xeno-moe` (routage Top-2) | routage exact ; 0.84x / 0.43x / 1.00x / 0.70x ici - le 2.20x du README ne se transpose pas | CPU |
| 14 | Formats Q6/Q8 de llama.cpp (`xeno-llamacpp`) | test et sidecar reproduits ; c'est la pièce manquante pour compresser un GGUF **quantifié** | CPU |
| 15 | dp4a exact par buckets 9 bits | Run1 == Run2, max\|dy\| 8.2e-08 | ancien T4 |
| 16 | Top15-4Bit LM-head (`xeno_qwen_top15`) | compile en lib ; pas de runner | T4 |
| 17 | Pont KV réel (`real-kv-validation`) | +18.6 % de perplexité, cos 0.90 couche - le pont coûte | CPU |
| 18 | Self-speculative (`xeno-selfspec`) | T0 68.8 %, T1/T2 100 % d'accord ; 0.48-0.49x sur CPU | CPU |
| 19 | Moteur INT8 (ancien T4) | 16.5k dense / 25.5k MoE décodage, 22.6k / 43.2k prefill | ancien, non re-vérifié |
| 20 | Qwen4-35B-A3B GGUF sur T4 (ancien) | 38.46 tok/s à chaud (10.3 GiB), IQ3 4.19 limité PCIe | ancien, non re-vérifié |
| 21 | XENO-Q6/Q8 CUDA (ancien) | cos 0.994-0.9996 à -62/-50 % de VRAM | ancien, non re-vérifié |
| 22 | Famille XPv4 exacte (vecdb, CRISPR, Ising, Sharpe...) | 46 problèmes exacts, branche-and-bound, 100 % de recall | D=64 CPU ; D=128 sur prompts |
| 23 | Coffre de vérification (Freivalds, `xeno_vault_cli`) | détecte une triche à 1 bit avec probabilité 1-2^-61 | CPU |
| 24 | WAVE 3D | 61-106x, 0 diff, 1536 -> 24.3 MiB | T4, mais ce n'est pas un LLM |
| 25 | Kernel `.xnt` CUDA (`xnt-gpu`, maintenant dans xeno) | bit-exact sur T4, 0.09 s GPU vs 0.36 s CPU = 3.9x | T4 |

## Ce qui perd (ne pas refaire sans changer quelque chose)

- GEMV fusionné XENO vs cuBLAS : **0.48-0.66x** sur T4.
- Décodage XENO-BF16 dans llama.cpp : **0.53x** du dense (CPU), stable sur deux runs ;
  neutre sur GPU (1.01x/0.99x, -7 % au second run).
- `decode_rows` GPU : **0.0073x** du C hôte (372 ms vs 2.7 ms), bit-exact.
- XPv4 LM-head par chunks : **0.245x** du dense - remplacé par le kernel fusionné (18x).
- `xeno-moe` sur ce CPU : 0.43-1.00x.
- Spéculatif sur CPU : 0.48-0.49x.

## Nouveaux leviers intǸgrǸs (18/12/2026) - dǸcodage CPU

Sources : `SpearVM` `c3c0279` (devenu un moteur de dǸcodage complet), `xnt-gpu`, CI
`toks.yml` de `bahira/xeno`. Chaque ligne a ǸtǸ mesurǸe par un run (le ledger complet :
`toks-ci.md`, `t4-gemv-ci.md`, `t4-champion.md`, `repo-survey.md`).

| levier | chiffre mesurǸ | oǹ | statut |
|---|---|---|---|
| KV int8 certifiǸ (SpearVM `kv8`) : borne de score exacte + argmax certifiǸ avec fallback | 36 B/valeur vs 128 (3.56x plus petit), 75 % d'argmax certifiǸs, 0 dǸsaccord | CPU | portable vers `XenoExactKVHead` |
| Shortlist `K` adaptatif certifiǸ (SpearVM `shortlist`) | argmax exact sur shortlist int8 + rescore fp32, K double jusqu'�� certification | CPU | mǦme idǸe que notre dǸcision "vǸrificateur" |
| Attention C fusionnǸe (SpearVM) | **exacte** (diff 0.0) mais **0.66-0.73x de torch SDPA** au dǸcodage (1x256, 1x1024) ici ; son 12.94x est contre son propre numpy | CPU AVX2 | ne pas porter le kernel, porter la certification |
| Attention linǸaire C (SpearVM) | T=2048 : **8.1 vs 270.3 ms = 33.17x** vs numpy naǻf | CPU AVX2 | intǸressant pour de longs contextes |
| Fenêtre KV + cache RoPE glissant (SpearVM) | decode 1.10x / 1.26x / 1.69x / 2.86x �� ctx 32/64/128/256 ; RoPE 6.55x �� ctx 256 | CPU | bornǸ, exact |
| PHOTON-lite (fenêtre bornǸe) | 8x de borne de cache, paritǸ de qualitǸ, decode 28.8 vs 43.2 ms | CPU | gagne en mǸmoire |
| DǸcodeur `.xnt` CUDA (`xnt-gpu`) | bit-exact T4, 0.09 s GPU vs 0.36 s CPU = **3.9x** ; mode-3 occupancy ~2.5x prǸdit, en attente d'un run T4 | T4 | dǸj�� en #25 |
| Batch CPU (CI `toks`) | Qwen 0.5B fp32 8.56 -> **74.86 tok/s �� B=64 (8.74x)** ; int8 2.72x �� B=1 mais **non exact** (4/48) ; SmolLM2-135M int8 34.42 -> **472.86 �� B=128 (13.7x)** ; `torch.compile` 0.99x | CPU runner | le batch reste le levier universel |
| XL GEMV vs C | **8.76x** vs C -O3, **0.93x** vs C -ffast-math | CPU runner | XL gagne contre C standard seulement |
| Qwen4-35B-A3B IQ2 sur T4 nue | **15.87 tok/s** decode (ncmoe=8), 3.50 �� ncmoe=41, prefill 84.17 | T4 + 12.7 GB RAM | sans High-RAM |
| Prompt-lookup sur vrai Qwen | 1.80x synthǸtique (93 % d'acceptance), **1.07x** rǸel fp32 (19.6 %), 1.77x int8 mais inexact | CPU runner | l'acceptance rǸelle est basse |

Ce qui ne change pas : toujours aucun gain de bout en bout sur un mod��le complet par la
compression ni par les kernels seuls ; le batch et le CUDA graph restent les seuls
multiplicateurs totaux prouvǸs (12.9-15.7x).

## Ce qu'il faudrait pour un vrai gain de bout en bout

1. Brancher VocabHorizon et Hölder KV dans un vrai modèle (llama.cpp n'a aujourd'hui que le
   patch XPv4).
2. Mesurer les tok/s de bout en bout avant/après, pas le kernel seul.
3. Compresser un GGUF quantifié (Q6/Q8), pas seulement du BF16 - la seule pièce manquante
   pour que la RAM baisse sur les modèles qu'on fait tourner en pratique.
