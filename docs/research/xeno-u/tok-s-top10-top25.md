# Tokens/s : Top 10 / Top 25 des leviers prouvés dans `bahira/*` et `xeno-papers`

Rapport de synthèse, 17/12/2026. Sources : cinq audits parallèles (papers, kernels GPU,
runtimes, coeur `xeno`, docs `docs/goal`) + balayage manuel des repos restants, à partir de
clones rafraîchis. Chaque chiffre ci-dessous sort d'un run enregistré quelque part dans un
repo ou un doc ; aucun n'est estimé par moi. Quand un chiffre est une projection du paper
d'origine, c'est écrit PROJECTED. Matériel : Tesla T4 `sm_75` (320 GB/s théorique) pour le
GPU, i7-7660U 2C/4T AVX2 ou Haswell 8 cœurs pour le CPU. La T4 est partagée et throttle :
les ratios et compteurs sont stables, les millisecondes varient de 1.3 à 2x.

## Le résumé en une phrase

Sur GPU, les seuls gains tok/s **end-to-end mesurés** sont le batch (3.9-12.9x), la capture
CUDA-graph (5.28x à B=1), SDPA (1.24x), et - sur CPU - la self-speculation prompt-lookup
exacte (1.83-4.74x), le GEMV INT8 lossy (2.5x) et les poids ternary (1.33x). Les
multiplicateurs spectaculaires de 20 à 60x (Hölder KV 19.6x, VocabHorizon 50x, WAVE 62x)
sont des gains sur **un op isolé** : aucun n'a encore été converti en tok/s de bout en bout.

## Méthode et honnêteté des sources

- 5 audits en parallèle, scope disjoint : papers (`xeno-papers`), kernels GPU (`xeno-gpu`,
  `xpv4-cuda-d128`, `xeno-kv`, `xeno-moe`, `xeno-photon`), runtimes (`xeno-llamacpp`,
  `omega-inference`, `xeno-selfspec`), coeur `xeno`, docs déjà accumulés (55 fichiers
  `docs/goal/`).
- `MEASURED` = un run a imprimé le chiffre. `PROJECTED` = extrapolation du paper ou
  template sans run. Les rapports bruts sont archivés dans `%TEMP%\opencode\toks-s\`.
- Les modèles et machines diffèrent d'un repo à l'autre : seuls les ratios intra-run sont
  comparables. Les tok/s absolus ne le sont pas.
- Les contradictions connues sont listées plus bas avec leur statut, non lissées.

## Top 10 - les leviers qui bougent réellement les tok/s

### 1. Batch + CUDA graph : le seul levier « ultra drastique » mesuré

Qwen2.5-0.5B fp16, T4, glouton, warmup + médiane de 3 : B=1 **21.83 tok/s** -> B=4
**67.18 tok/s** (3.1x) -> B=8 **282.14 tok/s** (**12.9x** total, 35.27 par séquence, donc
*mieux* qu'à B=1 par séquence). Second run du même notebook : 3.9x et 4.55x (161.19 tok/s) -
l'ordre de grandeur tient, l'amplitude varie. Avec le graph : **15 356 tok/s à B=1024**
(14 656-15 331 selon le run) contre 16 550 en FP16. Source : `t4-tokens-per-second.md`,
`t4-gpu-results.md`, papers v3 §3.2 / `XENO_T4_RERUN_2026-12-04.md`.
Pourquoi : à B=1 on est **9.0x au-dessus du plancher de bande passante** (3.12 ms/token) -
c'est l'overhead de lancement qui domine ; le batch l'amortit. Effort : faible côté client,
un serveur pour le débit. Exactitude : exacte (tokens identiques, match True à B>=256).

### 2. CUDA graph du pas de décodage entier

27.44 tok/s eager -> **144.8 tok/s** en graph à B=1 (Qwen 0.5B Top15-4Bit, T4), re-run
**148.1** ; baseline FP16 eager 36.1 -> 142.7 en graph. Soit **x5.28** à B=1. Source :
papers v3 §3.2 et `XENO_T4_RERUN_2026-12-04.md`. Le code n'existe que dans les notebooks,
pas dans `core/cuda/`. Effort moyen : buffers statiques, KV préalloué, mask mis à jour par
slot, argmax écrit dans le buffer du token suivant.

### 3. Boucle de décodage maison (sans `generate` de HF)

Sur Qwen 0.5B T4, le forward d'un token prend 28.15 ms (profil), mais `generate` en donne
45.8 ms : **~17.6 ms, soit ~38 % du temps à B=1, est la boucle Python de HF**
(échantillonnage, préparation d'inputs, synchronisations). Source :
`t4-tokens-per-second.md`. Complémentaire du graph (qui ne capture que le forward) : une
boucle maison minimale + graph est la configuration à viser. Effort faible-moyen.

### 4. Hölder exact KV-page pruning, kernel CUDA fusionné

524 288 tokens D=128, T4 : brute force 1.573 ms (170.6 GB/s) -> **0.080 ms (3345 GB/s
équivalent) = 19.60x**, **97.50 % de pages sautées, recall 100 %** (2136 == 2136), borne
supérieure exacte, zéro faux négatif. Re-runs : 19.91x, 19.85x, 16.48x. Source :
`t4-unused-assets.md`, `t4-repro`, papers v3 Ch. II.2, `levers.md`. C'est le meilleur levier
algorithmique exact pour le long contexte. Limite mesurée : sur KV homogène la borne
n'élague rien (0/512 pages) ; sur les vraies têtes Qwen l'attention est rarement piquée. Effort
moyen : maintenir les exposants par page à chaque append KV et choisir le seuil.

### 5. SDPA au lieu d'eager

17.17 vs 13.89 tok/s = **1.24x** (second run 36.49 vs 29.49 = 1.24x). T4. Source :
`t4-tokens-per-second.md`, `t4-gpu-results.md`. Gratuit - c'est déjà le défaut des
transformers récents, mais à vérifier dans chaque notebook.

### 6. Prompt-lookup self-speculation (exacte)

CPU, greedy exact (assertions 64/64, 48/48) : 6 couches/3.8M répétitif gamma=6 : **304.1 ->
638.9 tok/s (2.10x)**, acceptation 100 % ; prompt aléatoire **94.6 -> 173.0 (1.83x)**,
acceptation 78.3 % ; 8 couches/19.4M répétitif gamma=4 : **34.4 -> 163.1 (4.74x)**,
acceptation 91.3 %. Estimation honnête du repo pour du texte générique : **1.2-1.5x**.
Source : `benchmarks/RESULTS_SELFSPEC_CPU.md`. C'est le seul gain end-to-end **lossless**
mesuré hors batch/graph. Sur GPU il ne paie que si le vérificateur traite K+1 tokens en
un seul forward - d'où l'expérience U11 (`horizon.md`) : vérificateur batché.

### 7. XPv4 attention engine au long contexte

[2 cœurs] 1M tokens : 0.327 ms vs 31.563 ms dense = **96.5x** ; [8 cœurs] 0.025-0.036 vs
26.135 ms (~1029x) ; D=128 GQA [8 cœurs] B=1 1.498 vs 51.81 ms (**34.6x**). Argmax exact,
sortie attention approximative (cos 0.99999 en signal fort). Plancher honnête mesuré sur
données plates sans aiguille : **3.63x** (100 % des chunks ouverts, bande INT8 vs FP32).
MAIS sur de vrais KV Qwen : **1.0x** à 24K clés et **0.3x** à 196K - l'overhead domine
avant ~1M. Source : `xeno-photon`, `real-kv-validation/RESULTS.md`. Donc : à activer
seulement au-delà de ~1M de contexte ou sur un index clusterisé. Effort moyen (KV
incrémental, GQA, appels par tête).

### 8. Top7-3Bit GEMV (bande passante de poids)

4096x8192 BF16, T4 : raw uint4 0.654 ms (102.68 GB/s) -> **0.209 ms (222.58 GB/s VRAM,
320.97 GB/s équivalent BF16) = 3.13x** ; `xeno-gpu` 3.43x ; coeur xeno 0.187 ms / 249.21
GB/s / 1.58x. End-to-end B=1 : 148.1 vs 142.7 tok/s (~1.04x) ; **perd à B>=256** (le goulot
au batch est l'unpack + cuBLAS, pas les octets de poids). Source : `t4-unused-assets.md`,
`t4-repro_2026-12-16.json`, papers v3 Ch. II.1. Effort haut (packer + toutes les couches).

### 9. VocabHorizon CUDA LM-head (fused / 2-stage)

V=151 936, D=896, T4 : dense 6.339 ms (85.9 GB/s) -> **0.126 ms = 50.17x**, 99.79 % de pages
élaguées (5/2374), argmax exact ; 2-stage 0.0955 ms = 65.10x (second run 58.88x ; la baseline
dense a bougé 6.21 -> 5.70 ms, seul le temps absolu est citable). Synthétique D2048 :
51.20x. **Sur la vraie tête Qwen : seulement 0.17-7.67 % élagué, 0.33-0.39x vs cuBLAS**
(6.241 vs 2.197 ms). CPU : 11.77-17.00x sur 32K clusterisé ; vraie lm_head 0.46x. Source :
`core/cuda/xeno_vocab_horizon*.cu`, `t4_repro`, `t4_v11_vh2stage`, `VALIDATION_REAL_QWEN`.
Verdict : excellent en vérificateur exact ou si la tête est clusterisable ; PAS en
substitution directe sur la vraie tête aujourd'hui.

### 10. Pinned H2D + overlap

64 MB : pageable 14.672 ms (4.57 GB/s) -> pinned **5.494 ms (12.21 GB/s) = 2.67x** ;
matmul seul 35.826 vs copy+matmul 35.894 ms -> **98.8 % de la copie cachée**. Source :
`t4_next_2026-12-15.json`. Effort faible. Utile à chaque transfert de poids/prompt par token.

## 11-25 - gains d'op, mémoire et multiplicateurs conditionnels

| # | Levier | Meilleur chiffre mesuré | Scope | Exactitude | Source |
|--:|---|---|---|---|---|
| 11 | Hybrid unpack -> cuBLAS au batch (B>=256) | 262.9 us vs WMMA on-the-fly 1 245.2 us (4.7x), mais 0.65x vs cuBLAS direct 170 us | op | exact vs poids | papers v3 Ch. II.5 |
| 12 | INT8 GEMV 8-row (lossy) | 2.50x génération (top-1 0.733) / 2.10x (top-1 0.867), PPL +12.1 % / +2.4 % | modèle entier | LOSSY | `real-kv-validation/RESULTS.md` |
| 13 | GEMV int8 fusionné Jeeves lm_head 32000x576 | 1.61-1.93x (médian 1.78x), 3.55x moins d'octets lus | op | exact pour int8 | `gemv-jeeves.md` |
| 14 | Poids ternary (mode 0x08) | 1.33x B=1 (1.33-1.51x) ; 1024² : 1.73x B=1, 6.52x B=16, 12.59x B=128 | modèle entier | poids exacts | `docs/XENO_INF_GPU_DECODE.md` |
| 15 | MTP-2 spéculatif (llama.cpp Qwen4) | 61.63 vs 53.79 tok/s MTP-1 = **1.15x**, accuracy 90 % (18/20) | modèle entier | exact greedy | `T4_QWEN4_SPEED_EVAL_RUN.md` |
| 16 | XenoInfLinear au batch | 2.56x B=8, 9.03x B=32, 8.14x B=128 (CPU) | modèle entier | ~ULP | `XENO_INF_GPU_DECODE.md` |
| 17 | INT4 Tier-0 KV sur XPv4 | KV 1M 82.2 MiB vs 146.2 INT8 vs 1024 FP32 (6.23x); cos 0.98976 | KV | approximatif | `xeno-photon` |
| 18 | KV RoPE compression lossless | ratio réel estimé ~50-61 % (4.59 % analytique) ; 1-step predictor 73.09 % exact vs 47.96 % AR(2) | KV | lossless | papers v2 §4.4 |
| 19 | Décodeur `.xnt` CUDA | 16.7M valeurs bit-exactes, 0.09 s GPU vs 0.36 s CPU = **3.9x** | op | bit-exact | `xnt-gpu` README, `t4-gpu-results.md` |
| 20 | Softmax O2 exacte + Dinkelbach | 9.1x à 1M clusters tight (264/3907 chunks), 2.4x à 100K ; 2.55x plus lent sur données lâches | op | exact certifié | `RESULTS_DINKELBACH.md` |
| 21 | Fusion exp_fast / table RoPE / softmax two-pass (FASTSLOT) | attention_f32 1 496 700 -> 717 400 ns (**2.09x**), softmax 396 600 -> 53 300 (**7.4x**), logsumexp **9.8x** | kernel | approx 1e-4 parité | `xeno-lang docs/FASTSLOT_PASS.md` |
| 22 | INT8 prefilter XPv4 + rerank fp32 | 2.09x AVX2 (23.0 -> 11.0 ms), 4.34x scalaire mac, 0 mismatch | kernel | exact | `RESULTS_XPV4_INT8_MMAP.md` |
| 23 | Split-K GEMV (K>=2048) | down_proj 64.8 vs 67.9 us 1-warp | op | ~exact | papers v3 §3.2 |
| 24 | Formats Q6/Q8 | -62 % / -50 % VRAM ; GEMV 1.79-2.16x sur shared expert ; PPL 15-22x pire (inutilisable tel quel) | mémoire | lossy | papers v3 Ch. IV.2, `xeno-llamacpp` |
| 25 | tANS-11 decode GPR-only (streaming de poids) | ratio 47.64 %, decode 0.52 GiB/s 1T / 0.71 GiB/s 2T ; build v6 : 6.86 GiB/s | op | lossless | papers v3 Ch. I |

Mémoire pure, hors tok/s, mais réelle : sidecar XENO 72.54 % bit-exact sur les vrais poids,
VRAM e2e T4 958.3 -> 268.3 MiB (-72 %), `.xnt` 942 -> 630 MiB, NF4 2.2x moins de VRAM pour
0.63x de vitesse, embedding dedup 259.7 MiB.

## Ce qui a été mesuré et PERD (ne pas refaire à l'identique)

- **Spéculation standard** : T4 0.5B draft + 3B NF4 = 0.38x ; CPU xeno-selfspec draft T0/T0+T1
  = 0.48-0.49x ; vérificateur certifié omega = 8.4x plus lent que le dense ; Horizon-Jump
  accepté 0/64 (même un draft parfait fait 0.47x). Seul le prompt-lookup exact gagne.
- **`torch.compile(reduce-overhead)`** : 0.94x / 0.91x. **NF4 pour la vitesse** : 0.63x.
- **Codec-in-decode en tok/s** : XenoInfLinear B=1 = 0.41-0.77x CPU et 0.08x host / 0.02x
  device sur T4 ; hook BF16 llama.cpp tg128 = 0.41x ; WMMA + unpack on-the-fly B=256 = 0.14x.
  Il achète de la RAM, pas des tok/s, sauf au batch (B=8+) ou en ternary.
- **VocabHorizon sur la vraie tête** : 0.33-0.46x vs dense (peu de lignes élaguables).
- **XPv4 sur vrai KV** 24K-196K : 0.3-1.0x. **v7 GEMV** : 0.54-0.71x. **Bucket GEMV exact** :
  0.04x. **Top7 CPU** : 0.35-0.42x. **KV pruning kernel au batch 1** : 0.26x générique.
- **ZeroCopy-MoE** : 2.2-3.56x annoncé, 0.73-0.93x reproduit sur 2 cœurs. **qpar** en
  séquentiel : médian 1.31x vs B=1 mais 0.27-0.39x vs GEMM batch-16. **Page-tier pre-bound** :
  0/9504 pages réelles élaguées. **Best-first / batched spectral** : 0.15-0.70x.
- **Subbotin AVX2** : decode 1.28x mais encode 0.67x.

## Contradictions ouvertes (statut inchangé)

1. **lm_head 151936x896** : 1.11x plus rapide (Top15-4Bit) vs 0.66x (v3 CSR). NON RÉSOLU.
2. **cuBLAS en général** : 1.26x vs 0.54x/0.66x/0.48x. NON RÉSOLU.
3. **Top7 CPU AVX2** : 15.34 GB/s vs 1.09-1.84 GB/s (~10x d'écart). NON RÉSOLU.
4. **Top7-3Bit GPU** : RÉSOLU le 17/12 - 222.77 GB/s reproduit ; 76.75 GB/s était un autre
   chemin (decode-only). Les deux sont vrais.
5. **Batch B=8** : 12.9x (282.14) vs 4.55x (161.19) - deux runs du même notebook.
6. **3B fp16 T4** : 17.95 vs 23.64 tok/s.

Ce qui trancherait 1-3 : un seul run T4 du même kernel avec compteurs identiques, Top7 v2.1
et v2, lm_head Top15-4Bit et v3 CSR, octets VRAM et octets de sortie affichés séparément.

## Pour nos Qwen : le plan concret

- **Débit (plusieurs requêtes)** : batch + CUDA graph. C'est mesuré à 15.3k tok/s sur 0.5B et
  c'est la seule voie « ultra drastique » prouvée. Point de référence réel sur 35B-A3B :
  **38.46 tok/s warm sur T4** (IQ2_XXS full GPU, 358 graphs réutilisés) ; 4.19 tok/s si 16
  couches MoE vont sur CPU.
- **Latence à B=1** : graph du pas entier (5.28x) + boucle maison (~38 % du temps) =
  la combinaison qui attaque les deux surcoûts mesurés.
- **Long contexte** : Hölder KV exact (19.6x sur le scan) ; XPv4 seulement au-delà de ~1M.
- **LM-head** : VocabHorizon en vérificateur exact (argmax identique) ou après clustering
  de la tête ; pas en substitution directe.
- **À éviter** : speculation HF standard, NF4 pour la vitesse, `compile`, codec-in-decode à
  B=1, XenoInfLinear sur T4.

## Prochaines expériences (les plus rentables d'abord)

1. Graph + boucle maison dans un même runner, mesuré à B=1 sur Qwen 0.5B : prédiction
   >= 5x sur eager et plus haut que le graph seul (le graph actuel n'a jamais été combiné
   avec la suppression de la boucle HF).
2. Hölder KV branché dans l'attention de Qwen au long contexte (32K) : le scan est 19.6x,
   il reste à voir ce que ça donne en tok/s quand le KV est réel.
3. Vérificateur batché pour la self-speculation (U11) : c'est la condition de son gain GPU.
4. Trancher les contradictions lm_head/cuBLAS/Top7 CPU avec le run comparatif unique.
5. Mode-3 `.xnt` sur T4 (prédiction falsifiable ~2.5x d'occupancy).
