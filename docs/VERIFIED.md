# Preuves vérifiées (registre)

Ce fichier consigne ce qui a été **réellement exécuté** sur la machine de dev, avec les sorties exactes, et ce qui ne l'a pas été. Toute affirmation absente de ce registre doit être considérée comme non vérifiée.

## Environnement

- Intel i7-7660U (2 cœurs / 4 threads), 16 Go RAM, Windows, GCC 15.2.0 (MinGW-w64), OpenMP 4 threads.
- Pas de clang, MSVC, cmake, make, nasm, CUDA, ni libasan/libubsan.
- Les **débits** (GB/s, tok/s) varient fortement avec la charge machine ; les **ratios, erreurs et parités** sont déterministes.

## Commandes de reproduction

```
gcc -O3 -march=native -ffp-contract=off -Wall -Wextra -Werror -std=c99 xeno_verify.c -lm -o xeno_verify
gcc -O3 -march=native -ffp-contract=off -Wall -Wextra -Werror -std=c99 xeno_foulek.c -lm -o xeno_foulek
gcc -O3 -march=native -ffp-contract=off -fopenmp -Wall -Wextra -Werror xeno_omega.c -lm -o xeno_omega
./xeno_verify && ./xeno_foulek && ./xeno_omega
```

## 1. `xeno_verify.c` : codec Top7-3Bit, Shannon split-plane, Freivalds F(2^61-1)

Sortie :

```
[XENO-VERIFY] N=1048581 | Parity=TRUE | Top7-3Bit=74.60% | Shannon=65.78% | exc=20461 | Freivalds=(1,0)
[VERDICT] PASS
```

- `N = 1 048 581` est volontairement non multiple de 8 : la queue du codec est exercée.
- `Parity=TRUE` : décompression bit-exacte (`memcmp == 0`).
- `Freivalds=(1,0)` : `rᵀ(Wx) == (rᵀW)x` accepte le produit honnête et rejette une forgery d'un bit.
- Limite : le test Freivalds est probabiliste (faux positif ≤ 1/|F| par vecteur), et il valide la cohérence algébrique du produit, pas la validité des données. `74.60 %` et `65.78 %` sont des mesures sur gaussien synthétique, pas des garanties.

### 1b. Sur poids reels (Qwen2.5-0.5B, projection de sortie liee = `embed_tokens` 151936 × 896, f32)

Note de nommage : Qwen2.5-0.5B n'a PAS de `lm_head.weight` separe (embeddings lies, verifie dans le safetensors). Le tenseur teste ici est donc `model.embed_tokens.weight`, qui sert aussi de projection de sortie. Les docs plus anciennes qui disent "lm_head" designent ce meme tenseur.

Le tenseur réel (544 Mo f32, extrait du Hub par HTTP Range) converti en BF16, puis passé au codec :

```
[XENO-VERIFY --weights lm_head.f32] N=136134656 | Parity=TRUE | Top7-3Bit=76.74% | Shannon-Bound=66.12% | exc=3625184 (2.66%)
[VERDICT] PASS
```

- `Parity=TRUE` sur 136 M éléments réels : la décompression est bit-exacte aussi hors données synthétiques.
- `76.74 %` du BF16 (soit **-23.3 %** de RAM/VRAM) sur des poids réels : le chiffre `72 %` du log est dans cet ordre de grandeur. La borne de Shannon (66.12 %) montre qu'il reste ~10 points de marge à un codec parfait.
- Limite : c'est un ratio de taille, pas un gain de vitesse ; et il dépend du tenseur (les embeddings/activations ne se compressent pas forcément pareil).
- Bug réel trouvé en testant BitNet (D=2560) : `float wf[2048]` sur la pile débordait pour D_pad > 2048 (segfault 0xC0000005). Corrigé en VLA `wf[d_pad]` ; parité inchangée après le fix.

### 1c. Matrice cross-architecture (TOP-2)

32 tenseurs reels, 4 modeles, via `xeno_verify --weights` : Qwen2.5-0.5B (bf16), Jeeves-Small-95M (fp32, D=576), opt-125m (fp16), distilgpt2 (fp32). Rapport complet : `docs/goal/codec-matrix.md`.

- **Parite bit-exacte sur 32/32 tenseurs** (`Parity=TRUE`, `[VERDICT] PASS`).
- Meilleurs ratios : embeddings/lm_head (moyenne 76.3 %, exc 2.5 %) et projections MLP (77.9 %). Pires : projections d'attention (82-86 %), avec un cas extrême **distilgpt2 `c_proj` = 106.54 %** (exc 12.60 %, borne Shannon 70.08 %, re-verifie a la main) : le codec peut GROSSIR un tenseur a exceptions denses.
- Le ratio est pilote par les exceptions : `ratio ~ (1.375 + 6*exc)/2` reproduit chaque mesure (2.66 % -> 76.74, 12.60 % -> 106.54) ; la borne de Shannon n'a pas de terme d'exception, d'ou l'ecart.
- Limite : un seul tenseur par type et par modele (pas de dispersion par couche), et les sources fp32/fp16 passent par un arrondi BF16 avant codage : la parite est prouvee sur les donnees arrondies BF16, pas sur les poids d'origine.

Extension (agent, `docs/goal/codec-extra.md`), 18 tenseurs de plus, parite TRUE partout :

- whisper-small (poids CTranslate2 **fp16**, pas BF16) : le codec peut **grossir** ces tenseurs. Balayage complet des 395 tenseurs (`docs/goal/whisper-check.md`, rejoue en numpy du C, bit-exact sur 9 tenseurs passes aussi par le binaire) : ratio 68.88-167.32 %, exceptions 0-32.68 %, **33/395 au-dessus de 100 %**, parite TRUE partout. Mecanisme : chaque exception coute 6 octets et n'en economise que 0.375. Chiffres du premier agent (193-315 %, 42-82 %) : refutes.
- NLI MiniLM / distilbert SST-2 : 73.9-78.0 %. glublm-36m : 73.47 % sur 39.3M params.
- Qwen2 embed : 76.79 % (exc 2.68 %, Shannon 66.08 %, re-verifie a la main) vs Qwen2.5 76.74 % : indistinguables.
- Dispersion par couche sur Qwen2.5 `q_proj` : 80.01-85.45 % (couches 0/5/12/23), les couches extremes compressent le moins.
- Arrondi BF16 des sources fp16 (opt-125m) : 1 374 145 / 1 574 400 elements (87.3 %) perdent des bits de mantisse a l'arrondi. Attention : la parite `memcmp` est prouvee sur les donnees arrondies BF16, pas sur les poids fp16 d'origine. Codec sur opt-125m embed : 76.39 % (exc 2.55 %, Shannon 65.87 %).

### 1d. Algebre exacte sur tenseurs reels (TOP-4/5)

Sur `q_proj` reel de Qwen2.5-0.5B (896x896), 229 376 produits scalaires, reference exacte `fsum` certifiee contre `Fraction` :

```
max |naive fp32 - exact| = 3.843e-05
max |fp32 BLAS  - exact| = 1.773e-05
max |fp64       - exact| = 1.776e-15   (fp64 n'est pas exact, quelques ulps)
Freivalds F(2^61-1), 1000 essais : produit honnete accepte 1000/1000 | forgery 1 element acceptee 0/1000
```

- C'est l'erreur que l'accumulateur Kulisch elimine : ~3.8e-05 en absolu sur des dots reels.
- La garantie de Freivalds est la borne 1/p = 4.34e-19 ; le 100 % mesure est empirique (un seul tenseur, un seul sens de forgery).
- Rapport complet : `docs/goal/algebra-real.md`.

## 2. `xeno_foulek.c` : codecs sans perte + audit contextuel

Sortie :

```
[CTX-BF16 N(0,0.02^2)] SplitBound=65.78% (10.525 b/w) | JointCtxBound=65.23% (10.437 b/w, gain=-0.088 b/w)
[FOULEK-WAVE-BF16] raw=8.00 MiB -> 2.14 MiB (26.80%, 3.73x) | enc=0.92 GB/s dec=1.63 GB/s | memcmp==0: 1
[FOULEK-243 TERNARY] zero_blocks=49152/65536 | BF16(8.00 MiB) -> 0.27 MiB (3.32% = 0.531 bits/w, 30.1x vs BF16!) | enc=4.13 dec=3.15 GB/s(eqBF16) | exact=1
[FOULEK-FWHT64-Q2 (12.5% = 8x!)] Outlier-Block Q2 MSE: Raw=2.9753e-03 -> FWHT64=1.6974e-04 (17.53x lower error!) | Cos=0.92162
```

- CTX-BF16 : la borne jointe `H(E,M)+1` (65.23 %) est inférieure de `0.088 b/w` à la borne split `H(E)+8` (65.78 %) → la mantisse dépend de l'exposant (queues gaussiennes), la borne split surestime. C'est une borne entropique, pas un codec réalisable.
- FOULEK-WAVE et FOULEK-243 : `memcmp == 0` vérifié.
- Sur BitNet-2B (`q_proj` 6 553 600 ternaires, 49.62 % de zéros), Base-243 = 1 418 774 octets = 10.82 % du BF16, soit **1.15x plus petit que le stockage 2-bit packed d'origine du modele** (1 638 400 octets) et 6.4x plus petit que Top7-3Bit (9 011 200 octets) : pour du ternaire, Base-243 est le bon codec. Cout documente (modele de cout, pas un encodeur execute). `docs/goal/bitnet2.md`.
- **Attention au `30.1x`** : il vaut pour ce jeu de données à ~75 % de blocs zéro. Sur du ternaire dense (BitNet 1.58b), le format coûte 14 octets par 64 poids = `1.75 b/w` ≈ 9.1x vs BF16, pas 30x.
- FWHT64-Q2 : quantification 2 bits **avec perte** (MSE ÷ 17.53, Cos 0.92162) ; ce n'est pas un codec sans perte.
- Les débits (GB/s) ci-dessus sont ceux de cette machine ; ceux du log AI Studio (1.32 / 1.87 GB/s, 8 vCPU) sont différents.
- Sur du vrai texte (wikitext-2, tokens Qwen2.5/distilgpt2), l'écart split-joint vaut ~4 b/token (I(E;M) = +2.42/+4.31/+4.03 pour k=1/2/4) contre 0.088 b/w sur les poids gaussiens : pour des ids de tokens, octet haut et bas sont fortement dépendants, donc un codec texte doit modéliser le symbole joint. Réserve : 3 % des ids Qwen dépassent 16 bits. `docs/goal/foulek-text.md`.

## 3. `xeno_omega.c` : pruning certifié, Shared-BVH Batch-16, FFN ReLU exact

Run pleine échelle (1M Attn × 524K FFN, données non triées), `rc = 0` (gate de parité `attn_err < 1e-4` et `ffn_err < 1e-4`) :

```
[PARITY_B16] Att_open=525/66826 (0.786%, err=8.345e-07) | FFN_open=543/34185 (1.588%, err=5.424e-06) | Neff0=160.5
[HONEST_DENSE_AVX2_8T] 732.25 ms/tok -> 1.37 tok/s (1-layer 1048576 Attn + 524288 FFN)
[SHARED_B16_1T] 1833.1 queries/s (1342.3x) | HorizonJump(L=64): 117318.9 tok/s (85907.0x)
[SHARED_B16_8T] 3107.3 queries/s (2275.4x) | HorizonJump(L=64): 198870.0 tok/s (145623.0x!!)
```

Run réduit (surcharges `-DN_KV=(1u<<17) -DN_FFN=(1u<<16)`), utilisé par la CI :

```
[PARITY_B16] Att_open=58/9768 (0.594%, err=2.384e-07) | FFN_open=75/4997 (1.501%, err=2.012e-07) | Neff0=31.8
```

- Les nombres de parité pleine échelle (`525/66826`, `8.345e-07`, `543/34185`, `5.424e-06`, `Neff0=160.5`) sont **identiques au log AI Studio**.
- Le certificat est un vrai minorant : Parseval-16D (`H_64` orthogonale), boîtes/boules 64D, borne triangle batch. Le pruning reste valide quand `m_best` augmente (tau ne fait que décroître).
- Le taux de pruning est **data-dependent** : sur des poids réels, la même machinerie n'a rien pruné (0.91x sur le lm_head Qwen).
- Les ratios `1342x / 2275x` dépendent de la baseline dense, qui jitte énormément (4.82–42.13 tok/s dans le log, 1.37 tok/s ici). Les `198 870 tok/s` d'ici et les `608 866 tok/s` du log sont le même code sur du matériel différent : à prendre comme ordre de grandeur, pas comme mesure reproductible.
- `HorizonJump` compte `L` jetons par saut quand `Neff` passe un seuil : c'est un débit « horizon compté », **pas** une génération multi-tokens acceptée/vérifiée.

## 5. Inférence Qwen2.5-0.5B sur ce nœud (baseline)

`transformers 5.15.0` + `torch 2.9.1+cpu`, fp32, 4 threads, génération greedy :

```
[HF CPU fp32] prefill 13 tok: 0.695s
[HF CPU fp32] decode 32 tok: 8.34s -> 3.84 tok/s
[HF CPU fp32] weights: 494.0M params, 1.98 GB fp32
```

Baseline llama.cpp Q4_K_M du même modèle (`llama-bench`, GGUF officiel Qwen2.5-0.5B-Instruct, 462.96 MiB, 4 threads) :

```
| backend | ngl | test | t/s |
|---|---|---|---|
| Vulkan (iGPU) | -1 | pp13 | 14.26 ± 4.95 |
| Vulkan (iGPU) | -1 | tg32 | 11.64 ± 1.66 |
| Vulkan (ngl 0, CPU) | 0 | pp13 | 24.44 ± 4.73 |
| Vulkan (ngl 0, CPU) | 0 | tg32 |  8.95 ± 1.06 |
| Vulkan (ngl 0, CPU) | 0 | pp13 | 20.44 ± 10.10 |
| Vulkan (ngl 0, CPU) | 0 | tg64 |  6.97 ± 0.95 |
```

- En CPU pur, Q4_K_M décode entre `6.97` et `8.95 tok/s` selon la charge, soit au moins **1.8x** la baseline HF fp32 (3.84 tok/s) : la quantification 4-bit et les noyaux ggml optimisés paient, même sans GPU.
- `llama-bench` rapporte `630.17M params` pour ce GGUF : c'est 494M + le `lm_head` non partagé (151936 × 896 = 136M), pas une erreur de comptage.
- Limite : `llama-cli` avec ce build ne produit aucune sortie exploitable sur cette machine (exit 1, aucun token) ; la mesure vient de `llama-bench`, qui fait un vrai prefill + decode.

Comparaison avec XENO (codec mesuré section 1b) :

- BF16 = 0.98 Go ; compressé à 76.74 % = 0.75 Go.
- Décompression 1 thread : 1.35 GB/s → plafond `0.75 / 1.35 ≈ 0.55 s/token` ≈ **1.8 tok/s**, en dessous des 3.84 tok/s denses.
- Le décodage dense lit déjà ~7.6 GB/s de poids effectifs : il est déjà proche de la bande passante, et 4 threads de décompression (~5.4 GB/s) n'apporteraient au mieux que la parité, avant le coût du GEMV.
- **Verdict : sur ce nœud, XENO est un économiseur de RAM/VRAM (×0.77 en BF16), pas un accélérateur d'inférence pour un modèle dense.** Un gain exigerait un chemin memory-bound où la décompression est plus rapide que la lecture BF16, ce qui n'est pas le cas ici.

## 6. `xeno_omega_complete.c` (build consolidé, `--quick` et FULL)

Compilé `-std=c11 -Wall -Wextra -Werror` avec GCC 15.2.0. Portabilité : `a32_alloc` utilise `malloc` sous MinGW (`aligned_alloc` absent, toutes les charges AVX2 sont non alignées) ; les `if` en cascade du source d'origine ont été séparés pour `-Werror`.

`--quick` (N_KV = N_FFN = 131072, CI/ASAN) :

```
[FOULEK] CtxBF16: Split=65.78% Joint=65.19% | Top7=74.59% (exact=1) | Wave=26.77% (exact=1) | Base243=3.32% (exact=1)
[ALGEBRA] Kulisch=3.141593 (err=0.0e+00) | Freivalds=(honest:1, cheat:0) | NaN_Heal=2/2
[OMEGA-PARITY] Att_open=56/9768 (err=2.384e-07) | FFN_open=128/9530 (err=4.694e-07) | Single_open=56 (Neff=23.5)
[STATUS] ALL_PASS_BIT_EXACT
```

FULL (1M Attn × 524K FFN), `rc = 0` :

```
[FOULEK] CtxBF16: Split=65.78% Joint=65.23% | Top7=74.68% (exact=1) | Wave=26.79% (exact=1) | Base243=3.32% (exact=1)
[ALGEBRA] Kulisch=3.141593 (err=0.0e+00) | Freivalds=(honest:1, cheat:0) | NaN_Heal=2/2
[OMEGA-BUILD] Atlas=28174.0 ms | FFN=15306.0 ms
[OMEGA-PARITY] Att_open=384/66826 (err=8.345e-07) | FFN_open=444/34185 (err=5.424e-06) | Single_open=384 (Neff=241.5)
[SPEED] Dense8T=0.48 tok/s (2075.00 ms) | OMEGA-B16-8T=648.6 q/s (1345.9x) | HorizonJump(L=64)=41512.1 tok/s (86137.6x!)
[STATUS] ALL_PASS_BIT_EXACT
```

- Les erreurs de parité (`8.345e-07`, `5.424e-06`) sont identiques au log AI Studio ; les compteurs de chunks ouverts diffèrent légèrement (384 vs 525 sur 66826, 444 vs 543 sur 34185) car la version consolidée explore top-16 en phase 1, mais la parité reste exacte.
- Kulisch : `1e18 + π - 1e18` restitue π exactement (err 0).
- Dense8T = 0.48 tok/s ici contre 4.82–42 dans le log : machine plus lente. Les ratios (`1345.9x`, `86137.6x`) dépendent de cette baseline.

## 7. GEMV fusionne vs lecture BF16 brute (`xeno_gemv_bench.c`, lm_head reel)

`./xeno_gemv_bench --weights lm_head.f32 151936 896` (i7-7660U, 4 threads OpenMP) :

```
[CODEC] M=151936 K=896 N=136134656 | compressed=76.74% of BF16 | exc=2.66% | parity=TRUE
[DECODE] 1T: 0.36 GB/s | 4T: 1.13 GB/s
[GEMV dense BF16] 1T: 386.58 ms | 4T: 242.51 ms
[GEMV fused Top7] 1T: 628.98 ms | 4T: 216.12 ms
[CHECK] max|fused-dense| = 2.086e-07 (max|dense| = 6.540e-01, rel = 3.19e-07)
[VERDICT] fused/dense time ratio 1T: 1.63x | 4T: 0.89x (>1 = fused slower)
```

- En 1 thread le chemin fusionne perd (1.63x) : la decompression coute plus que les 23 % de bande passante economises.
- En 4 threads il gagne marginalement (0.89x, soit 11 %) sur ce GEMV 151936 x 896. Gain fragile, dependant de la machine et du noyau.
- Le decodage multi-thread passe de 0.36 a 1.13 GB/s (3.1x sur 4 threads).
- L'ecart n'est pas nul (rel 3.2e-07) car les exceptions sont ajoutees apres la boucle vectorielle, dans un ordre different du chemin dense.
- Note : le decode mesure ici (0.36 GB/s 1T) differe du 1.35 GB/s mesure par `xeno_verify --weights` ; harnais et chronometrage differents, chiffre a prendre avec cette reserve.

### 7b. Pruning spectral sur poids reels : balayage des seuils (M4)

`./xeno_spectral_lmhead --weights lm_head.f32 151936 896`, compile avec `-DR_SUB=… -DVH_ETA=…` (defines surchargeables depuis ce commit) :

```
R_SUB=32 ETA=1.0002 : Dense INT8 13.312 ms/tok | Spectral 21.438 ms/tok | 0.62x | eval=61.688% | misses=0/16
R_SUB=16 ETA=1.0002 : Dense INT8  9.000 ms/tok | Spectral 33.750 ms/tok | 0.27x | eval=90.748% | misses=0/16
R_SUB=32 ETA=1.01   : Dense INT8 29.312 ms/tok | Spectral 42.312 ms/tok | 0.69x | eval=61.688% | misses=0/16
R_SUB=64 ETA=1.0002 : Dense INT8 82.375 ms/tok | Spectral 120.000 ms/tok | 0.69x | eval=58.192% | misses=0/16  (run precedent, machine chargee)
```

Apres parallelisation du tier macro (`#pragma omp parallel for` sur les bornes macro, 4 runs consecutifs) :

```
Dense INT8 12.2-17.4 ms/tok | Spectral 24.3-27.1 ms/tok | 0.49x / 0.57x / 0.53x / 0.65x  (un run isole: 0.85x)
eval=61.688% et misses=0/16 identiques dans les 4 runs
```

- Verdict : sur poids reels, le pruning spectral ne gagne dans **aucune** configuration testee (0.27x a 0.85x, toujours < 1). La parite est exacte (`misses=0/16`) : le minorant est correct, c'est le surcout du parcours BVH + test des bornes qui domine.
- Le taux d'evaluation (`eval%`) est exact et deterministe : 61.688 % a R_SUB=32, 90.748 % a R_SUB=16 (les bornes basse dimension sont plus laches), 58.192 % a R_SUB=64. Il ne change pas avec la parallelisation.
- La parallelisation du tier macro aide (meilleur run 0.85x vs 0.69x) mais ne renverse pas le signe : la baseline dense est elle-meme OpenMP 4 threads.
- Les ratios `x` sont bruyants : la baseline dense elle-meme oscille de 9 a 82 ms/tok entre runs. A lire comme un ordre de grandeur, pas une mesure.
- Conclusion honnete : data-dependent et defavorable ici. Un gain exigerait des bornes beaucoup plus serrees (plus de dimensions spectrales) sans payer la traversee, ce qui n'est pas demontre sur ce noeud.

### 7c. Query-parallel spectral pruning (`-DXENO_EXPERIMENT_QPAR`)

Le dense utilise 4 threads OpenMP ; le spectral sequentiel traitait les 16 requetes une a une sur 1 thread. Les requetes sont independantes, donc les repartir sur les threads est exact par construction. Le bloc ajoute derriere le define re-execute les memes 16 requetes en `#pragma omp parallel for schedule(dynamic,1)` et compare chaque id au dense.

13 repetitions sur le vrai lm_head :

```
0.51x / 1.01x / 1.07x / 1.17x / 1.22x / 1.27x / 1.31x / 1.48x / 1.49x / 1.69x / 3.21x / 3.39x / 4.13x
mediane 1.31x | 12 runs sur 13 > 1 | argmax mismatches = 0/16 dans chaque run
```

- C'est le premier regime ou le pruning spectral peut battre le dense B=1 sur poids reels (sequentiel : 0.27x-0.85x, §7b), mais le gain n'est PAS robuste.
- Gain uniquement contre le dense **B=1** : contre le Dense Batch-16 GEMM, le meilleur chemin spectral perd toujours (`0.14x-0.39x` selon modele/run). Le pruning spectral n'est competitif qu'en decodage mono-requete ; en prefill batché le dense B16 reste plusieurs fois plus rapide.
- Non robuste : 16 runs Qwen2.5 (0.51x a 4.13x, mediane ~1.3x mais 3 runs sur 16 sous 1) et 3 runs BitNet D=2560 (1.17x median, 3/3 > 1) ; le signe contre B=1 depend du modele et du run (`docs/goal/qpar-more.md`). Seul le deterministe est stable : mismatches 0/16, eval 61.688 % (Qwen) / 52.713 % (BitNet), union oracle 8.82 % / 7.29 %.
- Le gain vient de l'usage des threads, pas du pruning : `eval` reste 61.688 %.
- Tres bruyant (0.51x sous forte charge) : a lire comme une distribution, pas un chiffre unique.
- Laisse derriere le define (comportement par defaut inchange) tant qu'une vraie boucle d'inference ne batche pas 16 requetes.
- Deux autres essais rejetes par la mesure sont documentes dans `docs/goal/BREAKTHROUGH.md` : leaf batche 8 lignes (`eval` 61.7 % -> 158 %, pire) et best-first au niveau feuille (`eval` inchange, plus lent).

## 4/7. Ce qui n'est PAS vérifié ici

- **ASAN/UBSAN** : impossible en local (MinGW n'a pas libasan/libubsan). Branché en CI (`ci.yml`) et dans les notebooks Colab. Le `rc = 0` du log AI Studio n'est pas re-vérifié localement.
- **T4 / CUDA `sm_75`** : aucun nvcc/CUDA sur cette machine ; uniquement dans `notebooks/qwen4_xeno_colab_t4.ipynb`.
- Les identifiants de modèles HF (`Qwen/Qwen4-35B-A3B`, `unsloth/Qwen4-35B-A3B-GGUF`, `Qwen/Qwen2.5-3B-Instruct`) répondent HTTP 200, mais leur contenu n'a pas été téléchargé/exécuté ici.
- Tous les blocs AI Studio absents du repo (`v6 tANS`, `XENO-LOCAL-KRR`, `XENO-SYNAPSE-LORA`, MPPI, Heston, CRISPR, …) : sans source, ils restent des claims.

## 8. Preuves CI (GitHub Actions) - la référence depuis le 18/12

La machine de dev étant low-end, les runs qui peuvent tourner en CI y tournent, et leurs logs restent sur le repo.

- bahira/xeno, workflow `build-xeno-hooks.yml`, run 50361264807 (commit 5a1146b) : `xeno_xpv4_cuda.o` compilé par `nvcc -std=c++17 -O3 -arch=sm_75` et `xeno_ggml_hook.o` par `gcc-12 -O3 -mavx2 -mfma -fopenmp` contre llama.cpp cb89278. Commande : `gh workflow run build-xeno-hooks.yml --repo bahira/xeno`. Limite : compilation seulement - les hooks n'ont pas encore tourné au runtime (T4 requise).
- bahira/xeno-photon, workflow `reproduce.yml`, run 50366477355 : xp_v3 0/20000 violations et 329.7x à 1M ; xp_v4 371.1x à 1M, batch 17 997 q/s (B=16), VmHWM 889.9 MiB ; xp_uc2 Recall@1/10/50 = 100 % ; test_vecdb_oracle 0/108 ; spin_chain, x_sharp_p, libxpv4, preconditioning PASS. Commande : `gh workflow run reproduce.yml --repo bahira/xeno-photon`. Limite : timings d'un runner partagé - argmax, cos, chunks gardés et mémoire crête sont les colonnes stables.
- bahira/xeno, workflow `silicon.yml`, run 50373860521 : `xeno_repair` récupère exactement 4 trous × 256 candidats (4.29e9 combinaisons) - recherche MITM 1.235 ms, 1 hit, 1 vérification CRC, 1 SHA-256, sortie identique à l'original (`memcmp`) ; CRC faux (8^4) : NO SOLUTION, 0.003 ms ; SHA faux avec CRC juste : 2 préimages CRC trouvées, les 2 rejetées par SHA-256 (1.331 ms), rien d'écrit ; géométrie limite (trous [0,+1), [500,+8), [777,+3), [1022,+2), 1.02e6 combinaisons) : exact en 0.019 ms. Sous ASAN+UBSAN : 2.418 / 5.629 / 0.374 ms, 0 fuite. `pte_swap_demo` : vu hybride 64 pages adaptateur + 960 pages base exact octet par octet, hot-switch 5.82-7.06 µs/cycle (2 runs, 1000 cycles), fichier 0444 identique avant/après (0 octet de poids modifié), ALL PASS. Commande : `gh workflow run silicon.yml --repo bahira/xeno`. Limite : le hot-switch est un timing de runner partagé ; à 2^32 combinaisons un CRC32 a ~1 préimage par cible (~63 % de chance d'une seconde préimage) - d'où `--sha256` (FIPS 180-4 intégré) : sans lui un match CRC est un candidat, pas une reconstruction.
- bahira/xeno, workflow `silicon-upstream.yml`, run 50371242241 : les 4 démos CPU de `alesha-pro/weird-silicon` au commit pinné 063d4e4 rejouées sur notre CI - 01 bframe : 98 304 MBs, 0 coefficient résiduel, 33 frames (25 952 256 px) décodées en 85.9 ms ; 02 PTE MMU : SHA-256 du fichier de poids identique avant/après, hot-switch 2.0408 ms, 0 mismatch vs copie memcpy, 3 processus PSS 59 312 / 19 748 / 19 748 kB ; 04 lazarus-crc : wheel reconstruite, diff 0 octet ; 05 puppet : 450/450 P-frames à zéro résidu, 7.395 kbps P-only. Limite : le runner n'a ni NVDEC ni décodeur matériel (`backend=none`, `NVDEC ok=False`) - leur claim de bit-exactitude entre 7 décodeurs n'est PAS reproduite, seulement les statistiques de flux.

- bahira/xeno, workflow `integrity.yml`, run 50386917681 (commit aa28e31) : Top 10 must-haves inedits - 9 outils (ec, bundle, stream, seal, guard, split, cdc, gc, shuffle) builds -Werror, tests normaux + ASAN+UBSAN, gate golden XN27 gcc -O0/-O2/-O3 + clang -O2 et det driver ASAN, tous verts. Chiffres exacts, gates hostiles et verdicts : docs/TOP10-MUSTHAVES-2026-12-18.md.
- bahira/xeno, workflow `integrity.yml`, run 50400030796 (commit 7dc8780) : durcissement du decodeur nu (`xeno_decompress_auto`, tANS, BWT/LZP, image, lanes) - `tests/xeno_dec_hostile_test.c` vert en normal et sous ASAN+UBSAN (8 en-tetes forges, roundtrip bit-exact, sweep 122 troncatures + 108 corruptions d'un octet), golden XN27 inchanges, 9 outils verts. Le premier run du test (50399395603) a expose un vrai UB de decalage sur flux corrompu, corrige par 7dc8780. Runs CI 50400030865, XENO-SPEAR 50400030847 et silicon 50400030836 verts sur le meme commit.

- bahira/xeno, workflow `integrity.yml`, run 50415159615 (commit efaddf6) : Top 10 #2 - 13 outils verts (normaux + ASAN+UBSAN), 11 variantes d'injection d'echec d'allocation (0 crash, 0 fuite), gate golden XN27 et test hostile du decodeur. Multiproof 11 noeuds pour 3 indices, heal 42/84 K-subsets apres 2 shards corrompus, search exact multi-blocs, patch vdiff de 348 o pour 322 700 o de B (0.11 %), probe conservateur, mini `-std=c99 -pedantic` sans AVX2. Détail : docs/TOP10-MUSTHAVES-2-2026-12-19.md.

- bahira/xeno, nuit du 19/12 (Top 25 partiels, `docs/goal/PLAN.md`) : `integrity.yml` 50425111636 (gc scan parallèle) puis `ci.yml` 50425111526 ; `integrity.yml` 50425256167 (ancrage XLA1) puis `ci.yml` 50425256205 ; `integrity.yml` 50425436000 (probe IC + `--json`) puis `ci.yml` 50425435972 ; `integrity.yml` 50426580931 (crc32c + stream sketch après correction du build glibc) puis `ci.yml` 50426580977 / 50426487905. Le run integrity 50425672168 a échoué sur un vrai défaut de build (`clock_gettime` sans `_POSIX_C_SOURCE` sur glibc), corrigé par 3d6040f ; `ci.yml` du même commit était déjà vert - les deux workflows ne compilent pas les mêmes drapeaux.

- bahira/xeno, workflow `integrity.yml`, run 50438643601 (commit 55fc867) : fuzz différentiel semé (300 cas générés par `xeno_det_driver --fuzz 300`, gcc vs clang) identique au bit près, vecteurs XN27 réels (`tests/vectors`, 12 fichiers) re-diffés, table de ratios exacte, `xeno_stream append` (append 2x bit-exact, extraction à cheval, base corrompue refusée) et reprise d'encodage. Ce gate a trouvé deux vrais défauts : une négation UB dans la normalisation du range coder (`-(int32_t)low`, corrigée en `0u - low`, vecteurs golden inchangés) et une lecture d'octets non initialisés dans le générateur du fuzz lui-même (corrigée ; c'était la cause de la divergence gcc/clang observée à la seed 137).

- 2026-12-19 (local, un seul shard) : `xnt.py pack --shards 1 --verify` sur `mistralai/Mistral-Multimodal-Embed-1B` (famille Mistral sortie en décembre 2026, shard de 2.31 GiB, 418 tenseurs BF16+F32) : `2,483,290,508 → 1,805,266,633` octets (`72.70 %`), 418/418 tenseurs re-lus et SHA-256 OK. Le packer générique fonctionne sur une nouvelle famille sans modification ; le ratio est plus haut que Qwen4 (`66.32 %`) car les tenseurs non-BF16 (`F32`) sont stockés bruts et la distribution des tenseurs diffère. Publié sur le Hub par `publish-xnt.yml` (run 50483938803) : `ichibanm/Mistral-Multimodal-Embed-1B-XENO` (Apache-2.0, même taille d'octets que le pack local).

- bahira/xeno, workflow `integrity.yml`, run 50487011218 (commit a02a90c) : #85 - `xeno_vdiff merge` (diff3 sur les hashes de chunks, CDC déterministe donc l'égalité de chunks est exacte pour l'égalité de contenu) : merge propre des deux éditions disjointes (hash global honnête, re-vérifié par `hashlib`), changement unilatéral et identique des deux côtés, conflit réel détecté (rien d'écrit, `--prefer ours` résout), et le manifest mergé repasse bit-exact par diff/apply. #86 - extraction de bundle par mmap : entrée raw de 64 MB extraite sous un cap `RLIMIT_DATA` de 16 MiB (le payload n'est jamais matérialisé dans le heap, zéro copie), entrée XN27 de 50 MB (mode 4) extraite sous le même cap. Le gate a trouvé trois vrais défauts avant le vert : un use-after-free (`ent->mode` lu après `free(e)`) refusé par `-Werror`, des fuites LSan dans le chemin merge, et un workspace de décodage de `6N` alloué pour tous les modes - `xeno_decompress_auto` n'alloue plus que pour les modes qui l'utilisent (2/3/5), m1/m4 écrivent directement dans `out`. Runs rouges intermédiaires : 50486224913, 50486574542, 50486807485.

- bahira/xeno, workflow `attest.yml`, run 50534136636 (commit 6dc50f6) : #87 - manifeste déterministe des vecteurs golden (13 fichiers, 1431 octets LF, sha256 e6167ebe...), signé keyless par sigstore en CI avec l'OIDC GitHub (audience sigstore), vérifié dans le même run avec la policy consommateur (`ATTEST PASS`, identité `https://github.com/bahira/xeno/.github/workflows/attest.yml@refs/heads/main`, issuer `https://token.actions.githubusercontent.com`), bundle de 10558 octets committé dans `attestations/`. Re-vérifié en local sur le bundle réel : PASS avec la bonne identité, FAIL avec une identité SAN erronée ou un issuer erroné. `attestations/* -text` garde le manifeste byte-exact sous Windows (core.autocrlf le convertirait sinon).

- bahira/xeno, workflow `wasm.yml`, run 50535246157 (commit 7d76b7e) : #88 - `xeno_mini` compilé en wasm32-wasi par `zig cc` (zig 0.17.1 épinglé avec sha256 dans le workflow, il fournit clang + wasm-ld + wasi-libc), exécuté sous node 24 (WASI preview1, `tests/wasi_run.js`, cwd préouvert en `.`). Les 6 cas donnent des verdicts identiques au binaire natif : XSL1 valide et feuille corrompue, XNB1 valide et payload corrompu, XSP1 valide et part manquante (`MINI PASS`/`MINI FAIL` identiques, mêmes codes de sortie). Localement (Windows, zig 0.17.1 + node 24.13.0) : mêmes 6 PASS, module wasm de 1 082 930 octets.

- bahira/xeno, workflow `integrity.yml`, run 50533825569 (commit 6f22805) : #84 - vault AEAD (VLT1) vert en CI : round-trip bit-exact sur 3 chunks (2 109 497 octets), puis rejets exacts du chunk altéré, de la mauvaise KEK, de la liste de chunks réordonnée, de la clé wrappée corrompue et du manifeste shreddé, avec rien d'écrit à chaque échec.

## Verdicts

| Élément | Verdict |
|---|---|
| Vecteurs golden signés (sigstore) | TRUE : bundle keyless vérifié en CI et en local ; un bundle falsifié, une mauvaise identité ou un mauvais issuer sont rejetés |
| Top7-3Bit sans perte (parité, queue) | TRUE (data-dependent) |
| Top7-3Bit sur poids réels Qwen lm_head (76.74 %, parité) | TRUE (ratio de taille seulement) |
| Freivalds F(2^61-1) détecte 1 bit | TRUE (probabiliste) |
| Borne jointe < borne split de 0.088 b/w | TRUE |
| FOULEK-WAVE / 243 `memcmp == 0` | TRUE (ratios data-dependent) |
| OMEGA parité exacte vs dense | TRUE (mesuré) |
| `xeno_omega_complete.c` quick + full | TRUE (`ALL_PASS_BIT_EXACT`, erreurs identiques au log) |
| GEMV fusionné vs BF16 brut (4T) | Marginal (0.89x, 11 %) ; perd en 1T (1.63x) |
| Pruning ~99.2 % des pages H16 | TRUE sur ces données |
| Qwen2.5-0.5B fp32 CPU : 3.84 tok/s en décodage | TRUE (machine-dépendant) |
| llama.cpp Q4_K_M CPU : 6.97-8.95 tok/s (≥1.8x HF fp32) | TRUE (llama-bench, 4T, machine-dépendant) |
| Pruning spectral sur poids réels (R_SUB 16/32/64, ETA 1.01, tier macro OpenMP) | NON : 0.27x–0.85x, jamais > 1 (parité exacte) |
| XENO accélère l'inférence dense Qwen0.5B | NON (plafond 1.8 tok/s < 3.84 tok/s mesurés) |
| `608 866 tok/s` / `30x` Base-243 sur BitNet | NON reproduit / FALSE en général |
| Hooks XENO compilent contre llama.cpp actuel | TRUE (CI 50361264807) ; runtime UNVERIFIABLE sans T4 |
| XPv4/xp_uc2/tests reproduits en CI | TRUE (run 50366477355, détail : docs/goal/photon-reuse.md) |
| `xeno_repair` : récupération exacte 4 trous × 256 candidats (4.29e9), CRC32+SHA-256 | TRUE (CI 50373860521, 1.235 ms, `memcmp` complet ; 2 préimages CRC sur un cas, la fausse rejetée par SHA-256 ; cas négatifs NO SOLUTION) |
| `pte_swap_demo` : adaptateurs PTE sur fichier 0444 | TRUE (CI, 0 octet de poids modifié, hot-switch 5.82-7.06 µs/cycle) |
| Démos CPU weird-silicon rejouées (01/02/04/05) | TRUE pour les statistiques de flux (CI 50371242241) ; bit-exactitude inter-décodeurs UNVERIFIABLE (pas de NVDEC en CI) |
| ASAN rc=0 | UNVERIFIABLE en local (CI) |
| T4 CUDA, autres blocs XENO | UNVERIFIABLE (source absent / matériel absent) |
| `crc32c` SSE4.2 == table | TRUE (exhaustif : 256 octets × 256 CRC initiaux, longueurs 0..64 × offsets × chaque point de coupure ; CI 50426580931) |
| Sketch bottom-k : zéro faux négatif | TRUE par construction (preuve dans `core/bottomk.h`, sketches paddés aux frontières) ; 60 sous-chaînes aléatoires + marqueurs à cheval sur blocs : même premier match filtré/non filtré (CI) |
| `search --sketch` filtre réellement | TRUE : aiguille absente -> 4/4 blocs sautés, 0 décodé (CI) |
| Intervalle de confiance du probe | TRUE comme indicateur d'hétérogénéité : fichier mixte -> WIDE, homogène -> étroit ; ce n'est pas une borne garantie |
| Spec XN27 conforme au code | Partiellement vérifiée : relue contre `core/xeno_core.h` ; aucune implémentation tierce ne l'a encore rejouée (le harnais de conformité est TOP10 #3 item 8) |
| Merge 3-voies `xeno_vdiff merge` | TRUE (CI 50487011218) : exact sur l'égalité de contenu (CDC déterministe), conflits détectés avec plages d'octets, manifest XCM1 au hash global honnête, round-trip diff/apply |
| Extraction de bundle à heap borné | TRUE pour les entrées raw et les modes 1/4 : 64 MB (raw) et 50 MB (XN27 mode 4) extraits sous un cap de 16 MiB (CI 50487011218) ; les modes 2/3/5 gardent leur workspace de 6N par design |
