# Inventaire des dépôts `bahira/*` : ce qui existe, ce qui a été utilisé, ce qui manque

Question posée : « dans mes repos GitHub (surtout xeno, omega-inference, xeno-llamacpp),
y a-t-il quelque chose d'utile qu'on n'a pas utilisé ? »

Méthode : `gh repo list bahira` (258 dépôts), lecture des README et des arbres au HEAD
distant (`git ls-tree origin/HEAD`, `gh api .../git/trees/HEAD?recursive=1`), puis
recoupement avec les clones locaux. Les clones locaux de `xeno-2765` (54 commits de
retard), `omega-inference` (103), `xeno-gpu` (1), `xeno-llamacpp` (2), `xeno-selfspec` (1)
et `xpv4-d128` (1) n'étaient **pas** à jour : tout ce qui suit a été relu sur `origin/HEAD`,
pas sur la copie locale.

## Les trois trouvailles qui comptent

### 1. `bahira/xeno` : le LM-head exact CUDA existe déjà, et il gagne (17.8x)

Notre mesure du LM-head XPv4 sur T4 était **0.245x du dense** (8.76 ms vs 2.15 ms) :
le branch-and-bound élimine 98.4 % du travail mais 2374 lancements de kernel le tuent.
Le dépôt contient depuis le 16/12 un kernel **fusionné** qui fait exactement ce travail
en un seul lancement par page : `core/cuda/xeno_vocab_horizon.cu`.

Chiffres T4 consignés par l'auteur, source `docs/data/t4_repro_2026-12-16.json`
(commit `375c553`, Tesla T4 sm_75, CUDA 13.0) :

| kernel | mesure T4 | vitesse |
|---|---|---:|
| VocabHorizon fusionné, V=151936, D=896, 2374 pages de 64 | 0.126 ms, 99.79 % élagué (5/2374 pages ouvertes), argmax exact (Match=TRUE) | **50.17x** vs `vh_bf` (6.339 ms), **~17.8x** vs cuBLAS (2.244 ms) |
| VocabHorizon 2 passes | - | **85.01x** vs `vh_bf` |
| Hölder KV fusionné, 524288 tokens | 0.080 ms, 97.50 % élagué, recall 100 % | **19.60x** vs bruteforce (1.573 ms) |
| WAVE 3D, 512^3 voxels, 12 pas | 1.48 ms, 98.61 % de tuiles élaguées, 0 diff | **61.86x**, VRAM 1536 -> 24.3 MiB |
| Top7 GEMV 3-bit, 4096x8192 | 0.209 ms, 222.58 GB/s utiles (320.97 GB/s équivalent BF16) | **3.13x** vs BF16 brut, max\|dy\| 2.615e-05 |

C'est la réponse directe au problème qu'on n'avait pas résolu : le même dépôt, sur le même
GPU, avec une méthode 70x meilleure que notre mesure. Le build est un `Makefile` nvcc
autonome (`nvcc -O3 -arch=sm_75`), **sans llama.cpp** : une T4 le construit et l'exécute en
quelques minutes, contrairement au run #61 qui prend 78 minutes de build.

À noter : le Top7 GEMV annonce 320.97 GB/s là où notre décodage Top7 GPU mesurait
76.75 GB/s. Ce ne sont pas les mêmes noyaux (décodage pur chez nous, décodage + GEMV
fusionné ici), donc les deux peuvent être vrais ; aucune des deux mesures n'a été refaite
sur l'autre.

### 2. Notre conclusion « `xeno_xpv4_cuda.cu` n'existe plus » était fausse

Elle venait d'un clone local vieux de 54 commits. Le fichier existe à `origin/HEAD`
(`integrations/llama.cpp/xeno_xpv4_cuda.cu`, 241 lignes, ré-ajouté en `55fb347`), et il
existait déjà dans le clone `e816a2b` du run #2 - c'est pour ça que le patch CUDA a pu
s'appliquer avant de segfaulter. Le segfault est donc **réparable** : le code qui a planté
est toujours dans le dépôt, en version plus récente.

Le notebook canonique `papers/notebooks/XENO_T4_61_LLAMACPP_XNT.ipynb` (amont) contient
déjà le correctif d'import `REPO + "/xeno_py"` dans les cellules 6 et 8, mais **toujours**
la mauvaise signature de hook (`h(mod, args, kwargs, out)`) que nous avons corrigée.
Nos correctifs se recoupent partiellement avec ceux de l'amont, sans les couvrir.

### 3. `omega-inference` : le notebook T4 complet n'a jamais tourné

`notebooks/colab_t4_full.ipynb` exécute toute la suite sur T4 : tests unitaires, les cinq
APIs, les kernels C sur des têtes entraînées, Qwen2.5-0.5B réel avec les bornes de pages,
le k-d tree, le skip d'experts bornés, l'échantillonnage exact sur disque, et une section
GPU. Notre `xeno_ecosystem_t4` n'en exécute que la partie certificats. La version locale
est en retard de 103 commits (v0.3.3 publiée, DOI Zenodo `25283593`).

## Par dépôt

### `bahira/xeno` (ex-`xeno-2765`) - 54 commits de retard en local

Utilisé : `xeno_py` (codec, `xeno_inf`, `exact_kv`), `core/xeno_xpv4_dll.c`, les notebooks
#61, le sidecar `.xnt`.

Pas encore utilisé :

- `core/cuda/xeno_vocab_horizon.cu` et `_2stage.cu` - voir ci-dessus. Le plus gros gain.
- `core/cuda/xeno_holder_kv.cu` - Hölder KV 19.60x sur T4 ; notre KV exact n'a jamais eu
  de run valide, celui-ci en a un.
- `core/cuda/xeno_wave3d.cu`, `xeno_top7_3bit_v2.cu`, `xeno_qwen_top15.cu`,
  `xeno_dp4a_exact.cu`, `xeno_xpv4_dp4a.cu` - mêmes conditions, jamais mesurés par nous.
- `xeno_py/xeno_py/clustered_kv_pages.py` - super-pages KV post-RoPE en k-means angulaire
  (issue #69) : exactement la piste de compression du KV sur contexte long.
- `real-kv-validation/bench_real_kv_bridge.py` + résultats - une vraie mesure de pont KV.
- `examples/showcase/` (RAG privé, coffre de checkpoint, MoE RAM fixe + pont KV).
- `tools/xlc.py` - le compilateur XL en une commande (`xlc.py` -> C99 + ctypes).
- `xenocodec` v1.0.1 (roues Python 3.13 pour Colab) et le pont safetensors sans dépendance :
  notre sidecar ne compresse que les charges BF16/F16, ce pont permet d'attaquer les
  safetensors directement.

### `bahira/omega-inference` - 103 commits de retard en local

Utilisé : `AffineModel`, `acquire`, `expert_argmax` dans `xeno_ecosystem_t4`.

Pas utilisé : `notebooks/colab_t4_full.ipynb` (voir ci-dessus), `certified_topk` /
`certified_topk_dyadic` (tête OCH1), l'échantillonneur exact (`envelope_sample`,
`EnvelopeSampler`), les kernels XL (`xeno-lang`), `freivalds_verify.py`, et les 25 assertions
du manifeste de reproductibilité. La tête certifiée égale l'argmax dense en 22.4 ms/token
contre 24.7 ms pour la tête float - c'est le seul chemin « exact » qui ne perd pas.

### `bahira/xeno-llamacpp`

Utilisé : `xeno_gguf.py` (corrigé ici : ZeroDivisionError sur un GGUF sans BF16).

Pas utilisé :

- `xeno_q6q8.h` + `test_xeno_types.c` - formats **Q6/Q8** avec dot AVX2. C'est la pièce qui
  manque à notre sidecar : il ne compresse que BF16/F16, donc un GGUF quantifié tombe à
  ~100 %. Q6/Q8, c'est exactement ce que llama.cpp produit.
- `xeno_sidecar.c` - le conteneur XENOSC1 (round-trip bit-exact, payload corrompu rejeté).
- `ppl_xeno_q6q8.c/.py` - la perplexité Q6/Q8, jamais exécutée.

### `bahira/xpv4-cuda-d128`

Le port CUDA des kernels XPv4 D=128 n'a jamais été compilé ni exécuté (pas de GPU chez
l'auteur). Son `hostsim.c` valide l'algorithme sur l'hôte (argmax identique au bruteforce,
88/4096 pages, 759/65536 chunks, 0 violation de borne). Première compilation réelle sur T4
le 17/12 : **elle échoue** (`__device__` `f2key`/`key2f` appelées depuis le `main` hôte) -
détail et correctif attendu dans `t4-unused-assets.md`.

### `bahira/xeno-gpu`

Les kernels CUDA extraits du notebook Codex v3.0 n'ont jamais été compilés ni exécutés.
Seul le miroir CPU (72.46 %, memcmp=OK) et le décodeur JS ont été vérifiés. Même situation :
vérifiables sur T4 maintenant.

### `bahira/xeno-selfspec`

`xeno_system.c` ré-exécuté localement (README : T0 68.8 %, T1/T2 100 % d'accord), et le
spéculatif est 0.48-0.49x sur CPU. Le notebook spéculatif T4 (`xeno_t4_tokens_per_second`)
n'a pas encore de run.

### `bahira/xeno-papers`

`XENO_T4_RERUN_2026-12-04.md` et `notebooks/XENOCLEAN_T4_2026-12-04.ipynb` (304 KB) :
jamais ouverts ici. Ce sont des résultats T4 antérieurs qui pourraient recouper ou
contredire nos mesures.

### `jacksonjp0311-gif/cortex-artificial-cognition` (question : quelque chose à réutiliser ?)

Laboratoire d'interprétabilité / édition de poids (SAE, circuits causaux, K-FAC,
cartridges `.ctx`, téléportation de poids, continual learning) sur Qwen2.5-0.5B/1.5B et
Qwen4-35B-A3B. MIT, Python pur + numpy (`torch` optionnel), clone `d5c3c5a`.

- **Seul outil réellement réutilisable : `cortex_lab/gguf_xray.py`** (CLI `cortex xray`).
  Testé ici sur `qwen2.5-0.5b-instruct-q4_k_m.gguf` : architecture `qwen2`, 291 tenseurs,
  630.2M params, 0.4521 GiB, **6.1628 bpw effectif**, breakdown Q5_0 61.57 % (133
  tenseurs) / Q8_0 21.82 % / Q6_K 8.3 % / Q4_K 8.3 % / F32 0.01 % - sans charger le
  modèle en RAM. Lit un GGUF local, multi-shard ou distant par **HTTP Range**
  (zéro téléchargement), déquantise bit-exactement F32/F16/BF16, Q4_0-Q8_1, Q2_K-Q6_K et
  MXFP4 (pas les IQ2), mappe GGUF <-> noms HF, diff GGUF vs GGUF et safetensors vs GGUF,
  et fait du logit-lens depuis le vocabulaire embarqué du GGUF.
- **Rien pour le tok/s** : pas de kernels, pas de CUDA, pas d'accélération de cache KV -
  c'est de l'analyse de poids hors inférence.
- Les claims ambitieux (téléportation 7.61B, lois analytiques, cartridges) ne sont pas
  repris dans nos docs sans reproduction : ils demandent des runs lourds invérifiables ici.

**Re-check 18/12 (v67, commit `6062f95`)** : le repo est passé de `d5c3c5a` (v62) à
`6062f95` (v67). `cortex_lab/gguf_xray.py` est inchangé ; ses 5 tests unitaires rejoués
dans notre CI (`cortex-upstream.yml`, run 50375540105, numpy seul, sans torch) : 5 OK
(0.018-0.031 s sur 2 runs). Les 6 modules apparus en v63-v67 (`ncpu_coprocessor`, `symbiote_bus`,
`symbiote_cotrain`, `cortex_organ_dyck`, `cortex_organs_bbh_suite`, `wild_sensory_socket`)
+ 15 scripts/Qwen4 sont des expériences PyTorch/organismes, sans levier tok/s. Leurs tests
CPU passent dans le même run (`test_ncpu_coprocessor` 4 ok + 1 skip PyTorch,
`test_symbiote_bus` 4 ok, `test_symbiote_cotrain` 4 passed) ; piège : ce dernier est en
style pytest (fonctions nues), `unittest discover` en découvre 0. Rien de plus à
récupérer pour XENO que `gguf_xray.py` (déjà utilisé par `benchmarks/gguf_to_hf.py`).

### `bahira/SpearVM` (question : accélérer le décodage en tok/s ?)
Runtime numérique **CPU** (AVX2/FMA, AVX-512 quand présent) : matmul tiled, GELU/tanh
vectorisés, une couche feed-forward fusionnée, une boucle d'entraînement MLP + Adam, un JIT
x64. Il n'a **aucune primitive de décodage LLM** : pas de GEMV, de softmax, de RoPE,
d'attention ni d'argmax dans son API. Et son propre README dit où il perd : encodeur
transformer 45.9 ms contre 36.4 ms pour PyTorch, matmul 512² 1.8 ms contre 1.3 ms pour
OpenBLAS. Sur une T4 il ne tourne pas (CPU only), donc il ne peut pas bouger les tok/s de
décodage GPU. Verdict : aucun levier pour le décodage, ni GPU ni même CPU (il lui manque
les primitives).

**Re-check 18/12** (CHANGELOG lu en entier et mesuré ici ; **correction** : le premier check disait "aucun nouveau commit", c'était un remote-tracking local périmé - `git ls-remote` montre `master` à `c3c0279`, voir le second re-check plus bas) :
le CHANGELOG détaille des idées adaptables - `PackedNT` (poids pré-packés une fois, comme des poids de
décodage qui ne changent jamais), fusion épilogue biais+GELU exacte dans `matmul_nt_gelu`, et un runtime
de graphe avec passe de fusion `matmul_nt -> gelu` seulement si un seul consommateur (exactement le
concept de notre levier n°1 : moins de lancements à B=1). AVX-512 documenté : GEMM f32 ~146 GFLOPS vs ~85
AVX2, f64 97 vs 41, `matmul_nt_gelu` f32 42.9 vs 178.6 ms AVX2 (4.2x) sur 1024x768x3072. Mesuré ici en
AVX2 seulement, après reconstruction de la DLL (celle du Makefile dépend de `libgomp` MinGW et ne se
charge pas dans Python ; recompilée sans `-fopenmp`, l'import passe) : à M=1024 la fusion **perd**
(1139.46 vs 699.27 ms = 0.61x) et PackedNT davantage (2550.07 ms, 0.45x, identique au fusionné à 0.0) ;
à M=1 (forme décodage) elle gagne **18.05x** (18.35 vs 331.13 ms) parce que le chemin séparé a un passage
pathologique à M=1 - ce n'est pas une preuve de vitesse T4. Les gains du CHANGELOG sont AVX-512 et ne se
reproduisent pas en AVX2. Son propre benchmark d'encodeur le dit aussi : 0.56-0.89x de PyTorch, GEMM
20-25 % plus lent que MKL/oneDNN, seul le batch gagne (1024 : 2.8M vs 2.3M échantillons/s). Et son
CHANGELOG confirme notre verdict sur les fast slots : les slots approximés sont 5-50x moins précis et ne
remplacent aucun noyau. Pour les tok/s on adapte les *idées* (pré-packing, fusion épilogue, passe de
fusion), pas le code.

**Second re-check 18/12 (`c3c0279`, l'utilisateur avait raison)** : `master` a avancé de `6a5f573` à
`c3c0279` (+ des branches `audit/*`, `feat/mini-gpt`) : 102 fichiers, +13 124 lignes. Le repo est devenu
un vrai moteur de décodage LLM CPU : MiniGPT avec cache KV, GQA/MQA, RoPE fenêtré, attention linéaire,
cache latent MLA, hiérarchie PHOTON, kernel d'attention C fusionné, heap top-k, génération batchée +
top-k/top-p, tokenizer ByteBPE, recette d'entraînement, checkpoints mmap CRC32, décodeurs GGUF
(Q5_0, Q2_K/Q3_K/Q5_K/IQ4_NL/MXFP4...), interop `.xnt` avec le conteneur xeno, KV int8 (`kv8`) avec
borne de score exacte et argmax certifié, `shortlist` (argmax exact sur shortlist int8 + rescore fp32
avec K adaptatif certifié), certificats de support/CDF, acquisition adaptative, stats, audit spectral.
Le verdict "aucune primitive de décodage" est donc **périmé**.

Gains mesurés dans son README (CI-vérifiés) : kernel d'attention C fusionné - decode en cache
**12.94x** à T_all=256 (0.02 vs 0.26 ms), 6.59x à B=4 T=128 ; cache KV + fenêtre glissante - decode
**1.10x / 1.26x / 1.69x / 2.86x** à ctx 32/64/128/256 (bit-exact vs recompute) ; cache RoPE fenêtré
**6.55x** à ctx 256 (2.90x vs le cache à positions apprises) ; attention linéaire **1432x** avec le
scan C fusionné (1.14 ms) et 25.53x vs numpy à T=2048 ; KV int8 3.56x plus petit, argmax certifié
75 % (0 désaccord). Pertes documentées : spec decoding **0.16-0.57x** (même conclusion que nos runs),
MLA latent sans gain net, PHOTON complet plus lent en forward, GEMV bf16 0.53-0.96x numpy BLAS.
Modèle réel : sidecar Qwen2.5-0.5B q4_k_m ratio 1.0001, texte identique re-généré par llama.cpp,
28.61 vs 29.13 tok/s.

Vérifié ici (AVX2, 2 cœurs) après reconstruction de la DLL native depuis les nouvelles sources
(MinGW, sans `-fopenmp` car `libgomp` ne se charge pas dans Python) : **45 nouveaux tests passent**
(26 sur spec_decode/shortlist/kv8/gqa/support_cert + 19 sur transformer, 75 s). Toujours CPU-only,
donc pas un levier direct pour les tok/s T4 - mais maintenant un vrai moteur de référence dont les
idées sont portables : attention fusionnée, fenêtre glissante avec cache RoPE, KV int8 avec borne
exacte et argmax certifié avec fallback (exactement notre décision "vérificateur uniquement" pour
VocabHorizon), shortlist à K adaptatif.

### Déjà mesurés ailleurs, pas par nous

`xeno-unified4k` (routeur par tuile, ratios reproduits en WSL par l'auteur, Top7/v7 jamais
exercés), `xenocc` (pipeline complet, 75.14 % de taille, 2.64x vs `gcc -O3` mais 0.31x du
AVX2 manuel), `xeno-exact-numerics` (huit prototypes, un vrai bug FMA trouvé), `xeno-gpu`,
`xeno-bench`, `xeno-cli`, `xeno-audit-cli`, `xeno-jepa`, `xpv4-kv-router` (référence CPU,
cos 0.9999 sur needle), `xpv4-d128` et ses variantes D=128.

## Priorités proposées

1. **VocabHorizon fusionné sur T4** (`core/cuda/Makefile`) : quelques minutes de build,
   ~18x vs cuBLAS à reproduire. C'est le seul résultat qui transforme une mesure négative
   en mesure positive.
2. **Compiler `xpv4-cuda-d128` et `xeno-gpu/cuda` sur la même T4** : du code jamais
   exécuté, avec un oracle hôte déjà validé.
3. **Puller `bahira/xeno` et `omega-inference`** avant toute nouvelle mesure (le retard
   local a déjà produit une conclusion fausse), puis exécuter `colab_t4_full.ipynb`.
4. Hölder KV sur T4 : c'est la gate KV qui n'a jamais été verte chez nous.
5. Q6/Q8 du sidecar : la seule pièce qui manque à la compression des GGUF quantifiés.

## Vérifications lancées depuis cet inventaire

- `xeno-llamacpp` (clone mis à jour `2c4cb31`) : `test_xeno_types.exe` et `xeno_sidecar.exe`
  reproduisent **ligne pour ligne** `docs/VERIFIED.md` (exit 0, `ALL CHECKS PASS`, round-trip
  bit-exact + payload corrompu rejeté). `ppl_xeno_q6q8.c` compile et tourne sur un tenseur
  synthétique de 32 floats (q8 cos 0.999979, q6 cos 0.999717) ; sa version Python et
  `xeno_llamacpp.py` demandent un GGUF local, donc CANNOT RUN HERE. Le kernel AVX2 Q6 n'est
  pas dans les sources publiées (note de conception seulement).
- `omega-inference` (clone mis à jour `341c052`) : **23/23 tests unitaires passent** (exit 0,
  numpy 2.2.6 présent), le manifeste de reproductibilité re-vérifie **25/25** affirmations,
  les kernels C sur têtes entraînées donnent **0 désaccord** d'argmax avec 97-99 % d'évaluations
  en moins, et les expériences d'oracle **0 désaccord**. Ce qui reste hors de portée ici :
  les cellules Qwen2.5-0.5B (téléchargement) et la section GPU du notebook T4 complet - la
  T4 ne change que les temps, pas la justesse. Un écart noté : le gain de vitesse des kernels C
  sur cette machine est < 1x (le CPU 2 cœurs), et l'appel documenté `... . 128` ne trouve pas
  les données à la racine du dépôt (il faut `benchmarks/data`).
- `xeno` (`core/cuda` côté CPU, clone mis à jour `73c5206`) : le binaire committé
  `bin/bench_vocab_horizon.exe` passe ses 4 contrôles et ses bancs (0 miss partout), mais il
  est **périmé** (130 commits). Reconstruit depuis HEAD avec la ligne gcc documentée :
  `[1A] Bound admissibility ... -> FAIL` de façon déterministe
  (`blk_ball=21554 blk_box=17219 pg_ball=184 pg_box=470`, identique avec `-march=native`,
  `-mavx2 -mno-fma` et `-O2 -mavx2`, aucun FMA dans les deux binaires), tandis que
  `[1B]`-`[1D]` gardent 0 miss. **Bisecté** : premier commit fautif `02c5864` (clustering des
  lignes par axe principal). Il permute les lignes du vocabulaire (`idx.orig_id[r]`) et fait
  sortir `xeno_vh_dense_logits` en ordre original, mais `[1A]` continuait à comparer les
  bornes (ordre interne) à `logits[r]` par index brut. **La borne n'est pas fausse, la
  vérification l'était** : en comparant `logits[idx.orig_id[r]]`, `[1A]` passe avec tout à
  zéro et la suite entière passe - corrigé et vérifié ici (4 occurrences, 2 pages + 2 blocs).
  Les temps CPU varient de 5-8x entre deux runs du même binaire : aucun speedup n'est citable.
  `tests/test_vocab_horizon.py` : 12 passés (DLL committée et DLL reconstruite) - il compare
  aux logits denses, pas l'admissibilité de la borne, donc il passe dans les deux cas.
  `tests/test_clustered_post_rope_kv.py` : 1 passé (numpy seul).
- `xeno-papers` (anciens résultats T4) : comparé aux mesures récentes - contradictions
  consignées dans `t4-contradictions.md` (Top7 222.2 vs 76.75 GB/s, lm_head 1.11x vs 0.66x,
  cuBLAS 1.26x vs 0.54x/0.66x/0.48x, Top7 CPU 15.34 vs 1.09-1.84 GB/s), aucune tranchée.
  Les mesures XPv4 LM-head, `decode_rows` et `.xnt` n'ont aucun équivalent ancien.
- `notebooks/xeno_t4_unused_assets.ipynb` créé : une seule exécution T4 qui construit et
  exécute `core/cuda` de `bahira/xeno`, le port CUDA de `xpv4-cuda-d128` (jamais compilé),
  et les kernels de `xeno-gpu`, avec un manifeste JSON et un verdict PASS/FAIL par cible.
  Il recoupe `XENO_T4_REPRODUCIBILITY.ipynb` de l'amont (qui couvre déjà `core/cuda` seul).

## Ce qui n'est pas établi

- Les chiffres T4 du dépôt `xeno` sont ceux de l'auteur, pas une reproduction : ils sont
  plausibles (T4, sm_75, argmax exact affiché) mais pas re-mesurés ici.
- Le parallèle entre 320.97 GB/s (Top7 GEMV) et 76.75 GB/s (notre décodage Top7) n'est
  pas tranché : ce ne sont probablement pas les mêmes noyaux.
