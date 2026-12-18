# xeno-photon : ce qui est réutilisable dans xeno-u

Source : `https://github.com/bahira/xeno-photon`, cloné dans
`C:\Users\Yuri\AppData\Local\Temp\opencode\xeno-photon` (rien n'a été poussé ni modifié).
Machine : i7-7660U, 2 cœurs / 4 threads, MinGW gcc 15.2, AVX2/FMA, OpenMP.

## Ce qu'est xeno-photon

Reversing de Fujitsu PHOTON : une hiérarchie BVH INT8 à 3 niveaux avec borne double
`min(UB_box, UB_ball)` (AABB intervalle signé + boule), SuperPages résidentes L3,
argmax L0 exact, Tier-0 INT8 ou INT4 sous-octet. Le cœur portable est en C dans `code/` :
`xp_v4_portable.c` (68 KB), `xp_uc2_vecdb_portable.c` (22 KB), `xp_v3_portable.c` (30 KB),
plus `libxpv4.c/h` (API C), `x_sharp_p.c` (fonction de partition #P exacte) et
`xpv4_torch.py`.

## Vérifié ici (runs réels, pas les chiffres du papier)

Compilation MinGW : `xp_v4_portable.c` avec `-lpsapi`, `xp_uc2_vecdb_portable.c` sans.
Les deux binaires tournent, code de sortie 0.

- `xp_v4.exe` (attention exacte, T=256K) : en cas adversarial diffus 1.0x, en cas à plusieurs
  aiguilles 36.9x vs vanilla (argmax exact à chaque fois, `cos` 0.99997-0.99999), pic
  mémoire 891.8 MiB.
- `xp_uc2.exe` (moteur de recherche vectorielle exact, N=1M, D=64) : index 77.75 MiB contre
  256 MiB en FP32 (3.29x), construit en 17.5 s ; Top-1 3.696 ms min contre 41.4 ms en force
  brute (11.2x, 100 % recall), Top-10 47x, Top-50 9.8x, Recall@50 = 100 %.

Ces chiffres sont ceux de cette machine à 2 cœurs, pas ceux du README (mesurés sur 8 cœurs
Haswell) : les valeurs de latence ne sont pas comparables, l'exactitude (argmax, recall) l'est.

## Carte de réutilisation

| Pièce de xeno-photon | Où elle se réutilise dans xeno-u | Intérêt |
|---|---|---|
| `xp_uc2_vecdb_portable.c` : moteur vectoriel exact top-k avec index INT8 | `docs/goal/infinite-vocab.md` : xeno-u fait l'argmax exact sur données virtuelles avec 504x moins de mémoire, photon fait le **top-k** exact avec un index INT8 3.29x plus petit que FP32 | Complémentaires : xeno = argmax seul, index minuscule ; photon = top-k, INT8 quantifié. Un `top-k` dans le chemin lm_head de xeno-u serait la combinaison naturelle |
| `libxpv4.c/h` : API C `xpv4_init/xpv4_query` | interface de routage KV / attention de `xeno_xpv4.h` (clone xeno-2765) | Un wrapper propre à réutiliser plutôt qu'en réécrire un |
| `x_sharp_p.c` : fonction de partition exacte (#P, énumération Gray-code) | `docs/goal/horizon.md` (comptage exact) | Algorithme exact indépendant, réutilisable tel quel |
| `xpv4_torch.py` + `test_libxpv4.py` | banc de vérification numérique (référence PyTorch vs C) | Utile comme oracle de test |
| `dashboard/` (index.html + server.py) | démo visuelle pour le README de xeno-u | Petite UI HTML réutilisable |
| `code/PRECONDITIONNEMENT-XPV4.md` | prétraitement de l'index spectral | Document de méthode |

## Ce que je n'ai pas combiné (et pourquoi)

- Porter le vecdb INT8 sur les poids Qwen : c'est faisable, mais ça demande de rejouer tout
  le chemin BVH sur un tenseur de lm_head et de revalider l'argmax contre la force brute -
  un vrai chantier, pas un quick win ; le gain par rapport à l'index spectral-32D existant
  (34 MB pour 17.18 GB) n'est pas démontré d'avance.
- Fusionner `x_sharp_p.c` dans un build xeno-u : le code est autonome et déjà compilable,
  mais aucun cas d'usage de xeno-u ne demande une fonction de partition aujourd'hui.
- Les deux chiffres du README de photon (0.555 ms, 31.93x) ne sont pas reproductibles ici
  (8 cœurs Haswell dans le papier).

## Reproduction en CI GitHub (18/12, la seule qui fait foi désormais)

Décision : plus aucun run lourd en local (machine low-end) - tout passe par
`.github/workflows/reproduce.yml` dans `bahira/xeno-photon`, qui compile et exécute tous les
programmes portables et tests sur un runner `ubuntu-latest` propre (sans GPU), assert
l'oracle et la borne, et publie les logs bruts en artefact `reproduce-logs`.

Run `50366477355` (4 threads) :
- `xp_v3` : 0/20000 violations ; **10.6x -> 31.8x -> 99.6x -> 313.3x -> 329.7x** (16K -> 1M),
  arg exact partout, cos 0.99997-0.99999 ; 256K diffus tout ouvert (cos 1.0000), force 6.0 : 16.3x.
- `xp_v4` : **15.8x -> 40.8x -> 112.6x -> 341.1x -> 371.1x**, cas aiguille forte **408.6x** ;
  batch **14 977.8 q/s (B=8)** et **17 997.1 q/s (B=16)**, hits 8/8 et 16/16, index 146.2 MiB
  contre 512 MiB FP32 ; **VmHWM 889.9 MiB** (le log 8 cœurs de l'auteur : 889.7) ;
  PHOTON RecG perd l'aiguille (cos 0.1848) là où XPv4 exact tient 0.99999.
- `xp_uc2` : Recall@1/10/50 = 100 %, Top-1 **831x** (49 983 QPS), Top-10 287.7x, Top-50 29.3x.
- `test_vecdb_oracle` 0/108, `test_spin_chain` PASS, `x_sharp_p` fenêtre = complet à 9.9e-14,
  `test_libxpv4` PASS, `test_preconditioning` INT8 0.009-0.039 vs 0.089-0.111 brut.
- Run suivant (`50367808348`, après fix du chemin superspear) : tout vert de bout en bout -
  le crosscheck superspear passe aussi (parité JS/WASM 0.0e+0) et **`test_vecdb_oracle` sous
  ASAN+UBSAN** passe (`halt_on_error`, `OMP_NUM_THREADS=1`), reproduisant leur « ASan/UBSan
  propres » - le dernier claim de `VALIDATION-EXPERIMENTALE.md`.
- Non reproductibles : `test_dream/lorenz/sel` (`/tmp/xpv4_core.h` absent du repo).

Les chiffres CI dépassent ceux de leur log 8 cœurs à 1M (329.7x vs 270.2x en v3, 371.1x vs
283.5x en v4) et concordent là où c'est comparable directement (mémoire crête). Les sections
locales ci-dessous restent comme historique ; la CI est la référence.

## Reproduction complète du 18/12 (runs réels sur cette machine, 2 threads)

Même machine, `OMP_NUM_THREADS=2`, binaires MinGW compilés depuis `code/`.

**`xp_v3_portable.c`** (attention exacte, sweep complet) :
- borne : **0/20000 violations** (UB >= vrai max, l'invariant exact tient) ;
- scaling INT8 : **2.8x (16K) -> 6.7x (64K) -> 22.7x (256K) -> 83.6x (512K) -> 105.8x (1M)**,
  argmax exact à chaque T, cos 0.99997-0.99999, 1 chunk gardé sur 1024-65536 ; INT4 3.4x -> 108.5x,
  cos 0.98976-0.99640 ;
- 256K adversarial sans aiguille : 16384/16384 chunks ouverts, cos 1.0000 - tout ouvrir est
  le comportement correct quand rien ne borne ;
- 256K force moyenne 6.0 : 11.7x, argmax exact, 688/16384 chunks.

Le motif du dépôt est reproduit (multiplicateur croissant avec T, argmax exact, 0 violation) ;
les multiplicateurs sont plus bas que leur 40.8x -> 270.2x car 2 cœurs partagés au lieu de 8.

**`test_vecdb_oracle.c`** : compilé avec `libxpv4.c`, `SUMMARY: 0/108 failed` -
exactement ce que `VALIDATION-EXPERIMENTALE.md` annonce (N=256..8192, top-k 1/10/50, 3 graines).

**`test_preconditioning.py`** (DLL `libxpv4.dll` buildée en shared, ctypes) :
- INT8 erreur relative : brute 0.089-0.111 -> préconditionnée **0.009-0.039** (~10x mieux) ;
- INT4 : brute 0.96-1.31 -> **0.19-0.34** ;
- caveat du test lui-même : `chunks=32/32` (tous ouverts, aucun élagage) et
  « no improvement guarantee » - le préconditionnement aide l'erreur de quantification,
  pas encore le pruning.

**Autres tests du repo, un par un** :
- `test_spin_chain.c` : **PASS** (fenêtre vs force brute ; masses retenues 0.86-0.999 selon tau,
  écart |logZ_fenêtre - logZ| toujours du même ordre que la masse omise - cohérent).
- `x_sharp_p.c` : fonction de partition exacte #P, M=24 qubits (16.7M états) ; fenêtre beta=4
  donne F=-62.1781597153 identique au complet à 9.2e-14, survivoirs 0.0009 % du domaine.
- `test_libxpv4.py` (contre `libxpv4.dll` buildée ici) : **PASS** - argmax C = force brute
  (1234), batch B=4 cohérent.
- `test_superspear_crosscheck.cjs` (node, checkout superspear local) : **PASS** - parité
  JS/WASM 0.0e+0 ; l'erreur d'approximation des variantes fast (sigmoid 4.3e-2, silu 1.6e-1)
  est rapportée, pas assertée.
- `experiment_attention.py` (ctypes sur la DLL) : tourne - table par tête/couche : int8
  ~1e-2 d'erreur relative (cos 0.9995+), int4 0.2-0.5 (cos 0.89-0.98) ; 256/256 chunks ouverts
  sur ces petites tailles.
- `experiment_qwen_colab.py`, `experiment_qwen_diagnostic.py` : non exécutables ici (Colab GPU).
- `test_dream.c`, `test_lorenz.c`, `test_sel.c` : **non reproductibles** - ils incluent
  `/tmp/xpv4_core.h` et appellent `xpv4_build_64/core/free_64/prep_query/ub_dual/read_batch`,
  qui ne sont ni dans le repo ni dans `libxpv4.c/.h` (leur README l'avoue : sources core
  absentes).

**`xp_v4_portable.c`** (sweep complet, ~15 min sur 2 cœurs) :
- scaling INT8 : **2.4x (16K) -> 16.4x (64K) -> 42.6x (256K) -> 100.7x (512K) -> 115.1x (1M)**,
  cos 0.99997-0.99999, 1 chunk gardé ; INT4 : 18.1x -> 101.4x, cos 0.98976-0.99640 ;
- contre XPv2 dans le même run : 0.30x (16K, défavorable) puis 2.12x -> 3.42x -> 7.17x -> 7.66x (1M) ;
- batch 1M partagé : **2247.8 q/s à B=8 et 3165.6 q/s à B=16** (hits 8/8 et 16/16, cos 0.99998,
  index 146.2 MiB contre 512 MiB FP32) - même ordre de grandeur que leurs 2739/2914 q/s ;
- mémoire crête **891.4 MiB** contre leurs 889.7 MiB - quasi identique ;
- 4 aiguilles décroissantes : 32.2x, argmax exact ; force 6/8/10/12 : 9.9x/16.9x/13.6x/16.4x,
  argmax exact partout ; 256K diffus sans aiguille : tout ouvert, cos 1.0000 (correct) ;
- **PHOTON RecG perd l'aiguille** (cos 0.0284 à force forte) là où XPv4 exact tient 0.99999 -
  reproduit leur conclusion.

Comme pour v3 : le motif et les invariants sont reproduits (cos, argmax, chunks, mémoire),
les multiplicateurs x sont plus bas que les leurs (37.3x -> 283.5x) car 2 cœurs partagés ;
ceux qui sont comparables directement - q/s en batch et mémoire crête - concordent.

## Limites

- Seuls les deux programmes portables ont été compilés et lancés ; les notebooks et le
  dashboard n'ont pas été exécutés.
- Les temps sont bruités sur 2 cœurs : seuls l'argmax, le recall et les tailles d'index
  sont des résultats stables.
- xeno-photon est un dépôt séparé : je n'y ai rien modifié ni poussé.
