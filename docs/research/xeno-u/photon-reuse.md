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

`xp_v4_portable.c` : sweep relancé (le premier run a dépassé 10 min et a été tué avant
d'écrire son log) ; résultat ajouté ici à la fin du run.

## Limites

- Seuls les deux programmes portables ont été compilés et lancés ; les notebooks et le
  dashboard n'ont pas été exécutés.
- Les temps sont bruités sur 2 cœurs : seuls l'argmax, le recall et les tailles d'index
  sont des résultats stables.
- xeno-photon est un dépôt séparé : je n'y ai rien modifié ni poussé.
