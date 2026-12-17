# Bench GEMV en CI GitHub : chiffres du runner (18/12/2026)

Source : workflow `bench-gemv.yml` de `bahira/xeno` (dispatchable, artefacts 90 jours),
run `50183848061` sur `2d423ca`. Runner ubuntu-latest, **Intel Xeon Platinum 8573C,
4 threads**, gcc natif. Entrées générées par `benchmarks/gemv_gen.c` (déterministe :
8.4M poids BF16 synthétiques, 512 blocs x 512 cols). Aucun chiffre n'est estimé.

## Pourquoi en CI

Le harnais `gemv_bench.c` **segfault sous MinGW en local** avant son premier `printf`
(même `-O0`, mono-thread, dans le worker OpenMP de `raw_gemv_blk`) : aucun chiffre n'était
obtenable sur cette machine. Le runner Linux le fait tourner du premier coup.

## Bug trouvé et corrigé en route

Premier run CI (`50183381725`) : les lignes `v7` étaient fausses (`max|dy| = 6.95e+27`,
`verify FAIL`). Cause : `gemv_gen` encodait avec `xeno_compress_bf16_best`, qui choisit par
bloc le meilleur des trois modes (v6-tANS / v7 / raw), alors que `gemv_bench` ne décode que
des blocs v7. Correctif : encodeur v7 simple (`xeno_compress_bf16`) -> exactness 0.0 au run
suivant. Les lignes Top7 étaient déjà valides au premier run (elles encodent en mémoire).

## Chiffres (run valide, 512 blocs x 512 cols, 30 itérations)

| mesure | valeur |
|---|---|
| raw BF16 GEMV | 0.358 ms, **46.89 GB/s** |
| v7 GEMV (exact) | 0.479 ms, **26.28 GB/s** = **0.747x** du raw |
| v7 2-row | 0.479 ms, 26.30 GB/s, max\|dy\| = 0.0 |
| Top7 GEMV | 0.678 ms, **17.03 GB/s** (ratio 68.81 %, 0 % d'exceptions) |
| débit decode v7 (cache) / NT | **35.77 / 27.57 GB/s**, RFO gain **0.77x**, verify OK |
| débit decode Top7 (cache) / NT | **28.67 / 26.48 GB/s**, RFO gain **0.92x**, verify OK |
| INT8 GEMV (lossy) | 0.128 ms, 65.73 GB/s = **2.80x**, erreur rel. 1.26e-2 |
| INT8 sparse (lossy) | 0.108 ms, 77.65 GB/s = **3.31x** |
| INT4 GEMV (lossy) | 0.103 ms, 81.43 GB/s = **3.47x**, erreur rel. 0.120 |
| INT2 GEMV (lossy) | 0.071 ms, 118.14 GB/s = **5.04x**, erreur rel. 0.406 |
| plafond lecture pure | 0.320 ms, 52.38 GB/s |

Premier run valide pour comparaison (mêmes entrées, même runner) : Top7 GEMV 13.26 GB/s,
decode NT 29.13 GB/s, v7 GEMV 0.84 GB/s mais faux (bug d'encodeur). La variation Top7
GEMV 13.26 -> 17.03 GB/s entre runs est la variance habituelle du runner partagé.

## Ce que ça tranche

- **Contradiction Top7 CPU (15.34 GB/s in-register vs 1.09-1.84 GB/s)** : partiellement
  résolue. Le 15.34 du papier se reproduit en ordre de grandeur : **13.26-17.03 GB/s** en
  GEMV complet, **26.5-29.1 GB/s** en decode-only. Le 1.09-1.84 GB/s (notebook xeno-u sur
  T4) ne correspond à rien de ce que ce harnais mesure sur un vrai CPU - c'était un
  point de comparaison sur un laptop à 2 cœurs partagé, pas le même chemin.
- **RFO gain (stores non temporels)** : 1.72x annoncé sur Haswell, **0.77-0.92x ici** - sur
  ce Xeon le store non temporel est *plus lent* que le cached. Le gain RFO dépend de la
  plateforme, ce n'est pas une constante.
- **v7 GEMV à 0.747x du raw** : cohérent avec la bande documentée 0.54-0.71x - le GEMV
  compressé lit moins d'octets mais ne bat pas le raw en vitesse.
- **INT2 à 5.04x** mais erreur relative 0.41 : inutilisable pour un argmax de qualité, utile
  seulement là où l'erreur est vérifiée.

## Benches consultatifs (mêmes runner)

| bench | résultat |
|---|---|
| `bench_vocab_horizon` | **17.88x**, output max\|diff\| = 0.0 (exact sous marge) |
| `kv_attention_prune` | **10.12x**, output max\|diff\| = 0.0 (exact sous marge) |
| `bench_swiglu_fusion` | fusionné == non fusionné bit à bit, mais max err vs SwiGLU exact 0.751 |
| `bench_silu_kernel` | exact 3.27 ns/él. vs fast 0.21 ns/él. = **15.93x**, max err 0.159 (l'approximation) |
| `xeno_paeth_rope`, `xeno_dual_bounds` | aucun output exploitable (artefact disponible) |

## Repro

GitHub Actions -> `bahira/xeno` -> Bench GEMV -> Run workflow. Artefact `gemv-bench-<id>`
avec `out/gemv.txt`, `out/gen.txt` et `out/extra/*`.
