# Croisement `superspear@5956f33` × `xeno` — 2026-12-26

Suite de [SUPERSPEAR-CROSSOVER-2026-12-19.md](SUPERSPEAR-CROSSOVER-2026-12-19.md).
Audit de `bahira/superspear` jusqu'à `5956f33` (`2026-12-26T03:55:54Z`) et intégration des 3 leviers exacts/certifiés à plus fort ROI.

## Matrice de sélection (règle d'import `xeno`)

Règle maintenue : un asset `superspear` n'entre dans `xeno` que s'il est exact (`mismatches == 0` / `false_neg == 0`) ou accompagné d'une borne certifiée exploitable sans perte.

| Priorité | Asset `superspear@5956f33` | Cible `xeno` | Verdict |
|---|---|---|---|
| **P1** | `include/usecases/spear_certified_filter.h` (`discoverCertifiedBound`) | [core/xeno_spear_certified.h](file:///home/antigravity/bahira/xeno/core/xeno_spear_certified.h) | **INTÉGRÉ** — Enveloppe sup. certifiée de `exp(-x^2)` par intervalles B&B (`0` faux négatif, NaN jamais élagué). |
| **P2** | `include/usecases/spear_learned_index.h` (`discoverLearnedIndex`) | [core/xeno_spear_certified.h](file:///home/antigravity/bahira/xeno/core/xeno_spear_certified.h) | **INTÉGRÉ** — `lower_bound` à fenêtre exacte (`float` + `uint64_t` pour tables d'offsets `.xnt`/conteneurs) avec garde d'exactitude (`0` mismatch vs recherche binaire). |
| **P3** | `cuda/dgx_spark_bench.sh` + `scripts/eval-gb10-receipt.py` | [recipes/fitq2-dgx-spark/](file:///home/antigravity/bahira/xeno/recipes/fitq2-dgx-spark/) | **INTÉGRÉ** — Garde mémoire co-résidente (`--max-vram-mib` / `--headroom-mib`) dans `verify_gb10.py` + validateur strict `eval_gb10_receipt.py` (`GO >= 1.05x`, `NO-GO`, hard-fail sur `zero_copy != 0`, `mismatches/false_neg > 0`, `NaN`, ou dépassement de borne). |
| **P4** | `discoverMemoryPolicy` / `spear_kv_draft_policy.h` | `prefix_kv_cache`, `dflash_tree` | **CONDITIONNEL** — Header figé non importé (`entropy / entropy` non simplifié, constantes sur trace jouet). |
| **P5** | `analyzeSafeRails` (`fast-codegen.ts`) | Codegen C99/WASM | **CONDITIONNEL** — Pertinent uniquement si de nouveaux kernels C99/WASM sont émis. |
| — | `spear_fast_kernels.h` (`spear_bf16_silu_stream` `maxUlp=31270`), `spear_autograd_h1.h`, `spear_dpcm8` | `core/xeno_act_certified.h`, `xeno_v7` | **NO-GO** — Lossy ; `xeno_act_certified.h` reste 5 à 8 ordres de grandeur plus précis (`3.44e-7` / `3.60e-10`). |

## Vérifications brutes (Linux x86_64, GCC 13.3.0, `-ffp-contract=off -Wall -Wextra -Werror`)

### `tests/test_spear_certified.c` (`-O3` & ASan/UBSan & CTest)
```text
[P1] thr=0.1 pruned=0/16384 (0.00%) false_neg=0
[P1] thr=0.5 pruned=10834/16384 (66.13%) false_neg=0
[P1] thr=0.9 pruned=14078/16384 (85.93%) false_neg=0
[P1] grid=200001 min_margin=3.618e-02 false_neg=0 prune@0.5=66.13%
[P2-f32-sqrt] N=8192 max_err=0 mismatches=0 avg_cmp=13.01->2.97
[P2-f32-lin ] N=8192 max_err=0 mismatches=0 avg_cmp=13.00->2.97
[P2-u64-lin ] N=16384 max_err=2 mismatches=0 avg_cmp=14.00->4.53
[P2-u64-sqrt] N=8192 max_err=0 mismatches=0 avg_cmp=13.00->3.00
ALL XENO SPEAR CERTIFIED PRIMITIVES PASS
```

- **P1 (`exp(-x^2)`)** : `0` faux négatif sur `200,001` points + valeurs IEEE spéciales (`±INF`, `NaN`) ; `66.13%` élagués à `thr=0.5`, `85.93%` à `thr=0.9`. Note : `min_margin` mesuré sur `[-3, 3]` est `3.618e-02` (strictement supérieur au plancher certifié par intervalles `9.783e-7` de `superspear`).
- **P2 (`lower_bound`)** : `0` mismatch sur toutes les charges `float` et `uint64_t` (y compris clés absentes, doublons, hors bornes) ; réduction du nombre moyen de comparaisons de `3.09×` à `4.38×`.
- **P3 (GB10)** : testé côté CPU (`verify_gb10.py --cpu-only --synthetic-roundtrip --headroom-mib 128` + `eval_gb10_receipt.py`). Le benchmark CUDA `sm_121` (incluant comparaison de déquantification 4-bit sans LUT vs `fitq2`) reste à exécuter sur vrai DGX Spark GB10.

## Câblage CI
- `CMakeLists.txt` : cible CTest `xeno_spear_certified_primitives`.
- `.github/workflows/ci.yml` :
  - `linux` : build `-O3 -ffp-contract=off -Wall -Wextra -Werror -std=c99` + exécution de `tests/test_spear_certified.c`.
  - `asan-ubsan` : exécution de `tests/test_spear_certified.c` sous ASan/UBSan (`detect_leaks=1`).
  - `python` : ajout de `tests/test_gb10_receipt_gate.py`.
