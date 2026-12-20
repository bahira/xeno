# P1 — preuves CI : chantier exécuté (2026-12-20)

Source : `docs/IMPROVEMENT_PLAN_FROM_AUDITS_2026-12-20.md` §P1 items 1–5.
Consigne : CI verts, changements minimaux, rien poussé sur GitHub (working tree modifié uniquement, aucun commit).

---

## Item 1 — bench_t3 : throughput imprimé sans assert → budget de régression

**Fait.** `benchmarks/bench_t3.c` n'a **pas de target CMake** (`grep add_executable CMakeLists.txt` : bench_xpv4_cpu/bench_eval_chunk/bench_int8_prefilter oui, bench_t3 non) → pas ajouté à `cmake --build --target` (ça casserait le build). À la place, `bench.yml` build/run manuel avec **la même recette gcc que ci.yml** (`gcc -O3 -c -Dmain=t3_cli_main xeno_t3.c …`), log archivé `runs/<id>/bench_t3.txt` sur `bench-data` (branch dispo : `git ls-remote origin bench-data` → `de6fba9…`), et le step de budget existant `scripts/bench_regression.py --budget 0.25` couvre maintenant bench_t3.

Timings machine-dépendants → **assert seulement le ratio T3-vs-base-243 du même runner** (exactement ce que l'en-tête de bench_t3.c déclare stable cross-machine) : `scripts/bench_regression.py` parse `base-243 is X.Xx faster to pack, Y.Yx to unpack` en métrique `ratio` (higher=worse comme `ms`), garde-fou CPU déjà dans le script (SKIP cross-CPU). MB/s absolus jamais comparés.

**Preuve run (local, MinGW gcc 15.2).**
```
$ gcc -O3 -Wall -Wextra -Werror benchmarks/bench_t3.c /tmp/xeno_t3_bench.o -o /tmp/bench_t3   # rc 0
$ /tmp/bench_t3
n=64 Mi trits | roundtrip=OK | median of 3
T3     pack:   157.9 MB/s (1.5701 b/w)  unpack:   125.2 MB/s
base243 pack:  2033.6 MB/s (1.6000 b/w)  unpack:  2314.1 MB/s
base-243 is  12.9x faster to pack,  18.5x to unpack than T3 (stable across machines)   # rc 0
```
Parser : logs synthétiques utf-8 → ratio 1.3→2.6/1.6→3.2 = **REGRESSION ×2.00, exit 1** ; ratios égaux = exit 0. Format réel `12.9x faster to pack,  18.5x` parsé OK (regex `\s+`/`,\s*`).
Premier run hebdo bench.yml : bench_t3 MISSING côté précédent → row MISSING (reportée, jamais assumée), exit 0 ; comparaison réelle à partir du run suivant, même runner.

**Fichiers touchés** : `.github/workflows/bench.yml` (step build bench_t3 + `bench_t3` dans les 3 loops run/summary), `scripts/bench_regression.py` (regex T3, métrique `ratio`, docstrings).
**Résiduel** : ratio-only — un ralentissement *absolu* symétrique T3+base243 n'est pas vu (base-243 in-bench est la baseline du ratio) ; tANS/Top7-3Bit GiB/s et RFO ratios (plan §P1.1 large) non câblés, item demandait bench_t3 seulement.

---

## Item 2 — CTest chiffré 1T==8T bit-identique

**Fait.** `tests/test_xeno_exact.c` existe, CTest `v9_xeno_exact_wave3` (CMakeLists:235, run full ctest arm64/macos jobs). Ce qu'il assertait déjà : Kulisch 512-bucket err≤1e-12, Welford-Bucket var err≤1e-9, Freivalds F₂⁶¹⁻¹ **100/100/100 cheats caught assertés** (l.205-209), bucket chiffré couvert. **Manquant : le chiffre 1T==8T** (test n'assertait que 1T==4T, l.101). Ajout minimal **dans le test existant** (pas de nouveau fichier) : 3e run `xeno_exact_bf16_gemv(..., 8, y8, m8)` + `memcmp(y1,y8)/memcmp(m1,m8)` avec FAIL « 1T != 8T » ; printf honnêtifié `1T==4T==8T bit-exact` ; free() ajoutés.

**Preuve run (gcc direct, -O2 -fopenmp, puis -Wall -Wextra -Werror rc 0).**
```
[PASS] Kulisch 512-bucket: [+1e18, pi, -1e18] -> 3.1415927 (err=0.0e+00, naive FP32=0.0)
[PASS] Welford-Bucket (Joyau VII): var=0.499219656 vs FP64=0.499219656 (err=0.00e+00, naive FP32=-981467136.0)
[PASS] Associative BF16 GEMV (1T==4T==8T bit-exact, max_err=0.00e+00) & 9-bit->INT8 Split (0 diff)
[PASS] Universal Freivalds F_{2^61-1} (Joyau IX): Matvec 100/100 | Conv1D 100/100 | Dist2 100/100 cheats caught (eps=0)
=== ALL WAVE 3A XENO-EXACT VERIFIABLE NUMERICS TESTS PASSED ===   # rc 0
```
cmake absent du PATH local → gcc direct autorisé par la consigne ; compile propre `-Werror`.

**Fichiers touchés** : `tests/test_xeno_exact.c` seulement.
**Résiduel** : le job linux x86 de ci.yml ne run pas ctest ; la couverture CI du chiffré passe par arm64/macos full-ctest (add_test inconditionnel). Rien modifié ailleurs.

---

## Item 3 — phi32 « all 2^32 » : job CI dédié (préféré, faisable proprement)

**Fait.** `.github/workflows/phi32.yml` (nouveau) : job `sweep` ubuntu, checkout, (1) **sweep 2^32 complet** `real-kv-validation/phi32_verify.c` (inverse / ordre IEEE / Z-inverse, exit-code gate, `set -e`) ; (2) edges 8 patterns **sous UBSan** avec la formule phi32 **verbatim shipped** (`top20.c:82-83`, `0u-m-1u` UB-safe) `-fsanitize=undefined -fno-sanitize-recover=all -Werror`. Triggers : dispatch + push sur `real-kv-validation/phi32_verify.c`, `papers/XENOTRUEPAPER.md` (le claim §5.1), le workflow.

**Preuve run (locale, MinGW gcc).**
```
$ gcc -O2 real-kv-validation/phi32_verify.c -o /tmp/phi32v && time /tmp/phi32v
phi32: inverse errors 0 | order errors 0 | Z inverse errors 0
RESULT: PASS          # 87.5 s single-thread boîte bas de gamme → runner plus rapide, budget << quelques minutes
$ /tmp/phi32_edges
phi32 edge errors: 0 -> EXACT   # rc 0, -Wall -Wextra -Werror propre
```
Le sweep pré-existait (`real-kv-validation/phi32_verify.c`, exit 0/1) mais hors CI ; la formule est bit-équivalente à celle expédiée (`0u-m-1u ≡ ~m`, inv identique) — vérifié à la lecture, documenté ici.

**Fichiers touchés** : `.github/workflows/phi32.yml` (nouveau).
**Résiduel** : step UBSan edges **non testé localement** (MinGW sans libubsan : `cannot find -lubsan`) — code trivial unsigned, clean `-Werror` sans sanitizer ; risque CI-only faible mais réel. Sweep lui-même testé vert localement. Claim paper « 0 errors in 2.06 s » (machine du papier) non réédité ; CI re-vérifie le fond (0 errors), pas la durée.

---

## Item 4 — wiring `real-kv-validation/test_xpv4_rotation.py` dans CI

**Fait.** Le test hardcodait `DLL = C:\...\xeno-photon\code\libxpv4.dll` (hors repo) → injouable en CI. Modifications minimales du test : `XPV4_DLL` env override (default legacy inchangé), `os.add_dll_directory` guardé `hasattr`, **gate de sortie** `ROTATION GATE: PASS/FAIL` + `sys.exit(0 if gate else 1)` sur exactness (argmax plain==fp64 ET rotated==fp64 ET rotated==plain). ci.yml job python : step dédié `if matrix.python-version == '3.12'` qui build le moteur **du repo** (`core/xpv4/xeno_xpv4.c + xeno_xpv4_scale.c` ABI-compatible legacy, header l.56-58) en `libxpv4_core.so` et run le test avec `XPV4_DLL`.

**Preuve run (locale).** Baseline legacy dll : `python test_xpv4_rotation.py 20` → argmax 77 exact True/True rotated==plain True (77/77, chunks 1/65536). Moteur core buildé exactement comme le step CI :
```
$ gcc -O2 -shared -fPIC -ffp-contract=off -fopenmp -Icore/xpv4 -Icore/bf16 core/xpv4/xeno_xpv4.c core/xpv4/xeno_xpv4_scale.c -o /tmp/libxpv4_core.so -lm   # rc 0
$ XPV4_DLL=/tmp/libxpv4_core.so python real-kv-validation/test_xpv4_rotation.py 20
plain      build  7698.2 ms | query   0.726 ms | chunks 1/65536 | argmax 77
rotated    build  7905.0 ms | query   0.738 ms | chunks 1/65536 | argmax 77
fp64 exact argmax: 77
plain argmax exact: True   rotated argmax exact: True
argmax rotated == plain: True   chunks rotated/plain: 1/1   query time ratio: 1.02x
ROTATION GATE: PASS        # rc 0
```
Timings/chunks affichés non gâtés (machine-dépendants) ; seul exactness gate exit-code. `tests/test_private_key_rotation.py` déjà vert dans la pytest list (ci.yml:312), rien à faire.

**Fichiers touchés** : `real-kv-validation/test_xpv4_rotation.py`, `.github/workflows/ci.yml`.
**Résiduel** : run CI non exécuté ici (workflows non dispatchables sans push) ; seed `default_rng(0)` déterministe + moteur déterministe → attendu vert, numpy-version drift possible sur runner 3.12 (risque faible, gate FAIL bruyant plutôt que faux vert). Step build sans `-mavx2` → chemin scalaire exercé localement vert.

---

## Item 5 — doc-drift gate minimal (claims_replay)

**Fait.** `scripts/claims_replay.py` (nouveau), pattern minimal omega-inference `benchmarks/repro_manifest.py` : 9 chiffres headline bundle épinglés (doc + regex capture + metric manifest), re-lus **du doc qui les cite** et comparés au manifeste commité `docs/data/claims_*.json` (valeur, output paste, expected_range). Exit 1 stale : doc ne cite plus / chiffre dérivé / metric absente / manifest hors range / output ne paste plus la valeur. câblé ci.yml linux job après le step Claims manifest : `python3 scripts/claims_replay.py`.

**Preuve run.**
```
$ python scripts/claims_replay.py ; echo rc=$?
OK   docs/goal/M5-ledger.md / cli_text_ratio_readme: 2.37 == manifest 2.37
OK   ... (9 lignes) ...
claims_replay: 9/9 checks passed        # rc 0
```
Chiffres couverts : cli 2.37/1.65 (M5-ledger), int8 PPL 32.231 + top-1 0.891 (gap-analysis), Unified-4K 67.21% Qwen (SSS-TOP25), 71.71% ×2 docs (README + WHITEPAPER), mmap 224.0 KiB / 86.72 MiB.

**Fichiers touchés** : `scripts/claims_replay.py` (nouveau), `.github/workflows/ci.yml`.
**Résiduel / scope réduit (documenté, permis par l'item)**: bahira/experiments outputs commités `docs/bench/actions` non rejoués (repo absent localement, pas de fetch gh raw câblé) ; les 9 checks sont offline contre `docs/data/*.json` commités. Pas les 25/25 du pattern omega ; 9 ≥ le 5–10 demandé.

---

## Synthèse

| Item | Status | Preuve clé |
|---|---|---|
| 1 bench_t3 budget | FAIT (ratio same-runner, bench-data) | parser REGRESSION exit 1 synthétique ; bench_t3 local rc 0 |
| 2 1T==8T assert | FAIT (test existant, 8T memcmp) | test_xeno_exact 4/4 PASS rc 0, -Werror clean |
| 3 phi32 CI job | FAIT (phi32.yml sweep+UBSan edges) | sweep PASS 87 s local, edges EXACT |
| 4 rotation CI | FAIT (env override + gate + step ci.yml) | ROTATION GATE PASS rc 0 moteur core |
| 5 doc-drift gate | FAIT scope réduit (9 offline checks) | claims_replay 9/9 rc 0 |

YAML des 3 workflows parsé (`yaml.safe_load` OK). Aucun push, aucun commit : working tree modifié, fichiers listés item par item ci-dessus (les autres modifications visibles dans `git status` — papers/core/docs research — sont préexistantes, chantier P0 d'une autre session, non touchées ici).

Payload atomique : {status: OK, evidence_ref: docs/CI_PROOF_CHANGES_2026-12-20.md + runs stdout ci-dessus, delta: P1 items 1–5 câblés (bench.yml bench_t3+budget ratio, test_xeno_exact 1T==8T, phi32.yml sweep CI, ci.yml rotation gate + claims_replay), residual_risk: phi32.yml UBSan-edges untesté localement (MinGW sans libubsan) ; rotation gate non run sur runner CI ; bench_t3 ratio-only masque slowdown symétrique ; claims_replay scope offline 9 checks sans outputs bahira/experiments distants}.
