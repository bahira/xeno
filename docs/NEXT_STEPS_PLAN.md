# Next steps — état vérifié (2026-12-09)

Ce fichier remplace le plan du 2026-12-08. Toutes les lignes ci-dessous ont été
vérifiées contre `origin/main` (`4806862`), l'API GitHub (issues + milestones) et
des mesures locales refaites aujourd'hui. Règle inchangée : GPU-free d'abord,
chaque affirmation mesurée, bandes plutôt que points, commit + push par résultat.

## 0. Instantané vérifié

Issues **ouvertes : 2**, toutes deux bloquées par du matériel ou des droits que le
sandbox n'a pas :

| issue | blocage |
|---|---|
| #10 Windows ProjFS VFS | droits admin + `projectedfslib.h` |
| #11 shader WGSL Top7 GEMV | GPU réel (pas d'émulateur représentatif) |

Les milestones M1/M2/M3 ne portent plus d'issue ouverte : #20, #21, #22, #23, #24,
#25, #27 ont été traités et fermés (voir le tableau « résultats mesurés » du
`README.md`, qui cite les commits). Il n'y a **aucune PR ouverte**.

## 1. Ce qui a changé depuis le plan précédent (tous ces points sont clos)

| point du plan 08/12 | état réel |
|---|---|
| Phase A : fermer #20/#22/#24 avec leurs mesures | **fait**, fermées |
| B1 #23 mmap XPv4 8M | **fait**, fermée |
| B2 #21 Dinkelbach + bornes duales | **fait**, fermée (parité mesurée dans `tests/test_xeno_py_xpv4.py`) |
| B4 #25 tokens/s llama.cpp | **fait**, fermée |
| Publier le modèle HF (#29) | **fait**, fermée |
| CI : roundtrip dans tous les jobs (#8) | **fait** — `pytest tests/` (19) + `xeno_py/tests` (9) tournent en CI depuis `4806862` |

## 2. Corrections apportées le 2026-12-09 (PR #38)

1. **13 tests n'étaient lancés par aucun job CI** (`test_qwen4_xnt_stream.py`,
   `test_xeno_inf.py`). Un step `pytest tests/` + `pytest xeno_py/tests` les exécute ;
   le job PyTorch n'installait même pas `pytest` (corrigé).
2. **`pytest tests/` ne collectait rien** depuis la racine : `tests/make_corpus.py`
   est un script (chemin `C:\Python310` codé en dur) → `python_files = ["test_*.py"]` ;
   et `import xeno_py` résolvait le dossier *externe* du repo comme namespace
   package → `conftest.py` place `xeno_py/` en tête de `sys.path`.
   Résultat mesuré : `28 passed in 2.91s` (avant : 1 erreur de collecte, puis 6
   échecs).
3. **Le wheel Linux ne contenait aucune bibliothèque** (seulement
   `xeno_core.dll`) : `import xeno_py` compilait le codec avec gcc à l'exécution
   et échouait sans compilateur. `xeno_py/setup.py` compile `xeno_cross.h` en
   `libxeno_core.so` au build ; vérifié en venv propre sans gcc ni torch :
   round-trip bit-exact, ratio 80.22 %.
4. **PyTorch n'est plus obligatoire** pour `import xeno_py` (il l'est resté pour
   `XenoInfLinear`/`replace_linear_with_xeno`, avec une `ImportError` explicite et
   l'extra `xenocodec[torch]`).

## 3. Ce qui reste, par ordre de valeur

### 3.1. Décodeur `v7e` — **résolu le 2026-12-09** (mode 3, 2.0–2.2×)

Mesure de décomposition (32 MiB, 2 threads) : sur un décodage complet de bloc,
**93 % du temps est la boucle de symboles** (range decoder scalaire) et 7 % le
désassemblage SIMD. La chaîne `range /= total` → `(code-low)/range` →
`low += cum*range` → renormalisation est **latence-bornée**, pas division-bornée.

Ce qui a échoué (mesuré, ne pas réessayer) : une division par symbole + une passe
de normalisation (378–414 ms vs 195–199 ms, non bit-exact), suppression de la
copie intermédiaire (toujours plus lent), `code` décrémenté à la place de
`(code-low)` (exact mais plus lent).

Ce qui marche : **mode 3** (`XENO_V7E_NS = 4`), les mêmes symboles interleavés sur
4 range coders indépendants, modèle identique. Bit-exact, +0.06 pt de ratio,
**0.70 GB/s (2 threads) et 0.35 GB/s/cœur contre 0.35 / 0.16 avant**, soit
**2.0–2.2×**. NS=8 sature. Détails et reproduction :
[`benchmarks/RESULTS_V7E_MULTISTREAM.md`](../benchmarks/RESULTS_V7E_MULTISTREAM.md).

Deux pièges documentés dans le code : dérouler les 4 voies à la main (une boucle
`for k` perd 1.5×), et l'arbitrage de taille pure ne choisissait jamais le format
le plus rapide (+22 octets sur 24 254) — la règle est maintenant explicite
(0.2 % de tolérance, égalité en faveur du mode 3).

Ce qui reste ouvert : le décodeur est toujours à ~0.70 GB/s contre 25–28 GB/s pour
les blocs raw ; le facteur suivant demanderait un profileur matériel (`perf` absent
du sandbox) et probablement une autre famille d'entropie (tANS vectorisable), pas
un nouveau micro-réglage du range coder.

### 3.2. `docs/NEXT_STEPS_PLAN.md` (fait ici)

### 3.3. Wheel macOS / arm64

Le hook `setup.py` compile en `-mavx2 -mbmi2 -mfma` : sur Apple Silicon ou un
runner ARM il échouera proprement (avertissement + fallback gcc à l'import), mais
il n'y a pas de build `universal2` testé. Un job CI `macos-latest` serait le
prochain pas si un wheel macOS est visé.

### 3.4. `xeno_py/xeno_py/_build/` reste ignoré par git

`_build/libxeno_core.so` est un cache de compilation local (`.gitignore`), pas un
artefact de distribution : le wheel le reconstruit lui-même. Rien à faire.

### 3.5. Bloqué matériellement

- #10 (ProjFS) : nécessite admin + le SDK Windows.
- #11 (WGSL) : nécessite un GPU réel pour une mesure qui ait un sens.

Ces deux issues resteront ouvertes tant que l'environnement ne change pas ; les
fermer sans mesure serait contraire à la règle « mesuré, pas supposé ».

## 4. Commandes de reproductibilité

```bash
# suite Python complète (28 tests)
python -m pytest tests/ xeno_py/tests -q

# banc du décodeur (bit-exactitude + GB/s)
gcc -O3 -mavx2 -mfma -fopenmp -I core benchmarks/bench_v7e_decode.c -o /tmp/bench_v7e -lm
/tmp/bench_v7e --assert-exact

# wheel autonome
cd xeno_py && python -m build --wheel --no-isolation
python -m venv /tmp/v && /tmp/v/bin/pip install dist/*.whl numpy && /tmp/v/bin/python -c "import xeno_py"
```

## 5. Mise à jour vérifiée (2026-12-12)

État re-mesuré aujourd'hui sur cette machine, après les changements de la session :

| point | état vérifié |
|---|---|
| Suite Python (`pytest tests/ xeno_py/tests`) | **45 passed** en 42 s (le plan ci-dessus en citait 28 ; il y en a plus depuis) |
| Build C complet + `ctest` | **23/23 tests passent** (134 s), y compris `test_xpv4_codex_v8` 17/17 et `test_xpv4_unprecedented` 4/4 |
| XPv4 INT8 pre-filter | intégré en **opt-in** (`xeno_xpv4_build_i8` + `xeno_xpv4_topk_i8`), 400/400 exact vs `topk`, 1.50x à N=1M ; benchmarks branchés au CMake - voir `docs/OPT_XPV4_FINDINGS.md` |
| Balayage 33 shards HF | en cours, 0 mismatch SHA-256 jusqu'ici |
| Push du site `rabdelaal.github.io` | **bloqué** : ce shell n'a les credentials GitHub que du compte `bahira`, pas de `rabdelaal` |

Toujours ouvert / conditionnel :

- **Wheel macOS / arm64** (§3.3) : non fait. Un job `macos-latest` échouerait tel quel sur les runners Apple Silicon (flags `-mavx2 -mbmi2 -mfma`) : il faut d'abord valider le fallback de `setup.py` sur arm64. À faire seulement si un wheel macOS est visé.
- **#10 ProjFS** et **#11 WGSL** : inchangés, bloqués matériellement (admin + SDK / GPU réel).
- **Décodeur v7e** (§3.1) : le facteur suivant demande un profileur matériel et probablement une autre famille d'entropie (tANS) - recherche, pas une tâche déterministe.
