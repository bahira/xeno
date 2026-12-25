# Guide de test — FITQ 2.0 sur NVIDIA DGX Spark (`GB10`)

> **Dépôt** : `bahira/xeno` (`main`, stack FITQ 2.0 introduite à `11c8995`, recette CUDA GB10 à `2a3ebfd`).  
> **Cible matérielle** : NVIDIA DGX Spark — `GB10` Grace Blackwell (`sm_121` / `sm_121a`), `128 GB` LPDDR5X unifiés (`273 GB/s`), 20 cœurs Armv9.2 (`aarch64`), `24 MiB` L2, CUDA `13.0`.  
> **Périmètre** : `fq0p5`..`fq6` (`V ∈ {4, 8, 16}`, `f_bits ∈ {0..4}`) + `plain8`, activation dynamique `A8` bloc-128, GEMV `input_major` (`[K/16, N/16, W]`) `__dp4a`, conteneur v2 sharded `.safetensors`.

---

## 1. Règles dures `GB10` (à ne jamais contourner)

| Règle | Valeur / Comportement | Raison (mesurée sur `sparks-1` dans `recipes/dgx-spark/RESULTS_DGX_SPARK_GB10.md`) |
| :--- | :--- | :--- |
| **Staging GPU** | **`zero_copy = 0`** (`cudaMalloc` borné, `≤ 2 GiB` par défaut via `STAGING_MIB=2048`) | **Ne jamais** utiliser `cudaHostRegisterMapped` (RW) : désactive le cache L1/L2 GPU sur mémoire unifiée GB10 et effondre le débit à **`0.16 GB/s`**. |
| **Read-only pinning** | Interdit | `cudaHostRegisterReadOnly` renvoie `operation not supported` sur GB10. |
| **Mémoire `nvidia-smi`** | Repli automatique sur `/proc/meminfo` (`MemTotal` / `MemAvailable`) | `nvidia-smi` affiche `[N/A]` en VRAM sur GB10 ; `verify_gb10.py` détecte `GB10` / `[N/A]` et positionne `unified_memory = true`. |
| **Host `aarch64`** | Build CPU scalaire `-ffp-contract=off` (sans `-mavx2 -mfma`) | `recipes/fitq2-dgx-spark/run.sh` détecte `uname -m` et ajuste automatiquement les flags GCC et `CUDA_ARCH`. |
| **Gros tenseurs** | Strip-tiling automatique sur `N` (16 lignes/strip) | `xeno_fitq2_cuda_linear_a8` reste strictement sous `max_staging_bytes` même pour de très grandes couches. |

---

## 2. Prérequis sur le DGX Spark

- `git`, `gcc` (C99), `python3` (`3.10+`), `curl` (pas besoin de `gh`).
- `nvcc` (CUDA `13.0` recommandé) + driver NVIDIA fonctionnel (`nvidia-smi`).
- Paquets Python pour la validation (zéro PyTorch requis) :

```bash
python3 -m pip install --user numpy pytest
```

*(Optionnel, uniquement pour vérifier l'interop `safetensors.safe_open` ou convertir un modèle avec upstream `Morrowmake/fitq` : `safetensors`.)*

---

## 3. Lancement rapide (one-shot)

```bash
cd ~/xeno
git pull origin main
cd recipes/fitq2-dgx-spark

./run.sh all
```

`./run.sh all` enchaîne dans l'ordre : `check` → `build` → `fetch-vectors` → `test` → `bench`.

---

## 4. Protocole étape par étape

### Étape 1 — Diagnostic matériel & règles `GB10`

```bash
./run.sh check
```

Vérifier en sortie :
- `host` : `aarch64` (`20 cores` sur Spark)
- `MemTotal` / `MemAvailable` (~`128 GB` unifiés) et `/dev/shm`
- `nvidia-smi` : `NVIDIA GB10, [N/A], 12.1, ...`
- `nvcc` : CUDA `13.0` et `cuda_arch : sm_121`
- `gb10_rule : zero_copy=0 (bounded cudaMalloc staging; NEVER cudaHostRegisterMapped)`

### Étape 2 — Compilation CPU + CUDA (`sm_121`)

```bash
./run.sh build
```

Sorties générées dans `recipes/fitq2-dgx-spark/build/` *(ignoré par `.gitignore`)* :
- `test_fitq2` (C99 `-DNDEBUG -Wall -Wextra -Werror`)
- `test_fitq2_cuda_math` (émulation host des device intrinsics `.cuh`)
- `libxeno_fitq.so` (bibliothèque CPU ctypes)
- `libxeno_fitq2_cuda.so` (C ABI `core/cuda/xeno_fitq2_cuda.h`)
- `bench_fitq2_cuda` (`--info`, `--self-test`, `--bench [--json]`)

*(Pour forcer une autre architecture CUDA : `CUDA_ARCH=sm_121a ./run.sh build` ou `CUDA_ARCH=sm_120 ./run.sh build`.)*

### Étape 3 — Téléchargement des vecteurs upstream `Morrowmake/fitq`

```bash
./run.sh fetch-vectors
```

Télécharge `vectors_v2/{EXPECTED.json,single,sharded,e2e_256x512}` dans `recipes/fitq2-dgx-spark/results/vectors_v2/` via `curl`.

### Étape 4 — Tests de conformité, parité bit-exacte & injection de faute

```bash
./run.sh test
```

Exécute successivement :
1. `build/test_fitq2` (15 codes, `A8` bloc-128 ties-to-even + plancher `1e-8f`, GEMV `input_major`, `plain8`, encodeur Viterbi CPU).
2. `build/test_fitq2_cuda_math` (émulation host `xeno_fitq2_cuda_math.cuh` vs `core/xeno_fitq2.h`).
3. `pytest tests/test_fitq2.py tests/test_pack_store.py -v` (inclut `test_zero_pytorch_import` isolé via `sys.modules['torch'] = None`).
4. `tools/check_xeno_spec.py` (`exit 0`) puis `--plant-fault all` (**doit** sortir `exit 1` avec `6/6` attrapés).
5. `build/bench_fitq2_cuda --info` et `build/bench_fitq2_cuda --self-test` (parité GPU `GB10` vs CPU C99).
6. `verify_gb10.py --synthetic-roundtrip --vectors-v2 results/vectors_v2 --out results/gb10_verify.json`.

### Étape 5 — Benchmark GPU `GB10` (décodage + GEMV `__dp4a`)

```bash
./run.sh bench
```

Mesure sur `GB10` (temps kernel CUDA events, `zero_copy = 0`) et écrit `results/gb10_fitq2_bench.json` :
- **Décodage 15 codes** (`fq0p5`..`fq6`, `16.78M` poids) : `kernel_ms`, `ns_per_w`, `out_gbs`.
- **GEMV fusionné `__dp4a` `input_major`** (`M ∈ {1, 8, 16}`, codes `{fq0p5, fq2, fq4, fq6}`) sur :
  - Qwen2.5-0.5B : `[896×4864]`, `[4864×896]`
  - Qwen3-8B : `[4096×14336]`, `[14336×4096]`
  - Mistral 5 Nano (latent expert) : `[4096×768]`, `[768×4096]`

### Étape 6 — Test sur un vrai checkpoint FITQ 2.0 (optionnel)

1. Convertir un modèle réel avec upstream `Morrowmake/fitq` sur le DGX Spark :

```bash
git clone https://github.com/Morrowmake/fitq.git
cd fitq && pip install -e ".[cuda]"
fitq probe
fitq convert Qwen/Qwen3-8B /models/Qwen3-8B-FITQ-3.5bpw --bpw 3.5 --fast-conversion -y
fitq verify /models/Qwen3-8B-FITQ-3.5bpw
```

2. Valider & benchmarker avec le reader + kernel `GB10` de `bahira/xeno` :

```bash
cd ~/xeno/recipes/fitq2-dgx-spark
CHECKPOINT_DIR=/models/Qwen3-8B-FITQ-3.5bpw \
STAGING_MIB=2048 \
MAX_TENSORS=16 \
BATCH_M=1 \
  ./run.sh bench-ckpt
```

Reçu écrit dans `results/gb10_ckpt_bench.json`.

---

## 5. Critères d'acceptation (`PASS`)

| Étape | Critère exact |
| :--- | :--- |
| `test_fitq2` | `387 checks, 0 fails` |
| `test_fitq2_cuda_math` | `161 checks, 0 fails` |
| `pytest` | `13 passed` (dont `test_zero_pytorch_import`) |
| `check_xeno_spec.py` | `CHECK_XENO_SPEC PASS` (`exit 0`) |
| `check_xeno_spec.py --plant-fault all` | `caught=['fitq', 'fitq2', 'xnf8', 'xtfq', 'drafter', 'xtfq-off'], missed=[]` (`exit 1`) |
| `bench_fitq2_cuda --self-test` | `15/15` codes `memcmp=0` (`1024` tuiles/code), `A8` bit-exact, `linear_a8` & `plain8` `dot_u8` exact + `maxErr ≤ 1e-6` |
| `verify_gb10.py --vectors-v2` | `single == sharded weights_sha256` (`7fdcae7b8667a0a3435752005d992deffb71dbf966591b3de7013256742a7862`), `33/33` tenseurs, `15/15` codes `dot_u8_sha256` exacts, `gpu=True`, `max_y_rot_err ≤ 1e-5` |
| `verify_gb10.py --synthetic-roundtrip` | `heal_new_mse ≤ heal_old_mse`, `gpu=True`, `gpu_max_y_rot_err ≤ 1e-5` |

---

## 6. Reçus JSON produits (à archiver / partager)

Tous générés dans `recipes/fitq2-dgx-spark/results/` *(ignoré par git)* :
- `gb10_verify.json` : télémétrie matériel/GPU, `git_sha`, résultats `vectors_v2` (CPU+GPU) et `synthetic_roundtrip`.
- `gb10_fitq2_bench.json` : temps kernels `ns_per_w` / `out_gbs` (15 codes) et `kernel_ms` / `packed_gbs` (GEMV `__dp4a`).
- `gb10_ckpt_bench.json` : `weights_sha256`, `kernel_ms`, `wall_ms`, `packed_gbs_kernel` par tenseur sur checkpoint réel.

Pour afficher rapidement les résumés après `./run.sh all` :

```bash
cat results/gb10_verify.json
head -n 40 results/gb10_fitq2_bench.json
```

---

## 7. Dépannage rapide

| Symptôme | Cause probable / Action |
| :--- | :--- |
| `nvcc fatal : Unsupported gpu architecture 'sm_121'` | CUDA < 13.0 ou nom d'arch différent : tester `CUDA_ARCH=sm_121a ./run.sh build` ou `CUDA_ARCH=sm_120 ./run.sh build`. |
| `nvidia-smi` affiche `[N/A]` en mémoire | Comportement normal sur `GB10` (mémoire unifiée). Utiliser `free -h` / `results/gb10_verify.json` (`effective_mem_gib`). |
| OOM GPU sur très grand checkpoint | Baisser `STAGING_MIB=512` ou `MAX_TENSORS=4` dans `./run.sh bench-ckpt` ; vérifier qu'aucun autre serveur GPU n'occupe les `128 GB`. |
| `No module named numpy` / `pytest` | Passer un interpréteur dédié : `PY=/chemin/vers/venv/bin/python ./run.sh test`. |
| `curl` bloqué sur `fetch-vectors` | Copier `vectors_v2/` depuis un poste ayant accès à `Morrowmake/fitq` dans `recipes/fitq2-dgx-spark/results/vectors_v2/`. |

---

## 8. État de vérification (honnête)

| Élément | Statut | Preuve / Résultat |
| :--- | :--- | :--- |
| `core/xeno_fitq2.h` (C99 scalaire `-DNDEBUG` & AVX2) | **Vérifié localement** | `387 checks, 0 fails` ; CTest `31/31` (`11c8995`) |
| `core/cuda/xeno_fitq2_cuda_math.cuh` (émulation host) | **Vérifié localement** | `161 checks, 0 fails` (GCC `-DXENO_FORCE_SCALAR=1` & Clang `-mavx2`), `g++ -std=c++17 -fsyntax-only -Werror` OK |
| `xeno_py/xeno_py/fitq2.py` + `vectors_v2/` (CPU) | **Vérifié localement** | `33/33` tenseurs, `15/15` `dot_u8_sha256`, `max_y_rot=0.00e+00`, `max_y_a8=0.00e+00`, `heal_old_mse=0.0346 → 0.0264` |
| `tools/check_xeno_spec.py` + `--plant-fault all` | **Vérifié localement** | `PASS` (`rc=0`) / `6/6` attrapés (`missed=[]`, `rc=1`) |
| Benchmark CPU AVX2 (`x86_64`) | **Vérifié localement** | Décode `0.116–0.764 ns/w` (`1.31–8.62 GB/s`, `65.5×–261.9×` vs scalaire) |
| CI GitHub Actions (`2a3ebfd`) | **Partiel (`test_zero_pytorch_import` corrigé)** | `Shift-Left Gate`, `silicon`, `ubuntu-gcc`, `ubuntu-clang`, `windows-mingw64`, `xeno_py wheel` = **success** ; fix `sys.modules['torch'] = None` poussé pour `PyTorch CPU Bindings` |
| `bench_fitq2_cuda --self-test` & `--bench` sur **`GB10` (`sm_121`)** | **En attente matériel (`unverified`)** | À exécuter sur le DGX Spark via `./run.sh all` |
| Validation sur checkpoint réel (`Qwen3-8B` / `Qwen3-30B-A3B`) | **En attente matériel (`unverified`)** | À exécuter via `CHECKPOINT_DIR=... ./run.sh bench-ckpt` |

---

## 9. Fichiers clés du dépôt

- Guide recette : [`recipes/fitq2-dgx-spark/README.md`](../recipes/fitq2-dgx-spark/README.md)
- Runner : [`recipes/fitq2-dgx-spark/run.sh`](../recipes/fitq2-dgx-spark/run.sh)
- Harnais Python/ctypes : [`recipes/fitq2-dgx-spark/verify_gb10.py`](../recipes/fitq2-dgx-spark/verify_gb10.py)
- Kernels CUDA : [`core/cuda/xeno_fitq2_cuda.cu`](../core/cuda/xeno_fitq2_cuda.cu), [`core/cuda/xeno_fitq2_cuda.h`](../core/cuda/xeno_fitq2_cuda.h), [`core/cuda/xeno_fitq2_cuda_math.cuh`](../core/cuda/xeno_fitq2_cuda_math.cuh)
- Moteur CPU & stack Python : [`core/xeno_fitq2.h`](../core/xeno_fitq2.h), [`xeno_py/xeno_py/fitq2.py`](../xeno_py/xeno_py/fitq2.py)
