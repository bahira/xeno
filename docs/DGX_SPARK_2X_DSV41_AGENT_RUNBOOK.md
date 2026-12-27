# Runbook Agent — 2× DGX Spark GB10 (`sm_121`) · DeepSeek-V4.1-Flash-1214 (`TP=2`)

Date : `2026-12-26` · Licence : `MIT` · Repos : `bahira/xeno` (`main >= 8366a54`), `bahira/xeno-osfs` (`main >= 444fd17`, CI vert : `CUDA Compile` `52019291850`, `XENO-OS CI` `52019291890`) & `bahira/TensorFold` (`v1.4.10`, `f9c6254e`, Zig `0.17.0`)

> **Objectif :** Fournir à l'agent exécutant directement sur le cluster **2× NVIDIA DGX Spark GB10 (`sm_121`)** une séquence strictement vérifiable, sans ambiguïté et réversible pour :
> 1. **Phase 1A** : certifier **`Q2-H8-HADAMARD`** (`bahira/xeno/core/cuda/xeno_e8_cuda.cu`, actuellement **`q2_h8_cuda_sm121: unverified_no_gpu`**) en standalone.
> 2. **Phase 1B** : certifier **`XVM v6` CUDA `zero_copy = 0`** (`bahira/xeno-osfs/cuda/xvm_v6_dgx_spark.cu` : `XBT1`/`TCQ8`/`Q4-SPEAR` v2/`Q2-H8`) + **`tests/osfs_lazy_test.sh`** (`30/30` sur `aarch64` avec **`O_TMPFILE` `XENO_OS_BACKING_DIR`** & **`XENO_OS_HOTSET=3` `SPEAR-SAR`**).
> 3. **Phase 2** : détecter le format exact du checkpoint **`DeepSeek-V4.1-Flash-1214`** (`release_fp8` vs `EXL3`) et capturer la baseline `TP=2`.
> 4. **Phase 3** : intégrer en **opt-in (`TF_DSV41_XENO_*=0` par défaut)** uniquement les noyaux XENO pertinents dans `bahira/TensorFold` (`v1.4.10`, `f9c6254e`), sans toucher aux experts natifs MXFP4/EXL3.
> 5. **Phase 4** : valider A/B, archiver les receipts SHA-256 et ouvrir des PR propres.

---

## 0. Contexte vérifié & règles de sécurité strictes

### Matériel & état initial
- **Matériel** : 2× NVIDIA DGX Spark GB10 (`sm_121`, `121.69 GiB` UMA unifiée, `273 GB/s`, CUDA `13.0.88`, driver `580.178.04`).
- **État actuel d'intégration** : **0 noyau XENO n'est actuellement branché dans `bahira/TensorFold`** (`f9c6254e`).
- **Baseline GB10 déjà certifiée** (`bahira/xeno/docs/data/gb10_breakthrough_receipt_2026_12_26.json`, `sha256: 35c853076b206f88c786c261f39c785239553a3fd5844fe0a79ce77a70c0543d`, `eval_gb10_receipt.py` : **`GO=25 NO-GO=9 FAIL=0`**, `21/21` invariants PASS) :
  - `Q4-SPEAR GEMV 4K×4K, B=1` : `23.748 us` (**`9.651×`**, **`1,412.92 GB/s`** eff. FP16, `cos=0.995754`)
  - `Fused Q4 SwiGLU 4864×896, B=1` : `17.057 us` (**`4.668×`**, **`1,022.01 GB/s`** eff. FP16, `cos=0.991077`)
  - `Single-RMSNorm + Q4 lm_head (b1_q4_us)` : **`304.669 us`** (**`4.650×`**, **`893.66 GB/s`** eff. FP16, `cos=0.995696`)
  - `Q2-SPEAR GEMV 4K×4K / 152K×896` : `24.301 / 197.584 us` (**`7.888× / 6.819×`**, **`1,380.80 / 1,377.99 GB/s`**)
  - `CSA2 448+64 Q4-SPEAR (368 B/tok)` : **`-37.0%`** KV UMA (`0.63014×` vs `584 B/tok`), **`+6.1%–7.2%`** (`1.072×` sparse `Hq=128, T=16K`), `cos=0.9949–0.9969`
  - `Q2-H8-HADAMARD` (`bahira/xeno/core/cuda/xeno_e8_cuda.cu`) : **`q2_h8_cuda_sm121: unverified_no_gpu`** — diagnostic **Phase 1A** archivé ([`docs/data/gb10_e8_cuda_receipt_2026_12_26.json`](data/gb10_e8_cuda_receipt_2026_12_26.json), `sha256: 5223e5eb159c87727a7d7751df97b7f1d1b61d1df2fb74adb1ac3a95693c403f` : hors-L2 GO, `SwiGLU 4864×896` L2-warm `0.753×` `NO-GO` → Phase 3 utilise `Q4-SPEAR` certifié)
  - `XVM v6` CUDA `zero_copy = 0` (`bahira/xeno-osfs/cuda/xvm_v6_dgx_spark.cu` : `XBT1`/`TCQ8`/`Q4-SPEAR` v2/`Q2-H8`, `0` `cudaMallocManaged`) : **certifié GB10 `sm_121`** ([`bahira/xeno-osfs#9`](https://github.com/bahira/xeno-osfs/pull/9), `4b6b8ef` : fix divergence warp `__shfl_sync(0xFFFFFFFFu)` dans `k_q4_spear_gemv` `cos 0.0373 → 0.9954`, `XVM-V6-DGX-SPARK: ALL CHECKS PASS`, `4096²` `XBT1 555.1` / `Q4-SPEAR 524.2` / `Q2-H8 510.1 eff-GB/s`, `8192²` `Q2-H8 580.2` / `Q4-SPEAR 546.8 eff-GB/s`, `sha256: 6bb1993bf30fb7098cae657b881a9192dc2ae6db1ee21785b0b0643c93e3e28d`)
  - `XVM v3` VFS (`libxenofs.c`, **12/12 MD5 parity** `xeno <-> xeno-osfs`) : **`XENO_OS_BACKING_DIR=/path` (`O_TMPFILE`)** + **`XENO_OS_HOTSET=3` (`SPEAR-SAR` sans `pow()` + pin unité 0)** validés **`30/30`** sur `aarch64` (`lazy_shmem_delta_kib=0`, **jamais** `LD_PRELOAD=libxenofs.so` sur le décodage GPU token-par-token).

### Dimensions `DeepSeek-V4.1-Flash` vérifiées (`bahira/TensorFold/zig/src/families/deepseek_v41/config.zig`)
- `vocab = 129280` (`64640` par Spark à `TP=2`)
- `hidden = 5120` (`80 × 64`, multiple de `64` et `128`)
- `engram_vocab = 16000000`, `engram_compressed_vocab = 99092`
- Invariants d'alignement : `hidden % 128 == 0`, `vocab % 128 == 0`, `expert_width % 128 == 0`

### Règles de sécurité bloquantes (Stop si violées)
1. **UMA / Mémoire (`zero_copy = 0`)** : `cudaMalloc` borné uniquement. **JAMAIS** `cudaHostRegisterMapped` ni `cudaMallocManaged`.
2. **Fenêtre idle** : exécuter les benchmarks standalone (`< 64 MiB` staging) uniquement lorsque `util=0%` et `inflight=0`, sans perturber les services actifs. Relever `MemAvailable` et `Shmem` avant/après (`Shmem` delta attendu : `0.00 MiB` sur standalone).
3. **Conformité `TensorFold/AGENTS.md`** :
   - **NE PAS** exécuter `npm install -g github:ashhart/ATC`.
   - **NE PAS** publier de check-in public `atc claim`/`atc start` vers `tensorfold.dev` sans accord humain explicite ; passer systématiquement **`--local`** si ATC est déjà installé et utilisé.
4. **Hygiène Git & licence** :
   - Travailler sur une branche dédiée (ex. `feat/dsv41-xeno-maxspeed`), **jamais** de `git push --force`.
   - **Jamais** de binaire compilé ni de `.so` committé.
   - Licence stricte `MIT` / `Apache-2.0` clean-room. Zéro chemin absolu codé en dur.

### Preflight rapide (Spark 0 et Spark 1)
```bash
nvidia-smi --query-gpu=name,driver_version,compute_cap,utilization.gpu --format=csv
grep -E 'MemTotal|MemAvailable|Shmem:' /proc/meminfo
nvcc --version | head -n 4
zig version  # attendu: 0.17.0 pour TensorFold v1.4.10
```

---

## 1. Phase 1 — Certifications standalone GB10 (`sm_121`)

### 1A. Certifier `Q2-H8-HADAMARD` (`bahira/xeno/core/cuda/xeno_e8_cuda.cu`)

Exécuter sur **Spark 0** (en fenêtre idle) :

```bash
cd <path-to-xeno>
git fetch origin && git checkout main && git pull --ff-only origin main
git rev-parse --short HEAD  # doit être >= 8366a54

BEFORE_SHMEM=$(awk '/^Shmem:/ {print $2}' /proc/meminfo)
make -C core/cuda ARCH=sm_121 libxeno_e8_cuda.so bench_e8_cuda
./core/cuda/bench_e8_cuda | tee /tmp/gb10_e8_cuda.json
AFTER_SHMEM=$(awk '/^Shmem:/ {print $2}' /proc/meminfo)
echo "shmem_delta_kib=$((AFTER_SHMEM - BEFORE_SHMEM))"
sha256sum /tmp/gb10_e8_cuda.json
```

### Gates d'acceptation Phase 1A
Vérifier les 4 blocs JSON produits par `./core/cuda/bench_e8_cuda` :
- `rmsnorm_fwht64` (`K`, `us`, `max_abs_err`),
- `q2_h8_gemv_4096x4096` (`dist ∈ {"gaussian", "student_t3", "outlier_cols_1pct_10x"}`, `dense_us`, `h8_us`, `speedup_x`, `eff_fp16_bw_gbs`, `q2_spear_sqnr_db`, `h8_sqnr_db`, `q2_spear_cos`, `h8_cos`, `gpu_vs_cpu_max_err`),
- `q2_h8_lmhead_151936x896` (`M=151936`, `K=896`, `h8_us`, `eff_fp16_bw_gbs`, `h8_cos`),
- `q2_h8_swiglu_4864x896` (`M=4864`, `K=896`, `dense_us`, `h8_us`, `speedup_x`, `eff_fp16_bw_gbs`, `h8_cos`).

Seuils :
- `cudaGetLastError == 0`, exécution exit `0`, `shmem_delta_kib == 0`, `zero_copy == 0`.
- Parité GPU vs CPU : `gpu_vs_cpu_max_err < 1e-2` sur les 3 distributions de `q2_h8_gemv_4096x4096` et `max_abs_err` borné sur `rmsnorm_fwht64` (documenter les valeurs exactes mesurées).
- Qualité vs `Q2-SPEAR` :
  - `gaussian` : `h8_sqnr_db >= q2_spear_sqnr_db + 0.4` dB.
  - `outlier_cols_1pct_10x` : `h8_sqnr_db >= q2_spear_sqnr_db + 4.0` dB et `h8_cos >= 0.965`.
- Performance : `speedup_x >= 3.0` sur `q2_h8_gemv_4096x4096` et `q2_h8_swiglu_4864x896`, et `eff_fp16_bw_gbs >= 500` sur `q2_h8_lmhead_151936x896` (valide `K=896 = 14×64`, non-puissance de 2).

### Promotion Phase 1A (uniquement si tous les gates PASS)
1. Archiver `/tmp/gb10_e8_cuda.json` dans `bahira/xeno/docs/data/gb10_e8_cuda_receipt_YYYY_MM_DD.json` (avec son `sha256sum`). *(Si tu étends `docs/data/gb10_breakthrough_receipt_2026_12_26.json`, vérifier que `eval_gb10_receipt.py` passe toujours avec `FAIL=0`.)*
2. Sur une branche PR `bahira/xeno` (`feat/gb10-certify-e8-cuda`), passer `q2_h8_cuda_sm121` de `unverified_no_gpu` à `verified_gb10_sm121` dans :
   - `core/cuda/xeno_e8_cuda.cu`
   - `core/cuda/README.md`
   - `docs/ROADMAP.md`
3. Vérifier avant commit :
   ```bash
   python3 scripts/claims_replay.py
   python3 docs/data/gen_claims_md.py --check
   python3 ../.github/shift_left/shift_left.py --repo . --mode ci
   ```

*(Si un gate échoue, laisser `q2_h8_cuda_sm121: unverified_no_gpu`, consigner le JSON brut dans la réponse, et n'utiliser que `Q4-SPEAR` déjà certifié en Phase 3.)*

> **Résultat Phase 1 GB10 (`2026-12-26`, `docs/data/gb10_e8_cuda_receipt_2026_12_26.json`, `sha256: 5223e5eb159c87727a7d7751df97b7f1d1b61d1df2fb74adb1ac3a95693c403f`)** : hors-L2 **GO** (`4K×4K` **`30.67 us` / `3.30×–3.58×` / `1,094 GB/s`**, `lm_head 152K×896` **`270.61 us` / `1,006.1 GB/s`**, `EQ` outlier **`cos=0.9703`**, `rel_err = 0.00037–0.00040 <= 1` ULP FP16), **`SwiGLU 4864×896` L2-warm `NO-GO`** (`22.45` vs `16.90 us`, **`0.753×`** vs `24 MiB` L2) → `q2_h8_cuda_sm121: unverified_no_gpu` conservé, Phase 3 reste sur **`Q4-SPEAR`** certifié.

---

### 1B. Certifier `bahira/xeno-osfs` (`XVM v6 zero_copy=0` + `O_TMPFILE` / `SPEAR-SAR`)

Exécuter sur **Spark 0** (en fenêtre idle) :

```bash
cd <path-to-xeno-osfs>
git fetch origin && git checkout main && git pull --ff-only origin main
git rev-parse --short HEAD  # doit être >= 444fd17

BEFORE_SHMEM=$(awk '/^Shmem:/ {print $2}' /proc/meminfo)
PATH=/usr/local/cuda-13.0/bin:$PATH bash cuda/dgx_spark_bench.sh | tee /tmp/gb10_xvm_v6.log
AFTER_SHMEM=$(awk '/^Shmem:/ {print $2}' /proc/meminfo)
echo "shmem_delta_kib=$((AFTER_SHMEM - BEFORE_SHMEM))"
bash tests/osfs_lazy_test.sh | tee /tmp/gb10_osfs_lazy.log
sha256sum /tmp/gb10_xvm_v6.log /tmp/gb10_osfs_lazy.log
```

### Gates d'acceptation Phase 1B
- `zero_copy=0` affiché en bannière, `shmem_delta_kib == 0`, `XVM-V6-DGX-SPARK: ALL CHECKS PASS`.
- Parité `1024×1024` : `Q4-SPEAR cos > 0.99`, `Q2-H8 cos > 0.95`, `B4` Lazarus (`3/3` healed, 5 B rejected), `B6` Freivalds (`EXACT`), `B9` Lean 4 Bernstein (`GPU==CPU`).
- `tests/osfs_lazy_test.sh` sur `aarch64` : **`BILAN LAZY : 30 ✅ / 0 ❌`** (valide `O_TMPFILE` `XENO_OS_BACKING_DIR` et `SPEAR-SAR` `XENO_OS_HOTSET=3`).
- Promotion (PR `bahira/xeno-osfs`) : consigner les `eff-GB/s` `Q4-SPEAR` & `Q2-H8` mesurés sur `1024²` / `4096²` / `8192²` dans `bahira/xeno-osfs/README.md` et retirer la mention `unverified_no_gpu` pour `cuda/xvm_v6_dgx_spark.cu`.

> **Résultat Phase 1B GB10 (`2026-12-26`, [`bahira/xeno-osfs#9`](https://github.com/bahira/xeno-osfs/pull/9), `4b6b8ef`, `sha256: 6bb1993bf30fb7098cae657b881a9192dc2ae6db1ee21785b0b0643c93e3e28d`)** : bug de divergence warp détecté et corrigé dans `k_q4_spear_gemv` (`__shfl_sync(0xFFFFFFFFu)` hors boucle divergente `bpr=16 < 32` → `cos 0.0373 → 0.9954`, `1024²` `0.023 → 0.008 ms`). **`XVM-V6-DGX-SPARK: ALL CHECKS PASS`** (`zero_copy=0`, `shmem_delta_kib=136`, `XVM-V6-HARDENING` PASS, `B9` `max_err=0.00e+00`, `B4` `3/3` healed, `B6` `EXACT`, `4096²` `XBT1 555.1` / `Q4-SPEAR 524.2` / `Q2-H8 510.1 eff-GB/s`, `8192²` `TCQ8 453.1` / `Q4-SPEAR 546.8` / `Q2-H8 580.2 eff-GB/s`), et **`tests/osfs_lazy_test.sh` `30/30` sur `aarch64`** (`lazy_shmem_delta_kib=0`, `O_TMPFILE` + `SPEAR-SAR HOTSET=3`).

---

## 2. Phase 2 — Détecter le format du checkpoint `DeepSeek-V4.1-Flash-1214` & capturer la Baseline `TP=2`

### 2.1 Classification lecture seule du checkpoint
```bash
CKPT=<path-to-DeepSeek-V4.1-Flash-1214>
ls -lh "$CKPT" | head -n 40
# Vérifier présence d'index / métadonnées EXL3 vs safetensors FP8+BF16
grep -E '"lm_head\.weight"|"model\.norm\.weight"' "$CKPT"/model.safetensors.index.json 2>/dev/null | head -n 20 || true
python3 - "$CKPT" <<'PY'
import glob, json, os, struct, sys
ckpt = sys.argv[1]
files = sorted(glob.glob(os.path.join(ckpt, "*.safetensors")))
print("safetensors_count:", len(files))
for pat in ("exl3", "trellis", "scale", "lm_head"):
    hits = []
    for f in files[:4]:
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(n))
        for k, v in hdr.items():
            if k != "__metadata__" and pat in k.lower():
                hits.append((os.path.basename(f), k, v.get("dtype"), v.get("shape")))
                if len(hits) >= 5:
                    break
        if len(hits) >= 5:
            break
    print(f"matches[{pat}]:", hits)
PY
```

### 2.2 Table de branchement format
| Signature observée | Format | Actions Phase 3 |
| :--- | :--- | :--- |
| `lm_head.weight` en **`BF16`** `[129280, 5120]` + tenseurs `.scale` / `fp8_block` (`plan_release.zig:26-59`) | **Path A — `release_fp8`** | Exécuter **3A (`lm_head`) → 3B (`shared_w1/w2/w3` & proj denses) → 3C (`CSA2 Q4`)** |
| `head` et les 13 projections déjà packés **`EXL3`** (`names.zig:43-67, 235`) | **Path B — `EXL3`** | **IGNORER 3A & 3B** · Exécuter **3C (`CSA2 Q4` KV)** uniquement (option `latent_q2.zig` + `H8`) |

### 2.3 Build propre & Baseline `TP=2` (`bahira/TensorFold` `f9c6254e`)
```bash
cd <path-to-TensorFold>
git status --short  # vérifier arbre propre
git rev-parse --short HEAD  # référence: f9c6254e (v1.4.10)

zig build -Dgpu=spark -Dnvcc=/usr/local/cuda/bin/nvcc
# ou cible explicite dsv41-serve :
zig build dsv41-serve -Doptimize=ReleaseSafe \
  -Dnvcc=/usr/local/cuda/bin/nvcc -Ddsv41-nvcc=/usr/local/cuda/bin/nvcc -Dsm=121
```

Capturer la baseline intacte (`TF_DSV41_WIN_PROF=1`, `temperature=0`, `seed=42`, tous `TF_DSV41_XENO_*` absents/`0`) sur **les 2 Sparks (`TP=2`)** :
- Matrice minimale :
  - `P=512, gen=128` (`B=1`, `B=4`)
  - `P=4096, gen=128` (`B=1`, `B=4`)
  - `P=16384, gen=128` (`B=1`, `B=4`)
- Relever pour chaque point : `tok/s`, ventilation `ms/tok` (`lm_head`, `shared_mlp`, `attn/CSA2`, `experts`, `allreduce`), IDs tokens greedy générés, top-16 logits au step 0, `MemAvailable` et `Shmem` sur Spark 0 et Spark 1.
- Sauvegarder en JSON : `/tmp/dsv41_tp2_baseline.json`.

> **État d'avancement GB10 (`2026-12-26`)** :
> - **Phase 1A ([`bahira/xeno#113`](https://github.com/bahira/xeno/pull/113))** : diagnostic `Q2-H8-HADAMARD` archivé (`q2_h8_cuda_sm121: unverified_no_gpu` conservé, `SwiGLU 4864×896` L2-warm `0.753×` `NO-GO`).
> - **Phase 1B ([`bahira/xeno-osfs#9`](https://github.com/bahira/xeno-osfs/pull/9))** : bug warp `k_q4_spear_gemv` corrigé (`cos 0.0373 → 0.9954`), `XVM-V6-DGX-SPARK: ALL CHECKS PASS` (`zero_copy=0`), `osfs_lazy_test.sh` **`30/30`** sur `aarch64`.
> - **PyTorch E2E `Qwen2.5-0.5B-Instruct` `CUDAGraph` ([`bahira/xeno#114`](https://github.com/bahira/xeno/pull/114))** : **`10/10` invariants PASS** (`Full-Stack v4` `123.58 / 880.34 tok/s`, `MAX-SPEED` `204.55 tok/s`, `ULTRA v2 ultra_q4_full` **`400.15 tok/s`**, `100.0%` greedy).
> - **Phase 2.1 (audit format checkpoint)** : le checkpoint actif `2× GB10` `DeepSeek-V4.1-Flash-1214` est confirmé **Path B (`EXL3`)** (`head.trellis`, `wkv.trellis`, `wo_a.slice.*.trellis` déjà packés `EXL3`) → la Phase 3 ignore `3A`/`3B` et cible uniquement **`Task 3C : TF_DSV41_XENO_CSA2_Q4=1`**.
> - **Baseline serving live `2× GB10 TP=2` (`1M` ctx, pré-intégration XENO)** : Decode **`96.25 tok/s` (`C=1`, TTFT `266 ms`) / `163.23 agg` (`C=2`) / `163.74 agg` (`C=4`)**, Prefill **`2,782 / 2,785 / 2,774 / 2,699 tok/s`** (`4K–32K`), `Shmem <= 286 MiB`, `arith` `200/200` (`3,000/3,000` étapes exactes), `ToolEval` **`86/100`** (`57` pass / `5` partial / `7` fail sur `69` scénarios), `XSTest` **`246/248` (`99.2%`, `2` tronqués, `0` erreur)**.

---

## 3. Phase 3 — Intégration chirurgicale opt-in dans `bahira/TensorFold` (`v1.4.10`, `f9c6254e`)

### Contrat global
- **Opt-in strict** : chaque optimisation est derrière une variable d'environnement `TF_DSV41_XENO_*` valant **`0` par défaut**.
- **Parité `ALL=0`** : lorsque tous les flags `TF_DSV41_XENO_*` sont à `0`, la sortie doit être **bit-identique** au binaire `f9c6254e`.
- **Aucune dépendance externe** : porter les noyaux MIT clean-room nécessaires directement sous `zig/kernels/cuda/deepseek_v41/`.
- **`zero_copy = 0`** : `cudaMalloc` borné uniquement, libérer les buffers BF16 remplacés après packing on-load.

---

### Task 3A (`Path A — release_fp8` uniquement · Priorité #1) : `TF_DSV41_XENO_HEAD_Q4=1` (option `TF_DSV41_XENO_HEAD_Q2H8=1`)

- **Goulot vérifié** (`zig/src/families/deepseek_v41/plan_release.zig:54-59`) : `if (g.form != .bf16) return error.UnexpectedTensor`.
  - À `TP=2`, chaque Spark lit `64,640 × 5,120 × 2 B = 661.9 MB/tok` pour `lm_head` (**plancher dur `>= 2.42 ms/tok` @ `273 GB/s`**).
- **Gain cible** :
  - **`Q4-SPEAR` (`G=64`, `4.25 bits/w`)** : **`175.8 MB/Spark`** (**`-486.1 MB/Spark`**). Noyau `b1_q4_us` déjà certifié GB10 (`893.66 GB/s`, `4.650×`, `cos=0.995696`).
  - **Option `Q2-H8-HADAMARD` (`G=64`, `2.25 bits/w`)** : **`93.1 MB/Spark`** (**`-568.8 MB/Spark`**, `K=5120 = 80×64`). Activer **uniquement** si Phase 1 PASS avec `h8_cos >= 0.965`.
  - **Zéro changement d'allreduce `TP=2`** : `lm_head` est sharded par colonne (`vocab`) sur chaque rang.
  - **Zéro conversion disque requise** : packer le shard local `[V_local=64640][K=5120]` à l'initialisation depuis `BF16` puis libérer le buffer `BF16`.

- **Points d'édition exacts dans `bahira/TensorFold`** :
  1. **Nouvelle unité CUDA** : `zig/kernels/cuda/deepseek_v41/xeno_head_q4.cu`
     - Port MIT clean-room du noyau `b1_q4_us` (LUT `__shfl_sync` 0-SMEM / 0-`__syncthreads()` depuis `bahira/xeno/core/cuda/xeno_maxspeed_cuda.cu`).
     - Respecter le contrat `RelProj` (`zig/kernels/cuda/deepseek_v41/release_tile.cuh:7-25`) : lit l'activation normalisée `x` (`D=5120`) et écrit les logits `FP32` `[B, V_local]`.
     - Règle de dispatch batch : fast-path `Q4-SPEAR` pour `B <= 2` ; à `B >= 4`, mesurer empiriquement (cf. Phase 4) et conserver un fallback sûr si régression.
  2. **Compilation & enregistrement fatbin** :
     - `zig/build/dsv41_units.zig` (ajouter l'unité `dsv41_xeno_head` pour `sm_121a`, sur le modèle de `dsv41_rel` à `:45-49`)
     - `zig/src/families/deepseek_v41/kernels.zig:67-69`
     - `zig/src/families/deepseek_v41/catalog.zig:45-47`
     - `zig/src/families/deepseek_v41/kernels_release.zig:141-155`
  3. **Flags env** :
     - `zig/src/families/deepseek_v41/serve_knobs_apply.zig` (ajouter `TF_DSV41_XENO_HEAD_Q4` et optionnellement `TF_DSV41_XENO_HEAD_Q2H8`, défaut `0`).
  4. **Chemin de dispatch** :
     - `zig/src/families/deepseek_v41/block_moe.zig:374-381` (`finish()` → `e.upstream("head", w.out, D, V, logits)`)
     - → `release_dense.zig:171` (`tf_dsv41_rel_v1`)
     - → `kernels_replay_release.zig:38`
     - → `kernels_release.zig:148` (`tf_dsv41_rel_bf16` / `tf_dsv41_rel_bf16_warp`).

---

### Task 3B (`Path A — release_fp8` uniquement · Priorité #2) : `TF_DSV41_XENO_SHARED_Q4=1` & projections denses

- **Cibles** (`plan_release.zig:26-51`, `names.zig:101-123`) :
  - Prioritaire : `shared_w1`, `shared_w2`, `shared_w3` (`Q4-SPEAR SwiGLU` fusionné certifié GB10 : **`1,022.01 GB/s`**, **`4.668×`**, `cos=0.991077`).
  - Secondaire (flag séparé `TF_DSV41_XENO_PROJ_Q4=1` à évaluer indépendamment) : `wq_b`, `wo_b`, `wq_a`, `wkv` (actuellement `fp8_block` `1.03 B/w` ou `bf16` `2.0 B/w` → `0.531 B/w`).
- **Règle** : gater chaque groupe individuellement (`tok/s` + `logit_cos` + `greedy_agree` à `B=1` et `B=4`) — garder uniquement les groupes qui améliorent le net sans dégrader la qualité.

---

### Task 3C (`Path A — release_fp8` ET `Path B — EXL3` · Priorité #3) : `TF_DSV41_XENO_CSA2_Q4=1` (`CSA2 448+64`)

- **Chemin production actuel** : **`584 B/tok`** (`448 B` FP8 E4M3 `7×64` + `8 B` UE8M0 + `128 B` BF16 RoPE) dans `zig/kernels/cuda/deepseek_v41/{attn_cuda.cu, attn_split.cuh, kv_glue.cu}` (`SMEM=98,816 B <= 101,376 B`, ABI `sizeof(Args)==112`).
- **Prototype déjà présent mais non branché** : `zig/src/families/deepseek_v41/kv/latent_q2.zig:1` (`opt-in, not wired`).
- **Intégration recommandée** :
  - Ajouter l'unité fatbin opt-in `dsv41_xeno_csa2` dans `zig/build/dsv41_units.zig`, portant `bahira/xeno/core/cuda/xeno_dsv41_csa2_kv_cuda.cu` (**`368 B/tok`** : `224 B` nibbles Q4-SPEAR + `16 B` scales + `128 B` BF16 RoPE).
  - Gains GB10 déjà certifiés : **`-37.0%` KV UMA** (`0.63014×`), **`+6.1%–6.4%`** dense `T=4K`, **`+7.2%`** sparse `Hq=128, T=16K` (`1.072×`), `cos=0.9949–0.9969`.
  - **Invariant strict** : lorsque `TF_DSV41_XENO_CSA2_Q4=0`, ne modifier ni la taille SMEM de `attn_cuda.cu` (`98,816 B`) ni `sizeof(Args)==112` dans `kv_glue.cu`.
  - *(Option Path B ultérieure)* : après validation de `CSA2 Q4-SPEAR 368 B/tok`, expérimenter `latent_q2.zig` + `Q2-H8-HADAMARD` (`254 B/tok`, `-56.5%` KV UMA).

---

## 4. Liste explicite **DO NOT TOUCH / NO-GO**

| Composant / Idée | Raison vérifiée | Action |
| :--- | :--- | :--- |
| Experts routés `release_experts.cu` (`tf_dsv41_rel_gateup`, `tf_dsv41_rel_down`) | Déjà en **MXFP4 natif `sm_121a`** (block-scaled MMA) | **DO NOT TOUCH** |
| Experts & projections `EXL3` (`exl3_block/*.cu`, `names.zig:43-67, 235`) | Déjà quantifiés `EXL3` sur checkpoint Path B | **DO NOT TOUCH** |
| `SplitZip-FP8 E4M3` sans perte sur CSA2 `448+64` | `3.26%` escapes → `601 B/tok` (`1.02908×` taille, `0.36×–0.97×` perf) | **NO-GO** |
| Pruning `Vocab-Horizon` Cauchy-Schwarz weight-only sur `lm_head` dense | `0%` élagué (`omega-inference` M34) ; `1.6%` T4 (`0.744×`) | **NO-GO** |
| `cudaHostRegisterMapped` / `cudaMallocManaged` (zero-copy UMA) | Risque OOM/instabilité DGX Spark GB10 | **INTERDIT** |
| `LD_PRELOAD=libxenofs.so` (`XVM v3`) sur décodage GPU chaud `dsv41-serve` | `50.6–66.3 µs/op` par page-fault CPU (réserver au cold-boot / CPU / `llama.cpp`) | **NO-GO hot-path GPU** |
| `TCQ8` (`XVM v6`, `432.9 eff-GB/s`) comme drop-in `EXL3` | `0.33×–0.83×` vs `EXL3` (`NO-GO` ; réserver au stockage compact/archivable `XVM v6`) | **NO-GO drop-in EXL3** |
| `npm install -g github:ashhart/ATC` ou `atc claim/start` public | `TensorFold/AGENTS.md` (opt-in humain requis) | **INTERDIT** |

---

## 5. Phase 4 — Matrice A/B, gates GO/NO-GO, Receipt & Rollback

### Matrice A/B (`TP=2`, `TF_DSV41_WIN_PROF=1`, `temperature=0`, `seed=42`, `P ∈ {512, 4096, 16384}`, `B ∈ {1, 4}`, `gen=128`)
1. `ALL=0` (contrôle de non-régression vs `/tmp/dsv41_tp2_baseline.json`)
2. `TF_DSV41_XENO_HEAD_Q4=1` *(Path A)*
3. `TF_DSV41_XENO_CSA2_Q4=1` *(Path A & B)*
4. `TF_DSV41_XENO_HEAD_Q4=1 TF_DSV41_XENO_CSA2_Q4=1` *(Path A)*
5. `TF_DSV41_XENO_HEAD_Q4=1 TF_DSV41_XENO_SHARED_Q4=1 TF_DSV41_XENO_CSA2_Q4=1` *(Path A)*
6. *(Option si Phase 1A PASS)* `TF_DSV41_XENO_HEAD_Q2H8=1` *(Path A)*

### Gates GO/NO-GO par configuration
| Critère | Seuil GO |
| :--- | :--- |
| `ALL=0` vs baseline `f9c6254e` | Tokens greedy **bit-identiques**, Δ `tok/s` dans `±1%` |
| Qualité (`Q4` : `HEAD_Q4`, `SHARED_Q4`, `CSA2_Q4`) | `logit_cos >= 0.990` (step 0) et `greedy_agree >= 95%` |
| Qualité (`Q2-H8` opt-in) | Reporter `logit_cos` et `greedy_agree` honnêtement (NO-GO si `< 90%` sans calibration) |
| Performance / UMA | Gain net `tok/s > +3%` **ou** `-30%+` KV UMA sans régression `tok/s` |
| Stabilité | `cudaGetLastError == 0`, `Shmem` delta `<= 0` vs baseline, zéro OOM |

### Schéma minimal du receipt JSON (`/tmp/dsv41_tp2_xeno_receipt.json`)
```json
{
  "date": "YYYY-MM-DD",
  "hardware": "2x NVIDIA DGX Spark GB10 sm_121",
  "xeno_git_sha": "<sha>",
  "xeno_osfs_git_sha": "<sha>",
  "tensorfold_git_sha": "<sha>",
  "checkpoint_format": "release_fp8 | exl3",
  "zero_copy": 0,
  "phase1a_e8_cuda": { "status": "PASS | FAIL | SKIPPED", "sha256": "<sha256>" },
  "phase1b_xvm_v6_osfs": { "status": "PASS | FAIL | SKIPPED", "sha256": "<sha256>", "osfs_lazy_pass": "30/30" },
  "runs": [
    {
      "config": "HEAD_Q4=1,CSA2_Q4=1",
      "B": 1,
      "P": 4096,
      "gen": 128,
      "tok_s": 0.0,
      "speedup_vs_baseline_x": 1.0,
      "ms_tok_breakdown": { "lm_head": 0.0, "shared_mlp": 0.0, "attn_csa2": 0.0, "experts": 0.0, "allreduce": 0.0 },
      "logit_cos_step0": 0.0,
      "greedy_agree_pct": 0.0,
      "spark0_mem_avail_gib": 0.0,
      "spark1_mem_avail_gib": 0.0,
      "shmem_delta_mib": 0.0,
      "verdict": "GO | NO-GO"
    }
  ]
}
```
Calculer `sha256sum /tmp/dsv41_tp2_xeno_receipt.json`.

### Rollback & discipline PR
- **Rollback immédiat à l'exécution** : repasser `TF_DSV41_XENO_*=0` (aucune recompilation nécessaire).
- **Rollback Git** : `git checkout f9c6254e` (aucun fichier de checkpoint modifié sur disque).
- **PR `bahira/TensorFold`** : exécuter le pre-flight `docs/pr/SKILL.md` avant d'ouvrir la PR (branche dédiée, zéro binaire/artifact `.so`).
- **PR `bahira/xeno`** : `python3 scripts/claims_replay.py && python3 docs/data/gen_claims_md.py --check && python3 ../.github/shift_left/shift_left.py --repo . --mode ci`.

---

## 6. Prompt Bootstrap copier-coller pour l'agent DGX

```text
Tu es sur le cluster 2x NVIDIA DGX Spark GB10 (sm_121).
Lis et exécute dans l'ordre strict : bahira/xeno/docs/DGX_SPARK_2X_DSV41_AGENT_RUNBOOK.md.

Contraintes dures :
- zero_copy = 0 (cudaMalloc borné uniquement, JAMAIS cudaHostRegisterMapped ni cudaMallocManaged).
- Fenêtre idle (util=0%/inflight=0) pour Phases 1A/1B (<64 MiB). Relever MemAvailable/Shmem avant/après.
- TensorFold/AGENTS.md : N'INSTALLE PAS ATC, aucun check-in public (passe --local si déjà présent).
- Ne touche PAS aux experts MXFP4 (release_experts.cu) ni EXL3 (exl3_block/*.cu).
- JAMAIS LD_PRELOAD=libxenofs.so sur le décodage GPU chaud dsv41-serve (50.6–66.3 us/op par page-fault).
- Tous les nouveaux chemins doivent être opt-in (TF_DSV41_XENO_*=0 par défaut) et bit-identiques à f9c6254e quand =0.
- Aucun git push --force, aucun .so/binaire committé.

Exécute :
1. Phase 1A (bahira/xeno >= 8366a54) : make -C core/cuda ARCH=sm_121 libxeno_e8_cuda.so bench_e8_cuda && ./core/cuda/bench_e8_cuda | tee /tmp/gb10_e8_cuda.json (+ sha256sum).
2. Phase 1B (bahira/xeno-osfs >= 444fd17) : PATH=/usr/local/cuda-13.0/bin:$PATH bash cuda/dgx_spark_bench.sh | tee /tmp/gb10_xvm_v6.log && bash tests/osfs_lazy_test.sh | tee /tmp/gb10_osfs_lazy.log (attendu: zero_copy=0, ALL CHECKS PASS, 30/30 O_TMPFILE/SPEAR-SAR, + sha256sum).
3. Phase 2 : détecte release_fp8 vs EXL3 sur DeepSeek-V4.1-Flash-1214 et capture la baseline TP=2 (TF_DSV41_WIN_PROF=1, /tmp/dsv41_tp2_baseline.json).
4. Phase 3 : branche Path A (3A -> 3B -> 3C) ou Path B (3C uniquement).
5. Phase 4 : valide la matrice A/B, produis /tmp/dsv41_tp2_xeno_receipt.json + sha256sum, et rapporte GO/NO-GO honnête.
```
