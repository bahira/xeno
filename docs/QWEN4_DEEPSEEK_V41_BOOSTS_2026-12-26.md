# Qwen4-35B-A3B & DeepSeek-V4.1-Flash — Plan d'Accélération GPU XENO (`sm_75` / `sm_121`)

Date : `2026-12-26` · Licence : `MIT` · Base runtime : **`TensorFold v1.4.10`** (`32e087d24c`, Zig `0.17.0`, fatbins embarqués `sm_80`/`sm_86`/`sm_110`/`sm_120`/`sm_121`, fork `bahira/TensorFold` synchronisé sur `f9c6254e`) · Cibles : **Tesla T4 (`sm_75`)** & **DGX Spark GB10 (`sm_121`)**

> **Statut d'honnêteté :** Les noyaux CUDA XENO v1/v2, Full-Stack v4 (`xeno_cuda_attend_gqa_splitk_vec_f16` + auto-gate `Vocab-Horizon`), [`core/cuda/xeno_deltanet_cuda.cu`](../core/cuda/xeno_deltanet_cuda.cu), [`core/cuda/xeno_mla_zipkv_cuda.cu`](../core/cuda/xeno_mla_zipkv_cuda.cu) et [`core/cuda/xeno_maxspeed_cuda.cu`](../core/cuda/xeno_maxspeed_cuda.cu) (MAX-SPEED + ULTRA-SPEED v1/v2 Turbo) sont **`verified_t4_sm75`** ([`docs/data/t4_breakthrough_receipt_2026_12_26.json`](data/t4_breakthrough_receipt_2026_12_26.json)) **et tous leurs noyaux standalone C++/CUDA (incl. ULTRA-SPEED v2 Turbo et [`core/cuda/xeno_dsv41_csa2_kv_cuda.cu`](../core/cuda/xeno_dsv41_csa2_kv_cuda.cu)) ainsi que les benchmarks PyTorch E2E `Qwen2.5-0.5B-Instruct` `CUDAGraph` sont désormais `verified_gb10_sm121`** (standalone : `21/21` invariants PASS, `eval_gb10_receipt.py` **`GO=25 NO-GO=9 FAIL=0`**, [`docs/data/gb10_breakthrough_receipt_2026_12_26.json`](data/gb10_breakthrough_receipt_2026_12_26.json), `sha256: 35c853076b206f88c786c261f39c785239553a3fd5844fe0a79ce77a70c0543d` ; **E2E PyTorch `CUDAGraph` : `10/10` invariants PASS**, [`docs/data/gb10_e2e_qwen_receipt_2026_12_26.json`](data/gb10_e2e_qwen_receipt_2026_12_26.json), `sha256: 13426dbf594d4a2a9dda7ee314fbb9e1654e710c45c3436e817cbbe7dd713239`, `ultra_v2_gb10_sm121: verified_gb10_sm121`). **`q2_h8_cuda_sm121`** ([`core/cuda/xeno_e8_cuda.cu`](../core/cuda/xeno_e8_cuda.cu)) reste **`unverified_no_gpu`** (`zero_copy = 0`, `cudaMalloc` borné uniquement).

---

## 0. Déjà natif dans `TensorFold v1.4.10` (ne pas dupliquer)

Depuis `v1.4.10` (`ashhart/TensorFold`, 152 PRs depuis `v1.4.9`, migration Zig `0.17.0` complète — `src/tensorfold/` Python supprimé, archivé sur `bahira/TensorFold:archive/superspear-pre-v1.4.10` à `28e5c707`), les composants suivants sont **déjà livrés nativement** :

- **Qwen4 CUDA (`sm_120`/`sm_121`)** :
  - `zig/kernels/cuda/qwen4_gdn.cu` (`qwen4_gdn_chain`, `1024` threads/CTA, état registres `s[4][4]`).
  - `zig/kernels/cuda/qwen4_gdn_m1.cuh` (graphe CUDA `M=1` 0-ULP ; receipt RTX 5090 `docs/receipts/qwen4-cuda-m1-graph/perf-receipt.json` : **`+2.964%`**, `84.643 -> 87.152 tok/s`).
  - `zig/kernels/cuda/qwen4_dflash2.cu`, `qwen4_paged_attn.cu`, serving **Qwen4 CUDA UTQ**, `TF_QWEN4_AGG_PREFILL=1` (expérimental, jusqu'à 16 prompts concurrents).
- **DeepSeek-V4.1 CUDA (`sm_121`)** :
  - Binaire natif `tensorfold-dsv41` (`zig build dsv41-serve -Doptimize=ReleaseSafe -Dsm=121`).
  - `zig/kernels/cuda/deepseek_v41/{attn_cuda.cu, attn_split.cuh, kv_glue.cu}` : `c_KV` **FP8 E4M3 + échelles UE8M0 par bloc** + cluster Split-K (`TF_DSV41_ATTN_SPLIT=1|4`), `TF_DSV41_PREPARED_ONLY=1`, prototype host `latent_q2` FWHT-256 (`zig/build/dsv41_latent_q2.zig`).
- **Codec KV sans perte host/wire** :
  - `zig/src/core/kv_compress_lossless/{root,frame,codec,exp_pack,bundle}.zig` : Huffman 12-bit `exp_plane_pack` + `byte_plane_rle` + SHA-256 (**host/wire uniquement — non fusionné dans l'attention CUDA**).
- **Runtime & plateforme** :
  - Prompt-Cache O(1) COW Forks (`#11733`, primitive interne).
  - Hibernation agent `.tfsnap` (`#11720`/`#11756`, scope actuel : runner CPU dense GGUF ; GPU/CUDA prévu en `v1.5.0`).
  - Zero-Lossy CI Gate (`#11693`), librairie format `.tfimage` (`#11745`, non branchée en `1.4.10`), archives `-myelin` opt-in (`zero-Myelin` par défaut).

### Valeur incrémentale XENO au-dessus de `TensorFold v1.4.10`

1. **`XNT1 mode 3 (v7e4)`** (`-33.6%` BF16 lossless, `40.3 s` boot) & **`XNF8` Engram** (`-36.81 GB`, `11.87×` MT NEON) + **`O_TMPFILE`** (`-97.5%` Shmem).
2. **Décodage GPU sans perte fusionné en registres dans l'attention CUDA (`SplitZip-12b` BF16 & `FP8 E5M2`)** : largeur fixe à accès aléatoire côté GPU (vs Huffman host-only de `kv_compress_lossless`), et **`c_KV` BF16 strictement sans perte (`memcmp == 0`, `0.75041×` `c_KV` / `0.77814×` combiné + `G_TILE=8`, `max_abs_err = 0.0`)** (vs quantification lossy FP8 E4M3 de `dsv41/kv_glue.cu`), plus `FP8 E5M2` lossless (`84.372 GB/s` vérifié T4).
3. **Boîtes englobantes sound `576-d` (`PAGE=16`, `0` violations)** & élagage sub-page Higham (`core/xeno_ds41_jewels.h`) pour contextes `128K–1M`.
4. **`DeltaNetStateVault` XOR-delta GPU auto-inverse** (`xeno_cuda_deltanet_state_xor_u32`, `0` diffs vérifié T4) pour diffs compacts `.tfsnap` / COW (`xeno_deltanet_cuda.cu` reste une référence standalone MIT C-ABI / PyTorch et **ne remplace pas** `qwen4_gdn.cu` dans `TensorFold v1.4.10`).
5. **`DS41 Jewels`** (`MoE-TETRIS`, `Dinkelbach Dynamic-K`, `Higham`).

---

## 1. Matrice de transférabilité vers Qwen4-35B-A3B & DeepSeek-V4.1-Flash (`TensorFold v1.4.10`)

| Primitive / Boost XENO | Qwen4-35B-A3B (`hybrid GatedDeltaNet + GQA + MoE`, `TensorFold v1.4.10`, `sm_121`) | DeepSeek-V4.1-Flash (`MLA c_KV + MoE + Engram + mtp-native`, `sm_121`) | État |
| :--- | :--- | :--- | :--- |
| **`XNT1 mode 3 v7e4` (poids sans perte)** | **Déjà en prod** (receipt historique `1.3.8` : `75.45 GB`, `-33.6%`, `40.3 s` boot, `448.75 tok/s @ x8`, `512K` ctx, `47.4 GiB` KV pool) | **Déjà en prod** (`One-Spark` `75.17 tok/s @ C=4`, `2× Sparks TP=2` `97.55 tok/s @ C=4`) | En prod (repos `Levier-IA/*`) |
| **`XNF8` Engram + `O_TMPFILE`** | N/A (pas d'Engram) | **Déjà en prod** (`-36.81 GB` / `11.87×` MT NEON, `-97.5%` Shmem) | En prod (repos `Levier-IA/*`) |
| **`GatedDeltaNet` `verify_chunk` CUDA** | **Natif dans `v1.4.10`** (`qwen4_gdn.cu` + `qwen4_gdn_m1.cuh`) ; réf XENO standalone **`2.337×–3.667×`** T4 / **`2.546×–4.021×`** GB10 (`744.1–1,173.6 GB/s`, `err <= 3.58e-07`) | N/A (pas de couches DeltaNet) | **`verified_t4_sm75`** & **`verified_gb10_sm121`** ([`xeno_deltanet_cuda.cu`](../core/cuda/xeno_deltanet_cuda.cu)) |
| **`DeltaNetStateVault` XOR-delta GPU** | **Fort ROI** (diffs bit-exact auto-inverses `0` diffs T4 & GB10 pour `.tfsnap` / COW / rollback spéculatif `MTP + DFlash2`) | N/A | **`verified_t4_sm75`** & **`verified_gb10_sm121`** |
| **Absorbed MLA `c_KV` `SplitZip-12b` + `G_TILE=8` Split-K** | N/A (GQA standard) | **DeepSeek-V3 `512+64`** (`memcmp == 0`, `0.75041×` / `0.77814×`, `err = 0.0`, GB10 `0.979×–1.026×`) — *voir §6 pour CSA2 `448+64`* | **`verified_t4_sm75`** & **`verified_gb10_sm121`** ([`xeno_mla_zipkv_cuda.cu`](../core/cuda/xeno_mla_zipkv_cuda.cu)) |
| **Boîtes englobantes combinées `576-d` (`PAGE=16`)** | — (sur GQA via `xeno_zipkv_cuda_bridge.cu`, `0` violations T4) | **Fort ROI long contexte (`128K–1M`)** (`0` violations T4 & GB10 ; `0.0%` élagué sur données isotropes) | **`verified_t4_sm75`** & **`verified_gb10_sm121`** |
| **GQA `SplitZip-12b` + `attend_auto()` (`per-Hq` vec / `shared-Hkv` vec)** | **Fort ROI** sur les couches GQA (`64K–512K`, `−25%` VRAM KV lossless fusionné GPU, **`3.01×–3.41×` `B=1` & `2.75×` `B=8` E2E T4 Graph v4** ; **GB10 Graph v4 : `1.097×–1.352×`, `105.50–123.58` `B=1` & `880.34 tok/s` `B=8`**, exact `64/64` & `384/384`) | Remplacé par MLA/CSA2 ci-dessus | **`verified_t4_sm75`** & **`verified_gb10_sm121`** |
| **`CUDAGraph` (`stream_ptr` + `d_cur_seq`)** | **Natif `v1.4.10`** (`M=1` 0-ULP) + noyaux XENO stream-explicites | **Oui** (`append_ckv` + incrément `d_cur_seq` dans un noyau 1-thread race-free + `attend_splitk`) | Vérifié T4 |
| **`DFlash2` / `MTP` exact tree** | **Natif `v1.4.10`** (`qwen4_dflash2.cu`) + réf C99 XENO | **Fort ROI** (`C=1` combiné avec `mtp-native` déjà présent dans le shard) | C99 CPU vérifié ([`core/xeno_dflash_tree.h`](../core/xeno_dflash_tree.h)) ; port CUDA DS4.1 à planifier |
| **`DS41 Jewels` (`MoE-TETRIS`, `Dinkelbach Dynamic-K`, `Higham`)** | Partiel (`Dinkelbach Dynamic-K` sur MoE/spec) | **Fort ROI** (union d'affinité MoE 384-bit + Dynamic-K causal + pruning sub-page certifié) | C99 CPU vérifié ([`core/xeno_ds41_jewels.h`](../core/xeno_ds41_jewels.h)) ; port CUDA à planifier |
| **`Vocab-Horizon` 1-stage L2-ball (`TILE=64`)** | **Auto-gaté / Exclu par défaut** | **Auto-gaté / Exclu par défaut** | **T4 Receipt `(6)`** : `1.60%–1.63%` élagué (`0.744×` `B=1`, `0.096×` `B=8` vs cuBLAS FP16) |
| **`Holder-KV` cutoff fixe `20.0`** | **Désactivé par défaut** (`cutoff=0` exact) | **Configurable** (ex. `14.0` sur long ctx) | **T4 Receipt `(6)`** : `0.0%` élagué sur données isotropes |
| **`cudaHostRegisterMapped` (zero-copy)** | **INTERDIT (`zero_copy = 0`)** | **INTERDIT (`zero_copy = 0`)** | Contrainte matérielle DGX Spark GB10 |

---

## 2. Architecture des nouveaux noyaux CUDA

### A. Qwen4-35B-A3B — [`core/cuda/xeno_deltanet_cuda.cu`](../core/cuda/xeno_deltanet_cuda.cu)

Référence standalone MIT C-ABI / PyTorch à parité mathématique exacte avec [`core/xeno_deltanet.h`](../core/xeno_deltanet.h) (`Qwen3_5GatedDeltaNet` + `Qwen3_5RMSNorm(1+w)`). *(Dans `TensorFold v1.4.10`, le chemin de production reste `zig/kernels/cuda/qwen4_gdn.cu` + `qwen4_gdn_m1.cuh`.)*

- **`xeno_dn_conv1d_silu_chunk_kernel`** : `grid=((D_conv + 255) / 256, B)`, `block=256`. Chemin rapide registres pour `L_conv <= 8`, fallback générique pour `L_conv > 8`.
- **`xeno_dn_verify_chunk_reg_kernel<DK_FIXED>`** (`DK_FIXED ∈ {64, 128}`, `Dv <= 128`) : `grid=(Hv, B)`, `block=128` (4 warps). Colonne `j` de `S_h[DK_FIXED, Dv]` résidente en registres sur tous les `K` tokens (`1` read + `1` write HBM d'état par chunk, `< 1.2 KiB` SMEM statique).
- **`xeno_dn_verify_chunk_generic_kernel`**, **`xeno_dn_rmsnorm_1pw_kernel`**, **`xeno_dn_state_xor_u32_kernel`**.

### B. DeepSeek-V4.1-Flash — [`core/cuda/xeno_mla_zipkv_cuda.cu`](../core/cuda/xeno_mla_zipkv_cuda.cu)

Optimisé pour le cache **MLA absorbé** (`Hkv = 1`, `c_KV` `d_c = 512` BF16 + `k_pe` `d_rope = 64` BF16) en complément **strictement sans perte (`memcmp == 0`)** du chemin FP8 E4M3 de `TensorFold v1.4.10` (`dsv41/kv_glue.cu`) :

- **`1,152 B → 896 B/token`** (+ escapes rares `< 0.2%`, `5 B/escape`) → **`0.75041×` sur `c_KV`**, **`0.77814×` combiné** (`-256 MB/couche` à `1M` tokens).
- **`xeno_mla_append_ckv_bf16_kernel`** : escapes strictement croissants sans `atomicAdd` global (`__ballot_sync` + `__popc` + prefix-sum partagé 4 warps), boîtes FP32 `576-d` (`PAGE=16`), incrément `d_cur_seq` isolé dans `xeno_mla_inc_cur_seq_kernel<<<1, 1>>>`.
- **`xeno_mla_attend_absorbed_splitk_kernel`** : `G_TILE = 8` partagé (`1` décompression `c_KV` pour `8` têtes `Hq`, `< 3 KiB` SMEM), pruning page-box actif uniquement si toutes les têtes actives du tile respectent le cutoff + `l_run > 0.0f`.
- **`xeno_mla_attend_reduce_kernel`** : combinaison log-sum-exp exacte.

---

## 3. Installation `TensorFold v1.4.10`, compilation & intégration (`sm_75` / `sm_121`)

```bash
# Release Linux ARM64 (DGX Spark GB10 sm_121) — zero-Myelin par défaut
V=1.4.10
PLATFORM=linux-aarch64
curl -fLO https://github.com/ashhart/TensorFold/releases/download/v$V/tensorfold-$V-$PLATFORM.tar.gz
curl -fLO https://github.com/ashhart/TensorFold/releases/download/v$V/tensorfold-$V-$PLATFORM.tar.gz.sha256
sha256sum -c tensorfold-$V-$PLATFORM.tar.gz.sha256
tar -xzf tensorfold-$V-$PLATFORM.tar.gz

# Compilation depuis le fork bahira/TensorFold (Zig 0.17.0 requis)
zig build test-kv-compress-lossless-host
zig build dsv41-serve -Doptimize=ReleaseSafe \
  -Dnvcc=/usr/local/cuda/bin/nvcc -Ddsv41-nvcc=/usr/local/cuda/bin/nvcc -Dsm=121

# Noyaux CUDA XENO (remplacer ARCH=sm_75 par ARCH=sm_121 sur DGX Spark GB10)
make -C core/cuda ARCH=sm_75 \
  libxeno_deltanet_cuda.so bench_deltanet_cuda \
  libxeno_mla_zipkv_cuda.so bench_mla_zipkv_cuda
```

### Checklist d'intégration TensorFold `v1.4.10` (`sm_121`)
1. **Zéro zero-copy** : `cudaMalloc` borné uniquement (jamais `cudaHostRegisterMapped`).
2. **Capture `CUDAGraph`** : transmettre `stream_ptr` explicite et `d_cur_seq` (device `int32[1]`).
3. **Qwen4-35B-A3B** : conserver `qwen4_gdn.cu` + `qwen4_gdn_m1.cuh` natifs de `v1.4.10` ; évaluer `xeno_cuda_deltanet_state_xor_u32` pour diffs `.tfsnap` / COW et `SplitZip-12b` fusionné sur les couches GQA (`64K–512K`).
4. **DeepSeek-V4.1-Flash** : calibrer le codebook top-15 exposants par couche pour le mode BF16 **strictement sans perte** (`xeno_mla_zipkv_cuda.cu`), activer `d_box_lo/hi` à partir de `T >= 16K`, et garder `holder_cutoff = 0.0` par défaut sur court contexte.
5. **Validation GB10 effectuée** : receipt JSON `sm_121` archivé dans [`docs/data/gb10_breakthrough_receipt_2026_12_26.json`](data/gb10_breakthrough_receipt_2026_12_26.json) (`eval_gb10_receipt.py` : **`GO=25 NO-GO=9 FAIL=0`**).
6. **Runbook agent 2× DGX Spark (`DeepSeek-V4.1-Flash-1214`, `TP=2`)** : [`docs/DGX_SPARK_2X_DSV41_AGENT_RUNBOOK.md`](DGX_SPARK_2X_DSV41_AGENT_RUNBOOK.md) (Phase 1 `Q2-H8-HADAMARD` → Phase 2 détection `release_fp8` vs `EXL3` → Phase 3 intégration opt-in `TensorFold v1.4.10` → Phase 4 matrice A/B).

---

## 4. Résultats mesurés sur Tesla T4 (`sm_75`, Receipt `(6)` `88ae98c`, `18/18` PASS)

Archive : [`docs/data/t4_breakthrough_receipt_2026_12_26.json`](data/t4_breakthrough_receipt_2026_12_26.json) · `sha256: 2abf715b9fb15f58ac111bf7a05de7294728cf00328f1645ddc611a0249a7432` · `Tesla T4, driver 580.82.07, 15360 MiB, cc=7.5` · `PyTorch 2.14.1+cu130`.

### A. Qwen4-35B-A3B `GatedDeltaNet` (`B=1, Hk=16, Hv=32, Dk=128, Dv=128, L_conv=4, D_conv=8192`)
| `K` | Seq (`us`) | Fused (`us`) | Speedup (`×`) | Eff. Seq State BW (`GB/s`) | `max_abs_err_out` | `max_abs_err_state` |
|---:|---:|---:|---:|---:|---:|---:|
| `1` | `30.597` | `30.597` | `1.0000×` | `137.082` | `2.086e-07` | `7.451e-09` |
| `4` | `122.348` | `52.359` | **`2.3367×`** | `320.426` | `2.533e-07` | `1.211e-08` |
| `8` | `245.309` | `81.985` | **`2.9921×`** | `409.277` | `3.129e-07` | `8.382e-09` |
| `16` | `438.952` | `119.719` | **`3.6665×`** | `560.553` | `2.384e-07` | `7.451e-09` |

*(`state_xor_rc = 0`, `state_xor_diffs = 0`.)*

### B. DeepSeek-V4.1 Absorbed MLA `c_KV` SplitZip-12b (`d_c=512, d_rope=64, G_TILE=8`)
| `Hq`, `T`, `splits` | `c_KV` / Comb. Ratio | `memcmp_zero` / `ovf` / `box_v` | Dense BF16 (`us`) | XENO Exact (`us`, `×`, `err`) | XENO B&B `14.0` (`us`, prn, `err`) |
|---|---|---|---:|---:|---:|
| `32, 4096, 32` | `0.75041 / 0.77814` | `true / false / 0` | `1568.082` | `1568.834` (`0.9995×`, **`0.0`**) | `1568.098` (`0.0%`, **`0.0`**) |
| `32, 16384, 64` | `0.75041 / 0.77814` | `true / false / 0` | `13016.437` | **`12879.462`** (**`1.0106×`**, **`0.0`**) | `13156.347` (`0.0%`, **`0.0`**) |
| `128, 4096, 32` | `0.75042 / 0.77815` | `true / false / 0` | `12820.785` | **`12626.968`** (**`1.0153×`**, **`0.0`**) | `12993.725` (`0.0%`, **`0.0`**) |

### C. Full-Stack T4 v4 `Qwen2.5-0.5B-Instruct` (`auto_gqa_vec` + `auto_gated_vh` + `CUDAGraph`)
| Config (`B`, `P`, `gen`) | SDPA (`tok/s`) | **Graph v4 (`tok/s`, `×`, match)** | KV Ratio | Peak VRAM (Graph vs SDPA) |
|---|---:|---:|---:|---:|
| `B=1, P=512, +63` | `36.38` | **`124.17`** (**`3.413×`**, `64/64`) | `0.7512` | **`992.5 vs 1114.0 MB`** (`-121.5 MB`) |
| `B=1, P=2048, +63` | `37.11` | **`113.67`** (**`3.063×`**, `64/64`) | `0.7512` | **`1040.2 vs 1596.8 MB`** (`-556.6 MB`) |
| `B=1, P=4096, +63` | `33.89` | **`101.92`** (**`3.008×`**, `64/64`) | `0.7512` | **`1106.8 vs 2250.1 MB`** (`-1143.3 MB`) |
| `B=8, P=512, +47` | `286.00` | **`785.07`** (**`2.745×`**, `384/384`) | `0.7512` | **`1115.8 vs 2294.8 MB`** (`-1179.0 MB`) |

*(Réplication Receipt `(5)` sur `66fa360`, `sha256: 54bb7dafd67de7e8f19f9380d49fc0558a904aa94a673193ff888127a22af56d` : **`123.26 / 112.25 / 101.08 / 772.31 tok/s`** (`3.988× / 3.070× / 2.733× / 2.559×`). Micro `per_hq_vec` bat `shared` sur les 7 géométries, jusqu'à **`3.460×`** sur `Qwen2.5-0.5B 4K` et **`1.096×`** sur `Llama-8B-GQA 4K`.)*

### D. Statut global
| Composant | T4 (`sm_75`) | DGX Spark GB10 (`sm_121`) |
| :--- | :--- | :--- |
| `bahira/TensorFold` | Sync `v1.4.10` (`f9c6254e`) | Prêt à compiler (`Zig 0.17.0`) |
| `xeno_zipkv_cuda.cu` + bridge v4 | **`verified_t4_sm75`** (`88ae98c`) | **`verified_gb10_sm121`** (standalone + E2E PyTorch `CUDAGraph`) |
| `xeno_deltanet_cuda.cu` | **`verified_t4_sm75`** (`88ae98c`) | **`verified_gb10_sm121`** |
| `xeno_mla_zipkv_cuda.cu` | **`verified_t4_sm75`** (`88ae98c`) | **`verified_gb10_sm121`** |
| `xeno_maxspeed_cuda.cu` (MAX-SPEED) | **`verified_t4_sm75`** (`367c188`) | **`verified_gb10_sm121`** (standalone + E2E PyTorch `CUDAGraph`) |
| `xeno_maxspeed_cuda.cu` (ULTRA-SPEED) | **`verified_t4_sm75`** (`f34bae4`) | **`verified_gb10_sm121`** (standalone + E2E PyTorch `CUDAGraph`) |
| `xeno_dsv41_csa2_kv_cuda.cu` | CPU réf vérifié (`pytest`) | **`verified_gb10_sm121`** |
| `tests/test_mla_zipkv_ref.py` | **CPU vérifié (`pytest`)** | N/A |

---

## 5. Mode MAX-SPEED (SuperSpear exact + opt-in bounded-lossy)

Séparation stricte : les chemins sans perte (`SplitZip-12b`, `xeno_deltanet_cuda.cu`, `xeno_mla_zipkv_cuda.cu`) restent **100 % inchangés par défaut**. [`core/xeno_spear_policy.h`](../core/xeno_spear_policy.h) + [`core/cuda/xeno_maxspeed_cuda.cu`](../core/cuda/xeno_maxspeed_cuda.cu) ajoutent un mode **opt-in MAX-SPEED** :

### A. Gains SuperSpear **100 % sans perte**
- **`xeno_spear_draft_next_k(accept_ema, entropy, k_min, k_max)`** : ajuste `K ∈ [1..16]` devant `verify_chunk` / `MTP+DFlash2` (`+9.14%` vs `K` fixe mesuré dans `bahira/superspear`).
- **`xeno_spear_kv_tier_score(attn, recency)`** : `attn * exp(sqrt(|recency|))` pour placement **HBM ↔ RAM ↔ SSD** sans perte (lossy uniquement si éviction top-M opt-in).
- **`xeno_cuda_learned_cdf_lookup_u32`** : lookup CDF exact borné (`0` mismatch garanti vs binary search) pour tables triées DRAM/GPU (`d_esc_pos`, `.xnt`).

### B. Noyaux GPU **opt-in bounded-lossy** (**`verified_t4_sm75`** Receipt `(7)` `367c188` & standalone **`verified_gb10_sm121`**)
- **`xeno_cuda_q4_spear_gemv_f16`** & **`xeno_cuda_q4_spear_swiglu_gemv_f16`** : poids cubiques non linéaires SuperSpear **sans LUT** (`4.25 bits/w`, `G=64`, `c1=c3=0.5`, `3.76×` moins de BP vs FP16), `SwiGLU` fusionné en 1 kernel.
- **`xeno_cuda_mla_q4_spear_append` / `attend_splitk_f32`** : `c_KV` DeepSeek-V3 compressé à **`272 B/tok`** (`0.2656×` vs `1,024 B` BF16 ; combiné `c_KV+k_pe` **`400 B/tok` = `0.3472×`**), `G_TILE=8` partagé + support `d_active_tokens` pour éviction opt-in SPEAR. *(Pour DeepSeek-V4.1-Flash CSA2 `448+64`, voir §6.)*
- **`xeno_cuda_deltanet_verify_chunk_bf16state`** : état récurrent `S_h` stocké en `BF16` (`2.0 → 1.0 MiB/couche`, `2×` moins de trafic HBM), calcul interne en registres `FP32`.
- **Règle de dispatch batch mesurée** : activer **W4A16** pour **`B ∈ {1, 2}`** (`152.14 tok/s`, **`4.225×`** vs SDPA) et basculer sur **v4 lossless cuBLAS** pour **`B >= 4`** (`785.07 tok/s`, **`2.745×`** vs `495.29 tok/s` W4A16 à `B=8`).

| Workload (`Tesla T4 sm_75`, Receipt `(7)` `367c188`) | Baseline (`us`) | MAX-SPEED (`us`) | Speedup (`×`) | Qualité / Ratio |
|---|---:|---:|---:|---|
| `Q4-SPEAR GEMV 4K×4K, B=1` | `617.335` | **`198.930`** | **`3.103×`** (`168.7 GB/s`) | `cos = 0.995754` |
| `Q4-SPEAR GEMV 4K×4K, B=8` | `910.426` | `1155.072` | `0.788×` *(cuBLAS à `B>=4`)* | `cos = 0.995643` |
| `Fused Q4 SwiGLU 4864×896, B=1` | `252.186` | **`88.065`** | **`2.864×`** (`198.0 GB/s`) | `cos = 0.991077` |
| `MLA Q4 c_KV (Hq=32, T=4K)` | `1894.675` (Q4 full) | **`1004.192`** (`evict50`) | **`1.887×`** | `0.2656× / 0.3472×`, `cos = 0.996549` |
| `MLA Q4 c_KV (Hq=32, T=16K)` | `12843.021` (Q4 full) | **`6435.292`** (`evict50`) | **`1.996×`** | `0.2656× / 0.3472×`, `cos = 0.998018` |
| `MLA Q4 c_KV (Hq=128, T=4K)` | `12751.708` (Q4 full) | **`6389.329`** (`evict50`) | **`1.996×`** | `0.2656× / 0.3472×`, `cos = 0.996969` |
| `DeltaNet BF16-state K=1/4/8/16` | `21.3 / 35.7 / 55.9 / 99.9` (FP32 fused) | **`14.0 / 21.7 / 32.2 / 54.1`** | **`1.53×–1.85×`** (`6.35×` vs seq `K=16`) | `1.0 MiB`, `cos = 0.999988–0.999991` |
| **`Learned CDF u32 (262K keys)`** | `33.449` (`bsearch`) | **`10.587`** | **`3.160×`** | **`0` mismatches (100 % exact)** |

| E2E `Qwen2.5-0.5B-Instruct` MAX-SPEED Graph (`weight_ratio=0.2656`) | SDPA (`tok/s`) | **MAX-SPEED (`tok/s`, `×`)** | `logit_cos` (step 0) | Greedy Agree | VRAM Saved |
|---|---:|---:|---:|---:|---:|
| `B=1, P=512, +63` | `36.01` | **`152.14`** (**`4.225×`**) | `0.968193` | **`100.0%`** | `-120.3 MB` |
| `B=1, P=2048, +63` | `37.67` | **`137.99`** (**`3.663×`**) | `0.969439` | **`100.0%`** | `-566.2 MB` |
| `B=1, P=4096, +63` | `29.31` | **`120.36`** (**`4.107×`**) | `0.976275` | **`100.0%`** | `-1,153.1 MB` |
| `B=8, P=512, +47` | `285.80` | `495.29` (`1.733×` vs `785.07` v4) | `0.968684` | **`100.0%`** | `-1,157.4 MB` |

### C. Profil **ULTRA-SPEED v1 & v2 Turbo (`verified_t4_sm75`, standalone GB10 v1 & v2 Turbo `ultra_v2_gb10_sm121: verified_gb10_sm121`)**
Séparé des chemins sans perte et de `bench_t4_maxspeed_e2e.py`, [`core/xeno_spear_policy.h`](../core/xeno_spear_policy.h) + [`core/cuda/xeno_maxspeed_cuda.cu`](../core/cuda/xeno_maxspeed_cuda.cu) (`18` symboles `extern "C" int`) + [`benchmarks/bench_t4_ultraspeed_e2e.py`](../benchmarks/bench_t4_ultraspeed_e2e.py) :
- **Receipt `(8)` (`f7487a6`, `26/26` PASS, `sha256: 14c8407175b4a125b139fcfef64942591bfcfb85dac078903cf1016e8d386515`) — ULTRA-SPEED v1 `verified_t4_sm75`** :
  - `ultra_q4_full` E2E `Qwen2.5-0.5B` (`B=1`, `CUDAGraph`) : **`188.29 / 165.73 / 145.22 tok/s`** (**`5.226× / 4.487× / 3.779×`** vs FP16 SDPA, **`100.0%` greedy agree**, `-923.2 MB` à `4K`).
  - `ultra_q4_win576` (`sink=64, recent=512`) : **`187.31 / 184.44 / 186.66 tok/s`** (`5.199× / 4.994× / 4.857×`).
  - `Q2-SPEAR 4K×4K B=1` : `368.736 -> 86.933 us` (**`4.242×`**, **`385.98 GB/s`** eff. FP16, `cos=0.942438`).
  - Limite v1 : `lm_head` recalculait `RMSNorm(x)` dans `37,984` blocs (`2.066 ms` Q4 / `1.778 ms` Q2 = `~39%` du token).
- **Receipt `(9)` (`f34bae4`, `26/26` PASS, `sha256: f59144dd5aa2dcadbd7f56d1baa280197e8f24cadf60136a21d59f9c54080027`) — ULTRA-SPEED v2 Turbo `verified_t4_sm75`** :
  - **LUT `__shfl_sync` 1 cycle** en registres de warp + échelles factorisées + `uint4` (`8` FP16/load) + **0 SMEM / 0 `__syncthreads()`** sur les 6 fast paths `B=1` + `xeno_cuda_rmsnorm_f16` (1 seul `RMSNorm` avant `lm_head`) + `xeno_cuda_rope_qk_f16` + `xeno_cuda_{q4,q2}_spear_gemv_res_f16`.
  - `Q4-SPEAR GEMV 4K×4K B=1` : `632.452 -> 95.231 us` (**`6.6412×`**, **`352.35 GB/s`**, `cos=0.995754`, `2.09×` vs v1) ; `B=8` `1156.848 us` (`0.7872×`, cuBLAS à `B>=4`).
  - `Fused Q4 SwiGLU 4864×896 B=1` : `251.965 -> 54.815 us` (**`4.5966×`**, **`318.03 GB/s`**, `cos=0.991077`).
  - `Q2-SPEAR GEMV` : `4K×4K B=1` `369.683 -> 42.910 us` (**`8.6152×`**, **`781.97 GB/s`** eff. FP16, `cos=0.942438`) ; `151936×896 B=1` `3280.394 -> 855.550 us` (**`3.8342×`**, **`318.24 GB/s`**, `cos=0.939208`).
  - `lm_head 151936×896 B=1` : `fused_q4_us = 2312.917 us` (`1.4184×`) vs **`b1_q4_us = 867.914 us`** (**`3.7798×`**, **`313.71 GB/s`**, `b1_cosine_sim=0.995696`).
  - `RMSNorm+Q4 QKV` : `(896/128/128)` `84.805 -> 31.579 us` (`2.6855×`, `cos=0.995947`) ; `(4096/1024/1024)` `801.989 -> 281.737 us` (`2.8466×`, `cos=0.995609`).
  - `GQA Q4 KV` (`0.265625×`) `win576` : `D=64` `124.344 -> 37.786 us` (`3.2908×`, `cos=0.993599`) ; `D=128` `303.936 -> 67.176 us` (`4.5245×`, `cos=0.996429`).
  - **E2E `Qwen2.5-0.5B-Instruct` Graph (`model_fp16_resident: true`)** :
    - `MAX-SPEED` : `173.93 / 155.86 / 134.48 / 490.71 tok/s` (`4.877× / 4.227× / 4.518× / 2.059×`, **`100.0%` greedy agree**).
    - `ultra_q4_full` (`512/2K/4K`) : **`335.45 / 274.32 / 223.00 tok/s`** (**`9.421× / 7.469× / 7.536×`**, greedy `75.0% / 100.0% / 100.0%`, `logit_cos 0.7718 / 0.3681 / 0.7712`, `-161.2 / +299.4 / +923.2 MB`).
    - `ultra_q4_win576` : **`330.43 / 324.60 / 325.59 tok/s`** (`9.28× / 8.838× / 11.004×`, greedy `75.0% / 3.12% / 10.94%`).
    - `ultra_mix_q4attn_q2mlp` (`0.1862×`) : `342.81 / 277.22 / 225.45 tok/s` — **NO-GO honnête en PTQ brut** (`logit_cos 0.397–0.486`, greedy `1.56%–3.12%`).
    - `ultra_q2_ceiling` (`0.1406×`) : `351.28 / 318.29 / 345.27 tok/s` (`9.865× / 8.666× / 11.669×`, `logit_cos -0.074..0.253`, greedy `1.56%` — NO-GO sans calibration).
- **DGX Spark GB10 (`sm_121`)** : standalone v1 + **v2 Turbo** + CSA2 **+ PyTorch E2E `Qwen2.5-0.5B-Instruct` `CUDAGraph`** **`verified_gb10_sm121`** (sections 6.A–6.C ci-dessous ; **`ultra_v2_gb10_sm121: verified_gb10_sm121`**).

```bash
# Build & bench standalone (ARCH=sm_75 sur T4 ou ARCH=sm_121 sur DGX Spark GB10)
make -C core/cuda ARCH=sm_121 libxeno_maxspeed_cuda.so bench_maxspeed_cuda libxeno_dsv41_csa2_kv_cuda.so bench_dsv41_csa2_kv_cuda
./core/cuda/bench_maxspeed_cuda | tee /tmp/gb10_maxspeed_cuda.json
./core/cuda/bench_dsv41_csa2_kv_cuda | tee /tmp/gb10_dsv41_csa2_kv_cuda.json
python3 benchmarks/bench_t4_maxspeed_e2e.py
python3 benchmarks/bench_t4_ultraspeed_e2e.py
```

---

## 6. Résultats mesurés sur NVIDIA DGX Spark GB10 (`sm_121`, `eval_gb10_receipt.py`: `GO=25 NO-GO=9 FAIL=0`)

Archive : [`docs/data/gb10_breakthrough_receipt_2026_12_26.json`](data/gb10_breakthrough_receipt_2026_12_26.json) · `sha256: 35c853076b206f88c786c261f39c785239553a3fd5844fe0a79ce77a70c0543d` · `base_git_sha: b9bf7c180330bc7a13c5c23d6a9b3d1d01d4b965` · `NVIDIA GB10, driver 580.178.04, 121.69 GiB unified, cc=12.1` · `CUDA 13.0.88` · `zero_copy = 0` (`cudaMalloc` borné, fenêtre idle `util=0%/inflight=0`, zéro redémarrage, `Shmem` delta `0.00 MiB` sur v2).

### A. Noyaux existants + `MAX-SPEED` + `ULTRA-SPEED v2 Turbo` standalone
| Workload (`NVIDIA GB10 sm_121`) | Baseline (`us`) | XENO (`us`) | Speedup (`×`) | Débit / Ratio / Qualité | Verdict |
|---|---:|---:|---:|---|---|
| `SplitZip BF16 32 MiB` (`enc / v1 dec / v2 vec8`) | — | — | `1.03×` (`v2` vs `v1`) | **`136.87 / 124.01 / 127.41 GB/s`**, `memcmp == 0` | Exact |
| `SplitZip FP8 E5M2 16 MiB` (`dec`) | — | — | — | **`137.564 GB/s`**, `memcmp == 0` | Exact |
| `Nibble-12b 4K×128 Split-K (32 CTAs)` | `5,064.18` | **`49.19`** | **`102.96×`** | `err = 5.588e-09` | **GO** |
| `Qwen4 DeltaNet verify_chunk K=4 / 8 / 16` | `57.40 / 114.69 / 229.92` | **`22.55 / 34.84 / 57.18`** | **`2.55× / 3.29× / 4.02×`** | **`744.1 / 963.2 / 1,173.6 GB/s`**, `xor_diffs = 0` | **GO** |
| `MLA 512+64 SplitZip-12b` (`Hq=32/4K, 32/16K, 128/4K`) | `692.2 / 2,177.1 / 3,181.3` | `678.5 / 2,223.4 / 3,101.0` | `1.02× / 0.98× / 1.03×` | `0.7504× / 0.7781×`, `err = 0.0`, `box_v = 0` | NO-GO (`<1.05×`) |
| `Q4-SPEAR GEMV 4K×4K, B=1` *(v2 Turbo; v1: `58.73 us`)* | `229.201` | **`23.748`** | **`9.65×`** | **`1,412.92 GB/s`** eff. FP16, `cos = 0.995754` | **GO** |
| `Q4-SPEAR GEMV 4K×4K, B=8` | `274.991` | `281.503` | `0.98×` | *(cuBLAS à `B>=4`)*, `cos = 0.995643` | NO-GO |
| `Fused Q4 SwiGLU 4864×896, B=1` *(v1: `36.11 us`)* | `79.623` | **`17.057`** | **`4.67×`** | **`1,022.01 GB/s`** eff. FP16, `cos = 0.991077` | **GO** |
| `MLA Q4 evict50` (`Hq=32/4K, 32/16K, 128/4K`) | `645.7 / 2,059.5 / 3,403.4` | **`349.1 / 1,130.2 / 1,730.2`** | **`1.85× / 1.82× / 1.97×`** | `0.2656× / 0.3472×`, `cos = 0.9965–0.9980` | **GO** |
| `DeltaNet BF16-state K=1/4/8/16` | `14.3 / 22.5 / 34.8 / 57.2` | **`12.3 / 19.8 / 30.9 / 51.2`** | **`1.12×–1.16×`** | `1.0 MiB`, `cos = 0.999988–0.999991` | **GO** |
| **`Learned CDF u32 (262K keys)`** | `29.297` | **`12.828`** | **`2.28×`** | **`0` mismatches (100 % exact)** | **GO** |
| `ULTRA Q2-SPEAR GEMV 4K×4K, B=1` *(v1: `57.50 us`)* | `191.694` | **`24.301`** | **`7.89×`** | **`1,380.80 GB/s`**, `0.1406×`, `cos = 0.942438` | **GO** |
| `ULTRA Q2-SPEAR lm_head 152K×896, B=1` *(v1: `482.46 us`)* | `1,347.349` | **`197.584`** | **`6.82×`** | **`1,377.99 GB/s`**, `0.1406×`, `cos = 0.939208` | **GO** |
| `ULTRA Fused RMSNorm+Q4 lm_head 152K×896` | `1,416.678` | **`619.653`** | **`2.29×`** | **`439.39 GB/s`**, `cos = 0.995695` | **GO** |
| **`ULTRA v2 Single-RMSNorm+Q4 lm_head (b1_q4_us)`** | `1,416.678` | **`304.669`** | **`4.65×`** | **`893.66 GB/s`** eff. FP16, `cos = 0.995696` | **GO** |
| `ULTRA Fused RMSNorm+Q4 QKV (896 / 4096)` | `51.991 / 384.922` | **`11.059 / 94.403`** | **`4.70× / 4.08×`** | `cos = 0.995947 / 0.995609` | **GO** |
| `ULTRA GQA Q4 KV win576 (14/2 d=64, 32/8 d=128)` | `78.227 / 92.157` | **`26.594 / 31.258`** | **`2.94× / 2.95×`** | `0.2656×`, `cos = 0.993599 / 0.996429` | **GO** |

### B. Nouveau noyau `DeepSeek-V4.1-Flash` CSA2 `448+64` ([`core/cuda/xeno_dsv41_csa2_kv_cuda.cu`](../core/cuda/xeno_dsv41_csa2_kv_cuda.cu))
Dans `TensorFold`, le cache **CSA2** de `DeepSeek-V4.1-Flash-1214` mesure **`584 B/tok`** (`448 B` FP8 E4M3 `7×64` + `8 B` UE8M0 + `128 B` BF16 RoPE), **et non** `1,152 B/tok` BF16 `512+64`. Le noyau `xeno_dsv41_csa2_kv_cuda.cu` aligne la géométrie exacte `448+64` :

| Config (`Hq, T, mode`) | `FP8 584 B` (`us`) | `SplitZip-FP8 528 B*` (`us`, `×`, `err`) | **`Q4-SPEAR 368 B` (`us`, `×`, `cos`)** |
|---|---:|---:|---:|
| `Hq=32, T=4096, dense` | `668.142` | `1,841.606` (`0.36×`, `0.0`) | **`627.880`** (**`1.064×` GO**, `0.995124`) |
| `Hq=128, T=4096, dense` | `2,887.611` | `3,004.261` (`0.96×`, `0.0`) | **`2,720.594`** (**`1.061×` GO**, `0.995136`) |
| `Hq=128, T=16384, dense` | `9,798.561` | `12,360.320` (`0.79×`, `0.0`) | `9,555.521` (`1.025×` NO-GO, `0.996924`) |
| `Hq=128, T=16384, sparse (2048)` | `1,533.733` | `1,575.453` (`0.97×`, `0.0`) | **`1,430.740`** (**`1.072×` GO**, `0.994940`) |

*\*Constat honnête (`NO-GO` sans perte) :* sur du `FP8 E4M3` déjà mis à l'échelle par tuile `UE8M0` de 64 éléments, les 16 exposants `4 bits` sont étalés → **`239,148` escapes (`3.26%`)** à `5 B/escape`, ce qui porte `SplitZip-FP8 E4M3` à **`1.02908×` (`601 B/tok`)** malgré `memcmp == 0` et `max_abs_err == 0.0`. À l'inverse, **`CSA2 Q4-SPEAR 448+64` (`368 B/tok`)** réduit l'empreinte KV UMA de **`-37.0%` (`0.63014×`)** tout en accélérant l'attention sparse CSA2 de **`+7.2%` (`1.0720×`)** avec `cos = 0.9949–0.9969`.

### C. Benchmarks PyTorch E2E `Qwen2.5-0.5B-Instruct` `CUDAGraph` sur NVIDIA GB10 (`sm_121`)
Archive : [`docs/data/gb10_e2e_qwen_receipt_2026_12_26.json`](data/gb10_e2e_qwen_receipt_2026_12_26.json) · `sha256: 13426dbf594d4a2a9dda7ee314fbb9e1654e710c45c3436e817cbbe7dd713239` · `base_git_sha: 578c082684249dff59143f52f7a2326edfa88b3d` · `PyTorch 2.14.0+cu130`, `transformers 5.27.1` · `zero_copy = 0` (`cudaMalloc` borné uniquement, GB10 idle, `Shmem` delta `+324 KiB`, `52 → 58 °C`, **`10/10` invariants PASS**, `graph_error = null` partout).

| Stack / Profil (`Qwen2.5-0.5B-Instruct`) | Config (`B, P, +gen`) | SDPA (`tok/s`) | **GB10 Graph (`tok/s`, `×`)** | Match / Greedy Agree | VRAM Saved | Verdict |
|---|---|---:|---:|---|---:|---|
| **Full-Stack v4 Lossless** (`kv=0.7512`) | `B=1, P=512, +63` | `91.44` | **`123.58`** (**`1.352×`**) | **`64/64`** exact | `-73.8 MB` | **GO** |
| **Full-Stack v4 Lossless** (`kv=0.7512`) | `B=1, P=2048, +63` | `99.24` | **`112.83`** (**`1.137×`**) | **`64/64`** exact | `-508.9 MB` | **GO** |
| **Full-Stack v4 Lossless** (`kv=0.7512`) | `B=1, P=4096, +63` | `96.17` | **`105.50`** (**`1.097×`**) | **`64/64`** exact | `-1,093.6 MB` | **GO** |
| **Full-Stack v4 Lossless** (`kv=0.7512`) | `B=8, P=512, +47` | `769.29` | **`880.34`** (**`1.144×`**) | **`384/384`** exact | `-1,133.8 MB` | **GO** |
| **MAX-SPEED W4A16** (`w=0.2656`) | `B=1, P=512, +63` | `94.05` | **`204.55`** (**`2.175×`**) | **`100.0%`** (`cos=0.969`) | `-72.6 MB` | **GO** |
| **MAX-SPEED W4A16** (`w=0.2656`) | `B=1, P=2048, +63` | `98.99` | **`188.57`** (**`1.905×`**) | **`100.0%`** (`cos=0.969`) | `-542.3 MB` | **GO** |
| **MAX-SPEED W4A16** (`w=0.2656`) | `B=1, P=4096, +63` | `96.76` | **`169.32`** (**`1.750×`**) | **`100.0%`** (`cos=0.976`) | `-1,129.3 MB` | **GO** |
| MAX-SPEED W4A16 (`w=0.2656`) | `B=8, P=512, +47` | `783.04` | `652.81` (`0.834×`) | `100.0%` (`cos=0.969`) | `-1,133.2 MB` | **NO-GO** (`v4` `880.34`) |
| **ULTRA v2 `ultra_q4_full`** (`w/kv=0.2656`) | `B=1, P=512, +63` | `94.00` | **`400.15`** (**`4.257×`**) | **`100.0%`** (`cos=0.729`) | `+161.0 MB` *(ref résident)* | **GO** |
| **ULTRA v2 `ultra_q4_full`** (`w/kv=0.2656`) | `B=1, P=2048, +63` | `99.70` | **`300.72`** (**`3.016×`**) | **`100.0%`** (`cos=0.369`) | `-299.7 MB` | **GO** |
| **ULTRA v2 `ultra_q4_full`** (`w/kv=0.2656`) | `B=1, P=4096, +63` | `96.96` | **`230.77`** (**`2.380×`**) | **`100.0%`** (`cos=0.802`) | `-923.5 MB` | **GO** |
| ULTRA v2 `ultra_q4_win576` (`64+512`) | `B=1, P=512/2K/4K` | `94.0–99.7` | **`399.72 / 389.05 / 396.86`** (`3.90×–4.25×`) | `100.0% / 4.69% / 10.94%` | `+161 / -300 / -924 MB` | Troncature fenêtre |
| ULTRA v2 `ultra_mix_q4attn_q2mlp` (`0.1862×`) | `B=1, P=512/2K/4K` | `94.0–99.7` | `438.10 / 324.43 / 241.74` (`2.49×–4.66×`) | `4.69% / 4.69% / 1.56%` | `+108 / -353 / -977 MB` | **NO-GO** (PTQ brut) |
| ULTRA v2 `ultra_q2_ceiling` (`0.1406×`, `win576`) | `B=1, P=512/2K/4K` | `94.0–99.7` | `467.18 / 458.13 / 460.78` (`4.60×–4.97×`) | `1.56% / 1.56% / 1.56%` | `+65 / -396 / -1,020 MB` | **NO-GO** (PTQ brut) |

*Constats honnêtes Blackwell GB10 (`sm_121`) :* (1) en micro-benchmark GQA (`7/7` géométries, `box_v=0`, `ovf=false`, `err <= 1.22e-4`), la Flash/cuDNN SDPA native de PyTorch `2.14.0+cu130` + cache L2 `24 MiB` bat `ZipKV` `per_hq_vec`/`shared` (`0.187×–0.744×`), contrairement à T4 (`sm_75`, jusqu'à `3.460×`) ; le gain E2E v4 (`1.097×–1.352×`) provient de la capture `CUDAGraph` + réduction mémoire KV (`-24.9%`). (2) `Vocab-Horizon` 1-stage L2-ball (`TILE=64`, `32/32` exact) n'élague que `1.64%–1.70%` (`0.527×` `B=1`, `0.069×` `B=8` vs cuBLAS FP16) et reste correctement auto-gaté à `false` dans v4 (`vh_perm_mb = 0.0`). (3) La règle de dispatch `B<=2` W4A16 / `B>=4` v4 cuBLAS est confirmée à `B=8` (`880.34` vs `652.81 tok/s`).

*Statut : MAX-SPEED + ULTRA-SPEED v1/v2 Turbo **`verified_t4_sm75`** (`f34bae4`, `26/26` PASS, `sha256: f59144dd5aa2dcadbd7f56d1baa280197e8f24cadf60136a21d59f9c54080027`) ; standalone GB10 v1 + **v2 Turbo** + CSA2 **`verified_gb10_sm121`** (`21/21` invariants PASS, `eval_gb10_receipt.py`: `GO=25 NO-GO=9 FAIL=0`, `sha256: 35c853076b206f88c786c261f39c785239553a3fd5844fe0a79ce77a70c0543d`) ; **PyTorch E2E `Qwen2.5-0.5B-Instruct` `CUDAGraph` GB10 `verified_gb10_sm121`** (`10/10` invariants PASS, `sha256: 13426dbf594d4a2a9dda7ee314fbb9e1654e710c45c3436e817cbbe7dd713239`) ; **`ultra_v2_gb10_sm121: verified_gb10_sm121`** ; **`q2_h8_cuda_sm121: unverified_no_gpu`**. Runbook 2× DGX Spark : [`docs/DGX_SPARK_2X_DSV41_AGENT_RUNBOOK.md`](DGX_SPARK_2X_DSV41_AGENT_RUNBOOK.md).*
