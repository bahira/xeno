# Runbook Agent — DGX Spark GB10 (`sm_121`) · Validation `xeno-m1`, PR `#119`, `Qwen3.5` & `xl-lang v2.2.0`

Date : `2026-12-30` · Licence : `MIT` · Base : `bahira/xeno` (`main@93f60e6`) · Complément de : [`DGX_SPARK_2X_DSV41_AGENT_RUNBOOK.md`](DGX_SPARK_2X_DSV41_AGENT_RUNBOOK.md) et [`FITQ2_DGX_SPARK_TEST_GUIDE.md`](FITQ2_DGX_SPARK_TEST_GUIDE.md)

> **Objectif :** Fournir à l'agent ayant accès au **NVIDIA DGX Spark GB10 (`sm_121`, `121.69 GiB` UMA unifiée, `CUDA 13.0.88`, driver `580.178.04`, `PyTorch 2.14.0+cu130`, `zero_copy = 0`)** le plan exact de tout ce qui a atterri entre le `26` et le `30 déc. 2026` sans receipt `sm_121` à ce jour — sans refaire ce qui est déjà certifié.

---

## 0. État des mises à jour (`26 → 30 déc. 2026`) & NE PAS REFAIRE

| Statut | Repo / PR / SHA | Ce qui est certifié vs manquant |
|---|---|---|
| **Déjà certifié GB10 `sm_121`** *(ne pas refaire)* | `bahira/xeno` PR `#111`, `#112` ([`gb10_breakthrough_receipt_2026_12_26.json`](data/gb10_breakthrough_receipt_2026_12_26.json), `sha256: 35c853076b206f88c786c261f39c785239553a3fd5844fe0a79ce77a70c0543d`) | Standalone CUDA + `ULTRA-SPEED v2 Turbo` (`GO=25 NO-GO=9 FAIL=0`, `21/21` invariants). Inclut aussi **`core/cuda/xeno_deltanet_cuda.cu`** certifié sur la géométrie **`Qwen4-35B-A3B`** (`K=1: 14.330 us / 1.001×`, `K=4: 22.546 us / 2.546×`, `K=8: 34.836 us / 3.292×`, `K=16: 57.183 us / 4.021×`, `state_xor_diffs=0`). Note : `fitq2_device_probe_sm121` n'est qu'une sonde matérielle (`48` SMs, `L2=24 MiB`, `zero_copy=0`), pas un benchmark FWHT réel. |
| **Déjà certifié GB10 `sm_121`** *(ne pas refaire)* | `bahira/xeno` PR `#113` ([`gb10_e8_cuda_receipt_2026_12_26.json`](data/gb10_e8_cuda_receipt_2026_12_26.json), `sha256: 5223e5eb159c87727a7d7751df97b7f1d1b61d1df2fb74adb1ac3a95693c403f`) | Diagnostic honnête **`Q2-H8-HADAMARD`** (`core/cuda/xeno_e8_cuda.cu`) : hors-L2 GO, mais `SwiGLU 4864×896` L2-warm **`0.753×` `NO-GO`** face au L2 `24 MiB` du GB10. Conserver `q2_h8_cuda_sm121: unverified_no_gpu` et poursuivre la voie **`Q4-SPEAR`**. |
| **Déjà certifié GB10 `sm_121`** *(ne pas refaire)* | `bahira/xeno` PR `#114` ([`gb10_e2e_qwen_receipt_2026_12_26.json`](data/gb10_e2e_qwen_receipt_2026_12_26.json), `sha256: 13426dbf594d4a2a9dda7ee314fbb9e1654e710c45c3436e817cbbe7dd713239`) | E2E PyTorch `CUDAGraph` sur **`Qwen/Qwen2.5-0.5B-Instruct`** (`91.44 → 123.58 tok/s`, `1.352×`, `64/64` exact, `-73.8 MB` VRAM ; `zero_copy = 0`). |
| **Déjà certifié GB10 `sm_121`** *(ne pas refaire)* | `bahira/xeno-osfs` PR `#9`, `#10` (`main@25262f8`) | `cuda/xvm_v6_dgx_spark.cu` (`k_q4_spear_gemv` `__shfl_sync`, `cos=0.9954–0.9957`, `2.88×` @ `1024²`), `XVM v6` `zero_copy=0`, `osfs_lazy_test.sh 30/30` `aarch64`. |
| **Nouveau sur `main` — NON validé GB10** | `bahira/xeno` (`main@93f60e6`, commits `3d07317..93f60e6`) | Stack **`xeno-m1` / `xeno-m1-alpha`** : configs `Qwen3.5-0.8B`, `Qwen3.5-2B`, `Qwen2.5-0.5B`, `Qwen3-0.6B`, `LFM2-350M`, [`kv_cluster_loss.py`](../xeno_frontier/kv_cluster_loss.py), [`skydive_bridges.py`](../xeno_frontier/skydive_bridges.py), [`export_standalone.py`](../xeno_frontier/export_standalone.py) (streaming BF16 v7 `~5.5×` moins de RAM pic), [`omega_decode.py`](../xeno_frontier/omega_decode.py), [`distill_topk.py`](../xeno_frontier/distill_topk.py), [`speculative_decode.py`](../xeno_frontier/speculative_decode.py), [`self_improve_loop.py`](../xeno_frontier/self_improve_loop.py), MLP LoRA Qwen3.5. **Aucun receipt GB10.** |
| **Nouveau sur `main` — NON validé GB10** | `bahira/xeno` (`6b5d6ee`) & `bahira/SpearVM` (`master@3a98094`) | Primitives C99 / Python CPU : [`xeno_deltanet.h`](../core/xeno_deltanet.h) (branchement E2E `Qwen3.5-0.8B/2B`), [`xeno_lastkv.h`](../core/xeno_lastkv.h), [`xeno_hkv_l4.h`](../core/xeno_hkv_l4.h), [`xeno_int8_gemv.c`](../benchmarks/xeno_int8_gemv.c) (OpenMP), [`xeno_fitq2.h`](../core/xeno_fitq2.h), [`xeno_dflash_tree.h`](../core/xeno_dflash_tree.h), `XPv4` dual `D=256`. **`lastkv` et `hkv_l4` n'ont pas encore de kernels CUDA `sm_121`.** |
| **Nouveau sur `main` — NON validé GB10** | `bahira/xeno-lang` (`main@ef156ab`, `xl-lang v2.2.0`) | `Q8+FWHT-64`, `Q8H` + cache `.q8h` SHA-256, `--omega-lm-head`, `XLVKS001` KV snap + `O(1)` COW fork, `Qwen3 qk_norm`, `MoEExpertPager`, Freivalds OS CSPRNG + receipt v1, `fix(codegen,gpu): strip CPU SIMD from CUDA`. **Non validé Grace ARM64 / GB10 `sm_121`.** |
| **Nouveau sur `main` — NON validé GB10** | `bahira/xeno-llamacpp` (`main@cfb7eef`) | `cuda/dgx_spark_bench.sh` (`cuda/xeno_b243_cuda.cu`), `xeno_hkv_sidecar.c`, courbe Pareto CUDA `Qwen3.5` (seul le CPU 4T est enregistré dans `docs/VERIFIED.md` §9). |
| **Nouveau sur `main` — théorèmes / audit** | `bahira/xeno` PR `#118`, [`XenoAlgebraicJewels.lean`](../proofs/XenoAlgebraicJewels.lean), [`XENO_XPV4_AUDIT_ET_OPPORTUNITES_2026-12-28.md`](XENO_XPV4_AUDIT_ET_OPPORTUNITES_2026-12-28.md) | 40 théorèmes Lean 4 (`0 sorry / 0 axiom`), `Kulisch92`, `Uniform Fp Freivalds BF16`, `SU(4)` MITM, auto-tuners entropiques (`BITBUCKET`/`GIGA-1B`), nouveau dépôt `bahira/xeno-algebraic-jewels`. |
| **Non intégré / CONFLIT** | `bahira/xeno` **PR `#119` [OPEN, `DIRTY`/`CONFLICTING`]** (`feature/frontier-v03@ca9237b`) | CI `10/10` verte mais branchée sur `34cae22` (avant `xeno-m1`) → **conflit exact sur 2 fichiers** : [`xeno_frontier/spec.py`](../xeno_frontier/spec.py) et [`xeno_frontier/train_lora.py`](../xeno_frontier/train_lora.py). Apporte `xeno_frontier/optimizations.py` (pont `deltanet`/`lastkv`/`hkv_l4`/`xv7_bf16`/`nibble12`/`adacode_bf16`/`zipslab`), `hardware.py`, `hybrid.py`, `benchmark.py`, `receipts.py` v2. **CPU uniquement (`T4 sm_75 pending`).** |

---

## 1. Sync exacte des dépôts & invariants matériels GB10

Synchroniser avant toute exécution :
- `bahira/xeno` → `main@93f60e6` (inspecter également la PR ouverte `#119`, branche `feature/frontier-v03@ca9237b`)
- `bahira/xeno-lang` → `main@ef156ab` (`xl-lang v2.2.0`)
- `bahira/xeno-llamacpp` → `main@cfb7eef`
- `bahira/xeno-osfs` → `main@25262f8`
- `bahira/SpearVM` → `master@3a98094`

Invariants matériels obligatoires sur **DGX Spark GB10 (`sm_121`)** :
- `121.69 GiB` UMA unifiée, `48` SMs, L2 `24 MiB` (`25165824` octets), `CUDA 13.0.88`, driver `580.178.04`, `PyTorch 2.14.0+cu130`.
- **`zero_copy = 0`** strict (`cudaMalloc` borné uniquement ; **ne jamais** activer `cudaHostRegisterMapped` / `cudaHostAllocMapped` sans mesure dédiée).
- Relever pour chaque run : `nvidia-smi`, horloges, `nvcc --version`, `git rev-parse HEAD`, `pre/post mem_avail_mib`, `shmem_delta_kib`, température, et `SHA-256` des poids et receipts JSON.
- Nettoyer `/tmp` sans condition en fin de run.

---

## 2. Chantier P0 — Intégration PR `#119` (`FRONTIER v0.3`) + validation GB10 de `xeno-m1` (`main@93f60e6`)

**Problème à résoudre :** `bahira/xeno` PR `#119` (`feature/frontier-v03@ca9237b`, CI `10/10` verte) est `CONFLICTING` / `DIRTY` contre `main@93f60e6` exactement sur 2 fichiers :
- [`xeno_frontier/spec.py`](../xeno_frontier/spec.py)
- [`xeno_frontier/train_lora.py`](../xeno_frontier/train_lora.py)

Actions :
1. Sur une branche propre (rebase/merge de `feature/frontier-v03` sur `main@93f60e6`), résoudre les 2 conflits en préservant **100 %** de `xeno-m1` ([`kv_cluster_loss.py`](../xeno_frontier/kv_cluster_loss.py), [`skydive_bridges.py`](../xeno_frontier/skydive_bridges.py), [`export_standalone.py`](../xeno_frontier/export_standalone.py), [`omega_decode.py`](../xeno_frontier/omega_decode.py), [`distill_topk.py`](../xeno_frontier/distill_topk.py), [`speculative_decode.py`](../xeno_frontier/speculative_decode.py), [`self_improve_loop.py`](../xeno_frontier/self_improve_loop.py), MLP LoRA Qwen3.5, streaming BF16 v7 export) **ET 100 %** de `FRONTIER v0.3` (`optimizations.py`, `hardware.py`, `hybrid.py`, `benchmark.py`, `receipts.py` v2).
2. Lancer les tests unitaires :
   ```bash
   pytest tests/test_xeno_frontier_v03.py tests/test_xeno_m1_must_haves.py tests/test_xeno_m1_advanced.py
   ```
3. Valider sur **GB10 `sm_121`** les configs [`configs/xeno_m1_qwen35_08b.yaml`](../configs/xeno_m1_qwen35_08b.yaml) et [`configs/xeno_m1_qwen35_2b.yaml`](../configs/xeno_m1_qwen35_2b.yaml) :
   - Entraînement LoRA (+ MLP LoRA `93f60e6`) + `kv_cluster_loss` + `distill_topk` + [`verify_m1_slice.py`](../xeno_frontier/verify_m1_slice.py).
   - Export standalone [`export_standalone.py`](../xeno_frontier/export_standalone.py) (streaming BF16 v7 : pic RAM, ratio lossless, `SHA-256` bit-exact).
   - Inférence [`omega_decode.py`](../xeno_frontier/omega_decode.py) + [`speculative_decode.py`](../xeno_frontier/speculative_decode.py) + `optimizations.py` (pont `deltanet`, `lastkv`, `hkv_l4`, `xv7_bf16`, `nibble12_attention`, `adacode_bf16`, `zipslab_kv_pool`).
   - Émettre un receipt JSON signé v2 : `docs/data/gb10_m1_frontier_v03_receipt_2026_12_30.json`.

---

## 3. Chantier P1 — Hybride `Qwen3.5` (`0.8B`, `2B`, `35B-A3B`) E2E GPU (`sm_121`) + `xeno-llamacpp`

**Références CPU 4T Xeon (`26 déc. 2026`, `Qwen3.5-0.8B`) à battre :**
- `llama.cpp b13721` : `Q4_0 -fa 1 = 33.81–37.19 tok/s` (`PPL=94.29`), `Q8_0 = 29.24 tok/s` (`PPL=82.83`, `+0.28%` vs `BF16` `82.60`, `15.89 tok/s`), `UD-IQ2_XXS` `pp128=171.26 / tg64=26.06` (`PPL=321.94`, dégénère), KV `q8_0/q8_0 @ d=4096 = 28.02` vs `24.60 tok/s` (`+13.9%`).
- PyTorch + C99 [`xeno_deltanet.h`](../core/xeno_deltanet.h) + 4T OpenMP INT8 : `6.98 → 16.63 tok/s` (`2.38×`).

Actions :
1. **`bahira/xeno-llamacpp` (`main@cfb7eef`)** :
   - Lancer `cuda/dgx_spark_bench.sh` (`cuda/xeno_b243_cuda.cu` compilé pour `sm_121`) et vérifier l'exactitude numérique (`rel_err`, `-DNDEBUG`).
   - Construire `llama.cpp` CUDA `sm_121` (`-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121`) et mesurer la courbe Pareto **vitesse (`pp512`, `tg128`) vs `PPL` WikiText-2** sur `Qwen3.5-0.8B`, `Qwen3.5-2B` et **`Qwen3.5-35B-A3B`** (`BF16`, `Q8_0`, `Q4_K_M`, `Q4_0`, `IQ4_XS`, `IQ3_XXS`, `UD-IQ2_XXS`) avec `-ngl 99 -fa 1` et KV cache `f16/f16` vs `q8_0/q8_0` vs `q4_0/q4_0` à `d = 0, 4096, 16384, 32768`.
2. **Branchement E2E de [`xeno_deltanet_cuda.cu`](../core/cuda/xeno_deltanet_cuda.cu) & [`xeno_dflash_tree.h`](../core/xeno_dflash_tree.h)** :
   - [`xeno_deltanet_cuda.cu`](../core/cuda/xeno_deltanet_cuda.cu) étant déjà certifié en standalone sur la géométrie `Qwen4-35B-A3B`, **brancher et certifier ses géométries `Qwen3.5-0.8B` et `Qwen3.5-2B` en E2E** (PyTorch + `CUDAGraph`, flux `cudaStream_t` explicite, zéro `cudaMalloc`/`cudaDeviceSynchronize` interne) vs PyTorch eager, `torch.compile(mode="reduce-overhead")`, et fallback Grace ARM64 NEON ([`xeno_deltanet.h`](../core/xeno_deltanet.h), `out_err < 1e-6`, `conv_err == 0`).
   - Valider [`core/xeno_dflash_tree.h`](../core/xeno_dflash_tree.h) (`conv_state_tree_step` + `gemm_tree_x4`) sur GPU pour `M = 4, 8, 16, 32` en décodage spéculatif tree-based (`exact_match = 100 %` vs greedy séquentiel).

---

## 4. Chantier P2 — Long contexte réel (`T = 4K → 128K`) : `XPv4` dual vs `HKV-L4` + Calibration `LastKV`

**Constat CPU (`26 déc. 2026`, `Qwen3.5-0.8B`, `T=174`) à dépasser sur GPU :** `HKV-L4` avait `cert_fail=0/8` mais `pruned=0.0%` (contexte trop court), et `LastKV` zero-shot donnait `L19↔L23 K_cos=-0.0449, V_cos=-0.0041` (incompatible sans calibration/fine-tuning).

Actions :
1. **Vrais tenseurs KV `D=256` (`6` couches `full_attention` de `Qwen3.5-0.8B/2B`) à `T = 4K, 16K, 32K, 64K, 128K`** :
   - Comparer `XPv4` dual (`AABB ∩ L2 Ball`, INT4/INT8, voir [`core/cuda/xeno_xpv4_dp4a.cu`](../core/cuda/xeno_xpv4_dp4a.cu)) vs [`core/xeno_hkv_l4.h`](../core/xeno_hkv_l4.h) (version CPU Grace + kernel CUDA `sm_121` si gain > 2×) vs FlashAttention / SDPA dense : relever `ms/query`, `% pruned`, `cert_fail` (DOIT être `0`), `miss_rate` (DOIT être `0`), et mémoire pic unifiée.
   - Tester la synergie `HKV-L4 + LastKV` (`bahira/SpearVM@3a98094` + [`core/xeno_lastkv.h`](../core/xeno_lastkv.h)).
2. **Calibration / LoRA `LastKV` sur GB10** :
   - Calibrer `alpha_logit`, `deep_v_scale` et un court LoRA (via `xeno-m1` / [`train_lora.py`](../xeno_frontier/train_lora.py)) pour aligner les 6 couches `full_attention` de `Qwen3.5-0.8B` (ex. partage `L19↔L23`, `L11↔L15`).
   - Mesurer avant/après : `K_cos`, `V_cos`, `ΔPPL` WikiText-2, baisse VRAM KV, et speedup `tg128` à `T = 16K / 64K`. **Critère honnête** : si `ΔPPL > +0.5` ou speedup `≤ 1.0×`, classer **`NO-GO`** dans le receipt.

---

## 5. Chantier P3 — `xeno-lang v2.2.0` (`ef156ab`), `FITQ 2.0` (FWHT réelle), `XENO v7`

1. **`bahira/xeno-lang` (`main@ef156ab`) sur Grace ARM64 + CUDA `sm_121`** :
   - Valider `Q8+FWHT-64`, `Q8H` (cache `.q8h` SHA-256), `--omega-lm-head`, `XLVKS001` KV snap + `O(1)` COW fork, `Qwen3 qk_norm`, `MoEExpertPager`, et le codegen CUDA (`fix(codegen,gpu): strip CPU SIMD from CUDA`) sur `sm_121`.
   - Vérifier les receipts Freivalds OS CSPRNG v1 (`0` échec).
2. **`FITQ 2.0` ([`core/xeno_fitq2.h`](../core/xeno_fitq2.h), [`core/cuda/xeno_fitq2_cuda.cu`](../core/cuda/xeno_fitq2_cuda.cu)) — suivre [`FITQ2_DGX_SPARK_TEST_GUIDE.md`](FITQ2_DGX_SPARK_TEST_GUIDE.md)** :
   - Sur CPU sans FWHT, la qualité sur poids réels était invalide/non vérifiée. Valider **avec vraie FWHT** sur poids réels `Qwen3.5-0.8B` & `2B` : `MSE`, `cos`, `ΔPPL` et bande passante `Gw/s` en `plain8` / `fq4` / `fq3` / `fq2`, + kernel CUDA `dp4a`/`sm_121`.
3. **`XENO v7` lossless (cold-start & mémoire unifiée)** :
   - Référence CPU 4T (`Qwen3.5-0.8B`) : `452/452` bit-exact, `1,746.87 → 1,317.40 MB` (`75.41%`, `12.07 b/w`), décompression `5,577.9 MB/s` (`0.31 s`).
   - Mesurer sur `Qwen3.5-0.8B`, `2B` et `35B-A3B` : `memcmp == 0` sur 100 % des tenseurs, débit décompression multi-thread Grace ARM64 vs streaming CUDA vers UMA (`time-to-first-token` cold-start vs `safetensors` brut).

---

## 6. Chantier P4 — PR `#120` (`xeno_kv_gauge.h` + `CSA2 Q2-H8` `256 B/tok`)

Le noyau compagnon [`core/cuda/xeno_dsv41_csa2_q2h8_cuda.cu`](../core/cuda/xeno_dsv41_csa2_q2h8_cuda.cu) (`256 B/tok` : `112 B` codes H8 + `16 B` échelles/pad + `128 B` BF16 RoPE ; **`−56.16%`** vs `584 B/tok` FP8, **`−30.43%`** vs `368 B/tok` Q4-SPEAR) et son driver autonome [`core/cuda/bench_dsv41_csa2_q2h8_cuda.cu`](../core/cuda/bench_dsv41_csa2_q2h8_cuda.cu) restent honnêtement marqués `csa2_q2h8_cuda_sm75: unverified_no_gpu` et `csa2_q2h8_cuda_sm121: unverified_no_gpu` tant qu'aucun receipt GPU réel n'a été généré.

```bash
bash recipes/dgx-spark/run_p4_csa2_q2h8.sh
# Détail des étapes exécutées par le runner (ARCH=sm_121 GB10 ou ARCH=sm_75 T4) :
make -C core/cuda ARCH=sm_121 ptxas-csa2-q2h8
python3 recipes/fitq2-dgx-spark/eval_csa2_q2h8_receipt.py \
  docs/data/gb10_csa2_q2h8_receipt_2026_12_30.json \
  --ref-kv /tmp/csa2_kv_ref.json \
  --ptxas-log /tmp/p4_ptxas.log
```

**Critères GO / NO-GO stricts (comparaison directe avec `./core/cuda/bench_dsv41_csa2_kv_cuda`) :**
- Invariants obligatoires : `zero_copy = 0`, `parity_pass = true`, `parity_with_mu_attn_cos >= 0.99`, `parity_with_mu_attn_cos > parity_no_mu_attn_cos`, `0` `cudaMalloc` / `cudaDeviceSynchronize` interne dans la `.so`.
- Comparer les 4 configurations standard (`Hq=32/T=4096`, `Hq=128/T=4096`, `Hq=128/T=16384`, `Hq=128/T=16384 sparse n_active=2048`) contre `FP8 584 B/tok` et `Q4-SPEAR 368 B/tok`.
- Relever aussi l'objet JSON intégré **`lut_vs_analytical_duel`** (`16384 × 56 = 917 504` blocs 8D, layout **SoA coalescé** `codes[56][n_tokens]` / `scales[7][n_tokens]`, `duel_parity_pass` vérifié sur les 64 premiers tokens) : duel à 3 voies opposant **`Q2-H8 2 KiB LUT`** (`h8_lut_2kib_us`), la baseline iso-débit `2.25 bpe` **`Q2-LUT256-half2`** (`q2_lut256_half2_us`, `uint2[256]` 2 KiB SMEM en `__half2` + `__half22float2`), et **`E8-240` analytique *branchless*** (`e8_branchless_analytical_us`, échelle `g = 0..6` hissée hors boucle interne).
- Durcissement P0–P3 appliqué (non vérifié GPU : `csa2_q2h8_cuda_sm75: unverified_no_gpu`, `csa2_q2h8_cuda_sm121: unverified_no_gpu`) : garde `#if !defined(__CUDA_ARCH__)` dans `core/xeno_e8_codec.h`, garde `l_tot > 0.0f` avant `+mu_c` dans `merge_inv_fwht_kernel`, grille `append` inversée `(n_new, B, 1u)` pour prefill `64K+/128K`, garde `rot_seed != 0ULL` déportée aux appelants (compatibilité exacte CPU pour `rot_seed` multiple de `64`), bornes `base_seq`/`max_seq` et `uint64_t` split-K sans overflow, déroulement de `qn`/`o_acc`/`project_d8` contre les spills `.local`, décodage `decode_pair` en un seul `__popc` + `find_pat` big-endian `uint64_t` `__byte_perm`, softmax parallèle (`tid < g_count`, `2` `__syncthreads()`/token), et contrôle des codes retour wrapper + `cudaGetLastError()` dans `bench_dsv41_csa2_q2h8_cuda.cu`.
- **Règle d'honnêteté :** classer explicitement **`NO-GO`** dans le receipt toute configuration L2-warm où `Q2-H8 256 B/tok` est plus lent que `Q4-SPEAR 368 B/tok` ou `FP8 584 B/tok`.

---

## Lancement rapide tout-en-un (1 commande DGX Spark)

Pour exécuter en une seule commande la porte santé hôte/cluster (`gb10_health.py` : `Δpswpout == 0`, `ΔXid == 0`, tolérance rotation de logs), les exports d'hygiène UMA `v1.5.2` (`MALLOC_ARENA_MAX=2`, `MALLOC_MMAP_THRESHOLD_=131072`, `MALLOC_TRIM_THRESHOLD_=131072`, et bornes NCCL conservatrices si `WORKER` est défini), le Chantier P4 (`ptxas` 0-spill + `nm -u` + duel 3 voies SoA + `eval_csa2_q2h8_receipt.py` avec `--health-before/--health-after`) et les tests C99 Grace ARM64 (`test_engram_async`, `test_kv_gauge`, `test_dyadic_kv`, `test_dflash_tree`) :

```bash
# Mono-nœud DGX Spark GB10 (sm_121, zero_copy=0 strict) :
ARCH=sm_121 bash recipes/dgx-spark/run_all_gb10_validations.sh

# Bi-nœud avec sonde SSH sur spark2 (active aussi NCCL_MAX_NCHANNELS=4, NCCL_BUFFSIZE=2097152, NCCL_PROTO=Simple) :
ARCH=sm_121 WORKER=spark2 bash recipes/dgx-spark/run_all_gb10_validations.sh
```

> **Statut honnête maintenu :** `csa2_q2h8_cuda_sm75: unverified_no_gpu` et `csa2_q2h8_cuda_sm121: unverified_no_gpu` restent inchangés tant qu'aucun receipt GPU réel signé `SHA-256` n'est produit sur matériel NVIDIA (`nvcc`/`ptxas`, `io_uring`, et sonde SSH bi-nœud non vérifiés hors DGX Spark Linux).

---

## 7. Règles de rigueur, invariants XENO & livrables

- **Vérité absolue** : tout `NO-GO` ou régression doit être rapporté tel quel (comme PR `#113` `Q2-H8`). Marquer `unverified` tout résultat non mesuré directement.
- **Invariants XENO** : `ABI 0x00040101u`, `0-import WASM`, `Lean 4 0 sorry/0 axiom`, `-DNDEBUG` dual AVX2/NEON/scalar, Shift-Left v2.0 (`bahira/.github/shift_left/shift_left.py --mode ci` et `ecosystem_parity.py` si des docs/receipts transverses sont modifiés).
- **Livrables attendus** :
  1. Receipts JSON SHA-256 (`docs/data/gb10_*_2026_12_30.json`) pour chaque chantier validé.
  2. Tableau récapitulatif unique **CPU 4T Xeon (`26 déc.`) vs DGX Spark GB10 `sm_121`** :
     `| Composant / Modèle | Config | CPU 4T (ref) | GB10 sm_121 | Gain | Qualité (PPL / cos / exact) | Verdict (GO / NO-GO) |`
  3. PR(s) propre(s) (dont résolution/merge-ready de PR `#119` sur `main@93f60e6`) avec tous les tests verts avant push.
