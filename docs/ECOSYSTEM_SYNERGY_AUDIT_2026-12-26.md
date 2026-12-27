# Audit & Synergies Cross-Écosystème (5 dépôts, `2026-12-26`)

Synthèse clean-room, implémentation C99 (`S1–S4`) et falsification expérimentale sur les 5 familles du dépôt `bahira/*` :
**`xeno`** (`b9bf7c1`), **`xpv4-quantum-d128`** (`aeb6750`) + satellites **`xpv4-*`**, **`omega-inference`** (`8b4c178`), **`superspear`** (`c5cf845`), et **`SpearVM`** (`3a98094`).

- **Receipt canonique** : [`docs/data/ecosystem_synergy_receipt_2026_12_26.json`](data/ecosystem_synergy_receipt_2026_12_26.json)
- **SHA-256** : `7c580e7b1a491f17408767f71121bb20be8eaad6b828ec87b8a1b409dd61a6f8`
- **Reproduire** :
  ```bash
  uv run --no-project --with numpy python3 benchmarks/bench_ecosystem_synergies.py
  ```
- **Dépôts sources** : `xpv4-quantum-d128`, `omega-inference`, `superspear` et `SpearVM` sont restés **100 % propres (lecture seule)**. Toutes les implémentations vivent dans `bahira/xeno` (licence `MIT`, zéro dépendance externe, `-Wall -Wextra -Werror -std=c99 -DNDEBUG -ffp-contract=off`, ASan+UBSan clean).

---

## 1. Matrice d'audit des 5 dépôts

### Déjà intégré dans `bahira/xeno` (non dupliqué)
| Primitive | Dépôt d'origine | Présent dans `bahira/xeno` |
|---|---|---|
| `XPv4` Dual AABB ∩ L2 Ball + SimHash Gray sort | `xpv4-d128`, `xpv4-xenosort` | [`core/xpv4/xeno_xpv4.c`](../core/xpv4/xeno_xpv4.c) (`xpv4_simhash_gray_sort`) |
| `Dinkelbach` fractional lifting + O2 thermal window | `xpv4-rocs`, `xeno` | [`core/xeno_xpv4.h`](../core/xeno_xpv4.h), [`benchmarks/xeno_softmax_dinkelbach.c`](../benchmarks/xeno_softmax_dinkelbach.c) |
| `Vocab-Horizon` 2-stage coordinate pruning | `omega-inference` / `xeno` | [`core/xeno_vocab_horizon.h`](../core/xeno_vocab_horizon.h), [`core/cuda/xeno_vocab_horizon_2stage.cu`](../core/cuda/xeno_vocab_horizon_2stage.cu) |
| Certified RBF B&B filter + exact-window Learned CDF | `superspear` | [`core/xeno_spear_certified.h`](../core/xeno_spear_certified.h), [`core/xeno_spear_policy.h`](../core/xeno_spear_policy.h) |
| `Q4-SPEAR` / `Q2-SPEAR` / `draft_next_k` / `kv_tier_score` | `superspear` | [`core/xeno_spear_policy.h`](../core/xeno_spear_policy.h) (Sec. 1–6) |
| `LastKV`, `HKV-L4`, `GatedDeltaNet`, `DFlash2`, `DS41-Fast` | `SpearVM` / `xeno` | `core/xeno_{lastkv,hkv_l4,deltanet,dflash_tree,ds41_jewels}.h` |
| `FWHT` orthonormal butterfly (Python) | `xeno` | [`xeno_py/xeno_py/fwht.py`](../xeno_py/xeno_py/fwht.py) |

### Falsifié / écarté (NO-GO documentés en amont)
- **Weight-only envelopes sur `lm_head` dense** (`omega-inference/docs/goal/M34-pioneer.md`) : à `d=896`, le cosinus `w·h ~ 0.03` donne `151,936 / 151,936` survivants (`0%` élagué) en Cauchy-Schwarz et `L1·Linf`.
- **Center ball bound sur `lm_head` dense** (`omega-inference/docs/goal/M30-centers.md`) : `0` shard supplémentaire élagué vs boîte, mais `6×–30×` plus lent.
- **BLAS exact `float64` limbs à `B=1`** (`omega-inference/docs/goal/M34-pioneer.md`) : `0.08×` (`12×` plus lent que `int64` numpy) ; ne paie qu'à grand `B` (`7.77×` à `B=32`).
- **Ordonnancement adaptatif DP** (`omega-inference/docs/goal/M21-optimal-order.md`) : `greedy` est déjà à `2.5%` de l'optimal DP (`1.98` vs `1.93` lectures). Le levier est dans la **qualité de la borne**, pas l'ordre de lecture.
- **SplitZip-FP8 E4M3 sans perte sur tuiles `UE8M0` CSA2** (`xeno` GB10 receipt) : `3.26%` d'escapes → `1.029×` taille (`NO-GO`).
- **`Q2-SPEAR` brut sans rotation/calibration** (`xeno` T4 Receipt `(9)`) : `logit_cos = -0.074..0.253`, `greedy_agree = 1.56%` (`NO-GO` qualité → résolu à la racine par **S2** `Q2-H8-HADAMARD` + égalisation!).

---

## 2. Synergies implémentées (`S1–S4`) dans `bahira/xeno`

### S1 — `THERMO-ATTN-CERT(eps)` ([`core/xeno_thermo_attn.h`](../core/xeno_thermo_attn.h))
- **Origine** : `xpv4-quantum-d128/experiments/ising_zero_mat.c` (`THERMO_CERTIFIED(eps)`, max-heap `z_hi - z_lo`) × `xeno/core/xeno_xpv4.h` (Dual AABB ∩ L2 Ball).
- **Mécanisme** : bornes bilatérales FP64 élargies `[LB_p, UB_p]` par page + décalage en espace **log-Z exact** (`log_shift = max lp`) — zéro overflow et zéro fausse certification par underflow (`Z_lo == 0.0` force `lnZ_gap = +inf`). Dépile la page au plus grand écart `z_hi - z_lo` jusqu'à `log(Z_hi/Z_lo) <= eps_lnz` **et** `err_out_bound <= eps_out`.
- **Correctif découvert à la falsification** : le premier prototype clamppait `Z_lo` à `1e-300`, ce qui certifiait à tort sur scores extrêmes (`edge257`: `78,616` vs `67,838`). Résolu par l'ancrage log-Z exact par page.

| Cas (`N=32768, Dk=64, Dv=32, PG=64`) | `oracle_ms` | `thermo_ms` | `speedup_x` | Pages ouvertes | `prune_pct` | `lnZ_err` / bracket | `out_max_err` / cert | Contained / Cert | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `clustered_peaked_beta24` | `1.8233` | `7.5395` | `0.242×` | `103/512` | **`79.88%`** | `4.915e-05` / `9.832e-05` | `1.797e-05` / `1.131e-04` | `1 / 1` | **`NO-GO` (latence)** |
| `clustered_moderate_beta8` | `1.4872` | `27.0626` | `0.055×` | `509/512` | `0.59%` | `4.017e-04` / `8.703e-04` | `8.465e-05` / `9.180e-04` | `1 / 1` | `NO-GO` |
| `isotropic_adv_beta1` | `1.5897` | `26.9609` | `0.059×` | `512/512` | `0.00%` | `1.776e-15` / `0.0` | `7.459e-17` / `0.0` | `1 / 1` | `NO-GO` |

- **Diagnostic honnête (`O(P^2)`)** : le pruning certifié marche (`79.88%` à `beta=24`), mais `xeno_thermo_compute_bounds_log()` recalcule la somme sur les `512` pages + `calloc/free` à chaque pop de heap. Remplacer par des sommes incrémentales (et un rescaling paresseux sur `log_shift`) est la condition pour passer `>1.05×` en CPU.

**Complément cross-repo — `SpearVM` J-10 `ResidualQuantIndex` (`histogram_softmax.py`, même `N=32768, D=64`)** :
| Mode (`B=64, K=32`) | `j10_ms` | `survivors` | `exp_evals / 32768` | Réduction `exp()` |
|---|---:|---:|---:|---:|
| `clustered_peaked_beta24` | `0.2244` | `56` | `1792 / 32768` | **`18.29×`** |
| `clustered_moderate_beta8` | `0.1541` | `64` | `2048 / 32768` | **`16.00×`** |
| `isotropic_adv_beta1` | `0.1656` | `64` | `2047 / 32768` | **`16.01×`** |

*(J-10 opère sur un treillis quantifié `C[b] + F[c]`, d'où la réduction `16×` même en isotrope ; S1 garantit l'exactitude FP64 avec intervalle certifié.)*

---

### S2 — `Q2-H8-HADAMARD` (`2.25 bits/w` iso-budget avec `Q2-SPEAR`, [`core/xeno_e8_codec.h`](../core/xeno_e8_codec.h))
- **Origine** : `SpearVM/spur_math/closed_forms.py` (`E8 = D8 ∪ (D8 + 1/2)` Conway-Sloane) × `xeno/xeno_py/xeno_py/fwht.py` (FWHT orthonormale) × `core/xeno_spear_policy.h` (`G=64` group scaling) × `superspear` `XENO-TOP50.md` #16 (égalisation per-canal).
- **Encodage exact `2.25 bits/w` (`0.140625×` FP16)** :
  - `8` poids → `uint16_t` (`2.00 b/w`) : `bits[0..7]` index dans une LUT **L1 de `2.0 KiB`** (`256` motifs impairs `u ∈ {1,3,5}^8` de norme minimale parmi les `451` tuples `n2 <= 48`), `bits[8..14]` `7` signes (le 8e signe est fixé par la parité `H8` : `sum(signed_u) ≡ 0 (mod 4)`), `bit[15]` sélecteur bi-échelle (`s0=0.72f`, `s1=1.22f`).
  - `1` échelle FP16 moindres carrés par groupe `G=64` (`0.25 b/w`).
  - GEMV fusionné dans le domaine tourné (`xeno_h8_gemv_fwht_f32`) : **1 seule** FWHT sur `x`, zéro FWHT inverse sur `W`.
- **Correctif découvert à la falsification** : `items[320]` tronquait les `451` tuples `n2 <= 48` avant tri (`9.36 dB` → **`10.08 dB`** après passage à `items[512]`). Parité `H8` vérifiée exhaustivement sur les **`65,536/65,536`** codes `uint16_t`.

| Distribution (`512×512`) | `Q2-SPEAR` (2.25b) | `Q2-SPEAR + FWHT` | **`Q2-H8 + FWHT` (2.25b)** | **`Q2-H8 + EQ + FWHT`** (`cos`) | `Q4-SPEAR` (4.25b) |
|---|---:|---:|---:|---:|---:|
| `gaussian` | `9.423 dB` (`0.937629`) | `9.432 dB` (`0.935078`) | **`10.081 dB`** (**`0.951087`**) | `0.946207` | `20.649 dB` (`0.995271`) |
| `student_t3` | `5.798 dB` (`0.850863`) | `9.452 dB` (`0.938682`) | **`10.089 dB`** (**`0.947328`**) | `0.941275` | `19.083 dB` (`0.992672`) |
| `outlier_weight_1pct_10x` | `3.861 dB` (`0.789803`) | `9.669 dB` (`0.938657`) | **`10.116 dB`** (`0.936625`) | **`0.964100`** | `17.821 dB` (`0.990616`) |
| `outlier_act_weight_1pct_10x` | `3.965 dB` (`0.814747`) | `9.660 dB` (`0.932479`) | **`10.103 dB`** (`0.938544`) | **`0.974577`** | `17.884 dB` (`0.989351`) |

- **Ablation claire** : `FWHT` supprime l'effondrement sur queues lourdes/outliers (`+3.65` à **`+5.81 dB`**), `H8` bi-échelle ajoute un gain net universel **`+0.45` à `+0.66 dB`** à iso-budget `2.25 b/w`, et l'égalisation `EQ` propulse le cosinus GEMV à **`0.9746`** sur outliers mixtes (vs `0.8147` pour `Q2-SPEAR` brut et `0.9894` pour `Q4-SPEAR` qui pèse `1.89×` plus).
- **Limite honnête CPU** : `gemv_2048x1024` scalaire = `3.7055 ms` vs FP32 `3.2126 ms` (`0.867×`, `1.13 GB/s` eff. FP16). Le débit mémoire (`780+ GB/s` sur T4 / `580+ GB/s` sur GB10) requiert un portage CUDA `__shfl_sync` / LUT en registres (`unverified_no_gpu`).

---

### S3 — `OMEGA-DYADIC-ENVELOPE` ([`core/xeno_omega_dyadic.h`](../core/xeno_omega_dyadic.h))
- **Origine** : portage clean-room C99 de `bahira/omega-inference` (`dyadic.py`, `core.py`).
- **Composants** :
  - `xeno_dyadic_cmp_gt_i64` : comparaison exacte `a * 2^ea > b * 2^eb` sans overflow ni UB (patché `uint64_t` shift après détection UBSan `-63` ; gère `2^53` vs `2^53 + 1`).
  - `xeno_dyadic_argmax_exact` : **`0` drift** sur `20/20` requêtes (`V=4096, D=64`) vs déquantisation FP64 exacte. *(Sur synthétique gaussien, `int8_vs_fp64_drift = 0` aussi — l'écart se manifeste sur lignes à forte dynamique inter-exposant.)*
  - `xeno_omega_support_cert_topk` / `topp` : vérifiés exhaustivement sur les `2^6` coins extrêmes (zéro faux positif).
  - `xeno_omega_envelope_sample` : zéro `log()`, **`64/64` exact CDF match** sur les 3 températures :

| Temp (`V=4096`) | `exact_hits` | `mean_evals` | `evals_saved_pct` | `env_ms` | `full_ms` | Verdict |
|---:|---:|---:|---:|---:|---:|---|
| `0.5` (piqué) | **`64/64`** | **`64.0`** | **`98.44%`** | `1.6434` | `0.0481` | **`GO` (évaluations)** |
| `1.0` | `64/64` | `2244.5` | `45.20%` | `67.9245` | `0.0552` | `NO-GO` |
| `2.0` (plat) | `64/64` | `3897.1` | `4.86%` | `124.1030` | `0.0612` | `NO-GO` |

*(Note honnête : pour un simple tableau d'`exp()` déjà en cache L1, recalculer les préfixes à chaque évaluation est plus lent que la boucle plate ; l'intérêt est d'éviter **`98.44%` de produits scalaires/lectures de lignes coûteuses**, et un arbre de Fenwick rendrait la mise à jour `O(log V)`.)*

---

### S4 — `SPEAR-KV-SAR` & `DPCM8` ([`core/xeno_spear_policy.h`](../core/xeno_spear_policy.h) Sec. 7)
- **Origine** : `bahira/superspear` (`kv_policy_generated.py` `4.5*S + A + R`, `spear_codec_4bit.h` prédicteur DPCM8).
- **Ajout additif** (Sections 1–6 intactes) : `xeno_spear_kv_sar_score_f32` et `xeno_spear_dpcm8_{pred,encode,decode}_f32`.
- **Résultats mesurés** :
  - `DPCM8` (`N=4096, delta=0.01`) : `max_abs_err = 0.005`, `mse = 8.287e-06`, **`SNR = 48.28 dB`**, **`res_var_ratio = 0.00439`** (`228×` réduction de variance), **`zero_bin_pct = 8.33%`**, **`fits_int8_pct = 100.0%`** (**`GO`**).
  - Éviction KV causale synthétique (`40` essais, `past_len=384, keep=64`, sink+topic+recency) : `spear_sar` **`38.969%`** vs `h2o` `37.736%` (**`+1.233 pts`**), `recency` `22.636%`, `random` `16.824%`, `oracle` `51.439%`.

---

## 3. Extrapolations GPU / DGX Spark GB10 (non exécutées ici)
1. **CUDA `Q2-H8-HADAMARD`** ([`core/cuda/xeno_e8_cuda.cu`](../core/cuda/xeno_e8_cuda.cu), **`[built]`**, **`q2_h8_cuda_sm75: unverified_no_gpu`**, **`q2_h8_cuda_sm121: unverified_no_gpu`**) : implémenté avec Block-64 warp-register `FWHT_64` (`__shfl_xor_sync`, tout `K % 64 == 0` dont `K=896`), LUT `H8` `2.0 KiB` en `__shared__ uint2 s_lut[256]`, `5` lanceurs `extern "C" int` (dont `rmsnorm_h8_fwht64` et `swiglu`) et parité CPU vérifiée ([`tests/test_e8_cuda_ref.py`](../tests/test_e8_cuda_ref.py)). **Diagnostic GB10 (`sm_121`) archivé** ([`docs/data/gb10_e8_cuda_receipt_2026_12_26.json`](data/gb10_e8_cuda_receipt_2026_12_26.json), `sha256: 5223e5eb159c87727a7d7751df97b7f1d1b61d1df2fb74adb1ac3a95693c403f`, `zero_copy=0`, `shmem_delta_kib=0`) : hors-L2 `4K×4K` **`30.67 us` (`3.30×–3.58×`, `1,094 GB/s`)**, `lm_head 152K×896` **`270.61 us` (`1,006.1 GB/s`)**, `EQ` (`d_inv_s`) outlier **`cos=0.9703`** (`+5.93 dB`), `rel_err = 0.00037–0.00040` (`<= 1` ULP FP16) ; **`NO-GO` honnête** sur `SwiGLU 4864×896` résident L2 `24 MiB` (`22.45` vs `16.90 us`, **`0.753×`**). Tag `q2_h8_cuda_sm121: unverified_no_gpu` conservé conformément au runbook Phase 1.
2. **`THERMO-ATTN-CERT` incrémental** (`unverified_no_gpu` / CPU v2) : sommes incrémentales `O(1)` par pop + `log_shift` paresseux pour convertir les **`79.88%`** de pages élaguées en speedup wall-clock réel.
3. **Fenwick Tree pour `xeno_omega_envelope_sample`** : mise à jour `O(log V)` au lieu de `O(V)` + couplage aux bornes SuperPage de `omega_lmhead_cuda.cu`.
4. **Hybride `Q2-H8` + `CSA2 448+64`** (`unverified_no_gpu`) : abaisser encore l'empreinte KV `DeepSeek-V4.1-Flash` sous `368 B/tok` (`Q4-SPEAR`).

## 4. Vérifications exécutées
- `gcc -O3 -march=native -ffp-contract=off -Wall -Wextra -Werror -std=c99 -DNDEBUG` : **`checks=3953 fails=0`**.
- `gcc -O2 -DXENO_FORCE_SCALAR=1 -ffp-contract=off -Wall -Wextra -Werror -std=c99 -DNDEBUG` : **`checks=3953 fails=0`**.
- `gcc -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -ffp-contract=off -Wall -Wextra -Werror -std=c99` : **`checks=3953 fails=0` (`ASAN_UBSAN_CLEAN`)**.
- **Suite CTest CMake Release `-DXENO_WARNINGS_AS_ERRORS=ON`** : `3/3 (100%)` PASS (`xeno_spear_certified_primitives`, `xeno_zipkv_bitexact_synergy`, `xeno_ecosystem_synergies`, `0.26 sec`).
