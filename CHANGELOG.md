# Changelog

## Unreleased

- **2026-12-31 — `Dyadic-KV` tight AABB + `REM_CERTIFIED` gate, tamper-proof `XGC1` Cartridge API & DGX Spark Chantier P4 validator**:
  - `core/xeno_dyadic_kv.h`, `xeno_py/xeno_py/dyadic_kv.py`, `tests/test_dyadic_kv.c`, `tests/test_dyadic_kv_py.py`: adds pre-RoPE AABB (`k0_min`/`k0_max`) merged across binary carries to tighten `xeno_dkv_bucket_ub` (`0` violations; median ratio vs naive `SO(2)` disk **`0.374605`** on `Qwen2.5-0.5B-Instruct` & **`0.795798`** on `LFM2-350M`, `100%` strictly tighter), and adds `XENO_DKV_GATE_REM_CERTIFIED = 3` (`delta_cand <= log(m)` AND `<= ub_b`). Verification: `test_dyadic_kv.c` `checks=39810 fails=0` (AVX2 & scalar `-Werror -DNDEBUG`), `bucket_carrier_tighter=800/800`, `pytest` `15/15` incl. C99/Python parity.
  - `benchmarks/bench_cartridge_and_dyadic_real.py`, `docs/data/cartridge_dyadic_real_receipt_2026_12_31.json` (LF, `127,792 B`, SHA-256 `88983a28fe74e26a0c93098b6b52ae3c1616f26327881431233d96c825bedd0e`): regenerated with `dkv_rem_cert_{q0,q1}` and `bucket_ub_aabb_vs_so2_median_ratio`. On `Qwen2.5-0.5B-Instruct` (`alpha=1.0`, `q0`), `dkv_rem_cert_q0` cuts `mean_rel_l2` `2.1×` (`0.489716 → 0.232763`), `max_rel_l2` `6.4×` (`29.386592 → 4.58526`), `mgf_over_true_max` (`1468 → 566`), and `mgf_over_true_lse` (`10171 → 8750`); at `alpha=2.0/4.0/8.0`, `mean_rel_l2` drops `0.994354 → 0.088651`, `1.340257 → 0.069271`, and `1.64297 → 0.069267` (converging cleanly to `gate_off`). Honest caveat: at `alpha=1.0` (`q0`), `dkv_gate_off_q0` still leads on `mean_rel_l2` (`0.14377` vs `0.232763` Qwen2.5; `0.216423` vs `0.219783` LFM2) due to omitted `K-V` covariance in `v_bar`.
  - `xeno_py/xeno_py/kv_gauge.py`, `xeno_py/xeno_py/__init__.py` (12 new PEP 562 lazy exports; `__version__ = "0.4.1"` unchanged), `tests/test_kv_gauge_py.py`: zero-PyTorch `XGC1` cartridge format (`56 B` header with dual `CRC32C` + `SHA-256` covering header prefix + canonical JSON metadata + payload), `CartridgeMeta`, `CartridgeLayer`, `ComposedCartridge`, `pack_cartridge`, `unpack_cartridge`, `compose_cartridges` (default `center_mu=True`, non-rotated `FP16`, compact `Q4=34B`/`Q3=26B`/`Q2=18B` per 64 elems, auto `skip_b_prefix=1` on `has_bos`, explicit `swa_policy="clear"|"keep_b_tail"`, fail-closed mismatch & 1-bit tamper rejection).
  - `recipes/fitq2-dgx-spark/eval_csa2_q2h8_receipt.py`, `recipes/dgx-spark/run_p4_csa2_q2h8.sh` (LF-only, `bash -n` PASS), `core/cuda/Makefile` (`ptxas-csa2-q2h8` target), `tests/test_dsv41_csa2_q2h8_ref.py` (`15/15` pytest), `docs/DGX_SPARK_GB10_VALIDATION_RUNBOOK_2026_12_30.md`: turnkey Chantier P4 validator (exact JSON schema match, `nm -u` forbidden-symbol check, scoped `ptxas` 0-spill check). **`csa2_q2h8_cuda_sm75/sm121` remain `unverified_no_gpu`.**
- **2026-12-31 — Zero-PyTorch `kv_gauge.py`, `CSA2 Q2-H8` CUDA P0–P3 hardening, Windows `hkv_tier` fix & real-model falsification receipt**:
  - `xeno_py/xeno_py/kv_gauge.py`, `xeno_py/xeno_py/__init__.py` (PEP 562 lazy export; `__version__ = "0.4.1"` unchanged), `tests/test_kv_gauge_py.py`, `.github/workflows/ci.yml`: pure-NumPy/stdlib binding mirroring `core/xeno_kv_gauge.h` byte-for-byte (`crc32c` Castagnoli, `f32_to_f16_bits`, `splitmix64`/FWHT, FP64 `shift_rope_prefix(_rot)`, `q3_gauss_pack/unpack`, `Q4/Q2-SPEAR`, `XGV1`); adds `tests/test_dyadic_kv_py.py` and `tests/test_kv_gauge_py.py` to the `python` 3.10–3.12 CI matrix. Also guards optional `import fcntl` in `xeno_py/xeno_py/hkv_tier.py` (fixing `import xeno_py` on Windows; zero POSIX change) and documents the attention-sink caveat under Negative Control #3 in `core/xeno_kv_gauge.h`.
  - `core/xeno_e8_codec.h`, `core/cuda/xeno_dsv41_csa2_q2h8_cuda.cu`, `core/cuda/bench_dsv41_csa2_q2h8_cuda.cu`, `tests/test_dsv41_csa2_q2h8_ref.py`, `docs/DGX_SPARK_GB10_VALIDATION_RUNBOOK_2026_12_30.md`: fixes 4 P0 bugs (`l_tot > 0` before `+mu_c`, `grid.x = n_new`, `rot_seed != 0` caller guard removing colliding `seed == 0` skip, unsigned/overflow-safe sequence bounds), eliminates `.local` spills (`#pragma unroll` + single-`__popc` `decode_pair` + parallel softmax removing 3rd `__syncthreads()` + big-endian `__byte_perm` `find_pat`), adds `!defined(__CUDA_ARCH__)` guard in `core/xeno_e8_codec.h`, and upgrades the bench to a coalesced SoA 3-way duel (`Q2-H8 2 KiB LUT` vs iso-bitrate `Q2-LUT256-half2` vs `E8-240 branchless`). Remains **`csa2_q2h8_cuda_sm75: unverified_no_gpu`** and **`csa2_q2h8_cuda_sm121: unverified_no_gpu`**.
  - `benchmarks/bench_cartridge_and_dyadic_real.py`, `docs/data/cartridge_dyadic_real_receipt_2026_12_31.json` (LF, SHA-256 `fdbeef2dc73afc16e8436c861bdece28c2f011782dca955339140f07be3807cd`): CPU FP32 real-model falsification on `Qwen/Qwen2.5-0.5B-Instruct` & `LiquidAI/LFM2-350M` (zero leakage, pre-eviction parity vs FP64 SDPA `4.649e-7` / `1.658e-8`). Key findings: uncentered `gauge_shift_rot_q4` collapses on non-QK-Norm `Qwen2.5` (`PPL 47.58 → 1757.09`, `Top-1 28.70%`), whereas cartridge-local `pre_mu_shifted_{q4,q3,q2h8}` restores `100%` needle recall (`ΔNLL +0.0204/+0.0386/+0.2480`); `xeno_dyadic_kv.h` keeps `0` UB violations (`0/130,032` Qwen2.5, `0/37,152` LFM2), but exposes an honest **`NO-GO`** on using the loose `SO(2)` `ub_b` gate (`XENO_DKV_GATE_CERTIFIED`) as a REM-freezing accuracy guard (`Qwen2.5` `alpha=1.0`: `10,171/15,953` true-LSE overshoots, `relL2 0.4897` vs `0.1438` `gate_off`). Clean-room `multipole` `thermo_2m` / `fe_2m_fixed` overshoot `92,537` / `91,039` of `110,208` blocks on `Qwen2.5` (`18,424` / `18,056` of `31,488` on `LFM2`).
- **2026-12-30 / 2026-12-31 — `KV-Gauge`, `U(1)` RoPE prefix shift & `CSA2 Q2-H8` (PRs #120, #121, #122)**:
  - **PR #120 (`16cd7ed`)**: Added `core/xeno_kv_gauge.h` (`Q3-GAUSS`, `Identity A`, `Block-64 FWHT`, `XGV1` + `CRC32C`), `tests/test_kv_gauge.c`, `benchmarks/bench_kv_gauge_real.py`, `docs/data/kv_gauge_receipt_2026_12_30.json` (LF, SHA-256 `5b7b6efa5175c4234191e103f66a056e14fc1663c1dc2ed54dd36c9e3aee32f5`), and `core/cuda/xeno_dsv41_csa2_q2h8_cuda.cu` (`256 B/tok`, `unverified_no_gpu`).
  - **PR #121 (`84fd6c1`)**: Fixed `splitmix64` Rademacher parity in `xeno_dsv41_csa2_q2h8_cuda.cu`, added `core/cuda/bench_dsv41_csa2_q2h8_cuda.cu`, `Makefile`/`README`, `Chantier P4` in `docs/DGX_SPARK_GB10_VALIDATION_RUNBOOK_2026_12_30.md`, and static C-ABI checks.
  - **PR #122 (`454c318`, 17/17 CI green)**: Added `xeno_kv_shift_rope_prefix_f32` / `xeno_kv_shift_rope_prefix_rot_f32` (`tests/test_kv_gauge.c`: `1068/1068` AVX2 & scalar) and the H8 LUT vs analytical E8 duel benchmark kernels.

- **2026-12-30 — Certified Dyadic-KV rollout across 4 repos (`c4bd335`, `67d2430`, `1e163d8`, `b959a80`) & grounded receipt**:
  - `core/xeno_dyadic_kv.h`, `tests/test_dyadic_kv.c`, `xeno_py/xeno_py/dyadic_kv.py`, `tests/test_dyadic_kv_py.py`, `CMakeLists.txt`, `.github/workflows/ci.yml`: strict header-only C99 (AVX2 + scalar fallback, `-ffp-contract=off`, `-DNDEBUG`-safe `CHECK()`) + zero-PyTorch Python implementing the FP64 binary-carry forest $\mathcal{M}_t \ominus \mathcal{U}_t$, Pre-RoPE $\Pi_B$-split sound block upper bounds (retaining the 1D RoPE carrier sinusoid per `xeno_kv_gauge.h` Negative Control #3), and $SO(2)$-invariant `r_pair_max` certified cumulant gate (`XENO_DKV_GATE_CERTIFIED`). Scalar `-DNDEBUG` verification: `checks=39711 fails=0`, `pre_eviction_max_err=0.000e+00`, `block_checks=28000 block_viol=0`, `bucket_checks=7800 bucket_viol=0`, `carrier_tighter=6400/6400`, `mod_active=2/2 hi_blocked=2/2` (`unguarded_max_delta=34360.5 > max_ub=1926.5`).
  - Cross-repo companions: `bahira/SpearVM@67d2430` (`HKVDyadicHybrid`, `seq_len=1024`, `rel_l2`: `0.362642` StreamingLLM / `0.100548` Pager-only / `0.007803` `g_b=0` / `0.008220` certified, `block_ub_violations=0`), `bahira/brainlab@1e163d8` (`dyadic_kv_gate.py`, `0/64` certified vs `49/64` unguarded overshoots, `0/128` $\Pi_B$ FN, digest `3c72a2c92a5dbab32ef0b390dcf8f029a5792387cb080ebc084df1f5b182f21c`), `bahira/xeno-lang@b959a80` (`tests/dyadic_kv_carry.xl`, `activations=200 vetoes=300 overshoots=0`).
  - Isolated `tests/test_dyadic_kv_py.py::test_no_torch_imported` in a fresh Python subprocess so prior PyTorch tests in `XENO-SPEAR v3-v6 CI` cannot pollute `sys.modules`.
  - Signed receipt `docs/data/dyadic_kv_receipt_2026_12_30.json` (`xeno-audit-cli v0.4.0 --ground-claims --tol 1e-6`: `22/22` grounded, `0` ungrounded, `0` tampered; canonical `receipt_sha256` `7289b3fa4766a1b8d9716a8c1fa2488599309d858909c87c1cf0ff3620be6928`, LF file SHA-256 `60f58c14cb54cc681bfe95e02bb983949a0a5109ba5ad3f0fa3edbfe96edcb7c`).
- **2026-12-25 — `experiments` salvage: `XPv4` AVX-512BW/VNNI integer kernels (`M-17`) & `N-09` BF16 ratio predictor**:
  - `core/xpv4/xeno_xpv4.{h,c}`, `tests/test_xpv4_simd_parity.c`, `CMakeLists.txt`: adds 32-lane AVX-512BW (and `_mm512_dpwssd_epi32` under `__AVX512VNNI__`) paths to `eval_dual_ub_block` / `dot_q16_k8` and exports standalone `xpv4_dot_i16_i8` / `xpv4_box_dot_i16_i8` (4096-case scalar/AVX2/AVX-512BW parity `0` diffs + `I-09` `16/16` exact-only argmax election regression, `-DNDEBUG`-safe `CHECK()` macros).
  - `xeno_py/xeno_py/ratio_model.py`, `xeno_py/xeno_py/__init__.py`, `tests/test_ratio_model.py`: pure-NumPy, zero-PyTorch `predict_bf16_ratio` / `Bf16RatioEstimate` implementing the `N-09` `v6`/`v7`/`raw` block model and closed-form `P*(0.5 + H/16 + 0.0031 + 1.5*p_exc)`.
- **2026-12-25 — `FITQ 2.0` full C99/AVX2 + pure-NumPy container v2 + CPU quantizer & `+0 B` healer**:
  - `core/xeno_fitq2.h`, `tests/test_fitq2.c`, `benchmarks/bench_fitq2_avx2.c`, `benchmarks/xeno_fitq_dll.c`, `CMakeLists.txt`: all 15 `FITQ 2.0` codes (`fq0p5`–`fq6`, `V ∈ {4,8,16}`, `f_bits ∈ {0..4}`) + `plain8`, zero-LUT AVX2 SWAR decoders (`0.116–0.764 ns/w`, `1.31–8.62 GB/s`, `65.5×–261.9×` vs scalar ref, `1000/1000` random tiles `memcmp=0`), zero-saturation signed-`i8` `input_major` direct-INT8 GEMV (`maxErr=0.000e+00`; `[4864×896], M=16`: `fq4=7.561 ms`, `9.22 GB/s eff`), normative block-128 dynamic `A8` (ties-to-even, `1e-8` floor), FP64 Sylvester Hadamard `FWHT`, and CPU tail-biting beam Viterbi encoder (`test_fitq2`: `387 checks, 0 fails` in both scalar `-DNDEBUG` and AVX2).
  - `xeno_py/xeno_py/fitq2.py`, `xeno_py/xeno_py/pack_store.py`, `xeno_py/xeno_py/__init__.py`: zero-PyTorch, zero-`safetensors`-dep sharded container v2 reader/writer/verifier (all 6 storage kinds, `256 B`/`16 KiB` alignment, `input_major` `[K/16, N/16, W]`, crash-safe overwrite refusal, float-free `weights_sha256` vector `a8b63ca070f293f2b25ca6b06b44407eb517d11efd519e218ae1449a9db55f57`, `compute_weights_sha256_v2`, `drafter.target` + `hot_vocab` validation), CPU quantizer (`quantize_linear_fitq2`, `quantize_row_table_fitq2`), and closed-form `+0 B` `heal_s_row_fitq2`.
  - Cross-verified bit-for-bit against upstream `Morrowmake/fitq` `vectors_v2/` (`single == sharded weights_sha256` `7fdcae7b8667a0a3435752005d992deffb71dbf966591b3de7013256742a7862`, `33/33` decoded tensors, `e2e_256x512` `15/15` codes `dot_u8_sha256` + `dot_s8` + `max_y_rot=0.00e+00`, `max_y_a8=0.00e+00`) and stock `safetensors.safe_open`.
  - `tests/test_fitq2.py`, `tools/check_xeno_spec.py`, `.github/workflows/ci.yml`: CMake Release `-DXENO_WARNINGS_AS_ERRORS=ON` CTest `31/31` passed (`fitq2_v2_verification` `0.44 s`), `pytest` `13/13` passed, `check_xeno_spec.py` PASS (`19/19` v1.0 + `19/19` v2.0 + container v2), `--plant-fault all` `6/6` caught (`missed=[]`, `rc=1`).
- **2026-12-23 — `FITQ` C99/AVX2, `UE8M0` `s2_col_s2` bench, `EcoSpec`, conformance gate & `v7` bounds fix (`c13ce63`, `435705a`, `586be89`, `1687c78`, `4532ca9`)**:
  - `core/xeno_fitq.h`, `tests/fitq_vectors.txt`, `benchmarks/bench_fitq_avx2.c`, `benchmarks/bench_fitq_vs_xtfq.py`: C99 reference + AVX2 SWAR `t2`–`t6` decoder (`19/19` §6.8 vectors, `1000/1000` random tiles `memcmp=0`, `0.338–0.921 ns/w`, `40×–179×` vs scalar) and direct-INT8 `fitq_linear_avx2` (`maxErr=0`; `[4864×896], M=16`: `t4=5.313 ms`, `1.98×` vs `m8b=10.501 ms`).
  - `benchmarks/bench_ue8m0_scales.c`, `benchmarks/bench_ue8m0_real.py`, `xeno_py/xeno_py/expert_pager.py`, `recipes/mistral5-nano-dgx-spark/`: `XNF8-row` beats `s2_col_s2` on `5/6` real Qwen2.5-0.5B layers (`3.89×–4.69×` vs `3.49×–3.81×`), while `s2_col_s2` decodes `1.5–1.7×` faster (`0.58–0.65 ns/scale`, `O(1)` stride for `KG≥16`); `EcoSpecSignatureTable` (256 KiB `bit_count()`); DGX Spark `GB10` recipe (`zero_copy=0`).
  - `xeno_py/xeno_py/{v7,tfq,pack_store,dflash_tree}.py`, `tools/check_xeno_spec.py`, `core/xeno_fp8.c`, `.github/workflows/ci.yml`: fixes `0xC0000005` OOB crash on corrupted `v7` `off_bytes`; adds Win32 shims in `core/xeno_fp8.c`; wires `check_xeno_spec.py` (`--plant-fault all`: `5/5` caught) into CI; adds `drafter.target` SHA-256 binding helper.
  - `core/xeno_fp8.{h,c}`, `cli/xeno_xnf8.c` (`c13ce63`): 16-thread persistent-pool row scatter & zero-bin `TP=2 → TP=1` shard merger; `tools/xeno_xpv4_mcp.c` (`435705a`): `avx512`/`neon` health fields; `4532ca9`: pertinent 2026-12-20 docs & `HESTON-1/2` corrigenda.
- **2026-12-22 — `SimpleLoop` C99 loop engine & Python `LoopKV` runtime (`d1fb295`)**:
  - `core/xeno_loop_engine.h`, `tests/test_loop_engine.c`, `CMakeLists.txt`: Split-3 BF16→FP32 decomposition & chunked `K=64` GEMV (`1024/1024 bit-exact`, `gemv3_max_rel=4.439e-06`), stable `O(B+R)` `xeno_depth_sort_batch`, `mean+last` depth head, `O(1)` sparse state checkpoint geometry (`XENO_STATE_NO_CHECKPOINTS = 1 << 62`), `XenoLFlashModeChooser` bandit, and bit-preserving `xeno_loop_retrofit_gate_f32` (`g == ±0.0f` incl. `-0.0f` & `Inf` delta). Verified AVX2 & scalar: `19076 checks, 0 fails`; CTest `4/4 PASS`; CI `50974683457` `9/9 PASS` including `macos-arm64`.
  - `xeno_py/xeno_py/loop_runtime.py`, `xeno_py/xeno_py/__init__.py` (11 root exports), `tests/test_loop_runtime.py`: `LoopSpec`, `CacheLayout.from_policy` (`per_loop`/`last_loop`/`share_prev`/`first_global_window`), `StateCheckpoints`, `DepthSortedBatch`, `DepthHead`, `DepthNamespacedRadixKVCache` with `LoopKV` XOR-delta+`v7` lossless compression (`0.5574` vs `0.6621` no-XOR, `memcmp == 0`), and `split3_bf16`/`gemv_split3_bf16` (zero PyTorch; `pytest` `30/30`).
- **2026-12-22 — `knapcio/ds41-fast` lossless jewels (`48da6b7`)**:
  - `core/xeno_ds41_jewels.h`, `core/xeno_fp8.{h,c}`, `tests/test_ds41_jewels.c`, `tests/test_xnf8.c`: Split-Nibble INT8 bijection (`256/256`, `0` argmax misses, `3.6%` exact evals), Philox4x32 integer Gumbel-Max + Pass-1 bounds (`50000` samples, `0` violations, zero `log()`), Dinkelbach Dynamic-K + OCO depth calibrator, `MoE-TETRIS` 384-bit allocator, `UE8M0` hybrid `XNF8_SC_DELTA_SPAN 3u` + `Xnf8StepPrefetchCache` `O(1)` reset, Higham-certified pruning (`finalized=0` guard), and `NaN/Inf` quarantine (`51545 checks`, `test_xnf8` `10/10`).
  - `xeno_py/xeno_py/{tage_ras,ds41_jewels}.py`, `tests/test_ds41_jewels.py`: `GeometricTagePredictor`, `StructuralRas`, `TageRasDrafter`, `SplitNibbleCertHead`, `OcoDepthCalibrator`, `MoeTetrisAllocator`, `NumericQuarantineGuard` (`pytest` `39/39`).
- **2026-12-22 — SAGE-REXL3-inspired upgrades (`d36df08`, `973cc69`)**:
  - `core/xeno_fp8.{h,c}`: `XNF8_OPEN_DIRECT` (`O_DIRECT`/`F_NOCACHE` with buffered fallback), `XNF8_OPEN_DIRECT_STRICT`, `XNF8_OPEN_DONTNEED`, 4096B-aligned `pread_aligned_direct`, and deduplicated `xnf8_read_groups_batch` (`direct=1`, `batch_unique=3/6`, `DONTNEED OK`); added `_DARWIN_C_SOURCE` guard on macOS (`973cc69`) fixing pre-existing `_SC_NPROCESSORS_ONLN` AppleClang error.
  - `core/xeno_dflash_tree.h` & `xeno_py/xeno_py/dflash_tree.py`: `XenoAdaptiveSpecBudget` / `AdaptiveSpecBudget` online EMA acceptance + latency budget tuner (bit-exact C99 AVX2/scalar/Python parity: `k_sum=866`, `fnv=997bfed3`).
  - `xeno_py/xeno_py/pack_store.py`: stdlib-only `SealedPackManifest`, cross-variant hardlink `deduplicate_shared_shards`, `PackProcessGuard`, and exhaustive `evaluate_smoke_gate`.
  - Chunk-grid invariance falsification tests (`HybridConvKVState`: `max_conv_err=0.0`, `max_attn_err=7.772e-16`; `XenoPrefixKVCache`: identical hashes/payloads/KV across `chunk ∈ {16, 32, 64}`).
- **2026-12-22 — Strata v0.2.37-inspired upgrades & `v7.py` ND-pad fix (`681e7c8`)**:
  - Fixed `xeno_py/xeno_py/v7.py` ND-pad bug via `.ravel()` before `np.pad` (with multi-dim regression test).
  - `core/xeno_dflash_tree.h`: `XenoNibbleLRU8`, `xeno_fast_i2f_magic` (`0`-ULP exact), `xeno_df_gemm_f32_tree_x4` (`1.67×–1.68×` at `M=15/32` AVX2).
  - `xeno_py/xeno_py/{dflash_tree,prefix_kv_cache,expert_pager}.py`: `O(n)` `SuffixAutomatonDrafter` (`31.9–33.1 ms` on 16k), `HybridDFlashSAMDrafter`, `select_selector_dtype`, transactional `begin_tx`/`commit_tx`/`rollback_tx`, `ReasoningHistoryRestorer`, cgroup/host `detect_host_kv_budget_bytes`, `PackedNibbleLRU8Set`, `ExpertPager.{seed_from_prefill,pin_cache_complement}`.
- **2026-12-22 — Kimi K3.2 Prefix KV Cache (`4da26ea`) & LFM3-DFlash2 (`e2cb6b7`, `b763a60`)**:
  - `xeno_py/xeno_py/prefix_kv_cache.py`: `XenoPrefixKVCache` (chained SHA-256 Radix blocks, `v7` lossless BF16 ratio `0.6626`, leaf-first LRU eviction, hybrid `conv_states`, `.xpkv` disk vault + 1-bit tamper trap).
  - `core/xeno_dflash_tree.h` & `xeno_py/xeno_py/dflash_tree.py`: dynamic tree drafting, greedy & rejection tree verification, hybrid conv/KV tree state with rollback, hot-tier Cauchy-Schwarz vocab head (`XENO_DF_CHECK` `-DNDEBUG`-safe).

- **GOAL 2026-12-20 (evening) — llama.cpp TQ1_0 hook breakthrough (`B2`)**:
  - `XENO_B2=1` (2 bits/trit, shift-and-mask digits, 4 rows x 2 tokens sharing weight loads): paired rerun `50665358257` pp16 `1.284x` / tg8 `1.522x` vs stock, beats same-run B243 both; PPL bit-identical to B243; RAM `125.93%` of TQ1_0. First run invalid (dispatch gate), corrected on #89.
  - **XVM hot-set aging-LFU** (`XENO_OS_HOTSET=2`): LFU regression `31.90/32.22 s` removed at `17.39/17.49 s` (`0.55x/0.54x`), PPL bit-identical; robustness win only, env-gated off.
  - **KV aging gamma sweep**: negative - no aging beats `tail` on real output cosine at 8x/4x (runs `50659440916`, `50661402316`, `50662925830`, `50665358257`).

## [1.0.0] - 2026-12-16

- **Frontier Wave 2 (10/10 features verified)**:
  - Frontier 8 LFM3 exact verification: `64/64` argmax and `6,144/6,144` Top-1 match against dense oracle.
  - Real cross-model KV Bridge (`0.5B -> 1.5B`): `86.99%` Top-10 agreement with `0` re-prefill.
  - Pinned H2D Expert Pager: `199.5 MB` streamed in `16.62 MB` VRAM at `11.15 GB/s`.
- **Standalone CUDA `sm_75` (T4) verification**:
  - `xeno_vocab_horizon.cu`: `0.126 ms`, `50.17x` speedup, `99.79%` pruned on the 512-cluster control.
  - `Top7`: `0.209 ms`; `Holder KV`: `19.60x` speedup; `Wave3D`: `61.86x` speedup.
- **Post-RoPE real-KV pruning**:
  - At `T=8192`: `78.91%` (m18) / `86.33%` (m10) peak-head pruning, `0` false negatives, `max|diff| = 1.49e-8`.
- **Showcase demos & packaging**:
  - 3 runnable real-world showcase demos under `examples/showcase/` (`01_zero_rebuild_private_rag.py`, `02_tamperproof_checkpoint_vault.py`, `03_fixed_ram_moe_and_kv_bridge.py`), regression-tested in GitHub CI.
  - PyPI `xenocodec` 4-OS wheel pipeline (`.github/workflows/publish-pypi.yml`: `ubuntu-latest`, `ubuntu-24.04-arm`, `macos-latest` arm64, `windows-latest` for CPython 3.10–3.12 + sdist `twine check`).
- **XPv4 INT8 pre-filter & native benchmarks**:
  - XPv4 INT8 pre-filter tier (opt-in): `xeno_xpv4_build_i8` +
    `xeno_xpv4_topk_i8`, an exact top-k that scans 1-byte/coord keys with a
    rigorous per-row upper bound and re-ranks survivors on the FP32 keys.
    400/400 exact vs `xeno_xpv4_topk` (gamma 0/1), 1.50x at N=1M (min over runs),
    3.56x fewer key bytes. Default memory is unchanged unless the tier is built.
  - `tests/test_topk_i8.c` (exactness) and the XPV4 benchmarks are now CMake
    targets; `docs/OPT_XPV4_FINDINGS.md` records what was measured, what was
    rejected (8-wide SIMD, 0.78x) and why 100x is unreachable on isotropic data.
  - `benchmarks/RESULTS_XPV4_NATIVE_MINGW.md`: the native C kernel compiled and
    measured on this machine (codex_v8 17/17 and unprecedented 4/4 pass; Top-8 is
    10-15x on clustered data at 99.9 % pruned, but 0.58-1.23x on isotropic).

## 0.9.1 (2026-12-12)

- Mode `0x08`: 2-bit index into a 4-value full-bf16 palette (73 B / 256
  weights). Ternary `{-1,0,+1}` blocks land there and are the first case where
  the packed layer beats dense at batch 1 on CPU (1.33-1.51x, 85 % of the
  block-linear bytes saved).
- `scripts/real_model_check.py`: pack a real HF causal LM and report bytes,
  logit delta, prefill and decode time.
- `bench_tok_s.py --ternary` and a corrected memory ratio (the denominator no
  longer counts the untouched dense `lm_head`).
- `examples/quickstart.py`, `CITATION.cff`, `docs/BUILD.md`.
- Published on PyPI: sdist + win_amd64 wheel.

## 0.9.0

- `.xnt` streaming loader: 2.0-2.2x faster in-place decode, bit-exact.
- `XenoInfLinear` as a real `nn.Module`, swappable into a model.

## 0.9

- XENO-BF16 v0.9: adaptive block modes (Top7-3Bit `0x07`, NF12 `0x06`, ...),
  zero-aware tANS storage, fused in-register GEMV, AVX2/AVX-512 dispatch.
- `xeno_exact`, `LoopKV v2`, SuperSpear kernels.
