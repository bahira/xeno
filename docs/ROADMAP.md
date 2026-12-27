# Roadmap

This roadmap follows the project's one rule (`CONTRIBUTING.md`): **every number is measured, and every claim says what it does not cover.** Items are labelled:

- **[measured]** — a number exists in a results file or test in this repo.
- **[built]** — the code exists and passes tests, but no external comparison has been run.
- **[not measured]** — planned work. No number is claimed, and none should be quoted until it is in a `RESULTS_*.md`.

Current release: `0.9.1` (`CHANGELOG.md`, `pyproject.toml`).

---

## Done

### XPv4 exact vector search

- **[measured]** Exact top-k search with pruning: `0.129 ms` at 1M vectors (`1,085×`) in the Codex v8.0 suite (`README.md`, "XPv4 Codex v8.0" row).
- **[measured]** On clustered data, 10-15× at 99.9 % pruned; on isotropic data only 0.58-1.23× (`benchmarks/RESULTS_XPV4_NATIVE_MINGW.md`, summarised in `CHANGELOG.md`). The honest boundary: pruning pays on clustered data, not on isotropic data.
- **[measured]** INT8 pre-filter with exact re-rank on FP32 survivors: 400/400 exact vs the FP32 top-k, 1.50× at N=1M (min over runs), 3.56× fewer key bytes (`CHANGELOG.md`, `tests/test_topk_i8.c`). **This is in the `Unreleased` section, not yet in a published version**; it is opt-in and the default memory is unchanged unless the tier is built.

### Packaging and archival

- **[measured]** PyPI package `xenocodec` `0.9.1` (sdist + multi-platform `cibuildwheel` matrix in `.github/workflows/publish-pypi.yml`, `CHANGELOG.md` 0.9.1).
- **[built]** Compressed HF model `ichibanm/Qwen4-35B-A3B-XENO` (33/33 shards verified bit-exact `SHA-256`, referenced in `index.html` and `README.md`).
- **[built]** Zenodo archive of the release (`CITATION.cff` / DOI `10.5281/zenodo.25122211`).
- **[measured]** CI: full CTest suite (23/23 suites with ASAN/UBSAN) and the Python suite pass on the maintained platforms.

### Core codec & CPU Reference Baselines

- **[measured]** BF16 storage `66.40 %`, live RAM `72.54 %`, 290/290 real tensors `memcmp == 0` on Qwen2.5-0.5B (`README.md`).
- **[measured]** Heterogeneous CPU corpus (`73,378 B`): XENO `32.65 %` vs `lzma` `44.39 %`, `bz2 -9` `48.09 %`, `zlib -9` `49.68 %` (`memcmp == 0`).
- **[measured]** `.xnt` streaming loader, bit-exact with SHA-256 checks (`README.md`, `CHANGELOG.md` 0.9.0).

---

## Next (prioritized)

### P0 - Reproducibility

- **Dockerfile** - **[built]** `Dockerfile` (dev/bench container: full CMake + CTest at build) and `Dockerfile.mcp` (minimal MCP server image) exist and are tracked. The "one command on a clean machine" gate is only partially verified end-to-end.
- **SHA-256 manifest for the HF shards** - **[measured]** All 33/33 shards on `ichibanm/Qwen4-35B-A3B-XENO` have been verified with 0 mismatches; publish a standalone `SHA256SUMS.txt` next to the HF release.

### P1 - Robustness

- **ASAN/UBSAN in CI** - **[measured]** Already runs on Linux for the XPv4 and CTest suites (`README.md`).
- **macOS / ARM64 CI** - **[built]** Multi-OS wheel matrix added via `cibuildwheel` (`publish-pypi.yml`); native NEON SIMD remains unimplemented (arm64 uses the bit-exact C99 scalar fallback).

### P2 - Community and trust docs

- **[built]** This roadmap, `SECURITY.md`, `CODE_OF_CONDUCT.md`.

### P3 - External comparisons (Measured vs Not Measured)

- **CPU lossless compressors (`zstd`, `lzma`, `zlib`, `bz2`)** - **[measured]** Benchmarked on CPU against XENO-2765-C and XENO-CPU v6 (`66.22 %` vs `lzma` / `bz2`, `375×–673×` faster decode).
- **LLM inference runtimes (`llama.cpp` / GGUF, `bitnet.cpp`, `vLLM`, `SGLang`, `ExLlamaV3`)** - **[not measured]** No head-to-head compression ratio or end-to-end token throughput comparison has been run against GGUF quantization or `bitnet.cpp` (XENO is lossless `BF16`, whereas GGUF/BitNet are lossy). What exists is a `llama.cpp` prefill parity check (`96.9 %`, `README.md`).
- **Non-T4 GPUs (`Ampere`, `Hopper`, `Ada`, `GB10 sm_121`)** - Standalone C++/CUDA suites **and PyTorch E2E `Qwen2.5-0.5B-Instruct` `CUDAGraph`** are **[measured]** on **`GB10 sm_121`** (`GO=25 NO-GO=9 FAIL=0`, [`docs/data/gb10_breakthrough_receipt_2026_12_26.json`](data/gb10_breakthrough_receipt_2026_12_26.json); E2E `10/10` invariants PASS, [`docs/data/gb10_e2e_qwen_receipt_2026_12_26.json`](data/gb10_e2e_qwen_receipt_2026_12_26.json), `sha256: 13426dbf594d4a2a9dda7ee314fbb9e1654e710c45c3436e817cbbe7dd713239`); `Ampere`, `Hopper`, and `Ada` remain **[not measured]**.

### P4 - Recent Synergy Additions (Dec 2026)

- **ZipKV AVX2 `vpshufb` + Certified B&B-Pruned Compressed Attention + DeltaNet `verify_chunk` / `StateVault`** - **[measured]** CPU receipt ([`docs/SPEED_BREAKTHROUGH_2026-12-26.md`](SPEED_BREAKTHROUGH_2026-12-26.md), [`docs/data/breakthroughs_2026_12_26.json`](data/breakthroughs_2026_12_26.json)): SplitZip BF16 decode `7.495 GB/s` (**`5.03×`** vs scalar, `memcmp == 0`); fused Nibble-12b attention **`4.94×–6.12×`** vs scalar (`err <= 4.28e-08`); certified B&B (`4K, d=128`, `0` box violations) prunes **`90.62%`** pages (**`4.34×`** vs dense BF16, `err = 2.79e-06 <= cert_ub`); `deltanet_verify_chunk` `max_err = 0.0` (`1.09×–2.38×` AVX2+OMP), `DeltaNetStateVault` `0.814×–0.857×` bit-exact.
- **ZipKV (`SplitZip` BF16/FP8 + `AdaCode` BF16 + `ZipSlab` + fused Nibble-12b attention)** - **[measured]** CPU C99/ASan/CTest/FTLC-wired (`core/xeno_zipkv.h`, `xeno_py/xeno_py/zipkv.py`, `docs/data/zipkv_synergy_claims.json`): on real `SmolLM2-135M-Instruct` BF16 KV, SplitZip `0.751756` (`24.82%` saved, `memcmp == 0`), AdaCode `0.751105` (`24.89%` saved, `memcmp == 0`), ZipSlab `1.25×` capacity gain (`0` ext. frag), fused attention `max_abs_err = 5e-09`. CUDA v1+v2 + Full-Stack v4 bridge (`core/cuda/xeno_zipkv_cuda.cu`, `benchmarks/xeno_zipkv_cuda_bridge.cu`) are **[measured]** on Tesla T4 `sm_75` (`docs/data/t4_breakthrough_receipt_2026_12_26.json`, `git_sha: 88ae98c`, PyTorch `2.14.1+cu130`, **`18/18` PASS**): BF16 v2 `vec8` **`115.473 GB/s`** (`1.52×`, `memcmp == 0`), FP8 E5M2 `84.372 GB/s` (`memcmp == 0`), Nibble-12b `4K d=128` Split-K **`45.40 us`** (**`108.49×`**, `err = 5.588e-09`); E2E `Qwen2.5-0.5B-Instruct` Graph **`124.17 / 113.67 / 101.92 / 785.07 tok/s`** (**`3.413× / 3.063× / 3.008× / 2.745×`** vs FP16 SDPA, `64/64` & `384/384` exact greedy match, **`-121.5 to -1,179.0 MB`** peak VRAM, `0` box violations, `0` escape overflows); micro `per_hq_vec` beats `shared` on all 7 geometries (up to **`3.460×`** `Qwen2.5-0.5B 4K` and **`1.096×`** `Llama-8B-GQA 4K`). Honest boundaries: 1-stage L2-ball `Vocab-Horizon` (`1.60%–1.63%` pruned, `0.744×` B=1 / `0.096×` B=8) is auto-gated off in v4, `Holder-KV` `cutoff=20.0` prunes `0.0%`, and `Llama-8B-GQA B=4 T=4096` is `0.620×` vs Flash/cuDNN SDPA. **`GB10 sm_121` standalone & PyTorch E2E** are **[measured]** (`127.41 GB/s` BF16 v2, `137.56 GB/s` FP8, `102.96×` Split-K; **Full-Stack v4 E2E `123.58 / 112.83 / 105.50 / 880.34 tok/s`**, **`1.352× / 1.137× / 1.097× / 1.144×`** vs SDPA, `64/64` & `384/384` exact, **`-73.8 to -1,133.8 MB`** VRAM, [`gb10_e2e_qwen_receipt_2026_12_26.json`](data/gb10_e2e_qwen_receipt_2026_12_26.json) `sha256: 13426dbf594d4a2a9dda7ee314fbb9e1654e710c45c3436e817cbbe7dd713239`; honest micro: `per_hq_vec` trails GB10 Flash/cuDNN SDPA `0.197×–0.744×`).
- **Qwen4-35B-A3B GatedDeltaNet CUDA & DeepSeek-V4.1 Absorbed MLA `c_KV` SplitZip CUDA (`TensorFold v1.4.10` aligned)** - **[measured]** on Tesla T4 `sm_75` (`18/18` PASS, Receipt `(6)` `88ae98c`, [`docs/QWEN4_DEEPSEEK_V41_BOOSTS_2026-12-26.md`](QWEN4_DEEPSEEK_V41_BOOSTS_2026-12-26.md)) **and standalone DGX Spark GB10 `sm_121`** ([`docs/data/gb10_breakthrough_receipt_2026_12_26.json`](data/gb10_breakthrough_receipt_2026_12_26.json), `sha256: 35c853076b206f88c786c261f39c785239553a3fd5844fe0a79ce77a70c0543d`, `eval_gb10_receipt.py`: `GO=25 NO-GO=9 FAIL=0`): [`core/cuda/xeno_deltanet_cuda.cu`](../core/cuda/xeno_deltanet_cuda.cu) (GB10 `K=4/8/16`: **`2.546× / 3.292× / 4.021×`**, **`744.1–1,173.6 GB/s`**, `xor_diffs = 0`), [`core/cuda/xeno_mla_zipkv_cuda.cu`](../core/cuda/xeno_mla_zipkv_cuda.cu) (GB10 `memcmp == 0`, `0` box viol., `0.979×–1.026×`, `max_abs_err = 0.0`), and [`core/cuda/xeno_dsv41_csa2_kv_cuda.cu`](../core/cuda/xeno_dsv41_csa2_kv_cuda.cu) (TensorFold `448+64` CSA2: opt-in Q4-SPEAR `368 B/tok` **`0.630×` (`-37.0%` KV UMA)**, **`1.025×–1.072×`**, `cos=0.9949–0.9969`; honest `NO-GO` on lossless `SplitZip-FP8 E4M3` due to `3.26%` escape rate on tile-scaled E4M3).
- **SuperSpear Exact Policies & Opt-In MAX-SPEED CUDA Suite** - **[measured]** on Tesla T4 `sm_75` (`22/22` PASS, Receipt `(7)` `367c188`; Receipt `(9)` `f34bae4` `173.93 / 155.86 / 134.48 / 490.71 tok/s`, `100.0%` greedy agree) **and DGX Spark GB10 `sm_121` (standalone + PyTorch E2E)**: [`core/xeno_spear_policy.h`](../core/xeno_spear_policy.h) + [`core/cuda/xeno_maxspeed_cuda.cu`](../core/cuda/xeno_maxspeed_cuda.cu) — GB10 exact `Learned CDF u32` (**`2.284×`**, `0` mismatches), W4A16 GEMV `B=1` (**`9.651×`**, `1,412.9 GB/s`; `B=8` `0.977×` `NO-GO`), fused SwiGLU (**`4.668×`**, `1,022.0 GB/s`), MLA Q4 `evict50` **`1.822×–1.967×`**, DeltaNet BF16-state **`12.34–51.21 us`** (`cos=0.99999`). **PyTorch E2E `Qwen2.5-0.5B` Graph (`verified_gb10_sm121`, [`gb10_e2e_qwen_receipt_2026_12_26.json`](data/gb10_e2e_qwen_receipt_2026_12_26.json) `sha256: 13426dbf594d4a2a9dda7ee314fbb9e1654e710c45c3436e817cbbe7dd713239`)**: **`204.55 / 188.57 / 169.32 / 652.81 tok/s`** (**`2.175× / 1.905× / 1.750× / 0.834×`**, **`100.0%` greedy agree**, `-72.6 to -1,133.2 MB` VRAM).
- **Opt-In ULTRA-SPEED v1/v2 Turbo (`[measured]` T4 Receipt `(9)` `f34bae4`, `26/26` PASS & GB10 v1/v2 Turbo standalone + PyTorch E2E, `ultra_v2_gb10_sm121: verified_gb10_sm121`)** - T4 v2 Turbo (`sha256: f59144dd5aa2dcadbd7f56d1baa280197e8f24cadf60136a21d59f9c54080027`): Q4 GEMV **`95.23 us` (`6.641×`, `352.35 GB/s`)**, SwiGLU **`54.82 us` (`4.597×`)**, Q2 GEMV `4K×4K` **`42.91 us` (`8.615×`, `781.97 GB/s`)**, `lm_head b1_q4_us` **`867.91 us` (`3.780×`)**, GQA Q4 win576 **`3.291× / 4.525×`**, `ultra_q4_full` **`335.45 / 274.32 / 223.00 tok/s`** (`9.421× / 7.469× / 7.536×`, greedy `75.0% / 100.0% / 100.0%`), `ultra_q4_win576` **`330.43 / 324.60 / 325.59 tok/s`**, `ultra_mix_q4attn_q2mlp` **`NO-GO`** in raw PTQ (`1.56%–3.12%` greedy agree). **GB10 v2 Turbo standalone** (`sha256: 35c853076b206f88c786c261f39c785239553a3fd5844fe0a79ce77a70c0543d`, `GO=25 NO-GO=9 FAIL=0`, `21/21` invariants PASS): Q4 GEMV `B=1` **`23.75 us` (`9.651×`, `1,412.9 GB/s`)**, SwiGLU **`17.06 us` (`4.668×`, `1,022.0 GB/s`)**, `Q2-SPEAR` **`24.30 / 197.58 us` (`7.888× / 6.819×`, `1,380.8 / 1,378.0 GB/s`)**, `lm_head b1_q4_us` **`304.67 us` (`4.650×`, `893.7 GB/s`)** vs fused `619.65 us` (`2.286×`), `QKV` **`4.701× / 4.077×`**, `GQA Q4 win576` **`2.942× / 2.948×`**. **GB10 PyTorch E2E `Qwen2.5-0.5B` Graph** ([`gb10_e2e_qwen_receipt_2026_12_26.json`](data/gb10_e2e_qwen_receipt_2026_12_26.json), `sha256: 13426dbf594d4a2a9dda7ee314fbb9e1654e710c45c3436e817cbbe7dd713239`, `10/10` invariants PASS): **`ultra_q4_full` `400.15 / 300.72 / 230.77 tok/s`** (**`4.257× / 3.016× / 2.380×`**, **`100.0%` greedy agree**), `ultra_q4_win576` **`399.72 / 389.05 / 396.86 tok/s`** (`100.0% / 4.69% / 10.94%`), raw PTQ `ultra_mix_q4attn_q2mlp` (`438.10 / 324.43 / 241.74 tok/s`, greedy `1.56%–4.69%`) & `ultra_q2_ceiling` (`467.18 / 458.13 / 460.78 tok/s`, greedy `1.56%`) honest **`NO-GO`**.
- **GatedDeltaNet, LastKV & HKV-L4 (`core/xeno_{deltanet,lastkv,hkv_l4}.h`)** - **[built]** Verified on CPU unit suites + `FTLC 0.4.23` cross-check CI; full real-model GPU end-to-end PPL/tok/s is **[not measured]**.
- **Superspear certified primitives & GB10 receipt gate (PR #104)** - **[measured]** `core/xeno_spear_certified.h` (`0` false negatives B&B filter, `0` mismatch learned CDF index), `recipes/fitq2-dgx-spark/eval_gb10_receipt.py` CPU-verified.
- **XENO-FRONTIER v0.2 (PR #103)** - **[measured]** Pipeline smoke-verified on CPU (`SmolLM2-135M-Instruct`, `XV7A-v2-packed` ratio `0.712229` bit-exact, Ed25519 receipts); no frontier model trained (**[not measured]** at scale).
- **5-Repo Ecosystem Synergies `S1–S4` (`xeno` × `xpv4-quantum-d128` × `omega-inference` × `superspear` × `SpearVM`)** - **[measured]** on CPU ([`docs/ECOSYSTEM_SYNERGY_AUDIT_2026-12-26.md`](ECOSYSTEM_SYNERGY_AUDIT_2026-12-26.md), [`docs/data/ecosystem_synergy_receipt_2026_12_26.json`](data/ecosystem_synergy_receipt_2026_12_26.json), `sha256: 7c580e7b1a491f17408767f71121bb20be8eaad6b828ec87b8a1b409dd61a6f8`, **`checks=3953 fails=0`** AVX2/scalar/ASan+UBSan): [`core/xeno_e8_codec.h`](../core/xeno_e8_codec.h) (`Q2-H8-HADAMARD` `2.25 bits/w`: **`10.08–10.12 dB`** vs `Q2-SPEAR` `3.86–9.42 dB`, **`cos=0.9746`** w/ EQ+FWHT on mixed outliers; CUDA port [`core/cuda/xeno_e8_cuda.cu`](../core/cuda/xeno_e8_cuda.cu) **[built]**, `q2_h8_cuda_sm75: unverified_no_gpu`, `q2_h8_cuda_sm121: unverified_no_gpu` — diagnostic receipt [`docs/data/gb10_e8_cuda_receipt_2026_12_26.json`](data/gb10_e8_cuda_receipt_2026_12_26.json), `sha256: 5223e5eb159c87727a7d7751df97b7f1d1b61d1df2fb74adb1ac3a95693c403f`: out-of-L2 `4K×4K` **`3.30×–3.58×` / `1,094 GB/s`**, `lm_head` **`1,006.1 GB/s`**, `EQ` **`cos=0.9703`**, honest L2-warm `SwiGLU` **`0.753×` `NO-GO`**), [`core/xeno_thermo_attn.h`](../core/xeno_thermo_attn.h) (`79.88%` pruned `beta=24`, `100%` contained, honest `0.242×` `NO-GO` pending incremental sums), [`core/xeno_omega_dyadic.h`](../core/xeno_omega_dyadic.h) (`0` dyadic drift, **`98.44%`** envelope evals saved `T=0.5`, `64/64` exact), [`core/xeno_spear_policy.h`](../core/xeno_spear_policy.h) Sec. 7 (`DPCM8` **`48.28 dB`**, `res_var=0.00439`, `SPEAR-KV-SAR` **`+1.233 pts`** vs H2O synthetic).

---

## Known limits

- `x86_64` AVX2/AVX-512 is the optimized path; `arm64` uses a bit-exact C99 scalar fallback (NEON is not implemented).
- CUDA kernels are validated on `sm_75` (Tesla T4, incl. Full-Stack v3/v4 + MAX-SPEED + ULTRA-SPEED v2 Turbo E2E Graph) and on **`GB10 sm_121`** (standalone C++/CUDA suites `GO=25 NO-GO=9 FAIL=0` + PyTorch E2E `Qwen2.5-0.5B-Instruct` `CUDAGraph`, `10/10` invariants PASS, [`docs/data/gb10_e2e_qwen_receipt_2026_12_26.json`](data/gb10_e2e_qwen_receipt_2026_12_26.json)); `Hopper` / `Ada` remain unmeasured. On GB10 `sm_121`, native Flash/cuDNN SDPA + `24 MiB` L2 beats `ZipKV` micro `per_hq_vec`/`shared` (`0.197×–0.744×`), while Full-Stack v4 Graph still reaches `1.097×–1.352×` (`-73.8 to -1,133.8 MB` VRAM). Current 1-stage `Vocab-Horizon` (`1.6%–1.83%` pruned) adds overhead vs cuBLAS FP16 `lm_head` (`0.725×`/`0.527×` B=1, `0.096×`/`0.069×` B=8), `Holder-KV` `cutoff=20.0` prunes `0.0%`, and shared-`Hkv` micro trails SDPA on batched/`Llama-8B-GQA` (`0.29×–0.60×`).
- Open hardware-blocked issues: `#10` (Windows ProjFS requires admin + `projectedfslib.h`) and `#11` (WGSL Top7 GEMV on a real WebGPU device).
