# GitHub survey - `bahira` core repos

Read-only survey of 12 repositories (scope: xeno, xenocodec, xeno-photon, xeno-video,
xeno-zcomp, xeno-osfs, xeno-kv, xeno-llamacpp, xnt-gpu, xeno-u, xeno-cli, xeno-browser).
Metadata read with `gh repo view`; files read via `gh api` raw contents. Nothing was
re-run: every number below is **repo-published** and attributed to the file it came from.
Not read: full source bodies, CI logs, notebooks, most `docs/` sub-pages - see residual
risk at the end.

---

### xeno - C, last push 2026-12-19

- **Purpose:** Canonical monorepo: bit-exact lossless BF16 compression, XPv4 exact
  retrieval/pruning, XENO-OS transparent VFS, CUDA sm_75 kernels, Lean 4 proofs.
- **State:** active (most recently pushed repo in the set).
- **What exists:** `core/` (`bf16/`, `exact/`, `xpv4/`, `cuda/`, `xeno_core.h`,
  `xeno_xpv4_mmap.h`, `xeno_vocab_horizon.h`), `tools/`, `xeno_py/`, `proofs/AegisV10.lean`,
  `integrations/{llama.cpp,llm.asm,mcp,omarchy}/`, `xl/`, `cli/`, `osfs/`,
  `bindings/{mcp,npm,python}/`, `docs/data/` (claims manifests), `benchmarks/`, `papers/`,
  `tests/`, `web/`, `charts/`.
- **Reusable pieces:**
  - `core/bf16/xeno_bf16_v3.c` + `.h` - BF16 codec (v3), with `xeno_container.h`,
    `xeno_tans11_storage.c`, `xeno_platform.h`.
  - `core/xpv4/xeno_xpv4.c` + `.h`, `xeno_xpv4_scale.c` + `.h` - exact dual-bound pruning.
  - `core/xeno_xpv4_mmap.h` - out-of-core XPv4 mmap index.
  - `core/xeno_vocab_horizon.h` + `core/xeno_vocab_horizon_dll.c` - certified INT8
    argmax/top-k/Gumbel sampling.
  - `core/cuda/*.cu` - 8 standalone kernels (`xeno_holder_kv.cu`, `xeno_vocab_horizon.cu`,
    `xeno_vocab_horizon_2stage.cu`, `xeno_top7_3bit_v2.cu`, `xeno_qwen_top15.cu`,
    `xeno_wave3d.cu`, `xeno_dp4a_exact.cu`, `xeno_xpv4_dp4a.cu`).
  - `tools/` - integrity toolbelt: `xeno_ec.c` (K-of-N erasure), `xeno_bundle.c`,
    `xeno_stream.c`, `xeno_seal.c`, `xeno_guard.c`, `xeno_split.c`, `xeno_cdc.c`,
    `xeno_gc.c`, `xeno_shuffle.c`, `xeno_vdiff.c`, `xeno_probe.c`, `xeno_mini.c`,
    `xeno_log.c`, `xeno_repair.c` (GF(2) hole recovery), plus `xeno_xpv4_mcp.c`
    (zero-dependency C99 stdio MCP JSON-RPC server).
  - `proofs/AegisV10.lean` - machine-checked decoder invariants (Mersenne 2^61-1,
    AABB-L2, 48-bit rANS reciprocal division).
  - `docs/data/claims_*.json` + `tests/test_bench_regression.py` - every headline number
    is a committed JSON (metric, value, command, raw output, regression range) checked
    in CI. This traceability pattern is the most portable artifact in the repo.
  - `integrations/llama.cpp/` - `ggml_compute_forward_mul_mat` hook.
  - `xl/xeno_kernels.xl` + `xl/parity_driver.c` - XL kernels with parity driver.
- **Measured claims (repo-published):**
  - `Qwen4-35B-A3B` 33 shards: `113.65 GB -> 75.38 GB` (66.32%), `33/33` shards `memcmp == 0` (README).
  - `Qwen2.5-0.5B`: 66.40% disk (`942 -> 626 MiB`), 72.54% live RAM, 290/290 tensors verified (README).
  - XPv4 `INT8` prefilter: 0.827 ms local (`107.6x` on CI AVX-512); `XPv4Mmap` 1M/2M: `314x` RAM cut (`0.88/1.75 MiB`), 0 recall misses (README, `benchmarks/RESULTS_XPV4_INT8_MMAP.md`).
  - T4 CUDA: VocabHorizon fused LM-head 0.126 ms (`50.17x`), Hölder KV `19.60x`, Wave3D `61.86x`, Top7 GEMV 320.97 GB/s (`core/cuda/README.md`, `docs/data/t4_repro_2026-12-16.json`).
  - llama.cpp BF16 hook: `713.66 MiB` (75.75%), 169/169 PASS, `pp512 96.86 tok/s` (0.97x parity) (`integrations/llama.cpp/README.md`).
  - Real-model Qwen2.5-0.5B CPU: `0/8` argmax drift (`cos 0.999999762`); VocabHorizon 2-stage pruned `49.08%` rows, honest speed `0.46x` (`docs/VALIDATION_REAL_QWEN_2026-12-15.md`).
- **Negative results / dead ends (documented in README):**
  - Spectral pruning on dense `lm_head`: `0.91x` (slower than dense).
  - WMMA fused with decompression at `B=256`: `0.14x` vs cuBLAS on T4 - unpack to FP16 scratchpad first.
  - Eager `XenoInfLinear`: `0.24-0.58x` vs oneDNN; llama.cpp `tg128` `0.41x`.
  - Adjoint KV Bridge across different capacities (`0.5B 24L/64D -> 1.5B 28L/128D`): `PPL 12.32 -> 14,024` (fails end-to-end).
- **Harvest idea:** (1) lift the claims-manifest + regression-test pattern into any cross-repo capstone so every published number is machine-checkable; (2) reuse the integrity toolbelt (`xeno_ec.c`, `xeno_seal.c`, `xeno_vdiff.c`) as the packaging/verification layer for a multi-repo artifact.

---

### xenocodec - C, last push 2026-12-15

- **Purpose:** PyPI distribution (`pip install xenocodec`, `import xeno_py`) of the XENO BF16 codec with a compressed tensor container and exact vector index.
- **State:** active (recent; last push 2026-12-15).
- **What exists:** `xeno_py/{__init__.py, bf16.py, ratedistortion.py, tensors.py, v7.py, vectordb.py, xeno_core.dll, xeno_cross.h}`, `docs/IMPROVEMENTS.md`, `benchmarks/`, `tests/`, `pyproject.toml`.
- **Reusable pieces:**
  - `xeno_py/bf16.py`, `xeno_py/v7.py` - ctypes bindings around the prebuilt core.
  - `xeno_py/vectordb.py` - exact XPv4 vector index in Python.
  - `xeno_py/ratedistortion.py` - rate-distortion helper.
  - Packaging pattern: prebuilt native DLL shipped inside a pure-Python wheel (no compiler needed by users).
- **Measured claims (repo-published, README):**
  - Lossless BF16 round-trip ~66.17% on Gaussian weights vs 79.46% zlib-9, close to the 65.38% Shannon bound.
  - Fixed-format `v7` tier: ~3.8 GB/s decode.
- **Negative results / dead ends:** none documented in the README (only the Shannon-bound context).
- **Harvest idea:** the wheel-with-native-DLL packaging is the fastest way to distribute a C codec to users; `vectordb.py` is a ready-made exact index API for a capstone demo.

---

### xeno-photon - Jupyter Notebook, last push 2026-12-18

- **Purpose:** Reverse-engineering Fujitsu PHOTON and the XPv4 3-tier INT8 BVH with in-register AVX2 signed-interval pruning.
- **State:** active.
- **What exists:** `PAPER.md`, `CODEX-V5.md` .. `CODEX-V9.0.md`, `AUDIT-CODEX-V6.0.md` .. `AUDIT-CODEX-V9.0.md`, `AUDIT-XENO-PHOTON-V3.md`, `AUDIT-XENO-PHOTON-V4.md`, `SOURCES.md`, `SWEEP_RESULTS_2026-12-18.md`, `USECASES-V5.1.md`, `FEUILLE-DE-ROUTE-VALIDATION.md`, `code/` (`libxpv4.c/.h`, `xp_v3_portable.c`, `xp_v4_portable.c`, `xp_uc2_vecdb_portable.c`, `xpv4_torch.py`, `x_sharp_p.c`, `test_*.c`, `test_libxpv4.py`, `test_preconditioning.py`, `experiment_*.py`), `notebooks/` (`Qwen_XPv4_Colab.ipynb`, `Qwen_XPv4_Diagnostic_Colab.ipynb`, `XENOPLATO_LAST.ipynb`), `dashboard/`.
- **Reusable pieces:**
  - `code/libxpv4.c` + `libxpv4.h` - standalone XPv4 library (portable, no XENO core needed).
  - `code/xp_v4_portable.c`, `code/xp_v3_portable.c` - self-contained benchmark harnesses.
  - `code/xp_uc2_vecdb_portable.c` - exact vector-DB use case.
  - `.github/workflows/reproduce.yml` - CI that builds/runs every portable program and asserts oracle + bound checks (uploads raw logs as `reproduce-logs`).
  - The **audit-note pattern**: paper/codex archived verbatim + a separate `AUDIT-*.md` stating what was actually re-checked.
- **Measured claims (repo-published):**
  - Paper (1M tokens, D=64, single query): 0.555 ms vs 17.719 ms vanilla FP32 (`31.93x`), `cos_vs_GT = 1.0000`, 0.0015% chunks unpacked; B=8: 1,603.5 q/s (`50.13x`) (README / `PAPER.md`).
  - CI run 50366477355 (4 threads): `xp_v3_portable` 0/20000 bound violations, scaling 10.6x at 16K -> 329.7x at 1M, exact argmax everywhere; `xp_v4_portable` 15.8x -> 371.1x, strong needle `408.6x`, batch 14,977.8 q/s at B=8 and 17,997.1 q/s at B=16, `VmHWM 889.9 MiB`; vecdb Recall@1/10/50 = 100%, Top-1 `831x`; `test_vecdb_oracle` 0/108 failed (README).
  - `SWEEP_RESULTS_2026-12-18.md`: 1M context 283.5x (i8) / 227.2x (i4); shared-KV B=8 2739 q/s, 146 MiB index; PHOTON RecG loses the needle (`cos 0.0284`) where XPv4 keeps 0.99999.
- **Negative results / dead ends:**
  - `test_dream.c`, `test_lorenz.c`, `test_sel.c` not reproducible: they need `/tmp/xpv4_core.h` and core functions absent from the repo (README).
  - Reference implementation (`xp_v2.c`, `xp_interval.c`, `xeno_photon_core.c`) not published (README).
  - INT4 tier drops cosine to 0.98976-0.99640 at scale (SWEEP table).
- **Harvest idea:** `libxpv4.c/.h` + `reproduce.yml` is a portable, CI-verified exact-pruning engine that can be dropped into a capstone as the retrieval layer; the audit-note convention is a cheap way to keep claims honest across repos.

---

### xeno-video - Python, last push 2026-12-18

- **Purpose:** Lossless screen-capture video codec (C core + Python player/verifier), 4.5x smaller than FFV1 on screen content.
- **State:** active.
- **What exists:** `video/xeno_video.c` (codec: frames, motion, tANS), `video/player.py`, `video/verify_demo.py`, `video/bench_codec.py`, `video/bench_rivals.py`, `video/make_*.py` clip generators, `video/dbg_*.py`, `video/prof.py`, `data/screen.mp4`, `data/screen.xv`.
- **Reusable pieces:**
  - `video/xeno_video.c` - lossless inter-frame codec core.
  - `video/verify_demo.py` - frame-by-frame bit-exact verifier (the pattern: decode + compare against source).
  - `video/bench_rivals.py` - comparison against FFV1/utvideo/x264rgb.
- **Measured claims (repo-published, README):**
  - `data/screen.mp4` (640x480, 90 frames): 9.17% of raw, 57.2 fps verified / 96.6 fps `--no-verify` / 98.8 fps with `--keyint 300`.
  - Original screen capture: 3.60% of raw at 45 fps encode vs FFV1 16.2%, utvideo 26.6% (~4.5x smaller than FFV1); camera footage 35.9%.
  - `demo.xv`: 150 frames, 0 differences vs `demo.mp4`.
- **Negative results / dead ends:**
  - Camera footage much worse; x264rgb wins on pans (README).
  - Player is a reference decoder, not real-time (README).
  - The committed demo pair was inconsistent (`data/screen.xv` decoded 90/90 frames different) and had to be regenerated; frame type 4 is handled by `player.py` but missing from the header comment (stale comment) (README).
- **Harvest idea:** use it to record/compress agent session demos losslessly (screen content is exactly the target), with `verify_demo.py` as the acceptance gate.

---

### xeno-zcomp - C, last push 2026-12-18

- **Purpose:** GPR-only tANS compressor for the Linux `zram`/`zcomp` path, avoiding `kernel_fpu_begin()`.
- **State:** active.
- **What exists:** `xp_zcomp.c` (userspace codec), `xt_tans.h` (shared tANS-11 engine), `xt_tans_test.c`, `xeno_zcomp_kernel.c` (scomp `xeno` registration), `Kbuild`, `Makefile`, `zram/{README.md, apply.sh, backend_xeno.c, backend_xeno.h, test.sh, wsl-6.18.58.1.config.gz}`, `.github/workflows/zram-kernel.yml`.
- **Reusable pieces:**
  - `xt_tans.h` - 11-bit zero-gap tANS-11, 8 lanes, `_bzhi_u64`, 8 KiB L1 table, **no FPU/XMM/YMM state** - usable in kernel or userspace.
  - `xp_zcomp.c` - length-header + zero-padding wrapper (solves the tANS-11 short-stream tail).
  - `.github/workflows/zram-kernel.yml` - CI that builds a kernel tree and boots it in QEMU to assert a zram round-trip. Valuable CI technique.
- **Measured claims (repo-published, README):**
  - QEMU boot, 768 KiB round-trip bit-exact; `mm_stat` 786432 -> 388394 (49.4% on mixed text+zeros+urandom; urandom third is incompressible, so this is a floor).
  - Corpus table (i7-7660U, 1 MiB): zeros 0.00%, random 100.08%, text 54.72%, page 75% zero 35.09%, low entropy 37.51%; enc 54.4-173.3 MB/s, dec 114.9-285.6 MB/s; `memcmp == 0` on all five.
- **Negative results / dead ends:**
  - Module cannot be loaded into the running WSL kernel: modversion CRCs not reproducible off Microsoft's build farm (`module_layout 0x173c7815` differs). Verified via QEMU boot instead.
  - Raw byte model, no LZ front-end: incompressible data expands (100.08%).
  - Earlier 0.43-0.71 GiB/s decode figure not reproduced on a different corpus.
- **Harvest idea:** `xt_tans.h` is a dependency-free entropy coder for any kernel-adjacent or GPR-only context; the QEMU-boot CI recipe is reusable for any kernel artifact.

---

### xeno-osfs - C, last push 2026-12-15

- **Purpose:** Transparent compressed VFS: unchanged apps read/stat/mmap `.xeno` files on Linux (`LD_PRELOAD`) and Windows (Win32 IAT).
- **State:** active (last push 2026-12-15).
- **What exists:** `osfs/libxenofs.c`, `osfs/xenofs_pack.c`, `osfs/asm/`, `osfs/linux/xeno_uffd.c`, `osfs/win/{xenofs_win.c, xenofs_launcher.c, xeno_lazy.c, test_xenofs.ps1}`, `osfs/xl_bridge/`, `osfs/vm/` (XVM), `core/xeno_core.h`, `docs/{CI.md, dashboard.svg}`, `tests/`.
- **Reusable pieces:**
  - `osfs/libxenofs.c` - Linux `LD_PRELOAD` interposition (`open`/`statx`/`read`/`pread`/`splice`/`sendfile`/`copy_file_range`/`mmap` via `PROT_NONE` + `SIGSEGV`), bounded FIFO memfd eviction (`FALLOC_FL_PUNCH_HOLE`).
  - `osfs/win/xenofs_win.c` + launcher - Windows IAT hooking (`CreateFileW/A`, `GetFileAttributes`, `CreateFileMapping`, `ReadFile`).
  - `osfs/xenofs_pack.c` - auto-aligning `XNF2` v7 BF16 + `XN2G` 2 MiB chunk packer.
  - `osfs/asm/` - GAS + NASM AVX2 v7 block decoders (~10.8 GB/s).
  - `osfs/vm/` - XVM bytecode tensor VM with lazy paging.
- **Measured claims (repo-published, README):**
  - v2 suite 17/17, lazy suite 25/25 (128 MiB XN2G + 64 MiB XNF2 capped at 8 MiB memfd, corrupted input -> EIO/SIGBUS, 0 crashes).
  - `BIG=1`: 4.4 GiB virtual scanned bit-exactly on a 3.5 GiB RAM host; 338 MB/s dense / 1.7 GB/s sparse single-thread.
  - XL-in-XENO-OS: 8 MiB BF16 -> 6.30 MB XNF2 (75.13%), exact match across raw/eager/lazy stdio/lazy mmap.
  - XVM Linux: 36 MiB virtual BF16 in a 2 MiB window (18x) bit-exact, bound-skip 96/192 tiles, ACT `3.28x-43.53x`.
  - Windows: PASS (`os.path.exists`, `stat().st_size`, `mmap.mmap`, `certutil -hashfile`, XL, XVM `2.95x` / `1.41x`).
- **Negative results / dead ends:**
  - Not a kernel filesystem: `-static` binaries and raw syscalls bypass it (README).
  - Windows has no bounded eviction (ProjFS needs admin rights; unimplemented).
  - Random small uncached reads re-decode 32 KiB (XNF2) / 2 MiB (XN2G) per miss.
  - Lazy `fopen` returns `-1` for `fileno()`; writable `mmap` forces eager materialization on Linux.
- **Harvest idea:** this is the drop-in "weights stay compressed on disk" layer for any capstone that loads `.xnt`/`.xeno` checkpoints - reuse `osfs/libxenofs.c` + `xenofs_pack.c` instead of writing a loader.

---

### xeno-kv - C, last push 2026-12-16

- **Purpose:** KV-cache compression and pruning: RoPE-aware compression, Hölder-bound page pruning, semantic eviction, lazy tensor paging.
- **State:** archived (superseded by `bahira/xeno`).
- **What exists:** `xeno_rope_kv.c`, `xeno_system.c`, `xeno_common.h`, `xeno.h`, `xeno_rope_kv.c`, `features/07_kv_semantic_eviction.c`, `features/08_lazy_safetensors.c`, `xeno_next_89.c`.
- **Reusable pieces:**
  - `xeno_rope_kv.c` - RoPE KV in BF16, per-dimension AR(2), phi+ZigZag, tANS-11.
  - `xeno_system.c` - page pruning by the Hölder bound (`|<Q,K>| < sum_d |Q_d| * 2^(e_d+1)`, zero false negatives) + trained-draft acceptance.
  - `features/07_kv_semantic_eviction.c` - FIFO vs exponent-norm eviction under a 64K->4K budget.
  - `features/08_lazy_safetensors.c` - SIGSEGV demand paging of a compressed tensor (Linux only).
- **Measured claims (repo-published, README, 2C/4T Windows MinGW):**
  - `xeno_rope_kv`: 56.28%, `memcmp=OK` (re-verified 5 runs: 10.8-38.4 MiB/s enc, 42.4-62.1 MiB/s dec).
  - `xeno_system`: KV 73.39%, 508/512 pages pruned (99.2%), `FalsePruned=0`.
  - Eviction: FIFO recall 0/10 vs ExpNorm 10/10.
  - Lazy safetensors: accessed 200/2048 pages (9.8%), `memcmp=OK`.
- **Negative results / dead ends:**
  - 99.2% pruning only on smooth KV with 4 injected outlier pages; homogeneous KV pruned 0/512.
  - `FalsePruned=0` is against threshold `global_max - 0.5`, not a bit-exact guarantee.
  - AR(2) over 32768 steps accumulates BF16 rounding (rotation form is tighter).
  - `features/08` and `xeno_next_89.c` need POSIX `mmap`/signals only.
- **Harvest idea:** the exact Hölder page bound is a reusable pruning primitive; as an archived repo treat it as a read-only reference - the live copy is in `bahira/xeno`.

---

### xeno-llamacpp - C, last push 2026-12-17

- **Purpose:** Lossless GGUF sidecar compression (SHA-256 verified) and llama.cpp parity suite for XENO; also Q6/Q8 ggml types.
- **State:** active.
- **What exists:** `xeno_gguf.py`, `xeno_llamacpp.py`, `xeno_ggml_types.h`, `xeno_q6q8.h`, `xeno_sidecar.c`, `test_xeno_types.c`, `ppl_xeno_q6q8.c`, `ppl_xeno_q6q8.py`, `diag_xeno_q6q8.py`, `docs/{VERIFIED.md, PHOTON-REBUILT-NOTES.md, XENO_Q6_AVX2_PACK.md, OMNIBRIDGE_FLASH_LOAN_ARCHITECTURE.md}`, `scripts/build_xeno_log_dataset.py`, `tools/cortex_logit_lens_parity.py`.
- **Reusable pieces:**
  - `xeno_gguf.py` - `pack`/`unpack`: packs every BF16 tensor of a GGUF with `xenocodec` and keeps all other tensors + the GGUF prefix verbatim; rebuild is byte-exact and whole-file sha256-checked. This is the cleanest "lossless sidecar around a foreign format" example in the set.
  - `xeno_sidecar.c` - sidecar container with 4 KiB alignment and per-entry sha256, re-verified on read; also reads a real GGUF tensor table.
  - `docs/VERIFIED.md` - claim ledger with commands and limits.
- **Measured claims (repo-published, README):**
  - Qwen2.5-0.5B-Instruct BF16 GGUF: `994,156,608 B -> 662,913,024 B` sidecar (66.68%; BF16 payload 66.40%), rebuilt file sha256-identical (`fde39737...`).
  - Synthetic 64 Ki weights: Q6 cosine 0.993487 / max abs 3.12e+01; Q8 cosine 0.999590 / 8.11e+00; Q6 dot rel 9.2e-07; Q8 AVX2 vs scalar 9.0e-07.
  - End-to-end PPL (Qwen2.5-0.5B-Instruct, 512 tokens): fp32 31.387 -> xeno_q8 466.387 (14.86x), xeno_q6 706.148 (22.50x).
- **Negative results / dead ends:**
  - Q6/Q8 formats are lossy and **not usable for inference** (15-22x PPL blow-up); high weight cosine is misleading.
  - No llama.cpp patch: types are not registered in ggml; nothing changes a real model's runtime.
  - No VRAM comparison vs `Q6_K`/`Q8_0`; Q6 dot has no AVX2 kernel; dot products take F32 activations.
- **Harvest idea:** reuse `xeno_gguf.py` as the "wrap an existing ecosystem format losslessly" template; its honest PPL table is a good example of killing a feature with one end-to-end test before shipping.

---

### xnt-gpu - Cuda, last push 2026-12-18

- **Purpose:** CUDA `.xnt` block-parallel BF16 decoder and compressed-space GPU inference foundations for `sm_75`.
- **State:** archived (moved to `bahira/xeno/core/cuda`).
- **What exists:** `kernels/xnt_decode.cu` (modes 0/1/2/3), `kernels/xeno_gemv_v5.cu` (prototype), `tests/verify_decode.py`, `tests/reference_decode.py`, `xeno_linear.py` (XntLinear scaffolding), `notebooks/T4_verify.ipynb`, `PLAN.md`, `docs/dashboard.svg`.
- **Reusable pieces:**
  - `kernels/xnt_decode.cu` - one CUDA block per 16,384-weight XENO block; modes 0 (v7), 1 (v7e, 4 range streams), 2 (raw), 3 (packed shared-memory 4-stream).
  - `tests/verify_decode.py` + `tests/reference_decode.py` - value-by-value CPU-vs-GPU harness.
- **Measured claims (repo-published, README):**
  - M1 on Tesla T4: 16,777,216 BF16 values over 1024 mode-1 blocks bit-exact, 0.09 s GPU vs 0.36 s CPU (`3.9x`).
  - Mode 3 (2026-12-18): bit-exact 0/16,777,216 mismatches, 5.62x faster than mode 1 (3.858 vs 0.687 GB/s, 1024 blocks).
- **Negative results / dead ends:**
  - Fused GEMV (M2), `XntLinear` (M3), layer offload (M4): not accepted on T4.
  - Range coder streams decode serially; throughput needs tens of thousands of blocks in flight.
  - README internal inconsistency: the "Verified Status" bullet calls the mode-3 timing benchmark "awaiting a live T4 run", while "Honest Limits" reports it measured on 2026-12-18 - treat the mode-3 timing as reported, not independently confirmed here.
- **Harvest idea:** the decode kernel is the GPU half of a "compressed weights on GPU" capstone; the verify harness is reusable for any CUDA-vs-CPU bit-exactness gate.

---

### xeno-u - Jupyter Notebook, last push 2026-12-17

- **Purpose:** Exact pruning, lossless compression and algebraic verification for CPU inference in C99/AVX2.
- **State:** archived (moved to `bahira/xeno`).
- **What exists:** `xeno_omega_complete.c` (single-file build), `xeno_omega.c`, `xeno_foulek.c`, `xeno_verify.c`, `xeno_gemv_bench.c`, `xeno_spectral_lmhead.c`, `xeno_macro_dinkelbach_1m.c`, `docs/{VERIFIED.md, RESULTS.md, goal/}`, `tools/xeno_cli.py`, `xl/{top7_decode.xl, driver.c}`, `notebooks/`, `demo.ps1`.
- **Reusable pieces:**
  - `xeno_foulek.c` - FOULEK v10 codecs: context audit H(E,M), WAVE φ16, Base-243, FWHT64-Q2.
  - `xeno_verify.c` - Lossless Top7-3Bit, split-plane Shannon bound, Freivalds F(2^61-1) vault.
  - `xeno_omega.c` - Parseval-16D, Shared-BVH Batch-16, exact ReLU FFN, Horizon-Jump.
  - `docs/VERIFIED.md` - the proof-ledger convention ("anything absent from this register is unverified").
- **Measured claims (repo-published, README):**
  - OMEGA 1M x 524K vs dense: Attn 525/66826 opened (0.79%), err 8.3e-07; FFN 543/34185 (1.59%), err 5.4e-06; `--quick`/FULL `ALL_PASS_BIT_EXACT`.
  - Top7-3Bit on real Qwen output projection: 76.74% of BF16, bit-exact over 136M weights; cross-architecture 4 models / 32 tensors parity 32/32, 76-86% typical, worst 106.54%.
  - FOULEK-WAVE 26.80%, Base-243 3.32%, FWHT-Q2 MSE / 17.53.
  - T4 GPU decode: 76.75 / 76.01 GB/s out vs 1.09 / 1.84 GB/s CPU (`70.6x` / `41.4x`), parity exact.
  - XPv4 on real Qwen KV (layer 0): cosine 0.999974, rel err 0.73%, argmax 8/14 heads - approximate, not an exact router.
- **Negative results / dead ends:**
  - Spectral pruning on real lm_head: `0.27x-0.69x` (loses); on real hidden states 0.79x vs dense INT8.
  - Fused GEMV: 1T 1.63x slower, 4T only 0.89x; fused XENO GEMV v3 vs cuBLAS on T4 0.54x / 0.66x.
  - XL port of Top7 decode: bit-exact but 0.84x speed - no gain.
  - Horizon-Jump counts L tokens at a threshold - "horizon-counted" throughput, not validated tokens.
- **Harvest idea:** `xeno_foulek.c` + the Freivalds vault are self-contained math artifacts usable outside the XENO tree; `docs/VERIFIED.md` is the simplest honest-claims template to copy.

---

### xeno-cli - C, last push 2026-12-15

- **Purpose:** Command-line front-end for the XENO lossless codec: six modes, XN27 entropy auto-router, bit-exact round-trips.
- **State:** active.
- **What exists:** `cli/{xeno.c, xeno_cli.c, xeno_bf16.c, xeno_io.h, miniz/}`, `core/{xeno_core.h, xeno_cross.h, xeno_lib.c}`, `proofs/Xeno.lean`, `docs/XENO_SYSTEM.md`, `tests/`, `usecases/`.
- **Reusable pieces:**
  - `cli/xeno_cli.c` - `.xeno` v1 container: FNV-1a-64 checksum, explicit modes (auto / elf / bf16 / fp32).
  - `core/xeno_core.h` - header-only C99, zero dependencies; `core/xeno_cross.h` - cross-platform v7 subset (`xeno_compress_bf16` / `xeno_decompress_bf16` for ctypes/C++/Rust/Unreal).
  - `proofs/Xeno.lean` - Lean proof file for the codec math.
  - The XN27 auto-router and 8-lane tANS mode set in `cli/xeno.c`.
- **Measured claims (repo-published, README):**
  - README.md 2350 -> 1457 B (62.00%) mode 4; screen.mp4 99.87% mode 4; reference.wav 92.87% mode 2.
  - v7 demo 32 MiB -> 24.03 MiB (75%), Enc 1.41 GB/s, Dec 21.24 GB/s, `memcmp OK`.
  - Harness: 0 FAILURE(S); ASan+UBSan clean after fixes.
- **Negative results / dead ends:**
  - On the three test files XENO is **larger** than miniz -9 (ratios XENO/miniz 0.91x / 0.92x / 0.86x) - no deflate win demonstrated on small inputs.
  - v7 worst case can expand ~2.25x; a real heap-buffer-overflow in `xeno_cli.c pack_bf16` was found by ASan and fixed by sizing buffers from the worst case.
  - `v7_guard` faults by design; `probe.c` leaks by design.
- **Harvest idea:** the `.xeno` v1 container + CLI is a ready-made filing format for any compressed artifact a capstone produces; `core/xeno_cross.h` is the minimal zero-dependency embed surface.

---

### xeno-browser - Python, last push 2026-12-16

- **Purpose:** Minimal desktop/media browser powered by XL AABB viewport culling and an XVM 2 MiB compressed sliding-window page arena.
- **State:** active.
- **What exists:** `xeno_browser.py`, `xvm_arena.py`, `xvm_mmap_vault.py`, `kernels/{xl_browser_runtime.c, xl_html_shield.c, xeno_media_codec.c, layout_cull.xl, html_shield.xl, xvm_evict.xl}`, `modules/{mod_arxiv_companion.py, mod_reading_time.py, mod_url_cleaner.py}`, `prefs_store.py`, `session_recorder.py`, `xeno_adblock.py`, `xeno_media.py`, `xeno_modules.py`, `xeno_native_host.py`, `xeno_updater.py`, `xeno_v5_utils.py`, `xl_html_shield.py`, `native_host/`, `tools/`, `tests/`, `benchmarks/`, `docs/TOP25_BROWSER_ROADMAP.md`.
- **Reusable pieces:**
  - `kernels/xeno_media_codec.c` - XENO-MEDIA v2: 5-lane GPR-only tANS-11, `XMG2` (RLE + Sub-Left RGBA/RGB) and `XAUD` (Delta+ZigZag PCM16). General-purpose lossless image/audio codec, not browser-specific.
  - `kernels/xl_browser_runtime.c` - AABB viewport culler + XVM victim scorer.
  - `kernels/xl_html_shield.c` - single-pass raw-byte HTML stripper.
  - `xvm_mmap_vault.py` + `xvm_arena.py` - 2 MiB RAM window over an mmap disk vault, SHA-256 bit-exact restore.
  - `xeno_modules.py` + `modules/mod_*.py` - auto-discovered plugin contract (`XENO_MODULE`, `on_url`, `on_document`).
- **Measured claims (repo-published, README, 2026-12-16 Windows host):**
  - RSS: 30.0 MB vs Edge 225.8 MB (7.5x) and Chrome 2,077.7 MB (69.3x) - `benchmarks/xeno_vs_chrome_v41_2026-12-16.json`.
  - GitHub: 96.9% bloat stripped, cold 977.7 ms, XVM warm hit 4.13 ms (236.6x); Wikipedia 93.0% / 49.8x; HN 88.0% / 142.2x; YouTube 98.5% / 126.9x.
  - XL culler 56.2 us (450.1x vs Python); HTML shield 66.9% stripped in 6.27 ms; media codec 11.40x UI / 3.67x RGBA; audio 1.44x, 636-993x realtime; XVM vault 500 pages = 99.1 KB disk, 64 us restore.
- **Negative results / dead ends (README "Honest Limits"):**
  - WebGL/Three.js cannot run in reader mode; in WebView2 lane FPS is identical to Chrome (no magic speedup) - the win is RSS of other tabs.
  - No CAPTCHA/anti-bot bypass: Cloudflare/Google login hand off to native WebView2.
- **Harvest idea:** `xeno_media_codec.c` is a standalone lossless image/audio codec that could compress a capstone's screenshots/audio assets (with CRC32 integrity), independent of the browser.

---

## Top harvestable (ranked)

1. **`bahira/xeno` - claims-manifest + regression CI** (`docs/data/claims_*.json`, `tests/test_bench_regression.py`): every published number carries its command, raw output and a checked range. Best cross-repo pattern: makes any capstone's claims auditable and prevents silent drift.
2. **`bahira/xeno` - integrity toolbelt** (`tools/xeno_ec.c`, `xeno_seal.c`, `xeno_vdiff.c`, `xeno_bundle.c`, `xeno_mini.c`): K-of-N erasure coding, Merkle sealing, dedup-store diff and a portable minimal verifier - the packaging/verification layer a multi-repo artifact needs.
3. **`bahira/xeno-photon` - `code/libxpv4.c/.h` + `reproduce.yml`**: portable exact-pruning retrieval engine with an oracle-asserting CI; drops into a capstone without the XENO core.
4. **`bahira/xeno-llamacpp` - `xeno_gguf.py` sidecar**: lossless, sha256-verified wrapping of a foreign binary format (GGUF); the template generalizes to any ecosystem file format, and its PPL table shows how to kill a bad feature early.
5. **`bahira/xeno-osfs` - `osfs/libxenofs.c` + `osfs/xenofs_pack.c`**: transparent compressed VFS so unchanged apps read/mmap `.xeno` weights; the fastest way to get "compressed on disk, transparent in use" in a capstone.

---

## Residual risk

- Source bodies were not read except where listed; per-file behavior is as described by README/docs of each repo (repo-published, not re-executed here).
- Numbers were not reproduced; they are attributed claims. Throughput numbers are machine-dependent even per the repos' own caveats.
- Archived repos (xeno-kv, xnt-gpu, xeno-u) may be stale relative to their successors in `bahira/xeno`; the survey treats them as read-only references.
- Not covered: CI logs, notebooks, `docs/` sub-pages beyond those listed, and all repos outside the given scope.

---

## Socratic review (by the orchestrator)

- **Q: What exactly did you verify?** A: READMEs + key directory listings of the 12
  in-scope repos via `gh api`; every number is attributed to the file it came from;
  nothing was re-run.
- **Q: What would falsify this?** A: a listed path that does not exist, or a number
  contradicting its own source file.
- **Q: Which number comes from a run and which from text?** A: none from a run here -
  all are repo-published claims, explicitly marked, with the source file named.
- **Q: What did you not check?** A: source bodies, CI logs, notebooks, most docs
  sub-pages (stated in the residual risk).
- **Resolution:** ACCEPTED. The orchestrator spot-checked the anchor paths of the
  top-5 picks against the local `bahira/xeno` checkout - all 8 exist
  (`tools/xeno_ec.c`, `xeno_seal.c`, `xeno_vdiff.c`, `xeno_bundle.c`, `xeno_mini.c`,
  `osfs/libxenofs.c`, `docs/data/claims_2026-12-18.json`,
  `tests/test_bench_regression.py`). Numbers stay "repo-published" until re-run.
