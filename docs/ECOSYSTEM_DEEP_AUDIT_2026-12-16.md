# XENO Ecosystem Deep Audit & Safe Root Declutter — 2026-12-16

> **Scope:** Full architectural and repository-hygiene audit of all public repositories under [`github.com/bahira`](https://github.com/bahira), synthesis of four cross-repo architectural patterns, prioritized merge-vs-modular integration roadmap, and safe root declutter of `bahira/xeno`.
>
> **Methodology:** Live repository inventory via `gh repo list bahira` and `gh api repos/bahira/<repo>/contents` (public repositories only), cross-referenced against `bahira/xeno` CI workflows (`.github/workflows/`), `CMakeLists.txt`, `pyproject.toml`, `README.md`, `index.html`, and `tests/`.

---

## 1. Public `bahira` Repository Constellation & Hygiene Audit

### 1.1 Core XENO & Numerical Infrastructure Constellation

| Repository | Primary Lang | Role in Constellation | Root Footprint (Dirs / Files) | Verified Clutter / Hygiene Findings | Hygiene Recommendation |
| :--- | :---: | :--- | :---: | :--- | :--- |
| **[`xeno`](https://github.com/bahira/xeno)** | C | **Flagship monorepo**: bit-exact lossless BF16 `.xnt` codec (`66.32%` on Qwen4-35B-A3B), Mode `0x07` compressed-RAM compute, `XPv4` exact Top-K (`AABB ∩ Ball`) + `XPv4Mmap`, `XENO-OS` VFS + `XL` bridge, CUDA `sm_75` kernels, Lean 4 proofs, PyPI `xenocodec`, MCP server. | 28 dirs / 38 files *(34 files after this declutter)* | 4 unreferenced loose root artifacts (`fanfare.html`, `xeno_benchmark_output.txt`, `RAPPORT-2026-12-09.md`, `qwen4-xeno-readme.md`); missing `*.zip` in `.gitignore`; duplicate PyPI name `xenocodec` in `xeno_py/pyproject.toml`; secondary root scripts (`make_charts.py`, `profile_kernels.py`, `train_lm_benchmark.py`, `xeno_host.py`). | **Done today:** `git mv` 4 verified unreferenced files -> `docs/archive/` + add `*.zip` to `.gitignore`. **Follow-up:** consolidate `scripts/` vs root utility scripts and disambiguate `xeno_py/pyproject.toml`. |
| **[`xeno-u`](https://github.com/bahira/xeno-u)** | C | **Pure-C99 exact pruning & verification lab**: spectral/Parseval-16D & BVH bounds (`xeno_spectral_lmhead.c`), Dinkelbach 1M macro pruning, FOULEK lossless BF16 codec, Freivalds `F(2^61-1)` matmul verification, AVX2/OpenMP benchmarks. | 5 dirs / 11 files | 7 standalone `.c` files (`xeno_foulek.c`, `xeno_gemv_bench.c`, `xeno_macro_dinkelbach_1m.c`, `xeno_omega.c`, `xeno_omega_complete.c`, `xeno_spectral_lmhead.c`, `xeno_verify.c`) + `demo.ps1` directly at root; no `src/` or `CMakeLists.txt`/`Makefile`. | Move `.c` sources into `src/` and `demo.ps1` into `scripts/`; add minimal `Makefile` / `CMakeLists.txt` so CI and contributors build reproducibly. |
| **[`omega-inference`](https://github.com/bahira/omega-inference)** | Python | **Certified discrete inference reference**: exact integer decision certificates, bounded ensemble early stopping, and adaptive categorical sampling with machine-checkable guarantees (pure Python). | 10 dirs / 12 files | **`prof2.out`** (raw profiler dump) committed at root; both `bench-results/` and `benchmarks/` directories at root. | `git rm prof2.out` and add `*.out` / `*.prof` to `.gitignore`; nest `bench-results/` under `benchmarks/results/`. |
| **[`experiments`](https://github.com/bahira/experiments)** | Python | **Empirical lab & negative-results ledger**: measured runs on lossless BF16 compression (vs zstd/lzma/ZipNN), `XPv4` attention indexing, and cross-model latent transfer (`Plato's Key`) with honest negative results preserved. | 10 dirs / 8 files | Very clean root. Minor metadata drift: uses `CITATION.md` instead of machine-readable `CITATION.cff`; `bench/` alongside `notebooks/`. | Keep clean structure; optionally add `CITATION.cff` for Zenodo/GitHub citation consistency across the org. |
| **[`xeno-lang`](https://github.com/bahira/xeno-lang)** | Python | **`XL` AI-native compiler (`pip install xl-lang`)**: statically shaped tensor language compiling to C99 + AVX2/CUDA/WGSL with a 77-kernel parity/benchmark suite (`4.91×`–`5.69×` faster than `C -O2`). | 11 dirs / 14 files | **`dist/` tracked at root**; duplicate `bench/` AND `benchmarks/` directories; 3 loose entrypoints (`xlc.py`, `xlc_gpu.py`, `xl_lsp.py`) at root alongside `pyproject.toml`. | Untrack `dist/` (`git rm -r --cached dist/` + `.gitignore`); merge `bench/` into `benchmarks/`; consider moving compiler modules under `src/xl/` on next minor release. |
| **[`xeno-osfs`](https://github.com/bahira/xeno-osfs)** | C | **Transparent compressed VFS & `XVM`**: Linux `LD_PRELOAD` lazy `memfd` + Windows Win32 IAT hooks + `XL` kernel bridge + `XVM` `2 MiB` sliding-window arena (`36 MiB` in `2 MiB` RAM, `0` drift). | 8 dirs / 5 files | **Exemplary hygiene** (`core/`, `cuda/`, `osfs/` incl. `vm/`, `tests/`, `docs/`, `xeno_osfs/`, `.github/`, `.githooks/`, 5 standard root files). Zero root clutter. | Use as the **golden template** for all C99 repositories in `bahira/*`. |
| **[`kernel-forge`](https://github.com/bahira/kernel-forge)** | Python | **Certified minimax bytecode VM**: Chebyshev polynomial proposals, exact Bernstein-hull error certificates over the full input interval, three VM semantics, and exact bucket accumulation. | 4 dirs / 4 files | **Exemplary Python hygiene** (`kernelforge/`, `tests/`, `docs/`, `.github/`). Only `demo.py` sits at root. | Keep clean; optionally relocate `demo.py` -> `examples/demo.py` once more demos land. |
| **[`superspear`](https://github.com/bahira/superspear)** | TypeScript | **Symbolic regression kernel discovery**: discovers closed-form math approximations and exports them to WebAssembly, C99, and PyTorch (plus `spear-rs` Rust core and Next.js workbench). | 14 dirs / 22 files | **Heaviest root clutter in org**: uppercase `REPORTS/` alongside `docs/` & `paper/`; loose benchmark JSONs (`gelu-swap-results.json`, `kv-real-results.json`, `spear-hall-of-fame.json`); loose `roi-calculator.html` & `wasm-smoke.test.ts`; 4 root prose files (`LAUNCH_POST.md`, `PAPER.md`, `RELEASE_NOTES.md`, `RESEARCH-REFERENCE.md`). | Move JSON result dumps -> `validation/results/`; move `wasm-smoke.test.ts` -> `tests/`; move `roi-calculator.html` -> `public/` or `docs/`; fold `REPORTS/` + prose `.md` files into `docs/`. |
| **[`SpearVM`](https://github.com/bahira/SpearVM)** | C | **Zero-dependency CPU SIMD math & NN kernel runtime**: pure C99/AVX2 kernels with Python bindings (`spur_math`), zero GPU or framework dependency. | 7 dirs / 11 files | **`map_dbg.bin`** (raw binary debug artifact) committed at root; overlapping packaging files (`setup.py`, `pyproject.toml`, `MANIFEST.in`, `build_package.py`). | `git rm map_dbg.bin` and add `*.bin` / `*_dbg.*` to `.gitignore`; modernize packaging to `pyproject.toml`-only when ready. |
| **[`xeno-browser`](https://github.com/bahira/xeno-browser)** | Python | **Minimal XENO-native web browser**: powered by `XL` (`xeno-lang`) AABB viewport culling and `XVMPageArena` (`2 MiB` compressed sliding-window page arena). | 3 dirs / 5 files | Very clean minimal footprint (`xeno_browser.py`, `xvm_arena.py`, `kernels/`, `tests/`, `.github/`). | Keep ultra-lean; add `pyproject.toml` only if packaging for `pip install`. |
| **[`smallest-ttm-app`](https://github.com/bahira/smallest-ttm-app)** | HTML | **Minimalist Time-To-Market web app template**: single-file deployable HTML baseline for rapid shipping. | 1 dir / 2 files | Zero clutter (`README.md`, `index.html`, `.github/`). | Keep untouched; intentionally atomic. |
| **[`xeno-kv`](https://github.com/bahira/xeno-kv)** | C | **Early standalone KV-cache pruning/compression prototype** (2026-12-05): RoPE-KV, exact Hölder page pruning, semantic eviction, lazy tensor paging. | 2 dirs / 7 files | 5 loose `.c`/`.h` files at root (`xeno.h`, `xeno_common.h`, `xeno_next_89.c`, `xeno_rope_kv.c`, `xeno_system.c`); functionally superseded by `xeno` (`xeno_py/exact_kv.py`, `xeno_py/kv_bridge.py`, `core/cuda/`). | Add a top banner in `README.md` pointing to `bahira/xeno` as canonical home, or archive on GitHub to prevent contributor confusion. |

> **Note on non-constellation public repos:** `bahira/bahira` is the GitHub organization/profile overview repo; `todo-app`, `astralagi-landing`, `code-quality-saas`, `WeatherAPIXU`, `unicross`, and `ASI` are small standalone/legacy public stubs outside the XENO numerical stack and require no integration work. Private repositories are intentionally excluded from this public audit.

---

## 2. Hidden Architectural Patterns Across the Constellation

Inspecting all 12 repositories side-by-side reveals that the `bahira` ecosystem is **not** a collection of unrelated prototypes — it is four deeply coherent architectural pillars that recur across C99, Python, Rust, TypeScript, CUDA, and Lean 4.

```mermaid
flowchart TB
    subgraph P1["(a) Exactness-First Dual Bounding"]
        XPv4["xeno: XPv4 AABB ∩ Ball<br/>0 misses, 107.6x AVX-512 / 50.17x CUDA"]
        XenoU["xeno-u: Spectral / Parseval-16D<br/>& BVH + Freivalds F(2^61-1)"]
        Omega["omega-inference:<br/>Integer Decision Certificates"]
        KF1["kernel-forge:<br/>Chebyshev + Bernstein-Hull Bounds"]
    end

    subgraph P2["(b) Compressed-Domain Virtualization"]
        XNT["xeno: .xnt BF16 (66.32%)<br/>Mode 0x07 Live RAM (71.7%)"]
        OSFS["xeno-osfs: XVM 2 MiB Arena<br/>LD_PRELOAD memfd + Win32 IAT"]
        Browser["xeno-browser: XVMPageArena<br/>2 MiB Sliding Window + AABB Cull"]
    end

    subgraph P3["(c) Symbolic-to-SIMD Compilation"]
        SS["superspear:<br/>Closed-Form Discovery"] --> KF2["kernel-forge:<br/>Minimax Bytecode + Exact Buckets"]
        KF2 --> XL["xeno-lang (XL):<br/>Static-Shape C99/AVX2/CUDA (5.69x)"]
        XL --> SVM["SpearVM:<br/>Zero-Dep C99/AVX2 Runtime"]
    end

    subgraph P4["(d) Zero-Rebuild Orthogonal Isometry"]
        FWHT["xeno: FWHT ortho_seed<br/>0 Server Rewrites, Private RAG"]
        Plato["xeno + experiments:<br/>Adjoint Plato's Key (R, s) D_A -> D_B"]
        FV["xeno + xeno-u:<br/>Freivalds F(2^61-1) Cert (2^-244)"]
        FWHT --> FV
        Plato --> FV
    end

    P3 --> P1
    P1 --> P2
    P4 --> P1
```

### (a) Exactness-First Dual Bounding
Every high-speed pruning engine in the constellation rejects lossy heuristics ("ANN recall@10 = 96%") in favor of **mathematically sound dual envelopes** that guarantee zero false negatives before pruning a single candidate:
- **`xeno` (`XPv4 AABB ∩ Ball`):** Computes the intersection of a coordinate-wise axis-aligned bounding box and a Euclidean ball per 16-vector chunk / 256-vector page:
  `UB(B) = min(sum_d max(Q_d * L_B[d], Q_d * U_B[d]), <Q, mu_B> + ||Q|| * R_B)`.
  Delivers `107.6×` speedup on AVX-512, `314×` RAM reduction via `XPv4Mmap`, and `50.17×` fused CUDA `VocabHorizon` LM-head pruning (`99.79%` pruned, `Match=TRUE`).
- **`xeno-u` (Spectral / Parseval-16D & BVH):** Applies Parseval's identity in 16D orthogonal subspaces and BVH hierarchies (`xeno_spectral_lmhead.c`, `xeno_macro_dinkelbach_1m.c`) paired with `Freivalds F(2^61-1)` algebraic verification.
- **`omega-inference` (Integer Decision Certificates):** Eliminates floating-point ambiguity in discrete argmax/ensemble decisions via exact integer interval certificates, bounded early stopping, and adaptive categorical sampling.
- **`kernel-forge` (Minimax Chebyshev + Bernstein-Hull Certificates):** Proposes minimax polynomials via Chebyshev interpolation, then **certifies global worst-case error over the entire domain** using exact Bernstein convex-hull bounds and exact bucket accumulation.
- **Formal Anchor (`xeno/proofs/AegisV10.lean`):** Machine-checked in Lean `v4.36.0` (AABB-L2 slack, Mersenne `2^61-1`, 48-bit `rANS` reciprocal division, `1T == 8T` fold equivalence).

**Takeaway:** The constellation's unifying signature is *"prune aggressively, certify unconditionally."*

### (b) Compressed-Domain Virtualization
Across storage, OS VFS, neural weights, and even web rendering, compression is treated as a **live virtual-memory tier** rather than offline archiving:
- **`xeno` (`.xnt` + Mode `0x07`):** Compresses `Qwen4-35B-A3B` (`113.65 GB -> 75.38 GB`, **`66.32%`**) and `Qwen2.5-0.5B` (`66.40%`) with bit-exact `memcmp == 0` / per-tensor `SHA-256` fidelity, while Mode `0x07` computes directly from `71.71%–72.54%` compressed RAM without materializing dense FP32/BF16 weight matrices.
- **`xeno-osfs` (`XVM` `2 MiB` Sliding Arena + Transparent VFS):** Runs a **`36 MiB` payload inside a strict `2 MiB` active RAM window** (`0` drift) and exposes `.xeno` files transparently to unmodified Linux (`LD_PRELOAD` lazy `memfd`) and Windows (`Win32 IAT`) processes.
- **`xeno-browser` (`XVMPageArena`):** Applies the exact same `2 MiB` compressed sliding-window arena to DOM/web page slabs, paired with `XL` AABB viewport culling so off-screen geometry never touches active RAM.

**Takeaway:** `XVM` is a general-purpose compressed working-set primitive that bridges LLM weights (`xeno`), OS filesystems (`xeno-osfs`), and interactive UIs (`xeno-browser` and `xeno`'s live dashboard).

### (c) Symbolic-to-SIMD Compilation
Four separate repositories actually form a **single 4-stage vertical compiler pipeline**:
1. **Discovery (`superspear`):** Symbolic regression searches for compact closed-form approximations of expensive nonlinearities (GELU, SiLU, softmax, KV transforms) and exports candidate expressions.
2. **Certification (`kernel-forge`):** Compiles candidate approximations into minimax Chebyshev/Bernstein-certified bytecode with provable global error bounds and exact bucket accumulation.
3. **Shape-Checked Codegen (`xeno-lang` / `XL`):** Statically shaped tensor DSL (`pip install xl-lang`) compiles kernels into branch-free C99 + AVX2/CUDA/WGSL, achieving **`4.91×`–`5.69×`** speedups over `C -O2` across its 77-kernel suite.
4. **Bare-Metal Execution (`SpearVM`):** Zero-dependency C99/AVX2 runtime executes the emitted SIMD kernels with deterministic numerical parity and no PyTorch/CUDA runtime overhead.

**Takeaway:** Today these four stages are connected mostly by manual copy/paste; defining a single JSON/IR handoff format turns them into an end-to-end *auto-discovered, formally bounded, SIMD-compiled* kernel factory.

### (d) Zero-Rebuild Orthogonal Isometry
Instead of re-indexing millions of vectors when security keys rotate or embedding models change, the constellation exploits **inner-product-preserving orthogonal maps**:
- **Private Key Rotation (`FWHT` `ortho_seed`):** In `xeno_py/plato_private.py` and `tools/xeno_xpv4_mcp.c`, a fast `O(D log D)` Walsh-Hadamard transform with signed diagonal flips rotates stored vectors and queries identically — preserving exact cosine/dot scores (`0/4` argmax drift on `Qwen2.5-0.5B`) with **`0` server-side index rewrites** on query rotation.
- **Cross-Model Rectangular Bridging (`Adjoint Plato's Key`):** In `xeno_py/kv_bridge.py` and `experiments/plato/`, Procrustes polar decomposition fits `(R, s)` across **mismatched dimensions** (`D_A != D_B`, e.g. `64D -> 128D` or teacher-to-student alignment) and maps queries via the adjoint `R^T` — preserving `XPv4` dual bounds with zero index rebuilds.
- **End-to-End Algebraic Audit:** Pairing orthogonal projections with `Freivalds F(2^61-1)` matmul certification (`xeno_py/proof_ledger.py`, `xeno-u`) catches any 1-bit tamper in the projection or vault at `< 2^-244` false-accept probability.

---

## 3. Prioritized Integration Roadmap (Merge / Import vs. Keep Modular)

### Decision Matrix: What to Merge/Import vs. Keep Modular

| Repo / Component | Decision | Rationale |
| :--- | :--- | :--- |
| **`xeno-kv`** | **Archive / Fold into `xeno`** | Fully superseded by `xeno_py/exact_kv.py`, `xeno_py/kv_bridge.py`, and `core/cuda/` Hölder KV kernels. Keeping it active splits attention. |
| **`xeno-u` (Spectral/Parseval + Freivalds kernels)** | **Import selected C99 headers into `xeno/core/`** | `xeno` already ships `Freivalds F(2^61-1)` and `VocabHorizon`; importing Parseval-16D bounds as an optional `XPv4` pre-filter stage unifies exact CPU pruning under one CTest suite while keeping `xeno-u` as a clean standalone C99 sandbox. |
| **`omega-inference` (Integer Decision Certificates)** | **Import as optional `xenocodec[cert]` / `xeno_py` bridge** | Keep `omega-inference` modular on PyPI as a zero-dependency pure-Python reference, but expose an adapter in `xeno_py` so `VocabHorizon` / `XenoExactKVHead` can emit machine-checkable integer argmax certificates. |
| **`xeno-lang` (`XL`)** | **Keep Modular (`pip install xl-lang`) + Consume as Build Dependency** | `XL` has its own release cadence, LSP (`xl_lsp.py`), and 77-kernel suite. `xeno`, `xeno-osfs`, and `xeno-browser` should consume `xl-lang` via pinned version/C99 codegen rather than vendoring the compiler. |
| **`xeno-osfs`** | **Keep Modular (Standalone OS VFS Repo)** | Exemplary 4-file root hygiene and independent Linux `LD_PRELOAD` / Win32 IAT CI matrix. Sync `osfs/` bridge contract via versioned header (`xeno_osfs_abi.h`) rather than duplicating code. |
| **`kernel-forge`** | **Keep Modular + Wire IR into `xeno-lang`** | Clean, self-contained certification engine. Export certified polynomial coefficients + Bernstein bounds as JSON -> `xlc.py` emits AVX2/CUDA kernels automatically. |
| **`superspear`** | **Keep Modular (Frontend/Discovery Lab)** | Heavy TypeScript/Next.js + Rust workspace (`29.5 MB` disk usage); must NEVER be merged into C99 `xeno`. Connect via exported C99/JSON kernel artifacts feeding `kernel-forge`. |
| **`SpearVM`** | **Keep Modular (or Converge Runtime Headers)** | Zero-dep C99 SIMD math library; keep standalone for non-compression users, and deduplicate overlapping AVX2 intrinsics with `xeno`'s `xeno_spear_core.c` via a shared header contract. |
| **`xeno-browser`** | **Keep Modular (Flagship App Showcase)** | Proves `XL` + `XVM` outside ML workloads. Keep lean; consume `xeno-osfs`/`xvm` conventions. |
| **`experiments`** | **Keep Modular (Reproducibility & Negative Results Ledger)** | Keeping raw experiments & honest negative results separate protects `xeno` from benchmark bloat while preserving scientific credibility. |
| **`smallest-ttm-app`** | **Keep Modular** | Unrelated minimal web deployment template. |

### Prioritized Execution Plan

1. **P0 — Cross-Repo Hygiene Sweep (1–2 hours total):**
   - `xeno`: Done in this commit (4 loose root files -> `docs/archive/`, `*.zip` in `.gitignore`).
   - `omega-inference`: `git rm prof2.out` + update `.gitignore`.
   - `SpearVM`: `git rm map_dbg.bin` + update `.gitignore`.
   - `xeno-lang`: `git rm -r --cached dist/` + merge `bench/` into `benchmarks/`.
   - `xeno-kv`: Add deprecation/redirect notice pointing to `bahira/xeno`.
2. **P1 — Internal Consolidation inside `bahira/xeno` (High ROI, Zero Breaking API):**
   - Deduplicate `FWHT` (currently 3 implementations across `tfq`, `plato_private`, `exact_kv`) into a single `xeno_py/_fwht.py` helper.
   - Deduplicate native DLL/SO discovery/build logic (4 copies) into a single `xeno_py/_native.py`.
   - Rename `xeno_py/pyproject.toml` distribution or unify with root `pyproject.toml` so only one manifest claims PyPI `xenocodec`.
3. **P1 — Wire the Symbolic-to-SIMD Pipeline (`superspear` -> `kernel-forge` -> `xeno-lang`):**
   - Define a minimal `certified_kernel.v1.json` schema (`expr`, `domain`, `chebyshev_coeffs`, `bernstein_max_err`, `bucket_spec`).
   - Add `kernelforge export-xl` to emit `.xl` source directly consumable by `xlc.py` -> C99/AVX2/CUDA.
4. **P2 — Unified Exactness Gate (`xeno` + `xeno-u` + `omega-inference`):**
   - Add a single end-to-end benchmark/test in `xeno` combining `.xnt` BF16 load -> `XVM` `2 MiB` window -> `FWHT`/`Adjoint Plato` query -> `XPv4` + Parseval dual pruning -> `omega-inference` integer decision certificate + `Freivalds F(2^61-1)` proof.
5. **P2 — `superspear` & `xeno-u` Structural Cleanup:**
   - Move `superspear` loose JSON/HTML/prose root files into `validation/results/` and `docs/`.
   - Move `xeno-u`'s 7 root `.c` files into `src/` with a clean `CMakeLists.txt` matching `xeno-osfs`.

---

## 4. Safe Root Declutter Verification (`bahira/xeno`)

Every tracked root file in `bahira/xeno` (38 files total) was audited via `git grep -l -F` against `.github/workflows/`, `CMakeLists.txt`, `pyproject.toml`, `README.md`, `index.html`, and `tests/`.

### 4.1 Files Safely Moved to `docs/archive/` (via `git mv`)

| Original Root Path | New Path | CI / Build / Code / Test Refs | Rationale |
| :--- | :--- | :---: | :--- |
| `fanfare.html` | `docs/archive/fanfare.html` | **0** | One-off historical French celebration HTML page (`Fanfare ×200`). |
| `xeno_benchmark_output.txt` | `docs/archive/xeno_benchmark_output.txt` | **0** | Raw captured stdout log from an early Mini-LLaMA v2 benchmark run. |
| `RAPPORT-2026-12-09.md` | `docs/archive/RAPPORT-2026-12-09.md` | **0** | Dated French mini-report from `2026-12-09`; superseded by `docs/` reports. |
| `qwen4-xeno-readme.md` | `docs/archive/qwen4-xeno-readme.md` | **0** *(only historical prose mentions in `docs/*_2026-12-11.md`)* | Hugging Face Model Card draft for `Qwen4-35B-A3B-XENO`; not used by GitHub, PyPI, CMake, or tests. |

### 4.2 `.gitignore` Hardening
- Added `*.zip` alongside `gamified-research-presentation-project*.zip` in `.gitignore` so local archive zips never pollute `git status`.

### 4.3 Protected Root Files (Explicitly Untouched)
- Core build, packaging, docs, and entrypoints kept untouched at root: `README.md`, `index.html`, `CMakeLists.txt`, `pyproject.toml`, `bench_repro.sh`, `bench_repro.ps1`, `qwen4_xnt.py`, `xeno_spear_core.c`, `xeno_spear_torch.py`, `conftest.py`, `Dockerfile`, `Dockerfile.mcp`, `glama.json`, `smithery.yaml`, `monographie.html`, `LICENSE`, `LICENSE-COMMERCIAL.md`, `CHANGELOG.md`, `CITATION.cff`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `ROADMAP.md`, `COMMERCIAL_PLAYBOOK.md`, `REPO_MANIFEST.json`, `environment.yml`, and `tools/live_documents_dashboard.py`.
- Secondary root scripts/docs (`make_charts.py`, `profile_kernels.py`, `train_lm_benchmark.py`, `xeno_host.py`, `SPEAR-FAST-SLOTS.md`, `TOP10.md`) were left in place for a separate, explicit review pass so zero external scripts or user workflows break.
