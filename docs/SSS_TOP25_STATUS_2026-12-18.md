# SSS Top 25 - verified status (2026-12-18)

Status snapshot of the 25 must-haves from
[`PLAN_SSS_TOP25_2026-12-16.md`](PLAN_SSS_TOP25_2026-12-16.md), checked against the
repository state at `bahira/xeno` `main` on 2026-12-18 (CI run 50368736272 green:
linux, windows, macos-arm64, arm64-neon, asan-ubsan, llm-asm, Python 3.10-3.12).

Legend: **Done** (gate met, evidence committed) - **Partial** (real slice, gate not
met) - **Open** (not started or no evidence) - **Blocked** (needs the user's
hardware/account) - **Negative** (tried, documented, do not retry bare).

## Status

| # | Must-have | Status | Verified evidence | What remains |
|---|---|---|---|---|
| 1 | Fused CUDA `VocabHorizon` LM-head (T4) | **Done** | `0.126 ms`, `50.17x`, `99.79%` pruned, `0` Top-1 mismatches - `docs/data/t4_repro_2026-12-16.json` | - |
| 2 | 2-stage Coordinate Horizon (`D=896/2048`) | **Partial** | `26/26` exact, `58.57x`/`51.20x` clustered (`t4_v11_vh2stage_2026-12-17.json`); real `lm_head` only `7.2-7.7%` tail pruned, `0.33-0.39x` vs cuBLAS | `>=45%` exact pruning on real `lm_head`; needs a T4 run |
| 3 | Deep-layer post-RoPE KV super-pages L6-L23 | **Blocked** | L0 gate met: `78.91%` (m18) / `86.33%` (m10), `0` FN, `T=8192` | GPU run for L6-L23, `>=50%` mean pruning |
| 4 | `llama.cpp` GPU KV/LM-head patch + `.xnt` streaming | **Partial** | CPU hooks compile green in CI (hooks workflow run 50361264807); hook measured `pp512` parity, `tg128 0.41x` | CUDA verify on GPU; patch applies to the pinned commit |
| 5 | Real MoE router trace + DGX `sm_121` | **Blocked** | Pinned H2D pager: `199.5 MB` in `16.62 MB` VRAM (`12x`), `11.15 GB/s`, bit-exact (T4 JSON) | real router traces + DGX hardware |
| 6 | XVM bidirectional sync `36 MiB -> 2 MiB` gate | **Done** | CI runs `XENO_OS_LAZY_MIN=0 XENO_OS_LAZY_WINDOW_MB=1 bash tests/osfs_lazy_test.sh` (1 MiB budget, stricter than the 2 MiB gate) over 128 MiB of virtual XN2G + 64 MiB XNF2, asserting the bounded memfd peak and bit-exact sha256 across read/mmap/stdio/sendfile paths | cross-repo sync with `bahira/xeno-osfs` |
| 7 | Adjoint Plato KV bridge end-to-end PPL | **Partial / Negative** | same-size `0.5B -> 0.5B-Instruct`: `+4.96%` PPL, `0.932` cos; cross-size `0.5B -> 1.5B`: documented negative (`PPL 12.32 -> 14,024`) | no path known for cross-size; do not retry bare |
| 8 | `kernel-forge` + `omega-inference` certified export | **Open** | - | both exports, `ctest` bit-exact |
| 9 | `superspear` x `xeno-lang` lowering + `xeno-u`/`SpearVM` fusion | **Open** | `SpearVM` parity CI green (`ci-xeno-spear.yml`) | the lowering itself |
| 10 | XL & `xeno-jepa` native C dispatch | **Partial** | `tests/osfs_xl_test.sh` green in CI (eager + lazy stdio + lazy mmap) | `xeno-jepa` SIGReg dispatch on CPU + T4 |
| 11 | Dimension Access Portal iframes | **Done** | `docs/portal/index.html`: 4 panes (XVM telemetry, showcases, ecosystem, CI ledger) as `sandbox="allow-scripts"` iframes, zero external runtime deps, linked from the hub nav | - |
| 12 | Live documents & telemetry dashboard | **Done** | `tools/live_documents_dashboard.py`, self-tests committed | - |
| 13 | `xeno-xpv4-mcp` live demo + Smithery/Glama listing | **Partial** | MCP server `tools/xeno_xpv4_mcp.c`, `tests/test_xpv4_mcp.py`, `smithery.yaml`, `glama.json` in repo | hosted demo + actual directory listing (needs accounts) |
| 14 | Zero-bundler static widget pattern | **Done** | `xeno-showcase` is a zero-build static page on GitHub Pages: 22,715 B raw / 7,308 B gzip, single request, zero external runtime deps; Edge headless + Navigation Timing: load at **29 ms median** (26-34 ms in 4/5 runs, one 279 ms outlier on the saturated box), DCL ~25 ms | - |
| 15 | Unified `xeno` CLI | **Done** | C CLI has long aliases (`compress decompress test bench info pack unpack route`), `--help`, stdin/stdout `-` (pipe roundtrip in CI on Linux AND Windows msys bash), `osfs`/`showcase` pointer subcommands, and exit-code assertions (`0` success, `1` misuse/missing input) in both CI jobs (`cli/xeno.c`, `.github/workflows/ci.yml`) | - (macOS job has no CLI build) |
| 16 | CI secret & PII hygiene gate | **Done** | runs on every push (`ci.yml` python job), green | - |
| 17 | Eliminate `osfs_lazy_test.sh:229` SIGBUS | **Done** | soak workflow run 50371593214 (green): 20 consecutive lazy runs on a GitHub runner passed the 20/20 assert | root-cause note in `libxenofs.c` |
| 18 | Zero intermittent pytest / native crash | **Done** | soak workflow run 50371593214 (green): 10 consecutive pytest runs on Python 3.12 passed the 10/10 assert | - |
| 19 | ASAN/UBSAN + fuzzing + `-Werror` all platforms | **Done** | CI run 50377271208 (linux job green): `fuzz_xeno` standalone under ASan/UBSan AND libFuzzer bounded 60 s; `asan-ubsan` job green; `-Werror` in the `macos-arm64`/`arm64-neon` CMake jobs (`XENO_WARNINGS_AS_ERRORS=ON`) and on the CLI headers | - |
| 20 | Reproducible benchmark & claims manifest | **Partial** | `docs/data/claims_2026-12-18.json` (12 claims) + `claims_2026-12-19.json` (6: int8 GEMV end-to-end PPL/top-1, Unified-4K weight ratio 67.21% on Qwen2.5-0.5B) = 18 deterministic claims, checked by `tests/test_bench_regression.py`, and `docs/data/CLAIMS.md` is generated from them with a CI drift check | every headline README number archived |
| 21 | PyPI `xenocodec` wheel release | **Done** | `1.0.1` live on PyPI: manylinux x86_64/aarch64, win_amd64, **macOS arm64 (cp310-cp313, run 50414423879 published 2026-12-19 00:04)** + sdist (tags `v1.0.0`, `v1.0.1` exist) | - |
| 22 | CI-gated real-world showcase suite | **Done** | 3 showcase demos run on every push (Private RAG, TFQ Vault, MoE Pager + KV Bridge), `16/16 bit-exact` in the log | - |
| 23 | Repo hygiene, notebook archival, `v1.0.0` tag | **Done** | `v1.0.0` and `v1.0.1` tags exist with GitHub Releases (v1.0.1 is Latest); notebooks in `papers/notebooks/`; `pyproject.toml` at `1.0.1` | formal release-checklist sign-off |
| 24 | Public benchmarks & commercial licensing landing | **Done** | `bahira.github.io/xeno` hub + `bahira.github.io/xeno-showcase` proof page live; `docs/sponsor_landing.html` added (it was already linked from the hub nav) | - |
| 25 | Conversion READMEs, grants, sponsor funnel | **Open** | - | all of it |

## Reading

- **Done: 14** (1, 6, 11, 12, 14, 15, 16, 17, 18, 19, 21, 22, 23, 24) - **Partial: 6** (7 is a
  documented negative on cross-size) - **Open: 3** (8, 9, 25) - **Blocked: 2** (3, 5, need GPU/DGX).
- Since 2026-12-16: PyPI `1.0.1` shipped 3/4 platforms, the hooks workflow
  compiles green, the claims manifest is gated in CI, `xeno-zcomp` round-trips
  bit-exactly in a QEMU boot reproduced in CI, and `xeno-photon` has a reproduce
  workflow.

## Next 72 hours, in order

1. **#20**: archive the remaining headline README numbers (CUDA JSONs are already
   there; add the CLI ratios and audio claims from CI logs).
2. **#21**: macOS arm64 wheel to complete the 4-platform matrix.
3. **#2/#4**: one T4 Colab run (`notebooks/T4_GPU_RUN.ipynb`) to move the GPU items.
4. **#17/#18**: archive 20/20 and 10/10 consecutive green runs.
5. **#15**: unify the CLI entrypoint.
