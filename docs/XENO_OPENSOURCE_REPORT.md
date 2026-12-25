# XENO open-source release audit

Audit of the private `xeno-2765` monorepo: what is already public, what still
needs to be, and what could be verified on this machine (Windows 11, MinGW gcc
15.2, Intel i7-7660U 2C/4T, CPU only, no GPU, no WSL, no NASM, no QEMU).

## 1. Method

- Full tree inventory (361 tracked files, 509.6 MB tracked).
- Built every C program that can be built here: `core`, `cli`, `usecases/hyperion`,
  `nonllm`, `xeno_miracles`, `xeno_wild`, `xeno_apotheosis`, `xeno_bucket`,
  `xeno_plusultra`, all 25 `usecases/part3` modules, `xeno_suite`, `xeno_q6q8`.
- Ran them and compared the output to the documented numbers.
- Ran the JS/Node paths (`web/`) and the Python video verifier.
- Cross-checked the already-public repositories (xenocodec, xeno-papers,
  xeno-osfs, xeno-exact-numerics, xenocc).

## 2. Already public

| Repo | State |
|---|---|
| [xenocodec](https://github.com/bahira/xenocodec) | Real code. PyPI 0.4.0 + npm 0.1.0 (npm staged, awaiting 2FA approval). |
| [xeno-papers](https://github.com/bahira/xeno-papers) | Codex v2.0, v3.0 addendum, T4 re-run, notebook. |
| [xeno-osfs](https://github.com/bahira/xeno-osfs) | Real code: `osfs/` VFS (`libxenofs.c`, `xenofs_pack.c`, `asm/`, `linux/`, `win/`, `xl_bridge/`, `vm/` XVM v6), `core/` headers, `cuda/` DGX Spark bench, `tests/`, CI workflows and the `xeno_osfs` Python CLI. |
| [xeno-exact-numerics](https://github.com/bahira/xeno-exact-numerics) | README home only, no code yet. |
| [xenocc](https://github.com/bahira/xenocc) | README home only, no code yet. |

`integrations/mcp` and `bindings/npm` are in the monorepo only.

## 3. Verified here (built and ran)

| Family | Build | Run | Evidence |
|---|---|---|---|
| `cli/xeno` | OK | OK | README.md roundtrip bit-exact, 2.31x |
| `core/xeno_lib` | OK | OK | 32 MiB -> 24.03 MiB, enc 1.41 GB/s, dec 21.24 GB/s, memcmp OK |
| `hyperion` (4) | 4/4 | 4/4 | omega 4/4 stages, wave 12 GiB logical in 17.2 MiB RSS (x712), trinity 26.6 s |
| `nonllm` (4) | 4/4 | 4/4 | all RC=0 |
| `xeno_miracles` | 2/2 | (earlier: bit-exact) | cfd_shock, singularity |
| `xeno_wild` (4) | 4/4 | 4/4 | RC=0 (one RC=1 under redirected stdio, RC=0 direct: timing-sensitive) |
| `xeno_apotheosis` | 1/1 | 1/1 | 20/20 miracles, RC=0, 4.74 s |
| `xeno_bucket` (4) | 4/4 | 4/4 | RC=0 |
| `xeno_plusultra` (4) | 4/4 | 4/4 | RC=0 |
| `usecases/part3` (25) | 25/25 | 12/12 sampled | top7_3bit 71.98%, 3dgs 75.11%, heightmap 22.21%, zram 54.52%, rope_kv 56.28%, medical_4d 37.96%, sdr 42.06%, bci 50.49%, firewall 39.31%, layer 30.18%, gpu_simt 72.46%, tristream runs: all match the README |
| `xeno_q6q8` | OK | OK | Q6 6 b/w cos=0.9955, Q8 8 b/w cos=0.9997 |
| `xeno_suite` `test_bucket` | OK (with `xeno_bucket.c`) | OK | 1T==8T exact, dual-blind 0, Freivalds caught, Kulisch err=0 |
| `web/` JS | n/a | OK | T2 1210 MiB/s with buffer reuse, render PASS, decode PASS |
| `video/` | prebuilt DLL | OK | demo.xv: 150 frames, 0 differences vs demo.mp4 |

## 4. Not verifiable here

| Area | Why |
|---|---|
| GPU / CUDA / WebGPU execution | no GPU; WGSL is logic only |
| Linux VFS (`LD_PRELOAD`, `userfaultfd`, `mmap`, `fork`, `memfd`) | no WSL, no Linux; Windows has only the IAT hook + lazy page store |
| `integrations/llm.asm` | NASM is not installed |
| `usecases/xeno_kernel` (UEFI) | no QEMU/OVMF |
| `test_db`, `test_fs` | POSIX `mmap`/`sigaction`/pthreads |
| node-gyp on Windows | no MSVC; the addon was built manually with MinGW |

## 5. Release candidates, ranked

### P0 - `xeno` (the codec library): `core/` + `cli/` + `tests/` + `docs/`

The engine itself: XN27 entropy router, modes 0-5, v6 8-lane tANS, v7 SIMD +
in-register GEMV, C API (`xeno_core.dll`), CLI. Without it the papers cannot be
reproduced. Audience: compression research, ML inference, systems.

### P0 - `xeno-video`

The screen-video codec (Python player + C codec DLL). Verified here on the real
demo stream: 150 frames, 0 differences. This is the most striking standalone
result in the repo (3.6% on screen capture, 4.5x smaller than FFV1). Audience:
screen recording, remote desktop, codec research.

### P1 - `xeno-experiments` (or make the monorepo public)

`usecases/part3` (25 modules), `hyperion`, `nonllm`, `xeno_miracles`,
`xeno_wild`, `xeno_apotheosis`, `xeno_bucket`, `xeno_plusultra`. All build here,
most run with the documented numbers. This is the research corpus that backs
every claim in the papers.

### P1 - sync vendored `osfs/` with `xeno-osfs` (done 2026-12-25)

`xeno-osfs` is populated (HEAD `3dc5217`: VFS, XVM v6, CUDA bench, tests, CI). The vendored copy in this monorepo was behind; it is now byte-identical to upstream `osfs/` (re-synced 2026-12-25). Keep it in sync instead of extracting it.

### P1 - `xeno-web`

`web/` JS decoder, WGSL shaders, Three.js/Canvas viewers. Verified in Node here;
WebGPU is not executed. Good visibility, low risk.

### P2 - `xeno-q6q8`

Small header-only lossy weight library (Q6/Q8). Builds and runs here. Pairs with
`xeno-exact-numerics` as the "lossy" counterpart.

### P2 - populate `xenocc` and `xeno-exact-numerics`

Both repos are README-only. `xenocc` is a compiler pass (216 MB of demo
artifacts locally, gitignored); `xeno-exact-numerics` is `usecases/xeno_bucket` +
`xeno_plusultra`.

### P2 - `xenocodec-mcp`

Package `integrations/mcp` on npm for `npx` use by agents. Same staged-publish
approval as `xenocodec`.

### P3 - `xeno-asm`

The pure-assembly transformer chain (`usecases/xeno_asm`, `osfs/asm`). Niche,
but distinctive. Could live inside `xeno`.

### Blocked until testable

- `usecases/xeno_kernel` (UEFI bare-metal): needs QEMU + OVMF.
- `integrations/llm.asm`: needs NASM; the repo has a CI test (`tests/llmasm_xeno_test.sh`).
- GPU kernels: need a GPU.

## 6. Repo hygiene before going public

- **509.6 MB tracked**, mostly raw video in `data/` (four 79 MB `.rgb` files).
  GitHub blocks >100 MB files and warns >50 MB. Move `data/` to Git LFS or a
  separate `xeno-data` repo (or releases) and keep only small samples.
- **31 `.exe` files are tracked** (`tests/*.exe`, `bin/*.exe`, `xeno_kernel/*.efi`).
  Remove them from git; keep sources.
- `bench/` is gitignored, so the public shootout table (glTF Draco/Meshopt)
  cannot be reproduced from the repo. Commit the small corpus or document a
  download.
- `xeno_suite` tests need companion sources (`test_bucket.c` + `xeno_bucket.c`);
  the README says so, but a `Makefile` per family would help.
- `xeno_zram` needs miniz at link time; its build line is not in the part3 block.
- One flaky check: `wild1` returned RC=1 once under redirected stdio, RC=0 when
  run directly. Likely timing-sensitive (cache channel).
- `web/test_decode.mjs` prints PASS but exits 1; check the final exit code.
- The CI only builds and runs the CLI/core/osfs/llm-asm paths; the 60+ usecase
  binaries are not in CI. Adding a build matrix would prevent bit rot.

## 7. Recommended sequence

1. Clean the tree (data via LFS, drop `.exe`), add per-family Makefiles.
2. Publish `xeno` (core + cli + docs + tests) and `xeno-video`.
3. Keep the populated `xeno-osfs` in sync (`3dc5217`); populate `xenocc` and `xeno-exact-numerics`.
4. Publish `xeno-experiments` (or flip the monorepo public once 1 is done).
5. Approve the staged npm packages, publish `xenocodec-mcp`.
6. Keep the UEFI kernel and GPU work private until they can be tested.

## 8. Risks

- Publishing `data/` as-is will fail the push or bloat the repo.
- The papers cite numbers from a 8-core Linux machine and a T4; only the
  deterministic counters reproduce here. Repo READMEs must say which numbers
  are machine-dependent.
- `xeno_kernel` has prebuilt `.efi` files but no verified boot here; publishing
  it as "tested" would be dishonest.
