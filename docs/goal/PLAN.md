# GOAL 2026-12-25 - sync vendored `osfs/` with `bahira/xeno-osfs`

Old goal: `docs/goal/PLAN_2026-12-20.md`.

**Objective:** the `osfs/` subtree vendored in `bahira/xeno` is behind the standalone
`bahira/xeno-osfs` repo (HEAD `3dc5217`, 2026-12-25). Bring the vendored copy back in
sync with upstream (source files, the new `osfs/vm/` XVM subtree, its tests and the
aarch64 portability fixes in `core/`), keep local build artifacts untouched, verify
what can be verified on Windows, and correct the stale parity claims in this repo's
docs.

**Upstream snapshot:** `bahira/xeno-osfs@3dc5217` cloned shallow to
`%TEMP%\opencode\xeno-osfs-check` (reference copy, not part of the repo).

## Milestones

| # | Milestone | Done criterion | Type |
| :- | :--- | :--- | :--- |
| M1 | Sync `osfs/` + supporting files from upstream | every in-scope upstream file is byte-identical locally (`Get-FileHash` parity), local binaries (`*.so`, `*.exe`, `_lazy.*`) still present | quick win |
| M2 | Compile + run verification on Windows | `gcc` builds `test_xvm_v6_cert`, `test_xvm_v6_hardening`, `xenofs_genpack`, `xenofs_pack`, `xl_xenos_host`; the two XVM tests run green | real check |
| M3 | Correct stale docs claims | every stale claim about `xeno-osfs` found in this repo's docs fixed with verified statements | quick win |
| M4 | Ledger + local commit | `PLAN.md` ticked, findings files complete, local commit (no push) | bookkeeping |
| M5 | Push + XVM coverage in CI | pushed on explicit approval; `tests/osfs_vm_test.sh` + v6 cert/hardening steps added to `ci.yml`; final CI run green | follow-up |

## Scope decisions

- **IN:** `osfs/**` (incl. new `osfs/vm/`), `tests/osfs*`, `tests/xenofs_genpack.c`,
  `tests/xn27_pack.c` (new), `tests/test_xvm_v6_*` (new), `tests/bench_ci.py` (new),
  `core/xeno_core.h`, `core/crc32c.h`, `cuda/` (new XVM bench), `docs/CI.md`,
  `docs/XVM_TAXONOMY.md`, `docs/receipts/xvm_v6_hardening_proof.json`.
- **OUT (repo-specific to xeno-osfs, must not overwrite xeno's own):** `.gitattributes`,
  `.gitignore`, `LICENSE`, `README.md`, `pyproject.toml`, `.github/workflows/*`,
  `docs/index.html`, `docs/dashboard.svg`, `xeno_osfs/` (python CLI - no local consumer,
  nothing here imports it).
- **Never touched:** untracked build artifacts in `osfs/` (`libxenofs.so`,
  `linux/libxeno_uffd.so`, `linux/test_xeno_uffd`, `win/xeno_lazy_test.exe`,
  `win/_lazy.raw`, `win/_lazy.xlp`).

## Swarm plan

- Code sync (M1/M2) runs directly: one shared working tree, sequential dependency -
  parallel editors would race. Per AGENTS.md, small/single-area work stays direct.
- M3 docs audit runs as one subagent in parallel (independent scope, writes only
  `docs/goal/M3_docs_findings.md`), then is reviewed Socratic-style before acceptance.

## Ledger

- [x] M1
- [x] M2
- [x] M3
- [x] M4
- [x] M5

## Results (2026-12-25)

- **M1:** 52 files copied from `xeno-osfs@3dc5217`; `Get-FileHash` parity over the whole
  upstream tree: 0 missing / 0 different in scope (remaining differences are the OUT
  list only); `osfs/` subtree: 0 parity issues. The 6 local build artifacts are intact.
- **M2 (Windows 11, MinGW gcc 15.2.0, `-Wall -Wextra -Werror` where upstream uses it):**
  - builds exit 0: `xvm.exe`, `test_xvm_v6_cert.exe`, `test_xvm_v6_hardening.exe`,
    `xenofs_pack.exe`, `xenofs_genpack.exe`, `xl_xenos_host.exe`.
  - `test_xvm_v6_cert`: 7/7 `[PASS]` + `XVM-V6 + XVM-CERT: ALL CHECKS PASS`.
  - `test_xvm_v6_hardening`: `PASS XVM-V6-HARDENING: prefix_checks=1649 adversarial=13 torn=8 heals=4 wrap_alloc=0 hot_path_heap_allocs=0`.
  - `xvm run` exact vs prune: identical `out_hash=5936ba408081d91f` (4 MiB, 8 tiles, 4 layers).
  - `xenofs_pack -v7`: 4194304 o -> 3150361 o (75.11%), `couv=100.0%`.
  - `xl_xenos_host --mmap`: `out_hash=c0692f9c679cb580`.
- **Not verified here:** Linux-only suites (`LD_PRELOAD` lazy VFS, `osfs_vm_test.sh`
  end-to-end), CI run IDs, PDF papers - covered by `xeno-osfs` CI.
- **M3:** 8 findings applied (see `M3_docs_findings.md`); unverified counts replaced by
  re-run numbers.
- **M5:** pushed on explicit approval - `eb2d205` (sync) and `95f38da` (XVM steps in
  `ci.yml`); CI green on both: runs `51830341834` and `51830781776` (linux job shows
  `XVM (XENO Virtual Tensor Machine ...)` and `XVM v6 + XVM-CERT ASan/UBSan + hardening
  zero-alloc` ✓), plus silicon / XENO-SPEAR / Shift-Left / pages green.
