# M3 - stale `xeno-osfs` claims in documentation

Read-only audit, 2026-12-25, against `bahira/xeno-osfs` HEAD `3dc5217`
("feat(cuda): add XVM v6 zero-alloc hardening check and CUDA PATH lookup to
dgx_spark_bench"), default branch `main`.

Verified upstream reality: the repo ships real code - `osfs/` (`libxenofs.c`,
`xenofs_pack.c`, `asm/`, `linux/`, `win/`, `xl_bridge/`, `vm/` with XVM v6),
`core/` headers, `cuda/` DGX Spark bench, `tests/`, CI workflows and a
`xeno_osfs/` Python CLI. The vendored `osfs/` copy in this repo was behind and is
being synced to `3dc5217` today.

Rows are ranked by severity (public-facing README first). Claims checked and
still correct (links in `docs/portal/*.html`, whitepaper line 174, the `xeno`
README ecosystem table) are not listed.

| file:line | current claim (quoted) | why stale/wrong | proposed replacement sentence |
|---|---|---|---|
| `README.md:212` | "Verified MD5 parity: **`11/11`** files identical with `bahira/xeno-osfs` (`tests/osfs_lazy_test.sh` `28/28`, `osfs_test.sh` `17/17`)" | Public claim of verified parity, but the vendored `osfs/` copy was behind `xeno-osfs@3dc5217` and is only being synced on 2026-12-25; test counts must be re-run against the synced copy. | "`osfs/` is vendored from `bahira/xeno-osfs` (upstream HEAD `3dc5217`, 2026-12-25); file parity and test counts are re-verified after each sync." |
| `docs/index.html:497-498` | "MD5 11/11 Sync" / "Verified ... 11/11 parity with `xeno-osfs`." | Same stale parity claim on the public site: the vendored copy was behind upstream HEAD `3dc5217` and is being synced only today. | "`osfs/` vendored from `xeno-osfs@3dc5217`; parity is re-checked after each sync." |
| `docs/XENO_OPENSOURCE_REPORT.md:24` | "README home only, no code yet." | Flatly wrong: `xeno-osfs` is a real public repo at HEAD `3dc5217` with `osfs/`, `core/`, `cuda/`, `tests/`, CI workflows and a `xeno_osfs/` Python CLI. | "Real code: `osfs/` VFS (`libxenofs.c`, `xenofs_pack.c`, `asm/`, `linux/`, `win/`, `xl_bridge/`, `vm/` XVM v6), `core/` headers, `cuda/` DGX Spark bench, `tests/`, CI workflows and the `xeno_osfs` Python CLI." |
| `docs/XENO_OPENSOURCE_REPORT.md:84` | "The repo exists but is README-only. Extract `osfs/` (Linux VFS, Windows IAT hook, lazy page store, asm decoder)." | Same wrong premise: that code is already upstream at `3dc5217`; the vendored copy in `xeno` is the part that was behind. | "The repo is populated (`3dc5217`): `osfs/` (Linux VFS, Windows IAT hook, lazy page store, asm decoder), `core/`, `cuda/`, `tests/`, CI and `xeno_osfs/` already live there - keep the vendored copy in sync instead of extracting it." |
| `docs/XENO_OPENSOURCE_REPORT.md:82` | "P1 - populate `xeno-osfs`" | The action is obsolete: `xeno-osfs` is already populated at `3dc5217`; only the vendored copy needed syncing. | "P1 - sync the vendored `osfs/` with `xeno-osfs` (upstream `3dc5217`)." |
| `docs/XENO_OPENSOURCE_REPORT.md:143` | "Populate the existing homes (`xeno-osfs`, `xenocc`, `xeno-exact-numerics`)." | `xeno-osfs` is not an empty home: it ships code at `3dc5217`. | "Keep the populated `xeno-osfs` in sync (`3dc5217`); handle `xenocc` and `xeno-exact-numerics` separately." |
| `docs/PLAN_SSS_TOP25_2026-12-16.md:48` | "Synced with `osfs/libxenofs.c` & `tests/osfs_lazy_test.sh`" | The vendored copy was behind `xeno-osfs@3dc5217` and is being synced on 2026-12-25, so "Synced" is stale. | "Vendored from `bahira/xeno-osfs@3dc5217`; `osfs/libxenofs.c` and `tests/osfs_lazy_test.sh` are re-synced from upstream." |
| `docs/ECOSYSTEM_DEEP_AUDIT_2026-12-16.md:20` | "5 dirs / 4 files \| Exemplary hygiene (`core/`, `osfs/`, `tests/`, `docs/`, `.github/`, 4 standard root files)" | Stale structure snapshot: upstream `3dc5217` also has `cuda/` (XVM DGX Spark bench), the `osfs/vm/` XVM v6 subtree and the `xeno_osfs/` Python CLI, so the 5-dirs/4-files inventory is incomplete. | "Real code tree: `osfs/` (incl. `asm/`, `linux/`, `win/`, `xl_bridge/`, `vm/` XVM v6), `core/` headers, `cuda/` DGX Spark bench, `tests/`, CI workflows and the `xeno_osfs/` Python CLI." |

## Notes and residual risk

- Verified: every row above was matched against the 2026-12-25 live facts
  (`xeno-osfs@3dc5217`) and against `docs/goal/PLAN.md` for the upstream layout
  (`cuda/`, `xeno_osfs/`, `pyproject.toml` at root).
- Not verified: exact test counts, CI run IDs and PDF papers were not re-run or
  re-read; only claims that the facts above can contradict are listed.
- No other file in the search space (README, `docs/**/*.md`, `docs/**/*.html`,
  `papers/**`) was found to claim that `xeno-osfs` is empty or README-only.

## Socratic review (2026-12-25, accepted with adjustments)

- **Q: What exactly did you verify?**
  A: each cited `file:line` was re-opened by the reviewer; all 8 locations exist as
  quoted (`README.md:212`, `docs/index.html:497-498`, `XENO_OPENSOURCE_REPORT.md:24/82/84/143`,
  `PLAN_SSS_TOP25_2026-12-16.md:48`, `ECOSYSTEM_DEEP_AUDIT_2026-12-16.md:20`).
  `XENO_OPENSOURCE_REPORT.md:100` ("Both repos are README-only") was checked and is
  about `xenocc`/`xeno-exact-numerics`, not `xeno-osfs` - correctly not listed.
- **Q: What would falsify this?**
  A: a wrong line number or a claim that is actually still true. Two adjustments:
  (1) after the M1 sync the parity claims became true again, so README/index were
  reworded to the verified statement (`osfs/` byte-identical to `xeno-osfs@3dc5217`)
  instead of deleting them - the unverified counts (`11/11`, `28/28`, `17/17`) were
  replaced by tests actually re-run on Windows (`test_xvm_v6_cert` `7/7`,
  `test_xvm_v6_hardening` PASS); (2) the upstream inventory is `8 dirs / 5 files`
  (incl. `.githooks/`), not the proposed `5 dirs / 4 files`.
- **Q: Which number comes from a run and which from the text?**
  A: `11/11`, `28/28`, `17/17` came from text and were not re-run (Linux-only suites) -
  removed from public claims. `7/7` and the hardening PASS come from runs in this session.
- **Q: What did you not check?**
  A: Linux-only suites (`osfs_test.sh`, `osfs_lazy_test.sh`, `osfs_xl_test.sh`,
  `osfs_vm_test.sh` end-to-end under `LD_PRELOAD`), CI run IDs, PDF papers. They are
  covered by the `xeno-osfs` CI workflows; Windows-side checks are recorded in
  `docs/goal/PLAN.md`.
- **Resolution:** all 8 rows applied, with the two adjustments above.

