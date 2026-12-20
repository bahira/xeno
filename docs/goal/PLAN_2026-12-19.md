# GOAL 2026-12-19 (13:06 -> 19:00)

Objective: inject as much real, verified work as possible into `bahira/xeno` before 19:00 -
implement the doable TOP25 issues, run their tests for real, update the tracker and docs,
commit and push everything.

## Milestones

| # | Milestone | Done criterion | Quick win | Status |
|---|---|---|---|---|
| M1 | Issue #86 - mmap bundle extraction (zero copy, bounded RSS) | `xeno_bundle extract` maps the archive (and the output) instead of malloc-ing the entry; `tests/xeno_bundle_test.py` passes, gains a large-entry check where measured peak RSS << raw size; bit-exact output; hostile/corruption rejects unchanged | yes | DONE - CI 50487011218: 64 MB raw and 50 MB XN27 (mode 4) extracted under a 16 MiB heap cap |
| M2 | Issue #85 - `xeno_vdiff merge` (three-way, conflict detection) | diff3 over chunk hashes: clean merges, one-side edits, both-sides identical edits; real conflicts reported with ranges and no output written; merged manifest is a valid XCM1 with honest whole-file SHA-256; new checks in `tests/xeno_vdiff_test.py` pass | no | DONE - CI 50487011218 (normal + ASAN/LSan + OOM variants) |
| M3 | Tracker + docs | `docs/VERIFIED.md` records the measured numbers with the local commands; issues #85/#86 get a proof comment; milestone #16 updated; commit pushed to `main` | yes | DONE - #85/#86 closed with evidence, VERIFIED.md + Pages updated, everything pushed |
| M4 | CI proof | GitHub Actions `integrity.yml` run on the pushed commit is green (the only accepted proof for numbers we publish) | no | DONE - run 50487011218 on a02a90c, then 50487709572 after the per-mode workspace reduction |
| M5 | Stretch - #68/#69 review | Read each acceptance criterion and map it to published evidence; close only what is verifiably complete, otherwise leave a status comment | no | DONE - both kept open (real lm_head pruning 7.2-7.7% < 45%; L0-L23 / 16K-64K not evaluated), status comments posted |
| M6 | Issue #88 - xeno_mini as WASM | a wasm32-wasi build of xeno_mini runs in a JS runtime and gives the same verdicts as the native build on the same artifacts | yes (toolchain = zig, downloadable) |
| M7 | Issue #87 - sigstore attestation | deterministic manifest of the golden vectors, keyless-signed in CI over OIDC, verified in the same run with the consumer policy, bundle published | yes (signing must be in CI anyway) | DONE - run 50534136636, bundle committed, local positive+negative verify; #87 closed |
| M8 | Issue #84 - xeno_vault AEAD | AEAD envelope per chunk with a vetted primitive (OpenSSL via the cryptography package), key in the manifest, crypto-shred, tamper tests | no | DONE - VLT1 AES-256-GCM, keygen/seal/open/check/shred, integrity run 50533825569 green; #84 closed |

## Execution notes

- Swarm decision: M1 and M2 are single-file edits with memory-safety implications
  (`xeno_bundle.c`, `xeno_vdiff.c`) sharing one clone - per the working protocol they are
  done directly, not swarmed. No two workstreams touch the same file.
- Local runs use MinGW gcc with the exact flags from `integrity.yml`; heavy CI numbers
  only come from the GitHub run.
- No irreversible action beyond the explicitly requested commit+push to `bahira/xeno`.

## Progress log

- 13:06 environment checked: clone at `d0770c9`, `gh` authenticated, 6 h left.
- 13:10 M1 coded: `xeno_bundle extract` now maps archive + output; `-Werror` caught a real
  use-after-free (`ent->mode` after `free(e)`), fixed before the first run.
- 13:14 M2 coded: `xeno_vdiff merge` (diff3 over chunk hashes) + test scenarios
  (clean / one-sided / identical both-sided / conflict / `--prefer` / diff-apply round-trip).
- 13:16 first integrity run 50486224913 RED: the new heap-cap test exposed that
  `xeno_decompress_auto` allocated its 6N workspace unconditionally (even for m1/m4).
  Fixed to allocate only for modes 2/3/5; test now caps a raw entry (and a compressed one
  when the router picks a mode without workspace).
- 13:22 run 50486574542 RED: the cap also hit the ASAN runtime (the suite replays the test
  on `xeno_bundle_asan`); cap test restricted to the plain build.
- 13:23 run 50486807485 RED: LeakSanitizer found unreleased buffers in `cmd_merge`;
  every path now frees what it allocated.
- 13:26 run 50487011218 GREEN on a02a90c (normal, ASAN+UBSAN+LSan, OOM injection,
  golden XN27 gate, cross-build determinism).

