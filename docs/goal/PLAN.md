# GOAL 2026-12-19 (13:06 -> 19:00)

Objective: inject as much real, verified work as possible into `bahira/xeno` before 19:00 -
implement the doable TOP25 issues, run their tests for real, update the tracker and docs,
commit and push everything.

## Milestones

| # | Milestone | Done criterion | Quick win |
|---|---|---|---|
| M1 | Issue #86 - mmap bundle extraction (zero copy, bounded RSS) | `xeno_bundle extract` maps the archive (and the output) instead of malloc-ing the entry; `tests/xeno_bundle_test.py` passes, gains a large-entry check where measured peak RSS << raw size; bit-exact output; hostile/corruption rejects unchanged | yes |
| M2 | Issue #85 - `xeno_vdiff merge` (three-way, conflict detection) | diff3 over chunk hashes: clean merges, one-side edits, both-sides identical edits; real conflicts reported with ranges and no output written; merged manifest is a valid XCM1 with honest whole-file SHA-256; new checks in `tests/xeno_vdiff_test.py` pass | no |
| M3 | Tracker + docs | `docs/VERIFIED.md` records the measured numbers with the local commands; issues #85/#86 get a proof comment; milestone #16 updated; commit pushed to `main` | yes |
| M4 | CI proof | GitHub Actions `integrity.yml` run on the pushed commit is green (the only accepted proof for numbers we publish) | no |
| M5 | Stretch - #68/#69 review | Read each acceptance criterion and map it to published evidence; close only what is verifiably complete, otherwise leave a status comment | no |

## Execution notes

- Swarm decision: M1 and M2 are single-file edits with memory-safety implications
  (`xeno_bundle.c`, `xeno_vdiff.c`) sharing one clone - per the working protocol they are
  done directly, not swarmed. No two workstreams touch the same file.
- Local runs use MinGW gcc with the exact flags from `integrity.yml`; heavy CI numbers
  only come from the GitHub run.
- No irreversible action beyond the explicitly requested commit+push to `bahira/xeno`.

## Progress log

- 13:06 environment checked: clone at `d0770c9`, `gh` authenticated, 6 h left.
