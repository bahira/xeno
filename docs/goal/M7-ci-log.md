# M7 - CI log analysis (issue #57)

Finding: there is NO failing CI run in `docs/data/ci/ci-49600287895.log`.
- 0 occurrences of `##[error]`; 17 `Complete job` entries.
- The `Bus error (core dumped)` at `tests/osfs_lazy_test.sh:229` is the EXPECTED output
  of the SIGBUS check: the next line is `✅ mmap sur chunk corrompu : SIGBUS immédiat`
  and the step ends with `BILAN LAZY : 25 ✅ / 0 ❌`.

The "CI red" claim came from a survey misread, repeated by me before checking the whole
log. Corrected in `docs/ANALYSIS_SWARM_2026-12-16.md`.

Not checked: no Linux host here, so the lazy-FS path was not re-executed.

Residual risk: local instability remains unexplained (see M6); the lazy-FS stack may
still be involved even though this log is green.
