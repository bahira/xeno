# M6 - Suite stability (issue #56)

Observed 2026-12-16 (9 valid full-suite runs):
- 4 green (139-141 passed, 57-190 s).
- 1 isolated failure at ~51% (name lost to `-q` truncation, pre-fix).
- 1 silent native crash: exit -1, no stdout (buffered output lost). Not reproduced.
- 2 failures of `tests/test_certified_private_rag.py` during concurrent runs; 6/6
  green in isolation. The engine's top-k ids are identical for OMP threads 1, 2, 4,
  8, so the flake could not be attributed to the native engine. The ulp-sensitive
  cross-implementation asserts were replaced by tie-tolerant ones (scores vs true IP).
- 1 failure of `tests/test_omarchy_integration.py::test_serve_script_bash_syntax`
  (subprocess/WSL). Fixed: `wsl -l -q` and `wsl ... bash -n` timeouts/OS errors now fall
  back to the brace lint instead of erroring.

Verified after the fixes:
- `python -m pytest tests/test_omarchy_integration.py -q` -> 8 passed.
- Full suite `python -m pytest -x --tb=long` -> exit 0 (no failure reproduced).

Not checked / residual risk:
- The silent crash and the ~51% isolated failure have no identified offender; both may
  recur. A verbose unbuffered loop is the way to catch them next time.
- The flaky runs coincided with concurrent pytest processes; whether that is causal is
  unproven.
