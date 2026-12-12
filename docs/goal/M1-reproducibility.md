# M1 — Reproducibility (Dockerfile, environment.yml, bench_repro.sh, README)

Date: 2026-12-12 · Machine: Windows 11, MinGW gcc 15.2.0, Python 3.10.4

## Files delivered

| File | Status |
|---|---|
| `Dockerfile` | new — Debian bookworm-slim, gcc/cmake/make/python3, builds with CMake, runs ctest |
| `environment.yml` | new — conda env (cmake, make, gcc_linux-64, openmp, numpy, pytest, scikit-build-core, setuptools, torch via pip) |
| `bench_repro.sh` | existing — fixed 3 portability bugs (see below), now verified end-to-end |
| `README.md` | one new section `## Quickstart / Reproduce in 5 minutes` (nothing else changed) |
| `docs/goal/M1-reproducibility.md` | this report |

## What was verified (with evidence)

### bench_repro.sh

`bash -n bench_repro.sh` → **SYNTAX-OK** (GNU bash 5.3.9).

Full run on this machine, after the fixes:
```
XPv4 CPU (in-RAM)          PASS   0       23s     peak 4.85x
XPv4 mmap 1M/2M            PASS   0       36s     peak 314.00x
Vocab Horizon LM-head      PASS   0       32s     peak 2.73x
xeno_py XPv4 (Python)      SKIP
ALL SUITES VERIFIED - 0 misses, bit-exact vs oracle
```
The Python row is SKIP only because the Python found by this shell (`/usr/bin/python3`,
a Linux build) has no `pytest`. The same test run with the Windows Python gives
`ALL TESTS PASSED (0 misses, 100% PASS)`.

Three real bugs found by actually running it (not just `bash -n`):

1. **Missing `-D_POSIX_C_SOURCE=200809L`** → `posix_memalign` / `clock_gettime` implicit
   declarations under `-std=c99`, all 4 suites BUILD-FAIL. CMake already defines it on
   non-Windows (`CMakeLists.txt:53`); the script did not. Now always passed.
2. **Platform detection trusted `uname`** → this machine's bash reports `Linux` while
   the shell can resolve a Windows-target gcc, so `EXT` (`.exe`) and the DLL name were
   wrong. Now also checks `gcc -dumpmachine` for `mingw/msys/windows/w64`.
3. **No pytest check** → a Python without pytest was reported as FAIL instead of
   SKIP, and the script exited 1. Now `import pytest` is tested first and the row is
   marked SKIP when absent.

### Python suite

`python -m pytest tests/ xeno_py/tests -q` → **`45 passed in 31.26s`**.

### CMake target names used in Dockerfile / README

All commands come from the real build files:
- `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DXENO_WARNINGS_AS_ERRORS=ON`
  (options exist at `CMakeLists.txt:13-16`; same command as README line 193).
- `cmake --build build --parallel` and `ctest --test-dir build --output-on-failure`
  (README lines 194-195).
- `bash bench_repro.sh --rebuild` (README line 196).
- No invented target: the Dockerfile does not call individual binaries.

## What could NOT be verified (honest limits)

- **Docker image not built**: `docker` is not installed on this Windows machine, so
  the `Dockerfile` was never executed. It uses only the real commands above, but a
  first build may still need a tweak (e.g. pip/torch resolution in the image).
- **No conda**: `conda` is not installed here, so `environment.yml` was not created
  or solved. Its packages are read from `pyproject.toml` (`torch>=2.1`,
  scikit-build-core), `xeno_py/pyproject.toml` (numpy/pytest extras) and
  `CMakeLists.txt` (Python3 interpreter, OpenMP).
- **No Ninja**: the Dockerfile relies on the default Makefiles generator (make is
  installed); the README keeps the `-G Ninja` variant only as a comment.
- The Dockerfile's `COPY . .` includes `.git/` (~large) because adding a
  `.dockerignore` was outside this task's file scope.
- bench_repro.sh's Python row was not verified inside the script on this machine
  (SKIP); it was verified separately with the Windows Python.

Residual risk: Docker and conda paths are unexecuted; the local path (cmake, ctest,
bench_repro.sh, pytest) is verified.
