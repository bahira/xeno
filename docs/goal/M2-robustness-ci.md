# M2 — Robustness CI: findings and report

Scope: `.github/workflows/ci.yml` only (plus this report). No other file was touched.

## What was added to ci.yml

Three new jobs, appended after `windows`, keeping the existing style (2-space
indent, `actions/checkout@v5`, `actions/setup-python@v5` as already used in
`ci-xeno-spear.yml`).

### 1. `asan-ubsan` (ubuntu-latest)

- Configure: `cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug
  -DXENO_ENABLE_OPENMP=OFF -DXENO_BUILD_BENCHMARKS=OFF
  -DCMAKE_C_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer"`
- Build targets: `test_xpv4_codex_v8`, `test_xpv4_unprecedented`, `test_topk_i8`.
- Run: `ctest -R 'xpv4_codex_v8_verification|xpv4_unprecedented_engines|xpv4_topk_i8_exactness'`
  with `ASAN_OPTIONS=halt_on_error=1:detect_leaks=1` and
  `UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1`.

Rationale: these three are the fast test binaries; the 1M-token benchmarks are
slow under ASAN. OpenMP is disabled because libgomp and the ASAN runtime do not
mix reliably, and none of these three needs it.

### 2. `macos-scalar` (macos-latest)

- `cmake -S . -B build -DXENO_FORCE_SCALAR=ON`
- `clang -O2 -std=c99 -Icore tests/test_topk_i8.c -o test_topk_i8 -lm && ./test_topk_i8`

Why only `test_topk_i8`: `CMakeLists.txt` lines 21-28 return early when
`XENO_ARM64 OR XENO_FORCE_SCALAR` is set, with the message
"Portable mode: skipping the AVX2-only CMake/CTest suite." So on arm64 macOS the
CMake configure step defines **no** targets and **no** tests at all. The only
test that can still be built by hand is `test_topk_i8`: it is header-only
(`-Icore` + `-lm`), and `core/xpv4/xeno_xpv4.c` has scalar `#else` branches
(lines 200, 240) around its `#ifdef __AVX2__` kernels. All other tests link
`xeno_xpv4_codex` / `xeno_spear_v3`, whose CMake targets are not defined in
portable mode, so they are excluded from this job.

### 3. `python` (ubuntu-latest, matrix 3.10 / 3.11 / 3.12)

ci.yml had **no** pytest step (the full Python suite lives in
`ci-xeno-spear.yml`, which is outside this milestone's write scope), so the
matrix runs the subset of the Python suite that needs no compiled artifact:

```
python -m pytest tests/test_qwen4_xnt_generic.py tests/test_qwen4_xnt_stream.py \
  tests/test_xeno_inf.py xeno_py/tests/test_xeno_py.py -q --maxfail=1
```

with `PYTHONPATH=bindings/python`, `numpy` and `pytest` installed.
`xeno_py/tests/test_xeno_py.py` skips itself when torch is absent
(`pytest.importorskip("torch")`), and `tests/test_xeno_inf.py` skips only the
tests that need `xeno_spear_v3`. Both packages declare `requires-python = ">=3.9"`.

## Test names referenced (verified against build-mingw)

`build-mingw/CTestTestfile.cmake` lists all 23 tests; the ones used here are:

- `xpv4_codex_v8_verification`
- `xpv4_unprecedented_engines`
- `xpv4_topk_i8_exactness`

## Evidence gathered locally

- `XENO_FORCE_SCALAR` exists: `CMakeLists.txt:16`
  (`option(XENO_FORCE_SCALAR "Disable AVX2 and build the portable scalar path" OFF)`),
  and lines 21-28 return early when it is ON.
- `test_topk_i8` compiles and passes with **no** `-mavx2` on x86_64 MinGW gcc 15.2:
  `gcc -O2 -std=c99 -Icore tests/test_topk_i8.c -o ... -lm` then
  `topk vs topk_i8: 400 checks, 0 mismatches -- PASS` (exit 0). This exercises
  the scalar path, but on x86_64, not arm64.
- The Python subset passes locally (Python 3.10): `18 passed, 1 skipped`.
- YAML parses:
  `python -c "import yaml; yaml.safe_load(open('.github/workflows/ci.yml'))"`
  -> jobs `['linux', 'llm-asm', 'windows', 'asan-ubsan', 'macos-scalar', 'python']`.

## What could NOT be verified

- **GitHub Actions cannot be run from this machine.** The jobs are validated only
  for YAML syntax; whether they are green is only knowable on the first push.
- **macOS arm64** was not executed. `test_topk_i8` was verified scalar on x86_64
  MinGW only; the header has no architecture-specific code, but arm64 clang
  behaviour (e.g. strict aliasing/alignment warnings) is unverified.
- **ASAN/UBSAN**: the sanitized build was not executed here (no ctest/cmake on
  PATH in this shell). Pre-existing undefined behaviour may surface on the first
  run; that is the purpose of the job, but it may be red initially.
- **Python 3.11 / 3.12**: only 3.10 is installed locally; 3.11/3.12 compatibility
  is assumed from `requires-python = ">=3.9"` and unverified.

## Lead review (2026-12-12)

Independently re-checked: actions/checkout@v5 and setup-python@v5 are already used elsewhere in ci.yml (no bump); the 4 pytest files exist; the YAML parses (pyyaml); and `gcc -O2 -std=c99 -Icore tests/test_topk_i8.c` (no -mavx2) builds and prints `400 checks, 0 mismatches -- PASS` -> the scalar path used by the macOS job is real. NOT verified (cannot): GitHub Actions execution, macOS arm64 clang, Python 3.11/3.12, and the sanitizer run.
