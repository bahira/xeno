# M2 - Test hygiene (issue #52)

Done:
- `tests/test_xpv4_plato_mcp.py`: `setUpClass` skips (not errors) when no gcc/cc exists.
- `tests/test_xpv4_mcp.py`: the default AVX2/BMI2/FMA flags are preceded by an x86-host
  check (`pytest.skip` elsewhere); `import platform` added.
- `xeno_py/tests/test_portable_parity.py`: now exposes `test_portable_parity()` so
  pytest collects it (it previously collected 0 tests).

Verified:
- `python -m pytest tests/test_xpv4_mcp.py tests/test_xpv4_plato_mcp.py xeno_py/tests/test_portable_parity.py -q` -> 10 passed (74 s).
- `python -m pytest xeno_py/tests/test_portable_parity.py --collect-only -q` -> 1 test collected (was 0).

Not checked: the gcc-missing skip path and the non-x86 skip path (this host has gcc and is x86).

Residual risk: none known; the guards mirror the existing pattern of test_xpv4_mcp.py.
