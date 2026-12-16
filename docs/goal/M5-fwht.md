# M5 - FWHT consolidation (issue #55)

Done:
- New `xeno_py/xeno_py/fwht.py` with `fwht_last_axis(x, d_pad, dtype=float32, normalize=True)`:
  the Hadamard butterfly shared by the three modules.
- `tfq._fwht_apply`, `plato_private._fwht_matrix_rows` and `exact_kv._fwht_last_axis_f64`
  now delegate to it. Each module KEEPS its own sign generator: the semantics differ
  (Rademacher via `default_rng` vs SplitMix64) and changing them would break already
  encoded data.

Verified:
- `python -m pytest tests/test_tfq_dual_tier.py tests/test_private_key_rotation.py tests/test_exact_kv.py -q` -> 15 passed (11.4 s).

Not checked: the full suite after this refactor (done at the end of the run).

Residual risk: the helper is exercised only through those three modules' tests.
