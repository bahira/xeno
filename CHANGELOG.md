# Changelog

## Unreleased

- XPv4 INT8 pre-filter tier (opt-in): `xeno_xpv4_build_i8` +
  `xeno_xpv4_topk_i8`, an exact top-k that scans 1-byte/coord keys with a
  rigorous per-row upper bound and re-ranks survivors on the FP32 keys.
  400/400 exact vs `xeno_xpv4_topk` (gamma 0/1), 1.50x at N=1M (min over runs),
  3.56x fewer key bytes. Default memory is unchanged unless the tier is built.
- `tests/test_topk_i8.c` (exactness) and the XPV4 benchmarks are now CMake
  targets; `docs/OPT_XPV4_FINDINGS.md` records what was measured, what was
  rejected (8-wide SIMD, 0.78x) and why 100x is unreachable on isotropic data.
- `benchmarks/RESULTS_XPV4_NATIVE_MINGW.md`: the native C kernel compiled and
  measured on this machine (codex_v8 17/17 and unprecedented 4/4 pass; Top-8 is
  10-15x on clustered data at 99.9 % pruned, but 0.58-1.23x on isotropic).

## 0.9.1 (2026-12-12)

- Mode `0x08`: 2-bit index into a 4-value full-bf16 palette (73 B / 256
  weights). Ternary `{-1,0,+1}` blocks land there and are the first case where
  the packed layer beats dense at batch 1 on CPU (1.33-1.51x, 85 % of the
  block-linear bytes saved).
- `scripts/real_model_check.py`: pack a real HF causal LM and report bytes,
  logit delta, prefill and decode time.
- `bench_tok_s.py --ternary` and a corrected memory ratio (the denominator no
  longer counts the untouched dense `lm_head`).
- `examples/quickstart.py`, `CITATION.cff`, `docs/BUILD.md`.
- Published on PyPI: sdist + win_amd64 wheel.

## 0.9.0

- `.xnt` streaming loader: 2.0-2.2x faster in-place decode, bit-exact.
- `XenoInfLinear` as a real `nn.Module`, swappable into a model.

## 0.9

- XENO-BF16 v0.9: adaptive block modes (Top7-3Bit `0x07`, NF12 `0x06`, ...),
  zero-aware tANS storage, fused in-register GEMV, AVX2/AVX-512 dispatch.
- `xeno_exact`, `LoopKV v2`, SuperSpear kernels.
