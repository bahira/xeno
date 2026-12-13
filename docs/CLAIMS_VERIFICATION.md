# External claims verification (2026-12-13)

Third-party summary of XENO / xeno-lang / SuperSpear (from Grok) checked against
the actual READMEs and this repo. Verdicts: TRUE / FALSE / PARTIAL / UNVERIFIABLE.

## xeno-lang (README fetched from GitHub, 4507 chars)

| Claim | Verdict | Evidence |
|---|---|---|
| 73 kernels | TRUE | README badge and table: "Benchmark kernels: 73" |
| 0 parity failures | TRUE | README: "Parity failures (XL vs the C reference): 0", "Special-value parity failures: 0 (over 49 float kernels)" |
| ~5.75x geomean vs C | TRUE with a caveat | README: "Speedup vs C `-O2` (geomean): 5.75x"; at the *same* flags it is 2.48x, vs C++ 2.05x |

## SuperSpear (README fetched from raw.githubusercontent)

| Claim | Verdict | Evidence |
|---|---|---|
| Discovered algebraic kernels (SiLU, GELU, Softmax, RMSNorm, exp, Sinkhorn) | PARTIAL | README: symbolic regression exports closed forms as WASM/C99/Python; 92 kernels published, 111 tasks registered. The specific function list is not enumerated in the README |
| Parity audited (WASM/C99/PyTorch) | TRUE | README: "WASM<->JS, C99<->WASM, and JS/WASM/C/PyTorch operator parity in CI" |
| Softmax ~7x, RMSNorm ~2.8x, Sinkhorn ~6-7x | UNVERIFIABLE from the README | Per-kernel speedups live in the ledger via the `meta` block; the README itself warns that operation counts and wall-clock timings are separate measurements |

Note: the "73 kernels" figure belongs to xeno-lang, not SuperSpear (92 published kernels).

## XENO numbers (this repo)

| Claim | Verdict | Evidence |
|---|---|---|
| Qwen2.5-0.5B: 66.4% storage | TRUE | `benchmarks/RESULTS_HEAD_TO_HEAD.md` (988.1 MB BF16, 66.40% in 72 s) |
| 72.5% live RAM, 290/290 exact | FROM THE README, not re-measured here | README + HF card; only 66.40% was re-verified in this repo |
| Qwen4-35B-A3B: 66.32% (113.65 -> 75.38 GB) | TRUE | HF card `ichibanm/Qwen4-35B-A3B-XENO` |
| Fused GEMV beats/equals the decompressed path | PARTIAL | The fused path exists (Mode 0x07); "beats" depends on tensor size and was not re-measured on this machine |
| llama.cpp patch not wired everywhere | TRUE | `bahira/xeno-llamacpp` states "not implemented yet" |
| Q6/Q8 lossy PPL degradation 15-22x | UNVERIFIABLE here | No perplexity evaluation exists in this repo yet (same gap as roadmap #6) |

## Structural correction

"Others decompress then compute; XENO computes on the compressed stream" is FALSE as a
distinction: llama.cpp's k-quants also decode inside the kernel. The real difference is
lossless bit-exact (XENO) vs lossy (k-quants), plus XENO being a general codec.
