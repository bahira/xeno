# XENO — bit-exact lossless compression for BF16 weights

XENO is a lossless BF16 codec plus a compressed-domain compute toolkit, written in
C99 with AVX2/AVX-512 paths. It stores and reads BF16 tensors bit-exactly and exposes
the compressed data to inference, retrieval and exact-arithmetic kernels.

It is not a quantization. Decompressed weights are the original ones, so there is no
perplexity loss to trade against. It does not edit, abliterate or refuse-tune models.

[![CI](https://github.com/bahira/xeno-2765/actions/workflows/ci.yml/badge.svg)](https://github.com/bahira/xeno-2765/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/xenocodec.svg)](https://pypi.org/project/xenocodec/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25120889.svg)](https://doi.org/10.5281/zenodo.25120889)

## Measured results

| Model | Result | Verification |
|---|---|---|
| Qwen4-35B-A3B (MoE, 33 shards) | 113.65 GB → 75.38 GB (66.32%) | `sha256` + `memcmp == 0`, per tensor |
| Qwen2.5-0.5B (BF16, dense) | 66.40% storage, 72.54% live RAM | 290/290 tensors exact |

The 35B checkpoint is published and runnable today:
[ichibanm/Qwen4-35B-A3B-XENO](https://huggingface.co/ichibanm/Qwen4-35B-A3B-XENO).
The 33 shards stream into PyTorch via `mmap` with 0 bytes of unpacked safetensors
written to disk.

These are storage and footprint numbers on the two models named above. They are not a
general compression guarantee, and they do not make an arbitrarily larger model fit.

## Install and run

```sh
pip install xenocodec
```

Reproduce every published number on your own machine:

```sh
./bench_repro.sh
```

End-to-end example with a real 35B model, including the streaming loader:
[model card, section 2](https://huggingface.co/ichibanm/Qwen4-35B-A3B-XENO#2-quick-start-on-your-gpu).

## What it is not

- Not readable by vLLM, SGLang or ExLlamaV3 directly. `.xnt` is XENO's own container;
  stream it with `load_xnt_into_model()`, or rebuild plain safetensors with
  `python qwen4_xnt.py unpack --shards 1-33`.
- Not an EXL3 codebook implementation. EXL3 is studied only as an inspiration.
- Not validated on GPUs other than the Tesla T4 used for the six standalone CUDA
  kernels (`sm_75+`).

## Status and limits

- CI: 10/10 jobs green (ubuntu-gcc, ubuntu-clang, windows-mingw64 `-Werror`,
  PyTorch bindings, CLI, GitHub Pages), 23/23 CTest suites with ASAN/UBSAN.
- x86_64 AVX2/AVX-512 is the optimized path. An Arm64 scalar fallback exists and is
  bit-exact, but slower; NEON is not implemented and the full CTest suite is x86-only.
- On real weights, spectral pruning does not win: measured at 0.91× on `lm_head` in
  the XENO benchmark notes. Negative results are published on purpose.

## License

MIT. If you use this work, cite the DOI above.
