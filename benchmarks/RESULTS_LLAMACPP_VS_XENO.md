# llama.cpp vs XENO: what was measured, what is comparable (issue #48)

Date: 2026-12-13. Machine: Intel Haswell-class i7-7660U (2 cores / 4 threads),
shared and noisy host. Every number below was measured on this machine in this
session, except where it says "previously measured". Nothing is estimated.

## What each tool is

- **XENO** is a lossless BF16 codec plus a C inference engine. Packed weights
  unpack bit-exact (0 mismatches below), and the engine is designed to run them
  from compressed memory.
- **llama.cpp** is an inference engine built on ggml, including lossy k-quant
  formats. The run below uses **Q4_K_M**: the weights are quantized, so the file
  is smaller but it is no longer the original model.

## Measured this session

Model: `Qwen2.5-0.5B-Instruct`.

### llama.cpp - winget build `6f8895fee/9893`, Q4_K_M, CPU, `-ngl 0`, 4 threads

Q4_K_M file: 462.96 MiB, 630.17M params.

| measure | runs | result |
|---------|-----:|--------|
| pp128  | 3 | max **44.95 t/s** |
| tg64   | 5 | 10.21, 15.59, 12.79, 3.52, 7.93 t/s -> max **15.59**, median **10.21** |

Variance: tg64 spans 3.52-15.59 t/s (4.4x slowest to fastest) with the same
binary, model and thread count. The host is shared; a single number means
little here.

### XENO - torch eager path, BF16, `benchmarks/bench_inference.py`

Same model, native BF16 weights, 2 torch threads.

| step | result |
|------|--------|
| native BF16 generation | **0.40 tok/s** (80.1 s) |
| XENO pack | **193.0 s**, 1260 MB -> 841 MB (**66.75%**) |
| XENO unpack | **198.3 s**, **0 mismatches** (bit-exact) |
| generation after unpack | **0.43 tok/s** |

### Previously measured: codec ratios (quoted, not re-run)

From `benchmarks/RESULTS_HEAD_TO_HEAD.md` (2026-12-12, same class of machine),
on 988.1 MB of unique BF16 weight bytes, fed per-tensor to each compressor:

| method | ratio |
|--------|------:|
| **XENO** (`xenocodec.pack_bf16_storage`) | **66.40%** |
| lzma -9 | 70.85% |
| zstd -19 | 77.24% |
| zlib -9 | 79.33% |

## What is NOT comparable

**0.40 tok/s vs 10-15 tok/s is an engine comparison, not a XENO-vs-llama.cpp
comparison.** The pair differs in engine (PyTorch eager vs ggml), precision
(BF16 vs 4-bit k-quant), and thread count (2 vs 4), and the XENO number was
taken after unpacking back to plain BF16, so it measures the codec's zero-cost
claim, not XENO running compressed weights. Nothing in that pair isolates
XENO's codec. Do not cite it as "XENO is 25x slower than llama.cpp".

Also not comparable with each other: the two XENO percentages. 66.75% is over
the whole 1260 MB state_dict as `bench_inference.py` sums it; 66.40% is over
988.1 MB of unique BF16 tensor bytes. The difference is the tied embedding:
Qwen2.5-0.5B has `tie_word_embeddings=true` (vocab 151936 x hidden 896), so the
state_dict lists `embed_tokens` and `lm_head` separately (~272 MB twice), while
RESULTS_HEAD_TO_HEAD counts each byte once. They agree closely, but they are
different payloads, not one result.

## What IS comparable

The only honest axis is **compressed size at equal quality**:

- XENO is lossless: 656,122,908 bytes for the BF16 weights (66.40%), output
  bit-identical to the input.
- Q4_K_M is lossy: 462.96 MiB for the same model, smaller, at an accuracy cost
  that was **not measured here**.

So "XENO 66.40% vs Q4_K_M 462.96 MiB" is not a result: one keeps the model,
the other changes it. Closing that gap needs a perplexity / task-accuracy eval
of Q4_K_M vs BF16 vs XENO-packed BF16 on the same prompts. The perplexity part
now exists (next section); a task-accuracy eval is still missing.

## Perplexity vs size (measured in CI, 2026-12-14)

`Qwen2.5-0.5B-Instruct`, wikitext-2 test, 40 chunks of 512 tokens, CPU, 4 threads,
llama.cpp `b13171` prebuilt, official GGUFs from `Qwen/Qwen2.5-0.5B-Instruct-GGUF`
(`.github/workflows/ppl.yml` in this repo, green run 49299917132). PPL is
`llama-perplexity`'s final estimate +/- its own standard error:

| weights | file size | PPL | vs fp16 |
|---|---:|---:|---:|
| fp16 GGUF | 1,266 MB | 14.4849 ± 0.419 | - |
| q8_0 | 676 MB | 14.5656 ± 0.422 | +0.081 |
| q6_k | 650 MB | 14.5641 ± 0.422 | +0.079 |
| q4_k_m | 491 MB | 14.9989 ± 0.435 | +0.514 |
| q2_k | 415 MB | 16.5222 ± 0.488 | +2.037 |
| **XENO sidecar** | **663 MB** | **= fp16 exactly** | **0** |

The XENO row is not a separate run: `xeno-llamacpp`'s `xeno_gguf.py` packs the
BF16 tensors with XENO and rebuilds the GGUF **bit-exactly** (whole-file sha256
verified), so llama.cpp necessarily computes the same PPL - 0 is a guarantee,
not a measurement. Size caveat: the 663 MB sidecar is built on a BF16 GGUF that
stores the tied embedding once (994 MB); the official GGUFs above store it
twice, so their sizes include ~272 MB of duplicated embedding.

Read: q8_0/q6_k are within noise of fp16, q4_k_m is ~1.2 sigma worse, q2_k is
clearly worse (+2 PPL, ~4 sigma). XENO sits at 66.7% of the file for exactly
zero quality change; the lossy k-quants buy more size and pay in PPL.

Cross-check, not a match: `benchmarks/eval_ppl_wikitext.py` (HF fp32, same text,
half-context sliding window mirroring llama.cpp's default) gives **17.5685**
over 10,495 tokens against llama.cpp's 14.4849. A ~20% gap means the two
harnesses still differ in convention (tokenization or window accounting) -
UNVERIFIABLE which one without reading llama.cpp's perplexity source. The GGUF
table above is internally consistent (one binary, one convention); the torch
number is quoted only as a discrepancy, never as agreement.

### ARC-Easy accuracy (CI, 100 questions, first-token logprobs)

| weights | accuracy | letters outside top-20 |
|---|---:|---:|
| fp16 | 72/100 = 0.720 | 23 |
| q4_k_m | 67/100 = 0.670 | 23 |
| q2_k | 67/100 = 0.670 | 24 |

Caveats: one 100-question sample (±~5 points at this n), a letter outside the
top-20 candidates counts as wrong (equal bias across models), and q2_k ties
q4_k_m here despite its much worse PPL - the sample is too small to separate
them.

## What a fair comparison would still require

1. Run the **XENO C inference engine**, not the torch eager path, on the same
   model and hardware as llama.cpp.
2. Same thread count, prompt and generation length for both.
3. An **equal-quality axis**: perplexity (plus a task eval) for BF16,
   XENO-packed BF16 (must match BF16 exactly), Q4_K_M, Q5_K_M, ... plotted
   against file size.
4. Variance discipline: at least 5 runs, report median and max, since this
   host swings 4x.

## The bridge

`bahira/xeno-llamacpp` hosts `GGML_TYPE_XENO_Q6/Q8` (lossy, measured unusable:
PPL 14.9x-22.5x worse) and now `xeno_gguf.py`, a **lossless GGUF sidecar**:
XENO-pack the BF16 tensors, rebuild the exact GGUF on load (whole-file sha256
verified), so llama.cpp runs unchanged on the restored weights. A native
`GGML_TYPE_XENO` remains blocked by ggml's fixed `type_size` per block against
XENO's variable-rate codec; the sidecar is the integration that works today.
(This repo's `integrations/llama.cpp/` BF16 runtime hook is a separate thing.)

## Provenance

- Verified this session on this machine: llama.cpp pp/tg numbers; XENO torch
  pack/unpack/generation numbers.
- Quoted from `benchmarks/RESULTS_HEAD_TO_HEAD.md`: codec ratios.
- PPL table: CI run 49282267827 of `.github/workflows/ppl.yml` (2026-12-14);
  GGUF sizes from the HF API metadata of `Qwen/Qwen2.5-0.5B-Instruct-GGUF`;
  XENO sidecar size measured by `xeno-llamacpp/xeno_gguf.py` on the BF16 GGUF.
- Not measured: task accuracy of any quant, XENO C engine speed, any GPU path.
