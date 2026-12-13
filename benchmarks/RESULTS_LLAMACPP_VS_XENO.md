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
of Q4_K_M vs BF16 vs XENO-packed BF16 on the same prompts. That eval does not
exist in this repo yet.

## What a fair comparison would require

1. Run the **XENO C inference engine**, not the torch eager path, on the same
   model and hardware as llama.cpp.
2. Same thread count, prompt and generation length for both.
3. An **equal-quality axis**: perplexity (plus a task eval) for BF16,
   XENO-packed BF16 (must match BF16 exactly), Q4_K_M, Q5_K_M, ... plotted
   against file size.
4. Variance discipline: at least 5 runs, report median and max, since this
   host swings 4x.

## The planned bridge

`bahira/xeno-llamacpp` is the planned home of `GGML_TYPE_XENO` (and Q6/Q8) in
llama.cpp - **not implemented yet**. Until that lands there is no XENO
llama.cpp backend to benchmark against. (This repo's `integrations/llama.cpp/`
BF16 runtime hook is a separate thing, not a `GGML_TYPE_XENO` backend.)

## Provenance

- Verified this session on this machine: llama.cpp pp/tg numbers; XENO torch
  pack/unpack/generation numbers.
- Quoted from `benchmarks/RESULTS_HEAD_TO_HEAD.md`: codec ratios.
- Not measured: accuracy of Q4_K_M, XENO C engine speed, any GPU path.
