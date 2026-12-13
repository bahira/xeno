# XENO on low-bit-quantized weights — measured

**Question:** is the XENO lossless BF16 codec *complementary* to 2/4-bit weight
quantization (GGUF i-quants, IQ2_XXS…), or *redundant*?

**Answer in one line:** redundant for the quantized weights and for the code
stream itself; XENO never beats plain bit-packing of the codes, and it only
"compresses" dequantized low-bit weights because they have few distinct values
— at a size (≈8.75 bits/weight for 2-bit) that is far larger than the 2-bit code.

## Exact command

```powershell
$env:PYTHONPATH="C:\Users\Yuri\Documents\XENO-2765"
python benchmarks/bench_xeno_on_lowbit.py
```

Environment: Windows, `transformers 5.15.0`, `torch 2.9.1+cpu`, model
`Qwen/Qwen2.5-0.5B-Instruct` loaded with `local_files_only=True`, float32, CPU.
Codec: `xeno_py.xeno_py.compress_bf16` (BLK = 16384 elements). The shipped
`xeno_core.dll` was checked against a fresh build from the current
`xeno_cross.h`: identical output on every probe (the constant-input floor below
is a real property of the current codec, not a stale DLL).

Scope: the 169 `nn.Linear` weight matrices only (embedding and norms excluded) =
**493.961 M weights**, raw BF16 = **942.16 MiB**. XENO size = `len(packed) +
len(offsets)` (offsets are required to decode). Every representation was
verified to round-trip losslessly before its number was accepted.

## Quantizer definitions (exact)

- **4-bit, symmetric per row:** `s = absmax_row/8`, `q = clip(rint(w/s), -8, 7)`,
  dequant `q·s`, code stream `q+8` ∈ 0..15.
- **2-bit, symmetric per row:** levels `[-1.5,-0.5,0.5,1.5]`, `s = absmax_row/1.5`,
  code = nearest level index ∈ 0..3, dequant `level·s`.

## Results

### XENO on BF16 weight tensors (stored = packed + offsets)

| representation | XENO size | vs raw BF16 | ratio | bits/weight |
|---|---:|---:|---:|---:|
| (a) original BF16 | 627.90 MiB | 942.16 MiB | **0.666** | 10.66 |
| (b) 4-bit dequant → BF16 | 598.30 MiB | 942.16 MiB | **0.635** | 10.16 |
| (c) 2-bit dequant → BF16 | 515.37 MiB | 942.16 MiB | **0.547** | 8.75 |

(c) is smaller than (b) by 0.861× — fewer distinct values, more redundancy, as
expected. But 8.75 bits/weight is still ~4.4× the 2 bits the code stream needs.

### XENO on the raw code streams

| stream | XENO size | vs plain bit-pack | ratio | vs uint16 stream |
|---|---:|---:|---:|---:|
| (d) 4-bit codes (0..15) as uint16 | 474.07 MiB | 235.54 MiB | **2.013×** | 0.503 |
| (d) 2-bit codes (0..3) as uint16 | 474.07 MiB | 117.77 MiB | **4.025×** | 0.503 |

### Fairer test: already bit-packed codes, reinterpreted as uint16

| stream | XENO size | packed size | ratio |
|---|---:|---:|---:|
| (d′) 4-bit packed → XENO | 238.07 MiB | 235.54 MiB | **1.011×** |
| (d′) 2-bit packed → XENO | 120.53 MiB | 117.77 MiB | **1.023×** |

## Interpretation

**Does XENO still compress dequantized 2-bit weights?** Yes, relative to BF16
(0.547 vs 0.666), because dequantized weights collapse to a few distinct values
per row. But that is the wrong baseline: nobody stores dequantized weights. The
honest comparison is against the codes themselves, and there 2-bit codes cost
2 bits/weight while the dequantized-and-XENO'd tensor costs 8.75 — XENO is
**redundant on top of quantization**, not complementary.

**Does compressing the codes beat plain bit-packing?** No. XENO is 2.0× worse
than 4-bit packing and 4.0× worse than 2-bit packing when codes are stored one
per uint16; even after pre-packing the codes it is slightly *worse* than the
packed size (1.011× and 1.023×, i.e. pure overhead).

**Why (measured, not assumed):** the codec stores the low byte of each 16-bit
BF16 word essentially raw, so it can never go below 8 bits/element. A block of
all-zeros compresses to 0.503 (16488 B for 16384 elements) on both the shipped
and a freshly built DLL. Code streams have a constant high byte, so they hit
exactly that floor; the low byte (which carries all the code entropy) is not
entropy-coded.

**What this says about i-quants:** XENO does not add value on top of an i-quant
weight pipeline. Once weights are quantized, the compact artifact is
codes + scales, and XENO neither shrinks the codes below packing nor helps the
dequantized form. Any complementarity would have to come from BF16 data that
quantization leaves untouched (e.g. BF16 KV cache, activations, or a BF16
residual), not from the quantized weights.

## What this does NOT say

- **No accuracy / perplexity claim.** Only compression ratios are measured. The
  quantizers here are simple round-to-nearest (no GPTQ/AWQ/i-quant calibration),
  so nothing here speaks to model quality at 2/4-bit.
- No speed claim, no end-to-end memory claim including embeddings/norms.
- The 2-bit codec floor is a property of the current `xeno_core` codec; a codec
  that entropy-coded the low byte could change the (d)/(d′) conclusion.

## Reproduce / caveats

- The benchmark asserts lossless round-trip on the first matrix for a/b/c/d4/d2
  before trusting any ratio.
- All Linear dimensions are multiples of 128, so tensors align to the 16384
  block with negligible padding.
- Do not commit or push; this file and `benchmarks/bench_xeno_on_lowbit.py` are
  the only artifacts.
