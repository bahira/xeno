# XENO GEMV in pure x86-64 assembly (`usecases/xeno_asm`)

The lossless XENO in-register GEMV rewritten in hand-written assembly: no CRT,
no libc, no runtime. Entry point only, kernel32 for file I/O, timing and exit.

| File | Role |
|---|---|
| `xeno_gemv.s` | GAS Intel syntax, AVX2. Decodes the lossless stream (4-bit exponent codes + `M = sign\|mant7`) in registers, FMA dot, exact escape correction, prints `float bits (8 hex) \| elapsed ticks (16 hex) \| frequency (16 hex)`. |
| `dump_stream.c` | Writes `bundle.bin` (`u64 n \| u32 nesc \| u32 pad \| u8 lut[16] \| stream \| x \| esc_idx \| esc_e`) and prints the C reference bits. |
| `xeno_layer.s` | Full layer in assembly: multi-row matmul (row GEMV), softmax with a polynomial `exp` (no libm), argmax, categorical sampling (xorshift32 + inverse CDF). Prints `argmax \| sample \| sum \| p[sample]` as hex. |
| `dump_layer.c` | Writes `layer.bin` for the layer kernel and prints the double-precision C reference. |

## Build and run

```
gcc -c xeno_gemv.s -o xeno_gemv.o
gcc -nostdlib -nostartfiles -o xeno_gemv xeno_gemv.o -lkernel32 \
    -Wl,--entry=_start -Wl,--subsystem,console
gcc -O3 -mavx2 -mfma -ffp-contract=off dump_stream.c -lm -o dump_stream
./dump_stream weights.bf16 1 bundle.bin
./xeno_gemv
```

No NASM was available on the build machine, so GNU as (GAS) is used; the
machine code is the same. The PE has no CRT: only kernel32 is imported
(`CreateFileA`, `ReadFile`, `VirtualAlloc`, `QueryPerformanceCounter`,
`QueryPerformanceFrequency`, `GetStdHandle`, `WriteFile`, `ExitProcess`).

## Verified here (real output)

Bit-exact against the C AVX2 kernel (`ingemv.c`), same accumulation order:

| tensor | asm bits | C bits |
|---|---|---|
| 4.36M weights (`down_proj`, scale 1) | `41b652b2` | `41b652b2` |
| 69.7M weights (scale 16) | `c2bbfc9d` | `c2bbfc9d` |

Speed on 69.7M weights (best of 3 asm runs, C best of 31):

| kernel | ms per dot | Gweight/s |
|---|---|---|
| pure asm | 35.8 | 1.95 |
| gcc -O3 C | 36.9 | 1.89 |

## Full layer (`xeno_layer.s`)

matmul (one GEMV per row, shared x) -> softmax (max subtract, polynomial `exp`,
normalize) -> argmax -> categorical sampling. The `exp` is a degree-5 polynomial
on `2^f` with the integer exponent rebuilt in the float bits (no libm, ~2e-6
relative error). The sampler is xorshift32 with `u = (state >> 8) / 2^24` and an
inverse-CDF walk.

Verified against the double-precision C reference on real `down_proj` weights:

| shape | argmax | sample | p[sample] asm | p[sample] C |
|---|---|---|---|---|
| 64x512 | 44 | 34 | 0.01484744 | 0.014847432 |
| 128x1024 | 94 | 68 | 0.006457995 | 0.006457992 |

The argmax and sampled index match exactly; the probability differs by ~5e-7
relative (float `exp` approximation vs libm `exp`).

## Honest limits

- This is the GEMV compute kernel, not a full inference engine: no attention,
  softmax, sampling or weight loading beyond one tensor. It is the same core the
  C in-register kernel implements.
- "No OS" is not literal: a PE runs under Windows. There is no CRT and no libc,
  and kernel32 is the only dependency (the role syscalls play in llm.asm). A
  truly OS-less UEFI/bare-metal variant was not built: this machine has no
  QEMU/OVMF to test it.
- Performance is at parity with gcc -O3 on this CPU (i7-7660U, 2 cores), not
  above it: the decode is ALU-bound, as documented in `usecases/xeno_q6q8`.
  Measurements are noisy under load.
## MLP block (xeno_block.s)

LayerNorm -> W1 -> GELU -> W2 -> residual, all in assembly:
`h = LN(x)*gamma + beta`, `g = W1 h`, `g = GELU(g) = g/(1+exp(-1.702 g))`,
`y = W2 g`, `out = x + y`. The GEMV is shared with the other kernels through a
row subroutine; escapes are resolved with a global cursor.

Verified against the double-precision C reference (real `down_proj` weights):

| d x dff | asm sum / argmax | C sum / argmax |
|---|---|---|
| 32 x 128 | -4.365367 / 19 | -4.365367135 / 19 |
| 64 x 64 | -4.381674 / 19 | -4.381671929 / 19 |
| 64 x 128 | -4.320546 / 19 | -4.320546642 / 19 |

Two real bugs were found and fixed by this test: the LN output loop reused `r9`
(the `esc_e` pointer), and the polynomial `exp` needed an upper exponent
clamp for GELU. `d` must be a multiple of 32 (the GEMV processes 32 weights per
iteration).
## Multi-head attention (xeno_attn.s)

`Q = X Wq^T`, `K = X Wk^T`, `V = X Wv^T`, per head `softmax(Q K^T / sqrt(hd)) V`,
then `out = X + O Wo^T`, all in assembly with the shared row GEMV and a global
escape cursor.

Verified against the double-precision C reference (real weights):

| S x d, H | asm sum / argmax | C sum / argmax |
|---|---|---|
| 4 x 32, H=2 | -3.285889 / 19 | -3.285889799 / 19 |
| 8 x 32, H=4 | -2.562946 / 19 | -2.562945051 / 19 |
| 4 x 64, H=4 | -2.679459 / 171 | -2.679461329 / 171 |

A real bug was found here: the row stream pointer was computed once per row but
`gemv_row` advances it, so every token after the first read the next row's
weights. It is now recomputed per token. `d` must be a multiple of 32.
## Full transformer block + token loop (xeno_tblock.s)

Per token: `h=LN1(x)`, `q=Wq h`, `k=Wk h`, `v=Wv h` appended to a KV cache,
per-head `softmax(q K^T / sqrt(hd)) V`, `x += Wo o`, `h=LN2(x)`,
`g=W1 h`, `g=GELU(g)`, `x += W2 g`. The token loop runs T steps
autoregressively with the KV cache.

Verified against the double-precision C reference:

| T x d, H, dff | asm sum / argmax | C sum / argmax |
|---|---|---|
| 4 x 32, H=2, 64 | -4.362427 / 19 | -4.362426391 / 19 |
| 8 x 32, H=4, 64 | -4.280625 / 11 | -4.280624660 / 11 |
| 1 x 64, H=4, 128 | -4.054842 / 19 | -4.054840817 / 19 |
| 6 x 64, H=4, 128 | -2.923415 / 31 | -2.923416534 / 31 |

A real bug was found here: `gemv_row` bounded the escape cursor by `r15`,
which holds H in these kernels, so with `nesc > H` the remaining escapes were
silently dropped. The bound is now `nesc` (fixed in `xeno_attn.s` too).
### Stacking N blocks

`xeno_tblock.s` loops the block over its own output (weight-tied stack) with a
KV cache per block, and the C reference mirrors it. Verified with argmax and
sum/min/max matching the C reference:

| T x d, H, dff, NB | asm sum | C sum |
|---|---|---|
| 4x32, H2, 64, 2 | -4.280019 | -4.280017796 |
| 4x32, H2, 64, 3 | -4.185791 | -4.185791972 |
| 6x64, H4, 128, 2 | -1.572225 | -1.572223107 |
| 8x32, H4, 64, 4 | -3.586504 | -3.586503801 |

Two real bugs were found here: the stream offset in the bundle header (a sixth
u64 was added) and the loop order (token-major, block-minor, which is the real
pipeline order; the reference was corrected to match).
### End-to-end generation

After the last block, `xeno_tblock.s` runs softmax over the hidden state, samples
a token with xorshift32 + inverse CDF (the same PRNG as `xeno_layer.s`), records
it, and embeds it (`xbuf = E[token]`) for the next step, so the token loop is a
real autoregressive generation. The emitted sequence matches the C reference:

| T x d, H, dff, NB | asm tokens | C tokens |
|---|---|---|
| 8x32, H2, 64, 1 | 17 3 10 14 13 6 18 25 | same |
| 8x32, H2, 64, 2 | 17 3 10 14 13 6 18 25 | same |
| 8x32, H4, 64, 3 | 17 3 10 14 13 6 18 25 | same |
| 6x64, H4, 128, 2 | 35 7 15 38 24 11 | same |

A real bug was found here: the embedding-pointer arithmetic clobbered `rax`,
which still held the LUT pointer, crashing before the first decode.
### Per-layer weights

Each block now has its own weight slice and its own LayerNorm parameters
(`bw = b * (4 d^2 + 2 d*dff)` for the stream, `b * 4 d` floats for LN), instead
of a weight-tied stack. Verified against the C reference: at d=64 the generated
sequence changes with NB (35 7 15 38 25 8 for NB=1, 35 7 15 38 24 11 for NB=2,
35 7 15 38 25 9 for NB=3) and the asm matches the C in every case, which shows
the per-block slices are really used.

Two real bugs were found here: the LN-parameter offset computation clobbered
`rax` (the LUT pointer) and the embedding pointer was computed from `b2p`
instead of `lnbase`, shifting E by 3*d floats.
### Byte-level tokenizer / detokenizer

The generation loop is now text-in/text-out at the byte level: the bundle carries
a prompt of P bytes (token id = byte for a 256-token vocabulary), the first P
steps are a prefill (the token is embedded without sampling), and the generated
tokens are emitted as bytes (2 hex digits each).

| T x d, H, dff, NB, P | asm | C reference |
|---|---|---|
| 8x32, H2, 64, 1, 2 | 10030a0e0d06 | 10030a0e0d06 |
| 8x32, H4, 64, 3, 4 | 0f020712 | 0f020712 |
| 6x64, H4, 128, 2, 2 | 22050e21 | 22050e21 |
| 6x256, H8, 512, 2, 3 | 861547 | 871644 |

Honest limit: the last case flips by one token at the first sample (86 vs 87)
because the asm softmax uses the polynomial float exp while the C uses libm's
double exp, and the sampled value sits on a CDF boundary; the sequence then
diverges. The other three cases match exactly.
### The d=256 mismatch was a real bug (fixed)

The per-block LayerNorm pointer used `b * 4 * d * 4`, but the bundle stores four
block-major arrays (`g1[NB*D]`, `b1[NB*D]`, ...), so block b's `g1` is at
`lnbase + b*d*4` and `b1` is one full array (`NB*D` floats) further. Blocks
`b >= 1` therefore read the wrong LN parameters. Dumping the hidden state
(sum/min/max) before sampling from both sides exposed it: at d=32/NB=2 the asm
gave -3.424 against the reference -3.4965, while NB=1 matched exactly.

After the fix every case matches exactly, including the full P sweep at
6x256/NB=2 (P=0..5: 8c18437f712e, 8913517f71, 81124681, 871644, 8b14, 89) and
the earlier 8x32/NB=1,3,4 and 6x64/NB=2 cases. The C reference now also uses
the same polynomial float exp and float sampling as the kernel.