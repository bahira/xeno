# Speed report - what is fast, what is not, and what to try next

2026-12-20. Method: only CI-measured numbers with their run IDs; paired A/B on the
same runner wherever a ratio is quoted (runner instances differ up to ~2.7x, so
cross-run ratios are not used). Negatives are kept so nobody re-pays for them.

## 1. Measured inventory (what is fast today)

| Asset | Number | Run |
|---|---|---|
| B243 4-row int8 GEMV (maddubs) | 22.8-31.5k Mw/s | bench.yml |
| B243 8-row int8 GEMV | 43.3-60.4k Mw/s (1.8-1.95x per row doubling, up to 18.45x the f32 dot) | bench.yml |
| B243 in the llama.cpp hook | pp16 0.95x, tg8 1.14x, PPL parity (mean ~+0.2 %) | 50566293203 |
| T3 rANS GEMV (decode+dot fused) | 1.53x over decode-then-dot | earlier |
| TensorFold VNNI int8 GEMV | 2.39x fp32 exact (385 019 -> 160 819 ns) | 50572215410 |
| TensorFold decode, tiny gpt2 | 1.66x (150 -> 250 tok/s) | 50572215410 |
| XVM window, pure mmap load | 34 MiB vs 808 MiB eager at 8 MiB window, sha256 identical | 50573866490 |
| XVM, llama.cpp | PPL exact; 36.5 s vs 27.0 s plain (**0.74x** wall) | 50577059332 |
| XVM, sequential scan (sha256) | no overhead visible (~1.24 s both ways) | 50573866490 |
| SPEAR KV eviction | cos 0.9016/0.9454 at 8x/4x vs H2O 0.7662/0.8259 | 50583249895 |

Reading: the kernels win in isolation, the end-to-end gains are parity, and the
only place where a real factor is left is the I/O path (XVM) and the KV read
volume (eviction).

## 2. Negative controls - do not redo

- AVX-512 zext 64-lane GEMV: 0.44x the AVX2 kernel, bit-identical (50570853616).
- SPEAR softmax in ggml: inert under Flash Attention; with `-fa off`, PPL
  5363.6 -> 5516.7 (-2.9 %) with no speed gain (50576180841). ggml's fast exp wins.
- `silu.fast` slot: top-1 0.612, a semantic inversion - never use it.
- XPv4 as decode attention: 96-100 % chunks opened on real KV, peel inert.
- KV cache LRU online 0.51/0.56; exact tail ring == EMA tail; influence-only
  == SPEAR. The hybrid is the best but only +0.25/+0.13 pt over tail.
- TensorFold llama-swiglu tiny: 1025 -> 763 (loses).

## 3. The XVM window: speed/RAM curve (run 50620803199, paired on one runner)

llama-perplexity under XVM at four window sizes plus the eager baseline:

| window | wall | max RSS (kB) | PPL |
|---|---:|---:|---:|
| 8 MiB | 29.55 s | 1 222 204 | 5162.3181 |
| 16 MiB | 28.83 s | 1 238 472 | 5162.3181 |
| 32 MiB | 28.46 s | 1 270 944 | 5162.3181 |
| 64 MiB | 28.27 s | 1 336 072 | 5162.3181 |
| eager (plain file) | 22.56 s | 1 581 160 | 5162.3181 |

- PPL is identical everywhere: the window size changes nothing about exactness.
- Eight times the window buys **4.3 %** of time (29.55 -> 28.27 s, 1.31x -> 1.25x
  of eager) for +114 MB of RSS. The overhead is therefore **not** re-decoding
  after eviction - it is the per-fault cost itself (SIGSEGV, decode, bookkeeping).
- Consequence: chasing the window is a dead end; the lever is amortizing the
  fault, i.e. readahead (decode the next unit on the same fault when access is
  sequential) or larger units.

Re-run on another runner (50622963612, same layout): 8 MiB 17.14 s, 16 MiB
15.96 s, 32 MiB 15.68 s, 64 MiB 15.66 s, eager 11.86 s - the same shape (the
curve saturates at 32 MiB; the absolute overhead ratio is runner-dependent,
1.32-1.45x vs eager).

Readahead measured (same run): RA=2 units 17.43 s, RA=4 units 20.98 s at an
8 MiB window, against 17.14 s without - **a negative**. Decoding ahead wastes
work on units that are never read and the pinned readahead units crowd the
window, causing more eviction of the units actually in use. Default stays off.

## 4. Levers, ranked

1. Window size - **measured, closed**: 8 -> 64 MiB buys 4.3 % for +114 MB (section
   3). The fault path dominates, not eviction.
2. Sequential readahead in `libxenofs.c` - **implemented and measured, closed as
   a negative**: RA=2 17.43 s and RA=4 20.98 s vs 17.14 s at window 8 MiB
   (50622963612). The env knob `XENO_OS_RA_UNITS` stays, default off.
3. Unit size: XNF2 (32 KiB) vs XN2G (2 MiB) - bigger units amortize the per-fault
   cost but raise the minimum resident RAM. Measurable with the existing packer
   (`-g` chooses XN2G; the 32 KiB block container is the default).
4. AVX-VNNI for the B243 kernels (`vpdpbusd`): implemented (`B243_ACC_ADD` /
   `B243_ACC_HSUM` macros, int32 accumulation - no int16 saturation, no madd
   widening), AVX2 path unchanged and self-test PASS locally, the VNNI build
   skips on CPUs without the flag. The bench job now measures VNNI vs AVX2
   paired on the same runner (`bench.yml` job `avxvnni`); result pending.
5. Attack the Flash-Attention path, not GGML_OP_SOFT_MAX: with FA on by default,
   attention is inside `FLASH_ATTN_EXT`; any hook must target it to be measured.
6. KV eviction is a read-volume lever: it cuts attention reads at fixed output
   fidelity (numbers in section 1); the next step is wiring it into a real
   decode loop rather than the offline harness.
7. Do not wrap an already-compressed container in `.xeno` (double decode: VFS +
   the container's own codec). `.xnt` through XVM works (50590911480) but pays
   two decoders - only useful when the outer VFS is the storage layer.
8. GPU crossover (T4 paper): XENO block linears win at batch >= 16 (4.12x) and
   128 (20.09x) but lose at batch 1 (0.50x), and decode is 0.02-0.08x vs dense
   CUDA - the CPU/GPU split should follow the batch size, not the model.

## 5. Bottom line

The kernels are not the bottleneck anymore: B243 is parity end-to-end, the
softmax line is closed, and the KV policy is at 0.95 cosine at 4x. The speed
left to win sits in (a) the XVM I/O path (window/readahead/unit size - the sweep
decides which), (b) VNNI on the few runners that have it, and (c) avoiding
double decodes when stacking containers.
