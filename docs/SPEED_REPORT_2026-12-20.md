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

## 3. The XVM window: speed/RAM curve

Experiment `xvm-b243` run 50620803199 (window 8/16/32/64 MiB + paired eager
baseline on the same runner, llama-perplexity, PPL must stay identical).

RESULT: pending - filled from the run log (see `docs/XENO_OS_lazy.md`).

Mechanism: llama touches tensors across layers, so units get evicted and
re-decoded. A larger window keeps more units resident (cost: RAM). If wall time
at 64 MiB is close to eager, the 0.74x is purely a window-size trade and the
readahead below is not needed.

## 4. Levers, ranked

1. Window size - pure measurement (run above). No code.
2. Sequential readahead in `libxenofs.c`: on a fault, decode the next unit too
   when the fault address continues the previous unit (weight scans are mostly
   sequential across a tensor). Decoding is memcpy+decode, so it can piggyback
   on the same fault instead of paying a second SIGSEGV. Only worth it if the
   sweep shows re-decodes dominate at 64 MiB.
3. Unit size: XNF2 (32 KiB) vs XN2G (2 MiB) - bigger units amortize the per-fault
   cost but raise the minimum resident RAM. Measurable with the existing packer
   (`-g` chooses XN2G; the 32 KiB block container is the default).
4. AVX-VNNI for the B243 kernels (`vpdpbusd`): `benchmarks/xeno_int8_gemv.c`
   already unifies `DOT_U8S8` with a VNNI path and an AVX2 fallback that is
   bit-identical (7-bit x keeps maddubs below saturation). Porting that macro to
   the B243 4/8-row kernels is a small, bit-exactness-checkable change, and GitHub
   runners expose AVX-VNNI on some instances - the bench job already reports the
   CPU flags, so the A/B is one run.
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
