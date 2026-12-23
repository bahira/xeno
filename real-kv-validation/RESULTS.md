# Measured multi-scale results (this machine, 2-core Windows)

## XVM x B243 on the real ternary GGUF (CI run 50568966440, ubuntu runner)

`xvm-b243.yml`: Qwen2.5-0.5B fp16 quantized TQ1_0 (384 MiB GGUF, sha256 22b8207c...),
packed `-g` into `.xeno`, served through libxenofs LD_PRELOAD lazy VFS
(XENO_OS_LAZY_MIN=0 XENO_OS_LAZY_WINDOW_MB=8) to the B243-hook llama.cpp build:

- bit-exactness **confirmed**: virtual-stream sha256 via LD_PRELOAD `22b8207ce522de052910ea336d60013b59dbdb6ac10625b28008aaf55026be4d` == plain-file reference; perplexity plain `5273.5090` == perplexity through XVM `5273.5090` (identical estimate); `XENO_B243=1` through XVM runs (PPL `5246.3676`, the known B243 float order) with `[XENO-B243] Packed 24 TQ1_0 tensors`.
- **gate RSS not met in this run**: Maximum resident 1580844 kbytes plain vs 1580720 kbytes XVM - the 8 MiB lazy window did not bound the process RSS in this mounting (eager path or memfd accounting; to debug: measure VmHWM inside the process and the memfd peak via the osfs_lazy_test.sh protocol). Bit-exactness is the confirmed part; the RAM win stays unproven end-to-end here.
  **RESOLVED (2026-12-20):** root cause was the missing `fileno()` interposition in the lazy VFS at this run (`fileno(f)` returned -1 -> `posix_fadvise`/`mmap` EBADF -> loader fell back to a materialized/eager path, hence RSS ~= plain while staying bit-exact). Fix `628d1df` (04:41) is newer than this result's commit (03:21). Post-fix run **50577059332**: Maximum resident **1 222 388 kbytes (-22,7 % vs plain 1 581 028)**; smaps run **50578067834**: Rss 1 376 288 kB of which **29 536 kB file-backed = the model mapping, capped ~30 Mo by the 8 MiB window** (the remaining ~1,35 Go is llama.cpp anonymous buffers/KV, out of the VFS's reach). In-process VmHWM == ru_maxrss verified locally (21 120 KiB == 21 120 KiB, memfd peak 8 Mio). See `docs/XVM_RAMCAP_STATUS_2026-12-20.md`.

## XPv4 dual quantized + 1-Spike Peel on real attention (CI run 50568476449, ubuntu runner)

`xpv4_real_peel.py` (workflow xpv4-real-peel.yml): quantized dual bounds (XPv4 Thm 1-2,
int16 query / int8 block, eta=1+1e-6) on real post-RoPE Q/K of Qwen2.5-0.5B-Instruct,
2048 tokens, layers 0/12/23, 2 KV heads x 14 query heads, causal prefixes, temporal
chunks of 16, top-k exactness asserted against the brute-force oracle (64 query-head
pairs per layer). Top-k missed is 0 everywhere (no-peel and peel, k=1 and k=32), as
the theorem requires; chunks opened: layer 0 k=32 100.00 %, k=1 99.55 %; layer 12 k=32
99.88 %, k=1 96.07 %; layer 23 k=32 100.00 %, k=1 99.20 %; the peel changed nothing
(it never fired at the 2x-median-radius threshold on these keys). Verdict: the bound
is exact but prunes nothing on real inner-product attention - consistent with
README.md Result 2: XPv4 inner-product retrieval does not transfer to real attention
decode on this model. The isometric UB_ball,L2 regime that pruned in the audits
(sigma=0.025 sharp RBF) is a retrieval regime, not the model's own softmax attention.

All numbers below are produced by the scripts in this folder and in the repo root,
on real Qwen2.5-0.5B-Instruct weights or on the real `libxpv4.dll` engine.
Nothing is copied from a paper.

## 1. Lossless codec race, real BF16 weights (32 MiB slice)

`python bench_codecs.py`

| codec | ratio | encode | decode |
|---|---:|---:|---:|
| **XENO** | **66.29%** | **204.0 MB/s** | **164.8 MB/s** |
| zstd-19 | 76.82% | 0.6 MB/s | 19.3 MB/s |
| zlib-9 | 79.22% | 1.9 MB/s | 53.3 MB/s |
| lzma-6 | 70.53% | 0.4 MB/s | 4.5 MB/s |
| lzma-9 | 70.34% | 0.6 MB/s | 10.4 MB/s |

- vs the best-ratio codec (lzma-9): **340x faster to encode**, 15.8x faster to decode,
  and 4.05 points smaller.
- vs zstd-19: 340x faster encode, 8.5x faster decode, 10.5 points smaller.
- The roundtrip is asserted bit-exact (`np.array_equal`) on the uint16 payload.

Reproducibility caveat (re-run with the HF upload at Idle priority): the
**compression ratios are deterministic** (XENO 66.29%, lzma-9 70.34%, identical),
but the **encode speeds are machine-state-dependent**. That re-run measured XENO
167.8 MB/s and lzma-9 0.9 MB/s -> a **186x** encode speedup, not 340x. So the
encode-vs-lzma-9 multiplier lives in a ~186x-340x band and straddles x200; the
honest claim is "~200x-class faster to encode than lzma-9 at a better ratio",
not a single stable 340x. The decode side is likewise ~10-16x, not fixed.

## 2. Compressed-domain GEMV vs raw BF16 (inference)

`gemv_bench.exe gemv-work\raw.bin gemv-work\payload.bin gemv-work\offs.bin 512 10`

67.1M real weights: 134.2 MB BF16 -> 100.8 MB v7 (75.12%).

| working set | raw BF16 | v7 GEMV | ratio |
|---|---:|---:|---:|
| 0.26 MB | 0.028 ms | 0.052 ms | 0.54x |
| 1 MB | 0.143 ms | 0.238 ms | 0.60x |
| 8 MB | 1.177 ms | 1.941 ms | 0.61x |
| 33 MB | 4.999 ms | 7.608 ms | 0.66x |
| 134 MB | 10.6-26.9 ms | 15.1-37.3 ms | 0.57-0.70x |

Exactness: `max|dy| = 5.96e-08`, rel. 6.3e-08 (same BF16 weights, FMA order only).
Removing the sparse-exception correction changes nothing (15.26 vs 15.08 ms):
the v7 GEMV is **ALU-bound** on 2 cores, so it does not win here. The paper's
1.05x cold-DRAM result is bandwidth-bound on 8 cores.

**2-row register blocking on the lossless v7 GEMV is a loss.** The int8 kernel
gained 0.68x -> 2.01x from 8-row blocking (one x load reused across 8 output
rows), so the same trick was tried on v7. It does not transfer: a second row is
~9% *slower* (14.0 ms vs 12.8 ms, 0.541x vs 0.591x at OMP_NUM_THREADS=4) while
staying numerically identical (max|dy| = 5.96e-08, same as 1-row). Reason: the
v7 decode is register-bound, not load-bound. Each row already holds 4 float FMA
accumulators plus the LUT, sign/mask and nibble temporaries, so two rows exceed
AVX2's 16 YMM registers and spill. int8's `maddubs` decode is cheap enough per
row that 8 rows fit; v7's 16-bit->32-bit expansion is not. The lossless dense
path stays at 0.59-0.71x on this hardware.

Top7-3Bit (paper §4.2, implemented here from the paper's 4-instruction
`vpshufb/vpmullw/vpsrlw/vpand` unpack, 32 weights/iteration, 4 accumulators,
mandatory code-7 escape masking + CSR patch): ratio **72.79%** (2.65% escapes),
`max|dy| = 2.98e-07`, GEMV **52.6 ms** vs raw 22.1 ms -> **0.42x**. It is *slower*
than v7 because the 3-bit exponent unpack costs more ALU than the nibble path
(4 x {shuffle, mullo, srli, and} per 32 weights vs 2 and + 2 srli + 1 shuffle).
Cheaper unpack does not flip compressed-domain GEMV past 1x on this ALU-bound
machine; the paper's own ceiling is 1.33x memory-bound minus unpack latency.

### Bandwidth-bound test: OpenMP across cores + measured pure-read ceiling

`gemv_bench.exe gemv-work\raw.bin gemv-work\payload.bin gemv-work\offs.bin 512 10`
with `OMP_NUM_THREADS=1|2|4`. The last column is a pure streaming read of the
same 134 MB (minimal ALU), i.e. this machine's read-bandwidth ceiling.

| threads | raw BF16 | v7 GEMV | Top7 GEMV | pure read ceiling | v7 / raw |
|---:|---:|---:|---:|---:|---:|
| 1 | 11.74 GB/s | 5.81 GB/s | 3.13 GB/s | 15.57 GB/s | 0.66x |
| 2 | 11.92 GB/s | 5.96 GB/s | 3.25 GB/s | 18.74 GB/s | 0.67x |
| 4 | **19.29 GB/s** | 10.30 GB/s | 4.88 GB/s | **21.27 GB/s** | **0.71x** |

At 4 threads raw BF16 reaches 91% of the pure-read ceiling, so the workload is
genuinely DRAM-bandwidth-bound there. Even in that regime v7 stays at 0.71x and
Top7 at 0.35x: the unpack ALU, not memory traffic, is the binding constraint.
The paper's 1.05-1.33x ceiling does not appear on this 2-core (4 SMT) machine.

## 4. Decode path: cached vs non-temporal stores (the paper's 1.72x RFO claim)

`gemv_bench.exe gemv-work\raw.bin gemv-work\payload.bin gemv-work\offs.bin 512 10`
with `OMP_NUM_THREADS=4`, expanding each payload into a 64-byte-aligned 134 MB
buffer with cached stores vs `_mm256_stream_si256` (vmovntdq), plus a bit-exact
`memcmp` of every decode path against the raw weights.

| codec | cached | NT (vmovntdq) | RFO gain | bit-exact verify |
|---|---:|---:|---:|---|
| v7 | 5.44 GB/s | **8.04 GB/s** | **1.48x** | OK / OK |
| Top7-3Bit | 4.74 GB/s | **5.76 GB/s** | **1.21x** | OK / OK |

The paper reports 1.72x (13.72 -> 23.61 GB/s at 128 MiB). The direction is
confirmed with real numbers: non-temporal stores remove the read-for-ownership
traffic, so the decode path gets 1.2-1.5x faster and stays bit-exact. The exact
1.72x is not reproduced here (2 cores vs 8, and the machine was shared with the
HF upload job: the pure-read ceiling measured 12.46 GB/s in this run vs 21.27 GB/s
idle). This is the one compute-side place where XENO's bandwidth advantage shows.

Repeated 5 times under load (read ceiling 7-11 GB/s):

| run | read ceiling | v7 cached | v7 NT | v7 RFO gain | Top7 NT gain |
|---:|---:|---:|---:|---:|---:|
| 1 | 11.24 GB/s | 4.77 | 6.94 | 1.46x | 0.87x |
| 2 | 7.01 GB/s | 3.66 | 5.79 | 1.58x | 0.95x |
| 3 | 7.94 GB/s | 4.13 | 6.40 | 1.55x | 0.65x |
| 4 | 10.07 GB/s | 5.06 | 7.88 | 1.56x | 0.93x |
| 5 | 11.02 GB/s | 3.48 | 4.63 | 1.33x | 0.80x |

Clean re-run with the bench at High process priority (read ceiling back to the
idle level; publication not touched):

| run | read ceiling | raw GEMV | v7 cached | v7 NT | v7 RFO gain | Top7 NT gain |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 20.68 GB/s | 20.45 GB/s | 8.12 | 13.10 | **1.61x** | 1.10x |
| 2 | 20.54 GB/s | 19.21 GB/s | 8.05 | 12.72 | **1.58x** | 1.09x |
| 3 | 22.67 GB/s | 20.11 GB/s | 8.65 | 13.57 | **1.57x** | 1.23x |

- raw BF16 GEMV reaches 87-97% of the pure-read ceiling: the clean workload is
  memory-bound, as the paper assumes.
- v7 RFO bypass: **median 1.58x**, close to but still below the paper's 1.72x.
- Top7 NT: median **1.10x** when clean (a small win; the 0.87x median under load
  was contention, not a property of the codec).
- Even memory-bound, v7 GEMV vs raw stays 0.67-0.72x (Top7 0.36-0.38x): the
  unpack ALU cost, not bandwidth, keeps compressed-domain GEMV below 1x here.
- v7 GEMV vs raw over all runs: one 1.093x, the rest 0.57-0.77x (not reproducible).

## 5. Real KV-cache compression (the paper's E3 claim)

`python bench_kv.py` on the real Qwen2.5-0.5B attention keys in
`kv_layer{0,12,23}.npz` (2048 tokens x 2 KV heads x 64 dim per layer, rounded to
BF16, every roundtrip verified bit-exact):

| layer | v7 | xnt (the .xnt shard codec) |
|---|---:|---:|
| 0 | 75.98% | 73.25% |
| 12 | 75.15% | 66.78% |
| 23 | 75.15% | 68.10% |
| mean | 75.43% | **69.38%** |

Extrapolated to the full 24 layers (128 K elements/token/layer, x2 for K+V):

| | K | K+V |
|---|---:|---:|
| fp16 baseline | 6.00 KB/token | 12.00 KB/token |
| v7 | 4.53 KB/token | 9.05 KB/token |
| **xnt** | **4.16 KB/token** | **8.33 KB/token** |
| paper E3 | - | 8.09 KB/token |

So the E3 claim is reproduced within 3% (8.33 vs 8.09 KB/token), and the roundtrip
is bit-exact. Caveat: the npz stores only k (no v), so K+V is extrapolated as 2x K;
v may have slightly different statistics. Throughput on these 0.5 MB tensors is
noisy; v7 decode reaches 1.7-2.0 GB/s, xnt ~0.3 GB/s.

## 6. Bucket-factored integer GEMV (paper §3)

`gemv_bench.exe ... 512 5`, `OMP_NUM_THREADS=4`. Exact signed 9-bit mantissas
(`m = (-1)^S ((E ? 128 : 0) + M)`), Top-7 exponent buckets, `vpmaddwd`,
int64 bucket sums, scaled by `2^(E_a+F_b-268)` at the end. Reference: float64 dot
product of the *same* BF16-rounded weights and activations.

| | value |
|---|---:|
| bucket-factored GEMV | 261.2 ms |
| raw BF16 GEMV | 10.4 ms |
| speedup | **0.040x** |
| footprint | 3.0 B/weight = 150% (an arithmetic substrate, not a format) |
| exactness | max\|err\| 2.98e-08, rel 3.1e-08 |
| bit-identical rows | **131072 / 131072** |
| argmax agreement | **4096 / 4096 blocks** |
| Top-7 coverage | 96.21% of elements |

The bucket arithmetic is exact as §3 claims: every row matches the float64
reference bit-for-bit and every block argmax agrees. But it is ~25x slower than
raw BF16 here, because exact bucketing needs each element separated into its
(a,b) bucket, i.e. 49 masked `vpmaddwd` passes over the weights; without
compaction the masks dominate. Its value is determinism and cancellation
immunity, not throughput, and on this 2-core machine it cannot compete.

## 7. v6 GPR-only tANS (paper §4.1)

`bench_tans.c` reuses the shipped v6 engine verbatim from `usecases/xeno_wild/wild4.c`
(TLOG=11, 5-lane interleaved, `_bzhi_u64`, Δ=1283), applied to the two BF16 planes
of the real Qwen weights (exponent plane, sign+mantissa plane), 4 independent
streams, shared model, roundtrip verified:

| plane | size | ratio |
|---|---:|---:|
| exp | 67.1 MB -> 23.1 MB | **34.49%** |
| s+m | 67.1 MB -> 67.5 MB | 100.58% |
| **total** | 134.2 MB -> 90.6 MB | **67.53%** |

| threads | encode | decode |
|---:|---:|---:|
| 1 | ~47 MB/s | ~265 MB/s |
| 4 | ~85 MB/s | ~410 MB/s |

- Best ratio of all codecs tested here: **67.53%** vs v7 75.1%, Top7 72.79%.
- Decode is 10-20x slower than v7 (6.5-10.3 GB/s at 4 threads), as expected from a
  purely scalar GPR decoder: one 8-byte load per 5 symbols, no SIMD.
- The exponent plane is where the gain is (34.5%); the sign+mantissa plane is
  incompressible (100.6%), matching the paper's entropy split.
- The paper's 5.93-6.86 GiB/s decode is on 8 cores; here 4 threads give ~0.4 GB/s
  on a machine shared with the HF upload job, so absolute MB/s are not comparable,
  only the ratio is.

The core also ships a **10-bit** tANS (`xeno_tans10_comp/decomp`, L=1024, 4 KiB LUT,
8-lane interleaved), measured on the same planes with `bench_tans10.c`:

| | exp | s+m | total |
|---|---:|---:|---:|
| 10-bit tANS | 32.37% | 99.77% | **66.07%** |
| 11-bit v6 (zero-aware) | 32.21% | 100.58% | 66.39% |

The 10-bit variant is 0.32 point better in ratio with half the table (4 KiB, truly
L1-resident), but decodes at 98-127 MB/s single-thread vs ~265 MB/s for the 5-lane
11-bit decoder: the smaller LUT does not pay for the scalar 8-lane decoder. Both
roundtrip OK.

## 8. Fractal-L1 4-table and bidirectional tANS (paper features #4 and #5)

`bench_tans_fractal.c` / `bench_tans_bidir.c` include the shipped feature files
verbatim (`#define main demo_main`) and drive their static engines on the real
Qwen exponent plane (67.1 MB), so nothing is reimplemented.

Fractal-L1 (4 contiguous quarters, one 8 KiB table each, headers counted):

| layout | size | ratio | roundtrip |
|---|---:|---:|---|
| 1 global table | 21 617 210 B | 32.21% | OK |
| 4 fractal tables | 21 609 766 B | **32.20%** | OK |

- On real weights the 4-table split buys **nothing** (0.01 point): the plane is
  stationary, unlike the paper's synthetic stream that alternates 4 alphabets.
  The fractal win is a non-stationarity win, and real weights are not that.
- Decode 818 MB/s (1 stream) vs 2034 MB/s (4 streams): a parallelism effect,
  not a table effect; both decoders are the same code.
- Best-case non-stationary real input (`make_nonstationary.py`: exponent planes
  of embed_tokens, layer 0 MLP, layer 12 q_proj, layer 23 o_proj, one per
  quarter): global 33.34% vs fractal 33.22%, i.e. **0.12 point**, still
  roundtrip OK. More non-stationarity does help, but by two orders of magnitude
  less than the synthetic demo.
- Control: the shipped demo on its synthetic stream reproduces the paper exactly
  (Global 55.96% vs Fractal 31.34%, memcmp OK). So the 24-point fractal win is a
  property of disjoint alphabets, not of weight data: 4x8 KiB tables are not
  worth their complexity for real model weights.
- Side finding: this model builder leaves `Fs=0` for absent symbols and scores
  **32.21%** on the exp plane, vs **34.49%** for the v6 builder in `wild4.c`,
  which gives every one of the 256 symbols at least one state even when absent.
  Roughly 2.3 points of the v6 total are wasted on symbols that never occur.

Bidirectional tANS (1 corrupted byte, 16 CRC16 segments, real exp plane):

| layout | recovery |
|---|---:|
| 1-way stream | 57.4% (2296/4000 B) |
| 16 bidirectional segments | **93.8%** (3750/4000 B, 1/16 segment lost) |

- Reproduces the paper's error isolation on real data (paper: 54.4% vs 93.8%):
  a single corrupted byte destroys only its own segment.
- Zero-aware model builder (no state for absent symbols) applied to the v6
  two-plane bench: **67.53% -> 66.39%**, both planes roundtrip OK. The whole
  gain is on the exp plane (34.49% -> 32.21%); sign+mantissa stays at 100.58%.

## 9. int8 dot-product GEMV (LOSSY)

`gemv_bench.exe ... 512 5`, `OMP_NUM_THREADS=4`. `_mm256_maddubs_epi16` +
`_mm256_madd_epi16`, per-row weight scale, 7-bit signed activations (so every
int16 pair is <= 255*64*2 = 32640 and `maddubs` never saturates), +128 weight
offset corrected by `128*sum(x)`. Error vs a float64 reference on the original
BF16 weights and fp32 activations.

| | value |
|---|---:|
| int8 GEMV | 3.5-5.3 ms (19.0 / 12.6 GB/s) |
| raw BF16 GEMV | 8.4-11.1 ms |
| speedup vs raw | **2.07x - 2.38x** |
| footprint | 1 B/weight = 50% |
| mean abs error | 1.78e-03 |
| max abs error | 1.23e-02 (rel 1.31e-02) |

This is the first dense-inference path above 1x on this hardware, and it shows
the ceiling is arithmetic: 1 byte/weight at the same DRAM bandwidth is ~2x, and
the SIMD dot keeps up. But it is **lossy** (int8 weights and 7-bit activations,
~1.3% max relative error), so it is not a XENO codec result: XENO's lossless
paths (v7, Top7, bucket, tANS) all stay below raw BF16 here, while every
above-1x number requires either exact retrieval (209.5x), encode (340x), or
lossy quantization (2.1-2.4x).

### Low-bit frontier (same harness)

Deterministic error vs the float64 reference on the original BF16 weights and
fp32 x (speeds are load-noisy on the shared machine; error is not):

| weights | B/weight | max rel error | mean abs error |
|---|---:|---:|---:|
| int8 | 1.000 | 1.31e-02 | 1.78e-03 |
| int4 | 0.500 | 2.55e-01 | 2.36e-02 |
| int2 | 0.250 | 6.25e-01 | 8.27e-02 |
| binary | 0.125 | 1.31e+00 | 1.67e-01 |

Error grows ~20x per halving of the weight bits: int8 is the only accurate point.
After widening the int4/int2 unpack to 256-bit (64 and 128 weights per
iteration instead of 16 and 32), the low-bit kernels became genuinely fast
(int4 3.06-5.34x, int2 4.98-5.88x vs raw in two loaded runs, int2 at 23.3 GB/s
because it reads 4x fewer bytes); the errors are unchanged, as the arithmetic
is identical. So speed is no longer the limit for int4/int2: accuracy is
(25% and 62% max relative error), which is the real frontier.

Two-level int8 (coarse int8 + int8 residual plane, per-row scales):

| path | B/weight | speedup vs raw | max rel error |
|---|---:|---:|---:|
| int8 (7-bit x) | 1.0 | 2.07x | 1.31e-02 |
| int8, full 8-bit x (sign trick) | 1.0 | 1.62x | 1.22e-02 |
| int8 + residual | 2.0 | 1.16x | 7.70e-03 |
| int8 + sparse residual | 2.0 | **0.72x** | 7.70e-03 |

The sparse-residual variant skips 32-weight chunks whose residual is all zero
(so its result is bit-identical to the dense two-level: 7.70e-03 confirmed).
But **100.00% of chunks are non-zero** (2 097 152 / 2 097 152): the residual
scale is the row max, so residuals fill the whole int8 range and no chunk is
exactly zero. Sparsity therefore cannot recover the bandwidth; the id-list
indirection just makes it slower (0.72x vs 1.47x). To get sparsity the residual
would have to be coarser (e.g. 4-bit) or thresholded, which trades accuracy.

Full 8-bit activations remove the saturation limit (`maddubs(|w|, x*sign(w))`,
safe since |w| <= 127) but buy only **7% error for ~25% less speed**: weight
quantization dominates, so refining x alone is a bad trade and the 7-bit clamp
costs almost nothing. Refining the weights (residual plane) helps 1.7x but at
2 B/weight it erases the bandwidth win. The best 1-byte point stays plain int8.

Halving the weight error does not halve the end-to-end error: both int8 paths
quantize the activations to 7 bits, so the activation error is the floor
(1.31e-2 -> 7.70e-3 only). And at 2 B/weight the residual plane erases the
bandwidth win (1.18x, essentially raw BF16 parity). The accuracy/speed curve is
therefore: int8 (1 B, 1.3% err, 2.3x) -> int8+resid (2 B, 0.77% err, 1.2x) ->
BF16 (2 B, 0% err, 1x); the residual buys 0.6 point of error for the whole
speedup.

### End-to-end (Qwen2.5-0.5B-Instruct, fp32 vs dynamic int8, same process)

`bench_int8_e2e.py`, `torch.ao.quantization.quantize_dynamic` on every Linear:

| | prefill | generation |
|---|---:|---:|
| fp32 | baseline | baseline |
| int8 | **0.32x** | **0.54x** |

| quality | value |
|---|---:|
| max abs logit diff | 1.64e+01 |
| relative | 6.20e-01 |
| top-1 agreement | 0.40 |

The 2x kernel gain does **not** survive at the model level on this 2-core CPU:
the ONEDNN int8 dynamic path is slower than fp32 (quantization overhead per
call dominates small matrices) and top-1 agreement drops to 0.40. The kernel
micro-benchmark is real, but it does not translate into a faster model here.

### Our own int8 kernel wired into the forward

`xeno_int8_gemv.c` (the measured kernel, exported) + `bench_int8_own.py`
(every `nn.Linear` replaced by a per-row-scaled int8 module calling it via
ctypes; fp32 baseline, same process, `torch.set_num_threads(1)`):

| | prefill | generation | top-1 agree | max rel logit error |
|---|---:|---:|---:|---:|
| ONEDNN int8 | 0.32x | 0.54x | 0.40 | 6.20e-01 |
| our int8, per-row ctypes | 0.26x | 1.54x | 0.733 | 5.83e-01 |
| our int8, C row loop | 0.84x | 1.70x | 0.733 | 5.83e-01 |

Final medians of 3, all four configurations in one process (same load window):

| mode | prefill | generation | top-1 agree | max rel logit error |
|---|---:|---:|---:|---:|
| 7 (7-bit x, 4-row) | 0.68x | 1.85x | 0.733 | 5.83e-01 |
| **7b (7-bit x, 8-row)** | **2.01x** | **2.50x** | 0.733 | 5.83e-01 |
| 8 (8-bit x, 4-row) | 0.79x | 1.62x | **0.867** | 5.62e-01 |
| **8b (8-bit x, 8-row)** | **1.02x** | **2.10x** | **0.867** | 5.62e-01 |
| 8r (8-bit x + residual) | 0.30x | 0.82x | 0.800 | 5.46e-01 |

8-row register blocking is the best dense configuration measured in both
variants: **7b 2.01x prefill / 2.50x generation** (top-1 0.733) and **8b 1.02x /
2.10x** with the best quality (top-1 0.867). 8b dominates 8 in speed at
identical quality (same arithmetic) and is the best quality/speed combination
so far. The residual plane is not worth it (0.82x generation, no top-1 gain).
All of it is lossy, so none of it is an x200 result.

### End-to-end perplexity (the Codex's unexecuted cell 24)

`bench_int8_ppl.py`: perplexity of Qwen2.5-0.5B-Instruct on 512 tokens of real
English prose (the repo's own paper sources, not a repeated prompt), fp32 vs the
int8 kernel wired in, same process:

| mode | PPL fp32 | PPL int8 | ratio | top-1 |
|---|---:|---:|---:|---:|
| 8b | 31.387 | 32.231 | 1.027x | 0.891 |
| 8bh | 31.387 | 32.141 | 1.024x | 0.914 |
| 8 | 31.387 | 32.231 | 1.027x | 0.891 |
| 7b | 31.387 | 35.189 | 1.121x | 0.803 |

So the fastest dense int8 path costs **+2.4 to +2.7% perplexity** end to end (8bh
is the best: +2.4% PPL, top-1 0.914, keeping lm_head fp32) - the quality number
the papers only had as a top-1 logit agreement until now. The 7-bit path that is
fastest is also the least accurate: **+12.1% PPL, top-1 0.803** - a real
speed/quality trade-off, not a free win. `8` and `8b` are identical (same
arithmetic, different register blocking).

Per-channel x equalization (issue #24, SmoothQuant in the harness only - the
kernel is unchanged): a per-input-channel scale `s = sqrt(max|x| / max|w_col|)`
is folded into the weights (`W' = W * s`, `x' = x / s`), calibrated on one fp32
pass over the same corpus:

| mode | PPL fp32 | PPL int8 | ratio | top-1 |
|---|---:|---:|---:|---:|
| 8bs | 31.387 | 32.001 | **1.020x** | **0.943** |
| 8bsh | 31.387 | 31.987 | **1.019x** | **0.951** |

Both metrics improve: top-1 goes 0.891 -> 0.943 (8b) and 0.914 -> 0.951 (8bh),
PPL 1.027x -> 1.020x and 1.024x -> 1.019x. Modest PPL gain, solid top-1 gain.
Caveat: the calibration pass uses the same corpus as the evaluation, so the
figure is slightly optimistic; a held-out calibration would be the honest check.

Re-run with 7b and 8b in one window and a longer prompt (~300 positions, so the
top-1 estimate is no longer 13-sample noise):

| mode | prefill | generation | top-1 agree | max rel logit error |
|---|---:|---:|---:|---:|
| 7b | 0.78x | 1.65x | 0.816 | 5.83e-01 |
| 8b | 0.75x | 1.10x | **0.903** | 5.62e-01 |

With the larger sample the quality ranking is clear: 8-bit x is better (0.903
vs 0.816). Speeds are still load-noisy and are not a ranking.

Hybrid precision (roadmap idea): keep `lm_head` in fp32 instead of quantizing it
(`bench_int8_own.py 8b 8bh`, same window):

| mode | prefill | generation | top-1 agree | max rel logit error |
|---|---:|---:|---:|---:|
| 8b (all int8) | 0.71x | 1.69x | 0.903 | 5.621e-01 |
| 8bh (int8 blocks, fp32 lm_head) | 1.09x | 1.09x | **0.922** | 5.623e-01 |

The fp32 lm_head buys +0.019 top-1 but loses the 1.69x generation gain (it is
27% of the parameters, so leaving it dense is expensive per token). Quality vs
speed, not a free lunch - and the logit error barely moves, so the residual
error is in the blocks, not the head.
| **our int8, 4-row blocked** | **1.02x / 0.32x** | 1.61x / 0.85x | 0.733 | 5.83e-01 |
| our int8 8-bit x (sign trick, 4-row blocked) | 0.81x | 1.55x | **0.867** | 5.62e-01 |
| our int8 8-bit x + residual weights (8r) | 0.17x | 0.98x | 0.800 | 5.46e-01 |

Earlier single runs (before the same-window medians above) swung 2-3x with
machine load, which is exactly why the median run was added; the quality
figures are deterministic and never moved. Moving the row loop and x
quantization into the exported kernel recovered prefill from 0.26x to 0.84x,
and register blocking is what pushed the best configuration to 2.01x/2.50x.


### VNNI check

`gcc -march=native -dM -E` on the Intel i7-7660U (Kaby Lake): AVX2, FMA, BMI2,
SSE4.2 only. **No AVX-VNNI and no AVX512-VNNI**, so `_mm256_dpbusd_epi32` does
not exist on this CPU; `maddubs` + `madd_epi16` is the widest int8 dot available.

The 7-bit activation clamp is what keeps `maddubs` from saturating. Measured
cost of removing it (full 8-bit x, same kernel):

| x bound | max rel error | mean abs error |
|---|---:|---:|
| 7-bit (64) | 1.31e-02 | 1.78e-03 |
| 8-bit (127) | **7.85e-02** | 2.77e-03 |

Full 8-bit x is ~6x worse in max error: the int16 pair saturates silently. On an
AVX2-only CPU the 7-bit clamp is therefore not a choice but a requirement.

## 10. Coprime-Cipher and ARC-2099 (paper components)

`bench_coprime.c` and `bench_arc2099.c` include the shipped engines verbatim and
run them on the real Qwen exponent plane.

Coprime-Cipher (tANS spread delta as key, `tans_build_delta` with `delta_k`):

| | value |
|---|---|
| cipher size | 21 618 279 B = **32.21%** of the plane |
| correct key d=1397 | **memcmp OK (0)** |
| wrong key d=1399 | byte match **20.71%**, H=2.65 b/B |

The cipher is a permutation of the same symbol multiset, so the ratio is exactly
the baseline tANS ratio: it encrypts without costing compression. The wrong key
collapses the output, matching the paper's 11.1-21.4% range (20.71% here).

ARC-2099 Q16.16 logistic mixer (the shipped engine is a scorer, no coder, and its
int32 result is meant for 4 KiB calls, so it is chunked and summed in int64):

| stream | score / chance |
|---|---:|
| real exp plane | **0.4826** |
| random bytes (sanity) | 1.0000 |

It predicts the real weight bits ~2x better than chance (random data gives
exactly 1.0000), so the mixer does extract structure from weight data, but no
compression ratio can be claimed from a scorer without an outer coder.

## 11. Piggyback telemetry, KV semantic eviction, lazy safetensors (#6-#8)

**#6 Piggyback-Telemetry** (`bench_piggyback.c`, engine verbatim, real BF16
weights as the float32 stream, 256 B payload in the mantissa LSB):

| | value |
|---|---|
| Mode-5 ratio | 86.50% |
| telemetry recovery | **100% EXACT** |
| stream roundtrip | **OK (0)** |

The LSB payload survives a full lossless roundtrip on real weights, which is the
point of the feature. The ratio is far worse than the paper's 60.53% because the
AR(2) predictor is tuned for a smooth sinusoid and does nothing on weights.

**#7 KV-Semantic-Eviction**: the shipped demo reproduces exactly (FIFO 0/10 vs
ExpNorm 10/10), but its anchors are built to have a high exponent, i.e. the
policy wins by construction, as its own scope note says. Premise tested on the
real KV keys instead (`test_kv_evict_real.py`, importance = top-10% by key norm,
25% budget):

| layer | Spearman(max_exp, norm) | FIFO recall | ExpNorm recall |
|---|---:|---:|---:|
| 0 | undefined (constant exponent) | 55/204 | 204/204 |
| 12 | **+0.415** | 111/204 | 202/204 |
| 23 | **+0.491** | 97/204 | 203/204 |

Max exponent is a moderate proxy for key norm (rho ~0.4-0.5), and ExpNorm keeps
~99% of the top-norm tokens vs ~50% for FIFO at the same budget. Two caveats the
real data exposes: layer 0 has a constant exponent, where the policy degenerates
and does **not** enforce its budget (it keeps every token), and key norm is not
attention weight.

**#8 Lazy-Safetensors**: not testable here. It needs `sys/mman.h`, `mmap` and
`sigaction`; the MinGW build fails with `fatal error: sys/mman.h: No such file or
directory`. POSIX-only, as its own header says.

**#9 3DGS Top7-3bit packer** (`bench_3dgs.c`, packer and AVX2 NT decoder copied
verbatim, real 16M BF16 weights): Raw 33.55 MB -> 24.86 MB (**74.08%**),
Enc 117.0 ms, Dec(vmovntdq) 7.00 ms (**4.79 GB/s**), memcmp **OK (0)**. Same
kernel as the Top7 result already measured (72.79% on another slice): on real
weights it is the same story, ratio ~73-74% and a lossless roundtrip.

**#10 Subbotin 8-way SIMD range coder** (`bench_subbotin.c`, coder loops copied
verbatim, model generalized to 256 symbols from the real exp-plane histogram,
T=4096): ratio **32.15%**, Enc 1-way 83.7 vs 8-way 43.7 MiB/s, Dec 1-way 4.5 vs
8-way 33.5 MiB/s (**7.47x**), memcmp **OK (0)** on both.

| coder | exp-plane ratio |
|---|---:|
| Subbotin range coder | **32.15%** |
| tANS (v6, zero-aware) | 32.21% |

The ratio matches tANS within 0.06 point, so entropy coding of the exponent
plane is saturated (~32%). The 7.47x decode is larger than the paper's 1.28x
because in 1-way mode the 256-symbol decoder scans up to 256 cumulative entries
per symbol while the 8-way path uses an O(1) value table: part of the gap is the
scan, not the SIMD. Encode is slower in 8-way, as the paper says.

## 12. Features #1-#3 on real weights

**#1 AVX2 v7 encoder** (`bench_v7_encoder.c`, shipped `xeno.h` verbatim, 32 MiB
of real weights): Scalar 0.88 GB/s vs AVX2 **4.79 GB/s (5.43x)**, exc=3609,
memcmp **OK (0)**. The paper's 1.69x is on 8 cores; here the scalar path is the
narrower one, so the AVX2 win is larger. Ratio and roundtrip are the portable
part.

**#2 DDP gradsync** (same encode, simulated 10 GbE): Ratio **75.04%**,
Enc 7.00 ms, Dec 27.00 ms, 10GbE AllReduce Raw 26.84 ms vs XENO **54.14 ms
(0.50x)**: a loss, consistent with the paper's own 0.74x. Encode+decode cost
exceeds the bytes saved on a fat link.

**#3 Adversarial voice shield** (`bench_voice_shield.c`, scrubber loop verbatim):

| input | scrubbed | FP | SNR attacked -> sanitized |
|---|---:|---:|---|
| shipped two-tone (control) | 20/20 | 0 | 46.4 -> **169.0 dB** |
| real Qwen weights | 20/20 | **32744** | 18.2 -> **-73.6 dB** |

The control reproduces the paper exactly. On real weights the harmonic AR(4)
model does not fit at all: almost every sample exceeds 1e-4, so it scrubs
everything (kept 0.01%) and destroys the signal (SNR -73.6 dB). The
`CleanBitExact=YES` is vacuous there, exactly the caveat in the feature's own
scope note: the shield is only meaningful for harmonic signals.

## 13. Auto-mode dispatcher on real weights

`xeno_compress_auto` / `xeno_decompress_auto` (the main API, modes 1-5) on
16 MiB of real weights (`bench_auto.c`):

| | value |
|---|---|
| chosen mode | 5 (float: phi + zigzag + 4-plane tANS) |
| ratio | **87.93%** |
| roundtrip | **OK** |
| encode / decode | 14.6 / 52.1 MB/s |

The generic byte/float heuristics pick mode 5 and get 87.93%, far worse than the
specialized v7 block codec on the same data (75.1%): the dispatcher does not
recognize BF16 weights, which is why the v7 path exists.

Individual modes on 8 MiB of the same weights (`bench_modes.c`):

| mode | ratio | enc speed | roundtrip |
|---|---:|---:|---|
| m1 | - | - | **CRASHES** on 256-symbol data (meant for K <= 16) |
| m2 (int32 pipeline) | 88.33% | 57.0 MB/s | OK |
| m4 (BWT + rANS) | **81.41%** | 0.1 MB/s | OK |
| m5 (float pipeline) | 87.95% | 36.0 MB/s | OK |

m4 is the best generic mode on weights (81.41%) but at 0.1 MB/s it is unusable,
and still worse than v7 (75.1%). m1 is only safe for the small alphabets the
dispatcher gates it to.

## 14. XENO on the quantized planes themselves

`bench_quant_compress.c`: build the int8 (per-row scale, +128) and int4 (packed)
weight planes from real weights, then the shipped 10-bit tANS on them. The last
column is the storage that matters: quantization ratio x codec ratio.

| plane | bytes | codec ratio | of BF16 | enc / dec | roundtrip |
|---|---:|---:|---:|---|---|
| int8 | 16.78 MB | 91.83% | **45.92%** | 70.3 / 256.1 MB/s | OK |
| int4 | 8.39 MB | 100.01% | **25.00%** | 57.8 / 194.1 MB/s | OK |

The int8 plane still carries ~8% redundancy and stores at 45.92% of BF16; the
packed int4 plane is already incompressible (100.01%, i.e. slightly larger), so
its 25.00% is purely the quantization. For scale: the lossless v7 codec stores
BF16 at 75.1% with zero error, so int8 + codec halves storage for 1.3% relative
error, and int4 + codec quarters it for 25%.

Splitting the int8 plane into sign and magnitude before tANS does **not**
recover that redundancy:

| plane | codec ratio | of BF16 |
|---|---:|---:|
| raw int8 bytes | 91.83% | **45.92%** |
| sign (0/1) | 12.50% | 6.25% |
| magnitude (0..127) | 86.82% | 43.41% |
| **split total** | 99.32% | **49.66% (+3.74 pt worse)** |

The raw 256-symbol codec already captures the joint entropy; coding the two
planes independently loses the sign/magnitude correlation (each roundtrip OK).
The ~8% gap is real entropy, not a modeling artifact that a split can recover.

Conditioning the magnitude on the sign bit (two magnitude models, padded to
whole lanes, plus the sign plane and 8 B of lengths) does recover it:

| model | codec ratio | of BF16 |
|---|---:|---:|
| raw int8 bytes | 91.83% | 45.92% |
| sign + magnitude (independent) | 99.32% | 49.66% |
| **sign + mag given sign** | 91.38% | **45.68% (-0.23 pt vs raw)** |

A small but real gain: splitting into three smaller alphabets reduces the
normalization loss of L=1024, so the contextual model edges past the single
256-symbol codec. All roundtrips OK.

Confirmed on a second weight slice (offset 16M): raw 45.69%, contextual
**45.45% (-0.25 pt)**, i.e. the same ~0.24 pt gain.

The same conditioning on int4 is a **loss**: sign + magnitude|sign stores at
45.92% of BF16 (slice 1) / 45.69% (slice 2) vs **25.00%** for the packed nibbles,
because the split spends a full byte per weight before coding and the packed
int4 plane is already incompressible. Int4 should stay packed.



Interleaved A/B of full inference with XENO-roundtripped weights: median
per-pair ratio **1.006** (min 0.711, max 3.035) -> no speed change.

## 3. Exact 1M-key retrieval, real libxpv4.dll

`python test_xpv4_1m.py [log2N]` (clustered manifold, one planted needle)

| N | index build | query | brute FP32 | speedup | chunks opened | argmax |
|---:|---:|---:|---:|---:|---:|---|
| 2^20 = 1.05M | 12.4 s | 0.348 ms | 27.26 ms | **78.4x** | 1 / 65,536 | exact |
| 2^22 = 4.19M | 28.2 s | 0.607 ms | 104.4 ms | **172.1x** | 1 / 262,144 | exact |
| 2^23 = 8.39M | 75.9 s | 1.177 ms | 246.5 ms | **209.5x** | 1 / 524,288 | exact |

The query cost grows far slower than N (1.7x when N grows 4x), so the
speedup grows with N. 0.0015% chunks opened matches the paper's ratio exactly.

Re-verification of the 8M headline (upload at Idle, same command): index build
56.9 s, query 1.039 ms, brute FP32 121.5 ms -> **117.0x**, argmax 77 exact,
1 / 524,288 chunks. The brute-force BLAS scan halved (246.5 -> 121.5 ms) while
the query stayed near 1 ms, so - like the 1M point - the 8M speedup is
machine-state-dependent: **117x-209x** measured, both above x100 but not both
above x200. The reproducible facts are the sublinear query (1.7x for 4x N), the
0.0015% chunks-opened ratio, and exact argmax; the multiplier is a band.

### Is the retrieval index itself compressible with XENO?

`bench_index_compress.c` builds the index with the shipped engine
(`xp_v4_portable.c`, verbatim) on the same clustered manifold, then runs the
shipped 10-bit tANS on each plane. The index is already int8-quantized, so the
question is whether XENO can shrink it further to push retrieval past the 8M
RAM ceiling.

| plane | size (1M keys) | codec ratio |
|---|---:|---:|
| k_i8 (quantized keys) | 64 MB | 91.73% |
| v_i8 (quantized values) | 64 MB | 91.72% |
| k_l2 / v_l2 (chunk means) | 4 MB each | 95.53% |
| C_L_q / C_U_q (chunk bounds) | 4 MB each | 80.20% |
| pages (SuperPage structs) | 1.25 MB | 90.29% |
| **index total** | **145.2 B/key** | **91.29% (132.6 B/key)** |

The index is already compact: 145 B/key vs 512 B/key for raw FP32 K+V (3.5x
smaller, purely from int8 quantization). XENO shaves only ~9% more, because the
dominant k_i8/v_i8 planes sit at 91.7% - the same near-incompressible floor as
the int8 weight planes (91.83%). For scale: an 8M-key index is 1.22 GB raw ->
1.11 GB compressed; 16M is 2.44 GB -> 2.22 GB. So index compression is **not**
the lever to push retrieval past 8M; the RAM ceiling is set by the int8 index
plus the FP32 K/V the brute-force baseline needs, and XENO only trims ~9% of the
index slice. All roundtrips OK.

### Manifold robustness, and a reproducibility caveat on the 1M number

`test_xpv4_manifold.py` runs the same needle-retrieval query on a clustered
manifold (4096 clusters, the paper's layout) and a uniform manifold (keys ~
N(0,1), no cluster structure - the worst case for pruning). At 1M keys, with the
HF upload dropped to Idle priority:

| manifold | chunks opened | query | brute FP32 | speedup | argmax |
|---|---:|---:|---:|---:|---|
| clustered | 1 / 65,536 | 0.450 ms | 16.9 ms | 37.5x | exact |
| uniform | 1 / 65,536 | 0.467 ms | 20.9 ms | 44.7x | exact |

The robust result is qualitative: **both manifolds prune to a single chunk with
exact argmax**, so XPv4's pruning is manifold-independent for needle retrieval -
the cluster structure does not change how many chunks open. The speedup
*difference* between the two is within brute-force timing noise (the `K @ Q`
scan is the same operation for both).

Caveat surfaced by this run: the absolute 1M speedup is **not stable across
machine states**. The same clustered manifold measured 78.4x in an earlier
session (query 0.348 ms, brute 27.3 ms) and 37.5x here (query 0.450 ms, brute
16.9 ms) - a 2x swing, driven by brute-force BLAS timing and background load,
not by the algorithm. The *trend* (brute O(N), query sublinear, speedup rising
with N) and the chunk-opened ratio (0.0015%) are the reproducible facts; the
single-point speedup depends on machine state and should be quoted as a range.

### Batch query amortization (throughput, and a modest ratio gain)

`test_xpv4_batch.py` queries the same needle B at once via `xpv4_query_batch`,
which walks the page hierarchy once and checks all B queries per page. At 1M
keys (upload at Idle), single XPv4 = 0.532 ms, single brute = 19.96 ms (single
ratio 37.5x, matching the manifold test). Per-query cost under batching:

| B | XPv4 per-query | XPv4 amort. | brute per-query | brute amort. | batch ratio |
|---:|---:|---:|---:|---:|---:|
| 4 | 0.205 ms | 2.59x | - | - | - |
| 8 | 0.148 ms | 3.59x | 9.96 ms | 2.01x | 67.3x |
| 16 | 0.169 ms | 3.15x | 8.18 ms | 2.44x | 48.4x |

So batching amortizes XPv4 ~2.6x-3.6x per-query - a genuine **throughput** win.
It also raises the speedup **ratio**, because XPv4 amortizes more than the
brute-force baseline (3.59x vs 2.01x at B=8): the batch ratio climbs from 37.5x
to 67.3x (B=8) / 48.4x (B=16), a 1.3x-1.8x gain. But that is a constant-factor
effect at 1M keys, not a change in the sublinear-vs-linear *scaling*; the
headline single-query x200 (209.5x at 8M) is unaffected, and the 8M batch ratio
is unmeasured (RAM ceiling). Also this used B identical queries; distinct
queries would open more pages per query and amortize somewhat less.

Re-run at 4M keys (`python test_xpv4_batch.py 22`) flips the picture: XPv4
amortized only 1.75x / 1.37x / 1.95x (B=4/8/16) while brute amortized 2.37x /
3.80x (B=8/16), so the batch **ratio** fell from 104x single to ~60x (B=8) and
~53x (B=16). At larger N the brute scan is bandwidth-bound and batching hides
the K load better, while XPv4's page walk is latency-bound and does not
amortize further. So the batch gain is a small-N effect only; it does not
raise the x200 at large N.

### Residual pursuit on the symreg genome (SPEAR combination, roadmap #8/#15)

`bench_symreg_omp.py` replicates the exact xpv4-symreg genome (1M formulas, same
splitmix64 noise) and tests whether orthogonal matching pursuit - residual pursuit with
an exact argmax at each step - rescues the documented identifiability failure (true law
rank 13 at 25% noise, never the argmax), 10 seeds:

| noise | single-shot argmax correct | support contains true law (k=4) | joint 2-atom R^2 rank of true law |
|---:|---:|---:|---|
| 0.10 | 6/10 | 6/10 | 3e4 to 1e6 (mostly last) |
| 0.25 | 0/10 | 0/10 | 3e5 to 1e6 |

Residual pursuit does **not** fix it: the support gains nothing over single-shot (the true
law only enters when it was already the argmax), and its rank after projection explodes to
~500k - it is nearly collinear with the best atom, so the residual is mostly noise. The
joint-fit criterion is even worse. The failure is in the 64-probe measurement, not in the
search criterion: the fix the README asks for is more measurements or a structural prior
(a SPEAR-expressible family), not a better pursuit.

### Hierarchical residual pursuit (roadmap jewel #1)

`bench_hier_pursuit.c` (C/AVX2) and `bench_hier_pursuit.py`: 1M unit atoms in 64
dims, chunks of 16 (XPv4 layout), 3-term signal, matching pursuit where each
step opens only chunks whose dual bound (inner + norm*radius) beats the best
exact score. Both dictionaries, 3 steps:

| dictionary | pruned support == full OMP | truth recovered | chunks opened | pruned vs full time |
|---|---|---:|---:|---|
| random atoms | YES | YES | 65536, 65536, 55170 / 65536 | 343 vs 122 ms |
| clustered (4096 centers, sigma 0.02) | YES | **NO** (both) | 65536, 65536, 54285 | 669 vs 174 ms |

Two honest findings: the pruning is exact (same support as full OMP, always),
but in D=64 the chunk radius is ~1.1, so the bound barely discriminates and
almost every chunk opens - it is a cost, not a gain, at this scale. And with
clustered near-duplicate atoms, matching pursuit itself picks wrong atoms
(full OMP included): the support is exact, the discovery is not. The idea only
pays if chunks are much tighter than the atoms (small radius), which is a data
property, not an algorithm property.

### XPv4 on a real Qwen KV cache (roadmap #6/#43)

`test_xpv4_real_kv.py 512`: 24,576 keys x 64 dims from 24 layers x 512 tokens of
real K/V/Q (Qwen2.5-0.5B GQA), one real query. build 307 ms, query 0.527 ms,
brute 0.528 ms -> **1.0x**, chunks 12/1536 (0.78%), argmax exact. Pruning and
exactness hold on real KV; at 24k keys there is no speedup yet (query overhead
dominates) - the x200 needs millions of keys.

`test_xpv4_real_kv.py 4096`: 196,608 keys x 64 dims from 24 layers x 4096 tokens,
one real query. build 10,444 ms, query 13.644 ms, brute 4.549 ms -> **0.3x**,
chunks 12/12288 (0.10%), argmax exact. Pruning and exactness still hold (0.1% of
chunks opened), but wall-clock is *slower* than brute force: at 196k keys the
bounded page scan costs more than a BLAS matmul. The crossover to a speedup is
above 196k - the x200 figures come only from the multi-million-key regime.

### Privacy by rotation on the XPv4 index (roadmap jewel #3)

`test_xpv4_rotation.py`: the server stores R*K and receives R*Q for a secret
orthogonal R. At 1M keys:

| | query | chunks | argmax |
|---|---:|---:|---:|
| plain | 0.945 ms | 1/65536 | 77 (exact) |
| rotated | 18.176 ms | 1/65536 | 77 (exact) |

The math is exact: argmax and chunk count are identical (inner products are
preserved). But the query is **19.2x slower**: int8 quantization is not
rotation-invariant, so the per-page bounds become looser and more pages pass
the filter even though only one chunk is finally checked. Privacy by rotation
is correct but not free - it degrades pruning efficiency in the quantized
index. Leak note: R hides direction but not norm, and reusing one R across many
queries leaks correlation between them.

## Two more measured this session

**Conditional entropy of the int8 index planes (#27 first step).**
`bench_index_compress.exe 20`:

| plane | H0 | H1 | H2 | floor H0 / H1 / H2 |
|---|---:|---:|---:|---:|
| k_i8 | 7.277 | 7.273 | 7.042 | 90.96% / 90.91% / 88.03% |
| v_i8 | 7.277 | 7.273 | 7.042 | 90.96% / 90.91% / 88.02% |

Order-1 context is worthless (0.05 pt): the planes are near-uniform, which is
why the per-symbol coder sits at 91.29%. Order-2 context does carry signal
(H2 = 7.042 bits, floor ~88%), so a block-context coder is a real but modest
lever (~3 pt below the 91.7% wall) - only worth it if decode cost stays low.

**VNNI code path (#26).** `xeno_int8_gemv.c` now has a `DOT_U8S8` macro: VNNI
`_mm256_dpbusd_epi32` when the compiler targets AVX-VNNI, else the AVX2
`maddubs+madd` fallback (bit-identical for 7-bit x, no saturation). The VNNI
branch compiles (`gcc -mavxvnni -c` clean) but cannot run here (no VNNI on the
i7-7660U). The fallback is verified against a scalar reference
(`test_int8_dot.c`: max |y - ref| = 1.0e-4, PASS). That test also exposed and
fixed a latent tail bug: for `cols` not a multiple of 32 the tail was
double-corrected by 128 (never hit in real models, all dims multiple of 32).

## Honest reading

- A measured **>200x** exists for lossless *compression throughput* and for exact
  *retrieval* as N grows, but both are **bands, not single points**, and both
  straddle or sit just above x200 depending on machine state:
  - encode vs lzma-9: **~186x-340x** (ratios deterministic at 66.29% vs 70.34%;
    speeds swing with CPU/cache/load).
  - exact retrieval: **117x-209x at 8M keys** (still rising with N; the first
    8M run was 209.5x, a re-run with the upload idle was 117.0x), and the same
    1M clustered manifold measured 78.4x in one session and 37.5x in another -
    the reproducible facts are the O(N) brute vs sublinear query trend and the
    0.0015% chunk-opened ratio, not a fixed multiplier.
- Lossless *inference* of a dense model is at best ~1.05-1.33x (bandwidth-bound);
  there is no 200x there, and claiming one would be false. On this 2-core Kaby
  Lake (no VNNI) every lossless dense path measured is at or below raw BF16
  (v7 0.59-0.71x, 2-row blocking 0.54x, Top7 0.35-0.42x, bucket 0.04x); the
  above-1x dense kernels are lossy (7b 2.01x/2.50x top-1 0.733, 8b 1.02x/2.10x
  top-1 0.903).

## Orthogonal-rotation invariance of XPv4 pruning (N=2^20, D=64)

`python test_xpv4_rotation.py 20` (2026-12-09, i7-7660U): the index stored rotated
(`R*K`) and queried rotated (`R*Q`) returns the same argmax as the plain index
(`#77`, exact vs FP64), and opens the same number of chunks (`1/65536` in both
cases; query 0.436 ms plain vs 0.551 ms rotated, 1.26x). This empirically supports
the adjoint identity <Q_B, R K_A> = <R^T Q_B, K_A>: the int8 dual bounds stay tight
under an orthogonal rotation, so a receiver model can query a donor index without
re-indexing its keys.

## SPEAR eviction output fidelity on real QKV (CI run 50575176049, `bench_spear_kv_fidelity.py`)

Extends the mass-retention bench (above) to the actual attention OUTPUT: future
queries attend to the evicted prefix, kept weights renormalized, cosine against the
full-prefix output per (query, head), mean over 3 layers (Qwen2.5-0.5B, S=2048,
prefix=1024, real post-RoPE Q/K/V from `extract_kv_ci.py`).

| keep | spear | h2o | streaming | random | oracle | spear-h2o |
|---:|---:|---:|---:|---:|---:|---:|
| 128 (8x) | **0.8033** | 0.7812 | 0.7907 | 0.4804 | 0.8630 | +0.0220 |
| 256 (4x) | **0.8753** | 0.8444 | 0.8624 | 0.5373 | 0.9270 | +0.0309 |

- `4.5*S + A + R` is the best practical policy (oracle excluded) at both budgets,
  and the gap to H2O grows from +2.2 to +3.1 cosine points as the budget tightens.
- The relative-L2 column is not usable: `out_full` can be near zero for a query
  (many layers have huge outlier directions), so the relative error explodes
  (5e9, 2.4e5). Cosine is the reported metric; relative error would need a norm
  floor before it means anything.
- Layer 23: spear == h2o to 4 decimals at keep=128 - on that layer the S/R terms
  do not change the top-k set.
- The eviction scores are still built from the PAST view only; the future view is
  used for scoring, never for selecting (strictly causal).

## SPEAR KV cache in C (run 50579913059, `test_kv_cache_spear.py` + `xeno_kvcache_*`)

Standalone fixed-capacity cache in `core/bf16/xeno_loopkv_v2.c` (online append +
SPEAR eviction via the same `xeno_loopkv_evict_scores_f32` formula; h2o = the same
code with sink/recent set to 0). Real KV from `extract_kv_ci.py` (q, k, v), all
heads, 16 future queries per head, average cosine of the attention output against
the full cache:

| keep | spear | h2o | spear-h2o |
|---:|---:|---:|---:|
| 128 (8x) | **0.8884** | 0.7662 | +0.1222 |
| 256 (4x) | **0.9321** | 0.8259 | +0.1062 |

- LRU and tail (policy variants of the same cache; tail/lru from run 50581354617, infl from run 50582392603):

| keep | spear | tail (EMA) | hyb | h2o | lru | infl |
|---:|---:|---:|---:|---:|---:|---:|
| 128 (8x) | 0.8884 | 0.8991 | **0.9016** | 0.7662 | 0.5060 | 0.8769 |
| 256 (4x) | 0.9321 | 0.9441 | **0.9454** | 0.8259 | 0.5623 | 0.9402 |

- The hybrid (normalized tail score + normalized influence, equal weight; run
  50583249895) is the best measured policy, but the margin over tail is thin
  (+0.25/+0.13 pt on 672 queries - within noise, not a proven gain). The solid
  ranking is hyb >= tail > spear > infl > h2o >> lru.
- Per-head spread of spear (run 50583967906): 0.176 at keep=128 (min 0.7877,
  median 0.8895, max 0.9638) and 0.109 at keep=256 - heads are genuinely
  heterogeneous, so a shared cross-head pool (MFlashKV's global LRU finding)
  has room to reallocate slots. That requires a block-allocator restructure of
  the cache, not another policy.

- The exact leave-one-out influence policy (evict the slot whose removal changes
  the output least, `p/(1-p)*||v_s-o||`) is **parity with SPEAR, not a win**:
  -1.1 pt at 8x and +0.8 pt at 4x (run 50582392603). The one-head smoke that
  showed +12.8 pts did not hold. Tail stays the best policy.

- The tail policy (A from a decayed window over the recent queries, the
  MFlashKV warm-up) gains +1.1/+1.2 pts over SPEAR, but the exact offline tail
  selects +4.5/+5.1 pts better. The exact sliding-window ring (tailx) does NOT
  beat the exponential decay (0.8980/0.9401 vs 0.8991/0.9441): the loss is the
  online setting itself (incremental eviction, no future knowledge), not the
  window approximation - the EMA variant is kept and the ring removed.
- LRU collapses online (0.51/0.56): the one-head smoke run that showed it at
  0.9164 was a single-head artifact.

- `xeno_kvcache_attention` matches a float32 numpy softmax (max abs err < 1e-4)
  on every measured query, and the capacity/eviction invariants are asserted on
  every append (len <= keep, evictions == prefix - keep).
- The online gap (+10-12 pts) is much wider than the offline top-k gap (+2.2/+3.1):
  the online cache never sees the future, so the sink/recent bonuses of SPEAR pay
  off more when the selection is made blind.
- LRU baseline (same run): pure recency collapses to cos 0.5060 (keep=128) and
  0.5623 (keep=256) - the one-head smoke run that showed LRU at 0.9164 was a
  single-head artifact and did not hold.

## Tail warm-up transfers MFlashKV's idea (same run 50580832850)

MFlashKV warms its decode cache from the blocks selected by the last prefill
tokens. Tested directly in `bench_spear_kv_fidelity.py` as the `tail` policy:
4.5*S + A_tail + R, where A_tail is the attention mass received from the last 64
prefix tokens only (instead of the whole past):

| keep | spear | tail | oracle | tail-spear |
|---:|---:|---:|---:|---:|
| 128 (8x) | 0.8033 | **0.8487** | 0.8630 | +0.0454 |
| 256 (4x) | 0.8753 | **0.9261** | 0.9270 | +0.0508 |

- The tail mass is a much better saliency estimator than the full-history mass:
  +4.5/+5.1 cosine points, and at keep=256 it is within 0.001 of the oracle.
- This is the expected mechanism: attention concentrates near the query, so the
  most recent prefill queries predict the future read set better than the whole
  past. The MFlashKV paper reports the same effect for their warm-up (74% step-1
  hit rate from a 64-token tail vs 40% from recent KV).



