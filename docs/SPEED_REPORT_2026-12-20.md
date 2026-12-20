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

## 3b. KV experiments 1, 4, 6 (real Qwen2.5-0.5B q/k, 3 layers)

Harness: `real-kv-validation/bench_speed_experiments.py` (prefix = past half,
future half used for scoring only - strictly causal). The local npz has no v,
so the metric is retained attention mass / top-k recall, not output cosine.

**[1] Shared cross-head pool vs fixed per-head budget** (hybrid score, 128
slots/head). Mean retained mass, per layer:

| layer | fixed hybrid | shared pool | fixed tail | oracle alloc |
|---|---:|---:|---:|---:|
| 0  | 0.3464 | 0.3524 (+0.61 pt) | 0.4507 | 0.5692 |
| 12 | 0.8034 | 0.8088 (+0.54 pt) | 0.8094 | 0.8877 |
| 23 | 0.5274 | 0.5283 (+0.09 pt) | 0.5243 | 0.6292 |

VERDICT: falsified as specified - the gain is at the noise level (+0.1 to +0.6
pt), the worst head gets *worse* on layers 0 and 23, and the spread does not
shrink. The oracle allocation shows +8 to +22 pt of headroom, so the head
heterogeneity is real but a normalized-minimum pool does not capture it.

**[4] Index compression by softmax pooling, exact top-k recall** (g = keys per
block, k = exact top-k opened):

| g | k=32 | k=64 | k=128 |
|---|---:|---:|---:|
| 4 | 0.494 | 0.556 | 0.628 |
| 8 | 0.396 | 0.459 | 0.547 |

Norm-weighted pooling is within 0.002 of plain mean pooling everywhere.
VERDICT: falsified - recall at 4x is 0.63 at k=128 (criterion: >= 0.95). Even
the attention mass on opened blocks is only 0.83 of the exact top-k mass. A
training-free pooling of the index does not work; a learned FP4 pooling has
real work to do, it is not a free lunch.

**[6] Tail warm-up inside an online decode loop with eviction** (KEEP=128/head,
retained mass): spear 0.476 / 0.607 / 0.395, tail 0.431 / 0.558 / 0.402, h2o
0.476 / 0.607 / 0.395 (layers 0 / 12 / 23 - mean spear 0.493, tail 0.462).
VERDICT: falsified (online tail <= online spear on 2 of 3 layers, mean -3 pt).
The offline tail gain does not survive online stitching: the tail mass shifts
to the newest tokens, which recency already keeps. Also notable: online spear
== h2o exactly on all 3 layers - the sink/recent terms are inert online, the
spear edge offline comes from the prefill view, not the decode loop.

## 3c. Unit size and the phase split (run 50624606393, paired on one runner)

**Unit size** - the same GGUF packed as 32 KiB XNF2 blocks vs 2 MiB XN2G
chunks, window 8 MiB: 16.90 s vs 16.94 s wall for identical PPL. No effect:
the unit size is not a lever either (closed).

**Phase split** (`llama-bench -p 16 -n 8 -r 3 -t 2`, tok/s):

| | pp16 | tg8 |
|---|---:|---:|
| XVM, window 8 MiB | 40.69 | 3.22 |
| XVM, window 64 MiB | 43.71 | 3.11 |
| eager (plain file) | 328.85 | 82.91 |

- Prefill is **8.1x** slower under XVM, decode **25.7x** slower. The overhead is
  dominated by decode: prefill amortizes one model sweep over 16 tokens,
  decode pays a fault sweep per token with almost no compute to hide it. The
  perplexity number (1.3x) hid this because it runs one 128-token batch.
- The window does not help decode (8 -> 64 MiB: 3.22 -> 3.11 tok/s, i.e. no
  gain): with a 384 MiB model against an 8-64 MiB window every token re-faults
  nearly everything. The only lever that remains for decode is cutting the
  number of faults per token (a hot-set policy, or accepting the cost).
- Practical consequence for "runs bigger than RAM": it does, bit-exactly, but
  decode throughput under XVM is a crawl - fine for one-shot evaluation, not
  for interactive generation until the fault count per token drops.

**[5] Sensitivity-driven chunk pruning** (`exp5_sensitivity_prune.py`, layer
12, 16 queries, k=32, chunk 16). The identity `dlogZ/ds_t = softmax_t` gives
each chunk a share bound `exp(ub_c - logZ_lb)` with `logZ_lb` from the exact
top-k scores. The *certified* share is vacuous (3.45e+11: the absolute bound
sits far above logZ), so the measured variant normalizes the bounds into a
relative share. The baseline opens 99.4 % of chunks; a relative-share filter
prunes 78 % (eps 1e-3) or 55 % (1e-4) of that set. But measured for top-k
misses: **8.3 missed at 1e-4 and 12.3 at 1e-3** of the 32 top-k tokens (an
earlier note claimed 0 missed by construction - that was wrong, pruning inside
the opened set can drop top-k tokens, and the re-measurement shows it does).
VERDICT: falsified under the hard 0-missed constraint. The top-k tokens live
in low-share chunks, so the relative bound is not a safe filter; a certified
version needs a much sharper `logZ_lb` before this goes anywhere near the C
index. Not integrated.

**[2] XNT-native VFS entry - local pre-check** (`exp2_xnt_units.py`). The
`.xnt` JSON header gives per-tensor `offset`/`stored_len`, so a synthetic shard
(3 bf16 tensors) was written with `XntShardWriter` and checked: the tensor
blobs tile `[body_off, filesize)` exactly (no gap, no overlap, contiguity),
every unit decodes bit-exact, and a one-tensor read touches 16.7 kB where the
whole container is 52 kB (3.1x less decode per access; on a real shard the
ratio is the tensor count). VERDICT: the per-tensor unit model is sound and
needs no re-packing - the remaining work is in `libxenofs.c` (an `.xnt` entry
type that maps unit i to entry i), verified in CI only.

## 3d. Second wave: the seven follow-up ideas (2026-12-20)

Status of each, with the measured number when there is one:

1. **Hot-set LFU eviction in XVM decode** - implemented in `libxenofs.c`
   (`XENO_OS_HOTSET=1`, victim = least-faulted resident instead of the FIFO
   head, default off) and measured (run 50637287835, window 8 MiB, same
   runner): **52.61 s vs 30.53 s for FIFO - a 1.72x regression**, PPL exact.
   Falsified: LFU without aging keeps the prefill-phase hot units forever and
   starves the decode working set (the same failure mode as pinned readahead).
   An aging/decay variant is the only version worth a next run; the knob stays,
   default off.
2. **Async unit decode** - not implemented (a worker thread in the VFS is a
   real rewrite of the fault path, not a tail-of-session change).
3. **Frozen prefill prior in the online KV policy** - measured and
   **falsified**: mean retained mass 0.345 (prior), 0.345 (prior_lite) vs
   0.493 (spear) over 3 layers; it wins only on layer 23 (0.450 vs 0.395).
   The prefill ranking goes stale as soon as decoding starts.
4. **Quantized KV + eviction** - not executed: the local npz has no v and the
   i8 planes are extracted in CI; the capacity argument (4x fewer bytes per
   slot) is arithmetic, not a measurement yet.
5. **Certified logZ lower bound for the sensitivity prune** - not executed:
   the dual lower bound needs the quantized lower bounds exposed in the C
   thermo struct.
6. **Phase-dependent residency in llama.cpp** - overlaps item 1 (hot set is
   the decode phase's policy); the prefill phase already streams once.
7. **B243 weight-patch format** - not executed (a format demo, no measurable
   speed lever behind it yet).

## 3e. Mined from the paper batch (2026-12-20)

Crossing the papers with our measured walls (decode faults, KV online policies,
chunk opening on real attention) gives these transferable items:

1. **Sign-safe outward slack** (Arbitrary-Subset Marginalization paper):
   multiplying a bound by eta > 1 shifts a *negative* bound toward -infinity.
   AUDIT: our C is clean - all six eta uses in `core/xpv4/xeno_xpv4.c` are on
   non-negative magnitudes (`max_abs/127`, `eps_q1`, `sqrt(max_r2)` via
   `nextafterf(..., FLT_MAX)`), so eta always relaxes outward.
2. **Aging instead of frequency or hard windows** (from the MPPI advantage
   embedding: an exponential coordinate replaces a fixed window). Measured on
   the online KV loop, `bench_speed_experiments.py` policies `decay*` (gamma on
   the accumulated attention): **the first online KV policy that wins** -
   retained mass vs spear (0.4761 / 0.6070 / 0.3950): gamma 0.85 -> 0.6207 /
   0.8157 / 0.4166 (mean 0.618 vs 0.493, +12.5 pt), gamma 0.90 -> 0.6086 /
   0.8133 / 0.4133, gamma 0.95 -> 0.5801 / 0.7973 / 0.4016, gamma 0.98 ->
   0.4891 / 0.7112 / 0.3731 (loses). Heavier aging keeps winning down to 0.85 -
   only gamma 0.85-0.98 tested, no v locally (mass metric): to confirm at
   4x/8x budgets with the output cosine before any hook. It mirrors the
   hot-set LFU lesson: aging is what LFU lacked.
3. **Cutoff from the error budget** (DP-Oracle: `cut(eps,delta) = eps/2 +
   ln(N/delta)` instead of a fixed 28): proposed - sweep delta_cut on real KV
   and measure opened % vs the actual logZ error against FP64. The
   privacy-pruning impossibility (100 % opens at strong guarantees) explains
   our 96-100 % open rate as a mass constraint, not a tuning failure.
4. **Cheap first-pass bound tier** (100M bitbucket: bitmask intersection and
   weighted Hamming bounds on 8-byte signatures): proposed - a signature bound
   in front of the ball bound, measurable as how many chunks it prunes that
   the ball bound opens.
5. **Certified denominator lower bound for ratio criteria** (acoustic surgery:
   `LB(Q) = max(0, |<Q,mu>| - ||Q|| R)`): proposed for ratio-based eviction
   (mass per byte) - the allocation in exp 1 is a fractional problem and the
   oracle headroom (+8 to +22 pt) is exactly where a Dinkelbach allocation
   could go.

Follow-ups measured or blocked after this batch:

- **Per-head KV allocation by effective count** (the R(D) lesson: int8 spends
  512 bits where 344.8 suffice): measured and **falsified** - allocating the
  same total budget proportionally to `exp(H(prefill mass))` gives -6.5 / -1.8
  / -6.5 pt vs uniform (layers 0/12/23). Flat heads get large budgets but
  their future mass does not follow prefill flatness. Only the oracle
  allocator (+10 to +22 pt) knows where the mass will go.
- **Non-temporal stores in the fault path** (XENOTRUEPAPER: vmovntdq 1.72x DRAM
  by skipping RFO): BLOCKED as a one-liner - our handler writes the decoded
  unit with `pwrite` (a kernel-side copy), and vmovntdq applies only to stores
  we execute ourselves. Prerequisite: a mapped-memcpy write path.
- **Histogram softmax** (GIGA-1B: <=256 weighted terms instead of 16k exp):
  BLOCKED in the kernel - the B243 dot returns logits; the exp loop lives in
  the softmax caller (the llama.cpp hook), so the change is in the hook, not
  in the measured kernels.
- **lnZ from the XPv4 binding**: an API change in `core/xpv4` (CI-verified),
  not a drop-in - it unblocks causality and the certified sensitivity bound.
- **Sorted exact early-break** (transfer tensor): needs a per-query stored and
  sorted ub array (a buffer plus a sort pass); exactness-preserving but not a
  two-line change.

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
   widening), AVX2 path unchanged and self-test PASS. Paired A/B (run
   50626382087, both builds without `-march=native`): dotq8 +3.7 %, gemv2q8
   +2.5 %, gemv4q8 +1.3 %, gemv8q8 +0.6 % - **positive but marginal, no hook
   wiring**: the 8-row kernel that matters is bandwidth-bound, so VNNI does
   not move pp16/tg8. The path stays (correct, bit-identical, CPU-guarded).
   Lesson from the first run: the "AVX2 baseline" had inherited VNNI from
   `-march=native` (VNNI vs VNNI) and the VNNI binary's crash was hidden by
   `tee` - a green job is not a measurement.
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

**[H] Hoelder bound on real KV** (`holder_real_kv.py`, 32 queries, k=32,
chunk=16): opened chunks - box 87.50 / 99.18 / 96.47 %, Hoelder 100 / 100 /
100 %, min(box, Hoelder) identical to box on all 3 layers, top-k missed 0 for
all. Falsified: on real post-RoPE KV the signless Hoelder bound never prunes
anything the box bound does not (the paper's own sqrt(D) overestimate limit).
The Codex 96.9 % figure was a pure analytical RoPE stream, not real KV.

**[THP] Huge pages on the XVM window** (`XENO_OS_THP=1`, MADV_HUGEPAGE on the
window mapping; run 50648110634, xvm-b243): wall 17.17 s vs 17.02 s baseline at
window 8 MiB, RSS 1377264 vs 1377164 kB, PPL identical (5162.3180). Falsified as
configured: no wall-time drop. Caveat, not a rescue: the mmap address is not
2 MiB-aligned and shmem THP depends on the kernel's shmem_enabled policy and
khugepaged collapsing - an aligned mapping is the untested variant.

**[Aging confirmed on output cosine]** bench_spear_kv_fidelity.py with decay policies (run 50655309635, real v, causal): MEAN over 3 layers at keep=128 (8x, 12.5% of the prefix): spear 0.8033, decay85 0.8444 (+0.0412), decay90 0.8467, tail 0.8487, h2o 0.7812, oracle 0.8630; at keep=256 (4x, 25% of the prefix): spear 0.8753, decay85 0.9090 (+0.0337), decay90 0.9153, tail 0.9261, oracle 0.9270. Aging beats spear at both budgets on real output cosine, tail still ahead, oracle above all.

**[Aging ported into the C KV cache - validated online incremental]** xeno_kvcache DECAY=5 (A_dec=gamma*(A_dec+w) per query, raw 4.5*S+A_dec, gamma XENO_KV_DECAY_GAMMA default 0.85, commit ca8bf7f; run 50670274451 xpv4-real-peel, real v, online incremental attention->append, MEAN cos over 672 queries): keep=128 spear 0.8884 decay 0.8978 (+0.0094) tail 0.8991 hyb 0.9016; keep=256 spear 0.9321 decay 0.9485 (+0.0164, best) tail 0.9441 hyb 0.9454. Gate PASS both budgets (decay85-spear > -0.02). Aging beats spear online at both budgets; tail still +0.0013 ahead at 8x, decay ahead at 4x. Port mirrors Python exp_online decay formula (+=p then *=gamma same step); self-attention of the incoming token divergence noted (Python sees it at its step, C appends after attention).

**[NT stores on the XVM decode path - FALSIFIED]** XENO_OS_NT=1 (item 5): decoded units written through a MAP_SHARED memfd mapping with _mm256_stream_si256 + sfence replacing pwrite64 (commit 163210f). Run 50671184271 xvm-b243 window sweep paired same runner (this instance slower overall: FIFO window8 24.66 s): NT 26.06 s = +5.7% vs FIFO 24.66, +5.4% vs aging-LFU 24.71 same run; drift band THP/unit 24.51/24.57. PPL 5162.3181 bit-identical, sha gates green - correct but slower: the streaming stores bypass the cache that the fault re-read path wants, or the shared mapping faults dominate. Knob stays default off; negative recorded, not wired.

**[Combined tail+aging cell - REJECTED]** bench_spear_kv_fidelity.py with d85+tail and d90+tail (run 50657105574, real v, causal, same harness as above): MEAN over 3 layers at keep=128 (8x, 12.5% of prefix): d85+tail 0.8468 (-0.0019 vs tail 0.8487), d90+tail 0.8471 (-0.0016), decay85 0.8444; at keep=256 (4x, 25% of prefix): d85+tail 0.9231 (-0.0030 vs tail 0.9261), d90+tail 0.9239 (-0.0023), decay85 0.9090. The combination does not beat tail alone at either budget: criterion failed, llama.cpp KV hook not written. Also corrects the previous entry's labels: keep=128 is 8x (12.5% of prefix), keep=256 is 4x (25%).

**[Aging gamma sweep on output cosine - no new winner]** bench_spear_kv_fidelity.py with GAMMAS 0.75/0.80/0.85/0.88/0.90/0.92/0.95 plus mix85_95 (run 50659440916, real v, causal, same harness as above; raw log docs/goal/M4-kv-aging-sweep-run-50659440916.txt): MEAN over 3 layers at keep=128 (8x): spear 0.8033, decay75 0.8332, decay80 0.8375, decay85 0.8444, decay88 0.8454, decay90 0.8467 (best aging), decay92 0.8464, decay95 0.8435, mix85_95 0.8428, tail 0.8487, oracle 0.8630; at keep=256 (4x): spear 0.8753, decay75 0.9038, decay80 0.9061, decay85 0.9090, decay88 0.9132, decay90 0.9153, decay92 0.9164, decay95 0.9197 (best aging), mix85_95 0.9152, tail 0.9261, oracle 0.9270. Verdict: no aging config beats tail alone at either budget (-0.0020 / -0.0064); the best gamma shifts with budget (0.90 at 8x, 0.95 at 4x) so decay90 is not robust; two-scale is dominated by the best single gamma; tail+aging stays rejected (d85+tail 0.8468/0.9231, d90+tail 0.8471/0.9239). The online-mass gamma 0.85 vs offline output-cosine gamma 0.90-0.95 divergence stands - tail remains the offline winner, hook NOT WIRED.
