# XENO SYSTEM — system-level experiments

What can be built and measured on this 2C/4T Windows machine, and what cannot.
Implemented in `usecases/part3/xeno_system.c`; build with the usual part3 flags.

> **TL;DR** · CLI SHA256 round-trips verified. Trained draft: T0 68.8 %, T1 100 %.
> RoPE-KV 73.39 % with 508/512 pages pruned on outlier KV. Windows lazy page store
> tested (2 pages for a 64 KiB zone). ProjFS, GPU kernels and real models are
> blocked and tracked in the v0.5 milestone.

## 0. CLI round-trips (verified)

`bin/xeno.exe c` then `d` on real files, SHA256 before/after:

```
README.md         SHA256 OK   15,371 ->  7,542 B
core/xeno_core.h  SHA256 OK   34,961 -> 10,047 B
bin/xeno.exe      SHA256 OK  177,169 -> 84,414 B
```

The v1 `.xeno` container (`cli/xeno_cli.c`) adds a 32-byte header, an FNV-1a-64
checksum and explicit modes. Verified here, SHA256 before/after on each mode:

| Mode | File | Ratio | Integrity |
|---|---|---:|---|
| `auto` | README.md | 47.21 % | SHA256 OK |
| `auto` | core/xeno_core.h | 28.74 % | SHA256 OK |
| `auto` | bin/xeno.exe | 47.65 % | SHA256 OK |
| `elf` (BCJ + router) | bin/xeno.exe | 48.11 % | SHA256 OK |
| `bf16` (v7 blocks) | 8 MiB synthetic tensor | 75.12 % | SHA256 OK |
| `fp32` (Mode 5) | 4 MiB harmonic wave | 59.19 % | SHA256 OK |

The Unified-4K tile router itself is still not wired into this CLI (issue #12);
the BF16 mode uses the v7 block codec directly.

## A. Draft acceptance with trained weights

A softmax classifier (`D=16`, `V=32`) is trained with SGD on 32 synthetic
prototypes, then its weights are quantized to BF16 and split into the 12-bit
TriStream planes (T0 = sign + exponent MSBs, T1 = exponent LSB + mantissa MSBs,
T2 = mantissa LSBs).

```
train_acc=97.7%  peak_p=0.938
top-1 agreement vs exact: T0=68.8%  T1=100.0%  T2=100.0%
```

Reading: with genuinely peaked logits, T0 alone keeps ~69 % of the exact
argmax, and T0+T1 is exact on this task. That is the acceptance a speculative
decoder would see for K=1. It does **not** prove a >1.5x end-to-end speedup:
the verify pass still costs a full exact forward, and on CPU the earlier
prototype measured 0.48-0.49x. The model here is a one-layer classifier, not a
Transformer, so the 100 % for T1 is optimistic for a real LLM.

## B. RoPE-KV AR(2) + attention pruning at T=32768

D=64, T=32768, KV in BF16 (4 MiB). AR(2) per RoPE coordinate (`c = 2cos(theta)`),
phi + ZigZag, four byte planes, tANS-11 with one model per dimension.

```
KV ratio=73.39% (3,078,273 B)  Enc=39.5 MiB/s  memcmp=OK
Pruned=508/512 pages (99.2%)  FalsePruned=0
```

Honest scope:

- The 73.39 % is worse than the 56.28 % of `xeno_rope_kv`: the AR(2) recurrence
  accumulates BF16 rounding over 32768 steps, and a rotation-form predictor
  `(x cos - y sin, x sin + y cos)` would be tighter. Per-dimension models were
  required (a single global model gave 92.88 %).
- The pruning is measured on smooth KV with four injected outlier pages
  (attention sinks) aligned with Q. On homogeneous KV the exponent bound pruned
  **0/512** pages. The 99.2 % is therefore a property of outlier structure, not
  of any KV cache. "FalsePruned=0" is measured against the threshold
  `global_max - 0.5`, not against a bit-exact lossless guarantee.

## C. LUT-ALU inside SwiGLU

The SiLU activation is already measured standalone in `xeno_wild` (E):
`vpshufb` LUT vs libm, 4.35 Gelems/s, max_bf16_err 3.83e-3. Fusing it into a
SwiGLU FFN changes only the activation, not the GEMM, so the gain is the one
already measured; no separate number is claimed here.

## E. Windows lazy page store (implemented)

`osfs/win/xeno_lazy.c` (+ `test_xeno_lazy.c`): a `.xeno` payload split into 32 KiB
pages, each compressed with the auto-router and decoded only when a read touches
it. This is the user-mode half of a lazy VFS, testable without admin rights.

```
[XENO-Lazy 1048576 B, 32 KiB pages, 32 pages] container=1049144 B (100.05%)
bad_reads=0 | pages decoded: after 64KiB zone=2, after 5000 random=32, after full=32 | full=OK
```

The 100.05 % is the test corpus (one third incompressible random bytes), not a
ratio claim; the point is that only 2 pages were decoded while reads stayed in
a 64 KiB zone. The ProjFS file-system layer is blocked here: no
`projectedfslib.h` in MinGW, the feature cannot be queried without elevation,
no ProjFS service, and no administrator rights (issue #10).

## External run (Linux 8-core, AI Studio transcript) — not reproducible here

These come from the user's Linux instance and are kept for context only:

- **Trained 6-layer SwiGLU**: self-speculative acceptance T0 56.9 %, T0+T1 82.1 %
  (vs 40.6 / 66.7 % on random weights), but still 0.54x / 0.32x vs raw on CPU.
- **LUT-ALU fused into SwiGLU**: 0.36x and a token mismatch on the small model;
  a negative result, consistent with our standalone LUT-ALU being an approximation.
- **Long context T=32768**: KV 61.25 %, 16/512 pages kept (96.9 % pruned),
  cos = 1.0, 0.97x vs raw attention (parity, not a speedup at 32K in cache).
- **Their CLI on real ELF**: gcc-12 73.87 %, python3 73.54 %, SHA256 OK. Our
  `cli/xeno_cli.c` reproduces the container idea with the repo engines; the
  ratios differ because theirs is a different tANS/BWT pipeline.

## D. Not feasible on this machine

- **WGSL / Triton / CUDA on a real GPU**: no WebGPU device and no NVIDIA GPU
  here. The shader logic is checked in C (`xeno_top7_gemv_check`), not executed.
- **Real `.safetensors` (Qwen2.5-0.5B, Llama-3.2-1B)**: no model files in the
  repo and no network dependency in the build. The router is only exercised on
  synthetic distributions.
- **`userfaultfd` / XENO-VFS-Lazy**: Linux-only. `xeno_vfs_lazy` reports the
  platform probe; the Windows equivalent is ProjFS, documented but not
  implemented (issue #10), and the Linux lazy test is issue #18. The Windows
  user-mode lazy page store above is implemented and tested.
