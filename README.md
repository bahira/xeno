# XENO

**Lossless compression that beats the lossy ones.** Bit-exact everywhere:
`memcmp == 0` or it is not claimed.

The engine: a Subbotin range coder, six specialized modes (text, int32/f32
arithmetic with the phi bijection, RGB MED, LZP+BWT+MTF, 8-lane tANS, SIMD v7),
an entropy auto-router (XN27), plus a hand-written x86-64 v7 block decoder.

[![Python](https://img.shields.io/pypi/v/xenocodec?label=xenocodec)](https://pypi.org/project/xenocodec/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

## Build

```bash
gcc -O3 -mavx2 -mbmi2 -mfma -fopenmp cli/xeno.c \
    cli/miniz/miniz.c cli/miniz/miniz_tdef.c cli/miniz/miniz_tinfl.c -o xeno -lm
```

## CLI

```
xeno c file      # compress  -> file.xn27
xeno d file.xn27 # decompress, bit for bit
xeno t file      # roundtrip proof (compress + decompress + memcmp)
xeno b file      # benchmark vs deflate -9
xeno i file.xn27 # info: sizes, mode
xeno p w.bf16    # pack BF16 weights with v7 (75%), u to unpack
```

`cli/xeno_cli.c` is the `.xeno` v1 container: FNV-1a-64 checksum, explicit
modes (auto / elf / bf16 / fp32).

## Verified here (WSL Ubuntu, 2 cores, gcc 13.3)

The CLI builds with the documented command and every round-trip is bit-exact:

```
README.md     2350 -> 1457 o (62.00%) mode 4 (bwt-lzp)
screen.mp4  526595 -> 525904 o (99.87%) mode 4
reference.wav  19500 -> 18110 o (92.87%) mode 2 (int32-AR)
```

`xeno t`, `xeno c`/`d` and `xeno i` all agree, and the decompressed bytes equal
the originals. On these three files, however, the built-in comparison shows
XENO is **larger** than miniz -9 (ratio XENO/miniz 0.91x, 0.92x, 0.86x). That is
the CLI's own `xeno b` output, on small real inputs; it does not demonstrate a
win over deflate here.

The test harness (`tests/harness.c`, `gcc -O2 -mavx2 -mbmi2 -mfma -fopenmp
-I../core`) runs here with **0 FAILURE(S)**: auto-router fuzz and structured
round-trips, modes 1-5 edge cases, BF16 v6/v7 round-trips (`memcmp=OK`).

The remaining test files were built under ASan+UBSan too: `test_tans`,
`test_nan` and `test_nan2`..`test_nan7` all pass with **zero sanitizer
reports** after fixing the undefined behaviour UBSan found in
`tests/xeno_full_suite.c`: unaligned `uint16_t`/`uint32_t`/`uint64_t` loads and
stores on byte buffers, and one signed `int` overflow in the mode-2 decoder
(`(int32_t)p + unzigzag32(zz)`). They are now `memcpy` and unsigned
arithmetic; the decoder output is unchanged (the video verifier still reports
90/90 frames bit-exact). `tans_guard.c` and `v7_guard.c` are Windows-only
(`windows.h`) and were run with MinGW: `v7_guard` faults by design (it proves
the v7 worst case), while `tans_guard` used to fault because the tANS decoder
read the last 64-bit word of a lane past the exact stream. That over-read is
fixed (`read_pad8` clamps each word to the lane length), so `tans_guard` now
decodes from an exact-size guarded page without faulting (`memcmp=OK`).
`probe.c` leaks 144000 B by design (ASan leak report); `gen_quant.c` is a
generator that prints its usage without arguments.

Two more tests were made runnable and pass here. `vid_test` includes
`xeno_video.c` from the xeno-video repo and reads a raw RGB stream: 12 frames
(64x48), `memcmp exact sur toutes les trames`, exit 0. `corpus_test` only needed
a `corpus/` directory, generated locally (real Python sources where present,
synthetic dna/image/telemetry/trajectory/logs): all 7 files round-trip `OK`
(`3,660,640 -> 1,162,186 B, 31.75%`), exit 0.

One warning line it prints is worth keeping in mind: `v7 worst case: 15424
exceptions -> needs ~73756 B, buffer in self-test = 33792 B => OVERFLOW`. It is
an arithmetic check, not a crash: a v7 block can expand to ~2.25x its input in
the worst case, so callers must size buffers with the codec's worst case, not
`2*n + margin`.

That warning was a **real bug in `cli/xeno_cli.c`**: `xeno_cli c bf16` on 300 KB of
random bytes aborted with `munmap_chunk(): invalid pointer`, and ASAN pinned it as
a heap-buffer-overflow in `xeno_v7_enc_blk` called from `pack_bf16`. The per-block
scratch was `XENO_V7_BLK*2 + 4096` (36,864 B) against a worst case of ~73,756 B,
and the container buffer was `n*2 + 65536`. Both are now sized from the worst
case (`64 + BLK/2 + BLK + 3*BLK` and `n*3 + 65536`); all modes round-trip under
ASAN with zero errors.

## Library
`core/xeno_core.h` is header-only C99, zero dependencies. `core/xeno_cross.h`
is the cross-platform v7 subset (Windows + Linux) exported as
`xeno_compress_bf16` / `xeno_decompress_bf16` for ctypes, C++, Rust or Unreal.

Python bindings: [`xenocodec`](https://github.com/bahira/xenocodec)
(`pip install xenocodec`).

## Measured here (2C/4T i7-7660U, MinGW)

```
CLI roundtrip README.md : OK bit-exact | ratio 2.31x
core v7 demo 32 MiB     : 24.03 MiB | Enc 1.41 GB/s | Dec 21.24 GB/s | memcmp OK
```

Throughput is machine-dependent; ratios and `memcmp` are not.

## Independent reproduction of the paper's numbers

The mathematics in the foundations document was checked exhaustively, not
taken on trust:

- `phi`/`phi⁻¹`: exact on all 2³² bit patterns, and monotone over all
  4,278,190,080 finite float patterns (0 counterexamples).
- ZigZag: exact on all 2³² int32 values.
- AR(2) on a pure cosine and AR(4) on two harmonics: max residual ~1e-11.
- The 5-step tANS window: 7 + 5·11 = 62 < 64, so one 64-bit read suffices.
- Top-K exponent coverage on N(0,0.02) BF16: Top-7 97.88% (paper 97.86%),
  Top-15 99.984% (paper 99.9861%) - sampling noise.
- `usecase_blackbox_pde.c` against this core: Blackbox 25.24% (paper 25.11%),
  PDE 82.89% (paper 81.07%), both `memcmp=OK`.

Not reproduced here: the fused v7 GEMV was **slower** than a plain AVX2 BF16
GEMV on this 2-core machine, both at 8 MiB (0.61x) and 128 MiB (0.63x, 2.6 vs
4.2 GB/s). The paper reports v7 at 88.5% of raw speed on 8 cores. The decode
ALU does not hide behind DRAM with only 2 cores, so that speed claim is
core-count dependent and is not confirmed here. The very high figures
(113 GB/s, 66.22%, 5928 MiB/s) could not be reproduced on this hardware.


## Repository map

- `core/` - the engine (header-only), the cross-platform v7 API
- `cli/` - the command-line front-end and the `.xeno` container
- `tests/` - guards and harnesses (`*.c`, `*.sh`)
- `osfs/asm/` - the v7 decoder in pure assembly (GAS + NASM)
- `usecases/xeno_asm/` - the verified assembly transformer chain
- `docs/` - design notes

## Honest limits

- v7 is AVX2 + BMI2: x86-64 only for the fast path.
- The tANS worst case expands a rare symbol to 11 bits (`1.375x`); the
  auto-router falls back to a raw-ish mode, but a single-mode stream can grow.
- The assembly decoder is bit-exact against the C path, not faster on every CPU.

## License

MIT.
