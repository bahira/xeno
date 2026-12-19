# xeno_audio - WAV-aware lossless audio codec

`tools/xeno_audio.c` compresses PCM WAV losslessly. The decoded file is
byte-identical to the input (WAV header and trailer are kept verbatim).

```sh
gcc -O3 -mavx2 -mbmi2 -mfma -fopenmp tools/xeno_audio.c -I core -o xeno_audio -lm

xeno_audio c in.wav out.xna    # compress
xeno_audio d in.xna out.wav    # decompress, bit for bit
xeno_audio t in.wav           # round-trip proof + raw XENO baseline
xeno_audio i in.xna           # info
```

## Integrity (2026-12-19)

Container `XNA3` stores the SHA-256 of the whole original WAV right after the
kind byte. The decoder bounds-checks every read against the container length
and verifies the rebuild against that SHA-256 before anything is written, so a
truncated or corrupted stream is rejected with the expected/actual hashes -
never silently turned into a wrong WAV. Every allocation failure is handled
(checked by the allocation-injection harness in `integrity.yml`), and
`tests/xeno_audio_test.py` covers 8/16/24-bit, mono/stereo, sine, speech-like
and noise roundtrips in CI under ASAN+UBSAN.

## Stereo mid/side (2026-12-19)

For stereo (<= 24-bit) each block is encoded both as L/R and as mid/side
(`S = L - R`, `M = R + (S >> 1)`) and the smaller one is kept; one flag bit in
the first plane's `t` byte records the choice, so older streams (flag 0) still
decode as L/R. Measured locally on 44 100-frame stereo sines: identical
channels 20.49 % -> 10.41 %, correlated 20.65 % -> 11.17 %, uncorrelated
unchanged at 20.53 % (the exact choice never loses). The test suite asserts a
correlated pair stays below 70 % of an uncorrelated one, both bit-exact.

## How it works

Container `XNA3`. Per channel, per 4096-frame block:

1. **Wasted bits**: if every sample shares trailing zero bits, shift them out
   and store the count (one byte).
2. **Predictor**: FLAC fixed order 0..4, or LPC from Levinson-Durbin up to
   order 32 (Q15 coefficients, Tukey(0.5) window on the autocorrelation),
   whichever minimizes `sum |residual|`.
3. **Entropy coding**: the int32 residual is coded either with partitioned
   Rice (8 partitions, one optimal `k` each) or with the XENO auto-router,
   whichever is smaller for that block.

A whole-file raw-XENO fallback is used when it beats the block format.

## Measured (this machine, deterministic sizes)

| WAV | Size | xeno_audio | FLAC (ffmpeg) | raw XENO |
|---|---:|---:|---:|---:|
| `test2.wav` (real audio, mono 16-bit) | 1,538,256 | **47.20 %** | 49.00 % | 87.19 % |
| `dungeon_theme.wav` (game music) | 1,543,544 | **22.73 %** | 51.10 % | - |
| `ruins_theme.wav` (game music) | 1,323,044 | **27.46 %** | 54.95 % | - |
| `forest_theme.wav` (game music) | 1,102,544 | **62.22 %** | 64.18 % | - |
| `courtyard_theme.wav` (game music) | 882,044 | **49.76 %** | 59.07 % | - |
| `1.wav` (whisper test) | 534,924 | 63.83 % | **63.56 %** | - |
| ESC50 `4-156843-A-21.wav` | 441,044 | **10.60 %** | 12.37 % | - |
| ESC50 `4-155670-A-26.wav` | 441,044 | **46.44 %** | 48.69 % | - |
| `test_stereo24.wav` (same audio, stereo 24-bit) | 4,614,636 | **62.67 %** | - | 98.32 % |
| `reference.wav` (synthetic) | 19,500 | **32.76 %** | 83.01 % | 92.87 % |
| `exact.wav` (synthetic) | 19,500 | **15.59 %** | 56.07 % | 89.77 % |
| `coarse.wav` (synthetic) | 19,500 | **16.44 %** | 58.33 % | 85.77 % |
| `tone.wav` (8-bit tone) | 8,078 | **3.47 %** | 132.01 % | 3.31 % |

On real audio XENO wins 7 files out of 8 against FLAC; the whisper clip is
0.27 points behind. File-level round-trip: `c` then `d` gives the same SHA256
as the input.

## Honest limits

- On the real-audio file the XENO entropy coder wins only 1 block out of 188;
  the gain over FLAC comes from the predictor + partitioned Rice. XENO is the
  alternative coder, not the main one, on this kind of residual.
- Only PCM WAV (`fmt` 1, 8/16/24/32-bit). IEEE float and ADPCM are rejected.
- No stereo decorrelation (mid-side) yet; channels are coded independently.
- On 8 real-audio files XENO wins 7 and loses 1 (whisper `1.wav`, 63.83 % vs
  63.56 %); the synthetic files are tiny and flatter FLAC because of its frame
  overhead there.
- Encoding is ~2-3 MiB/s; this is a prototype, not a fast music codec.
