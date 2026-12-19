"""WAV-aware lossless audio codec tests for tools/xeno_audio.c.

Synthesised WAV files (8/16/24-bit, mono/stereo, sine, speech-like and noise),
bit-exact roundtrip through c/d, ratio sanity, info output, and the reject
paths (non-WAV input, truncated and corrupted containers). A FLAC comparison
runs only when the `flac` binary is available on the machine.
"""
import math
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def run(exe, *args):
    r = subprocess.run([str(exe)] + [str(a) for a in args],
                       capture_output=True, text=True)
    print(r.stdout, end="")
    if r.stderr:
        print(r.stderr, end="")
    return r


def wav_bytes(samples, ch, bits, rate):
    """samples: flat ints; returns a canonical RIFF/WAVE PCM file."""
    bps = bits // 8
    data = bytearray()
    for v in samples:
        if bits == 8:
            data += bytes([(v + 128) & 0xFF])
        elif bits == 16:
            data += struct.pack("<h", v)
        elif bits == 24:
            data += struct.pack("<i", v)[:3]
        else:
            data += struct.pack("<i", v)
    block = ch * bps
    fmt = struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, ch, rate, rate * block, block, bits)
    body = b"WAVE" + fmt + struct.pack("<4sI", b"data", len(data)) + bytes(data)
    return b"RIFF" + struct.pack("<I", len(body)) + body


def sines(n, ch, bits, freq=440.0, rate=22050):
    lim = 1 << (bits - 1)
    out = []
    for i in range(n):
        for c in range(ch):
            v = int(lim * 0.6 * math.sin(2 * math.pi * (freq + 55 * c) * i / rate))
            out.append(max(-lim, min(lim - 1, v)))
    return out


def speechlike(n, ch, bits, seed=7):
    rng = random.Random(seed)
    lim = 1 << (bits - 1)
    out, phase = [], 0.0
    for i in range(n):
        phase += 0.01 + 0.02 * math.sin(i * 0.0007)
        for c in range(ch):
            env = 0.5 + 0.5 * math.sin(i * 0.003 + c)
            v = int(lim * 0.4 * env * math.sin(phase) + rng.randint(-lim // 50, lim // 50))
            out.append(max(-lim, min(lim - 1, v)))
    return out


def main():
    exe = sys.argv[1]
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        nrng = random.Random(3)
        cases = [
            ("mono16_sine", sines(8192, 1, 16), 1, 16),
            ("stereo16_sine", sines(4096, 2, 16), 2, 16),
            ("stereo8_speech", speechlike(3000, 2, 8), 2, 8),
            ("mono24_speech", speechlike(2500, 1, 24), 1, 24),
            ("mono16_noise", [nrng.randint(-32768, 32767) for _ in range(6000)], 1, 16),
        ]
        for name, samples, ch, bits in cases:
            src = tmp / f"{name}.wav"
            src.write_bytes(wav_bytes(samples, ch, bits, 22050))
            enc = tmp / f"{name}.xna"
            dec = tmp / f"{name}.out.wav"
            r = run(exe, "c", src, enc)
            assert r.returncode == 0, (name, r.returncode, r.stderr)
            r = run(exe, "d", enc, dec)
            assert r.returncode == 0
            assert dec.read_bytes() == src.read_bytes(), f"{name}: decoded differs"
            ratio = 100.0 * enc.stat().st_size / src.stat().st_size
            r = run(exe, "i", enc)
            assert r.returncode == 0
            r = run(exe, "t", src)
            assert r.returncode == 0 and "bit-exact" in r.stdout
            if "noise" in name:
                assert ratio > 90.0, (name, ratio)
            else:
                assert ratio < 90.0, (name, ratio)
                if "sine" in name:
                    assert ratio < 50.0, (name, ratio)
            print(f"PASS {name}: roundtrip bit-exact, {ratio:.2f}% of the WAV")

        # Mid/side: a correlated stereo pair must encode much smaller than an
        # uncorrelated one of the same size (and both must roundtrip exactly).
        corr = []
        for i in range(4096):
            v = int(12000 * math.sin(2 * math.pi * 440 * i / 22050))
            corr += [v, v + 300]
        indep = sines(4096, 2, 16)
        sizes = {}
        for name, samples in (("stereo_corr", corr), ("stereo_indep", indep)):
            src = tmp / f"{name}.wav"
            src.write_bytes(wav_bytes(samples, 2, 16, 22050))
            enc = tmp / f"{name}.xna"
            dec = tmp / f"{name}.out.wav"
            assert run(exe, "c", src, enc).returncode == 0
            assert run(exe, "d", enc, dec).returncode == 0
            assert dec.read_bytes() == src.read_bytes(), f"{name}: decoded differs"
            sizes[name] = enc.stat().st_size
        assert sizes["stereo_corr"] < sizes["stereo_indep"] * 0.7, sizes
        print(f"PASS mid/side: correlated stereo {sizes['stereo_corr']} B vs "
              f"independent {sizes['stereo_indep']} B (both bit-exact)")

        # FLAC comparison when available (not required on the runner).
        try:
            flac = subprocess.run(["flac", "--version"], capture_output=True).returncode == 0
        except FileNotFoundError:
            flac = False
        if flac:
            src = tmp / "mono16_sine.wav"
            xa = tmp / "mono16_sine.xna"
            run(exe, "c", src, xa)
            fr = subprocess.run(["flac", "-s", "-f", "-o", str(tmp / "ref.flac"), str(src)],
                                capture_output=True)
            assert fr.returncode == 0
            xs, fs = xa.stat().st_size, (tmp / "ref.flac").stat().st_size
            print(f"{'PASS' if xs <= fs else 'NOTE'} vs FLAC: xeno_audio {xs} B, flac {fs} B")
        else:
            print("SKIP FLAC comparison (flac not installed)")

        # Reject paths: non-WAV, truncated container, corrupted payload.
        junk = tmp / "junk.bin"
        junk.write_bytes(b"not a wav file at all" * 10)
        r = run(exe, "c", junk, tmp / "junk.xna")
        assert r.returncode != 0
        good = tmp / "mono16_sine.xna"
        trunc = tmp / "trunc.xna"
        trunc.write_bytes(good.read_bytes()[:-100])
        r = run(exe, "d", trunc, tmp / "trunc.wav")
        assert r.returncode != 0
        corr = tmp / "corr.xna"
        blob = bytearray(good.read_bytes())
        blob[len(blob) // 2] ^= 0xFF
        corr.write_bytes(bytes(blob))
        r = run(exe, "d", corr, tmp / "corr.wav")
        assert r.returncode != 0
        print("PASS non-WAV / truncated / corrupted inputs rejected")
    print("ALL AUDIO TESTS PASS")


if __name__ == "__main__":
    main()
