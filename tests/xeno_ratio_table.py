"""Reproducible compression-ratio table for the XENO tools.

Encodes a fixed, seeded corpus with xeno_stream (and xeno_audio for the WAV
case) and compares the exact output sizes against tests/ratio_table.json.
Sizes are deterministic (same bytes in -> same bytes out, proven by the XN27
golden gate across gcc/clang), so an exact match is a real regression gate:
a codec change that alters ratios must update the table on purpose.

    python tests/xeno_ratio_table.py <xeno_stream> <xeno_audio> [--update]

--update rewrites the JSON (use it only for an intended ratio change).
Ratios are printed; timings never are - they are not stable on a runner.
"""
import json
import math
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

TABLE = Path(__file__).with_name("ratio_table.json")


def wav_bytes(samples, ch, bits, rate):
    bps = bits // 8
    data = bytearray()
    for v in samples:
        data += struct.pack("<h", v) if bits == 16 else struct.pack("<i", v)[:bps]
    block = ch * bps
    fmt = struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, ch, rate, rate * block, block, bits)
    body = b"WAVE" + fmt + struct.pack("<4sI", b"data", len(data)) + bytes(data)
    return b"RIFF" + struct.pack("<I", len(body)) + body


def corpus(tmp: Path):
    rng = random.Random(20261219)
    files = {}
    files["text"] = tmp / "text.bin"
    files["text"].write_bytes(b"xeno ratio text line, self-verifying.\n" * 20000)
    files["random"] = tmp / "random.bin"
    files["random"].write_bytes(rng.randbytes(256 * 1024))
    files["int_ramp"] = tmp / "int_ramp.bin"
    files["int_ramp"].write_bytes(b"".join(
        struct.pack("<i", i * 37 - 11) for i in range(65536)))
    files["float_ramp"] = tmp / "float_ramp.bin"
    files["float_ramp"].write_bytes(b"".join(
        struct.pack("<f", math.sin(i * 0.01)) for i in range(65536)))
    img = bytearray()
    for y in range(256):
        for x in range(256):
            img += bytes([(x + y) // 2 & 0xFF, x & 0xFF, (3 * y) & 0xFF])
    files["image"] = tmp / "image.bin"
    files["image"].write_bytes(bytes(img))
    files["wav"] = tmp / "sine.wav"
    files["wav"].write_bytes(wav_bytes(
        [int(12000 * math.sin(2 * math.pi * 440 * i / 22050)) for i in range(8192)],
        1, 16, 22050))
    return files


def run(exe, *args):
    r = subprocess.run([str(exe)] + [str(a) for a in args],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout, r.stderr)
        raise SystemExit(f"command failed: {exe} {' '.join(map(str, args))}")
    print(r.stdout, end="")


def measure(stream_exe, audio_exe, files):
    rows = {}
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for name, src in files.items():
            out = tmp / f"{name}.xbs"
            run(stream_exe, "encode", src, out, 65536)
            row = {"in": src.stat().st_size, "stream": out.stat().st_size}
            if name == "wav":
                aout = tmp / "sine.xna"
                run(audio_exe, "c", src, aout)
                row["audio"] = aout.stat().st_size
            rows[name] = row
    return {"format": 1, "cases": rows}


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    update = "--update" in sys.argv
    if len(args) != 2:
        raise SystemExit(__doc__)
    stream_exe, audio_exe = args
    with tempfile.TemporaryDirectory() as td:
        got = measure(stream_exe, audio_exe, corpus(Path(td)))
    print("\n| corpus | in | stream | ratio | audio |")
    print("|---|---|---|---|---|")
    for name, row in got["cases"].items():
        aud = f"{row['audio']} ({100.0 * row['audio'] / row['in']:.2f}%)" if "audio" in row else "-"
        print(f"| {name} | {row['in']} | {row['stream']} ({100.0 * row['stream'] / row['in']:.2f}%) | {row['in'] / max(row['stream'], 1):.3f}x | {aud} |")
    if update:
        TABLE.write_text(json.dumps(got, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"\nUPDATED {TABLE}")
        return
    want = json.loads(TABLE.read_text(encoding="utf-8"))
    if want != got:
        for name in sorted(set(want["cases"]) | set(got["cases"])):
            a, b = want["cases"].get(name), got["cases"].get(name)
            if a != b:
                print(f"MISMATCH {name}: table {a} vs measured {b}")
        raise SystemExit("RATIO TABLE FAIL (rerun with --update if the change is intended)")
    print("\nRATIO TABLE PASS (exact sizes match tests/ratio_table.json)")


if __name__ == "__main__":
    main()
