"""Allocation-failure injection for the XENO tools.

Each tool is built with -Dmalloc=xeno_fail_malloc (etc.) and linked with
tests/xeno_malloc_fail.c. This driver replays a small workload per tool with
XENO_FAIL_AT=1,2,3,...: every allocation site must fail cleanly - a normal exit
code, no sanitizer report, no leak - never a NULL dereference or a crash.

Usage: python tests/xeno_oom_test.py <tool_exe> <tool_name>
"""
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

MAX_INJECTIONS = 5000


def run(exe, args, env, cwd):
    e = dict(os.environ)
    e.update(env)
    return subprocess.run([str(exe)] + [str(a) for a in args],
                          capture_output=True, text=True, env=e, cwd=cwd)


def wav_bytes(path: Path, n: int, ch: int = 1, bits: int = 16):
    """Small canonical PCM WAV with a sine plus a little noise."""
    import math
    import struct
    bps = bits // 8
    lim = 1 << (bits - 1)
    data = bytearray()
    for i in range(n):
        for c in range(ch):
            v = int(lim * 0.5 * math.sin(2 * math.pi * (440 + 55 * c) * i / 22050))
            v = max(-lim, min(lim - 1, v))
            if bits == 16:
                data += struct.pack("<h", v)
            else:
                data += struct.pack("<i", v)[:bps]
    block = ch * bps
    fmt = struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, ch, 22050, 22050 * block, block, bits)
    body = b"WAVE" + fmt + struct.pack("<4sI", b"data", len(data)) + bytes(data)
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)


def raw_xn27(path: Path, payload: bytes):
    """Valid raw-mode XN27 file (the guard accepts it without a codec)."""
    path.write_bytes(b"XN27" + bytes([0x80]) + len(payload).to_bytes(8, "little") + payload)


def make_workload(name: str, tmp: Path, exe: Path):
    rng = random.Random(20261219)
    text = (b"xeno oom line\n" * 400 + bytes(range(256)) * 8)[:12000]
    blob = tmp / "a.bin"
    blob.write_bytes(text)
    blob2 = tmp / "b.bin"
    blob2.write_bytes(rng.randbytes(5000) + text[:3000])
    if name == "bundle":
        return [["pack", tmp / "ar.xnb", blob2, blob],
                ["verify", tmp / "ar.xnb"],
                ["extract", tmp / "ar.xnb", "b.bin", tmp / "b.out"]]
    if name == "stream":
        nd = tmp / "nd.txt"
        nd.write_bytes(b"AAAA\n")
        return [["encode", blob, tmp / "s.xbs", 4096],
                ["sketch", tmp / "s.xbs", tmp / "s.skt"],
                ["search", tmp / "s.xbs", "AAAA", "--sketch", tmp / "s.skt"],
                ["search", tmp / "s.xbs", "--needles", nd],
                ["append", tmp / "s.xbs", blob, tmp / "s2.xbs"],
                ["extract", tmp / "s.xbs", tmp / "part", 1000, 4000],
                ["decode", tmp / "s.xbs", tmp / "full"],
                ["info", tmp / "s.xbs"]]
    if name == "seal":
        return [["seal", blob, tmp / "s.xsl", 1024],
                ["verify", blob, tmp / "s.xsl"],
                ["multiproof", tmp / "s.xsl", tmp / "s.xmp", 0, 3, 7],
                ["spot", blob, tmp / "s.xsl", 3]]
    if name == "split":
        return [["split", blob, 5000, tmp / "sp"],
                ["verify", tmp / "sp"],
                ["join", tmp / "sp", tmp / "joined.bin"]]
    if name == "ec":
        return [["encode", blob, 4, 2, tmp / "sh"]]
    if name == "cdc":
        return [["add", tmp / "store", blob, tmp / "m.xcm"],
                ["get", tmp / "store", tmp / "m.xcm", tmp / "out.bin"],
                ["verify-store", tmp / "store"]]
    if name == "gc":
        # Store and manifest prepared without injection by setup().
        return [[tmp / "store", tmp / "pre.xcm"]]
    if name == "shuffle":
        return [["pack", blob, tmp / "sh.xfs"],
                ["unpack", tmp / "sh.xfs", tmp / "sh.out"]]
    if name == "guard":
        raw_xn27(tmp / "g.xn27", text)
        return [[tmp / "g.xn27"]]
    if name == "probe":
        return [["--check", blob]]
    if name == "audio":
        wav = tmp / "a.wav"
        wav_bytes(wav, 2048, 1, 16)
        return [["t", wav],
                ["c", wav, tmp / "a.xna"],
                ["d", tmp / "a.xna", tmp / "a.out.wav"]]
    if name == "log":
        return [["append", tmp / "audit.xlg", blob],
                ["verify", tmp / "audit.xlg"],
                ["get", tmp / "audit.xlg", 0, tmp / "e0.out"],
                ["anchor", tmp / "audit.xlg", tmp / "audit.anchor"],
                ["repair", tmp / "audit.xlg"],
                ["compact", tmp / "audit.xlg", tmp / "audit.c.xlg", 0]]
    if name == "vdiff":
        return [["diff", tmp / "store", tmp / "m.xcm", tmp / "m2.xcm", "--patch", tmp / "p.xdf"],
                ["apply", tmp / "store", tmp / "m.xcm", tmp / "p.xdf", tmp / "b2.out"]]
    raise SystemExit("unknown tool " + name)


def setup(name: str, tmp: Path, exe: Path):
    if name == "gc":
        cdc = exe.with_name(exe.name.replace("xeno_oom_gc", "xeno_cdc", 1))
        blob = tmp / "a.bin"
        blob.write_bytes(b"xeno gc oom\n" * 800)
        subprocess.run([str(cdc), "add", str(tmp / "store"), str(blob), str(tmp / "pre.xcm")],
                       check=True, capture_output=True)
    if name == "vdiff":
        cdc = exe.with_name(exe.name.replace("xeno_oom_vdiff", "xeno_cdc", 1))
        blob = tmp / "a.bin"
        blob.write_bytes(b"xeno vdiff oom\n" * 1000)
        rev2 = tmp / "b.bin"
        rev2.write_bytes(blob.read_bytes()[:5000] + b"EDIT" + blob.read_bytes()[5004:])
        for f, m in ((blob, "m.xcm"), (rev2, "m2.xcm")):
            subprocess.run([str(cdc), "add", str(tmp / "store"), str(f), str(tmp / m)],
                           check=True, capture_output=True)


def main():
    exe = Path(sys.argv[1]).resolve()
    name = sys.argv[2]
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        setup(name, tmp, exe)
        workload = make_workload(name, tmp, exe)
        n = 0
        while n < MAX_INJECTIONS:
            n += 1
            hit = False
            for cmd in workload:
                r = run(exe, cmd, {"XENO_FAIL_AT": str(n)}, tmp)
                blob = r.stdout + r.stderr
                if "INJECT" in r.stderr:
                    hit = True
                    assert r.returncode in (0, 1, 23), (n, cmd, r.returncode, blob[-800:])
                    for marker in ("AddressSanitizer", "LeakSanitizer", "runtime error",
                                   "Segmentation", "ACCESS_VIOLATION", "stack overflow"):
                        assert marker not in blob, (n, cmd, marker, blob[-800:])
                    break
                assert r.returncode == 0, (n, cmd, r.returncode, blob[-800:])
            if not hit:
                break
        print(f"PASS {name}: {n - 1} allocation sites injected, every failure clean")


if __name__ == "__main__":
    main()
