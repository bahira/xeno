"""Preflight quota guard tests for tools/xeno_guard.c.

Covers raw XN27 acceptance, legacy/extended headers, bomb headers declaring
huge original sizes (rejected from the header alone, never allocated), ratio
quota overrides, and malformed/truncated files.
"""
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


def x27_ext(mode, orig, payload=b""):
    return b"XN27" + bytes([0x80 | mode]) + struct.pack("<Q", orig) + payload


def x27_legacy(mode, orig, payload=b""):
    return b"XN27" + bytes([mode]) + struct.pack("<I", orig) + payload


def main():
    exe = sys.argv[1]
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        rng = random.Random(20261218)
        raw = rng.randbytes(40000)
        good = tmp / "raw.xn27"
        good.write_bytes(x27_ext(0, len(raw), raw))
        r = run(exe, good)
        assert r.returncode == 0 and "GUARD PASS" in r.stdout, (r.returncode, r.stderr)
        assert "mode=0 ext=1" in r.stdout and f"declared={len(raw)}" in r.stdout
        print("PASS valid extended raw XN27 accepted")

        legacy = tmp / "legacy.xn27"
        legacy.write_bytes(x27_legacy(0, len(raw), raw))
        r = run(exe, legacy)
        assert r.returncode == 0 and "ext=0" in r.stdout and "mode=0" in r.stdout
        print("PASS valid legacy-header raw XN27 accepted")

        # Compressed header: 100000 declared / 100 stored = 1000x.
        comp = tmp / "comp.xn27"
        comp.write_bytes(x27_ext(4, 100_000, b"\x00" * 100))
        r = run(exe, comp, 1_000_000, 2000)
        assert r.returncode == 0 and "GUARD PASS" in r.stdout
        assert "mode=4" in r.stdout
        r = run(exe, comp, 1_000_000, 500)
        assert r.returncode != 0 and "ratio" in r.stderr
        print("PASS compressed header: 1000x accepted under max_ratio=2000, rejected at 500")

        default_ratio = tmp / "ratio_bomb.xn27"
        default_ratio.write_bytes(x27_ext(4, 500_000, b"\x00" * 100))
        r = run(exe, default_ratio)
        assert r.returncode != 0 and "ratio" in r.stderr
        print("PASS default max_ratio=4096 rejects 5000x header")

        # Bomb: u64 declared 2^40 bytes from a 30-byte file, rejected from header.
        bomb = tmp / "bomb.xn27"
        bomb.write_bytes(x27_ext(2, 1 << 40, b"\x00" * 17))
        r = run(exe, bomb)
        assert r.returncode != 0 and "max_out" in r.stderr and "GUARD FAIL" in r.stdout
        print("PASS 2^40-byte declared bomb rejected from header (no allocation)")

        # Within explicit huge max_out but ratio still impossible.
        r = run(exe, bomb, 1 << 50, 4096)
        assert r.returncode != 0 and "ratio" in r.stderr
        print("PASS 2^40 declared accepted max_out override but rejected by ratio guard")

        # Extreme u64 declared near 2^64 must not overflow ratio math or allocations.
        extreme = tmp / "extreme.xn27"
        extreme.write_bytes(x27_ext(2, (1 << 64) - 1, b"\x00" * 3))
        r = run(exe, extreme, 1 << 63, 4096)
        assert r.returncode != 0 and ("max_out" in r.stderr or "ratio" in r.stderr)
        print("PASS u64 max declared size rejected without overflow")

        bad = tmp / "raw_mismatch.xn27"
        bad.write_bytes(x27_ext(0, len(raw) + 1, raw))
        r = run(exe, bad)
        assert r.returncode != 0 and "raw mode" in r.stderr
        print("PASS raw mode declared size mismatch rejected")

        cases = [
            ("bad magic", b"XN26" + good.read_bytes()[4:]),
            ("unknown mode 6", x27_ext(6, 10, b"\x00" * 10)),
            ("unknown mode 127", x27_ext(127, 10, b"\x00" * 10)),
            ("truncated 4 bytes", b"XN27"),
            ("truncated header", b"XN27\x84" + b"\x00\x00"),
            ("empty output compressed", x27_ext(4, 0, b"\x00" * 10)),
            ("empty payload compressed", x27_ext(4, 10)),
            ("empty file", b""),
        ]
        for label, blob in cases:
            p = tmp / "case.xn27"
            p.write_bytes(blob)
            r = run(exe, p)
            assert r.returncode != 0 and "GUARD FAIL" in r.stdout, (label, r.returncode)
            print(f"PASS rejected: {label}")

        for args in ([good, 0], [good, "abc"], [good, 100, 0], [good, 100, -1]):
            r = run(exe, *args)
            assert r.returncode != 0
        print("PASS invalid CLI limits rejected")
    print("ALL GUARD TESTS PASS")


if __name__ == "__main__":
    main()
