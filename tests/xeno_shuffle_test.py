"""Byte-shuffle pre-filter tests for tools/xeno_shuffle.c (XFS1 + XN27)."""
import hashlib
import math
import random
import re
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


def parse_xfs1(data: bytes):
    assert data[:4] == b"XFS1"
    ver, stride = struct.unpack_from("<II", data, 4)
    orig = struct.unpack_from("<Q", data, 12)[0]
    sha_orig = data[20:52]
    assert ver == 1
    body = data[52:]
    assert body[:4] == b"XN27"
    return dict(stride=stride, orig=orig, sha=sha_orig, body=body)


def pack_stats(stdout: str):
    m = re.search(r"packed (\d+) -> (\d+) bytes \([^)]*\) stride=(\d+) xn27_mode=(\d+)", stdout)
    assert m, stdout
    return tuple(int(x) for x in m.groups())


def main():
    exe = sys.argv[1]
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        # 1. 16-bit quantized sine wave: natural stride 2, shuffle must beat
        #    plain XN27 (stride 1) by a wide margin and round-trip exactly.
        n = 32768
        sine = b"".join(struct.pack("<H", int(32767 + 30000 * math.sin(i / 500.0)))
                        for i in range(n))
        src = tmp / "sine16.bin"
        src.write_bytes(sine)
        sha_sine = hashlib.sha256(sine).digest()
        base, auto = tmp / "sine.s1.xfs", tmp / "sine.auto.xfs"
        r1 = run(exe, "pack", src, base, 1)
        r2 = run(exe, "pack", src, auto)
        assert r1.returncode == 0 and "PACK PASS" in r1.stdout
        assert r2.returncode == 0 and "PACK PASS" in r2.stdout
        _, sz1, st1, _ = pack_stats(r1.stdout)
        _, sza, sta, _ = pack_stats(r2.stdout)
        h1 = parse_xfs1(base.read_bytes())
        ha = parse_xfs1(auto.read_bytes())
        assert st1 == 1 and ha["stride"] == sta and sta in (2, 4, 8), (sta, h1["stride"])
        assert ha["orig"] == len(sine) and ha["sha"] == sha_sine
        assert sza == auto.stat().st_size and sz1 == base.stat().st_size
        assert sza < 0.65 * sz1, (sza, sz1)
        print(f"PASS sine16 shuffle: stride={sta} {sza} B vs stride1 {sz1} B ({100.0*sza/sz1:.1f}% of plain XN27)")

        for tag, p in (("auto", auto), ("s1", base)):
            out = tmp / f"sine.{tag}.out"
            r = run(exe, "unpack", p, out)
            assert r.returncode == 0 and "UNPACK PASS" in r.stdout
            assert out.read_bytes() == sine
            print(f"PASS sine16 {tag} unpack bit-exact")

        # Overwrite existing outputs on both pack and unpack (Windows rename).
        r = run(exe, "pack", src, auto)
        assert r.returncode == 0
        r = run(exe, "unpack", auto, out)
        assert r.returncode == 0 and out.read_bytes() == sine
        print("PASS pack/unpack overwrite existing files")

        # 2. Odd-length random payload with forced stride 4 (partial last lanes).
        rng = random.Random(20261218)
        odd = rng.randbytes(100003)
        osrc, oforce = tmp / "odd.bin", tmp / "odd.xfs"
        osrc.write_bytes(odd)
        r = run(exe, "pack", osrc, oforce, 4)
        assert r.returncode == 0 and "PACK PASS" in r.stdout
        ho = parse_xfs1(oforce.read_bytes())
        assert ho["stride"] == 4 and ho["orig"] == len(odd) and ho["sha"] == hashlib.sha256(odd).digest()
        oout = tmp / "odd.out"
        r = run(exe, "unpack", oforce, oout)
        assert r.returncode == 0 and oout.read_bytes() == odd
        print("PASS odd-length 100003 B forced stride 4 roundtrip")

        # Auto on incompressible odd data still roundtrips.
        oauto = tmp / "odd.auto.xfs"
        r = run(exe, "pack", osrc, oauto)
        assert r.returncode == 0
        oauto_out = tmp / "odd.auto.out"
        r = run(exe, "unpack", oauto, oauto_out)
        assert r.returncode == 0 and oauto_out.read_bytes() == odd
        print("PASS odd-length auto pack/unpack")

        # 3. Text payload, auto and forced strides roundtrip.
        text = (b"the quick brown fox jumps over the lazy dog\n" * 2000)
        tsrc, taut = tmp / "text.bin", tmp / "text.xfs"
        tsrc.write_bytes(text)
        r = run(exe, "pack", tsrc, taut)
        assert r.returncode == 0
        tout = tmp / "text.out"
        r = run(exe, "unpack", taut, tout)
        assert r.returncode == 0 and tout.read_bytes() == text
        print("PASS text 90000 B auto roundtrip")

        # 4. Empty file.
        esrc, epk = tmp / "empty.bin", tmp / "empty.xfs"
        esrc.write_bytes(b"")
        r = run(exe, "pack", esrc, epk, 8)
        assert r.returncode == 0 and "PACK PASS" in r.stdout
        he = parse_xfs1(epk.read_bytes())
        assert he["orig"] == 0 and he["stride"] == 8 and he["sha"] == hashlib.sha256(b"").digest()
        eout = tmp / "empty.out"
        r = run(exe, "unpack", epk, eout)
        assert r.returncode == 0 and eout.read_bytes() == b""
        print("PASS empty file pack/unpack")

        # 5. Corruption: body flip and header sha flip rejected, no output and
        #    pre-existing output left untouched.
        good = auto.read_bytes()
        sentinel = tmp / "sentinel.bin"
        sentinel.write_bytes(b"KEEP ME")
        bad_body = bytearray(good)
        bad_body[60] ^= 0x01
        pbad = tmp / "bad_body.xfs"
        pbad.write_bytes(bytes(bad_body))
        r = run(exe, "unpack", pbad, sentinel)
        assert r.returncode != 0 and "UNPACK PASS" not in r.stdout
        assert sentinel.read_bytes() == b"KEEP ME"
        print("PASS corrupted body rejected, existing output untouched")
        bad_sha = bytearray(good)
        bad_sha[20] ^= 0x80
        pbad.write_bytes(bytes(bad_sha))
        r = run(exe, "unpack", pbad, tmp / "no_out.bin")
        assert r.returncode != 0 and "SHA-256 mismatch" in r.stderr
        assert not (tmp / "no_out.bin").exists()
        print("PASS header raw SHA flip rejected, nothing written")

        # 6. Hostile headers / bodies.
        hostile = []
        h = bytearray(good); h[0:4] = b"XFS0"; hostile.append(("bad magic", bytes(h)))
        h = bytearray(good); struct.pack_into("<I", h, 4, 2); hostile.append(("bad version", bytes(h)))
        h = bytearray(good); struct.pack_into("<I", h, 8, 3); hostile.append(("bad stride 3", bytes(h)))
        h = bytearray(good); struct.pack_into("<I", h, 8, 0); hostile.append(("bad stride 0", bytes(h)))
        h = bytearray(good); struct.pack_into("<Q", h, 12, (1 << 30) + 1); hostile.append(("orig > 1 GiB", bytes(h)))
        h = bytearray(good); h[52:56] = b"XN20"; hostile.append(("bad XN27 magic", bytes(h)))
        h = bytearray(good); h[56] = (h[56] & 0x80) | 6; hostile.append(("XN27 mode 6", bytes(h)))
        h = bytearray(good); struct.pack_into("<Q", h, 57, len(sine) + 1); hostile.append(("XN27 size mismatch", bytes(h)))
        hostile.append(("truncated header", good[:30]))
        hostile.append(("truncated body", good[:60]))
        # Mode 0 raw body claims 100 bytes but carries none (extended header).
        raw_hdr = b"XFS1" + struct.pack("<IIQ", 1, 1, 100) + b"\x00" * 32
        raw_body = b"XN27" + bytes([0x80 | 0]) + struct.pack("<Q", 100)
        hostile.append(("raw payload shorter than declared", raw_hdr + raw_body))
        for label, blob in hostile:
            hp = tmp / "hostile.xfs"
            hp.write_bytes(blob)
            ho_out = tmp / "hostile.out"
            r = run(exe, "unpack", hp, ho_out)
            assert r.returncode != 0, label
            assert not ho_out.exists(), label
            print(f"PASS hostile rejected: {label}")

        # 7. Invalid CLI strides and missing args.
        for bad in ("0", "3", "16", "-2", "abc", "12abc"):
            r = run(exe, "pack", src, tmp / "bad.xfs", bad)
            assert r.returncode != 0, bad
        print("PASS invalid stride values rejected")
        r = run(exe, "pack", src)
        assert r.returncode != 0
        r = run(exe, "unknown")
        assert r.returncode != 0
    print("ALL SHUFFLE TESTS PASS")


if __name__ == "__main__":
    main()
