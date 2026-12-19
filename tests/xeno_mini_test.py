"""Portable verifier tests for tools/xeno_mini.c.

Builds real artifacts with the sibling tools, verifies them with the minimal
verifier, then corrupts one byte / truncates / removes a part and requires a
loud rejection. The tool itself is built without SIMD or OpenMP in CI.
"""
import subprocess
import sys
import tempfile
from pathlib import Path


def run(exe, *args):
    r = subprocess.run([str(exe)] + [str(a) for a in args],
                       capture_output=True, text=True)
    if r.stdout:
        print(r.stdout, end="")
    if r.stderr:
        print(r.stderr, end="")
    return r


def flip(path: Path, off: int):
    data = bytearray(path.read_bytes())
    data[off] ^= 0x01
    path.write_bytes(bytes(data))


def main():
    exe = Path(sys.argv[1]).resolve()
    sib = lambda name: exe.with_name(exe.name.replace("xeno_mini", name, 1))
    seal, bundle, stream, split, cdc = (sib(n) for n in
        ("xeno_seal", "xeno_bundle", "xeno_stream", "xeno_split", "xeno_cdc"))
    for t in (seal, bundle, stream, split, cdc):
        assert t.exists(), t
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        payload = tmp / "payload.bin"
        payload.write_bytes((b"xeno mini verifier\n" * 3000 + bytes(range(256)) * 100)[:60000])

        # XSL1
        man = tmp / "p.xsl"
        assert run(seal, "seal", payload, man, 4096).returncode == 0
        r = run(exe, man)
        assert r.returncode == 0 and "MINI PASS: XSL1" in r.stdout
        bad = tmp / "bad.xsl"
        bad.write_bytes(man.read_bytes())
        flip(bad, 68 + 5)  # a leaf hash
        r = run(exe, bad)
        assert r.returncode != 0 and "MINI FAIL" in r.stdout
        bad.write_bytes(man.read_bytes())
        flip(bad, 40)  # the root
        assert run(exe, bad).returncode != 0
        print("PASS XSL1: valid accepted, tampered leaf/root rejected")

        # XNB1
        ar = tmp / "ar.xnb"
        assert run(bundle, "pack", ar, payload).returncode == 0
        r = run(exe, ar)
        assert r.returncode == 0 and "MINI PASS: XNB1" in r.stdout
        bad = tmp / "bad.xnb"
        bad.write_bytes(ar.read_bytes())
        flip(bad, len(bad.read_bytes()) - 10)  # inside the stored payload
        r = run(exe, bad)
        assert r.returncode != 0 and "stored SHA-256 mismatch" in r.stderr
        print("PASS XNB1: valid accepted, corrupted payload rejected")

        # XBS1
        xs = tmp / "s.xbs"
        assert run(stream, "encode", payload, xs, 8192).returncode == 0
        r = run(exe, xs)
        assert r.returncode == 0 and "MINI PASS: XBS1" in r.stdout
        bad = tmp / "bad.xbs"
        bad.write_bytes(xs.read_bytes())
        flip(bad, 100)  # inside block 0's stored bytes
        r = run(exe, bad)
        assert r.returncode != 0 and "block 0" in r.stderr
        bad.write_bytes(xs.read_bytes()[:-4])
        assert run(exe, bad).returncode != 0
        print("PASS XBS1: valid accepted, corrupted block/truncated stream rejected")

        # XSP1
        prefix = tmp / "vol"
        assert run(split, "split", payload, 20000, prefix).returncode == 0
        man2 = tmp / "vol.xsp"
        r = run(exe, man2)
        assert r.returncode == 0 and "MINI PASS: XSP1" in r.stdout
        part = tmp / "vol.00001"
        saved = part.read_bytes()
        part.write_bytes(bytes([saved[0] ^ 1]) + saved[1:])
        r = run(exe, man2)
        assert r.returncode != 0 and "part 1" in r.stderr
        part.write_bytes(saved)
        part.unlink()
        r = run(exe, man2)
        assert r.returncode != 0 and "missing part 1" in r.stderr
        part.write_bytes(saved)
        assert run(exe, man2).returncode == 0
        print("PASS XSP1: valid accepted, corrupted/missing part rejected")

        # XCM1 (structure only)
        man3 = tmp / "p.xcm"
        assert run(cdc, "add", tmp / "store", payload, man3).returncode == 0
        r = run(exe, man3)
        assert r.returncode == 0 and "MINI PASS: XCM1" in r.stdout
        bad = tmp / "bad.xcm"
        bad.write_bytes(man3.read_bytes())
        flip(bad, 12)  # chunk count
        assert run(exe, bad).returncode != 0
        print("PASS XCM1: structure checked, inconsistent header rejected")

        # Unknown magic.
        junk = tmp / "junk.bin"
        junk.write_bytes(b"NOPE" + b"\x00" * 100)
        r = run(exe, junk)
        assert r.returncode != 0 and "unknown" in r.stderr
        print("PASS unknown magic rejected")
    print("ALL MINI TESTS PASS")


if __name__ == "__main__":
    main()
