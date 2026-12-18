"""Split/join tests for tools/xeno_split.c (XSP1 manifest)."""
import hashlib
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


def parse_manifest(data: bytes):
    assert data[:4] == b"XSP1"
    ver, flags, n, res = struct.unpack_from("<4I", data, 4)
    ps, orig = struct.unpack_from("<QQ", data, 20)
    whole = data[36:68]
    assert ver == 1 and flags == 0 and res == 0
    assert len(data) == 68 + 40 * n
    parts = []
    for i in range(n):
        plen, psha = struct.unpack_from("<Q32s", data, 68 + 40 * i)
        parts.append((plen, psha))
    return dict(ps=ps, orig=orig, whole=whole, n=n, parts=parts, raw=data)


def main():
    exe = sys.argv[1]
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        rng = random.Random(20261218)
        payload = (b"xeno-split " * 20000 + rng.randbytes(100003))[:250003]
        src = tmp / "data.bin"
        src.write_bytes(payload)
        prefix = str(tmp / "vol")

        r = run(exe, "split", src, 100000, prefix)
        assert r.returncode == 0 and "SPLIT PASS" in r.stdout
        man = Path(prefix + ".xsp").read_bytes()
        m = parse_manifest(man)
        assert m["orig"] == len(payload) and m["ps"] == 100000 and m["n"] == 3
        assert m["whole"] == hashlib.sha256(payload).digest()
        sizes = [100000, 100000, 50003]
        for i, (plen, psha) in enumerate(m["parts"]):
            pdata = Path(f"{prefix}.{i:05d}").read_bytes()
            assert plen == sizes[i] and len(pdata) == plen
            assert psha == hashlib.sha256(pdata).digest()
            assert pdata == payload[sum(sizes[:i]):sum(sizes[:i]) + plen]
        print(f"parsed XSP1: {m['n']} parts {sizes}, manifest {len(man)} bytes, hashes match")

        r = run(exe, "verify", prefix)
        assert r.returncode == 0 and "VERIFY PASS" in r.stdout and "3/3 parts" in r.stdout
        print("PASS verify 3/3 parts + whole SHA-256")

        out = tmp / "rejoined.bin"
        r = run(exe, "join", prefix, out)
        assert r.returncode == 0 and "JOIN PASS" in r.stdout
        assert out.read_bytes() == payload
        print("PASS join bit-exact")

        # Corrupt part 1 -> verify and join fail, no output.
        part1 = Path(f"{prefix}.00001")
        good1 = part1.read_bytes()
        bad1 = bytearray(good1)
        bad1[17] ^= 0x40
        part1.write_bytes(bytes(bad1))
        r = run(exe, "verify", prefix)
        assert r.returncode != 0 and "part 1: SHA-256 MISMATCH" in r.stdout and "VERIFY FAIL" in r.stdout
        out_bad = tmp / "bad_out.bin"
        r = run(exe, "join", prefix, out_bad)
        assert r.returncode != 0 and "JOIN FAIL" in r.stdout and not out_bad.exists()
        part1.write_bytes(good1)
        print("PASS corrupted part 1 localized, join refused with nothing written")

        # Wrong size part 2.
        part2 = Path(f"{prefix}.00002")
        good2 = part2.read_bytes()
        part2.write_bytes(good2[:-5])
        r = run(exe, "verify", prefix)
        assert r.returncode != 0 and "part 2: SIZE MISMATCH" in r.stdout
        part2.write_bytes(good2)
        print("PASS truncated part 2 rejected by size check")

        # Missing part 0.
        part0 = Path(f"{prefix}.00000")
        good0 = part0.read_bytes()
        part0.unlink()
        r = run(exe, "verify", prefix)
        assert r.returncode != 0 and "part 0: MISSING" in r.stdout
        r = run(exe, "join", prefix, out_bad)
        assert r.returncode != 0 and not out_bad.exists()
        part0.write_bytes(good0)
        print("PASS missing part 0 detected, join refused")

        # Hostile manifests.
        hostile = []
        h = bytearray(man)
        h[0:4] = b"XSP0"
        hostile.append(("bad magic", bytes(h)))
        h = bytearray(man)
        struct.pack_into("<Q", h, 20, 0)
        hostile.append(("part_size 0", bytes(h)))
        h = bytearray(man)
        struct.pack_into("<Q", h, 28, (1 << 42) + 1)
        hostile.append(("orig over 4 TiB limit", bytes(h)))
        h = bytearray(man)
        struct.pack_into("<I", h, 12, 4)
        hostile.append(("n_parts inflated", bytes(h)))
        h = bytearray(man)
        struct.pack_into("<Q", h, 68, 99999)
        hostile.append(("part_len mismatch", bytes(h)))
        h = bytearray(man)
        h[36] ^= 1
        hostile.append(("whole sha flipped", bytes(h)))
        hostile.append(("manifest truncated", man[:-7]))
        badm = tmp / "hostile.xsp"
        for label, blob in hostile:
            badm.write_bytes(blob)
            hp = str(badm)[:-4]
            r = run(exe, "verify", hp)
            assert r.returncode != 0, label
            print(f"PASS hostile manifest rejected: {label}")

        # Empty file roundtrip.
        e = tmp / "empty.bin"
        e.write_bytes(b"")
        ep = str(tmp / "evol")
        r = run(exe, "split", e, 4096, ep)
        assert r.returncode == 0 and "SPLIT PASS" in r.stdout
        em = parse_manifest(Path(ep + ".xsp").read_bytes())
        assert em["n"] == 0 and em["orig"] == 0 and em["whole"] == hashlib.sha256(b"").digest()
        r = run(exe, "verify", ep)
        assert r.returncode == 0 and "VERIFY PASS" in r.stdout
        eo = tmp / "empty_out.bin"
        r = run(exe, "join", ep, eo)
        assert r.returncode == 0 and eo.read_bytes() == b""
        print("PASS empty file: 0 parts, verify+join PASS")

        # Invalid CLI part sizes.
        for bad_ps in ("0", "-5", "abc", "12abc", str((1 << 40) + 1)):
            r = run(exe, "split", src, bad_ps, str(tmp / "badp"))
            assert r.returncode != 0, bad_ps
        print("PASS invalid part_size values rejected")
    print("ALL SPLIT TESTS PASS")


if __name__ == "__main__":
    main()
