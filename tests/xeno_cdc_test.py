"""Content-defined chunking + dedup store tests for tools/xeno_cdc.c (XCM1)."""
import hashlib
import random
import json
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


def parse_manifest(path: Path):
    data = path.read_bytes()
    assert data[:4] == b"XCM1"
    ver, flags, n, res = struct.unpack_from("<4I", data, 4)
    orig = struct.unpack_from("<Q", data, 20)[0]
    whole = data[28:60]
    assert ver == 1 and flags == 0 and res == 0
    assert len(data) == 60 + 32 * n
    hashes = [data[60 + 32 * i:92 + 32 * i] for i in range(n)]
    return dict(n=n, orig=orig, whole=whole, hashes=hashes, raw=data)


def add_stats(stdout: str):
    m = re.search(r"in (\d+) chunks \((\d+) new = (\d+) bytes, (\d+) duplicate\)", stdout)
    assert m, stdout
    return tuple(int(x) for x in m.groups())


def main():
    exe = sys.argv[1]
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        store = tmp / "store"
        rng = random.Random(20261218)
        rev1 = b"".join([
            (b"xeno-cdc-weights-pattern-" * 3000)[:60000],
            rng.randbytes(80000),
            b"".join(struct.pack("<H", ((i * 37) ^ (i >> 3)) & 0xFFFF) for i in range(30000)),
            rng.randbytes(90000),
            (b"revision tail shared content\n" * 2500)[:70000],
        ])
        rev2 = (rev1[:100000] + rng.randbytes(1234) + rev1[100000:305000]
                + b"EDIT" * 400 + rev1[306600:])
        f1, f2 = tmp / "rev1.bin", tmp / "rev2.bin"
        f1.write_bytes(rev1)
        f2.write_bytes(rev2)
        m1p, m2p = tmp / "rev1.xcm", tmp / "rev2.xcm"

        r = run(exe, "add", store, f1, m1p)
        assert r.returncode == 0 and "ADD PASS" in r.stdout
        total, new, newb, dup = add_stats(r.stdout)
        m1 = parse_manifest(m1p)
        assert total == m1["n"] and new == total and dup == 0 and newb == len(rev1)
        assert m1["orig"] == len(rev1) and m1["whole"] == hashlib.sha256(rev1).digest()
        files = sorted(p.name for p in store.iterdir())
        assert len(files) == m1["n"]
        assert all(re.fullmatch(r"[0-9a-f]{64}", n) for n in files)
        print(f"parsed XCM1 rev1: {m1['n']} chunks, store has {len(files)} chunk files")

        o1 = tmp / "out1.bin"
        r = run(exe, "get", store, m1p, o1)
        assert r.returncode == 0 and "GET PASS" in r.stdout
        assert o1.read_bytes() == rev1
        print("PASS rev1 restore bit-exact")

        r = run(exe, "add", store, f2, m2p)
        assert r.returncode == 0 and "ADD PASS" in r.stdout
        t2, new2, newb2, dup2 = add_stats(r.stdout)
        m2 = parse_manifest(m2p)
        assert t2 == m2["n"] and new2 + dup2 == t2 and m2["orig"] == len(rev2)
        assert dup2 > 0 and newb2 < len(rev2) * 0.4, (t2, new2, newb2, dup2, len(rev2))
        o2 = tmp / "out2.bin"
        r = run(exe, "get", store, m2p, o2)
        assert r.returncode == 0 and "GET PASS" in r.stdout
        assert o2.read_bytes() == rev2
        print(f"PASS rev2 dedup: {t2} chunks, {new2} new ({newb2} B), {dup2} duplicates of {len(rev2)} B; restore exact")

        m1b = tmp / "rev1b.xcm"
        r = run(exe, "add", store, f1, m1b)
        assert r.returncode == 0 and "ADD PASS" in r.stdout
        tb, newb, newbytes, dupb = add_stats(r.stdout)
        assert newb == 0 and newbytes == 0 and dupb == m1["n"]
        print(f"PASS re-add rev1: 0 new chunks, {dupb} duplicates reused")

        # Choose a chunk shared between rev1 and rev2.
        shared = [h for h in m1["hashes"] if h in set(m2["hashes"])]
        assert shared, "no shared chunk between revisions"
        hv = shared[0]
        cp = store / hv.hex()
        good = cp.read_bytes()
        bad = bytearray(good)
        bad[10 % len(bad)] ^= 0x80
        cp.write_bytes(bytes(bad))
        bad_out = tmp / "bad_out2.bin"
        r = run(exe, "get", store, m2p, bad_out)
        assert r.returncode != 0 and "SHA-256 mismatch" in r.stderr and not bad_out.exists()
        print("PASS corrupted store chunk rejected by SHA-256, nothing written")
        cp.write_bytes(good)
        r = run(exe, "get", store, m2p, o2)
        assert r.returncode == 0 and o2.read_bytes() == rev2
        print("PASS restored chunk -> rev2 restore passes again")

        # Zero-length chunk file rejected.
        cp.write_bytes(b"")
        r = run(exe, "get", store, m2p, bad_out)
        assert r.returncode != 0 and "chunk size out of bounds" in r.stderr and not bad_out.exists()
        cp.write_bytes(good)
        print("PASS zero-length store chunk rejected")

        # Missing chunk.
        cp.unlink()
        r = run(exe, "get", store, m2p, bad_out)
        assert r.returncode != 0 and "missing chunk" in r.stderr and not bad_out.exists()
        cp.write_bytes(good)
        print("PASS missing store chunk rejected, nothing written")

        # verify-store: the store audits itself against its own names.
        r = run(exe, "verify-store", store)
        assert r.returncode == 0 and "VERIFY-STORE PASS" in r.stdout
        n_files = len([p for p in store.iterdir() if p.is_file()])
        assert f"{n_files} chunk(s)" in r.stdout, r.stdout
        cp.write_bytes(bytes(bad))
        r = run(exe, "verify-store", store)
        assert r.returncode != 0 and "VERIFY-STORE FAIL" in r.stdout
        assert "corrupt chunk" in r.stderr and hv.hex() in r.stderr
        r = run(exe, "verify-store", store, "--json")
        j = json.loads(next(ln for ln in r.stdout.splitlines() if ln.startswith("{")))
        assert j["corrupt"] == 1 and j["chunks"] == n_files
        cp.write_bytes(good)
        assert run(exe, "verify-store", store).returncode == 0
        print("PASS verify-store: clean store passes, one corrupted chunk named and rejected")

        # Hostile manifests based on rev1 manifest.
        raw = m1["raw"]
        hostile = []
        h = bytearray(raw); h[0:4] = b"XCM0"
        hostile.append(("bad magic", bytes(h), False))
        h = bytearray(raw); struct.pack_into("<I", h, 8, 1)
        hostile.append(("nonzero flags", bytes(h), False))
        h = bytearray(raw); struct.pack_into("<I", h, 12, m1["n"] + 1)
        hostile.append(("n_chunks inflated", bytes(h), False))
        h = bytearray(raw); struct.pack_into("<I", h, 12, 0xFFFFFFFF)
        hostile.append(("huge n_chunks", bytes(h), False))
        hostile.append(("manifest truncated", raw[:-5], False))
        h = bytearray(raw); struct.pack_into("<Q", h, 20, len(rev1) + 1)
        hostile.append(("orig_size + 1", bytes(h), True))
        h = bytearray(raw); struct.pack_into("<I", h, 12, 0)
        hostile.append(("n_chunks 0 with orig>0", bytes(h), False))
        h = bytearray(raw); h[28] ^= 0x01
        hostile.append(("whole sha flipped", bytes(h), True))
        h = bytearray(raw); h[60] ^= 0x01
        hostile.append(("first chunk hash unknown", bytes(h), True))
        badm = tmp / "hostile.xcm"
        for label, blob, reads_chunks in hostile:
            badm.write_bytes(blob)
            o = tmp / "hostile_out.bin"
            if o.exists():
                o.unlink()
            r = run(exe, "get", store, badm, o)
            assert r.returncode != 0, label
            assert not o.exists(), label
            print(f"PASS hostile manifest rejected: {label}")

        # Empty file roundtrip.
        e = tmp / "empty.bin"; e.write_bytes(b"")
        em = tmp / "empty.xcm"
        r = run(exe, "add", store, e, em)
        assert r.returncode == 0 and "ADD PASS" in r.stdout
        emj = parse_manifest(em)
        assert emj["n"] == 0 and emj["orig"] == 0 and emj["whole"] == hashlib.sha256(b"").digest()
        eo = tmp / "empty_out.bin"
        r = run(exe, "get", store, em, eo)
        assert r.returncode == 0 and "GET PASS" in r.stdout and eo.read_bytes() == b""
        print("PASS empty file: 0 chunks, manifest 60 B, restore empty")
    print("ALL CDC TESTS PASS")


if __name__ == "__main__":
    main()
