"""Garbage-collector tests for tools/xeno_gc.c against xeno_cdc stores (XCM1)."""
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
    assert ver == 1 and flags == 0 and res == 0
    assert len(data) == 60 + 32 * n
    hashes = [data[60 + 32 * i:92 + 32 * i] for i in range(n)]
    return dict(n=n, orig=orig, hashes=hashes)


def chunk_files(store: Path):
    return {p.name for p in store.iterdir()
            if p.is_file() and re.fullmatch(r"[0-9a-f]{64}", p.name)}


def main():
    gc_exe = Path(sys.argv[1]).resolve()
    cdc_exe = gc_exe.with_name(gc_exe.name.replace("xeno_gc", "xeno_cdc", 1))
    assert cdc_exe.exists(), cdc_exe
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        store = tmp / "store"
        rng = random.Random(20261218)
        rev1 = b"".join([(b"xeno-gc-pattern-" * 200)[:2400], rng.randbytes(70000),
                         b"".join(struct.pack("<H", (i * 21) & 0xFFFF) for i in range(20000)),
                         rng.randbytes(46000)])
        rev2 = (rev1[:60000] + rng.randbytes(777) + rev1[60000:120000]
                + b"EDIT" * 100 + rev1[120000 + 400:])
        junk = rng.randbytes(90000)
        f1, f2, fj = tmp / "rev1.bin", tmp / "rev2.bin", tmp / "junk.bin"
        f1.write_bytes(rev1); f2.write_bytes(rev2); fj.write_bytes(junk)
        m1, m2, mj = tmp / "rev1.xcm", tmp / "rev2.xcm", tmp / "junk.xcm"

        for f, m in ((f1, m1), (f2, m2), (fj, mj)):
            r = run(cdc_exe, "add", store, f, m)
            assert r.returncode == 0 and "ADD PASS" in r.stdout
        j1, j2, jj = parse_manifest(m1), parse_manifest(m2), parse_manifest(mj)
        refs2 = {h.hex() for h in j2["hashes"]}
        refs1 = {h.hex() for h in j1["hashes"]}
        all_added = refs1 | refs2 | {h.hex() for h in jj["hashes"]}
        assert chunk_files(store) == all_added
        # Non-chunk entries that gc must ignore and never delete.
        keep = store / "keep.txt"
        keep.write_text("not a chunk", encoding="utf-8")
        sub = store / "sub"
        sub.mkdir()
        (sub / "nested.bin").write_bytes(b"nested")
        print(f"store: {len(all_added)} chunks from rev1={len(refs1)} rev2={len(refs2)} junk={len(jj['hashes'])}")

        expected_unref = all_added - refs2
        assert expected_unref, "junk + rev1-unique chunks should be unreferenced wrt rev2"
        r = run(gc_exe, store, m2)
        assert r.returncode == 0 and "GC PASS" in r.stdout
        m = re.search(r"unreferenced (\d+) \((\d+) bytes\) \[dry-run\]", r.stdout)
        assert m and int(m.group(1)) == len(expected_unref), (r.stdout, len(expected_unref))
        assert chunk_files(store) == all_added and keep.exists() and (sub / "nested.bin").exists()
        r = run(gc_exe, "--json", store, m2)
        j = json.loads(next(ln for ln in r.stdout.splitlines() if ln.startswith("{")))
        assert j["tool"] == "gc" and j["delete"] is False
        assert j["unreferenced"] == len(expected_unref) and j["chunks"] == len(all_added)
        print(f"PASS dry-run marks {len(expected_unref)} unreferenced chunks, deletes nothing")

        # Invalid/truncated manifest aborts before deleting anything.
        bad = tmp / "bad.xcm"
        bad.write_bytes(m2.read_bytes()[:-5])
        r = run(gc_exe, "--delete", store, m2, bad)
        assert r.returncode != 0 and chunk_files(store) == all_added
        bad.write_bytes(b"XCM0" + m2.read_bytes()[4:])
        r = run(gc_exe, "--delete", store, bad)
        assert r.returncode != 0 and chunk_files(store) == all_added
        # No manifests at all -> refuse.
        r = run(gc_exe, "--delete", store)
        assert r.returncode != 0 and chunk_files(store) == all_added
        print("PASS invalid manifests and no-manifest invocation refused, store untouched")

        # Real deletion with rev2 (+ duplicate manifest) as roots.
        r = run(gc_exe, "--delete", store, m2, m2)
        assert r.returncode == 0 and "DELETE PASS" in r.stdout
        m = re.search(r"removed (\d+) unreferenced \((\d+) bytes\)", r.stdout)
        assert m and int(m.group(1)) == len(expected_unref), r.stdout
        assert chunk_files(store) == refs2
        assert keep.read_text(encoding="utf-8") == "not a chunk"
        assert (sub / "nested.bin").read_bytes() == b"nested"
        print(f"PASS --delete removed {len(expected_unref)} chunks, kept refs + non-chunk entries")

        out2 = tmp / "out2.bin"
        r = run(cdc_exe, "get", store, m2, out2)
        assert r.returncode == 0 and "GET PASS" in r.stdout and out2.read_bytes() == rev2
        print("PASS rev2 still restores bit-exact after GC")

        r = run(gc_exe, "--delete", store, m2)
        assert r.returncode == 0 and "removed 0 unreferenced" in r.stdout
        print("PASS second GC is a no-op")

        # Rewind to rev1: adds its unique chunks back; restoring rev1 works.
        r = run(cdc_exe, "add", store, f1, tmp / "rev1b.xcm")
        assert r.returncode == 0
        out1 = tmp / "out1.bin"
        r = run(cdc_exe, "get", store, tmp / "rev1b.xcm", out1)
        assert r.returncode == 0 and out1.read_bytes() == rev1
        assert chunk_files(store) == refs2 | refs1
        # GC with all three manifests keeps everything.
        r = run(gc_exe, "--delete", store, m2, tmp / "rev1b.xcm", mj)
        assert r.returncode == 0 and "removed 0 unreferenced" in r.stdout
        assert chunk_files(store) == refs2 | refs1
        print("PASS re-added rev1 chunks restored; union of manifests GC keeps all")

        # Unknown option and missing store directory.
        r = run(gc_exe, "--bogus", store, m2)
        assert r.returncode != 0
        r = run(gc_exe, tmp / "no_such_store", m2)
        assert r.returncode != 0
        print("PASS unknown option and missing store rejected")
    print("ALL GC TESTS PASS")


if __name__ == "__main__":
    main()
