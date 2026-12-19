"""Diff/delta tests for tools/xeno_vdiff.c against xeno_cdc stores (XCM1).

Builds two revisions in one store, checks the changed-range report and the XDF1
patch layout, applies the patch back to B bit-exactly, and checks every reject
path (corrupted store chunk, corrupted/truncated patch, wrong base manifest).
Then exercises the three-way merge: disjoint edits, one-sided change,
identical both-sided change, a real conflict (and --prefer), and a
diff/apply round-trip from the merged manifest.
"""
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


def parse_manifest(path: Path):
    data = path.read_bytes()
    assert data[:4] == b"XCM1"
    ver, flags, n, res = struct.unpack_from("<4I", data, 4)
    orig = struct.unpack_from("<Q", data, 20)[0]
    assert ver == 1 and flags == 0 and res == 0
    assert len(data) == 60 + 32 * n
    return dict(n=n, orig=orig, whole=data[28:60],
                hashes=[data[60 + 32 * i:92 + 32 * i] for i in range(n)])


def parse_patch(path: Path):
    data = path.read_bytes()
    assert data[:4] == b"XDF1"
    ver, flags, nops, res = struct.unpack_from("<4I", data, 4)
    a_size, b_size = struct.unpack_from("<QQ", data, 20)
    sha_b = data[36:68]
    assert ver == 1 and flags == 0 and res == 0
    assert len(data) == 68 + 56 * nops
    ops = []
    for i in range(nops):
        kind, res2, off_a, ln = struct.unpack_from("<IIQQ", data, 68 + 56 * i)
        h = data[68 + 56 * i + 24:68 + 56 * i + 56]
        assert res2 == 0
        ops.append(dict(kind=kind, off_a=off_a, len=ln, hash=h))
    return dict(nops=nops, a_size=a_size, b_size=b_size, sha_b=sha_b, ops=ops)


def main():
    exe = Path(sys.argv[1]).resolve()
    cdc = exe.with_name(exe.name.replace("xeno_vdiff", "xeno_cdc", 1))
    assert cdc.exists(), cdc
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        store = tmp / "store"
        rng = random.Random(20261219)
        base = (b"xeno vdiff line of structured text\n" * 8000
                + rng.randbytes(40000))[:360000]
        rev1 = tmp / "rev1.bin"
        rev1.write_bytes(base)
        # Small edit in the middle + an insertion: unchanged chunks must shift.
        cut = 150000
        rev2_bytes = base[:cut] + b"INSERTED-REGION-" * 200 + base[cut + 500:]
        rev2_bytes = rev2_bytes[:cut + 1000] + b"EDIT" + rev2_bytes[cut + 1004:]
        rev2 = tmp / "rev2.bin"
        rev2.write_bytes(rev2_bytes)

        m1, m2 = tmp / "rev1.xcm", tmp / "rev2.xcm"
        for f, m in ((rev1, m1), (rev2, m2)):
            r = run(cdc, "add", store, f, m)
            assert r.returncode == 0 and "ADD PASS" in r.stdout
        man1, man2 = parse_manifest(m1), parse_manifest(m2)

        patch = tmp / "rev2.xdf"
        r = run(exe, "diff", store, m1, m2, "--patch", patch)
        assert r.returncode == 0 and "DIFF PASS" in r.stdout
        p = parse_patch(patch)
        assert p["a_size"] == man1["orig"] and p["b_size"] == man2["orig"]
        assert p["sha_b"] == man2["whole"]
        data_ops = [o for o in p["ops"] if o["kind"] == 1]
        copy_ops = [o for o in p["ops"] if o["kind"] == 0]
        assert data_ops and copy_ops
        # Ops cover B in order.
        covered = sum(o["len"] for o in p["ops"])
        assert covered == man2["orig"]
        # Only a few chunks changed; the patch is a small fraction of B.
        assert len(data_ops) <= 8, len(data_ops)
        assert patch.stat().st_size < man2["orig"] // 10
        # B-only chunks are exactly the data ops (each hash is absent from A).
        a_hashes = set(man1["hashes"])
        for o in data_ops:
            assert o["hash"] not in a_hashes
        print(f"PASS patch: {p['nops']} ops, {len(data_ops)} data chunks "
              f"({sum(o['len'] for o in data_ops)} B), {patch.stat().st_size} B total")

        out = tmp / "rev2.out"
        r = run(exe, "apply", store, m1, patch, out)
        assert r.returncode == 0 and "APPLY PASS" in r.stdout
        assert out.read_bytes() == rev2_bytes, "rebuilt B differs"
        print("PASS apply: rebuilt B bit-exact")

        # Same file: no data ops, patch still applies.
        same = tmp / "same.xdf"
        r = run(exe, "diff", store, m1, m1, "--patch", same)
        assert r.returncode == 0
        ps = parse_patch(same)
        assert all(o["kind"] == 0 for o in ps["ops"])
        r = run(exe, "apply", store, m1, same, tmp / "same.out")
        assert r.returncode == 0 and (tmp / "same.out").read_bytes() == base
        print("PASS identical revisions: all-copy patch, apply bit-exact")

        # Wrong base manifest (B used as A) rejected.
        r = run(exe, "apply", store, m2, patch, tmp / "wrong.out")
        assert r.returncode != 0
        assert not (tmp / "wrong.out").exists()

        # Corrupted patch: a data chunk hash flipped.
        blob = bytearray(patch.read_bytes())
        off = 68 + next(i for i, o in enumerate(p["ops"]) if o["kind"] == 1) * 56 + 24
        blob[off] ^= 0x01
        bad = tmp / "bad.xdf"
        bad.write_bytes(bytes(blob))
        r = run(exe, "apply", store, m1, bad, tmp / "bad.out")
        assert r.returncode != 0 and not (tmp / "bad.out").exists()

        # Truncated patch and inflated op count.
        (tmp / "trunc.xdf").write_bytes(patch.read_bytes()[:-7])
        r = run(exe, "apply", store, m1, tmp / "trunc.xdf", tmp / "trunc.out")
        assert r.returncode != 0
        blob = bytearray(patch.read_bytes())
        struct.pack_into("<I", blob, 12, p["nops"] + 1)
        (tmp / "infl.xdf").write_bytes(bytes(blob))
        r = run(exe, "apply", store, m1, tmp / "infl.xdf", tmp / "infl.out")
        assert r.returncode != 0
        print("PASS corrupted/truncated/wrong-base patches rejected, nothing written")

        # Corrupted store chunk: apply must refuse.
        victim = man1["hashes"][0]
        vpath = store / victim.hex()
        saved = vpath.read_bytes()
        vpath.write_bytes(bytes([saved[0] ^ 0xFF]) + saved[1:])
        r = run(exe, "apply", store, m1, patch, tmp / "corr.out")
        assert r.returncode != 0 and not (tmp / "corr.out").exists()
        vpath.write_bytes(saved)
        print("PASS corrupted store chunk rejected by SHA-256")

        # --- three-way merge (diff3 over chunk hashes) ---
        def edit(src, off, new):
            return src[:off] + new + src[off + len(new):]

        def manifest_bytes(man):
            return b"".join((store / h.hex()).read_bytes() for h in man["hashes"])

        base2 = (rng.randbytes(150000) + b"anchor text " * 4000
                 + rng.randbytes(200000))
        ours_edit = b"OURS-EDIT-" * 40
        theirs_edit = b"THEIRS-EDIT-" * 30
        o2 = edit(base2, 100000, ours_edit)
        t2 = edit(base2, 300000, theirs_edit)
        expect2 = edit(edit(base2, 100000, ours_edit), 300000, theirs_edit)
        mbase, mours, mtheirs = tmp / "b.xcm", tmp / "o.xcm", tmp / "t.xcm"
        rev = tmp / "rev.bin"
        for content, man in ((base2, mbase), (o2, mours), (t2, mtheirs)):
            rev.write_bytes(content)
            r = run(cdc, "add", store, rev, man)
            assert r.returncode == 0 and "ADD PASS" in r.stdout

        merged_m = tmp / "merged.xcm"
        r = run(exe, "merge", store, mbase, mours, mtheirs, merged_m)
        assert r.returncode == 0 and "MERGE PASS" in r.stdout and "CONFLICT" not in r.stdout
        mm = parse_manifest(merged_m)
        assert mm["orig"] == len(expect2)
        assert mm["whole"] == hashlib.sha256(expect2).digest()
        assert manifest_bytes(mm) == expect2
        print("PASS 3-way merge: both disjoint edits applied, whole hash honest")

        r = run(exe, "merge", store, mbase, mbase, mtheirs, tmp / "m_t.xcm")
        assert r.returncode == 0 and manifest_bytes(parse_manifest(tmp / "m_t.xcm")) == t2
        r = run(exe, "merge", store, mbase, mours, mours, tmp / "m_same.xcm")
        assert r.returncode == 0 and manifest_bytes(parse_manifest(tmp / "m_same.xcm")) == o2
        print("PASS merge: one-sided change and identical both-sided change")

        # Real conflict: the same region changed differently on both sides.
        o3 = edit(base2, 100000, b"CONFLICTING-OURS-" * 25)
        p3 = tmp / "o3.bin"
        p3.write_bytes(o3)
        m3 = tmp / "o3.xcm"
        r = run(cdc, "add", store, p3, m3)
        assert r.returncode == 0 and "ADD PASS" in r.stdout
        conf_m = tmp / "conf.xcm"
        r = run(exe, "merge", store, mbase, mours, m3, conf_m)
        assert r.returncode != 0 and "MERGE CONFLICT" in r.stdout and "CONFLICT base" in r.stdout
        assert not conf_m.exists()
        r = run(exe, "merge", store, mbase, mours, m3, conf_m, "--prefer", "ours")
        assert r.returncode == 0 and "MERGE PASS" in r.stdout and "resolved to ours" in r.stdout
        assert manifest_bytes(parse_manifest(conf_m)) == o2
        print("PASS merge conflict detected (nothing written) and --prefer ours resolves")

        # The merged manifest is a first-class XCM1 revision: diff + apply.
        mpatch = tmp / "merged.xdf"
        r = run(exe, "diff", store, mbase, merged_m, "--patch", mpatch)
        assert r.returncode == 0 and "DIFF PASS" in r.stdout
        mout = tmp / "merged.out"
        r = run(exe, "apply", store, mbase, mpatch, mout)
        assert r.returncode == 0 and "APPLY PASS" in r.stdout
        assert mout.read_bytes() == expect2
        print("PASS merged manifest round-trips through diff/apply")
    print("ALL VDIFF TESTS PASS")


if __name__ == "__main__":
    main()
