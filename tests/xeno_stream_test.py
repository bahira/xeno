"""Seekable block stream tests for tools/xeno_stream.c.

Encodes mixed data in 64 KiB blocks, decodes bit-exact, extracts arbitrary
ranges reading only covering blocks, survives corruption outside the requested
range but refuses a corrupted block, and rejects hostile headers/indexes.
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


def parse_xbs(data: bytes):
    assert data[:4] == b"XBS1"
    ver, flags, bs, nb, res = struct.unpack_from("<5I", data, 4)
    orig, idx_off, idx_bytes = struct.unpack_from("<3Q", data, 24)
    sha = data[48:80]
    assert ver == 1 and flags == 0 and res == 0
    assert idx_bytes == nb * 80 and idx_off + idx_bytes == len(data)
    ents = []
    for i in range(nb):
        off = idx_off + i * 80
        so, sl, rl, shs, shr = struct.unpack_from("<QII32s32s", data, off)
        ents.append(dict(off=so, slen=sl, rlen=rl, sha_stored=shs, sha_raw=shr))
    return dict(bs=bs, nb=nb, orig=orig, idx_off=idx_off, sha=sha), ents


def main():
    exe = sys.argv[1]
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        rng = random.Random(20261218)
        text = (b"the self-verifying stream keeps every block independently sealed. " * 1400)[:90000]
        noise = rng.randbytes(70000)
        weights = b"".join(struct.pack("<H", ((i * 131) ^ (i >> 5)) & 0xFFFF) for i in range(60000))
        original = text + noise + weights  # 250000 bytes
        src = tmp / "mixed.bin"
        src.write_bytes(original)
        arch = tmp / "mixed.xbs"

        r = run(exe, "encode", src, arch, 65536)
        assert r.returncode == 0 and "ENCODE PASS" in r.stdout
        data = arch.read_bytes()
        hdr, ents = parse_xbs(data)
        nb = (len(original) + 65536 - 1) // 65536
        assert hdr["orig"] == len(original) and hdr["nb"] == nb and hdr["bs"] == 65536
        assert hdr["sha"] == hashlib.sha256(original).digest()
        assert all(e["rlen"] == min(65536, len(original) - i * 65536)
                   for i, e in enumerate(ents))
        assert sum(e["slen"] for e in ents) + 80 + 80 * hdr["nb"] == len(data)
        print(f"parsed XBS1: {hdr['nb']} blocks, index at {hdr['idx_off']}, "
              f"file {len(data)} bytes, sha_orig matches hashlib")

        r = run(exe, "info", arch)
        assert r.returncode == 0 and "INFO PASS" in r.stdout

        out = tmp / "decoded.bin"
        r = run(exe, "decode", arch, out)
        assert r.returncode == 0 and "DECODE PASS" in r.stdout
        assert out.read_bytes() == original
        print(f"PASS full decode bit-exact ({nb}/{nb} blocks, whole-file SHA-256 OK)")

        cases = [
            (0, 1, 1),
            (65000, 9000, 2),          # crosses block 0 -> block 1
            (131000, 50000, 2),        # block 2 -> block 3
            (len(original) - 10, 10, 1),
            (len(original), 0, 0),     # empty range at EOF
        ]
        for n, (off, ln, want_blocks) in enumerate(cases):
            o = tmp / f"range_{n}.bin"
            r = run(exe, "extract", arch, o, off, ln)
            assert r.returncode == 0 and "EXTRACT PASS" in r.stdout
            assert o.read_bytes() == original[off:off + ln], (off, ln)
            assert f"read {want_blocks} blocks of {nb}" in r.stdout, r.stdout
            print(f"PASS extract [{off},+{ln}) bit-exact reading {want_blocks} block(s)")

        # Out-of-range request rejected, no output.
        bad_o = tmp / "outside.bin"
        r = run(exe, "extract", arch, bad_o, len(original) - 5, 10)
        assert r.returncode != 0 and not bad_o.exists()

        # Corrupt one byte inside payload of block 1.
        bad = bytearray(data)
        e1 = ents[1]
        bad[e1["off"] + 17] ^= 0x40
        corrupt = tmp / "corrupt.xbs"
        corrupt.write_bytes(bytes(bad))
        out_bad = tmp / "should_not_exist.bin"
        r = run(exe, "decode", corrupt, out_bad)
        assert r.returncode != 0 and not out_bad.exists()
        assert "SHA-256 mismatch" in r.stderr or "SHA-256 mismatch" in r.stdout
        out_bad2 = tmp / "should_not_exist2.bin"
        r = run(exe, "extract", corrupt, out_bad2, 65536 + 100, 200)
        assert r.returncode != 0 and not out_bad2.exists()
        good = tmp / "block0_still_ok.bin"
        r = run(exe, "extract", corrupt, good, 0, 1000)
        assert r.returncode == 0 and good.read_bytes() == original[:1000]
        print("PASS corrupted block 1 detected (stored SHA-256); block 0 still extracts")

        # Exact in-stream search, including across block boundaries.
        sdata = bytearray((text * 3)[:200000])
        marks = [(1000, b"MARKER-ALPHA-0123"),
                 (65530, b"MARKER-BETA-4567"),   # straddles the 65536 boundary
                 (199000, b"MARKER-GAMMA-89")]
        for off, mk in marks:
            sdata[off:off + len(mk)] = mk
        ssrc = tmp / "search.bin"
        ssrc.write_bytes(bytes(sdata))
        sarch = tmp / "search.xbs"
        r = run(exe, "encode", ssrc, sarch, 65536)
        assert r.returncode == 0
        for off, mk in marks:
            r = run(exe, "search", sarch, mk.decode())
            assert r.returncode == 0 and "SEARCH PASS" in r.stdout
            assert f"first match at offset {off}" in r.stdout, (off, r.stdout)
            r = run(exe, "search", sarch, mk.decode(), "--count")
            assert r.returncode == 0 and "1 match(es)" in r.stdout
        print("PASS search: unique needles found at 1000, 65530 (cross-block), 199000; count = 1")
        # A repeated marker is counted twice.
        dup = bytearray(sdata)
        dup[50000:50000 + len(marks[0][1])] = marks[0][1]
        dsrc = tmp / "dup.bin"
        dsrc.write_bytes(bytes(dup))
        darch = tmp / "dup.xbs"
        assert run(exe, "encode", dsrc, darch, 65536).returncode == 0
        r = run(exe, "search", darch, marks[0][1].decode(), "--count")
        assert r.returncode == 0 and "2 match(es)" in r.stdout
        # Negative and hostile cases.
        r = run(exe, "search", sarch, "NEVER-PRESENT-XYZ")
        assert r.returncode == 0 and "no match" in r.stdout
        r = run(exe, "search", sarch, "")
        assert r.returncode != 0
        r = run(exe, "search", sarch, "x" * 2000)
        assert r.returncode != 0
        sbad = bytearray(sarch.read_bytes())
        shdr, sents = parse_xbs(bytes(sbad))
        sbad[sents[1]["off"] + 5] ^= 0x10
        sbadf = tmp / "search_bad.xbs"
        sbadf.write_bytes(bytes(sbad))
        r = run(exe, "search", sbadf, marks[2][1].decode())
        assert r.returncode != 0
        print("PASS search: duplicate counted twice; absent needle, empty/oversized needle, corrupted block rejected")

        # Bottom-k sketch filter: same answers, far fewer blocks decoded.
        sidx = tmp / "search.skt"
        r = run(exe, "sketch", sarch, sidx)
        assert r.returncode == 0 and "SKETCH PASS" in r.stdout
        for off, mk in marks:
            r = run(exe, "search", sarch, mk.decode(), "--sketch", sidx)
            assert r.returncode == 0 and f"first match at offset {off}" in r.stdout, (off, r.stdout)
            r = run(exe, "search", sarch, mk.decode(), "--sketch", sidx, "--json")
            assert r.returncode == 0
            import json
            j = json.loads(next(ln for ln in r.stdout.splitlines() if ln.startswith("{")))
            assert j["filtered"] is True and j["matches"] >= 1 and j["first"] == off
        r = run(exe, "search", sarch, "NEVER-PRESENT-XYZ", "--sketch", sidx)
        assert r.returncode == 0 and "no match" in r.stdout
        decoded, skipped, total = map(int, __import__("re").search(
            r"decoded (\d+) block\(s\), skipped (\d+)/(\d+)", r.stdout).group(1, 2, 3))
        shdr_nb = parse_xbs(sarch.read_bytes())[0]["nb"]
        assert total == shdr_nb and skipped == total, (skipped, total)
        print("PASS sketch filter: all %d blocks skipped for an absent needle, 0 decoded" % total)

        # Multi-needle Aho-Corasick: one pass, same first offsets as the
        # single-needle search, including a cross-block needle, a needle that
        # is a suffix of another (fail-chain output), and an absent one.
        needles = [marks[0][1], marks[1][1], marks[2][1], b"NEVER-PRESENT-XYZ", b"ALPHA"]
        want_first = [1000, 65530, 199000, None, 1007]
        nfile = tmp / "needles.txt"
        nfile.write_bytes(b"\n".join(needles) + b"\n")
        r = run(exe, "search", sarch, "--needles", nfile)
        assert r.returncode == 0 and "MSEARCH PASS" in r.stdout
        for i, (nd, wf) in enumerate(zip(needles, want_first)):
            if wf is None:
                assert f"needle {i} ({len(nd)} B): never" in r.stdout, (i, r.stdout)
            else:
                assert f"needle {i} ({len(nd)} B): first at {wf}," in r.stdout, (i, r.stdout)
        r = run(exe, "search", sarch, "--needles", nfile, "--json")
        assert r.returncode == 0
        j = json.loads(next(ln for ln in r.stdout.splitlines() if ln.startswith("{")))
        assert j["needles"] == len(needles) and j["found"] == sum(w is not None for w in want_first)
        assert [p["first"] for p in j["patterns"]] == want_first
        print("PASS multi-needle search: one pass, exact first offsets, absent needle never")
        # Zero false negatives under fuzz: the filtered first match is the
        # unfiltered first match, for many random substrings of the data.
        for _ in range(60):
            off = rng.randrange(0, len(original) - 64)
            nlen = rng.randrange(8, 40)
            nd = original[off:off + nlen]
            if any(c == 0 or c > 127 for c in nd):
                continue
            a = run(exe, "search", sarch, nd.decode("latin-1"))
            b = run(exe, "search", sarch, nd.decode("latin-1"), "--sketch", sidx)
            assert a.returncode == b.returncode == 0
            assert ("first match at offset" in a.stdout) == ("first match at offset" in b.stdout)
            if "first match at offset" in a.stdout:
                fa = int(__import__("re").search(r"first match at offset (\d+)", a.stdout).group(1))
                fb = int(__import__("re").search(r"first match at offset (\d+)", b.stdout).group(1))
                assert fa == fb, (off, nlen, fa, fb)
        print("PASS 60 random substrings: sketch filter returns the same first match")
        # Sidecar bound to its stream and integrity-checked.
        didx = tmp / "dup.skt"
        assert run(exe, "sketch", darch, didx).returncode == 0
        r = run(exe, "search", sarch, marks[0][1].decode(), "--sketch", didx)
        assert r.returncode != 0 and "does not match" in r.stderr
        sk_bad = bytearray(sidx.read_bytes())
        sk_bad[-40] ^= 0x01
        skbadf = tmp / "search_bad.skt"
        skbadf.write_bytes(bytes(sk_bad))
        r = run(exe, "search", sarch, marks[0][1].decode(), "--sketch", skbadf)
        assert r.returncode != 0 and "SHA-256 mismatch" in r.stderr
        print("PASS sketch index: wrong stream rejected, corrupted index rejected")

        # Resumable encode: a stopped encode resumes to the exact same bytes.
        ref = tmp / "resume_ref.xbs"
        assert run(exe, "encode", src, ref, 65536).returncode == 0
        rr = tmp / "resume_out.xbs"
        r = run(exe, "encode", src, rr, 65536, "--stop-after", 2)
        assert r.returncode == 0 and "ENCODE PARTIAL" in r.stdout
        assert not rr.exists() and (tmp / "resume_out.xbs.part").exists()
        assert (tmp / "resume_out.xbs.part.idx").exists()
        r = run(exe, "encode", src, rr, 65536, "--resume")
        assert r.returncode == 0 and "ENCODE PASS" in r.stdout
        assert "resuming at block 2" in r.stdout
        assert rr.read_bytes() == ref.read_bytes()
        assert not (tmp / "resume_out.xbs.part").exists()
        assert not (tmp / "resume_out.xbs.part.idx").exists()
        print("PASS resume: stopped at block 2 then resumed to byte-identical output")
        # A corrupted partial payload is refused, never silently reused.
        rr2 = tmp / "resume_bad.xbs"
        run(exe, "encode", src, rr2, 65536, "--stop-after", 2)
        pp = tmp / "resume_bad.xbs.part"
        bb = bytearray(pp.read_bytes())
        bb[100] ^= 0xFF
        pp.write_bytes(bytes(bb))
        r = run(exe, "encode", src, rr2, 65536, "--resume")
        assert r.returncode != 0 and "corrupt" in r.stderr
        # A different input of the same size is refused too.
        rr3 = tmp / "resume_other.xbs"
        run(exe, "encode", src, rr3, 65536, "--stop-after", 2)
        other = tmp / "other.bin"
        other.write_bytes(original[::-1])
        r = run(exe, "encode", other, rr3, 65536, "--resume")
        assert r.returncode != 0 and "does not match the input" in r.stderr, (r.returncode, r.stdout, r.stderr)
        print("PASS resume: corrupted payload and changed input both refused")

        # Append: extend the stream without recompressing the existing blocks.
        extra = b"MARKER-APPENDED-77" + rng.randbytes(123456)
        ep = tmp / "extra.bin"
        ep.write_bytes(extra)
        base = tmp / "app_base.xbs"
        assert run(exe, "encode", src, base, 65536).returncode == 0
        app = tmp / "appended.xbs"
        r = run(exe, "append", base, ep, app)
        assert r.returncode == 0 and "APPEND PASS" in r.stdout
        assert run(exe, "append", app, ep, tmp / "appended2.xbs").returncode == 0
        aout = tmp / "appended2.out"
        assert run(exe, "decode", tmp / "appended2.xbs", aout).returncode == 0
        assert aout.read_bytes() == original + extra + extra
        r = run(exe, "search", app, "MARKER-APPENDED-77")
        assert f"first match at offset {len(original)}" in r.stdout, r.stdout
        r = run(exe, "extract", app, tmp / "app_cross.bin", len(original) - 100, 300)
        assert r.returncode == 0
        assert (tmp / "app_cross.bin").read_bytes() == (original + extra)[len(original) - 100:len(original) + 200]
        badbase = tmp / "app_bad.xbs"
        bb = bytearray(base.read_bytes())
        bhdr, bents = parse_xbs(bytes(bb))
        bb[bents[1]["off"] + 3] ^= 0x01
        badbase.write_bytes(bytes(bb))
        r = run(exe, "append", badbase, ep, tmp / "app_bad_out.xbs")
        assert r.returncode != 0 and not (tmp / "app_bad_out.xbs").exists()
        assert run(exe, "append", base, ep, base).returncode != 0
        print("PASS append: 2x append bit-exact, cross-boundary extract, corrupted base refused")

        # Empty file roundtrip.
        empty = tmp / "empty.bin"
        empty.write_bytes(b"")
        earch = tmp / "empty.xbs"
        r = run(exe, "encode", empty, earch)
        assert r.returncode == 0 and "ENCODE PASS" in r.stdout
        ehdr, eents = parse_xbs(earch.read_bytes())
        assert ehdr["orig"] == 0 and ehdr["nb"] == 0 and eents == []
        eout = tmp / "empty.out"
        r = run(exe, "decode", earch, eout)
        assert r.returncode == 0 and eout.read_bytes() == b""
        print("PASS empty file roundtrip")

        # Hostile headers and indexes.
        hostile = []
        hostile.append(("bad magic", b"XBS0" + data[4:]))
        h = bytearray(data)
        struct.pack_into("<I", h, 12, 0)
        hostile.append(("block_size 0", bytes(h)))
        h = bytearray(data)
        struct.pack_into("<I", h, 16, 0xFFFFFFFF)
        hostile.append(("huge block count", bytes(h)))
        h = bytearray(data)
        struct.pack_into("<Q", h, 32, 10**12)
        hostile.append(("index_off past EOF", bytes(h)))
        h = bytearray(data)
        struct.pack_into("<Q", h, 40, 80 * 3)
        hostile.append(("index_bytes mismatch", bytes(h)))
        hostile.append(("truncated archive", data[:len(data) - 7]))
        h = bytearray(data)
        # second index entry claims first entry's payload offset (non-contiguous/overlap)
        struct.pack_into("<Q", h, hdr["idx_off"] + 80, ents[0]["off"])
        hostile.append(("overlapping index offsets", bytes(h)))
        h = bytearray(data)
        struct.pack_into("<I", h, hdr["idx_off"] + 80 + 8, 0x7FFFFFFF)
        hostile.append(("stored_len bomb in index", bytes(h)))
        for label, blob in hostile:
            p = tmp / "hostile.xbs"
            p.write_bytes(blob)
            o = tmp / "hostile_out.bin"
            if o.exists():
                o.unlink()
            r = run(exe, "decode", p, o)
            assert r.returncode != 0, (label, r.returncode)
            assert not o.exists(), label
            print(f"PASS hostile rejected: {label}")
    print("ALL STREAM TESTS PASS")


if __name__ == "__main__":
    main()
