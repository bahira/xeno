"""Self-verifying bundle tests for tools/xeno_bundle.c.

Packs text / BF16-like / random / empty entries with XN27 in one archive,
verifies per-entry SHA-256, extracts by name and index bit-exact, corrupts one
entry to show damage localization (other entries still extract), and feeds
hostile headers (huge counts, oversized claims, out-of-bounds offsets,
overlaps, truncation) that must be rejected cleanly.
"""
import math
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def run(exe, *args):
    cmd = [str(exe)] + [str(a) for a in args]
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(r.stdout, end="")
    if r.stderr:
        print(r.stderr, end="")
    return r


def parse_archive(data: bytes):
    assert data[:4] == b"XNB1"
    version, n, flags = struct.unpack_from("<III", data, 4)
    # header: 4 magic, 4 version, 4 n, 4 flags, 8 table_bytes, 8 reserved
    table_bytes, reserved = struct.unpack_from("<QQ", data, 16)
    assert version == 1 and flags == 0 and reserved == 0
    pos = 32
    ents = []
    for _ in range(n):
        nl, mode, raw, soff, ssz = struct.unpack_from("<IIQQQ", data, pos)
        pos += 4 + 4 + 8 + 8 + 8
        sha_raw = data[pos:pos + 32]; pos += 32
        sha_stored = data[pos:pos + 32]; pos += 32
        name = data[pos:pos + nl].decode(); pos += nl
        ents.append(dict(name=name, mode=mode, raw=raw, off=soff, size=ssz,
                         sha_raw=sha_raw, sha_stored=sha_stored))
    assert pos == 32 + table_bytes
    return ents


def main():
    exe = sys.argv[1]
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        rng = random.Random(20261218)
        files = {}
        notes = tmp / "notes.txt"
        notes.write_bytes((b"xeno bundle keeps every tensor and note alive. " * 900)[:40000])
        files["notes.txt"] = notes
        bf = tmp / "weights.bf16"
        bf.write_bytes(b"".join(struct.pack("<H", ((i * 37) ^ (i >> 3)) & 0xFFFF)
                                for i in range(16384 * 3)))
        files["weights.bf16"] = bf
        rnd = tmp / "random.bin"
        rnd.write_bytes(rng.randbytes(32768))
        files["random.bin"] = rnd
        empty = tmp / "empty.bin"
        empty.write_bytes(b"")
        files["empty.bin"] = empty
        sub = tmp / "sub"
        sub.mkdir()
        extra = sub / "extra.dat"
        extra.write_bytes(bytes((i * 11 + 3) & 0xFF for i in range(9000)))
        files["extra.dat"] = extra
        # Deterministic int32 and float32 shapes exercise the lane modes (2/5)
        # whose decoder workspace is sized separately.
        i32 = tmp / "activations.i32"
        i32.write_bytes(b"".join(struct.pack("<i", int(50 * math.sin(i / 50.0)) + rng.randrange(3))
                                 for i in range(120000)))
        files["activations.i32"] = i32
        f32 = tmp / "activations.f32"
        f32.write_bytes(b"".join(struct.pack("<f", math.sin(i / 37.0) * 100)
                                 for i in range(120000)))
        files["activations.f32"] = f32
        paths = [str(p) for p in files.values()]
        archive = tmp / "bundle.xnb"

        r = run(exe, "pack", archive, *paths)
        assert r.returncode == 0 and "PACK PASS" in r.stdout, (r.returncode, r.stderr)
        data = archive.read_bytes()
        ents = parse_archive(data)
        assert [e["name"] for e in ents] == list(files)
        print(f"parsed archive: {len(ents)} entries, {len(data)} bytes, "
              f"table={sum(96 + len(e['name']) for e in ents)} bytes")

        r = run(exe, "list", archive)
        assert r.returncode == 0 and "LIST PASS" in r.stdout

        r = run(exe, "verify", archive)
        assert r.returncode == 0 and "VERIFY PASS" in r.stdout
        for line in r.stdout.splitlines():
            if line.startswith("entry "):
                assert "VERIFIED" in line and "DAMAGED" not in line, line

        # Extract by name and by index, bit-exact.
        for i, (name, p) in enumerate(files.items()):
            out = tmp / f"x_{i}.bin"
            r = run(exe, "extract", archive, name, out)
            assert r.returncode == 0 and "EXTRACT PASS" in r.stdout
            assert out.read_bytes() == p.read_bytes(), name
        out_idx = tmp / "x_by_index.bin"
        r = run(exe, "extract", archive, "1", out_idx)
        assert r.returncode == 0 and out_idx.read_bytes() == files["weights.bf16"].read_bytes()
        print("PASS pack/list/verify/extract bit-exact for all entries (name and index lookup)")

        # Corrupt one payload byte of weights.bf16: verify must localize it;
        # the damaged entry fails to extract, the others still extract.
        bad = bytearray(data)
        wi = [e["name"] for e in ents].index("weights.bf16")
        off = ents[wi]["off"]
        bad[off + 20] ^= 0x55
        bad_arch = tmp / "bundle_corrupt.xnb"
        bad_arch.write_bytes(bytes(bad))
        r = run(exe, "verify", bad_arch)
        assert r.returncode != 0 and "VERIFY FAIL" in r.stdout
        lines = [ln for ln in r.stdout.splitlines() if ln.startswith("entry ")]
        assert len(lines) == len(files), (len(lines), len(files))
        for ln in lines:
            if "weights.bf16" in ln:
                assert "DAMAGED" in ln, ln
            else:
                assert "VERIFIED" in ln, ln
        print("PASS verify localizes the corrupted entry, 4 others stay VERIFIED")

        out_bad = tmp / "bad_extract.bin"
        r = run(exe, "extract", bad_arch, "weights.bf16", out_bad)
        assert r.returncode != 0 and not out_bad.exists()
        good_out = tmp / "good_extract.bin"
        r = run(exe, "extract", bad_arch, "notes.txt", good_out)
        assert r.returncode == 0 and good_out.read_bytes() == files["notes.txt"].read_bytes()
        print("PASS damaged entry refuses to write; unrelated entry still extracts")

        # Large entries: extraction maps the archive and the output file, so a
        # payload is never materialised in the heap.  A raw (incompressible)
        # entry needs no codec workspace: it must extract bit-exactly under a
        # 16 MiB heap cap, whatever its size.
        rng2 = random.Random(20261220)
        big_raw = tmp / "big_raw.bin"
        big_raw.write_bytes(rng2.randbytes(64 << 20))
        big_raw_arch = tmp / "big_raw.xnb"
        r = run(exe, "pack", big_raw_arch, big_raw)
        assert r.returncode == 0 and "PACK PASS" in r.stdout
        assert parse_archive(big_raw_arch.read_bytes())[0]["mode"] == 0, "random data must be stored raw"
        big = tmp / "big.dat"
        big.write_bytes((b"xeno mmap extraction keeps the heap flat. " * 1200000)[:64000000])
        big_arch = tmp / "big.xnb"
        r = run(exe, "pack", big_arch, big)
        assert r.returncode == 0 and "PACK PASS" in r.stdout
        for arch, name, src in ((big_raw_arch, "big_raw.bin", big_raw), (big_arch, "big.dat", big)):
            out = tmp / f"{name}.out"
            r = run(exe, "extract", arch, name, out)
            assert r.returncode == 0 and "EXTRACT PASS" in r.stdout
            assert out.read_bytes() == src.read_bytes()
        print("PASS 64 MB raw + 64 MB compressed entries extracted bit-exact through mappings")
        # The heap-cap proof only makes sense for the plain build: the ASAN
        # runtime and the OOM-injection variant need their own allocator.
        plain = Path(exe).name in ("xeno_bundle", "xeno_bundle.exe")
        if sys.platform != "win32" and plain:
            import resource

            def cap_heap():
                resource.setrlimit(resource.RLIMIT_DATA, (16 << 20, 16 << 20))

            def capped_extract(arch, name, src):
                out = tmp / f"{name}.capped"
                r = subprocess.run([str(exe), "extract", str(arch), name, str(out)],
                                   capture_output=True, text=True, preexec_fn=cap_heap)
                print(r.stdout, end="")
                if r.stderr:
                    print(r.stderr, end="")
                assert r.returncode == 0 and "EXTRACT PASS" in r.stdout, r.stderr
                assert out.read_bytes() == src.read_bytes()

            capped_extract(big_raw_arch, "big_raw.bin", big_raw)
            print("PASS 64 MB raw entry extracted under a 16 MiB heap cap (zero copy)")
            xdata = big_arch.read_bytes()
            xent = parse_archive(xdata)[0]
            mb = xdata[xent["off"] + 4] & 0x7F
            if mb in (1, 4):
                capped_extract(big_arch, "big.dat", big)
                print(f"PASS 64 MB xn27 entry (mode {mb}) extracted under a 16 MiB heap cap")
            else:
                print(f"SKIP capped compressed extract: router chose mode {mb} (6x workspace)")

        # Hostile archives: must be rejected with no large allocation.
        hostile = []
        hostile.append(("empty header", b""))
        hostile.append(("truncated header", b"XNB1\x01\x00\x00\x00"))
        h = bytearray(32); h[:4] = b"XNB1"
        struct.pack_into("<II", h, 4, 1, 0xFFFFFFFF)
        hostile.append(("huge entry count", bytes(h)))
        h2 = bytearray(32); h2[:4] = b"XNB1"
        struct.pack_into("<IIQQ", h2, 4, 1, 1, 96, 0)
        name = b"x"
        e = struct.pack("<IIQQQ", len(name), 0, 1, 128, 1) + bytes(64) + name
        # raw_size=1 -> actually set raw_size huge and stored raw
        e_huge = struct.pack("<IIQQQ", len(name), 0, 1 << 40, 128, 1) + bytes(64) + name
        hostile.append(("raw_size over quota", bytes(h2) + e_huge + b"\x00" * 16))
        e_oob = struct.pack("<IIQQQ", len(name), 0, 1, 1 << 50, 1) + bytes(64) + name
        hostile.append(("stored_off past EOF", bytes(h2) + e_oob + b"\x00" * 16))
        hostile.append(("truncated real archive", data[:-10]))
        # overlapping entries: duplicate entry with same payload offset
        evil = bytearray(data)
        n = struct.unpack_from("<I", evil, 8)[0]
        # second entry starts after header + first entry record
        e1_len = 96 + ents[0]["name"].__len__()
        e2_off = 32 + e1_len
        old_off = struct.unpack_from("<Q", evil, e2_off + 16)[0]
        struct.pack_into("<Q", evil, e2_off + 16, ents[0]["off"])
        hostile.append(("overlapping payload offsets", bytes(evil)))
        for label, blob in hostile:
            p = tmp / "hostile.xnb"
            p.write_bytes(blob)
            r = run(exe, "verify", p)
            assert r.returncode != 0, (label, r.returncode)
            assert "invalid archive" in r.stderr or "VERIFY FAIL" in r.stdout, (label, r.stderr)
            print(f"PASS hostile rejected: {label}")
    print("ALL BUNDLE TESTS PASS")


if __name__ == "__main__":
    main()

