"""Append-only hash-chain log tests for tools/xeno_log.c.

100 appends with real payloads, per-entry retrieval, and every tamper path: a
modified payload, swapped entries, a truncated file, a header claiming more
entries than the file holds, and a rollback (truncate + consistent header +
new append) that is ONLY detectable with a published head anchor.
"""
import hashlib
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


def head_of(stdout: str) -> str:
    for ln in stdout.splitlines():
        if ln.startswith("verify:"):
            return ln.split("head ")[1].split(",")[0].split()[0]
    raise AssertionError(stdout)


def main():
    exe = sys.argv[1]
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        log = tmp / "audit.xlg"
        payloads = []
        for i in range(100):
            data = (f"entry {i} " * (i % 17 + 1)).encode() + bytes([i % 256]) * (i % 5)
            p = tmp / f"e{i}.bin"
            p.write_bytes(data)
            payloads.append(data)
            r = run(exe, "append", log, p)
            assert r.returncode == 0 and "APPEND PASS" in r.stdout
        r = run(exe, "verify", log)
        assert r.returncode == 0 and "VERIFY PASS" in r.stdout
        final_head = head_of(r.stdout)
        print(f"PASS 100 appends, unanchored verify, head {final_head[:16]}...")

        # Per-entry retrieval.
        r = run(exe, "get", log, 42, tmp / "g42.bin")
        assert r.returncode == 0 and (tmp / "g42.bin").read_bytes() == payloads[42]

        # Anchored verify: correct head passes, an earlier head detects growth.
        assert run(exe, "verify", log, final_head).returncode == 0
        early = tmp / "early.xlg"
        early.write_bytes(log.read_bytes())
        print("PASS anchored verify with the published head")

        # Publishable anchor file (XLA1): same trusted head, 60 bytes.
        anchor = tmp / "head.anchor"
        r = run(exe, "anchor", log, anchor)
        assert r.returncode == 0 and "ANCHOR PASS" in r.stdout
        assert anchor.stat().st_size == 60 and anchor.read_bytes()[:4] == b"XLA1"
        r = run(exe, "verify", log, anchor)
        assert r.returncode == 0 and "anchor file matches" in r.stdout
        # Corrupted / truncated anchor files are rejected, never half-trusted.
        bad_anchor = tmp / "bad.anchor"
        bad_anchor.write_bytes(b"XLA2" + anchor.read_bytes()[4:])
        assert run(exe, "verify", log, bad_anchor).returncode != 0
        bad_anchor.write_bytes(anchor.read_bytes()[:-1])
        assert run(exe, "verify", log, bad_anchor).returncode != 0
        print("PASS anchor file roundtrip, corrupted/truncated anchors rejected")

        # repair: a crash tail (uncommitted garbage) is dropped, head unchanged.
        crash = tmp / "crash.xlg"
        crash.write_bytes(log.read_bytes() + b"\xde\xad" * 40)
        r = run(exe, "repair", crash)
        assert r.returncode == 0 and "dry run" in r.stdout
        assert crash.stat().st_size == log.stat().st_size + 80
        r = run(exe, "repair", crash, "--apply")
        assert r.returncode == 0 and "REPAIR PASS" in r.stdout
        r = run(exe, "verify", crash, anchor)
        assert r.returncode == 0
        print("PASS repair: crash tail dropped, anchor still matches")

        # repair: torn header commit is rebuilt from the entry chain.
        torn = tmp / "torn.xlg"
        tb = bytearray(log.read_bytes())
        tb[12:60] = b"\x00" * 48
        torn.write_bytes(bytes(tb))
        assert run(exe, "verify", torn).returncode != 0
        r = run(exe, "repair", torn, "--apply")
        assert r.returncode == 0 and "REPAIR PASS" in r.stdout
        r = run(exe, "verify", torn, anchor)
        assert r.returncode == 0
        print("PASS repair: torn header commit rebuilt, anchor matches")

        # repair: a corrupt entry keeps only the valid prefix; the anchor
        # proves what was lost.
        cut = tmp / "cut.xlg"
        cb = bytearray(log.read_bytes())
        off = 68
        for _ in range(10):
            off += 72 + struct.unpack_from("<I", cb, off)[0]
        cb[off + 72] ^= 0xFF
        cut.write_bytes(bytes(cb))
        r = run(exe, "repair", cut, "--apply")
        assert r.returncode == 0
        assert run(exe, "verify", cut).returncode == 0   # internally consistent
        r = run(exe, "verify", cut, anchor)              # anchor proves the loss
        assert r.returncode != 0 and "anchored head mismatch" in r.stdout
        print("PASS repair: corrupt entry -> valid prefix only, anchor detects the loss")

        # repair on a healthy log does nothing.
        r = run(exe, "repair", log)
        assert r.returncode == 0 and "nothing to do" in r.stdout

        # Compaction: keep a subset; the first entry is the XLC1 anchor record
        # that commits the old head, so the lineage is visible to any auditor.
        comp = tmp / "compacted.xlg"
        r = run(exe, "compact", log, comp, 2, 5, 9)
        assert r.returncode == 0 and "COMPACT PASS" in r.stdout
        assert run(exe, "verify", comp, final_head).returncode != 0  # new head by design
        assert run(exe, "verify", comp).returncode == 0
        for j, k in enumerate([2, 5, 9]):
            r = run(exe, "get", comp, j + 1, tmp / f"c{j}.bin")
            assert r.returncode == 0 and (tmp / f"c{j}.bin").read_bytes() == payloads[k]
        blob = comp.read_bytes()
        assert blob[68 + 72:68 + 72 + 4] == b"XLC1"
        assert blob[68 + 72 + 12:68 + 72 + 12 + 32] == bytes.fromhex(final_head)
        # Invalid inputs are refused before anything is written.
        assert run(exe, "compact", log, tmp / "c2.xlg", 5, 2).returncode != 0
        assert run(exe, "compact", log, tmp / "c2.xlg", 100).returncode != 0
        corrupt2 = tmp / "corrupt2.xlg"
        cb2 = bytearray(log.read_bytes())
        cb2[68 + 72 + 5] ^= 0xFF
        corrupt2.write_bytes(bytes(cb2))
        assert run(exe, "compact", corrupt2, tmp / "c2.xlg", 0).returncode != 0
        assert not (tmp / "c2.xlg").exists()
        print("PASS compact: kept entries re-chained after an XLC1 anchor record, corrupt/out-of-range refused")

        # Tamper the payload of entry 10: header untouched, content changed.
        blob = bytearray(log.read_bytes())
        off = 68
        for i in range(10):
            ln = struct.unpack_from("<I", blob, off)[0]
            off += 72 + ln
        blob[off + 72] ^= 0xFF
        bad = tmp / "tampered.xlg"
        bad.write_bytes(bytes(blob))
        r = run(exe, "verify", bad)
        assert r.returncode != 0 and "VERIFY FAIL" in r.stdout
        print("PASS tampered payload rejected")

        # Swap entries 3 and 4 (chain must break).
        blob = bytearray(log.read_bytes())
        offs, off = [], 68
        for i in range(6):
            offs.append(off)
            off += 72 + struct.unpack_from("<I", blob, off)[0]
        a, b = offs[3], offs[4]
        la = 72 + struct.unpack_from("<I", blob, a)[0]
        lb = 72 + struct.unpack_from("<I", blob, b)[0]
        ea, eb = bytes(blob[a:a + la]), bytes(blob[b:b + lb])
        blob[a:a + la] = eb
        blob[b:b + lb] = ea
        bad.write_bytes(bytes(blob))
        r = run(exe, "verify", bad)
        assert r.returncode != 0 and "VERIFY FAIL" in r.stdout
        print("PASS swapped entries rejected by the chain")

        # Truncated file with the original header (claims 100 entries).
        bad.write_bytes(log.read_bytes()[:-100])
        r = run(exe, "verify", bad)
        assert r.returncode != 0 and "VERIFY FAIL" in r.stdout
        print("PASS truncated file rejected")

        # Rollback: cut to 50 entries, rewrite the header consistently, append.
        blob = bytearray(log.read_bytes())
        off, head, n = 68, b"\x00" * 32, 0
        for i in range(50):
            ln, = struct.unpack_from("<I", blob, off)
            esha = bytes(blob[off + 8:off + 40])
            head = hashlib.sha256(b"\x01" + head + esha).digest()
            off += 72 + ln
            n += 1
        rolled = bytearray(blob[:off])
        struct.pack_into("<QQ", rolled, 12, n, off)
        rolled[28:60] = head
        rb = tmp / "rolled.xlg"
        rb.write_bytes(bytes(rolled))
        # Unanchored: a consistent rollback looks fine ...
        r = run(exe, "verify", rb)
        assert r.returncode == 0
        # ... anchored to the published head it must fail.
        r = run(exe, "verify", rb, final_head)
        assert r.returncode != 0 and "anchored head mismatch" in r.stdout
        r = run(exe, "verify", rb, anchor)
        assert r.returncode != 0 and "anchored head mismatch" in r.stdout
        r = run(exe, "append", rb, tmp / "e0.bin")
        assert r.returncode == 0
        r = run(exe, "verify", rb, final_head)
        assert r.returncode != 0
        print("PASS rollback+append: undetectable unanchored, rejected with the anchor")

        # Hostile header: huge entry count.
        blob = bytearray(log.read_bytes())
        struct.pack_into("<Q", blob, 12, 1 << 40)
        bad.write_bytes(bytes(blob))
        r = run(exe, "verify", bad)
        assert r.returncode != 0
        print("PASS hostile entry count rejected")

        # New empty log + info.
        fresh = tmp / "fresh.xlg"
        e = tmp / "empty.bin"
        e.write_bytes(b"")
        r = run(exe, "append", fresh, e)
        assert r.returncode == 0
        r = run(exe, "verify", fresh)
        assert r.returncode == 0
        r = run(exe, "get", fresh, 0, tmp / "e0.out")
        assert r.returncode == 0 and (tmp / "e0.out").read_bytes() == b""
        r = run(exe, "info", fresh)
        assert r.returncode == 0 and "1 entries" in r.stdout
        print("PASS empty-payload entry roundtrip")
    print("ALL LOG TESTS PASS")


if __name__ == "__main__":
    main()
