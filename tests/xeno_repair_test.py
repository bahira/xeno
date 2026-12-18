"""Exercise tools/xeno_repair: exact recovery of 4 zeroed holes from a CRC32.

Usage: python3 tests/xeno_repair_test.py <path-to-xeno_repair>

Scenario 1 builds a random 8192-byte file, zeroes 4 holes of 6 bytes, gives
each hole 256 candidates (the true content at a random rank among 255 random
ones), passes the CRC32 and SHA-256 of the original, and asserts the repaired
output is byte-identical. A negative run with 8 candidates per hole and a
corrupted CRC must report NO SOLUTION and exit 1 (the full 2^32 space has ~1
preimage per CRC32, so a wrong CRC would match ~63% of the time there), and a
wrong SHA-256 with the right CRC must be rejected too.

Scenario 2 exercises edge geometry: a 1-byte hole at offset 0, a 2-byte hole at
the very end of the file (zero suffix -> identity propagation map), and holes
of length 8 and 3 in between, with 32 candidates each.
"""
import hashlib
import random
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path

HOLE_LEN = 6
NCAND = 256
N = 8192
ALPHA = b"abcdefghijklmnopqrstuvwxyz_0123456789"


def build_case(rng, tmp, tag, n, lens, ncand, offsets=None):
    original = bytearray(rng.randrange(256) for _ in range(n))
    if offsets is None:
        offsets = sorted(rng.sample(range(0, n - max(lens), 64), 4))
    damaged = bytearray(original)
    cand_files = []
    for k, (off, ln) in enumerate(zip(offsets, lens)):
        # Line-delimited format: hole content must avoid 0x0A/0x0D, so it is
        # drawn from the same alphabet as the candidates.
        true = bytes(rng.choice(ALPHA) for _ in range(ln))
        original[off:off + ln] = true
        damaged[off:off + ln] = b"\0" * ln
        cands = set()
        while len(cands) < ncand - 1:
            cands.add(bytes(rng.choice(ALPHA) for _ in range(ln)))
        cands.discard(true)
        pool = list(cands) + [true]
        rng.shuffle(pool)
        path = tmp / f"{tag}_cand{k}.txt"
        path.write_bytes(b"\n".join(pool) + b"\n")
        cand_files.append(path)
    damaged_path = tmp / f"{tag}_damaged.bin"
    damaged_path.write_bytes(bytes(damaged))
    return bytes(original), offsets, cand_files, damaged_path


def run(exe, damaged, out, offsets, lens, cand_files, crc, sha=None):
    cmd = [exe, str(damaged), str(out)]
    for off, ln in zip(offsets, lens):
        cmd += ["--hole", str(off), str(ln)]
    cmd += ["--cands"] + [str(p) for p in cand_files] + ["--crc", f"0x{crc:08x}"]
    if sha is not None:
        cmd += ["--sha256", sha]
    return subprocess.run(cmd, capture_output=True, text=True)


def main():
    exe = sys.argv[1]
    rng = random.Random(20261218)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        lens = [HOLE_LEN] * 4
        original, offsets, cand_files, damaged = build_case(rng, tmp, "s1", N, lens, NCAND)
        crc = zlib.crc32(original)
        sha = hashlib.sha256(original).hexdigest()
        out = tmp / "repaired.bin"
        t0 = time.perf_counter()
        r = run(exe, damaged, out, offsets, lens, cand_files, crc, sha=sha)
        dt = time.perf_counter() - t0
        print(r.stdout, end="")
        assert r.returncode == 0, (r.returncode, r.stderr)
        assert out.read_bytes() == original, "repaired output differs from the original"
        assert zlib.crc32(out.read_bytes()) == crc
        assert hashlib.sha256(out.read_bytes()).hexdigest() == sha
        print(f"POSITIVE CASE PASS - exact recovery in {dt * 1e3:.0f} ms "
              f"(joint space {NCAND ** 4:.3g}, holes at {offsets})")

        # Negative: with the full 256^4 = 2^32 space every CRC32 has ~1 preimage
        # in expectation, so a wrong CRC is hit ~63% of the time. Truncate each
        # candidate file to 8 lines (8^4 = 4096 combos, false-match chance ~1e-6)
        # to make "wrong CRC -> NO SOLUTION" deterministic.
        neg_files = []
        for k, p in enumerate(cand_files):
            lines = p.read_bytes().split(b"\n")[:8]
            q = tmp / f"neg_cand{k}.txt"
            q.write_bytes(b"\n".join(lines) + b"\n")
            neg_files.append(q)
        out2 = tmp / "repaired_neg.bin"
        r2 = run(exe, damaged, out2, offsets, lens, neg_files, crc ^ 1, sha=sha)
        print(r2.stdout, end="")
        assert r2.returncode == 1, (r2.returncode, r2.stderr)
        assert "NO SOLUTION" in r2.stdout
        assert not out2.exists()
        print("NEGATIVE CASE PASS - wrong CRC reports NO SOLUTION, writes nothing")

        # Wrong digest with the right CRC: the CRC match(es) must be rejected by
        # SHA-256 and nothing written (full candidate pool, 2^32 space).
        out3 = tmp / "repaired_badsha.bin"
        bad_sha = hashlib.sha256(original + b"\0").hexdigest()
        r3 = run(exe, damaged, out3, offsets, lens, cand_files, crc, sha=bad_sha)
        print(r3.stdout, end="")
        assert r3.returncode == 1, (r3.returncode, r3.stderr)
        assert "NO SOLUTION" in r3.stdout
        assert not out3.exists()
        print("WRONG-SHA CASE PASS - CRC match rejected by SHA-256, writes nothing")

        # Edge geometry: [0,+1) start, [1022,+2) EOF, plus lengths 8 and 3.
        lens2 = [1, 8, 3, 2]
        offs2 = [0, 500, 777, 1024 - 2]
        original2, _, cand2, damaged2 = build_case(rng, tmp, "s2", 1024, lens2, 32, offsets=offs2)
        crc2 = zlib.crc32(original2)
        out3 = tmp / "repaired_edge.bin"
        r3 = run(exe, damaged2, out3, offs2, lens2, cand2, crc2)
        print(r3.stdout, end="")
        assert r3.returncode == 0, (r3.returncode, r3.stderr)
        assert out3.read_bytes() == original2, "edge case output differs from the original"
        print(f"EDGE CASE PASS - holes [0,+1) [500,+8) [777,+3) [1022,+2), "
              f"joint space {32 ** 4:.3g}, memcmp exact")


if __name__ == "__main__":
    main()
