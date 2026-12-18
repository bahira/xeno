"""Exercise tools/xeno_repair: exact recovery of 4 zeroed holes from a CRC32.

Usage: python3 tests/xeno_repair_test.py <path-to-xeno_repair>

Builds a random original file, zeroes 4 holes of 6 bytes, gives each hole 256
candidates (the true content at a random rank among 255 random ones), passes the
CRC32 of the original, and asserts the repaired output is byte-identical. Then a
negative run with a corrupted CRC must report NO SOLUTION and exit 1.
"""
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


def build_case(rng, tmp):
    original = bytes(rng.randrange(256) for _ in range(N))
    offsets = sorted(rng.sample(range(0, N - HOLE_LEN, 64), 4))
    damaged = bytearray(original)
    cand_files = []
    for k, off in enumerate(offsets):
        true = original[off:off + HOLE_LEN]
        damaged[off:off + HOLE_LEN] = b"\0" * HOLE_LEN
        cands = set()
        while len(cands) < NCAND - 1:
            cands.add(bytes(rng.choice(b"abcdefghijklmnopqrstuvwxyz_0123456789") for _ in range(HOLE_LEN)))
        cands.discard(true)
        pool = list(cands) + [true]
        rng.shuffle(pool)
        path = tmp / f"cand{k}.txt"
        path.write_bytes(b"\n".join(pool) + b"\n")
        cand_files.append(path)
    damaged_path = tmp / "damaged.bin"
    damaged_path.write_bytes(bytes(damaged))
    return original, offsets, cand_files, damaged_path


def run(exe, damaged, out, offsets, cand_files, crc):
    cmd = [exe, str(damaged), str(out)]
    for off in offsets:
        cmd += ["--hole", str(off), str(HOLE_LEN)]
    cmd += ["--cands"] + [str(p) for p in cand_files] + ["--crc", f"0x{crc:08x}"]
    return subprocess.run(cmd, capture_output=True, text=True)


def main():
    exe = sys.argv[1]
    rng = random.Random(20261218)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        original, offsets, cand_files, damaged = build_case(rng, tmp)
        crc = zlib.crc32(original)
        out = tmp / "repaired.bin"
        t0 = time.perf_counter()
        r = run(exe, damaged, out, offsets, cand_files, crc)
        dt = time.perf_counter() - t0
        print(r.stdout, end="")
        assert r.returncode == 0, (r.returncode, r.stderr)
        assert out.read_bytes() == original, "repaired output differs from the original"
        assert zlib.crc32(out.read_bytes()) == crc
        print(f"POSITIVE CASE PASS - exact recovery in {dt * 1e3:.0f} ms "
              f"(joint space {NCAND ** 4:.3g}, holes at {offsets})")

        out2 = tmp / "repaired_neg.bin"
        r2 = run(exe, damaged, out2, offsets, cand_files, crc ^ 1)
        print(r2.stdout, end="")
        assert r2.returncode == 1, (r2.returncode, r2.stderr)
        assert "NO SOLUTION" in r2.stdout
        assert not out2.exists()
        print("NEGATIVE CASE PASS - wrong CRC reports NO SOLUTION, writes nothing")


if __name__ == "__main__":
    main()
