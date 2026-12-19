"""Compressibility-probe tests for tools/xeno_probe.c.

Each corpus file is probed (sampled) and then fully encoded: the predicted mode
must match the real router mode and the estimated ratio must stay within 5%.
A file whose sample cannot represent it must be reported as an estimate miss,
not silently accepted - here we only assert the documented behaviour on files
built to be homogeneous, plus the empty-file reject.
"""
import random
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


def kv(line, prefix):
    assert line.startswith(prefix), line
    return dict(p.split("=", 1) for p in line[len(prefix):].split() if "=" in p)


def main():
    exe = sys.argv[1]
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        rng = random.Random(20261219)
        corpus = {
            "text": (b"xeno probe text line\n" * 300000),
            "random": rng.randbytes(3 * 1024 * 1024),
            "small_alpha": bytes(rng.choice(b"ACGT") for _ in range(2 * 1024 * 1024)),
            "int_ramp": b"".join((i * 1000 - 7).to_bytes(4, "little", signed=True)
                                for i in range(512 * 1024)),
        }
        for name, data in corpus.items():
            p = tmp / f"{name}.bin"
            p.write_bytes(data)
            r = run(exe, "--check", p)
            assert r.returncode == 0 and "PROBE PASS" in r.stdout, (name, r.returncode)
            print(f"PASS {name}: mode and ratio within budget")
        empty = tmp / "empty.bin"
        empty.write_bytes(b"")
        r = run(exe, empty)
        assert r.returncode != 0 and "empty" in r.stderr.lower()
        print("PASS empty file rejected")
    print("ALL PROBE TESTS PASS")


if __name__ == "__main__":
    main()
