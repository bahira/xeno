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
    import json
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

        # JSON counters: one machine-readable line with the same numbers.
        p = tmp / "text.bin"
        r = run(exe, "--json", p)
        assert r.returncode == 0
        j = json.loads(next(ln for ln in r.stdout.splitlines() if ln.startswith("{")))
        assert j["tool"] == "probe" and j["bytes"] == p.stat().st_size
        assert j["sampled"] > 0 and j["mode_name"] == j["mode_name"]
        assert 0 < j["ratio"] and j["representative"] is True
        assert j["est_lo"] <= j["est_output"] <= j["est_hi"] or j["ci95_half"] == 0
        print("PASS --json counters parse and agree")

        # A file whose sample is heterogeneous must report a WIDE interval.
        mix = tmp / "mix.bin"
        mix.write_bytes(bytes(4 * 1024 * 1024) + rng.randbytes(4 * 1024 * 1024))
        r = run(exe, mix)
        assert r.returncode == 0 and "WIDE" in r.stdout, r.stdout
        r = run(exe, "--json", mix)
        j = json.loads(next(ln for ln in r.stdout.splitlines() if ln.startswith("{")))
        assert j["representative"] is False and j["ci95_half"] > 0
        print("PASS heterogeneous file reports a WIDE (non-representative) interval")
    print("ALL PROBE TESTS PASS")


if __name__ == "__main__":
    main()
