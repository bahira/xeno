"""Golden vectors + cross-build determinism gate for the XN27 auto-router.

Usage: python3 tests/xeno_determinism_test.py label1=/path/driver1 label2=...
Each driver is tests/xeno_det_driver.c compiled by a different compiler/flag
set.  Asserts all six modes (0..5) are exercised with bit-exact roundtrips and
that every build emits identical compressed bytes for every case; optionally
compares against tests/xeno_golden_vectors.json when present next to the test.
"""
import json
import subprocess
import sys
from pathlib import Path


def parse(out):
    cases = {}
    for line in out.splitlines():
        if not line.startswith("CASE "):
            continue
        parts = line.split()
        name = parts[1]
        kv = dict(p.split("=", 1) for p in parts[2:])
        cases[name] = kv
    return cases


def main():
    if len(sys.argv) < 2:
        print("usage: xeno_determinism_test.py label=exe [...]")
        return 2
    builds = {}
    for arg in sys.argv[1:]:
        label, _, exe = arg.partition("=")
        r = subprocess.run([exe], capture_output=True, text=True)
        print(f"===== {label} =====")
        print(r.stdout, end="")
        if r.stderr:
            print(r.stderr, end="")
        assert r.returncode == 0 and "DET DRIVER OK" in r.stdout, (label, r.returncode)
        cases = parse(r.stdout)
        assert cases, label
        modes = {int(c["mode"]) for c in cases.values()}
        assert modes == {0, 1, 2, 3, 4, 5}, (label, modes)
        assert all(c["roundtrip"] == "OK" for c in cases.values()), label
        builds[label] = cases
    labels = list(builds)
    ref_label = labels[0]
    ref = builds[ref_label]
    diff = 0
    for label in labels[1:]:
        for name in sorted(ref):
            a, b = ref[name], builds[label].get(name, {})
            if a.get("sha") != b.get("sha") or a.get("mode") != b.get("mode") or a.get("out") != b.get("out"):
                print(f"DIVERGENCE {name}: {ref_label} {a} vs {label} {b}")
                diff += 1
    assert diff == 0, f"{diff} case divergences across builds"
    print(f"PASS {len(builds)} build(s) x {len(ref)} cases: modes 0..5 bit-identical")

    golden = Path(__file__).with_name("xeno_golden_vectors.json")
    if golden.exists():
        g = json.loads(golden.read_text(encoding="utf-8"))
        for name, want in g["cases"].items():
            got = ref[name]
            assert got["sha"] == want["sha"] and int(got["mode"]) == want["mode"] \
                and int(got["out"]) == want["out"] and int(got["in"]) == want["in"], \
                (name, got, want)
        print(f"PASS golden vectors match tests/xeno_golden_vectors.json ({len(g['cases'])} cases)")
    else:
        print("NOTE no golden file yet; determinism across builds is the gate")
    print("ALL DETERMINISM TESTS PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
