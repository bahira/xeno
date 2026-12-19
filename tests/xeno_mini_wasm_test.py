"""Run the same artifacts through the native and the wasm32-wasi builds of
xeno_mini and require identical verdicts (PASS/FAIL line and exit code).

    python tests/xeno_mini_wasm_test.py <xeno_mini exe> <xeno_mini.wasm> [node]

The sibling tools (seal, bundle, split) are derived from the native exe path,
like tests/xeno_mini_test.py does. Paths inside the guest are relative to the
working directory, which the node harness preopens as "."
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def run(cmd):
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, cwd=CWD)
    return r.returncode, r.stdout, r.stderr


CWD = None


def verdict(exe, node, wasm, args):
    """(returncode, PASS/FAIL line) for both builds of xeno_mini."""
    out = {}
    rc, so, se = run([exe] + args)
    out["native"] = (rc, next((ln for ln in so.splitlines() if ln.startswith("MINI")), se.strip()))
    harness = Path(__file__).resolve().parent / "wasi_run.js"
    cmd = ([node, harness] if node else []) + ([wasm] if wasm else []) + args
    rc, so, se = run(cmd)
    out["wasm"] = (rc, next((ln for ln in so.splitlines() if ln.startswith("MINI")), se.strip()))
    return out


def check(label, exe, node, wasm, args, want_rc=0, want_word="PASS"):
    got = verdict(exe, node, wasm, args)
    for kind, (rc, line) in got.items():
        assert (rc == 0) == (want_rc == 0), (label, kind, rc, line)
        assert f"MINI {want_word}" in line, (label, kind, line)
    assert got["native"][1] == got["wasm"][1], (label, got)
    print(f"PASS {label}: native == wasm -> {got['wasm'][1]}")


def main():
    global CWD
    exe = Path(sys.argv[1]).resolve()
    wasm = str(Path(sys.argv[2]).resolve())
    node = sys.argv[3] if len(sys.argv) > 3 else shutil.which("node")
    assert node, "node not found"
    sib = lambda name: exe.with_name(exe.name.replace("xeno_mini", name, 1))
    seal, bundle, split = (sib(n) for n in ("xeno_seal", "xeno_bundle", "xeno_split"))
    for t in (seal, bundle, split):
        assert t.exists(), t
    with tempfile.TemporaryDirectory() as td:
        CWD = Path(td)
        payload = CWD / "payload.bin"
        payload.write_bytes((b"xeno mini wasm verifier\n" * 2000)[:40000])

        # XSL1 seal manifest: valid, then one leaf hash flipped.
        assert run([seal, "seal", payload, "p.xsl", 4096])[0] == 0
        check("XSL1 valid", exe, node, wasm, ["p.xsl"])
        bad = bytearray((CWD / "p.xsl").read_bytes())
        bad[68 + 5] ^= 0x01
        (CWD / "bad.xsl").write_bytes(bytes(bad))
        check("XSL1 corrupted leaf", exe, node, wasm, ["bad.xsl"], want_rc=1, want_word="FAIL")

        # XNB1 bundle: valid, then a stored payload byte flipped.
        assert run([bundle, "pack", "a.xnb", payload])[0] == 0
        check("XNB1 valid", exe, node, wasm, ["a.xnb"])
        data = bytearray((CWD / "a.xnb").read_bytes())
        data[-7] ^= 0x55
        (CWD / "bad.xnb").write_bytes(bytes(data))
        check("XNB1 corrupted payload", exe, node, wasm, ["bad.xnb"], want_rc=1, want_word="FAIL")

        # XSP1 split: valid, then a missing part.
        assert run([split, "split", payload, 20000, "vol"])[0] == 0
        check("XSP1 valid", exe, node, wasm, ["vol.xsp"])
        part = CWD / "vol.00001"
        saved = part.read_bytes()
        part.unlink()
        check("XSP1 missing part", exe, node, wasm, ["vol.xsp"], want_rc=1, want_word="FAIL")
        part.write_bytes(saved)
    print("ALL MINI WASM TESTS PASS")


if __name__ == "__main__":
    main()
