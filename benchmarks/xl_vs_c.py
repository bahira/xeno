"""XL (xeno-lang) vs plain C on a Qwen2.5-0.5B-sized GEMV hot loop.

Compiles benchmarks/xl/gemv.xl with the XL compiler, links it, compiles the
same kernel in C (strict -O3 and -ffast-math), then times the three binaries
interleaved (best-of-N) so a noisy shared box hits every candidate equally.

    python benchmarks/xl_vs_c.py --xl-repo /path/to/xeno-lang --reps 7
"""
import argparse
import os
import shutil
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "xl")
CFLAGS = ["-std=c11", "-O3", "-mavx2", "-mfma"]


def run(cmd, **kw):
    subprocess.run(cmd, check=True, **kw)


def time_exe(path, reps):
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        subprocess.run([path], stdout=subprocess.DEVNULL, check=True)
        times.append(time.perf_counter() - t0)
    return min(times), statistics.median(times)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--xl-repo", default="", help="xeno-lang checkout (has xlc.py and runtime/)")
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)

    out = a.out or os.path.join(HERE, "xl", "build")
    os.makedirs(out, exist_ok=True)
    exe = ".exe" if os.name == "nt" else ""

    cands = {}
    if a.xl_repo:
        repo = os.path.abspath(a.xl_repo)
        cfile = os.path.join(out, "gemv_xl.c")
        run([sys.executable, os.path.join(repo, "xlc.py"),
             os.path.join(SRC, "gemv.xl"), "-o", cfile])
        xl_exe = os.path.join(out, "gemv_xl" + exe)
        stack = ["-Wl,--stack,33554432"] if os.name == "nt" else []
        run(["gcc", *CFLAGS, "-I", os.path.join(repo, "runtime"), *stack,
             cfile, os.path.join(SRC, "driver.c"), "-o", xl_exe, "-lm"])
        cands["XL"] = xl_exe

    c_exe = os.path.join(out, "gemv_c" + exe)
    run(["gcc", *CFLAGS, os.path.join(SRC, "gemv.c"), "-o", c_exe])
    cands["C -O3"] = c_exe

    cf_exe = os.path.join(out, "gemv_c_fastmath" + exe)
    run(["gcc", *CFLAGS, "-ffast-math", os.path.join(SRC, "gemv.c"), "-o", cf_exe])
    cands["C -O3 -ffast-math"] = cf_exe

    print(f"{'candidate':20s} {'best s':>9s} {'median s':>9s}")
    results = {}
    for name, path in cands.items():
        best, med = time_exe(path, a.reps)
        results[name] = best
        print(f"{name:20s} {best:9.3f} {med:9.3f}", flush=True)

    if "XL" in results:
        for name in ("C -O3", "C -O3 -ffast-math"):
            print(f"XL vs {name}: {results[name]/results['XL']:.2f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
