#!/usr/bin/env python3
"""Parity test: portable scalar XENO v7/v7e codec vs the AVX2 build.

Builds two small shared libraries from `xeno_py/xeno_py/xeno_cross.h` (one with
AVX2, one forced scalar), then checks that:
  * both encoders produce byte-identical payloads,
  * each decoder decodes the other encoder's payload bit-exactly.
On non-x86 hosts only the scalar round-trip runs (no AVX2 build possible).
"""
import ctypes
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
HDR_DIR = HERE.parent / "xeno_py"
BLK = 16384
IS_X86 = platform.machine().lower() in ("x86_64", "amd64", "i386", "i686")
EXT = ".dll" if sys.platform == "win32" else ".so"


def build(tmp: Path, name: str, extra: list) -> Path:
    src = tmp / f"{name}.c"
    src.write_text('#include "xeno_cross.h"\n')
    lib = tmp / (name + EXT)
    cmd = ["gcc", "-O2", "-shared", "-fPIC", "-I", str(HDR_DIR), *extra, str(src), "-o", str(lib), "-lm"]
    subprocess.run(cmd, check=True, capture_output=True)
    return lib


def bind(path: Path):
    lib = ctypes.CDLL(str(path))
    for fn in ("xeno_compress_bf16", "xeno_compress_bf16_best"):
        f = getattr(lib, fn)
        f.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p]
        f.restype = ctypes.c_size_t
    for fn in ("xeno_decompress_bf16", "xeno_decompress_bf16_best"):
        f = getattr(lib, fn)
        f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        f.restype = None
    return lib


def compress(lib, w: np.ndarray, best: bool):
    nblk = w.size // BLK
    off = np.zeros(nblk, dtype=np.uint64)
    out = np.empty(nblk * (8 + 24 + BLK // 2 + BLK * 4) + 64, dtype=np.uint8)
    fn = lib.xeno_compress_bf16_best if best else lib.xeno_compress_bf16
    sz = int(fn(w.ctypes.data, w.size, out.ctypes.data, off.ctypes.data))
    return out[:sz].copy(), off


def decompress(lib, payload: np.ndarray, off: np.ndarray, n: int, best: bool) -> np.ndarray:
    out = np.empty(n, dtype=np.uint16)
    fn = lib.xeno_decompress_bf16_best if best else lib.xeno_decompress_bf16
    fn(payload.ctypes.data, off.ctypes.data, n, out.ctypes.data)
    return out


def workloads(n: int):
    rng = np.random.default_rng(1234)
    f32 = rng.standard_normal(n).astype(np.float32)
    yield "gaussian-bf16", (f32.view(np.uint32) >> 16).astype(np.uint16)
    yield "uniform-u16", rng.integers(0, 65536, n, dtype=np.uint16)
    yield "constant-exp", ((rng.integers(0, 2, n) * 0x8000 + 0x3F00 + rng.integers(0, 256, n))).astype(np.uint16)
    yield "zeros", np.zeros(n, dtype=np.uint16)
    yield "few-symbols", rng.choice(np.array([0x3F80, 0xBF80, 0x0000, 0x3C00], dtype=np.uint16), n)


def main() -> int:
    if shutil.which("gcc") is None:
        print("SKIP: gcc not found")
        return 0
    checks = 0
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        tmp = Path(td)
        scalar = bind(build(tmp, "xeno_scalar", ["-DXENO_FORCE_SCALAR"]))
        avx2 = bind(build(tmp, "xeno_avx2", ["-mavx2", "-mbmi2", "-mfma"])) if IS_X86 else None
        for n in (BLK, 5 * BLK):
            for name, w in workloads(n):
                w = np.ascontiguousarray(w)
                for best in (False, True):
                    sp, so = compress(scalar, w, best)
                    tag = f"{name} n={n} {'v7e' if best else 'v7'}"
                    got = decompress(scalar, sp, so, n, best)
                    assert np.array_equal(got, w), f"scalar roundtrip failed: {tag}"
                    checks += 1
                    if avx2 is not None:
                        ap, ao = compress(avx2, w, best)
                        assert np.array_equal(sp, ap) and np.array_equal(so, ao), f"encoder mismatch: {tag}"
                        assert np.array_equal(decompress(avx2, sp, so, n, best), w), f"avx2<-scalar failed: {tag}"
                        assert np.array_equal(decompress(scalar, ap, ao, n, best), w), f"scalar<-avx2 failed: {tag}"
                        checks += 3
    mode = "scalar vs AVX2" if IS_X86 else "scalar only (non-x86 host)"
    print(f"PASS: {checks} checks, {mode}")
    return 0


def test_portable_parity() -> None:
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())
