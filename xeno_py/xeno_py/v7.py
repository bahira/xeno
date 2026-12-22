"""ctypes bindings to the XENO v7 BF16 codec (core/xeno_core.h).

Loads the prebuilt xeno_core.dll / libxeno_core.so shipped with the package,
falling back to the repo core/ directory, then to a local gcc build cache.
"""
import ctypes, os, platform, subprocess, sys, tempfile

from ._dll import load_cdll

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))  # package source inside the xeno repo
_LIBNAME = "xeno_core.dll" if sys.platform == "win32" else ("libxeno_core.dylib" if sys.platform == "darwin" else "libxeno_core.so")
_ALT_LIBNAMES = (_LIBNAME, "libxeno_core.so") if sys.platform == "darwin" else (_LIBNAME,)
CORE_HDR = os.path.join(_HERE, "xeno_cross.h")

def _candidates():
    for d in (os.path.join(_HERE, "_build"), _HERE, os.path.join(_REPO, "core")):
        for name in _ALT_LIBNAMES:
            p = os.path.join(d, name)
            if os.path.exists(p):
                yield p

def _build():
    """POSIX fallback: compile the bundled header-only codec on first import."""
    if not os.path.exists(CORE_HDR):
        raise FileNotFoundError("xeno_core binary not found and xeno_cross.h is not bundled")
    cc = os.environ.get("CC", "clang" if sys.platform == "darwin" else "gcc")
    flags = ["-O3"]
    if sys.platform != "darwin":
        flags.append("-fopenmp")
    if platform.machine().lower() in ("x86_64", "amd64") and not os.environ.get("XENO_FORCE_SCALAR"):
        flags += ["-mavx2", "-mbmi2", "-mfma"]  # ARM64 NEON uses <arm_neon.h> automatically without x86 flags
    elif platform.machine().lower() in ("aarch64", "arm64") and not os.environ.get("XENO_FORCE_SCALAR"):
        flags += ["-mcpu=native", "-fno-math-errno"]
    for d in (os.path.join(_HERE, "_build"), os.path.join(tempfile.gettempdir(), "xeno_py_build")):
        try:
            os.makedirs(d, exist_ok=True)
            tmp_c = os.path.join(d, "xeno_api.c")
            out = os.path.join(d, _LIBNAME)
            with open(tmp_c, "w") as f: f.write('#include "xeno_cross.h"\n')
            subprocess.check_call([cc, *flags,
                                   "-shared", "-fPIC", "-I", _HERE, tmp_c, "-o", out, "-lm"])
            return out
        except OSError:
            continue
    raise RuntimeError("no writable build directory for the XENO codec")

def load():
    """Return the loaded xeno_core shared library."""
    p = next(iter(_candidates()), None) or _build()
    lib = load_cdll(p)
    lib.xeno_compress_bf16.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p]
    lib.xeno_compress_bf16.restype = ctypes.c_size_t
    lib.xeno_decompress_bf16.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    lib.xeno_decompress_bf16.restype = None
    lib.xeno_compress_bf16_best.argtypes = lib.xeno_compress_bf16.argtypes
    lib.xeno_compress_bf16_best.restype = ctypes.c_size_t
    lib.xeno_decompress_bf16_best.argtypes = lib.xeno_decompress_bf16.argtypes
    lib.xeno_decompress_bf16_best.restype = None
    if hasattr(lib, "xeno_compress_bf16_v7e4"):
        lib.xeno_compress_bf16_v7e4.argtypes = lib.xeno_compress_bf16.argtypes
        lib.xeno_compress_bf16_v7e4.restype = ctypes.c_size_t
    return lib

lib = load()
BLK = 16384

def _addr(buf):
    """Storage address of a numpy array / torch tensor / buffer (never copies).

    Read-only inputs (``bytes``, ``memoryview`` over a read-only ``mmap``) are
    wrapped by ``np.frombuffer``: it exposes the data pointer while keeping the
    buffer zero-copy, unlike ``ctypes.c_char.from_buffer`` which needs a
    writable buffer.
    """
    ptr = getattr(buf, "data_ptr", None)
    if ptr is not None:                      # torch tensor
        return ptr()
    try:
        return buf.ctypes.data               # numpy ndarray
    except AttributeError:
        pass
    import numpy as np
    try:
        return np.frombuffer(buf, dtype=np.uint8).ctypes.data   # bytes / memoryview
    except TypeError:
        return ctypes.addressof(ctypes.c_char.from_buffer(buf))

def _compress(w, fn):
    import numpy as np
    w = np.ascontiguousarray(w, dtype=np.uint16).ravel()
    n = w.size
    if n % BLK: w = np.pad(w, (0, BLK - n % BLK)); n = w.size
    nblk = n // BLK
    off = np.zeros(nblk, dtype=np.uint64 if ctypes.sizeof(ctypes.c_size_t) == 8 else np.uint32)
    out = np.empty(nblk * (24 + BLK // 2 + BLK * 4) + 64, dtype=np.uint8)
    csz = int(fn(w.ctypes.data, n, out.ctypes.data, off.ctypes.data))
    return out[:csz].copy(), off[: nblk].astype(np.uint64).tobytes()

def _decompress(payload, off_bytes, n, fn):
    import numpy as np
    nblk = len(off_bytes) // 8
    off = np.frombuffer(off_bytes, dtype=np.uint64)
    out = np.empty(nblk * BLK, dtype=np.uint16)
    fn(payload.ctypes.data, off.ctypes.data, nblk * BLK, out.ctypes.data)
    return out[:n]

def compress_bf16(w):
    """Compress a uint16 BF16 array. Per block picks v7, entropy-coded or raw. -> (bytes, offsets)"""
    return _compress(w, lib.xeno_compress_bf16_best)

def compress_bf16_v7e4(w):
    """Fast direct mode-3 (v7e4 4-stream range coder) compression with mode-2 raw fallback."""
    fn = getattr(lib, "xeno_compress_bf16_v7e4", None)
    if fn is not None:
        return _compress(w, fn)
    prev = os.environ.get("XENO_PREFER_V7E4")
    os.environ["XENO_PREFER_V7E4"] = "1"
    try:
        return _compress(w, lib.xeno_compress_bf16_best)
    finally:
        if prev is None:
            os.environ.pop("XENO_PREFER_V7E4", None)
        else:
            os.environ["XENO_PREFER_V7E4"] = prev

def decompress_bf16(payload, off_bytes, n):
    """Inverse of compress_bf16. n = original element count."""
    return _decompress(payload, off_bytes, n, lib.xeno_decompress_bf16_best)

def decompress_bf16_into(payload, off_bytes, n, out, *, fn=None):
    """Decode in place into a caller-owned uint16 buffer (zero-copy mmap path).

    ``payload`` / ``off_bytes`` may be ``memoryview`` slices of an ``mmap``
    (nothing is copied) and ``out`` may be ``torch.empty(...).view(torch.uint16)``
    or a NumPy array, so the whole decode is a single pass with no staging
    copy. ``n`` must be a multiple of :data:`BLK` (see
    ``xeno_py.native.padded_n``); returns ``out``. Benchmarks live in
    ``benchmarks/bench_xnt_load.py``.
    """
    fn = fn or lib.xeno_decompress_bf16_best
    if n % BLK:
        raise ValueError(f"{n} elements is not a whole number of {BLK}-element blocks")
    if n:
        fn(_addr(payload), _addr(off_bytes), int(n), _addr(out))
    return out

def compress_bf16_v7(w):
    """Fixed-format v7 (4-bit exponent codes), kept for format comparison."""
    return _compress(w, lib.xeno_compress_bf16)

def decompress_bf16_v7(payload, off_bytes, n):
    return _decompress(payload, off_bytes, n, lib.xeno_decompress_bf16)
