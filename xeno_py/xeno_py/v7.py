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

def _validate_offsets(payload, off_bytes, n, mode_byte=False):
    """Validate v7 payload & block offset table before entering native C code.

    Prevents out-of-bounds reads/writes (0xC0000005 / SIGSEGV) on corrupted
    ``off_bytes`` or truncated payloads.

    ``mode_byte`` selects the block layout: the best-of format writes
    ``[u8 mode][3 pad][u32 total][payload]`` per block, while legacy
    ``xeno_compress_bf16`` blocks start with ``XenoV7Hdr`` (lut16), not a mode tag.
    """
    import numpy as np

    if n < 0:
        raise ValueError(f"v7 element count must be >= 0, got {n}")
    if len(off_bytes) % 8 != 0:
        raise ValueError(f"v7 off_bytes length must be a multiple of 8, got {len(off_bytes)}")
    nblk = len(off_bytes) // 8
    if n == 0:
        return nblk, None
    need_blk = (n + BLK - 1) // BLK
    if nblk < need_blk:
        raise ValueError(f"v7 offset table has {nblk} blocks, need >= {need_blk} for n={n}")
    pay_u8 = payload if (isinstance(payload, np.ndarray) and payload.dtype == np.uint8) else np.frombuffer(payload, dtype=np.uint8)
    pay_len = int(pay_u8.size)
    off = np.frombuffer(off_bytes, dtype=np.uint64)
    if pay_len < 8:
        raise ValueError(f"v7 payload too small ({pay_len} B)")
    # Block offsets must be monotonic and leave room for the 8-byte block header.
    if int(off[0]) > pay_len - 8 or int(off[nblk - 1]) > pay_len - 8:
        raise ValueError(f"v7 block offset out of bounds (payload_len={pay_len})")
    if nblk > 1 and bool(np.any(off[1:] <= off[:-1])):
        raise ValueError("v7 block offsets are not strictly increasing")
    for b in range(nblk):
        o = int(off[b])
        end = int(off[b + 1]) if b + 1 < nblk else pay_len
        if end - o < 8:
            raise ValueError(f"v7 block {b} truncated ({end - o} B < 8 B header)")
        if mode_byte:
            mode = int(pay_u8[o])
            if mode not in (0, 1, 2, 3):
                raise ValueError(f"v7 block {b} has invalid mode byte {mode}")
            if mode == 2 and (end - o) < 8 + BLK * 2:
                raise ValueError(f"v7 raw block {b} truncated ({end - o} B < {8 + BLK * 2} B)")
    return nblk, off

def _decompress(payload, off_bytes, n, fn, mode_byte=False):
    import numpy as np
    if n == 0:
        return np.empty(0, dtype=np.uint16)
    nblk, off = _validate_offsets(payload, off_bytes, n, mode_byte=mode_byte)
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
    return _decompress(payload, off_bytes, n, lib.xeno_decompress_bf16_best, mode_byte=True)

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
        _validate_offsets(payload, off_bytes, int(n), mode_byte=(fn is lib.xeno_decompress_bf16_best))
        fn(_addr(payload), _addr(off_bytes), int(n), _addr(out))
    return out

def compress_bf16_v7(w):
    """Fixed-format v7 (4-bit exponent codes), kept for format comparison."""
    return _compress(w, lib.xeno_compress_bf16)

def decompress_bf16_v7(payload, off_bytes, n):
    return _decompress(payload, off_bytes, n, lib.xeno_decompress_bf16, mode_byte=False)
