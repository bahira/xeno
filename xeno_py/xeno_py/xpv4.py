"""ctypes bindings to the native XPv4 exact pruned vector engine (core/xeno_xpv4.h).

Provides zero-copy NumPy float32 interop for:
  - Exact Top-K / O1 retrieval (gamma=0 IP, gamma=1 isometric L2/RBF)
  - Optional INT8 pre-filter with exact FP32 re-rank (`build_i8` / `topk_i8`)
  - Out-of-core Super-Page paged mmap index (`XPv4Mmap` / `XPv4Index.save`)
  - Exact Two-Pass Thermal Window O2 Softmax (E_beta[V], ln Z, S, N_eff)
  - Parametric Dinkelbach Fractional Lifting
  - Zero-rebuild Active-Mask Sub-Query Marginalization
"""
import ctypes
import os
import sys
import numpy as np

from ._dll import load_cdll

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
_LIBNAME = "xeno_xpv4.dll" if sys.platform == "win32" else "libxeno_xpv4.so"
_LIB_CACHE = None


class XPv4Stats(ctypes.Structure):
    _fields_ = [
        ("pages_total", ctypes.c_uint64),
        ("pages_opened", ctypes.c_uint64),
        ("chunks_total", ctypes.c_uint64),
        ("chunks_opened", ctypes.c_uint64),
        ("vecs_evaluated", ctypes.c_uint64),
    ]

    def to_dict(self, n=None):
        d = {
            "pages_total": int(self.pages_total),
            "pages_opened": int(self.pages_opened),
            "chunks_total": int(self.chunks_total),
            "chunks_opened": int(self.chunks_opened),
            "vecs_evaluated": int(self.vecs_evaluated),
        }
        if n and n > 0:
            d["prune_ratio"] = max(0.0, 1.0 - float(self.vecs_evaluated) / float(n))
        return d


class XPv4SoftmaxResult(ctypes.Structure):
    _fields_ = [
        ("m_star", ctypes.c_float),
        ("best_idx", ctypes.c_uint32),
        ("ln_z", ctypes.c_double),
        ("entropy", ctypes.c_double),
        ("n_eff", ctypes.c_double),
        ("surviving_vecs", ctypes.c_uint64),
    ]


class XPv4DinkelbachResult(ctypes.Structure):
    _fields_ = [
        ("best_idx", ctypes.c_uint32),
        ("best_ratio", ctypes.c_double),
        ("iterations", ctypes.c_int),
    ]


def _candidates():
    for d in (
        os.path.join(_HERE, "_build"),
        _HERE,
        os.path.join(_REPO, "core"),
    ):
        p = os.path.join(d, _LIBNAME)
        if os.path.exists(p):
            yield p


def load_xpv4_lib():
    """Load and configure the native xeno_xpv4 shared library (cached)."""
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE

    lib_path = next(iter(_candidates()), None)
    if lib_path is None:
        raise FileNotFoundError(
            f"{_LIBNAME} not found in package or repo core/ directory. "
            "Compile with: gcc -O3 -march=native -ffp-contract=off -fopenmp "
            "-Wall -Wextra -Werror -std=c99 -shared -Icore core/xeno_xpv4_dll.c "
            "-o core/xeno_xpv4.dll -lm"
        )

    lib = load_cdll(lib_path)

    c_void_p = ctypes.c_void_p
    c_char_p = ctypes.c_char_p
    c_int = ctypes.c_int
    c_uint32 = ctypes.c_uint32
    c_uint64 = ctypes.c_uint64
    c_float = ctypes.c_float
    c_double = ctypes.c_double

    lib.xpv4_create.argtypes = [c_void_p, c_uint32, c_uint32]
    lib.xpv4_create.restype = c_void_p

    lib.xpv4_free.argtypes = [c_void_p]
    lib.xpv4_free.restype = None

    lib.xpv4_build_i8.argtypes = [c_void_p]
    lib.xpv4_build_i8.restype = c_int

    lib.xpv4_has_i8.argtypes = [c_void_p]
    lib.xpv4_has_i8.restype = c_int

    topk_args = [
        c_void_p,
        c_void_p,
        c_int,
        c_int,
        c_float,
        c_void_p,
        c_void_p,
        ctypes.POINTER(XPv4Stats),
    ]
    lib.xpv4_topk.argtypes = topk_args
    lib.xpv4_topk.restype = c_int

    lib.xpv4_topk_i8.argtypes = topk_args
    lib.xpv4_topk_i8.restype = c_int

    lib.xpv4_softmax_o2.argtypes = [
        c_void_p,
        c_void_p,
        c_void_p,
        c_uint32,
        c_double,
        c_double,
        c_int,
        c_float,
        c_void_p,
        ctypes.POINTER(XPv4SoftmaxResult),
        ctypes.POINTER(XPv4Stats),
    ]
    lib.xpv4_softmax_o2.restype = c_int

    lib.xpv4_dinkelbach.argtypes = [
        c_void_p,
        c_void_p,
        c_void_p,
        c_double,
        c_int,
        ctypes.POINTER(XPv4DinkelbachResult),
        ctypes.POINTER(XPv4Stats),
    ]
    lib.xpv4_dinkelbach.restype = c_int

    lib.xpv4_masked_topk.argtypes = [
        c_void_p,
        c_void_p,
        c_void_p,
        c_int,
        c_int,
        c_float,
        c_void_p,
        c_void_p,
        ctypes.POINTER(XPv4Stats),
    ]
    lib.xpv4_masked_topk.restype = c_int

    lib.xpv4_mmap_save.argtypes = [c_void_p, c_char_p]
    lib.xpv4_mmap_save.restype = c_int

    lib.xpv4_mmap_open.argtypes = [c_char_p]
    lib.xpv4_mmap_open.restype = c_void_p

    lib.xpv4_mmap_close.argtypes = [c_void_p]
    lib.xpv4_mmap_close.restype = None

    lib.xpv4_mmap_view.argtypes = [c_void_p]
    lib.xpv4_mmap_view.restype = c_void_p

    lib.xpv4_mmap_info.argtypes = [
        c_void_p,
        ctypes.POINTER(c_uint32),
        ctypes.POINTER(c_uint32),
        ctypes.POINTER(c_uint64),
        ctypes.POINTER(c_uint64),
        ctypes.POINTER(c_int),
    ]
    lib.xpv4_mmap_info.restype = c_int

    lib.xpv4_mmap_build_i8.argtypes = [c_void_p]
    lib.xpv4_mmap_build_i8.restype = c_int

    _LIB_CACHE = lib
    return lib


def _as_f32_1d(arr, expected_d, name):
    a = np.ascontiguousarray(arr, dtype=np.float32)
    if a.ndim != 1 or a.shape[0] != expected_d:
        a = a.reshape(-1)
        if a.shape[0] != expected_d:
            raise ValueError(f"{name} length {a.shape[0]} != index dim {expected_d}")
    return a


def _normalize_prefilter(prefilter):
    if prefilter is True:
        return "i8"
    if prefilter is False or prefilter is None:
        return "off"
    if prefilter in ("auto", "i8", "off"):
        return prefilter
    raise ValueError(f"Unsupported prefilter {prefilter!r}; expected 'auto', 'i8', or 'off'")


def _pack_active_mask(active_mask, d):
    n_words = (d + 63) // 64
    if isinstance(active_mask, (int, np.integer)):
        mask_int = int(active_mask)
        words = np.zeros(n_words, dtype=np.uint64)
        for w in range(n_words):
            words[w] = np.uint64((mask_int >> (64 * w)) & 0xFFFFFFFFFFFFFFFF)
        return words

    arr = np.asarray(active_mask)
    if arr.dtype == np.uint64 and arr.ndim == 1 and arr.shape[0] == n_words:
        return np.ascontiguousarray(arr, dtype=np.uint64)

    bool_mask = arr.reshape(-1)
    if bool_mask.shape[0] != d:
        raise ValueError(
            f"active_mask must be a bool mask of length {d}, uint64 bitmask of length {n_words}, or int"
        )
    bool_mask = bool_mask.astype(bool, copy=False)
    words = np.zeros(n_words, dtype=np.uint64)
    active_dims = np.flatnonzero(bool_mask)
    for idx in active_dims:
        i = int(idx)
        words[i >> 6] |= np.uint64(1 << (i & 63))
    return words


class _XPv4QueryBase:
    """Shared query, lifecycle, and INT8 pre-filter logic for in-RAM and mmap XPv4 views."""

    _auto_alloc_i8 = False

    def _view_ptr(self):
        raise NotImplementedError

    def _build_i8_native(self):
        raise NotImplementedError

    def close(self):
        raise NotImplementedError

    @property
    def closed(self):
        raise NotImplementedError

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _check_open(self):
        if self.closed:
            raise RuntimeError(f"{type(self).__name__} has been closed")

    @property
    def has_i8(self):
        """Return True if the INT8 pre-filter tier is available."""
        self._check_open()
        return bool(self._lib.xpv4_has_i8(self._view_ptr()))

    def _ensure_i8(self):
        rc = self._build_i8_native()
        if rc != 0:
            raise RuntimeError(f"xpv4_build_i8 failed with code {rc}")
        return self

    def build_i8(self):
        """Build the optional 1-byte/coord INT8 pre-filter tier for exact re-ranked Top-K."""
        self._check_open()
        self._ensure_i8()
        self._use_i8_for_topk = True
        return self

    def save(self, path):
        """Persist the XPv4 index (including its INT8 tier if built) as a 4 KiB-aligned .xpv4 file."""
        self._check_open()
        path_bytes = os.fsencode(os.fspath(path))
        rc = self._lib.xpv4_mmap_save(self._view_ptr(), path_bytes)
        if rc != 0:
            raise OSError(f"xpv4_mmap_save failed with code {rc} for {path!r}")

    def topk(self, query, k=10, gamma=0, score_scale=1.0, return_stats=False, prefilter=None):
        """Exact Top-K retrieval (0-miss certified).

        Args:
            query: 1D float32 array-like of length D.
            k: number of top results to return.
            gamma: 0 for inner product <Q, K_t>, 1 for isometric L2 (<Q, K_t> - 0.5*||K_t||^2).
            score_scale: multiplicative scale (>0); pass 0.0 or None for 1/sqrt(D).
            return_stats: if True, returns (indices, scores, stats_dict).
            prefilter: None (use instance default), 'auto', 'i8', or 'off'.
        """
        self._check_open()
        q = _as_f32_1d(query, self.d, "query")
        k_eff = min(int(k), self.n)
        if k_eff <= 0:
            raise ValueError(f"k must be > 0, got {k}")
        scale = 0.0 if score_scale is None else float(score_scale)
        mode = self._prefilter if prefilter is None else _normalize_prefilter(prefilter)

        use_i8 = False
        if mode == "i8":
            if not self.has_i8:
                self._ensure_i8()
            use_i8 = k_eff <= 64
        elif mode == "auto":
            use_i8 = self._use_i8_for_topk and k_eff <= 64

        out_idx = np.empty(k_eff, dtype=np.uint32)
        out_scr = np.empty(k_eff, dtype=np.float32)
        st = XPv4Stats()

        fn = self._lib.xpv4_topk_i8 if use_i8 else self._lib.xpv4_topk
        got = fn(
            self._view_ptr(),
            q.ctypes.data,
            k_eff,
            int(gamma),
            scale,
            out_idx.ctypes.data,
            out_scr.ctypes.data,
            ctypes.byref(st),
        )
        if got < 0:
            raise RuntimeError(f"xpv4_topk failed with code {got}")

        # Promote to INT8 pre-filter when 2-tier AABB/ball pruning evaluates most keys
        # (e.g., diffuse/uniform distributions) and the instance owns RAM or already maps INT8.
        if (
            mode == "auto"
            and not use_i8
            and k_eff <= 64
            and self.n >= 16384
            and st.vecs_evaluated > 0.55 * self.n
        ):
            if self.has_i8:
                self._use_i8_for_topk = True
            elif self._auto_alloc_i8:
                self.build_i8()

        out_idx = out_idx[:got]
        out_scr = out_scr[:got]
        if return_stats:
            return out_idx, out_scr, st.to_dict(self.n)
        return out_idx, out_scr

    def topk_i8(self, query, k=10, gamma=0, score_scale=1.0, return_stats=False):
        """Exact Top-K via the INT8 pre-filter + FP32 re-rank (auto-builds tier if absent)."""
        return self.topk(
            query,
            k=k,
            gamma=gamma,
            score_scale=score_scale,
            return_stats=return_stats,
            prefilter="i8",
        )

    def softmax_o2(
        self,
        query,
        values=None,
        beta=1.0,
        delta_cut=28.0,
        gamma=0,
        score_scale=1.0,
        return_stats=False,
    ):
        """Exact Two-Pass Thermal Window O2 Softmax (E_beta[V], ln Z, S, N_eff)."""
        self._check_open()
        q = _as_f32_1d(query, self.d, "query")
        if float(beta) <= 0.0:
            raise ValueError(f"beta must be > 0, got {beta}")
        scale = 0.0 if score_scale is None else float(score_scale)

        if values is not None:
            v_arr = np.ascontiguousarray(values, dtype=np.float32)
            if v_arr.ndim != 2 or v_arr.shape[0] != self.n:
                raise ValueError(f"values must have shape ({self.n}, Dv), got {v_arr.shape}")
            dv = int(v_arr.shape[1])
            v_ptr = v_arr.ctypes.data
        else:
            v_arr = None
            dv = self.d
            v_ptr = None

        ev_out = np.empty(dv, dtype=np.float32)
        res = XPv4SoftmaxResult()
        st = XPv4Stats()

        rc = self._lib.xpv4_softmax_o2(
            self._view_ptr(),
            q.ctypes.data,
            v_ptr,
            dv,
            float(beta),
            float(delta_cut),
            int(gamma),
            scale,
            ev_out.ctypes.data,
            ctypes.byref(res),
            ctypes.byref(st),
        )
        if rc != 0:
            raise RuntimeError(f"xpv4_softmax_o2 failed with code {rc}")

        out = {
            "ev": ev_out,
            "m_star": float(res.m_star),
            "best_idx": int(res.best_idx),
            "ln_z": float(res.ln_z),
            "entropy": float(res.entropy),
            "n_eff": float(res.n_eff),
            "surviving_vecs": int(res.surviving_vecs),
        }
        if return_stats:
            out["stats"] = st.to_dict(self.n)
        return out

    def dinkelbach(self, q_a, q_b, c_offset=1.0, max_iters=16, return_stats=False):
        """Exact Parametric Dinkelbach Fractional Lifting:
        max_t <q_a, K_t> / (<q_b, K_t> + c_offset).
        """
        self._check_open()
        qa = _as_f32_1d(q_a, self.d, "q_a")
        qb = _as_f32_1d(q_b, self.d, "q_b")
        res = XPv4DinkelbachResult()
        st = XPv4Stats()

        rc = self._lib.xpv4_dinkelbach(
            self._view_ptr(),
            qa.ctypes.data,
            qb.ctypes.data,
            float(c_offset),
            int(max_iters),
            ctypes.byref(res),
            ctypes.byref(st),
        )
        if rc != 0:
            raise RuntimeError(f"xpv4_dinkelbach failed with code {rc}")

        out = {
            "best_idx": int(res.best_idx),
            "best_ratio": float(res.best_ratio),
            "iterations": int(res.iterations),
        }
        if return_stats:
            out["stats"] = st.to_dict(self.n)
        return out

    def masked_topk(
        self,
        query,
        active_mask,
        k=10,
        gamma=0,
        score_scale=1.0,
        return_stats=False,
    ):
        """Zero-rebuild Active-Mask Sub-Query Marginalization Top-K."""
        self._check_open()
        q = _as_f32_1d(query, self.d, "query")
        mask_words = _pack_active_mask(active_mask, self.d)
        k_eff = min(int(k), self.n)
        if k_eff <= 0:
            raise ValueError(f"k must be > 0, got {k}")
        scale = 0.0 if score_scale is None else float(score_scale)

        out_idx = np.empty(k_eff, dtype=np.uint32)
        out_scr = np.empty(k_eff, dtype=np.float32)
        st = XPv4Stats()

        got = self._lib.xpv4_masked_topk(
            self._view_ptr(),
            q.ctypes.data,
            mask_words.ctypes.data,
            k_eff,
            int(gamma),
            scale,
            out_idx.ctypes.data,
            out_scr.ctypes.data,
            ctypes.byref(st),
        )
        if got < 0:
            raise RuntimeError(f"xpv4_masked_topk failed with code {got}")

        out_idx = out_idx[:got]
        out_scr = out_scr[:got]
        if return_stats:
            return out_idx, out_scr, st.to_dict(self.n)
        return out_idx, out_scr


class XPv4Index(_XPv4QueryBase):
    """Native AVX2/OpenMP XPv4 exact pruned retrieval index.

    Supports context-manager (`with XPv4Index(keys) as idx:`), optional INT8
    pre-filter (`prefilter='auto' | 'i8' | 'off'`), out-of-core `.xpv4` export
    (`idx.save(path)`), and automatic `__del__` cleanup of the native C handle.
    """

    _auto_alloc_i8 = True

    def __init__(self, keys, prefilter="auto"):
        self._ptr = None
        self._lib = load_xpv4_lib()
        self._prefilter = _normalize_prefilter(prefilter)
        self._use_i8_for_topk = False

        k_arr = np.ascontiguousarray(keys, dtype=np.float32)
        if k_arr.ndim != 2:
            raise ValueError(f"keys must be 2D (N, D), got shape {k_arr.shape}")
        n, d = k_arr.shape
        if n <= 0 or d <= 0 or d > 512:
            raise ValueError(f"Invalid keys shape ({n}, {d}); require N > 0 and 1 <= D <= 512")

        ptr = self._lib.xpv4_create(k_arr.ctypes.data, int(n), int(d))
        if not ptr:
            raise RuntimeError("xpv4_create failed (invalid dimensions or allocation error)")

        self._ptr = ctypes.c_void_p(ptr)
        self.n = int(n)
        self.d = int(d)

        if self._prefilter == "i8":
            self.build_i8()

    @property
    def closed(self):
        return self._ptr is None

    def _view_ptr(self):
        return self._ptr

    def _build_i8_native(self):
        return self._lib.xpv4_build_i8(self._ptr)

    def close(self):
        if self._ptr is not None:
            ptr = self._ptr
            self._ptr = None
            self._lib.xpv4_free(ptr)

    @classmethod
    def open_mmap(cls, path, prefilter="auto"):
        """Open a saved `.xpv4` file as an out-of-core paged `XPv4Mmap` index."""
        return XPv4Mmap(path, prefilter=prefilter)


class XPv4Mmap(_XPv4QueryBase):
    """Out-of-core Super-Page paged `.xpv4` index (Win32 MapViewOfFile / POSIX mmap).

    Keeps only the Tier-2 Super-Page table in RAM while mapping Tier-1 chunks,
    FP32 keys, and optional INT8 pre-filter arrays read-only from disk.
    """

    _auto_alloc_i8 = False

    def __init__(self, path, prefilter="auto"):
        self._mm_ptr = None
        self._view = None
        self._lib = load_xpv4_lib()
        self._prefilter = _normalize_prefilter(prefilter)
        self._use_i8_for_topk = False

        path_bytes = os.fsencode(os.fspath(path))
        mm_ptr = self._lib.xpv4_mmap_open(path_bytes)
        if not mm_ptr:
            raise OSError(f"Failed to open valid .xpv4 mmap index: {path!r}")

        self._mm_ptr = ctypes.c_void_p(mm_ptr)
        view_ptr = self._lib.xpv4_mmap_view(self._mm_ptr)
        if not view_ptr:
            self.close()
            raise RuntimeError(f"xpv4_mmap_view returned NULL for {path!r}")
        self._view = ctypes.c_void_p(view_ptr)

        n_c = ctypes.c_uint32()
        d_c = ctypes.c_uint32()
        fsz_c = ctypes.c_uint64()
        ram_c = ctypes.c_uint64()
        has_i8_c = ctypes.c_int()
        rc = self._lib.xpv4_mmap_info(
            self._mm_ptr,
            ctypes.byref(n_c),
            ctypes.byref(d_c),
            ctypes.byref(fsz_c),
            ctypes.byref(ram_c),
            ctypes.byref(has_i8_c),
        )
        if rc != 0:
            self.close()
            raise RuntimeError(f"xpv4_mmap_info failed with code {rc}")

        self.n = int(n_c.value)
        self.d = int(d_c.value)
        self.file_size = int(fsz_c.value)
        self.ram_header_bytes = int(ram_c.value)

        if self._prefilter == "i8":
            if not has_i8_c.value:
                self.build_i8()
            else:
                self._use_i8_for_topk = True

    @property
    def closed(self):
        return self._mm_ptr is None

    def _view_ptr(self):
        return self._view

    def _build_i8_native(self):
        return self._lib.xpv4_mmap_build_i8(self._mm_ptr)

    def close(self):
        if self._mm_ptr is not None:
            mm = self._mm_ptr
            self._mm_ptr = None
            self._view = None
            self._lib.xpv4_mmap_close(mm)
