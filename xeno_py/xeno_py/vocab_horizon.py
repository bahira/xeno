"""ctypes bindings for Vocabulary Horizon (core/xeno_vocab_horizon.h).

Certified exact AVX2 INT8 LM-head engine with 2-tier outward-rounded
Dual AABB (int8) ∩ L2 Ball geometric pruning and Top-Down Gumbel-Max
categorical sampling.
"""
import ctypes
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from ._dll import load_cdll

__all__ = ["VocabHorizon", "XenoVHStats", "load_vocab_horizon_lib"]

_HERE = os.path.dirname(os.path.abspath(__file__))
_PKG_ROOT = os.path.dirname(_HERE)
_REPO = os.path.dirname(_PKG_ROOT)
_LIBNAME = (
    "xeno_vocab_horizon.dll"
    if sys.platform == "win32"
    else ("libxeno_vocab_horizon.dylib" if sys.platform == "darwin" else "libxeno_vocab_horizon.so")
)
_ALT_LIBNAMES = (
    (_LIBNAME, "libxeno_vocab_horizon.so") if sys.platform == "darwin" else (_LIBNAME,)
)
_WIN_MINGW_GCC = r"C:\ProgramData\mingw64\mingw64\bin\gcc.exe"
_LIB_CACHE = None


class XenoVHStats(ctypes.Structure):
    """Per-query pruning and evaluation statistics from Vocabulary Horizon."""

    _fields_ = [
        ("pages_total", ctypes.c_uint32),
        ("pages_opened", ctypes.c_uint32),
        ("blocks_total", ctypes.c_uint32),
        ("blocks_opened", ctypes.c_uint32),
        ("rows_eval", ctypes.c_uint32),
        ("used_fallback", ctypes.c_int),
    ]

    def to_dict(self, vocab=None):
        d = {
            "pages_total": int(self.pages_total),
            "pages_opened": int(self.pages_opened),
            "blocks_total": int(self.blocks_total),
            "blocks_opened": int(self.blocks_opened),
            "rows_eval": int(self.rows_eval),
            "used_fallback": bool(self.used_fallback),
        }
        if vocab and vocab > 0:
            d["prune_ratio"] = max(0.0, 1.0 - float(self.rows_eval) / float(vocab))
        return d


def _candidates():
    for d in (
        os.path.join(_HERE, "_build"),
        os.path.join(_PKG_ROOT, "_build"),
        _HERE,
        os.path.join(_REPO, "core"),
    ):
        for name in _ALT_LIBNAMES:
            p = os.path.join(d, name)
            if os.path.exists(p):
                yield p


def _find_compiler():
    env_cc = os.environ.get("CC")
    if env_cc:
        return env_cc
    for name in ("gcc", "cc"):
        found = shutil.which(name)
        if found:
            return found
    if sys.platform == "win32" and os.path.isfile(_WIN_MINGW_GCC):
        return _WIN_MINGW_GCC
    return "gcc"


def _build():
    """Compile core/xeno_vocab_horizon_dll.c into _build/ if prebuilt lib is absent."""
    core_dir = os.path.join(_REPO, "core")
    src_c = os.path.join(core_dir, "xeno_vocab_horizon_dll.c")
    if not os.path.isfile(src_c):
        raise FileNotFoundError(
            f"{_LIBNAME} not found and source {src_c!r} is missing"
        )

    cc = _find_compiler()
    arch = platform.machine().lower()
    use_avx2 = arch in ("x86_64", "amd64") and not os.environ.get("XENO_FORCE_SCALAR")
    use_neon = arch in ("aarch64", "arm64") and not os.environ.get("XENO_FORCE_SCALAR")

    flag_sets = []
    if use_avx2:
        flag_sets.append(["-O3", "-mavx2", "-mfma", "-ffp-contract=off"])
    elif use_neon:
        flag_sets.append(["-O3", "-ffp-contract=off"])
    flag_sets.append(["-O2", "-ffp-contract=off"])

    common_flags = ["-Wall", "-Wextra", "-Werror", "-std=c99", "-shared"]
    if sys.platform == "darwin":
        common_flags.append("-fPIC")
        if os.environ.get("XENO_VH_OPENMP", "0") == "1":
            common_flags.append("-fopenmp")
    elif sys.platform != "win32":
        common_flags.append("-fPIC")
        if os.environ.get("XENO_VH_OPENMP", "1") == "1":
            common_flags.append("-fopenmp")
    else:
        if os.environ.get("XENO_VH_OPENMP") == "1":
            common_flags.append("-fopenmp")

    build_dirs = (
        os.path.join(_HERE, "_build"),
        os.path.join(_PKG_ROOT, "_build"),
        os.path.join(tempfile.gettempdir(), "xeno_py_vh_build"),
    )

    last_err = None
    for d in build_dirs:
        try:
            os.makedirs(d, exist_ok=True)
        except OSError as exc:
            last_err = exc
            continue
        out = os.path.join(d, _LIBNAME)
        for opt_flags in flag_sets:
            cmd = [cc, *opt_flags, *common_flags, "-I", core_dir, src_c, "-o", out, "-lm"]
            try:
                subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                return out
            except (OSError, subprocess.CalledProcessError) as exc:
                last_err = exc
                continue

    raise RuntimeError(f"Failed to compile {_LIBNAME}: {last_err}")


def load_vocab_horizon_lib():
    """Load and configure the native xeno_vocab_horizon shared library (cached)."""
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE

    lib_path = next(iter(_candidates()), None) or _build()
    if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
        mingw_dir = os.path.dirname(_WIN_MINGW_GCC)
        if os.path.isdir(mingw_dir):
            try:
                os.add_dll_directory(mingw_dir)
            except OSError:
                pass

    lib = load_cdll(lib_path)

    c_void_p = ctypes.c_void_p
    c_int = ctypes.c_int
    c_uint32 = ctypes.c_uint32
    c_uint64 = ctypes.c_uint64
    c_float = ctypes.c_float
    c_double = ctypes.c_double

    lib.xeno_vh_create.argtypes = [c_void_p, c_void_p, c_uint32, c_uint32]
    lib.xeno_vh_create.restype = c_void_p

    lib.xeno_vh_destroy.argtypes = [c_void_p]
    lib.xeno_vh_destroy.restype = None

    lib.xeno_vh_lib_dense_logits.argtypes = [c_void_p, c_void_p, c_void_p]
    lib.xeno_vh_lib_dense_logits.restype = c_int

    lib.xeno_vh_lib_argmax.argtypes = [
        c_void_p,
        c_void_p,
        ctypes.POINTER(c_uint32),
        ctypes.POINTER(c_float),
        ctypes.POINTER(XenoVHStats),
    ]
    lib.xeno_vh_lib_argmax.restype = c_int

    lib.xeno_vh_lib_topk.argtypes = [
        c_void_p,
        c_void_p,
        c_int,
        c_void_p,
        c_void_p,
        ctypes.POINTER(XenoVHStats),
    ]
    lib.xeno_vh_lib_topk.restype = c_int

    lib.xeno_vh_lib_sample_certified.argtypes = [
        c_void_p,
        c_void_p,
        c_float,
        c_uint64,
        ctypes.POINTER(c_uint32),
        ctypes.POINTER(c_double),
        ctypes.POINTER(XenoVHStats),
    ]
    lib.xeno_vh_lib_sample_certified.restype = c_int

    lib.xeno_vh_lib_sample_dense_oracle.argtypes = [
        c_void_p,
        c_void_p,
        c_float,
        c_uint64,
        ctypes.POINTER(c_uint32),
        ctypes.POINTER(c_double),
    ]
    lib.xeno_vh_lib_sample_dense_oracle.restype = c_int

    lib.xeno_vh_lib_masked_argmax.argtypes = [
        c_void_p,
        c_void_p,
        c_void_p,
        ctypes.POINTER(c_uint32),
        ctypes.POINTER(c_float),
        ctypes.POINTER(XenoVHStats),
    ]
    lib.xeno_vh_lib_masked_argmax.restype = c_int

    lib.xeno_vh_lib_masked_topk.argtypes = [
        c_void_p,
        c_void_p,
        c_int,
        c_void_p,
        c_void_p,
        c_void_p,
        ctypes.POINTER(c_uint32),
        ctypes.POINTER(XenoVHStats),
    ]
    lib.xeno_vh_lib_masked_topk.restype = c_int

    lib.xeno_vh_lib_verify_draft.argtypes = [
        c_void_p,
        c_void_p,
        c_uint32,
        ctypes.POINTER(c_int),
        ctypes.POINTER(c_float),
        ctypes.POINTER(XenoVHStats),
    ]
    lib.xeno_vh_lib_verify_draft.restype = c_int

    _LIB_CACHE = lib
    return lib


def _as_contiguous_f32(arr, ndim, name):
    a = np.ascontiguousarray(arr, dtype=np.float32)
    if a.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}D, got shape {a.shape}")
    if a.dtype != np.float32 or not a.flags["C_CONTIGUOUS"]:
        raise ValueError(f"{name} must be contiguous float32")
    return a


class VocabHorizon:
    """Certified exact AVX2 INT8 LM-head engine (core/xeno_vocab_horizon.h).

    Supports context-manager (`with VocabHorizon(W, bias) as vh:`) and safe
    automatic cleanup of native memory via `.close()` and `__del__`.
    """

    def __init__(self, weights, bias=None):
        self._ptr = None
        self._lib = load_vocab_horizon_lib()

        w_arr = _as_contiguous_f32(weights, 2, "weights")
        v, d = w_arr.shape
        if v <= 0 or d <= 0:
            raise ValueError(f"weights must have positive shape (V, D), got {(v, d)}")

        b_ptr = None
        if bias is not None:
            b_arr = _as_contiguous_f32(bias, 1, "bias")
            if b_arr.shape[0] != v:
                raise ValueError(f"bias length {b_arr.shape[0]} != vocab {v}")
            b_ptr = b_arr.ctypes.data

        ptr = self._lib.xeno_vh_create(w_arr.ctypes.data, b_ptr, int(v), int(d))
        if not ptr:
            raise RuntimeError("xeno_vh_create failed (invalid dimensions or allocation error)")

        self._ptr = ctypes.c_void_p(ptr)
        self.vocab = int(v)
        self.dim = int(d)
        self.has_bias = bias is not None

    @property
    def closed(self):
        return self._ptr is None

    def _check_open(self):
        if self._ptr is None:
            raise RuntimeError("VocabHorizon has been closed")

    def _validate_x(self, x):
        x_arr = _as_contiguous_f32(x, 1, "x")
        if x_arr.shape[0] != self.dim:
            raise ValueError(f"x length {x_arr.shape[0]} != dim {self.dim}")
        return x_arr

    def close(self):
        if self._ptr is not None:
            ptr = self._ptr
            self._ptr = None
            self._lib.xeno_vh_destroy(ptr)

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

    def dense_logits(self, x):
        """Compute dense AVX2 INT8 reference logits of shape (V,) float32."""
        self._check_open()
        x_arr = self._validate_x(x)
        logits = np.empty(self.vocab, dtype=np.float32)
        rc = self._lib.xeno_vh_lib_dense_logits(
            self._ptr, x_arr.ctypes.data, logits.ctypes.data
        )
        if rc != 0:
            raise RuntimeError(f"xeno_vh_lib_dense_logits failed with code {rc}")
        return logits

    def argmax(self, x, return_stats=False):
        """Exact certified Top-1 token and score (0-miss vs dense INT8 logits)."""
        self._check_open()
        x_arr = self._validate_x(x)
        out_id = ctypes.c_uint32()
        out_score = ctypes.c_float()
        st = XenoVHStats()
        rc = self._lib.xeno_vh_lib_argmax(
            self._ptr,
            x_arr.ctypes.data,
            ctypes.byref(out_id),
            ctypes.byref(out_score),
            ctypes.byref(st),
        )
        if rc != 0:
            raise RuntimeError(f"xeno_vh_lib_argmax failed with code {rc}")
        if return_stats:
            return int(out_id.value), float(out_score.value), st.to_dict(self.vocab)
        return int(out_id.value), float(out_score.value)

    def topk(self, x, k=10, return_stats=False):
        """Exact certified Top-K token IDs and scores (0-miss vs dense INT8 logits)."""
        self._check_open()
        x_arr = self._validate_x(x)
        k_int = int(k)
        if k_int <= 0:
            raise ValueError(f"k must be > 0, got {k}")
        k_eff = min(k_int, self.vocab)

        out_ids = np.empty(k_eff, dtype=np.uint32)
        out_scores = np.empty(k_eff, dtype=np.float32)
        st = XenoVHStats()
        rc = self._lib.xeno_vh_lib_topk(
            self._ptr,
            x_arr.ctypes.data,
            k_eff,
            out_ids.ctypes.data,
            out_scores.ctypes.data,
            ctypes.byref(st),
        )
        if rc != 0:
            raise RuntimeError(f"xeno_vh_lib_topk failed with code {rc}")
        if return_stats:
            return out_ids, out_scores, st.to_dict(self.vocab)
        return out_ids, out_scores

    def sample_certified(self, x, seed=0, temperature=1.0, return_stats=False):
        """Exact certified Top-Down Gumbel-Max categorical sample -> (token_id, gscore)."""
        self._check_open()
        x_arr = self._validate_x(x)
        temp = float(temperature)
        if not math.isfinite(temp) or temp <= 0.0:
            raise ValueError(f"temperature must be finite and > 0, got {temperature}")
        seed_int = int(seed)
        if seed_int < 0:
            raise ValueError(f"seed must be >= 0, got {seed}")

        out_id = ctypes.c_uint32()
        out_gscore = ctypes.c_double()
        st = XenoVHStats()
        rc = self._lib.xeno_vh_lib_sample_certified(
            self._ptr,
            x_arr.ctypes.data,
            temp,
            seed_int,
            ctypes.byref(out_id),
            ctypes.byref(out_gscore),
            ctypes.byref(st),
        )
        if rc != 0:
            raise RuntimeError(f"xeno_vh_lib_sample_certified failed with code {rc}")
        if return_stats:
            return int(out_id.value), float(out_gscore.value), st.to_dict(self.vocab)
        return int(out_id.value), float(out_gscore.value)

    def sample_dense_oracle(self, x, seed=0, temperature=1.0):
        """Dense reference Gumbel-Max sample using the same RNG tree -> (token_id, gscore)."""
        self._check_open()
        x_arr = self._validate_x(x)
        temp = float(temperature)
        if not math.isfinite(temp) or temp <= 0.0:
            raise ValueError(f"temperature must be finite and > 0, got {temperature}")
        seed_int = int(seed)
        if seed_int < 0:
            raise ValueError(f"seed must be >= 0, got {seed}")

        out_id = ctypes.c_uint32()
        out_gscore = ctypes.c_double()
        rc = self._lib.xeno_vh_lib_sample_dense_oracle(
            self._ptr,
            x_arr.ctypes.data,
            temp,
            seed_int,
            ctypes.byref(out_id),
            ctypes.byref(out_gscore),
        )
        if rc != 0:
            raise RuntimeError(f"xeno_vh_lib_sample_dense_oracle failed with code {rc}")
        return int(out_id.value), float(out_gscore.value)

    def _pack_allowed_mask(self, allowed_mask):
        if allowed_mask is None:
            return None
        n_words = (self.vocab + 63) // 64
        arr = np.asarray(allowed_mask)
        if arr.dtype == np.uint64 and arr.ndim == 1 and arr.shape[0] == n_words:
            return np.ascontiguousarray(arr, dtype=np.uint64)
        bool_mask = np.asarray(allowed_mask, dtype=bool)
        if bool_mask.ndim != 1 or bool_mask.shape[0] != self.vocab:
            raise ValueError(
                f"allowed_mask must have shape ({self.vocab},) or ({n_words},) uint64, got {bool_mask.shape}"
            )
        words = np.zeros(n_words, dtype=np.uint64)
        idx = np.flatnonzero(bool_mask).astype(np.uint64)
        if idx.size:
            np.bitwise_or.at(words, idx >> np.uint64(6), np.uint64(1) << (idx & np.uint64(63)))
        return words

    def masked_argmax(self, x, allowed_mask, return_stats=False):
        """Grammar-masked certified Top-1 over allowed_mask (0 misses vs masked dense logits)."""
        self._check_open()
        x_arr = self._validate_x(x)
        mask_u64 = self._pack_allowed_mask(allowed_mask)
        mask_ptr = mask_u64.ctypes.data if mask_u64 is not None else None
        out_id = ctypes.c_uint32()
        out_score = ctypes.c_float()
        st = XenoVHStats()
        rc = self._lib.xeno_vh_lib_masked_argmax(
            self._ptr,
            x_arr.ctypes.data,
            mask_ptr,
            ctypes.byref(out_id),
            ctypes.byref(out_score),
            ctypes.byref(st),
        )
        if rc != 0:
            raise RuntimeError(f"xeno_vh_lib_masked_argmax failed with code {rc} (empty or invalid mask)")
        if return_stats:
            return int(out_id.value), float(out_score.value), st.to_dict(self.vocab)
        return int(out_id.value), float(out_score.value)

    def masked_topk(self, x, k=10, allowed_mask=None, return_stats=False):
        """Grammar-masked certified Top-K over allowed_mask (0 misses vs masked dense logits)."""
        self._check_open()
        x_arr = self._validate_x(x)
        k_int = int(k)
        if k_int <= 0:
            raise ValueError(f"k must be > 0, got {k}")
        k_eff = min(k_int, self.vocab)
        mask_u64 = self._pack_allowed_mask(allowed_mask)
        mask_ptr = mask_u64.ctypes.data if mask_u64 is not None else None
        out_ids = np.empty(k_eff, dtype=np.uint32)
        out_scores = np.empty(k_eff, dtype=np.float32)
        out_cnt = ctypes.c_uint32()
        st = XenoVHStats()
        rc = self._lib.xeno_vh_lib_masked_topk(
            self._ptr,
            x_arr.ctypes.data,
            k_eff,
            mask_ptr,
            out_ids.ctypes.data,
            out_scores.ctypes.data,
            ctypes.byref(out_cnt),
            ctypes.byref(st),
        )
        if rc != 0:
            raise RuntimeError(f"xeno_vh_lib_masked_topk failed with code {rc} (empty or invalid mask)")
        cnt = int(out_cnt.value)
        if return_stats:
            return out_ids[:cnt], out_scores[:cnt], st.to_dict(self.vocab)
        return out_ids[:cnt], out_scores[:cnt]

    def verify_draft(self, x, draft_id, return_stats=False):
        """Speculative decoding early-accept: True iff draft_id is the exact dense INT8 argmax."""
        self._check_open()
        x_arr = self._validate_x(x)
        did = int(draft_id)
        if did < 0 or did >= self.vocab:
            raise ValueError(f"draft_id {did} out of range [0, {self.vocab})")
        accepted = ctypes.c_int()
        draft_score = ctypes.c_float()
        st = XenoVHStats()
        rc = self._lib.xeno_vh_lib_verify_draft(
            self._ptr,
            x_arr.ctypes.data,
            did,
            ctypes.byref(accepted),
            ctypes.byref(draft_score),
            ctypes.byref(st),
        )
        if rc != 0:
            raise RuntimeError(f"xeno_vh_lib_verify_draft failed with code {rc}")
        if return_stats:
            return bool(accepted.value), float(draft_score.value), st.to_dict(self.vocab)
        return bool(accepted.value), float(draft_score.value)
