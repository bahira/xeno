"""ctypes bindings for core/xeno_zipkv.h (SplitZip BF16/FP8, AdaCode BF16, ZipFusion Slab & Attention).

Pure Python + NumPy + stdlib at import time (ZERO PyTorch dependency).
"""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

from ._dll import load_cdll

__all__ = [
    "XENO_FP8_E5M2",
    "XENO_FP8_E4M3",
    "SplitZipBf16Packet",
    "SplitZipFp8Packet",
    "AdaCodeBf16Packet",
    "SplitZipBf16Codec",
    "SplitZipFp8Codec",
    "AdaCodeBf16Codec",
    "ZipSlabHandle",
    "ZipSlabStats",
    "ZipSlabKVCache",
    "ZipKvPageBox",
    "ZipKvBnbStats",
    "build_zipkv_page_box",
    "zipkv_attend_nibble12",
    "zipkv_attend_bnb_nibble12",
    "FragPackBf16Tile",
    "fragpack_bf16_encode",
    "fragpack_bf16_decode",
    "fragpack_attend_f32",
    "load_zipkv_lib",
]

XENO_FP8_E5M2 = 0
XENO_FP8_E4M3 = 1

_HERE = os.path.dirname(os.path.abspath(__file__))
_PKG_ROOT = os.path.dirname(_HERE)
_REPO = os.path.dirname(_PKG_ROOT)
_LIBNAME = (
    "xeno_zipkv.dll"
    if sys.platform == "win32"
    else ("libxeno_zipkv.dylib" if sys.platform == "darwin" else "libxeno_zipkv.so")
)
_LIB_CACHE = None


class _CSplitZipBf16Codebook(ctypes.Structure):
    _fields_ = [
        ("exp_to_code", ctypes.c_uint8 * 256),
        ("code_to_exp", ctypes.c_uint8 * 16),
    ]


class _CSplitZipFp8Codebook(ctypes.Structure):
    _fields_ = [
        ("fmt", ctypes.c_uint32),
        ("exp_to_code", ctypes.c_uint8 * 32),
        ("code_to_exp", ctypes.c_uint8 * 8),
    ]


class _CAdaCodePlan(ctypes.Structure):
    _fields_ = [
        ("k_bits", ctypes.c_uint32),
        ("e_base", ctypes.c_uint8),
        ("escape_count", ctypes.c_size_t),
        ("est_bytes", ctypes.c_size_t),
    ]


class _CZipKvPageView(ctypes.Structure):
    _fields_ = [
        ("k_codes", ctypes.POINTER(ctypes.c_uint8)),
        ("k_sm", ctypes.POINTER(ctypes.c_uint8)),
        ("k_esc_pos", ctypes.POINTER(ctypes.c_uint32)),
        ("k_esc_exp", ctypes.POINTER(ctypes.c_uint8)),
        ("k_esc_count", ctypes.c_size_t),
        ("v_codes", ctypes.POINTER(ctypes.c_uint8)),
        ("v_sm", ctypes.POINTER(ctypes.c_uint8)),
        ("v_esc_pos", ctypes.POINTER(ctypes.c_uint32)),
        ("v_esc_exp", ctypes.POINTER(ctypes.c_uint8)),
        ("v_esc_count", ctypes.c_size_t),
        ("n_tokens", ctypes.c_uint32),
    ]


class _CZipKvPageBox(ctypes.Structure):
    _fields_ = [
        ("k_scale", ctypes.c_float),
        ("v_max_abs", ctypes.c_float),
        ("k_min", ctypes.POINTER(ctypes.c_int8)),
        ("k_max", ctypes.POINTER(ctypes.c_int8)),
    ]


class _CZipKvBnbStats(ctypes.Structure):
    _fields_ = [
        ("pages_total", ctypes.c_uint32),
        ("pages_decoded", ctypes.c_uint32),
        ("pages_pruned", ctypes.c_uint32),
        ("tokens_decoded", ctypes.c_uint32),
        ("tokens_pruned", ctypes.c_uint32),
        ("certified_err_ub", ctypes.c_double),
        ("pruned_mass_ub", ctypes.c_double),
    ]


class _CZipSlabHandle(ctypes.Structure):
    _fields_ = [
        ("slab_idx", ctypes.c_uint32),
        ("slot_idx", ctypes.c_uint32),
        ("layer", ctypes.c_uint32),
        ("slab_class", ctypes.c_uint32),
        ("valid", ctypes.c_uint8),
        ("borrowed", ctypes.c_uint8),
    ]


class _CZipSlabStats(ctypes.Structure):
    _fields_ = [
        ("live_pages", ctypes.c_uint64),
        ("compact_pages", ctypes.c_uint64),
        ("full_pages", ctypes.c_uint64),
        ("raw_bytes_logical", ctypes.c_uint64),
        ("live_compressed_bytes", ctypes.c_uint64),
        ("allocated_slab_bytes", ctypes.c_uint64),
        ("external_frag_bytes", ctypes.c_uint64),
        ("active_slabs", ctypes.c_uint32),
        ("borrowed_slabs", ctypes.c_uint32),
        ("shared_slabs_total", ctypes.c_uint32),
        ("capacity_gain", ctypes.c_double),
    ]


def _candidates():
    for d in (
        os.path.join(_HERE, "_build"),
        os.path.join(_PKG_ROOT, "_build"),
        _HERE,
        os.path.join(_REPO, "core"),
        os.path.join(tempfile.gettempdir(), "xeno_py_zipkv_build"),
    ):
        p = os.path.join(d, _LIBNAME)
        if os.path.exists(p):
            yield p


def _find_compiler() -> Optional[str]:
    env_cc = os.environ.get("CC")
    if env_cc:
        return env_cc
    for name in ("gcc", "cc", "clang"):
        found = shutil.which(name)
        if found:
            return found
    return None


def _build() -> str:
    core_dir = os.path.join(_REPO, "core")
    src_c = os.path.join(core_dir, "xeno_zipkv_dll.c")
    cc = _find_compiler()
    if not os.path.isfile(src_c) or not cc:
        raise FileNotFoundError(f"Cannot locate {src_c!r} or C compiler to build {_LIBNAME}")

    arch = platform.machine().lower()
    use_avx2 = arch in ("x86_64", "amd64") and not os.environ.get("XENO_FORCE_SCALAR")
    flag_sets = []
    if use_avx2:
        flag_sets.append(["-O3", "-mavx2", "-mfma", "-ffp-contract=off"])
    flag_sets.append(["-O2", "-ffp-contract=off"])

    common = ["-Wall", "-Wextra", "-Werror", "-std=c99", "-DNDEBUG", "-shared"]
    if sys.platform != "win32":
        common.append("-fPIC")

    for d in (
        os.path.join(_HERE, "_build"),
        os.path.join(_PKG_ROOT, "_build"),
        os.path.join(tempfile.gettempdir(), "xeno_py_zipkv_build"),
    ):
        try:
            os.makedirs(d, exist_ok=True)
        except OSError:
            continue
        out = os.path.join(d, _LIBNAME)
        for opt in flag_sets:
            cmd = [cc, *opt, *common, "-I", core_dir, src_c, "-o", out, "-lm"]
            try:
                subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                return out
            except (OSError, subprocess.CalledProcessError):
                continue
    raise RuntimeError(f"Failed to compile {_LIBNAME}")


def load_zipkv_lib():
    """Load and bind libxeno_zipkv shared library."""
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    path = next(_candidates(), None) or _build()
    lib = load_cdll(path)
    pu8 = ctypes.POINTER(ctypes.c_uint8)
    pu16 = ctypes.POINTER(ctypes.c_uint16)
    pu32 = ctypes.POINTER(ctypes.c_uint32)
    pf32 = ctypes.POINTER(ctypes.c_float)
    psz = ctypes.POINTER(ctypes.c_size_t)

    lib.xeno_zipkv_splitzip_bf16_calibrate_api.argtypes = [
        pu16, ctypes.c_size_t, ctypes.POINTER(_CSplitZipBf16Codebook)
    ]
    lib.xeno_zipkv_splitzip_bf16_calibrate_api.restype = None

    lib.xeno_zipkv_splitzip_bf16_encode_api.argtypes = [
        pu16, ctypes.c_size_t, ctypes.POINTER(_CSplitZipBf16Codebook),
        pu8, pu8, pu32, pu8, ctypes.c_size_t, psz,
    ]
    lib.xeno_zipkv_splitzip_bf16_encode_api.restype = ctypes.c_int

    lib.xeno_zipkv_splitzip_bf16_decode_api.argtypes = [
        pu8, pu8, pu32, pu8, ctypes.c_size_t,
        ctypes.POINTER(_CSplitZipBf16Codebook), ctypes.c_size_t, pu16,
    ]
    lib.xeno_zipkv_splitzip_bf16_decode_api.restype = ctypes.c_int

    lib.xeno_zipkv_splitzip_fp8_calibrate_api.argtypes = [
        pu8, ctypes.c_size_t, ctypes.c_uint32, ctypes.POINTER(_CSplitZipFp8Codebook)
    ]
    lib.xeno_zipkv_splitzip_fp8_calibrate_api.restype = None

    lib.xeno_zipkv_splitzip_fp8_encode_api.argtypes = [
        pu8, ctypes.c_size_t, ctypes.POINTER(_CSplitZipFp8Codebook),
        pu8, pu32, pu8, ctypes.c_size_t, psz,
    ]
    lib.xeno_zipkv_splitzip_fp8_encode_api.restype = ctypes.c_int

    lib.xeno_zipkv_splitzip_fp8_decode_api.argtypes = [
        pu8, pu32, pu8, ctypes.c_size_t,
        ctypes.POINTER(_CSplitZipFp8Codebook), ctypes.c_size_t, pu8,
    ]
    lib.xeno_zipkv_splitzip_fp8_decode_api.restype = ctypes.c_int

    lib.xeno_zipkv_adacode_select_plan_api.argtypes = [
        pu16, ctypes.c_size_t, ctypes.POINTER(_CAdaCodePlan)
    ]
    lib.xeno_zipkv_adacode_select_plan_api.restype = None

    lib.xeno_zipkv_adacode_encode_api.argtypes = [
        pu16, ctypes.c_size_t, ctypes.POINTER(_CAdaCodePlan),
        pu8, pu8, pu32, pu8, ctypes.c_size_t, psz,
    ]
    lib.xeno_zipkv_adacode_encode_api.restype = ctypes.c_int

    lib.xeno_zipkv_adacode_decode_api.argtypes = [
        pu8, pu8, pu32, pu8, ctypes.c_size_t,
        ctypes.POINTER(_CAdaCodePlan), ctypes.c_size_t, pu16,
    ]
    lib.xeno_zipkv_adacode_decode_api.restype = ctypes.c_int

    lib.xeno_zipkv_attend_nibble12_f32_api.argtypes = [
        pf32, ctypes.POINTER(_CZipKvPageView), ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(_CSplitZipBf16Codebook), ctypes.POINTER(_CSplitZipBf16Codebook),
        ctypes.c_float, pf32,
    ]
    lib.xeno_zipkv_attend_nibble12_f32_api.restype = ctypes.c_int

    lib.xeno_zipslab_create_api.argtypes = [ctypes.c_uint32] * 8
    lib.xeno_zipslab_create_api.restype = ctypes.c_void_p
    lib.xeno_zipslab_destroy_api.argtypes = [ctypes.c_void_p]
    lib.xeno_zipslab_destroy_api.restype = None
    lib.xeno_zipslab_alloc_page_api.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(_CZipSlabHandle)
    ]
    lib.xeno_zipslab_alloc_page_api.restype = ctypes.c_int
    lib.xeno_zipslab_free_page_api.argtypes = [ctypes.c_void_p, ctypes.POINTER(_CZipSlabHandle)]
    lib.xeno_zipslab_free_page_api.restype = ctypes.c_int
    lib.xeno_zipslab_stats_api.argtypes = [ctypes.c_void_p, ctypes.POINTER(_CZipSlabStats)]
    lib.xeno_zipslab_stats_api.restype = None

    pi8 = ctypes.POINTER(ctypes.c_int8)
    lib.xeno_zipkv_build_page_box_bf16_api.argtypes = [
        pu16, pu16, ctypes.c_uint32, ctypes.c_uint32,
        pi8, pi8, ctypes.POINTER(_CZipKvPageBox),
    ]
    lib.xeno_zipkv_build_page_box_bf16_api.restype = ctypes.c_int

    lib.xeno_zipkv_page_box_ub_f64_api.argtypes = [
        pf32, ctypes.POINTER(_CZipKvPageBox), ctypes.c_uint32,
    ]
    lib.xeno_zipkv_page_box_ub_f64_api.restype = ctypes.c_double

    lib.xeno_zipkv_attend_bnb_nibble12_f32_api.argtypes = [
        pf32, ctypes.POINTER(_CZipKvPageView), ctypes.POINTER(_CZipKvPageBox),
        ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(_CSplitZipBf16Codebook), ctypes.POINTER(_CSplitZipBf16Codebook),
        ctypes.c_float, ctypes.c_float, pf32, ctypes.POINTER(_CZipKvBnbStats),
    ]
    lib.xeno_zipkv_attend_bnb_nibble12_f32_api.restype = ctypes.c_int

    lib.xeno_fragpack_bf16_encode_api.argtypes = [
        pu16, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(_CSplitZipBf16Codebook),
        pu8, pu8, pu32, pu8, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.xeno_fragpack_bf16_encode_api.restype = ctypes.c_int
    lib.xeno_fragpack_bf16_decode_api.argtypes = [
        pu8, pu8, pu32, pu8, ctypes.c_size_t, ctypes.POINTER(_CSplitZipBf16Codebook),
        ctypes.c_uint32, ctypes.c_uint32, pu16,
    ]
    lib.xeno_fragpack_bf16_decode_api.restype = ctypes.c_int
    lib.xeno_fragpack_attend_f32_api.argtypes = [
        pf32,
        pu8, pu8, pu32, pu8, ctypes.c_size_t, ctypes.POINTER(_CSplitZipBf16Codebook),
        pu8, pu8, pu32, pu8, ctypes.c_size_t, ctypes.POINTER(_CSplitZipBf16Codebook),
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float, pf32,
    ]
    lib.xeno_fragpack_attend_f32_api.restype = ctypes.c_int

    _LIB_CACHE = lib
    return lib


@dataclass(frozen=True)
class SplitZipBf16Packet:
    codes: np.ndarray
    sm: np.ndarray
    esc_pos: np.ndarray
    esc_exp: np.ndarray
    shape: Tuple[int, ...]

    @property
    def nbytes(self) -> int:
        return int(self.codes.nbytes + self.sm.nbytes + self.esc_pos.nbytes + self.esc_exp.nbytes)

    @property
    def raw_bytes(self) -> int:
        n = 1
        for s in self.shape:
            n *= int(s)
        return n * 2

    @property
    def ratio(self) -> float:
        return self.nbytes / self.raw_bytes if self.raw_bytes else 1.0


@dataclass(frozen=True)
class SplitZipFp8Packet:
    dense: np.ndarray
    esc_pos: np.ndarray
    esc_raw: np.ndarray
    shape: Tuple[int, ...]
    fmt: int

    @property
    def nbytes(self) -> int:
        return int(self.dense.nbytes + self.esc_pos.nbytes + self.esc_raw.nbytes)

    @property
    def raw_bytes(self) -> int:
        n = 1
        for s in self.shape:
            n *= int(s)
        return n

    @property
    def ratio(self) -> float:
        return self.nbytes / self.raw_bytes if self.raw_bytes else 1.0


@dataclass(frozen=True)
class AdaCodeBf16Packet:
    codes: np.ndarray
    sm: np.ndarray
    esc_pos: np.ndarray
    esc_exp: np.ndarray
    k_bits: int
    e_base: int
    shape: Tuple[int, ...]

    @property
    def nbytes(self) -> int:
        return int(self.codes.nbytes + self.sm.nbytes + self.esc_pos.nbytes + self.esc_exp.nbytes)

    @property
    def raw_bytes(self) -> int:
        n = 1
        for s in self.shape:
            n *= int(s)
        return n * 2

    @property
    def ratio(self) -> float:
        return self.nbytes / self.raw_bytes if self.raw_bytes else 1.0


class SplitZipBf16Codec:
    """Offline-calibrated SplitZip BF16 lossless codec (4-bit top-15 + escape)."""

    def __init__(self, samples_u16: np.ndarray) -> None:
        self._lib = load_zipkv_lib()
        arr = np.ascontiguousarray(samples_u16, dtype=np.uint16).ravel()
        self._cb = _CSplitZipBf16Codebook()
        self._lib.xeno_zipkv_splitzip_bf16_calibrate_api(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            arr.size,
            ctypes.byref(self._cb),
        )

    def encode(self, data_u16: np.ndarray) -> SplitZipBf16Packet:
        arr = np.ascontiguousarray(data_u16, dtype=np.uint16)
        flat = arr.ravel()
        n = flat.size
        codes = np.empty((n + 1) // 2, dtype=np.uint8)
        sm = np.empty(n, dtype=np.uint8)
        esc_cap = n
        esc_pos = np.empty(esc_cap, dtype=np.uint32)
        esc_exp = np.empty(esc_cap, dtype=np.uint8)
        esc_count = ctypes.c_size_t(0)
        rc = self._lib.xeno_zipkv_splitzip_bf16_encode_api(
            flat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            n,
            ctypes.byref(self._cb),
            codes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            sm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            esc_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            esc_exp.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            esc_cap,
            ctypes.byref(esc_count),
        )
        if rc != 0:
            raise RuntimeError(f"SplitZip BF16 encode failed (rc={rc})")
        k = int(esc_count.value)
        return SplitZipBf16Packet(
            codes=codes,
            sm=sm,
            esc_pos=esc_pos[:k].copy(),
            esc_exp=esc_exp[:k].copy(),
            shape=tuple(arr.shape),
        )

    def decode(self, pkt: SplitZipBf16Packet) -> np.ndarray:
        n = 1
        for s in pkt.shape:
            n *= int(s)
        out = np.empty(n, dtype=np.uint16)
        ep = pkt.esc_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if pkt.esc_pos.size else None
        ee = pkt.esc_exp.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if pkt.esc_exp.size else None
        rc = self._lib.xeno_zipkv_splitzip_bf16_decode_api(
            pkt.codes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            pkt.sm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ep,
            ee,
            pkt.esc_pos.size,
            ctypes.byref(self._cb),
            n,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        )
        if rc != 0:
            raise RuntimeError(f"SplitZip BF16 decode failed (rc={rc})")
        return out.reshape(pkt.shape)


class SplitZipFp8Codec:
    """Offline-calibrated SplitZip FP8 lossless codec (E5M2: 6b dense, E4M3: 7b dense)."""

    def __init__(self, samples_u8: np.ndarray, fmt: int = XENO_FP8_E5M2) -> None:
        if fmt not in (XENO_FP8_E5M2, XENO_FP8_E4M3):
            raise ValueError(f"Invalid FP8 format: {fmt}")
        self._lib = load_zipkv_lib()
        self.fmt = int(fmt)
        arr = np.ascontiguousarray(samples_u8, dtype=np.uint8).ravel()
        self._cb = _CSplitZipFp8Codebook()
        self._lib.xeno_zipkv_splitzip_fp8_calibrate_api(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            arr.size,
            self.fmt,
            ctypes.byref(self._cb),
        )

    def encode(self, data_u8: np.ndarray) -> SplitZipFp8Packet:
        arr = np.ascontiguousarray(data_u8, dtype=np.uint8)
        flat = arr.ravel()
        n = flat.size
        k = 6 if self.fmt == XENO_FP8_E5M2 else 7
        dense = np.empty((n * k + 7) // 8, dtype=np.uint8)
        esc_pos = np.empty(n, dtype=np.uint32)
        esc_raw = np.empty(n, dtype=np.uint8)
        esc_count = ctypes.c_size_t(0)
        rc = self._lib.xeno_zipkv_splitzip_fp8_encode_api(
            flat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            n,
            ctypes.byref(self._cb),
            dense.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            esc_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            esc_raw.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            n,
            ctypes.byref(esc_count),
        )
        if rc != 0:
            raise RuntimeError(f"SplitZip FP8 encode failed (rc={rc})")
        m = int(esc_count.value)
        return SplitZipFp8Packet(
            dense=dense,
            esc_pos=esc_pos[:m].copy(),
            esc_raw=esc_raw[:m].copy(),
            shape=tuple(arr.shape),
            fmt=self.fmt,
        )

    def decode(self, pkt: SplitZipFp8Packet) -> np.ndarray:
        n = 1
        for s in pkt.shape:
            n *= int(s)
        out = np.empty(n, dtype=np.uint8)
        ep = pkt.esc_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if pkt.esc_pos.size else None
        er = pkt.esc_raw.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if pkt.esc_raw.size else None
        rc = self._lib.xeno_zipkv_splitzip_fp8_decode_api(
            pkt.dense.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ep,
            er,
            pkt.esc_pos.size,
            ctypes.byref(self._cb),
            n,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        if rc != 0:
            raise RuntimeError(f"SplitZip FP8 decode failed (rc={rc})")
        return out.reshape(pkt.shape)


class AdaCodeBf16Codec:
    """AdaCode minimal-cost contiguous k-bit exponent codec (k in {2,3,4,5})."""

    def __init__(self) -> None:
        self._lib = load_zipkv_lib()

    def encode(self, data_u16: np.ndarray) -> AdaCodeBf16Packet:
        arr = np.ascontiguousarray(data_u16, dtype=np.uint16)
        flat = arr.ravel()
        n = flat.size
        plan = _CAdaCodePlan()
        self._lib.xeno_zipkv_adacode_select_plan_api(
            flat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            n,
            ctypes.byref(plan),
        )
        k = int(plan.k_bits)
        codes = np.empty((n * k + 7) // 8, dtype=np.uint8)
        sm = np.empty(n, dtype=np.uint8)
        esc_pos = np.empty(n, dtype=np.uint32)
        esc_exp = np.empty(n, dtype=np.uint8)
        esc_count = ctypes.c_size_t(0)
        rc = self._lib.xeno_zipkv_adacode_encode_api(
            flat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            n,
            ctypes.byref(plan),
            codes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            sm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            esc_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            esc_exp.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            n,
            ctypes.byref(esc_count),
        )
        if rc != 0:
            raise RuntimeError(f"AdaCode BF16 encode failed (rc={rc})")
        m = int(esc_count.value)
        return AdaCodeBf16Packet(
            codes=codes,
            sm=sm,
            esc_pos=esc_pos[:m].copy(),
            esc_exp=esc_exp[:m].copy(),
            k_bits=k,
            e_base=int(plan.e_base),
            shape=tuple(arr.shape),
        )

    def decode(self, pkt: AdaCodeBf16Packet) -> np.ndarray:
        n = 1
        for s in pkt.shape:
            n *= int(s)
        plan = _CAdaCodePlan(k_bits=pkt.k_bits, e_base=pkt.e_base, escape_count=pkt.esc_pos.size, est_bytes=pkt.nbytes)
        out = np.empty(n, dtype=np.uint16)
        ep = pkt.esc_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if pkt.esc_pos.size else None
        ee = pkt.esc_exp.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if pkt.esc_exp.size else None
        rc = self._lib.xeno_zipkv_adacode_decode_api(
            pkt.codes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            pkt.sm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ep,
            ee,
            pkt.esc_pos.size,
            ctypes.byref(plan),
            n,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        )
        if rc != 0:
            raise RuntimeError(f"AdaCode BF16 decode failed (rc={rc})")
        return out.reshape(pkt.shape)


@dataclass
class ZipSlabHandle:
    _raw: _CZipSlabHandle

    @property
    def slab_idx(self) -> int:
        return int(self._raw.slab_idx)

    @property
    def slot_idx(self) -> int:
        return int(self._raw.slot_idx)

    @property
    def slab_class(self) -> str:
        return "compact" if self._raw.slab_class == 0 else "full"

    @property
    def borrowed(self) -> bool:
        return bool(self._raw.borrowed)


@dataclass(frozen=True)
class ZipSlabStats:
    live_pages: int
    compact_pages: int
    full_pages: int
    raw_bytes_logical: int
    live_compressed_bytes: int
    allocated_slab_bytes: int
    external_frag_bytes: int
    active_slabs: int
    borrowed_slabs: int
    shared_slabs_total: int
    capacity_gain: float


class ZipSlabKVCache:
    """Two-size slab KV page manager with elastic cross-layer borrowing (zero external frag)."""

    def __init__(
        self,
        n_layers: int,
        raw_page_bytes: int,
        compact_slot_bytes: int = 0,
        priv_compact_per_layer: int = 1,
        priv_full_per_layer: int = 1,
        shared_compact_slabs: int = 2,
        shared_full_slabs: int = 1,
        slab_bytes: int = 0,
    ) -> None:
        self._lib = load_zipkv_lib()
        if slab_bytes <= 0:
            slab_bytes = raw_page_bytes * 16
        self._ptr = self._lib.xeno_zipslab_create_api(
            n_layers,
            raw_page_bytes,
            compact_slot_bytes,
            priv_compact_per_layer,
            priv_full_per_layer,
            shared_compact_slabs,
            shared_full_slabs,
            slab_bytes,
        )
        if not self._ptr:
            raise RuntimeError("Failed to initialize ZipSlabKVCache")

    def __del__(self) -> None:
        ptr = getattr(self, "_ptr", None)
        if ptr:
            self._lib.xeno_zipslab_destroy_api(ptr)
            self._ptr = None

    def alloc_page(self, layer: int, compressed_bytes: int) -> ZipSlabHandle:
        h = _CZipSlabHandle()
        rc = self._lib.xeno_zipslab_alloc_page_api(self._ptr, layer, compressed_bytes, ctypes.byref(h))
        if rc != 0:
            raise MemoryError(f"ZipSlabKVCache OOM on layer={layer}, bytes={compressed_bytes}")
        return ZipSlabHandle(h)

    def free_page(self, handle: ZipSlabHandle) -> None:
        rc = self._lib.xeno_zipslab_free_page_api(self._ptr, ctypes.byref(handle._raw))
        if rc != 0:
            raise ValueError("Invalid or already-freed ZipSlabHandle")

    def stats(self) -> ZipSlabStats:
        st = _CZipSlabStats()
        self._lib.xeno_zipslab_stats_api(self._ptr, ctypes.byref(st))
        return ZipSlabStats(
            live_pages=int(st.live_pages),
            compact_pages=int(st.compact_pages),
            full_pages=int(st.full_pages),
            raw_bytes_logical=int(st.raw_bytes_logical),
            live_compressed_bytes=int(st.live_compressed_bytes),
            allocated_slab_bytes=int(st.allocated_slab_bytes),
            external_frag_bytes=int(st.external_frag_bytes),
            active_slabs=int(st.active_slabs),
            borrowed_slabs=int(st.borrowed_slabs),
            shared_slabs_total=int(st.shared_slabs_total),
            capacity_gain=float(st.capacity_gain),
        )


def zipkv_attend_nibble12(
    q: np.ndarray,
    kv_pages: Sequence[Tuple[SplitZipBf16Packet, SplitZipBf16Packet]],
    k_codec: SplitZipBf16Codec,
    v_codec: SplitZipBf16Codec,
    scale: float = 0.0,
) -> np.ndarray:
    """Fused online-softmax attention over SplitZip-BF16 compressed K/V pages."""
    lib = load_zipkv_lib()
    qf = np.ascontiguousarray(q, dtype=np.float32).ravel()
    head_dim = qf.size
    n_pages = len(kv_pages)
    out = np.empty(head_dim, dtype=np.float32)

    if n_pages == 0:
        out.fill(0.0)
        return out

    views = (_CZipKvPageView * n_pages)()
    for i, (kp, vp) in enumerate(kv_pages):
        n_tok = int(kp.shape[0])
        views[i].k_codes = kp.codes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        views[i].k_sm = kp.sm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        views[i].k_esc_pos = kp.esc_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if kp.esc_pos.size else None
        views[i].k_esc_exp = kp.esc_exp.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if kp.esc_exp.size else None
        views[i].k_esc_count = kp.esc_pos.size
        views[i].v_codes = vp.codes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        views[i].v_sm = vp.sm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        views[i].v_esc_pos = vp.esc_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if vp.esc_pos.size else None
        views[i].v_esc_exp = vp.esc_exp.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if vp.esc_exp.size else None
        views[i].v_esc_count = vp.esc_pos.size
        views[i].n_tokens = n_tok

    rc = lib.xeno_zipkv_attend_nibble12_f32_api(
        qf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        views,
        n_pages,
        head_dim,
        ctypes.byref(k_codec._cb),
        ctypes.byref(v_codec._cb),
        ctypes.c_float(scale),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    if rc != 0:
        raise RuntimeError(f"zipkv_attend_nibble12 failed (rc={rc})")
    return out


@dataclass(frozen=True)
class ZipKvPageBox:
    k_scale: float
    v_max_abs: float
    k_min: np.ndarray
    k_max: np.ndarray


@dataclass(frozen=True)
class ZipKvBnbStats:
    pages_total: int
    pages_decoded: int
    pages_pruned: int
    tokens_decoded: int
    tokens_pruned: int
    certified_err_ub: float
    pruned_mass_ub: float


def build_zipkv_page_box(k_u16: np.ndarray, v_u16: np.ndarray) -> ZipKvPageBox:
    """Build a sound outward-rounded INT8 bounding box for a BF16 KV page (n_tokens, head_dim)."""
    lib = load_zipkv_lib()
    k_arr = np.ascontiguousarray(k_u16, dtype=np.uint16)
    v_arr = np.ascontiguousarray(v_u16, dtype=np.uint16)
    if k_arr.ndim != 2 or v_arr.ndim != 2 or k_arr.shape != v_arr.shape:
        raise ValueError(f"k_u16 and v_u16 must share 2D shape (n_tokens, head_dim), got {k_arr.shape} vs {v_arr.shape}")
    n_tok, head_dim = int(k_arr.shape[0]), int(k_arr.shape[1])
    k_min = np.empty(head_dim, dtype=np.int8)
    k_max = np.empty(head_dim, dtype=np.int8)
    c_box = _CZipKvPageBox()
    rc = lib.xeno_zipkv_build_page_box_bf16_api(
        k_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        v_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        n_tok,
        head_dim,
        k_min.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        k_max.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        ctypes.byref(c_box),
    )
    if rc != 0:
        raise ValueError(f"build_zipkv_page_box failed (rc={rc}; non-finite values?)")
    return ZipKvPageBox(
        k_scale=float(c_box.k_scale),
        v_max_abs=float(c_box.v_max_abs),
        k_min=k_min,
        k_max=k_max,
    )


def zipkv_attend_bnb_nibble12(
    q: np.ndarray,
    kv_pages: Sequence[Tuple[SplitZipBf16Packet, SplitZipBf16Packet]],
    boxes: Sequence[ZipKvPageBox],
    k_codec: SplitZipBf16Codec,
    v_codec: SplitZipBf16Codec,
    *,
    scale: float = 0.0,
    eps_cert: float = 1e-4,
) -> Tuple[np.ndarray, ZipKvBnbStats]:
    """Certified B&B-pruned online-softmax attention over SplitZip-BF16 KV pages."""
    lib = load_zipkv_lib()
    qf = np.ascontiguousarray(q, dtype=np.float32).ravel()
    head_dim = qf.size
    n_pages = len(kv_pages)
    if len(boxes) != n_pages:
        raise ValueError(f"len(boxes)={len(boxes)} != len(kv_pages)={n_pages}")
    out = np.empty(head_dim, dtype=np.float32)

    if n_pages == 0:
        out.fill(0.0)
        return out, ZipKvBnbStats(0, 0, 0, 0, 0, 0.0, 0.0)

    views = (_CZipKvPageView * n_pages)()
    c_boxes = (_CZipKvPageBox * n_pages)()
    for i, ((kp, vp), bx) in enumerate(zip(kv_pages, boxes)):
        views[i].k_codes = kp.codes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        views[i].k_sm = kp.sm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        views[i].k_esc_pos = kp.esc_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if kp.esc_pos.size else None
        views[i].k_esc_exp = kp.esc_exp.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if kp.esc_exp.size else None
        views[i].k_esc_count = kp.esc_pos.size
        views[i].v_codes = vp.codes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        views[i].v_sm = vp.sm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        views[i].v_esc_pos = vp.esc_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if vp.esc_pos.size else None
        views[i].v_esc_exp = vp.esc_exp.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if vp.esc_exp.size else None
        views[i].v_esc_count = vp.esc_pos.size
        views[i].n_tokens = int(kp.shape[0])

        c_boxes[i].k_scale = float(bx.k_scale)
        c_boxes[i].v_max_abs = float(bx.v_max_abs)
        c_boxes[i].k_min = bx.k_min.ctypes.data_as(ctypes.POINTER(ctypes.c_int8))
        c_boxes[i].k_max = bx.k_max.ctypes.data_as(ctypes.POINTER(ctypes.c_int8))

    c_stats = _CZipKvBnbStats()
    rc = lib.xeno_zipkv_attend_bnb_nibble12_f32_api(
        qf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        views,
        c_boxes,
        n_pages,
        head_dim,
        ctypes.byref(k_codec._cb),
        ctypes.byref(v_codec._cb),
        ctypes.c_float(scale),
        ctypes.c_float(eps_cert),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.byref(c_stats),
    )
    if rc != 0:
        raise RuntimeError(f"zipkv_attend_bnb_nibble12 failed (rc={rc})")
    stats = ZipKvBnbStats(
        pages_total=int(c_stats.pages_total),
        pages_decoded=int(c_stats.pages_decoded),
        pages_pruned=int(c_stats.pages_pruned),
        tokens_decoded=int(c_stats.tokens_decoded),
        tokens_pruned=int(c_stats.tokens_pruned),
        certified_err_ub=float(c_stats.certified_err_ub),
        pruned_mass_ub=float(c_stats.pruned_mass_ub),
    )
    return out, stats


@dataclass(frozen=True)
class FragPackBf16Tile:
    """LoomKV lane-ordered lossless BF16 KV tile (frag_lanes=8)."""

    codes: np.ndarray
    sm: np.ndarray
    esc_pos: np.ndarray
    esc_exp: np.ndarray
    n_tokens: int
    head_dim: int

    @property
    def nbytes(self) -> int:
        return int(self.codes.nbytes + self.sm.nbytes + self.esc_pos.nbytes + self.esc_exp.nbytes)

    @property
    def raw_bytes(self) -> int:
        return int(self.n_tokens) * int(self.head_dim) * 2


def fragpack_bf16_encode(tile_u16: np.ndarray, codec: SplitZipBf16Codec) -> FragPackBf16Tile:
    """Encode a 2D ``(n_tokens, head_dim)`` uint16 BF16 tile into FragPack lane order."""
    lib = load_zipkv_lib()
    arr = np.ascontiguousarray(tile_u16, dtype=np.uint16)
    if arr.ndim != 2:
        raise ValueError(f"expected 2D (n_tokens, head_dim) uint16 array, got {arr.shape}")
    n_tok, head_dim = int(arr.shape[0]), int(arr.shape[1])
    n = n_tok * head_dim
    codes = np.empty((n + 1) >> 1, dtype=np.uint8)
    sm = np.empty(n, dtype=np.uint8)
    esc_pos = np.empty(max(1, n), dtype=np.uint32)
    esc_exp = np.empty(max(1, n), dtype=np.uint8)
    esc_cnt = ctypes.c_size_t(0)
    rc = lib.xeno_fragpack_bf16_encode_api(
        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)) if n else None,
        n_tok,
        head_dim,
        ctypes.byref(codec._cb),
        codes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if codes.size else None,
        sm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if sm.size else None,
        esc_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        esc_exp.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        esc_pos.size,
        ctypes.byref(esc_cnt),
    )
    if rc != 0:
        raise RuntimeError(f"xeno_fragpack_bf16_encode_api failed (rc={rc})")
    cnt = int(esc_cnt.value)
    return FragPackBf16Tile(
        codes=codes,
        sm=sm,
        esc_pos=esc_pos[:cnt].copy(),
        esc_exp=esc_exp[:cnt].copy(),
        n_tokens=n_tok,
        head_dim=head_dim,
    )


def fragpack_bf16_decode(tile: FragPackBf16Tile, codec: SplitZipBf16Codec) -> np.ndarray:
    """Bit-exact decode of a ``FragPackBf16Tile`` back to ``(n_tokens, head_dim)`` uint16."""
    lib = load_zipkv_lib()
    out = np.empty((tile.n_tokens, tile.head_dim), dtype=np.uint16)
    rc = lib.xeno_fragpack_bf16_decode_api(
        tile.codes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if tile.codes.size else None,
        tile.sm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if tile.sm.size else None,
        tile.esc_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if tile.esc_pos.size else None,
        tile.esc_exp.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if tile.esc_exp.size else None,
        tile.esc_pos.size,
        ctypes.byref(codec._cb),
        tile.n_tokens,
        tile.head_dim,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)) if out.size else None,
    )
    if rc != 0:
        raise RuntimeError(f"xeno_fragpack_bf16_decode_api failed (rc={rc})")
    return out


def fragpack_attend_f32(
    q: np.ndarray,
    k_tile: FragPackBf16Tile,
    v_tile: FragPackBf16Tile,
    k_codec: SplitZipBf16Codec,
    v_codec: SplitZipBf16Codec,
    *,
    scale: float = 0.0,
) -> np.ndarray:
    """Zero-materialization fused decode attention directly from FragPack lanes."""
    lib = load_zipkv_lib()
    qf = np.ascontiguousarray(q, dtype=np.float32).ravel()
    if k_tile.n_tokens != v_tile.n_tokens or k_tile.head_dim != v_tile.head_dim:
        raise ValueError("k_tile and v_tile dimensions must match")
    if qf.size != k_tile.head_dim:
        raise ValueError(f"q size {qf.size} != head_dim {k_tile.head_dim}")
    out = np.empty(k_tile.head_dim, dtype=np.float32)
    rc = lib.xeno_fragpack_attend_f32_api(
        qf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        k_tile.codes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if k_tile.codes.size else None,
        k_tile.sm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if k_tile.sm.size else None,
        k_tile.esc_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if k_tile.esc_pos.size else None,
        k_tile.esc_exp.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if k_tile.esc_exp.size else None,
        k_tile.esc_pos.size,
        ctypes.byref(k_codec._cb),
        v_tile.codes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if v_tile.codes.size else None,
        v_tile.sm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if v_tile.sm.size else None,
        v_tile.esc_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if v_tile.esc_pos.size else None,
        v_tile.esc_exp.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if v_tile.esc_exp.size else None,
        v_tile.esc_pos.size,
        ctypes.byref(v_codec._cb),
        k_tile.n_tokens,
        k_tile.head_dim,
        ctypes.c_float(scale),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    if rc != 0:
        raise RuntimeError(f"xeno_fragpack_attend_f32_api failed (rc={rc})")
    return out

