"""ctypes bindings & pure-NumPy fallback for core/xeno_deltanet.h.

Pure Python + NumPy + stdlib at import time (zero PyTorch dependency).
`patch_qwen35_deltanet(model)` imports PyTorch lazily inside the function body.
"""

from __future__ import annotations

import ctypes
import json
import os
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np

from ._dll import load_cdll

XENO_DN_EDIT_AFFINE = 0
XENO_DN_EDIT_NORM_PRESERVED = 1

__all__ = [
    "XENO_DN_EDIT_AFFINE",
    "XENO_DN_EDIT_NORM_PRESERVED",
    "deltanet_decode_step",
    "deltanet_verify_chunk",
    "deltanet_state_xor",
    "deltanet_state_edit",
    "DeltaNetStateEdit",
    "DeltaNetStateVault",
    "rmsnorm_1pw",
    "patch_qwen35_deltanet",
    "load_deltanet_lib",
]

_HERE = os.path.dirname(os.path.abspath(__file__))
_PKG_ROOT = os.path.dirname(_HERE)
_REPO = os.path.dirname(_PKG_ROOT)
_LIBNAME = (
    "xeno_deltanet.dll"
    if sys.platform == "win32"
    else ("libxeno_deltanet.dylib" if sys.platform == "darwin" else "libxeno_deltanet.so")
)
_LIB_CACHE = None


def _candidates():
    for d in (
        os.path.join(_HERE, "_build"),
        os.path.join(_PKG_ROOT, "_build"),
        _HERE,
        os.path.join(_REPO, "core"),
        os.path.join(tempfile.gettempdir(), "xeno_py_dn_build"),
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


def _build() -> Optional[str]:
    core_dir = os.path.join(_REPO, "core")
    src_c = os.path.join(core_dir, "xeno_deltanet_dll.c")
    cc = _find_compiler()
    if not os.path.isfile(src_c) or not cc:
        return None

    arch = platform.machine().lower()
    use_avx2 = arch in ("x86_64", "amd64") and not os.environ.get("XENO_FORCE_SCALAR")
    flag_sets = []
    if use_avx2:
        flag_sets.append(["-O3", "-mavx2", "-mfma", "-ffp-contract=off"])
    flag_sets.append(["-O2", "-ffp-contract=off"])

    common = ["-Wall", "-Wextra", "-Werror", "-std=c99", "-DNDEBUG", "-shared"]
    if sys.platform != "win32":
        common.append("-fPIC")
    omp_flag = ["-fopenmp"] if (sys.platform == "linux" and os.environ.get("XENO_DN_OPENMP", "1") == "1") else []

    for d in (
        os.path.join(_HERE, "_build"),
        os.path.join(_PKG_ROOT, "_build"),
        os.path.join(tempfile.gettempdir(), "xeno_py_dn_build"),
    ):
        try:
            os.makedirs(d, exist_ok=True)
        except OSError:
            continue
        out = os.path.join(d, _LIBNAME)
        for opt in flag_sets:
            for extra in ([*omp_flag], []):
                cmd = [cc, *opt, *common, *extra, "-I", core_dir, src_c, "-o", out, "-lm"]
                try:
                    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                    return out
                except (OSError, subprocess.CalledProcessError):
                    continue
    return None


def load_deltanet_lib():
    """Load and configure libxeno_deltanet (or return None for NumPy fallback)."""
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE

    path = next(_candidates(), None)
    if path is None:
        path = _build()
    if path is None:
        return None

    lib = load_cdll(path)
    pf = ctypes.POINTER(ctypes.c_float)
    pu32 = ctypes.POINTER(ctypes.c_uint32)
    lib.xeno_deltanet_rmsnorm_1pw_f32_api.argtypes = [
        pf, pf, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float, pf
    ]
    lib.xeno_deltanet_rmsnorm_1pw_f32_api.restype = ctypes.c_int
    lib.xeno_deltanet_decode_step_f32_api.argtypes = [
        pf, pf, pf, pf, pf, pf, pf, pf, pf, ctypes.c_float, pf, pf,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.xeno_deltanet_decode_step_f32_api.restype = ctypes.c_int
    lib.xeno_deltanet_verify_chunk_f32_api.argtypes = [
        pf, pf, pf, pf, pf, pf, pf, pf, pf, ctypes.c_float, pf, pf,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.xeno_deltanet_verify_chunk_f32_api.restype = ctypes.c_int
    lib.xeno_deltanet_state_xor_u32_api.argtypes = [
        pu32, pu32, pu32, ctypes.c_size_t
    ]
    lib.xeno_deltanet_state_xor_u32_api.restype = ctypes.c_int
    lib.xeno_deltanet_state_edit_f32_api.argtypes = [
        pf, pf, pf,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_int,
    ]
    lib.xeno_deltanet_state_edit_f32_api.restype = ctypes.c_int
    _LIB_CACHE = lib
    return lib


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def rmsnorm_1pw(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Compute Qwen3.5 RMSNorm: norm(x) * (1.0 + weight)."""
    x_arr = np.ascontiguousarray(x, dtype=np.float32)
    w_arr = np.ascontiguousarray(weight, dtype=np.float32).reshape(-1)
    if x_arr.ndim == 0 or x_arr.shape[-1] != w_arr.shape[0]:
        raise ValueError(f"weight length {w_arr.shape[0]} != last dim of x {x_arr.shape}")
    d = int(w_arr.shape[0])
    rows = int(x_arr.size // d)
    out = np.empty_like(x_arr)

    lib = load_deltanet_lib()
    if lib is not None and rows > 0 and d > 0:
        pf = ctypes.POINTER(ctypes.c_float)
        rc = lib.xeno_deltanet_rmsnorm_1pw_f32_api(
            x_arr.ctypes.data_as(pf),
            w_arr.ctypes.data_as(pf),
            rows,
            d,
            float(eps),
            out.ctypes.data_as(pf),
        )
        if rc != 0:
            raise RuntimeError(f"xeno_deltanet_rmsnorm_1pw_f32_api failed with rc={rc}")
        return out

    xf = x_arr.astype(np.float64)
    wf = w_arr.astype(np.float64)
    inv_rms = 1.0 / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + float(eps))
    return (xf * inv_rms * (1.0 + wf)).astype(np.float32)


def deltanet_decode_step(
    mixed_qkv: np.ndarray,
    conv_state: np.ndarray,
    conv_w: np.ndarray,
    a_in: np.ndarray,
    b_in: np.ndarray,
    a_log: np.ndarray,
    dt_bias: np.ndarray,
    z_in: np.ndarray,
    norm_w: np.ndarray,
    rec_state: np.ndarray,
    *,
    norm_eps: float = 1e-6,
    Hk: Optional[int] = None,
    Hv: Optional[int] = None,
    Dk: Optional[int] = None,
    Dv: Optional[int] = None,
) -> np.ndarray:
    """Run one fused GatedDeltaNet token step, updating conv_state and rec_state in-place."""
    if rec_state.ndim != 3:
        raise ValueError(f"rec_state must have shape (Hv, Dk, Dv), got {rec_state.shape}")
    hv_i, dk_i, dv_i = (int(rec_state.shape[0]), int(rec_state.shape[1]), int(rec_state.shape[2]))
    Hv = hv_i if Hv is None else int(Hv)
    Dk = dk_i if Dk is None else int(Dk)
    Dv = dv_i if Dv is None else int(Dv)
    if Hk is None:
        d_conv = int(conv_state.shape[0])
        rem = d_conv - Hv * Dv
        if rem <= 0 or rem % (2 * Dk) != 0:
            raise ValueError(f"Cannot infer Hk from conv_state shape {conv_state.shape}")
        Hk = rem // (2 * Dk)
    Hk = int(Hk)
    L_conv = int(conv_state.shape[1])

    qkv_arr = np.ascontiguousarray(mixed_qkv, dtype=np.float32).reshape(-1)
    cw_arr = np.ascontiguousarray(conv_w, dtype=np.float32).reshape(qkv_arr.shape[0], L_conv)
    a_arr = np.ascontiguousarray(a_in, dtype=np.float32).reshape(Hv)
    b_arr = np.ascontiguousarray(b_in, dtype=np.float32).reshape(Hv)
    al_arr = np.ascontiguousarray(a_log, dtype=np.float32).reshape(Hv)
    dt_arr = np.ascontiguousarray(dt_bias, dtype=np.float32).reshape(Hv)
    z_arr = np.ascontiguousarray(z_in, dtype=np.float32).reshape(Hv * Dv)
    nw_arr = np.ascontiguousarray(norm_w, dtype=np.float32).reshape(Dv)

    cst_in_place = conv_state.dtype == np.float32 and conv_state.flags["C_CONTIGUOUS"]
    rec_in_place = rec_state.dtype == np.float32 and rec_state.flags["C_CONTIGUOUS"]
    cst_buf = conv_state if cst_in_place else np.ascontiguousarray(conv_state, dtype=np.float32)
    rec_buf = rec_state if rec_in_place else np.ascontiguousarray(rec_state, dtype=np.float32)
    out = np.empty((Hv * Dv,), dtype=np.float32)

    lib = load_deltanet_lib()
    if lib is not None:
        pf = ctypes.POINTER(ctypes.c_float)
        rc = lib.xeno_deltanet_decode_step_f32_api(
            qkv_arr.ctypes.data_as(pf),
            cst_buf.ctypes.data_as(pf),
            cw_arr.ctypes.data_as(pf),
            a_arr.ctypes.data_as(pf),
            b_arr.ctypes.data_as(pf),
            al_arr.ctypes.data_as(pf),
            dt_arr.ctypes.data_as(pf),
            z_arr.ctypes.data_as(pf),
            nw_arr.ctypes.data_as(pf),
            float(norm_eps),
            rec_buf.ctypes.data_as(pf),
            out.ctypes.data_as(pf),
            Hk, Hv, Dk, Dv, L_conv,
        )
        if rc != 0:
            raise RuntimeError(f"xeno_deltanet_decode_step_f32_api failed with rc={rc}")
    else:
        # Pure-NumPy fallback (FP64 accumulation)
        if L_conv > 1:
            cst_buf[:, :-1] = cst_buf[:, 1:]
        cst_buf[:, -1] = qkv_arr
        qkv_act = _silu(np.sum(cst_buf.astype(np.float64) * cw_arr.astype(np.float64), axis=1))
        key_dim = Hk * Dk
        group = Hv // Hk
        inv_sqrt_dk = 1.0 / np.sqrt(float(Dk))
        out_f64 = np.empty((Hv, Dv), dtype=np.float64)
        z_2d = z_arr.astype(np.float64).reshape(Hv, Dv)
        nw_f64 = nw_arr.astype(np.float64)
        for h in range(Hv):
            hk = h // group
            qr = qkv_act[hk * Dk : (hk + 1) * Dk]
            kr = qkv_act[key_dim + hk * Dk : key_dim + (hk + 1) * Dk]
            vr = qkv_act[2 * key_dim + h * Dv : 2 * key_dim + (h + 1) * Dv]
            ql = qr / np.sqrt(np.sum(qr * qr) + 1e-6) * inv_sqrt_dk
            kl = kr / np.sqrt(np.sum(kr * kr) + 1e-6)
            beta = 1.0 / (1.0 + np.exp(-float(b_arr[h])))
            x_sp = float(a_arr[h]) + float(dt_arr[h])
            sp = x_sp if x_sp > 20.0 else float(np.log1p(np.exp(x_sp)))
            decay = float(np.exp(-np.exp(float(al_arr[h])) * sp))
            S = rec_buf[h].astype(np.float64) * decay
            kv_mem = kl @ S
            delta = (vr - kv_mem) * beta
            S = S + np.outer(kl, delta)
            rec_buf[h] = S.astype(np.float32)
            o_raw = ql @ S
            inv_rms = 1.0 / np.sqrt(np.mean(o_raw * o_raw) + float(norm_eps))
            out_f64[h] = (o_raw * inv_rms) * nw_f64 * _silu(z_2d[h])
        out = out_f64.astype(np.float32).reshape(-1)

    if not cst_in_place:
        np.copyto(conv_state, cst_buf.astype(conv_state.dtype, copy=False))
    if not rec_in_place:
        np.copyto(rec_state, rec_buf.astype(rec_state.dtype, copy=False))
    return out


def deltanet_verify_chunk(
    mixed_qkv: np.ndarray,
    conv_state: np.ndarray,
    conv_w: np.ndarray,
    a_in: np.ndarray,
    b_in: np.ndarray,
    a_log: np.ndarray,
    dt_bias: np.ndarray,
    z_in: np.ndarray,
    norm_w: np.ndarray,
    rec_state: np.ndarray,
    *,
    norm_eps: float = 1e-6,
    Hk: Optional[int] = None,
    Hv: Optional[int] = None,
    Dk: Optional[int] = None,
    Dv: Optional[int] = None,
) -> np.ndarray:
    """Run K-token L1-resident speculative/chunk GatedDeltaNet verify, updating states in-place."""
    if rec_state.ndim != 3:
        raise ValueError(f"rec_state must have shape (Hv, Dk, Dv), got {rec_state.shape}")
    hv_i, dk_i, dv_i = (int(rec_state.shape[0]), int(rec_state.shape[1]), int(rec_state.shape[2]))
    Hv = hv_i if Hv is None else int(Hv)
    Dk = dk_i if Dk is None else int(Dk)
    Dv = dv_i if Dv is None else int(Dv)
    if Hk is None:
        d_conv = int(conv_state.shape[0])
        rem = d_conv - Hv * Dv
        if rem <= 0 or rem % (2 * Dk) != 0:
            raise ValueError(f"Cannot infer Hk from conv_state shape {conv_state.shape}")
        Hk = rem // (2 * Dk)
    Hk = int(Hk)
    L_conv = int(conv_state.shape[1])
    d_conv = 2 * Hk * Dk + Hv * Dv

    qkv_arr = np.ascontiguousarray(mixed_qkv, dtype=np.float32)
    if qkv_arr.ndim != 2 or qkv_arr.shape[1] != d_conv:
        raise ValueError(f"mixed_qkv must have shape (K, {d_conv}), got {qkv_arr.shape}")
    K = int(qkv_arr.shape[0])
    if K <= 0:
        raise ValueError("K must be >= 1")

    cw_arr = np.ascontiguousarray(conv_w, dtype=np.float32).reshape(d_conv, L_conv)
    a_arr = np.ascontiguousarray(a_in, dtype=np.float32).reshape(K, Hv)
    b_arr = np.ascontiguousarray(b_in, dtype=np.float32).reshape(K, Hv)
    al_arr = np.ascontiguousarray(a_log, dtype=np.float32).reshape(Hv)
    dt_arr = np.ascontiguousarray(dt_bias, dtype=np.float32).reshape(Hv)
    z_arr = np.ascontiguousarray(z_in, dtype=np.float32).reshape(K, Hv * Dv)
    nw_arr = np.ascontiguousarray(norm_w, dtype=np.float32).reshape(Dv)

    cst_in_place = conv_state.dtype == np.float32 and conv_state.flags["C_CONTIGUOUS"]
    rec_in_place = rec_state.dtype == np.float32 and rec_state.flags["C_CONTIGUOUS"]
    cst_buf = conv_state if cst_in_place else np.ascontiguousarray(conv_state, dtype=np.float32)
    rec_buf = rec_state if rec_in_place else np.ascontiguousarray(rec_state, dtype=np.float32)
    out = np.empty((K, Hv * Dv), dtype=np.float32)

    lib = load_deltanet_lib()
    if lib is not None:
        pf = ctypes.POINTER(ctypes.c_float)
        rc = lib.xeno_deltanet_verify_chunk_f32_api(
            qkv_arr.ctypes.data_as(pf),
            cst_buf.ctypes.data_as(pf),
            cw_arr.ctypes.data_as(pf),
            a_arr.ctypes.data_as(pf),
            b_arr.ctypes.data_as(pf),
            al_arr.ctypes.data_as(pf),
            dt_arr.ctypes.data_as(pf),
            z_arr.ctypes.data_as(pf),
            nw_arr.ctypes.data_as(pf),
            float(norm_eps),
            rec_buf.ctypes.data_as(pf),
            out.ctypes.data_as(pf),
            K, Hk, Hv, Dk, Dv, L_conv,
        )
        if rc != 0:
            raise RuntimeError(f"xeno_deltanet_verify_chunk_f32_api failed with rc={rc}")
    else:
        for t in range(K):
            out[t] = deltanet_decode_step(
                qkv_arr[t], cst_buf, cw_arr, a_arr[t], b_arr[t],
                al_arr, dt_arr, z_arr[t], nw_arr, rec_buf,
                norm_eps=norm_eps, Hk=Hk, Hv=Hv, Dk=Dk, Dv=Dv,
            )

    if not cst_in_place:
        np.copyto(conv_state, cst_buf.astype(conv_state.dtype, copy=False))
    if not rec_in_place:
        np.copyto(rec_state, rec_buf.astype(rec_state.dtype, copy=False))
    return out


def deltanet_state_xor(base: np.ndarray, cur: np.ndarray) -> np.ndarray:
    """Bit-exact self-inverse AVX2 XOR-delta on equal-sized contiguous float32/uint32 arrays."""
    b_u32 = np.ascontiguousarray(base).view(np.uint32).ravel()
    c_u32 = np.ascontiguousarray(cur).view(np.uint32).ravel()
    if b_u32.size != c_u32.size:
        raise ValueError(f"State size mismatch: {b_u32.size} vs {c_u32.size}")
    out_u32 = np.empty_like(b_u32)
    lib = load_deltanet_lib()
    if lib is not None and b_u32.size > 0:
        pu32 = ctypes.POINTER(ctypes.c_uint32)
        rc = lib.xeno_deltanet_state_xor_u32_api(
            b_u32.ctypes.data_as(pu32),
            c_u32.ctypes.data_as(pu32),
            out_u32.ctypes.data_as(pu32),
            b_u32.size,
        )
        if rc != 0:
            raise RuntimeError(f"xeno_deltanet_state_xor_u32_api failed with rc={rc}")
    else:
        np.bitwise_xor(b_u32, c_u32, out=out_u32)
    return out_u32.view(base.dtype).reshape(base.shape)


def deltanet_state_edit(
    rec_state: np.ndarray,
    bias: Optional[np.ndarray] = None,
    gate: Optional[np.ndarray] = None,
    *,
    strength: float = 1.0,
    scale: float = 1.0,
    eps: float = 1e-12,
    preserve_row_norm: bool = False,
) -> np.ndarray:
    """Apply a one-shot in-place steering edit to DeltaNet rec_state (Hv, Dk, Dv).

    Zero weight changes and zero per-token decode overhead. ``strength == 0.0``
    is a guaranteed bit-exact no-op. Set ``XENO_DELTANET_FORCE_NUMPY=1`` to
    force the FP64 NumPy reference path for cross-check testing.
    """
    if rec_state.ndim != 3:
        raise ValueError(f"rec_state must have shape (Hv, Dk, Dv), got {rec_state.shape}")
    Hv, Dk, Dv = (int(rec_state.shape[0]), int(rec_state.shape[1]), int(rec_state.shape[2]))
    if Hv <= 0 or Dk <= 0 or Dv <= 0:
        raise ValueError(f"rec_state dimensions must be positive, got {rec_state.shape}")
    s_f = float(strength)
    sc_f = float(scale)
    eps_f = float(eps)
    if not (np.isfinite(s_f) and np.isfinite(sc_f) and np.isfinite(eps_f)) or eps_f < 0.0:
        raise ValueError("strength, scale, and eps must be finite with eps >= 0")

    b_arr: Optional[np.ndarray] = None
    if bias is not None:
        b_arr = np.ascontiguousarray(bias, dtype=np.float32)
        if b_arr.shape != (Hv, Dk, Dv):
            raise ValueError(f"bias must have shape ({Hv}, {Dk}, {Dv}), got {b_arr.shape}")

    g_arr: Optional[np.ndarray] = None
    if gate is not None:
        g_raw = np.ascontiguousarray(gate, dtype=np.float32)
        if g_raw.shape == (Hv, Dk, 1):
            g_arr = g_raw.reshape(Hv, Dk)
        elif g_raw.shape == (Hv, Dk):
            g_arr = g_raw
        else:
            raise ValueError(f"gate must have shape ({Hv}, {Dk}) or ({Hv}, {Dk}, 1), got {g_raw.shape}")

    if s_f == 0.0 or (b_arr is None and g_arr is None):
        return rec_state

    mode = XENO_DN_EDIT_NORM_PRESERVED if preserve_row_norm else XENO_DN_EDIT_AFFINE
    rec_in_place = rec_state.dtype == np.float32 and rec_state.flags["C_CONTIGUOUS"]
    rec_buf = rec_state if rec_in_place else np.ascontiguousarray(rec_state, dtype=np.float32)

    force_np = os.environ.get("XENO_DELTANET_FORCE_NUMPY") == "1"
    lib = None if force_np else load_deltanet_lib()
    if lib is not None:
        pf = ctypes.POINTER(ctypes.c_float)
        b_ptr = b_arr.ctypes.data_as(pf) if b_arr is not None else ctypes.cast(0, pf)
        g_ptr = g_arr.ctypes.data_as(pf) if g_arr is not None else ctypes.cast(0, pf)
        rc = lib.xeno_deltanet_state_edit_f32_api(
            rec_buf.ctypes.data_as(pf),
            b_ptr,
            g_ptr,
            Hv, Dk, Dv,
            s_f, sc_f, eps_f,
            mode,
        )
        if rc != 0:
            raise RuntimeError(f"xeno_deltanet_state_edit_f32_api failed with rc={rc}")
    else:
        s64 = rec_buf.astype(np.float64)
        norm0_sq = np.sum(s64 * s64, axis=-1, keepdims=True) if preserve_row_norm else None
        if g_arr is not None:
            s64 = (1.0 + s_f * g_arr.astype(np.float64)[..., None]) * s64
        if b_arr is not None:
            s64 = s64 + (s_f * sc_f) * b_arr.astype(np.float64)
        if preserve_row_norm and norm0_sq is not None:
            eps_sq = eps_f * eps_f
            norm1_sq = np.sum(s64 * s64, axis=-1, keepdims=True)
            safe = (norm0_sq > eps_sq) & (norm1_sq > eps_sq)
            ratio = np.where(safe, norm0_sq / np.maximum(norm1_sq, max(eps_sq, 1e-30)), 1.0)
            s64 = s64 * np.sqrt(ratio)
        np.copyto(rec_buf, s64.astype(np.float32))

    if not rec_in_place:
        np.copyto(rec_state, rec_buf.astype(rec_state.dtype, copy=False))
    return rec_state


def _read_safetensors_numpy(path: Union[str, Path]) -> Dict[str, np.ndarray]:
    """Read F32/F16/BF16 tensors from a .safetensors file using stdlib + NumPy only."""
    data = Path(path).read_bytes()
    if len(data) < 8:
        raise ValueError(f"Invalid safetensors file (too short): {path}")
    (header_len,) = struct.unpack("<Q", data[:8])
    if 8 + header_len > len(data):
        raise ValueError(f"Corrupt safetensors header length {header_len} > {len(data) - 8}")
    header = json.loads(data[8 : 8 + header_len].decode("utf-8"))
    payload = data[8 + header_len :]
    out: Dict[str, np.ndarray] = {}
    for key, meta in header.items():
        if key == "__metadata__":
            continue
        dtype_tag = meta["dtype"]
        shape = tuple(int(x) for x in meta["shape"])
        start, end = (int(meta["data_offsets"][0]), int(meta["data_offsets"][1]))
        if start < 0 or end < start or end > len(payload):
            raise ValueError(f"Out-of-bounds tensor offsets for {key!r}: {(start, end)}")
        raw = payload[start:end]
        if dtype_tag == "F32":
            arr = np.frombuffer(raw, dtype="<f4").copy().reshape(shape)
        elif dtype_tag == "F16":
            arr = np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape)
        elif dtype_tag == "BF16":
            u16 = np.frombuffer(raw, dtype="<u2")
            arr = (u16.astype(np.uint32) << np.uint32(16)).view(np.float32).copy().reshape(shape)
        else:
            raise ValueError(f"Unsupported safetensors dtype {dtype_tag!r} for tensor {key!r}")
        out[key] = arr
    return out


class DeltaNetStateEdit:
    """Multi-layer one-shot recurrent-state steering adapter (pure NumPy + stdlib).

    Compatible with adapter layouts exposing layer-indexed ``B`` (``[L, Hv, Dk, Dv]``)
    and/or ``G`` (``[L, Hv, Dk]`` or ``[L, Hv, Dk, 1]``) tensors plus optional JSON
    metadata (``layers``, ``scale``, ``strength``, ``epsilon``).
    """

    def __init__(
        self,
        layers: Sequence[int],
        *,
        bias: Optional[np.ndarray] = None,
        gate: Optional[np.ndarray] = None,
        scale: float = 0.07,
        strength: float = 1.0,
        eps: float = 1e-12,
        preserve_row_norm: bool = False,
        metadata: Optional[dict] = None,
    ) -> None:
        self.layers = tuple(int(x) for x in layers)
        self._layer_to_slot = {layer_idx: slot for slot, layer_idx in enumerate(self.layers)}
        if bias is None and gate is None:
            raise ValueError("DeltaNetStateEdit requires at least one of bias (B) or gate (G)")
        self.bias = np.ascontiguousarray(bias, dtype=np.float32) if bias is not None else None
        if self.bias is not None and (self.bias.ndim != 4 or self.bias.shape[0] != len(self.layers)):
            raise ValueError(f"bias must have shape ({len(self.layers)}, Hv, Dk, Dv), got {self.bias.shape}")
        if gate is not None:
            g_arr = np.ascontiguousarray(gate, dtype=np.float32)
            if g_arr.ndim == 4 and g_arr.shape[-1] == 1:
                g_arr = g_arr.reshape(g_arr.shape[:3])
            if g_arr.ndim != 3 or g_arr.shape[0] != len(self.layers):
                raise ValueError(f"gate must have shape ({len(self.layers)}, Hv, Dk[, 1]), got {gate.shape}")
            self.gate: Optional[np.ndarray] = g_arr
        else:
            self.gate = None
        self.scale = float(scale)
        self.strength = float(strength)
        self.eps = float(eps)
        self.preserve_row_norm = bool(preserve_row_norm)
        self.metadata = dict(metadata) if metadata else {}

    def has_layer(self, layer_idx: int) -> bool:
        """Return True when this adapter covers ``layer_idx``."""
        return int(layer_idx) in self._layer_to_slot

    def layer_params(self, layer_idx: int) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Return ``(bias_slice, gate_slice)`` for ``layer_idx`` or raise KeyError."""
        slot = self._layer_to_slot.get(int(layer_idx))
        if slot is None:
            raise KeyError(f"Layer {layer_idx} not covered by DeltaNetStateEdit")
        b = self.bias[slot] if self.bias is not None else None
        g = self.gate[slot] if self.gate is not None else None
        return b, g

    def apply_layer(
        self,
        layer_idx: int,
        rec_state: np.ndarray,
        *,
        strength: Optional[float] = None,
    ) -> bool:
        """Edit ``rec_state`` in-place if ``layer_idx`` is covered by this adapter."""
        if not self.has_layer(layer_idx):
            return False
        b, g = self.layer_params(layer_idx)
        deltanet_state_edit(
            rec_state,
            bias=b,
            gate=g,
            strength=self.strength if strength is None else float(strength),
            scale=self.scale,
            eps=self.eps,
            preserve_row_norm=self.preserve_row_norm,
        )
        return True

    @classmethod
    def from_safetensors(
        cls,
        safetensors_path: Union[str, Path],
        config_path: Optional[Union[str, Path]] = None,
    ) -> "DeltaNetStateEdit":
        """Load a state-edit adapter from .safetensors (+ optional config.json) without torch."""
        tensors = _read_safetensors_numpy(safetensors_path)
        bias = tensors.get("B")
        gate = tensors.get("G")
        if bias is None and gate is None:
            raise ValueError(f"Expected 'B' and/or 'G' tensors in {safetensors_path}, got {sorted(tensors)}")
        cfg: dict = {}
        if config_path is not None:
            cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
        n_layers = int(bias.shape[0] if bias is not None else gate.shape[0])
        layers = cfg.get("layers", list(range(n_layers)))
        return cls(
            layers=layers,
            bias=bias,
            gate=gate,
            scale=float(cfg.get("scale", 0.07)),
            strength=float(cfg.get("strength", 1.0)),
            eps=float(cfg.get("epsilon", 1e-12)),
            preserve_row_norm=bool(cfg.get("preserve_row_norm", False)),
            metadata=cfg,
        )


def _byte_transpose_4(arr_u32: np.ndarray) -> bytes:
    b = arr_u32.view(np.uint8).reshape(-1, 4)
    return np.ascontiguousarray(b.T).tobytes()


def _byte_untranspose_4(data: bytes, count: int) -> np.ndarray:
    b = np.frombuffer(data, dtype=np.uint8).reshape(4, count)
    return np.ascontiguousarray(b.T).view(np.uint32).reshape(count)


class DeltaNetStateVault:
    """Bit-exact XOR-delta checkpoint vault for speculative tree rollback on hybrid models.

    Stores a root snapshot verbatim and child checkpoints as byte-transposed zlib-compressed
    XOR deltas against their parent snapshot (`np.array_equal` / `memcmp == 0` guaranteed).
    """

    def __init__(self, rec_state: np.ndarray, conv_state: np.ndarray, *, compress_level: int = 1) -> None:
        self._rec_shape = tuple(rec_state.shape)
        self._rec_dtype = rec_state.dtype
        self._conv_shape = tuple(conv_state.shape)
        self._conv_dtype = conv_state.dtype
        self._compress_level = int(compress_level)
        self._root_rec = np.ascontiguousarray(rec_state).copy()
        self._root_conv = np.ascontiguousarray(conv_state).copy()
        self._snapshots: Dict[str, Tuple[Optional[str], bytes, bytes]] = {}
        self._raw_bytes_total = int(self._root_rec.nbytes + self._root_conv.nbytes)
        self._stored_bytes_total = self._raw_bytes_total

    def save_branch(self, name: str, rec_state: np.ndarray, conv_state: np.ndarray, *, parent: Optional[str] = None) -> int:
        if name == "root":
            raise ValueError("Snapshot name 'root' is reserved")
        p_rec, p_conv = (self._root_rec, self._root_conv) if parent in (None, "root") else self.restore_pair(parent)
        dx_rec = deltanet_state_xor(p_rec, rec_state)
        dx_conv = deltanet_state_xor(p_conv, conv_state)
        c_rec = zlib.compress(_byte_transpose_4(dx_rec.view(np.uint32).ravel()), self._compress_level)
        c_conv = zlib.compress(_byte_transpose_4(dx_conv.view(np.uint32).ravel()), self._compress_level)
        self._snapshots[name] = (parent, c_rec, c_conv)
        stored = len(c_rec) + len(c_conv)
        self._stored_bytes_total += stored
        self._raw_bytes_total += int(rec_state.nbytes + conv_state.nbytes)
        return stored

    def restore_pair(self, name: str) -> Tuple[np.ndarray, np.ndarray]:
        if name == "root":
            return self._root_rec.copy(), self._root_conv.copy()
        if name not in self._snapshots:
            raise KeyError(f"Unknown snapshot {name!r}")
        parent, c_rec, c_conv = self._snapshots[name]
        p_rec, p_conv = self.restore_pair("root" if parent is None else parent)
        n_rec = int(self._root_rec.nbytes // 4)
        n_conv = int(self._root_conv.nbytes // 4)
        dx_rec = _byte_untranspose_4(zlib.decompress(c_rec), n_rec).view(self._rec_dtype).reshape(self._rec_shape)
        dx_conv = _byte_untranspose_4(zlib.decompress(c_conv), n_conv).view(self._conv_dtype).reshape(self._conv_shape)
        return deltanet_state_xor(p_rec, dx_rec), deltanet_state_xor(p_conv, dx_conv)

    def restore_into(self, name: str, rec_state: np.ndarray, conv_state: np.ndarray) -> None:
        r, c = self.restore_pair(name)
        np.copyto(rec_state, r)
        np.copyto(conv_state, c)

    def apply_reversible_edit(
        self,
        name: str,
        rec_state: np.ndarray,
        conv_state: np.ndarray,
        *,
        bias: Optional[np.ndarray] = None,
        gate: Optional[np.ndarray] = None,
        strength: float = 1.0,
        scale: float = 1.0,
        eps: float = 1e-12,
        preserve_row_norm: bool = False,
        parent: Optional[str] = None,
    ) -> dict:
        """Snapshot pre-edit state, apply a one-shot steering edit, and record post-edit delta."""
        if name == "root":
            raise ValueError("Snapshot name 'root' is reserved")
        pre_name = f"{name}__pre"
        pre_bytes = self.save_branch(pre_name, rec_state, conv_state, parent=parent)
        deltanet_state_edit(
            rec_state,
            bias=bias,
            gate=gate,
            strength=strength,
            scale=scale,
            eps=eps,
            preserve_row_norm=preserve_row_norm,
        )
        post_bytes = self.save_branch(name, rec_state, conv_state, parent=pre_name)
        return {
            "branch": name,
            "pre_branch": pre_name,
            "stored_bytes": pre_bytes + post_bytes,
            "compression_ratio": self.compression_ratio,
        }

    def rollback_edit(self, name: str, rec_state: np.ndarray, conv_state: np.ndarray) -> None:
        """Restore the exact bit-identical pre-edit state recorded by ``apply_reversible_edit``."""
        self.restore_into(f"{name}__pre", rec_state, conv_state)

    @property
    def compression_ratio(self) -> float:
        return self._stored_bytes_total / self._raw_bytes_total if self._raw_bytes_total else 1.0


def patch_qwen35_deltanet(
    model,
    *,
    state_edit: Optional[DeltaNetStateEdit] = None,
    edit_strength: Optional[float] = None,
    vault_rollback: bool = False,
    edit_branch: str = "post_prefill",
) -> tuple[int, int]:
    """Patch Qwen3.5 GatedDeltaNet decode (seq_len==1) and RMSNorm(1+w) with C99 kernels.

    Optionally accepts a ``DeltaNetStateEdit`` adapter applied **once** right after
    prefill (``seq_len > 1``) on covered layers — zero overhead on ``seq_len == 1``
    decode steps. When ``state_edit`` is supplied, attaches a controller at
    ``model._xeno_deltanet_edit`` exposing ``applied_layers``, ``vaults``,
    ``reset()``, and ``rollback(cache, layer_idx=None)``.

    Imports torch lazily inside this function so `import xeno_py` stays zero-PyTorch.
    Returns `(n_deltanet_patched, n_rmsnorm_patched)`.
    """
    import types
    import torch

    lib = load_deltanet_lib()
    if lib is None:
        raise RuntimeError("Native libxeno_deltanet library could not be loaded or compiled")
    pf = ctypes.POINTER(ctypes.c_float)

    class _StateEditController:
        def __init__(self) -> None:
            self._applied: set[tuple[int, int]] = set()
            self.applied_layers: set[int] = set()
            self.vaults: Dict[int, DeltaNetStateVault] = {}

        def reset(self) -> None:
            self._applied.clear()
            self.applied_layers.clear()
            self.vaults.clear()

        def rollback(self, cache, layer_idx: Optional[int] = None) -> int:
            targets = [int(layer_idx)] if layer_idx is not None else sorted(self.vaults)
            restored = 0
            for li in targets:
                vault = self.vaults.get(li)
                if vault is None:
                    continue
                rec = cache.get_recurrent_state(li, state_idx=0)
                if rec is None:
                    continue
                cst = cache.get_conv_state(li, state_idx=0) if hasattr(cache, "get_conv_state") else None
                rec_np = rec.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
                had_batch = rec_np.ndim == 4 and rec_np.shape[0] == 1
                rec_3d = rec_np[0].copy() if had_batch else rec_np.copy()
                conv_np = (
                    cst.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().copy()
                    if cst is not None
                    else np.zeros((0,), dtype=np.float32)
                )
                vault.rollback_edit(edit_branch, rec_3d, conv_np)
                restored_t = torch.from_numpy(rec_3d[None, ...] if had_batch else rec_3d).to(
                    device=rec.device, dtype=rec.dtype
                )
                rec.copy_(restored_t)
                if cst is not None and conv_np.size > 0:
                    cst.copy_(torch.from_numpy(conv_np).to(device=cst.device, dtype=cst.dtype))
                restored += 1
            return restored

    ctrl = _StateEditController() if state_edit is not None else None
    if ctrl is not None:
        model._xeno_deltanet_edit = ctrl

    n_rms = 0
    n_dn = 0
    for mod in model.modules():
        cls_name = mod.__class__.__name__
        if cls_name == "Qwen3_5RMSNorm":
            w_np = mod.weight.detach().float().cpu().contiguous().numpy()
            eps = float(mod.eps)

            def _rms_fwd(self, x, _w=w_np, _eps=eps):
                xc = x.detach().float().contiguous()
                d = xc.shape[-1]
                rows = xc.numel() // d
                y = torch.empty_like(xc)
                lib.xeno_deltanet_rmsnorm_1pw_f32_api(
                    xc.numpy().ctypes.data_as(pf),
                    _w.ctypes.data_as(pf),
                    rows, d, _eps,
                    y.numpy().ctypes.data_as(pf),
                )
                return y.type_as(x)

            mod.forward = types.MethodType(_rms_fwd, mod)
            n_rms += 1
        elif cls_name == "Qwen3_5GatedDeltaNet":
            orig_fwd = mod.forward
            conv_w = mod.conv1d.weight.detach().float().cpu().squeeze(1).contiguous().numpy()
            a_log = mod.A_log.detach().float().cpu().contiguous().numpy()
            dt_bias = mod.dt_bias.detach().float().cpu().contiguous().numpy()
            norm_w = mod.norm.weight.detach().float().cpu().contiguous().numpy()
            norm_eps = float(mod.norm.variance_epsilon)
            Hk = int(mod.num_k_heads)
            Hv = int(mod.num_v_heads)
            Dk = int(mod.head_k_dim)
            Dv = int(mod.head_v_dim)
            Lc = int(conv_w.shape[-1])
            has_edit = bool(
                state_edit is not None
                and hasattr(mod, "layer_idx")
                and state_edit.has_layer(int(mod.layer_idx))
            )

            def _dn_fwd(
                self, hidden_states, cache_params=None, cache_position=None, attention_mask=None,
                _orig=orig_fwd, _cw=conv_w, _al=a_log, _dtb=dt_bias, _nw=norm_w, _eps=norm_eps,
                _Hk=Hk, _Hv=Hv, _Dk=Dk, _Dv=Dv, _Lc=Lc, _has_edit=has_edit, **kwargs
            ):
                cache = cache_params if cache_params is not None else kwargs.get("cache", None)
                if cache is not None and hidden_states.device.type == "cpu" and hidden_states.shape[0] == 1 and hidden_states.shape[1] == 1:
                    rec = cache.get_recurrent_state(self.layer_idx, state_idx=0)
                    cst = cache.get_conv_state(self.layer_idx, state_idx=0) if hasattr(cache, "get_conv_state") else None
                    if rec is not None and cst is not None and cst.shape[-1] == _Lc and rec.is_contiguous() and cst.is_contiguous() and rec.dtype == torch.float32 and cst.dtype == torch.float32:
                        mixed_qkv = self.in_proj_qkv(hidden_states).float().contiguous().view(-1)
                        z = self.in_proj_z(hidden_states).float().contiguous().view(-1)
                        b = self.in_proj_b(hidden_states).float().contiguous().view(-1)
                        a = self.in_proj_a(hidden_states).float().contiguous().view(-1)
                        out_buf = torch.empty((_Hv * _Dv,), dtype=torch.float32)
                        rc = lib.xeno_deltanet_decode_step_f32_api(
                            mixed_qkv.numpy().ctypes.data_as(pf),
                            cst.numpy().ctypes.data_as(pf),
                            _cw.ctypes.data_as(pf),
                            a.numpy().ctypes.data_as(pf),
                            b.numpy().ctypes.data_as(pf),
                            _al.ctypes.data_as(pf),
                            _dtb.ctypes.data_as(pf),
                            z.numpy().ctypes.data_as(pf),
                            _nw.ctypes.data_as(pf),
                            _eps,
                            rec.numpy().ctypes.data_as(pf),
                            out_buf.numpy().ctypes.data_as(pf),
                            _Hk, _Hv, _Dk, _Dv, _Lc,
                        )
                        if rc == 0:
                            return self.out_proj(out_buf.view(1, 1, _Hv * _Dv).type_as(hidden_states))
                out = _orig(hidden_states, cache_params=cache_params, cache_position=cache_position, attention_mask=attention_mask, **kwargs)
                if _has_edit and ctrl is not None and state_edit is not None and cache is not None and hidden_states.shape[1] > 1:
                    li = int(self.layer_idx)
                    key = (id(cache), li)
                    if key not in ctrl._applied:
                        rec = cache.get_recurrent_state(li, state_idx=0)
                        if rec is not None:
                            eff_str = state_edit.strength if edit_strength is None else float(edit_strength)
                            b_sl, g_sl = state_edit.layer_params(li)
                            is_inplace = rec.device.type == "cpu" and rec.dtype == torch.float32 and rec.is_contiguous() and rec.ndim == 3
                            if is_inplace and not vault_rollback:
                                deltanet_state_edit(
                                    rec.detach().numpy(),
                                    bias=b_sl,
                                    gate=g_sl,
                                    strength=eff_str,
                                    scale=state_edit.scale,
                                    eps=state_edit.eps,
                                    preserve_row_norm=state_edit.preserve_row_norm,
                                )
                            else:
                                rec_cpu = rec.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
                                had_batch = rec_cpu.ndim == 4 and rec_cpu.shape[0] == 1
                                rec_3d = rec_cpu[0].copy() if had_batch else rec_cpu.copy()
                                if vault_rollback:
                                    cst = cache.get_conv_state(li, state_idx=0) if hasattr(cache, "get_conv_state") else None
                                    conv_cpu = (
                                        cst.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().copy()
                                        if cst is not None
                                        else np.zeros((0,), dtype=np.float32)
                                    )
                                    vault = DeltaNetStateVault(rec_3d, conv_cpu)
                                    vault.apply_reversible_edit(
                                        edit_branch,
                                        rec_3d,
                                        conv_cpu,
                                        bias=b_sl,
                                        gate=g_sl,
                                        strength=eff_str,
                                        scale=state_edit.scale,
                                        eps=state_edit.eps,
                                        preserve_row_norm=state_edit.preserve_row_norm,
                                    )
                                    ctrl.vaults[li] = vault
                                else:
                                    deltanet_state_edit(
                                        rec_3d,
                                        bias=b_sl,
                                        gate=g_sl,
                                        strength=eff_str,
                                        scale=state_edit.scale,
                                        eps=state_edit.eps,
                                        preserve_row_norm=state_edit.preserve_row_norm,
                                    )
                                rec.copy_(torch.from_numpy(rec_3d[None, ...] if had_batch else rec_3d).to(device=rec.device, dtype=rec.dtype))
                            ctrl._applied.add(key)
                            ctrl.applied_layers.add(li)
                return out

            mod.forward = types.MethodType(_dn_fwd, mod)
            n_dn += 1
    return n_dn, n_rms
