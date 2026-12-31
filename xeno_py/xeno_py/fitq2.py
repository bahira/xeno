# SPDX-License-Identifier: Apache-2.0
"""FITQ 2.0 pure-NumPy + stdlib codec, sharded safetensors container v2 reader/writer/verifier,
block-128 dynamic A8 forward pass, CPU quantizer, and +0 B row-scale healer.

Zero PyTorch and zero mandatory safetensors package dependency: reads and writes
standard Hugging Face `.safetensors` shards directly via struct/json/mmap/numpy
with full `safetensors.safe_open` interoperability.

Reference format math from Morrowmake/fitq FORMAT.md (Apache-2.0, Copyright 2026 Morrowmake).
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
from decimal import Decimal
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import re
import struct
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "FORMAT_MAGIC",
    "FORMAT_VERSION_20",
    "MANIFEST_NAME",
    "SAFETENSORS_EXT",
    "SAFETENSORS_SINGLE_NAME",
    "SAFETENSORS_INDEX_NAME",
    "TILE_ORDER_V2",
    "ALIGN_V2",
    "SHARD_ALIGN_V2",
    "FITQ1_LEGACY_CODES",
    "RETIRED_KINDS_V2",
    "Fitq2FormatError",
    "Fitq2CodeType",
    "FITQ2_CODES",
    "FITQ2_CODE_ORDER",
    "DTYPES",
    "canon_json",
    "logical_weights_sha256_v2",
    "ring_word_counts",
    "row_words",
    "check_ring_pad_bits",
    "decode_rings",
    "decode_tiles",
    "packed_rows_q",
    "q_to_weight",
    "tiles_to_matrix",
    "matrix_to_input_major",
    "input_major_to_row_major",
    "fwht_blocks_f64",
    "pack_sign_bits",
    "unpack_sign_bits",
    "rotate_matrix",
    "unrotate_matrix",
    "exact_to_f32",
    "effective_a8_block",
    "quantize_a8_blocks",
    "fitq2_forward_a8",
    "fitq2_forward_fp32",
    "load_fitq2_native",
    "PackedRecord",
    "Plain8Record",
    "Int8RowRecord",
    "PackedRowRecord",
    "ExactRecord",
    "SignRecord",
    "Fitq2Reader",
    "Fitq2Writer",
    "inject_quantization_config",
    "encode_ring_numpy",
    "quantize_linear_fitq2",
    "quantize_row_table_fitq2",
    "heal_s_row_fitq2",
    "HotColdVocabPlan",
    "compute_cauchy_schwarz_scales",
    "block_ldlq_hessian_quantize",
    "refit_svh_hessian",
    "split_hot_cold_vocab",
    "eval_hot_cold_vocab",
]

FORMAT_MAGIC = "FITQ"
FORMAT_VERSION_20 = 2
FILE_EXTENSION_V1 = ".fitq"
MANIFEST_NAME = "fitq_manifest.json"
SAFETENSORS_EXT = ".safetensors"
SAFETENSORS_SINGLE_NAME = "model.safetensors"
SAFETENSORS_INDEX_NAME = "model.safetensors.index.json"
TILE_ORDER_V2 = "input_major"
ALIGN_V2 = 256
SHARD_ALIGN_V2 = 16384
PAD_TENSOR_PREFIX = "__fitq_pad_"
SHARD_PAD_TENSOR = "__fitq_shard_pad"
_ALIGNED_PART_SUFFIXES = (".streams", ".q", ".s_row", ".scales")

U32 = np.uint32
U64 = np.uint64
F32 = np.float32
F64 = np.float64

FITQ1_LEGACY_CODES: frozenset[str] = frozenset({"t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"})
RETIRED_KINDS_V2: frozenset[str] = frozenset({"plain6", "int6row", "packed4row", "nvfp4", "mxfp8"})
_COMMON_KEYS = frozenset({"kind", "layer", "role", "shape", "parts"})
_KIND_EXTRA_KEYS_V2: Dict[str, frozenset[str]] = {
    "packed": frozenset({"code", "effort", "unit", "rot_in", "rot_out", "sign_in", "tile_order"}),
    "plain8": frozenset({"rot_in", "rot_out", "sign_in"}),
    "int8row": frozenset(),
    "packedrow": frozenset({"code", "effort", "unit"}),
    "exact": frozenset({"dtype"}),
    "signs": frozenset({"n", "block"}),
}
_FORBIDDEN_COMPACT_KEYS = ("L", "kS", "V", "centre", "s_row_dtype")
_DEC = json.JSONDecoder()
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

_FITQ2_K0 = np.array([0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423], dtype=U32)
_FITQ2_K1 = np.array([0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37], dtype=U32)


class Fitq2FormatError(ValueError):
    """Raised when a FITQ 2.0 record, stream, or container violates FORMAT.md."""


@dataclass(frozen=True)
class Fitq2CodeType:
    name: str
    bits: float
    family: str
    V: int
    L: int
    kS_c: int
    f_bits: int
    sc: int
    delta: int
    W: int
    c256: int
    unit_hex: int

    @property
    def centre(self) -> float:
        return self.c256 / 256.0

    @property
    def kS(self) -> int:
        return self.kS_c + self.V * self.f_bits

    @property
    def is_split(self) -> bool:
        return self.f_bits > 0

    @property
    def unit_f32(self) -> float:
        return float(struct.unpack("<f", struct.pack("<I", self.unit_hex))[0])

    @property
    def needs_signed_xor(self) -> bool:
        return self.centre >= 64.0


FITQ2_CODES: Dict[str, Fitq2CodeType] = {
    "fq0p5":  Fitq2CodeType("fq0p5",  0.50, "V16_LIN",  16, 32,  8, 0, 1, 0,  4,   384, 0x3F40BFF2),
    "fq0p75": Fitq2CodeType("fq0p75", 0.75, "V16_TERN", 16, 32, 12, 0, 1, 0,  6,   256, 0x3FA43882),
    "fq1":    Fitq2CodeType("fq1",    1.00, "U4_V8",     8, 32,  8, 0, 1, 0,  8,  1920, 0x3E56958A),
    "fq1p25": Fitq2CodeType("fq1p25", 1.25, "Q2",        8, 32, 10, 0, 1, 0, 10,  3840, 0x3E18AD25),
    "fq1p5":  Fitq2CodeType("fq1p5",  1.50, "Q2",        8, 32, 12, 0, 1, 0, 12,  3840, 0x3E19EED5),
    "fq1p75": Fitq2CodeType("fq1p75", 1.75, "Q2",        4, 32,  7, 0, 1, 0, 14,  3840, 0x3E24ED9B),
    "fq2":    Fitq2CodeType("fq2",    2.00, "Q3",        4, 32,  8, 0, 1, 0, 16,  5760, 0x3E004030),
    "fq2p5":  Fitq2CodeType("fq2p5",  2.50, "Q3",        4, 32, 10, 0, 1, 0, 20,  5760, 0x3E05617A),
    "fq3":    Fitq2CodeType("fq3",    3.00, "Q2",        4, 32,  8, 1, 1, 8, 24,  4864, 0x3E18A01C),
    "fq3p5":  Fitq2CodeType("fq3p5",  3.50, "Q2",        4, 24,  6, 2, 1, 4, 28,  5376, 0x3E14F4B8),
    "fq4":    Fitq2CodeType("fq4",    4.00, "Q3",        4, 32,  8, 2, 1, 4, 32,  7296, 0x3DF62ACF),
    "fq4p5":  Fitq2CodeType("fq4p5",  4.50, "Q3",        4, 32, 10, 2, 1, 4, 36,  7296, 0x3DFCE181),
    "fq5":    Fitq2CodeType("fq5",    5.00, "Q3",        4, 32,  8, 3, 4, 7, 40, 29312, 0x3D073D59),
    "fq5p5":  Fitq2CodeType("fq5p5",  5.50, "Q3",        4, 24,  6, 4, 3, 4, 44, 24960, 0x3D1DDC2B),
    "fq6":    Fitq2CodeType("fq6",    6.00, "Q4",        4, 32,  8, 4, 3, 4, 48, 30720, 0x3D116618),
}
FITQ2_CODE_ORDER: Tuple[str, ...] = tuple(FITQ2_CODES.keys())

DTYPES: Dict[str, Tuple[int, str]] = {
    "BOOL": (1, "u1"),
    "U8": (1, "u1"),
    "I8": (1, "i1"),
    "U16": (2, "<u2"),
    "I16": (2, "<i2"),
    "U32": (4, "<u4"),
    "I32": (4, "<i4"),
    "U64": (8, "<u8"),
    "I64": (8, "<i8"),
    "F16": (2, "<f2"),
    "BF16": (2, "<u2"),
    "F32": (4, "<f4"),
    "F64": (8, "<f8"),
    "F8_E4M3": (1, "u1"),
    "F8_E5M2": (1, "u1"),
}


def _f8_table(ebits: int, mbits: int, bias: int, e4m3: bool) -> np.ndarray:
    out = np.empty(256, dtype=F32)
    for v in range(256):
        s = -1.0 if v & 0x80 else 1.0
        e = (v >> mbits) & ((1 << ebits) - 1)
        m = v & ((1 << mbits) - 1)
        if e4m3 and e == 15 and m == 7:
            out[v] = np.nan
        elif not e4m3 and e == 31:
            out[v] = s * np.inf if m == 0 else np.nan
        elif e == 0:
            out[v] = s * m * (2.0 ** (1 - bias - mbits))
        else:
            out[v] = s * (1.0 + m / (1 << mbits)) * (2.0 ** (e - bias))
    return out


_F8_E4M3 = _f8_table(4, 3, 7, True)
_F8_E5M2 = _f8_table(5, 2, 15, False)


def exact_to_f32(dtype: str, arr: np.ndarray) -> np.ndarray:
    if dtype == "BF16":
        return (arr.astype(np.uint32) << np.uint32(16)).view(F32)
    if dtype == "F8_E4M3":
        return _F8_E4M3[arr]
    if dtype == "F8_E5M2":
        return _F8_E5M2[arr]
    return arr.astype(F32)


# ---------------------------------------------------------------------------
# Canonical JSON & float-free v2 weights_sha256 (FORMAT.md §1.2)
# ---------------------------------------------------------------------------

def _enc_str(s: str) -> str:
    out = ['"']
    for ch in s:
        o = ord(ch)
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif o in (0x08, 0x09, 0x0A, 0x0C, 0x0D):
            out.append({0x08: "\\b", 0x09: "\\t", 0x0A: "\\n", 0x0C: "\\f", 0x0D: "\\r"}[o])
        elif 0x20 <= o <= 0x7E:
            out.append(ch)
        elif o > 0xFFFF:
            o -= 0x10000
            out.append("\\u%04x\\u%04x" % (0xD800 | (o >> 10), 0xDC00 | (o & 0x3FF)))
        else:
            out.append("\\u%04x" % o)
    out.append('"')
    return "".join(out)


def _enc_real(x: float) -> str:
    if math.isnan(x) or math.isinf(x):
        raise Fitq2FormatError(f"Non-finite JSON float: {x!r}")
    if x == 0.0:
        return "-0.0" if math.copysign(1.0, x) < 0 else "0.0"
    sign = "-" if x < 0 else ""
    _, digits, exp = Decimal(repr(abs(x))).as_tuple()
    ds = "".join(map(str, digits)).rstrip("0") or "0"
    xe = exp + len(digits)
    n = len(ds)
    if -4 < xe <= 16:
        if xe <= 0:
            body = "0." + "0" * (-xe) + ds
        elif xe >= n:
            body = ds + "0" * (xe - n) + ".0"
        else:
            body = ds[:xe] + "." + ds[xe:]
    else:
        e = xe - 1
        body = ds[0] + ("." + ds[1:] if n > 1 else "") + f"e{'-' if e < 0 else '+'}{abs(e):02d}"
    return sign + body


def canon_json(v: Any) -> str:
    if v is None:
        return "null"
    if v is True:
        return "true"
    if v is False:
        return "false"
    if type(v) is int:
        return str(v)
    if type(v) is float:
        return _enc_real(v)
    if type(v) is str:
        return _enc_str(v)
    if type(v) is list:
        return "[" + ",".join(canon_json(x) for x in v) + "]"
    if type(v) is dict:
        return "{" + ",".join(_enc_str(k) + ":" + canon_json(v[k]) for k in sorted(v)) + "}"
    raise Fitq2FormatError(f"Unsupported canonical JSON value type: {type(v)}")


def logical_weights_sha256_v2(tensor_sha256: Dict[str, str], tensors: Dict[str, Dict[str, Any]]) -> str:
    """Compute layout-invariant, float-free FITQ 2.0 weights_sha256 (FORMAT.md §1.2)."""
    logical: Dict[str, Dict[str, Any]] = {}
    for name, rec in tensors.items():
        ent: Dict[str, Any] = {}
        for k, v in rec.items():
            if k in ("parts", "shard"):
                continue
            if k == "unit" and type(v) in (int, float):
                fv = float(v)
                if not math.isfinite(fv):
                    raise Fitq2FormatError(f"Non-finite unit for {name!r}: {v!r}")
                ent[k] = struct.pack(">f", fv).hex()
            else:
                ent[k] = v
        logical[name] = ent
    payload = canon_json({"tensor_sha256": tensor_sha256, "tensors": logical}).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


# ---------------------------------------------------------------------------
# Codec helpers: decode, layout transpose, Hadamard FWHT, A8 quantization
# ---------------------------------------------------------------------------

def _get_code(code: str | Fitq2CodeType) -> Fitq2CodeType:
    if isinstance(code, Fitq2CodeType):
        return code
    if code in FITQ1_LEGACY_CODES:
        raise Fitq2FormatError(f"Legacy FITQ 1.0 code {code!r} is illegal in FITQ 2.0 (use fq0p5..fq6)")
    if code not in FITQ2_CODES:
        raise Fitq2FormatError(f"Unknown FITQ 2.0 code {code!r}")
    return FITQ2_CODES[code]


def ring_word_counts(n_steps: int, ct: Fitq2CodeType) -> Tuple[int, int]:
    wc = (n_steps * ct.kS_c + 31) // 32
    if ct.f_bits == 0:
        return wc, 0
    if ct.f_bits == 1:
        return wc, (n_steps + 7) // 8
    if ct.f_bits == 2:
        return wc, n_steps // 4
    if ct.f_bits == 3:
        return wc, (3 * n_steps + 7) // 8
    if ct.f_bits == 4:
        return wc, n_steps // 2
    raise Fitq2FormatError(f"Unsupported f_bits={ct.f_bits}")


def row_words(d: int, ct: str | Fitq2CodeType) -> int:
    c = _get_code(ct)
    nfull, rem = divmod(int(d), 256)
    if rem == 0:
        return nfull * c.W
    wc, wf = ring_word_counts(rem // c.V, c)
    return nfull * c.W + wc + wf


def check_ring_pad_bits(words: np.ndarray, nvals: int, ct: str | Fitq2CodeType) -> bool:
    c = _get_code(ct)
    if nvals <= 0 or nvals > 256 or (nvals & 31):
        return False
    if c.V == 16 and (nvals % 64):
        return False
    arr = np.ascontiguousarray(words, dtype=U32)
    ns = nvals // c.V
    if ns * c.kS_c < c.L or (ns % 4):
        return False
    wc, wf = ring_word_counts(ns, c)
    if arr.shape[-1] != wc + wf:
        return False
    cpad = 32 * wc - ns * c.kS_c
    if cpad and np.any(arr[..., wc - 1] & U32((1 << cpad) - 1)):
        return False
    if c.f_bits == 1 and (ns % 8) == 4:
        if np.any(arr[..., wc + wf - 1] & U32(0xF0F0F0F0)):
            return False
    elif c.f_bits == 3 and (ns % 8) == 4:
        if np.any((arr[..., wc + wf - 2] | arr[..., wc + wf - 1]) & U32(0xC0C0C0C0)):
            return False
    return True


def _extract_windows(words: np.ndarray, ns: int, kS_c: int, L: int) -> np.ndarray:
    n, nw = words.shape
    B = ns * kS_c
    t = np.arange(ns, dtype=np.int64)
    if B == 32 * nw:
        s0 = ((t + 1) * kS_c - L) % B
        j, off = s0 // 32, s0 % 32
        w64 = words.astype(U64)
        wext = np.concatenate([w64, w64[:, :1]], axis=1)
        comb = (wext[:, j] << U64(32)) | wext[:, j + 1]
        mask = U64(0xFFFFFFFF if L == 32 else ((1 << L) - 1))
        return ((comb >> (64 - off - L).astype(U64)) & mask).astype(U32)
    bits = np.unpackbits(words.astype(">u4").view(np.uint8).reshape(n, 4 * nw), axis=1)[:, :B]
    pos = ((t[:, None] + 1) * kS_c - L + np.arange(L)[None, :]) % B
    weights = U64(1) << np.arange(L - 1, -1, -1, dtype=U64)
    return (bits[:, pos].astype(U64) * weights).sum(axis=-1, dtype=U64).astype(U32)


def _extract_fine_words(wf: np.ndarray, ns: int, f_bits: int) -> np.ndarray:
    t = np.arange(ns, dtype=np.int64)
    if f_bits == 1:
        return (wf[:, t >> 3] >> U32(t & 7)) & U32(0x01010101)
    if f_bits == 2:
        return (wf[:, t >> 2] >> U32(2 * (t & 3))) & U32(0x03030303)
    if f_bits == 4:
        return (wf[:, t >> 1] >> U32(4 * (t & 1))) & U32(0x0F0F0F0F)
    if f_bits == 3:
        out = np.empty((wf.shape[0], ns), dtype=U32)
        for ti in range(ns):
            g, s = ti >> 3, ti & 7
            if s == 0:
                out[:, ti] = wf[:, 3 * g] & U32(0x07070707)
            elif s == 1:
                out[:, ti] = (wf[:, 3 * g] >> U32(3)) & U32(0x07070707)
            elif s == 2:
                out[:, ti] = wf[:, 3 * g + 1] & U32(0x07070707)
            elif s == 3:
                out[:, ti] = (wf[:, 3 * g + 1] >> U32(3)) & U32(0x07070707)
            elif s == 4:
                out[:, ti] = wf[:, 3 * g + 2] & U32(0x07070707)
            elif s == 5:
                out[:, ti] = (wf[:, 3 * g + 2] >> U32(3)) & U32(0x07070707)
            elif s == 6:
                out[:, ti] = ((wf[:, 3 * g] >> U32(6)) & U32(0x03030303)) | ((wf[:, 3 * g + 1] >> U32(4)) & U32(0x04040404))
            else:
                out[:, ti] = ((wf[:, 3 * g + 1] >> U32(7)) & U32(0x01010101)) | ((wf[:, 3 * g + 2] >> U32(5)) & U32(0x06060606))
        return out
    raise Fitq2FormatError(f"Unsupported f_bits={f_bits}")


def decode_rings(words: np.ndarray, nvals: int, ct: str | Fitq2CodeType) -> np.ndarray:
    c = _get_code(ct)
    arr = np.ascontiguousarray(words, dtype=U32)
    if arr.ndim == 1:
        arr = arr[None, :]
    n, nw = arr.shape
    ns = nvals // c.V
    wc, wf = ring_word_counts(ns, c)
    if nw != wc + wf:
        raise Fitq2FormatError(f"{c.name}: ring of {nvals} values expects {wc + wf} words, got {nw}")
    t = np.arange(ns, dtype=np.int64)
    state = _extract_windows(arr[:, :wc], ns, c.kS_c, c.L)
    f = _extract_fine_words(arr[:, wc:], ns, c.f_bits) if c.is_split else None
    q = np.empty((n, ns, c.V), dtype=np.uint8)
    with np.errstate(over="ignore"):
        A = state * _FITQ2_K0[t & 3]
        B_ = state * _FITQ2_K1[t & 3]
        nq = c.V // 4
        for qi in range(nq):
            if c.family == "V16_LIN":
                cw = (A >> U32(2 * qi)) & U32(0x03030303)
            elif c.family == "V16_TERN":
                S = A - ((A >> U32(1)) & U32(0x55555555))
                cw = (S >> U32(2 * qi)) & U32(0x03030303)
            elif c.family == "U4_V8":
                cw = (A & U32(0x0F0F0F0F)) if qi == 0 else ((A >> U32(4)) & U32(0x0F0F0F0F))
            elif c.family == "Q2":
                X = A if qi == 0 else B_
                cw = X - U32(15) * ((X >> U32(4)) & U32(0x0F0F0F0F))
            elif c.family == "Q3":
                cw = (A - U32(15) * ((A >> U32(4)) & U32(0x0F0F0F0F))) + (B_ & U32(0x0F0F0F0F))
            elif c.family == "Q4":
                cw = (
                    (A - U32(15) * ((A >> U32(4)) & U32(0x0F0F0F0F)))
                    + (B_ - U32(15) * ((B_ >> U32(4)) & U32(0x0F0F0F0F)))
                )
            else:
                raise Fitq2FormatError(f"Unsupported code family {c.family!r}")
            for e in range(4):
                v = 4 * qi + e
                cv = (cw >> U32(8 * e)) & U32(255)
                if c.is_split:
                    fv = (f >> U32(8 * e)) & U32(255)
                    q[:, :, v] = (U32(c.sc) * cv + U32(c.delta) * fv).astype(np.uint8)
                else:
                    q[:, :, v] = cv.astype(np.uint8)
    return q.reshape(n, ns * c.V)


def decode_tiles(streams_in_major: np.ndarray, ct: str | Fitq2CodeType, rows: int, cols: int) -> np.ndarray:
    """Decode input-major [K/16, N/16, W] streams into dense uint8 matrix [N, K]."""
    c = _get_code(ct)
    n_tj, n_ti = cols // 16, rows // 16
    st = np.ascontiguousarray(streams_in_major, dtype=U32).reshape(n_tj, n_ti, c.W)
    st_rm = np.ascontiguousarray(st.transpose(1, 0, 2)).reshape(n_ti * n_tj, c.W)
    q_tiles = decode_rings(st_rm, 256, c)
    return tiles_to_matrix(q_tiles, rows, cols)


def packed_rows_q(w: np.ndarray, d: int, ct: str | Fitq2CodeType) -> np.ndarray:
    c = _get_code(ct)
    arr = np.ascontiguousarray(w, dtype=U32)
    rows = arr.shape[0]
    nfull, rem = divmod(int(d), 256)
    pieces = []
    if nfull:
        pieces.append(decode_rings(arr[:, : c.W * nfull].reshape(-1, c.W), 256, c).reshape(rows, 256 * nfull))
    if rem:
        pieces.append(decode_rings(arr[:, c.W * nfull :], rem, c))
    return np.concatenate(pieces, axis=1) if len(pieces) > 1 else pieces[0]


def q_to_weight(q: np.ndarray, ct: str | Fitq2CodeType, unit: float, s_row: np.ndarray) -> np.ndarray:
    c = _get_code(ct)
    v = (q.astype(F32) - F32(c.centre)) * F32(unit)
    return v * s_row.astype(F32)[:, None]


def tiles_to_matrix(q_tiles_row_major: np.ndarray, rows: int, cols: int) -> np.ndarray:
    return q_tiles_row_major.reshape(rows // 16, cols // 16, 16, 16).transpose(0, 2, 1, 3).reshape(rows, cols)


def matrix_to_input_major(w_streams_row_major: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """[N/16, K/16, W] -> [K/16, N/16, W]."""
    return np.ascontiguousarray(w_streams_row_major.reshape(rows // 16, cols // 16, -1).transpose(1, 0, 2))


def input_major_to_row_major(w_streams_in_major: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """[K/16, N/16, W] -> [N/16, K/16, W]."""
    return np.ascontiguousarray(w_streams_in_major.reshape(cols // 16, rows // 16, -1).transpose(1, 0, 2))


def pack_sign_bits(neg: np.ndarray) -> np.ndarray:
    b = np.asarray(neg, dtype=np.uint8).reshape(-1)
    n = b.size
    nw = (n + 31) // 32
    padded = np.zeros(nw * 32, dtype=np.uint8)
    padded[:n] = b & 1
    words = np.zeros(nw, dtype=U32)
    bits = padded.reshape(nw, 32).astype(U32)
    for k in range(32):
        words |= bits[:, k] << U32(k)
    return words


def unpack_sign_bits(raw: np.ndarray, n: int) -> np.ndarray:
    w = np.ascontiguousarray(raw).view("<u4").reshape(-1)
    i = np.arange(n, dtype=np.int64)
    return ((w[i // 32] >> (i % 32).astype(U32)) & U32(1)).astype(np.uint8)


def fwht_blocks_f64(x: np.ndarray, block: int) -> np.ndarray:
    """Normalized Sylvester Walsh-Hadamard transform along the last axis in FP64."""
    arr = np.asarray(x, dtype=F64)
    if block <= 1:
        return arr.copy()
    m, n = arr.shape
    y = arr.reshape(m, n // block, block).copy()
    h = 1
    while h < block:
        y = y.reshape(m, n // block, block // (2 * h), 2, h)
        a, c = y[:, :, :, 0, :], y[:, :, :, 1, :]
        y = np.stack((a + c, a - c), axis=3)
        h *= 2
    return y.reshape(m, n) / math.sqrt(float(block))


def rotate_matrix(w: np.ndarray, sig_in: Optional[np.ndarray], b_in: int, sig_out: Optional[np.ndarray], b_out: int) -> np.ndarray:
    """W_tilde = H_out diag(s_out) W diag(s_in) H_in in FP64, rounded once to FP32."""
    x = np.asarray(w, dtype=F64).copy()
    if b_in > 1:
        assert sig_in is not None
        x *= np.where(sig_in, -1.0, 1.0)[None, :]
        x = fwht_blocks_f64(x, b_in)
    if b_out > 1:
        assert sig_out is not None
        x *= np.where(sig_out, -1.0, 1.0)[:, None]
        x = np.ascontiguousarray(fwht_blocks_f64(np.ascontiguousarray(x.T), b_out).T)
    return x.astype(F32)


def unrotate_matrix(w_tilde: np.ndarray, sig_in: Optional[np.ndarray], b_in: int, sig_out: Optional[np.ndarray], b_out: int) -> np.ndarray:
    """W = diag(s_out) H_out W_tilde H_in diag(s_in) in FP64, rounded once to FP32."""
    x = np.asarray(w_tilde, dtype=F64)
    if b_in > 1:
        assert sig_in is not None
        x = fwht_blocks_f64(x, b_in)
        x *= np.where(sig_in, -1.0, 1.0)[None, :]
    if b_out > 1:
        assert sig_out is not None
        x = np.ascontiguousarray(fwht_blocks_f64(np.ascontiguousarray(x.T), b_out).T)
        x *= np.where(sig_out, -1.0, 1.0)[:, None]
    return x.astype(F32)


def effective_a8_block(K: int, a8_block_size: Optional[int] = 128) -> int:
    if a8_block_size is None or a8_block_size <= 0:
        return K
    lowbit = K & -K
    return min(int(a8_block_size), lowbit)


def quantize_a8_blocks(
    x: np.ndarray,
    block_size: Optional[int] = 128,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normative dynamic block-128 INT8 activation quantization (FORMAT.md §4).

    Returns (a_i8 [M, K], scale_f32 [M, n_blocks], block_sum_i32 [M, n_blocks]).
    """
    arr = np.asarray(x, dtype=F32)
    squeeze = arr.ndim == 1
    if squeeze:
        arr = arr[None, :]
    M, K = arr.shape
    b_a8 = effective_a8_block(K, block_size)
    n_blk = K // b_a8
    xb = arr.reshape(M, n_blk, b_a8)
    amax = np.maximum(np.max(np.abs(xb), axis=-1).astype(F32), F32(1e-8))
    s_inv = (F32(127.0) / amax).astype(F32)
    scale = (amax / F32(127.0)).astype(F32)
    # Exact FP32 ties-to-even (np.rint uses IEEE round-to-nearest-even).
    q = np.clip(np.rint((xb * s_inv[..., None]).astype(F32)), F32(-127.0), F32(127.0)).astype(np.int8)
    bsum = q.astype(np.int32).sum(axis=-1).astype(np.int32)
    q_out = q.reshape(M, K)
    if squeeze:
        return q_out[0], scale[0], bsum[0]
    return q_out, scale, bsum


def fitq2_forward_a8(
    q_u8: np.ndarray,
    ct: str | Fitq2CodeType,
    unit: float,
    s_row: np.ndarray,
    x_f32: np.ndarray,
    *,
    sig_in: Optional[np.ndarray] = None,
    rot_in: int = 1,
    sig_out: Optional[np.ndarray] = None,
    rot_out: int = 1,
    a8_block_size: Optional[int] = 128,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reference block-128 A8 forward pass.

    Returns (y_a8 [M, N], y_rot_a8 [M, N], dot_u8 [M, N, n_blocks]).
    """
    c = _get_code(ct)
    X = np.asarray(x_f32, dtype=F32)
    if X.ndim == 1:
        X = X[None, :]
    M, K = X.shape
    N = q_u8.shape[0]
    if rot_in > 1:
        assert sig_in is not None
        s_in_f64 = np.where(sig_in, -1.0, 1.0)
        x_rot = fwht_blocks_f64(X.astype(F64) * s_in_f64[None, :], rot_in).astype(F32)
    else:
        x_rot = X
    b_a8 = effective_a8_block(K, a8_block_size)
    n_blk = K // b_a8
    x_q, x_scale, x_bsum = quantize_a8_blocks(x_rot, block_size=a8_block_size)
    x_q_blk = x_q.reshape(M, n_blk, b_a8).astype(np.int32)
    q_blk = q_u8.reshape(N, n_blk, b_a8).astype(np.int32)
    dot_u8 = np.einsum("mbk,nbk->mnb", x_q_blk, q_blk, optimize=True).astype(np.int32)
    weighted_acc = (dot_u8.astype(F64) * x_scale[:, None, :].astype(F64)).sum(axis=-1)
    weighted_sum_a = (x_bsum.astype(F64) * x_scale.astype(F64)).sum(axis=-1)
    y_rot = (
        s_row[None, :].astype(F64)
        * float(unit)
        * (weighted_acc - float(c.centre) * weighted_sum_a[:, None])
    ).astype(F32)
    if rot_out > 1:
        assert sig_out is not None
        s_out_f64 = np.where(sig_out, -1.0, 1.0)
        y_a8 = (fwht_blocks_f64(y_rot.astype(F64), rot_out) * s_out_f64[None, :]).astype(F32)
    else:
        y_a8 = y_rot
    return y_a8, y_rot, dot_u8


def fitq2_forward_fp32(w_orig_f32: np.ndarray, x_f32: np.ndarray) -> np.ndarray:
    X = np.asarray(x_f32, dtype=F64)
    if X.ndim == 1:
        X = X[None, :]
    return np.einsum("mk,nk->mn", X, np.asarray(w_orig_f32, dtype=F64), optimize=False).astype(F32)


def load_fitq2_native(so_path: Optional[str | Path] = None) -> Optional[ctypes.CDLL]:
    """Optional ctypes loader for compiled xeno_fitq_dll shared library."""
    candidates: List[Path] = []
    if so_path is not None:
        candidates.append(Path(so_path))
    here = Path(__file__).resolve().parent
    for name in ("libxeno_fitq.so", "xeno_fitq.dll", "libxeno_fitq.dylib"):
        candidates.append(here / name)
        candidates.append(here.parents[1] / "benchmarks" / name)
    for p in candidates:
        if p.is_file():
            try:
                lib = ctypes.CDLL(str(p))
                if hasattr(lib, "xeno_fitq2_decode_tiles_avx2"):
                    return lib
            except OSError:
                continue
    return None


# ---------------------------------------------------------------------------
# Record dataclasses for the 6 normative FITQ 2.0 storage kinds
# ---------------------------------------------------------------------------

@dataclass
class PackedRecord:
    name: str
    layer: int
    shape: Tuple[int, int]  # (N, K)
    code: str
    streams_in_major: np.ndarray  # U32 [K/16, N/16, W]
    s_row: np.ndarray  # F32 [N]
    role: str = "attn"
    effort: str = "1x"
    unit: Optional[float] = None
    rot_in: int = 1
    rot_out: int = 1
    sign_in: Optional[str] = None
    out_signs: Optional[np.ndarray] = None  # U32 [ceil(N/32)]


@dataclass
class Plain8Record:
    name: str
    layer: int
    shape: Tuple[int, int]  # (N, K)
    u8: np.ndarray  # U8 [N, K]
    s_row: np.ndarray  # F32 [N]
    role: str = "attn"
    rot_in: int = 1
    rot_out: int = 1
    sign_in: Optional[str] = None
    out_signs: Optional[np.ndarray] = None


@dataclass
class Int8RowRecord:
    name: str
    layer: int
    shape: Tuple[int, int]  # (R, d)
    u8: np.ndarray  # U8 [R, d]
    scale: np.ndarray  # F16 [R]
    role: str = "embed"


@dataclass
class PackedRowRecord:
    name: str
    layer: int
    shape: Tuple[int, int]  # (R, d)
    code: str
    streams: np.ndarray  # U32 [R, row_words]
    scale: np.ndarray  # F16 [R]
    role: str = "embed"
    effort: str = "1x"
    unit: Optional[float] = None


@dataclass
class ExactRecord:
    name: str
    layer: int
    dtype: str
    data: np.ndarray
    role: str = "norm"


@dataclass
class SignRecord:
    name: str
    layer: int
    n: int
    block: int
    bits: np.ndarray  # U32 [ceil(n/32)]
    role: str = "signs"


# ---------------------------------------------------------------------------
# Safetensors binary framing helpers (zero external dependency)
# ---------------------------------------------------------------------------

def _is_pad_st_name(name: str) -> bool:
    return name == SHARD_PAD_TENSOR or name.startswith(PAD_TENSOR_PREFIX)


def _needs_align_256(st_name: str, nbytes: int, force_align: bool = False) -> bool:
    return force_align or nbytes >= ALIGN_V2 or st_name.endswith(_ALIGNED_PART_SUFFIXES)


def _index_name_for_shards(shards: Sequence[Dict[str, Any]]) -> str:
    fn = str(shards[0]["file"])
    m = re.match(r"^(.+?)-\d{5}-of-\d{5}\.safetensors$", fn)
    if m:
        return f"{m.group(1)}{SAFETENSORS_EXT}.index.json"
    if fn.endswith(SAFETENSORS_EXT):
        return f"{fn[:-len(SAFETENSORS_EXT)]}{SAFETENSORS_EXT}.index.json"
    return SAFETENSORS_INDEX_NAME


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def _pairs_no_dup(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    d: Dict[str, Any] = {}
    for k, v in pairs:
        if k in d:
            raise Fitq2FormatError(f"Duplicate JSON key: {k!r}")
        d[k] = v
    return d


def _bad_constant(name: str) -> Any:
    raise Fitq2FormatError(f"Non-standard JSON constant: {name!r}")


def _ws(s: str, i: int) -> int:
    while i < len(s) and s[i] in " \t\n\r":
        i += 1
    return i


def _object_spans(s: str, i: int) -> Dict[str, Tuple[int, int]]:
    if s[i] != "{":
        raise Fitq2FormatError("Expected JSON object")
    out: Dict[str, Tuple[int, int]] = {}
    i = _ws(s, i + 1)
    if s[i] == "}":
        return out
    while True:
        key, i = _DEC.raw_decode(s, i)
        i = _ws(s, i)
        if s[i] != ":":
            raise Fitq2FormatError("Expected ':'")
        a = _ws(s, i + 1)
        _, b = _DEC.raw_decode(s, a)
        out[key] = (a, b)
        i = _ws(s, b)
        if s[i] == "}":
            return out
        if s[i] != ",":
            raise Fitq2FormatError("Expected ',' or '}'")
        i = _ws(s, i + 1)


def _is_int(x: Any) -> bool:
    return type(x) is int


def _is_pow2(x: Any) -> bool:
    return _is_int(x) and x >= 1 and (x & (x - 1)) == 0


def _v2_st_part_spec(name: str, rec: Dict[str, Any], pn: str) -> Tuple[str, str, List[int], int]:
    kind, shape = rec["kind"], rec["shape"]
    if kind == "exact" and pn == "data":
        dt = rec["dtype"]
        return name, dt, list(shape), math.prod(shape) * DTYPES[dt][0]
    if kind == "signs" and pn == "bits":
        nw = (rec["n"] + 31) // 32
        return f"{name}.signs", "U32", [nw], 4 * nw
    if kind == "packed":
        N, K = shape
        if pn == "streams":
            ct = _get_code(rec["code"])
            return f"{name}.streams", "U32", [K // 16, N // 16, ct.W], (K // 16) * (N // 16) * ct.W * 4
        if pn == "s_row":
            return f"{name}.s_row", "F32", [N], 4 * N
        if pn == "out_signs":
            nw = (N + 31) // 32
            return f"{name}.out_signs", "U32", [nw], 4 * nw
    if kind == "plain8":
        N, K = shape
        if pn == "u8":
            return f"{name}.q", "U8", [N, K], N * K
        if pn == "s_row":
            return f"{name}.s_row", "F32", [N], 4 * N
        if pn == "out_signs":
            nw = (N + 31) // 32
            return f"{name}.out_signs", "U32", [nw], 4 * nw
    if kind == "int8row":
        R, d = shape
        if pn == "u8":
            return f"{name}.q", "U8", [R, d], R * d
        if pn == "scale":
            return f"{name}.scales", "F16", [R], 2 * R
    if kind == "packedrow":
        R, d = shape
        if pn == "streams":
            ct = _get_code(rec["code"])
            rw = row_words(d, ct)
            return f"{name}.streams", "U32", [R, rw], 4 * R * rw
        if pn == "scale":
            return f"{name}.scales", "F16", [R], 2 * R
    raise Fitq2FormatError(f"tensors[{name!r}].parts[{pn!r}]: unknown v2 part for kind {kind!r}")


def _part_sizes_v2(rec: Dict[str, Any]) -> Dict[str, int]:
    kind, shape = rec["kind"], rec["shape"]
    if kind in ("packed", "plain8"):
        N, K = shape
        p = {"s_row": 4 * N}
        if kind == "packed":
            p["streams"] = (N // 16) * (K // 16) * _get_code(rec["code"]).W * 4
        else:
            p["u8"] = N * K
        if rec["rot_out"] > 1:
            p["out_signs"] = 4 * ((N + 31) // 32)
        return p
    if kind == "int8row":
        return {"scale": 2 * shape[0], "u8": shape[0] * shape[1]}
    if kind == "packedrow":
        return {"scale": 2 * shape[0], "streams": 4 * shape[0] * row_words(shape[1], rec["code"])}
    if kind == "exact":
        return {"data": math.prod(shape) * DTYPES[rec["dtype"]][0]}
    return {"bits": 4 * ((rec["n"] + 31) // 32)}


# ---------------------------------------------------------------------------
# Normative FITQ 2.0 Container Reader & Verifier
# ---------------------------------------------------------------------------

class Fitq2Reader:
    """Open and strictly verify a FITQ 2.0 sharded safetensors checkpoint."""

    def __init__(self, path: str | Path, *, verify_hashes: bool = True) -> None:
        p = Path(path)
        if p.is_dir():
            self.folder = p
            man = p / MANIFEST_NAME
            v1_files = sorted(f.name for f in p.iterdir() if f.is_file() and f.name.endswith(FILE_EXTENSION_V1))
            if man.is_file() and v1_files:
                raise Fitq2FormatError(f"Ambiguous FITQ folder: contains both {MANIFEST_NAME} and legacy {v1_files}")
            if v1_files and not man.is_file():
                raise Fitq2FormatError(f"Legacy FITQ 1.0 file(s) {v1_files} are not supported by Fitq2Reader")
            if not man.is_file():
                raise Fitq2FormatError(f"Missing {MANIFEST_NAME} in {p}")
            self.manifest_path = man
        else:
            self.manifest_path = p
            self.folder = p.parent

        self.raw_manifest = self.manifest_path.read_bytes()
        try:
            doc = json.loads(
                self.raw_manifest.decode("utf-8"),
                object_pairs_hook=_pairs_no_dup,
                parse_constant=_bad_constant,
            )
        except (UnicodeDecodeError, ValueError) as exc:
            raise Fitq2FormatError(f"Invalid manifest JSON: {exc}") from exc
        if type(doc) is not dict:
            raise Fitq2FormatError("Manifest root must be a JSON object")

        if doc.get("format") != FORMAT_MAGIC:
            raise Fitq2FormatError(f"format: expected {FORMAT_MAGIC!r}, got {doc.get('format')!r}")
        if doc.get("version") != FORMAT_VERSION_20:
            raise Fitq2FormatError(f"version: expected {FORMAT_VERSION_20}, got {doc.get('version')!r}")
        if "meta" not in doc or "tensors" not in doc:
            raise Fitq2FormatError("Manifest missing required 'meta' or 'tensors' key")
        self.meta: Dict[str, Any] = doc["meta"]
        self.tensors: Dict[str, Dict[str, Any]] = doc["tensors"]
        if type(self.meta) is not dict or type(self.tensors) is not dict:
            raise Fitq2FormatError("Manifest 'meta' and 'tensors' must be JSON objects")
        self.version = FORMAT_VERSION_20
        self.tile_order = self.meta.get("tile_order", TILE_ORDER_V2)
        if self.tile_order != TILE_ORDER_V2:
            raise Fitq2FormatError(f"meta.tile_order: expected {TILE_ORDER_V2!r}, got {self.tile_order!r}")
        for forbidden in ("sizes", "stats"):
            if forbidden in self.meta:
                raise Fitq2FormatError(f"meta.{forbidden}: forbidden in FITQ 2.0 manifest")

        a8_bs = self.meta.get("a8_block_size", 128)
        if a8_bs is not None and (not _is_pow2(a8_bs) or a8_bs < 16):
            raise Fitq2FormatError(f"meta.a8_block_size: invalid value {a8_bs!r}")
        self.a8_block_size: Optional[int] = a8_bs

        self.shards: List[Dict[str, Any]] = self.meta.get("shards")
        if type(self.shards) is not list or not self.shards:
            raise Fitq2FormatError("meta.shards must be a non-empty list")

        self._shard_files: List[Any] = []
        self._shard_mmaps: List[mmap.mmap] = []
        self._shard_headers: List[Dict[str, Any]] = []
        self._shard_data_offsets: List[int] = []
        self._shard_pad_spans: List[List[Tuple[int, int, str]]] = []
        self._part_locs: Dict[str, Dict[str, Tuple[int, int]]] = {}
        self.weights_sha256: str = ""

        try:
            self._open_shards()
            self._validate_records()
            self._validate_layout()
            self._validate_integrity(verify_hashes)
            self._validate_values()
            self._validate_drafter()
        except Exception:
            self.close()
            raise

    def __enter__(self) -> "Fitq2Reader":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def close(self) -> None:
        for mm in self._shard_mmaps:
            try:
                mm.close()
            except Exception:
                pass
        for fh in self._shard_files:
            try:
                fh.close()
            except Exception:
                pass
        self._shard_mmaps.clear()
        self._shard_files.clear()

    def _open_shards(self) -> None:
        for si, sm in enumerate(self.shards):
            if type(sm) is not dict:
                raise Fitq2FormatError(f"meta.shards[{si}] must be an object")
            fn = sm.get("file")
            if type(fn) is not str or not fn.endswith(SAFETENSORS_EXT) or "/" in fn or "\\" in fn:
                raise Fitq2FormatError(f"meta.shards[{si}].file invalid: {fn!r}")
            sp = self.folder / fn
            if not sp.is_file():
                raise Fitq2FormatError(f"Missing shard file {fn!r}")
            sz = sp.stat().st_size
            if sm.get("bytes") != sz:
                raise Fitq2FormatError(f"Shard {fn!r} size {sz} != manifest {sm.get('bytes')}")
            if sz < 8 or (sz % SHARD_ALIGN_V2) != 0:
                raise Fitq2FormatError(f"Shard {fn!r} size {sz} is not a multiple of {SHARD_ALIGN_V2}")

            fh = open(sp, "rb")
            self._shard_files.append(fh)
            mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
            self._shard_mmaps.append(mm)

            (hlen,) = struct.unpack_from("<Q", mm, 0)
            if hlen == 0 or 8 + hlen > sz:
                raise Fitq2FormatError(f"Shard {fn!r} invalid safetensors header length {hlen}")
            doff = 8 + hlen
            if (doff % ALIGN_V2) != 0 or sm.get("data_offset") != doff:
                raise Fitq2FormatError(f"Shard {fn!r} data_offset {doff} not {ALIGN_V2}-aligned or mismatched")
            try:
                st_hdr = json.loads(
                    mm[8:doff].decode("utf-8"),
                    object_pairs_hook=_pairs_no_dup,
                    parse_constant=_bad_constant,
                )
            except (UnicodeDecodeError, ValueError) as exc:
                raise Fitq2FormatError(f"Shard {fn!r} invalid safetensors header JSON: {exc}") from exc
            smeta = st_hdr.get("__metadata__")
            if type(smeta) is not dict or smeta.get("format") != "fitq" or smeta.get("tile_order") != TILE_ORDER_V2:
                raise Fitq2FormatError(f"Shard {fn!r} missing FITQ 2.0 __metadata__")

            data_len = sz - doff
            spans: List[Tuple[int, int, str]] = []
            pads: List[Tuple[int, int, str]] = []
            for k, v in st_hdr.items():
                if k == "__metadata__":
                    continue
                if type(v) is not dict:
                    raise Fitq2FormatError(f"Shard {fn!r} entry {k!r} not an object")
                dt, sh, offs = v.get("dtype"), v.get("shape"), v.get("data_offsets")
                if dt not in DTYPES:
                    raise Fitq2FormatError(f"Shard {fn!r} entry {k!r} invalid dtype {dt!r}")
                if type(sh) is not list or not all(_is_int(x) and x >= 0 for x in sh):
                    raise Fitq2FormatError(f"Shard {fn!r} entry {k!r} invalid shape {sh!r}")
                if (
                    type(offs) is not list
                    or len(offs) != 2
                    or not (_is_int(offs[0]) and _is_int(offs[1]))
                    or not (0 <= offs[0] <= offs[1] <= data_len)
                ):
                    raise Fitq2FormatError(f"Shard {fn!r} entry {k!r} invalid data_offsets {offs!r}")
                nb = offs[1] - offs[0]
                if nb != math.prod(sh) * DTYPES[dt][0]:
                    raise Fitq2FormatError(f"Shard {fn!r} entry {k!r} span {nb} != shape*itemsize")
                if _is_pad_st_name(k):
                    if dt != "U8" or len(sh) != 1:
                        raise Fitq2FormatError(f"Shard {fn!r} pad tensor {k!r} must be 1D U8")
                    pads.append((doff + offs[0], doff + offs[1], k))
                elif (nb >= ALIGN_V2 or k.endswith(_ALIGNED_PART_SUFFIXES)) and (offs[0] % ALIGN_V2) != 0:
                    raise Fitq2FormatError(f"Shard {fn!r} tensor {k!r} offset {offs[0]} not {ALIGN_V2}-aligned")
                spans.append((offs[0], offs[1], k))
            spans.sort()
            pos = 0
            for s0, s1, k in spans:
                if s0 != pos:
                    raise Fitq2FormatError(f"Shard {fn!r} tensor {k!r} offset {s0} != contiguous {pos}")
                pos = s1
            if pos != data_len:
                raise Fitq2FormatError(f"Shard {fn!r} tensors end at {pos} != data_len {data_len}")

            self._shard_headers.append(st_hdr)
            self._shard_data_offsets.append(doff)
            self._shard_pad_spans.append(pads)

    def _validate_records(self) -> None:
        n_shards = len(self.shards)
        for name, rec in sorted(self.tensors.items()):
            f = f"tensors[{name!r}]"
            if type(rec) is not dict:
                raise Fitq2FormatError(f"{f} must be an object")
            for fk in _FORBIDDEN_COMPACT_KEYS:
                if fk in rec:
                    raise Fitq2FormatError(f"{f}.{fk}: redundant key must be omitted in FITQ 2.0")
            kind = rec.get("kind")
            if kind in RETIRED_KINDS_V2:
                raise Fitq2FormatError(f"{f}.kind: retired kind {kind!r} is refused in FITQ 2.0")
            if kind not in _KIND_EXTRA_KEYS_V2:
                raise Fitq2FormatError(f"{f}.kind: unknown kind {kind!r}")
            want = _COMMON_KEYS | {"shard"} | _KIND_EXTRA_KEYS_V2[kind]
            if set(rec.keys()) != want:
                missing = sorted(want - set(rec.keys()))
                extra = sorted(set(rec.keys()) - want)
                raise Fitq2FormatError(f"{f}: schema mismatch missing={missing} extra={extra}")
            if not _is_int(rec["shard"]) or not (0 <= rec["shard"] < n_shards):
                raise Fitq2FormatError(f"{f}.shard: out of range {rec['shard']!r}")
            if not _is_int(rec["layer"]) or type(rec["role"]) is not str:
                raise Fitq2FormatError(f"{f}: invalid layer/role")
            shape = rec["shape"]
            if type(shape) is not list or not all(_is_int(x) and x >= 0 for x in shape):
                raise Fitq2FormatError(f"{f}.shape: invalid {shape!r}")
            if kind == "packed":
                if rec["tile_order"] != TILE_ORDER_V2:
                    raise Fitq2FormatError(f"{f}.tile_order: expected {TILE_ORDER_V2!r}")
            if "code" in rec:
                ct = _get_code(rec["code"])
                if type(rec["effort"]) is not str:
                    raise Fitq2FormatError(f"{f}.effort: must be a string")
                u = rec["unit"]
                if type(u) is not float or not (math.isfinite(u) and u > 0.0) or float(F32(u)) != u:
                    raise Fitq2FormatError(f"{f}.unit: must be positive finite exact FP32, got {u!r}")
            if kind in ("packed", "plain8"):
                if len(shape) != 2 or min(shape) < 16 or shape[0] % 16 or shape[1] % 16:
                    raise Fitq2FormatError(f"{f}.shape: invalid matrix shape {shape!r}")
                N, K = shape
                for side, dim in (("rot_in", K), ("rot_out", N)):
                    b = rec[side]
                    if not _is_pow2(b) or (dim % b) != 0:
                        raise Fitq2FormatError(f"{f}.{side}: {b!r} does not divide {dim}")
                si = rec["sign_in"]
                if (si is None) != (rec["rot_in"] == 1):
                    raise Fitq2FormatError(f"{f}.sign_in: {si!r} inconsistent with rot_in={rec['rot_in']}")
                if si is not None:
                    srec = self.tensors.get(si)
                    if type(srec) is not dict or srec.get("kind") != "signs" or srec.get("n") != K or srec.get("block") != rec["rot_in"]:
                        raise Fitq2FormatError(f"{f}.sign_in: invalid reference {si!r}")
            elif kind == "packedrow":
                if len(shape) != 2 or min(shape) < 1 or (shape[1] % 32) != 0:
                    raise Fitq2FormatError(f"{f}.shape: invalid packedrow shape {shape!r}")
                ct = _get_code(rec["code"])
                if ct.V == 16 and (shape[1] % 64) != 0:
                    raise Fitq2FormatError(f"{f}.shape: V=16 code {ct.name} requires d % 64 == 0")
                rem = shape[1] % 256
                if rem:
                    ns = rem // ct.V
                    if ns * ct.kS_c < ct.L or (ns % 4) != 0:
                        raise Fitq2FormatError(f"{f}.shape: invalid tail ring of {rem} values")
            elif kind == "int8row":
                if len(shape) != 2 or min(shape) < 1:
                    raise Fitq2FormatError(f"{f}.shape: invalid int8row shape {shape!r}")
            elif kind == "exact":
                if rec["dtype"] not in DTYPES or math.prod(shape) < 1:
                    raise Fitq2FormatError(f"{f}: invalid exact dtype/shape")
            elif kind == "signs":
                n, b = rec["n"], rec["block"]
                if len(shape) != 1 or not _is_int(n) or n < 1 or shape[0] != n or not _is_pow2(b) or (n % b) != 0:
                    raise Fitq2FormatError(f"{f}: invalid signs n={n}, block={b}, shape={shape}")

            want_parts = _part_sizes_v2(rec)
            if type(rec["parts"]) is not dict or set(rec["parts"].keys()) != set(want_parts):
                raise Fitq2FormatError(f"{f}.parts: expected keys {sorted(want_parts)}")
            for pn in sorted(want_parts):
                wnm, _, _, _ = _v2_st_part_spec(name, rec, pn)
                if rec["parts"][pn] != wnm:
                    raise Fitq2FormatError(f"{f}.parts[{pn!r}]: {rec['parts'][pn]!r} != {wnm!r}")

    def _validate_layout(self) -> None:
        per_shard_keys: List[set[str]] = [set() for _ in self.shards]
        expected_wm: Dict[str, str] = {}
        for name, rec in sorted(self.tensors.items()):
            si = rec["shard"]
            st_hdr = self._shard_headers[si]
            doff = self._shard_data_offsets[si]
            fname = self.shards[si]["file"]
            locs: Dict[str, Tuple[int, int]] = {}
            for pn, st_name in sorted(rec["parts"].items()):
                if st_name not in st_hdr or _is_pad_st_name(st_name):
                    raise Fitq2FormatError(f"{name}.{pn}: missing safetensors entry {st_name!r} in {fname!r}")
                ent = st_hdr[st_name]
                s0, s1 = ent["data_offsets"]
                nb = s1 - s0
                wnm, wdt, wsh, wnb = _v2_st_part_spec(name, rec, pn)
                if st_name != wnm or ent["dtype"] != wdt or ent["shape"] != wsh or nb != wnb:
                    raise Fitq2FormatError(f"{name}.{pn}: descriptor mismatch")
                if st_name in expected_wm:
                    raise Fitq2FormatError(f"Duplicate safetensors tensor name {st_name!r}")
                locs[pn] = (doff + s0, nb)
                per_shard_keys[si].add(st_name)
                expected_wm[st_name] = fname
            self._part_locs[name] = locs
        for si, st_hdr in enumerate(self._shard_headers):
            actual = {k for k in st_hdr if k != "__metadata__" and not _is_pad_st_name(k)}
            if actual != per_shard_keys[si]:
                raise Fitq2FormatError(f"Shard {self.shards[si]['file']!r} has unlisted keys {sorted(actual - per_shard_keys[si])[:3]}")
        idx_path = self.folder / _index_name_for_shards(self.shards)
        if not idx_path.is_file():
            raise Fitq2FormatError(f"Missing index file {idx_path.name!r}")
        idx_doc = json.loads(idx_path.read_text(encoding="utf-8"))
        if type(idx_doc) is not dict or idx_doc.get("weight_map") != expected_wm:
            raise Fitq2FormatError(f"Index {idx_path.name!r} weight_map does not match manifest")

    def _validate_integrity(self, verify_hashes: bool) -> None:
        meta = self.meta
        for k in ("tensor_sha256", "weights_sha256", "signature"):
            if k not in meta:
                raise Fitq2FormatError(f"meta.{k}: missing integrity key")
        ts = meta["tensor_sha256"]
        if type(ts) is not dict or set(ts.keys()) != set(self.tensors.keys()):
            raise Fitq2FormatError("meta.tensor_sha256: keys do not match tensors")

        s = self.raw_manifest.decode("latin-1")
        top = _object_spans(s, _ws(s, 0))
        msp = _object_spans(s, top["meta"][0])
        a, b = msp["signature"]
        if not re.fullmatch(r'"[0-9a-f]{64}"', s[a:b]):
            raise Fitq2FormatError("meta.signature: malformed")
        sig_got = s[a + 1 : b - 1]
        zeroed = self.raw_manifest[: a + 1] + (b"0" * 64) + self.raw_manifest[b - 1 :]
        if hashlib.sha256(zeroed).hexdigest() != sig_got:
            raise Fitq2FormatError("meta.signature: mismatch (manifest tampered)")

        self.weights_sha256 = logical_weights_sha256_v2(ts, self.tensors)
        if meta["weights_sha256"] != self.weights_sha256:
            raise Fitq2FormatError("meta.weights_sha256: mismatch")

        if not verify_hashes:
            return
        for si, sm in enumerate(self.shards):
            sp = self.folder / sm["file"]
            if _sha256_file(sp) != sm.get("sha256"):
                raise Fitq2FormatError(f"Shard {sm['file']!r} SHA-256 mismatch")
            mm = self._shard_mmaps[si]
            for p0, p1, pnm in self._shard_pad_spans[si]:
                if any(mm[p0:p1]):
                    raise Fitq2FormatError(f"Shard {sm['file']!r} pad tensor {pnm!r} contains non-zero bytes")
        for name, rec in sorted(self.tensors.items()):
            h = hashlib.sha256()
            mm = self._shard_mmaps[rec["shard"]]
            for pn in sorted(rec["parts"]):
                off, nb = self._part_locs[name][pn]
                h.update(memoryview(mm)[off : off + nb])
            if h.hexdigest() != ts[name]:
                raise Fitq2FormatError(f"meta.tensor_sha256[{name!r}]: payload SHA-256 mismatch")

    def _validate_values(self) -> None:
        for name, rec in sorted(self.tensors.items()):
            kind = rec["kind"]
            if kind == "packed":
                ct = _get_code(rec["code"])
                w = np.frombuffer(self.part(name, "streams"), dtype="<u4").reshape(-1, ct.W)
                if not check_ring_pad_bits(w, 256, ct):
                    raise Fitq2FormatError(f"{name}: non-zero pad bits in packed streams")
                if rec["rot_out"] > 1:
                    self._check_sign_tail(f"{name}.out_signs", self.part(name, "out_signs"), rec["shape"][0])
            elif kind == "plain8":
                if rec["rot_out"] > 1:
                    self._check_sign_tail(f"{name}.out_signs", self.part(name, "out_signs"), rec["shape"][0])
            elif kind == "packedrow":
                ct = _get_code(rec["code"])
                R, d = rec["shape"]
                rw = row_words(d, ct)
                w = np.frombuffer(self.part(name, "streams"), dtype="<u4").reshape(R, rw)
                nfull, rem = divmod(d, 256)
                if nfull and not check_ring_pad_bits(w[:, : nfull * ct.W].reshape(-1, ct.W), 256, ct):
                    raise Fitq2FormatError(f"{name}: non-zero pad bits in packedrow full piece")
                if rem and not check_ring_pad_bits(w[:, nfull * ct.W :], rem, ct):
                    raise Fitq2FormatError(f"{name}: non-zero pad bits in packedrow tail ring")
            elif kind == "signs":
                self._check_sign_tail(name, self.part(name, "bits"), rec["n"])
            elif kind == "exact" and rec["dtype"] == "BOOL":
                raw = np.frombuffer(self.part(name, "data"), dtype=np.uint8)
                if np.any(raw > 1):
                    raise Fitq2FormatError(f"{name}: BOOL tensor contains byte > 1")

    @staticmethod
    def _check_sign_tail(label: str, raw: memoryview | bytes | np.ndarray, n: int) -> None:
        rem = n % 32
        if rem:
            words = np.frombuffer(raw, dtype="<u4")
            if int(words[-1]) & (~((1 << rem) - 1) & 0xFFFFFFFF):
                raise Fitq2FormatError(f"{label}: unused high sign bits are non-zero")

    def _validate_drafter(self) -> None:
        dr = self.meta.get("drafter")
        if dr is None:
            return
        if type(dr) is not dict:
            raise Fitq2FormatError("meta.drafter must be an object")
        tgt = dr.get("target")
        if type(tgt) is not dict:
            raise Fitq2FormatError("meta.drafter.target must be an object")
        mt, cfg = tgt.get("model_type"), tgt.get("config_sha256")
        wsha = tgt.get("weights_sha256")
        if type(mt) is not str or not mt.strip():
            raise Fitq2FormatError("meta.drafter.target.model_type invalid")
        if type(cfg) is not str or not _SHA256_RE.match(cfg):
            raise Fitq2FormatError("meta.drafter.target.config_sha256 invalid")
        if wsha is not None and (type(wsha) is not str or not _SHA256_RE.match(wsha)):
            raise Fitq2FormatError("meta.drafter.target.weights_sha256 invalid")
        if "hot_vocab" in self.tensors:
            hrec = self.tensors["hot_vocab"]
            if hrec["kind"] != "exact" or hrec["dtype"] != "U32":
                raise Fitq2FormatError("hot_vocab must be exact U32")
            hv = np.frombuffer(self.part("hot_vocab", "data"), dtype="<u4")
            if hv.size == 0 or (hv.size % 128) != 0:
                raise Fitq2FormatError("hot_vocab size must be positive multiple of 128")
            if np.unique(hv).size != hv.size:
                raise Fitq2FormatError("hot_vocab must contain unique token IDs")

    def verify_drafter(
        self,
        *,
        target_model_type: str,
        target_config_sha256: str,
        target_weights_sha256: Optional[str] = None,
    ) -> Dict[str, Any]:
        dr = self.meta.get("drafter")
        if not isinstance(dr, dict) or not isinstance(dr.get("target"), dict):
            raise Fitq2FormatError("Checkpoint has no meta.drafter.target binding")
        tgt = dr["target"]
        if tgt["model_type"] != target_model_type:
            raise Fitq2FormatError(f"drafter model_type mismatch: {tgt['model_type']!r} != {target_model_type!r}")
        if tgt["config_sha256"] != target_config_sha256:
            raise Fitq2FormatError("drafter config_sha256 mismatch")
        pinned = tgt.get("weights_sha256")
        if pinned is not None and pinned != target_weights_sha256:
            raise Fitq2FormatError("drafter pinned weights_sha256 mismatch")
        return {"ok": True, "mode": "pinned" if pinned is not None else "generic"}

    def part(self, name: str, pn: str) -> np.ndarray:
        rec = self.tensors[name]
        off, nb = self._part_locs[name][pn]
        return np.frombuffer(self._shard_mmaps[rec["shard"]], dtype=np.uint8, count=nb, offset=off)

    def signs(self, name: str) -> np.ndarray:
        rec = self.tensors[name]
        return unpack_sign_bits(self.part(name, "bits"), rec["n"])

    def decode(self, name: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Decode tensor `name` -> (q_u8, w_rot_f32, w_orig_f32)."""
        rec = self.tensors[name]
        kind = rec["kind"]
        if kind == "packed":
            N, K = rec["shape"]
            ct = _get_code(rec["code"])
            st = np.frombuffer(self.part(name, "streams"), dtype="<u4").reshape(K // 16, N // 16, ct.W)
            s_row = np.frombuffer(self.part(name, "s_row"), dtype="<f4")
            q = decode_tiles(st, ct, N, K)
            w_rot = q_to_weight(q, ct, float(rec["unit"]), s_row)
            sig_in = self.signs(rec["sign_in"]) if rec["rot_in"] > 1 else None
            sig_out = unpack_sign_bits(self.part(name, "out_signs"), N) if rec["rot_out"] > 1 else None
            w_orig = unrotate_matrix(w_rot, sig_in, rec["rot_in"], sig_out, rec["rot_out"])
            return q, w_rot, w_orig
        if kind == "plain8":
            N, K = rec["shape"]
            q = np.frombuffer(self.part(name, "u8"), dtype=np.uint8).reshape(N, K)
            s_row = np.frombuffer(self.part(name, "s_row"), dtype="<f4")
            w_rot = (s_row[:, None] * (q.astype(F32) - F32(128.0))).astype(F32)
            sig_in = self.signs(rec["sign_in"]) if rec["rot_in"] > 1 else None
            sig_out = unpack_sign_bits(self.part(name, "out_signs"), N) if rec["rot_out"] > 1 else None
            w_orig = unrotate_matrix(w_rot, sig_in, rec["rot_in"], sig_out, rec["rot_out"])
            return q, w_rot, w_orig
        if kind == "packedrow":
            R, d = rec["shape"]
            ct = _get_code(rec["code"])
            rw = row_words(d, ct)
            st = np.frombuffer(self.part(name, "streams"), dtype="<u4").reshape(R, rw)
            sc = np.frombuffer(self.part(name, "scale"), dtype="<f2").astype(F32)
            q = packed_rows_q(st, d, ct)
            w = q_to_weight(q, ct, float(rec["unit"]), sc)
            return q, w, w
        if kind == "int8row":
            R, d = rec["shape"]
            q = np.frombuffer(self.part(name, "u8"), dtype=np.uint8).reshape(R, d)
            sc = np.frombuffer(self.part(name, "scale"), dtype="<f2").astype(F32)
            w = (sc[:, None] * (q.astype(F32) - F32(128.0))).astype(F32)
            return q, w, w
        if kind == "exact":
            _, npdt = DTYPES[rec["dtype"]]
            arr = np.frombuffer(self.part(name, "data"), dtype=npdt).reshape(rec["shape"])
            w = exact_to_f32(rec["dtype"], arr)
            return arr, w, w
        s = self.signs(name)
        return s, s.astype(F32), s.astype(F32)

    def forward_a8(self, name: str, x_f32: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        rec = self.tensors[name]
        if rec["kind"] != "packed":
            raise Fitq2FormatError(f"forward_a8 requires kind='packed', got {rec['kind']!r}")
        N, K = rec["shape"]
        ct = _get_code(rec["code"])
        st = np.frombuffer(self.part(name, "streams"), dtype="<u4").reshape(K // 16, N // 16, ct.W)
        s_row = np.frombuffer(self.part(name, "s_row"), dtype="<f4")
        q = decode_tiles(st, ct, N, K)
        sig_in = self.signs(rec["sign_in"]) if rec["rot_in"] > 1 else None
        sig_out = unpack_sign_bits(self.part(name, "out_signs"), N) if rec["rot_out"] > 1 else None
        return fitq2_forward_a8(
            q, ct, float(rec["unit"]), s_row, x_f32,
            sig_in=sig_in, rot_in=rec["rot_in"], sig_out=sig_out, rot_out=rec["rot_out"],
            a8_block_size=self.a8_block_size,
        )


# ---------------------------------------------------------------------------
# Normative FITQ 2.0 Sharded safetensors Container Writer
# ---------------------------------------------------------------------------

def _record_to_parts(
    rec: PackedRecord | Plain8Record | Int8RowRecord | PackedRowRecord | ExactRecord | SignRecord,
) -> Tuple[Dict[str, Any], Dict[str, Tuple[str, str, List[int], bytes, bool]]]:
    """Return (logical_manifest_entry_no_shard, {part_name: (st_name, dtype, shape, raw_bytes, force_align)})."""
    if isinstance(rec, PackedRecord):
        ct = _get_code(rec.code)
        N, K = int(rec.shape[0]), int(rec.shape[1])
        unit_f32 = float(F32(ct.unit_f32 if rec.unit is None else rec.unit))
        st = np.ascontiguousarray(rec.streams_in_major, dtype="<u4")
        if st.shape != (K // 16, N // 16, ct.W):
            raise Fitq2FormatError(f"{rec.name}: expected input_major shape {(K // 16, N // 16, ct.W)}, got {st.shape}")
        if not check_ring_pad_bits(st.reshape(-1, ct.W), 256, ct):
            raise Fitq2FormatError(f"{rec.name}: non-zero pad bits in packed streams")
        s_row = np.ascontiguousarray(rec.s_row, dtype="<f4").reshape(N)
        parts: Dict[str, Tuple[str, str, List[int], bytes, bool]] = {
            "streams": (f"{rec.name}.streams", "U32", [K // 16, N // 16, ct.W], st.tobytes(), True),
            "s_row": (f"{rec.name}.s_row", "F32", [N], s_row.tobytes(), True),
        }
        if rec.rot_out > 1:
            if rec.out_signs is None:
                raise Fitq2FormatError(f"{rec.name}: out_signs required when rot_out={rec.rot_out} > 1")
            osg = np.ascontiguousarray(rec.out_signs, dtype="<u4").reshape((N + 31) // 32)
            Fitq2Reader._check_sign_tail(f"{rec.name}.out_signs", osg, N)
            parts["out_signs"] = (f"{rec.name}.out_signs", "U32", [osg.size], osg.tobytes(), osg.nbytes >= ALIGN_V2)
        entry: Dict[str, Any] = {
            "code": ct.name,
            "effort": rec.effort,
            "kind": "packed",
            "layer": int(rec.layer),
            "parts": {pn: spec[0] for pn, spec in parts.items()},
            "role": rec.role,
            "rot_in": int(rec.rot_in),
            "rot_out": int(rec.rot_out),
            "shape": [N, K],
            "sign_in": rec.sign_in,
            "tile_order": TILE_ORDER_V2,
            "unit": unit_f32,
        }
        return entry, parts

    if isinstance(rec, Plain8Record):
        N, K = int(rec.shape[0]), int(rec.shape[1])
        u8 = np.ascontiguousarray(rec.u8, dtype=np.uint8).reshape(N, K)
        s_row = np.ascontiguousarray(rec.s_row, dtype="<f4").reshape(N)
        parts = {
            "u8": (f"{rec.name}.q", "U8", [N, K], u8.tobytes(), True),
            "s_row": (f"{rec.name}.s_row", "F32", [N], s_row.tobytes(), True),
        }
        if rec.rot_out > 1:
            if rec.out_signs is None:
                raise Fitq2FormatError(f"{rec.name}: out_signs required when rot_out={rec.rot_out} > 1")
            osg = np.ascontiguousarray(rec.out_signs, dtype="<u4").reshape((N + 31) // 32)
            Fitq2Reader._check_sign_tail(f"{rec.name}.out_signs", osg, N)
            parts["out_signs"] = (f"{rec.name}.out_signs", "U32", [osg.size], osg.tobytes(), osg.nbytes >= ALIGN_V2)
        entry = {
            "kind": "plain8",
            "layer": int(rec.layer),
            "parts": {pn: spec[0] for pn, spec in parts.items()},
            "role": rec.role,
            "rot_in": int(rec.rot_in),
            "rot_out": int(rec.rot_out),
            "shape": [N, K],
            "sign_in": rec.sign_in,
        }
        return entry, parts

    if isinstance(rec, Int8RowRecord):
        R, d = int(rec.shape[0]), int(rec.shape[1])
        u8 = np.ascontiguousarray(rec.u8, dtype=np.uint8).reshape(R, d)
        sc = np.ascontiguousarray(rec.scale, dtype="<f2").reshape(R)
        parts = {
            "u8": (f"{rec.name}.q", "U8", [R, d], u8.tobytes(), True),
            "scale": (f"{rec.name}.scales", "F16", [R], sc.tobytes(), True),
        }
        entry = {
            "kind": "int8row",
            "layer": int(rec.layer),
            "parts": {pn: spec[0] for pn, spec in parts.items()},
            "role": rec.role,
            "shape": [R, d],
        }
        return entry, parts

    if isinstance(rec, PackedRowRecord):
        ct = _get_code(rec.code)
        R, d = int(rec.shape[0]), int(rec.shape[1])
        rw = row_words(d, ct)
        unit_f32 = float(F32(ct.unit_f32 if rec.unit is None else rec.unit))
        st = np.ascontiguousarray(rec.streams, dtype="<u4").reshape(R, rw)
        sc = np.ascontiguousarray(rec.scale, dtype="<f2").reshape(R)
        parts = {
            "streams": (f"{rec.name}.streams", "U32", [R, rw], st.tobytes(), True),
            "scale": (f"{rec.name}.scales", "F16", [R], sc.tobytes(), True),
        }
        entry = {
            "code": ct.name,
            "effort": rec.effort,
            "kind": "packedrow",
            "layer": int(rec.layer),
            "parts": {pn: spec[0] for pn, spec in parts.items()},
            "role": rec.role,
            "shape": [R, d],
            "unit": unit_f32,
        }
        return entry, parts

    if isinstance(rec, ExactRecord):
        if rec.dtype not in DTYPES:
            raise Fitq2FormatError(f"{rec.name}: unknown exact dtype {rec.dtype!r}")
        _, npdt = DTYPES[rec.dtype]
        arr = np.ascontiguousarray(rec.data, dtype=npdt)
        raw = arr.tobytes()
        if rec.dtype == "BOOL" and np.any(arr.view(np.uint8) > 1):
            raise Fitq2FormatError(f"{rec.name}: BOOL values must be 0 or 1")
        parts = {"data": (rec.name, rec.dtype, list(arr.shape), raw, len(raw) >= ALIGN_V2)}
        entry = {
            "dtype": rec.dtype,
            "kind": "exact",
            "layer": int(rec.layer),
            "parts": {"data": rec.name},
            "role": rec.role,
            "shape": list(arr.shape),
        }
        return entry, parts

    if isinstance(rec, SignRecord):
        nw = (int(rec.n) + 31) // 32
        bits = np.ascontiguousarray(rec.bits, dtype="<u4").reshape(nw)
        Fitq2Reader._check_sign_tail(rec.name, bits, rec.n)
        parts = {"bits": (f"{rec.name}.signs", "U32", [nw], bits.tobytes(), bits.nbytes >= ALIGN_V2)}
        entry = {
            "block": int(rec.block),
            "kind": "signs",
            "layer": int(rec.layer),
            "n": int(rec.n),
            "parts": {"bits": f"{rec.name}.signs"},
            "role": rec.role,
            "shape": [int(rec.n)],
        }
        return entry, parts

    raise Fitq2FormatError(f"Unsupported record type: {type(rec)}")


def _write_safetensors_shard(
    out_path: Path,
    entries: List[Tuple[str, str, List[int], bytes, bool]],
    snapshot: str = "2.0",
) -> Dict[str, Any]:
    """Write a single 256B/16KiB-aligned FITQ 2.0 safetensors shard."""
    # Place 256B-multiple tensors first, odd aligned tensors next, tiny unaligned last.
    mult256 = [e for e in entries if _needs_align_256(e[0], len(e[3]), e[4]) and (len(e[3]) % ALIGN_V2) == 0]
    odd_al = [e for e in entries if _needs_align_256(e[0], len(e[3]), e[4]) and (len(e[3]) % ALIGN_V2) != 0]
    tiny = [e for e in entries if not _needs_align_256(e[0], len(e[3]), e[4])]
    ordered = mult256 + odd_al + tiny

    hdr: Dict[str, Any] = {
        "__metadata__": {
            "format": "fitq",
            "version": str(snapshot),
            "tile_order": TILE_ORDER_V2,
            "manifest": MANIFEST_NAME,
        }
    }
    blobs: List[bytes] = []
    pos = 0
    pad_idx = 0
    for st_name, dt, sh, raw, force_al in ordered:
        nb = len(raw)
        if _needs_align_256(st_name, nb, force_al) and (pos % ALIGN_V2) != 0:
            gap = ALIGN_V2 - (pos % ALIGN_V2)
            pname = f"{PAD_TENSOR_PREFIX}{pad_idx}"
            pad_idx += 1
            hdr[pname] = {"dtype": "U8", "shape": [gap], "data_offsets": [pos, pos + gap]}
            blobs.append(b"\x00" * gap)
            pos += gap
        hdr[st_name] = {"dtype": dt, "shape": sh, "data_offsets": [pos, pos + nb]}
        blobs.append(raw)
        pos += nb

    # Minimally space-pad JSON header so (8 + len(hdr_raw)) % 256 == 0,
    # and pad total shard file size to a 16 KiB multiple via __fitq_shard_pad.
    data_len_base = pos
    sgap = 0
    while True:
        if sgap > 0:
            hdr[SHARD_PAD_TENSOR] = {"dtype": "U8", "shape": [sgap], "data_offsets": [data_len_base, data_len_base + sgap]}
        else:
            hdr.pop(SHARD_PAD_TENSOR, None)
        hdr_raw = json.dumps(hdr, separators=(",", ":"), sort_keys=True).encode("utf-8")
        rem = (8 + len(hdr_raw)) % ALIGN_V2
        if rem:
            hdr_raw += b" " * (ALIGN_V2 - rem)
        doff = 8 + len(hdr_raw)
        total = doff + data_len_base + sgap
        srem = total % SHARD_ALIGN_V2
        if srem == 0:
            break
        need = (SHARD_ALIGN_V2 - ((doff + data_len_base) % SHARD_ALIGN_V2)) % SHARD_ALIGN_V2
        if need == sgap:
            need = sgap + SHARD_ALIGN_V2
        sgap = need
    if sgap > 0:
        blobs.append(b"\x00" * sgap)
        pos = data_len_base + sgap

    h = hashlib.sha256()
    len_prefix = struct.pack("<Q", len(hdr_raw))
    tmp = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
    with open(tmp, "wb") as f:
        f.write(len_prefix)
        h.update(len_prefix)
        f.write(hdr_raw)
        h.update(hdr_raw)
        for b in blobs:
            f.write(b)
            h.update(b)
    os.replace(tmp, out_path)
    return {
        "file": out_path.name,
        "bytes": doff + pos,
        "data_offset": doff,
        "sha256": h.hexdigest(),
    }


class Fitq2Writer:
    """Crash-safe FITQ 2.0 single/multi-shard safetensors writer."""

    def __init__(self, out_dir: str | Path, *, shard_bytes: int = 0, snapshot: str = "2.0") -> None:
        self.out_dir = Path(out_dir)
        self.shard_bytes = int(shard_bytes)
        self.snapshot = str(snapshot)
        self._records: List[Tuple[str, Dict[str, Any], Dict[str, Tuple[str, str, List[int], bytes, bool]]]] = []

    def add(self, rec: PackedRecord | Plain8Record | Int8RowRecord | PackedRowRecord | ExactRecord | SignRecord) -> None:
        entry, parts = _record_to_parts(rec)
        self._records.append((rec.name, entry, parts))

    def close(self, meta_extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        # Crash-safe overwrite guard: refuse writing over an existing FITQ 2.0 checkpoint.
        if self.out_dir.is_dir():
            if (self.out_dir / MANIFEST_NAME).exists() or any(self.out_dir.glob(f"*{SAFETENSORS_EXT}")):
                raise Fitq2FormatError(
                    f"Refusing in-place overwrite of existing FITQ 2.0 checkpoint in {self.out_dir}"
                )
        self.out_dir.mkdir(parents=True, exist_ok=True)

        # Pack records into shards according to shard_bytes (0 => single shard).
        groups: List[List[Tuple[str, Dict[str, Any], Dict[str, Tuple[str, str, List[int], bytes, bool]]]]] = []
        cur: List[Any] = []
        cur_sz = 0
        for item in self._records:
            sz = sum(len(spec[3]) for spec in item[2].values())
            if self.shard_bytes > 0 and cur and (cur_sz + sz) > self.shard_bytes:
                groups.append(cur)
                cur = []
                cur_sz = 0
            cur.append(item)
            cur_sz += sz
        if cur or not groups:
            groups.append(cur)

        n_shards = len(groups)
        shards_meta: List[Dict[str, Any]] = []
        weight_map: Dict[str, str] = {}
        tensors_meta: Dict[str, Dict[str, Any]] = {}
        tensor_sha256: Dict[str, str] = {}

        for si, grp in enumerate(groups):
            fn = SAFETENSORS_SINGLE_NAME if n_shards == 1 else f"model-{si + 1:05d}-of-{n_shards:05d}{SAFETENSORS_EXT}"
            st_entries: List[Tuple[str, str, List[int], bytes, bool]] = []
            for name, entry, parts in grp:
                entry_full = dict(entry, shard=si)
                tensors_meta[name] = entry_full
                h = hashlib.sha256()
                for pn in sorted(parts):
                    spec = parts[pn]
                    h.update(spec[3])
                    st_entries.append(spec)
                    weight_map[spec[0]] = fn
                tensor_sha256[name] = h.hexdigest()
            sm = _write_safetensors_shard(self.out_dir / fn, st_entries, snapshot=self.snapshot)
            shards_meta.append(sm)

        weights_sha = logical_weights_sha256_v2(tensor_sha256, tensors_meta)
        meta: Dict[str, Any] = {
            "a8_block_size": 128,
            "shards": shards_meta,
            "signature": "0" * 64,
            "snapshot": self.snapshot,
            "tensor_sha256": tensor_sha256,
            "tile_order": TILE_ORDER_V2,
            "weights_sha256": weights_sha,
        }
        if meta_extra:
            for k, v in meta_extra.items():
                if k in ("sizes", "stats"):
                    raise Fitq2FormatError(f"meta.{k}: forbidden in FITQ 2.0 manifest")
                meta[k] = v
            meta["signature"] = "0" * 64
            meta["weights_sha256"] = weights_sha
            meta["shards"] = shards_meta
            meta["tensor_sha256"] = tensor_sha256

        manifest = {"format": FORMAT_MAGIC, "meta": meta, "tensors": tensors_meta, "version": FORMAT_VERSION_20}
        raw_zero = canon_json(manifest).encode("ascii")
        sig = hashlib.sha256(raw_zero).hexdigest()
        meta["signature"] = sig
        raw_final = canon_json(manifest).encode("ascii")

        man_path = self.out_dir / MANIFEST_NAME
        man_tmp = man_path.with_name(f".{man_path.name}.tmp.{os.getpid()}")
        man_tmp.write_bytes(raw_final)
        os.replace(man_tmp, man_path)

        idx_name = _index_name_for_shards(shards_meta)
        idx_doc = {
            "metadata": {"total_size": sum(sm["bytes"] for sm in shards_meta)},
            "weight_map": weight_map,
        }
        idx_path = self.out_dir / idx_name
        idx_path.write_text(json.dumps(idx_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return {"shards": shards_meta, "weights_sha256": weights_sha, "signature": sig, "manifest": str(man_path)}


def inject_quantization_config(
    config_path: str | Path,
    *,
    snapshot: str = "2.0",
    manifest: str = MANIFEST_NAME,
) -> Dict[str, Any]:
    p = Path(config_path)
    doc = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise Fitq2FormatError("config.json root must be a JSON object")
    doc["quantization_config"] = {
        "quant_method": "fitq",
        "version": str(snapshot),
        "tile_order": TILE_ORDER_V2,
        "manifest": str(manifest),
    }
    out_b = (json.dumps(doc, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    tmp = p.with_name(f".{p.name}.tmp.{os.getpid()}")
    tmp.write_bytes(out_b)
    os.replace(tmp, p)
    return {"bytes": len(out_b), "sha256": hashlib.sha256(out_b).hexdigest()}


# ---------------------------------------------------------------------------
# Pure-NumPy CPU trellis encoder + quantizer + +0 B row-scale healer
# ---------------------------------------------------------------------------

def _coarse_eval_py(c: Fitq2CodeType, st: int, ph: int, q: int) -> int:
    A = (st * int(_FITQ2_K0[ph & 3])) & 0xFFFFFFFF
    B = (st * int(_FITQ2_K1[ph & 3])) & 0xFFFFFFFF
    if c.family == "V16_LIN":
        return (A >> (2 * q)) & 0x03030303
    if c.family == "V16_TERN":
        S = (A - ((A >> 1) & 0x55555555)) & 0xFFFFFFFF
        return (S >> (2 * q)) & 0x03030303
    if c.family == "U4_V8":
        return (A & 0x0F0F0F0F) if q == 0 else ((A >> 4) & 0x0F0F0F0F)
    if c.family == "Q2":
        X = A if q == 0 else B
        return (X - 15 * ((X >> 4) & 0x0F0F0F0F)) & 0xFFFFFFFF
    if c.family == "Q3":
        return ((A - 15 * ((A >> 4) & 0x0F0F0F0F)) + (B & 0x0F0F0F0F)) & 0xFFFFFFFF
    if c.family == "Q4":
        return ((A - 15 * ((A >> 4) & 0x0F0F0F0F)) + (B - 15 * ((B >> 4) & 0x0F0F0F0F))) & 0xFFFFFFFF
    raise Fitq2FormatError(f"Unsupported family {c.family!r}")


def _coarse_eval_vec(c: Fitq2CodeType, st: np.ndarray, ph: int) -> np.ndarray:
    """Vectorized coarse evaluation -> [len(st), V] float32 values."""
    with np.errstate(over="ignore"):
        A = st * _FITQ2_K0[ph & 3]
        B_ = st * _FITQ2_K1[ph & 3]
        nq = c.V // 4
        out = np.empty((st.size, c.V), dtype=F32)
        for qi in range(nq):
            if c.family == "V16_LIN":
                cw = (A >> U32(2 * qi)) & U32(0x03030303)
            elif c.family == "V16_TERN":
                S = A - ((A >> U32(1)) & U32(0x55555555))
                cw = (S >> U32(2 * qi)) & U32(0x03030303)
            elif c.family == "U4_V8":
                cw = (A & U32(0x0F0F0F0F)) if qi == 0 else ((A >> U32(4)) & U32(0x0F0F0F0F))
            elif c.family == "Q2":
                X = A if qi == 0 else B_
                cw = X - U32(15) * ((X >> U32(4)) & U32(0x0F0F0F0F))
            elif c.family == "Q3":
                cw = (A - U32(15) * ((A >> U32(4)) & U32(0x0F0F0F0F))) + (B_ & U32(0x0F0F0F0F))
            elif c.family == "Q4":
                cw = (
                    (A - U32(15) * ((A >> U32(4)) & U32(0x0F0F0F0F)))
                    + (B_ - U32(15) * ((B_ >> U32(4)) & U32(0x0F0F0F0F)))
                )
            else:
                raise Fitq2FormatError(f"Unsupported family {c.family!r}")
            for e in range(4):
                out[:, 4 * qi + e] = ((cw >> U32(8 * e)) & U32(255)).astype(F32)
        return out * F32(c.sc)


def _pack_fine_words_np(c: Fitq2CodeType, n_steps: int, fine_vals: np.ndarray) -> np.ndarray:
    """Pack [n_steps, 4] uint8 fine values -> [W_f] uint32 planar fine words."""
    _, wf = ring_word_counts(n_steps, c)
    if wf == 0:
        return np.zeros(0, dtype=U32)
    out = np.zeros(wf, dtype=U32)
    fw = (
        fine_vals[:, 0].astype(U32)
        | (fine_vals[:, 1].astype(U32) << U32(8))
        | (fine_vals[:, 2].astype(U32) << U32(16))
        | (fine_vals[:, 3].astype(U32) << U32(24))
    )
    if c.f_bits == 1:
        ng, rem = divmod(n_steps, 8)
        for g in range(ng):
            u = U32(0)
            for s in range(8):
                u |= fw[8 * g + s] << U32(s)
            out[g] = u
        if rem == 4:
            u = U32(0)
            for s in range(4):
                u |= fw[8 * ng + s] << U32(s)
            out[ng] = u
    elif c.f_bits == 2:
        for g in range(n_steps // 4):
            out[g] = (
                fw[4 * g]
                | (fw[4 * g + 1] << U32(2))
                | (fw[4 * g + 2] << U32(4))
                | (fw[4 * g + 3] << U32(6))
            )
    elif c.f_bits == 3:
        ng, rem = divmod(n_steps, 8)
        for g in range(ng):
            s = fw[8 * g : 8 * g + 8]
            out[3 * g + 0] = s[0] | (s[1] << U32(3)) | ((s[6] & U32(0x03030303)) << U32(6))
            out[3 * g + 1] = s[2] | (s[3] << U32(3)) | ((s[6] & U32(0x04040404)) << U32(4)) | ((s[7] & U32(0x01010101)) << U32(7))
            out[3 * g + 2] = s[4] | (s[5] << U32(3)) | ((s[7] & U32(0x06060606)) << U32(5))
        if rem == 4:
            s = fw[8 * ng : 8 * ng + 4]
            out[3 * ng + 0] = s[0] | (s[1] << U32(3))
            out[3 * ng + 1] = s[2] | (s[3] << U32(3))
    elif c.f_bits == 4:
        for g in range(n_steps // 2):
            out[g] = fw[2 * g] | (fw[2 * g + 1] << U32(4))
    return out


def encode_ring_numpy(
    target: np.ndarray,
    code: str | Fitq2CodeType,
    *,
    keep: int = 16,
    native_lib: Optional[ctypes.CDLL] = None,
) -> np.ndarray:
    """Encode a 1D normalized target ring [ring_vals] -> uint32 [W_c + W_f] words."""
    c = _get_code(code)
    tgt = np.ascontiguousarray(target, dtype=F32).reshape(-1)
    ring_vals = tgt.size
    n_steps = ring_vals // c.V
    wc, wf = ring_word_counts(n_steps, c)
    if native_lib is not None and ring_vals == 256 and hasattr(native_lib, "xeno_fitq2_encode_tile_cpu"):
        out = np.zeros(wc + wf, dtype=U32)
        mse = ctypes.c_float(0.0)
        rc = native_lib.xeno_fitq2_encode_tile_cpu(
            c.name.encode("ascii"),
            tgt.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(keep),
            1,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            ctypes.byref(mse),
        )
        if rc == 0:
            return out

    B = n_steps * c.kS_c
    maskL = U32(0xFFFFFFFF if c.L == 32 else ((1 << c.L) - 1))
    n_branch = 1 << c.kS_c
    all_b = np.arange(n_branch, dtype=U32)
    eff_keep = max(1, min(int(keep), 16 if c.kS_c >= 12 else int(keep)))
    fmax = (1 << c.f_bits) - 1 if c.f_bits > 0 else 0
    tail_start = B - c.L

    def _run_pass(s_init: U32, constrained: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        cur_st = np.array([s_init], dtype=U32)
        cur_err = np.array([0.0], dtype=F32)
        hist_prev = []
        hist_bits = []
        for t in range(n_steps):
            tv = tgt[t * c.V : (t + 1) * c.V]
            if constrained:
                p0 = t * c.kS_c
                fix_m = 0
                fix_v = 0
                for j in range(c.kS_c):
                    p = p0 + j
                    if p >= tail_start:
                        bit = (int(s_init) >> (B - 1 - p)) & 1
                        sh = c.kS_c - 1 - j
                        fix_m |= (1 << sh)
                        fix_v |= (bit << sh)
                if fix_m:
                    cand_b = all_b[(all_b & U32(fix_m)) == U32(fix_v)]
                else:
                    cand_b = all_b
            else:
                cand_b = all_b
            if cand_b.size > 1024 and cur_st.size > 4:
                b_hi = cand_b[::4]
                ns_0 = ((cur_st[:4, None] << U32(c.kS_c)) | cand_b[None, :]) & maskL
                ns_1 = ((cur_st[4:, None] << U32(c.kS_c)) | b_hi[None, :]) & maskL
                prev_0 = np.repeat(np.arange(4, dtype=np.int32), cand_b.size)
                prev_1 = np.repeat(np.arange(4, cur_st.size, dtype=np.int32), b_hi.size)
                bits_0 = np.tile(cand_b, 4)
                bits_1 = np.tile(b_hi, cur_st.size - 4)
                ns_flat = np.concatenate([ns_0.reshape(-1), ns_1.reshape(-1)])
                prev_idx = np.concatenate([prev_0, prev_1])
                bits_flat = np.concatenate([bits_0, bits_1])
            else:
                ns_mat = ((cur_st[:, None] << U32(c.kS_c)) | cand_b[None, :]) & maskL
                ns_flat = ns_mat.reshape(-1)
                prev_idx = np.repeat(np.arange(cur_st.size, dtype=np.int32), cand_b.size)
                bits_flat = np.tile(cand_b, cur_st.size)

            vals = _coarse_eval_vec(c, ns_flat, t & 3)
            if c.f_bits > 0:
                fi = np.clip(np.rint((tv[None, :] - vals) / F32(c.delta)), 0.0, float(fmax))
                vals = vals + F32(c.delta) * fi
            step_err = np.sum((vals - tv[None, :]) ** 2, axis=1).astype(F32)
            tot_err = cur_err[prev_idx] + step_err
            if tot_err.size > eff_keep:
                top = np.argpartition(tot_err, eff_keep)[:eff_keep]
                top = top[np.argsort(tot_err[top])]
            else:
                top = np.argsort(tot_err)
            cur_st = ns_flat[top]
            cur_err = tot_err[top]
            hist_prev.append(prev_idx[top])
            hist_bits.append(bits_flat[top])
        return cur_st, np.array(hist_prev, dtype=object), np.array(hist_bits, dtype=object)

    st1, _, _ = _run_pass(U32(0), constrained=False)
    s0 = U32(st1[0])
    _, hprev, hbits = _run_pass(s0, constrained=True)

    bits_seq = np.zeros(n_steps, dtype=U32)
    idx = 0
    for t in range(n_steps - 1, -1, -1):
        bits_seq[t] = hbits[t][idx]
        idx = int(hprev[t][idx])

    # Pack MSB-first coarse stream words (unused trailing bits remain 0).
    coarse_bits = np.zeros(32 * wc, dtype=np.uint8)
    for t in range(n_steps):
        b = int(bits_seq[t])
        p0 = t * c.kS_c
        for j in range(c.kS_c):
            coarse_bits[p0 + j] = (b >> (c.kS_c - 1 - j)) & 1
    packed_bytes = np.packbits(coarse_bits)
    w_coarse = np.frombuffer(packed_bytes.tobytes(), dtype=">u4").astype(U32)

    if c.f_bits > 0:
        fine_vals = np.zeros((n_steps, 4), dtype=np.uint8)
        st = int(s0)
        for t in range(n_steps):
            st = ((st << c.kS_c) | int(bits_seq[t])) & int(maskL)
            tv = tgt[t * c.V : (t + 1) * c.V]
            cv = _coarse_eval_vec(c, np.array([st], dtype=U32), t & 3)[0]
            fi = np.clip(np.rint((tv - cv) / F32(c.delta)), 0.0, float(fmax)).astype(np.uint8)
            fine_vals[t] = fi
        w_fine = _pack_fine_words_np(c, n_steps, fine_vals)
        return np.concatenate([w_coarse, w_fine])
    return w_coarse


def _make_rademacher_signs(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 2, size=n, dtype=np.uint8)


def quantize_linear_fitq2(
    w_f32: np.ndarray,
    name: str,
    *,
    code: str = "fq4",
    layer: int = 0,
    role: str = "attn",
    rot_in: int = 128,
    rot_out: int = 1,
    sign_in_key: Optional[str] = None,
    sign_in_bits: Optional[np.ndarray] = None,
    out_sign_bits: Optional[np.ndarray] = None,
    keep: int = 16,
    seed: int = 0,
    native_lib: Optional[ctypes.CDLL] = None,
) -> Tuple[PackedRecord | Plain8Record, Optional[SignRecord]]:
    """Quantize a linear weight matrix [N, K] into FITQ 2.0 packed or plain8 format."""
    W = np.asarray(w_f32, dtype=F32)
    N, K = W.shape
    if (N % 16) or (K % 16):
        raise Fitq2FormatError(f"{name}: shape {(N, K)} must be multiples of 16")
    sig_in_rec: Optional[SignRecord] = None
    sig_in_arr: Optional[np.ndarray] = None
    eff_sign_key: Optional[str] = None
    if rot_in > 1:
        sig_in_arr = _make_rademacher_signs(K, seed) if sign_in_bits is None else np.asarray(sign_in_bits, dtype=np.uint8)
        eff_sign_key = sign_in_key or f"L{layer}.in.{name}"
        sig_in_rec = SignRecord(name=eff_sign_key, layer=layer, n=K, block=rot_in, bits=pack_sign_bits(sig_in_arr))
    sig_out_arr: Optional[np.ndarray] = None
    out_sign_words: Optional[np.ndarray] = None
    if rot_out > 1:
        sig_out_arr = _make_rademacher_signs(N, seed + 1) if out_sign_bits is None else np.asarray(out_sign_bits, dtype=np.uint8)
        out_sign_words = pack_sign_bits(sig_out_arr)

    W_rot = rotate_matrix(W, sig_in_arr, rot_in, sig_out_arr, rot_out)
    if code == "plain8":
        amax = np.maximum(np.max(np.abs(W_rot), axis=1), F32(1e-8))
        s_row = (amax / F32(127.0)).astype(F32)
        q = np.clip(np.rint(W_rot / s_row[:, None]) + F32(128.0), F32(0.0), F32(255.0)).astype(np.uint8)
        return Plain8Record(
            name=name, layer=layer, shape=(N, K), u8=q, s_row=s_row,
            role=role, rot_in=rot_in, rot_out=rot_out, sign_in=eff_sign_key, out_signs=out_sign_words,
        ), sig_in_rec

    ct = _get_code(code)
    unit = ct.unit_f32
    max_q = max(abs(ct.centre), 1.0)
    row_max = np.maximum(np.max(np.abs(W_rot), axis=1), F32(1e-8))
    s_row = (row_max / (F32(unit) * F32(max_q))).astype(F32)
    target = (W_rot / (s_row[:, None] * F32(unit))) + F32(ct.centre)

    n_ti, n_tj = N // 16, K // 16
    streams_rm = np.empty((n_ti, n_tj, ct.W), dtype=U32)
    for ti in range(n_ti):
        for tj in range(n_tj):
            tile = target[ti * 16 : (ti + 1) * 16, tj * 16 : (tj + 1) * 16].reshape(256)
            streams_rm[ti, tj] = encode_ring_numpy(tile, ct, keep=keep, native_lib=native_lib)
    streams_im = matrix_to_input_major(streams_rm, N, K)
    return PackedRecord(
        name=name, layer=layer, shape=(N, K), code=ct.name,
        streams_in_major=streams_im, s_row=s_row, role=role, effort="1x",
        unit=unit, rot_in=rot_in, rot_out=rot_out, sign_in=eff_sign_key, out_signs=out_sign_words,
    ), sig_in_rec


def quantize_row_table_fitq2(
    w_f32: np.ndarray,
    name: str,
    *,
    code: str = "fq4",
    layer: int = -1,
    role: str = "embed",
    keep: int = 16,
) -> PackedRowRecord | Int8RowRecord:
    W = np.asarray(w_f32, dtype=F32)
    R, d = W.shape
    if code == "int8row":
        amax = np.maximum(np.max(np.abs(W), axis=1), F32(1e-8))
        sc = (amax / F32(127.0)).astype("<f2")
        sc_f32 = sc.astype(F32)
        u8 = np.clip(np.rint(W / np.maximum(sc_f32, F32(1e-8))[:, None]) + F32(128.0), 0.0, 255.0).astype(np.uint8)
        return Int8RowRecord(name=name, layer=layer, shape=(R, d), u8=u8, scale=sc, role=role)
    ct = _get_code(code)
    rw = row_words(d, ct)
    unit = ct.unit_f32
    max_q = max(abs(ct.centre), 1.0)
    sc = (np.maximum(np.max(np.abs(W), axis=1), F32(1e-8)) / (F32(unit) * F32(max_q))).astype("<f2")
    sc_f32 = np.maximum(sc.astype(F32), F32(1e-8))
    tgt = (W / (sc_f32[:, None] * F32(unit))) + F32(ct.centre)
    nfull, rem = divmod(d, 256)
    streams = np.empty((R, rw), dtype=U32)
    for r in range(R):
        off = 0
        for p in range(nfull):
            streams[r, off : off + ct.W] = encode_ring_numpy(tgt[r, p * 256 : (p + 1) * 256], ct, keep=keep)
            off += ct.W
        if rem:
            streams[r, off:] = encode_ring_numpy(tgt[r, nfull * 256 :], ct, keep=keep)
    return PackedRowRecord(
        name=name, layer=layer, shape=(R, d), code=ct.name, streams=streams, scale=sc, role=role, unit=unit
    )


def heal_s_row_fitq2(
    rec: PackedRecord,
    x_calib_rot: np.ndarray,
    y_teacher_rot: np.ndarray,
    *,
    ridge: float = 1e-6,
) -> Tuple[PackedRecord, Dict[str, float]]:
    """+0 B post-quantization row-scale healing via closed-form ridge least squares.

    Reverts automatically if MSE does not improve on calibration activations.
    """
    N, K = rec.shape
    ct = _get_code(rec.code)
    unit = ct.unit_f32 if rec.unit is None else float(rec.unit)
    q = decode_tiles(rec.streams_in_major, ct, N, K)
    w_unit = (q.astype(F64) - float(ct.centre)) * unit
    X = np.asarray(x_calib_rot, dtype=F64)
    Y_t = np.asarray(y_teacher_rot, dtype=F64)
    Y_unit = X @ w_unit.T  # [M, N]
    old_s = rec.s_row.astype(F64)
    old_err = float(np.mean((Y_unit * old_s[None, :] - Y_t) ** 2))

    num = np.sum(Y_unit * Y_t, axis=0)
    den = np.sum(Y_unit * Y_unit, axis=0) + float(ridge)
    new_s = np.where(den > float(ridge), num / den, old_s)
    new_s = np.where(np.isfinite(new_s) & (new_s > 0.0), new_s, old_s).astype(F32)
    new_err = float(np.mean((Y_unit * new_s.astype(F64)[None, :] - Y_t) ** 2))
    if new_err < old_err:
        healed = PackedRecord(
            name=rec.name, layer=rec.layer, shape=rec.shape, code=rec.code,
            streams_in_major=rec.streams_in_major, s_row=new_s, role=rec.role,
            effort=rec.effort, unit=rec.unit, rot_in=rec.rot_in, rot_out=rec.rot_out,
            sign_in=rec.sign_in, out_signs=rec.out_signs,
        )
        return healed, {"old_mse": old_err, "new_mse": new_err, "improved": 1.0}
    return rec, {"old_mse": old_err, "new_mse": old_err, "improved": 0.0}


# ---------------------------------------------------------------------------
# Clean-room Hessian-aware quantizers & Hot/Cold vocab split
# (MIT clean-room inspired by WARMIND/repne & Mia Patch 0187)
# ---------------------------------------------------------------------------

def compute_cauchy_schwarz_scales(
    w_nk: np.ndarray,
    h_diag: Optional[np.ndarray] = None,
    *,
    alpha: float = 0.5,
    signs: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute diagonal Cauchy-Schwarz equalization scales ``(suh, inv_suh)``.

    Transforms ``W_eff = W * suh[None, :]`` and ``x_eff = x * inv_suh`` (where
    ``inv_suh = 1 / suh``) so ``W_eff @ x_eff == W @ x`` while balancing
    ``w_rms = sqrt(mean(W^2, axis=0))`` and ``x_rms = sqrt(max(h_diag, 1e-8))``:
    ``|suh| = clamp((x_rms ** alpha) / (w_rms ** (1 - alpha)), 1e-6, 1e6)``.
    Returns ``(suh, inv_suh)``, both ``float32`` arrays of shape ``(K,)``.
    """
    W = np.asarray(w_nk, dtype=F64)
    if W.ndim != 2 or W.shape[0] == 0 or W.shape[1] == 0:
        raise Fitq2FormatError(f"w_nk must be non-empty 2D, got shape {W.shape}")
    if not bool(np.all(np.isfinite(W))):
        raise Fitq2FormatError("w_nk must contain only finite values")
    K = W.shape[1]

    a = float(alpha)
    if not math.isfinite(a) or a < 0.0 or a > 1.0:
        raise Fitq2FormatError(f"alpha must be finite in [0.0, 1.0], got {alpha!r}")

    w_rms = np.sqrt(np.maximum(np.mean(W * W, axis=0), 1e-8))
    if h_diag is None:
        x_rms = np.ones(K, dtype=F64)
    else:
        hd = np.asarray(h_diag, dtype=F64)
        if hd.shape != (K,) or not bool(np.all(np.isfinite(hd))):
            raise Fitq2FormatError(f"h_diag must be finite with shape ({K},), got {hd.shape}")
        x_rms = np.sqrt(np.maximum(hd, 1e-8))

    if signs is None:
        sgn = np.ones(K, dtype=F64)
    else:
        sg = np.asarray(signs, dtype=F64)
        if sg.shape != (K,) or not bool(np.all(np.isfinite(sg))) or bool(np.any(sg == 0.0)):
            raise Fitq2FormatError(f"signs must be finite non-zero with shape ({K},), got {sg.shape}")
        sgn = np.where(sg < 0.0, -1.0, 1.0)

    mag = (np.power(x_rms, a)) / (np.power(w_rms, 1.0 - a))
    mag = np.clip(mag, 1e-6, 1e6)
    suh = (sgn * mag).astype(F32)
    inv_suh = (sgn / mag).astype(F32)
    return suh, inv_suh


def _upper_cholesky_damped(h_sym: np.ndarray, damp: float) -> np.ndarray:
    """Factor ``H_d = U @ U.T`` with upper-triangular ``U`` (fallback to diagonal)."""
    K = h_sym.shape[0]
    h_scale = max(float(np.mean(np.diag(h_sym))), 1e-12)
    eff = float(damp)
    eye = np.eye(K, dtype=F64)
    for _ in range(10):
        try:
            h_d = h_sym + (eff * h_scale) * eye
            l_rev = np.linalg.cholesky(h_d[::-1, ::-1])
            return np.ascontiguousarray(l_rev[::-1, ::-1])
        except np.linalg.LinAlgError:
            eff = max(eff * 10.0, 1e-8)
            if eff > 1.0:
                break
    return np.diag(np.sqrt(np.maximum(np.diag(h_sym), 1e-12)))


def block_ldlq_hessian_quantize(
    w_nk: np.ndarray,
    h_kk: np.ndarray,
    quant_fn: Any,
    *,
    block: int = 16,
    damp: float = 1e-4,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Block-LDLQ Hessian-weighted error-feedback quantizer (pure NumPy).

    Uses upper-triangular Cholesky factor ``H_d = U @ U.T`` so quantizing block
    ``c`` with error ``E_c = W_work[:, c] - Q_c`` feeds back
    ``E_c @ (U_cr @ inv(U_rr))`` into remaining columns ``r``, matching exact
    GPTQ/LDLQ normal equations. Reports ``raw_h_mse``, ``ldlq_h_mse`` (normalized
    by ``N * K``), and ``improved``.
    """
    W_orig = np.asarray(w_nk, dtype=F64)
    if W_orig.ndim != 2 or W_orig.shape[0] == 0 or W_orig.shape[1] == 0:
        raise Fitq2FormatError(f"w_nk must be non-empty 2D, got shape {W_orig.shape}")
    if not bool(np.all(np.isfinite(W_orig))):
        raise Fitq2FormatError("w_nk must contain only finite values")
    N, K = W_orig.shape

    H = np.asarray(h_kk, dtype=F64)
    if H.shape != (K, K) or not bool(np.all(np.isfinite(H))):
        raise Fitq2FormatError(f"h_kk must be finite with shape ({K}, {K}), got {H.shape}")
    if not _is_int(block) or int(block) < 1:
        raise Fitq2FormatError(f"block must be an integer >= 1, got {block!r}")
    blk = int(block)
    dp = float(damp)
    if not math.isfinite(dp) or dp < 0.0:
        raise Fitq2FormatError(f"damp must be finite and >= 0.0, got {damp!r}")

    H_sym = 0.5 * (H + H.T)
    U = _upper_cholesky_damped(H_sym, dp)

    Q_raw = np.empty((N, K), dtype=F64)
    Q_ldlq = np.empty((N, K), dtype=F64)
    W_work = W_orig.copy()

    for j in range(0, K, blk):
        j2 = min(j + blk, K)
        raw_b = np.asarray(quant_fn(W_orig[:, j:j2].astype(F32)), dtype=F64)
        if raw_b.shape != (N, j2 - j) or not bool(np.all(np.isfinite(raw_b))):
            raise Fitq2FormatError(f"quant_fn returned invalid block for slice [{j}:{j2}]")
        Q_raw[:, j:j2] = raw_b

        q_b = np.asarray(quant_fn(W_work[:, j:j2].astype(F32)), dtype=F64)
        if q_b.shape != (N, j2 - j) or not bool(np.all(np.isfinite(q_b))):
            raise Fitq2FormatError(f"quant_fn returned invalid block for slice [{j}:{j2}]")
        Q_ldlq[:, j:j2] = q_b

        if j2 < K:
            err_b = W_work[:, j:j2] - q_b
            u_cr = U[j:j2, j2:K]
            u_rr = U[j2:K, j2:K]
            gain = np.linalg.solve(u_rr.T, u_cr.T).T
            W_work[:, j2:K] += err_b @ gain

    err_raw = W_orig - Q_raw
    err_ldlq = W_orig - Q_ldlq
    denom = float(N * K)
    raw_h_mse = float(np.sum((err_raw @ H_sym) * err_raw) / denom)
    ldlq_h_mse = float(np.sum((err_ldlq @ H_sym) * err_ldlq) / denom)
    return Q_ldlq.astype(F32), {
        "raw_h_mse": raw_h_mse,
        "ldlq_h_mse": ldlq_h_mse,
        "improved": 1.0 if ldlq_h_mse < raw_h_mse else 0.0,
    }


def refit_svh_hessian(
    w_ref: np.ndarray,
    w_q: np.ndarray,
    h_kk: np.ndarray,
    *,
    ridge: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Closed-form per-row Hessian-weighted LS scale refit with auto-revert.

    Computes ``svh[n] = (w_ref[n]^T H w_q[n]) / (w_q[n]^T H w_q[n] + ridge)``.
    Reverts individual rows (and globally) to ``1.0`` if H-weighted MSE does not
    strictly improve.
    """
    Wref = np.asarray(w_ref, dtype=F64)
    Wq = np.asarray(w_q, dtype=F64)
    if Wref.ndim != 2 or Wref.shape[0] == 0 or Wref.shape[1] == 0:
        raise Fitq2FormatError(f"w_ref must be non-empty 2D, got shape {Wref.shape}")
    if Wq.shape != Wref.shape:
        raise Fitq2FormatError(f"w_q shape {Wq.shape} must match w_ref shape {Wref.shape}")
    if not bool(np.all(np.isfinite(Wref))) or not bool(np.all(np.isfinite(Wq))):
        raise Fitq2FormatError("w_ref and w_q must contain only finite values")
    N, K = Wref.shape

    H = np.asarray(h_kk, dtype=F64)
    if H.shape != (K, K) or not bool(np.all(np.isfinite(H))):
        raise Fitq2FormatError(f"h_kk must be finite with shape ({K}, {K}), got {H.shape}")
    rg = float(ridge)
    if not math.isfinite(rg) or rg < 0.0:
        raise Fitq2FormatError(f"ridge must be finite and >= 0.0, got {ridge!r}")

    H_sym = 0.5 * (H + H.T)
    hq = Wq @ H_sym
    num = np.sum(Wref * hq, axis=1)
    den = np.sum(Wq * hq, axis=1)
    safe_den = np.where(den + rg > rg, den + rg, 1.0)
    svh_cand = np.where(den + rg > rg, num / safe_den, 1.0)

    e_old = Wref - Wq
    old_rows = np.sum((e_old @ H_sym) * e_old, axis=1)
    wq_cand = Wq * svh_cand[:, None]
    e_new = Wref - wq_cand
    new_rows = np.sum((e_new @ H_sym) * e_new, axis=1)

    keep = np.isfinite(svh_cand) & (svh_cand > 0.0) & (new_rows < old_rows)
    svh = np.where(keep, svh_cand, 1.0)
    w_out = Wq * svh[:, None]
    e_kept = Wref - w_out
    denom = float(N * K)
    old_h_mse = float(np.sum(old_rows) / denom)
    new_h_mse = float(np.sum((e_kept @ H_sym) * e_kept) / denom)

    if new_h_mse < old_h_mse:
        svh_f32 = svh.astype(F32)
        return (Wq.astype(F32) * svh_f32[:, None]).astype(F32), svh_f32, {
            "old_h_mse": old_h_mse,
            "new_h_mse": new_h_mse,
            "improved": 1.0,
        }
    return Wq.astype(F32, copy=True), np.ones(N, dtype=F32), {
        "old_h_mse": old_h_mse,
        "new_h_mse": old_h_mse,
        "improved": 0.0,
    }


@dataclass
class HotColdVocabPlan:
    """Static frequency-permuted two-tensor LM head plan with Cauchy-Schwarz skip bound."""

    w_hot: np.ndarray
    w_cold: np.ndarray
    hot_to_orig: np.ndarray
    cold_to_orig: np.ndarray
    orig_to_hot: np.ndarray
    cold_row_norms: np.ndarray
    max_cold_norm: float
    vocab_size: int
    hot_size: int
    cold_size: int


def split_hot_cold_vocab(
    w_vk: np.ndarray,
    freq_scores: np.ndarray,
    hot_size: int,
    *,
    hot_quant_fn: Optional[Any] = None,
    cold_quant_fn: Optional[Any] = None,
) -> HotColdVocabPlan:
    """Partition LM head ``W [V, K]`` into high-precision hot and low-precision cold tensors.

    Stores exact inverse bijections (``hot_to_orig``, ``cold_to_orig``, ``orig_to_hot``)
    and precomputed ``cold_row_norms`` for exact Cauchy-Schwarz skip gating.
    """
    W = np.asarray(w_vk, dtype=F32)
    if W.ndim != 2 or W.shape[0] == 0 or W.shape[1] == 0:
        raise Fitq2FormatError(f"w_vk must be non-empty 2D, got shape {W.shape}")
    if not bool(np.all(np.isfinite(W))):
        raise Fitq2FormatError("w_vk must contain only finite values")
    V, K = W.shape

    freq = np.asarray(freq_scores, dtype=F64)
    if freq.shape != (V,) or not bool(np.all(np.isfinite(freq))):
        raise Fitq2FormatError(f"freq_scores must be finite with shape ({V},), got {freq.shape}")
    if not _is_int(hot_size) or int(hot_size) < 0 or int(hot_size) > V:
        raise Fitq2FormatError(f"hot_size must be an integer in [0, {V}], got {hot_size!r}")
    h_sz = int(hot_size)
    c_sz = V - h_sz

    order = np.argsort(-freq, kind="stable")
    hot_to_orig = order[:h_sz].astype(np.int64, copy=True)
    cold_to_orig = order[h_sz:].astype(np.int64, copy=True)
    orig_to_hot = np.full(V, -1, dtype=np.int64)
    if h_sz > 0:
        orig_to_hot[hot_to_orig] = np.arange(h_sz, dtype=np.int64)

    w_hot = W[hot_to_orig].copy() if h_sz > 0 else np.empty((0, K), dtype=F32)
    w_cold = W[cold_to_orig].copy() if c_sz > 0 else np.empty((0, K), dtype=F32)

    if hot_quant_fn is not None and h_sz > 0:
        w_hot = np.ascontiguousarray(hot_quant_fn(w_hot), dtype=F32)
        if w_hot.shape != (h_sz, K) or not bool(np.all(np.isfinite(w_hot))):
            raise Fitq2FormatError("hot_quant_fn returned invalid w_hot")
    if cold_quant_fn is not None and c_sz > 0:
        w_cold = np.ascontiguousarray(cold_quant_fn(w_cold), dtype=F32)
        if w_cold.shape != (c_sz, K) or not bool(np.all(np.isfinite(w_cold))):
            raise Fitq2FormatError("cold_quant_fn returned invalid w_cold")

    if c_sz > 0:
        norms_f64 = np.linalg.norm(w_cold.astype(F64), axis=1)
        cold_row_norms = norms_f64.astype(F32)
        max_cold_norm = float(np.max(norms_f64))
    else:
        cold_row_norms = np.empty(0, dtype=F32)
        max_cold_norm = 0.0

    return HotColdVocabPlan(
        w_hot=w_hot,
        w_cold=w_cold,
        hot_to_orig=hot_to_orig,
        cold_to_orig=cold_to_orig,
        orig_to_hot=orig_to_hot,
        cold_row_norms=cold_row_norms,
        max_cold_norm=max_cold_norm,
        vocab_size=V,
        hot_size=h_sz,
        cold_size=c_sz,
    )


def eval_hot_cold_vocab(
    plan: HotColdVocabPlan,
    x: np.ndarray,
    *,
    cold_gate_margin: Optional[float] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Evaluate hot/cold LM head with exact Cauchy-Schwarz or margin cold-skip gating.

    Skipped cold token logits are filled with ``-inf`` in original vocabulary order.
    When ``cold_gate_margin is None``, skips cold matvec for row ``m`` iff
    ``hot_top1 > ||x[m]||_2 * max(cold_row_norms) * (1 + 1e-5)``, guaranteeing 0
    argmax misses against the full quantized vocab.
    """
    X = np.asarray(x, dtype=F64)
    was_1d = X.ndim == 1
    if was_1d:
        X = X[None, :]
    if X.ndim != 2 or not bool(np.all(np.isfinite(X))):
        raise Fitq2FormatError("x must be a finite 1D or 2D array")
    M, K = X.shape
    expected_k = plan.w_hot.shape[1] if plan.hot_size > 0 else plan.w_cold.shape[1]
    if K != expected_k:
        raise Fitq2FormatError(f"x last dim {K} does not match plan dim {expected_k}")

    if cold_gate_margin is not None:
        margin = float(cold_gate_margin)
        if not math.isfinite(margin) or margin < 0.0:
            raise Fitq2FormatError(f"cold_gate_margin must be finite and >= 0.0, got {cold_gate_margin!r}")
    else:
        margin = None

    logits_full = np.full((M, plan.vocab_size), -np.inf, dtype=F32)
    hot_logits_f32: Optional[np.ndarray] = None
    if plan.hot_size > 0 and M > 0:
        hot_logits_f32 = (X @ plan.w_hot.astype(F64).T).astype(F32)
        logits_full[:, plan.hot_to_orig] = hot_logits_f32

    if plan.cold_size == 0:
        skip_mask = np.ones(M, dtype=bool)
    elif plan.hot_size == 0 or M == 0:
        skip_mask = np.zeros(M, dtype=bool)
    elif margin is None:
        assert hot_logits_f32 is not None
        x_norms = np.linalg.norm(X, axis=1)
        max_cold_ub = x_norms * plan.max_cold_norm * (1.0 + 1e-5)
        hot_top1 = np.max(hot_logits_f32, axis=1).astype(F64)
        skip_mask = hot_top1 > max_cold_ub
    elif plan.hot_size >= 2:
        assert hot_logits_f32 is not None
        top2 = np.partition(hot_logits_f32, -2, axis=1)[:, -2:]
        top2_sorted = np.sort(top2, axis=1)
        skip_mask = (top2_sorted[:, 1].astype(F64) - top2_sorted[:, 0].astype(F64)) >= margin
    else:
        skip_mask = np.zeros(M, dtype=bool)

    eval_idx = np.flatnonzero(~skip_mask)
    if eval_idx.size > 0 and plan.cold_size > 0:
        cold_logits_f32 = (X[eval_idx] @ plan.w_cold.astype(F64).T).astype(F32)
        logits_full[np.ix_(eval_idx, plan.cold_to_orig)] = cold_logits_f32

    top1_orig = np.argmax(logits_full, axis=1).astype(np.int64)
    cold_skipped = int(np.sum(skip_mask))
    cold_evaluated = int(M - cold_skipped)
    cold_skip_frac = float(cold_skipped / M) if M > 0 else 1.0
    logits_out = logits_full[0] if was_1d else logits_full
    return logits_out, {
        "cold_skipped": cold_skipped,
        "cold_evaluated": cold_evaluated,
        "cold_skip_frac": cold_skip_frac,
        "top1_orig": top1_orig,
    }
