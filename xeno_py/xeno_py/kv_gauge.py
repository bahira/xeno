"""Zero-PyTorch NumPy reference for XENO KV Gauge (``core/xeno_kv_gauge.h``).

Pure stdlib + NumPy (zero PyTorch imports). Mirrors ``core/xeno_kv_gauge.h``
bit-for-bit / byte-for-byte against strict C99 compiled with ``-ffp-contract=off``:

- ``crc32c``: Castagnoli CRC-32C (polynomial ``0x82F63B78``, matching ``core/crc32c.h``).
- ``f32_to_f16_bits`` / ``f16_bits_to_f32``: exact mirror of ``xeno_h8_f32_to_f16``
  and ``xeno_h8_f16_to_f32`` (including round-half-up subnormals and canonical NaN).
- ``rope_apply`` / ``rope_unwind``: split-half full and partial RoPE.
- ``identity_a_restore``: deferred GQA value mean restore (requires ``sum(alpha_j) == 1``;
  breaks when learned attention sinks absorb mass, ``sum(alpha_j) == 1 - alpha_sink``).
- ``block_rot_fwd`` / ``block_rot_inv``: decoupled block-B orthonormal FWHT with
  ``splitmix64((seed ^ off) & 0xFFFFFFFFFFFFFFFF)`` Rademacher sign flips (disabled
  only when ``seed == 0``).
- ``shift_rope_prefix`` / ``shift_rope_prefix_rot``: U(1) RoPE prefix gauge shift
  computed in FP64 then cast to FP32, leaving suffix dims bit-for-bit untouched.
- ``q3_gauss_pack`` / ``q3_gauss_unpack``: 3.25 bpe 8-level Gaussian Lloyd-Max
  (26-byte ``XenoKvQ3Block`` per 64 elems) with sequential 64-step FP32 accumulation.
- ``q4_spear_quant_dequant`` / ``q2_spear_quant_dequant``: exact FP32 mirrors of
  ``xeno_spear_policy.h`` Q4-SPEAR and Q2-SPEAR (RMS / LSQ) codecs.
- ``xgv1_serialize`` / ``xgv1_deserialize``: hostile-input-safe ``XGV1`` binary
  calibration format with CRC32C verification and finite-value checks.
- ``pack_cartridge`` / ``unpack_cartridge`` / ``compose_cartridges``: tamper-proof
  ``XGC1`` KV cartridge format (dual CRC-32C + SHA-256 over header prefix, canonical
  JSON metadata, and compact quantized payload) and strict RoPE-gauge composition.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import hashlib
import hmac
import json
import math
import struct
from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np


# ============================================================================
# Constants (mirroring core/xeno_kv_gauge.h)
# ============================================================================

XGV1_MAGIC = 0x31564758  # "XGV1" little-endian
XGV1_VERSION = 1
XGV1_FLAG_K = 1
XGV1_FLAG_V = 2
XGV1_HDR_SIZE = 24
XGV1_REC_HDR_SIZE = 12
XGV1_MAX_RECORDS = 4096
XGV1_MAX_DIM = 16384

XGC1_MAGIC = 0x31434758  # "XGC1" little-endian
XGC1_VERSION = 1
XGC1_HDR_SIZE = 56
XGC1_FLAG_CENTER_MU = 1
XGC1_FLAG_HAS_BOS = 2
XGC1_KNOWN_FLAGS = XGC1_FLAG_CENTER_MU | XGC1_FLAG_HAS_BOS
_XGC1_PREFIX_FMT = "<IIIII"
_XGC1_HDR_FMT = "<IIIIII32s"
_XGC1_PREFIX_SIZE = 20

Q3_GROUP = 64
Q3_BLOCK_BYTES = 26
FP4_G16_GROUP = 16
FP4_G16_BLOCK_BYTES = 9
_Q4_SPEAR_BLOCK_BYTES = 34  # 2 B <u2 FP16 scale + 32 B packed nibbles (4.25 bpe)
_Q2_SPEAR_BLOCK_BYTES = 18  # 2 B <u2 FP16 scale + 16 B packed 2-bit codes (2.25 bpe)

_U64_MASK = 0xFFFFFFFFFFFFFFFF
_CRC32C_POLY = 0x82F63B78
_INT32_MIN = -0x80000000
_INT32_MAX = 0x7FFFFFFF

_Q3_LEVELS = np.array(
    [
        -2.1519457,
        -1.3439092,
        -0.7560052,
        -0.2450942,
        0.2450942,
        0.7560052,
        1.3439092,
        2.1519457,
    ],
    dtype=np.float32,
)

_Q3_BOUNDS = np.array(
    [
        -1.7479274,
        -1.0499572,
        -0.5005497,
        0.0,
        0.5005497,
        1.0499572,
        1.7479274,
    ],
    dtype=np.float32,
)

_SPEAR_Q4_C1 = np.float32(0.5)
_SPEAR_Q4_C3 = np.float32(0.5)
_SPEAR_Q4_STEP = np.float32(2.0 / 15.0)
_SPEAR_Q4_GRID = np.array(
    [
        (
            (np.float32(k) * _SPEAR_Q4_STEP - np.float32(1.0))
            * (
                _SPEAR_Q4_C1
                + _SPEAR_Q4_C3
                * (
                    (np.float32(k) * _SPEAR_Q4_STEP - np.float32(1.0))
                    * (np.float32(k) * _SPEAR_Q4_STEP - np.float32(1.0))
                )
            )
        )
        for k in range(16)
    ],
    dtype=np.float32,
)

_SPEAR_Q2_C1 = np.float32(0.44643)
_SPEAR_Q2_C3 = np.float32(0.00635)
_SPEAR_Q2_THR = np.float32(0.98176)
_SPEAR_Q2_LEVELS = np.array(
    [
        np.float32(u) * (_SPEAR_Q2_C1 + _SPEAR_Q2_C3 * np.float32(u * u))
        for u in (-3, -1, 1, 3)
    ],
    dtype=np.float32,
)


class KvCodecId(IntEnum):
    """Codec identifiers matching ``XenoKvCodecId`` in ``core/xeno_kv_gauge.h``."""

    FP16 = 0
    Q4_SPEAR = 1
    Q3_GAUSS = 2
    Q2_SPEAR = 3
    Q2_SPEAR_LSQ = 4
    Q2_H8 = 5
    FP4_E2M1_G16 = 6


_CODEC_BPE = {
    KvCodecId.FP16: 16.00,
    KvCodecId.Q4_SPEAR: 4.25,
    KvCodecId.Q3_GAUSS: 3.25,
    KvCodecId.Q2_SPEAR: 2.25,
    KvCodecId.Q2_SPEAR_LSQ: 2.25,
    KvCodecId.Q2_H8: 2.25,
    KvCodecId.FP4_E2M1_G16: 4.50,
}


def codec_bpe(codec_id: int) -> float:
    """Return nominal bits-per-element matching ``xeno_kv_codec_bpe``."""
    if isinstance(codec_id, bool):
        return 0.0
    try:
        key = KvCodecId(int(codec_id))
    except ValueError:
        return 0.0
    return _CODEC_BPE.get(key, 0.0)


# ============================================================================
# Internal validation helpers
# ============================================================================

def _is_int(v: object) -> bool:
    return isinstance(v, (int, np.integer)) and not isinstance(v, bool)


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _validate_u64(val: int, name: str) -> int:
    if not _is_int(val):
        raise ValueError(f"{name} must be an integer, got {type(val).__name__}")
    iv = int(val)
    if iv < 0 or iv > _U64_MASK:
        raise ValueError(f"{name} must be in [0, 2^64 - 1], got {iv}")
    return iv


def _as_rows_f32(buf: np.ndarray, name: str = "buf") -> Tuple[np.ndarray, bool]:
    arr = np.ascontiguousarray(buf, dtype=np.float32)
    if arr.ndim == 1:
        return arr.reshape(1, arr.shape[0]), True
    if arr.ndim == 2:
        return arr, False
    raise ValueError(f"{name} must be 1D or 2D, got shape {arr.shape}")


# ============================================================================
# 1. CRC-32C (Castagnoli, polynomial 0x82F63B78)
# ============================================================================

def _build_crc32c_table() -> Tuple[int, ...]:
    tab = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ (_CRC32C_POLY if (c & 1) else 0)
        tab.append(c & 0xFFFFFFFF)
    return tuple(tab)


_CRC32C_TABLE = _build_crc32c_table()


def crc32c(data: Union[bytes, bytearray, memoryview], init: int = 0) -> int:
    """Compute Castagnoli CRC-32C (NOT IEEE ``zlib.crc32``), matching ``core/crc32c.h``.

    Standard check value: ``crc32c(b"123456789") == 0xE3069283``.
    Chainable via ``crc32c(b, crc32c(a)) == crc32c(a + b)``.
    """
    if not _is_int(init):
        raise ValueError(f"init must be an integer, got {type(init).__name__}")
    crc = (~int(init)) & 0xFFFFFFFF
    tab = _CRC32C_TABLE
    mv = memoryview(data).cast("B")
    for byte in mv:
        crc = tab[(crc ^ byte) & 0xFF] ^ (crc >> 8)
    return (~crc) & 0xFFFFFFFF


# ============================================================================
# 2. Exact C99 FP32 <-> FP16 bit conversion (xeno_h8_f32_to_f16 / f16_to_f32)
# ============================================================================

def f32_to_f16_bits(x: Union[np.ndarray, float]) -> np.ndarray:
    """Convert float32 values to IEEE-754 half bits (``uint16``) matching ``xeno_h8_f32_to_f16``.

    Note: subnormals use round-half-up (not RNE), normals round via
    ``(mant & 0x1000) != 0 and (mant & 0x2FFF) != 0``, and NaNs canonicalize to
    ``sign | 0x7E00``, matching ``core/xeno_e8_codec.h`` bit-for-bit.
    """
    arr = np.asarray(x, dtype=np.float32)
    bits = np.ascontiguousarray(arr).view(np.uint32)
    sign = (bits >> np.uint32(16)) & np.uint32(0x8000)
    raw_exp = (bits >> np.uint32(23)) & np.uint32(0xFF)
    exp = raw_exp.astype(np.int32) - np.int32(127) + np.int32(15)
    mant = bits & np.uint32(0x007FFFFF)

    out = np.empty(bits.shape, dtype=np.uint32)

    m_sub = exp <= 0
    if np.any(m_sub):
        e_sub = exp[m_sub]
        s_sub = sign[m_sub]
        mn_sub = mant[m_sub] | np.uint32(0x00800000)
        safe_shift = np.where(e_sub < -10, np.int32(1), np.int32(14) - e_sub).astype(np.uint32)
        rnd = (mn_sub >> (safe_shift - np.uint32(1))) & np.uint32(1)
        sub_val = s_sub | ((mn_sub >> safe_shift) + rnd)
        out[m_sub] = np.where(e_sub < -10, s_sub, sub_val)

    m_ovr = exp >= 31
    if np.any(m_ovr):
        is_nan = (raw_exp[m_ovr] == np.uint32(0xFF)) & (mant[m_ovr] != np.uint32(0))
        out[m_ovr] = sign[m_ovr] | np.where(is_nan, np.uint32(0x7E00), np.uint32(0x7C00))

    m_nrm = (~m_sub) & (~m_ovr)
    if np.any(m_nrm):
        mn_nrm = mant[m_nrm]
        h = sign[m_nrm] | (exp[m_nrm].astype(np.uint32) << np.uint32(10)) | (mn_nrm >> np.uint32(13))
        bump = ((mn_nrm & np.uint32(0x1000)) != np.uint32(0)) & (
            (mn_nrm & np.uint32(0x2FFF)) != np.uint32(0)
        )
        out[m_nrm] = h + bump.astype(np.uint32)

    return out.astype(np.uint16)


def f16_bits_to_f32(h: Union[np.ndarray, int]) -> np.ndarray:
    """Convert ``uint16`` half bit patterns to ``float32`` matching ``xeno_h8_f16_to_f32``."""
    hu = np.ascontiguousarray(np.asarray(h, dtype=np.uint16)).astype(np.uint32)
    sign = (hu & np.uint32(0x8000)) << np.uint32(16)
    exp = (hu >> np.uint32(10)) & np.uint32(0x1F)
    mant = hu & np.uint32(0x03FF)

    out = np.empty(hu.shape, dtype=np.uint32)

    m_zero = (exp == np.uint32(0)) & (mant == np.uint32(0))
    if np.any(m_zero):
        out[m_zero] = sign[m_zero]

    m_sub = (exp == np.uint32(0)) & (mant != np.uint32(0))
    if np.any(m_sub):
        e = np.ones(int(np.sum(m_sub)), dtype=np.int32)
        mn = mant[m_sub].copy()
        while True:
            active = (mn & np.uint32(0x0400)) == np.uint32(0)
            if not np.any(active):
                break
            mn[active] = mn[active] << np.uint32(1)
            e[active] -= np.int32(1)
        mn = mn & np.uint32(0x03FF)
        out[m_sub] = (
            sign[m_sub]
            | ((e + np.int32(112)).astype(np.uint32) << np.uint32(23))
            | (mn << np.uint32(13))
        )

    m_inf = exp == np.uint32(31)
    if np.any(m_inf):
        out[m_inf] = sign[m_inf] | np.uint32(0x7F800000) | (mant[m_inf] << np.uint32(13))

    m_nrm = (exp != np.uint32(0)) & (exp != np.uint32(31))
    if np.any(m_nrm):
        out[m_nrm] = (
            sign[m_nrm]
            | ((exp[m_nrm] + np.uint32(112)) << np.uint32(23))
            | (mant[m_nrm] << np.uint32(13))
        )

    return out.view(np.float32)


# ============================================================================
# 3. Split-Half RoPE Apply / Unwind & Identity-A Deferred Value Restore
# ============================================================================

def rope_apply(
    x: np.ndarray,
    cos_t: np.ndarray,
    sin_t: np.ndarray,
    rot_dim: int,
) -> np.ndarray:
    """Apply split-half RoPE on ``[0, rot_dim)``, copying ``[rot_dim, head_dim)`` verbatim.

    Mirrors ``xeno_kv_rope_apply_f32``. Accepts 1D ``(head_dim,)`` or 2D ``(n_rows, head_dim)``.
    """
    rows, was_1d = _as_rows_f32(x, "x")
    c = np.ascontiguousarray(cos_t, dtype=np.float32)
    s = np.ascontiguousarray(sin_t, dtype=np.float32)
    _, head_dim = rows.shape
    if head_dim == 0 or not _is_int(rot_dim):
        raise ValueError(f"Invalid head_dim={head_dim} or rot_dim={rot_dim!r}")
    rd = int(rot_dim)
    if rd < 0 or rd > head_dim or (rd & 1) != 0:
        raise ValueError(f"rot_dim must be even in [0, {head_dim}], got {rd}")
    if c.ndim != 1 or s.ndim != 1 or c.shape[0] < rd or s.shape[0] < rd:
        raise ValueError(f"cos_t/sin_t must be 1D with length >= {rd}")
    out = rows.copy()
    if rd > 0:
        half = rd >> 1
        x0 = rows[:, :half]
        x1 = rows[:, half:rd]
        out[:, :half] = x0 * c[:half] - x1 * s[:half]
        out[:, half:rd] = x1 * c[half:rd] + x0 * s[half:rd]
    return out[0] if was_1d else out


def rope_unwind(
    x: np.ndarray,
    cos_t: np.ndarray,
    sin_t: np.ndarray,
    rot_dim: int,
) -> np.ndarray:
    """Unwind split-half RoPE on ``[0, rot_dim)``, copying ``[rot_dim, head_dim)`` verbatim.

    Mirrors ``xeno_kv_rope_unwind_f32``. Exact inverse of ``rope_apply`` when
    ``cos_t[:half] == cos_t[half:rot_dim]`` and ``sin_t[:half] == sin_t[half:rot_dim]``.
    """
    rows, was_1d = _as_rows_f32(x, "x")
    c = np.ascontiguousarray(cos_t, dtype=np.float32)
    s = np.ascontiguousarray(sin_t, dtype=np.float32)
    _, head_dim = rows.shape
    if head_dim == 0 or not _is_int(rot_dim):
        raise ValueError(f"Invalid head_dim={head_dim} or rot_dim={rot_dim!r}")
    rd = int(rot_dim)
    if rd < 0 or rd > head_dim or (rd & 1) != 0:
        raise ValueError(f"rot_dim must be even in [0, {head_dim}], got {rd}")
    if c.ndim != 1 or s.ndim != 1 or c.shape[0] < rd or s.shape[0] < rd:
        raise ValueError(f"cos_t/sin_t must be 1D with length >= {rd}")
    out = rows.copy()
    if rd > 0:
        half = rd >> 1
        x0 = rows[:, :half]
        x1 = rows[:, half:rd]
        out[:, :half] = x0 * c[:half] + x1 * s[:half]
        out[:, half:rd] = x1 * c[half:rd] - x0 * s[half:rd]
    return out[0] if was_1d else out


def identity_a_restore(attn_out: np.ndarray, mu_v_kv: np.ndarray) -> np.ndarray:
    """Deferred Identity-A value carrier restore for GQA attention output.

    Mirrors ``xeno_kv_identity_a_restore_f32``: adds ``mu_v_kv[h // (n_q // n_kv)]``
    to ``attn_out[h]`` in FP32.

    Caveat: Identity A requires ``sum(alpha_j) == 1`` over the centered value set;
    it breaks when learned attention sinks absorb probability mass
    (``sum(alpha_j) == 1 - alpha_sink``).
    """
    out = np.ascontiguousarray(attn_out, dtype=np.float32).copy()
    mv = np.ascontiguousarray(mu_v_kv, dtype=np.float32)
    if out.ndim != 2 or mv.ndim != 2:
        raise ValueError("attn_out and mu_v_kv must be 2D arrays")
    n_q, head_dim = out.shape
    n_kv, mv_dim = mv.shape
    if n_q == 0 or n_kv == 0 or head_dim == 0 or mv_dim != head_dim:
        raise ValueError(f"Incompatible shapes attn_out={out.shape}, mu_v_kv={mv.shape}")
    if (n_q % n_kv) != 0:
        raise ValueError(f"n_q={n_q} must be divisible by n_kv={n_kv}")
    gqa = n_q // n_kv
    out += np.repeat(mv, gqa, axis=0)
    return out


# ============================================================================
# 4. Block-B Partial-RoPE Orthonormal FWHT + splitmix64 Rademacher Flips
# ============================================================================

def _splitmix64_step(state: int) -> Tuple[int, int]:
    st = (state + 0x9E3779B97F4A7C15) & _U64_MASK
    z = st
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _U64_MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _U64_MASK
    z = (z ^ (z >> 31)) & _U64_MASK
    return st, z


def _rademacher_sign_mask(n: int, seed: int) -> np.ndarray:
    """Return boolean sign-flip mask of length ``n`` matching ``xeno_rademacher_flip_f32``."""
    mask = np.zeros(n, dtype=np.uint32)
    st = seed & _U64_MASK
    i = 0
    while i < n:
        st, bits = _splitmix64_step(st)
        lim = 64 if (i + 64 <= n) else (n - i)
        for b in range(lim):
            if (bits >> b) & 1:
                mask[i + b] = np.uint32(0x80000000)
        i += lim
    return mask


def _apply_rademacher_blocks(blocks: np.ndarray, block_size: int, seed: int) -> np.ndarray:
    """Flip sign bit (XOR 0x80000000) per block using ``(seed ^ off) & 0xFFFFFFFFFFFFFFFF``."""
    # blocks shape: (n_rows, n_blocks, block_size), dtype float32
    _, n_blocks, _ = blocks.shape
    masks = np.stack(
        [_rademacher_sign_mask(block_size, (seed ^ (bi * block_size)) & _U64_MASK) for bi in range(n_blocks)],
        axis=0,
    )  # (n_blocks, block_size) uint32
    out_u32 = np.ascontiguousarray(blocks, dtype=np.float32).view(np.uint32) ^ masks[None, :, :]
    return out_u32.view(np.float32).copy()


def _fwht_blocks_f32(blocks: np.ndarray) -> np.ndarray:
    """Exact butterfly-order FP32 orthonormal FWHT matching ``xeno_fwht_inplace_f32``."""
    out = np.ascontiguousarray(blocks, dtype=np.float32).copy()
    n = out.shape[-1]
    h = 1
    while h < n:
        step = h << 1
        view = out.reshape(*out.shape[:-1], n // step, 2, h)
        a = view[..., 0, :].copy()
        b = view[..., 1, :]
        view[..., 0, :] = a + b
        view[..., 1, :] = a - b
        h = step
    inv_sqrt_n = np.float32(1.0) / np.sqrt(np.float32(n))
    out *= inv_sqrt_n
    return out


def _validate_block_rot(buf: np.ndarray, block_size: int, seed: int) -> Tuple[np.ndarray, bool, int, int]:
    rows, was_1d = _as_rows_f32(buf, "buf")
    n_rows, head_dim = rows.shape
    if n_rows == 0 or head_dim == 0:
        raise ValueError(f"buf must be non-empty, got shape {rows.shape}")
    if not _is_int(block_size) or not _is_power_of_two(int(block_size)):
        raise ValueError(f"block_size must be a positive power of 2, got {block_size!r}")
    bs = int(block_size)
    if (head_dim % bs) != 0:
        raise ValueError(f"head_dim={head_dim} must be divisible by block_size={bs}")
    sd = _validate_u64(seed, "seed")
    return rows, was_1d, bs, sd


def block_rot_fwd(buf: np.ndarray, block_size: int, seed: int = 0) -> np.ndarray:
    """Apply decoupled block-B Rademacher flip (if ``seed != 0``) then orthonormal FWHT.

    Matches ``xeno_kv_block_rot_fwd_f32`` byte-for-byte under ``-ffp-contract=off``.
    """
    rows, was_1d, bs, sd = _validate_block_rot(buf, block_size, seed)
    n_rows, head_dim = rows.shape
    blocks = rows.reshape(n_rows, head_dim // bs, bs)
    if sd != 0:
        blocks = _apply_rademacher_blocks(blocks, bs, sd)
    out = _fwht_blocks_f32(blocks).reshape(n_rows, head_dim)
    return out[0] if was_1d else out


def block_rot_inv(buf: np.ndarray, block_size: int, seed: int = 0) -> np.ndarray:
    """Apply inverse decoupled block-B orthonormal FWHT then Rademacher flip (if ``seed != 0``).

    Matches ``xeno_kv_block_rot_inv_f32`` byte-for-byte under ``-ffp-contract=off``.
    """
    rows, was_1d, bs, sd = _validate_block_rot(buf, block_size, seed)
    n_rows, head_dim = rows.shape
    blocks = rows.reshape(n_rows, head_dim // bs, bs)
    blocks = _fwht_blocks_f32(blocks)
    if sd != 0:
        blocks = _apply_rademacher_blocks(blocks, bs, sd)
    out = blocks.reshape(n_rows, head_dim)
    return out[0] if was_1d else out


# ============================================================================
# 4b. U(1) RoPE Prefix Gauge Shift (standard + rotated domain)
# ============================================================================

def shift_rope_prefix(
    rows: np.ndarray,
    rot_dim: int,
    rope_dim_full: int = 0,
    freq_base: float = 10000.0,
    delta_pos: int = 0,
) -> np.ndarray:
    """Shift split-half RoPE prefix ``[0, rot_dim)`` by ``+delta_pos`` in FP64 then cast to FP32.

    Suffix ``[rot_dim, head_dim)`` is copied bit-for-bit untouched. Supports proportional
    RoPE via ``rope_dim_full > rot_dim`` (``0`` defaults to ``rot_dim``). Mirrors
    ``xeno_kv_shift_rope_prefix_f32``.
    """
    arr, was_1d = _as_rows_f32(rows, "rows")
    n_rows, head_dim = arr.shape
    if head_dim == 0 or not _is_int(rot_dim):
        raise ValueError(f"Invalid head_dim={head_dim} or rot_dim={rot_dim!r}")
    rd = int(rot_dim)
    if rd < 0 or rd > head_dim or (rd & 1) != 0:
        raise ValueError(f"rot_dim must be even in [0, {head_dim}], got {rd}")
    if not _is_int(rope_dim_full) or int(rope_dim_full) < 0:
        raise ValueError(f"rope_dim_full must be a non-negative integer, got {rope_dim_full!r}")
    rdf = int(rope_dim_full)
    fb = float(freq_base)
    if not (fb > 0.0) or not math.isfinite(fb):
        raise ValueError(f"freq_base must be finite and > 0, got {freq_base!r}")
    if not _is_int(delta_pos):
        raise ValueError(f"delta_pos must be an integer, got {delta_pos!r}")
    dp = int(delta_pos)
    denom = rd if rdf == 0 else rdf
    if rd > 0 and denom < rd:
        raise ValueError(f"rope_dim_full={rdf} must be 0 or >= rot_dim={rd}")

    out = arr.copy()
    if n_rows == 0 or dp == 0 or rd == 0:
        return out[0] if was_1d else out

    half = rd >> 1
    inv_denom = -2.0 / float(denom)
    j = np.arange(half, dtype=np.float64)
    inv_freq = np.power(np.float64(fb), j * np.float64(inv_denom))
    theta = np.float64(dp) * inv_freq
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)

    x0 = arr[:, :half].astype(np.float64)
    x1 = arr[:, half:rd].astype(np.float64)
    out[:, :half] = (x0 * cos_t - x1 * sin_t).astype(np.float32)
    out[:, half:rd] = (x0 * sin_t + x1 * cos_t).astype(np.float32)
    return out[0] if was_1d else out


def shift_rope_prefix_rot(
    rows: np.ndarray,
    rot_dim: int,
    rope_dim_full: int = 0,
    freq_base: float = 10000.0,
    delta_pos: int = 0,
    rot_block: int = 0,
    rot_seed: int = 0,
) -> np.ndarray:
    """Rotated-domain U(1) RoPE prefix gauge shift matching ``xeno_kv_shift_rope_prefix_rot_f32``.

    When ``rot_block == 0``, delegates directly to ``shift_rope_prefix``. Otherwise unwinds
    the block-FWHT(+Rademacher) transform on ``[0, rot_dim)``, shifts in FP64->FP32, and
    re-applies the forward transform while leaving ``[rot_dim, head_dim)`` bit-exact.
    """
    if not _is_int(rot_block) or int(rot_block) < 0:
        raise ValueError(f"rot_block must be a non-negative integer, got {rot_block!r}")
    rb = int(rot_block)
    if rb == 0:
        return shift_rope_prefix(rows, rot_dim, rope_dim_full, freq_base, delta_pos)

    arr, was_1d = _as_rows_f32(rows, "rows")
    n_rows, head_dim = arr.shape
    if head_dim == 0 or not _is_int(rot_dim):
        raise ValueError(f"Invalid head_dim={head_dim} or rot_dim={rot_dim!r}")
    rd = int(rot_dim)
    if rd < 0 or rd > head_dim or (rd & 1) != 0:
        raise ValueError(f"rot_dim must be even in [0, {head_dim}], got {rd}")
    if not _is_power_of_two(rb) or (rd % rb) != 0:
        raise ValueError(f"rot_block={rb} must be a power of 2 dividing rot_dim={rd}")
    sd = _validate_u64(rot_seed, "rot_seed")
    if not _is_int(rope_dim_full) or int(rope_dim_full) < 0:
        raise ValueError(f"rope_dim_full must be a non-negative integer, got {rope_dim_full!r}")
    rdf = int(rope_dim_full)
    fb = float(freq_base)
    if not (fb > 0.0) or not math.isfinite(fb):
        raise ValueError(f"freq_base must be finite and > 0, got {freq_base!r}")
    if not _is_int(delta_pos):
        raise ValueError(f"delta_pos must be an integer, got {delta_pos!r}")
    dp = int(delta_pos)
    denom = rd if rdf == 0 else rdf
    if rd > 0 and denom < rd:
        raise ValueError(f"rope_dim_full={rdf} must be 0 or >= rot_dim={rd}")

    out = arr.copy()
    if n_rows == 0 or dp == 0 or rd == 0:
        return out[0] if was_1d else out

    prefix = arr[:, :rd].copy()
    prefix = block_rot_inv(prefix, rb, sd)
    prefix = shift_rope_prefix(prefix, rd, rdf, fb, dp)
    prefix = block_rot_fwd(prefix, rb, sd)
    out[:, :rd] = prefix
    return out[0] if was_1d else out


# ============================================================================
# 5. Q3-GAUSS (3.25 bpe, 26-byte XenoKvQ3Block per 64 float32 elements)
# ============================================================================

def q3_gauss_pack(x: np.ndarray) -> bytes:
    """Pack float32 values into 26-byte ``XenoKvQ3Block`` records (3.25 bpe).

    Uses sequential 64-step FP32 accumulation and exact ``xeno_h8_f32_to_f16`` scale
    encoding for byte-exact ``memcmp == 0`` parity vs C99 ``-ffp-contract=off``.
    """
    arr = np.ascontiguousarray(x, dtype=np.float32)
    if arr.ndim == 0 or (arr.shape[-1] % Q3_GROUP) != 0:
        raise ValueError(f"Last dimension must be a multiple of {Q3_GROUP}, got shape {arr.shape}")
    if arr.size == 0:
        return b""

    n_blocks = arr.size // Q3_GROUP
    blk_f32 = arr.reshape(n_blocks, Q3_GROUP)
    blk = np.where(np.isfinite(blk_f32), blk_f32, np.float32(0.0)).astype(np.float64)

    amax = np.max(np.abs(blk), axis=1)
    nz = amax > 0.0
    safe_amax = np.where(nz, amax, 1.0)
    inv_amax = np.where(nz, 1.0 / safe_amax, 0.0)
    u = blk * inv_amax[:, None]

    sum2 = np.zeros(n_blocks, dtype=np.float64)
    for j in range(Q3_GROUP):
        uj = u[:, j]
        sum2 = sum2 + (uj * uj)
    sigma_u = np.sqrt(sum2 * (1.0 / 64.0))
    sig_ok = sigma_u > 1e-12
    safe_sigma = np.where(sig_ok, sigma_u, 1.0)
    inv_su = np.where(sig_ok, 1.0 / safe_sigma, 0.0)

    z = u * inv_su[:, None]
    bounds_f64 = _Q3_BOUNDS.astype(np.float64)
    levels_f64 = _Q3_LEVELS.astype(np.float64)
    ge3 = z >= bounds_f64[3]
    ge5 = z >= bounds_f64[5]
    ge6 = z >= bounds_f64[6]
    ge4 = z >= bounds_f64[4]
    ge1 = z >= bounds_f64[1]
    ge2 = z >= bounds_f64[2]
    ge0 = z >= bounds_f64[0]
    q = np.where(
        nz[:, None],
        np.where(
            ge3,
            np.where(ge5, np.where(ge6, 7, 6), np.where(ge4, 5, 4)),
            np.where(ge1, np.where(ge2, 3, 2), np.where(ge0, 1, 0)),
        ),
        0,
    ).astype(np.uint8)

    lv = levels_f64[q]
    sxq_u = np.zeros(n_blocks, dtype=np.float64)
    sq2 = np.zeros(n_blocks, dtype=np.float64)
    for j in range(Q3_GROUP):
        lvj = lv[:, j]
        sxq_u = sxq_u + (u[:, j] * lvj)
        sq2 = sq2 + (lvj * lvj)

    sq2_ok = sq2 > 1e-12
    safe_sq2 = np.where(sq2_ok, sq2, 1.0)
    d_f64 = np.where(sq2_ok & nz, (sxq_u / safe_sq2) * amax, 0.0)
    d_f64 = np.clip(np.where(np.isfinite(d_f64), d_f64, 0.0), -65504.0, 65504.0)
    d = d_f64.astype(np.float32)
    d_f16 = f32_to_f16_bits(d)

    q_lo = (q.reshape(n_blocks, 16, 4) & np.uint8(3))
    ql = (
        q_lo[:, :, 0]
        | (q_lo[:, :, 1] << np.uint8(2))
        | (q_lo[:, :, 2] << np.uint8(4))
        | (q_lo[:, :, 3] << np.uint8(6))
    ).astype(np.uint8)

    q_hi = (q.reshape(n_blocks, 8, 8) >> np.uint8(2)) & np.uint8(1)
    qh = np.zeros((n_blocks, 8), dtype=np.uint8)
    for b in range(8):
        qh |= (q_hi[:, :, b] << np.uint8(b)).astype(np.uint8)

    out = np.empty((n_blocks, Q3_BLOCK_BYTES), dtype=np.uint8)
    out[:, 0:2] = d_f16.astype("<u2").view(np.uint8).reshape(n_blocks, 2)
    out[:, 2:18] = ql
    out[:, 18:26] = qh
    return out.tobytes()


def q3_gauss_unpack(
    data: Union[bytes, bytearray, memoryview],
    shape: Optional[Tuple[int, ...]] = None,
) -> np.ndarray:
    """Unpack 26-byte ``XenoKvQ3Block`` records into ``float32`` matching ``xeno_kv_q3_unpack_block_f32``."""
    raw = memoryview(data).cast("B")
    if (len(raw) % Q3_BLOCK_BYTES) != 0:
        raise ValueError(f"Q3-GAUSS buffer length must be a multiple of {Q3_BLOCK_BYTES}, got {len(raw)}")
    n_blocks = len(raw) // Q3_BLOCK_BYTES
    n_elems = n_blocks * Q3_GROUP
    if shape is not None:
        prod = 1
        for dim in shape:
            if not _is_int(dim) or int(dim) < 0:
                raise ValueError(f"Invalid shape {shape!r}")
            prod *= int(dim)
        if prod != n_elems:
            raise ValueError(f"shape {shape} has {prod} elems, expected {n_elems}")

    if n_blocks == 0:
        out = np.empty(0, dtype=np.float32)
        return out.reshape(shape) if shape is not None else out

    blk_u8 = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, Q3_BLOCK_BYTES)
    d_f16 = blk_u8[:, 0:2].copy().view("<u2").reshape(n_blocks)
    d = f16_bits_to_f32(d_f16)  # (n_blocks,) float32

    ql = blk_u8[:, 2:18]  # (n_blocks, 16)
    lo = np.empty((n_blocks, 16, 4), dtype=np.uint8)
    for k in range(4):
        lo[:, :, k] = (ql >> np.uint8(k * 2)) & np.uint8(3)
    lo = lo.reshape(n_blocks, Q3_GROUP)

    qh = blk_u8[:, 18:26]  # (n_blocks, 8)
    hi = np.empty((n_blocks, 8, 8), dtype=np.uint8)
    for b in range(8):
        hi[:, :, b] = (qh >> np.uint8(b)) & np.uint8(1)
    hi = hi.reshape(n_blocks, Q3_GROUP)

    idx = lo | (hi << np.uint8(2))
    out = (d[:, None] * _Q3_LEVELS[idx]).astype(np.float32, copy=False).reshape(n_elems)
    return out.reshape(shape) if shape is not None else out


# ============================================================================
# 5b. FP4 E2M1-G16 (4.50 bpe, 9-byte XenoKvFp4G16Block per 16 float32 elements)
# ============================================================================

def _build_e2m1_levels() -> np.ndarray:
    nibs = np.arange(16, dtype=np.uint32)
    m = nibs & np.uint32(7)
    mag = np.where(
        m <= np.uint32(1),
        m * np.uint32(0x3F000000),
        ((np.uint32(126) + (m >> np.uint32(1))) << np.uint32(23))
        | ((m & np.uint32(1)) << np.uint32(22)),
    ).astype(np.uint32)
    bits = (mag | ((nibs & np.uint32(8)) << np.uint32(28))).astype(np.uint32)
    return bits.view(np.float32).copy()


_E2M1_LEVELS = _build_e2m1_levels()
_E4M3_SCALE_LUT = (
    f16_bits_to_f32((np.arange(128, dtype=np.uint16) << np.uint16(7)))
    * np.float32(256.0)
).astype(np.float32, copy=False)


def e2m1_dequant(nib: Union[np.ndarray, int]) -> np.ndarray:
    """Dequantize 4-bit IEEE FP4 E2M1 nibbles matching ``xeno_kv_e2m1_dequant_f32``."""
    arr = np.asarray(nib, dtype=np.uint8) & np.uint8(0x0F)
    return _E2M1_LEVELS[arr].astype(np.float32, copy=True)


def e2m1_quant(x: Union[np.ndarray, float]) -> np.ndarray:
    """Quantize float32 values to 4-bit IEEE FP4 E2M1 nibbles matching ``xeno_kv_e2m1_quant_u8``."""
    arr = np.asarray(x, dtype=np.float32)
    a = np.abs(arr)
    m = np.where(
        a < np.float32(0.25),
        np.uint8(0),
        np.where(
            a < np.float32(0.75),
            np.uint8(1),
            np.where(
                a < np.float32(1.25),
                np.uint8(2),
                np.where(
                    a < np.float32(1.75),
                    np.uint8(3),
                    np.where(
                        a < np.float32(2.5),
                        np.uint8(4),
                        np.where(
                            a < np.float32(3.5),
                            np.uint8(5),
                            np.where(a < np.float32(5.0), np.uint8(6), np.uint8(7)),
                        ),
                    ),
                ),
            ),
        ),
    ).astype(np.uint8)
    sign = np.where(arr < np.float32(0.0), np.uint8(8), np.uint8(0))
    invalid = np.isnan(arr) | (arr == np.float32(0.0)) | (m == np.uint8(0))
    return np.where(invalid, np.uint8(0), sign | m).astype(np.uint8)


def e4m3_scale_unpack(code: Union[np.ndarray, int]) -> np.ndarray:
    """Unpack unsigned 7-bit E4M3 scale codes matching ``xeno_kv_e4m3_scale_unpack_f32``."""
    arr = np.asarray(code, dtype=np.uint8) & np.uint8(0x7F)
    return _E4M3_SCALE_LUT[arr].astype(np.float32, copy=True)


def e4m3_scale_pack(s: Union[np.ndarray, float]) -> np.ndarray:
    """Pack non-negative float32 scales to 7-bit E4M3 codes matching ``xeno_kv_e4m3_scale_pack_u8``."""
    arr = np.asarray(s, dtype=np.float32)
    flat = np.ascontiguousarray(arr).reshape(-1)
    idx = np.searchsorted(_E4M3_SCALE_LUT[1:], flat, side="left") + 1
    hi = np.minimum(idx, 127).astype(np.int64)
    lo = np.maximum(hi - 1, 1)
    v_lo = _E4M3_SCALE_LUT[lo]
    v_hi = _E4M3_SCALE_LUT[hi]
    pick_lo = (hi > 1) & ((flat - v_lo) <= (v_hi - flat))
    code = np.where(pick_lo, lo, hi).astype(np.uint8)
    code = np.where(hi == 1, np.uint8(1), code)
    code = np.where(np.isposinf(flat) | (flat >= np.float32(480.0)), np.uint8(127), code)
    code = np.where(np.isnan(flat) | (flat <= np.float32(0.0)), np.uint8(0), code)
    return code.reshape(arr.shape).astype(np.uint8, copy=False)


def e2m1_g16_pack(x: np.ndarray) -> bytes:
    """Pack float32 values into 9-byte ``XenoKvFp4G16Block`` records (4.50 bpe).

    Byte-for-byte identical to ``xeno_kv_fp4_g16_pack_block_f32`` under ``-ffp-contract=off``.
    """
    arr = np.ascontiguousarray(x, dtype=np.float32)
    if arr.ndim == 0 or (arr.shape[-1] % FP4_G16_GROUP) != 0:
        raise ValueError(
            f"Last dimension must be a multiple of {FP4_G16_GROUP}, got shape {arr.shape}"
        )
    if arr.size == 0:
        return b""

    n_blocks = arr.size // FP4_G16_GROUP
    blk = arr.reshape(n_blocks, FP4_G16_GROUP)
    abs_safe = np.where(np.isnan(blk), np.float32(0.0), np.abs(blk))
    amax = np.max(abs_safe, axis=1).astype(np.float32, copy=False)
    scale_code = e4m3_scale_pack(amax / np.float32(6.0))
    sc = _E4M3_SCALE_LUT[scale_code]
    sc_pos = sc > np.float32(0.0)
    safe_sc = np.where(sc_pos, sc, np.float32(1.0))
    inv = np.where(sc_pos, np.float32(1.0) / safe_sc, np.float32(0.0)).astype(np.float32, copy=False)

    nib = e2m1_quant(blk * inv[:, None])
    packed = ((nib[:, 0::2] & np.uint8(0x0F)) | ((nib[:, 1::2] & np.uint8(0x0F)) << np.uint8(4))).astype(np.uint8)

    out = np.empty((n_blocks, FP4_G16_BLOCK_BYTES), dtype=np.uint8)
    out[:, 0] = scale_code
    out[:, 1:FP4_G16_BLOCK_BYTES] = packed
    return out.tobytes()


def e2m1_g16_unpack(
    data: Union[bytes, bytearray, memoryview],
    shape: Optional[Tuple[int, ...]] = None,
) -> np.ndarray:
    """Unpack 9-byte ``XenoKvFp4G16Block`` records into ``float32`` matching C99."""
    raw = memoryview(data).cast("B")
    if (len(raw) % FP4_G16_BLOCK_BYTES) != 0:
        raise ValueError(
            f"FP4-E2M1-G16 buffer length must be a multiple of {FP4_G16_BLOCK_BYTES}, got {len(raw)}"
        )
    n_blocks = len(raw) // FP4_G16_BLOCK_BYTES
    n_elems = n_blocks * FP4_G16_GROUP
    if shape is not None:
        prod = 1
        for dim in shape:
            if not _is_int(dim) or int(dim) < 0:
                raise ValueError(f"Invalid shape {shape!r}")
            prod *= int(dim)
        if prod != n_elems:
            raise ValueError(f"shape {shape} has {prod} elems, expected {n_elems}")

    if n_blocks == 0:
        out = np.empty(0, dtype=np.float32)
        return out.reshape(shape) if shape is not None else out

    blk_u8 = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, FP4_G16_BLOCK_BYTES)
    sc = _E4M3_SCALE_LUT[blk_u8[:, 0] & np.uint8(0x7F)]
    packed = blk_u8[:, 1:FP4_G16_BLOCK_BYTES]
    nib = np.empty((n_blocks, FP4_G16_GROUP), dtype=np.uint8)
    nib[:, 0::2] = packed & np.uint8(0x0F)
    nib[:, 1::2] = (packed >> np.uint8(4)) & np.uint8(0x0F)
    out = (_E2M1_LEVELS[nib] * sc[:, None]).astype(np.float32, copy=False).reshape(n_elems)
    return out.reshape(shape) if shape is not None else out


# ============================================================================
# 6. Q4-SPEAR & Q2-SPEAR Round-Trip Helpers (core/xeno_spear_policy.h)
# ============================================================================

def _q4_spear_quant_core(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n_blocks = arr.size // Q3_GROUP
    blk = arr.reshape(n_blocks, Q3_GROUP)
    amax = np.max(np.abs(blk), axis=1)
    sc_f16 = f32_to_f16_bits(amax)
    sc = f16_bits_to_f32(sc_f16)
    sc_ok = sc > np.float32(1e-12)
    safe_sc = np.where(sc_ok, sc, np.float32(1.0))
    inv = np.where(sc_ok, np.float32(1.0) / safe_sc, np.float32(0.0))

    v = blk * inv[:, None]
    best_k = np.zeros(blk.shape, dtype=np.uint8)
    best_d = np.full(blk.shape, np.float32(1.0e30), dtype=np.float32)
    for k in range(16):
        d = np.abs(v - _SPEAR_Q4_GRID[k])
        better = d < best_d
        best_d = np.where(better, d, best_d)
        best_k = np.where(better, np.uint8(k), best_k)

    bad_in = (~np.isfinite(blk)) | (~np.isfinite(inv[:, None])) | (inv[:, None] <= np.float32(0.0))
    nib = np.where(
        bad_in,
        np.uint8(7),
        np.where(v <= np.float32(-1.0), np.uint8(0), np.where(v >= np.float32(1.0), np.uint8(15), best_k)),
    ).astype(np.uint8)
    return sc_f16, nib


def _q4_spear_pack(arr: np.ndarray) -> bytes:
    if arr.size == 0:
        return b""
    sc_f16, nib = _q4_spear_quant_core(arr)
    n_blocks = sc_f16.shape[0]
    packed = (nib[:, 0::2] | (nib[:, 1::2] << np.uint8(4))).astype(np.uint8)
    out = np.empty((n_blocks, _Q4_SPEAR_BLOCK_BYTES), dtype=np.uint8)
    out[:, 0:2] = sc_f16.astype("<u2").view(np.uint8).reshape(n_blocks, 2)
    out[:, 2:_Q4_SPEAR_BLOCK_BYTES] = packed
    return out.tobytes()


def _q4_spear_unpack(raw: memoryview, shape: Tuple[int, ...]) -> np.ndarray:
    if (len(raw) % _Q4_SPEAR_BLOCK_BYTES) != 0:
        raise ValueError(
            f"Q4-SPEAR buffer length must be a multiple of {_Q4_SPEAR_BLOCK_BYTES}, got {len(raw)}"
        )
    n_blocks = len(raw) // _Q4_SPEAR_BLOCK_BYTES
    n_elems = n_blocks * Q3_GROUP
    if int(np.prod(shape, dtype=np.int64)) != n_elems:
        raise ValueError(f"Q4-SPEAR shape {shape} does not match {n_elems} unpacked elements")
    if n_blocks == 0:
        return np.empty(shape, dtype=np.float32)
    blk_u8 = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, _Q4_SPEAR_BLOCK_BYTES)
    sc_f16 = blk_u8[:, 0:2].copy().view("<u2").reshape(n_blocks)
    sc = f16_bits_to_f32(sc_f16)
    packed = blk_u8[:, 2:_Q4_SPEAR_BLOCK_BYTES]
    nib = np.empty((n_blocks, Q3_GROUP), dtype=np.uint8)
    nib[:, 0::2] = packed & np.uint8(0x0F)
    nib[:, 1::2] = (packed >> np.uint8(4)) & np.uint8(0x0F)
    out = (sc[:, None] * _SPEAR_Q4_GRID[nib]).astype(np.float32, copy=False)
    return out.reshape(shape)


def _q2_spear_quant_core(arr: np.ndarray, lsq: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    n_blocks = arr.size // Q3_GROUP
    blk = arr.reshape(n_blocks, Q3_GROUP)
    s2 = np.zeros(n_blocks, dtype=np.float32)
    for j in range(Q3_GROUP):
        xj = blk[:, j]
        s2 = s2 + (xj * xj)
    rms = np.sqrt(s2 * np.float32(1.0 / 64.0))
    rms_ok = rms > np.float32(1e-12)
    safe_rms = np.where(rms_ok, rms, np.float32(1.0))
    inv = np.where(rms_ok, np.float32(1.0) / safe_rms, np.float32(0.0))

    v = blk * inv[:, None]
    bad_in = (~np.isfinite(blk)) | (~np.isfinite(inv[:, None])) | (inv[:, None] <= np.float32(0.0))
    q = np.where(
        bad_in,
        np.uint8(1),
        np.where(
            v < -_SPEAR_Q2_THR,
            np.uint8(0),
            np.where(v < np.float32(0.0), np.uint8(1), np.where(v < _SPEAR_Q2_THR, np.uint8(2), np.uint8(3))),
        ),
    ).astype(np.uint8)

    if not lsq:
        return f32_to_f16_bits(rms), q

    lv = _SPEAR_Q2_LEVELS[q]
    sxq = np.zeros(n_blocks, dtype=np.float32)
    sq2 = np.zeros(n_blocks, dtype=np.float32)
    for j in range(Q3_GROUP):
        lvj = lv[:, j]
        sxq = sxq + (blk[:, j] * lvj)
        sq2 = sq2 + (lvj * lvj)
    sq2_ok = sq2 > np.float32(1e-12)
    safe_sq2 = np.where(sq2_ok, sq2, np.float32(1.0))
    raw_d = np.where(sq2_ok, sxq / safe_sq2, np.float32(0.0)).astype(np.float32)
    return f32_to_f16_bits(raw_d), q


def _q2_spear_pack(arr: np.ndarray, lsq: bool = False) -> bytes:
    if arr.size == 0:
        return b""
    d_f16, q = _q2_spear_quant_core(arr, lsq=lsq)
    n_blocks = d_f16.shape[0]
    q4 = q.reshape(n_blocks, 16, 4)
    packed = (
        q4[:, :, 0]
        | (q4[:, :, 1] << np.uint8(2))
        | (q4[:, :, 2] << np.uint8(4))
        | (q4[:, :, 3] << np.uint8(6))
    ).astype(np.uint8)
    out = np.empty((n_blocks, _Q2_SPEAR_BLOCK_BYTES), dtype=np.uint8)
    out[:, 0:2] = d_f16.astype("<u2").view(np.uint8).reshape(n_blocks, 2)
    out[:, 2:_Q2_SPEAR_BLOCK_BYTES] = packed
    return out.tobytes()


def _q2_spear_unpack(raw: memoryview, shape: Tuple[int, ...]) -> np.ndarray:
    if (len(raw) % _Q2_SPEAR_BLOCK_BYTES) != 0:
        raise ValueError(
            f"Q2-SPEAR buffer length must be a multiple of {_Q2_SPEAR_BLOCK_BYTES}, got {len(raw)}"
        )
    n_blocks = len(raw) // _Q2_SPEAR_BLOCK_BYTES
    n_elems = n_blocks * Q3_GROUP
    if int(np.prod(shape, dtype=np.int64)) != n_elems:
        raise ValueError(f"Q2-SPEAR shape {shape} does not match {n_elems} unpacked elements")
    if n_blocks == 0:
        return np.empty(shape, dtype=np.float32)
    blk_u8 = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, _Q2_SPEAR_BLOCK_BYTES)
    d_f16 = blk_u8[:, 0:2].copy().view("<u2").reshape(n_blocks)
    d = f16_bits_to_f32(d_f16)
    packed = blk_u8[:, 2:_Q2_SPEAR_BLOCK_BYTES]
    q4 = np.empty((n_blocks, 16, 4), dtype=np.uint8)
    for k in range(4):
        q4[:, :, k] = (packed >> np.uint8(k * 2)) & np.uint8(3)
    q = q4.reshape(n_blocks, Q3_GROUP)
    out = (d[:, None] * _SPEAR_Q2_LEVELS[q]).astype(np.float32, copy=False)
    return out.reshape(shape)


def q4_spear_quant_dequant(x: np.ndarray) -> np.ndarray:
    """Round-trip ``float32`` blocks (G=64) through Q4-SPEAR matching ``xeno_kv_gauge_quant_dequant_f32``."""
    arr = np.ascontiguousarray(x, dtype=np.float32)
    if arr.ndim == 0 or (arr.shape[-1] % Q3_GROUP) != 0:
        raise ValueError(f"Last dimension must be a multiple of {Q3_GROUP}, got shape {arr.shape}")
    if arr.size == 0:
        return arr.copy()

    sc_f16, nib = _q4_spear_quant_core(arr)
    sc = f16_bits_to_f32(sc_f16)
    out = (sc[:, None] * _SPEAR_Q4_GRID[nib]).astype(np.float32)
    return out.reshape(arr.shape)


def q2_spear_quant_dequant(x: np.ndarray, lsq: bool = False) -> np.ndarray:
    """Round-trip ``float32`` blocks (G=64) through Q2-SPEAR (RMS or LSQ) matching C99."""
    arr = np.ascontiguousarray(x, dtype=np.float32)
    if arr.ndim == 0 or (arr.shape[-1] % Q3_GROUP) != 0:
        raise ValueError(f"Last dimension must be a multiple of {Q3_GROUP}, got shape {arr.shape}")
    if arr.size == 0:
        return arr.copy()

    d_f16, q = _q2_spear_quant_core(arr, lsq=lsq)
    d = f16_bits_to_f32(d_f16)
    out = (d[:, None] * _SPEAR_Q2_LEVELS[q]).astype(np.float32)
    return out.reshape(arr.shape)


# ============================================================================
# 7. Hostile-Input-Safe XGV1 Calibration Blob Format (CRC32C Verified)
# ============================================================================

@dataclass
class Xgv1Record:
    """Single layer entry in an ``XGV1`` calibration table."""

    layer_id: int
    n_kv: int
    head_dim: int
    mu_k: Optional[np.ndarray] = None
    mu_v: Optional[np.ndarray] = None


@dataclass
class Xgv1Table:
    """Parsed ``XGV1`` calibration table matching ``XenoXgv1Table``."""

    flags: int
    records: List[Xgv1Record]

    @property
    def n_records(self) -> int:
        return len(self.records)


def _check_finite_mu(arr: Optional[np.ndarray], n_kv: int, head_dim: int, name: str) -> bytes:
    if arr is None:
        raise ValueError(f"Missing {name} required by flags")
    f32 = np.ascontiguousarray(arr, dtype="<f4")
    expected = n_kv * head_dim
    if f32.size != expected:
        raise ValueError(f"{name} has {f32.size} elements, expected {expected} ({n_kv}x{head_dim})")
    if not bool(np.all(np.isfinite(f32))):
        raise ValueError(f"Non-finite (NaN/Inf) value in {name}")
    return f32.tobytes()


def xgv1_serialize(
    records: Union[Sequence[Xgv1Record], Xgv1Table],
    flags: Optional[int] = None,
) -> bytes:
    """Serialize records into the ``XGV1`` binary format (CRC32C-verified, little-endian).

    Mirrors ``xeno_xgv1_serialize`` byte-for-byte. Signed ``<i`` ``layer_id``,
    ``n_rec <= 4096``, ``1 <= n_kv, head_dim <= 16384``. Rejects unknown flags and
    non-finite values with ``ValueError``.
    """
    if isinstance(records, Xgv1Table):
        if flags is not None:
            raise ValueError("Pass flags=None when serializing an Xgv1Table")
        rec_list = records.records
        flg = records.flags
    else:
        rec_list = records
        if flags is None:
            has_k = any(r.mu_k is not None for r in rec_list)
            has_v = any(r.mu_v is not None for r in rec_list)
            flg = (XGV1_FLAG_K if has_k else 0) | (XGV1_FLAG_V if has_v else 0)
        else:
            flg = flags

    if not _is_int(flg):
        raise ValueError(f"flags must be an integer, got {type(flg).__name__}")
    flg_i = int(flg)
    if flg_i < 0 or (flg_i & ~(XGV1_FLAG_K | XGV1_FLAG_V)) != 0:
        raise ValueError(f"Unknown or invalid XGV1 flags: {flg_i:#x}")

    n_rec = len(rec_list)
    if n_rec > XGV1_MAX_RECORDS:
        raise ValueError(f"n_records={n_rec} exceeds XGV1_MAX_RECORDS={XGV1_MAX_RECORDS}")

    chunks: List[bytes] = []
    pay_len = 0
    for rec in rec_list:
        if not _is_int(rec.layer_id):
            raise ValueError(f"layer_id must be an integer, got {type(rec.layer_id).__name__}")
        lid = int(rec.layer_id)
        if lid < _INT32_MIN or lid > _INT32_MAX:
            raise ValueError(f"layer_id={lid} out of signed int32 range")
        if not _is_int(rec.n_kv) or not _is_int(rec.head_dim):
            raise ValueError("n_kv and head_dim must be integers")
        nkv = int(rec.n_kv)
        hd = int(rec.head_dim)
        if nkv <= 0 or nkv > XGV1_MAX_DIM or hd <= 0 or hd > XGV1_MAX_DIM:
            raise ValueError(
                f"n_kv={nkv} and head_dim={hd} must be in [1, {XGV1_MAX_DIM}]"
            )
        hdr = struct.pack("<iII", lid, nkv, hd)
        chunks.append(hdr)
        pay_len += XGV1_REC_HDR_SIZE
        if flg_i & XGV1_FLAG_K:
            kb = _check_finite_mu(rec.mu_k, nkv, hd, f"mu_k[layer={lid}]")
            chunks.append(kb)
            pay_len += len(kb)
        if flg_i & XGV1_FLAG_V:
            vb = _check_finite_mu(rec.mu_v, nkv, hd, f"mu_v[layer={lid}]")
            chunks.append(vb)
            pay_len += len(vb)
        if pay_len > 0xFFFFFFFF:
            raise ValueError("XGV1 payload exceeds uint32 length limit")

    payload = b"".join(chunks)
    pay_crc = crc32c(payload) if pay_len > 0 else 0
    header = struct.pack(
        "<IIIIII",
        XGV1_MAGIC,
        XGV1_VERSION,
        n_rec,
        flg_i,
        pay_len,
        pay_crc,
    )
    return header + payload


def xgv1_deserialize(data: Union[bytes, bytearray, memoryview]) -> Xgv1Table:
    """Parse and strictly validate an ``XGV1`` binary blob, mirroring ``xeno_xgv1_deserialize``.

    Rejects bad magic/version, unknown flags, oversized counts/dims, truncation,
    trailing bytes, CRC32C mismatches, and NaN/Inf floats with ``ValueError``.
    """
    mv = memoryview(data).cast("B")
    total_len = len(mv)
    if total_len < XGV1_HDR_SIZE:
        raise ValueError(f"XGV1 blob too short: {total_len} < {XGV1_HDR_SIZE}")

    magic, version, n_rec, flags, pay_len, pay_crc = struct.unpack_from("<IIIIII", mv, 0)
    if magic != XGV1_MAGIC or version != XGV1_VERSION:
        raise ValueError(f"Invalid XGV1 header: magic={magic:#x}, version={version}")
    if n_rec > XGV1_MAX_RECORDS:
        raise ValueError(f"n_records={n_rec} exceeds XGV1_MAX_RECORDS={XGV1_MAX_RECORDS}")
    if (flags & ~(XGV1_FLAG_K | XGV1_FLAG_V)) != 0:
        raise ValueError(f"Unknown XGV1 flags: {flags:#x}")
    if pay_len != total_len - XGV1_HDR_SIZE:
        raise ValueError(
            f"XGV1 payload length mismatch: header={pay_len}, actual={total_len - XGV1_HDR_SIZE}"
        )

    payload = mv[XGV1_HDR_SIZE:]
    got_crc = crc32c(payload) if pay_len > 0 else 0
    if got_crc != pay_crc:
        raise ValueError(f"XGV1 CRC32C mismatch: expected={pay_crc:#010x}, got={got_crc:#010x}")

    if n_rec == 0:
        if pay_len != 0:
            raise ValueError(f"XGV1 n_rec=0 must have pay_len=0, got {pay_len}")
        return Xgv1Table(flags=flags, records=[])

    records: List[Xgv1Record] = []
    off = XGV1_HDR_SIZE
    for _ in range(n_rec):
        if total_len - off < XGV1_REC_HDR_SIZE:
            raise ValueError("Truncated XGV1 record header")
        lid, nkv, hd = struct.unpack_from("<iII", mv, off)
        off += XGV1_REC_HDR_SIZE
        if nkv == 0 or hd == 0 or nkv > XGV1_MAX_DIM or hd > XGV1_MAX_DIM:
            raise ValueError(f"Invalid XGV1 record dims: n_kv={nkv}, head_dim={hd}")
        ne = nkv * hd
        fb = ne * 4

        mu_k: Optional[np.ndarray] = None
        if flags & XGV1_FLAG_K:
            if total_len - off < fb:
                raise ValueError("Truncated XGV1 mu_k payload")
            mu_k = np.frombuffer(mv[off : off + fb], dtype="<f4").astype(np.float32, copy=True)
            if not bool(np.all(np.isfinite(mu_k))):
                raise ValueError(f"Non-finite (NaN/Inf) value in mu_k[layer={lid}]")
            mu_k = mu_k.reshape(nkv, hd)
            off += fb

        mu_v: Optional[np.ndarray] = None
        if flags & XGV1_FLAG_V:
            if total_len - off < fb:
                raise ValueError("Truncated XGV1 mu_v payload")
            mu_v = np.frombuffer(mv[off : off + fb], dtype="<f4").astype(np.float32, copy=True)
            if not bool(np.all(np.isfinite(mu_v))):
                raise ValueError(f"Non-finite (NaN/Inf) value in mu_v[layer={lid}]")
            mu_v = mu_v.reshape(nkv, hd)
            off += fb

        records.append(Xgv1Record(layer_id=lid, n_kv=nkv, head_dim=hd, mu_k=mu_k, mu_v=mu_v))

    if off != total_len:
        raise ValueError(f"Trailing bytes in XGV1 payload: {total_len - off}")

    return Xgv1Table(flags=flags, records=records)


# ============================================================================
# 8. Tamper-Proof XGC1 KV Cartridge Format (CRC-32C + SHA-256) & Composition
# ============================================================================

_XGC1_ALLOWED_CODECS = (
    KvCodecId.FP16,
    KvCodecId.Q4_SPEAR,
    KvCodecId.Q3_GAUSS,
    KvCodecId.Q2_SPEAR,
    KvCodecId.Q2_SPEAR_LSQ,
    KvCodecId.FP4_E2M1_G16,
)

_XGC1_META_KEYS = frozenset(
    {
        "model_id",
        "n_layers",
        "n_kv",
        "head_dim",
        "rot_dim",
        "rope_dim_full",
        "rope_base",
        "rot_block",
        "rot_seed",
        "codec",
        "has_bos",
        "n_tokens",
        "layer_ids",
        "center_mu",
        "swa_window",
    }
)


@dataclass
class CartridgeMeta:
    """Metadata header describing an ``XGC1`` tamper-proof KV cartridge."""

    model_id: str
    n_layers: int
    n_kv: int
    head_dim: int
    rot_dim: int
    rope_dim_full: int
    rope_base: float
    rot_block: int
    rot_seed: int
    codec: KvCodecId
    has_bos: bool
    n_tokens: int
    layer_ids: Tuple[int, ...]
    center_mu: bool = True
    swa_window: int = 0


@dataclass
class CartridgeLayer:
    """Per-layer pre-RoPE K/V tensors (and optional cartridge-local FP32 means)."""

    layer_id: int
    k_pre: np.ndarray
    v: np.ndarray
    mu_k_pre: Optional[np.ndarray] = None
    mu_v: Optional[np.ndarray] = None


@dataclass
class ComposedCartridge:
    """Post-RoPE attention-space result of composing two ``XGC1`` cartridges."""

    meta: CartridgeMeta
    layers: List[Tuple[int, np.ndarray, np.ndarray]]
    delta_b: int
    skip_b_prefix: int
    swa_state: Optional[Any]


def _validate_cartridge_meta(meta: CartridgeMeta) -> CartridgeMeta:
    if not isinstance(meta, CartridgeMeta):
        raise ValueError(f"meta must be a CartridgeMeta, got {type(meta).__name__}")
    if not isinstance(meta.model_id, str) or len(meta.model_id.strip()) == 0:
        raise ValueError("model_id must be a non-empty string")
    if not _is_int(meta.n_layers) or int(meta.n_layers) < 1:
        raise ValueError(f"n_layers must be an integer >= 1, got {meta.n_layers!r}")
    if not _is_int(meta.n_kv) or int(meta.n_kv) < 1:
        raise ValueError(f"n_kv must be an integer >= 1, got {meta.n_kv!r}")
    if not _is_int(meta.head_dim) or int(meta.head_dim) < 1:
        raise ValueError(f"head_dim must be an integer >= 1, got {meta.head_dim!r}")
    if not _is_int(meta.n_tokens) or int(meta.n_tokens) < 1:
        raise ValueError(f"n_tokens must be an integer >= 1, got {meta.n_tokens!r}")

    n_layers = int(meta.n_layers)
    n_kv = int(meta.n_kv)
    head_dim = int(meta.head_dim)
    n_tokens = int(meta.n_tokens)

    if not _is_int(meta.rot_dim):
        raise ValueError(f"rot_dim must be an integer, got {meta.rot_dim!r}")
    rot_dim = int(meta.rot_dim)
    if rot_dim < 0 or rot_dim > head_dim or (rot_dim & 1) != 0:
        raise ValueError(f"rot_dim must be even in [0, {head_dim}], got {rot_dim}")

    if not _is_int(meta.rope_dim_full) or int(meta.rope_dim_full) < 0:
        raise ValueError(f"rope_dim_full must be an integer >= 0, got {meta.rope_dim_full!r}")
    rope_dim_full = int(meta.rope_dim_full)
    if rot_dim > 0 and rope_dim_full < rot_dim:
        raise ValueError(f"rope_dim_full={rope_dim_full} must be >= rot_dim={rot_dim} when rot_dim > 0")

    if isinstance(meta.rope_base, bool) or not isinstance(meta.rope_base, (int, float, np.integer, np.floating)):
        raise ValueError(f"rope_base must be a finite float > 0, got {meta.rope_base!r}")
    rope_base = float(meta.rope_base)
    if not math.isfinite(rope_base) or rope_base <= 0.0:
        raise ValueError(f"rope_base must be finite and > 0, got {meta.rope_base!r}")

    if not _is_int(meta.rot_block) or int(meta.rot_block) < 0:
        raise ValueError(f"rot_block must be an integer >= 0, got {meta.rot_block!r}")
    rot_block = int(meta.rot_block)
    rot_seed = _validate_u64(meta.rot_seed, "rot_seed")

    if not _is_int(meta.swa_window) or int(meta.swa_window) < 0:
        raise ValueError(f"swa_window must be an integer >= 0, got {meta.swa_window!r}")
    swa_window = int(meta.swa_window)

    if isinstance(meta.codec, bool) or not _is_int(meta.codec):
        raise ValueError(f"codec must be a valid KvCodecId, got {meta.codec!r}")
    try:
        codec = KvCodecId(int(meta.codec))
    except ValueError as exc:
        raise ValueError(f"Unknown XGC1 codec id: {meta.codec!r}") from exc
    if codec not in _XGC1_ALLOWED_CODECS:
        raise ValueError(f"Unsupported XGC1 codec: {codec.name} ({int(codec)})")

    if codec == KvCodecId.FP4_E2M1_G16:
        if (head_dim % FP4_G16_GROUP) != 0:
            raise ValueError(
                f"{codec.name} requires head_dim to be a multiple of {FP4_G16_GROUP}, got {head_dim}"
            )
        if rot_block > 0:
            if not _is_power_of_two(rot_block) or (head_dim % rot_block) != 0:
                raise ValueError(
                    f"rot_block={rot_block} must be a power of 2 dividing head_dim={head_dim}"
                )
    elif codec != KvCodecId.FP16:
        if (head_dim % Q3_GROUP) != 0:
            raise ValueError(
                f"{codec.name} requires head_dim to be a multiple of {Q3_GROUP}, got {head_dim}"
            )
        if rot_block > 0:
            if not _is_power_of_two(rot_block) or (head_dim % rot_block) != 0:
                raise ValueError(
                    f"rot_block={rot_block} must be a power of 2 dividing head_dim={head_dim}"
                )

    if not isinstance(meta.has_bos, bool):
        raise ValueError(f"has_bos must be a bool, got {type(meta.has_bos).__name__}")
    if not isinstance(meta.center_mu, bool):
        raise ValueError(f"center_mu must be a bool, got {type(meta.center_mu).__name__}")

    if not isinstance(meta.layer_ids, (tuple, list)):
        raise ValueError(f"layer_ids must be a tuple or list of ints, got {type(meta.layer_ids).__name__}")
    layer_ids_list: List[int] = []
    for lid in meta.layer_ids:
        if not _is_int(lid):
            raise ValueError(f"layer_id must be an integer, got {type(lid).__name__}")
        li = int(lid)
        if li < _INT32_MIN or li > _INT32_MAX:
            raise ValueError(f"layer_id={li} out of signed int32 range")
        layer_ids_list.append(li)
    if len(layer_ids_list) != n_layers:
        raise ValueError(f"len(layer_ids)={len(layer_ids_list)} must equal n_layers={n_layers}")
    if len(set(layer_ids_list)) != n_layers:
        raise ValueError(f"Duplicate entries in layer_ids: {layer_ids_list}")

    return CartridgeMeta(
        model_id=meta.model_id,
        n_layers=n_layers,
        n_kv=n_kv,
        head_dim=head_dim,
        rot_dim=rot_dim,
        rope_dim_full=rope_dim_full,
        rope_base=rope_base,
        rot_block=rot_block,
        rot_seed=rot_seed,
        codec=codec,
        has_bos=meta.has_bos,
        n_tokens=n_tokens,
        layer_ids=tuple(layer_ids_list),
        center_mu=meta.center_mu,
        swa_window=swa_window,
    )


def _xgc1_tensor_nbytes(n_elems: int, codec: KvCodecId) -> int:
    if codec == KvCodecId.FP16:
        return n_elems * 2
    if codec == KvCodecId.FP4_E2M1_G16:
        if (n_elems % FP4_G16_GROUP) != 0:
            raise ValueError(f"{codec.name} element count {n_elems} is not a multiple of {FP4_G16_GROUP}")
        return (n_elems // FP4_G16_GROUP) * FP4_G16_BLOCK_BYTES
    if (n_elems % Q3_GROUP) != 0:
        raise ValueError(f"{codec.name} element count {n_elems} is not a multiple of {Q3_GROUP}")
    n_blocks = n_elems // Q3_GROUP
    if codec == KvCodecId.Q3_GAUSS:
        return n_blocks * Q3_BLOCK_BYTES
    if codec == KvCodecId.Q4_SPEAR:
        return n_blocks * _Q4_SPEAR_BLOCK_BYTES
    if codec in (KvCodecId.Q2_SPEAR, KvCodecId.Q2_SPEAR_LSQ):
        return n_blocks * _Q2_SPEAR_BLOCK_BYTES
    raise ValueError(f"Unsupported XGC1 codec: {codec!r}")


def _xgc1_encode_tensor(arr: np.ndarray, codec: KvCodecId) -> bytes:
    if codec == KvCodecId.FP16:
        return f32_to_f16_bits(arr).astype("<u2", copy=False).tobytes()
    if codec == KvCodecId.FP4_E2M1_G16:
        return e2m1_g16_pack(arr)
    if codec == KvCodecId.Q3_GAUSS:
        return q3_gauss_pack(arr)
    if codec == KvCodecId.Q4_SPEAR:
        return _q4_spear_pack(arr)
    if codec == KvCodecId.Q2_SPEAR:
        return _q2_spear_pack(arr, lsq=False)
    if codec == KvCodecId.Q2_SPEAR_LSQ:
        return _q2_spear_pack(arr, lsq=True)
    raise ValueError(f"Unsupported XGC1 codec: {codec!r}")


def _xgc1_decode_tensor(raw: memoryview, shape: Tuple[int, ...], codec: KvCodecId) -> np.ndarray:
    if codec == KvCodecId.FP16:
        n_elems = int(np.prod(shape, dtype=np.int64))
        if len(raw) != n_elems * 2:
            raise ValueError(f"FP16 buffer length mismatch: expected {n_elems * 2}, got {len(raw)}")
        half_u16 = np.frombuffer(raw, dtype="<u2").copy()
        return f16_bits_to_f32(half_u16).reshape(shape)
    if codec == KvCodecId.FP4_E2M1_G16:
        return e2m1_g16_unpack(raw, shape=shape)
    if codec == KvCodecId.Q3_GAUSS:
        return q3_gauss_unpack(raw, shape=shape)
    if codec == KvCodecId.Q4_SPEAR:
        return _q4_spear_unpack(raw, shape=shape)
    if codec in (KvCodecId.Q2_SPEAR, KvCodecId.Q2_SPEAR_LSQ):
        return _q2_spear_unpack(raw, shape=shape)
    raise ValueError(f"Unsupported XGC1 codec: {codec!r}")


def _xgc1_meta_to_json(meta: CartridgeMeta) -> bytes:
    obj = {
        "center_mu": meta.center_mu,
        "codec": int(meta.codec),
        "has_bos": meta.has_bos,
        "head_dim": meta.head_dim,
        "layer_ids": list(meta.layer_ids),
        "model_id": meta.model_id,
        "n_kv": meta.n_kv,
        "n_layers": meta.n_layers,
        "n_tokens": meta.n_tokens,
        "rope_base": meta.rope_base,
        "rope_dim_full": meta.rope_dim_full,
        "rot_block": meta.rot_block,
        "rot_dim": meta.rot_dim,
        "rot_seed": meta.rot_seed,
        "swa_window": meta.swa_window,
    }
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _xgc1_parse_meta_json(meta_bytes: memoryview) -> CartridgeMeta:
    def _reject_const(token: str) -> Any:
        raise ValueError(f"Invalid non-finite JSON constant in XGC1 metadata: {token!r}")

    try:
        text = bytes(meta_bytes).decode("utf-8")
        obj = json.loads(text, parse_constant=_reject_const)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"Malformed XGC1 metadata JSON: {exc}") from exc

    if not isinstance(obj, dict):
        raise ValueError("XGC1 metadata JSON must be an object")
    keys = set(obj.keys())
    if keys != _XGC1_META_KEYS:
        missing = sorted(_XGC1_META_KEYS - keys)
        extra = sorted(keys - _XGC1_META_KEYS)
        raise ValueError(f"XGC1 metadata keys mismatch: missing={missing}, extra={extra}")

    int_fields = (
        "n_layers",
        "n_kv",
        "head_dim",
        "rot_dim",
        "rope_dim_full",
        "rot_block",
        "rot_seed",
        "codec",
        "n_tokens",
        "swa_window",
    )
    for k in int_fields:
        if type(obj[k]) is not int:
            raise ValueError(f"XGC1 metadata field {k!r} must be an int, got {type(obj[k]).__name__}")
    for k in ("has_bos", "center_mu"):
        if type(obj[k]) is not bool:
            raise ValueError(f"XGC1 metadata field {k!r} must be a bool, got {type(obj[k]).__name__}")
    if type(obj["model_id"]) is not str:
        raise ValueError(f"XGC1 metadata field 'model_id' must be a str, got {type(obj['model_id']).__name__}")
    if type(obj["rope_base"]) not in (int, float):
        raise ValueError(
            f"XGC1 metadata field 'rope_base' must be a number, got {type(obj['rope_base']).__name__}"
        )
    if not isinstance(obj["layer_ids"], list) or not all(type(x) is int for x in obj["layer_ids"]):
        raise ValueError("XGC1 metadata field 'layer_ids' must be a list of ints")

    meta = CartridgeMeta(
        model_id=obj["model_id"],
        n_layers=obj["n_layers"],
        n_kv=obj["n_kv"],
        head_dim=obj["head_dim"],
        rot_dim=obj["rot_dim"],
        rope_dim_full=obj["rope_dim_full"],
        rope_base=float(obj["rope_base"]),
        rot_block=obj["rot_block"],
        rot_seed=obj["rot_seed"],
        codec=obj["codec"],  # validated and normalized to KvCodecId below
        has_bos=obj["has_bos"],
        n_tokens=obj["n_tokens"],
        layer_ids=tuple(obj["layer_ids"]),
        center_mu=obj["center_mu"],
        swa_window=obj["swa_window"],
    )
    return _validate_cartridge_meta(meta)


def _validate_cartridge_layers(
    meta: CartridgeMeta, layers: Sequence[CartridgeLayer]
) -> List[Tuple[int, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]]:
    if not isinstance(layers, (list, tuple)):
        raise ValueError(f"layers must be a sequence of CartridgeLayer, got {type(layers).__name__}")
    if len(layers) != meta.n_layers:
        raise ValueError(f"len(layers)={len(layers)} must equal meta.n_layers={meta.n_layers}")

    seen_ids: List[int] = []
    expected_kv_shape = (meta.n_kv, meta.n_tokens, meta.head_dim)
    expected_mu_shape = (meta.n_kv, meta.head_dim)
    checked: List[Tuple[int, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]] = []
    for layer in layers:
        if not isinstance(layer, CartridgeLayer):
            raise ValueError(f"Each layer must be a CartridgeLayer, got {type(layer).__name__}")
        if not _is_int(layer.layer_id):
            raise ValueError(f"layer.layer_id must be an int, got {type(layer.layer_id).__name__}")
        lid = int(layer.layer_id)
        seen_ids.append(lid)

        if layer.k_pre is None or layer.v is None:
            raise ValueError(f"Layer {lid} is missing k_pre or v")
        k_pre = np.ascontiguousarray(layer.k_pre, dtype=np.float32)
        v = np.ascontiguousarray(layer.v, dtype=np.float32)
        if k_pre.shape != expected_kv_shape or v.shape != expected_kv_shape:
            raise ValueError(
                f"Layer {lid} k_pre/v must have shape {expected_kv_shape}, got {k_pre.shape} and {v.shape}"
            )
        if not bool(np.all(np.isfinite(k_pre))) or not bool(np.all(np.isfinite(v))):
            raise ValueError(f"Non-finite (NaN/Inf) value in layer {lid} k_pre or v")

        mu_k: Optional[np.ndarray] = None
        mu_v: Optional[np.ndarray] = None
        if meta.center_mu:
            if layer.mu_k_pre is None:
                mu_k = np.mean(k_pre.astype(np.float64), axis=1).astype(np.float32)
            else:
                mu_k = np.ascontiguousarray(layer.mu_k_pre, dtype=np.float32)
                if mu_k.shape != expected_mu_shape:
                    raise ValueError(
                        f"Layer {lid} mu_k_pre must have shape {expected_mu_shape}, got {mu_k.shape}"
                    )
            if layer.mu_v is None:
                mu_v = np.mean(v.astype(np.float64), axis=1).astype(np.float32)
            else:
                mu_v = np.ascontiguousarray(layer.mu_v, dtype=np.float32)
                if mu_v.shape != expected_mu_shape:
                    raise ValueError(
                        f"Layer {lid} mu_v must have shape {expected_mu_shape}, got {mu_v.shape}"
                    )
            if not bool(np.all(np.isfinite(mu_k))) or not bool(np.all(np.isfinite(mu_v))):
                raise ValueError(f"Non-finite (NaN/Inf) value in layer {lid} mu_k_pre or mu_v")

        checked.append((lid, k_pre, v, mu_k, mu_v))

    if tuple(seen_ids) != meta.layer_ids:
        raise ValueError(f"Layer id order {tuple(seen_ids)} does not match meta.layer_ids {meta.layer_ids}")
    return checked


def pack_cartridge(meta: CartridgeMeta, layers: Sequence[CartridgeLayer]) -> bytes:
    """Serialize pre-RoPE KV tensors into the tamper-proof ``XGC1`` binary format.

    Binary layout (little-endian):

    - Header (56 bytes, ``<IIIIII32s``):
      ``magic=0x31434758 ("XGC1")``, ``version=1``, ``flags``
      (bit 0 ``XGC1_FLAG_CENTER_MU``, bit 1 ``XGC1_FLAG_HAS_BOS``),
      ``meta_len``, ``payload_len``, ``crc32c_val``, ``sha256_digest``.
      Both ``crc32c_val`` and ``sha256_digest`` cover
      ``struct.pack("<IIIII", magic, version, flags, meta_len, payload_len) + meta_bytes + payload_bytes``.
    - Metadata (``meta_len`` bytes): canonical UTF-8 JSON
      (``sort_keys=True, separators=(",", ":")``) containing all ``CartridgeMeta`` fields.
    - Payload (``payload_len`` bytes): for each layer in ``meta.layer_ids`` order:
      - If ``center_mu`` is True: ``mu_k_pre`` then ``mu_v`` as ``<f4`` (``[n_kv, head_dim]``).
      - Encoded ``k_work`` then ``v_work`` (``[n_kv, n_tokens, head_dim]``):
        - ``FP16``: 2 B/elem (``<u2`` via ``f32_to_f16_bits``); ``block_rot_fwd`` is NOT applied.
        - ``Q4_SPEAR``: 34 B / 64 elems (``<u2`` FP16 amax scale + 32 B packed 4-bit nibbles, 4.25 bpe).
        - ``Q3_GAUSS``: 26 B / 64 elems (``XenoKvQ3Block`` via ``q3_gauss_pack``, 3.25 bpe).
        - ``Q2_SPEAR`` / ``Q2_SPEAR_LSQ``: 18 B / 64 elems (``<u2`` FP16 scale + 16 B packed 4x2-bit codes, 2.25 bpe).
      For quantized codecs with ``rot_block > 0``, ``block_rot_fwd`` is applied before encoding
      and ``block_rot_inv`` is applied on unpack.
    """
    m = _validate_cartridge_meta(meta)
    checked_layers = _validate_cartridge_layers(m, layers)

    flags = (XGC1_FLAG_CENTER_MU if m.center_mu else 0) | (XGC1_FLAG_HAS_BOS if m.has_bos else 0)
    meta_bytes = _xgc1_meta_to_json(m)
    if len(meta_bytes) > 0xFFFFFFFF:
        raise ValueError("XGC1 metadata exceeds uint32 length limit")

    apply_rot = m.codec != KvCodecId.FP16 and m.rot_block > 0
    chunks: List[bytes] = []
    payload_len = 0
    n_rows = m.n_kv * m.n_tokens

    for lid, k_pre, v, mu_k, mu_v in checked_layers:
        if m.center_mu:
            assert mu_k is not None and mu_v is not None
            chunks.append(mu_k.astype("<f4", copy=False).tobytes())
            chunks.append(mu_v.astype("<f4", copy=False).tobytes())
            payload_len += (mu_k.size + mu_v.size) * 4
            k_work = k_pre - mu_k[:, None, :]
            v_work = v - mu_v[:, None, :]
        else:
            k_work = k_pre
            v_work = v

        if not bool(np.all(np.isfinite(k_work))) or not bool(np.all(np.isfinite(v_work))):
            raise ValueError(f"Non-finite (NaN/Inf) value after centering layer {lid}")

        if apply_rot:
            k_work = block_rot_fwd(k_work.reshape(n_rows, m.head_dim), m.rot_block, m.rot_seed)
            v_work = block_rot_fwd(v_work.reshape(n_rows, m.head_dim), m.rot_block, m.rot_seed)
            if not bool(np.all(np.isfinite(k_work))) or not bool(np.all(np.isfinite(v_work))):
                raise ValueError(f"Non-finite (NaN/Inf) value after block rotation in layer {lid}")
        else:
            k_work = k_work.reshape(n_rows, m.head_dim)
            v_work = v_work.reshape(n_rows, m.head_dim)

        kb = _xgc1_encode_tensor(k_work, m.codec)
        vb = _xgc1_encode_tensor(v_work, m.codec)
        chunks.append(kb)
        chunks.append(vb)
        payload_len += len(kb) + len(vb)
        if payload_len > 0xFFFFFFFF:
            raise ValueError("XGC1 payload exceeds uint32 length limit")

    payload_bytes = b"".join(chunks)
    prefix = struct.pack(_XGC1_PREFIX_FMT, XGC1_MAGIC, XGC1_VERSION, flags, len(meta_bytes), payload_len)
    crc_val = crc32c(payload_bytes, crc32c(meta_bytes, crc32c(prefix)))
    hasher = hashlib.sha256()
    hasher.update(prefix)
    hasher.update(meta_bytes)
    hasher.update(payload_bytes)
    sha_digest = hasher.digest()
    header = struct.pack(
        _XGC1_HDR_FMT,
        XGC1_MAGIC,
        XGC1_VERSION,
        flags,
        len(meta_bytes),
        payload_len,
        crc_val,
        sha_digest,
    )
    return header + meta_bytes + payload_bytes


def unpack_cartridge(
    data: Union[bytes, bytearray, memoryview],
) -> Tuple[CartridgeMeta, List[CartridgeLayer]]:
    """Verify and unpack a tamper-proof ``XGC1`` binary cartridge.

    Verifies length, magic, version, flags, Castagnoli CRC-32C, AND SHA-256 over
    ``header[0:20] + meta_bytes + payload_bytes`` BEFORE parsing JSON metadata or
    decoding any tensor bytes. Raises ``ValueError`` on any corruption or tampering.
    """
    mv = memoryview(data).cast("B")
    total_len = len(mv)
    if total_len < XGC1_HDR_SIZE:
        raise ValueError(f"XGC1 blob too short: {total_len} < {XGC1_HDR_SIZE}")

    magic, version, flags, meta_len, payload_len, crc_val, sha_digest = struct.unpack_from(
        _XGC1_HDR_FMT, mv, 0
    )
    if magic != XGC1_MAGIC or version != XGC1_VERSION:
        raise ValueError(f"Invalid XGC1 header: magic={magic:#x}, version={version}")
    if (flags & ~XGC1_KNOWN_FLAGS) != 0:
        raise ValueError(f"Unknown XGC1 flags: {flags:#x}")

    expected_total = XGC1_HDR_SIZE + meta_len + payload_len
    if total_len != expected_total:
        raise ValueError(f"XGC1 length mismatch: header expects {expected_total}, got {total_len}")

    prefix = mv[:_XGC1_PREFIX_SIZE]
    meta_end = XGC1_HDR_SIZE + meta_len
    meta_mv = mv[XGC1_HDR_SIZE:meta_end]
    pay_mv = mv[meta_end:]

    got_crc = crc32c(pay_mv, crc32c(meta_mv, crc32c(prefix)))
    if got_crc != crc_val:
        raise ValueError(f"XGC1 CRC32C mismatch: expected={crc_val:#010x}, got={got_crc:#010x}")

    hasher = hashlib.sha256()
    hasher.update(prefix)
    hasher.update(meta_mv)
    hasher.update(pay_mv)
    got_sha = hasher.digest()
    if not hmac.compare_digest(got_sha, sha_digest):
        raise ValueError("XGC1 SHA-256 digest mismatch")

    meta = _xgc1_parse_meta_json(meta_mv)
    expected_flags = (XGC1_FLAG_CENTER_MU if meta.center_mu else 0) | (
        XGC1_FLAG_HAS_BOS if meta.has_bos else 0
    )
    if flags != expected_flags:
        raise ValueError(f"XGC1 header flags {flags:#x} disagree with metadata flags {expected_flags:#x}")

    n_kv = meta.n_kv
    n_tokens = meta.n_tokens
    head_dim = meta.head_dim
    n_rows = n_kv * n_tokens
    n_elems = n_rows * head_dim
    mu_nbytes = (n_kv * head_dim * 4) if meta.center_mu else 0
    ten_nbytes = _xgc1_tensor_nbytes(n_elems, meta.codec)
    expected_pay_len = meta.n_layers * (2 * mu_nbytes + 2 * ten_nbytes)
    if payload_len != expected_pay_len:
        raise ValueError(
            f"XGC1 payload length mismatch: header={payload_len}, metadata requires {expected_pay_len}"
        )

    apply_rot = meta.codec != KvCodecId.FP16 and meta.rot_block > 0
    kv_shape = (n_kv, n_tokens, head_dim)
    mu_shape = (n_kv, head_dim)
    off = 0
    layers: List[CartridgeLayer] = []

    for lid in meta.layer_ids:
        mu_k: Optional[np.ndarray] = None
        mu_v: Optional[np.ndarray] = None
        if meta.center_mu:
            mu_k = np.frombuffer(pay_mv[off : off + mu_nbytes], dtype="<f4").astype(np.float32, copy=True)
            off += mu_nbytes
            mu_v = np.frombuffer(pay_mv[off : off + mu_nbytes], dtype="<f4").astype(np.float32, copy=True)
            off += mu_nbytes
            if not bool(np.all(np.isfinite(mu_k))) or not bool(np.all(np.isfinite(mu_v))):
                raise ValueError(f"Non-finite (NaN/Inf) value in decoded mu for layer {lid}")
            mu_k = mu_k.reshape(mu_shape)
            mu_v = mu_v.reshape(mu_shape)

        k_dec = _xgc1_decode_tensor(pay_mv[off : off + ten_nbytes], (n_rows, head_dim), meta.codec)
        off += ten_nbytes
        v_dec = _xgc1_decode_tensor(pay_mv[off : off + ten_nbytes], (n_rows, head_dim), meta.codec)
        off += ten_nbytes
        if not bool(np.all(np.isfinite(k_dec))) or not bool(np.all(np.isfinite(v_dec))):
            raise ValueError(f"Non-finite (NaN/Inf) value in decoded tensor for layer {lid}")

        if apply_rot:
            k_dec = block_rot_inv(k_dec, meta.rot_block, meta.rot_seed)
            v_dec = block_rot_inv(v_dec, meta.rot_block, meta.rot_seed)

        k_pre = k_dec.reshape(kv_shape)
        v_out = v_dec.reshape(kv_shape)
        if meta.center_mu:
            assert mu_k is not None and mu_v is not None
            k_pre = (k_pre + mu_k[:, None, :]).astype(np.float32, copy=False)
            v_out = (v_out + mu_v[:, None, :]).astype(np.float32, copy=False)
            if not bool(np.all(np.isfinite(k_pre))) or not bool(np.all(np.isfinite(v_out))):
                raise ValueError(f"Non-finite (NaN/Inf) value after restoring mu for layer {lid}")

        layers.append(CartridgeLayer(layer_id=lid, k_pre=k_pre, v=v_out, mu_k_pre=mu_k, mu_v=mu_v))

    if off != payload_len:
        raise ValueError(f"Unexpected trailing bytes in XGC1 payload: {payload_len - off}")

    return meta, layers


def _rope_cos_sin_for_pos(
    pos: int, rot_dim: int, rope_base: float, rope_dim_full: int
) -> Tuple[np.ndarray, np.ndarray]:
    half = rot_dim >> 1
    denom = rot_dim if rope_dim_full == 0 else rope_dim_full
    j = np.arange(half, dtype=np.float64)
    inv_freq = np.power(np.float64(rope_base), j * (np.float64(-2.0) / np.float64(denom)))
    theta = np.float64(pos) * inv_freq
    c = np.cos(theta).astype(np.float32)
    s = np.sin(theta).astype(np.float32)
    return np.concatenate([c, c]), np.concatenate([s, s])


def _resolve_cartridge_input(
    cart: Union[bytes, bytearray, memoryview, Tuple[CartridgeMeta, Sequence[CartridgeLayer]]],
    label: str,
) -> Tuple[CartridgeMeta, List[Tuple[int, np.ndarray, np.ndarray]]]:
    if isinstance(cart, (bytes, bytearray, memoryview)):
        meta, layers = unpack_cartridge(cart)
        return meta, [(l.layer_id, l.k_pre, l.v) for l in layers]
    if isinstance(cart, tuple) and len(cart) == 2:
        meta_raw, layers_raw = cart
        meta = _validate_cartridge_meta(meta_raw)
        checked = _validate_cartridge_layers(meta, layers_raw)
        return meta, [(lid, k_pre, v) for lid, k_pre, v, _, _ in checked]
    raise ValueError(f"{label} must be XGC1 bytes or a (CartridgeMeta, Sequence[CartridgeLayer]) tuple")


def compose_cartridges(
    cart_a: Union[bytes, bytearray, memoryview, Tuple[CartridgeMeta, Sequence[CartridgeLayer]]],
    cart_b: Union[bytes, bytearray, memoryview, Tuple[CartridgeMeta, Sequence[CartridgeLayer]]],
    *,
    skip_b_prefix: Optional[int] = None,
    swa_policy: str = "clear",
    swa_b: Optional[Any] = None,
) -> ComposedCartridge:
    """Compose two ``XGC1`` cartridges into contiguous post-RoPE attention space.

    Applies ``rope_apply`` at ``[0 .. n_a - 1]`` for cartridge A, applies ``rope_apply``
    at ``[skip_b_prefix .. n_b - 1]`` for cartridge B followed by ``shift_rope_prefix``
    by ``delta_b = n_a - skip_b_prefix``, and enforces explicit SWA policy handling:
    ``"clear"`` always yields ``swa_state=None``; ``"keep_b_tail"`` requires and returns
    ``swa_b``.
    """
    meta_a, layers_a = _resolve_cartridge_input(cart_a, "cart_a")
    meta_b, layers_b = _resolve_cartridge_input(cart_b, "cart_b")

    if meta_a.model_id != meta_b.model_id:
        raise ValueError(f"model_id mismatch: {meta_a.model_id!r} != {meta_b.model_id!r}")
    if meta_a.layer_ids != meta_b.layer_ids:
        raise ValueError(f"layer_ids mismatch: {meta_a.layer_ids} != {meta_b.layer_ids}")
    if meta_a.n_kv != meta_b.n_kv:
        raise ValueError(f"n_kv mismatch: {meta_a.n_kv} != {meta_b.n_kv}")
    if meta_a.head_dim != meta_b.head_dim:
        raise ValueError(f"head_dim mismatch: {meta_a.head_dim} != {meta_b.head_dim}")
    if meta_a.rot_dim != meta_b.rot_dim:
        raise ValueError(f"rot_dim mismatch: {meta_a.rot_dim} != {meta_b.rot_dim}")
    if meta_a.rope_dim_full != meta_b.rope_dim_full:
        raise ValueError(f"rope_dim_full mismatch: {meta_a.rope_dim_full} != {meta_b.rope_dim_full}")
    if float(meta_a.rope_base) != float(meta_b.rope_base):
        raise ValueError(f"rope_base mismatch: {meta_a.rope_base!r} != {meta_b.rope_base!r}")

    if skip_b_prefix is None:
        skip = 1 if meta_b.has_bos else 0
    else:
        if not _is_int(skip_b_prefix):
            raise ValueError(f"skip_b_prefix must be an integer, got {type(skip_b_prefix).__name__}")
        skip = int(skip_b_prefix)
    if skip < 0 or skip >= meta_b.n_tokens:
        raise ValueError(f"skip_b_prefix={skip} must be in [0, {meta_b.n_tokens - 1}]")

    if swa_policy not in ("clear", "keep_b_tail"):
        raise ValueError(f"Invalid swa_policy={swa_policy!r}; expected 'clear' or 'keep_b_tail'")
    if swa_policy == "clear":
        out_swa: Optional[Any] = None
    else:
        if swa_b is None:
            raise ValueError("swa_policy='keep_b_tail' requires a non-None swa_b")
        out_swa = swa_b

    n_a = meta_a.n_tokens
    n_b_keep = meta_b.n_tokens - skip
    delta_b = n_a - skip
    n_kv = meta_a.n_kv
    head_dim = meta_a.head_dim
    rot_dim = meta_a.rot_dim
    rope_dim_full = meta_a.rope_dim_full
    rope_base = meta_a.rope_base

    if rot_dim > 0:
        cos_sin_a = [_rope_cos_sin_for_pos(p, rot_dim, rope_base, rope_dim_full) for p in range(n_a)]
        cos_sin_b = [
            _rope_cos_sin_for_pos(skip + i, rot_dim, rope_base, rope_dim_full) for i in range(n_b_keep)
        ]
    else:
        cos_sin_a = []
        cos_sin_b = []

    composed_layers: List[Tuple[int, np.ndarray, np.ndarray]] = []
    for (lid, k_a_pre, v_a), (_, k_b_pre, v_b) in zip(layers_a, layers_b):
        k_b_slice = k_b_pre[:, skip:, :]
        v_b_slice = v_b[:, skip:, :]
        if rot_dim > 0:
            k_a_post = np.empty_like(k_a_pre, dtype=np.float32)
            for t, (c_t, s_t) in enumerate(cos_sin_a):
                k_a_post[:, t, :] = rope_apply(k_a_pre[:, t, :], c_t, s_t, rot_dim)

            k_b_post = np.empty_like(k_b_slice, dtype=np.float32)
            for i, (c_t, s_t) in enumerate(cos_sin_b):
                k_b_post[:, i, :] = rope_apply(k_b_slice[:, i, :], c_t, s_t, rot_dim)

            k_b_shifted = shift_rope_prefix(
                k_b_post.reshape(n_kv * n_b_keep, head_dim),
                rot_dim=rot_dim,
                rope_dim_full=rope_dim_full,
                freq_base=rope_base,
                delta_pos=delta_b,
            ).reshape(n_kv, n_b_keep, head_dim)
        else:
            k_a_post = k_a_pre.astype(np.float32, copy=True)
            k_b_shifted = k_b_slice.astype(np.float32, copy=True)

        k_cat = np.concatenate([k_a_post, k_b_shifted], axis=1).astype(np.float32, copy=False)
        v_cat = np.concatenate([v_a, v_b_slice], axis=1).astype(np.float32, copy=False)
        composed_layers.append((lid, k_cat, v_cat))

    out_meta = CartridgeMeta(
        model_id=meta_a.model_id,
        n_layers=meta_a.n_layers,
        n_kv=n_kv,
        head_dim=head_dim,
        rot_dim=rot_dim,
        rope_dim_full=rope_dim_full,
        rope_base=rope_base,
        rot_block=meta_a.rot_block,
        rot_seed=meta_a.rot_seed,
        codec=meta_a.codec,
        has_bos=meta_a.has_bos,
        n_tokens=n_a + n_b_keep,
        layer_ids=meta_a.layer_ids,
        center_mu=meta_a.center_mu,
        swa_window=meta_a.swa_window if swa_policy == "clear" else meta_b.swa_window,
    )
    return ComposedCartridge(
        meta=out_meta,
        layers=composed_layers,
        delta_b=delta_b,
        skip_b_prefix=skip,
        swa_state=out_swa,
    )


__all__ = [
    "FP4_G16_BLOCK_BYTES",
    "FP4_G16_GROUP",
    "Q3_BLOCK_BYTES",
    "Q3_GROUP",
    "XGC1_FLAG_CENTER_MU",
    "XGC1_FLAG_HAS_BOS",
    "XGC1_HDR_SIZE",
    "XGC1_KNOWN_FLAGS",
    "XGC1_MAGIC",
    "XGC1_VERSION",
    "XGV1_FLAG_K",
    "XGV1_FLAG_V",
    "XGV1_HDR_SIZE",
    "XGV1_MAGIC",
    "XGV1_MAX_DIM",
    "XGV1_MAX_RECORDS",
    "XGV1_REC_HDR_SIZE",
    "XGV1_VERSION",
    "CartridgeLayer",
    "CartridgeMeta",
    "ComposedCartridge",
    "KvCodecId",
    "Xgv1Record",
    "Xgv1Table",
    "block_rot_fwd",
    "block_rot_inv",
    "codec_bpe",
    "compose_cartridges",
    "crc32c",
    "e2m1_dequant",
    "e2m1_g16_pack",
    "e2m1_g16_unpack",
    "e2m1_quant",
    "e4m3_scale_pack",
    "e4m3_scale_unpack",
    "f16_bits_to_f32",
    "f32_to_f16_bits",
    "identity_a_restore",
    "pack_cartridge",
    "q2_spear_quant_dequant",
    "q3_gauss_pack",
    "q3_gauss_unpack",
    "q4_spear_quant_dequant",
    "rope_apply",
    "rope_unwind",
    "shift_rope_prefix",
    "shift_rope_prefix_rot",
    "unpack_cartridge",
    "xgv1_deserialize",
    "xgv1_serialize",
]
