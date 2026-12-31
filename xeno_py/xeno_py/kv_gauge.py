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
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import math
import struct
from typing import List, Optional, Sequence, Tuple, Union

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

Q3_GROUP = 64
Q3_BLOCK_BYTES = 26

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


_CODEC_BPE = {
    KvCodecId.FP16: 16.00,
    KvCodecId.Q4_SPEAR: 4.25,
    KvCodecId.Q3_GAUSS: 3.25,
    KvCodecId.Q2_SPEAR: 2.25,
    KvCodecId.Q2_SPEAR_LSQ: 2.25,
    KvCodecId.Q2_H8: 2.25,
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
    blk = arr.reshape(n_blocks, Q3_GROUP)

    sum2 = np.zeros(n_blocks, dtype=np.float32)
    for j in range(Q3_GROUP):
        xj = blk[:, j]
        sum2 = sum2 + (xj * xj)
    sigma = np.sqrt(sum2 * np.float32(1.0 / 64.0))
    sig_ok = sigma > np.float32(1e-12)
    safe_sigma = np.where(sig_ok, sigma, np.float32(1.0))
    inv_s = np.where(sig_ok, np.float32(1.0) / safe_sigma, np.float32(0.0))

    z = blk * inv_s[:, None]
    ge3 = z >= _Q3_BOUNDS[3]
    ge5 = z >= _Q3_BOUNDS[5]
    ge6 = z >= _Q3_BOUNDS[6]
    ge4 = z >= _Q3_BOUNDS[4]
    ge1 = z >= _Q3_BOUNDS[1]
    ge2 = z >= _Q3_BOUNDS[2]
    ge0 = z >= _Q3_BOUNDS[0]
    q = np.where(
        ge3,
        np.where(ge5, np.where(ge6, 7, 6), np.where(ge4, 5, 4)),
        np.where(ge1, np.where(ge2, 3, 2), np.where(ge0, 1, 0)),
    ).astype(np.uint8)

    lv = _Q3_LEVELS[q]
    sxq = np.zeros(n_blocks, dtype=np.float32)
    sq2 = np.zeros(n_blocks, dtype=np.float32)
    for j in range(Q3_GROUP):
        lvj = lv[:, j]
        sxq = sxq + (blk[:, j] * lvj)
        sq2 = sq2 + (lvj * lvj)

    sq2_ok = sq2 > np.float32(1e-12)
    safe_sq2 = np.where(sq2_ok, sq2, np.float32(1.0))
    d = np.where(sq2_ok, sxq / safe_sq2, np.float32(0.0)).astype(np.float32)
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
# 6. Q4-SPEAR & Q2-SPEAR Round-Trip Helpers (core/xeno_spear_policy.h)
# ============================================================================

def q4_spear_quant_dequant(x: np.ndarray) -> np.ndarray:
    """Round-trip ``float32`` blocks (G=64) through Q4-SPEAR matching ``xeno_kv_gauge_quant_dequant_f32``."""
    arr = np.ascontiguousarray(x, dtype=np.float32)
    if arr.ndim == 0 or (arr.shape[-1] % Q3_GROUP) != 0:
        raise ValueError(f"Last dimension must be a multiple of {Q3_GROUP}, got shape {arr.shape}")
    if arr.size == 0:
        return arr.copy()

    n_blocks = arr.size // Q3_GROUP
    blk = arr.reshape(n_blocks, Q3_GROUP)
    amax = np.max(np.abs(blk), axis=1)
    sc = f16_bits_to_f32(f32_to_f16_bits(amax))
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
    )
    out = (sc[:, None] * _SPEAR_Q4_GRID[nib]).astype(np.float32)
    return out.reshape(arr.shape)


def q2_spear_quant_dequant(x: np.ndarray, lsq: bool = False) -> np.ndarray:
    """Round-trip ``float32`` blocks (G=64) through Q2-SPEAR (RMS or LSQ) matching C99."""
    arr = np.ascontiguousarray(x, dtype=np.float32)
    if arr.ndim == 0 or (arr.shape[-1] % Q3_GROUP) != 0:
        raise ValueError(f"Last dimension must be a multiple of {Q3_GROUP}, got shape {arr.shape}")
    if arr.size == 0:
        return arr.copy()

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
    )

    if not lsq:
        sc = f16_bits_to_f32(f32_to_f16_bits(rms))
        out = (sc[:, None] * _SPEAR_Q2_LEVELS[q]).astype(np.float32)
        return out.reshape(arr.shape)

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
    d = f16_bits_to_f32(f32_to_f16_bits(raw_d))
    out = (d[:, None] * lv).astype(np.float32)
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


__all__ = [
    "Q3_BLOCK_BYTES",
    "Q3_GROUP",
    "XGV1_FLAG_K",
    "XGV1_FLAG_V",
    "XGV1_HDR_SIZE",
    "XGV1_MAGIC",
    "XGV1_MAX_DIM",
    "XGV1_MAX_RECORDS",
    "XGV1_REC_HDR_SIZE",
    "XGV1_VERSION",
    "KvCodecId",
    "Xgv1Record",
    "Xgv1Table",
    "block_rot_fwd",
    "block_rot_inv",
    "codec_bpe",
    "crc32c",
    "f16_bits_to_f32",
    "f32_to_f16_bits",
    "identity_a_restore",
    "q2_spear_quant_dequant",
    "q3_gauss_pack",
    "q3_gauss_unpack",
    "q4_spear_quant_dequant",
    "rope_apply",
    "rope_unwind",
    "shift_rope_prefix",
    "shift_rope_prefix_rot",
    "xgv1_deserialize",
    "xgv1_serialize",
]
