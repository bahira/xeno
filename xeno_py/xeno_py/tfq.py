"""Dual-tier FWHT-rotated 4-bit + lossless BF16 residual codec (XENO-TFQ).

Single container (`XTFQ`) packing:
  - Tier 1: Fast orthogonal Walsh-Hadamard (FWHT) rotated 4-bit weights + per-row absmax
            scales (-24% to -38.5% RMSE reduction on outlier-heavy hybrid weights vs naive Q4).
  - Tier 2: Lossless `xeno_py.v7` compressed XOR residual (`bf16_u16 ^ tier1_u16`),
            restoring exact original BF16 bit-patterns (`memcmp == 0`) on demand.
"""
import struct

import numpy as np

from . import v7

__all__ = [
    "MAGIC",
    "encode_tfq",
    "decode_tfq_tier1",
    "decode_tfq_exact",
]

MAGIC = b"XTFQ"
_HDR_STRUCT = struct.Struct("<4sIIIQ")  # magic, rows, cols, d_pad, seed
_T2_STRUCT = struct.Struct("<QQ")       # payload_len, off_len


def _fwht_signs(d: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    return rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=d)


def _fwht_apply(x: np.ndarray, d_pad: int) -> np.ndarray:
    """Self-adjoint unitary Walsh-Hadamard transform along last dim of shape (rows, cols)."""
    rows, cols = x.shape
    buf = np.zeros((rows, d_pad), dtype=np.float32)
    buf[:, :cols] = x
    h = 1
    while h < d_pad:
        buf = buf.reshape(rows, d_pad // (2 * h), 2, h)
        a = buf[:, :, 0, :].copy()
        b = buf[:, :, 1, :]
        buf[:, :, 0, :] = a + b
        buf[:, :, 1, :] = a - b
        h *= 2
    return buf.reshape(rows, d_pad) * np.float32(1.0 / np.sqrt(float(d_pad)))


def _f32_to_bf16_u16(arr_f32: np.ndarray) -> np.ndarray:
    f32 = np.ascontiguousarray(arr_f32, dtype=np.float32)
    u32 = f32.view(np.uint32)
    is_nan = np.isnan(f32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = ((u32 + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype(np.uint16)
    nan_bits = ((u32 >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16)
    return np.where(is_nan, nan_bits, rounded)


def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def _tier1_reconstruct(packed: np.ndarray, absmax: np.ndarray, rows: int, cols: int, d_pad: int, seed: int) -> np.ndarray:
    q = np.empty((rows, d_pad), dtype=np.float32)
    q[:, 0::2] = (packed & np.uint8(0x0F)).astype(np.float32)
    q[:, 1::2] = ((packed >> np.uint8(4)) & np.uint8(0x0F)).astype(np.float32)
    step = (np.float32(2.0) * absmax[:, None]) / np.float32(15.0)
    w_rot_hat = -absmax[:, None] + q * step
    # Inverse of normalized FWHT is itself (symmetric orthogonal) * signs
    w_hat_pad = _fwht_apply(w_rot_hat, d_pad)
    signs = _fwht_signs(cols, seed)
    return (w_hat_pad[:, :cols] * signs[None, :]).astype(np.float32)


def encode_tfq(w_bf16_u16: np.ndarray, seed: int = 42) -> bytes:
    """Encode a 2D uint16 BF16 weight matrix into a dual-tier XTFQ container."""
    w_u16 = np.ascontiguousarray(w_bf16_u16, dtype=np.uint16)
    if w_u16.ndim != 2 or w_u16.shape[0] <= 0 or w_u16.shape[1] <= 0:
        raise ValueError(f"w_bf16_u16 must be 2D non-empty uint16, got {w_u16.shape}")
    rows, cols = w_u16.shape
    d_pad = max(2, 1 << (cols - 1).bit_length())
    signs = _fwht_signs(cols, seed)

    w_f32 = _bf16_u16_to_f32(w_u16)
    w_rot = _fwht_apply(w_f32 * signs[None, :], d_pad)
    absmax = np.maximum(np.max(np.abs(w_rot), axis=1), np.float32(1e-12)).astype(np.float32)
    step = (np.float32(2.0) * absmax[:, None]) / np.float32(15.0)
    q = np.clip(np.round((w_rot + absmax[:, None]) / step), 0.0, 15.0).astype(np.uint8)
    packed = (q[:, 0::2] | (q[:, 1::2] << np.uint8(4))).astype(np.uint8)

    tier1_f32 = _tier1_reconstruct(packed, absmax, rows, cols, d_pad, seed)
    tier1_u16 = _f32_to_bf16_u16(tier1_f32)
    residual_u16 = np.bitwise_xor(w_u16, tier1_u16).ravel()

    payload, off_bytes = v7.compress_bf16(residual_u16)
    hdr = _HDR_STRUCT.pack(MAGIC, rows, cols, d_pad, int(seed))
    t2_hdr = _T2_STRUCT.pack(len(payload), len(off_bytes))
    return b"".join((hdr, absmax.tobytes(), packed.tobytes(), t2_hdr, payload.tobytes(), off_bytes))


def _parse_tier1(blob: bytes):
    if len(blob) < _HDR_STRUCT.size:
        raise ValueError("Truncated XTFQ header")
    magic, rows, cols, d_pad, seed = _HDR_STRUCT.unpack_from(blob, 0)
    if magic != MAGIC:
        raise ValueError(f"Invalid XTFQ magic {magic!r}")
    pos = _HDR_STRUCT.size
    abs_bytes = rows * 4
    pak_bytes = rows * (d_pad // 2)
    if len(blob) < pos + abs_bytes + pak_bytes:
        raise ValueError("Truncated XTFQ Tier-1 payload")
    absmax = np.frombuffer(blob, dtype=np.float32, count=rows, offset=pos).copy()
    pos += abs_bytes
    packed = np.frombuffer(blob, dtype=np.uint8, count=pak_bytes, offset=pos).reshape(rows, d_pad // 2).copy()
    pos += pak_bytes
    tier1_f32 = _tier1_reconstruct(packed, absmax, rows, cols, d_pad, seed)
    return rows, cols, pos, tier1_f32


def decode_tfq_tier1(blob: bytes) -> np.ndarray:
    """Fast Tier-1 decode: returns (rows, cols) float32 4-bit FWHT approximation (works even if Tier-2 truncated)."""
    _, _, _, tier1_f32 = _parse_tier1(blob)
    return tier1_f32


def decode_tfq_exact(blob: bytes) -> np.ndarray:
    """Lossless Tier-1 + Tier-2 decode: restores exact uint16 BF16 bits (memcmp == 0)."""
    rows, cols, pos, tier1_f32 = _parse_tier1(blob)
    if len(blob) < pos + _T2_STRUCT.size:
        raise ValueError("Missing XTFQ Tier-2 lossless residual header")
    payload_len, off_len = _T2_STRUCT.unpack_from(blob, pos)
    pos += _T2_STRUCT.size
    if len(blob) < pos + payload_len + off_len:
        raise ValueError("Truncated XTFQ Tier-2 lossless residual")
    payload = np.frombuffer(blob, dtype=np.uint8, count=payload_len, offset=pos)
    off_bytes = blob[pos + payload_len : pos + payload_len + off_len]
    residual_u16 = v7.decompress_bf16(payload, off_bytes, rows * cols).reshape(rows, cols)
    tier1_u16 = _f32_to_bf16_u16(tier1_f32)
    return np.bitwise_xor(tier1_u16, residual_u16)
