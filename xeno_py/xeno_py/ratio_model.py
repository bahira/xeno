"""N-09 analytic BF16 compression ratio predictor (pure NumPy, zero PyTorch).

Models the exact per-block decision in xeno_cross.h (min of v6 rANS, v7 nibble,
and raw uint16) plus the compact closed-form formula:

    ratio_analytic = padding * (0.5 + H / 16 + 0.0031 + 1.5 * p_exc)

where H is the quantized exponent-rank entropy in bits, p_exc is the escape
fraction outside the top-15 exponent LUT, and padding = (nblk * BLK) / n.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bf16 import f32_to_bf16

BLK_DEFAULT = 16384
RANS_M_DEFAULT = 2048


@dataclass(frozen=True)
class Bf16RatioEstimate:
    """Predicted lossless XENO BF16 compression ratio and block-mode breakdown."""

    n_elements: int
    n_blocks: int
    padding_factor: float
    entropy_bits: float
    escape_rate: float
    predicted_bytes: float
    raw_bytes: int
    predicted_ratio: float
    ratio_analytic: float
    blocks_v6: int
    blocks_v7: int
    blocks_raw: int


def _norm_freqs(cnt: np.ndarray, rans_m: int) -> np.ndarray:
    """Exact copy of xeno_v6_norm (M=2048)."""
    tot = int(cnt.sum())
    f = np.zeros(16, dtype=np.int64)
    if tot == 0:
        return f
    rem = int(rans_m)
    for s in range(16):
        c = int(cnt[s])
        if c == 0:
            continue
        v = (c * rans_m) // tot
        f[s] = v if v > 1 else 1
        rem -= int(f[s])
    while rem > 0:
        b = int(np.argmax(cnt))
        f[b] += 1
        rem -= 1
    while rem < 0:
        cands = [s for s in range(16) if f[s] > 1]
        b = max(cands, key=lambda s: int(f[s]))
        f[b] -= 1
        rem += 1
    return f


def _tensor_lut(raw_padded: np.ndarray) -> np.ndarray:
    """Per-tensor top-15 exponent LUT sampled on the first 262144 padded elements."""
    sample = raw_padded[:262144]
    exp = ((sample >> 7) & 0xFF).astype(np.int64)
    cnt = np.bincount(exp, minlength=256).astype(np.int64)
    lut = np.zeros(16, dtype=np.int64)
    c = cnt.copy()
    for k in range(15):
        b = int(np.argmax(c))
        lut[k] = b
        c[b] = 0
    return lut


def predict_bf16_ratio(
    values: np.ndarray,
    block_size: int = BLK_DEFAULT,
    rans_m: int = RANS_M_DEFAULT,
) -> Bf16RatioEstimate:
    """Predict the XENO lossless BF16 ratio without compressing the payload.

    Accepts ``uint16`` BF16 bit patterns or ``float32`` arrays (rounded via
    ``f32_to_bf16``). Matches ``xeno_py.compress_bf16`` across dense, uniform,
    constant, and small tensors.
    """
    if block_size <= 0 or rans_m < 16:
        raise ValueError("block_size must be > 0 and rans_m must be >= 16")
    arr = np.asarray(values)
    if arr.size == 0:
        raise ValueError("values must be non-empty")
    if arr.dtype == np.float32:
        raw = f32_to_bf16(arr).ravel()
    elif arr.dtype == np.uint16:
        raw = np.ascontiguousarray(arr, dtype=np.uint16).ravel()
    else:
        raise TypeError(f"expected uint16 BF16 bits or float32, got {arr.dtype}")

    n = int(raw.size)
    raw_bytes = n * 2
    n_blocks = (n + block_size - 1) // block_size
    padded_len = n_blocks * block_size
    pad = (-n) % block_size
    raw_padded = np.pad(raw, (0, pad)) if pad else raw
    lut = _tensor_lut(raw_padded)

    inv_lut = np.full(256, 15, dtype=np.int64)
    for k in range(15):
        inv_lut[int(lut[k])] = k

    pred_bytes = 0.0
    blocks_v6 = 0
    blocks_v7 = 0
    blocks_raw = 0
    total_stream_bits = 0.0
    total_exc = 0
    total_elems_all = 0

    for b in range(n_blocks):
        w = raw_padded[b * block_size : (b + 1) * block_size]
        e = ((w >> 7) & 0xFF).astype(np.int64)
        codes = inv_lut[e]
        cnt = np.bincount(codes, minlength=16).astype(np.int64)
        ne = int(cnt[15])
        freqs = _norm_freqs(cnt, rans_m)
        p = freqs[freqs > 0].astype(np.float64) / float(rans_m)
        hq = float(-np.sum(p * np.log2(p))) if p.size else 0.0

        v6 = 8.0 + 70.0 + (hq * block_size) / 8.0 + 16.0 + float(block_size) + 3.0 * ne
        v7 = 8.0 + 28.0 + float(block_size // 2) + float(block_size) + 3.0 * ne
        raw_blk = 8.0 + 2.0 * float(block_size)

        best = min((v6, 0), (v7, 1), (raw_blk, 2))
        pred_bytes += best[0] + 8.0  # 8-byte block offset entry
        if best[1] == 0:
            blocks_v6 += 1
        elif best[1] == 1:
            blocks_v7 += 1
        else:
            blocks_raw += 1

        total_stream_bits += hq * block_size
        total_exc += ne
        total_elems_all += block_size

    h_avg = total_stream_bits / float(total_elems_all) if total_elems_all else 0.0
    p_exc = float(total_exc) / float(total_elems_all) if total_elems_all else 0.0
    padding_factor = float(padded_len) / float(n)
    ratio_analytic = padding_factor * (0.5 + h_avg / 16.0 + 0.0031 + 1.5 * p_exc)

    return Bf16RatioEstimate(
        n_elements=n,
        n_blocks=n_blocks,
        padding_factor=padding_factor,
        entropy_bits=h_avg,
        escape_rate=p_exc,
        predicted_bytes=pred_bytes,
        raw_bytes=raw_bytes,
        predicted_ratio=pred_bytes / float(raw_bytes),
        ratio_analytic=ratio_analytic,
        blocks_v6=blocks_v6,
        blocks_v7=blocks_v7,
        blocks_raw=blocks_raw,
    )
