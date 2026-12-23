import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "xeno_py"))

from xeno_py.tfq import MAGIC, decode_tfq_exact, decode_tfq_tier1, encode_tfq


def _f32_to_bf16_bits(arr: np.ndarray) -> np.ndarray:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    return ((u32 + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype(np.uint16)


def _bf16_bits_to_f32(u16: np.ndarray) -> np.ndarray:
    return (np.ascontiguousarray(u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def test_tfq_bit_exact_roundtrip_and_progressive_truncation():
    rng = np.random.default_rng(7)
    w_f32 = rng.standard_normal((128, 96)).astype(np.float32) * 0.05
    w_u16 = _f32_to_bf16_bits(w_f32)

    blob = encode_tfq(w_u16, seed=42)
    assert blob[:4] == MAGIC

    # Tier-2 restoration must match bit-for-bit (memcmp == 0)
    restored_u16 = decode_tfq_exact(blob)
    assert np.array_equal(restored_u16, w_u16)

    # Tier-1 must decode even when Tier-2 residual tail is stripped (progressive decode)
    rows, d_pad = 128, 128
    t1_end = 24 + rows * 4 + rows * (d_pad // 2)
    tier1_full = decode_tfq_tier1(blob)
    tier1_trunc = decode_tfq_tier1(blob[:t1_end])
    assert np.array_equal(tier1_full, tier1_trunc)
    assert tier1_full.shape == (128, 96)


def test_tfq_tier1_fwht_beats_naive_q4_on_outlier_channels():
    rng = np.random.default_rng(99)
    w_f32 = rng.standard_normal((128, 128)).astype(np.float32) * 0.04
    # Inject strong channel outliers (like LFM3/LLM projections)
    w_f32[:, 3] *= 18.0
    w_f32[:, 47] *= 15.0

    w_u16 = _f32_to_bf16_bits(w_f32)
    w_ref = _bf16_bits_to_f32(w_u16)

    # Naive per-row symmetric 4-bit quantization
    absmax = np.max(np.abs(w_ref), axis=1, keepdims=True)
    step = (2.0 * absmax) / 15.0
    w_naive_q4 = -absmax + np.round((w_ref + absmax) / step) * step
    naive_rmse = float(np.linalg.norm(w_ref - w_naive_q4) / np.linalg.norm(w_ref))

    blob = encode_tfq(w_u16, seed=42)
    tier1 = decode_tfq_tier1(blob)
    fwht_rmse = float(np.linalg.norm(w_ref - tier1) / np.linalg.norm(w_ref))

    assert fwht_rmse < naive_rmse * 0.85, f"Expected FWHT Q4 RMSE < 0.85*naive ({fwht_rmse:.4f} vs {naive_rmse:.4f})"
    assert np.array_equal(decode_tfq_exact(blob), w_u16)


def test_tfq_corrupted_offsets_raise_value_error_not_crash():
    import pytest

    rng = np.random.default_rng(11)
    w_u16 = _f32_to_bf16_bits(rng.standard_normal((32, 64)).astype(np.float32) * 0.1)
    blob = bytearray(encode_tfq(w_u16, seed=42))
    # Flip 1 bit inside the trailing uint64 v7 offset table (previously caused 0xC0000005 crash).
    blob[-5] ^= 0x01
    with pytest.raises(ValueError, match="v7"):
        decode_tfq_exact(bytes(blob))
