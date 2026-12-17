"""Tests for zero-dependency bit-exact Safetensors <-> XENO (.xst) bridge."""
import json
import os
import struct
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bindings", "python"))
from xenocodec.safetensors_bridge import (  # noqa: E402
    _read_safetensors_raw,
    compress_safetensors,
    decompress_safetensors,
)


def _write_test_safetensors(path: str):
    rng = np.random.default_rng(2765)
    # Realistic Gaussian BF16 weights (float32 truncated to BF16 uint16)
    w1_f32 = (rng.standard_normal((256, 256)).astype(np.float32) * 0.02)
    w1_bf16 = (w1_f32.view(np.uint32) >> 16).astype("<u2").tobytes()
    w2_f32 = (rng.standard_normal((128, 256)).astype(np.float32) * 0.02)
    w2_bf16 = (w2_f32.view(np.uint32) >> 16).astype("<u2").tobytes()
    bias_f32 = rng.standard_normal(128).astype("<f4").tobytes()

    o1 = len(w1_bf16)
    o2 = o1 + len(w2_bf16)
    o3 = o2 + len(bias_f32)
    header = {
        "__metadata__": {"format": "pt", "source": "xeno-unit-test"},
        "layer.q_proj.weight": {"dtype": "BF16", "shape": [256, 256], "data_offsets": [0, o1]},
        "layer.k_proj.weight": {"dtype": "BF16", "shape": [128, 256], "data_offsets": [o1, o2]},
        "layer.k_proj.bias": {"dtype": "F32", "shape": [128], "data_offsets": [o2, o3]},
    }
    hdr_b = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_b)))
        fh.write(hdr_b)
        fh.write(w1_bf16)
        fh.write(w2_bf16)
        fh.write(bias_f32)


def test_safetensors_bit_exact_roundtrip_and_tamper_detection(tmp_path):
    st_in = str(tmp_path / "model.safetensors")
    xst = str(tmp_path / "model.xst")
    st_out = str(tmp_path / "restored.safetensors")
    _write_test_safetensors(st_in)

    stats = compress_safetensors(st_in, xst)
    assert stats["tensors"] == 3
    assert stats["bf16_tensors"] == 2
    assert stats["ratio_pct"] < 75.0, f"Expected BF16 compression < 75%, got {stats['ratio_pct']}%"
    assert stats["freivalds_f61"] > 0

    dec = decompress_safetensors(xst, st_out, verify_sha256=True)
    assert dec["tensors"] == 3 and dec["verified"] is True

    h1, p1 = _read_safetensors_raw(st_in)
    h2, p2 = _read_safetensors_raw(st_out)
    assert h1["__metadata__"] == h2["__metadata__"]
    for name in ("layer.q_proj.weight", "layer.k_proj.weight", "layer.k_proj.bias"):
        s1, e1 = h1[name]["data_offsets"]
        s2, e2 = h2[name]["data_offsets"]
        assert p1[s1:e1] == p2[s2:e2], f"Byte mismatch on {name}"

    # Flip 1 byte in the compressed payload and ensure SHA-256 verification rejects it
    raw = bytearray(open(xst, "rb").read())
    raw[-10] ^= 0x01
    bad_xst = str(tmp_path / "tampered.xst")
    with open(bad_xst, "wb") as fh:
        fh.write(raw)
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        decompress_safetensors(bad_xst, str(tmp_path / "bad.safetensors"), verify_sha256=True)
