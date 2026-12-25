"""Tests for N-09 analytic BF16 ratio predictor (zero PyTorch)."""
import subprocess
import sys

import numpy as np
import pytest

import xeno_py
from xeno_py.bf16 import f32_to_bf16


def test_zero_pytorch_root_import():
    proc = subprocess.run(
        [sys.executable, "-c", "import sys, xeno_py; assert 'torch' not in sys.modules"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


def _measured_ratio(raw_u16: np.ndarray) -> float:
    payload, off = xeno_py.compress_bf16(raw_u16)
    return (len(off) + payload.nbytes) / (raw_u16.size * 2)


def test_predict_matches_compress_bf16_sources():
    rng = np.random.default_rng(0)
    n = 16384 * 8
    sources = {
        "gaussian": f32_to_bf16(rng.standard_normal(n).astype(np.float32)),
        "uniform": f32_to_bf16(rng.uniform(-1.0, 1.0, n).astype(np.float32)),
        "constant": np.full(n, 0x3F80, dtype=np.uint16),
        "zeros": np.zeros(n, dtype=np.uint16),
    }
    for name, raw in sources.items():
        est = xeno_py.predict_bf16_ratio(raw)
        meas = _measured_ratio(raw)
        tol = 0.005 if name in ("gaussian", "uniform") else 0.01
        assert abs(est.predicted_ratio - meas) <= tol, (name, est.predicted_ratio, meas)
        if name in ("constant", "zeros"):
            assert est.escape_rate == 0.0
            assert est.entropy_bits == 0.0


def test_predict_float32_and_small_tensor():
    rng = np.random.default_rng(1)
    arr_f32 = rng.standard_normal(1000).astype(np.float32)
    est = xeno_py.predict_bf16_ratio(arr_f32)
    meas = _measured_ratio(f32_to_bf16(arr_f32))
    assert est.n_blocks == 1
    assert est.padding_factor > 1.0
    assert abs(est.predicted_ratio - meas) <= 0.02


def test_predict_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        xeno_py.predict_bf16_ratio(np.array([], dtype=np.uint16))
    with pytest.raises(TypeError):
        xeno_py.predict_bf16_ratio(np.ones(16, dtype=np.float64))
    with pytest.raises(ValueError):
        xeno_py.predict_bf16_ratio(np.ones(16, dtype=np.uint16), block_size=0)
