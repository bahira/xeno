# SPDX-License-Identifier: MIT
"""Parity, soundness, and zero-PyTorch tests for xeno_py.dinkelbach."""

import math
import subprocess
import sys

import numpy as np
import pytest

import xeno_py
from xeno_py import (
    DinkelbachIndex,
    DinkelbachResult,
    solve_affine_dinkelbach,
    solve_quadratic_dinkelbach,
)
from xeno_py.dinkelbach import DINK_ERR_INVALID_ARG, DINK_ERR_NONPOS_DENOM, DinkelbachError


def _affine_oracle(keys: np.ndarray, a: np.ndarray, c0: float, b: np.ndarray, d0: float):
    x = keys.astype(np.float64)
    num = x @ a.astype(np.float64) + float(c0)
    den = x @ b.astype(np.float64) + float(d0)
    if np.any(~np.isfinite(den)) or np.any(den <= 0.0):
        raise ValueError("nonpos")
    ratios = num / den
    best = int(np.argmax(ratios))
    return best, float(ratios[best])


def _quad_oracle(keys: np.ndarray, a: np.ndarray, c0: float, d0: float, M=None):
    x = keys.astype(np.float64)
    num = x @ a.astype(np.float64) + float(c0)
    y = x if M is None else (x @ np.asarray(M, dtype=np.float64).T)
    den = np.sum(y * y, axis=1) + float(d0)
    if np.any(~np.isfinite(den)) or np.any(den <= 0.0):
        raise ValueError("nonpos")
    ratios = num / den
    best = int(np.argmax(ratios))
    return best, float(ratios[best])


def _make_clustered(rng: np.random.Generator, n: int, d: int, page_size: int, spread: float) -> np.ndarray:
    n_pages = (n - 1) // page_size + 1
    out = np.empty((n, d), dtype=np.float32)
    for p in range(n_pages):
        s = p * page_size
        e = min(s + page_size, n)
        c = rng.normal(0.0, 1.5, size=(1, d))
        out[s:e] = (c + rng.normal(0.0, spread, size=(e - s, d))).astype(np.float32)
    return out


def test_zero_torch_import():
    import os

    code = (
        "import sys, xeno_py; "
        "from xeno_py import DinkelbachIndex, DinkelbachResult, "
        "solve_affine_dinkelbach, solve_quadratic_dinkelbach; "
        "assert 'torch' not in sys.modules"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0, f"zero-torch import failed: {proc.stderr}"
    assert hasattr(xeno_py, "DinkelbachIndex")
    assert hasattr(xeno_py, "DinkelbachResult")
    assert hasattr(xeno_py, "solve_affine_dinkelbach")
    assert hasattr(xeno_py, "solve_quadratic_dinkelbach")


def test_affine_parity_clustered_and_isotropic():
    rng = np.random.default_rng(20270102)
    n, d, ps = 4096, 64, 64

    for clustered in (True, False):
        if clustered:
            keys = np.empty((n, d), dtype=np.float32)
            for p in range(n // ps):
                c = rng.uniform(0.2, 2.2, size=(1, d))
                keys[p * ps : (p + 1) * ps] = np.maximum(
                    0.01, c + rng.uniform(-0.04, 0.04, size=(ps, d))
                ).astype(np.float32)
        else:
            keys = rng.uniform(0.2, 2.2, size=(n, d)).astype(np.float32)

        a = rng.uniform(0.3, 1.3, size=d)
        b = rng.uniform(0.5, 1.0, size=d)
        res = solve_affine_dinkelbach(keys, a, 0.0, b, 1.0, page_size=ps)
        assert isinstance(res, DinkelbachResult)
        oidx, orat = _affine_oracle(keys, a, 0.0, b, 1.0)
        assert res.best_idx == oidx
        assert math.isclose(res.lambda_star, orat, rel_tol=1e-12, abs_tol=1e-12)
        assert res.bound_violations == 0

        # Negative optimal lambda*.
        res_neg = solve_affine_dinkelbach(keys, a, -500.0, b, 1.0, page_size=ps)
        oidx_n, orat_n = _affine_oracle(keys, a, -500.0, b, 1.0)
        assert orat_n < 0.0
        assert res_neg.best_idx == oidx_n
        assert math.isclose(res_neg.lambda_star, orat_n, rel_tol=1e-12, abs_tol=1e-12)
        assert res_neg.bound_violations == 0

        # Direct all-page linear bound soundness check.
        idx = DinkelbachIndex(keys, page_size=ps)
        w = a - b
        lb, ub = idx.affine_page_bounds(w)
        dots = keys.astype(np.float64) @ w
        for p in range(idx.n_pages):
            s = int(idx.page_start[p])
            e = s + int(idx.page_len[p])
            assert np.all(dots[s:e] >= lb[p])
            assert np.all(dots[s:e] <= ub[p])


def test_quad_parity_identity_diag_dense_and_neg_lambda():
    rng = np.random.default_rng(1234567)
    n, d, r, ps = 4096, 32, 8, 64

    keys = _make_clustered(rng, n, d, ps, spread=0.05)
    a = rng.normal(0.0, 1.0, size=d)
    idx = DinkelbachIndex(keys, page_size=ps)

    # Identity M=None (positive and negative lambda*).
    for c0 in (0.0, -1000.0):
        res = idx.solve_quadratic(a, c0, 1.0, M=None)
        oidx, orat = _quad_oracle(keys, a, c0, 1.0, M=None)
        if c0 < 0.0:
            assert orat < 0.0
        assert res.best_idx == oidx
        assert math.isclose(res.lambda_star, orat, rel_tol=1e-12, abs_tol=1e-12)
        assert res.bound_violations == 0

    # Diagonal M with explicit spectral norm bound.
    diag = rng.uniform(0.2, 2.5, size=d)
    M_diag = np.diag(diag)
    sigma_diag = float(np.max(diag))
    lb_q, ub_q, _, _ = idx.build_quad_bounds(M_diag, sigma_max_hint=sigma_diag)
    y_diag = keys.astype(np.float64) @ M_diag.T
    qv_diag = np.sum(y_diag * y_diag, axis=1)
    for p in range(idx.n_pages):
        s = int(idx.page_start[p])
        e = s + int(idx.page_len[p])
        assert np.all(qv_diag[s:e] >= lb_q[p])
        assert np.all(qv_diag[s:e] <= ub_q[p])
    res_d = idx.solve_quadratic(a, 0.0, 1.0, M=M_diag, sigma_max_hint=sigma_diag)
    oidx_d, orat_d = _quad_oracle(keys, a, 0.0, 1.0, M=M_diag)
    assert res_d.best_idx == oidx_d
    assert math.isclose(res_d.lambda_star, orat_d, rel_tol=1e-12, abs_tol=1e-12)
    assert res_d.bound_violations == 0

    # Dense M with automatic Frobenius upper bound (sigma_max_hint=0.0).
    M_dense = rng.normal(0.0, 1.0 / math.sqrt(d), size=(r, d))
    lb_m, ub_m, _, _ = idx.build_quad_bounds(M_dense, sigma_max_hint=0.0)
    y_m = keys.astype(np.float64) @ M_dense.T
    qv_m = np.sum(y_m * y_m, axis=1)
    for p in range(idx.n_pages):
        s = int(idx.page_start[p])
        e = s + int(idx.page_len[p])
        assert np.all(qv_m[s:e] >= lb_m[p])
        assert np.all(qv_m[s:e] <= ub_m[p])

    for c0 in (0.0, -500.0):
        res_m = solve_quadratic_dinkelbach(keys, a, c0, 1.0, M=M_dense, page_size=ps)
        oidx_m, orat_m = _quad_oracle(keys, a, c0, 1.0, M=M_dense)
        if c0 < 0.0:
            assert orat_m < 0.0
        assert res_m.best_idx == oidx_m
        assert math.isclose(res_m.lambda_star, orat_m, rel_tol=1e-12, abs_tol=1e-12)
        assert res_m.bound_violations == 0

    # Singular zero matrix M=0 with positive d0.
    M_zero = np.zeros((4, d), dtype=np.float64)
    res_z = idx.solve_quadratic(a, 0.0, 2.0, M=M_zero)
    oidx_z, orat_z = _quad_oracle(keys, a, 0.0, 2.0, M=M_zero)
    assert res_z.best_idx == oidx_z
    assert math.isclose(res_z.lambda_star, orat_z, rel_tol=1e-12, abs_tol=1e-12)
    assert res_z.bound_violations == 0


def test_nonpos_denominator_and_invalid_args():
    keys = np.array([[1.0, 2.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    a = np.array([1.0, 0.0, 0.0])
    b = np.array([0.0, 1.0, 0.0])

    with pytest.raises(DinkelbachError) as exc1:
        solve_affine_dinkelbach(keys, a, 1.0, b, 0.0, page_size=2)
    assert exc1.value.code == DINK_ERR_NONPOS_DENOM

    with pytest.raises(DinkelbachError) as exc2:
        solve_affine_dinkelbach(keys, a, 1.0, -b, 1.0, page_size=2)
    assert exc2.value.code == DINK_ERR_NONPOS_DENOM

    with pytest.raises(DinkelbachError) as exc3:
        solve_quadratic_dinkelbach(keys, a, 1.0, -1.5, M=None, page_size=2)
    assert exc3.value.code == DINK_ERR_NONPOS_DENOM

    keys_nan = np.array([[1.0, float("nan"), 0.0]], dtype=np.float32)
    with pytest.raises(DinkelbachError) as exc4:
        DinkelbachIndex(keys_nan, page_size=1)
    assert exc4.value.code == DINK_ERR_INVALID_ARG

    with pytest.raises(DinkelbachError) as exc5:
        solve_affine_dinkelbach(keys, a, 0.0, b, 10.0, eps_margin=-1e-6, page_size=2)
    assert exc5.value.code == DINK_ERR_INVALID_ARG

    with pytest.raises(DinkelbachError) as exc6:
        solve_quadratic_dinkelbach(keys, a, 0.0, 1.0, sigma_max_hint=-1.0, page_size=2)
    assert exc6.value.code == DINK_ERR_INVALID_ARG


def test_exact_ties_and_near_zero_denom():
    tie_keys = np.array(
        [[1.0, 1.0], [2.0, 2.0], [2.0, 2.0], [1.0, 1.0]], dtype=np.float32
    )
    res = solve_affine_dinkelbach(
        tie_keys, np.array([1.0, 0.0]), 0.0, np.array([0.0, 0.0]), 1.0, page_size=2
    )
    assert res.best_idx == 1

    nz_keys = np.array([[0.0, 0.0], [1.0, 0.0], [0.01, 0.0]], dtype=np.float32)
    res_nz = solve_quadratic_dinkelbach(
        nz_keys, np.array([0.0, 0.0]), 1.0, 1e-12, M=None, page_size=2
    )
    assert res_nz.best_idx == 0
    assert math.isclose(res_nz.lambda_star, 1e12, rel_tol=1e-12)
