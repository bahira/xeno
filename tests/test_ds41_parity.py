"""Cross-language ctypes parity tests for core/xeno_ds41_jewels.h vs xeno_py.ds41_jewels."""

from __future__ import annotations

import ctypes
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "xeno_py"))

from xeno_py.ds41_jewels import (  # noqa: E402
    dinkelbach_plan_k_fork_v2,
    int8_join_nibble_v2,
    int8_split_nibble_v2,
    moe_tetris_alloc_v2,
    philox4x32_u52,
)


class _XenoMoeMask384(ctypes.Structure):
    _fields_ = [("bits", ctypes.c_uint64 * 6)]


_WRAPPER_C = r"""
#include <stdint.h>
#include "xeno_ds41_jewels.h"

void wrap_split_nibble(int8_t w, int8_t *hi, int8_t *lo) {
    xeno_int8_split_nibble(w, hi, lo);
}
int8_t wrap_join_nibble(int8_t hi, int8_t lo) {
    return xeno_int8_join_nibble(hi, lo);
}
uint64_t wrap_philox_u52(uint64_t seed, uint64_t pos, uint32_t v) {
    return xeno_philox4x32_u52(seed, pos, v);
}
double wrap_dinkelbach(
    const double *p1,
    const double *p2,
    uint32_t k_max,
    const double *costs,
    uint32_t *out_k,
    int32_t *out_fork
) {
    return xeno_dinkelbach_plan_k_fork(p1, p2, k_max, costs, out_k, out_fork);
}
uint32_t wrap_moe_tetris(
    const XenoMoeMask384 *masks,
    const float *surv,
    uint32_t n_seqs,
    uint32_t n_depths,
    uint32_t budget,
    float marginal_weight,
    uint8_t *out_selected,
    XenoMoeMask384 *out_union
) {
    return xeno_moe_tetris_alloc(
        masks, surv, n_seqs, n_depths, budget, marginal_weight, out_selected, out_union
    );
}
"""


@pytest.fixture(scope="module")
def ds41_lib():
    cc = shutil.which("gcc") or shutil.which("cc")
    if cc is None:
        pytest.skip("C compiler not available")
    td = tempfile.TemporaryDirectory(prefix="xeno_ds41_parity_")
    src = Path(td.name) / "wrap.c"
    so = Path(td.name) / "libds41.so"
    src.write_text(_WRAPPER_C, encoding="utf-8")
    subprocess.run(
        [
            cc, "-O2", "-std=c99", "-shared", "-fPIC",
            "-Wall", "-Wextra", "-Werror", "-DNDEBUG",
            "-I", str(ROOT / "core"),
            str(src), "-o", str(so), "-lm",
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(so))
    lib.wrap_split_nibble.argtypes = [ctypes.c_int8, ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8)]
    lib.wrap_join_nibble.argtypes = [ctypes.c_int8, ctypes.c_int8]
    lib.wrap_join_nibble.restype = ctypes.c_int8
    lib.wrap_philox_u52.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32]
    lib.wrap_philox_u52.restype = ctypes.c_uint64
    lib.wrap_dinkelbach.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.wrap_dinkelbach.restype = ctypes.c_double
    lib.wrap_moe_tetris.argtypes = [
        ctypes.POINTER(_XenoMoeMask384),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(_XenoMoeMask384),
    ]
    lib.wrap_moe_tetris.restype = ctypes.c_uint32
    try:
        yield lib
    finally:
        td.cleanup()


def test_split_nibble_v2_all_256_parity(ds41_lib) -> None:
    vals = np.arange(-128, 128, dtype=np.int8)
    py_hi, py_lo = int8_split_nibble_v2(vals)
    py_joined = int8_join_nibble_v2(py_hi, py_lo)
    assert np.array_equal(py_joined, vals)
    for i, w in enumerate(range(-128, 128)):
        c_hi = ctypes.c_int8(0)
        c_lo = ctypes.c_int8(0)
        ds41_lib.wrap_split_nibble(ctypes.c_int8(w), ctypes.byref(c_hi), ctypes.byref(c_lo))
        assert int(py_hi[i]) == c_hi.value
        assert int(py_lo[i]) == c_lo.value
        assert int(ds41_lib.wrap_join_nibble(c_hi, c_lo)) == w


def test_philox4x32_u52_1000_parity(ds41_lib) -> None:
    rng = np.random.default_rng(2027)
    for _ in range(1000):
        k0 = int(rng.integers(0, 1 << 32, dtype=np.uint64))
        k1 = int(rng.integers(0, 1 << 32, dtype=np.uint64))
        v = int(rng.integers(0, 1 << 32, dtype=np.uint64))
        p0 = int(rng.integers(0, 1 << 32, dtype=np.uint64))
        p1 = int(rng.integers(0, 1 << 32, dtype=np.uint64))
        seed = k0 | (k1 << 32)
        pos = p0 | (p1 << 32)
        c_val = int(ds41_lib.wrap_philox_u52(seed, pos, v))
        py_val = philox4x32_u52((k0, k1), (v, p0, p1, 0))
        assert py_val == c_val


def test_dinkelbach_v2_parity_and_p1_p2_clamp(ds41_lib) -> None:
    cases = [
        ([0.9, 0.85, 0.8, 0.4, 0.15, 0.05], None, [10.0, 11.0, 12.5, 16.0, 24.0, 40.0]),
        ([0.5, 0.4, 0.2, 0.1], [0.45, 0.02, 0.01, 0.01], [10.0, 10.0, 10.0, 10.0]),
        # p1 + p2 > 1.0 must clamp p2 <= 1.0 - p1 identically in C and Python
        ([0.8, 0.5, 0.3], [0.9, 0.9, 0.9], None),
    ]
    for p1, p2, costs in cases:
        k_max = len(p1)
        c_p1 = (ctypes.c_double * k_max)(*p1)
        c_p2 = (ctypes.c_double * k_max)(*p2) if p2 is not None else None
        c_costs = (ctypes.c_double * k_max)(*costs) if costs is not None else None
        out_k = ctypes.c_uint32(0)
        out_fork = ctypes.c_int32(-1)
        c_lam = ds41_lib.wrap_dinkelbach(c_p1, c_p2, k_max, c_costs, ctypes.byref(out_k), ctypes.byref(out_fork))
        py_k, py_fork, py_lam = dinkelbach_plan_k_fork_v2(p1, p2, costs)
        assert py_k == out_k.value
        assert py_fork == out_fork.value
        assert abs(py_lam - c_lam) <= 1e-12
    # Explicitly verify p1+p2 clamping does not invent impossible gain > 1 - p1
    p1_c = [0.8, 0.5]
    p2_c = [0.9, 0.9]
    _, _, lam_over = dinkelbach_plan_k_fork_v2(p1_c, p2_c, [1.0, 1.0])
    _, _, lam_clamped = dinkelbach_plan_k_fork_v2(p1_c, [0.2, 0.5], [1.0, 1.0])
    assert abs(lam_over - lam_clamped) <= 1e-15


def test_moe_tetris_v2_parity(ds41_lib) -> None:
    B, D = 5, 4
    rng = np.random.default_rng(77)
    masks_py = []
    c_masks = (_XenoMoeMask384 * (B * D))()
    surv = np.zeros((B, D), dtype=np.float32)
    for b in range(B):
        for d in range(D):
            m = 0
            for eid in rng.integers(0, 384, size=6):
                m |= 1 << int(eid)
            masks_py.append(m)
            for w in range(6):
                c_masks[b * D + d].bits[w] = (m >> (64 * w)) & ((1 << 64) - 1)
            surv[b, d] = np.float32(max(0.0, 0.95 - 0.17 * d - 0.03 * b))
    surv[2, 2] = np.float32("nan")

    out_sel = (ctypes.c_uint8 * (B * D))()
    out_u = _XenoMoeMask384()
    c_cnt = ds41_lib.wrap_moe_tetris(
        c_masks,
        surv.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        B,
        D,
        8,
        ctypes.c_float(0.5),
        out_sel,
        ctypes.byref(out_u),
    )
    c_union = 0
    for w in range(6):
        c_union |= int(out_u.bits[w]) << (64 * w)

    py_cnt, py_sel, py_union = moe_tetris_alloc_v2(masks_py, surv, B, D, 8, 0.5)
    assert py_cnt == int(c_cnt)
    assert np.array_equal(py_sel.ravel(), np.frombuffer(out_sel, dtype=np.uint8))
    assert py_union == c_union
