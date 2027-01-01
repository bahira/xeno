"""Pytest suite for zero-PyTorch xeno_py.dyadic_kv."""

from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile

import pytest

from xeno_py.dyadic_kv import (
    DyadicKVCache,
    DyadicKVConfig,
    GateMode,
    apply_rope,
    dot,
    exact_rope_attention,
    quantize_uniform,
)


def _rand_vec(rng: random.Random, d: int, scale: float = 1.0) -> list[float]:
    return [rng.gauss(0.0, scale) for _ in range(d)]


def test_no_torch_imported() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    xeno_py_dir = repo_root / "xeno_py"
    module_path = xeno_py_dir / "xeno_py" / "dyadic_kv.py"
    # 1. Direct module import never pulls in torch.
    code_direct = (
        "import importlib.util, sys; "
        f"spec = importlib.util.spec_from_file_location('dyadic_kv_isolated', {str(module_path)!r}); "
        "mod = importlib.util.module_from_spec(spec); "
        "sys.modules[spec.name] = mod; "
        "spec.loader.exec_module(mod); "
        "assert 'torch' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code_direct], check=True, capture_output=True, text=True)

    # 2. Package import stays torch-free even when torch is installed on PYTHONPATH.
    code_pkg = (
        "import os, sys, tempfile; "
        "tmp = tempfile.mkdtemp(); "
        "open(os.path.join(tmp, 'torch.py'), 'w', encoding='utf-8').write('raise AssertionError(\"torch should not be imported\")\\n'); "
        f"sys.path[:0] = [tmp, {str(xeno_py_dir)!r}]; "
        "import xeno_py; "
        "import xeno_py.dyadic_kv; "
        "assert 'torch' not in sys.modules; "
        "import shutil; shutil.rmtree(tmp, ignore_errors=True)"
    )
    subprocess.run([sys.executable, "-c", code_pkg], check=True, capture_output=True, text=True)


def test_lazy_xeno_inf_exports() -> None:
    xeno_py_dir = Path(__file__).resolve().parents[1] / "xeno_py"
    import xeno_py

    for sym in ("XenoInfLinear", "replace_linear_with_xeno", "load_spear_lib"):
        assert sym in xeno_py.__all__
        assert sym in dir(xeno_py)
    with pytest.raises(AttributeError):
        _ = getattr(xeno_py, "_definitely_missing_attr_xyz")

    # Without torch available, lazy exports resolve to callable stubs raising explicit ImportError.
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(xeno_py_dir)!r})\n"
        "sys.modules['torch'] = None\n"
        "from xeno_py import XenoInfLinear, replace_linear_with_xeno, load_spear_lib\n"
        "for fn in (XenoInfLinear, replace_linear_with_xeno, load_spear_lib):\n"
        "    try:\n"
        "        fn()\n"
        "    except ImportError as exc:\n"
        "        assert 'pip install torch' in str(exc), str(exc)\n"
        "    else:\n"
        "        raise AssertionError('Expected ImportError')\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)


def test_quantize_constant_vector_safe() -> None:
    assert quantize_uniform([2.5, 2.5, 2.5, 2.5], 3) == [2.5, 2.5, 2.5, 2.5]
    assert quantize_uniform([], 4) == []


def test_pre_eviction_exact_oracle() -> None:
    rng = random.Random(42)
    d, S, B, W_B, k = 16, 4, 8, 3, 2
    cache = DyadicKVCache(DyadicKVConfig(d=d, S=S, B=B, W_B=W_B, k=k))
    keys, vals = [], []
    for t in range(S + W_B * B):
        kt = _rand_vec(rng, d)
        vt = _rand_vec(rng, d)
        qs = [_rand_vec(rng, d) for _ in range(3)]
        keys.append(kt)
        vals.append(vt)
        res = cache.step(qs, kt, vt)
        assert res.partition.b_t == 0
        assert res.mass_total == t + 1
        ref = exact_rope_attention(qs, keys, vals, t)
        max_err = max(abs(a - b) for h_o, h_r in zip(res.outputs, ref) for a, b in zip(h_o, h_r))
        assert max_err < 1e-11


@pytest.mark.parametrize(
    "S,B,W_B,k,T,custom_theta",
    [
        (4, 8, 2, 2, 64, None),
        (3, 5, 2, 2, 55, None),
        (0, 7, 2, 3, 50, None),
        (2, 6, 1, 0, 40, None),
        (2, 4, 1, 99, 30, None),
        (2, 13, 1, 2, 45, [10.0 + m for m in range(8)]),  # Pi_B == 0
    ],
)
def test_invariants_edge_configs(S: int, B: int, W_B: int, k: int, T: int, custom_theta) -> None:
    rng = random.Random(100 + B + S)
    d = 16
    cache = DyadicKVCache(DyadicKVConfig(d=d, S=S, B=B, W_B=W_B, k=k, theta=custom_theta))
    if custom_theta is not None:
        assert not any(cache.pair_mask)
    limit = S + (k + W_B) * B
    for t in range(T):
        res = cache.step([_rand_vec(rng, d), _rand_vec(rng, d)], _rand_vec(rng, d), _rand_vec(rng, d))
        assert res.mass_total == t + 1
        assert res.min_raw_var_global >= -1e-9
        assert all(p < limit for p in res.pos_map.values())
        if res.partition.s_t <= t:
            pt = res.pos_map[t]
            for j in range(res.partition.s_t, t + 1):
                assert pt - res.pos_map[j] == t - j
        for blk in cache.blocks.values():
            for m, keep in enumerate(cache.pair_mask):
                if not keep:
                    assert blk.desc[2 * m] == 0.0 and blk.desc[2 * m + 1] == 0.0
        for rb in res.residual_buckets:
            if rb.gate:
                assert rb.mean_logit + rb.delta_b <= rb.ub_b + 1e-12


def test_sound_bounds_zero_violations() -> None:
    rng = random.Random(2026)
    d, S, B, W_B, k, T = 16, 2, 7, 2, 2, 70
    inv_sqrt_d = 1.0 / math.sqrt(d)
    cache = DyadicKVCache(DyadicKVConfig(d=d, S=S, B=B, W_B=W_B, k=k))
    mu_pre = _rand_vec(rng, d, 3.0)
    keys = []
    for t in range(T):
        k0 = [mu_pre[i] + rng.gauss(0.0, 0.8) for i in range(d)]
        kt = apply_rope(k0, t, cache.theta)
        keys.append(kt)
        cache.push(kt, _rand_vec(rng, d))

    t_eval = T - 1
    tighter = 0
    bucket_tighter = 0
    for _ in range(500):
        q = _rand_vec(rng, d, 2.5)
        q0 = apply_rope(q, -t_eval, cache.theta)
        for blk in cache.blocks.values():
            ub = cache.block_upper_bound(blk, q0, t_eval)
            exact_max = max(dot(q, keys[j]) * inv_sqrt_d for j in range(blk.start, blk.end))
            assert ub >= exact_max
            so2 = sum(
                math.hypot(q0[2 * m], q0[2 * m + 1]) * blk.r_pair_max[m]
                for m in range(d // 2)
            ) * inv_sqrt_d
            if ub < so2 - 1e-6:
                tighter += 1
        for bk in cache.forest:
            ub_b = cache.bucket_upper_bound(bk, q0, t_eval)
            exact_max = max(dot(q, keys[j]) * inv_sqrt_d for j in range(bk.start, bk.end))
            assert ub_b >= exact_max
            so2_sum = 0.0
            for m, th in enumerate(cache.theta):
                rq = math.hypot(q0[2 * m], q0[2 * m + 1])
                rk = bk.r_pair_max[m]
                sl = (1e-11 + 1e-14 * (t_eval * abs(th) + 1.0)) * rq * (rk + 1.0) + 1e-12
                so2_sum += rq * rk + sl
            so2_b = so2_sum * inv_sqrt_d
            so2_b += abs(so2_b) * 1e-12 + 1e-12
            if ub_b < so2_b - 1e-6:
                bucket_tighter += 1
    assert tighter > 0
    assert bucket_tighter > 0


def test_certified_cumulant_gate_blocks_blowup() -> None:
    rng = random.Random(7)
    d = 16
    cache = DyadicKVCache(
        DyadicKVConfig(d=d, S=2, B=8, W_B=1, k=1, gate_mode=GateMode.CERTIFIED)
    )
    for _ in range(64):
        cache.push(_rand_vec(rng, d, 2.0), _rand_vec(rng, d, 1.0))

    q_base = _rand_vec(rng, d, 1.0)
    res_mod = cache.query([[x * 0.25 for x in q_base]])
    res_hi = cache.query([[x * 100.0 for x in q_base]])

    assert res_mod.gates_active > 0
    assert res_hi.gates_blocked > 0
    assert res_hi.gates_active == 0
    assert res_hi.max_delta_b == 0.0
    assert all(math.isfinite(v) for v in res_hi.outputs[0])


def test_rem_certified_gate_regimes() -> None:
    d, S, B, W_B, k, T = 16, 0, 8, 1, 0, 24
    low_theta = [1e-4 * (m + 1) for m in range(d // 2)]
    cache = DyadicKVCache(
        DyadicKVConfig(
            d=d, S=S, B=B, W_B=W_B, k=k, theta=low_theta,
            use_quant=False, use_retrieval=False, use_memory=True,
            gate_mode=GateMode.REM_CERTIFIED,
        )
    )
    for t in range(T):
        k0 = [(-1.0 if ((t & i).bit_count() & 1) else 1.0) if t < 16 else 0.25 for i in range(d)]
        kt = apply_rope(k0, t, low_theta)
        vt = [1.0 if i == (t % d) else 0.0 for i in range(d)]
        cache.push(kt, vt)

    q_lo = [1.0] * d
    q_mid = [4.0] * d
    q_hi = [20.0] * d

    res_lo = cache.query([q_lo])
    assert len(res_lo.residual_buckets) == 1 and res_lo.residual_buckets[0].m == 16
    assert res_lo.gates_active == 1 and res_lo.gates_blocked == 0
    assert 0.0 < res_lo.residual_buckets[0].delta_b <= math.log(16.0)
    assert res_lo.residual_buckets[0].mean_logit + res_lo.residual_buckets[0].delta_b <= res_lo.residual_buckets[0].ub_b + 1e-12

    cache.cfg.gate_mode = GateMode.CERTIFIED
    res_mid_cert = cache.query([q_mid])
    assert res_mid_cert.gates_active == 1 and res_mid_cert.gates_blocked == 0
    assert res_mid_cert.residual_buckets[0].delta_b > math.log(16.0)
    assert res_mid_cert.residual_buckets[0].mean_logit + res_mid_cert.residual_buckets[0].delta_b <= res_mid_cert.residual_buckets[0].ub_b + 1e-12

    cache.cfg.gate_mode = GateMode.REM_CERTIFIED
    res_mid_rem = cache.query([q_mid])
    assert res_mid_rem.gates_active == 0 and res_mid_rem.gates_blocked == 1
    assert res_mid_rem.residual_buckets[0].gate == 0
    assert res_mid_rem.residual_buckets[0].delta_b == 0.0
    assert all(math.isfinite(v) for v in res_mid_rem.outputs[0])

    res_hi = cache.query([q_hi])
    assert res_hi.gates_active == 0 and res_hi.gates_blocked == 1
    assert res_hi.residual_buckets[0].delta_b == 0.0

    # m == 1 edge case: rem_cap == 0.0
    c1 = DyadicKVCache(
        DyadicKVConfig(
            d=d, S=0, B=1, W_B=1, k=0, theta=low_theta,
            use_quant=False, use_retrieval=False, use_memory=True,
            gate_mode=GateMode.REM_CERTIFIED,
        )
    )
    for _ in range(2):
        c1.push([1.0 + 0.5 * i for i in range(d)], [1.0] * d)
    r1 = c1.query([q_mid])
    assert len(r1.residual_buckets) == 1 and r1.residual_buckets[0].m == 1
    assert r1.residual_buckets[0].delta_b == 0.0
    assert r1.gates_active + r1.gates_blocked == 1
    assert all(math.isfinite(v) for v in r1.outputs[0])


def test_c99_python_parity_rem_and_bucket_ub() -> None:
    gcc_path = shutil.which("gcc")
    if gcc_path is None:
        pytest.skip("gcc not found on PATH")
    if os.name == "nt":
        gcc_dir = os.path.dirname(gcc_path)
        if os.path.isdir(gcc_dir):
            os.add_dll_directory(gcc_dir)

    repo_root = Path(__file__).resolve().parents[1]
    c_wrapper = r"""
#include "xeno_dyadic_kv.h"
#ifdef _WIN32
#define TEXP __declspec(dllexport)
#else
#define TEXP
#endif

TEXP int run_case(
    uint32_t d, uint32_t S, uint32_t B, uint32_t W_B, uint32_t k,
    const double *theta, int use_quant, int use_ret, int gate_mode,
    const float *keys, const float *vals, uint32_t T,
    const float *q, uint32_t n_q,
    float *out_y, uint32_t *out_active, uint32_t *out_blocked,
    double *out_max_delta, double *out_max_ub, uint32_t *out_n_res
) {
    XenoDkvConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.d = d; cfg.S = S; cfg.B = B; cfg.W_B = W_B; cfg.k = k;
    cfg.theta = theta; cfg.use_quant = use_quant; cfg.use_retrieval = use_ret;
    cfg.use_memory = 1; cfg.gate_mode = gate_mode;
    cfg.quant_bits_kv = 3u; cfg.quant_bits_desc = 4u;
    XenoDkvCache cache;
    int rc = xeno_dkv_init(&cache, &cfg);
    if (rc != XENO_DKV_OK) return rc;
    for (uint32_t t = 0u; t < T; ++t) {
        rc = xeno_dkv_push(&cache, keys + (size_t)t * d, vals + (size_t)t * d, NULL);
        if (rc != XENO_DKV_OK) { xeno_dkv_free(&cache); return rc; }
    }
    XenoDkvStepStats st;
    memset(&st, 0, sizeof(st));
    rc = xeno_dkv_query(&cache, q, n_q, -1, out_y, &st);
    if (rc == XENO_DKV_OK) {
        *out_active = st.gates_active;
        *out_blocked = st.gates_blocked;
        *out_max_delta = st.max_delta_b;
        *out_max_ub = st.max_bucket_ub;
        *out_n_res = st.n_residuals;
    }
    xeno_dkv_free(&cache);
    return rc;
}
"""
    td = Path(tempfile.mkdtemp(prefix="xeno_dkv_parity_"))
    try:
        ext = ".dll" if os.name == "nt" else ".so"
        src = td / "parity.c"
        lib_path = td / f"libparity{ext}"
        src.write_text(c_wrapper, encoding="utf-8", newline="\n")
        cmd = [
            "gcc", "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror",
            "-ffp-contract=off", "-DNDEBUG", "-shared",
            f"-I{repo_root / 'core'}", str(src), "-o", str(lib_path), "-lm",
        ]
        if os.name != "nt":
            cmd.insert(1, "-fPIC")
        subprocess.check_call(cmd)
        lib = ctypes.CDLL(str(lib_path))
        lib.run_case.argtypes = [
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float), ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.run_case.restype = ctypes.c_int

        def check_parity(
            d: int, S: int, B: int, W_B: int, k: int,
            theta: list[float], use_quant: bool, use_ret: bool, gate_mode: GateMode,
            keys_list: list[list[float]], vals_list: list[list[float]], qs_list: list[list[float]],
        ) -> None:
            T = len(keys_list)
            n_q = len(qs_list)
            keys_f = [float(ctypes.c_float(v).value) for row in keys_list for v in row]
            vals_f = [float(ctypes.c_float(v).value) for row in vals_list for v in row]
            qs_f = [float(ctypes.c_float(v).value) for row in qs_list for v in row]
            keys_c = (ctypes.c_float * len(keys_f))(*keys_f)
            vals_c = (ctypes.c_float * len(vals_f))(*vals_f)
            qs_c = (ctypes.c_float * len(qs_f))(*qs_f)
            th_c = (ctypes.c_double * len(theta))(*theta)
            y_c = (ctypes.c_float * (n_q * d))()
            act_c, blk_c, nres_c = ctypes.c_uint32(), ctypes.c_uint32(), ctypes.c_uint32()
            md_c, mub_c = ctypes.c_double(), ctypes.c_double()
            rc = lib.run_case(
                d, S, B, W_B, k, th_c, int(use_quant), int(use_ret), int(gate_mode),
                keys_c, vals_c, T, qs_c, n_q, y_c,
                ctypes.byref(act_c), ctypes.byref(blk_c),
                ctypes.byref(md_c), ctypes.byref(mub_c), ctypes.byref(nres_c),
            )
            assert rc == 0

            py_cache = DyadicKVCache(
                DyadicKVConfig(
                    d=d, S=S, B=B, W_B=W_B, k=k, theta=theta,
                    use_quant=use_quant, use_retrieval=use_ret, use_memory=True,
                    gate_mode=gate_mode,
                )
            )
            for t in range(T):
                py_cache.push(keys_f[t * d : (t + 1) * d], vals_f[t * d : (t + 1) * d])
            res = py_cache.query([qs_f[h * d : (h + 1) * d] for h in range(n_q)])

            assert len(res.residual_buckets) == nres_c.value
            assert res.gates_active == act_c.value
            assert res.gates_blocked == blk_c.value
            assert math.isclose(res.max_delta_b, md_c.value, rel_tol=1e-11, abs_tol=1e-12)
            assert math.isclose(res.max_bucket_ub, mub_c.value, rel_tol=1e-11, abs_tol=1e-12)
            for h in range(n_q):
                for i in range(d):
                    assert math.isclose(res.outputs[h][i], float(y_c[h * d + i]), rel_tol=1e-5, abs_tol=1e-5)

        # 1. Deterministic REM_CERTIFIED vs CERTIFIED regimes
        d = 16
        low_theta = [1e-4 * (m + 1) for m in range(d // 2)]
        keys_det, vals_det = [], []
        for t in range(24):
            k0 = [(-1.0 if ((t & i).bit_count() & 1) else 1.0) if t < 16 else 0.25 for i in range(d)]
            keys_det.append(apply_rope(k0, t, low_theta))
            vals_det.append([1.0 if i == (t % d) else 0.0 for i in range(d)])
        for q_scale in (1.0, 4.0, 20.0):
            for gm in (GateMode.CERTIFIED, GateMode.REM_CERTIFIED):
                check_parity(d, 0, 8, 1, 0, low_theta, False, False, gm, keys_det, vals_det, [[q_scale] * d])

        # 2. m == 1 boundary under REM_CERTIFIED
        check_parity(d, 0, 1, 1, 0, low_theta, False, False, GateMode.REM_CERTIFIED,
                     [[1.0 + 0.5 * i for i in range(d)]] * 2, [[1.0] * d] * 2, [[4.0] * d])

        # 3. Random mixed low/high-freq RoPE sequence with retrieval + quantization
        rng = random.Random(31415)
        std_theta = [10000.0 ** (-2.0 * m / d) for m in range(d // 2)]
        mu = _rand_vec(rng, d, 2.5)
        keys_r = [apply_rope([mu[i] + rng.gauss(0.0, 0.7) for i in range(d)], t, std_theta) for t in range(70)]
        vals_r = [_rand_vec(rng, d, 1.0) for _ in range(70)]
        qs_r = [_rand_vec(rng, d, 1.5) for _ in range(3)]
        check_parity(d, 2, 7, 2, 2, std_theta, True, True, GateMode.REM_CERTIFIED, keys_r, vals_r, qs_r)
        check_parity(d, 2, 7, 2, 2, std_theta, True, True, GateMode.CERTIFIED, keys_r, vals_r, qs_r)
        check_parity(d, 2, 7, 2, 2, std_theta, True, True, GateMode.REM_COV1, keys_r, vals_r, qs_r)
        check_parity(d, 2, 7, 2, 2, std_theta, False, True, GateMode.REM_COV1, keys_r, vals_r, qs_r)

        # 4. Correlated keys/values + extreme query norm (exercises v_min/v_max clipping & sinc attenuation)
        keys_c, vals_c = [], []
        for t in range(48):
            v = [rng.gauss(0.0, 1.5) for _ in range(d)]
            k0 = [0.8 * v[i] + rng.gauss(0.0, 0.4) for i in range(d)]
            keys_c.append(apply_rope(k0, t, std_theta))
            vals_c.append(v)
        check_parity(d, 2, 4, 2, 1, std_theta, False, True, GateMode.REM_COV1, keys_c, vals_c, [[x * 50.0 for x in qs_r[0]]])
        check_parity(d, 2, 4, 2, 1, std_theta, False, True, GateMode.REM_COV1, keys_c, vals_c, [qs_r[0]])
        check_parity(d, 2, 4, 2, 1, std_theta, False, True, GateMode.OFF, keys_c, vals_c, [qs_r[0]])
    finally:
        shutil.rmtree(td, ignore_errors=True)


def test_rem_cov1_guards_and_bounds() -> None:
    rng = random.Random(20261231)
    d = 16
    cache = DyadicKVCache(
        DyadicKVConfig(
            d=d, S=2, B=4, W_B=2, k=1, rope_base=1e6,
            use_quant=False, use_retrieval=True, use_memory=True,
            gate_mode=GateMode.REM_COV1,
        )
    )
    for t in range(40):
        v = [rng.gauss(0.0, 1.5) for _ in range(d)]
        k0 = [0.8 * v[i] + rng.gauss(0.0, 0.4) for i in range(d)]
        cache.push(apply_rope(k0, t, cache.theta), v)
    q_hi = [rng.gauss(0.0, 200.0) for _ in range(d)]
    res = cache.query([q_hi])
    assert res.mass_total == 40
    assert res.max_delta_b == 0.0
    assert res.gates_active + res.gates_blocked == len(res.residual_buckets)
    for rb in res.residual_buckets:
        assert rb.delta_b == 0.0
        assert rb.logit_no_m <= rb.ub_b + 1e-12
    assert all(math.isfinite(x) and abs(x) < 1e2 for x in res.outputs[0])

    # Mutating a mode-0 cache to REM_COV1 fails closed.
    c0 = DyadicKVCache(DyadicKVConfig(d=d, S=2, B=4, W_B=2, k=1, gate_mode=GateMode.OFF))
    for _ in range(16):
        c0.push(_rand_vec(rng, d), _rand_vec(rng, d))
    c0.cfg.gate_mode = GateMode.REM_COV1
    with pytest.raises(ValueError):
        c0.query([_rand_vec(rng, d)])


def test_hostile_inputs() -> None:
    with pytest.raises(ValueError):
        DyadicKVConfig(d=0, S=0, B=4, W_B=1, k=1) and DyadicKVCache(DyadicKVConfig(d=0, S=0, B=4, W_B=1, k=1))
    with pytest.raises(ValueError):
        DyadicKVCache(DyadicKVConfig(d=7, S=0, B=4, W_B=1, k=1))
    with pytest.raises(ValueError):
        DyadicKVCache(DyadicKVConfig(d=8, S=0, B=0, W_B=1, k=1))
    with pytest.raises(ValueError):
        DyadicKVCache(DyadicKVConfig(d=8, S=0, B=4, W_B=0, k=1))
    with pytest.raises(ValueError):
        DyadicKVCache(DyadicKVConfig(d=8, S=0, B=4, W_B=1, k=1, gate_mode=5))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        DyadicKVCache(DyadicKVConfig(d=8, S=0, B=4, W_B=1, k=1, gate_mode=-1))  # type: ignore[arg-type]

    cache = DyadicKVCache(DyadicKVConfig(d=8, S=2, B=4, W_B=1, k=1))
    with pytest.raises(ValueError):
        cache.push([float("nan")] + [0.0] * 7, [0.0] * 8)
    with pytest.raises(ValueError):
        cache.push([0.0] * 8, [float("inf")] + [0.0] * 7)
    with pytest.raises(ValueError):
        cache.query([[0.0] * 8])
