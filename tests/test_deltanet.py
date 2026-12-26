"""Tests for xeno_py.deltanet (native C99 parity + zero-PyTorch import)."""

import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "xeno_py"))

from xeno_py.deltanet import deltanet_decode_step, load_deltanet_lib, rmsnorm_1pw


def _silu(x):
    return x / (1.0 + np.exp(-x))


def _ref_step_f64(mixed_qkv, conv_state, conv_w, a_in, b_in, a_log, dt_bias, z_in, norm_w, rec_state, Hk, Hv, Dk, Dv, eps=1e-6):
    L = conv_state.shape[1]
    if L > 1:
        conv_state[:, :-1] = conv_state[:, 1:]
    conv_state[:, -1] = mixed_qkv.astype(np.float64)
    qkv = _silu(np.sum(conv_state * conv_w.astype(np.float64), axis=1))
    key_dim = Hk * Dk
    group = Hv // Hk
    inv_sqrt_dk = 1.0 / np.sqrt(float(Dk))
    out = np.empty((Hv, Dv), dtype=np.float64)
    z2 = z_in.astype(np.float64).reshape(Hv, Dv)
    nw = norm_w.astype(np.float64)
    for h in range(Hv):
        hk = h // group
        qr = qkv[hk * Dk : (hk + 1) * Dk]
        kr = qkv[key_dim + hk * Dk : key_dim + (hk + 1) * Dk]
        vr = qkv[2 * key_dim + h * Dv : 2 * key_dim + (h + 1) * Dv]
        ql = qr / np.sqrt(np.sum(qr * qr) + 1e-6) * inv_sqrt_dk
        kl = kr / np.sqrt(np.sum(kr * kr) + 1e-6)
        beta = 1.0 / (1.0 + np.exp(-float(b_in[h])))
        x_sp = float(a_in[h]) + float(dt_bias[h])
        sp = x_sp if x_sp > 20.0 else float(np.log1p(np.exp(x_sp)))
        decay = float(np.exp(-np.exp(float(a_log[h])) * sp))
        S = rec_state[h] * decay
        delta = (vr - (kl @ S)) * beta
        S = S + np.outer(kl, delta)
        rec_state[h] = S
        o_raw = ql @ S
        inv_rms = 1.0 / np.sqrt(np.mean(o_raw * o_raw) + eps)
        out[h] = (o_raw * inv_rms) * nw * _silu(z2[h])
    return out.reshape(-1)


def test_deltanet_native_loaded():
    lib = load_deltanet_lib()
    assert lib is not None, "Expected native libxeno_deltanet to compile and load"


def test_deltanet_qwen35_geometry_parity():
    rng = np.random.default_rng(42)
    Hk, Hv, Dk, Dv, L = 16, 16, 128, 128, 4
    D_conv = 2 * Hk * Dk + Hv * Dv
    conv_st = rng.normal(0, 0.3, (D_conv, L)).astype(np.float32)
    conv_ref = conv_st.astype(np.float64).copy()
    conv_w = rng.normal(0, 0.2, (D_conv, L)).astype(np.float32)
    a_log = rng.normal(-1.0, 0.3, (Hv,)).astype(np.float32)
    dt_bias = rng.normal(0.0, 0.3, (Hv,)).astype(np.float32)
    norm_w = (1.0 + rng.normal(0, 0.2, (Dv,))).astype(np.float32)
    rec_st = rng.normal(0, 0.1, (Hv, Dk, Dv)).astype(np.float32)
    rec_ref = rec_st.astype(np.float64).copy()

    for _ in range(4):
        mixed = rng.normal(0, 0.5, (D_conv,)).astype(np.float32)
        z_in = rng.normal(0, 0.8, (Hv * Dv,)).astype(np.float32)
        a_in = rng.normal(0, 0.8, (Hv,)).astype(np.float32)
        b_in = rng.normal(0, 0.8, (Hv,)).astype(np.float32)

        out = deltanet_decode_step(
            mixed, conv_st, conv_w, a_in, b_in, a_log, dt_bias, z_in, norm_w, rec_st,
            Hk=Hk, Hv=Hv, Dk=Dk, Dv=Dv,
        )
        ref = _ref_step_f64(
            mixed, conv_ref, conv_w, a_in, b_in, a_log, dt_bias, z_in, norm_w, rec_ref,
            Hk, Hv, Dk, Dv,
        )
        assert np.max(np.abs(out.astype(np.float64) - ref)) < 1e-5
        assert np.max(np.abs(rec_st.astype(np.float64) - rec_ref)) < 1e-5
        assert np.max(np.abs(conv_st.astype(np.float64) - conv_ref)) < 1e-5


def test_deltanet_grouped_heads_parity():
    rng = np.random.default_rng(7)
    Hk, Hv, Dk, Dv, L = 4, 8, 64, 64, 4
    D_conv = 2 * Hk * Dk + Hv * Dv
    conv_st = rng.normal(0, 0.3, (D_conv, L)).astype(np.float32)
    conv_ref = conv_st.astype(np.float64).copy()
    conv_w = rng.normal(0, 0.2, (D_conv, L)).astype(np.float32)
    a_log = rng.normal(-1.0, 0.3, (Hv,)).astype(np.float32)
    dt_bias = rng.normal(0.0, 0.3, (Hv,)).astype(np.float32)
    norm_w = (1.0 + rng.normal(0, 0.2, (Dv,))).astype(np.float32)
    rec_st = rng.normal(0, 0.1, (Hv, Dk, Dv)).astype(np.float32)
    rec_ref = rec_st.astype(np.float64).copy()

    mixed = rng.normal(0, 0.5, (D_conv,)).astype(np.float32)
    z_in = rng.normal(0, 0.8, (Hv * Dv,)).astype(np.float32)
    a_in = rng.normal(0, 0.8, (Hv,)).astype(np.float32)
    b_in = rng.normal(0, 0.8, (Hv,)).astype(np.float32)

    out = deltanet_decode_step(
        mixed, conv_st, conv_w, a_in, b_in, a_log, dt_bias, z_in, norm_w, rec_st
    )
    ref = _ref_step_f64(
        mixed, conv_ref, conv_w, a_in, b_in, a_log, dt_bias, z_in, norm_w, rec_ref,
        Hk, Hv, Dk, Dv,
    )
    assert np.max(np.abs(out.astype(np.float64) - ref)) < 1e-5


def test_rmsnorm_1pw_parity():
    rng = np.random.default_rng(123)
    for d in (1024, 13):
        x = rng.normal(0, 1.5, (4, d)).astype(np.float32)
        w = rng.normal(0, 0.4, (d,)).astype(np.float32)
        y = rmsnorm_1pw(x, w, eps=1e-6)
        xf, wf = x.astype(np.float64), w.astype(np.float64)
        ref = xf / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + 1e-6) * (1.0 + wf)
        assert np.max(np.abs(y.astype(np.float64) - ref)) < 1e-5


def test_deltanet_verify_chunk_and_state_vault():
    from xeno_py.deltanet import DeltaNetStateVault, deltanet_state_xor, deltanet_verify_chunk

    rng = np.random.default_rng(2026)
    K, Hk, Hv, Dk, Dv, L = 8, 4, 8, 64, 64, 4
    D_conv = 2 * Hk * Dk + Hv * Dv
    conv_root = rng.normal(0, 0.3, (D_conv, L)).astype(np.float32)
    conv_w = rng.normal(0, 0.2, (D_conv, L)).astype(np.float32)
    a_log = rng.normal(-1.0, 0.3, (Hv,)).astype(np.float32)
    dt_bias = rng.normal(0.0, 0.3, (Hv,)).astype(np.float32)
    norm_w = (1.0 + rng.normal(0, 0.2, (Dv,))).astype(np.float32)
    rec_root = rng.normal(0, 0.1, (Hv, Dk, Dv)).astype(np.float32)

    mixed = rng.normal(0, 0.5, (K, D_conv)).astype(np.float32)
    z_in = rng.normal(0, 0.8, (K, Hv * Dv)).astype(np.float32)
    a_in = rng.normal(0, 0.8, (K, Hv)).astype(np.float32)
    b_in = rng.normal(0, 0.8, (K, Hv)).astype(np.float32)

    conv_seq, rec_seq = conv_root.copy(), rec_root.copy()
    out_seq = np.stack([
        deltanet_decode_step(
            mixed[t], conv_seq, conv_w, a_in[t], b_in[t], a_log, dt_bias, z_in[t], norm_w, rec_seq,
            Hk=Hk, Hv=Hv, Dk=Dk, Dv=Dv,
        )
        for t in range(K)
    ])

    conv_chk, rec_chk = conv_root.copy(), rec_root.copy()
    out_chk = deltanet_verify_chunk(
        mixed, conv_chk, conv_w, a_in, b_in, a_log, dt_bias, z_in, norm_w, rec_chk,
        Hk=Hk, Hv=Hv, Dk=Dk, Dv=Dv,
    )
    assert np.max(np.abs(out_chk - out_seq)) < 1e-5
    assert np.max(np.abs(rec_chk - rec_seq)) < 1e-5
    assert np.max(np.abs(conv_chk - conv_seq)) < 1e-5

    # Bit-exact XOR-delta + StateVault rollback
    dx = deltanet_state_xor(rec_root, rec_chk)
    assert np.array_equal(deltanet_state_xor(rec_root, dx), rec_chk)

    vault = DeltaNetStateVault(rec_root, conv_root)
    vault.save_branch("b1", rec_chk, conv_chk)
    # Diverge further and verify bit-exact restore of both root and b1
    r_mut, c_mut = rec_chk.copy(), conv_chk.copy()
    _ = deltanet_decode_step(
        mixed[0], c_mut, conv_w, a_in[0], b_in[0], a_log, dt_bias, z_in[0], norm_w, r_mut,
        Hk=Hk, Hv=Hv, Dk=Dk, Dv=Dv,
    )
    vault.save_branch("b2", r_mut, c_mut, parent="b1")
    vault.restore_into("b1", r_mut, c_mut)
    assert np.array_equal(r_mut, rec_chk)
    assert np.array_equal(c_mut, conv_chk)
    vault.restore_into("root", r_mut, c_mut)
    assert np.array_equal(r_mut, rec_root)
    assert np.array_equal(c_mut, conv_root)
    assert vault.compression_ratio < 1.0


def test_zero_pytorch_import():
    code = (
        "import sys; sys.modules['torch'] = None; "
        f"sys.path.insert(0, {str(REPO / 'xeno_py')!r}); "
        "import xeno_py; "
        "assert hasattr(xeno_py, 'deltanet_decode_step'); "
        "assert hasattr(xeno_py, 'deltanet_verify_chunk'); "
        "assert hasattr(xeno_py, 'deltanet_state_xor'); "
        "assert hasattr(xeno_py, 'DeltaNetStateVault'); "
        "assert hasattr(xeno_py, 'rmsnorm_1pw'); "
        "assert hasattr(xeno_py, 'patch_qwen35_deltanet')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
