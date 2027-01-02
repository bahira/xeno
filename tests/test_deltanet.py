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


def _write_test_safetensors(path, tensors: dict) -> None:
    import json
    import struct

    header = {}
    chunks = []
    offset = 0
    for name, (arr, dtype_tag) in tensors.items():
        raw = arr.tobytes()
        header[name] = {
            "dtype": dtype_tag,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        for c in chunks:
            fh.write(c)


def test_deltanet_state_edit_parity_and_noop(monkeypatch):
    from xeno_py.deltanet import deltanet_state_edit

    rng = np.random.default_rng(77)
    Hv, Dk, Dv = 8, 16, 19  # Dv=19 tests AVX2 + scalar tail
    rec0 = rng.normal(0.0, 0.25, (Hv, Dk, Dv)).astype(np.float32)
    rec0[0, 0, :] = 0.0  # zero row checks eps guard in norm-preserved mode
    bias = rng.normal(0.0, 0.5, (Hv, Dk, Dv)).astype(np.float32)
    gate = rng.normal(0.0, 0.3, (Hv, Dk, 1)).astype(np.float32)

    # strength=0.0 is a bit-exact no-op
    noop = rec0.copy()
    deltanet_state_edit(noop, bias=bias, gate=gate, strength=0.0, scale=0.07)
    assert np.array_equal(noop, rec0)

    for preserve in (False, True):
        nat = rec0.copy()
        ref = rec0.copy()
        monkeypatch.delenv("XENO_DELTANET_FORCE_NUMPY", raising=False)
        deltanet_state_edit(nat, bias=bias, gate=gate, strength=0.75, scale=0.07, preserve_row_norm=preserve)
        monkeypatch.setenv("XENO_DELTANET_FORCE_NUMPY", "1")
        deltanet_state_edit(ref, bias=bias, gate=gate, strength=0.75, scale=0.07, preserve_row_norm=preserve)
        monkeypatch.delenv("XENO_DELTANET_FORCE_NUMPY", raising=False)
        assert np.all(np.isfinite(nat))
        assert np.max(np.abs(nat - ref)) < 1e-5
        if preserve:
            n0 = np.linalg.norm(rec0[1:].astype(np.float64), axis=-1)
            n1 = np.linalg.norm(nat[1:].astype(np.float64), axis=-1)
            assert np.max(np.abs(n1 - n0) / np.maximum(n0, 1e-12)) < 1e-5


def test_deltanet_state_edit_safetensors_and_reversible_vault(tmp_path):
    import json
    from xeno_py.deltanet import DeltaNetStateEdit, DeltaNetStateVault, deltanet_state_edit

    rng = np.random.default_rng(123)
    layers = [0, 2, 5]
    Hv, Dk, Dv = 4, 8, 16
    B = rng.normal(0.0, 0.2, (len(layers), Hv, Dk, Dv)).astype("<f4")
    G = rng.normal(0.0, 0.1, (len(layers), Hv, Dk, 1)).astype("<f4")
    st_path = tmp_path / "lptune_synth.safetensors"
    cfg_path = tmp_path / "config.json"
    _write_test_safetensors(st_path, {"B": (B, "F32"), "G": (G, "F32")})
    cfg_path.write_text(json.dumps({"layers": layers, "scale": 0.07, "strength": 0.8, "epsilon": 1e-12}))

    adapter = DeltaNetStateEdit.from_safetensors(st_path, cfg_path)
    assert adapter.layers == (0, 2, 5)
    rec = rng.normal(0.0, 0.1, (Hv, Dk, Dv)).astype(np.float32)
    rec_orig = rec.copy()
    assert not adapter.apply_layer(1, rec)
    assert np.array_equal(rec, rec_orig)
    assert adapter.apply_layer(2, rec)
    assert not np.array_equal(rec, rec_orig)

    # Reversible edit + bit-exact rollback via DeltaNetStateVault
    Hk, L = 4, 4
    D_conv = 2 * Hk * Dk + Hv * Dv
    conv = rng.normal(0.0, 0.3, (D_conv, L)).astype(np.float32)
    conv_orig = conv.copy()
    rec_live = rec_orig.copy()
    vault = DeltaNetStateVault(rec_live, conv)
    info = vault.apply_reversible_edit("steer_l2", rec_live, conv, bias=B[1], gate=G[1], strength=1.0, scale=0.07)
    assert info["branch"] == "steer_l2"
    assert not np.array_equal(rec_live, rec_orig)
    assert np.array_equal(conv, conv_orig)  # conv_state untouched

    # Verify edited state matches direct edit
    rec_direct = rec_orig.copy()
    deltanet_state_edit(rec_direct, bias=B[1], gate=G[1], strength=1.0, scale=0.07)
    assert np.array_equal(rec_live, rec_direct)

    # Bit-exact rollback
    vault.rollback_edit("steer_l2", rec_live, conv)
    assert np.array_equal(rec_live, rec_orig)
    assert np.array_equal(conv, conv_orig)


def test_patch_qwen35_deltanet_state_edit_hook_and_rollback():
    import pytest

    torch = pytest.importorskip("torch")
    from xeno_py.deltanet import DeltaNetStateEdit, patch_qwen35_deltanet

    torch.manual_seed(0)
    Hk, Hv, Dk, Dv, Lc = 2, 2, 8, 8, 4
    d_conv = 2 * Hk * Dk + Hv * Dv

    class _FakeCache:
        def __init__(self):
            self.rec = torch.randn((Hv, Dk, Dv), dtype=torch.float32) * 0.1
            self.conv = torch.randn((d_conv, Lc), dtype=torch.float32) * 0.1

        def get_recurrent_state(self, layer_idx, state_idx=0):
            return self.rec if layer_idx == 2 else None

        def get_conv_state(self, layer_idx, state_idx=0):
            return self.conv if layer_idx == 2 else None

    class _FakeConv:
        def __init__(self):
            self.weight = torch.randn((d_conv, 1, Lc), dtype=torch.float32) * 0.05

    class _FakeNorm:
        def __init__(self):
            self.weight = torch.ones((Dv,), dtype=torch.float32)
            self.variance_epsilon = 1e-6

    class Qwen3_5GatedDeltaNet(torch.nn.Module):
        def __init__(self, layer_idx: int):
            super().__init__()
            self.layer_idx = layer_idx
            self.num_k_heads = Hk
            self.num_v_heads = Hv
            self.head_k_dim = Dk
            self.head_v_dim = Dv
            self.conv1d = _FakeConv()
            self.A_log = torch.zeros((Hv,), dtype=torch.float32)
            self.dt_bias = torch.zeros((Hv,), dtype=torch.float32)
            self.norm = _FakeNorm()
            self.in_proj_qkv = torch.nn.Linear(Hv * Dv, d_conv, bias=False)
            self.in_proj_z = torch.nn.Linear(Hv * Dv, Hv * Dv, bias=False)
            self.in_proj_b = torch.nn.Linear(Hv * Dv, Hv, bias=False)
            self.in_proj_a = torch.nn.Linear(Hv * Dv, Hv, bias=False)
            self.out_proj = torch.nn.Linear(Hv * Dv, Hv * Dv, bias=False)

        def forward(self, hidden_states, cache_params=None, cache_position=None, attention_mask=None, **kwargs):
            return hidden_states

    model = torch.nn.Sequential(Qwen3_5GatedDeltaNet(2))
    rng = np.random.default_rng(9)
    B = rng.normal(0.0, 0.3, (1, Hv, Dk, Dv)).astype(np.float32)
    G = rng.normal(0.0, 0.2, (1, Hv, Dk)).astype(np.float32)
    adapter = DeltaNetStateEdit([2], bias=B, gate=G, scale=0.07, strength=1.0)
    n_dn, n_rms = patch_qwen35_deltanet(model, state_edit=adapter, vault_rollback=True)
    assert (n_dn, n_rms) == (1, 0)

    cache = _FakeCache()
    rec_pre = cache.rec.numpy().copy()
    conv_pre = cache.conv.numpy().copy()

    # Prefill (seq_len=4) triggers one-shot edit once
    _ = model[0](torch.randn((1, 4, Hv * Dv)), cache_params=cache)
    rec_after_first = cache.rec.numpy().copy()
    assert not np.array_equal(rec_after_first, rec_pre)
    assert np.array_equal(cache.conv.numpy(), conv_pre)

    # Second prefill on same cache is a no-op (already edited once)
    _ = model[0](torch.randn((1, 4, Hv * Dv)), cache_params=cache)
    assert np.array_equal(cache.rec.numpy(), rec_after_first)

    # Rollback restores exact pre-edit state bit-identically
    ctrl = model._xeno_deltanet_edit
    restored = ctrl.rollback(cache)
    assert restored == 1
    assert np.array_equal(cache.rec.numpy(), rec_pre)
    assert np.array_equal(cache.conv.numpy(), conv_pre)

    # reset() re-arms the one-shot hook
    ctrl.reset()
    _ = model[0](torch.randn((1, 3, Hv * Dv)), cache_params=cache)
    assert np.array_equal(cache.rec.numpy(), rec_after_first)


def test_zero_pytorch_import():
    code = (
        "import sys; sys.modules['torch'] = None; "
        f"sys.path.insert(0, {str(REPO / 'xeno_py')!r}); "
        "import xeno_py; "
        "assert hasattr(xeno_py, 'deltanet_decode_step'); "
        "assert hasattr(xeno_py, 'deltanet_verify_chunk'); "
        "assert hasattr(xeno_py, 'deltanet_state_xor'); "
        "assert hasattr(xeno_py, 'deltanet_state_edit'); "
        "assert hasattr(xeno_py, 'DeltaNetStateEdit'); "
        "assert hasattr(xeno_py, 'DeltaNetStateVault'); "
        "assert hasattr(xeno_py, 'rmsnorm_1pw'); "
        "assert hasattr(xeno_py, 'patch_qwen35_deltanet'); "
        "assert hasattr(xeno_py, 'deltanet_tree_verify'); "
        "assert hasattr(xeno_py, 'deltanet_tree_commit')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_bole_tree_verify_and_commit():
    from xeno_py.deltanet import (
        deltanet_decode_step,
        deltanet_tree_commit,
        deltanet_tree_verify,
    )

    rng = np.random.default_rng(314)
    Hk, Hv, Dk, Dv, L_conv = 2, 4, 8, 8, 4
    d_conv = 2 * Hk * Dk + Hv * Dv
    parent = np.array([-1, 0, 0, 1, 1, 2, 3], dtype=np.int32)
    T = len(parent)

    mq = rng.normal(0.0, 0.4, (T, d_conv)).astype(np.float32)
    conv_state0 = rng.normal(0.0, 0.3, (d_conv, L_conv)).astype(np.float32)
    conv_w = rng.normal(0.0, 0.2, (d_conv, L_conv)).astype(np.float32)
    a_in = rng.normal(0.0, 0.5, (T, Hv)).astype(np.float32)
    b_in = rng.normal(0.0, 0.5, (T, Hv)).astype(np.float32)
    A_log = rng.normal(-1.0, 0.2, (Hv,)).astype(np.float32)
    dt_bias = rng.normal(0.0, 0.2, (Hv,)).astype(np.float32)
    z_in = rng.normal(0.0, 0.5, (T, Hv * Dv)).astype(np.float32)
    norm_w = rng.normal(1.0, 0.1, (Dv,)).astype(np.float32)
    rec_state0 = rng.normal(0.0, 0.2, (Hv, Dk, Dv)).astype(np.float32)

    cst_nat, rec_nat = conv_state0.copy(), rec_state0.copy()
    cst_py, rec_py = conv_state0.copy(), rec_state0.copy()

    out_nat, u_nat, k_nat, ld_nat = deltanet_tree_verify(
        mq, cst_nat, conv_w, a_in, b_in, A_log, dt_bias, z_in, norm_w, rec_nat, parent,
        Hk=Hk, Hv=Hv, Dk=Dk, Dv=Dv, L_conv=L_conv, use_native=True,
    )
    out_py, u_py, k_py, ld_py = deltanet_tree_verify(
        mq, cst_py, conv_w, a_in, b_in, A_log, dt_bias, z_in, norm_w, rec_py, parent,
        Hk=Hk, Hv=Hv, Dk=Dk, Dv=Dv, L_conv=L_conv, use_native=False,
    )

    # Read-only verify contract.
    assert np.array_equal(cst_nat, conv_state0)
    assert np.array_equal(rec_nat, rec_state0)
    # Native vs pure-NumPy parity.
    assert np.max(np.abs(out_nat - out_py)) < 1e-4
    assert np.max(np.abs(u_nat - u_py)) < 1e-4
    assert np.max(np.abs(k_nat - k_py)) < 1e-4
    assert np.max(np.abs(ld_nat - ld_py)) < 1e-4

    # Sibling isolation: perturb nodes [2, 5] (non-ancestors of [0, 1, 3, 6]).
    accepted = [0, 1, 3, 6]
    mq_pert = mq.copy()
    mq_pert[[2, 5]] += 50.0
    out_pert, _, _, _ = deltanet_tree_verify(
        mq_pert, conv_state0.copy(), conv_w, a_in, b_in, A_log, dt_bias, z_in, norm_w, rec_state0.copy(), parent,
        Hk=Hk, Hv=Hv, Dk=Dk, Dv=Dv, L_conv=L_conv, use_native=True,
    )
    assert float(np.max(np.abs(out_nat[accepted] - out_pert[accepted]))) == 0.0

    # Commit parity vs sequential deltanet_decode_step along accepted branch.
    cst_seq, rec_seq = conv_state0.copy(), rec_state0.copy()
    seq_outs = []
    for node in accepted:
        y_step = deltanet_decode_step(
            mq[node], cst_seq, conv_w, a_in[node], b_in[node],
            A_log, dt_bias, z_in[node], norm_w, rec_seq,
            Hk=Hk, Hv=Hv, Dk=Dk, Dv=Dv,
        )
        seq_outs.append(y_step)
    seq_out_arr = np.stack(seq_outs, axis=0)
    assert np.max(np.abs(out_nat[accepted] - seq_out_arr)) < 1e-4

    deltanet_tree_commit(
        mq, cst_nat, k_nat, u_nat, ld_nat, parent, accepted, rec_nat,
        Hk=Hk, Hv=Hv, Dk=Dk, Dv=Dv, L_conv=L_conv, use_native=True,
    )
    deltanet_tree_commit(
        mq, cst_py, k_py, u_py, ld_py, parent, accepted, rec_py,
        Hk=Hk, Hv=Hv, Dk=Dk, Dv=Dv, L_conv=L_conv, use_native=False,
    )
    assert np.max(np.abs(cst_nat - cst_seq)) < 1e-5
    assert np.max(np.abs(rec_nat - rec_seq)) < 1e-4
    assert np.max(np.abs(cst_nat - cst_py)) < 1e-5
    assert np.max(np.abs(rec_nat - rec_py)) < 1e-4

