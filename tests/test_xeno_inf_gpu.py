"""Bit-exactness of the torch (GPU-capable) v3 decoder against the C codec.

Every block mode (0x00..0x07) is exercised by a crafted distribution, decoded
with ``xeno_inf_gpu.decode_rows`` and compared bit-for-bit with
``XenoInfLinear.rehydrate()`` (the C ``xeno_v3_unpack_bf16``). The same code
path runs on CUDA in the T4 notebook; here it is verified on CPU.
"""
import importlib
import os
import sys

import pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

import xnt as q  # noqa: E402

xi = q._pkg().xeno_inf
xg = importlib.import_module(q._pkg().__name__ + ".xeno_inf_gpu")

try:
    LIB = xi.load_spear_lib()
except Exception as exc:  # pragma: no cover - no gcc / no prebuilt .so
    pytest.skip(f"xeno_spear_v3 unavailable: {exc}", allow_module_level=True)


def _bf16(shape, seed=0, scale=0.02):
    g = np.random.default_rng(seed)
    x = g.standard_normal(shape, dtype=np.float32) * scale
    u = x.view(np.uint32)
    raw = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    return torch.from_numpy(raw.view(np.int16)).view(torch.bfloat16).reshape(shape)


def _words(w16):
    w16 = np.ascontiguousarray(w16, dtype=np.uint16)
    return torch.from_numpy(w16.view(np.int16)).view(torch.bfloat16)


def _letters(rng, shape):
    return (rng.integers(0, 128, shape) | (rng.integers(0, 2, shape) << 15)).astype(np.uint16)


def _modes(lin):
    s = lin.w_cmp.numpy()
    ro = lin.row_offsets.numpy()
    offs = xg.parse_block_offsets(s, ro, 0, lin.out_features, lin.in_features)
    vals, counts = np.unique(s[offs], return_counts=True)
    return {int(v) for v in vals}


def _cases():
    """One tensor per block mode, crafted so the planner must pick it."""
    rng = np.random.default_rng(11)
    shape = (32, 512)
    cases = {}
    cases[0x00] = torch.full(shape, 0.5, dtype=torch.bfloat16)
    cases[0x05] = torch.zeros(shape, dtype=torch.bfloat16)
    cases[0x01] = (torch.round(_bf16(shape, 5).float() * 64) / 64).to(torch.bfloat16)
    exps = np.random.default_rng(1).choice(np.arange(60, 200), 16, replace=False)
    e = exps[rng.integers(0, 16, shape)]
    cases[0x02] = _words((e << 7) | _letters(rng, shape))
    cases[0x03] = _words(rng.integers(0, 65536, shape).astype(np.uint16))
    u = rng.random(shape)
    e = np.where(u < 0.03, 90, np.where(u < 0.06, 200, rng.choice([120, 128, 140], shape)))
    cases[0x04] = _words((e << 7) | _letters(rng, shape))
    e = 128 + rng.integers(0, 14, shape)
    cases[0x06] = _words((e << 7) | _letters(rng, shape))
    cases[0x07] = _bf16((64, 768), 0, 0.02)
    vals = np.array([-1.0, 0.0, 1.0], dtype=np.float32)
    cases[0x08] = torch.from_numpy(vals[rng.integers(0, 3, shape)]).to(torch.bfloat16)
    return cases


@pytest.mark.parametrize("mode", [0, 1, 2, 3, 4, 5, 6, 7, 8])
def test_torch_decode_is_bit_exact_for_every_block_mode(mode):
    w = _cases()[mode]
    lin = xi.XenoInfLinear.from_bf16(w, lib=LIB, verify=True)
    assert mode in _modes(lin), f"crafted case no longer produces mode 0x{mode:02x}"
    ref = lin.rehydrate()
    got = xg.decode_rows(lin.w_cmp, lin.row_offsets, 0, lin.out_features,
                         lin.in_features, "cpu")
    assert torch.equal(got.view(torch.uint16), ref.view(torch.uint16))


def test_torch_decode_sub_range_matches_slice():
    w = _bf16((257, 768), 3)
    lin = xi.XenoInfLinear.from_bf16(w, lib=LIB, verify=True)
    ref = lin.rehydrate()
    got = xg.decode_rows(lin.w_cmp, lin.row_offsets, 7, 100, 768, "cpu")
    assert torch.equal(got.view(torch.uint16), ref[7:107].view(torch.uint16))


def test_torch_decode_rejects_tail_columns():
    w = _bf16((16, 512), 4)[:, :448]  # 448 = 256 + 3*64: sub-block tail path
    lin = xi.XenoInfLinear.from_bf16(w, lib=LIB, verify=True)
    with pytest.raises(NotImplementedError):
        xg.decode_rows(lin.w_cmp, lin.row_offsets, 0, 16, 448, "cpu")


def test_from_bf16_accepts_a_non_contiguous_weight():
    """The packer gets a dense host copy whatever the input layout/stride."""
    w = _bf16((96, 512), 7)[:, ::2]  # strided view, 96 x 256
    lin = xi.XenoInfLinear.from_bf16(w, lib=LIB, verify=True)
    assert lin.in_features == 256
    assert torch.equal(lin.rehydrate().view(torch.uint16), w.contiguous().view(torch.uint16))


def test_module_move_keeps_packed_weights_on_host():
    """The compressed stream stays CPU/uint8 when the module changes dtype or device."""
    w = _bf16((64, 512), 6)
    lin = xi.XenoInfLinear.from_bf16(w, bias=torch.randn(64), lib=LIB)
    lin.to(torch.float16)
    assert lin.w_cmp.dtype == torch.uint8 and lin.w_cmp.device.type == "cpu"
    assert lin.row_offsets.dtype == torch.int64 and lin.row_offsets.device.type == "cpu"
    assert lin.bias.dtype == torch.float16


def test_forward_chunked_uses_torch_decode_and_matches_native():
    w = _bf16((300, 512), 3)
    lin = xi.XenoInfLinear.from_bf16(w, lib=LIB)
    torch.manual_seed(0)
    x = torch.randn(3, 512, dtype=torch.bfloat16)
    with torch.inference_mode():
        native = lin(x)
        chunked = lin._forward_chunked(x, row_chunk=64, device_decode=True)
    ref = torch.nn.functional.linear(x.float(), w.float())
    assert (chunked.float() - native.float()).abs().max() < 1e-2
    assert (chunked.float() - ref).abs().max() < 1e-2
