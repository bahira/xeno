"""Tests for ``XenoInfLinear`` (compressed-RAM linear layers) and the .xnt attach.

The library is built on demand from ``core/bf16`` when no prebuilt
``libxeno_spear_v3`` is available, so these tests skip cleanly on toolchains
without gcc.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

import qwen4_xnt as q  # noqa: E402

xi = q._pkg().xeno_inf

try:
    LIB = xi.load_spear_lib()
except Exception as exc:  # pragma: no cover - no gcc / no prebuilt .so
    pytest.skip(f"xeno_spear_v3 unavailable: {exc}", allow_module_level=True)


def _bf16(shape, seed=0, scale=0.02):
    g = np.random.default_rng(seed)
    x = (g.standard_normal(shape, dtype=np.float32) * scale)
    u = x.view(np.uint32)
    raw = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    return torch.from_numpy(raw.view(np.int16)).view(torch.bfloat16).reshape(shape)


def test_pack_is_lossless_and_compresses():
    w = _bf16((512, 1024))
    lin = xi.XenoInfLinear.from_bf16(w, lib=LIB, verify=True)
    assert torch.equal(lin.rehydrate().view(torch.uint16), w.view(torch.uint16))
    assert lin.compressed_bytes < w.numel() * 2
    assert 0.55 < lin.ratio < 0.78


def test_forward_matches_f_linear_within_ulp():
    w = _bf16((256, 512), seed=1)
    torch.manual_seed(0)
    bias = torch.randn(256, dtype=torch.float32)
    lin = xi.XenoInfLinear.from_bf16(w, bias=bias, lib=LIB)
    x = torch.randn(4, 512, dtype=torch.bfloat16)
    with torch.inference_mode():
        got = lin(x)
        ref = torch.nn.functional.linear(x.float(), w.float(), bias)
    assert got.dtype == torch.bfloat16 and got.shape == (4, 256)
    # The kernel accumulates in fp32 in a different order: equivalent, not identical.
    assert (got.float() - ref).abs().max() < 1e-2


def _ulp_diff(a, b):
    """Max ULP distance between two bf16 tensors (0 == bit-identical)."""
    return int((a.view(torch.uint16).to(torch.int32) - b.view(torch.uint16).to(torch.int32)).abs().max())


def test_forward_single_token_matches_reference():
    """batch=1 on a narrow matrix: equivalent to F.linear, within a few ULP.

    Not compared bit-exactly on purpose: oneDNN picks its kernel/blocking from
    tensor *alignment*, so F.linear itself can land 1 ULP away from the XENO
    accumulation order depending on where the allocator put the tensors in a
    given process (measured: stable within a process, sometimes 1 ULP across
    processes). The weights, for their part, are proven bit-exact.
    """
    w = _bf16((64, 256), seed=2)
    lin = xi.XenoInfLinear.from_bf16(w, lib=LIB)
    x = torch.randn(1, 256, dtype=torch.bfloat16)
    with torch.inference_mode():
        got = lin(x)
        ref = torch.nn.functional.linear(x, w)
    assert _ulp_diff(got, ref) <= 4
    assert (got.float() - ref.float()).abs().max() < 1e-2


def test_ternary_weights_use_the_2bit_palette_mode():
    """{-1,0,1} blocks hit mode 0x08: 73 B per 256 weights instead of 325."""
    g = np.random.default_rng(7)
    vals = np.array([-1.0, 0.0, 1.0], dtype=np.float32)
    w = torch.from_numpy(vals[g.integers(0, 3, (256, 512))]).to(torch.bfloat16)
    lin = xi.XenoInfLinear.from_bf16(w, lib=LIB, verify=True)
    assert torch.equal(lin.rehydrate().view(torch.uint16), w.view(torch.uint16))
    assert lin.ratio < 0.16  # 73 B / 256 weights = 14.3 %
    x = torch.randn(4, 512, dtype=torch.bfloat16)
    with torch.inference_mode():
        got = lin(x)        # batch > 1: decode_row_v3_to_fp32 path
        one = lin(x[:1])    # batch 1: fused dot path
        ref = torch.nn.functional.linear(x, w)
    assert _ulp_diff(got, ref) <= 4
    assert _ulp_diff(one, ref[:1]) <= 4


def test_chunked_forward_matches_native_path():
    """The GPU path (chunked decode + matmul) matches the fused CPU path.

    Not compared bit-exactly: both decode the same bit-exact weights, but the
    matmul accumulates in a different order, so bf16 rounding can differ by 1
    ULP (same contract as the F.linear tests above)."""
    w = _bf16((300, 512), seed=3)
    lin = xi.XenoInfLinear.from_bf16(w, lib=LIB)
    torch.manual_seed(0)
    x = torch.randn(3, 512, dtype=torch.bfloat16)
    with torch.inference_mode():
        native = lin(x)
        chunked = lin._forward_chunked(x, row_chunk=64)  # 5 chunks
    ref = torch.nn.functional.linear(x.float(), w.float())
    assert (chunked.float() - native.float()).abs().max() < 1e-2
    assert (chunked.float() - ref).abs().max() < 1e-2


def test_is_a_module_and_swaps_in_place():
    model = torch.nn.Sequential(torch.nn.Linear(1024, 128, dtype=torch.bfloat16))
    n, raw, packed = xi.replace_linear_with_xeno(model, min_features=64, lib=LIB)
    assert n == 1 and packed < raw
    assert type(model[0]) is xi.XenoInfLinear
    assert "0.w_cmp" in dict(model.named_buffers())


def test_attach_xnt_shard_packs_linears(tmp_path):
    """A .xnt shard feeds XenoInfLinear directly; embeddings go through normally."""
    entries = {
        "model.layers.0.self_attn.q_proj.weight": _bf16((256, 1024)),
        "model.embed_tokens.weight": _bf16((512, 1024)),
        "lm_head.weight": _bf16((512, 1024)),
    }
    path = tmp_path / "s.xnt"
    w = q.XntShardWriter(path, shard="test")
    for name, t in entries.items():
        w.add_bf16(name, t)
    w.close()

    class Blk(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = torch.nn.Module()
            self.self_attn.q_proj = torch.nn.Linear(1024, 256, bias=False, dtype=torch.bfloat16)

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.embed_tokens = torch.nn.Embedding(512, 1024, dtype=torch.bfloat16)
            self.model.layers = torch.nn.ModuleList([Blk()])
            self.lm_head = torch.nn.Linear(1024, 512, bias=False, dtype=torch.bfloat16)

    m = M().eval()
    n, raw, packed = q.attach_xnt_shard(m, path, verify=True, exact_check=True, min_features=64)
    assert (n, raw > 0, packed < raw) == (1, True, True)
    assert type(m.model.layers[0].self_attn.q_proj) is xi.XenoInfLinear
    ref = dict(q.iter_xnt_tensors(path, verify=True))
    assert torch.equal(m.model.embed_tokens.weight, ref["model.embed_tokens.weight"])
    assert torch.equal(m.lm_head.weight, ref["lm_head.weight"])       # skipped by name
    with torch.inference_mode():
        x = torch.randn(2, 1024, dtype=torch.bfloat16)
        got = m.model.layers[0].self_attn.q_proj(x)
        want = torch.nn.functional.linear(x, ref["model.layers.0.self_attn.q_proj.weight"])
    # weights are bit-exact (exact_check above); the last ULP of the *sum* may
    # differ from oneDNN's accumulation order (see test_forward_single_token_*).
    assert _ulp_diff(got, want) <= 4
    assert (got.float() - want.float()).abs().max() < 1e-2


def test_attach_xnt_model_multishard_and_hot_experts(tmp_path):
    """Multi-shard attach_xnt_model packs cold Linears, keeps hot experts dense, and resolves cross-shard bias."""
    w0 = _bf16((128, 256), seed=10)
    b0 = torch.randn(128, dtype=torch.float32)
    w_hot = _bf16((128, 256), seed=11)
    w_cold = _bf16((128, 256), seed=12)
    b_cold = torch.randn(128, dtype=torch.float32)
    emb = _bf16((64, 256), seed=13)

    s1 = q.XntShardWriter(tmp_path / "model-00001-of-00002.safetensors.xnt", shard="s1")
    s1.add_bf16("experts.1.weight", w_cold)   # cold expert + cross-shard bias in shard 2
    s1.add_bf16("embed.weight", emb)
    s1.close()

    s2 = q.XntShardWriter(tmp_path / "model-00002-of-00002.safetensors.xnt", shard="s2")
    s2.add_bf16("proj.weight", w0)
    s2.add_raw("proj.bias", b0)
    s2.add_bf16("experts.0.weight", w_hot)    # hot expert stays dense nn.Linear
    s2.add_raw("experts.1.bias", b_cold)
    s2.close()

    class MoEToy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Embedding(64, 256, dtype=torch.bfloat16)
            self.proj = torch.nn.Linear(256, 128, bias=True, dtype=torch.bfloat16)
            self.experts = torch.nn.ModuleList([
                torch.nn.Linear(256, 128, bias=False, dtype=torch.bfloat16),
                torch.nn.Linear(256, 128, bias=True, dtype=torch.bfloat16),
            ])

    m = MoEToy().eval()
    stats = q.attach_xnt_model(
        m, tmp_path, min_features=64, hot_modules=("experts.0",),
        verify=True, exact_check=True, row_chunk=64,
    )
    assert stats["shards"] == 2
    assert stats["packed_layers"] == 2  # proj + experts.1 (experts.0 stayed dense)
    assert stats["packed_linear_bytes"] < stats["raw_linear_bytes"]
    assert type(m.proj) is xi.XenoInfLinear
    assert type(m.experts[0]) is torch.nn.Linear
    assert type(m.experts[1]) is xi.XenoInfLinear
    assert torch.equal(m.embed.weight, emb)
    assert torch.equal(m.experts[0].weight, w_hot)
    assert m.experts[1].bias is not None and torch.equal(m.experts[1].bias, b_cold)

    with torch.inference_mode():
        x = torch.randn(3, 256, dtype=torch.bfloat16)
        got = m.experts[1](x)
        want = torch.nn.functional.linear(x.float(), w_cold.float(), b_cold)
    assert (got.float() - want).abs().max() < 1e-2
