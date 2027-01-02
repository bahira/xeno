"""Tests for xeno_py.zipkv (SplitZip BF16/FP8, AdaCode BF16, ZipSlabKVCache, fused attention)
plus integration checks alongside LastKV, HKV-L4, and GatedDeltaNet.

Pure NumPy + stdlib (zero PyTorch required).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "xeno_py"))

from xeno_py.zipkv import (  # noqa: E402
    XENO_FP8_E4M3,
    XENO_FP8_E5M2,
    AdaCodeBf16Codec,
    SplitZipBf16Codec,
    SplitZipFp8Codec,
    ZipSlabKVCache,
    zipkv_attend_nibble12,
)


def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _make_llm_bf16(rng: np.random.Generator, shape: tuple[int, ...], outlier_rate: float = 0.005) -> np.ndarray:
    hot = np.array([122, 123, 124, 125, 126, 127], dtype=np.uint16)
    n = int(np.prod(shape))
    signs = rng.integers(0, 2, size=n, dtype=np.uint16) << np.uint16(15)
    exps = hot[rng.integers(0, len(hot), size=n)]
    outlier_mask = rng.random(n) < outlier_rate
    exps[outlier_mask] = rng.integers(0, 256, size=int(outlier_mask.sum()), dtype=np.uint16)
    mant = rng.integers(0, 128, size=n, dtype=np.uint16)
    return (signs | (exps << np.uint16(7)) | mant).reshape(shape)


def test_zero_pytorch_import_with_zipkv():
    code = (
        "import sys; sys.modules['torch'] = None; "
        f"sys.path.insert(0, {str(REPO_ROOT / 'xeno_py')!r}); "
        "import xeno_py; "
        "assert hasattr(xeno_py, 'SplitZipBf16Codec'); "
        "assert hasattr(xeno_py, 'ZipSlabKVCache'); "
        "assert hasattr(xeno_py, 'build_zipkv_page_box'); "
        "assert hasattr(xeno_py, 'zipkv_attend_nibble12'); "
        "assert hasattr(xeno_py, 'zipkv_attend_bnb_nibble12')"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr or res.stdout


def test_splitzip_bf16_bit_exact_and_ratio():
    rng = np.random.default_rng(7)
    data = _make_llm_bf16(rng, (32, 128), outlier_rate=0.003)
    data[0, 0] = np.uint16(0x0000)
    data[0, 1] = np.uint16(0x8000)
    data[0, 2] = np.uint16(0x7FC3)  # NaN payload
    data[0, 3] = np.uint16(0x7F80)  # +Inf
    codec = SplitZipBf16Codec(data)
    pkt = codec.encode(data)
    rt = codec.decode(pkt)
    assert np.array_equal(rt, data)
    assert pkt.ratio < 0.78


@pytest.mark.parametrize("fmt", [XENO_FP8_E5M2, XENO_FP8_E4M3])
def test_splitzip_fp8_bit_exact(fmt: int):
    rng = np.random.default_rng(13 + fmt)
    all_vals = np.arange(256, dtype=np.uint8)
    codec_all = SplitZipFp8Codec(all_vals, fmt=fmt)
    pkt_all = codec_all.encode(all_vals)
    assert np.array_equal(codec_all.decode(pkt_all), all_vals)

    # Skewed FP8 activation distribution
    exp_shift = 2 if fmt == XENO_FP8_E5M2 else 3
    sm_mask = 0x83 if fmt == XENO_FP8_E5M2 else 0x87
    exps = rng.integers(12, 16, size=4096, dtype=np.uint8)
    sm = rng.integers(0, 256, size=4096, dtype=np.uint8) & np.uint8(sm_mask)
    skew = ((exps << np.uint8(exp_shift)) | sm).astype(np.uint8)
    codec = SplitZipFp8Codec(skew, fmt=fmt)
    pkt = codec.encode(skew)
    assert np.array_equal(codec.decode(pkt), skew)
    assert pkt.ratio < (0.80 if fmt == XENO_FP8_E5M2 else 0.90)


def test_adacode_bf16_tight_and_random():
    rng = np.random.default_rng(21)
    # 3 distinct exponents -> k=2 beats fixed 4-bit
    signs = rng.integers(0, 2, size=4096, dtype=np.uint16) << np.uint16(15)
    exps = np.array([124, 125, 126], dtype=np.uint16)[rng.integers(0, 3, size=4096)]
    mant = rng.integers(0, 128, size=4096, dtype=np.uint16)
    tight = signs | (exps << np.uint16(7)) | mant
    codec = AdaCodeBf16Codec()
    pkt = codec.encode(tight)
    assert pkt.k_bits == 2
    assert pkt.ratio < 0.65
    assert np.array_equal(codec.decode(pkt), tight)

    rand_u16 = rng.integers(0, 65536, size=2048, dtype=np.uint16)
    pkt_r = codec.encode(rand_u16)
    assert np.array_equal(codec.decode(pkt_r), rand_u16)


def test_zipslab_elastic_borrowing_and_fused_attention():
    rng = np.random.default_rng(99)
    n_pages, pg_tok, d = 4, 16, 64
    k_raw = _make_llm_bf16(rng, (n_pages, pg_tok, d), outlier_rate=0.01)
    v_raw = _make_llm_bf16(rng, (n_pages, pg_tok, d), outlier_rate=0.01)
    k_codec = SplitZipBf16Codec(k_raw)
    v_codec = SplitZipBf16Codec(v_raw)

    raw_pg_bytes = pg_tok * d * 2
    pool = ZipSlabKVCache(
        n_layers=2,
        raw_page_bytes=raw_pg_bytes,
        compact_slot_bytes=int(raw_pg_bytes * 0.82),
        priv_compact_per_layer=1,
        priv_full_per_layer=1,
        shared_compact_slabs=2,
        shared_full_slabs=1,
        slab_bytes=raw_pg_bytes * 2,
    )

    kv_pages = []
    handles = []
    for p in range(n_pages):
        kp = k_codec.encode(k_raw[p])
        vp = v_codec.encode(v_raw[p])
        kv_pages.append((kp, vp))
        handles.append(pool.alloc_page(0, kp.nbytes))

    st = pool.stats()
    assert st.live_pages == n_pages
    assert st.external_frag_bytes == 0
    assert st.borrowed_slabs >= 1
    assert st.capacity_gain >= 1.15

    q = rng.standard_normal(d).astype(np.float32)
    scale = 1.0 / np.sqrt(float(d))
    got = zipkv_attend_nibble12(q, kv_pages, k_codec, v_codec, scale=scale)

    k_f32 = _bf16_u16_to_f32(k_raw.reshape(-1, d))
    v_f32 = _bf16_u16_to_f32(v_raw.reshape(-1, d))
    scores = (k_f32 @ q) * scale
    scores -= scores.max()
    w = np.exp(scores)
    w /= w.sum()
    ref = (w[:, None] * v_f32).sum(axis=0)
    assert np.max(np.abs(got - ref)) < 1e-5

    for h in handles:
        pool.free_page(h)
    assert pool.stats().borrowed_slabs == 0


def test_zipkv_bnb_certified_pruning():
    from xeno_py.zipkv import build_zipkv_page_box, zipkv_attend_bnb_nibble12

    rng = np.random.default_rng(2026)
    n_pages, pg_tok, d = 64, 16, 64
    q = rng.standard_normal(d).astype(np.float32)
    k_f32 = np.empty((n_pages, pg_tok, d), dtype=np.float32)
    v_f32 = rng.uniform(-0.8, 0.8, size=(n_pages, pg_tok, d)).astype(np.float32)
    for p in range(n_pages):
        mult = 2.4 if p < 4 else -1.1
        k_f32[p] = q[None, :] * mult + rng.normal(0.0, 0.12, size=(pg_tok, d)).astype(np.float32)

    k_u16 = (k_f32.view(np.uint32) >> np.uint32(16)).astype(np.uint16)
    v_u16 = (v_f32.view(np.uint32) >> np.uint32(16)).astype(np.uint16)
    k_codec = SplitZipBf16Codec(k_u16)
    v_codec = SplitZipBf16Codec(v_u16)

    pages = [(k_codec.encode(k_u16[p]), v_codec.encode(v_u16[p])) for p in range(n_pages)]
    boxes = [build_zipkv_page_box(k_u16[p], v_u16[p]) for p in range(n_pages)]
    scale = 1.0 / np.sqrt(float(d))

    out_bnb, st = zipkv_attend_bnb_nibble12(q, pages, boxes, k_codec, v_codec, scale=scale, eps_cert=1e-4)
    k_ref = _bf16_u16_to_f32(k_u16.reshape(-1, d))
    v_ref = _bf16_u16_to_f32(v_u16.reshape(-1, d))
    scores = (k_ref @ q) * scale
    scores -= scores.max()
    w = np.exp(scores)
    w /= w.sum()
    ref = (w[:, None] * v_ref).sum(axis=0)
    err = float(np.max(np.abs(out_bnb - ref)))

    assert st.pages_pruned >= 50
    assert st.pages_decoded + st.pages_pruned == n_pages
    assert st.certified_err_ub <= 1e-4
    assert err <= st.certified_err_ub + 1e-5


def test_synergy_imports_with_lastkv_hkv_deltanet():
    from xeno_py import LastKVConfig, TomographyAllocator, deltanet_decode_step, deltanet_verify_chunk

    cfg = LastKVConfig(num_layers=28, num_kv_heads=8, head_dim=128)
    assert cfg.num_layers == 28
    assert TomographyAllocator is not None
    assert callable(deltanet_decode_step)
    assert callable(deltanet_verify_chunk)


def test_fragpack_bf16_roundtrip_and_fused_attention():
    from xeno_py.zipkv import (
        fragpack_attend_f32,
        fragpack_bf16_decode,
        fragpack_bf16_encode,
    )

    rng = np.random.default_rng(4242)
    n_tok, head_dim = 23, 40  # Non-multiple of 8 tokens tests tail handling too.
    k_u16 = _make_llm_bf16(rng, (n_tok, head_dim), outlier_rate=0.05)
    # Inject hostile BF16 patterns into roundtrip tile.
    rt_u16 = k_u16.copy()
    rt_u16[0, :5] = np.array([0x8000, 0x7F80, 0xFF80, 0x7FC5, 0x0001], dtype=np.uint16)

    k_codec = SplitZipBf16Codec(rt_u16)
    rt_tile = fragpack_bf16_encode(rt_u16, k_codec)
    assert np.array_equal(fragpack_bf16_decode(rt_tile, k_codec), rt_u16)

    # Zero-materialization fused decode attention vs FP64 reference (typical finite LLM range).
    k_fin_u16 = _make_llm_bf16(rng, (n_tok, head_dim), outlier_rate=0.0)
    v_fin_u16 = _make_llm_bf16(rng, (n_tok, head_dim), outlier_rate=0.0)
    k_fin_codec = SplitZipBf16Codec(k_fin_u16)
    v_fin_codec = SplitZipBf16Codec(v_fin_u16)
    kt = fragpack_bf16_encode(k_fin_u16, k_fin_codec)
    vt = fragpack_bf16_encode(v_fin_u16, v_fin_codec)
    q = rng.standard_normal(head_dim).astype(np.float32)
    scale = 1.0 / np.sqrt(float(head_dim))
    got = fragpack_attend_f32(q, kt, vt, k_fin_codec, v_fin_codec, scale=scale)

    k_f64 = _bf16_u16_to_f32(k_fin_u16).astype(np.float64)
    v_f64 = _bf16_u16_to_f32(v_fin_u16).astype(np.float64)
    scores = (k_f64 @ q.astype(np.float64)) * scale
    scores -= scores.max()
    w = np.exp(scores)
    w /= w.sum()
    ref = (w[:, None] * v_f64).sum(axis=0).astype(np.float32)
    assert np.max(np.abs(got - ref)) < 1e-5

