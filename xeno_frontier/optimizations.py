"""XENO optimization integration & independent baseline-vs-XENO benchmarks for XENO-FRONTIER v0.3.

Connects:
- XV7 lossless BF16 weight archive (``xeno_py.v7``)
- SplitZip BF16 / FP8 (``xeno_py.zipkv``)
- AdaCode BF16 (``xeno_py.zipkv``)
- ZipSlab paged KV pool (``xeno_py.zipkv``)
- Nibble-12b & BnB-Nibble-12b fused attention (``xeno_py.zipkv``)
- DeltaNet decode/verify & StateVault XOR+v7 rollback (``xeno_py.deltanet``)
- LastKV shared-V chunked cache (``xeno_py.lastkv``)
- HKV-L4 Direct-I/O tiered KV cache & exact top-k recall (``xeno_py.hkv_tier``)
- Runtime-detected CUDA bridge (``benchmarks/xeno_zipkv_cuda_bridge.cu``); reports
  ``status="unverified_no_gpu"`` when no CUDA device is present.

Stdlib-safe at import time: ``numpy``, ``xeno_py``, and ``torch`` are imported lazily.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from .hardware import collect_software_versions, detect_cuda_runtime, detect_hardware

REPO_ROOT = Path(__file__).resolve().parent.parent


def _ensure_xeno_py_path() -> Path:
    xp = REPO_ROOT / "xeno_py"
    if str(xp) not in sys.path:
        sys.path.insert(0, str(xp))
    return xp


def _bf16_u16_to_f32(u16: Any) -> Any:
    import numpy as np

    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _f32_to_bf16_u16(f32: Any) -> Any:
    import numpy as np

    return (f32.astype(np.float32).view(np.uint32) >> np.uint32(16)).astype(np.uint16)


def _make_llm_like_bf16(rng: Any, shape: tuple[int, ...], outlier_rate: float = 0.005) -> Any:
    import numpy as np

    hot = np.array([122, 123, 124, 125, 126, 127], dtype=np.uint16)
    n = int(np.prod(shape))
    signs = rng.integers(0, 2, size=n, dtype=np.uint16) << np.uint16(15)
    exps = hot[rng.integers(0, len(hot), size=n)]
    outlier_mask = rng.random(n) < outlier_rate
    exps[outlier_mask] = rng.integers(112, 140, size=int(outlier_mask.sum()), dtype=np.uint16)
    mant = rng.integers(0, 128, size=n, dtype=np.uint16)
    return (signs | (exps << np.uint16(7)) | mant).reshape(shape)


def _f32_to_fp8_e4m3_u8(x_f32: Any) -> Any:
    """Round FP32 tensor to OCP FP8 E4M3fn uint8 bit patterns (bias=7, clamped to [-448, 448])."""
    import numpy as np

    x = np.clip(np.asarray(x_f32, dtype=np.float32).reshape(-1), -448.0, 448.0)
    bits = x.view(np.uint32)
    sign = ((bits >> np.uint32(24)) & np.uint32(0x80)).astype(np.uint8)
    abs_bits = bits & np.uint32(0x7FFFFFFF)
    exp_f32 = ((abs_bits >> np.uint32(23)) & np.uint32(0xFF)).astype(np.int32)
    mant_f32 = abs_bits & np.uint32(0x7FFFFF)

    exp_e4 = exp_f32 - 127 + 7
    out = np.zeros(x.shape, dtype=np.uint8)

    # Normal E4M3 range: exp_e4 in [1, 15], excluding NaN pattern (exp=15, mant=7).
    norm_mask = (exp_e4 >= 1) & (exp_e4 <= 15)
    mant_r = (mant_f32 + np.uint32(0x00080000)) >> np.uint32(20)
    exp_n = exp_e4.copy()
    carry = mant_r >= 8
    mant_r = np.where(carry, np.uint32(0), mant_r)
    exp_n = np.where(carry, exp_n + 1, exp_n)
    over = exp_n > 15
    exp_n = np.where(over, 15, exp_n)
    mant_r = np.where(over | ((exp_n == 15) & (mant_r >= 7)), np.uint32(6), mant_r)
    norm_code = ((exp_n.astype(np.uint8) << np.uint8(3)) | mant_r.astype(np.uint8))
    out = np.where(norm_mask, norm_code, out)

    # Subnormal E4M3 range: exp_e4 in [-2, 0]
    sub_mask = (exp_e4 >= -2) & (exp_e4 <= 0)
    if np.any(sub_mask):
        shift = (21 - exp_e4[sub_mask]).astype(np.uint32)
        sig = (np.uint32(0x00800000) | mant_f32[sub_mask])
        sub_m = np.minimum((sig >> shift).astype(np.uint8), np.uint8(7))
        out[sub_mask] = sub_m

    return (sign | out).astype(np.uint8)


def extract_model_bf16_and_kv_sample(
    model: Any,
    tokenizer: Any,
    prompt: str = (
        "Lossless neural weight and KV-cache compression preserves exact IEEE bit patterns "
        "across BF16 and FP8 tensors while enabling bounded-RAM serving, rapid checkpoint "
        "restoration, and verifiable cryptographic receipts on both CPU and GPU inference paths."
    ),
    *,
    max_weights: int = 262144,
    device: Any = None,
) -> dict[str, Any]:
    """Extract REAL BF16 weight slice and REAL KV-cache tensors from a loaded HF model."""
    import numpy as np
    import torch

    if device is None:
        device = next(model.parameters()).device

    chunks = []
    collected = 0
    weight_source_names: list[str] = []
    for name, p in model.named_parameters():
        if p.ndim < 2 or "embed" in name.lower():
            continue
        take = min(int(p.numel()), max_weights - collected)
        if take <= 0:
            break
        bf16_u16 = (
            p.detach().reshape(-1)[:take].to(device="cpu", dtype=torch.bfloat16).contiguous()
            .view(torch.uint16).numpy()
        )
        chunks.append(bf16_u16)
        weight_source_names.append(name)
        collected += take
        if collected >= max_weights:
            break

    weights_u16 = np.concatenate(chunks) if chunks else np.zeros(1024, dtype=np.uint16)

    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
    enc = {k: v.to(device) for k, v in enc.items()}
    model.eval()
    with torch.no_grad():
        out = model(**enc, use_cache=True)
    pkv = out.past_key_values
    # Support transformers v4 tuple[(k, v)] and v5 DynamicCache (.key_cache/.layers)
    k0 = v0 = None
    if hasattr(pkv, "layers") and pkv.layers:
        k0 = pkv.layers[0].keys
        v0 = pkv.layers[0].values
    elif hasattr(pkv, "key_cache") and pkv.key_cache:
        k0 = pkv.key_cache[0]
        v0 = pkv.value_cache[0]
    elif isinstance(pkv, (tuple, list)) and pkv:
        k0, v0 = pkv[0][0], pkv[0][1]

    if k0 is None or v0 is None:
        raise RuntimeError("could not extract past_key_values from model output")

    k_np = k0[0].detach().to(device="cpu", dtype=torch.float32).numpy()  # [H_kv, T, D]
    v_np = v0[0].detach().to(device="cpu", dtype=torch.float32).numpy()
    return {
        "source": "real_model",
        "weight_source_names": weight_source_names[:5],
        "weights_u16": weights_u16,
        "k_f32": k_np,
        "v_f32": v_np,
        "k_u16": _f32_to_bf16_u16(k_np),
        "v_u16": _f32_to_bf16_u16(v_np),
    }


def bench_xv7_weights(weights_u16: Any, *, source: str = "real_model") -> dict[str, Any]:
    """Benchmark lossless XV7 BF16 weight compression vs raw BF16 baseline."""
    _ensure_xeno_py_path()
    from xeno_py.v7 import compress_bf16, decompress_bf16

    raw_bytes = int(weights_u16.nbytes)
    t0 = time.perf_counter()
    payload, off_bytes = compress_bf16(weights_u16)
    enc_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    restored = decompress_bf16(payload, off_bytes, weights_u16.size)
    dec_ms = (time.perf_counter() - t1) * 1000.0

    bit_exact = bool(restored.tobytes() == weights_u16.tobytes())
    comp_bytes = int(len(payload) + len(off_bytes))
    ratio = comp_bytes / raw_bytes if raw_bytes else 1.0
    return {
        "optimization": "xv7_bf16",
        "baseline": "raw_bf16_weights",
        "data_source": source,
        "status": "verified_cpu",
        "raw_bytes": raw_bytes,
        "compressed_bytes": comp_bytes,
        "compression_ratio": round(ratio, 6),
        "space_savings_pct": round((1.0 - ratio) * 100.0, 2),
        "bit_exact": bit_exact,
        "max_abs_err": 0.0 if bit_exact else float("inf"),
        "encode_ms": round(enc_ms, 3),
        "decode_ms": round(dec_ms, 3),
        "decode_mb_s": round((raw_bytes / (1024.0 * 1024.0)) / max(dec_ms / 1000.0, 1e-9), 2),
    }


def bench_splitzip_bf16(data_u16: Any, *, source: str = "real_model") -> dict[str, Any]:
    """Benchmark SplitZip BF16 lossless KV/weight codec vs raw BF16 baseline."""
    import numpy as np

    _ensure_xeno_py_path()
    from xeno_py.zipkv import SplitZipBf16Codec

    flat = np.ascontiguousarray(data_u16.reshape(-1), dtype=np.uint16)
    raw_bytes = int(flat.nbytes)
    codec = SplitZipBf16Codec(flat)

    t0 = time.perf_counter()
    pkt = codec.encode(flat)
    enc_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    rt = codec.decode(pkt)
    dec_ms = (time.perf_counter() - t1) * 1000.0

    bit_exact = bool(np.array_equal(rt, flat))
    return {
        "optimization": "splitzip_bf16",
        "baseline": "raw_bf16_kv",
        "data_source": source,
        "status": "verified_cpu",
        "raw_bytes": raw_bytes,
        "compressed_bytes": int(pkt.nbytes),
        "compression_ratio": round(float(pkt.ratio), 6),
        "space_savings_pct": round((1.0 - float(pkt.ratio)) * 100.0, 2),
        "bit_exact": bit_exact,
        "max_abs_err": 0.0 if bit_exact else float("inf"),
        "encode_ms": round(enc_ms, 3),
        "decode_ms": round(dec_ms, 3),
    }


def bench_splitzip_fp8(
    data_u16: Any,
    *,
    fp8_u8: Any = None,
    source: str = "real_model",
) -> dict[str, Any]:
    """Benchmark SplitZip FP8 (genuine OCP E4M3fn uint8) lossless codec vs raw FP8 baseline."""
    import numpy as np

    _ensure_xeno_py_path()
    from xeno_py.zipkv import XENO_FP8_E4M3, SplitZipFp8Codec

    if fp8_u8 is not None:
        u8 = np.ascontiguousarray(fp8_u8.reshape(-1), dtype=np.uint8)
    else:
        u8 = np.ascontiguousarray(_f32_to_fp8_e4m3_u8(_bf16_u16_to_f32(data_u16)), dtype=np.uint8)
    raw_bytes = int(u8.nbytes)
    codec = SplitZipFp8Codec(u8, fmt=XENO_FP8_E4M3)

    t0 = time.perf_counter()
    pkt = codec.encode(u8)
    enc_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    rt = codec.decode(pkt)
    dec_ms = (time.perf_counter() - t1) * 1000.0

    bit_exact = bool(np.array_equal(rt, u8))
    return {
        "optimization": "splitzip_fp8_e4m3",
        "baseline": "raw_fp8_e4m3_uint8",
        "data_source": source,
        "status": "verified_cpu",
        "raw_bytes": raw_bytes,
        "compressed_bytes": int(pkt.nbytes),
        "compression_ratio": round(float(pkt.ratio), 6),
        "space_savings_pct": round((1.0 - float(pkt.ratio)) * 100.0, 2),
        "bit_exact": bit_exact,
        "max_abs_err": 0.0 if bit_exact else float("inf"),
        "encode_ms": round(enc_ms, 3),
        "decode_ms": round(dec_ms, 3),
    }


def bench_adacode_bf16(data_u16: Any, *, source: str = "real_model") -> dict[str, Any]:
    """Benchmark AdaCode adaptive-bitwidth BF16 codec vs raw BF16 baseline."""
    import numpy as np

    _ensure_xeno_py_path()
    from xeno_py.zipkv import AdaCodeBf16Codec

    flat = np.ascontiguousarray(data_u16.reshape(-1), dtype=np.uint16)
    raw_bytes = int(flat.nbytes)
    codec = AdaCodeBf16Codec()

    t0 = time.perf_counter()
    pkt = codec.encode(flat)
    enc_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    rt = codec.decode(pkt)
    dec_ms = (time.perf_counter() - t1) * 1000.0

    bit_exact = bool(np.array_equal(rt, flat))
    return {
        "optimization": "adacode_bf16",
        "baseline": "raw_bf16_kv",
        "data_source": source,
        "status": "verified_cpu",
        "k_bits_selected": int(pkt.k_bits),
        "raw_bytes": raw_bytes,
        "compressed_bytes": int(pkt.nbytes),
        "compression_ratio": round(float(pkt.ratio), 6),
        "space_savings_pct": round((1.0 - float(pkt.ratio)) * 100.0, 2),
        "bit_exact": bit_exact,
        "max_abs_err": 0.0 if bit_exact else float("inf"),
        "encode_ms": round(enc_ms, 3),
        "decode_ms": round(dec_ms, 3),
    }


def bench_zipslab_and_nibble12(
    *,
    seed: int = 42,
    k_pages_u16: Any = None,
    v_pages_u16: Any = None,
    source: str = "synthetic_kv_pages",
) -> dict[str, Any]:
    """Benchmark ZipSlab paged KV pool and fused Nibble-12b / BnB-Nibble-12b attention vs dense SDPA."""
    import numpy as np

    _ensure_xeno_py_path()
    from xeno_py.zipkv import (
        SplitZipBf16Codec,
        ZipSlabKVCache,
        build_zipkv_page_box,
        zipkv_attend_bnb_nibble12,
        zipkv_attend_nibble12,
    )

    rng = np.random.default_rng(seed)
    if k_pages_u16 is not None and v_pages_u16 is not None:
        n_pages, pg_tok, d = k_pages_u16.shape
        k_raw = k_pages_u16
        v_raw = v_pages_u16
    else:
        n_pages, pg_tok, d = 16, 16, 64
        k_raw = _make_llm_like_bf16(rng, (n_pages, pg_tok, d), outlier_rate=0.01)
        v_raw = _make_llm_like_bf16(rng, (n_pages, pg_tok, d), outlier_rate=0.01)

    k_codec = SplitZipBf16Codec(k_raw)
    v_codec = SplitZipBf16Codec(v_raw)

    raw_pg_bytes = pg_tok * d * 2
    pool = ZipSlabKVCache(
        n_layers=2,
        raw_page_bytes=raw_pg_bytes,
        compact_slot_bytes=max(64, int(raw_pg_bytes * 0.82)),
        priv_compact_per_layer=2,
        priv_full_per_layer=1,
        shared_compact_slabs=4,
        shared_full_slabs=2,
        slab_bytes=raw_pg_bytes * 2,
    )

    kv_pages = []
    boxes = []
    handles = []
    comp_bytes = 0
    for p in range(n_pages):
        kp = k_codec.encode(k_raw[p])
        vp = v_codec.encode(v_raw[p])
        kv_pages.append((kp, vp))
        boxes.append(build_zipkv_page_box(k_raw[p], v_raw[p]))
        handles.append(pool.alloc_page(0, kp.nbytes))
        comp_bytes += int(kp.nbytes + vp.nbytes)

    st_pool = pool.stats()
    raw_total = n_pages * raw_pg_bytes * 2
    q = rng.standard_normal(d).astype(np.float32)
    scale = 1.0 / float(np.sqrt(float(d)))

    k_f32 = _bf16_u16_to_f32(k_raw.reshape(-1, d))
    v_f32 = _bf16_u16_to_f32(v_raw.reshape(-1, d))
    t_ref0 = time.perf_counter()
    scores = (k_f32 @ q) * scale
    scores -= scores.max()
    w = np.exp(scores)
    w /= w.sum()
    ref = (w[:, None] * v_f32).sum(axis=0)
    ref_ms = (time.perf_counter() - t_ref0) * 1000.0

    t_nib0 = time.perf_counter()
    got_nib = zipkv_attend_nibble12(q, kv_pages, k_codec, v_codec, scale=scale)
    nib_ms = (time.perf_counter() - t_nib0) * 1000.0
    nib_err = float(np.max(np.abs(got_nib - ref)))

    t_bnb0 = time.perf_counter()
    got_bnb, st_bnb = zipkv_attend_bnb_nibble12(
        q, kv_pages, boxes, k_codec, v_codec, scale=scale, eps_cert=1e-4
    )
    bnb_ms = (time.perf_counter() - t_bnb0) * 1000.0
    bnb_err = float(np.max(np.abs(got_bnb - ref)))

    for h in handles:
        pool.free_page(h)

    return {
        "zipslab": {
            "optimization": "zipslab_kv_pool",
            "baseline": "dense_bf16_paged_kv",
            "data_source": source,
            "status": "verified_cpu",
            "live_pages": int(st_pool.live_pages),
            "borrowed_slabs": int(st_pool.borrowed_slabs),
            "external_frag_bytes": int(st_pool.external_frag_bytes),
            "capacity_gain": round(float(st_pool.capacity_gain), 4),
            "raw_bytes": raw_total,
            "compressed_bytes": comp_bytes,
            "compression_ratio": round(comp_bytes / raw_total, 6) if raw_total else 1.0,
        },
        "nibble12_attention": {
            "optimization": "nibble12_fused_attention",
            "baseline": "dense_fp32_sdpa",
            "data_source": source,
            "status": "verified_cpu",
            "baseline_ms": round(ref_ms, 4),
            "nibble12_ms": round(nib_ms, 4),
            "max_abs_err": round(nib_err, 8),
            "bnb_ms": round(bnb_ms, 4),
            "bnb_max_abs_err": round(bnb_err, 8),
            "bnb_pages_pruned": int(st_bnb.pages_pruned),
            "bnb_pages_total": int(st_bnb.pages_decoded + st_bnb.pages_pruned),
            "bnb_certified_err_ub": round(float(st_bnb.certified_err_ub), 8),
        },
    }


def bench_deltanet(*, seed: int = 42) -> dict[str, Any]:
    """Benchmark DeltaNet chunk verify parity and DeltaNetStateVault XOR+v7 compression."""
    import numpy as np

    _ensure_xeno_py_path()
    from xeno_py.deltanet import (
        DeltaNetStateVault,
        deltanet_decode_step,
        deltanet_state_edit,
        deltanet_verify_chunk,
    )

    rng = np.random.default_rng(seed)
    Hk, Hv, Dk, Dv, L, T = 4, 4, 64, 64, 4, 4
    D_conv = 2 * Hk * Dk + Hv * Dv
    conv_root = rng.normal(0, 0.3, (D_conv, L)).astype(np.float32)
    conv_w = rng.normal(0, 0.2, (D_conv, L)).astype(np.float32)
    a_log = rng.normal(-1.0, 0.3, (Hv,)).astype(np.float32)
    dt_bias = rng.normal(0.0, 0.3, (Hv,)).astype(np.float32)
    norm_w = (1.0 + rng.normal(0, 0.2, (Dv,))).astype(np.float32)
    rec_root = rng.normal(0, 0.1, (Hv, Dk, Dv)).astype(np.float32)
    mixed = rng.normal(0, 0.5, (T, D_conv)).astype(np.float32)
    z_in = rng.normal(0, 0.8, (T, Hv * Dv)).astype(np.float32)
    a_in = rng.normal(0, 0.8, (T, Hv)).astype(np.float32)
    b_in = rng.normal(0, 0.8, (T, Hv)).astype(np.float32)

    conv_seq, rec_seq = conv_root.copy(), rec_root.copy()
    seq_outs = []
    t0 = time.perf_counter()
    for t in range(T):
        seq_outs.append(
            deltanet_decode_step(
                mixed[t], conv_seq, conv_w, a_in[t], b_in[t], a_log, dt_bias, z_in[t], norm_w, rec_seq,
                Hk=Hk, Hv=Hv, Dk=Dk, Dv=Dv,
            )
        )
    seq_ms = (time.perf_counter() - t0) * 1000.0
    out_seq = np.stack(seq_outs, axis=0)

    conv_chk, rec_chk = conv_root.copy(), rec_root.copy()
    t1 = time.perf_counter()
    out_chk = deltanet_verify_chunk(
        mixed, conv_chk, conv_w, a_in, b_in, a_log, dt_bias, z_in, norm_w, rec_chk,
        Hk=Hk, Hv=Hv, Dk=Dk, Dv=Dv,
    )
    chk_ms = (time.perf_counter() - t1) * 1000.0
    max_err = float(np.max(np.abs(out_chk - out_seq)))

    vault = DeltaNetStateVault(rec_root, conv_root)
    vault.save_branch("b1", rec_chk, conv_chk)
    r_mut, c_mut = rec_root.copy(), conv_root.copy()
    vault.restore_into("b1", r_mut, c_mut)
    exact_restore = bool(np.array_equal(r_mut, rec_chk) and np.array_equal(c_mut, conv_chk))

    # One-shot reversible steering edit benchmark (PR #123 integration)
    edit_bias = rng.normal(0, 0.25, (Hv, Dk, Dv)).astype(np.float32)
    edit_gate = rng.normal(0, 0.15, (Hv, Dk)).astype(np.float32)
    r_rev, c_rev = rec_chk.copy(), conv_chk.copy()
    t_ed0 = time.perf_counter()
    vault.apply_reversible_edit(
        "steer_demo", r_rev, c_rev, bias=edit_bias, gate=edit_gate, strength=0.75, scale=0.07
    )
    edit_aff_ms = (time.perf_counter() - t_ed0) * 1000.0
    vault.rollback_edit("steer_demo", r_rev, c_rev)
    reversible_ok = bool(np.array_equal(r_rev, rec_chk) and np.array_equal(c_rev, conv_chk))

    r_norm = rec_chk.copy()
    deltanet_state_edit(
        r_norm, bias=edit_bias, gate=edit_gate, strength=0.75, scale=0.07, preserve_row_norm=True
    )
    n0 = np.linalg.norm(rec_chk.astype(np.float64), axis=-1)
    n1 = np.linalg.norm(r_norm.astype(np.float64), axis=-1)
    norm_rel_err = float(np.max(np.abs(n1 - n0) / np.maximum(n0, 1e-12)))

    return {
        "optimization": "deltanet_chunk_and_state_vault",
        "baseline": "sequential_fp32_deltanet_state",
        "data_source": "synthetic_qwen35_geometry",
        "status": "verified_cpu",
        "sequential_ms": round(seq_ms, 3),
        "chunk_verify_ms": round(chk_ms, 3),
        "chunk_vs_seq_max_abs_err": round(max_err, 8),
        "vault_compression_ratio": round(float(vault.compression_ratio), 6),
        "vault_bit_exact_restore": exact_restore,
        "state_edit_affine_ms": round(edit_aff_ms, 3),
        "state_edit_norm_max_rel_err": round(norm_rel_err, 8),
        "reversible_edit_rollback_exact": reversible_ok,
    }


def bench_lastkv(*, seed: int = 42) -> dict[str, Any]:
    """Benchmark LastKV shared-V chunked KV memory vs standard full-KV cache."""
    import numpy as np

    _ensure_xeno_py_path()
    from xeno_py.lastkv import LastKVConfig, LastKVStack

    cfg = LastKVConfig(num_layers=4, num_heads=4, num_kv_heads=2, head_dim=16, chunk_size=16)
    stack = LastKVStack(cfg, seed=seed)
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 0.4, (64, cfg.num_heads * cfg.head_dim)).astype(np.float32)

    t0 = time.perf_counter()
    out_mat, _ = stack.forward(x, shared_v=False)
    eager_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    out_sv, cache_sv = stack.forward(x, shared_v=True)
    shared_ms = (time.perf_counter() - t1) * 1000.0

    max_err = float(np.max(np.abs(out_sv - out_mat)))
    mem_rep = cache_sv.kv_memory_report(cfg.num_kv_heads, cfg.head_dim)
    ratio = float(mem_rep.get("ratio", mem_rep.get("compression_ratio", 0.0)) or 0.0)
    if ratio == 0.0 and "shared_v_bytes" in mem_rep and "full_kv_bytes" in mem_rep and mem_rep["full_kv_bytes"]:
        ratio = float(mem_rep["shared_v_bytes"]) / float(mem_rep["full_kv_bytes"])

    return {
        "optimization": "lastkv_shared_v",
        "baseline": "materialized_full_kv",
        "data_source": "synthetic_4L_stack",
        "status": "verified_cpu",
        "eager_ms": round(eager_ms, 3),
        "shared_v_ms": round(shared_ms, 3),
        "shared_v_vs_eager_max_abs_err": round(max_err, 8),
        "kv_memory_report": {k: (round(v, 6) if isinstance(v, float) else v) for k, v in mem_rep.items()},
        "compression_ratio": round(ratio, 6) if ratio else None,
    }


def bench_hkv_l4(*, seed: int = 42) -> dict[str, Any]:
    """Benchmark HKV-L4 Direct-I/O archive & HorizonTieredKVCache exact top-k recall."""
    import numpy as np

    _ensure_xeno_py_path()
    try:
        from xeno_py.hkv_tier import DirectIOL4Archive, HorizonTieredKVCache, ZeroStateL1ExitGate, quantize_rows_i8
    except ImportError as exc:
        return {
            "optimization": "hkv_l4_tiered_kv",
            "status": "unsupported_platform",
            "reason": str(exc),
        }

    rng = np.random.default_rng(seed)
    n, d, n_clusters = 512, 32, 32
    centers = rng.normal(0.0, 1.5, (n_clusters, d)).astype(np.float32)
    keys = np.empty((n, d), dtype=np.float32)
    vals = rng.normal(0.0, 1.0, (n, d)).astype(np.float32)
    for i in range(n):
        c = (i * n_clusters) // n
        keys[i] = centers[c] + rng.normal(0.0, 0.12, d).astype(np.float32)

    kq, ks = quantize_rows_i8(keys)
    k_hat = kq.astype(np.float32) * ks[:, None]

    with tempfile.TemporaryDirectory() as td:
        gate = ZeroStateL1ExitGate.random_init(n_groups=1, d_h=d, hidden=16, seed=seed)
        with DirectIOL4Archive(d, Path(td) / "tier_l4", block_size=16, mode="int8") as l4:
            cache = HorizonTieredKVCache(
                d, l0_sink=8, l1_hot=16, l1_med=32, l2_ep=24, l2_hh=24, l4_archive=l4, gate=gate
            )
            cache.append(keys, vals)
            disjoint = bool(cache.verify_disjointness())
            hot_tokens = int(cache.hot_token_count())
            l4_tokens = int(l4.n_tok)

            q = k_hat[120] + rng.normal(0.0, 0.04, d).astype(np.float32)
            t0 = time.perf_counter()
            got_p, _got_s, _gk, _gv, st = l4.query_exact_topk(q, k=8, use_decode_cache=False)
            l4_ms = (time.perf_counter() - t0) * 1000.0
            comp_ratio = float(l4.compression_ratio()) if callable(getattr(l4, "compression_ratio", None)) else float(getattr(l4, "compression_ratio", 0.0))

        # Independent brute-force exact top-k recall cross-check over all n quantized keys
        with DirectIOL4Archive(d, Path(td) / "exact_l4", block_size=16, mode="int8") as exact_l4:
            all_pos = np.arange(n, dtype=np.int32)
            exact_l4.append(keys, vals, all_pos)
            ex_p, _ex_s, _ek, _ev, ex_st = exact_l4.query_exact_topk(q, k=8, use_decode_cache=False)
            ref_scores = k_hat.astype(np.float64) @ q.astype(np.float64)
            ref_top = all_pos[np.argsort(-ref_scores, kind="stable")[:8]]
            overlap = len(set(ex_p.tolist()) & set(ref_top.tolist()))
            recall_vs_bf = float(overlap) / 8.0
            exact_cert_all = bool(ex_st.exact_cert)

    raw_bytes = n * d * 4 * 2  # FP32 K + V
    hot_ratio = hot_tokens / n if n else 1.0
    return {
        "optimization": "hkv_l4_tiered_kv",
        "baseline": "dense_fp32_all_hot_kv",
        "data_source": "synthetic_clustered_kv",
        "status": "verified_cpu",
        "total_tokens": n,
        "hot_tokens": hot_tokens,
        "l4_archived_tokens": l4_tokens,
        "hot_ram_fraction": round(hot_ratio, 4),
        "disjointness_verified": disjoint,
        "l4_query_ms": round(l4_ms, 3),
        "l4_blocks_pruned": int(st.blocks_pruned),
        "l4_blocks_total": int(st.blocks_total),
        "l4_exact_cert": bool(st.exact_cert and exact_cert_all),
        "l4_topk_returned": int(got_p.size),
        "l4_topk_recall_vs_bruteforce": round(recall_vs_bf, 6),
        "l4_compression_ratio": round(comp_ratio, 6) if comp_ratio else None,
        "baseline_raw_bytes": raw_bytes,
    }


def probe_or_run_cuda_bridge() -> dict[str, Any]:
    """Check CUDA bridge at runtime; never fabricate GPU benchmarks when no GPU exists."""
    import json

    cuda_info = detect_cuda_runtime()
    bridge_src = REPO_ROOT / "benchmarks" / "xeno_zipkv_cuda_bridge.cu"
    bench_script = REPO_ROOT / "benchmarks" / "bench_t4_tok_s_vs_baseline.py"
    if not cuda_info["cuda_available"]:
        return {
            "optimization": "xeno_zipkv_cuda_bridge",
            "status": "unverified_no_gpu",
            "reason": "no CUDA device detected at runtime",
            "cpu_fallback_active": True,
            "bridge_source_present": bridge_src.is_file(),
            "benchmark_script_present": bench_script.is_file(),
            "nvcc_available": bool(cuda_info["nvcc_available"]),
        }

    # On a real CUDA host (e.g., Colab T4 sm_75), attempt to run the existing benchmark script.
    if not bench_script.is_file() or not cuda_info["nvcc_available"]:
        return {
            "optimization": "xeno_zipkv_cuda_bridge",
            "status": "unverified_missing_toolchain",
            "cuda": cuda_info,
            "bridge_source_present": bridge_src.is_file(),
            "benchmark_script_present": bench_script.is_file(),
        }

    try:
        proc = subprocess.run(
            [sys.executable, str(bench_script)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=300,
            env={**os.environ, "PATH": os.environ.get("PATH", "")},
        )
        out: dict[str, Any] = {
            "optimization": "xeno_zipkv_cuda_bridge",
            "status": "verified_gpu" if proc.returncode == 0 else "gpu_run_failed",
            "returncode": proc.returncode,
            "cuda": cuda_info,
            "stdout_tail": proc.stdout[-2000:],
            "stderr_tail": proc.stderr[-1000:],
        }
        report_json = Path("/tmp/t4_tok_s_vs_baseline.json")
        if proc.returncode == 0 and report_json.is_file():
            try:
                out["parsed_metrics"] = json.loads(report_json.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                pass
        return out
    except Exception as exc:
        return {
            "optimization": "xeno_zipkv_cuda_bridge",
            "status": "gpu_run_error",
            "error": str(exc),
            "cuda": cuda_info,
        }


def run_all_xeno_benchmarks(
    *,
    model: Any = None,
    tokenizer: Any = None,
    device: Any = None,
    seed: int = 42,
    run_gpu_probe: bool = True,
) -> dict[str, Any]:
    """Run independent baseline-vs-XENO benchmarks strictly separating CPU and GPU results."""
    import numpy as np

    rng = np.random.default_rng(seed)
    source = "synthetic_bf16_llm_like"
    weight_names: list[str] = []
    fp8_sample_u8: Any = None
    real_k_pages: Any = None
    real_v_pages: Any = None
    kv_page_source = "synthetic_kv_pages"

    if model is not None and tokenizer is not None:
        sample = extract_model_bf16_and_kv_sample(model, tokenizer, device=device)
        weights_u16 = sample["weights_u16"]
        kv_u16 = sample["k_u16"]
        fp8_sample_u8 = _f32_to_fp8_e4m3_u8(sample["k_f32"])
        source = f"real_model:{getattr(getattr(model, 'config', None), '_name_or_path', 'loaded')}"
        weight_names = sample["weight_source_names"]
        if sample["k_u16"].ndim == 3 and sample["k_u16"].shape[1] >= 16:
            _hk, t_len, head_d = sample["k_u16"].shape
            n_pg = t_len // 16
            real_k_pages = np.ascontiguousarray(
                sample["k_u16"][0, : n_pg * 16, :].reshape(n_pg, 16, head_d)
            )
            real_v_pages = np.ascontiguousarray(
                sample["v_u16"][0, : n_pg * 16, :].reshape(n_pg, 16, head_d)
            )
            kv_page_source = source
    else:
        weights_u16 = _make_llm_like_bf16(rng, (65536,), outlier_rate=0.005)
        kv_u16 = _make_llm_like_bf16(rng, (16, 16, 64), outlier_rate=0.01)

    zip_attn = bench_zipslab_and_nibble12(
        seed=seed,
        k_pages_u16=real_k_pages,
        v_pages_u16=real_v_pages,
        source=kv_page_source,
    )

    cpu_benchmarks: dict[str, Any] = {
        "xv7_bf16": bench_xv7_weights(weights_u16, source=source),
        "splitzip_bf16": bench_splitzip_bf16(kv_u16, source=source),
        "splitzip_fp8_e4m3": bench_splitzip_fp8(kv_u16, fp8_u8=fp8_sample_u8, source=source),
        "adacode_bf16": bench_adacode_bf16(kv_u16, source=source),
        "zipslab_kv_pool": zip_attn["zipslab"],
        "nibble12_attention": zip_attn["nibble12_attention"],
        "deltanet": bench_deltanet(seed=seed),
        "lastkv": bench_lastkv(seed=seed),
        "hkv_l4": bench_hkv_l4(seed=seed),
    }

    gpu_benchmarks: dict[str, Any] = (
        {"xeno_zipkv_cuda_bridge": probe_or_run_cuda_bridge()}
        if run_gpu_probe
        else {"xeno_zipkv_cuda_bridge": {"status": "skipped"}}
    )

    return {
        "schema": "xeno-frontier-benchmarks/v0.3",
        "seed": int(seed),
        "weight_source_names": weight_names,
        "hardware": detect_hardware(),
        "software_versions": collect_software_versions(),
        "cpu_benchmarks": cpu_benchmarks,
        "gpu_benchmarks": gpu_benchmarks,
    }
