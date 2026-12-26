#!/usr/bin/env python3
"""Head-to-head CPU breakthrough benchmark + JSON receipt generator.

Compiles & runs benchmarks/bench_breakthroughs_2026_12_26.c in both SCALAR and
AVX2+FMA+OpenMP modes, then validates on real SmolLM2-135M-Instruct BF16 KV
tensors (when torch/transformers + cached model are available) and measures
DeltaNetStateVault bit-exact XOR-delta checkpoint compression.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "xeno_py"))


def run_c_bench(name: str, extra_flags: list[str]) -> dict:
    src = REPO / "benchmarks" / "bench_breakthroughs_2026_12_26.c"
    out_bin = Path(tempfile.gettempdir()) / f"bench_bt_{name}"
    cmd = [
        "gcc", "-O3", *extra_flags,
        "-ffp-contract=off", "-Wall", "-Wextra", "-Werror", "-std=c99", "-DNDEBUG",
        "-I", str(REPO / "core"), str(src), "-o", str(out_bin), "-lm",
    ]
    subprocess.run(cmd, check=True)
    res = subprocess.run([str(out_bin)], check=True, capture_output=True, text=True)
    return json.loads(res.stdout)


def bench_real_smollm2_kv() -> dict:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        return {"skipped": f"torch/transformers unavailable: {exc}"}

    from xeno_py.zipkv import (
        SplitZipBf16Codec,
        build_zipkv_page_box,
        zipkv_attend_bnb_nibble12,
        zipkv_attend_nibble12,
    )

    model_id = "HuggingFaceTB/SmolLM2-135M-Instruct"
    try:
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, local_files_only=True)
    except OSError as exc:
        return {"skipped": f"model not in local HF cache: {exc}"}
    model.eval()

    prompt = (
        "Explain lossless KV cache compression, outward-rounded IEEE-754 interval arithmetic, "
        "branch-and-bound pruning for attention, and speculative decoding with linear attention. "
    ) * 4
    inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=256)
    with torch.no_grad():
        out = model(**inputs, use_cache=True)
        pkv = out.past_key_values
        # Extract layer 0, head 0 K/V (seq_len, head_dim)
        k_bf16 = pkv.layers[0].keys[0, 0] if hasattr(pkv, "layers") else pkv[0][0][0, 0]
        v_bf16 = pkv.layers[0].values[0, 0] if hasattr(pkv, "layers") else pkv[0][1][0, 0]
        k_u16 = k_bf16.contiguous().view(torch.uint16).cpu().numpy()
        v_u16 = v_bf16.contiguous().view(torch.uint16).cpu().numpy()
        q_f32 = k_bf16[-1].float().cpu().numpy()

    n_tok, d = k_u16.shape
    pg_tok = 16
    usable = (n_tok // pg_tok) * pg_tok
    k_u16 = k_u16[:usable]
    v_u16 = v_u16[:usable]
    n_pages = usable // pg_tok

    k_codec = SplitZipBf16Codec(k_u16)
    v_codec = SplitZipBf16Codec(v_u16)
    pages = []
    boxes = []
    comp_bytes = 0
    for p in range(n_pages):
        kp = k_codec.encode(k_u16[p * pg_tok : (p + 1) * pg_tok])
        vp = v_codec.encode(v_u16[p * pg_tok : (p + 1) * pg_tok])
        assert np.array_equal(k_codec.decode(kp), k_u16[p * pg_tok : (p + 1) * pg_tok])
        assert np.array_equal(v_codec.decode(vp), v_u16[p * pg_tok : (p + 1) * pg_tok])
        comp_bytes += kp.nbytes + vp.nbytes
        pages.append((kp, vp))
        boxes.append(build_zipkv_page_box(k_u16[p * pg_tok : (p + 1) * pg_tok], v_u16[p * pg_tok : (p + 1) * pg_tok]))

    scale = 1.0 / float(np.sqrt(float(d)))
    # Check 0 box violations across all tokens
    box_viol = 0
    k_f32_all = (k_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
    v_f32_all = (v_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
    for p in range(n_pages):
        bx = boxes[p]
        ub = float(np.sum(np.where(q_f32 >= 0, bx.k_max, bx.k_min).astype(np.float64) * q_f32.astype(np.float64)) * bx.k_scale)
        dots = k_f32_all[p * pg_tok : (p + 1) * pg_tok].astype(np.float64) @ q_f32.astype(np.float64)
        if np.any(dots > ub + 1e-4):
            box_viol += int(np.sum(dots > ub + 1e-4))

    scores = (k_f32_all @ q_f32) * scale
    scores -= scores.max()
    w = np.exp(scores)
    w /= w.sum()
    ref = (w[:, None] * v_f32_all).sum(axis=0)

    out_full = zipkv_attend_nibble12(q_f32, pages, k_codec, v_codec, scale=scale)
    out_bnb, st = zipkv_attend_bnb_nibble12(q_f32, pages, boxes, k_codec, v_codec, scale=scale, eps_cert=1e-3)

    t0 = time.perf_counter()
    for _ in range(200):
        _ = zipkv_attend_nibble12(q_f32, pages, k_codec, v_codec, scale=scale)
    full_us = (time.perf_counter() - t0) * 1e6 / 200.0

    t0 = time.perf_counter()
    for _ in range(200):
        _ = zipkv_attend_bnb_nibble12(q_f32, pages, boxes, k_codec, v_codec, scale=scale, eps_cert=1e-3)
    bnb_us = (time.perf_counter() - t0) * 1e6 / 200.0

    raw_bytes = int(k_u16.nbytes + v_u16.nbytes)
    return {
        "model_id": model_id,
        "layer": 0,
        "head": 0,
        "tokens": usable,
        "head_dim": d,
        "pages": n_pages,
        "raw_bytes": raw_bytes,
        "compressed_bytes": comp_bytes,
        "ratio": round(comp_bytes / raw_bytes, 6),
        "memcmp_zero": True,
        "box_violations": box_viol,
        "full_err": float(np.max(np.abs(out_full - ref))),
        "bnb_1e3_err": float(np.max(np.abs(out_bnb - ref))),
        "bnb_1e3_cert_ub": float(st.certified_err_ub),
        "bnb_1e3_pages_pruned": int(st.pages_pruned),
        "bnb_1e3_pages_total": int(st.pages_total),
        "full_py_us": round(full_us, 2),
        "bnb_py_us": round(bnb_us, 2),
    }


def bench_state_vault() -> dict:
    from xeno_py.deltanet import DeltaNetStateVault, deltanet_verify_chunk

    rng = np.random.default_rng(2026)
    Hk, Hv, Dk, Dv, L = 16, 16, 128, 128, 4
    D_conv = 2 * Hk * Dk + Hv * Dv
    rec_root = rng.normal(0.0, 0.1, (Hv, Dk, Dv)).astype(np.float32)
    conv_root = rng.normal(0.0, 0.2, (D_conv, L)).astype(np.float32)
    conv_w = rng.normal(0.0, 0.1, (D_conv, L)).astype(np.float32)
    a_log = np.full(Hv, -1.0, dtype=np.float32)
    dt_bias = np.zeros(Hv, dtype=np.float32)
    norm_w = np.ones(Dv, dtype=np.float32)

    vault = DeltaNetStateVault(rec_root, conv_root)
    results = []
    for k in (1, 4, 8):
        r = rec_root.copy()
        c = conv_root.copy()
        mixed = rng.normal(0.0, 0.2, (k, D_conv)).astype(np.float32)
        z_in = rng.normal(0.0, 0.5, (k, Hv * Dv)).astype(np.float32)
        a_in = rng.normal(0.0, 0.5, (k, Hv)).astype(np.float32)
        b_in = rng.normal(0.0, 0.5, (k, Hv)).astype(np.float32)
        _ = deltanet_verify_chunk(mixed, c, conv_w, a_in, b_in, a_log, dt_bias, z_in, norm_w, r, Hk=Hk, Hv=Hv, Dk=Dk, Dv=Dv)
        raw_b = int(r.nbytes + c.nbytes)
        t0 = time.perf_counter()
        stored_b = vault.save_branch(f"k{k}", r, c)
        save_ms = (time.perf_counter() - t0) * 1e3
        r_chk, c_chk = vault.restore_pair(f"k{k}")
        assert np.array_equal(r_chk, r) and np.array_equal(c_chk, c)
        results.append({
            "K": k,
            "raw_bytes": raw_b,
            "delta_bytes": stored_b,
            "delta_ratio": round(stored_b / raw_b, 6),
            "save_ms": round(save_ms, 2),
            "memcmp_zero": True,
        })
    return {"branches": results, "cumulative_ratio": round(vault.compression_ratio, 6)}


def main() -> None:
    scalar = run_c_bench("scalar", ["-DXENO_FORCE_SCALAR"])
    avx2 = run_c_bench("avx2", ["-mavx2", "-mfma", "-fopenmp"])
    real_kv = bench_real_smollm2_kv()
    vault = bench_state_vault()

    receipt = {
        "date": "2026-12-26",
        "env": {
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "gpu": None,
            "note": "CPU-only VM; CUDA paths remain unverified_no_gpu.",
        },
        "c_scalar": scalar,
        "c_avx2_omp": avx2,
        "derived_speedups": {
            "splitzip_bf16_decode_avx2_vs_scalar_x": round(
                avx2["splitzip_bf16_16mib"]["dec_gbps"] / scalar["splitzip_bf16_16mib"]["dec_gbps"], 2
            ),
            "splitzip_bf16_encode_avx2_vs_scalar_x": round(
                avx2["splitzip_bf16_16mib"]["enc_gbps"] / scalar["splitzip_bf16_16mib"]["enc_gbps"], 2
            ),
            "zipkv_full_attend_avx2_vs_scalar_16k_d64_x": round(
                scalar["attention_clustered"][1]["zip_full_us"] / avx2["attention_clustered"][1]["zip_full_us"], 2
            ),
            "bnb_1e3_vs_scalar_zipkv_16k_d64_x": round(
                scalar["attention_clustered"][1]["zip_full_us"] / avx2["attention_clustered"][1]["bnb_1e3_us"], 2
            ),
        },
        "real_smollm2_kv": real_kv,
        "deltanet_state_vault": vault,
    }

    out_path = REPO / "docs" / "data" / "breakthroughs_2026_12_26.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
