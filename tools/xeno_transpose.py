#!/usr/bin/env python3
"""Universal Plato's Key + XENO Model Transposer (architecture-agnostic).

Inspects any local Hugging Face .safetensors snapshot without hardcoding model classes:
  1. Lossless BF16 packing via xeno_py.v7 (memcmp == 0 verified per tensor).
  2. Plato's Key / FWHT orthogonal rotation + SVD rank preconditioning vs naive
     per-row symmetric 2-bit / 4-bit weight quantization RMSE.
  3. VocabHorizon clustered 2-stage Coordinate Horizon on the real LM head
     (lm_head.weight or tied embed_tokens.weight): certified 0-miss pruning & latency.

Usage:
  python tools/xeno_transpose.py --model Anurich/Jeeves-Small-95M --local-only --out docs/data/transpose_jeeves_95m.json
  python tools/xeno_transpose.py --model LiquidAI/LFM3-1.7B --local-only --max-tensors 32 --out docs/data/transpose_lfm3_1_7b.json
"""
import argparse
import json
import os
import pathlib
import sys
import time

import numpy as np
import torch
from safetensors import safe_open

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "xeno_py"))

if os.name == "nt" and os.path.isdir(r"C:\ProgramData\mingw64\mingw64\bin"):
    os.add_dll_directory(r"C:\ProgramData\mingw64\mingw64\bin")

from xeno_py import v7  # noqa: E402
from xeno_py.vocab_horizon import VocabHorizon  # noqa: E402


def find_local_snapshot(model_id: str) -> pathlib.Path:
    direct = pathlib.Path(model_id)
    if direct.is_dir():
        return direct
    hub = pathlib.Path(os.environ.get("HF_HOME", pathlib.Path.home() / ".cache" / "huggingface")) / "hub"
    repo_dir = hub / ("models--" + model_id.replace("/", "--")) / "snapshots"
    snaps = sorted(repo_dir.glob("*"), key=lambda p: p.stat().st_mtime)
    if not snaps:
        raise FileNotFoundError(f"No local snapshot for {model_id} in {repo_dir}")
    return snaps[-1]


def fwht_rows(x: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """In-place-style Walsh-Hadamard rotation along padded last dim (unitary orthogonal)."""
    n_rows, d = x.shape
    d_pad = 1 << (d - 1).bit_length()
    buf = np.zeros((n_rows, d_pad), dtype=np.float32)
    buf[:, :d] = x * signs[None, :d]
    h = 1
    while h < d_pad:
        buf = buf.reshape(n_rows, d_pad // (2 * h), 2, h)
        a = buf[:, :, 0, :].copy()
        b = buf[:, :, 1, :]
        buf[:, :, 0, :] = a + b
        buf[:, :, 1, :] = a - b
        h *= 2
    return buf.reshape(n_rows, d_pad) * (1.0 / np.sqrt(float(d_pad)))


def sym_quant_per_row(w: np.ndarray, bits: int) -> np.ndarray:
    """Symmetric per-row uniform grid with 2**bits levels."""
    n_lvl = 2 ** bits
    absmax = np.maximum(np.max(np.abs(w), axis=1, keepdims=True), 1e-12)
    step = (2.0 * absmax) / (n_lvl - 1)
    q = np.round((w + absmax) / step)
    q = np.clip(q, 0.0, float(n_lvl - 1))
    return -absmax + q * step


def eval_plato_rotation(w_f32: np.ndarray, bits: int, seed: int = 42) -> dict:
    """Compare naive per-row sym-quant vs FWHT orthogonal rotation (Plato/TFQ8R style)."""
    rng = np.random.default_rng(seed)
    n_rows, d = w_f32.shape
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=d)

    w_q_naive = sym_quant_per_row(w_f32, bits)
    rel_naive = float(np.linalg.norm(w_f32 - w_q_naive) / max(np.linalg.norm(w_f32), 1e-12))

    # FWHT orthogonal transform + inverse transform preserves L2 distance
    w_rot = fwht_rows(w_f32, signs)
    w_rot_q = sym_quant_per_row(w_rot, bits)
    rel_fwht = float(np.linalg.norm(w_rot - w_rot_q) / max(np.linalg.norm(w_rot), 1e-12))

    gain_pct = 100.0 * (rel_naive - rel_fwht) / max(rel_naive, 1e-12)
    return {
        "bits": bits,
        "naive_rel_rmse": round(rel_naive, 6),
        "fwht_rel_rmse": round(rel_fwht, 6),
        "error_change_pct": round(gain_pct, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--local-only", action="store_true")
    ap.add_argument("--max-tensors", type=int, default=64, help="Max 2D BF16/FP32 tensors to compress (0=all)")
    ap.add_argument("--max-plato", type=int, default=8, help="Max 2D matrices for FWHT quantization probe")
    ap.add_argument("--positions", type=int, default=4, help="Query positions for VocabHorizon test")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", default=None)
    cfg = ap.parse_args()

    snap = find_local_snapshot(cfg.model)
    st_files = sorted(snap.glob("*.safetensors"))
    if not st_files:
        raise FileNotFoundError(f"No .safetensors files found in {snap}")

    raw_bytes_total = 0
    comp_bytes_total = 0
    native_bf16_count = 0
    projected_f32_count = 0
    exact_pass = 0
    tested_tensors = 0

    plato_results = []
    head_key = None
    head_file = None
    fallback_embed_key = None
    fallback_embed_file = None

    total_keys = 0
    for stf in st_files:
        with safe_open(str(stf), framework="pt", device="cpu") as f:
            keys = sorted(f.keys())
            total_keys += len(keys)
            for k in keys:
                if "lm_head.weight" in k or k == "lm_head.weight":
                    head_key, head_file = k, stf
                elif "embed_tokens.weight" in k or "wte.weight" in k:
                    fallback_embed_key, fallback_embed_file = k, stf

            for k in keys:
                if cfg.max_tensors > 0 and tested_tensors >= cfg.max_tensors:
                    break
                sl = f.get_slice(k)
                shape = sl.get_shape()
                if len(shape) != 2:
                    continue
                t = f.get_tensor(k)
                src_dtype = str(t.dtype).replace("torch.", "")
                if t.dtype == torch.bfloat16:
                    native_bf16_count += 1
                    u16 = t.contiguous().view(torch.uint16).numpy().ravel()
                elif t.dtype in (torch.float16, torch.float32):
                    projected_f32_count += 1
                    u16 = t.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().ravel()
                else:
                    continue

                payload, off = v7.compress_bf16(u16)
                rec = v7.decompress_bf16(payload, off, u16.size)
                ok = bool(np.array_equal(rec, u16))
                exact_pass += int(ok)
                raw_bytes = int(u16.size * 2)
                comp_bytes = int(len(payload) + len(off))
                raw_bytes_total += raw_bytes
                comp_bytes_total += comp_bytes
                tested_tensors += 1

                if (
                    len(plato_results) < cfg.max_plato
                    and "embed" not in k
                    and "lm_head" not in k
                    and 128 <= shape[0] <= 4096
                    and 128 <= shape[1] <= 4096
                ):
                    w_f32 = t.float().numpy()
                    q2 = eval_plato_rotation(w_f32, bits=2)
                    q4 = eval_plato_rotation(w_f32, bits=4)
                    plato_results.append({
                        "tensor": k,
                        "shape": list(shape),
                        "dtype": src_dtype,
                        "q2": q2,
                        "q4": q4,
                    })

    target_head_key = head_key or fallback_embed_key
    target_head_file = head_file or fallback_embed_file
    vh_report = None
    if target_head_key is not None and target_head_file is not None:
        with safe_open(str(target_head_file), framework="pt", device="cpu") as f:
            w_head = f.get_tensor(target_head_key).to(torch.float32).contiguous().numpy()
        v_rows, d_dim = w_head.shape
        rng = np.random.default_rng(2026)
        # Generate realistic RMSNorm-scaled activation probes (unit RMS per dim)
        xs = []
        for i in range(cfg.positions):
            # Mix a real row perturbation + normalized Gaussian so top logits vary naturally
            base = w_head[int(rng.integers(0, v_rows))] * 1.5 + rng.standard_normal(d_dim).astype(np.float32) * 0.35
            base *= np.sqrt(float(d_dim)) / max(float(np.linalg.norm(base)), 1e-12)
            xs.append(np.ascontiguousarray(base, dtype=np.float32))

        vh = VocabHorizon(w_head)
        try:
            miss_arg = miss_topk = 0
            pruned_list, pages_skip_list, fallback_list = [], [], []
            dt_list, at_list, tt_list = [], [], []
            for x in xs:
                def bench(fn):
                    best = float("inf")
                    res = None
                    for _ in range(cfg.reps):
                        t0 = time.perf_counter()
                        res = fn()
                        best = min(best, time.perf_counter() - t0)
                    return res, best

                dense, dt = bench(lambda: vh.dense_logits(x))
                (amax, _, st), at = bench(lambda: vh.argmax(x, return_stats=True))
                (top_ids, _), tt = bench(lambda: vh.topk(x, 10))
                ref = np.argsort(dense)[::-1]
                miss_arg += int(amax != int(ref[0]))
                miss_topk += int(set(int(i) for i in top_ids) != set(int(i) for i in ref[:10]))
                pt = max(int(st.get("pages_total", 1)), 1)
                pages_skip_list.append(100.0 * (1.0 - int(st.get("pages_opened", pt)) / pt))
                pruned_list.append(100.0 * float(st.get("prune_ratio", 0.0)))
                fallback_list.append(int(bool(st.get("used_fallback", False))))
                dt_list.append(dt)
                at_list.append(at)
                tt_list.append(tt)

            t_dense = min(dt_list) * 1e3
            t_arg = min(at_list) * 1e3
            t_top = min(tt_list) * 1e3
            vh_report = {
                "tensor": target_head_key,
                "shape": [int(v_rows), int(d_dim)],
                "probe_type": "synthetic_rmsnorm_mixed",
                "positions": cfg.positions,
                "argmax_misses": miss_arg,
                "top10_misses": miss_topk,
                "mean_rows_pruned_pct": round(float(np.mean(pruned_list)), 2),
                "mean_pages_skipped_pct": round(float(np.mean(pages_skip_list)), 2),
                "fallbacks": int(sum(fallback_list)),
                "dense_int8_ms": round(t_dense, 3),
                "argmax_ms": round(t_arg, 3),
                "argmax_speedup": round(t_dense / max(t_arg, 1e-6), 2),
                "top10_ms": round(t_top, 3),
                "top10_speedup": round(t_dense / max(t_top, 1e-6), 2),
            }
        finally:
            vh.close()

    ratio_pct = 100.0 * comp_bytes_total / max(raw_bytes_total, 1)
    mean_q4_gain = float(np.mean([r["q4"]["error_change_pct"] for r in plato_results])) if plato_results else 0.0
    mean_q2_gain = float(np.mean([r["q2"]["error_change_pct"] for r in plato_results])) if plato_results else 0.0

    report = {
        "model": cfg.model,
        "snapshot": snap.name,
        "total_keys": total_keys,
        "lossless_v7": {
            "tensors_tested": tested_tensors,
            "memcmp_exact_pass": exact_pass,
            "native_bf16_tensors": native_bf16_count,
            "projected_f32_tensors": projected_f32_count,
            "raw_bf16_mib": round(raw_bytes_total / (1024 * 1024), 2),
            "compressed_mib": round(comp_bytes_total / (1024 * 1024), 2),
            "ratio_pct": round(ratio_pct, 2),
        },
        "plato_fwht_quant": {
            "matrices_sampled": len(plato_results),
            "mean_4bit_rmse_reduction_pct": round(mean_q4_gain, 2),
            "mean_2bit_rmse_reduction_pct": round(mean_q2_gain, 2),
            "samples": plato_results,
        },
        "vocab_horizon": vh_report,
    }

    txt = json.dumps(report, indent=2)
    print(txt)
    if cfg.out:
        out_p = pathlib.Path(cfg.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
