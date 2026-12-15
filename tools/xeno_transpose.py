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


def fit_adjoint_plato_key(A: np.ndarray, B: np.ndarray):
    """Codex §4.4 rectangular Procrustes SVD: B ~= muB + s * (A - muA) @ R^T."""
    A64 = np.asarray(A, dtype=np.float64)
    B64 = np.asarray(B, dtype=np.float64)
    muA = A64.mean(axis=0)
    muB = B64.mean(axis=0)
    Ac = A64 - muA
    Bc = B64 - muB
    M = Bc.T @ Ac  # [d_B, d_A]
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    R = U @ Vt  # [d_B, d_A]
    denom = max(float(np.sum(Ac * Ac)), 1e-12)
    s = float(np.sum(S)) / denom
    # Check smaller-dim orthogonality error: R^T R = I if d_B >= d_A else R R^T = I
    if R.shape[0] >= R.shape[1]:
        gram = R.T @ R
        eye = np.eye(R.shape[1], dtype=np.float64)
    else:
        gram = R @ R.T
        eye = np.eye(R.shape[0], dtype=np.float64)
    orth_err = float(np.linalg.norm(gram - eye, ord="fro"))
    return muA, muB, R, s, orth_err


def eval_adjoint_plato_key(
    bank_A: np.ndarray,
    d_B: int,
    seed: int = 2026,
    n_anchors: int = 1280,
    n_queries: int = 16,
) -> dict:
    """Controlled Codex §4.4 test over real weights bank_A (d_A -> d_B) with 0 rebuild."""
    rng = np.random.default_rng(seed)
    n_rows, d_A = bank_A.shape
    m_fit = min(max(n_anchors, d_A * 2), n_rows // 2)
    # Random column-orthonormal R_true [d_B, d_A]
    G = rng.standard_normal((d_B, d_A))
    Q_qr, _ = np.linalg.qr(G, mode="reduced")
    R_true = Q_qr  # [d_B, d_A], R_true^T R_true = I_{d_A} when d_B >= d_A
    s_true = 1.85

    fit_idx = rng.choice(n_rows, size=m_fit, replace=False)
    XA = bank_A[fit_idx].astype(np.float64)
    YB = (s_true * (XA @ R_true.T)) + rng.standard_normal((m_fit, d_B)) * 0.01

    muA, muB, R_fit, s_fit, orth_err = fit_adjoint_plato_key(XA, YB)

    # Zero-rebuild retrieval over full real bank_A (never transformed or rebuilt!)
    bank32 = bank_A.astype(np.float32)
    R32 = R_fit.astype(np.float32)
    q_indices = rng.choice(n_rows, size=min(n_queries, n_rows), replace=False)
    hit1 = hit10 = 0
    cos_list = []
    for qi in q_indices:
        q_a = bank32[int(qi)]
        # Space-B query formed in R_true space
        q_b = (s_true * (R_true @ q_a.astype(np.float64))).astype(np.float32)
        # Zero-rebuild query adjoint: Q_A_adj = R_fit^T @ Q_B
        q_a_adj = R32.T @ q_b
        cos_q = float(np.dot(q_a_adj, q_a) / max(float(np.linalg.norm(q_a_adj) * np.linalg.norm(q_a)), 1e-12))
        cos_list.append(cos_q)

        # Compare Top-1 / Top-10 over frozen bank_A using oracle q_a vs adjoint q_a_adj
        scores_ref = bank32 @ q_a
        scores_adj = bank32 @ q_a_adj
        top_ref = np.argsort(scores_ref)[::-1][:10]
        top_adj = np.argsort(scores_adj)[::-1][:10]
        hit1 += int(top_adj[0] == top_ref[0])
        hit10 += int(len(set(top_adj.tolist()) & set(top_ref.tolist())) == 10)

    return {
        "mode": "real_bank_rectangular_zero_rebuild",
        "d_A": int(d_A),
        "d_B": int(d_B),
        "anchors": int(m_fit),
        "bank_rows": int(n_rows),
        "queries": int(len(q_indices)),
        "s_true": s_true,
        "s_fit": round(s_fit, 5),
        "orth_err": float(f"{orth_err:.3e}"),
        "mean_query_cosine": round(float(np.mean(cos_list)), 6),
        "zero_rebuild_top1_hits": f"{hit1}/{len(q_indices)}",
        "zero_rebuild_top10_exact": f"{hit10}/{len(q_indices)}",
    }


def find_head_or_embed(snap: pathlib.Path):
    """Locate (key, safetensors_path) for lm_head or embed_tokens in a snapshot."""
    st_files = sorted(snap.glob("*.safetensors"))
    head_key = head_file = emb_key = emb_file = None
    for stf in st_files:
        with safe_open(str(stf), framework="pt", device="cpu") as f:
            for k in sorted(f.keys()):
                if k == "lm_head.weight" or k.endswith(".lm_head.weight"):
                    head_key, head_file = k, stf
                elif "embed_tokens.weight" in k or "wte.weight" in k:
                    emb_key, emb_file = k, stf
    return (head_key or emb_key), (head_file or emb_file)


def load_local_vocab(snap: pathlib.Path, model_id: str) -> dict:
    """Load token->id map without triggering custom Python model code on Windows."""
    tj = snap / "tokenizer.json"
    if tj.is_file():
        data = json.loads(tj.read_text(encoding="utf-8"))
        vocab = dict(data.get("model", {}).get("vocab", {}))
        for tok in data.get("added_tokens", []):
            if "content" in tok and "id" in tok:
                vocab[tok["content"]] = int(tok["id"])
        if vocab:
            return vocab
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_id, local_files_only=True, trust_remote_code=False).get_vocab()


def eval_cross_model_shared_tokens(model_a: str, snap_a: pathlib.Path, w_a: np.ndarray, model_b: str) -> dict:
    """Empirical rectangular Procrustes on overlapping exact token strings (model_a -> model_b)."""
    snap_b = find_local_snapshot(model_b)
    key_b, file_b = find_head_or_embed(snap_b)
    if key_b is None:
        return {"error": f"No embed/lm_head found in {model_b}"}

    try:
        vocab_a = load_local_vocab(snap_a, model_a)
        vocab_b = load_local_vocab(snap_b, model_b)
    except Exception as exc:
        return {"mode": "cross_model_shared_tokens", "error": f"vocab load failed: {exc}"}
    shared = [(tok, vocab_a[tok], vocab_b[tok]) for tok in vocab_a.keys() if tok in vocab_b]
    shared.sort(key=lambda x: x[1])
    if len(shared) < 64:
        return {"shared_tokens": len(shared), "note": "Too few shared vocabulary tokens for Procrustes fit"}

    with safe_open(str(file_b), framework="pt", device="cpu") as f:
        w_b = f.get_tensor(key_b).to(torch.float32).contiguous().numpy()

    idx_a = np.array([s[1] for s in shared if s[1] < w_a.shape[0] and s[2] < w_b.shape[0]], dtype=np.int64)
    idx_b = np.array([s[2] for s in shared if s[1] < w_a.shape[0] and s[2] < w_b.shape[0]], dtype=np.int64)
    # Cap fit+eval anchors at <= 2048 rows for fast exact SVD on CPU
    rng = np.random.default_rng(77)
    perm = rng.permutation(len(idx_a))[:2048]
    split = int(len(perm) * 0.8)
    fit_sel, eval_sel = perm[:split], perm[split:]

    A_fit = w_a[idx_a[fit_sel]].astype(np.float64)
    B_fit = w_b[idx_b[fit_sel]].astype(np.float64)
    A_ev = w_a[idx_a[eval_sel]].astype(np.float64)
    B_ev = w_b[idx_b[eval_sel]].astype(np.float64)

    muA, muB, R_fit, s_fit, orth_err = fit_adjoint_plato_key(A_fit, B_fit)
    # Centered adjoint query Q_A_adj = R_fit^T @ (B_ev_row - muB)
    Bc_ev = B_ev - muB
    Ac_ev = A_ev - muA
    Q_A_adj = Bc_ev @ R_fit  # [n_eval, d_A]
    cos_pairs = np.sum(Q_A_adj * Ac_ev, axis=1) / np.maximum(
        np.linalg.norm(Q_A_adj, axis=1) * np.linalg.norm(Ac_ev, axis=1), 1e-12
    )

    # Zero-rebuild cross-space Top-1 / Top-10 accuracy among held-out shared anchors
    Ac_bank = (w_a - muA).astype(np.float32)
    hits1 = hits10 = 0
    for i in range(len(eval_sel)):
        q_adj = Q_A_adj[i].astype(np.float32)
        scores = Ac_bank @ q_adj
        top10 = np.argsort(scores)[::-1][:10]
        tgt = int(idx_a[eval_sel[i]])
        hits1 += int(top10[0] == tgt)
        hits10 += int(tgt in top10)

    return {
        "mode": "cross_model_shared_tokens",
        "model_a": model_a,
        "model_b": model_b,
        "tensor_b": key_b,
        "d_A": int(w_a.shape[1]),
        "d_B": int(w_b.shape[1]),
        "shared_tokens_total": int(len(idx_a)),
        "fit_rows": int(len(fit_sel)),
        "eval_rows": int(len(eval_sel)),
        "s_fit": round(s_fit, 5),
        "orth_err": float(f"{orth_err:.3e}"),
        "heldout_mean_cosine": round(float(np.mean(cos_pairs)), 5),
        "zero_rebuild_top1_hits": f"{hits1}/{len(eval_sel)}",
        "zero_rebuild_top10_hits": f"{hits10}/{len(eval_sel)}",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adjoint-target", default=None, help="Optional second HF model for cross-model rectangular Adjoint Plato's Key")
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
    adjoint_reports = []
    if target_head_key is not None and target_head_file is not None:
        with safe_open(str(target_head_file), framework="pt", device="cpu") as f:
            w_head = f.get_tensor(target_head_key).to(torch.float32).contiguous().numpy()
        v_rows, d_dim = w_head.shape

        # (a) Per-model Adjoint Plato's Key: 4-bit quantized bank <-> original FP32/BF16 queries (0 rebuild)
        q4_bank = sym_quant_per_row(w_head[: min(4096, v_rows)], bits=4)
        muA_q, muB_q, R_q, s_q, orth_q = fit_adjoint_plato_key(
            q4_bank[:512].astype(np.float64), w_head[:512].astype(np.float64)
        )
        rng_adj = np.random.default_rng(1337)
        q_idx = rng_adj.choice(q4_bank.shape[0], size=16, replace=False)
        h1_q = h10_q = 0
        cos_q_list = []
        R_q32 = R_q.astype(np.float32)
        for qi in q_idx:
            q_b = w_head[int(qi)] - muB_q.astype(np.float32)
            q_a_adj = R_q32.T @ q_b
            q_a_true = q4_bank[int(qi)] - muA_q.astype(np.float32)
            cos_q_list.append(float(np.dot(q_a_adj, q_a_true) / max(float(np.linalg.norm(q_a_adj) * np.linalg.norm(q_a_true)), 1e-12)))
            top_adj = np.argsort((q4_bank - muA_q.astype(np.float32)) @ q_a_adj)[::-1][:10]
            top_ref = np.argsort(w_head[: q4_bank.shape[0]] @ w_head[int(qi)])[::-1][:10]
            h1_q += int(top_adj[0] == top_ref[0])
            h10_q += int(len(set(top_adj.tolist()) & set(top_ref.tolist())) >= 8)
        adjoint_reports.append({
            "mode": "same_model_q4_to_bf16_zero_rebuild",
            "tensor": target_head_key,
            "dim": int(d_dim),
            "s_fit": round(s_q, 5),
            "orth_err": float(f"{orth_q:.3e}"),
            "mean_query_cosine": round(float(np.mean(cos_q_list)), 6),
            "zero_rebuild_top1_hits": f"{h1_q}/{len(q_idx)}",
            "zero_rebuild_top10_ge8_hits": f"{h10_q}/{len(q_idx)}",
        })

        # (b) Optional rectangular cross-model Adjoint Plato's Key (--adjoint-target)
        if cfg.adjoint_target:
            snap_b = find_local_snapshot(cfg.adjoint_target)
            key_b, file_b = find_head_or_embed(snap_b)
            d_B_target = d_dim
            if key_b is not None:
                with safe_open(str(file_b), framework="pt", device="cpu") as fb:
                    d_B_target = int(fb.get_slice(key_b).get_shape()[1])
            adjoint_reports.append(
                eval_adjoint_plato_key(w_head[: min(8192, v_rows)], d_B=d_B_target, seed=2026)
            )
            adjoint_reports.append(
                eval_cross_model_shared_tokens(cfg.model, snap, w_head, cfg.adjoint_target)
            )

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
        "adjoint_plato_key": adjoint_reports,
    }

    txt = json.dumps(report, indent=2)
    print(txt)
    if cfg.out:
        out_p = pathlib.Path(cfg.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
