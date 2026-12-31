#!/usr/bin/env python3
"""Real-model falsification study: O(d) & O(d^2) covariance and RoPE-phase variance
corrections for XENO Dyadic-KV residual buckets (MIT).

Compares on the EXACT SAME residual buckets M_t (-) U_t (use_quant=0,
alpha in {1.0, 2.0, 4.0, 8.0}) as Part (b) of
benchmarks/bench_cartridge_and_dyadic_real.py across all 48 KV heads of both
locally cached models (local_files_only=True, seed=20261231, CPU FP32):
  - Qwen/Qwen2.5-0.5B-Instruct (24 layers x 2 KV heads = 48, gqa=7, hd=64, rope_theta=1e6)
  - LiquidAI/LFM2-350M         ( 6 layers x 8 KV heads = 48, gqa=2, hd=64, rope_theta=1e6)

Methods compared on identical (sel_blocks, p_tilde_t, forest residual buckets):
  1. gate_off                : delta_b = 0, v_bar (parity-verified vs C99 mode 0)
  2. rem_certified           : delta_cand gated by log(m) & ub_b, v_bar (parity-verified vs C99 mode 3)
  3. oracle_vbar_true_lse    : exact true bucket LSE logits, v_bar (isolates logit error)
  4. oracle_vtrue_gate_off   : gate_off logits, exact true softmax-weighted bucket v (isolates value error)
  5. oracle_vtrue_rem_cert   : rem_certified logits, exact true softmax-weighted bucket v
  6. oracle_fullcov_rem_cert : O(d^2) full Stein Cov(v, k0) @ q_rot / sqrt(d) clipped to residual [v_min, v_max], rem_certified logits
  7. oracle_fullcov_true_lse : O(d^2) full Stein Cov(v, k0) @ q_rot / sqrt(d) clipped to residual [v_min, v_max], exact true bucket LSE logits
  8. diag_cov_rem_cert       : O(d) exact-IE diagonal cross-moment sum_kv[i], residual [v_min, v_max], rem_certified logits
  9. diag_cov_gate_off       : O(d) exact-IE diagonal cross-moment sum_kv[i], residual [v_min, v_max], gate_off logits
 10. diag_cov_gate_off_bktbox: O(d) exact-IE diagonal cross-moment sum_kv[i], bucket [v_min, v_max] (strict IE-safe), gate_off logits
 11. rope_sinc2_rem_cert     : O(d) sinc(theta_m * span / 2)^2 attenuated delta_cand, rem_certified gate, v_bar
 12. rope_sinc2_diag_cov     : O(d) sinc(theta_m * span / 2)^2 attenuated delta_cand + diag_cov (bktbox)
 13. rope_phaseavg_rem_cert  : O(d) pair-level phase-averaged (c2, s2) factor in delta_cand, rem_certified gate, v_bar
 14. rope_phaseavg_diag_cov  : O(d) pair-level phase-averaged (c2, s2) factor + diag_cov (bktbox)
 15. rope_sinc_mean_off      : O(d) sinc(theta_m * span / 2) attenuated mean_logit (delta_b = 0), v_bar
 16. rope_sinc_mean_diag_cov : O(d) sinc(theta_m * span / 2) attenuated mean_logit (delta_b = 0) + diag_cov (bktbox)

Also reports the compaction floor (exact H_t U U_t at p_tilde_t + exact residual
LSE/v_true vs true causal attention at original positions t-j).

Writes LF-only JSON to docs/data/dyadic_cov_study_2026_12_31.json.
"""
from __future__ import annotations

import ctypes
import datetime as dt
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = Path(__file__).resolve().parent.parent
OUT_JSON = REPO / "docs" / "data" / "dyadic_cov_study_2026_12_31.json"

if os.name == "nt" and os.path.isdir(r"C:\ProgramData\mingw64\mingw64\bin"):
    os.add_dll_directory(r"C:\ProgramData\mingw64\mingw64\bin")

# Reuse exact sequence, constants, and helpers from bench_cartridge_and_dyadic_real.py
sys.path.insert(0, str(REPO / "benchmarks"))
import bench_cartridge_and_dyadic_real as base_bench  # noqa: E402

SEED = base_bench.SEED
PRE_EVICTION_GATE_TOL = base_bench.PRE_EVICTION_GATE_TOL
MODEL_IDS = list(base_bench.MODEL_IDS)
PART_B_TEXT = base_bench.PART_B_TEXT

ALPHAS = [1.0, 2.0, 4.0, 8.0]
S = 4
B = 16
W_B = 4
K_BLK = 4
TARGET_LEN = 512
N_EVAL = 16
HALF_PI = 0.5 * math.pi

METHODS = [
    "gate_off",
    "rem_certified",
    "oracle_vbar_true_lse",
    "oracle_vtrue_gate_off",
    "oracle_vtrue_rem_cert",
    "oracle_fullcov_rem_cert",
    "oracle_fullcov_true_lse",
    "diag_cov_rem_cert",
    "diag_cov_gate_off",
    "diag_cov_gate_off_bktbox",
    "rope_sinc2_rem_cert",
    "rope_sinc2_diag_cov",
    "rope_phaseavg_rem_cert",
    "rope_phaseavg_diag_cov",
    "rope_sinc_mean_off",
    "rope_sinc_mean_diag_cov",
    "compaction_floor_oracle",
]

# Methods eligible for the O(d) promotion decision rule (strictly O(d), exact IE-safe, zero oracle info).
CANDIDATE_OD_METHODS = [
    "diag_cov_rem_cert",
    "diag_cov_gate_off_bktbox",
    "rope_sinc2_rem_cert",
    "rope_sinc2_diag_cov",
    "rope_phaseavg_rem_cert",
    "rope_phaseavg_diag_cov",
    "rope_sinc_mean_off",
    "rope_sinc_mean_diag_cov",
]


def _sinc_rad(x: np.ndarray) -> np.ndarray:
    """Unnormalized sinc(x) = sin(x) / x with sinc(0) = 1."""
    out = np.ones_like(x, dtype=np.float64)
    nz = np.abs(x) > 1e-12
    out[nz] = np.sin(x[nz]) / x[nz]
    return out


def _apply_rope_batch(x: np.ndarray, pos: float, theta: np.ndarray) -> np.ndarray:
    """Apply R(pos) to interleaved 2D pairs. x shape [..., d]."""
    ang = pos * theta
    c = np.cos(ang)
    s = np.sin(ang)
    x0 = x[..., 0::2]
    x1 = x[..., 1::2]
    out = np.empty_like(x, dtype=np.float64)
    out[..., 0::2] = c * x0 - s * x1
    out[..., 1::2] = s * x0 + c * x1
    return out


def _apply_rope_per_pos(x: np.ndarray, pos_arr: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Apply R(pos_arr[j]) to x[j]. x shape [N, d], pos_arr shape [N]."""
    ang = pos_arr[:, None] * theta[None, :]
    c = np.cos(ang)
    s = np.sin(ang)
    x0 = x[:, 0::2]
    x1 = x[:, 1::2]
    out = np.empty_like(x, dtype=np.float64)
    out[:, 0::2] = c * x0 - s * x1
    out[:, 1::2] = s * x0 + c * x1
    return out


def _outward_up(x: np.ndarray | float) -> np.ndarray | float:
    return x + np.abs(x) * 1e-12 + 1e-12


def _outward_down(x: np.ndarray | float) -> np.ndarray | float:
    return x - np.abs(x) * 1e-12 - 1e-12


def _max_sinusoid_arc_vec(a: np.ndarray, b: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Vectorized max_{alpha in [-delta, delta]} (a cos alpha + b sin alpha), 0 <= delta < pi/2."""
    R = np.hypot(a, b)
    gamma = np.arctan2(b, a)
    cd = np.cos(delta)
    sd = np.sin(delta)
    e_max = np.maximum(a * cd + b * sd, a * cd - b * sd)
    return np.where(np.abs(gamma) <= delta, R, e_max)


def _bucket_ub_vec(
    q0_heads: np.ndarray,  # [gqa, d]
    t: int,
    b_start: int,
    b_end: int,
    r_pair_max: np.ndarray,  # [np]
    k0_min: np.ndarray,      # [d]
    k0_max: np.ndarray,      # [d]
    theta: np.ndarray,       # [np]
    d: int,
) -> np.ndarray:
    """Exact match to xeno_dkv_bucket_ub in core/xeno_dyadic_kv.h, vectorized over gqa heads."""
    inv_sqrt_d = 1.0 / math.sqrt(float(d))
    j_mid = 0.5 * (float(b_start) + float(b_end - 1))
    half_span = 0.5 * float(b_end - 1 - b_start)
    th_abs = np.abs(theta)
    delta = half_span * th_abs  # [np]

    q0r = q0_heads[:, 0::2]  # [gqa, np]
    q0i = q0_heads[:, 1::2]
    r_q = np.hypot(q0r, q0i)  # [gqa, np]
    so2_ub = r_q * r_pair_max[None, :]
    pair_ub = so2_ub.copy()

    mask_arc = delta < HALF_PI
    if np.any(mask_arc):
        lo0 = k0_min[0::2][mask_arc]
        lo1 = k0_min[1::2][mask_arc]
        hi0 = k0_max[0::2][mask_arc]
        hi1 = k0_max[1::2][mask_arc]
        th_m = theta[mask_arc]
        del_m = delta[mask_arc]
        ang = (float(t) - j_mid) * th_m
        ca = np.cos(ang)[None, :]
        sa = np.sin(ang)[None, :]
        qr_m = q0r[:, mask_arc]
        qi_m = q0i[:, mask_arc]
        qt0 = ca * qr_m - sa * qi_m
        qt1 = sa * qr_m + ca * qi_m

        if half_span == 0.0:
            t0 = np.where(qt0 >= 0.0, qt0 * hi0[None, :], qt0 * lo0[None, :])
            t1 = np.where(qt1 >= 0.0, qt1 * hi1[None, :], qt1 * lo1[None, :])
            box_ub = t0 + t1
        else:
            corners = ((lo0, lo1), (lo0, hi1), (hi0, lo1), (hi0, hi1))
            box_ub = np.full_like(qt0, -np.inf)
            for v0, v1 in corners:
                a = qt0 * v0[None, :] + qt1 * v1[None, :]
                b = qt1 * v0[None, :] - qt0 * v1[None, :]
                cu = _max_sinusoid_arc_vec(a, b, del_m[None, :])
                box_ub = np.maximum(box_ub, cu)
        p_m = pair_ub[:, mask_arc]
        pair_ub[:, mask_arc] = np.where(r_q[:, mask_arc] > 0.0, np.minimum(p_m, box_ub), p_m)

    slack = (1e-11 + 1e-14 * (float(t) * th_abs + 1.0))[None, :] * r_q * (r_pair_max[None, :] + 1.0) + 1e-12
    ub = np.sum(pair_ub + slack, axis=-1) * inv_sqrt_d
    return ub + np.abs(ub) * 1e-12 + 1e-12


def _block_ub_vec(
    q0_heads: np.ndarray,
    t: int,
    b_start: int,
    b_end: int,
    r_pair_max: np.ndarray,
    k0_min: np.ndarray,
    k0_max: np.ndarray,
    pair_mask: np.ndarray,
    theta: np.ndarray,
    d: int,
) -> np.ndarray:
    """Exact match to xeno_dkv_block_ub in core/xeno_dyadic_kv.h, vectorized over gqa heads."""
    inv_sqrt_d = 1.0 / math.sqrt(float(d))
    j_mid = 0.5 * (float(b_start) + float(b_end - 1))
    half_span = 0.5 * float(b_end - 1 - b_start)
    th_abs = np.abs(theta)
    delta = half_span * theta

    q0r = q0_heads[:, 0::2]
    q0i = q0_heads[:, 1::2]
    r_q = np.hypot(q0r, q0i)
    pair_ub = r_q * r_pair_max[None, :]

    if np.any(pair_mask):
        lo0 = k0_min[0::2][pair_mask]
        lo1 = k0_min[1::2][pair_mask]
        hi0 = k0_max[0::2][pair_mask]
        hi1 = k0_max[1::2][pair_mask]
        th_m = theta[pair_mask]
        del_m = delta[pair_mask]
        ang = (float(t) - j_mid) * th_m
        ca = np.cos(ang)[None, :]
        sa = np.sin(ang)[None, :]
        qr_m = q0r[:, pair_mask]
        qi_m = q0i[:, pair_mask]
        qt0 = ca * qr_m - sa * qi_m
        qt1 = sa * qr_m + ca * qi_m
        corners = ((lo0, lo1), (lo0, hi1), (hi0, lo1), (hi0, hi1))
        box_ub = np.full_like(qt0, -np.inf)
        for v0, v1 in corners:
            a = qt0 * v0[None, :] + qt1 * v1[None, :]
            b = qt1 * v0[None, :] - qt0 * v1[None, :]
            cu = _max_sinusoid_arc_vec(a, b, del_m[None, :])
            box_ub = np.maximum(box_ub, cu)
        p_m = pair_ub[:, pair_mask]
        pair_ub[:, pair_mask] = np.where(r_q[:, pair_mask] > 0.0, np.minimum(p_m, box_ub), p_m)

    slack = (1e-11 + 1e-14 * (float(t) * th_abs + 1.0))[None, :] * r_q * (r_pair_max[None, :] + 1.0) + 1e-12
    ub = np.sum(pair_ub + slack, axis=-1) * inv_sqrt_d
    return ub + np.abs(ub) * 1e-12 + 1e-12


def _new_method_stats() -> dict[str, Any]:
    return {
        "rl2": [],
        "cos": [],
        "max_abs_err": 0.0,
        "n_head_queries": 0,
        "n_res_head_pairs": 0,
        "gates_active": 0,
        "gates_blocked": 0,
        "block_ub_checks": 0,
        "block_ub_viol": 0,
        "bucket_ub_checks": 0,
        "bucket_ub_viol": 0,
        "false_cert_vs_ub": 0,
        "mgf_over_ub": 0,
        "mgf_over_true_max": 0,
        "mgf_over_true_lse": 0,
        "nonfinite_count": 0,
        "v_eff_clip_hits": 0,
        "v_eff_coords": 0,
        "sum_delta_b": 0.0,
        "max_delta_b": 0.0,
        "sum_v_err_l2": 0.0,
        "sum_v_true_norm": 0.0,
    }


def _finalize_stats(st: dict[str, Any]) -> dict[str, Any]:
    rl2 = np.asarray(st["rl2"], dtype=np.float64)
    cs = np.asarray(st["cos"], dtype=np.float64)
    finite_mask = np.isfinite(rl2)
    f_rl2 = rl2[finite_mask]
    f_cs = cs[np.isfinite(cs)]
    nr = max(1, int(st["n_res_head_pairs"]))
    ng = int(st["gates_active"] + st["gates_blocked"])
    nvc = int(st["v_eff_coords"])
    return {
        "n_head_queries": int(st["n_head_queries"]),
        "n_res_head_pairs": int(st["n_res_head_pairs"]),
        "mean_rel_l2": round(float(np.mean(f_rl2)), 6) if f_rl2.size else None,
        "p95_rel_l2": round(float(np.percentile(f_rl2, 95)), 6) if f_rl2.size else None,
        "max_rel_l2": round(float(np.max(f_rl2)), 6) if f_rl2.size else None,
        "mean_cos": round(float(np.mean(f_cs)), 6) if f_cs.size else None,
        "min_cos": round(float(np.min(f_cs)), 6) if f_cs.size else None,
        "max_abs_err": round(float(st["max_abs_err"]), 6),
        "gates_active": int(st["gates_active"]),
        "gates_blocked": int(st["gates_blocked"]),
        "certified_frac": round(float(st["gates_active"]) / ng, 5) if ng > 0 else None,
        "mean_delta_b": round(float(st["sum_delta_b"]) / nr, 6),
        "max_delta_b": round(float(st["max_delta_b"]), 6),
        "block_ub_checks": int(st["block_ub_checks"]),
        "block_ub_viol": int(st["block_ub_viol"]),
        "bucket_ub_checks": int(st["bucket_ub_checks"]),
        "bucket_ub_viol": int(st["bucket_ub_viol"]),
        "ub_violations": int(st["block_ub_viol"] + st["bucket_ub_viol"]),
        "false_cert_vs_ub": int(st["false_cert_vs_ub"]),
        "mgf_over_ub": int(st["mgf_over_ub"]),
        "mgf_over_true_max": int(st["mgf_over_true_max"]),
        "mgf_over_true_lse": int(st["mgf_over_true_lse"]),
        "nonfinite_count": int(st["nonfinite_count"]),
        "v_eff_clip_frac": round(float(st["v_eff_clip_hits"]) / nvc, 5) if nvc > 0 else None,
        "mean_res_v_rel_l2": (
            round(float(st["sum_v_err_l2"] / max(st["sum_v_true_norm"], 1e-12)), 6)
            if st["sum_v_true_norm"] > 0.0 else None
        ),
    }


def _eval_online_forest_and_blocks(
    k_post: np.ndarray,     # [T, d] float32 interleaved
    v_in: np.ndarray,       # [T, d] float32
    q_post: np.ndarray,     # [T, gqa, d] float32 interleaved
    theta: np.ndarray,      # [np] float64
    q_times: np.ndarray,    # [n_eval] uint32 sorted asc
    stats_by_alpha: dict[float, dict[str, dict[str, Any]]],
    diag_by_alpha: dict[float, dict[str, Any]],
) -> None:
    """Exact replica of xeno_dyadic_kv.h (use_quant=0) evaluating all study methods
    on the EXACT same residual buckets M_t (-) U_t for one KV head group."""
    T, d = k_post.shape
    gqa = q_post.shape[1]
    np_ = d // 2
    inv_sqrt_d = 1.0 / math.sqrt(float(d))
    pair_mask = (np.abs(theta) * float(B - 1)) < HALF_PI

    # Precompute exact derotated keys k0_exact and values v_exact in FP64 (matches C99 float->double cast)
    k0_exact = _apply_rope_per_pos(k_post.astype(np.float64), -np.arange(T, dtype=np.float64), theta)
    v_exact = v_in.astype(np.float64)
    k_post64 = k_post.astype(np.float64)
    q_post64 = q_post.astype(np.float64)

    # Incremental binary-carry dyadic forest M_t + cold blocks (exact mirror of xeno_dyadic_kv.h)
    evicted_upto = S
    forest: list[dict[str, Any]] = []
    blocks: list[dict[str, Any]] = []

    def push_forest_token(j: int) -> None:
        k0 = k0_exact[j]
        vj = v_exact[j]
        rn = np.hypot(k0[0::2], k0[1::2])
        bkt = {
            "level": 0,
            "start": j,
            "end": j + 1,
            "m": 1,
            "sum_p": float(j),
            "sum_k": k0.copy(),
            "sum_v": vj.copy(),
            "sum_k2": k0 * k0,
            "sum_kv": k0 * vj,
            "r_pair_max": _outward_up(rn),
            "k0_min": _outward_down(k0),
            "k0_max": _outward_up(k0),
            "v_min": vj.copy(),
            "v_max": vj.copy(),
        }
        forest.append(bkt)
        while len(forest) >= 2 and forest[-1]["level"] == forest[-2]["level"]:
            right = forest.pop()
            left = forest[-1]
            left["level"] += 1
            left["end"] = right["end"]
            left["m"] += right["m"]
            left["sum_p"] += right["sum_p"]
            left["sum_k"] += right["sum_k"]
            left["sum_v"] += right["sum_v"]
            left["sum_k2"] += right["sum_k2"]
            left["sum_kv"] += right["sum_kv"]
            left["r_pair_max"] = np.maximum(left["r_pair_max"], right["r_pair_max"])
            left["k0_min"] = np.minimum(left["k0_min"], right["k0_min"])
            left["k0_max"] = np.maximum(left["k0_max"], right["k0_max"])
            left["v_min"] = np.minimum(left["v_min"], right["v_min"])
            left["v_max"] = np.maximum(left["v_max"], right["v_max"])

    def build_block(b_start: int, b_end: int) -> None:
        k_sl = k0_exact[b_start:b_end]  # [B, d]
        n = b_end - b_start
        u = k_sl.copy()
        for m_i in range(np_):
            if not pair_mask[m_i]:
                u[:, 2 * m_i] = 0.0
                u[:, 2 * m_i + 1] = 0.0
        nrms = np.linalg.norm(u, axis=-1)
        mean_norm = float(np.mean(nrms))
        inv_n = np.where(nrms > 0.0, 1.0 / np.maximum(nrms, 1e-300), 0.0)
        mean_dir = np.sum(u * inv_n[:, None], axis=0) / float(n)
        desc = mean_norm * mean_dir
        for m_i in range(np_):
            if not pair_mask[m_i]:
                desc[2 * m_i] = 0.0
                desc[2 * m_i + 1] = 0.0
        rn = np.hypot(k_sl[:, 0::2], k_sl[:, 1::2])
        blocks.append({
            "start": b_start,
            "end": b_end,
            "desc": desc,
            "r_pair_max": _outward_up(np.max(rn, axis=0)),
            "k0_min": _outward_down(np.min(k_sl, axis=0)),
            "k0_max": _outward_up(np.max(k_sl, axis=0)),
        })

    ei = 0
    n_eval = len(q_times)
    for t in range(T):
        rel = max(0, t - S)
        q_blk = (rel // B) + 1
        keep = min(q_blk, W_B)
        b_t = q_blk - keep
        s_t = S + b_t * B
        while evicted_upto < s_t:
            push_forest_token(evicted_upto)
            evicted_upto += 1
        while len(blocks) < b_t:
            bs = S + len(blocks) * B
            build_block(bs, bs + B)

        while ei < n_eval and int(q_times[ei]) == t:
            ei += 1
            sink_end = min(S, t + 1)
            local_start = s_t
            local_end = (t + 1) if s_t <= t else s_t

            # Exact base queries q_base = q_post[t] (shape [gqa, d])
            q_base = q_post64[t]
            q0_base = _apply_rope_batch(q_base, -float(t), theta)

            # GQA max-pool block selection (invariant to positive alpha > 0!)
            sel_idx: list[int] = []
            if K_BLK > 0 and b_t > 0:
                descs = np.stack([blk["desc"] for blk in blocks[:b_t]], axis=0)  # [b_t, d]
                scores_blk = np.max(q0_base @ descs.T, axis=0)  # [b_t]
                # Tie-break by lower blk_idx (matches xeno_dkv_cmp_score_desc)
                order = sorted(range(b_t), key=lambda bi: (-float(scores_blk[bi]), bi))
                n_sel = min(K_BLK, b_t)
                sel_idx = sorted(order[:n_sel])
            n_sel = len(sel_idx)
            p_t_tilde = (S + n_sel * B + (t - s_t)) if s_t <= t else t

            # Discrete keys & values (hot + retrieved) at compacted positions p_tilde_t
            disc_k_parts = []
            disc_v_parts = []
            if sink_end > 0:
                pos_s = np.arange(sink_end, dtype=np.float64)
                disc_k_parts.append(_apply_rope_per_pos(k0_exact[:sink_end], pos_s, theta))
                disc_v_parts.append(v_exact[:sink_end])
            if local_end > local_start:
                pos_l = float(S + n_sel * B) + np.arange(local_end - local_start, dtype=np.float64)
                disc_k_parts.append(_apply_rope_per_pos(k0_exact[local_start:local_end], pos_l, theta))
                disc_v_parts.append(v_exact[local_start:local_end])
            for r_i, bi in enumerate(sel_idx):
                blk = blocks[bi]
                pos_b = float(S + r_i * B) + np.arange(B, dtype=np.float64)
                disc_k_parts.append(_apply_rope_per_pos(k0_exact[blk["start"]:blk["end"]], pos_b, theta))
                disc_v_parts.append(v_exact[blk["start"]:blk["end"]])
            k_tilde_all = np.concatenate(disc_k_parts, axis=0)  # [n_disc, d]
            v_hat_all = np.concatenate(disc_v_parts, axis=0)    # [n_disc, d]

            # Build exact residual buckets M_t (-) U_t (independent of alpha!)
            res_list: list[dict[str, Any]] = []
            if s_t > S and forest:
                is_sel = np.zeros(t + 1, dtype=bool)
                for bi in sel_idx:
                    blk = blocks[bi]
                    is_sel[blk["start"]:min(blk["end"], t + 1)] = True

                for bkt in forest:
                    b_s, b_e = bkt["start"], bkt["end"]
                    m_res = int(bkt["m"])
                    sum_p = float(bkt["sum_p"])
                    sk = bkt["sum_k"].copy()
                    sv = bkt["sum_v"].copy()
                    sk2 = bkt["sum_k2"].copy()
                    skv = bkt["sum_kv"].copy()
                    for bi in sel_idx:
                        blk = blocks[bi]
                        if blk["end"] <= b_s:
                            continue
                        if blk["start"] >= b_e:
                            break
                        ov_s = max(b_s, blk["start"])
                        ov_e = min(b_e, blk["end"])
                        cnt = ov_e - ov_s
                        m_res -= cnt
                        sum_p -= float(np.sum(np.arange(ov_s, ov_e, dtype=np.float64)))
                        k0_ov = k0_exact[ov_s:ov_e]
                        v_ov = v_exact[ov_s:ov_e]
                        sk -= np.sum(k0_ov, axis=0)
                        sv -= np.sum(v_ov, axis=0)
                        sk2 -= np.sum(k0_ov * k0_ov, axis=0)
                        skv -= np.sum(k0_ov * v_ov, axis=0)
                    if m_res <= 0:
                        continue

                    inv_m = 1.0 / float(m_res)
                    k_bar = sk * inv_m
                    v_bar = sv * inv_m
                    p_bar = sum_p * inv_m
                    rv = sk2 * inv_m - k_bar * k_bar
                    vp = np.maximum(rv, 0.0)
                    cov_diag = skv * inv_m - k_bar * v_bar

                    # Exact residual token indices (for true LSE, v_true, full Cov(v, k0), res v_min/v_max)
                    idx_all = np.arange(b_s, min(b_e, t + 1), dtype=np.int64)
                    idx_res = idx_all[~is_sel[idx_all]]
                    assert len(idx_res) == m_res
                    k0_r = k0_exact[idx_res]  # [m_res, d]
                    v_r = v_exact[idx_res]    # [m_res, d]
                    dk_r = k0_r - k_bar[None, :]
                    dv_r = v_r - v_bar[None, :]
                    # Exact sample covariance Cov(v, k0) = (1/m) * dv^T dk [d, d]
                    cov_full = (dv_r.T @ dk_r) * inv_m
                    v_min_res = np.min(v_r, axis=0)
                    v_max_res = np.max(v_r, axis=0)

                    # Precompute RoPE phase-attenuation factors for bucket span
                    span = float(b_e - 1 - b_s)
                    delta_phase = 0.5 * np.abs(theta) * span  # [np]
                    sinc_d = _sinc_rad(delta_phase)           # [np]
                    sinc_d2 = sinc_d * sinc_d                 # [np]
                    sinc_2d = _sinc_rad(2.0 * delta_phase)    # [np]
                    c2 = 0.5 * (1.0 + sinc_2d)                # E[cos^2 phi]
                    s2 = 0.5 * (1.0 - sinc_2d)                # E[sin^2 phi]

                    res_list.append({
                        "bkt": bkt,
                        "b_s": b_s,
                        "b_e": b_e,
                        "m_res": m_res,
                        "k_bar": k_bar,
                        "v_bar": v_bar,
                        "p_bar": p_bar,
                        "vp": vp,
                        "cov_diag": cov_diag,
                        "cov_full": cov_full,
                        "v_min_res": v_min_res,
                        "v_max_res": v_max_res,
                        "v_min_bkt": bkt["v_min"],
                        "v_max_bkt": bkt["v_max"],
                        "idx_res": idx_res,
                        "v_r": v_r,
                        "sinc_d": sinc_d,
                        "sinc_d2": sinc_d2,
                        "c2": c2,
                        "s2": s2,
                        "span": span,
                    })

            # Base exact logits & discrete logits (scale linearly by alpha!)
            # Exact causal attention at alpha=1.0
            s_full_base = (q_base @ k_post64[: t + 1].T) * inv_sqrt_d  # [gqa, t+1]
            # Discrete logits at compacted position p_t_tilde
            q_rot_disc_base = _apply_rope_batch(q0_base, float(p_t_tilde), theta)
            lg_disc_base = (q_rot_disc_base @ k_tilde_all.T) * inv_sqrt_d  # [gqa, n_disc]
            # Base block UBs (scale linearly with alpha > 0!)
            blk_ub_base = [
                _block_ub_vec(
                    q0_base, t, blocks[bi]["start"], blocks[bi]["end"],
                    blocks[bi]["r_pair_max"], blocks[bi]["k0_min"], blocks[bi]["k0_max"],
                    pair_mask, theta, d,
                )
                for bi in range(b_t)
            ]
            # Wait: check exact C99 slack (constant 1e-12 doesn't scale, so compute per alpha for exact parity!)

            for alpha in ALPHAS:
                # Match C99 float32 cast: q_scaled[i] = (float)((double)q_base[i] * alpha)
                q_sc = (q_base * alpha).astype(np.float32).astype(np.float64)
                q0 = _apply_rope_batch(q_sc, -float(t), theta)
                s_all = (q_sc @ k_post64[: t + 1].T) * inv_sqrt_d  # [gqa, t+1]

                # Exact FP64 attention oracle y_exact [gqa, d]
                m_ex = np.max(s_all, axis=-1, keepdims=True)
                w_ex = np.exp(s_all - m_ex)
                y_exact = (w_ex / np.sum(w_ex, axis=-1, keepdims=True)) @ v_exact[: t + 1]
                ref_norms = np.maximum(np.linalg.norm(y_exact, axis=-1), 1e-12)

                # Block UB check (once per alpha, identical across methods)
                blk_viol_this = 0
                blk_checks_this = b_t * gqa
                for bi in range(b_t):
                    blk = blocks[bi]
                    ub_blk = _block_ub_vec(
                        q0, t, blk["start"], blk["end"],
                        blk["r_pair_max"], blk["k0_min"], blk["k0_max"],
                        pair_mask, theta, d,
                    )
                    ex_max = np.max(s_all[:, blk["start"]:blk["end"]], axis=-1)
                    blk_viol_this += int(np.sum(ub_blk < ex_max))

                # Discrete logits for this alpha
                q_rot_disc = _apply_rope_batch(q0, float(p_t_tilde), theta)
                lg_disc = (q_rot_disc @ k_tilde_all.T) * inv_sqrt_d  # [gqa, n_disc]
                m_disc = np.max(lg_disc, axis=-1, keepdims=True)
                w_disc = np.exp(lg_disc - m_disc)
                z_disc = np.sum(w_disc, axis=-1)          # [gqa]
                lse_disc = m_disc[:, 0] + np.log(z_disc)  # [gqa]
                wv_disc = w_disc @ v_hat_all              # [gqa, d]

                n_res = len(res_list)
                # Per-method accumulators for logits [gqa, n_res] and values [gqa, n_res, d]
                res_lg: dict[str, np.ndarray] = {m: np.empty((gqa, n_res), dtype=np.float64) for m in METHODS}
                res_v: dict[str, np.ndarray] = {m: np.empty((gqa, n_res, d), dtype=np.float64) for m in METHODS}
                # Method audit counters
                m_stats = stats_by_alpha[alpha]
                diag = diag_by_alpha[alpha]

                for ri, rb in enumerate(res_list):
                    bkt = rb["bkt"]
                    m_res = rb["m_res"]
                    ln_m = math.log(float(m_res))
                    rem_cap = ln_m if m_res > 1 else 0.0
                    k_bar = rb["k_bar"]
                    v_bar = rb["v_bar"]
                    vp = rb["vp"]

                    # Exact bucket UB_b (identical to xeno_dkv_bucket_ub)
                    ub_b = _bucket_ub_vec(
                        q0, t, rb["b_s"], rb["b_e"],
                        bkt["r_pair_max"], bkt["k0_min"], bkt["k0_max"],
                        theta, d,
                    )
                    # True max, true LSE, true softmax-weighted v over residual tokens
                    s_res = s_all[:, rb["idx_res"]]  # [gqa, m_res]
                    true_max = np.max(s_res, axis=-1)  # [gqa]
                    w_res = np.exp(s_res - true_max[:, None])
                    z_res = np.sum(w_res, axis=-1)
                    true_lse = true_max + np.log(np.maximum(z_res, 1e-300))
                    true_no_m = true_lse - ln_m
                    v_true = (w_res @ rb["v_r"]) / np.maximum(z_res[:, None], 1e-300)  # [gqa, d]

                    bkt_viol = int(np.sum(ub_b < true_max))

                    # Rotated query at bucket mean position
                    q_rot = _apply_rope_batch(q0, float(t) - rb["p_bar"], theta)  # [gqa, d]
                    mean_logit = (q_rot @ k_bar) * inv_sqrt_d                     # [gqa]
                    q_rot2 = q_rot * q_rot

                    # RoPE-sinc attenuated mean_logit (O(d) coherent phase average)
                    sinc_d = rb["sinc_d"]
                    q_rot_sm = q_rot.copy()
                    q_rot_sm[:, 0::2] *= sinc_d[None, :]
                    q_rot_sm[:, 1::2] *= sinc_d[None, :]
                    mean_logit_sm = (q_rot_sm @ k_bar) * inv_sqrt_d

                    # Candidate variances (all [gqa])
                    delta_raw = (0.5 / float(d)) * (q_rot2 @ vp)

                    sinc_d2 = rb["sinc_d2"]
                    vp_sinc2 = vp.copy()
                    vp_sinc2[0::2] *= sinc_d2
                    vp_sinc2[1::2] *= sinc_d2
                    delta_sinc2 = (0.5 / float(d)) * (q_rot2 @ vp_sinc2)

                    q0r2 = q_rot2[:, 0::2]
                    q0i2 = q_rot2[:, 1::2]
                    c2 = rb["c2"][None, :]
                    s2 = rb["s2"][None, :]
                    eq0_2 = c2 * q0r2 + s2 * q0i2
                    eq1_2 = s2 * q0r2 + c2 * q0i2
                    delta_pavg = (0.5 / float(d)) * np.sum(
                        eq0_2 * vp[0::2][None, :] + eq1_2 * vp[1::2][None, :], axis=-1
                    )

                    # REM-certified gates
                    g_rem = (
                        np.isfinite(delta_raw) & np.isfinite(mean_logit)
                        & (delta_raw <= rem_cap) & (mean_logit + delta_raw <= ub_b)
                    )
                    g_s2 = (
                        np.isfinite(delta_sinc2) & np.isfinite(mean_logit)
                        & (delta_sinc2 <= rem_cap) & (mean_logit + delta_sinc2 <= ub_b)
                    )
                    g_pa = (
                        np.isfinite(delta_pavg) & np.isfinite(mean_logit)
                        & (delta_pavg <= rem_cap) & (mean_logit + delta_pavg <= ub_b)
                    )

                    d_rem = np.where(g_rem, delta_raw, 0.0)
                    d_s2 = np.where(g_s2, delta_sinc2, 0.0)
                    d_pa = np.where(g_pa, delta_pavg, 0.0)

                    # Logit variants (without ln(m))
                    no_m_map = {
                        "off": mean_logit,
                        "rem": mean_logit + d_rem,
                        "s2": mean_logit + d_s2,
                        "pa": mean_logit + d_pa,
                        "sm": mean_logit_sm,
                        "true": true_no_m,
                    }

                    # Value variants (all [gqa, d])
                    v_bar_b = np.broadcast_to(v_bar[None, :], (gqa, d))
                    v_full_raw = v_bar[None, :] + inv_sqrt_d * (q_rot @ rb["cov_full"].T)
                    v_full = np.clip(v_full_raw, rb["v_min_res"][None, :], rb["v_max_res"][None, :])
                    v_full_clipped = int(np.sum((v_full_raw < rb["v_min_res"][None, :]) | (v_full_raw > rb["v_max_res"][None, :])))

                    v_diag_raw = v_bar[None, :] + inv_sqrt_d * (q_rot * rb["cov_diag"][None, :])
                    v_diag_res = np.clip(v_diag_raw, rb["v_min_res"][None, :], rb["v_max_res"][None, :])
                    v_diag_res_clip = int(np.sum((v_diag_raw < rb["v_min_res"][None, :]) | (v_diag_raw > rb["v_max_res"][None, :])))
                    v_diag_bkt = np.clip(v_diag_raw, rb["v_min_bkt"][None, :], rb["v_max_bkt"][None, :])
                    v_diag_bkt_clip = int(np.sum((v_diag_raw < rb["v_min_bkt"][None, :]) | (v_diag_raw > rb["v_max_bkt"][None, :])))

                    # Diagnostic: correlation of v_bar/v_diag/v_full error vs v_true & logit diagnostics
                    if alpha in diag_by_alpha:
                        dg = diag_by_alpha[alpha]
                        dg["n_res_pairs"] += gqa
                        dg["sum_vbar_err2"] += float(np.sum((v_bar_b - v_true) ** 2))
                        dg["sum_vdiag_err2"] += float(np.sum((v_diag_bkt - v_true) ** 2))
                        dg["sum_vfull_err2"] += float(np.sum((v_full - v_true) ** 2))
                        dg["sum_vtrue_norm2"] += float(np.sum(v_true ** 2))
                        dg["sum_abs_lse_err_off"] += float(np.sum(np.abs(mean_logit - true_no_m)))
                        dg["sum_abs_lse_err_rem"] += float(np.sum(np.abs((mean_logit + d_rem) - true_no_m)))
                        dg["sum_abs_lse_err_s2"] += float(np.sum(np.abs((mean_logit + d_s2) - true_no_m)))
                        dg["sum_abs_lse_err_pa"] += float(np.sum(np.abs((mean_logit + d_pa) - true_no_m)))
                        dg["sum_abs_lse_err_sm"] += float(np.sum(np.abs(mean_logit_sm - true_no_m)))
                        dg["sum_signed_lse_err_off"] += float(np.sum(mean_logit - true_no_m))
                        dg["sum_signed_lse_err_rem"] += float(np.sum((mean_logit + d_rem) - true_no_m))
                        dg["sum_signed_lse_err_s2"] += float(np.sum((mean_logit + d_s2) - true_no_m))
                        dg["sum_signed_lse_err_pa"] += float(np.sum((mean_logit + d_pa) - true_no_m))
                        dg["sum_signed_lse_err_sm"] += float(np.sum(mean_logit_sm - true_no_m))
                        # Also compare diag_cov vs full_cov cosine / R^2 of Stein shift vector
                        dv_full = v_full_raw - v_bar[None, :]
                        dv_diag = v_diag_raw - v_bar[None, :]
                        dg["sum_dv_dot"] += float(np.sum(dv_full * dv_diag))
                        dg["sum_dv_full2"] += float(np.sum(dv_full * dv_full))
                        dg["sum_dv_diag2"] += float(np.sum(dv_diag * dv_diag))

                    specs = [
                        ("gate_off",                 "off",  None,   None,        v_bar_b,    0),
                        ("rem_certified",            "rem",  g_rem,  d_rem,       v_bar_b,    0),
                        ("oracle_vbar_true_lse",     "true", None,   None,        v_bar_b,    0),
                        ("oracle_vtrue_gate_off",    "off",  None,   None,        v_true,     0),
                        ("oracle_vtrue_rem_cert",    "rem",  g_rem,  d_rem,       v_true,     0),
                        ("oracle_fullcov_rem_cert",  "rem",  g_rem,  d_rem,       v_full,     v_full_clipped),
                        ("oracle_fullcov_true_lse",  "true", None,   None,        v_full,     v_full_clipped),
                        ("diag_cov_rem_cert",        "rem",  g_rem,  d_rem,       v_diag_res, v_diag_res_clip),
                        ("diag_cov_gate_off",        "off",  None,   None,        v_diag_res, v_diag_res_clip),
                        ("diag_cov_gate_off_bktbox", "off",  None,   None,        v_diag_bkt, v_diag_bkt_clip),
                        ("rope_sinc2_rem_cert",      "s2",   g_s2,   d_s2,        v_bar_b,    0),
                        ("rope_sinc2_diag_cov",      "s2",   g_s2,   d_s2,        v_diag_bkt, v_diag_bkt_clip),
                        ("rope_phaseavg_rem_cert",   "pa",   g_pa,   d_pa,        v_bar_b,    0),
                        ("rope_phaseavg_diag_cov",   "pa",   g_pa,   d_pa,        v_diag_bkt, v_diag_bkt_clip),
                        ("rope_sinc_mean_off",       "sm",   None,   None,        v_bar_b,    0),
                        ("rope_sinc_mean_diag_cov",  "sm",   None,   None,        v_diag_bkt, v_diag_bkt_clip),
                        ("compaction_floor_oracle",  "true", None,   None,        v_true,     0),
                    ]
                    for mname, lkey, g_arr, d_arr, v_arr, c_hits in specs:
                        nm = no_m_map[lkey]
                        lg_m = ln_m + nm
                        res_lg[mname][:, ri] = lg_m
                        res_v[mname][:, ri, :] = v_arr

                        st = m_stats[mname]
                        st["n_res_head_pairs"] += gqa
                        st["bucket_ub_checks"] += gqa
                        st["bucket_ub_viol"] += bkt_viol
                        st["mgf_over_ub"] += int(np.sum(nm > ub_b + 1e-12))
                        st["mgf_over_true_max"] += int(np.sum(nm > true_max + 1e-9))
                        st["mgf_over_true_lse"] += int(np.sum(lg_m > true_lse + 1e-9))
                        if g_arr is not None:
                            ga = int(np.sum(g_arr))
                            st["gates_active"] += ga
                            st["gates_blocked"] += gqa - ga
                            st["false_cert_vs_ub"] += int(np.sum(g_arr & (nm > ub_b + 1e-12)))
                        if d_arr is not None:
                            st["sum_delta_b"] += float(np.sum(d_arr))
                            md = float(np.max(d_arr))
                            if md > st["max_delta_b"]:
                                st["max_delta_b"] = md
                        if mname in (
                            "oracle_fullcov_rem_cert", "oracle_fullcov_true_lse",
                            "diag_cov_rem_cert", "diag_cov_gate_off",
                            "diag_cov_gate_off_bktbox", "rope_sinc2_diag_cov",
                            "rope_phaseavg_diag_cov", "rope_sinc_mean_diag_cov",
                        ):
                            st["v_eff_clip_hits"] += c_hits
                            st["v_eff_coords"] += gqa * d
                        # Residual value error vs v_true
                        st["sum_v_err_l2"] += float(np.sum(np.linalg.norm(v_arr - v_true, axis=-1)))
                        st["sum_v_true_norm"] += float(np.sum(np.linalg.norm(v_true, axis=-1)))

                # Combine discrete + residual attention outputs using exact LSE stabilization
                for mname in METHODS:
                    st = m_stats[mname]
                    st["block_ub_checks"] += blk_checks_this
                    st["block_ub_viol"] += blk_viol_this
                    st["n_head_queries"] += gqa

                    if n_res == 0:
                        y_hat = wv_disc / z_disc[:, None]
                    else:
                        lgr = res_lg[mname]  # [gqa, n_res]
                        m_res_max = np.max(lgr, axis=-1)
                        m_tot = np.maximum(lse_disc, m_res_max)
                        a_disc = np.exp(lse_disc - m_tot)  # [gqa]
                        w_r = np.exp(lgr - m_tot[:, None])  # [gqa, n_res]
                        z_tot = a_disc + np.sum(w_r, axis=-1)
                        num_disc = (a_disc / z_disc)[:, None] * wv_disc
                        num_res = np.einsum("hr,hrd->hd", w_r, res_v[mname])
                        y_hat = (num_disc + num_res) / z_tot[:, None]

                    # Cast to float32 like xeno_dyadic_kv.h output buffer before error calc
                    y_hat32 = y_hat.astype(np.float32).astype(np.float64)
                    for h in range(gqa):
                        if not np.all(np.isfinite(y_hat32[h])):
                            st["nonfinite_count"] += 1
                            st["rl2"].append(math.nan)
                            st["cos"].append(math.nan)
                            continue
                        diff = y_hat32[h] - y_exact[h]
                        ae = float(np.max(np.abs(diff)))
                        if ae > st["max_abs_err"]:
                            st["max_abs_err"] = ae
                        err = float(np.linalg.norm(diff))
                        rn = float(ref_norms[h])
                        an = float(np.linalg.norm(y_hat32[h]))
                        cs = float(np.dot(y_hat32[h], y_exact[h]) / max(rn * an, 1e-24))
                        st["rl2"].append(err / rn)
                        st["cos"].append(cs)


def _new_diag() -> dict[str, float]:
    return {
        "n_res_pairs": 0,
        "sum_vbar_err2": 0.0,
        "sum_vdiag_err2": 0.0,
        "sum_vfull_err2": 0.0,
        "sum_vtrue_norm2": 0.0,
        "sum_abs_lse_err_off": 0.0,
        "sum_abs_lse_err_rem": 0.0,
        "sum_abs_lse_err_s2": 0.0,
        "sum_abs_lse_err_pa": 0.0,
        "sum_abs_lse_err_sm": 0.0,
        "sum_signed_lse_err_off": 0.0,
        "sum_signed_lse_err_rem": 0.0,
        "sum_signed_lse_err_s2": 0.0,
        "sum_signed_lse_err_pa": 0.0,
        "sum_signed_lse_err_sm": 0.0,
        "sum_dv_dot": 0.0,
        "sum_dv_full2": 0.0,
        "sum_dv_diag2": 0.0,
    }


def _finalize_diag(dg: dict[str, float]) -> dict[str, Any]:
    n = max(1.0, float(dg["n_res_pairs"]))
    vt = max(dg["sum_vtrue_norm2"], 1e-12)
    denom_dv = math.sqrt(max(dg["sum_dv_full2"] * dg["sum_dv_diag2"], 1e-24))
    return {
        "n_res_head_pairs": int(dg["n_res_pairs"]),
        "vbar_rel_rmse_vs_vtrue": round(math.sqrt(dg["sum_vbar_err2"] / vt), 6),
        "vdiag_bktbox_rel_rmse_vs_vtrue": round(math.sqrt(dg["sum_vdiag_err2"] / vt), 6),
        "vfull_rel_rmse_vs_vtrue": round(math.sqrt(dg["sum_vfull_err2"] / vt), 6),
        "diag_vs_full_stein_shift_cos": round(dg["sum_dv_dot"] / denom_dv, 6),
        "mean_abs_lse_err_off": round(dg["sum_abs_lse_err_off"] / n, 6),
        "mean_abs_lse_err_rem": round(dg["sum_abs_lse_err_rem"] / n, 6),
        "mean_abs_lse_err_sinc2": round(dg["sum_abs_lse_err_s2"] / n, 6),
        "mean_abs_lse_err_phaseavg": round(dg["sum_abs_lse_err_pa"] / n, 6),
        "mean_abs_lse_err_sinc_mean": round(dg["sum_abs_lse_err_sm"] / n, 6),
        "mean_signed_lse_err_off": round(dg["sum_signed_lse_err_off"] / n, 6),
        "mean_signed_lse_err_rem": round(dg["sum_signed_lse_err_rem"] / n, 6),
        "mean_signed_lse_err_sinc2": round(dg["sum_signed_lse_err_s2"] / n, 6),
        "mean_signed_lse_err_phaseavg": round(dg["sum_signed_lse_err_pa"] / n, 6),
        "mean_signed_lse_err_sinc_mean": round(dg["sum_signed_lse_err_sm"] / n, 6),
    }


def eval_model(dkv: ctypes.CDLL, model, tok, model_id: str) -> dict[str, Any]:
    cfg = model.config
    rope_theta = base_bench.get_rope_theta(cfg)
    attn_idxs = base_bench.get_attn_indices(model)
    n_q = int(cfg.num_attention_heads)
    n_kv = int(cfg.num_key_value_heads)
    gqa = n_q // n_kv
    hd = int(model.model.layers[attn_idxs[0]].self_attn.head_dim)
    scale = 1.0 / math.sqrt(float(hd))
    theta = np.power(rope_theta, -2.0 * np.arange(hd // 2, dtype=np.float64) / float(hd))

    ids = tok(PART_B_TEXT, return_tensors="pt")["input_ids"]
    if ids.shape[1] < TARGET_LEN:
        reps = (TARGET_LEN // int(ids.shape[1])) + 2
        ids = ids.repeat(1, reps)
    ids = ids[:, :TARGET_LEN]
    T = int(ids.shape[1])

    cap = base_bench._capture_full_qkv(model, attn_idxs, ids)

    # Mandatory pre-eviction parity check < 1e-5 vs FP64 SDPA (plus FP32 SDPA check)
    T_pre = min(T, S + W_B * B)
    pre_max_err_fp64 = 0.0
    pre_max_err_fp32 = 0.0
    pre_checks = 0
    for li in attn_idxs:
        d_ly = cap[li]
        for kv in range(n_kv):
            k_sh = d_ly["k_post"][kv, :T_pre]
            v_h = d_ly["v"][kv, :T_pre]
            q_sh = d_ly["q_post"][kv * gqa : (kv + 1) * gqa, :T_pre].transpose(1, 0, 2)
            k_il, k_ptr = base_bench._c_f32(base_bench._split_half_to_interleaved(k_sh))
            v_c, v_ptr = base_bench._c_f32(v_h)
            q_il, q_ptr = base_bench._c_f32(base_bench._split_half_to_interleaved(q_sh))
            out_il = np.empty_like(q_il)
            rc = dkv.dkv_pre_eviction_check(
                k_ptr, v_ptr, q_ptr, T_pre, gqa, hd, S, B, W_B, K_BLK,
                float(rope_theta), out_il.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            if rc != 0:
                raise RuntimeError(f"dkv_pre_eviction_check failed rc={rc}")
            out_sh = out_il.transpose(1, 0, 2)
            qt = torch.from_numpy(d_ly["q_post"][kv * gqa : (kv + 1) * gqa, :T_pre]).unsqueeze(0)
            kt = torch.from_numpy(k_sh[None, None]).expand(1, gqa, T_pre, hd)
            vt = torch.from_numpy(v_h[None, None]).expand(1, gqa, T_pre, hd)
            ref32 = F.scaled_dot_product_attention(qt, kt, vt, is_causal=True, scale=scale)[0].numpy()
            ref64 = F.scaled_dot_product_attention(
                qt.double(), kt.double(), vt.double(), is_causal=True, scale=scale
            )[0].numpy()
            pre_max_err_fp64 = max(pre_max_err_fp64, float(np.max(np.abs(out_sh - ref64))))
            pre_max_err_fp32 = max(pre_max_err_fp32, float(np.max(np.abs(out_sh - ref32))))
            pre_checks += 1
    if pre_max_err_fp64 >= PRE_EVICTION_GATE_TOL or pre_max_err_fp32 >= 1e-4:
        raise RuntimeError(f"PRE-EVICTION PARITY FAILED on {model_id}: fp64={pre_max_err_fp64} fp32={pre_max_err_fp32}")

    q_times = np.linspace(384, T - 1, N_EVAL, dtype=np.uint32)
    n_eval = int(len(q_times))
    q_times_c = (ctypes.c_uint32 * n_eval)(*q_times.tolist())
    n_alpha = len(ALPHAS)
    alphas_c = (ctypes.c_double * n_alpha)(*ALPHAS)
    tau_c = math.sqrt(2.0 * math.log(float(B)))

    # 1) C99 baseline reference pass for gate_off (mode 0) and rem_certified (mode 3)
    c_acc = {
        "gate_off": [base_bench._new_dkv_dict() for _ in range(n_alpha)],
        "rem_certified": [base_bench._new_dkv_dict() for _ in range(n_alpha)],
    }
    c_rl2 = {
        "gate_off": [[] for _ in range(n_alpha)],
        "rem_certified": [[] for _ in range(n_alpha)],
    }
    acc_arr = (base_bench.DkvEvalAccum * n_alpha)()
    per_q_buf = np.empty((n_alpha * n_eval * gqa,), dtype=np.float64)

    # 2) Vectorized NumPy residual-bucket study pass
    stats_by_alpha = {a: {m: _new_method_stats() for m in METHODS} for a in ALPHAS}
    diag_by_alpha = {a: _new_diag() for a in ALPHAS}

    t0 = time.perf_counter()
    for li in attn_idxs:
        d_ly = cap[li]
        for kv in range(n_kv):
            k_il, k_ptr = base_bench._c_f32(base_bench._split_half_to_interleaved(d_ly["k_post"][kv]))
            v_c, v_ptr = base_bench._c_f32(d_ly["v"][kv])
            q_sh = d_ly["q_post"][kv * gqa : (kv + 1) * gqa].transpose(1, 0, 2)
            q_il, q_ptr = base_bench._c_f32(base_bench._split_half_to_interleaved(q_sh))

            for lbl, gmode in (("gate_off", 0), ("rem_certified", 3)):
                rc = dkv.dkv_eval_head(
                    k_ptr, v_ptr, q_ptr, T, gqa, hd, S, B, W_B, K_BLK,
                    float(rope_theta), 0, gmode, 3, 4,
                    q_times_c, n_eval, alphas_c, n_alpha, float(tau_c),
                    acc_arr,
                    per_q_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    0, None, 0, None,
                )
                if rc != 0:
                    raise RuntimeError(f"dkv_eval_head failed rc={rc} ({lbl})")
                for ai in range(n_alpha):
                    base_bench._merge_dkv_accum(c_acc[lbl][ai], acc_arr[ai])
                    sa = ai * n_eval * gqa
                    c_rl2[lbl][ai].extend(per_q_buf[sa : sa + n_eval * gqa].tolist())

            _eval_online_forest_and_blocks(k_il, v_c, q_il, theta, q_times, stats_by_alpha, diag_by_alpha)

    elapsed_s = time.perf_counter() - t0

    # Verify strict C99 <-> Python parity on gate_off and rem_certified across all 4 alphas
    c_parity: dict[str, Any] = {}
    max_mean_diff = 0.0
    max_max_diff = 0.0
    for lbl in ("gate_off", "rem_certified"):
        c_parity[lbl] = {}
        for ai, alpha in enumerate(ALPHAS):
            cf = base_bench._finalize_dkv_dict(lbl, c_acc[lbl][ai], c_rl2[lbl][ai])
            pf = _finalize_stats(stats_by_alpha[alpha][lbl])
            d_mean = abs(cf["mean_rel_l2"] - pf["mean_rel_l2"])
            d_max = abs(cf["max_rel_l2"] - pf["max_rel_l2"])
            d_lse = abs(cf["mgf_over_true_lse"] - pf["mgf_over_true_lse"])
            d_tmax = abs(cf["mgf_over_true_max"] - pf["mgf_over_true_max"])
            d_ub = abs((cf["block_ub_viol"] + cf["bucket_ub_viol"]) - pf["ub_violations"])
            d_ga = abs(cf["gates_active"] - pf["gates_active"])
            max_mean_diff = max(max_mean_diff, d_mean)
            max_max_diff = max(max_max_diff, d_max)
            c_parity[lbl][str(alpha)] = {
                "c_mean_rel_l2": cf["mean_rel_l2"],
                "py_mean_rel_l2": pf["mean_rel_l2"],
                "abs_diff_mean_rel_l2": round(d_mean, 7),
                "abs_diff_max_rel_l2": round(d_max, 7),
                "diff_mgf_over_true_lse": d_lse,
                "diff_mgf_over_true_max": d_tmax,
                "diff_gates_active": d_ga,
                "diff_ub_violations": d_ub,
            }
            if d_mean > 1e-5 or d_max > 1e-4 or d_ub != 0 or d_ga != 0 or d_lse != 0 or d_tmax != 0:
                raise RuntimeError(
                    f"C99 vs Python parity mismatch on {model_id} {lbl} alpha={alpha}: "
                    f"{c_parity[lbl][str(alpha)]}"
                )

    print(
        f"  [{model_id}] done in {elapsed_s:.2f}s | pre_fp64={pre_max_err_fp64:.2e} "
        f"| c99_py_max_mean_diff={max_mean_diff:.2e} max_max_diff={max_max_diff:.2e}",
        flush=True,
    )

    by_alpha: dict[str, Any] = {}
    for alpha in ALPHAS:
        by_alpha[str(alpha)] = {
            "methods": {m: _finalize_stats(stats_by_alpha[alpha][m]) for m in METHODS},
            "diagnostics": _finalize_diag(diag_by_alpha[alpha]),
        }

    return {
        "model_id": model_id,
        "config": {
            "seq_len": T,
            "n_full_attn_layers": len(attn_idxs),
            "n_kv_heads_per_layer": n_kv,
            "total_kv_heads_eval": len(attn_idxs) * n_kv,
            "gqa_ratio": gqa,
            "head_dim": hd,
            "rope_theta": rope_theta,
            "S": S,
            "B": B,
            "W_B": W_B,
            "k_blocks": K_BLK,
            "use_quant": 0,
            "n_eval_timesteps": n_eval,
            "eval_t_range": [int(q_times[0]), int(q_times[-1])],
            "alphas": ALPHAS,
        },
        "pre_eviction_gate": {
            "T_pre": T_pre,
            "checks": pre_checks,
            "tol_fp64": PRE_EVICTION_GATE_TOL,
            "max_abs_err_vs_fp64_sdpa": pre_max_err_fp64,
            "max_abs_err_vs_fp32_sdpa": pre_max_err_fp32,
            "passed": bool(pre_max_err_fp64 < PRE_EVICTION_GATE_TOL and pre_max_err_fp32 < 1e-4),
        },
        "c99_python_parity": {
            "max_abs_diff_mean_rel_l2": max_mean_diff,
            "max_abs_diff_max_rel_l2": max_max_diff,
            "all_counts_exact": True,
            "by_method_alpha": c_parity,
        },
        "by_alpha": by_alpha,
        "elapsed_s": round(elapsed_s, 2),
    }


def _evaluate_go_nogo(models_out: list[dict[str, Any]]) -> dict[str, Any]:
    """Strict promotion rule at alpha=1.0:
    An O(d) method qualifies for GO ONLY IF on BOTH models at alpha=1.0 it has:
      - ub_violations == 0
      - false_cert_vs_ub == 0
      - nonfinite_count == 0
      - mean_rel_l2 < rem_certified.mean_rel_l2 AND mean_rel_l2 < gate_off.mean_rel_l2
    """
    candidates_eval = {}
    qualifying = []
    for mname in CANDIDATE_OD_METHODS:
        per_model = {}
        ok_all = True
        for md in models_out:
            mid = md["model_id"]
            ms = md["by_alpha"]["1.0"]["methods"]
            c = ms[mname]
            r_cert = ms["rem_certified"]
            r_off = ms["gate_off"]
            beats_cert = c["mean_rel_l2"] < r_cert["mean_rel_l2"]
            beats_off = c["mean_rel_l2"] < r_off["mean_rel_l2"]
            sound = (c["ub_violations"] == 0 and c["false_cert_vs_ub"] == 0 and c["nonfinite_count"] == 0)
            passes = bool(sound and beats_cert and beats_off)
            if not passes:
                ok_all = False
            per_model[mid] = {
                "mean_rel_l2": c["mean_rel_l2"],
                "vs_rem_certified_delta": round(c["mean_rel_l2"] - r_cert["mean_rel_l2"], 6),
                "vs_gate_off_delta": round(c["mean_rel_l2"] - r_off["mean_rel_l2"], 6),
                "beats_rem_certified": beats_cert,
                "beats_gate_off": beats_off,
                "ub_violations": c["ub_violations"],
                "false_cert_vs_ub": c["false_cert_vs_ub"],
                "nonfinite_count": c["nonfinite_count"],
                "passes": passes,
            }
        candidates_eval[mname] = {
            "passes_both_models_alpha_1": ok_all,
            "per_model": per_model,
        }
        if ok_all:
            qualifying.append(mname)

    return {
        "decision": "GO" if qualifying else "NO-GO",
        "qualifying_od_methods_alpha_1": qualifying,
        "core_header_modified": False,
        "candidates": candidates_eval,
        "rule": (
            "GO requires an exact-IE O(d) method with ub_violations==0, false_cert_vs_ub==0, "
            "nonfinite_count==0, and strictly lower mean_rel_l2 than BOTH rem_certified and "
            "gate_off on BOTH Qwen/Qwen2.5-0.5B-Instruct and LiquidAI/LFM2-350M at alpha=1.0."
        ),
    }


def main() -> None:
    t0 = time.perf_counter()
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    import transformers as _tf

    gcc_ver = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0].strip()
    td = Path(tempfile.mkdtemp(prefix="xeno_dkv_cov_"))
    models_out = []
    try:
        _, dkv = base_bench.compile_c_libs(td)
        for model_id in MODEL_IDS:
            print(f"\n=== Loading {model_id} (local_files_only=True, FP32 CPU) ===", flush=True)
            tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
            model = AutoModelForCausalLM.from_pretrained(
                model_id, local_files_only=True, dtype=torch.float32
            )
            model.eval()
            models_out.append(eval_model(dkv, model, tok, model_id))
            del model
    finally:
        shutil.rmtree(td, ignore_errors=True)

    verdict = _evaluate_go_nogo(models_out)
    wall_s = round(time.perf_counter() - t0, 2)
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    header_sha = hashlib.sha256((REPO / "core" / "xeno_dyadic_kv.h").read_bytes()).hexdigest()

    payload = {
        "schema": "xeno.dyadic_cov_study.v1",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "script_path": "benchmarks/bench_dyadic_cov_study.py",
        "script_sha256": script_sha,
        "core_header_path": "core/xeno_dyadic_kv.h",
        "core_header_sha256": header_sha,
        "environment": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": _tf.__version__,
            "numpy": np.__version__,
            "gcc": gcc_ver,
            "device": "cpu_fp32",
            "local_files_only": True,
        },
        "seed": SEED,
        "alphas": ALPHAS,
        "methods": METHODS,
        "candidate_od_methods": CANDIDATE_OD_METHODS,
        "wall_s": wall_s,
        "models": models_out,
        "verdict": verdict,
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    payload["payload_sha256"] = digest

    raw = json.dumps(payload, indent=2) + "\n"
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8", newline="\n") as f:
        f.write(raw)
    file_sha = hashlib.sha256(OUT_JSON.read_bytes()).hexdigest()
    cr_count = OUT_JSON.read_bytes().count(b"\r")

    print("\n============================================================")
    print(f"Wrote {OUT_JSON} (CR={cr_count}, bytes={len(raw.encode('utf-8'))})")
    print(f"file_sha256={file_sha}")
    print(f"payload_sha256={digest}")
    print(f"verdict={verdict['decision']} qualifying={verdict['qualifying_od_methods_alpha_1']}")
    print(f"wall_s={wall_s}")
    print("============================================================")

    for md in models_out:
        print(f"\n### {md['model_id']}")
        for alpha in ALPHAS:
            print(f"\n-- alpha={alpha} --")
            dg = md["by_alpha"][str(alpha)]["diagnostics"]
            print(
                f"  diag: vbar_rmse={dg['vbar_rel_rmse_vs_vtrue']:.4f} "
                f"vdiag_rmse={dg['vdiag_bktbox_rel_rmse_vs_vtrue']:.4f} "
                f"vfull_rmse={dg['vfull_rel_rmse_vs_vtrue']:.4f} "
                f"dv_cos={dg['diag_vs_full_stein_shift_cos']:.4f} | "
                f"lse_mae(off/rem/s2/pa/sm)="
                f"{dg['mean_abs_lse_err_off']:.4f}/{dg['mean_abs_lse_err_rem']:.4f}/"
                f"{dg['mean_abs_lse_err_sinc2']:.4f}/{dg['mean_abs_lse_err_phaseavg']:.4f}/"
                f"{dg['mean_abs_lse_err_sinc_mean']:.4f}"
            )
            ms = md["by_alpha"][str(alpha)]["methods"]
            for mname in METHODS:
                r = ms[mname]
                print(
                    f"  {mname:25s} | mean={r['mean_rel_l2']:.6f} p95={r['p95_rel_l2']:.5f} "
                    f"max={r['max_rel_l2']:.5f} cos={r['mean_cos']:.5f} | "
                    f">max={r['mgf_over_true_max']:5d} >lse={r['mgf_over_true_lse']:5d} "
                    f"ub_v={r['ub_violations']} fc={r['false_cert_vs_ub']} "
                    f"clip={r['v_eff_clip_frac']}"
                )


if __name__ == "__main__":
    main()
