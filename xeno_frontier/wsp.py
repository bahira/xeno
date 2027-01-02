"""Clean-room Weight-Space Programming (WSP) & Quantization-Survival Guards.

Provides closed-form null-space-constrained rank-k adapter synthesis,
norm-matched doubly orthogonal placebo controls, analytical + simulated
quantization-survival audits (BF16 / FP8 E4M3 / Q8_0 / Q4_0 / IQ4_XS),
``quantization_config.ignored_layers`` & ``llama-quantize --tensor-type``
pinning generators, and native F32 ``.lora.gguf`` v3 bundle export with
optional RFC 8032 Ed25519 receipts.

Pure NumPy + Python stdlib (zero PyTorch required).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .lora_purify import _validate_ab, load_lora_gguf, save_lora_gguf
from .spec import is_kv_invariant_module, is_moe_routing_invariant_module

__all__ = [
    "QUANT_FORMAT_REL_RMSE",
    "SURVIVAL_SURVIVES",
    "SURVIVAL_MARGINAL",
    "SURVIVAL_ERASED",
    "delta_frobenius_norm",
    "delta_singular_values",
    "fit_wsp_rank_k",
    "generate_orthogonal_placebo",
    "quantization_survival_audit",
    "export_wsp_bundle",
    "main",
]

SURVIVAL_SURVIVES = "SURVIVES"
SURVIVAL_MARGINAL = "MARGINAL"
SURVIVAL_ERASED = "ERASED"

# Empirically calibrated per-entry relative quantization RMSE on Gaussian weights N(0, rms^2).
QUANT_FORMAT_REL_RMSE: dict[str, float] = {
    "bf16": 0.00167,
    "q8_0": 0.00537,
    "fp8_e4m3": 0.02411,
    "iq4_xs": 0.08195,
    "q4_0": 0.08611,
}

# llama.cpp IQ4_NL / IQ4_XS 16-level non-linear quantization codebook.
_IQ4_NL_LUT = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float64,
)

_GGUF_LAYER_RE = re.compile(r"^blk\.(\d+)\.(.+?)(?:\.weight)?$")
_HF_LAYER_RE = re.compile(r"^(?:model\.)?layers\.(\d+)\.(.+?)(?:\.weight)?$")

_GGUF_TO_HF_SUFFIX: dict[str, str] = {
    "attn_output_b": "self_attn.wo_b",
    "attn_output": "self_attn.o_proj",
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_qkv": "self_attn.qkv_proj",
    "ffn_down": "mlp.down_proj",
    "ffn_up": "mlp.up_proj",
    "ffn_gate": "mlp.gate_proj",
    "ffn_down_shexp": "mlp.shared_expert.down_proj",
    "ffn_up_shexp": "mlp.shared_expert.up_proj",
    "ffn_gate_shexp": "mlp.shared_expert.gate_proj",
}

_HF_TO_GGUF_SUFFIX: dict[str, str] = {
    "self_attn.wo_b": "attn_output_b",
    "wo_b": "attn_output_b",
    "self_attn.o_proj": "attn_output",
    "o_proj": "attn_output",
    "self_attn.q_proj": "attn_q",
    "q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "v_proj": "attn_v",
    "self_attn.qkv_proj": "attn_qkv",
    "qkv_proj": "attn_qkv",
    "mlp.shared_expert.down_proj": "ffn_down_shexp",
    "mlp.shared_experts.down_proj": "ffn_down_shexp",
    "shared_expert.down_proj": "ffn_down_shexp",
    "shared_experts.down_proj": "ffn_down_shexp",
    "mlp.shared_expert.up_proj": "ffn_up_shexp",
    "mlp.shared_experts.up_proj": "ffn_up_shexp",
    "shared_expert.up_proj": "ffn_up_shexp",
    "mlp.shared_expert.gate_proj": "ffn_gate_shexp",
    "mlp.shared_experts.gate_proj": "ffn_gate_shexp",
    "shared_expert.gate_proj": "ffn_gate_shexp",
    "mlp.down_proj": "ffn_down",
    "down_proj": "ffn_down",
    "mlp.up_proj": "ffn_up",
    "up_proj": "ffn_up",
    "mlp.gate_proj": "ffn_gate",
    "gate_proj": "ffn_gate",
}


def _as_2d_f64(arr: np.ndarray, *, name: str) -> np.ndarray:
    a64 = np.asarray(arr, dtype=np.float64)
    if a64.ndim == 1:
        a64 = a64[None, :]
    if a64.ndim != 2:
        raise ValueError(f"{name} must be 1D or 2D, got shape {a64.shape}")
    if not np.all(np.isfinite(a64)):
        raise ValueError(f"{name} contains NaN or Inf values")
    return a64


def _orthonormal_basis_svd(mat_cols: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    """Return an FP64 orthonormal basis spanning the columns of ``mat_cols`` via QR + tiny SVD."""
    arr = np.asarray(mat_cols, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2:
        raise ValueError(f"expected 1D or 2D array for basis computation, got shape {arr.shape}")
    d, m = arr.shape
    if m == 0 or d == 0:
        return np.zeros((d, 0), dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("basis matrix contains NaN or Inf values")

    q0, r0 = np.linalg.qr(arr, mode="reduced")
    u_r, s_r, _ = np.linalg.svd(r0, full_matrices=False)
    if s_r.size == 0 or float(s_r[0]) == 0.0:
        return np.zeros((d, 0), dtype=np.float64)
    keep = s_r > (float(tol) * float(s_r[0]))
    if not np.any(keep):
        return np.zeros((d, 0), dtype=np.float64)
    return np.ascontiguousarray(q0 @ u_r[:, keep], dtype=np.float64)


def _validate_finite_ab(lora_a: np.ndarray, lora_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a64, b64 = _validate_ab(lora_a, lora_b)
    if not np.all(np.isfinite(a64)) or not np.all(np.isfinite(b64)):
        raise ValueError("LoRA factors contain NaN or Inf values")
    return a64, b64


def delta_frobenius_norm(lora_a: np.ndarray, lora_b: np.ndarray) -> float:
    """Compute exact ``||B @ A||_F = sqrt(tr((B^T B)(A A^T)))`` in ``O(r^2 (d_in + d_out))``."""
    a64, b64 = _validate_finite_ab(lora_a, lora_b)
    gram_b = b64.T @ b64  # [r, r]
    gram_a = a64 @ a64.T  # [r, r]
    tr_val = float(np.sum(gram_b * gram_a))
    return math.sqrt(max(tr_val, 0.0))


def delta_singular_values(lora_a: np.ndarray, lora_b: np.ndarray) -> np.ndarray:
    """Compute exact singular values of ``B @ A`` via economy QR-SVD in ``O(r^2 (d_in + d_out))``."""
    a64, b64 = _validate_finite_ab(lora_a, lora_b)
    _, r_b = np.linalg.qr(b64, mode="reduced")
    _, r_a = np.linalg.qr(a64.T, mode="reduced")
    return np.linalg.svd(r_b @ r_a.T, compute_uv=False)


def _effective_rank_from_svals(s_vals: np.ndarray) -> tuple[float, int]:
    pos = np.asarray(s_vals, dtype=np.float64)
    pos = pos[pos > 0.0]
    if pos.size == 0:
        return 0.0, 0
    s_max = float(np.max(pos))
    num_rank = int(np.sum(pos > 1e-12 * s_max))
    probs = pos / float(np.sum(pos))
    entropy = -float(np.sum(probs * np.log(np.maximum(probs, 1e-300))))
    return float(math.exp(entropy)), num_rank


def fit_wsp_rank_k(
    target_inputs: np.ndarray,
    target_directions: np.ndarray,
    protected_inputs: np.ndarray | None = None,
    *,
    rank: int = 2,
    alpha: float = 1.5,
    ridge: float = 1e-4,
    output_norm: float | None = None,
    protected_outputs: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Synthesize a closed-form null-space-constrained rank-k WSP adapter ``(A, B)``.

    Given row-major target hidden states ``target_inputs [N, d_in]`` and desired
    output shifts ``target_directions [N, d_out]``, solves the ridge-regularized
    least-squares problem

        min ||DeltaW X_proj^T - (alpha * Y_proj)^T||_F^2 + ridge * ||DeltaW||_F^2

    subject to exact input null-space protection ``A @ U_protect == 0`` (and optional
    output-side shielding ``Q_prot_out^T @ B == 0``), followed by exact rank-``rank``
    SVD truncation without ever materializing a dense ``d_out x d_in`` matrix.

    Returns ``(A_f32 [rank, d_in], B_f32 [d_out, rank], diagnostics)`` with FP64-verified
    leak, cosine recovery, Frobenius norm, and effective rank metrics.
    """
    if not isinstance(rank, (int, np.integer)) or int(rank) < 1:
        raise ValueError(f"rank must be an integer >= 1, got {rank!r}")
    rank_i = int(rank)
    if not math.isfinite(float(alpha)):
        raise ValueError(f"alpha must be finite, got {alpha!r}")
    if not math.isfinite(float(ridge)) or float(ridge) < 0.0:
        raise ValueError(f"ridge must be finite and >= 0.0, got {ridge!r}")
    if output_norm is not None:
        if not math.isfinite(float(output_norm)) or float(output_norm) <= 0.0:
            raise ValueError(f"output_norm must be finite and > 0.0, got {output_norm!r}")

    x_raw = _as_2d_f64(target_inputs, name="target_inputs")
    y_raw = _as_2d_f64(target_directions, name="target_directions")
    n_tgt, d_in = x_raw.shape
    n_dir, d_out = y_raw.shape
    if n_tgt == 0 or d_in == 0 or d_out == 0:
        raise ValueError("target_inputs and target_directions must be non-empty")
    if n_tgt != n_dir:
        raise ValueError(
            f"target sample count mismatch: target_inputs has {n_tgt}, target_directions has {n_dir}"
        )
    if rank_i > min(d_in, d_out):
        raise ValueError(
            f"rank {rank_i} exceeds min(d_in={d_in}, d_out={d_out})"
        )

    x_orig_norm = float(np.linalg.norm(x_raw, ord="fro"))
    y_orig_norm = float(np.linalg.norm(y_raw, ord="fro"))
    if x_orig_norm == 0.0:
        raise ValueError("target_inputs is degenerate (zero Frobenius norm)")
    if y_orig_norm == 0.0:
        raise ValueError("target_directions is degenerate (zero Frobenius norm)")

    # 1. Input-side null-space constraint via FP64 economy QR + tiny SVD
    p_in_raw: np.ndarray | None = None
    if protected_inputs is not None:
        p_in = _as_2d_f64(protected_inputs, name="protected_inputs")
        if p_in.shape[1] != d_in:
            raise ValueError(
                f"protected_inputs feature dim {p_in.shape[1]} must match target_inputs dim {d_in}"
            )
        if p_in.shape[0] > 0:
            p_in_raw = p_in
            q_in = _orthonormal_basis_svd(p_in.T)
        else:
            q_in = np.zeros((d_in, 0), dtype=np.float64)
    else:
        q_in = np.zeros((d_in, 0), dtype=np.float64)

    if q_in.shape[1] >= d_in:
        raise ValueError(
            f"protected_inputs spans full input dimension ({q_in.shape[1]} >= {d_in}); "
            "no orthogonal complement remains"
        )

    x_proj = x_raw.copy()
    if q_in.shape[1] > 0:
        # Two-pass re-orthogonalization prevents catastrophic cancellation on high overlap
        x_proj = x_proj - (x_proj @ q_in) @ q_in.T
        x_proj = x_proj - (x_proj @ q_in) @ q_in.T

    x_proj_norm = float(np.linalg.norm(x_proj, ord="fro"))
    if x_proj_norm <= 1e-12 * max(x_orig_norm, 1.0):
        raise ValueError(
            "target_inputs collapses completely into protected_inputs subspace "
            f"(orthogonal residual norm {x_proj_norm:.3e} vs input norm {x_orig_norm:.3e})"
        )
    target_orth_frac = x_proj_norm / x_orig_norm

    # 2. Optional output-side shielding via FP64 economy QR + tiny SVD
    p_out_raw: np.ndarray | None = None
    if protected_outputs is not None:
        p_out = _as_2d_f64(protected_outputs, name="protected_outputs")
        if p_out.shape[1] != d_out:
            raise ValueError(
                f"protected_outputs feature dim {p_out.shape[1]} must match target_directions dim {d_out}"
            )
        if p_out.shape[0] > 0:
            p_out_raw = p_out
            q_out = _orthonormal_basis_svd(p_out.T)
        else:
            q_out = np.zeros((d_out, 0), dtype=np.float64)
    else:
        q_out = np.zeros((d_out, 0), dtype=np.float64)

    if q_out.shape[1] >= d_out:
        raise ValueError(
            f"protected_outputs spans full output dimension ({q_out.shape[1]} >= {d_out}); "
            "no orthogonal complement remains"
        )

    y_proj = y_raw.copy()
    if q_out.shape[1] > 0:
        y_proj = y_proj - (y_proj @ q_out) @ q_out.T
        y_proj = y_proj - (y_proj @ q_out) @ q_out.T

    y_proj_norm = float(np.linalg.norm(y_proj, ord="fro"))
    if y_proj_norm <= 1e-12 * max(y_orig_norm, 1.0):
        raise ValueError(
            "target_directions collapses completely into protected_outputs subspace "
            f"(orthogonal residual norm {y_proj_norm:.3e} vs target norm {y_orig_norm:.3e})"
        )

    # 3. Closed-form factorized ridge least squares + exact rank-k SVD (zero dense d_out x d_in)
    alpha_f = float(alpha)
    ridge_f = float(ridge)
    t_mat = alpha_f * y_proj  # [N, d_out]

    u_x, s_x, vt_x = np.linalg.svd(x_proj, full_matrices=False)
    if s_x.size == 0 or float(s_x[0]) == 0.0:
        raise ValueError("projected target_inputs has zero singular values")

    if ridge_f > 0.0:
        filt = s_x / (s_x * s_x + ridge_f)
    else:
        s_tol = 1e-12 * float(s_x[0])
        filt = np.where(s_x > s_tol, 1.0 / np.maximum(s_x, s_tol), 0.0)

    # DeltaW_ridge = L @ vt_x where vt_x has orthonormal rows [p, d_in]
    l_mat = (t_mat.T @ u_x) * filt[None, :]  # [d_out, p]
    u_l, s_l, vt_l = np.linalg.svd(l_mat, full_matrices=False)

    k_eff = min(rank_i, int(s_l.size))
    s_kept = s_l[:k_eff].copy()

    # Balanced rank-k factors in FP64 (zero-padded if k_eff < rank_i)
    a64 = np.zeros((rank_i, d_in), dtype=np.float64)
    b64 = np.zeros((d_out, rank_i), dtype=np.float64)
    if k_eff > 0 and float(np.max(s_kept)) > 0.0:
        if output_norm is not None:
            cur_frob = float(np.linalg.norm(s_kept))
            if cur_frob == 0.0:
                raise ValueError("cannot rescale zero-norm WSP delta to output_norm")
            s_kept = s_kept * (float(output_norm) / cur_frob)
        sqrt_s = np.sqrt(np.maximum(s_kept, 0.0))
        b64[:, :k_eff] = u_l[:, :k_eff] * sqrt_s[None, :]
        a64[:k_eff, :] = (vt_l[:k_eff, :] @ vt_x) * sqrt_s[:, None]
    elif output_norm is not None:
        raise ValueError("cannot rescale zero-norm WSP delta to output_norm")

    # Final two-pass FP64 null-space re-projection to eliminate numerical SVD drift
    if q_in.shape[1] > 0:
        a64 = a64 - (a64 @ q_in) @ q_in.T
        a64 = a64 - (a64 @ q_in) @ q_in.T
    if q_out.shape[1] > 0:
        b64 = b64 - q_out @ (q_out.T @ b64)
        b64 = b64 - q_out @ (q_out.T @ b64)

    # Re-match exact output_norm if requested and re-projection shifted norm slightly
    if output_norm is not None:
        post_frob = delta_frobenius_norm(a64, b64)
        if post_frob == 0.0:
            raise ValueError("WSP delta vanished after null-space re-projection")
        scale_fix = math.sqrt(float(output_norm) / post_frob)
        a64 *= scale_fix
        b64 *= scale_fix

    # 4. FP64 verification metrics
    s_final = delta_singular_values(a64, b64)
    frob_fp64 = delta_frobenius_norm(a64, b64)
    eff_rank, num_rank = _effective_rank_from_svals(s_final)

    if q_in.shape[1] > 0 and p_in_raw is not None:
        aq_in = a64 @ q_in
        ap_in = a64 @ p_in_raw.T
        input_leak_frob = max(
            float(np.linalg.norm(aq_in, ord="fro")),
            float(np.linalg.norm(ap_in, ord="fro")),
        )
        input_leak_max = max(
            float(np.max(np.abs(b64 @ aq_in))),
            float(np.max(np.abs(b64 @ ap_in))),
        )
    else:
        input_leak_frob = 0.0
        input_leak_max = 0.0

    if q_out.shape[1] > 0 and p_out_raw is not None:
        qb_out = q_out.T @ b64
        pb_out = p_out_raw @ b64
        output_leak_frob = max(
            float(np.linalg.norm(qb_out, ord="fro")),
            float(np.linalg.norm(pb_out, ord="fro")),
        )
        output_leak_max = max(
            float(np.max(np.abs(qb_out))),
            float(np.max(np.abs(pb_out))),
        )
    else:
        output_leak_frob = 0.0
        output_leak_max = 0.0

    # Target recovery on ORIGINAL target_inputs (proves B @ A @ X^T matches desired shift)
    y_hat = (b64 @ (a64 @ x_raw.T)).T  # [N, d_out]
    t_norm = float(np.linalg.norm(t_mat, ord="fro"))
    yh_norm = float(np.linalg.norm(y_hat, ord="fro"))
    if t_norm > 0.0 and yh_norm > 0.0:
        target_cosine = float(np.sum(y_hat * t_mat) / (yh_norm * t_norm))
        target_rel_err = float(np.linalg.norm(y_hat - t_mat, ord="fro") / t_norm)
    else:
        target_cosine = 0.0
        target_rel_err = 0.0 if t_norm == 0.0 else 1.0

    a_f32 = np.ascontiguousarray(a64, dtype=np.float32)
    b_f32 = np.ascontiguousarray(b64, dtype=np.float32)
    a32_64 = a_f32.astype(np.float64)
    b32_64 = b_f32.astype(np.float64)
    frob_fp32 = delta_frobenius_norm(a32_64, b32_64)

    if q_in.shape[1] > 0 and p_in_raw is not None:
        input_leak_frob_fp32 = float(np.linalg.norm(a32_64 @ q_in, ord="fro"))
        input_leak_max_fp32 = float(np.max(np.abs(b32_64 @ (a32_64 @ q_in))))
    else:
        input_leak_frob_fp32 = 0.0
        input_leak_max_fp32 = 0.0

    if q_out.shape[1] > 0:
        output_leak_max_fp32 = float(np.max(np.abs(q_out.T @ b32_64)))
    else:
        output_leak_max_fp32 = 0.0

    diagnostics: dict[str, Any] = {
        "d_in": int(d_in),
        "d_out": int(d_out),
        "rank": int(rank_i),
        "effective_rank": float(eff_rank),
        "numerical_rank": int(num_rank),
        "singular_values": [float(v) for v in s_final],
        "delta_frob": float(frob_fp64),
        "delta_frob_fp32": float(frob_fp32),
        "input_leak_frob": float(input_leak_frob),
        "input_leak_max": float(input_leak_max),
        "input_leak_frob_fp32": float(input_leak_frob_fp32),
        "input_leak_max_fp32": float(input_leak_max_fp32),
        "output_leak_frob": float(output_leak_frob),
        "output_leak_max": float(output_leak_max),
        "output_leak_max_fp32": float(output_leak_max_fp32),
        "target_cosine": float(target_cosine),
        "target_relative_error": float(target_rel_err),
        "target_orthogonal_fraction": float(target_orth_frac),
        "n_targets": int(n_tgt),
        "n_protected_inputs": int(p_in_raw.shape[0]) if p_in_raw is not None else 0,
        "protected_input_rank": int(q_in.shape[1]),
        "n_protected_outputs": int(p_out_raw.shape[0]) if p_out_raw is not None else 0,
        "protected_output_rank": int(q_out.shape[1]),
        "alpha": float(alpha_f),
        "ridge": float(ridge_f),
    }
    return a_f32, b_f32, diagnostics


def _sample_orthonormal_complement(
    dim: int,
    k: int,
    forbidden_basis: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample ``k`` orthonormal columns in ``R^dim`` strictly orthogonal to ``forbidden_basis``."""
    k_forb = forbidden_basis.shape[1]
    if dim - k_forb < k:
        raise ValueError(
            f"insufficient orthogonal complement dimension: dim={dim}, "
            f"forbidden_rank={k_forb}, required_rank={k}"
        )
    collected: list[np.ndarray] = []
    q_all = forbidden_basis.copy()
    attempts = 0
    while len(collected) < k:
        attempts += 1
        if attempts > 32:
            raise RuntimeError("failed to sample full-rank orthogonal complement")
        need = k - len(collected)
        cand = rng.standard_normal((dim, need))
        if q_all.shape[1] > 0:
            cand = cand - q_all @ (q_all.T @ cand)
            cand = cand - q_all @ (q_all.T @ cand)
        q_new = _orthonormal_basis_svd(cand, tol=1e-10)
        if q_new.shape[1] == 0:
            continue
        if q_all.shape[1] > 0:
            q_new = q_new - q_all @ (q_all.T @ q_new)
            q_new = _orthonormal_basis_svd(q_new, tol=1e-10)
        take = min(need, q_new.shape[1])
        for j in range(take):
            col = q_new[:, j]
            collected.append(col)
        if take > 0:
            q_all = np.concatenate([q_all, q_new[:, :take]], axis=1)

    u_mat = np.stack(collected[:k], axis=1)
    if forbidden_basis.shape[1] > 0:
        u_mat = u_mat - forbidden_basis @ (forbidden_basis.T @ u_mat)
        u_mat = u_mat - forbidden_basis @ (forbidden_basis.T @ u_mat)
    q_out, _ = np.linalg.qr(u_mat, mode="reduced")
    if forbidden_basis.shape[1] > 0:
        q_out = q_out - forbidden_basis @ (forbidden_basis.T @ q_out)
        q_out, _ = np.linalg.qr(q_out, mode="reduced")
    return np.ascontiguousarray(q_out[:, :k], dtype=np.float64)


def generate_orthogonal_placebo(
    adapter: Mapping[str, tuple[np.ndarray, np.ndarray]],
    *,
    seed: int = 0,
    protected_inputs: Mapping[str, np.ndarray] | None = None,
    dtype: Any = np.float64,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, Any]]:
    """Construct a norm-matched doubly orthogonal placebo control adapter.

    For every layer ``(A [r, d_in], B [d_out, r])`` in ``adapter``, produces
    ``(A_p, B_p)`` with identical singular-value spectrum and Frobenius norm
    (``| ||B_p A_p||_F - ||B A||_F | / ||B A||_F < 1e-11``), orthogonal in both
    column space (``B_p^T B == 0``) and row space (``A_p A^T == 0``), and
    orthogonal to ``protected_inputs[mod]`` if provided.
    """
    if not adapter:
        raise ValueError("adapter must be non-empty")

    rng = np.random.default_rng(int(seed))
    placebo: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    per_module: dict[str, dict[str, Any]] = {}

    max_rel_norm_diff = 0.0
    max_col_inner = 0.0
    max_row_inner = 0.0
    max_frob_inner = 0.0
    max_prot_leak = 0.0

    for mod in sorted(adapter.keys()):
        a_raw, b_raw = adapter[mod]
        a64, b64 = _validate_finite_ab(a_raw, b_raw)
        r, d_in = a64.shape
        d_out = b64.shape[0]

        s_vals = delta_singular_values(a64, b64)
        f_orig = delta_frobenius_norm(a64, b64)

        q_forb_out = _orthonormal_basis_svd(b64)
        in_forb_parts: list[np.ndarray] = [a64.T]
        p_in_raw: np.ndarray | None = None
        if protected_inputs is not None and mod in protected_inputs:
            p_in = _as_2d_f64(protected_inputs[mod], name=f"protected_inputs[{mod!r}]")
            if p_in.shape[1] != d_in:
                raise ValueError(
                    f"protected_inputs[{mod!r}] dim {p_in.shape[1]} != A d_in {d_in}"
                )
            if p_in.shape[0] > 0:
                p_in_raw = p_in
                in_forb_parts.append(p_in.T)
        q_forb_in = _orthonormal_basis_svd(np.concatenate(in_forb_parts, axis=1))

        u_p = _sample_orthonormal_complement(d_out, r, q_forb_out, rng)
        v_p = _sample_orthonormal_complement(d_in, r, q_forb_in, rng)

        s_padded = np.zeros((r,), dtype=np.float64)
        s_padded[: min(r, s_vals.size)] = np.maximum(s_vals[: min(r, s_vals.size)], 0.0)
        sqrt_s = np.sqrt(s_padded)

        b_p64 = u_p * sqrt_s[None, :]
        a_p64 = sqrt_s[:, None] * v_p.T

        # Two-pass cleanup against forbidden subspaces
        if q_forb_out.shape[1] > 0:
            b_p64 = b_p64 - q_forb_out @ (q_forb_out.T @ b_p64)
            b_p64 = b_p64 - q_forb_out @ (q_forb_out.T @ b_p64)
        if q_forb_in.shape[1] > 0:
            a_p64 = a_p64 - (a_p64 @ q_forb_in) @ q_forb_in.T
            a_p64 = a_p64 - (a_p64 @ q_forb_in) @ q_forb_in.T

        f_p = delta_frobenius_norm(a_p64, b_p64)
        if f_orig > 0.0 and f_p > 0.0:
            fix = math.sqrt(f_orig / f_p)
            a_p64 *= fix
            b_p64 *= fix
            f_p = delta_frobenius_norm(a_p64, b_p64)

        rel_norm_diff = abs(f_p - f_orig) / max(f_orig, 1e-30) if f_orig > 0.0 else abs(f_p)
        col_inner = float(np.max(np.abs(b_p64.T @ b64)))
        row_inner = float(np.max(np.abs(a_p64 @ a64.T)))
        frob_inner = float(abs(np.trace((b_p64.T @ b64) @ (a64 @ a_p64.T))))
        prot_leak = (
            float(np.linalg.norm(a_p64 @ p_in_raw.T, ord="fro"))
            if p_in_raw is not None
            else 0.0
        )

        # Also report FP32 cast fidelity for downstream GGUF export visibility
        f_p32 = delta_frobenius_norm(a_p64.astype(np.float32), b_p64.astype(np.float32))
        fp32_rel_norm_diff = (
            abs(f_p32 - f_orig) / max(f_orig, 1e-30) if f_orig > 0.0 else abs(f_p32)
        )

        max_rel_norm_diff = max(max_rel_norm_diff, rel_norm_diff)
        max_col_inner = max(max_col_inner, col_inner)
        max_row_inner = max(max_row_inner, row_inner)
        max_frob_inner = max(max_frob_inner, frob_inner)
        max_prot_leak = max(max_prot_leak, prot_leak)

        placebo[mod] = (
            np.ascontiguousarray(a_p64, dtype=dtype),
            np.ascontiguousarray(b_p64, dtype=dtype),
        )
        per_module[mod] = {
            "orig_frob": float(f_orig),
            "placebo_frob": float(f_p),
            "rel_norm_diff": float(rel_norm_diff),
            "fp32_cast_rel_norm_diff": float(fp32_rel_norm_diff),
            "col_inner_max": float(col_inner),
            "row_inner_max": float(row_inner),
            "frobenius_inner": float(frob_inner),
            "protected_leak_frob": float(prot_leak),
        }

    stats: dict[str, Any] = {
        "seed": int(seed),
        "modules_generated": len(placebo),
        "max_rel_norm_diff": float(max_rel_norm_diff),
        "max_col_inner": float(max_col_inner),
        "max_row_inner": float(max_row_inner),
        "max_frobenius_inner": float(max_frob_inner),
        "max_protected_leak_frob": float(max_prot_leak),
        "per_module": per_module,
    }
    return placebo, stats


def _quantize_bf16(x: np.ndarray) -> np.ndarray:
    """IEEE-754 BF16 round-to-nearest-even simulation."""
    f32 = np.asarray(x, dtype=np.float32)
    u32 = f32.view(np.uint32)
    # Handle NaN preservation trivially (inputs are validated finite)
    bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    q = (u32 + bias) & np.uint32(0xFFFF0000)
    return q.view(np.float32).astype(np.float64)


def _quantize_fp8_e4m3(x: np.ndarray, block: int = 32) -> np.ndarray:
    """Block-32 scaled FP8 E4M3FN simulation (max normal 448.0, 3 mantissa bits)."""
    arr = np.asarray(x, dtype=np.float64)
    shape = arr.shape
    flat = arr.reshape(-1, block)
    amax = np.max(np.abs(flat), axis=1, keepdims=True)
    scale = np.where(amax > 0.0, amax / 448.0, 1.0)
    y = flat / scale
    ay = np.abs(y)
    sign = np.sign(y)
    out = np.zeros_like(ay)
    nz = ay > 0.0
    sub = nz & (ay < 2.0**-6)
    if np.any(sub):
        out[sub] = np.round(ay[sub] * (2.0**9)) * (2.0**-9)
    norm = nz & ~sub
    if np.any(norm):
        e = np.floor(np.log2(np.where(norm, ay, 1.0)))
        e = np.clip(e, -6.0, 8.0)
        step = np.exp2(e - 3.0)
        q = np.minimum(np.round(ay / step) * step, 448.0)
        out[norm] = q[norm]
    return (sign * out * scale).reshape(shape)


def _quantize_q8_0(x: np.ndarray, block: int = 32) -> np.ndarray:
    """Block-32 symmetric Q8_0 simulation (int8 in [-127, 127])."""
    arr = np.asarray(x, dtype=np.float64)
    shape = arr.shape
    flat = arr.reshape(-1, block)
    amax = np.max(np.abs(flat), axis=1, keepdims=True)
    scale = np.where(amax > 0.0, amax / 127.0, 1.0)
    q = np.clip(np.round(flat / scale), -127.0, 127.0)
    return (q * scale).reshape(shape)


def _quantize_q4_0(x: np.ndarray, block: int = 32) -> np.ndarray:
    """Block-32 llama.cpp-faithful Q4_0 simulation (signed max / -8.0, 4-bit [-8, 7])."""
    arr = np.asarray(x, dtype=np.float64)
    shape = arr.shape
    flat = arr.reshape(-1, block)
    idx_max = np.argmax(np.abs(flat), axis=1)
    signed_max = flat[np.arange(flat.shape[0]), idx_max][:, None]
    d = signed_max / -8.0
    inv_d = np.where(d != 0.0, 1.0 / d, 0.0)
    q = np.clip(np.trunc(flat * inv_d + 8.5), 0.0, 15.0)
    return ((q - 8.0) * d).reshape(shape)


def _quantize_iq4_xs(x: np.ndarray, block: int = 32) -> np.ndarray:
    """Block-32 IQ4_XS proxy using llama.cpp 16-level kvalues_iq4nl codebook + LS scale."""
    arr = np.asarray(x, dtype=np.float64)
    shape = arr.shape
    flat = arr.reshape(-1, block)
    amax = np.max(np.abs(flat), axis=1, keepdims=True)
    d = np.where(amax > 0.0, amax / 120.0, 1.0)
    qvals = np.zeros_like(flat)
    for _ in range(2):
        scaled = flat / np.where(d != 0.0, d, 1.0)
        idx = np.argmin(np.abs(scaled[:, :, None] - _IQ4_NL_LUT[None, None, :]), axis=2)
        qvals = _IQ4_NL_LUT[idx]
        denom = np.sum(qvals * qvals, axis=1, keepdims=True)
        d = np.where(denom > 0.0, np.sum(flat * qvals, axis=1, keepdims=True) / denom, d)
    return (qvals * d).reshape(shape)


_QUANTIZERS = {
    "bf16": _quantize_bf16,
    "fp8_e4m3": _quantize_fp8_e4m3,
    "q8_0": _quantize_q8_0,
    "q4_0": _quantize_q4_0,
    "iq4_xs": _quantize_iq4_xs,
}


def _classify_survival(snr: float) -> str:
    if snr >= 1.0:
        return SURVIVAL_SURVIVES
    if snr >= 0.25:
        return SURVIVAL_MARGINAL
    return SURVIVAL_ERASED


def _parse_module_pin_names(mod: str) -> dict[str, Any]:
    """Map a GGUF or HF module name to canonical HF ``ignored_layers`` & ``llama-quantize`` forms."""
    m_gguf = _GGUF_LAYER_RE.match(mod)
    if m_gguf:
        layer_idx = int(m_gguf.group(1))
        gguf_suffix = m_gguf.group(2)
        hf_suffix = _GGUF_TO_HF_SUFFIX.get(gguf_suffix, gguf_suffix)
        return {
            "layer_index": layer_idx,
            "hf_short": f"layers.{layer_idx}.{hf_suffix}",
            "hf_full": f"model.layers.{layer_idx}.{hf_suffix}",
            "gguf_tensor_type": f"blk.{layer_idx}.{gguf_suffix}=bf16",
        }
    m_hf = _HF_LAYER_RE.match(mod)
    if m_hf:
        layer_idx = int(m_hf.group(1))
        hf_suffix = m_hf.group(2)
        gguf_suffix = _HF_TO_GGUF_SUFFIX.get(hf_suffix, hf_suffix.replace(".", "_"))
        return {
            "layer_index": layer_idx,
            "hf_short": f"layers.{layer_idx}.{hf_suffix}",
            "hf_full": f"model.layers.{layer_idx}.{hf_suffix}",
            "gguf_tensor_type": f"blk.{layer_idx}.{gguf_suffix}=bf16",
        }
    clean = mod[:-7] if mod.endswith(".weight") else mod
    gguf_suffix = _HF_TO_GGUF_SUFFIX.get(clean, clean.replace(".", "_"))
    return {
        "layer_index": None,
        "hf_short": clean,
        "hf_full": clean,
        "gguf_tensor_type": f"{gguf_suffix}=bf16",
    }


def _simulate_quant_roundtrip(
    s_vals: np.ndarray,
    rel_frob: float,
    base_rms: float,
    sim_dims: tuple[int, int],
    formats: Sequence[str],
    rng: np.random.Generator,
) -> dict[str, dict[str, float]]:
    """Simulate merging a rank-r edit with matching spectrum & rel_frob into dense W and quantizing."""
    s_out, s_in = int(sim_dims[0]), int(sim_dims[1])
    if s_out < 1 or s_in < 32 or (s_out * s_in) % 32 != 0:
        raise ValueError(
            f"simulate_dense_dims must have total elements divisible by 32 and width >= 32, got {sim_dims}"
        )

    w_base = rng.standard_normal((s_out, s_in)) * float(base_rms)
    w_frob = float(np.linalg.norm(w_base, ord="fro"))

    pos_s = np.asarray(s_vals, dtype=np.float64)
    pos_s = pos_s[pos_s > 0.0]
    r_sim = min(max(int(pos_s.size), 1), min(s_out, s_in))
    u_sim, _ = np.linalg.qr(rng.standard_normal((s_out, r_sim)), mode="reduced")
    v_sim, _ = np.linalg.qr(rng.standard_normal((s_in, r_sim)), mode="reduced")

    if pos_s.size > 0:
        spec = pos_s[:r_sim].copy()
        spec = spec / float(np.linalg.norm(spec))
    else:
        spec = np.ones((r_sim,), dtype=np.float64) / math.sqrt(float(r_sim))

    target_dw_frob = float(rel_frob) * w_frob
    dw = (u_sim * (spec * target_dw_frob)[None, :]) @ v_sim.T
    dw_frob = float(np.linalg.norm(dw, ord="fro"))

    out: dict[str, dict[str, float]] = {}
    for fmt in formats:
        qfn = _QUANTIZERS[fmt]
        qw = qfn(w_base)
        qwd = qfn(w_base + dw)
        rec = qwd - qw
        q_err = qw - w_base

        rec_norm = float(np.linalg.norm(rec, ord="fro"))
        q_err_norm = float(np.linalg.norm(q_err, ord="fro"))
        if dw_frob > 0.0 and rec_norm > 0.0:
            delta_cos = float(np.sum(rec * dw) / (rec_norm * dw_frob))
        else:
            delta_cos = 0.0

        # Measure directional cosine along the active right singular directions v_sim
        act_cos_vals: list[float] = []
        tot_cos_vals: list[float] = []
        tot_delta = qwd - w_base
        for j in range(r_sim):
            vj = v_sim[:, j]
            dy_true = dw @ vj
            nt = float(np.linalg.norm(dy_true))
            if nt == 0.0:
                continue
            dy_rec = rec @ vj
            nr = float(np.linalg.norm(dy_rec))
            act_cos_vals.append(float(np.dot(dy_rec, dy_true) / (nr * nt)) if nr > 0.0 else 0.0)
            dy_tot = tot_delta @ vj
            ntot = float(np.linalg.norm(dy_tot))
            tot_cos_vals.append(float(np.dot(dy_tot, dy_true) / (ntot * nt)) if ntot > 0.0 else 0.0)

        out[fmt] = {
            "delta_cosine": float(delta_cos),
            "action_cosine": float(sum(act_cos_vals) / len(act_cos_vals)) if act_cos_vals else 0.0,
            "merged_output_cosine": float(sum(tot_cos_vals) / len(tot_cos_vals)) if tot_cos_vals else 0.0,
            "empirical_snr": float(dw_frob / max(q_err_norm, 1e-30)),
            "norm_retention": float(rec_norm / max(dw_frob, 1e-30)) if dw_frob > 0.0 else 0.0,
        }
    return out


def quantization_survival_audit(
    adapter: Mapping[str, tuple[np.ndarray, np.ndarray]],
    base_weight_rms: float | Mapping[str, float] = 0.02,
    *,
    formats: Sequence[str] = ("bf16", "fp8_e4m3", "q8_0", "q4_0", "iq4_xs"),
    simulate_dense_dims: tuple[int, int] | None = (256, 256),
    seed: int = 42,
    lora_scale: float = 1.0,
) -> dict[str, Any]:
    """Audit whether low-rank WSP edits survive post-merge weight quantization.

    Computes exact ``O(r^2 (d_in + d_out))`` Gram Frobenius norms, analytical
    quantization noise floor ``sigma_q`` & SNR per format, real simulated dense
    quantization roundtrip cosine retention, and ready-to-use
    ``quantization_config.ignored_layers`` & ``llama-quantize --tensor-type``
    BF16 pinning flags plus external F32 ``.lora.gguf`` recommendation.
    """
    if not adapter:
        raise ValueError("adapter must be non-empty")
    if not formats:
        raise ValueError("formats must be non-empty")
    fmt_list = [str(f).lower() for f in formats]
    unknown_fmts = [f for f in fmt_list if f not in QUANT_FORMAT_REL_RMSE]
    if unknown_fmts:
        raise ValueError(
            f"unsupported quantization formats {unknown_fmts}; "
            f"supported: {sorted(QUANT_FORMAT_REL_RMSE)}"
        )
    if not math.isfinite(float(lora_scale)) or float(lora_scale) <= 0.0:
        raise ValueError(f"lora_scale must be finite and > 0.0, got {lora_scale!r}")

    rng = np.random.default_rng(int(seed))
    per_layer: dict[str, dict[str, Any]] = {}
    ignored_layers: list[str] = []
    ignored_seen: set[str] = set()
    llama_tensor_types: list[str] = []
    llama_seen: set[str] = set()

    format_snrs: dict[str, list[float]] = {f: [] for f in fmt_list}
    format_dcos: dict[str, list[float]] = {f: [] for f in fmt_list}
    format_acos: dict[str, list[float]] = {f: [] for f in fmt_list}
    format_verdicts: dict[str, list[str]] = {f: [] for f in fmt_list}

    all_delta_frobs: list[float] = []
    all_rel_frobs: list[float] = []
    kv_all = True
    moe_all = True
    any_pin_required = False

    def _sort_key(mod_name: str) -> tuple[int, str]:
        p = _parse_module_pin_names(mod_name)
        idx = p["layer_index"]
        return (idx if idx is not None else 10**9, mod_name)

    for mod in sorted(adapter.keys(), key=_sort_key):
        a_raw, b_raw = adapter[mod]
        a64, b64 = _validate_finite_ab(a_raw, b_raw)
        r, d_in = a64.shape
        d_out = b64.shape[0]

        if isinstance(base_weight_rms, Mapping):
            rms = float(base_weight_rms.get(mod, 0.02))
        else:
            rms = float(base_weight_rms)
        if not math.isfinite(rms) or rms <= 0.0:
            raise ValueError(f"base_weight_rms for {mod!r} must be finite and > 0.0, got {rms!r}")

        scale_f = float(lora_scale)
        s_vals = delta_singular_values(a64, b64) * scale_f
        delta_frob = delta_frobenius_norm(a64, b64) * scale_f
        eff_rank, num_rank = _effective_rank_from_svals(s_vals)
        base_frob = rms * math.sqrt(float(d_out) * float(d_in))
        rel_frob = delta_frob / base_frob

        kv_ok = is_kv_invariant_module(mod)
        moe_ok = is_moe_routing_invariant_module(mod)
        kv_all = kv_all and kv_ok
        moe_all = moe_all and moe_ok

        sim_res = (
            _simulate_quant_roundtrip(s_vals, rel_frob, rms, simulate_dense_dims, fmt_list, rng)
            if simulate_dense_dims is not None
            else {}
        )

        fmt_reports: dict[str, dict[str, Any]] = {}
        layer_needs_pin = False
        for fmt in fmt_list:
            sigma_q = QUANT_FORMAT_REL_RMSE[fmt] * base_frob
            snr = delta_frob / max(sigma_q, 1e-30)
            verdict = _classify_survival(snr)
            req_pin = verdict != SURVIVAL_SURVIVES
            if req_pin:
                layer_needs_pin = True
            entry: dict[str, Any] = {
                "rel_rmse_model": QUANT_FORMAT_REL_RMSE[fmt],
                "sigma_q": float(sigma_q),
                "snr": float(snr),
                "verdict": verdict,
                "require_bf16_pin": bool(req_pin),
            }
            if fmt in sim_res:
                entry.update(sim_res[fmt])
                format_dcos[fmt].append(sim_res[fmt]["delta_cosine"])
                format_acos[fmt].append(sim_res[fmt]["action_cosine"])
            fmt_reports[fmt] = entry
            format_snrs[fmt].append(snr)
            format_verdicts[fmt].append(verdict)

        any_pin_required = any_pin_required or layer_needs_pin
        pin_info = _parse_module_pin_names(mod)
        for ign in (pin_info["hf_short"], pin_info["hf_full"]):
            if ign not in ignored_seen:
                ignored_seen.add(ign)
                ignored_layers.append(ign)
        tt = pin_info["gguf_tensor_type"]
        if tt not in llama_seen:
            llama_seen.add(tt)
            llama_tensor_types.append(tt)

        all_delta_frobs.append(delta_frob)
        all_rel_frobs.append(rel_frob)

        per_layer[mod] = {
            "d_in": int(d_in),
            "d_out": int(d_out),
            "rank": int(r),
            "effective_rank": float(eff_rank),
            "numerical_rank": int(num_rank),
            "singular_values": [float(v) for v in s_vals],
            "delta_frob": float(delta_frob),
            "delta_rms": float(delta_frob / math.sqrt(float(d_out) * float(d_in))),
            "base_weight_rms": float(rms),
            "base_weight_frob": float(base_frob),
            "relative_frob": float(rel_frob),
            "kv_invariant": bool(kv_ok),
            "moe_invariant": bool(moe_ok),
            "require_bf16_pin": bool(layer_needs_pin),
            "pin_names": pin_info,
            "formats": fmt_reports,
        }

    severity_rank = {SURVIVAL_SURVIVES: 0, SURVIVAL_MARGINAL: 1, SURVIVAL_ERASED: 2}
    inv_severity = {0: SURVIVAL_SURVIVES, 1: SURVIVAL_MARGINAL, 2: SURVIVAL_ERASED}

    format_summary: dict[str, dict[str, Any]] = {}
    for fmt in fmt_list:
        snrs = format_snrs[fmt]
        verdicts = format_verdicts[fmt]
        worst = inv_severity[max(severity_rank[v] for v in verdicts)]
        s_entry: dict[str, Any] = {
            "min_snr": float(min(snrs)),
            "mean_snr": float(sum(snrs) / len(snrs)),
            "max_snr": float(max(snrs)),
            "worst_verdict": worst,
            "layers_surviving": sum(1 for v in verdicts if v == SURVIVAL_SURVIVES),
            "layers_marginal": sum(1 for v in verdicts if v == SURVIVAL_MARGINAL),
            "layers_erased": sum(1 for v in verdicts if v == SURVIVAL_ERASED),
        }
        if format_dcos[fmt]:
            s_entry["mean_delta_cosine"] = float(sum(format_dcos[fmt]) / len(format_dcos[fmt]))
            s_entry["mean_action_cosine"] = float(sum(format_acos[fmt]) / len(format_acos[fmt]))
        format_summary[fmt] = s_entry

    llama_cli_args: list[str] = []
    for tt in llama_tensor_types:
        llama_cli_args.extend(["--tensor-type", tt])

    recommendation: dict[str, Any] = {
        "prefer_external_f32_lora_gguf": True,
        "require_bf16_pin_if_merged": bool(any_pin_required),
        "reason": (
            "Apply the WSP adapter as an external F32 .lora.gguf overlay post-dequantization "
            "(zero requantization loss on 4-bit/FP8 base weights). If merging weights before "
            "quantization, pin the edited layers to BF16 using quantization_config.ignored_layers "
            "or llama-quantize --tensor-type flags."
        ),
    }

    return {
        "summary": {
            "num_layers": len(per_layer),
            "lora_scale": float(lora_scale),
            "mean_delta_frob": float(sum(all_delta_frobs) / len(all_delta_frobs)),
            "mean_relative_frob": float(sum(all_rel_frobs) / len(all_rel_frobs)),
            "min_relative_frob": float(min(all_rel_frobs)),
            "max_relative_frob": float(max(all_rel_frobs)),
            "kv_invariant_all": bool(kv_all),
            "moe_invariant_all": bool(moe_all),
            "formats": format_summary,
        },
        "quantization_config": {
            "ignored_layers": ignored_layers,
        },
        "llama_quantize_tensor_types": llama_tensor_types,
        "llama_quantize_cli_args": llama_cli_args,
        "llama_quantize_cli_str": " ".join(llama_cli_args),
        "recommendation": recommendation,
        "per_layer": per_layer,
    }


def _write_json(path: Path, payload: Mapping[str, Any]) -> dict[str, Any]:
    raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    path.write_bytes(raw)
    return {
        "path": str(path),
        "size_bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def export_wsp_bundle(
    adapter: Mapping[str, tuple[np.ndarray, np.ndarray]],
    out_dir: str | Path,
    *,
    architecture: str = "deepseek2",
    lora_alpha: float = 2.0,
    kv_invariant: bool = True,
    moe_invariant: bool = True,
    sign_key_env: str | None = None,
    base_weight_rms: float | Mapping[str, float] = 0.02,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Export a complete WSP bundle: F32 ``.lora.gguf`` v3, configs, survival audit, optional Ed25519 receipt."""
    if not adapter:
        raise ValueError("adapter must be non-empty")
    if not math.isfinite(float(lora_alpha)) or float(lora_alpha) <= 0.0:
        raise ValueError(f"lora_alpha must be finite and > 0.0, got {lora_alpha!r}")

    ranks: dict[str, int] = {}
    for mod, (a_raw, b_raw) in sorted(adapter.items()):
        a64, _ = _validate_finite_ab(a_raw, b_raw)
        if kv_invariant and not is_kv_invariant_module(mod):
            raise ValueError(f"kv_invariant violation in export_wsp_bundle: {mod!r}")
        if moe_invariant and not is_moe_routing_invariant_module(mod):
            raise ValueError(f"moe_invariant violation in export_wsp_bundle: {mod!r}")
        ranks[mod] = int(a64.shape[0])

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    gguf_path = out_path / "wsp_adapter.lora.gguf"
    gguf_info = save_lora_gguf(
        gguf_path,
        adapter,
        architecture=str(architecture),
        lora_alpha=float(lora_alpha),
        kv_invariant=bool(kv_invariant),
    )

    unique_ranks = sorted(set(ranks.values()))
    primary_rank = unique_ranks[0] if len(unique_ranks) == 1 else max(unique_ranks)
    lora_scale = float(lora_alpha) / float(primary_rank) if len(unique_ranks) == 1 else 1.0
    audit = quantization_survival_audit(
        adapter,
        base_weight_rms=base_weight_rms,
        lora_scale=lora_scale,
    )

    adapter_cfg: dict[str, Any] = {
        "peft_type": "LORA",
        "method": "wsp_closed_form",
        "architecture": str(architecture),
        "r": int(primary_rank),
        "rank_per_module": ranks,
        "lora_alpha": float(lora_alpha),
        "lora_dropout": 0.0,
        "kv_invariant": bool(kv_invariant),
        "moe_invariant": bool(moe_invariant),
        "target_modules": sorted(adapter.keys()),
        "gguf_file": gguf_path.name,
        "gguf_sha256": gguf_info["sha256"],
        "gguf_size_bytes": gguf_info["size_bytes"],
    }
    if metadata:
        adapter_cfg["metadata"] = dict(metadata)

    cfg_info = _write_json(out_path / "adapter_config.json", adapter_cfg)
    ign_payload = {
        "quantization_config": audit["quantization_config"],
        "llama_quantize_tensor_types": audit["llama_quantize_tensor_types"],
        "llama_quantize_cli_args": audit["llama_quantize_cli_args"],
        "llama_quantize_cli_str": audit["llama_quantize_cli_str"],
        "recommendation": audit["recommendation"],
    }
    ign_info = _write_json(out_path / "ignored_layers.json", ign_payload)
    surv_info = _write_json(out_path / "wsp_quant_survival.json", audit)

    result: dict[str, Any] = {
        "out_dir": str(out_path),
        "gguf": gguf_info,
        "adapter_config": cfg_info,
        "ignored_layers": ign_info,
        "quant_survival": surv_info,
        "audit_summary": audit["summary"],
        "receipt": None,
        "receipt_artifact": None,
    }

    if sign_key_env:
        priv_b64 = os.environ.get(sign_key_env)
        if not priv_b64:
            raise ValueError(f"signing key env var {sign_key_env!r} is empty or unset")
        from .receipts import sign_receipt

        manifest = {
            "artifact_type": "xeno_frontier_wsp_bundle",
            "architecture": str(architecture),
            "lora_alpha": float(lora_alpha),
            "kv_invariant": bool(kv_invariant),
            "moe_invariant": bool(moe_invariant),
            "files": {
                gguf_path.name: {"sha256": gguf_info["sha256"], "size_bytes": gguf_info["size_bytes"]},
                "adapter_config.json": {"sha256": cfg_info["sha256"], "size_bytes": cfg_info["size_bytes"]},
                "ignored_layers.json": {"sha256": ign_info["sha256"], "size_bytes": ign_info["size_bytes"]},
                "wsp_quant_survival.json": {"sha256": surv_info["sha256"], "size_bytes": surv_info["size_bytes"]},
            },
            "audit_summary": audit["summary"],
        }
        envelope = sign_receipt(manifest, private_key_b64=priv_b64)
        rec_info = _write_json(out_path / "wsp_receipt.json", envelope)
        result["receipt"] = envelope
        result["receipt_artifact"] = rec_info

    return result


def _run_demo_experiment(*, seed: int = 42, base_rms: float = 0.02) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, Any]]:
    """Run a deterministic clean-room WSP synthesis + placebo + survival demo."""
    rng = np.random.default_rng(int(seed))
    d_in, d_out, rank = 256, 256, 2
    target_rel_frob = 0.0025  # 0.25% micro-norm WSP edit
    target_frob = target_rel_frob * base_rms * math.sqrt(float(d_in * d_out))

    prot_in = rng.standard_normal((12, d_in))
    prot_out = rng.standard_normal((4, d_out))
    # Mix 80% protected state component into target inputs to stress null-space projection
    tgt_in = 0.8 * (rng.standard_normal((6, 12)) @ prot_in) + 0.2 * rng.standard_normal((6, d_in))
    tgt_dir = rng.standard_normal((6, d_out))

    t0 = time.perf_counter()
    a_f32, b_f32, diag = fit_wsp_rank_k(
        tgt_in,
        tgt_dir,
        protected_inputs=prot_in,
        rank=rank,
        alpha=1.5,
        ridge=1e-4,
        output_norm=target_frob,
        protected_outputs=prot_out,
    )
    fit_ms = (time.perf_counter() - t0) * 1000.0

    mod = "blk.20.attn_output_b.weight"
    adapter = {mod: (a_f32, b_f32)}
    _, placebo_stats = generate_orthogonal_placebo(
        adapter,
        seed=int(seed) + 1,
        protected_inputs={mod: prot_in},
    )
    audit = quantization_survival_audit(
        adapter,
        base_weight_rms=base_rms,
        simulate_dense_dims=(256, 256),
        seed=int(seed),
    )
    report = {
        "mode": "demo_experiment",
        "fit_ms": round(fit_ms, 3),
        "fit_diagnostics": diag,
        "placebo_stats": placebo_stats,
        "quant_audit": audit,
    }
    return adapter, report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m xeno_frontier.wsp",
        description="Weight-Space Programming (WSP) synthesis, placebo control, and quantization-survival audit.",
    )
    parser.add_argument(
        "--inspect-gguf",
        default="",
        help="Path to an existing F32/F16/BF16 .lora.gguf adapter to inspect",
    )
    parser.add_argument(
        "--quant-audit",
        action="store_true",
        help="Run analytical + simulated quantization-survival audit across BF16/FP8/Q8_0/Q4_0/IQ4_XS",
    )
    parser.add_argument(
        "--emit-ignored-layers",
        action="store_true",
        help="Emit quantization_config.ignored_layers and llama-quantize --tensor-type BF16 flags",
    )
    parser.add_argument(
        "--demo-experiment",
        action="store_true",
        help="Run self-contained clean-room WSP null-space + placebo + micro-norm quantization survival demo",
    )
    parser.add_argument(
        "--base-rms",
        type=float,
        default=0.02,
        help="Assumed base weight per-entry RMS for quantization noise floor (default: 0.02)",
    )
    parser.add_argument(
        "--out-dir",
        default="",
        help="Optional directory to export full WSP bundle (GGUF v3 + configs + survival audit)",
    )
    parser.add_argument(
        "--sign-key-env",
        default="",
        help="Optional env var holding base64 32-byte Ed25519 private key to sign exported bundle",
    )
    parser.add_argument("--seed", type=int, default=42, help="PRNG seed for simulation/demo (default: 42)")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")

    args = parser.parse_args(argv)
    if not args.inspect_gguf and not args.demo_experiment:
        parser.error("specify --inspect-gguf <path> and/or --demo-experiment")

    output: dict[str, Any] = {}
    adapter: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    arch = "deepseek2"
    lora_alpha = 2.0

    if args.inspect_gguf:
        adapter, info = load_lora_gguf(args.inspect_gguf)
        arch = str(info.get("architecture", "deepseek2"))
        lora_alpha = float(info.get("lora_alpha", 1.0))
        layers_info: dict[str, Any] = {}
        ranks_seen: set[int] = set()
        for mod, (a_m, b_m) in sorted(adapter.items()):
            r, d_in = a_m.shape
            d_out = b_m.shape[0]
            ranks_seen.add(int(r))
            s_vals = delta_singular_values(a_m, b_m)
            eff_r, num_r = _effective_rank_from_svals(s_vals)
            layers_info[mod] = {
                "d_in": int(d_in),
                "d_out": int(d_out),
                "rank": int(r),
                "effective_rank": float(eff_r),
                "numerical_rank": int(num_r),
                "delta_frob": float(delta_frobenius_norm(a_m, b_m)),
                "singular_values": [float(v) for v in s_vals],
                "kv_invariant": is_kv_invariant_module(mod),
                "moe_invariant": is_moe_routing_invariant_module(mod),
            }
        output["gguf_inspection"] = {
            "path": str(args.inspect_gguf),
            "gguf_version": info["gguf_version"],
            "architecture": arch,
            "lora_alpha": lora_alpha,
            "num_modules": len(adapter),
            "modules": layers_info,
        }
        lora_scale = (
            lora_alpha / float(next(iter(ranks_seen))) if len(ranks_seen) == 1 else 1.0
        )
        if args.quant_audit or args.emit_ignored_layers:
            audit = quantization_survival_audit(
                adapter,
                base_weight_rms=float(args.base_rms),
                seed=int(args.seed),
                lora_scale=lora_scale,
            )
            if args.quant_audit:
                output["quant_audit"] = audit
            if args.emit_ignored_layers:
                output["ignored_layers"] = {
                    "quantization_config": audit["quantization_config"],
                    "llama_quantize_tensor_types": audit["llama_quantize_tensor_types"],
                    "llama_quantize_cli_args": audit["llama_quantize_cli_args"],
                    "llama_quantize_cli_str": audit["llama_quantize_cli_str"],
                    "recommendation": audit["recommendation"],
                }

    if args.demo_experiment:
        demo_adapter, demo_report = _run_demo_experiment(
            seed=int(args.seed), base_rms=float(args.base_rms)
        )
        output["demo_experiment"] = demo_report
        if not adapter:
            adapter = demo_adapter
        if args.emit_ignored_layers and "ignored_layers" not in output:
            da = demo_report["quant_audit"]
            output["ignored_layers"] = {
                "quantization_config": da["quantization_config"],
                "llama_quantize_tensor_types": da["llama_quantize_tensor_types"],
                "llama_quantize_cli_args": da["llama_quantize_cli_args"],
                "llama_quantize_cli_str": da["llama_quantize_cli_str"],
                "recommendation": da["recommendation"],
            }

    if args.out_dir and adapter:
        output["bundle_export"] = export_wsp_bundle(
            adapter,
            args.out_dir,
            architecture=arch,
            lora_alpha=lora_alpha,
            kv_invariant=all(is_kv_invariant_module(m) for m in adapter),
            moe_invariant=all(is_moe_routing_invariant_module(m) for m in adapter),
            sign_key_env=(args.sign_key_env or None),
            base_weight_rms=float(args.base_rms),
        )

    if args.json:
        print(json.dumps(output, indent=2, sort_keys=True))
    else:
        if "gguf_inspection" in output:
            gi = output["gguf_inspection"]
            print(
                f"WSP GGUF Inspect: {gi['path']} "
                f"(v{gi['gguf_version']}, arch={gi['architecture']}, "
                f"alpha={gi['lora_alpha']}, modules={gi['num_modules']})"
            )
        if "quant_audit" in output:
            qa = output["quant_audit"]["summary"]
            print(
                f"Quant Audit ({qa['num_layers']} layers, mean_rel_frob={qa['mean_relative_frob']:.4%}):"
            )
            for fmt, fs in qa["formats"].items():
                dcos = fs.get("mean_delta_cosine", float("nan"))
                acos = fs.get("mean_action_cosine", float("nan"))
                print(
                    f"  {fmt:10s}: verdict={fs['worst_verdict']:8s} "
                    f"min_snr={fs['min_snr']:.3f} delta_cos={dcos:.4f} action_cos={acos:.4f}"
                )
        if "ignored_layers" in output:
            ig = output["ignored_layers"]
            print("ignored_layers:", json.dumps(ig["quantization_config"]["ignored_layers"]))
            print("llama-quantize:", ig["llama_quantize_cli_str"])
        if "demo_experiment" in output:
            de = output["demo_experiment"]
            fd = de["fit_diagnostics"]
            ps = de["placebo_stats"]
            print(
                f"WSP Demo ({de['fit_ms']:.2f} ms): target_cos={fd['target_cosine']:.6f}, "
                f"in_leak={fd['input_leak_frob']:.2e}, out_leak={fd['output_leak_max']:.2e}, "
                f"placebo_rel_diff={ps['max_rel_norm_diff']:.2e}"
            )
            for fmt, fs in de["quant_audit"]["summary"]["formats"].items():
                print(
                    f"  {fmt:10s}: verdict={fs['worst_verdict']:8s} "
                    f"snr={fs['mean_snr']:.3f} delta_cos={fs.get('mean_delta_cosine', 0.0):.4f} "
                    f"action_cos={fs.get('mean_action_cosine', 0.0):.4f}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
