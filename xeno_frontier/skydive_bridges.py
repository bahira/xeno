"""Skydive Duo modality bridges & closed-form Procrustes warm-start (MIT).

Implements:
- ``AudioLatentBridge(in_mels=80, hidden_size=896, n_tokens=16)``: Conv1D stem +
  LayerNorm + GELU projection + learnable residual gate ``alpha`` initialized
  to ``0.0`` (guaranteed 0.000% text perplexity drift at init).
- ``VisionLatentBridge(in_dim=768, hidden_size=896)``: LayerNorm + linear
  projection + gated residual (``alpha=0.0`` init).
- ``fit_procrustes_warm_start(src_anchors, dst_anchors)``: closed-form SVD
  orthogonal Procrustes + PCA dim matching returning ``(W, scale, stats)``
  with zero training epochs.
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn


class AudioLatentBridge(nn.Module):
    """Zero-drift gated audio-to-LM latent bridge (Conv1D stem + LN + GELU).

    Accepts mel spectrograms of shape ``[B, in_mels, T]`` (or ``[B, T, in_mels]``
    when the trailing dim matches ``in_mels`` and ``T != in_mels``) and emits
    ``n_tokens`` hidden vectors ``[B, n_tokens, hidden_size]`` scaled by a
    learnable scalar gate ``alpha`` initialized to exactly ``0.0``.
    """

    def __init__(
        self,
        in_mels: int = 80,
        hidden_size: int = 896,
        n_tokens: int = 16,
    ) -> None:
        super().__init__()
        if in_mels < 1 or hidden_size < 1 or n_tokens < 1:
            raise ValueError("in_mels, hidden_size, and n_tokens must be >= 1")
        self.in_mels = int(in_mels)
        self.hidden_size = int(hidden_size)
        self.n_tokens = int(n_tokens)

        mid = min(hidden_size, max(in_mels * 2, 128))
        self.conv_stem = nn.Sequential(
            nn.Conv1d(in_mels, mid, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(mid, mid, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.pool = nn.AdaptiveAvgPool1d(n_tokens)
        self.norm = nn.LayerNorm(mid)
        self.proj = nn.Sequential(
            nn.Linear(mid, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )
        # Learnable gate initialized to exact 0.0 -> 0.000% text drift at init.
        self.alpha = nn.Parameter(torch.zeros(1))

    def encode_ungated(self, audio_mels: torch.Tensor) -> torch.Tensor:
        if audio_mels.ndim != 3:
            raise ValueError(f"Expected 3-D audio_mels, got shape {tuple(audio_mels.shape)}")
        x = audio_mels
        if x.shape[1] != self.in_mels and x.shape[2] == self.in_mels:
            x = x.transpose(1, 2)
        if x.shape[1] != self.in_mels:
            raise ValueError(
                f"Expected channel dim {self.in_mels}, got shape {tuple(audio_mels.shape)}"
            )
        h = self.conv_stem(x)
        h = self.pool(h).transpose(1, 2)  # [B, n_tokens, mid]
        h = self.norm(h)
        return self.proj(h)  # [B, n_tokens, hidden_size]

    def forward(
        self,
        audio_mels: torch.Tensor | None = None,
        text_hidden: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if audio_mels is None:
            if text_hidden is None:
                raise ValueError("Provide at least one of audio_mels or text_hidden")
            return text_hidden

        delta = self.alpha * self.encode_ungated(audio_mels)
        if text_hidden is None:
            return delta
        if text_hidden.ndim != 3 or text_hidden.shape[-1] != self.hidden_size:
            raise ValueError(
                f"Expected text_hidden [B, S, {self.hidden_size}], got {tuple(text_hidden.shape)}"
            )
        if text_hidden.shape[1] == self.n_tokens:
            return text_hidden + delta
        out = text_hidden.clone()
        k = min(text_hidden.shape[1], self.n_tokens)
        out[:, :k, :] = out[:, :k, :] + delta[:, :k, :]
        return out


class VisionLatentBridge(nn.Module):
    """Zero-drift gated vision-to-LM latent bridge (LN + Linear + alpha=0 gate).

    Accepts ``[B, P, in_dim]`` patch tokens or ``[B, in_dim]`` pooled embeddings.
    """

    def __init__(self, in_dim: int = 768, hidden_size: int = 896) -> None:
        super().__init__()
        if in_dim < 1 or hidden_size < 1:
            raise ValueError("in_dim and hidden_size must be >= 1")
        self.in_dim = int(in_dim)
        self.hidden_size = int(hidden_size)
        self.norm = nn.LayerNorm(in_dim)
        self.proj = nn.Linear(in_dim, hidden_size)
        # Learnable gate initialized to exact 0.0 -> 0.000% text drift at init.
        self.alpha = nn.Parameter(torch.zeros(1))

    def encode_ungated(self, vision_feats: torch.Tensor) -> torch.Tensor:
        if vision_feats.shape[-1] != self.in_dim:
            raise ValueError(
                f"Expected last dim {self.in_dim}, got shape {tuple(vision_feats.shape)}"
            )
        return self.proj(self.norm(vision_feats))

    def forward(
        self,
        vision_feats: torch.Tensor | None = None,
        text_hidden: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if vision_feats is None:
            if text_hidden is None:
                raise ValueError("Provide at least one of vision_feats or text_hidden")
            return text_hidden

        delta = self.alpha * self.encode_ungated(vision_feats)
        if text_hidden is None:
            return delta
        if text_hidden.ndim != 3 or text_hidden.shape[-1] != self.hidden_size:
            raise ValueError(
                f"Expected text_hidden [B, S, {self.hidden_size}], got {tuple(text_hidden.shape)}"
            )
        if delta.ndim == 2:
            return text_hidden + delta.unsqueeze(1)
        out = text_hidden.clone()
        k = min(text_hidden.shape[1], delta.shape[1])
        out[:, :k, :] = out[:, :k, :] + delta[:, :k, :]
        return out


class VideoLatentBridge(nn.Module):
    """Zero-drift gated video-to-LM latent bridge (temporal Conv1D + LN + GELU).

    Accepts frame/patch embeddings of shape ``[B, T, in_dim]`` and applies a
    depth-local temporal Conv1D mixer before projecting to ``hidden_size``,
    scaled by a learnable gate ``alpha`` initialized to exact ``0.0``
    (guaranteed ``0.000%`` text perplexity drift at init).
    """

    def __init__(
        self,
        in_dim: int = 768,
        hidden_size: int = 1024,
        temporal_kernel: int = 3,
    ) -> None:
        super().__init__()
        if in_dim < 1 or hidden_size < 1 or temporal_kernel < 1:
            raise ValueError("in_dim, hidden_size, and temporal_kernel must be >= 1")
        self.in_dim = int(in_dim)
        self.hidden_size = int(hidden_size)
        self.temporal_kernel = int(temporal_kernel)
        pad = temporal_kernel // 2
        self.temporal_conv = nn.Conv1d(
            in_dim, in_dim, kernel_size=temporal_kernel, padding=pad, groups=1
        )
        self.act = nn.GELU()
        self.norm = nn.LayerNorm(in_dim)
        self.proj = nn.Linear(in_dim, hidden_size)
        # Learnable gate initialized to exact 0.0 -> 0.000% text drift at init.
        self.alpha = nn.Parameter(torch.zeros(1))

    def encode_ungated(self, video_feats: torch.Tensor) -> torch.Tensor:
        if video_feats.ndim != 3 or video_feats.shape[-1] != self.in_dim:
            raise ValueError(
                f"Expected video_feats [B, T, {self.in_dim}], got {tuple(video_feats.shape)}"
            )
        t_len = video_feats.shape[1]
        h = self.temporal_conv(video_feats.transpose(1, 2))[:, :, :t_len].transpose(1, 2)
        h = self.norm(video_feats + self.act(h))
        return self.proj(h)

    def forward(
        self,
        video_feats: torch.Tensor | None = None,
        text_hidden: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if video_feats is None:
            if text_hidden is None:
                raise ValueError("Provide at least one of video_feats or text_hidden")
            return text_hidden

        delta = self.alpha * self.encode_ungated(video_feats)
        if text_hidden is None:
            return delta
        if text_hidden.ndim != 3 or text_hidden.shape[-1] != self.hidden_size:
            raise ValueError(
                f"Expected text_hidden [B, S, {self.hidden_size}], got {tuple(text_hidden.shape)}"
            )
        out = text_hidden.clone()
        k = min(text_hidden.shape[1], delta.shape[1])
        out[:, :k, :] = out[:, :k, :] + delta[:, :k, :]
        return out


def _mean_cosine(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    na = np.linalg.norm(a, axis=1, keepdims=True)
    nb = np.linalg.norm(b, axis=1, keepdims=True)
    valid = (na[:, 0] > eps) & (nb[:, 0] > eps)
    if not np.any(valid):
        return 0.0
    dots = np.sum((a[valid] / na[valid]) * (b[valid] / nb[valid]), axis=1)
    return float(np.mean(dots))


def _top_k_pca_basis(Xc: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (P [d, k], Xk [n, k], explained_var_ratio) using fast Gram eigh when n < d."""
    n, d = Xc.shape
    if n < d:
        if d > 256:
            X32 = Xc.astype(np.float32, copy=False)
            gram = (X32 @ X32.T).astype(np.float64)
        else:
            X32 = None
            gram = Xc @ Xc.T  # [n, n]
        evals, evecs = np.linalg.eigh(gram)
        order = np.argsort(evals)[::-1]
        evals = np.maximum(evals[order], 0.0)
        evecs = evecs[:, order]
        total_var = float(np.sum(evals))
        ek = evals[:k]
        s_k = np.sqrt(ek)
        # Map eigenvectors of X X^T to orthonormal right singular vectors of X.
        good = s_k > 1e-12
        P = np.zeros((d, k), dtype=np.float64)
        if np.any(good):
            if X32 is not None:
                ev_g = (evecs[:, :k][:, good] / s_k[good]).astype(np.float32, copy=False)
                P[:, good] = (X32.T @ ev_g).astype(np.float64)
            else:
                P[:, good] = (Xc.T @ evecs[:, :k][:, good]) / s_k[good]
        Xk = evecs[:, :k] * s_k
        exp_var = float(np.sum(ek) / total_var) if total_var > 1e-12 else 1.0
        return P, Xk, exp_var
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    P = Vt[:k].T
    Xk = Xc @ P
    total_var = float(np.sum(S * S))
    exp_var = float(np.sum(S[:k] * S[:k]) / total_var) if total_var > 1e-12 else 1.0
    return P, Xk, exp_var


def fit_procrustes_warm_start(
    src_anchors: np.ndarray | torch.Tensor,
    dst_anchors: np.ndarray | torch.Tensor,
) -> tuple[np.ndarray, float, dict[str, Any]]:
    """Closed-form SVD orthogonal Procrustes + PCA dim matching (zero epochs).

    Finds ``W`` of shape ``[src_dim, dst_dim]`` and isotropic ``scale`` such that
    ``scale * ((src - mean_src) @ W) + mean_dst`` aligns ``src_anchors`` to
    ``dst_anchors``. Returns ``(W, scale, stats)``.
    """
    t0 = time.perf_counter()

    if isinstance(src_anchors, torch.Tensor):
        X = src_anchors.detach().cpu().to(torch.float64).numpy()
    else:
        X = np.asarray(src_anchors, dtype=np.float64)
    if isinstance(dst_anchors, torch.Tensor):
        Y = dst_anchors.detach().cpu().to(torch.float64).numpy()
    else:
        Y = np.asarray(dst_anchors, dtype=np.float64)

    if X.ndim != 2 or Y.ndim != 2:
        raise ValueError(f"Anchors must be 2-D, got {X.shape} and {Y.shape}")
    if X.shape[0] != Y.shape[0] or X.shape[0] < 1:
        raise ValueError(f"Mismatched or empty anchor counts: {X.shape[0]} vs {Y.shape[0]}")

    n, d_s = X.shape
    _, d_d = Y.shape
    mean_src = X.mean(axis=0, keepdims=True)
    mean_dst = Y.mean(axis=0, keepdims=True)
    Xc = X - mean_src
    Yc = Y - mean_dst

    k = min(d_s, d_d, n)
    if d_s == d_d and n >= d_s:
        P_s = np.eye(d_s, dtype=np.float64)
        P_d = np.eye(d_d, dtype=np.float64)
        Xk = Xc
        Yk = Yc
        exp_var_src = 1.0
        exp_var_dst = 1.0
    else:
        P_s, Xk, exp_var_src = _top_k_pca_basis(Xc, k)
        P_d, Yk, exp_var_dst = _top_k_pca_basis(Yc, k)

    # Orthogonal Procrustes in R^k: min ||s Xk R - Yk||_F s.t. R^T R = I.
    M = Xk.T @ Yk
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    R = U @ Vt
    denom = float(np.sum(Xk * Xk))
    scale = float(np.sum(S) / denom) if denom > 1e-12 else 1.0

    # Use float32 for large outer projections (keeps R and eigh in float64).
    if max(d_s, d_d) > 256:
        P_sR = (P_s @ R).astype(np.float32, copy=False)
        P_dT = P_d.T.astype(np.float32, copy=False)
        W = (P_sR @ P_dT).astype(np.float64)
        XkR_s = (scale * (Xk @ R)).astype(np.float32, copy=False)
        Y_hat = XkR_s @ P_dT
        Yc_cmp = Yc.astype(np.float32, copy=False)
        cos_after = _mean_cosine(Y_hat, Yc_cmp)
    else:
        W = ((P_s @ R) @ P_d.T).astype(np.float64)
        Y_hat = scale * ((Xk @ R) @ P_d.T)
        cos_after = _mean_cosine(Y_hat, Yc)

    # Baseline cosine before alignment (shared prefix dims zero-padded if needed).
    if d_s == d_d:
        cos_before = _mean_cosine(Xc, Yc)
    else:
        m = min(d_s, d_d)
        cos_before = _mean_cosine(Xc[:, :m], Yc[:, :m])

    # Check orthogonality residual on the k-dim rotation R.
    orth_err = float(np.max(np.abs(R.T @ R - np.eye(R.shape[0]))))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    stats = {
        "n_anchors": int(n),
        "src_dim": int(d_s),
        "dst_dim": int(d_d),
        "matched_dim": int(k),
        "scale": float(scale),
        "cosine_before": cos_before,
        "cosine_after": cos_after,
        "cosine_gain": cos_after - cos_before,
        "orthogonal_err": orth_err,
        "explained_var_src": exp_var_src,
        "explained_var_dst": exp_var_dst,
        "elapsed_ms": elapsed_ms,
        "epochs": 0,
    }
    return W, scale, stats
