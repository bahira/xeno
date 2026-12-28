"""KV-clusterability regularization loss & exact BITBUCKET entropy metric (MIT).

Implements:
- ``measure_sign_free_bits(K_np, chunk_size=16)``: exact BITBUCKET MSD-sorted
  chunk free-bit count matching ``xeno_jewels.c`` (``XJ_BB_CK = 16``).
- ``KVClusterabilityLoss(nn.Module)``: soft cosine assignment to ``n_clusters``
  EMA or learnable centroids + binarization sharpness pushing ``tanh(beta * K)``
  toward ``{-1, +1}`` around cluster sign prototypes.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

XJ_BB_CK = 16
XJ_BB_SP = 256


def _pack_sign_codes_64(K_np: np.ndarray) -> np.ndarray:
    """Pack float array ``[N, 64]`` sign bits into ``uint64`` (LSB = dim 0)."""
    arr = np.asarray(K_np, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"K_np must be 2-D [N, D], got shape {arr.shape}")
    n, d = arr.shape
    if d > 64:
        arr = arr[:, :64]
        d = 64
    bits = (arr >= 0.0).astype(np.uint64)
    weights = (np.uint64(1) << np.arange(d, dtype=np.uint64))
    codes = np.zeros(n, dtype=np.uint64)
    for col in range(d):
        codes |= bits[:, col] * weights[col]
    return codes


def _popcount_u64(arr: np.ndarray) -> np.ndarray:
    """Vectorized popcount for uint64 arrays (portable NumPy)."""
    x = arr.astype(np.uint64, copy=True)
    m1 = np.uint64(0x5555555555555555)
    m2 = np.uint64(0x3333333333333333)
    m4 = np.uint64(0x0F0F0F0F0F0F0F0F)
    h01 = np.uint64(0x0101010101010101)
    x = x - ((x >> np.uint64(1)) & m1)
    x = (x & m2) + ((x >> np.uint64(2)) & m2)
    x = (x + (x >> np.uint64(4))) & m4
    return ((x * h01) >> np.uint64(56)).astype(np.int64)


def measure_sign_free_bits(
    K_np: np.ndarray,
    chunk_size: int = XJ_BB_CK,
    sort_msd: bool = True,
) -> dict[str, Any]:
    """Exact BITBUCKET MSD-sorted chunk free-bit count matching ``xeno_jewels.c``.

    For each chunk of ``chunk_size`` MSD-sorted 64-bit sign codes, the free bits
    are ``popcount(or_mask ^ and_mask)`` — i.e., bit positions that vary within
    the chunk. Compares ``avg_free_bits_chunk`` against the MSD-sorted uniform
    floor ``max(0, D - log2(n_chunks))``.
    """
    arr = np.asarray(K_np)
    if arr.ndim == 3:
        arr = arr.reshape(-1, arr.shape[-1])
    if arr.ndim != 2:
        raise ValueError(f"Expected 2-D [N, D] or 3-D [B, T, D] keys, got {arr.shape}")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    n, d = arr.shape
    if n == 0:
        return {
            "n_keys": 0,
            "dim": int(d),
            "chunk_size": int(chunk_size),
            "n_chunks": 0,
            "avg_free_bits_sp": 0.0,
            "avg_free_bits_chunk": 0.0,
            "delta_h_bits": 0.0,
            "uniform_floor": 0.0,
            "deficit_bits": 0.0,
            "recommend_bb": False,
        }

    eff_d = min(int(d), 64)
    codes = _pack_sign_codes_64(arr)
    if sort_msd:
        # Ascending uint64 sort matches xj_bb_msd_sort (LSD radix -> ascending unsigned order).
        codes = np.sort(codes, kind="stable")

    n_chunks = (n + chunk_size - 1) // chunk_size
    chunk_free = np.empty(n_chunks, dtype=np.float64)
    for c in range(n_chunks):
        t0 = c * chunk_size
        t1 = min(t0 + chunk_size, n)
        blk = codes[t0:t1]
        and_mask = np.bitwise_and.reduce(blk)
        or_mask = np.bitwise_or.reduce(blk)
        chunk_free[c] = float(_popcount_u64(np.array([or_mask ^ and_mask], dtype=np.uint64))[0])

    n_sp = (n + XJ_BB_SP - 1) // XJ_BB_SP
    sp_free = np.empty(n_sp, dtype=np.float64)
    for p in range(n_sp):
        t0 = p * XJ_BB_SP
        t1 = min(t0 + XJ_BB_SP, n)
        blk = codes[t0:t1]
        and_mask = np.bitwise_and.reduce(blk)
        or_mask = np.bitwise_or.reduce(blk)
        sp_free[p] = float(_popcount_u64(np.array([or_mask ^ and_mask], dtype=np.uint64))[0])

    avg_sp = float(sp_free.mean())
    avg_ck = float(chunk_free.mean())
    unif_floor = max(0.0, float(eff_d) - math.log2(float(n_chunks)))
    deficit = unif_floor - avg_ck
    return {
        "n_keys": int(n),
        "dim": int(eff_d),
        "chunk_size": int(chunk_size),
        "n_chunks": int(n_chunks),
        "avg_free_bits_sp": avg_sp,
        "avg_free_bits_chunk": avg_ck,
        "delta_h_bits": avg_sp - avg_ck,
        "uniform_floor": unif_floor,
        "deficit_bits": deficit,
        "recommend_bb": bool(avg_ck < unif_floor - 3.0),
    }


class KVClusterabilityLoss(nn.Module):
    """Regularizer pushing key vectors into sign-coherent BITBUCKET clusters.

    Takes key states ``K [..., D]``, L2-normalizes along the last dimension,
    computes soft cosine assignments to ``n_clusters`` centroids (EMA or
    learnable), and combines:
    1. Soft cosine clustering attraction toward assigned cluster centroids.
    2. Binarization sharpness pushing ``tanh(beta * K_norm)`` toward
       ``{-1, +1}`` aligned with cluster sign prototypes.
    """

    def __init__(
        self,
        dim: int = 64,
        n_clusters: int = 16,
        temperature: float = 0.15,
        beta: float = 6.0,
        binarize_weight: float = 0.5,
        proto_sign_weight: float = 0.5,
        ema_decay: float = 0.85,
        learnable_centroids: bool = False,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim}")
        if n_clusters < 2:
            raise ValueError(f"n_clusters must be >= 2, got {n_clusters}")
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        if beta <= 0.0:
            raise ValueError(f"beta must be > 0, got {beta}")
        if not 0.0 <= ema_decay < 1.0:
            raise ValueError(f"ema_decay must be in [0, 1), got {ema_decay}")

        self.dim = int(dim)
        self.n_clusters = int(n_clusters)
        self.temperature = float(temperature)
        self.beta = float(beta)
        self.binarize_weight = float(binarize_weight)
        self.proto_sign_weight = float(proto_sign_weight)
        self.ema_decay = float(ema_decay)
        self.learnable_centroids = bool(learnable_centroids)
        self.eps = float(eps)

        init_c = F.normalize(torch.randn(n_clusters, dim), dim=-1, eps=eps)
        if self.learnable_centroids:
            self.centroids = nn.Parameter(init_c)
        else:
            self.register_buffer("centroids", init_c)
        self.register_buffer("_initialized", torch.tensor(False, dtype=torch.bool))

    @torch.no_grad()
    def init_centroids_from_keys(self, K: torch.Tensor) -> None:
        """Deterministic farthest-first initialization from normalized keys."""
        x = F.normalize(K.detach().reshape(-1, self.dim).float(), dim=-1, eps=self.eps)
        n = x.shape[0]
        if n == 0:
            return
        if n <= self.n_clusters:
            chosen = x.repeat((self.n_clusters + n - 1) // n, 1)[: self.n_clusters]
        else:
            idx = [0]
            min_dist = 1.0 - (x @ x[0])
            for _ in range(1, self.n_clusters):
                nxt = int(torch.argmax(min_dist).item())
                idx.append(nxt)
                d = 1.0 - (x @ x[nxt])
                min_dist = torch.minimum(min_dist, d)
            chosen = x[idx]
        chosen = F.normalize(chosen, dim=-1, eps=self.eps).to(
            device=self.centroids.device, dtype=self.centroids.dtype
        )
        self.centroids.copy_(chosen)
        self._initialized.fill_(True)

    def forward(self, K: torch.Tensor) -> torch.Tensor:
        if K.shape[-1] != self.dim:
            raise ValueError(f"Expected last dim {self.dim}, got {K.shape[-1]}")
        x_flat = K.reshape(-1, self.dim)
        if x_flat.shape[0] == 0:
            return K.new_tensor(0.0)

        x_norm = F.normalize(x_flat.float(), dim=-1, eps=self.eps)
        if not bool(self._initialized.item()) and not self.learnable_centroids:
            self.init_centroids_from_keys(x_norm)

        c_norm = F.normalize(self.centroids.float(), dim=-1, eps=self.eps)
        sim = x_norm @ c_norm.T  # [N, C]
        probs = F.softmax(sim / self.temperature, dim=-1)  # [N, C]

        # 1. Soft cosine clustering attraction.
        cluster_loss = (1.0 - (probs * sim).sum(dim=-1)).mean()

        # 2. Binarization sharpness pushing tanh(beta * K_norm) toward {-1, +1}.
        soft_sign = torch.tanh(self.beta * x_norm)  # [N, D]
        sharpness_loss = (1.0 - soft_sign.pow(2)).mean()

        # 3. Sign-prototype alignment so keys in the same cluster share sign codes.
        proto_sign = torch.tanh(self.beta * c_norm.detach())  # [C, D]
        target_sign = probs.detach() @ proto_sign  # [N, D]
        proto_loss = F.mse_loss(soft_sign, target_sign)

        if self.training and not self.learnable_centroids:
            with torch.no_grad():
                weights = probs.detach().sum(dim=0)  # [C]
                active = weights > self.eps
                if bool(active.any()):
                    new_c = probs.detach().T @ x_norm  # [C, D]
                    new_c = F.normalize(new_c, dim=-1, eps=self.eps)
                    updated = self.centroids.float().clone()
                    updated[active] = (
                        self.ema_decay * updated[active]
                        + (1.0 - self.ema_decay) * new_c[active]
                    )
                    updated = F.normalize(updated, dim=-1, eps=self.eps)
                    self.centroids.copy_(updated.to(dtype=self.centroids.dtype))

        total = (
            cluster_loss
            + self.binarize_weight * sharpness_loss
            + self.proto_sign_weight * proto_loss
        )
        return total.to(dtype=K.dtype if K.is_floating_point() else torch.float32)
