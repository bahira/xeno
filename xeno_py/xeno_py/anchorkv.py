"""Clean-room AnchorKV (arXiv:2611.00117v1) planner and bit-exact session vault.

SPDX-License-Identifier: MIT

Features:
  - Proposition 1: configuration-only break-even spacing
      ``rho_layer = d_model / (2 * n_kv * d_head)``
  - Exact O(k * L^2) dynamic programming anchor placement under non-uniform
    reconstruction demand (e.g., interleaved sliding-window + global layers),
    matching ``xeno-lang/lib/anchorkv_dp.xl``.
  - ``AnchorKVSessionVault`` storing only anchor residuals ``(H_a, positions)``
    with optional lossless ``xeno_py.v7`` BF16 compression and O(L) cascade
    replay that skips non-demanded tail segments and re-rotates per-layer RoPE
    bases at exact local position ``p`` (bit-exact ``max|dK| = max|dV| = 0``).

Zero PyTorch imports.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .prefix_kv_cache import bf16_u16_to_f32, f32_to_bf16_u16

try:
    from . import v7 as _v7
except Exception:  # pragma: no cover - optional native codec
    _v7 = None

__all__ = [
    "AnchorKVPlan",
    "AnchorKVSessionVault",
    "compute_breakeven_spacing",
    "plan_anchor_layers",
    "cascade_cost",
    "rope_apply_f32",
]


def compute_breakeven_spacing(d_model: int, n_kv: int, d_head: int) -> Tuple[float, int]:
    """Return ``(rho_layer, min_saving_spacing)`` from model dimensions alone."""
    if d_model <= 0 or n_kv <= 0 or d_head <= 0:
        raise ValueError("d_model, n_kv, and d_head must be positive integers")
    denom = 2 * int(n_kv) * int(d_head)
    rho = float(int(d_model)) / float(denom)
    s_min = int(d_model) // denom + 1
    return rho, s_min


def cascade_cost(n_layers: int, demand_layers: Iterable[int], anchors: Sequence[int]) -> int:
    """Exact cascade replay block-execution count for ``anchors`` over ``demand_layers``."""
    demand = sorted(set(int(l) for l in demand_layers))
    if not demand:
        return 0
    if not anchors:
        raise ValueError("anchors must be non-empty when demand_layers is non-empty")
    anc = sorted(set(int(a) for a in anchors))
    if anc[0] > demand[0]:
        raise ValueError(f"first anchor {anc[0]} exceeds first demanded layer {demand[0]}")
    total = 0
    for idx, a in enumerate(anc):
        t = anc[idx + 1] if idx + 1 < len(anc) else int(n_layers)
        seg_max = -1
        for l in demand:
            if a <= l < t:
                seg_max = l
        if seg_max >= 0:
            total += seg_max - a
    return total


@dataclass(frozen=True)
class AnchorKVPlan:
    """Result of exact DP anchor placement."""

    anchors: Tuple[int, ...]
    n_layers: int
    demand_layers: Tuple[int, ...]
    cascade_executions: int
    uniform_executions: int
    rho_layer: Optional[float]
    min_saving_spacing: Optional[int]
    storage_ratio: float
    saves_storage: bool


def plan_anchor_layers(
    n_layers: int,
    budget_k: int,
    demand_layers: Optional[Sequence[int]] = None,
    *,
    d_model: Optional[int] = None,
    n_kv: Optional[int] = None,
    d_head: Optional[int] = None,
) -> AnchorKVPlan:
    """Exact O(k * L^2) DP anchor placement matching ``lib/anchorkv_dp.xl`` Eq. (10)."""
    L = int(n_layers)
    K = int(budget_k)
    if L <= 0 or K < 0:
        raise ValueError(f"invalid n_layers={L} or budget_k={K}")

    if demand_layers is None:
        demand = list(range(L))
    else:
        demand = sorted(set(int(l) for l in demand_layers))
        for l in demand:
            if l < 0 or l >= L:
                raise ValueError(f"demanded layer {l} outside [0, {L})")

    rho: Optional[float] = None
    s_min: Optional[int] = None
    if d_model is not None and n_kv is not None and d_head is not None:
        rho, s_min = compute_breakeven_spacing(d_model, n_kv, d_head)

    if not demand:
        return AnchorKVPlan(
            anchors=(),
            n_layers=L,
            demand_layers=(),
            cascade_executions=0,
            uniform_executions=0,
            rho_layer=rho,
            min_saving_spacing=s_min,
            storage_ratio=0.0,
            saves_storage=True,
        )
    if K == 0:
        raise ValueError("budget_k must be >= 1 when demand_layers is non-empty")

    k_eff = min(K, L)
    dem_mask = [False] * L
    for l in demand:
        dem_mask[l] = True
    prev_dem = [-1] * (L + 1)
    for l in range(L):
        prev_dem[l + 1] = l if dem_mask[l] else prev_dem[l]
    first_dem = demand[0]

    inf = 10**9
    dp_prev = [0 if prev_dem[L] < a else (prev_dem[L] - a) for a in range(L)]
    succ: Dict[Tuple[int, int], int] = {}

    for step in range(2, k_eff + 1):
        dp_cur = [inf] * L
        max_a = L - step
        max_t = L - step + 1
        for a in range(max_a + 1):
            best = inf
            best_t = a + 1
            for t in range(a + 1, max_t + 1):
                pd = prev_dem[t]
                seg = (pd - a) if pd >= a else 0
                cand = seg + dp_prev[t]
                if cand < best:
                    best = cand
                    best_t = t
            dp_cur[a] = best
            succ[(step, a)] = best_t
        dp_prev = dp_cur

    limit_a0 = min(first_dem, L - k_eff)
    best_a0 = 0
    best_cost = inf
    for a in range(limit_a0 + 1):
        if dp_prev[a] < best_cost:
            best_cost = dp_prev[a]
            best_a0 = a

    anchors = [best_a0]
    cur_a = best_a0
    for rem in range(k_eff, 1, -1):
        cur_a = succ[(rem, cur_a)]
        anchors.append(cur_a)

    # Compare against evenly spaced uniform placement starting at layer 0.
    uniform_anc = sorted(set((i * L) // k_eff for i in range(k_eff)))
    if len(uniform_anc) < k_eff:
        for cand in range(L):
            if cand not in uniform_anc:
                uniform_anc.append(cand)
                if len(uniform_anc) == k_eff:
                    break
        uniform_anc.sort()
    uni_cost = cascade_cost(L, demand, uniform_anc)

    if rho is not None and len(demand) > 0:
        storage_ratio = (float(len(anchors)) * rho) / float(len(demand))
    else:
        storage_ratio = float(len(anchors)) / float(max(1, len(demand)))

    return AnchorKVPlan(
        anchors=tuple(anchors),
        n_layers=L,
        demand_layers=tuple(demand),
        cascade_executions=int(best_cost),
        uniform_executions=int(uni_cost),
        rho_layer=rho,
        min_saving_spacing=s_min,
        storage_ratio=storage_ratio,
        saves_storage=storage_ratio < 1.0,
    )


def rope_apply_f32(x: np.ndarray, positions: np.ndarray, theta: float) -> np.ndarray:
    """Apply deterministic half-split RoPE rotation at exact positions ``p``."""
    arr = np.asarray(x, dtype=np.float32)
    pos = np.asarray(positions, dtype=np.float64).ravel()
    if arr.ndim != 3:
        raise ValueError(f"expected shape (T, n_kv, d_head), got {arr.shape}")
    t_len, _n_kv, d_head = arr.shape
    if pos.size != t_len or (d_head % 2) != 0:
        raise ValueError("positions length must match T and d_head must be even")
    half = d_head // 2
    freq_idx = np.arange(half, dtype=np.float64)
    inv_freq = 1.0 / (float(theta) ** (2.0 * freq_idx / float(d_head)))
    angles = pos[:, None] * inv_freq[None, :]
    cos = np.cos(angles).astype(np.float32)[:, None, :]
    sin = np.sin(angles).astype(np.float32)[:, None, :]
    x1 = arr[..., :half]
    x2 = arr[..., half:]
    out = np.empty_like(arr)
    out[..., :half] = x1 * cos - x2 * sin
    out[..., half:] = x1 * sin + x2 * cos
    return out


class AnchorKVSessionVault:
    """Stores bit-exact anchor residuals ``(h, p)`` and runs O(L) cascade replay.

    Supports optional lossless ``xeno_py.v7`` compression for BF16 anchors so
    AnchorKV's layer-sparse savings stack orthogonally before XV7 entropy coding.
    """

    def __init__(
        self,
        plan: AnchorKVPlan,
        *,
        layer_rope_theta: Optional[Sequence[float]] = None,
        compress_v7: bool = False,
    ) -> None:
        self.plan = plan
        self.layer_rope_theta = (
            [float(t) for t in layer_rope_theta] if layer_rope_theta is not None else None
        )
        self.compress_v7 = bool(compress_v7)
        self._anchors: Dict[int, Dict[str, Any]] = {}
        self.raw_bytes: int = 0
        self.stored_bytes: int = 0

    def capture(self, layer_residuals: Dict[int, np.ndarray], positions: np.ndarray) -> None:
        """Persist only the planned anchor layers ``H_a`` and token positions ``p``."""
        pos_arr = np.ascontiguousarray(positions, dtype=np.int32).ravel()
        self._anchors.clear()
        self.raw_bytes = 0
        self.stored_bytes = pos_arr.nbytes
        for a in self.plan.anchors:
            if a not in layer_residuals:
                raise KeyError(f"missing residual for planned anchor layer {a}")
            h = np.ascontiguousarray(layer_residuals[a])
            self.raw_bytes += h.nbytes
            if h.dtype == np.uint16 and self.compress_v7 and _v7 is not None and h.size >= _v7.BLK:
                flat = h.ravel()
                c_bytes, off_bytes = _v7.compress_bf16_v7(flat)
                if len(c_bytes) + len(off_bytes) < h.nbytes:
                    self._anchors[a] = {
                        "codec": "bf16_v7",
                        "shape": h.shape,
                        "c_bytes": bytes(c_bytes),
                        "off_bytes": bytes(off_bytes),
                        "n_el": int(flat.size),
                    }
                    self.stored_bytes += len(c_bytes) + len(off_bytes)
                    continue
            self._anchors[a] = {
                "codec": "raw",
                "dtype": h.dtype,
                "shape": h.shape,
                "data": h.copy(),
            }
            self.stored_bytes += h.nbytes
        self._positions = pos_arr.copy()

    def load_anchor(self, layer_idx: int) -> np.ndarray:
        """Restore exact residual array for anchor ``layer_idx`` (bit-identical)."""
        rec = self._anchors[layer_idx]
        if rec["codec"] == "bf16_v7":
            if _v7 is None:
                raise RuntimeError("xeno_py.v7 required to decompress bf16_v7 anchor")
            flat = _v7.decompress_bf16_v7(rec["c_bytes"], rec["off_bytes"], rec["n_el"])
            return flat.reshape(rec["shape"]).copy()
        return rec["data"].copy()

    def cascade_replay(
        self,
        layer_step_fn: Callable[[int, np.ndarray], np.ndarray],
        kv_proj_fn: Callable[[int, np.ndarray, np.ndarray, Optional[float]], Tuple[np.ndarray, np.ndarray]],
        *,
        demand_layers: Optional[Sequence[int]] = None,
    ) -> Tuple[Dict[int, Tuple[np.ndarray, np.ndarray]], int]:
        """Reconstruct demanded ``(K, V)`` caches via O(L) cascade replay.

        Skips segments containing no demanded layers and stops each segment at
        its farthest demanded layer (zero wasted block executions).
        Returns ``(kv_by_layer, block_executions)``.
        """
        dem = set(self.plan.demand_layers if demand_layers is None else (int(l) for l in demand_layers))
        if not dem:
            return {}, 0
        anchors = sorted(self.plan.anchors)
        if not anchors or anchors[0] > min(dem):
            raise ValueError("stored anchors do not cover minimum demanded layer")

        kv_out: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        executions = 0
        n_layers = self.plan.n_layers
        pos = self._positions

        for idx, a in enumerate(anchors):
            seg_end = anchors[idx + 1] if idx + 1 < len(anchors) else n_layers
            seg_dem = sorted(l for l in dem if a <= l < seg_end)
            if not seg_dem:
                continue
            stop_layer = seg_dem[-1]
            h = self.load_anchor(a)
            for l in range(a, stop_layer + 1):
                if l in dem:
                    theta = self.layer_rope_theta[l] if self.layer_rope_theta is not None else None
                    kv_out[l] = kv_proj_fn(l, h, pos, theta)
                if l < stop_layer:
                    h = layer_step_fn(l, h)
                    executions += 1
        return kv_out, executions
