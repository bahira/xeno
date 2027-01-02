"""DS4.1 certified numerical and scheduling primitives for XENO inference.

Pure Python + NumPy + stdlib (zero PyTorch or network dependencies).

Components:
- Split-nibble INT8 quantization bijection (``int8_split_nibble``,
  ``int8_join_nibble``) and exact 2-stage coarse-to-fine argmax head
  (``SplitNibbleCertHead``, 0 misses vs dense INT8 dot product).
- Counter-based ``philox4x32_u52`` PRNG, exact ``gumbel_exact_f64``, and
  mathematically sound ``gumbel_bounds_f32`` (``g_lb <= g_exact <= g_ub`` over
  ALL 52-bit integers, zero FP64 ``log`` during screening).
- Online convex optimization depth calibrator (``OcoDepthCalibrator``:
  ``tau_j in [0.65, 1.50]``, ``bias_j in [-0.50, 0.50]``) and exact
  fractional ``dinkelbach_plan_k_fork``.
- 384-bit bitmask marginal union frontier allocator (``MoeTetrisAllocator``,
  strictly ``F_d``-measurable).
- Higham FP32 dot-product error bound (``higham_dot_gamma_f32``) and fail-closed
  subpage pruning guard (``higham_can_prune_subpage``, never prunes when
  ``finalized=False``).
- ``NumericalFaultError`` and ``NumericQuarantineGuard`` isolating NaN/Inf
  faults per slot and protecting ``XenoPrefixKVCache`` from corruption.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .prefix_kv_cache import XenoPrefixKVCache

__all__ = [
    "int8_split_nibble",
    "int8_join_nibble",
    "SplitNibbleCertHead",
    "philox4x32_u52",
    "gumbel_exact_f64",
    "gumbel_bounds_f32",
    "OcoDepthCalibrator",
    "KForkPlan",
    "dinkelbach_plan_k_fork",
    "TetrisAllocation",
    "MoeTetrisAllocator",
    "int8_split_nibble_v2",
    "int8_join_nibble_v2",
    "dinkelbach_plan_k_fork_v2",
    "moe_tetris_alloc_v2",
    "higham_dot_gamma_f32",
    "higham_can_prune_subpage",
    "NumericalFaultError",
    "NumericQuarantineGuard",
]

# ---------------------------------------------------------------------------
# 1. Split-Nibble INT8 Bijection & Exact 2-Stage Coarse-to-Fine Argmax
# ---------------------------------------------------------------------------


def int8_split_nibble(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Bijectively split signed INT8 values into ``(hi, lo)``.

    - ``hi`` in ``[-8, 7]`` (``int8``): arithmetic high nibble ``x >> 4``.
    - ``lo`` in ``[0, 15]`` (``uint8``): unsigned low nibble ``x & 0x0F``.

    Exact identity: ``16 * hi + lo == x`` for all 256 values ``[-128, 127]``.
    """
    arr = np.asarray(x)
    if arr.dtype != np.int8:
        arr_i64 = np.asarray(arr, dtype=np.int64)
        if arr_i64.size and (int(arr_i64.min()) < -128 or int(arr_i64.max()) > 127):
            raise ValueError("int8_split_nibble input values must lie in [-128, 127]")
        arr = arr_i64.astype(np.int8)
    hi = np.right_shift(arr, np.int8(4)).astype(np.int8)
    lo = np.bitwise_and(arr.view(np.uint8), np.uint8(0x0F)).astype(np.uint8)
    return hi, lo


def int8_join_nibble(hi: np.ndarray, lo: np.ndarray) -> np.ndarray:
    """Inverse of :func:`int8_split_nibble`, reconstructing exact ``int8`` values."""
    hi_arr = np.asarray(hi, dtype=np.int16)
    lo_arr = np.asarray(lo, dtype=np.int16)
    if hi_arr.shape != lo_arr.shape:
        raise ValueError(f"hi shape {hi_arr.shape} != lo shape {lo_arr.shape}")
    if hi_arr.size:
        if int(hi_arr.min()) < -8 or int(hi_arr.max()) > 7:
            raise ValueError("hi nibble must lie in [-8, 7]")
        if int(lo_arr.min()) < 0 or int(lo_arr.max()) > 15:
            raise ValueError("lo nibble must lie in [0, 15]")
    return ((hi_arr << np.int16(4)) + lo_arr).astype(np.int8)


class SplitNibbleCertHead:
    """Exact 2-stage coarse-to-fine INT8 LM-head argmax with 0 misses.

    Splits weights ``W`` (``[V, D]`` int8) into ``(w_hi, w_lo)`` with
    ``W = 16 * w_hi + w_lo``. Stage 1 evaluates the coarse dot product
    ``16 * (w_hi @ q)`` and computes certified sound bounds using per-row
    ``[lo_min, lo_max]``. Stage 2 evaluates exact scores only for rows with
    ``ub >= incumbent`` (non-strict ``>=`` preserves exact smallest-index
    tie-breaking parity with ``np.argmax``).
    """

    def __init__(self, weights: np.ndarray) -> None:
        w = np.asarray(weights)
        if w.ndim != 2 or w.shape[0] == 0 or w.shape[1] == 0:
            raise ValueError(f"weights must be non-empty 2D [V, D], got shape {w.shape}")
        if w.dtype != np.int8:
            w_i64 = np.asarray(w, dtype=np.int64)
            if int(w_i64.min()) < -128 or int(w_i64.max()) > 127:
                raise ValueError("weights values must lie in [-128, 127]")
            w = w_i64.astype(np.int8)

        self.vocab_size, self.dim = int(w.shape[0]), int(w.shape[1])
        self.w_hi, self.w_lo = int8_split_nibble(w)
        # Precompute per-row low-nibble range for tighter admissible bounds.
        self._lo_min = self.w_lo.min(axis=1).astype(np.int64)
        self._lo_max = self.w_lo.max(axis=1).astype(np.int64)
        # Use int64 when D * 128 * 128 could exceed signed int32 range.
        self._acc_dtype = np.int32 if self.dim <= 130000 else np.int64
        self._w_hi_acc = self.w_hi.astype(self._acc_dtype)
        self._w_lo_acc = self.w_lo.astype(self._acc_dtype)

    def _exact_scores(self, rows: np.ndarray, q_acc: np.ndarray) -> np.ndarray:
        return (self._w_hi_acc[rows] @ q_acc).astype(np.int64) * 16 + (
            self._w_lo_acc[rows] @ q_acc
        ).astype(np.int64)

    def argmax(
        self, query: np.ndarray, *, return_stats: bool = False
    ) -> int | Tuple[int, Dict[str, Any]]:
        """Return certified exact ``argmax(W @ query)`` with deterministic tie-breaking."""
        q = np.asarray(query)
        if q.ndim != 1 or q.shape[0] != self.dim:
            raise ValueError(f"query must have shape ({self.dim},), got {q.shape}")
        if q.dtype != np.int8:
            q_i64 = np.asarray(q, dtype=np.int64)
            if int(q_i64.min()) < -128 or int(q_i64.max()) > 127:
                raise ValueError("query values must lie in [-128, 127]")
            q = q_i64.astype(np.int8)

        q_acc = q.astype(self._acc_dtype)
        q_i64 = q.astype(np.int64)
        q_pos = int(np.sum(q_i64[q_i64 > 0]))
        q_neg = int(np.sum(q_i64[q_i64 < 0]))

        # Stage 1: coarse score and sound lower/upper bounds.
        coarse = (self._w_hi_acc @ q_acc).astype(np.int64) * 16
        lb = coarse + self._lo_min * q_pos + self._lo_max * q_neg
        ub = coarse + self._lo_max * q_pos + self._lo_min * q_neg

        # Seed incumbent with exact score of the best lower-bound row and best coarse row.
        seed_idx = int(np.argmax(lb))
        best_idx = seed_idx
        best_score = int(self._exact_scores(np.array([seed_idx], dtype=np.int64), q_acc)[0])
        coarse_top = int(np.argmax(coarse))
        if coarse_top != seed_idx:
            c_score = int(self._exact_scores(np.array([coarse_top], dtype=np.int64), q_acc)[0])
            if c_score > best_score or (c_score == best_score and coarse_top < best_idx):
                best_score = c_score
                best_idx = coarse_top

        # Stage 2: exact evaluation on every row with ub >= best_score (0 misses + exact ties).
        cand = np.flatnonzero(ub >= best_score)
        if cand.size > 0:
            scores = self._exact_scores(cand, q_acc)
            local_best = int(np.argmax(scores))
            cand_score = int(scores[local_best])
            cand_idx = int(cand[local_best])
            if cand_score > best_score or (cand_score == best_score and cand_idx < best_idx):
                best_score = cand_score
                best_idx = cand_idx

        if not return_stats:
            return best_idx
        rows_opened = int(cand.size)
        return best_idx, {
            "exact_score": best_score,
            "rows_total": self.vocab_size,
            "rows_opened": rows_opened,
            "prune_ratio": max(0.0, 1.0 - float(rows_opened) / float(self.vocab_size)),
        }


# ---------------------------------------------------------------------------
# 2. Philox4x32-u52 & Sound Gumbel Bounds (Zero FP64 log in screen)
# ---------------------------------------------------------------------------

_U32_MASK = 0xFFFFFFFF
_PHILOX_M0 = 0xD2511F53
_PHILOX_M1 = 0xCD9E8D57
_PHILOX_W0 = 0x9E3779B9
_PHILOX_W1 = 0xBB67AE85

_U52_MOD = 1 << 52
_U52_MAX = _U52_MOD - 1
_U51 = 1 << 51
_INV_2_52 = 2.0 ** -52


def philox4x32_u52(
    key: Sequence[int],
    ctr: Sequence[int],
    rounds: int = 10,
) -> int:
    """Counter-based Philox4x32 PRNG returning a uniform 52-bit integer in ``[0, 2^52 - 1]``."""
    if len(key) != 2:
        raise ValueError(f"Philox4x32 key must have length 2, got {len(key)}")
    if len(ctr) != 4:
        raise ValueError(f"Philox4x32 ctr must have length 4, got {len(ctr)}")
    if rounds <= 0:
        raise ValueError(f"rounds must be positive, got {rounds}")

    k0 = int(key[0]) & _U32_MASK
    k1 = int(key[1]) & _U32_MASK
    c0 = int(ctr[0]) & _U32_MASK
    c1 = int(ctr[1]) & _U32_MASK
    c2 = int(ctr[2]) & _U32_MASK
    c3 = int(ctr[3]) & _U32_MASK

    for _ in range(int(rounds)):
        p0 = _PHILOX_M0 * c0
        p1 = _PHILOX_M1 * c2
        hi0 = (p0 >> 32) & _U32_MASK
        lo0 = p0 & _U32_MASK
        hi1 = (p1 >> 32) & _U32_MASK
        lo1 = p1 & _U32_MASK
        c0 = hi1 ^ c1 ^ k0
        c1 = lo1
        c2 = hi0 ^ c3 ^ k1
        c3 = lo0
        k0 = (k0 + _PHILOX_W0) & _U32_MASK
        k1 = (k1 + _PHILOX_W1) & _U32_MASK

    return ((c1 << 32) | c0) & _U52_MAX


def _gumbel_exact_scalar(u: int) -> float:
    if u < 0 or u > _U52_MAX:
        raise ValueError(f"u52 must lie in [0, 2^52 - 1], got {u}")
    if u < _U51:
        p = (float(u) + 0.5) * _INV_2_52
        return float(-math.log(-math.log(p)))
    # High tail: 1 - p is exact in float64; log1p avoids catastrophic cancellation.
    one_minus_p = float(_U52_MOD - u - 0.5) * _INV_2_52
    return float(-math.log(-math.log1p(-one_minus_p)))


def gumbel_exact_f64(u52: int | np.ndarray) -> float | np.ndarray:
    """Exact FP64 Gumbel sample ``-log(-log((u + 0.5) / 2^52))`` for ``u in [0, 2^52 - 1]``."""
    if np.isscalar(u52):
        return _gumbel_exact_scalar(int(u52))  # type: ignore[arg-type]

    arr = np.asarray(u52, dtype=np.int64)
    if arr.size and (int(arr.min()) < 0 or int(arr.max()) > _U52_MAX):
        raise ValueError("u52 array values must lie in [0, 2^52 - 1]")
    out = np.empty(arr.shape, dtype=np.float64)
    lo_mask = arr < _U51
    if np.any(lo_mask):
        p = (arr[lo_mask].astype(np.float64) + 0.5) * _INV_2_52
        out[lo_mask] = -np.log(-np.log(p))
    hi_mask = ~lo_mask
    if np.any(hi_mask):
        one_minus_p = (float(_U52_MOD) - arr[hi_mask].astype(np.float64) - 0.5) * _INV_2_52
        out[hi_mask] = -np.log(-np.log1p(-one_minus_p))
    return out


# Precomputed monotonic octave+mantissa bracket tables in float32 (zero FP64 log at screen time).
# Each non-negative x in [0, 2^51 - 1] maps to a unique bucket [x_lo, x_hi] with x_lo <= x <= x_hi:
#   - x < 64: exact bucket x (x_lo = x_hi = x)
#   - x >= 64: bitlen in [7, 51], shift = bitlen - 7, mant = (x >> shift) - 64 in [0, 63]
# Total buckets = 64 + 45 * 64 = 2944.
_GB_MANT_BITS = 6
_GB_BASE = 1 << _GB_MANT_BITS  # 64
_GB_NUM_BUCKETS = _GB_BASE + (51 - _GB_MANT_BITS) * _GB_BASE  # 2944


def _bucket_bounds(bucket: int) -> Tuple[int, int]:
    if bucket < _GB_BASE:
        return bucket, bucket
    rel = bucket - _GB_BASE
    shift = rel // _GB_BASE
    mant = rel % _GB_BASE
    lo = (_GB_BASE + mant) << shift
    hi = ((_GB_BASE + mant + 1) << shift) - 1
    return lo, hi


def _round_down_f32(val: float) -> np.float32:
    f = np.float32(val)
    while float(f) > val:
        f = np.nextafter(f, np.float32(-np.inf))
    # One extra ULP margin absorbs any libm log/log1p rounding difference.
    return np.nextafter(f, np.float32(-np.inf))


def _round_up_f32(val: float) -> np.float32:
    f = np.float32(val)
    while float(f) < val:
        f = np.nextafter(f, np.float32(np.inf))
    return np.nextafter(f, np.float32(np.inf))


def _build_gumbel_tables() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    lo_lb = np.empty(_GB_NUM_BUCKETS, dtype=np.float32)
    lo_ub = np.empty(_GB_NUM_BUCKETS, dtype=np.float32)
    hi_lb = np.empty(_GB_NUM_BUCKETS, dtype=np.float32)
    hi_ub = np.empty(_GB_NUM_BUCKETS, dtype=np.float32)
    for b in range(_GB_NUM_BUCKETS):
        x_lo, x_hi = _bucket_bounds(b)
        # Lower half (u = x in [0, 2^51 - 1]): G(u) is strictly increasing in u.
        lo_lb[b] = _round_down_f32(_gumbel_exact_scalar(x_lo))
        lo_ub[b] = _round_up_f32(_gumbel_exact_scalar(x_hi))
        # Upper half (r = (2^52 - 1) - u in [0, 2^51 - 1]): G(u) is strictly decreasing in r.
        hi_lb[b] = _round_down_f32(_gumbel_exact_scalar(_U52_MAX - x_hi))
        hi_ub[b] = _round_up_f32(_gumbel_exact_scalar(_U52_MAX - x_lo))
    return lo_lb, lo_ub, hi_lb, hi_ub


_GB_LO_LB, _GB_LO_UB, _GB_HI_LB, _GB_HI_UB = _build_gumbel_tables()


def _bucket_index_scalar(x: int) -> int:
    if x < _GB_BASE:
        return x
    shift = x.bit_length() - (_GB_MANT_BITS + 1)
    mant = (x >> shift) - _GB_BASE
    return _GB_BASE + shift * _GB_BASE + mant


def _bucket_index_u64(x: np.ndarray) -> np.ndarray:
    """Pure integer bit-length bucket indexing (zero float64, zero log)."""
    xu = np.asarray(x, dtype=np.uint64)
    b = np.zeros_like(xu, dtype=np.uint64)
    t = xu.copy()
    for s in (32, 16, 8, 4, 2, 1):
        su = np.uint64(s)
        mask = t >= (np.uint64(1) << su)
        b = np.where(mask, b + su, b)
        t = np.where(mask, t >> su, t)
    bitlen = np.where(xu > np.uint64(0), b + np.uint64(1), np.uint64(0))
    base_u = np.uint64(_GB_BASE)
    shift = np.where(xu >= base_u, bitlen - np.uint64(_GB_MANT_BITS + 1), np.uint64(0))
    mant = (xu >> shift) - base_u
    return np.where(xu < base_u, xu, base_u + shift * base_u + mant).astype(np.int64)


def gumbel_bounds_f32(
    u52: int | np.ndarray,
) -> Tuple[np.float32 | np.ndarray, np.float32 | np.ndarray]:
    """Sound FP32 bracket ``(g_lb, g_ub)`` with ``g_lb <= gumbel_exact_f64(u52) <= g_ub``.

    Holds mathematically over ALL 52-bit integers ``[0, 2^52 - 1]`` using pure
    integer bucket indexing and precomputed outward-rounded FP32 lookup tables
    (zero FP64 ``log`` calls during screening).
    """
    if np.isscalar(u52):
        u = int(u52)  # type: ignore[arg-type]
        if u < 0 or u > _U52_MAX:
            raise ValueError(f"u52 must lie in [0, 2^52 - 1], got {u}")
        if u < _U51:
            b = _bucket_index_scalar(u)
            return _GB_LO_LB[b], _GB_LO_UB[b]
        b = _bucket_index_scalar(_U52_MAX - u)
        return _GB_HI_LB[b], _GB_HI_UB[b]

    arr = np.asarray(u52, dtype=np.int64)
    if arr.size and (int(arr.min()) < 0 or int(arr.max()) > _U52_MAX):
        raise ValueError("u52 array values must lie in [0, 2^52 - 1]")
    lb = np.empty(arr.shape, dtype=np.float32)
    ub = np.empty(arr.shape, dtype=np.float32)
    lo_mask = arr < _U51
    if np.any(lo_mask):
        b_lo = _bucket_index_u64(arr[lo_mask])
        lb[lo_mask] = _GB_LO_LB[b_lo]
        ub[lo_mask] = _GB_LO_UB[b_lo]
    hi_mask = ~lo_mask
    if np.any(hi_mask):
        b_hi = _bucket_index_u64(_U52_MAX - arr[hi_mask])
        lb[hi_mask] = _GB_HI_LB[b_hi]
        ub[hi_mask] = _GB_HI_UB[b_hi]
    return lb, ub


# ---------------------------------------------------------------------------
# 3. OCO Depth Calibrator & Dinkelbach (K, fork) Planner
# ---------------------------------------------------------------------------


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _safe_logit(p: float) -> float:
    if not math.isfinite(p):
        raise ValueError(f"raw_prob must be finite, got {p}")
    pc = min(1.0 - 1e-6, max(1e-6, float(p)))
    return math.log(pc / (1.0 - pc))


class OcoDepthCalibrator:
    """Online convex optimization per-depth acceptance probability calibrator.

    Maintains projected parameters per draft depth ``j``:
    - ``tau[j] in [0.65, 1.50]`` (temperature scaling on logit)
    - ``bias[j] in [-0.50, 0.50]`` (additive logit bias)

    Uses constant-step online gradient descent on binary cross-entropy so the
    calibrator tracks non-stationary regime shifts.
    """

    TAU_MIN: float = 0.65
    TAU_MAX: float = 1.50
    BIAS_MIN: float = -0.50
    BIAS_MAX: float = 0.50

    def __init__(
        self,
        max_depth: int = 32,
        *,
        lr_tau: float = 0.05,
        lr_bias: float = 0.08,
    ) -> None:
        if max_depth <= 0:
            raise ValueError(f"max_depth must be positive, got {max_depth}")
        if lr_tau < 0.0 or lr_bias < 0.0:
            raise ValueError("learning rates must be non-negative")
        self.max_depth = int(max_depth)
        self.lr_tau = float(lr_tau)
        self.lr_bias = float(lr_bias)
        self.tau = np.ones(self.max_depth, dtype=np.float64)
        self.bias = np.zeros(self.max_depth, dtype=np.float64)
        self.updates = np.zeros(self.max_depth, dtype=np.int64)

    def _check_depth(self, depth: int) -> int:
        d = int(depth)
        if d < 0 or d >= self.max_depth:
            raise IndexError(f"depth {d} out of range [0, {self.max_depth})")
        return d

    def predict_prob(self, depth: int, raw_prob: float) -> float:
        """Return calibrated acceptance probability ``sigmoid(logit(p) / tau_j + bias_j)``."""
        d = self._check_depth(depth)
        z = _safe_logit(raw_prob)
        return float(_sigmoid(z / float(self.tau[d]) + float(self.bias[d])))

    def update(self, depth: int, raw_prob: float, accepted: bool | float) -> Tuple[float, float]:
        """Apply one projected OGD step on BCE loss and return updated ``(tau_j, bias_j)``."""
        d = self._check_depth(depth)
        y = float(accepted)
        if not math.isfinite(y) or y < 0.0 or y > 1.0:
            raise ValueError(f"accepted target must lie in [0, 1], got {accepted}")
        z = _safe_logit(raw_prob)
        tau_d = float(self.tau[d])
        bias_d = float(self.bias[d])
        p_hat = _sigmoid(z / tau_d + bias_d)

        err = p_hat - y
        grad_bias = err
        grad_tau = err * (-z / (tau_d * tau_d))

        new_tau = min(self.TAU_MAX, max(self.TAU_MIN, tau_d - self.lr_tau * grad_tau))
        new_bias = min(self.BIAS_MAX, max(self.BIAS_MIN, bias_d - self.lr_bias * grad_bias))
        self.tau[d] = new_tau
        self.bias[d] = new_bias
        self.updates[d] += 1
        return new_tau, new_bias

    def reset(self) -> None:
        self.tau.fill(1.0)
        self.bias.fill(0.0)
        self.updates.fill(0)


@dataclass(frozen=True)
class KForkPlan:
    """Optimal speculation plan returned by :func:`dinkelbach_plan_k_fork`."""

    k: int
    fork: int
    total_nodes: int
    expected_tokens: float
    step_cost: float
    throughput: float
    iterations: int
    converged: bool


def dinkelbach_plan_k_fork(
    depth_probs: Sequence[float] | np.ndarray,
    *,
    max_k: Optional[int] = None,
    max_fork: int = 4,
    c_base: float = 1.0,
    c_token: float = 0.08,
    max_nodes: Optional[int] = None,
    max_iters: int = 32,
    tol: float = 1e-12,
) -> KForkPlan:
    """Exact Dinkelbach fractional maximization of ``expected_tokens(k, fork) / step_cost(k, fork)``.

    Models per-depth acceptance with ``fork`` parallel branches as
    ``a_j(f) = 1 - (1 - p_j)^f``, expected emitted tokens per verify step as
    ``1 + sum_{j=0..k-1} prod_{i<=j} a_i(f)``, and step cost as
    ``c_base + c_token * (1 + (k - 1) * f)``.
    """
    probs_raw = [float(p) for p in depth_probs]
    if not probs_raw:
        raise ValueError("depth_probs must be non-empty")
    probs: List[float] = []
    for p in probs_raw:
        if not math.isfinite(p):
            raise ValueError(f"depth_probs entries must be finite, got {p}")
        probs.append(min(1.0, max(0.0, p)))

    k_cap = len(probs) if max_k is None else min(len(probs), int(max_k))
    f_cap = int(max_fork)
    if k_cap <= 0 or f_cap <= 0:
        raise ValueError("max_k and max_fork must be positive")
    if c_base <= 0.0 or c_token < 0.0:
        raise ValueError("c_base must be > 0 and c_token must be >= 0")

    # Enumerate feasible (k, fork) pairs with precomputed (E_tok, C_step).
    candidates: List[Tuple[int, int, int, float, float]] = []
    for f in range(1, f_cap + 1):
        cum = 1.0
        exp_tok = 1.0  # bonus token is always emitted
        for k in range(1, k_cap + 1):
            a_j = 1.0 - ((1.0 - probs[k - 1]) ** f)
            cum *= a_j
            exp_tok += cum
            nodes = 1 + (k - 1) * f
            if max_nodes is not None and nodes > int(max_nodes):
                break
            cost = float(c_base) + float(c_token) * float(nodes)
            candidates.append((k, f, nodes, exp_tok, cost))

    if not candidates:
        raise ValueError("No feasible (k, fork) candidates under max_nodes constraint")

    # Initialize lambda at the first feasible plan.
    best_k, best_f, best_nodes, best_e, best_c = candidates[0]
    lam = best_e / best_c
    converged = False
    iters = 0

    for it in range(1, int(max_iters) + 1):
        iters = it
        best_val = -math.inf
        cand_best = candidates[0]
        for cand in candidates:
            val = cand[3] - lam * cand[4]
            if val > best_val:
                best_val = val
                cand_best = cand
        best_k, best_f, best_nodes, best_e, best_c = cand_best
        if best_val <= tol:
            converged = True
            lam = best_e / best_c
            break
        lam = best_e / best_c

    return KForkPlan(
        k=best_k,
        fork=best_f,
        total_nodes=best_nodes,
        expected_tokens=best_e,
        step_cost=best_c,
        throughput=best_e / best_c,
        iterations=iters,
        converged=converged,
    )


# ---------------------------------------------------------------------------
# 4. 384-Bit Bitmask Marginal Union Frontier Allocator (Strictly F_d-Measurable)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TetrisAllocation:
    """Result of one ``F_d``-measurable MoE Tetris allocation step at depth ``d``."""

    depth: int
    selected_batches: Tuple[int, ...]
    new_mask: int
    added_experts: int
    expected_gain: float


class MoeTetrisAllocator:
    """384-bit bitmask marginal union frontier allocator for MoE expert prefetching.

    Strictly ``F_d``-measurable: ``allocate_depth(depth=d, ...)`` reads ONLY
    ``expert_masks[b][d]``, ``surv[b][d]``, and ``active_mask``. It NEVER reads
    or converts ``surv[b][d+1:]`` or ``expert_masks[b][d+1:]``, guaranteeing exact
    invariance under arbitrary future-depth perturbations (0, 1, or NaN).
    """

    MAX_EXPERTS: int = 384

    def __init__(self, num_experts: int = 384, budget: int = 64) -> None:
        if num_experts <= 0 or num_experts > self.MAX_EXPERTS:
            raise ValueError(f"num_experts must be in [1, {self.MAX_EXPERTS}], got {num_experts}")
        if budget < 0:
            raise ValueError(f"budget must be >= 0, got {budget}")
        self.num_experts = int(num_experts)
        self.budget = int(budget)
        self._full_mask = (1 << self.num_experts) - 1

    @staticmethod
    def indices_to_mask(indices: Sequence[int]) -> int:
        mask = 0
        for idx in indices:
            i = int(idx)
            if i < 0 or i >= MoeTetrisAllocator.MAX_EXPERTS:
                raise ValueError(f"expert index {i} out of range [0, 383]")
            mask |= 1 << i
        return mask

    @staticmethod
    def mask_to_indices(mask: int) -> List[int]:
        m = int(mask)
        out: List[int] = []
        while m:
            lsb = m & -m
            out.append(lsb.bit_length() - 1)
            m ^= lsb
        return out

    def allocate_depth(
        self,
        depth: int,
        expert_masks: Sequence[Sequence[int]],
        surv: Sequence[Sequence[float]],
        *,
        active_mask: int = 0,
    ) -> TetrisAllocation:
        """Select batch items at depth ``d`` maximizing survival gain per newly loaded expert."""
        d = int(depth)
        if d < 0:
            raise ValueError(f"depth must be >= 0, got {d}")
        if len(expert_masks) != len(surv):
            raise ValueError(
                f"expert_masks batch count {len(expert_masks)} != surv batch count {len(surv)}"
            )

        cur_mask = int(active_mask) & self._full_mask
        base_count = cur_mask.bit_count()
        rem = max(0, self.budget - base_count)

        # Read STRICTLY slot [b][d] for each batch item b — never touch future depths d+1..
        pending: List[Tuple[int, int, float]] = []
        for b in range(len(surv)):
            s_bd = float(surv[b][d])
            if not math.isfinite(s_bd) or s_bd <= 0.0:
                continue
            m_bd = int(expert_masks[b][d]) & self._full_mask
            pending.append((b, m_bd, s_bd))

        selected: List[int] = []
        expected_gain = 0.0
        remaining_items = set(range(len(pending)))

        while remaining_items:
            best_pos: Optional[int] = None
            best_key: Optional[Tuple[int, float, float, int, int]] = None
            best_marginal = 0

            for pos in remaining_items:
                b, m_bd, s_bd = pending[pos]
                marginal_mask = m_bd & ~cur_mask
                marginal_cost = marginal_mask.bit_count()
                if marginal_cost == 0:
                    # Free cache hit: all required experts are already resident.
                    key = (1, math.inf, s_bd, 0, -b)
                elif marginal_cost <= rem:
                    key = (0, s_bd / float(marginal_cost), s_bd, -marginal_cost, -b)
                else:
                    continue
                if best_key is None or key > best_key:
                    best_key = key
                    best_pos = pos
                    best_marginal = marginal_cost

            if best_pos is None:
                break
            b, m_bd, s_bd = pending[best_pos]
            remaining_items.remove(best_pos)
            cur_mask |= m_bd
            rem -= best_marginal
            selected.append(b)
            expected_gain += s_bd

        return TetrisAllocation(
            depth=d,
            selected_batches=tuple(selected),
            new_mask=cur_mask,
            added_experts=cur_mask.bit_count() - base_count,
            expected_gain=float(expected_gain),
        )


# ---------------------------------------------------------------------------
# 5. Higham FP32 Dot Product Bound & Finalized Subpage Pruning Guard
# ---------------------------------------------------------------------------

_FP32_UNIT_ROUNDOFF = 2.0 ** -24  # u = eps / 2 for IEEE-754 binary32


def higham_dot_gamma_f32(n: int) -> float:
    """Return Higham rounding error constant ``gamma_n = n*u / (1 - n*u)`` for FP32."""
    n_int = int(n)
    if n_int < 0:
        raise ValueError(f"n must be >= 0, got {n_int}")
    if n_int == 0:
        return 0.0
    nu = float(n_int) * _FP32_UNIT_ROUNDOFF
    if nu >= 1.0:
        return math.inf
    return nu / (1.0 - nu)


def higham_can_prune_subpage(
    ub_score: float,
    threshold: float,
    n: int,
    abs_dot_bound: float,
    finalized: bool = False,
) -> bool:
    """Certify whether a subpage can be pruned without violating exactness.

    Fail-closed invariants:
    - NEVER prunes when ``finalized`` is ``False``.
    - NEVER prunes on NaN/Inf inputs or vacuous ``gamma_n``.
    - Prunes iff ``ub_score + gamma_n * abs_dot_bound < threshold``.
    """
    if int(n) < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    if float(abs_dot_bound) < 0.0:
        raise ValueError(f"abs_dot_bound must be >= 0, got {abs_dot_bound}")
    if not finalized:
        return False

    ub = float(ub_score)
    thr = float(threshold)
    adb = float(abs_dot_bound)
    if not (math.isfinite(ub) and math.isfinite(thr) and math.isfinite(adb)):
        return False

    gamma = higham_dot_gamma_f32(n)
    if not math.isfinite(gamma):
        return False
    bound = ub + gamma * adb
    if not math.isfinite(bound):
        return False
    return bound < thr


# ---------------------------------------------------------------------------
# 6. Numeric Quarantine Guard for XenoPrefixKVCache Isolation
# ---------------------------------------------------------------------------


class NumericalFaultError(FloatingPointError):
    """Raised when NaN/Inf is detected in a slot tensor or quarantined slot access is attempted."""


def _count_nonfinite(arr: np.ndarray) -> Tuple[int, int]:
    """Return ``(nan_count, inf_count)`` for floating arrays or BF16 ``uint16`` bit patterns."""
    a = np.asarray(arr)
    if a.size == 0:
        return 0, 0
    if np.issubdtype(a.dtype, np.floating):
        return int(np.isnan(a).sum()), int(np.isinf(a).sum())
    if a.dtype == np.uint16:
        # BF16 special values: exponent bits [14:7] all 1s -> 0x7F80.
        exp_ones = (a & np.uint16(0x7F80)) == np.uint16(0x7F80)
        mant = a & np.uint16(0x007F)
        nan_count = int(np.sum(exp_ones & (mant != np.uint16(0))))
        inf_count = int(np.sum(exp_ones & (mant == np.uint16(0))))
        return nan_count, inf_count
    return 0, 0


class NumericQuarantineGuard:
    """Detects NaN/Inf faults, blocks parking/sharing into ``XenoPrefixKVCache``,
    and isolates recovery to ONLY the faulted slot.
    """

    def __init__(self) -> None:
        self.quarantined_slots: set[int] = set()
        self.fault_log: List[Dict[str, Any]] = []
        self._reset_callbacks: Dict[int, Callable[[], None]] = {}

    def register_slot_reset(self, slot_id: int, callback: Callable[[], None]) -> None:
        """Register a per-slot reset hook invoked exclusively for ``slot_id``."""
        self._reset_callbacks[int(slot_id)] = callback

    def is_quarantined(self, slot_id: int) -> bool:
        return int(slot_id) in self.quarantined_slots

    def _quarantine(self, slot_id: int, label: str, nan_count: int, inf_count: int) -> None:
        sid = int(slot_id)
        self.quarantined_slots.add(sid)
        self.fault_log.append(
            {
                "slot_id": sid,
                "label": label,
                "nan_count": nan_count,
                "inf_count": inf_count,
            }
        )

    def check_finite(self, slot_id: int, *tensors: np.ndarray, label: str = "") -> None:
        """Verify all tensors for ``slot_id`` contain only finite values."""
        sid = int(slot_id)
        total_nan = 0
        total_inf = 0
        for idx, t in enumerate(tensors):
            n_nan, n_inf = _count_nonfinite(t)
            total_nan += n_nan
            total_inf += n_inf
            if n_nan or n_inf:
                lbl = f"{label}[{idx}]" if label else f"tensor[{idx}]"
                self._quarantine(sid, lbl, total_nan, total_inf)
                raise NumericalFaultError(
                    f"Slot {sid} quarantined: non-finite values in {lbl} "
                    f"(nan={n_nan}, inf={n_inf})"
                )

    def park_prefix(
        self,
        cache: XenoPrefixKVCache,
        slot_id: int,
        token_ids: Sequence[int] | np.ndarray,
        k_blocks: Sequence[np.ndarray],
        v_blocks: Sequence[np.ndarray],
        conv_states: Optional[Sequence[Optional[np.ndarray]]] = None,
        salt: bytes = b"",
    ) -> Dict[str, Any]:
        """Validate and transactionally park prefix blocks into ``cache``.

        Quarantined or non-finite inputs are blocked before any cache mutation.
        """
        sid = int(slot_id)
        if self.is_quarantined(sid):
            raise NumericalFaultError(
                f"Slot {sid} is quarantined; parking into XenoPrefixKVCache is blocked"
            )

        self.check_finite(sid, *k_blocks, label="k_blocks")
        self.check_finite(sid, *v_blocks, label="v_blocks")
        if conv_states is not None:
            non_none_conv = [c for c in conv_states if c is not None]
            if non_none_conv:
                self.check_finite(sid, *non_none_conv, label="conv_states")

        tx_id = cache.begin_tx()
        try:
            res = cache.insert_prefix_tx(
                tx_id,
                token_ids,
                k_blocks,
                v_blocks,
                conv_states=conv_states,
                salt=salt,
            )
            cache.commit_tx(tx_id)
            return res
        except Exception:
            cache.rollback_tx(tx_id)
            raise

    def fetch_shared_prefix(
        self,
        cache: XenoPrefixKVCache,
        slot_id: int,
        token_ids: Sequence[int] | np.ndarray,
        salt: bytes = b"",
        verify_hash: bool = True,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Dict[str, Any]]:
        """Guard shared prefix fetch so quarantined slots cannot consume or propagate faults."""
        sid = int(slot_id)
        if self.is_quarantined(sid):
            raise NumericalFaultError(
                f"Slot {sid} is quarantined; shared prefix fetch is blocked"
            )
        k_cat, v_cat, last_conv, info = cache.fetch_prefix(
            token_ids, salt=salt, verify_hash=verify_hash
        )
        if k_cat is not None:
            self.check_finite(sid, k_cat, label="fetched_k")
        if v_cat is not None:
            self.check_finite(sid, v_cat, label="fetched_v")
        if last_conv is not None:
            self.check_finite(sid, last_conv, label="fetched_conv")
        return k_cat, v_cat, last_conv, info

    def reset_slot(
        self,
        slot_id: int,
        slot_states: Optional[Dict[int, Any]] = None,
    ) -> None:
        """Reset ONLY the faulted slot, keeping all healthy slots intact."""
        sid = int(slot_id)
        self.quarantined_slots.discard(sid)
        if slot_states is not None and sid in slot_states:
            state = slot_states[sid]
            if hasattr(state, "reset") and callable(state.reset):
                state.reset()
            else:
                slot_states.pop(sid, None)
        cb = self._reset_callbacks.get(sid)
        if cb is not None:
            cb()


# ---------------------------------------------------------------------------
# 7. C-Canonical v2 Parity APIs (matching core/xeno_ds41_jewels.h bit-exact)
# ---------------------------------------------------------------------------


def int8_split_nibble_v2(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """C-canonical split matching ``xeno_int8_split_nibble``: ``8 * hi4_q + lo4_q == x``."""
    arr = np.asarray(x, dtype=np.int8)
    u = np.bitwise_xor(arr.view(np.uint8), np.uint8(0x80)).astype(np.int32)
    hi4_q = (2 * (u >> 4) - 15).astype(np.int8)
    lo4_q = ((u & 0x0F) - 8).astype(np.int8)
    return hi4_q, lo4_q


def int8_join_nibble_v2(hi4_q: np.ndarray, lo4_q: np.ndarray) -> np.ndarray:
    """Inverse of :func:`int8_split_nibble_v2`, matching ``xeno_int8_join_nibble``."""
    hi = np.asarray(hi4_q, dtype=np.int32)
    lo = np.asarray(lo4_q, dtype=np.int32)
    return (8 * hi + lo).astype(np.int8)


def _clamp_f64_c(x: float, lo: float, hi: float) -> float:
    if not math.isfinite(x):
        return lo
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def dinkelbach_plan_k_fork_v2(
    p_primary: Sequence[float],
    p_second: Optional[Sequence[float]] = None,
    step_cost_ms: Optional[Sequence[float]] = None,
) -> Tuple[int, int, float]:
    """C-canonical 1-row fork Dinkelbach planner matching ``xeno_dinkelbach_plan_k_fork``."""
    k_max = len(p_primary)
    if k_max == 0:
        return 0, -1, 0.0
    best_k = 1
    best_fork = -1
    lam = 0.0
    for _ in range(32):
        cand_k = 1
        cand_fork = -1
        cand_gain = 1.0
        cand_cost = 1.0
        best_obj = -1e300
        surv_prev = 1.0
        chain_exp = 1.0
        best_fork_gain = 0.0
        best_fork_idx = -1
        for m in range(1, k_max + 1):
            d = m - 1
            p1 = _clamp_f64_c(float(p_primary[d]), 0.0, 1.0)
            surv_cur = surv_prev * p1
            cost = 1.0 + 0.05 * float(m)
            if step_cost_ms is not None:
                c = float(step_cost_ms[d])
                cost = c if (math.isfinite(c) and c > 0.0) else 1.0
            gain_chain = chain_exp + surv_cur
            obj_chain = gain_chain - lam * cost
            if obj_chain > best_obj + 1e-15:
                best_obj = obj_chain
                cand_k = m
                cand_fork = -1
                cand_gain = gain_chain
                cand_cost = cost
            if m >= 2 and best_fork_idx >= 0 and best_fork_gain > 0.0:
                gain_fork = chain_exp + best_fork_gain
                obj_fork = gain_fork - lam * cost
                if obj_fork > best_obj + 1e-15:
                    best_obj = obj_fork
                    cand_k = m
                    cand_fork = best_fork_idx
                    cand_gain = gain_fork
                    cand_cost = cost
            if p_second is not None:
                p2 = _clamp_f64_c(float(p_second[d]), 0.0, 1.0 - p1)
                fg = surv_prev * p2
                if fg > best_fork_gain:
                    best_fork_gain = fg
                    best_fork_idx = d
            chain_exp += surv_cur
            surv_prev = surv_cur
        next_lam = cand_gain / cand_cost
        best_k = cand_k
        best_fork = cand_fork
        if abs(best_obj) <= 1e-12 or abs(next_lam - lam) <= 1e-12:
            lam = next_lam
            break
        lam = next_lam
    return best_k, best_fork, lam


def moe_tetris_alloc_v2(
    masks: Sequence[int],
    surv: np.ndarray,
    n_seqs: int,
    n_depths: int,
    budget: int,
    marginal_weight: float,
) -> Tuple[int, np.ndarray, int]:
    """C-canonical prefix-closed MoE-TETRIS allocator matching ``xeno_moe_tetris_alloc``."""
    full_384 = (1 << 384) - 1
    out_selected = np.zeros((n_seqs, n_depths), dtype=np.uint8)
    if n_seqs == 0 or n_depths == 0 or budget == 0:
        return 0, out_selected, 0
    w = float(np.float32(marginal_weight)) if (math.isfinite(marginal_weight) and marginal_weight > 0.0) else 0.0
    surv_f32 = np.asarray(surv, dtype=np.float32).reshape(n_seqs, n_depths)
    u = 0
    total_selected = 0
    for d in range(n_depths):
        if total_selected >= budget:
            break
        while total_selected < budget:
            best_b = -1
            best_score = np.float32(0.0)
            for b in range(n_seqs):
                if out_selected[b, d]:
                    continue
                if d > 0 and not out_selected[b, d - 1]:
                    continue
                s = np.float32(surv_f32[b, d])
                if not math.isfinite(float(s)) or float(s) <= 0.0:
                    continue
                m = int(masks[b * n_depths + d]) & full_384
                marg = (m & ~u).bit_count()
                denom = np.float32(np.float32(1.0) + np.float32(np.float32(w) * np.float32(marg)))
                score = np.float32(s / denom)
                if best_b < 0 or float(score) > float(best_score):
                    best_score = score
                    best_b = b
            if best_b < 0:
                break
            out_selected[best_b, d] = np.uint8(1)
            u |= int(masks[best_b * n_depths + d]) & full_384
            total_selected += 1
    return total_selected, out_selected, u
