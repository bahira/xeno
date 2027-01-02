# SPDX-License-Identifier: MIT
"""Zero-PyTorch parametric Affine & Non-Convex Quadratic Dinkelbach engine.

Mirrors ``core/xeno_dinkelbach_quad.h`` using pure NumPy + Python stdlib so
``import xeno_py`` stays strictly PyTorch-free.

Modes:
  1. Affine fractional maximization:
       max_{i in [0, N)} (<a, x_i> + c0) / (<b, x_i> + d0)
     Certified positivity check (rejects any non-positive denominator with
     error code ``DINK_ERR_NONPOS_DENOM = -3``) and Dual AABB ∩ L2-Ball
     outward-rounded page pruning.

  2. Non-convex quadratic-denominator Dinkelbach:
       max_{i in [0, N)} (<a, x_i> + c0) / (||M x_i||_2^2 + d0)
     Supports ``M is None`` (identity ``r = D, M = I``) or general dense /
     diagonal ``M`` in ``R^{r x D}`` using outward-rounded spectral-ball bounds
     intersected with interval AABB bounds (automatic Frobenius upper bound
     ``||M||_2 <= ||M||_F`` when ``sigma_max_hint <= 0``). Handles
     ``lambda < 0`` soundly by switching to ``UB_quad(p)`` for
     ``-lambda * denom``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Tuple

import numpy as np

DINK_OK = 0
DINK_ERR_INVALID_ARG = -1
DINK_ERR_OOM = -2
DINK_ERR_NONPOS_DENOM = -3

_EPS_UNIT_F64 = 2.2204460492503131e-16


class DinkelbachError(ValueError):
    """Error raised by Dinkelbach index build or solve routines."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


def _slack_for_dim(d: int) -> float:
    s = (float(d) + 8.0) * (4.0 * _EPS_UNIT_F64)
    return min(s, 1e-3)


def _check_finite_1d(arr, name: str, expected_len: Optional[int] = None) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64)
    if out.ndim != 1:
        raise DinkelbachError(DINK_ERR_INVALID_ARG, f"{name} must be 1D, got shape {out.shape}")
    if expected_len is not None and out.shape[0] != expected_len:
        raise DinkelbachError(
            DINK_ERR_INVALID_ARG,
            f"{name} length {out.shape[0]} != expected {expected_len}",
        )
    if not np.all(np.isfinite(out)):
        raise DinkelbachError(DINK_ERR_INVALID_ARG, f"{name} contains non-finite values")
    return out


def _check_scalar(val: float, name: str) -> float:
    fval = float(val)
    if not math.isfinite(fval):
        raise DinkelbachError(DINK_ERR_INVALID_ARG, f"{name} must be finite")
    return fval


@dataclass(frozen=True)
class DinkelbachResult:
    """Result and certification stats returned by Dinkelbach solvers."""

    best_idx: int
    lambda_star: float
    iters: int
    pages_opened: int
    pages_total: int
    items_evaluated: int
    bound_violations: int


class DinkelbachIndex:
    """Reusable Dual AABB ∩ L2-Ball page index over ``N`` items in ``R^D``."""

    def __init__(self, keys: np.ndarray, page_size: int = 64) -> None:
        arr = np.asarray(keys, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
            raise DinkelbachError(
                DINK_ERR_INVALID_ARG,
                f"keys must be non-empty 2D array, got shape {arr.shape}",
            )
        if page_size <= 0:
            raise DinkelbachError(DINK_ERR_INVALID_ARG, "page_size must be > 0")
        if not np.all(np.isfinite(arr)):
            raise DinkelbachError(DINK_ERR_INVALID_ARG, "keys contains non-finite values")

        self.keys = np.ascontiguousarray(arr, dtype=np.float32)
        self.n, self.d = self.keys.shape
        self.page_size = int(page_size)
        self.n_pages = (self.n - 1) // self.page_size + 1

        eps_d = _slack_for_dim(self.d)

        self.page_start = np.empty(self.n_pages, dtype=np.int64)
        self.page_len = np.empty(self.n_pages, dtype=np.int64)
        self.k_min = np.empty((self.n_pages, self.d), dtype=np.float32)
        self.k_max = np.empty((self.n_pages, self.d), dtype=np.float32)
        self.k_cen = np.empty((self.n_pages, self.d), dtype=np.float32)
        self.k_rad = np.empty(self.n_pages, dtype=np.float64)
        self.norm2_min = np.empty(self.n_pages, dtype=np.float64)
        self.norm2_max = np.empty(self.n_pages, dtype=np.float64)

        for p in range(self.n_pages):
            start = p * self.page_size
            end = min(start + self.page_size, self.n)
            self.page_start[p] = start
            self.page_len[p] = end - start

            block = self.keys[start:end]
            p_min = np.min(block, axis=0)
            p_max = np.max(block, axis=0)
            p_cen = (0.5 * (p_min.astype(np.float64) + p_max.astype(np.float64))).astype(np.float32)

            self.k_min[p] = p_min
            self.k_max[p] = p_max
            self.k_cen[p] = p_cen

            block64 = block.astype(np.float64)
            diff = block64 - p_cen.astype(np.float64)
            max_r2 = float(np.max(np.sum(diff * diff, axis=1)))
            rad_hi = math.sqrt(max_r2) * (1.0 + eps_d)
            self.k_rad[p] = rad_hi if math.isfinite(rad_hi) else float("inf")

            n2 = np.sum(block64 * block64, axis=1)
            n2_lo = max(0.0, float(np.min(n2)) * (1.0 - eps_d))
            n2_hi = float(np.max(n2)) * (1.0 + eps_d)
            self.norm2_min[p] = n2_lo
            self.norm2_max[p] = n2_hi if math.isfinite(n2_hi) else float("inf")

    def affine_page_bounds(self, w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute certified Dual AABB ∩ L2-Ball linear bounds ``(LB, UB)`` for all pages."""
        wv = _check_finite_1d(w, "w", self.d)
        eps_d = _slack_for_dim(self.d)

        mn = self.k_min.astype(np.float64)
        mx = self.k_max.astype(np.float64)
        cn = self.k_cen.astype(np.float64)

        neg = wv < 0.0
        hi_x = np.where(neg, mn, mx)
        lo_x = np.where(neg, mx, mn)

        p_hi = hi_x * wv
        p_lo = lo_x * wv
        p_cn = cn * wv

        ub_box = np.sum(p_hi, axis=1)
        lb_box = np.sum(p_lo, axis=1)
        dot_c = np.sum(p_cn, axis=1)
        err_b = eps_d * np.sum(np.maximum(np.abs(p_hi), np.abs(p_lo)), axis=1)
        err_c = eps_d * np.sum(np.abs(p_cn), axis=1)

        wn_hi = math.sqrt(float(np.sum(wv * wv))) * (1.0 + eps_d)
        ball_r = wn_hi * self.k_rad * (1.0 + 4.0 * _EPS_UNIT_F64)

        ub_box_s = ub_box + err_b
        lb_box_s = lb_box - err_b
        ub_bal_s = dot_c + ball_r + err_c
        lb_bal_s = dot_c - ball_r - err_c

        ub_out = np.minimum(ub_box_s, ub_bal_s)
        lb_out = np.maximum(lb_box_s, lb_bal_s)
        return lb_out, ub_out

    def build_quad_bounds(
        self,
        M: Optional[np.ndarray] = None,
        sigma_max_hint: float = 0.0,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], float]:
        """Compute certified outward-rounded ``(LB_quad, UB_quad, M_f64, sigma_ub)``."""
        sh = _check_scalar(sigma_max_hint, "sigma_max_hint")
        if sh < 0.0:
            raise DinkelbachError(DINK_ERR_INVALID_ARG, "sigma_max_hint must be >= 0")

        if M is None:
            return self.norm2_min.copy(), self.norm2_max.copy(), None, 1.0

        mat = np.asarray(M, dtype=np.float64)
        if mat.ndim != 2 or mat.shape[0] == 0 or mat.shape[1] != self.d:
            raise DinkelbachError(
                DINK_ERR_INVALID_ARG,
                f"M must have shape (r, {self.d}) with r > 0, got {mat.shape}",
            )
        if not np.all(np.isfinite(mat)):
            raise DinkelbachError(DINK_ERR_INVALID_ARG, "M contains non-finite values")
        mat = np.ascontiguousarray(mat, dtype=np.float64)
        r = mat.shape[0]

        eps_d = _slack_for_dim(self.d)
        eps_r = _slack_for_dim(r)
        eps_m = _slack_for_dim(max(self.d, r)) + 4.0 * _EPS_UNIT_F64

        if sh > 0.0:
            sigma_ub = sh * (1.0 + eps_m)
        else:
            frob = math.sqrt(float(np.sum(mat * mat)))
            sigma_ub = frob * (1.0 + eps_m)

        mn = self.k_min.astype(np.float64)  # [P, D]
        mx = self.k_max.astype(np.float64)  # [P, D]
        cn = self.k_cen.astype(np.float64)  # [P, D]

        # Spectral-ball bounds from M c_p and sigma_ub * R_p.
        mc = cn @ mat.T  # [P, r]
        abs_mc_err = eps_d * (np.abs(cn) @ np.abs(mat).T)  # [P, r]
        mc_norm = np.sqrt(np.sum(mc * mc, axis=1))
        err_mc = np.sqrt(np.sum(abs_mc_err * abs_mc_err, axis=1)) + eps_r * mc_norm
        rad_y = sigma_ub * self.k_rad * (1.0 + 4.0 * _EPS_UNIT_F64)
        mc_lo = np.maximum(0.0, mc_norm - err_mc - rad_y)
        mc_hi = mc_norm + err_mc + rad_y
        lb_ball_q = np.maximum(0.0, (mc_lo * mc_lo) * (1.0 - eps_r))
        ub_ball_q = (mc_hi * mc_hi) * (1.0 + eps_r)

        # Interval AABB bounds on y = M x.
        m_pos = np.maximum(mat, 0.0)
        m_neg = np.minimum(mat, 0.0)
        y_lo = mn @ m_pos.T + mx @ m_neg.T
        y_hi = mx @ m_pos.T + mn @ m_neg.T
        abs_max_x = np.maximum(np.abs(mn), np.abs(mx))
        err_b = eps_d * (abs_max_x @ np.abs(mat).T)
        lo_s = y_lo - err_b
        hi_s = y_hi + err_b

        min_abs = np.where(lo_s > 0.0, lo_s, np.where(hi_s < 0.0, -hi_s, 0.0))
        max_abs = np.maximum(np.abs(lo_s), np.abs(hi_s))
        lb_box_q = np.maximum(0.0, np.sum(min_abs * min_abs, axis=1) * (1.0 - eps_r))
        ub_box_q = np.sum(max_abs * max_abs, axis=1) * (1.0 + eps_r)

        lb_final = np.maximum(0.0, np.maximum(lb_ball_q, lb_box_q))
        ub_final = np.minimum(ub_ball_q, ub_box_q)
        bad = ub_final < lb_final
        if np.any(bad):
            lb_final = np.where(bad, lb_box_q, lb_final)
            ub_final = np.where(bad, ub_box_q, ub_final)
        return lb_final, ub_final, mat, sigma_ub

    def solve_affine(
        self,
        a: np.ndarray,
        c0: float,
        b: np.ndarray,
        d0: float,
        eps_tol: float = 0.0,
        eps_margin: float = 1e-12,
        max_iters: int = 64,
    ) -> DinkelbachResult:
        """Certified affine fractional maximization ``max_i (<a,x_i>+c0)/(<b,x_i>+d0)``."""
        av = _check_finite_1d(a, "a", self.d)
        bv = _check_finite_1d(b, "b", self.d)
        c0f = _check_scalar(c0, "c0")
        d0f = _check_scalar(d0, "d0")
        tol = max(0.0, _check_scalar(eps_tol, "eps_tol"))
        margin = _check_scalar(eps_margin, "eps_margin")
        if margin < 0.0:
            raise DinkelbachError(DINK_ERR_INVALID_ARG, "eps_margin must be >= 0")
        iters_cap = 64 if max_iters <= 0 else int(max_iters)

        eps_d = _slack_for_dim(self.d)
        lb_b, _ = self.affine_page_bounds(bv)

        # Positivity certificate over every page/item.
        for p in range(self.n_pages):
            den_lb = d0f + float(lb_b[p])
            den_err = eps_d * (abs(d0f) + abs(float(lb_b[p])))
            if den_lb - den_err > 0.0:
                continue
            s = int(self.page_start[p])
            e = s + int(self.page_len[p])
            dens = self.keys[s:e].astype(np.float64) @ bv + d0f
            if not np.all(np.isfinite(dens)) or np.any(dens <= 0.0):
                raise DinkelbachError(
                    DINK_ERR_NONPOS_DENOM,
                    "Non-positive or non-finite denominator encountered (code -3)",
                )

        # Seed lambda_0 from deterministic exact sample.
        seed_ids = [0, self.n // 4, self.n // 2, (self.n // 4) * 3, self.n - 1]
        best_idx = 0
        lam = -float("inf")
        for idx0 in seed_ids:
            x0 = self.keys[idx0].astype(np.float64)
            num0 = float(np.dot(av, x0)) + c0f
            den0 = float(np.dot(bv, x0)) + d0f
            if not math.isfinite(den0) or den0 <= 0.0:
                raise DinkelbachError(
                    DINK_ERR_NONPOS_DENOM,
                    "Non-positive or non-finite denominator encountered (code -3)",
                )
            r0 = num0 / den0
            if r0 > lam:
                lam = r0
                best_idx = idx0

        pages_opened = 0
        items_eval = 0
        violations = 0
        iters = 0

        for it in range(iters_cap):
            iters = it + 1
            w = av - lam * bv
            offset = c0f - lam * d0f
            _, ub_w = self.affine_page_bounds(w)
            ej = 4.0 * _EPS_UNIT_F64 * (np.abs(av) + np.abs(lam * bv))
            err_form_w_norm = math.sqrt(float(np.sum(ej * ej)))
            err_off = 4.0 * _EPS_UNIT_F64 * (abs(c0f) + abs(lam * d0f))

            best_f = 0.0
            cand_idx = best_idx
            cand_ratio = lam

            for p in range(self.n_pages):
                ub_wp = float(ub_w[p])
                err_w_p = err_form_w_norm * math.sqrt(float(self.norm2_max[p]))
                ub_f = ub_wp + offset + err_off + err_w_p + 4.0 * _EPS_UNIT_F64 * (
                    abs(ub_wp) + abs(offset)
                )
                if not math.isfinite(ub_f):
                    ub_f = float("inf")
                if ub_f <= best_f - margin:
                    continue

                pages_opened += 1
                s = int(self.page_start[p])
                length = int(self.page_len[p])
                block = self.keys[s : s + length].astype(np.float64)
                nums = block @ av + c0f
                dens = block @ bv + d0f
                items_eval += length
                if not np.all(np.isfinite(dens)) or np.any(dens <= 0.0):
                    raise DinkelbachError(
                        DINK_ERR_NONPOS_DENOM,
                        "Non-positive or non-finite denominator encountered (code -3)",
                    )
                fvals = nums - lam * dens
                check_slacks = 8.0 * _EPS_UNIT_F64 * (np.abs(nums) + np.abs(lam * dens) + 1.0)
                violations += int(np.sum(fvals > ub_f + check_slacks))

                ratios = nums / dens
                max_pos = int(np.argmax(ratios))
                max_rat = float(ratios[max_pos])
                max_id = s + max_pos
                if max_rat > cand_ratio or (max_rat == cand_ratio and max_id < cand_idx):
                    cand_ratio = max_rat
                    cand_idx = max_id
                f_max = float(np.max(fvals))
                if f_max > best_f:
                    best_f = f_max

            advanced = False
            if cand_ratio > lam:
                lam = cand_ratio
                best_idx = cand_idx
                advanced = True
            if (not advanced) or best_f <= tol:
                break

        return DinkelbachResult(
            best_idx=best_idx,
            lambda_star=lam,
            iters=iters,
            pages_opened=pages_opened,
            pages_total=self.n_pages,
            items_evaluated=items_eval,
            bound_violations=violations,
        )

    def solve_quadratic(
        self,
        a: np.ndarray,
        c0: float,
        d0: float,
        M: Optional[np.ndarray] = None,
        sigma_max_hint: float = 0.0,
        eps_tol: float = 0.0,
        eps_margin: float = 1e-12,
        max_iters: int = 64,
    ) -> DinkelbachResult:
        """Certified quadratic-denominator maximization ``max_i (<a,x_i>+c0)/(||M x_i||_2^2+d0)``."""
        av = _check_finite_1d(a, "a", self.d)
        c0f = _check_scalar(c0, "c0")
        d0f = _check_scalar(d0, "d0")
        tol = max(0.0, _check_scalar(eps_tol, "eps_tol"))
        margin = _check_scalar(eps_margin, "eps_margin")
        if margin < 0.0:
            raise DinkelbachError(DINK_ERR_INVALID_ARG, "eps_margin must be >= 0")
        iters_cap = 64 if max_iters <= 0 else int(max_iters)

        lb_quad, ub_quad, mat, _ = self.build_quad_bounds(M=M, sigma_max_hint=sigma_max_hint)
        r_eff = self.d if mat is None else mat.shape[0]
        eps_q = _slack_for_dim(max(self.d, r_eff))

        # Positivity certificate.
        for p in range(self.n_pages):
            lb_q = float(lb_quad[p])
            den_lb = d0f + lb_q
            den_err = eps_q * (abs(d0f) + abs(lb_q))
            if den_lb - den_err > 0.0:
                continue
            s = int(self.page_start[p])
            e = s + int(self.page_len[p])
            blk = self.keys[s:e].astype(np.float64)
            y = blk if mat is None else (blk @ mat.T)
            dens = np.sum(y * y, axis=1) + d0f
            if not np.all(np.isfinite(dens)) or np.any(dens <= 0.0):
                raise DinkelbachError(
                    DINK_ERR_NONPOS_DENOM,
                    "Non-positive or non-finite denominator encountered (code -3)",
                )

        # Precompute UB_page(a) once.
        _, ub_lin = self.affine_page_bounds(av)

        # Seed lambda_0 from exact deterministic sample.
        seed_ids = [0, self.n // 4, self.n // 2, (self.n // 4) * 3, self.n - 1]
        best_idx = 0
        lam = -float("inf")
        for idx0 in seed_ids:
            x0 = self.keys[idx0].astype(np.float64)
            num0 = float(np.dot(av, x0)) + c0f
            y0 = x0 if mat is None else (mat @ x0)
            den0 = float(np.dot(y0, y0)) + d0f
            if not math.isfinite(den0) or den0 <= 0.0:
                raise DinkelbachError(
                    DINK_ERR_NONPOS_DENOM,
                    "Non-positive or non-finite denominator encountered (code -3)",
                )
            r0 = num0 / den0
            if r0 > lam:
                lam = r0
                best_idx = idx0

        pages_opened = 0
        items_eval = 0
        violations = 0
        iters = 0

        for it in range(iters_cap):
            iters = it + 1
            best_f = 0.0
            cand_idx = best_idx
            cand_ratio = lam
            lam_d0 = lam * d0f

            for p in range(self.n_pages):
                lb_q = float(lb_quad[p])
                ub_q = float(ub_quad[p])
                neg_lam_q_ub = (-lam * lb_q) if lam >= 0.0 else (-lam * ub_q)
                ub_a = float(ub_lin[p])
                err_f = 8.0 * _EPS_UNIT_F64 * (
                    abs(ub_a) + abs(c0f) + abs(lam_d0) + abs(neg_lam_q_ub)
                )
                ub_f = ub_a + c0f - lam_d0 + neg_lam_q_ub + err_f
                if not math.isfinite(ub_f):
                    ub_f = float("inf")
                if ub_f <= best_f - margin:
                    continue

                pages_opened += 1
                s = int(self.page_start[p])
                length = int(self.page_len[p])
                blk = self.keys[s : s + length].astype(np.float64)
                nums = blk @ av + c0f
                y = blk if mat is None else (blk @ mat.T)
                dens = np.sum(y * y, axis=1) + d0f
                items_eval += length
                if not np.all(np.isfinite(dens)) or np.any(dens <= 0.0):
                    raise DinkelbachError(
                        DINK_ERR_NONPOS_DENOM,
                        "Non-positive or non-finite denominator encountered (code -3)",
                    )
                fvals = nums - lam * dens
                check_slacks = 8.0 * _EPS_UNIT_F64 * (np.abs(nums) + np.abs(lam * dens) + 1.0)
                violations += int(np.sum(fvals > ub_f + check_slacks))

                ratios = nums / dens
                max_pos = int(np.argmax(ratios))
                max_rat = float(ratios[max_pos])
                max_id = s + max_pos
                if max_rat > cand_ratio or (max_rat == cand_ratio and max_id < cand_idx):
                    cand_ratio = max_rat
                    cand_idx = max_id
                f_max = float(np.max(fvals))
                if f_max > best_f:
                    best_f = f_max

            advanced = False
            if cand_ratio > lam:
                lam = cand_ratio
                best_idx = cand_idx
                advanced = True
            if (not advanced) or best_f <= tol:
                break

        return DinkelbachResult(
            best_idx=best_idx,
            lambda_star=lam,
            iters=iters,
            pages_opened=pages_opened,
            pages_total=self.n_pages,
            items_evaluated=items_eval,
            bound_violations=violations,
        )


def solve_affine_dinkelbach(
    keys: np.ndarray,
    a: np.ndarray,
    c0: float,
    b: np.ndarray,
    d0: float,
    page_size: int = 64,
    eps_tol: float = 0.0,
    eps_margin: float = 1e-12,
    max_iters: int = 64,
) -> DinkelbachResult:
    """Convenience wrapper building a ``DinkelbachIndex`` and solving Mode 1."""
    idx = DinkelbachIndex(keys, page_size=page_size)
    return idx.solve_affine(
        a=a,
        c0=c0,
        b=b,
        d0=d0,
        eps_tol=eps_tol,
        eps_margin=eps_margin,
        max_iters=max_iters,
    )


def solve_quadratic_dinkelbach(
    keys: np.ndarray,
    a: np.ndarray,
    c0: float,
    d0: float,
    M: Optional[np.ndarray] = None,
    sigma_max_hint: float = 0.0,
    page_size: int = 64,
    eps_tol: float = 0.0,
    eps_margin: float = 1e-12,
    max_iters: int = 64,
) -> DinkelbachResult:
    """Convenience wrapper building a ``DinkelbachIndex`` and solving Mode 2."""
    idx = DinkelbachIndex(keys, page_size=page_size)
    return idx.solve_quadratic(
        a=a,
        c0=c0,
        d0=d0,
        M=M,
        sigma_max_hint=sigma_max_hint,
        eps_tol=eps_tol,
        eps_margin=eps_margin,
        max_iters=max_iters,
    )


__all__ = [
    "DINK_OK",
    "DINK_ERR_INVALID_ARG",
    "DINK_ERR_OOM",
    "DINK_ERR_NONPOS_DENOM",
    "DinkelbachError",
    "DinkelbachIndex",
    "DinkelbachResult",
    "solve_affine_dinkelbach",
    "solve_quadratic_dinkelbach",
]
