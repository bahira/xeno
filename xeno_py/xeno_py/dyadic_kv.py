"""Zero-PyTorch Python reference for XENO Dyadic-KV.

Pure stdlib + optional numpy (zero PyTorch at import). Matches core/xeno_dyadic_kv.h:
- Exact RoPE R(p) apply/derotate (k_j^(0) = R(-j) k_j, q_t^(0) = R(-t) q_t)
- Uniform scalar quantizer Q_nu (constant-vector safe) + outer Pi_B mask
- Partition H_t, C_t, GQA max-pool block selection B_t, compacted pos map p_tilde_t
- Online binary-carry dyadic merge forest M_t + inclusion-exclusion M_t (-) U_t
- Certified Upgrade 1: Pre-RoPE Pi_B-split sound block upper bound UB_block(q_t, b)
- Certified Upgrade 2: Tightened AABB-arc / SO(2)-invariant UB_b & certified /
  REM-certified cumulant gates g_b (GateMode.CERTIFIED=2, GateMode.REM_CERTIFIED=3)
- Opt-in GateMode.REM_COV1=4: O(d) RoPE sinc-attenuated mean logit (delta_b=0,
  guarded <= UB_b) + exact-IE diagonal Stein cross-moment sum_kv[i] clipped to
  bucket-level [v_min, v_max]
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
import math
from typing import Dict, List, Optional, Sequence, Tuple

try:  # optional acceleration / interop; never imports torch
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None  # type: ignore


Vector = List[float]


class GateMode(IntEnum):
    OFF = 0
    ALWAYS = 1
    CERTIFIED = 2
    REM_CERTIFIED = 3
    REM_COV1 = 4


def _sinc_rad(x: float) -> float:
    return math.sin(x) / x if abs(x) > 1e-12 else 1.0


def _to_float_list(x: Sequence[float]) -> Vector:
    if np is not None and isinstance(x, np.ndarray):
        return [float(v) for v in x.tolist()]
    return [float(v) for v in x]


def _check_finite(x: Sequence[float], name: str) -> None:
    for v in x:
        if not math.isfinite(v):
            raise ValueError(f"Non-finite value in {name}: {v}")


def _outward_up(x: float) -> float:
    return x + abs(x) * 1e-12 + 1e-12 if math.isfinite(x) else x


def _outward_down(x: float) -> float:
    return x - abs(x) * 1e-12 - 1e-12 if math.isfinite(x) else x


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def vec_norm(x: Sequence[float]) -> float:
    return math.sqrt(sum(v * v for v in x))


def vec_add(a: Sequence[float], b: Sequence[float]) -> Vector:
    return [x + y for x, y in zip(a, b)]


def vec_sq(a: Sequence[float]) -> Vector:
    return [x * x for x in a]


def make_rope_freqs(d: int, base: float = 10000.0) -> List[float]:
    if d <= 0 or d % 2 != 0:
        raise ValueError(f"d must be a positive even integer, got {d}")
    if not (base > 0.0) or not math.isfinite(base):
        raise ValueError(f"rope_base must be finite and > 0, got {base}")
    return [base ** (-2.0 * m / d) for m in range(d // 2)]


def apply_rope(x: Sequence[float], pos: float, theta: Sequence[float]) -> Vector:
    """Apply R(pos) in SO(d) to interleaved 2D pairs."""
    out = [0.0] * len(x)
    for m, th in enumerate(theta):
        ang = pos * th
        c = math.cos(ang)
        s = math.sin(ang)
        i = 2 * m
        x0 = x[i]
        x1 = x[i + 1]
        out[i] = c * x0 - s * x1
        out[i + 1] = s * x0 + c * x1
    return out


def make_pi_b_mask(theta: Sequence[float], B: int) -> List[bool]:
    """Pair mask: 1[|theta_m| * (B - 1) < pi / 2]."""
    if B < 1:
        raise ValueError(f"B must be >= 1, got {B}")
    thresh = math.pi / 2.0
    return [(abs(th) * (B - 1)) < thresh for th in theta]


def project_pi_b(x: Sequence[float], pair_mask: Sequence[bool]) -> Vector:
    out = [0.0] * len(x)
    for m, keep in enumerate(pair_mask):
        if keep:
            i = 2 * m
            out[i] = x[i]
            out[i + 1] = x[i + 1]
    return out


def quantize_uniform(x: Sequence[float], nu: int) -> Vector:
    """Uniform scalar quantizer Q_nu (constant-vector safe when x_+ == x_-)."""
    if nu <= 0 or nu > 16:
        raise ValueError(f"nu must be in [1, 16], got {nu}")
    if not x:
        return []
    x_min = min(x)
    x_max = max(x)
    if x_max == x_min:
        return list(x)
    levels = (1 << nu) - 1
    delta = (x_max - x_min) / levels
    out = [0.0] * len(x)
    for i, val in enumerate(x):
        q = math.floor((val - x_min) / delta + 0.5)
        if q < 0:
            q = 0
        elif q > levels:
            q = levels
        out[i] = delta * q + x_min
    return out


@dataclass(frozen=True)
class Partition:
    t: int
    S: int
    B: int
    W_B: int
    b_t: int
    s_t: int
    hot_indices: List[int]
    cold_blocks: List[Tuple[int, int]]


def compute_partition(t: int, S: int, B: int, W_B: int) -> Partition:
    if t < 0 or S < 0 or B <= 0 or W_B <= 0:
        raise ValueError(f"Invalid partition args: t={t}, S={S}, B={B}, W_B={W_B}")
    q_blk = (max(0, t - S) // B) + 1
    b_t = q_blk - min(q_blk, W_B)
    s_t = S + b_t * B
    hot_sink = list(range(0, min(S, t + 1)))
    hot_local = list(range(s_t, t + 1)) if s_t <= t else []
    cold_blocks = [(S + n * B, S + (n + 1) * B) for n in range(b_t)]
    return Partition(
        t=t,
        S=S,
        B=B,
        W_B=W_B,
        b_t=b_t,
        s_t=s_t,
        hot_indices=hot_sink + hot_local,
        cold_blocks=cold_blocks,
    )


def build_compacted_pos_map(
    t: int,
    S: int,
    B: int,
    s_t: int,
    selected_blocks_sorted: Sequence[Tuple[int, int]],
) -> Dict[int, int]:
    pos_map: Dict[int, int] = {}
    for j in range(0, min(S, t + 1)):
        pos_map[j] = j
    for r, (b_start, b_end) in enumerate(selected_blocks_sorted):
        base_pos = S + r * B
        for j in range(b_start, b_end):
            pos_map[j] = base_pos + (j - b_start)
    if s_t <= t:
        local_base = S + len(selected_blocks_sorted) * B
        for j in range(s_t, t + 1):
            pos_map[j] = local_base + (j - s_t)
    return pos_map


def _max_sinusoid_arc(a: float, b: float, delta: float) -> float:
    R = math.sqrt(a * a + b * b)
    if R == 0.0:
        return 0.0
    gamma = math.atan2(b, a)
    if abs(gamma) <= delta:
        return R
    cd = math.cos(delta)
    sd = math.sin(delta)
    e1 = a * cd + b * sd
    e2 = a * cd - b * sd
    return e1 if e1 > e2 else e2


@dataclass
class BlockBound:
    start: int
    end: int
    desc: Vector
    r_pair_max: Vector
    low_aabb: Dict[int, Tuple[float, float, float, float]] = field(default_factory=dict)


@dataclass
class DyadicBucket:
    level: int
    start: int
    end: int
    m: int
    sum_k: Vector
    sum_v: Vector
    sum_p: float
    sum_k2: Vector
    r_pair_max: Vector
    k0_min: Vector = field(default_factory=list)
    k0_max: Vector = field(default_factory=list)
    sum_kv: Vector = field(default_factory=list)
    v_min: Vector = field(default_factory=list)
    v_max: Vector = field(default_factory=list)

    def merge_same_level(self, other: "DyadicBucket") -> "DyadicBucket":
        if self.level != other.level or self.end != other.start:
            raise ValueError("Cannot merge incompatible dyadic buckets")
        has_cov1 = bool(self.sum_kv and other.sum_kv)
        return DyadicBucket(
            level=self.level + 1,
            start=self.start,
            end=other.end,
            m=self.m + other.m,
            sum_k=vec_add(self.sum_k, other.sum_k),
            sum_v=vec_add(self.sum_v, other.sum_v),
            sum_p=self.sum_p + other.sum_p,
            sum_k2=vec_add(self.sum_k2, other.sum_k2),
            r_pair_max=[max(a, b) for a, b in zip(self.r_pair_max, other.r_pair_max)],
            k0_min=[min(a, b) for a, b in zip(self.k0_min, other.k0_min)] if (self.k0_min and other.k0_min) else [],
            k0_max=[max(a, b) for a, b in zip(self.k0_max, other.k0_max)] if (self.k0_max and other.k0_max) else [],
            sum_kv=vec_add(self.sum_kv, other.sum_kv) if has_cov1 else [],
            v_min=[min(a, b) for a, b in zip(self.v_min, other.v_min)] if has_cov1 else [],
            v_max=[max(a, b) for a, b in zip(self.v_max, other.v_max)] if has_cov1 else [],
        )


@dataclass
class ResidualBucket:
    level: int
    start: int
    end: int
    m: int
    k_bar: Vector
    v_bar: Vector
    p_bar: float
    raw_var: Vector
    var_pos: Vector
    min_raw_var: float
    mean_logit: float = 0.0
    delta_b: float = 0.0
    ub_b: float = 0.0
    gate: int = 0
    logit_no_m: float = 0.0


@dataclass
class StepResult:
    outputs: List[Vector]
    partition: Partition
    selected_blocks: List[Tuple[int, int]]
    block_scores: List[Tuple[Tuple[int, int], float]]
    block_ubs: Dict[Tuple[int, int], float]
    retrieved_indices: List[int]
    pos_map: Dict[int, int]
    forest_size: int
    residual_buckets: List[ResidualBucket]
    min_raw_var_global: float
    max_delta_b: float
    max_bucket_ub: float
    gates_active: int
    gates_blocked: int
    mass_total: int
    attended_entries: int


def exact_rope_attention(
    q_heads_t: Sequence[Sequence[float]],
    keys: Sequence[Sequence[float]],
    values: Sequence[Sequence[float]],
    t: int,
) -> List[Vector]:
    d = len(q_heads_t[0])
    inv_sqrt_d = 1.0 / math.sqrt(d)
    outputs: List[Vector] = []
    for q_t in q_heads_t:
        logits = [dot(q_t, keys[j]) * inv_sqrt_d for j in range(t + 1)]
        m_max = max(logits)
        weights = [math.exp(lg - m_max) for lg in logits]
        z = sum(weights)
        inv_z = 1.0 / z
        acc = [0.0] * d
        for w, vj in zip(weights, values[: t + 1]):
            alpha = w * inv_z
            for i in range(d):
                acc[i] += alpha * vj[i]
        outputs.append(acc)
    return outputs


@dataclass
class DyadicKVConfig:
    d: int
    S: int
    B: int
    W_B: int
    k: int
    theta: Optional[List[float]] = None
    rope_base: float = 10000.0
    use_quant: bool = True
    use_retrieval: bool = True
    use_memory: bool = True
    gate_mode: GateMode = GateMode.CERTIFIED
    subtract_quantized_mu: bool = False
    quant_bits_kv: int = 3
    quant_bits_desc: int = 4


class DyadicKVCache:
    """Online Dyadic-KV cache with Pi_B-split sound bounds & certified cumulant gate."""

    def __init__(self, cfg: DyadicKVConfig) -> None:
        if cfg.d <= 0 or cfg.d % 2 != 0:
            raise ValueError(f"d must be positive even, got {cfg.d}")
        if cfg.S < 0 or cfg.k < 0 or cfg.B <= 0 or cfg.W_B <= 0:
            raise ValueError(f"Invalid config: {cfg}")
        if cfg.gate_mode not in (
            GateMode.OFF,
            GateMode.ALWAYS,
            GateMode.CERTIFIED,
            GateMode.REM_CERTIFIED,
            GateMode.REM_COV1,
        ):
            raise ValueError(f"Invalid gate_mode: {cfg.gate_mode}")
        if not (1 <= cfg.quant_bits_kv <= 16) or not (1 <= cfg.quant_bits_desc <= 16):
            raise ValueError("quant_bits must be in [1, 16]")

        self.cfg = cfg
        self.theta = list(cfg.theta) if cfg.theta is not None else make_rope_freqs(cfg.d, cfg.rope_base)
        if len(self.theta) != cfg.d // 2:
            raise ValueError(f"Expected {cfg.d // 2} RoPE frequencies, got {len(self.theta)}")
        _check_finite(self.theta, "theta")
        self.pair_mask = make_pi_b_mask(self.theta, cfg.B)

        self.k0_exact: List[Vector] = []
        self.v_exact: List[Vector] = []
        self.k0_q: List[Vector] = []
        self.v_q: List[Vector] = []
        self.evicted_upto: int = cfg.S
        self.forest: List[DyadicBucket] = []
        self.blocks: Dict[Tuple[int, int], BlockBound] = {}
        self._last_t: int = -1

    def block_upper_bound(self, blk: BlockBound, q0_t: Sequence[float], t: int) -> float:
        """Certified Upgrade 1: UB_block(q_t, b) >= max_{j in b} <q_t, k_j> / sqrt(d)."""
        inv_sqrt_d = 1.0 / math.sqrt(self.cfg.d)
        j_mid = 0.5 * (blk.start + blk.end - 1)
        half_span = 0.5 * (blk.end - 1 - blk.start)
        ub_sum = 0.0
        for m, th in enumerate(self.theta):
            i = 2 * m
            q0r, q0i = q0_t[i], q0_t[i + 1]
            r_q = math.sqrt(q0r * q0r + q0i * q0i)
            r_k = blk.r_pair_max[m]
            pair_ub = r_q * r_k
            if m in blk.low_aabb and r_q > 0.0:
                lo0, hi0, lo1, hi1 = blk.low_aabb[m]
                delta = half_span * th
                ang = (t - j_mid) * th
                ca, sa = math.cos(ang), math.sin(ang)
                qt0 = ca * q0r - sa * q0i
                qt1 = sa * q0r + ca * q0i
                if delta == 0.0:
                    box_ub = (qt0 * hi0 if qt0 >= 0.0 else qt0 * lo0) + (
                        qt1 * hi1 if qt1 >= 0.0 else qt1 * lo1
                    )
                else:
                    box_ub = -math.inf
                    for v0, v1 in ((lo0, lo1), (lo0, hi1), (hi0, lo1), (hi0, hi1)):
                        a = qt0 * v0 + qt1 * v1
                        b = qt1 * v0 - qt0 * v1
                        cu = _max_sinusoid_arc(a, b, delta)
                        if cu > box_ub:
                            box_ub = cu
                if box_ub < pair_ub:
                    pair_ub = box_ub
            slack = (1e-11 + 1e-14 * (t * abs(th) + 1.0)) * r_q * (r_k + 1.0) + 1e-12
            ub_sum += pair_ub + slack
        ub = ub_sum * inv_sqrt_d
        return ub + abs(ub) * 1e-12 + 1e-12

    def bucket_upper_bound(self, bucket: DyadicBucket, q0_t: Sequence[float], t: int) -> float:
        """Certified Upgrade 2: Tightened AABB-arc intersected with SO(2)-invariant UB_b."""
        inv_sqrt_d = 1.0 / math.sqrt(self.cfg.d)
        j_mid = 0.5 * (bucket.start + bucket.end - 1)
        half_span = 0.5 * (bucket.end - 1 - bucket.start)
        has_aabb = bool(bucket.k0_min and bucket.k0_max)
        half_pi = math.pi / 2.0
        s = 0.0
        for m, th in enumerate(self.theta):
            i = 2 * m
            q0r, q0i = q0_t[i], q0_t[i + 1]
            r_q = math.sqrt(q0r * q0r + q0i * q0i)
            r_k = bucket.r_pair_max[m]
            pair_ub = r_q * r_k
            th_abs = abs(th)
            delta = half_span * th_abs
            if has_aabb and r_q > 0.0 and delta < half_pi:
                lo0, lo1 = bucket.k0_min[i], bucket.k0_min[i + 1]
                hi0, hi1 = bucket.k0_max[i], bucket.k0_max[i + 1]
                ang = (t - j_mid) * th
                ca, sa = math.cos(ang), math.sin(ang)
                qt0 = ca * q0r - sa * q0i
                qt1 = sa * q0r + ca * q0i
                if delta == 0.0:
                    box_ub = (qt0 * hi0 if qt0 >= 0.0 else qt0 * lo0) + (
                        qt1 * hi1 if qt1 >= 0.0 else qt1 * lo1
                    )
                else:
                    box_ub = -math.inf
                    for v0, v1 in ((lo0, lo1), (lo0, hi1), (hi0, lo1), (hi0, hi1)):
                        a = qt0 * v0 + qt1 * v1
                        b = qt1 * v0 - qt0 * v1
                        cu = _max_sinusoid_arc(a, b, delta)
                        if cu > box_ub:
                            box_ub = cu
                if box_ub < pair_ub:
                    pair_ub = box_ub
            slack = (1e-11 + 1e-14 * (t * th_abs + 1.0)) * r_q * (r_k + 1.0) + 1e-12
            s += pair_ub + slack
        ub = s * inv_sqrt_d
        return ub + abs(ub) * 1e-12 + 1e-12

    def _push_forest_token(self, j: int) -> None:
        k0 = self.k0_exact[j]
        v = self.v_exact[j]
        r_pair = [
            _outward_up(math.sqrt(k0[2 * m] ** 2 + k0[2 * m + 1] ** 2))
            for m in range(self.cfg.d // 2)
        ]
        use_cov1 = self.cfg.gate_mode == GateMode.REM_COV1
        bucket = DyadicBucket(
            level=0,
            start=j,
            end=j + 1,
            m=1,
            sum_k=list(k0),
            sum_v=list(v),
            sum_p=float(j),
            sum_k2=vec_sq(k0),
            r_pair_max=r_pair,
            k0_min=[_outward_down(x) for x in k0],
            k0_max=[_outward_up(x) for x in k0],
            sum_kv=[a * b for a, b in zip(k0, v)] if use_cov1 else [],
            v_min=list(v) if use_cov1 else [],
            v_max=list(v) if use_cov1 else [],
        )
        self.forest.append(bucket)
        while len(self.forest) >= 2 and self.forest[-1].level == self.forest[-2].level:
            right = self.forest.pop()
            left = self.forest.pop()
            self.forest.append(left.merge_same_level(right))

    def _build_block(self, b_start: int, b_end: int) -> BlockBound:
        d = self.cfg.d
        np_ = d // 2
        n = b_end - b_start
        sum_norm = 0.0
        sum_dir = [0.0] * d
        r_pair_max = [0.0] * np_
        low_aabb: Dict[int, List[float]] = {
            m: [math.inf, -math.inf, math.inf, -math.inf]
            for m, keep in enumerate(self.pair_mask)
            if keep
        }
        for j in range(b_start, b_end):
            k0 = self.k0_exact[j]
            u = project_pi_b(k0, self.pair_mask)
            nrm = vec_norm(u)
            sum_norm += nrm
            if nrm > 0.0:
                inv_n = 1.0 / nrm
                for i in range(d):
                    sum_dir[i] += u[i] * inv_n
            for m in range(np_):
                c0, c1 = k0[2 * m], k0[2 * m + 1]
                rn = math.sqrt(c0 * c0 + c1 * c1)
                if rn > r_pair_max[m]:
                    r_pair_max[m] = rn
                if m in low_aabb:
                    box = low_aabb[m]
                    if c0 < box[0]:
                        box[0] = c0
                    if c0 > box[1]:
                        box[1] = c0
                    if c1 < box[2]:
                        box[2] = c1
                    if c1 > box[3]:
                        box[3] = c1
        r_pair_out = [_outward_up(r) for r in r_pair_max]
        aabb_out = {
            m: (_outward_down(b[0]), _outward_up(b[1]), _outward_down(b[2]), _outward_up(b[3]))
            for m, b in low_aabb.items()
        }
        mean_norm = sum_norm / n
        raw_desc = [mean_norm * (sum_dir[i] / n) for i in range(d)]
        if self.cfg.use_quant:
            # Outer Pi_B removes non-zero quantization grid offset on masked-out dims.
            desc = project_pi_b(quantize_uniform(raw_desc, self.cfg.quant_bits_desc), self.pair_mask)
        else:
            desc = project_pi_b(raw_desc, self.pair_mask)
        return BlockBound(
            start=b_start,
            end=b_end,
            desc=desc,
            r_pair_max=r_pair_out,
            low_aabb=aabb_out,
        )

    def push(self, k_t: Sequence[float], v_t: Sequence[float]) -> int:
        kl = _to_float_list(k_t)
        vl = _to_float_list(v_t)
        if len(kl) != self.cfg.d or len(vl) != self.cfg.d:
            raise ValueError(f"Expected dim {self.cfg.d}, got {len(kl)} and {len(vl)}")
        _check_finite(kl, "k_t")
        _check_finite(vl, "v_t")

        t = self._last_t + 1
        self._last_t = t
        k0 = apply_rope(kl, -t, self.theta)
        self.k0_exact.append(k0)
        self.v_exact.append(vl)
        if self.cfg.use_quant:
            self.k0_q.append(quantize_uniform(k0, self.cfg.quant_bits_kv))
            self.v_q.append(quantize_uniform(vl, self.cfg.quant_bits_kv))
        else:
            self.k0_q.append(list(k0))
            self.v_q.append(list(vl))

        part = compute_partition(t, self.cfg.S, self.cfg.B, self.cfg.W_B)
        while self.evicted_upto < part.s_t:
            self._push_forest_token(self.evicted_upto)
            self.evicted_upto += 1
        for blk in part.cold_blocks:
            if blk not in self.blocks:
                self.blocks[blk] = self._build_block(blk[0], blk[1])
        return t

    def query(self, q_heads_t: Sequence[Sequence[float]], t: Optional[int] = None) -> StepResult:
        if t is None:
            t = self._last_t
        if t < 0 or t > self._last_t:
            raise ValueError(f"Query step t={t} out of range [0, {self._last_t}]")
        if not q_heads_t:
            raise ValueError("q_heads_t must be non-empty")
        cfg = self.cfg
        d = cfg.d
        inv_sqrt_d = 1.0 / math.sqrt(d)

        q_lists = [_to_float_list(q) for q in q_heads_t]
        for q in q_lists:
            if len(q) != d:
                raise ValueError(f"Expected query dim {d}, got {len(q)}")
            _check_finite(q, "q_t")

        part = compute_partition(t, cfg.S, cfg.B, cfg.W_B)
        q0_heads = [apply_rope(q, -t, self.theta) for q in q_lists]

        block_scores: List[Tuple[Tuple[int, int], float]] = []
        block_ubs: Dict[Tuple[int, int], float] = {}
        if cfg.use_retrieval and cfg.k > 0 and part.cold_blocks:
            for blk_key in part.cold_blocks:
                blk = self.blocks[blk_key]
                best = max(dot(q0, blk.desc) for q0 in q0_heads)
                block_scores.append((blk_key, best))
                block_ubs[blk_key] = max(self.block_upper_bound(blk, q0, t) for q0 in q0_heads)
            k_sel = min(cfg.k, len(part.cold_blocks))
            top_scored = sorted(block_scores, key=lambda item: (-item[1], item[0][0]))[:k_sel]
            selected_blocks = sorted([bk for bk, _ in top_scored], key=lambda bk: bk[0])
        else:
            selected_blocks = []

        retrieved_indices: List[int] = []
        for b_start, b_end in selected_blocks:
            retrieved_indices.extend(range(b_start, b_end))

        pos_map = build_compacted_pos_map(t, cfg.S, cfg.B, part.s_t, selected_blocks)
        p_t_tilde = pos_map[t]

        use_cov1 = cfg.gate_mode == GateMode.REM_COV1
        raw_residuals: List[Tuple[DyadicBucket, int, Vector, Vector, float, Vector, Vector]] = []
        if cfg.use_memory and part.s_t > cfg.S:
            for b in self.forest:
                if use_cov1 and (not b.sum_kv or not b.v_min or not b.v_max):
                    raise ValueError("REM_COV1 bucket state missing; initialize cache with GateMode.REM_COV1")
                m_res = b.m
                sk = list(b.sum_k)
                sv = list(b.sum_v)
                sp = b.sum_p
                sk2 = list(b.sum_k2)
                skv = list(b.sum_kv) if use_cov1 else []
                for u_start, u_end in selected_blocks:
                    if u_end <= b.start:
                        continue
                    if u_start >= b.end:
                        break
                    ov_s = b.start if b.start > u_start else u_start
                    ov_e = b.end if b.end < u_end else u_end
                    for j in range(ov_s, ov_e):
                        k0 = self.k0_q[j] if cfg.subtract_quantized_mu else self.k0_exact[j]
                        vj = self.v_q[j] if cfg.subtract_quantized_mu else self.v_exact[j]
                        m_res -= 1
                        sp -= float(j)
                        for i in range(d):
                            sk[i] -= k0[i]
                            sv[i] -= vj[i]
                            sk2[i] -= k0[i] * k0[i]
                            if use_cov1:
                                skv[i] -= k0[i] * vj[i]
                if m_res > 0:
                    raw_residuals.append((b, m_res, sk, sv, sp, sk2, skv))

        hot_set = set(part.hot_indices)
        all_disc = part.hot_indices + retrieved_indices
        k_tilde_list: List[Vector] = []
        v_hat_list: List[Vector] = []
        for j in all_disc:
            if j in hot_set or not cfg.use_quant:
                k0 = self.k0_exact[j]
                vj = self.v_exact[j]
            else:
                k0 = self.k0_q[j]
                vj = self.v_q[j]
            k_tilde_list.append(apply_rope(k0, pos_map[j], self.theta))
            v_hat_list.append(vj)

        outputs: List[Vector] = []
        head0_res: List[ResidualBucket] = []
        min_raw_var_global = math.inf
        max_delta_b = 0.0
        max_bucket_ub = 0.0
        gates_active = 0
        gates_blocked = 0

        for h_idx, q0 in enumerate(q0_heads):
            q_t_tilde = apply_rope(q0, p_t_tilde, self.theta)
            logits: List[float] = [dot(q_t_tilde, kt) * inv_sqrt_d for kt in k_tilde_list]
            vals: List[Vector] = list(v_hat_list)

            for b, m_res, sk, sv, sp, sk2, skv in raw_residuals:
                inv_m = 1.0 / m_res
                k_bar = [x * inv_m for x in sk]
                v_bar = [x * inv_m for x in sv]
                p_bar = sp * inv_m
                raw_var = [sk2[i] * inv_m - k_bar[i] * k_bar[i] for i in range(d)]
                var_pos = [v if v > 0.0 else 0.0 for v in raw_var]
                b_min_var = min(raw_var)
                if b_min_var < min_raw_var_global:
                    min_raw_var_global = b_min_var

                q_tb = apply_rope(q0, t - p_bar, self.theta)
                ub_b = self.bucket_upper_bound(b, q0, t)
                if ub_b > max_bucket_ub:
                    max_bucket_ub = ub_b

                if use_cov1:
                    half_span = 0.5 * float(b.end - 1 - b.start)
                    q_att = [0.0] * d
                    for m_i, th in enumerate(self.theta):
                        sf = _sinc_rad(half_span * abs(th))
                        idx = 2 * m_i
                        q_att[idx] = sf * q_tb[idx]
                        q_att[idx + 1] = sf * q_tb[idx + 1]
                    mean_logit_raw = dot(q_tb, k_bar) * inv_sqrt_d
                    mean_logit = dot(q_att, k_bar) * inv_sqrt_d
                    delta_b = 0.0
                    if math.isfinite(mean_logit) and mean_logit <= ub_b:
                        gate = 1
                        base_logit = mean_logit
                    elif math.isfinite(mean_logit_raw) and mean_logit_raw <= ub_b:
                        gate = 0
                        base_logit = mean_logit_raw
                    else:
                        gate = 0
                        base_logit = ub_b
                    cov_diag = [skv[i] * inv_m - k_bar[i] * v_bar[i] for i in range(d)]
                    v_eff = [0.0] * d
                    for i in range(d):
                        ve = v_bar[i] + inv_sqrt_d * q_tb[i] * cov_diag[i]
                        if not math.isfinite(ve):
                            ve = v_bar[i]
                        else:
                            if ve < b.v_min[i]:
                                ve = b.v_min[i]
                            if ve > b.v_max[i]:
                                ve = b.v_max[i]
                        v_eff[i] = ve
                else:
                    mean_logit = dot(q_tb, k_bar) * inv_sqrt_d
                    delta_cand = (0.5 / d) * sum(q_tb[i] * q_tb[i] * var_pos[i] for i in range(d))

                    if cfg.gate_mode == GateMode.ALWAYS:
                        gate = 1
                    elif cfg.gate_mode == GateMode.CERTIFIED:
                        gate = 1 if (math.isfinite(delta_cand) and math.isfinite(mean_logit) and mean_logit + delta_cand <= ub_b) else 0
                    elif cfg.gate_mode == GateMode.REM_CERTIFIED:
                        rem_cap = math.log(m_res) if m_res > 1 else 0.0
                        gate = 1 if (
                            math.isfinite(delta_cand)
                            and math.isfinite(mean_logit)
                            and delta_cand <= rem_cap
                            and mean_logit + delta_cand <= ub_b
                        ) else 0
                    else:
                        gate = 0

                    delta_b = delta_cand if gate else 0.0
                    base_logit = mean_logit + delta_b
                    v_eff = v_bar

                if gate:
                    gates_active += 1
                elif cfg.gate_mode in (GateMode.CERTIFIED, GateMode.REM_CERTIFIED, GateMode.REM_COV1):
                    gates_blocked += 1
                if delta_b > max_delta_b:
                    max_delta_b = delta_b

                logits.append(math.log(m_res) + base_logit)
                vals.append(v_eff)
                if h_idx == 0:
                    head0_res.append(
                        ResidualBucket(
                            level=b.level,
                            start=b.start,
                            end=b.end,
                            m=m_res,
                            k_bar=k_bar,
                            v_bar=v_bar,
                            p_bar=p_bar,
                            raw_var=raw_var,
                            var_pos=var_pos,
                            min_raw_var=b_min_var,
                            mean_logit=mean_logit,
                            delta_b=delta_b,
                            ub_b=ub_b,
                            gate=gate,
                            logit_no_m=base_logit,
                        )
                    )

            m_max = max(logits)
            weights = [math.exp(lg - m_max) for lg in logits]
            inv_z = 1.0 / sum(weights)
            acc = [0.0] * d
            for w, v in zip(weights, vals):
                alpha = w * inv_z
                for i in range(d):
                    acc[i] += alpha * v[i]
            outputs.append(acc)

        if min_raw_var_global == math.inf:
            min_raw_var_global = 0.0
        mass_res = sum(rb.m for rb in head0_res)
        return StepResult(
            outputs=outputs,
            partition=part,
            selected_blocks=selected_blocks,
            block_scores=block_scores,
            block_ubs=block_ubs,
            retrieved_indices=retrieved_indices,
            pos_map=pos_map,
            forest_size=len(self.forest),
            residual_buckets=head0_res,
            min_raw_var_global=min_raw_var_global,
            max_delta_b=max_delta_b,
            max_bucket_ub=max_bucket_ub,
            gates_active=gates_active,
            gates_blocked=gates_blocked,
            mass_total=len(part.hot_indices) + len(retrieved_indices) + mass_res,
            attended_entries=len(part.hot_indices) + len(retrieved_indices) + len(head0_res),
        )

    def step(
        self,
        q_heads_t: Sequence[Sequence[float]],
        k_t: Sequence[float],
        v_t: Sequence[float],
    ) -> StepResult:
        t = self.push(k_t, v_t)
        return self.query(q_heads_t, t=t)
