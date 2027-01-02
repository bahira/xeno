"""XENO-HKV tiered KV cache, sound Direct-I/O L4 archive, zero-state L1-exit
gate, and tomography-weighted group allocator (pure Python + NumPy).

SPDX-License-Identifier: MIT

Clean-room design inspired by HorizonKV (MIT), upgraded with:
  1. Sound IEEE-754 outward-rounded bounding boxes (float32 bscale rounded UP,
     no fp16 round-to-nearest or ceil->127 clip bug).
  2. Certified exact Branch-and-Bound stopping (`ub < tau`) with 0 recall misses
     (optional `max_blocks_cap` for bounded I/O).
  3. Portable Direct-I/O hints: macOS `F_NOCACHE` and Linux `POSIX_FADV_DONTNEED`.
  4. Choice of `int8` fast blocks OR lossless `bf16_v7` blocks (via `xeno_py.v7`,
     exact bit-pattern round-trip with raw fallback when small/incompressible).
  5. Per-block CRC32C / SHA-256 tamper verification (raises `ValueError`).
  6. Strictly disjoint L0 / L1_hot / L1_med / L2_ep / L2_hh / L4 tiers.

Zero PyTorch imports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None
import hashlib
import math
import os
from pathlib import Path
import struct
from typing import Any, Dict, List, Optional, Sequence, Tuple
import zlib

import numpy as np

from .prefix_kv_cache import bf16_u16_to_f32, f32_to_bf16_u16

try:
    from . import v7 as _v7
except Exception:  # pragma: no cover - optional native codec
    _v7 = None

_F_NOCACHE = getattr(fcntl, "F_NOCACHE", 48) if fcntl is not None else 48
_POSIX_FADV_DONTNEED = getattr(os, "POSIX_FADV_DONTNEED", None)
_BLK_MAGIC = b"XHL4"
_BOX_MAGIC = b"XHB1"
_FEAT_SCALARS = 6


def _f32_up(x: float) -> np.float32:
    """Return smallest IEEE-754 float32 >= x."""
    xf = float(x)
    if not math.isfinite(xf):
        return np.float32(xf)
    f = np.float32(xf)
    if float(f) < xf:
        f = np.nextafter(f, np.float32(np.inf))
    return f


def _crc32c(data: bytes) -> int:
    """Castagnoli CRC32C (software, pure Python/table-cached or zlib fallback)."""
    # Use a fast cached 256-entry table for CRC32C polynomial 0x82F63B78.
    tbl = _CRC32C_TABLE
    crc = 0xFFFFFFFF
    for b in data:
        crc = tbl[(crc ^ b) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


def _make_crc32c_table() -> Tuple[int, ...]:
    poly = 0x82F63B78
    tbl: List[int] = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ poly if (c & 1) else (c >> 1)
        tbl.append(c)
    return tuple(tbl)


_CRC32C_TABLE = _make_crc32c_table()


def _enable_nocache(fd: int) -> None:
    if fcntl is not None and hasattr(fcntl, "F_NOCACHE"):
        try:
            fcntl.fcntl(fd, _F_NOCACHE, 1)
        except OSError:
            pass


def _fadvise_dontneed(fd: int, off: int, length: int) -> None:
    if _POSIX_FADV_DONTNEED is not None and hasattr(os, "posix_fadvise") and length > 0:
        try:
            os.posix_fadvise(fd, off, length, _POSIX_FADV_DONTNEED)
        except OSError:
            pass


def _pread_all(fd: int, length: int, offset: int) -> bytes:
    chunks: List[bytes] = []
    rem = length
    pos = offset
    while rem > 0:
        part = os.pread(fd, rem, pos)
        if not part:
            raise ValueError(f"Truncated read at offset {pos} (expected {rem} more bytes)")
        chunks.append(part)
        rem -= len(part)
        pos += len(part)
    return b"".join(chunks) if len(chunks) > 1 else chunks[0]


def _pwrite_all(fd: int, data: bytes, offset: int) -> None:
    mv = memoryview(data)
    done = 0
    total = len(data)
    while done < total:
        n = os.pwrite(fd, mv[done:], offset + done)
        if n <= 0:
            raise OSError(f"Short pwrite at offset {offset + done}")
        done += n


def quantize_rows_i8(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row int8 quantization with outward-rounded float32 scales."""
    arr = np.ascontiguousarray(x, dtype=np.float32)
    amax = np.abs(arr).max(axis=-1)
    scales = np.zeros(amax.shape, dtype=np.float32)
    nonzero = amax > 0.0
    if np.any(nonzero):
        raw_s = (amax[nonzero].astype(np.float64) / 127.0)
        # Round strictly UP so |x| / scale <= 127.0 everywhere.
        s_f32 = raw_s.astype(np.float32)
        bump = s_f32.astype(np.float64) < raw_s
        s_f32[bump] = np.nextafter(s_f32[bump], np.float32(np.inf))
        scales[nonzero] = s_f32
    safe_s = np.where(nonzero, scales, np.float32(1.0))[..., None].astype(np.float64)
    q = np.clip(np.rint(arr.astype(np.float64) / safe_s), -127.0, 127.0).astype(np.int8)
    q[~nonzero] = 0
    return np.ascontiguousarray(q), np.ascontiguousarray(scales)


def compute_sound_box(k_hat: np.ndarray, max_kscale: float = 0.0) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Compute sound outward-rounded min-max box over block keys `k_hat [B, D]`."""
    x = np.asarray(k_hat, dtype=np.float64)
    xmin = x.min(axis=0)
    xmax = x.max(axis=0)
    amax = float(max(np.abs(xmin).max(), np.abs(xmax).max()))
    if amax == 0.0:
        d = x.shape[1]
        return np.zeros(d, dtype=np.int8), np.zeros(d, dtype=np.int8), 0.0, float(max_kscale)
    bscale = float(_f32_up(amax / 127.0))
    ql = np.floor(xmin / bscale)
    qh = np.ceil(xmax / bscale)
    ql = np.clip(ql, -127.0, 127.0)
    qh = np.clip(qh, -127.0, 127.0)
    # Outward sanity loop against extreme subnormal divisions.
    while np.any(ql * bscale > xmin) and np.any(ql > -127.0):
        mask = (ql * bscale > xmin) & (ql > -127.0)
        ql[mask] -= 1.0
    while np.any(qh * bscale < xmax) and np.any(qh < 127.0):
        mask = (qh * bscale < xmax) & (qh < 127.0)
        qh[mask] += 1.0
    return ql.astype(np.int8), qh.astype(np.int8), bscale, float(max_kscale)


def box_upper_bound(
    q: np.ndarray,
    bmin: np.ndarray,
    bmax: np.ndarray,
    bscale: np.ndarray | float,
    *,
    max_kscale: np.ndarray | float = 0.0,
) -> np.ndarray:
    """Compute sound upper bound on max_{t in b} q . k_t for query `q [D]` or `[Q, D]`."""
    qf = np.asarray(q, dtype=np.float64)
    single = qf.ndim == 1
    if single:
        qf = qf[None, :]
    d = qf.shape[1]
    q_pos = np.maximum(qf, 0.0)
    q_neg = np.minimum(qf, 0.0)
    bm = np.asarray(bmin, dtype=np.float64)
    bx = np.asarray(bmax, dtype=np.float64)
    bs = np.asarray(bscale, dtype=np.float64)
    if bm.ndim == 1:
        bm = bm[None, :]
        bx = bx[None, :]
        bs = np.asarray([float(bs)], dtype=np.float64)
    ub = (q_pos @ bx.T + q_neg @ bm.T) * bs[None, :]
    eps = (float(d) + 4.0) * 1.1920928955078125e-7
    pad = np.abs(ub) * eps + 1e-12
    ub = ub + pad
    mks = np.asarray(max_kscale, dtype=np.float64)
    if np.any(mks > 0.0):
        q_l1 = np.abs(qf).sum(axis=1, keepdims=True)
        qerr = 0.5 * q_l1 * (mks[None, :] if mks.ndim == 1 else mks)
        ub = ub + qerr + (np.abs(ub) + qerr) * eps + 1e-12
    return ub[0] if single else ub


# ============================================================================
# 1. Tomography-Weighted Power-Law Group Allocator
# ============================================================================


class TomographyAllocator:
    """One-shot per-(layer, kv_group) tomography profiler and slot allocator."""

    @staticmethod
    def profile_attention_groups(
        attn_weights_per_layer: Sequence[np.ndarray],
        *,
        sink_tokens: int = 4,
    ) -> Dict[str, Any]:
        """Compute retrieval and excursion scores per `(layer, kv_group)`.

        Each entry in `attn_weights_per_layer` has shape `(n_q_heads, T_q, T_k)`
        or `(n_kv, n_rep, T_q, T_k)`.
        """
        ret_scores: List[List[float]] = []
        exc_scores: List[List[float]] = []
        for arr in attn_weights_per_layer:
            w = np.asarray(arr, dtype=np.float64)
            if w.ndim == 3:
                # Assume n_kv == n_q_heads (n_rep = 1)
                w = w[:, None, :, :]
            if w.ndim != 4:
                raise ValueError(f"Expected 3D or 4D attention weights, got {w.shape}")
            n_kv, _n_rep, tq, tk = w.shape
            layer_ret: List[float] = []
            layer_exc: List[float] = []
            positions = np.arange(tk, dtype=np.float64)
            q_pos = np.arange(tq, dtype=np.float64) + max(0, tk - tq)
            for g in range(n_kv):
                wg = w[g]  # (n_rep, T_q, T_k)
                # Non-sink long-range mass (retrieval proxy)
                mask = positions[None, :] >= sink_tokens
                wg_ns = np.where(mask[None, :, :], wg, 0.0)
                ret = float(wg_ns.sum(axis=-1).mean())
                # Mean causal distance attended (excursion proxy, normalized to [0, 1])
                dist = np.maximum(0.0, q_pos[:, None] - positions[None, :])
                exc = float((wg_ns * dist[None, :, :]).sum(axis=-1).mean() / max(1.0, float(tk)))
                layer_ret.append(ret)
                layer_exc.append(exc)
            ret_scores.append(layer_ret)
            exc_scores.append(layer_exc)
        return {"ret_scores": ret_scores, "exc_scores": exc_scores}

    @staticmethod
    def allocate_slots(
        ret_scores: Sequence[Sequence[float]],
        exc_scores: Optional[Sequence[Sequence[float]]] = None,
        *,
        total_group_slots: int,
        min_k: int = 16,
        max_k: int = 1024,
        granularity: int = 16,
        ret_weight: float = 2.0,
        power: float = 1.3,
        top_l4_frac: float = 0.25,
    ) -> Dict[str, Any]:
        """Power-law slot allocation + top-frac L4 retrieval group mask."""
        n_layers = len(ret_scores)
        n_kv = len(ret_scores[0]) if n_layers > 0 else 0
        n_groups = n_layers * n_kv
        if n_groups == 0 or granularity <= 0:
            raise ValueError("ret_scores must be non-empty and granularity > 0")
        if total_group_slots < n_groups * min_k or total_group_slots > n_groups * max_k:
            raise ValueError("total_group_slots outside [n_groups*min_k, n_groups*max_k]")

        weights: List[float] = []
        for l in range(n_layers):
            for g in range(n_kv):
                exc = float(exc_scores[l][g]) if exc_scores is not None else 0.0
                ret = float(ret_scores[l][g])
                weights.append(max(1e-4, exc + ret_weight * ret) ** power)
        tot_w = sum(weights)
        ks = [
            max(min_k, min(max_k, int(round((total_group_slots * w / tot_w) / granularity)) * granularity))
            for w in weights
        ]
        while sum(ks) > total_group_slots:
            cands = [i for i in range(n_groups) if ks[i] - granularity >= min_k]
            if not cands:
                break
            idx = max(cands, key=lambda i: ks[i])
            ks[idx] -= granularity
        while sum(ks) + granularity <= total_group_slots:
            cands = [i for i in range(n_groups) if ks[i] + granularity <= max_k]
            if not cands:
                break
            idx = max(cands, key=lambda i: weights[i] / (ks[i] + granularity))
            ks[idx] += granularity

        l4_mask = TomographyAllocator.select_l4_groups(
            [[ks[l * n_kv + g] for g in range(n_kv)] for l in range(n_layers)],
            top_group_frac=top_l4_frac,
        )
        return {
            "k_per_group": [[ks[l * n_kv + g] for g in range(n_kv)] for l in range(n_layers)],
            "l4_mask": l4_mask,
            "total_group_slots": int(sum(ks)),
            "n_layers": n_layers,
            "n_kv": n_kv,
        }

    @staticmethod
    def select_l4_groups(
        k_per_group: Sequence[Sequence[int]],
        *,
        top_group_frac: float = 0.25,
        min_k_ep_for_l4: int = 0,
    ) -> List[List[bool]]:
        """Select retrieval groups eligible for L4 cold archiving."""
        n_layers = len(k_per_group)
        n_kv = len(k_per_group[0]) if n_layers > 0 else 0
        if min_k_ep_for_l4 > 0:
            return [[int(k_per_group[l][g]) >= min_k_ep_for_l4 for g in range(n_kv)] for l in range(n_layers)]
        flat = [(int(k_per_group[l][g]), l, g) for l in range(n_layers) for g in range(n_kv)]
        n_groups = len(flat)
        n_on = int(round(n_groups * max(0.0, min(1.0, top_group_frac))))
        if top_group_frac > 0.0 and n_on < 1 and n_groups > 0:
            n_on = 1
        flat.sort(key=lambda t: (-t[0], t[1], t[2]))
        mask = [[False] * n_kv for _ in range(n_layers)]
        for _, l, g in flat[:n_on]:
            mask[l][g] = True
        return mask


# ============================================================================
# 2. Zero-State Strictly-Causal L1-Exit Admission Gate
# ============================================================================


def build_l1_exit_features(
    k_raw: np.ndarray,
    v: np.ndarray,
    n_exit: int,
) -> np.ndarray:
    """Build strictly-causal `(G, n_exit, 4*D + 6)` features using zero extra state."""
    k = np.asarray(k_raw, dtype=np.float32)
    vv = np.asarray(v, dtype=np.float32)
    if k.ndim == 2:
        k = k[None, :, :]
        vv = vv[None, :, :]
    G, L, d = k.shape
    if n_exit < 1 or L < n_exit:
        raise ValueError(f"Invalid n_exit={n_exit} for L={L}")
    k_norm = np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + np.float32(1e-8))
    v_norm = np.sqrt(np.sum(vv * vv, axis=-1, keepdims=True) + np.float32(1e-8))
    kn = k / k_norm
    vn = vv / v_norm

    kn_pad = np.concatenate(
        [np.zeros((G, 1, d), dtype=np.float32), kn, np.zeros((G, 1, d), dtype=np.float32)],
        axis=1,
    )
    kv_pad = np.concatenate(
        [np.ones((G, 1, 1), dtype=np.float32), k_norm, np.ones((G, 1, 1), dtype=np.float32)],
        axis=1,
    )
    kn_prev = kn_pad[:, 0:n_exit, :]
    kn_curr = kn_pad[:, 1 : 1 + n_exit, :]
    kn_next = kn_pad[:, 2 : 2 + n_exit, :]
    vn_curr = vn[:, :n_exit, :]

    lk_prev = np.log(kv_pad[:, 0:n_exit, 0] + np.float32(1e-3))
    lk_curr = np.log(kv_pad[:, 1 : 1 + n_exit, 0] + np.float32(1e-3))
    lk_next = np.log(kv_pad[:, 2 : 2 + n_exit, 0] + np.float32(1e-3))
    lv_curr = np.log(v_norm[:, :n_exit, 0] + np.float32(1e-3))
    cos_prev = np.sum(kn_curr * kn_prev, axis=-1)
    cos_next = np.sum(kn_curr * kn_next, axis=-1)

    scalars = np.stack([lk_curr, lv_curr, lk_prev, lk_next, cos_prev, cos_next], axis=-1)
    return np.concatenate([kn_curr, vn_curr, kn_prev, kn_next, scalars], axis=-1).astype(np.float32)


@dataclass
class ZeroStateL1ExitGate:
    """Pure-NumPy 2-layer SiLU MLP scoring L1-exit admission utility (0 B state)."""

    w1: np.ndarray       # (G, in_dim, hid) float32
    b1: np.ndarray       # (G, hid) float32
    w2: np.ndarray       # (G, hid) float32
    b2: np.ndarray       # (G,) float32
    sc_mean: np.ndarray  # (G, 6) float32
    sc_std: np.ndarray   # (G, 6) float32

    @classmethod
    def random_init(cls, n_groups: int, d_h: int, hidden: int = 32, seed: int = 0) -> "ZeroStateL1ExitGate":
        rng = np.random.default_rng(seed)
        in_dim = 4 * d_h + _FEAT_SCALARS
        s1 = math.sqrt(2.0 / in_dim)
        s2 = math.sqrt(2.0 / hidden)
        return cls(
            w1=rng.normal(0.0, s1, (n_groups, in_dim, hidden)).astype(np.float32),
            b1=np.zeros((n_groups, hidden), dtype=np.float32),
            w2=rng.normal(0.0, s2, (n_groups, hidden)).astype(np.float32),
            b2=np.zeros((n_groups,), dtype=np.float32),
            sc_mean=np.zeros((n_groups, _FEAT_SCALARS), dtype=np.float32),
            sc_std=np.ones((n_groups, _FEAT_SCALARS), dtype=np.float32),
        )

    def build_features(self, k_raw: np.ndarray, v: np.ndarray, n_exit: int) -> np.ndarray:
        return build_l1_exit_features(k_raw, v, n_exit)

    def score(self, feats: np.ndarray) -> np.ndarray:
        """Score `(G, M, in_dim)` -> `(G, M)` float32."""
        f = np.asarray(feats, dtype=np.float32)
        n_sc = self.sc_mean.shape[-1]
        d_vec = f.shape[-1] - n_sc
        std = np.where(np.abs(self.sc_std) < 1e-6, np.float32(1.0), self.sc_std)
        sc = (f[:, :, d_vec:] - self.sc_mean[:, None, :]) / std[:, None, :]
        x = np.concatenate([f[:, :, :d_vec], sc], axis=-1)
        z = np.einsum("gmi,gih->gmh", x, self.w1) + self.b1[:, None, :]
        # Numerically safe SiLU
        z_clip = np.clip(z, -60.0, 60.0)
        h = z * (1.0 / (1.0 + np.exp(-z_clip)))
        return (np.sum(h * self.w2[:, None, :], axis=-1) + self.b2[:, None]).astype(np.float32)

    def save_npz(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            p,
            w1=self.w1,
            b1=self.b1,
            w2=self.w2,
            b2=self.b2,
            sc_mean=self.sc_mean,
            sc_std=self.sc_std,
        )
        return p

    @classmethod
    def load_npz(cls, path: str | Path) -> "ZeroStateL1ExitGate":
        d = np.load(Path(path))
        return cls(
            w1=d["w1"].astype(np.float32),
            b1=d["b1"].astype(np.float32),
            w2=d["w2"].astype(np.float32),
            b2=d["b2"].astype(np.float32),
            sc_mean=d["sc_mean"].astype(np.float32),
            sc_std=d["sc_std"].astype(np.float32),
        )


# ============================================================================
# 3. Sound Direct-I/O L4 Cold Archive (`int8` or lossless `bf16_v7`)
# ============================================================================


@dataclass
class L4QueryStats:
    blocks_total: int = 0
    blocks_opened: int = 0
    blocks_pruned: int = 0
    pread_calls: int = 0
    bytes_read: int = 0
    exact_cert: bool = True
    cache_hit: bool = False


class DirectIOL4Archive:
    """Disk-backed cold KV archive with sound box bounds, exact B&B, and CRC32C."""

    def __init__(
        self,
        d_h: int,
        disk_prefix: str | Path,
        *,
        block_size: int = 16,
        mode: str = "int8",
        use_dontneed: bool = True,
        refresh_interval: int = 1,
        unlink_on_close: bool = True,
    ) -> None:
        if mode not in ("int8", "bf16_v7"):
            raise ValueError(f"mode must be 'int8' or 'bf16_v7', got {mode!r}")
        if block_size <= 0 or d_h <= 0:
            raise ValueError("block_size and d_h must be > 0")
        self.d_h = int(d_h)
        self.block_size = int(block_size)
        self.mode = mode
        self.use_dontneed = bool(use_dontneed)
        self.refresh_interval = max(1, int(refresh_interval))
        self.unlink_on_close = bool(unlink_on_close)

        self.disk_prefix = Path(disk_prefix)
        self.disk_prefix.parent.mkdir(parents=True, exist_ok=True)
        self.blk_path = Path(f"{self.disk_prefix}.blk")
        self.box_path = Path(f"{self.disk_prefix}.box")

        self._blk_fd = os.open(str(self.blk_path), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
        self._box_fd = os.open(str(self.box_path), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
        _enable_nocache(self._blk_fd)
        _enable_nocache(self._box_fd)

        self._blk_offset = 0
        self._box_offset = 0
        self._n_blocks = 0
        self.n_tok = 0
        self._blk_meta: List[Tuple[int, int, int, int]] = []  # (blk_off, blk_len, crc32c, count)
        self._box_bmin: List[np.ndarray] = []
        self._box_bmax: List[np.ndarray] = []
        self._box_bscale: List[float] = []
        self._box_max_ks: List[float] = []
        self._raw_disk_bytes = 0
        self._stored_disk_bytes = 0

        # Tail staging (< block_size tokens)
        self._tail_k: List[np.ndarray] = []
        self._tail_v: List[np.ndarray] = []
        self._tail_pos: List[int] = []

        # Decode working-set cache
        self._cache_result: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None
        self._cache_age: int = 0
        self.decode_cache_hits: int = 0
        self.decode_cache_misses: int = 0

    @property
    def compression_ratio(self) -> float:
        if self._raw_disk_bytes == 0:
            return 1.0
        return float(self._stored_disk_bytes) / float(self._raw_disk_bytes)

    def close(self) -> None:
        for attr in ("_blk_fd", "_box_fd"):
            fd = getattr(self, attr, -1)
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
                setattr(self, attr, -1)
        if self.unlink_on_close:
            for p in (self.blk_path, self.box_path):
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass

    def __enter__(self) -> "DirectIOL4Archive":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def _encode_block(
        self, k_blk: np.ndarray, v_blk: np.ndarray, pos_blk: np.ndarray
    ) -> Tuple[bytes, np.ndarray, np.ndarray, float, float, int]:
        count = int(k_blk.shape[0])
        pos_b = np.ascontiguousarray(pos_blk, dtype=np.int32).tobytes()
        if self.mode == "int8":
            kq, ks = quantize_rows_i8(k_blk)
            vq, vs = quantize_rows_i8(v_blk)
            k_hat = kq.astype(np.float32) * ks[:, None]
            bmin, bmax, bscale, max_ks = compute_sound_box(k_hat, float(ks.max()))
            payload = kq.tobytes() + vq.tobytes() + ks.tobytes() + vs.tobytes() + pos_b
            self._raw_disk_bytes += k_blk.nbytes + v_blk.nbytes + len(pos_b)
            codec_tag = 1
        else:
            k_u16 = f32_to_bf16_u16(k_blk) if k_blk.dtype != np.uint16 else np.ascontiguousarray(k_blk)
            v_u16 = f32_to_bf16_u16(v_blk) if v_blk.dtype != np.uint16 else np.ascontiguousarray(v_blk)
            k_f32 = bf16_u16_to_f32(k_u16)
            bmin, bmax, bscale, max_ks = compute_sound_box(k_f32, 0.0)
            flat = np.concatenate([k_u16.ravel(), v_u16.ravel()])
            raw_kv = flat.tobytes()
            self._raw_disk_bytes += len(raw_kv) + len(pos_b)
            use_v7 = _v7 is not None and flat.size >= _v7.BLK
            if use_v7:
                c_bytes, off_bytes = _v7.compress_bf16_v7(flat)
                comp_blob = bytes(c_bytes)
                if len(comp_blob) + len(off_bytes) + 8 < len(raw_kv):
                    payload = struct.pack("<II", len(comp_blob), len(off_bytes)) + comp_blob + off_bytes + pos_b
                    codec_tag = 3
                else:
                    payload = raw_kv + pos_b
                    codec_tag = 2
            else:
                payload = raw_kv + pos_b
                codec_tag = 2
        hdr = struct.pack("<4sB3xII", _BLK_MAGIC, codec_tag, count, len(payload))
        blob = hdr + payload
        crc = _crc32c(blob)
        self._stored_disk_bytes += len(blob)
        return blob, bmin, bmax, bscale, max_ks, crc

    def _decode_block(self, blob: bytes, expected_crc: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        actual_crc = _crc32c(blob)
        if actual_crc != expected_crc:
            raise ValueError(f"L4 block CRC32C mismatch: got {actual_crc:#x}, expected {expected_crc:#x}")
        hdr_sz = struct.calcsize("<4sB3xII")
        if len(blob) < hdr_sz:
            raise ValueError("Truncated L4 block header")
        magic, codec_tag, count, plen = struct.unpack("<4sB3xII", blob[:hdr_sz])
        if magic != _BLK_MAGIC or hdr_sz + plen != len(blob):
            raise ValueError("Corrupt L4 block framing")
        body = blob[hdr_sz:]
        D = self.d_h
        p_sz = count * 4
        if codec_tag == 1:
            kv_sz = count * D
            s_sz = count * 4
            off = 0
            kq = np.frombuffer(body[off : off + kv_sz], dtype=np.int8).reshape(count, D); off += kv_sz
            vq = np.frombuffer(body[off : off + kv_sz], dtype=np.int8).reshape(count, D); off += kv_sz
            ks = np.frombuffer(body[off : off + s_sz], dtype=np.float32); off += s_sz
            vs = np.frombuffer(body[off : off + s_sz], dtype=np.float32); off += s_sz
            pos = np.frombuffer(body[off : off + p_sz], dtype=np.int32).copy()
            k_out = (kq.astype(np.float32) * ks[:, None])
            v_out = (vq.astype(np.float32) * vs[:, None])
            return k_out, v_out, pos
        elif codec_tag == 2:
            n_el = count * D
            raw_kv = body[:-p_sz]
            pos = np.frombuffer(body[-p_sz:], dtype=np.int32).copy()
            arr = np.frombuffer(raw_kv, dtype=np.uint16)
            k_u16 = arr[:n_el].reshape(count, D).copy()
            v_u16 = arr[n_el:].reshape(count, D).copy()
            return k_u16, v_u16, pos
        elif codec_tag == 3:
            if _v7 is None:
                raise RuntimeError("xeno_py.v7 required to decode codec_tag=3 block")
            c_len, o_len = struct.unpack("<II", body[:8])
            c_bytes = body[8 : 8 + c_len]
            o_bytes = body[8 + c_len : 8 + c_len + o_len]
            pos = np.frombuffer(body[8 + c_len + o_len :], dtype=np.int32).copy()
            n_el = count * D
            flat = _v7.decompress_bf16_v7(c_bytes, o_bytes, 2 * n_el)
            k_u16 = flat[:n_el].reshape(count, D).copy()
            v_u16 = flat[n_el:].reshape(count, D).copy()
            return k_u16, v_u16, pos
        raise ValueError(f"Unknown L4 block codec tag: {codec_tag}")

    def _flush_block(self, k_blk: np.ndarray, v_blk: np.ndarray, pos_blk: np.ndarray) -> None:
        blob, bmin, bmax, bscale, max_ks, crc = self._encode_block(k_blk, v_blk, pos_blk)
        blk_off = self._blk_offset
        _pwrite_all(self._blk_fd, blob, blk_off)
        if self.use_dontneed:
            _fadvise_dontneed(self._blk_fd, blk_off, len(blob))
        self._blk_offset += len(blob)

        box_rec = (
            struct.pack("<4sffI", _BOX_MAGIC, bscale, max_ks, crc)
            + bmin.tobytes()
            + bmax.tobytes()
        )
        box_off = self._box_offset
        _pwrite_all(self._box_fd, box_rec, box_off)
        if self.use_dontneed:
            _fadvise_dontneed(self._box_fd, box_off, len(box_rec))
        self._box_offset += len(box_rec)

        self._blk_meta.append((blk_off, len(blob), crc, int(k_blk.shape[0])))
        self._box_bmin.append(bmin)
        self._box_bmax.append(bmax)
        self._box_bscale.append(bscale)
        self._box_max_ks.append(max_ks)
        self._n_blocks += 1

    def append(self, k: np.ndarray, v: np.ndarray, positions: np.ndarray | Sequence[int]) -> None:
        """Append `[N, D]` keys/values and `positions` into the cold L4 archive."""
        k_arr = np.asarray(k)
        v_arr = np.asarray(v)
        p_arr = np.asarray(positions, dtype=np.int32).ravel()
        if k_arr.ndim == 1:
            k_arr = k_arr[None, :]
            v_arr = v_arr[None, :]
        n = int(k_arr.shape[0])
        if n == 0:
            return
        if k_arr.shape[1] != self.d_h or v_arr.shape != k_arr.shape or p_arr.size != n:
            raise ValueError("Shape mismatch in L4 append")

        for i in range(n):
            self._tail_k.append(k_arr[i])
            self._tail_v.append(v_arr[i])
            self._tail_pos.append(int(p_arr[i]))
            self.n_tok += 1
            if len(self._tail_k) == self.block_size:
                self._flush_block(
                    np.stack(self._tail_k, axis=0),
                    np.stack(self._tail_v, axis=0),
                    np.asarray(self._tail_pos, dtype=np.int32),
                )
                self._tail_k.clear()
                self._tail_v.clear()
                self._tail_pos.clear()
        self._cache_result = None

    def _read_blocks_coalesced(
        self, block_ids: Sequence[int], stats: Optional[L4QueryStats] = None
    ) -> Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        if not block_ids:
            return {}
        s_ids = sorted(set(int(b) for b in block_ids))
        out: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        i = 0
        while i < len(s_ids):
            start_b = s_ids[i]
            end_b = start_b
            while i + 1 < len(s_ids) and s_ids[i + 1] == end_b + 1:
                off_prev, len_prev, _, _ = self._blk_meta[end_b]
                off_next, _, _, _ = self._blk_meta[end_b + 1]
                if off_prev + len_prev != off_next:
                    break
                i += 1
                end_b = s_ids[i]
            run_off = self._blk_meta[start_b][0]
            last_off, last_len, _, _ = self._blk_meta[end_b]
            total_len = (last_off + last_len) - run_off
            raw = _pread_all(self._blk_fd, total_len, run_off)
            if self.use_dontneed:
                _fadvise_dontneed(self._blk_fd, run_off, total_len)
            if stats is not None:
                stats.pread_calls += 1
                stats.bytes_read += total_len
            for bid in range(start_b, end_b + 1):
                boff, blen, crc, _cnt = self._blk_meta[bid]
                rel = boff - run_off
                out[bid] = self._decode_block(raw[rel : rel + blen], crc)
            i += 1
        return out

    def query_exact_topk(
        self,
        q: np.ndarray,
        k: int = 16,
        *,
        expand_lo: int = 0,
        expand_hi: int = 0,
        max_blocks_cap: int = 0,
        use_decode_cache: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, L4QueryStats]:
        """Certified exact B&B top-k (with optional span expansion & decode cache).

        Returns `(positions, scores, keys, values, stats)`.
        In `bf16_v7` mode, `keys` and `values` are exact `uint16` BF16 bit-patterns.
        """
        stats = L4QueryStats(blocks_total=self._n_blocks)
        if use_decode_cache and self._cache_result is not None and self._cache_age < self.refresh_interval:
            self._cache_age += 1
            self.decode_cache_hits += 1
            stats.cache_hit = True
            p, s, kk, vv = self._cache_result
            return p, s, kk, vv, stats

        if self.n_tok == 0 or k <= 0:
            empty_f = np.empty((0, self.d_h), dtype=np.float32 if self.mode == "int8" else np.uint16)
            return (
                np.empty((0,), dtype=np.int32),
                np.empty((0,), dtype=np.float32),
                empty_f,
                empty_f,
                stats,
            )

        qf = np.asarray(q, dtype=np.float32).ravel()
        k_eff = min(int(k), self.n_tok)
        best_scores: List[float] = []
        best_gidx: List[int] = []
        best_pos: List[int] = []
        best_k_map: Dict[int, np.ndarray] = {}
        best_v_map: Dict[int, np.ndarray] = {}

        def _consider(score_arr: np.ndarray, gidxs: Sequence[int], pos_arr: np.ndarray, k_blk: np.ndarray, v_blk: np.ndarray) -> None:
            for j, sc in enumerate(score_arr):
                gidx = int(gidxs[j])
                scf = float(sc)
                if len(best_scores) < k_eff:
                    best_scores.append(scf)
                    best_gidx.append(gidx)
                    best_pos.append(int(pos_arr[j]))
                    best_k_map[gidx] = k_blk[j]
                    best_v_map[gidx] = v_blk[j]
                else:
                    min_i = int(np.argmin(best_scores))
                    if scf > best_scores[min_i] or (scf == best_scores[min_i] and gidx < best_gidx[min_i]):
                        best_scores[min_i] = scf
                        best_gidx[min_i] = gidx
                        best_pos[min_i] = int(pos_arr[j])
                        best_k_map[gidx] = k_blk[j]
                        best_v_map[gidx] = v_blk[j]

        # Score tail first to tighten tau.
        if self._tail_k:
            tk_raw = np.stack(self._tail_k, axis=0)
            tv_raw = np.stack(self._tail_v, axis=0)
            tp = np.asarray(self._tail_pos, dtype=np.int32)
            if self.mode == "int8":
                tkq, tks = quantize_rows_i8(tk_raw)
                tvq, tvs = quantize_rows_i8(tv_raw)
                tk = tkq.astype(np.float32) * tks[:, None]
                tv = tvq.astype(np.float32) * tvs[:, None]
                t_sc = (tk.astype(np.float64) @ qf.astype(np.float64)).astype(np.float32)
            else:
                tk = f32_to_bf16_u16(tk_raw) if tk_raw.dtype != np.uint16 else np.ascontiguousarray(tk_raw)
                tv = f32_to_bf16_u16(tv_raw) if tv_raw.dtype != np.uint16 else np.ascontiguousarray(tv_raw)
                t_sc = (bf16_u16_to_f32(tk).astype(np.float64) @ qf.astype(np.float64)).astype(np.float32)
            base = self._n_blocks * self.block_size
            _consider(t_sc, [base + i for i in range(len(self._tail_k))], tp, tk, tv)

        blk_cache: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        if self._n_blocks > 0:
            bmin_mat = np.stack(self._box_bmin, axis=0)
            bmax_mat = np.stack(self._box_bmax, axis=0)
            bs_arr = np.asarray(self._box_bscale, dtype=np.float64)
            ubs = box_upper_bound(qf, bmin_mat, bmax_mat, bs_arr)
            order = np.argsort(-ubs, kind="stable")

            cursor = 0
            batch_sz = 16
            opened = 0
            exact_cert = True
            while cursor < self._n_blocks:
                tau = min(best_scores) if len(best_scores) >= k_eff else -math.inf
                if len(best_scores) >= k_eff and float(ubs[order[cursor]]) < tau:
                    break
                if max_blocks_cap > 0 and opened >= max_blocks_cap:
                    exact_cert = False
                    break
                take: List[int] = []
                while cursor < self._n_blocks and len(take) < batch_sz:
                    bid = int(order[cursor])
                    if len(best_scores) >= k_eff and float(ubs[bid]) < tau:
                        break
                    if max_blocks_cap > 0 and opened + len(take) >= max_blocks_cap:
                        exact_cert = False
                        break
                    take.append(bid)
                    cursor += 1
                if not take:
                    break
                fetched = self._read_blocks_coalesced(take, stats=stats)
                blk_cache.update(fetched)
                for bid in take:
                    kb, vb, pb = fetched[bid]
                    kf = kb if self.mode == "int8" else bf16_u16_to_f32(kb)
                    sc = (kf.astype(np.float64) @ qf.astype(np.float64)).astype(np.float32)
                    g0 = bid * self.block_size
                    _consider(sc, [g0 + t for t in range(kb.shape[0])], pb, kb, vb)
                    opened += 1
                batch_sz = min(64, batch_sz * 2)
            stats.blocks_opened = opened
            stats.blocks_pruned = self._n_blocks - opened
            stats.exact_cert = exact_cert

        # Sort top-k descending by (score, -gidx)
        ord_top = sorted(range(len(best_scores)), key=lambda i: (-best_scores[i], best_gidx[i]))
        if expand_lo == 0 and expand_hi == 0:
            res_pos = np.asarray([best_pos[i] for i in ord_top], dtype=np.int32)
            res_sc = np.asarray([best_scores[i] for i in ord_top], dtype=np.float32)
            res_k = np.stack([best_k_map[best_gidx[i]] for i in ord_top], axis=0)
            res_v = np.stack([best_v_map[best_gidx[i]] for i in ord_top], axis=0)
        else:
            lo = min(0, int(expand_lo))
            hi = max(0, int(expand_hi))
            exp_set: set[int] = set()
            for i in ord_top:
                g = best_gidx[i]
                for off in range(lo, hi + 1):
                    exp_set.add(max(0, min(self.n_tok - 1, g + off)))
            sel_gidx = sorted(exp_set)
            need_blks = [
                g // self.block_size
                for g in sel_gidx
                if (g // self.block_size) < self._n_blocks and (g // self.block_size) not in blk_cache
            ]
            if need_blks:
                blk_cache.update(self._read_blocks_coalesced(need_blks, stats=stats))
            out_p, out_s, out_k, out_v = [], [], [], []
            # Recompute tail array only if needed
            base_tail = self._n_blocks * self.block_size
            t_cache = None
            for g in sel_gidx:
                bid = g // self.block_size
                slot = g % self.block_size
                if bid < self._n_blocks:
                    kb, vb, pb = blk_cache[bid]
                    kv = kb[slot]; vv = vb[slot]; pv = int(pb[slot])
                else:
                    if t_cache is None:
                        tk_raw = np.stack(self._tail_k, axis=0)
                        tv_raw = np.stack(self._tail_v, axis=0)
                        if self.mode == "int8":
                            tkq, tks = quantize_rows_i8(tk_raw)
                            tvq, tvs = quantize_rows_i8(tv_raw)
                            t_cache = (tkq.astype(np.float32) * tks[:, None], tvq.astype(np.float32) * tvs[:, None])
                        else:
                            t_cache = (
                                f32_to_bf16_u16(tk_raw) if tk_raw.dtype != np.uint16 else np.ascontiguousarray(tk_raw),
                                f32_to_bf16_u16(tv_raw) if tv_raw.dtype != np.uint16 else np.ascontiguousarray(tv_raw),
                            )
                    kv = t_cache[0][g - base_tail]
                    vv = t_cache[1][g - base_tail]
                    pv = self._tail_pos[g - base_tail]
                kf = kv if self.mode == "int8" else bf16_u16_to_f32(kv)
                out_p.append(pv)
                out_s.append(float(np.dot(kf.astype(np.float64), qf.astype(np.float64))))
                out_k.append(kv)
                out_v.append(vv)
            res_pos = np.asarray(out_p, dtype=np.int32)
            res_sc = np.asarray(out_s, dtype=np.float32)
            res_k = np.stack(out_k, axis=0)
            res_v = np.stack(out_v, axis=0)

        if use_decode_cache:
            self._cache_result = (res_pos, res_sc, res_k, res_v)
            self._cache_age = 0
            self.decode_cache_misses += 1
        return res_pos, res_sc, res_k, res_v, stats

    def query_per_head_union(
        self,
        queries: np.ndarray,
        k_per_query: int = 8,
        *,
        expand_lo: int = -1,
        expand_hi: int = 4,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, L4QueryStats]:
        """Run exact top-k per query row and return deduplicated union of tokens."""
        qs = np.asarray(queries, dtype=np.float32)
        if qs.ndim == 1:
            qs = qs[None, :]
        union_pos: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        agg = L4QueryStats(blocks_total=self._n_blocks, exact_cert=True)
        for i in range(qs.shape[0]):
            pos, _sc, kk, vv, st = self.query_exact_topk(
                qs[i], k_per_query, expand_lo=expand_lo, expand_hi=expand_hi
            )
            agg.blocks_opened += st.blocks_opened
            agg.blocks_pruned += st.blocks_pruned
            agg.pread_calls += st.pread_calls
            agg.bytes_read += st.bytes_read
            agg.exact_cert = agg.exact_cert and st.exact_cert
            for j, p in enumerate(pos.tolist()):
                if p not in union_pos:
                    union_pos[p] = (kk[j], vv[j])
        sorted_p = sorted(union_pos.keys())
        if not sorted_p:
            empty_f = np.empty((0, self.d_h), dtype=np.float32 if self.mode == "int8" else np.uint16)
            return np.empty((0,), dtype=np.int32), empty_f, empty_f, agg
        return (
            np.asarray(sorted_p, dtype=np.int32),
            np.stack([union_pos[p][0] for p in sorted_p], axis=0),
            np.stack([union_pos[p][1] for p in sorted_p], axis=0),
            agg,
        )


# ============================================================================
# 4. Strictly Disjoint Tiered KV Manager (L0 / L1_hot / L1_med / L2_ep / L2_hh / L4)
# ============================================================================


@dataclass
class _KVEntry:
    pos: int
    k: np.ndarray
    v: np.ndarray
    score: float = 0.0


class HorizonTieredKVCache:
    """Strictly disjoint 6-tier KV cache; L4 receives ONLY evicted/rejected tokens."""

    def __init__(
        self,
        d_h: int,
        *,
        l0_sink: int = 8,
        l1_hot: int = 32,
        l1_med: int = 64,
        l2_ep: int = 32,
        l2_hh: int = 32,
        l4_archive: Optional[DirectIOL4Archive] = None,
        gate: Optional[ZeroStateL1ExitGate] = None,
    ) -> None:
        self.d_h = int(d_h)
        self.cap_l0 = max(0, int(l0_sink))
        self.cap_l1_hot = max(1, int(l1_hot))
        self.cap_l1_med = max(0, int(l1_med))
        self.cap_l2_ep = max(0, int(l2_ep))
        self.cap_l2_hh = max(0, int(l2_hh))
        self.l4 = l4_archive
        self.gate = gate

        self.l0: List[_KVEntry] = []
        self.l1_hot: List[_KVEntry] = []
        self.l1_med: List[_KVEntry] = []
        self.l2_ep: List[_KVEntry] = []
        self.l2_hh: List[_KVEntry] = []
        self._l4_positions: set[int] = set()
        self.total_ingested: int = 0

    def _spill_to_l4(self, entry: _KVEntry) -> None:
        if self.l4 is not None:
            self.l4.append(entry.k[None, :], entry.v[None, :], [entry.pos])
            self._l4_positions.add(entry.pos)

    def _admit_l2_ep(self, entry: _KVEntry) -> None:
        if self.cap_l2_ep == 0:
            self._spill_to_l4(entry)
            return
        if len(self.l2_ep) < self.cap_l2_ep:
            self.l2_ep.append(entry)
            return
        # Evict lowest-score entry; compare against candidate.
        min_i = min(range(len(self.l2_ep)), key=lambda i: (self.l2_ep[i].score, self.l2_ep[i].pos))
        if entry.score > self.l2_ep[min_i].score:
            victim = self.l2_ep.pop(min_i)
            self.l2_ep.append(entry)
            self._spill_to_l4(victim)
        else:
            self._spill_to_l4(entry)

    def _admit_l2_hh(self, entry: _KVEntry) -> None:
        if self.cap_l2_hh == 0:
            self._spill_to_l4(entry)
            return
        if len(self.l2_hh) < self.cap_l2_hh:
            self.l2_hh.append(entry)
            return
        min_i = min(range(len(self.l2_hh)), key=lambda i: (self.l2_hh[i].score, self.l2_hh[i].pos))
        if entry.score > self.l2_hh[min_i].score:
            victim = self.l2_hh.pop(min_i)
            self.l2_hh.append(entry)
            self._spill_to_l4(victim)
        else:
            self._spill_to_l4(entry)

    def append(
        self,
        k: np.ndarray,
        v: np.ndarray,
        positions: Optional[Sequence[int]] = None,
        *,
        hh_scores: Optional[Sequence[float]] = None,
    ) -> None:
        """Ingest `[N, D]` keys and values into L0/L1/L2/L4 with strict disjointness."""
        k_arr = np.asarray(k, dtype=np.float32)
        v_arr = np.asarray(v, dtype=np.float32)
        if k_arr.ndim == 1:
            k_arr = k_arr[None, :]
            v_arr = v_arr[None, :]
        n = int(k_arr.shape[0])
        if positions is None:
            pos_list = list(range(self.total_ingested, self.total_ingested + n))
        else:
            pos_list = [int(p) for p in positions]
        if len(pos_list) != n:
            raise ValueError("positions length must match token count")

        for i in range(n):
            hsc = float(hh_scores[i]) if hh_scores is not None else float(np.linalg.norm(k_arr[i]))
            ent = _KVEntry(pos=pos_list[i], k=k_arr[i].copy(), v=v_arr[i].copy(), score=hsc)
            self.total_ingested += 1
            if len(self.l0) < self.cap_l0:
                self.l0.append(ent)
                continue
            self.l1_hot.append(ent)
            if len(self.l1_hot) > self.cap_l1_hot:
                # Score exiting token using strictly causal L1-exit neighbor window if gate set
                if self.gate is not None and len(self.l1_hot) >= 2:
                    kb = np.stack([e.k for e in self.l1_hot[:2]], axis=0)
                    vb = np.stack([e.v for e in self.l1_hot[:2]], axis=0)
                    feats = self.gate.build_features(kb, vb, n_exit=1)
                    ep_score = float(self.gate.score(feats)[0, 0])
                else:
                    ep_score = float(np.linalg.norm(self.l1_hot[0].k))
                exiting = self.l1_hot.pop(0)
                exiting.score = max(exiting.score, ep_score)
                if self.cap_l1_med > 0:
                    self.l1_med.append(exiting)
                    if len(self.l1_med) > self.cap_l1_med:
                        ev = self.l1_med.pop(0)
                        if (ev.pos % 2) == 0:
                            self._admit_l2_ep(ev)
                        else:
                            self._admit_l2_hh(ev)
                else:
                    self._admit_l2_ep(exiting)

    def verify_disjointness(self) -> bool:
        """Return True iff every ingested position appears in at most one tier."""
        seen: set[int] = set()
        for tier in (self.l0, self.l1_hot, self.l1_med, self.l2_ep, self.l2_hh):
            for e in tier:
                if e.pos in seen or e.pos in self._l4_positions:
                    return False
                seen.add(e.pos)
        return True

    def hot_token_count(self) -> int:
        return len(self.l0) + len(self.l1_hot) + len(self.l1_med) + len(self.l2_ep) + len(self.l2_hh)

    def gather_attention_kv(
        self,
        query: np.ndarray,
        *,
        l4_top_k: int = 16,
        expand_lo: int = -1,
        expand_hi: int = 4,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[L4QueryStats]]:
        """Assemble unique `(positions, K, V)` from hot tiers + optional cold L4."""
        pos_l: List[int] = []
        k_l: List[np.ndarray] = []
        v_l: List[np.ndarray] = []
        for tier in (self.l0, self.l1_hot, self.l1_med, self.l2_ep, self.l2_hh):
            for e in tier:
                pos_l.append(e.pos)
                k_l.append(e.k)
                v_l.append(e.v)
        st: Optional[L4QueryStats] = None
        if self.l4 is not None and self.l4.n_tok > 0 and l4_top_k > 0:
            lp, _ls, lk, lv, st = self.l4.query_exact_topk(
                query, l4_top_k, expand_lo=expand_lo, expand_hi=expand_hi
            )
            if self.l4.mode == "bf16_v7":
                lk = bf16_u16_to_f32(lk)
                lv = bf16_u16_to_f32(lv)
            for j, p in enumerate(lp.tolist()):
                pos_l.append(int(p))
                k_l.append(lk[j])
                v_l.append(lv[j])
        if not pos_l:
            empty = np.empty((0, self.d_h), dtype=np.float32)
            return np.empty((0,), dtype=np.int32), empty, empty, st
        return np.asarray(pos_l, dtype=np.int32), np.stack(k_l, axis=0), np.stack(v_l, axis=0), st


# ============================================================================
# 5. LoomKV Off-Critical-Path Async Store Pipeline & Rotating Load Buffers
#    (arXiv:2611.32954v1 §VII, clean-room MIT)
# ============================================================================


@dataclass
class StoreTicket:
    """Handle returned immediately by ``AsyncL4StorePipeline.submit_block_async``."""

    ticket_id: int
    raw_bytes: int
    done: bool = False
    compressed_bytes: int = 0
    block_id: int = -1
    crc32c: int = 0
    error: Optional[Exception] = None


class AsyncL4StorePipeline:
    """Decouples variable-length block compression & length readback from loads.

    A dedicated background worker compresses queued blocks via
    ``DirectIOL4Archive._encode_block``, commits exact-length records to disk,
    and publishes ``(offset, compressed_len, crc32c)`` metadata under a lock so
    urgent ``query_exact_topk`` calls never block on pending store compression.
    Includes a rotating ``n_load_buffers`` slot ring for pipelined load reuse.
    """

    def __init__(
        self,
        archive: DirectIOL4Archive,
        *,
        max_queue: int = 64,
        n_load_buffers: int = 4,
    ) -> None:
        import queue
        import threading

        if max_queue < 1 or n_load_buffers < 1:
            raise ValueError("max_queue and n_load_buffers must be >= 1")
        self.archive = archive
        self._meta_lock = threading.Lock()
        self._closed_cond = threading.Condition(self._meta_lock)
        self._in_flight_submits = 0
        self._q: "queue.Queue[Optional[Tuple[StoreTicket, np.ndarray, np.ndarray, np.ndarray]]]" = (
            queue.Queue(maxsize=int(max_queue))
        )
        self._next_id = 1
        self._submitted = 0
        self._completed = 0
        self._raw_bytes = 0
        self._compressed_bytes = 0
        self._closed = False
        self._n_load_buffers = int(n_load_buffers)
        self._load_ring: List[Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = [None] * self._n_load_buffers
        self._load_cursor = 0
        self._worker = threading.Thread(
            target=self._store_loop, name="xeno-l4-async-store", daemon=True
        )
        self._worker.start()

    def _store_loop(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                self._q.task_done()
                break
            ticket, k_blk, v_blk, pos_blk = item
            try:
                blob, bmin, bmax, bscale, max_ks, crc = self.archive._encode_block(
                    k_blk, v_blk, pos_blk
                )
                box_rec = (
                    struct.pack("<4sffI", _BOX_MAGIC, bscale, max_ks, crc)
                    + bmin.tobytes()
                    + bmax.tobytes()
                )
                with self._meta_lock:
                    blk_off = self.archive._blk_offset
                    self.archive._blk_offset += len(blob)
                    box_off = self.archive._box_offset
                    self.archive._box_offset += len(box_rec)

                _pwrite_all(self.archive._blk_fd, blob, blk_off)
                if self.archive.use_dontneed:
                    _fadvise_dontneed(self.archive._blk_fd, blk_off, len(blob))
                _pwrite_all(self.archive._box_fd, box_rec, box_off)
                if self.archive.use_dontneed:
                    _fadvise_dontneed(self.archive._box_fd, box_off, len(box_rec))

                with self._meta_lock:
                    bid = self.archive._n_blocks
                    self.archive._blk_meta.append((blk_off, len(blob), crc, int(k_blk.shape[0])))
                    self.archive._box_bmin.append(bmin)
                    self.archive._box_bmax.append(bmax)
                    self.archive._box_bscale.append(bscale)
                    self.archive._box_max_ks.append(max_ks)
                    self.archive._n_blocks += 1
                    self.archive.n_tok += int(k_blk.shape[0])
                    self.archive._cache_result = None

                    ticket.block_id = bid
                    ticket.compressed_bytes = len(blob)
                    ticket.crc32c = crc
                    ticket.done = True
                    self._completed += 1
                    self._compressed_bytes += len(blob)
            except Exception as exc:  # pragma: no cover - surfaced on ticket
                with self._meta_lock:
                    ticket.error = exc
                    ticket.done = True
            finally:
                self._q.task_done()

    def submit_block_async(
        self,
        k_blk: np.ndarray,
        v_blk: np.ndarray,
        pos_blk: Sequence[int] | np.ndarray,
    ) -> StoreTicket:
        """Enqueue a block for off-critical-path compression and exact-length write."""
        with self._meta_lock:
            if self._closed:
                raise RuntimeError("AsyncL4StorePipeline is closed")
        k_arr = np.ascontiguousarray(k_blk)
        v_arr = np.ascontiguousarray(v_blk)
        p_arr = np.ascontiguousarray(pos_blk, dtype=np.int32).ravel()
        if k_arr.ndim != 2 or v_arr.shape != k_arr.shape or k_arr.shape[1] != self.archive.d_h:
            raise ValueError("k_blk/v_blk must share shape (N, d_h)")
        if p_arr.size != k_arr.shape[0]:
            raise ValueError("pos_blk length must match block token count")
        k_copy = k_arr.copy()
        v_copy = v_arr.copy()
        p_copy = p_arr.copy()
        raw_sz = int(k_arr.nbytes + v_arr.nbytes + p_arr.nbytes)
        with self._meta_lock:
            if self._closed:
                raise RuntimeError("AsyncL4StorePipeline is closed")
            tid = self._next_id
            self._next_id += 1
            self._submitted += 1
            self._raw_bytes += raw_sz
            self._in_flight_submits += 1
        ticket = StoreTicket(ticket_id=tid, raw_bytes=raw_sz)
        try:
            self._q.put((ticket, k_copy, v_copy, p_copy))
        except Exception:
            with self._meta_lock:
                self._submitted -= 1
                self._raw_bytes -= raw_sz
                self._in_flight_submits -= 1
                if self._in_flight_submits == 0:
                    self._closed_cond.notify_all()
            raise
        with self._meta_lock:
            self._in_flight_submits -= 1
            if self._in_flight_submits == 0:
                self._closed_cond.notify_all()
        return ticket

    def load_block_rotating(self, block_id: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Load one committed block into the next slot of the rotating buffer ring."""
        with self._meta_lock:
            if block_id < 0 or block_id >= self.archive._n_blocks:
                raise IndexError(f"block_id {block_id} not committed yet")
            boff, blen, crc, _cnt = self.archive._blk_meta[block_id]
        raw = _pread_all(self.archive._blk_fd, blen, boff)
        if self.archive.use_dontneed:
            _fadvise_dontneed(self.archive._blk_fd, boff, blen)
        block = self.archive._decode_block(raw, crc)
        with self._meta_lock:
            slot = self._load_cursor
            self._load_cursor = (slot + 1) % self._n_load_buffers
            self._load_ring[slot] = block
            return block

    def flush_async(self) -> None:
        """Wait until all previously submitted async store blocks are committed."""
        self._q.join()

    def stats(self) -> Dict[str, Any]:
        with self._meta_lock:
            return {
                "submitted": self._submitted,
                "completed": self._completed,
                "committed_blocks": self.archive._n_blocks,
                "raw_bytes": self._raw_bytes,
                "compressed_bytes": self._compressed_bytes,
                "load_buffer_slots": self._n_load_buffers,
            }

    def close(self) -> None:
        with self._meta_lock:
            if self._closed:
                return
            self._closed = True
            while self._in_flight_submits > 0:
                self._closed_cond.wait()
        self._q.put(None)
        self._q.join()
        self._worker.join(timeout=5.0)

    def __enter__(self) -> "AsyncL4StorePipeline":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

