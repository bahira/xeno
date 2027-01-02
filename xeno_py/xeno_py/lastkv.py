"""Clean-room pure-NumPy LastKV recurrence + LastKV x XENO-HKV L4 synergy.

SPDX-License-Identifier: MIT

Inspired by Zefan-Cai/LastKV (MIT):
  1. Chunk-recurrent KV sharing: only the final layer's K/V is kept for older
     completed chunks (`1/L` history), while the current and immediately
     preceding chunks retain per-layer K/V (2-chunk hot ring).
  2. Post-RoPE Q/K RMSNorm (applied AFTER rotary embedding).
  3. Alpha-blended previous chunk with per-head deep K/V scaling.
  4. Bottom-right causal masking for partial-chunk prefill (`T_q > 1`).
  5. Zero-copy `shared_v` online-softmax merge: keeps unscaled final-layer V and
     multiplies ONLY the `old` numerator by `deep_v_scale` post-reduction.
  6. Optional `DirectIOL4Archive` attachment per KV head: offloads `old` shared
     final-layer chunks to disk (`int8` or lossless `bf16_v7` with CRC32C),
     yielding `L`x smaller cold NVMe archives than per-layer L4.

Zero PyTorch imports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .hkv_tier import DirectIOL4Archive
from .prefix_kv_cache import bf16_u16_to_f32


def _sigmoid(x: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(arr, -60.0, 60.0)))


def rmsnorm(x: np.ndarray, weight: Optional[np.ndarray] = None, eps: float = 1e-5) -> np.ndarray:
    """Last-axis RMSNorm in float32 (matching LlamaRMSNorm)."""
    xf = np.asarray(x, dtype=np.float64)
    inv = 1.0 / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + float(eps))
    out = xf * inv
    if weight is not None:
        out = out * np.asarray(weight, dtype=np.float64)
    return out.astype(np.float32)


def apply_rope(x: np.ndarray, positions: np.ndarray, theta: float = 10000.0) -> np.ndarray:
    """Apply standard NeoX/Llama rotary embeddings to `(H, T, D)` array."""
    _h, _t, d = x.shape
    half = d // 2
    inv_freq = 1.0 / (float(theta) ** (np.arange(0, half, dtype=np.float64) / float(half)))
    pos = np.asarray(positions, dtype=np.float64).ravel()
    angles = pos[:, None] * inv_freq[None, :]  # (T, half)
    cos = np.cos(angles)[None, :, :]
    sin = np.sin(angles)[None, :, :]
    xf = np.asarray(x, dtype=np.float64)
    x1, x2 = xf[:, :, :half], xf[:, :, half : 2 * half]
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    if 2 * half < d:
        return np.concatenate([y1, y2, xf[:, :, 2 * half :]], axis=-1).astype(np.float32)
    return np.concatenate([y1, y2], axis=-1).astype(np.float32)


def _cat_kv(
    prev: Optional[Tuple[np.ndarray, np.ndarray]],
    curr: Tuple[np.ndarray, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    if prev is None:
        return (curr[0].copy(), curr[1].copy())
    return (
        np.concatenate([prev[0], curr[0]], axis=1),
        np.concatenate([prev[1], curr[1]], axis=1),
    )


@dataclass
class LastKVConfig:
    num_layers: int = 4
    num_heads: int = 4
    num_kv_heads: int = 2
    head_dim: int = 32
    chunk_size: int = 16
    use_qk_norm: bool = True
    deep_kv_rescale: bool = True
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0


@dataclass
class LastKVCache:
    """Shared final-layer history + bounded 2-chunk per-layer ring."""

    num_layers: int
    chunk_size: int
    seen_tokens: int = 0
    deep: Optional[Tuple[np.ndarray, np.ndarray]] = None
    previous: List[Optional[Tuple[np.ndarray, np.ndarray]]] = field(default_factory=list)
    current: List[Optional[Tuple[np.ndarray, np.ndarray]]] = field(default_factory=list)
    # Optional per-KV-head DirectIOL4Archive for LastKV x XENO-HKV L4 offload
    l4_archives: Optional[List[DirectIOL4Archive]] = None
    _deep_offloaded_tokens: int = 0

    def __post_init__(self) -> None:
        if not self.previous:
            self.previous = [None] * self.num_layers
        if not self.current:
            self.current = [None] * self.num_layers

    def commit_chunk(self) -> None:
        """Advance chunk boundary: push `current[-1]` to `deep`, rotate `previous`."""
        last_kv = self.current[-1]
        if last_kv is None:
            raise ValueError("Cannot commit empty chunk")
        if last_kv[0].shape[1] != self.chunk_size or last_kv[1].shape[1] != self.chunk_size:
            raise ValueError(
                f"Cannot commit partial chunk: expected length {self.chunk_size}, "
                f"got K={last_kv[0].shape[1]} V={last_kv[1].shape[1]}"
            )
        # Append final layer's K/V to shared deep history.
        self.deep = _cat_kv(self.deep, last_kv)
        # If L4 archives are attached, spill anything older than the most recent
        # completed chunk (which stays hot for blending into `previous`).
        if self.l4_archives is not None and self.deep is not None:
            dk, dv = self.deep
            old_len = max(0, dk.shape[1] - self.chunk_size)
            if old_len > 0:
                n_kv = dk.shape[0]
                if len(self.l4_archives) != n_kv:
                    raise ValueError(f"Expected {n_kv} l4_archives, got {len(self.l4_archives)}")
                pos = np.arange(
                    self._deep_offloaded_tokens,
                    self._deep_offloaded_tokens + old_len,
                    dtype=np.int32,
                )
                for h in range(n_kv):
                    self.l4_archives[h].append(dk[h, :old_len], dv[h, :old_len], pos)
                self._deep_offloaded_tokens += old_len
                self.deep = (dk[:, old_len:].copy(), dv[:, old_len:].copy())

        self.previous = list(self.current)
        self.current = [None] * self.num_layers

    def kv_memory_report(
        self, n_kv_heads: int, head_dim: int, elem_bytes: int = 2
    ) -> Dict[str, Any]:
        """Exact byte comparison vs full per-layer KV cache."""
        bptl = 2 * int(n_kv_heads) * int(head_dim) * int(elem_bytes)
        full = bptl * self.num_layers * self.seen_tokens
        ring_toks = min(self.seen_tokens, 2 * self.chunk_size)
        hot_ring = bptl * self.num_layers * ring_toks
        ram_deep = (bptl * int(self.deep[0].shape[1])) if self.deep is not None else 0
        cold_l4 = bptl * self._deep_offloaded_tokens
        cold_disk_actual = (
            sum(a._stored_disk_bytes for a in self.l4_archives)
            if self.l4_archives is not None
            else 0
        )
        total = hot_ring + ram_deep + cold_l4
        return {
            "seen_tokens": int(self.seen_tokens),
            "standard_full_kv_bytes": int(full),
            "lastkv_hot_ring_bytes": int(hot_ring),
            "lastkv_ram_deep_bytes": int(ram_deep),
            "lastkv_cold_l4_logical_bytes": int(cold_l4),
            "lastkv_cold_l4_disk_bytes": int(cold_disk_actual),
            "lastkv_total_logical_bytes": int(total),
            "compression_ratio": (float(full) / float(total)) if total > 0 else 1.0,
            "cold_l4_savings_x": float(self.num_layers),
        }


def _shared_v_online_merge(
    q_h: np.ndarray,           # (T_q, D)
    old_k: Optional[np.ndarray],
    old_v: Optional[np.ndarray],
    deep_v_scale: float,
    prev_k: Optional[np.ndarray],
    prev_v: Optional[np.ndarray],
    curr_k: np.ndarray,        # (n_curr, D)
    curr_v: np.ndarray,        # (n_curr, D)
    attn_scale: float,
) -> np.ndarray:
    """Exact online-softmax merge keeping raw unscaled `old_v`."""
    t_q, d_h = q_h.shape
    n_curr = curr_k.shape[0]
    curr_off = n_curr - t_q
    qf = q_h.astype(np.float64)
    out = np.empty((t_q, d_h), dtype=np.float32)

    has_old = old_k is not None and old_k.shape[0] > 0
    has_prev = prev_k is not None and prev_k.shape[0] > 0

    for r in range(t_q):
        qr = qf[r]
        if has_old:
            s_old = (old_k.astype(np.float64) @ qr) * attn_scale
            m_old = float(s_old.max())
            e_old = np.exp(s_old - m_old)
            l_old = float(e_old.sum())
            num_old = e_old @ old_v.astype(np.float64)
        else:
            m_old = -math.inf
            l_old = 0.0
            num_old = None

        parts_s = []
        parts_v = []
        if has_prev:
            parts_s.append((prev_k.astype(np.float64) @ qr) * attn_scale)
            parts_v.append(prev_v.astype(np.float64))
        c_lim = curr_off + r + 1
        parts_s.append((curr_k[:c_lim].astype(np.float64) @ qr) * attn_scale)
        parts_v.append(curr_v[:c_lim].astype(np.float64))

        s_loc = np.concatenate(parts_s, axis=0)
        v_loc = np.concatenate(parts_v, axis=0)
        m_loc = float(s_loc.max())
        e_loc = np.exp(s_loc - m_loc)
        l_loc = float(e_loc.sum())
        num_loc = e_loc @ v_loc

        m_all = max(m_old, m_loc)
        w_old = math.exp(m_old - m_all) if l_old > 0.0 else 0.0
        w_loc = math.exp(m_loc - m_all)
        denom = w_old * l_old + w_loc * l_loc
        if num_old is not None:
            out[r] = (((w_old * float(deep_v_scale)) * num_old + w_loc * num_loc) / denom).astype(np.float32)
        else:
            out[r] = ((w_loc * num_loc) / denom).astype(np.float32)
    return out


class LastKVAttention:
    """Single-layer pure-NumPy LastKV attention with post-RoPE QK-norm."""

    def __init__(self, cfg: LastKVConfig, layer_idx: int, seed: int = 0) -> None:
        self.cfg = cfg
        self.layer_idx = layer_idx
        rng = np.random.default_rng(seed + layer_idx * 97)
        hidden = cfg.num_heads * cfg.head_dim
        kv_dim = cfg.num_kv_heads * cfg.head_dim
        sc = 1.0 / math.sqrt(float(hidden))
        self.wq = rng.normal(0.0, sc, (hidden, hidden)).astype(np.float32)
        self.wk = rng.normal(0.0, sc, (hidden, kv_dim)).astype(np.float32)
        self.wv = rng.normal(0.0, sc, (hidden, kv_dim)).astype(np.float32)
        self.wo = rng.normal(0.0, sc, (hidden, hidden)).astype(np.float32)
        self.q_norm_w = rng.uniform(0.8, 1.2, cfg.head_dim).astype(np.float32)
        self.k_norm_w = rng.uniform(0.8, 1.2, cfg.head_dim).astype(np.float32)
        self.prev_chunk_alphas = rng.uniform(-1.0, 1.0, cfg.num_kv_heads).astype(np.float32)
        self.deep_v_scale = rng.uniform(0.15, 0.85, cfg.num_kv_heads).astype(np.float32)

    def forward(
        self,
        x: np.ndarray,                 # (T, H*D)
        positions: np.ndarray,         # (T,)
        cache: LastKVCache,
        *,
        shared_v: bool = True,
        l4_top_k: int = 0,
    ) -> np.ndarray:
        cfg = self.cfg
        t_len = x.shape[0]
        H, G, D = cfg.num_heads, cfg.num_kv_heads, cfg.head_dim
        rep = H // G

        q = (x @ self.wq).reshape(t_len, H, D).transpose(1, 0, 2)  # (H, T, D)
        k = (x @ self.wk).reshape(t_len, G, D).transpose(1, 0, 2)  # (G, T, D)
        v = (x @ self.wv).reshape(t_len, G, D).transpose(1, 0, 2)  # (G, T, D)

        # LastKV invariant: normalize Q/K AFTER RoPE!
        q = apply_rope(q, positions, theta=cfg.rope_theta)
        k = apply_rope(k, positions, theta=cfg.rope_theta)
        if cfg.use_qk_norm:
            q = rmsnorm(q, self.q_norm_w, eps=cfg.rms_norm_eps)
            k = rmsnorm(k, self.k_norm_w, eps=cfg.rms_norm_eps)

        curr_kv = _cat_kv(cache.current[self.layer_idx], (k, v))
        cache.current[self.layer_idx] = curr_kv
        curr_k, curr_v = curr_kv

        old_k: Optional[np.ndarray] = None
        old_v: Optional[np.ndarray] = None
        prev_k: Optional[np.ndarray] = None
        prev_v: Optional[np.ndarray] = None

        if cache.deep is not None:
            dk, dv = cache.deep
            old_len = dk.shape[1] - cfg.chunk_size
            if old_len < 0:
                raise ValueError(
                    f"cache.deep length {dk.shape[1]} < chunk_size {cfg.chunk_size}"
                )
            if old_len > 0:
                old_k = dk[:, :old_len]
                old_v = dv[:, :old_len]
            prev_pair = cache.previous[self.layer_idx]
            if prev_pair is None:
                raise ValueError(
                    f"cache.previous[{self.layer_idx}] is None while cache.deep is populated"
                )
            pk_loc, pv_loc = prev_pair
            alpha = _sigmoid(self.prev_chunk_alphas).astype(np.float32)[:, None, None]
            dvs = self.deep_v_scale[:, None, None] if cfg.deep_kv_rescale else np.ones((G, 1, 1), dtype=np.float32)
            prev_k = alpha * dk[:, old_len:] + (1.0 - alpha) * pk_loc
            prev_v = alpha * (dvs * dv[:, old_len:]) + (1.0 - alpha) * pv_loc

        attn_scale = 1.0 / math.sqrt(float(D))
        out = np.empty((H, t_len, D), dtype=np.float32)
        for h in range(H):
            g = h // rep
            dvs_g = float(self.deep_v_scale[g]) if cfg.deep_kv_rescale else 1.0
            ok_g = old_k[g] if old_k is not None else None
            ov_g = old_v[g] if old_v is not None else None

            # Optional L4 cold retrieval over offloaded shared deep history
            if cache.l4_archives is not None and l4_top_k > 0 and cache.l4_archives[g].n_tok > 0:
                arch = cache.l4_archives[g]
                seen_pos: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
                for qt in range(t_len):
                    ps, _ss, lk_t, lv_t, _st = arch.query_exact_topk(q[h, qt], k=l4_top_k)
                    if arch.mode == "bf16_v7":
                        lk_t = bf16_u16_to_f32(lk_t)
                        lv_t = bf16_u16_to_f32(lv_t)
                    for idx_p, pos_val in enumerate(np.asarray(ps).tolist()):
                        pi = int(pos_val)
                        if pi not in seen_pos:
                            seen_pos[pi] = (lk_t[idx_p], lv_t[idx_p])
                if seen_pos:
                    ordered_keys = sorted(seen_pos.keys())
                    lk = np.stack([seen_pos[pi][0] for pi in ordered_keys], axis=0)
                    lv = np.stack([seen_pos[pi][1] for pi in ordered_keys], axis=0)
                    if ok_g is not None:
                        ok_g = np.concatenate([lk, ok_g], axis=0)
                        ov_g = np.concatenate([lv, ov_g], axis=0)
                    else:
                        ok_g, ov_g = lk, lv

            pk_g = prev_k[g] if prev_k is not None else None
            pv_g = prev_v[g] if prev_v is not None else None
            if shared_v:
                out[h] = _shared_v_online_merge(
                    q[h], ok_g, ov_g, dvs_g, pk_g, pv_g, curr_k[g], curr_v[g], attn_scale
                )
            else:
                ks_l = ([ok_g] if ok_g is not None else []) + ([pk_g] if pk_g is not None else []) + [curr_k[g]]
                vs_l = ([ov_g * dvs_g] if ov_g is not None else []) + ([pv_g] if pv_g is not None else []) + [curr_v[g]]
                fk = np.concatenate(ks_l, axis=0).astype(np.float64)
                fv = np.concatenate(vs_l, axis=0).astype(np.float64)
                kl = fk.shape[0]
                scores = (q[h].astype(np.float64) @ fk.T) * attn_scale
                if t_len > 1:
                    qpos = np.arange(t_len)[:, None] + (kl - t_len)
                    kpos = np.arange(kl)[None, :]
                    scores = np.where(kpos <= qpos, scores, -np.inf)
                scores -= scores.max(axis=-1, keepdims=True)
                p = np.exp(scores)
                p /= p.sum(axis=-1, keepdims=True)
                out[h] = (p @ fv).astype(np.float32)

        return out.transpose(1, 0, 2).reshape(t_len, H * D) @ self.wo


class LastKVStack:
    """Multi-layer LastKV forward engine with exact chunk-boundary splitting."""

    def __init__(self, cfg: LastKVConfig, seed: int = 17) -> None:
        self.cfg = cfg
        self.layers = [LastKVAttention(cfg, li, seed=seed) for li in range(cfg.num_layers)]

    def new_cache(self, l4_archives: Optional[List[DirectIOL4Archive]] = None) -> LastKVCache:
        return LastKVCache(self.cfg.num_layers, self.cfg.chunk_size, l4_archives=l4_archives)

    def forward(
        self,
        hidden: np.ndarray,
        cache: Optional[LastKVCache] = None,
        *,
        shared_v: bool = True,
        l4_top_k: int = 0,
    ) -> Tuple[np.ndarray, LastKVCache]:
        if cache is None:
            cache = self.new_cache()
        total_len = hidden.shape[0]
        outputs: List[np.ndarray] = []
        start = 0
        while start < total_len:
            rem_chunk = self.cfg.chunk_size - (cache.seen_tokens % self.cfg.chunk_size)
            take = min(total_len - start, rem_chunk)
            chunk = np.asarray(hidden[start : start + take], dtype=np.float32)
            positions = np.arange(cache.seen_tokens, cache.seen_tokens + take, dtype=np.int32)
            for layer in self.layers:
                chunk = chunk + layer.forward(
                    chunk, positions, cache, shared_v=shared_v, l4_top_k=l4_top_k
                )
            outputs.append(chunk)
            cache.seen_tokens += take
            if cache.seen_tokens % self.cfg.chunk_size == 0:
                cache.commit_chunk()
            start += take
        return np.concatenate(outputs, axis=0), cache
