"""Clustered post-RoPE KV super-pages for deep transformer layers (Issue #69).

In deep layers (L6-L23), chronological post-RoPE keys rotate across angular phases,
inflating chronological super-page bounding radii and reducing geometric pruning.
Re-packing keys into angular k-means clustered super-pages of `page_size` keys
tightens both AABB and L2-ball upper bounds while preserving 100% exact Top-K
scores and indices (0 recall misses vs brute-force attention).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

OUTWARD_EPS = 1.00002


@dataclass
class ClusteredKVSuperPages:
    """Exact Dual-Bound (AABB n L2-ball) clustered post-RoPE KV super-page index."""

    keys_sorted: np.ndarray     # [NP, P, D] float32
    orig_ids: np.ndarray        # [NP, P] int32
    valid_mask: np.ndarray      # [NP, P] bool
    centroids: np.ndarray       # [NP, D] float32
    radii: np.ndarray           # [NP] float32
    lo: np.ndarray              # [NP, D] float32
    hi: np.ndarray              # [NP, D] float32
    page_size: int
    n_keys: int

    @classmethod
    def build(
        cls,
        keys: np.ndarray,
        page_size: int = 64,
        clustered: bool = True,
        n_iters: int = 8,
        seed: int = 2765,
    ) -> "ClusteredKVSuperPages":
        K = np.ascontiguousarray(keys, dtype=np.float32)
        N, D = K.shape
        NP = (N + page_size - 1) // page_size

        if clustered and NP > 1:
            norms = np.linalg.norm(K, axis=1, keepdims=True)
            Kn = K / np.maximum(norms, 1e-8)
            rng = np.random.default_rng(seed)
            n_clusters = min(NP, max(2, N // page_size))
            init_idx = rng.choice(N, size=n_clusters, replace=False)
            C = Kn[init_idx].copy()
            labels = np.zeros(N, dtype=np.int32)
            for _ in range(n_iters):
                sims = Kn @ C.T
                labels = np.argmax(sims, axis=1).astype(np.int32)
                for c in range(n_clusters):
                    m = labels == c
                    if np.any(m):
                        v = Kn[m].mean(axis=0)
                        nrm = float(np.linalg.norm(v))
                        if nrm > 1e-8:
                            C[c] = v / nrm
            order = np.argsort(labels, kind="stable")
        else:
            order = np.arange(N, dtype=np.int32)

        pad = NP * page_size - N
        keys_ord = K[order]
        ids_ord = order.astype(np.int32)
        valid = np.ones(N, dtype=bool)
        if pad > 0:
            # Pad with the last valid key so AABB/L2 bounds stay tight, masked out at eval
            keys_ord = np.vstack([keys_ord, np.repeat(keys_ord[-1:], pad, axis=0)])
            ids_ord = np.concatenate([ids_ord, np.full(pad, -1, dtype=np.int32)])
            valid = np.concatenate([valid, np.zeros(pad, dtype=bool)])

        kp = keys_ord.reshape(NP, page_size, D)
        ip = ids_ord.reshape(NP, page_size)
        vp = valid.reshape(NP, page_size)

        centroids = kp.mean(axis=1)
        radii = (np.linalg.norm(kp - centroids[:, None, :], axis=2).max(axis=1) * OUTWARD_EPS).astype(np.float32)
        lo = kp.min(axis=1)
        hi = kp.max(axis=1)
        return cls(
            keys_sorted=kp,
            orig_ids=ip,
            valid_mask=vp,
            centroids=centroids,
            radii=radii,
            lo=lo,
            hi=hi,
            page_size=page_size,
            n_keys=N,
        )

    def exact_topk(self, query: np.ndarray, k: int = 16) -> Tuple[np.ndarray, np.ndarray, float]:
        """Exact Top-K retrieval with Dual (AABB n L2-ball) super-page pruning.

        Returns `(top_ids, top_scores, pruned_pct)`.
        """
        q = np.asarray(query, dtype=np.float32).ravel()
        q_norm = float(np.linalg.norm(q))
        ub_ball = (self.centroids @ q) + q_norm * self.radii
        ub_aabb = np.maximum(self.lo * q, self.hi * q).sum(axis=1)
        ub = np.minimum(ub_ball, ub_aabb)
        ub = ub + np.abs(ub) * (OUTWARD_EPS - 1.0) + 1e-5

        page_order = np.argsort(-ub)
        best_scores = np.full(k, -np.inf, dtype=np.float32)
        best_ids = np.full(k, -1, dtype=np.int32)
        tau = -np.inf
        opened = 0

        for p in page_order:
            if ub[p] < tau:
                break
            opened += 1
            scores = self.keys_sorted[p] @ q
            vmask = self.valid_mask[p]
            if not np.all(vmask):
                scores = np.where(vmask, scores, -np.inf)
            cand_scores = np.concatenate([best_scores, scores])
            cand_ids = np.concatenate([best_ids, self.orig_ids[p]])
            top_idx = np.argpartition(-cand_scores, k)[:k]
            top_idx = top_idx[np.argsort(-cand_scores[top_idx])]
            best_scores = cand_scores[top_idx]
            best_ids = cand_ids[top_idx]
            tau = float(best_scores[-1])

        pruned_pct = 100.0 * (1.0 - opened / len(page_order))
        return best_ids, best_scores, pruned_pct

    def exact_topk_with_span(
        self,
        query: np.ndarray,
        k: int = 16,
        expand_lo: int = -1,
        expand_hi: int = 4,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Exact Top-K retrieval plus contiguous token-span expansion `[-lo..+hi]`.

        Returns `(expanded_ids, core_top_ids, core_top_scores, pruned_pct)`.
        """
        core_ids, core_scores, pruned_pct = self.exact_topk(query, k=k)
        lo = min(0, int(expand_lo))
        hi = max(0, int(expand_hi))
        exp: set[int] = set()
        for tid in core_ids.tolist():
            if tid < 0:
                continue
            for off in range(lo, hi + 1):
                exp.add(max(0, min(self.n_keys - 1, tid + off)))
        expanded_ids = np.asarray(sorted(exp), dtype=np.int32)
        return expanded_ids, core_ids, core_scores, pruned_pct

    def to_l4_archive(
        self,
        values: np.ndarray,
        disk_prefix: str,
        *,
        mode: str = "int8",
        unlink_on_close: bool = True,
    ):
        """Spill valid clustered super-page keys/values directly into a DirectIOL4Archive."""
        from .hkv_tier import DirectIOL4Archive

        v_arr = np.asarray(values, dtype=np.float32)
        flat_k = self.keys_sorted[self.valid_mask]
        flat_ids = self.orig_ids[self.valid_mask]
        arch = DirectIOL4Archive(
            d_h=int(flat_k.shape[1]),
            disk_prefix=disk_prefix,
            block_size=16,
            mode=mode,
            unlink_on_close=unlink_on_close,
        )
        arch.append(flat_k, v_arr[flat_ids], flat_ids)
        return arch
