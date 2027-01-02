"""DFlash speculative tree decoding, hybrid conv/KV tree state, and hot-tier vocab head.

Pure Python + NumPy implementation (no PyTorch/Hugging Face/network dependencies).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import heapq
import json
import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .hybrid_state import classify_layers

try:
    from .fwht import fwht_last_axis as _fwht_last_axis
except Exception:  # pragma: no cover - fallback when standalone
    _fwht_last_axis = None

__all__ = [
    "DraftTree",
    "ancestor_mask",
    "build_dynamic_tree",
    "rooflined_tree_k",
    "verify_tree_greedy",
    "verify_tree_rejection",
    "TreePromptLookupDrafter",
    "HybridConvKVState",
    "HotTierVocabHead",
    "AdaptiveSpecBudget",
    "STOP_MAX_POS",
    "STOP_N_FEAT",
    "SurvivalStopModel",
    "q_age_relax",
    "regime_draft_temp",
    "survival_predict",
    "survival_choose_depth",
    "JsonShadowSuffixDrafter",
    "verify_drafter_target_binding",
    "dice_hash64",
    "dice_u01",
    "dice_gumbel_draws",
    "dice_score_candidates",
    "build_dice_tree",
    "verify_tree_dice_gumbel",
]


def _pure_fwht_last_axis(x: np.ndarray, d_pad: Optional[int] = None, *, dtype=np.float64) -> np.ndarray:
    """Pure-NumPy orthonormal Walsh-Hadamard transform along the last axis."""
    arr = np.asarray(x, dtype=dtype)
    cols = arr.shape[-1]
    n = cols if d_pad is None else int(d_pad)
    if n < cols or n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"d_pad ({n}) must be a power of 2 >= last axis ({cols})")
    lead = arr.shape[:-1]
    m = int(np.prod(lead)) if lead else 1
    buf = np.zeros((m, n), dtype=dtype)
    buf[:, :cols] = arr.reshape(m, cols)
    h = 1
    while h < n:
        view = buf.reshape(m, n // (2 * h), 2, h)
        a = view[:, :, 0, :].copy()
        b = view[:, :, 1, :]
        view[:, :, 0, :] = a + b
        view[:, :, 1, :] = a - b
        h *= 2
    buf *= dtype(1.0 / math.sqrt(float(n)))
    return buf.reshape(lead + (n,))


def _apply_fwht(x: np.ndarray, d_pad: int) -> np.ndarray:
    if _fwht_last_axis is not None:
        return np.asarray(_fwht_last_axis(x, d_pad=d_pad, dtype=np.float64, normalize=True), dtype=np.float64)
    return _pure_fwht_last_axis(x, d_pad=d_pad, dtype=np.float64)


def ancestor_mask(parents: Sequence[int] | np.ndarray) -> np.ndarray:
    """Build boolean ancestor matrix ``anc[i, j] == True`` iff ``j`` is an ancestor of ``i``.

    Includes self (``anc[i, i] == True``). Enforces topological ordering:
    ``parents[0] == -1`` and ``0 <= parents[i] < i`` for all ``i > 0``.
    """
    p = np.asarray(parents, dtype=np.int64)
    if p.ndim != 1:
        raise ValueError(f"parents must be 1D, got shape {p.shape}")
    k = int(p.shape[0])
    if k == 0:
        return np.zeros((0, 0), dtype=bool)
    if p[0] != -1:
        raise ValueError(f"root parent must be -1, got {p[0]}")
    anc = np.zeros((k, k), dtype=bool)
    anc[0, 0] = True
    for i in range(1, k):
        pi = int(p[i])
        if pi < 0 or pi >= i:
            raise ValueError(f"invalid parent {pi} at node {i} (must satisfy 0 <= parent < i)")
        anc[i] = anc[pi]
        anc[i, i] = True
    return anc


@dataclass
class DraftTree:
    """Connected, topologically ordered speculative draft tree."""

    token_ids: np.ndarray
    parents: np.ndarray
    draft_probs: np.ndarray
    path_probs: np.ndarray
    anc_mask: np.ndarray

    def __post_init__(self) -> None:
        self.token_ids = np.asarray(self.token_ids, dtype=np.int64)
        self.parents = np.asarray(self.parents, dtype=np.int64)
        self.draft_probs = np.asarray(self.draft_probs, dtype=np.float64)
        self.path_probs = np.asarray(self.path_probs, dtype=np.float64)
        self.anc_mask = np.asarray(self.anc_mask, dtype=bool)
        k = int(self.token_ids.shape[0])
        if (
            self.token_ids.ndim != 1
            or self.parents.shape != (k,)
            or self.draft_probs.shape != (k,)
            or self.path_probs.shape != (k,)
            or self.anc_mask.shape != (k, k)
        ):
            raise ValueError("inconsistent DraftTree array shapes")

    def __len__(self) -> int:
        return int(self.token_ids.shape[0])

    def children_map(self) -> List[List[int]]:
        """Return adjacency list mapping each node index to its direct children."""
        k = len(self)
        children: List[List[int]] = [[] for _ in range(k)]
        for i in range(1, k):
            children[int(self.parents[i])].append(i)
        return children

    def depths(self) -> np.ndarray:
        """Return 0-based depth of each node from root."""
        k = len(self)
        d = np.zeros(k, dtype=np.int64)
        for i in range(1, k):
            d[i] = d[int(self.parents[i])] + 1
        return d


def build_dynamic_tree(
    cand_ids: Sequence[int] | np.ndarray,
    cand_probs: Sequence[float] | np.ndarray,
    k: int,
    parent_indices: Optional[Sequence[int] | np.ndarray] = None,
) -> DraftTree:
    """Select a connected top-K tree by monotone cumulative path probability.

    Each node satisfies ``P(v) = P(parent(v)) * p(v | parent(v)) <= P(parent(v))``.
    Supports:
    - Flat candidate arrays (1D ``cand_ids``, ``cand_probs``) with explicit
      ``parent_indices`` (``parent_indices[0] == -1``, ``0 <= parent_indices[i] < i``).
    - Linear 1D candidate chain when ``parent_indices is None``.
    - 2D candidate grid ``[L, B]`` when ``parent_indices is None``, where node ``0``
      is ``cand_ids[0, 0]`` and row ``d`` expands from the highest-probability
      candidates of row ``d - 1``.
    """
    k_int = int(k)
    if k_int <= 0:
        raise ValueError(f"k must be positive, got {k_int}")

    ids_arr = np.asarray(cand_ids, dtype=np.int64)
    probs_arr = np.asarray(cand_probs, dtype=np.float64)
    if ids_arr.shape != probs_arr.shape:
        raise ValueError(f"cand_ids shape {ids_arr.shape} != cand_probs shape {probs_arr.shape}")
    if ids_arr.size == 0:
        raise ValueError("cand_ids must be non-empty")

    if parent_indices is None:
        if ids_arr.ndim == 1:
            n = int(ids_arr.shape[0])
            flat_ids = ids_arr
            flat_probs = np.clip(probs_arr, 0.0, 1.0)
            flat_parents = np.empty(n, dtype=np.int64)
            flat_parents[0] = -1
            if n > 1:
                flat_parents[1:] = np.arange(n - 1, dtype=np.int64)
        elif ids_arr.ndim == 2:
            levels, width = ids_arr.shape
            if width == 0:
                raise ValueError("2D cand_ids must have width >= 1")
            id_list: List[int] = [int(ids_arr[0, 0])]
            p_list: List[float] = [1.0]
            par_list: List[int] = [-1]
            prev_row_nodes = [0]
            for d in range(1, levels):
                row_probs = np.clip(probs_arr[d], 0.0, 1.0)
                next_row_nodes: List[int] = []
                for pnode in prev_row_nodes:
                    for b in range(width):
                        next_row_nodes.append(len(id_list))
                        id_list.append(int(ids_arr[d, b]))
                        p_list.append(float(row_probs[b]))
                        par_list.append(pnode)
                prev_row_nodes = next_row_nodes
            flat_ids = np.asarray(id_list, dtype=np.int64)
            flat_probs = np.asarray(p_list, dtype=np.float64)
            flat_parents = np.asarray(par_list, dtype=np.int64)
        else:
            raise ValueError(f"unsupported cand_ids ndim={ids_arr.ndim} without parent_indices")
    else:
        if ids_arr.ndim != 1:
            raise ValueError("cand_ids must be 1D when parent_indices is provided")
        flat_ids = ids_arr
        flat_probs = np.clip(probs_arr, 0.0, 1.0)
        flat_parents = np.asarray(parent_indices, dtype=np.int64)
        if flat_parents.shape != flat_ids.shape:
            raise ValueError(
                f"parent_indices shape {flat_parents.shape} != cand_ids shape {flat_ids.shape}"
            )
        if flat_parents[0] != -1:
            raise ValueError(f"root parent_indices[0] must be -1, got {flat_parents[0]}")
        for i in range(1, len(flat_parents)):
            pi = int(flat_parents[i])
            if pi < 0 or pi >= i:
                raise ValueError(f"invalid parent_indices[{i}]={pi} (must satisfy 0 <= parent < i)")

    n = int(flat_ids.shape[0])
    # Compute cumulative path probabilities in topological order.
    cum_probs = np.empty(n, dtype=np.float64)
    cum_probs[0] = 1.0
    children: List[List[int]] = [[] for _ in range(n)]
    for i in range(1, n):
        pi = int(flat_parents[i])
        cum_probs[i] = cum_probs[pi] * float(flat_probs[i])
        children[pi].append(i)

    # Best-first expansion from root guarantees connectedness and monotonicity.
    target_k = min(k_int, n)
    selected: List[int] = [0]
    heap: List[Tuple[float, int]] = []
    for c in children[0]:
        heapq.heappush(heap, (-float(cum_probs[c]), c))

    while len(selected) < target_k and heap:
        _, node = heapq.heappop(heap)
        selected.append(node)
        for c in children[node]:
            heapq.heappush(heap, (-float(cum_probs[c]), c))

    # Sort selected original indices so every parent strictly precedes its children.
    selected.sort()
    remap = {orig: new for new, orig in enumerate(selected)}

    sel_ids = flat_ids[selected].copy()
    sel_parents = np.empty(len(selected), dtype=np.int64)
    sel_parents[0] = -1
    sel_draft = np.empty(len(selected), dtype=np.float64)
    sel_draft[0] = 1.0
    sel_path = np.empty(len(selected), dtype=np.float64)
    sel_path[0] = 1.0
    for new_i in range(1, len(selected)):
        orig_i = selected[new_i]
        sel_parents[new_i] = remap[int(flat_parents[orig_i])]
        sel_draft[new_i] = float(flat_probs[orig_i])
        sel_path[new_i] = sel_path[int(sel_parents[new_i])] * sel_draft[new_i]

    return DraftTree(
        token_ids=sel_ids,
        parents=sel_parents,
        draft_probs=sel_draft,
        path_probs=sel_path,
        anc_mask=ancestor_mask(sel_parents),
    )


def rooflined_tree_k(
    bw_gb_s: float,
    peak_tmac_s: float,
    tile_m: int = 16,
    weight_gb: float = 0.85,
    bpw: float = 4.0,
    max_k: int = 34,
) -> int:
    """Compute the roofline-optimal speculative tree size ``K`` for one decode pass.

    Balances weight-streaming time (``weight_gb / bw_gb_s``) against compute time
    per verified token (``2 * params / peak_rate``, with 1 MAC = 2 FLOPs and
    ``params = weight_gb * 1e9 / (bpw / 8)``), clamped to ``[1, max_k]``.
    """
    if bw_gb_s <= 0.0 or peak_tmac_s <= 0.0 or weight_gb <= 0.0 or bpw <= 0.0:
        raise ValueError("bw_gb_s, peak_tmac_s, weight_gb, and bpw must be positive")
    if tile_m <= 0 or max_k <= 0:
        raise ValueError("tile_m and max_k must be positive")

    bytes_per_param = float(bpw) / 8.0
    params = (float(weight_gb) * 1e9) / bytes_per_param
    t_mem = float(weight_gb) / float(bw_gb_s)
    t_comp_per_token = (2.0 * params) / (float(peak_tmac_s) * 1e12)
    k_ridge = math.ceil(t_mem / t_comp_per_token)
    return max(1, min(int(max_k), int(k_ridge)))


def verify_tree_greedy(
    tree: DraftTree,
    target_logits: np.ndarray,
) -> Tuple[List[int], List[int]]:
    """Exact greedy root-to-leaf verification plus 1 bonus target token.

    Returns ``(emitted_tokens, accepted_node_path)`` where ``accepted_node_path``
    always starts at root ``0`` and ``len(emitted_tokens) == len(accepted_node_path)``.
    """
    logits = np.asarray(target_logits)
    k = len(tree)
    if k == 0:
        raise ValueError("tree must be non-empty")
    if logits.ndim != 2 or logits.shape[0] != k:
        raise ValueError(f"target_logits must have shape [{k}, V], got {logits.shape}")

    children = tree.children_map()
    curr = 0
    accepted_path: List[int] = [0]
    emitted: List[int] = []

    while True:
        pred = int(np.argmax(logits[curr]))
        matched: Optional[int] = None
        for c in children[curr]:
            if int(tree.token_ids[c]) == pred:
                matched = c
                break
        emitted.append(pred)
        if matched is None:
            break
        accepted_path.append(matched)
        curr = matched

    return emitted, accepted_path


def _sanitize_probs(row: np.ndarray) -> np.ndarray:
    p = np.asarray(row, dtype=np.float64)
    p = np.where(np.isfinite(p) & (p > 0.0), p, 0.0)
    total = float(p.sum())
    if total <= 0.0:
        return np.full(p.shape, 1.0 / float(p.shape[0]), dtype=np.float64)
    if abs(total - 1.0) > 1e-12:
        p = p / total
    return p


def _sample_categorical(probs: np.ndarray, total: float, rng: np.random.Generator) -> int:
    u = float(rng.random()) * total
    cdf = np.cumsum(probs)
    idx = int(np.searchsorted(cdf, u, side="right"))
    if idx >= probs.shape[0]:
        idx = int(probs.shape[0] - 1)
    return idx


def verify_tree_rejection(
    tree: DraftTree,
    target_probs: np.ndarray,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[List[int], List[int]]:
    """Exact sequential tree modified rejection sampling (Leviathan 2022 / Chen 2023).

    At each visited node ``curr`` with residual target distribution ``p_rem``
    (initialized to ``target_probs[curr]`` and total remaining mass ``S``), each
    direct child ``c`` with token ``t`` and draft weight ``q`` is accepted with
    conditional probability ``min(p_rem[t], q) / S``. On rejection, the residual
    is updated via ``p_rem[t] = max(0.0, p_rem[t] - q)``. If all children are
    rejected, a bonus token is drawn from ``p_rem / S``.

    This yields exact marginal equivalence to ``target_probs[curr]`` at every
    visited node (including branching siblings, multi-level trees, duplicate
    tokens, and mismatched/zero-sum inputs).
    """
    probs = np.asarray(target_probs, dtype=np.float64)
    k = len(tree)
    if k == 0:
        raise ValueError("tree must be non-empty")
    if probs.ndim != 2 or probs.shape[0] != k:
        raise ValueError(f"target_probs must have shape [{k}, V], got {probs.shape}")
    if rng is None:
        rng = np.random.default_rng()

    vocab = int(probs.shape[1])
    if vocab == 0:
        raise ValueError("target_probs vocabulary dimension must be > 0")

    children = tree.children_map()
    curr = 0
    accepted_path: List[int] = [0]
    emitted: List[int] = []

    while True:
        p_rem = _sanitize_probs(probs[curr])
        remaining = float(p_rem.sum())
        accepted_child: Optional[int] = None

        for c in children[curr]:
            if remaining <= 0.0:
                break
            tok = int(tree.token_ids[c])
            if tok < 0 or tok >= vocab:
                continue
            q = float(tree.draft_probs[c])
            if not math.isfinite(q) or q <= 0.0:
                continue
            p_t = float(p_rem[tok])
            if p_t <= 0.0:
                continue
            mass = min(p_t, q)
            alpha = min(1.0, mass / remaining)
            if float(rng.random()) < alpha:
                accepted_child = c
                emitted.append(tok)
                accepted_path.append(c)
                break
            new_p_t = max(0.0, p_t - q)
            remaining -= p_t - new_p_t
            p_rem[tok] = new_p_t

        if accepted_child is not None:
            curr = accepted_child
            continue

        total = float(p_rem.sum())
        if total <= 0.0:
            # Degenerate zero-residual fallback (should not trigger when remaining > 0).
            fallback = _sanitize_probs(probs[curr])
            tok_bonus = _sample_categorical(fallback, float(fallback.sum()), rng)
        else:
            tok_bonus = _sample_categorical(p_rem, total, rng)
        emitted.append(tok_bonus)
        break

    return emitted, accepted_path


class TreePromptLookupDrafter:
    """Zero-weight multi-branch n-gram tree drafter generalizing prompt-lookup decoding."""

    def __init__(self, max_ngram: int = 6, max_branches: int = 4, max_depth: int = 8) -> None:
        if max_ngram <= 0 or max_branches <= 0 or max_depth <= 0:
            raise ValueError("max_ngram, max_branches, and max_depth must be positive")
        self.max_ngram = int(max_ngram)
        self.max_branches = int(max_branches)
        self.max_depth = int(max_depth)

    def _build_index(self, ctx: List[int]) -> Dict[Tuple[int, ...], Counter]:
        index: Dict[Tuple[int, ...], Counter] = {}
        n_ctx = len(ctx)
        max_n = min(self.max_ngram, n_ctx - 1)
        for n in range(1, max_n + 1):
            for pos in range(n_ctx - n):
                key = tuple(ctx[pos : pos + n])
                nxt = ctx[pos + n]
                counter = index.get(key)
                if counter is None:
                    counter = Counter()
                    index[key] = counter
                counter[nxt] += 1
        return index

    def _lookup(
        self,
        index: Dict[Tuple[int, ...], Counter],
        seq: List[int],
    ) -> List[Tuple[int, float]]:
        max_n = min(self.max_ngram, len(seq))
        for n in range(max_n, 0, -1):
            counter = index.get(tuple(seq[-n:]))
            if counter:
                total = float(sum(counter.values()))
                top = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))[: self.max_branches]
                return [(int(tok), float(cnt) / total) for tok, cnt in top]
        return []

    def draft(self, context_tokens: Sequence[int], k: int = 16) -> DraftTree:
        """Build a connected probability-weighted ``DraftTree`` from ``context_tokens``."""
        k_int = int(k)
        if k_int <= 0:
            raise ValueError(f"k must be positive, got {k_int}")
        ctx = [int(t) for t in context_tokens]
        if not ctx:
            raise ValueError("context_tokens must be non-empty")

        index = self._build_index(ctx)
        root_tok = ctx[-1]
        token_ids: List[int] = [root_tok]
        parents: List[int] = [-1]
        draft_probs: List[float] = [1.0]
        path_probs: List[float] = [1.0]
        suffixes: List[List[int]] = [ctx[-self.max_ngram :]]

        # Priority queue items: (-path_prob, depth, seq_tie, parent_idx, tok, draft_p, path_p)
        heap: List[Tuple[float, int, int, int, int, float, float]] = []
        tie = 0
        for tok, prob in self._lookup(index, suffixes[0]):
            heapq.heappush(heap, (-prob, 1, tie, 0, tok, prob, prob))
            tie += 1

        while len(token_ids) < k_int and heap:
            _, depth, _, parent_idx, tok, dprob, pprob = heapq.heappop(heap)
            node_idx = len(token_ids)
            token_ids.append(tok)
            parents.append(parent_idx)
            draft_probs.append(dprob)
            path_probs.append(pprob)

            new_suffix = (suffixes[parent_idx] + [tok])[-self.max_ngram :]
            suffixes.append(new_suffix)

            if depth < self.max_depth and len(token_ids) < k_int:
                for nxt_tok, nxt_prob in self._lookup(index, new_suffix):
                    nxt_path = pprob * nxt_prob
                    heapq.heappush(heap, (-nxt_path, depth + 1, tie, node_idx, nxt_tok, nxt_prob, nxt_path))
                    tie += 1

        return DraftTree(
            token_ids=np.asarray(token_ids, dtype=np.int64),
            parents=np.asarray(parents, dtype=np.int64),
            draft_probs=np.asarray(draft_probs, dtype=np.float64),
            path_probs=np.asarray(path_probs, dtype=np.float64),
            anc_mask=ancestor_mask(parents),
        )


class HybridConvKVState:
    """LFM3-compatible hybrid decode state manager supporting tree speculation.

    Directly consumes :func:`xeno_py.hybrid_state.classify_layers` to distinguish
    ``conv``, ``full_attention``, and ``sliding_attention`` layers.
    Guarantees zero sibling leakage via ancestor-indexed conv walks and
    ancestor-masked KV attention.
    """

    def __init__(self, config: Mapping[str, Any], dtype: Any = np.float64) -> None:
        self.config = dict(config)
        self.dtype = np.dtype(dtype)
        self.layers = classify_layers(self.config)
        self.conv_layers = set(self.layers["conv"])
        self.full_attn_layers = set(self.layers["full_attention"])
        self.sliding_attn_layers = set(self.layers["sliding_attention"])

        self.hidden_size = int(self.config.get("hidden_size", 0))
        self.num_kv_heads = int(self.config.get("num_key_value_heads", 1))
        self.head_dim = int(self.config.get("head_dim", 0))
        self.conv_l_cache = int(self.config.get("conv_L_cache", 1))
        self.sliding_window = int(self.config.get("sliding_window", 0))
        if self.conv_l_cache < 1:
            raise ValueError(f"conv_L_cache must be >= 1, got {self.conv_l_cache}")

        self.conv_state: Dict[int, np.ndarray] = {}
        self.kv_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        self.committed_len: int = 0
        self.reset()

    def reset(self) -> None:
        """Reset all layer states to an empty prefix."""
        hist_len = max(0, self.conv_l_cache - 1)
        self.conv_state = {
            idx: np.zeros((hist_len, self.hidden_size), dtype=self.dtype)
            for idx in self.layers["conv"]
        }
        self.kv_cache = {
            idx: (
                np.zeros((0, self.num_kv_heads, self.head_dim), dtype=self.dtype),
                np.zeros((0, self.num_kv_heads, self.head_dim), dtype=self.dtype),
            )
            for idx in self.layers["full_attention"] + self.layers["sliding_attention"]
        }
        self.committed_len = 0

    def _normalize_conv_weight(self, weight: np.ndarray, dim: int) -> np.ndarray:
        w = np.asarray(weight, dtype=self.dtype)
        l_k = self.conv_l_cache
        if w.ndim == 1:
            if w.shape[0] != l_k:
                raise ValueError(f"1D conv weight length {w.shape[0]} != conv_L_cache {l_k}")
            return np.broadcast_to(w[:, None], (l_k, dim)).copy()
        if w.ndim == 2:
            if w.shape == (l_k, dim):
                return w
            if w.shape == (dim, l_k):
                return w.T
            raise ValueError(f"conv weight shape {w.shape} incompatible with ({l_k}, {dim})")
        raise ValueError(f"conv weight must be 1D or 2D, got shape {w.shape}")

    def _normalize_kv(self, arr: np.ndarray) -> np.ndarray:
        x = np.asarray(arr, dtype=self.dtype)
        if x.ndim == 2:
            return x[:, None, :]
        if x.ndim == 3:
            return x
        raise ValueError(f"attention tensor must be 2D [K, D] or 3D [K, H, d], got {x.shape}")

    def conv_tree_step(
        self,
        layer_idx: int,
        tree_x: np.ndarray,
        weight: np.ndarray,
        tree: DraftTree,
    ) -> np.ndarray:
        """Compute causal depthwise conv over a tree without mutating committed state.

        Each node ``i`` gathers strictly its own ancestor chain from ``tree.parents``
        prepended with the committed prefix ring ``conv_state[layer_idx]``.
        """
        if layer_idx not in self.conv_layers:
            raise ValueError(f"layer {layer_idx} is not a conv layer")
        x = np.asarray(tree_x, dtype=self.dtype)
        k = len(tree)
        if x.ndim != 2 or x.shape[0] != k:
            raise ValueError(f"tree_x must have shape [{k}, D], got {x.shape}")
        dim = int(x.shape[1])
        w = self._normalize_conv_weight(weight, dim)
        l_k = self.conv_l_cache
        hist = self.conv_state[layer_idx]
        if hist.shape[1] != dim:
            raise ValueError(f"conv state dim {hist.shape[1]} != tree_x dim {dim}")

        out = np.empty((k, dim), dtype=self.dtype)
        parents = tree.parents
        for i in range(k):
            # Walk up parents collecting up to l_k inputs (newest last).
            chain: List[np.ndarray] = []
            cur = i
            while cur >= 0 and len(chain) < l_k:
                chain.append(x[cur])
                cur = int(parents[cur])
            chain.reverse()
            need_hist = l_k - len(chain)
            if need_hist > 0:
                if need_hist <= hist.shape[0]:
                    hist_slice = hist[hist.shape[0] - need_hist :]
                else:
                    pad = np.zeros((need_hist - hist.shape[0], dim), dtype=self.dtype)
                    hist_slice = np.concatenate([pad, hist], axis=0)
                window = np.concatenate([hist_slice, np.stack(chain, axis=0)], axis=0)
            else:
                window = np.stack(chain, axis=0)
            out[i] = np.sum(window * w, axis=0)
        return out

    def attn_tree_step(
        self,
        layer_idx: int,
        q_tree: np.ndarray,
        k_tree: np.ndarray,
        v_tree: np.ndarray,
        tree: DraftTree,
        scale: Optional[float] = None,
    ) -> np.ndarray:
        """Compute exact ancestor-masked attention over prefix KV + tree nodes.

        Supports both ``full_attention`` and ``sliding_attention`` layers and
        does not mutate committed state.
        """
        is_full = layer_idx in self.full_attn_layers
        is_slide = layer_idx in self.sliding_attn_layers
        if not (is_full or is_slide):
            raise ValueError(f"layer {layer_idx} is not an attention layer")

        squeeze_out = np.asarray(q_tree).ndim == 2
        q = self._normalize_kv(q_tree)
        k_new = self._normalize_kv(k_tree)
        v_new = self._normalize_kv(v_tree)
        n_nodes = len(tree)
        if q.shape[0] != n_nodes or k_new.shape[0] != n_nodes or v_new.shape[0] != n_nodes:
            raise ValueError("q_tree, k_tree, and v_tree must match len(tree)")

        k_hist, v_hist = self.kv_cache[layer_idx]
        if k_hist.shape[1] != k_new.shape[1] or k_hist.shape[2] != k_new.shape[2]:
            # Adapt empty initial cache if caller uses single-head 2D tensors.
            if k_hist.shape[0] == 0:
                k_hist = np.zeros((0, k_new.shape[1], k_new.shape[2]), dtype=self.dtype)
                v_hist = np.zeros((0, v_new.shape[1], v_new.shape[2]), dtype=self.dtype)
            else:
                raise ValueError("KV cache head/dim mismatch with incoming tree KV")

        t_hist = int(k_hist.shape[0])
        k_all = np.concatenate([k_hist, k_new], axis=0)  # [t_hist + K, H_kv, d]
        v_all = np.concatenate([v_hist, v_new], axis=0)
        h_q = int(q.shape[1])
        h_kv = int(k_all.shape[1])
        d_h = int(q.shape[2])
        if h_q % h_kv != 0:
            raise ValueError(f"num query heads ({h_q}) must be divisible by num kv heads ({h_kv})")
        if h_q != h_kv:
            rep = h_q // h_kv
            k_all = np.repeat(k_all, rep, axis=1)
            v_all = np.repeat(v_all, rep, axis=1)

        if scale is None:
            scale = 1.0 / math.sqrt(float(d_h))

        # Build exact visibility mask [K, t_hist + K].
        total_keys = t_hist + n_nodes
        mask = np.zeros((n_nodes, total_keys), dtype=bool)
        if t_hist > 0:
            mask[:, :t_hist] = True
        mask[:, t_hist:] = tree.anc_mask

        if is_slide and self.sliding_window > 0:
            depths = tree.depths()
            hist_pos = np.arange(t_hist, dtype=np.int64)
            node_pos = t_hist + depths
            key_pos = np.concatenate([hist_pos, node_pos])  # [t_hist + K]
            dist = node_pos[:, None] - key_pos[None, :]
            mask &= (dist >= 0) & (dist < self.sliding_window)

        # Compute scores in float64 for stability, cast back to self.dtype on return.
        q_f = q.astype(np.float64, copy=False)
        k_f = k_all.astype(np.float64, copy=False)
        v_f = v_all.astype(np.float64, copy=False)
        out = np.zeros((n_nodes, h_q, d_h), dtype=np.float64)

        for h in range(h_q):
            scores = (q_f[:, h, :] @ k_f[:, h, :].T) * float(scale)
            scores = np.where(mask, scores, -np.inf)
            row_max = np.max(scores, axis=1, keepdims=True)
            exp_s = np.exp(scores - row_max)
            exp_s = np.where(mask, exp_s, 0.0)
            denom = np.sum(exp_s, axis=1, keepdims=True)
            probs = exp_s / denom
            out[:, h, :] = probs @ v_f[:, h, :]

        res = out.astype(self.dtype, copy=False)
        if squeeze_out:
            return res[:, 0, :]
        return res

    def commit_branch(
        self,
        accepted_path: Sequence[int],
        tree_x_by_layer: Optional[Mapping[int, np.ndarray]] = None,
        kv_by_layer: Optional[Mapping[int, Tuple[np.ndarray, np.ndarray]]] = None,
    ) -> None:
        """Commit only the accepted root-to-leaf branch and discard all rejected siblings."""
        path = np.asarray(accepted_path, dtype=np.int64)
        if path.ndim != 1 or path.size == 0:
            raise ValueError("accepted_path must be a non-empty 1D sequence of node indices")

        if tree_x_by_layer is not None:
            hist_len = max(0, self.conv_l_cache - 1)
            for layer_idx, tree_x in tree_x_by_layer.items():
                if layer_idx not in self.conv_layers:
                    raise ValueError(f"layer {layer_idx} in tree_x_by_layer is not a conv layer")
                x_sel = np.asarray(tree_x, dtype=self.dtype)[path]
                if hist_len == 0:
                    self.conv_state[layer_idx] = np.zeros((0, x_sel.shape[1]), dtype=self.dtype)
                else:
                    combined = np.concatenate([self.conv_state[layer_idx], x_sel], axis=0)
                    self.conv_state[layer_idx] = combined[-hist_len:].copy()

        if kv_by_layer is not None:
            for layer_idx, (k_tree, v_tree) in kv_by_layer.items():
                is_full = layer_idx in self.full_attn_layers
                is_slide = layer_idx in self.sliding_attn_layers
                if not (is_full or is_slide):
                    raise ValueError(f"layer {layer_idx} in kv_by_layer is not an attention layer")
                k_sel = self._normalize_kv(k_tree)[path]
                v_sel = self._normalize_kv(v_tree)[path]
                k_hist, v_hist = self.kv_cache[layer_idx]
                if k_hist.shape[0] == 0:
                    k_comb, v_comb = k_sel.copy(), v_sel.copy()
                else:
                    k_comb = np.concatenate([k_hist, k_sel], axis=0)
                    v_comb = np.concatenate([v_hist, v_sel], axis=0)
                if is_slide and self.sliding_window > 0 and k_comb.shape[0] > self.sliding_window:
                    k_comb = k_comb[-self.sliding_window :].copy()
                    v_comb = v_comb[-self.sliding_window :].copy()
                self.kv_cache[layer_idx] = (k_comb, v_comb)

        self.committed_len += int(path.shape[0])

    def verify_against_fresh_prefix(
        self,
        prefix_x_by_layer: Optional[Mapping[int, np.ndarray]] = None,
        prefix_kv_by_layer: Optional[Mapping[int, Tuple[np.ndarray, np.ndarray]]] = None,
        conv_weights: Optional[Mapping[int, np.ndarray]] = None,
        q_probe_by_layer: Optional[Mapping[int, np.ndarray]] = None,
        x_probe_by_layer: Optional[Mapping[int, np.ndarray]] = None,
        scale: Optional[float] = None,
        atol: float = 1e-6,
    ) -> Dict[str, Any]:
        """Compare committed hybrid state against a fresh from-scratch linear prefix run."""
        fresh = HybridConvKVState(self.config, dtype=self.dtype)
        # Infer prefix length from provided arrays.
        t_len: Optional[int] = None
        if prefix_x_by_layer:
            for arr in prefix_x_by_layer.values():
                t_len = int(np.asarray(arr).shape[0])
                break
        if t_len is None and prefix_kv_by_layer:
            for k_arr, _ in prefix_kv_by_layer.values():
                t_len = int(np.asarray(k_arr).shape[0])
                break
        if t_len is None:
            raise ValueError("must supply prefix_x_by_layer or prefix_kv_by_layer")

        fresh.commit_branch(
            accepted_path=list(range(t_len)),
            tree_x_by_layer=prefix_x_by_layer,
            kv_by_layer=prefix_kv_by_layer,
        )

        per_layer_diff: Dict[int, float] = {}
        max_diff = 0.0

        for idx in self.layers["conv"]:
            if prefix_x_by_layer is not None and idx in prefix_x_by_layer:
                diff = float(np.max(np.abs(self.conv_state[idx] - fresh.conv_state[idx]))) if self.conv_state[idx].size else 0.0
                if x_probe_by_layer and conv_weights and idx in x_probe_by_layer and idx in conv_weights:
                    xp = np.asarray(x_probe_by_layer[idx], dtype=self.dtype)
                    probe_tree = build_dynamic_tree(np.arange(xp.shape[0]), np.ones(xp.shape[0]), xp.shape[0])
                    y_cur = self.conv_tree_step(idx, xp, conv_weights[idx], probe_tree)
                    y_ref = fresh.conv_tree_step(idx, xp, conv_weights[idx], probe_tree)
                    diff = max(diff, float(np.max(np.abs(y_cur - y_ref))))
                per_layer_diff[idx] = diff
                max_diff = max(max_diff, diff)

        for idx in self.layers["full_attention"] + self.layers["sliding_attention"]:
            if prefix_kv_by_layer is not None and idx in prefix_kv_by_layer:
                kc, vc = self.kv_cache[idx]
                kf, vf = fresh.kv_cache[idx]
                if kc.shape != kf.shape or vc.shape != vf.shape:
                    raise AssertionError(f"layer {idx} KV shape mismatch: {kc.shape} vs {kf.shape}")
                dk = float(np.max(np.abs(kc - kf))) if kc.size else 0.0
                dv = float(np.max(np.abs(vc - vf))) if vc.size else 0.0
                diff = max(dk, dv)
                if q_probe_by_layer and idx in q_probe_by_layer:
                    qp = np.asarray(q_probe_by_layer[idx], dtype=self.dtype)
                    if qp.ndim == 2:
                        if kc.shape[1] == 1:
                            k_p = np.zeros_like(qp)
                        else:
                            k_p = np.zeros((qp.shape[0], kc.shape[1], kc.shape[2]), dtype=self.dtype)
                    else:
                        k_p = np.zeros((qp.shape[0], kc.shape[1], kc.shape[2]), dtype=self.dtype)
                    v_p = np.zeros_like(k_p)
                    probe_tree = build_dynamic_tree(np.arange(qp.shape[0]), np.ones(qp.shape[0]), qp.shape[0])
                    y_cur = self.attn_tree_step(idx, qp, k_p, v_p, probe_tree, scale=scale)
                    y_ref = fresh.attn_tree_step(idx, qp, k_p, v_p, probe_tree, scale=scale)
                    diff = max(diff, float(np.max(np.abs(y_cur - y_ref))))
                per_layer_diff[idx] = diff
                max_diff = max(max_diff, diff)

        return {
            "max_abs_diff": max_diff,
            "per_layer_diff": per_layer_diff,
            "ok": bool(max_diff <= atol),
        }


class HotTierVocabHead:
    """Two-tier vocabulary LM head with exact Cauchy-Schwarz cold-tail pruning.

    Tier-0 holds the ``hot_size`` most frequent tokens (e.g., LFM3-DFlash2 48k/128k).
    The cold tail is ordered by descending row L2 norm so exact target argmax can
    prune provably dominated cold rows using the outward Cauchy-Schwarz bound
    ``||x||_2 * ||w||_2 * (1 + 1e-5)``.
    """

    def __init__(
        self,
        W: np.ndarray,
        freq_order: Optional[Sequence[int] | np.ndarray] = None,
        hot_size: Optional[int] = None,
        use_fwht: bool = False,
        fwht_seed: int = 0,
    ) -> None:
        w_arr = np.asarray(W, dtype=np.float64)
        if w_arr.ndim != 2 or w_arr.shape[0] == 0 or w_arr.shape[1] == 0:
            raise ValueError(f"W must be 2D non-empty [V, D], got shape {w_arr.shape}")
        v, d = int(w_arr.shape[0]), int(w_arr.shape[1])
        self.vocab_size = v
        self.dim = d

        if freq_order is None:
            order = np.arange(v, dtype=np.int64)
        else:
            order = np.asarray(freq_order, dtype=np.int64)
            if order.shape != (v,) or np.unique(order).shape[0] != v or order.min() < 0 or order.max() >= v:
                raise ValueError("freq_order must be a permutation of 0..V-1")

        if hot_size is None:
            h = min(v, max(1, (v * 3) // 8))
        else:
            h = int(hot_size)
            if h < 0 or h > v:
                raise ValueError(f"hot_size must be in [0, {v}], got {h}")
        self.hot_size = h

        self.use_fwht = bool(use_fwht)
        self._d_pad = 1 << (d - 1).bit_length() if d > 1 else 1
        if self.use_fwht:
            rng = np.random.default_rng(fwht_seed)
            self._signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=d)
        else:
            self._signs = None

        hot_ids = order[:h]
        cold_ids = order[h:]
        if cold_ids.size > 0:
            cold_norms_raw = np.linalg.norm(w_arr[cold_ids], axis=1)
            cold_sort = np.argsort(-cold_norms_raw, kind="mergesort")
            cold_ids = cold_ids[cold_sort]

        self.hot_to_orig = np.concatenate([hot_ids, cold_ids]).astype(np.int64, copy=False)
        self.orig_to_hot = np.empty(v, dtype=np.int64)
        self.orig_to_hot[self.hot_to_orig] = np.arange(v, dtype=np.int64)

        w_ordered = w_arr[self.hot_to_orig]
        if self.use_fwht:
            self.W_ordered = self.rotate(w_ordered)
        else:
            self.W_ordered = w_ordered

        self.row_norms = np.linalg.norm(self.W_ordered, axis=1)
        self.cold_norms = self.row_norms[self.hot_size :]

    def rotate(self, x: np.ndarray) -> np.ndarray:
        """Apply the orthogonal randomized FWHT rotation used by this head."""
        arr = np.asarray(x, dtype=np.float64)
        if not self.use_fwht or self._signs is None:
            return arr.copy()
        if arr.shape[-1] != self.dim:
            raise ValueError(f"last dim {arr.shape[-1]} != head dim {self.dim}")
        return _apply_fwht(arr * self._signs, self._d_pad)

    def draft_logits(self, x: np.ndarray) -> np.ndarray:
        """Evaluate ONLY the hot tier (Tier-0) logits for fast drafting."""
        q = self.rotate(x) if self.use_fwht else np.asarray(x, dtype=np.float64)
        w_hot = self.W_ordered[: self.hot_size]
        if q.ndim == 1:
            return w_hot @ q
        if q.ndim == 2:
            return q @ w_hot.T
        raise ValueError(f"x must be 1D [D] or 2D [B, D], got shape {q.shape}")

    def target_argmax_exact(self, x: np.ndarray) -> Tuple[int, float, Dict[str, Any]]:
        """Exact full-vocab argmax seeded from Tier-0 with outward Cauchy-Schwarz pruning.

        Returns ``(orig_token_id, best_score, stats_dict)``.
        """
        q = self.rotate(x) if self.use_fwht else np.asarray(x, dtype=np.float64)
        if q.ndim != 1:
            raise ValueError(f"x must be 1D, got shape {q.shape}")
        x_norm = float(np.linalg.norm(q))

        rows_eval = 0
        if self.hot_size > 0:
            hot_scores = self.W_ordered[: self.hot_size] @ q
            best_local = int(np.argmax(hot_scores))
            m_best = float(hot_scores[best_local])
            rows_eval += self.hot_size
        else:
            best_local = -1
            m_best = -np.inf

        n_cold = int(self.cold_norms.shape[0])
        cold_eval = 0
        if n_cold > 0:
            # Cold rows are sorted by descending norm; ub is monotone non-increasing.
            ub = x_norm * self.cold_norms * (1.0 + 1e-5)
            surv = int(np.searchsorted(-ub, -m_best, side="right"))
            if surv > 0:
                cold_scores = self.W_ordered[self.hot_size : self.hot_size + surv] @ q
                c_rel = int(np.argmax(cold_scores))
                c_best = float(cold_scores[c_rel])
                if best_local < 0 or c_best > m_best:
                    m_best = c_best
                    best_local = self.hot_size + c_rel
                cold_eval = surv
                rows_eval += surv

        cold_pruned = n_cold - cold_eval
        stats = {
            "vocab_size": self.vocab_size,
            "hot_size": self.hot_size,
            "cold_total": n_cold,
            "cold_eval": cold_eval,
            "cold_pruned": cold_pruned,
            "rows_eval": rows_eval,
            "prune_ratio": float(cold_pruned) / float(n_cold) if n_cold > 0 else 0.0,
            "total_prune_ratio": float(self.vocab_size - rows_eval) / float(self.vocab_size),
            "winner_in_cold": bool(best_local >= self.hot_size),
            "used_fwht": self.use_fwht,
        }
        return int(self.hot_to_orig[best_local]), float(m_best), stats


# ============================================================================
# Strata v0.2.37-inspired extensions:
#   - select_selector_dtype (BF16 selector >=16 GB / UMA, Q4_0 on <=12 GB)
#   - SuffixAutomatonDrafter (O(n) online suffix automaton LOOK drafter)
#   - HybridDFlashSAMDrafter (fuses SAM LOOK + neural draft probabilities)
# ============================================================================


def _empty_draft_tree() -> DraftTree:
    return DraftTree(
        token_ids=np.empty(0, dtype=np.int64),
        parents=np.empty(0, dtype=np.int64),
        draft_probs=np.empty(0, dtype=np.float64),
        path_probs=np.empty(0, dtype=np.float64),
        anc_mask=np.zeros((0, 0), dtype=bool),
    )


def select_selector_dtype(vram_gb: float, is_uma: bool = False) -> str:
    """Choose DFlash2 selector precision based on device memory class.

    Uses BF16 on UMA or discrete GPUs with >= 16 GB VRAM to preserve draft
    acceptance, falling back to Q4_0 on tight (<= 12 GB) discrete cards.
    """
    if is_uma or float(vram_gb) >= 16.0:
        return "bf16"
    return "q4_0"


class SuffixAutomatonDrafter:
    """Online O(n) Suffix Automaton (SAM) for fast context LOOK drafting.

    Tracks states (``link``, ``length``, ``transitions``, ``endpos``, ``count``)
    so context extension is amortized O(1) per token and ``reset()`` clears in O(1).
    """

    def __init__(self, max_branches: int = 3, max_depth: int = 8) -> None:
        self.max_branches = max(1, int(max_branches))
        self.max_depth = max(1, int(max_depth))
        self.reset()

    def reset(self) -> None:
        self._link: List[int] = [-1]
        self._len: List[int] = [0]
        self._next: List[Dict[int, int]] = [{}]
        self._endpos: List[int] = [-1]
        self._last: int = 0
        self._tokens: List[int] = []

    def extend(self, token: int) -> None:
        c = int(token)
        pos = len(self._tokens)
        self._tokens.append(c)

        cur = len(self._link)
        self._link.append(0)
        self._len.append(self._len[self._last] + 1)
        self._next.append({})
        self._endpos.append(pos)

        p = self._last
        while p != -1 and c not in self._next[p]:
            self._next[p][c] = cur
            p = self._link[p]

        if p == -1:
            self._link[cur] = 0
        else:
            q = self._next[p][c]
            if self._len[p] + 1 == self._len[q]:
                self._link[cur] = q
            else:
                clone = len(self._link)
                self._link.append(self._link[q])
                self._len.append(self._len[p] + 1)
                self._next.append(dict(self._next[q]))
                self._endpos.append(self._endpos[q])
                while p != -1 and self._next[p].get(c) == q:
                    self._next[p][c] = clone
                    p = self._link[p]
                self._link[q] = clone
                self._link[cur] = clone
        self._last = cur

    def extend_many(self, tokens: Sequence[int] | np.ndarray) -> None:
        for t in tokens:
            self.extend(int(t))

    def _walk_state(self, query: Sequence[int] | np.ndarray) -> Tuple[int, int]:
        """Return ``(state, matched_len)`` for the longest suffix of ``query``."""
        st = 0
        mlen = 0
        for raw_t in query:
            c = int(raw_t)
            nxt = self._next[st].get(c)
            if nxt is not None:
                st = nxt
                mlen += 1
            else:
                while st != -1 and c not in self._next[st]:
                    st = self._link[st]
                if st == -1:
                    st = 0
                    mlen = 0
                else:
                    mlen = self._len[st] + 1
                    st = self._next[st][c]
        return st, mlen

    def longest_suffix_match(self, query: Sequence[int] | np.ndarray) -> Tuple[int, int]:
        """Return ``(match_length, end_position)`` of the longest suffix match in context."""
        if not self._tokens or len(query) == 0:
            return 0, -1
        # Match against the full prefix except the final boundary when walking.
        st, mlen = self._walk_state(query)
        return mlen, self._endpos[st]

    def continuation_scores(
        self, query: Sequence[int] | np.ndarray, *, max_len: int = 32
    ) -> Dict[int, float]:
        """Return probability distribution over next tokens from the longest matching SAM state."""
        if not self._tokens or len(query) == 0:
            return {}
        tail = query[-max_len:] if len(query) > max_len else query
        st, mlen = self._walk_state(tail)
        if mlen == 0:
            return {}
        # Prefer states with outgoing transitions; back off along suffix links if dead-end.
        while st > 0 and not self._next[st]:
            st = self._link[st]
        trans = self._next[st]
        if not trans:
            return {}
        # Weight outgoing continuations by recency of their target endpos.
        raw_w: Dict[int, float] = {}
        total_w = 0.0
        n_ctx = float(max(1, len(self._tokens)))
        for tok, nxt in trans.items():
            # Recency bonus in [1.0, 2.0] while remaining strictly positive.
            ep = self._endpos[nxt]
            w = 1.0 + (float(max(0, ep)) / n_ctx)
            raw_w[tok] = w
            total_w += w
        if total_w <= 0.0:
            return {}
        return {tok: w / total_w for tok, w in raw_w.items()}

    def draft_tree(
        self,
        context_tokens: Sequence[int] | np.ndarray,
        k: int = 16,
        max_depth: Optional[int] = None,
        max_branches: Optional[int] = None,
    ) -> DraftTree:
        """Build a connected DraftTree via O(L + k) SAM suffix continuations."""
        depth_lim = self.max_depth if max_depth is None else max(1, int(max_depth))
        branch_lim = self.max_branches if max_branches is None else max(1, int(max_branches))
        if k <= 0 or not self._tokens or len(context_tokens) == 0:
            return _empty_draft_tree()

        root_tok = int(context_tokens[-1])
        # Build flat candidate pool via best-first expansion using SAM transitions.
        import heapq

        cand_ids: List[int] = [root_tok]
        cand_probs: List[float] = [1.0]
        cand_parents: List[int] = [-1]

        # Heap stores (-path_prob, pool_idx, depth, sam_state)
        start_st, start_len = self._walk_state(context_tokens[-64:])
        if start_len == 0:
            return _empty_draft_tree()

        pq: List[Tuple[float, int, int, int]] = [(-1.0, 0, 0, start_st)]
        while pq and len(cand_ids) - 1 < k * 3:
            neg_pp, p_idx, depth, st = heapq.heappop(pq)
            if depth >= depth_lim:
                continue
            pp = -neg_pp
            cur_st = st
            while cur_st > 0 and not self._next[cur_st]:
                cur_st = self._link[cur_st]
            trans = self._next[cur_st]
            if not trans:
                continue
            n_ctx = float(max(1, len(self._tokens)))
            scored = sorted(
                (
                    (1.0 + float(max(0, self._endpos[nxt])) / n_ctx, tok, nxt)
                    for tok, nxt in trans.items()
                ),
                key=lambda item: (-item[0], item[1]),
            )
            top = scored[:branch_lim]
            w_sum = sum(item[0] for item in top)
            if w_sum <= 0.0:
                continue
            for w, tok, nxt in top:
                prob = float(w / w_sum)
                child_idx = len(cand_ids)
                cand_ids.append(int(tok))
                cand_probs.append(prob)
                cand_parents.append(p_idx)
                heapq.heappush(pq, (-(pp * prob), child_idx, depth + 1, nxt))

        if len(cand_ids) <= 1:
            return _empty_draft_tree()
        return build_dynamic_tree(cand_ids, cand_probs, k=k, parent_indices=cand_parents)


class HybridDFlashSAMDrafter:
    """Fuses SuffixAutomatonDrafter (LOOK) with neural block-draft probabilities."""

    def __init__(
        self,
        sam: Optional[SuffixAutomatonDrafter] = None,
        blend_weight: float = 0.65,
    ) -> None:
        if not (0.0 <= blend_weight <= 1.0):
            raise ValueError(f"blend_weight must be in [0, 1], got {blend_weight}")
        self.sam = sam if sam is not None else SuffixAutomatonDrafter()
        self.blend_weight = float(blend_weight)

    def draft_hybrid_tree(
        self,
        context_tokens: Sequence[int] | np.ndarray,
        neural_cand_ids: np.ndarray,
        neural_cand_probs: np.ndarray,
        k: int = 16,
    ) -> DraftTree:
        """Fuse SAM LOOK continuations and neural draft candidates into one DraftTree.

        ``neural_cand_ids`` and ``neural_cand_probs`` have shape ``[depth, B]``.
        At each depth step, boosts or injects SAM LOOK matches according to
        ``blend_weight`` while preserving a strictly connected monotone tree.
        """
        ids_2d = np.asarray(neural_cand_ids, dtype=np.int64)
        probs_2d = np.asarray(neural_cand_probs, dtype=np.float64)
        if ids_2d.ndim != 2 or probs_2d.shape != ids_2d.shape:
            raise ValueError(
                f"Expected matching 2D [depth, B] arrays, got {ids_2d.shape} and {probs_2d.shape}"
            )
        depth, width = ids_2d.shape
        if k <= 0 or depth == 0 or width == 0:
            return _empty_draft_tree()

        w_sam = self.blend_weight
        w_nn = 1.0 - w_sam
        root_tok = int(context_tokens[-1]) if len(context_tokens) > 0 else 0
        sam_tree = self.sam.draft_tree(context_tokens, k=k, max_depth=depth)

        # Build combined flat candidate pool rooted at index 0.
        cand_ids: List[int] = [root_tok]
        cand_probs: List[float] = [1.0]
        cand_parents: List[int] = [-1]

        # Track SAM chain/branch nodes scaled by w_sam (only when match exists).
        has_sam = sam_tree.token_ids.size > 1
        if has_sam:
            sam_map: Dict[int, int] = {0: 0}
            for s_idx in range(1, int(sam_tree.token_ids.size)):
                s_par = int(sam_tree.parents[s_idx])
                if s_par not in sam_map:
                    continue
                new_idx = len(cand_ids)
                cand_ids.append(int(sam_tree.token_ids[s_idx]))
                p_raw = float(sam_tree.draft_probs[s_idx])
                # Root children get blended weight; deeper SAM continuations stay strong.
                cand_probs.append(p_raw * w_sam if s_par == 0 else p_raw)
                cand_parents.append(sam_map[s_par])
                sam_map[s_idx] = new_idx

        # Add neural best-branch spine scaled by w_nn (merging duplicate tokens at root).
        cur_parent = 0
        for d in range(depth):
            row_ids = ids_2d[d]
            row_p = np.maximum(0.0, probs_2d[d])
            s_p = float(np.sum(row_p))
            if s_p > 0.0:
                row_p = row_p / s_p
            best_next_parent = cur_parent
            best_next_prob = -1.0
            for b in range(width):
                tok = int(row_ids[b])
                prob = float(row_p[b])
                if prob <= 0.0:
                    continue
                adj_p = prob * w_nn if (d == 0 and has_sam) else prob
                # Merge if identical child already exists under cur_parent.
                merged = False
                for ex_idx in range(1, len(cand_ids)):
                    if cand_parents[ex_idx] == cur_parent and cand_ids[ex_idx] == tok:
                        cand_probs[ex_idx] = min(1.0, cand_probs[ex_idx] + adj_p)
                        if cand_probs[ex_idx] > best_next_prob:
                            best_next_prob = cand_probs[ex_idx]
                            best_next_parent = ex_idx
                        merged = True
                        break
                if not merged:
                    new_idx = len(cand_ids)
                    cand_ids.append(tok)
                    cand_probs.append(adj_p)
                    cand_parents.append(cur_parent)
                    if adj_p > best_next_prob:
                        best_next_prob = adj_p
                        best_next_parent = new_idx
            cur_parent = best_next_parent

        return build_dynamic_tree(cand_ids, cand_probs, k=k, parent_indices=cand_parents)


class AdaptiveSpecBudget:
    """Traffic-learning speculative verify budget matching C99 ``XenoAdaptiveSpecBudget``.

    Supports ``mode="auto"`` (online EMA acceptance + step-latency adaptation),
    ``mode="fixed"`` (constant ``k_init``), and ``mode="off"`` (returns ``0``).
    Latencies are passed in milliseconds and converted to microseconds internally
    so math matches C99 ``xeno_df_adaptive_budget_update`` bit-for-bit.
    """

    def __init__(
        self,
        k_min: int = 1,
        k_max: int = 16,
        k_init: int = 4,
        *,
        ema_alpha: float = 0.2,
        min_accept_floor: float = 0.15,
        step_cap: int = 2,
        t_base_us: float = 100.0,
        t_per_tok_us: float = 10.0,
        mode: str = "auto",
    ) -> None:
        if mode not in ("auto", "fixed", "off"):
            raise ValueError(f"mode must be 'auto', 'fixed', or 'off', got {mode!r}")
        k_min_i = max(1, int(k_min))
        k_max_i = max(k_min_i, int(k_max))
        k_init_i = min(k_max_i, max(k_min_i, int(k_init)))
        alpha_f = float(ema_alpha)
        if not (0.0 < alpha_f <= 1.0):
            alpha_f = 0.2
        floor_f = float(min_accept_floor)
        if not (0.0 <= floor_f <= 1.0):
            floor_f = 0.15
        cap_i = max(1, int(step_cap))
        base_f = float(t_base_us) if float(t_base_us) > 0.0 else 100.0
        slope_f = float(t_per_tok_us) if float(t_per_tok_us) >= 0.0 else 10.0

        self.mode = mode
        self.k_min = k_min_i
        self.k_max = k_max_i
        self.k_current = 0 if mode == "off" else k_init_i
        self.step_cap = cap_i
        self.ema_alpha = alpha_f
        self.min_accept_floor = floor_f
        self.p_ema = 0.5
        self.t_base_us = base_f
        self.t_per_tok_us = slope_f
        self.draft_us_ema = 0.0
        self.total_rounds = 0
        self.total_proposed = 0
        self.total_accepted = 0

    def update(
        self,
        proposed: int,
        accepted: int,
        verify_ms: float = 0.0,
        draft_ms: float = 0.0,
    ) -> int:
        """Record one speculative decode round and return the next verify budget ``K``."""
        prop = max(0, int(proposed))
        acc_clamped = min(prop, max(0, int(accepted)))
        verify_us = float(verify_ms) * 1000.0
        draft_us = float(draft_ms) * 1000.0

        self.total_rounds += 1
        self.total_proposed += prop
        self.total_accepted += acc_clamped

        alpha = self.ema_alpha
        obs_p = (float(acc_clamped) / float(prop)) if prop > 0 else 0.0
        if self.total_rounds == 1:
            self.p_ema = obs_p
        else:
            self.p_ema = (1.0 - alpha) * self.p_ema + alpha * obs_p

        if draft_us >= 0.0:
            if self.total_rounds == 1:
                self.draft_us_ema = draft_us
            else:
                self.draft_us_ema = (1.0 - alpha) * self.draft_us_ema + alpha * draft_us

        if verify_us > 0.0 and prop > 0 and verify_us > self.t_base_us:
            obs_slope = (verify_us - self.t_base_us) / float(prop)
            if obs_slope > 0.0:
                self.t_per_tok_us = (1.0 - alpha) * self.t_per_tok_us + alpha * obs_slope

        if self.mode == "off":
            self.k_current = 0
            return 0
        if self.mode == "fixed":
            return self.k_current

        target_k = self.k_min
        if self.p_ema >= self.min_accept_floor:
            best_tps = -1.0
            p = self.p_ema
            for k in range(self.k_min, self.k_max + 1):
                if p >= 0.9999:
                    e_tok = 1.0 + float(k)
                else:
                    e_tok = (1.0 - (p ** float(k + 1))) / (1.0 - p)
                lat = self.draft_us_ema + self.t_base_us + self.t_per_tok_us * float(k)
                if lat < 1e-6:
                    lat = 1e-6
                tps = e_tok / lat
                if tps > best_tps:
                    best_tps = tps
                    target_k = k

        if target_k > self.k_current:
            self.k_current += min(self.step_cap, target_k - self.k_current)
        elif target_k < self.k_current:
            self.k_current -= min(self.step_cap, self.k_current - target_k)
        return self.k_current

    @property
    def acceptance_rate(self) -> float:
        return (float(self.total_accepted) / float(self.total_proposed)) if self.total_proposed > 0 else 0.0

    @property
    def tokens_per_round(self) -> float:
        if self.total_rounds <= 0:
            return 1.0
        return 1.0 + (float(self.total_accepted) / float(self.total_rounds))

    def metrics(self) -> Dict[str, float]:
        acc_per_round = (float(self.total_accepted) / float(self.total_rounds)) if self.total_rounds > 0 else 0.0
        return {
            "spec_position_accepted_total": float(self.total_accepted),
            "spec_seq_rounds_total": float(self.total_rounds),
            "spec_proposed_total": float(self.total_proposed),
            "accepted_per_round": acc_per_round,
            "tokens_per_round": 1.0 + acc_per_round,
            "acceptance_rate": self.acceptance_rate,
            "p_ema": self.p_ema,
            "t_per_tok_us": self.t_per_tok_us,
            "k_current": float(self.k_current),
        }


# ============================================================================
# Survival-probability early-stop model, q_age relaxation, regime draft temp,
# and lazy JSON-escaped shadow suffix automaton drafter.
# ============================================================================

STOP_MAX_POS = 5
STOP_N_FEAT = 12
_JSON_ESCAPE_TOKENS = ("\\\\", '\\"', "\\n", "\\r", "\\t", "\\b", "\\f", "\\u", "\\/")


def _validate_finite_real(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite real number (not bool), got {val!r}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return f


def _stop_clamp_prob01(p: float) -> float:
    pf = float(p)
    if not math.isfinite(pf):
        return 0.5
    if pf < 0.0:
        return 0.0
    if pf > 1.0:
        return 1.0
    return pf


def _stop_logit_clamped(p: float) -> float:
    pc = float(p)
    if not math.isfinite(pc):
        pc = 0.5
    if pc < 1e-4:
        pc = 1e-4
    if pc > 1.0 - 1e-4:
        pc = 1.0 - 1e-4
    return math.log(pc / (1.0 - pc))


def _stop_sigmoid_clamped(z: float) -> float:
    zf = float(z)
    if not math.isfinite(zf):
        if math.isnan(zf):
            return 0.5
        return (1.0 / (1.0 + math.exp(-20.0))) if zf > 0.0 else (1.0 / (1.0 + math.exp(20.0)))
    if zf < -20.0:
        zf = -20.0
    if zf > 20.0:
        zf = 20.0
    return 1.0 / (1.0 + math.exp(-zf))


@dataclass
class SurvivalStopModel:
    """Logistic survival stop model matching C99 ``XenoSurvivalStopModel``.

    Causal 12-feature layout (bucket ``pos = min(step_j, STOP_MAX_POS - 1)``):
        0: logit(conf_j)      (conf_j clamped to [1e-4, 1 - 1e-4])
        1: conf_j             (clamped to [0, 1], non-finite -> 0.5)
        2: margin_j           (0.0 if missing, non-finite, or < 0)
        3: logit(prev_conf)   (0.0 if step_j == 0)
        4: min_conf_prefix    (min of clamped conf[0..step_j])
        5: mean_conf_prefix   (mean of clamped conf[0..step_j])
        6: logit(q_ema)       (clamped to [1e-4, 1 - 1e-4])
        7: logit(q_base)      (clamped to [1e-4, 1 - 1e-4])
        8: temp_clamped       (0.0 if non-finite or <= 0, clamped to [0, 5])
        9: log1p(top_k)
       10: top_p_clamped      (1.0 if non-finite, clamped to [0, 1])
       11: pos / (STOP_MAX_POS - 1)
    """

    weights: List[List[float]]
    bias: List[float]
    blend: float = 0.0
    q_prior: float = 0.55
    q_decay_tau: float = 16.0
    temp_floor: float = 0.70
    top_k_scale: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.weights, (list, tuple)) or len(self.weights) != STOP_MAX_POS:
            raise ValueError(f"weights must have {STOP_MAX_POS} rows")
        norm_w: List[List[float]] = []
        for r, row in enumerate(self.weights):
            if not isinstance(row, (list, tuple)) or len(row) != STOP_N_FEAT:
                raise ValueError(f"weights[{r}] must have length {STOP_N_FEAT}")
            norm_w.append([_validate_finite_real(v, f"weights[{r}][{c}]") for c, v in enumerate(row)])
        if not isinstance(self.bias, (list, tuple)) or len(self.bias) != STOP_MAX_POS:
            raise ValueError(f"bias must have length {STOP_MAX_POS}")
        norm_b = [_validate_finite_real(v, f"bias[{r}]") for r, v in enumerate(self.bias)]
        blend_f = _validate_finite_real(self.blend, "blend")
        if not (0.0 <= blend_f <= 1.0):
            raise ValueError(f"blend must be in [0.0, 1.0], got {blend_f}")
        q_prior_f = _validate_finite_real(self.q_prior, "q_prior")
        if not (0.0 <= q_prior_f <= 1.0):
            raise ValueError(f"q_prior must be in [0.0, 1.0], got {q_prior_f}")
        tau_f = _validate_finite_real(self.q_decay_tau, "q_decay_tau")
        if tau_f < 0.0:
            raise ValueError(f"q_decay_tau must be >= 0.0, got {tau_f}")
        tf_f = _validate_finite_real(self.temp_floor, "temp_floor")
        if tf_f < 0.0:
            raise ValueError(f"temp_floor must be >= 0.0, got {tf_f}")
        sc_f = _validate_finite_real(self.top_k_scale, "top_k_scale")
        if sc_f <= 0.0:
            raise ValueError(f"top_k_scale must be > 0.0, got {sc_f}")

        self.weights = norm_w
        self.bias = norm_b
        self.blend = blend_f
        self.q_prior = q_prior_f
        self.q_decay_tau = tau_f
        self.temp_floor = tf_f
        self.top_k_scale = sc_f

    @classmethod
    def default(cls) -> "SurvivalStopModel":
        """Uncalibrated default with zero weights/bias and ``blend=0.0`` (returns ``q_base``)."""
        return cls(
            weights=[[0.0] * STOP_N_FEAT for _ in range(STOP_MAX_POS)],
            bias=[0.0] * STOP_MAX_POS,
            blend=0.0,
            q_prior=0.55,
            q_decay_tau=16.0,
            temp_floor=0.70,
            top_k_scale=1.0,
        )

    def to_json(self) -> str:
        """Serialize model parameters to strict RFC 8259 JSON (rejecting NaN/Inf)."""
        payload = {
            "weights": self.weights,
            "bias": self.bias,
            "blend": self.blend,
            "q_prior": self.q_prior,
            "q_decay_tau": self.q_decay_tau,
            "temp_floor": self.temp_floor,
            "top_k_scale": self.top_k_scale,
        }
        return json.dumps(payload, allow_nan=False, sort_keys=True)

    @classmethod
    def from_json(cls, raw: str | bytes) -> "SurvivalStopModel":
        """Deserialize and strictly validate a ``SurvivalStopModel`` from JSON."""
        if not isinstance(raw, (str, bytes)):
            raise ValueError("raw JSON must be str or bytes")

        def _reject_constant(token: str) -> Any:
            raise ValueError(f"non-finite JSON constant rejected: {token}")

        try:
            data = json.loads(raw, parse_constant=_reject_constant)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid SurvivalStopModel JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError("SurvivalStopModel JSON root must be an object")
        required = ("weights", "bias", "blend", "q_prior", "q_decay_tau", "temp_floor", "top_k_scale")
        missing = [k for k in required if k not in data]
        if missing:
            raise ValueError(f"missing required SurvivalStopModel keys: {missing}")
        extra = [k for k in data if k not in required]
        if extra:
            raise ValueError(f"unexpected SurvivalStopModel keys: {extra}")
        return cls(
            weights=data["weights"],
            bias=data["bias"],
            blend=data["blend"],
            q_prior=data["q_prior"],
            q_decay_tau=data["q_decay_tau"],
            temp_floor=data["temp_floor"],
            top_k_scale=data["top_k_scale"],
        )


def q_age_relax(q_ema: float, q_prior: float, rounds_stale: int, tau: float) -> float:
    """Relax a stale acceptance EMA toward ``q_prior`` with exponential constant ``tau``."""
    qp = _stop_clamp_prob01(q_prior)
    qe_raw = float(q_ema)
    qe = _stop_clamp_prob01(qe_raw) if math.isfinite(qe_raw) else qp
    rs = max(0, int(rounds_stale))
    tf = float(tau)
    if tf > 0.0 and math.isfinite(tf):
        decay = math.exp(-float(rs) / tf)
        out = qp + (qe - qp) * decay
        if not math.isfinite(out):
            return qp
        if out < 0.0:
            return 0.0
        if out > 1.0:
            return 1.0
        return out
    return qe


def regime_draft_temp(req_temp: float, top_k: int, temp_floor: float, top_k_scale: float) -> float:
    """Compute effective draft temperature preserving greedy (``req_temp <= 0`` -> ``0.0``)."""
    rt = float(req_temp)
    if not math.isfinite(rt) or rt <= 0.0:
        return 0.0
    tf_raw = float(temp_floor)
    tf = tf_raw if (math.isfinite(tf_raw) and tf_raw > 0.0) else 0.0
    sc_raw = float(top_k_scale)
    sc = sc_raw if (math.isfinite(sc_raw) and sc_raw > 0.0) else 1.0
    cand = (rt * sc) if int(top_k) > 0 else rt
    return tf if cand < tf else cand


def survival_predict(
    model: Optional[SurvivalStopModel],
    step_j: int,
    conf: Optional[Sequence[float] | np.ndarray],
    margins: Optional[Sequence[float] | np.ndarray],
    n_steps: int,
    q_ema: float,
    q_base: float,
    temp: float,
    top_k: int,
    top_p: float,
) -> float:
    """Predict step-``j`` survival probability matching C99 ``xeno_df_survival_predict``."""
    q_base_c = _stop_clamp_prob01(q_base)
    n_s = int(n_steps)
    j = int(step_j)
    if model is None or conf is None or n_s <= 0 or j < 0 or j >= n_s or j >= len(conf):
        return q_base_c

    pos = j if j < STOP_MAX_POS else (STOP_MAX_POS - 1)
    conf_j = _stop_clamp_prob01(conf[j])

    margin_j = 0.0
    if margins is not None and j < len(margins):
        mj = float(margins[j])
        if math.isfinite(mj) and mj > 0.0:
            margin_j = mj

    prev_conf_logit = 0.0 if j == 0 else _stop_logit_clamped(conf[j - 1])

    min_c = conf_j
    sum_c = 0.0
    for i in range(j + 1):
        ci = _stop_clamp_prob01(conf[i])
        if ci < min_c:
            min_c = ci
        sum_c += ci
    mean_c = sum_c / float(j + 1)

    t_raw = float(temp)
    if not math.isfinite(t_raw) or t_raw <= 0.0:
        temp_c = 0.0
    elif t_raw > 5.0:
        temp_c = 5.0
    else:
        temp_c = t_raw

    tk = max(0, int(top_k))

    tp_raw = float(top_p)
    if not math.isfinite(tp_raw):
        top_p_c = 1.0
    elif tp_raw < 0.0:
        top_p_c = 0.0
    elif tp_raw > 1.0:
        top_p_c = 1.0
    else:
        top_p_c = tp_raw

    feat = (
        _stop_logit_clamped(conf_j),
        conf_j,
        margin_j,
        prev_conf_logit,
        min_c,
        mean_c,
        _stop_logit_clamped(q_ema),
        _stop_logit_clamped(q_base_c),
        temp_c,
        math.log1p(float(tk)),
        top_p_c,
        float(pos) / float(STOP_MAX_POS - 1),
    )

    b = float(model.bias[pos])
    z = b if math.isfinite(b) else 0.0
    w_row = model.weights[pos]
    for fi in range(STOP_N_FEAT):
        w = float(w_row[fi])
        fv = feat[fi]
        if math.isfinite(w) and math.isfinite(fv):
            z += w * fv

    p_model = _stop_sigmoid_clamped(z)
    blend = float(model.blend)
    if not math.isfinite(blend):
        blend = 0.0
    elif blend < 0.0:
        blend = 0.0
    elif blend > 1.0:
        blend = 1.0

    out = blend * p_model + (1.0 - blend) * q_base_c
    return _stop_clamp_prob01(out)


def survival_choose_depth(
    model: Optional[SurvivalStopModel],
    conf: Optional[Sequence[float] | np.ndarray],
    margins: Optional[Sequence[float] | np.ndarray],
    n_steps: int,
    q_ema: float,
    q_base: float,
    temp: float,
    top_k: int,
    top_p: float,
    base_cost_us: float,
    step_cost_us: float,
) -> Tuple[int, float]:
    """Choose optimal draft depth ``k`` in ``[0, n_steps]`` maximizing ``E[tok] / cost``."""
    bc_raw = float(base_cost_us)
    bc = bc_raw if (math.isfinite(bc_raw) and bc_raw > 0.0) else 1.0
    sc_raw = float(step_cost_us)
    sc = sc_raw if (math.isfinite(sc_raw) and sc_raw >= 0.0) else 0.0

    surv = 1.0
    e_tok = 1.0
    best_k = 0
    best_e_tok = 1.0
    best_score = e_tok / bc

    n_s = int(n_steps)
    if conf is not None and n_s > 0:
        for k in range(1, n_s + 1):
            p_j = survival_predict(
                model, k - 1, conf, margins, n_s, q_ema, q_base, temp, top_k, top_p
            )
            surv *= p_j
            e_tok += surv
            cost = bc + float(k) * sc
            if cost < 1e-9:
                cost = 1e-9
            score = e_tok / cost
            if score > best_score:
                best_score = score
                best_k = k
                best_e_tok = e_tok

    return best_k, best_e_tok


def _default_utf8_encode(text: str) -> List[int]:
    return list(text.encode("utf-8"))


def _default_utf8_decode(tokens: Sequence[int]) -> str:
    return bytes(int(t) for t in tokens).decode("utf-8", errors="replace")


def _validate_json_mode(json_mode: Any) -> Any:
    if json_mode == "auto" or isinstance(json_mode, bool):
        return json_mode
    raise ValueError(f"json_mode must be 'auto', True, or False, got {json_mode!r}")


class JsonShadowSuffixDrafter:
    """Suffix-automaton drafter with a lazily built JSON-escaped shadow SAM.

    Raw text is indexed directly into ``raw``. When ``json_mode=True`` or when
    ``json_mode="auto"`` sees a raw miss / escaped partial mismatch, a shadow
    SAM over ``json.dumps(text, ensure_ascii=False)[1:-1]`` is built lazily and
    invalidated whenever new content is appended via ``extend_text`` or
    ``extend_tokens``.
    """

    def __init__(
        self,
        raw: Optional[SuffixAutomatonDrafter] = None,
        *,
        max_branches: int = 3,
        max_depth: int = 8,
        encode_fn: Optional[Callable[[str], Sequence[int]]] = None,
        decode_fn: Optional[Callable[[Sequence[int]], str]] = None,
    ) -> None:
        if raw is not None:
            self._raw = raw
            self.max_branches = raw.max_branches
            self.max_depth = raw.max_depth
        else:
            self._raw = SuffixAutomatonDrafter(max_branches=max_branches, max_depth=max_depth)
            self.max_branches = self._raw.max_branches
            self.max_depth = self._raw.max_depth

        self._custom_encode = encode_fn is not None
        self._encode_fn: Callable[[str], Sequence[int]] = (
            encode_fn if encode_fn is not None else _default_utf8_encode
        )
        if decode_fn is not None:
            self._decode_fn: Optional[Callable[[Sequence[int]], str]] = decode_fn
        elif not self._custom_encode:
            self._decode_fn = _default_utf8_decode
        else:
            self._decode_fn = None

        self._segments: List[Tuple[Optional[str], List[int]]] = []
        if self._raw._tokens:
            self._segments.append((None, list(self._raw._tokens)))
        self._shadow: Optional[SuffixAutomatonDrafter] = None
        self._shadow_dirty: bool = True

    @property
    def raw(self) -> SuffixAutomatonDrafter:
        return self._raw

    @property
    def has_shadow_built(self) -> bool:
        """True iff the escaped shadow SAM is currently built and up to date."""
        return self._shadow is not None and not self._shadow_dirty

    def reset(self) -> None:
        self._raw.reset()
        self._segments.clear()
        self._shadow = None
        self._shadow_dirty = True

    def _invalidate_shadow(self) -> None:
        self._shadow = None
        self._shadow_dirty = True

    def extend_text(self, text: str) -> None:
        if not text:
            return
        toks = [int(t) for t in self._encode_fn(text)]
        if toks:
            self._raw.extend_many(toks)
        self._segments.append((text, []))
        self._invalidate_shadow()

    def extend_tokens(self, tokens: Sequence[int] | np.ndarray) -> None:
        toks = [int(t) for t in tokens]
        if not toks:
            return
        self._raw.extend_many(toks)
        if self._segments and self._segments[-1][0] is None:
            self._segments[-1][1].extend(toks)
        else:
            self._segments.append((None, toks))
        self._invalidate_shadow()

    def _build_raw_text(self) -> str:
        parts: List[str] = []
        for text_chunk, tok_chunk in self._segments:
            if text_chunk is not None:
                parts.append(text_chunk)
            elif tok_chunk:
                if self._decode_fn is None:
                    raise ValueError(
                        "decode_fn is required to build JSON shadow from token-only segments"
                    )
                parts.append(self._decode_fn(tok_chunk))
        return "".join(parts)

    def _ensure_shadow(self) -> SuffixAutomatonDrafter:
        if self._shadow is not None and not self._shadow_dirty:
            return self._shadow
        shadow = SuffixAutomatonDrafter(max_branches=self.max_branches, max_depth=self.max_depth)
        raw_text = self._build_raw_text()
        if raw_text:
            escaped = json.dumps(raw_text, ensure_ascii=False)[1:-1]
            if escaped:
                shadow.extend_many([int(t) for t in self._encode_fn(escaped)])
        self._shadow = shadow
        self._shadow_dirty = False
        return shadow

    def _to_tokens(self, query: str | Sequence[int] | np.ndarray) -> List[int]:
        if isinstance(query, str):
            return [int(t) for t in self._encode_fn(query)]
        return [int(t) for t in query]

    def _query_looks_json_escaped(
        self, query: str | Sequence[int] | np.ndarray, tail_tokens: Sequence[int]
    ) -> bool:
        if isinstance(query, str):
            text = query
        elif self._decode_fn is not None and tail_tokens:
            text = self._decode_fn(tail_tokens)
        else:
            return False
        return any(tok in text for tok in _JSON_ESCAPE_TOKENS)

    def continuation_scores(
        self,
        query_text_or_tokens: str | Sequence[int] | np.ndarray,
        *,
        json_mode: Any = "auto",
        max_len: int = 32,
    ) -> Dict[int, float]:
        """Return next-token distribution, lazily consulting the JSON-escaped shadow SAM."""
        mode = _validate_json_mode(json_mode)
        q_toks = self._to_tokens(query_text_or_tokens)
        if not q_toks:
            return {}
        tail = q_toks[-max_len:] if len(q_toks) > max_len else q_toks

        if mode is True:
            shadow = self._ensure_shadow()
            return shadow.continuation_scores(tail, max_len=max_len)
        if mode is False:
            return self._raw.continuation_scores(tail, max_len=max_len)

        _, raw_len = self._raw._walk_state(tail)
        raw_scores = self._raw.continuation_scores(tail, max_len=max_len) if raw_len > 0 else {}
        need_shadow = (not raw_scores) or (
            raw_len < len(tail) and self._query_looks_json_escaped(query_text_or_tokens, tail)
        )
        if not need_shadow:
            return raw_scores

        shadow = self._ensure_shadow()
        _, sh_len = shadow._walk_state(tail)
        if sh_len > raw_len or not raw_scores:
            sh_scores = shadow.continuation_scores(tail, max_len=max_len)
            if sh_scores:
                return sh_scores
        return raw_scores

    def draft_tree(
        self,
        context_text_or_tokens: str | Sequence[int] | np.ndarray,
        k: int = 16,
        *,
        json_mode: Any = "auto",
        max_depth: Optional[int] = None,
        max_branches: Optional[int] = None,
    ) -> DraftTree:
        """Build a connected ``DraftTree``, lazily consulting the JSON-escaped shadow SAM."""
        mode = _validate_json_mode(json_mode)
        q_toks = self._to_tokens(context_text_or_tokens)
        if k <= 0 or not q_toks:
            return _empty_draft_tree()

        if mode is True:
            shadow = self._ensure_shadow()
            return shadow.draft_tree(
                q_toks, k=k, max_depth=max_depth, max_branches=max_branches
            )
        if mode is False:
            return self._raw.draft_tree(
                q_toks, k=k, max_depth=max_depth, max_branches=max_branches
            )

        tail = q_toks[-64:]
        _, raw_len = self._raw._walk_state(tail)
        raw_tree = (
            self._raw.draft_tree(q_toks, k=k, max_depth=max_depth, max_branches=max_branches)
            if raw_len > 0
            else _empty_draft_tree()
        )
        raw_hit = raw_tree.token_ids.size > 1
        need_shadow = (not raw_hit) or (
            raw_len < len(tail) and self._query_looks_json_escaped(context_text_or_tokens, tail)
        )
        if not need_shadow:
            return raw_tree

        shadow = self._ensure_shadow()
        _, sh_len = shadow._walk_state(tail)
        if sh_len > raw_len or not raw_hit:
            sh_tree = shadow.draft_tree(
                q_toks, k=k, max_depth=max_depth, max_branches=max_branches
            )
            if sh_tree.token_ids.size > 1:
                return sh_tree
        return raw_tree


def verify_drafter_target_binding(
    drafter_target: Mapping[str, Any] | Any,
    *,
    target_model_type: str,
    target_config_sha256: str,
    target_weights_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Validate speculative drafter compatibility via ``pack_store.verify_drafter_pair``."""
    from .pack_store import verify_drafter_pair

    return verify_drafter_pair(
        drafter_target,
        target_model_type=target_model_type,
        target_config_sha256=target_config_sha256,
        target_weights_sha256=target_weights_sha256,
    )


_DICE_MASK64 = 0xFFFFFFFFFFFFFFFF
_DICE_GOLD = 0x9E3779B97F4A7C15
_DICE_M1 = 0xBF58476D1CE4E5B9
_DICE_M2 = 0x94D049BB133111EB
_DICE_S1 = 0x517CC1B727220A95
_DICE_S2 = 0xD6E8FEB86659FD93


def _dice_mix64(x: int) -> int:
    z = (((x ^ (x >> 30)) & _DICE_MASK64) * _DICE_M1) & _DICE_MASK64
    z = (((z ^ (z >> 27)) & _DICE_MASK64) * _DICE_M2) & _DICE_MASK64
    return (z ^ (z >> 31)) & _DICE_MASK64


def dice_hash64(seed: int, stream_id: int, abs_pos: int, token_id: int) -> int:
    """Bit-identical counter-based SplitMix64 hash matching XL and C99 DICE."""
    h = _dice_mix64((int(seed) ^ _DICE_GOLD) & _DICE_MASK64)
    h = _dice_mix64((h ^ ((int(stream_id) * _DICE_S1 + _DICE_GOLD) & _DICE_MASK64)) & _DICE_MASK64)
    h = _dice_mix64((h ^ ((int(abs_pos) * _DICE_S2 + _DICE_M1) & _DICE_MASK64)) & _DICE_MASK64)
    h = _dice_mix64((h ^ ((int(token_id) * _DICE_M2 + _DICE_S1) & _DICE_MASK64)) & _DICE_MASK64)
    return h


def dice_u01(seed: int, stream_id: int, abs_pos: int, token_id: int) -> float:
    """Open-interval uniform in (0, 1): (2*m + 1) / 2^53. Bit-exact with XL/C99."""
    m = dice_hash64(seed, stream_id, abs_pos, token_id) >> 12
    return float(m * 2 + 1) * (1.0 / 9007199254740992.0)


def dice_gumbel_draws(seed: int, abs_pos: int, token_ids: Sequence[int] | np.ndarray) -> np.ndarray:
    """Deterministic standard Gumbel(0, 1) draws on stream_id=1 for ``token_ids``."""
    toks = np.asarray(token_ids, dtype=np.int64).ravel()
    out = np.empty(toks.shape[0], dtype=np.float64)
    for i, tid in enumerate(toks.tolist()):
        u = dice_u01(seed, 1, abs_pos, tid)
        out[i] = -math.log(-math.log(u))
    return out


def dice_score_candidates(
    draft_logits: Sequence[float] | np.ndarray,
    cand_tokens: Sequence[int] | np.ndarray,
    seed: int,
    abs_pos: int,
    *,
    alpha: float = 1.0,
    temp: float = 1.0,
    sigma: float = 1.0,
) -> np.ndarray:
    """DICE draw-informed softmax probabilities over candidate tokens."""
    logits = np.asarray(draft_logits, dtype=np.float64).ravel()
    toks = np.asarray(cand_tokens, dtype=np.int64).ravel()
    if logits.shape != toks.shape or logits.size == 0:
        raise ValueError("draft_logits and cand_tokens must be non-empty 1D arrays of equal length")
    sig_eff = max(1e-6, float(sigma))
    t_eff = max(0.0, float(temp))
    g = dice_gumbel_draws(seed, abs_pos, toks) if t_eff > 0.0 else np.zeros_like(logits)
    clean_logits = np.where(np.isfinite(logits), logits, -1e9)
    scores = (float(alpha) * clean_logits + t_eff * g) / sig_eff
    scores -= scores.max()
    w = np.exp(scores)
    return w / w.sum()


def build_dice_tree(
    cand_ids: Sequence[int] | np.ndarray,
    cand_logits: Sequence[float] | np.ndarray,
    parent_indices: Sequence[int] | np.ndarray,
    k: int,
    seed: int,
    base_pos: int,
    *,
    alpha: float = 1.0,
    temp: float = 1.0,
    sigma: float = 1.0,
) -> DraftTree:
    """Build a DraftTree using DICE synchronized Gumbel scores grouped by (parent, depth)."""
    ids = np.asarray(cand_ids, dtype=np.int64).ravel()
    logits = np.asarray(cand_logits, dtype=np.float64).ravel()
    parents = np.asarray(parent_indices, dtype=np.int64).ravel()
    n = int(ids.shape[0])
    if logits.shape != (n,) or parents.shape != (n,) or n == 0:
        raise ValueError("cand_ids, cand_logits, and parent_indices must be non-empty 1D arrays of equal length")
    if int(parents[0]) != -1:
        raise ValueError("root parent must be -1")

    depths = np.zeros(n, dtype=np.int64)
    for i in range(1, n):
        p = int(parents[i])
        if p < 0 or p >= i:
            raise ValueError(f"invalid parent {p} at candidate {i}")
        depths[i] = depths[p] + 1

    probs = np.zeros(n, dtype=np.float64)
    probs[0] = 1.0
    by_parent: Dict[int, List[int]] = {}
    for i in range(1, n):
        by_parent.setdefault(int(parents[i]), []).append(i)
    for p, ch in by_parent.items():
        pos = int(base_pos) + int(depths[p])
        ch_probs = dice_score_candidates(
            logits[ch], ids[ch], seed, pos, alpha=alpha, temp=temp, sigma=sigma
        )
        for idx, cp in zip(ch, ch_probs.tolist()):
            probs[idx] = cp

    return build_dynamic_tree(ids, probs, k, parent_indices=parents)


def verify_tree_dice_gumbel(
    tree: DraftTree,
    target_logits: np.ndarray,
    seed: int,
    base_pos: int,
    *,
    temp: float = 1.0,
) -> Tuple[List[int], List[int]]:
    """Verify ``tree`` with exact same-draw Gumbel-Max matching autoregressive decoding."""
    logits = np.asarray(target_logits, dtype=np.float64)
    n_nodes = len(tree)
    if logits.ndim != 2 or logits.shape[0] != n_nodes or logits.shape[1] == 0:
        raise ValueError(f"expected target_logits shape ({n_nodes}, V), got {logits.shape}")
    if not math.isfinite(temp):
        raise ValueError("temp must be finite")

    depths = tree.depths()
    children = tree.children_map()
    vocab = int(logits.shape[1])
    v_ids = np.arange(vocab, dtype=np.int64)

    cur = 0
    emitted: List[int] = []
    node_path: List[int] = [0]
    while True:
        row = np.where(np.isfinite(logits[cur]), logits[cur], -1e300)
        if temp > 0.0:
            pos = int(base_pos) + int(depths[cur])
            scores = row / float(temp) + dice_gumbel_draws(seed, pos, v_ids)
        else:
            scores = row
        want = int(np.argmax(scores))

        best_child = -1
        best_q = -1.0
        for c in children[cur]:
            if int(tree.token_ids[c]) == want:
                q = float(tree.draft_probs[c])
                if best_child < 0 or q > best_q:
                    best_child = c
                    best_q = q

        emitted.append(want)
        if best_child >= 0:
            cur = best_child
            node_path.append(cur)
        else:
            break
    return emitted, node_path


