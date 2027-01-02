"""Pure-NumPy looped-LLM runtime primitives and XENO LoopKV compression.

Cleanroom implementation & XENO extrapolation of ``fscdc/SimpleLoop`` runtime
mechanisms with zero PyTorch dependency (pure Python + NumPy + optional
``xeno_py.v7`` lossless codec):

- Policy parsing & ``LoopSpec`` validation (strictly rejects ``bool``, ``float``,
  non-positive integers, malformed policies, and untrained depths/policies).
- ``KVSlotSpec``, ``StateSlotSpec``, and ``CacheLayout`` slot/read/write/state
  binding across ``per_loop``, ``last_loop``, ``share_prev[(k)]``, and
  ``first_global_window(w)``.
- ``StateCheckpoints`` exact ``O(1)`` analytical sparse checkpoint geometry
  (``body_rows``, ``segment_rows``, ``forward_rows``, ``keep_mask``,
  ``usable_prefix_len``) with ``NO_CHECKPOINTS = 1 << 62``.
- ``DepthSortedBatch`` & ``sort_batch`` stable non-increasing depth sorting with
  active-prefix slicing and exact ``unsort`` round-trips.
- ``DepthHeadConfig`` & ``DepthHead`` mean+last pooling, numerically stable
  sigmoid continuation scores, depth selection, and prefill-window mismatch
  detection.
- ``DepthNamespacedRadixKVCache`` with strict ``(kv_policy, num_loops)``
  namespace isolation, multi-family windowed head-before-tail eviction, exact
  ``_usable`` rollback across all windowed families, and XENO ``LoopKV``
  XOR-delta + ``v7`` lossless compression with chained SHA-256 verification.
- ``split3_bf16`` (auto 1-term or exact 3-term BF16 decomposition of FP32) and
  ``gemv_split3_bf16`` (chunked ``K=64`` small-terms-first IEEE FP32 GEMV).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
import struct
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .prefix_kv_cache import (
    _as_bf16_u16,
    _decode_u16_payload,
    _encode_u16_payload,
    _sha256_bytes,
    _v7,
    bf16_u16_to_f32,
    block_hash,
    f32_to_bf16_u16,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PER_LOOP = "per_loop"
LAST_LOOP = "last_loop"
SHARE_PREV = "share_prev"
FIRST_GLOBAL_WINDOW = "first_global_window"

NO_CHECKPOINTS = 1 << 62
SPLIT3_CHUNK_K = 64

_V7_BLK = int(getattr(_v7, "BLK", 16384)) if _v7 is not None else 16384
_POLICY_RE = re.compile(r"^([a-z_]+)(?:\(([1-9][0-9]*)\))?$")
_CHAIN_INIT = b"\x00" * 32

__all__ = [
    "PER_LOOP",
    "LAST_LOOP",
    "SHARE_PREV",
    "FIRST_GLOBAL_WINDOW",
    "NO_CHECKPOINTS",
    "SPLIT3_CHUNK_K",
    "parse_kv_policy",
    "LoopSpec",
    "KVSlotSpec",
    "StateSlotSpec",
    "CacheLayout",
    "body_rows",
    "StateCheckpoints",
    "DepthSortedBatch",
    "sort_batch",
    "DepthHeadConfig",
    "DepthHead",
    "WindowFamilySpec",
    "LoopKVPlane",
    "LoopKVRecord",
    "encode_loop_kv",
    "decode_loop_kv",
    "DepthNamespacedRadixKVCache",
    "split3_bf16",
    "gemv_split3_bf16",
]


# ---------------------------------------------------------------------------
# Strict validation helpers
# ---------------------------------------------------------------------------

def _check_int(value: Any, *, min_value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(
            f"{name} must be an int >= {min_value}, got {type(value).__name__}({value!r})"
        )
    ival = int(value)
    if ival < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {ival}")
    return ival


def _check_pos_int(value: Any, name: str) -> int:
    return _check_int(value, min_value=1, name=name)


def _check_nonneg_int(value: Any, name: str) -> int:
    return _check_int(value, min_value=0, name=name)


# ---------------------------------------------------------------------------
# 1. KV policy parsing & LoopSpec
# ---------------------------------------------------------------------------

def parse_kv_policy(policy: str) -> Tuple[str, Optional[int]]:
    """Parse and validate a loop KV-cache sharing policy string.

    Supported forms:
      - ``"per_loop"`` -> ``("per_loop", None)``
      - ``"last_loop"`` -> ``("last_loop", None)``
      - ``"share_prev"`` -> ``("share_prev", None)``
      - ``"share_prev(k)"`` (integer ``k >= 1``) -> ``("share_prev", k)``
      - ``"first_global_window(w)"`` (integer ``w >= 1``) -> ``("first_global_window", w)``
    """
    if not isinstance(policy, str):
        raise ValueError(
            f"kv_policy must be a str, got {type(policy).__name__}({policy!r})"
        )
    m = _POLICY_RE.match(policy)
    if m is None:
        raise ValueError(f"Invalid kv_policy syntax: {policy!r}")
    base, arg_s = m.group(1), m.group(2)
    arg = int(arg_s) if arg_s is not None else None

    if base in (PER_LOOP, LAST_LOOP):
        if arg is not None:
            raise ValueError(f"kv_policy {base!r} does not take a parameter: {policy!r}")
        return base, None
    if base == SHARE_PREV:
        if arg is not None and arg < 1:
            raise ValueError(f"share_prev(k) requires k >= 1, got {arg}")
        return base, arg
    if base == FIRST_GLOBAL_WINDOW:
        if arg is None or arg < 1:
            raise ValueError(
                f"first_global_window(w) requires integer w >= 1, got {policy!r}"
            )
        return base, arg
    raise ValueError(f"Unknown kv_policy: {policy!r}")


@dataclass(frozen=True)
class LoopSpec:
    """Validated depth and KV-policy contract for a looped-LLM checkpoint."""

    default_loops: int
    min_loops: int
    max_loops: int
    kv_policies: Tuple[str, ...] = (PER_LOOP,)
    has_exit_gate: bool = False

    def __post_init__(self) -> None:
        min_l = _check_pos_int(self.min_loops, "min_loops")
        max_l = _check_pos_int(self.max_loops, "max_loops")
        def_l = _check_pos_int(self.default_loops, "default_loops")
        if not (min_l <= def_l <= max_l):
            raise ValueError(
                f"Expected min_loops <= default_loops <= max_loops, "
                f"got ({min_l}, {def_l}, {max_l})"
            )
        if isinstance(self.kv_policies, (str, bytes)):
            raise ValueError(
                "kv_policies must be a sequence of policy strings, not a bare string"
            )
        pols = tuple(self.kv_policies)
        if not pols:
            raise ValueError("kv_policies must be non-empty")
        for p in pols:
            parse_kv_policy(p)
        object.__setattr__(self, "min_loops", min_l)
        object.__setattr__(self, "max_loops", max_l)
        object.__setattr__(self, "default_loops", def_l)
        object.__setattr__(self, "kv_policies", pols)
        object.__setattr__(self, "has_exit_gate", bool(self.has_exit_gate))

    @classmethod
    def fixed(
        cls,
        num_loops: int,
        kv_policies: Tuple[str, ...] = (PER_LOOP,),
        has_exit_gate: bool = False,
    ) -> "LoopSpec":
        n = _check_pos_int(num_loops, "num_loops")
        return cls(
            default_loops=n,
            min_loops=n,
            max_loops=n,
            kv_policies=kv_policies,
            has_exit_gate=has_exit_gate,
        )

    @property
    def default_kv_policy(self) -> str:
        return self.kv_policies[0]

    def check_loops(
        self,
        num_loops: int,
        allow_untrained: bool = False,
        name: str = "num_loops",
    ) -> int:
        val = _check_pos_int(num_loops, name)
        if not allow_untrained and not (self.min_loops <= val <= self.max_loops):
            raise ValueError(
                f"{name}={val} outside trained range [{self.min_loops}, {self.max_loops}]; "
                f"set allow_untrained=True to override"
            )
        return val

    def check_kv_policy(self, policy: str, allow_untrained: bool = False) -> str:
        parse_kv_policy(policy)
        if not allow_untrained and policy not in self.kv_policies:
            raise ValueError(
                f"kv_policy={policy!r} not in trained policies {self.kv_policies}; "
                f"set allow_untrained=True to override"
            )
        return policy


# ---------------------------------------------------------------------------
# 2. Cache layout slots & bindings
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class KVSlotSpec:
    """Physical KV-cache slot geometry."""

    slot_id: int
    num_kv_heads: int
    head_dim: int
    v_head_dim: Optional[int] = None
    window: Optional[int] = None
    layer_id: Optional[int] = None
    family: int = 0

    def __post_init__(self) -> None:
        sid = _check_nonneg_int(self.slot_id, "slot_id")
        nkv = _check_pos_int(self.num_kv_heads, "num_kv_heads")
        hd = _check_pos_int(self.head_dim, "head_dim")
        vhd = hd if self.v_head_dim is None else _check_pos_int(self.v_head_dim, "v_head_dim")
        win = None if self.window is None else _check_pos_int(self.window, "window")
        lid = None if self.layer_id is None else _check_nonneg_int(self.layer_id, "layer_id")
        fam = _check_nonneg_int(self.family, "family")
        object.__setattr__(self, "slot_id", sid)
        object.__setattr__(self, "num_kv_heads", nkv)
        object.__setattr__(self, "head_dim", hd)
        object.__setattr__(self, "v_head_dim", vhd)
        object.__setattr__(self, "window", win)
        object.__setattr__(self, "layer_id", lid)
        object.__setattr__(self, "family", fam)

    def bytes_per_token(self, dtype_size: int = 2) -> int:
        ds = _check_pos_int(dtype_size, "dtype_size")
        assert self.v_head_dim is not None
        return self.num_kv_heads * (self.head_dim + self.v_head_dim) * ds


@dataclass(frozen=True)
class StateSlotSpec:
    """Physical recurrent/conv state slot geometry."""

    slot_id: int
    state_dim: int
    state_window: Optional[int] = None
    kind: str = "recurrent"
    layer_id: Optional[int] = None

    def __post_init__(self) -> None:
        sid = _check_nonneg_int(self.slot_id, "slot_id")
        sd = _check_pos_int(self.state_dim, "state_dim")
        sw = (
            None
            if self.state_window is None
            else _check_pos_int(self.state_window, "state_window")
        )
        lid = None if self.layer_id is None else _check_nonneg_int(self.layer_id, "layer_id")
        if not isinstance(self.kind, str) or not self.kind:
            raise ValueError(f"kind must be a non-empty str, got {self.kind!r}")
        object.__setattr__(self, "slot_id", sid)
        object.__setattr__(self, "state_dim", sd)
        object.__setattr__(self, "state_window", sw)
        object.__setattr__(self, "layer_id", lid)

    def bytes_per_token(self, dtype_size: int = 2) -> int:
        ds = _check_pos_int(dtype_size, "dtype_size")
        return self.state_dim * ds


class CacheLayout:
    """Logical-to-physical KV and recurrent state slot binding map."""

    def __init__(
        self,
        *,
        num_layers: int = 0,
        max_loops: int = 0,
        policy: Optional[str] = None,
    ) -> None:
        self.num_layers = _check_nonneg_int(num_layers, "num_layers")
        self.max_loops = _check_nonneg_int(max_loops, "max_loops")
        if policy is not None:
            parse_kv_policy(policy)
        self.policy = policy
        self.slots: List[KVSlotSpec] = []
        self.state_slots: List[StateSlotSpec] = []
        self._slot_map: Dict[Tuple[int, int], int] = {}
        self._writes: Dict[Tuple[int, int], List[int]] = {}
        self._extra_reads: Dict[Tuple[int, int], List[int]] = {}
        self._state_map: Dict[Tuple[int, int, str], int] = {}

    def add_slot(
        self,
        num_kv_heads: int,
        head_dim: int,
        v_head_dim: Optional[int] = None,
        *,
        window: Optional[int] = None,
        layer_id: Optional[int] = None,
        family: int = 0,
    ) -> int:
        sid = len(self.slots)
        self.slots.append(
            KVSlotSpec(
                slot_id=sid,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                v_head_dim=v_head_dim,
                window=window,
                layer_id=layer_id,
                family=family,
            )
        )
        return sid

    def add_state_slot(
        self,
        state_dim: int,
        state_window: Optional[int] = None,
        *,
        kind: str = "recurrent",
        layer_id: Optional[int] = None,
    ) -> int:
        sid = len(self.state_slots)
        self.state_slots.append(
            StateSlotSpec(
                slot_id=sid,
                state_dim=state_dim,
                state_window=state_window,
                kind=kind,
                layer_id=layer_id,
            )
        )
        return sid

    def _validate_slot(self, slot: int) -> int:
        sid = _check_nonneg_int(slot, "slot")
        if sid >= len(self.slots):
            raise IndexError(f"KV slot {sid} out of range [0, {len(self.slots)})")
        return sid

    def _validate_state_slot(self, slot: int) -> int:
        sid = _check_nonneg_int(slot, "slot")
        if sid >= len(self.state_slots):
            raise IndexError(
                f"State slot {sid} out of range [0, {len(self.state_slots)})"
            )
        return sid

    def bind(self, layer_id: int, loop_idx: int, slot: int, write: bool = True) -> None:
        lid = _check_nonneg_int(layer_id, "layer_id")
        r = _check_nonneg_int(loop_idx, "loop_idx")
        sid = self._validate_slot(slot)
        key = (lid, r)
        self._slot_map[key] = sid
        if write:
            wl = self._writes.setdefault(key, [])
            if sid not in wl:
                wl.append(sid)
        else:
            wl = self._writes.get(key)
            if wl is not None and sid in wl:
                wl.remove(sid)

    def bind_read(self, layer_id: int, loop_idx: int, slot: int) -> None:
        lid = _check_nonneg_int(layer_id, "layer_id")
        r = _check_nonneg_int(loop_idx, "loop_idx")
        sid = self._validate_slot(slot)
        key = (lid, r)
        rl = self._extra_reads.setdefault(key, [])
        if sid not in rl:
            rl.append(sid)

    def bind_state(self, layer_id: int, loop_idx: int, kind: str, slot: int) -> None:
        lid = _check_nonneg_int(layer_id, "layer_id")
        r = _check_nonneg_int(loop_idx, "loop_idx")
        if not isinstance(kind, str) or not kind:
            raise ValueError(f"kind must be a non-empty str, got {kind!r}")
        sid = self._validate_state_slot(slot)
        self._state_map[(lid, r, kind)] = sid

    def slot(self, layer_id: int, loop_idx: int) -> int:
        key = (_check_nonneg_int(layer_id, "layer_id"), _check_nonneg_int(loop_idx, "loop_idx"))
        if key not in self._slot_map:
            raise KeyError(f"No KV slot bound for layer={key[0]}, loop={key[1]}")
        return self._slot_map[key]

    def writes(self, layer_id: int, loop_idx: int) -> Tuple[int, ...]:
        key = (_check_nonneg_int(layer_id, "layer_id"), _check_nonneg_int(loop_idx, "loop_idx"))
        return tuple(self._writes.get(key, ()))

    def extra_reads(self, layer_id: int, loop_idx: int) -> Tuple[int, ...]:
        key = (_check_nonneg_int(layer_id, "layer_id"), _check_nonneg_int(loop_idx, "loop_idx"))
        return tuple(self._extra_reads.get(key, ()))

    def state_slot(self, layer_id: int, loop_idx: int, kind: str = "recurrent") -> int:
        key = (
            _check_nonneg_int(layer_id, "layer_id"),
            _check_nonneg_int(loop_idx, "loop_idx"),
            kind,
        )
        if key not in self._state_map:
            raise KeyError(
                f"No state slot bound for layer={key[0]}, loop={key[1]}, kind={kind!r}"
            )
        return self._state_map[key]

    def bytes_per_token(self, dtype_size: int = 2) -> int:
        ds = _check_pos_int(dtype_size, "dtype_size")
        kv_b = sum(s.bytes_per_token(ds) for s in self.slots)
        st_b = sum(s.bytes_per_token(ds) for s in self.state_slots)
        return kv_b + st_b

    @classmethod
    def from_policy(
        cls,
        num_layers: int,
        max_loops: int,
        policy: str,
        num_kv_heads: int,
        head_dim: int,
        v_head_dim: Optional[int] = None,
        state_dim: Optional[int] = None,
        state_window: Optional[int] = None,
    ) -> "CacheLayout":
        """Construct a ``CacheLayout`` for any supported KV-sharing policy."""
        n_layers = _check_pos_int(num_layers, "num_layers")
        n_loops = _check_pos_int(max_loops, "max_loops")
        base, param = parse_kv_policy(policy)
        n_kv = _check_pos_int(num_kv_heads, "num_kv_heads")
        hd = _check_pos_int(head_dim, "head_dim")
        vhd = hd if v_head_dim is None else _check_pos_int(v_head_dim, "v_head_dim")
        sd = None if state_dim is None else _check_pos_int(state_dim, "state_dim")
        sw = None if state_window is None else _check_pos_int(state_window, "state_window")

        layout = cls(num_layers=n_layers, max_loops=n_loops, policy=policy)

        if base == PER_LOOP:
            for layer_id in range(n_layers):
                for loop_idx in range(n_loops):
                    sid = layout.add_slot(n_kv, hd, vhd, window=None, layer_id=layer_id, family=0)
                    layout.bind(layer_id, loop_idx, sid, write=True)
                    if sd is not None:
                        st = layout.add_state_slot(sd, sw, kind="recurrent", layer_id=layer_id)
                        layout.bind_state(layer_id, loop_idx, "recurrent", st)

        elif base == LAST_LOOP:
            for layer_id in range(n_layers):
                sid = layout.add_slot(n_kv, hd, vhd, window=None, layer_id=layer_id, family=0)
                st = (
                    layout.add_state_slot(sd, sw, kind="recurrent", layer_id=layer_id)
                    if sd is not None
                    else None
                )
                for loop_idx in range(n_loops):
                    # Shared physical slot: last loop always survives; earlier loops write-overwrite.
                    layout.bind(layer_id, loop_idx, sid, write=True)
                    if st is not None:
                        layout.bind_state(layer_id, loop_idx, "recurrent", st)

        elif base == SHARE_PREV:
            k_prev = 1 if param is None else param
            for layer_id in range(n_layers):
                layer_slots: List[int] = []
                for loop_idx in range(n_loops):
                    sid = layout.add_slot(n_kv, hd, vhd, window=None, layer_id=layer_id, family=0)
                    layout.bind(layer_id, loop_idx, sid, write=True)
                    for prev in range(max(0, loop_idx - k_prev), loop_idx):
                        layout.bind_read(layer_id, loop_idx, layer_slots[prev])
                    layer_slots.append(sid)
                    if sd is not None:
                        st = layout.add_state_slot(sd, sw, kind="recurrent", layer_id=layer_id)
                        layout.bind_state(layer_id, loop_idx, "recurrent", st)

        elif base == FIRST_GLOBAL_WINDOW:
            assert param is not None
            win = param
            for layer_id in range(n_layers):
                s_global = layout.add_slot(
                    n_kv, hd, vhd, window=None, layer_id=layer_id, family=0
                )
                layout.bind(layer_id, 0, s_global, write=True)
                if sd is not None:
                    st0 = layout.add_state_slot(sd, sw, kind="recurrent", layer_id=layer_id)
                    layout.bind_state(layer_id, 0, "recurrent", st0)
                for loop_idx in range(1, n_loops):
                    s_win = layout.add_slot(
                        n_kv, hd, vhd, window=win, layer_id=layer_id, family=1
                    )
                    layout.bind(layer_id, loop_idx, s_win, write=True)
                    layout.bind_read(layer_id, loop_idx, s_global)
                    if sd is not None:
                        st = layout.add_state_slot(sd, sw, kind="recurrent", layer_id=layer_id)
                        layout.bind_state(layer_id, loop_idx, "recurrent", st)
        else:  # pragma: no cover - unreachable after parse_kv_policy
            raise ValueError(f"Unhandled policy: {policy!r}")

        return layout


# ---------------------------------------------------------------------------
# 3. Sparse state-checkpoint geometry
# ---------------------------------------------------------------------------

def _body_upto(stride: int, w: int, n: int) -> int:
    if n <= 0 or w <= 0 or stride >= NO_CHECKPOINTS:
        return 0
    if w >= stride:
        return n
    full, rem = divmod(n, stride)
    return full * w + max(0, rem - (stride - w))


def body_rows(stride: int, w: int, a: int, b: int) -> int:
    """Analytical ``O(1)`` count of ``p in [a, b)`` with ``p % stride >= stride - w``."""
    s = _check_pos_int(stride, "stride")
    win = _check_nonneg_int(w, "w")
    lo = _check_nonneg_int(a, "a")
    hi = _check_nonneg_int(b, "b")
    if hi <= lo or win == 0 or s >= NO_CHECKPOINTS:
        return 0
    if win >= s:
        return hi - lo
    return _body_upto(s, win, hi) - _body_upto(s, win, lo)


class StateCheckpoints:
    """Sparse recurrent/window checkpoint retention policy and exact row math."""

    def __init__(
        self,
        stride: int,
        dense_tokens: int = 0,
        windows: Sequence[int] = (1,),
        always: bool = False,
    ) -> None:
        self.stride = _check_pos_int(stride, "stride")
        self.dense_tokens = _check_nonneg_int(dense_tokens, "dense_tokens")
        if isinstance(windows, (str, bytes)):
            raise ValueError("windows must be a sequence of positive ints")
        wins = tuple(_check_pos_int(w, "windows[i]") for w in windows)
        if not wins:
            raise ValueError("windows must be non-empty")
        self.windows: Tuple[int, ...] = wins
        self.always = bool(always)

    @staticmethod
    def body_rows(stride: int, w: int, a: int, b: int) -> int:
        return body_rows(stride, w, a, b)

    def _window(self, g: int) -> int:
        gi = _check_nonneg_int(g, "g")
        if gi >= len(self.windows):
            raise IndexError(f"Window family index {gi} out of range [0, {len(self.windows)})")
        return self.windows[gi]

    def sparse(self, total_tokens: int) -> bool:
        t = _check_nonneg_int(total_tokens, "total_tokens")
        return self.always or t > self.dense_tokens

    def keep_mask(
        self,
        g: int,
        positions: Sequence[int] | np.ndarray,
        seg_ends: Sequence[int] | np.ndarray | int,
    ) -> np.ndarray:
        """Return boolean mask of positions retained for family ``g``."""
        w = self._window(g)
        pos = np.asarray(positions, dtype=np.int64)
        ends = np.broadcast_to(np.asarray(seg_ends, dtype=np.int64), pos.shape)
        is_sparse = self.always | (ends > self.dense_tokens)
        if self.stride >= NO_CHECKPOINTS:
            body = np.zeros(pos.shape, dtype=bool)
        elif w >= self.stride:
            body = np.ones(pos.shape, dtype=bool)
        else:
            body = (pos % self.stride) >= (self.stride - w)
        tail = pos >= (ends - w)
        return np.where(is_sparse, body | tail, True)

    def segment_rows(self, g: int, start: int, n: int) -> int:
        """Exact ``O(1)`` count of retained rows for segment ``[start, start + n)``."""
        w = self._window(g)
        st = _check_nonneg_int(start, "start")
        cnt = _check_nonneg_int(n, "n")
        if cnt == 0:
            return 0
        seg_end = st + cnt
        if not self.sparse(seg_end):
            return cnt
        tail_start = max(st, seg_end - w)
        return body_rows(self.stride, w, st, tail_start) + (seg_end - tail_start)

    def forward_rows(self, g: int, tokens: int, requests: int) -> int:
        """Tight upper bound on retained rows for a packed batch of ``tokens``/``requests``."""
        w = self._window(g)
        toks = _check_nonneg_int(tokens, "tokens")
        reqs = _check_nonneg_int(requests, "requests")
        if toks == 0 or reqs == 0:
            return 0
        if not self.sparse(toks):
            return toks
        return min(toks, body_rows(self.stride, w, 0, toks) + reqs * w)

    def usable_prefix_len(self, g: int, matched_len: int) -> int:
        """Deepest ``m <= matched_len`` aligned to checkpoint stride with full window."""
        w = self._window(g)
        ml = _check_nonneg_int(matched_len, "matched_len")
        if ml == 0:
            return 0
        if not self.sparse(ml):
            return ml
        if self.stride >= NO_CHECKPOINTS:
            return 0
        m = (ml // self.stride) * self.stride
        return 0 if m < w else m


# ---------------------------------------------------------------------------
# 4. Depth-sorted mixed-depth batcher
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DepthSortedBatch:
    """Stable non-increasing depth sort with active-prefix slicing & unsort."""

    depths: Tuple[int, ...]
    sorted_to_orig: np.ndarray
    orig_to_sorted: np.ndarray
    effective_max_depth: int
    _active_prefixes: Tuple[int, ...]

    @property
    def batch_size(self) -> int:
        return len(self.depths)

    def active_prefix(self, loop_idx: int) -> int:
        r = _check_nonneg_int(loop_idx, "loop_idx")
        if r >= self.effective_max_depth:
            return 0
        return self._active_prefixes[r]

    def unsort(self, values: Sequence[Any] | np.ndarray) -> Any:
        if len(values) != self.batch_size:
            raise ValueError(
                f"Expected {self.batch_size} values to unsort, got {len(values)}"
            )
        if isinstance(values, np.ndarray):
            return values[self.orig_to_sorted]
        return [values[int(i)] for i in self.orig_to_sorted]

    def schedule_record(self) -> Dict[str, Any]:
        return {
            "batch_size": self.batch_size,
            "depths": list(self.depths),
            "sorted_to_orig": [int(x) for x in self.sorted_to_orig],
            "orig_to_sorted": [int(x) for x in self.orig_to_sorted],
            "effective_max_depth": self.effective_max_depth,
            "active_prefixes": list(self._active_prefixes),
        }


def sort_batch(
    depths: Sequence[int],
    spec: LoopSpec,
    allow_untrained: bool = False,
) -> DepthSortedBatch:
    """Validate and stably sort requests in non-increasing loop-depth order."""
    if len(depths) == 0:
        raise ValueError("depths must be non-empty")
    validated = [
        spec.check_loops(d, allow_untrained=allow_untrained, name=f"depths[{i}]")
        for i, d in enumerate(depths)
    ]
    n = len(validated)
    order = sorted(range(n), key=lambda i: (-validated[i], i))
    s2o = np.asarray(order, dtype=np.int64)
    o2s = np.empty(n, dtype=np.int64)
    o2s[s2o] = np.arange(n, dtype=np.int64)
    sorted_depths = tuple(validated[i] for i in order)
    max_d = sorted_depths[0]
    active_prefixes = tuple(sum(1 for d in sorted_depths if d > r) for r in range(max_d))
    return DepthSortedBatch(
        depths=sorted_depths,
        sorted_to_orig=s2o,
        orig_to_sorted=o2s,
        effective_max_depth=max_d,
        _active_prefixes=active_prefixes,
    )


# ---------------------------------------------------------------------------
# 5. Request-level DepthHead
# ---------------------------------------------------------------------------

def _sigmoid_stable(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    out = np.empty_like(x)
    pos = x >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ez = np.exp(x[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out.astype(np.float32)


@dataclass(frozen=True)
class DepthHeadConfig:
    """Configuration for mean+last request-level dynamic-depth head."""

    hidden_size: int
    k_min: int
    max_loops: int
    tau: float = 0.5
    max_window: Optional[int] = None

    def __post_init__(self) -> None:
        h = _check_pos_int(self.hidden_size, "hidden_size")
        km = _check_pos_int(self.k_min, "k_min")
        ml = _check_pos_int(self.max_loops, "max_loops")
        if km > ml:
            raise ValueError(f"k_min ({km}) must be <= max_loops ({ml})")
        if isinstance(self.tau, bool) or not isinstance(self.tau, (int, float, np.floating)):
            raise ValueError(f"tau must be a finite float in [0, 1], got {self.tau!r}")
        tau_f = float(self.tau)
        if not np.isfinite(tau_f) or not (0.0 <= tau_f <= 1.0):
            raise ValueError(f"tau must be finite and in [0, 1], got {tau_f}")
        mw = None if self.max_window is None else _check_pos_int(self.max_window, "max_window")
        object.__setattr__(self, "hidden_size", h)
        object.__setattr__(self, "k_min", km)
        object.__setattr__(self, "max_loops", ml)
        object.__setattr__(self, "tau", tau_f)
        object.__setattr__(self, "max_window", mw)

    @property
    def num_gates(self) -> int:
        return self.max_loops - self.k_min


class DepthHead:
    """Mean+last hidden-state pooling and sigmoid continue-gate depth selector."""

    def __init__(
        self,
        config: DepthHeadConfig,
        weight: np.ndarray,
        bias: np.ndarray,
    ) -> None:
        self.config = config
        w = np.ascontiguousarray(weight, dtype=np.float32)
        b = np.ascontiguousarray(bias, dtype=np.float32)
        expected_w = (config.num_gates, 2 * config.hidden_size)
        expected_b = (config.num_gates,)
        if w.shape != expected_w:
            raise ValueError(f"weight shape {w.shape} != expected {expected_w}")
        if b.shape != expected_b:
            raise ValueError(f"bias shape {b.shape} != expected {expected_b}")
        if not np.all(np.isfinite(w)) or not np.all(np.isfinite(b)):
            raise ValueError("DepthHead weight and bias must be finite")
        self.weight = w
        self.bias = b

    def pool_mean_last(
        self,
        z: np.ndarray,
        max_window: Optional[int] = None,
    ) -> np.ndarray:
        arr = np.asarray(z, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] != self.config.hidden_size:
            raise ValueError(
                f"Expected z shape (seq_len>=1, {self.config.hidden_size}), got {arr.shape}"
            )
        w_lim = self.config.max_window if max_window is None else _check_pos_int(max_window, "max_window")
        win = arr.shape[0] if w_lim is None else min(arr.shape[0], w_lim)
        z_w = arr[:win]
        if not np.all(np.isfinite(z_w)):
            raise ValueError("Non-finite value encountered in pooled window z[:W]")
        mean_vec = z_w.mean(axis=0, dtype=np.float32)
        last_vec = z_w[win - 1]
        return np.concatenate([mean_vec, last_vec], axis=0)

    def predict_continue_scores(self, pooled: np.ndarray) -> np.ndarray:
        p = np.asarray(pooled, dtype=np.float32)
        if p.shape != (2 * self.config.hidden_size,):
            raise ValueError(
                f"Expected pooled shape ({2 * self.config.hidden_size},), got {p.shape}"
            )
        if not np.all(np.isfinite(p)):
            raise ValueError("Non-finite value in pooled vector")
        if self.config.num_gates == 0:
            return np.empty((0,), dtype=np.float32)
        logits = self.weight @ p + self.bias
        return _sigmoid_stable(logits)

    def choose_depth(
        self,
        z: np.ndarray,
        max_window: Optional[int] = None,
    ) -> int:
        pooled = self.pool_mean_last(z, max_window=max_window)
        scores = self.predict_continue_scores(pooled)
        for idx, score in enumerate(scores):
            if float(score) < self.config.tau:
                return self.config.k_min + idx
        return self.config.max_loops

    def window_mismatch(self, chunked_prefill_size: int) -> bool:
        chunk = _check_pos_int(chunked_prefill_size, "chunked_prefill_size")
        if self.config.max_window is None:
            return True
        return self.config.max_window > chunk


# ---------------------------------------------------------------------------
# 6. LoopKV XOR-delta + v7 lossless codec & DepthNamespacedRadixKVCache
# ---------------------------------------------------------------------------

@dataclass
class LoopKVPlane:
    """Single loop plane (raw for loop 0, XOR-delta for loop r>=1 when enabled)."""

    codec: str
    payload: bytes
    offsets: bytes
    chain_sha256: str
    raw_bytes: int

    @property
    def stored_bytes(self) -> int:
        return len(self.payload) + len(self.offsets)


@dataclass
class LoopKVRecord:
    """Compressed multi-loop KV tensor ``[R, T, Hkv, D]`` with chained SHA-256."""

    shape: Tuple[int, int, int, int]
    xor_delta: bool
    planes: List[LoopKVPlane]
    raw_bytes: int

    @property
    def stored_bytes(self) -> int:
        return sum(p.stored_bytes for p in self.planes)

    @property
    def compression_ratio(self) -> float:
        return (self.stored_bytes / self.raw_bytes) if self.raw_bytes else 1.0


def encode_loop_kv(
    kv: np.ndarray,
    *,
    compress: bool = True,
    xor_delta: bool = True,
) -> LoopKVRecord:
    """Losslessly compress multi-loop BF16/FP32 KV ``[R, T, Hkv, D]``.

    Loop 0 is encoded directly; loop ``r >= 1`` is XOR-delta encoded against
    loop ``r - 1`` when ``xor_delta=True``. Each plane uses ``xeno_py.v7`` only
    when ``plane.size >= 16384`` and encoded size strictly beats raw bytes,
    guaranteeing ``stored_bytes <= raw_bytes``.
    """
    u16 = _as_bf16_u16(kv)
    if u16.ndim != 4 or u16.shape[0] < 1:
        raise ValueError(f"Expected 4D KV tensor [R>=1, T, Hkv, D], got shape {u16.shape}")
    r_count = int(u16.shape[0])
    shape = (int(u16.shape[0]), int(u16.shape[1]), int(u16.shape[2]), int(u16.shape[3]))
    planes: List[LoopKVPlane] = []
    prev_chain = _CHAIN_INIT

    for r in range(r_count):
        if xor_delta and r > 0:
            plane = np.bitwise_xor(u16[r], u16[r - 1])
        else:
            plane = u16[r]
        flat = np.ascontiguousarray(plane, dtype=np.uint16).ravel()
        use_v7 = bool(compress and _v7 is not None and flat.size >= _V7_BLK)
        codec, payload, offsets = _encode_u16_payload(flat, compress=use_v7)
        chain_hex = _sha256_bytes(
            prev_chain,
            codec.encode("ascii"),
            struct.pack("<BQQ", int(bool(xor_delta)), len(payload), len(offsets)),
            payload,
            offsets,
        ).hex()
        prev_chain = bytes.fromhex(chain_hex)
        planes.append(
            LoopKVPlane(
                codec=codec,
                payload=payload,
                offsets=offsets,
                chain_sha256=chain_hex,
                raw_bytes=int(flat.nbytes),
            )
        )

    return LoopKVRecord(
        shape=shape,
        xor_delta=bool(xor_delta),
        planes=planes,
        raw_bytes=int(u16.nbytes),
    )


def decode_loop_kv(rec: LoopKVRecord, *, verify_hash: bool = True) -> np.ndarray:
    """Bit-exact inverse of :func:`encode_loop_kv` with chained SHA-256 verification."""
    r_count, t_len, h_kv, d = rec.shape
    if len(rec.planes) != r_count:
        raise ValueError(f"Expected {r_count} LoopKV planes, got {len(rec.planes)}")
    plane_shape = (t_len, h_kv, d)
    plane_elems = t_len * h_kv * d
    out = np.empty(rec.shape, dtype=np.uint16)
    prev_chain = _CHAIN_INIT

    for r, plane in enumerate(rec.planes):
        if verify_hash:
            got_hex = _sha256_bytes(
                prev_chain,
                plane.codec.encode("ascii"),
                struct.pack(
                    "<BQQ",
                    int(bool(rec.xor_delta)),
                    len(plane.payload),
                    len(plane.offsets),
                ),
                plane.payload,
                plane.offsets,
            ).hex()
            if got_hex != plane.chain_sha256:
                raise ValueError(
                    f"LoopKV plane {r} integrity check failed: "
                    f"expected {plane.chain_sha256[:12]}, got {got_hex[:12]}"
                )
            prev_chain = bytes.fromhex(got_hex)
        decoded = _decode_u16_payload(
            plane.codec, plane.payload, plane.offsets, plane_elems, plane_shape
        )
        if rec.xor_delta and r > 0:
            out[r] = np.bitwise_xor(out[r - 1], decoded)
        else:
            out[r] = decoded
    return out


@dataclass(frozen=True)
class WindowFamilySpec:
    """Specification for a windowed KV or sparse recurrent state family (id >= 1)."""

    window: int
    win_stride: int = 1

    def __post_init__(self) -> None:
        w = _check_pos_int(self.window, "window")
        s = _check_pos_int(self.win_stride, "win_stride")
        object.__setattr__(self, "window", w)
        object.__setattr__(self, "win_stride", s)


@dataclass
class _RadixNode:
    digest: str
    parent: Optional[str]
    depth: int  # 0-based position in tokens (in units of block_tokens)
    n_tokens: int
    families: Set[int] = field(default_factory=set)
    children: Set[str] = field(default_factory=set)
    last_access: int = 0


@dataclass
class _NamespaceTree:
    namespace: Tuple[str, int]
    nodes: Dict[str, _RadixNode] = field(default_factory=dict)
    roots: Set[str] = field(default_factory=set)
    loop_kv: Dict[str, LoopKVRecord] = field(default_factory=dict)
    tick: int = 0
    evictions: int = 0
    head_evictions: int = 0
    queries: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0

    def next_tick(self) -> int:
        self.tick += 1
        return self.tick


class DepthNamespacedRadixKVCache:
    """Depth/policy-isolated Radix prefix KV cache with multi-family rollback & LoopKV."""

    def __init__(
        self,
        *,
        block_tokens: int = 1,
        families: Optional[Dict[int, WindowFamilySpec] | Sequence[WindowFamilySpec]] = None,
        keep_window_tails: bool = True,
        compress: bool = True,
    ) -> None:
        self.block_tokens = _check_pos_int(block_tokens, "block_tokens")
        self.keep_window_tails = bool(keep_window_tails)
        self.compress = bool(compress)

        fam_map: Dict[int, WindowFamilySpec] = {}
        if families is not None:
            if isinstance(families, dict):
                for fid, spec in families.items():
                    f = _check_pos_int(fid, "family_id")
                    if not isinstance(spec, WindowFamilySpec):
                        raise TypeError(
                            f"Expected WindowFamilySpec for family {f}, got {type(spec).__name__}"
                        )
                    fam_map[f] = spec
            else:
                for idx, spec in enumerate(families, start=1):
                    if not isinstance(spec, WindowFamilySpec):
                        raise TypeError(
                            f"Expected WindowFamilySpec for family {idx}, got {type(spec).__name__}"
                        )
                    fam_map[idx] = spec
        self.families: Dict[int, WindowFamilySpec] = fam_map
        self._trees: Dict[Tuple[str, int], _NamespaceTree] = {}

    @staticmethod
    def _make_namespace(kv_policy: str, num_loops: int) -> Tuple[str, int]:
        parse_kv_policy(kv_policy)
        nl = _check_pos_int(num_loops, "num_loops")
        return (kv_policy, nl)

    def _ns_salt(self, ns: Tuple[str, int], salt: bytes) -> bytes:
        ns_tag = f"{ns[0]}:{ns[1]}".encode("utf-8")
        return struct.pack("<Q", len(ns_tag)) + ns_tag + bytes(salt)

    def _block_hashes(
        self,
        ns: Tuple[str, int],
        token_ids: Sequence[int] | np.ndarray,
        salt: bytes,
    ) -> List[str]:
        toks = np.asarray(token_ids, dtype=np.int64).ravel()
        n_full = int(toks.size // self.block_tokens)
        ns_salt = self._ns_salt(ns, salt)
        parent: Optional[str] = None
        hashes: List[str] = []
        for i in range(n_full):
            start = i * self.block_tokens
            h = block_hash(parent, toks[start : start + self.block_tokens], salt=ns_salt)
            hashes.append(h)
            parent = h
        return hashes

    def _get_tree(self, ns: Tuple[str, int], *, create: bool = False) -> Optional[_NamespaceTree]:
        tree = self._trees.get(ns)
        if tree is None and create:
            tree = _NamespaceTree(namespace=ns)
            self._trees[ns] = tree
        return tree

    def namespaces(self) -> List[Tuple[str, int]]:
        return sorted(self._trees.keys())

    def insert(
        self,
        kv_policy: str,
        num_loops: int,
        token_ids: Sequence[int] | np.ndarray,
        *,
        families: Optional[Sequence[int]] = None,
        salt: bytes = b"",
    ) -> Dict[str, Any]:
        """Insert a token prefix into its isolated ``(kv_policy, num_loops)`` radix tree."""
        ns = self._make_namespace(kv_policy, num_loops)
        tree = self._get_tree(ns, create=True)
        assert tree is not None
        hashes = self._block_hashes(ns, token_ids, salt)
        present = {0}
        if families is None:
            present.update(self.families.keys())
        else:
            for fid in families:
                f = _check_nonneg_int(fid, "family_id")
                if f != 0 and f not in self.families:
                    raise ValueError(f"Unknown family_id {f}")
                present.add(f)

        now = tree.next_tick()
        parent: Optional[str] = None
        inserted = 0
        reused = 0
        for depth_idx, h in enumerate(hashes):
            node = tree.nodes.get(h)
            if node is None:
                node = _RadixNode(
                    digest=h,
                    parent=parent,
                    depth=depth_idx,
                    n_tokens=self.block_tokens,
                    families=set(present),
                    last_access=now,
                )
                tree.nodes[h] = node
                if parent is None:
                    tree.roots.add(h)
                else:
                    tree.nodes[parent].children.add(h)
                inserted += 1
            else:
                node.families.update(present)
                node.last_access = now
                reused += 1
            parent = h

        return {
            "namespace": ns,
            "inserted_blocks": inserted,
            "reused_blocks": reused,
            "last_digest": hashes[-1] if hashes else None,
        }

    def _usable(
        self,
        ns: Tuple[str, int],
        path_nodes: Sequence[_RadixNode],
    ) -> int:
        """Exact rollback to deepest token count where ALL windowed families are valid.

        Every windowed family ``f`` with ``(window=w, win_stride=s)`` must be:
        1. Stride-aligned (``s < NO_CHECKPOINTS``, ``m % s == 0``, ``m >= w``).
        2. Contiguously materialized over ``[m - w .. m - 1]``.
        """
        matched_tokens = len(path_nodes) * self.block_tokens
        if matched_tokens == 0 or not self.families:
            return matched_tokens
        if any(spec.win_stride >= NO_CHECKPOINTS for spec in self.families.values()):
            return 0

        # Check candidate end-token lengths from deepest downward in block_tokens steps.
        for n_blk in range(len(path_nodes), 0, -1):
            m = n_blk * self.block_tokens
            ok = True
            for fid, spec in self.families.items():
                if m < spec.window or (m % spec.win_stride) != 0:
                    ok = False
                    break
                start_tok = m - spec.window
                start_blk = start_tok // self.block_tokens
                for b_idx in range(start_blk, n_blk):
                    if fid not in path_nodes[b_idx].families:
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                return m
        return 0

    def match(
        self,
        kv_policy: str,
        num_loops: int,
        token_ids: Sequence[int] | np.ndarray,
        *,
        salt: bytes = b"",
    ) -> Dict[str, Any]:
        """Match prefix strictly inside ``(kv_policy, num_loops)`` with exact rollback."""
        ns = self._make_namespace(kv_policy, num_loops)
        toks = np.asarray(token_ids, dtype=np.int64).ravel()
        tree = self._get_tree(ns, create=False)
        if tree is None:
            return {
                "namespace": ns,
                "matched_tokens": 0,
                "usable_tokens": 0,
                "matched_blocks": 0,
                "hit": False,
            }

        hashes = self._block_hashes(ns, toks, salt)
        path_nodes: List[_RadixNode] = []
        now = tree.next_tick()
        for h in hashes:
            node = tree.nodes.get(h)
            if node is None:
                break
            node.last_access = now
            path_nodes.append(node)

        matched_tokens = len(path_nodes) * self.block_tokens
        usable_tokens = self._usable(ns, path_nodes)
        tree.queries += 1
        tree.prompt_tokens += int(toks.size)
        tree.cached_tokens += usable_tokens
        return {
            "namespace": ns,
            "matched_tokens": matched_tokens,
            "usable_tokens": usable_tokens,
            "matched_blocks": len(path_nodes),
            "hit": usable_tokens > 0,
        }

    def evict_window_head(
        self,
        kv_policy: str,
        num_loops: int,
        token_ids: Sequence[int] | np.ndarray,
        family_id: int,
        count: int,
        *,
        salt: bytes = b"",
    ) -> int:
        """Evict up to ``count`` blocks of ``family_id`` along ``token_ids``.

        When ``keep_window_tails=True`` (default), head blocks before the tail
        window ``[L - w .. L - 1]`` are evicted first and tail blocks are kept
        protected. When ``keep_window_tails=False``, tail blocks are evicted first.
        """
        ns = self._make_namespace(kv_policy, num_loops)
        fid = _check_pos_int(family_id, "family_id")
        if fid not in self.families:
            raise ValueError(f"Unknown windowed family_id {fid}")
        limit = _check_nonneg_int(count, "count")
        tree = self._get_tree(ns, create=False)
        if tree is None or limit == 0:
            return 0

        hashes = self._block_hashes(ns, token_ids, salt)
        path_nodes: List[_RadixNode] = []
        for h in hashes:
            node = tree.nodes.get(h)
            if node is None:
                break
            path_nodes.append(node)
        if not path_nodes:
            return 0

        win = self.families[fid].window
        total_toks = len(path_nodes) * self.block_tokens
        tail_start_tok = max(0, total_toks - win)
        tail_start_blk = tail_start_tok // self.block_tokens

        evicted = 0
        if self.keep_window_tails:
            # Head-first eviction; protect tail [tail_start_blk .. end).
            for node in path_nodes[:tail_start_blk]:
                if evicted >= limit:
                    break
                if fid in node.families:
                    node.families.discard(fid)
                    evicted += 1
                    tree.head_evictions += 1
        else:
            for node in reversed(path_nodes):
                if evicted >= limit:
                    break
                if fid in node.families:
                    node.families.discard(fid)
                    evicted += 1
                    tree.evictions += 1
        return evicted

    def insert_loop_kv(
        self,
        kv_policy: str,
        num_loops: int,
        token_ids: Sequence[int] | np.ndarray,
        kv_tensor: np.ndarray,
        *,
        families: Optional[Sequence[int]] = None,
        salt: bytes = b"",
    ) -> Dict[str, Any]:
        """Insert tokens and store XOR-delta + v7 compressed LoopKV ``[R, T, Hkv, D]``."""
        ns = self._make_namespace(kv_policy, num_loops)
        base, _ = parse_kv_policy(kv_policy)
        ins = self.insert(kv_policy, num_loops, token_ids, families=families, salt=salt)
        digest = ins["last_digest"]
        if digest is None:
            raise ValueError("token_ids must contain at least one full block for LoopKV storage")

        rec = encode_loop_kv(
            kv_tensor,
            compress=self.compress,
            xor_delta=(base == PER_LOOP),
        )
        tree = self._get_tree(ns, create=True)
        assert tree is not None
        tree.loop_kv[digest] = rec
        return {
            **ins,
            "raw_bytes": rec.raw_bytes,
            "stored_bytes": rec.stored_bytes,
            "compression_ratio": rec.compression_ratio,
            "xor_delta": rec.xor_delta,
            "codecs": [p.codec for p in rec.planes],
        }

    def fetch_loop_kv(
        self,
        kv_policy: str,
        num_loops: int,
        token_ids: Sequence[int] | np.ndarray,
        *,
        salt: bytes = b"",
        verify_hash: bool = True,
    ) -> Optional[np.ndarray]:
        """Fetch & integrity-verify LoopKV strictly from ``(kv_policy, num_loops)``."""
        ns = self._make_namespace(kv_policy, num_loops)
        tree = self._get_tree(ns, create=False)
        if tree is None:
            return None
        hashes = self._block_hashes(ns, token_ids, salt)
        if not hashes:
            return None
        rec = tree.loop_kv.get(hashes[-1])
        if rec is None:
            return None
        return decode_loop_kv(rec, verify_hash=verify_hash)

    def get_loop_kv_record(
        self,
        kv_policy: str,
        num_loops: int,
        token_ids: Sequence[int] | np.ndarray,
        *,
        salt: bytes = b"",
    ) -> Optional[LoopKVRecord]:
        ns = self._make_namespace(kv_policy, num_loops)
        tree = self._get_tree(ns, create=False)
        if tree is None:
            return None
        hashes = self._block_hashes(ns, token_ids, salt)
        if not hashes:
            return None
        return tree.loop_kv.get(hashes[-1])

    def stats(
        self,
        kv_policy: Optional[str] = None,
        num_loops: Optional[int] = None,
    ) -> Dict[str, Any]:
        if kv_policy is not None or num_loops is not None:
            if kv_policy is None or num_loops is None:
                raise ValueError("Provide both kv_policy and num_loops, or neither")
            ns = self._make_namespace(kv_policy, num_loops)
            tree = self._get_tree(ns, create=False)
            if tree is None:
                return {
                    "namespace": ns,
                    "nodes": 0,
                    "loop_kv_entries": 0,
                    "raw_bytes": 0,
                    "stored_bytes": 0,
                    "head_evictions": 0,
                }
            raw_b = sum(r.raw_bytes for r in tree.loop_kv.values())
            st_b = sum(r.stored_bytes for r in tree.loop_kv.values())
            return {
                "namespace": ns,
                "nodes": len(tree.nodes),
                "loop_kv_entries": len(tree.loop_kv),
                "raw_bytes": raw_b,
                "stored_bytes": st_b,
                "compression_ratio": (st_b / raw_b) if raw_b else 1.0,
                "head_evictions": tree.head_evictions,
                "queries": tree.queries,
                "cached_tokens": tree.cached_tokens,
            }
        total_nodes = sum(len(t.nodes) for t in self._trees.values())
        total_kv = sum(len(t.loop_kv) for t in self._trees.values())
        raw_b = sum(r.raw_bytes for t in self._trees.values() for r in t.loop_kv.values())
        st_b = sum(r.stored_bytes for t in self._trees.values() for r in t.loop_kv.values())
        return {
            "namespaces": len(self._trees),
            "nodes": total_nodes,
            "loop_kv_entries": total_kv,
            "raw_bytes": raw_b,
            "stored_bytes": st_b,
            "compression_ratio": (st_b / raw_b) if raw_b else 1.0,
        }


# ---------------------------------------------------------------------------
# 7. Split-3 BF16 exact FP32 decomposition & chunked GEMV
# ---------------------------------------------------------------------------

def split3_bf16(
    w_f32: np.ndarray,
) -> Tuple[Tuple[np.ndarray, ...], int]:
    """Decompose FP32 weights into 1 or 3 exact BF16 (``uint16``) terms.

    Auto-selects the 1-term fast path when ``w_f32`` is already exactly
    representable in BF16 (all residual terms zero). Otherwise emits
    ``(w1, w2, w3)`` such that ``w1 + w2 + w3 == w_f32`` bit-for-bit in IEEE
    FP32 for all finite normal values.
    """
    w = np.ascontiguousarray(w_f32, dtype=np.float32)
    finite = np.isfinite(w)

    w1 = f32_to_bf16_u16(w)
    f1 = bf16_u16_to_f32(w1)
    overflow = finite & ~np.isfinite(f1)
    if bool(np.any(overflow)):
        w1_trunc = (w.view(np.uint32) >> np.uint32(16)).astype(np.uint16)
        w1 = np.where(overflow, w1_trunc, w1).astype(np.uint16, copy=False)
        f1 = bf16_u16_to_f32(w1)
    w_safe = np.where(finite, w, np.float32(0.0))
    f1_safe = np.where(finite, f1, np.float32(0.0))
    r1 = (w_safe - f1_safe).astype(np.float32)
    w2 = f32_to_bf16_u16(r1)
    r2 = (r1 - bf16_u16_to_f32(w2)).astype(np.float32)
    w3 = f32_to_bf16_u16(r2)

    if bool(np.all((w2 & np.uint16(0x7FFF)) == 0) and np.all((w3 & np.uint16(0x7FFF)) == 0)):
        return (w1,), 1
    return (w1, w2, w3), 3


def gemv_split3_bf16(
    x_bf16: np.ndarray,
    w_terms: Sequence[np.ndarray],
    *,
    chunk_k: int = SPLIT3_CHUNK_K,
) -> np.ndarray:
    """Chunked ``K=64`` GEMV summing small BF16 terms first before IEEE FP32 add.

    Args:
        x_bf16: 1D ``(K,)`` or 2D ``(B, K)`` BF16 ``uint16`` (or float converted
            via RNE BF16).
        w_terms: Tuple of 1 or 3 BF16 ``uint16`` weight matrices ``(M, K)``.
        chunk_k: Chunk size along ``K`` (default ``64``).
    """
    ck = _check_pos_int(chunk_k, "chunk_k")
    n_terms = len(w_terms)
    if n_terms not in (1, 3):
        raise ValueError(f"Expected 1 or 3 BF16 weight terms, got {n_terms}")

    x_u16 = _as_bf16_u16(x_bf16)
    if x_u16.ndim not in (1, 2):
        raise ValueError(f"Expected 1D (K,) or 2D (B, K) activation, got shape {x_u16.shape}")
    k_dim = x_u16.shape[-1]
    x_f32 = bf16_u16_to_f32(x_u16)

    w_f32_list: List[np.ndarray] = []
    m_dim: Optional[int] = None
    for idx, wt in enumerate(w_terms):
        arr = np.asarray(wt)
        if arr.dtype != np.uint16:
            raise TypeError(f"w_terms[{idx}] must be uint16 BF16, got {arr.dtype}")
        if arr.ndim != 2 or arr.shape[1] != k_dim:
            raise ValueError(
                f"w_terms[{idx}] shape {arr.shape} incompatible with K={k_dim}"
            )
        if m_dim is None:
            m_dim = int(arr.shape[0])
        elif arr.shape[0] != m_dim:
            raise ValueError(
                f"w_terms[{idx}] rows {arr.shape[0]} != w_terms[0] rows {m_dim}"
            )
        w_f32_list.append(bf16_u16_to_f32(arr))

    assert m_dim is not None
    out_shape = (m_dim,) if x_u16.ndim == 1 else (int(x_u16.shape[0]), m_dim)

    if n_terms == 1:
        acc = np.zeros(out_shape, dtype=np.float32)
        w1 = w_f32_list[0]
        for k0 in range(0, k_dim, ck):
            k1 = min(k0 + ck, k_dim)
            c1 = (x_f32[..., k0:k1] @ w1[:, k0:k1].T).astype(np.float32)
            acc = (acc + c1).astype(np.float32)
        return acc

    w1, w2, w3 = w_f32_list
    total3 = np.zeros(out_shape, dtype=np.float32)
    total2 = np.zeros(out_shape, dtype=np.float32)
    total1 = np.zeros(out_shape, dtype=np.float32)
    for k0 in range(0, k_dim, ck):
        k1 = min(k0 + ck, k_dim)
        x_c = x_f32[..., k0:k1]
        c3 = (x_c @ w3[:, k0:k1].T).astype(np.float32)
        c2 = (x_c @ w2[:, k0:k1].T).astype(np.float32)
        c1 = (x_c @ w1[:, k0:k1].T).astype(np.float32)
        total3 = (total3 + c3).astype(np.float32)
        total2 = (total2 + c2).astype(np.float32)
        total1 = (total1 + c1).astype(np.float32)
    # Match core/xeno_loop_engine.h: (total3 + total2) + total1 at end of loop.
    return ((total3 + total2).astype(np.float32) + total1).astype(np.float32)
