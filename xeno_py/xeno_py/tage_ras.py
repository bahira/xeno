"""Geometric TAGE next-token predictor, undoable Structural RAS, and fused drafter.

Pure Python + NumPy + stdlib (zero PyTorch or network dependencies).

Components:
- ``GeometricTagePredictor``: 8 geometric history lengths
  ``L = (1, 2, 3, 5, 8, 13, 21, 34)`` with exact token hashing on ``T0..T4``
  and compressed structural PHIST hashing on ``T5..T7``. Uses Seznec signed
  saturating counters ``ctr in [-4, +3]``, usefulness counters ``u in [0, 3]``,
  ``altpred`` fallback, ``u == 0`` longer-table allocation, and periodic
  usefulness aging. Strictly causal: ``query_draft`` is completely read-only;
  state mutates ONLY inside ``on_tokens_committed`` (and ``reset``).
- ``StructuralRas``: 64-entry per-slot stack tracking nested scopes
  (``<think>``/``</think>``, ``<invoke>``/``</invoke>``, ``{``/``}``,
  ``[``/``]``, ``(``/``)``, triple backtick fences, ``\\begin{...}``/``\\end{...}``)
  across 50-500+ token gaps, with an exact undo-log ``rollback(n_rewind)`` that
  restores both pushed AND popped (and overflow-dropped) frames.
- ``TageRasDrafter``: fuses ``GeometricTagePredictor`` + ``StructuralRas`` and
  emits a valid ``DraftTree`` via :func:`xeno_py.dflash_tree.build_dynamic_tree`.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import re
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .dflash_tree import DraftTree, build_dynamic_tree

__all__ = [
    "GEOMETRIC_HISTORY_LENGTHS",
    "RAS_MAX_DEPTH",
    "TageEntry",
    "TagePrediction",
    "GeometricTagePredictor",
    "RasFrame",
    "StructuralRas",
    "TageRasDrafter",
]

GEOMETRIC_HISTORY_LENGTHS: Tuple[int, ...] = (1, 2, 3, 5, 8, 13, 21, 34)
NUM_EXACT_TABLES: int = 5  # T0..T4 use exact token IDs; T5..T7 use compressed structural PHIST
RAS_MAX_DEPTH: int = 64

_MASK64 = (1 << 64) - 1
_FMIX_A = 0xFF51AFD7ED558CCD
_FMIX_B = 0xC4CEB9FE1A85EC53
_GOLDEN64 = 0x9E3779B97F4A7C15

_CTR_MIN = -4
_CTR_MAX = 3
_U_MIN = 0
_U_MAX = 3

_BEGIN_RE = re.compile(r"^\\begin\{([A-Za-z0-9*_-]+)\}$")
_END_RE = re.compile(r"^\\end\{([A-Za-z0-9*_-]+)\}$")
_INVOKE_OPEN_RE = re.compile(r"^<invoke(?:\s+[^>]*)?>$")


def _splitmix64(x: int) -> int:
    z = (x + _GOLDEN64) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (z ^ (z >> 31)) & _MASK64


def _rotl64(x: int, r: int) -> int:
    return ((x << r) | (x >> (64 - r))) & _MASK64


def _default_structural_code(tok: int) -> int:
    """Compress a token ID into an 8-bit structural PHIST symbol."""
    t = int(tok) & _MASK64
    return ((t ^ (t >> 8) ^ (t >> 16) ^ (t >> 24)) * 0x9D) >> 8 & 0xFF


def _ctr_to_conf(ctr: int) -> float:
    """Map Seznec counter ``ctr in [-4..+3]`` to a monotone confidence in ``(0, 1)``."""
    # Positive counters represent confident hits; negative counters fall below 0.5.
    return float(ctr + 5) / 9.0


@dataclass
class TageEntry:
    """Single slot in a tagged TAGE predictor table."""

    valid: bool = False
    tag: int = 0
    pred_tok: int = 0
    ctr: int = 0  # Seznec signed saturating counter in [-4, +3]
    u: int = 0  # Seznec usefulness counter in [0, 3]


@dataclass(frozen=True)
class TagePrediction:
    """Immutable read-only prediction produced by ``GeometricTagePredictor.query_draft``."""

    token: Optional[int]
    confidence: float
    provider_table: int  # -1 for base predictor, 0..7 for T0..T7
    alt_token: Optional[int]
    alt_confidence: float
    candidates: Tuple[Tuple[int, float], ...]


class GeometricTagePredictor:
    """8-table geometric TAGE next-token predictor (strictly causal).

    Tables ``T0..T4`` hash exact token IDs for lengths ``(1, 2, 3, 5, 8)``.
    Tables ``T5..T7`` hash compressed structural path history (PHIST) for lengths
    ``(13, 21, 34)``.

    Strict causality invariant:
    - ``query_draft`` never mutates any field of this object (tables, base
      table, history, counters, or aging clock).
    - All mutations happen exclusively inside ``on_tokens_committed`` (or ``reset``).
    """

    HISTORY_LENGTHS: Tuple[int, ...] = GEOMETRIC_HISTORY_LENGTHS

    def __init__(
        self,
        table_size: int = 2048,
        tag_bits: Sequence[int] = (9, 9, 10, 10, 11, 12, 13, 14),
        aging_period: int = 16384,
        structural_fn: Optional[Callable[[int], int]] = None,
        max_history: Optional[int] = None,
        max_candidates: int = 4,
    ) -> None:
        if table_size <= 0 or (table_size & (table_size - 1)) != 0:
            raise ValueError(f"table_size must be a power of 2, got {table_size}")
        if len(tag_bits) != len(self.HISTORY_LENGTHS):
            raise ValueError(
                f"tag_bits length {len(tag_bits)} != {len(self.HISTORY_LENGTHS)}"
            )
        if aging_period <= 0:
            raise ValueError(f"aging_period must be positive, got {aging_period}")
        if max_candidates <= 0:
            raise ValueError(f"max_candidates must be positive, got {max_candidates}")

        self.table_size = int(table_size)
        self._index_mask = self.table_size - 1
        self.tag_bits = tuple(int(b) for b in tag_bits)
        self._tag_masks = tuple((1 << b) - 1 for b in self.tag_bits)
        self.aging_period = int(aging_period)
        self._structural_fn = structural_fn or _default_structural_code
        self.max_history = (
            max(self.HISTORY_LENGTHS) if max_history is None else max(int(max_history), max(self.HISTORY_LENGTHS))
        )
        self.max_candidates = int(max_candidates)

        self.tables: List[List[TageEntry]] = []
        self.base_counts: Dict[int, Counter] = {}
        self.unigram_counts: Counter = Counter()
        self._history: List[int] = []
        self._commit_count: int = 0
        self._correct_count: int = 0
        self._allocation_count: int = 0
        self._aging_count: int = 0
        self.reset()

    def reset(self) -> None:
        """Reset all predictor tables, history, and telemetry."""
        self.tables = [
            [TageEntry() for _ in range(self.table_size)]
            for _ in range(len(self.HISTORY_LENGTHS))
        ]
        self.base_counts = {}
        self.unigram_counts = Counter()
        self._history = []
        self._commit_count = 0
        self._correct_count = 0
        self._allocation_count = 0
        self._aging_count = 0

    def _hash_table(self, table_idx: int, ctx: Sequence[int]) -> Tuple[int, int]:
        """Compute deterministic ``(index, tag)`` without mutating state."""
        length = self.HISTORY_LENGTHS[table_idx]
        n = len(ctx)
        start = n - length if n > length else 0
        seg = ctx[start:]

        # Seed mixes table index and actual available length to separate short prefixes.
        h_idx = _splitmix64((table_idx + 1) * _GOLDEN64 ^ len(seg))
        h_tag = _splitmix64(((table_idx + 17) * _FMIX_A) ^ (len(seg) << 1))

        if table_idx < NUM_EXACT_TABLES:
            # T0..T4: exact token IDs.
            for tok in seg:
                t = int(tok) & _MASK64
                h_idx = _splitmix64(h_idx ^ t)
                h_tag = (_rotl64(h_tag, 11) ^ _splitmix64(t ^ _FMIX_B)) & _MASK64
        else:
            # T5..T7: compressed structural path history (PHIST).
            phist = 0
            for tok in seg:
                code = int(self._structural_fn(int(tok))) & 0xFF
                phist = (_rotl64(phist, 7) ^ code) & _MASK64
            h_idx = _splitmix64(h_idx ^ phist)
            h_tag = _splitmix64(h_tag ^ _rotl64(phist, 19) ^ length)

        idx = h_idx & self._index_mask
        tag = h_tag & self._tag_masks[table_idx]
        return int(idx), int(tag)

    def _base_candidates(self, ctx: Sequence[int]) -> List[Tuple[int, float]]:
        """Read-only base predictor candidates from order-1 table or unigram fallback."""
        if ctx:
            counter = self.base_counts.get(int(ctx[-1]))
            if counter:
                total = float(sum(counter.values()))
                top = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))[: self.max_candidates]
                return [(int(tok), float(cnt) / total) for tok, cnt in top]
        if self.unigram_counts:
            total = float(sum(self.unigram_counts.values()))
            top = sorted(self.unigram_counts.items(), key=lambda kv: (-kv[1], kv[0]))[: self.max_candidates]
            return [(int(tok), float(cnt) / total) for tok, cnt in top]
        return []

    def _lookup_matches(
        self, ctx: Sequence[int]
    ) -> Tuple[List[Tuple[int, int, int, TageEntry]], List[Tuple[int, int]]]:
        """Return matching ``(table_idx, slot_idx, tag, entry)`` oldest-to-longest plus all indices."""
        matches: List[Tuple[int, int, int, TageEntry]] = []
        indices: List[Tuple[int, int]] = []
        for t in range(len(self.HISTORY_LENGTHS)):
            idx, tag = self._hash_table(t, ctx)
            indices.append((idx, tag))
            entry = self.tables[t][idx]
            if entry.valid and entry.tag == tag:
                matches.append((t, idx, tag, entry))
        return matches, indices

    def _resolve_prediction(
        self, ctx: Sequence[int]
    ) -> Tuple[
        Optional[int],
        float,
        int,
        Optional[int],
        float,
        List[Tuple[int, float]],
        List[Tuple[int, int, int, TageEntry]],
        List[Tuple[int, int]],
    ]:
        matches, indices = self._lookup_matches(ctx)
        base_cands = self._base_candidates(ctx)
        base_tok = base_cands[0][0] if base_cands else None
        base_conf = base_cands[0][1] if base_cands else 0.0

        provider_rec: Optional[Tuple[int, int, int, TageEntry]] = matches[-1] if matches else None

        # Choose altpred: longest earlier match with ctr >= 0, else base predictor.
        alt_tok: Optional[int] = base_tok
        alt_conf: float = base_conf
        for t, _idx, _tag, entry in reversed(matches[:-1]):
            if entry.ctr >= 0:
                alt_tok = int(entry.pred_tok)
                alt_conf = _ctr_to_conf(entry.ctr)
                break

        if provider_rec is not None and provider_rec[3].ctr >= 0:
            prov_table = provider_rec[0]
            pred_tok = int(provider_rec[3].pred_tok)
            pred_conf = _ctr_to_conf(provider_rec[3].ctr)
        elif provider_rec is not None:
            # Negative provider counter falls back to altpred (Seznec ctr < 0 rule).
            prov_table = -1
            pred_tok = alt_tok
            pred_conf = alt_conf
        else:
            prov_table = -1
            pred_tok = base_tok
            pred_conf = base_conf

        # Build ranked candidate distribution summing to <= 1.0 (read-only).
        scores: Dict[int, float] = {}
        if pred_tok is not None:
            scores[pred_tok] = max(scores.get(pred_tok, 0.0), max(0.05, pred_conf))
        if alt_tok is not None and alt_tok != pred_tok:
            scores[alt_tok] = max(scores.get(alt_tok, 0.0), max(0.02, alt_conf * 0.6))
        for t, _idx, _tag, entry in reversed(matches):
            if entry.ctr >= 0:
                c = _ctr_to_conf(entry.ctr) * (0.4 + 0.05 * t)
                scores[int(entry.pred_tok)] = max(scores.get(int(entry.pred_tok), 0.0), c)
        for tok, p in base_cands:
            scores[tok] = max(scores.get(tok, 0.0), p * 0.35)

        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[: self.max_candidates]
        total = float(sum(v for _, v in ranked))
        if total > 0.0:
            cands = [(int(tok), float(v) / total) for tok, v in ranked]
            if pred_tok is not None:
                pred_conf = dict(cands).get(pred_tok, pred_conf)
        else:
            cands = []

        return pred_tok, pred_conf, prov_table, alt_tok, alt_conf, cands, matches, indices

    def query_draft(self, history: Optional[Sequence[int]] = None) -> TagePrediction:
        """Strictly read-only draft prediction. Never mutates predictor state."""
        ctx = self._history if history is None else history
        pred_tok, pred_conf, prov_table, alt_tok, alt_conf, cands, _m, _i = (
            self._resolve_prediction(ctx)
        )
        return TagePrediction(
            token=pred_tok,
            confidence=float(pred_conf),
            provider_table=int(prov_table),
            alt_token=alt_tok,
            alt_confidence=float(alt_conf),
            candidates=tuple(cands),
        )

    def _age_usefulness(self) -> None:
        """Periodic Seznec usefulness aging across all tagged tables."""
        self._aging_count += 1
        for table in self.tables:
            for entry in table:
                if entry.valid and entry.u > 0:
                    entry.u >>= 1

    def _update_one(self, ctx: Sequence[int], actual_tok: int) -> None:
        actual = int(actual_tok)
        pred_tok, _pc, _pt, alt_tok, _ac, _cands, matches, indices = (
            self._resolve_prediction(ctx)
        )

        self._commit_count += 1
        if pred_tok == actual:
            self._correct_count += 1

        provider_rec = matches[-1] if matches else None
        prov_idx = provider_rec[0] if provider_rec is not None else -1

        if provider_rec is not None:
            _t, _sidx, _tag, entry = provider_rec
            prov_tok = int(entry.pred_tok)
            prov_correct = prov_tok == actual

            # Update usefulness ONLY when provider and altpred disagree (Seznec rule).
            if prov_tok != alt_tok:
                if prov_correct:
                    entry.u = min(_U_MAX, entry.u + 1)
                else:
                    entry.u = max(_U_MIN, entry.u - 1)

            # Update saturating counter ctr in [-4..+3].
            if prov_correct:
                entry.ctr = min(_CTR_MAX, entry.ctr + 1)
            else:
                entry.ctr = max(_CTR_MIN, entry.ctr - 1)
                # Retarget provider slot once saturated negative with zero usefulness.
                if entry.ctr == _CTR_MIN and entry.u == 0:
                    entry.pred_tok = actual
                    entry.ctr = 0

        # Allocate into a longer table with u == 0 on misprediction.
        if pred_tok != actual:
            longer_start = prov_idx + 1
            if longer_start < len(self.HISTORY_LENGTHS):
                free_tables = [
                    t
                    for t in range(longer_start, len(self.HISTORY_LENGTHS))
                    if (not self.tables[t][indices[t][0]].valid)
                    or self.tables[t][indices[t][0]].u == 0
                ]
                if free_tables:
                    # Allocate into shortest available longer table (deterministic Seznec policy).
                    alloc_t = free_tables[0]
                    slot_idx, tag = indices[alloc_t]
                    slot = self.tables[alloc_t][slot_idx]
                    slot.valid = True
                    slot.tag = tag
                    slot.pred_tok = actual
                    slot.ctr = 0
                    slot.u = 0
                    self._allocation_count += 1
                else:
                    # No u == 0 slot available: decrement u in all longer candidates.
                    for t in range(longer_start, len(self.HISTORY_LENGTHS)):
                        slot = self.tables[t][indices[t][0]]
                        slot.u = max(_U_MIN, slot.u - 1)

        # Update base order-1 and unigram tables.
        if ctx:
            prev_tok = int(ctx[-1])
            counter = self.base_counts.get(prev_tok)
            if counter is None:
                counter = Counter()
                self.base_counts[prev_tok] = counter
            counter[actual] += 1
        self.unigram_counts[actual] += 1

        # Periodic usefulness aging.
        if self._commit_count % self.aging_period == 0:
            self._age_usefulness()

    def on_tokens_committed(
        self,
        tokens: Sequence[int],
        *,
        context: Optional[Sequence[int]] = None,
    ) -> int:
        """Advance predictor state exclusively on committed tokens.

        Returns the number of token transitions committed.
        """
        if context is not None:
            work = [int(t) for t in context]
            self._history = work[-self.max_history :]
        else:
            work = list(self._history)

        updated = 0
        for tok in tokens:
            t_int = int(tok)
            if work:
                self._update_one(work, t_int)
                updated += 1
            else:
                # Seed unigram statistics for the very first token.
                self.unigram_counts[t_int] += 1
                self._commit_count += 1
            work.append(t_int)
            if len(work) > self.max_history:
                work = work[-self.max_history :]

        self._history = work[-self.max_history :]
        return updated

    def snapshot_state(self) -> Tuple:
        """Return an immutable snapshot of all mutable predictor state for causality checks."""
        tables_snap = tuple(
            tuple((e.valid, e.tag, e.pred_tok, e.ctr, e.u) for e in tbl)
            for tbl in self.tables
        )
        base_snap = tuple(
            sorted((k, tuple(sorted(v.items()))) for k, v in self.base_counts.items())
        )
        uni_snap = tuple(sorted(self.unigram_counts.items()))
        return (
            tables_snap,
            base_snap,
            uni_snap,
            tuple(self._history),
            self._commit_count,
            self._correct_count,
            self._allocation_count,
            self._aging_count,
        )

    def stats(self) -> Dict[str, float | int]:
        valid_entries = sum(1 for tbl in self.tables for e in tbl if e.valid)
        return {
            "commits": self._commit_count,
            "correct": self._correct_count,
            "accuracy": (
                float(self._correct_count) / float(self._commit_count)
                if self._commit_count
                else 0.0
            ),
            "allocations": self._allocation_count,
            "aging_events": self._aging_count,
            "valid_entries": valid_entries,
        }


@dataclass(frozen=True)
class RasFrame:
    """Single structural scope frame on ``StructuralRas``."""

    kind: str  # "xml_think" | "xml_invoke" | "brace" | "bracket" | "paren" | "fence" | "latex_env"
    open_token: str
    close_token: str
    open_pos: int
    env: str = ""


_OPEN_DELIMS: Dict[str, Tuple[str, str]] = {
    "{": ("brace", "}"),
    "[": ("bracket", "]"),
    "(": ("paren", ")"),
}
_CLOSE_DELIMS: Dict[str, str] = {
    "}": "brace",
    "]": "bracket",
    ")": "paren",
}


@dataclass
class _UndoRecord:
    """Exact inverse operation for a single token pushed to ``StructuralRas``."""

    pushed: bool = False
    popped: Tuple[RasFrame, ...] = ()
    dropped_bottom: Optional[RasFrame] = None


@dataclass
class _SlotRasState:
    stack: List[RasFrame] = field(default_factory=list)
    undo_log: List[_UndoRecord] = field(default_factory=list)
    position: int = 0


class StructuralRas:
    """64-entry per-slot structural Return Address Stack with exact undo-log rollback.

    Tracks nested scopes across 50-500+ token gaps:
    - ``<think>`` / ``</think>``
    - ``<invoke>`` / ``</invoke>`` (also ``<invoke ...>`` attributes)
    - ``{`` / ``}``, ``[`` / ``]``, ``(`` / ``)``
    - Triple-backtick fences (```` ``` ```` / ```` ```lang ````)
    - LaTeX ``\\begin{env}`` / ``\\end{env}``

    ``rollback(n_rewind, slot_id=0)`` restores both pushed AND popped frames
    (including multi-frame unwinds and overflow-dropped bottom frames).
    """

    MAX_DEPTH: int = RAS_MAX_DEPTH

    def __init__(
        self,
        max_depth: int = RAS_MAX_DEPTH,
        id_to_token: Optional[Mapping[int, str]] = None,
        token_to_id: Optional[Mapping[str, int]] = None,
    ) -> None:
        if max_depth <= 0 or max_depth > RAS_MAX_DEPTH:
            raise ValueError(f"max_depth must be in [1, {RAS_MAX_DEPTH}], got {max_depth}")
        self.max_depth = int(max_depth)
        self.id_to_token: Dict[int, str] = dict(id_to_token) if id_to_token is not None else {}
        if token_to_id is not None:
            self.token_to_id: Dict[str, int] = dict(token_to_id)
        else:
            self.token_to_id = {v: int(k) for k, v in self.id_to_token.items()}
        self._slots: Dict[int, _SlotRasState] = {}

    def _get_slot(self, slot_id: int) -> _SlotRasState:
        sid = int(slot_id)
        state = self._slots.get(sid)
        if state is None:
            state = _SlotRasState()
            self._slots[sid] = state
        return state

    def _token_to_str(self, token: int | str) -> Optional[str]:
        if isinstance(token, str):
            return token
        return self.id_to_token.get(int(token))

    def _push_frame(self, st: _SlotRasState, frame: RasFrame) -> _UndoRecord:
        dropped: Optional[RasFrame] = None
        if len(st.stack) >= self.max_depth:
            dropped = st.stack.pop(0)
        st.stack.append(frame)
        return _UndoRecord(pushed=True, popped=(), dropped_bottom=dropped)

    def _unwind_to(
        self,
        st: _SlotRasState,
        predicate: Callable[[RasFrame], bool],
    ) -> Optional[_UndoRecord]:
        for idx in range(len(st.stack) - 1, -1, -1):
            if predicate(st.stack[idx]):
                # Record popped frames in exact bottom-to-top order for faithful restoration.
                popped = tuple(st.stack[idx:])
                del st.stack[idx:]
                return _UndoRecord(pushed=False, popped=popped, dropped_bottom=None)
        return None

    def _apply_str(self, st: _SlotRasState, raw_tok: Optional[str]) -> _UndoRecord:
        pos = st.position
        if raw_tok is None:
            return _UndoRecord()
        tok = raw_tok.strip()
        if not tok:
            return _UndoRecord()

        # XML reasoning & tool-call scopes (hard tags unwind inner unclosed delimiters).
        if tok == "<think>":
            return self._push_frame(st, RasFrame("xml_think", "<think>", "</think>", pos))
        if tok == "</think>":
            rec = self._unwind_to(st, lambda f: f.kind == "xml_think")
            return rec if rec is not None else _UndoRecord()

        if tok == "<invoke>" or _INVOKE_OPEN_RE.match(tok):
            return self._push_frame(st, RasFrame("xml_invoke", tok, "</invoke>", pos))
        if tok == "</invoke>":
            rec = self._unwind_to(st, lambda f: f.kind == "xml_invoke")
            return rec if rec is not None else _UndoRecord()

        # Triple backtick code fences.
        if tok.startswith("```"):
            if tok == "```" and any(f.kind == "fence" for f in st.stack):
                rec = self._unwind_to(st, lambda f: f.kind == "fence")
                return rec if rec is not None else _UndoRecord()
            return self._push_frame(st, RasFrame("fence", tok, "```", pos))

        # LaTeX \begin{env} / \end{env}.
        m_begin = _BEGIN_RE.match(tok)
        if m_begin:
            env = m_begin.group(1)
            return self._push_frame(
                st, RasFrame("latex_env", tok, f"\\end{{{env}}}", pos, env=env)
            )
        m_end = _END_RE.match(tok)
        if m_end:
            env = m_end.group(1)
            rec = self._unwind_to(st, lambda f: f.kind == "latex_env" and f.env == env)
            return rec if rec is not None else _UndoRecord()

        # Bracket delimiters (strictly top-of-stack matching).
        open_spec = _OPEN_DELIMS.get(tok)
        if open_spec is not None:
            kind, close_tok = open_spec
            return self._push_frame(st, RasFrame(kind, tok, close_tok, pos))

        close_kind = _CLOSE_DELIMS.get(tok)
        if close_kind is not None:
            if st.stack and st.stack[-1].kind == close_kind:
                frame = st.stack.pop()
                return _UndoRecord(pushed=False, popped=(frame,), dropped_bottom=None)
            return _UndoRecord()

        return _UndoRecord()

    def push_token(self, token: int | str, slot_id: int = 0) -> None:
        """Advance slot ``slot_id`` by one token and append its exact undo record."""
        st = self._get_slot(slot_id)
        rec = self._apply_str(st, self._token_to_str(token))
        st.undo_log.append(rec)
        st.position += 1

    def push_tokens(self, tokens: Sequence[int | str], slot_id: int = 0) -> None:
        """Advance slot ``slot_id`` sequentially over ``tokens``."""
        for tok in tokens:
            self.push_token(tok, slot_id=slot_id)

    def rollback(self, n_rewind: int, slot_id: int = 0) -> int:
        """Undo exactly the last ``n_rewind`` token steps on ``slot_id``.

        Restores pushed frames (by popping), popped frames (by re-pushing in
        original order), and overflow-dropped bottom frames.
        """
        n = int(n_rewind)
        if n < 0:
            raise ValueError(f"n_rewind must be >= 0, got {n}")
        st = self._get_slot(slot_id)
        if n > len(st.undo_log):
            raise ValueError(
                f"Cannot rewind {n} steps on slot {slot_id}: only {len(st.undo_log)} recorded"
            )
        for _ in range(n):
            rec = st.undo_log.pop()
            if rec.pushed:
                if not st.stack:
                    raise RuntimeError("RAS undo invariant violated: missing pushed frame")
                st.stack.pop()
            if rec.dropped_bottom is not None:
                st.stack.insert(0, rec.dropped_bottom)
            if rec.popped:
                st.stack.extend(rec.popped)
            st.position -= 1
        return st.position

    def peek_expected_close(self, slot_id: int = 0) -> Optional[str]:
        """Return the expected closing token string for the innermost open scope."""
        st = self._slots.get(int(slot_id))
        if not st or not st.stack:
            return None
        return st.stack[-1].close_token

    def peek_expected_close_id(self, slot_id: int = 0) -> Optional[int]:
        """Return the expected closing token ID if known in ``token_to_id``."""
        close_tok = self.peek_expected_close(slot_id=slot_id)
        if close_tok is None:
            return None
        return self.token_to_id.get(close_tok)

    def stack_of(self, slot_id: int = 0) -> Tuple[RasFrame, ...]:
        """Return an immutable copy of ``slot_id``'s current stack (bottom to top)."""
        st = self._slots.get(int(slot_id))
        if not st:
            return ()
        return tuple(st.stack)

    def reset_slot(self, slot_id: int = 0) -> None:
        """Reset only ``slot_id`` leaving all other slots intact."""
        self._slots.pop(int(slot_id), None)

    def clone_stack(self, slot_id: int = 0) -> List[RasFrame]:
        """Return a detached mutable copy of ``slot_id``'s stack for speculative drafting."""
        st = self._slots.get(int(slot_id))
        return list(st.stack) if st else []

    def simulate_token_on_stack(self, stack: List[RasFrame], token: int | str, pos: int) -> List[RasFrame]:
        """Pure functional helper: advance a cloned stack by one token without mutating self."""
        tmp = _SlotRasState(stack=list(stack), position=pos)
        self._apply_str(tmp, self._token_to_str(token))
        return tmp.stack


class TageRasDrafter:
    """Fused ``GeometricTagePredictor`` + ``StructuralRas`` speculative tree drafter.

    Produces a valid connected, topologically ordered ``DraftTree`` via
    :func:`xeno_py.dflash_tree.build_dynamic_tree`. ``draft`` is strictly read-only.
    """

    def __init__(
        self,
        tage: Optional[GeometricTagePredictor] = None,
        ras: Optional[StructuralRas] = None,
        *,
        slot_id: int = 0,
        ras_boost: float = 0.35,
        max_branches: int = 3,
        max_depth: int = 6,
    ) -> None:
        if not (0.0 <= ras_boost <= 1.0):
            raise ValueError(f"ras_boost must be in [0, 1], got {ras_boost}")
        if max_branches <= 0 or max_depth <= 0:
            raise ValueError("max_branches and max_depth must be positive")
        self.tage = tage if tage is not None else GeometricTagePredictor()
        self.ras = ras if ras is not None else StructuralRas()
        self.slot_id = int(slot_id)
        self.ras_boost = float(ras_boost)
        self.max_branches = int(max_branches)
        self.max_depth = int(max_depth)

    def _fuse_candidates(
        self,
        ctx: Sequence[int],
        stack: List[RasFrame],
    ) -> List[Tuple[int, float]]:
        pred = self.tage.query_draft(ctx)
        scores: Dict[int, float] = {int(tok): float(p) for tok, p in pred.candidates}

        close_id: Optional[int] = None
        if stack:
            close_tok = stack[-1].close_token
            close_id = self.ras.token_to_id.get(close_tok)

        if close_id is not None and self.ras_boost > 0.0:
            w = self.ras_boost
            if scores:
                for tok in list(scores.keys()):
                    scores[tok] *= (1.0 - w)
                scores[close_id] = scores.get(close_id, 0.0) + w
            else:
                scores[close_id] = w

        if not scores:
            return []

        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[: self.max_branches]
        total = float(sum(p for _, p in ranked))
        if total > 1.0:
            ranked = [(tok, p / total) for tok, p in ranked]
        return [(int(tok), max(0.0, min(1.0, float(p)))) for tok, p in ranked]

    def draft(
        self,
        context_tokens: Sequence[int],
        k: int = 16,
        *,
        slot_id: Optional[int] = None,
    ) -> DraftTree:
        """Draft a connected ``DraftTree`` without mutating ``tage`` or ``ras``."""
        k_int = int(k)
        if k_int <= 0:
            raise ValueError(f"k must be positive, got {k_int}")
        ctx = [int(t) for t in context_tokens]
        if not ctx:
            raise ValueError("context_tokens must be non-empty")

        sid = self.slot_id if slot_id is None else int(slot_id)
        root_stack = self.ras.clone_stack(slot_id=sid)
        root_pos = len(ctx)

        cand_ids: List[int] = [ctx[-1]]
        cand_probs: List[float] = [1.0]
        parent_indices: List[int] = [-1]

        # Frontier entries: (node_idx, depth, suffix_ctx, node_stack, path_prob)
        max_ctx_len = self.tage.max_history
        frontier: List[Tuple[int, int, List[int], List[RasFrame], float]] = [
            (0, 0, ctx[-max_ctx_len:], root_stack, 1.0)
        ]

        # Expand breadth-first up to a bounded candidate pool, then let build_dynamic_tree
        # select the exact monotone top-K connected tree.
        pool_limit = max(k_int * self.max_branches, k_int)
        f_head = 0
        while f_head < len(frontier) and len(cand_ids) < pool_limit:
            parent_idx, depth, suffix, stack, path_p = frontier[f_head]
            f_head += 1
            if depth >= self.max_depth:
                continue
            children = self._fuse_candidates(suffix, stack)
            for tok, prob in children:
                node_idx = len(cand_ids)
                cand_ids.append(tok)
                cand_probs.append(prob)
                parent_indices.append(parent_idx)
                next_suffix = (suffix + [tok])[-max_ctx_len:]
                next_stack = self.ras.simulate_token_on_stack(stack, tok, root_pos + depth)
                frontier.append((node_idx, depth + 1, next_suffix, next_stack, path_p * prob))
                if len(cand_ids) >= pool_limit:
                    break

        return build_dynamic_tree(
            cand_ids=np.asarray(cand_ids, dtype=np.int64),
            cand_probs=np.asarray(cand_probs, dtype=np.float64),
            k=k_int,
            parent_indices=np.asarray(parent_indices, dtype=np.int64),
        )

    def on_tokens_committed(
        self,
        tokens: Sequence[int],
        *,
        slot_id: Optional[int] = None,
        context: Optional[Sequence[int]] = None,
    ) -> None:
        """Commit accepted tokens to both TAGE and the slot's Structural RAS."""
        sid = self.slot_id if slot_id is None else int(slot_id)
        self.tage.on_tokens_committed(tokens, context=context)
        self.ras.push_tokens(tokens, slot_id=sid)

    def rollback(self, n_rewind: int, *, slot_id: Optional[int] = None) -> int:
        """Rewind the slot's Structural RAS by ``n_rewind`` tokens."""
        sid = self.slot_id if slot_id is None else int(slot_id)
        return self.ras.rollback(n_rewind, slot_id=sid)
