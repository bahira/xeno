"""Grounded live self-improvement loop (MIT).

Combines:
- ``OmegaConfidenceRouter``: exact integer top-1 margin escalation via ``omega_decode``
  (mirrors ``frankenspear`` instant-vs-slow routing).
- ``EpisodicChunkPatch``: ``xpv4-policy-brain``-style instant 1-chunk live patch
  memory (0 weight updates; strict cosine guard prevents hijacking unrelated prompts).
- External grounding verification (anti-Mirror-Loop, arXiv:2510.21861): ungrounded or
  wrong teacher outputs are rejected and NEVER enter memory or replay buffers.
- Zero-overlap hygienic replay export for consolidated LoRA / Top-K distillation.
- ``mcnemar_acceptance_gate``: exact two-sided McNemar binomial test (``brainlab``-style)
  with ``ACCEPT`` / ``REJECT`` / ``ABSTAIN_UNDERPOWERED`` decisions.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .dataset import check_zero_overlap
from .eval_suite import grade_response
from .omega_decode import certify_logits_topk


def _unit_vec(v: np.ndarray | Sequence[float]) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64).ravel()
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        raise ValueError("key vector has near-zero norm")
    return arr / norm


class OmegaConfidenceRouter:
    """Routes queries to ``local`` or ``escalate`` using exact omega top-1 margin."""

    def __init__(
        self,
        margin_threshold: float = 0.5,
        conf_threshold: float = 0.65,
        scale_bits: int = 12,
    ) -> None:
        self.margin_threshold = float(margin_threshold)
        self.conf_threshold = float(conf_threshold)
        self.scale_bits = int(scale_bits)

    def route(self, logits: np.ndarray) -> dict[str, Any]:
        arr = np.asarray(logits, dtype=np.float64).ravel()
        cert = certify_logits_topk(arr, k=1, scale_bits=self.scale_bits, slack_bits=0)
        shifted = arr - float(np.max(arr))
        probs = np.exp(np.clip(shifted, -80.0, 0.0))
        top1_prob = float(np.max(probs) / (np.sum(probs) + 1e-12))
        margin = float(cert["margin_float"])
        escalate = (margin < self.margin_threshold) or (top1_prob < self.conf_threshold)
        return {
            "decision": "escalate" if escalate else "local",
            "top1_margin": round(margin, 6),
            "top1_prob": round(top1_prob, 6),
            "omega_verified": bool(cert["verified"]),
            "omega_evals": int(cert["evals_used"]),
        }


class EpisodicChunkPatch:
    """Instant 1-chunk live associative patch memory (xpv4-policy-brain pattern)."""

    def __init__(self, dim: int, sim_threshold: float = 0.88) -> None:
        if dim < 1:
            raise ValueError("dim must be >= 1")
        if not -1.0 <= sim_threshold <= 1.0:
            raise ValueError("sim_threshold must be in [-1, 1]")
        self.dim = int(dim)
        self.sim_threshold = float(sim_threshold)
        self._keys: list[np.ndarray] = []
        self._entries: list[dict[str, Any]] = []

    def __len__(self) -> int:
        return len(self._entries)

    def patch(
        self,
        key_vec: np.ndarray | Sequence[float],
        prompt: str,
        verified_answer: str,
        meta: Mapping[str, Any] | None = None,
    ) -> int:
        u = _unit_vec(key_vec)
        if u.shape[0] != self.dim:
            raise ValueError(f"Expected dim {self.dim}, got {u.shape[0]}")
        self._keys.append(u)
        self._entries.append(
            {
                "prompt": str(prompt),
                "verified_answer": str(verified_answer),
                "meta": dict(meta) if meta else {},
            }
        )
        return len(self._entries) - 1

    def query(self, key_vec: np.ndarray | Sequence[float]) -> dict[str, Any] | None:
        if not self._keys:
            return None
        u = _unit_vec(key_vec)
        if u.shape[0] != self.dim:
            raise ValueError(f"Expected dim {self.dim}, got {u.shape[0]}")
        mat = np.stack(self._keys, axis=0)
        sims = mat @ u
        best_i = int(np.argmax(sims))
        best_sim = float(sims[best_i])
        if best_sim < self.sim_threshold:
            return None
        entry = self._entries[best_i]
        return {
            "index": best_i,
            "similarity": round(best_sim, 6),
            "prompt": entry["prompt"],
            "verified_answer": entry["verified_answer"],
            "meta": entry["meta"],
        }


def _binom_cdf_le(k: int, n: int) -> float:
    """Exact P[Bin(n, 0.5) <= k] using log-space-safe integer math for moderate n."""
    total = 0
    for i in range(0, k + 1):
        total += math.comb(n, i)
    return float(total) / float(1 << n)


def mcnemar_acceptance_gate(
    before_passed: Sequence[bool],
    after_passed: Sequence[bool],
    *,
    alpha: float = 0.05,
    min_discordant: int = 6,
) -> dict[str, Any]:
    """Exact two-sided McNemar binomial acceptance gate (brainlab pattern)."""
    if len(before_passed) != len(after_passed):
        raise ValueError("before_passed and after_passed must have equal length")
    b01 = 0  # fixed: False -> True
    b10 = 0  # regressed: True -> False
    for b, a in zip(before_passed, after_passed):
        if (not b) and a:
            b01 += 1
        elif b and (not a):
            b10 += 1
    n_disc = b01 + b10
    net_gain = b01 - b10

    if n_disc < min_discordant:
        return {
            "decision": "ABSTAIN_UNDERPOWERED",
            "n_items": len(before_passed),
            "b01_fixed": b01,
            "b10_regressed": b10,
            "n_discordant": n_disc,
            "net_gain": net_gain,
            "p_value": 1.0,
            "alpha": float(alpha),
        }

    tail = _binom_cdf_le(min(b01, b10), n_disc)
    p_val = min(1.0, 2.0 * tail)
    if p_val < alpha and b01 > b10:
        decision = "ACCEPT"
    elif p_val < alpha and b10 > b01:
        decision = "REJECT"
    else:
        decision = "ABSTAIN_UNDERPOWERED" if abs(net_gain) <= 1 else "REJECT"

    return {
        "decision": decision,
        "n_items": len(before_passed),
        "b01_fixed": b01,
        "b10_regressed": b10,
        "n_discordant": n_disc,
        "net_gain": net_gain,
        "p_value": round(p_val, 8),
        "alpha": float(alpha),
    }


class GroundedSelfImproveLoop:
    """Live escalation + instant 1-chunk episodic patch + grounded replay buffer."""

    def __init__(
        self,
        router: OmegaConfidenceRouter,
        memory: EpisodicChunkPatch,
        frozen_eval_records: Sequence[Mapping[str, Any]] | None = None,
    ) -> None:
        self.router = router
        self.memory = memory
        self.frozen_eval_records = list(frozen_eval_records) if frozen_eval_records else []
        self.replay_buffer: list[dict[str, Any]] = []
        self.stats = {
            "queries": 0,
            "memory_hits": 0,
            "local_accepted": 0,
            "escalations": 0,
            "patches_applied": 0,
            "mirror_loop_rejected": 0,
            "eval_leak_blocked": 0,
        }

    def step(
        self,
        *,
        record_id: str,
        prompt: str,
        key_vec: np.ndarray,
        student_answer: str,
        student_logits: np.ndarray,
        teacher_fn: Callable[[], str],
        eval_spec: Mapping[str, Any],
        domain: str = "general",
        system_prompt: str = "You are a concise, accurate assistant.",
        allow_replay_on_frozen_eval: bool = False,
    ) -> dict[str, Any]:
        self.stats["queries"] += 1

        # 1. Instant 1-chunk episodic patch memory (0 weight updates).
        hit = self.memory.query(key_vec)
        if hit is not None:
            ok = grade_response(hit["verified_answer"], eval_spec)
            self.stats["memory_hits"] += 1
            return {
                "source": "episodic_patch",
                "answer": hit["verified_answer"],
                "passed": bool(ok),
                "memory_similarity": hit["similarity"],
                "escalated": False,
                "patched": False,
            }

        # 2. Student confidence check via omega exact top-1 margin + external verifier.
        route = self.router.route(student_logits)
        student_ok = grade_response(student_answer, eval_spec)
        if route["decision"] == "local" and student_ok:
            self.stats["local_accepted"] += 1
            return {
                "source": "local_student",
                "answer": student_answer,
                "passed": True,
                "route": route,
                "escalated": False,
                "patched": False,
            }

        # 3. Escalate to teacher & enforce external grounding (anti-Mirror-Loop).
        self.stats["escalations"] += 1
        teacher_answer = str(teacher_fn())
        teacher_ok = grade_response(teacher_answer, eval_spec)
        if not teacher_ok:
            self.stats["mirror_loop_rejected"] += 1
            return {
                "source": "teacher_rejected_ungrounded",
                "answer": student_answer,
                "passed": bool(student_ok),
                "route": route,
                "escalated": True,
                "patched": False,
            }

        # 4. Grounded success: patch memory immediately for next similar query.
        self.memory.patch(key_vec, prompt, teacher_answer, meta={"id": record_id, "domain": domain})
        self.stats["patches_applied"] += 1

        # 5. Append to hygienic replay buffer (block frozen-eval overlap!).
        cand_record = {
            "id": str(record_id),
            "domain": str(domain),
            "license": "MIT",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": str(prompt)},
                {"role": "assistant", "content": teacher_answer},
            ],
            "eval": dict(eval_spec),
        }
        replayed = False
        if self.frozen_eval_records and not allow_replay_on_frozen_eval:
            try:
                check_zero_overlap([cand_record], self.frozen_eval_records)
                self.replay_buffer.append(cand_record)
                replayed = True
            except ValueError:
                self.stats["eval_leak_blocked"] += 1
        else:
            self.replay_buffer.append(cand_record)
            replayed = True

        return {
            "source": "teacher_verified_patched",
            "answer": teacher_answer,
            "passed": True,
            "route": route,
            "escalated": True,
            "patched": True,
            "replayed": replayed,
        }

    def export_replay_jsonl(self, out_path: str | Path) -> dict[str, Any]:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(r, ensure_ascii=False) for r in self.replay_buffer]
        p.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        return {"path": str(p), "records": len(lines)}
