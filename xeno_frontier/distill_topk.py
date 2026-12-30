"""Offline top-K teacher logits distillation cache & loss for XENO-M1 (MIT).

Allows a compact student (0.35B-0.8B) trained on a single T4 GPU to distill
from a large teacher (8B/32B/35B-A3B) whose logits were captured offline once
and stored as compact ``(int32 indices, float16 logits)`` top-K tensors.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def extract_teacher_topk(
    teacher_logits: torch.Tensor | np.ndarray,
    k: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(topk_indices int32, topk_logits float16)`` along the last axis."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    t = (
        teacher_logits.detach().cpu().float()
        if isinstance(teacher_logits, torch.Tensor)
        else torch.as_tensor(teacher_logits, dtype=torch.float32)
    )
    if t.ndim < 1:
        raise ValueError(f"teacher_logits must have ndim >= 1, got {tuple(t.shape)}")
    k_eff = min(int(k), int(t.shape[-1]))
    vals, idxs = torch.topk(t, k=k_eff, dim=-1, largest=True, sorted=True)
    return (
        idxs.to(torch.int32).numpy().copy(),
        vals.to(torch.float16).numpy().copy(),
    )


class TeacherTopKCache:
    """Compact NPZ container storing offline top-K teacher logits + SHA-256 digest."""

    def __init__(
        self,
        input_ids: np.ndarray,
        topk_indices: np.ndarray,
        topk_logits: np.ndarray,
        *,
        teacher_model_id: str = "unknown",
        sha256_digest: str | None = None,
    ) -> None:
        ids = np.ascontiguousarray(input_ids, dtype=np.int32)
        idxs = np.ascontiguousarray(topk_indices, dtype=np.int32)
        vals = np.ascontiguousarray(topk_logits, dtype=np.float16)
        if ids.ndim != 2:
            raise ValueError(f"input_ids must be 2-D [N, T], got {ids.shape}")
        if idxs.ndim != 3 or vals.shape != idxs.shape:
            raise ValueError(
                f"topk_indices {idxs.shape} and topk_logits {vals.shape} must be matching 3-D [N, T, K]"
            )
        if ids.shape != idxs.shape[:2]:
            raise ValueError(f"input_ids {ids.shape} != topk prefix {idxs.shape[:2]}")
        self.input_ids = ids
        self.topk_indices = idxs
        self.topk_logits = vals
        self.k = int(idxs.shape[-1])
        self.teacher_model_id = str(teacher_model_id)
        self.sha256_digest = sha256_digest or self._compute_digest()

    def _compute_digest(self) -> str:
        h = hashlib.sha256()
        h.update(self.input_ids.tobytes())
        h.update(self.topk_indices.tobytes())
        h.update(self.topk_logits.tobytes())
        return h.hexdigest()

    def nbytes(self) -> int:
        return int(self.input_ids.nbytes + self.topk_indices.nbytes + self.topk_logits.nbytes)

    def save(self, path: str | Path) -> dict[str, Any]:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        digest = self._compute_digest()
        self.sha256_digest = digest
        np.savez_compressed(
            str(out),
            input_ids=self.input_ids,
            topk_indices=self.topk_indices,
            topk_logits=self.topk_logits,
            teacher_model_id=np.asarray([self.teacher_model_id], dtype=str),
            sha256_digest=np.asarray([digest], dtype=str),
        )
        disk_bytes = out.stat().st_size
        return {
            "path": str(out),
            "shape": list(self.topk_indices.shape),
            "k": self.k,
            "raw_nbytes": self.nbytes(),
            "disk_bytes": int(disk_bytes),
            "compression_ratio": round(disk_bytes / float(self.nbytes()), 6)
            if self.nbytes()
            else 1.0,
            "sha256": digest,
        }

    @classmethod
    def load(cls, path: str | Path, *, verify_digest: bool = True) -> "TeacherTopKCache":
        data = np.load(str(path), allow_pickle=False)
        teacher_id = str(data["teacher_model_id"][0]) if "teacher_model_id" in data else "unknown"
        declared = str(data["sha256_digest"][0]) if "sha256_digest" in data else None
        inst = cls(
            data["input_ids"],
            data["topk_indices"],
            data["topk_logits"],
            teacher_model_id=teacher_id,
            sha256_digest=declared,
        )
        if verify_digest:
            if declared is None:
                raise ValueError("TeacherTopKCache missing sha256_digest")
            actual = inst._compute_digest()
            if actual != declared:
                raise ValueError(f"TeacherTopKCache SHA-256 mismatch: {actual} != {declared}")
        return inst


class TopKDistillationLoss(nn.Module):
    """Blended temperature-scaled top-K KL distillation + hard-label CE loss."""

    def __init__(
        self,
        temperature: float = 2.0,
        alpha_kd: float = 0.5,
        ignore_index: int = -100,
    ) -> None:
        super().__init__()
        if temperature <= 0.0:
            raise ValueError("temperature must be > 0")
        if not 0.0 <= alpha_kd <= 1.0:
            raise ValueError("alpha_kd must be in [0, 1]")
        self.temperature = float(temperature)
        self.alpha_kd = float(alpha_kd)
        self.ignore_index = int(ignore_index)

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_topk_indices: torch.Tensor,
        teacher_topk_logits: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute blended KL + CE over ``[..., V]`` student logits."""
        if student_logits.ndim != 3:
            raise ValueError(f"Expected student_logits [B, T, V], got {tuple(student_logits.shape)}")
        t_idx = teacher_topk_indices.to(device=student_logits.device, dtype=torch.long)
        t_val = teacher_topk_logits.to(device=student_logits.device, dtype=torch.float32)
        s_f32 = student_logits.float()

        s_topk = torch.gather(s_f32, dim=-1, index=t_idx)
        inv_t = 1.0 / self.temperature
        p_teacher = F.softmax(t_val * inv_t, dim=-1)
        log_p_student = F.log_softmax(s_topk * inv_t, dim=-1)
        kl_tok = F.kl_div(log_p_student, p_teacher, reduction="none").sum(dim=-1) * (
            self.temperature * self.temperature
        )

        if labels is not None:
            lbl = labels.to(device=student_logits.device, dtype=torch.long)
            valid = lbl != self.ignore_index
            if torch.any(valid):
                kd_loss = kl_tok[valid].mean()
                ce_loss = F.cross_entropy(
                    s_f32.reshape(-1, s_f32.size(-1)),
                    lbl.reshape(-1),
                    ignore_index=self.ignore_index,
                )
            else:
                kd_loss = kl_tok.mean()
                ce_loss = student_logits.new_zeros(())
            return self.alpha_kd * kd_loss + (1.0 - self.alpha_kd) * ce_loss

        return kl_tok.mean()
