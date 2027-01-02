"""Real teacher/student knowledge distillation pipeline for XENO-FRONTIER v0.3.

No fabricated logits or synthetic benchmarks: teacher logits are computed live
from the loaded teacher model under ``torch.no_grad()``, with strict tokenizer
compatibility checks and logit shape/finiteness alignment validation.
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from .dataset import (
    PadSFTCollator,
    check_zero_overlap,
    load_sft_records,
    split_records,
    tokenize_sft_record,
)
from .eval_suite import compare_before_after, run_full_evaluation
from .hardware import collect_software_versions, detect_hardware, select_precision
from .receipts import build_v03_experiment_receipt
from .train_lora import _archive_lora_v7, _count_params, _git_head_short, collect_export_hashes

DEFAULT_PROBE_TEXTS = (
    "Explain why lossless compression preserves exact bits.",
    "def add(a: int, b: int) -> int:\n    return a + b",
    "What is 17 * 13?",
)


class DistillationCompatibilityError(ValueError):
    """Raised when teacher and student tokenizers or logit tensors are incompatible."""


def validate_tokenizer_compatibility(
    teacher_tok: Any,
    student_tok: Any,
    *,
    probe_texts: Sequence[str] = DEFAULT_PROBE_TEXTS,
) -> dict[str, Any]:
    """Validate that teacher and student share identical vocabulary & tokenization behavior."""
    t_vocab = int(getattr(teacher_tok, "vocab_size", 0) or len(teacher_tok))
    s_vocab = int(getattr(student_tok, "vocab_size", 0) or len(student_tok))
    t_len = int(len(teacher_tok))
    s_len = int(len(student_tok))
    if t_vocab != s_vocab or t_len != s_len:
        raise DistillationCompatibilityError(
            f"tokenizer vocabulary mismatch: teacher(vocab_size={t_vocab}, len={t_len}) "
            f"vs student(vocab_size={s_vocab}, len={s_len})"
        )

    for attr in ("eos_token_id", "bos_token_id"):
        tv = getattr(teacher_tok, attr, None)
        sv = getattr(student_tok, attr, None)
        if tv != sv:
            raise DistillationCompatibilityError(
                f"tokenizer special token mismatch for {attr}: teacher={tv!r} vs student={sv!r}"
            )

    probe_checked = 0
    for text in probe_texts:
        t_ids = teacher_tok(text, add_special_tokens=False)["input_ids"]
        s_ids = student_tok(text, add_special_tokens=False)["input_ids"]
        if list(t_ids) != list(s_ids):
            raise DistillationCompatibilityError(
                f"tokenizer encoding mismatch on probe {text[:40]!r}: "
                f"teacher={list(t_ids)[:12]} vs student={list(s_ids)[:12]}"
            )
        probe_checked += 1

    return {
        "compatible": True,
        "vocab_size": t_vocab,
        "tokenizer_length": t_len,
        "probes_verified": probe_checked,
    }


def validate_logit_alignment(
    student_logits: Any,
    teacher_logits: Any,
    labels: Any,
) -> dict[str, Any]:
    """Validate matching [B, T, V] logit shapes, finiteness, and valid assistant label count."""
    import torch

    if student_logits.ndim != 3 or teacher_logits.ndim != 3:
        raise DistillationCompatibilityError(
            f"expected 3D [B, T, V] logits, got student={tuple(student_logits.shape)} "
            f"and teacher={tuple(teacher_logits.shape)}"
        )
    if tuple(student_logits.shape) != tuple(teacher_logits.shape):
        raise DistillationCompatibilityError(
            f"logit shape mismatch: student={tuple(student_logits.shape)} "
            f"vs teacher={tuple(teacher_logits.shape)}"
        )
    if labels.ndim != 2 or tuple(labels.shape) != tuple(student_logits.shape[:2]):
        raise DistillationCompatibilityError(
            f"label shape mismatch: labels={tuple(labels.shape)} "
            f"vs logits_bt={tuple(student_logits.shape[:2])}"
        )
    if not torch.isfinite(student_logits).all():
        raise DistillationCompatibilityError("student logits contain NaN or Inf values")
    if not torch.isfinite(teacher_logits).all():
        raise DistillationCompatibilityError("teacher logits contain NaN or Inf values")

    shift_labels = labels[:, 1:]
    valid_tokens = int((shift_labels != -100).sum().item())
    if valid_tokens < 1:
        raise DistillationCompatibilityError("batch contains zero valid non-(-100) shifted label tokens")

    return {
        "aligned": True,
        "batch_size": int(student_logits.shape[0]),
        "seq_len": int(student_logits.shape[1]),
        "vocab_size": int(student_logits.shape[2]),
        "valid_tokens": valid_tokens,
    }


def compute_distillation_loss(
    student_logits: Any,
    teacher_logits: Any,
    labels: Any,
    *,
    temperature: float = 2.0,
    alpha_kd: float = 0.5,
    alpha_ce: float = 0.5,
) -> tuple[Any, dict[str, float]]:
    """Compute alpha_kd * T^2 * KL(p_teacher || p_student) + alpha_ce * CE over valid tokens."""
    import torch.nn.functional as F

    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    if alpha_kd < 0 or alpha_ce < 0 or (alpha_kd + alpha_ce) <= 0:
        raise ValueError("alpha_kd and alpha_ce must be >= 0 with positive sum")

    align = validate_logit_alignment(student_logits, teacher_logits, labels)

    shift_s = student_logits[:, :-1, :].float()
    shift_t = teacher_logits[:, :-1, :].float()
    shift_l = labels[:, 1:]
    mask = shift_l != -100

    valid_s = shift_s[mask]
    valid_t = shift_t[mask]
    valid_l = shift_l[mask]

    ce_loss = F.cross_entropy(valid_s, valid_l)
    log_p_s = F.log_softmax(valid_s / temperature, dim=-1)
    p_t = F.softmax(valid_t / temperature, dim=-1)
    kl_loss = F.kl_div(log_p_s, p_t, reduction="batchmean") * (temperature * temperature)
    total = alpha_kd * kl_loss + alpha_ce * ce_loss

    return total, {
        "total_loss": float(total.detach().item()),
        "kl_loss": float(kl_loss.detach().item()),
        "ce_loss": float(ce_loss.detach().item()),
        "valid_tokens": align["valid_tokens"],
    }


def _compact_eval(full: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if full is None:
        return None
    drop = {"task_details", "hardware", "software_versions"}
    return {k: v for k, v in full.items() if k not in drop}


def _load_causal_lm(model_id: str, revision: str | None, dtype_val: Any, device: Any) -> Any:
    from transformers import AutoModelForCausalLM

    kwargs: dict[str, Any] = {"revision": revision, "trust_remote_code": False}
    params = inspect.signature(AutoModelForCausalLM.from_pretrained).parameters
    if "dtype" in params:
        kwargs["dtype"] = dtype_val
    else:
        kwargs["torch_dtype"] = dtype_val
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    return model.to(device)


def run_distillation(
    *,
    teacher_model_id: str,
    student_model_id: str,
    dataset_path: str | Path,
    eval_dataset_path: str | Path | None = None,
    output_dir: str | Path = "runs/xeno-frontier-distill",
    teacher_revision: str | None = None,
    student_revision: str | None = None,
    teacher_adapter_dir: str | Path | None = None,
    use_lora_student: bool = True,
    lora_rank: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    lora_target_modules: Sequence[str] = ("q_proj", "k_proj", "v_proj", "o_proj"),
    temperature: float = 2.0,
    alpha_kd: float = 0.5,
    alpha_ce: float = 0.5,
    learning_rate: float = 2e-4,
    max_steps: int = 8,
    micro_batch_size: int = 1,
    gradient_accumulation_steps: int = 2,
    sequence_length: int = 256,
    val_ratio: float = 0.15,
    seed: int = 42,
    precision: str = "auto",
    signing_key_env: str | None = None,
    skip_eval: bool = False,
    skip_v7_archive: bool = False,
    max_new_tokens: int = 48,
    perf_max_new_tokens: int = 16,
    teacher_bundle: tuple[Any, Any] | None = None,
    student_bundle: tuple[Any, Any] | None = None,
) -> dict[str, Any]:
    """Run real teacher/student knowledge distillation and emit a verified v2 Ed25519 receipt."""
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoTokenizer

    t0 = time.monotonic()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    hw_info = detect_hardware()
    sw_info = collect_software_versions()
    cuda_info = hw_info["cuda"]
    has_cuda = bool(cuda_info["cuda_available"])
    prec_info = select_precision(
        precision,
        bf16_flag=True,
        fp16_flag=False,
        has_cuda=has_cuda,
        bf16_supported=bool(cuda_info["bf16_supported"]),
        fp16_supported=bool(cuda_info["fp16_supported"]),
    )
    dtype_val = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[prec_info["torch_dtype_name"]]
    device = torch.device("cuda" if has_cuda else "cpu")

    use_fp16_amp = bool(has_cuda and prec_info["fp16"])
    student_load_dtype = torch.float32 if use_fp16_amp else dtype_val

    if teacher_bundle is not None:
        teacher, teacher_tok = teacher_bundle
        teacher = teacher.to(device)
    else:
        teacher_tok = AutoTokenizer.from_pretrained(
            teacher_model_id, revision=teacher_revision, trust_remote_code=False
        )
        teacher = _load_causal_lm(teacher_model_id, teacher_revision, dtype_val, device)
        if teacher_adapter_dir:
            teacher = PeftModel.from_pretrained(teacher, str(teacher_adapter_dir)).to(device)

    if student_bundle is not None:
        student, student_tok = student_bundle
        student = student.to(device)
    else:
        student_tok = AutoTokenizer.from_pretrained(
            student_model_id, revision=student_revision, trust_remote_code=False
        )
        student = _load_causal_lm(student_model_id, student_revision, student_load_dtype, device)

    if teacher_tok.pad_token is None:
        teacher_tok.pad_token = teacher_tok.eos_token
    if student_tok.pad_token is None:
        student_tok.pad_token = student_tok.eos_token

    tok_compat = validate_tokenizer_compatibility(teacher_tok, student_tok)

    all_records, train_report = load_sft_records(dataset_path, deduplicate=True)
    train_records, val_records = split_records(all_records, val_ratio=val_ratio, seed=seed)
    if eval_dataset_path:
        eval_records, eval_report = load_sft_records(eval_dataset_path, deduplicate=True)
        check_zero_overlap(all_records, eval_records)
    else:
        eval_records = val_records
        eval_report = None

    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    distill_cfg = {
        "teacher_model_id": teacher_model_id,
        "teacher_revision": teacher_revision,
        "teacher_adapter_dir": str(teacher_adapter_dir) if teacher_adapter_dir else None,
        "student_model_id": student_model_id,
        "student_revision": student_revision,
        "temperature": temperature,
        "alpha_kd": alpha_kd,
        "alpha_ce": alpha_ce,
        "learning_rate": learning_rate,
        "max_steps": max_steps,
        "micro_batch_size": micro_batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "sequence_length": sequence_length,
        "use_lora_student": use_lora_student,
        "lora_rank": lora_rank,
        "lora_alpha": lora_alpha,
        "precision": prec_info,
    }

    teacher_eval_full = None
    student_before_full = None
    if not skip_eval and eval_records:
        teacher_eval_full = run_full_evaluation(
            teacher,
            teacher_tok,
            eval_records,
            model_id=teacher_model_id,
            revision=teacher_revision,
            eval_dataset_sha256=eval_report.sha256 if eval_report else train_report.sha256,
            train_records=all_records if eval_report else train_records,
            config_summary={"role": "teacher", **distill_cfg},
            seed=seed,
            max_length=sequence_length,
            max_new_tokens=max_new_tokens,
            perf_max_new_tokens=perf_max_new_tokens,
            device=device,
        )
        student_before_full = run_full_evaluation(
            student,
            student_tok,
            eval_records,
            model_id=student_model_id,
            revision=student_revision,
            eval_dataset_sha256=eval_report.sha256 if eval_report else train_report.sha256,
            train_records=all_records if eval_report else train_records,
            config_summary={"role": "student_baseline", **distill_cfg},
            seed=seed,
            max_length=sequence_length,
            max_new_tokens=max_new_tokens,
            perf_max_new_tokens=perf_max_new_tokens,
            device=device,
        )

    if use_lora_student and not isinstance(student, PeftModel):
        module_names = {name.rsplit(".", 1)[-1] for name, _ in student.named_modules()}
        missing = sorted(set(lora_target_modules) - module_names)
        if missing:
            raise ValueError(f"student LoRA targets absent: {missing}")
        student = get_peft_model(
            student,
            LoraConfig(
                r=lora_rank,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=list(lora_target_modules),
                task_type="CAUSAL_LM",
            ),
        )

    param_counts = _count_params(student)
    encoded_rows = [
        tokenize_sft_record(r, student_tok, max_length=sequence_length, assistant_only_loss=True)
        for r in train_records
    ]
    collator = PadSFTCollator(pad_token_id=student_tok.pad_token_id)

    trainable_params = [p for p in student.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=learning_rate)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16_amp) if use_fp16_amp else None
    prev_use_cache = getattr(getattr(student, "config", None), "use_cache", True)
    if hasattr(student, "config"):
        student.config.use_cache = False
    student.train()

    history: list[dict[str, Any]] = []
    idx_cursor = 0
    alignment_sample: dict[str, Any] | None = None

    for step in range(1, max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_total = 0.0
        step_kl = 0.0
        step_ce = 0.0
        for _ in range(gradient_accumulation_steps):
            batch_rows = []
            for _ in range(micro_batch_size):
                batch_rows.append(encoded_rows[idx_cursor % len(encoded_rows)])
                idx_cursor += 1
            batch = collator(batch_rows)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.no_grad():
                t_logits = teacher(input_ids=input_ids, attention_mask=attention_mask).logits
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16_amp):
                s_logits = student(input_ids=input_ids, attention_mask=attention_mask).logits

            if alignment_sample is None:
                alignment_sample = validate_logit_alignment(s_logits, t_logits, labels)

            loss, stats = compute_distillation_loss(
                s_logits,
                t_logits,
                labels,
                temperature=temperature,
                alpha_kd=alpha_kd,
                alpha_ce=alpha_ce,
            )
            scaled_loss = loss / gradient_accumulation_steps
            if scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            step_total += stats["total_loss"] / gradient_accumulation_steps
            step_kl += stats["kl_loss"] / gradient_accumulation_steps
            step_ce += stats["ce_loss"] / gradient_accumulation_steps

        if scaler is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
        history.append(
            {
                "step": step,
                "total_loss": round(step_total, 6),
                "kl_loss": round(step_kl, 6),
                "ce_loss": round(step_ce, 6),
            }
        )

    if hasattr(student, "config"):
        student.config.use_cache = prev_use_cache

    final_dir = out_dir / "distilled-student"
    final_dir.mkdir(parents=True, exist_ok=True)
    student.save_pretrained(str(final_dir))
    student_tok.save_pretrained(str(final_dir))

    v7_archive = None
    if not skip_v7_archive and use_lora_student:
        v7_archive = _archive_lora_v7(student, final_dir / "student_adapter_v7.xeno")

    student_after_full = None
    comparison = None
    if not skip_eval and eval_records:
        student_after_full = run_full_evaluation(
            student,
            student_tok,
            eval_records,
            model_id=student_model_id,
            revision=student_revision,
            eval_dataset_sha256=eval_report.sha256 if eval_report else train_report.sha256,
            train_records=all_records if eval_report else train_records,
            config_summary={"role": "student_distilled", **distill_cfg},
            seed=seed,
            max_length=sequence_length,
            max_new_tokens=max_new_tokens,
            perf_max_new_tokens=perf_max_new_tokens,
            device=device,
            compression_ratio=v7_archive["ratio"] if v7_archive else None,
        )
        if student_before_full is not None:
            comparison = compare_before_after(student_before_full, student_after_full)

    export_hashes = collect_export_hashes(final_dir)
    wall_time_s = round(time.monotonic() - t0, 3)
    dataset_hashes = {
        "train_sha256": train_report.sha256,
        "train_rows": train_report.rows,
        "eval_sha256": eval_report.sha256 if eval_report else None,
        "eval_rows": eval_report.rows if eval_report else len(val_records),
    }

    receipt_envelope, verification = build_v03_experiment_receipt(
        model_id=student_model_id,
        revision=student_revision,
        dataset_hashes=dataset_hashes,
        training_config={"mode": "knowledge_distillation", **distill_cfg},
        seed=seed,
        software_versions=sw_info,
        hardware=hw_info,
        baseline_metrics=_compact_eval(student_before_full),
        final_metrics=_compact_eval(student_after_full),
        export_hashes=export_hashes,
        benchmark_results={},
        extra={
            "code_commit": _git_head_short(),
            "tokenizer_compatibility": tok_compat,
            "logit_alignment_sample": alignment_sample,
            "teacher_metrics": _compact_eval(teacher_eval_full),
            "comparison_baseline_vs_distilled": comparison,
            "distill_history": history,
            "params": param_counts,
            "v7_archive": v7_archive,
            "wall_time_s": wall_time_s,
        },
        private_key_b64=os.environ.get(signing_key_env) if signing_key_env else None,
    )
    receipt_path = final_dir / "xeno_distill_receipt.json"
    receipt_path.write_text(json.dumps(receipt_envelope, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return {
        "output_dir": str(final_dir),
        "tokenizer_compatibility": tok_compat,
        "logit_alignment_sample": alignment_sample,
        "teacher_metrics": _compact_eval(teacher_eval_full),
        "student_baseline_metrics": _compact_eval(student_before_full),
        "student_distilled_metrics": _compact_eval(student_after_full),
        "comparison": comparison,
        "distill_history": history,
        "params": param_counts,
        "v7_archive": v7_archive,
        "export_hashes": export_hashes,
        "receipt_path": str(receipt_path),
        "receipt_verification": verification,
        "wall_time_s": wall_time_s,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher-model-id", required=True)
    parser.add_argument("--teacher-revision", default=None)
    parser.add_argument("--teacher-adapter-dir", default=None)
    parser.add_argument("--student-model-id", required=True)
    parser.add_argument("--student-revision", default=None)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--eval-dataset", default=None)
    parser.add_argument("--output-dir", default="runs/xeno-frontier-distill")
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--alpha-kd", type=float, default=0.5)
    parser.add_argument("--alpha-ce", type=float, default=0.5)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--micro-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=2)
    parser.add_argument("--sequence-length", type=int, default=256)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--precision", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    parser.add_argument("--signing-key-env", default=None)
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--skip-v7-archive", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--perf-max-new-tokens", type=int, default=16)
    args = parser.parse_args(argv)

    summary = run_distillation(
        teacher_model_id=args.teacher_model_id,
        teacher_revision=args.teacher_revision,
        teacher_adapter_dir=args.teacher_adapter_dir,
        student_model_id=args.student_model_id,
        student_revision=args.student_revision,
        dataset_path=args.dataset,
        eval_dataset_path=args.eval_dataset,
        output_dir=args.output_dir,
        temperature=args.temperature,
        alpha_kd=args.alpha_kd,
        alpha_ce=args.alpha_ce,
        learning_rate=args.learning_rate,
        max_steps=args.max_steps,
        micro_batch_size=args.micro_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        sequence_length=args.sequence_length,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        seed=args.seed,
        precision=args.precision,
        signing_key_env=args.signing_key_env,
        skip_eval=args.skip_eval,
        skip_v7_archive=args.skip_v7_archive,
        max_new_tokens=args.max_new_tokens,
        perf_max_new_tokens=args.perf_max_new_tokens,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
