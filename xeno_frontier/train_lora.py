"""PEFT LoRA SFT runner for XENO-FRONTIER v0.3.

Features:
- HF Transformers + PEFT/LoRA (rank, alpha, dropout, target_modules)
- Precision selection: auto / BF16 / FP16 (T4 sm_75 safe) / FP32 (CPU fallback)
- Gradient accumulation, gradient checkpointing, deterministic seeds
- Checkpoint saving and ``--resume-from-checkpoint`` continuation
- Dataset validation, deduplication, and zero-overlap leakage checks
- Full baseline & post-training evaluation (loss, PPL, accuracy, exact match,
  tok/s, TTFT, RAM/VRAM, model size, KV-cache memory)
- Export: LoRA adapter, optional merged HF model, lossless XV7A-v2 archive,
  SHA-256 ``export_hashes`` map
- Extended v2 Ed25519 experiment receipt with secret-leak guard
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import random
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping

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
from .spec import XenoFrontierSpec, from_mapping, is_kv_invariant_module


def _git_head_short() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_export_hashes(export_root: Path) -> dict[str, str]:
    """Compute SHA-256 digests for exported model/adapter/archive files (excluding receipts)."""
    hashes: dict[str, str] = {}
    if not export_root.exists():
        return hashes
    skip_names = {"xeno_run_receipt.json", "xeno_distill_receipt.json"}
    for p in sorted(export_root.rglob("*")):
        if not p.is_file() or p.name in skip_names:
            continue
        rel = p.relative_to(export_root).as_posix()
        hashes[rel] = _sha256_file(p)
    return hashes


def _archive_lora_v7(model: Any, out_path: Path) -> dict[str, Any]:
    """Archive all LoRA adapter tensors losslessly with XENO v7 BF16 and verify bit-exactness."""
    import numpy as np
    import torch

    from .export_standalone import _load_v7_codec

    compress_bf16, decompress_bf16 = _load_v7_codec()

    chunks: list[np.ndarray] = []
    index: list[dict[str, Any]] = []
    cursor = 0

    for name, param in sorted(model.named_parameters()):
        if "lora_" not in name:
            continue
        tensor = param.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        arr = tensor.view(torch.uint16).numpy().ravel()
        chunks.append(arr)
        index.append(
            {"name": name, "shape": list(tensor.shape), "offset": cursor, "numel": int(arr.size)}
        )
        cursor += int(arr.size)

    if not chunks:
        raise ValueError("no LoRA tensors found to archive")

    flat = np.concatenate(chunks)
    raw_bytes = int(flat.nbytes)
    payload, off_bytes = compress_bf16(flat)
    restored = decompress_bf16(payload, off_bytes, flat.size)
    if restored.tobytes() != flat.tobytes():
        raise RuntimeError("XENO v7 roundtrip mismatch on concatenated LoRA tensor stream")

    index_bytes = json.dumps(index, sort_keys=True, separators=(",", ":")).encode("utf-8")
    pay_bytes = bytes(payload)
    blob = bytearray()
    blob.extend(b"XV7A")
    blob.extend(struct.pack("<IIQQ", 2, len(index_bytes), len(pay_bytes), len(off_bytes)))
    blob.extend(index_bytes)
    blob.extend(pay_bytes)
    blob.extend(off_bytes)

    archive_bytes = bytes(blob)
    out_path.write_bytes(archive_bytes)
    compressed_bytes = len(pay_bytes) + len(off_bytes)
    return {
        "archive_path": str(out_path),
        "archive_format": "XV7A-v2-packed",
        "tensor_count": len(index),
        "raw_bytes": raw_bytes,
        "compressed_bytes": compressed_bytes,
        "archive_file_bytes": len(archive_bytes),
        "ratio": round(compressed_bytes / raw_bytes, 6) if raw_bytes else 1.0,
        "v7_bit_exact": True,
        "archive_sha256": hashlib.sha256(archive_bytes).hexdigest(),
    }


def _count_params(model: Any) -> dict[str, Any]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    pct = round((100.0 * trainable / total), 4) if total else 0.0
    return {"trainable": trainable, "total": total, "trainable_percent": pct}


def _resolve_torch_dtype(torch_mod: Any, name: str) -> Any:
    return {
        "bfloat16": torch_mod.bfloat16,
        "float16": torch_mod.float16,
        "float32": torch_mod.float32,
    }[name]


def _load_model_and_tokenizer(spec: XenoFrontierSpec, *, dtype_val: Any, has_cuda: bool) -> tuple[Any, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        spec.backbone.model_id,
        revision=spec.backbone.revision,
        trust_remote_code=False,
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model_kwargs: dict[str, Any] = {
        "revision": spec.backbone.revision,
        "trust_remote_code": False,
    }
    load_params = inspect.signature(AutoModelForCausalLM.from_pretrained).parameters
    if "dtype" in load_params:
        model_kwargs["dtype"] = dtype_val
    else:
        model_kwargs["torch_dtype"] = dtype_val
    if has_cuda:
        model_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(spec.backbone.model_id, **model_kwargs)
    if not has_cuda:
        model = model.to("cpu")
    return model, tok


def _compact_eval_summary(full_eval: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if full_eval is None:
        return None
    drop_keys = {"task_details", "hardware", "software_versions"}
    return {k: v for k, v in full_eval.items() if k not in drop_keys}


def run_training(
    spec: XenoFrontierSpec,
    *,
    dataset_path: str | Path,
    eval_dataset_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    max_samples: int = 0,
    max_steps: int = 0,
    save_steps: int = 0,
    eval_steps: int = 0,
    sequence_length: int = 0,
    precision: str | None = None,
    seed: int | None = None,
    resume_from_checkpoint: str | Path | None = None,
    export_merged: bool | None = None,
    export_standalone_dir: str | Path | None = None,
    signing_key_env: str | None = None,
    skip_eval: bool = False,
    skip_v7_archive: bool = False,
    run_xeno_benchmarks: bool = False,
    kv_invariant: bool = False,
    purify_rank: int = 0,
    purify_soft_shrink: float = 0.0,
    max_new_tokens: int = 48,
    perf_max_new_tokens: int = 16,
    model_and_tokenizer: tuple[Any, Any] | None = None,
) -> dict[str, Any]:
    """Execute reproducible LoRA/SFT training, evaluation, export, and Ed25519 receipt signing."""
    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import Trainer, TrainingArguments
    except ImportError as exc:
        raise RuntimeError(
            "Install optional deps: torch transformers datasets peft accelerate pyyaml cryptography"
        ) from exc

    t0 = time.monotonic()
    out_dir = Path(output_dir or spec.training.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    eff_max_steps = max_steps if max_steps > 0 else spec.training.max_steps
    eff_save_steps = save_steps if save_steps > 0 else spec.training.save_steps
    eff_eval_steps = eval_steps if eval_steps > 0 else spec.training.eval_steps
    eff_seq_len = sequence_length if sequence_length > 0 else spec.training.sequence_length
    eff_seed = int(spec.training.seed if seed is None else seed)
    eff_precision = precision if precision is not None else spec.training.precision
    eff_export_merged = spec.training.export_merged if export_merged is None else bool(export_merged)
    eff_kv_invariant = bool(spec.adapter.kv_invariant or kv_invariant)
    if eff_kv_invariant and spec.adapter.method == "lora":
        forbidden = [m for m in spec.adapter.target_modules if not is_kv_invariant_module(m)]
        if forbidden:
            raise ValueError(
                f"kv_invariant LoRA forbids Q/K/V/indexer modules: {forbidden}"
            )
    if purify_rank < 0:
        raise ValueError("purify_rank must be >= 0")
    if not (0.0 <= purify_soft_shrink < 1.0):
        raise ValueError("purify_soft_shrink must be in [0, 1)")

    resume_path_raw = resume_from_checkpoint or spec.training.resume_from_checkpoint
    resume_path: str | None = None
    if resume_path_raw:
        rp = Path(resume_path_raw)
        if not rp.exists():
            raise FileNotFoundError(f"resume_from_checkpoint path does not exist: {rp}")
        resume_path = str(rp)

    all_records, train_report = load_sft_records(dataset_path, deduplicate=True)
    if max_samples:
        if max_samples < 1:
            raise ValueError("max_samples must be positive")
        all_records = all_records[:max_samples]

    train_records, val_records = split_records(
        all_records, val_ratio=spec.training.val_ratio, seed=eff_seed
    )
    if val_records:
        check_zero_overlap(train_records, val_records)

    eval_records = None
    eval_report = None
    if eval_dataset_path:
        eval_records, eval_report = load_sft_records(eval_dataset_path, deduplicate=True)
        check_zero_overlap(all_records, eval_records)
    else:
        eval_records = val_records

    _seed_everything(eff_seed)
    hw_info = detect_hardware()
    sw_info = collect_software_versions()
    cuda_info = hw_info["cuda"]
    has_cuda = bool(cuda_info["cuda_available"])
    prec_info = select_precision(
        eff_precision,
        bf16_flag=spec.training.bf16,
        fp16_flag=spec.training.fp16,
        has_cuda=has_cuda,
        bf16_supported=bool(cuda_info["bf16_supported"]),
        fp16_supported=bool(cuda_info["fp16_supported"]),
    )
    dtype_val = _resolve_torch_dtype(torch, prec_info["torch_dtype_name"])
    device = torch.device("cuda" if has_cuda else "cpu")

    if model_and_tokenizer is not None:
        model, tok = model_and_tokenizer
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = model.to(device)
    else:
        model, tok = _load_model_and_tokenizer(spec, dtype_val=dtype_val, has_cuda=has_cuda)

    cfg_summary = {
        "name": spec.name,
        "objective": spec.objective,
        "precision": prec_info,
        "sequence_length": eff_seq_len,
        "micro_batch_size": spec.training.micro_batch_size,
        "gradient_accumulation_steps": spec.training.gradient_accumulation_steps,
        "learning_rate": spec.training.learning_rate,
        "warmup_ratio": spec.training.warmup_ratio,
        "max_steps": eff_max_steps,
        "save_steps": eff_save_steps,
        "eval_steps": eff_eval_steps,
        "gradient_checkpointing": spec.training.gradient_checkpointing,
        "assistant_only_loss": spec.training.assistant_only_loss,
        "resume_from_checkpoint": resume_path,
        "export_merged": eff_export_merged,
        "adapter": {
            "method": spec.adapter.method,
            "rank": spec.adapter.rank,
            "alpha": spec.adapter.alpha,
            "dropout": spec.adapter.dropout,
            "target_modules": list(spec.adapter.target_modules),
            "kv_invariant": eff_kv_invariant,
        },
        "hybrid": {
            "inference_backend": spec.hybrid.inference_backend,
            "enable_experimental_moe": spec.hybrid.enable_experimental_moe,
        },
    }

    eval_before_full = None
    if not skip_eval and eval_records:
        eval_before_full = run_full_evaluation(
            model,
            tok,
            eval_records,
            model_id=spec.backbone.model_id,
            revision=spec.backbone.revision,
            eval_dataset_sha256=eval_report.sha256 if eval_report else train_report.sha256,
            train_records=all_records if eval_report else train_records,
            config_summary=cfg_summary,
            seed=eff_seed,
            max_length=eff_seq_len,
            max_new_tokens=max_new_tokens,
            perf_max_new_tokens=perf_max_new_tokens,
            device=device,
        )

    if spec.training.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    if spec.adapter.method == "lora" and not isinstance(model, PeftModel):
        module_names = {name.rsplit(".", 1)[-1] for name, _ in model.named_modules()}
        missing = sorted(set(spec.adapter.target_modules) - module_names)
        if missing:
            raise ValueError(
                f"LoRA targets absent from model: {missing}; inspect named_modules and update config"
            )
        model = get_peft_model(
            model,
            LoraConfig(
                r=spec.adapter.rank,
                lora_alpha=spec.adapter.alpha,
                lora_dropout=spec.adapter.dropout,
                target_modules=list(spec.adapter.target_modules),
                task_type="CAUSAL_LM",
            ),
        )
        if spec.training.gradient_checkpointing and hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    param_counts = _count_params(model)

    def _to_ds(recs: list[dict[str, Any]]) -> Dataset:
        rows = [
            tokenize_sft_record(
                r,
                tok,
                max_length=eff_seq_len,
                assistant_only_loss=spec.training.assistant_only_loss,
            )
            for r in recs
        ]
        return Dataset.from_list(rows)

    train_ds = _to_ds(train_records)
    val_ds = _to_ds(val_records) if val_records else None

    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    ta_kwargs: dict[str, Any] = {
        "output_dir": str(out_dir),
        "per_device_train_batch_size": spec.training.micro_batch_size,
        "per_device_eval_batch_size": spec.training.micro_batch_size,
        "gradient_accumulation_steps": spec.training.gradient_accumulation_steps,
        "learning_rate": spec.training.learning_rate,
        "max_steps": eff_max_steps,
        "seed": eff_seed,
        "bf16": bool(prec_info["bf16"]),
        "fp16": bool(prec_info["fp16"]),
        "gradient_checkpointing": spec.training.gradient_checkpointing,
        "logging_steps": spec.training.logging_steps,
        "save_steps": eff_save_steps,
        "save_total_limit": 2,
        "report_to": "none",
    }
    if "remove_unused_columns" in ta_params:
        ta_kwargs["remove_unused_columns"] = False
    if "use_cpu" in ta_params:
        ta_kwargs["use_cpu"] = not has_cuda
    elif "no_cuda" in ta_params:
        ta_kwargs["no_cuda"] = not has_cuda

    warmup_steps_val = max(0, int(round(eff_max_steps * spec.training.warmup_ratio)))
    if "warmup_steps" in ta_params and "warmup_ratio" not in ta_params:
        ta_kwargs["warmup_steps"] = warmup_steps_val
    elif "warmup_ratio" in ta_params:
        ta_kwargs["warmup_ratio"] = spec.training.warmup_ratio

    eval_key = "eval_strategy" if "eval_strategy" in ta_params else "evaluation_strategy"
    if val_ds is not None:
        ta_kwargs[eval_key] = "steps"
        ta_kwargs["eval_steps"] = eff_eval_steps
    else:
        ta_kwargs[eval_key] = "no"

    training_args = TrainingArguments(**ta_kwargs)
    trainer_params = inspect.signature(Trainer.__init__).parameters
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": train_ds,
        "eval_dataset": val_ds,
        "data_collator": PadSFTCollator(pad_token_id=tok.pad_token_id),
    }
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tok
    elif "tokenizer" in trainer_params:
        trainer_kwargs["tokenizer"] = tok

    trainer_cls: type[Any] = Trainer
    if spec.training.kv_cluster_weight > 0.0:
        from .kv_cluster_loss import KVClusterabilityLoss

        lm_cfg = getattr(model.config, "text_config", model.config)
        head_dim = int(getattr(lm_cfg, "head_dim", 0) or getattr(model.config, "head_dim", 0) or 0)
        if not head_dim:
            hidden_sz = int(getattr(lm_cfg, "hidden_size", 0) or 0)
            n_heads = int(getattr(lm_cfg, "num_attention_heads", 0) or 0)
            if hidden_sz and n_heads:
                head_dim = hidden_sz // n_heads
            else:
                head_dim = 64
        kv_reg = KVClusterabilityLoss(dim=head_dim, n_clusters=16).to(device)
        kv_weight = float(spec.training.kv_cluster_weight)

        class _KVClusterTrainer(Trainer):
            def compute_loss(self, m: Any, inputs: dict[str, Any], return_outputs: bool = False, **kwargs: Any):
                captured: list[torch.Tensor] = []
                hooks = []

                def _hook(_mod: Any, _inp: Any, out: Any) -> None:
                    t = out[0] if isinstance(out, tuple) else out
                    if isinstance(t, torch.Tensor) and t.shape[-1] % head_dim == 0:
                        captured.append(t.reshape(-1, head_dim))

                for name, mod in m.named_modules():
                    if name.endswith("k_proj") and (
                        isinstance(mod, torch.nn.Linear) or hasattr(mod, "base_layer")
                    ):
                        hooks.append(mod.register_forward_hook(_hook))
                try:
                    if return_outputs:
                        loss, outputs = super().compute_loss(m, inputs, return_outputs=True, **kwargs)
                    else:
                        loss = super().compute_loss(m, inputs, return_outputs=False, **kwargs)
                finally:
                    for h in hooks:
                        h.remove()

                if captured:
                    reg = torch.stack([kv_reg(k) for k in captured]).mean()
                    loss = loss + kv_weight * reg
                    captured.clear()
                return (loss, outputs) if return_outputs else loss

        trainer_cls = _KVClusterTrainer

    trainer = trainer_cls(**trainer_kwargs)
    train_output = trainer.train(resume_from_checkpoint=resume_path)

    final_dir = out_dir / "final-adapter"
    final_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(final_dir))
    tok.save_pretrained(str(final_dir))

    v7_archive = None
    if (
        not skip_v7_archive
        and spec.adapter.method == "lora"
        and spec.xeno_features.get("lossless_weight_archive", True)
    ):
        v7_archive = _archive_lora_v7(model, final_dir / "adapter_v7.xeno")

    purified_adapter = None
    if purify_rank > 0 and spec.adapter.method == "lora":
        from .lora_purify import purify_adapter_bundle, save_lora_npz

        raw_pairs: dict[str, dict[str, Any]] = {}
        for pname, param in sorted(model.named_parameters()):
            if ".lora_A." in pname:
                mod_key = pname.split(".lora_A.", 1)[0]
                raw_pairs.setdefault(mod_key, {})["A"] = param.detach().to(device="cpu", dtype=torch.float32).numpy()
            elif ".lora_B." in pname:
                mod_key = pname.split(".lora_B.", 1)[0]
                raw_pairs.setdefault(mod_key, {})["B"] = param.detach().to(device="cpu", dtype=torch.float32).numpy()
        bundle = {k: (v["A"], v["B"]) for k, v in raw_pairs.items() if "A" in v and "B" in v}
        if bundle:
            pur_bundle, pur_report = purify_adapter_bundle(
                bundle,
                target_rank=purify_rank,
                soft_shrink_frac=purify_soft_shrink,
                kv_invariant_only=eff_kv_invariant,
            )
            pur_path = final_dir / "adapter_purified.npz"
            save_lora_npz(pur_path, pur_bundle)
            purified_adapter = {
                "path": str(pur_path),
                "target_rank": int(purify_rank),
                "soft_shrink_frac": float(purify_soft_shrink),
                "modules_purified": pur_report["modules_purified"],
            }

    eval_after_full = None
    comparison = None
    if not skip_eval and eval_records:
        if hasattr(model, "config"):
            model.config.use_cache = True
        eval_after_full = run_full_evaluation(
            model,
            tok,
            eval_records,
            model_id=spec.backbone.model_id,
            revision=spec.backbone.revision,
            eval_dataset_sha256=eval_report.sha256 if eval_report else train_report.sha256,
            train_records=all_records if eval_report else train_records,
            config_summary=cfg_summary,
            seed=eff_seed,
            max_length=eff_seq_len,
            max_new_tokens=max_new_tokens,
            perf_max_new_tokens=perf_max_new_tokens,
            device=device,
            compression_ratio=v7_archive["ratio"] if v7_archive else None,
        )
        if eval_before_full is not None:
            comparison = compare_before_after(eval_before_full, eval_after_full)

    benchmark_results: dict[str, Any] = {}
    if run_xeno_benchmarks:
        from .optimizations import run_all_xeno_benchmarks

        benchmark_results = run_all_xeno_benchmarks(
            model=model,
            tokenizer=tok,
            device=device,
            seed=eff_seed,
        )

    merged_dir: Path | None = None
    merged_model: Any = None
    if eff_export_merged and spec.adapter.method == "lora" and hasattr(model, "merge_and_unload"):
        merged_dir = out_dir / "merged-model"
        merged_dir.mkdir(parents=True, exist_ok=True)
        merged_model = model.merge_and_unload()
        merged_model.save_pretrained(str(merged_dir))
        tok.save_pretrained(str(merged_dir))

    export_hashes = collect_export_hashes(final_dir)
    if merged_dir is not None:
        for k, v in collect_export_hashes(merged_dir).items():
            export_hashes[f"merged-model/{k}"] = v

    wall_time_s = round(time.monotonic() - t0, 3)
    eval_history = [
        {k: v for k, v in entry.items() if k in ("step", "eval_loss", "loss", "learning_rate")}
        for entry in trainer.state.log_history
        if "eval_loss" in entry or "loss" in entry
    ]
    dataset_hashes = {
        "train_sha256": train_report.sha256,
        "train_rows": train_report.rows,
        "train_duplicates_removed": train_report.duplicates_removed,
        "eval_sha256": eval_report.sha256 if eval_report else None,
        "eval_rows": eval_report.rows if eval_report else len(val_records),
    }

    manifest = {
        "schema": "xeno-frontier-run/v0.3",
        "model_id": spec.backbone.model_id,
        "revision": spec.backbone.revision,
        "code_commit": _git_head_short(),
        "device": str(device),
        "dtype": str(dtype_val),
        "precision": prec_info,
        "seed": eff_seed,
        "max_steps": eff_max_steps,
        "resumed_from_checkpoint": resume_path,
        "global_step": int(trainer.state.global_step),
        "train_runtime_s": round(float(train_output.metrics.get("train_runtime", 0.0)), 3),
        "wall_time_s": wall_time_s,
        "train_dataset": train_report.__dict__,
        "eval_dataset": eval_report.__dict__ if eval_report else None,
        "dataset_hashes": dataset_hashes,
        "train_rows_used": len(train_records),
        "val_rows_used": len(val_records),
        "params": param_counts,
        "adapter": cfg_summary["adapter"],
        "hardware": hw_info,
        "software_versions": sw_info,
        "eval_before": _compact_eval_summary(eval_before_full),
        "eval_after": _compact_eval_summary(eval_after_full),
        "comparison": comparison,
        "log_history": eval_history,
        "v7_archive": v7_archive,
        "purified_adapter": purified_adapter,
        "merged_export_dir": str(merged_dir) if merged_dir else None,
        "export_hashes": export_hashes,
        "benchmark_results": benchmark_results,
    }
    (final_dir / "xeno_run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    priv_b64 = os.environ.get(signing_key_env) if signing_key_env else None
    standalone_export = None
    if export_standalone_dir:
        from .export_standalone import export_tier1_standalone

        export_model = merged_model if merged_model is not None else model
        standalone_export = export_tier1_standalone(
            export_model,
            tok,
            Path(export_standalone_dir),
            archive_v7=(not skip_v7_archive and spec.xeno_features.get("lossless_weight_archive", True)),
            signing_key_b64=priv_b64,
        )

    receipt_envelope, verification = build_v03_experiment_receipt(
        model_id=spec.backbone.model_id,
        revision=spec.backbone.revision,
        dataset_hashes=dataset_hashes,
        training_config=cfg_summary,
        seed=eff_seed,
        software_versions=sw_info,
        hardware=hw_info,
        baseline_metrics=_compact_eval_summary(eval_before_full),
        final_metrics=_compact_eval_summary(eval_after_full),
        export_hashes=export_hashes,
        benchmark_results=benchmark_results,
        extra={
            "code_commit": manifest["code_commit"],
            "global_step": manifest["global_step"],
            "resumed_from_checkpoint": resume_path,
            "train_runtime_s": manifest["train_runtime_s"],
            "wall_time_s": wall_time_s,
            "params": param_counts,
            "comparison": comparison,
            "v7_archive": v7_archive,
            "purified_adapter": purified_adapter,
            "standalone_export": standalone_export,
            "log_history": eval_history,
        },
        private_key_b64=priv_b64,
    )
    receipt_path = final_dir / "xeno_run_receipt.json"
    receipt_path.write_text(
        json.dumps(receipt_envelope, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    return {
        "output_dir": str(final_dir),
        "merged_export_dir": str(merged_dir) if merged_dir else None,
        "global_step": manifest["global_step"],
        "precision": prec_info,
        "comparison": comparison,
        "eval_before": _compact_eval_summary(eval_before_full),
        "eval_after": _compact_eval_summary(eval_after_full),
        "params": param_counts,
        "v7_archive": v7_archive,
        "purified_adapter": purified_adapter,
        "export_hashes": export_hashes,
        "standalone_export": standalone_export,
        "receipt_path": str(receipt_path),
        "receipt_verification": verification,
        "wall_time_s": wall_time_s,
        "train_runtime_s": manifest["train_runtime_s"],
        "log_history": eval_history,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--eval-dataset", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--save-steps", type=int, default=0)
    parser.add_argument("--eval-steps", type=int, default=0)
    parser.add_argument("--sequence-length", type=int, default=0)
    parser.add_argument("--precision", choices=["auto", "bf16", "fp16", "fp32"], default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--export-merged", action="store_true")
    parser.add_argument("--export-standalone-dir", default=None)
    parser.add_argument("--run-xeno-benchmarks", action="store_true")
    parser.add_argument("--signing-key-env", default=None)
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--skip-v7-archive", action="store_true")
    parser.add_argument(
        "--kv-invariant",
        action="store_true",
        help="Enforce KV-cache-invariant LoRA targets (forbid Q/K/V/indexer projections)",
    )
    parser.add_argument(
        "--purify-rank",
        type=int,
        default=0,
        help="If > 0, QR-SVD purify saved LoRA adapter to this rank (adapter_purified.npz)",
    )
    parser.add_argument(
        "--purify-soft-shrink",
        type=float,
        default=0.0,
        help="Tail soft-shrinkage fraction in [0, 1) when --purify-rank > 0",
    )
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--perf-max-new-tokens", type=int, default=16)
    args = parser.parse_args(argv)

    import yaml

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.kv_invariant:
        cfg = dict(cfg or {})
        adapter_cfg = dict(cfg.get("adapter") or {})
        adapter_cfg["kv_invariant"] = True
        cfg["adapter"] = adapter_cfg
    spec = from_mapping(cfg)
    summary = run_training(
        spec,
        dataset_path=args.dataset,
        eval_dataset_path=args.eval_dataset,
        output_dir=args.output_dir,
        max_samples=args.max_samples,
        max_steps=args.max_steps,
        save_steps=args.save_steps,
        eval_steps=args.eval_steps,
        sequence_length=args.sequence_length,
        precision=args.precision,
        seed=args.seed,
        resume_from_checkpoint=args.resume_from_checkpoint,
        export_merged=True if args.export_merged else None,
        export_standalone_dir=args.export_standalone_dir,
        signing_key_env=args.signing_key_env,
        skip_eval=args.skip_eval,
        skip_v7_archive=args.skip_v7_archive,
        run_xeno_benchmarks=args.run_xeno_benchmarks,
        kv_invariant=args.kv_invariant,
        purify_rank=args.purify_rank,
        purify_soft_shrink=args.purify_soft_shrink,
        max_new_tokens=args.max_new_tokens,
        perf_max_new_tokens=args.perf_max_new_tokens,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
