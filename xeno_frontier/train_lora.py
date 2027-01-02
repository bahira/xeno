"""PEFT LoRA SFT runner for XENO-FRONTIER v0.2 with eval, XENO v7 archive & Ed25519 receipts."""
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
from typing import Any

from .dataset import (
    PadSFTCollator,
    check_zero_overlap,
    load_sft_records,
    split_records,
    tokenize_sft_record,
)
from .eval_suite import compare_before_after, evaluate_perplexity, evaluate_tasks
from .receipts import sign_receipt, verify_receipt
from .spec import from_mapping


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


def _archive_lora_v7(model: Any, out_path: Path) -> dict[str, Any]:
    """Archive all LoRA adapter tensors losslessly with XENO v7 BF16 and verify bit-exactness.

    Concatenates tensors into one contiguous uint16 stream before calling
    ``xeno_py.v7.compress_bf16`` so small LoRA matrices do not each incur
    independent BLK=16384 padding overhead.
    """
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
        index.append({"name": name, "shape": list(tensor.shape), "offset": cursor, "numel": int(arr.size)})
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--eval-dataset", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--signing-key-env", default=None)
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--skip-v7-archive", action="store_true")
    parser.add_argument("--export-standalone-dir", default=None)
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
    args = parser.parse_args()

    try:
        import torch
        import yaml
        from datasets import Dataset
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
    except ImportError as exc:
        raise SystemExit(
            "Install optional deps: torch transformers datasets peft accelerate pyyaml cryptography"
        ) from exc

    t0 = time.monotonic()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.kv_invariant:
        cfg = dict(cfg or {})
        adapter_cfg = dict(cfg.get("adapter") or {})
        adapter_cfg["kv_invariant"] = True
        cfg["adapter"] = adapter_cfg
    spec = from_mapping(cfg)
    kv_invariant = bool(spec.adapter.kv_invariant or args.kv_invariant)

    output_dir = Path(args.output_dir or spec.training.output_dir)
    max_steps = args.max_steps if args.max_steps > 0 else spec.training.max_steps

    all_records, train_report = load_sft_records(args.dataset, deduplicate=True)
    if args.max_samples:
        if args.max_samples < 1:
            raise SystemExit("--max-samples must be positive")
        all_records = all_records[: args.max_samples]

    train_records, val_records = split_records(
        all_records, val_ratio=spec.training.val_ratio, seed=spec.training.seed
    )
    if val_records:
        check_zero_overlap(train_records, val_records)

    eval_records = None
    eval_report = None
    if args.eval_dataset:
        eval_records, eval_report = load_sft_records(args.eval_dataset, deduplicate=True)
        check_zero_overlap(all_records, eval_records)
    else:
        eval_records = val_records

    random.seed(spec.training.seed)
    torch.manual_seed(spec.training.seed)
    has_cuda = torch.cuda.is_available()
    use_bf16 = bool(spec.training.bf16 and has_cuda and torch.cuda.is_bf16_supported())
    device = torch.device("cuda" if has_cuda else "cpu")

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
    dtype_val = torch.bfloat16 if use_bf16 else torch.float32
    if "dtype" in load_params:
        model_kwargs["dtype"] = dtype_val
    else:
        model_kwargs["torch_dtype"] = dtype_val
    if has_cuda:
        model_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(spec.backbone.model_id, **model_kwargs)
    if not has_cuda:
        model = model.to(device)

    eval_before = None
    if not args.skip_eval and eval_records:
        ppl_b = evaluate_perplexity(
            model, tok, eval_records, max_length=spec.training.sequence_length, device=device
        )
        tasks_b = evaluate_tasks(
            model,
            tok,
            eval_records,
            max_new_tokens=96,
            max_length=spec.training.sequence_length,
            device=device,
        )
        eval_before = {**ppl_b, **{k: v for k, v in tasks_b.items() if k != "details"}}

    if spec.training.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    if spec.adapter.method == "lora":
        module_names = {name.rsplit(".", 1)[-1] for name, _ in model.named_modules()}
        missing = sorted(set(spec.adapter.target_modules) - module_names)
        if missing:
            raise SystemExit(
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
                max_length=spec.training.sequence_length,
                assistant_only_loss=spec.training.assistant_only_loss,
            )
            for r in recs
        ]
        return Dataset.from_list(rows)

    train_ds = _to_ds(train_records)
    val_ds = _to_ds(val_records) if val_records else None

    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    ta_kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "per_device_train_batch_size": spec.training.micro_batch_size,
        "per_device_eval_batch_size": spec.training.micro_batch_size,
        "gradient_accumulation_steps": spec.training.gradient_accumulation_steps,
        "learning_rate": spec.training.learning_rate,
        "max_steps": max_steps,
        "seed": spec.training.seed,
        "bf16": use_bf16,
        "fp16": False,
        "gradient_checkpointing": spec.training.gradient_checkpointing,
        "logging_steps": spec.training.logging_steps,
        "save_steps": spec.training.save_steps,
        "save_total_limit": 2,
        "report_to": "none",
    }
    if "remove_unused_columns" in ta_params:
        ta_kwargs["remove_unused_columns"] = False
    if "use_cpu" in ta_params:
        ta_kwargs["use_cpu"] = not has_cuda
    elif "no_cuda" in ta_params:
        ta_kwargs["no_cuda"] = not has_cuda

    warmup_steps_val = max(0, int(round(max_steps * spec.training.warmup_ratio)))
    if "warmup_steps" in ta_params and "warmup_ratio" not in ta_params:
        ta_kwargs["warmup_steps"] = warmup_steps_val
    elif "warmup_ratio" in ta_params:
        ta_kwargs["warmup_ratio"] = spec.training.warmup_ratio

    eval_key = "eval_strategy" if "eval_strategy" in ta_params else "evaluation_strategy"
    if val_ds is not None:
        ta_kwargs[eval_key] = "steps"
        ta_kwargs["eval_steps"] = spec.training.eval_steps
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
    train_output = trainer.train()

    final_dir = output_dir / "final-adapter"
    final_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(final_dir))
    tok.save_pretrained(str(final_dir))

    eval_after = None
    comparison = None
    if not args.skip_eval and eval_records:
        if hasattr(model, "config"):
            model.config.use_cache = True
        ppl_a = evaluate_perplexity(
            model, tok, eval_records, max_length=spec.training.sequence_length, device=device
        )
        tasks_a = evaluate_tasks(
            model,
            tok,
            eval_records,
            max_new_tokens=96,
            max_length=spec.training.sequence_length,
            device=device,
        )
        eval_after = {**ppl_a, **{k: v for k, v in tasks_a.items() if k != "details"}}
        if eval_before is not None:
            comparison = compare_before_after(eval_before, eval_after)

    v7_archive = None
    if (
        not args.skip_v7_archive
        and spec.adapter.method == "lora"
        and spec.xeno_features.get("lossless_weight_archive", True)
    ):
        v7_archive = _archive_lora_v7(model, final_dir / "adapter_v7.xeno")

    purified_adapter = None
    if args.purify_rank > 0 and spec.adapter.method == "lora":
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
                target_rank=args.purify_rank,
                soft_shrink_frac=args.purify_soft_shrink,
                kv_invariant_only=kv_invariant,
            )
            pur_path = final_dir / "adapter_purified.npz"
            save_lora_npz(pur_path, pur_bundle)
            purified_adapter = {
                "path": str(pur_path),
                "target_rank": int(args.purify_rank),
                "soft_shrink_frac": float(args.purify_soft_shrink),
                "modules_purified": pur_report["modules_purified"],
            }

    wall_time_s = round(time.monotonic() - t0, 3)
    eval_history = [
        {k: v for k, v in entry.items() if k in ("step", "eval_loss", "loss")}
        for entry in trainer.state.log_history
        if "eval_loss" in entry or "loss" in entry
    ]

    manifest = {
        "schema": "xeno-frontier-run/v0.2",
        "model_id": spec.backbone.model_id,
        "revision": spec.backbone.revision,
        "code_commit": _git_head_short(),
        "device": str(device),
        "dtype": str(dtype_val),
        "seed": spec.training.seed,
        "max_steps": max_steps,
        "train_runtime_s": round(float(train_output.metrics.get("train_runtime", 0.0)), 3),
        "wall_time_s": wall_time_s,
        "train_dataset": train_report.__dict__,
        "eval_dataset": eval_report.__dict__ if eval_report else None,
        "train_rows_used": len(train_records),
        "val_rows_used": len(val_records),
        "params": param_counts,
        "adapter": {
            "method": spec.adapter.method,
            "rank": spec.adapter.rank,
            "alpha": spec.adapter.alpha,
            "target_modules": list(spec.adapter.target_modules),
            "kv_invariant": kv_invariant,
        },
        "eval_before": eval_before,
        "eval_after": eval_after,
        "comparison": comparison,
        "log_history": eval_history,
        "v7_archive": v7_archive,
        "purified_adapter": purified_adapter,
    }
    (final_dir / "xeno_run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    priv_b64 = os.environ.get(args.signing_key_env) if args.signing_key_env else None
    standalone_export = None
    if args.export_standalone_dir:
        from .export_standalone import export_tier1_standalone

        standalone_export = export_tier1_standalone(
            model,
            tok,
            Path(args.export_standalone_dir),
            archive_v7=(not args.skip_v7_archive and spec.xeno_features.get("lossless_weight_archive", True)),
            signing_key_b64=priv_b64,
        )

    receipt_envelope = sign_receipt(manifest, private_key_b64=priv_b64)
    verification = verify_receipt(receipt_envelope)
    receipt_path = final_dir / "xeno_run_receipt.json"
    receipt_path.write_text(
        json.dumps(receipt_envelope, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    summary = {
        "output_dir": str(final_dir),
        "comparison": comparison,
        "params": param_counts,
        "v7_archive": v7_archive,
        "standalone_export": standalone_export,
        "receipt_path": str(receipt_path),
        "receipt_verification": verification,
        "wall_time_s": wall_time_s,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
