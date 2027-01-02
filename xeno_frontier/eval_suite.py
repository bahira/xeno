"""Evaluation suite for XENO-FRONTIER (grading, perplexity, exact match, throughput, memory, parity)."""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from .dataset import check_zero_overlap, load_sft_records, render_chat_example, tokenize_sft_record
from .hardware import collect_software_versions, detect_hardware, measure_memory_mb

_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_WS_RE = re.compile(r"\s+")


def _normalize_text(text: str) -> str:
    return _WS_RE.sub(" ", (text or "").strip()).lower()


def compute_exact_match(prediction: str, reference: str) -> bool:
    """Case-insensitive, whitespace-normalized exact match."""
    pred_norm = _normalize_text(prediction)
    ref_norm = _normalize_text(reference)
    return bool(ref_norm) and pred_norm == ref_norm


def _extract_json_object(text: str) -> dict[str, Any] | None:
    stripped = text.strip()
    candidates = [stripped]
    for match in _FENCE_RE.finditer(stripped):
        candidates.insert(0, match.group(1))
    if "{" in stripped and "}" in stripped:
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start < end:
            candidates.append(stripped[start : end + 1])
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def grade_response(prediction: str, eval_spec: Mapping[str, Any]) -> bool:
    """Grade a model response deterministically against an eval specification."""
    pred = (prediction or "").strip()
    if not pred:
        return False

    mode = eval_spec.get("type")
    if mode == "exact_answer":
        expected = str(eval_spec["answer"]).strip()
        pattern = r"(?<![A-Za-z0-9_])" + re.escape(expected) + r"(?![A-Za-z0-9_])"
        return re.search(pattern, pred, flags=re.IGNORECASE) is not None

    if mode == "must_contain_all":
        required = eval_spec.get("tokens") or eval_spec.get("substrings") or []
        if not required:
            raise ValueError("must_contain_all requires non-empty tokens/substrings")
        lowered = pred.lower()
        return all(str(item).lower() in lowered for item in required)

    if mode == "json_fields":
        expected_fields = eval_spec.get("fields")
        if not isinstance(expected_fields, Mapping) or not expected_fields:
            raise ValueError("json_fields requires a non-empty 'fields' mapping")
        parsed = _extract_json_object(pred)
        if parsed is None:
            return False
        return all(k in parsed and parsed[k] == v for k, v in expected_fields.items())

    raise ValueError(f"unsupported eval type: {mode!r}")


def evaluate_numerical_deviation(ref_values: Any, cand_values: Any) -> dict[str, float]:
    """Compare reference vs candidate logits/tensors (supports numpy arrays or torch tensors)."""
    import numpy as np

    def _to_np(x: Any) -> np.ndarray:
        if hasattr(x, "detach"):
            return x.detach().to(device="cpu").float().numpy()
        return np.asarray(x, dtype=np.float32)

    ref = _to_np(ref_values).astype(np.float32)
    cand = _to_np(cand_values).astype(np.float32)
    if ref.shape != cand.shape:
        raise ValueError(f"shape mismatch for numerical deviation: {ref.shape} vs {cand.shape}")

    diff = np.abs(ref - cand)
    max_abs_err = float(np.max(diff)) if diff.size else 0.0
    mean_abs_err = float(np.mean(diff)) if diff.size else 0.0
    rmse = float(np.sqrt(np.mean(diff * diff))) if diff.size else 0.0

    ref_flat = ref.reshape(-1)
    cand_flat = cand.reshape(-1)
    denom = float(np.linalg.norm(ref_flat) * np.linalg.norm(cand_flat))
    cosine_sim = float(np.dot(ref_flat, cand_flat) / denom) if denom > 0.0 else 1.0

    if ref.ndim >= 1 and ref.shape[-1] > 1:
        ref_top1 = np.argmax(ref, axis=-1)
        cand_top1 = np.argmax(cand, axis=-1)
        top1_agreement = float(np.mean(ref_top1 == cand_top1))
    else:
        top1_agreement = 1.0 if max_abs_err == 0.0 else 0.0

    return {
        "max_abs_err": round(max_abs_err, 8),
        "mean_abs_err": round(mean_abs_err, 8),
        "rmse": round(rmse, 8),
        "cosine_sim": round(cosine_sim, 8),
        "top1_agreement": round(top1_agreement, 6),
    }


def evaluate_perplexity(
    model: Any,
    tokenizer: Any,
    records: Sequence[Mapping[str, Any]],
    *,
    max_length: int = 512,
    device: Any = None,
) -> dict[str, Any]:
    """Compute token-weighted cross-entropy loss and perplexity over assistant tokens."""
    import torch
    import torch.nn.functional as F

    if device is None:
        device = next(model.parameters()).device

    was_training = model.training
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    evaluated = 0

    with torch.no_grad():
        for rec in records:
            enc = tokenize_sft_record(
                rec, tokenizer, max_length=max_length, assistant_only_loss=True
            )
            input_ids = torch.tensor([enc["input_ids"]], dtype=torch.long, device=device)
            attention_mask = torch.tensor([enc["attention_mask"]], dtype=torch.long, device=device)
            labels = torch.tensor([enc["labels"]], dtype=torch.long, device=device)

            shift_labels = labels[:, 1:]
            valid = shift_labels != -100
            n_valid = int(valid.sum().item())
            if n_valid == 0:
                continue

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            shift_logits = outputs.logits[:, :-1, :].float()
            loss_sum = F.cross_entropy(
                shift_logits.reshape(-1, shift_logits.size(-1)),
                shift_labels.reshape(-1),
                ignore_index=-100,
                reduction="sum",
            )
            total_nll += float(loss_sum.item())
            total_tokens += n_valid
            evaluated += 1

    if was_training:
        model.train()
    if total_tokens == 0:
        raise ValueError("no valid assistant tokens found for perplexity evaluation")

    mean_loss = total_nll / total_tokens
    ppl = math.exp(min(mean_loss, 50.0))
    return {
        "eval_loss": round(mean_loss, 6),
        "perplexity": round(ppl, 6),
        "assistant_tokens": total_tokens,
        "items_evaluated": evaluated,
    }


def evaluate_tasks(
    model: Any,
    tokenizer: Any,
    records: Sequence[Mapping[str, Any]],
    *,
    max_new_tokens: int = 96,
    max_length: int = 512,
    device: Any = None,
) -> dict[str, Any]:
    """Run greedy generation and score rubric accuracy + strict exact match."""
    import torch

    if device is None:
        device = next(model.parameters()).device

    was_training = model.training
    model.eval()
    correct = 0
    em_correct = 0
    total = 0
    by_domain: dict[str, dict[str, int]] = {}
    details: list[dict[str, Any]] = []

    with torch.no_grad():
        for rec in records:
            eval_spec = rec.get("eval")
            if not isinstance(eval_spec, Mapping):
                continue
            prompt_messages = rec["messages"][:-1]
            reference_answer = str(
                eval_spec["answer"]
                if eval_spec.get("type") == "exact_answer" and "answer" in eval_spec
                else rec["messages"][-1].get("content", "")
            )
            prompt_text = render_chat_example(
                prompt_messages, tokenizer, add_generation_prompt=True
            )
            enc = tokenizer(
                prompt_text,
                add_special_tokens=False,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            prompt_len = enc["input_ids"].shape[1]
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            new_tokens = gen[0][prompt_len:]
            prediction = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            ok = grade_response(prediction, eval_spec)
            em_ok = compute_exact_match(prediction, reference_answer)
            domain = str(rec.get("domain", "general"))
            bucket = by_domain.setdefault(domain, {"correct": 0, "exact_match": 0, "total": 0})
            bucket["total"] += 1
            if ok:
                bucket["correct"] += 1
                correct += 1
            if em_ok:
                bucket["exact_match"] += 1
                em_correct += 1
            total += 1
            details.append(
                {
                    "id": rec.get("id"),
                    "domain": domain,
                    "eval_type": eval_spec.get("type"),
                    "passed": ok,
                    "exact_match": em_ok,
                    "prediction": prediction[:240],
                }
            )

    if was_training:
        model.train()

    accuracy = (correct / total) if total else 0.0
    exact_match = (em_correct / total) if total else 0.0
    return {
        "task_accuracy": round(accuracy, 6),
        "task_correct": correct,
        "task_total": total,
        "exact_match": round(exact_match, 6),
        "exact_match_correct": em_correct,
        "exact_match_total": total,
        "by_domain": {k: by_domain[k] for k in sorted(by_domain)},
        "details": details,
    }


def measure_generation_perf(
    model: Any,
    tokenizer: Any,
    prompt: str = "Explain what lossless compression means in one concise sentence.",
    *,
    max_new_tokens: int = 32,
    max_length: int = 256,
    device: Any = None,
) -> dict[str, Any]:
    """Measure real TTFT (ms) and decode throughput (tokens/s) using greedy KV-cached decode."""
    import torch

    if device is None:
        device = next(model.parameters()).device
    is_cuda = torch.device(device).type == "cuda" and torch.cuda.is_available()

    def _sync() -> None:
        if is_cuda:
            torch.cuda.synchronize(device)

    enc = tokenizer(
        prompt,
        add_special_tokens=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    input_ids = enc["input_ids"].to(device)
    prompt_tokens = int(input_ids.shape[1])

    was_training = model.training
    prev_cache = getattr(getattr(model, "config", None), "use_cache", True)
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = True

    with torch.no_grad():
        # Prefill + first token latency (TTFT)
        _sync()
        t_start = time.perf_counter()
        out = model(input_ids=input_ids, use_cache=True)
        next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
        past = out.past_key_values
        _sync()
        t_first = time.perf_counter()

        generated = 1
        while generated < max_new_tokens:
            if tokenizer.eos_token_id is not None and int(next_tok.item()) == int(tokenizer.eos_token_id):
                break
            out = model(input_ids=next_tok, past_key_values=past, use_cache=True)
            next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
            past = out.past_key_values
            generated += 1

        _sync()
        t_end = time.perf_counter()

    if hasattr(model, "config"):
        model.config.use_cache = prev_cache
    if was_training:
        model.train()

    ttft_ms = (t_first - t_start) * 1000.0
    total_s = max(t_end - t_start, 1e-9)
    decode_s = max(t_end - t_first, 1e-9)
    return {
        "prompt_tokens": prompt_tokens,
        "generated_tokens": generated,
        "ttft_ms": round(ttft_ms, 3),
        "total_time_s": round(total_s, 4),
        "decode_time_s": round(decode_s, 4),
        "tokens_per_sec": round(generated / total_s, 3),
        "decode_tokens_per_sec": round(max(generated - 1, 0) / decode_s, 3) if generated > 1 else 0.0,
    }


def estimate_model_and_kv_memory(
    model: Any,
    *,
    seq_len: int = 2048,
    batch_size: int = 1,
    dtype_bytes: int | None = None,
) -> dict[str, Any]:
    """Compute actual model byte size, theoretical dense KV-cache memory, and live RSS/VRAM."""
    param_count = 0
    model_size_bytes = 0
    first_elem_size = 2
    seen_first = False
    for p in model.parameters():
        param_count += int(p.numel())
        es = int(p.element_size())
        if not seen_first:
            first_elem_size = es
            seen_first = True
        model_size_bytes += int(p.numel()) * es

    eff_bytes = int(dtype_bytes if dtype_bytes is not None else first_elem_size)
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg) if cfg is not None else None
    num_layers = int(getattr(text_cfg, "num_hidden_layers", 0) or 0)
    num_heads = int(getattr(text_cfg, "num_attention_heads", 0) or 0)
    num_kv_heads = int(getattr(text_cfg, "num_key_value_heads", num_heads) or num_heads)
    hidden = int(getattr(text_cfg, "hidden_size", 0) or 0)
    head_dim = int(getattr(text_cfg, "head_dim", (hidden // num_heads) if num_heads else 0) or 0)

    # 2 (K + V) * layers * kv_heads * head_dim * dtype_bytes * batch_size
    kv_bytes_per_token = 2 * num_layers * num_kv_heads * head_dim * eff_bytes * batch_size
    kv_bytes_at_seq_len = kv_bytes_per_token * seq_len
    mem = measure_memory_mb()

    return {
        "param_count": param_count,
        "model_size_bytes": model_size_bytes,
        "model_size_mb": round(model_size_bytes / (1024.0 * 1024.0), 3),
        "kv_dtype_bytes": eff_bytes,
        "kv_cache_seq_len": seq_len,
        "kv_cache_bytes_per_token": kv_bytes_per_token,
        "kv_cache_bytes_at_seq_len": kv_bytes_at_seq_len,
        "kv_cache_mb_at_seq_len": round(kv_bytes_at_seq_len / (1024.0 * 1024.0), 3),
        **mem,
    }


def compare_before_after(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
) -> dict[str, Any]:
    loss_delta = round(float(after["eval_loss"]) - float(before["eval_loss"]), 6)
    ppl_delta = round(float(after["perplexity"]) - float(before["perplexity"]), 6)
    acc_delta = round(float(after["task_accuracy"]) - float(before["task_accuracy"]), 6)
    out: dict[str, Any] = {
        "eval_loss_before": before["eval_loss"],
        "eval_loss_after": after["eval_loss"],
        "eval_loss_delta": loss_delta,
        "perplexity_before": before["perplexity"],
        "perplexity_after": after["perplexity"],
        "perplexity_delta": ppl_delta,
        "task_accuracy_before": before["task_accuracy"],
        "task_accuracy_after": after["task_accuracy"],
        "task_accuracy_delta": acc_delta,
        "loss_improved": loss_delta < 0.0,
    }
    if "exact_match" in before and "exact_match" in after:
        out["exact_match_before"] = before["exact_match"]
        out["exact_match_after"] = after["exact_match"]
        out["exact_match_delta"] = round(float(after["exact_match"]) - float(before["exact_match"]), 6)
    return out


def run_full_evaluation(
    model: Any,
    tokenizer: Any,
    eval_records: Sequence[Mapping[str, Any]],
    *,
    model_id: str,
    revision: str | None = None,
    eval_dataset_sha256: str | None = None,
    train_records: Sequence[Mapping[str, Any]] | None = None,
    config_summary: Mapping[str, Any] | None = None,
    seed: int = 42,
    max_length: int = 512,
    max_new_tokens: int = 64,
    perf_max_new_tokens: int = 32,
    kv_seq_len: int = 2048,
    device: Any = None,
    compression_ratio: float | None = None,
    numerical_deviation: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run full reproducible evaluation returning machine-readable metrics + provenance."""
    leakage_checked = False
    if train_records is not None:
        check_zero_overlap(train_records, eval_records)
        leakage_checked = True

    ppl = evaluate_perplexity(model, tokenizer, eval_records, max_length=max_length, device=device)
    tasks = evaluate_tasks(
        model,
        tokenizer,
        eval_records,
        max_new_tokens=max_new_tokens,
        max_length=max_length,
        device=device,
    )
    perf = measure_generation_perf(
        model,
        tokenizer,
        max_new_tokens=perf_max_new_tokens,
        max_length=min(max_length, 256),
        device=device,
    )
    memory = estimate_model_and_kv_memory(model, seq_len=kv_seq_len)

    return {
        "schema": "xeno-frontier-eval/v0.3",
        "model_id": model_id,
        "revision": revision,
        "seed": int(seed),
        "dataset_hashes": {"eval_sha256": eval_dataset_sha256},
        "leakage_check_passed": leakage_checked,
        "config": dict(config_summary) if config_summary else {},
        "hardware": detect_hardware(),
        "software_versions": collect_software_versions(),
        **ppl,
        **{k: v for k, v in tasks.items() if k != "details"},
        "generation_perf": perf,
        "tokens_per_sec": perf["tokens_per_sec"],
        "ttft_ms": perf["ttft_ms"],
        "memory": memory,
        "compression_ratio": compression_ratio,
        "numerical_deviation": dict(numerical_deviation) if numerical_deviation else None,
        "task_details": tasks["details"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--adapter-dir", default=None)
    parser.add_argument("--eval-dataset", required=True)
    parser.add_argument("--train-dataset", default=None)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    import inspect

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    records, report = load_sft_records(args.eval_dataset, deduplicate=True)
    train_records = None
    if args.train_dataset:
        train_records, _ = load_sft_records(args.train_dataset, deduplicate=True)

    tok = AutoTokenizer.from_pretrained(
        args.model_id, revision=args.revision, trust_remote_code=False
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    from .hardware import detect_cuda_runtime, select_precision

    cuda_info = detect_cuda_runtime()
    has_cuda = bool(cuda_info["cuda_available"])
    prec = select_precision(
        "auto",
        bf16_flag=True,
        fp16_flag=False,
        has_cuda=has_cuda,
        bf16_supported=bool(cuda_info["bf16_supported"]),
        fp16_supported=bool(cuda_info["fp16_supported"]),
    )
    device = torch.device("cuda" if has_cuda else "cpu")
    load_kwargs: dict[str, Any] = {
        "revision": args.revision,
        "trust_remote_code": False,
    }
    sig_params = inspect.signature(AutoModelForCausalLM.from_pretrained).parameters
    dtype_val = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[prec["torch_dtype_name"]]
    if "dtype" in sig_params:
        load_kwargs["dtype"] = dtype_val
    else:
        load_kwargs["torch_dtype"] = dtype_val

    model = AutoModelForCausalLM.from_pretrained(args.model_id, **load_kwargs).to(device)
    if args.adapter_dir:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter_dir).to(device)

    result = run_full_evaluation(
        model,
        tok,
        records,
        model_id=args.model_id,
        revision=args.revision,
        eval_dataset_sha256=report.sha256,
        train_records=train_records,
        config_summary={"adapter_dir": args.adapter_dir, "max_length": args.max_length},
        seed=args.seed,
        max_length=args.max_length,
        max_new_tokens=args.max_new_tokens,
        device=device,
    )
    text = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
