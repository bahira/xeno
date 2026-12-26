"""Evaluation suite for XENO-FRONTIER (grading, token-weighted perplexity, greedy tasks)."""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from .dataset import load_sft_records, render_chat_example, tokenize_sft_record

_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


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
    """Run greedy generation and score items that carry an 'eval' spec."""
    import torch

    if device is None:
        device = next(model.parameters()).device

    was_training = model.training
    model.eval()
    correct = 0
    total = 0
    by_domain: dict[str, dict[str, int]] = {}
    details: list[dict[str, Any]] = []

    with torch.no_grad():
        for rec in records:
            eval_spec = rec.get("eval")
            if not isinstance(eval_spec, Mapping):
                continue
            prompt_messages = rec["messages"][:-1]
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
            domain = str(rec.get("domain", "general"))
            bucket = by_domain.setdefault(domain, {"correct": 0, "total": 0})
            bucket["total"] += 1
            if ok:
                bucket["correct"] += 1
                correct += 1
            total += 1
            details.append(
                {
                    "id": rec.get("id"),
                    "domain": domain,
                    "eval_type": eval_spec.get("type"),
                    "passed": ok,
                    "prediction": prediction[:240],
                }
            )

    if was_training:
        model.train()

    accuracy = (correct / total) if total else 0.0
    return {
        "task_accuracy": round(accuracy, 6),
        "task_correct": correct,
        "task_total": total,
        "by_domain": {k: by_domain[k] for k in sorted(by_domain)},
        "details": details,
    }


def compare_before_after(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
) -> dict[str, Any]:
    loss_delta = round(float(after["eval_loss"]) - float(before["eval_loss"]), 6)
    ppl_delta = round(float(after["perplexity"]) - float(before["perplexity"]), 6)
    acc_delta = round(float(after["task_accuracy"]) - float(before["task_accuracy"]), 6)
    return {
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--adapter-dir", default=None)
    parser.add_argument("--eval-dataset", required=True)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    import inspect

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    records, report = load_sft_records(args.eval_dataset, deduplicate=True)
    tok = AutoTokenizer.from_pretrained(
        args.model_id, revision=args.revision, trust_remote_code=False
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    load_kwargs: dict[str, Any] = {
        "revision": args.revision,
        "trust_remote_code": False,
    }
    sig_params = inspect.signature(AutoModelForCausalLM.from_pretrained).parameters
    dtype_val = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    if "dtype" in sig_params:
        load_kwargs["dtype"] = dtype_val
    else:
        load_kwargs["torch_dtype"] = dtype_val

    model = AutoModelForCausalLM.from_pretrained(args.model_id, **load_kwargs).to(device)
    if args.adapter_dir:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter_dir).to(device)

    ppl = evaluate_perplexity(model, tok, records, max_length=args.max_length, device=device)
    tasks = evaluate_tasks(
        model,
        tok,
        records,
        max_new_tokens=args.max_new_tokens,
        max_length=args.max_length,
        device=device,
    )
    result = {
        "model_id": args.model_id,
        "revision": args.revision,
        "adapter_dir": args.adapter_dir,
        "eval_dataset_sha256": report.sha256,
        **ppl,
        **tasks,
    }
    text = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
