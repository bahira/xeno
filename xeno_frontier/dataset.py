"""Strict JSONL validator, chat-SFT formatter, deduplicator, and collator for XENO-FRONTIER."""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

ALLOWED_ROLES = frozenset({"system", "user", "assistant"})


@dataclass(frozen=True)
class DatasetReport:
    path: str
    rows: int
    rejected: int
    sha256: str
    characters: int


@dataclass(frozen=True)
class SFTDatasetReport:
    path: str
    rows: int
    duplicates_removed: int
    sha256: str
    domains: dict[str, int]
    characters: int


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalize_text(text: str) -> str:
    return " ".join(text.strip().lower().split())


def iter_text_rows(path: str | Path) -> Iterator[str]:
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, 1):
            if not raw.strip():
                continue
            try:
                item = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on line {line_number}: {exc.msg}") from exc
            if not isinstance(item, dict) or not isinstance(item.get("text"), str):
                raise ValueError(f"line {line_number} must contain a string 'text' field")
            value = item["text"].strip()
            if not value:
                raise ValueError(f"line {line_number} has empty text")
            yield value


def validate_jsonl(path: str | Path) -> DatasetReport:
    source = Path(path)
    sha256 = _file_sha256(source)
    rows = chars = 0
    for value in iter_text_rows(source):
        rows += 1
        chars += len(value)
    if not rows:
        raise ValueError("dataset contains no usable rows")
    return DatasetReport(str(source), rows, 0, sha256, chars)


def _validate_messages(messages: Any, line_number: int) -> list[dict[str, str]]:
    if not isinstance(messages, list) or len(messages) < 2:
        raise ValueError(f"line {line_number} 'messages' must be a list with at least 2 turns")
    cleaned: list[dict[str, str]] = []
    for idx, msg in enumerate(messages):
        if not isinstance(msg, Mapping):
            raise ValueError(f"line {line_number} message {idx} must be an object")
        role = msg.get("role")
        content = msg.get("content")
        if role not in ALLOWED_ROLES:
            raise ValueError(f"line {line_number} message {idx} has invalid role {role!r}")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"line {line_number} message {idx} has empty content")
        cleaned.append({"role": role, "content": content.strip()})
    if not any(m["role"] == "user" for m in cleaned):
        raise ValueError(f"line {line_number} must include at least one user turn")
    if cleaned[-1]["role"] != "assistant":
        raise ValueError(f"line {line_number} must end with an assistant turn")
    return cleaned


def record_fingerprint(record: Mapping[str, Any]) -> str:
    norm_msgs = [
        {"role": m["role"], "content": _normalize_text(m["content"])}
        for m in record["messages"]
    ]
    blob = json.dumps(norm_msgs, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def prompt_fingerprint(record: Mapping[str, Any]) -> str:
    user_turns = [
        _normalize_text(m["content"])
        for m in record["messages"]
        if m["role"] == "user"
    ]
    blob = json.dumps(user_turns, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def load_sft_records(
    path: str | Path,
    *,
    deduplicate: bool = True,
) -> tuple[list[dict[str, Any]], SFTDatasetReport]:
    """Load and validate chat-SFT JSONL records with optional SHA-256 deduplication."""
    source = Path(path)
    sha256 = _file_sha256(source)
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    duplicates = 0
    chars = 0
    domains: dict[str, int] = {}

    with source.open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, 1):
            if not raw.strip():
                continue
            try:
                item = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on line {line_number}: {exc.msg}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"line {line_number} must be a JSON object")
            if "messages" in item:
                messages = _validate_messages(item["messages"], line_number)
            elif isinstance(item.get("text"), str) and item["text"].strip():
                messages = [
                    {"role": "user", "content": ""},
                    {"role": "assistant", "content": item["text"].strip()},
                ]
                raise ValueError(
                    f"line {line_number} uses legacy 'text' schema; SFT v0.2 requires 'messages'"
                )
            else:
                raise ValueError(f"line {line_number} must contain a valid 'messages' list")

            rec: dict[str, Any] = dict(item)
            rec["messages"] = messages
            rec["domain"] = str(item.get("domain", "general"))
            fp = record_fingerprint(rec)
            if deduplicate and fp in seen:
                duplicates += 1
                continue
            seen.add(fp)
            records.append(rec)
            domains[rec["domain"]] = domains.get(rec["domain"], 0) + 1
            chars += sum(len(m["content"]) for m in messages)

    if not records:
        raise ValueError("SFT dataset contains no usable rows")

    report = SFTDatasetReport(
        path=str(source),
        rows=len(records),
        duplicates_removed=duplicates,
        sha256=sha256,
        domains={k: domains[k] for k in sorted(domains)},
        characters=chars,
    )
    return records, report


def split_records(
    records: Sequence[dict[str, Any]],
    *,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically split records into (train, val) ensuring zero overlap."""
    if not 0.0 <= val_ratio < 0.5:
        raise ValueError("val_ratio must be in [0.0, 0.5)")
    if val_ratio == 0.0 or len(records) < 2:
        return list(records), []
    indices = list(range(len(records)))
    rng = random.Random(seed)
    rng.shuffle(indices)
    val_count = max(1, int(round(len(records) * val_ratio)))
    val_count = min(val_count, len(records) - 1)
    val_idx = set(indices[:val_count])
    train = [records[i] for i in range(len(records)) if i not in val_idx]
    val = [records[i] for i in range(len(records)) if i in val_idx]
    return train, val


def check_zero_overlap(
    train_records: Sequence[Mapping[str, Any]],
    eval_records: Sequence[Mapping[str, Any]],
) -> None:
    """Raise ValueError on any exact record or normalized user-prompt overlap."""
    train_fps = {record_fingerprint(r) for r in train_records}
    eval_fps = {record_fingerprint(r) for r in eval_records}
    rec_overlap = train_fps & eval_fps
    if rec_overlap:
        raise ValueError(f"train/eval exact record overlap detected ({len(rec_overlap)} rows)")

    train_prompts = {prompt_fingerprint(r) for r in train_records}
    eval_prompts = {prompt_fingerprint(r) for r in eval_records}
    prompt_overlap = train_prompts & eval_prompts
    if prompt_overlap:
        raise ValueError(f"train/eval prompt overlap detected ({len(prompt_overlap)} prompts)")


def render_chat_example(
    messages: Sequence[Mapping[str, str]],
    tokenizer: Any = None,
    *,
    add_generation_prompt: bool = False,
) -> str:
    """Render chat messages via tokenizer.apply_chat_template or deterministic fallback."""
    if tokenizer is not None and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            list(messages),
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
    parts = [f"<|{m['role']}|>\n{m['content']}\n" for m in messages]
    if add_generation_prompt:
        parts.append("<|assistant|>\n")
    return "".join(parts)


def tokenize_sft_record(
    record: Mapping[str, Any],
    tokenizer: Any,
    *,
    max_length: int = 512,
    assistant_only_loss: bool = True,
) -> dict[str, list[int]]:
    """Tokenize one chat SFT record with optional assistant-only -100 label masking."""
    messages = record["messages"]
    full_text = render_chat_example(messages, tokenizer, add_generation_prompt=False)
    full_enc = tokenizer(
        full_text,
        add_special_tokens=False,
        truncation=True,
        max_length=max_length,
    )
    input_ids = list(full_enc["input_ids"])
    attention_mask = list(full_enc.get("attention_mask", [1] * len(input_ids)))

    if not assistant_only_loss:
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": list(input_ids),
        }

    prompt_messages = messages[:-1]
    prompt_text = render_chat_example(prompt_messages, tokenizer, add_generation_prompt=True)
    prompt_enc = tokenizer(
        prompt_text,
        add_special_tokens=False,
        truncation=True,
        max_length=max_length,
    )
    prompt_len = min(len(prompt_enc["input_ids"]), len(input_ids))
    labels = [-100] * prompt_len + list(input_ids[prompt_len:])
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


class PadSFTCollator:
    """Right-pad input_ids, attention_mask, and labels (with -100) into torch tensors."""

    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = int(pad_token_id)

    def __call__(self, features: Sequence[Mapping[str, Sequence[int]]]) -> dict[str, Any]:
        import torch

        max_len = max(len(f["input_ids"]) for f in features)
        input_ids: list[list[int]] = []
        attention_mask: list[list[int]] = []
        labels: list[list[int]] = []
        for f in features:
            pad_len = max_len - len(f["input_ids"])
            input_ids.append(list(f["input_ids"]) + [self.pad_token_id] * pad_len)
            attention_mask.append(list(f["attention_mask"]) + [0] * pad_len)
            labels.append(list(f["labels"]) + [-100] * pad_len)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
