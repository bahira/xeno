"""Strict JSONL validator for XENO-FRONTIER supervised fine-tuning."""
from __future__ import annotations
import hashlib, json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

@dataclass(frozen=True)
class DatasetReport:
    path: str
    rows: int
    rejected: int
    sha256: str
    characters: int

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
    digest = hashlib.sha256()
    with source.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    rows = chars = 0
    for value in iter_text_rows(source):
        rows += 1
        chars += len(value)
    if not rows:
        raise ValueError("dataset contains no usable rows")
    return DatasetReport(str(source), rows, 0, digest.hexdigest(), chars)
