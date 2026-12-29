"""Normalized, deduplicated, zero-overlap HF SFT dataset loader for XENO-M1 Alpha (MIT)."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from .dataset import check_zero_overlap, load_sft_records

PRESET_DATASETS: dict[str, list[tuple[str, str, str, str, float]]] = {
    # (hf_id, split, domain, license_tag, weight)
    "smol-smoltalk": [
        ("HuggingFaceTB/smol-smoltalk", "train", "general", "apache-2.0", 1.0),
    ],
    "litecoder-terminal": [
        ("Lite-Coder/LiteCoder-Terminal-SFT", "train", "coding", "mit", 1.0),
    ],
    "smoltalk-fr": [
        ("Volko76/smol-smoltalk-french-instruction-dataset", "train", "language_fr", "apache-2.0", 1.0),
    ],
    "mixed_alpha": [
        ("HuggingFaceTB/smol-smoltalk", "train", "general", "apache-2.0", 0.60),
        ("Lite-Coder/LiteCoder-Terminal-SFT", "train", "coding", "mit", 0.25),
        ("Volko76/smol-smoltalk-french-instruction-dataset", "train", "language_fr", "apache-2.0", 0.15),
    ],
}

_ROLE_MAP = {
    "system": "system",
    "user": "user",
    "human": "user",
    "assistant": "assistant",
    "gpt": "assistant",
    "model": "assistant",
}


def _norm_prompt(text: str) -> str:
    return " ".join(text.strip().lower().split())


def _extract_user_text(messages: list[dict[str, str]]) -> str:
    for m in messages:
        if m["role"] == "user":
            return m["content"]
    return ""


def normalize_hf_chat_row(
    row: Mapping[str, Any],
    *,
    idx: int,
    domain: str = "general",
    license_tag: str = "apache-2.0",
    default_system: str = "You are a concise, accurate bilingual assistant.",
) -> dict[str, Any] | None:
    """Normalize diverse HF SFT schemas into strict XENO-FRONTIER chat JSONL format."""
    msgs: list[dict[str, str]] = []
    raw_msgs = row.get("messages") or row.get("conversations")
    if isinstance(raw_msgs, (list, tuple)):
        for turn in raw_msgs:
            if not isinstance(turn, Mapping):
                continue
            raw_role = str(turn.get("role") or turn.get("from") or "").strip().lower()
            role = _ROLE_MAP.get(raw_role)
            content = str(turn.get("content") or turn.get("value") or "").strip()
            if role and content:
                msgs.append({"role": role, "content": content})
    else:
        user_txt = str(row.get("instruction") or row.get("prompt") or "").strip()
        inp_txt = str(row.get("input") or "").strip()
        if inp_txt:
            user_txt = f"{user_txt}\n\n{inp_txt}".strip()
        asst_txt = str(row.get("output") or row.get("response") or row.get("completion") or "").strip()
        if user_txt and asst_txt:
            msgs = [
                {"role": "user", "content": user_txt},
                {"role": "assistant", "content": asst_txt},
            ]

    if not msgs:
        return None
    if msgs[0]["role"] != "system":
        msgs.insert(0, {"role": "system", "content": default_system})
    # Must contain at least one user turn and end with an assistant turn.
    has_user = any(m["role"] == "user" for m in msgs)
    has_asst = any(m["role"] == "assistant" for m in msgs)
    if not (has_user and has_asst):
        return None
    while msgs and msgs[-1]["role"] != "assistant":
        msgs.pop()
    if len(msgs) < 3:
        return None

    return {
        "id": str(row.get("id") or f"{domain}_{idx:06d}"),
        "domain": str(row.get("domain") or domain),
        "license": str(row.get("license") or license_tag),
        "messages": msgs,
    }


def build_clean_sft_jsonl(
    rows: Iterable[Mapping[str, Any]],
    out_path: str | Path,
    *,
    frozen_eval_path: str | Path | None = None,
    max_samples: int = 2000,
    domain: str = "general",
    license_tag: str = "apache-2.0",
) -> dict[str, Any]:
    """Normalize, deduplicate, and zero-overlap-filter SFT rows into JSONL."""
    if max_samples < 1:
        raise ValueError("max_samples must be >= 1")

    frozen_records: list[dict[str, Any]] = []
    frozen_prompts: set[str] = set()
    if frozen_eval_path is not None and Path(frozen_eval_path).is_file():
        frozen_records, _ = load_sft_records(frozen_eval_path, deduplicate=True)
        for rec in frozen_records:
            u = _extract_user_text(rec["messages"])
            if u:
                frozen_prompts.add(_norm_prompt(u))

    seen_prompts: set[str] = set()
    kept: list[dict[str, Any]] = []
    dropped_invalid = 0
    dropped_dups = 0
    dropped_eval_overlap = 0

    for idx, row in enumerate(rows):
        if len(kept) >= max_samples:
            break
        norm = normalize_hf_chat_row(row, idx=idx, domain=domain, license_tag=license_tag)
        if norm is None:
            dropped_invalid += 1
            continue
        p_key = _norm_prompt(_extract_user_text(norm["messages"]))
        if not p_key:
            dropped_invalid += 1
            continue
        if p_key in frozen_prompts:
            dropped_eval_overlap += 1
            continue
        if p_key in seen_prompts:
            dropped_dups += 1
            continue
        seen_prompts.add(p_key)
        kept.append(norm)

    if frozen_records and kept:
        check_zero_overlap(kept, frozen_records)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = "\n".join(json.dumps(r, ensure_ascii=False) for r in kept) + ("\n" if kept else "")
    out.write_text(payload, encoding="utf-8")
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()

    return {
        "out_path": str(out),
        "kept": len(kept),
        "dropped_invalid": dropped_invalid,
        "dropped_dups": dropped_dups,
        "dropped_eval_overlap": dropped_eval_overlap,
        "sha256": digest,
    }


def export_hf_preset_jsonl(
    preset: str,
    out_path: str | Path,
    *,
    max_samples: int = 2000,
    frozen_eval_path: str | Path | None = None,
) -> dict[str, Any]:
    """Stream one of ``PRESET_DATASETS`` from Hugging Face Hub into clean JSONL."""
    if preset not in PRESET_DATASETS:
        raise ValueError(f"Unknown preset {preset!r}; choose from {sorted(PRESET_DATASETS)}")
    from datasets import load_dataset

    specs = PRESET_DATASETS[preset]
    collected: list[dict[str, Any]] = []
    for hf_id, split, domain, lic, weight in specs:
        quota = max(1, int(round(max_samples * weight)))
        # Fetch extra rows to absorb invalid/duplicate/overlap filtering.
        fetch_cap = int(quota * 1.4) + 20
        ds = load_dataset(hf_id, split=split, streaming=True)
        for j, raw in enumerate(ds):
            if j >= fetch_cap:
                break
            norm = normalize_hf_chat_row(raw, idx=len(collected), domain=domain, license_tag=lic)
            if norm is not None:
                collected.append(norm)
                if len(collected) >= max_samples and len(specs) == 1:
                    break

    stats = build_clean_sft_jsonl(
        collected,
        out_path,
        frozen_eval_path=frozen_eval_path,
        max_samples=max_samples,
    )
    stats["preset"] = preset
    stats["sources"] = [s[0] for s in specs]
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", required=True, choices=sorted(PRESET_DATASETS))
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-samples", type=int, default=2000)
    parser.add_argument("--frozen-eval", default=None)
    args = parser.parse_args()
    stats = export_hf_preset_jsonl(
        args.preset,
        args.out,
        max_samples=args.max_samples,
        frozen_eval_path=args.frozen_eval,
    )
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
