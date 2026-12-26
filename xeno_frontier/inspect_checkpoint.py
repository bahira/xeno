"""Inspect Hugging Face checkpoints without downloading model weights."""
from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from .spec import inspect_hf_config

HF_BASE_URL = "https://huggingface.co"


def _fetch_json(url: str, timeout: float = 20.0, token: str | None = None) -> dict[str, Any]:
    headers = {"Accept": "application/json", "User-Agent": "xeno-frontier/0.2"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError(f"expected JSON object from {url}")
    return data


def _extract_license(model_meta: dict[str, Any]) -> str | None:
    card = model_meta.get("cardData")
    if isinstance(card, dict):
        lic = card.get("license")
        if isinstance(lic, str) and lic.strip():
            return lic.strip()
        if isinstance(lic, list) and lic:
            return ",".join(str(x).strip() for x in lic if str(x).strip())
    for tag in model_meta.get("tags") or []:
        if isinstance(tag, str) and tag.startswith("license:"):
            val = tag.split(":", 1)[1].strip()
            if val:
                return val
    return None


def inspect_remote_checkpoint(
    model_id: str,
    revision: str | None = None,
    timeout: float = 20.0,
) -> dict[str, Any]:
    """Query HF Hub metadata, config.json, and tokenizer_config.json via stdlib urllib.

    Never downloads model weights and never prints or returns authentication tokens.
    """
    if not model_id or not model_id.strip():
        raise ValueError("model_id must be non-empty")
    token = os.environ.get("HF_TOKEN") or None
    encoded_id = urllib.parse.quote(model_id.strip(), safe="/")
    if revision:
        encoded_rev = urllib.parse.quote(revision.strip(), safe="")
        meta_url = f"{HF_BASE_URL}/api/models/{encoded_id}/revision/{encoded_rev}"
    else:
        meta_url = f"{HF_BASE_URL}/api/models/{encoded_id}"

    meta = _fetch_json(meta_url, timeout=timeout, token=token)
    resolved_rev = meta.get("sha") or revision or "main"
    encoded_resolved = urllib.parse.quote(str(resolved_rev), safe="")

    cfg_url = f"{HF_BASE_URL}/{encoded_id}/resolve/{encoded_resolved}/config.json"
    cfg = _fetch_json(cfg_url, timeout=timeout, token=token)
    result = inspect_hf_config(cfg)

    tok_url = f"{HF_BASE_URL}/{encoded_id}/resolve/{encoded_resolved}/tokenizer_config.json"
    has_chat_template = False
    try:
        tok_cfg = _fetch_json(tok_url, timeout=timeout, token=token)
        tmpl = tok_cfg.get("chat_template")
        has_chat_template = bool(tmpl)
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise

    result.update(
        model_id=model_id.strip(),
        revision=resolved_rev,
        gated=meta.get("gated", False),
        license=_extract_license(meta),
        has_chat_template=has_chat_template,
        source="hf_hub_api",
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_id")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--local", action="store_true", help="Use transformers.AutoConfig")
    parser.add_argument("--timeout", type=float, default=20.0)
    args = parser.parse_args()

    if args.local:
        try:
            from transformers import AutoConfig
        except ImportError as exc:
            raise SystemExit("Install transformers: pip install transformers") from exc
        config = AutoConfig.from_pretrained(
            args.model_id, revision=args.revision, trust_remote_code=False
        )
        result = inspect_hf_config(config.to_dict())
        result.update(model_id=args.model_id, revision=args.revision, source="transformers_autoconfig")
    else:
        result = inspect_remote_checkpoint(
            args.model_id, revision=args.revision, timeout=args.timeout
        )

    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
