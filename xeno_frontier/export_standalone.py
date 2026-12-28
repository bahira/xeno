"""Tier-1 standalone weight export with XENO v7 archival & Ed25519 receipts (MIT)."""
from __future__ import annotations

import hashlib
import json
import struct
import sys
from pathlib import Path
from typing import Any

from .receipts import sign_receipt, verify_receipt

REPO_ROOT = Path(__file__).resolve().parent.parent


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _load_v7_codec():
    """Import ``xeno_py.v7`` cleanly on both POSIX and Windows.

    On Windows, ``xeno_py/__init__.py`` eagerly imports ``hkv_tier.py`` which
    requires POSIX-only ``fcntl``. Fall back to loading ``_dll.py`` and
    ``v7.py`` directly via ``importlib`` without touching ``xeno_py/``.
    """
    repo_xeno_py = REPO_ROOT / "xeno_py"
    if str(repo_xeno_py) not in sys.path:
        sys.path.insert(0, str(repo_xeno_py))
    try:
        from xeno_py.v7 import compress_bf16, decompress_bf16

        return compress_bf16, decompress_bf16
    except ModuleNotFoundError as exc:
        if exc.name != "fcntl":
            raise

    import importlib.util
    import types

    pkg_dir = repo_xeno_py / "xeno_py"
    pkg_name = "_xeno_v7_direct"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(pkg_dir)]
        sys.modules[pkg_name] = pkg

    def _load_sub(sub_name: str, file_path: Path):
        full = f"{pkg_name}.{sub_name}"
        if full in sys.modules:
            return sys.modules[full]
        spec = importlib.util.spec_from_file_location(full, str(file_path))
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load {file_path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full] = mod
        spec.loader.exec_module(mod)
        return mod

    _load_sub("_dll", pkg_dir / "_dll.py")
    v7_mod = _load_sub("v7", pkg_dir / "v7.py")
    return v7_mod.compress_bf16, v7_mod.decompress_bf16


def _archive_model_v7_bf16(model: Any, out_path: Path) -> dict[str, Any]:
    """Pack all model tensors as BF16 into lossless XV7A-v2 archive and verify bit-exactness."""
    import numpy as np
    import torch

    compress_bf16, decompress_bf16 = _load_v7_codec()

    chunks: list[np.ndarray] = []
    index: list[dict[str, Any]] = []
    cursor = 0

    for name, tensor in sorted(model.state_dict().items()):
        if not tensor.is_floating_point():
            continue
        bf16 = tensor.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        arr = bf16.view(torch.uint16).numpy().ravel()
        chunks.append(arr)
        index.append(
            {
                "name": name,
                "shape": list(bf16.shape),
                "offset": cursor,
                "numel": int(arr.size),
                "src_dtype": str(tensor.dtype),
            }
        )
        cursor += int(arr.size)

    if not chunks:
        raise ValueError("no floating-point tensors found to archive")

    flat = np.concatenate(chunks)
    raw_bytes = int(flat.nbytes)
    payload, off_bytes = compress_bf16(flat)
    restored = decompress_bf16(payload, off_bytes, flat.size)
    if restored.tobytes() != flat.tobytes():
        raise RuntimeError("XENO v7 BF16 roundtrip mismatch on exported standalone weights")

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
        "archive_dtype": "bfloat16",
        "tensor_count": len(index),
        "raw_bytes": raw_bytes,
        "compressed_bytes": compressed_bytes,
        "archive_file_bytes": len(archive_bytes),
        "ratio": round(compressed_bytes / raw_bytes, 6) if raw_bytes else 1.0,
        "v7_bit_exact": True,
        "archive_sha256": hashlib.sha256(archive_bytes).hexdigest(),
    }


def export_tier1_standalone(
    model: Any,
    tokenizer: Any | None,
    out_dir: str | Path,
    *,
    archive_v7: bool = True,
    signing_key_b64: str | None = None,
) -> dict[str, Any]:
    """Export a drop-in Hugging Face safetensors checkpoint with optional v7 archive & receipt.

    1. Merges PEFT LoRA adapters via ``merge_and_unload()`` if present.
    2. Saves ``model.safetensors``, ``config.json``, and tokenizer files readable
       by stock ``transformers``.
    3. Optionally packs BF16 weights into a lossless ``XV7A`` archive using
       ``xeno_py.v7.compress_bf16`` and verifies bit-exact roundtrip.
    4. Writes ``SHA256SUMS`` and a signed Ed25519 ``xeno_release_receipt.json``.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    merged_lora = False
    if hasattr(model, "merge_and_unload") and callable(model.merge_and_unload):
        model = model.merge_and_unload()
        merged_lora = True

    model.save_pretrained(str(out_path), safe_serialization=True)
    if tokenizer is not None:
        tokenizer.save_pretrained(str(out_path))

    v7_archive = None
    if archive_v7:
        v7_archive = _archive_model_v7_bf16(model, out_path / "model_v7.xeno")

    # Compute SHA-256 sums for all exported files except SHA256SUMS and the receipt itself.
    skip_names = {"SHA256SUMS", "xeno_release_receipt.json"}
    file_entries: dict[str, str] = {}
    sum_lines: list[str] = []
    for p in sorted(out_path.iterdir()):
        if not p.is_file() or p.name in skip_names:
            continue
        digest = _sha256_file(p)
        file_entries[p.name] = digest
        sum_lines.append(f"{digest}  {p.name}")

    sha_path = out_path / "SHA256SUMS"
    sha_path.write_text("\n".join(sum_lines) + "\n", encoding="utf-8")

    cfg_dict = model.config.to_dict() if hasattr(model, "config") and hasattr(model.config, "to_dict") else {}
    receipt_payload = {
        "schema": "xeno-tier1-standalone-release/v1",
        "license": "MIT",
        "merged_lora": merged_lora,
        "model_type": cfg_dict.get("model_type"),
        "architectures": cfg_dict.get("architectures"),
        "hidden_size": cfg_dict.get("hidden_size"),
        "num_hidden_layers": cfg_dict.get("num_hidden_layers"),
        "files_sha256": file_entries,
        "sha256sums_sha256": _sha256_file(sha_path),
        "v7_archive": v7_archive,
    }
    envelope = sign_receipt(receipt_payload, private_key_b64=signing_key_b64)
    verification = verify_receipt(envelope)
    receipt_path = out_path / "xeno_release_receipt.json"
    receipt_path.write_text(
        json.dumps(envelope, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    return {
        "out_dir": str(out_path),
        "merged_lora": merged_lora,
        "files": sorted(file_entries.keys()),
        "sha256sums_path": str(sha_path),
        "receipt_path": str(receipt_path),
        "receipt_verification": verification,
        "v7_archive": v7_archive,
    }
