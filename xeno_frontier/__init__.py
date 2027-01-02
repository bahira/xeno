"""XENO-FRONTIER hybrid model foundation.

This package starts with validated model inspection, configuration contracts,
dataset/eval tooling, lossless XENO v7 adapter archiving, and Ed25519 receipts.
It does not silently alter upstream checkpoint weights.
"""
__version__ = "0.2.0"

from .spec import (
    KV_FORBIDDEN_MODULE_SUBSTRINGS,
    KV_INVARIANT_DEFAULT_MODULES,
    is_kv_invariant_module,
)

__all__ = [
    "__version__",
    "KV_FORBIDDEN_MODULE_SUBSTRINGS",
    "KV_INVARIANT_DEFAULT_MODULES",
    "is_kv_invariant_module",
    "orthonormalize_columns",
    "qr_svd_purify_lora",
    "purify_adapter_bundle",
    "merge_orthogonal_loras",
    "load_lora_gguf",
    "save_lora_gguf",
]


def __getattr__(name: str):
    if name in (
        "orthonormalize_columns",
        "qr_svd_purify_lora",
        "purify_adapter_bundle",
        "merge_orthogonal_loras",
        "load_lora_gguf",
        "save_lora_gguf",
    ):
        from . import lora_purify

        return getattr(lora_purify, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
