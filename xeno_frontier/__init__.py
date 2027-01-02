"""XENO-FRONTIER hybrid model engineering platform (v0.3).

Provides validated model inspection, reproducible LoRA training, real
teacher/student knowledge distillation, isolated hybrid/MoE architecture
wrappers, XENO optimization benchmarks, lossless XV7 archiving, and
domain-separated Ed25519 experiment receipts.
"""
__version__ = "0.3.0"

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
