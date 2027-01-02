"""XENO-FRONTIER hybrid model foundation.

This package starts with validated model inspection, configuration contracts,
dataset/eval tooling, lossless XENO v7 adapter archiving, and Ed25519 receipts.
It does not silently alter upstream checkpoint weights.
"""
__version__ = "0.2.0"

from .spec import (
    ADAPTER_PRESETS,
    DS41_WO_B_MODULES,
    KV_FORBIDDEN_MODULE_SUBSTRINGS,
    KV_INVARIANT_DEFAULT_MODULES,
    MOE_FORBIDDEN_MODULE_SUBSTRINGS,
    MOE_SHARED_DOWN_MODULES,
    adapter_preset,
    is_kv_invariant_module,
    is_moe_routing_invariant_module,
)

__all__ = [
    "__version__",
    "ADAPTER_PRESETS",
    "DS41_WO_B_MODULES",
    "KV_FORBIDDEN_MODULE_SUBSTRINGS",
    "KV_INVARIANT_DEFAULT_MODULES",
    "MOE_FORBIDDEN_MODULE_SUBSTRINGS",
    "MOE_SHARED_DOWN_MODULES",
    "adapter_preset",
    "is_kv_invariant_module",
    "is_moe_routing_invariant_module",
    "orthonormalize_columns",
    "qr_svd_purify_lora",
    "purify_adapter_bundle",
    "merge_orthogonal_loras",
    "load_lora_gguf",
    "save_lora_gguf",
    "delta_frobenius_norm",
    "fit_wsp_rank_k",
    "generate_orthogonal_placebo",
    "quantization_survival_audit",
    "export_wsp_bundle",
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
    if name in (
        "delta_frobenius_norm",
        "fit_wsp_rank_k",
        "generate_orthogonal_placebo",
        "quantization_survival_audit",
        "export_wsp_bundle",
    ):
        from . import wsp

        return getattr(wsp, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
