"""Validated, dependency-light model specification for XENO-FRONTIER."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math
from typing import Any, Mapping

ALLOWED_OBJECTIVES = frozenset({"general", "general-v0.2", "general-v0.3"})
ALLOWED_PRECISIONS = frozenset({"auto", "bf16", "fp16", "fp32"})
ALLOWED_INFERENCE_BACKENDS = frozenset(
    {
        "upstream",
        "xeno_zipkv",
        "xeno_deltanet",
        "xeno_lastkv",
        "xeno_hkv_l4",
        "xeno_cuda_auto",
    }
)
SUPPORTED_ARCH_SUFFIXES = ("ForCausalLM", "ForConditionalGeneration")


@dataclass(frozen=True)
class BackboneSpec:
    model_id: str
    revision: str | None = None
    trust_remote_code: bool = False
    expected_architectures: tuple[str, ...] = ("ForCausalLM",)

    def __post_init__(self) -> None:
        if not self.model_id or not self.model_id.strip():
            raise ValueError("backbone.model_id must be non-empty")
        if self.trust_remote_code:
            raise ValueError("trust_remote_code is disabled by default; review model code explicitly")
        if not self.expected_architectures:
            raise ValueError("backbone.expected_architectures must be non-empty")


KV_FORBIDDEN_MODULE_SUBSTRINGS: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "qkv_proj",
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_qkv",
    "indexer",
)
KV_INVARIANT_DEFAULT_MODULES: tuple[str, ...] = (
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def is_kv_invariant_module(name: str) -> bool:
    """Return False if a module name targets attention Q/K/V or KV indexer projections."""
    low = name.lower()
    return not any(tok in low for tok in KV_FORBIDDEN_MODULE_SUBSTRINGS)


@dataclass(frozen=True)
class AdapterSpec:
    method: str = "lora"
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    kv_invariant: bool = False

    def __post_init__(self) -> None:
        if self.method not in {"lora", "none"}:
            raise ValueError("adapter.method must be 'lora' or 'none'")
        if self.rank < 1 or self.alpha < 1:
            raise ValueError("adapter rank and alpha must be positive")
        if not 0 <= self.dropout < 1:
            raise ValueError("adapter.dropout must be in [0, 1)")
        if self.method == "lora" and not self.target_modules:
            raise ValueError("LoRA requires target modules")
        if self.kv_invariant and self.method == "lora":
            forbidden = [m for m in self.target_modules if not is_kv_invariant_module(m)]
            if forbidden:
                raise ValueError(
                    f"kv_invariant LoRA forbids Q/K/V/indexer modules: {forbidden}"
                )


@dataclass(frozen=True)
class TrainingSpec:
    output_dir: str = "runs/xeno-frontier"
    sequence_length: int = 4096
    micro_batch_size: int = 1
    gradient_accumulation_steps: int = 16
    learning_rate: float = 2e-5
    warmup_ratio: float = 0.03
    max_steps: int = 1000
    eval_steps: int = 50
    val_ratio: float = 0.1
    logging_steps: int = 10
    save_steps: int = 100
    assistant_only_loss: bool = True
    kv_cluster_weight: float = 0.0
    seed: int = 42
    bf16: bool = True
    fp16: bool = False
    precision: str = "auto"
    gradient_checkpointing: bool = True
    resume_from_checkpoint: str | None = None
    export_merged: bool = False

    def __post_init__(self) -> None:
        for key in (
            "sequence_length",
            "micro_batch_size",
            "gradient_accumulation_steps",
            "max_steps",
            "eval_steps",
            "logging_steps",
            "save_steps",
        ):
            if getattr(self, key) < 1:
                raise ValueError(f"training.{key} must be >= 1")
        if self.learning_rate <= 0 or not 0 <= self.warmup_ratio < 1:
            raise ValueError("invalid learning rate or warmup ratio")
        if not 0.0 <= self.val_ratio < 0.5:
            raise ValueError("training.val_ratio must be in [0.0, 0.5)")
        if not math.isfinite(self.kv_cluster_weight) or self.kv_cluster_weight < 0.0:
            raise ValueError("training.kv_cluster_weight must be finite and >= 0.0")
        if self.precision not in ALLOWED_PRECISIONS:
            raise ValueError(
                f"training.precision must be one of {sorted(ALLOWED_PRECISIONS)}, got {self.precision!r}"
            )
        if self.bf16 and self.fp16:
            raise ValueError("training.bf16 and training.fp16 cannot both be True")


@dataclass(frozen=True)
class DistillationSpec:
    enabled: bool = False
    teacher_model_id: str | None = None
    teacher_revision: str | None = None
    temperature: float = 2.0
    alpha_kd: float = 0.5
    alpha_ce: float = 0.5

    def __post_init__(self) -> None:
        if self.temperature <= 0:
            raise ValueError("distillation.temperature must be > 0")
        if self.alpha_kd < 0 or self.alpha_ce < 0:
            raise ValueError("distillation loss weights must be >= 0")
        if self.alpha_kd + self.alpha_ce <= 0:
            raise ValueError("distillation alpha_kd + alpha_ce must be > 0")
        if self.enabled and (not self.teacher_model_id or not self.teacher_model_id.strip()):
            raise ValueError("distillation.teacher_model_id is required when distillation is enabled")


@dataclass(frozen=True)
class HybridSpec:
    inference_backend: str = "upstream"
    enable_experimental_moe: bool = False
    num_experts: int = 4
    top_k: int = 2
    moe_layer_indices: tuple[int, ...] = ()
    require_parity_check: bool = True

    def __post_init__(self) -> None:
        if self.inference_backend not in ALLOWED_INFERENCE_BACKENDS:
            raise ValueError(
                f"hybrid.inference_backend must be one of {sorted(ALLOWED_INFERENCE_BACKENDS)}, "
                f"got {self.inference_backend!r}"
            )
        if self.num_experts < 2:
            raise ValueError("hybrid.num_experts must be >= 2")
        if not 1 <= self.top_k <= self.num_experts:
            raise ValueError("hybrid.top_k must satisfy 1 <= top_k <= num_experts")
        if any(idx < 0 for idx in self.moe_layer_indices):
            raise ValueError("hybrid.moe_layer_indices must contain non-negative indices")


@dataclass(frozen=True)
class XenoFrontierSpec:
    name: str
    objective: str
    backbone: BackboneSpec
    adapter: AdapterSpec = field(default_factory=AdapterSpec)
    training: TrainingSpec = field(default_factory=TrainingSpec)
    distillation: DistillationSpec = field(default_factory=DistillationSpec)
    hybrid: HybridSpec = field(default_factory=HybridSpec)
    xeno_features: Mapping[str, bool] = field(
        default_factory=lambda: {
            "lossless_weight_archive": True,
            "integrity_receipts": True,
            "custom_cuda_kernels": False,
            "custom_attention": False,
        }
    )

    def __post_init__(self) -> None:
        if self.objective not in ALLOWED_OBJECTIVES:
            raise ValueError(
                f"objective must be one of {sorted(ALLOWED_OBJECTIVES)}, got {self.objective!r}"
            )
        if self.xeno_features.get("custom_attention"):
            raise ValueError("custom attention must remain disabled until parity tests pass")


def from_mapping(data: Mapping[str, Any]) -> XenoFrontierSpec:
    try:
        backbone_data = dict(data["backbone"])
        if "expected_architectures" in backbone_data and not isinstance(
            backbone_data["expected_architectures"], tuple
        ):
            backbone_data["expected_architectures"] = tuple(backbone_data["expected_architectures"])
        backbone = BackboneSpec(**backbone_data)
        adapter_data = dict(data.get("adapter", {}))
        if adapter_data.get("kv_invariant") and "target_modules" not in adapter_data:
            adapter_data["target_modules"] = KV_INVARIANT_DEFAULT_MODULES
        elif "target_modules" in adapter_data and not isinstance(adapter_data["target_modules"], tuple):
            adapter_data["target_modules"] = tuple(adapter_data["target_modules"])
        distill_data = dict(data.get("distillation", {}))
        hybrid_data = dict(data.get("hybrid", {}))
        if "moe_layer_indices" in hybrid_data and not isinstance(
            hybrid_data["moe_layer_indices"], tuple
        ):
            hybrid_data["moe_layer_indices"] = tuple(int(x) for x in hybrid_data["moe_layer_indices"])
        return XenoFrontierSpec(
            name=data.get("name", "XENO-FRONTIER"),
            objective=data.get("objective", "general"),
            backbone=backbone,
            adapter=AdapterSpec(**adapter_data),
            training=TrainingSpec(**data.get("training", {})),
            distillation=DistillationSpec(**distill_data),
            hybrid=HybridSpec(**hybrid_data),
            xeno_features=dict(data.get("xeno_features", {})),
        )
    except KeyError as exc:
        raise ValueError(f"missing required config key: {exc.args[0]}") from exc


def inspect_hf_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize a Hugging Face config dict.

    Supports both flat causal LM configs (*ForCausalLM) and multimodal/hybrid
    wrapper configs (*ForConditionalGeneration) whose LM dimensions live under
    ``config["text_config"]``.
    """
    architectures = config.get("architectures") or []
    if not architectures or not any(
        suffix in item for item in architectures for suffix in SUPPORTED_ARCH_SUFFIXES
    ):
        raise ValueError(
            "checkpoint must declare a supported causal/conditional-generation LM architecture"
        )

    nested_text = config.get("text_config")
    has_root_dims = all(
        isinstance(config.get(k), int) and config.get(k) > 0
        for k in ("hidden_size", "num_hidden_layers", "vocab_size")
    )
    if has_root_dims:
        lm_cfg: Mapping[str, Any] = config
        config_source = "root"
    elif isinstance(nested_text, Mapping):
        lm_cfg = nested_text
        config_source = "text_config"
    else:
        lm_cfg = config
        config_source = "root"

    hidden, layers, vocab = (
        lm_cfg.get(k) for k in ("hidden_size", "num_hidden_layers", "vocab_size")
    )
    if not all(isinstance(x, int) and x > 0 for x in (hidden, layers, vocab)):
        raise ValueError(
            "config must expose positive hidden_size, num_hidden_layers and vocab_size "
            "(at root or under text_config)"
        )

    raw_layer_types = lm_cfg.get("layer_types")
    if isinstance(raw_layer_types, (list, tuple)) and raw_layer_types:
        counts = Counter(str(item) for item in raw_layer_types)
        layer_types_summary = {k: counts[k] for k in sorted(counts)}
    else:
        layer_types_summary = {}

    return {
        "architectures": list(architectures),
        "model_type": config.get("model_type", "unknown"),
        "config_source": config_source,
        "hidden_size": hidden,
        "num_hidden_layers": layers,
        "vocab_size": vocab,
        "max_position_embeddings": lm_cfg.get("max_position_embeddings"),
        "layer_types_summary": layer_types_summary,
        "is_hybrid_attention": len(layer_types_summary) > 1,
        "attention_implementation": "upstream",
        "xeno_custom_attention_enabled": False,
    }
