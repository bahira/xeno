"""Validated, dependency-light model specification for XENO-FRONTIER."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math
from typing import Any, Mapping

ALLOWED_OBJECTIVES = frozenset({"general", "general-v0.2"})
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
MOE_FORBIDDEN_MODULE_SUBSTRINGS: tuple[str, ...] = (
    "router",
    "moe_gate",
    "moe.gate",
    "ffn_gate_inp",
    "exp_probs_b",
    "routed_expert",
    "ffn_gate_exps",
    "ffn_up_exps",
    "ffn_down_exps",
    "mlp.experts",
    "moe.experts",
    ".experts.",
)
DS41_WO_B_MODULES: tuple[str, ...] = ("wo_b",)
MOE_SHARED_DOWN_MODULES: tuple[str, ...] = ("shared_expert.down_proj",)


def is_kv_invariant_module(name: str) -> bool:
    """Return False if a module name targets attention Q/K/V or KV indexer projections."""
    low = name.lower()
    return not any(tok in low for tok in KV_FORBIDDEN_MODULE_SUBSTRINGS)


def is_moe_routing_invariant_module(name: str) -> bool:
    """Return False if a module name targets an MoE router/gate or routed expert projection.

    Dense SwiGLU ``gate_proj``, attention output projections (``o_proj``, ``wo_b``,
    ``attn_output_b``), and always-active shared experts (``shared_expert.*``,
    ``shared_experts.*``, ``ffn_*_shexp``) remain routing-invariant and return True.
    """
    low = name.lower().strip()
    if any(tok in low for tok in MOE_FORBIDDEN_MODULE_SUBSTRINGS):
        return False
    stripped = low[:-7] if low.endswith(".weight") else low
    parts = [p for p in stripped.split(".") if p]
    if "experts" in parts:
        return False
    if parts and parts[-1] == "gate":
        return False
    return True


@dataclass(frozen=True)
class AdapterSpec:
    method: str = "lora"
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    kv_invariant: bool = False
    moe_invariant: bool = False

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
        if self.moe_invariant and self.method == "lora":
            forbidden_moe = [
                m for m in self.target_modules if not is_moe_routing_invariant_module(m)
            ]
            if forbidden_moe:
                raise ValueError(
                    f"moe_invariant LoRA forbids router/routed-expert modules: {forbidden_moe}"
                )

    @classmethod
    def from_preset(cls, preset: str, **overrides: Any) -> "AdapterSpec":
        """Build a validated AdapterSpec from a named preset."""
        return adapter_preset(preset, **overrides)


ADAPTER_PRESETS: dict[str, dict[str, Any]] = {
    "kv_invariant": {
        "method": "lora",
        "rank": 16,
        "alpha": 32,
        "dropout": 0.05,
        "target_modules": KV_INVARIANT_DEFAULT_MODULES,
        "kv_invariant": True,
        "moe_invariant": False,
    },
    "ds41_wo_b": {
        "method": "lora",
        "rank": 2,
        "alpha": 2,
        "dropout": 0.0,
        "target_modules": DS41_WO_B_MODULES,
        "kv_invariant": True,
        "moe_invariant": True,
    },
    "moe_shared_down": {
        "method": "lora",
        "rank": 4,
        "alpha": 4,
        "dropout": 0.0,
        "target_modules": MOE_SHARED_DOWN_MODULES,
        "kv_invariant": True,
        "moe_invariant": True,
    },
}


def adapter_preset(preset: str, **overrides: Any) -> AdapterSpec:
    """Return a validated AdapterSpec for ``'kv_invariant'``, ``'ds41_wo_b'``, or ``'moe_shared_down'``."""
    key = preset.strip().lower()
    if key not in ADAPTER_PRESETS:
        raise ValueError(
            f"unknown adapter preset {preset!r}; expected one of {sorted(ADAPTER_PRESETS)}"
        )
    params = dict(ADAPTER_PRESETS[key])
    params.update(overrides)
    if "target_modules" in params and not isinstance(params["target_modules"], tuple):
        params["target_modules"] = tuple(params["target_modules"])
    return AdapterSpec(**params)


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
    gradient_checkpointing: bool = True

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


@dataclass(frozen=True)
class XenoFrontierSpec:
    name: str
    objective: str
    backbone: BackboneSpec
    adapter: AdapterSpec = field(default_factory=AdapterSpec)
    training: TrainingSpec = field(default_factory=TrainingSpec)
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
        preset_name = adapter_data.pop("preset", None)
        if preset_name is not None:
            adapter = adapter_preset(str(preset_name), **adapter_data)
        else:
            if adapter_data.get("kv_invariant") and "target_modules" not in adapter_data:
                adapter_data["target_modules"] = KV_INVARIANT_DEFAULT_MODULES
            elif "target_modules" in adapter_data and not isinstance(
                adapter_data["target_modules"], tuple
            ):
                adapter_data["target_modules"] = tuple(adapter_data["target_modules"])
            adapter = AdapterSpec(**adapter_data)
        return XenoFrontierSpec(
            name=data.get("name", "XENO-FRONTIER"),
            objective=data.get("objective", "general"),
            backbone=backbone,
            adapter=adapter,
            training=TrainingSpec(**data.get("training", {})),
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
