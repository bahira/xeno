"""Validated, dependency-light model specification for XENO-FRONTIER."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Mapping

@dataclass(frozen=True)
class BackboneSpec:
    model_id: str
    revision: str | None = None
    trust_remote_code: bool = False
    expected_architectures: tuple[str, ...] = ("ForCausalLM",)
    def __post_init__(self):
        if not self.model_id or not self.model_id.strip():
            raise ValueError("backbone.model_id must be non-empty")
        if self.trust_remote_code:
            raise ValueError("trust_remote_code is disabled by default; review model code explicitly")

@dataclass(frozen=True)
class AdapterSpec:
    method: str = "lora"
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    def __post_init__(self):
        if self.method not in {"lora", "none"}:
            raise ValueError("adapter.method must be 'lora' or 'none'")
        if self.rank < 1 or self.alpha < 1:
            raise ValueError("adapter rank and alpha must be positive")
        if not 0 <= self.dropout < 1:
            raise ValueError("adapter.dropout must be in [0, 1)")
        if self.method == "lora" and not self.target_modules:
            raise ValueError("LoRA requires target modules")

@dataclass(frozen=True)
class TrainingSpec:
    output_dir: str = "runs/xeno-frontier"
    sequence_length: int = 4096
    micro_batch_size: int = 1
    gradient_accumulation_steps: int = 16
    learning_rate: float = 2e-5
    warmup_ratio: float = 0.03
    max_steps: int = 1000
    seed: int = 42
    bf16: bool = True
    gradient_checkpointing: bool = True
    def __post_init__(self):
        for key in ("sequence_length", "micro_batch_size", "gradient_accumulation_steps", "max_steps"):
            if getattr(self, key) < 1:
                raise ValueError(f"training.{key} must be >= 1")
        if self.learning_rate <= 0 or not 0 <= self.warmup_ratio < 1:
            raise ValueError("invalid learning rate or warmup ratio")

@dataclass(frozen=True)
class XenoFrontierSpec:
    name: str
    objective: str
    backbone: BackboneSpec
    adapter: AdapterSpec = field(default_factory=AdapterSpec)
    training: TrainingSpec = field(default_factory=TrainingSpec)
    xeno_features: Mapping[str, bool] = field(default_factory=lambda: {
        "lossless_weight_archive": True, "integrity_receipts": True,
        "custom_cuda_kernels": False, "custom_attention": False})
    def __post_init__(self):
        if self.objective != "general":
            raise ValueError("v0.1 foundation supports the general-model objective")
        if self.xeno_features.get("custom_attention"):
            raise ValueError("custom attention must remain disabled until parity tests pass")

def from_mapping(data: Mapping[str, Any]) -> XenoFrontierSpec:
    try:
        backbone = BackboneSpec(**data["backbone"])
        adapter_data = dict(data.get("adapter", {}))
        if "target_modules" in adapter_data:
            adapter_data["target_modules"] = tuple(adapter_data["target_modules"])
        return XenoFrontierSpec(
            name=data.get("name", "XENO-FRONTIER"),
            objective=data.get("objective", "general"),
            backbone=backbone, adapter=AdapterSpec(**adapter_data),
            training=TrainingSpec(**data.get("training", {})),
            xeno_features=data.get("xeno_features", {}))
    except KeyError as exc:
        raise ValueError(f"missing required config key: {exc.args[0]}") from exc

def inspect_hf_config(config: Mapping[str, Any]) -> dict[str, Any]:
    architectures = config.get("architectures") or []
    if not architectures or not any("ForCausalLM" in item for item in architectures):
        raise ValueError("checkpoint must declare a causal language-model architecture")
    hidden, layers, vocab = (config.get(k) for k in ("hidden_size", "num_hidden_layers", "vocab_size"))
    if not all(isinstance(x, int) and x > 0 for x in (hidden, layers, vocab)):
        raise ValueError("config must expose positive hidden_size, num_hidden_layers and vocab_size")
    return {"architectures": list(architectures), "model_type": config.get("model_type", "unknown"),
            "hidden_size": hidden, "num_hidden_layers": layers, "vocab_size": vocab,
            "max_position_embeddings": config.get("max_position_embeddings"),
            "attention_implementation": "upstream", "xeno_custom_attention_enabled": False}
