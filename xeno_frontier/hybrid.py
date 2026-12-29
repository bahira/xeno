"""Hybrid architecture wrapper, isolated optional MoE layer, and inference backend parity gate.

Experimental architecture components (e.g., ``SparseTopKMoELayer``) are strictly
isolated and opt-in only. A zero-initialized residual gate guarantees exact
initial numerical parity (``max_abs_err == 0.0``) with the pretrained backbone.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Mapping, Sequence

from .eval_suite import evaluate_numerical_deviation
from .hardware import detect_cuda_runtime
from .spec import ALLOWED_INFERENCE_BACKENDS, HybridSpec


def inspect_architecture_capabilities(model_or_config: Any) -> dict[str, Any]:
    """Inspect a HF model or config object for attention, LoRA, MoE, and XENO backend fit."""
    cfg = model_or_config if isinstance(model_or_config, Mapping) else getattr(model_or_config, "config", None)
    if cfg is None:
        return {"model_type": "unknown", "compatible_backends": ["upstream"]}

    def _get(obj: Any, key: str, default: Any = None) -> Any:
        if isinstance(obj, Mapping):
            return obj.get(key, default)
        return getattr(obj, key, default)

    text_cfg = _get(cfg, "text_config", cfg)
    model_type = str(_get(cfg, "model_type", "unknown"))
    num_layers = int(_get(text_cfg, "num_hidden_layers", 0) or 0)
    num_heads = int(_get(text_cfg, "num_attention_heads", 0) or 0)
    num_kv_heads = int(_get(text_cfg, "num_key_value_heads", num_heads) or num_heads)
    layer_types = _get(text_cfg, "layer_types", None)
    if isinstance(layer_types, (list, tuple)) and layer_types:
        counts = Counter(str(x) for x in layer_types)
        layer_summary = {k: counts[k] for k in sorted(counts)}
    else:
        layer_summary = {}

    is_hybrid = len(layer_summary) > 1 or ("linear_attention" in layer_summary)
    is_gqa = num_heads > 0 and 0 < num_kv_heads < num_heads
    num_experts = int(
        _get(text_cfg, "num_experts", 0)
        or _get(text_cfg, "num_local_experts", 0)
        or 0
    )
    has_lora = False
    if not isinstance(model_or_config, Mapping) and hasattr(model_or_config, "named_parameters"):
        has_lora = any("lora_" in n for n, _ in model_or_config.named_parameters())

    compatible = ["upstream", "xeno_zipkv", "xeno_lastkv", "xeno_hkv_l4"]
    if is_hybrid:
        compatible.append("xeno_deltanet")
    cuda_info = detect_cuda_runtime()
    if cuda_info["cuda_available"]:
        compatible.append("xeno_cuda_auto")

    return {
        "model_type": model_type,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "is_gqa": is_gqa,
        "is_hybrid_attention": is_hybrid,
        "layer_types_summary": layer_summary,
        "native_moe": num_experts > 1,
        "num_experts": num_experts,
        "has_lora_adapters": has_lora,
        "compatible_backends": compatible,
    }


def build_sparse_topk_moe_layer(
    hidden_size: int,
    *,
    num_experts: int = 4,
    top_k: int = 2,
    intermediate_size: int | None = None,
) -> Any:
    """Create an isolated, opt-in SparseTopKMoELayer with zero-init residual gate."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    if num_experts < 2 or not (1 <= top_k <= num_experts):
        raise ValueError(f"invalid MoE config: num_experts={num_experts}, top_k={top_k}")
    ffn_dim = int(intermediate_size or (hidden_size * 2))

    class _ExpertMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w1 = nn.Linear(hidden_size, ffn_dim, bias=False)
            self.w2 = nn.Linear(ffn_dim, hidden_size, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.w2(F.silu(self.w1(x)))

    class SparseTopKMoELayer(nn.Module):
        """Isolated residual Top-K MoE layer; gate starts at 0.0 for exact baseline parity."""

        def __init__(self) -> None:
            super().__init__()
            self.hidden_size = hidden_size
            self.num_experts = num_experts
            self.top_k = top_k
            self.router = nn.Linear(hidden_size, num_experts, bias=False)
            self.experts = nn.ModuleList([_ExpertMLP() for _ in range(num_experts)])
            # Zero-init residual scale guarantees max_abs_err == 0.0 before training.
            self.residual_gate = nn.Parameter(torch.zeros(1))
            self.last_aux_loss: torch.Tensor | None = None

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            orig_shape = hidden_states.shape
            flat = hidden_states.reshape(-1, self.hidden_size)
            logits = self.router(flat)
            probs = F.softmax(logits, dim=-1)
            topk_vals, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
            topk_vals = topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp_min(1e-9)

            out = torch.zeros_like(flat)
            dispatch_counts = torch.zeros(self.num_experts, device=flat.device, dtype=flat.dtype)
            for e_idx, expert in enumerate(self.experts):
                mask = topk_idx == e_idx
                if not mask.any():
                    continue
                token_pos, slot_pos = mask.nonzero(as_tuple=True)
                dispatch_counts[e_idx] = token_pos.numel()
                expert_out = expert(flat[token_pos])
                weights = topk_vals[token_pos, slot_pos].unsqueeze(-1)
                out.index_add_(0, token_pos, expert_out * weights)

            # Standard Switch-style load-balancing auxiliary loss.
            frac = dispatch_counts / max(flat.shape[0] * self.top_k, 1)
            mean_prob = probs.mean(dim=0)
            self.last_aux_loss = float(self.num_experts) * (frac * mean_prob).sum()

            return (flat + self.residual_gate * out).reshape(orig_shape)

    return SparseTopKMoELayer()


class HybridBackboneWrapper:
    """Wraps a pretrained backbone + optional LoRA + optional isolated MoE + backend selector."""

    def __init__(
        self,
        model: Any,
        *,
        hybrid_spec: HybridSpec | None = None,
        layer_indices: Sequence[int] | None = None,
    ) -> None:
        self.model = model
        self.spec = hybrid_spec or HybridSpec()
        if self.spec.inference_backend not in ALLOWED_INFERENCE_BACKENDS:
            raise ValueError(f"unsupported backend: {self.spec.inference_backend!r}")
        self.capabilities = inspect_architecture_capabilities(model)
        self.moe_modules: dict[int, Any] = {}
        self._hook_handles: list[Any] = []
        self.active_backend = self._resolve_backend(self.spec.inference_backend)

        if self.spec.enable_experimental_moe:
            self._attach_isolated_moe(layer_indices or self.spec.moe_layer_indices)

    def _resolve_backend(self, requested: str) -> str:
        cuda_info = detect_cuda_runtime()
        if requested == "xeno_cuda_auto":
            return "xeno_cuda_auto" if cuda_info["cuda_available"] else "xeno_zipkv"
        return requested

    def _find_decoder_layers(self) -> list[Any]:
        cur = self.model
        for attr in ("base_model", "model"):
            if hasattr(cur, attr) and getattr(cur, attr) is not cur:
                nxt = getattr(cur, attr)
                if hasattr(nxt, "layers") or hasattr(nxt, "model"):
                    cur = nxt
        if hasattr(cur, "model") and hasattr(cur.model, "layers"):
            return list(cur.model.layers)
        if hasattr(cur, "layers"):
            return list(cur.layers)
        return []

    def _attach_isolated_moe(self, indices: Sequence[int]) -> None:
        layers = self._find_decoder_layers()
        if not layers:
            raise ValueError("could not locate transformer decoder layers for isolated MoE attachment")
        cfg = getattr(self.model, "config", None)
        hidden = int(getattr(getattr(cfg, "text_config", cfg), "hidden_size", 0) or 0)
        if hidden <= 0:
            raise ValueError("model config must expose positive hidden_size for MoE layer")
        target_indices = tuple(indices) if indices else (len(layers) - 1,)
        first_param = next(self.model.parameters())
        for idx in target_indices:
            if idx < 0 or idx >= len(layers):
                raise ValueError(f"MoE layer index {idx} out of range [0, {len(layers)})")
            moe = build_sparse_topk_moe_layer(
                hidden,
                num_experts=self.spec.num_experts,
                top_k=self.spec.top_k,
            ).to(device=first_param.device, dtype=first_param.dtype)
            self.moe_modules[idx] = moe

            def _make_hook(mod: Any):
                def _hook(_layer: Any, _inputs: Any, outputs: Any) -> Any:
                    if isinstance(outputs, tuple):
                        return (mod(outputs[0]),) + outputs[1:]
                    return mod(outputs)

                return _hook

            self._hook_handles.append(layers[idx].register_forward_hook(_make_hook(moe)))

    def remove_hooks(self) -> None:
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()

    def total_moe_aux_loss(self) -> Any:
        import torch

        losses = [m.last_aux_loss for m in self.moe_modules.values() if m.last_aux_loss is not None]
        if not losses:
            return torch.tensor(0.0)
        return sum(losses) / len(losses)

    def eval(self) -> "HybridBackboneWrapper":
        return self.train(False)

    def train(self, mode: bool = True) -> "HybridBackboneWrapper":
        self.model.train(mode)
        for mod in self.moe_modules.values():
            mod.train(mode)
        return self

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self.model(*args, **kwargs)


def verify_backend_parity(
    reference_model: Any,
    candidate_model: Any,
    tokenizer: Any,
    prompt: str = "Verify numerical parity between baseline and hybrid wrapper.",
    *,
    backend: str = "upstream",
    device: Any = None,
    max_abs_tol: float = 1e-2,
) -> dict[str, Any]:
    """Compare candidate forward logits against upstream reference backbone."""
    import torch

    if device is None:
        device = next(reference_model.parameters()).device
    enc = tokenizer(prompt, add_special_tokens=True, return_tensors="pt")
    enc = {k: v.to(device) for k, v in enc.items()}

    cuda_info = detect_cuda_runtime()
    if backend == "xeno_cuda_auto" and not cuda_info["cuda_available"]:
        return {
            "backend": backend,
            "status": "unverified_no_gpu",
            "passed": False,
            "reason": "CUDA runtime unavailable on this host",
        }

    reference_model.eval()
    candidate_model.eval()
    with torch.no_grad():
        ref_logits = reference_model(**enc).logits
        cand_out = candidate_model.forward(**enc) if hasattr(candidate_model, "forward") else candidate_model(**enc)
        cand_logits = cand_out.logits

    dev = evaluate_numerical_deviation(ref_logits, cand_logits)
    status = "verified_gpu" if cuda_info["cuda_available"] else "verified_cpu"
    return {
        "backend": backend,
        "status": status,
        "passed": dev["max_abs_err"] <= max_abs_tol,
        "max_abs_tol": max_abs_tol,
        **dev,
    }
