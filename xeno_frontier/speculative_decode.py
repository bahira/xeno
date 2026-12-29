"""Exact speculative tree decoding bridged to dflash_tree.py + omega_decode.py (MIT).

Supports:
- ``speculative_verify_step``: exact greedy or modified rejection verification
  over a ``DraftTree`` plus optional ``omega`` top-1 integer margin certificate.
- ``EarlyExitSelfSpeculator``: drafts ``K`` tokens using only the first
  ``draft_layers`` layers of a single transformer (e.g., 12/24 of Qwen2.5-0.5B),
  then verifies all ``K`` tokens in one full target forward pass — guaranteed
  100% token-for-token identical to standard full-depth greedy decoding.
- ``PairSpeculativeDecoder``: cross-size drafter/target decoding (e.g.,
  ``Qwen3-0.6B -> Qwen3-8B/32B`` or ``Qwen3.5-0.8B -> Qwen3.5-35B-A3B``) with
  tokenizer compatibility check via ``verify_drafter_target_binding``.
"""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from .omega_decode import certify_logits_topk

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_dflash_tree() -> Any:
    """Load ``xeno_py/xeno_py/dflash_tree.py`` safely on Windows & POSIX.

    Bypasses ``xeno_py/__init__.py`` (which pulls POSIX-only ``fcntl`` via
    ``hkv_tier.py``) without touching ``xeno_py/``.
    """
    pkg_dir = REPO_ROOT / "xeno_py" / "xeno_py"
    pkg_name = "_xeno_dflash_direct"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(pkg_dir)]
        sys.modules[pkg_name] = pkg

    def _load(sub: str, path: Path) -> Any:
        full = f"{pkg_name}.{sub}"
        if full in sys.modules:
            return sys.modules[full]
        spec = importlib.util.spec_from_file_location(full, str(path))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Could not load {path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full] = mod
        spec.loader.exec_module(mod)
        return mod

    _load("hybrid_state", pkg_dir / "hybrid_state.py")
    if (pkg_dir / "fwht.py").is_file():
        try:
            _load("fwht", pkg_dir / "fwht.py")
        except Exception:
            pass
    return _load("dflash_tree", pkg_dir / "dflash_tree.py")


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(np.clip(x, -80.0, 0.0))
    return e / (np.sum(e, axis=-1, keepdims=True) + 1e-12)


def speculative_verify_step(
    root_token_id: int,
    draft_ids: Sequence[int],
    draft_probs: Sequence[float],
    target_logits: np.ndarray,
    *,
    mode: str = "greedy",
    rng: np.random.Generator | None = None,
    omega_certify: bool = True,
) -> dict[str, Any]:
    """Verify a linear draft chain against target logits via ``dflash_tree``.

    ``target_logits`` has shape ``[1 + len(draft_ids), V]``: row ``0`` predicts
    the token after ``root_token_id``, row ``i`` predicts the token after
    ``draft_ids[i-1]``.
    """
    dflash = load_dflash_tree()
    cand_ids = [int(root_token_id)] + [int(t) for t in draft_ids]
    cand_probs = [1.0] + [float(p) for p in draft_probs]
    k_total = len(cand_ids)
    logits = np.asarray(target_logits, dtype=np.float64)
    if logits.ndim != 2 or logits.shape[0] != k_total:
        raise ValueError(f"Expected target_logits [{k_total}, V], got {logits.shape}")

    tree = dflash.build_dynamic_tree(cand_ids, cand_probs, k=k_total)
    if mode == "greedy":
        emitted, accepted_path = dflash.verify_tree_greedy(tree, logits)
    elif mode == "rejection":
        probs = _softmax_rows(logits)
        emitted, accepted_path = dflash.verify_tree_rejection(tree, probs, rng=rng)
    else:
        raise ValueError(f"Unsupported mode {mode!r}; expected 'greedy' or 'rejection'")

    omega_cert = None
    if omega_certify:
        omega_cert = certify_logits_topk(logits[0], k=1, scale_bits=12, slack_bits=0)

    draft_len = len(draft_ids)
    accepted_drafts = max(0, len(accepted_path) - 1)
    return {
        "emitted_tokens": [int(t) for t in emitted],
        "accepted_path": [int(i) for i in accepted_path],
        "accepted_count": int(accepted_drafts),
        "draft_len": int(draft_len),
        "acceptance_rate": (float(accepted_drafts) / float(draft_len)) if draft_len > 0 else 1.0,
        "omega_cert": omega_cert,
    }


def _extract_causal_lm_parts(model: Any) -> tuple[Any, Any, Any, Any]:
    """Return ``(embed_tokens, layers, norm, lm_head)`` for Qwen2/Qwen3/Llama-style CausalLMs."""
    if not hasattr(model, "model") or not hasattr(model, "lm_head"):
        raise ValueError("Model must expose .model and .lm_head")
    inner = model.model
    return inner.embed_tokens, inner.layers, inner.norm, model.lm_head


def _forward_early_exit(
    model: Any,
    input_ids: torch.Tensor,
    n_layers: int,
) -> torch.Tensor:
    """Run only the first ``n_layers`` decoder blocks + norm + lm_head (no KV cache)."""
    embed, layers, norm, lm_head = _extract_causal_lm_parts(model)
    total_layers = len(layers)
    n_use = max(1, min(int(n_layers), total_layers))
    hidden = embed(input_ids)
    bsz, seqlen = input_ids.shape
    device = input_ids.device
    position_ids = torch.arange(seqlen, device=device).unsqueeze(0).expand(bsz, seqlen)
    rotary = getattr(model.model, "rotary_emb", None)
    position_embeddings = rotary(hidden, position_ids) if rotary is not None else None

    # Build strict causal mask [B, 1, S, S] (0 on allowed, -inf on masked) when needed.
    causal_bool = torch.triu(
        torch.ones((seqlen, seqlen), device=device, dtype=torch.bool), diagonal=1
    )
    causal_mask = torch.zeros((bsz, 1, seqlen, seqlen), device=device, dtype=hidden.dtype)
    causal_mask.masked_fill_(causal_bool.unsqueeze(0).unsqueeze(0), float("-inf"))

    for i in range(n_use):
        layer = layers[i]
        kwargs: dict[str, Any] = {
            "attention_mask": causal_mask,
            "position_ids": position_ids,
        }
        if position_embeddings is not None:
            kwargs["position_embeddings"] = position_embeddings
        out = layer(hidden, **kwargs)
        hidden = out[0] if isinstance(out, tuple) else out

    hidden = norm(hidden)
    return lm_head(hidden[:, -1:, :])


class EarlyExitSelfSpeculator:
    """Exact self-speculative greedy decoding (early-exit draft -> full target verify)."""

    def __init__(self, model: Any, draft_layers: int = 12) -> None:
        self.model = model
        self.draft_layers = int(draft_layers)

    @torch.no_grad()
    def generate_exact(
        self,
        prompt_ids: torch.Tensor,
        *,
        max_new_tokens: int = 16,
        draft_k: int = 4,
        omega_certify: bool = True,
    ) -> dict[str, Any]:
        """Generate ``max_new_tokens`` with exact greedy target equivalence."""
        if prompt_ids.ndim != 2 or prompt_ids.shape[0] != 1:
            raise ValueError(f"Expected prompt_ids [1, S], got {tuple(prompt_ids.shape)}")
        seq = prompt_ids.clone()
        generated: list[int] = []
        total_drafted = 0
        total_accepted = 0
        target_steps = 0
        omega_certs_ok = 0
        omega_certs_total = 0

        while len(generated) < max_new_tokens:
            k_step = min(int(draft_k), max_new_tokens - len(generated))
            # 1. Draft k_step tokens using early-exit layers.
            draft_seq = seq
            draft_ids: list[int] = []
            draft_probs: list[float] = []
            for _ in range(k_step):
                d_logits = _forward_early_exit(self.model, draft_seq, self.draft_layers)[0, -1].float()
                d_probs = torch.softmax(d_logits, dim=-1)
                tok = int(torch.argmax(d_probs).item())
                draft_ids.append(tok)
                draft_probs.append(float(d_probs[tok].item()))
                draft_seq = torch.cat(
                    [draft_seq, torch.tensor([[tok]], dtype=seq.dtype, device=seq.device)], dim=1
                )

            # 2. ONE full target forward pass verifies all k_step draft tokens + 1 bonus token.
            t_out = self.model(input_ids=draft_seq, use_cache=False)
            # Slice logits predicting tokens after [root, d_1, ..., d_{k_step}].
            start = seq.shape[1] - 1
            t_logits = t_out.logits[0, start : start + 1 + k_step].float().cpu().numpy()
            target_steps += 1

            res = speculative_verify_step(
                int(seq[0, -1].item()),
                draft_ids,
                draft_probs,
                t_logits,
                mode="greedy",
                omega_certify=omega_certify,
            )
            if omega_certify and res["omega_cert"] is not None:
                omega_certs_total += 1
                if res["omega_cert"]["verified"]:
                    omega_certs_ok += 1

            total_drafted += res["draft_len"]
            total_accepted += res["accepted_count"]
            emitted = res["emitted_tokens"][: max_new_tokens - len(generated)]
            generated.extend(emitted)
            seq = torch.cat(
                [seq, torch.tensor([emitted], dtype=seq.dtype, device=seq.device)], dim=1
            )

        return {
            "generated_ids": generated,
            "tokens_generated": len(generated),
            "target_forward_passes": target_steps,
            "tokens_per_target_pass": round(len(generated) / float(max(1, target_steps)), 4),
            "draft_tokens_proposed": total_drafted,
            "draft_tokens_accepted": total_accepted,
            "acceptance_rate": round(total_accepted / float(max(1, total_drafted)), 4),
            "omega_certs_verified": omega_certs_ok,
            "omega_certs_total": omega_certs_total,
        }


class PairSpeculativeDecoder:
    """Cross-size drafter/target exact speculative decoding (e.g. 0.6B -> 8B/32B)."""

    def __init__(self, draft_model: Any, target_model: Any) -> None:
        self.draft_model = draft_model
        self.target_model = target_model

    def verify_binding(self, draft_vocab_size: int, target_vocab_size: int) -> dict[str, Any]:
        """Verify vocab compatibility between drafter and target."""
        ok = int(draft_vocab_size) == int(target_vocab_size)
        return {
            "compatible": ok,
            "draft_vocab_size": int(draft_vocab_size),
            "target_vocab_size": int(target_vocab_size),
        }

    @torch.no_grad()
    def generate_exact(
        self,
        prompt_ids: torch.Tensor,
        *,
        max_new_tokens: int = 16,
        draft_k: int = 4,
        omega_certify: bool = True,
    ) -> dict[str, Any]:
        dv = int(getattr(self.draft_model.config, "vocab_size", 0))
        tv = int(getattr(self.target_model.config, "vocab_size", 0))
        if dv and tv and dv != tv:
            raise ValueError(f"Tokenizer/vocab mismatch: drafter={dv} vs target={tv}")
        seq = prompt_ids.clone()
        generated: list[int] = []
        total_drafted = 0
        total_accepted = 0
        target_steps = 0
        omega_certs_ok = 0
        omega_certs_total = 0

        while len(generated) < max_new_tokens:
            k_step = min(int(draft_k), max_new_tokens - len(generated))
            draft_seq = seq
            draft_ids: list[int] = []
            draft_probs: list[float] = []
            for _ in range(k_step):
                d_logits = self.draft_model(input_ids=draft_seq, use_cache=False).logits[0, -1].float()
                d_probs = torch.softmax(d_logits, dim=-1)
                tok = int(torch.argmax(d_probs).item())
                draft_ids.append(tok)
                draft_probs.append(float(d_probs[tok].item()))
                draft_seq = torch.cat(
                    [draft_seq, torch.tensor([[tok]], dtype=seq.dtype, device=seq.device)], dim=1
                )

            t_out = self.target_model(input_ids=draft_seq, use_cache=False)
            start = seq.shape[1] - 1
            t_logits = t_out.logits[0, start : start + 1 + k_step].float().cpu().numpy()
            target_steps += 1
            res = speculative_verify_step(
                int(seq[0, -1].item()),
                draft_ids,
                draft_probs,
                t_logits,
                mode="greedy",
                omega_certify=omega_certify,
            )
            if omega_certify and res["omega_cert"] is not None:
                omega_certs_total += 1
                if res["omega_cert"]["verified"]:
                    omega_certs_ok += 1
            total_drafted += res["draft_len"]
            total_accepted += res["accepted_count"]
            emitted = res["emitted_tokens"][: max_new_tokens - len(generated)]
            generated.extend(emitted)
            seq = torch.cat(
                [seq, torch.tensor([emitted], dtype=seq.dtype, device=seq.device)], dim=1
            )

        return {
            "generated_ids": generated,
            "tokens_generated": len(generated),
            "target_forward_passes": target_steps,
            "tokens_per_target_pass": round(len(generated) / float(max(1, target_steps)), 4),
            "draft_tokens_proposed": total_drafted,
            "draft_tokens_accepted": total_accepted,
            "acceptance_rate": round(total_accepted / float(max(1, total_drafted)), 4),
            "omega_certs_verified": omega_certs_ok,
            "omega_certs_total": omega_certs_total,
        }
