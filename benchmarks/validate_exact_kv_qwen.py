#!/usr/bin/env python3
"""Real-model CPU validation of XenoExactKVHead on Qwen2.5-0.5B.

Replaces the last-token attention output of every layer with the exact
two-pass thermal-window attention computed by ``XenoExactKVHead`` over the
layer's full past K/V cache (optionally with the private FWHT rotation), then
measures end-to-end argmax drift against the unmodified HuggingFace greedy
decode. Also reports per-head output error vs exact PyTorch softmax attention
and the fraction of cached vectors that survive the thermal window.

Run:
    python benchmarks/validate_exact_kv_qwen.py --local-only
    python benchmarks/validate_exact_kv_qwen.py --local-only --ortho-seed 12345
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "xeno_py"))

if os.name == "nt" and os.path.isdir(r"C:\ProgramData\mingw64\mingw64\bin"):
    os.add_dll_directory(r"C:\ProgramData\mingw64\mingw64\bin")

from xeno_py.exact_kv import XenoExactKVHead  # noqa: E402

PROMPT = (
    "In statistical mechanics the partition function encodes how probability distributes "
    "across high-dimensional energy landscapes. An autoregressive language model stores "
    "key-value vectors for every past token, and exact pruning discards only vectors that "
    "cannot influence the softmax beyond a certified thermal cutoff. Attention heads live "
    "on manifolds of very different intrinsic dimensionality: some act as positional routers, "
    "others track semantic entities over long spans. A correct pruning engine must therefore "
    "certify its bounds per query instead of trusting a global heuristic. "
)


class ExactKVReplacement:
    """Forward hook that overwrites the last query's attention output with XenoExactKVHead."""

    def __init__(self, ortho_seed=0, delta_cut=28.0):
        self.ortho_seed = ortho_seed
        self.delta_cut = delta_cut
        self.handles = []
        self.max_abs = []
        self.cos = []
        self.survived = 0
        self.total = 0
        self.attend_calls = 0
        self.attend_seconds = 0.0

    def attach(self, model):
        for layer in model.model.layers:
            self.handles.append(
                layer.self_attn.register_forward_hook(self._hook, with_kwargs=True)
            )
        return self

    def detach(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def _hook(self, module, args, kwargs, output):
        hidden = kwargs.get("hidden_states", args[0] if args else None)
        pos_emb = kwargs.get("position_embeddings", args[1] if len(args) > 1 else None)
        # transformers renamed the cache argument twice: past_key_value -> past_key_values -> cache
        cache = kwargs.get("cache") or kwargs.get("past_key_values") or kwargs.get("past_key_value")
        if cache is None:
            for a in args:
                if hasattr(a, "layers") or hasattr(a, "key_cache"):
                    cache = a
                    break
        if cache is None or hidden is None or pos_emb is None:
            return output
        layer = cache.layers[module.layer_idx] if hasattr(cache, "layers") else None
        if layer is not None:
            keys, values = layer.keys[0], layer.values[0]  # [n_kv, T, hd]
        else:
            keys = cache.key_cache[module.layer_idx][0]
            values = cache.value_cache[module.layer_idx][0]
        if keys.shape[1] < 2:
            return output

        hd = module.head_dim
        n_q = module.config.num_attention_heads
        n_kv = module.config.num_key_value_heads
        group = n_q // n_kv

        q = module.q_proj(hidden[:, -1:]).view(1, 1, n_q, hd).transpose(1, 2)
        cos, sin = pos_emb
        q, _ = apply_rotary_pos_emb(q, q, cos[:, -1:], sin[:, -1:])

        k_np = keys.float().numpy()
        v_np = values.float().numpy()
        out = np.empty((n_q, hd), dtype=np.float32)
        t0 = time.perf_counter()
        for kv in range(n_kv):
            kh = XenoExactKVHead(k_np[kv], v_np[kv], ortho_seed=self.ortho_seed)
            try:
                for g in range(group):
                    h = kv * group + g
                    qv = q[0, h, 0].float().numpy()
                    out[h], st = kh.attend(qv, delta_cut=self.delta_cut, return_stats=True)
                    self.survived += int(st["surviving_vecs"])
                    self.total += int(keys.shape[1])
                    self.attend_calls += 1
            finally:
                kh.close()
        self.attend_seconds += time.perf_counter() - t0

        # Error vs exact PyTorch softmax attention for the same query/token.
        scale = module.scaling
        q_last = q[0, :, 0].float()  # [n_q, hd]
        k_rep = keys.float().repeat_interleave(group, 0)
        v_rep = values.float().repeat_interleave(group, 0)
        scores = torch.matmul(k_rep, q_last.unsqueeze(-1)).squeeze(-1)  # [n_q, T]
        probs = torch.softmax(scores * scale, dim=-1)
        ref = torch.matmul(probs.unsqueeze(1), v_rep).squeeze(1)
        ref_np = ref.numpy()
        diff = np.abs(out - ref_np)
        self.max_abs.append(float(diff.max()))
        denom = np.linalg.norm(out, axis=1) * np.linalg.norm(ref_np, axis=1) + 1e-30
        self.cos.append(float(((out * ref_np).sum(1) / denom).min()))

        out_t = torch.from_numpy(out).view(1, n_q, 1, hd).transpose(1, 2).reshape(1, 1, -1)
        out_t = module.o_proj(out_t.to(output[0].dtype))
        new_out = output[0].clone()
        new_out[:, -1:, :] = out_t
        return (new_out,) + tuple(output[1:])


@torch.no_grad()
def baseline_greedy(model, ids, steps):
    out = model(ids)
    toks = [int(out.logits[0, -1].argmax())]
    past = out.past_key_values
    for _ in range(steps - 1):
        out = model(torch.tensor([[toks[-1]]]), past_key_values=past)
        past = out.past_key_values
        toks.append(int(out.logits[0, -1].argmax()))
    return toks


@torch.no_grad()
def xeno_greedy(model, ids, steps):
    out = model(ids)
    toks = [int(out.logits[0, -1].argmax())]
    past = out.past_key_values
    for _ in range(steps - 1):
        out = model(torch.tensor([[toks[-1]]]), past_key_values=past)
        past = out.past_key_values
        toks.append(int(out.logits[0, -1].argmax()))
    return toks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--local-only", action="store_true")
    ap.add_argument("--prompt-tokens", type=int, default=256)
    ap.add_argument("--decode-steps", type=int, default=8)
    ap.add_argument("--ortho-seed", type=int, default=0)
    ap.add_argument("--delta-cut", type=float, default=28.0)
    cfg = ap.parse_args()

    import transformers
    print(f"transformers={transformers.__version__} torch={torch.__version__}")
    torch.set_grad_enabled(False)
    kw = dict(local_files_only=cfg.local_only)
    tok = AutoTokenizer.from_pretrained(cfg.model, **kw)
    model = AutoModelForCausalLM.from_pretrained(cfg.model, dtype=torch.float32, **kw).eval()
    ids = tok(PROMPT, return_tensors="pt").input_ids[:, : cfg.prompt_tokens]
    print(f"model={cfg.model} prompt_tokens={ids.shape[1]} ortho_seed={cfg.ortho_seed}")

    t0 = time.perf_counter()
    base = baseline_greedy(model, ids, cfg.decode_steps)
    t_base = time.perf_counter() - t0

    repl = ExactKVReplacement(ortho_seed=cfg.ortho_seed, delta_cut=cfg.delta_cut).attach(model)
    try:
        t0 = time.perf_counter()
        got = xeno_greedy(model, ids, cfg.decode_steps)
        t_xeno = time.perf_counter() - t0
    finally:
        repl.detach()

    drift = sum(1 for a, b in zip(base, got) if a != b)
    if repl.attend_calls == 0:
        raise RuntimeError(
            "the attention hook never fired: the HF attention/cache call convention changed, "
            "fix ExactKVReplacement._hook before trusting any drift number"
        )
    print(f"baseline tokens : {base}")
    print(f"xeno tokens     : {got}")
    print(f"argmax drift    : {drift}/{cfg.decode_steps}")
    print(f"max|attn out|   : {max(repl.max_abs):.3e}  (per-call worst case)")
    print(f"min cosine      : {min(repl.cos):.9f}")
    print(f"surviving/T     : {repl.survived}/{repl.total} = {100.0 * repl.survived / max(repl.total, 1):.2f}%")
    print(f"attend calls    : {repl.attend_calls} in {repl.attend_seconds:.2f}s")
    print(f"wall baseline   : {t_base:.2f}s   wall xeno: {t_xeno:.2f}s")
    assert max(repl.max_abs) < 1e-3, "attention output diverges from exact softmax"
    assert min(repl.cos) > 0.999, "attention output is not aligned with exact softmax"


if __name__ == "__main__":
    main()
