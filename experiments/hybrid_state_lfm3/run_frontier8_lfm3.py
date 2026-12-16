"""Frontier #8 on the real LFM3-1.7B: exact thermal-window pruning vs full
softmax on the attention layers, plus v7 lossless size ratio on conv states.

Measured (real model, real wikitext text, short context):
  - per-head attention top-1 match and output cosine, pruned vs full softmax
  - LM argmax drift and CE / perplexity: pruned forward vs full forward
  - v7 lossless compression ratio of the conv/SSM state (memcmp-exact check)

The pruned output really replaces the attention output in the second forward,
so the reported drift is end-to-end, not a per-layer statistic.
"""
import argparse
import glob
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "xeno_py"))

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "LiquidAI/LFM3-1.7B"


def load_text():
    import pyarrow.parquet as pq

    pat = os.path.expanduser(
        "~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/"
        "wikitext-2-raw-v1/validation-00000-of-00001.parquet"
    )
    files = glob.glob(pat)
    if files:
        return "".join(pq.read_table(files[0], columns=["text"]).column("text").to_pylist())
    from datasets import load_dataset

    return "\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")["text"])


def ce_ppl(logits, ids):
    lg = logits[:-1].detach().cpu().double().numpy()
    tgt = ids[0, 1:].numpy()
    lg = lg - lg.max(axis=-1, keepdims=True)
    logp = lg - np.log(np.exp(lg).sum(axis=-1, keepdims=True))
    nll = -logp[np.arange(tgt.shape[0]), tgt]
    return float(nll.mean()), float(np.exp(nll.mean()))


def softmax_weights(k, q, scale):
    z = (k.astype(np.float64) @ np.asarray(q, dtype=np.float64)) * scale
    z -= z.max()
    w = np.exp(z)
    return w / w.sum()


def _gate(attn, hidden_states):
    """Sigmoid per-head output gate; the attribute is `gate_proj` in some
    transformers versions and `g_proj` in others."""
    proj = getattr(attn, "gate_proj", None) or attn.g_proj
    return torch.sigmoid(proj(hidden_states)).unsqueeze(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--delta-cut", type=float, default=28.0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", default="experiments/hybrid_state_lfm3/results_frontier8_lfm3.json")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    from transformers.models.lfm3 import modeling_lfm3 as m
    from xeno_py import v7
    from xeno_py.exact_kv import XenoExactKVHead

    tok = AutoTokenizer.from_pretrained(args.model)
    ids = tok(load_text(), return_tensors="pt").input_ids[:, : args.tokens]
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float32, attn_implementation="eager")
    model.eval()
    cfg = model.config
    T = int(ids.shape[1])
    n_attn = sum(t != "conv" for t in cfg.layer_types)
    print(f"tokens={T} layers={cfg.num_hidden_layers} attention_layers={n_attn}", flush=True)

    # --- full forward + conv-state capture --------------------------------------
    conv_states, handles = {}, []
    for mod in model.modules():
        if isinstance(mod, m.Lfm3ShortConv):
            def hook(mod_, args_, kwargs_, out_, L=mod.conv_kernel_size, layer=mod.layer_idx):
                hs = args_[0] if args_ else kwargs_["hidden_states"]
                conv_states[layer] = hs[0][-L:, :].contiguous()  # last L tokens, full hidden
            handles.append(mod.register_forward_hook(hook, with_kwargs=True))
    with torch.no_grad():
        full_logits = model(ids).logits[0].float()
    for h in handles:
        h.remove()
    full_ce, full_ppl = ce_ppl(full_logits, ids)

    # --- pruned forward: each head's attention output comes from the exact
    # thermal-window engine; stats are pooled per layer ---------------------------
    stats = {}
    orig_forward = m.Lfm3Attention.forward

    def forward(self, hidden_states, position_embeddings, attention_mask,
                past_key_values=None, **kwargs):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        q = self.q_norm(self.q_proj(hidden_states).view(*hidden_shape)).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden_states).view(*hidden_shape)).transpose(1, 2)
        v = self.v_proj(hidden_states).view(*hidden_shape).transpose(1, 2)
        cos, sin = position_embeddings
        q, k = m.apply_rotary_pos_emb(q, k, cos, sin)
        if past_key_values is not None:
            k, v = past_key_values.update(k, v, self.layer_idx)
        if self.sliding_window is not None:
            # sliding-window layers keep the exact model path: the pruning engine
            # implements full causal attention, not the window mask.
            interface = m.ALL_ATTENTION_FUNCTIONS.get_interface(
                self.config._attn_implementation, m.eager_attention_forward)
            attn_output = interface(self, q, k, v, attention_mask, dropout=0.0,
                                    scaling=self.scaling, sliding_window=self.sliding_window)[0]
            gate = _gate(self, hidden_states)
            attn_output = (attn_output * gate).reshape(*input_shape, -1).contiguous()
            return self.o_proj(attn_output), None
        group = q.shape[1] // k.shape[1]
        q_np = q[0].float().numpy()
        out = np.empty_like(q_np)
        s = stats.setdefault(self.layer_idx, {"heads": 0, "top1": 0, "cos": 0.0,
                                              "surviving": 0, "dense": 0})
        for h in range(q_np.shape[0]):
            k_np = k[0, h // group].float().numpy()
            v_np = v[0, h // group].float().numpy()
            for t in range(q_np.shape[1]):
                kt, vt = k_np[: t + 1], v_np[: t + 1]
                with XenoExactKVHead(kt, vt) as head:
                    pruned, st = head.attend(q_np[h, t], scale=self.scaling,
                                            delta_cut=args.delta_cut, return_stats=True)
                w = softmax_weights(kt, q_np[h, t], self.scaling)
                ref = w @ vt.astype(np.float64)
                out[h, t] = pruned
                s["heads"] += 1
                s["top1"] += int(int(np.argmax(w)) == int(st["best_idx"]))
                s["cos"] += float(ref @ pruned / max(np.linalg.norm(ref) * np.linalg.norm(pruned), 1e-12))
                s["surviving"] += int(st.get("surviving_vecs") or 0)
                s["dense"] += int(st.get("vecs_evaluated") or 0)
        out_t = np.transpose(out, (1, 0, 2))  # [T, H, D] like eager attention output
        attn_output = torch.from_numpy(out_t).unsqueeze(0).to(hidden_states.dtype)
        gate = _gate(self, hidden_states)  # [B, T, H, 1]
        attn_output = (attn_output * gate).reshape(*input_shape, -1).contiguous()
        return self.o_proj(attn_output), None

    m.Lfm3Attention.forward = forward
    try:
        with torch.no_grad():
            pruned_logits = model(ids).logits[0].float()
    finally:
        m.Lfm3Attention.forward = orig_forward
    pruned_ce, pruned_ppl = ce_ppl(pruned_logits, ids)
    argmax_match = int((pruned_logits.argmax(-1) == full_logits.argmax(-1)).sum())
    n_pos = int(pruned_logits.shape[0])

    # --- v7 on the conv state ----------------------------------------------------
    ratio = {}
    for layer, st in conv_states.items():
        u16 = (st.numpy().view(np.uint32) >> np.uint32(16)).astype(np.uint16).ravel()
        payload, off = v7.compress_bf16(u16)
        back = v7.decompress_bf16(payload, off, u16.size)
        ratio[f"layer{layer}"] = {
            "orig_bytes": int(u16.nbytes),
            "v7_bytes": int(len(payload)),
            "ratio_pct": round(100.0 * len(payload) / u16.nbytes, 2),
            "lossless": bool(np.array_equal(back, u16)),
        }

    summary = {
        "model": args.model,
        "tokens": T,
        "delta_cut": args.delta_cut,
        "full_ce": full_ce,
        "full_ppl": full_ppl,
        "pruned_ce": pruned_ce,
        "pruned_ppl": pruned_ppl,
        "lm_argmax_match": f"{argmax_match}/{n_pos}",
        "attention_layers_measured": sorted(stats),
        "attention_prune": {
            str(l): {
                "heads": s["heads"],
                "top1_match": f"{s['top1']}/{s['heads']}",
                "mean_cos": round(s["cos"] / max(s["heads"], 1), 6),
                "surviving_vecs": s["surviving"],
                "dense_evals": s["dense"],
            } for l, s in sorted(stats.items())
        },
        "conv_state_v7": ratio,
        "not_measured": [
            "perplexity over a long context: 64 tokens only, one text slice",
            "sliding-window layers were left untouched (their window mask is not"
            " reproduced by the pruning engine), so only full-attention layers are pruned",
        ],
    }
    print(json.dumps(summary, indent=2), flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
