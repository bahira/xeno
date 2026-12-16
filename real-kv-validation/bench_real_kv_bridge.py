"""Real-model adjoint KV bridge: reuse a frozen Qwen2.5-0.5B (base) KV cache for
Qwen2.5-0.5B-Instruct queries with zero re-prefill of the target.

Protocol (all numbers measured, none synthetic):
  calibration text (wikitext, different from eval): prefill both models, fit one
  rectangular Procrustes adjoint per (layer, kv head) on the paired post-RoPE keys
  and, separately, on the paired values.
  eval text: prefill A once (frozen cache). B runs with every attention layer
  attending over A's K/V through the mapped queries; its own K/V are never used.
  baseline: B's own teacher-forced loss on the same eval tokens.
  negative control: bridges refitted on shuffled calibration pairs.

Reported: perplexity delta (bridged vs full target prefill), per-layer output
cosine vs B's own attention output, and the shuffled-anchor control.
"""
import argparse
import gc
import json
import sys

sys.path.insert(0, "xeno_py")

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import Qwen2Attention, apply_rotary_pos_emb

from xeno_py.kv_bridge import fit_kv_bridge

DEFAULT_A = "Qwen/Qwen2.5-0.5B"
DEFAULT_B = "Qwen/Qwen2.5-0.5B-Instruct"


def load_text():
    """Read the whole wikitext-2-raw-v1 validation split from the local HF cache."""
    import glob
    import os

    import pyarrow.parquet as pq

    pat = os.path.expanduser(
        "~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/"
        "wikitext-2-raw-v1/validation-00000-of-00001.parquet"
    )
    files = glob.glob(pat)
    if not files:
        raise SystemExit("wikitext parquet not found in the HF cache")
    table = pq.read_table(files[0], columns=["text"])
    return "".join(table.column("text").to_pylist())


def prefill(model, ids):
    """Run one prefill; return per-layer post-RoPE K/V as float32 numpy."""
    with torch.no_grad():
        out = model(ids, use_cache=True)
    cache = {}
    for layer, lay in enumerate(out.past_key_values.layers):
        cache[layer] = (
            lay.keys[0].float().numpy(),   # [kv_heads, T, head_dim]
            lay.values[0].float().numpy(),
        )
    return cache, out.logits[0].float()


def fit_bridges(cache_a, cache_b, shuffle=False):
    rng = np.random.default_rng(0)
    key_b, val_b = {}, {}
    for layer in cache_a:
        ka, va = cache_a[layer]
        kb, vb = cache_b[layer]
        key_b[layer], val_b[layer] = [], []
        for h in range(ka.shape[0]):
            anc_b = kb[h]
            if shuffle:
                anc_b = anc_b[rng.permutation(anc_b.shape[0])]
            key_b[layer].append(fit_kv_bridge(ka[h], anc_b))
            val_b[layer].append(fit_kv_bridge(va[h], vb[h]))
    return key_b, val_b


def _masked_softmax(scores):
    z = scores - scores.max(axis=-1, keepdims=True)
    w = np.exp(z)
    w /= w.sum(axis=-1, keepdims=True)
    return w


def make_bridged_forward(cache_a, key_bridges, val_bridges):
    """Patch Qwen2Attention.forward to attend over A's frozen cache."""

    def forward(self, hidden_states, position_embeddings, attention_mask,
                past_key_values=None, **kwargs):
        if past_key_values is not None:
            raise RuntimeError("bridged run expects use_cache=False")
        layer = self.layer_idx
        cfg = self.config
        n_heads = cfg.num_attention_heads
        n_kv = cfg.num_key_value_heads
        group = n_heads // n_kv
        shape = (*hidden_states.shape[:-1], -1, self.head_dim)

        q = self.q_proj(hidden_states).view(shape).transpose(1, 2)
        k = self.k_proj(hidden_states).view(shape).transpose(1, 2)
        cos, sin = position_embeddings
        q, _ = apply_rotary_pos_emb(q, k, cos, sin)
        q = q[0].float().numpy()  # [n_heads, T, head_dim]
        T = q.shape[1]

        mask = np.tril(np.ones((T, T), dtype=bool))
        outs = np.empty((T, n_heads, self.head_dim), dtype=np.float32)
        for h_kv in range(n_kv):
            k_a, v_a = cache_a[layer]
            k_a = k_a[h_kv]
            v_a = v_a[h_kv]
            kb = key_bridges[layer][h_kv]
            vb = val_bridges[layer][h_kv]
            for g in range(group):
                h_q = h_kv * group + g
                q_a = kb.adjoint_query(q[h_q])          # [T, d]
                scores = q_a @ k_a.T * self.scaling      # [T, T]
                scores = np.where(mask, scores, -np.inf)
                w = _masked_softmax(scores)
                out_a = w @ v_a                          # [T, d] in A value space
                outs[:, h_q] = vb_inverse(vb, out_a)
        attn_output = torch.from_numpy(outs).reshape(1, T, -1)
        return self.o_proj(attn_output.to(hidden_states.dtype)), None

    return forward


def vb_inverse(bridge, out_a):
    """Map an A-space vector back to B space (inverse of the fitted adjoint)."""
    inv_s = 1.0 / bridge.s if bridge.s > 0.0 else 1.0
    return ((out_a - bridge.mu_a) @ bridge.R) * inv_s + bridge.mu_b


def capture_attn_outputs(model, ids):
    """Baseline run capturing each attention layer's output (post o_proj)."""
    grabbed = {}

    def hook(mod, inp, out):
        grabbed[mod.layer_idx] = out[0].detach().float().numpy()[0]

    handles = [m.register_forward_hook(hook) for m in model.modules()
               if isinstance(m, Qwen2Attention)]
    with torch.no_grad():
        logits = model(ids, use_cache=False).logits[0].float()
    for h in handles:
        h.remove()
    return logits, grabbed


def loss_ppl(logits, ids):
    lg = np.asarray(logits.detach().cpu(), dtype=np.float64)[:-1]
    tgt = ids[0, 1:].numpy()
    lg = lg - lg.max(axis=-1, keepdims=True)
    logp = lg - np.log(np.exp(lg).sum(axis=-1, keepdims=True))
    nll = -logp[np.arange(tgt.shape[0]), tgt]
    return float(nll.mean()), float(np.exp(nll.mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-a", default=DEFAULT_A)
    ap.add_argument("--model-b", default=DEFAULT_B)
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default="real-kv-validation/results_kv_bridge_real.json")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    tok = AutoTokenizer.from_pretrained(args.model_a, local_files_only=True)
    text = load_text()
    cal_text = text[:8192]
    eval_text = text[8192:16384]
    cal_ids = tok(cal_text, return_tensors="pt").input_ids[:, : args.tokens]
    eval_ids = tok(eval_text, return_tensors="pt").input_ids[:, : args.tokens]
    print(f"cal tokens={cal_ids.shape[1]} eval tokens={eval_ids.shape[1]}", flush=True)

    def load(name):
        return AutoModelForCausalLM.from_pretrained(
            name, dtype=torch.float32, local_files_only=True,
            attn_implementation="sdpa")

    print("prefill A (calibration + eval)...", flush=True)
    a = load(args.model_a)
    cal_a, _ = prefill(a, cal_ids)
    eval_a, _ = prefill(a, eval_ids)
    del a
    gc.collect()

    print("prefill B (calibration)...", flush=True)
    b = load(args.model_b)
    cal_b, _ = prefill(b, cal_ids)
    del b
    gc.collect()

    print("fitting bridges...", flush=True)
    key_b, val_b = fit_bridges(cal_a, cal_b)
    key_bs, val_bs = fit_bridges(cal_a, cal_b, shuffle=True)

    b = load(args.model_b)
    print("baseline forward...", flush=True)
    base_logits, base_attn = capture_attn_outputs(b, eval_ids)
    base_loss, base_ppl = loss_ppl(base_logits, eval_ids)

    orig_forward = Qwen2Attention.forward
    Qwen2Attention.forward = make_bridged_forward(eval_a, key_b, val_b)
    try:
        print("bridged forward...", flush=True)
        bridged_logits, bridged_attn = capture_attn_outputs(b, eval_ids)
        br_loss, br_ppl = loss_ppl(bridged_logits, eval_ids)

        Qwen2Attention.forward = make_bridged_forward(eval_a, key_bs, val_bs)
        print("negative control forward...", flush=True)
        neg_logits, _ = capture_attn_outputs(b, eval_ids)
        neg_loss, neg_ppl = loss_ppl(neg_logits, eval_ids)
    finally:
        Qwen2Attention.forward = orig_forward

    def cos(a, b):
        a = a.ravel().astype(np.float64)
        b = b.ravel().astype(np.float64)
        return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))

    layer_cos = {int(l): cos(bridged_attn[l], base_attn[l]) for l in base_attn}
    top1 = int((bridged_logits.argmax(-1) == base_logits.argmax(-1)).sum())
    n_pos = int(bridged_logits.shape[0])
    result = {
        "model_a": args.model_a,
        "model_b": args.model_b,
        "tokens": int(eval_ids.shape[1]),
        "baseline_loss": base_loss,
        "baseline_ppl": base_ppl,
        "bridged_loss": br_loss,
        "bridged_ppl": br_ppl,
        "perplexity_delta_pct": 100.0 * (br_ppl - base_ppl) / base_ppl,
        "negative_control_ppl_shuffled_anchors": neg_ppl,
        "argmax_match_vs_baseline": f"{top1}/{n_pos}",
        "per_layer_attn_output_cosine": {str(k): round(v, 6) for k, v in layer_cos.items()},
        "mean_layer_cosine": round(float(np.mean(list(layer_cos.values()))), 6),
    }
    print(json.dumps(result, indent=2), flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
