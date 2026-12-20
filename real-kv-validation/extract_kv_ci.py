"""Extract real post-RoPE Q/K from Qwen2.5-0.5B on a long repo prompt (CI version).

No local cache assumption: the model downloads from the HF hub. We patch
torch.nn.functional.scaled_dot_product_attention and record the (q, k) tensors
it receives for one chosen layer, so the vectors are exactly what the model's
attention uses (RoPE applied, GQA repeated).

usage: python extract_kv_ci.py [layer] [seq_len] [out.npz]
writes: q: [S, Hq, D] float32, k: [S, Hkv, D] float32
"""
import sys
import glob
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
LAYER = int(sys.argv[1]) if len(sys.argv) > 1 else 12
SEQ = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
OUT = sys.argv[3] if len(sys.argv) > 3 else "kv_layer%d.npz" % LAYER

torch.set_num_threads(2)
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
model.eval()

chunks = []
for pat in ["docs/*.md", "shor-cpu/*.md", "README.md"]:
    for f in sorted(glob.glob(pat)):
        try:
            with open(f, "r", encoding="utf-8", errors="ignore") as fh:
                chunks.append(fh.read())
        except OSError:
            pass
text = "\n\n".join(chunks)
ids = tok(text, return_tensors="pt", truncation=True, max_length=SEQ)["input_ids"]
S = ids.shape[1]
print("seq", S, "layer", LAYER, flush=True)

captured = {}
orig = F.scaled_dot_product_attention

def spy(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, **kw):
    captured.setdefault("q", []).append(q.detach().float().cpu().numpy())
    captured.setdefault("k", []).append(k.detach().float().cpu().numpy())
    return orig(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p,
                is_causal=is_causal, **kw)

F.scaled_dot_product_attention = spy
with torch.no_grad():
    model(ids)
F.scaled_dot_product_attention = orig

# the calls come layer by layer: keep the LAYER-th block of captures
n_layers = model.config.num_hidden_layers
per_layer = len(captured["q"]) // n_layers
qs = captured["q"][LAYER * per_layer:(LAYER + 1) * per_layer]
ks = captured["k"][LAYER * per_layer:(LAYER + 1) * per_layer]
# concat the captured blocks per tensor (one capture per attention call in the layer)
q = np.concatenate([x.reshape(-1, x.shape[-2], x.shape[-1]) for x in qs], axis=0)
k = np.concatenate([x.reshape(-1, x.shape[-2], x.shape[-1]) for x in ks], axis=0)
np.savez(OUT, q=q.astype(np.float32), k=k.astype(np.float32))
print("wrote", OUT, q.shape, k.shape, flush=True)
