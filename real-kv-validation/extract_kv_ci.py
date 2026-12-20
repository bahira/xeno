"""Extract real post-RoPE Q/K from Qwen2.5-0.5B on a long repo prompt (CI version).

No local cache assumption: the model downloads from the HF hub. We patch
torch.nn.functional.scaled_dot_product_attention and record the (q, k) tensors
it receives for one chosen layer, so the vectors are exactly what the model's
attention uses (RoPE applied, GQA repeated).

usage: python extract_kv_ci.py [layer] [seq_len] [out.npz]
writes: q: [S, Hq, D] float32, k: [S, Hkv, D] float32, v: [S, Hkv, D] float32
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
calls = {"n": 0}
orig = F.scaled_dot_product_attention

def patched(query, key, value, *a, **kw):
    if calls["n"] == LAYER:
        captured["q"] = query.detach().to(torch.float32).cpu()[0]  # [H, S, D]
        captured["k"] = key.detach().to(torch.float32).cpu()[0]
        captured["v"] = value.detach().to(torch.float32).cpu()[0]
    calls["n"] += 1
    return orig(query, key, value, *a, **kw)

F.scaled_dot_product_attention = patched
with torch.no_grad():
    model(ids)
F.scaled_dot_product_attention = orig

q = captured["q"].permute(1, 0, 2).numpy()  # [S, Hq, D]
k = captured["k"].permute(1, 0, 2).numpy()  # [S, Hkv, D]
v = captured["v"].permute(1, 0, 2).numpy()  # [S, Hkv, D]
np.savez(OUT, q=q.astype(np.float32), k=k.astype(np.float32), v=v.astype(np.float32))
print("wrote", OUT, q.shape, k.shape, v.shape, flush=True)
