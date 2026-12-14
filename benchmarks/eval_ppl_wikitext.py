"""Perplexity of a HF causal LM on a plain text file, chunked exactly like
llama.cpp's llama-perplexity (non-overlapping windows of --ctx tokens, each
scored with cross-entropy over the whole window after a warm-up).

Used by the equal-quality comparison (#6): XENO is lossless, so its PPL equals
the fp32 model's PPL by construction (memcmp == 0), while GGUF Q4_K_M is an
approximation - the fair axis is PPL vs file size.

Usage: python eval_ppl_wikitext.py <model_id_or_path> <text_file> [ctx] [chunks]
"""
import math
import os
import sys

import torch
import torch.nn.functional as Fn
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = sys.argv[1]
TEXT_FILE = sys.argv[2]
CTX = int(sys.argv[3]) if len(sys.argv) > 3 else 512
MAX_CHUNKS = int(sys.argv[4]) if len(sys.argv) > 4 else 10**9
# CI has no HF cache: allow the download there (HF_LOCAL_ONLY=1 keeps it offline).
LOCAL_ONLY = os.environ.get("HF_LOCAL_ONLY") == "1"

tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=LOCAL_ONLY)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, dtype=torch.float32, local_files_only=LOCAL_ONLY).eval()

text = open(TEXT_FILE, encoding="utf-8").read()
ids = tok(text, return_tensors="pt").input_ids[0]
n_chunks = min(len(ids) // CTX, MAX_CHUNKS)
print(f"model={MODEL} tokens={len(ids)} ctx={CTX} chunks={n_chunks}", flush=True)

total_nll, total_tok = 0.0, 0
with torch.no_grad():
    for i in range(n_chunks):
        chunk = ids[i * CTX:(i + 1) * CTX].unsqueeze(0)
        lg = model(chunk).logits[0, :-1].float()
        # Same convention as llama.cpp: score every predicted token in the window.
        nll = Fn.cross_entropy(lg, chunk[0, 1:], reduction="sum").item()
        total_nll += nll
        total_tok += CTX - 1
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{n_chunks} ppl-so-far={math.exp(total_nll / total_tok):.4f}", flush=True)

print(f"FINAL ppl={math.exp(total_nll / total_tok):.4f} tokens={total_tok}", flush=True)
