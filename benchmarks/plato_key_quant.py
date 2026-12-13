"""Plato's Key on REAL hidden states: how much of a quantization gap can (R, s) explain?

Teacher = Qwen/Qwen2.5-0.5B-Instruct (float32, CPU).
Student = the same model with every nn.Linear weight quantized per output row to a
symmetric grid (2-bit = 4 levels, 4-bit = 16 levels) - a stand-in for IQ2/IQ4, not real
IQ2_XXS. Hidden states are collected on 16 short texts, then per layer we fit
    B ~= s * A @ R^T
by Procrustes (R = U Vt from SVD(B^T A), s = sum(S) / ||A||^2) on half the texts and
measure the held-out relative error ||B - pred|| / ||B|| for:
    (a) no alignment  (pred = A)
    (b) scale only    (pred = s0 A, s0 optimal for identity R)
    (c) full key      (pred = s A R^T)

Run: python benchmarks/plato_key_quant.py
"""
import copy
import os

import numpy as np
import torch
import torch.nn as nn

os.environ.setdefault("HF_HUB_OFFLINE", "1")
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
BITS = (2, 4)
MAX_LEN = 128

TEXTS = [
    "The quick brown fox jumps over the lazy dog. Pack my box with five dozen liquor jugs.",
    "Paris is the capital of France. The Eiffel Tower was completed in 1889 on the Champ de Mars.",
    "In distributed systems, consensus protocols such as Raft and Paxos keep replicas consistent despite crashes and network partitions.",
    "A matrix is orthogonal when R^T R equals the identity. The polar factor of a matrix is obtained from its singular value decomposition.",
    "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a",
    "Quantization maps continuous weights onto a small finite grid. Per-row scaling keeps the dynamic range of each output channel.",
    "The mitochondria generate most of the cell's ATP through oxidative phosphorylation across the inner membrane.",
    "Water boils at 100 degrees Celsius at standard atmospheric pressure, but at lower pressure it boils at a lower temperature.",
    "Transformers stack attention and feed-forward blocks. Residual connections carry the hidden state from layer to layer.",
    "The stock market fell sharply on Monday, then recovered most of its losses by the end of the week as investors digested the earnings reports.",
    "Gilgamesh, king of Uruk, set out with his friend Enkidu to slay Humbaba in the cedar forest of the gods.",
    "SELECT name, COUNT(*) FROM orders GROUP BY name ORDER BY 2 DESC LIMIT 10; -- top customers",
    "Gradient descent follows the negative gradient. Momentum accumulates past gradients, and Adam rescales each coordinate.",
    "The Pacific Ocean covers more area than all the land on Earth combined, and the Mariana Trench descends nearly eleven kilometers.",
    "Photosynthesis converts light, water and carbon dioxide into glucose and oxygen inside the chloroplast.",
    "A byte is eight bits, a kilobyte is a thousand bytes in decimal units but 1024 in binary units, which is why disk sizes look smaller than advertised.",
]


def quant_levels(bits: int, absmax: torch.Tensor) -> torch.Tensor:
    """Symmetric grid with 2**bits levels, extremes at +-absmax.

    bits=2 -> absmax * [-1, -1/3, 1/3, 1] (the requested 2-bit grid).
    """
    n = 2 ** bits
    k = torch.arange(n, dtype=absmax.dtype, device=absmax.device)
    return absmax * (2 * k + 1 - n) / (n - 1)   # [out, 1] * [n] -> [out, n]


@torch.no_grad()
def quantize_linears_(model: nn.Module, bits: int) -> int:
    """Quantize every Linear weight, per output row, in place. Returns the count."""
    n = 0
    for module in model.modules():
        if not isinstance(module, nn.Linear):
            continue
        w = module.weight.data
        absmax = w.abs().amax(dim=1, keepdim=True)              # [out, 1]
        levels = quant_levels(bits, absmax)                     # [out, 2**bits]
        idx = (w[:, :, None] - levels[:, None, :]).abs().argmin(dim=2)
        module.weight.data = torch.gather(levels, 1, idx)
        n += 1
    return n


@torch.no_grad()
def collect_hidden(model, tok, texts):
    """Return a list (per hidden-state index) of [tokens, d] float32 tensors."""
    layers = None
    chunks = None
    for text in texts:
        enc = tok(text, return_tensors="pt", truncation=True, max_length=MAX_LEN)
        out = model(**enc, output_hidden_states=True, use_cache=False)
        hs = [h[0].float() for h in out.hidden_states]          # drop batch
        chunks = hs if chunks is None else [torch.cat([c, h]) for c, h in zip(chunks, hs)]
        layers = len(hs)
    return chunks


def procrustes(A, B):
    """Fit R, s minimizing ||B - s A R^T||_F. A, B: [n, d] float64."""
    M = B.T @ A
    U, S, Vt = np.linalg.svd(M)
    R = U @ Vt
    s = float(S.sum() / (A * A).sum())
    return R, s


def rel_err(pred, B):
    return float(np.linalg.norm(B - pred) / np.linalg.norm(B))


def main():
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    teacher = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.float32, local_files_only=True)
    teacher.eval()

    texts = TEXTS
    n_tr = len(texts) // 2
    tr_texts, te_texts = texts[:n_tr], texts[n_tr:]

    print(f"model={MODEL_ID} layers={teacher.config.num_hidden_layers} "
          f"d={teacher.config.hidden_size} texts={len(texts)} (fit {n_tr} / eval {len(te_texts)})")

    A_tr = collect_hidden(teacher, tok, tr_texts)
    A_te = collect_hidden(teacher, tok, te_texts)

    results = {}
    for bits in BITS:
        student = copy.deepcopy(teacher)
        nq = quantize_linears_(student, bits)
        student.eval()
        B_tr = collect_hidden(student, tok, tr_texts)
        B_te = collect_hidden(student, tok, te_texts)
        del student

        rows = []
        for l in range(len(A_tr)):
            a_tr = A_tr[l].double().numpy()
            a_te = A_te[l].double().numpy()
            b_tr = B_tr[l].double().numpy()
            b_te = B_te[l].double().numpy()

            R, s = procrustes(a_tr, b_tr)
            s0 = float((b_tr * a_tr).sum() / (a_tr * a_tr).sum())

            rows.append({
                "layer": l,
                "err_none": rel_err(a_te, b_te),
                "err_scale": rel_err(s0 * a_te, b_te),
                "err_key": rel_err(s * a_te @ R.T, b_te),
                "s": s,
                "s0": s0,
                "orth": float(np.linalg.norm(R.T @ R - np.eye(R.shape[0]))),
            })
        results[bits] = rows
        del B_tr, B_te

    for bits in BITS:
        rows = results[bits]
        print(f"\n### {bits}-bit student ({2**bits} levels) - held-out relative error")
        print("| layer | none | scale | key | s | s0 | orth(R) |")
        print("|---:|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            print(f"| {r['layer']} | {r['err_none']:.5f} | {r['err_scale']:.5f} | "
                  f"{r['err_key']:.5f} | {r['s']:.4f} | {r['s0']:.4f} | {r['orth']:.2e} |")

    print("\n### Summary (mean over layers)")
    print("| student | none | scale | key | key vs none |")
    print("|---|---:|---:|---:|---:|")
    for bits in BITS:
        rows = results[bits][1:]  # skip embedding layer (identical by construction)
        m = {k: float(np.mean([r[k] for r in rows]))
             for k in ("err_none", "err_scale", "err_key")}
        print(f"| {bits}-bit | {m['err_none']:.5f} | {m['err_scale']:.5f} | "
              f"{m['err_key']:.5f} | {100 * (1 - m['err_key'] / m['err_none']):+.1f}% |")


if __name__ == "__main__":
    main()
