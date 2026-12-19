"""XENO_Q6 bit-allocation audit on real Qwen2.5-0.5B BF16 tensors.

Compares, at an equal 6-bit budget:
  A. XENO_Q6 as shipped: 4-bit exponent code (Top-15 LUT) + sign + 1 mantissa bit
     (mantissa reconstructed at 1.25 / 1.5 - usecases/xeno_q6q8/xeno_q6q8.h)
  B. variant:           3-bit exponent code (Top-8 LUT)  + sign + 2 mantissa bits
  C. reference:         6-bit signed int with a per-block scale (block 32)

Metric: relative L2 error ||w - w_hat|| / ||w||, plus the escape fraction.
Ported from the brainlab finding "XENO_Q6 is not a Q6" - re-measured here.
"""
import glob
import os

import numpy as np
import torch
from safetensors import safe_open

SNAP = glob.glob(os.path.expanduser(
    "~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/*"))[0]
WANT = ["model.embed_tokens.weight", "model.layers.4.self_attn.q_proj.weight",
        "model.layers.4.mlp.gate_proj.weight", "model.layers.12.mlp.down_proj.weight",
        "lm_head.weight"]


def bf16_to_f32(u):
    return (u.astype(np.uint32) << 16).view(np.float32)


def top_lut(exp, k):
    vals, counts = np.unique(exp, return_counts=True)
    order = np.argsort(-counts, kind="stable")[:k]
    return set(vals[order].tolist())


def xeno_q6(u, k_exp, n_mant):
    """k_exp-bit exponent LUT + sign + n_mant mantissa bits, midpoint reconstruction."""
    e = (u >> 7) & 0xFF
    s = (u >> 15) & 1
    lut = top_lut(e[e > 0], (1 << k_exp) - 1)
    known = np.isin(e, list(lut))
    m_true = (u & 0x7F).astype(np.float64) / 128.0       # fraction of the bf16 mantissa
    levels = (np.arange(1 << n_mant) + 0.5) / (1 << n_mant)
    k = np.clip((m_true * (1 << n_mant)).astype(int), 0, (1 << n_mant) - 1)
    m_rec = levels[k]
    w = bf16_to_f32(u).astype(np.float64)
    w_hat = np.where(known & (e > 0), np.sign(w) * (1.0 + m_rec) * (2.0 ** (e.astype(int) - 127)), 0.0)
    return w, w_hat, 1.0 - known.mean()


def per_block(u, bits=6, block=32):
    w = bf16_to_f32(u).astype(np.float64)
    n = (len(w) // block) * block
    wb = w[:n].reshape(-1, block)
    scale = np.abs(wb).max(axis=1, keepdims=True) / (2 ** (bits - 1) - 1)
    scale[scale == 0] = 1
    q = np.clip(np.round(wb / scale), -(2 ** (bits - 1)), 2 ** (bits - 1) - 1)
    return w[:n], (q * scale).reshape(-1)


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(a))


def main():
    rows = {}
    for f in sorted(glob.glob(SNAP + "/*.safetensors")):
        with safe_open(f, framework="pt") as h:
            for name in h.keys():
                if name not in WANT:
                    continue
                t = h.get_tensor(name)
                if t.dtype != torch.bfloat16 or t.numel() < 4096:
                    continue
                u = t.reshape(-1).view(torch.int16).numpy().view(np.uint16)
                w, a, esc_a = xeno_q6(u, 4, 1)
                _, b, esc_b = xeno_q6(u, 3, 2)
                wc, c = per_block(u)
                rows[name] = (rel(w, a), rel(w, b), rel(w, c), esc_a, esc_b)
    print(f"{'tensor':42s} {'Q6 4e1m':>9s} {'3e2m':>9s} {'blk6':>9s} {'esc15':>6s} {'esc7':>6s}")
    for k, (a, b, c, ea, eb) in rows.items():
        print(f"{k:42s} {a:9.2%} {b:9.2%} {c:9.2%} {ea:6.2%} {eb:6.2%}")
    if rows:
        m = np.mean(list(rows.values()), axis=0)
        print(f"{'MEAN':42s} {m[0]:9.2%} {m[1]:9.2%} {m[2]:9.2%} {m[3]:6.2%} {m[4]:6.2%}")


if __name__ == "__main__":
    main()
