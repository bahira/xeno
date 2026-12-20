"""Probe cheap K-only statistics as KV-cache eviction scores on real KV.

Motivation: xeno-kv features/07 proposes an exponent-norm policy (keep the
keys with the largest BF16 exponent), measured only on synthetic anchors
built to favor it. Our best policies (spear/tail/aging) need attention
statistics. If a statistic computable from K alone kept competitive mass,
an eviction hook would need no softmax capture at all.

Protocol = bench_spear_kv_evict.py: real Qwen2.5-0.5B post-RoPE Q,K
(kv_layer{0,12,23}.npz), causal split at half=1024, past view builds the
scores, future view scores retained attention mass at keep=128 (8x) and
keep=256 (4x). Local numpy on extracted data.

Policies: spear, tail (4.5*S + A_tail + R), decay85 (4.5*S + A_dec[0.85]),
oracle; cheap stats from K only: knorm (mean over kv-heads of L2 norm),
kabsmax (max abs), expnorm (max BF16 exponent, the xeno-kv feature 07
score), expnorm_win (expnorm + the same sink/recent protection as spear).

usage: python real-kv-validation/probe_cheap_stats.py
"""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LAYERS = ["kv_layer0.npz", "kv_layer12.npz", "kv_layer23.npz"]
KV_SINK = 4
RECENT_WIN = 40
TAIL = 64

POLS = ("spear", "tail", "decay85", "oracle", "knorm", "kabsmax", "expnorm", "expnorm_win")


def causal_attention_mean(q, k):
    S, Hq, D = q.shape
    Hk = k.shape[1]
    rep = Hq // Hk
    scale = 1.0 / np.sqrt(float(D))
    k_rep = np.repeat(k, rep, axis=1)
    mask = np.triu(np.full((S, S), -1e9, dtype=np.float32), k=1)
    att_sum = np.zeros((S, S), dtype=np.float64)
    for h in range(Hq):
        scores = (q[:, h, :] @ k_rep[:, h, :].T) * scale + mask
        scores -= scores.max(axis=1, keepdims=True)
        e = np.exp(scores)
        att_sum += e / e.sum(axis=1, keepdims=True)
    return (att_sum / Hq).astype(np.float64)


def retain_pct(scores, future, keep):
    idx = np.argpartition(-scores, keep - 1)[:keep]
    return 100.0 * float(future[idx].sum()) / float(future.sum())


def main():
    for keep in (128, 256):
        print(f"\n=== CHEAP-STAT PROBE keep={keep} ({1024/keep:.0f}x) ===")
        agg = {p: [] for p in POLS}
        for fname in LAYERS:
            d = np.load(os.path.join(HERE, fname))
            q, k = d["q"], d["k"]
            att = causal_attention_mean(q, k)
            half = att.shape[0] // 2
            past = att[:half, :half].mean(axis=0)
            future = att[half:, :half].mean(axis=0)
            A = (past / past.sum()) * half
            tail = att[half - TAIL:, :half].mean(axis=0)
            A_tail = (tail / tail.sum()) * half
            wv = np.arange(half)
            pw = (att[:half, :half] * (0.85 ** (half - 1 - wv))[None, :]).mean(axis=0)
            A_dec = (pw / pw.sum()) * half
            S = np.zeros(half)
            S[:KV_SINK] = 1.0
            R = np.zeros(half)
            R[half - RECENT_WIN:] = 1.0

            kh = k[:half].astype(np.float64)                    # [half, Hk, D]
            knorm = np.linalg.norm(kh, axis=2).mean(axis=1)
            kabsmax = np.abs(kh).max(axis=2).max(axis=1)
            # BF16 max exponent per (token, kv-head): bits 7..14 of the high u16
            u = k[:half].view(np.uint32) >> 16
            expo = ((u >> 7) & 0xFF).astype(np.float64)
            expnorm = expo.max(axis=2).max(axis=1)

            policies = {
                "spear": 4.5 * S + A + R,
                "tail": 4.5 * S + A_tail + R,
                "decay85": 4.5 * S + A_dec,
                "oracle": future,
                "knorm": knorm,
                "kabsmax": kabsmax,
                "expnorm": expnorm,
                "expnorm_win": 4.5 * S + expnorm / max(expnorm.max(), 1e-9) * half + R,
            }
            row = {p: retain_pct(sc, future, keep) for p, sc in policies.items()}
            for p, v in row.items():
                agg[p].append(v)
            print(f"  {fname:<14s} " + " ".join(f"{p} {row[p]:5.1f}" for p in POLS))
        means = {p: float(np.mean(v)) for p, v in agg.items()}
        print(f"  {'MEAN':<14s} " + " ".join(f"{p} {means[p]:5.1f}" for p in POLS))
        print(f"  tail-spear {means['tail'] - means['spear']:+.1f}  decay85-spear {means['decay85'] - means['spear']:+.1f}"
              f"  knorm-spear {means['knorm'] - means['spear']:+.1f}  expnorm-spear {means['expnorm'] - means['spear']:+.1f}"
              f"  expnorm_win-spear {means['expnorm_win'] - means['spear']:+.1f}  expnorm_win-tail {means['expnorm_win'] - means['tail']:+.1f}")


if __name__ == "__main__":
    main()
