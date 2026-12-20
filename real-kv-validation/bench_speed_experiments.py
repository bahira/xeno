"""Speed experiments 1, 4 and 6 on real Qwen2.5-0.5B q/k (the local npz has no v).

Protocol (same as bench_spear_kv_fidelity.py): prefix = first half of the
sequence (the past), future queries = second half, used for scoring only -
strictly causal, zero leakage. Metrics are on the keys/attention:
  - retained future mass = fraction of the future queries' attention mass that
    lands on the kept keys (sums to 1 per head over the whole prefix),
  - top-k recall = fraction of the exact top-k tokens that a compressed index
    would open.

  1. shared cross-head pool: one global slot pool (per-head scores normalized
     to a mass) vs the fixed per-head budget of KEEP slots. If head
     heterogeneity is exploitable the pool beats the fixed budget on mean
     retained mass and lifts the worst head.
  4. index compression by softmax pooling: blocks of g keys pooled into one
     key (mean / norm-softmax-weighted / exact-max), top-(k/g) blocks opened,
     recall and mass measured against the exact top-k.
  6. tail warm-up inside an online decode loop with eviction: prefill half,
     then decode the second half token by token, evicting to KEEP per head
     with the spear / tail / h2o scores; tail must beat spear online to be
     worth a llama.cpp hook.

Usage: python real-kv-validation/bench_speed_experiments.py [dir-with-npz] [1|4|6]
"""
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = sys.argv[1] if len(sys.argv) > 1 else HERE
WHICH = sys.argv[2] if len(sys.argv) > 2 else "146"
LAYERS = ["kv_layer0.npz", "kv_layer12.npz", "kv_layer23.npz"]
KV_SINK, RECENT_WIN, TAIL_TOKENS = 4, 40, 64
KEEP = 128


def load(fname):
    d = np.load(os.path.join(SRC, fname))
    q, k = d["q"], d["k"]
    return q, np.repeat(k, q.shape[1] // k.shape[1], axis=1)


def softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def views(q, k):
    """Past-view attention probabilities [H, half, half] (causal) and future
    view [H, nq, half] (all prefix visible), plus the fixed Sbin/R vectors."""
    S, H, D = q.shape
    half = S // 2
    scale = 1.0 / np.sqrt(D)
    mask = np.triu(np.full((half, half), -1e9, dtype=np.float32), 1)
    pp = np.empty((H, half, half), np.float32)
    pf = np.empty((H, S - half, half), np.float32)
    for h in range(H):
        pp[h] = softmax((q[:half, h] @ k[:half, h].T) * scale + mask)
        pf[h] = softmax((q[half:, h] @ k[:half, h].T) * scale)
    sbin = np.zeros(half)
    sbin[:KV_SINK] = 1.0
    rec = np.zeros(half)
    rec[half - RECENT_WIN:] = 1.0
    return pp, pf, sbin, rec


def exp_pool(pp, pf, sbin, rec):
    """1. Shared pool vs fixed per-head budget, hybrid score, KEEP slots/head."""
    H, half, _ = pp.shape
    Ah = pp.mean(axis=1)                      # [H, half] past mass per head
    tailh = pp[:, half - TAIL_TOKENS:, :].mean(axis=1)
    fm = pf.mean(axis=1)                      # [H, half] future mass per head
    sc = 4.5 * sbin[None, :] + Ah + rec[None, :]
    budget = KEEP * H
    ret_fixed, ret_pool = [], []
    for h in range(H):
        idx = np.argpartition(-sc[h], KEEP - 1)[:KEEP]
        ret_fixed.append(fm[h, idx].sum() / fm[h].sum())
        # pool: normalize each head's score to a mass, keep the 4 sinks, rank globally
        nrm = sc[h] / sc[h].sum()
        nrm[:KV_SINK] = 2.0                   # sinks are not evictable
        key = h * half + np.arange(half)
        ret_pool.append((h, nrm, key))
    flat = np.concatenate([r[1] for r in ret_pool])
    flat_key = np.concatenate([r[2] for r in ret_pool])
    top = flat_key[np.argpartition(-flat, budget - 1)[:budget]]
    pool_mask = np.zeros((H, half), bool)
    pool_mask[top // half, top % half] = True
    ret_pool = [fm[h, pool_mask[h]].sum() / fm[h].sum() for h in range(H)]
    # upper bound: allocation by future mass itself
    fmflat = fm.ravel()
    ub = np.zeros((H, half), bool)
    idx = np.argpartition(-fmflat, budget - 1)[:budget]
    ub[idx // half, idx % half] = True
    ret_ub = [fm[h, ub[h]].sum() / fm[h].sum() for h in range(H)]
    # per-head allocation from prefill statistics (R(D) lesson: not uniform)
    eff = np.array([np.exp(-np.sum((Ah[h] / Ah[h].sum()) * np.log(Ah[h] / Ah[h].sum() + 1e-12))) for h in range(H)])
    w = eff / eff.sum()
    bh = np.maximum(8, np.round(budget * w).astype(int))
    ret_alloc = []
    for h in range(H):
        idx = np.argpartition(-sc[h], bh[h] - 1)[: bh[h]]
        ret_alloc.append(fm[h, idx].sum() / fm[h].sum())
    tail_fixed = []
    for h in range(H):
        idx = np.argpartition(-(4.5 * sbin + tailh[h] + rec), KEEP - 1)[:KEEP]
        tail_fixed.append(fm[h, idx].sum() / fm[h].sum())
    f = lambda a: (np.mean(a), np.min(a), np.std(a))
    print(f"    fixed hybrid  mean {f(ret_fixed)[0]:.4f} min {f(ret_fixed)[1]:.4f} spread {f(ret_fixed)[2]:.4f}")
    print(f"    shared pool   mean {f(ret_pool)[0]:.4f} min {f(ret_pool)[1]:.4f} spread {f(ret_pool)[2]:.4f}  (delta mean {f(ret_pool)[0] - f(ret_fixed)[0]:+.4f})")
    print(f"    fixed tail    mean {f(tail_fixed)[0]:.4f} min {f(tail_fixed)[1]:.4f}")
    print(f"    alloc by effcount mean {f(ret_alloc)[0]:.4f} min {f(ret_alloc)[1]:.4f}  (delta mean {f(ret_alloc)[0] - f(ret_fixed)[0]:+.4f}, budgets {bh.tolist()})")
    print(f"    oracle alloc  mean {f(ret_ub)[0]:.4f} min {f(ret_ub)[1]:.4f}")


def exp_recall(q, k):
    """4. Pooled index, exact top-k recall. k in (32, 64, 128), g in (4, 8)."""
    S, H, D = q.shape
    half = S // 2
    scale = 1.0 / np.sqrt(D)
    out = {}
    for h in range(H):
        sf = (q[half:, h] @ k[:half, h].T) * scale      # [nq, half]
        p = softmax(sf)
        kn = np.linalg.norm(k[:half, h], axis=1)
        for g in (4, 8):
            nb = half // g
            kb = k[:half, h][: nb * g].reshape(nb, g, D)
            pools = {"mean": kb.mean(axis=1)}
            w = np.exp((kn[: nb * g].reshape(nb, g) ** 2) / (np.median(kn) ** 2))
            w /= w.sum(axis=1, keepdims=True)
            pools["normw"] = np.einsum("bgd,bg->bd", kb, w)
            for name, kp in pools.items():
                bs = (q[half:, h] @ kp.T) * scale * g    # [nq, nb]
                for kk in (32, 64, 128):
                    nexact = np.argpartition(-sf, kk - 1, axis=1)[:, :kk]
                    nblk = np.argpartition(-bs, kk // g - 1, axis=1)[:, : kk // g]
                    open_mask = np.zeros((sf.shape[0], nb), bool)
                    open_mask[np.arange(sf.shape[0])[:, None], nblk] = True
                    tok = np.repeat(open_mask, g, axis=1)  # [nq, nb*g]
                    hit = np.take_along_axis(tok, nexact, axis=1).sum(axis=1)
                    mass = np.take_along_axis(p, np.argsort(-sf, axis=1)[:, :kk], axis=1).sum(axis=1)
                    kept_mass = (p * tok).sum(axis=1)
                    out.setdefault((g, name, kk), []).append(
                        (hit.mean() / kk, kept_mass.mean() / mass.mean()))
    print("    g  pool    k    recall  mass-kept/mass-topk")
    for (g, name, kk), vals in sorted(out.items()):
        r = np.mean([v[0] for v in vals]); m = np.mean([v[1] for v in vals])
        print(f"    {g}  {name:<5s} {kk:4d}   {r:.4f}  {m:.4f}")


def exp_online(q, k, pp):
    """6. Tail warm-up in an online decode loop with eviction (mass metric).

    3bis: a frozen prefill prior (the past-view mass, normalized) added to the
    online score - the prefill ranking is free when decoding starts, and the
    online A alone measured no better than h2o.
    """
    S, H, D = q.shape
    half = S // 2
    scale = 1.0 / np.sqrt(D)
    pols = ("spear", "h2o", "tail", "decay85", "decay90", "decay95", "decay98")
    res = {p: [] for p in pols}
    for h in range(H):
        kk = k[:, h, :]
        A = {p: np.zeros(S) for p in pols}
        At = {p: np.zeros(S) for p in pols}
        keep = {p: set(range(KV_SINK)) for p in pols}
        mass = {p: [] for p in pols}
        for t in range(half, S):
            sc = (q[t, h] @ kk[:t + 1].T) * scale
            p = softmax(sc)
            tail_win = max(0, t - TAIL_TOKENS)
            for pol in pols:
                keep[pol].add(t)                 # the new key is visible at step t
                ks = np.array(sorted(keep[pol]))
                mass[pol].append(p[ks].sum())
                A[pol][ks] += p[ks]
                At[pol][tail_win:t + 1] += p[tail_win:t + 1]
                idx = np.arange(t + 1)
                s = 4.5 * (idx < KV_SINK) + A[pol][:t + 1] + (idx >= t - RECENT_WIN)
                if pol == "tail":
                    s += At[pol][:t + 1]
                if pol.startswith("decay"):
                    # aging: exponential recency instead of the hard window
                    A[pol][:t + 1] *= int(pol[5:]) / 100.0
                    s = 4.5 * (idx < KV_SINK) + A[pol][:t + 1]
                if len(keep[pol]) > KEEP:
                    order = np.argpartition(-s, KEEP - 1)[:KEEP]
                    keep[pol] = set(order.tolist())
        for pol in pols:
            res[pol].append(np.mean(mass[pol]))
    for pol in pols:
        print(f"    online {pol:<10s} mean retained mass {np.mean(res[pol]):.4f}  per layer {[round(float(x), 4) for x in res[pol]]}")


def main():
    for fname in LAYERS:
        print(f"\n=== {fname} ===")
        q, k = load(fname)
        pp, pf, sbin, rec = views(q, k)
        if "1" in WHICH:
            print("  [1] shared pool vs per-head budget")
            exp_pool(pp, pf, sbin, rec)
        if "4" in WHICH:
            print("  [4] pooled index, exact top-k recall")
            exp_recall(q, k)
        if "6" in WHICH:
            print("  [6] online decode loop with eviction")
            exp_online(q, k, pp)


if __name__ == "__main__":
    main()
