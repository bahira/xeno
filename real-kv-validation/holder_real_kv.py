"""Hoelder bound vs interval box bound on real Qwen2.5-0.5B keys.

Per page (chunk of 16 tokens) and coordinate d, the exact per-coordinate max
unbiased exponent e_max[d] gives (Codex 4.4, signless variant):

    |<Q, K_t>| <= sum_d |Q_d| * 2^(e_max[d] + 1)

precomputed once per page, evaluated in O(D) per query. Compared with the
exact interval box bound  sum_d max(Q_d L_d, Q_d U_d)  on the same page.

Measured per query (k = 32 exact top-k threshold): chunks opened % and top-k
missed, for box alone, Hoelder alone, and min(box, Hoelder).

usage: python holder_real_kv.py [n_queries] [k]
"""
import sys
import numpy as np

NQ = int(sys.argv[1]) if len(sys.argv) > 1 else 16
TOPK = int(sys.argv[2]) if len(sys.argv) > 2 else 32
CHUNK = 16
LAYERS = ["kv_layer0.npz", "kv_layer12.npz", "kv_layer23.npz"]

for fname in LAYERS:
    d = np.load(fname)
    q, k = d["q"].astype(np.float64), d["k"].astype(np.float64)
    S, Hq, D = q.shape
    Hkv = k.shape[1]
    GROUP = Hq // Hkv
    qs_idx = np.linspace(64, S - 1, NQ).astype(int)
    res = {m: [0.0, 0] for m in ("box", "holder", "min")}
    nq = 0
    for h in range(Hkv):
        K = k[:, h, :]
        for i in qs_idx:
            Q = q[i, h * GROUP, :]
            Kp = K[:i + 1]
            nch = (len(Kp) + CHUNK - 1) // CHUNK
            ub_box = np.empty(nch)
            ub_hol = np.empty(nch)
            for c in range(nch):
                seg = Kp[c * CHUNK:(c + 1) * CHUNK]
                Lc, Uc = seg.min(0), seg.max(0)
                ub_box[c] = np.maximum(Q * Lc, Q * Uc).sum()
                emax = np.floor(np.log2(np.abs(seg).max(0) + 1e-300))
                ub_hol[c] = (np.abs(Q) * 2.0 ** (emax + 1.0)).sum()
            s = Kp @ Q
            kth = np.sort(s)[-TOPK] if TOPK <= len(s) else s.min()
            top = set(np.argsort(-s)[:TOPK].tolist())
            for name, ub in (("box", ub_box), ("holder", ub_hol), ("min", np.minimum(ub_box, ub_hol))):
                opened = ub >= kth - 1e-9
                cand = np.concatenate([np.arange(c * CHUNK, min((c + 1) * CHUNK, len(Kp))) for c in np.nonzero(opened)[0]] or [np.array([], int)])
                got = set(cand[np.argsort(-s[cand])[:TOPK]].tolist()) if len(cand) else set()
                res[name][0] += opened.mean()
                res[name][1] += TOPK - len(got & top)
            nq += 1
    print(f"{fname}: {nq} queries, k={TOPK}, chunk={CHUNK}")
    for name in ("box", "holder", "min"):
        print(f"  {name:<6s} opened {100 * res[name][0] / nq:6.2f}%  top-k missed {res[name][1] / nq:5.2f}")
