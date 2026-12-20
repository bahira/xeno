"""Exact top-k certificate on real KV: can lower bounds close chunks?

The XPv4 index opens 96-100 % of pages because it only compares upper
bounds with the exact k-th score. The certificate (omega-inference
certified_topk idea) instead CLOSES a chunk once k chunks are PROVEN above
it, using lower bounds: a chunk c is out if #{t : lb_t > ub_c} >= k (with the
tie rule). The box bound gives lb as cheaply as ub (min instead of max).

Measured per query, chunk=16, k exact top-k: closed % by certificate, opened
% of the ub-only rule, and whether any true top-k chunk was closed (must be 0).
"""
import numpy as np

NQ, TOPK, CHUNK = 16, 32, 16
for fname in ("kv_layer0.npz", "kv_layer12.npz", "kv_layer23.npz"):
    d = np.load(fname)
    q, k = d["q"].astype(np.float64), d["k"].astype(np.float64)
    S, Hq, D = q.shape
    Hkv, G = k.shape[1], Hq // k.shape[1]
    qs_idx = np.linspace(64, S - 1, NQ).astype(int)
    closed = opened = missed = tot = 0.0
    nq = 0
    for h in range(Hkv):
        K = k[:, h, :]
        for i in qs_idx:
            Q = q[i, h * G, :]
            Kp = K[: i + 1]
            nch = (len(Kp) + CHUNK - 1) // CHUNK
            lb, ub = np.empty(nch), np.empty(nch)
            for c in range(nch):
                seg = Kp[c * CHUNK:(c + 1) * CHUNK]
                Lc, Uc = seg.min(0), seg.max(0)
                lb[c] = np.minimum(Q * Lc, Q * Uc).sum()
                ub[c] = np.maximum(Q * Lc, Q * Uc).sum()
            s = Kp @ Q
            kth = np.sort(s)[-TOPK]
            top = set(np.argsort(-s)[:TOPK].tolist())
            # certificate: close c if k chunks are proven above it
            out = np.zeros(nch, bool)
            for c in range(nch):
                rivals = np.sum((lb > ub[c]) | ((lb == ub[c]) & (np.arange(nch) < c)))
                out[c] = rivals >= TOPK
            closed += out.mean()
            opened += (ub >= kth).mean()
            cand = np.nonzero(~out)[0]
            got = set(np.concatenate([np.arange(c * CHUNK, min((c + 1) * CHUNK, len(Kp)))
                                      for c in cand]).tolist())
            missed += len(top - got)
            nq += 1
    print(f"{fname}: {nq} queries k={TOPK}  certificate closed {100*closed/nq:6.2f}%  "
          f"ub-rule opened {100*opened/nq:6.2f}%  top-k missed by certificate {missed/nq:5.2f}")
