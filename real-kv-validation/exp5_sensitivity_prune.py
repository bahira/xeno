"""Experiment 5: sensitivity-driven chunk pruning vs the fixed top-k threshold.

Same setting as xpv4_real_peel.py (real Qwen2.5-0.5B keys, causal prefix,
chunk 16, quantized dual bounds with the eta guard). Adds a sensitivity
criterion from the identity dlogZ/ds_t = softmax_t = w_t: a chunk's attention
mass is at most

    share_ub_c = exp(ub_c - logZ_lb),   logZ_lb = log(sum_{t in exact top-k} exp(s_t))

(exact top-k scores are known once the top-k is found, and sum_topk <= Z).
A chunk with share_ub_c < eps can move at most eps of the output mass.

Measured per query, for eps in (1e-3, 1e-4):
  - baseline (ub >= kth) opened % and its mean share_ub,
  - of the baseline-opened chunks, how many have share_ub < eps: prunable at
    0 missed by construction (the baseline already misses 0),
  - pure-share prune: opened %, exact dropped mass, top-k missed (reported
    honestly, not guaranteed 0).

usage: python exp5_sensitivity_prune.py [layer] [n_queries] [k]
"""
import sys
import numpy as np

LAYER = int(sys.argv[1]) if len(sys.argv) > 1 else 12
NQ = int(sys.argv[2]) if len(sys.argv) > 2 else 32
TOPK = int(sys.argv[3]) if len(sys.argv) > 3 else 32
CHUNK = 16
ETA = 1 + 1e-6
MQ = 32767
EPS = (1e-3, 1e-4)

d = np.load("kv_layer%d.npz" % LAYER)
q, k = d["q"].astype(np.float64), d["k"].astype(np.float64)
S, Hq, D = q.shape
Hkv = k.shape[1]
GROUP = Hq // Hkv
qs_idx = np.linspace(64, S - 1, NQ).astype(int)
print("layer %d | S %d Hkv %d D %d | queries %d | k %d" %
      (LAYER, S, Hkv, D, NQ, TOPK), flush=True)

acc = {"base_open": [], "base_share": [], "pure_open": [], "pure_mass": [], "pure_miss": [],
       "extra": {e: [] for e in EPS}, "lowshare_frac": {e: [] for e in EPS},
       "hyb_miss": {e: [] for e in EPS}}

for h in range(Hkv):
    K = k[:, h, :]
    for i in qs_idx:
        Q = q[i, h * GROUP, :]
        Kp = K[:i + 1]
        nch = (len(Kp) + CHUNK - 1) // CHUNK
        Lc = np.empty((nch, D)); Uc = np.empty((nch, D)); muc = np.empty((nch, D))
        for c in range(nch):
            seg = Kp[c * CHUNK:(c + 1) * CHUNK]
            Lc[c] = seg.min(0); Uc[c] = seg.max(0); muc[c] = seg.mean(0)
        sBc = max(np.abs(Kp).max() / 127.0 * ETA, 1e-12)
        Lqc = np.clip(np.floor(Lc / sBc), -127, 127)
        Uqc = np.clip(np.ceil(Uc / sBc), -127, 127)
        smuc = max(np.abs(muc).max() / 127.0 * ETA, 1e-12)
        muqc = np.clip(np.round(muc / smuc), -127, 127)
        muhatc = muqc * smuc
        radc_hat = np.array([ETA * np.sqrt(((Kp[c * CHUNK:(c + 1) * CHUNK] - muhatc[c]) ** 2).sum(1).max())
                             for c in range(nch)])
        qs_ = max(np.abs(Q).max() / MQ * ETA, 1e-12)
        Qdq = np.clip(np.round(Q / qs_), -MQ, MQ)
        epsQ = ETA * np.abs(Q - Qdq * qs_).sum()
        Bstar = np.where(Qdq >= 0, Uqc, Lqc)
        ub_box = (Bstar @ Qdq) * qs_ * sBc / np.sqrt(D) + 127 * epsQ * sBc / np.sqrt(D)
        ub_ball = (muqc @ Qdq) * qs_ * smuc / np.sqrt(D) + 127 * epsQ * smuc / np.sqrt(D) \
            + np.linalg.norm(Q) * radc_hat / np.sqrt(D)
        ub = np.minimum(ub_box, ub_ball)
        s = (Kp @ Q) / np.sqrt(D)
        order = np.argsort(-s)
        kth = s[order[TOPK - 1]] if TOPK <= len(s) else s.min()
        mx = s.max()
        e = np.exp(s - mx)
        logZ = np.log(e.sum()) + mx
        logZ_lb = np.log(np.exp(s[order[:TOPK]] - mx).sum()) + mx
        share_ub = np.exp(ub - logZ_lb)                      # certified upper bound on each chunk's mass
        ubp = ub - (np.log(np.exp(ub - ub.max()).sum()) + ub.max())  # relative share over the bound
        share_rel = np.exp(ubp)
        base = ub >= kth - 1e-9
        acc["base_open"].append(base.mean())
        acc["base_share"].append(share_ub[base].sum())
        for eps in EPS:
            pruned = base & (share_rel < eps)
            acc["extra"][eps].append(pruned.sum() / max(base.sum(), 1))
            acc["lowshare_frac"][eps].append((share_rel < eps).mean())
            opened = base & ~pruned
            candh = np.concatenate([np.arange(c * CHUNK, min((c + 1) * CHUNK, len(Kp))) for c in np.nonzero(opened)[0]] or [np.array([], int)])
            goth = set(candh[np.argsort(-s[candh])[:TOPK]].tolist()) if len(candh) else set()
            acc["hyb_miss"][eps].append(TOPK - len(goth & set(order[:TOPK].tolist())))
        # pure-share prune (relative): open if share_rel >= 1e-4
        pure = share_rel >= EPS[1]
        acc["pure_open"].append(pure.mean())
        dropped = np.array([np.exp(s[c * CHUNK:(c + 1) * CHUNK] - logZ).sum() for c in range(nch)])[~pure].sum()
        acc["pure_mass"].append(dropped)
        cand = np.concatenate([np.arange(c * CHUNK, min((c + 1) * CHUNK, len(Kp))) for c in np.nonzero(pure)[0]] or [np.array([], int)])
        got = set(cand[np.argsort(-s[cand])[:TOPK]].tolist()) if len(cand) else set()
        acc["pure_miss"].append(TOPK - len(got & set(order[:TOPK].tolist())))

m = {j: float(np.mean(v)) for j, v in acc.items() if not isinstance(v, dict)}
md = {j: {e: float(np.mean(x)) for e, x in v.items()} for j, v in acc.items() if isinstance(v, dict)}
print("baseline (ub >= kth): opened %.2f%% | certified share_ub of opened chunks %.2e (vacuous: the absolute bound is far above logZ)" %
      (100 * m["base_open"], m["base_share"]))
for eps in EPS:
    print("  eps %.0e: %.0f%% of the baseline-opened chunks pruned (relative share < eps) | top-%d missed in the hybrid: %.1f" %
          (eps, 100 * md["extra"][eps], TOPK, md["hyb_miss"][eps]))
print("pure relative-share prune (eps 1e-4): opened %.2f%% | exact dropped mass %.2e | top-%d missed %.1f (NOT guaranteed 0)" %
      (100 * m["pure_open"], m["pure_mass"], TOPK, m["pure_miss"]))
