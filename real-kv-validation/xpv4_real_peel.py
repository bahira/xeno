"""XPv4 quantized dual bounds + 1-Spike Peel on REAL attention keys.

Inner-product attention (the model's own scores <q,k>/sqrt(D), gamma=0) on real
post-RoPE Q/K of Qwen2.5-0.5B, causal prefixes, temporal token order (pages are
contiguous), chunk 16 / page 256. Measures:

  A. quantized dual bound (XPv4 Thm 1-2, int16 query / int8 block, eta guard):
     top-k missed (must be 0) and chunk-open rate, with and without the
     1-Spike Peel (the spike token's exact score replaces its chunk bound).
  B. the same at k=1.

usage: python xpv4_real_peel.py [layer] [n_queries] [k]
"""
import sys
import numpy as np

LAYER = int(sys.argv[1]) if len(sys.argv) > 1 else 12
NQ = int(sys.argv[2]) if len(sys.argv) > 2 else 32
TOPK = int(sys.argv[3]) if len(sys.argv) > 3 else 32
PAGE, CHUNK = 256, 16
ETA = 1 + 1e-6
MQ = 32767

d = np.load("kv_layer%d.npz" % LAYER)
q, k = d["q"].astype(np.float64), d["k"].astype(np.float64)
S, Hq, D = q.shape
Hkv = k.shape[1]
GROUP = Hq // Hkv
qs_idx = np.linspace(64, S - 1, NQ).astype(int)
print("layer %d | S %d Hq %d Hkv %d D %d | queries %d | k %d" %
      (LAYER, S, Hq, Hkv, D, NQ, TOPK), flush=True)


def block_stats(X, size):
    n = (X.shape[0] + size - 1) // size
    L = np.empty((n, D)); U = np.empty((n, D)); mu = np.empty((n, D)); rad = np.empty(n)
    for b in range(n):
        seg = X[b * size:(b + 1) * size]
        L[b] = seg.min(0); U[b] = seg.max(0); mu[b] = seg.mean(0)
        rad[b] = np.sqrt(((seg - mu[b]) ** 2).sum(1).max()) * ETA
    return L, U, mu, rad


def quant_blocks(Kp, L, U, mu):
    sB = max(np.abs(Kp).max() / 127.0 * ETA, 1e-12)
    Lq = np.clip(np.floor(L / sB), -127, 127)
    Uq = np.clip(np.ceil(U / sB), -127, 127)
    smu = max(np.abs(mu).max() / 127.0 * ETA, 1e-12)
    muq = np.clip(np.round(mu / smu), -127, 127)
    muhat = muq * smu
    rad_hat = np.array([ETA * np.sqrt(((Kp[c * CHUNK:(c + 1) * CHUNK] - muhat[c]) ** 2).sum(1).max())
                        for c in range(len(muhat))])
    return sB, Lq, Uq, smu, muq, muhat, rad_hat


tot_miss = {True: 0, False: 0}
tot_open = {True: [], False: []}
nq_done = 0
for h in range(Hkv):
    K = k[:, h, :]
    for i in qs_idx:
        Q = q[i, h * GROUP, :]
        Kp = K[:i + 1]
        # per-chunk stats, temporal order (contiguous chunks, no reordering)
        nch_tot = (len(Kp) + CHUNK - 1) // CHUNK
        Lc = np.empty((nch_tot, D)); Uc = np.empty((nch_tot, D)); muc = np.empty((nch_tot, D)); radc = np.empty(nch_tot)
        for c in range(nch_tot):
            seg = Kp[c * CHUNK:(c + 1) * CHUNK]
            Lc[c] = seg.min(0); Uc[c] = seg.max(0); muc[c] = seg.mean(0)
            radc[c] = np.sqrt(((seg - muc[c]) ** 2).sum(1).max()) * ETA
        sBc = max(np.abs(Kp).max() / 127.0 * ETA, 1e-12)
        Lqc = np.clip(np.floor(Lc / sBc), -127, 127)
        Uqc = np.clip(np.ceil(Uc / sBc), -127, 127)
        smuc = max(np.abs(muc).max() / 127.0 * ETA, 1e-12)
        muqc = np.clip(np.round(muc / smuc), -127, 127)
        muhatc = muqc * smuc
        radc_hat = np.array([ETA * np.sqrt(((Kp[c * CHUNK:(c + 1) * CHUNK] - muhatc[c]) ** 2).sum(1).max())
                             for c in range(nch_tot)])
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
        lo_k = kth
        for peel in (False, True):
            ubp = ub.copy()
            if peel:
                for c in range(nch_tot):
                    seg = Kp[c * CHUNK:(c + 1) * CHUNK]
                    dc = np.sqrt(((seg - muc[c]) ** 2).sum(1))
                    sp = int(np.argmax(dc))
                    # peel only if the outlier dominates the chunk radius
                    if dc[sp] > 2.0 * np.median(dc):
                        ubp[c] = max(ubp[c], s[c * CHUNK + sp])
            opened = ubp >= lo_k - 1e-9
            # exact top-k within opened chunks, causal prefix preserved
            idx = np.nonzero(opened)[0]
            cand = []
            for c in idx:
                cand.extend(range(c * CHUNK, min((c + 1) * CHUNK, len(Kp))))
            cand = np.array(sorted(set(cand)))
            sc = s[cand]
            ordc = np.argsort(-sc)
            got = cand[ordc[:TOPK]]
            miss = TOPK - len(np.intersect1d(got, order[:TOPK]))
            tot_miss[peel] += miss
            tot_open[peel].append(opened.mean())
        nq_done += 1
print("queries done", nq_done)
for peel in (False, True):
    tag = "peel" if peel else "no-peel"
    print("%s: top-%d missed %d (must be 0) | chunks opened mean %.2f%%" %
          (tag, TOPK, tot_miss[peel], 100 * np.mean(tot_open[peel])), flush=True)
