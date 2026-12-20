"""Missing pieces from the four papers, implemented and measured on REAL
Qwen2.5-0.5B post-RoPE keys (kv_layer<L>.npz).

1. Quantized dual bounds (XPv4 Thm 1-2, int16 query / int8 block, eta guard):
   violation count and chunk-open rate on real keys.
2. Isometric Euclidean triangle bound UB_ball,L2 (XPv4 Thm 4, gamma=1):
   open rate and effective sample size N_eff(sigma) along sigma.
3. Low-dimensional regime (XENO-MPPI d<=6-8, XENO-SCHROEDINGER-FLOW):
   same L2 bound on the top-d PCA subspace of the real keys.
4. KD-Quickselect partitioning (XPv4 Sec 4.1): page radius and open rate
   versus token order.
5. Bucket-factored cancellation (XENO paper Sec 3.2): [+1e18, 3.141593, -1e18].

usage: python papers_upgrade.py [layer] [n_queries]
All output ASCII.
"""
import sys
from fractions import Fraction
import numpy as np

LAYER = int(sys.argv[1]) if len(sys.argv) > 1 else 12
NQ = int(sys.argv[2]) if len(sys.argv) > 2 else 16
PAGE, CHUNK = 256, 16
ETA = 1 + 1e-6
MQ = 32767
rng = np.random.default_rng(5)

d = np.load(f"kv_layer{LAYER}.npz")
q, k = d["q"].astype(np.float64), d["k"].astype(np.float64)
S, Hq, D = q.shape
Hkv = k.shape[1]
GROUP = Hq // Hkv
qs = np.linspace(PAGE, S - 1, NQ).astype(int)


def stats(X, size):
    n = (X.shape[0] + size - 1) // size
    Dx = X.shape[1]
    L = np.empty((n, Dx)); U = np.empty((n, Dx)); mu = np.empty((n, Dx)); rad = np.empty(n)
    for b in range(n):
        seg = X[b * size:(b + 1) * size]
        L[b] = seg.min(0); U[b] = seg.max(0); mu[b] = seg.mean(0)
        rad[b] = np.sqrt(((seg - mu[b]) ** 2).sum(1).max()) * ETA
    return L, U, mu, rad


# ------------------------------------------------ 1. quantized dual bounds
print("1. quantized dual bounds (Thm 1-2) on real keys, chunk=16")
viol_box = viol_ball = 0
op_box, op_ball, op_dual = [], [], []
for h in range(Hkv):
    K = k[:, h, :]
    for i in qs:
        Q = q[i, h * GROUP, :]
        Kp = K[:i + 1]
        L, U, mu, rad = stats(Kp, CHUNK)
        sB = np.maximum(np.abs(Kp).max() / 127.0 * ETA, 1e-12)
        Lq = np.clip(np.floor(L / sB), -127, 127)
        Uq = np.clip(np.ceil(U / sB), -127, 127)
        qs_ = max(np.abs(Q).max() / MQ * ETA, 1e-12)
        Qdq = np.clip(np.round(Q / qs_), -MQ, MQ)
        epsQ = ETA * np.abs(Q - Qdq * qs_).sum()
        Bstar = np.where(Qdq >= 0, Uq, Lq)
        ub_box = (Bstar @ Qdq) * qs_ * sB / np.sqrt(D) + 127 * epsQ * sB / np.sqrt(D)
        smu = np.maximum(np.abs(mu).max() / 127.0 * ETA, 1e-12)
        muq = np.clip(np.round(mu / smu), -127, 127)
        muhat = muq * smu
        rad_hat = np.array([ETA * np.sqrt(((Kp[c*CHUNK:(c+1)*CHUNK] - muhat[c]) ** 2).sum(1).max())
                            for c in range(len(muhat))])
        ub_ball = (muq @ Qdq) * qs_ * smu / np.sqrt(D) + 127 * epsQ * smu / np.sqrt(D) \
            + np.linalg.norm(Q) * rad_hat / np.sqrt(D)
        ub = np.minimum(ub_box, ub_ball)
        s = Kp @ Q / np.sqrt(D)
        kth = np.partition(s, -1)[-1]
        nch = len(ub_box)
        for c in range(nch):
            seg = s[c * CHUNK:(c + 1) * CHUNK]
            viol_box += int((seg > ub_box[c] + 1e-6).sum())
            viol_ball += int((seg > ub_ball[c] + 1e-6).sum())
        op_box.append((ub_box >= kth).mean()); op_ball.append((ub_ball >= kth).mean())
        op_dual.append((ub >= kth).mean())
print(f"  violations: box {viol_box}, ball {viol_ball} (must be 0)")
print(f"  top-1 chunks opened: box {100*np.mean(op_box):.2f}%  "
      f"ball {100*np.mean(op_ball):.2f}%  dual {100*np.mean(op_dual):.2f}%")

# ------------------------------------------------ 2. isometric L2 bound
print("\n2. isometric UB_ball,L2 (Thm 4) on real keys: open rate and N_eff")
K = k[:, 0, :]
sig_list = [2.5, 0.25, 0.12, 0.06, 0.035, 0.025]
for sigma in sig_list:
    beta = 1.0 / sigma ** 2
    opens, neffs = [], []
    for i in qs:
        x = K[i] + sigma * rng.standard_normal(D)
        L, U, mu, rad = stats(K, CHUNK)
        s = -0.5 * beta * ((x[None, :] - K) ** 2).sum(1)
        mbest = s.max()
        d2 = np.maximum(0, (x ** 2).sum() - 2 * (mu @ x) + (mu ** 2).sum(1))
        dmin = np.maximum(0, np.sqrt(d2) - rad)
        ub = -0.5 * beta * dmin ** 2
        opens.append((ub >= mbest - 28).mean())
        w = np.exp(s - mbest); W = w.sum()
        S_ent = np.log(W) + (w * (mbest - s)).sum() / W
        neffs.append(np.exp(S_ent))
    print(f"  sigma {sigma:5.3f}: opened {100*np.mean(opens):6.2f}%  "
          f"N_eff {np.mean(neffs):10.2f}")

# ------------------------------------------------ 3. low-d PCA regime
print("\n3. UB_ball,L2 on the top-d PCA subspace (MPPI d<=8 regime)")
Xc = K - K.mean(0)
_, _, Vt = np.linalg.svd(Xc, full_matrices=False)
for dd in (4, 8, 16, 32, 64):
    P = Vt[:dd].T
    Kp = K @ P
    for sigma in (0.12, 0.035):
        beta = 1.0 / sigma ** 2
        opens = []
        for i in qs:
            x = Kp[i] + sigma * rng.standard_normal(dd)
            L, U, mu, rad = stats(Kp, CHUNK)
            s = -0.5 * beta * ((x[None, :] - Kp) ** 2).sum(1)
            mbest = s.max()
            d2 = np.maximum(0, (x ** 2).sum() - 2 * (mu @ x) + (mu ** 2).sum(1))
            dmin = np.maximum(0, np.sqrt(d2) - rad)
            ub = -0.5 * beta * dmin ** 2
            opens.append((ub >= mbest - 28).mean())
        print(f"  d={dd:2d} sigma {sigma:5.3f}: opened {100*np.mean(opens):6.2f}%")

# ------------------------------------------------ 4. KD-Quickselect
# P2 item 1: KD-Quickselect sur KV réel = OFF par défaut (2-5x pire que l'ordre
# temporel, real-kv-validation/README.md:127-139); re-mesurer avec --kd.
KD_OFF = "--kd" not in sys.argv
if not KD_OFF:
    print("\n4. KD-Quickselect order vs token order (page radius, chunk open rate)")
else:
    print("\n4. KD-Quickselect sur KV réel: OFF par défaut (réactiver: --kd)")
def kd_order(X, leaf):
    idx = np.arange(len(X))
    def rec(ids, out):
        if len(ids) <= leaf:
            out.extend(ids.tolist()); return
        sub = X[ids]
        dim = np.argmax(sub.max(0) - sub.min(0))
        med = np.median(sub[:, dim])
        left = ids[sub[:, dim] <= med]; right = ids[sub[:, dim] > med]
        if len(left) == 0 or len(right) == 0:
            out.extend(ids.tolist()); return
        rec(left, out); rec(right, out)
    out = []
    rec(idx, out)
    return np.array(out)
if not KD_OFF:
    ordr = kd_order(K, CHUNK)
    Kk = K[ordr]
    for name, X in (("token", K), ("KD", Kk)):
        rad = stats(X, PAGE)[3].mean()
        opens = []
        for i in qs:
            x = K[i]
            L, U, mu, radc = stats(X, CHUNK)
            s = -0.5 * ((x[None, :] - X) ** 2).sum(1) / 0.035 ** 2
            mbest = s.max()
            d2 = np.maximum(0, (x ** 2).sum() - 2 * (mu @ x) + (mu ** 2).sum(1))
            dmin = np.maximum(0, np.sqrt(d2) - radc)
            ub = -0.5 * dmin ** 2 / 0.035 ** 2
            opens.append((ub >= mbest - 28).mean())
        print(f"  {name:5s}: page radius {rad:.3f} | sigma=0.035 opened {100*np.mean(opens):6.2f}%")

# ------------------------------------------------ 5. bucket cancellation
print("\n5. bucket-factored cancellation on [+1e18, 3.141593, -1e18]")
vals = np.float32([1e18, 3.141593, -1e18])
print(f"  float32 sum: {float(vals.sum()):.6f} | float64 sum: {float(vals.astype(np.float64).sum()):.6f}")
buckets = {}
for v in vals:
    bits = int(np.frombuffer(np.float32(v).tobytes(), dtype=np.uint32)[0])
    sign = -1 if bits >> 31 else 1
    e = (bits >> 23) & 0xFF
    m = bits & 0x7FFFFF
    if e == 0:
        buckets[e] = buckets.get(e, 0) + sign * m
    else:
        buckets[e] = buckets.get(e, 0) + sign * (0x800000 + m)
exact = sum(Fraction(B) * Fraction(2) ** (e - 150) for e, B in buckets.items() if B)
print(f"  bucket sum (exact): {float(exact):.6f}  (buckets used: {sum(1 for B in buckets.values() if B)})")
