"""Normalized mean width W(S) - the cost of sharing one index among sites.

From the openai/math preprints on tensor spectral geometry: the cost of
sharing a bit among a finite set S of sites is the mean width of their convex
hull, normalized so that a segment costs its length. In the plane this is
exactly half the perimeter of the hull (Cauchy's formula: perimeter =
integral of the width over directions). For a triangle that is half its
perimeter, as the preprint states.

What this tool does:
  - W2(S): exact in the plane (monotone-chain hull, perimeter / 2)
  - Wd(S): Monte-Carlo estimate in any dimension (mean width over random
    directions), with a segment check built in
  - self-checks of the properties the preprints rely on: a segment costs its
    length, a triangle costs half its perimeter, monotonicity under adding a
    site, and joint convexity along a moving point
  - a real-data probe: on our extracted KV, per attention head, does W of the
    2D PCA projection of the keys rank heads differently from the trivial
    covariance spread? If Spearman(W, sqrt(trace cov)) is ~1, W adds nothing
    over a cheap statistic and should not be used.

usage: python tools/mean_width.py [real-kv-validation dir]
"""
import sys

import numpy as np


def hull2d(pts):
    """Convex hull (monotone chain), counter-clockwise, no collinear points."""
    p = np.unique(pts, axis=0)
    if len(p) <= 2:
        return p

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lo = []
    for q in p:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], q) <= 0:
            lo.pop()
        lo.append(q)
    up = []
    for q in p[::-1]:
        while len(up) >= 2 and cross(up[-2], up[-1], q) <= 0:
            up.pop()
        up.append(q)
    return np.array(lo[:-1] + up[:-1])


def w2(pts):
    """Normalized mean width in the plane = half the hull perimeter."""
    h = hull2d(np.asarray(pts, float))
    if len(h) < 2:
        return 0.0
    return 0.5 * float(np.linalg.norm(np.diff(np.vstack([h, h[:1]]), axis=0), axis=1).sum())


def wd(pts, n_dir=2000, seed=0):
    """Monte-Carlo normalized mean width in any dimension.

    W(K) = (1/2) * E_{u ~ S^{d-1}} [ h_K(u) + h_K(-u) ]... for a symmetric
    average we simply use E[h_K(u)] over the uniform direction, times the
    normalization that gives a segment its length: for a segment, E[h] over
    a uniform direction in R^d is L*E|cos| = L*2/Gamma stuff - instead of
    deriving the constant, calibrate on a segment of known length.
    """
    pts = np.asarray(pts, float)
    rng = np.random.default_rng(seed)
    d = pts.shape[1]
    u = rng.normal(size=(n_dir, d))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    proj = pts @ u.T                      # [n, n_dir]
    h = (proj.max(0) - proj.min(0)).mean()  # mean width = E[max - min]
    seg = np.array([[0.0] * d, [0.0] * d])
    seg[1, 0] = 1.0
    pseg = seg @ u.T
    c = ((pseg.max(0) - pseg.min(0)).mean())  # width of a unit segment
    return float(h / c)                    # normalized: segment -> its length


def selfcheck():
    rng = np.random.default_rng(1)
    ok = True
    a, b = np.array([0.0, 0.0]), np.array([3.0, 4.0])
    v = w2([a, b])
    print(f"segment length 5 -> W2 = {v:.6f}")
    ok &= abs(v - 5.0) < 1e-12
    tri = np.array([[0.0, 0.0], [3.0, 0.0], [0.0, 4.0]])
    P = 3 + 4 + 5
    v = w2(tri)
    print(f"3-4-5 triangle perimeter {P} -> W2 = {v:.6f} (half perimeter {P/2})")
    ok &= abs(v - P / 2) < 1e-12
    pts = rng.normal(size=(40, 2))
    w0 = w2(pts)
    w1 = w2(np.vstack([pts, [10.0, 10.0]]))
    print(f"monotonicity: W(S) = {w0:.4f} -> W(S + far point) = {w1:.4f}")
    ok &= w1 >= w0 - 1e-12
    x0, x1 = np.array([-2.0, 0.0]), np.array([2.0, 1.0])
    base = rng.normal(size=(10, 2))
    for t in (0.25, 0.5, 0.75):
        xt = (1 - t) * x0 + t * x1
        lhs = w2(np.vstack([base, xt]))
        rhs = (1 - t) * w2(np.vstack([base, x0])) + t * w2(np.vstack([base, x1]))
        ok &= lhs <= rhs + 1e-12
    print(f"joint convexity along a moving point: holds (checked 3 t values)")
    seg3 = np.array([[0.0, 0, 0], [2.0, 0, 0]])
    v = wd(seg3)
    print(f"segment length 2 in R^3 -> MC W = {v:.4f}")
    ok &= abs(v - 2.0) < 0.1
    print("SELF-CHECK", "PASS" if ok else "FAIL")
    return ok


def real_kv_probe(root):
    """Per head: W2 of the 2D-PCA key cloud vs the cheap covariance spread."""
    for name in ("kv_layer0.npz", "kv_layer12.npz", "kv_layer23.npz"):
        try:
            d = np.load(f"{root}/{name}")
        except OSError:
            continue
        k = d["k"].astype(np.float64)          # [S, Hkv, D]
        S, H, D = k.shape
        ws, tr = [], []
        for h in range(H):
            X = k[:, h, :] - k[:, h, :].mean(0)
            u, s, vt = np.linalg.svd(X, full_matrices=False)
            P = X @ vt[:2].T                  # 2D PCA projection
            ws.append(w2(P))
            tr.append(float(np.sqrt((s[:2] ** 2).sum())))
        ws, tr = np.array(ws), np.array(tr)
        ra = np.argsort(np.argsort(ws)).astype(float)
        rb = np.argsort(np.argsort(tr)).astype(float)
        sp = float((ra - ra.mean()) @ (rb - rb.mean()) /
                   (np.linalg.norm(ra - ra.mean()) * np.linalg.norm(rb - rb.mean())))
        print(f"{name}: {H} heads, W2 median {np.median(ws):.3f}, "
              f"Spearman(W2, top-2 singular spread) = {sp:.3f}")


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else "real-kv-validation"
    ok = selfcheck()
    real_kv_probe(root)
    sys.exit(0 if ok else 1)
