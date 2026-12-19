"""Power analysis for a paired binary outcome (e.g. refusal yes/no before/after on the same prompts).

McNemar: with b = prompts that changed one way and c = the other, under H0 the b of
b+c discordant prompts is Binomial(b+c, 0.5). Exact two-sided binomial test
(alpha 0.05), power estimated by simulation. Generative model per prompt
(baseline rate r0 = 0.5):

  P(0 -> 1) = effect   (the change we want to detect)
  P(1 -> 0) = 0        (best case: no back-slide)
  P(0 -> 0) = r0 - effect
  P(1 -> 1) = 1 - r0

Any back-slide noise would need more prompts than shown here.

Ported from brainlab/power.py (bahira/brainlab) so every eval decision in this repo
states its n and its power. Reference reproduction: n=8 -> ~0.1% power for a 20%
effect, n=40 -> ~83.8%.

Usage: python scripts/power.py                 # full table
       python scripts/power.py -n 40 -e 0.20    # one cell
"""
import argparse
import math

import numpy as np

EFFECTS = (0.10, 0.20, 0.30)
NS = (8, 12, 20, 40, 80, 200)
TRIALS = 20000
ALPHA = 0.05
R0 = 0.5
SEED = 0


def crit(m):
    """Largest k with exact two-sided binomial p-value 2*P(X<=k) < ALPHA, X~Bin(m, .5)."""
    best, tail, pmf_denom = -1, 0.0, 2 ** m
    for k in range(m // 2 + 1):
        tail += math.comb(m, k) / pmf_denom
        if 2 * tail < ALPHA:
            best = k
    return best


def power(n, effect, rng):
    p = np.array([R0 - effect, effect, 0.0, 1 - R0])  # (0,0) (0,1) (1,0) (1,1)
    cat = rng.choice(4, size=(TRIALS, n), p=p)
    b = (cat == 1).sum(axis=1)
    c = (cat == 2).sum(axis=1)
    m = b + c
    k = np.array([crit(int(x)) for x in m])
    reject = (b <= k) | (c <= k)
    return reject.mean()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-n", type=int, help="number of prompts (single-cell mode)")
    ap.add_argument("-e", type=float, help="effect size, e.g. 0.20 (single-cell mode)")
    a = ap.parse_args()
    rng = np.random.default_rng(SEED)
    if a.n and a.e:
        print(f"n={a.n} effect={a.e:.0%}: power {power(a.n, a.e, rng):.1%}")
        return
    print(f"McNemar exact test, alpha={ALPHA}, {TRIALS} simulations, r0={R0}, no back-slide")
    print("n\t| effect | power")
    pw = {(n, e): power(n, e, rng) for n in NS for e in EFFECTS}
    for n in NS:
        for e in EFFECTS:
            flag = "  <- >=80%" if pw[n, e] >= 0.8 else ""
            print(f"{n}\t| {e:.0%}    | {pw[n, e]:.1%}{flag}")
    print("\nmin n in sweep reaching 80% power:")
    for e in EFFECTS:
        hits = [n for n in NS if pw[n, e] >= 0.8]
        print(f"  {e:.0%}: {hits[0] if hits else 'not reached (max n=%d)' % NS[-1]}")
    print("note: n=8 can only detect very large effects (exact test needs >=6 discordant prompts).")


if __name__ == "__main__":
    main()
