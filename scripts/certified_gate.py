"""Certified pairwise eval gate: decide A vs B on paired prompts without turning a
noisy mean into a conclusion.

margins_int are per-prompt non-negative integer uncertainty half-widths (a single
int is broadcast): each observed difference d_i is only trusted inside
[d_i - m_i, d_i + m_i]. Certification is worst-case over that box, so it can only
fire when the sign of the total is certain for every admissible difference vector.
The bootstrap is the honest fallback.

Ported from brainlab/gate.py (bahira/brainlab). The original certifies through
omega-inference's AffineModel for the weights (1, 0); for that case the
certificate is the closed form used here, so this version has no dependency.
"""
import argparse
import sys

import numpy as np


def _margins(margins_int, n):
    if isinstance(margins_int, (int, np.integer)):
        margins_int = [int(margins_int)] * n
    m = [int(x) for x in margins_int]
    if len(m) != n or any(x < 0 for x in m):
        raise ValueError("margins_int must be one non-negative int or one per prompt")
    return m


def certify_pairwise(scores_a, scores_b, margins_int):
    """Return 'A>B', 'B>A' or 'UNCERTIFIED' as an exact worst-case certificate."""
    if len(scores_a) != len(scores_b):
        raise ValueError("paired scores must have equal length")
    n = len(scores_a)
    if n == 0:
        return "UNCERTIFIED"
    diff = [int(a) - int(b) for a, b in zip(scores_a, scores_b)]
    m = _margins(margins_int, n)
    lower = sum(d - u for d, u in zip(diff, m))
    upper = sum(d + u for d, u in zip(diff, m))
    # worst case over the box: A wins only if every admissible total is > 0,
    # B wins only if every admissible total is < 0 (strict), else no certificate
    if lower > 0:
        return "A>B"
    if upper < 0:
        return "B>A"
    return "UNCERTIFIED"


def bootstrap_pairwise(scores_a, scores_b, n=2000, seed=0):
    """95% paired bootstrap interval for the mean difference A - B."""
    a = np.asarray(scores_a, dtype=np.int64)
    b = np.asarray(scores_b, dtype=np.int64)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("paired scores must be non-empty and equal length")
    diff = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(n, diff.size))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def _demo():
    rng = np.random.default_rng(42)
    n = 200
    margin = 2  # integer scores are trusted to +-2 per prompt
    base = rng.integers(0, 10, size=n)
    regimes = {
        "clear A win": base + 5 + rng.integers(-1, 2, size=n),
        "clear B win": base - 5 + rng.integers(-1, 2, size=n),
        "pure noise": base + rng.integers(-1, 2, size=n),
    }
    verdicts = {}
    for name, a in regimes.items():
        verdict = certify_pairwise(a, base, margin)
        lo, hi = bootstrap_pairwise(a, base)
        verdicts[name] = verdict
        print(f"{name:14s} certificate={verdict:12s} bootstrap 95% mean(A-B) = [{lo:+.3f}, {hi:+.3f}]")
    assert verdicts["pure noise"] == "UNCERTIFIED", "noise must never be certified"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--demo", action="store_true", help="run the three-regime demo")
    args = parser.parse_args(argv)
    if not args.demo:
        parser.print_help()
        return 2
    _demo()
    return 0


if __name__ == "__main__":
    sys.exit(main())
