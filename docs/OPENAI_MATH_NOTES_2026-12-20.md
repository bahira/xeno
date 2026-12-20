# openai/math preprints - what they are, what we could and did not use (2026-12-20)

Source: https://github.com/openai/math - 756 manuscripts by an unnamed internal
OpenAI model, "raw research data rather than polished academic papers", ~42 %
of top-line results formalized in Lean. The two preprints read here:

- **Arithmetic tensor geometry** (Dec 11 2026): for a tensor whose index is
  shared among points of a plane, with one Euclidean-small error and one
  error divisible by a large power of two, the wire needed is asymptotically
  bounded below by half the perimeter of the convex hull of the points times
  log2 of the number of index values.
- **Euclidean geometry in the asymptotic spectrum of tensors** (Nov 24 2026):
  assigns prices to tensors whose indices sit in a real Hilbert space; a bit
  shared between two sites costs their Euclidean distance; the cost of
  sharing among a set is the normalized mean width of its convex hull
  (half the perimeter of a triangle, for three sites). Spectral spaces turn
  out to be CAT(0) Hadamard spaces. Applications claimed in companion papers
  include a matrix multiplication lower bound and a sunflower bound.

## What we verified

`tools/mean_width.py` implements the one directly computable object, W(S),
exactly in the plane (half hull perimeter, Cauchy's formula) and by
Monte-Carlo in any dimension, then checks the properties the preprints state:

    segment length 5      -> W2 = 5.000000
    3-4-5 triangle (P=12)-> W2 = 6.000000 (half perimeter)
    monotonicity          W(S) <= W(S + far point)
    joint convexity      holds along a moving point (3 t values)
    segment length 2 in R^3 -> MC W = 2.0000
    SELF-CHECK PASS

## What we tried on real data, and the null result

Per attention head, W2 of the 2D-PCA projection of the keys vs the trivial
top-2 singular spread, on our extracted KV (kv_layer0/12/23.npz): Spearman
1.000 on all three layers. The mean-width functional ranks heads exactly
like the cheap covariance statistic, so it adds nothing and is wired
nowhere. Caveat: only 2 KV heads per layer locally, so the Spearman test is
weak by itself - but the theory agrees (a near-elliptical cloud's hull
perimeter is driven by its two leading directions), so there is no case for
a heavier test on this data.

## What we deliberately did not do

- We cannot verify the preprints' main theorems (matrix multiplication lower
  bound, sunflower bound, CAT(0) results) in a session - and the repo itself
  says some unformalized results may have issues.
- The arithmetic tensor geometry bound is asymptotic and stated for exact
  integer-error tensors; applying it to our float KV or to B243 quantization
  would be a forced analogy, not a measurement.
- Nothing here changed a XENO decision. The honest summary: the geometry is
  elegant, the one computable gem is a cost function we already dominate
  with cheaper statistics on our data.
