# XPv4 / XENO-PHOTON on real attention: Qwen2.5-0.5B-Instruct

Goal: check whether the page/chunk dual bound (`min(AABB, Ball)`) actually
prunes on real LLM attention, instead of on the synthetic clustered needles
used in the repositories. Model used: **Qwen2.5-0.5B-Instruct** (local cache,
CPU), 24 layers, hidden 896, 14 query heads, 2 KV heads, head_dim 64.

Vectors are the real **post-RoPE** Q and K that the model's attention uses:
`torch.nn.functional.scaled_dot_product_attention` is wrapped and its `(q, k)`
arguments are recorded for one layer (`extract_kv.py`). Prompt: 2048 tokens of
local Markdown documentation.

## Files

| File | Purpose |
|------|---------|
| `extract_kv.py` | Runs the model, saves post-RoPE `q,k` (`kv_layer<L>.npz`). |
| `validate_real.py` | Exact top-k guarantee, dual vs box vs ball, TriStream T0, XENO-SORT. |
| `check_ledger_claims.py` | XENO-PHOTON ledger: tail-bound arithmetic, multi-agent non-collapse under an injected needle, `beta_c(N)` crystallisation. |
| `chunk_curve.py` | Chunk-size vs work tradeoff (work in dot-equivalents). |
| `cluster_order.py` | Token order vs SimHash order vs k-means order. |
| `d128_check.py` | Same bound at D=128 (two KV heads concatenated). |
| `test_libxpv4_real.py` | The compiled `libxpv4.dll` engine on real keys. |
| `codec_real.py` | BF16 weights: xeno vs zstd-19 vs deflate-9. |
| `papers_upgrade.py` | Quantized bounds, `UB_ball,L2`, PCA dimensions, KD-Quickselect (`--kd`, **off par défaut** sur KV réel, règle P2 item 1), bucket cancellation. |
| `phi32_verify.c` | Exhaustive `2^32` check of the `phi32` bijection and `Z`. |

Run: `python <script>.py [layer] [n_queries] [k]`. No network is used.

## Result 1: the bound is exact

Across every layer (0, 12, 23), head, query and chunk size tested, the number
of top-k keys missed by the pruned search is **0**. The bound never
under-estimates a block maximum; that part of the theorem holds on real data.

## Result 2: it barely prunes (the main finding)

Work is counted in dot-equivalents: `opened_chunks * chunk + n_chunks`
(a bound over 64 dims costs about one dot).

| layer | top-k | chunk=16 speedup | best speedup (chunk) |
|-------|-------|------------------|---------------------|
| 0  | 1  | 1.43x | 2.84x (chunk 4) |
| 12 | 1  | 0.99x | 2.31x (chunk 4) |
| 23 | 1  | 0.99x | 1.29x (chunk 4) |
| 0  | 32 | 1.06x | 1.56x (chunk 2) |
| 12 | 32 | 0.94x | 1.27x (chunk 2) |
| 23 | 32 | 0.95x | 1.07x (chunk 2) |

At the repository's chunk size of 16 there is essentially **no gain**
(0.94x-1.43x). The best case over all layers is **2.84x** at chunk=4.
The synthetic clustered benchmark reported 65x; that does not transfer to real
keys.

Why: real keys are anisotropic (mean pairwise cosine 0.46-0.51, key norms
15-19), so a block of 16 keys spans a wide per-dimension box, and the ball
radius is large compared to the gap between the best score and the k-th score.

## Result 3: reordering and centering do not fix it

- **XENO-SORT** (SimHash-20 + Gray + radix) on real keys: average page radius
  **increases** by +6.1% / +9.8% (layer 12, two heads). On synthetic data it
  decreased.
- **k-means order** (clusters of 16) and **SimHash order**: opened fraction
  stays 99-100% (layer 12, full cache diagnostic).
- **Mean-centering** (removing the sink direction, constant added back): no
  change (88-100% opened).

## Result 4: TriStream T0 and the compiled engine

- **T0 (25% of dims by energy), layer 12**: energy captured 95.2% and 98.0%,
  but argmax agreement only 6/64 and 31/64, softmax cosine 0.108 and 0.499,
  dlogZ 0.043 and 0.160. High energy does not preserve the argmax.
- **`libxpv4.dll` (the compiled engine, INT8)**: 62/64 argmax matches against a
  float64 brute force. The 2 differences are INT8 approximation on near-ties
  (every chunk is opened, so they are not pruning errors). Mean chunks opened
  128/128.

## Result 5: real BF16 weights (the codec side)

`codec_real.py`, on the 290 BF16 tensors of Qwen2.5-0.5B-Instruct
(988 065 536 B raw), compressed with `bin/xeno.exe p` (the BF16 router):

| codec | size | ratio |
|-------|------|-------|
| xeno (router) | 658 264 374 B | **66.62%** |
| zstd-19 | 739 294 560 B | 74.82% |
| deflate-9 | 783 864 185 B | 79.33% |

xeno is **1.123x** smaller than zstd-19 and **1.191x** smaller than deflate.
This is on real weights, not the synthetic `N(0, 0.02^2)` distribution the
paper's ratio table uses (65.98%-66.22% for v6). ZipNN is not installed on
this machine, so it is not compared.

## Result 6: quantized dual bounds (XPv4 Thm 1-2) on real keys

`papers_upgrade.py`, int16 query / int8 block, `eta = 1+1e-6`, `M_Q = 32767`,
`R_B` centered on the quantized centroid `mu_hat`:

- violations of `UB_box` against the true block maximum: **0** (layer 12, 0 and 23);
- violations of `UB_ball`: **0** once `R_B = eta max ||K - mu_hat||` is used
  (centering `R_B` on the exact mean instead gave 1 violation: an
  implementation error, not a theorem error);
- top-1 chunks opened: box 92.35%, ball 99.70%, dual 92.35% (layer 12).

The theorems hold on real data; the pruning is still weak for the
inner-product bound.

## Result 7: isometric Euclidean bound `UB_ball,L2` (XPv4 Thm 4)

`sigma` is the noise scale, `beta = 1/sigma^2`, query `x = K_i + sigma * noise`,
tail cutoff `m_best - 28`, chunk = 16. Fraction of chunks opened:

| sigma | layer 0 | layer 12 | layer 23 |
|-------|---------|----------|----------|
| 2.500 | 20.00% | 100.00% | 100.00% |
| 0.250 | 1.17% | 14.26% | 58.91% |
| 0.120 | 0.78% | 6.64% | 36.95% |
| 0.035 | 0.78% | 3.65% | 22.66% |
| 0.025 | 0.78% | 3.26% | 21.48% |

This is the one bound that **does prune on real keys**, across all three
layers, once `sigma` is below the key spacing (`N_eff` is already 1.00 at
`sigma = 0.25`). At large `sigma` the posterior is broad and nothing is pruned,
as XENO-SCHROEDINGER-FLOW predicts.

## Result 8: KD-Quickselect partitioning (XPv4 Sec 4.1) - negative here

Building pages by recursive median split on the max-spread coordinate
(leaf = 16) does **not** help the L2 open rate on real keys:

| layer | token order radius / open | KD order radius / open |
|-------|--------------------------|------------------------|
| 0  | 31.61 / 0.78% | 36.42 / 2.27% |
| 12 | 13.43 / 3.12% | 12.79 / 15.04% |
| 23 | 15.49 / 21.09% | 16.51 / 42.58% |

The average page radius goes down only on layer 12, and the opened fraction
goes up on every layer. Token order (temporal locality) is better here.
Re-mesure opt-in : `python papers_upgrade.py --kd` (section 4 off par défaut depuis
2026-12-20, règle P2 item 1 : KD-tree sur KV réel derrière flag).

## Result 9: exhaustive phi32 bijection (XENO paper Sec 5.1)

`phi32_verify.c`, compiled with `gcc -O2`, loops over all `2^32` bit patterns:

```
phi32: inverse errors 0 | order errors 0 | Z inverse errors 0
RESULT: PASS
```

`phi32` is a bijection, is strictly order-preserving with respect to the
IEEE total order (including `-0.0 < +0.0`), and `Z` is its own inverse.
The paper's claim is independently confirmed.

## Result 10: bucket-factored cancellation (XENO paper Sec 3.2)

On `[+1e18, 3.141593, -1e18]`: float32 sum `0.000000`, float64 sum
`0.000000`, exact integer bucket sum **`3.141593`**. The shared exponent
bucket cancels `+1e18 - 1e18` exactly before the final scaling, as claimed.

## Honest limits

- One model family, 0.5B, CPU, one prompt. Larger models and longer contexts
  are not measured.
- The work model charges one dot per bound; a real SIMD bound may cost 2-4
  dots, which would make the speedups lower still.
- `D=128` is obtained by concatenating the two KV heads (and two matching query
  heads); the score is the exact sum of both head scores.
