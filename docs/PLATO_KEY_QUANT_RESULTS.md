# Plato key vs quantization (Qwen2.5-0.5B-Instruct)

What is measured: whether a per-layer **orthogonal Procrustes rotation + scale** fitted
between the teacher's and a quantized student's hidden states (the "Plato key" (R, s))
reduces the held-out hidden-state error of the student.

Method (`benchmarks/plato_key_quant.py`): 16 short texts, 8 used to fit, 8 held out.
Every `nn.Linear` weight is quantized per output row on a symmetric grid
(`2**bits` levels spanning `[-absmax, absmax]`). For each hidden-state index we fit
`B ~ s * A @ R.T` (Procrustes, R orthogonal) on the fit texts and report relative
errors on the held-out texts:

- `none`: raw student hidden state vs teacher
- `scale`: best single scalar `s0` only
- `key`: the full fitted key (rotation R and scale s)
- `orth(R) = ||R.T R - I||`: the rotation is orthogonal to machine precision (~6.4e-14)

This is a hidden-state reconstruction error, **not** an end-to-end perplexity or accuracy
claim.

## Summary (mean over layers 1-24, held-out)

| student | none | scale | key | key vs none |
|---|---:|---:|---:|---:|
| 2-bit | 1.12669 | 0.99730 | 1.00496 | +10.8% |
| 4-bit | 0.27872 | 0.25328 | 0.24559 | +11.9% |

## Verdict

- The key correction cuts the held-out error by ~11-12% at both precisions compared to
  no correction.
- At **2-bit** a plain scalar is slightly better than the full key (0.9973 vs 1.0050):
  the rotation adds nothing once the error is dominated by quantization noise.
- At **4-bit** the full key is the best of the three (0.2456 vs 0.2533 for the scalar):
  the rotation pays off when the residual noise is smaller.
- The fitted scale is ~1.18 on the middle layers of the 4-bit student (s0 ~1.17), i.e.
  the dominant correction is a scale, the rotation is a second-order refinement.

Limits: one small model, 16 short texts, per-layer hidden states only; no perplexity
evaluation exists yet in this repo (same gap as roadmap #6).
