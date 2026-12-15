# Universal XENO + Plato's Key Transposition Benchmark (`Anurich/Jeeves-Small-95M` & `LiquidAI/LFM3-1.7B`)

Date: `2026-12-15` · Tool: [`tools/xeno_transpose.py`](../tools/xeno_transpose.py) · Raw telemetry: [`docs/data/transpose_jeeves_95m.json`](data/transpose_jeeves_95m.json) & [`docs/data/transpose_lfm3_1_7b.json`](data/transpose_lfm3_1_7b.json).

`tools/xeno_transpose.py` inspects arbitrary local Hugging Face `.safetensors` checkpoints without architecture-specific code (covering custom `early_layers.*` Transformers like `Jeeves-Small-95M` and hybrid conv/attention SSM models like `LiquidAI/LFM3-1.7B`).

---

## 1. Cross-Model Summary

| Model | `xeno_py.v7` Lossless (`memcmp == 0`) | Plato's Key / FWHT 4-bit RMSE Gain | Plato's Key / FWHT 2-bit RMSE Gain | `VocabHorizon` (`lm_head` / `embed_tokens`, `synthetic_rmsnorm_mixed`) |
|---|---|---|---|---|
| **`LiquidAI/LFM3-1.7B`** (native `BF16`, 32 matrices / `1086.12 MiB`) | **`66.57%`** (`723.08 MiB`, **`32/32`** exact) | **`−24.20%`** mean (up to **`−38.52%`**) | **`−32.94%`** mean (up to **`−49.61%`**) | `128,000 × 2048` (`0` misses, fallback `4/4`, `30.286 ms` vs `30.309 ms` = `1.00×`) |
| **`Anurich/Jeeves-Small-95M`** (`F32→BF16`, 64 matrices / `60.96 MiB`) | **`67.24%`** (`40.99 MiB`, **`64/64`** exact) | **`−1.67%`** mean (up to `−10.06%`) | **`−3.90%`** mean (up to `−15.03%`) | `32,000 × 576` (`0` misses, fallback `4/4`, `2.535 ms` vs `2.726 ms` = `1.07×`) |

---

## 2. Why `LiquidAI/LFM3-1.7B` Gains `−24.20%` (4-bit) and `−32.94%` (2-bit) from FWHT / Plato's Key

Hybrid conv + attention projections in `LiquidAI/LFM3-1.7B` contain heavy channel outliers under naive symmetric per-row quantization (`naive_rel_rmse` up to `0.227` at 4-bit and `1.421` at 2-bit). Applying a unitary Walsh-Hadamard orthogonal rotation (same mathematical family as XENO's private FWHT `ortho_seed` and TensorFold 1.4.4's `TFQ8R` rotated integer codec) flattens `fwht_rel_rmse` to a tight `0.139–0.141` (4-bit) and `0.710–0.721` (2-bit):

| Tensor (`LiquidAI/LFM3-1.7B`, `bfloat16`) | Shape | 4-bit Naive → FWHT | 4-bit Gain | 2-bit Naive → FWHT | 2-bit Gain |
|---|---|---|---|---|---|
| `model.layers.0.conv.out_proj.weight` | `[2048, 2048]` | `0.1584 → 0.1400` | `−11.63%` | `0.8568 → 0.7148` | `−16.57%` |
| `model.layers.1.conv.out_proj.weight` | `[2048, 2048]` | `0.1673 → 0.1389` | `−16.99%` | `0.9443 → 0.7099` | `−24.82%` |
| `model.layers.10.self_attn.k_proj.weight` | `[512, 2048]` | `0.2225 → 0.1393` | **`−37.40%`** | `1.3835 → 0.7129` | **`−48.47%`** |
| `model.layers.10.self_attn.o_proj.weight` | `[2048, 2048]` | `0.1741 → 0.1405` | `−19.32%` | `0.9944 → 0.7205` | `−27.55%` |
| `model.layers.10.self_attn.q_proj.weight` | `[2048, 2048]` | `0.1765 → 0.1401` | `−20.62%` | `1.0027 → 0.7184` | `−28.35%` |
| `model.layers.10.self_attn.v_proj.weight` | `[512, 2048]` | `0.1801 → 0.1407` | `−21.88%` | `1.0450 → 0.7215` | `−30.96%` |
| `model.layers.11.conv.out_proj.weight` | `[2048, 2048]` | `0.2273 → 0.1397` | **`−38.52%`** | `1.4208 → 0.7159` | **`−49.61%`** |
| `model.layers.12.self_attn.k_proj.weight` | `[512, 2048]` | `0.1928 → 0.1404` | `−27.22%` | `1.1451 → 0.7193` | `−37.19%` |

---

## 3. Honest Boundaries

- **Synthetic vs real activations on `VocabHorizon`:** Using `synthetic_rmsnorm_mixed` query vectors, `VocabHorizon` safely triggered its dense fallback (`4/4` fallbacks, `0` argmax or top-10 misses) on both `Jeeves-Small-95M` (`32,000 × 576`, `1.07×` argmax / `0.52×` top-10) and `LFM3-1.7B` (`128,000 × 2048`, `1.00×` argmax / `0.39×` top-10). Real forward-pass hidden states (which are strongly peaked in logit space, as in [`VALIDATION_REAL_QWEN_2026-12-15.md`](VALIDATION_REAL_QWEN_2026-12-15.md) where `Qwen2.5-0.5B` achieved `49.08%` certified rows pruned) are required to trigger horizon pruning.
- **Weight-space vs activation-space variance:** On `Jeeves-Small-95M` (`float32` projected to `BF16` for v7 packing), weights already have low channel outlier skew, so FWHT rotation yielded modest `−1.67%` (4-bit) / `−3.90%` (2-bit) average gains (`o_proj` up to `−15.03%`, `k_proj` `−7.97%` negative on layer 0).
- **Relevance to TensorFold (`mlx_tf` / `vulkan_tf` / `TFQ8R`):** The `LFM3-1.7B` measurements confirm that **two-thirds (`66.57%`) lossless storage** via `xeno_py.v7` pairs directly with **`−24.20%` to `−38.52%` lower 4-bit quantization error** from FWHT preconditioning on LiquidAI's conv + attention projections.

---

## 4. Adjoint Plato's Key (Codex §4.4, Rectangular Procrustes & Zero-Rebuild Retrieval)

`tools/xeno_transpose.py` now fits centered rectangular Procrustes SVD ($B \approx \mu_B + s (A - \mu_A) R^T$, $R \in \mathbb{R}^{d_B \times d_A}$, $R^T R = I_{d_A}$) and evaluates **zero-rebuild Top-K retrieval** over the frozen bank $K_A$ via the query adjoint $Q_{A,\text{adj}} = R^T Q_B$ (matching `tests/test_xpv4_codex_v8.c` §4.4, raw log: [`docs/data/transpose_adjoint_jeeves_lfm3.json`](data/transpose_adjoint_jeeves_lfm3.json)).

| Mode | Dimensions | Anchors | `s_fit` (`s_true`) | Orthogonality Error `||R^T R − I||_F` | Query Cosine | 0-Rebuild Top-1 | 0-Rebuild Top-10 |
|---|---|---|---|---|---|---|---|
| **`same_model_q4_to_bf16_zero_rebuild`** (`Jeeves` `lm_head.weight`, 4-bit bank ↔ `FP32` query) | `576 → 576` | `512` | `0.97272` | **`8.260e-14`** | `0.708599` | **`16/16`** | `5/16` (`≥8/10` overlap) |
| **`real_bank_rectangular_zero_rebuild`** (`Jeeves` `8,192` real `lm_head` vectors → `LFM3` width) | `576 → 2048` | `1,280` | `1.87619` (`1.85`) | **`1.115e-13`** | **`0.996615`** | **`16/16`** | `10/16` (exact `10/10`) |
| **`cross_model_shared_tokens`** (`Jeeves` `32,000` bank ↔ held-out `LFM3-1.7B` tokens, `8,191` shared) | `576 → 2048` | `1,638` (`410` held-out) | `0.69463` | **`1.158e-13`** | `0.33796` | **`211/410` (`51.5%`)** | **`390/410` (`95.1%`)** |

- **Empirical cross-architecture Platonic alignment (`cross_model_shared_tokens`):** Over `410` unseen held-out shared tokens (out of `8,191` shared vocabulary strings between custom `Anurich/Jeeves-Small-95M` and hybrid `LiquidAI/LFM3-1.7B`), a single rectangular orthogonal map $R^T Q_{\text{LFM3}}$ retrieves the exact token across the entire `32,000`-row `Jeeves` bank in Top-1 **`51.5%`** (`211/410`) and Top-10 **`95.1%`** (`390/410`) with **zero index rebuild**.

---

## Reproduce

```bash
python tools/xeno_transpose.py --model Anurich/Jeeves-Small-95M --local-only --max-tensors 64 --out docs/data/transpose_jeeves_95m.json
python tools/xeno_transpose.py --model LiquidAI/LFM3-1.7B --local-only --max-tensors 32 --out docs/data/transpose_lfm3_1_7b.json
python tools/xeno_transpose.py --model Anurich/Jeeves-Small-95M --adjoint-target LiquidAI/LFM3-1.7B --local-only --max-tensors 16 --out docs/data/transpose_adjoint_jeeves_lfm3.json
```
