# XENO Colab & GPU Notebooks (`papers/notebooks/`)

## Canonical Notebooks (Start Here)

| Notebook | Target Hardware | Purpose |
|---|---|---|
| [`XENO_T4_V11_VOCAB_HORIZON_2STAGE.ipynb`](XENO_T4_V11_VOCAB_HORIZON_2STAGE.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bahira/xeno/blob/main/papers/notebooks/XENO_T4_V11_VOCAB_HORIZON_2STAGE.ipynb) | Colab Tesla T4 (`sm_75`) | **v1.1 `#68`**: Fused 2-Stage Coordinate Horizon CUDA kernel (`D=896` & `D=2048`). Archived run: [`t4_v11_vh2stage_2026-12-17.json`](../../docs/data/t4_v11_vh2stage_2026-12-17.json) (`26/26` exact, `58.57×`/`51.20×` clustered, `7.67%` real `lm_head`). |
| [`XENO_T4_V11_KV_BRIDGE_PPL.ipynb`](XENO_T4_V11_KV_BRIDGE_PPL.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bahira/xeno/blob/main/papers/notebooks/XENO_T4_V11_KV_BRIDGE_PPL.ipynb) | Colab Tesla T4 (Free 12.7 GB RAM) | **v1.1 `#71`**: Real WikiText-2 PPL for Adjoint Plato KV Bridge (fixed `vb_inverse`). Archived run: [`t4_v11_kv_bridge_ppl_2026-12-17.json`](../../docs/data/t4_v11_kv_bridge_ppl_2026-12-17.json) (`+4.96%` PPL `0.5B→0.5B-Instruct`, honest negative on `0.5B→1.5B`). |
| [`XENO_T4_FTQ_VS_XENO_PARETO.ipynb`](XENO_T4_FTQ_VS_XENO_PARETO.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bahira/xeno/blob/main/papers/notebooks/XENO_T4_FTQ_VS_XENO_PARETO.ipynb) | Colab Tesla T4 (Free 12.7 GB RAM) | **Pareto & Hybrid Lab**: Real WikiText-2 PPL (`xenocodec` lossless vs quantization & `+ XENO-Head`). Archived run: [`t4_ftq_vs_xeno_pareto_2026-12-17.json`](../../docs/data/t4_ftq_vs_xeno_pareto_2026-12-17.json) (`11.12 bpw`, `ΔPPL=0`, `−27%`/`−39.5%` PPL error with `+ XENO-Head`). |
| [`XENO_T4_V1_FINALIZER_2026-12-16.ipynb`](XENO_T4_V1_FINALIZER_2026-12-16.ipynb) | Colab Tesla T4 (Free 12.7 GB RAM) | **v1.0 Finalizer**: Fused CUDA `xeno_vocab_horizon` on real k-means-sorted `Qwen2.5-0.5B` LM-head (`#58`), post-RoPE real-KV pruning at `T=4096/8192` (`#59`), real-model Adjoint Plato KV-Cache Bridge `0.5B → 1.5B` (`#64` #3), and pinned H2D double-buffered pager (`#64` #7). |
| [`XENO_T4_MASTER_BENCHMARK_2026-12-16.ipynb`](XENO_T4_MASTER_BENCHMARK_2026-12-16.ipynb) | Colab Tesla T4 (Free 12.7 GB or High-RAM 51 GB) | **All-in-one T4 suite**: `Qwen2.5-0.5B/3B` tok/s (SDPA/compile/batch/NF4/speculative), exact XPv4 LM-head pruning + BF16 exponent audit, exact Hölder/XPv4 KV pruning, `Qwen4-35B-A3B UD-IQ2_XXS` GGUF audit & optional `llama.cpp` sweep. Archived run: [`docs/data/t4_master_2026-12-16.json`](../../docs/data/t4_master_2026-12-16.json). |
| [`XENO_T4_REPRODUCIBILITY.ipynb`](XENO_T4_REPRODUCIBILITY.ipynb) | Colab Tesla T4 (`sm_75`) | Builds `core/cuda/` (`ARCH=sm_75`) and verifies standalone CUDA kernels: `xeno_top7_3bit_v2`, `xeno_holder_kv`, `xeno_wave3d`, and `xeno_vocab_horizon`. |
| [`XENO_T4_NEXT_2026_12_15.ipynb`](XENO_T4_NEXT_2026_12_15.ipynb) | Colab Tesla T4 (`sm_75`) | Executed next-wave suite: CUDA repro + Top15 clock throttling + 2-pass XL reduction (`85.01×`) + pinned H2D (`98.8%` overlap) + WASM. Archived run: [`docs/data/t4_next_2026-12-15.json`](../../docs/data/t4_next_2026-12-15.json). |
| [`XENO_DGX_Spark.ipynb`](XENO_DGX_Spark.ipynb) | NVIDIA DGX Spark (`sm_121`, GB10 128 GB unified) | Lossless `Qwen4-35B-A3B` `.xnt` (`75.38 GB`) & native CUDA validation on GB10 (pending live `sm_121` run, `#62`). |

## Standalone Focused Notebooks
- [`xeno_t4_tokens_per_second.ipynb`](xeno_t4_tokens_per_second.ipynb) — Focused T4 throughput multipliers (`Qwen2.5-0.5B` & `3B`, NF4, speculative decoding).
- [`xeno_qwen4_iq2_t4.ipynb`](xeno_qwen4_iq2_t4.ipynb) — Focused `Qwen4-35B-A3B UD-IQ2_XXS` shard audit + `llama.cpp` `--n-cpu-moe` sweep.
- [`XENO_KV_Holder_T4.ipynb`](XENO_KV_Holder_T4.ipynb) — Focused exact KV-cache pruning (`Hölder` vs `XPv4 AABB`) + `llama.cpp` patch sketch.
- [`XENO_PLATO_QUANT_T4.ipynb`](XENO_PLATO_QUANT_T4.ipynb) — Plato's Key 2-bit student vs BF16 teacher alignment lab.
- [`XENO_XL_SPEAR_AUTO_GPU_T4.ipynb`](XENO_XL_SPEAR_AUTO_GPU_T4.ipynb) & [`XENO_XPv4_GPU_T4.ipynb`](XENO_XPv4_GPU_T4.ipynb) — XL/SPEAR and XPv4 multi-domain GPU labs.

## Archive
Superseded legacy notebooks are preserved in [`archive/`](archive/) for historical auditability.
