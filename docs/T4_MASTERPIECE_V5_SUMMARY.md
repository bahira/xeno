# XENO x Qwen4 x CUDA sm_75 — Tesla T4 Masterpiece v5 Summary

## 1. Core v5 Innovations (Tesla T4 sm_75)
- **PTX PRMT Fix (`0x7770u | code`)**: 1-instruction Turing `__byte_perm` exponent lookup with 100% bit-exact BF16 parity.
- **Zero-Scatter Decompress v3 (Block-CSR in Shared Memory)**: patches exceptions in 4 KB smem before 100% coalesced `STG.E.128` stores.
- **Fused GEMV v5 & PyTorch `XenoLinear`**: Zero-Materialization, Zero-Copy (`data_ptr()`), -25% to -27% lossless BF16 VRAM.

## 2. Verified T4 Multi-Repo Baselines (`bahira/xeno` & `bahira/experiments`)
| Benchmark | Measured T4 Result | Verification |
|---|---|---|
| Qwen4-35B-A3B `UD-IQ2_XXS` + MTP-2 (`llama.cpp`) | **61.63 tok/s** (56.15 tok/s warm stream, TTFT 0.090 s, 12.6 GiB VRAM) | 90.0% deterministic accuracy (18/20) |
| Qwen2.5-0.5B Lossless CUDAGraph (`Top15-4Bit`) | **148.1 tok/s** (B=1) / **15,356 tok/s** (B=1024), -24.7% VRAM | Exact 68/68 |
| Top7-3Bit GPU Coalesced (`4096x8192` BF16) | **0.209 ms** (222.2 GB/s phys VRAM / 320.4 GB/s BF16 eq., x3.28) | Bit-exact |
| CUDA Holder KV Pruning (524K tokens) | **0.096 ms** (97.50% pruned, **x16.48**) | Recall 100% |
| XENO-WAVE 3D (`512^3` voxels) | **2.08 ms** (**x55.67**, VRAM x63.1) | `memcmp == 0` |
| Associative `int64` Bucketing & Freivalds F_(2^61-1) | 1T == 8T (`0.000e+00` drift) / `honest=1, 1bit_cheat=0` | 100% PASS |
| Experiments (`nb_t4_all`) | Hillis-Steele **x2500.03**, Tree Attn **x25.90**, Min-p **x10.27** | L_inf <= 9.54e-07 |
