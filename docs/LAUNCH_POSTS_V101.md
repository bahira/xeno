# XENO v1.0.1 — Ready-to-Paste Launch Posts

All numbers below are backed by archived runs in `docs/data/` and passing CI/Lean 4 workflows.

---

## 1. Show HN

**Title:**
`Show HN: XENO – Bit-exact lossless BF16 compression (-33.7%) & out-of-core exact Top-K in C99`

**Body:**
Hi HN,

I built **XENO** (`pip install xenocodec`, MIT license) — a zero-dependency C99/SIMD (`AVX2` / `AVX-512` / `ARM64 NEON`) + standalone CUDA (`sm_75`) toolkit for bit-exact lossless `BF16` weight compression, out-of-core exact Top-K retrieval, and cryptographic checkpoint verification.

**What works today (`v1.0.1`):**
1. **Lossless `BF16` compression (`memcmp == 0`)**: Splits BF16 exponent and sign/mantissa planes to shrink checkpoints by **~33%** (`Qwen4-35B-A3B`: `113.65 GB → 75.38 GB`, `33/33` shards SHA-256 verified on HF; `Qwen2.5-0.5B-Instruct`: `11.12 bpw`, `ΔPPL = 0.000000`) at `186–340×` faster encode than `lzma-9`. Also ships a drop-in `.safetensors` compressor and a Freivalds $F_{2^{61}-1}$ + SHA-256 tamperproof vault.
2. **Out-of-core exact Top-K (`XPv4Mmap`)**: 4 KiB-paged dual-bound (`AABB ∩ L2-ball`) index with **314× less RAM** (`0.88 MiB` for 1M vectors) and **0 recall misses** vs brute force, plus optional secret FWHT rotation (`ortho_seed`) and a 5-line JSON pure-C99 MCP server (`xeno-xpv4-mcp`).
3. **Formal proofs & honest negative controls**: Core decoder invariants type-check in Lean 4 (`v4.36.0`), and we publish negative results alongside wins:
   - Exact geometric pruning on GPU gets **`58.6×`** on clustered vectors (`D=896`) and **`19.6×`** on long-context KV, but only **`7.7%`** tail pruning on near-isotropic real `lm_head` weights (`0.39×` vs cuBLAS FP16).
   - Adjoint Procrustes KV-cache reuse (zero re-prefill) gets **`+4.96%` PPL** between same-architecture siblings (`Qwen2.5-0.5B → 0.5B-Instruct`), but breaks across independently pretrained capacities (`0.5B → 1.5B`).

Repo: https://github.com/bahira/xeno  
PyPI: `pip install xenocodec` (wheels for Linux x86_64/arm64, macOS arm64, Windows, Python 3.10–3.13)  
Interactive Hub: https://bahira.github.io/xeno/

Happy to answer any questions on the SIMD codecs, dual-bound pruning, or the negative controls!

---

## 2. r/LocalLLaMA

**Title:**
`[Release] XENO v1.0.1 (MIT): pip install xenocodec — bit-exact lossless BF16 compression (-33.7%, memcmp==0), drop-in Safetensors/HF checkpoints, Freivalds vault & honest T4 benchmarks`

**Body:**
Just shipped **XENO v1.0.1** (`pip install xenocodec`, MIT):

- **Lossless BF16 (`memcmp == 0`, zero PPL drift):**
  - `Qwen4-35B-A3B` (33 shards): **`113.65 GB → 75.38 GB` (`66.32%`)**, every tensor SHA-256 verified (`ichibanm/Qwen4-35B-A3B-XENO`).
  - `Qwen2.5-0.5B-Instruct` on Colab T4 + AVX-512: **`11.12 bpw` (`69.47%`)**, WikiText-2 **`PPL = 8.9855` (`ΔPPL = 0.000000`)**.
  - Keeping `embed_tokens` + `lm_head` in XENO BF16 lossless (`+ XENO-Head`) while quantizing the body cuts 4-bit PPL error by **−27%** and 3-bit PPL by **−39.5%**.
- **Out-of-core exact retrieval (`XPv4Mmap` + C99 MCP server):** `314×` RAM cut (`0.88 MiB` for 1M vectors), `0` recall misses, optional private FWHT (`ortho_seed`).
- **Honest T4 results & negative controls (all archived in `docs/data/`):**
  - ✅ Same-architecture zero-reprefill KV bridge (`Qwen2.5-0.5B → 0.5B-Instruct`): **`+4.96%` PPL** (`0.932` cosine, `198/256` argmax vs `130,900` shuffled).
  - ❌ Cross-capacity KV bridge (`0.5B 24L/64D → 1.5B 28L/128D`): fails end-to-end PPL (`12.32 → 14,024`) despite `42.86%` KV memory.
  - ✅ Clustered GPU exact pruning (`58.6×` at `D=896`, `51.2×` at `D=2048`) & Hölder KV (`19.6×`), ❌ real `lm_head` stays faster on cuBLAS FP16 (`7.67%` tail pruned, `0.39×` vs cuBLAS).

```bash
pip install xenocodec
```

GitHub: https://github.com/bahira/xeno  
Colab T4 repro notebooks: https://github.com/bahira/xeno/tree/main/papers/notebooks

---

## 3. X / Twitter Thread (2 tweets)

**Tweet 1:**
Shipped **XENO v1.0.1** (`pip install xenocodec`, MIT):
- **−33.7%** lossless `BF16` checkpoints (`memcmp == 0`, `ΔPPL = 0.000000`, Freivalds $F_{2^{61}-1}$ tamperproof vault)
- **314×** RAM cut for exact out-of-core Top-K (`XPv4Mmap`, `0` misses) + 5-line C99 MCP server
- Wheels for Py 3.10–3.13 (incl. Colab)
https://github.com/bahira/xeno

**Tweet 2:**
We also publish our honest Tesla T4 negative controls:
- Adjoint KV Bridge (0 re-prefill): **+4.96% PPL** on `0.5B → 0.5B-Instruct`, fails on `0.5B → 1.5B`
- 2-Stage CUDA VocabHorizon: **58.6×** clustered / **19.6×** Hölder KV, but dense real `lm_head` stays faster on cuBLAS FP16
All JSON logs & Colab notebooks in `docs/data/` & `papers/notebooks/`.
