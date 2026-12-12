---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
pipeline_tag: text-generation
library_name: transformers
tags:
  - xeno
  - lossless-compression
  - bf16
  - safetensors
  - pytorch
  - text-generation
  - compression
---

# Qwen4-35B-A3B-XENO: Bit-Exact Lossless Weight Compression for Qwen4-35B-A3B

**Author:** Romain Abdel-Aal · **Date:** December 2026
**Base model:** [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0, Qwen team)
**Codec:** XENO × SuperSpear `v0.9.1` · [github.com/bahira/xeno-2765](https://github.com/bahira/xeno-2765) · [Release v0.9.1](https://github.com/bahira/xeno-2765/releases/tag/v0.9.1)

- **100% lossless (`sha256` & `memcmp == 0` verified per tensor):** NOT a lossy quantization (zero perplexity loss, bit-identical BF16 payload).
- **Direct streaming load — YES: no `.safetensors` disk unpacking required:** load `.xnt` shards straight into PyTorch / Hugging Face `transformers` memory via `mmap` tensor-by-tensor SIMD decompression (`0 bytes` of extra unpacked `.safetensors` written to SSD).
  The loader now decodes **in place** into the destination `torch.bfloat16` tensors (no NumPy staging copy, no 3× full-size copies) — see [Streaming load performance](#streaming-load-performance).
- **Compressed-RAM CPU compute & `v0.9.1` suite (optional):** the upstream [`xeno-2765`](https://github.com/bahira/xeno-2765) C99/AVX2/AVX-512 engine (`XenoV3Linear` `Mode 0x07` **`72.47–72.54%`** live RAM, zero-aware `tANS-11` **`66.40%`** storage, Prompt-Lookup Self-Speculative **`1.85×`** on CPU, `XPv4` 1M–4.19M retrieval, `XENO-OS` lazy VFS, `23/23` CTest + `10/10` CI jobs) supports computing directly from compressed BF16 weights without materializing full uncompressed weight matrices.
- **Stock GPU engines (`vLLM`, `SGLang`, `Ollama`):** standard third-party GPU engines that do not yet integrate `xeno` natively can either stream-load via `load_xnt_into_model()` or optionally rebuild standard `.safetensors` shards on disk.

## Abstract

We release the **XENO-compressed weights of Qwen4-35B-A3B**: the full 33-shard checkpoint,
packed tensor by tensor with the XENO BF16 codec, at **`113.65 GB → 75.38 GB`**
(**`66.32 %`**) with a **bit-identical BF16 payload** (`sha256` and `memcmp == 0`
verified per tensor). This is not a quantization: the decompressed weights are the
original ones, so there is no perplexity loss to trade against. The repository ships
what is needed to run the model today: **33/33 shards**, the tokenizer and config, and
a `mmap` streaming loader that decompresses shards directly into PyTorch / `transformers`
memory with **`0 B` of unpacked `.safetensors` written to disk**. We publish it so that
others can reproduce the result on their own hardware; §5 states exactly what to measure
and report.

## 1. What is released

| Artifact | Contents | Status |
|---|---|---|
| `model-NNNNN-of-00033.safetensors.xnt` | one `XNT1` container per source shard | **33/33 published** |
| `qwen4_xnt.py` | pack, `mmap` streaming loader (`iter_xnt_tensors`, `load_xnt_into_model`), benchmark, optional `.safetensors` unpack | included |
| tokenizer, config, processor and index | unchanged from the source repository | included |
| Uncompressed `.safetensors` | **not required** — streamed or rebuilt on demand | optional |

> Want upcoming models compressed faster? Sponsor GPU runtime on [Ko-fi](https://ko-fi.com/bahira) →

**Properties.**
- **Lossless:** `sha256` recorded per tensor and checked at pack time; `load_xnt_into_model(..., verify=True)` re-checks any shard on load.
- **Zero-disk loading:** shard-by-shard `mmap` + SIMD decode into RAM/VRAM.
- **Portable Arm64 path:** the codec now has a scalar fallback for Arm64 hosts (DGX Spark / Grace): same bytes, bit-exact, slower than the AVX2 kernels. AVX2 is used automatically on x86_64.
- **Compressed-RAM CPU compute (optional):** the upstream `xeno-2765` engine (`XenoV3Linear` `Mode 0x07` **`72.47–72.54 %`** live RAM, zero-aware `tANS-11` **`66.40 %`** storage, `XPv4`, `XENO-OS` lazy VFS, `23/23` CTest + `10/10` CI jobs) can compute from compressed BF16 weights without materializing full matrices.
- **Stock GPU engines (`vLLM`, `SGLang`, `Ollama`):** stream-load via `load_xnt_into_model()`, or rebuild standard shards on disk (§7).

## 2. Quick start on your GPU

```bash
pip install torch transformers safetensors numpy huggingface_hub
huggingface-cli download ichibanm/Qwen4-35B-A3B-XENO --local-dir ./Qwen4-35B-A3B-XENO
```

```python
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from qwen4_xnt import load_xnt_into_model

path = "./Qwen4-35B-A3B-XENO"
tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
config = AutoConfig.from_pretrained(path, trust_remote_code=True)
with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16, trust_remote_code=True)

# mmap + SIMD decode, shard by shard, straight into RAM/GPU (0 B unpacked on disk)
load_xnt_into_model(model, path, device="cuda", verify=True)
model.eval()

inputs = tok("Explain lossless weight compression in one sentence.", return_tensors="pt").to("cuda")
with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=64)
print(tok.decode(out[0], skip_special_tokens=True))
```

Lower-level tensor iteration:

```python
from qwen4_xnt import iter_xnt_tensors

for name, tensor in iter_xnt_tensors("model-00033-of-00033.safetensors.xnt", verify=True):
    ...  # bit-exact torch.bfloat16 tensor, decoded on the fly
```

## 3. Streaming load performance

Measured with `benchmarks/bench_xnt_load.py` (legacy loader = verbatim pre-`v0.9.1`
implementation kept as the baseline in the same file). 227.5 MB of BF16 weights
per shard, stored at **66.18 %**, every tensor SHA-256 verified on every run
(`0` mismatch — a mismatch aborts the run).

Host used for these numbers: 2 vCPU, `libxeno_core.so` built from
`core/xeno_cross.h` **without** OpenMP (`gcc -O3 -mavx2`, container ships no
OpenMP runtime), NVMe page cache hot.

| loader | s / shard | GB/s (raw BF16) | GB/s (file) | × |
|---|---|---|---|---|
| `legacy` (3 copies + `ctypes.string_at` digest) | 1.91 | 0.119 | 0.079 | 1.00× |
| `fast` (in-place decode, `memoryview` digest) | 1.72 | 0.133 | 0.088 | **1.11×** |
| `fast` + 2 Python threads (ctypes releases the GIL) | 0.86 | 0.263 | 0.174 | **2.21×** |

Breakdown on the same shard: in-place decode alone **0.152 GB/s** (this is the
`v7e` range decoder, a scalar loop: it *is* the bottleneck), SHA-256 of all
tensors **1.21 GB/s** (hashed from a `memoryview`, no copy), allocation + Python
overhead ≈ 12 % of the legacy time.

> **Update (2026-12-09):** that decoder is now **~2.0–2.2× faster** — block mode 3
> spreads the same symbol stream over 4 independent range coders over the same
> model. Measured on the codec benchmark: **0.70 GB/s vs 0.35 GB/s at 2 threads**,
> **0.35 vs 0.16 GB/s per core**, `memcmp == 0`, +0.06 pt of ratio. The table above
> was measured on the previous format, so the `0.152 GB/s` line no longer describes
> what `pack` produces today; reproduction and negative results in
> [`benchmarks/RESULTS_V7E_MULTISTREAM.md`](https://github.com/bahira/xeno-2765/blob/main/benchmarks/RESULTS_V7E_MULTISTREAM.md).

**Threading rule:** `xeno_decompress_bf16_best` already contains
`#pragma omp parallel for` over the 16 384-element blocks. When the codec is
built with OpenMP, one call already uses every core and a Python thread pool
only oversubscribes the CPU — `xeno_py.native.decompressor()` detects this
(`omp_get_max_threads`) and keeps the pool off; it only spawns threads when the
library has no OpenMP runtime (`force_threads=True` overrides, for measurement).
On an OpenMP build, expect the `fast` row to scale the same way the
`fast+threads` row does here.

### T4 validation (2026-12-11)

A Colab **Tesla T4** run (`sm_75`, 2 vCPU) decoded shard 33 of this repository
bit-exactly: **617 tensors, 0 mismatches, `67.11 %`**, at `0.073 GB/s` on that VM.
The same run rebuilt the `core/cuda` kernels for `sm_75` and passed them
(Top7 `×2.65`, Hölder `×19.20`, wave3d `×64.83`, `memcmp == 0`).
The `0.073 GB/s` is about 2× below the decode-only figure above; the cause is not
isolated yet (VM CPU, `verify=True`, or AVX2 availability). Full log in the
repository: `papers/notebooks/RESULTS_T4_QWEN4.md`, annexe C.

## 4. VRAM budget (stated honestly)

The uncompressed BF16 weights are **~114 GB**, so running the *full* model needs roughly
that much device memory — e.g. a 141 GB H100, or sharding across several GPUs. On a smaller
GPU you can still exercise the interesting parts: load and `verify=True` individual shards
(bit-exactness is per-tensor), or use the CPU/compressed-RAM path of the upstream engine.
The loader reduces *disk* footprint to 75.38 GB; it does not shrink the weights once decoded.

## 5. Test it on your GPU and report

This release is meant to be **replicated on hardware we do not own**. If you have a GPU,
please try it and open a **Discussion** on this page (or an issue on
[github.com/bahira/xeno-2765](https://github.com/bahira/xeno-2765/issues)) with:

```
GPU / VRAM:
verify=True result (mismatches):
load time / peak VRAM:
tokens/s (max_new_tokens=64, batch=1):
engine (transformers / vLLM / SGLang / other):
what failed, with traceback:
```

Negative results are as valuable as positive ones: they are how the loader and the
per-shard band get better characterized.

## 6. Measured ratios

| Scope | Raw → XENO | Ratio | Check |
|---|---|---:|---|
| Full model, 33/33 shards | `113.65 GB → 75.38 GB` | **`66.32 %`** | sizes from the HF repo tree; raw total from `model.safetensors.index.json` `metadata.total_size` |
| Shard 33 | `1,775,812,056 B → 1.19 GB` | **`67.11 %`** | 617 tensors, `0 mismatches`, full unpack |
| Observed shard band | shards 1–3 … 33 | **`66.2–67.1 %`** | read as a band: each shard's tensor mix varies |
| Generic raw-file codec (`xeno c`), shard 33 | — | `93.53 %` | the per-tensor BF16 path is what delivers the `~33 %` reduction |

## 7. Optional: rebuild standard `.safetensors` (for stock vLLM / SGLang / Ollama)

```bash
python qwen4_xnt.py unpack --shards 1-33
```

`unpack` rebuilds each shard with `safetensors.torch.save_file` and checks the `sha256`
of every tensor, printing `0 mismatches` when the reconstruction is bit-exact.

## 8. Container format (`XNT1`)

```text
b"XNT1" | u32 header_len (LE) | JSON header | concatenated blobs
```

Each JSON entry gives a tensor's `name`, `dtype`, `shape`, `method`
(`bf16` = XENO-compressed, `raw` = stored as-is), element count `n`, blob
lengths (`payload_len`, `off_len` / `data_len`), byte `offset` inside the body
and the `sha256` of the **original** tensor bytes. BF16 tensors are packed with
the XENO codec (`xeno_py.compress_bf16`, mode 3 by default); every other dtype is
stored raw. The format is unchanged by `v0.9.1`: every previously published shard
loads as-is.

## 9. Deux mesures honnêtes (2026-12-09)

Deux affirmations du catalogue ont été re-mesurées ici, sans réseau :

**1. Poids compressés en RAM (`XenoInfLinear`, Mode 0x07)** —
`benchmarks/RESULTS_XENO_INF_LINEAR.md` :

- RAM vivante : **71,71 %** des poids denses, `memcmp == 0` sur les 4 formes testées ;
- vitesse CPU : **0,24–0,58×** `F.linear` bf16 (2 vCPU, kernel AVX2 vs oneDNN) ;
- logits : équivalents, **pas bit-identiques** (accumulation fp32 dans un ordre différent, ≤ 1–3 ULP).

Conclusion : à utiliser pour **tenir en RAM**, pas pour gagner des tokens/s sur CPU.
Branché sur le chargeur : `from qwen4_xnt import attach_xnt_shard` (les poids ne sont
jamais matérialisés denses).

**2. Self-speculation CPU** — `benchmarks/RESULTS_SELFSPEC_CPU.md` :

| modèle | prompt | prompt-lookup | accept | exactitude |
|---|---|---|---|---|
| 6 couches, 3,8 M | répétitif | **2,10×** | 100 % | 64/64 |
| 6 couches, 3,8 M | aléatoire | **1,83×** | 78 % | 64/64 |
| 8 couches, 19,4 M | répétitif | **4,74×** | 91 % | 48/48 |

**+0 octet** de poids et de KV, parité greedy vérifiée par assertion. Le gain
croît avec le coût du forward ; le `layer-skip` zero-shot, lui, est **plus lent**
que l'AR (0 % d'acceptation) — documenté comme contrôle négatif, pas comme option.

## 10. Verification scope and limitations

- Every tensor's `sha256` is recorded in its header and verified at pack time.
- Shard 33 was fully unpack-verified (`0 mismatches`).
- A full unpack of all 33 shards was **not** run: it needs ~113 GB of free disk. Any shard you load with `verify=True` is re-checked.
- The full-model ratio is computed from repository file sizes and the index's total size, not from a single end-to-end unpack.

## 11. Attribution and links

- **Base model weights and tokenizer:** the Qwen team (`Qwen/Qwen4-35B-A3B`, Apache-2.0). See `LICENSE`.
- **XENO × SuperSpear engine, C99/AVX2 kernels and benchmarks:** [github.com/bahira/xeno-2765](https://github.com/bahira/xeno-2765)
- **Support:** [ko-fi.com/bahira](https://ko-fi.com/bahira)
