# Compatibility matrix

What is demonstrated in this repository, and what is not. "Demonstrated" means
a test, benchmark or published run exists in the repo; it does not mean every
configuration was tested.

## Models (end-to-end checkpoints)

| Model | Status | Evidence |
|---|---|---|
| `Qwen2.5-0.5B` (dense) | **Demonstrated** | `290/290` BF16 tensors `memcmp == 0`, `66.40 %` storage / `72.54 %` live RAM; `llama.cpp` hook 169/169 matrices |
| `Qwen4-35B-A3B` (MoE) | **Demonstrated** | 33/33 shards, `66.32 %` (`113.65 → 75.38 GB`), HF artifact |
| Qwen3 / Llama GGUF shapes | **Loader-level only** | `integrations/llm.asm/` inspect/VRAM-plan tests |
| Huginn (32-loop KV) | **Kernel-level only** | LoopMax KV benchmark, not a full checkpoint |
| GLM-5.x | **Not demonstrated** | no integration exists |
| Other architectures | **Not demonstrated** | do not assume support |

The `.xnt` loader itself is architecture-agnostic (it restores a state dict),
but a model is only "supported" here once a real checkpoint has been packed and
loaded.

## CPU

| Platform | Status |
|---|---|
| x86_64 AVX2 / AVX-512 | **Optimized and tested** (CI: GCC 13, Clang 18, MinGW64) |
| Arm64 / aarch64 (DGX Spark, Grace) | **`xeno_py` codec and `.xnt` loader only**, portable scalar fallback, bit-exact, slower; full CMake/CTest suite is x86-only |
| NEON-optimized kernels | **Not implemented** |

## GPU

| Platform | Status |
|---|---|
| Tesla T4 (`sm_75`) | **Validated** for the 6 standalone kernels in `core/cuda/` |
| DGX Spark Blackwell (`sm_121`) | **Not validated** for those kernels; vLLM on GB10 is documented separately in `recipes/dgx-spark/` |

## Formats

| Format | Status |
|---|---|
| `.xnt` (`XNT1`) | XENO's own container. Read by `xnt.py`; **not** readable by ExLlamaV3, vLLM or SGLang directly |
| safetensors | Supported as input (`pack`) and output (`unpack`) |
| GGUF | Loader support in `integrations/llm.asm/` for Qwen3/Llama shapes |
| EXL3 / `mul1` | **Not produced.** EXL3 is studied only as an inspiration in `benchmarks/RESULTS_WHT.md` |

## Numeric modes

| Path | Exactness |
|---|---|
| BF16 storage / RAM / `.xnt` | **Lossless**, `memcmp == 0` |
| XENO-Q6 / Q8, progressive T0/T1 | **Lossy by design**, labelled as such |
| Compressed-RAM PyTorch linear | Weights exact; logits equivalent, not bit-identical (≤ 1–3 ULP) |

## Memory expectation

`72.54 %` live RAM is a ~1.4× capacity gain, not a 4× one. A BF16 checkpoint
that is far larger than the machine's RAM still does not fit; the dense `.xnt`
loader materialises the weights once decoded.
