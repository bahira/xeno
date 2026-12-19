# Quantization recipe: what fits where

**Artifact:** [ichibanm/Qwen4-35B-A3B-XENO](https://huggingface.co/ichibanm/Qwen4-35B-A3B-XENO)
(33/33 `.xnt` shards, `113.65 → 75.38 GB`, `66.32 %`, bit-exact BF16).
**Target:** any machine. This recipe is about running the model on hardware
smaller than the ~114 GB the BF16 weights need.

## 1. XENO is not a quantization

XENO is **lossless**: the `.xnt` payload decodes to the original BF16 bytes
(`sha256` + `memcmp == 0`). The `66.32 %` is storage, not precision.

- `.xnt` compresses **BF16** tensors. Tensors of any other dtype are stored
  `raw`, so wrapping an already-quantized model in `.xnt` saves almost nothing.
- Apply XENO to the **BF16 source**, then quantize after unpacking.
- `XenoInfLinear` (Mode 0x07) keeps the **exact** weights compressed in RAM
  (72.5 %) and computes from them. That is not quantization either, and this
  model still needs ~80 GB of RAM on that path.

The two techniques stack only as: `.xnt` for storage/transport → unpack →
quantize → run.

## 2. Estimated sizes

Checkpoint: `113.65 GB` BF16 (`model.safetensors.index.json`
`metadata.total_size`). Sizes below are `113.65 GB × bits / 16`, i.e.
estimates: real GGUF files carry metadata and per-block scales, so check the
actual file size.

| Format | bits/weight | est. GB | Quality | Produced by |
|---|---:|---:|---|---|
| BF16 | 16 | 113.7 | lossless (reference) | native / `load_xnt_into_model` |
| Q8_0 | 8.5 | 60.4 | near-lossless | llama.cpp |
| FP8 | 8 | 56.8 | near-lossless | vLLM |
| Q6_K | 6.56 | 46.6 | very good | llama.cpp |
| Q5_K_M | 5.67 | 40.3 | good | llama.cpp |
| Q4_K_M | 4.85 | 34.5 | good, usual default | llama.cpp |
| AWQ / GPTQ 4-bit | 4.25 | 30.2 | good, GPU only | vLLM |
| NF4 | 4.13 | 29.3 | fair | transformers + bitsandbytes |
| Q3_K_M | 3.91 | 27.8 | degraded | llama.cpp |
| Q2_K | 2.63 | 18.7 | poor | llama.cpp |
| IQ2_XXS | 2.06 | 14.6 | very poor | llama.cpp |

Add the **KV cache** on top (a few GB at 4k-8k context), plus OS/driver
overhead. On a GPU, reserve ~2 GB for CUDA.

## 3. What fits

With a 10 % reserve (`plan.py --memory N`):

| Memory | Best that fits | Reality |
|---|---|---|
| 16 GB RAM (laptop) | **nothing comfortably** | IQ2_XXS (14.6 GB) is borderline: mmap from disk, heavy swapping, very low speed on 2 cores |
| 24 GB VRAM | Q2_K (18.7 GB) | poor quality, but it runs |
| 32 GB | Q3_K_M (27.8 GB) | degraded |
| 48 GB | Q5_K_M (40.3 GB) | good |
| 64 GB | FP8 (56.8 GB) | near-lossless |
| 80 GB | Q8_0 (60.4 GB) | near-lossless |
| 128 GB unified (DGX Spark) | BF16 at the edge | see the dgx-spark recipe |
| 141 GB (H100) | BF16 | the full lossless artifact |

## 4. You cannot quantize on the small machine

Conversion needs the full BF16 model **on disk (~114 GB) and in RAM**:

- llama.cpp: `convert_hf_to_gguf.py` reads the whole checkpoint, then
  `llama-quantize` reads the BF16 GGUF.
- AWQ / GPTQ: the model is loaded before calibration.

So on a 16 GB laptop the practical path is to **download an existing
quantized GGUF** of Qwen4-35B-A3B, not to build one. XENO's role here is
download size: 75.38 GB instead of 113.65 GB for the BF16 source, but unpacking
still needs 114 GB of disk before any quantization.

## 5. Pipelines on a machine that can do it

### A. llama.cpp GGUF (CPU, or GPU with offload)

```bash
python xnt.py unpack --shards 1-33                   # ~114 GB of disk
python convert_hf_to_gguf.py ./Qwen4-35B-A3B-XENO --outfile qwen4-bf16.gguf --outtype bf16
llama-quantize qwen4-bf16.gguf qwen4-Q4_K_M.gguf Q4_K_M
llama-cli -m qwen4-Q4_K_M.gguf -ngl 99 -c 4096 -p "Hello"
```

Keep the MoE router (`ffn_gate_inp`) at higher precision when the tool allows
per-tensor overrides. Requires the Qwen4 architecture to be supported by
llama.cpp; check before downloading 114 GB.

### B. AWQ / GPTQ + vLLM (GPU)

```bash
pip install autoawq          # or gptqmodel
python -m awq.entry --model_path ./Qwen4-35B-A3B-XENO --w_bit 4 --q_group_size 128
vllm serve ./Qwen4-35B-A3B-XENO-awq --max-model-len 4096
```

### C. bitsandbytes NF4 (transformers)

```python
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype="bfloat16")
model = AutoModelForCausalLM.from_pretrained(path, quantization_config=bnb,
                                             device_map="auto", trust_remote_code=True)
```

### D. Native XENO (no quantization, largest machines)

```python
from xnt import load_xnt_into_model
load_xnt_into_model(model, path, device="cuda", verify=True)   # bit-exact BF16
```

For a CPU box with enough RAM, `attach_xnt_shard` keeps the weights compressed
(72.5 %) without materializing them.

## 6. Quality caveats

- XENO's bit-exact guarantee **ends** at quantization: after it, the weights
  are a lossy approximation and must be evaluated.
- MoE models are sensitive to expert/router quantization: compare perplexity
  against BF16 on a small eval set.
- 2-bit formats are for "it runs at all", not for "it is good".

## 7. `plan.py`

```text
$ python plan.py --memory 24 --gpu
memory 24.0 GB -> weights budget ~19.6 GB (reserve 10%, GPU overhead 2 GB)
...
Best fit: Q2_K (18.7 GB) via llama.cpp
```

## Honest limits

- All sizes are estimates from bits per weight, not measured files.
- No quantization was run here: this machine has 16 GB RAM, no CUDA GPU and
  52 GB free disk.
- Speed on each format depends on the hardware; measure it, do not assume it.
