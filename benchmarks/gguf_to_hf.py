"""Reconstruct a HuggingFace Qwen2 model from a local GGUF (dequantized fp32).

Uses the CORTEX GGUF X-Ray parser (pure-NumPy dequantizers + name mapping) that
we already validated on real tensors. Writes a normal HF folder so any
transformers script (e.g. benchmarks/bench_int8_ppl.py) can load it:

    python benchmarks/gguf_to_hf.py --gguf model.gguf --out C:/tmp/qwen_gguf
    $env:XENO_PPL_MODEL='C:/tmp/qwen_gguf'; python benchmarks/bench_int8_ppl.py 8b

Honest caveat: a Q8_0 GGUF is itself a lossy quantization of the original
checkpoint, so the reconstructed fp32 model is the GGUF's model, not the
original one. The fp32-vs-int8 comparison stays valid: both sides start from
the same reconstructed weights.
"""
import argparse
import os
import sys

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

MID = "Qwen/Qwen2.5-0.5B-Instruct"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hf-ref", default=MID, help="config/tokenizer source (architecture reference)")
    ap.add_argument("--cortex", default=r"C:\Users\Yuri\AppData\Local\Temp\opencode\cortex")
    a = ap.parse_args(argv)
    sys.path.insert(0, a.cortex)
    from cortex_lab.gguf_xray import gguf_to_hf_name, open_gguf_index

    idx = open_gguf_index(a.gguf)
    print(f"GGUF {os.path.basename(a.gguf)}: {len(idx.tensors)} tensors", flush=True)

    sd = {}
    for i, info in enumerate(idx.tensors.values()):
        w, _meta = idx.decode_tensor(info.name)
        key = gguf_to_hf_name(info.name)
        sd[key] = torch.from_numpy(w).float().contiguous()
        if i % 50 == 0:
            print(f"  [{i}/{len(idx.tensors)}] {info.name} -> {key} {tuple(sd[key].shape)}", flush=True)

    cfg = AutoConfig.from_pretrained(a.hf_ref)
    model = AutoModelForCausalLM.from_config(cfg)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"missing={list(missing)[:6]} unexpected={list(unexpected)[:6]}", flush=True)
    if missing or unexpected:
        raise SystemExit("state_dict does not match the reference architecture - fix the mapping first")

    os.makedirs(a.out, exist_ok=True)
    model.save_pretrained(a.out)
    AutoTokenizer.from_pretrained(a.hf_ref).save_pretrained(a.out)
    print(f"saved HF model to {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
