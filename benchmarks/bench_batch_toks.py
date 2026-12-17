"""Aggregate decode throughput vs batch size, on a real transformers Qwen2 model.

Two modes:
  * real weights  : --model-id Qwen/Qwen2.5-0.5B  (downloaded from the Hub)
  * synthetic     : default, real Qwen2 layers/attention/KV cache from
                    bench_selfspec_cpu.build_model (random weights: speed does
                    not depend on values)

Reports per-sequence tok/s and AGGREGATE tok/s at each batch size.

    python benchmarks/bench_batch_toks.py --batch 1,4,8,16,32
    python benchmarks/bench_batch_toks.py --model-id Qwen/Qwen2.5-0.5B --batch 1,8,16,32
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402

PROMPT = "Explain in two sentences why lossless compression helps deploy large language models."


@torch.inference_mode()
def batched_greedy(model, input_ids, max_new):
    """Greedy decode of the whole batch; returns elapsed seconds."""
    cache = None
    cur = input_ids
    t0 = time.perf_counter()
    for _ in range(max_new):
        res = model(cur, cache=cache, use_cache=True)
        out_cache = getattr(res, "cache", None)
        cache = out_cache if out_cache is not None else res.past_key_values
        cur = res.logits[:, -1].argmax(-1, keepdim=True)
    return time.perf_counter() - t0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default="", help="HF model to load instead of the synthetic one")
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--max-new", type=int, default=24)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--batch", type=str, default="1,2,4,8")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--compile", action="store_true", help="torch.compile the decode step")
    ap.add_argument("--quantize", action="store_true", help="dynamic int8 on all Linear layers")
    a = ap.parse_args(argv)

    torch.set_num_threads(a.threads)
    if a.model_id:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.model_id)
        model = AutoModelForCausalLM.from_pretrained(a.model_id, dtype=torch.float32).eval()
        base = tok(PROMPT, return_tensors="pt").input_ids
        label = a.model_id
    else:
        from bench_selfspec_cpu import build_model
        model = build_model(a.layers, a.hidden, a.threads)
        base = torch.randint(10, 400, (1, 12))
        label = f"synthetic Qwen2 {a.layers}x{a.hidden}"
    if a.quantize:
        model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
        label += " | int8-dynamic"
    if a.compile:
        model = torch.compile(model)
        label += " | torch.compile"
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: {label}, {n_params/1e6:.1f}M params, fp32 CPU, {a.threads} threads, "
          f"{a.max_new} new tokens", flush=True)
    print(f"{'B':>4s} {'s':>8s} {'tok/s/seq':>10s} {'aggregate tok/s':>16s}", flush=True)
    for B in [int(x) for x in a.batch.split(",")]:
        prompt = base.repeat(B, 1)
        best = 1e9
        for _ in range(a.reps):
            best = min(best, batched_greedy(model, prompt, a.max_new))
        print(f"{B:4d} {best:8.2f} {a.max_new/best:10.2f} {B*a.max_new/best:16.2f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
