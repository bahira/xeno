"""Mini quality bench: dynamic-int8 vs fp32 Qwen2.5-0.5B-Instruct.

Same weights, same inputs. Reports:
  * perplexity on a fixed prose sample (quality of the distribution),
  * greedy generations for two prompts, side by side (is the text coherent?),
  * per-token top-1 agreement between the two models.

The int8 path is exactly the one used in bench_batch_toks.py --quantize
(torch.ao.quantization.quantize_dynamic on every Linear). Quality metrics are
deterministic, so machine load does not affect them - only speed.

    python benchmarks/bench_int8_quality.py --threads 4
"""
import argparse
import math

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MID = "Qwen/Qwen2.5-0.5B-Instruct"
TEXT = (
    "Compression is only useful when it is exact. A codec that loses a single bit "
    "of a weight tensor changes every later computation that reads it, and the "
    "error grows silently with depth. That is why the project measures every "
    "round trip with a byte comparison before it reports a ratio. The same "
    "discipline applies to quantized inference: a faster kernel is interesting "
    "only if the tokens it produces stay close to the ones the full-precision "
    "model would produce, and the only honest way to know is to generate with "
    "both and compare them token by token on real prompts."
)
PROMPTS = [
    "Explain in one sentence why lossless compression helps deploy large language models.",
    "The capital of France is",
]


def load(quantize):
    m = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.float32).eval()
    if quantize:
        m = torch.ao.quantization.quantize_dynamic(m, {torch.nn.Linear}, dtype=torch.qint8)
    return m


@torch.inference_mode()
def ppl(model, ids):
    return math.exp(model(ids, labels=ids).loss.item())


@torch.inference_mode()
def greedy(model, ids, n, eos):
    out = model.generate(ids, max_new_tokens=n, do_sample=False,
                         pad_token_id=eos, eos_token_id=eos)
    return out[0, ids.shape[1]:].tolist()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=24)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)

    tok = AutoTokenizer.from_pretrained(MID)
    ids = tok(TEXT, return_tensors="pt").input_ids
    eos = tok.eos_token_id or 0

    print("loading fp32 and int8 models ...", flush=True)
    m32 = load(False)
    m8 = load(True)

    p32, p8 = ppl(m32, ids), ppl(m8, ids)
    print(f"\nperplexity on {ids.shape[1]} tokens of prose: fp32 {p32:.3f} | int8 {p8:.3f} "
          f"| delta {100*(p8-p32)/p32:+.2f}%")

    total = agree = 0
    for prompt in PROMPTS:
        pid = tok(prompt, return_tensors="pt").input_ids
        t32 = greedy(m32, pid, a.max_new, eos)
        t8 = greedy(m8, pid, a.max_new, eos)
        n = min(len(t32), len(t8))
        hit = sum(x == y for x, y in zip(t32[:n], t8[:n]))
        total += n
        agree += hit
        print(f"\nprompt: {prompt!r}  (agreement {hit}/{n})")
        print(f"  fp32: {tok.decode(t32)!r}")
        print(f"  int8: {tok.decode(t8)!r}")
    print(f"\ntotal top-1 agreement: {agree}/{total} ({100*agree/max(total,1):.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
