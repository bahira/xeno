#!/usr/bin/env python3
"""Real-model CPU validation of VocabHorizon on Qwen2.5-0.5B's real LM head.

Builds ``VocabHorizon`` over the actual ``lm_head`` weights (V=151,936 x D=896)
and checks, per hidden state taken from real forward passes:
  - argmax / top-10 / certified Gumbel sample are 0-miss vs the dense INT8 path
  - agreement with the fp32 PyTorch head (informative, not the exactness oracle)
  - dense INT8 vs pruned latency, pages skipped, and cache-skipped fraction

Run:
    python benchmarks/validate_vocab_horizon_qwen.py --local-only
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "xeno_py"))

if os.name == "nt" and os.path.isdir(r"C:\ProgramData\mingw64\mingw64\bin"):
    os.add_dll_directory(r"C:\ProgramData\mingw64\mingw64\bin")

from xeno_py.vocab_horizon import VocabHorizon  # noqa: E402

PROMPT = (
    "The partition function of a statistical system encodes how probability is "
    "distributed over configurations. In a language model the final projection "
    "must score every token in the vocabulary, yet only a small fraction of rows "
    "can ever attain the maximum: certified pruning opens those pages and proves "
    "the rest cannot win. "
)


def timed(fn, reps):
    best = float("inf")
    out = None
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return out, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--local-only", action="store_true")
    ap.add_argument("--positions", type=int, default=8)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--topk", type=int, default=10)
    cfg = ap.parse_args()

    torch.set_grad_enabled(False)
    kw = dict(local_files_only=cfg.local_only)
    tok = AutoTokenizer.from_pretrained(cfg.model, **kw)
    model = AutoModelForCausalLM.from_pretrained(cfg.model, dtype=torch.float32, **kw).eval()

    ids = tok(PROMPT, return_tensors="pt").input_ids
    hidden = model.model(ids).last_hidden_state[0].float().numpy()  # [T, 896]
    T = hidden.shape[0]
    step = max(1, T // cfg.positions)
    xs = [np.ascontiguousarray(hidden[i]) for i in range(0, T, step)][: cfg.positions]

    W = model.lm_head.weight.detach().to(torch.float32)
    print(f"model={cfg.model} lm_head={tuple(W.shape)} positions={len(xs)}")

    vh = VocabHorizon(W.numpy())
    try:
        miss_arg = miss_topk = miss_sample = 0
        agree_fp32 = 0
        skipped = []
        blocks_skipped = []
        rows_pruned = []
        rows_eval_list = []
        fallback_list = []
        rows = []
        t_dense = t_arg = t_topk = t_samp = 0.0
        for x in xs:
            dense, dt = timed(lambda: vh.dense_logits(x), cfg.reps)
            (amax, score, st), at = timed(lambda: vh.argmax(x, return_stats=True), cfg.reps)
            (top_ids, _), tt = timed(lambda: vh.topk(x, cfg.topk), cfg.reps)
            (samp, _), stm = timed(lambda: vh.sample_certified(x, seed=7, temperature=0.7), cfg.reps)

            ref = np.argsort(dense)[::-1]
            miss_arg += int(amax != int(ref[0]))
            miss_topk += int(set(int(i) for i in top_ids) != set(int(i) for i in ref[: cfg.topk]))
            for s in range(4):
                miss_sample += int(
                    vh.sample_certified(x, seed=s, temperature=0.7)[0]
                    != vh.sample_dense_oracle(x, seed=s, temperature=0.7)[0]
                )
            agree_fp32 += int(amax == int(W.matmul(torch.from_numpy(x)).argmax()))

            pages_total = max(int(st.get("pages_total", 1)), 1)
            blocks_total = max(int(st.get("blocks_total", 1)), 1)
            skipped.append(100.0 * (1.0 - int(st.get("pages_opened", pages_total)) / pages_total))
            blocks_skipped.append(100.0 * (1.0 - int(st.get("blocks_opened", blocks_total)) / blocks_total))
            rows_pruned.append(100.0 * float(st.get("prune_ratio", 0.0)))
            rows_eval_list.append(int(st.get("rows_eval", W.shape[0])))
            fallback_list.append(int(bool(st.get("used_fallback", False))))
            rows.append((dt, at, tt, stm))
        t_dense = min(r[0] for r in rows)
        t_arg = min(r[1] for r in rows)
        t_topk = min(r[2] for r in rows)
        t_samp = min(r[3] for r in rows)

        n = len(xs)
        print(f"argmax misses (vs dense INT8)   : {miss_arg}/{n}")
        print(f"top-{cfg.topk} misses             : {miss_topk}/{n}")
        print(f"Gumbel sample misses (4 seeds)  : {miss_sample}/{4 * n}")
        print(f"argmax agreement vs fp32 head  : {agree_fp32}/{n}")
        print(f"pages skipped (argmax)         : mean {np.mean(skipped):.2f}%")
        print(f"blocks skipped (argmax)        : mean {np.mean(blocks_skipped):.2f}%")
        print(f"rows pruned (argmax)           : mean {np.mean(rows_pruned):.2f}%  (rows_eval={np.mean(rows_eval_list):.0f}/{W.shape[0]}, fallback={sum(fallback_list)}/{n})")
        print(f"latency  dense INT8            : {t_dense * 1e3:.3f} ms")
        print(f"latency  argmax                : {t_arg * 1e3:.3f} ms  ({t_dense / t_arg:.2f}x)")
        print(f"latency  top-{cfg.topk}                : {t_topk * 1e3:.3f} ms  ({t_dense / t_topk:.2f}x)")
        print(f"latency  sample T=0.7          : {t_samp * 1e3:.3f} ms  ({t_dense / t_samp:.2f}x)")
        assert miss_arg == 0 and miss_topk == 0 and miss_sample == 0, "certified path missed the dense oracle"
        print("PASS: 0 misses on the real LM head")
    finally:
        vh.close()


if __name__ == "__main__":
    main()
