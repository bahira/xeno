"""Multiple-choice task accuracy for GGUF files, via llama-cpp-python.

Scores ARC-Easy (100 questions by default) by comparing the next-token
logits of the answer letters: one forward pass per question, the choice with
the highest logit wins, accuracy is the fraction matching the label.

This is the accuracy axis next to the perplexity table (roadmap #6): PPL says
how close the distribution is, this says whether answers survive quantization.
XENO's row is the fp16 row exactly - its GGUF rebuild is bit-identical.

Usage: python eval_tasks_gguf.py [n_questions] model1.gguf [model2.gguf ...]
"""
import sys

import numpy as np
from datasets import load_dataset
from llama_cpp import Llama

N = int(sys.argv[1])
ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test").select(range(N))


def log_softmax(v):
    v = v - v.max()
    return v - np.log(np.exp(v).sum())


for path in sys.argv[2:]:
    llm = Llama(model_path=path, n_ctx=1024, n_batch=1024, n_threads=4, verbose=False)
    correct = 0
    for ex in ds:
        prompt = ex["question"] + "\n" + "".join(
            f"{lab}. {t}\n" for lab, t in zip(ex["choices"]["label"], ex["choices"]["text"])
        ) + "Answer:"
        llm.reset()
        logits = llm.eval(llm.tokenize(prompt.encode(), add_bos=True))
        lp = log_softmax(np.asarray(logits, dtype=np.float64))
        # first token of " A" / " B" ...; a multi-token label would be approximated
        ids = [llm.tokenize((" " + lab).encode())[0] for lab in ex["choices"]["label"]]
        pick = ex["choices"]["label"][int(np.argmax([lp[i] for i in ids]))]
        correct += int(pick == ex["answerKey"])
    acc = correct / N
    print(f"{path}: ARC-Easy accuracy {correct}/{N} = {acc:.3f}", flush=True)
    del llm
