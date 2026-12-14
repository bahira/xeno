"""Multiple-choice task accuracy for GGUF files, via llama-cpp-python.

Scores ARC-Easy (100 questions by default) by comparing the logprobs of the
answer letters after "Answer:": one 1-token completion per question, the choice
with the highest logprob wins, accuracy is the fraction matching the label.

This is the accuracy axis next to the perplexity table (roadmap #6): PPL says
how close the distribution is, this says whether answers survive quantization.
XENO's row is the fp16 row exactly - its GGUF rebuild is bit-identical.

A letter outside the top-`N_PROBS` candidates counts as -inf and is tallied in
`missing`: the bias applies to every model equally, but it is reported.

Usage: python eval_tasks_gguf.py [n_questions] model1.gguf [model2.gguf ...]
"""
import math
import sys

from datasets import load_dataset
from llama_cpp import Llama

N_PROBS = 20
N = int(sys.argv[1])
ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test").select(range(N))


def scores(labels, top):
    # the letter usually follows a space; accept the bare token too
    return {lab: top.get(" " + lab, top.get(lab, -math.inf)) for lab in labels}


for path in sys.argv[2:]:
    llm = Llama(model_path=path, n_ctx=1024, n_threads=4, logits_all=True, verbose=False)
    correct = missing = 0
    for ex in ds:
        labels = ex["choices"]["label"]
        prompt = ex["question"] + "\n" + "".join(
            f"{lab}. {t}\n" for lab, t in zip(labels, ex["choices"]["text"])
        ) + "Answer:"
        out = llm(prompt, max_tokens=1, logprobs=N_PROBS, temperature=0.0)
        top = out["choices"][0]["logprobs"]["top_logprobs"][0]
        sc = scores(labels, top)
        missing += sum(1 for v in sc.values() if v == -math.inf)
        pick = max(sc, key=sc.get)
        correct += int(pick == ex["answerKey"])
    print(f"{path}: ARC-Easy accuracy {correct}/{N} = {correct / N:.3f} "
          f"(letters outside top-{N_PROBS}: {missing})", flush=True)
