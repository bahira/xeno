"""0-byte self-speculative decoding on CPU: does it actually go faster?

This is the honest, network-free counterpart of
``benchmarks/validate_issue13_selfspec_qwen.py`` (which needs a downloaded
Qwen2.5-0.5B). It builds a *real* ``transformers`` model from a config, so the
generation loop, the KV cache, RoPE and the layer structure are the genuine
article — only the weights are random, which is enough to measure **speed**,
**acceptance** and **exactness** of the speculative loop.

    python benchmarks/bench_selfspec_cpu.py --layers 6
    python benchmarks/bench_selfspec_cpu.py --layers 6 --prompt repeat   # n-gram friendly

What is measured per strategy:
  * tokens/s (wall clock, greedy), and the ratio vs plain autoregressive decode
  * exactness: are the produced tokens identical to plain greedy? (must be)
  * n-gram: how many drafts were proposed / accepted

Strategies
  * ``ar``            : plain greedy, one forward per token (reference)
  * ``prompt-lookup`` : drafts come from an n-gram lookup in the context, so the
                        model weights and KV cache grow by **0 bytes**; the target
                        verifies ``[cur, d1..dk]`` in a single batched forward.
  * ``layer-skip``    : drafts come from running only a subset of the layers
                        (0 extra weights, but 100 % of the *VRAM/RAM* of the
                        remaining layers). Kept as a negative/positive control.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402


# --------------------------------------------------------------------------- #
# decode strategies
# --------------------------------------------------------------------------- #
@torch.inference_mode()
def greedy_ar(model, input_ids, max_new):
    """Reference: one forward per token."""
    out = []
    cache = None
    cur = input_ids
    t0 = time.perf_counter()
    for _ in range(max_new):
        res, cache = _fwd(model, cur, cache)
        tok = int(res.logits[0, -1].argmax())
        out.append(tok)
        cur = torch.tensor([[tok]], dtype=torch.long)
    return out, time.perf_counter() - t0, {}


def _fwd(model, tokens, cache):
    """One forward with the cache in/out, version-agnostic (transformers 4.x/5.x)."""
    res = model(tokens, cache=cache, use_cache=True)
    return res, getattr(res, "cache", None) if getattr(res, "cache", None) is not None \
        else res.past_key_values


def _crop_to(cache, keep):
    """Drop the speculative tail of a KV cache (transformers wants a negative count)."""
    extra = cache.get_seq_length() - keep
    if extra > 0:
        cache.crop(-extra)
    return cache.get_seq_length()


def _ngram_draft(ctx, gamma, max_ngram):
    """Longest suffix match in the context -> up to `gamma` following tokens."""
    n_ctx = len(ctx)
    for n in range(min(max_ngram, n_ctx - 1), 0, -1):
        pat = ctx[-n:]
        for start in range(n_ctx - n - 1, -1, -1):
            if ctx[start:start + n] == pat:
                cand = ctx[start + n:start + n + gamma]
                if cand:
                    return cand
    return []


@torch.inference_mode()
def prompt_lookup_decode(model, input_ids, max_new, gamma=4, max_ngram=4):
    """Prompt-Lookup self-speculation: 0 extra weights, 0 extra KV bytes."""
    ctx = [int(t) for t in input_ids[0].tolist()]
    gen = []
    drafted = accepted = verifies = 0
    cache = None
    t0 = time.perf_counter()
    res, cache = _fwd(model, input_ids, None)
    cur = int(res.logits[0, -1].argmax())
    gen.append(cur)
    ctx.append(cur)
    while len(gen) < max_new:
        drafts = _ngram_draft(ctx, min(gamma, max_new - len(gen)), max_ngram)
        if not drafts:                       # no n-gram hit: plain single step
            res, cache = _fwd(model, torch.tensor([[cur]]), cache)
            verifies += 1
            cur = int(res.logits[0, -1].argmax())
            gen.append(cur)
            ctx.append(cur)
            continue
        drafted += len(drafts)
        seq = torch.tensor([[cur] + drafts])
        res, cache = _fwd(model, seq, cache)
        verifies += 1
        logits = res.logits[0]
        n_acc = 0
        for j, d in enumerate(drafts):
            pred = int(logits[j].argmax())
            if pred == d:
                gen.append(d)
                ctx.append(d)
                n_acc += 1
            else:
                break
        accepted += n_acc
        nxt = int(logits[n_acc].argmax())
        if len(gen) < max_new:
            gen.append(nxt)
            ctx.append(nxt)
        cur = nxt
        # keep exactly the accepted prefix: crop the KV cache to len(ctx)-1
        _crop_to(cache, len(ctx) - 1)
    return gen[:max_new], time.perf_counter() - t0, {
        "drafted": drafted, "accepted": accepted, "verifies": verifies,
        "accept_rate": 100.0 * accepted / max(1, drafted),
        "tokens_per_verify": len(gen) / max(1, verifies)}


@torch.inference_mode()
def layer_skip_decode(model, input_ids, max_new, keep_layers, gamma=4):
    """Draft with a subset of layers (reusing the same weights), verify batched."""
    m = model.model
    gen = []
    cache = None
    drafted = accepted = verifies = 0
    t0 = time.perf_counter()
    res, cache = _fwd(model, input_ids, None)
    cur = int(res.logits[0, -1].argmax())
    gen.append(cur)
    ctx_len = input_ids.shape[1] + 1
    while len(gen) < max_new:
        k = min(gamma, max_new - len(gen))
        drafts = []
        tok = cur
        for i in range(k):
            x = m.embed_tokens(torch.tensor([[tok]]))
            pos = torch.arange(ctx_len + i, ctx_len + i + 1).unsqueeze(0)
            pos_emb = m.rotary_emb(x, pos)
            for li in keep_layers:
                layer = m.layers[li]
                idx = layer.self_attn.layer_idx
                layer.self_attn.layer_idx = li        # own (tiny) draft cache slot
                try:
                    x = layer(x, position_embeddings=pos_emb, attention_mask=None,
                              past_key_values=None, use_cache=False)
                finally:
                    layer.self_attn.layer_idx = idx
            tok = int(model.lm_head(m.norm(x[:, -1])).argmax())
            drafts.append(tok)
        drafted += len(drafts)
        seq = torch.tensor([[cur] + drafts])
        res, cache = _fwd(model, seq, cache)
        verifies += 1
        logits = res.logits[0]
        n_acc = 0
        for j, d in enumerate(drafts):
            if int(logits[j].argmax()) == d:
                gen.append(d)
                n_acc += 1
            else:
                break
        accepted += n_acc
        nxt = int(logits[n_acc].argmax())
        if len(gen) < max_new:
            gen.append(nxt)
        cur = nxt
        ctx_len += n_acc + 1
        _crop_to(cache, ctx_len - 1)
    return gen[:max_new], time.perf_counter() - t0, {
        "drafted": drafted, "accepted": accepted, "verifies": verifies,
        "accept_rate": 100.0 * accepted / max(1, drafted),
        "tokens_per_verify": len(gen) / max(1, verifies)}


# --------------------------------------------------------------------------- #
def build_model(layers, hidden, threads):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(0)
    torch.set_num_threads(threads)
    cfg = Qwen2Config(vocab_size=512, hidden_size=hidden, intermediate_size=hidden * 2,
                      num_hidden_layers=layers, num_attention_heads=8,
                      num_key_value_heads=4, max_position_embeddings=2048,
                      tie_word_embeddings=False)
    return Qwen2ForCausalLM(cfg).eval().to(torch.float32)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--gamma", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--prompt", choices=["random", "repeat"], default="repeat",
                    help="'repeat' makes n-gram lookups hit (the favourable case)")
    ap.add_argument("--reps", type=int, default=3,
                    help="interleaved repetitions (best time kept): the host is noisy")
    ap.add_argument("--draft-layers", type=str, default="",
                    help="layer indices kept for the layer-skip control, e.g. 0,1,5")
    ap.add_argument("--model-id", default="",
                    help="HF model id: real weights + tokenizer instead of the synthetic model")
    ap.add_argument("--quantize", action="store_true", help="dynamic int8 on all Linear layers")
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)

    torch.manual_seed(1)
    if a.model_id:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        model = AutoModelForCausalLM.from_pretrained(a.model_id, dtype=torch.float32).eval()
        tok = AutoTokenizer.from_pretrained(a.model_id)
        # repeated real text: the n-gram lookup hits, like --prompt repeat
        prompt = tok("The quick brown fox jumps over the lazy dog. " * 8,
                     return_tensors="pt").input_ids
        if a.quantize:
            model = torch.ao.quantization.quantize_dynamic(
                model, {torch.nn.Linear}, dtype=torch.qint8)
        tag = a.model_id + (" int8" if a.quantize else " fp32")
    else:
        model = build_model(a.layers, a.hidden, a.threads)
        if a.prompt == "repeat":
            base = torch.randint(10, 400, (1, 12))
            prompt = base.repeat(1, 4)            # repeated pattern -> lookups hit
        else:
            prompt = torch.randint(10, 400, (1, 48))
        tag = f"Qwen2 {a.layers}x{a.hidden} synthetic"
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: {tag}, {n_params/1e6:.2f}M params, CPU, {a.threads} threads | "
          f"prompt {prompt.shape[1]} tokens")

    strategies = [("AR greedy", "ar"), ("prompt-lookup", "pl")]
    keep = [int(x) for x in a.draft_layers.split(",")] if a.draft_layers else []
    if keep:
        strategies.append(("layer-skip", "ls"))

    best = {}          # name -> (seconds, tokens, stats)
    for _ in range(a.reps):          # interleaved: the box is shared and noisy
        for label, kind in strategies:
            if kind == "ar":
                toks, dt, st = greedy_ar(model, prompt, a.max_new)
            elif kind == "pl":
                toks, dt, st = prompt_lookup_decode(model, prompt, a.max_new, gamma=a.gamma)
            else:
                toks, dt, st = layer_skip_decode(model, prompt, a.max_new, keep, gamma=a.gamma)
            prev = best.get(label)
            if prev is None or dt < prev[0]:
                best[label] = (dt, toks, st)

    ar_s = best["AR greedy"][0]
    ar = best["AR greedy"][1]
    print(f"\n{'strategie':16s} {'tok/s':>8s} {'x vs AR':>8s} {'exact':>10s} "
          f"{'accept':>7s} {'tok/verif':>9s} {'poids+KV':>9s}")
    print(f"{'AR greedy':16s} {a.max_new/ar_s:8.2f} {1.0:8.2f} {a.max_new}/{a.max_new:>3} "
          f"{'-':>7s} {'-':>9s} {'ref':>9s}")
    for label, kind in strategies[1:]:
        dt, toks, st = best[label]
        ex = sum(x == y for x, y in zip(toks, ar))
        mem = "+0 B" if kind == "pl" else f"{len(keep)}/{a.layers} couches"
        print(f"{label:16s} {a.max_new/dt:8.2f} {ar_s/dt:8.2f}x {ex:5d}/{a.max_new:<4d} "
              f"{st['accept_rate']:6.1f}% {st['tokens_per_verify']:9.2f} {mem:>9s}")
        if ex != a.max_new and not a.quantize:
            assert ex == a.max_new, f"{label} diverged from greedy: {ex}/{a.max_new}"
        if ex != a.max_new and a.quantize:
            print(f"  WARN int8: {ex}/{a.max_new} tokens match greedy - dynamic-int8 kernels "
                  f"round differently for batched vs single-token GEMM, so argmax can flip on near-ties")

    print("\nlegende: 'exact' = tokens identiques au greedy pur (obligatoire) ; "
          "'accept' = drafts acceptes par la verification ; "
          "'tok/verif' = tokens produits par forward cible (borne : gamma+1).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
