# M8 - Real-model KV bridge perplexity (gates #3/#8 of Frontier Wave2)

Measured 2026-12-16 with `real-kv-validation/bench_real_kv_bridge.py`
(result: `real-kv-validation/results_kv_bridge_real.json`).

Setup: A = `Qwen/Qwen2.5-0.5B`, B = `Qwen/Qwen2.5-0.5B-Instruct` (same
architecture, same tokenizer). 128 calibration tokens and 128 held-out eval
tokens from wikitext-2-raw. One rectangular Procrustes adjoint per (layer, KV
head) fitted on the paired post-RoPE keys, and a second one on the paired
values. B's queries are mapped into A's key space; attention runs over A's
frozen K/V; the output is mapped back into B's value space. B's own K/V are
never used (zero re-prefill by construction).

| Quantity | Value |
|---|---|
| B baseline ppl (own prefill) | 23.15 |
| Bridged ppl (A cache, mapped B queries) | 27.46 |
| Perplexity delta | **+18.57 %** (gate wanted < 0.5 %) |
| Negative control (shuffled anchors) | 1 635 685 ppl |
| Argmax match vs baseline | 97/128 positions |
| Mean attention-output cosine | 0.903 (worst layer 11: 0.663) |

Verdict: the gate criterion is NOT met. The bridge transfers substantial
attention structure (0.90 cosine, 76 % argmax, and a catastrophic collapse when
the anchor pairing is shuffled, so it is doing real work), but as a drop-in KV
reuse it costs 18.6 % perplexity on this real model pair.

Not checked / residual risk:
- One text split, one seed. The calibration and eval texts differ; anchors from
  the eval distribution would likely help but would weaken the 0-reprefill claim.
- RoPE makes the key-query map position-dependent; the adjoint is position-blind.
  Isolating that effect (fit per position band) is the obvious next probe.
- Only prefill-position loss was measured; continuation-token quality with a
  mixed cache (A for context, B for new tokens) is not covered.
