# M9 - Frontier #8 on the real LFM3-1.7B (issue: gate #8 of Frontier Wave2)

Measured 2026-12-16 on GitHub Actions (run 49785489040, ubuntu-latest, CPU 4
threads) with `experiments/hybrid_state_lfm3/run_frontier8_lfm3.py`
(result: `experiments/hybrid_state_lfm3/results_frontier8_lfm3.json`).

Setup: `LiquidAI/LFM3-1.7B`, fp32, eager attention, 64 wikitext-2 tokens. The 6
full-attention layers are patched: every head x position attends through
`XenoExactKVHead` (exact thermal-window pruning, delta_cut = 28 nats) on the
causal prefix, and the pruned output really replaces the attention output in a
second forward pass. Sliding-window layers are left untouched (the engine
implements full causal attention, not the window mask).

| Gate #8 criterion | Measured |
|---|---|
| argmax drift on a real forward pass | **0**: LM argmax 64/64 positions |
| per-head attention top-1 | 1024/1024 (6 layers x 16 heads x 64 positions) |
| per-head output cosine (pruned vs full) | **1.0** at 6 decimals, every layer |
| CE / ppl, full forward | 2.456751 / 11.667 |
| CE / ppl, pruned forward | 2.456751 / 11.667 (identical) |
| vectors pruned | 33 280 surviving of 66 473 dense evaluations (~50 %) |
| v7 on conv/SSM state (13 conv layers) | **77.95 %** of the original size, mean (77.19-78.26 %) |
| v7 lossless check | memcmp-exact on every layer (28 672 -> 22 131 bytes) |

Verdict: the argmax-drift criterion is met on this configuration (0 drift), and
the conv-state compression is lossless. The memory benefit is real but partial:
~50 % of the vectors are skipped at 64 tokens with delta_cut 28, and v7 saves
~22 % on conv states (less than the 66.57 % quoted for weights: conv states are
different data, not a contradiction).

Not checked / residual risk:
- 64 tokens only, one text slice, one delta_cut. Pruning ratio and drift at
  long context are not measured.
- The sliding-window layers (5 of them) are not pruned; their share of the KV
  cache is bounded by the window anyway.
- The "memory footprint reduction" is measured as pruned evaluations and
  compressed state size; peak RSS was not profiled.
- The XPv4 build on CI uses `-march=native` of the runner, not the user's CPU.
