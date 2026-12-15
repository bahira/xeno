# Real-model validation on Qwen2.5-0.5B (CPU) - XenoExactKVHead + VocabHorizon

Date: 2026-12-15. Machine: CPU-only Intel Haswell (AVX2/FMA, no AVX-512), Windows,
`OMP_NUM_THREADS=1`. Model: `Qwen/Qwen2.5-0.5B` and `Qwen2.5-0.5B-Instruct` from the
local HF cache (`--local-only`; no download). Raw logs:
[`docs/data/validation_2026-12-15.log`](data/validation_2026-12-15.log).

Harnesses (checked in):

- [`benchmarks/validate_exact_kv_qwen.py`](../benchmarks/validate_exact_kv_qwen.py)
- [`benchmarks/validate_vocab_horizon_qwen.py`](../benchmarks/validate_vocab_horizon_qwen.py)

## 1. XenoExactKVHead wired into a real HF cache - 0 argmax drift

Every layer's last-token attention output is replaced by `XenoExactKVHead.attend`
over that layer's full past K/V (forward hook), then greedy decoding continues on
the modified activations. Baseline and XENO paths are compared token by token.

| Configuration | argmax drift | max abs attn error | min cosine | surviving / T (delta_cut=28) |
|---|---:|---:|---:|---:|
| 256-token prompt, 8 decode steps, `ortho_seed=0` | **0/8** | 3.82e-06 | 0.999999762 | 98.23% |
| 128-token prompt, 4 decode steps, `ortho_seed=12345` (private FWHT) | **0/4** | 5.54e-06 | 0.999999702 | 98.26% |

Same greedy tokens as the unmodified model in both configurations, including with
the privacy rotation enabled. The residual attention-output error is fp32
accumulation order, as expected.

Caveat: at short context (~100-300 tokens) the 28-nat thermal window only removes
~1.8% of the cached vectors, so this run proves exactness, not long-context
pruning gains. A long-context run (several thousand tokens, where the softmax is
sharper) is still to be measured.

## 2. VocabHorizon on the real LM head - exact, but it falls back to dense

Real `lm_head` of Qwen2.5-0.5B: V=151,936 x D=896, real hidden states from the
same model. 8 positions x 5 repetitions, min over runs.

| Metric | Result |
|---|---|
| argmax misses vs dense INT8 | **0/8** |
| top-10 misses | **0/8** |
| certified Gumbel sample misses (4 seeds) | **0/32** |
| argmax agreement vs fp32 PyTorch head | 7/8 (expected: INT8 vs fp32 rounding, not a miss) |
| engine state | `used_fallback=True`, `prune_ratio=0.0`, 594/594 pages, 9496/9496 blocks |
| latency dense INT8 | 20.04 ms |
| latency argmax | 24.54 ms (**0.82x**) |
| latency top-10 | 23.66 ms (**0.85x**) |
| latency sample T=0.7 | 39.31 ms (**0.51x**) |

**Negative result.** On the real head with real hidden states the certified
bounds are too loose to prune: the engine adaptively falls back to the dense
path and pays its overhead on top. Reproduced on both `Qwen2.5-0.5B` and
`Qwen2.5-0.5B-Instruct` at several positions. The documented 4.26x-12.83x at
152K therefore comes from a different input distribution (or an older engine
state) - it does not reproduce here. Exactness holds; the speedup does not.

## Reproduce

```bash
python benchmarks/validate_exact_kv_qwen.py --local-only --prompt-tokens 256 --decode-steps 8
python benchmarks/validate_exact_kv_qwen.py --local-only --prompt-tokens 128 --decode-steps 4 --ortho-seed 12345
python benchmarks/validate_vocab_horizon_qwen.py --local-only
```
