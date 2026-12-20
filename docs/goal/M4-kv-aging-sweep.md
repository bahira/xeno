# M4 - KV aging gamma sweep on real output cosine (CI, run 50659440916)

Milestone M4 of GOAL 2026-12-20 (issue bahira/xeno#91). Done criterion: one
`xpv4-real-peel.yml` run ranking the aging gamma sweep (0.75..0.95) plus a
two-scale variant on real-v output cosine at 8x/4x; logs archived; verdict on
whether anything beats decay90.

## Harness
`real-kv-validation/bench_spear_kv_fidelity.py` (commit 26876a7), workflow
`xpv4-real-peel.yml`, run **50659440916**, job `peel` (success).
Real post-RoPE Q/K/V from Qwen2.5-0.5B-Instruct, layers 0/12/23, S=2048,
causal split at prefix=1024; perturbation kept = 128 (8x, 12.5%) and 256
(4x, 25%); score per policy ranks prefix keys (offline form, same protocol as
runs 50655309635 and 50657105574), output cosine measured on the 1024 future
queries against full attention, mean over 14 heads. Raw log:
`docs/goal/M4-kv-aging-sweep-run-50659440916.txt`.

Policies: `spear = 4.5*S + A + R`, `tail = 4.5*S + A_tail + R`, `h2o = A`,
`decayG = 4.5*S + A_dec[G]` with `A_dec[t] = sum_{t'} att[t',t] * G^(1023-t')`
(normalized to sum=512), `mix85_95 = 4.5*S + 0.5*(A_dec[0.85]+A_dec[0.95])`,
`d85+tail`, `d90+tail` as before, `streaming`, `random`, `oracle = future mass`.

## Results - MEAN cosine over 3 layers (raw log kept verbatim)

| policy | keep=128 (8x) | keep=256 (4x) |
|---|---|---|
| spear (baseline) | 0.8033 | 0.8753 |
| h2o | 0.7812 | 0.8444 |
| decay75 | 0.8332 | 0.9038 |
| decay80 | 0.8375 | 0.9061 |
| decay85 | 0.8444 | 0.9090 |
| decay88 | 0.8454 | 0.9132 |
| decay90 | 0.8467 | 0.9153 |
| decay92 | 0.8464 | 0.9164 |
| decay95 | 0.8435 | **0.9197** |
| mix85_95 | 0.8428 | 0.9152 |
| d85+tail | 0.8468 | 0.9231 |
| d90+tail | 0.8471 | 0.9239 |
| tail | **0.8487** | **0.9261** |
| streaming | 0.7907 | 0.8624 |
| random | 0.4804 | 0.5373 |
| oracle | 0.8630 | 0.9270 |

## Verdict
- **No aging configuration beats `tail` alone at either budget.** Best pure
  aging: decay90 at 8x (0.8467, -0.0020 vs tail 0.8487) and decay95 at 4x
  (0.9197, -0.0064 vs tail 0.9261).
- **The best gamma is budget-dependent**: 0.90 at 8x, 0.95 at 4x, with the
  curve nearly flat between 0.85 and 0.92 at 8x (0.8444..0.8467). No gamma is
  robust across budgets; decay90 is not beaten at both.
- **Two-scale (mix85_95) is dominated** by the best single gamma at both
  budgets (0.8428 vs 0.8467; 0.9152 vs 0.9197): no gain from mixing scales.
- **tail+aging stays rejected** (d85+tail 0.8468/0.9231, d90+tail
  0.8471/0.9239 vs tail 0.8487/0.9261), replicating run 50657105574.
- **Divergence on record**: the online retained-mass loop ranked gamma 0.85
  (+12.5 pt); this offline real output-cosine ranking prefers 0.90-0.95. The
  aging winner therefore remains a protocol-dependent score, not a settled
  eviction policy. `tail` stays the best offline candidate; any llama.cpp KV
  hook wiring still requires an online (incremental, evict-on-overflow)
  validation first - NOT WIRED.

Status: DONE. CI run 50659440916 success; no new policy worth wiring.
