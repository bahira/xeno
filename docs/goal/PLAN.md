# GOAL 2026-12-20 (evening) - breakthrough-seeking, CI-measured

Objective: turn the open levers of `docs/SPEED_BREAKTHROUGH_PLAN_2026-12-20.md`
into at least one real, CI-measured speed win (paired same-runner A/B), and
close the remaining cheap questions with evidence instead of re-litigating
them. Three workstreams: (a) the llama.cpp TQ1_0 hook gets an ALU-cheap
in-memory layout (2 bits/trit) and a batch-reusing kernel - the hook is at
pp16 0.95x / tg8 1.14x today (run 50566293203) with ~9-10 AVX2 ops per 32
weights; the 2-bit layout cuts digit extraction from 28 to 7 ops per 128
weights and the batch kernel stops re-reading the weight stream per token;
(b) the XVM fault path gets the hot-set aging-LFU item #3 (LFU without aging
was a 1.72x regression: 52.61 s vs 30.53 s FIFO, run 50637287835); (c) the KV
online winner (exponential aging) gets the output-cosine gamma sweep in CI
(decay90 already beats decay85 on real cosine: 0.8467/0.9153 vs 0.8444/0.9090,
run 50655309635).

Everything verified in CI; every quoted number carries its run ID and raw log
path; negatives are kept. Push is explicitly approved by the user (carte
blanche). Old goal: `docs/goal/PLAN_2026-12-19.md`.

## Milestones

| # | Milestone | Done criterion | Quick win | Status |
|---|---|---|---|---|
| M1 | Goal ledger + GitHub issue mirror | this PLAN + one issue per milestone with the measured baseline numbers | yes | DONE (this commit + issues) |
| M2 | B2 layout (2 bits/trit) for the llama.cpp TQ1_0 hook | self-test bit-exact; CI `bench.yml` shows the new kernels vs B243 on the same runner; CI `t3-llamacpp.yml` PAIRED run on llama.cpp 1579b02: PPL parity, pp16 and tg8 ratios beat the B243 baseline (0.95x / 1.14x, run 50566293203); else the negative is recorded | no | DONE (rerun 50665358257 after dispatch-gate fix d36965d: pp16 336.58 vs stock 262.08 = 1.284x, tg8 92.38 vs 60.71 = 1.522x, both > same-run B243 266.05/90.12; PPL == B243 bit-identical 5335.9548; RAM 125.93%; first run 50662734908 invalid - corrected on #89) |
| M3 | XVM hot-set aging-LFU (item #3) in `osfs/libxenofs.c` | `XENO_OS_HOTSET=2` + decay: one `xvm-b243.yml` run at window 8 MiB, PPL identical to FIFO, wall <= FIFO baseline and << LFU (52.61 s vs 30.53 s); else the negative is recorded | no | DONE (2 runs 50661402316/50662925830: aging 17.39/17.49 s vs FIFO 16.81/17.38 = +3.4/+0.6%, LFU 31.90/32.22 s removed at 0.55x/0.54x, PPL bit-identical; strict wall<=FIFO NOT met -> robustness win only, HOTSET=2 env-gated default off) |
| M4 | KV aging gamma sweep on real output cosine (CI) | one `xpv4-real-peel.yml` run ranking decay75/80/85/90 (and a two-scale variant) on real-v output cosine at 8x/4x; logs archived; verdict on whether anything beats decay90 | yes-ish | DONE (run 50659440916: best aging decay90 0.8467 / decay95 0.9197, both below tail 0.8487 / 0.9261; mix85_95 0.8428 / 0.9152; no new winner, hook NOT WIRED) |
| M5 | Socratic review + docs + push | every number tied to run ID + raw log; docs updated in both repos; reviews recorded in `docs/goal/`; committed and pushed | yes | TODO |

## Execution notes

- Workstreams touch non-overlapping files: M2 = `bahira/xeno-llamacpp`
  (`xeno_b243.c`, `integrations/llama.cpp-t3/xeno_b243_ggml_hook.c`); M3 =
  `bahira/xeno` (`osfs/libxenofs.c`, `.github/workflows/xvm-b243.yml`); M4 =
  `bahira/xeno` (`real-kv-validation/bench_spear_kv_fidelity.py`).
- Local checks limited to compilation + self-test (MinGW gcc on this
  i7-7660U: AVX2, no VNNI) and numpy on extracted data; every published
  number comes from a GitHub Actions run.
- Quick wins first: M1 then M4 (Python-only, one CI run in the background)
  while M2 and M3 are coded.

## Progress log

- (start) M1: PLAN written, issues created, baselines recorded.
- M4: gamma sweep wired into bench_spear_kv_fidelity.py (commit 26876a7), run 50659440916 success. Best aging decay90 0.8467 (8x) / decay95 0.9197 (4x) both below tail 0.8487 / 0.9261; mix85_95 dominated; d85+tail / d90+tail still below tail. Verdict doc docs/goal/M4-kv-aging-sweep.md, raw log docs/goal/M4-kv-aging-sweep-run-50659440916.txt. No hook wiring.
- M3: aging-LFU XENO_OS_HOTSET=2 coded (commit 25d4554) + sweep block; two runs 50661402316 / rerun 50662925830: LFU regression 31.90/32.22 s removed at aging 17.39/17.49 s (0.55x/0.54x of LFU) vs FIFO 16.81/17.38 (+3.4/+0.6%), PPL bit-identical; strict wall<=FIFO not met -> robustness win only, env-gated off. Docs docs/goal/M3-xvm-aging-lfu.md + raw logs archived; echo-line and -lm fixes in 25d4554.
- M2: B2 kernels + hook XENO_B2=1 coded (4fe1ae0); first CI run 50662734908 INVALID (dispatch gate XENO_B243 only, hook never reached: corrected on #89, fix d36965d incl. leftover-rows multi-token bug); rerun 50665358257 DONE: pp16 336.58 vs stock 262.08 = 1.284x, tg8 92.38 vs 60.71 = 1.522x, beats same-run B243 both; PPL == B243 bit-identical 5335.9548; RAM 125.93%. bench.yml 50662735205: b2 dotq8 1.41x, gemv4q8 1.62x, gemv4x2q8 2.44x per weight-token vs B243, selftest PASS.
