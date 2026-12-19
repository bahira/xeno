# Goal - 2026-12-19 night run (until 06:00)

Objective: implement everything from `docs/TOP25-NEXT-2026-12-19.md` that can be
done from this workspace without a GPU or an external repo, prove it in CI,
write a new Top 10 must-haves list, and keep every doc/ledger in sync.
Each item is committed and pushed only after a local `-Werror` build + test.

Started 02:23 local. No GitHub issues created: the standing protocol forbids
public actions without explicit approval, and the user asked for commits/pushes,
not issues - this file is the ledger.

## Milestones

| # | Milestone | TOP25 items | Done criterion | Type |
|---|---|---|---|---|
| M1 | CDC store incremental index + parallel GC/scan | 11, 12 | index maintained on add/gc; O(1) lookups; OpenMP scan; tests pass | quick win |
| M2 | XLG1 head anchoring | 7 | `xeno_log anchor` prints a head digest + verify command detects truncation | quick win |
| M3 | Probe confidence interval + JSON counters | 23, 24 | probe reports an honest CI over N samples; `--json` counters on probe/audio/stream | quick win |
| M4 | CRC32C (SSE4.2) next to SHA-256 | 21 | hardware CRC verified against a software reference exhaustively | quick win |
| M5 | Bottom-k containment sketch for compressed search | 1 | zero false negatives on adversarial sets; measured filter power vs Bloom | flagship |
| M6 | XN27 spec written (decoder pseudo-code, vectors, limits) | 25 | `docs/XN27-SPEC.md` complete, golden vectors referenced | doc |
| M7 | New Top 10 must-haves #3 + docs sync + Pages + HF ledger | - | list written, VERIFIED/README/index.html updated, CI green | wrap-up |

Order: M1 -> M2 -> M3 -> M4 -> M5 -> M6 -> M7 (quick wins first, flagship with
the remaining time).

## Progress

Second stretch (04:07 -> 04:39): differential fuzz (#5) found a real UB (range-coder
negation) and an uninitialised read in the fuzz generator itself; both fixed, CI now
proves gcc == clang on 300 seeded cases (integrity 50438643601). XN27 conformance
vector files committed and drift-checked (#8 partial). `xeno_stream append` (Top 25
#10) delivered: extending a stream never recompresses the old blocks.

- [x] M1 - #12 done: xeno_gc store scan parallel (OpenMP), identical results
      (test suite green with and without -fopenmp). #11 deliberately not done:
      a store index GC trusts can delete live chunks if it drifts; the
      directory is the only safe source of truth (documented in xeno_gc.c).
- [x] M2 - #7 done: `xeno_log anchor` writes a 60-byte XLA1 anchor;
      `verify` accepts a hex head or an anchor file, rejects corrupted ones.
- [x] M3 - #23/#24 done: probe reports a 95% CI from per-block spread with a
      WIDE flag when it matters, plus `--json` counters.
- [x] M4 - #21 done: core/crc32c.h (SSE4.2 + table), tools/xeno_crc32c proves
      hw == sw exhaustively; 19x faster locally (227 -> 4401 MB/s).
- [x] M5 - #1 done: core/bottomk.h + SKT1 sidecar + `xeno_stream sketch` and
      `search --sketch` (padded per-block sketches, merged test: provably zero
      false negatives, all blocks skipped for an absent needle).
- [x] M6 - #25 done: docs/XN27-SPEC.md (container, 6 modes, range coder,
      tANS engine, limits, determinism, golden vectors, versioning).
- [x] M7 - Top 10 #3 written + 4 items delivered the same night (#1
      verify-store, #2 multi-needle search, #4 stereo mid/side, #6 resumable
      encode, #10 ratio-table gate), README/Pages updated, VERIFIED updated.
      HF ledger sync at the end of the night.

---

## Second ledger - ecosystem harvest (same night, separate session)

﻿# GOAL PLAN - ecosystem harvest (2026-12-19)

**Objective:** survey every repository on the `bahira` GitHub account, extract what can
serve (code, data, measured results, tools), and build one capstone that actually uses
the harvest - locally verifiable, no GPU required, no unmeasured number.

**Method:** GOAL mode - milestones tracked here and as GitHub issues, wide surveys done
by parallel subagents writing to `docs/goal/*.md`, Socratic review of every delivered
claim before it is accepted.

## Milestones

| # | Milestone | Done when | Type |
|---|---|---|---|
| M1 | Account inventory | every repo listed with one line: what it is, state, ecosystem group (`survey-account.md`) | quick win - DONE |
| M2 | Deep survey of the active XENO ecosystem | 3 non-overlapping subagent surveys (`survey-core.md`, `survey-research.md`, `survey-xpv4.md`), each sourced file:line, reviewed by me | swarm - DONE |
| M3 | Reusable-pieces catalog | `usable-pieces.md`: each piece with its source path, what it does, how it could serve us, cost to integrate | harvest - DONE |
| M4 | Capstone design | `DESIGN.md`: the one thing to build, its gate, why it is "fou", what it uses | decision - DONE |
| M5 | Capstone build | code committed locally, runs end to end | build - DONE |
| M6 | Verify + review | every number in the capstone output comes from a real run; Socratic pass recorded; final table | gate - DONE |

## Ground rules

- No push, PR or publication without explicit approval - local commits and docs only.
- A number ships with its command and raw output, or it does not ship.
- Subagents get exact scopes, verified paths and what NOT to touch; their findings are
  reviewed before acceptance.

## Third stretch - continue until 07:00 (started ~02:45)

| # | Milestone | Done criterion | Type |
|---|---|---|---|
| M7 | Fix the ppl SIGILL (#83) | ppl workflow green, or the issue carries the exact cause | quick win |
| M8 | .xnt batch 2: Qwen2.5-0.5B-Instruct, SmolLM2-360M/1.7B (all BF16, verified from their headers) | each HF repo verified with its .xnt | publish |
| M9 | Ledger + docs updated | this file and the showcase journal carry tonight's runs | wrap-up |

Progress:
- [x] M7 fix pushed (48952b3): llama-cpp-python from the baseline-safe CPU index; ppl rerun 50435646548 dispatched.
- [ ] M8 runs 50435682586 (Qwen 0.5B), 50435707208 (SmolLM2-360M), 50435710145 (SmolLM2-1.7B) dispatched.
