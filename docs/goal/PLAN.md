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
- [ ] M7 - Top 10 #3 + docs sync + Pages + HF ledger (Top 10 #3 written:
      docs/TOP10-MUSTHAVES-3-2026-12-19.md; VERIFIED updated)
