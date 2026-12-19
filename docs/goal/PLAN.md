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
