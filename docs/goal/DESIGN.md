# Capstone design - XENO Trust Ledger (final, 2026-12-19)

## Chosen: the cross-repo Trust Ledger

One tool that ingests the claim registries of the ecosystem, normalises every claim to
one row, replays what this machine can replay, and renders a single self-contained
dashboard where every row carries its source (`repo/file:line`) and a machine verdict.

Why this one: it is the only candidate whose gate runs tonight on this CPU-only box,
it consumes the top harvestable pick of all three surveys, and its result stays true
even where the fancy parts fail (an unverifiable claim is reported as such).

## Harvested sources (all anchor-verified by the surveys)

| Source | Registry | What we take |
|---|---|---|
| `bahira/xeno` | `docs/data/claims_*.json` (18 claims) | the manifest schema + the replayable CLI claims |
| `bahira/experiments` | `docs/ecosystem/claims.json` (cross-repo index) | the unified {repo,file,line,text,verdict} rows |
| `bahira/brainlab` | `artifacts/*.json`, `gate.py`, `power.py` | the artifact discipline; the gate (already ported to `scripts/certified_gate.py`) |
| `bahira/omega-inference` | `benchmarks/repro_manifest.py` | the doc-drift gate pattern |
| `bahira/xeno-lang`, `bahira/xeno-u` | `docs/VERIFIED.md` | the "verified / not verified" registry discipline |

## Verdicts

- `REPLAYED_MATCH` - a registered command was executed and its value is inside the
  archived range.
- `REPLAYED_MISMATCH` - executed, out of range (fails the tool).
- `ARCHIVED` - value inside its range, not replayable here.
- `OUT_OF_RANGE` - value outside its range (fails the tool).
- `REPORTED` - the source states a verdict (TRUE/FALSE/MEASURED/UNVERIFIABLE); echoed,
  marked as not checked by us.
- `UNVERIFIABLE` - no value, no replay: reported with the reason.

## Gate

- Every row names its source; 0 certified TRUE without a replay inside the range.
- The dashboard is one HTML file, < 200 KB, no external runtime dependency.
- The tool exits 1 if any `OUT_OF_RANGE` or `REPLAYED_MISMATCH` exists.

## Residual risk

Most rows are not replayable here (GPU, weights, other machines): they stay REPORTED or
ARCHIVED, never TRUE-by-us. The dashboard shows a REPLAYED count so the reader knows
how much was really executed.
