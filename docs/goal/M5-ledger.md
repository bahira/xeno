# M5 - Trust Ledger build log

**Built:** `tools/trust_ledger.py` (one tool, no dependency beyond the stdlib).

**Ingested:** 18 local manifest claims (`docs/data/claims_*.json`) + 538 rows from the
cross-repo claim index (`bahira/experiments docs/ecosystem/claims.json`,
`{repo,file,line,text,verdict}`) = **556 rows**.

**Run (2026-12-19, local low-end box):**

```
python tools/trust_ledger.py --ecosystem eco_claims.json --xeno-bin xeno_ledger.exe --out trust_ledger.html
rows=556 replayed=2 mismatch=0 archived=16 out_of_range=0 reported=538
wrote trust_ledger.html (191.9 KB)
exit: 0
```

**Replayed on this machine (real executions, fresh CLI build):**

- `xeno t README.md` -> ratio **2.38x**, archived 2.37, range [2.0, 2.8] -> REPLAYED_MATCH
- `xeno t LICENSE` -> ratio **1.65x**, archived 1.65, range [1.4, 1.9] -> REPLAYED_MATCH

**Gate:** PASS - 0 contradiction, dashboard 191.9 KB < 200 KB, exit 0, every row carries
its source (`repo/file:line` or manifest:metric).

## Socratic review

- **What exactly did you verify?** The 2 replays above (fresh binary, real runs) and the
  in-range status of the 18 manifest entries. The 538 reported rows are echoed from the
  source index - their verdict is the source's, not mine.
- **What would falsify this?** A manifest value outside its range (the tool exits 1),
  a replay outside its range (REPLAYED_MISMATCH), or an HTML over the size gate.
- **Which number comes from a run and which from text?** replayed=2 from runs now;
  archived=16 from earlier runs recorded in the manifests; reported=538 from the
  experiments index text.
- **What did you not check?** Every REPORTED row, and the ecosystem index itself was
  fetched, not regenerated.

## Residual risk

The dashboard is at 191.9 KB, close to the 200 KB gate: if the ecosystem index grows,
the rendering must shrink (detail text is already truncated at 140 chars) or the gate
must be re-argued. The replay registry only knows the xeno CLI today; extending it is
one function.
