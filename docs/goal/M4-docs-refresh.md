# M4 - Docs refresh (issue #54)

Done (each anchored to the current tree):
- `docs/ROADMAP.md`: Dockerfile entry now says [built] and describes `Dockerfile` +
  `Dockerfile.mcp` instead of "There is no Dockerfile".
- `docs/ROADMAP.md`: Zenodo DOI replaced by `10.5281/zenodo.25122211`
  (matches `CITATION.cff`, `README.md:13` and `docs/README.md:9`).
- `TOP10.md`: dated status note at the top listing the known-stale entries
  (8M-key mmap, Dinkelbach softmax, dense ceiling, HF shards) so the rest can stay the
  dated snapshot it is.
- `docs/goal/PLAN.md`: note that the old Status block is stale (M1-M4 reports exist).

Verified: file contents re-read after the edits; the DOI value cross-checked in
CITATION.cff. No code touched.

Not checked: the remaining doc disagreements listed in docs/ANALYSIS_SWARM_2026-12-16.md
(NEON claim, INT8 1.50x vs 2.09x, goal checkboxes, version mentions) - each needs a
measurement or a decision, not a blind edit.

Residual risk: none (docs only).
