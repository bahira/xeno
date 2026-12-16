# Goal: make XENO-2765 adoptable (roadmap milestones as issues + execution)

Objective (restated): turn the "incontournable" roadmap into tracked GitHub
issues, then execute the code-only milestones in parallel with subagents:
reproducibility (Dockerfile, environment, one-command bench), robustness CI
(ASAN/UBSAN, macOS job, Python matrix), community/trust docs, and a SHA-256
manifest tool for the published HF shards. Distribution/announcements and the
arXiv paper need the user's accounts, so they are filed as issues but not done.

## Milestones

1. **M1 - Reproducibility** (quick win): `Dockerfile`, `environment.yml`,
   completed `bench_repro.sh`, README "quickstart" section.
   Done = files exist, `bash -n bench_repro.sh` passes, README updated.

2. **M2 - Robustness CI**: ASAN/UBSAN job, macOS job (header-only tests only,
   with an arm64 caveat), Python version matrix in `ci.yml`.
   Done = `ci.yml` parses, jobs are scoped to what is portable.

3. **M3 - Community & trust docs** (quick win): `CODE_OF_CONDUCT.md`,
   `SECURITY.md`, `docs/ROADMAP.md` (prioritized, honest).
   Done = new files only, no edits to existing docs.

4. **M4 - SHA-256 manifest tooling**: `scripts/publish_sha256_manifest.py`
   emits `SHA256SUMS.txt` for the HF repo's files from the Hub API.
   Done = script runs with `--dry-run` without network, documented.

5. **M5 - Benchmarks vs references** (partial): what can be installed here
   without a GPU; anything unmeasurable is documented as such.
   Done = honest note in `docs/ROADMAP.md`, no invented numbers.

6. **M6 - Issues mirrored on GitHub**: one issue per milestone above.
   Done = `gh issue list` shows them.

## Status

- [ ] M1
- [ ] M2
- [ ] M3
- [ ] M4
- [ ] M5
- [ ] M6

> Note 2026-12-16: the Status block above is stale (M1-M4 reports exist in this
> directory although the boxes are unchecked). Left as-is for history.

---

## Run 2026-12-16 (from the swarm analysis, docs/ANALYSIS_SWARM_2026-12-16.md)

Objective (restated): fix the indispensable defects found by the 4-way repo
survey and empirical runs - red CI on the lazy-FS path, a non-deterministic
test suite, a leaked secret plus a broken Cloudflare config, invisible or
fragile tests, a decoder without integrity checks, duplicated FWHT math, and
contradictory docs - documenting and verifying each step.

1. **M1 - Cloudflare hygiene** (quick win): remove the hard-coded Ko-fi token
   from `cloudflare/kofi-webhook.js`, convert `wrangler.toml` (which contains
   JSON) to a valid `wrangler.jsonc`. Done = no secret in source, config parses,
   worker behavior unchanged.
2. **M2 - Test hygiene** (quick win): gcc-availability and x86 guards in
   `tests/test_xpv4_plato_mcp.py` + `tests/test_xpv4_mcp.py`; make
   `xeno_py/tests/test_portable_parity.py` a collected pytest module.
   Done = it collects and passes; gcc-less hosts skip instead of erroring.
3. **M3 - Video decoder integrity**: propagate decode errors from
   `decode_mode3_rgb2d` so corrupt payloads are rejected.
   Done = corrupt payload returns an error, valid roundtrip unaffected.
4. **M4 - Docs refresh** (quick win): fix the stale/contradictory lines
   (Dockerfile "missing", two Zenodo DOIs, outdated TOP10 entries).
   Done = each corrected claim anchored to the current tree state.
5. **M5 - FWHT consolidation**: one shared helper used by `tfq.py`,
   `plato_private.py`, `exact_kv.py`. Done = the three test modules stay green.
6. **M6 - Suite stability**: looped runs to catch the intermittent failure or
   the silent native crash; fix if identified. Done = 3 consecutive clean runs
   or offender fixed with evidence.
7. **M7 - CI SIGBUS root cause**: analyze `tests/osfs_lazy_test.sh:229` and the
   lazy-FS path (`docs/data/ci/ci-49600287895.log:1384`). Done = code-anchored
   hypothesis plus a fix, or a documented blocker with exact evidence.

Constraints: no push/publish; commit locally only if asked; every claim in
`docs/goal/<milestone>.md` must be run-verified or marked unverified.

Status 2026-12-16: [x] M1 [x] M2 [x] M3 [x] M4 [x] M5 [x] M6 (residual risk documented) [x] M7 [x] M8 (KV bridge measured: +18.6% ppl, gate not met - see M8-kv-bridge-real.md)

## Constraints

- Subagents have non-overlapping file scopes: A owns README + Dockerfile +
  environment.yml + bench_repro.sh; B owns `.github/workflows/ci.yml` only;
  C owns new doc files only; D owns `scripts/` only.
- Subagents commit nothing and push nothing; they write findings to
  `docs/goal/<milestone>.md`. I review every deliverable (Socratic pass)
  before committing.
- No invented numbers: benchmarks that cannot run here are marked "not
  measured", never guessed.
