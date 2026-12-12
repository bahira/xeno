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

## Constraints

- Subagents have non-overlapping file scopes: A owns README + Dockerfile +
  environment.yml + bench_repro.sh; B owns `.github/workflows/ci.yml` only;
  C owns new doc files only; D owns `scripts/` only.
- Subagents commit nothing and push nothing; they write findings to
  `docs/goal/<milestone>.md`. I review every deliverable (Socratic pass)
  before committing.
- No invented numbers: benchmarks that cannot run here are marked "not
  measured", never guessed.
