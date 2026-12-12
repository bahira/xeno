# M3 - Community & trust docs: findings

Date: 2026-12-12. Scope: create-only (no existing file edited).

## Files created

| File | Content | Facts it relies on |
|---|---|---|
| `CODE_OF_CONDUCT.md` | Contributor Covenant v2.1, contact adapted to GitHub | Maintainer `@bahira` (`LICENSE:3`) |
| `SECURITY.md` | Supported versions, private reporting, scope, secrets rule | `0.9.1` (`pyproject.toml:7`, `CHANGELOG.md:17`) |
| `docs/ROADMAP.md` | Prioritized, labelled measured / built / not measured | See the verification table below |
| `docs/goal/M3-community.md` | This report | - |

## Facts verified (file:line)

| Claim used in the docs | Source |
|---|---|
| Current version is `0.9.1` | `pyproject.toml:7`, `CHANGELOG.md:17`, `CITATION.cff:12`, `README.md:3` |
| Package name is `xenocodec` | `pyproject.toml:6` |
| Maintainer: Romain Abdel-Aal (`bahira`) | `LICENSE:3`, `pyproject.toml:13` |
| Repo: `https://github.com/bahira/xeno-2765` | `CITATION.cff:7` |
| Contact channel is GitHub issues (no email) | `CONTRIBUTING.md:49`; grep for email patterns in README/CONTRIBUTING/LICENSE/CITATION/pyproject returns nothing |
| Storage `66.40 %`, live RAM `72.54 %`, 290/290 exact | `README.md:131-132` |
| XPv4 1M: `0.129 ms` (`1,085×`) | `README.md:183` |
| Clustered 10-15× at 99.9 % pruned; isotropic 0.58-1.23× | `CHANGELOG.md:13-15` |
| INT8 pre-filter: 400/400 exact, 1.50× at N=1M, 3.56× fewer key bytes | `CHANGELOG.md:5-9` (**Unreleased**, not in 0.9.1) |
| HF model `ichibanm/Qwen4-35B-A3B-XENO` | `index.html:127`, `docs/CPU_OPTIMAL_MASTER_PLAN.md:318` |
| `llama.cpp` prefill parity 96.9 % | `README.md:216` |
| Python suite 45 passed; CTest 23/23 | `docs/NEXT_STEPS_PLAN.md:126-127` |
| HF shard SHA-256 sweep in progress | `docs/NEXT_STEPS_PLAN.md:129` |
| macOS wheel conditional | `docs/NEXT_STEPS_PLAN.md:134` |
| No Dockerfile / manifest at root | `Test-Path` on the repo root returned False for `Dockerfile`, `docker-compose.yml`, `MANIFEST.sha256`, `SHA256SUMS` |

## Facts I could NOT verify (do not quote these)

1. **Zenodo DOI - three different values.**
   - `README.md:8`: `10.5281/zenodo.25120890`
   - `CITATION.cff:6`: `10.5281/zenodo.25120889`
   - Task brief: `10.5281/zenodo.25122211`
   No file in the repo confirms which one resolves. I did not print a DOI in
   the new docs; `docs/ROADMAP.md` says the values must be reconciled. VERDICT:
   UNVERIFIABLE.
2. **CTest suite count.** `README.md:15` and `:21` say 21/21; `git log`
   (`994cc5d`) and `docs/NEXT_STEPS_PLAN.md:127` say 23/23. The README is
   stale. I used no count in the new docs. VERDICT: README claim FALSE (stale).
3. **External benchmark numbers vs `llama.cpp`/GGUF/`bitnet.cpp`.** None exist
   in the repo. `docs/ROADMAP.md` marks this "not measured" and claims nothing.
4. **arXiv paper.** Not published, no submission record. Marked "not measured".
5. **Dockerfile / SHA-256 manifest.** Absent (checked above). Marked "not
   measured", not presented as done.
6. **PyPI 0.9.1 wheel platforms.** `CHANGELOG.md:28` says "sdist + win_amd64
   wheel"; no other platform is claimed.

## Residual risk

- The Code of Conduct's contact is a GitHub handle, not an email. It is the
  only channel the repo actually publishes; if a private email is later added
  to the repo, this file should be updated.
- The DOI conflict should be fixed at the source (README badge or
  `CITATION.cff`) before any release note or paper cites the DOI.

## Resolution (lead review, 2026-12-12)

I resolved the DOI question by actually dereferencing each one
(`https://doi.org/...`):

| DOI | Resolves to | Verdict |
|---|---|---|
| `25120890` (README) | record v1, Apache-2.0, only a 381-byte CITATION.cff, "a newer version is available" | **stale - must not be cited** |
| `25120889` (CITATION.cff before) | the Zenodo page that shows the latest version DOI `25122211` | concept DOI (always latest) - valid |
| `25122211` | version 0.9.1, MIT, the real release files | **current version DOI** |

All three resolve, so "which is right" depends on intent: the concept DOI
(`25120889`) always points to the latest version; the version DOI
(`25122211`) pins exactly 0.9.1. `CITATION.cff` was changed to the version DOI
`25122211` (fixed). The README badge still shows the stale `25120890` and must
be changed to the concept DOI `25120889` (deferred until the concurrent README
edit finishes). The CTest count stays open for the same reason.

