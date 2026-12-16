# Repo Analysis Swarm — 2026-12-16

Method: 4 parallel explorations (native C, Python/tests, docs/roadmap, ecosystem/tooling)
cross-checked with empirical runs on this machine: full pytest suite ×4, targeted CTest,
CI log inspection, file/hash checks. Every claim below carries an anchor; claims marked
`(unverified)` were read but not executed.

---

## 1. Verified state (empirical, this machine)

| Check | Result |
|---|---|
| `pytest` full suite (139 tests collected in 26 s) | Run 2: **139 passed** (162 s). Run 4: **passed**. Run 1: 1 failure at ~51% (name lost to `-q` truncation). Run 3: **silent native crash**, exit `-1`, no stdout at all (buffered output lost). |
| CTest `build-werror` smoke | `v9_xeno_exact_wave3` **passed** 0.10 s; `xpv4_topk_i8_exactness` **passed** 15.55 s (2/2). |
| CI log run 49600287895 (`docs/data/ci/ci-49600287895.log`) | **GREEN**: 0 `##[error]` lines, 17 completed jobs. The `Bus error` at `osfs_lazy_test.sh:229` is the expected SIGBUS check output (`25 ✅ / 0 ❌`). |
| `core/xeno_cross.h` vs `xeno_py/xeno_py/xeno_cross.h` | Identical (same SHA-256). |
| `cloudflare/wrangler.toml` | Contains JSON, not TOML → `wrangler deploy` fails as-is. |
| `cloudflare/kofi-webhook.js:16` | `expectedToken` hard-coded in clear (secret in source). |
| PyPI name | `pyproject.toml` and `xeno_py/pyproject.toml` both claim `xenocodec`. |
| `xeno_py/tests/test_portable_parity.py` | `no tests collected` (script with `main()` only, invisible to pytest). |

Suite stability verdict: **the suite is not deterministic**. Two of four runs were clean,
one had an isolated failure, one was a native crash with no trace. Same class of risk as
the CI SIGBUS: the lazy/mmap/native stack is where instability concentrates.

## 2. Defects, ranked

1. **CI is green** (P0, corrected 2026-12-16). `docs/data/ci/ci-49600287895.log`
   contains 0 `##[error]` lines and 17 completed jobs. The `Bus error` at
   `tests/osfs_lazy_test.sh:229` is the *expected* output of the SIGBUS check
   (`✅ mmap sur chunk corrompu : SIGBUS immédiat`, `BILAN LAZY : 25 ✅ / 0 ❌`).
   The earlier "CI red" reading was a misread (mine and the survey's). The lazy-FS
   risk remains real but unproven: no failing run exists in this log.
2. **Non-deterministic Python suite** (P0). 6 valid runs on 2026-12-16: 4 green,
   1 isolated failure at ~51%, 1 silent native crash (exit -1, no stdout, buffered
   output lost). The offender is still unknown; a verbose loop is the next step.
3. **Ko-fi worker**: secret in clear + invalid `wrangler.toml` (P1, security/deploy).
   `cloudflare/kofi-webhook.js:16`.
4. **Video decoder trusts its payload**: `decode_mode3_rgb2d` is void, `xv_decode_frame`
   returns 0 unconditionally → corrupt payloads undetected (`video/xeno_video.c:82`).
5. **Test hygiene**: `test_xpv4_plato_mcp.py:21` shells out to bare `gcc` with no skip
   (collection error on gcc-less hosts); `test_xpv4_mcp.py:51` hard-codes `-mavx2`
   (breaks non-x86); `test_portable_parity.py` is never collected.
6. **Docs disagree with reality** (stale but cheap to fix):
   `docs/ROADMAP.md:40` says a Dockerfile is missing (it exists, is tracked, and the M1
   report delivered it); two Zenodo DOIs coexist (`docs/ROADMAP.md:25` vs `README.md:13`);
   `TOP10.md` predates shipped work (8M-key mmap, Dinkelbach softmax, ternary dense
   ceiling, HF shards); INT8 prefilter quoted 1.50× vs 2.09× without reconciliation;
   `docs/goal/PLAN.md:37-42` milestones all unchecked despite delivered reports;
   NEON claimed "verified in CI" in `README.md:149` while roadmaps say "not implemented"
   (CI does have an arm64-neon job → the roadmaps are the stale side) (unverified locally).
7. **Version ambiguity**: code says `0.9.1` everywhere (`pyproject.toml:7`,
   `bindings/python/xenocodec/__init__.py:18`); some docs still mention 0.9.2.

## 3. Synergies / combos (what composes into one deliverable)

1. **Compressed-KV stack** — Frontier #3 KV bridge + #8 hybrid state-horizon + exact KV
   head + KV router + SPEAR eviction are four partial pieces of one "long context on
   small RAM" story. Missing piece: the real-model perplexity delta (both #3 and #8 are
   PARTIAL on exactly that measurement).
2. **MoE-on-16GiB** — expert pager (#7) + `xeno-osfs` lazy FS + streaming loader +
   MoE-aware streaming. Missing: wiring the osfs fault path into the pager and running a
   real MoE checkpoint (the CI SIGBUS shows that path is not yet trustworthy anyway).
3. **VocabHorizon productization** — grammar-masked (#2) + speculative verify (#5) +
   standalone package (#23). All engines exist; only packaging is missing.
4. **Private cross-model RAG demo** — `.plato` adjoint router (#1) + zero-rebuild seed
   rotation (#6) + Freivalds/Merkle ledger (#10). All IMPLEMENTED; needs one end-to-end
   demo and its numbers.
5. **Consolidation** (simplify): 3 MCP servers → 2 (`bindings/mcp` ≈ `integrations/mcp`);
   FWHT implemented 3× (`tfq`, `plato_private`, `exact_kv`) → 1 helper (~60 lines);
   native lib discovery/build duplicated 4× (`v7`, `xpv4`, `vocab_horizon`, `xeno_inf`)
   → 1 `_dll.find_or_build`; BF16 RNE re-implemented in 5 test files although
   `xeno_py.bf16` exists; `bench_repro.ps1/.sh` + `benchmarks/bench_all.ps1` + `bench.yml`
   = 4 harnesses → 1; `build-win` and `build-werror` are duplicate configurations;
   `xeno_py/pyproject.toml` reuses the published name `xenocodec` while its wheel is
   never published → rename.

## 4. Improve / Expand / Simplify / Verify

**Improve** (fix what is broken)
- Reproduce and fix the `osfs_lazy_test.sh:229` SIGBUS.
- Stabilize the suite: looped runs with `--tb=long -x`, then fix the offender.
- Rotate the Ko-fi token out of source; convert `wrangler.toml` → `wrangler.jsonc`.
- Add payload integrity check to the video decoder.

**Expand** (finish what is started)
- Measure the KV-bridge perplexity delta on a real model (turns #3 and #8 from PARTIAL
  into measured results).
- Package VocabHorizon (mask + speculative verify) as one deliverable.
- One real MoE checkpoint through the expert pager.
- One private-RAG end-to-end demo with published numbers.

**Simplify** (delete/merge)
- MCP servers 3 → 2; FWHT 3 → 1; native loader 4 → 1; bench harnesses 4 → 1;
  build dirs 4 → 2 (`build-werror` + `build-noomp`).
- Rename `xeno_py` distribution; make `test_portable_parity.py` a real pytest module.
- Refresh `TOP10.md`, `docs/ROADMAP.md`, `docs/goal/PLAN.md` from the current state.

**Verify** (measure what is claimed)
- Real-model gates of Frontier Wave2 (#3, #7, #8).
- Reconcile the Int8 1.50× vs 2.09× quotes by re-running one bench with both methods.
- Confirm NEON status against the arm64 CI job.
- Dockerfile "one command on a clean machine" gate (roadmap still says missing).

## 5. Suggested order

1. CI SIGBUS (P0, blocks trust in everything lazy).
2. Suite stability loop (P0, cheap).
3. Ko-fi secret + wrangler fix (P1, 10 min).
4. Consolidation pass (FWHT, native loader, MCP, PyPI name) (P1, mechanical).
5. One measured scientific gate: KV-bridge perplexity on LFM3 (P1, highest leverage).
6. Docs refresh in the same commit as each change.

## 6. Residual risk

- The flaky failure/crash was not reproduced on demand; the offender is unknown.
- Native surveys relied on existing build dirs (4 days stale vs the current
  `CMakeLists.txt`); no full rebuild was run.
- Doc claims were spot-checked, not exhaustively re-verified: the 42 KB
  `CPU_OPTIMAL_MASTER_PLAN.md`, grant briefs and paper PDFs were not re-read.
- Speeds/ratios quoted from docs were not re-measured here (only test/CTest/CI state was).

## 7. Breakthrough menu (2026-12-16)

**Implemented: certified private retrieval** (`tests/test_certified_private_rag.py`,
1 passed). Composes the private FWHT index + Freivalds ledger + Merkle commitment:
the client can certify (a) the +-1 Hadamard core of the rotation was applied exactly
(2^-244 false-accept bound), (b) the stored shards are untampered (1-bit detection),
(c) the returned top-k is bound into a certificate digest. Negative controls assert
that a lying server, a wrong seed and a tampered shard are all caught.

**Open problem found while designing it**: proving *completeness* of the top-k to a
client who cannot see the index. Two tempting designs fail:
- Cauchy-Schwarz norm commitments: `ub_i = ||q|| ||v_i||` is too loose - for clustered
  high-dim data `ub_i > s_k` for almost every vector, so the proof says nothing.
- Random spot-checks over Merkle proofs: soundness per draw is ~1/N - useless at scale.
What would work: expose the engine's own dual AABB/ball bounds as a verifiable
transcript (per-pruned-vector bound + norm commitment), or trustless re-execution.

**Ranked next combos** (each uses shipped pieces only):
1. KV-bridge perplexity delta on a real model - converts two PARTIAL gates (#3, #8)
   into one measured result; highest scientific leverage. **Measured**
   (`real-kv-validation/bench_real_kv_bridge.py`, Qwen2.5-0.5B -> 0.5B-Instruct):
   +18.57 % perplexity vs full target prefill (gate wanted < 0.5 %), argmax 97/128,
   mean layer cosine 0.903, shuffled-anchor control 1.6M ppl. The gate fails; the
   attention-level transfer is real. Details: `docs/goal/M8-kv-bridge-real.md`.
2. VocabHorizon under lossy weights: inflate the AABB bounds by the quantization
   error bound (`||dW|| * ||x||`) to keep the argmax certificate valid on TFQ tier-1
   weights - real math, contained C change. **Prototype done** (`tests/test_vocab_horizon_quant_cert.py`):
   using the engine semantics read from `core/xeno_vocab_horizon.h` (per-row INT8
   weights, query scaled by `max|x|/64`), the naive INT8 argmax was WRONG on 13/300
   random queries while the certificate `gap > 2e` never lied: 2 certified, 298
   abstained. The bound is sound; tightening `e` (per-row instead of global norms)
   is what would raise the certified fraction.
3. End-to-end certified inference: weight Merkle root + v7 lossless decode +
   Freivalds matmul + VocabHorizon argmax -> one certificate per token.
4. `v7e` decoder speedup (tANS-family entropy coder) - docs measure ~0.70 GB/s vs
   25-28 GB/s raw blocks; biggest performance prize but needs a profiler first.
