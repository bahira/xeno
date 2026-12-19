# Survey: bahira GitHub repositories (XPv4 / XENO family)

Read-only survey, 2026-12-19. Method: `gh` metadata for all 23 in-scope repos, then README
first, docs where they exist, and key source files (fetched raw through the GitHub API).
Nothing was built or run; no weights, npz or other binaries were read. Every number below is
**repo-published** (quoted from the file named next to it), not re-measured here.

State convention: **archived** = GitHub `isArchived`; **active** = not archived and last push
within 30 days of 2026-12-19; **stale** = not archived and older than 30 days.

---

### xpv4-cuda-d128 - Cuda, last push 2026-12-17
- Purpose: CUDA port of the D=128 XPv4 page/chunk scan, with a CPU host simulator as the oracle.
- State: active (not archived).
- What exists: `README.md`, `xp_d128.cu` (10,188 B), `hostsim.c` (6,290 B), `Makefile`, `LICENSE`, `.github/workflows/community.yml`.
- Reusable pieces:
  - `xp_d128.cu` - `scan` kernel: one block per page, 16 threads = 16 chunks; page bound in shared memory, chunk gate, packed `atomicMax` on a monotonic float key (`f2key`/`key2f`). Structure confirmed by reading the file's declarations (`__global__ void scan`, `block_ub`, `score`).
  - `hostsim.c` - executes the *same* `scan()` decision logic in plain C against a brute-force FP32 oracle; a ready-made correctness harness for any XPv4 port.
- Measured claims (repo-published): `README.md` - hostsim PASS on WSL gcc 13.3 with `SIGMA=0.1 DP=3 DC=1`: oracle arg=704246 score=39.35788, scan arg matches, pages 88/4096, chunks 759/65536 (1.158%), 0 bound violations, 7.6 ms.
- Negative results / dead ends: `README.md` - no GPU and no `nvcc` where written; the CUDA code has **never been compiled or run**, so CUDA correctness is unproven. Only the algorithm is host-validated.
- Harvest idea: lift `hostsim.c` as the regression oracle for any new XPv4 kernel, and the packed-`atomicMax` top-K trick for a GPU exact-search kernel in the capstone.

### xpv4-d128 - C, last push 2026-12-15
- Purpose: GQA attention at D=128 over 1M keys on the XPv4 page hierarchy, checked against brute-force FP32 softmax.
- State: active (not archived).
- What exists: `xp_d128_gqa.c` (46,463 B), `xp512_d128.c` (1,440 B), `xp512_d128.h` (540 B), `Makefile`, `run.sh`, `README.md` (17 KB, the most detailed measured report in the family).
- Reusable pieces:
  - `xp_d128_gqa.c` - full engine: int8 page/chunk metadata, dual box/ball bound, k-d page tree (`TREE=1`), diagonal-Mahalanobis ellipsoid bound (`ELL=1`), exact band (`BAND`), optional INT4 tier-0 (`D128_INT4=1`), `CHUNK_SZ` compile knob, AVX-512 dispatch (`use_avx512()`), OpenMP.
  - `xp512_d128.c` / `.h` - AVX-512 VNNI versions of the two integer dots (`xp512_dot_i16_i8_128`, `xp512_box_dot_128`), bit-identical to AVX2.
- Measured claims (repo-published, `README.md`; i7-7660U, 2 cores, WSL gcc 13.3, N=1M, D=128): batch 1/8/16 = 7.065/31.583/92.465 ms vs vanilla 90.82/749.98/1403.80 ms (12.9x/23.7x/15.2x), hits 1/1, 8/8, 16/16, min cosine 0.999557/0.999414/0.999414, max dlogZ 5.6e-4/6.3e-4/6.3e-4, chunks 12,882/90,849/285,678; build 1339.82 ms; footprint 299.25 MiB vs 1024 MiB FP32 (3.42x). `CHUNK_SZ` sweep: 16 -> 12.5% opened / cos 0.999301; 2 -> 0.9% / 0.999907; 1 -> 0.1% / 0.999983 (speedup 13.9x -> 2.8x, footprint 299 -> 794 MiB). INT4 tier-0: 171.25 MiB, worst cos 0.993489 at B=16.
- Negative results / dead ends (all `README.md`): page k-d tree pruned 0/65536 pages at the page-loop cutoff (+41 ms); aggressive tree cutoff collapsed cosine to 0.0156; ellipsoid bound changed `ck`/cosine not at all (and slightly lowered cosine where it binds); adaptive exact band `BAND` gave identical `ck`/`min_cos` for more time; k-d clustering gave a *worse* fidelity/opened frontier; `CHUNK_SZ=1` fast path gave no speedup (memory-bound metadata); int8-value accumulation (`VAL_I8`) no change. Also: the pasted `ck=1` / `min_cos=0.99998` is not reproducible at 16-token blocks - the residual is the mass beyond the cutoff, not any single approximation.
- Harvest idea: this is the reference implementation for the whole family - reuse its bound-evaluation modes and its measured frontier as the calibration basis for any capstone index; reuse `xp512_d128.c` verbatim as the AVX-512 fast path.

### xpv4-exact-vecdb - C, last push 2026-12-15
- Purpose: zero-build exact vector search (Top-K) with dual AABB/ball branch-and-bound over super-pages; 100% recall by construction.
- State: active (not archived).
- What exists: `src/xp_uc2_vecdb.c` (23,017 B, one-file engine), `docs/index.html` + `docs/engine.js` (browser demo), `test/engine.test.js` (Node test), `Makefile`, CI workflow.
- Reusable pieces:
  - `src/xp_uc2_vecdb.c` - int8 page metadata (box `L`,`U`, quantized mean, radius), heap-based best-first search with exact FP32 rerank; `make check` asserts recall for K=1/10/50.
  - `docs/engine.js` - dependency-free JS port of the same branch-and-bound shared by demo and test; useful for any web demo of the capstone.
- Measured claims (repo-published, `README.md`; N=1,048,576, D=64, 60 planted targets, i7-7660U): Top-1 27.482 ms brute vs 0.255/0.315 ms (107.9x); Top-10 20.522 vs 0.240/0.314 ms (85.5x); Top-50 20.956 vs 1.141/1.196 ms (18.4x); recall 100% for all K; build 2.9 s; index 77.75 MiB vs 256 MiB FP32 (3.29x smaller).
- Negative results / dead ends: `README.md` - the first port missed a Top-10 target even with every pruning stage disabled, which pinned the bug on duplicated ids in the seed heap; fixed and now enforced by `make check`. Limits: D=64 and 16-vector chunks are compile-time constants; single query at a time; speed depends on data separability.
- Harvest idea: the int8 bound + exact-rerank pipeline is the production-shaped version of the family's algebra; the JS core is a ready demo/teaching artifact for a capstone.

### xpv4-exact-vec-d128 - C, last push 2026-12-15
- Purpose: exact Top-K token search over 2^20 D=128 vectors with page + chunk pruning, 100% recall vs exhaustive oracle.
- State: active (not archived).
- What exists: `xp_vec_d128.c` (8,150 B, read in full), `run.sh`, `Makefile`, `README.md`.
- Reusable pieces:
  - `xp_vec_d128.c` - the cleanest readable instance of the family template: `Block {float L[D], U[D], mu[D], radius}`, `block_ub()` = `min(box, <Q,mu>+|Q|R)`, sorted page list, K-th-best stop rule, brute-force oracle and bound-violation counter in the same `main`. Good as a teaching/reference file.
- Measured claims (repo-published, `README.md`; i7-7660U, D=128, N=2^20, K=10, sigma=0.1): build+index 5062.1 ms; brute Top-10 110.7 ms vs XPv4 2.4 ms; pages 10/4096, chunks 64/65,536, tokens 1024/1,048,576 (0.098%); same_set=1; 0 bound violations; recall 100%.
- Negative results / dead ends: `README.md` - bounds are exact FP32 algebra, not the int8 production kernel; one synthetic dataset only; "read" counts exact scores, not memory traffic.
- Harvest idea: use it as the minimal test bed when porting the bound algebra to a new backend (it has oracle + violation check built in).

### xpv4-crispr-d128 - C, last push 2026-12-15
- Purpose: 32-mer CRISPR off-target search at D=128 (one-hot Hamming keys) with the XPv4 dual bound and brute-force oracle.
- State: active (not archived).
- What exists: `xp_crispr_d128.c` (10,291 B), `run.sh`, `Makefile`, `README.md`.
- Reusable pieces: `xp_crispr_d128.c` - domain lifting to one-hot keys, int8 box + float centroid/radius blocks, non-negative-query box bound `sum_{Q>0} U`, page/chunk mean fallback with `DP`/`DC` margins, `cand_insert` top-K.
- Measured claims (repo-published, `README.md`; BETA=8): build+index 1296.8 ms; brute 104.0 ms vs XPv4 5.6 ms; hits 1/1; cos 1.000000; dlogZ 0.00085; chunks 16/65,536 (0.024%); 0 bound violations over 69,632 blocks.
- Negative results / dead ends: `README.md` - `DP`/`DC` are heuristic knobs, not a fidelity guarantee; the easy needle-dominated data does not stress the mean fallback; one synthetic library; at D=128 unclustered keys barely prune (clustered data is what makes it work).
- Harvest idea: the one-hot/Hamming lifting is directly reusable for any token-matching or binary-code search in a capstone.

### xpv4-hopfield-d128 - C, last push 2026-12-15
- Purpose: exact thermodynamic oracle (max score, logZ, F, <E>, S, posterior mean) over 2^20 patterns at D=128 with XPv4 pruning.
- State: active (not archived).
- What exists: `xp_hopfield_d128.c` (9,484 B), `run.sh`, `Makefile`, `README.md`.
- Reusable pieces: `xp_hopfield_d128.c` - softmax/thermodynamic accumulator on top of the same block index; useful as the template for any partition-function estimate over a pruned index.
- Measured claims (repo-published, `README.md`; SIGMA=0.1 BETA=2): build 5032.1 ms; brute 316.9 ms vs XPv4 2.5 ms; hits 1/1; cos 1.000000; dF=dE=dS=0.000000; chunks 16/65,536 (0.024%); 0 bound violations.
- Negative results / dead ends: `README.md` - 6-decimal agreement is easy with needle-dominated data; margins are heuristic; FP32 algebra only; synthetic patterns.
- Harvest idea: if the capstone needs a softmax/energy readout over the index, this is the exact-accumulation pattern to copy.

### xpv4-shannon-d128 - C, last push 2026-12-15
- Purpose: soft-MAP decoding of a 2^20-codeword binary linear code at D=128 with XPv4 pruning and a brute-force oracle.
- State: active (not archived).
- What exists: `xp_shannon_d128.c` (10,047 B), `run.sh`, `Makefile`, `README.md`.
- Reusable pieces: `xp_shannon_d128.c` - LLR query, ±1 codeword keys, logZ + posterior-mean accumulation (same block machinery).
- Measured claims (repo-published, `README.md`; ALPHA=2.0): build 883.9 ms; brute 290.6 ms vs XPv4 1.8 ms; hits 1/1; cos 1.000000; dlogZ 0.00000; chunks 1/65,536 (0.002%); 0 bound violations.
- Negative results / dead ends: `README.md` - tight signal makes the agreement easy; dense random codes would prune far less; synthetic code and single query.
- Harvest idea: the code/LLR lifting shows how to feed discrete ±1 data into the index; reusable for any decode-style capstone task.

### xpv4-plato-d128 - C, last push 2026-12-15
- Purpose: cross-model latent transfer at D=128 with zero index rebuild - fit `(R, s)` on anchor pairs, query the donor index with the adjoint.
- State: active (not archived).
- What exists: `xp_plato_d128.c` (11,760 B), `run.sh`, `Makefile`, `README.md`.
- Reusable pieces: `xp_plato_d128.c` - orthogonal Procrustes via Higham polar iteration, scale fit `s = trace(R^T M)/||A||_F^2`, adjoint query mapping, value transfer, donor index over 2^18 `(K_A,V_A)` memories, and a `D` compile parameter (`make D=64`).
- Measured claims (repo-published, `README.md`; N=262144, SIGMA=0.03, ANOISE=0.02, anchors=512): build 8298.8 ms; fitted s=1.85000 vs true 1.85; orth_err 1.710e-12; adjoint identity err 4.974e-14; query alignment cos 0.999992 vs control 0.05946; top-1 agree=1; value transfer cos 0.999993; 0 bound violations. D-sweep table (D=64..1024) in the README: orth_err 3.6e-13..2.6e-10, build 5.4 s..622.8 s.
- Negative results / dead ends: `README.md` - the rotation is fitted on synthetic anchors from a known random orthogonal matrix, not real model hidden states; `0.999993` is not evidence of cross-model telepathy; mingw caveat: including `windows.h` defines `D 32` and clobbers the dimension macro.
- Harvest idea: if the capstone transfers latents between models or spaces, this is a drop-in Procrustes alignment + adjoint-query pattern; the `D`-parametrized single file is easy to lift.

### xpv4-kv-router - C, last push 2026-12-15
- Purpose: keep the long-context KV cache in CPU RAM and send the GPU only hot chunks plus a 268-byte background summary; CPU reference implementation.
- State: active (not archived).
- What exists: `src/xp_kv_router.c` (7,834 B), `docs/index.html` (demo), `Makefile`, CI workflow, `README.md`.
- Reusable pieces: `src/xp_kv_router.c` - hot-set selection, BF16 packet build, 268-byte summary (`SUMMARY_BYTES`), reconstruction `sum_hot w_i v_i + bg_weight * summary`, cosine-vs-ground-truth check with a `check` mode.
- Measured claims (repo-published, `README.md`; N=65,536, D=64, MinGW gcc 15.2, 2 cores): strong needle K=16: payload 4,396 B vs full cache (3,816x), cos 0.999917, hot weight 0.817; K=256: 65,836 B (255x), 0.999953. Diffuse query: K=16 cos 0.926160 (hot weight 0.013), K=256 0.943600. PCIe 25 GB/s is a bandwidth *model*, not a measurement.
- Negative results / dead ends: `README.md` - diffuse attention is lossy (~0.93); the router scores every key (no XPv4 pruning yet); no GPU transfer measured.
- Harvest idea: this is the serving-side story for the capstone - pair the XPv4 pruner with this packet/summary protocol instead of scoring every key.

### xpv4-quantum-d128 - Python, last push 2026-12-15
- Purpose: ground-state search and Gibbs thermodynamics over 2^20 Pauli-Z sign vectors at D=128, with XPv4 pruning, a reusable index API and a brute-force oracle.
- State: active (not archived).
- What exists (from the tree):
  - Core: `xp_quantum_d128.c` (14,283 B), `include/xp_index.h` (1,745 B), `src/xp_index.c` (12,153 B).
  - Tests/CI: `tests/test_index.c`, `tests/test_project.py`, `.github/workflows/ci.yml`, `deploy-pages.yml`.
  - Labs/tools: `experiments/xp_lab.c`, `experiments/ising_lab.c`, `tools/oracle.py`, `tools/run_experiments.py`, `tools/analyze_results.py` (41,756 B), `tools/build_dashboard.py`, `tools/run_ising_experiments.py`, `tools/run_targeted.py`, `examples/multiqueue_bench.c`.
  - Results: `results/all.jsonl` (255 historical runs per `ANALYSIS_FR.md`), `baseline.csv`, `breakthrough.csv`, `beta.csv`, `geometry.csv`, `ising.*`, `margins.csv`, `modes.csv`, `scale.csv`, `scaling_nq.csv`, `seeds.csv`, `summary.json`, `multiquery.json`, `targeted_beta.jsonl`, `targeted_negative.jsonl`, `plots.svg`, `analysis.html`, `dashboard.html`.
  - Docs: `README.md` (short), `ANALYSIS_FR.md` (20 KB French audit), `USE_CASES_FR.md`/`.html`, `REPO_MANIFEST.json`, `LICENSE-COMMERCIAL.md`.
- Reusable pieces:
  - `include/xp_index.h` + `src/xp_index.c` - the only library-shaped XPv4 core in the account: immutable index over int8 vectors, `xp_index_build/query/free/memory_bytes/count/dimension`, result struct with pages/chunks pruned, states scanned, `certified` flag; query is certified by outward-rounded admissible bounds, `topk` seeds the incumbent, `XP_ERANGE` on unrepresentable finite q.
  - `tools/oracle.py` - independent analytic oracle; `tests/test_project.py` - contract/adversarial tests; `experiments/ising_lab.c` - non-separable Ising model with exhaustive ground state and certified bracket.
- Measured claims (repo-published): `results/baseline.csv` - XPv4 2.4-2.6 ms vs brute 298.9 ms, chunks_open 7, `dF_mf` 0.31497 vs `dF_exact_rw` 1.4e-7. `results/breakthrough.csv` - exact no-index path 0.02 ms per query, e.g. default seed: arg 42278, E_gs -20.0896, F_exact -20.9716, S_exact 4.4797. `README.md` also carries a Zenodo DOI (10.5281/zenodo.25120896).
- Negative results / dead ends: `baseline.csv` shows the mean-field Gibbs fallback is off by ~0.315 in F while the exact path is at 1.4e-7; `ANALYSIS_FR.md` section 8 is titled (in French) "Thermodynamics: the error is structural, not measurement noise" (headings only were read). Section 12 documents explicit rejection of `BETA=0/nan/abc`, negative beta, negative DP/DC; `DP=DC=1e30` is accepted but opens everything (ablation).
- Harvest idea: `xp_index.{h,c}` + `oracle.py` + `test_project.py` is the most complete verification kit for a capstone's exact index; the `results/*.csv` give calibration curves (margins, geometry, modes, scaling) without re-running anything.

### xpv4-moe-d128 - C, last push 2026-12-15
- Purpose: per-expert top-M token routing over 2^20 tokens at D=128 with page + chunk XPv4 pruning and a brute-force oracle per expert.
- State: active (not archived).
- What exists: `xp_moe_d128.c` (8,253 B), `scripts/validate_gcc_clang.sh`, CI workflow, `run.sh`, `Makefile`, `README.md`.
- Reusable pieces: `xp_moe_d128.c` - K-side routing loop over E=8 experts, top-M selector (`MTOP 64`), same block bound, per-expert counters.
- Measured claims (repo-published, `README.md`; SIGMA=0.1 E=8 M=64): build 4980.9 ms; experts exact 8/8; total brute 896.2 ms vs XPv4 34.1 ms; pages 444, chunks 5520, tokens 88,320 (8.4% of the 8-expert total); 0 bound violations (expert 0).
- Negative results / dead ends: `README.md` - models K-side routing only, not the expert MLP; "read" is exact scores, not memory traffic; synthetic tokens/random experts.
- Harvest idea: the per-expert multi-query loop is the natural consumer of a shared exact index - a capstone could route many heads/experts over one index with this pattern.

### xpv4-fgt-d128 - C, last push 2026-12-15
- Purpose: 127-d Gaussian KDE lifted to D=128 (append `-0.5||x||^2`), pruned with the XPv4 dual bound against a brute-force oracle.
- State: active (not archived).
- What exists: `xp_fgt_d128.c` (10,807 B), `run.sh`, `Makefile`, `README.md`.
- Reusable pieces: `xp_fgt_d128.c` - the lifting trick (`K=[x,-0.5||x||^2]`, `Q=[q,1]`) that turns a kernel softmax into a dot-product search; int8 value tier + float block metadata.
- Measured claims (repo-published, `README.md`): build 5320.6 ms; brute 316.6 ms vs XPv4 2.5 ms; hits 1/1; cos 1.000000; dlogZ 0.00000; chunks 16/65,536 (0.024%); 0 bound violations.
- Negative results / dead ends: `README.md` - needle-dominated data is easy; heuristic margins; one synthetic corpus; D=128 needs clustered points for pruning.
- Harvest idea: the lifting formula is directly reusable whenever the capstone needs kernel-density / RBF scoring on top of an inner-product index.

### xpv4-avx512 - C, last push 2026-12-15
- Purpose: standalone AVX-512 VNNI kernels for the XPv4 pruning bounds, next to an AVX2 reference and a scalar oracle.
- State: active (not archived).
- What exists: `xp512.h`, `xp512_kernels.c` (1,575 B), `xp_avx512.c` (4,566 B harness), `run.sh`, `Makefile`, `README.md`.
- Reusable pieces:
  - `xp512_kernels.c` - `xp512_box_dot` (`_mm512_dpwssd_epi32` over int16 query × int8 L/U chosen by `neg` mask) and `xp512_exact_dot` (`_mm512_cvtepi8_epi32` + `_mm512_fmadd_ps`); `XP512_D` is 64.
  - `xp_avx512.c` - 100,000-case comparison harness against scalar/double references with the `gamma_64` FP32 tolerance.
- Measured claims (repo-published, `README.md`): AVX2 box dot vs scalar 0/100,000 mismatches; exact dot 0/100,000 out of tolerance; `RESULT: PASS`. AVX-512 path compiled and `objdump`-confirmed (`vpdpwssd %zmm`, `vfmadd132ps %zmm`) but **not executed** (no AVX-512 hardware on the authoring machine).
- Negative results / dead ends: no measured AVX-512 speedup (2-4x is claimed by construction only).
- Harvest idea: drop these two kernels into any AVX2/AVX-512-dispatched capstone bound evaluator; the harness is a ready bit-exactness test.

### xeno-quantum - C, last push 2026-12-15
- Purpose: sparse state-vector quantum circuit simulator in compressed space; one file, `top20.c`, bundles 20 "miracles".
- State: active (not archived).
- What exists: `top20.c` (49,725 B), `README.md`, `LICENSE`.
- Reusable pieces: the quantum sections inside `top20.c` - compressed Hadamard evolution of a 20-qubit state (`[#15]`) and RoPE KV-cache Hölder pruning (`[#10]`, 32K ctx, D=64, 98.44% pruned, recall 8/8 in the verified run).
- Measured claims (repo-published, `README.md`): 20-qubit 2^20 states compressed to 1.5 KiB vs 8 MiB, unit norm 1.000000 (reproduced on Windows: `20/20 MIRACLES COMPLETE IN 7.52 s`, peak 105.9 MiB). The README's 15-qubit Grover line (99.6% pruned, |21845>) is *not* produced by this binary.
- Negative results / dead ends: `README.md` - the Grover claim is marked unverified because `top20.c` contains no Grover code; 1.5 KiB is a specific mostly-zero circuit, not general 20-qubit simulation.
- Harvest idea: the compressed-state representation is a ready trick for any capstone component that simulates or stores sparse high-dimensional state; the KV Hölder pruning section overlaps the XPv4 theme.

### xeno-moe - C, last push 2026-12-15
- Purpose: ZeroCopy-MoE - route Top-2 experts and execute in-register on compressed weights without materializing the full expert tensor.
- State: active (not archived).
- What exists: `zerocopy_moe.c` (10,592 B), `README.md`, `LICENSE`.
- Reusable pieces: `zerocopy_moe.c` - one self-contained `test_zerocopy_moe()`: BF16 pack/unpack (`f2b`/`b2f`), Top15-4bit pinned weights, exact gate routing, selected-expert decode, raw-vs-zerocopy timing with warm-up/best-of-5.
- Measured claims (repo-published): `README.md` - the Linux report says 256 MiB -> 185.5 MiB, exact Top-2, 11.92 ms -> 5.42 ms (x2.20 to x3.56, up to x8.91 under memory pressure), `max|dy| = 1.78e-15`; a WSL 2-core run reproduces exact Top-2 (`2/2 EXACT (#5,#2)`) but not the speedup.
- Negative results / dead ends: `README.md` - on 2 cores the zero-copy path is slower: 0.73x in the first run, median ~0.93x over 5 warm runs (1 thread: 0.91-1.19x). The file is an external reference source, not built by CI; `max|dy|` is not printed by it.
- Harvest: reuse the exact-routing + decode-only-selected-experts structure if the capstone needs an MoE stage; don't expect the speedup without bandwidth.

### xeno-db - C, last push 2026-12-15
- Purpose: compressed columnar OLAP store queried with min/max pushdown without full decompression.
- State: active (not archived).
- What exists: `suite/xenodb.c` (10,805 B), `suite/xenodb.h` (891 B), `suite/test_db.c` (4,780 B), `suite/run_real_corpus.py`, `suite/sensors.xenodb` (23 MB sample store), `miracles/xenodb.c` (11,687 B, ctypes library variant), `miracles/xenodb_demo.py`, `README.md`.
- Reusable pieces:
  - `suite/xenodb.h` - tiny API: `xenodb_write_bf16`, `xenodb_read_all_bf16`, `xenodb_query_ge(path, threshold, stats)`, `XDB_TILE_ROWS 4096`, stats counters (tiles pruned / fast-min / mantissa skipped).
  - `suite/xenodb.c` - Top7-3Bit tile encoding with per-tile min/max pushdown, plus a persistent `mmap` cache keyed by path+inode+size+mtime (single entry).
  - `miracles/xenodb_demo.py` - ctypes ingest/query/audit demo.
- Measured claims (repo-published, `README.md`): Linux 12.00 GiB / 3.22B rows -> 860.73 MiB (7.00%); `WHERE val>18.0` 3.69 ms, 99.9232% tiles pruned, 151 hits, 211 anomalies, 50/50 round-trip. WSL 32 MiB -> 22.17 MiB (69.29%), round-trip `memcmp==0`, 3891/4096 tiles pruned, COUNT exact 84115. After the mapping cache: cold first query 268-556 ms, next 50 average 11-14 ms (21x-40x), COUNT exact.
- Negative results / dead ends: `README.md` - pushdown was *slower* than a plain in-RAM scan on a warm 2-core WSL run: 0.12x in the audit, 0.21x-0.37x later (an earlier run had 6.5x-8.3x; they do not reproduce together). Cause profiled: `mmap` page faults (~50 us/page under WSL), not per-tile decode; `MAP_POPULATE` costs the same and `pread` is not faster. Against decompress-then-scan the fair baseline was 0.81x-4.5x. The `miracles/` store needs the Linux shared library and the 12 GiB corpus.
- Harvest idea: this is the storage layer for an index-over-compressed-data capstone - the pushdown stats API and the mmap cache are directly reusable; the measured lesson is that the win is I/O-bound only.

### xeno-gpu - Cuda, last push 2026-12-15
- Purpose: GPU-side XENO kernels - WebGPU compute shaders plus CUDA prototypes extracted from the Codex v3.0 T4 notebook, with CPU mirrors.
- State: active (not archived).
- What exists: `web/xeno.wgsl` (v7 compute decoder, 3 kernels `decodeMain`/`excScatter`/`excMerge` with barrier between each), `web/xeno_top7_gemv.wgsl` (two-pass Top7 GEMV + exception CSR patch), `web/xeno_decode.js`, `web/xeno_3dgs_webgpu.html`, `usecases/xeno_gpu_cuda_simt.c` (32-lane warp reference simulated on CPU), `usecases/xeno_bucket_gpu.cu` (bucket-factored matmul, split 9-bit / `dp4a`), `cuda/05_bucket_dp4a_1.cu`, `cuda/07_top7_gemv_2.cu`, `cuda/09_qwen_inference_3.cu`, `cuda/11_holder_kv_4.cu`, `cuda/11_holder_kv_5.cu`, `cuda/README.md`.
- Reusable pieces: the WGSL decoder (`xeno.wgsl`) mirrors `xeno_v7_dec_blk` and is structured for a WebGPU port; `xeno_top7_gemv.wgsl` splits GEMV into a main pass plus an exception scatter; the CUDA files are the T4 kernel sources (no host harness).
- Measured claims (repo-published, `README.md`): CPU simulation of the 32-lane kernel: `memcmp=OK`, exp 3680 B + sm 8192 B (72.46%); WGSL logic mirrored in C: 2.21% exceptions, `max|dy| = 1.19e-07`; `xeno_decode.js` decodes the fixture bit-exact in Node (`T2 bit-exact: true | T1 cosine: 1.000000`).
- Negative results / dead ends: no GPU on the authoring machine; the CUDA kernels were never compiled or run here; no GPU timing/occupancy/drift numbers exist.
- Harvest idea: `xeno.wgsl` + `xeno_decode.js` are a ready WebGPU/JS decoder pair for a browser demo of the capstone; the CUDA sources are reviewable references, not a library.

### xenocc - C, last push 2026-12-15
- Purpose: XENO-CC - a build-time pass that packs static BF16 tensors and lowers the consumer loop to a fused decode+FMA GEMV.
- State: active (not archived).
- What exists: `core/xeno_core.h` (34,537 B), `xenocc/xenocc.py` (source-to-source driver), `xenocc/xeno_pack.c`, `xenocc/gen_tensor.c`, `xenocc/demo/{naive.c,hand.c,xeno.c,xeno.c.in,W_xeno.h,W_blob.c}`.
- Reusable pieces:
  - `core/xeno_core.h` - header-only codec toolbox: range coder (`XenoRangeEnc/Dec`), LZP, BWT forward/inverse, tANS-10, byte modes m1/m4, int32 mode m2, float mode m5, image mode m3, `xeno_compress_auto`/`xeno_decompress_auto`, and the v7 weight codec (`XenoV7Hdr`, `XenoV7Exc`, `xeno_v7_enc_blk`, `xeno_v7_dec_blk`, `xeno_v7_gemv_blk`, `XENO_V7_BLK 16384`).
  - `xenocc/xenocc.py` - template substitution pipeline: runs `xeno_pack.exe`, emits `.incbin` blob + a `_gemv` header calling `xeno_v7_gemv_blk`.
- Measured claims (repo-published): `README.md` - 48 MiB tensor (12288x2048): NAIVE_O3 50,387,820 B / 17.51 ms; HAND_AVX2_RAW 50,387,820 B / 3.49 ms; XENO-CC 37,865,248 B (75.14%) / 10.73 ms (1.63x vs gcc -O3, 0.33x of hand AVX2). Local re-run quoted: 33.884 ms naive, 3.937 ms hand, 12.844 ms XENO-CC.
- Negative results / dead ends: `README.md` - the speedup does not reproduce on 2 cores (0.31-0.33x of hand AVX2); the paper's 4.90x was an 8-core result. Only static tensors; AVX2+BMI2 decoder with no benchmarked portable fallback.
- Harvest idea: `xeno_core.h` is a self-contained compressed-weight codec that any capstone kernel can include; the `xenocc.py` pattern (pack at build time, `.incbin`, fused decode GEMV) is the deployment story for compressed weights.

### exact-prune - Python, last push 2026-12-15
- Purpose: shared exact branch-and-bound skeleton for three searches - spin-glass ground state, ML decoding, max-ratio - where a cut is made only when a bound proves it useless.
- State: active (not archived).
- What exists: `exactprune/core.py` (2,725 B), `exactprune/spinglass.py`, `exactprune/decoding.py`, `exactprune/selectivity.py`, `tests/test_exact.py` (5,506 B, 10 tests), `demo.py`, `docs/MEASURED.md`, `pyproject.toml`.
- Reusable pieces:
  - `exactprune/core.py` - `window(root, expand, complete, bound, key, threshold)` (enumerate all solutions with key <= threshold) and `optimize(...)` (best-first B&B, minimize/maximize, `count_ties`), both returning `Stats(generated, expanded, pruned)` with a one-line report. Generic and dependency-free.
  - `exactprune/decoding.py` - A* on a column trellis plus full-trellis DP oracle; `selectivity.py` - Dinkelbach with box bounds, exact rational and float64 paths; `spinglass.py` - exact ground state, degeneracy, low-energy spectrum.
- Measured claims (repo-published, `docs/MEASURED.md`, 2026-12-15, i7-7660U): `pytest` 10 passed. Demo: n=32 spin glass Emin=-37.5, degeneracy 5, 28 states within 1.0; ground state 6905 expanded / 6896 pruned vs a full tree of 8.59e9; window 10493 expanded; 14.02 s; n=18 checked against all 2^18 states. ML decoding [128,112]: min weight 2; A* 740 nodes / 80.0 ms vs full trellis 8.39e6 states / 4882.6 ms. [64,54]: A* 20,432 nodes / 2199.5 ms vs trellis 6.55e4 states / 6.0 ms. Selectivity: exact lambda*=3/2 with 104/128 blocks open; float64 N=2^20 D=64: 0 ulp vs full scan, 31.7% blocks open, 4 rounds, 16.89 s vs 4.27 s for 4 full scans.
- Negative results / dead ends: `docs/MEASURED.md` + `README.md` - [64,54] decoding: A* loses to DP when the syndrome space is small; float64 selectivity saves blocks but not wall time at BLAS speed (16.89 s vs 4.27 s); timings vary 2-4x, counts do not.
- Harvest idea: `core.py` is a drop-in exact-search driver for any capstone pruner that can supply `expand/complete/bound/key`; the three domain modules are worked examples with brute-force cross-checks.

### pomerado - TypeScript, last push 2026-11-23
- Purpose: Pomerado - turn websites into deterministic MCP integrations ("mint" in a real Chromium browser, then replay).
- State: active (not archived; 26 days).
- What exists: 704 blobs. `README.md` (14 KB), `AGENTS.md`, `docs/{how-it-works.md (233 KB), getting-started.md, agent-setup.md, RELEASING.md}`, `typescript/src/` (minter, Guardian, runtime, browser helpers, local MCP host), `typescript/authoring/` (prompt/example library incl. `SKILL.md` files for auth, forms, pagination, search, testing, publication), `typescript/tests/{unit,browser}/`, `tools/` (approval gate, browser shards, test-map, check-workflows, ci-scan), `third-party/{codex,playwright,placematch}/`, `package.json`, `pnpm-lock.yaml`.
- Reusable pieces:
  - `typescript/authoring/*/SKILL.md` + `examples/` - a large, battle-tested prompt library for browser automation tasks.
  - `typescript/src/destinations/accessible-name.ts` - accessible-name computation (adapted from Playwright, Apache-2.0).
  - `typescript/src/browser/` - action waits, dialogs, form controls, picker address/rank, visible text.
  - `tools/check-workflows.ts`, `tools/ci-scan.sh`, `tools/approval-gate.ts` - CI hygiene patterns.
  - `typescript/src/guardian/` - review/policy layer around model-driven edits.
- Measured claims: none read; the README is descriptive (no numeric benchmark table).
- Negative results / dead ends: none read.
- Harvest idea: this is the browser-automation and review-policy engine; a capstone that needs an MCP server or a "agent operates a website" component can lift the authoring skills + runtime patterns. It is also the largest, most production-grade codebase in the survey.

### TensorFold - Python, last push 2026-10-04
- Purpose: serve a local LLM on Apple Silicon (MLX) or NVIDIA (CUDA) behind an OpenAI-compatible endpoint, with exact speculative decoding and model-family kernels. README install/dev commands point at `github.com/ashhart/TensorFold`, so this bahira copy looks like a mirror/fork.
- State: stale (not archived; 76 days).
- What exists: `src/tensorfold/{cli.py, hub.py, server/{app.py,http.py}, engine/, kernels/, families/, drafters/, cuda/}`, `docs/recipes/` (family recipes incl. `spear-cpu.md`, `spear-cuda.md`, `qwen3.8-flash-next.md`, `glm-5.3-flash.md`), `tests/{unit,cuda,cpu}/`, `RUNBOOK.md`, `pyproject.toml`.
- Reusable pieces:
  - `src/tensorfold/kernels/spear/v1/{kernels.c,kernels.h,bench.py,champions.py,native.py,torch_ops.py}` - AVX-512/VNNI CPU kernels for GELU/SiLU/sigmoid (exact/alg/fast slots), fused SwiGLU, fp32 GEMV/GEMM, int8 quantize+pack+GEMV with activation fusion.
  - `src/tensorfold/engine/{exact_sampling.py,topk.py,prefix_snapshots.py,shared_prefix.py,alternating_kv.py}` - exact sampling, top-k, prefix caching.
  - `src/tensorfold/drafters/dflash_drafter.py` + `draft_ngram.py` - speculative drafting.
  - `tests/test_exact_sampling.py`, `tests/test_topk.py`, `tests/cuda/` - CUDA test harness examples.
- Measured claims (repo-published, `docs/recipes/spear-cpu.md`; Xeon 2-core, AVX-512): GELU 15.64 -> 0.70 ns/elem (alg, 22.3x) and 0.61 (fast, 25.7x); SiLU 4.03 -> 0.65 (6.2x); sigmoid 3.94 -> 0.68 (5.8x); VNNI int8 GEMV 75 ns vs OpenBLAS 171 ns (2.29x, cos 0.99994); MLP 768->3072->768 425 -> 181 ns (2.35x); GPT-2 768x4 decode 67.1 -> 83.0 tok/s (1.24x) -> 96.8 with n-gram drafts (1.44x).
- Negative results / dead ends: `docs/recipes/spear-cpu.md` - hand-rolled fp32 AVX-512 GEMV is 0.71x of OpenBLAS; 128-wide nets are Python-bound so activation swaps do not move tok/s; `alg`/`fast` are not bit-identical; n-gram drafts still run one verify GEMV per proposed token. Also several family kernels need M5-generation Metal or NVIDIA CUDA and are skipped elsewhere.
- Harvest idea: the SPEAR CPU kernel package is the most portable acceleration code in the account - directly usable for any CPU-side bound/GEMV/activation work in a capstone; the CUDA test harness is a template for GPU CI.

### bitcompute - Python, last push 2026-12-15
- Purpose: BitTorrent-style P2P compute network - coordinator publishes a content-addressed job, workers execute bounded units, results are verified and credited.
- State: active (not archived).
- What exists: `src/bitcompute/{manifest.py, torrent.py, node.py, cli.py, security.py, settlement.py, executor.py, sandbox.py, sandbox_runner.py, verify.py, quorum.py, incentive.py, capability.py, executors/{train_numpy.py,infer_llama.py}}`, `tests/` (18 test modules incl. e2e localhost, resume, security, settlement, torrent), `client.py` (Tk UI), `docs/AUDIT_2026-12-15.md`, `network.json`, `job/` and `job_inf/` sample snapshots.
- Reusable pieces:
  - `src/bitcompute/manifest.py` - canonical JSON + SHA-256 `job_id`, `WorkUnit`/`JobManifest` schema limits.
  - `src/bitcompute/quorum.py` - quorum checks, median with distances (added to fix audit B1-B5).
  - `src/bitcompute/sandbox.py` - fail-closed bubblewrap launcher (namespaces, 30 s CPU, 1 GiB address space, 64 MiB per file).
  - `src/bitcompute/settlement.py` - idempotent SQLite receipts (`UNIQUE(job_id, worker_id)`) + `PaymentProvider` adapter.
  - `src/bitcompute/security.py` - Ed25519 envelopes + AES-256-GCM with AAD.
- Measured claims (repo-published, `docs/AUDIT_2026-12-15.md`, commit 8e5312a): audit verdicts B1 majority vote not Byzantine-safe for 3+ replicas, B2 median vote never checked, B3 redundancy counts ports not distinct identities, B4 `temperature > 0` breaks replica agreement, B5 n=2 has no fault tolerance, B6 stale site-packages install shadows the repo (environment). Status line says B1-B5 are now enforced by `quorum.py` with tests.
- Negative results / dead ends: the audit itself is the negative-results ledger; README also states the protocol does not hide traffic metadata and does not protect against a malicious authorized worker/coordinator; `redundancy=2` is rejected at seed time; sampled inference cannot be voted.
- Harvest idea: if a capstone distributes work across machines (index build, benchmark sweep), the manifest + signed envelopes + quorum + settlement code is a complete, audited skeleton; the sandbox is the safety layer for untrusted executor code.

### qwenGPU - Python, last push 2026-11-01
- Purpose: `qgpu` - an experimental model: Qwen3.5-2B with a SIMT GPU compiled into its weights as 45 unlearned transformer layers, running real CUDA compiled to PTX, with the model writing every launch step. README quickstart clones `github.com/vixhal-baraiya/qwenGPU`, so this bahira copy looks like a mirror/fork.
- State: stale (not archived; 48 days).
- What exists: `qgpu/{ptx.py, lower.py, sim.py, driver.py, circuit/{kernel.py,blocks.py,burst.py,gadgets.py,writeonly.py}, merge.py, overlay.py, runtime.py, cuda.py, calc.py, bridge.py, tui.py, monitor.py}`, `kernels/` (28 `.cu` + `.ptx` pairs plus `nvcc/` reference PTX, `qcuda.h`, `build.sh`), `docs/qgpu-cuda.md`, `tests/` (11 modules incl. `test_ptx_circuit.py` 24 KB), `scripts/{eval_chat.py,merged_check.py}`, `justfile`.
- Reusable pieces:
  - `qgpu/ptx.py` - a compact PTX parser (`Param`, `Shared`, `Operand`, `Instr`, `Kernel`, `parse`, `load`).
  - `qgpu/lower.py` - PTX-to-machine-block lowerer with basic blocks, liveness, register allocation, uniform-register analysis, predicates, gathers, launch config (68 KB; the largest compiler file).
  - `qgpu/sim.py` - reference SIMT interpreter; `qgpu/circuit/kernel.py` - the GPU as transformer layers.
  - `kernels/nvcc/*.ptx` - a ready PTX corpus for parser tests.
- Measured claims (repo-published, `README.md`): merged model next-token KL ~7e-4 vs original; normal mode answered 20/24 sampled chat questions with GPU-computed numbers; advanced mode wrote a correct kernel 4/5 (dot, matrix product, squared length, vector addition); launch interpreter matched a real NVIDIA T4 on 49/49 test kernels; 10-15 tok/s on MPS.
- Negative results / dead ends: `README.md` - advanced mode is unreliable for a 2B model; the host must supply clang with an NVPTX backend.
- Harvest idea: `ptx.py` + `lower.py` are the only PTX parsing/lowering toolchain in the account - reuse them if a capstone needs to inspect or simulate PTX; the `kernels/` corpus is a ready test set.

---

## Top harvestable (ranked)

1. **xpv4-quantum-d128 - `include/xp_index.h` + `src/xp_index.c` (+ `tools/oracle.py`, `tests/test_project.py`).** The only clean, reusable, certified XPv4 index API in the account, with an independent oracle and adversarial tests; everything else in the family is a single-file demo.
2. **xpv4-d128 - `xp_d128_gqa.c` + `xp512_d128.c`.** The most complete XPv4 engine (INT8/INT4 tiers, AVX-512 dispatch, k-d/ellipsoid/band diagnostics) and the measured frontier that says which optimizations do *not* pay; reuse it as the calibration reference and the AVX-512 fast path.
3. **xeno-db - `suite/xenodb.c` + `suite/xenodb.h`.** A small, tested compressed columnar store with pushdown stats and a persistent mmap cache; the storage/data plane for an index that queries compressed data, with its speed limits honestly measured.
4. **TensorFold - `src/tensorfold/kernels/spear/v1/` (`kernels.c`, `kernels.h`, `bench.py`, `champions.py`).** Portable AVX-512/VNNI CPU kernels with published operating points and measured speed/MSE tradeoffs - the best CPU acceleration source in the survey.
5. **exact-prune - `exactprune/core.py` (+ `docs/MEASURED.md`).** A tiny generic exact branch-and-bound driver with node accounting, demonstrated on three domains with brute-force cross-checks; the methodology skeleton any capstone pruner can adopt.

Runner-up notes: `bitcompute` for a distributed/verifiable execution layer, `qwenGPU/qgpu/ptx.py` + `lower.py` if PTX tooling is needed, and `xenocc/core/xeno_core.h` for a header-only compressed-weight codec.

---

## Socratic review (by the orchestrator)

- **Q: What exactly did you verify?** A: READMEs, docs and key sources of the 23
  in-scope repos; nothing run; every number repo-published.
- **Q: What would falsify this?** A: a top-5 anchor path missing, or a number
  contradicting its source.
- **Q: Which number comes from a run and which from text?** A: none from a run -
  all attributed text claims.
- **Q: What did you not check?** A: large docs read selectively (pomerado 233 KB,
  xeno-quantum top20.c, xenocc xeno_core.h, xpv4-quantum ANALYSIS_FR headings only).
- **Resolution:** ACCEPTED. The orchestrator checked 12 anchor paths of the top-5
  via the GitHub API - all exist (xpv4-quantum-d128 xp_index.h/.c + oracle.py +
  test_project.py, xpv4-d128 xp_d128_gqa.c/xp512_d128.c, xeno-db xenodb.c/.h,
  TensorFold spear/v1 kernels.c + champions.py, exact-prune core.py + MEASURED.md).
