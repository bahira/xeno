# M10 - ggml-cuda exact XPv4 LM-head pruning (issue #61, part b)

Written 2026-12-16. This is the missing `ggml-cuda` half of
`[Top10 #5] llama.cpp GPU exact KV/LM-head pruning patch & BF16 .xnt streaming`.

## What the patch does

`integrations/llama.cpp/xeno_xpv4_cuda.{cu,cuh}` + `xeno_xpv4_cuda.patch`
(against llama.cpp `756aea7`, the same commit as the BF16 CPU hook):

- Hooks `ggml_cuda_mul_mat` right before the MMVF dispatch, opt-in with
  `XENO_CUDA_XPV4=1` (`XENO_CUDA_DELTA`, default 28 nats).
- Only for F16/BF16 weights, F32 activations, single-token decode and
  `V >= 32768` rows: that is the LM-head, not the attention KQV.
- Once per weight tensor it computes per-64-row-chunk dual bounds
  (`lo`/`hi` per column) and caches them by device pointer.
- Per token it computes `UB(c) = sum_j max(q_j*lo, q_j*hi) >= max_row(q.w)`
  on the GPU, sorts the chunks by decreasing UB on the host, then evaluates
  chunks with the existing, unmodified `ggml_cuda_mul_mat_vec_f` kernel on
  views - no math is duplicated. A chunk is skipped once `UB <= m - delta`
  (`m` = best logit so far), so no logit within `delta` of the maximum can be
  lost. Skipped chunks hold `-inf`, which the sampler cannot select
  (relative probability `< exp(-delta)`).
- The guarantee is the XENO thermal-window contract (bounded error), not
  bit-identical logits: logits below `max - delta` are replaced by `-inf`.

## Verified

- `git apply --check` passes on a clean llama.cpp `756aea7` tree.
- The hook point and the reused kernel signature were read from the actual
  source (`ggml-cuda.cu`, `mmvf.cu`, `mmvf.cuh`, `common.cuh`, `convert.cuh`).
- No new `.cu` needs a CMake entry: `ggml-cuda/CMakeLists.txt` globs `*.cu`.

## NOT verified (residual risk)

- **Never compiled**: this machine has no `nvcc`, no CUDA toolkit, no GPU.
  The CUDA code has not been through a compiler.
- **Never run**: no GPU here. Correctness of the pruning is argued by
  construction, not measured.
- Performance is unknown; the host round-trips (one `ub` copy plus a few
  chunk-batch synchronisations per token) may well make it slower than the
  dense MMVF for small `delta` gains. The T4 bench measures this.
- The bounds cache is keyed by `src0->data` and never freed (process
  lifetime, like other ggml-cuda caches). Reallocating a weight at the same
  address with another shape would be a bug.
- `-inf` logits change perplexity measurements slightly (tokens below the
  cutoff are excluded), by design of the thermal window.

## How to validate (T4)

`papers/notebooks/XENO_T4_61_LLAMACPP_XNT.ipynb`:

1. cell 1 builds llama.cpp CUDA `sm_75` with both XENO patches;
2. cell 3 benches `stock_gpu` vs `xpv4_gpu` (`XENO_CUDA_XPV4=1`);
3. cell 3b generates 24 greedy tokens with and without the patch and compares
   the stdout byte for byte - the exactness check that matters.

Until that run exists, this patch is "written and applies", not "works".
