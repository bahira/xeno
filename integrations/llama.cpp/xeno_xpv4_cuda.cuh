#pragma once

#include "common.cuh"

// Exact XPv4 block pruning for the LM-head mul_mat on ggml-cuda.
// Returns true when it handled the whole of dst; false means "use the normal path".
bool xeno_xpv4_lmhead_try(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                         const ggml_tensor * src1, ggml_tensor * dst);
