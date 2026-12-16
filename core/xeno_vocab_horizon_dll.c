/*
 * core/xeno_vocab_horizon_dll.c — Native C ABI DLL/SO wrapper for core/xeno_vocab_horizon.h
 *
 * Compile on Windows (MinGW-w64 GCC, without OpenMP):
 *   gcc -O3 -mavx2 -mfma -ffp-contract=off -Wall -Wextra -Werror -std=c99 -shared -Icore core/xeno_vocab_horizon_dll.c -o xeno_vocab_horizon.dll -lm
 *
 * Compile on Windows (MinGW-w64 GCC, with OpenMP):
 *   gcc -O3 -mavx2 -mfma -ffp-contract=off -fopenmp -Wall -Wextra -Werror -std=c99 -shared -Icore core/xeno_vocab_horizon_dll.c -o xeno_vocab_horizon.dll -lm
 *
 * Compile on Linux:
 *   gcc -O3 -march=native -ffp-contract=off -fopenmp -Wall -Wextra -Werror -std=c99 -shared -fPIC -Icore core/xeno_vocab_horizon_dll.c -o libxeno_vocab_horizon.so -lm
 */

#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include <stdint.h>
#include <stdlib.h>

#if !defined(_OPENMP) && (defined(__GNUC__) || defined(__clang__))
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunknown-pragmas"
#endif

#include "xeno_vocab_horizon.h"

#if !defined(_OPENMP) && (defined(__GNUC__) || defined(__clang__))
#pragma GCC diagnostic pop
#endif

#if defined(_WIN32)
#define VH_API __declspec(dllexport)
#elif defined(__GNUC__) || defined(__clang__)
#define VH_API __attribute__((visibility("default")))
#else
#define VH_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

VH_API XenoVHIndex *xeno_vh_create(
    const float *W,
    const float *bias,
    uint32_t V,
    uint32_t D)
{
    if (!W || V == 0u || D == 0u) {
        return NULL;
    }
    XenoVHIndex *idx = (XenoVHIndex *)calloc(1u, sizeof(XenoVHIndex));
    if (!idx) {
        return NULL;
    }
    if (xeno_vh_build(idx, W, bias, V, D) != 0) {
        free(idx);
        return NULL;
    }
    return idx;
}

VH_API void xeno_vh_destroy(XenoVHIndex *idx)
{
    if (!idx) {
        return;
    }
    xeno_vh_free(idx);
    free(idx);
}

VH_API int xeno_vh_lib_dense_logits(
    const XenoVHIndex *idx,
    const float *x,
    float *logits)
{
    return xeno_vh_dense_logits(idx, x, logits);
}

VH_API int xeno_vh_lib_argmax(
    const XenoVHIndex *idx,
    const float *x,
    uint32_t *out_id,
    float *out_score,
    XenoVHStats *stats)
{
    return xeno_vh_argmax(idx, x, out_id, out_score, stats);
}

VH_API int xeno_vh_lib_topk(
    const XenoVHIndex *idx,
    const float *x,
    int k,
    uint32_t *out_ids,
    float *out_scores,
    XenoVHStats *stats)
{
    if (!idx || !x || !out_ids || !out_scores || k <= 0) {
        return -1;
    }
    uint32_t k_eff = ((uint32_t)k > idx->vocab) ? idx->vocab : (uint32_t)k;
    if (k_eff == 0u) {
        return -1;
    }

    XenoVHPair stack_pairs[256];
    XenoVHPair *pairs = stack_pairs;
    int heap_alloc = 0;
    if (k_eff > 256u) {
        pairs = (XenoVHPair *)malloc((size_t)k_eff * sizeof(XenoVHPair));
        if (!pairs) {
            return -2;
        }
        heap_alloc = 1;
    }

    int rc = xeno_vh_topk(idx, x, k_eff, pairs, stats);
    if (rc == 0) {
        for (uint32_t i = 0u; i < k_eff; i++) {
            out_ids[i]    = pairs[i].id;
            out_scores[i] = pairs[i].score;
        }
    }

    if (heap_alloc) {
        free(pairs);
    }
    return rc;
}

VH_API int xeno_vh_lib_sample_certified(
    const XenoVHIndex *idx,
    const float *x,
    float temperature,
    uint64_t seed,
    uint32_t *out_id,
    double *out_gscore,
    XenoVHStats *stats)
{
    return xeno_vh_sample_certified(idx, x, temperature, seed, out_id, out_gscore, stats);
}

VH_API int xeno_vh_lib_masked_argmax(
    const XenoVHIndex *idx,
    const float *x,
    const uint64_t *allowed_mask,
    uint32_t *out_id,
    float *out_score,
    XenoVHStats *stats)
{
    return xeno_vh_masked_argmax(idx, x, allowed_mask, out_id, out_score, stats);
}

VH_API int xeno_vh_lib_masked_topk(
    const XenoVHIndex *idx,
    const float *x,
    int k,
    const uint64_t *allowed_mask,
    uint32_t *out_ids,
    float *out_scores,
    uint32_t *out_count,
    XenoVHStats *stats)
{
    if (!idx || !x || !out_ids || !out_scores || k <= 0) {
        return -1;
    }
    uint32_t k_eff = ((uint32_t)k > idx->vocab) ? idx->vocab : (uint32_t)k;
    if (k_eff == 0u) {
        return -1;
    }

    XenoVHPair stack_pairs[256];
    XenoVHPair *pairs = stack_pairs;
    int heap_alloc = 0;
    if (k_eff > 256u) {
        pairs = (XenoVHPair *)malloc((size_t)k_eff * sizeof(XenoVHPair));
        if (!pairs) {
            return -2;
        }
        heap_alloc = 1;
    }

    uint32_t cnt = 0u;
    int rc = xeno_vh_masked_topk(idx, x, k_eff, allowed_mask, pairs, &cnt, stats);
    if (rc == 0) {
        for (uint32_t i = 0u; i < cnt; i++) {
            out_ids[i]    = pairs[i].id;
            out_scores[i] = pairs[i].score;
        }
        if (out_count) *out_count = cnt;
    }

    if (heap_alloc) {
        free(pairs);
    }
    return rc;
}

VH_API int xeno_vh_lib_verify_draft(
    const XenoVHIndex *idx,
    const float *x,
    uint32_t draft_id,
    int *out_accepted,
    float *out_draft_score,
    XenoVHStats *stats)
{
    return xeno_vh_verify_draft(idx, x, draft_id, out_accepted, out_draft_score, stats);
}

VH_API int xeno_vh_lib_sample_dense_oracle(
    const XenoVHIndex *idx,
    const float *x,
    float temperature,
    uint64_t seed,
    uint32_t *out_id,
    double *out_gscore)
{
    return xeno_vh_sample_dense_oracle(idx, x, temperature, seed, out_id, out_gscore);
}

#ifdef __cplusplus
}
#endif
