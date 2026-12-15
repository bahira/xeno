/*
 * core/xeno_xpv4_dll.c — Native C ABI DLL/SO wrapper for core/xeno_xpv4.h
 *
 * Compile on Windows (MinGW-w64 GCC):
 *   gcc -O3 -march=native -ffp-contract=off -fopenmp -Wall -Wextra -Werror -std=c99 -shared -Icore core/xeno_xpv4_dll.c -o core/xeno_xpv4.dll -lm
 *
 * Compile on Linux:
 *   gcc -O3 -march=native -ffp-contract=off -fopenmp -Wall -Wextra -Werror -std=c99 -shared -fPIC -Icore core/xeno_xpv4_dll.c -o core/libxeno_xpv4.so -lm
 */

#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include <stdint.h>
#include <stdlib.h>

#include "xeno_xpv4.h"
#include "xeno_xpv4_mmap.h"

#if defined(_WIN32)
#define XPV4_API __declspec(dllexport)
#elif defined(__GNUC__) || defined(__clang__)
#define XPV4_API __attribute__((visibility("default")))
#else
#define XPV4_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

XPV4_API XenoXPv4Index *xpv4_create(
    const float *keys,
    uint32_t n,
    uint32_t d)
{
    if (!keys || n == 0u || d == 0u || d > XENO_XPV4_MAX_D) {
        return NULL;
    }
    XenoXPv4Index *idx = (XenoXPv4Index *)calloc(1u, sizeof(XenoXPv4Index));
    if (!idx) {
        return NULL;
    }
    if (xeno_xpv4_build(idx, keys, n, d) != 0) {
        free(idx);
        return NULL;
    }
    return idx;
}

XPV4_API void xpv4_free(XenoXPv4Index *idx)
{
    if (!idx) {
        return;
    }
    xeno_xpv4_free(idx);
    free(idx);
}

typedef enum {
    XPV4_KIND_TOPK = 0,
    XPV4_KIND_TOPK_I8 = 1,
    XPV4_KIND_MASKED_TOPK = 2
} Xpv4TopkKind;

static int xpv4_dispatch_topk(
    Xpv4TopkKind kind,
    const XenoXPv4Index *idx,
    const float *query,
    const uint64_t *active_mask,
    int k,
    int gamma,
    float score_scale,
    uint32_t *out_indices,
    float *out_scores,
    XenoXPv4Stats *stats)
{
    if (!idx || !query || !out_indices || !out_scores || k <= 0) {
        return -1;
    }
    if (kind == XPV4_KIND_MASKED_TOPK && !active_mask) {
        return -1;
    }
    if ((uint32_t)k > idx->n) {
        k = (int)idx->n;
    }

    XenoXPv4Hit stack_hits[256];
    XenoXPv4Hit *hits = stack_hits;
    int heap_alloc = 0;
    if (k > 256) {
        hits = (XenoXPv4Hit *)malloc((size_t)k * sizeof(XenoXPv4Hit));
        if (!hits) {
            return -2;
        }
        heap_alloc = 1;
    }

    int got = -1;
    if (kind == XPV4_KIND_TOPK) {
        got = xeno_xpv4_topk(idx, query, k, gamma, score_scale, hits, stats);
    } else if (kind == XPV4_KIND_TOPK_I8) {
        got = xeno_xpv4_topk_i8(idx, query, k, gamma, score_scale, hits, stats);
    } else {
        got = xeno_xpv4_masked_topk(idx, query, active_mask, k, gamma, score_scale, hits, stats);
    }

    if (got > 0) {
        for (int i = 0; i < got; i++) {
            out_indices[i] = hits[i].idx;
            out_scores[i]  = hits[i].score;
        }
    }

    if (heap_alloc) {
        free(hits);
    }
    return got;
}

XPV4_API int xpv4_build_i8(XenoXPv4Index *idx)
{
    return xeno_xpv4_build_i8(idx);
}

XPV4_API int xpv4_has_i8(const XenoXPv4Index *idx)
{
    return (idx && idx->use_i8) ? 1 : 0;
}

XPV4_API int xpv4_topk(
    const XenoXPv4Index *idx,
    const float *query,
    int k,
    int gamma,
    float score_scale,
    uint32_t *out_indices,
    float *out_scores,
    XenoXPv4Stats *stats)
{
    return xpv4_dispatch_topk(
        XPV4_KIND_TOPK, idx, query, NULL, k, gamma, score_scale, out_indices, out_scores, stats);
}

XPV4_API int xpv4_topk_i8(
    const XenoXPv4Index *idx,
    const float *query,
    int k,
    int gamma,
    float score_scale,
    uint32_t *out_indices,
    float *out_scores,
    XenoXPv4Stats *stats)
{
    return xpv4_dispatch_topk(
        XPV4_KIND_TOPK_I8, idx, query, NULL, k, gamma, score_scale, out_indices, out_scores, stats);
}

XPV4_API int xpv4_softmax_o2(
    const XenoXPv4Index *idx,
    const float *query,
    const float *values,
    uint32_t dv,
    double beta,
    double delta_cut,
    int gamma,
    float score_scale,
    float *ev_out,
    XenoXPv4SoftmaxResult *res,
    XenoXPv4Stats *stats)
{
    return xeno_xpv4_softmax_o2(
        idx, query, values, dv, beta, delta_cut, gamma, score_scale, ev_out, res, stats);
}

XPV4_API int xpv4_dinkelbach(
    const XenoXPv4Index *idx,
    const float *q_a,
    const float *q_b,
    double c_offset,
    int max_iters,
    XenoXPv4DinkelbachResult *res,
    XenoXPv4Stats *stats)
{
    return xeno_xpv4_dinkelbach(
        idx, q_a, q_b, c_offset, max_iters, res, stats);
}

XPV4_API int xpv4_masked_topk(
    const XenoXPv4Index *idx,
    const float *query,
    const uint64_t *active_mask,
    int k,
    int gamma,
    float score_scale,
    uint32_t *out_indices,
    float *out_scores,
    XenoXPv4Stats *stats)
{
    return xpv4_dispatch_topk(
        XPV4_KIND_MASKED_TOPK, idx, query, active_mask, k, gamma, score_scale, out_indices, out_scores, stats);
}

XPV4_API int xpv4_mmap_save(const XenoXPv4Index *idx, const char *path)
{
    return xeno_xpv4_mmap_save(idx, path);
}

XPV4_API XenoXPv4Mmap *xpv4_mmap_open(const char *path)
{
    if (!path) {
        return NULL;
    }
    XenoXPv4Mmap *mm = (XenoXPv4Mmap *)calloc(1u, sizeof(XenoXPv4Mmap));
    if (!mm) {
        return NULL;
    }
    if (xeno_xpv4_mmap_open(mm, path) != 0) {
        free(mm);
        return NULL;
    }
    return mm;
}

XPV4_API void xpv4_mmap_close(XenoXPv4Mmap *mm)
{
    if (!mm) {
        return;
    }
    xeno_xpv4_mmap_close(mm);
    free(mm);
}

XPV4_API const XenoXPv4Index *xpv4_mmap_view(const XenoXPv4Mmap *mm)
{
    if (!mm || !mm->mapped_base || !mm->ram_page_slab) {
        return NULL;
    }
    return &mm->view;
}

XPV4_API int xpv4_mmap_info(
    const XenoXPv4Mmap *mm,
    uint32_t *out_n,
    uint32_t *out_d,
    uint64_t *out_file_size,
    uint64_t *out_ram_header_bytes,
    int *out_has_i8)
{
    if (!mm || !mm->mapped_base || !mm->ram_page_slab) {
        return -1;
    }
    if (out_n) *out_n = mm->view.n;
    if (out_d) *out_d = mm->view.d;
    if (out_file_size) *out_file_size = mm->file_size;
    if (out_ram_header_bytes) *out_ram_header_bytes = (uint64_t)mm->ram_header_bytes;
    if (out_has_i8) *out_has_i8 = mm->view.use_i8 ? 1 : 0;
    return 0;
}

XPV4_API int xpv4_mmap_build_i8(XenoXPv4Mmap *mm)
{
    return xeno_xpv4_mmap_build_i8(mm);
}

#ifdef __cplusplus
}
#endif
