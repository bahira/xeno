/*
 * core/xeno_zipkv_dll.c — Shared-library ABI wrapper for core/xeno_zipkv.h
 *
 * SPDX-License-Identifier: MIT
 */

#include "xeno_zipkv.h"

#ifdef _WIN32
#define XENO_ZKV_API __declspec(dllexport)
#else
#define XENO_ZKV_API __attribute__((visibility("default")))
#endif

XENO_ZKV_API void xeno_zipkv_splitzip_bf16_calibrate_api(
    const uint16_t *samples,
    size_t n,
    XenoSplitZipBf16Codebook *cb
) {
    xeno_splitzip_bf16_calibrate(samples, n, cb);
}

XENO_ZKV_API int xeno_zipkv_splitzip_bf16_encode_api(
    const uint16_t *in,
    size_t n,
    const XenoSplitZipBf16Codebook *cb,
    uint8_t *codes_out,
    uint8_t *sm_out,
    uint32_t *esc_pos_out,
    uint8_t *esc_exp_out,
    size_t esc_cap,
    size_t *esc_count_out
) {
    return xeno_splitzip_bf16_encode(
        in, n, cb, codes_out, sm_out, esc_pos_out, esc_exp_out, esc_cap, esc_count_out
    );
}

XENO_ZKV_API int xeno_zipkv_splitzip_bf16_decode_api(
    const uint8_t *codes,
    const uint8_t *sm,
    const uint32_t *esc_pos,
    const uint8_t *esc_exp,
    size_t esc_count,
    const XenoSplitZipBf16Codebook *cb,
    size_t n,
    uint16_t *out
) {
    return xeno_splitzip_bf16_decode(codes, sm, esc_pos, esc_exp, esc_count, cb, n, out);
}

XENO_ZKV_API void xeno_zipkv_splitzip_fp8_calibrate_api(
    const uint8_t *samples,
    size_t n,
    uint32_t fmt,
    XenoSplitZipFp8Codebook *cb
) {
    xeno_splitzip_fp8_calibrate(samples, n, fmt, cb);
}

XENO_ZKV_API int xeno_zipkv_splitzip_fp8_encode_api(
    const uint8_t *in,
    size_t n,
    const XenoSplitZipFp8Codebook *cb,
    uint8_t *dense_out,
    uint32_t *esc_pos_out,
    uint8_t *esc_raw_out,
    size_t esc_cap,
    size_t *esc_count_out
) {
    return xeno_splitzip_fp8_encode(
        in, n, cb, dense_out, esc_pos_out, esc_raw_out, esc_cap, esc_count_out
    );
}

XENO_ZKV_API int xeno_zipkv_splitzip_fp8_decode_api(
    const uint8_t *dense,
    const uint32_t *esc_pos,
    const uint8_t *esc_raw,
    size_t esc_count,
    const XenoSplitZipFp8Codebook *cb,
    size_t n,
    uint8_t *out
) {
    return xeno_splitzip_fp8_decode(dense, esc_pos, esc_raw, esc_count, cb, n, out);
}

XENO_ZKV_API void xeno_zipkv_adacode_select_plan_api(
    const uint16_t *in,
    size_t n,
    XenoAdaCodePlan *plan_out
) {
    xeno_adacode_bf16_select_plan(in, n, plan_out);
}

XENO_ZKV_API int xeno_zipkv_adacode_encode_api(
    const uint16_t *in,
    size_t n,
    const XenoAdaCodePlan *plan,
    uint8_t *codes_out,
    uint8_t *sm_out,
    uint32_t *esc_pos_out,
    uint8_t *esc_exp_out,
    size_t esc_cap,
    size_t *esc_count_out
) {
    return xeno_adacode_bf16_encode(
        in, n, plan, codes_out, sm_out, esc_pos_out, esc_exp_out, esc_cap, esc_count_out
    );
}

XENO_ZKV_API int xeno_zipkv_adacode_decode_api(
    const uint8_t *codes,
    const uint8_t *sm,
    const uint32_t *esc_pos,
    const uint8_t *esc_exp,
    size_t esc_count,
    const XenoAdaCodePlan *plan,
    size_t n,
    uint16_t *out
) {
    return xeno_adacode_bf16_decode(codes, sm, esc_pos, esc_exp, esc_count, plan, n, out);
}

XENO_ZKV_API int xeno_zipkv_attend_nibble12_f32_api(
    const float *q,
    const XenoZipKvPageView *pages,
    uint32_t n_pages,
    uint32_t head_dim,
    const XenoSplitZipBf16Codebook *k_cb,
    const XenoSplitZipBf16Codebook *v_cb,
    float scale,
    float *out
) {
    return xeno_zipkv_attend_nibble12_f32(q, pages, n_pages, head_dim, k_cb, v_cb, scale, out);
}

XENO_ZKV_API XenoZipSlabPool *xeno_zipslab_create_api(
    uint32_t n_layers,
    uint32_t raw_page_bytes,
    uint32_t compact_slot_bytes,
    uint32_t priv_compact_per_layer,
    uint32_t priv_full_per_layer,
    uint32_t shared_compact_slabs,
    uint32_t shared_full_slabs,
    uint32_t slab_bytes
) {
    XenoZipSlabPool *pool = (XenoZipSlabPool *)calloc(1u, sizeof(XenoZipSlabPool));
    if (!pool) return NULL;
    if (xeno_zipslab_init(
            pool, n_layers, raw_page_bytes, compact_slot_bytes,
            priv_compact_per_layer, priv_full_per_layer,
            shared_compact_slabs, shared_full_slabs, slab_bytes
        ) != 0) {
        free(pool);
        return NULL;
    }
    return pool;
}

XENO_ZKV_API void xeno_zipslab_destroy_api(XenoZipSlabPool *pool) {
    if (!pool) return;
    xeno_zipslab_free(pool);
    free(pool);
}

XENO_ZKV_API int xeno_zipslab_alloc_page_api(
    XenoZipSlabPool *pool,
    uint32_t layer,
    uint32_t compressed_bytes,
    XenoZipSlabHandle *out
) {
    return xeno_zipslab_alloc_page(pool, layer, compressed_bytes, out);
}

XENO_ZKV_API int xeno_zipslab_free_page_api(
    XenoZipSlabPool *pool,
    XenoZipSlabHandle *handle
) {
    return xeno_zipslab_free_page(pool, handle);
}

XENO_ZKV_API void xeno_zipslab_stats_api(
    const XenoZipSlabPool *pool,
    XenoZipSlabStats *st
) {
    xeno_zipslab_stats(pool, st);
}

XENO_ZKV_API int xeno_zipkv_build_page_box_bf16_api(
    const uint16_t *k_bf16,
    const uint16_t *v_bf16,
    uint32_t n_tokens,
    uint32_t head_dim,
    int8_t *k_min_out,
    int8_t *k_max_out,
    XenoZipKvPageBox *box_out
) {
    return xeno_zipkv_build_page_box_bf16(
        k_bf16, v_bf16, n_tokens, head_dim, k_min_out, k_max_out, box_out
    );
}

XENO_ZKV_API double xeno_zipkv_page_box_ub_f64_api(
    const float *q,
    const XenoZipKvPageBox *box,
    uint32_t head_dim
) {
    return xeno_zipkv_page_box_ub_f64(q, box, head_dim);
}

XENO_ZKV_API int xeno_zipkv_attend_bnb_nibble12_f32_api(
    const float *q,
    const XenoZipKvPageView *pages,
    const XenoZipKvPageBox *boxes,
    uint32_t n_pages,
    uint32_t head_dim,
    const XenoSplitZipBf16Codebook *k_cb,
    const XenoSplitZipBf16Codebook *v_cb,
    float scale,
    float eps_cert,
    float *out,
    XenoZipKvBnbStats *stats_out
) {
    return xeno_zipkv_attend_bnb_nibble12_f32(
        q, pages, boxes, n_pages, head_dim, k_cb, v_cb, scale, eps_cert, out, stats_out
    );
}

XENO_ZKV_API int xeno_fragpack_bf16_encode_api(
    const uint16_t *in,
    uint32_t n_tokens,
    uint32_t head_dim,
    const XenoSplitZipBf16Codebook *cb,
    uint8_t *codes_out,
    uint8_t *sm_out,
    uint32_t *esc_pos_out,
    uint8_t *esc_exp_out,
    size_t esc_cap,
    size_t *esc_count_out
) {
    return xeno_fragpack_bf16_encode(
        in, n_tokens, head_dim, cb, codes_out, sm_out, esc_pos_out, esc_exp_out, esc_cap, esc_count_out
    );
}

XENO_ZKV_API int xeno_fragpack_bf16_decode_api(
    const uint8_t *codes,
    const uint8_t *sm,
    const uint32_t *esc_pos,
    const uint8_t *esc_exp,
    size_t esc_count,
    const XenoSplitZipBf16Codebook *cb,
    uint32_t n_tokens,
    uint32_t head_dim,
    uint16_t *out
) {
    return xeno_fragpack_bf16_decode(
        codes, sm, esc_pos, esc_exp, esc_count, cb, n_tokens, head_dim, out
    );
}

XENO_ZKV_API int xeno_fragpack_attend_f32_api(
    const float *q,
    const uint8_t *k_codes,
    const uint8_t *k_sm,
    const uint32_t *k_esc_pos,
    const uint8_t *k_esc_exp,
    size_t k_esc_count,
    const XenoSplitZipBf16Codebook *k_cb,
    const uint8_t *v_codes,
    const uint8_t *v_sm,
    const uint32_t *v_esc_pos,
    const uint8_t *v_esc_exp,
    size_t v_esc_count,
    const XenoSplitZipBf16Codebook *v_cb,
    uint32_t n_tokens,
    uint32_t head_dim,
    float scale,
    float *out
) {
    return xeno_fragpack_attend_f32(
        q, k_codes, k_sm, k_esc_pos, k_esc_exp, k_esc_count, k_cb,
        v_codes, v_sm, v_esc_pos, v_esc_exp, v_esc_count, v_cb,
        n_tokens, head_dim, scale, out
    );
}
