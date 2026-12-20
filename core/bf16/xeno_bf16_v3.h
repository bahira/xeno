#ifndef XENO_BF16_V3_H
#define XENO_BF16_V3_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifdef _WIN32
#ifdef XENO_BUILDING_DLL
#define XENO_V3_EXPORT __declspec(dllexport)
#else
#define XENO_V3_EXPORT
#endif
#else
#define XENO_V3_EXPORT __attribute__((visibility("default")))
#endif

/* =========================================================================
 * 1. XENO-BF16 v3 Adaptive Lossless Codec (6 Modes, Bit-Exact memcmp == 0)
 * ========================================================================= */

XENO_V3_EXPORT size_t xeno_v3_pack_bf16(
    const uint16_t *w, size_t rows, size_t cols,
    uint8_t *dst, size_t *row_offsets, size_t *row_sizes
);

XENO_V3_EXPORT void xeno_v3_unpack_bf16(
    const uint8_t *src, const size_t *row_offsets,
    size_t rows, size_t cols, uint16_t *out
);

XENO_V3_EXPORT void xeno_v3_unpack_bf16_nt(
    const uint8_t *src, const size_t *row_offsets,
    size_t rows, size_t cols, uint16_t *out
);

/* =========================================================================
 * 2. L1-Tiled 6x16 Compressed BF16 GEMM (Forward + Backward)
 * ========================================================================= */

XENO_V3_EXPORT void xeno_v3_linear_fwd(
    const uint8_t *w_cmp, const size_t *row_offsets, const float *x,
    float *y, size_t batch, size_t out_features, size_t in_features
);

XENO_V3_EXPORT void xeno_v3_linear_fwd_rows(
    const uint8_t *w_cmp, const size_t *row_offsets, const float *x,
    float *y, size_t batch, size_t out_features, size_t in_features,
    size_t r_start, size_t r_end
);

XENO_V3_EXPORT void xeno_v3_linear_bwd_dx(
    const uint8_t *w_cmp, const size_t *row_offsets, const float *dy,
    float *dx, size_t batch, size_t out_features, size_t in_features,
    int use_cached_fp32
);

XENO_V3_EXPORT void xeno_v3_linear_bwd_dw(
    const float *dy, const float *x, float *dw,
    size_t batch, size_t in_features, size_t out_features
);

/* =========================================================================
 * 3. SuperSpear AVX2 Algebraic Kernels (Zero libm Transcendentals)
 * ========================================================================= */

XENO_V3_EXPORT void spear_swiglu_fwd(const float *g, const float *u, float *h, size_t n);

XENO_V3_EXPORT void spear_swiglu_bwd(
    const float *g, const float *u, const float *dh,
    float *dg, float *du, size_t n
);

XENO_V3_EXPORT void spear_rmsnorm_avx2(
    const float *x, const float *gamma, float *y,
    size_t rows, size_t dim, float eps
);

XENO_V3_EXPORT void spear_softmax_avx2(
    const float *x, float *y, size_t rows, size_t dim
);

/* =========================================================================
 * 4. Fused AVX2 AdamW + In-L1 BF16 Quant + XENO-BF16 v3 Repack (v4)
 * ========================================================================= */

XENO_V3_EXPORT size_t xeno_v3_adamw_repack_fused(
    float *w, float *m, float *v, const float *g,
    uint8_t *dst, size_t *row_offsets,
    size_t rows, size_t cols,
    float lr, float beta1, float beta2, float eps,
    float weight_decay, float bc1, float bc2
);

/* =========================================================================
 * 5. Runtime Multi-ISA CPUID Dispatch (v5) & Container CRC32
 * ========================================================================= */

typedef enum {
    XENO_ISA_SCALAR = 0,
    XENO_ISA_AVX2   = 1,
    XENO_ISA_AVX512 = 2,
    XENO_ISA_NEON   = 3
} xeno_isa_t;

XENO_V3_EXPORT xeno_isa_t  xeno_detect_isa(void);
XENO_V3_EXPORT const char *xeno_isa_name(xeno_isa_t isa);

XENO_V3_EXPORT void xeno_bf16_gemv_scalar(
    const uint16_t *w, const float *x, float *y, size_t rows, size_t cols
);
XENO_V3_EXPORT void xeno_bf16_gemv_avx2(
    const uint16_t *w, const float *x, float *y, size_t rows, size_t cols
);
XENO_V3_EXPORT void xeno_bf16_gemv_avx512(
    const uint16_t *w, const float *x, float *y, size_t rows, size_t cols
);
XENO_V3_EXPORT void xeno_bf16_gemv_dispatch(
    const uint16_t *w, const float *x, float *y, size_t rows, size_t cols
);

XENO_V3_EXPORT uint32_t xeno_v3_crc32(const uint8_t *data, size_t len);

/* =========================================================================
 * 6. v0.7 Frontier APIs: DeepSeek mHC Sinkhorn (#33) & LoopKV / SSA (#34)
 * ========================================================================= */

XENO_V3_EXPORT void spear_mhc_sinkhorn_4x4_avx2(
    const float *h_in, float *h_out, size_t n_mats, int iters
);

XENO_V3_EXPORT void xeno_v3_unpack_pages_bf16(
    const uint8_t *src, const size_t *page_offsets,
    const size_t *page_indices, size_t n_selected, size_t page_cols,
    uint16_t *out
);

XENO_V3_EXPORT size_t xeno_v3_pack_xor_delta_bf16(
    const uint16_t *curr, const uint16_t *prev,
    size_t rows, size_t cols,
    uint8_t *dst, size_t *row_offsets, size_t *row_sizes
);

XENO_V3_EXPORT void xeno_v3_unpack_xor_delta_bf16(
    const uint8_t *src, const size_t *row_offsets,
    const uint16_t *prev, size_t rows, size_t cols,
    uint16_t *curr_out
);

/* =========================================================================
 * 7. v0.9 Mathematical Jewels: Storage tANS-11, Pareto exp & LoopKV v2
 * ========================================================================= */

/* Wave 2A: Zero-Aware 11-Bit Zero-Gap 5-Lane GPR tANS BF16 Storage Tier (~66.3%) */
XENO_V3_EXPORT size_t xeno_v3_storage_bound(size_t n_elems);

XENO_V3_EXPORT size_t xeno_v3_pack_bf16_storage(
    const uint16_t *w, size_t n_elems, uint8_t *dst, size_t dst_cap
);

XENO_V3_EXPORT int xeno_v3_unpack_bf16_storage(
    const uint8_t *src, size_t src_len, uint16_t *out, size_t n_elems
);

/* Wave 2B: Dual-Slot Asymmetric-Pareto exp(x) & Cumulant-2 Partition (Joyau IV) */
XENO_V3_EXPORT void spear_exp_pareto_fast_f32(const float *x, float *y, size_t n);
XENO_V3_EXPORT void spear_exp_pareto_prec_f32(const float *x, float *y, size_t n);

XENO_V3_EXPORT void xeno_cumulant2_page_bounds(
    double mean_s, double var_s, double ub_s, size_t page_size,
    double *lb_z, double *ub_z, double *cum2_z
);

/* Wave 2C: LoopKV v2 (SPEAR 4.5S+A+R Eviction + Isometric L2 1-Spike Peel + N_eff/C_V) */
typedef struct {
    float  centroid_norm2;
    float  r_full;
    float  r_peeled;
    size_t spike_local_idx;
    size_t count;
} xeno_kv_page_meta_t;

typedef struct {
    double ln_z;
    double entropy_s;
    double n_eff;
    double c_v;
    double d_int;
    int    is_flat_attention;
} xeno_thermo_audit_t;

XENO_V3_EXPORT void xeno_loopkv_evict_scores_f32(
    const float *attn_sum, const float *attn_recent,
    size_t seq_len, size_t sink_tokens, size_t recent_window,
    float *scores_out
);

XENO_V3_EXPORT size_t xeno_loopkv_select_topk(
    const float *scores, size_t seq_len, size_t k, size_t *out_indices
);

XENO_V3_EXPORT void xeno_loopkv_build_l2_pages(
    const float *keys, size_t n_keys, size_t dim, size_t page_size,
    float *centroids_out, xeno_kv_page_meta_t *meta_out
);

XENO_V3_EXPORT size_t xeno_loopkv_prune_l2_pages(
    const float *query, const float *keys,
    size_t n_keys, size_t dim, size_t page_size,
    const float *centroids, const xeno_kv_page_meta_t *meta,
    float sigma, float delta_cut,
    size_t *selected_pages, xeno_thermo_audit_t *thermo_out
);

/* Fixed-capacity KV cache with SPEAR eviction (4.5*S + A + R via
 * xeno_loopkv_evict_scores_f32). One cache per attention head (dim = head dim). */
typedef struct xeno_kvcache xeno_kvcache_t;

#define XENO_KV_POLICY_SPEAR 0       /* 4.5*S + A + R (sink/recent bonuses apply) */
#define XENO_KV_POLICY_LRU   1       /* pure recency: evict the oldest slot */
#define XENO_KV_POLICY_SPEAR_TAIL 2  /* 4.5*S + A_tail + R: A_tail is the mass from the
                                       recent queries only (decayed, window = recent_window) */
#define XENO_KV_POLICY_INFLUENCE 3   /* evict the slot with the smallest exact leave-one-out
                                       influence on the output: p/(1-p) * ||v_s - o|| */
#define XENO_KV_POLICY_HYBRID 4     /* tail score + influence, each normalized to its max */
#define XENO_KV_POLICY_DECAY 5      /* aging: 4.5*S + A_dec, A_dec[t] = gamma*(A_dec[t]+w) per
                                       query (gamma XENO_KV_DECAY_GAMMA default 0.85); raw scores,
                                       evict smallest (item 8 of the breakthrough plan) */

XENO_V3_EXPORT xeno_kvcache_t *xeno_kvcache_new(
    size_t capacity, size_t dim, size_t sink_tokens, size_t recent_window, int policy
);
XENO_V3_EXPORT void   xeno_kvcache_free(xeno_kvcache_t *c);
XENO_V3_EXPORT size_t xeno_kvcache_len(const xeno_kvcache_t *c);
XENO_V3_EXPORT size_t xeno_kvcache_evictions(const xeno_kvcache_t *c);
/* Append one KV pair; returns the number of tokens evicted (0 or 1). */
XENO_V3_EXPORT size_t xeno_kvcache_append(xeno_kvcache_t *c, const float *k, const float *v);
/* Causal attention of one query over the cache (updates the eviction stats).
 * Writes dim floats to out; returns the number of attended tokens. */
XENO_V3_EXPORT size_t xeno_kvcache_attention(xeno_kvcache_t *c, const float *q, float *out);

#ifdef __cplusplus
}
#endif

#endif /* XENO_BF16_V3_H */
