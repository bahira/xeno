/*
 * benchmarks/bench_breakthroughs_2026_12_26.c
 *
 * Reproducible CPU head-to-head benchmark for:
 *   B1: SplitZip BF16 decode throughput (scalar vs AVX2 vpshufb, memcmp == 0)
 *   B2: Dense BF16 attention vs Fused Nibble-12b vs Certified B&B-Pruned AVX2 Nibble-12b
 *   B3: GatedDeltaNet sequential K-step vs fused L1-resident verify_chunk (K=1,4,8,16)
 *
 * Prints machine-parseable JSON to stdout.
 * SPDX-License-Identifier: MIT
 */

#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "xeno_deltanet.h"
#include "xeno_zipkv.h"

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static uint16_t make_bf16(uint16_t sign, uint16_t exp, uint16_t mant) {
    return (uint16_t)(((sign & 1u) << 15) | ((exp & 0xFFu) << 7) | (mant & 0x7Fu));
}

static int dense_bf16_attend(
    const float *q,
    const uint16_t *k_all,
    const uint16_t *v_all,
    size_t total_tok,
    uint32_t d,
    float scale,
    float *k_row,
    float *v_row,
    float *out
) {
    for (uint32_t j = 0u; j < d; ++j) out[j] = 0.0f;
    double m_run = -1e300;
    double l_run = 0.0;
    for (size_t t = 0u; t < total_tok; ++t) {
        size_t base = t * (size_t)d;
        for (uint32_t j = 0u; j < d; ++j) k_row[j] = xeno_zipkv_bf16_to_f32(k_all[base + j]);
        double s = (double)xeno_zipkv_dot_f32(q, k_row, d) * (double)scale;
        double m_new = (s > m_run) ? s : m_run;
        double alpha = (l_run == 0.0) ? 0.0 : exp(m_run - m_new);
        double beta = exp(s - m_new);
        l_run = l_run * alpha + beta;
        for (uint32_t j = 0u; j < d; ++j) v_row[j] = xeno_zipkv_bf16_to_f32(v_all[base + j]);
        xeno_zipkv_axpby_f32(out, (float)alpha, v_row, (float)beta, d);
        m_run = m_new;
    }
    if (l_run > 0.0) {
        float inv_l = (float)(1.0 / l_run);
        for (uint32_t j = 0u; j < d; ++j) out[j] *= inv_l;
    }
    return 0;
}

static void bench_splitzip_codec(void) {
    const size_t n = 8u * 1024u * 1024u; /* 16 MiB raw BF16 */
    const int iters = 30;
    uint16_t *in = (uint16_t *)malloc(n * sizeof(uint16_t));
    uint16_t *out = (uint16_t *)malloc(n * sizeof(uint16_t));
    uint8_t *codes = (uint8_t *)malloc((n + 1u) / 2u);
    uint8_t *sm = (uint8_t *)malloc(n);
    uint32_t *esc_pos = (uint32_t *)malloc(n * sizeof(uint32_t));
    uint8_t *esc_exp = (uint8_t *)malloc(n);
    if (!in || !out || !codes || !sm || !esc_pos || !esc_exp) exit(2);

    uint32_t rng = 0x20261226u;
    const uint16_t hot[6] = {122u, 123u, 124u, 125u, 126u, 127u};
    for (size_t i = 0u; i < n; ++i) {
        uint32_t r = xorshift32(&rng);
        uint16_t e = (r % 500u == 0u) ? (uint16_t)(r & 0xFFu) : hot[r % 6u];
        in[i] = make_bf16((uint16_t)(r >> 31), e, (uint16_t)((r >> 8) & 0x7Fu));
    }

    XenoSplitZipBf16Codebook cb;
    xeno_splitzip_bf16_calibrate(in, 262144u, &cb);
    size_t esc = 0u;

    /* Warmup encode/decode */
    if (xeno_splitzip_bf16_encode(in, n, &cb, codes, sm, esc_pos, esc_exp, n, &esc) != 0) exit(2);
    if (xeno_splitzip_bf16_decode(codes, sm, esc_pos, esc_exp, esc, &cb, n, out) != 0) exit(2);
    int exact = (memcmp(in, out, n * sizeof(uint16_t)) == 0);

    double t0 = now_s();
    for (int it = 0; it < iters; ++it) {
        (void)xeno_splitzip_bf16_encode(in, n, &cb, codes, sm, esc_pos, esc_exp, n, &esc);
    }
    double t_enc = (now_s() - t0) / (double)iters;

    t0 = now_s();
    for (int it = 0; it < iters; ++it) {
        (void)xeno_splitzip_bf16_decode(codes, sm, esc_pos, esc_exp, esc, &cb, n, out);
    }
    double t_dec = (now_s() - t0) / (double)iters;

    double raw_gb = (double)(n * 2u) / 1e9;
    double ratio = (double)((n + 1u) / 2u + n + esc * 5u) / (double)(n * 2u);
    printf("  \"splitzip_bf16_16mib\": {\"ratio\": %.6f, \"esc\": %zu, \"memcmp_zero\": %s, \"enc_gbps\": %.3f, \"dec_gbps\": %.3f},\n",
           ratio, esc, exact ? "true" : "false", raw_gb / t_enc, raw_gb / t_dec);

    free(in); free(out); free(codes); free(sm); free(esc_pos); free(esc_exp);
}

static void bench_attention_case(uint32_t n_pages, uint32_t d, int iters, int is_last) {
    const uint32_t pg_tok = 16u;
    const size_t total_tok = (size_t)n_pages * (size_t)pg_tok;
    const size_t pg_elems = (size_t)pg_tok * (size_t)d;

    float *q = (float *)malloc(d * sizeof(float));
    float *out_d = (float *)malloc(d * sizeof(float));
    float *out_z = (float *)malloc(d * sizeof(float));
    float *out_b = (float *)malloc(d * sizeof(float));
    float *k_row = (float *)malloc(d * sizeof(float));
    float *v_row = (float *)malloc(d * sizeof(float));
    uint16_t *k_all = (uint16_t *)malloc(total_tok * d * sizeof(uint16_t));
    uint16_t *v_all = (uint16_t *)malloc(total_tok * d * sizeof(uint16_t));
    int8_t *k_min_buf = (int8_t *)malloc((size_t)n_pages * d);
    int8_t *k_max_buf = (int8_t *)malloc((size_t)n_pages * d);
    XenoZipKvPageBox *boxes = (XenoZipKvPageBox *)malloc((size_t)n_pages * sizeof(XenoZipKvPageBox));
    XenoZipKvPageView *views = (XenoZipKvPageView *)malloc((size_t)n_pages * sizeof(XenoZipKvPageView));
    uint8_t **bufs = (uint8_t **)calloc((size_t)n_pages * 6u, sizeof(uint8_t *));
    uint32_t **pbufs = (uint32_t **)calloc((size_t)n_pages * 2u, sizeof(uint32_t *));
    if (!q || !out_d || !out_z || !out_b || !k_row || !v_row || !k_all || !v_all ||
        !k_min_buf || !k_max_buf || !boxes || !views || !bufs || !pbufs) exit(2);

    uint32_t rng = 0xC0FFEE00u ^ (n_pages * 31u + d);
    for (uint32_t j = 0u; j < d; ++j) {
        q[j] = ((float)(xorshift32(&rng) & 0xFFFFu) / 32768.0f) - 1.0f;
    }
    /* Realistic clustered semantic KV: ~3% hot relevant pages, rest moderately/weakly aligned */
    uint32_t n_hot = (n_pages / 32u) > 2u ? (n_pages / 32u) : 2u;
    for (uint32_t p = 0u; p < n_pages; ++p) {
        float dir = (p < n_hot) ? 2.4f : ((p < n_hot * 3u) ? 0.6f : -0.9f);
        for (uint32_t t = 0u; t < pg_tok; ++t) {
            for (uint32_t j = 0u; j < d; ++j) {
                float noise = (((float)(xorshift32(&rng) & 0xFFFFu) / 32768.0f) - 1.0f) * 0.25f;
                float kf = q[j] * dir + noise;
                float vf = (((float)(xorshift32(&rng) & 0xFFFFu) / 32768.0f) - 1.0f) * 0.7f;
                uint32_t ku, vu;
                memcpy(&ku, &kf, sizeof(ku));
                memcpy(&vu, &vf, sizeof(vu));
                k_all[((size_t)p * pg_tok + t) * d + j] = (uint16_t)(ku >> 16);
                v_all[((size_t)p * pg_tok + t) * d + j] = (uint16_t)(vu >> 16);
            }
        }
    }

    XenoSplitZipBf16Codebook k_cb, v_cb;
    xeno_splitzip_bf16_calibrate(k_all, total_tok * d, &k_cb);
    xeno_splitzip_bf16_calibrate(v_all, total_tok * d, &v_cb);

    uint32_t box_viol = 0u;
    size_t comp_bytes = 0u;
    for (uint32_t p = 0u; p < n_pages; ++p) {
        size_t off = (size_t)p * pg_elems;
        if (xeno_zipkv_build_page_box_bf16(
                k_all + off, v_all + off, pg_tok, d,
                k_min_buf + (size_t)p * d, k_max_buf + (size_t)p * d, &boxes[p]
            ) != 0) exit(2);
        double ub = xeno_zipkv_page_box_ub_f64(q, &boxes[p], d);
        for (uint32_t t = 0u; t < pg_tok; ++t) {
            double dot = 0.0;
            for (uint32_t j = 0u; j < d; ++j) {
                dot += (double)q[j] * (double)xeno_zipkv_bf16_to_f32(k_all[off + (size_t)t * d + j]);
            }
            if (dot > ub) box_viol++;
        }

        uint8_t *kc = (uint8_t *)malloc((pg_elems + 1u) / 2u);
        uint8_t *ks = (uint8_t *)malloc(pg_elems);
        uint32_t *kp = (uint32_t *)malloc(pg_elems * sizeof(uint32_t));
        uint8_t *ke = (uint8_t *)malloc(pg_elems);
        uint8_t *vc = (uint8_t *)malloc((pg_elems + 1u) / 2u);
        uint8_t *vs = (uint8_t *)malloc(pg_elems);
        uint32_t *vp = (uint32_t *)malloc(pg_elems * sizeof(uint32_t));
        uint8_t *ve = (uint8_t *)malloc(pg_elems);
        bufs[p * 6u + 0u] = kc; bufs[p * 6u + 1u] = ks; bufs[p * 6u + 2u] = ke;
        bufs[p * 6u + 3u] = vc; bufs[p * 6u + 4u] = vs; bufs[p * 6u + 5u] = ve;
        pbufs[p * 2u + 0u] = kp; pbufs[p * 2u + 1u] = vp;
        size_t kesc = 0u, vesc = 0u;
        if (xeno_splitzip_bf16_encode(k_all + off, pg_elems, &k_cb, kc, ks, kp, ke, pg_elems, &kesc) != 0) exit(2);
        if (xeno_splitzip_bf16_encode(v_all + off, pg_elems, &v_cb, vc, vs, vp, ve, pg_elems, &vesc) != 0) exit(2);
        comp_bytes += (pg_elems + 1u) / 2u + pg_elems + kesc * 5u;
        comp_bytes += (pg_elems + 1u) / 2u + pg_elems + vesc * 5u;
        views[p].k_codes = kc; views[p].k_sm = ks;
        views[p].k_esc_pos = kp; views[p].k_esc_exp = ke; views[p].k_esc_count = kesc;
        views[p].v_codes = vc; views[p].v_sm = vs;
        views[p].v_esc_pos = vp; views[p].v_esc_exp = ve; views[p].v_esc_count = vesc;
        views[p].n_tokens = pg_tok;
    }

    float scale = 1.0f / sqrtf((float)d);
    /* Warmup */
    (void)dense_bf16_attend(q, k_all, v_all, total_tok, d, scale, k_row, v_row, out_d);
    (void)xeno_zipkv_attend_nibble12_f32(q, views, n_pages, d, &k_cb, &v_cb, scale, out_z);
    XenoZipKvBnbStats st4, st3;
    (void)xeno_zipkv_attend_bnb_nibble12_f32(q, views, boxes, n_pages, d, &k_cb, &v_cb, scale, 1e-4f, out_b, &st4);

    double t0 = now_s();
    for (int it = 0; it < iters; ++it) {
        (void)dense_bf16_attend(q, k_all, v_all, total_tok, d, scale, k_row, v_row, out_d);
    }
    double us_dense = (now_s() - t0) * 1e6 / (double)iters;

    t0 = now_s();
    for (int it = 0; it < iters; ++it) {
        (void)xeno_zipkv_attend_nibble12_f32(q, views, n_pages, d, &k_cb, &v_cb, scale, out_z);
    }
    double us_zip = (now_s() - t0) * 1e6 / (double)iters;

    t0 = now_s();
    for (int it = 0; it < iters; ++it) {
        (void)xeno_zipkv_attend_bnb_nibble12_f32(q, views, boxes, n_pages, d, &k_cb, &v_cb, scale, 1e-4f, out_b, &st4);
    }
    double us_b4 = (now_s() - t0) * 1e6 / (double)iters;
    double err4 = 0.0;
    for (uint32_t j = 0u; j < d; ++j) {
        double e = fabs((double)out_b[j] - (double)out_d[j]);
        if (e > err4) err4 = e;
    }

    t0 = now_s();
    for (int it = 0; it < iters; ++it) {
        (void)xeno_zipkv_attend_bnb_nibble12_f32(q, views, boxes, n_pages, d, &k_cb, &v_cb, scale, 1e-3f, out_b, &st3);
    }
    double us_b3 = (now_s() - t0) * 1e6 / (double)iters;
    double err3 = 0.0;
    for (uint32_t j = 0u; j < d; ++j) {
        double e = fabs((double)out_b[j] - (double)out_d[j]);
        if (e > err3) err3 = e;
    }

    double err_zip = 0.0;
    for (uint32_t j = 0u; j < d; ++j) {
        double e = fabs((double)out_z[j] - (double)out_d[j]);
        if (e > err_zip) err_zip = e;
    }

    double raw_bytes = (double)(total_tok * d * 4u);
    printf("    {\"tokens\": %zu, \"head_dim\": %u, \"pages\": %u, \"kv_ratio\": %.6f, \"box_violations\": %u, "
           "\"dense_us\": %.2f, \"zip_full_us\": %.2f, \"zip_full_err\": %.3e, "
           "\"bnb_1e4_us\": %.2f, \"bnb_1e4_pruned_pct\": %.2f, \"bnb_1e4_err\": %.3e, \"bnb_1e4_cert_ub\": %.3e, \"bnb_1e4_vs_dense_x\": %.2f, "
           "\"bnb_1e3_us\": %.2f, \"bnb_1e3_pruned_pct\": %.2f, \"bnb_1e3_err\": %.3e, \"bnb_1e3_cert_ub\": %.3e, \"bnb_1e3_vs_dense_x\": %.2f}%s\n",
           total_tok, d, n_pages, (double)comp_bytes / raw_bytes, box_viol,
           us_dense, us_zip, err_zip,
           us_b4, 100.0 * (double)st4.pages_pruned / (double)n_pages, err4, st4.certified_err_ub, us_dense / us_b4,
           us_b3, 100.0 * (double)st3.pages_pruned / (double)n_pages, err3, st3.certified_err_ub, us_dense / us_b3,
           is_last ? "" : ",");

    for (uint32_t p = 0u; p < n_pages; ++p) {
        for (uint32_t k = 0u; k < 6u; ++k) free(bufs[p * 6u + k]);
        free(pbufs[p * 2u + 0u]); free(pbufs[p * 2u + 1u]);
    }
    free(bufs); free(pbufs); free(views); free(boxes);
    free(k_min_buf); free(k_max_buf);
    free(q); free(out_d); free(out_z); free(out_b); free(k_row); free(v_row);
    free(k_all); free(v_all);
}

static void bench_deltanet_chunk(void) {
    const uint32_t Hk = 16u, Hv = 16u, Dk = 128u, Dv = 128u, L = 4u;
    const size_t D_conv = (size_t)2u * Hk * Dk + (size_t)Hv * Dv;
    const size_t val_dim = (size_t)Hv * Dv;
    const size_t rec_n = (size_t)Hv * Dk * Dv;
    const uint32_t ks[4] = {1u, 4u, 8u, 16u};

    printf("  \"deltanet_verify_chunk\": [\n");
    for (int ki = 0; ki < 4; ++ki) {
        uint32_t K = ks[ki];
        int iters = (K <= 4u) ? 40 : 20;
        float *mixed = (float *)calloc((size_t)K * D_conv, sizeof(float));
        float *conv_s0 = (float *)calloc(D_conv * L, sizeof(float));
        float *conv_st = (float *)calloc(D_conv * L, sizeof(float));
        float *conv_w = (float *)calloc(D_conv * L, sizeof(float));
        float *a_in = (float *)calloc((size_t)K * Hv, sizeof(float));
        float *b_in = (float *)calloc((size_t)K * Hv, sizeof(float));
        float *A_log = (float *)calloc(Hv, sizeof(float));
        float *dt_bias = (float *)calloc(Hv, sizeof(float));
        float *z_in = (float *)calloc((size_t)K * val_dim, sizeof(float));
        float *norm_w = (float *)calloc(Dv, sizeof(float));
        float *rec_s0 = (float *)calloc(rec_n, sizeof(float));
        float *rec_st = (float *)calloc(rec_n, sizeof(float));
        float *out_seq = (float *)calloc((size_t)K * val_dim, sizeof(float));
        float *out_chk = (float *)calloc((size_t)K * val_dim, sizeof(float));
        if (!mixed || !conv_s0 || !conv_st || !conv_w || !a_in || !b_in ||
            !A_log || !dt_bias || !z_in || !norm_w || !rec_s0 || !rec_st || !out_seq || !out_chk) exit(2);

        uint32_t rng = 0x13572468u + K;
        for (size_t i = 0; i < (size_t)K * D_conv; ++i) mixed[i] = ((float)(xorshift32(&rng) & 0xFFFFu) / 32768.0f - 1.0f) * 0.3f;
        for (size_t i = 0; i < D_conv * L; ++i) conv_w[i] = ((float)(xorshift32(&rng) & 0xFFFFu) / 32768.0f - 1.0f) * 0.1f;
        for (uint32_t j = 0; j < Dv; ++j) norm_w[j] = 1.0f;

        /* Warmup + parity */
        memcpy(conv_st, conv_s0, D_conv * L * sizeof(float));
        memcpy(rec_st, rec_s0, rec_n * sizeof(float));
        for (uint32_t t = 0u; t < K; ++t) {
            (void)xeno_deltanet_decode_step_f32(
                mixed + (size_t)t * D_conv, conv_st, conv_w,
                a_in + (size_t)t * Hv, b_in + (size_t)t * Hv, A_log, dt_bias,
                z_in + (size_t)t * val_dim, norm_w, 1e-6f,
                rec_st, out_seq + (size_t)t * val_dim, Hk, Hv, Dk, Dv, L
            );
        }
        memcpy(conv_st, conv_s0, D_conv * L * sizeof(float));
        memcpy(rec_st, rec_s0, rec_n * sizeof(float));
        (void)xeno_deltanet_verify_chunk_f32(
            mixed, conv_st, conv_w, a_in, b_in, A_log, dt_bias, z_in, norm_w, 1e-6f,
            rec_st, out_chk, K, Hk, Hv, Dk, Dv, L
        );
        double max_err = 0.0;
        for (size_t i = 0; i < (size_t)K * val_dim; ++i) {
            double e = fabs((double)out_chk[i] - (double)out_seq[i]);
            if (e > max_err) max_err = e;
        }

        double t0 = now_s();
        for (int it = 0; it < iters; ++it) {
            for (uint32_t t = 0u; t < K; ++t) {
                (void)xeno_deltanet_decode_step_f32(
                    mixed + (size_t)t * D_conv, conv_st, conv_w,
                    a_in + (size_t)t * Hv, b_in + (size_t)t * Hv, A_log, dt_bias,
                    z_in + (size_t)t * val_dim, norm_w, 1e-6f,
                    rec_st, out_seq + (size_t)t * val_dim, Hk, Hv, Dk, Dv, L
                );
            }
        }
        double seq_us_tok = (now_s() - t0) * 1e6 / ((double)iters * (double)K);

        t0 = now_s();
        for (int it = 0; it < iters; ++it) {
            (void)xeno_deltanet_verify_chunk_f32(
                mixed, conv_st, conv_w, a_in, b_in, A_log, dt_bias, z_in, norm_w, 1e-6f,
                rec_st, out_chk, K, Hk, Hv, Dk, Dv, L
            );
        }
        double chk_us_tok = (now_s() - t0) * 1e6 / ((double)iters * (double)K);

        printf("    {\"K\": %u, \"seq_us_per_tok\": %.2f, \"chunk_us_per_tok\": %.2f, \"speedup_x\": %.3f, \"max_err\": %.3e}%s\n",
               K, seq_us_tok, chk_us_tok, seq_us_tok / chk_us_tok, max_err, (ki == 3) ? "" : ",");

        free(mixed); free(conv_s0); free(conv_st); free(conv_w);
        free(a_in); free(b_in); free(A_log); free(dt_bias);
        free(z_in); free(norm_w); free(rec_s0); free(rec_st);
        free(out_seq); free(out_chk);
    }
    printf("  ]\n");
}

int main(void) {
    printf("{\n");
    printf("  \"simd\": \"%s\",\n", XENO_ZIPKV_USE_AVX2 ? "AVX2+FMA" : "SCALAR");
    bench_splitzip_codec();
    printf("  \"attention_clustered\": [\n");
    bench_attention_case(256u, 64u, 200, 0);
    bench_attention_case(1024u, 64u, 50, 0);
    bench_attention_case(256u, 128u, 120, 1);
    printf("  ],\n");
    bench_deltanet_chunk();
    printf("}\n");
    return 0;
}
