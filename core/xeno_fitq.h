/*
 * xeno_fitq.h — FITQ v1.0 (t2..t6) normative C99 decoder, fast AVX2 tile decoder,
 *               and direct-INT8 fused GEMV hooked to xeno_int8_gemv's DOT_U8S8 pattern.
 *
 * SPDX-License-Identifier: Apache-2.0
 * Reference decoder math & constants from Morrowmake/fitq FORMAT.md §6.6 (Apache-2.0, Copyright 2026 Morrowmake).
 * AVX2 tile decoder & direct-INT8 fused linear kernel for XENO-2765.
 *
 * Guarantees:
 *   - All 7 FITQ code types (t2, t2p5, t3, t3p5, t4, t5, t6), V=4 values/step, phase period 4.
 *   - Zero LUTs, zero dp4a required; branchless SWAR 32-bit integer arithmetic.
 *   - Bit-exact parity between AVX2 tile decoder and normative C99 reference (memcmp == 0).
 *   - Direct uint8 output feeds AVX2 maddubs+madd (or VNNI dpbusd) without FP16/BF16 staging;
 *     code-type centre c is subtracted once per output row via (-centre * xsum).
 */
#ifndef XENO_FITQ_H
#define XENO_FITQ_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * 1. Normative C99 reference decoder (matches FORMAT.md §6.6 verbatim)
 * ========================================================================= */

static inline uint32_t fitq_stream_bit(const uint32_t *w, long B, long x) {
    x %= B;
    if (x < 0) x += B;
    return (w[x >> 5] >> (31 - (x & 31))) & 1u;
}

static inline uint32_t fitq_window(const uint32_t *w, long B, long e, int L) {
    uint32_t s = 0;
    for (int i = 0; i < L; i++) s = (s << 1) | fitq_stream_bit(w, B, e - L + i);
    return s;
}

/* §6.2: unified low-bit SyAv family (t2, t2p5, t3) */
static inline uint32_t fitq_word_syav(uint32_t x, int t) {
    static const uint32_t K[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
    uint32_t r1 = x * K[t & 3];
    return (r1 & 0x87878787u) * 0x11u + r1;
}

/* §6.3: FITQ unified V=4 split-trellis family (t3p5, t4, t5, t6) */
static const uint32_t FITQ_K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
static const uint32_t FITQ_K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

static inline uint32_t fitq_coarse_q2(uint32_t x, int phase) {
    uint32_t A = x * FITQ_K0[phase & 3];
    return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
}

static inline uint32_t fitq_coarse_q3(uint32_t x, int phase) {
    uint32_t A = x * FITQ_K0[phase & 3], B = x * FITQ_K1[phase & 3];
    return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
}

static inline uint32_t fitq_fine_word(const uint32_t *wf, int t, int f_bits) {
    if (f_bits == 2) return (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
    if (f_bits == 3) {
        int g = t >> 3, s = t & 7;
        switch (s) {
            case 0: return wf[3 * g + 0] & 0x07070707u;
            case 1: return (wf[3 * g + 0] >> 3) & 0x07070707u;
            case 2: return wf[3 * g + 1] & 0x07070707u;
            case 3: return (wf[3 * g + 1] >> 3) & 0x07070707u;
            case 4: return wf[3 * g + 2] & 0x07070707u;
            case 5: return (wf[3 * g + 2] >> 3) & 0x07070707u;
            case 6: return ((wf[3 * g + 0] >> 6) & 0x03030303u) | ((wf[3 * g + 1] >> 4) & 0x04040404u);
            default: return ((wf[3 * g + 1] >> 7) & 0x01010101u) | ((wf[3 * g + 2] >> 5) & 0x06060606u);
        }
    }
    if (f_bits == 4) {
        uint32_t u = wf[t >> 1];
        return (t & 1) ? ((u >> 4) & 0x0F0F0F0Fu) : (u & 0x0F0F0F0Fu);
    }
    return 0u;
}

typedef struct {
    const char *name;
    int bits, V, L, kS, W;
    int32_t centre256;
    uint32_t (*word)(uint32_t x, int t);
    int kS_c, f_bits, is_q2;
    uint32_t sc, delta;
} fitq_code_type;

static const fitq_code_type FITQ_CODE_TYPES[7] = {
    {"t2",   2, 4, 32,  8, 16, 32347, fitq_word_syav, 0, 0, 0, 0u, 0u},
    {"t2p5", 2, 4, 32, 10, 20, 32347, fitq_word_syav, 0, 0, 0, 0u, 0u},
    {"t3",   3, 4, 32, 12, 24, 32347, fitq_word_syav, 0, 0, 0, 0u, 0u},
    {"t3p5", 3, 4, 24, 14, 28,  5376, 0,              6, 2, 1, 1u, 4u},
    {"t4",   4, 4, 32, 16, 32,  7296, 0,              8, 2, 0, 1u, 4u},
    {"t5",   5, 4, 32, 20, 40, 29312, 0,              8, 3, 0, 4u, 7u},
    {"t6",   6, 4, 32, 24, 48, 28800, 0,              8, 4, 0, 4u, 3u},
};

static inline const fitq_code_type *fitq_code_by_name(const char *name) {
    if (!name) return 0;
    for (int i = 0; i < 7; i++) {
        if (strcmp(FITQ_CODE_TYPES[i].name, name) == 0) return &FITQ_CODE_TYPES[i];
    }
    return 0;
}

static inline int fitq_check_pad_bits(const fitq_code_type *c, const uint32_t *w, int nvals) {
    if (!c || nvals <= 0 || (nvals & 31)) return 3;
    int n_steps = nvals / c->V;
    if (c->f_bits) {
        long B_c = (long)n_steps * c->kS_c;
        int W_c = (int)((B_c + 31L) / 32L);
        int cpad = (int)(32L * W_c - B_c);
        return (cpad && (w[W_c - 1] & ((1u << cpad) - 1u))) ? 1 : 0;
    }
    long B = (long)n_steps * c->kS;
    int nw = (int)((B + 31L) / 32L);
    int pad = (int)(32L * nw - B);
    return (pad && (w[nw - 1] & ((1u << pad) - 1u))) ? 1 : 0;
}

static inline void fitq_decode_ring_ref(const fitq_code_type *c, const uint32_t *w, int nvals, uint8_t *q) {
    int n_steps = nvals / c->V;
    if (c->f_bits) {
        long B_c = (long)n_steps * c->kS_c;
        int W_c = (int)((B_c + 31L) / 32L);
        const uint32_t *wf = w + W_c;
        for (int t = 0; t < n_steps; t++) {
            uint32_t x = fitq_window(w, B_c, (long)(t + 1) * c->kS_c, c->L);
            uint32_t cv = c->is_q2 ? fitq_coarse_q2(x, t) : fitq_coarse_q3(x, t);
            uint32_t fv = fitq_fine_word(wf, t, c->f_bits);
            uint32_t r = c->sc * cv + c->delta * fv;
            for (int v = 0; v < 4; v++) q[4 * t + v] = (uint8_t)(r >> (8 * v));
        }
        return;
    }
    long B = (long)n_steps * c->kS;
    for (int t = 0; t < n_steps; t++) {
        uint32_t r = c->word(fitq_window(w, B, (long)(t + 1) * c->kS, c->L), t);
        for (int v = 0; v < c->V; v++) q[t * c->V + v] = (uint8_t)(r >> (8 * v));
    }
}

static inline void fitq_decode_tile_ref(const fitq_code_type *c, const uint32_t *w, uint8_t q[256]) {
    fitq_decode_ring_ref(c, w, 256, q);
}

static inline float fitq_f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 31u, m = h & 1023u, f;
    if (e == 31) f = s | 0x7F800000u | (m << 13);
    else if (e) f = s | ((e + 112) << 23) | (m << 13);
    else if (!m) f = s;
    else { e = 113; while (!(m & 1024u)) { m <<= 1; e--; } f = s | (e << 23) | ((m & 1023u) << 13); }
    float out;
    memcpy(&out, &f, 4);
    return out;
}

static inline float fitq_packed_weight(const fitq_code_type *c, uint8_t q, double unit, uint16_t s_row) {
    float v = ((float)q - (float)(c->centre256 / 256.0)) * (float)unit;
    return v * fitq_f16_to_f32(s_row);
}

/* =========================================================================
 * 2. Fast AVX2 tile decoder (8 steps = 32 weights per YMM) + Direct-INT8 GEMV
 * ========================================================================= */

#if defined(__AVX2__)

/* Extract 64 circular big-endian stream bytes from 16 MSB-first u32 words into cb[0..71]
 * such that cb[t..t+3] holds the 32-bit state window ending at byte (t+1) for t=0..63. */
static inline void fitq_prep_bytes16_avx2(const uint32_t w[16], uint8_t cb[72]) {
    const __m256i bswap = _mm256_setr_epi8(
        3, 2, 1, 0,  7, 6, 5, 4,  11, 10, 9, 8,  15, 14, 13, 12,
        3, 2, 1, 0,  7, 6, 5, 4,  11, 10, 9, 8,  15, 14, 13, 12
    );
    __m256i v0 = _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i *)w), bswap);
    __m256i v1 = _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i *)(w + 8)), bswap);
    _mm256_storeu_si256((__m256i *)(cb + 3), v0);
    _mm256_storeu_si256((__m256i *)(cb + 35), v1);
    cb[0] = cb[64];
    cb[1] = cb[65];
    cb[2] = cb[66];
}

/* Load 8 consecutive 32-bit big-endian state windows starting at cb + 8*k. */
static inline __m256i fitq_load8_win_byte_avx2(const uint8_t *p) {
    const __m256i win_shuf = _mm256_setr_epi8(
        3, 2, 1, 0,  4, 3, 2, 1,  5, 4, 3, 2,  6, 5, 4, 3,
        7, 6, 5, 4,  8, 7, 6, 5,  9, 8, 7, 6,  10, 9, 8, 7
    );
    __m128i s = _mm_loadu_si128((const __m128i *)p);
    return _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(s), win_shuf);
}

static inline __m256i fitq_syav_vec_avx2(__m256i x) {
    const __m256i K = _mm256_setr_epi32(
        (int)0x229C08B7u, (int)0x1721C301u, (int)0x1CBE79B1u, (int)0xEF93FDEDu,
        (int)0x229C08B7u, (int)0x1721C301u, (int)0x1CBE79B1u, (int)0xEF93FDEDu
    );
    const __m256i M = _mm256_set1_epi32((int)0x87878787u);
    __m256i r1 = _mm256_mullo_epi32(x, K);
    __m256i t  = _mm256_and_si256(r1, M);
    /* t * 0x11 == (t << 4) + t, zero cross-byte carry since mask & 0x87, shift by 4 -> wait:
     * exact u32 wrap matches scalar (r1 & M) * 0x11u + r1 identically! */
    return _mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32(t, 4), t), r1);
}

static inline __m256i fitq_q2_vec_avx2(__m256i x) {
    const __m256i K0 = _mm256_setr_epi32(
        (int)0xA4B0A0D3u, (int)0x56A38BFBu, (int)0x67BC822Du, (int)0xED744423u,
        (int)0xA4B0A0D3u, (int)0x56A38BFBu, (int)0x67BC822Du, (int)0xED744423u
    );
    const __m256i M0F = _mm256_set1_epi32(0x0F0F0F0F);
    __m256i A = _mm256_mullo_epi32(x, K0);
    return _mm256_add_epi32(_mm256_and_si256(A, M0F), _mm256_and_si256(_mm256_srli_epi32(A, 4), M0F));
}

static inline __m256i fitq_q3_vec_avx2(__m256i x) {
    const __m256i K0 = _mm256_setr_epi32(
        (int)0xA4B0A0D3u, (int)0x56A38BFBu, (int)0x67BC822Du, (int)0xED744423u,
        (int)0xA4B0A0D3u, (int)0x56A38BFBu, (int)0x67BC822Du, (int)0xED744423u
    );
    const __m256i K1 = _mm256_setr_epi32(
        (int)0xCA260199u, (int)0xE0A3BAE7u, (int)0x30541CA5u, (int)0x6764AA37u,
        (int)0xCA260199u, (int)0xE0A3BAE7u, (int)0x30541CA5u, (int)0x6764AA37u
    );
    const __m256i M0F = _mm256_set1_epi32(0x0F0F0F0F);
    __m256i A = _mm256_mullo_epi32(x, K0);
    __m256i B = _mm256_mullo_epi32(x, K1);
    __m256i c = _mm256_add_epi32(_mm256_and_si256(A, M0F), _mm256_and_si256(_mm256_srli_epi32(A, 4), M0F));
    return _mm256_add_epi32(c, _mm256_and_si256(B, M0F));
}

static inline void fitq_decode_t2_tile_avx2(const uint32_t w[16], uint8_t q[256]) {
    uint8_t cb[72];
    fitq_prep_bytes16_avx2(w, cb);
    for (int k = 0; k < 8; k++) {
        __m256i x = fitq_load8_win_byte_avx2(cb + (k << 3));
        _mm256_storeu_si256((__m256i *)(q + (k << 5)), fitq_syav_vec_avx2(x));
    }
}

/* Helper for non-byte-aligned circular coarse streams (W words, kS bits/step, L-bit window). */
static inline uint32_t fitq_win_pair(const uint32_t *wb, int e_adj, int L, uint32_t maskL) {
    int start = e_adj - L;
    int wi = start >> 5;
    int bo = start & 31;
    uint64_t pair = ((uint64_t)wb[wi] << 32) | (uint64_t)wb[wi + 1];
    return (uint32_t)((pair >> (64 - bo - L)) & maskL);
}

static inline void fitq_decode_t2p5_tile_avx2(const uint32_t w[20], uint8_t q[256]) {
    uint32_t wb[22];
    wb[0] = w[19];
    memcpy(wb + 1, w, 20 * sizeof(uint32_t));
    wb[21] = w[0];
    for (int k = 0; k < 8; k++) {
        int t = k << 3;
        int e0 = (t + 1) * 10 + 32;
        __m256i x = _mm256_setr_epi32(
            (int)fitq_win_pair(wb, e0 + 0,  32, 0xFFFFFFFFu),
            (int)fitq_win_pair(wb, e0 + 10, 32, 0xFFFFFFFFu),
            (int)fitq_win_pair(wb, e0 + 20, 32, 0xFFFFFFFFu),
            (int)fitq_win_pair(wb, e0 + 30, 32, 0xFFFFFFFFu),
            (int)fitq_win_pair(wb, e0 + 40, 32, 0xFFFFFFFFu),
            (int)fitq_win_pair(wb, e0 + 50, 32, 0xFFFFFFFFu),
            (int)fitq_win_pair(wb, e0 + 60, 32, 0xFFFFFFFFu),
            (int)fitq_win_pair(wb, e0 + 70, 32, 0xFFFFFFFFu)
        );
        _mm256_storeu_si256((__m256i *)(q + (k << 5)), fitq_syav_vec_avx2(x));
    }
}

static inline void fitq_decode_t3_tile_avx2(const uint32_t w[24], uint8_t q[256]) {
    uint32_t wb[26];
    wb[0] = w[23];
    memcpy(wb + 1, w, 24 * sizeof(uint32_t));
    wb[25] = w[0];
    for (int k = 0; k < 8; k++) {
        int t = k << 3;
        int e0 = (t + 1) * 12 + 32;
        __m256i x = _mm256_setr_epi32(
            (int)fitq_win_pair(wb, e0 + 0,  32, 0xFFFFFFFFu),
            (int)fitq_win_pair(wb, e0 + 12, 32, 0xFFFFFFFFu),
            (int)fitq_win_pair(wb, e0 + 24, 32, 0xFFFFFFFFu),
            (int)fitq_win_pair(wb, e0 + 36, 32, 0xFFFFFFFFu),
            (int)fitq_win_pair(wb, e0 + 48, 32, 0xFFFFFFFFu),
            (int)fitq_win_pair(wb, e0 + 60, 32, 0xFFFFFFFFu),
            (int)fitq_win_pair(wb, e0 + 72, 32, 0xFFFFFFFFu),
            (int)fitq_win_pair(wb, e0 + 84, 32, 0xFFFFFFFFu)
        );
        _mm256_storeu_si256((__m256i *)(q + (k << 5)), fitq_syav_vec_avx2(x));
    }
}

static inline __m256i fitq_fine2_8_avx2(const uint32_t *wf, int k) {
    const __m256i sh = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
    const __m256i m3 = _mm256_set1_epi32(0x03030303);
    __m256i u = _mm256_setr_epi32(
        (int)wf[2 * k], (int)wf[2 * k], (int)wf[2 * k], (int)wf[2 * k],
        (int)wf[2 * k + 1], (int)wf[2 * k + 1], (int)wf[2 * k + 1], (int)wf[2 * k + 1]
    );
    return _mm256_and_si256(_mm256_srlv_epi32(u, sh), m3);
}

static inline __m256i fitq_fine3_8_avx2(const uint32_t *wf, int k) {
    uint32_t u0 = wf[3 * k + 0];
    uint32_t u1 = wf[3 * k + 1];
    uint32_t u2 = wf[3 * k + 2];
    return _mm256_setr_epi32(
        (int)(u0 & 0x07070707u),
        (int)((u0 >> 3) & 0x07070707u),
        (int)(u1 & 0x07070707u),
        (int)((u1 >> 3) & 0x07070707u),
        (int)(u2 & 0x07070707u),
        (int)((u2 >> 3) & 0x07070707u),
        (int)(((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u)),
        (int)(((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u))
    );
}

static inline __m256i fitq_fine4_8_avx2(const uint32_t *wf, int k) {
    const __m256i sh = _mm256_setr_epi32(0, 4, 0, 4, 0, 4, 0, 4);
    const __m256i mF = _mm256_set1_epi32(0x0F0F0F0F);
    __m128i raw = _mm_loadu_si128((const __m128i *)(wf + (k << 2)));
    __m256i dup = _mm256_permutevar8x32_epi32(_mm256_castsi128_si256(raw),
                                              _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3));
    return _mm256_and_si256(_mm256_srlv_epi32(dup, sh), mF);
}

static inline void fitq_decode_t3p5_tile_avx2(const uint32_t w[28], uint8_t q[256]) {
    uint32_t wb[14];
    wb[0] = w[11];
    memcpy(wb + 1, w, 12 * sizeof(uint32_t));
    wb[13] = w[0];
    const uint32_t *wf = w + 12;
    for (int k = 0; k < 8; k++) {
        int t = k << 3;
        int e0 = (t + 1) * 6 + 32;
        __m256i x = _mm256_setr_epi32(
            (int)fitq_win_pair(wb, e0 + 0,  24, 0x00FFFFFFu),
            (int)fitq_win_pair(wb, e0 + 6,  24, 0x00FFFFFFu),
            (int)fitq_win_pair(wb, e0 + 12, 24, 0x00FFFFFFu),
            (int)fitq_win_pair(wb, e0 + 18, 24, 0x00FFFFFFu),
            (int)fitq_win_pair(wb, e0 + 24, 24, 0x00FFFFFFu),
            (int)fitq_win_pair(wb, e0 + 30, 24, 0x00FFFFFFu),
            (int)fitq_win_pair(wb, e0 + 36, 24, 0x00FFFFFFu),
            (int)fitq_win_pair(wb, e0 + 42, 24, 0x00FFFFFFu)
        );
        __m256i cv = fitq_q2_vec_avx2(x);
        __m256i fv = fitq_fine2_8_avx2(wf, k);
        /* sc=1, delta=4 -> cv + (fv << 2), zero cross-byte carry (max 42) */
        _mm256_storeu_si256((__m256i *)(q + (k << 5)), _mm256_add_epi32(cv, _mm256_slli_epi32(fv, 2)));
    }
}

static inline void fitq_decode_t4_tile_avx2(const uint32_t w[32], uint8_t q[256]) {
    uint8_t cb[72];
    fitq_prep_bytes16_avx2(w, cb);
    const uint32_t *wf = w + 16;
    for (int k = 0; k < 8; k++) {
        __m256i cv = fitq_q3_vec_avx2(fitq_load8_win_byte_avx2(cb + (k << 3)));
        __m256i fv = fitq_fine2_8_avx2(wf, k);
        /* sc=1, delta=4 -> cv + (fv << 2), zero cross-byte carry (max 57) */
        _mm256_storeu_si256((__m256i *)(q + (k << 5)), _mm256_add_epi32(cv, _mm256_slli_epi32(fv, 2)));
    }
}

static inline void fitq_decode_t5_tile_avx2(const uint32_t w[40], uint8_t q[256]) {
    uint8_t cb[72];
    fitq_prep_bytes16_avx2(w, cb);
    const uint32_t *wf = w + 16;
    for (int k = 0; k < 8; k++) {
        __m256i cv = fitq_q3_vec_avx2(fitq_load8_win_byte_avx2(cb + (k << 3)));
        __m256i fv = fitq_fine3_8_avx2(wf, k);
        /* sc=4, delta=7 -> (cv << 2) + (fv << 3) - fv; lane max 229, no carry/borrow */
        __m256i r = _mm256_add_epi32(_mm256_slli_epi32(cv, 2),
                                     _mm256_sub_epi32(_mm256_slli_epi32(fv, 3), fv));
        _mm256_storeu_si256((__m256i *)(q + (k << 5)), r);
    }
}

static inline void fitq_decode_t6_tile_avx2(const uint32_t w[48], uint8_t q[256]) {
    uint8_t cb[72];
    fitq_prep_bytes16_avx2(w, cb);
    const uint32_t *wf = w + 16;
    for (int k = 0; k < 8; k++) {
        __m256i cv = fitq_q3_vec_avx2(fitq_load8_win_byte_avx2(cb + (k << 3)));
        __m256i fv = fitq_fine4_8_avx2(wf, k);
        /* sc=4, delta=3 -> (cv << 2) + (fv << 1) + fv; lane max 225, no carry */
        __m256i r = _mm256_add_epi32(_mm256_slli_epi32(cv, 2),
                                     _mm256_add_epi32(_mm256_slli_epi32(fv, 1), fv));
        _mm256_storeu_si256((__m256i *)(q + (k << 5)), r);
    }
}

static inline void fitq_decode_tile_avx2(const fitq_code_type *c, const uint32_t *w, uint8_t q[256]) {
    switch (c->W) {
        case 16: fitq_decode_t2_tile_avx2(w, q);   break;
        case 20: fitq_decode_t2p5_tile_avx2(w, q); break;
        case 24: fitq_decode_t3_tile_avx2(w, q);   break;
        case 28: fitq_decode_t3p5_tile_avx2(w, q); break;
        case 32: fitq_decode_t4_tile_avx2(w, q);   break;
        case 40: fitq_decode_t5_tile_avx2(w, q);   break;
        case 48: fitq_decode_t6_tile_avx2(w, q);   break;
        default: fitq_decode_tile_ref(c, w, q);    break;
    }
}

static inline int32_t fitq_hsum256_i32(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

/* Quantize activation row to 7-bit signed [-64, 63] matching xeno_int8_gemv.c
 * (guarantees zero int16 saturation inside _mm256_maddubs_epi16 for all uint8 weights 0..255). */
static inline void fitq_quant7(const float *xr, int K, int8_t *xq, float *xsc, int32_t *xsum) {
    float mx = 0.0f;
    for (int c = 0; c < K; c++) {
        float a = xr[c] < 0.0f ? -xr[c] : xr[c];
        if (a > mx) mx = a;
    }
    float sc = mx / 64.0f;
    if (sc == 0.0f) sc = 1.0f;
    int32_t sm = 0;
    for (int c = 0; c < K; c++) {
        int q = (int)(xr[c] / sc + (xr[c] < 0.0f ? -0.5f : 0.5f));
        if (q > 63) q = 63;
        if (q < -64) q = -64;
        xq[c] = (int8_t)q;
        sm += q;
    }
    *xsc = sc;
    *xsum = sm;
}

/* Direct-INT8 fused GEMV on FITQ-packed [rows, cols] tiles (rotated basis).
 * Requires rows % 16 == 0 and cols % 32 == 0.
 * Decodes each pair of 16x16 tiles straight into stack L1D registers and feeds
 * DOT_U8S8 (_mm256_maddubs_epi16 + madd, or VNNI dpbusd) with zero FP16/BF16 staging
 * and zero DRAM materialization of the decoded matrix. */
static inline void fitq_linear_avx2(
    const fitq_code_type *c,
    const uint32_t *streams,
    float unit,
    const uint16_t *s_row,
    const float *x,
    int M, int cols, int rows,
    float *y
) {
    const int n_ti = rows >> 4;
    const int n_tj = cols >> 4;
    const int W = c->W;
    const double centre = (double)c->centre256 / 256.0;
    const __m256i ones = _mm256_set1_epi16(1);

    int8_t *xq_all = (int8_t *)_mm_malloc((size_t)M * (size_t)cols, 32);
    float *xsc_all = (float *)_mm_malloc((size_t)M * sizeof(float), 32);
    int32_t *xsum_all = (int32_t *)_mm_malloc((size_t)M * sizeof(int32_t), 32);
    for (int m = 0; m < M; m++) {
        fitq_quant7(x + (size_t)m * cols, cols, xq_all + (size_t)m * cols, &xsc_all[m], &xsum_all[m]);
    }

    uint8_t tileA[256] __attribute__((aligned(32)));
    uint8_t tileB[256] __attribute__((aligned(32)));

    if (M == 1) {
        const int8_t *xq = xq_all;
        const float xsc = xsc_all[0];
        const int32_t xsum = xsum_all[0];
        for (int ti = 0; ti < n_ti; ti++) {
            const size_t row_base = (size_t)(ti << 4);
            __m256i acc[16];
            for (int r = 0; r < 16; r++) acc[r] = _mm256_setzero_si256();
            for (int tj = 0; tj < n_tj; tj += 2) {
                const uint32_t *wA = streams + ((size_t)ti * n_tj + tj) * W;
                const uint32_t *wB = wA + W;
                fitq_decode_tile_avx2(c, wA, tileA);
                fitq_decode_tile_avx2(c, wB, tileB);
                __m256i xv = _mm256_loadu_si256((const __m256i *)(xq + (tj << 4)));
                for (int r = 0; r < 16; r++) {
                    __m128i lo = _mm_load_si128((const __m128i *)(tileA + (r << 4)));
                    __m128i hi = _mm_load_si128((const __m128i *)(tileB + (r << 4)));
                    __m256i wv = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
#if defined(__AVXVNNI__) || (defined(__AVX512VNNI__) && defined(__AVX512VL__))
                    acc[r] = _mm256_dpbusd_epi32(acc[r], wv, xv);
#else
                    acc[r] = _mm256_add_epi32(acc[r], _mm256_madd_epi16(_mm256_maddubs_epi16(wv, xv), ones));
#endif
                }
            }
            float *ym = y + row_base;
            for (int r = 0; r < 16; r++) {
                double s = (double)fitq_hsum256_i32(acc[r]) - centre * (double)xsum;
                ym[r] = (float)(s * (double)unit * (double)fitq_f16_to_f32(s_row[row_base + r]) * (double)xsc);
            }
        }
    } else {
        /* For M > 1, decode each 16-row strip once into an L2-hot [16, cols] uint8 buffer
         * so decode work is amortized across all M activation rows. */
        uint8_t *strip = (uint8_t *)_mm_malloc((size_t)16 * (size_t)cols, 32);
        for (int ti = 0; ti < n_ti; ti++) {
            const size_t row_base = (size_t)(ti << 4);
            for (int tj = 0; tj < n_tj; tj += 2) {
                const uint32_t *wA = streams + ((size_t)ti * n_tj + tj) * W;
                const uint32_t *wB = wA + W;
                fitq_decode_tile_avx2(c, wA, tileA);
                fitq_decode_tile_avx2(c, wB, tileB);
                for (int r = 0; r < 16; r++) {
                    uint8_t *dst = strip + (size_t)r * cols + (tj << 4);
                    memcpy(dst, tileA + (r << 4), 16);
                    memcpy(dst + 16, tileB + (r << 4), 16);
                }
            }
            for (int m = 0; m < M; m++) {
                const int8_t *xq = xq_all + (size_t)m * cols;
                const float xsc = xsc_all[m];
                const int32_t xsum = xsum_all[m];
                float *ym = y + (size_t)m * rows + row_base;
                for (int r = 0; r < 16; r += 4) {
                    const uint8_t *b0 = strip + (size_t)(r + 0) * cols;
                    const uint8_t *b1 = strip + (size_t)(r + 1) * cols;
                    const uint8_t *b2 = strip + (size_t)(r + 2) * cols;
                    const uint8_t *b3 = strip + (size_t)(r + 3) * cols;
                    __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
                    for (int col = 0; col < cols; col += 32) {
                        __m256i xv = _mm256_loadu_si256((const __m256i *)(xq + col));
#if defined(__AVXVNNI__) || (defined(__AVX512VNNI__) && defined(__AVX512VL__))
                        a0 = _mm256_dpbusd_epi32(a0, _mm256_load_si256((const __m256i *)(b0 + col)), xv);
                        a1 = _mm256_dpbusd_epi32(a1, _mm256_load_si256((const __m256i *)(b1 + col)), xv);
                        a2 = _mm256_dpbusd_epi32(a2, _mm256_load_si256((const __m256i *)(b2 + col)), xv);
                        a3 = _mm256_dpbusd_epi32(a3, _mm256_load_si256((const __m256i *)(b3 + col)), xv);
#else
                        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_load_si256((const __m256i *)(b0 + col)), xv), ones));
                        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_load_si256((const __m256i *)(b1 + col)), xv), ones));
                        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_load_si256((const __m256i *)(b2 + col)), xv), ones));
                        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_load_si256((const __m256i *)(b3 + col)), xv), ones));
#endif
                    }
                    ym[r + 0] = (float)(((double)fitq_hsum256_i32(a0) - centre * (double)xsum) * (double)unit * (double)fitq_f16_to_f32(s_row[row_base + r + 0]) * (double)xsc);
                    ym[r + 1] = (float)(((double)fitq_hsum256_i32(a1) - centre * (double)xsum) * (double)unit * (double)fitq_f16_to_f32(s_row[row_base + r + 1]) * (double)xsc);
                    ym[r + 2] = (float)(((double)fitq_hsum256_i32(a2) - centre * (double)xsum) * (double)unit * (double)fitq_f16_to_f32(s_row[row_base + r + 2]) * (double)xsc);
                    ym[r + 3] = (float)(((double)fitq_hsum256_i32(a3) - centre * (double)xsum) * (double)unit * (double)fitq_f16_to_f32(s_row[row_base + r + 3]) * (double)xsc);
                }
            }
        }
        _mm_free(strip);
    }

    _mm_free(xq_all);
    _mm_free(xsc_all);
    _mm_free(xsum_all);
}

#endif /* __AVX2__ */

#ifdef __cplusplus
}
#endif

#endif /* XENO_FITQ_H */
