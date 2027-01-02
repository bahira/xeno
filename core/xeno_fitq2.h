/*
 * xeno_fitq2.h — FITQ 2.0 (fq0p5..fq6 + plain8) normative C99 decoder, fast AVX2
 *                SWAR tile decoder, block-128 dynamic A8 quantizer, FP64 Sylvester
 *                Hadamard FWHT, input_major direct-INT8 fused GEMV, and clean-room
 *                CPU tail-biting beam Viterbi trellis encoder.
 *
 * SPDX-License-Identifier: Apache-2.0
 * Reference decoder math & constants from Morrowmake/fitq FORMAT.md (Apache-2.0, Copyright 2026 Morrowmake).
 * Zero-LUT AVX2 SWAR decoders, zero-saturation signed-i8 GEMV, and CPU encoder for XENO.
 *
 * Guarantees:
 *   - All 15 FITQ 2.0 codes (fq0p5..fq6), V in {4, 8, 16}, f_bits in {0, 1, 2, 3, 4}.
 *   - Legacy FITQ 1.0 code names (t2..t6) are refused unconditionally by fitq2_code_by_name().
 *   - Zero LUTs, zero dp4a required; branchless SWAR 32-bit wrapping arithmetic.
 *   - Bit-exact parity between AVX2 tile decoder and normative C99 reference (memcmp == 0).
 *   - Zero-saturation INT8 dot products for full dynamic A8 range [-127, 127]:
 *       * q <= 57 (fq0p5..fq4p5): direct u8*s8 maddubs (max pair sum 14,478 <= 32,767).
 *       * q >  57 (fq5, fq5p5, fq6, plain8): XOR 0x80 -> |q_s8| * sign(a, q_s8) maddubs
 *         (max pair sum 32,512 <= 32,767), exact int32 dot_u8 recovery & factored-centre epilogue.
 *   - Strict C99, -Wall -Wextra -Werror, -DNDEBUG-safe, portable scalar fallback via XENO_FORCE_SCALAR.
 */
#ifndef XENO_FITQ2_H
#define XENO_FITQ2_H

#include <fenv.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__) && !defined(XENO_FORCE_SCALAR)
#define XENO_FITQ2_USE_AVX2 1
#include <immintrin.h>
#else
#define XENO_FITQ2_USE_AVX2 0
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * 1. Frozen hash constants & 15-code FITQ 2.0 descriptor table
 * ========================================================================= */

static const uint32_t FITQ2_K0[4] = {
    0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u
};
static const uint32_t FITQ2_K1[4] = {
    0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u
};

/* mode_id: 1=Q2, 2=Q3, 3=Q4, 16=U4_V8, 17=V16_TERN, 19=V16_LIN */
typedef struct {
    const char *name;
    int mode_id;
    int V;
    int L;
    int kS_c;
    int f_bits;
    int sc;
    int delta;
    int W;
    float centre;
    uint32_t unit_u32;
} fitq2_code_type;

#define XENO_FITQ2_NUM_CODES 15

static const fitq2_code_type FITQ2_CODE_TYPES[XENO_FITQ2_NUM_CODES] = {
    {"fq0p5",  19, 16, 32,  8, 0, 1, 0,  4,   1.5f, 0x3F40BFF2u},
    {"fq0p75", 17, 16, 32, 12, 0, 1, 0,  6,   1.0f, 0x3FA43882u},
    {"fq1",    16,  8, 32,  8, 0, 1, 0,  8,   7.5f, 0x3E56958Au},
    {"fq1p25",  1,  8, 32, 10, 0, 1, 0, 10,  15.0f, 0x3E18AD25u},
    {"fq1p5",   1,  8, 32, 12, 0, 1, 0, 12,  15.0f, 0x3E19EED5u},
    {"fq1p75",  1,  4, 32,  7, 0, 1, 0, 14,  15.0f, 0x3E24ED9Bu},
    {"fq2",     2,  4, 32,  8, 0, 1, 0, 16,  22.5f, 0x3E004030u},
    {"fq2p5",   2,  4, 32, 10, 0, 1, 0, 20,  22.5f, 0x3E05617Au},
    {"fq3",     1,  4, 32,  8, 1, 1, 8, 24,  19.0f, 0x3E18A01Cu},
    {"fq3p5",   1,  4, 24,  6, 2, 1, 4, 28,  21.0f, 0x3E14F4B8u},
    {"fq4",     2,  4, 32,  8, 2, 1, 4, 32,  28.5f, 0x3DF62ACFu},
    {"fq4p5",   2,  4, 32, 10, 2, 1, 4, 36,  28.5f, 0x3DFCE181u},
    {"fq5",     2,  4, 32,  8, 3, 4, 7, 40, 114.5f, 0x3D073D59u},
    {"fq5p5",   2,  4, 24,  6, 4, 3, 4, 44,  97.5f, 0x3D1DDC2Bu},
    {"fq6",     3,  4, 32,  8, 4, 3, 4, 48, 120.0f, 0x3D116618u},
};

static inline float fitq2_u32_to_f32(uint32_t b) {
    float f;
    memcpy(&f, &b, 4);
    return f;
}

static inline uint32_t fitq2_f32_to_u32(float f) {
    uint32_t b;
    memcpy(&b, &f, 4);
    return b;
}

static inline const fitq2_code_type *fitq2_code_by_name(const char *name) {
    if (!name) return NULL;
    for (int i = 0; i < XENO_FITQ2_NUM_CODES; i++) {
        if (strcmp(FITQ2_CODE_TYPES[i].name, name) == 0) {
            return &FITQ2_CODE_TYPES[i];
        }
    }
    return NULL;
}

static inline int fitq2_needs_signed_xor(const fitq2_code_type *c) {
    return (c && c->centre >= 64.0f) ? 1 : 0;
}

static inline void fitq2_ring_word_counts(const fitq2_code_type *c, int n_steps, int *w_c, int *w_f) {
    *w_c = (n_steps * c->kS_c + 31) / 32;
    if (c->f_bits == 0) *w_f = 0;
    else if (c->f_bits == 1) *w_f = (n_steps + 7) / 8;
    else if (c->f_bits == 2) *w_f = n_steps / 4;
    else if (c->f_bits == 3) *w_f = (3 * n_steps + 7) / 8;
    else *w_f = n_steps / 2;
}

static inline int fitq2_row_words(const fitq2_code_type *c, int d) {
    int nfull = d / 256;
    int rem = d % 256;
    int total = nfull * c->W;
    if (rem > 0) {
        int wc = 0, wf = 0;
        fitq2_ring_word_counts(c, rem / c->V, &wc, &wf);
        total += wc + wf;
    }
    return total;
}

static inline int fitq2_check_pad_bits(const fitq2_code_type *c, const uint32_t *w, int ring_vals) {
    if (!c || !w) return -1;
    if (ring_vals <= 0 || ring_vals > 256 || (ring_vals % 32) != 0) return -1;
    if (c->V == 16 && (ring_vals % 64) != 0) return -1;
    int n_steps = ring_vals / c->V;
    if (n_steps * c->kS_c < c->L) return -1;
    if ((n_steps % 4) != 0) return -1;
    int wc = 0, wf = 0;
    fitq2_ring_word_counts(c, n_steps, &wc, &wf);
    int cpad = 32 * wc - n_steps * c->kS_c;
    if (cpad > 0 && (w[wc - 1] & ((1u << cpad) - 1u)) != 0u) return -2;
    if (c->f_bits == 1 && (n_steps % 8) == 4) {
        if ((w[wc + wf - 1] & 0xF0F0F0F0u) != 0u) return -3;
    } else if (c->f_bits == 3 && (n_steps % 8) == 4) {
        if (((w[wc + wf - 2] | w[wc + wf - 1]) & 0xC0C0C0C0u) != 0u) return -3;
    }
    return 0;
}

/* =========================================================================
 * 2. Normative C99 scalar decoders (FORMAT.md §2.1 & §3)
 * ========================================================================= */

static inline uint32_t fitq2_get_bit_msb(const uint32_t *w, int bit_pos) {
    return (w[bit_pos >> 5] >> (31 - (bit_pos & 31))) & 1u;
}

static inline uint32_t fitq2_coarse_eval_scalar(const fitq2_code_type *c, uint32_t st, int ph, int q) {
    uint32_t A = st * FITQ2_K0[ph & 3];
    uint32_t B = st * FITQ2_K1[ph & 3];
    if (c->mode_id == 1) {
        uint32_t X = (q == 0) ? A : B;
        return X - 15u * ((X >> 4) & 0x0F0F0F0Fu);
    } else if (c->mode_id == 2) {
        return (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B & 0x0F0F0F0Fu);
    } else if (c->mode_id == 3) {
        return (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B - 15u * ((B >> 4) & 0x0F0F0F0Fu));
    } else if (c->mode_id == 16) {
        return (q == 0) ? (A & 0x0F0F0F0Fu) : ((A >> 4) & 0x0F0F0F0Fu);
    } else if (c->mode_id == 17) {
        uint32_t S = A - ((A >> 1) & 0x55555555u);
        return (S >> (2 * q)) & 0x03030303u;
    } else if (c->mode_id == 19) {
        return (A >> (2 * q)) & 0x03030303u;
    }
    return 0u;
}

static inline void fitq2_decode_ring_ref(
    const fitq2_code_type *c,
    const uint32_t *w,
    int ring_vals,
    uint8_t *out_q
) {
    int n_steps = ring_vals / c->V;
    int wc = 0, wf = 0;
    fitq2_ring_word_counts(c, n_steps, &wc, &wf);
    int B = n_steps * c->kS_c;

    uint32_t fw[64];
    memset(fw, 0, sizeof(fw));
    if (c->f_bits > 0) {
        const uint32_t *pw = w + wc;
        if (c->f_bits == 1) {
            int ng = n_steps / 8, rem = n_steps % 8;
            for (int g = 0; g < ng; g++) {
                uint32_t u = pw[g];
                for (int s = 0; s < 8; s++) fw[8 * g + s] = (u >> s) & 0x01010101u;
            }
            if (rem == 4) {
                uint32_t u = pw[ng];
                for (int s = 0; s < 4; s++) fw[8 * ng + s] = (u >> s) & 0x01010101u;
            }
        } else if (c->f_bits == 2) {
            for (int g = 0; g < n_steps / 4; g++) {
                uint32_t u = pw[g];
                for (int s = 0; s < 4; s++) fw[4 * g + s] = (u >> (2 * s)) & 0x03030303u;
            }
        } else if (c->f_bits == 3) {
            int ng = n_steps / 8, rem = n_steps % 8;
            for (int g = 0; g < ng; g++) {
                uint32_t u0 = pw[3 * g + 0], u1 = pw[3 * g + 1], u2 = pw[3 * g + 2];
                fw[8 * g + 0] = u0 & 0x07070707u;
                fw[8 * g + 1] = (u0 >> 3) & 0x07070707u;
                fw[8 * g + 2] = u1 & 0x07070707u;
                fw[8 * g + 3] = (u1 >> 3) & 0x07070707u;
                fw[8 * g + 4] = u2 & 0x07070707u;
                fw[8 * g + 5] = (u2 >> 3) & 0x07070707u;
                fw[8 * g + 6] = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
                fw[8 * g + 7] = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
            }
            if (rem == 4) {
                uint32_t u0 = pw[3 * ng + 0], u1 = pw[3 * ng + 1];
                fw[8 * ng + 0] = u0 & 0x07070707u;
                fw[8 * ng + 1] = (u0 >> 3) & 0x07070707u;
                fw[8 * ng + 2] = u1 & 0x07070707u;
                fw[8 * ng + 3] = (u1 >> 3) & 0x07070707u;
            }
        } else if (c->f_bits == 4) {
            for (int g = 0; g < n_steps / 2; g++) {
                uint32_t u = pw[g];
                fw[2 * g + 0] = u & 0x0F0F0F0Fu;
                fw[2 * g + 1] = (u >> 4) & 0x0F0F0F0Fu;
            }
        }
    }

    for (int t = 0; t < n_steps; t++) {
        int end_bit = (t + 1) * c->kS_c;
        uint32_t st = 0;
        for (int i = 0; i < c->L; i++) {
            int pos = (end_bit - c->L + i) % B;
            if (pos < 0) pos += B;
            st = (st << 1) | fitq2_get_bit_msb(w, pos);
        }
        int ph = t & 3;
        int nq = c->V / 4;
        for (int q = 0; q < nq; q++) {
            uint32_t cw = fitq2_coarse_eval_scalar(c, st, ph, q);
            for (int e = 0; e < 4; e++) {
                int v = 4 * q + e;
                uint32_t cv = (cw >> (8 * e)) & 0xFFu;
                uint32_t fv = (c->f_bits > 0 && v < 4) ? ((fw[t] >> (8 * v)) & 0xFFu) : 0u;
                out_q[t * c->V + v] = (uint8_t)((uint32_t)c->sc * cv + (uint32_t)c->delta * fv);
            }
        }
    }
}

static inline void fitq2_decode_tile_ref(const fitq2_code_type *c, const uint32_t *w, uint8_t q[256]) {
    fitq2_decode_ring_ref(c, w, 256, q);
}

static inline void fitq2_decode_packed_row_ref(
    const fitq2_code_type *c,
    const uint32_t *row_w,
    int d,
    uint8_t *out_q
) {
    int nfull = d / 256;
    int rem = d % 256;
    for (int p = 0; p < nfull; p++) {
        fitq2_decode_ring_ref(c, row_w + (size_t)p * c->W, 256, out_q + (size_t)p * 256);
    }
    if (rem > 0) {
        fitq2_decode_ring_ref(c, row_w + (size_t)nfull * c->W, rem, out_q + (size_t)nfull * 256);
    }
}

static inline float fitq2_packed_weight_f32(const fitq2_code_type *c, uint8_t q, float unit, float s_row) {
    return (((float)q - c->centre) * unit) * s_row;
}

/* =========================================================================
 * 3. Fast AVX2 SWAR tile decoder for ALL 15 FITQ 2.0 codes
 * ========================================================================= */

#if XENO_FITQ2_USE_AVX2

static inline void fitq2_prep_bytes_avx2(const uint32_t *w, int wc, uint8_t *cb) {
    int nb = wc * 4;
    for (int i = 0; i < wc; i++) {
        uint32_t v = w[i];
        cb[3 + 4 * i + 0] = (uint8_t)(v >> 24);
        cb[3 + 4 * i + 1] = (uint8_t)(v >> 16);
        cb[3 + 4 * i + 2] = (uint8_t)(v >> 8);
        cb[3 + 4 * i + 3] = (uint8_t)(v);
    }
    /* Circular wrap: 3 bytes before start, 8 bytes after end for safe 16B loads. */
    cb[0] = cb[3 + nb - 3];
    cb[1] = cb[3 + nb - 2];
    cb[2] = cb[3 + nb - 1];
    for (int i = 0; i < 8; i++) {
        cb[3 + nb + i] = cb[3 + (i % nb)];
    }
}

static inline void fitq2_prep_bytes16_avx2(const uint32_t w[16], uint8_t cb[75]) {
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
    for (int i = 0; i < 8; i++) cb[67 + i] = cb[3 + i];
}

static inline __m256i fitq2_load8_win_byte_avx2(const uint8_t *p) {
    const __m256i win_shuf = _mm256_setr_epi8(
        3, 2, 1, 0,  4, 3, 2, 1,  5, 4, 3, 2,  6, 5, 4, 3,
        7, 6, 5, 4,  8, 7, 6, 5,  9, 8, 7, 6,  10, 9, 8, 7
    );
    __m128i s = _mm_loadu_si128((const __m128i *)p);
    return _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(s), win_shuf);
}

/* Helper for non-byte-aligned circular coarse streams (B = 32 * W_c exact, L in {24, 32}). */
static inline uint32_t fitq2_win_pair(const uint32_t *wb, int e_adj, int L, uint32_t maskL) {
    int start = e_adj - L;
    int wi = start >> 5;
    int bo = start & 31;
    uint64_t pair = ((uint64_t)wb[wi] << 32) | (uint64_t)wb[wi + 1];
    return (uint32_t)((pair >> (64 - bo - L)) & maskL);
}

static inline __m256i fitq2_load8_win_bits_avx2(const uint32_t *wb, int t0, int kS_c, int L, uint32_t maskL) {
    int e0 = (t0 + 1) * kS_c + 32;
    return _mm256_setr_epi32(
        (int)fitq2_win_pair(wb, e0 + 0 * kS_c, L, maskL),
        (int)fitq2_win_pair(wb, e0 + 1 * kS_c, L, maskL),
        (int)fitq2_win_pair(wb, e0 + 2 * kS_c, L, maskL),
        (int)fitq2_win_pair(wb, e0 + 3 * kS_c, L, maskL),
        (int)fitq2_win_pair(wb, e0 + 4 * kS_c, L, maskL),
        (int)fitq2_win_pair(wb, e0 + 5 * kS_c, L, maskL),
        (int)fitq2_win_pair(wb, e0 + 6 * kS_c, L, maskL),
        (int)fitq2_win_pair(wb, e0 + 7 * kS_c, L, maskL)
    );
}

static inline __m256i fitq2_k0_vec(void) {
    return _mm256_setr_epi32(
        (int)0xA4B0A0D3u, (int)0x56A38BFBu, (int)0x67BC822Du, (int)0xED744423u,
        (int)0xA4B0A0D3u, (int)0x56A38BFBu, (int)0x67BC822Du, (int)0xED744423u
    );
}

static inline __m256i fitq2_k1_vec(void) {
    return _mm256_setr_epi32(
        (int)0xCA260199u, (int)0xE0A3BAE7u, (int)0x30541CA5u, (int)0x6764AA37u,
        (int)0xCA260199u, (int)0xE0A3BAE7u, (int)0x30541CA5u, (int)0x6764AA37u
    );
}

static inline __m256i fitq2_q2_from_x_avx2(__m256i X) {
    const __m256i m0F = _mm256_set1_epi32(0x0F0F0F0F);
    return _mm256_add_epi32(_mm256_and_si256(X, m0F), _mm256_and_si256(_mm256_srli_epi32(X, 4), m0F));
}

static inline __m256i fitq2_q3_vec_avx2(__m256i x) {
    const __m256i m0F = _mm256_set1_epi32(0x0F0F0F0F);
    __m256i A = _mm256_mullo_epi32(x, fitq2_k0_vec());
    __m256i B = _mm256_mullo_epi32(x, fitq2_k1_vec());
    __m256i c = _mm256_add_epi32(_mm256_and_si256(A, m0F), _mm256_and_si256(_mm256_srli_epi32(A, 4), m0F));
    return _mm256_add_epi32(c, _mm256_and_si256(B, m0F));
}

static inline __m256i fitq2_q4_vec_avx2(__m256i x) {
    __m256i A = _mm256_mullo_epi32(x, fitq2_k0_vec());
    __m256i B = _mm256_mullo_epi32(x, fitq2_k1_vec());
    return _mm256_add_epi32(fitq2_q2_from_x_avx2(A), fitq2_q2_from_x_avx2(B));
}

/* Store 8 steps of V=16 (4 quad u32 words per step) -> 128 contiguous bytes. */
static inline void fitq2_store_v16_8steps_avx2(
    uint8_t *dst, __m256i cw0, __m256i cw1, __m256i cw2, __m256i cw3
) {
    __m256i t01_lo = _mm256_unpacklo_epi32(cw0, cw1);
    __m256i t23_lo = _mm256_unpacklo_epi32(cw2, cw3);
    __m256i t01_hi = _mm256_unpackhi_epi32(cw0, cw1);
    __m256i t23_hi = _mm256_unpackhi_epi32(cw2, cw3);
    __m256i s04 = _mm256_unpacklo_epi64(t01_lo, t23_lo);
    __m256i s15 = _mm256_unpackhi_epi64(t01_lo, t23_lo);
    __m256i s26 = _mm256_unpacklo_epi64(t01_hi, t23_hi);
    __m256i s37 = _mm256_unpackhi_epi64(t01_hi, t23_hi);
    _mm256_storeu_si256((__m256i *)(dst + 0),  _mm256_permute2x128_si256(s04, s15, 0x20));
    _mm256_storeu_si256((__m256i *)(dst + 32), _mm256_permute2x128_si256(s26, s37, 0x20));
    _mm256_storeu_si256((__m256i *)(dst + 64), _mm256_permute2x128_si256(s04, s15, 0x31));
    _mm256_storeu_si256((__m256i *)(dst + 96), _mm256_permute2x128_si256(s26, s37, 0x31));
}

/* Store 8 steps of V=8 (2 quad u32 words per step) -> 64 contiguous bytes. */
static inline void fitq2_store_v8_8steps_avx2(uint8_t *dst, __m256i cw0, __m256i cw1) {
    __m256i lo = _mm256_unpacklo_epi32(cw0, cw1);
    __m256i hi = _mm256_unpackhi_epi32(cw0, cw1);
    _mm256_storeu_si256((__m256i *)(dst + 0),  _mm256_permute2x128_si256(lo, hi, 0x20));
    _mm256_storeu_si256((__m256i *)(dst + 32), _mm256_permute2x128_si256(lo, hi, 0x31));
}

/* Planar fine extractors (8 steps = 32 bytes per call). */
static inline __m256i fitq2_fine1_8_avx2(const uint32_t *wf, int k) {
    const __m256i sh = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i m1 = _mm256_set1_epi32(0x01010101);
    return _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)wf[k]), sh), m1);
}

static inline __m256i fitq2_fine2_8_avx2(const uint32_t *wf, int k) {
    const __m256i sh = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
    const __m256i m3 = _mm256_set1_epi32(0x03030303);
    __m256i u = _mm256_setr_epi32(
        (int)wf[2 * k], (int)wf[2 * k], (int)wf[2 * k], (int)wf[2 * k],
        (int)wf[2 * k + 1], (int)wf[2 * k + 1], (int)wf[2 * k + 1], (int)wf[2 * k + 1]
    );
    return _mm256_and_si256(_mm256_srlv_epi32(u, sh), m3);
}

static inline __m256i fitq2_fine3_8_avx2(const uint32_t *wf, int k) {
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

static inline __m256i fitq2_fine4_8_avx2(const uint32_t *wf, int k) {
    const __m256i sh = _mm256_setr_epi32(0, 4, 0, 4, 0, 4, 0, 4);
    const __m256i mF = _mm256_set1_epi32(0x0F0F0F0F);
    __m128i raw = _mm_loadu_si128((const __m128i *)(wf + (k << 2)));
    __m256i dup = _mm256_permutevar8x32_epi32(
        _mm256_castsi128_si256(raw),
        _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3)
    );
    return _mm256_and_si256(_mm256_srlv_epi32(dup, sh), mF);
}

static inline void fitq2_decode_fq0p5_tile_avx2(const uint32_t w[4], uint8_t q[256]) {
    uint8_t cb[27];
    fitq2_prep_bytes_avx2(w, 4, cb);
    const __m256i m03 = _mm256_set1_epi32(0x03030303);
    const __m256i k0 = fitq2_k0_vec();
    for (int k = 0; k < 2; k++) {
        __m256i A = _mm256_mullo_epi32(fitq2_load8_win_byte_avx2(cb + (k << 3)), k0);
        fitq2_store_v16_8steps_avx2(
            q + (k << 7),
            _mm256_and_si256(A, m03),
            _mm256_and_si256(_mm256_srli_epi32(A, 2), m03),
            _mm256_and_si256(_mm256_srli_epi32(A, 4), m03),
            _mm256_and_si256(_mm256_srli_epi32(A, 6), m03)
        );
    }
}

static inline void fitq2_decode_fq0p75_tile_avx2(const uint32_t w[6], uint8_t q[256]) {
    uint32_t wb[8];
    wb[0] = w[5];
    memcpy(wb + 1, w, 6 * sizeof(uint32_t));
    wb[7] = w[0];
    const __m256i m03 = _mm256_set1_epi32(0x03030303);
    const __m256i m55 = _mm256_set1_epi32(0x55555555);
    const __m256i k0 = fitq2_k0_vec();
    for (int k = 0; k < 2; k++) {
        __m256i x = fitq2_load8_win_bits_avx2(wb, k << 3, 12, 32, 0xFFFFFFFFu);
        __m256i A = _mm256_mullo_epi32(x, k0);
        __m256i S = _mm256_sub_epi32(A, _mm256_and_si256(_mm256_srli_epi32(A, 1), m55));
        fitq2_store_v16_8steps_avx2(
            q + (k << 7),
            _mm256_and_si256(S, m03),
            _mm256_and_si256(_mm256_srli_epi32(S, 2), m03),
            _mm256_and_si256(_mm256_srli_epi32(S, 4), m03),
            _mm256_and_si256(_mm256_srli_epi32(S, 6), m03)
        );
    }
}

static inline void fitq2_decode_fq1_tile_avx2(const uint32_t w[8], uint8_t q[256]) {
    uint8_t cb[43];
    fitq2_prep_bytes_avx2(w, 8, cb);
    const __m256i m0F = _mm256_set1_epi32(0x0F0F0F0F);
    const __m256i k0 = fitq2_k0_vec();
    for (int k = 0; k < 4; k++) {
        __m256i A = _mm256_mullo_epi32(fitq2_load8_win_byte_avx2(cb + (k << 3)), k0);
        fitq2_store_v8_8steps_avx2(
            q + (k << 6),
            _mm256_and_si256(A, m0F),
            _mm256_and_si256(_mm256_srli_epi32(A, 4), m0F)
        );
    }
}

static inline void fitq2_decode_fq1p25_tile_avx2(const uint32_t w[10], uint8_t q[256]) {
    uint32_t wb[12];
    wb[0] = w[9];
    memcpy(wb + 1, w, 10 * sizeof(uint32_t));
    wb[11] = w[0];
    const __m256i k0 = fitq2_k0_vec(), k1 = fitq2_k1_vec();
    for (int k = 0; k < 4; k++) {
        __m256i x = fitq2_load8_win_bits_avx2(wb, k << 3, 10, 32, 0xFFFFFFFFu);
        fitq2_store_v8_8steps_avx2(
            q + (k << 6),
            fitq2_q2_from_x_avx2(_mm256_mullo_epi32(x, k0)),
            fitq2_q2_from_x_avx2(_mm256_mullo_epi32(x, k1))
        );
    }
}

static inline void fitq2_decode_fq1p5_tile_avx2(const uint32_t w[12], uint8_t q[256]) {
    uint32_t wb[14];
    wb[0] = w[11];
    memcpy(wb + 1, w, 12 * sizeof(uint32_t));
    wb[13] = w[0];
    const __m256i k0 = fitq2_k0_vec(), k1 = fitq2_k1_vec();
    for (int k = 0; k < 4; k++) {
        __m256i x = fitq2_load8_win_bits_avx2(wb, k << 3, 12, 32, 0xFFFFFFFFu);
        fitq2_store_v8_8steps_avx2(
            q + (k << 6),
            fitq2_q2_from_x_avx2(_mm256_mullo_epi32(x, k0)),
            fitq2_q2_from_x_avx2(_mm256_mullo_epi32(x, k1))
        );
    }
}

static inline void fitq2_decode_fq1p75_tile_avx2(const uint32_t w[14], uint8_t q[256]) {
    uint32_t wb[16];
    wb[0] = w[13];
    memcpy(wb + 1, w, 14 * sizeof(uint32_t));
    wb[15] = w[0];
    const __m256i k0 = fitq2_k0_vec();
    for (int k = 0; k < 8; k++) {
        __m256i x = fitq2_load8_win_bits_avx2(wb, k << 3, 7, 32, 0xFFFFFFFFu);
        _mm256_storeu_si256((__m256i *)(q + (k << 5)), fitq2_q2_from_x_avx2(_mm256_mullo_epi32(x, k0)));
    }
}

static inline void fitq2_decode_fq2_tile_avx2(const uint32_t w[16], uint8_t q[256]) {
    uint8_t cb[75];
    fitq2_prep_bytes16_avx2(w, cb);
    for (int k = 0; k < 8; k++) {
        _mm256_storeu_si256((__m256i *)(q + (k << 5)), fitq2_q3_vec_avx2(fitq2_load8_win_byte_avx2(cb + (k << 3))));
    }
}

static inline void fitq2_decode_fq2p5_tile_avx2(const uint32_t w[20], uint8_t q[256]) {
    uint32_t wb[22];
    wb[0] = w[19];
    memcpy(wb + 1, w, 20 * sizeof(uint32_t));
    wb[21] = w[0];
    for (int k = 0; k < 8; k++) {
        __m256i x = fitq2_load8_win_bits_avx2(wb, k << 3, 10, 32, 0xFFFFFFFFu);
        _mm256_storeu_si256((__m256i *)(q + (k << 5)), fitq2_q3_vec_avx2(x));
    }
}

static inline void fitq2_decode_fq3_tile_avx2(const uint32_t w[24], uint8_t q[256]) {
    uint8_t cb[75];
    fitq2_prep_bytes16_avx2(w, cb);
    const uint32_t *wf = w + 16;
    const __m256i k0 = fitq2_k0_vec();
    for (int k = 0; k < 8; k++) {
        __m256i cv = fitq2_q2_from_x_avx2(_mm256_mullo_epi32(fitq2_load8_win_byte_avx2(cb + (k << 3)), k0));
        __m256i fv = fitq2_fine1_8_avx2(wf, k);
        /* sc=1, delta=8 -> cv + (fv << 3), max 38, no cross-byte carry */
        _mm256_storeu_si256((__m256i *)(q + (k << 5)), _mm256_add_epi32(cv, _mm256_slli_epi32(fv, 3)));
    }
}

static inline void fitq2_decode_fq3p5_tile_avx2(const uint32_t w[28], uint8_t q[256]) {
    uint32_t wb[14];
    wb[0] = w[11];
    memcpy(wb + 1, w, 12 * sizeof(uint32_t));
    wb[13] = w[0];
    const uint32_t *wf = w + 12;
    const __m256i k0 = fitq2_k0_vec();
    for (int k = 0; k < 8; k++) {
        __m256i x = fitq2_load8_win_bits_avx2(wb, k << 3, 6, 24, 0x00FFFFFFu);
        __m256i cv = fitq2_q2_from_x_avx2(_mm256_mullo_epi32(x, k0));
        __m256i fv = fitq2_fine2_8_avx2(wf, k);
        /* sc=1, delta=4 -> cv + (fv << 2), max 42, no carry */
        _mm256_storeu_si256((__m256i *)(q + (k << 5)), _mm256_add_epi32(cv, _mm256_slli_epi32(fv, 2)));
    }
}

static inline void fitq2_decode_fq4_tile_avx2(const uint32_t w[32], uint8_t q[256]) {
    uint8_t cb[75];
    fitq2_prep_bytes16_avx2(w, cb);
    const uint32_t *wf = w + 16;
    for (int k = 0; k < 8; k++) {
        __m256i cv = fitq2_q3_vec_avx2(fitq2_load8_win_byte_avx2(cb + (k << 3)));
        __m256i fv = fitq2_fine2_8_avx2(wf, k);
        /* sc=1, delta=4 -> cv + (fv << 2), max 57, no carry */
        _mm256_storeu_si256((__m256i *)(q + (k << 5)), _mm256_add_epi32(cv, _mm256_slli_epi32(fv, 2)));
    }
}

static inline void fitq2_decode_fq4p5_tile_avx2(const uint32_t w[36], uint8_t q[256]) {
    uint32_t wb[22];
    wb[0] = w[19];
    memcpy(wb + 1, w, 20 * sizeof(uint32_t));
    wb[21] = w[0];
    const uint32_t *wf = w + 20;
    for (int k = 0; k < 8; k++) {
        __m256i x = fitq2_load8_win_bits_avx2(wb, k << 3, 10, 32, 0xFFFFFFFFu);
        __m256i cv = fitq2_q3_vec_avx2(x);
        __m256i fv = fitq2_fine2_8_avx2(wf, k);
        _mm256_storeu_si256((__m256i *)(q + (k << 5)), _mm256_add_epi32(cv, _mm256_slli_epi32(fv, 2)));
    }
}

static inline void fitq2_decode_fq5_tile_avx2(const uint32_t w[40], uint8_t q[256]) {
    uint8_t cb[75];
    fitq2_prep_bytes16_avx2(w, cb);
    const uint32_t *wf = w + 16;
    for (int k = 0; k < 8; k++) {
        __m256i cv = fitq2_q3_vec_avx2(fitq2_load8_win_byte_avx2(cb + (k << 3)));
        __m256i fv = fitq2_fine3_8_avx2(wf, k);
        /* sc=4, delta=7 -> (cv << 2) + (fv << 3) - fv, max 229, no carry/borrow */
        __m256i r = _mm256_add_epi32(_mm256_slli_epi32(cv, 2),
                                     _mm256_sub_epi32(_mm256_slli_epi32(fv, 3), fv));
        _mm256_storeu_si256((__m256i *)(q + (k << 5)), r);
    }
}

static inline void fitq2_decode_fq5p5_tile_avx2(const uint32_t w[44], uint8_t q[256]) {
    uint32_t wb[14];
    wb[0] = w[11];
    memcpy(wb + 1, w, 12 * sizeof(uint32_t));
    wb[13] = w[0];
    const uint32_t *wf = w + 12;
    for (int k = 0; k < 8; k++) {
        __m256i x = fitq2_load8_win_bits_avx2(wb, k << 3, 6, 24, 0x00FFFFFFu);
        __m256i cv = fitq2_q3_vec_avx2(x);
        __m256i fv = fitq2_fine4_8_avx2(wf, k);
        /* sc=3, delta=4 -> cv + (cv << 1) + (fv << 2), max 195, no carry */
        __m256i r = _mm256_add_epi32(_mm256_add_epi32(cv, _mm256_slli_epi32(cv, 1)),
                                     _mm256_slli_epi32(fv, 2));
        _mm256_storeu_si256((__m256i *)(q + (k << 5)), r);
    }
}

static inline void fitq2_decode_fq6_tile_avx2(const uint32_t w[48], uint8_t q[256]) {
    uint8_t cb[75];
    fitq2_prep_bytes16_avx2(w, cb);
    const uint32_t *wf = w + 16;
    for (int k = 0; k < 8; k++) {
        __m256i cv = fitq2_q4_vec_avx2(fitq2_load8_win_byte_avx2(cb + (k << 3)));
        __m256i fv = fitq2_fine4_8_avx2(wf, k);
        /* sc=3, delta=4 -> cv + (cv << 1) + (fv << 2), max 240, no carry */
        __m256i r = _mm256_add_epi32(_mm256_add_epi32(cv, _mm256_slli_epi32(cv, 1)),
                                     _mm256_slli_epi32(fv, 2));
        _mm256_storeu_si256((__m256i *)(q + (k << 5)), r);
    }
}

static inline void fitq2_decode_tile_avx2(const fitq2_code_type *c, const uint32_t *w, uint8_t q[256]) {
    switch (c->W) {
        case  4: fitq2_decode_fq0p5_tile_avx2(w, q);  break;
        case  6: fitq2_decode_fq0p75_tile_avx2(w, q); break;
        case  8: fitq2_decode_fq1_tile_avx2(w, q);    break;
        case 10: fitq2_decode_fq1p25_tile_avx2(w, q); break;
        case 12: fitq2_decode_fq1p5_tile_avx2(w, q);  break;
        case 14: fitq2_decode_fq1p75_tile_avx2(w, q); break;
        case 16: fitq2_decode_fq2_tile_avx2(w, q);    break;
        case 20: fitq2_decode_fq2p5_tile_avx2(w, q);  break;
        case 24: fitq2_decode_fq3_tile_avx2(w, q);    break;
        case 28: fitq2_decode_fq3p5_tile_avx2(w, q);  break;
        case 32: fitq2_decode_fq4_tile_avx2(w, q);    break;
        case 36: fitq2_decode_fq4p5_tile_avx2(w, q);  break;
        case 40: fitq2_decode_fq5_tile_avx2(w, q);    break;
        case 44: fitq2_decode_fq5p5_tile_avx2(w, q);  break;
        case 48: fitq2_decode_fq6_tile_avx2(w, q);    break;
        default: fitq2_decode_tile_ref(c, w, q);      break;
    }
}

static inline int32_t fitq2_hsum256_i32(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

#else /* !XENO_FITQ2_USE_AVX2 */

static inline void fitq2_decode_tile_avx2(const fitq2_code_type *c, const uint32_t *w, uint8_t q[256]) {
    fitq2_decode_tile_ref(c, w, q);
}

#endif /* XENO_FITQ2_USE_AVX2 */

/* =========================================================================
 * 4. Normative block-128 dynamic A8 quantization & FP64 Hadamard FWHT
 * ========================================================================= */

static inline int fitq2_mul_size(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > SIZE_MAX / a) return -1;
    *out = a * b;
    return 0;
}

static inline float fitq2_roundeven_f32(float x) {
    if (!isfinite(x)) return x;
    double d = (double)x;
    double f = floor(d);
    double diff = d - f;
    if (diff < 0.5) return (float)f;
    if (diff > 0.5) return (float)(f + 1.0);
    double h = f * 0.5;
    return (floor(h) == h) ? (float)f : (float)(f + 1.0);
}

static inline int fitq2_effective_a8_block(int K, int a8_block_size) {
    if (K <= 0) return 0;
    if (a8_block_size <= 0) return K;
    if ((a8_block_size & (a8_block_size - 1)) != 0) return 0;
    int lowbit = K & -K; /* largest power-of-two divisor of K */
    int b = (a8_block_size < lowbit) ? a8_block_size : lowbit;
    return (b > 0 && (K % b) == 0) ? b : 0;
}

static inline int fitq2_quantize_a8_blocks(
    const float *x,
    int K,
    int block_size,
    int8_t *a_out,
    float *scale_out,
    int32_t *sum_out
) {
    if (!x || !a_out || !scale_out || K <= 0) return -1;
    int b_a8 = fitq2_effective_a8_block(K, block_size);
    if (b_a8 <= 0 || (K % b_a8) != 0) return -1;
    int n_blocks = K / b_a8;
    for (int b = 0; b < n_blocks; b++) {
        int b0 = b * b_a8;
        float amax = 0.0f;
        for (int i = 0; i < b_a8; i++) {
            float xi = x[b0 + i];
            if (!isfinite(xi)) return -1;
            float v = fabsf(xi);
            if (v > amax) amax = v;
        }
        if (amax < 1e-8f) amax = 1e-8f;
        float s_inv = 127.0f / amax;
        scale_out[b] = amax / 127.0f;
        int32_t sm = 0;
        for (int i = 0; i < b_a8; i++) {
            float r = fitq2_roundeven_f32(x[b0 + i] * s_inv);
            if (!isfinite(r)) r = (x[b0 + i] < 0.0f) ? -127.0f : 127.0f;
            if (r < -127.0f) r = -127.0f;
            if (r > 127.0f) r = 127.0f;
            int8_t qv = (int8_t)((int)r);
            a_out[b0 + i] = qv;
            sm += (int32_t)qv;
        }
        if (sum_out) sum_out[b] = sm;
    }
    return 0;
}

static inline int fitq2_quantize_a8_block128(
    const float *x,
    int K,
    int8_t *a_out,
    float *scale_out,
    int32_t *sum_out
) {
    return fitq2_quantize_a8_blocks(x, K, 128, a_out, scale_out, sum_out);
}

static inline void fitq2_apply_signs_f64(double *buf, int n, const uint32_t *sign_words) {
    if (!sign_words) return;
    for (int i = 0; i < n; i++) {
        if ((sign_words[i >> 5] >> (i & 31)) & 1u) {
            buf[i] = -buf[i];
        }
    }
}

/* Normalized Sylvester Walsh-Hadamard transform along blocks of size `block` (FP64). */
static inline int fitq2_fwht_f64(double *buf, int n, int block) {
    if (!buf || n < 0 || block < 0) return -1;
    if (block <= 1) return 0;
    if ((block & (block - 1)) != 0 || block > n || (n % block) != 0) return -1;
    double inv_sqrt = 1.0 / sqrt((double)block);
    for (int base = 0; base < n; base += block) {
        double *xb = buf + base;
        for (int h = 1; h < block; h <<= 1) {
            int step = h << 1;
            for (int i = 0; i < block; i += step) {
                for (int j = 0; j < h; j++) {
                    double a = xb[i + j];
                    double b = xb[i + j + h];
                    xb[i + j] = a + b;
                    xb[i + j + h] = a - b;
                }
            }
        }
        for (int i = 0; i < block; i++) xb[i] *= inv_sqrt;
    }
    return 0;
}

/* =========================================================================
 * 5. Direct-INT8 input_major ([K/16, N/16, W]) fused GEMV, plain8 & E2E
 * ========================================================================= */

static inline int fitq2_linear_a8_ref(
    const fitq2_code_type *c,
    const uint32_t *streams_in_major,
    float unit,
    const float *s_row,
    const int8_t *xq,
    const float *xscale,
    const int32_t *xsum,
    int M, int K, int N,
    int block_size,
    float *y_rot,
    int32_t *dot_u8_out
) {
    if (!c || !streams_in_major || !s_row || !xq || !xscale || !y_rot) return -1;
    if (M <= 0 || K <= 0 || N <= 0 || (K & 15) || (N & 15)) return -1;
    int b_a8 = fitq2_effective_a8_block(K, block_size);
    if (b_a8 <= 0 || (b_a8 & 15) || (K % b_a8) != 0) return -1;
    int n_blocks = K / b_a8;
    int n_ti = N >> 4;
    int tiles_per_blk = b_a8 >> 4;
    int W = c->W;

    uint8_t tile[256];
    for (int m = 0; m < M; m++) {
        const int8_t *xm = xq + (size_t)m * K;
        const float *scm = xscale + (size_t)m * n_blocks;
        double weighted_sum_a = 0.0;
        for (int b = 0; b < n_blocks; b++) {
            int32_t sa = 0;
            if (xsum) {
                sa = xsum[(size_t)m * n_blocks + b];
            } else {
                int b0 = b * b_a8;
                for (int i = 0; i < b_a8; i++) sa += (int32_t)xm[b0 + i];
            }
            weighted_sum_a += (double)sa * (double)scm[b];
        }
        float *ym = y_rot + (size_t)m * N;
        for (int ti = 0; ti < n_ti; ti++) {
            int row_base = ti << 4;
            double weighted_acc[16];
            for (int r = 0; r < 16; r++) weighted_acc[r] = 0.0;
            for (int b = 0; b < n_blocks; b++) {
                int tj0 = b * tiles_per_blk;
                int32_t bdot[16];
                memset(bdot, 0, sizeof(bdot));
                for (int lt = 0; lt < tiles_per_blk; lt++) {
                    int tj = tj0 + lt;
                    const uint32_t *wt = streams_in_major + ((size_t)tj * n_ti + ti) * W;
                    fitq2_decode_tile_ref(c, wt, tile);
                    const int8_t *xt = xm + (tj << 4);
                    for (int r = 0; r < 16; r++) {
                        int32_t s = 0;
                        const uint8_t *tr = tile + (r << 4);
                        for (int col = 0; col < 16; col++) s += (int32_t)tr[col] * (int32_t)xt[col];
                        bdot[r] += s;
                    }
                }
                double sc = (double)scm[b];
                for (int r = 0; r < 16; r++) {
                    if (dot_u8_out) {
                        dot_u8_out[((size_t)m * N + row_base + r) * n_blocks + b] = bdot[r];
                    }
                    weighted_acc[r] += (double)bdot[r] * sc;
                }
            }
            for (int r = 0; r < 16; r++) {
                double val = (double)s_row[row_base + r] * (double)unit *
                             (weighted_acc[r] - (double)c->centre * weighted_sum_a);
                ym[row_base + r] = (float)val;
            }
        }
    }
    return 0;
}

static inline int fitq2_linear_a8_avx2(
    const fitq2_code_type *c,
    const uint32_t *streams_in_major,
    float unit,
    const float *s_row,
    const int8_t *xq,
    const float *xscale,
    const int32_t *xsum,
    int M, int K, int N,
    int block_size,
    float *y_rot,
    int32_t *dot_u8_out
) {
#if !XENO_FITQ2_USE_AVX2
    return fitq2_linear_a8_ref(
        c, streams_in_major, unit, s_row, xq, xscale, xsum,
        M, K, N, block_size, y_rot, dot_u8_out
    );
#else
    if (!c || !streams_in_major || !s_row || !xq || !xscale || !y_rot) return -1;
    if (M <= 0 || K <= 0 || N <= 0 || (K & 15) || (N & 15)) return -1;
    int b_a8 = fitq2_effective_a8_block(K, block_size);
    if (b_a8 <= 0 || (b_a8 & 15) || (K % b_a8) != 0) return -1;
    const int tiles_per_blk = b_a8 >> 4;
    if (b_a8 == 16 || (tiles_per_blk & 1) != 0 || (b_a8 & 31) != 0) {
        return fitq2_linear_a8_ref(
            c, streams_in_major, unit, s_row, xq, xscale, xsum,
            M, K, N, block_size, y_rot, dot_u8_out
        );
    }

    const int n_blocks = K / b_a8;
    const int n_ti = N >> 4;
    const int W = c->W;
    const int use_xor = fitq2_needs_signed_xor(c);
    const double eff_centre = use_xor ? ((double)c->centre - 128.0) : (double)c->centre;
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i xmask80 = _mm256_set1_epi8((char)0x80);

    size_t ws_bytes = 0u, xs_elems = 0u, xs_bytes = 0u;
    if (fitq2_mul_size((size_t)M, sizeof(double), &ws_bytes) != 0 ||
        fitq2_mul_size((size_t)M, (size_t)n_blocks, &xs_elems) != 0 ||
        fitq2_mul_size(xs_elems, sizeof(int32_t), &xs_bytes) != 0) {
        return -2;
    }
    double *weighted_sum_a = (double *)malloc(ws_bytes);
    int32_t *xsum_local = NULL;
    if (!weighted_sum_a) return -2;
    if (!xsum) {
        xsum_local = (int32_t *)malloc(xs_bytes);
        if (!xsum_local) { free(weighted_sum_a); return -2; }
    }
    const int32_t *xs_ptr = xsum ? xsum : xsum_local;
    for (int m = 0; m < M; m++) {
        const int8_t *xm = xq + (size_t)m * K;
        const float *scm = xscale + (size_t)m * n_blocks;
        double ws = 0.0;
        for (int b = 0; b < n_blocks; b++) {
            int32_t sa;
            if (xsum) {
                sa = xsum[(size_t)m * n_blocks + b];
            } else {
                sa = 0;
                int b0 = b * b_a8;
                for (int i = 0; i < b_a8; i++) sa += (int32_t)xm[b0 + i];
                xsum_local[(size_t)m * n_blocks + b] = sa;
            }
            ws += (double)sa * (double)scm[b];
        }
        weighted_sum_a[m] = ws;
    }

    uint8_t tileA[256];
    uint8_t tileB[256];

    if (M == 1) {
        const int8_t *xm = xq;
        const float *scm = xscale;
        for (int ti = 0; ti < n_ti; ti++) {
            const int row_base = ti << 4;
            double weighted_acc[16];
            for (int r = 0; r < 16; r++) weighted_acc[r] = 0.0;
            for (int b = 0; b < n_blocks; b++) {
                int tj0 = b * tiles_per_blk;
                __m256i acc[16];
                for (int r = 0; r < 16; r++) acc[r] = _mm256_setzero_si256();
                for (int lt = 0; lt < tiles_per_blk; lt += 2) {
                    int tj = tj0 + lt;
                    const uint32_t *wA = streams_in_major + ((size_t)tj * n_ti + ti) * W;
                    const uint32_t *wB = streams_in_major + ((size_t)(tj + 1) * n_ti + ti) * W;
                    fitq2_decode_tile_avx2(c, wA, tileA);
                    fitq2_decode_tile_avx2(c, wB, tileB);
                    __m256i xv = _mm256_loadu_si256((const __m256i *)(xm + (tj << 4)));
                    for (int r = 0; r < 16; r++) {
                        __m128i lo = _mm_loadu_si128((const __m128i *)(tileA + (r << 4)));
                        __m128i hi = _mm_loadu_si128((const __m128i *)(tileB + (r << 4)));
                        __m256i wv = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
                        __m256i prod;
                        if (use_xor) {
                            /* Zero-saturation s8*s8 for q in [0..255], a in [-127..127]. */
                            __m256i qs = _mm256_xor_si256(wv, xmask80);
                            __m256i au = _mm256_abs_epi8(qs);
                            __m256i xs = _mm256_sign_epi8(xv, qs);
                            prod = _mm256_maddubs_epi16(au, xs);
                        } else {
                            /* q <= 57, a in [-127..127] => max pair sum 14,478 <= 32,767. */
                            prod = _mm256_maddubs_epi16(wv, xv);
                        }
                        acc[r] = _mm256_add_epi32(acc[r], _mm256_madd_epi16(prod, ones));
                    }
                }
                double sc = (double)scm[b];
                int32_t sa = xs_ptr[b];
                for (int r = 0; r < 16; r++) {
                    int32_t d = fitq2_hsum256_i32(acc[r]);
                    if (dot_u8_out) {
                        dot_u8_out[((size_t)row_base + r) * n_blocks + b] = use_xor ? (d + 128 * sa) : d;
                    }
                    weighted_acc[r] += (double)d * sc;
                }
            }
            for (int r = 0; r < 16; r++) {
                y_rot[row_base + r] = (float)(
                    (double)s_row[row_base + r] * (double)unit *
                    (weighted_acc[r] - eff_centre * weighted_sum_a[0])
                );
            }
        }
    } else {
        /* M > 1: decode each (ti, b) [16, b_a8] strip once and reuse across all M tokens. */
        size_t strip_bytes = 0u, wacc_elems = 0u, wacc_bytes = 0u;
        if (fitq2_mul_size(16u, (size_t)b_a8, &strip_bytes) != 0 ||
            fitq2_mul_size((size_t)M, 16u, &wacc_elems) != 0 ||
            fitq2_mul_size(wacc_elems, sizeof(double), &wacc_bytes) != 0) {
            free(xsum_local);
            free(weighted_sum_a);
            return -2;
        }
        uint8_t *strip = (uint8_t *)malloc(strip_bytes);
        double *wacc = (double *)malloc(wacc_bytes);
        if (!strip || !wacc) {
            free(strip);
            free(wacc);
            free(xsum_local);
            free(weighted_sum_a);
            return -2;
        }
        for (int ti = 0; ti < n_ti; ti++) {
            const int row_base = ti << 4;
            memset(wacc, 0, wacc_bytes);
            for (int b = 0; b < n_blocks; b++) {
                int tj0 = b * tiles_per_blk;
                for (int lt = 0; lt < tiles_per_blk; lt += 2) {
                    int tj = tj0 + lt;
                    const uint32_t *wA = streams_in_major + ((size_t)tj * n_ti + ti) * W;
                    const uint32_t *wB = streams_in_major + ((size_t)(tj + 1) * n_ti + ti) * W;
                    fitq2_decode_tile_avx2(c, wA, tileA);
                    fitq2_decode_tile_avx2(c, wB, tileB);
                    for (int r = 0; r < 16; r++) {
                        uint8_t *dst = strip + (size_t)r * b_a8 + (lt << 4);
                        memcpy(dst, tileA + (r << 4), 16);
                        memcpy(dst + 16, tileB + (r << 4), 16);
                    }
                }
                for (int m = 0; m < M; m++) {
                    const int8_t *xb = xq + (size_t)m * K + b * b_a8;
                    double sc = (double)xscale[(size_t)m * n_blocks + b];
                    int32_t sa = xs_ptr[(size_t)m * n_blocks + b];
                    double *wm = wacc + (size_t)m * 16;
                    for (int r = 0; r < 16; r += 4) {
                        const uint8_t *b0 = strip + (size_t)(r + 0) * b_a8;
                        const uint8_t *b1 = strip + (size_t)(r + 1) * b_a8;
                        const uint8_t *b2 = strip + (size_t)(r + 2) * b_a8;
                        const uint8_t *b3 = strip + (size_t)(r + 3) * b_a8;
                        __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
                        for (int col = 0; col < b_a8; col += 32) {
                            __m256i xv = _mm256_loadu_si256((const __m256i *)(xb + col));
                            __m256i w0 = _mm256_loadu_si256((const __m256i *)(b0 + col));
                            __m256i w1 = _mm256_loadu_si256((const __m256i *)(b1 + col));
                            __m256i w2 = _mm256_loadu_si256((const __m256i *)(b2 + col));
                            __m256i w3 = _mm256_loadu_si256((const __m256i *)(b3 + col));
                            if (use_xor) {
                                __m256i q0 = _mm256_xor_si256(w0, xmask80);
                                __m256i q1 = _mm256_xor_si256(w1, xmask80);
                                __m256i q2 = _mm256_xor_si256(w2, xmask80);
                                __m256i q3 = _mm256_xor_si256(w3, xmask80);
                                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(q0), _mm256_sign_epi8(xv, q0)), ones));
                                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(q1), _mm256_sign_epi8(xv, q1)), ones));
                                a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(q2), _mm256_sign_epi8(xv, q2)), ones));
                                a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(q3), _mm256_sign_epi8(xv, q3)), ones));
                            } else {
                                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(w0, xv), ones));
                                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(w1, xv), ones));
                                a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(w2, xv), ones));
                                a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(w3, xv), ones));
                            }
                        }
                        int32_t ds[4] = {
                            fitq2_hsum256_i32(a0), fitq2_hsum256_i32(a1),
                            fitq2_hsum256_i32(a2), fitq2_hsum256_i32(a3)
                        };
                        for (int k = 0; k < 4; k++) {
                            if (dot_u8_out) {
                                dot_u8_out[((size_t)m * N + row_base + r + k) * n_blocks + b] =
                                    use_xor ? (ds[k] + 128 * sa) : ds[k];
                            }
                            wm[r + k] += (double)ds[k] * sc;
                        }
                    }
                }
            }
            for (int m = 0; m < M; m++) {
                float *ym = y_rot + (size_t)m * N + row_base;
                const double *wm = wacc + (size_t)m * 16;
                for (int r = 0; r < 16; r++) {
                    ym[r] = (float)(
                        (double)s_row[row_base + r] * (double)unit *
                        (wm[r] - eff_centre * weighted_sum_a[m])
                    );
                }
            }
        }
        free(wacc);
        free(strip);
    }

    free(xsum_local);
    free(weighted_sum_a);
    return 0;
#endif /* XENO_FITQ2_USE_AVX2 */
}

static inline int fitq2_plain8_linear_a8_ref(
    const uint8_t *u8,
    const float *s_row,
    const int8_t *xq,
    const float *xscale,
    int M, int K, int N,
    int block_size,
    float *y_rot
) {
    if (!u8 || !s_row || !xq || !xscale || !y_rot) return -1;
    if (M <= 0 || K <= 0 || N <= 0) return -1;
    int b_a8 = fitq2_effective_a8_block(K, block_size);
    if (b_a8 <= 0 || (K % b_a8) != 0) return -1;
    int n_blocks = K / b_a8;
    for (int m = 0; m < M; m++) {
        const int8_t *xm = xq + (size_t)m * K;
        const float *scm = xscale + (size_t)m * n_blocks;
        float *ym = y_rot + (size_t)m * N;
        for (int r = 0; r < N; r++) {
            const uint8_t *wr = u8 + (size_t)r * K;
            double acc = 0.0;
            for (int b = 0; b < n_blocks; b++) {
                int b0 = b * b_a8;
                int32_t d = 0;
                for (int i = 0; i < b_a8; i++) {
                    int8_t q = (int8_t)((int)wr[b0 + i] - 128);
                    d += (int32_t)q * (int32_t)xm[b0 + i];
                }
                acc += (double)d * (double)scm[b];
            }
            ym[r] = (float)((double)s_row[r] * acc);
        }
    }
    return 0;
}

static inline int fitq2_plain8_linear_a8_avx2(
    const uint8_t *u8,
    const float *s_row,
    const int8_t *xq,
    const float *xscale,
    int M, int K, int N,
    int block_size,
    float *y_rot
) {
#if !XENO_FITQ2_USE_AVX2
    return fitq2_plain8_linear_a8_ref(u8, s_row, xq, xscale, M, K, N, block_size, y_rot);
#else
    if (!u8 || !s_row || !xq || !xscale || !y_rot) return -1;
    if (M <= 0 || K <= 0 || N <= 0) return -1;
    int b_a8 = fitq2_effective_a8_block(K, block_size);
    if (b_a8 <= 0 || (K % b_a8) != 0) return -1;
    if ((b_a8 & 31) != 0) {
        return fitq2_plain8_linear_a8_ref(u8, s_row, xq, xscale, M, K, N, block_size, y_rot);
    }
    const int n_blocks = K / b_a8;
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i xmask80 = _mm256_set1_epi8((char)0x80);
    for (int m = 0; m < M; m++) {
        const int8_t *xm = xq + (size_t)m * K;
        const float *scm = xscale + (size_t)m * n_blocks;
        float *ym = y_rot + (size_t)m * N;
        for (int r = 0; r < N; r++) {
            const uint8_t *wr = u8 + (size_t)r * K;
            double acc = 0.0;
            for (int b = 0; b < n_blocks; b++) {
                int b0 = b * b_a8;
                __m256i dv = _mm256_setzero_si256();
                for (int col = 0; col < b_a8; col += 32) {
                    __m256i wv = _mm256_loadu_si256((const __m256i *)(wr + b0 + col));
                    __m256i xv = _mm256_loadu_si256((const __m256i *)(xm + b0 + col));
                    __m256i qs = _mm256_xor_si256(wv, xmask80);
                    __m256i prod = _mm256_maddubs_epi16(_mm256_abs_epi8(qs), _mm256_sign_epi8(xv, qs));
                    dv = _mm256_add_epi32(dv, _mm256_madd_epi16(prod, ones));
                }
                acc += (double)fitq2_hsum256_i32(dv) * (double)scm[b];
            }
            ym[r] = (float)((double)s_row[r] * acc);
        }
    }
    return 0;
#endif
}

/* Full end-to-end rotated forward pass matching FORMAT.md §1.3 & §4 (and vectors_v2/e2e_256x512). */
static inline int fitq2_linear_e2e_f32(
    const fitq2_code_type *c,
    const uint32_t *streams_in_major,
    float unit,
    const float *s_row,
    const uint32_t *sign_in,
    int rot_in,
    const uint32_t *sign_out,
    int rot_out,
    const float *x,
    int M, int K, int N,
    int a8_block_size,
    float *y
) {
    if (!c || !streams_in_major || !s_row || !x || !y) return -1;
    if (M <= 0 || K <= 0 || N <= 0 || (K & 15) || (N & 15)) return -1;
    if (rot_in < 0 || rot_out < 0) return -1;
    if (rot_in > 1 && ((rot_in & (rot_in - 1)) != 0 || rot_in > K || (K % rot_in) != 0)) return -1;
    if (rot_out > 1 && ((rot_out & (rot_out - 1)) != 0 || rot_out > N || (N % rot_out) != 0)) return -1;
    int b_a8 = fitq2_effective_a8_block(K, a8_block_size);
    if (b_a8 <= 0 || (b_a8 & 15) || (K % b_a8) != 0) return -1;
    int n_blocks = K / b_a8;

    size_t mk = 0u, mk_f32 = 0u, mnb = 0u, mnb_f32 = 0u, mnb_i32 = 0u;
    size_t mn = 0u, mn_f32 = 0u, tmp_bytes = 0u;
    int max_dim = (K > N) ? K : N;
    if (fitq2_mul_size((size_t)M, (size_t)K, &mk) != 0 ||
        fitq2_mul_size(mk, sizeof(float), &mk_f32) != 0 ||
        fitq2_mul_size((size_t)M, (size_t)n_blocks, &mnb) != 0 ||
        fitq2_mul_size(mnb, sizeof(float), &mnb_f32) != 0 ||
        fitq2_mul_size(mnb, sizeof(int32_t), &mnb_i32) != 0 ||
        fitq2_mul_size((size_t)M, (size_t)N, &mn) != 0 ||
        fitq2_mul_size(mn, sizeof(float), &mn_f32) != 0 ||
        fitq2_mul_size((size_t)max_dim, sizeof(double), &tmp_bytes) != 0) {
        return -2;
    }

    float *x_rot = (float *)malloc(mk_f32);
    int8_t *xq = (int8_t *)malloc(mk);
    float *xscale = (float *)malloc(mnb_f32);
    int32_t *xsum = (int32_t *)malloc(mnb_i32);
    float *y_rot = (float *)malloc(mn_f32);
    double *tmp = (double *)malloc(tmp_bytes);
    if (!x_rot || !xq || !xscale || !xsum || !y_rot || !tmp) {
        free(x_rot); free(xq); free(xscale); free(xsum); free(y_rot); free(tmp);
        return -2;
    }

    int rc = 0;
    for (int m = 0; m < M; m++) {
        const float *xm = x + (size_t)m * K;
        float *xrm = x_rot + (size_t)m * K;
        if (rot_in > 1) {
            for (int i = 0; i < K; i++) tmp[i] = (double)xm[i];
            fitq2_apply_signs_f64(tmp, K, sign_in);
            if (fitq2_fwht_f64(tmp, K, rot_in) != 0) { rc = -1; break; }
            for (int i = 0; i < K; i++) xrm[i] = (float)tmp[i];
        } else {
            memcpy(xrm, xm, (size_t)K * sizeof(float));
        }
        if (fitq2_quantize_a8_blocks(
                xrm, K, a8_block_size,
                xq + (size_t)m * K,
                xscale + (size_t)m * n_blocks,
                xsum + (size_t)m * n_blocks) != 0) {
            rc = -1;
            break;
        }
    }

    if (rc == 0) {
        rc = fitq2_linear_a8_avx2(
            c, streams_in_major, unit, s_row,
            xq, xscale, xsum, M, K, N, a8_block_size, y_rot, NULL
        );
    }
    if (rc == 0) {
        for (int m = 0; m < M; m++) {
            const float *yrm = y_rot + (size_t)m * N;
            float *ym = y + (size_t)m * N;
            if (rot_out > 1) {
                for (int i = 0; i < N; i++) tmp[i] = (double)yrm[i];
                if (fitq2_fwht_f64(tmp, N, rot_out) != 0) { rc = -1; break; }
                fitq2_apply_signs_f64(tmp, N, sign_out);
                for (int i = 0; i < N; i++) ym[i] = (float)tmp[i];
            } else {
                memcpy(ym, yrm, (size_t)N * sizeof(float));
            }
        }
    }

    free(x_rot); free(xq); free(xscale); free(xsum); free(y_rot); free(tmp);
    return rc;
}

/* =========================================================================
 * 6. Clean-room C99 CPU tail-biting beam Viterbi trellis encoder
 * ========================================================================= */

typedef struct {
    uint32_t state;
    float err;
    int prev;
    uint16_t bits;
} fitq2_beam_node;

static inline void fitq2_set_bit_msb(uint32_t *w, int bit_pos, uint32_t bit) {
    int wi = bit_pos >> 5;
    int sh = 31 - (bit_pos & 31);
    if (bit & 1u) w[wi] |= (1u << sh);
    else w[wi] &= ~(1u << sh);
}

static inline void fitq2_pack_fine_words(
    const fitq2_code_type *c,
    int n_steps,
    const uint8_t *fine_vals, /* [n_steps * 4] */
    uint32_t *wf_out
) {
    int wc = 0, wf = 0;
    fitq2_ring_word_counts(c, n_steps, &wc, &wf);
    if (wf == 0) return;
    memset(wf_out, 0, (size_t)wf * sizeof(uint32_t));
    if (c->f_bits == 1) {
        int ng = n_steps / 8, rem = n_steps % 8;
        for (int g = 0; g < ng; g++) {
            uint32_t u = 0;
            for (int s = 0; s < 8; s++) {
                const uint8_t *fv = fine_vals + (8 * g + s) * 4;
                uint32_t w4 = ((uint32_t)(fv[0] & 1u)) |
                              ((uint32_t)(fv[1] & 1u) << 8) |
                              ((uint32_t)(fv[2] & 1u) << 16) |
                              ((uint32_t)(fv[3] & 1u) << 24);
                u |= (w4 << s);
            }
            wf_out[g] = u;
        }
        if (rem == 4) {
            uint32_t u = 0;
            for (int s = 0; s < 4; s++) {
                const uint8_t *fv = fine_vals + (8 * ng + s) * 4;
                uint32_t w4 = ((uint32_t)(fv[0] & 1u)) |
                              ((uint32_t)(fv[1] & 1u) << 8) |
                              ((uint32_t)(fv[2] & 1u) << 16) |
                              ((uint32_t)(fv[3] & 1u) << 24);
                u |= (w4 << s);
            }
            wf_out[ng] = u;
        }
    } else if (c->f_bits == 2) {
        for (int g = 0; g < n_steps / 4; g++) {
            uint32_t u = 0;
            for (int s = 0; s < 4; s++) {
                const uint8_t *fv = fine_vals + (4 * g + s) * 4;
                uint32_t w4 = ((uint32_t)(fv[0] & 3u)) |
                              ((uint32_t)(fv[1] & 3u) << 8) |
                              ((uint32_t)(fv[2] & 3u) << 16) |
                              ((uint32_t)(fv[3] & 3u) << 24);
                u |= (w4 << (2 * s));
            }
            wf_out[g] = u;
        }
    } else if (c->f_bits == 3) {
        int ng = n_steps / 8, rem = n_steps % 8;
        for (int g = 0; g < ng; g++) {
            uint32_t fw[8];
            for (int s = 0; s < 8; s++) {
                const uint8_t *fv = fine_vals + (8 * g + s) * 4;
                fw[s] = ((uint32_t)(fv[0] & 7u)) |
                        ((uint32_t)(fv[1] & 7u) << 8) |
                        ((uint32_t)(fv[2] & 7u) << 16) |
                        ((uint32_t)(fv[3] & 7u) << 24);
            }
            wf_out[3 * g + 0] = fw[0] | (fw[1] << 3) | ((fw[6] & 0x03030303u) << 6);
            wf_out[3 * g + 1] = fw[2] | (fw[3] << 3) | ((fw[6] & 0x04040404u) << 4) | ((fw[7] & 0x01010101u) << 7);
            wf_out[3 * g + 2] = fw[4] | (fw[5] << 3) | ((fw[7] & 0x06060606u) << 5);
        }
        if (rem == 4) {
            uint32_t fw[4];
            for (int s = 0; s < 4; s++) {
                const uint8_t *fv = fine_vals + (8 * ng + s) * 4;
                fw[s] = ((uint32_t)(fv[0] & 7u)) |
                        ((uint32_t)(fv[1] & 7u) << 8) |
                        ((uint32_t)(fv[2] & 7u) << 16) |
                        ((uint32_t)(fv[3] & 7u) << 24);
            }
            wf_out[3 * ng + 0] = fw[0] | (fw[1] << 3);
            wf_out[3 * ng + 1] = fw[2] | (fw[3] << 3);
        }
    } else if (c->f_bits == 4) {
        for (int g = 0; g < n_steps / 2; g++) {
            const uint8_t *f0 = fine_vals + (2 * g + 0) * 4;
            const uint8_t *f1 = fine_vals + (2 * g + 1) * 4;
            uint32_t w0 = ((uint32_t)(f0[0] & 15u)) |
                          ((uint32_t)(f0[1] & 15u) << 8) |
                          ((uint32_t)(f0[2] & 15u) << 16) |
                          ((uint32_t)(f0[3] & 15u) << 24);
            uint32_t w1 = ((uint32_t)(f1[0] & 15u)) |
                          ((uint32_t)(f1[1] & 15u) << 8) |
                          ((uint32_t)(f1[2] & 15u) << 16) |
                          ((uint32_t)(f1[3] & 15u) << 24);
            wf_out[g] = w0 | (w1 << 4);
        }
    }
}

static inline float fitq2_step_mse(
    const fitq2_code_type *c,
    uint32_t next_s,
    int ph,
    const float *tgt_step,
    uint8_t *best_fine_out /* optional, len 4 */
) {
    float err = 0.0f;
    int nq = c->V / 4;
    int fmax = (c->f_bits > 0) ? ((1 << c->f_bits) - 1) : 0;
    float inv_delta = (c->f_bits > 0) ? (1.0f / (float)c->delta) : 0.0f;
    for (int q = 0; q < nq; q++) {
        uint32_t cw = fitq2_coarse_eval_scalar(c, next_s, ph, q);
        for (int e = 0; e < 4; e++) {
            int v = 4 * q + e;
            float base = (float)(c->sc * (int)((cw >> (8 * e)) & 0xFFu));
            float qval = base;
            if (c->f_bits > 0) {
                float fi = fitq2_roundeven_f32((tgt_step[v] - base) * inv_delta);
                if (!isfinite(fi) || fi < 0.0f) fi = 0.0f;
                if (fi > (float)fmax) fi = (float)fmax;
                if (best_fine_out) best_fine_out[v] = (uint8_t)((int)fi);
                qval = base + (float)c->delta * fi;
            }
            float diff = qval - tgt_step[v];
            err += diff * diff;
        }
    }
    return err;
}

static inline void fitq2_beam_insert(fitq2_beam_node *beam, int *count, int keep, fitq2_beam_node cand) {
    if (!beam || !count || keep <= 0 || isnan(cand.err)) return;
    if (*count < keep) {
        int i = (*count)++;
        while (i > 0 && cand.err < beam[i - 1].err) {
            beam[i] = beam[i - 1];
            i--;
        }
        beam[i] = cand;
        return;
    }
    if (cand.err >= beam[keep - 1].err) return;
    int i = keep - 1;
    while (i > 0 && cand.err < beam[i - 1].err) {
        beam[i] = beam[i - 1];
        i--;
    }
    beam[i] = cand;
}

static inline int fitq2_encode_ring_single(
    const fitq2_code_type *c,
    const float *target,
    int ring_vals,
    int keep,
    uint32_t *out_w,
    float *out_sse
) {
    int n_steps = ring_vals / c->V;
    int B = n_steps * c->kS_c;
    int wc = 0, wf = 0;
    fitq2_ring_word_counts(c, n_steps, &wc, &wf);
    uint32_t maskL = (c->L == 32) ? 0xFFFFFFFFu : ((1u << c->L) - 1u);
    uint32_t n_branch = 1u << c->kS_c;
    int eff_keep = keep;
    if (eff_keep < 1) eff_keep = 1;
    if (c->kS_c >= 12 && eff_keep > 16) eff_keep = 16;

    size_t hist_cap = 0u, cur_bytes = 0u, bits_bytes = 0u, fine_bytes = 0u;
    if (fitq2_mul_size((size_t)n_steps, (size_t)eff_keep, &hist_cap) != 0 ||
        fitq2_mul_size((size_t)eff_keep, sizeof(fitq2_beam_node), &cur_bytes) != 0 ||
        fitq2_mul_size((size_t)n_steps, sizeof(uint16_t), &bits_bytes) != 0 ||
        fitq2_mul_size((size_t)n_steps, 4u, &fine_bytes) != 0) {
        return -2;
    }
    fitq2_beam_node *hist = (fitq2_beam_node *)calloc(hist_cap, sizeof(fitq2_beam_node));
    fitq2_beam_node *cur = (fitq2_beam_node *)malloc(cur_bytes);
    fitq2_beam_node *nxt = (fitq2_beam_node *)malloc(cur_bytes);
    uint16_t *bits_seq = (uint16_t *)malloc(bits_bytes);
    uint8_t *fine_seq = (uint8_t *)malloc(fine_bytes);
    if (!hist || !cur || !nxt || !bits_seq || !fine_seq) {
        free(hist); free(cur); free(nxt); free(bits_seq); free(fine_seq);
        return -2;
    }

    /* Pass 1: unconstrained warmup to choose closing ring-tail state s0. */
    cur[0].state = 0u;
    cur[0].err = 0.0f;
    cur[0].prev = -1;
    cur[0].bits = 0u;
    int n_cur = 1;
    for (int t = 0; t < n_steps; t++) {
        int n_nxt = 0;
        const float *tgt = target + t * c->V;
        int ph = t & 3;
        for (int bi = 0; bi < n_cur; bi++) {
            uint32_t st = cur[bi].state;
            float base_err = cur[bi].err;
            /* Prune worst branch evaluations when n_branch is large by testing full range only for top states. */
            uint32_t stride = 1u;
            if (n_branch > 1024u && bi >= 4) stride = 4u;
            for (uint32_t b = 0; b < n_branch; b += stride) {
                uint32_t ns = ((st << c->kS_c) | b) & maskL;
                float e = base_err + fitq2_step_mse(c, ns, ph, tgt, NULL);
                if (n_nxt < eff_keep || e < nxt[eff_keep - 1].err) {
                    fitq2_beam_node cn = {ns, e, bi, (uint16_t)b};
                    fitq2_beam_insert(nxt, &n_nxt, eff_keep, cn);
                }
            }
        }
        memcpy(cur, nxt, (size_t)n_nxt * sizeof(fitq2_beam_node));
        n_cur = n_nxt;
    }
    uint32_t s0 = cur[0].state;

    /* Pass 2: constrained tail-biting Viterbi starting and closing at s0. */
    cur[0].state = s0;
    cur[0].err = 0.0f;
    cur[0].prev = -1;
    cur[0].bits = 0u;
    n_cur = 1;
    int tail_start = B - c->L;
    for (int t = 0; t < n_steps; t++) {
        int n_nxt = 0;
        const float *tgt = target + t * c->V;
        int ph = t & 3;
        int p0 = t * c->kS_c;
        uint32_t fix_mask = 0u, fix_val = 0u;
        for (int j = 0; j < c->kS_c; j++) {
            int p = p0 + j;
            if (p >= tail_start) {
                uint32_t bit = (s0 >> (B - 1 - p)) & 1u;
                int shift = c->kS_c - 1 - j;
                fix_mask |= (1u << shift);
                fix_val |= (bit << shift);
            }
        }
        uint32_t free_mask = ((1u << c->kS_c) - 1u) & ~fix_mask;
        for (int bi = 0; bi < n_cur; bi++) {
            uint32_t st = cur[bi].state;
            float base_err = cur[bi].err;
            if (fix_mask == 0u) {
                uint32_t stride = (n_branch > 1024u && bi >= 4) ? 4u : 1u;
                for (uint32_t b = 0; b < n_branch; b += stride) {
                    uint32_t ns = ((st << c->kS_c) | b) & maskL;
                    float e = base_err + fitq2_step_mse(c, ns, ph, tgt, NULL);
                    if (n_nxt < eff_keep || e < nxt[eff_keep - 1].err) {
                        fitq2_beam_node cn = {ns, e, bi, (uint16_t)b};
                        fitq2_beam_insert(nxt, &n_nxt, eff_keep, cn);
                    }
                }
            } else if (free_mask == 0u) {
                uint32_t b = fix_val;
                uint32_t ns = ((st << c->kS_c) | b) & maskL;
                float e = base_err + fitq2_step_mse(c, ns, ph, tgt, NULL);
                if (n_nxt < eff_keep || e < nxt[eff_keep - 1].err) {
                    fitq2_beam_node cn = {ns, e, bi, (uint16_t)b};
                    fitq2_beam_insert(nxt, &n_nxt, eff_keep, cn);
                }
            } else {
                /* Enumerate sub-mask bits with fixed high/low positions forced to s0. */
                uint32_t sub = 0u;
                for (;;) {
                    uint32_t b = fix_val | sub;
                    uint32_t ns = ((st << c->kS_c) | b) & maskL;
                    float e = base_err + fitq2_step_mse(c, ns, ph, tgt, NULL);
                    if (n_nxt < eff_keep || e < nxt[eff_keep - 1].err) {
                        fitq2_beam_node cn = {ns, e, bi, (uint16_t)b};
                        fitq2_beam_insert(nxt, &n_nxt, eff_keep, cn);
                    }
                    if (sub == free_mask) break;
                    sub = (sub - free_mask) & free_mask;
                }
            }
        }
        memcpy(hist + (size_t)t * eff_keep, nxt, (size_t)n_nxt * sizeof(fitq2_beam_node));
        memcpy(cur, nxt, (size_t)n_nxt * sizeof(fitq2_beam_node));
        n_cur = n_nxt;
    }

    int idx = 0;
    float best_sse = hist[(size_t)(n_steps - 1) * eff_keep + 0].err;
    for (int t = n_steps - 1; t >= 0; t--) {
        fitq2_beam_node node = hist[(size_t)t * eff_keep + idx];
        bits_seq[t] = node.bits;
        idx = node.prev;
    }

    /* Pack coarse MSB-first bitstream (pad bits remain strictly 0). */
    memset(out_w, 0, (size_t)(wc + wf) * sizeof(uint32_t));
    for (int t = 0; t < n_steps; t++) {
        uint32_t b = bits_seq[t];
        int p0 = t * c->kS_c;
        for (int j = 0; j < c->kS_c; j++) {
            fitq2_set_bit_msb(out_w, p0 + j, (b >> (c->kS_c - 1 - j)) & 1u);
        }
    }

    /* Compute optimal planar fine words on the exact final coarse states. */
    if (c->f_bits > 0) {
        memset(fine_seq, 0, (size_t)n_steps * 4);
        uint32_t st = s0;
        float sse_exact = 0.0f;
        for (int t = 0; t < n_steps; t++) {
            st = ((st << c->kS_c) | bits_seq[t]) & maskL;
            sse_exact += fitq2_step_mse(c, st, t & 3, target + t * c->V, fine_seq + t * 4);
        }
        best_sse = sse_exact;
        fitq2_pack_fine_words(c, n_steps, fine_seq, out_w + wc);
    }

    if (out_sse) *out_sse = best_sse;
    free(hist); free(cur); free(nxt); free(bits_seq); free(fine_seq);
    return 0;
}

/* Cyclic multi-start CPU encoder for any FITQ 2.0 ring (starts in {1, 2, 4}, phase-aligned roll % 4 == 0). */
static inline int fitq2_encode_ring_cpu(
    const fitq2_code_type *c,
    const float *target,
    int ring_vals,
    int keep,
    int starts,
    uint32_t *out_w,
    float *out_mse
) {
    if (!c || !target || !out_w) return -1;
    if (ring_vals <= 0 || ring_vals > 256 || (ring_vals % 32) != 0) return -1;
    if (c->V == 16 && (ring_vals % 64) != 0) return -1;
    int n_steps = ring_vals / c->V;
    if (n_steps * c->kS_c < c->L || (n_steps % 4) != 0) return -1;
    if (starts <= 0) starts = 1;
    if (starts > 4) starts = 4;

    int wc = 0, wf = 0;
    fitq2_ring_word_counts(c, n_steps, &wc, &wf);
    int nw = wc + wf;

    if (starts == 1 || n_steps < 8) {
        float sse = 0.0f;
        int rc = fitq2_encode_ring_single(c, target, ring_vals, keep, out_w, &sse);
        if (rc != 0) return rc;
        if (out_mse) *out_mse = sse / (float)ring_vals;
        return 0;
    }

    uint32_t *cand_w = (uint32_t *)malloc((size_t)nw * sizeof(uint32_t));
    uint32_t *best_w = (uint32_t *)malloc((size_t)nw * sizeof(uint32_t));
    float *rot_tgt = (float *)malloc((size_t)ring_vals * sizeof(float));
    uint8_t *q_rot = (uint8_t *)malloc((size_t)ring_vals);
    if (!cand_w || !best_w || !rot_tgt || !q_rot) {
        free(cand_w); free(best_w); free(rot_tgt); free(q_rot);
        return -2;
    }

    float best_sse = 1e30f;
    int valid_found = 0;
    for (int si = 0; si < starts; si++) {
        int roll_steps = ((si * n_steps) / starts) & ~3; /* phase-aligned roll % 4 == 0 */
        int roll_vals = roll_steps * c->V;
        for (int i = 0; i < ring_vals; i++) {
            rot_tgt[i] = target[(i + roll_vals) % ring_vals];
        }
        float sse = 0.0f;
        int rc = fitq2_encode_ring_single(c, rot_tgt, ring_vals, keep, cand_w, &sse);
        if (rc != 0) {
            free(cand_w); free(best_w); free(rot_tgt); free(q_rot);
            return rc;
        }
        if (roll_steps == 0) {
            if (!valid_found || sse < best_sse) {
                best_sse = sse;
                memcpy(best_w, cand_w, (size_t)nw * sizeof(uint32_t));
                valid_found = 1;
            }
        } else {
            /* Un-roll coarse bits & fine words back to original phase 0. */
            uint32_t *un_w = (uint32_t *)calloc((size_t)nw, sizeof(uint32_t));
            uint8_t *fine_tmp = (uint8_t *)calloc((size_t)n_steps * 4, 1);
            if (!un_w || !fine_tmp) {
                free(un_w); free(fine_tmp);
                free(cand_w); free(best_w); free(rot_tgt); free(q_rot);
                return -2;
            }
            int B = n_steps * c->kS_c;
            int shift_bits = roll_steps * c->kS_c;
            for (int p = 0; p < B; p++) {
                int dst_p = (p + shift_bits) % B;
                fitq2_set_bit_msb(un_w, dst_p, fitq2_get_bit_msb(cand_w, p));
            }
            if (c->f_bits > 0) {
                const uint32_t *pw = cand_w + wc;
                uint32_t fw_rot[64];
                memset(fw_rot, 0, sizeof(fw_rot));
                if (c->f_bits == 1) {
                    int ng = n_steps / 8, rem = n_steps % 8;
                    for (int g = 0; g < ng; g++)
                        for (int s = 0; s < 8; s++) fw_rot[8 * g + s] = (pw[g] >> s) & 0x01010101u;
                    if (rem == 4)
                        for (int s = 0; s < 4; s++) fw_rot[8 * ng + s] = (pw[ng] >> s) & 0x01010101u;
                } else if (c->f_bits == 2) {
                    for (int g = 0; g < n_steps / 4; g++)
                        for (int s = 0; s < 4; s++) fw_rot[4 * g + s] = (pw[g] >> (2 * s)) & 0x03030303u;
                } else if (c->f_bits == 3) {
                    int ng = n_steps / 8, rem = n_steps % 8;
                    for (int g = 0; g < ng; g++) {
                        uint32_t u0 = pw[3 * g + 0], u1 = pw[3 * g + 1], u2 = pw[3 * g + 2];
                        fw_rot[8 * g + 0] = u0 & 0x07070707u;
                        fw_rot[8 * g + 1] = (u0 >> 3) & 0x07070707u;
                        fw_rot[8 * g + 2] = u1 & 0x07070707u;
                        fw_rot[8 * g + 3] = (u1 >> 3) & 0x07070707u;
                        fw_rot[8 * g + 4] = u2 & 0x07070707u;
                        fw_rot[8 * g + 5] = (u2 >> 3) & 0x07070707u;
                        fw_rot[8 * g + 6] = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
                        fw_rot[8 * g + 7] = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
                    }
                    if (rem == 4) {
                        uint32_t u0 = pw[3 * ng + 0], u1 = pw[3 * ng + 1];
                        fw_rot[8 * ng + 0] = u0 & 0x07070707u;
                        fw_rot[8 * ng + 1] = (u0 >> 3) & 0x07070707u;
                        fw_rot[8 * ng + 2] = u1 & 0x07070707u;
                        fw_rot[8 * ng + 3] = (u1 >> 3) & 0x07070707u;
                    }
                } else if (c->f_bits == 4) {
                    for (int g = 0; g < n_steps / 2; g++) {
                        fw_rot[2 * g + 0] = pw[g] & 0x0F0F0F0Fu;
                        fw_rot[2 * g + 1] = (pw[g] >> 4) & 0x0F0F0F0Fu;
                    }
                }
                for (int t = 0; t < n_steps; t++) {
                    int dt = (t + roll_steps) % n_steps;
                    uint32_t w4 = fw_rot[t];
                    fine_tmp[dt * 4 + 0] = (uint8_t)(w4 & 0xFFu);
                    fine_tmp[dt * 4 + 1] = (uint8_t)((w4 >> 8) & 0xFFu);
                    fine_tmp[dt * 4 + 2] = (uint8_t)((w4 >> 16) & 0xFFu);
                    fine_tmp[dt * 4 + 3] = (uint8_t)((w4 >> 24) & 0xFFu);
                }
                fitq2_pack_fine_words(c, n_steps, fine_tmp, un_w + wc);
            }
            if (fitq2_check_pad_bits(c, un_w, ring_vals) == 0) {
                fitq2_decode_ring_ref(c, un_w, ring_vals, q_rot);
                float sse_check = 0.0f;
                for (int i = 0; i < ring_vals; i++) {
                    float d = (float)q_rot[i] - target[i];
                    sse_check += d * d;
                }
                if (!valid_found || sse_check < best_sse) {
                    best_sse = sse_check;
                    memcpy(best_w, un_w, (size_t)nw * sizeof(uint32_t));
                    valid_found = 1;
                }
            }
            free(un_w);
            free(fine_tmp);
        }
    }

    memcpy(out_w, best_w, (size_t)nw * sizeof(uint32_t));
    if (out_mse) *out_mse = best_sse / (float)ring_vals;
    free(cand_w); free(best_w); free(rot_tgt); free(q_rot);
    return valid_found ? 0 : -3;
}

static inline int fitq2_encode_tile_cpu(
    const fitq2_code_type *c,
    const float target[256],
    int keep,
    int starts,
    uint32_t *out_w,
    float *out_mse
) {
    return fitq2_encode_ring_cpu(c, target, 256, keep, starts, out_w, out_mse);
}

#ifdef __cplusplus
}
#endif

#endif /* XENO_FITQ2_H */
