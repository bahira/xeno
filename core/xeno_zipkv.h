/*
 * core/xeno_zipkv.h — Clean-Room Lossless KV Compression, Two-Size Slab Manager
 *                     & Fused Nibble-12b Decode Attention (Header-Only C99)
 *
 * SPDX-License-Identifier: MIT
 *
 * Clean-room C99 designs inspired by:
 *   1. SplitZip (arXiv:2605.01708): offline-calibrated top-15 BF16 (4-bit code)
 *      and top-7 FP8 E5M2/E4M3 (3-bit code) lossless exponent coders with sparse
 *      escape streams (zero online histogramming on encode/decode).
 *   2. AdaCode (EMNLP 2026): minimal-cost contiguous k-bit exponent window
 *      selector (k in {2,3,4,5}) with sparse escape stream.
 *   3. ZipFusion (arXiv:2610.33719): two-size slab KV cache manager with elastic
 *      cross-layer borrowing (zero external fragmentation) and fused on-the-fly
 *      Nibble-12b decode attention (online softmax, zero full-KV writeback).
 *
 * Every codec is strictly bit-exact (memcmp == 0 on all uint16/uint8 bit patterns,
 * including NaN payloads, +/-Inf, -0.0, and subnormals).
 *
 * Pure C99 (-Wall -Wextra -Werror -std=c99 -DNDEBUG -ffp-contract=off safe),
 * portable Win32 / Linux / macOS / FTLC, AVX2 + scalar fallback, zero external deps.
 */

#ifndef XENO_ZIPKV_H
#define XENO_ZIPKV_H

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__) && !defined(XENO_FORCE_SCALAR)
#include <immintrin.h>
#define XENO_ZIPKV_USE_AVX2 1
#else
#define XENO_ZIPKV_USE_AVX2 0
#endif

#if defined(__cplusplus)
extern "C" {
#endif

/* ============================================================================
 * 0. Bit-Exact BF16 & LSB-First Bitstream Helpers
 * ========================================================================== */

static inline float xeno_zipkv_bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline void xeno_zipkv_bitpack(const uint8_t *vals, size_t n, uint32_t k, uint8_t *out) {
    size_t out_bytes = (n * (size_t)k + 7u) >> 3;
    if (out_bytes == 0u) return;
    memset(out, 0, out_bytes);
    uint32_t acc = 0u;
    uint32_t nbits = 0u;
    size_t pos = 0u;
    uint32_t mask = (1u << k) - 1u;
    for (size_t i = 0u; i < n; ++i) {
        acc |= ((uint32_t)vals[i] & mask) << nbits;
        nbits += k;
        while (nbits >= 8u) {
            out[pos++] = (uint8_t)(acc & 0xFFu);
            acc >>= 8;
            nbits -= 8u;
        }
    }
    if (nbits > 0u) {
        out[pos] = (uint8_t)(acc & 0xFFu);
    }
}

static inline void xeno_zipkv_bitunpack(const uint8_t *src, size_t n, uint32_t k, uint8_t *out) {
    uint32_t acc = 0u;
    uint32_t nbits = 0u;
    size_t pos = 0u;
    size_t src_bytes = (n * (size_t)k + 7u) >> 3;
    uint32_t mask = (1u << k) - 1u;
    for (size_t i = 0u; i < n; ++i) {
        while (nbits < k && pos < src_bytes) {
            acc |= ((uint32_t)src[pos++]) << nbits;
            nbits += 8u;
        }
        out[i] = (uint8_t)(acc & mask);
        acc >>= k;
        nbits -= k;
    }
}

static inline size_t xeno_zipkv_packed_bytes(size_t n, uint32_t k) {
    return (n * (size_t)k + 7u) >> 3;
}

/* ============================================================================
 * 1. SplitZip Offline-Calibrated BF16 Codec (4-bit Top-15 + Escape=0xF)
 * ========================================================================== */

#define XENO_SPLITZIP_BF16_ESC 15u

typedef struct XenoSplitZipBf16Codebook {
    uint8_t exp_to_code[256]; /* 0..14 for frequent exponents, 15 = escape */
    uint8_t code_to_exp[16];  /* exponent for codes 0..14 */
} XenoSplitZipBf16Codebook;

static inline void xeno_splitzip_bf16_calibrate(
    const uint16_t *samples,
    size_t n,
    XenoSplitZipBf16Codebook *cb
) {
    uint64_t hist[256];
    uint8_t used[256];
    memset(hist, 0, sizeof(hist));
    memset(used, 0, sizeof(used));
    memset(cb->exp_to_code, XENO_SPLITZIP_BF16_ESC, sizeof(cb->exp_to_code));
    memset(cb->code_to_exp, 0, sizeof(cb->code_to_exp));

    for (size_t i = 0u; i < n; ++i) {
        uint8_t e = (uint8_t)((samples[i] >> 7) & 0xFFu);
        hist[e]++;
    }
    for (uint32_t code = 0u; code < XENO_SPLITZIP_BF16_ESC; ++code) {
        uint64_t best_cnt = 0u;
        int best_e = -1;
        for (int e = 0; e < 256; ++e) {
            if (!used[e] && hist[e] > best_cnt) {
                best_cnt = hist[e];
                best_e = e;
            }
        }
        if (best_e < 0) {
            for (int e = 0; e < 256; ++e) {
                if (!used[e]) {
                    best_e = e;
                    break;
                }
            }
        }
        if (best_e >= 0) {
            used[best_e] = 1u;
            cb->exp_to_code[best_e] = (uint8_t)code;
            cb->code_to_exp[code] = (uint8_t)best_e;
        }
    }
}

/* Returns 0 on success, -1 if esc_cap is too small (still writes required count to *esc_count_out). */
static inline int xeno_splitzip_bf16_encode(
    const uint16_t *in,
    size_t n,
    const XenoSplitZipBf16Codebook *cb,
    uint8_t *codes_out,     /* size >= (n + 1) / 2 */
    uint8_t *sm_out,        /* size >= n */
    uint32_t *esc_pos_out,  /* size >= esc_cap */
    uint8_t *esc_exp_out,   /* size >= esc_cap */
    size_t esc_cap,
    size_t *esc_count_out
) {
    if (!cb || !esc_count_out) return -1;
    if (n > 0u && (!in || !codes_out || !sm_out)) return -1;

    size_t esc = 0u;
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        uint16_t u0 = in[i + 0u];
        uint16_t u1 = in[i + 1u];
        uint16_t u2 = in[i + 2u];
        uint16_t u3 = in[i + 3u];
        uint16_t u4 = in[i + 4u];
        uint16_t u5 = in[i + 5u];
        uint16_t u6 = in[i + 6u];
        uint16_t u7 = in[i + 7u];

        uint8_t e0 = (uint8_t)((u0 >> 7) & 0xFFu);
        uint8_t e1 = (uint8_t)((u1 >> 7) & 0xFFu);
        uint8_t e2 = (uint8_t)((u2 >> 7) & 0xFFu);
        uint8_t e3 = (uint8_t)((u3 >> 7) & 0xFFu);
        uint8_t e4 = (uint8_t)((u4 >> 7) & 0xFFu);
        uint8_t e5 = (uint8_t)((u5 >> 7) & 0xFFu);
        uint8_t e6 = (uint8_t)((u6 >> 7) & 0xFFu);
        uint8_t e7 = (uint8_t)((u7 >> 7) & 0xFFu);

        uint8_t c0 = cb->exp_to_code[e0];
        uint8_t c1 = cb->exp_to_code[e1];
        uint8_t c2 = cb->exp_to_code[e2];
        uint8_t c3 = cb->exp_to_code[e3];
        uint8_t c4 = cb->exp_to_code[e4];
        uint8_t c5 = cb->exp_to_code[e5];
        uint8_t c6 = cb->exp_to_code[e6];
        uint8_t c7 = cb->exp_to_code[e7];

        size_t cj = i >> 1;
        codes_out[cj + 0u] = (uint8_t)((c0 & 0x0Fu) | ((c1 & 0x0Fu) << 4));
        codes_out[cj + 1u] = (uint8_t)((c2 & 0x0Fu) | ((c3 & 0x0Fu) << 4));
        codes_out[cj + 2u] = (uint8_t)((c4 & 0x0Fu) | ((c5 & 0x0Fu) << 4));
        codes_out[cj + 3u] = (uint8_t)((c6 & 0x0Fu) | ((c7 & 0x0Fu) << 4));

        sm_out[i + 0u] = (uint8_t)(((u0 >> 8) & 0x80u) | (u0 & 0x7Fu));
        sm_out[i + 1u] = (uint8_t)(((u1 >> 8) & 0x80u) | (u1 & 0x7Fu));
        sm_out[i + 2u] = (uint8_t)(((u2 >> 8) & 0x80u) | (u2 & 0x7Fu));
        sm_out[i + 3u] = (uint8_t)(((u3 >> 8) & 0x80u) | (u3 & 0x7Fu));
        sm_out[i + 4u] = (uint8_t)(((u4 >> 8) & 0x80u) | (u4 & 0x7Fu));
        sm_out[i + 5u] = (uint8_t)(((u5 >> 8) & 0x80u) | (u5 & 0x7Fu));
        sm_out[i + 6u] = (uint8_t)(((u6 >> 8) & 0x80u) | (u6 & 0x7Fu));
        sm_out[i + 7u] = (uint8_t)(((u7 >> 8) & 0x80u) | (u7 & 0x7Fu));

        if (((c0 == XENO_SPLITZIP_BF16_ESC) | (c1 == XENO_SPLITZIP_BF16_ESC) |
             (c2 == XENO_SPLITZIP_BF16_ESC) | (c3 == XENO_SPLITZIP_BF16_ESC) |
             (c4 == XENO_SPLITZIP_BF16_ESC) | (c5 == XENO_SPLITZIP_BF16_ESC) |
             (c6 == XENO_SPLITZIP_BF16_ESC) | (c7 == XENO_SPLITZIP_BF16_ESC)) != 0) {
            const uint8_t cs[8] = {c0, c1, c2, c3, c4, c5, c6, c7};
            const uint8_t es[8] = {e0, e1, e2, e3, e4, e5, e6, e7};
            for (size_t t = 0u; t < 8u; ++t) {
                if (cs[t] == XENO_SPLITZIP_BF16_ESC) {
                    if (esc < esc_cap && esc_pos_out && esc_exp_out) {
                        esc_pos_out[esc] = (uint32_t)(i + t);
                        esc_exp_out[esc] = es[t];
                    }
                    ++esc;
                }
            }
        }
    }
    for (; i + 2u <= n; i += 2u) {
        uint16_t u0 = in[i];
        uint16_t u1 = in[i + 1u];
        uint8_t e0 = (uint8_t)((u0 >> 7) & 0xFFu);
        uint8_t e1 = (uint8_t)((u1 >> 7) & 0xFFu);
        uint8_t c0 = cb->exp_to_code[e0];
        uint8_t c1 = cb->exp_to_code[e1];
        codes_out[i >> 1] = (uint8_t)((c0 & 0x0Fu) | ((c1 & 0x0Fu) << 4));
        sm_out[i] = (uint8_t)(((u0 >> 8) & 0x80u) | (u0 & 0x7Fu));
        sm_out[i + 1u] = (uint8_t)(((u1 >> 8) & 0x80u) | (u1 & 0x7Fu));
        if (c0 == XENO_SPLITZIP_BF16_ESC) {
            if (esc < esc_cap && esc_pos_out && esc_exp_out) {
                esc_pos_out[esc] = (uint32_t)i;
                esc_exp_out[esc] = e0;
            }
            ++esc;
        }
        if (c1 == XENO_SPLITZIP_BF16_ESC) {
            if (esc < esc_cap && esc_pos_out && esc_exp_out) {
                esc_pos_out[esc] = (uint32_t)(i + 1u);
                esc_exp_out[esc] = e1;
            }
            ++esc;
        }
    }
    if (i < n) {
        uint16_t u = in[i];
        uint8_t e = (uint8_t)((u >> 7) & 0xFFu);
        uint8_t c = cb->exp_to_code[e];
        codes_out[i >> 1] = (uint8_t)(c & 0x0Fu);
        sm_out[i] = (uint8_t)(((u >> 8) & 0x80u) | (u & 0x7Fu));
        if (c == XENO_SPLITZIP_BF16_ESC) {
            if (esc < esc_cap && esc_pos_out && esc_exp_out) {
                esc_pos_out[esc] = (uint32_t)i;
                esc_exp_out[esc] = e;
            }
            ++esc;
        }
    }
    *esc_count_out = esc;
    return (esc <= esc_cap) ? 0 : -1;
}

static inline int xeno_splitzip_bf16_decode(
    const uint8_t *codes,
    const uint8_t *sm,
    const uint32_t *esc_pos,
    const uint8_t *esc_exp,
    size_t esc_count,
    const XenoSplitZipBf16Codebook *cb,
    size_t n,
    uint16_t *out
) {
    if (!cb) return -1;
    if (n > 0u && (!codes || !sm || !out)) return -1;
    if (esc_count > 0u && (!esc_pos || !esc_exp)) return -1;

    size_t i = 0u;
#if XENO_ZIPKV_USE_AVX2
    const __m128i v_lut128 = _mm_loadu_si128((const __m128i *)cb->code_to_exp);
    const __m256i v_lut = _mm256_broadcastsi128_si256(v_lut128);
    const __m128i v_0f_128 = _mm_set1_epi8(0x0F);
    const __m256i v_7f = _mm256_set1_epi8(0x7F);
    const __m256i v_80 = _mm256_set1_epi8((char)0x80);
    for (; i + 32u <= n; i += 32u) {
        __m128i c16 = _mm_loadu_si128((const __m128i *)(codes + (i >> 1)));
        __m128i c_even = _mm_and_si128(c16, v_0f_128);
        __m128i c_odd = _mm_and_si128(_mm_srli_epi16(c16, 4), v_0f_128);
        __m128i c_lo16 = _mm_unpacklo_epi8(c_even, c_odd);
        __m128i c_hi16 = _mm_unpackhi_epi8(c_even, c_odd);
        __m256i c_all32 = _mm256_inserti128_si256(_mm256_castsi128_si256(c_lo16), c_hi16, 1);
        __m256i exp32 = _mm256_shuffle_epi8(v_lut, c_all32);
        __m256i sm32 = _mm256_loadu_si256((const __m256i *)(sm + i));
        __m256i lo_bytes = _mm256_or_si256(
            _mm256_and_si256(sm32, v_7f),
            _mm256_and_si256(_mm256_slli_epi16(exp32, 7), v_80)
        );
        __m256i hi_bytes = _mm256_or_si256(
            _mm256_and_si256(sm32, v_80),
            _mm256_and_si256(_mm256_srli_epi16(exp32, 1), v_7f)
        );
        __m256i u_lo = _mm256_unpacklo_epi8(lo_bytes, hi_bytes);
        __m256i u_hi = _mm256_unpackhi_epi8(lo_bytes, hi_bytes);
        __m256i out0 = _mm256_permute2x128_si256(u_lo, u_hi, 0x20);
        __m256i out1 = _mm256_permute2x128_si256(u_lo, u_hi, 0x31);
        _mm256_storeu_si256((__m256i *)(out + i), out0);
        _mm256_storeu_si256((__m256i *)(out + i + 16u), out1);
    }
#endif
    for (; i + 2u <= n; i += 2u) {
        uint8_t byte = codes[i >> 1];
        uint8_t c0 = (uint8_t)(byte & 0x0Fu);
        uint8_t c1 = (uint8_t)(byte >> 4);
        uint8_t s0 = sm[i];
        uint8_t s1 = sm[i + 1u];
        uint16_t e0 = (uint16_t)cb->code_to_exp[c0];
        uint16_t e1 = (uint16_t)cb->code_to_exp[c1];
        out[i] = (uint16_t)((((uint16_t)(s0 & 0x80u)) << 8) | (e0 << 7) | (s0 & 0x7Fu));
        out[i + 1u] = (uint16_t)((((uint16_t)(s1 & 0x80u)) << 8) | (e1 << 7) | (s1 & 0x7Fu));
    }
    if (i < n) {
        uint8_t c = (uint8_t)(codes[i >> 1] & 0x0Fu);
        uint8_t s = sm[i];
        uint16_t e = (uint16_t)cb->code_to_exp[c];
        out[i] = (uint16_t)((((uint16_t)(s & 0x80u)) << 8) | (e << 7) | (s & 0x7Fu));
    }
    for (size_t k = 0u; k < esc_count; ++k) {
        uint32_t idx = esc_pos[k];
        if ((size_t)idx >= n) return -1;
        out[idx] = (uint16_t)((out[idx] & 0x807Fu) | (((uint16_t)esc_exp[k]) << 7));
    }
    return 0;
}

/* ============================================================================
 * 2. SplitZip FP8 Codec (E5M2: 6-bit dense, E4M3: 7-bit dense, + Escape)
 * ========================================================================== */

#define XENO_FP8_E5M2 0u
#define XENO_FP8_E4M3 1u
#define XENO_SPLITZIP_FP8_ESC 7u

typedef struct XenoSplitZipFp8Codebook {
    uint32_t fmt;             /* XENO_FP8_E5M2 or XENO_FP8_E4M3 */
    uint8_t exp_to_code[32];  /* 0..6 for top-7 exponents, 7 = escape */
    uint8_t code_to_exp[8];   /* exponent value for codes 0..6 */
} XenoSplitZipFp8Codebook;

static inline uint8_t xeno_fp8_get_exp(uint8_t b, uint32_t fmt) {
    if (fmt == XENO_FP8_E5M2) return (uint8_t)((b >> 2) & 0x1Fu);
    return (uint8_t)((b >> 3) & 0x0Fu);
}

static inline uint8_t xeno_fp8_get_sm(uint8_t b, uint32_t fmt) {
    if (fmt == XENO_FP8_E5M2) return (uint8_t)(((b >> 5) & 0x04u) | (b & 0x03u));
    return (uint8_t)(((b >> 4) & 0x08u) | (b & 0x07u));
}

static inline uint8_t xeno_fp8_pack_raw(uint8_t exp, uint8_t sm, uint32_t fmt) {
    if (fmt == XENO_FP8_E5M2) {
        return (uint8_t)(((sm & 0x04u) << 5) | ((exp & 0x1Fu) << 2) | (sm & 0x03u));
    }
    return (uint8_t)(((sm & 0x08u) << 4) | ((exp & 0x0Fu) << 3) | (sm & 0x07u));
}

static inline uint32_t xeno_fp8_dense_bits(uint32_t fmt) {
    return (fmt == XENO_FP8_E5M2) ? 6u : 7u;
}

static inline void xeno_splitzip_fp8_calibrate(
    const uint8_t *samples,
    size_t n,
    uint32_t fmt,
    XenoSplitZipFp8Codebook *cb
) {
    uint64_t hist[32];
    uint8_t used[32];
    uint32_t n_exp = (fmt == XENO_FP8_E5M2) ? 32u : 16u;
    memset(hist, 0, sizeof(hist));
    memset(used, 0, sizeof(used));
    cb->fmt = fmt;
    memset(cb->exp_to_code, XENO_SPLITZIP_FP8_ESC, sizeof(cb->exp_to_code));
    memset(cb->code_to_exp, 0, sizeof(cb->code_to_exp));

    for (size_t i = 0u; i < n; ++i) {
        uint8_t e = xeno_fp8_get_exp(samples[i], fmt);
        hist[e]++;
    }
    for (uint32_t code = 0u; code < XENO_SPLITZIP_FP8_ESC; ++code) {
        uint64_t best_cnt = 0u;
        int best_e = -1;
        for (uint32_t e = 0u; e < n_exp; ++e) {
            if (!used[e] && hist[e] > best_cnt) {
                best_cnt = hist[e];
                best_e = (int)e;
            }
        }
        if (best_e < 0) {
            for (uint32_t e = 0u; e < n_exp; ++e) {
                if (!used[e]) {
                    best_e = (int)e;
                    break;
                }
            }
        }
        if (best_e >= 0) {
            used[best_e] = 1u;
            cb->exp_to_code[best_e] = (uint8_t)code;
            cb->code_to_exp[code] = (uint8_t)best_e;
        }
    }
}

static inline int xeno_splitzip_fp8_encode(
    const uint8_t *in,
    size_t n,
    const XenoSplitZipFp8Codebook *cb,
    uint8_t *dense_out,     /* size >= ceil(n * bits / 8), bits = 6 (E5M2) or 7 (E4M3) */
    uint32_t *esc_pos_out,
    uint8_t *esc_raw_out,
    size_t esc_cap,
    size_t *esc_count_out
) {
    if (!cb || !esc_count_out) return -1;
    if (cb->fmt != XENO_FP8_E5M2 && cb->fmt != XENO_FP8_E4M3) return -1;
    if (n > 0u && (!in || !dense_out)) return -1;

    uint32_t k = xeno_fp8_dense_bits(cb->fmt);
    uint32_t sm_bits = (cb->fmt == XENO_FP8_E5M2) ? 3u : 4u;
    size_t out_bytes = xeno_zipkv_packed_bytes(n, k);
    if (out_bytes > 0u) memset(dense_out, 0, out_bytes);

    uint32_t acc = 0u;
    uint32_t nbits = 0u;
    size_t pos = 0u;
    size_t esc = 0u;
    for (size_t i = 0u; i < n; ++i) {
        uint8_t raw = in[i];
        uint8_t e = xeno_fp8_get_exp(raw, cb->fmt);
        uint8_t sm = xeno_fp8_get_sm(raw, cb->fmt);
        uint8_t code = cb->exp_to_code[e];
        uint32_t sym = (((uint32_t)code) << sm_bits) | (uint32_t)sm;
        acc |= sym << nbits;
        nbits += k;
        while (nbits >= 8u) {
            dense_out[pos++] = (uint8_t)(acc & 0xFFu);
            acc >>= 8;
            nbits -= 8u;
        }
        if (code == XENO_SPLITZIP_FP8_ESC) {
            if (esc < esc_cap && esc_pos_out && esc_raw_out) {
                esc_pos_out[esc] = (uint32_t)i;
                esc_raw_out[esc] = raw;
            }
            ++esc;
        }
    }
    if (nbits > 0u) dense_out[pos] = (uint8_t)(acc & 0xFFu);
    *esc_count_out = esc;
    return (esc <= esc_cap) ? 0 : -1;
}

static inline int xeno_splitzip_fp8_decode(
    const uint8_t *dense,
    const uint32_t *esc_pos,
    const uint8_t *esc_raw,
    size_t esc_count,
    const XenoSplitZipFp8Codebook *cb,
    size_t n,
    uint8_t *out
) {
    if (!cb) return -1;
    if (cb->fmt != XENO_FP8_E5M2 && cb->fmt != XENO_FP8_E4M3) return -1;
    if (n > 0u && (!dense || !out)) return -1;
    if (esc_count > 0u && (!esc_pos || !esc_raw)) return -1;

    uint32_t k = xeno_fp8_dense_bits(cb->fmt);
    uint32_t sm_bits = (cb->fmt == XENO_FP8_E5M2) ? 3u : 4u;
    uint32_t sm_mask = (1u << sm_bits) - 1u;
    uint32_t sym_mask = (1u << k) - 1u;
    size_t src_bytes = xeno_zipkv_packed_bytes(n, k);

    uint32_t acc = 0u;
    uint32_t nbits = 0u;
    size_t pos = 0u;
    for (size_t i = 0u; i < n; ++i) {
        while (nbits < k && pos < src_bytes) {
            acc |= ((uint32_t)dense[pos++]) << nbits;
            nbits += 8u;
        }
        uint32_t sym = acc & sym_mask;
        acc >>= k;
        nbits -= k;
        uint8_t code = (uint8_t)(sym >> sm_bits);
        uint8_t sm = (uint8_t)(sym & sm_mask);
        out[i] = xeno_fp8_pack_raw(cb->code_to_exp[code], sm, cb->fmt);
    }
    for (size_t j = 0u; j < esc_count; ++j) {
        uint32_t idx = esc_pos[j];
        if ((size_t)idx >= n) return -1;
        out[idx] = esc_raw[j];
    }
    return 0;
}

/* ============================================================================
 * 3. AdaCode Optimal k-Bit Contiguous Exponent BF16 Codec (EMNLP 2026)
 * ========================================================================== */

typedef struct XenoAdaCodePlan {
    uint32_t k_bits;       /* 2, 3, 4, or 5 */
    uint8_t  e_base;       /* start of contiguous exponent window */
    size_t   escape_count; /* elements outside [e_base, e_base + (1<<k) - 2] */
    size_t   est_bytes;    /* packed_k_bytes + n + escape_count * 5 */
} XenoAdaCodePlan;

static inline void xeno_adacode_bf16_select_plan(
    const uint16_t *in,
    size_t n,
    XenoAdaCodePlan *plan_out
) {
    uint64_t hist[256];
    uint64_t pref[257];
    memset(hist, 0, sizeof(hist));
    for (size_t i = 0u; i < n; ++i) {
        hist[(in[i] >> 7) & 0xFFu]++;
    }
    pref[0] = 0u;
    for (int e = 0; e < 256; ++e) {
        pref[e + 1] = pref[e] + hist[e];
    }

    int first = 1;
    plan_out->k_bits = 4u;
    plan_out->e_base = 0u;
    plan_out->escape_count = n;
    plan_out->est_bytes = 0u;

    for (uint32_t k = 2u; k <= 5u; ++k) {
        uint32_t span = (1u << k) - 1u; /* reserve max code as escape */
        size_t code_bytes = xeno_zipkv_packed_bytes(n, k);
        for (uint32_t base = 0u; base + span <= 256u; ++base) {
            uint64_t covered = pref[base + span] - pref[base];
            size_t esc = (size_t)((uint64_t)n - covered);
            size_t total = code_bytes + n + esc * 5u;
            if (first || total < plan_out->est_bytes) {
                first = 0;
                plan_out->k_bits = k;
                plan_out->e_base = (uint8_t)base;
                plan_out->escape_count = esc;
                plan_out->est_bytes = total;
            }
        }
    }
}

static inline int xeno_adacode_bf16_encode(
    const uint16_t *in,
    size_t n,
    const XenoAdaCodePlan *plan,
    uint8_t *codes_out,    /* size >= ceil(n * plan->k_bits / 8) */
    uint8_t *sm_out,       /* size >= n */
    uint32_t *esc_pos_out,
    uint8_t *esc_exp_out,
    size_t esc_cap,
    size_t *esc_count_out
) {
    if (!plan || !esc_count_out) return -1;
    if (plan->k_bits < 2u || plan->k_bits > 5u) return -1;
    if (n > 0u && (!in || !codes_out || !sm_out)) return -1;

    uint32_t k = plan->k_bits;
    uint32_t span = (1u << k) - 1u;
    uint32_t esc_code = span;
    uint32_t base = (uint32_t)plan->e_base;

    size_t out_bytes = xeno_zipkv_packed_bytes(n, k);
    if (out_bytes > 0u) memset(codes_out, 0, out_bytes);

    uint32_t acc = 0u;
    uint32_t nbits = 0u;
    size_t pos = 0u;
    size_t esc = 0u;
    for (size_t i = 0u; i < n; ++i) {
        uint16_t u = in[i];
        uint32_t e = (uint32_t)((u >> 7) & 0xFFu);
        sm_out[i] = (uint8_t)(((u >> 8) & 0x80u) | (u & 0x7Fu));
        uint32_t code = esc_code;
        if (e >= base && e < base + span) {
            code = e - base;
        } else {
            if (esc < esc_cap && esc_pos_out && esc_exp_out) {
                esc_pos_out[esc] = (uint32_t)i;
                esc_exp_out[esc] = (uint8_t)e;
            }
            ++esc;
        }
        acc |= code << nbits;
        nbits += k;
        while (nbits >= 8u) {
            codes_out[pos++] = (uint8_t)(acc & 0xFFu);
            acc >>= 8;
            nbits -= 8u;
        }
    }
    if (nbits > 0u) codes_out[pos] = (uint8_t)(acc & 0xFFu);
    *esc_count_out = esc;
    return (esc <= esc_cap) ? 0 : -1;
}

static inline int xeno_adacode_bf16_decode(
    const uint8_t *codes,
    const uint8_t *sm,
    const uint32_t *esc_pos,
    const uint8_t *esc_exp,
    size_t esc_count,
    const XenoAdaCodePlan *plan,
    size_t n,
    uint16_t *out
) {
    if (!plan) return -1;
    if (plan->k_bits < 2u || plan->k_bits > 5u) return -1;
    if (n > 0u && (!codes || !sm || !out)) return -1;
    if (esc_count > 0u && (!esc_pos || !esc_exp)) return -1;

    uint32_t k = plan->k_bits;
    uint32_t mask = (1u << k) - 1u;
    uint32_t base = (uint32_t)plan->e_base;
    size_t src_bytes = xeno_zipkv_packed_bytes(n, k);

    uint32_t acc = 0u;
    uint32_t nbits = 0u;
    size_t pos = 0u;
    for (size_t i = 0u; i < n; ++i) {
        while (nbits < k && pos < src_bytes) {
            acc |= ((uint32_t)codes[pos++]) << nbits;
            nbits += 8u;
        }
        uint32_t code = acc & mask;
        acc >>= k;
        nbits -= k;
        uint8_t s = sm[i];
        uint16_t e = (uint16_t)((base + code) & 0xFFu);
        out[i] = (uint16_t)((((uint16_t)(s & 0x80u)) << 8) | (e << 7) | (s & 0x7Fu));
    }
    for (size_t j = 0u; j < esc_count; ++j) {
        uint32_t idx = esc_pos[j];
        if ((size_t)idx >= n) return -1;
        out[idx] = (uint16_t)((out[idx] & 0x807Fu) | (((uint16_t)esc_exp[j]) << 7));
    }
    return 0;
}

/* ============================================================================
 * 4. ZipFusion Two-Size Slab KV Manager + Elastic Cross-Layer Borrowing
 * ========================================================================== */

#define XENO_SLAB_COMPACT 0u
#define XENO_SLAB_FULL    1u

typedef struct XenoZipSlab {
    uint32_t slab_class;     /* XENO_SLAB_COMPACT or XENO_SLAB_FULL */
    int32_t  owner_layer;    /* -1 = free in shared pool, >= 0 = owning layer */
    uint8_t  is_shared;      /* 1 = belongs to elastic cross-layer tail pool */
    uint32_t slot_bytes;
    uint32_t slots_total;
    uint32_t live_count;
    uint8_t *slot_used;      /* slots_total bytes */
    uint32_t *page_sizes;    /* slots_total bytes recorded for accounting */
} XenoZipSlab;

typedef struct XenoZipSlabPool {
    uint32_t n_layers;
    uint32_t raw_page_bytes;
    uint32_t compact_slot_bytes;
    uint32_t full_slot_bytes;
    uint32_t slots_per_compact_slab;
    uint32_t slots_per_full_slab;
    uint32_t total_slabs;
    uint32_t n_shared_slabs;
    XenoZipSlab *slabs;
} XenoZipSlabPool;

typedef struct XenoZipSlabHandle {
    uint32_t slab_idx;
    uint32_t slot_idx;
    uint32_t layer;
    uint32_t slab_class;
    uint8_t  valid;
    uint8_t  borrowed;
} XenoZipSlabHandle;

typedef struct XenoZipSlabStats {
    uint64_t live_pages;
    uint64_t compact_pages;
    uint64_t full_pages;
    uint64_t raw_bytes_logical;
    uint64_t live_compressed_bytes;
    uint64_t allocated_slab_bytes;
    uint64_t external_frag_bytes;
    uint32_t active_slabs;
    uint32_t borrowed_slabs;
    uint32_t shared_slabs_total;
    double   capacity_gain;
} XenoZipSlabStats;

static inline void xeno_zipslab_free(XenoZipSlabPool *pool) {
    if (!pool) return;
    if (pool->slabs) {
        for (uint32_t i = 0u; i < pool->total_slabs; ++i) {
            free(pool->slabs[i].slot_used);
            free(pool->slabs[i].page_sizes);
        }
        free(pool->slabs);
    }
    memset(pool, 0, sizeof(*pool));
}

static inline int xeno_zipslab_init(
    XenoZipSlabPool *pool,
    uint32_t n_layers,
    uint32_t raw_page_bytes,
    uint32_t compact_slot_bytes,
    uint32_t priv_compact_per_layer,
    uint32_t priv_full_per_layer,
    uint32_t shared_compact_slabs,
    uint32_t shared_full_slabs,
    uint32_t slab_bytes
) {
    if (!pool || n_layers == 0u || raw_page_bytes == 0u || slab_bytes == 0u) return -1;
    if (compact_slot_bytes == 0u || compact_slot_bytes >= raw_page_bytes) {
        compact_slot_bytes = (uint32_t)((raw_page_bytes * 4u) / 5u);
        if (compact_slot_bytes == 0u) compact_slot_bytes = raw_page_bytes;
    }
    uint32_t slots_c = slab_bytes / compact_slot_bytes;
    uint32_t slots_f = slab_bytes / raw_page_bytes;
    if (slots_c == 0u || slots_f == 0u) return -1;

    uint32_t total = n_layers * (priv_compact_per_layer + priv_full_per_layer)
                   + shared_compact_slabs + shared_full_slabs;
    if (total == 0u) return -1;

    memset(pool, 0, sizeof(*pool));
    pool->slabs = (XenoZipSlab *)calloc(total, sizeof(XenoZipSlab));
    if (!pool->slabs) return -1;

    pool->n_layers = n_layers;
    pool->raw_page_bytes = raw_page_bytes;
    pool->compact_slot_bytes = compact_slot_bytes;
    pool->full_slot_bytes = raw_page_bytes;
    pool->slots_per_compact_slab = slots_c;
    pool->slots_per_full_slab = slots_f;
    pool->total_slabs = total;
    pool->n_shared_slabs = shared_compact_slabs + shared_full_slabs;

    uint32_t idx = 0u;
    for (uint32_t l = 0u; l < n_layers; ++l) {
        for (uint32_t c = 0u; c < priv_compact_per_layer; ++c, ++idx) {
            pool->slabs[idx].slab_class = XENO_SLAB_COMPACT;
            pool->slabs[idx].owner_layer = (int32_t)l;
            pool->slabs[idx].is_shared = 0u;
            pool->slabs[idx].slot_bytes = compact_slot_bytes;
            pool->slabs[idx].slots_total = slots_c;
        }
        for (uint32_t f = 0u; f < priv_full_per_layer; ++f, ++idx) {
            pool->slabs[idx].slab_class = XENO_SLAB_FULL;
            pool->slabs[idx].owner_layer = (int32_t)l;
            pool->slabs[idx].is_shared = 0u;
            pool->slabs[idx].slot_bytes = raw_page_bytes;
            pool->slabs[idx].slots_total = slots_f;
        }
    }
    for (uint32_t c = 0u; c < shared_compact_slabs; ++c, ++idx) {
        pool->slabs[idx].slab_class = XENO_SLAB_COMPACT;
        pool->slabs[idx].owner_layer = -1;
        pool->slabs[idx].is_shared = 1u;
        pool->slabs[idx].slot_bytes = compact_slot_bytes;
        pool->slabs[idx].slots_total = slots_c;
    }
    for (uint32_t f = 0u; f < shared_full_slabs; ++f, ++idx) {
        pool->slabs[idx].slab_class = XENO_SLAB_FULL;
        pool->slabs[idx].owner_layer = -1;
        pool->slabs[idx].is_shared = 1u;
        pool->slabs[idx].slot_bytes = raw_page_bytes;
        pool->slabs[idx].slots_total = slots_f;
    }
    for (uint32_t i = 0u; i < total; ++i) {
        pool->slabs[i].slot_used = (uint8_t *)calloc(pool->slabs[i].slots_total, 1u);
        pool->slabs[i].page_sizes = (uint32_t *)calloc(pool->slabs[i].slots_total, sizeof(uint32_t));
        if (!pool->slabs[i].slot_used || !pool->slabs[i].page_sizes) {
            xeno_zipslab_free(pool);
            return -1;
        }
    }
    return 0;
}

static inline int xeno_zipslab_try_take(
    XenoZipSlabPool *pool,
    uint32_t slab_idx,
    uint32_t layer,
    uint32_t compressed_bytes,
    XenoZipSlabHandle *out
) {
    XenoZipSlab *s = &pool->slabs[slab_idx];
    if (s->live_count >= s->slots_total) return 0;
    for (uint32_t slot = 0u; slot < s->slots_total; ++slot) {
        if (!s->slot_used[slot]) {
            s->slot_used[slot] = 1u;
            s->page_sizes[slot] = compressed_bytes;
            s->live_count++;
            out->slab_idx = slab_idx;
            out->slot_idx = slot;
            out->layer = layer;
            out->slab_class = s->slab_class;
            out->valid = 1u;
            out->borrowed = s->is_shared;
            return 1;
        }
    }
    return 0;
}

static inline int xeno_zipslab_alloc_page(
    XenoZipSlabPool *pool,
    uint32_t layer,
    uint32_t compressed_bytes,
    XenoZipSlabHandle *out
) {
    if (!pool || !out || layer >= pool->n_layers) return -1;
    if (compressed_bytes > pool->full_slot_bytes) return -1;
    memset(out, 0, sizeof(*out));

    uint32_t want_class = (compressed_bytes <= pool->compact_slot_bytes)
                        ? XENO_SLAB_COMPACT : XENO_SLAB_FULL;

    /* 1. Try slabs already owned by this layer (private or already borrowed). */
    for (uint32_t i = 0u; i < pool->total_slabs; ++i) {
        XenoZipSlab *s = &pool->slabs[i];
        if (s->slab_class == want_class && s->owner_layer == (int32_t)layer) {
            if (xeno_zipslab_try_take(pool, i, layer, compressed_bytes, out)) return 0;
        }
    }
    /* 2. Borrow a free slab from the shared cross-layer tail pool (zero migration). */
    for (uint32_t i = 0u; i < pool->total_slabs; ++i) {
        XenoZipSlab *s = &pool->slabs[i];
        if (s->is_shared && s->slab_class == want_class && s->owner_layer == -1) {
            s->owner_layer = (int32_t)layer;
            if (xeno_zipslab_try_take(pool, i, layer, compressed_bytes, out)) return 0;
        }
    }
    /* 3. Fallback: compact page can safely spill into a full slab if compact pool is exhausted. */
    if (want_class == XENO_SLAB_COMPACT) {
        for (uint32_t i = 0u; i < pool->total_slabs; ++i) {
            XenoZipSlab *s = &pool->slabs[i];
            if (s->slab_class == XENO_SLAB_FULL && s->owner_layer == (int32_t)layer) {
                if (xeno_zipslab_try_take(pool, i, layer, compressed_bytes, out)) return 0;
            }
        }
        for (uint32_t i = 0u; i < pool->total_slabs; ++i) {
            XenoZipSlab *s = &pool->slabs[i];
            if (s->is_shared && s->slab_class == XENO_SLAB_FULL && s->owner_layer == -1) {
                s->owner_layer = (int32_t)layer;
                if (xeno_zipslab_try_take(pool, i, layer, compressed_bytes, out)) return 0;
            }
        }
    }
    return -1;
}

static inline int xeno_zipslab_free_page(
    XenoZipSlabPool *pool,
    XenoZipSlabHandle *handle
) {
    if (!pool || !handle || !handle->valid) return -1;
    if (handle->slab_idx >= pool->total_slabs) return -1;
    XenoZipSlab *s = &pool->slabs[handle->slab_idx];
    if (handle->slot_idx >= s->slots_total || !s->slot_used[handle->slot_idx]) return -1;

    s->slot_used[handle->slot_idx] = 0u;
    s->page_sizes[handle->slot_idx] = 0u;
    if (s->live_count > 0u) s->live_count--;
    if (s->is_shared && s->live_count == 0u) {
        s->owner_layer = -1; /* Return borrowed slab to shared tail pool */
    }
    handle->valid = 0u;
    return 0;
}

static inline void xeno_zipslab_stats(
    const XenoZipSlabPool *pool,
    XenoZipSlabStats *st
) {
    memset(st, 0, sizeof(*st));
    if (!pool) return;
    for (uint32_t i = 0u; i < pool->total_slabs; ++i) {
        const XenoZipSlab *s = &pool->slabs[i];
        if (s->is_shared) st->shared_slabs_total++;
        if (s->live_count > 0u) {
            st->active_slabs++;
            if (s->is_shared && s->owner_layer >= 0) st->borrowed_slabs++;
            st->allocated_slab_bytes += (uint64_t)s->live_count * (uint64_t)s->slot_bytes;
            for (uint32_t j = 0u; j < s->slots_total; ++j) {
                if (s->slot_used[j]) {
                    st->live_pages++;
                    st->live_compressed_bytes += (uint64_t)s->page_sizes[j];
                    if (s->slab_class == XENO_SLAB_COMPACT) st->compact_pages++;
                    else st->full_pages++;
                }
            }
        }
    }
    st->raw_bytes_logical = st->live_pages * (uint64_t)pool->raw_page_bytes;
    st->external_frag_bytes = 0u; /* Uniform slab slots eliminate external fragmentation */
    st->capacity_gain = (st->allocated_slab_bytes > 0u)
                      ? ((double)st->raw_bytes_logical / (double)st->allocated_slab_bytes)
                      : 1.0;
}

/* ============================================================================
 * 5. ZipFusion Fused Nibble-12b Decode Attention (Zero-Writeback AVX2 vpshufb)
 * ========================================================================== */

typedef struct XenoZipKvPageView {
    const uint8_t  *k_codes;
    const uint8_t  *k_sm;
    const uint32_t *k_esc_pos;
    const uint8_t  *k_esc_exp;
    size_t          k_esc_count;
    const uint8_t  *v_codes;
    const uint8_t  *v_sm;
    const uint32_t *v_esc_pos;
    const uint8_t  *v_esc_exp;
    size_t          v_esc_count;
    uint32_t        n_tokens;
} XenoZipKvPageView;

#if XENO_ZIPKV_USE_AVX2
static inline __m256 xeno_zipkv_fmadd_ps(__m256 a, __m256 b, __m256 c) {
#if defined(__FMA__)
    return _mm256_fmadd_ps(a, b, c);
#else
    return _mm256_add_ps(_mm256_mul_ps(a, b), c);
#endif
}

static inline float xeno_zipkv_hsum_ps(__m256 acc) {
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, shuf);
    shuf = _mm_movehl_ps(shuf, s);
    s = _mm_add_ss(s, shuf);
    return _mm_cvtss_f32(s);
}
#endif

static inline float xeno_zipkv_dot_f32(const float *a, const float *b, uint32_t d) {
    uint32_t i = 0u;
    float sum = 0.0f;
#if XENO_ZIPKV_USE_AVX2
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8u <= d; i += 8u) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        acc = xeno_zipkv_fmadd_ps(va, vb, acc);
    }
    sum = xeno_zipkv_hsum_ps(acc);
#endif
    for (; i < d; ++i) sum += a[i] * b[i];
    return sum;
}

static inline void xeno_zipkv_axpby_f32(
    float *out,
    float fa,
    const float *v,
    float fb,
    uint32_t d
) {
    uint32_t i = 0u;
#if XENO_ZIPKV_USE_AVX2
    __m256 vfa = _mm256_set1_ps(fa);
    __m256 vfb = _mm256_set1_ps(fb);
    for (; i + 8u <= d; i += 8u) {
        __m256 vo = _mm256_loadu_ps(out + i);
        __m256 vv = _mm256_loadu_ps(v + i);
        _mm256_storeu_ps(out + i, xeno_zipkv_fmadd_ps(vv, vfb, _mm256_mul_ps(vo, vfa)));
    }
#endif
    for (; i < d; ++i) {
        out[i] = out[i] * fa + v[i] * fb;
    }
}

/* Zero-writeback in-register Nibble-12b dot product (caller ensures even row_base & 0 escapes). */
static inline float xeno_zipkv_dot_nibble12_fast_f32(
    const float *q,
    const uint8_t *codes_row,
    const uint8_t *sm_row,
    uint32_t d,
    const XenoSplitZipBf16Codebook *cb
) {
    uint32_t j = 0u;
    float sum = 0.0f;
#if XENO_ZIPKV_USE_AVX2
    const __m128i v_lut128 = _mm_loadu_si128((const __m128i *)cb->code_to_exp);
    const __m128i v_0f = _mm_set1_epi8(0x0F);
    const __m128i v_7f = _mm_set1_epi8(0x7F);
    const __m128i v_80 = _mm_set1_epi8((char)0x80);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (; j + 16u <= d; j += 16u) {
        __m128i c8 = _mm_loadl_epi64((const __m128i *)(codes_row + (j >> 1)));
        __m128i c_even = _mm_and_si128(c8, v_0f);
        __m128i c_odd = _mm_and_si128(_mm_srli_epi16(c8, 4), v_0f);
        __m128i c16 = _mm_unpacklo_epi8(c_even, c_odd);
        __m128i exp16 = _mm_shuffle_epi8(v_lut128, c16);
        __m128i sm16 = _mm_loadu_si128((const __m128i *)(sm_row + j));
        __m128i lo16 = _mm_or_si128(
            _mm_and_si128(sm16, v_7f),
            _mm_and_si128(_mm_slli_epi16(exp16, 7), v_80)
        );
        __m128i hi16 = _mm_or_si128(
            _mm_and_si128(sm16, v_80),
            _mm_and_si128(_mm_srli_epi16(exp16, 1), v_7f)
        );
        __m128i bf0 = _mm_unpacklo_epi8(lo16, hi16);
        __m128i bf1 = _mm_unpackhi_epi8(lo16, hi16);
        __m256 f0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bf0), 16));
        __m256 f1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bf1), 16));
        acc0 = xeno_zipkv_fmadd_ps(_mm256_loadu_ps(q + j), f0, acc0);
        acc1 = xeno_zipkv_fmadd_ps(_mm256_loadu_ps(q + j + 8u), f1, acc1);
    }
    sum = xeno_zipkv_hsum_ps(_mm256_add_ps(acc0, acc1));
#endif
    for (; j < d; ++j) {
        uint8_t byte = codes_row[j >> 1];
        uint8_t c = (j & 1u) ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0Fu);
        uint8_t s = sm_row[j];
        uint16_t e = (uint16_t)cb->code_to_exp[c];
        uint16_t u16 = (uint16_t)((((uint16_t)(s & 0x80u)) << 8) | (e << 7) | (s & 0x7Fu));
        sum += q[j] * xeno_zipkv_bf16_to_f32(u16);
    }
    return sum;
}

/* Zero-writeback in-register Nibble-12b out = fa * out + fb * V (even row_base & 0 escapes). */
static inline void xeno_zipkv_axpby_nibble12_fast_f32(
    float *out,
    float fa,
    float fb,
    const uint8_t *codes_row,
    const uint8_t *sm_row,
    uint32_t d,
    const XenoSplitZipBf16Codebook *cb
) {
    uint32_t j = 0u;
#if XENO_ZIPKV_USE_AVX2
    const __m128i v_lut128 = _mm_loadu_si128((const __m128i *)cb->code_to_exp);
    const __m128i v_0f = _mm_set1_epi8(0x0F);
    const __m128i v_7f = _mm_set1_epi8(0x7F);
    const __m128i v_80 = _mm_set1_epi8((char)0x80);
    const __m256 vfa = _mm256_set1_ps(fa);
    const __m256 vfb = _mm256_set1_ps(fb);
    for (; j + 16u <= d; j += 16u) {
        __m128i c8 = _mm_loadl_epi64((const __m128i *)(codes_row + (j >> 1)));
        __m128i c_even = _mm_and_si128(c8, v_0f);
        __m128i c_odd = _mm_and_si128(_mm_srli_epi16(c8, 4), v_0f);
        __m128i c16 = _mm_unpacklo_epi8(c_even, c_odd);
        __m128i exp16 = _mm_shuffle_epi8(v_lut128, c16);
        __m128i sm16 = _mm_loadu_si128((const __m128i *)(sm_row + j));
        __m128i lo16 = _mm_or_si128(
            _mm_and_si128(sm16, v_7f),
            _mm_and_si128(_mm_slli_epi16(exp16, 7), v_80)
        );
        __m128i hi16 = _mm_or_si128(
            _mm_and_si128(sm16, v_80),
            _mm_and_si128(_mm_srli_epi16(exp16, 1), v_7f)
        );
        __m128i bf0 = _mm_unpacklo_epi8(lo16, hi16);
        __m128i bf1 = _mm_unpackhi_epi8(lo16, hi16);
        __m256 f0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bf0), 16));
        __m256 f1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bf1), 16));
        __m256 o0 = _mm256_loadu_ps(out + j);
        __m256 o1 = _mm256_loadu_ps(out + j + 8u);
        _mm256_storeu_ps(out + j, xeno_zipkv_fmadd_ps(f0, vfb, _mm256_mul_ps(o0, vfa)));
        _mm256_storeu_ps(out + j + 8u, xeno_zipkv_fmadd_ps(f1, vfb, _mm256_mul_ps(o1, vfa)));
    }
#endif
    for (; j < d; ++j) {
        uint8_t byte = codes_row[j >> 1];
        uint8_t c = (j & 1u) ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0Fu);
        uint8_t s = sm_row[j];
        uint16_t e = (uint16_t)cb->code_to_exp[c];
        uint16_t u16 = (uint16_t)((((uint16_t)(s & 0x80u)) << 8) | (e << 7) | (s & 0x7Fu));
        out[j] = out[j] * fa + xeno_zipkv_bf16_to_f32(u16) * fb;
    }
}

static inline void xeno_zipkv_decode_row_inline(
    const uint8_t *codes,
    const uint8_t *sm,
    const uint32_t *esc_pos,
    const uint8_t *esc_exp,
    size_t esc_count,
    size_t *esc_cursor,
    const XenoSplitZipBf16Codebook *cb,
    size_t row_base,
    uint32_t d,
    float *row_out
) {
    size_t cur = *esc_cursor;
    for (uint32_t j = 0u; j < d; ++j) {
        size_t idx = row_base + (size_t)j;
        uint8_t byte = codes[idx >> 1];
        uint8_t c = (idx & 1u) ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0Fu);
        uint8_t s = sm[idx];
        uint16_t e = (uint16_t)cb->code_to_exp[c];
        while (cur < esc_count && (size_t)esc_pos[cur] < idx) ++cur;
        if (cur < esc_count && (size_t)esc_pos[cur] == idx) {
            e = (uint16_t)esc_exp[cur];
            ++cur;
        }
        uint16_t u16 = (uint16_t)((((uint16_t)(s & 0x80u)) << 8) | (e << 7) | (s & 0x7Fu));
        row_out[j] = xeno_zipkv_bf16_to_f32(u16);
    }
    *esc_cursor = cur;
}

static inline int xeno_zipkv_attend_page_online(
    const float *q,
    const XenoZipKvPageView *pg,
    uint32_t head_dim,
    const XenoSplitZipBf16Codebook *k_cb,
    const XenoSplitZipBf16Codebook *v_cb,
    float scale,
    float *k_row,
    float *v_row,
    double *m_run_io,
    double *l_run_io,
    float *out
) {
    if (pg->n_tokens == 0u) return 0;
    if (!pg->k_codes || !pg->k_sm || !pg->v_codes || !pg->v_sm) return -1;
    if (pg->k_esc_count > 0u && (!pg->k_esc_pos || !pg->k_esc_exp)) return -1;
    if (pg->v_esc_count > 0u && (!pg->v_esc_pos || !pg->v_esc_exp)) return -1;

    double m_run = *m_run_io;
    double l_run = *l_run_io;
    size_t k_cur = 0u;
    size_t v_cur = 0u;

    for (uint32_t t = 0u; t < pg->n_tokens; ++t) {
        size_t base = (size_t)t * (size_t)head_dim;
        size_t row_end = base + (size_t)head_dim;
        while (k_cur < pg->k_esc_count && (size_t)pg->k_esc_pos[k_cur] < base) ++k_cur;
        float dot_qk;
        if (((base & 1u) == 0u) &&
            (k_cur >= pg->k_esc_count || (size_t)pg->k_esc_pos[k_cur] >= row_end)) {
            dot_qk = xeno_zipkv_dot_nibble12_fast_f32(
                q, pg->k_codes + (base >> 1), pg->k_sm + base, head_dim, k_cb
            );
        } else {
            xeno_zipkv_decode_row_inline(
                pg->k_codes, pg->k_sm, pg->k_esc_pos, pg->k_esc_exp,
                pg->k_esc_count, &k_cur, k_cb, base, head_dim, k_row
            );
            dot_qk = xeno_zipkv_dot_f32(q, k_row, head_dim);
        }

        double s = (double)dot_qk * (double)scale;
        double m_new = (s > m_run) ? s : m_run;
        double alpha = (l_run == 0.0) ? 0.0 : exp(m_run - m_new);
        double beta = exp(s - m_new);
        l_run = l_run * alpha + beta;

        float fa = (float)alpha;
        float fb = (float)beta;
        while (v_cur < pg->v_esc_count && (size_t)pg->v_esc_pos[v_cur] < base) ++v_cur;
        if (((base & 1u) == 0u) &&
            (v_cur >= pg->v_esc_count || (size_t)pg->v_esc_pos[v_cur] >= row_end)) {
            xeno_zipkv_axpby_nibble12_fast_f32(
                out, fa, fb, pg->v_codes + (base >> 1), pg->v_sm + base, head_dim, v_cb
            );
        } else {
            xeno_zipkv_decode_row_inline(
                pg->v_codes, pg->v_sm, pg->v_esc_pos, pg->v_esc_exp,
                pg->v_esc_count, &v_cur, v_cb, base, head_dim, v_row
            );
            xeno_zipkv_axpby_f32(out, fa, v_row, fb, head_dim);
        }
        m_run = m_new;
    }

    *m_run_io = m_run;
    *l_run_io = l_run;
    return 0;
}

/*
 * Computes exact online-softmax attention over SplitZip-compressed BF16 K/V pages
 * via zero-writeback AVX2 vpshufb fused decode (scalar fallback on escapes / tail).
 * Returns 0 on success, -1 on invalid args / OOM.
 */
static inline int xeno_zipkv_attend_nibble12_f32(
    const float *q,
    const XenoZipKvPageView *pages,
    uint32_t n_pages,
    uint32_t head_dim,
    const XenoSplitZipBf16Codebook *k_cb,
    const XenoSplitZipBf16Codebook *v_cb,
    float scale,
    float *out
) {
    if (!q || !out || !k_cb || !v_cb || head_dim == 0u) return -1;
    if (n_pages > 0u && !pages) return -1;
    if (scale <= 0.0f) scale = 1.0f / sqrtf((float)head_dim);

    float stack_buf[512];
    float *scratch = NULL;
    float *k_row = stack_buf;
    float *v_row = stack_buf + 256;
    if (head_dim > 256u) {
        scratch = (float *)malloc((size_t)head_dim * 2u * sizeof(float));
        if (!scratch) return -1;
        k_row = scratch;
        v_row = scratch + head_dim;
    }

    for (uint32_t d = 0u; d < head_dim; ++d) out[d] = 0.0f;
    double m_run = -1e300;
    double l_run = 0.0;

    for (uint32_t p = 0u; p < n_pages; ++p) {
        if (xeno_zipkv_attend_page_online(
                q, &pages[p], head_dim, k_cb, v_cb, scale,
                k_row, v_row, &m_run, &l_run, out
            ) != 0) {
            free(scratch);
            return -1;
        }
    }

    if (l_run > 0.0) {
        float inv_l = (float)(1.0 / l_run);
        for (uint32_t d = 0u; d < head_dim; ++d) out[d] *= inv_l;
    }
    free(scratch);
    return 0;
}

/* ============================================================================
 * 6. Certified Exact B&B-Pruned Compressed-KV Attention
 *    (HKV-L4 Outward-Rounded INT8 Page Boxes x ZipKV SplitZip-12b)
 * ========================================================================== */

static inline float xeno_zipkv_f32_up(double x) {
    float f = (float)x;
    if ((double)f < x) {
        uint32_t u = 0u;
        memcpy(&u, &f, sizeof(u));
        if (f > 0.0f) {
            u += 1u;
        } else if (f < 0.0f) {
            u -= 1u;
        } else {
            u = 0x00000001u; /* +min_subnormal */
        }
        memcpy(&f, &u, sizeof(f));
    }
    return f;
}

typedef struct XenoZipKvPageBox {
    float         k_scale;    /* f32_up(amax / 127.0), 0.0f if all keys == 0 */
    float         v_max_abs;  /* exact max_{t,d} |v_{t,d}| in page */
    const int8_t *k_min;      /* [head_dim]: floor(xmin_d / k_scale) in [-127, 127] */
    const int8_t *k_max;      /* [head_dim]: ceil(xmax_d / k_scale) in [-127, 127] */
} XenoZipKvPageBox;

typedef struct XenoZipKvBnbStats {
    uint32_t pages_total;
    uint32_t pages_decoded;
    uint32_t pages_pruned;
    uint32_t tokens_decoded;
    uint32_t tokens_pruned;
    double   certified_err_ub;
    double   pruned_mass_ub;
} XenoZipKvBnbStats;

/* Builds a sound outward-rounded INT8 bounding box for a BF16 KV page. */
static inline int xeno_zipkv_build_page_box_bf16(
    const uint16_t *k_bf16,
    const uint16_t *v_bf16,
    uint32_t n_tokens,
    uint32_t head_dim,
    int8_t *k_min_out,
    int8_t *k_max_out,
    XenoZipKvPageBox *box_out
) {
    if (!k_min_out || !k_max_out || !box_out || head_dim == 0u) return -1;
    if (n_tokens == 0u) {
        memset(k_min_out, 0, head_dim);
        memset(k_max_out, 0, head_dim);
        box_out->k_scale = 0.0f;
        box_out->v_max_abs = 0.0f;
        box_out->k_min = k_min_out;
        box_out->k_max = k_max_out;
        return 0;
    }
    if (!k_bf16 || !v_bf16) return -1;

    float stack_min[256];
    float stack_max[256];
    float *scratch = NULL;
    float *xmin = stack_min;
    float *xmax = stack_max;
    if (head_dim > 256u) {
        scratch = (float *)malloc((size_t)head_dim * 2u * sizeof(float));
        if (!scratch) return -1;
        xmin = scratch;
        xmax = scratch + head_dim;
    }

    for (uint32_t d = 0u; d < head_dim; ++d) {
        xmin[d] = FLT_MAX;
        xmax[d] = -FLT_MAX;
    }

    double v_max = 0.0;
    for (uint32_t t = 0u; t < n_tokens; ++t) {
        size_t base = (size_t)t * (size_t)head_dim;
        for (uint32_t d = 0u; d < head_dim; ++d) {
            float kv = xeno_zipkv_bf16_to_f32(k_bf16[base + (size_t)d]);
            float vv = xeno_zipkv_bf16_to_f32(v_bf16[base + (size_t)d]);
            if (!isfinite(kv) || !isfinite(vv)) {
                free(scratch);
                return -1;
            }
            if (kv < xmin[d]) xmin[d] = kv;
            if (kv > xmax[d]) xmax[d] = kv;
            double av = fabs((double)vv);
            if (av > v_max) v_max = av;
        }
    }

    double amax = 0.0;
    for (uint32_t d = 0u; d < head_dim; ++d) {
        double lo = fabs((double)xmin[d]);
        double hi = fabs((double)xmax[d]);
        if (lo > amax) amax = lo;
        if (hi > amax) amax = hi;
    }

    float scale = (amax > 0.0) ? xeno_zipkv_f32_up(amax / 127.0) : 0.0f;
    if (scale > 0.0f) {
        double inv_s = 1.0 / (double)scale;
        for (uint32_t d = 0u; d < head_dim; ++d) {
            int lo = (int)floor((double)xmin[d] * inv_s);
            int hi = (int)ceil((double)xmax[d] * inv_s);
            /* Guard against rare rounding from multiplication by inv_s: verify outward bound */
            while (lo > -127 && (double)lo * (double)scale > (double)xmin[d]) --lo;
            while (hi < 127 && (double)hi * (double)scale < (double)xmax[d]) ++hi;
            if (lo < -127) lo = -127;
            if (lo > 127) lo = 127;
            if (hi < -127) hi = -127;
            if (hi > 127) hi = 127;
            k_min_out[d] = (int8_t)lo;
            k_max_out[d] = (int8_t)hi;
        }
    } else {
        memset(k_min_out, 0, head_dim);
        memset(k_max_out, 0, head_dim);
    }

    box_out->k_scale = scale;
    box_out->v_max_abs = xeno_zipkv_f32_up(v_max);
    box_out->k_min = k_min_out;
    box_out->k_max = k_max_out;
    free(scratch);
    return 0;
}

/* Certified upper bound UB >= max_{t in page} (q . k_t), computed in double with outward slack. */
static inline double xeno_zipkv_page_box_ub_f64(
    const float *q,
    const XenoZipKvPageBox *box,
    uint32_t head_dim
) {
    if (!q || !box || !box->k_min || !box->k_max || head_dim == 0u || box->k_scale <= 0.0f) {
        return 0.0;
    }
    double sum = 0.0;
    double abs_sum = 0.0;
    uint32_t d = 0u;
#if XENO_ZIPKV_USE_AVX2
    const __m256 vzero = _mm256_setzero_ps();
    const __m256d v_abs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFFFFFFFFFFFFFFLL));
    __m256d v_sum0 = _mm256_setzero_pd();
    __m256d v_sum1 = _mm256_setzero_pd();
    __m256d v_abs0 = _mm256_setzero_pd();
    __m256d v_abs1 = _mm256_setzero_pd();
    for (; d + 8u <= head_dim; d += 8u) {
        __m256 vq = _mm256_loadu_ps(q + d);
        __m256 vmin = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(box->k_min + d))));
        __m256 vmax = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(box->k_max + d))));
        __m256 mask = _mm256_cmp_ps(vq, vzero, _CMP_GE_OQ);
        __m256 vb = _mm256_blendv_ps(vmin, vmax, mask);

        __m256d q_lo = _mm256_cvtps_pd(_mm256_castps256_ps128(vq));
        __m256d q_hi = _mm256_cvtps_pd(_mm256_extractf128_ps(vq, 1));
        __m256d b_lo = _mm256_cvtps_pd(_mm256_castps256_ps128(vb));
        __m256d b_hi = _mm256_cvtps_pd(_mm256_extractf128_ps(vb, 1));

        __m256d p0 = _mm256_mul_pd(q_lo, b_lo);
        __m256d p1 = _mm256_mul_pd(q_hi, b_hi);
        v_sum0 = _mm256_add_pd(v_sum0, p0);
        v_sum1 = _mm256_add_pd(v_sum1, p1);
        v_abs0 = _mm256_add_pd(v_abs0, _mm256_and_pd(p0, v_abs_mask));
        v_abs1 = _mm256_add_pd(v_abs1, _mm256_and_pd(p1, v_abs_mask));
    }
    double stmp[4], atmp[4];
    _mm256_storeu_pd(stmp, _mm256_add_pd(v_sum0, v_sum1));
    _mm256_storeu_pd(atmp, _mm256_add_pd(v_abs0, v_abs1));
    sum = (stmp[0] + stmp[1]) + (stmp[2] + stmp[3]);
    abs_sum = (atmp[0] + atmp[1]) + (atmp[2] + atmp[3]);
#endif
    for (; d < head_dim; ++d) {
        double qd = (double)q[d];
        double bd = (qd >= 0.0) ? (double)box->k_max[d] : (double)box->k_min[d];
        double prod = qd * bd;
        sum += prod;
        abs_sum += fabs(prod);
    }

    double sc = (double)box->k_scale;
    double scaled = sum * sc;
    double abs_scaled = abs_sum * sc;
    double slack = (4.0 * (double)head_dim * DBL_EPSILON +
                    8.0 * (double)head_dim * (double)FLT_EPSILON) * abs_scaled + 4.0 * DBL_MIN;
    return scaled + slack;
}

static inline void xeno_zipkv_sift_down_desc(
    uint32_t *ord,
    const double *ub,
    uint32_t start,
    uint32_t count
) {
    uint32_t root = start;
    for (;;) {
        uint32_t left = root * 2u + 1u;
        if (left >= count) break;
        /* Min-heap by ub so popping yields descending order. */
        uint32_t smallest = left;
        uint32_t right = left + 1u;
        if (right < count && ub[ord[right]] < ub[ord[left]]) {
            smallest = right;
        }
        if (ub[ord[root]] <= ub[ord[smallest]]) break;
        uint32_t tmp = ord[root];
        ord[root] = ord[smallest];
        ord[smallest] = tmp;
        root = smallest;
    }
}

static inline void xeno_zipkv_sort_pages_desc(
    uint32_t *ord,
    const double *ub,
    uint32_t n_pages
) {
    for (uint32_t i = 0u; i < n_pages; ++i) ord[i] = i;
    if (n_pages < 2u) return;
    for (uint32_t i = n_pages / 2u; i > 0u; --i) {
        xeno_zipkv_sift_down_desc(ord, ub, i - 1u, n_pages);
    }
    for (uint32_t end = n_pages; end > 1u; --end) {
        uint32_t tmp = ord[0];
        ord[0] = ord[end - 1u];
        ord[end - 1u] = tmp;
        xeno_zipkv_sift_down_desc(ord, ub, 0u, end - 1u);
    }
}

/*
 * Certified Exact Branch-and-Bound Pruned Compressed-KV Attention.
 * Processes pages in descending certified UB(q, page) order using AVX2 vpshufb
 * fused Nibble-12b decode, and skips decompressing remaining pages once the
 * mathematically certified L_inf output error bound satisfies err_ub <= eps_cert.
 */
static inline int xeno_zipkv_attend_bnb_nibble12_f32(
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
    if (!q || !out || !k_cb || !v_cb || head_dim == 0u || eps_cert < 0.0f) return -1;
    if (n_pages > 0u && (!pages || !boxes)) return -1;
    if (scale <= 0.0f) scale = 1.0f / sqrtf((float)head_dim);

    for (uint32_t d = 0u; d < head_dim; ++d) out[d] = 0.0f;
    if (stats_out) {
        memset(stats_out, 0, sizeof(*stats_out));
        stats_out->pages_total = n_pages;
    }
    if (n_pages == 0u) return 0;

    double *ub = (double *)malloc((size_t)n_pages * sizeof(double));
    uint32_t *ord = (uint32_t *)malloc((size_t)n_pages * sizeof(uint32_t));
    double *suf_vmax = (double *)malloc(((size_t)n_pages + 1u) * sizeof(double));
    uint32_t *suf_toks = (uint32_t *)malloc(((size_t)n_pages + 1u) * sizeof(uint32_t));
    float stack_buf[512];
    float *scratch = NULL;
    float *k_row = stack_buf;
    float *v_row = stack_buf + 256;
    if (head_dim > 256u) {
        scratch = (float *)malloc((size_t)head_dim * 2u * sizeof(float));
        k_row = scratch;
        v_row = scratch ? (scratch + head_dim) : NULL;
    }
    if (!ub || !ord || !suf_vmax || !suf_toks || (head_dim > 256u && !scratch)) {
        free(ub); free(ord); free(suf_vmax); free(suf_toks); free(scratch);
        return -1;
    }

    for (uint32_t p = 0u; p < n_pages; ++p) {
        ub[p] = xeno_zipkv_page_box_ub_f64(q, &boxes[p], head_dim) * (double)scale;
    }
    xeno_zipkv_sort_pages_desc(ord, ub, n_pages);

    suf_vmax[n_pages] = 0.0;
    suf_toks[n_pages] = 0u;
    for (uint32_t i = n_pages; i > 0u; --i) {
        uint32_t idx = i - 1u;
        uint32_t p = ord[idx];
        double vm = (double)boxes[p].v_max_abs;
        suf_vmax[idx] = (vm > suf_vmax[i]) ? vm : suf_vmax[i];
        suf_toks[idx] = pages[p].n_tokens + suf_toks[i];
    }

    double m_run = -1e300;
    double l_run = 0.0;
    uint32_t pages_decoded = 0u;
    uint32_t tokens_decoded = 0u;
    uint32_t pages_pruned = 0u;
    uint32_t tokens_pruned = 0u;
    double cert_err = 0.0;
    double pruned_mass = 0.0;

    for (uint32_t idx = 0u; idx < n_pages; ++idx) {
        uint32_t p = ord[idx];
        if (idx > 0u && eps_cert > 0.0f && l_run > 0.0) {
            double ub_next = ub[p];
            if (ub_next <= m_run) {
                double w_loose = (double)suf_toks[idx] * exp(ub_next - m_run);
                double alpha_rem = w_loose / (l_run + w_loose);
                double o_max = 0.0;
                for (uint32_t d = 0u; d < head_dim; ++d) {
                    double av = fabs((double)out[d]);
                    if (av > o_max) o_max = av;
                }
                o_max /= l_run;
                double v_span = o_max + suf_vmax[idx];
                double err_ub = alpha_rem * v_span;

                if (err_ub <= (double)eps_cert) {
                    pages_pruned = n_pages - idx;
                    tokens_pruned = suf_toks[idx];
                    cert_err = err_ub;
                    pruned_mass = alpha_rem;
                    break;
                }
                if (err_ub <= 8.0 * (double)eps_cert && (idx & 15u) == 0u) {
                    double w_tight = 0.0;
                    for (uint32_t r = idx; r < n_pages; ++r) {
                        uint32_t pr = ord[r];
                        w_tight += (double)pages[pr].n_tokens * exp(ub[pr] - m_run);
                    }
                    double alpha_tight = w_tight / (l_run + w_tight);
                    double err_tight = alpha_tight * v_span;
                    if (err_tight <= (double)eps_cert) {
                        pages_pruned = n_pages - idx;
                        tokens_pruned = suf_toks[idx];
                        cert_err = err_tight;
                        pruned_mass = alpha_tight;
                        break;
                    }
                }
            }
        }

        if (xeno_zipkv_attend_page_online(
                q, &pages[p], head_dim, k_cb, v_cb, scale,
                k_row, v_row, &m_run, &l_run, out
            ) != 0) {
            free(ub); free(ord); free(suf_vmax); free(suf_toks); free(scratch);
            return -1;
        }
        pages_decoded++;
        tokens_decoded += pages[p].n_tokens;
    }

    if (l_run > 0.0) {
        float inv_l = (float)(1.0 / l_run);
        for (uint32_t d = 0u; d < head_dim; ++d) out[d] *= inv_l;
    }

    if (stats_out) {
        stats_out->pages_total = n_pages;
        stats_out->pages_decoded = pages_decoded;
        stats_out->pages_pruned = pages_pruned;
        stats_out->tokens_decoded = tokens_decoded;
        stats_out->tokens_pruned = tokens_pruned;
        stats_out->certified_err_ub = cert_err;
        stats_out->pruned_mass_ub = pruned_mass;
    }

    free(ub); free(ord); free(suf_vmax); free(suf_toks); free(scratch);
    return 0;
}

/* ============================================================================
 * 5. LoomKV FragPack (arXiv:2611.32954v1, clean-room MIT)
 *    Lane-ordered lossless BF16 KV layout (XENO_FRAGPACK_LANES = 8) &
 *    zero-materialization fused decode attention directly from compressed lanes.
 *
 * Bijection for tile [n_tokens, head_dim] into flat fragment stream:
 *   For each 8-dim strip d0 = g * 8 (width dw = min(8, head_dim - d0)) and
 *   token t in [0, n_tokens):
 *     fp_idx = (size_t)d0 * (size_t)n_tokens + (size_t)t * (size_t)dw + (size_t)lane
 *   Every SIMD lane group streams strictly sequentially with zero padding.
 *   Bit-exact (memcmp == 0) across all uint16_t bit patterns.
 * ========================================================================== */

#define XENO_FRAGPACK_LANES 8u

static inline size_t xeno_fragpack_index(
    uint32_t t,
    uint32_t d,
    uint32_t n_tokens,
    uint32_t head_dim
) {
    uint32_t g = d / XENO_FRAGPACK_LANES;
    uint32_t d0 = g * XENO_FRAGPACK_LANES;
    uint32_t rem = head_dim - d0;
    uint32_t dw = (rem < XENO_FRAGPACK_LANES) ? rem : XENO_FRAGPACK_LANES;
    uint32_t lane = d - d0;
    return (size_t)d0 * (size_t)n_tokens + (size_t)t * (size_t)dw + (size_t)lane;
}

static inline int xeno_fragpack_calc_n(uint32_t n_tokens, uint32_t head_dim, size_t *out_n) {
    if (head_dim != 0u && (size_t)n_tokens > SIZE_MAX / (size_t)head_dim) return -1;
    size_t n = (size_t)n_tokens * (size_t)head_dim;
    if (n > (size_t)UINT32_MAX) return -1;
    *out_n = n;
    return 0;
}

static inline int xeno_fragpack_validate_esc(
    const uint32_t *esc_pos,
    const uint8_t *esc_exp,
    size_t esc_count,
    size_t n
) {
    if (esc_count == 0u) return 0;
    if (!esc_pos || !esc_exp || esc_count > n) return -1;
    for (size_t i = 0u; i < esc_count; ++i) {
        if ((size_t)esc_pos[i] >= n) return -1;
        if (i > 0u && esc_pos[i] <= esc_pos[i - 1u]) return -1;
    }
    return 0;
}

static inline int xeno_fragpack_bf16_encode(
    const uint16_t *in,
    uint32_t n_tokens,
    uint32_t head_dim,
    const XenoSplitZipBf16Codebook *cb,
    uint8_t *codes_out,     /* size >= (n_tokens * head_dim + 1) / 2 */
    uint8_t *sm_out,        /* size >= n_tokens * head_dim */
    uint32_t *esc_pos_out,  /* size >= esc_cap (may be NULL if esc_cap == 0) */
    uint8_t *esc_exp_out,   /* size >= esc_cap */
    size_t esc_cap,
    size_t *esc_count_out
) {
    if (!cb || !esc_count_out) return -1;
    size_t n = 0u;
    if (xeno_fragpack_calc_n(n_tokens, head_dim, &n) != 0) return -1;
    if (n > 0u && (!in || !codes_out || !sm_out)) return -1;
    if (esc_cap > 0u && (!esc_pos_out || !esc_exp_out)) return -1;

    size_t code_bytes = (n >> 1) + (n & 1u);
    if (code_bytes > 0u) memset(codes_out, 0, code_bytes);

    size_t esc = 0u;
    size_t fp_idx = 0u;
    for (uint32_t d0 = 0u; d0 < head_dim; d0 += XENO_FRAGPACK_LANES) {
        uint32_t rem = head_dim - d0;
        uint32_t dw = (rem < XENO_FRAGPACK_LANES) ? rem : XENO_FRAGPACK_LANES;
        for (uint32_t t = 0u; t < n_tokens; ++t) {
            const uint16_t *row = in + (size_t)t * (size_t)head_dim + (size_t)d0;
            for (uint32_t lane = 0u; lane < dw; ++lane) {
                uint16_t u = row[lane];
                uint8_t e = (uint8_t)((u >> 7) & 0xFFu);
                uint8_t c = cb->exp_to_code[e];
                if ((fp_idx & 1u) == 0u) {
                    codes_out[fp_idx >> 1] = (uint8_t)(c & 0x0Fu);
                } else {
                    codes_out[fp_idx >> 1] |= (uint8_t)((c & 0x0Fu) << 4);
                }
                sm_out[fp_idx] = (uint8_t)(((u >> 8) & 0x80u) | (u & 0x7Fu));
                if (c == XENO_SPLITZIP_BF16_ESC) {
                    if (esc < esc_cap) {
                        esc_pos_out[esc] = (uint32_t)fp_idx;
                        esc_exp_out[esc] = e;
                    }
                    ++esc;
                }
                ++fp_idx;
            }
        }
    }
    *esc_count_out = esc;
    return (esc <= esc_cap) ? 0 : -1;
}

static inline int xeno_fragpack_bf16_decode(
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
    if (!cb) return -1;
    size_t n = 0u;
    if (xeno_fragpack_calc_n(n_tokens, head_dim, &n) != 0) return -1;
    if (n > 0u && (!codes || !sm || !out)) return -1;
    if (xeno_fragpack_validate_esc(esc_pos, esc_exp, esc_count, n) != 0) return -1;

    size_t cur = 0u;
    size_t fp_idx = 0u;
    for (uint32_t d0 = 0u; d0 < head_dim; d0 += XENO_FRAGPACK_LANES) {
        uint32_t rem = head_dim - d0;
        uint32_t dw = (rem < XENO_FRAGPACK_LANES) ? rem : XENO_FRAGPACK_LANES;
        for (uint32_t t = 0u; t < n_tokens; ++t) {
            uint16_t *row = out + (size_t)t * (size_t)head_dim + (size_t)d0;
            for (uint32_t lane = 0u; lane < dw; ++lane) {
                uint8_t byte = codes[fp_idx >> 1];
                uint8_t c = (fp_idx & 1u) ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0Fu);
                uint8_t s = sm[fp_idx];
                uint16_t e = (uint16_t)cb->code_to_exp[c];
                if (cur < esc_count && (size_t)esc_pos[cur] == fp_idx) {
                    e = (uint16_t)esc_exp[cur];
                    ++cur;
                }
                row[lane] = (uint16_t)((((uint16_t)(s & 0x80u)) << 8) | (e << 7) | (s & 0x7Fu));
                ++fp_idx;
            }
        }
    }
    return 0;
}

static inline float xeno_fragpack_decode_elem_f32(
    const uint8_t *codes,
    const uint8_t *sm,
    const uint32_t *esc_pos,
    const uint8_t *esc_exp,
    size_t esc_count,
    size_t *esc_cursor,
    const XenoSplitZipBf16Codebook *cb,
    size_t fp_idx
) {
    uint8_t byte = codes[fp_idx >> 1];
    uint8_t c = (fp_idx & 1u) ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0Fu);
    uint8_t s = sm[fp_idx];
    uint16_t e = (uint16_t)cb->code_to_exp[c];
    size_t cur = *esc_cursor;
    while (esc_pos && esc_exp && cur < esc_count && (size_t)esc_pos[cur] < fp_idx) ++cur;
    if (esc_pos && esc_exp && cur < esc_count && (size_t)esc_pos[cur] == fp_idx) {
        e = (uint16_t)esc_exp[cur];
        ++cur;
    }
    *esc_cursor = cur;
    uint16_t u = (uint16_t)((((uint16_t)(s & 0x80u)) << 8) | (e << 7) | (s & 0x7Fu));
    return xeno_zipkv_bf16_to_f32(u);
}

/*
 * Zero-materialization fused decode attention over FragPack K/V tiles.
 * Computes scores Q.K^T directly by streaming 8-lane compressed K strips into
 * accumulators, performs exact max-shifted softmax weights in double precision,
 * and accumulates P.V directly from compressed V strips (no [T, D] KV buffer).
 */
static inline int xeno_fragpack_attend_f32(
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
    if (!q || !k_cb || !v_cb || !out || head_dim == 0u) return -1;
    if (!isfinite(scale) || scale < 0.0f) return -1;
    if (n_tokens == 0u) {
        memset(out, 0, (size_t)head_dim * sizeof(float));
        return 0;
    }
    size_t n = 0u;
    if (xeno_fragpack_calc_n(n_tokens, head_dim, &n) != 0) return -1;
    if (!k_codes || !k_sm || !v_codes || !v_sm) return -1;
    if (xeno_fragpack_validate_esc(k_esc_pos, k_esc_exp, k_esc_count, n) != 0) return -1;
    if (xeno_fragpack_validate_esc(v_esc_pos, v_esc_exp, v_esc_count, n) != 0) return -1;

    float sc_eff = (scale > 0.0f) ? scale : (1.0f / sqrtf((float)head_dim));
    double stack_scores[128];
    double *scores = stack_scores;
    int heap_scores = 0;
    if (n_tokens > 128u) {
        size_t max_tok = SIZE_MAX / sizeof(double);
        size_t nt = (size_t)n_tokens;
        if (nt > max_tok) return -1;
        scores = (double *)calloc(nt, sizeof(double));
        if (!scores) return -2;
        heap_scores = 1;
    } else {
        for (uint32_t t = 0u; t < n_tokens; ++t) scores[t] = 0.0;
    }

    /* Pass 1: accumulate Q.K[t] strip-by-strip directly from FragPack K lanes. */
    size_t k_cur = 0u;
    size_t fp_idx = 0u;
    for (uint32_t d0 = 0u; d0 < head_dim; d0 += XENO_FRAGPACK_LANES) {
        uint32_t rem = head_dim - d0;
        uint32_t dw = (rem < XENO_FRAGPACK_LANES) ? rem : XENO_FRAGPACK_LANES;
        const float *q_strip = q + (size_t)d0;
        for (uint32_t t = 0u; t < n_tokens; ++t) {
            double partial = 0.0;
            for (uint32_t lane = 0u; lane < dw; ++lane) {
                float kv = xeno_fragpack_decode_elem_f32(
                    k_codes, k_sm, k_esc_pos, k_esc_exp, k_esc_count, &k_cur, k_cb, fp_idx++
                );
                partial += (double)q_strip[lane] * (double)kv;
            }
            scores[t] += partial;
        }
    }

    double m_max = -INFINITY;
    for (uint32_t t = 0u; t < n_tokens; ++t) {
        scores[t] *= (double)sc_eff;
        if (isnan(scores[t])) {
            if (heap_scores) free(scores);
            return -1;
        }
        if (t == 0u || scores[t] > m_max) m_max = scores[t];
    }
    double denom = 0.0;
    if (isinf(m_max) && m_max > 0.0) {
        for (uint32_t t = 0u; t < n_tokens; ++t) {
            double w = (isinf(scores[t]) && scores[t] > 0.0) ? 1.0 : 0.0;
            scores[t] = w;
            denom += w;
        }
    } else if (!isfinite(m_max)) {
        for (uint32_t t = 0u; t < n_tokens; ++t) scores[t] = 0.0;
    } else {
        for (uint32_t t = 0u; t < n_tokens; ++t) {
            scores[t] = exp(scores[t] - m_max);
            denom += scores[t];
        }
    }
    double inv_denom = (isfinite(denom) && denom > 0.0) ? (1.0 / denom) : 0.0;
    for (uint32_t t = 0u; t < n_tokens; ++t) {
        scores[t] *= inv_denom;
    }

    /* Pass 2: accumulate P.V strip-by-strip directly into output registers. */
    size_t v_cur = 0u;
    fp_idx = 0u;
    for (uint32_t d0 = 0u; d0 < head_dim; d0 += XENO_FRAGPACK_LANES) {
        uint32_t rem = head_dim - d0;
        uint32_t dw = (rem < XENO_FRAGPACK_LANES) ? rem : XENO_FRAGPACK_LANES;
        double acc[XENO_FRAGPACK_LANES];
        for (uint32_t lane = 0u; lane < dw; ++lane) acc[lane] = 0.0;
        for (uint32_t t = 0u; t < n_tokens; ++t) {
            double wt = scores[t];
            for (uint32_t lane = 0u; lane < dw; ++lane) {
                float vv = xeno_fragpack_decode_elem_f32(
                    v_codes, v_sm, v_esc_pos, v_esc_exp, v_esc_count, &v_cur, v_cb, fp_idx++
                );
                acc[lane] += wt * (double)vv;
            }
        }
        for (uint32_t lane = 0u; lane < dw; ++lane) {
            out[d0 + lane] = (float)acc[lane];
        }
    }

    if (heap_scores) free(scores);
    return 0;
}

#if defined(__cplusplus)
}
#endif

#endif /* XENO_ZIPKV_H */
