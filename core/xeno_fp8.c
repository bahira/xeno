/*
 * xeno_fp8.c — XNF8 (XENO-FP8): Bit-Exact Lossless FP8 E4M3 + UE8M0 Codec
 *
 * SPDX-License-Identifier: MIT
 */

#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE
#endif
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "xeno_fp8.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__x86_64__) || defined(_M_X64)
  #if defined(__AVX2__) && !defined(XENO_FORCE_SCALAR)
    #include <immintrin.h>
    #define XNF8_USE_AVX2 1
  #endif
#elif defined(__aarch64__) && !defined(XENO_FORCE_SCALAR)
  #include <arm_neon.h>
  #define XNF8_USE_NEON 1
#endif

#define DSV41_EN1_MAGIC 0x31344E4531565344ULL /* "DSV41EN1" LE */
#define XNF8_RANS_BITS  10u
#define XNF8_RANS_SCALE (1u << XNF8_RANS_BITS) /* 1024 */
#define XNF8_RANS_L     (1u << 23)
#define XNF8_ALPHABET   16u

/* ---- Little-endian helpers ---- */

static inline uint16_t rd_le16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static inline void wr_le16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static inline uint32_t rd_le32(const uint8_t *p) {
    return (uint32_t)p[0]
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

static inline void wr_le32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static inline uint64_t rd_le64(const uint8_t *p) {
    return (uint64_t)rd_le32(p) | ((uint64_t)rd_le32(p + 4) << 32);
}

static inline void wr_le64(uint8_t *p, uint64_t v) {
    wr_le32(p, (uint32_t)(v & 0xFFFFFFFFu));
    wr_le32(p + 4, (uint32_t)(v >> 32));
}

static inline uint64_t align_up_u64(uint64_t v, uint64_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

/* ---- CRC32C (Castagnoli) ---- */

static uint32_t g_crc32c_tab[256];
static pthread_once_t g_crc32c_once = PTHREAD_ONCE_INIT;

static void init_crc32c_tab(void) {
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (int k = 0; k < 8; ++k) {
            c = (c & 1u) ? (0x82F63B78u ^ (c >> 1)) : (c >> 1);
        }
        g_crc32c_tab[i] = c;
    }
}

uint32_t xnf8_crc32c(const uint8_t *data, size_t len) {
    pthread_once(&g_crc32c_once, init_crc32c_tab);
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        c = g_crc32c_tab[(c ^ data[i]) & 0xFFu] ^ (c >> 8);
    }
    return c ^ 0xFFFFFFFFu;
}

/* ---- Fast FP8 E4M3 split/merge (nibble pack of sign+mantissa and exponent) ---- */
/*
 * FP8 E4M3 byte b:
 *   bit 7: sign (1 bit)
 *   bits 6..3: exponent (4 bits) -> exp4
 *   bits 2..0: mantissa (3 bits) -> sm4 = ((b >> 4) & 0x8) | (b & 0x7)
 * Reconstruct:
 *   b = ((sm4 & 0x8) << 4) | ((exp4 & 0xF) << 3) | (sm4 & 0x7)
 */

static void split_fp8_plane(const uint8_t *in, size_t n_bytes, uint8_t *sm4x2, uint8_t *exp4) {
    /* n_bytes is always a multiple of 256 */
    size_t i = 0;
#if defined(XNF8_USE_NEON)
    const uint8x16_t m_sign = vdupq_n_u8(0x80u);
    const uint8x16_t m_mant = vdupq_n_u8(0x07u);
    const uint8x16_t m_nibb = vdupq_n_u8(0x0Fu);
    for (; i + 32 <= n_bytes; i += 32) {
        uint8x16x2_t v = vld2q_u8(in + i); /* even -> v.val[0], odd -> v.val[1] */
        uint8x16_t sm0 = vorrq_u8(vshrq_n_u8(vandq_u8(v.val[0], m_sign), 4), vandq_u8(v.val[0], m_mant));
        uint8x16_t sm1 = vorrq_u8(vshrq_n_u8(vandq_u8(v.val[1], m_sign), 4), vandq_u8(v.val[1], m_mant));
        uint8x16_t packed_sm = vorrq_u8(sm0, vshlq_n_u8(sm1, 4));
        vst1q_u8(sm4x2 + (i >> 1), packed_sm);

        uint8x16_t e0 = vandq_u8(vshrq_n_u8(v.val[0], 3), m_nibb);
        uint8x16_t e1 = vandq_u8(vshrq_n_u8(v.val[1], 3), m_nibb);
        uint8x16x2_t eo = { { e0, e1 } };
        vst2q_u8(exp4 + i, eo);
    }
#endif
    for (; i < n_bytes; i += 2) {
        uint8_t b0 = in[i];
        uint8_t b1 = in[i + 1];
        uint8_t sm0 = (uint8_t)(((b0 >> 4) & 0x08u) | (b0 & 0x07u));
        uint8_t sm1 = (uint8_t)(((b1 >> 4) & 0x08u) | (b1 & 0x07u));
        sm4x2[i >> 1] = (uint8_t)(sm0 | (uint8_t)(sm1 << 4));
        exp4[i]     = (uint8_t)((b0 >> 3) & 0x0Fu);
        exp4[i + 1] = (uint8_t)((b1 >> 3) & 0x0Fu);
    }
}

static void merge_fp8_plane(const uint8_t *sm4x2, const uint8_t *exp4, size_t n_bytes, uint8_t *out) {
    size_t i = 0;
#if defined(XNF8_USE_NEON)
    const uint8x16_t m_sbit = vdupq_n_u8(0x08u);
    const uint8x16_t m_mant = vdupq_n_u8(0x07u);
    for (; i + 32 <= n_bytes; i += 32) {
        uint8x16_t packed_sm = vld1q_u8(sm4x2 + (i >> 1));
        uint8x16x2_t e = vld2q_u8(exp4 + i);
        uint8x16_t sm0 = packed_sm;
        uint8x16_t sm1 = vshrq_n_u8(packed_sm, 4);
        uint8x16_t b0 = vorrq_u8(
            vorrq_u8(vshlq_n_u8(vandq_u8(sm0, m_sbit), 4), vshlq_n_u8(e.val[0], 3)),
            vandq_u8(sm0, m_mant)
        );
        uint8x16_t b1 = vorrq_u8(
            vorrq_u8(vshlq_n_u8(vandq_u8(sm1, m_sbit), 4), vshlq_n_u8(e.val[1], 3)),
            vandq_u8(sm1, m_mant)
        );
        uint8x16x2_t bo = { { b0, b1 } };
        vst2q_u8(out + i, bo);
    }
#endif
    for (; i < n_bytes; i += 2) {
        uint8_t p = sm4x2[i >> 1];
        uint8_t sm0 = p & 0x0Fu;
        uint8_t sm1 = (uint8_t)(p >> 4);
        uint8_t e0 = exp4[i] & 0x0Fu;
        uint8_t e1 = exp4[i + 1] & 0x0Fu;
        out[i]     = (uint8_t)(((sm0 & 0x08u) << 4) | (e0 << 3) | (sm0 & 0x07u));
        out[i + 1] = (uint8_t)(((sm1 & 0x08u) << 4) | (e1 << 3) | (sm1 & 0x07u));
    }
}

/* ---- Normalize 16-symbol histogram to sum exactly XNF8_RANS_SCALE (1024) ---- */

static void normalize_freq16(const uint32_t counts[XNF8_ALPHABET], uint32_t total, uint16_t freq[XNF8_ALPHABET]) {
    uint32_t sum = 0;
    int max_s = 0;
    uint32_t max_c = 0;
    for (int s = 0; s < (int)XNF8_ALPHABET; ++s) {
        if (counts[s] == 0) {
            freq[s] = 0;
            continue;
        }
        uint32_t f = (uint32_t)(((uint64_t)counts[s] * XNF8_RANS_SCALE + (total >> 1)) / total);
        if (f == 0) f = 1;
        freq[s] = (uint16_t)f;
        sum += f;
        if (counts[s] > max_c) {
            max_c = counts[s];
            max_s = s;
        }
    }
    while (sum > XNF8_RANS_SCALE) {
        int best = -1;
        uint16_t best_f = 1;
        for (int s = 0; s < (int)XNF8_ALPHABET; ++s) {
            if (freq[s] > best_f) {
                best_f = freq[s];
                best = s;
            }
        }
        if (best < 0) break;
        freq[best]--;
        sum--;
    }
    while (sum < XNF8_RANS_SCALE) {
        freq[max_s]++;
        sum++;
    }
}

/*
 * 4-stream interleaved rANS over 4-bit alphabet (16 symbols), L = 1024 (10-bit).
 * Wire format:
 *   [0 .. 31]    uint16_t freq[16]  (sum == 1024)
 *   [32 .. 47]   uint32_t final_state[4]
 *   [48 .. end]  renormalization byte stream (stored in reverse; decoded forward)
 */
static int rans16_4s_encode(const uint8_t *syms, size_t n_syms, uint8_t *dst, size_t dst_cap) {
    /* n_syms must be multiple of 4 and >= 4 */
    if ((n_syms & 3u) != 0 || dst_cap < 48u + 4u) return -1;

    uint32_t counts[XNF8_ALPHABET] = {0};
    for (size_t i = 0; i < n_syms; ++i) counts[syms[i] & 0x0Fu]++;

    uint16_t freq[XNF8_ALPHABET];
    uint16_t cum[XNF8_ALPHABET];
    normalize_freq16(counts, (uint32_t)n_syms, freq);
    uint16_t c = 0;
    for (int s = 0; s < (int)XNF8_ALPHABET; ++s) {
        cum[s] = c;
        c = (uint16_t)(c + freq[s]);
    }

    uint32_t st[4] = { XNF8_RANS_L, XNF8_RANS_L, XNF8_RANS_L, XNF8_RANS_L };
    uint8_t *out_end = dst + dst_cap;
    uint8_t *ptr = out_end;
    uint8_t *limit = dst + 48u;

    /* Encode backwards so decoder reads forward cleanly */
    for (size_t i = n_syms; i > 0; i -= 4) {
        for (int k = 3; k >= 0; --k) {
            uint8_t s = syms[i - 4 + (size_t)k] & 0x0Fu;
            uint32_t f = freq[s];
            uint32_t x = st[k];
            uint32_t x_max = ((XNF8_RANS_L >> XNF8_RANS_BITS) << 8) * f;
            while (x >= x_max) {
                if (ptr <= limit) return -1;
                *(--ptr) = (uint8_t)(x & 0xFFu);
                x >>= 8;
            }
            st[k] = ((x / f) << XNF8_RANS_BITS) + (x % f) + cum[s];
        }
    }

    size_t stream_len = (size_t)(out_end - ptr);
    size_t total_len = 48u + stream_len;
    if (total_len > dst_cap) return -1;

    for (int s = 0; s < (int)XNF8_ALPHABET; ++s) wr_le16(dst + (size_t)s * 2u, freq[s]);
    for (int k = 0; k < 4; ++k) wr_le32(dst + 32u + (size_t)k * 4u, st[k]);
    memmove(dst + 48u, ptr, stream_len);
    return (int)total_len;
}

static int rans16_4s_decode(const uint8_t *src, size_t src_len, uint8_t *out, size_t n_syms) {
    if (src_len < 48u || (n_syms & 3u) != 0) return XNF8_ERR_FMT;

    uint16_t freq[XNF8_ALPHABET];
    uint16_t cum[XNF8_ALPHABET];
    uint8_t  slot2sym[XNF8_RANS_SCALE];
    uint32_t sum = 0;
    for (int s = 0; s < (int)XNF8_ALPHABET; ++s) {
        freq[s] = rd_le16(src + (size_t)s * 2u);
        cum[s] = (uint16_t)sum;
        if (sum + freq[s] > XNF8_RANS_SCALE) return XNF8_ERR_FMT;
        for (uint32_t j = 0; j < freq[s]; ++j) slot2sym[sum + j] = (uint8_t)s;
        sum += freq[s];
    }
    if (sum != XNF8_RANS_SCALE) return XNF8_ERR_FMT;

    uint32_t st[4];
    for (int k = 0; k < 4; ++k) st[k] = rd_le32(src + 32u + (size_t)k * 4u);

    const uint8_t *ptr = src + 48u;
    const uint8_t *end = src + src_len;
    const uint32_t mask = XNF8_RANS_SCALE - 1u;

    for (size_t i = 0; i < n_syms; i += 4) {
        for (int k = 0; k < 4; ++k) {
            uint32_t x = st[k];
            uint32_t slot = x & mask;
            uint8_t s = slot2sym[slot];
            out[i + (size_t)k] = s;
            x = (uint32_t)freq[s] * (x >> XNF8_RANS_BITS) + (slot - cum[s]);
            while (x < XNF8_RANS_L) {
                if (ptr >= end) return XNF8_ERR_BOUNDS;
                x = (x << 8) | (uint32_t)(*ptr++);
            }
            st[k] = x;
        }
    }
    return XNF8_OK;
}

/* ---- Compact UE8M0 scale stream codec ---- */
/*
 * Mode 0 (XNF8_SC_RAW): raw n_sc bytes.
 * Mode 1 (XNF8_SC_PALETTE):
 *   [0]      uint8_t k (number of unique scales, 1..16)
 *   [1..k]   uint8_t palette[k]
 *   [k+1..]  bit-packed indices (bits = 0 if k==1, 1 if k<=2, 2 if k<=4, 4 if k<=16)
 * Mode 3 (XNF8_SC_DELTA_SPAN):
 *   [0]      uint8_t base_exp (min_exp)
 *   [1]      uint8_t bits (1 if span <= 1, 2 if span <= 3)
 *   [2..]    bit-packed (sc[i] - base_exp)
 */
static int scale_encode(const uint8_t *sc, size_t n_sc, uint8_t *dst, size_t dst_cap, uint8_t *out_mode) {
    uint8_t pal[16];
    int k = 0;
    uint8_t map[256];
    memset(map, 0xFF, sizeof(map));
    uint8_t min_exp = 255u;
    uint8_t max_exp = 0u;
    for (size_t i = 0; i < n_sc; ++i) {
        uint8_t v = sc[i];
        if (v < min_exp) min_exp = v;
        if (v > max_exp) max_exp = v;
        if (map[v] == 0xFFu) {
            if (k < 16) {
                map[v] = (uint8_t)k;
                pal[k++] = v;
            } else {
                k = 17;
            }
        }
    }

    size_t best_len = n_sc;
    uint8_t best_mode = XNF8_SC_RAW;
    int pal_bits = 0;
    size_t pal_packed = 0u;

    if (k <= 16) {
        pal_bits = (k <= 1) ? 0 : (k <= 2) ? 1 : (k <= 4) ? 2 : 4;
        pal_packed = (pal_bits == 0) ? 0u : ((n_sc * (size_t)pal_bits + 7u) / 8u);
        size_t pal_total = 1u + (size_t)k + pal_packed;
        if (pal_total < best_len && pal_total <= dst_cap) {
            best_len = pal_total;
            best_mode = XNF8_SC_PALETTE;
        }
    }

    uint8_t delta_bits = 0u;
    size_t delta_packed = 0u;
    if (n_sc > 0u && (uint32_t)(max_exp - min_exp) <= 3u) {
        delta_bits = ((uint32_t)(max_exp - min_exp) <= 1u) ? 1u : 2u;
        delta_packed = (n_sc * (size_t)delta_bits + 7u) / 8u;
        size_t delta_total = 2u + delta_packed;
        /* Strictly smaller than both XNF8_SC_PALETTE and XNF8_SC_RAW */
        if (delta_total < best_len && delta_total <= dst_cap) {
            best_len = delta_total;
            best_mode = XNF8_SC_DELTA_SPAN;
        }
    }

    if (best_mode == XNF8_SC_DELTA_SPAN) {
        dst[0] = min_exp;
        dst[1] = delta_bits;
        uint8_t *p = dst + 2u;
        memset(p, 0, delta_packed);
        if (delta_bits == 1u) {
            for (size_t i = 0; i < n_sc; ++i) {
                p[i >> 3] |= (uint8_t)(((uint32_t)(sc[i] - min_exp)) << (i & 7u));
            }
        } else {
            for (size_t i = 0; i < n_sc; ++i) {
                p[i >> 2] |= (uint8_t)(((uint32_t)(sc[i] - min_exp)) << ((i & 3u) * 2u));
            }
        }
        *out_mode = XNF8_SC_DELTA_SPAN;
        return (int)best_len;
    }

    if (best_mode == XNF8_SC_PALETTE) {
        dst[0] = (uint8_t)k;
        memcpy(dst + 1, pal, (size_t)k);
        uint8_t *p = dst + 1 + k;
        memset(p, 0, pal_packed);
        if (pal_bits == 1) {
            for (size_t i = 0; i < n_sc; ++i) p[i >> 3] |= (uint8_t)(map[sc[i]] << (i & 7u));
        } else if (pal_bits == 2) {
            for (size_t i = 0; i < n_sc; ++i) p[i >> 2] |= (uint8_t)(map[sc[i]] << ((i & 3u) * 2u));
        } else if (pal_bits == 4) {
            for (size_t i = 0; i < n_sc; ++i) p[i >> 1] |= (uint8_t)(map[sc[i]] << ((i & 1u) * 4u));
        }
        *out_mode = XNF8_SC_PALETTE;
        return (int)best_len;
    }

    if (dst_cap < n_sc) return -1;
    memcpy(dst, sc, n_sc);
    *out_mode = XNF8_SC_RAW;
    return (int)n_sc;
}

static int scale_decode(uint8_t sc_mode, const uint8_t *src, size_t src_len, uint8_t *dst, size_t n_sc) {
    if (sc_mode == XNF8_SC_RAW) {
        if (src_len < n_sc) return XNF8_ERR_BOUNDS;
        memcpy(dst, src, n_sc);
        return XNF8_OK;
    }
    if (sc_mode == XNF8_SC_PALETTE) {
        if (src_len < 1u) return XNF8_ERR_FMT;
        uint8_t k = src[0];
        if (k == 0 || k > 16) return XNF8_ERR_FMT;
        int bits = (k <= 1) ? 0 : (k <= 2) ? 1 : (k <= 4) ? 2 : 4;
        size_t packed_len = (bits == 0) ? 0u : ((n_sc * (size_t)bits + 7u) / 8u);
        if (src_len < 1u + (size_t)k + packed_len) return XNF8_ERR_BOUNDS;
        const uint8_t *pal = src + 1;
        const uint8_t *p = src + 1 + k;
        if (bits == 0) {
            memset(dst, pal[0], n_sc);
        } else if (bits == 1) {
            for (size_t i = 0; i < n_sc; ++i) dst[i] = pal[(p[i >> 3] >> (i & 7u)) & 1u];
        } else if (bits == 2) {
            for (size_t i = 0; i < n_sc; ++i) {
                uint8_t idx = (uint8_t)((p[i >> 2] >> ((i & 3u) * 2u)) & 3u);
                if (idx >= k) return XNF8_ERR_FMT;
                dst[i] = pal[idx];
            }
        } else {
            for (size_t i = 0; i < n_sc; ++i) {
                uint8_t idx = (uint8_t)((p[i >> 1] >> ((i & 1u) * 4u)) & 15u);
                if (idx >= k) return XNF8_ERR_FMT;
                dst[i] = pal[idx];
            }
        }
        return XNF8_OK;
    }
    if (sc_mode == XNF8_SC_DELTA_SPAN) {
        if (src_len < 2u) return XNF8_ERR_FMT;
        uint8_t base = src[0];
        uint8_t bits = src[1];
        if (bits != 1u && bits != 2u) return XNF8_ERR_FMT;
        size_t packed_len = (n_sc * (size_t)bits + 7u) / 8u;
        if (src_len < 2u + packed_len) return XNF8_ERR_BOUNDS;
        const uint8_t *p = src + 2u;
        if (bits == 1u) {
            for (size_t i = 0; i < n_sc; ++i) {
                uint32_t d = (uint32_t)((p[i >> 3] >> (i & 7u)) & 1u);
                if ((uint32_t)base + d > 255u) return XNF8_ERR_FMT;
                dst[i] = (uint8_t)((uint32_t)base + d);
            }
        } else {
            for (size_t i = 0; i < n_sc; ++i) {
                uint32_t d = (uint32_t)((p[i >> 2] >> ((i & 3u) * 2u)) & 3u);
                if ((uint32_t)base + d > 255u) return XNF8_ERR_FMT;
                dst[i] = (uint8_t)((uint32_t)base + d);
            }
        }
        return XNF8_OK;
    }
    return XNF8_ERR_FMT;
}

/* ---- Group API ---- */

size_t xnf8_max_compressed_size(uint32_t rows) {
    return (size_t)XNF8_PACKET_HDR_BYTES + (size_t)rows * XNF8_ROW_BYTES;
}

int xnf8_compress_group(
    const uint8_t *src,
    uint32_t rows,
    uint8_t *dst,
    size_t dst_cap,
    uint32_t flags
) {
    if (!src || !dst || rows == 0 || rows > XNF8_MAX_GROUP) return XNF8_ERR_ARG;
    const size_t raw_len = (size_t)rows * XNF8_ROW_BYTES;
    if (dst_cap < XNF8_PACKET_HDR_BYTES + raw_len) return XNF8_ERR_BOUNDS;

    const size_t n_fp8 = (size_t)rows * XNF8_ROW_VALUES;
    const size_t n_sm  = n_fp8 >> 1;
    const size_t n_sc  = (size_t)rows * XNF8_ROW_SCALES;
    const uint32_t crc = (flags & XNF8_FLAG_CRC32C) ? xnf8_crc32c(src, raw_len) : 0u;

    /* Scratch buffers on stack (max rows=256 => n_fp8=65536, n_sc=2048) */
    uint8_t fp8_flat[XNF8_MAX_GROUP * XNF8_ROW_VALUES];
    uint8_t sc_flat[XNF8_MAX_GROUP * XNF8_ROW_SCALES];
    uint8_t sm4x2[XNF8_MAX_GROUP * (XNF8_ROW_VALUES / 2)];
    uint8_t exp4[XNF8_MAX_GROUP * XNF8_ROW_VALUES];
    uint8_t exp_comp[XNF8_MAX_GROUP * (XNF8_ROW_VALUES / 2) + 128];
    uint8_t sc_comp[XNF8_MAX_GROUP * XNF8_ROW_SCALES + 64];

    for (uint32_t r = 0; r < rows; ++r) {
        const uint8_t *row = src + (size_t)r * XNF8_ROW_BYTES;
        memcpy(fp8_flat + (size_t)r * XNF8_ROW_VALUES, row, XNF8_ROW_VALUES);
        memcpy(sc_flat + (size_t)r * XNF8_ROW_SCALES, row + XNF8_ROW_VALUES, XNF8_ROW_SCALES);
    }

    split_fp8_plane(fp8_flat, n_fp8, sm4x2, exp4);

    int exp_len = rans16_4s_encode(exp4, n_fp8, exp_comp, sizeof(exp_comp));
    uint8_t exp_mode = XNF8_EXP_RANS16_4S;
    if (exp_len < 0 || (size_t)exp_len >= n_sm) {
        /* Raw exp4x2 is strictly smaller than rANS */
        for (size_t i = 0; i < n_fp8; i += 2) {
            exp_comp[i >> 1] = (uint8_t)((exp4[i] & 0x0Fu) | (uint8_t)((exp4[i + 1] & 0x0Fu) << 4));
        }
        exp_len = (int)n_sm;
        exp_mode = XNF8_EXP_RAW;
    }

    uint8_t sc_mode = XNF8_SC_RAW;
    int sc_len = scale_encode(sc_flat, n_sc, sc_comp, sizeof(sc_comp), &sc_mode);
    if (sc_len < 0) return XNF8_ERR_FMT;

    size_t comp_total = XNF8_PACKET_HDR_BYTES + n_sm + (size_t)exp_len + (size_t)sc_len;
    if (comp_total < XNF8_PACKET_HDR_BYTES + raw_len) {
        dst[0] = XNF8_MODE_SPLIT_RANS;
        dst[1] = exp_mode;
        dst[2] = sc_mode;
        dst[3] = (uint8_t)(flags & 0xFFu);
        wr_le32(dst + 4, (uint32_t)exp_len);
        wr_le32(dst + 8, (uint32_t)sc_len);
        wr_le32(dst + 12, crc);
        uint8_t *p = dst + XNF8_PACKET_HDR_BYTES;
        memcpy(p, sm4x2, n_sm);
        p += n_sm;
        memcpy(p, exp_comp, (size_t)exp_len);
        p += (size_t)exp_len;
        memcpy(p, sc_comp, (size_t)sc_len);
        return (int)comp_total;
    }

    /* Non-expansion fallback: store raw bytes verbatim */
    dst[0] = XNF8_MODE_RAW;
    dst[1] = 0;
    dst[2] = 0;
    dst[3] = (uint8_t)(flags & 0xFFu);
    wr_le32(dst + 4, 0);
    wr_le32(dst + 8, 0);
    wr_le32(dst + 12, crc);
    memcpy(dst + XNF8_PACKET_HDR_BYTES, src, raw_len);
    return (int)(XNF8_PACKET_HDR_BYTES + raw_len);
}

int xnf8_decompress_group(
    const uint8_t *src,
    size_t src_len,
    uint32_t rows,
    uint8_t *dst,
    size_t dst_cap
) {
    if (!src || !dst || rows == 0 || rows > XNF8_MAX_GROUP) return XNF8_ERR_ARG;
    const size_t raw_len = (size_t)rows * XNF8_ROW_BYTES;
    if (src_len < XNF8_PACKET_HDR_BYTES || dst_cap < raw_len) return XNF8_ERR_BOUNDS;

    const uint8_t mode = src[0];
    const uint8_t exp_mode = src[1];
    const uint8_t sc_mode = src[2];
    const uint8_t flags = src[3];
    const uint32_t exp_len = rd_le32(src + 4);
    const uint32_t sc_len = rd_le32(src + 8);
    const uint32_t expected_crc = rd_le32(src + 12);

    if (mode == XNF8_MODE_RAW) {
        if (src_len < XNF8_PACKET_HDR_BYTES + raw_len) return XNF8_ERR_BOUNDS;
        memcpy(dst, src + XNF8_PACKET_HDR_BYTES, raw_len);
    } else if (mode == XNF8_MODE_SPLIT_RANS) {
        const size_t n_fp8 = (size_t)rows * XNF8_ROW_VALUES;
        const size_t n_sm = n_fp8 >> 1;
        const size_t n_sc = (size_t)rows * XNF8_ROW_SCALES;
        if (src_len < XNF8_PACKET_HDR_BYTES + n_sm + (size_t)exp_len + (size_t)sc_len) {
            return XNF8_ERR_BOUNDS;
        }
        const uint8_t *sm4x2 = src + XNF8_PACKET_HDR_BYTES;
        const uint8_t *exp_src = sm4x2 + n_sm;
        const uint8_t *sc_src = exp_src + exp_len;

        uint8_t exp4[XNF8_MAX_GROUP * XNF8_ROW_VALUES];
        uint8_t fp8_flat[XNF8_MAX_GROUP * XNF8_ROW_VALUES];
        uint8_t sc_flat[XNF8_MAX_GROUP * XNF8_ROW_SCALES];

        if (exp_mode == XNF8_EXP_RANS16_4S) {
            int rc = rans16_4s_decode(exp_src, exp_len, exp4, n_fp8);
            if (rc != XNF8_OK) return rc;
        } else if (exp_mode == XNF8_EXP_RAW) {
            if (exp_len < n_sm) return XNF8_ERR_BOUNDS;
            for (size_t i = 0; i < n_fp8; i += 2) {
                uint8_t p = exp_src[i >> 1];
                exp4[i] = p & 0x0Fu;
                exp4[i + 1] = (uint8_t)(p >> 4);
            }
        } else {
            return XNF8_ERR_FMT;
        }

        int rc = scale_decode(sc_mode, sc_src, sc_len, sc_flat, n_sc);
        if (rc != XNF8_OK) return rc;

        merge_fp8_plane(sm4x2, exp4, n_fp8, fp8_flat);

        for (uint32_t r = 0; r < rows; ++r) {
            uint8_t *row = dst + (size_t)r * XNF8_ROW_BYTES;
            memcpy(row, fp8_flat + (size_t)r * XNF8_ROW_VALUES, XNF8_ROW_VALUES);
            memcpy(row + XNF8_ROW_VALUES, sc_flat + (size_t)r * XNF8_ROW_SCALES, XNF8_ROW_SCALES);
        }
    } else {
        return XNF8_ERR_FMT;
    }

    if ((flags & XNF8_FLAG_CRC32C) && xnf8_crc32c(dst, raw_len) != expected_crc) {
        return XNF8_ERR_CRC;
    }
    return XNF8_OK;
}

/* ---- Header serialization & validation ---- */

void xnf8_write_header(const xnf8_header_t *h, uint8_t *buf4096) {
    memset(buf4096, 0, XNF8_HEADER_BYTES);
    wr_le64(buf4096 + 0x00, h->magic);
    wr_le32(buf4096 + 0x08, h->version);
    wr_le32(buf4096 + 0x0C, h->group_rows);
    wr_le64(buf4096 + 0x10, h->layer);
    wr_le64(buf4096 + 0x18, h->lo);
    wr_le64(buf4096 + 0x20, h->hi);
    wr_le64(buf4096 + 0x28, h->total_rows);
    wr_le64(buf4096 + 0x30, h->row_bytes);
    wr_le64(buf4096 + 0x38, h->sector_align);
    wr_le64(buf4096 + 0x40, h->num_groups);
    wr_le64(buf4096 + 0x48, h->index_off);
    wr_le64(buf4096 + 0x50, h->data_off);
    wr_le64(buf4096 + 0x58, h->raw_payload_bytes);
    wr_le64(buf4096 + 0x60, h->flags);
}

int xnf8_parse_header(const uint8_t *buf4096, uint64_t file_size, xnf8_header_t *out) {
    if (!buf4096 || !out || file_size < XNF8_HEADER_BYTES) return XNF8_ERR_FMT;
    xnf8_header_t h;
    h.magic             = rd_le64(buf4096 + 0x00);
    h.version           = rd_le32(buf4096 + 0x08);
    h.group_rows        = rd_le32(buf4096 + 0x0C);
    h.layer             = rd_le64(buf4096 + 0x10);
    h.lo                = rd_le64(buf4096 + 0x18);
    h.hi                = rd_le64(buf4096 + 0x20);
    h.total_rows        = rd_le64(buf4096 + 0x28);
    h.row_bytes         = rd_le64(buf4096 + 0x30);
    h.sector_align      = rd_le64(buf4096 + 0x38);
    h.num_groups        = rd_le64(buf4096 + 0x40);
    h.index_off         = rd_le64(buf4096 + 0x48);
    h.data_off          = rd_le64(buf4096 + 0x50);
    h.raw_payload_bytes = rd_le64(buf4096 + 0x58);
    h.flags             = rd_le64(buf4096 + 0x60);

    if (h.magic != XNF8_MAGIC || h.version != XNF8_VERSION) return XNF8_ERR_FMT;
    if (h.group_rows == 0 || h.group_rows > XNF8_MAX_GROUP) return XNF8_ERR_FMT;
    if (h.row_bytes != XNF8_ROW_BYTES || h.sector_align != XNF8_SECTOR_ALIGN) return XNF8_ERR_FMT;
    if (h.hi < h.lo || h.hi > h.total_rows) return XNF8_ERR_FMT;
    uint64_t nrows = h.hi - h.lo;
    uint64_t expect_ng = (nrows + h.group_rows - 1u) / h.group_rows;
    if (h.num_groups != expect_ng) return XNF8_ERR_FMT;
    if (h.index_off != XNF8_HEADER_BYTES) return XNF8_ERR_FMT;
    uint64_t expect_data_off = align_up_u64(h.index_off + (h.num_groups + 1u) * 4u, 4096u);
    if (h.data_off != expect_data_off || file_size < h.data_off) return XNF8_ERR_FMT;
    if (h.raw_payload_bytes != nrows * h.row_bytes) return XNF8_ERR_FMT;
    *out = h;
    return XNF8_OK;
}

/* ---- Exact pread / pwrite helpers ---- */

static int pread_all(int fd, void *buf, size_t len, uint64_t off) {
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t n = pread(fd, p + done, len - done, (off_t)(off + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return XNF8_ERR_IO;
        }
        if (n == 0) return XNF8_ERR_IO;
        done += (size_t)n;
    }
    return XNF8_OK;
}

static int pwrite_all(int fd, const void *buf, size_t len, uint64_t off) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t n = pwrite(fd, p + done, len - done, (off_t)(off + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return XNF8_ERR_IO;
        }
        done += (size_t)n;
    }
    return XNF8_OK;
}

static int write_all_seq(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t n = write(fd, p + done, len - done);
        if (n < 0) {
            if (errno == EINTR) continue;
            return XNF8_ERR_IO;
        }
        done += (size_t)n;
    }
    return XNF8_OK;
}

/* ---- Parallel batch encoder for DSV41EN1 `.bin` -> `.xnf8` ---- */

typedef struct pack_chunk_ctx {
    const uint8_t *in_buf;
    uint32_t group_rows;
    uint32_t n_groups;
    uint32_t total_rows_in_chunk;
    uint8_t *out_slots;
    size_t slot_stride;
    uint32_t *out_padded_lens;
    int verify;
    int rc;
    uint32_t next_g;
    pthread_mutex_t mu;
} pack_chunk_ctx_t;

static void *pack_worker(void *arg) {
    pack_chunk_ctx_t *ctx = (pack_chunk_ctx_t *)arg;
    uint8_t verify_buf[XNF8_MAX_GROUP * XNF8_ROW_BYTES];
    for (;;) {
        uint32_t g0, g1;
        pthread_mutex_lock(&ctx->mu);
        if (ctx->rc != XNF8_OK || ctx->next_g >= ctx->n_groups) {
            pthread_mutex_unlock(&ctx->mu);
            break;
        }
        g0 = ctx->next_g;
        g1 = g0 + 64u;
        if (g1 > ctx->n_groups) g1 = ctx->n_groups;
        ctx->next_g = g1;
        pthread_mutex_unlock(&ctx->mu);

        for (uint32_t g = g0; g < g1; ++g) {
            uint32_t row0 = g * ctx->group_rows;
            uint32_t rows = ctx->total_rows_in_chunk - row0;
            if (rows > ctx->group_rows) rows = ctx->group_rows;
            const uint8_t *src = ctx->in_buf + (size_t)row0 * XNF8_ROW_BYTES;
            uint8_t *dst = ctx->out_slots + (size_t)g * ctx->slot_stride;
            int n = xnf8_compress_group(src, rows, dst, ctx->slot_stride, 0u);
            if (n < 0) {
                pthread_mutex_lock(&ctx->mu);
                ctx->rc = n;
                pthread_mutex_unlock(&ctx->mu);
                return NULL;
            }
            uint32_t padded = (uint32_t)align_up_u64((uint64_t)n, XNF8_SECTOR_ALIGN);
            if (padded > ctx->slot_stride) {
                pthread_mutex_lock(&ctx->mu);
                ctx->rc = XNF8_ERR_BOUNDS;
                pthread_mutex_unlock(&ctx->mu);
                return NULL;
            }
            if (padded > (uint32_t)n) memset(dst + n, 0, padded - (uint32_t)n);
            if (ctx->verify) {
                int vrc = xnf8_decompress_group(dst, padded, rows, verify_buf, sizeof(verify_buf));
                if (vrc != XNF8_OK || memcmp(src, verify_buf, (size_t)rows * XNF8_ROW_BYTES) != 0) {
                    pthread_mutex_lock(&ctx->mu);
                    ctx->rc = XNF8_ERR_CRC;
                    pthread_mutex_unlock(&ctx->mu);
                    return NULL;
                }
            }
            ctx->out_padded_lens[g] = padded;
        }
    }
    return NULL;
}

int xnf8_pack_engram_bin(
    const char *in_bin_path,
    const char *out_xnf8_path,
    uint32_t group_rows,
    int threads,
    int verify_roundtrip,
    uint64_t *out_raw_bytes,
    uint64_t *out_xnf8_bytes
) {
    if (!in_bin_path || !out_xnf8_path) return XNF8_ERR_ARG;
    if (group_rows == 0) group_rows = XNF8_DEFAULT_GROUP;
    if (group_rows > XNF8_MAX_GROUP) return XNF8_ERR_ARG;
    if (threads <= 0) {
        long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
        threads = (ncpu > 0 && ncpu <= 64) ? (int)ncpu : 4;
    }

    int in_fd = open(in_bin_path, O_RDONLY);
    if (in_fd < 0) return XNF8_ERR_IO;

    struct stat st;
    if (fstat(in_fd, &st) != 0 || (uint64_t)st.st_size < XNF8_HEADER_BYTES) {
        close(in_fd);
        return XNF8_ERR_FMT;
    }

    uint8_t in_hdr[XNF8_HEADER_BYTES];
    if (pread_all(in_fd, in_hdr, sizeof(in_hdr), 0) != XNF8_OK) {
        close(in_fd);
        return XNF8_ERR_IO;
    }

    uint64_t magic = rd_le64(in_hdr + 0);
    uint64_t layer = rd_le64(in_hdr + 8);
    uint64_t lo    = rd_le64(in_hdr + 16);
    uint64_t hi    = rd_le64(in_hdr + 24);
    uint64_t total = rd_le64(in_hdr + 32);
    uint64_t rbytes= rd_le64(in_hdr + 40);
    if (magic != DSV41_EN1_MAGIC || rbytes != XNF8_ROW_BYTES || hi < lo || hi > total) {
        close(in_fd);
        return XNF8_ERR_FMT;
    }
    uint64_t nrows = hi - lo;
    if ((uint64_t)st.st_size != XNF8_HEADER_BYTES + nrows * XNF8_ROW_BYTES) {
        close(in_fd);
        return XNF8_ERR_FMT;
    }

    uint64_t num_groups = (nrows + group_rows - 1u) / group_rows;
    uint64_t index_bytes = (num_groups + 1u) * 4u;
    uint64_t data_off = align_up_u64(XNF8_HEADER_BYTES + index_bytes, 4096u);

    xnf8_header_t hdr;
    hdr.magic = XNF8_MAGIC;
    hdr.version = XNF8_VERSION;
    hdr.group_rows = group_rows;
    hdr.layer = layer;
    hdr.lo = lo;
    hdr.hi = hi;
    hdr.total_rows = total;
    hdr.row_bytes = XNF8_ROW_BYTES;
    hdr.sector_align = XNF8_SECTOR_ALIGN;
    hdr.num_groups = num_groups;
    hdr.index_off = XNF8_HEADER_BYTES;
    hdr.data_off = data_off;
    hdr.raw_payload_bytes = nrows * XNF8_ROW_BYTES;
    hdr.flags = 0;

    uint32_t *sector_off = (uint32_t *)calloc((size_t)(num_groups + 1u), sizeof(uint32_t));
    if (!sector_off) {
        close(in_fd);
        return XNF8_ERR_NOMEM;
    }

    int out_fd = open(out_xnf8_path, O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (out_fd < 0) {
        free(sector_off);
        close(in_fd);
        return XNF8_ERR_IO;
    }

    /* Reserve header + index area up to data_off */
    uint8_t zero4k[4096];
    memset(zero4k, 0, sizeof(zero4k));
    for (uint64_t off = 0; off < data_off; off += 4096u) {
        if (write_all_seq(out_fd, zero4k, 4096u) != XNF8_OK) {
            close(out_fd);
            free(sector_off);
            close(in_fd);
            return XNF8_ERR_IO;
        }
    }

    /* Chunk size: 4096 groups per wave (e.g. 64*4096 = 262,144 rows = ~69 MB raw) */
    const uint32_t chunk_groups = 4096u;
    const size_t slot_stride = align_up_u64(xnf8_max_compressed_size(group_rows), XNF8_SECTOR_ALIGN);
    const size_t max_chunk_rows = (size_t)chunk_groups * group_rows;

    uint8_t *in_buf = (uint8_t *)malloc(max_chunk_rows * XNF8_ROW_BYTES);
    uint8_t *out_slots = (uint8_t *)malloc((size_t)chunk_groups * slot_stride);
    uint32_t *out_lens = (uint32_t *)malloc((size_t)chunk_groups * sizeof(uint32_t));
    uint8_t *write_buf = (uint8_t *)malloc((size_t)chunk_groups * slot_stride);
    if (!in_buf || !out_slots || !out_lens || !write_buf) {
        free(write_buf);
        free(out_lens);
        free(out_slots);
        free(in_buf);
        close(out_fd);
        free(sector_off);
        close(in_fd);
        return XNF8_ERR_NOMEM;
    }

    pthread_t *tids = (pthread_t *)malloc((size_t)threads * sizeof(pthread_t));
    uint64_t cur_sector = 0;
    uint64_t g_done = 0;
    int rc = XNF8_OK;

    while (g_done < num_groups && rc == XNF8_OK) {
        uint32_t ng = (uint32_t)((num_groups - g_done > chunk_groups) ? chunk_groups : (num_groups - g_done));
        uint64_t row_start = g_done * group_rows;
        uint64_t rows_left = nrows - row_start;
        uint64_t max_r = (uint64_t)ng * group_rows;
        uint32_t chunk_rows = (uint32_t)((rows_left < max_r) ? rows_left : max_r);

        size_t read_bytes = (size_t)chunk_rows * XNF8_ROW_BYTES;
        rc = pread_all(in_fd, in_buf, read_bytes, XNF8_HEADER_BYTES + row_start * XNF8_ROW_BYTES);
        if (rc != XNF8_OK) break;

        pack_chunk_ctx_t ctx;
        ctx.in_buf = in_buf;
        ctx.group_rows = group_rows;
        ctx.n_groups = ng;
        ctx.total_rows_in_chunk = chunk_rows;
        ctx.out_slots = out_slots;
        ctx.slot_stride = slot_stride;
        ctx.out_padded_lens = out_lens;
        ctx.verify = verify_roundtrip;
        ctx.rc = XNF8_OK;
        ctx.next_g = 0;
        pthread_mutex_init(&ctx.mu, NULL);

        int n_spawn = (threads > 1) ? threads : 1;
        if (n_spawn == 1 || !tids) {
            pack_worker(&ctx);
        } else {
            for (int t = 0; t < n_spawn; ++t) pthread_create(&tids[t], NULL, pack_worker, &ctx);
            for (int t = 0; t < n_spawn; ++t) pthread_join(tids[t], NULL);
        }
        pthread_mutex_destroy(&ctx.mu);
        if (ctx.rc != XNF8_OK) {
            rc = ctx.rc;
            break;
        }

        size_t wpos = 0;
        for (uint32_t i = 0; i < ng; ++i) {
            if (cur_sector > 0xFFFFFFFFULL) {
                rc = XNF8_ERR_BOUNDS;
                break;
            }
            sector_off[g_done + i] = (uint32_t)cur_sector;
            uint32_t plen = out_lens[i];
            memcpy(write_buf + wpos, out_slots + (size_t)i * slot_stride, plen);
            wpos += plen;
            cur_sector += (uint64_t)(plen / XNF8_SECTOR_ALIGN);
        }
        if (rc != XNF8_OK) break;
        rc = write_all_seq(out_fd, write_buf, wpos);
        g_done += ng;
    }

    if (rc == XNF8_OK) {
        if (cur_sector > 0xFFFFFFFFULL) {
            rc = XNF8_ERR_BOUNDS;
        } else {
            sector_off[num_groups] = (uint32_t)cur_sector;
            uint8_t hdr_buf[XNF8_HEADER_BYTES];
            xnf8_write_header(&hdr, hdr_buf);
            rc = pwrite_all(out_fd, hdr_buf, XNF8_HEADER_BYTES, 0);
            if (rc == XNF8_OK) {
                /* Convert sector_off to little-endian on disk */
                for (uint64_t i = 0; i <= num_groups; ++i) {
                    uint32_t v = sector_off[i];
                    uint8_t le[4];
                    wr_le32(le, v);
                    memcpy(&sector_off[i], le, 4);
                }
                rc = pwrite_all(out_fd, sector_off, (size_t)index_bytes, XNF8_HEADER_BYTES);
            }
            if (rc == XNF8_OK) {
                fsync(out_fd);
                if (out_raw_bytes) *out_raw_bytes = XNF8_HEADER_BYTES + hdr.raw_payload_bytes;
                if (out_xnf8_bytes) *out_xnf8_bytes = data_off + cur_sector * XNF8_SECTOR_ALIGN;
            }
        }
    }

    free(tids);
    free(write_buf);
    free(out_lens);
    free(out_slots);
    free(in_buf);
    close(out_fd);
    free(sector_off);
    close(in_fd);
    return rc;
}

/* ---- Random-access reader (buffered, O_DIRECT / F_NOCACHE, DONTNEED) ---- */

static int pread_aligned_direct(int fd, uint64_t file_size, uint64_t off, size_t need_len, uint8_t *dst) {
    if (need_len == 0u) return XNF8_OK;
    if (!dst || off > file_size || need_len > file_size - off) return XNF8_ERR_BOUNDS;

    uint64_t a_off = off & ~4095ULL;
    size_t lead = (size_t)(off - a_off);
    uint64_t a_end = align_up_u64(off + (uint64_t)need_len, 4096u);
    size_t a_len = (size_t)(a_end - a_off);

    void *abuf = NULL;
    if (posix_memalign(&abuf, 4096u, a_len) != 0 || !abuf) {
        return XNF8_ERR_NOMEM;
    }

    uint8_t *p = (uint8_t *)abuf;
    size_t done = 0u;
    size_t need_end = lead + need_len;
    while (done < a_len) {
        ssize_t n = pread(fd, p + done, a_len - done, (off_t)(a_off + (uint64_t)done));
        if (n < 0) {
            if (errno == EINTR) continue;
            free(abuf);
            return XNF8_ERR_IO;
        }
        if (n == 0) {
            /* Clean short read at EOF is allowed as long as requested bytes were read. */
            if (done >= need_end) break;
            free(abuf);
            return XNF8_ERR_IO;
        }
        done += (size_t)n;
    }
    if (done < need_end) {
        free(abuf);
        return XNF8_ERR_IO;
    }
    memcpy(dst, p + lead, need_len);
    free(abuf);
    return XNF8_OK;
}

int xnf8_open_ex(const char *path, uint32_t open_flags, xnf8_file_t *xf) {
    if (!path || !xf) return XNF8_ERR_ARG;
    memset(xf, 0, sizeof(*xf));
    xf->fd = -1;

    int want_direct = (open_flags & (XNF8_OPEN_DIRECT | XNF8_OPEN_DIRECT_STRICT)) != 0u;
    int strict_direct = (open_flags & XNF8_OPEN_DIRECT_STRICT) != 0u;
    int fd = -1;
    int is_direct = 0;
    struct stat st;
    uint8_t hbuf[XNF8_HEADER_BYTES];
    int hdr_read = 0;

    if (want_direct) {
#if defined(__linux__) && defined(O_DIRECT)
        fd = open(path, O_RDONLY | O_DIRECT);
        if (fd >= 0) {
            if (fstat(fd, &st) == 0 && (uint64_t)st.st_size >= XNF8_HEADER_BYTES &&
                pread_aligned_direct(fd, (uint64_t)st.st_size, 0u, sizeof(hbuf), hbuf) == XNF8_OK) {
                is_direct = 1;
                hdr_read = 1;
            } else {
                close(fd);
                fd = -1;
            }
        }
        if (!is_direct && strict_direct) {
            return XNF8_ERR_IO;
        }
#elif defined(__APPLE__) && defined(F_NOCACHE)
        fd = open(path, O_RDONLY);
        if (fd >= 0) {
            if (fcntl(fd, F_NOCACHE, 1) == 0) {
                is_direct = 1;
            } else if (strict_direct) {
                close(fd);
                return XNF8_ERR_IO;
            }
        } else if (strict_direct) {
            return XNF8_ERR_IO;
        }
#else
        if (strict_direct) {
            return XNF8_ERR_IO;
        }
#endif
    }

    if (fd < 0) {
        fd = open(path, O_RDONLY);
        if (fd < 0) return XNF8_ERR_IO;
        is_direct = 0;
    }

    if (!hdr_read) {
        if (fstat(fd, &st) != 0 || (uint64_t)st.st_size < XNF8_HEADER_BYTES) {
            close(fd);
            return XNF8_ERR_FMT;
        }
        if (is_direct) {
            if (pread_aligned_direct(fd, (uint64_t)st.st_size, 0u, sizeof(hbuf), hbuf) != XNF8_OK) {
                close(fd);
                return XNF8_ERR_IO;
            }
        } else {
            if (pread_all(fd, hbuf, sizeof(hbuf), 0u) != XNF8_OK) {
                close(fd);
                return XNF8_ERR_IO;
            }
        }
    }

    if (!is_direct) {
#ifdef POSIX_FADV_RANDOM
        (void)posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
#endif
    }

    xnf8_header_t h;
    int rc = xnf8_parse_header(hbuf, (uint64_t)st.st_size, &h);
    if (rc != XNF8_OK) {
        close(fd);
        return rc;
    }

    size_t idx_count = (size_t)(h.num_groups + 1u);
    uint32_t *idx = (uint32_t *)malloc(idx_count * sizeof(uint32_t));
    if (!idx) {
        close(fd);
        return XNF8_ERR_NOMEM;
    }
    uint8_t *raw_idx = (uint8_t *)malloc(idx_count * 4u);
    if (!raw_idx) {
        free(idx);
        close(fd);
        return XNF8_ERR_NOMEM;
    }
    if (is_direct) {
        rc = pread_aligned_direct(fd, (uint64_t)st.st_size, h.index_off, idx_count * 4u, raw_idx);
    } else {
        rc = pread_all(fd, raw_idx, idx_count * 4u, h.index_off);
    }
    if (rc != XNF8_OK) {
        free(raw_idx);
        free(idx);
        close(fd);
        return rc;
    }
    for (size_t i = 0; i < idx_count; ++i) idx[i] = rd_le32(raw_idx + i * 4u);
    free(raw_idx);

    xf->fd = fd;
    xf->hdr = h;
    xf->sector_off = idx;
    xf->file_size = (uint64_t)st.st_size;
    xf->open_flags = open_flags;
    xf->is_direct = is_direct;
    return XNF8_OK;
}

int xnf8_open(const char *path, xnf8_file_t *xf) {
    return xnf8_open_ex(path, XNF8_OPEN_BUFFERED, xf);
}

void xnf8_close(xnf8_file_t *xf) {
    if (!xf) return;
    if (xf->fd >= 0) close(xf->fd);
    free(xf->sector_off);
    xf->fd = -1;
    xf->sector_off = NULL;
    xf->open_flags = 0u;
    xf->is_direct = 0;
}

int xnf8_read_group(const xnf8_file_t *xf, uint64_t group_idx, uint8_t *dst_rows, size_t dst_cap) {
    if (!xf || xf->fd < 0 || !dst_rows || group_idx >= xf->hdr.num_groups) return XNF8_ERR_ARG;
    uint64_t row0 = group_idx * xf->hdr.group_rows;
    uint64_t nrows = xf->hdr.hi - xf->hdr.lo;
    uint32_t rows = (uint32_t)((nrows - row0 < xf->hdr.group_rows) ? (nrows - row0) : xf->hdr.group_rows);
    size_t need = (size_t)rows * XNF8_ROW_BYTES;
    if (dst_cap < need) return XNF8_ERR_BOUNDS;

    uint64_t s0 = xf->sector_off[group_idx];
    uint64_t s1 = xf->sector_off[group_idx + 1u];
    if (s1 <= s0) return XNF8_ERR_FMT;
    uint64_t off = xf->hdr.data_off + s0 * xf->hdr.sector_align;
    uint64_t len = (s1 - s0) * xf->hdr.sector_align;
    if (off + len > xf->file_size) return XNF8_ERR_BOUNDS;

    uint8_t stack_buf[XNF8_DEFAULT_GROUP * XNF8_ROW_BYTES + 1024];
    uint8_t *pkt = (len <= sizeof(stack_buf)) ? stack_buf : (uint8_t *)malloc((size_t)len);
    if (!pkt) return XNF8_ERR_NOMEM;
    int rc;
    if (xf->is_direct) {
        rc = pread_aligned_direct(xf->fd, xf->file_size, off, (size_t)len, pkt);
    } else {
        rc = pread_all(xf->fd, pkt, (size_t)len, off);
        if (rc == XNF8_OK && (xf->open_flags & XNF8_OPEN_DONTNEED) != 0u) {
#ifdef POSIX_FADV_DONTNEED
            (void)posix_fadvise(xf->fd, (off_t)off, (off_t)len, POSIX_FADV_DONTNEED);
#endif
        }
    }
    if (rc == XNF8_OK) {
        rc = xnf8_decompress_group(pkt, (size_t)len, rows, dst_rows, dst_cap);
    }
    if (pkt != stack_buf) free(pkt);
    return rc;
}

int xnf8_read_groups_batch(
    const xnf8_file_t *xf,
    const uint64_t *group_ids,
    size_t count,
    uint8_t *dst_rows_buf,
    size_t group_stride,
    size_t *out_unique_reads
) {
    if (out_unique_reads) *out_unique_reads = 0u;
    if (!xf || xf->fd < 0) return XNF8_ERR_ARG;
    if (count == 0u) return XNF8_OK;
    if (!group_ids || !dst_rows_buf) return XNF8_ERR_ARG;
    size_t min_stride = (size_t)xf->hdr.group_rows * XNF8_ROW_BYTES;
    if (group_stride < min_stride) return XNF8_ERR_BOUNDS;

    uint64_t nrows = xf->hdr.hi - xf->hdr.lo;
    size_t unique_reads = 0u;
    for (size_t i = 0u; i < count; ++i) {
        uint64_t gid = group_ids[i];
        if (gid >= xf->hdr.num_groups) return XNF8_ERR_ARG;

        uint64_t row0 = gid * xf->hdr.group_rows;
        uint32_t rows = (uint32_t)((nrows - row0 < xf->hdr.group_rows) ? (nrows - row0) : xf->hdr.group_rows);
        size_t row_bytes = (size_t)rows * XNF8_ROW_BYTES;
        uint8_t *dst = dst_rows_buf + i * group_stride;

        int dup_found = 0;
        for (size_t j = 0u; j < i; ++j) {
            if (group_ids[j] == gid) {
                memcpy(dst, dst_rows_buf + j * group_stride, row_bytes);
                dup_found = 1;
                break;
            }
        }
        if (dup_found) continue;

        int rc = xnf8_read_group(xf, gid, dst, group_stride);
        if (rc != XNF8_OK) return rc;
        ++unique_reads;
    }

    if (out_unique_reads) *out_unique_reads = unique_reads;
    return XNF8_OK;
}

int xnf8_read_rows(const xnf8_file_t *xf, uint64_t local_row_start, uint64_t count, uint8_t *dst_rows) {
    if (!xf || xf->fd < 0 || !dst_rows) return XNF8_ERR_ARG;
    uint64_t nrows = xf->hdr.hi - xf->hdr.lo;
    if (local_row_start + count > nrows) return XNF8_ERR_BOUNDS;
    uint8_t gbuf[XNF8_MAX_GROUP * XNF8_ROW_BYTES];
    uint64_t done = 0;
    while (done < count) {
        uint64_t r = local_row_start + done;
        uint64_t g = r / xf->hdr.group_rows;
        uint64_t in_g = r % xf->hdr.group_rows;
        uint64_t g_total = ((nrows - g * xf->hdr.group_rows) < xf->hdr.group_rows)
                         ? (nrows - g * xf->hdr.group_rows) : xf->hdr.group_rows;
        int rc = xnf8_read_group(xf, g, gbuf, sizeof(gbuf));
        if (rc != XNF8_OK) return rc;
        uint64_t take = g_total - in_g;
        if (take > count - done) take = count - done;
        memcpy(dst_rows + done * XNF8_ROW_BYTES, gbuf + in_g * XNF8_ROW_BYTES, (size_t)(take * XNF8_ROW_BYTES));
        done += take;
    }
    return XNF8_OK;
}

int xnf8_verify_engram_pair(
    const char *in_bin_path,
    const char *xnf8_path,
    uint64_t *out_rows_checked,
    uint64_t *out_bad_rows
) {
    xnf8_file_t xf;
    int rc = xnf8_open(xnf8_path, &xf);
    if (rc != XNF8_OK) return rc;

    int in_fd = open(in_bin_path, O_RDONLY);
    if (in_fd < 0) {
        xnf8_close(&xf);
        return XNF8_ERR_IO;
    }

    uint64_t nrows = xf.hdr.hi - xf.hdr.lo;
    uint64_t bad = 0, checked = 0;
    uint8_t g_dec[XNF8_MAX_GROUP * XNF8_ROW_BYTES];
    uint8_t g_ref[XNF8_MAX_GROUP * XNF8_ROW_BYTES];

    /* Batch-read compressed packets for fast streaming verification */
    for (uint64_t g = 0; g < xf.hdr.num_groups; ++g) {
        uint64_t row0 = g * xf.hdr.group_rows;
        uint32_t rows = (uint32_t)((nrows - row0 < xf.hdr.group_rows) ? (nrows - row0) : xf.hdr.group_rows);
        size_t need = (size_t)rows * XNF8_ROW_BYTES;
        rc = xnf8_read_group(&xf, g, g_dec, sizeof(g_dec));
        if (rc != XNF8_OK) break;
        rc = pread_all(in_fd, g_ref, need, XNF8_HEADER_BYTES + row0 * XNF8_ROW_BYTES);
        if (rc != XNF8_OK) break;
        if (memcmp(g_dec, g_ref, need) != 0) {
            for (uint32_t r = 0; r < rows; ++r) {
                if (memcmp(g_dec + (size_t)r * XNF8_ROW_BYTES, g_ref + (size_t)r * XNF8_ROW_BYTES, XNF8_ROW_BYTES) != 0) {
                    bad++;
                }
            }
        }
        checked += rows;
    }

    close(in_fd);
    xnf8_close(&xf);
    if (out_rows_checked) *out_rows_checked = checked;
    if (out_bad_rows) *out_bad_rows = bad;
    return (rc == XNF8_OK && bad == 0) ? XNF8_OK : (rc != XNF8_OK ? rc : XNF8_ERR_CRC);
}

/* ---- Step-scoped Engram prefetch cache (O(1) generation-stamped reset) ---- */

static inline uint32_t xnf8_step_cache_idx(uint64_t key) {
    uint64_t h = key * 0x9E3779B97F4A7C15ULL;
    h ^= h >> 32;
    return (uint32_t)h & XNF8_STEP_CACHE_MASK;
}

void xnf8_step_cache_init(Xnf8StepPrefetchCache *cache) {
    if (!cache) return;
    memset(cache, 0, sizeof(*cache));
    cache->cur_gen = 1u;
}

void xnf8_step_cache_reset_gen(Xnf8StepPrefetchCache *cache) {
    if (!cache) return;
    cache->cur_gen++;
    if (cache->cur_gen == 0u) {
        /* Safe wraparound: clear only generation stamps, never stale payload bytes */
        for (size_t i = 0u; i < XNF8_STEP_CACHE_SLOTS; ++i) {
            cache->slots[i].gen = 0u;
        }
        cache->cur_gen = 1u;
    }
}

int xnf8_step_cache_put(Xnf8StepPrefetchCache *cache, uint64_t key, const uint8_t *data, size_t len) {
    if (!cache || !data) return XNF8_ERR_ARG;
    if (len > XNF8_ROW_BYTES) return XNF8_ERR_BOUNDS;
    if (cache->cur_gen == 0u) {
        xnf8_step_cache_reset_gen(cache);
    }
    Xnf8StepPrefetchSlot *slot = &cache->slots[xnf8_step_cache_idx(key)];
    slot->key = key;
    slot->gen = cache->cur_gen;
    slot->len = (uint32_t)len;
    if (len > 0u) {
        memcpy(slot->data, data, len);
    }
    return XNF8_OK;
}

int xnf8_step_cache_get(Xnf8StepPrefetchCache *cache, uint64_t key, uint8_t *dst, size_t dst_cap, size_t *out_len) {
    if (!cache || !dst) return XNF8_ERR_ARG;
    if (cache->cur_gen == 0u) {
        cache->misses++;
        return 0;
    }
    const Xnf8StepPrefetchSlot *slot = &cache->slots[xnf8_step_cache_idx(key)];
    if (slot->gen == cache->cur_gen && slot->key == key) {
        if (dst_cap < (size_t)slot->len) return XNF8_ERR_BOUNDS;
        if (slot->len > 0u) {
            memcpy(dst, slot->data, (size_t)slot->len);
        }
        if (out_len) *out_len = (size_t)slot->len;
        cache->hits++;
        return 1;
    }
    cache->misses++;
    return 0;
}
