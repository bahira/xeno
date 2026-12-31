/*
 * core/xeno_e8_codec.h — Q2-H8-HADAMARD: 2.25-bit/w Dual-Scale H8 Lattice Codec
 *
 * SPDX-License-Identifier: MIT
 *
 * Provenance:
 *   Combines bahira/SpearVM (spur_math/closed_forms.py — E8 = D8 U (D8 + 1/2)
 *   Conway-Sloane nearest-lattice decoder), bahira/xeno (xeno_py/fwht.py —
 *   orthonormal Walsh-Hadamard butterfly & core/xeno_spear_policy.h G=64 group
 *   scaling), and bahira/superspear (docs/XENO-TOP50.md #16 — per-channel
 *   activation equalization).
 *
 * Format (EXACT 2.25 bits/weight, iso-budget with Q2-SPEAR):
 *   - 8 weights packed into one uint16_t code (2.00 bits/w):
 *       bits [0..7]  : pattern index into sorted 256-entry L1 LUT (2.0 KiB)
 *                      of positive-octant odd tuples u in {1,3,5}^8 (2*|v|).
 *       bits [8..14] : 7 sign bits (bit j == 1 -> negative coord j, j=0..6).
 *                      Coord 7 sign is uniquely fixed by H8 = D8 + 1/2 parity:
 *                        sum_{j=0..7} signed_u[j] == 0 (mod 4).
 *       bit  [15]    : scale selector (0 -> s0 = 0.72f, 1 -> s1 = 1.22f).
 *   - 1 IEEE-754 FP16 least-squares group scale per G=64 weights (0.25 bits/w).
 *   - Total: 2.00 + 0.25 = 2.25 bits/weight.
 *
 * Header-only strict C99, zero external deps, AVX2 + scalar fallback,
 * -Wall -Wextra -Werror -std=c99 -DNDEBUG -ffp-contract=off safe.
 */

#ifndef XENO_E8_CODEC_H
#define XENO_E8_CODEC_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__) && !defined(XENO_FORCE_SCALAR) && !defined(__CUDA_ARCH__)
#include <immintrin.h>
#define XENO_H8_USE_AVX2 1
#else
#define XENO_H8_USE_AVX2 0
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define XENO_H8_LUT_SIZE 256u
#define XENO_H8_GROUP    64u
#define XENO_H8_S0       0.72f
#define XENO_H8_S1       1.22f

typedef struct {
    uint8_t pat[XENO_H8_LUT_SIZE][8];
} XenoH8Lut;

typedef struct {
    uint32_t n2;
    uint8_t  u[8];
} XenoH8PatItem;

static inline uint16_t xeno_h8_f32_to_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t round = (mant >> (shift - 1u)) & 1u;
        return (uint16_t)(sign | ((mant >> shift) + round));
    }
    if (exp >= 31) {
        if (((x >> 23) & 0xFFu) == 0xFFu && mant != 0u) return (uint16_t)(sign | 0x7E00u);
        return (uint16_t)(sign | 0x7C00u);
    }
    uint32_t h = sign | ((uint32_t)exp << 10) | (mant >> 13);
    if ((mant & 0x1000u) != 0u && ((mant & 0x2FFFu) != 0u)) h += 1u;
    return (uint16_t)h;
}

static inline float xeno_h8_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t x;
    if (exp == 0u) {
        if (mant == 0u) {
            x = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            x = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        x = sign | 0x7F800000u | (mant << 13);
    } else {
        x = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &x, 4);
    return f;
}

static inline int xeno_h8_pat_cmp(const void *pa, const void *pb) {
    const XenoH8PatItem *a = (const XenoH8PatItem *)pa;
    const XenoH8PatItem *b = (const XenoH8PatItem *)pb;
    if (a->n2 != b->n2) return (a->n2 < b->n2) ? -1 : 1;
    for (int i = 0; i < 8; ++i) {
        if (a->u[i] != b->u[i]) return (a->u[i] < b->u[i]) ? -1 : 1;
    }
    return 0;
}

/* Lexicographic comparator used for binary search on the final 256-entry LUT.
 * We sort the selected 256 patterns lexicographically by u[0..7] so lookup is O(8). */
static inline int xeno_h8_u8_cmp(const void *pa, const void *pb) {
    const uint8_t *a = (const uint8_t *)pa;
    const uint8_t *b = (const uint8_t *)pb;
    for (int i = 0; i < 8; ++i) {
        if (a[i] != b[i]) return (a[i] < b[i]) ? -1 : 1;
    }
    return 0;
}

static inline void xeno_h8_init_lut(XenoH8Lut *lut) {
    static const uint8_t vals[3] = {1u, 3u, 5u};
    XenoH8PatItem items[512];
    uint32_t count = 0u;
    /* Enumerate all u in {1,3,5}^8 with sum(u_i^2) <= 48 (451 tuples total). */
    for (uint32_t code = 0u; code < 6561u; ++code) {
        uint32_t t = code;
        uint32_t n2 = 0u;
        uint8_t u[8];
        for (int i = 7; i >= 0; --i) {
            uint8_t v = vals[t % 3u];
            t /= 3u;
            u[i] = v;
            n2 += (uint32_t)v * (uint32_t)v;
        }
        if (n2 <= 48u && count < 512u) {
            items[count].n2 = n2;
            memcpy(items[count].u, u, 8);
            count++;
        }
    }
    qsort(items, count, sizeof(XenoH8PatItem), xeno_h8_pat_cmp);
    for (uint32_t i = 0u; i < XENO_H8_LUT_SIZE; ++i) {
        memcpy(lut->pat[i], items[i].u, 8);
    }
    qsort(lut->pat, XENO_H8_LUT_SIZE, 8u, xeno_h8_u8_cmp);
}

static inline int xeno_h8_find_pat(const XenoH8Lut *lut, const uint8_t u_abs[8]) {
    int lo = 0;
    int hi = (int)XENO_H8_LUT_SIZE - 1;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        int c = 0;
        for (int i = 0; i < 8; ++i) {
            if (lut->pat[mid][i] != u_abs[i]) {
                c = (lut->pat[mid][i] < u_abs[i]) ? -1 : 1;
                break;
            }
        }
        if (c == 0) return mid;
        if (c < 0) lo = mid + 1;
        else hi = mid - 1;
    }
    return -1;
}

static inline void xeno_h8_project_d8_8f(const float x[8], int y[8]) {
    int sum = 0;
    int best_i = 0;
    float best_abs = -1.0f;
    float best_diff = 0.0f;
    for (int i = 0; i < 8; ++i) {
        float r = floorf(x[i] + 0.5f);
        int yi = (int)r;
        y[i] = yi;
        sum += yi;
        float d = x[i] - r;
        float ad = fabsf(d);
        if (ad > best_abs) {
            best_abs = ad;
            best_diff = d;
            best_i = i;
        }
    }
    if ((sum & 1) != 0) {
        y[best_i] += (best_diff >= 0.0f) ? 1 : -1;
    }
}

/* Projects x[8] onto H8 = D8 + 1/2 and writes odd integers out_u[8] = 2 * v
 * satisfying sum(out_u[i]) == 0 (mod 4). */
static inline void xeno_h8_project_8f(const float x[8], int out_u[8]) {
    float shifted[8];
    int d8[8];
    for (int i = 0; i < 8; ++i) shifted[i] = x[i] - 0.5f;
    xeno_h8_project_d8_8f(shifted, d8);
    for (int i = 0; i < 8; ++i) out_u[i] = 2 * d8[i] + 1;
}

static inline uint16_t xeno_h8_pack_code(uint8_t pat_idx, const int u_signed[8], uint32_t scale_sel) {
    uint16_t sign7 = 0u;
    for (int j = 0; j < 7; ++j) {
        if (u_signed[j] < 0) sign7 |= (uint16_t)(1u << j);
    }
    return (uint16_t)((uint16_t)pat_idx | (uint16_t)(sign7 << 8) | (uint16_t)((scale_sel & 1u) << 15));
}

static inline void xeno_h8_decode_signed_u(const XenoH8Lut *lut, uint16_t code, int signed_u[8]) {
    const uint8_t *p = lut->pat[code & 0xFFu];
    uint32_t sign7 = (code >> 8) & 0x7Fu;
    int sum06 = 0;
    for (int j = 0; j < 7; ++j) {
        int val = (int)p[j];
        if ((sign7 >> j) & 1u) val = -val;
        signed_u[j] = val;
        sum06 += val;
    }
    int u7 = (int)p[7];
    signed_u[7] = (((sum06 + u7) & 3) == 0) ? u7 : -u7;
}

static inline void xeno_h8_decode_block8(
    const XenoH8Lut *lut,
    uint16_t         code,
    float            group_scale,
    float            out8[8]
) {
    int su[8];
    xeno_h8_decode_signed_u(lut, code, su);
    float s = ((code & 0x8000u) ? XENO_H8_S1 : XENO_H8_S0) * 0.5f * group_scale;
    for (int j = 0; j < 8; ++j) {
        out8[j] = (float)su[j] * s;
    }
}

static inline void xeno_h8_encode_block8(
    const XenoH8Lut *lut,
    const float      x8[8],
    uint16_t        *best_code_out,
    float            recon8_out[8]
) {
    static const float scales[2] = {XENO_H8_S0, XENO_H8_S1};
    static const float shrinks[6] = {1.0f, 0.85f, 0.70f, 0.55f, 0.40f, 0.25f};
    float best_err = 1e30f;
    uint16_t best_code = 0u;
    float best_rec[8];
    memset(best_rec, 0, sizeof(best_rec));

    for (uint32_t si = 0u; si < 2u; ++si) {
        float inv_s = 1.0f / scales[si];
        int chosen_u[8] = {1, 1, 1, 1, 1, 1, 1, 1};
        int pat_idx = -1;
        for (int k = 0; k < 6; ++k) {
            float xs[8];
            int u[8];
            uint8_t ua[8];
            int range_ok = 1;
            float mult = inv_s * shrinks[k];
            for (int j = 0; j < 8; ++j) xs[j] = x8[j] * mult;
            xeno_h8_project_8f(xs, u);
            for (int j = 0; j < 8; ++j) {
                int av = (u[j] < 0) ? -u[j] : u[j];
                if (av > 5) {
                    range_ok = 0;
                    break;
                }
                ua[j] = (uint8_t)av;
            }
            if (range_ok) {
                int idx = xeno_h8_find_pat(lut, ua);
                if (idx >= 0) {
                    memcpy(chosen_u, u, sizeof(chosen_u));
                    pat_idx = idx;
                    break;
                }
            }
        }
        if (pat_idx < 0) {
            uint8_t ones[8] = {1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u};
            pat_idx = xeno_h8_find_pat(lut, ones);
            if (pat_idx < 0) pat_idx = 0;
            int sum06 = 0;
            for (int j = 0; j < 7; ++j) {
                chosen_u[j] = (x8[j] >= 0.0f) ? 1 : -1;
                sum06 += chosen_u[j];
            }
            chosen_u[7] = (((sum06 + 1) & 3) == 0) ? 1 : -1;
        }
        uint16_t code = xeno_h8_pack_code((uint8_t)pat_idx, chosen_u, si);
        float rec[8];
        xeno_h8_decode_block8(lut, code, 1.0f, rec);
        float err = 0.0f;
        for (int j = 0; j < 8; ++j) {
            float d = x8[j] - rec[j];
            err += d * d;
        }
        if (err < best_err) {
            best_err = err;
            best_code = code;
            memcpy(best_rec, rec, sizeof(best_rec));
        }
    }
    *best_code_out = best_code;
    if (recon8_out) memcpy(recon8_out, best_rec, sizeof(best_rec));
}

static inline uint64_t xeno_h8_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline void xeno_rademacher_flip_f32(float *x, uint32_t n, uint64_t seed) {
    uint64_t st = seed;
    uint32_t i = 0u;
    while (i < n) {
        uint64_t bits = xeno_h8_splitmix64(&st);
        uint32_t lim = (i + 64u <= n) ? 64u : (n - i);
        for (uint32_t b = 0u; b < lim; ++b) {
            if ((bits >> b) & 1ULL) x[i + b] = -x[i + b];
        }
        i += lim;
    }
}

/* Orthonormal in-place Walsh-Hadamard transform (n must be a power of 2). */
static inline int xeno_fwht_inplace_f32(float *x, uint32_t n) {
    if (!x || n == 0u || (n & (n - 1u)) != 0u) return -1;
    for (uint32_t h = 1u; h < n; h <<= 1) {
        uint32_t step = h << 1;
        for (uint32_t base = 0u; base < n; base += step) {
#if XENO_H8_USE_AVX2
            uint32_t j = 0u;
            if (h >= 8u) {
                for (; j + 8u <= h; j += 8u) {
                    __m256 a = _mm256_loadu_ps(x + base + j);
                    __m256 b = _mm256_loadu_ps(x + base + h + j);
                    _mm256_storeu_ps(x + base + j, _mm256_add_ps(a, b));
                    _mm256_storeu_ps(x + base + h + j, _mm256_sub_ps(a, b));
                }
            }
            for (; j < h; ++j) {
                float a = x[base + j];
                float b = x[base + h + j];
                x[base + j] = a + b;
                x[base + h + j] = a - b;
            }
#else
            for (uint32_t j = 0u; j < h; ++j) {
                float a = x[base + j];
                float b = x[base + h + j];
                x[base + j] = a + b;
                x[base + h + j] = a - b;
            }
#endif
        }
    }
    float inv_sqrt_n = 1.0f / sqrtf((float)n);
#if XENO_H8_USE_AVX2
    __m256 vs = _mm256_set1_ps(inv_sqrt_n);
    uint32_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), vs));
    }
    for (; i < n; ++i) x[i] *= inv_sqrt_n;
#else
    for (uint32_t i = 0u; i < n; ++i) x[i] *= inv_sqrt_n;
#endif
    return 0;
}

static inline int xeno_h8_pack_matrix_plain(
    const XenoH8Lut *lut,
    const float     *W,
    uint32_t         M,
    uint32_t         K,
    uint16_t        *out_codes,
    uint16_t        *out_scales_f16
) {
    if (!lut || !W || !out_codes || !out_scales_f16 || (K % XENO_H8_GROUP) != 0u) return -1;
    const uint32_t n_grp = K / XENO_H8_GROUP;
    const uint32_t n_blk = K / 8u;
    for (uint32_t m = 0u; m < M; ++m) {
        const float *row = W + (size_t)m * (size_t)K;
        uint16_t *rcodes = out_codes + (size_t)m * (size_t)n_blk;
        uint16_t *rscales = out_scales_f16 + (size_t)m * (size_t)n_grp;
        for (uint32_t g = 0u; g < n_grp; ++g) {
            const float *wg = row + (size_t)g * XENO_H8_GROUP;
            double sum2 = 0.0;
            for (uint32_t j = 0u; j < XENO_H8_GROUP; ++j) sum2 += (double)wg[j] * (double)wg[j];
            float rms = (float)sqrt(sum2 / (double)XENO_H8_GROUP + 1e-12);
            float inv_rms = 1.0f / rms;
            float rec[XENO_H8_GROUP];
            for (uint32_t b = 0u; b < 8u; ++b) {
                float x8[8];
                for (uint32_t j = 0u; j < 8u; ++j) x8[j] = wg[b * 8u + j] * inv_rms;
                uint16_t code;
                xeno_h8_encode_block8(lut, x8, &code, rec + b * 8u);
                rcodes[g * 8u + b] = code;
            }
            /* Optimal least-squares group scale folded into fp16 (zero extra bits). */
            double wp = 0.0, pp = 0.0;
            for (uint32_t j = 0u; j < XENO_H8_GROUP; ++j) {
                wp += (double)wg[j] * (double)rec[j];
                pp += (double)rec[j] * (double)rec[j];
            }
            float alpha = (float)(wp / (pp + 1e-12));
            rscales[g] = xeno_h8_f32_to_f16(alpha);
        }
    }
    return 0;
}

static inline int xeno_h8_pack_matrix_fwht(
    const XenoH8Lut *lut,
    const float     *W,
    uint32_t         M,
    uint32_t         K,
    uint64_t         seed,
    uint16_t        *out_codes,
    uint16_t        *out_scales_f16
) {
    if (!lut || !W || !out_codes || !out_scales_f16 ||
        K == 0u || (K & (K - 1u)) != 0u || (K % XENO_H8_GROUP) != 0u) {
        return -1;
    }
    float *row_rot = (float *)malloc((size_t)K * sizeof(float));
    if (!row_rot) return -2;
    const uint32_t n_grp = K / XENO_H8_GROUP;
    const uint32_t n_blk = K / 8u;
    for (uint32_t m = 0u; m < M; ++m) {
        memcpy(row_rot, W + (size_t)m * (size_t)K, (size_t)K * sizeof(float));
        xeno_rademacher_flip_f32(row_rot, K, seed);
        xeno_fwht_inplace_f32(row_rot, K);
        xeno_h8_pack_matrix_plain(
            lut, row_rot, 1u, K,
            out_codes + (size_t)m * (size_t)n_blk,
            out_scales_f16 + (size_t)m * (size_t)n_grp
        );
    }
    free(row_rot);
    return 0;
}

static inline void xeno_h8_unpack_row(
    const XenoH8Lut *lut,
    const uint16_t  *codes,
    const uint16_t  *scales_f16,
    uint32_t         K,
    float           *out_row
) {
    const uint32_t n_grp = K / XENO_H8_GROUP;
    for (uint32_t g = 0u; g < n_grp; ++g) {
        float sc = xeno_h8_f16_to_f32(scales_f16[g]);
        for (uint32_t b = 0u; b < 8u; ++b) {
            xeno_h8_decode_block8(lut, codes[g * 8u + b], sc, out_row + g * XENO_H8_GROUP + b * 8u);
        }
    }
}

/* Fused rotated-domain GEMV: transforms x ONCE via FWHT(D*x), then computes
 * y[m] = <W_rot[m], x_rot> directly from 2.25-bit H8 codes (zero inverse-FWHT). */
static inline int xeno_h8_gemv_fwht_f32(
    const XenoH8Lut *lut,
    const uint16_t  *codes,
    const uint16_t  *scales_f16,
    const float     *x,
    float           *y,
    uint32_t         M,
    uint32_t         K,
    uint64_t         seed
) {
    if (!lut || !codes || !scales_f16 || !x || !y ||
        K == 0u || (K & (K - 1u)) != 0u || (K % XENO_H8_GROUP) != 0u) {
        return -1;
    }
    float *x_rot = (float *)malloc((size_t)K * sizeof(float));
    if (!x_rot) return -2;
    memcpy(x_rot, x, (size_t)K * sizeof(float));
    xeno_rademacher_flip_f32(x_rot, K, seed);
    xeno_fwht_inplace_f32(x_rot, K);

    const uint32_t n_grp = K / XENO_H8_GROUP;
    const uint32_t n_blk = K / 8u;
    for (uint32_t m = 0u; m < M; ++m) {
        const uint16_t *rcodes = codes + (size_t)m * (size_t)n_blk;
        const uint16_t *rscales = scales_f16 + (size_t)m * (size_t)n_grp;
        float row_acc = 0.0f;
        for (uint32_t g = 0u; g < n_grp; ++g) {
            float gs = xeno_h8_f16_to_f32(rscales[g]) * 0.5f;
            float g_acc0 = 0.0f;
            float g_acc1 = 0.0f;
            const float *xg = x_rot + (size_t)g * XENO_H8_GROUP;
            for (uint32_t b = 0u; b < 8u; ++b) {
                uint16_t code = rcodes[g * 8u + b];
                int su[8];
                xeno_h8_decode_signed_u(lut, code, su);
                const float *xb = xg + b * 8u;
                float dot = (float)su[0] * xb[0] + (float)su[1] * xb[1]
                          + (float)su[2] * xb[2] + (float)su[3] * xb[3]
                          + (float)su[4] * xb[4] + (float)su[5] * xb[5]
                          + (float)su[6] * xb[6] + (float)su[7] * xb[7];
                if (code & 0x8000u) g_acc1 += dot;
                else                g_acc0 += dot;
            }
            row_acc += gs * (XENO_H8_S0 * g_acc0 + XENO_H8_S1 * g_acc1);
        }
        y[m] = row_acc;
    }
    free(x_rot);
    return 0;
}

/* Per-channel activation equalization (superspear XENO-TOP50 #16 / SmoothQuant-style):
 *   s[j] = act_amax[j]^alpha / w_col_amax[j]^(1 - alpha)
 *   W_eq[:, j] = W[:, j] * s[j],  x_eq[j] = x[j] * inv_s[j]  (exact identity pre-quant). */
static inline void xeno_equalize_channels_f32(
    const float *W,
    const float *act_amax,
    uint32_t     M,
    uint32_t     K,
    float        alpha,
    float       *W_eq,
    float       *inv_s
) {
    for (uint32_t j = 0u; j < K; ++j) {
        float wmax = 1e-6f;
        for (uint32_t m = 0u; m < M; ++m) {
            float av = fabsf(W[(size_t)m * (size_t)K + j]);
            if (av > wmax) wmax = av;
        }
        float amax = (act_amax && act_amax[j] > 1e-6f) ? act_amax[j] : 1e-6f;
        float s = powf(amax, alpha) / powf(wmax, 1.0f - alpha);
        if (!(s > 1e-6f) || !isfinite(s)) s = 1.0f;
        if (inv_s) inv_s[j] = 1.0f / s;
        for (uint32_t m = 0u; m < M; ++m) {
            W_eq[(size_t)m * (size_t)K + j] = W[(size_t)m * (size_t)K + j] * s;
        }
    }
}

#ifdef __cplusplus
}
#endif

#endif /* XENO_E8_CODEC_H */
