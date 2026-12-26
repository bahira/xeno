/*
 * core/xeno_hkv_l4.h — XENO-HKV L4 Cold KV Archive, Sound Box-Bound B&B,
 * Zero-State L1-Exit Admission Gate & Tomography Allocator (Header-Only C99)
 *
 * SPDX-License-Identifier: MIT
 *
 * Clean-room design inspired by HorizonKV (MIT) and upgraded with:
 *   1. Sound IEEE-754 outward-rounded bounding boxes:
 *      bscale = f32_up(amax / 127.0)  => |x| / bscale <= 127.0 always (no clip-to-127 bug)
 *      bmin   = floor(xmin / bscale)  (in [-127, 127])
 *      bmax   = ceil(xmax / bscale)   (in [-127, 127])
 *      UB(q,b) computed in double with outward rounding so UB >= max_{t in b} (q . k_hat_t).
 *   2. Exact Branch-and-Bound stopping (UB[b] < tau) when max_blocks_cap == 0 (0 recall misses).
 *   3. Portable Direct-I/O hints: F_NOCACHE on macOS, POSIX_FADV_DONTNEED (+ optional O_DIRECT) on Linux.
 *   4. Coalesced contiguous pread() runs + Castagnoli CRC32C per-block tamper detection.
 *   5. Contiguous span expansion [-expand_lo..+expand_hi] with deduplication & clamping.
 *   6. Zero-state strictly-causal L1-exit features (t-1, t, t+1) + 6 scalars + SiLU 2-layer MLP.
 *   7. Tomography-weighted power-law group slot allocator + top-frac L4 mask.
 *
 * Pure C99 (-Wall -Wextra -Werror -std=c99 -DNDEBUG -ffp-contract=off safe),
 * portable AVX2 / scalar fallback, zero external deps.
 */

#ifndef XENO_HKV_L4_H
#define XENO_HKV_L4_H

#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !defined(_WIN32)
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#endif

#if defined(__AVX2__) && !defined(XENO_FORCE_SCALAR)
#include <immintrin.h>
#define XENO_HKV_USE_AVX2 1
#else
#define XENO_HKV_USE_AVX2 0
#endif

#if defined(__cplusplus)
extern "C" {
#endif

/* ============================================================================
 * Constants & Flags
 * ========================================================================== */

#define XENO_HKV_BLOCK_TOKS      16u
#define XENO_HKV_MAGIC           0x314B4858u /* "XHK1" LE */
#define XENO_HKV_FEAT_SCALARS    6u

#define XENO_HKV_FLAG_NOCACHE    (1u << 0) /* macOS F_NOCACHE */
#define XENO_HKV_FLAG_DONTNEED   (1u << 1) /* Linux POSIX_FADV_DONTNEED */
#define XENO_HKV_FLAG_DIRECT     (1u << 2) /* Linux O_DIRECT best-effort (currently advisory) */
#define XENO_HKV_FLAG_DEFAULT    (XENO_HKV_FLAG_NOCACHE | XENO_HKV_FLAG_DONTNEED)

#define XENO_HKV_OK              0
#define XENO_HKV_ERR_ARG        -1
#define XENO_HKV_ERR_CORRUPT    -2
#define XENO_HKV_ERR_IO         -3
#define XENO_HKV_ERR_OOM        -4
#define XENO_HKV_ERR_NOSPACE    -5

/* ============================================================================
 * IEEE-754 Outward Rounding & Castagnoli CRC32C
 * ========================================================================== */

static inline float xeno_hkv_f32_down(double x) {
    float f = (float)x;
    if ((double)f > x) {
        uint32_t u;
        memcpy(&u, &f, sizeof(u));
        if (f > 0.0f) {
            u -= 1u;
        } else if (f < 0.0f) {
            u += 1u;
        } else {
            u = 0x80000001u; /* -min_subnormal */
        }
        memcpy(&f, &u, sizeof(f));
    }
    return f;
}

static inline float xeno_hkv_f32_up(double x) {
    float f = (float)x;
    if ((double)f < x) {
        uint32_t u;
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

static inline uint32_t xeno_hkv_crc32c_update(uint32_t crc, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    size_t i;
    int b;
    crc = ~crc;
    for (i = 0; i < len; ++i) {
        crc ^= (uint32_t)p[i];
        for (b = 0; b < 8; ++b) {
            uint32_t mask = (uint32_t)-(int32_t)(crc & 1u);
            crc = (crc >> 1) ^ (0x82F63B78u & mask);
        }
    }
    return ~crc;
}

static inline uint32_t xeno_hkv_crc32c(const void *data, size_t len) {
    return xeno_hkv_crc32c_update(0u, data, len);
}

static inline void xeno_hkv_fadvise_dontneed(int fd, int64_t off, int64_t len) {
#if !defined(_WIN32) && defined(POSIX_FADV_DONTNEED)
    if (fd >= 0 && len > 0) {
        (void)posix_fadvise(fd, (off_t)off, (off_t)len, POSIX_FADV_DONTNEED);
    }
#else
    (void)fd;
    (void)off;
    (void)len;
#endif
}

static inline void xeno_hkv_apply_nocache(int fd, uint32_t flags) {
#if defined(__APPLE__) && defined(F_NOCACHE)
    if ((flags & XENO_HKV_FLAG_NOCACHE) != 0u && fd >= 0) {
        (void)fcntl(fd, F_NOCACHE, 1);
    }
#else
    (void)fd;
    (void)flags;
#endif
}

/* Safe full pwrite/pread wrappers handling partial I/O & EINTR on POSIX. */
static inline int xeno_hkv_pwrite_all(int fd, const void *buf, size_t len, uint64_t off) {
#if defined(_WIN32)
    (void)fd; (void)buf; (void)len; (void)off;
    return XENO_HKV_ERR_IO;
#else
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t w = pwrite(fd, p + done, len - done, (off_t)(off + done));
        if (w < 0) {
            if (errno == EINTR) continue;
            return XENO_HKV_ERR_IO;
        }
        if (w == 0) return XENO_HKV_ERR_IO;
        done += (size_t)w;
    }
    return XENO_HKV_OK;
#endif
}

static inline int xeno_hkv_pread_all(int fd, void *buf, size_t len, uint64_t off) {
#if defined(_WIN32)
    (void)fd; (void)buf; (void)len; (void)off;
    return XENO_HKV_ERR_IO;
#else
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t r = pread(fd, p + done, len - done, (off_t)(off + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return XENO_HKV_ERR_IO;
        }
        if (r == 0) return XENO_HKV_ERR_IO;
        done += (size_t)r;
    }
    return XENO_HKV_OK;
#endif
}

/* ============================================================================
 * Data Structures
 * ========================================================================== */

typedef struct XenoHkvBoxHeader {
    uint32_t magic;
    float    bscale;
    float    max_kscale;
    uint32_t count;
    uint32_t crc32c;
} XenoHkvBoxHeader;

typedef struct XenoHkvQueryStats {
    uint32_t blocks_total;
    uint32_t blocks_opened;
    uint32_t blocks_pruned;
    uint32_t pread_calls;
    uint64_t bytes_read;
    int      exact_cert; /* 1 when certified B&B stopped cleanly (no cap truncation) */
} XenoHkvQueryStats;

typedef struct XenoHkvArchive {
#if defined(_WIN32)
    FILE     *blk_fp;
    FILE     *box_fp;
#else
    int       blk_fd;
    int       box_fd;
#endif
    char      blk_path[512];
    char      box_path[512];
    uint32_t  d_h;
    uint32_t  flags;
    uint32_t  n_blocks;
    uint64_t  n_tok;
    uint32_t  tail_n;
    size_t    blk_bytes;
    size_t    box_bytes;

    /* Staging tail (< XENO_HKV_BLOCK_TOKS) */
    int8_t   *tail_k;   /* [B * D] */
    int8_t   *tail_v;   /* [B * D] */
    float    *tail_ks;  /* [B] */
    float    *tail_vs;  /* [B] */
    int32_t  *tail_pos; /* [B] */
    uint8_t  *blk_buf;  /* scratch [blk_bytes] */
    uint8_t  *box_buf;  /* scratch [box_bytes] */
} XenoHkvArchive;

static inline int xeno_hkv_io_pwrite(
    const XenoHkvArchive *arch,
    int                   is_box,
    const void           *buf,
    size_t                len,
    uint64_t              off
) {
#if defined(_WIN32)
    FILE *fp = is_box ? arch->box_fp : arch->blk_fp;
    if (!fp) return XENO_HKV_ERR_IO;
    if (_fseeki64(fp, (long long)off, SEEK_SET) != 0) return XENO_HKV_ERR_IO;
    if (len > 0u && fwrite(buf, 1u, len, fp) != len) return XENO_HKV_ERR_IO;
    if (fflush(fp) != 0) return XENO_HKV_ERR_IO;
    return XENO_HKV_OK;
#else
    int fd = is_box ? arch->box_fd : arch->blk_fd;
    int rc = xeno_hkv_pwrite_all(fd, buf, len, off);
    if (rc == XENO_HKV_OK && (arch->flags & XENO_HKV_FLAG_DONTNEED) != 0u) {
        xeno_hkv_fadvise_dontneed(fd, (int64_t)off, (int64_t)len);
    }
    return rc;
#endif
}

static inline int xeno_hkv_io_pread(
    const XenoHkvArchive *arch,
    int                   is_box,
    void                 *buf,
    size_t                len,
    uint64_t              off
) {
#if defined(_WIN32)
    FILE *fp = is_box ? arch->box_fp : arch->blk_fp;
    if (!fp) return XENO_HKV_ERR_IO;
    if (_fseeki64(fp, (long long)off, SEEK_SET) != 0) return XENO_HKV_ERR_IO;
    if (len > 0u && fread(buf, 1u, len, fp) != len) return XENO_HKV_ERR_IO;
    return XENO_HKV_OK;
#else
    int fd = is_box ? arch->box_fd : arch->blk_fd;
    int rc = xeno_hkv_pread_all(fd, buf, len, off);
    if (rc == XENO_HKV_OK && (arch->flags & XENO_HKV_FLAG_DONTNEED) != 0u) {
        xeno_hkv_fadvise_dontneed(fd, (int64_t)off, (int64_t)len);
    }
    return rc;
#endif
}

static inline size_t xeno_hkv_block_byte_size(uint32_t d_h) {
    const size_t B = (size_t)XENO_HKV_BLOCK_TOKS;
    const size_t D = (size_t)d_h;
    /* Layout: k[B*D] + v[B*D] + ks[B*4] + vs[B*4] + pos[B*4] */
    return B * D + B * D + B * sizeof(float) * 2u + B * sizeof(int32_t);
}

static inline size_t xeno_hkv_box_byte_size(uint32_t d_h) {
    /* Layout: XenoHkvBoxHeader + bmin[D] + bmax[D] */
    return sizeof(XenoHkvBoxHeader) + (size_t)d_h * 2u;
}

/* ============================================================================
 * Sound Box-Bound Dot Products (AVX2 + Portable Scalar)
 * ========================================================================== */

static inline double xeno_hkv_box_ub_f32(
    const float  *q,
    const int8_t *bmin,
    const int8_t *bmax,
    float         bscale,
    uint32_t      d_h
) {
    double acc = 0.0;
    uint32_t i = 0;

#if XENO_HKV_USE_AVX2
    __m256d acc_d = _mm256_setzero_pd();
    const __m256 zero = _mm256_setzero_ps();
    for (; i + 8u <= d_h; i += 8u) {
        __m256 qv = _mm256_loadu_ps(q + i);
        __m128i lo8 = _mm_loadl_epi64((const __m128i *)(const void *)(bmin + i));
        __m128i hi8 = _mm_loadl_epi64((const __m128i *)(const void *)(bmax + i));
        __m256i lo32 = _mm256_cvtepi8_epi32(lo8);
        __m256i hi32 = _mm256_cvtepi8_epi32(hi8);
        __m256 lof = _mm256_cvtepi32_ps(lo32);
        __m256 hif = _mm256_cvtepi32_ps(hi32);
        __m256 mask = _mm256_cmp_ps(qv, zero, _CMP_GE_OQ);
        __m256 chosen = _mm256_blendv_ps(lof, hif, mask);
        __m256d q_lo = _mm256_cvtps_pd(_mm256_castps256_ps128(qv));
        __m256d q_hi = _mm256_cvtps_pd(_mm256_extractf128_ps(qv, 1));
        __m256d c_lo = _mm256_cvtps_pd(_mm256_castps256_ps128(chosen));
        __m256d c_hi = _mm256_cvtps_pd(_mm256_extractf128_ps(chosen, 1));
        acc_d = _mm256_add_pd(acc_d, _mm256_mul_pd(q_lo, c_lo));
        acc_d = _mm256_add_pd(acc_d, _mm256_mul_pd(q_hi, c_hi));
    }
    {
        double tmp[4];
        _mm256_storeu_pd(tmp, acc_d);
        acc = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
    }
#endif

    for (; i < d_h; ++i) {
        double qv = (double)q[i];
        int8_t b = (qv >= 0.0) ? bmax[i] : bmin[i];
        acc += qv * (double)b;
    }

    double ub = acc * (double)bscale;
    /* Outward IEEE-754 inflation to absorb double/float32 dot rounding */
    double eps = ((double)d_h + 4.0) * 1.1920928955078125e-7;
    double pad = fabs(ub) * eps + 1e-12;
    return ub + pad;
}

static inline double xeno_hkv_box_ub_fp32_exact(
    const float  *q,
    const int8_t *bmin,
    const int8_t *bmax,
    float         bscale,
    float         max_kscale,
    uint32_t      d_h
) {
    double q_l1 = 0.0;
    uint32_t i;
    for (i = 0; i < d_h; ++i) {
        q_l1 += fabs((double)q[i]);
    }
    double ub_hat = xeno_hkv_box_ub_f32(q, bmin, bmax, bscale, d_h);
    double quant_err = 0.5 * (double)max_kscale * q_l1;
    double extra = (fabs(ub_hat) + quant_err) * ((double)d_h + 4.0) * 1.1920928955078125e-7 + 1e-12;
    return ub_hat + quant_err + extra;
}

static inline float xeno_hkv_dot_q_i8_f32(
    const float  *q,
    const int8_t *k_i8,
    float         ks,
    uint32_t      d_h
) {
    double acc = 0.0;
    uint32_t i = 0;
#if XENO_HKV_USE_AVX2
    __m256d acc_d = _mm256_setzero_pd();
    for (; i + 8u <= d_h; i += 8u) {
        __m256 qv = _mm256_loadu_ps(q + i);
        __m128i k8 = _mm_loadl_epi64((const __m128i *)(const void *)(k_i8 + i));
        __m256 kf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(k8));
        __m256d q_lo = _mm256_cvtps_pd(_mm256_castps256_ps128(qv));
        __m256d q_hi = _mm256_cvtps_pd(_mm256_extractf128_ps(qv, 1));
        __m256d k_lo = _mm256_cvtps_pd(_mm256_castps256_ps128(kf));
        __m256d k_hi = _mm256_cvtps_pd(_mm256_extractf128_ps(kf, 1));
        acc_d = _mm256_add_pd(acc_d, _mm256_mul_pd(q_lo, k_lo));
        acc_d = _mm256_add_pd(acc_d, _mm256_mul_pd(q_hi, k_hi));
    }
    {
        double tmp[4];
        _mm256_storeu_pd(tmp, acc_d);
        acc = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
    }
#endif
    for (; i < d_h; ++i) {
        acc += (double)q[i] * (double)k_i8[i];
    }
    return (float)(acc * (double)ks);
}

/* ============================================================================
 * Archive Lifecycle & Quantized Flush
 * ========================================================================== */

static inline void xeno_hkv_archive_close(XenoHkvArchive *arch, int unlink_files) {
    if (!arch) return;
#if defined(_WIN32)
    if (arch->blk_fp) {
        (void)fclose(arch->blk_fp);
        arch->blk_fp = NULL;
    }
    if (arch->box_fp) {
        (void)fclose(arch->box_fp);
        arch->box_fp = NULL;
    }
    if (unlink_files) {
        if (arch->blk_path[0] != '\0') (void)remove(arch->blk_path);
        if (arch->box_path[0] != '\0') (void)remove(arch->box_path);
    }
#else
    if (arch->blk_fd >= 0) {
        (void)close(arch->blk_fd);
        arch->blk_fd = -1;
    }
    if (arch->box_fd >= 0) {
        (void)close(arch->box_fd);
        arch->box_fd = -1;
    }
    if (unlink_files) {
        if (arch->blk_path[0] != '\0') (void)unlink(arch->blk_path);
        if (arch->box_path[0] != '\0') (void)unlink(arch->box_path);
    }
#endif
    free(arch->tail_k);
    free(arch->tail_v);
    free(arch->tail_ks);
    free(arch->tail_vs);
    free(arch->tail_pos);
    free(arch->blk_buf);
    free(arch->box_buf);
    memset(arch, 0, sizeof(*arch));
#if !defined(_WIN32)
    arch->blk_fd = -1;
    arch->box_fd = -1;
#endif
}

static inline int xeno_hkv_archive_open(
    XenoHkvArchive *arch,
    const char     *path_prefix,
    uint32_t        d_h,
    uint32_t        flags
) {
    if (!arch || !path_prefix || d_h == 0u || d_h > 4096u) {
        return XENO_HKV_ERR_ARG;
    }
    memset(arch, 0, sizeof(*arch));
#if !defined(_WIN32)
    arch->blk_fd = -1;
    arch->box_fd = -1;
#endif
    arch->d_h = d_h;
    arch->flags = flags;
    arch->blk_bytes = xeno_hkv_block_byte_size(d_h);
    arch->box_bytes = xeno_hkv_box_byte_size(d_h);

    int n1 = snprintf(arch->blk_path, sizeof(arch->blk_path), "%s.blk", path_prefix);
    int n2 = snprintf(arch->box_path, sizeof(arch->box_path), "%s.box", path_prefix);
    if (n1 <= 0 || (size_t)n1 >= sizeof(arch->blk_path) ||
        n2 <= 0 || (size_t)n2 >= sizeof(arch->box_path)) {
        return XENO_HKV_ERR_ARG;
    }

#if defined(_WIN32)
    arch->blk_fp = fopen(arch->blk_path, "w+b");
    if (!arch->blk_fp) return XENO_HKV_ERR_IO;
    arch->box_fp = fopen(arch->box_path, "w+b");
    if (!arch->box_fp) {
        xeno_hkv_archive_close(arch, 1);
        return XENO_HKV_ERR_IO;
    }
#else
    arch->blk_fd = open(arch->blk_path, O_CREAT | O_RDWR | O_TRUNC, 0600);
    if (arch->blk_fd < 0) return XENO_HKV_ERR_IO;
    arch->box_fd = open(arch->box_path, O_CREAT | O_RDWR | O_TRUNC, 0600);
    if (arch->box_fd < 0) {
        xeno_hkv_archive_close(arch, 1);
        return XENO_HKV_ERR_IO;
    }
    xeno_hkv_apply_nocache(arch->blk_fd, flags);
    xeno_hkv_apply_nocache(arch->box_fd, flags);
#endif

    const size_t B = (size_t)XENO_HKV_BLOCK_TOKS;
    const size_t D = (size_t)d_h;
    arch->tail_k   = (int8_t *)calloc(B * D, 1);
    arch->tail_v   = (int8_t *)calloc(B * D, 1);
    arch->tail_ks  = (float *)calloc(B, sizeof(float));
    arch->tail_vs  = (float *)calloc(B, sizeof(float));
    arch->tail_pos = (int32_t *)malloc(B * sizeof(int32_t));
    arch->blk_buf  = (uint8_t *)malloc(arch->blk_bytes);
    arch->box_buf  = (uint8_t *)malloc(arch->box_bytes);
    if (!arch->tail_k || !arch->tail_v || !arch->tail_ks || !arch->tail_vs ||
        !arch->tail_pos || !arch->blk_buf || !arch->box_buf) {
        xeno_hkv_archive_close(arch, 1);
        return XENO_HKV_ERR_OOM;
    }
    for (size_t i = 0; i < B; ++i) {
        arch->tail_pos[i] = -1;
    }
    return XENO_HKV_OK;
}

static inline void xeno_hkv_quantize_row_i8(
    const float *x,
    uint32_t     d_h,
    int8_t      *out_q,
    float       *out_scale
) {
    float amax = 0.0f;
    uint32_t i;
    for (i = 0; i < d_h; ++i) {
        float a = fabsf(x[i]);
        if (a > amax) amax = a;
    }
    if (amax == 0.0f) {
        *out_scale = 0.0f;
        memset(out_q, 0, (size_t)d_h);
        return;
    }
    float s = xeno_hkv_f32_up((double)amax / 127.0);
    double inv_s = 1.0 / (double)s;
    *out_scale = s;
    for (i = 0; i < d_h; ++i) {
        double v = (double)x[i] * inv_s;
        long q = lrint(v);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        out_q[i] = (int8_t)q;
    }
}

static inline int xeno_hkv_flush_tail_block(XenoHkvArchive *arch) {
    const uint32_t B = XENO_HKV_BLOCK_TOKS;
    const uint32_t D = arch->d_h;
    const size_t k_bytes = (size_t)B * (size_t)D;
    const size_t s_bytes = (size_t)B * sizeof(float);
    const size_t p_bytes = (size_t)B * sizeof(int32_t);
    uint8_t *bp = arch->blk_buf;

    memcpy(bp, arch->tail_k, k_bytes); bp += k_bytes;
    memcpy(bp, arch->tail_v, k_bytes); bp += k_bytes;
    memcpy(bp, arch->tail_ks, s_bytes); bp += s_bytes;
    memcpy(bp, arch->tail_vs, s_bytes); bp += s_bytes;
    memcpy(bp, arch->tail_pos, p_bytes);

    uint32_t crc = xeno_hkv_crc32c(arch->blk_buf, arch->blk_bytes);

    /* Compute sound outward-rounded box bounds over dequantized k_hat_t = k_i8 * ks */
    double amax = 0.0;
    float max_ks = 0.0f;
    uint32_t t, j;
    for (t = 0; t < B; ++t) {
        float ks = arch->tail_ks[t];
        if (ks > max_ks) max_ks = ks;
        for (j = 0; j < D; ++j) {
            double val = (double)arch->tail_k[(size_t)t * D + j] * (double)ks;
            double a = fabs(val);
            if (a > amax) amax = a;
        }
    }

    float bscale = (amax > 0.0) ? xeno_hkv_f32_up(amax / 127.0) : 0.0f;
    int8_t *bmin = (int8_t *)(arch->box_buf + sizeof(XenoHkvBoxHeader));
    int8_t *bmax = bmin + D;

    if (bscale == 0.0f) {
        memset(bmin, 0, (size_t)D);
        memset(bmax, 0, (size_t)D);
    } else {
        double bs_d = (double)bscale;
        for (j = 0; j < D; ++j) {
            double lo = (double)arch->tail_k[j] * (double)arch->tail_ks[0];
            double hi = lo;
            for (t = 1; t < B; ++t) {
                double val = (double)arch->tail_k[(size_t)t * D + j] * (double)arch->tail_ks[t];
                if (val < lo) lo = val;
                if (val > hi) hi = val;
            }
            double q_lo = floor(lo / bs_d);
            double q_hi = ceil(hi / bs_d);
            /* Because bscale = f32_up(amax / 127.0), |lo|/bs_d <= 127 and |hi|/bs_d <= 127.
             * Guard against any exotic subnormal edge by clamping safely outward. */
            if (q_lo < -127.0) q_lo = -127.0;
            if (q_lo > 127.0)  q_lo = 127.0;
            if (q_hi < -127.0) q_hi = -127.0;
            if (q_hi > 127.0)  q_hi = 127.0;
            /* Double-check exactness: bmin * bs_d <= lo and bmax * bs_d >= hi */
            while ((double)q_lo * bs_d > lo && q_lo > -127.0) q_lo -= 1.0;
            while ((double)q_hi * bs_d < hi && q_hi < 127.0)  q_hi += 1.0;
            bmin[j] = (int8_t)q_lo;
            bmax[j] = (int8_t)q_hi;
        }
    }

    XenoHkvBoxHeader hdr;
    hdr.magic = XENO_HKV_MAGIC;
    hdr.bscale = bscale;
    hdr.max_kscale = max_ks;
    hdr.count = B;
    hdr.crc32c = crc;
    memcpy(arch->box_buf, &hdr, sizeof(hdr));

    uint64_t blk_off = (uint64_t)arch->n_blocks * (uint64_t)arch->blk_bytes;
    uint64_t box_off = (uint64_t)arch->n_blocks * (uint64_t)arch->box_bytes;
    int rc = xeno_hkv_io_pwrite(arch, 0, arch->blk_buf, arch->blk_bytes, blk_off);
    if (rc != XENO_HKV_OK) return rc;
    rc = xeno_hkv_io_pwrite(arch, 1, arch->box_buf, arch->box_bytes, box_off);
    if (rc != XENO_HKV_OK) return rc;

    arch->n_blocks += 1u;
    arch->tail_n = 0u;
    return XENO_HKV_OK;
}

static inline int xeno_hkv_archive_append_f32(
    XenoHkvArchive *arch,
    const float    *k_f32,
    const float    *v_f32,
    const int32_t  *pos_i32,
    uint32_t        n_tok
) {
    if (!arch || !k_f32 || !v_f32 || !pos_i32) return XENO_HKV_ERR_ARG;
    const uint32_t D = arch->d_h;
    const uint32_t B = XENO_HKV_BLOCK_TOKS;
    uint32_t i;
    for (i = 0; i < n_tok; ++i) {
        uint32_t slot = arch->tail_n;
        xeno_hkv_quantize_row_i8(
            k_f32 + (size_t)i * D, D,
            arch->tail_k + (size_t)slot * D, &arch->tail_ks[slot]
        );
        xeno_hkv_quantize_row_i8(
            v_f32 + (size_t)i * D, D,
            arch->tail_v + (size_t)slot * D, &arch->tail_vs[slot]
        );
        arch->tail_pos[slot] = pos_i32[i];
        arch->tail_n += 1u;
        arch->n_tok += 1u;
        if (arch->tail_n == B) {
            int rc = xeno_hkv_flush_tail_block(arch);
            if (rc != XENO_HKV_OK) return rc;
        }
    }
    return XENO_HKV_OK;
}

/* ============================================================================
 * Certified Branch-and-Bound Top-K + Coalesced pread + Span Expansion
 * ========================================================================== */

typedef struct XenoHkvCandBlock {
    double   ub;
    uint32_t blk_id;
} XenoHkvCandBlock;

static inline int xeno_hkv_cmp_cand_desc(const void *a, const void *b) {
    const XenoHkvCandBlock *ca = (const XenoHkvCandBlock *)a;
    const XenoHkvCandBlock *cb = (const XenoHkvCandBlock *)b;
    if (ca->ub > cb->ub) return -1;
    if (ca->ub < cb->ub) return 1;
    if (ca->blk_id < cb->blk_id) return -1;
    if (ca->blk_id > cb->blk_id) return 1;
    return 0;
}

static inline int xeno_hkv_cmp_u32_asc(const void *a, const void *b) {
    uint32_t ua = *(const uint32_t *)a;
    uint32_t ub = *(const uint32_t *)b;
    return (ua > ub) - (ua < ub);
}

static inline int xeno_hkv_cmp_u64_asc(const void *a, const void *b) {
    uint64_t ua = *(const uint64_t *)a;
    uint64_t ub = *(const uint64_t *)b;
    return (ua > ub) - (ua < ub);
}

typedef struct XenoHkvTopItem {
    uint64_t global_idx;
    float    score;
    int32_t  pos;
} XenoHkvTopItem;

static inline void xeno_hkv_topk_insert(
    XenoHkvTopItem *heap,
    uint32_t       *heap_n,
    uint32_t        k,
    float           score,
    uint64_t        global_idx,
    int32_t         pos
) {
    uint32_t i;
    if (*heap_n < k) {
        heap[*heap_n].score = score;
        heap[*heap_n].global_idx = global_idx;
        heap[*heap_n].pos = pos;
        (*heap_n)++;
        if (*heap_n == k && k > 1u) {
            /* Keep descending sort for simple tau = heap[k-1].score */
            for (i = 0; i < k; ++i) {
                uint32_t best = i;
                for (uint32_t j = i + 1; j < k; ++j) {
                    if (heap[j].score > heap[best].score ||
                        (heap[j].score == heap[best].score && heap[j].global_idx < heap[best].global_idx)) {
                        best = j;
                    }
                }
                if (best != i) {
                    XenoHkvTopItem tmp = heap[i];
                    heap[i] = heap[best];
                    heap[best] = tmp;
                }
            }
        }
        return;
    }
    if (score < heap[k - 1].score ||
        (score == heap[k - 1].score && global_idx >= heap[k - 1].global_idx)) {
        return;
    }
    i = k - 1;
    while (i > 0 && (score > heap[i - 1].score ||
                     (score == heap[i - 1].score && global_idx < heap[i - 1].global_idx))) {
        heap[i] = heap[i - 1];
        --i;
    }
    heap[i].score = score;
    heap[i].global_idx = global_idx;
    heap[i].pos = pos;
}

static inline int xeno_hkv_read_block_checked(
    const XenoHkvArchive *arch,
    const uint8_t        *raw_blk,
    uint32_t              expected_crc
) {
    uint32_t actual = xeno_hkv_crc32c(raw_blk, arch->blk_bytes);
    if (actual != expected_crc) return XENO_HKV_ERR_CORRUPT;
    return XENO_HKV_OK;
}

static inline void xeno_hkv_unpack_token(
    const XenoHkvArchive *arch,
    const uint8_t        *blk,
    uint32_t              slot,
    const float          *q_f32,
    float                *out_score,
    int32_t              *out_pos,
    float                *out_k_f32,
    float                *out_v_f32
) {
    const uint32_t B = XENO_HKV_BLOCK_TOKS;
    const uint32_t D = arch->d_h;
    const int8_t  *k_base = (const int8_t *)blk;
    const int8_t  *v_base = k_base + (size_t)B * D;
    const float   *ks_base = (const float *)(const void *)(v_base + (size_t)B * D);
    const float   *vs_base = ks_base + B;
    const int32_t *pos_base = (const int32_t *)(const void *)(vs_base + B);
    const int8_t  *kr = k_base + (size_t)slot * D;
    const int8_t  *vr = v_base + (size_t)slot * D;
    float ks = ks_base[slot];
    float vs = vs_base[slot];
    if (out_score && q_f32) {
        *out_score = xeno_hkv_dot_q_i8_f32(q_f32, kr, ks, D);
    }
    if (out_pos) *out_pos = pos_base[slot];
    if (out_k_f32) {
        for (uint32_t j = 0; j < D; ++j) out_k_f32[j] = (float)kr[j] * ks;
    }
    if (out_v_f32) {
        for (uint32_t j = 0; j < D; ++j) out_v_f32[j] = (float)vr[j] * vs;
    }
}

/* Query exact top-k over quantized K/V archive with optional span expansion [expand_lo, expand_hi].
 * If max_blocks_cap == 0, runs certified Branch-and-Bound stopping strictly when ub < tau.
 * If out_k_f32 / out_v_f32 are non-NULL, populates dequantized vectors for returned tokens. */
static inline int xeno_hkv_query_exact_topk(
    const XenoHkvArchive *arch,
    const float          *q_f32,
    uint32_t              k,
    int32_t               expand_lo,
    int32_t               expand_hi,
    uint32_t              max_blocks_cap,
    int32_t              *out_pos,
    float                *out_scores,
    float                *out_k_f32,
    float                *out_v_f32,
    uint32_t             *out_count,
    uint32_t              max_out,
    XenoHkvQueryStats    *stats
) {
    if (!arch || !q_f32 || k == 0u || !out_count || max_out == 0u) {
        return XENO_HKV_ERR_ARG;
    }
    if (stats) memset(stats, 0, sizeof(*stats));
    *out_count = 0u;
    if (arch->n_tok == 0u) {
        if (stats) stats->exact_cert = 1;
        return XENO_HKV_OK;
    }

    const uint32_t B = XENO_HKV_BLOCK_TOKS;
    const uint32_t D = arch->d_h;
    const uint32_t nb = arch->n_blocks;
    if (k > arch->n_tok) k = (uint32_t)arch->n_tok;

    XenoHkvTopItem *heap = (XenoHkvTopItem *)malloc((size_t)k * sizeof(XenoHkvTopItem));
    if (!heap) return XENO_HKV_ERR_OOM;
    uint32_t heap_n = 0u;

    /* 1. Always score in-RAM tail (< B tokens) first to tighten tau immediately. */
    for (uint32_t t = 0; t < arch->tail_n; ++t) {
        float sc = xeno_hkv_dot_q_i8_f32(q_f32, arch->tail_k + (size_t)t * D, arch->tail_ks[t], D);
        uint64_t gidx = (uint64_t)nb * B + t;
        xeno_hkv_topk_insert(heap, &heap_n, k, sc, gidx, arch->tail_pos[t]);
    }

    uint32_t *crcs = NULL;
    XenoHkvCandBlock *cands = NULL;
    uint32_t *sel_blks = NULL;
    uint8_t *run_buf = NULL;
    uint64_t *expanded = NULL;
    uint32_t *fetch_blks = NULL;
    uint8_t *opened_mask = NULL;
    int rc = XENO_HKV_OK;

    if (nb > 0u) {
        crcs = (uint32_t *)malloc((size_t)nb * sizeof(uint32_t));
        cands = (XenoHkvCandBlock *)malloc((size_t)nb * sizeof(XenoHkvCandBlock));
        opened_mask = (uint8_t *)calloc((size_t)nb, 1);
        if (!crcs || !cands || !opened_mask) { rc = XENO_HKV_ERR_OOM; goto cleanup; }

        /* Read box index in one coalesced pread */
        size_t total_box_bytes = (size_t)nb * arch->box_bytes;
        uint8_t *all_boxes = (uint8_t *)malloc(total_box_bytes);
        if (!all_boxes) { rc = XENO_HKV_ERR_OOM; goto cleanup; }
        rc = xeno_hkv_io_pread(arch, 1, all_boxes, total_box_bytes, 0u);
        if (rc != XENO_HKV_OK) { free(all_boxes); goto cleanup; }
        if (stats) {
            stats->blocks_total = nb;
            stats->pread_calls += 1u;
            stats->bytes_read += total_box_bytes;
        }

        for (uint32_t b = 0; b < nb; ++b) {
            const uint8_t *bp = all_boxes + (size_t)b * arch->box_bytes;
            XenoHkvBoxHeader hdr;
            memcpy(&hdr, bp, sizeof(hdr));
            if (hdr.magic != XENO_HKV_MAGIC || hdr.count != B) {
                free(all_boxes);
                rc = XENO_HKV_ERR_CORRUPT;
                goto cleanup;
            }
            const int8_t *bmin = (const int8_t *)(bp + sizeof(XenoHkvBoxHeader));
            const int8_t *bmax = bmin + D;
            crcs[b] = hdr.crc32c;
            cands[b].blk_id = b;
            cands[b].ub = xeno_hkv_box_ub_f32(q_f32, bmin, bmax, hdr.bscale, D);
        }
        free(all_boxes);

        qsort(cands, (size_t)nb, sizeof(XenoHkvCandBlock), xeno_hkv_cmp_cand_desc);

        /* Progressive B&B batching so we get BOTH exact ub < tau stopping AND coalesced preads */
        uint32_t batch_sz = 32u;
        uint32_t cursor = 0u;
        int exact_cert = 1;
        sel_blks = (uint32_t *)malloc((size_t)nb * sizeof(uint32_t));
        run_buf = (uint8_t *)malloc(arch->blk_bytes * (size_t)(nb < 64u ? nb : 64u));
        if (!sel_blks || !run_buf) { rc = XENO_HKV_ERR_OOM; goto cleanup; }
        size_t run_cap_blks = (nb < 64u ? nb : 64u);

        uint32_t blocks_opened = 0u;
        while (cursor < nb) {
            double tau = (heap_n >= k) ? (double)heap[k - 1].score : -DBL_MAX;
            if (heap_n >= k && cands[cursor].ub < tau) {
                break; /* Certified exact stop: no remaining block can enter top-k */
            }
            if (max_blocks_cap > 0u && blocks_opened >= max_blocks_cap) {
                exact_cert = 0;
                break;
            }

            uint32_t take = 0u;
            while (cursor < nb && take < batch_sz) {
                if (heap_n >= k && cands[cursor].ub < tau) break;
                if (max_blocks_cap > 0u && blocks_opened + take >= max_blocks_cap) {
                    exact_cert = 0;
                    break;
                }
                sel_blks[take++] = cands[cursor++].blk_id;
            }
            if (take == 0u) break;

            /* Sort selected block IDs to coalesce contiguous NVMe pread runs */
            qsort(sel_blks, (size_t)take, sizeof(uint32_t), xeno_hkv_cmp_u32_asc);

            uint32_t pos_i = 0u;
            while (pos_i < take) {
                uint32_t run_start = sel_blks[pos_i];
                uint32_t run_end = run_start;
                while (pos_i + 1u < take && sel_blks[pos_i + 1u] == run_end + 1u &&
                       (size_t)(run_end - run_start + 2u) <= run_cap_blks) {
                    ++pos_i;
                    run_end = sel_blks[pos_i];
                }
                uint32_t run_len = run_end - run_start + 1u;
                size_t nbytes = (size_t)run_len * arch->blk_bytes;
                uint64_t foff = (uint64_t)run_start * (uint64_t)arch->blk_bytes;
                rc = xeno_hkv_io_pread(arch, 0, run_buf, nbytes, foff);
                if (rc != XENO_HKV_OK) goto cleanup;
                if (stats) {
                    stats->pread_calls += 1u;
                    stats->bytes_read += nbytes;
                }

                for (uint32_t r = 0; r < run_len; ++r) {
                    uint32_t bid = run_start + r;
                    const uint8_t *blk = run_buf + (size_t)r * arch->blk_bytes;
                    rc = xeno_hkv_read_block_checked(arch, blk, crcs[bid]);
                    if (rc != XENO_HKV_OK) goto cleanup;
                    opened_mask[bid] = 1u;
                    blocks_opened += 1u;

                    for (uint32_t t = 0; t < B; ++t) {
                        float sc = 0.0f;
                        int32_t tpos = -1;
                        xeno_hkv_unpack_token(arch, blk, t, q_f32, &sc, &tpos, NULL, NULL);
                        uint64_t gidx = (uint64_t)bid * B + t;
                        xeno_hkv_topk_insert(heap, &heap_n, k, sc, gidx, tpos);
                    }
                }
                ++pos_i;
            }
            if (batch_sz < 64u) batch_sz = 64u;
        }
        if (stats) {
            stats->blocks_opened = blocks_opened;
            stats->blocks_pruned = nb - blocks_opened;
            stats->exact_cert = exact_cert;
        }
    } else if (stats) {
        stats->exact_cert = 1;
    }

    /* 2. Build output list: either exact top-k order or expanded deduplicated span. */
    if (expand_lo == 0 && expand_hi == 0) {
        uint32_t out_n = (heap_n < max_out) ? heap_n : max_out;
        for (uint32_t i = 0; i < out_n; ++i) {
            if (out_pos) out_pos[i] = heap[i].pos;
            if (out_scores) out_scores[i] = heap[i].score;
        }
        if (out_k_f32 || out_v_f32) {
            for (uint32_t i = 0; i < out_n; ++i) {
                uint64_t gidx = heap[i].global_idx;
                uint32_t bid = (uint32_t)(gidx / B);
                uint32_t slot = (uint32_t)(gidx % B);
                float *ok = out_k_f32 ? (out_k_f32 + (size_t)i * D) : NULL;
                float *ov = out_v_f32 ? (out_v_f32 + (size_t)i * D) : NULL;
                if (bid < nb) {
                    rc = xeno_hkv_io_pread(arch, 0, arch->blk_buf, arch->blk_bytes,
                                           (uint64_t)bid * arch->blk_bytes);
                    if (rc != XENO_HKV_OK) goto cleanup;
                    rc = xeno_hkv_read_block_checked(arch, arch->blk_buf, crcs[bid]);
                    if (rc != XENO_HKV_OK) goto cleanup;
                    xeno_hkv_unpack_token(arch, arch->blk_buf, slot, NULL, NULL, NULL, ok, ov);
                } else {
                    if (ok) {
                        for (uint32_t j = 0; j < D; ++j)
                            ok[j] = (float)arch->tail_k[(size_t)slot * D + j] * arch->tail_ks[slot];
                    }
                    if (ov) {
                        for (uint32_t j = 0; j < D; ++j)
                            ov[j] = (float)arch->tail_v[(size_t)slot * D + j] * arch->tail_vs[slot];
                    }
                }
            }
        }
        *out_count = out_n;
    } else {
        int32_t lo = (expand_lo <= 0) ? expand_lo : 0;
        int32_t hi = (expand_hi >= 0) ? expand_hi : 0;
        uint32_t span = (uint32_t)(hi - lo + 1);
        size_t max_exp = (size_t)heap_n * (size_t)span;
        expanded = (uint64_t *)malloc(max_exp * sizeof(uint64_t));
        if (!expanded) { rc = XENO_HKV_ERR_OOM; goto cleanup; }
        size_t en = 0;
        for (uint32_t i = 0; i < heap_n; ++i) {
            int64_t base = (int64_t)heap[i].global_idx;
            for (int32_t off = lo; off <= hi; ++off) {
                int64_t idx = base + (int64_t)off;
                if (idx < 0) idx = 0;
                if ((uint64_t)idx >= arch->n_tok) idx = (int64_t)(arch->n_tok - 1u);
                expanded[en++] = (uint64_t)idx;
            }
        }
        qsort(expanded, en, sizeof(uint64_t), xeno_hkv_cmp_u64_asc);
        size_t uniq_n = 0;
        for (size_t i = 0; i < en; ++i) {
            if (uniq_n == 0 || expanded[i] != expanded[uniq_n - 1]) {
                expanded[uniq_n++] = expanded[i];
            }
        }
        if (uniq_n > max_out) uniq_n = max_out;

        /* Group disk indices by block for coalesced preads */
        fetch_blks = (uint32_t *)malloc((uniq_n > 0 ? uniq_n : 1) * sizeof(uint32_t));
        if (!fetch_blks) { rc = XENO_HKV_ERR_OOM; goto cleanup; }
        uint32_t f_n = 0;
        for (size_t i = 0; i < uniq_n; ++i) {
            uint32_t bid = (uint32_t)(expanded[i] / B);
            if (bid < nb && (f_n == 0 || fetch_blks[f_n - 1] != bid)) {
                fetch_blks[f_n++] = bid;
            }
        }

        size_t idx_cur = 0;
        uint32_t fb_cur = 0;
        while (fb_cur < f_n) {
            uint32_t bid = fetch_blks[fb_cur++];
            rc = xeno_hkv_io_pread(arch, 0, arch->blk_buf, arch->blk_bytes,
                                   (uint64_t)bid * arch->blk_bytes);
            if (rc != XENO_HKV_OK) goto cleanup;
            rc = xeno_hkv_read_block_checked(arch, arch->blk_buf, crcs[bid]);
            if (rc != XENO_HKV_OK) goto cleanup;
            if (stats) {
                stats->pread_calls += 1u;
                stats->bytes_read += arch->blk_bytes;
            }
            while (idx_cur < uniq_n && (uint32_t)(expanded[idx_cur] / B) == bid) {
                uint32_t slot = (uint32_t)(expanded[idx_cur] % B);
                float *ok = out_k_f32 ? (out_k_f32 + idx_cur * D) : NULL;
                float *ov = out_v_f32 ? (out_v_f32 + idx_cur * D) : NULL;
                float sc = 0.0f;
                int32_t tpos = -1;
                xeno_hkv_unpack_token(arch, arch->blk_buf, slot, q_f32, &sc, &tpos, ok, ov);
                if (out_pos) out_pos[idx_cur] = tpos;
                if (out_scores) out_scores[idx_cur] = sc;
                ++idx_cur;
            }
        }
        /* Handle any tail indices */
        while (idx_cur < uniq_n) {
            uint32_t slot = (uint32_t)(expanded[idx_cur] % B);
            if (out_pos) out_pos[idx_cur] = arch->tail_pos[slot];
            if (out_scores) {
                out_scores[idx_cur] = xeno_hkv_dot_q_i8_f32(
                    q_f32, arch->tail_k + (size_t)slot * D, arch->tail_ks[slot], D
                );
            }
            if (out_k_f32) {
                for (uint32_t j = 0; j < D; ++j)
                    out_k_f32[idx_cur * D + j] = (float)arch->tail_k[(size_t)slot * D + j] * arch->tail_ks[slot];
            }
            if (out_v_f32) {
                for (uint32_t j = 0; j < D; ++j)
                    out_v_f32[idx_cur * D + j] = (float)arch->tail_v[(size_t)slot * D + j] * arch->tail_vs[slot];
            }
            ++idx_cur;
        }
        *out_count = (uint32_t)uniq_n;
    }

cleanup:
    free(heap);
    free(crcs);
    free(cands);
    free(sel_blks);
    free(run_buf);
    free(expanded);
    free(fetch_blks);
    free(opened_mask);
    return rc;
}

/* ============================================================================
 * Zero-State Strictly-Causal L1-Exit Feature Builder & 2-Layer SiLU Gate
 *   in_dim = 4 * d_h + 6:
 *     [kn(t), vn(t), kn(t-1), kn(t+1),
 *      log(||k_t||+1e-3), log(||v_t||+1e-3), log(||k_{t-1}||+1e-3),
 *      log(||k_{t+1}||+1e-3), cos(k_t, k_{t-1}), cos(k_t, k_{t+1})]
 * ========================================================================== */

static inline double xeno_hkv_norm_f32(const float *x, uint32_t d_h) {
    double s = 0.0;
    for (uint32_t i = 0; i < d_h; ++i) {
        double v = (double)x[i];
        s += v * v;
    }
    return sqrt(s + 1e-8);
}

static inline int xeno_hkv_l1_exit_features_f32(
    const float *k_buf,     /* [L * d_h] */
    const float *v_buf,     /* [L * d_h] */
    uint32_t     L,
    uint32_t     n_exit,
    uint32_t     d_h,
    float       *out_feats  /* [n_exit * (4 * d_h + 6)] */
) {
    if (!k_buf || !v_buf || !out_feats || n_exit == 0u || L < n_exit || d_h == 0u) {
        return XENO_HKV_ERR_ARG;
    }
    const size_t feat_dim = (size_t)4u * d_h + XENO_HKV_FEAT_SCALARS;
    for (uint32_t i = 0; i < n_exit; ++i) {
        float *dst = out_feats + (size_t)i * feat_dim;
        float *kn_curr = dst;
        float *vn_curr = dst + d_h;
        float *kn_prev = dst + (size_t)2u * d_h;
        float *kn_next = dst + (size_t)3u * d_h;
        float *sc      = dst + (size_t)4u * d_h;

        const float *kc = k_buf + (size_t)i * d_h;
        const float *vc = v_buf + (size_t)i * d_h;
        double nk_c = xeno_hkv_norm_f32(kc, d_h);
        double nv_c = xeno_hkv_norm_f32(vc, d_h);
        double inv_kc = 1.0 / nk_c;
        double inv_vc = 1.0 / nv_c;
        for (uint32_t j = 0; j < d_h; ++j) {
            kn_curr[j] = (float)((double)kc[j] * inv_kc);
            vn_curr[j] = (float)((double)vc[j] * inv_vc);
        }

        double nk_p = 1.0;
        double cos_p = 0.0;
        if (i > 0u) {
            const float *kp = k_buf + (size_t)(i - 1u) * d_h;
            nk_p = xeno_hkv_norm_f32(kp, d_h);
            double inv_kp = 1.0 / nk_p;
            for (uint32_t j = 0; j < d_h; ++j) {
                float pval = (float)((double)kp[j] * inv_kp);
                kn_prev[j] = pval;
                cos_p += (double)kn_curr[j] * (double)pval;
            }
        } else {
            memset(kn_prev, 0, (size_t)d_h * sizeof(float));
        }

        double nk_n = 1.0;
        double cos_n = 0.0;
        if (i + 1u < L) {
            const float *kn = k_buf + (size_t)(i + 1u) * d_h;
            nk_n = xeno_hkv_norm_f32(kn, d_h);
            double inv_kn = 1.0 / nk_n;
            for (uint32_t j = 0; j < d_h; ++j) {
                float nval = (float)((double)kn[j] * inv_kn);
                kn_next[j] = nval;
                cos_n += (double)kn_curr[j] * (double)nval;
            }
        } else {
            memset(kn_next, 0, (size_t)d_h * sizeof(float));
        }

        sc[0] = (float)log(nk_c + 1e-3);
        sc[1] = (float)log(nv_c + 1e-3);
        sc[2] = (float)log(nk_p + 1e-3);
        sc[3] = (float)log(nk_n + 1e-3);
        sc[4] = (float)cos_p;
        sc[5] = (float)cos_n;
    }
    return XENO_HKV_OK;
}

static inline float xeno_hkv_gate_score_f32(
    const float *feat,     /* [in_dim] */
    const float *w1,       /* [in_dim * hid] row-major */
    const float *b1,       /* [hid] */
    const float *w2,       /* [hid] */
    float        b2,
    const float *sc_mean,  /* [6] or NULL */
    const float *sc_std,   /* [6] or NULL */
    uint32_t     in_dim,
    uint32_t     hid
) {
    const uint32_t n_sc = XENO_HKV_FEAT_SCALARS;
    const uint32_t d_vec = (in_dim > n_sc) ? (in_dim - n_sc) : in_dim;
    double out = (double)b2;
    for (uint32_t h = 0; h < hid; ++h) {
        double z = (double)b1[h];
        uint32_t j = 0;
        for (; j < d_vec; ++j) {
            z += (double)feat[j] * (double)w1[(size_t)j * hid + h];
        }
        for (; j < in_dim; ++j) {
            uint32_t s_i = j - d_vec;
            double fv = (double)feat[j];
            if (sc_mean && sc_std && s_i < n_sc) {
                double sd = (double)sc_std[s_i];
                if (sd < 1e-6) sd = 1.0;
                fv = (fv - (double)sc_mean[s_i]) / sd;
            }
            z += fv * (double)w1[(size_t)j * hid + h];
        }
        double sig = 1.0 / (1.0 + exp(-z));
        double silu = z * sig;
        out += silu * (double)w2[h];
    }
    return (float)out;
}

/* ============================================================================
 * Tomography-Weighted Power-Law Group Slot Allocator + L4 Mask
 * ========================================================================== */

static inline int xeno_hkv_allocate_groups(
    const float *ret_scores,   /* [n_layers * n_kv] */
    const float *exc_scores,   /* [n_layers * n_kv] or NULL */
    uint32_t     n_layers,
    uint32_t     n_kv,
    int32_t      total_slots,
    int32_t      min_k,
    int32_t      max_k,
    int32_t      granularity,
    float        ret_weight,
    float        power,
    int32_t     *out_k_grid,   /* [n_layers * n_kv] */
    float        top_l4_frac,  /* in [0, 1] */
    uint8_t     *out_l4_mask   /* [n_layers * n_kv] or NULL */
) {
    if (!ret_scores || !out_k_grid || n_layers == 0u || n_kv == 0u || granularity <= 0) {
        return XENO_HKV_ERR_ARG;
    }
    const uint32_t n_groups = n_layers * n_kv;
    if (total_slots < (int32_t)n_groups * min_k || total_slots > (int32_t)n_groups * max_k) {
        return XENO_HKV_ERR_ARG;
    }
    double *w = (double *)malloc((size_t)n_groups * sizeof(double));
    if (!w) return XENO_HKV_ERR_OOM;

    double sum_w = 0.0;
    for (uint32_t i = 0; i < n_groups; ++i) {
        double e = exc_scores ? (double)exc_scores[i] : 0.0;
        double base = e + (double)ret_weight * (double)ret_scores[i];
        if (base < 1e-4) base = 1e-4;
        w[i] = pow(base, (double)power);
        sum_w += w[i];
    }

    int64_t sum_k = 0;
    for (uint32_t i = 0; i < n_groups; ++i) {
        double raw = ((double)total_slots * w[i]) / sum_w;
        int32_t q = (int32_t)llround(raw / (double)granularity) * granularity;
        if (q < min_k) q = min_k;
        if (q > max_k) q = max_k;
        out_k_grid[i] = q;
        sum_k += q;
    }

    while (sum_k > total_slots) {
        int best = -1;
        for (uint32_t i = 0; i < n_groups; ++i) {
            if (out_k_grid[i] - granularity >= min_k) {
                if (best < 0 || out_k_grid[i] > out_k_grid[best]) best = (int)i;
            }
        }
        if (best < 0) break;
        out_k_grid[best] -= granularity;
        sum_k -= granularity;
    }

    while (sum_k + granularity <= total_slots) {
        int best = -1;
        double best_gain = -1.0;
        for (uint32_t i = 0; i < n_groups; ++i) {
            if (out_k_grid[i] + granularity <= max_k) {
                double gain = w[i] / (double)(out_k_grid[i] + granularity);
                if (best < 0 || gain > best_gain) {
                    best = (int)i;
                    best_gain = gain;
                }
            }
        }
        if (best < 0) break;
        out_k_grid[best] += granularity;
        sum_k += granularity;
    }

    if (out_l4_mask) {
        memset(out_l4_mask, 0, (size_t)n_groups);
        int32_t n_on = (int32_t)llround((double)n_groups * (double)top_l4_frac);
        if (top_l4_frac > 0.0f && n_on < 1) n_on = 1;
        if (n_on > (int32_t)n_groups) n_on = (int32_t)n_groups;

        uint32_t *order = (uint32_t *)malloc((size_t)n_groups * sizeof(uint32_t));
        if (!order) { free(w); return XENO_HKV_ERR_OOM; }
        for (uint32_t i = 0; i < n_groups; ++i) order[i] = i;
        /* Sort indices descending by allocated slot count, tie-break by weight */
        for (uint32_t i = 0; i < n_groups; ++i) {
            uint32_t best = i;
            for (uint32_t j = i + 1; j < n_groups; ++j) {
                uint32_t oi = order[best], oj = order[j];
                if (out_k_grid[oj] > out_k_grid[oi] ||
                    (out_k_grid[oj] == out_k_grid[oi] && w[oj] > w[oi])) {
                    best = j;
                }
            }
            if (best != i) {
                uint32_t tmp = order[i];
                order[i] = order[best];
                order[best] = tmp;
            }
        }
        for (int32_t i = 0; i < n_on; ++i) {
            out_l4_mask[order[i]] = 1u;
        }
        free(order);
    }

    free(w);
    return XENO_HKV_OK;
}

#if defined(__cplusplus)
}
#endif

#endif /* XENO_HKV_L4_H */
