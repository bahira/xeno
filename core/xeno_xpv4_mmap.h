/*
 * core/xeno_xpv4_mmap.h — Out-of-Core Super-Page Paged XPv4 Index (Win32 MapViewOfFile / POSIX mmap)
 *
 * Self-contained, header-only, zero-dependency C99 + AVX2/BMI2 + OpenMP extension to core/xeno_xpv4.h.
 * Keeps ONLY Tier-2 Super-Page AABB/Ball headers in RAM (< 2 MiB for 2M x 64D vectors) and maps
 * Tier-1 chunk metadata + key payloads read-only from disk, faulting in ONLY unpruned super-pages.
 *
 * Compile with: -O3 -march=native -ffp-contract=off -fopenmp -Wall -Wextra -Werror -std=c99 -Icore -lm
 */

#ifndef XENO_XPV4_MMAP_H
#define XENO_XPV4_MMAP_H

#include "xeno_xpv4.h"

#include <limits.h>
#include <stddef.h>
#include <stdio.h>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * On-Disk 4 KiB Page-Aligned Binary Format (.xpv4)
 * ============================================================================ */

#define XENO_XPV4_MMAP_MAGIC    0x50414D4D34565058ULL /* "XPV4MMAP" little-endian */
#define XENO_XPV4_MMAP_VERSION  1u
#define XENO_XPV4_MMAP_PAGE     4096ULL
#define XENO_XPV4_MMAP_FLAG_I8  1u

typedef struct {
    uint64_t magic;
    uint32_t version;
    uint32_t flags;
    uint32_t n;
    uint32_t d;
    uint32_t d_pad;
    uint32_t n_chunks;
    uint32_t n_pages;
    uint32_t _pad0;
    uint64_t block_stride;
    uint64_t off_pages;    /* 4 KiB aligned offset of Tier-2 Super-Page slab */
    uint64_t off_chunks;   /* 4 KiB aligned offset of Tier-1 Chunk slab */
    uint64_t off_knorm2;   /* 4 KiB aligned offset of ||K_t||_2^2 array */
    uint64_t off_keys;     /* 4 KiB aligned offset of padded FP32 keys */
    uint64_t file_size;    /* total file size in bytes */
    uint64_t header_crc;   /* FNV-1a-64 over fields before header_crc */
} XenoXPv4FileHeader;

typedef struct {
    XenoXPv4Index view;             /* zero-copy view: page_slab in RAM, chunks/keys/k_norm2 mapped */
    uint8_t      *ram_page_slab;    /* owned RAM-resident Super-Page table */
    void         *mapped_base;      /* OS read-only mapped file base */
    uint64_t      file_size;        /* mapped file size in bytes */
    size_t        ram_header_bytes; /* bytes held in RAM (Super-Page table) */
    int           owns_i8;          /* 1 if view.kq8/ks8/ksa8 were built in RAM */
#if defined(_WIN32)
    HANDLE        h_file;
    HANDLE        h_map;
#else
    int           fd;
#endif
} XenoXPv4Mmap;

static inline int xeno_xpv4_mmap_seek(FILE *fp, uint64_t off) {
#if defined(_WIN32)
    if (off > (uint64_t)_I64_MAX) return -1;
    return _fseeki64(fp, (__int64)off, SEEK_SET);
#elif defined(_POSIX_C_SOURCE) && _POSIX_C_SOURCE >= 200112L
    if (off > (uint64_t)INT64_MAX) return -1;
    return fseeko(fp, (off_t)off, SEEK_SET);
#else
    if (off > (uint64_t)LONG_MAX) return -1;
    return fseek(fp, (long)off, SEEK_SET);
#endif
}

static inline int xeno_xpv4_mmap_mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0ULL && b > UINT64_MAX / a) return -1;
    *out = a * b;
    return 0;
}

static inline int xeno_xpv4_mmap_add_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (b > UINT64_MAX - a) return -1;
    *out = a + b;
    return 0;
}

static inline uint64_t xeno_xpv4_mmap_align_up(uint64_t v, uint64_t align) {
    return (v + (align - 1ULL)) & ~(align - 1ULL);
}

static inline uint64_t xeno_xpv4_mmap_fnv1a(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static inline int xeno_xpv4_mmap_write_all(FILE *fp, const void *buf, uint64_t bytes) {
    const uint8_t *p = (const uint8_t *)buf;
    const size_t chunk = 16u * 1024u * 1024u;
    uint64_t rem = bytes;
    while (rem > 0ULL) {
        size_t n = (rem > (uint64_t)chunk) ? chunk : (size_t)rem;
        if (fwrite(p, 1, n, fp) != n) return -1;
        p += n;
        rem -= (uint64_t)n;
    }
    return 0;
}

static inline int xeno_xpv4_mmap_write_zeros(FILE *fp, uint64_t bytes) {
    uint8_t zeros[4096];
    memset(zeros, 0, sizeof(zeros));
    uint64_t rem = bytes;
    while (rem > 0ULL) {
        size_t n = (rem > sizeof(zeros)) ? sizeof(zeros) : (size_t)rem;
        if (fwrite(zeros, 1, n, fp) != n) return -1;
        rem -= (uint64_t)n;
    }
    return 0;
}

/* ============================================================================
 * 1. Save In-RAM XenoXPv4Index to 4 KiB Page-Aligned .xpv4 File
 * ============================================================================ */

static inline int xeno_xpv4_mmap_save(const XenoXPv4Index *idx, const char *path) {
    if (!idx || !path || idx->n == 0u || !idx->keys || !idx->page_slab || !idx->chunk_slab) {
        return -1;
    }

    int has_i8 = (idx->use_i8 && idx->kq8 && idx->ks8 && idx->ksa8) ? 1 : 0;

    uint64_t sz_pages  = (uint64_t)idx->n_pages  * (uint64_t)idx->block_stride;
    uint64_t sz_chunks = (uint64_t)idx->n_chunks * (uint64_t)idx->block_stride;
    uint64_t sz_knorm2 = (uint64_t)idx->n        * (uint64_t)sizeof(float);
    uint64_t sz_keys   = (uint64_t)idx->n        * (uint64_t)idx->d_pad * (uint64_t)sizeof(float);

    uint64_t off_pages  = XENO_XPV4_MMAP_PAGE;
    uint64_t off_chunks = xeno_xpv4_mmap_align_up(off_pages  + sz_pages,  XENO_XPV4_MMAP_PAGE);
    uint64_t off_knorm2 = xeno_xpv4_mmap_align_up(off_chunks + sz_chunks, XENO_XPV4_MMAP_PAGE);
    uint64_t off_keys   = xeno_xpv4_mmap_align_up(off_knorm2 + sz_knorm2, XENO_XPV4_MMAP_PAGE);
    uint64_t end_keys   = off_keys + sz_keys;
    uint64_t file_size  = xeno_xpv4_mmap_align_up(end_keys, XENO_XPV4_MMAP_PAGE);

    uint64_t sz_kq8 = 0ULL, sz_ks8 = 0ULL, sz_ksa8 = 0ULL;
    uint64_t off_kq8 = 0ULL, off_ks8 = 0ULL, off_ksa8 = 0ULL;
    if (has_i8) {
        sz_kq8   = (uint64_t)idx->n * (uint64_t)idx->d_pad;
        sz_ks8   = (uint64_t)idx->n * (uint64_t)sizeof(float);
        sz_ksa8  = (uint64_t)idx->n * (uint64_t)sizeof(int32_t);
        off_kq8  = file_size;
        off_ks8  = xeno_xpv4_mmap_align_up(off_kq8  + sz_kq8,  XENO_XPV4_MMAP_PAGE);
        off_ksa8 = xeno_xpv4_mmap_align_up(off_ks8  + sz_ks8,  XENO_XPV4_MMAP_PAGE);
        file_size = xeno_xpv4_mmap_align_up(off_ksa8 + sz_ksa8, XENO_XPV4_MMAP_PAGE);
    }

    XenoXPv4FileHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic        = XENO_XPV4_MMAP_MAGIC;
    hdr.version      = XENO_XPV4_MMAP_VERSION;
    hdr.flags        = has_i8 ? XENO_XPV4_MMAP_FLAG_I8 : 0u;
    hdr.n            = idx->n;
    hdr.d            = idx->d;
    hdr.d_pad        = idx->d_pad;
    hdr.n_chunks     = idx->n_chunks;
    hdr.n_pages      = idx->n_pages;
    hdr.block_stride = (uint64_t)idx->block_stride;
    hdr.off_pages    = off_pages;
    hdr.off_chunks   = off_chunks;
    hdr.off_knorm2   = off_knorm2;
    hdr.off_keys     = off_keys;
    hdr.file_size    = file_size;
    hdr.header_crc   = xeno_xpv4_mmap_fnv1a(&hdr, offsetof(XenoXPv4FileHeader, header_crc));

    FILE *fp = fopen(path, "wb");
    if (!fp) return -2;

    int err = 0;
    if (xeno_xpv4_mmap_write_all(fp, &hdr, sizeof(hdr)) != 0) err = -3;
    if (!err && xeno_xpv4_mmap_write_zeros(fp, off_pages - sizeof(hdr)) != 0) err = -3;

    if (!err && xeno_xpv4_mmap_write_all(fp, idx->page_slab, sz_pages) != 0) err = -3;
    if (!err && xeno_xpv4_mmap_write_zeros(fp, off_chunks - (off_pages + sz_pages)) != 0) err = -3;

    if (!err && xeno_xpv4_mmap_write_all(fp, idx->chunk_slab, sz_chunks) != 0) err = -3;
    if (!err && xeno_xpv4_mmap_write_zeros(fp, off_knorm2 - (off_chunks + sz_chunks)) != 0) err = -3;

    if (!err && xeno_xpv4_mmap_write_all(fp, idx->k_norm2, sz_knorm2) != 0) err = -3;
    if (!err && xeno_xpv4_mmap_write_zeros(fp, off_keys - (off_knorm2 + sz_knorm2)) != 0) err = -3;

    if (!err && xeno_xpv4_mmap_write_all(fp, idx->keys, sz_keys) != 0) err = -3;
    if (has_i8) {
        if (!err && xeno_xpv4_mmap_write_zeros(fp, off_kq8 - end_keys) != 0) err = -3;
        if (!err && xeno_xpv4_mmap_write_all(fp, idx->kq8, sz_kq8) != 0) err = -3;
        if (!err && xeno_xpv4_mmap_write_zeros(fp, off_ks8 - (off_kq8 + sz_kq8)) != 0) err = -3;
        if (!err && xeno_xpv4_mmap_write_all(fp, idx->ks8, sz_ks8) != 0) err = -3;
        if (!err && xeno_xpv4_mmap_write_zeros(fp, off_ksa8 - (off_ks8 + sz_ks8)) != 0) err = -3;
        if (!err && xeno_xpv4_mmap_write_all(fp, idx->ksa8, sz_ksa8) != 0) err = -3;
        if (!err && xeno_xpv4_mmap_write_zeros(fp, file_size - (off_ksa8 + sz_ksa8)) != 0) err = -3;
    } else {
        if (!err && xeno_xpv4_mmap_write_zeros(fp, file_size - end_keys) != 0) err = -3;
    }

    if (fclose(fp) != 0 && !err) err = -4;
    return err;
}

/* ============================================================================
 * 2. Open / Close Out-of-Core Mapped .xpv4 Index
 *    Loads ONLY Tier-2 Super-Pages into RAM; maps Tier-1/Tier-0 read-only.
 * ============================================================================ */

static inline void xeno_xpv4_mmap_close(XenoXPv4Mmap *mm) {
    if (!mm) return;
    if (mm->owns_i8) {
        xeno_xpv4_aligned_free(mm->view.kq8);
        xeno_xpv4_aligned_free(mm->view.ks8);
        xeno_xpv4_aligned_free(mm->view.ksa8);
    }
#if defined(_WIN32)
    if (mm->mapped_base) UnmapViewOfFile(mm->mapped_base);
    if (mm->h_map && mm->h_map != INVALID_HANDLE_VALUE) CloseHandle(mm->h_map);
    if (mm->h_file && mm->h_file != INVALID_HANDLE_VALUE) CloseHandle(mm->h_file);
#else
    if (mm->mapped_base && mm->mapped_base != MAP_FAILED) {
        munmap(mm->mapped_base, (size_t)mm->file_size);
    }
    if (mm->fd >= 0) close(mm->fd);
#endif
    xeno_xpv4_aligned_free(mm->ram_page_slab);
    memset(mm, 0, sizeof(*mm));
#if !defined(_WIN32)
    mm->fd = -1;
#endif
}

static inline int xeno_xpv4_mmap_validate_header(
    const XenoXPv4FileHeader *hdr,
    uint64_t *out_sz_pages,
    uint64_t *out_off_kq8,
    uint64_t *out_off_ks8,
    uint64_t *out_off_ksa8)
{
    uint64_t expected_crc = xeno_xpv4_mmap_fnv1a(hdr, offsetof(XenoXPv4FileHeader, header_crc));
    if (hdr->magic != XENO_XPV4_MMAP_MAGIC ||
        hdr->version != XENO_XPV4_MMAP_VERSION ||
        hdr->header_crc != expected_crc ||
        (hdr->flags & ~XENO_XPV4_MMAP_FLAG_I8) != 0u ||
        hdr->n == 0u || hdr->d == 0u || hdr->d > XENO_XPV4_MAX_D) {
        return -4;
    }

    uint32_t exp_dpad   = (hdr->d + (XENO_XPV4_ALIGN - 1u)) & ~(XENO_XPV4_ALIGN - 1u);
    uint32_t exp_chunks = (hdr->n + XENO_XPV4_CHUNK - 1u) / XENO_XPV4_CHUNK;
    uint32_t exp_pages  = (hdr->n + XENO_XPV4_SUPERPAGE - 1u) / XENO_XPV4_SUPERPAGE;
    uint64_t raw_stride = (uint64_t)sizeof(XenoXPv4BlockMeta) + 3ULL * (uint64_t)exp_dpad;
    uint64_t exp_stride = (raw_stride + (uint64_t)(XENO_XPV4_ALIGN - 1u)) & ~(uint64_t)(XENO_XPV4_ALIGN - 1u);

    if (hdr->d_pad != exp_dpad ||
        hdr->n_chunks != exp_chunks ||
        hdr->n_pages != exp_pages ||
        hdr->block_stride != exp_stride ||
        (hdr->off_pages  & 31ULL) != 0ULL ||
        (hdr->off_chunks & 31ULL) != 0ULL ||
        (hdr->off_knorm2 & 31ULL) != 0ULL ||
        (hdr->off_keys   & 31ULL) != 0ULL ||
        hdr->off_pages < (uint64_t)sizeof(XenoXPv4FileHeader)) {
        return -4;
    }

    uint64_t sz_pages = 0ULL, sz_chunks = 0ULL, sz_knorm2 = 0ULL, sz_keys = 0ULL;
    uint64_t end_pages = 0ULL, end_chunks = 0ULL, end_knorm2 = 0ULL, end_keys = 0ULL;
    if (xeno_xpv4_mmap_mul_u64((uint64_t)hdr->n_pages, hdr->block_stride, &sz_pages) != 0 ||
        xeno_xpv4_mmap_mul_u64((uint64_t)hdr->n_chunks, hdr->block_stride, &sz_chunks) != 0 ||
        xeno_xpv4_mmap_mul_u64((uint64_t)hdr->n, (uint64_t)sizeof(float), &sz_knorm2) != 0 ||
        xeno_xpv4_mmap_mul_u64((uint64_t)hdr->n, (uint64_t)hdr->d_pad * (uint64_t)sizeof(float), &sz_keys) != 0 ||
        xeno_xpv4_mmap_add_u64(hdr->off_pages, sz_pages, &end_pages) != 0 ||
        xeno_xpv4_mmap_add_u64(hdr->off_chunks, sz_chunks, &end_chunks) != 0 ||
        xeno_xpv4_mmap_add_u64(hdr->off_knorm2, sz_knorm2, &end_knorm2) != 0 ||
        xeno_xpv4_mmap_add_u64(hdr->off_keys, sz_keys, &end_keys) != 0) {
        return -4;
    }

    if (end_pages > hdr->off_chunks ||
        end_chunks > hdr->off_knorm2 ||
        end_knorm2 > hdr->off_keys ||
        end_keys > hdr->file_size ||
        hdr->file_size > (uint64_t)SIZE_MAX ||
        sz_pages > (uint64_t)SIZE_MAX) {
        return -4;
    }

    *out_sz_pages = sz_pages;
    *out_off_kq8 = 0ULL;
    *out_off_ks8 = 0ULL;
    *out_off_ksa8 = 0ULL;

    if (hdr->flags & XENO_XPV4_MMAP_FLAG_I8) {
        uint64_t off_kq8  = xeno_xpv4_mmap_align_up(end_keys, XENO_XPV4_MMAP_PAGE);
        uint64_t sz_kq8   = (uint64_t)hdr->n * (uint64_t)hdr->d_pad;
        uint64_t end_kq8  = 0ULL;
        uint64_t sz_ks8   = (uint64_t)hdr->n * (uint64_t)sizeof(float);
        uint64_t end_ks8  = 0ULL;
        uint64_t sz_ksa8  = (uint64_t)hdr->n * (uint64_t)sizeof(int32_t);
        uint64_t end_ksa8 = 0ULL;
        if (off_kq8 < end_keys ||
            xeno_xpv4_mmap_add_u64(off_kq8, sz_kq8, &end_kq8) != 0) {
            return -4;
        }
        uint64_t off_ks8 = xeno_xpv4_mmap_align_up(end_kq8, XENO_XPV4_MMAP_PAGE);
        if (off_ks8 < end_kq8 ||
            xeno_xpv4_mmap_add_u64(off_ks8, sz_ks8, &end_ks8) != 0) {
            return -4;
        }
        uint64_t off_ksa8 = xeno_xpv4_mmap_align_up(end_ks8, XENO_XPV4_MMAP_PAGE);
        if (off_ksa8 < end_ks8 ||
            xeno_xpv4_mmap_add_u64(off_ksa8, sz_ksa8, &end_ksa8) != 0 ||
            end_ksa8 > hdr->file_size) {
            return -4;
        }
        *out_off_kq8  = off_kq8;
        *out_off_ks8  = off_ks8;
        *out_off_ksa8 = off_ksa8;
    }

    return 0;
}

static inline int xeno_xpv4_mmap_validate_block_meta(const XenoXPv4BlockMeta *m, uint32_t n, uint32_t max_len) {
    if (!m || m->len == 0u || m->len > max_len) return 0;
    if (m->start > n || m->len > (n - m->start)) return 0;
    if (!isfinite(m->s_box) || !isfinite(m->s_mu) || !isfinite(m->radius) ||
        !isfinite(m->mu_norm2) || !isfinite(m->bmax)) {
        return 0;
    }
    return 1;
}

static inline int xeno_xpv4_mmap_validate_body(const XenoXPv4Index *view) {
    if (!view || view->n == 0u || view->d == 0u || view->d > XENO_XPV4_MAX_D) return 0;
    if (!view->page_slab || !view->chunk_slab || !view->keys || !view->k_norm2) return 0;
    for (uint32_t p = 0; p < view->n_pages; p++) {
        const XenoXPv4BlockMeta *pm = xeno_xpv4_block_meta(view->page_slab, view->block_stride, p);
        if (!xeno_xpv4_mmap_validate_block_meta(pm, view->n, XENO_XPV4_SUPERPAGE)) return 0;
    }
    for (uint32_t c = 0; c < view->n_chunks; c++) {
        const XenoXPv4BlockMeta *cm = xeno_xpv4_block_meta(view->chunk_slab, view->block_stride, c);
        if (!xeno_xpv4_mmap_validate_block_meta(cm, view->n, XENO_XPV4_CHUNK)) return 0;
    }
    return 1;
}

static inline int xeno_xpv4_mmap_open(XenoXPv4Mmap *mm, const char *path) {
    if (!mm || !path) return -1;
    memset(mm, 0, sizeof(*mm));
#if !defined(_WIN32)
    mm->fd = -1;
#endif

    /* Step 1: Read & validate header + load ONLY RAM-resident Super-Page table via standard I/O
     * before mapping, so we never even touch the mapped file's header/super-page pages. */
    FILE *fp = fopen(path, "rb");
    if (!fp) return -2;

    XenoXPv4FileHeader hdr;
    if (fread(&hdr, 1, sizeof(hdr), fp) != sizeof(hdr)) {
        fclose(fp);
        return -3;
    }

    uint64_t sz_pages_u64 = 0ULL, off_kq8 = 0ULL, off_ks8 = 0ULL, off_ksa8 = 0ULL;
    int vrc = xeno_xpv4_mmap_validate_header(&hdr, &sz_pages_u64, &off_kq8, &off_ks8, &off_ksa8);
    if (vrc != 0) {
        fclose(fp);
        return vrc;
    }

    size_t sz_pages = (size_t)sz_pages_u64;
    uint8_t *ram_pages = (uint8_t *)xeno_xpv4_aligned_alloc(sz_pages);
    if (!ram_pages) {
        fclose(fp);
        return -5;
    }

    if (xeno_xpv4_mmap_seek(fp, hdr.off_pages) != 0 ||
        fread(ram_pages, 1, sz_pages, fp) != sz_pages) {
        xeno_xpv4_aligned_free(ram_pages);
        fclose(fp);
        return -6;
    }
    fclose(fp);

    /* Step 2: Memory-map the .xpv4 file read-only (OS faults pages on demand only) */
#if defined(_WIN32)
    HANDLE h_file = CreateFileA(
        path, GENERIC_READ, FILE_SHARE_READ, NULL,
        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, NULL);
    if (h_file == INVALID_HANDLE_VALUE) {
        xeno_xpv4_aligned_free(ram_pages);
        return -7;
    }
    LARGE_INTEGER fsz;
    if (!GetFileSizeEx(h_file, &fsz) || (uint64_t)fsz.QuadPart < hdr.file_size) {
        CloseHandle(h_file);
        xeno_xpv4_aligned_free(ram_pages);
        return -8;
    }
    HANDLE h_map = CreateFileMappingA(h_file, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!h_map) {
        CloseHandle(h_file);
        xeno_xpv4_aligned_free(ram_pages);
        return -9;
    }
    void *base = MapViewOfFile(h_map, FILE_MAP_READ, 0, 0, (SIZE_T)hdr.file_size);
    if (!base) {
        CloseHandle(h_map);
        CloseHandle(h_file);
        xeno_xpv4_aligned_free(ram_pages);
        return -10;
    }
    mm->h_file = h_file;
    mm->h_map  = h_map;
#else
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        xeno_xpv4_aligned_free(ram_pages);
        return -7;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 || (uint64_t)st.st_size < hdr.file_size) {
        close(fd);
        xeno_xpv4_aligned_free(ram_pages);
        return -8;
    }
    void *base = mmap(NULL, (size_t)hdr.file_size, PROT_READ, MAP_SHARED, fd, 0);
    if (base == MAP_FAILED) {
        close(fd);
        xeno_xpv4_aligned_free(ram_pages);
        return -10;
    }
    mm->fd = fd;
#endif

    mm->ram_page_slab    = ram_pages;
    mm->mapped_base      = base;
    mm->file_size        = hdr.file_size;
    mm->ram_header_bytes = sz_pages;
    mm->owns_i8          = 0;

    /* Populate zero-copy XenoXPv4Index view:
     * - page_slab  -> RAM-resident (never triggers disk/page faults during Phase 1)
     * - chunk_slab -> mapped read-only (only touched for surviving super-pages)
     * - k_norm2    -> mapped read-only (only touched for surviving chunks)
     * - keys       -> mapped read-only (only touched for surviving chunks)
     * - kq8/ks8/ksa8 (if XENO_XPV4_MMAP_FLAG_I8) -> mapped read-only
     */
    uint8_t *b = (uint8_t *)base;
    mm->view.n            = hdr.n;
    mm->view.d            = hdr.d;
    mm->view.d_pad        = hdr.d_pad;
    mm->view.n_chunks     = hdr.n_chunks;
    mm->view.n_pages      = hdr.n_pages;
    mm->view.block_stride = (size_t)hdr.block_stride;
    mm->view.page_slab    = ram_pages;
    mm->view.chunk_slab   = b + hdr.off_chunks;
    mm->view.k_norm2      = (float *)(void *)(b + hdr.off_knorm2);
    mm->view.keys         = (float *)(void *)(b + hdr.off_keys);
    if (hdr.flags & XENO_XPV4_MMAP_FLAG_I8) {
        mm->view.kq8    = (int8_t *)(void *)(b + off_kq8);
        mm->view.ks8    = (float *)(void *)(b + off_ks8);
        mm->view.ksa8   = (int32_t *)(void *)(b + off_ksa8);
        mm->view.use_i8 = 1;
    }

    /* Validate on-disk Tier-2 Super-Page and Tier-1 Chunk metadata bounds & finiteness
     * so untrusted/mutated .xpv4 files cannot cause OOB access in xeno_xpv4_mmap_topk*. */
    if (!xeno_xpv4_mmap_validate_body(&mm->view)) {
        xeno_xpv4_mmap_close(mm);
        return -11;
    }

    return 0;
}

static inline int xeno_xpv4_mmap_build_i8(XenoXPv4Mmap *mm) {
    if (!mm || !mm->mapped_base || !mm->ram_page_slab) return -1;
    if (mm->view.use_i8) return 0;
    int rc = xeno_xpv4_build_i8(&mm->view);
    if (rc == 0) mm->owns_i8 = 1;
    return rc;
}

/* ============================================================================
 * 3. Zero-Copy Out-of-Core Query APIs
 *    Phase 1 scans ONLY mm->ram_page_slab; mapped file pages are touched ONLY
 *    for surviving (unpruned) Super-Pages and Chunks.
 * ============================================================================ */

static inline int xeno_xpv4_mmap_topk(
    const XenoXPv4Mmap *mm,
    const float *query,
    int k,
    int gamma,
    float score_scale,
    XenoXPv4Hit *out_hits,
    XenoXPv4Stats *stats)
{
    if (!mm || !mm->mapped_base || !mm->ram_page_slab || !query || !out_hits || k <= 0) return -1;
    if (mm->view.n == 0u || mm->view.d == 0u || mm->view.d > XENO_XPV4_MAX_D ||
        !mm->view.page_slab || !mm->view.chunk_slab || !mm->view.keys || !mm->view.k_norm2) {
        return -1;
    }
    return xeno_xpv4_topk(&mm->view, query, k, gamma, score_scale, out_hits, stats);
}

static inline int xeno_xpv4_mmap_topk_i8(
    const XenoXPv4Mmap *mm,
    const float *query,
    int k,
    int gamma,
    float score_scale,
    XenoXPv4Hit *out_hits,
    XenoXPv4Stats *stats)
{
    if (!mm || !mm->mapped_base || !mm->ram_page_slab || !query || !out_hits || k <= 0) return -1;
    if (mm->view.n == 0u || mm->view.d == 0u || mm->view.d > XENO_XPV4_MAX_D ||
        !mm->view.page_slab || !mm->view.chunk_slab || !mm->view.keys || !mm->view.k_norm2) {
        return -1;
    }
    return xeno_xpv4_topk_i8(&mm->view, query, k, gamma, score_scale, out_hits, stats);
}

static inline int xeno_xpv4_mmap_softmax_o2(
    const XenoXPv4Mmap *mm,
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
    if (!mm || !mm->mapped_base || !mm->ram_page_slab) return -1;
    return xeno_xpv4_softmax_o2(
        &mm->view, query, values, dv, beta, delta_cut, gamma, score_scale, ev_out, res, stats);
}

static inline int xeno_xpv4_mmap_dinkelbach(
    const XenoXPv4Mmap *mm,
    const float *q_a,
    const float *q_b,
    double c_offset,
    int max_iters,
    XenoXPv4DinkelbachResult *res,
    XenoXPv4Stats *stats)
{
    if (!mm || !mm->mapped_base || !mm->ram_page_slab) return -1;
    return xeno_xpv4_dinkelbach(&mm->view, q_a, q_b, c_offset, max_iters, res, stats);
}

static inline int xeno_xpv4_mmap_masked_topk(
    const XenoXPv4Mmap *mm,
    const float *query,
    const uint64_t *active_mask,
    int k,
    int gamma,
    float score_scale,
    XenoXPv4Hit *out_hits,
    XenoXPv4Stats *stats)
{
    if (!mm || !mm->mapped_base || !mm->ram_page_slab) return -1;
    return xeno_xpv4_masked_topk(&mm->view, query, active_mask, k, gamma, score_scale, out_hits, stats);
}

#ifdef __cplusplus
}
#endif

#endif /* XENO_XPV4_MMAP_H */
