/*
 * test_xnf8.c — Comprehensive Bit-Exactness & Edge-Case Tests for XNF8
 *
 * SPDX-License-Identifier: MIT
 */

#include "../core/xeno_fp8.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t g_rng = 0xD1B54A32D192ED03ULL;
static uint32_t rng_u32(void) {
    uint64_t x = g_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_rng = x;
    return (uint32_t)((x * 0x2545F4914F6CDD1DULL) >> 32);
}

static void fill_engram_like(uint8_t *buf, uint32_t rows) {
    for (uint32_t r = 0; r < rows; ++r) {
        uint8_t *row = buf + (size_t)r * XNF8_ROW_BYTES;
        for (uint32_t j = 0; j < XNF8_ROW_VALUES; ++j) {
            uint32_t u = rng_u32() % 100u;
            uint8_t exp4 = (u < 45) ? 7 : (u < 70) ? 6 : (u < 85) ? 5 : (u < 94) ? 4 : (uint8_t)(rng_u32() & 15u);
            uint8_t sign = (uint8_t)((rng_u32() & 1u) << 7);
            uint8_t mant = (uint8_t)(rng_u32() & 7u);
            row[j] = (uint8_t)(sign | (exp4 << 3) | mant);
        }
        for (uint32_t s = 0; s < XNF8_ROW_SCALES; ++s) {
            uint32_t u = rng_u32() % 100u;
            row[XNF8_ROW_VALUES + s] = (u < 76) ? 120 : (u < 98) ? 119 : 121;
        }
    }
}

static void wr_le64(uint8_t *p, uint64_t v) {
    for (int i = 0; i < 8; ++i) p[i] = (uint8_t)((v >> (8 * i)) & 0xFFu);
}

static int test_roundtrip_buf(const char *label, const uint8_t *src, uint32_t rows, uint32_t flags, int expect_shrink) {
    size_t cap = xnf8_max_compressed_size(rows) + 512;
    uint8_t *comp = (uint8_t *)malloc(cap);
    uint8_t *dec = (uint8_t *)malloc((size_t)rows * XNF8_ROW_BYTES);
    if (!comp || !dec) { free(comp); free(dec); return 1; }

    int n = xnf8_compress_group(src, rows, comp, cap, flags);
    if (n <= 0) {
        fprintf(stderr, "FAIL [%s]: compress rc=%d\n", label, n);
        free(comp); free(dec); return 1;
    }
    size_t padded = ((size_t)n + XNF8_SECTOR_ALIGN - 1u) & ~(size_t)(XNF8_SECTOR_ALIGN - 1u);
    if (padded <= cap) memset(comp + n, 0xAA, padded - (size_t)n);

    int rc = xnf8_decompress_group(comp, padded, rows, dec, (size_t)rows * XNF8_ROW_BYTES);
    if (rc != XNF8_OK || memcmp(src, dec, (size_t)rows * XNF8_ROW_BYTES) != 0) {
        fprintf(stderr, "FAIL [%s]: decompress rc=%d or memcmp mismatch\n", label, rc);
        free(comp); free(dec); return 1;
    }
    if (expect_shrink && (size_t)n >= (size_t)rows * XNF8_ROW_BYTES) {
        fprintf(stderr, "FAIL [%s]: expected shrink, got %d >= %zu\n", label, n, (size_t)rows * XNF8_ROW_BYTES);
        free(comp); free(dec); return 1;
    }
    printf("PASS [%s]: rows=%u raw=%zu comp=%d (%.2f%%) mode=%u exp=%u sc=%u\n",
           label, rows, (size_t)rows * XNF8_ROW_BYTES, n,
           100.0 * (double)n / ((double)rows * XNF8_ROW_BYTES),
           comp[0], comp[1], comp[2]);
    free(comp); free(dec);
    return 0;
}

static int test_container_roundtrip(void) {
    const uint32_t total_rows = 200; /* 200 % 64 = 8 (tests partial tail group!) */
    const uint64_t lo = 1000, hi = 1200, full_total = 5000;
    const char *bin_path = "/tmp/test_xnf8_in.bin";
    const char *xnf8_path = "/tmp/test_xnf8_out.xnf8";

    uint8_t *raw = (uint8_t *)malloc((size_t)total_rows * XNF8_ROW_BYTES);
    if (!raw) return 1;
    fill_engram_like(raw, total_rows);

    /* Write synthetic DSV41EN1 file */
    FILE *fp = fopen(bin_path, "wb");
    if (!fp) { free(raw); return 1; }
    uint8_t hdr[4096];
    memset(hdr, 0, sizeof(hdr));
    wr_le64(hdr + 0,  0x31344E4531565344ULL);
    wr_le64(hdr + 8,  14);
    wr_le64(hdr + 16, lo);
    wr_le64(hdr + 24, hi);
    wr_le64(hdr + 32, full_total);
    wr_le64(hdr + 40, XNF8_ROW_BYTES);
    fwrite(hdr, 1, sizeof(hdr), fp);
    fwrite(raw, 1, (size_t)total_rows * XNF8_ROW_BYTES, fp);
    fclose(fp);

    uint64_t rb = 0, xb = 0;
    int rc = xnf8_pack_engram_bin(bin_path, xnf8_path, 64, 2, 1, &rb, &xb);
    if (rc != XNF8_OK) { fprintf(stderr, "FAIL container pack rc=%d\n", rc); free(raw); return 1; }

    uint64_t checked = 0, bad = 0;
    rc = xnf8_verify_engram_pair(bin_path, xnf8_path, &checked, &bad);
    if (rc != XNF8_OK || checked != total_rows || bad != 0) {
        fprintf(stderr, "FAIL container verify rc=%d checked=%llu bad=%llu\n",
                rc, (unsigned long long)checked, (unsigned long long)bad);
        free(raw); return 1;
    }

    /* Random-access cross-group slice check */
    xnf8_file_t xf;
    if (xnf8_open(xnf8_path, &xf) != XNF8_OK) { fprintf(stderr, "FAIL open\n"); free(raw); return 1; }
    uint8_t slice[15 * XNF8_ROW_BYTES];
    rc = xnf8_read_rows(&xf, 60, 15, slice); /* straddles group 0 -> group 1 */
    if (rc != XNF8_OK || memcmp(slice, raw + 60 * XNF8_ROW_BYTES, sizeof(slice)) != 0) {
        fprintf(stderr, "FAIL straddled read_rows\n");
        xnf8_close(&xf); free(raw); return 1;
    }
    for (uint64_t g = 0; g <= xf.hdr.num_groups; ++g) {
        if (g > 0 && xf.sector_off[g] <= xf.sector_off[g - 1]) {
            fprintf(stderr, "FAIL monotonic sector index\n");
            xnf8_close(&xf); free(raw); return 1;
        }
    }
    xnf8_close(&xf);

    /* Open with XNF8_OPEN_DIRECT (auto-fallback safe on tmpfs, real O_DIRECT on ext4/NVMe) */
    xnf8_file_t xfd;
    if (xnf8_open_ex(xnf8_path, XNF8_OPEN_DIRECT, &xfd) != XNF8_OK) {
        fprintf(stderr, "FAIL open_ex(DIRECT)\n"); free(raw); return 1;
    }
    memset(slice, 0, sizeof(slice));
    rc = xnf8_read_rows(&xfd, 60, 15, slice);
    if (rc != XNF8_OK || memcmp(slice, raw + 60 * XNF8_ROW_BYTES, sizeof(slice)) != 0) {
        fprintf(stderr, "FAIL DIRECT straddled read_rows\n");
        xnf8_close(&xfd); free(raw); return 1;
    }
    /* Deduplicated batch gather with repeated hot group IDs (including partial tail group 3) */
    const uint64_t gids[6] = {1u, 3u, 1u, 0u, 3u, 1u};
    const size_t stride = 64u * XNF8_ROW_BYTES;
    uint8_t *batch_buf = (uint8_t *)malloc(6u * stride);
    if (!batch_buf) { xnf8_close(&xfd); free(raw); return 1; }
    memset(batch_buf, 0, 6u * stride);
    size_t unique_reads = 0u;
    rc = xnf8_read_groups_batch(&xfd, gids, 6u, batch_buf, stride, &unique_reads);
    if (rc != XNF8_OK || unique_reads != 3u) {
        fprintf(stderr, "FAIL batch gather rc=%d unique=%zu (expected 3)\n", rc, unique_reads);
        free(batch_buf); xnf8_close(&xfd); free(raw); return 1;
    }
    for (size_t i = 0u; i < 6u; ++i) {
        uint64_t gid = gids[i];
        uint64_t r0 = gid * 64u;
        uint64_t rcnt = (total_rows - r0 < 64u) ? (total_rows - r0) : 64u;
        if (memcmp(batch_buf + i * stride, raw + r0 * XNF8_ROW_BYTES, (size_t)rcnt * XNF8_ROW_BYTES) != 0) {
            fprintf(stderr, "FAIL batch gather slot %zu (gid=%llu) mismatch\n", i, (unsigned long long)gid);
            free(batch_buf); xnf8_close(&xfd); free(raw); return 1;
        }
    }
    /* Empty batch is a clean no-op */
    size_t zero_reads = 99u;
    if (xnf8_read_groups_batch(&xfd, NULL, 0u, NULL, 0u, &zero_reads) != XNF8_OK || zero_reads != 0u) {
        fprintf(stderr, "FAIL empty batch gather\n");
        free(batch_buf); xnf8_close(&xfd); free(raw); return 1;
    }
    int direct_active = xfd.is_direct;
    xnf8_close(&xfd);

    /* Open with XNF8_OPEN_DONTNEED page-cache guard */
    xnf8_file_t xdn;
    if (xnf8_open_ex(xnf8_path, XNF8_OPEN_DONTNEED, &xdn) != XNF8_OK) {
        fprintf(stderr, "FAIL open_ex(DONTNEED)\n"); free(batch_buf); free(raw); return 1;
    }
    memset(batch_buf, 0, stride);
    rc = xnf8_read_group(&xdn, 2u, batch_buf, stride);
    if (rc != XNF8_OK || memcmp(batch_buf, raw + 128u * XNF8_ROW_BYTES, stride) != 0) {
        fprintf(stderr, "FAIL DONTNEED read_group\n");
        xnf8_close(&xdn); free(batch_buf); free(raw); return 1;
    }
    xnf8_close(&xdn);
    free(batch_buf);

    remove(bin_path);
    remove(xnf8_path);
    free(raw);
    printf("PASS [container_roundtrip]: %u rows (%llu -> %llu B, %.2f%%), direct=%d batch_unique=3/6 DONTNEED OK\n",
           total_rows, (unsigned long long)rb, (unsigned long long)xb, 100.0 * (double)xb / (double)rb, direct_active);
    return 0;
}

int main(void) {
    int fail = 0;

    /* 1. Exhaustive all 65,536 (UE8M0, FP8_E4M3) pairs packed into 256 rows */
    uint8_t *all_pairs = (uint8_t *)malloc(256u * XNF8_ROW_BYTES);
    for (uint32_t s = 0; s < 256u; ++s) {
        uint8_t *row = all_pairs + (size_t)s * XNF8_ROW_BYTES;
        for (uint32_t b = 0; b < 256u; ++b) row[b] = (uint8_t)b;
        for (uint32_t k = 0; k < 8u; ++k) row[256u + k] = (uint8_t)s;
    }
    fail |= test_roundtrip_buf("exhaustive_65536_pairs", all_pairs, 256, XNF8_FLAG_CRC32C, 0);
    free(all_pairs);

    /* 2. Engram-like skewed exponent & UE8M0 distribution (G=32, G=64, G=128) */
    uint8_t *eng = (uint8_t *)malloc(128u * XNF8_ROW_BYTES);
    fill_engram_like(eng, 128);
    fail |= test_roundtrip_buf("engram_g32", eng, 32, XNF8_FLAG_CRC32C, 1);
    fail |= test_roundtrip_buf("engram_g64", eng, 64, XNF8_FLAG_CRC32C, 1);
    fail |= test_roundtrip_buf("engram_g128", eng, 128, 0, 1);
    free(eng);

    /* 3. Adversarial uniform random bytes (must stay lossless via raw fallback!) */
    uint8_t *adv = (uint8_t *)malloc(64u * XNF8_ROW_BYTES);
    for (size_t i = 0; i < 64u * XNF8_ROW_BYTES; ++i) adv[i] = (uint8_t)(rng_u32() & 0xFFu);
    fail |= test_roundtrip_buf("adversarial_uniform_random", adv, 64, XNF8_FLAG_CRC32C, 0);
    free(adv);

    /* 4. Single-row tail edge case */
    uint8_t one[XNF8_ROW_BYTES];
    fill_engram_like(one, 1);
    fail |= test_roundtrip_buf("single_row_tail", one, 1, 0, 0);

    /* 5. Full container file pack/verify/straddled read */
    fail |= test_container_roundtrip();

    if (fail) {
        fprintf(stderr, "XNF8 TESTS FAILED\n");
        return 1;
    }
    printf("ALL XNF8 TESTS PASSED (memcmp == 0)\n");
    return 0;
}
