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

#if defined(_WIN32)
  #include <process.h>
  #define XNF8_TEST_GETPID() ((unsigned long)_getpid())
#else
  #include <unistd.h>
  #define XNF8_TEST_GETPID() ((unsigned long)getpid())
#endif

static const char *pick_tmp_dir(void) {
    const char *d = getenv("TMPDIR");
    if (d && d[0] != '\0') return d;
    d = getenv("TEMP");
    if (d && d[0] != '\0') return d;
    d = getenv("TMP");
    if (d && d[0] != '\0') return d;
    return ".";
}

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
    const char *tmpdir = pick_tmp_dir();
    unsigned long pid = XNF8_TEST_GETPID();
    char bin_path[512];
    char xnf8_path[512];
    snprintf(bin_path, sizeof(bin_path), "%s/test_xnf8_in_%lu.bin", tmpdir, pid);
    snprintf(xnf8_path, sizeof(xnf8_path), "%s/test_xnf8_out_%lu.xnf8", tmpdir, pid);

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

static int test_delta_span_mode(void) {
    const uint32_t rows = 64u; /* n_sc = 512 */
    const size_t raw_bytes = (size_t)rows * XNF8_ROW_BYTES;
    size_t cap = xnf8_max_compressed_size(rows) + 512u;
    uint8_t *src = (uint8_t *)malloc(raw_bytes);
    uint8_t *comp = (uint8_t *)malloc(cap);
    uint8_t *dec = (uint8_t *)malloc(raw_bytes);
    if (!src || !comp || !dec) {
        free(src); free(comp); free(dec);
        return 1;
    }
    fill_engram_like(src, rows);

    /* Case A: 3 distinct exponents spanning 2 (119, 120, 121) -> DELTA_SPAN(bits=2) beats PALETTE by 2B */
    for (uint32_t r = 0u; r < rows; ++r) {
        uint8_t *sc = src + (size_t)r * XNF8_ROW_BYTES + XNF8_ROW_VALUES;
        for (uint32_t s = 0u; s < XNF8_ROW_SCALES; ++s) {
            sc[s] = (uint8_t)(119u + ((r + s) % 3u));
        }
    }
    int n3 = xnf8_compress_group(src, rows, comp, cap, XNF8_FLAG_CRC32C);
    if (n3 <= 0 || comp[0] != XNF8_MODE_SPLIT_RANS || comp[2] != XNF8_SC_DELTA_SPAN) {
        fprintf(stderr, "FAIL [delta_span_3]: n=%d mode=%u sc=%u (expected sc=%u)\n",
                n3, comp[0], comp[2], XNF8_SC_DELTA_SPAN);
        free(src); free(comp); free(dec); return 1;
    }
    uint32_t exp_len3 = (uint32_t)comp[4] | ((uint32_t)comp[5] << 8) | ((uint32_t)comp[6] << 16) | ((uint32_t)comp[7] << 24);
    uint32_t sc_len3  = (uint32_t)comp[8] | ((uint32_t)comp[9] << 8) | ((uint32_t)comp[10] << 16) | ((uint32_t)comp[11] << 24);
    const size_t n_sm = ((size_t)rows * XNF8_ROW_VALUES) >> 1;
    const uint8_t *sc_pkt3 = comp + XNF8_PACKET_HDR_BYTES + n_sm + exp_len3;
    const uint32_t expected_sc_len3 = 2u + (rows * XNF8_ROW_SCALES * 2u + 7u) / 8u; /* 130 vs palette 132 */
    if (sc_len3 != expected_sc_len3 || sc_pkt3[0] != 119u || sc_pkt3[1] != 2u) {
        fprintf(stderr, "FAIL [delta_span_3]: sc_len=%u (exp %u) base=%u bits=%u\n",
                sc_len3, expected_sc_len3, sc_pkt3[0], sc_pkt3[1]);
        free(src); free(comp); free(dec); return 1;
    }
    if (xnf8_decompress_group(comp, (size_t)n3, rows, dec, raw_bytes) != XNF8_OK ||
        memcmp(src, dec, raw_bytes) != 0) {
        fprintf(stderr, "FAIL [delta_span_3]: roundtrip mismatch\n");
        free(src); free(comp); free(dec); return 1;
    }

    /* Case B: 2 adjacent exponents (120, 121) -> DELTA_SPAN(bits=1) beats PALETTE by 1B */
    for (uint32_t r = 0u; r < rows; ++r) {
        uint8_t *sc = src + (size_t)r * XNF8_ROW_BYTES + XNF8_ROW_VALUES;
        for (uint32_t s = 0u; s < XNF8_ROW_SCALES; ++s) {
            sc[s] = (uint8_t)(120u + ((r + s) & 1u));
        }
    }
    int n2 = xnf8_compress_group(src, rows, comp, cap, XNF8_FLAG_CRC32C);
    if (n2 <= 0 || comp[0] != XNF8_MODE_SPLIT_RANS || comp[2] != XNF8_SC_DELTA_SPAN) {
        fprintf(stderr, "FAIL [delta_span_2]: n=%d mode=%u sc=%u\n", n2, comp[0], comp[2]);
        free(src); free(comp); free(dec); return 1;
    }
    uint32_t exp_len2 = (uint32_t)comp[4] | ((uint32_t)comp[5] << 8) | ((uint32_t)comp[6] << 16) | ((uint32_t)comp[7] << 24);
    uint32_t sc_len2  = (uint32_t)comp[8] | ((uint32_t)comp[9] << 8) | ((uint32_t)comp[10] << 16) | ((uint32_t)comp[11] << 24);
    const uint8_t *sc_pkt2 = comp + XNF8_PACKET_HDR_BYTES + n_sm + exp_len2;
    const uint32_t expected_sc_len2 = 2u + (rows * XNF8_ROW_SCALES + 7u) / 8u; /* 66 vs palette 67 */
    if (sc_len2 != expected_sc_len2 || sc_pkt2[0] != 120u || sc_pkt2[1] != 1u) {
        fprintf(stderr, "FAIL [delta_span_2]: sc_len=%u (exp %u) base=%u bits=%u\n",
                sc_len2, expected_sc_len2, sc_pkt2[0], sc_pkt2[1]);
        free(src); free(comp); free(dec); return 1;
    }
    if (xnf8_decompress_group(comp, (size_t)n2, rows, dec, raw_bytes) != XNF8_OK ||
        memcmp(src, dec, raw_bytes) != 0) {
        fprintf(stderr, "FAIL [delta_span_2]: roundtrip mismatch\n");
        free(src); free(comp); free(dec); return 1;
    }

    /* Case C: 4 distinct exponents spanning 3 (252..255) -> DELTA_SPAN(bits=2) beats PALETTE by 3B */
    for (uint32_t r = 0u; r < rows; ++r) {
        uint8_t *sc = src + (size_t)r * XNF8_ROW_BYTES + XNF8_ROW_VALUES;
        for (uint32_t s = 0u; s < XNF8_ROW_SCALES; ++s) {
            sc[s] = (uint8_t)(252u + ((r + s) & 3u));
        }
    }
    int n4 = xnf8_compress_group(src, rows, comp, cap, XNF8_FLAG_CRC32C);
    if (n4 <= 0 || comp[0] != XNF8_MODE_SPLIT_RANS || comp[2] != XNF8_SC_DELTA_SPAN) {
        fprintf(stderr, "FAIL [delta_span_4]: n=%d mode=%u sc=%u\n", n4, comp[0], comp[2]);
        free(src); free(comp); free(dec); return 1;
    }
    if (xnf8_decompress_group(comp, (size_t)n4, rows, dec, raw_bytes) != XNF8_OK ||
        memcmp(src, dec, raw_bytes) != 0) {
        fprintf(stderr, "FAIL [delta_span_4]: roundtrip mismatch\n");
        free(src); free(comp); free(dec); return 1;
    }

    /* Case D: Corrupt bits=3 rejected cleanly with XNF8_ERR_FMT */
    uint32_t exp_len4 = (uint32_t)comp[4] | ((uint32_t)comp[5] << 8) | ((uint32_t)comp[6] << 16) | ((uint32_t)comp[7] << 24);
    comp[XNF8_PACKET_HDR_BYTES + n_sm + exp_len4 + 1u] = 3u;
    if (xnf8_decompress_group(comp, (size_t)n4, rows, dec, raw_bytes) != XNF8_ERR_FMT) {
        fprintf(stderr, "FAIL [delta_span_corrupt_bits]: expected XNF8_ERR_FMT\n");
        free(src); free(comp); free(dec); return 1;
    }

    /* Case E: span=0 (constant scale) stays PALETTE (2B < 66B) */
    for (uint32_t r = 0u; r < rows; ++r) {
        memset(src + (size_t)r * XNF8_ROW_BYTES + XNF8_ROW_VALUES, 127, XNF8_ROW_SCALES);
    }
    int n0 = xnf8_compress_group(src, rows, comp, cap, 0u);
    if (n0 <= 0 || comp[0] != XNF8_MODE_SPLIT_RANS || comp[2] != XNF8_SC_PALETTE) {
        fprintf(stderr, "FAIL [delta_span_const]: expected PALETTE, got sc=%u\n", comp[2]);
        free(src); free(comp); free(dec); return 1;
    }
    if (xnf8_decompress_group(comp, (size_t)n0, rows, dec, raw_bytes) != XNF8_OK ||
        memcmp(src, dec, raw_bytes) != 0) {
        fprintf(stderr, "FAIL [delta_span_const]: roundtrip mismatch\n");
        free(src); free(comp); free(dec); return 1;
    }

    /* Case F: 2 scales spanning 3 (100, 103) -> PALETTE(1+2+64=67B) beats DELTA_SPAN(2+128=130B) */
    for (uint32_t r = 0u; r < rows; ++r) {
        uint8_t *sc = src + (size_t)r * XNF8_ROW_BYTES + XNF8_ROW_VALUES;
        for (uint32_t s = 0u; s < XNF8_ROW_SCALES; ++s) {
            sc[s] = ((r + s) & 1u) ? 103u : 100u;
        }
    }
    int ns = xnf8_compress_group(src, rows, comp, cap, 0u);
    if (ns <= 0 || comp[0] != XNF8_MODE_SPLIT_RANS || comp[2] != XNF8_SC_PALETTE) {
        fprintf(stderr, "FAIL [delta_span_sparse2]: expected PALETTE, got sc=%u\n", comp[2]);
        free(src); free(comp); free(dec); return 1;
    }
    if (xnf8_decompress_group(comp, (size_t)ns, rows, dec, raw_bytes) != XNF8_OK ||
        memcmp(src, dec, raw_bytes) != 0) {
        fprintf(stderr, "FAIL [delta_span_sparse2]: roundtrip mismatch\n");
        free(src); free(comp); free(dec); return 1;
    }

    free(src); free(comp); free(dec);
    printf("PASS [delta_span_mode]: 1b(66B<67B), 2b(130B<132B/133B), const->PALETTE, sparse2->PALETTE, memcmp==0\n");
    return 0;
}

static int test_decode_ue8m0(void) {
    float f0 = xnf8_decode_ue8m0_f32(0u);
    float f1 = xnf8_decode_ue8m0_f32(1u);
    float f127 = xnf8_decode_ue8m0_f32(127u);
    float f254 = xnf8_decode_ue8m0_f32(254u);
    float f255 = xnf8_decode_ue8m0_f32(255u);
    uint32_t u0 = 0u, u1 = 0u, u127 = 0u, u254 = 0u, u255 = 0u;
    memcpy(&u0, &f0, 4);
    memcpy(&u1, &f1, 4);
    memcpy(&u127, &f127, 4);
    memcpy(&u254, &f254, 4);
    memcpy(&u255, &f255, 4);
    if (u0 != 0x00400000u || u1 != 0x00800000u || u127 != 0x3F800000u ||
        u254 != 0x7F000000u || u255 != 0x00000000u) {
        fprintf(stderr, "FAIL [decode_ue8m0]: u0=0x%08x u1=0x%08x u127=0x%08x u254=0x%08x u255=0x%08x\n",
                u0, u1, u127, u254, u255);
        return 1;
    }
    printf("PASS [decode_ue8m0]: 0->0x00400000(2^-127) 127->1.0f 255->0.0f sentinel OK\n");
    return 0;
}

static int test_step_prefetch_cache(void) {
    Xnf8StepPrefetchCache *cache = (Xnf8StepPrefetchCache *)malloc(sizeof(*cache));
    if (!cache) return 1;
    xnf8_step_cache_init(cache);

    uint8_t row_a[XNF8_ROW_BYTES], row_b[XNF8_ROW_BYTES], out[XNF8_ROW_BYTES];
    for (size_t i = 0u; i < XNF8_ROW_BYTES; ++i) {
        row_a[i] = (uint8_t)(i ^ 0x5Au);
        row_b[i] = (uint8_t)(i ^ 0xA5u);
    }
    size_t out_len = 0u;

    /* Initial miss */
    if (xnf8_step_cache_get(cache, 42ULL, out, sizeof(out), &out_len) != 0) {
        fprintf(stderr, "FAIL [step_cache]: expected initial miss\n");
        free(cache); return 1;
    }
    /* Put and hit */
    if (xnf8_step_cache_put(cache, 42ULL, row_a, sizeof(row_a)) != XNF8_OK) {
        fprintf(stderr, "FAIL [step_cache]: put failed\n");
        free(cache); return 1;
    }
    memset(out, 0, sizeof(out));
    if (xnf8_step_cache_get(cache, 42ULL, out, sizeof(out), &out_len) != 1 ||
        out_len != sizeof(row_a) || memcmp(out, row_a, sizeof(row_a)) != 0) {
        fprintf(stderr, "FAIL [step_cache]: expected hit with exact payload\n");
        free(cache); return 1;
    }

    /* O(1) gen reset invalidates immediately */
    xnf8_step_cache_reset_gen(cache);
    if (xnf8_step_cache_get(cache, 42ULL, out, sizeof(out), &out_len) != 0) {
        fprintf(stderr, "FAIL [step_cache]: expected miss after reset_gen\n");
        free(cache); return 1;
    }

    /* Test 32-bit wraparound: entry stamped at gen=1 must NOT falsely hit after 0xFFFFFFFF -> 0 -> 1 */
    xnf8_step_cache_init(cache);
    if (xnf8_step_cache_put(cache, 99ULL, row_b, sizeof(row_b)) != XNF8_OK) {
        fprintf(stderr, "FAIL [step_cache]: wraparound put failed\n");
        free(cache); return 1;
    }
    cache->cur_gen = 0xFFFFFFFFu;
    xnf8_step_cache_reset_gen(cache);
    if (cache->cur_gen != 1u) {
        fprintf(stderr, "FAIL [step_cache]: cur_gen after wraparound = %u (exp 1)\n", cache->cur_gen);
        free(cache); return 1;
    }
    if (xnf8_step_cache_get(cache, 99ULL, out, sizeof(out), &out_len) != 0) {
        fprintf(stderr, "FAIL [step_cache]: stale gen=1 entry hit after wraparound\n");
        free(cache); return 1;
    }
    /* Fresh put after wraparound works */
    if (xnf8_step_cache_put(cache, 99ULL, row_a, 128u) != XNF8_OK ||
        xnf8_step_cache_get(cache, 99ULL, out, sizeof(out), &out_len) != 1 ||
        out_len != 128u || memcmp(out, row_a, 128u) != 0) {
        fprintf(stderr, "FAIL [step_cache]: post-wraparound put/get failed\n");
        free(cache); return 1;
    }
    /* Oversized length rejected */
    if (xnf8_step_cache_put(cache, 1ULL, row_a, XNF8_ROW_BYTES + 1u) != XNF8_ERR_BOUNDS) {
        fprintf(stderr, "FAIL [step_cache]: expected XNF8_ERR_BOUNDS for oversized put\n");
        free(cache); return 1;
    }

    free(cache);
    printf("PASS [step_prefetch_cache]: 2048 slots O(1) gen-reset hit/miss/wraparound OK\n");
    return 0;
}

static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a;
    uint64_t y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static int write_synth_bin(const char *path, uint64_t layer, uint64_t lo, uint64_t hi, uint64_t full_total, const uint8_t *raw) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return 1;
    uint8_t hdr[4096];
    memset(hdr, 0, sizeof(hdr));
    wr_le64(hdr + 0,  0x31344E4531565344ULL);
    wr_le64(hdr + 8,  layer);
    wr_le64(hdr + 16, lo);
    wr_le64(hdr + 24, hi);
    wr_le64(hdr + 32, full_total);
    wr_le64(hdr + 40, XNF8_ROW_BYTES);
    size_t n_bytes = (size_t)(hi - lo) * XNF8_ROW_BYTES;
    int bad = (fwrite(hdr, 1, sizeof(hdr), fp) != sizeof(hdr)) || (fwrite(raw, 1, n_bytes, fp) != n_bytes);
    fclose(fp);
    return bad;
}

static int test_scatter_rows_mt(void) {
    const uint32_t nrows = 2000; /* 2000 % 64 = 16 partial tail */
    const uint64_t lo = 10000, hi = lo + nrows, full_total = 25000;
    const uint32_t gr = 64;
    const char *tmpdir = pick_tmp_dir();
    unsigned long pid = XNF8_TEST_GETPID();
    char bin_path[512];
    char xnf8_path[512];
    snprintf(bin_path, sizeof(bin_path), "%s/test_xnf8_scatter_in_%lu.bin", tmpdir, pid);
    snprintf(xnf8_path, sizeof(xnf8_path), "%s/test_xnf8_scatter_out_%lu.xnf8", tmpdir, pid);

    uint8_t *raw = (uint8_t *)malloc((size_t)nrows * XNF8_ROW_BYTES);
    if (!raw) return 1;
    fill_engram_like(raw, nrows);
    if (write_synth_bin(bin_path, 1, lo, hi, full_total, raw) != 0) { free(raw); return 1; }

    uint64_t rb = 0, xb = 0;
    if (xnf8_pack_engram_bin(bin_path, xnf8_path, gr, 4, 0, &rb, &xb) != XNF8_OK) {
        fprintf(stderr, "FAIL [scatter_mt]: pack\n");
        free(raw); return 1;
    }

    xnf8_file_t xf;
    if (xnf8_open(xnf8_path, &xf) != XNF8_OK) {
        fprintf(stderr, "FAIL [scatter_mt]: open\n");
        free(raw); return 1;
    }

    /* Build a 4-extent I/O buffer with sentinel gaps between extents. */
    const size_t n_exts = 4;
    xnf8_io_extent_t exts[4];
    size_t g_per_ext = ((size_t)xf.hdr.num_groups + n_exts - 1u) / n_exts;
    size_t total_io = 0;
    for (size_t e = 0; e < n_exts; ++e) {
        size_t g0 = e * g_per_ext;
        size_t g1 = g0 + g_per_ext;
        if (g1 > (size_t)xf.hdr.num_groups) g1 = (size_t)xf.hdr.num_groups;
        uint64_t off = xf.hdr.data_off + (uint64_t)xf.sector_off[g0] * XNF8_SECTOR_ALIGN;
        uint64_t len = (uint64_t)(xf.sector_off[g1] - xf.sector_off[g0]) * XNF8_SECTOR_ALIGN;
        exts[e].off = off;
        exts[e].len = len;
        exts[e].at = total_io;
        total_io += (size_t)len + 4096u;
    }

    uint8_t *io_buf = (uint8_t *)malloc(total_io);
    FILE *fp = fopen(xnf8_path, "rb");
    if (!io_buf || !fp) {
        if (fp) fclose(fp);
        free(io_buf); xnf8_close(&xf); free(raw); return 1;
    }
    memset(io_buf, 0xDD, total_io);
    for (size_t e = 0; e < n_exts; ++e) {
        if (fseek(fp, (long)exts[e].off, SEEK_SET) != 0 ||
            fread(io_buf + exts[e].at, 1, (size_t)exts[e].len, fp) != (size_t)exts[e].len) {
            fprintf(stderr, "FAIL [scatter_mt]: fill extent %zu\n", e);
            fclose(fp); free(io_buf); xnf8_close(&xf); free(raw); return 1;
        }
    }
    fclose(fp);

    /* Empty batch no-op check */
    if (xnf8_scatter_rows_mt(NULL, 0, NULL, 0, NULL, 0, lo, hi, gr, NULL, 0, NULL, 0) != XNF8_OK) {
        fprintf(stderr, "FAIL [scatter_mt]: empty batch\n");
        free(io_buf); xnf8_close(&xf); free(raw); return 1;
    }
    /* Out-of-bounds row check */
    uint64_t bad_row = hi;
    uint8_t bad_dst[XNF8_ROW_BYTES];
    if (xnf8_scatter_rows_mt(io_buf, total_io, exts, n_exts, xf.sector_off, xf.hdr.data_off,
                             lo, hi, gr, &bad_row, 1, bad_dst, 1) != XNF8_ERR_BOUNDS) {
        fprintf(stderr, "FAIL [scatter_mt]: expected OOB error\n");
        free(io_buf); xnf8_close(&xf); free(raw); return 1;
    }

    const size_t cases[4] = {1u, 17u, 512u, 4096u};
    for (size_t ci = 0; ci < 4; ++ci) {
        size_t n_rows = cases[ci];
        uint64_t *rows = (uint64_t *)malloc(n_rows * sizeof(uint64_t));
        uint8_t *dst_ref = (uint8_t *)malloc(n_rows * XNF8_ROW_BYTES);
        uint8_t *dst_mt = (uint8_t *)malloc(n_rows * XNF8_ROW_BYTES);
        if (!rows || !dst_ref || !dst_mt) {
            free(rows); free(dst_ref); free(dst_mt);
            free(io_buf); xnf8_close(&xf); free(raw); return 1;
        }
        for (size_t i = 0; i < n_rows; ++i) {
            rows[i] = lo + (rng_u32() % nrows);
        }
        if (n_rows >= 4) {
            rows[0] = lo;                 /* first row */
            rows[1] = hi - 1u;            /* partial tail row */
            rows[2] = lo + 63u;           /* group boundary */
            rows[3] = lo + 64u;
        }
        qsort(rows, n_rows, sizeof(uint64_t), cmp_u64);
        memset(dst_ref, 0x11, n_rows * XNF8_ROW_BYTES);
        memset(dst_mt, 0x22, n_rows * XNF8_ROW_BYTES);

        int rc_ref = xnf8_scatter_rows_mt(io_buf, total_io, exts, n_exts, xf.sector_off, xf.hdr.data_off,
                                          lo, hi, gr, rows, n_rows, dst_ref, 1);
        int rc_mt = xnf8_scatter_rows_mt(io_buf, total_io, exts, n_exts, xf.sector_off, xf.hdr.data_off,
                                         lo, hi, gr, rows, n_rows, dst_mt, 16);
        if (rc_ref != XNF8_OK || rc_mt != XNF8_OK ||
            memcmp(dst_ref, dst_mt, n_rows * XNF8_ROW_BYTES) != 0) {
            fprintf(stderr, "FAIL [scatter_mt]: n_rows=%zu rc_ref=%d rc_mt=%d mismatch\n", n_rows, rc_ref, rc_mt);
            free(rows); free(dst_ref); free(dst_mt);
            free(io_buf); xnf8_close(&xf); free(raw); return 1;
        }
        for (size_t i = 0; i < n_rows; ++i) {
            size_t loc = (size_t)(rows[i] - lo);
            if (memcmp(dst_mt + i * XNF8_ROW_BYTES, raw + loc * XNF8_ROW_BYTES, XNF8_ROW_BYTES) != 0) {
                fprintf(stderr, "FAIL [scatter_mt]: n_rows=%zu slot=%zu raw mismatch\n", n_rows, i);
                free(rows); free(dst_ref); free(dst_mt);
                free(io_buf); xnf8_close(&xf); free(raw); return 1;
            }
        }
        /* Re-run with num_threads=0 (auto) to verify persistent pool reuse */
        memset(dst_mt, 0x33, n_rows * XNF8_ROW_BYTES);
        int rc_auto = xnf8_scatter_rows_mt(io_buf, total_io, exts, n_exts, xf.sector_off, xf.hdr.data_off,
                                           lo, hi, gr, rows, n_rows, dst_mt, 0);
        if (rc_auto != XNF8_OK || memcmp(dst_ref, dst_mt, n_rows * XNF8_ROW_BYTES) != 0) {
            fprintf(stderr, "FAIL [scatter_mt]: n_rows=%zu auto rc=%d mismatch\n", n_rows, rc_auto);
            free(rows); free(dst_ref); free(dst_mt);
            free(io_buf); xnf8_close(&xf); free(raw); return 1;
        }
        free(rows); free(dst_ref); free(dst_mt);
    }

    xnf8_close(&xf);
    free(io_buf);
    free(raw);
    remove(bin_path);
    remove(xnf8_path);
    printf("PASS [scatter_rows_mt]: n_rows={1,17,512,4096}, 4 extents, 1T==16T==auto==raw (memcmp == 0)\n");
    return 0;
}

static int test_merge_roundtrip(const char *label, uint32_t split, uint32_t total_rows, uint32_t gr) {
    const char *tmpdir = pick_tmp_dir();
    unsigned long pid = XNF8_TEST_GETPID();
    char b0[512], b1[512], x0[512], x1[512], xo[512];
    snprintf(b0, sizeof(b0), "%s/test_xnf8_m_r0_%lu.bin", tmpdir, pid);
    snprintf(b1, sizeof(b1), "%s/test_xnf8_m_r1_%lu.bin", tmpdir, pid);
    snprintf(x0, sizeof(x0), "%s/test_xnf8_m_r0_%lu.xnf8", tmpdir, pid);
    snprintf(x1, sizeof(x1), "%s/test_xnf8_m_r1_%lu.xnf8", tmpdir, pid);
    snprintf(xo, sizeof(xo), "%s/test_xnf8_m_out_%lu.xnf8", tmpdir, pid);

    uint8_t *raw = (uint8_t *)malloc((size_t)total_rows * XNF8_ROW_BYTES);
    uint8_t *got = (uint8_t *)malloc((size_t)total_rows * XNF8_ROW_BYTES);
    if (!raw || !got) { free(raw); free(got); return 1; }
    fill_engram_like(raw, total_rows);

    if (write_synth_bin(b0, 14, 0, split, total_rows, raw) != 0 ||
        write_synth_bin(b1, 14, split, total_rows, total_rows, raw + (size_t)split * XNF8_ROW_BYTES) != 0) {
        free(raw); free(got); return 1;
    }

    uint64_t rb = 0, xb = 0;
    if (xnf8_pack_engram_bin(b0, x0, gr, 2, 0, &rb, &xb) != XNF8_OK ||
        xnf8_pack_engram_bin(b1, x1, gr, 2, 0, &rb, &xb) != XNF8_OK) {
        fprintf(stderr, "FAIL [%s]: pack inputs\n", label);
        free(raw); free(got); return 1;
    }

    uint64_t out_rows = 0, out_bytes = 0;
    int rc = xnf8_merge_shards(x0, x1, xo, 4, 1, &out_rows, &out_bytes);
    if (rc != XNF8_OK || out_rows != total_rows) {
        fprintf(stderr, "FAIL [%s]: merge rc=%d out_rows=%llu\n", label, rc, (unsigned long long)out_rows);
        free(raw); free(got); return 1;
    }

    xnf8_file_t xf;
    if (xnf8_open(xo, &xf) != XNF8_OK) {
        fprintf(stderr, "FAIL [%s]: open merged\n", label);
        free(raw); free(got); return 1;
    }
    if (xf.hdr.lo != 0u || xf.hdr.hi != total_rows || xf.hdr.total_rows != total_rows ||
        xf.hdr.group_rows != gr || xf.hdr.layer != 14u) {
        fprintf(stderr, "FAIL [%s]: header mismatch\n", label);
        xnf8_close(&xf); free(raw); free(got); return 1;
    }
    for (uint64_t g = 1; g <= xf.hdr.num_groups; ++g) {
        if (xf.sector_off[g] <= xf.sector_off[g - 1]) {
            fprintf(stderr, "FAIL [%s]: non-monotonic sector_off\n", label);
            xnf8_close(&xf); free(raw); free(got); return 1;
        }
    }
    rc = xnf8_read_rows(&xf, 0, total_rows, got);
    xnf8_close(&xf);
    if (rc != XNF8_OK || memcmp(raw, got, (size_t)total_rows * XNF8_ROW_BYTES) != 0) {
        fprintf(stderr, "FAIL [%s]: full readback mismatch rc=%d\n", label, rc);
        free(raw); free(got); return 1;
    }

    remove(b0); remove(b1); remove(x0); remove(x1); remove(xo);
    free(raw); free(got);
    printf("PASS [%s]: split=%u/%u (rem=%u) merged=%llu B bit-exact (memcmp == 0)\n",
           label, split, total_rows, split % gr, (unsigned long long)out_bytes);
    return 0;
}

static int file_size_exact_rb(const char *path, uint64_t *out_sz) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    if (fseek(fp, 0L, SEEK_END) != 0) {
        fclose(fp);
        return -1;
    }
    long pos = ftell(fp);
    fclose(fp);
    if (pos < 0) return -1;
    *out_sz = (uint64_t)pos;
    return 0;
}

/* Regression test for Windows O_BINARY: dense 0x0A, 0x0D 0x0A, and 0x1A bytes
 * (including incompressible raw-fallback groups) must never be CRLF-expanded
 * or truncated at Ctrl-Z during pack, verify, read, or merge. */
static int test_binary_lf_ctrlz_roundtrip(void) {
    const uint32_t total_rows = 128u;
    const uint32_t split = 64u;
    const char *tmpdir = pick_tmp_dir();
    unsigned long pid = XNF8_TEST_GETPID();
    char bin_full[512], x_full[512];
    char b0[512], b1[512], x0[512], x1[512], x_merged[512];
    snprintf(bin_full, sizeof(bin_full), "%s/test_xnf8_bin_full_%lu.bin", tmpdir, pid);
    snprintf(x_full,   sizeof(x_full),   "%s/test_xnf8_bin_full_%lu.xnf8", tmpdir, pid);
    snprintf(b0,       sizeof(b0),       "%s/test_xnf8_bin_r0_%lu.bin", tmpdir, pid);
    snprintf(b1,       sizeof(b1),       "%s/test_xnf8_bin_r1_%lu.bin", tmpdir, pid);
    snprintf(x0,       sizeof(x0),       "%s/test_xnf8_bin_r0_%lu.xnf8", tmpdir, pid);
    snprintf(x1,       sizeof(x1),       "%s/test_xnf8_bin_r1_%lu.xnf8", tmpdir, pid);
    snprintf(x_merged, sizeof(x_merged), "%s/test_xnf8_bin_m_%lu.xnf8", tmpdir, pid);

    uint8_t *raw = (uint8_t *)malloc((size_t)total_rows * XNF8_ROW_BYTES);
    uint8_t *got = (uint8_t *)malloc((size_t)total_rows * XNF8_ROW_BYTES);
    if (!raw || !got) {
        free(raw);
        free(got);
        return 1;
    }

    /* First 64 rows: Engram-like with injected 0x0A, 0x0D 0x0A, and 0x1A patterns. */
    fill_engram_like(raw, split);
    for (uint32_t r = 0u; r < split; ++r) {
        uint8_t *row = raw + (size_t)r * XNF8_ROW_BYTES;
        row[0] = 0x0Au;
        row[1] = 0x0Du;
        row[2] = 0x0Au;
        row[3] = 0x1Au;
        row[XNF8_ROW_VALUES + 0u] = 0x0Au;
        row[XNF8_ROW_VALUES + 1u] = 0x1Au;
    }

    /* Second 64 rows: incompressible pseudo-random bytes dense with 0x0A/0x1A
     * so xnf8_compress_group selects XNF8_MODE_RAW and stores them verbatim. */
    for (uint32_t r = split; r < total_rows; ++r) {
        uint8_t *row = raw + (size_t)r * XNF8_ROW_BYTES;
        for (uint32_t j = 0u; j < XNF8_ROW_BYTES; ++j) {
            uint32_t v = rng_u32() & 0xFFu;
            if ((j % 16u) == 0u) v = 0x0Au;
            else if ((j % 16u) == 1u) v = 0x0Du;
            else if ((j % 16u) == 2u) v = 0x0Au;
            else if ((j % 16u) == 3u) v = 0x1Au;
            row[j] = (uint8_t)v;
        }
    }

    int fail = 0;
    if (write_synth_bin(bin_full, 7u, 0u, total_rows, total_rows, raw) != 0 ||
        write_synth_bin(b0, 7u, 0u, split, total_rows, raw) != 0 ||
        write_synth_bin(b1, 7u, split, total_rows, total_rows, raw + (size_t)split * XNF8_ROW_BYTES) != 0) {
        fprintf(stderr, "FAIL [binary_lf_ctrlz]: write_synth_bin\n");
        fail = 1;
        goto cleanup;
    }

    uint64_t rb = 0u, xb = 0u, disk_sz = 0u;
    if (xnf8_pack_engram_bin(bin_full, x_full, 32u, 2, 1, &rb, &xb) != XNF8_OK) {
        fprintf(stderr, "FAIL [binary_lf_ctrlz]: pack full\n");
        fail = 1;
        goto cleanup;
    }
    if (file_size_exact_rb(x_full, &disk_sz) != 0 || disk_sz != xb) {
        fprintf(stderr, "FAIL [binary_lf_ctrlz]: full size mismatch disk=%llu xb=%llu\n",
                (unsigned long long)disk_sz, (unsigned long long)xb);
        fail = 1;
        goto cleanup;
    }

    uint64_t checked = 0u, bad = 0u;
    if (xnf8_verify_engram_pair(bin_full, x_full, &checked, &bad) != XNF8_OK ||
        checked != total_rows || bad != 0u) {
        fprintf(stderr, "FAIL [binary_lf_ctrlz]: verify checked=%llu bad=%llu\n",
                (unsigned long long)checked, (unsigned long long)bad);
        fail = 1;
        goto cleanup;
    }

    xnf8_file_t xf;
    if (xnf8_open(x_full, &xf) != XNF8_OK) {
        fprintf(stderr, "FAIL [binary_lf_ctrlz]: open full\n");
        fail = 1;
        goto cleanup;
    }
    int rrc = xnf8_read_rows(&xf, 0u, total_rows, got);
    xnf8_close(&xf);
    if (rrc != XNF8_OK || memcmp(raw, got, (size_t)total_rows * XNF8_ROW_BYTES) != 0) {
        fprintf(stderr, "FAIL [binary_lf_ctrlz]: full readback mismatch rc=%d\n", rrc);
        fail = 1;
        goto cleanup;
    }

    uint64_t rb0 = 0u, xb0 = 0u, rb1 = 0u, xb1 = 0u;
    if (xnf8_pack_engram_bin(b0, x0, 32u, 2, 1, &rb0, &xb0) != XNF8_OK ||
        xnf8_pack_engram_bin(b1, x1, 32u, 2, 1, &rb1, &xb1) != XNF8_OK) {
        fprintf(stderr, "FAIL [binary_lf_ctrlz]: pack halves\n");
        fail = 1;
        goto cleanup;
    }
    uint64_t out_rows = 0u, out_bytes = 0u;
    if (xnf8_merge_shards(x0, x1, x_merged, 2, 1, &out_rows, &out_bytes) != XNF8_OK ||
        out_rows != total_rows) {
        fprintf(stderr, "FAIL [binary_lf_ctrlz]: merge halves\n");
        fail = 1;
        goto cleanup;
    }
    if (file_size_exact_rb(x_merged, &disk_sz) != 0 || disk_sz != out_bytes) {
        fprintf(stderr, "FAIL [binary_lf_ctrlz]: merged size mismatch disk=%llu out_bytes=%llu\n",
                (unsigned long long)disk_sz, (unsigned long long)out_bytes);
        fail = 1;
        goto cleanup;
    }
    memset(got, 0, (size_t)total_rows * XNF8_ROW_BYTES);
    if (xnf8_open(x_merged, &xf) != XNF8_OK) {
        fprintf(stderr, "FAIL [binary_lf_ctrlz]: open merged\n");
        fail = 1;
        goto cleanup;
    }
    rrc = xnf8_read_rows(&xf, 0u, total_rows, got);
    xnf8_close(&xf);
    if (rrc != XNF8_OK || memcmp(raw, got, (size_t)total_rows * XNF8_ROW_BYTES) != 0) {
        fprintf(stderr, "FAIL [binary_lf_ctrlz]: merged readback mismatch rc=%d\n", rrc);
        fail = 1;
        goto cleanup;
    }

    printf("PASS [binary_lf_ctrlz]: %u rows (0x0A/0x0D0A/0x1A + raw fallback), disk==xb=%llu B, merge=%llu B (memcmp == 0)\n",
           total_rows, (unsigned long long)xb, (unsigned long long)out_bytes);

cleanup:
    remove(bin_full); remove(x_full);
    remove(b0); remove(b1); remove(x0); remove(x1); remove(x_merged);
    free(raw);
    free(got);
    return fail;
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

    /* 6. XNF8_SC_DELTA_SPAN hybrid 1b/2b mode */
    fail |= test_delta_span_mode();

    /* 7. xnf8_decode_ue8m0_f32 bit-exact decode */
    fail |= test_decode_ue8m0();

    /* 8. Xnf8StepPrefetchCache O(1) gen-reset & wraparound */
    fail |= test_step_prefetch_cache();

    /* 9. Multi-thread persistent-pool batch row scatter */
    fail |= test_scatter_rows_mt();

    /* 10. Zero-download TP=2 -> TP=1 shard merge (odd split & aligned split) */
    fail |= test_merge_roundtrip("merge_odd_split_140", 140u, 300u, 64u);
    fail |= test_merge_roundtrip("merge_aligned_split_128", 128u, 300u, 64u);

    /* 11. Windows O_BINARY regression test (dense 0x0A / 0x0D 0x0A / 0x1A) */
    fail |= test_binary_lf_ctrlz_roundtrip();

    if (fail) {
        fprintf(stderr, "XNF8 TESTS FAILED\n");
        return 1;
    }
    printf("ALL XNF8 TESTS PASSED (memcmp == 0)\n");
    return 0;
}
