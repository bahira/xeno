/*
 * tests/test_engram_async.c — Verification suite for core/xeno_engram_async.h
 *
 * SPDX-License-Identifier: MIT
 *
 * Uses explicit -DNDEBUG-safe CHECK macro (NO <assert.h>).
 */

#include "xeno_engram_async.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
  #include <process.h>
  #define EA_GETPID() ((unsigned long)_getpid())
#else
  #include <unistd.h>
  #define EA_GETPID() ((unsigned long)getpid())
#endif

static int g_checks = 0;

#define CHECK(cond, msg) do { \
    g_checks++; \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s (%s)\n", __FILE__, __LINE__, #cond, (msg)); \
        rc_main = 1; \
        goto cleanup; \
    } \
} while (0)

#if !defined(_WIN32)
typedef struct LringThreadCtx {
    XenoAsyncLengthRing *ring;
    uint32_t count;
    int      error;
} LringThreadCtx;

static void *lring_producer_fn(void *arg) {
    LringThreadCtx *ctx = (LringThreadCtx *)arg;
    for (uint32_t i = 0u; i < ctx->count; ++i) {
        XenoAsyncLengthRecord rec;
        rec.record_id = (uint64_t)(i + 1u);
        rec.disk_offset = (uint64_t)i * 64ULL;
        rec.raw_bytes = 128u;
        rec.compressed_bytes = 96u;
        rec.crc32c = i;
        rec.status = 0;
        for (;;) {
            int rc = xeno_async_length_ring_push(ctx->ring, &rec);
            if (rc == XENO_EA_OK) break;
            if (rc != XENO_EA_ERR_FULL) { ctx->error = 1; return NULL; }
            sched_yield();
        }
    }
    return NULL;
}

static void *lring_consumer_fn(void *arg) {
    LringThreadCtx *ctx = (LringThreadCtx *)arg;
    for (uint32_t i = 0u; i < ctx->count; ++i) {
        XenoAsyncLengthRecord rec;
        for (;;) {
            int rc = xeno_async_length_ring_pop(ctx->ring, &rec);
            if (rc == XENO_EA_OK) break;
            if (rc != XENO_EA_ERR_NOT_FOUND) { ctx->error = 1; return NULL; }
            sched_yield();
        }
        if (rec.record_id != (uint64_t)(i + 1u)) {
            ctx->error = 2;
            return NULL;
        }
    }
    return NULL;
}
#endif

static void wr_le64(uint8_t *p, uint64_t v) {
    int i;
    for (i = 0; i < 8; ++i) {
        p[i] = (uint8_t)((v >> (8 * i)) & 0xFFu);
    }
}

static uint64_t g_rng = 0x9E3779B97F4A7C15ULL;

static uint32_t rng_next(void) {
    uint64_t x = g_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_rng = x;
    return (uint32_t)((x * 0x2545F4914F6CDD1DULL) >> 32);
}

static void fill_engram_rows(uint8_t *buf, uint32_t rows) {
    uint32_t r, j, s;
    for (r = 0u; r < rows; ++r) {
        uint8_t *row = buf + (size_t)r * XNF8_ROW_BYTES;
        for (j = 0u; j < XNF8_ROW_VALUES; ++j) {
            uint32_t u = rng_next() % 100u;
            uint8_t exp4 = (u < 45u) ? 7u : (u < 70u) ? 6u : (u < 85u) ? 5u : 4u;
            uint8_t sign = (uint8_t)((rng_next() & 1u) << 7);
            uint8_t mant = (uint8_t)(rng_next() & 7u);
            row[j] = (uint8_t)(sign | (exp4 << 3) | mant);
        }
        for (s = 0u; s < XNF8_ROW_SCALES; ++s) {
            uint32_t u = rng_next() % 100u;
            row[XNF8_ROW_VALUES + s] = (u < 75u) ? 120u : (u < 95u) ? 119u : 121u;
        }
    }
}

static const char *pick_tmp_dir(void) {
    const char *d = getenv("TMPDIR");
    if (d && d[0] != '\0') return d;
    d = getenv("TEMP");
    if (d && d[0] != '\0') return d;
    d = getenv("TMP");
    if (d && d[0] != '\0') return d;
    return ".";
}

int main(void) {
    enum { TOTAL_ROWS = 256u, GROUP_ROWS = 16u, NUM_GROUPS = TOTAL_ROWS / GROUP_ROWS };
    enum { URGENT_RESERVE = 64u, PREF_LIMIT = XENO_EA_MAX_QUEUE - URGENT_RESERVE };
    const size_t group_bytes = (size_t)GROUP_ROWS * XNF8_ROW_BYTES;
    const size_t raw_bytes = (size_t)TOTAL_ROWS * XNF8_ROW_BYTES;
    int rc_main = 0;
    int opened = 0;
    FILE *fp = NULL;
    uint8_t *raw_data = NULL;
    uint8_t *ref_buf = NULL;
    uint8_t *async_buf = NULL;
    uint8_t *extra_buf = NULL;
    XenoEngramWorkItem *big_pref = NULL;
    XenoEngramWorkItem *urg_items = NULL;
    XenoEngramAsyncPool *pool = NULL;
    xnf8_file_t xf;
    char bin_path[512];
    char xnf8_path[512];
    const char *tmpdir = pick_tmp_dir();
    unsigned long pid = EA_GETPID();
    uint64_t out_raw = 0u, out_xnf8 = 0u;
    uint64_t bid = 0u, bid_urg = 0u, bid_pref = 0u, bid_bad = 0u;
    int first_err = 0;
    int compiled_backend = xeno_engram_async_backend_kind();
    XenoEngramAsyncStats stats;
    uint8_t hdr[XNF8_HEADER_BYTES];
    uint32_t g;
    int rc;

    memset(&xf, 0, sizeof(xf));
    xf.fd = -1;

    snprintf(bin_path, sizeof(bin_path), "%s/xeno_ea_test_%lu.bin", tmpdir, pid);
    snprintf(xnf8_path, sizeof(xnf8_path), "%s/xeno_ea_test_%lu.xnf8", tmpdir, pid);

    raw_data = (uint8_t *)malloc(raw_bytes);
    ref_buf = (uint8_t *)malloc(raw_bytes);
    async_buf = (uint8_t *)malloc(raw_bytes);
    extra_buf = (uint8_t *)malloc(group_bytes * 8u);
    big_pref = (XenoEngramWorkItem *)calloc((size_t)(PREF_LIMIT + 1u), sizeof(XenoEngramWorkItem));
    urg_items = (XenoEngramWorkItem *)calloc(8u, sizeof(XenoEngramWorkItem));
    pool = (XenoEngramAsyncPool *)calloc(1u, sizeof(XenoEngramAsyncPool));
    CHECK(raw_data && ref_buf && async_buf && extra_buf && big_pref && urg_items && pool, "alloc");

    fill_engram_rows(raw_data, TOTAL_ROWS);

    /* Build temporary DSV41EN1 shard (4096 B header + 256 rows x 264 B). */
    memset(hdr, 0, sizeof(hdr));
    wr_le64(hdr + 0u,  0x31344E4531565344ULL); /* "DSV41EN1" LE */
    wr_le64(hdr + 8u,  14u);
    wr_le64(hdr + 16u, 0u);
    wr_le64(hdr + 24u, (uint64_t)TOTAL_ROWS);
    wr_le64(hdr + 32u, (uint64_t)TOTAL_ROWS);
    wr_le64(hdr + 40u, (uint64_t)XNF8_ROW_BYTES);

    fp = fopen(bin_path, "wb");
    CHECK(fp != NULL, "fopen bin");
    CHECK(fwrite(hdr, 1u, sizeof(hdr), fp) == sizeof(hdr), "fwrite hdr");
    CHECK(fwrite(raw_data, 1u, raw_bytes, fp) == raw_bytes, "fwrite rows");
    CHECK(fclose(fp) == 0, "fclose bin");
    fp = NULL;

    rc = xnf8_pack_engram_bin(bin_path, xnf8_path, GROUP_ROWS, 2, 1, &out_raw, &out_xnf8);
    CHECK(rc == XNF8_OK, "xnf8_pack_engram_bin");
    CHECK(out_raw == (uint64_t)(XNF8_HEADER_BYTES + raw_bytes), "out_raw match");

    rc = xnf8_open_ex(xnf8_path, XNF8_OPEN_BUFFERED, &xf);
    CHECK(rc == XNF8_OK, "xnf8_open_ex");
    opened = 1;
    CHECK(xf.hdr.num_groups == (uint64_t)NUM_GROUPS, "num_groups");

    /* Reference synchronous reads via xnf8_read_group. */
    for (g = 0u; g < NUM_GROUPS; ++g) {
        rc = xnf8_read_group(&xf, (uint64_t)g, ref_buf + (size_t)g * group_bytes, group_bytes);
        CHECK(rc == XNF8_OK, "ref xnf8_read_group");
        CHECK(memcmp(ref_buf + (size_t)g * group_bytes, raw_data + (size_t)g * group_bytes, group_bytes) == 0,
              "ref matches raw");
    }

    /* Backend query checks. */
#if defined(_WIN32)
    CHECK(compiled_backend == XENO_EA_BACKEND_SYNC_WIN32, "win32 backend kind");
    CHECK(strcmp(xeno_engram_async_backend_name(compiled_backend), "sync_win32") == 0, "win32 backend name");
#elif XENO_EA_IO_URING_ACTIVE
    CHECK(compiled_backend == XENO_EA_BACKEND_LINUX_IO_URING, "io_uring backend kind");
    CHECK(strcmp(xeno_engram_async_backend_name(compiled_backend), "linux_io_uring") == 0, "io_uring backend name");
#else
    CHECK(compiled_backend == XENO_EA_BACKEND_POSIX_PTHREAD, "posix backend kind");
    CHECK(strcmp(xeno_engram_async_backend_name(compiled_backend), "posix_pthread") == 0, "posix backend name");
#endif
    CHECK(strcmp(xeno_engram_async_backend_name(99), "unknown") == 0, "unknown backend name");

    /* Hostile input checks before init. */
    CHECK(xeno_engram_async_init(NULL, 2u, 16u) == XENO_EA_ERR_ARG, "init NULL");
    CHECK(xeno_engram_async_submit_batch(pool, urg_items, 1u, &bid) == XENO_EA_ERR_ARG, "submit uninit");
    CHECK(xeno_engram_async_wait_batch(pool, 1u, 100u, &first_err) == XENO_EA_ERR_ARG, "wait uninit");
    xeno_engram_async_destroy(NULL);
    xeno_engram_async_destroy(pool);

    /* Init multi-lane pool (lanes=2, urgent_reserve=64). */
    rc = xeno_engram_async_init(pool, 2u, URGENT_RESERVE);
    CHECK(rc == XENO_EA_OK, "async init");
    CHECK(pool->lanes == 2u, "lanes == 2");

    /* 1. Bit-exact multi-lane read verification across all groups. */
    {
        XenoEngramWorkItem items[NUM_GROUPS];
        for (g = 0u; g < NUM_GROUPS; ++g) {
            items[g].xf = &xf;
            items[g].group_idx = (uint64_t)g;
            items[g].dst_rows = async_buf + (size_t)g * group_bytes;
            items[g].dst_cap = group_bytes;
            items[g].tag = (uint64_t)(100u + g);
            items[g].priority = (g & 1u) ? XENO_EA_PRIO_URGENT : XENO_EA_PRIO_PREFETCH;
            items[g].status = -999;
        }
        rc = xeno_engram_async_submit_batch(pool, items, NUM_GROUPS, &bid);
        CHECK(rc == XENO_EA_OK && bid != 0u, "submit all groups");
        rc = xeno_engram_async_wait_batch(pool, bid, 5000u, &first_err);
        CHECK(rc == XENO_EA_OK && first_err == XNF8_OK, "wait all groups");
        CHECK(memcmp(async_buf, ref_buf, raw_bytes) == 0, "async bit-exact match");
    }

    /* 2. Priority & urgent_reserve checks:
     *    - Excess prefetch batch (PREF_LIMIT + 1) must be rejected with XENO_EA_ERR_FULL.
     *    - Queued prefetch batch of PREF_LIMIT items leaves reserve for urgent items.
     */
    for (g = 0u; g < PREF_LIMIT + 1u; ++g) {
        big_pref[g].xf = &xf;
        big_pref[g].group_idx = (uint64_t)(g % NUM_GROUPS);
        big_pref[g].dst_rows = extra_buf + (size_t)(g % 8u) * group_bytes;
        big_pref[g].dst_cap = group_bytes;
        big_pref[g].tag = (uint64_t)g;
        big_pref[g].priority = XENO_EA_PRIO_PREFETCH;
        big_pref[g].status = 0;
    }
    rc = xeno_engram_async_submit_batch(pool, big_pref, PREF_LIMIT + 1u, &bid_pref);
    CHECK(rc == XENO_EA_ERR_FULL, "excess prefetch blocked by urgent_reserve");

    rc = xeno_engram_async_submit_batch(pool, big_pref, PREF_LIMIT, &bid_pref);
    CHECK(rc == XENO_EA_OK && bid_pref != 0u, "prefetch at exact PREF_LIMIT accepted");

#if defined(_WIN32)
    /* On deterministic synchronous Windows drain, queue stays intact until wait_batch,
     * so submitting 1 more prefetch MUST fail while urgent batch succeeds and preempts all. */
    rc = xeno_engram_async_submit_batch(pool, big_pref, 1u, &bid);
    CHECK(rc == XENO_EA_ERR_FULL, "extra prefetch blocked while reserve saturated");
#endif

    for (g = 0u; g < 8u; ++g) {
        urg_items[g].xf = &xf;
        urg_items[g].group_idx = (uint64_t)(g % NUM_GROUPS);
        urg_items[g].dst_rows = async_buf + (size_t)g * group_bytes;
        urg_items[g].dst_cap = group_bytes;
        urg_items[g].tag = (uint64_t)(1000u + g);
        urg_items[g].priority = XENO_EA_PRIO_URGENT;
        urg_items[g].status = 0;
    }
    memset(async_buf, 0, group_bytes * 8u);
#if defined(_WIN32)
    CHECK(xeno_engram_async_get_stats(pool, &stats) == XENO_EA_OK, "get_stats before urgent");
    {
        uint64_t pre_preempt = stats.urgent_preemptions;
#endif
    rc = xeno_engram_async_submit_batch(pool, urg_items, 8u, &bid_urg);
    CHECK(rc == XENO_EA_OK && bid_urg != 0u, "urgent batch admitted into reserve");

    rc = xeno_engram_async_wait_batch(pool, bid_urg, 10000u, &first_err);
    CHECK(rc == XENO_EA_OK && first_err == XNF8_OK, "wait urgent batch");
    CHECK(memcmp(async_buf, ref_buf, group_bytes * 8u) == 0, "urgent batch bit-exact");

#if defined(_WIN32)
        CHECK(xeno_engram_async_get_stats(pool, &stats) == XENO_EA_OK, "get_stats after urgent");
        CHECK(stats.urgent_preemptions == pre_preempt + 8u, "all 8 urgent reads preempted queued prefetch");
    }
#endif

    rc = xeno_engram_async_wait_batch(pool, bid_pref, 15000u, &first_err);
    CHECK(rc == XENO_EA_OK && first_err == XNF8_OK, "wait prefetch batch");

    /* 3. Hostile inputs: NULLs, bad batch_id, invalid priority, dst_cap too small. */
    CHECK(xeno_engram_async_submit_batch(pool, NULL, 1u, &bid) == XENO_EA_ERR_ARG, "submit NULL items");
    CHECK(xeno_engram_async_submit_batch(pool, urg_items, 0u, &bid) == XENO_EA_ERR_ARG, "submit count=0");
    CHECK(xeno_engram_async_submit_batch(pool, urg_items, 1u, NULL) == XENO_EA_ERR_ARG, "submit NULL out_id");
    CHECK(xeno_engram_async_wait_batch(NULL, 1u, 100u, &first_err) == XENO_EA_ERR_ARG, "wait NULL pool");
    CHECK(xeno_engram_async_wait_batch(pool, 0u, 100u, &first_err) == XENO_EA_ERR_NOT_FOUND, "wait batch_id=0");
    CHECK(xeno_engram_async_wait_batch(pool, 999999ULL, 100u, &first_err) == XENO_EA_ERR_NOT_FOUND, "wait unknown batch");
    CHECK(xeno_engram_async_get_stats(NULL, &stats) == XENO_EA_ERR_ARG, "stats NULL pool");
    CHECK(xeno_engram_async_get_stats(pool, NULL) == XENO_EA_ERR_ARG, "stats NULL out");

    {
        XenoEngramWorkItem bad_item;
        bad_item.xf = &xf;
        bad_item.group_idx = 0u;
        bad_item.dst_rows = async_buf;
        bad_item.dst_cap = group_bytes;
        bad_item.tag = 0u;
        bad_item.priority = 7; /* invalid priority */
        bad_item.status = 0;
        CHECK(xeno_engram_async_submit_batch(pool, &bad_item, 1u, &bid_bad) == XENO_EA_ERR_ARG, "invalid priority rejected");

        /* dst_cap too small -> clean XNF8_ERR_BOUNDS reported in out_first_err, no crash. */
        bad_item.priority = XENO_EA_PRIO_URGENT;
        bad_item.dst_cap = 16u;
        rc = xeno_engram_async_submit_batch(pool, &bad_item, 1u, &bid_bad);
        CHECK(rc == XENO_EA_OK && bid_bad != 0u, "submit small dst_cap");
        rc = xeno_engram_async_wait_batch(pool, bid_bad, 5000u, &first_err);
        CHECK(rc == XENO_EA_OK && first_err == XNF8_ERR_BOUNDS, "small dst_cap fails cleanly");
    }

    rc = xeno_engram_async_get_stats(pool, &stats);
    CHECK(rc == XENO_EA_OK, "get_stats final");
    CHECK(stats.urgent_batches >= 3u, "urgent_batches >= 3");
    CHECK(stats.pref_batches >= 2u, "pref_batches >= 2");
    CHECK(stats.reads_completed == (uint64_t)(NUM_GROUPS + PREF_LIMIT + 8u), "reads_completed exact");
    CHECK(stats.reads_failed == 1u, "reads_failed == 1");
    CHECK(stats.max_in_flight >= 1u && stats.max_in_flight <= 2u, "max_in_flight bounded by lanes");
#if defined(_WIN32)
    CHECK(stats.backend_kind == (uint32_t)XENO_EA_BACKEND_SYNC_WIN32, "stats win32 backend_kind");
#elif XENO_EA_IO_URING_ACTIVE
    CHECK(stats.backend_kind == (uint32_t)XENO_EA_BACKEND_LINUX_IO_URING ||
          stats.backend_kind == (uint32_t)XENO_EA_BACKEND_POSIX_PTHREAD, "stats linux backend_kind");
#else
    CHECK(stats.backend_kind == (uint32_t)XENO_EA_BACKEND_POSIX_PTHREAD, "stats posix backend_kind");
#endif

    /* 4. Idempotent double-destroy. */
    xeno_engram_async_destroy(pool);
    xeno_engram_async_destroy(pool);

    /* 5. LoomKV off-critical-path async compressed-length completion ring. */
    {
        XenoAsyncLengthRing lring;
        XenoAsyncLengthRecord in_rec, out_rec;
        CHECK(xeno_async_length_ring_init(NULL) == XENO_EA_ERR_ARG, "lring NULL init");
        CHECK(xeno_async_length_ring_init(&lring) == XENO_EA_OK, "lring init");
        CHECK(xeno_async_length_ring_pop(&lring, &out_rec) == XENO_EA_ERR_NOT_FOUND, "lring empty pop");
        for (uint32_t i = 0u; i < XENO_EA_LEN_RING_CAP; ++i) {
            in_rec.record_id = (uint64_t)(100u + i);
            in_rec.disk_offset = (uint64_t)i * 4096ULL;
            in_rec.raw_bytes = 8192u;
            in_rec.compressed_bytes = 5600u + (i & 63u);
            in_rec.crc32c = 0xA0000000u ^ i;
            in_rec.status = 0;
            CHECK(xeno_async_length_ring_push(&lring, &in_rec) == XENO_EA_OK, "lring fill push");
        }
        CHECK(xeno_async_length_ring_push(&lring, &in_rec) == XENO_EA_ERR_FULL, "lring full rejected");
        for (uint32_t i = 0u; i < XENO_EA_LEN_RING_CAP; ++i) {
            CHECK(xeno_async_length_ring_pop(&lring, &out_rec) == XENO_EA_OK, "lring drain pop");
            CHECK(out_rec.record_id == (uint64_t)(100u + i), "lring FIFO order");
            CHECK(out_rec.compressed_bytes == 5600u + (i & 63u), "lring compressed_bytes exact");
        }
        CHECK(lring.total_pushed == (uint64_t)XENO_EA_LEN_RING_CAP, "lring total_pushed");
        CHECK(lring.total_popped == (uint64_t)XENO_EA_LEN_RING_CAP, "lring total_popped");
        CHECK(lring.total_raw_bytes == (uint64_t)XENO_EA_LEN_RING_CAP * 8192ULL, "lring raw sum");
#if !defined(_WIN32)
        {
            LringThreadCtx tctx;
            pthread_t prod, cons;
            tctx.ring = &lring;
            tctx.count = 4096u;
            tctx.error = 0;
            CHECK(pthread_create(&prod, NULL, lring_producer_fn, &tctx) == 0, "lring prod create");
            CHECK(pthread_create(&cons, NULL, lring_consumer_fn, &tctx) == 0, "lring cons create");
            CHECK(pthread_join(prod, NULL) == 0, "lring prod join");
            CHECK(pthread_join(cons, NULL) == 0, "lring cons join");
            CHECK(tctx.error == 0, "lring concurrent FIFO/no-race");
            CHECK(lring.count == 0u, "lring drained");
            CHECK(lring.total_pushed == (uint64_t)XENO_EA_LEN_RING_CAP + 4096ULL, "lring pushed total");
            CHECK(lring.total_popped == (uint64_t)XENO_EA_LEN_RING_CAP + 4096ULL, "lring popped total");
        }
#endif
        xeno_async_length_ring_destroy(&lring);
        xeno_async_length_ring_destroy(&lring);
    }

    printf("PASS test_engram_async: checks=%d backend=%s(%u) io_uring_hdr=%d lanes=2 urgent_batches=%llu pref_batches=%llu completed=%llu failed=%llu preemptions=%llu max_in_flight=%llu\n",
           g_checks,
           xeno_engram_async_backend_name((int)stats.backend_kind),
           (unsigned)stats.backend_kind,
           XENO_EA_IO_URING_AVAILABLE,
           (unsigned long long)stats.urgent_batches,
           (unsigned long long)stats.pref_batches,
           (unsigned long long)stats.reads_completed,
           (unsigned long long)stats.reads_failed,
           (unsigned long long)stats.urgent_preemptions,
           (unsigned long long)stats.max_in_flight);

cleanup:
    if (fp) fclose(fp);
    if (pool) {
        xeno_engram_async_destroy(pool);
        free(pool);
    }
    if (opened) xnf8_close(&xf);
    (void)remove(bin_path);
    (void)remove(xnf8_path);
    free(urg_items);
    free(big_pref);
    free(extra_buf);
    free(async_buf);
    free(ref_buf);
    free(raw_data);
    return rc_main;
}
