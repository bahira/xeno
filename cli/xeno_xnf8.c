/*
 * xeno_xnf8.c — CLI for packing, verifying, and benchmarking XNF8 Engram shards.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "../core/xeno_engram_async.h"
#include "../core/xeno_fp8.h"

#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void usage(const char *prog) {
    fprintf(stderr,
        "Usage:\n"
        "  %s pack   IN.bin OUT.xnf8 [--group-rows N] [--threads T] [--verify]\n"
        "  %s merge  R0.xnf8 R1.xnf8 OUT.xnf8 [--threads N] [--verify]\n"
        "  %s verify IN.bin OUT.xnf8\n"
        "  %s info   FILE.xnf8\n"
        "  %s bench  FILE.xnf8 [--lanes N] [--groups G] [--urgent-pct P] [--verify]\n",
        prog, prog, prog, prog, prog);
}

static int parse_u64_arg(const char *s, uint64_t *out) {
    char *end = NULL;
    unsigned long long val;
    if (!s || s[0] == '\0' || s[0] == '-') return 0;
    errno = 0;
    val = strtoull(s, &end, 10);
    if (errno != 0 || !end || *end != '\0') return 0;
    *out = (uint64_t)val;
    return 1;
}

static size_t group_row_bytes(const xnf8_file_t *xf, uint64_t group_idx) {
    uint64_t nrows = xf->hdr.hi - xf->hdr.lo;
    uint64_t row0 = group_idx * (uint64_t)xf->hdr.group_rows;
    uint32_t rows = (uint32_t)((nrows - row0 < (uint64_t)xf->hdr.group_rows)
                               ? (nrows - row0) : (uint64_t)xf->hdr.group_rows);
    return (size_t)rows * XNF8_ROW_BYTES;
}

static int run_bench(int argc, char **argv) {
    enum { BENCH_ROUND_CAP = 256u, BENCH_URGENT_RESERVE = 64u };
    const char *path = argv[2];
    uint64_t lanes_u64 = 4u;
    uint64_t total_groups = 0u;
    uint64_t urgent_pct = 20u;
    int verify = 0;
    int rc_exit = 0;
    int opened = 0;
    int pool_init = 0;
    xnf8_file_t xf;
    XenoEngramAsyncPool *pool = NULL;
    uint8_t *round_buf = NULL;
    uint8_t *ref_buf = NULL;
    XenoEngramWorkItem *pref_items = NULL;
    XenoEngramWorkItem *urg_items = NULL;
    uint64_t *round_gids = NULL;
    size_t group_bytes;
    uint64_t done = 0u;
    uint64_t urg_acc = 0u;
    uint64_t n_urg_total = 0u;
    uint64_t n_pref_total = 0u;
    uint64_t decoded_bytes = 0u;
    double elapsed_sec = 0.0;
    XenoEngramAsyncStats stats;
    int i;

    memset(&xf, 0, sizeof(xf));
    xf.fd = -1;
    memset(&stats, 0, sizeof(stats));

    for (i = 3; i < argc; ++i) {
        if (strcmp(argv[i], "--lanes") == 0 && i + 1 < argc) {
            if (!parse_u64_arg(argv[++i], &lanes_u64) || lanes_u64 == 0u) {
                fprintf(stderr, "xeno-xnf8 bench: invalid --lanes value\n");
                return 2;
            }
        } else if (strcmp(argv[i], "--groups") == 0 && i + 1 < argc) {
            if (!parse_u64_arg(argv[++i], &total_groups) || total_groups == 0u) {
                fprintf(stderr, "xeno-xnf8 bench: invalid --groups value\n");
                return 2;
            }
        } else if (strcmp(argv[i], "--urgent-pct") == 0 && i + 1 < argc) {
            if (!parse_u64_arg(argv[++i], &urgent_pct) || urgent_pct > 100u) {
                fprintf(stderr, "xeno-xnf8 bench: invalid --urgent-pct value (0..100)\n");
                return 2;
            }
        } else if (strcmp(argv[i], "--verify") == 0) {
            verify = 1;
        } else {
            usage(argv[0]);
            return 2;
        }
    }

    if (lanes_u64 > (uint64_t)XENO_EA_MAX_LANES) {
        lanes_u64 = (uint64_t)XENO_EA_MAX_LANES;
    }

    {
        int rc = xnf8_open(path, &xf);
        if (rc != XNF8_OK) {
            fprintf(stderr, "xeno-xnf8 bench: failed to open %s (rc=%d)\n", path, rc);
            return 1;
        }
        opened = 1;
    }

    if (xf.hdr.num_groups == 0u || xf.hdr.group_rows == 0u) {
        fprintf(stderr, "xeno-xnf8 bench: empty shard %s\n", path);
        rc_exit = 1;
        goto cleanup;
    }

    if (total_groups == 0u) {
        total_groups = (xf.hdr.num_groups < 1024u) ? xf.hdr.num_groups : 1024u;
    }

    group_bytes = (size_t)xf.hdr.group_rows * XNF8_ROW_BYTES;
    round_buf = (uint8_t *)malloc((size_t)BENCH_ROUND_CAP * group_bytes);
    if (verify) {
        ref_buf = (uint8_t *)malloc(group_bytes);
    }
    pref_items = (XenoEngramWorkItem *)calloc((size_t)BENCH_ROUND_CAP, sizeof(XenoEngramWorkItem));
    urg_items = (XenoEngramWorkItem *)calloc((size_t)BENCH_ROUND_CAP, sizeof(XenoEngramWorkItem));
    round_gids = (uint64_t *)calloc((size_t)BENCH_ROUND_CAP, sizeof(uint64_t));
    pool = (XenoEngramAsyncPool *)calloc(1u, sizeof(XenoEngramAsyncPool));
    if (!round_buf || (verify && !ref_buf) || !pref_items || !urg_items || !round_gids || !pool) {
        fprintf(stderr, "xeno-xnf8 bench: out of memory\n");
        rc_exit = 1;
        goto cleanup;
    }

    {
        int rc = xeno_engram_async_init(pool, (uint32_t)lanes_u64, BENCH_URGENT_RESERVE);
        if (rc != XENO_EA_OK) {
            fprintf(stderr, "xeno-xnf8 bench: async init failed (rc=%d)\n", rc);
            rc_exit = 1;
            goto cleanup;
        }
        pool_init = 1;
    }

    while (done < total_groups) {
        uint64_t rem = total_groups - done;
        uint32_t round_n = (rem < (uint64_t)BENCH_ROUND_CAP) ? (uint32_t)rem : (uint32_t)BENCH_ROUND_CAP;
        uint32_t n_pref = 0u;
        uint32_t n_urg = 0u;
        uint64_t bid_pref = 0u;
        uint64_t bid_urg = 0u;
        uint32_t k;
        double t0, t1;

        for (k = 0u; k < round_n; ++k) {
            uint64_t idx = done + (uint64_t)k;
            uint64_t gid = idx % xf.hdr.num_groups;
            uint8_t *dst = round_buf + (size_t)k * group_bytes;
            int is_urg = 0;
            urg_acc += urgent_pct;
            if (urg_acc >= 100u) {
                urg_acc -= 100u;
                is_urg = 1;
            }
            XenoEngramWorkItem wi;

            round_gids[k] = gid;
            wi.xf = &xf;
            wi.group_idx = gid;
            wi.dst_rows = dst;
            wi.dst_cap = group_bytes;
            wi.tag = idx;
            wi.priority = is_urg ? XENO_EA_PRIO_URGENT : XENO_EA_PRIO_PREFETCH;
            wi.status = 0;

            if (is_urg) {
                urg_items[n_urg++] = wi;
            } else {
                pref_items[n_pref++] = wi;
            }
            decoded_bytes += (uint64_t)group_row_bytes(&xf, gid);
        }

        /* Timed section excludes optional synchronous --verify comparison. */
        t0 = now_sec();
        if (n_pref > 0u) {
            int rc = xeno_engram_async_submit_batch(pool, pref_items, n_pref, &bid_pref);
            if (rc != XENO_EA_OK) {
                fprintf(stderr, "xeno-xnf8 bench: submit prefetch failed (rc=%d)\n", rc);
                rc_exit = 1;
                goto cleanup;
            }
            n_pref_total += (uint64_t)n_pref;
        }
        if (n_urg > 0u) {
            int rc = xeno_engram_async_submit_batch(pool, urg_items, n_urg, &bid_urg);
            if (rc != XENO_EA_OK) {
                fprintf(stderr, "xeno-xnf8 bench: submit urgent failed (rc=%d)\n", rc);
                rc_exit = 1;
                goto cleanup;
            }
            n_urg_total += (uint64_t)n_urg;
        }
        if (n_urg > 0u) {
            int first_err = XNF8_OK;
            int rc = xeno_engram_async_wait_batch(pool, bid_urg, 60000u, &first_err);
            if (rc != XENO_EA_OK || first_err != XNF8_OK) {
                fprintf(stderr, "xeno-xnf8 bench: wait urgent failed (rc=%d first_err=%d)\n",
                        rc, first_err);
                rc_exit = 1;
                goto cleanup;
            }
        }
        if (n_pref > 0u) {
            int first_err = XNF8_OK;
            int rc = xeno_engram_async_wait_batch(pool, bid_pref, 60000u, &first_err);
            if (rc != XENO_EA_OK || first_err != XNF8_OK) {
                fprintf(stderr, "xeno-xnf8 bench: wait prefetch failed (rc=%d first_err=%d)\n",
                        rc, first_err);
                rc_exit = 1;
                goto cleanup;
            }
        }
        t1 = now_sec();
        elapsed_sec += (t1 - t0);

        if (verify) {
            for (k = 0u; k < round_n; ++k) {
                uint64_t gid = round_gids[k];
                size_t need = group_row_bytes(&xf, gid);
                const uint8_t *got = round_buf + (size_t)k * group_bytes;
                int rc = xnf8_read_group(&xf, gid, ref_buf, group_bytes);
                if (rc != XNF8_OK) {
                    fprintf(stderr, "xeno-xnf8 bench: verify ref read failed gid=%llu rc=%d\n",
                            (unsigned long long)gid, rc);
                    rc_exit = 1;
                    goto cleanup;
                }
                if (memcmp(got, ref_buf, need) != 0) {
                    fprintf(stderr, "xeno-xnf8 bench: VERIFY MISMATCH at group=%llu (idx=%llu)\n",
                            (unsigned long long)gid, (unsigned long long)(done + k));
                    rc_exit = 1;
                    goto cleanup;
                }
            }
        }

        done += (uint64_t)round_n;
    }

    if (xeno_engram_async_get_stats(pool, &stats) != XENO_EA_OK) {
        fprintf(stderr, "xeno-xnf8 bench: get_stats failed\n");
        rc_exit = 1;
        goto cleanup;
    }
    if (stats.reads_failed != 0u || stats.reads_completed != total_groups) {
        fprintf(stderr, "xeno-xnf8 bench: unexpected stats completed=%llu failed=%llu expected=%llu\n",
                (unsigned long long)stats.reads_completed,
                (unsigned long long)stats.reads_failed,
                (unsigned long long)total_groups);
        rc_exit = 1;
        goto cleanup;
    }

    {
        double elapsed_ms = elapsed_sec * 1e3;
        double mbs = (elapsed_sec > 0.0) ? ((double)decoded_bytes / 1e6 / elapsed_sec) : 0.0;
        printf("BENCH OK: %s | backend=%s | lanes=%u | groups=%llu (urgent=%llu prefetch=%llu) "
               "| preemptions=%llu | max_in_flight=%llu | bytes=%llu | %.3f ms | %.2f MB/s | verify=%s\n",
               path,
               xeno_engram_async_backend_name((int)stats.backend_kind),
               (unsigned)pool->lanes,
               (unsigned long long)total_groups,
               (unsigned long long)n_urg_total,
               (unsigned long long)n_pref_total,
               (unsigned long long)stats.urgent_preemptions,
               (unsigned long long)stats.max_in_flight,
               (unsigned long long)decoded_bytes,
               elapsed_ms,
               mbs,
               verify ? "bit-exact" : "off");
    }

cleanup:
    if (pool) {
        if (pool_init) xeno_engram_async_destroy(pool);
        free(pool);
    }
    free(round_gids);
    free(urg_items);
    free(pref_items);
    free(ref_buf);
    free(round_buf);
    if (opened) xnf8_close(&xf);
    return rc_exit;
}

int main(int argc, char **argv) {
    if (argc < 3) { usage(argv[0]); return 2; }

    if (strcmp(argv[1], "pack") == 0 && argc >= 4) {
        const char *in_p = argv[2];
        const char *out_p = argv[3];
        uint32_t group_rows = XNF8_DEFAULT_GROUP;
        int threads = 0;
        int verify = 0;
        for (int i = 4; i < argc; ++i) {
            if (strcmp(argv[i], "--group-rows") == 0 && i + 1 < argc) {
                group_rows = (uint32_t)strtoul(argv[++i], NULL, 10);
            } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
                threads = (int)strtol(argv[++i], NULL, 10);
            } else if (strcmp(argv[i], "--verify") == 0) {
                verify = 1;
            } else {
                usage(argv[0]);
                return 2;
            }
        }
        uint64_t raw_b = 0, out_b = 0;
        double t0 = now_sec();
        int rc = xnf8_pack_engram_bin(in_p, out_p, group_rows, threads, verify, &raw_b, &out_b);
        double dt = now_sec() - t0;
        if (rc != XNF8_OK) {
            fprintf(stderr, "xeno-xnf8 pack failed: rc=%d\n", rc);
            return 1;
        }
        double pct = raw_b ? (100.0 * (double)out_b / (double)raw_b) : 0.0;
        double gbs = (dt > 0.0) ? ((double)raw_b / 1e9 / dt) : 0.0;
        printf("PACK OK: %s -> %s | raw=%llu B | xnf8=%llu B (%.2f%%, saved %.2f GB) | %.2fs (%.2f GB/s) | verify=%s\n",
               in_p, out_p,
               (unsigned long long)raw_b, (unsigned long long)out_b,
               pct, (double)(raw_b > out_b ? raw_b - out_b : 0) / 1e9,
               dt, gbs, verify ? "bit-exact" : "off");
        return 0;
    }

    if (strcmp(argv[1], "merge") == 0 && argc >= 5) {
        const char *r0_p = argv[2];
        const char *r1_p = argv[3];
        const char *out_p = argv[4];
        int threads = 0;
        int verify = 0;
        for (int i = 5; i < argc; ++i) {
            if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
                threads = (int)strtol(argv[++i], NULL, 10);
            } else if (strcmp(argv[i], "--verify") == 0) {
                verify = 1;
            } else {
                usage(argv[0]);
                return 2;
            }
        }
        uint64_t total_rows = 0, out_b = 0;
        double t0 = now_sec();
        int rc = xnf8_merge_shards(r0_p, r1_p, out_p, threads, verify, &total_rows, &out_b);
        double dt = now_sec() - t0;
        if (rc != XNF8_OK) {
            fprintf(stderr, "xeno-xnf8 merge failed: rc=%d\n", rc);
            return 1;
        }
        double raw_b = (double)XNF8_HEADER_BYTES + (double)total_rows * (double)XNF8_ROW_BYTES;
        double gbs = (dt > 0.0) ? ((double)out_b / 1e9 / dt) : 0.0;
        printf("MERGE OK: %s + %s -> %s | rows=%llu | xnf8=%llu B (%.2f%%) | %.2fs (%.2f GB/s out) | verify=%s\n",
               r0_p, r1_p, out_p,
               (unsigned long long)total_rows,
               (unsigned long long)out_b,
               raw_b > 0.0 ? (100.0 * (double)out_b / raw_b) : 0.0,
               dt, gbs, verify ? "spot-check OK" : "off");
        return 0;
    }

    if (strcmp(argv[1], "verify") == 0 && argc == 4) {
        uint64_t checked = 0, bad = 0;
        double t0 = now_sec();
        int rc = xnf8_verify_engram_pair(argv[2], argv[3], &checked, &bad);
        double dt = now_sec() - t0;
        if (rc != XNF8_OK || bad != 0) {
            fprintf(stderr, "VERIFY FAIL: rc=%d checked=%llu bad=%llu\n",
                    rc, (unsigned long long)checked, (unsigned long long)bad);
            return 1;
        }
        printf("VERIFY OK: %llu rows bit-exact (memcmp==0) in %.2fs\n",
               (unsigned long long)checked, dt);
        return 0;
    }

    if (strcmp(argv[1], "info") == 0 && argc == 3) {
        xnf8_file_t xf;
        int rc = xnf8_open(argv[2], &xf);
        if (rc != XNF8_OK) {
            fprintf(stderr, "xeno-xnf8 info failed: rc=%d\n", rc);
            return 1;
        }
        uint64_t raw_b = XNF8_HEADER_BYTES + xf.hdr.raw_payload_bytes;
        printf("XNF8 layer=%llu lo=%llu hi=%llu total=%llu group_rows=%u num_groups=%llu "
               "raw=%llu xnf8=%llu (%.2f%%) sector_align=%llu\n",
               (unsigned long long)xf.hdr.layer,
               (unsigned long long)xf.hdr.lo,
               (unsigned long long)xf.hdr.hi,
               (unsigned long long)xf.hdr.total_rows,
               xf.hdr.group_rows,
               (unsigned long long)xf.hdr.num_groups,
               (unsigned long long)raw_b,
               (unsigned long long)xf.file_size,
               raw_b ? (100.0 * (double)xf.file_size / (double)raw_b) : 0.0,
               (unsigned long long)xf.hdr.sector_align);
        xnf8_close(&xf);
        return 0;
    }

    if (strcmp(argv[1], "bench") == 0 && argc >= 3) {
        return run_bench(argc, argv);
    }

    usage(argv[0]);
    return 2;
}
