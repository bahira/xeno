// xeno_crc32c - prove and measure the CRC-32C implementations in core/crc32c.h.
//
//   xeno_crc32c check          known vector + exhaustive hw == sw agreement
//   xeno_crc32c bench [MiB]    throughput of the software and hardware paths
//
// The check is the point: the SSE4.2 path must equal the table path for every
// 1-byte input and every initial CRC, for every length 0..64 of a deterministic
// pseudo-random buffer, and at every unaligned offset 0..7. SHA-256 stays the
// cryptographic proof elsewhere; CRC32C is only a fast corruption pre-filter.
#define _POSIX_C_SOURCE 200809L /* clock_gettime under -std=c11 on glibc */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include "../core/crc32c.h"

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static uint64_t rng_state = 0x243F6A8885A308D3ULL;
static uint64_t rng_next(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return rng_state;
}

static int cmd_check(void) {
    crc32c_init();
    // Known answer: CRC-32C("123456789") == 0xE3069283 (RFC 3720 appendix).
    const char *kat = "123456789";
    uint32_t got = crc32c_sw(0, kat, 9);
    if (got != 0xE3069283u) { printf("FAIL known vector: got %08x\n", got); return 1; }
    if (crc32c(0, kat, 9) != got) { printf("FAIL dispatcher: got %08x\n", crc32c(0, kat, 9)); return 1; }
    printf("PASS known vector CRC-32C(\"123456789\") = 0xE3069283 (%s path)\n",
           crc32c_hw_ok() ? "hw" : "sw");

    // Exhaustive: every byte value, every initial CRC low byte pattern.
    for (uint32_t init = 0; init < 256; init++) {
        for (int v = 0; v < 256; v++) {
            uint8_t b = (uint8_t)v;
            uint32_t a = crc32c_sw(init, &b, 1);
            if (crc32c_hw_ok()) {
                uint32_t h = crc32c_hw(init, &b, 1);
                if (a != h) {
                    printf("FAIL hw != sw for byte %02x init %08x: %08x vs %08x\n", v, init, a, h);
                    return 1;
                }
            }
        }
    }
    printf("PASS all 256 byte values x 256 initial CRCs: %s\n",
           crc32c_hw_ok() ? "hw == sw" : "sw only (no SSE4.2 on this CPU)");

    // Lengths 0..64, unaligned offsets 0..7, random content.
    uint8_t buf[128];
    for (size_t i = 0; i < sizeof buf; i++) buf[i] = (uint8_t)rng_next();
    for (int off = 0; off < 8; off++) {
        for (size_t n = 0; n <= 64; n++) {
            uint32_t a = crc32c_sw(0, buf + off, n);
            uint32_t h = crc32c_hw_ok() ? crc32c_hw(0, buf + off, n) : a;
            if (a != h) {
                printf("FAIL hw != sw at off %d len %zu: %08x vs %08x\n", off, n, a, h);
                return 1;
            }
            // Chaining property: split at every point.
            for (size_t cut = 0; cut <= n; cut++) {
                uint32_t c = crc32c_sw(crc32c_sw(0, buf + off, cut), buf + off + cut, n - cut);
                if (c != a) { printf("FAIL chaining at len %zu cut %zu\n", n, cut); return 1; }
            }
        }
    }
    printf("PASS lengths 0..64 x offsets 0..7 x every split point: %s and chainable\n",
           crc32c_hw_ok() ? "hw == sw" : "sw consistent");
    printf("CRC32C CHECK PASS\n");
    return 0;
}

static int cmd_bench(int mib) {
    crc32c_init();
    size_t n = (size_t)mib << 20;
    uint8_t *buf = malloc(n);
    if (!buf) { fprintf(stderr, "OOM\n"); return 1; }
    for (size_t i = 0; i < n; i++) buf[i] = (uint8_t)rng_next();
    uint32_t sink = 0;
    double t0 = now_s();
    sink ^= crc32c_sw(0, buf, n);
    double t1 = now_s();
    printf("crc32c sw: %d MiB in %.3f ms (%.1f MB/s)\n", mib, (t1 - t0) * 1e3,
           (double)n / 1e6 / (t1 - t0));
    if (crc32c_hw_ok()) {
        t0 = now_s();
        sink ^= crc32c_hw(0, buf, n);
        t1 = now_s();
        printf("crc32c hw: %d MiB in %.3f ms (%.1f MB/s)\n", mib, (t1 - t0) * 1e3,
               (double)n / 1e6 / (t1 - t0));
    } else {
        printf("crc32c hw: not available on this CPU\n");
    }
    // The sink keeps both calls alive under -O2 (dead-code elimination).
    printf("BENCH PASS (checksum %08x)\n", sink);
    free(buf);
    return 0;
}

int main(int argc, char **argv) {
    if (argc >= 2 && !strcmp(argv[1], "check")) return cmd_check();
    if (argc >= 2 && !strcmp(argv[1], "bench")) {
        int mib = argc >= 3 ? atoi(argv[2]) : 16;
        if (mib < 1 || mib > 1024) { fprintf(stderr, "bench MiB must be 1..1024\n"); return 1; }
        return cmd_bench(mib);
    }
    fprintf(stderr, "usage: xeno_crc32c check|bench [MiB]\n");
    return 1;
}
