// xeno_det_driver - byte-exact conformance driver for XN27 auto-router.
//
// Generates six fixed synthetic inputs (one per codec mode 0..5), compresses
// each with xeno_compress_auto, prints mode / sizes / SHA-256 of the
// compressed bytes and verifies a bit-exact roundtrip.  Compiled at several
// optimization levels and compilers to gate output determinism.
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "../core/xeno_core.h"
#include "sha256mini.h"

static uint64_t rng_state = 0x9E3779B97F4A7C15ULL;
static uint64_t next_u64(void) {
    uint64_t x = rng_state;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    rng_state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static const char *dump_dir = NULL;
static int run_case(const char *name, const uint8_t *in, size_t n) {
    uint8_t *comp = malloc(n * 2 + 4096);
    uint8_t *dec = malloc(n + 1);
    if (!comp || !dec) { fprintf(stderr, "oom\n"); return 1; }
    uint8_t mode = 0;
    size_t clen = xeno_compress_auto(in, n, comp, &mode);
    size_t dlen = xeno_decompress_auto(comp, clen, dec);
    int ok = (dlen == n) && (n == 0 || memcmp(in, dec, n) == 0);
    if (dump_dir) {
        // Real (input, XN27) pairs for third-party conformance (docs/XN27-SPEC.md).
        char p[512];
        snprintf(p, sizeof p, "%s/%s.in", dump_dir, name);
        FILE *f = fopen(p, "wb");
        if (!f || (n && fwrite(in, 1, n, f) != n) || fclose(f) != 0) return 1;
        snprintf(p, sizeof p, "%s/%s.xn27", dump_dir, name);
        f = fopen(p, "wb");
        if (!f || (clen && fwrite(comp, 1, clen, f) != clen) || fclose(f) != 0) return 1;
    }
    uint8_t h[32];
    sha256_ctx c;
    sha256_init(&c);
    sha256_update(&c, comp, clen);
    sha256_final(&c, h);
    char hex[65];
    sha256_hex(h, hex);
    printf("CASE %s mode=%u in=%zu out=%zu sha=%s roundtrip=%s\n",
           name, (unsigned)mode, n, clen, hex, ok ? "OK" : "FAIL");
    free(comp); free(dec);
    return ok ? 0 : 1;
}

// Seeded fuzz input: one of six shapes, fully deterministic from the seed.
// Used to compare gcc and clang builds on the same inputs (differential fuzz).
static int fuzz_one(uint64_t seed) {
    rng_state = 0x9E3779B97F4A7C15ULL ^ (seed * 0xD1B54A32D192ED03ULL);
    uint64_t kind = next_u64() % 6;
    size_t n = 1024 + (size_t)(next_u64() % 16384);
    if (kind == 3 || kind == 4) n &= ~(size_t)3;
    if (kind == 5) { n -= n % 3; if (!n) n = 3 * 1024; }
    uint8_t *b = malloc(n ? n : 1);
    if (!b) { fprintf(stderr, "oom\n"); return 1; }
    memset(b, 0, n);   // the image shape does not fill every byte: never read uninitialised
    switch (kind) {
    case 0:
        for (size_t i = 0; i < n; i++) b[i] = (uint8_t)(next_u64() >> 32);
        break;
    case 1:
        for (size_t i = 0; i < n; i++) b[i] = (uint8_t)((i * 7 + (next_u64() & 3)) & 7);
        break;
    case 2: {
        const char *line = "xeno self-verifying archive: every page sealed, deterministic, fast.\n";
        size_t ln = strlen(line);
        for (size_t i = 0; i < n; i++) b[i] = (uint8_t)line[i % ln];
        for (int e = 0; e < 8; e++) b[next_u64() % n] = (uint8_t)next_u64();
        break;
    }
    case 3:
        for (size_t i = 0; i < n / 4; i++) {
            int32_t v = (int32_t)(i * (next_u64() % 97) + next_u64() % 13);
            memcpy(b + 4 * i, &v, 4);
        }
        break;
    case 4:
        for (size_t i = 0; i < n / 4; i++) {
            float f = (float)((int64_t)i - 1000) * 0.25f + (float)(next_u64() % 5) * 0.125f;
            memcpy(b + 4 * i, &f, 4);
        }
        break;
    default: {
        uint32_t W = 32 + (uint32_t)(next_u64() % 4) * 32, H = (uint32_t)(n / 3 / W);
        if (!H) H = 1;
        for (uint32_t y = 0; y < H; y++)
            for (uint32_t x = 0; x < W; x++) {
                size_t o = 3 * ((size_t)y * W + x);
                if (o + 2 >= n) break;
                b[o] = (uint8_t)(x * 3 + (next_u64() & 1));
                b[o + 1] = (uint8_t)(y * 5);
                b[o + 2] = (uint8_t)((x + y) * 2);
            }
        break;
    }
    }
    char name[64];
    snprintf(name, sizeof name, "fuzz_%llu_%llu", (unsigned long long)seed, (unsigned long long)kind);
    int rc = run_case(name, b, n);
    free(b);
    return rc;
}

int main(int argc, char **argv) {
    if (argc == 3 && !strcmp(argv[1], "--dump")) { dump_dir = argv[2]; argc = 1; }
    if (argc == 3 && !strcmp(argv[1], "--fuzz")) {
        long cnt = strtol(argv[2], NULL, 10);
        if (cnt < 1 || cnt > 100000) { fprintf(stderr, "bad fuzz count\n"); return 2; }
        int fail = 0;
        for (long s = 0; s < cnt; s++) fail |= fuzz_one((uint64_t)s);
        printf("DET DRIVER %s\n", fail ? "FAIL" : "OK");
        return fail;
    }
    if (argc != 1) { fprintf(stderr, "usage: xeno_det_driver [--fuzz <count> | --dump <dir>]\n"); return 2; }
    int fail = 0;
    // mode 0: high-entropy bytes.
    {
        size_t n = 8192; uint8_t *b = malloc(n);
        for (size_t i = 0; i < n; i++) b[i] = (uint8_t)(next_u64() >> 32);
        fail |= run_case("raw_random", b, n); free(b);
    }
    // mode 1: small alphabet (K <= 16).
    {
        size_t n = 4096; uint8_t *b = malloc(n);
        for (size_t i = 0; i < n; i++) b[i] = (uint8_t)((i * 7 + (next_u64() & 3)) & 7);
        fail |= run_case("small_alphabet", b, n); free(b);
    }
    // mode 4: ASCII text.
    {
        const char *line = "xeno self-verifying model archive keeps every page sealed, deterministic and fast.\n";
        size_t ln = strlen(line), n = 64 * ln; uint8_t *b = malloc(n);
        for (size_t i = 0; i < n; i++) b[i] = (uint8_t)line[i % ln];
        fail |= run_case("ascii_text", b, n); free(b);
    }
    // mode 3: RGB gradient image (W=32, H=32, green row diff 7 < 25).
    {
        uint32_t W = 32, H = 32; size_t n = (size_t)W * H * 3; uint8_t *b = malloc(n);
        for (uint32_t y = 0; y < H; y++)
            for (uint32_t x = 0; x < W; x++) {
                size_t o = 3 * ((size_t)y * W + x);
                b[o] = (uint8_t)(x * 5); b[o + 1] = (uint8_t)(y * 7);
                b[o + 2] = (uint8_t)((x + y) * 3);
            }
        fail |= run_case("rgb_gradient", b, n); free(b);
    }
    // mode 5: bf16-like float ramp (finite, smooth, nonzero integer delta).
    {
        size_t n4 = 4096; float *f = malloc(n4 * sizeof(float));
        for (size_t i = 0; i < n4; i++) f[i] = 1.0f + 0.25f * (float)i;
        fail |= run_case("float_ramp", (const uint8_t *)f, n4 * 4); free(f);
    }
    // mode 2: int32 ramp (float reinterpretation fails the m5 gate).
    {
        size_t n4 = 4096; int32_t *v = malloc(n4 * sizeof(int32_t));
        for (size_t i = 0; i < n4; i++) v[i] = (int32_t)(i * 1000);
        fail |= run_case("int32_ramp", (const uint8_t *)v, n4 * 4); free(v);
    }
    printf("DET DRIVER %s\n", fail ? "FAIL" : "OK");
    return fail;
}
