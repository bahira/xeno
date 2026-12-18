// xeno_shuffle - reversible fixed-stride byte shuffle in front of XN27 (XFS1).
//
// Fixed-width numeric arrays (FP16/BF16/FP32/int32 weights, sensor frames,
// tables) interleave bytes of unrelated magnitudes, which hides their low
// entropy from the byte-oriented XN27 coder.  Transposing the bytes of each
// element (lane 0 = low bytes, lane 1 = next, ...) groups similar bytes
// together and compresses far better.  pack picks the stride with the smallest
// XN27 output (ties keep the smaller stride); unpack restores the exact bytes
// and checks the SHA-256 of the original before writing anything.
//
//   xeno_shuffle pack   <in> <out> [stride]   (stride 1|2|4|8, default auto)
//   xeno_shuffle unpack <in> <out>
//
// Header (LE, 52 bytes): "XFS1" | u32 version=1 | u32 stride | u64 orig_len |
//   u8 sha_raw[32]; then the XN27 stream of the shuffled bytes.  Limits:
//   orig_len <= 1 GiB (RAM-bound prototype, like xeno_ec).
#define _POSIX_C_SOURCE 200809L /* clock_gettime under -std=c11 on glibc */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include "xeno_core.h"
#include "../tests/sha256mini.h"

#define XFS_HDR 52
#define XFS_MAX (1ULL << 30)
static const uint32_t XFS_STRIDES[4] = {1, 2, 4, 8};

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static void die(const char *msg, const char *arg) {
    if (arg) fprintf(stderr, "xeno_shuffle: %s: %s\n", msg, arg);
    else fprintf(stderr, "xeno_shuffle: %s\n", msg);
    exit(1);
}
static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) die("out of memory", NULL);
    return p;
}
static void put_u32(uint8_t *p, uint32_t v) {
    for (int i = 0; i < 4; i++) p[i] = (uint8_t)(v >> (8 * i));
}
static void put_u64(uint8_t *p, uint64_t v) {
    for (int i = 0; i < 8; i++) p[i] = (uint8_t)(v >> (8 * i));
}
static uint32_t get_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}
static uint64_t get_u64(const uint8_t *p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; i++) v |= (uint64_t)p[i] << (8 * i);
    return v;
}
static uint8_t *read_file(const char *path, size_t *n_out, uint64_t cap) {
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open input", path);
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); die("seek failed", path); }
    long fl = ftell(f);
    if (fl < 0 || (uint64_t)fl > cap) { fclose(f); die("input too large", path); }
    rewind(f);
    size_t n = (size_t)fl;
    uint8_t *buf = xmalloc(n);
    if (n && fread(buf, 1, n, f) != n) { fclose(f); free(buf); die("short read", path); }
    fclose(f);
    *n_out = n;
    return buf;
}
static void write_atomic(const char *path, const uint8_t *data, size_t n) {
    size_t l = strlen(path);
    if (l > 4000) die("path too long", path);
    char *tmp = xmalloc(l + 5);
    memcpy(tmp, path, l);
    memcpy(tmp + l, ".tmp", 5);
    remove(tmp);
    FILE *f = fopen(tmp, "wb");
    if (!f) { free(tmp); die("cannot create output", path); }
    if (n && fwrite(data, 1, n, f) != n) {
        fclose(f); remove(tmp); free(tmp); die("write failed", path);
    }
    if (fclose(f) != 0) { remove(tmp); free(tmp); die("close failed", path); }
    remove(path); /* Windows rename does not replace an existing file */
    if (rename(tmp, path) != 0) { remove(tmp); free(tmp); die("rename failed", path); }
    free(tmp);
}
// Shuffle in place into out: lane l gathers bytes l, l+stride, l+2*stride, ...
static void shuffle_bytes(const uint8_t *in, size_t n, uint32_t stride, uint8_t *out) {
    size_t pos = 0;
    for (uint32_t l = 0; l < stride; l++)
        for (size_t i = l; i < n; i += stride) out[pos++] = in[i];
}
static void unshuffle_bytes(const uint8_t *in, size_t n, uint32_t stride, uint8_t *out) {
    size_t pos = 0;
    for (uint32_t l = 0; l < stride; l++)
        for (size_t i = l; i < n; i += stride) out[i] = in[pos++];
}
// Validate the embedded XN27 header and return its declared output size.
static uint64_t xn_declared(const uint8_t *p, size_t n, uint8_t *mode_out) {
    if (n < 9 || memcmp(p, "XN27", 4) != 0) die("embedded XN27 magic missing", NULL);
    uint8_t mb = p[4] & 0x7F;
    int ext = p[4] & 0x80;
    if (mb > 5) die("embedded XN27 mode unsupported", NULL);
    uint64_t on;
    if (ext) {
        if (n < 13) die("embedded XN27 header truncated", NULL);
        on = get_u64(p + 5);
    } else {
        on = get_u32(p + 5);
    }
    if (mb == 0 && on > n - (ext ? 13u : 9u))
        die("embedded XN27 raw payload shorter than declared", NULL);
    if (mode_out) *mode_out = mb;
    return on;
}

static int cmd_pack(int argc, char **argv) {
    if (argc != 4 && argc != 5) die("usage: xeno_shuffle pack <in> <out> [stride]", NULL);
    const char *inp = argv[2], *outp = argv[3];
    int forced = 0;
    uint32_t fstride = 0;
    if (argc == 5) {
        char *end = NULL;
        unsigned long v = strtoul(argv[4], &end, 10);
        if (!argv[4][0] || argv[4][0] == '-' || !end || *end) die("invalid stride", argv[4]);
        for (int i = 0; i < 4; i++) if (XFS_STRIDES[i] == v) { forced = 1; fstride = (uint32_t)v; }
        if (!forced) die("stride must be 1, 2, 4 or 8", argv[4]);
    }
    size_t n = 0;
    uint8_t *raw = read_file(inp, &n, XFS_MAX);
    if ((uint64_t)n > XFS_MAX) die("input exceeds 1 GiB limit", inp);
    uint8_t sha_raw[32];
    sha256_ctx sc;
    sha256_init(&sc);
    if (n) sha256_update(&sc, raw, n);
    sha256_final(&sc, sha_raw);
    uint8_t *shuf = xmalloc(n), *cand = xmalloc(n + 64), *best = xmalloc(n + 64);
    size_t best_sz = (size_t)-1;
    uint32_t best_stride = 1;
    uint8_t best_mode = 0;
    double t0 = now_s();
    for (int i = 0; i < 4; i++) {
        uint32_t stride = XFS_STRIDES[i];
        if (forced && stride != fstride) continue;
        shuffle_bytes(raw, n, stride, shuf);
        uint8_t mode = 0;
        size_t s = xeno_compress_auto(shuf, n, cand, &mode);
        if (s < best_sz) {
            best_sz = s;
            best_stride = stride;
            best_mode = mode;
            memcpy(best, cand, s);
        }
        if (forced) break;
    }
    if (best_sz == (size_t)-1) die("no candidate produced", NULL);
    uint8_t *out = xmalloc(XFS_HDR + best_sz);
    memset(out, 0, XFS_HDR);
    memcpy(out, "XFS1", 4);
    put_u32(out + 4, 1);
    put_u32(out + 8, best_stride);
    put_u64(out + 12, (uint64_t)n);
    memcpy(out + 20, sha_raw, 32);
    memcpy(out + XFS_HDR, best, best_sz);
    write_atomic(outp, out, XFS_HDR + best_sz);
    double t1 = now_s();
    char hex[65];
    sha256_hex(sha_raw, hex);
    printf("packed %llu -> %llu bytes (%.2f%%) stride=%u xn27_mode=%u | sha256 %s | %.3f ms\n",
           (unsigned long long)n, (unsigned long long)(XFS_HDR + best_sz),
           n ? 100.0 * (double)(XFS_HDR + best_sz) / (double)n : 100.0,
           best_stride, best_mode, hex, (t1 - t0) * 1e3);
    printf("PACK PASS\n");
    free(raw); free(shuf); free(cand); free(best); free(out);
    return 0;
}

static int cmd_unpack(int argc, char **argv) {
    if (argc != 4) die("usage: xeno_shuffle unpack <in> <out>", NULL);
    size_t cn = 0;
    uint8_t *cbuf = read_file(argv[2], &cn, XFS_MAX + 4096);
    if (cn < XFS_HDR) { free(cbuf); die("file shorter than XFS1 header", argv[2]); }
    if (memcmp(cbuf, "XFS1", 4) != 0 || get_u32(cbuf + 4) != 1)
        { free(cbuf); die("invalid XFS1 header", argv[2]); }
    uint32_t stride = get_u32(cbuf + 8);
    int ok = 0;
    for (int i = 0; i < 4; i++) if (XFS_STRIDES[i] == stride) ok = 1;
    if (!ok) { free(cbuf); die("invalid stride in header", argv[2]); }
    uint64_t orig = get_u64(cbuf + 12);
    if (orig > XFS_MAX) { free(cbuf); die("declared size exceeds 1 GiB limit", argv[2]); }
    size_t n = (size_t)orig;
    uint8_t mode = 0;
    uint64_t declared = xn_declared(cbuf + XFS_HDR, cn - XFS_HDR, &mode);
    if (declared != orig) { free(cbuf); die("XN27 size does not match XFS1 orig_len", argv[2]); }
    uint8_t *shuf = xmalloc(n), *raw = xmalloc(n);
    double t0 = now_s();
    size_t got = xeno_decompress_auto(cbuf + XFS_HDR, cn - XFS_HDR, shuf);
    if (got != n) { free(cbuf); free(shuf); free(raw); die("XN27 decode size mismatch", argv[2]); }
    unshuffle_bytes(shuf, n, stride, raw);
    uint8_t sha_raw[32];
    sha256_ctx sc;
    sha256_init(&sc);
    if (n) sha256_update(&sc, raw, n);
    sha256_final(&sc, sha_raw);
    if (memcmp(sha_raw, cbuf + 20, 32) != 0) {
        free(cbuf); free(shuf); free(raw);
        die("original SHA-256 mismatch (damaged or hostile file)", argv[2]);
    }
    write_atomic(argv[3], raw, n);
    double t1 = now_s();
    char hex[65];
    sha256_hex(sha_raw, hex);
    printf("unpacked %llu bytes stride=%u xn27_mode=%u | sha256 %s | %.3f ms\n",
           (unsigned long long)n, stride, mode, hex, (t1 - t0) * 1e3);
    printf("UNPACK PASS\n");
    free(cbuf); free(shuf); free(raw);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: xeno_shuffle pack|unpack ...\n");
        return 1;
    }
    if (!strcmp(argv[1], "pack")) return cmd_pack(argc, argv);
    if (!strcmp(argv[1], "unpack")) return cmd_unpack(argc, argv);
    die("unknown command", argv[1]);
    return 1;
}
