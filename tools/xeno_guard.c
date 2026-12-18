// xeno_guard - preflight quota guard for untrusted XN27 files.
//
// Reads only the XN27 header (never the payload, never allocates the declared
// size) and rejects files whose declared original size or expansion ratio
// exceeds the caller's policy before any decoder allocation can happen.
// A hostile header can declare a huge u64 original size; one crafted stream
// must not be able to turn a bounded consumer into an OOM/crash.
//
//   xeno_guard <file> [max_out_bytes] [max_ratio]
//
// Defaults: max_out = 8 GiB, max_ratio = 4096 (stored payload -> declared).
// Mode 0 (raw) must declare exactly the stored payload length.  Modes 1..5
// must declare > 0 bytes with a non-empty payload and stay within both limits.
// Header: "XN27" | u8 mode (bit7 = extended header, bits 0..6 = 0..5) |
//   non-extended: u32 LE original size (9-byte header)
//   extended:     u64 LE original size (13-byte header)
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

#define GUARD_MAGIC "XN27"
#define GUARD_DEF_OUT (8ULL << 30)
#define GUARD_DEF_RATIO 4096.0

static void die(const char *msg, const char *arg) {
    if (arg) fprintf(stderr, "xeno_guard: %s: %s\n", msg, arg);
    else fprintf(stderr, "xeno_guard: %s\n", msg);
    printf("GUARD FAIL\n");
    exit(1);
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
static uint64_t parse_u64(const char *s, const char *what) {
    if (!s || !*s || s[0] == '-') die("invalid number", what);
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, 10);
    if (!end || *end) die("invalid number", what);
    return (uint64_t)v;
}

int main(int argc, char **argv) {
    if (argc < 2 || argc > 4) {
        fprintf(stderr, "usage: xeno_guard <file> [max_out_bytes] [max_ratio]\n");
        return 1;
    }
    const char *path = argv[1];
    uint64_t max_out = argc >= 3 ? parse_u64(argv[2], argv[2]) : GUARD_DEF_OUT;
    if (max_out == 0) die("max_out_bytes must be > 0", NULL);
    long double max_ratio = GUARD_DEF_RATIO;
    if (argc == 4) {
        char *end = NULL;
        max_ratio = strtold(argv[3], &end);
        if (!end || *end || !(max_ratio > 0)) die("max_ratio must be > 0", argv[3]);
    }

    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open file", path);
    uint8_t h[13];
    size_t hn = fread(h, 1, sizeof h, f);
    // File length via seek (no payload read).
#ifdef _WIN32
    if (_fseeki64(f, 0, SEEK_END) != 0) { fclose(f); die("seek failed", path); }
    long long len_s = _ftelli64(f);
#else
    if (fseeko(f, 0, SEEK_END) != 0) { fclose(f); die("seek failed", path); }
    long long len_s = (long long)ftello(f);
#endif
    fclose(f);
    if (len_s < 0) die("cannot determine file size", path);
    uint64_t flen = (uint64_t)len_s;

    if (hn < 5 || memcmp(h, GUARD_MAGIC, 4) != 0) die("not an XN27 file", path);
    int ext = (h[4] & 0x80) != 0;
    uint32_t mode = h[4] & 0x7Fu;
    if (mode > 5) die("unknown codec mode", path);
    size_t hsz = ext ? 13 : 9;
    if (flen < hsz || hn < hsz) die("truncated header", path);
    uint64_t orig = ext ? get_u64(h + 5) : (uint64_t)get_u32(h + 5);
    uint64_t payload = flen - (uint64_t)hsz;

    if (orig > max_out) die("declared original size exceeds max_out", path);
    if (mode == 0) {
        if (orig != payload) die("raw mode declared size != payload length", path);
    } else {
        if (orig == 0) die("compressed mode declares 0 output bytes", path);
        if (payload == 0) die("compressed mode has empty payload", path);
        long double ratio = (long double)orig / (long double)payload;
        if (ratio > max_ratio) die("declared expansion ratio exceeds max_ratio", path);
        printf("XN27 mode=%u ext=%d stored_payload=%llu declared=%llu ratio=%.2Lf\n",
               mode, ext, (unsigned long long)payload,
               (unsigned long long)orig, ratio);
        printf("GUARD PASS\n");
        return 0;
    }
    printf("XN27 mode=0 ext=%d stored_payload=%llu declared=%llu ratio=1.00\n",
           ext, (unsigned long long)payload, (unsigned long long)orig);
    printf("GUARD PASS\n");
    return 0;
}
