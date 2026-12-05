// xeno_cli.c - XENO container v1 CLI: header + FNV-1a-64 checksum + explicit modes.
//   c <auto|elf|bf16|fp32> <in> <out>   compress
//   d <in.xeno> <out>                  decompress (checksum verified)
//   t <in>                             round-trip in memory
// The .xeno header is 32 bytes: "XENO" | u8 version | u8 mode | u16 flags |
// u64 orig_size | u64 fnv64 | u64 reserved.
// Modes: 0 auto (XN27 router), 1 ELF (BCJ x86_64 + router), 2 BF16 (v7 blocks),
//        3 FP32 (Mode 5 AR(2) + phi).
// Build: gcc -O3 -mavx2 -mbmi2 -mfma -ffp-contract=off -fopenmp -Icore -Iusecases/part3 xeno_cli.c -o xeno_cli -lm
#include "../core/xeno_core.h"

typedef struct __attribute__((packed)) {
    char magic[4]; uint8_t version, mode; uint16_t flags;
    uint64_t orig_size, checksum, reserved;
} XenoHeader;
enum { XM_AUTO = 0, XM_ELF = 1, XM_BF16 = 2, XM_FP32 = 3 };

static uint64_t fnv64(const uint8_t *d, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) { h ^= d[i]; h *= 1099511628211ULL; }
    return h;
}
static void bcj_fwd(uint8_t *b, size_t n) {
    for (size_t i = 0; i + 5 <= n; ) {
        if (b[i] == 0xE8 || b[i] == 0xE9) { uint32_t v; memcpy(&v, b+i+1, 4); v += (uint32_t)i + 5; memcpy(b+i+1, &v, 4); i += 5; }
        else i++;
    }
}
static void bcj_inv(uint8_t *b, size_t n) {
    for (size_t i = 0; i + 5 <= n; ) {
        if (b[i] == 0xE8 || b[i] == 0xE9) { uint32_t v; memcpy(&v, b+i+1, 4); v -= (uint32_t)i + 5; memcpy(b+i+1, &v, 4); i += 5; }
        else i++;
    }
}
static uint8_t *readf(const char *p, size_t *n) {
    FILE *f = fopen(p, "rb"); if (!f) { perror(p); exit(1); }
    fseek(f, 0, SEEK_END); long s = ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t *b = malloc((size_t)s + 64);
    if (s > 0 && fread(b, 1, (size_t)s, f) != (size_t)s) { perror("fread"); exit(1); }
    fclose(f); *n = (size_t)s; return b;
}
static void writef(const char *p, const uint8_t *b, size_t n) {
    FILE *f = fopen(p, "wb"); if (!f) { perror(p); exit(1); }
    if (n && fwrite(b, 1, n, f) != n) { perror("fwrite"); exit(1); }
    fclose(f);
}

// BF16 container: u32 n_blocks | u32 off[n_blocks+1] | v7 blocks
static size_t pack_bf16(const uint8_t *in, size_t raw, uint8_t *out) {
    size_t n = raw / 2, nblk = n / XENO_V7_BLK;
    const uint16_t *w = (const uint16_t *)in;
    uint32_t cnt[256] = {0}; size_t sp = n > 262144 ? 262144 : n;
    for (size_t i = 0; i < sp; i++) cnt[(w[i] >> 7) & 0xFF]++;
    uint8_t lut[16] = {0}; __m256i vl[15];
    for (int k = 0; k < 15; k++) { int b = 0; for (int s = 1; s < 256; s++) if (cnt[s] > cnt[b]) b = s; lut[k] = (uint8_t)b; vl[k] = _mm256_set1_epi8((char)b); cnt[b] = 0; }
    // worst case of one v7 block: header + nibbles + mantissa/sign + 3 B per exception
    size_t st = 64 + XENO_V7_BLK / 2 + XENO_V7_BLK + 3 * XENO_V7_BLK;
    uint8_t *tmp = malloc(nblk * st); size_t *sz = malloc(nblk * sizeof(size_t));
    for (size_t b = 0; b < nblk; b++) sz[b] = xeno_v7_enc_blk(w + b * XENO_V7_BLK, tmp + b * st, lut, vl);
    uint32_t nb = (uint32_t)nblk; memcpy(out, &nb, 4); size_t pos = 4;
    uint32_t off = (uint32_t)(4 + 4 * (nblk + 1));
    for (size_t b = 0; b <= nblk; b++) { memcpy(out + pos, &off, 4); pos += 4; if (b < nblk) off += (uint32_t)sz[b]; }
    for (size_t b = 0; b < nblk; b++) { memcpy(out + pos, tmp + b * st, sz[b]); pos += sz[b]; }
    size_t rem = raw - nblk * XENO_V7_BLK * 2;
    if (rem) { memcpy(out + pos, in + nblk * XENO_V7_BLK * 2, rem); pos += rem; }
    free(tmp); free(sz);
    return pos;
}
static void unpack_bf16(const uint8_t *in, size_t raw, uint8_t *out) {
    uint32_t nblk; memcpy(&nblk, in, 4);
    const uint32_t *off = (const uint32_t *)(in + 4);
    uint16_t *w = (uint16_t *)out;
    for (uint32_t b = 0; b < nblk; b++) xeno_v7_dec_blk(in + off[b], w + b * XENO_V7_BLK);
    size_t rem = raw - (size_t)nblk * XENO_V7_BLK * 2;
    if (rem) memcpy(out + (size_t)nblk * XENO_V7_BLK * 2, in + off[nblk], rem);
}

static size_t compress_mode(uint8_t mode, const uint8_t *in, size_t n, uint8_t *out) {
    if (mode == XM_BF16) return pack_bf16(in, n, out);
    if (mode == XM_FP32) {
        size_t nn = n / 4, rem = n - nn * 4;
        uint8_t *wk = malloc(nn * 6 + 65536);
        size_t c = xeno_enc_m5((const float *)in, nn, out, wk);
        if (rem) { memcpy(out + c, in + nn * 4, rem); c += rem; }
        free(wk); return c;
    }
    if (mode == XM_ELF) {
        uint8_t *t = malloc(n); memcpy(t, in, n); bcj_fwd(t, n);
        uint8_t m; size_t c = xeno_compress_auto(t, n, out, &m); free(t); return c;
    }
    uint8_t m; return xeno_compress_auto(in, n, out, &m);
}
static void decompress_mode(uint8_t mode, const uint8_t *in, size_t clen, size_t n, uint8_t *out) {
    if (mode == XM_BF16) { unpack_bf16(in, n, out); return; }
    if (mode == XM_FP32) {
        size_t nn = n / 4, rem = n - nn * 4;
        uint8_t *wk = malloc(nn * 6 + 65536);
        xeno_dec_m5(in, nn, (float *)out, wk);
        if (rem) memcpy(out + nn * 4, in + clen - rem, rem);
        free(wk); return;
    }
    xeno_decompress_auto(in, clen, out);
    if (mode == XM_ELF) bcj_inv(out, n);
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s c <auto|elf|bf16|fp32> <in> <out> | d <in.xeno> <out> | t <in>\n", argv[0]); return 1; }
    if (argv[1][0] == 'c' && argc == 5) {
        uint8_t mode = XM_AUTO;
        if (!strcmp(argv[2], "elf")) mode = XM_ELF; else if (!strcmp(argv[2], "bf16")) mode = XM_BF16; else if (!strcmp(argv[2], "fp32")) mode = XM_FP32;
        size_t n; uint8_t *in = readf(argv[3], &n);
        if (mode == XM_AUTO && n >= 4 && !memcmp(in, "\x7F""ELF", 4)) mode = XM_ELF;
        uint8_t *out = malloc(n * 3 + 65536);
        double t0 = xeno_now_sec();
        size_t p = compress_mode(mode, in, n, out + sizeof(XenoHeader));
        double t1 = xeno_now_sec();
        XenoHeader h = {.magic = {'X','E','N','O'}, .version = 1, .mode = mode, .orig_size = n, .checksum = fnv64(in, n)};
        memcpy(out, &h, sizeof h);
        writef(argv[4], out, sizeof h + p);
        printf("COMPRESS mode=%u %s: %zu -> %zu B (%.2f%%) %.1f MiB/s\n", mode, argv[3], n, sizeof h + p, 100.0 * (sizeof h + p) / (n ? n : 1), (n / 1048576.0) / (t1 - t0));
        free(in); free(out);
    } else if (argv[1][0] == 'd' && argc == 4) {
        size_t c; uint8_t *in = readf(argv[2], &c);
        XenoHeader h; memcpy(&h, in, sizeof h);
        if (memcmp(h.magic, "XENO", 4)) { fprintf(stderr, "bad magic\n"); return 2; }
        uint8_t *out = malloc(h.orig_size + 64);
        double t0 = xeno_now_sec();
        decompress_mode(h.mode, in + sizeof h, c - sizeof h, h.orig_size, out);
        double t1 = xeno_now_sec();
        if (fnv64(out, h.orig_size) != h.checksum) { fprintf(stderr, "CHECKSUM MISMATCH\n"); return 3; }
        writef(argv[3], out, h.orig_size);
        printf("DECOMPRESS mode=%u %s: %zu -> %llu B %.1f MiB/s | FNV64=OK\n", h.mode, argv[2], c, (unsigned long long)h.orig_size, (h.orig_size / 1048576.0) / (t1 - t0));
        free(in); free(out);
    } else if (argv[1][0] == 't' && argc == 3) {
        size_t n; uint8_t *in = readf(argv[2], &n);
        uint8_t mode = (n >= 4 && !memcmp(in, "\x7F""ELF", 4)) ? XM_ELF : XM_AUTO;
        uint8_t *c = malloc(n * 3 + 65536), *r = malloc(n + 64);
        size_t p = compress_mode(mode, in, n, c);
        decompress_mode(mode, c, p, n, r);
        int ok = n == 0 || !memcmp(in, r, n);
        printf("ROUNDTRIP mode=%u %s: %zu -> %zu B (%.2f%%) memcmp=%s\n", mode, argv[2], n, p, 100.0 * p / (n ? n : 1), ok ? "OK" : "FAIL");
        free(in); free(c); free(r);
        return ok ? 0 : 1;
    }
    return 0;
}
