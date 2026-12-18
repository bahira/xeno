// xeno_ec - K-of-N erasure coding over GF(256) for XENO model shards.
//
// Systematic Reed-Solomon (Cauchy parity rows): any K of the K+M shards
// rebuild the original bit-exactly, so M shard losses are survivable without
// a checksum-only failure.  Shards are plain files with a 56-byte header
// (magic, K, M, index, original size, shard size, SHA-256 of the original).
//
//   xeno_ec encode <in> <K> <M> <outprefix>   ->  outprefix.0 .. outprefix.(K+M-1)
//   xeno_ec decode <out> <shards...>          ->  any >= K distinct shards
//
// GF(256) uses the standard primitive polynomial 0x11D (generator 2).
// Limits: K >= 1, M >= 1, K+M <= 255 (field size), shard files are fixed-size
// S = ceil(n/K) with zero padding in the last data shard; the SHA-256 in every
// shard header is checked before the output is written.
#define _POSIX_C_SOURCE 200809L /* clock_gettime under -std=c11 on glibc */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include "../tests/sha256mini.h"

#define EC_HDR 56
#define EC_MAX_BYTES (1ULL << 30) /* RAM-bound prototype cap */
static const uint8_t EC_MAGIC[4] = {'X', 'E', 'C', '1'};

static uint8_t gf_exp[512], gf_log[256];
static void gf_init(void) {
    unsigned x = 1;
    for (int i = 0; i < 255; i++) {
        gf_exp[i] = (uint8_t)x;
        gf_log[x] = (uint8_t)i;
        x <<= 1;
        if (x & 0x100) x ^= 0x11D;
    }
    for (int i = 255; i < 512; i++) gf_exp[i] = gf_exp[i - 255];
    gf_log[0] = 0;
}
static inline uint8_t gmul(uint8_t a, uint8_t b) {
    return (a && b) ? gf_exp[gf_log[a] + gf_log[b]] : 0;
}
static inline uint8_t ginv(uint8_t a) { return gf_exp[255 - gf_log[a]]; }

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static void die(const char *msg, const char *arg) {
    if (arg) fprintf(stderr, "xeno_ec: %s: %s\n", msg, arg);
    else fprintf(stderr, "xeno_ec: %s\n", msg);
    exit(1);
}
static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) die("out of memory", NULL);
    return p;
}
static uint8_t *read_all(const char *path, size_t *out_n) {
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open", path);
    if (fseek(f, 0, SEEK_END) != 0) die("seek failed", path);
    long len = ftell(f);
    if (len < 0) die("ftell failed", path);
    if (fseek(f, 0, SEEK_SET) != 0) die("seek failed", path);
    uint8_t *buf = xmalloc((size_t)len + 1);
    if (len && fread(buf, 1, (size_t)len, f) != (size_t)len) die("read failed", path);
    fclose(f);
    *out_n = (size_t)len;
    return buf;
}
static void write_all(const char *path, const uint8_t *buf, size_t n) {
    FILE *f = fopen(path, "wb");
    if (!f) die("cannot create", path);
    if (n && fwrite(buf, 1, n, f) != n) die("write failed", path);
    if (fclose(f) != 0) die("close failed", path);
}
static void put_u64(uint8_t *p, uint64_t v) {
    for (int i = 0; i < 8; i++) p[i] = (uint8_t)(v >> (8 * i));
}
static uint64_t get_u64(const uint8_t *p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; i++) v |= (uint64_t)p[i] << (8 * i);
    return v;
}
static void make_header(uint8_t h[EC_HDR], int k, int m, int idx,
                        uint64_t orig, uint64_t shard, const uint8_t sha[32]) {
    memset(h, 0, EC_HDR);
    memcpy(h, EC_MAGIC, 4);
    h[4] = (uint8_t)k;
    h[5] = (uint8_t)m;
    h[6] = (uint8_t)idx;
    put_u64(h + 8, orig);
    put_u64(h + 16, shard);
    memcpy(h + 24, sha, 32);
}
static int parse_header(const uint8_t *h, size_t n, int *k, int *m, int *idx,
                        uint64_t *orig, uint64_t *shard, uint8_t sha[32]) {
    if (n < EC_HDR || memcmp(h, EC_MAGIC, 4) != 0) return 0;
    *k = h[4]; *m = h[5]; *idx = h[6];
    if (*k < 1 || *m < 1 || *k + *m > 255 || *idx >= *k + *m) return 0;
    *orig = get_u64(h + 8);
    *shard = get_u64(h + 16);
    if (*orig > EC_MAX_BYTES || *shard > EC_MAX_BYTES) return 0;
    if (*orig > *shard * (uint64_t)*k) return 0;
    memcpy(sha, h + 24, 32);
    return 1;
}
static int cmd_encode(int argc, char **argv) {
    if (argc != 6) die("usage: xeno_ec encode <in> <K> <M> <outprefix>", NULL);
    const char *in_path = argv[2], *prefix = argv[5];
    int K = atoi(argv[3]), M = atoi(argv[4]);
    if (K < 1 || M < 1 || K + M > 255) die("need K>=1, M>=1, K+M<=255", NULL);
    size_t n = 0;
    uint8_t *in = read_all(in_path, &n);
    if ((uint64_t)n > EC_MAX_BYTES) die("input exceeds 1 GiB quota", NULL);
    uint64_t S = ((uint64_t)n + (uint64_t)K - 1) / (uint64_t)K;
    if (S > (uint64_t)SIZE_MAX / (uint64_t)(K + M)) die("input too large", NULL);
    uint8_t sha[32];
    sha256_ctx sc;
    sha256_init(&sc);
    sha256_update(&sc, in, n);
    sha256_final(&sc, sha);

    size_t total = (size_t)S * (size_t)(K + M);
    uint8_t *sh = calloc(total ? total : 1, 1);
    if (!sh) die("out of memory", NULL);
    if (n) memcpy(sh, in, n); /* remaining bytes of shard K-1 stay zero-padded */
    double t0 = now_s();
    for (int r = 0; r < M; r++) {
        int row = K + r;
        uint8_t *p = sh + (size_t)row * (size_t)S;
        for (int c = 0; c < K; c++) {
            uint8_t coef = ginv((uint8_t)(row ^ c));
            if (!coef) continue;
            const uint8_t *d = sh + (size_t)c * (size_t)S;
            for (size_t j = 0; j < (size_t)S; j++)
                if (d[j]) p[j] ^= gmul(coef, d[j]);
        }
    }
    double t_enc = now_s();

    uint8_t *file = xmalloc(EC_HDR + (size_t)S);
    for (int i = 0; i < K + M; i++) {
        char path[1024];
        if (snprintf(path, sizeof path, "%s.%d", prefix, i) >= (int)sizeof path)
            die("output path too long", prefix);
        make_header(file, K, M, i, (uint64_t)n, S, sha);
        if (S) memcpy(file + EC_HDR, sh + (size_t)i * (size_t)S, (size_t)S);
        write_all(path, file, EC_HDR + (size_t)S);
    }
    { char hex[65]; sha256_hex(sha, hex); printf("encode %.3f ms | sha256 %s\n", (t_enc - t0) * 1e3, hex); }
    printf("ENCODE PASS\n");
    free(file); free(sh); free(in);
    return 0;
}

static int invert_matrix(int K, const int *idx, uint8_t *inv) {
    // A[r][c] = 1 if idx[r]==c (idx<K), else inv(idx[r]^c); invert over GF(256).
    // idx has K entries (K <= 255; callers may use up to 16 in tests but allow 64).
    uint8_t *aug = xmalloc((size_t)K * (size_t)(2 * K));
    for (int r = 0; r < K; r++) {
        for (int c = 0; c < K; c++) {
            int i = idx[r];
            aug[r * 2 * K + c] = (i < K) ? (uint8_t)(i == c ? 1 : 0)
                                         : ginv((uint8_t)(i ^ c));
            aug[r * 2 * K + K + c] = (uint8_t)(r == c ? 1 : 0);
        }
    }
    for (int c = 0; c < K; c++) {
        int piv = -1;
        for (int r = c; r < K; r++)
            if (aug[r * 2 * K + c]) { piv = r; break; }
        if (piv < 0) { free(aug); return 0; }
        if (piv != c)
            for (int j = 0; j < 2 * K; j++) {
                uint8_t t = aug[c * 2 * K + j];
                aug[c * 2 * K + j] = aug[piv * 2 * K + j];
                aug[piv * 2 * K + j] = t;
            }
        uint8_t iv = ginv(aug[c * 2 * K + c]);
        for (int j = 0; j < 2 * K; j++) aug[c * 2 * K + j] = gmul(aug[c * 2 * K + j], iv);
        for (int r = 0; r < K; r++) {
            if (r == c) continue;
            uint8_t f = aug[r * 2 * K + c];
            if (!f) continue;
            for (int j = 0; j < 2 * K; j++)
                aug[r * 2 * K + j] ^= gmul(f, aug[c * 2 * K + j]);
        }
    }
    for (int r = 0; r < K; r++)
        memcpy(inv + (size_t)r * K, aug + r * 2 * K + K, (size_t)K);
    free(aug);
    return 1;
}

static int cmd_decode(int argc, char **argv) {
    if (argc < 4) die("usage: xeno_ec decode <out> <shard files...>", NULL);
    const char *out_path = argv[2];
    int navail = argc - 3;
    if (navail < 1) die("no shards given", NULL);
    uint8_t **files = xmalloc((size_t)navail * sizeof *files);
    size_t *fsize = xmalloc((size_t)navail * sizeof *fsize);
    int K = -1, M = -1;
    uint64_t orig = 0, S = 0;
    uint8_t sha[32];
    int idx_sel[256];
    uint8_t *data_sel[256];
    size_t sel_n = 0;
    double t0 = now_s();
    for (int a = 0; a < navail; a++) {
        files[a] = read_all(argv[3 + a], &fsize[a]);
        int k, m, idx;
        uint64_t o, s;
        uint8_t hsha[32];
        if (!parse_header(files[a], fsize[a], &k, &m, &idx, &o, &s, hsha)) {
            fprintf(stderr, "xeno_ec: skip %s (bad header)\n", argv[3 + a]);
            continue;
        }
        if (K < 0) { K = k; M = m; orig = o; S = s; memcpy(sha, hsha, 32); }
        if (k != K || m != M || o != orig || s != S || memcmp(hsha, sha, 32) != 0) {
            fprintf(stderr, "xeno_ec: %s does not belong to the same file\n", argv[3 + a]);
            continue;
        }
        if (fsize[a] != EC_HDR + (size_t)S) {
            fprintf(stderr, "xeno_ec: %s has wrong length\n", argv[3 + a]);
            continue;
        }
        int dup = 0;
        for (size_t q = 0; q < sel_n; q++)
            if (idx_sel[q] == idx) dup = 1;
        if (dup) continue;
        if (sel_n < (size_t)K) {
            idx_sel[sel_n] = idx;
            data_sel[sel_n] = files[a] + EC_HDR;
            sel_n++;
        }
    }
    if (K < 0) die("no valid shard", NULL);
    if (sel_n < (size_t)K) die("not enough distinct shards to rebuild", NULL);
    if (S > SIZE_MAX - EC_HDR || (size_t)S > SIZE_MAX / (size_t)K)
        die("shard geometry overflow", NULL);
    uint8_t *inv = xmalloc((size_t)K * (size_t)K);
    if (!invert_matrix(K, idx_sel, inv)) die("singular shard set (corrupt headers?)", NULL);
    uint8_t *outbuf = xmalloc((size_t)S * (size_t)K);
    memset(outbuf, 0, (size_t)S * (size_t)K);
    for (int r = 0; r < K; r++) {
        const uint8_t *src = data_sel[r];
        for (int c = 0; c < K; c++) {
            uint8_t coef = inv[(size_t)c * K + r];
            if (!coef) continue;
            uint8_t *dst = outbuf + (size_t)c * (size_t)S;
            for (size_t j = 0; j < (size_t)S; j++)
                if (src[j]) dst[j] ^= gmul(coef, src[j]);
        }
    }
    double t1 = now_s();
    if (orig > (uint64_t)S * (uint64_t)K) die("corrupt original size", NULL);
    uint8_t got[32];
    sha256_ctx sc;
    sha256_init(&sc);
    sha256_update(&sc, outbuf, (size_t)orig);
    sha256_final(&sc, got);
    int ok = memcmp(got, sha, 32) == 0;
    if (ok) write_all(out_path, outbuf, (size_t)orig);
    printf("decoded from %zu shards (K=%d M=%d) in %.3f ms: %s\n", sel_n, K, M,
           (t1 - t0) * 1e3, ok ? "sha256 OK, written" : "sha256 MISMATCH, not written");
    for (int a = 0; a < navail; a++) free(files[a]);
    free(fsize); free(files); free(inv); free(outbuf);
    if (!ok) return 1;
    printf("DECODE PASS\n");
    return 0;
}

int main(int argc, char **argv) {
    gf_init();
    if (argc < 2) {
        fprintf(stderr, "usage: xeno_ec encode <in> <K> <M> <outprefix>\n"
                        "       xeno_ec decode <out> <shard files...>\n");
        return 1;
    }
    if (!strcmp(argv[1], "encode")) return cmd_encode(argc, argv);
    if (!strcmp(argv[1], "decode")) {
        // argv[1] is the command; decode signature: xeno_ec decode <out> shards...
        return cmd_decode(argc, argv);
    }
    die("unknown command", argv[1]);
    return 1;
}
