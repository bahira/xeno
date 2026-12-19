// xeno_cdc - content-defined chunking + deduplicating content store (XCM1).
//
// Files are cut at content-defined boundaries (64-bit Gear rolling hash, fixed
// min/max chunk sizes) so an insertion or edit only changes the chunks around
// the edit; unchanged chunks keep the same SHA-256 and are stored once.  The
// store is a flat content-addressed directory (file name = lowercase hex
// SHA-256 of the chunk).  A manifest lists the ordered chunk hashes plus the
// whole-file SHA-256; restore re-verifies every chunk hash and the whole hash
// before writing the output.
//
//   xeno_cdc add <store_dir> <file> <manifest>   (mkdirs store_dir if missing)
//   xeno_cdc get <store_dir> <manifest> <out>
//   xeno_cdc verify-store <store_dir>            (audit every stored chunk)
//
// Manifest (LE): 60-byte header "XCM1" | u32 version=1 | u32 flags=0 |
//   u32 n_chunks | u32 reserved=0 | u64 orig_size | u8 sha_whole[32];
//   then n_chunks * 32-byte chunk hashes.
// Limits: n_chunks <= 1048576, orig_size <= 1 TiB, chunk size 1..65536,
//   manifest file size == 60 + 32*n_chunks, n_chunks <= orig_size <= n_chunks*65536.
// Chunking constants are frozen: MIN=2048, MAX=65536, mask 0x0000D90003530000.
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <sys/stat.h>
#include <dirent.h>
#ifdef _WIN32
#include <direct.h>
#define MKDIR(p) _mkdir(p)
#else
#define MKDIR(p) mkdir((p), 0755)
#endif
#include "../tests/sha256mini.h"

#define CDC_HDR 60
#define CDC_MIN 2048u
#define CDC_MAX 65536u
#define CDC_MASK 0x0000D90003530000ULL
#define CDC_MAX_CHUNKS (1u << 20)
#define CDC_MAX_ORIG (1ULL << 40)

static uint64_t gear[256];
static void gear_init(void) {
    uint64_t s = 0x243F6A8885A308D3ULL;
    for (int i = 0; i < 256; i++) {
        s += 0x9E3779B97F4A7C15ULL;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        gear[i] = z ^ (z >> 31);
    }
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static void die(const char *msg, const char *arg) {
    if (arg) fprintf(stderr, "xeno_cdc: %s: %s\n", msg, arg);
    else fprintf(stderr, "xeno_cdc: %s\n", msg);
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
static void sha_buf(const uint8_t *p, size_t n, uint8_t out[32]) {
    sha256_ctx c;
    sha256_init(&c);
    if (n) sha256_update(&c, p, n);
    sha256_final(&c, out);
}
static char *path_tmp(const char *path) {
    size_t l = strlen(path);
    if (l > 4000) die("path too long", path);
    char *t = xmalloc(l + 5);
    memcpy(t, path, l);
    memcpy(t + l, ".tmp", 5);
    return t;
}
static char *chunk_path(const char *store, const char hex[65]) {
    size_t l = strlen(store);
    if (l > 3900) die("store path too long", store);
    char *p = xmalloc(l + 70);
    snprintf(p, l + 70, "%s/%s", store, hex);
    return p;
}
static void write_atomic(const char *path, const uint8_t *data, size_t n) {
    char *tmp = path_tmp(path);
    remove(tmp);
    FILE *f = fopen(tmp, "wb");
    if (!f) { free(tmp); die("cannot create temp file", path); }
    if (n && fwrite(data, 1, n, f) != n) {
        fclose(f); remove(tmp); free(tmp); die("write failed", path);
    }
    if (fclose(f) != 0) { remove(tmp); free(tmp); die("close failed", path); }
    remove(path); /* Windows rename does not replace an existing file */
    if (rename(tmp, path) != 0) { remove(tmp); free(tmp); die("rename failed", path); }
    free(tmp);
}

typedef struct {
    FILE *f;
    uint8_t buf[65536];
    size_t pos, len;
    int eof;
} Rdr;

static int rdr_get(Rdr *r) {
    if (r->pos == r->len) {
        if (r->eof) return -1;
        r->len = fread(r->buf, 1, sizeof r->buf, r->f);
        r->pos = 0;
        if (r->len == 0) { r->eof = 1; return -1; }
    }
    return r->buf[r->pos++];
}

static size_t next_chunk(Rdr *r, uint8_t *out) {
    size_t n = 0;
    uint64_t h = 0;
    int c;
    while ((c = rdr_get(r)) >= 0) {
        out[n++] = (uint8_t)c;
        h = (h << 1) + gear[(uint8_t)c];
        if (n >= CDC_MIN && (h & CDC_MASK) == 0) return n;
        if (n == CDC_MAX) return n;
    }
    return n;
}

static int cmd_add(int argc, char **argv) {
    if (argc != 5) die("usage: xeno_cdc add <store_dir> <file> <manifest>", NULL);
    const char *store = argv[2], *inp = argv[3], *manp = argv[4];
    if (MKDIR(store) != 0) {
        /* EEXIST is fine; a missing/unwritable path will fail on chunk write. */
    }
    FILE *fi = fopen(inp, "rb");
    if (!fi) die("cannot open input", inp);
    gear_init();
    Rdr r;
    memset(&r, 0, sizeof r);
    r.f = fi;
    uint8_t *buf = xmalloc(CDC_MAX);
    uint32_t cap = 64, n = 0;
    uint8_t (*hashes)[32] = xmalloc((size_t)cap * 32);
    sha256_ctx whole;
    sha256_init(&whole);
    uint64_t orig = 0, new_bytes = 0;
    uint32_t n_new = 0, n_dup = 0;
    double t0 = now_s();
    for (;;) {
        size_t len = next_chunk(&r, buf);
        if (len == 0) break;
        if (n == CDC_MAX_CHUNKS || orig + len > CDC_MAX_ORIG) {
            fclose(fi);
            die("input exceeds chunk/size quota", inp);
        }
        uint8_t h[32];
        sha_buf(buf, len, h);
        char hex[65];
        sha256_hex(h, hex);
        char *cp = chunk_path(store, hex);
        FILE *ex = fopen(cp, "rb");
        if (ex) {
            fclose(ex);
            n_dup++;
        } else {
            write_atomic(cp, buf, len);
            n_new++;
            new_bytes += len;
        }
        free(cp);
        if (n == cap) {
            cap *= 2;
            hashes = realloc(hashes, (size_t)cap * 32);
            if (!hashes) die("out of memory", NULL);
        }
        memcpy(hashes[n], h, 32);
        n++;
        sha256_update(&whole, buf, len);
        orig += len;
    }
    fclose(fi);
    free(buf);
    uint8_t sha_whole[32];
    sha256_final(&whole, sha_whole);
    size_t msz = (size_t)CDC_HDR + (size_t)n * 32;
    uint8_t *man = xmalloc(msz);
    memset(man, 0, CDC_HDR);
    memcpy(man, "XCM1", 4);
    put_u32(man + 4, 1);
    put_u32(man + 12, n);
    put_u64(man + 20, orig);
    memcpy(man + 28, sha_whole, 32);
    if (n) memcpy(man + CDC_HDR, hashes, (size_t)n * 32);
    write_atomic(manp, man, msz);
    double t1 = now_s();
    char hex[65];
    sha256_hex(sha_whole, hex);
    printf("added %llu bytes in %u chunks (%u new = %llu bytes, %u duplicate) -> %s | sha256 %s | %.3f ms\n",
           (unsigned long long)orig, n, n_new, (unsigned long long)new_bytes,
           n_dup, manp, hex, (t1 - t0) * 1e3);
    printf("ADD PASS\n");
    free(hashes); free(man);
    return 0;
}

static uint8_t *load_manifest(const char *path, uint32_t *n_out, uint64_t *orig_out) {
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open manifest", path);
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); die("seek failed", path); }
    long fl = ftell(f);
    if (fl < CDC_HDR) { fclose(f); die("manifest too short", path); }
    if (fseek(f, 0, SEEK_SET) != 0) { fclose(f); die("seek failed", path); }
    uint64_t fsz = (uint64_t)fl;
    uint8_t h[CDC_HDR];
    if (fread(h, 1, CDC_HDR, f) != CDC_HDR) { fclose(f); die("short manifest header", path); }
    if (memcmp(h, "XCM1", 4) != 0 || get_u32(h + 4) != 1 ||
        get_u32(h + 8) != 0 || get_u32(h + 16) != 0) {
        fclose(f); die("invalid manifest header", path);
    }
    uint32_t n = get_u32(h + 12);
    uint64_t orig = get_u64(h + 20);
    if (n > CDC_MAX_CHUNKS || orig > CDC_MAX_ORIG) {
        fclose(f); die("manifest limits exceeded", path);
    }
    if (fsz != (uint64_t)CDC_HDR + (uint64_t)n * 32) {
        fclose(f); die("manifest size/count mismatch", path);
    }
    if ((orig == 0) != (n == 0)) {
        fclose(f); die("manifest orig/chunk count inconsistent", path);
    }
    if (orig < (uint64_t)n || orig > (uint64_t)n * CDC_MAX) {
        fclose(f); die("manifest orig size out of chunk bounds", path);
    }
    uint8_t *buf = xmalloc((size_t)fsz);
    memcpy(buf, h, CDC_HDR);
    if (n && fread(buf + CDC_HDR, 32, n, f) != n) {
        fclose(f); free(buf); die("short manifest entries", path);
    }
    fclose(f);
    *n_out = n;
    *orig_out = orig;
    return buf;
}

static int cmd_get(int argc, char **argv) {
    if (argc != 5) die("usage: xeno_cdc get <store_dir> <manifest> <out>", NULL);
    const char *store = argv[2], *manp = argv[3], *outp = argv[4];
    uint32_t n = 0;
    uint64_t orig = 0;
    uint8_t *man = load_manifest(manp, &n, &orig);
    uint8_t *buf = xmalloc(CDC_MAX);
    char *tmp = path_tmp(outp);
    remove(tmp);
    FILE *fo = fopen(tmp, "wb");
    if (!fo) { free(tmp); free(buf); free(man); die("cannot create temp output", outp); }
    sha256_ctx whole;
    sha256_init(&whole);
    uint64_t total = 0;
    double t0 = now_s();
    for (uint32_t i = 0; i < n; i++) {
        const uint8_t *want = man + CDC_HDR + (size_t)i * 32;
        char hex[65];
        sha256_hex(want, hex);
        char *cp = chunk_path(store, hex);
        FILE *f = fopen(cp, "rb");
        if (!f) {
            fclose(fo); remove(tmp); free(cp);
            die("missing chunk", hex);
        }
        if (fseek(f, 0, SEEK_END) != 0) {
            fclose(f); fclose(fo); remove(tmp); free(cp);
            die("seek failed on chunk", hex);
        }
        long cl = ftell(f);
        if (cl <= 0 || (unsigned long)cl > CDC_MAX) {
            fclose(f); fclose(fo); remove(tmp); free(cp);
            die("chunk size out of bounds", hex);
        }
        rewind(f);
        size_t len = (size_t)cl;
        if (fread(buf, 1, len, f) != len) {
            fclose(f); fclose(fo); remove(tmp); free(cp);
            die("short read on chunk", hex);
        }
        fclose(f);
        free(cp);
        uint8_t got[32];
        sha_buf(buf, len, got);
        if (memcmp(got, want, 32) != 0) {
            fclose(fo); remove(tmp);
            die("chunk SHA-256 mismatch (corrupted store entry)", hex);
        }
        if (fwrite(buf, 1, len, fo) != len) {
            fclose(fo); remove(tmp);
            die("output write failed", outp);
        }
        sha256_update(&whole, buf, len);
        total += len;
    }
    double t1 = now_s();
    if (total != orig) {
        fclose(fo); remove(tmp);
        die("restored size mismatch", outp);
    }
    uint8_t got_whole[32];
    sha256_final(&whole, got_whole);
    if (memcmp(got_whole, man + 28, 32) != 0) {
        fclose(fo); remove(tmp);
        die("whole-file SHA-256 mismatch", outp);
    }
    if (fclose(fo) != 0) { remove(tmp); die("close failed", outp); }
    remove(outp); /* Windows rename does not replace an existing file */
    if (rename(tmp, outp) != 0) { remove(tmp); die("rename failed", outp); }
    printf("restored %u chunks (%llu bytes) -> %s in %.3f ms | chunk+whole sha256 OK\n",
           n, (unsigned long long)orig, outp, (t1 - t0) * 1e3);
    printf("GET PASS\n");
    free(tmp); free(buf); free(man);
    return 0;
}

// Audit the store itself: every chunk file must hash to its own name.  This
// catches silent corruption in chunks that no manifest has re-read yet.
static int is_hex64(const char *s) {
    for (int i = 0; i < 64; i++) {
        char c = s[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return 0;
    }
    return s[64] == '\0';
}

static int cmd_verify_store(int argc, char **argv) {
    int json = 0;
    if (argc == 4 && !strcmp(argv[3], "--json")) { json = 1; argc--; }
    if (argc != 3) die("usage: xeno_cdc verify-store <store_dir> [--json]", NULL);
    const char *store = argv[2];
    DIR *dp = opendir(store);
    if (!dp) die("cannot open store directory", store);
    struct dirent *de;
    uint8_t *buf = xmalloc(CDC_MAX);
    uint64_t n_chunks = 0, bytes = 0, n_other = 0, n_bad = 0;
    size_t slen = strlen(store);
    while ((de = readdir(dp)) != NULL) {
        const char *name = de->d_name;
        if (!strcmp(name, ".") || !strcmp(name, "..")) continue;
        char *path = xmalloc(slen + strlen(name) + 2);
        sprintf(path, "%s/%s", store, name);
        struct stat st;
        if (stat(path, &st) != 0) { free(path); closedir(dp); die("stat failed on store entry", name); }
        if (S_ISDIR(st.st_mode) || !is_hex64(name)) { n_other++; free(path); continue; }
        FILE *f = fopen(path, "rb");
        if (!f) { free(path); closedir(dp); die("cannot open chunk", name); }
        size_t len = fread(buf, 1, CDC_MAX, f);
        int extra = fgetc(f) != EOF;
        int err = ferror(f);
        fclose(f);
        free(path);
        n_chunks++;
        bytes += len;
        uint8_t h[32];
        char hex[65];
        sha_buf(buf, len, h);
        sha256_hex(h, hex);
        if (extra || err || len > CDC_MAX || strcmp(hex, name) != 0) {
            n_bad++;
            fprintf(stderr, "xeno_cdc: corrupt chunk %s (content hashes to %s)\n", name, hex);
        }
    }
    closedir(dp);
    free(buf);
    if (json) {
        printf("{\"tool\":\"cdc_verify_store\",\"chunks\":%llu,\"bytes\":%llu,"
               "\"other\":%llu,\"corrupt\":%llu}\n",
               (unsigned long long)n_chunks, (unsigned long long)bytes,
               (unsigned long long)n_other, (unsigned long long)n_bad);
    } else {
        printf("verify-store: %llu chunk(s) (%llu bytes), %llu other entr(ies), %llu corrupt\n",
               (unsigned long long)n_chunks, (unsigned long long)bytes,
               (unsigned long long)n_other, (unsigned long long)n_bad);
    }
    if (n_bad) { printf("VERIFY-STORE FAIL\n"); return 1; }
    printf("VERIFY-STORE PASS\n");
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: xeno_cdc add|get|verify-store ...\n");
        return 1;
    }
    if (!strcmp(argv[1], "add")) return cmd_add(argc, argv);
    if (!strcmp(argv[1], "get")) return cmd_get(argc, argv);
    if (!strcmp(argv[1], "verify-store")) return cmd_verify_store(argc, argv);
    die("unknown command", argv[1]);
    return 1;
}
