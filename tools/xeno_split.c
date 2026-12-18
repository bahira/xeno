// xeno_split - transport split/join with a verifying manifest (XSP1).
//
// A file is cut into fixed-size parts named <prefix>.00000, .00001, ...
// and a manifest <prefix>.xsp records the part size, part count, each part's
// SHA-256 and the whole-file SHA-256.  join/verify re-hash every part and the
// concatenation before writing anything; a missing or damaged part fails
// loudly with its index and never leaves a partial output behind.
//
//   xeno_split split  <in> <part_size> <prefix>
//   xeno_split verify <prefix>
//   xeno_split join   <prefix> <out>
//
// Manifest (LE): 68-byte header "XSP1" | u32 version=1 | u32 flags=0 |
//   u32 n_parts | u32 reserved=0 | u64 part_size | u64 orig_size |
//   u8 sha_whole[32]; then n_parts entries (40 bytes): u64 part_len |
//   u8 sha_part[32].  Limits: 1 <= part_size <= 1 TiB, orig_size <= 4 TiB,
//   n_parts <= 100000 (5-digit part suffix).  Part files are written before
//   the manifest; the manifest itself is written atomically.
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include "../tests/sha256mini.h"

#define XSP_HDR 68
#define XSP_ENT 40
#define XSP_MAX_PARTS 100000u
#define XSP_MAX_PART (1ULL << 40)
#define XSP_MAX_ORIG (1ULL << 42)
#define XSP_BUFSZ (1u << 20)

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static void die(const char *msg, const char *arg) {
    if (arg) fprintf(stderr, "xeno_split: %s: %s\n", msg, arg);
    else fprintf(stderr, "xeno_split: %s\n", msg);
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
#ifdef _WIN32
static uint64_t ftell64(FILE *f) { return (uint64_t)_ftelli64(f); }
static void seek64(FILE *f, uint64_t off) {
    if (_fseeki64(f, (long long)off, SEEK_SET) != 0) die("seek failed", NULL);
}
static uint64_t file_size(FILE *f) {
    if (_fseeki64(f, 0, SEEK_END) != 0) die("seek failed", NULL);
    uint64_t n = (uint64_t)_ftelli64(f);
    seek64(f, 0);
    return n;
}
static void seek_end(FILE *f) { if (_fseeki64(f, 0, SEEK_END) != 0) die("seek failed", NULL); }
#else
static uint64_t ftell64(FILE *f) { return (uint64_t)ftello(f); }
static void seek64(FILE *f, uint64_t off) {
    if (fseeko(f, (off_t)off, SEEK_SET) != 0) die("seek failed", NULL);
}
static uint64_t file_size(FILE *f) {
    if (fseeko(f, 0, SEEK_END) != 0) die("seek failed", NULL);
    uint64_t n = (uint64_t)ftello(f);
    seek64(f, 0);
    return n;
}
static void seek_end(FILE *f) { if (fseeko(f, 0, SEEK_END) != 0) die("seek failed", NULL); }
#endif

static char *part_name(const char *prefix, uint32_t idx) {
    size_t l = strlen(prefix);
    if (l > 3800) die("prefix too long", prefix);
    char *s = xmalloc(l + 16);
    snprintf(s, l + 16, "%s.%05u", prefix, (unsigned)idx);
    return s;
}
static char *manifest_name(const char *prefix) {
    size_t l = strlen(prefix);
    if (l > 3800) die("prefix too long", prefix);
    char *s = xmalloc(l + 8);
    snprintf(s, l + 8, "%s.xsp", prefix);
    return s;
}
static char *tmp_name(const char *path) {
    size_t l = strlen(path);
    char *t = xmalloc(l + 5);
    memcpy(t, path, l);
    memcpy(t + l, ".tmp", 5);
    return t;
}

typedef struct {
    uint32_t n_parts;
    uint64_t part_size, orig_size;
    uint8_t sha_whole[32];
    uint64_t *lens;
    uint8_t (*shas)[32];
} Manifest;

static void manifest_free(Manifest *m) {
    free(m->lens);
    free(m->shas);
    m->lens = NULL;
    m->shas = NULL;
}
static uint64_t expect_len(const Manifest *m, uint32_t i) {
    uint64_t start = (uint64_t)i * m->part_size;
    uint64_t rem = m->orig_size - start;
    return rem < m->part_size ? rem : m->part_size;
}

static void load_manifest(const char *prefix, Manifest *m) {
    memset(m, 0, sizeof *m);
    char *mp = manifest_name(prefix);
    FILE *f = fopen(mp, "rb");
    if (!f) { free(mp); die("cannot open manifest", prefix); }
    seek_end(f);
    uint64_t fsz = ftell64(f);
    seek64(f, 0);
    uint8_t h[XSP_HDR];
    if (fsz < XSP_HDR || fread(h, 1, XSP_HDR, f) != XSP_HDR) {
        fclose(f); free(mp); die("manifest too short", prefix);
    }
    if (memcmp(h, "XSP1", 4) != 0 || get_u32(h + 4) != 1 ||
        get_u32(h + 8) != 0 || get_u32(h + 16) != 0) {
        fclose(f); free(mp); die("invalid manifest header", prefix);
    }
    m->n_parts = get_u32(h + 12);
    m->part_size = get_u64(h + 20);
    m->orig_size = get_u64(h + 28);
    memcpy(m->sha_whole, h + 36, 32);
    if (m->part_size == 0 || m->part_size > XSP_MAX_PART ||
        m->orig_size > XSP_MAX_ORIG || m->n_parts > XSP_MAX_PARTS) {
        fclose(f); free(mp); die("manifest limits exceeded", prefix);
    }
    uint64_t want = m->orig_size == 0 ? 0
        : (m->orig_size - 1) / m->part_size + 1;
    if (want != m->n_parts ||
        fsz != (uint64_t)XSP_HDR + (uint64_t)m->n_parts * XSP_ENT) {
        fclose(f); free(mp); die("manifest size/count mismatch", prefix);
    }
    m->lens = xmalloc((size_t)m->n_parts * sizeof(uint64_t));
    m->shas = xmalloc((size_t)m->n_parts * 32);
    for (uint32_t i = 0; i < m->n_parts; i++) {
        uint8_t e[XSP_ENT];
        if (fread(e, 1, XSP_ENT, f) != XSP_ENT) {
            fclose(f); free(mp); manifest_free(m); die("short manifest entry", prefix);
        }
        m->lens[i] = get_u64(e);
        memcpy(m->shas[i], e + 8, 32);
        if (m->lens[i] != expect_len(m, i)) {
            fclose(f); free(mp); manifest_free(m); die("part length mismatch in manifest", prefix);
        }
    }
    fclose(f);
    free(mp);
}

static int cmd_split(int argc, char **argv) {
    if (argc != 5) die("usage: xeno_split split <in> <part_size> <prefix>", NULL);
    const char *inp = argv[2], *prefix = argv[4];
    char *end = NULL;
    unsigned long long ps = strtoull(argv[3], &end, 10);
    if (!argv[3][0] || argv[3][0] == '-' || !end || *end || ps == 0 || ps > XSP_MAX_PART)
        die("part_size must be 1..1099511627776", argv[3]);
    (void)end;
    FILE *fi = fopen(inp, "rb");
    if (!fi) die("cannot open input", inp);
    uint64_t orig = file_size(fi);
    if (orig > XSP_MAX_ORIG) { fclose(fi); die("input exceeds 4 TiB limit", inp); }
    uint64_t n64 = orig == 0 ? 0 : (orig - 1) / ps + 1;
    if (n64 > XSP_MAX_PARTS) { fclose(fi); die("too many parts (max 100000)", NULL); }
    uint32_t n = (uint32_t)n64;
    uint64_t ps64 = (uint64_t)ps;
    Manifest m;
    memset(&m, 0, sizeof m);
    m.n_parts = n; m.part_size = ps64; m.orig_size = orig;
    m.lens = xmalloc((size_t)n * sizeof(uint64_t));
    m.shas = xmalloc((size_t)n * 32);
    uint8_t *buf = xmalloc(XSP_BUFSZ);
    sha256_ctx whole;
    sha256_init(&whole);
    double t0 = now_s();
    for (uint32_t i = 0; i < n; i++) {
        uint64_t plen = orig - (uint64_t)i * ps64;
        if (plen > ps64) plen = ps64;
        m.lens[i] = plen;
        char *pn = part_name(prefix, i);
        FILE *fo = fopen(pn, "wb");
        if (!fo) { free(pn); fclose(fi); die("cannot create part", prefix); }
        sha256_ctx pc;
        sha256_init(&pc);
        uint64_t rem = plen;
        while (rem > 0) {
            size_t want = (size_t)(rem < XSP_BUFSZ ? rem : XSP_BUFSZ);
            if (fread(buf, 1, want, fi) != want) {
                fclose(fo); remove(pn); fclose(fi);
                die("short read from input", inp);
            }
            if (fwrite(buf, 1, want, fo) != want) {
                fclose(fo); remove(pn); fclose(fi);
                die("write failed", pn);
            }
            sha256_update(&pc, buf, want);
            sha256_update(&whole, buf, want);
            rem -= want;
        }
        if (fclose(fo) != 0) { remove(pn); fclose(fi); die("close failed", pn); }
        sha256_final(&pc, m.shas[i]);
        free(pn);
    }
    fclose(fi);
    free(buf);
    sha256_final(&whole, m.sha_whole);
    char *mp = manifest_name(prefix);
    char *tmp = tmp_name(mp);
    remove(tmp);
    FILE *fm = fopen(tmp, "wb");
    if (!fm) { free(mp); free(tmp); manifest_free(&m); die("cannot write manifest", prefix); }
    uint8_t h[XSP_HDR];
    memset(h, 0, sizeof h);
    memcpy(h, "XSP1", 4);
    put_u32(h + 4, 1);
    put_u32(h + 12, n);
    put_u64(h + 20, ps64);
    put_u64(h + 28, orig);
    memcpy(h + 36, m.sha_whole, 32);
    int bad = fwrite(h, 1, XSP_HDR, fm) != XSP_HDR;
    for (uint32_t i = 0; i < n && !bad; i++) {
        uint8_t e[XSP_ENT];
        put_u64(e, m.lens[i]);
        memcpy(e + 8, m.shas[i], 32);
        if (fwrite(e, 1, XSP_ENT, fm) != XSP_ENT) bad = 1;
    }
    if (bad || fclose(fm) != 0) {
        remove(tmp); free(mp); free(tmp); manifest_free(&m);
        die("manifest write failed", prefix);
    }
    remove(mp); /* Windows rename does not replace an existing file */
    if (rename(tmp, mp) != 0) {
        remove(tmp);
        die("manifest rename failed", mp);
    }
    double t1 = now_s();
    char hex[65];
    sha256_hex(m.sha_whole, hex);
    printf("split %llu bytes into %u parts of %llu bytes | manifest %s | sha256 %s | %.3f ms\n",
           (unsigned long long)orig, n, (unsigned long long)ps64, mp, hex, (t1 - t0) * 1e3);
    printf("SPLIT PASS\n");
    free(mp); free(tmp); manifest_free(&m);
    return 0;
}

// Verify every part (and optionally copy to fo while hashing). Returns 0 ok,
// 1 on mismatch/missing/size error after printing the failing part.
static int verify_parts(const Manifest *m, const char *prefix, FILE *fo) {
    char *pn = NULL;
    uint8_t *buf = xmalloc(XSP_BUFSZ);
    sha256_ctx whole;
    sha256_init(&whole);
    int bad = 0;
    for (uint32_t i = 0; i < m->n_parts; i++) {
        pn = part_name(prefix, i);
        FILE *f = fopen(pn, "rb");
        if (!f) {
            printf("part %u: MISSING (%s)\n", i, pn);
            bad = 1; free(pn); pn = NULL; break;
        }
        seek_end(f);
        uint64_t got_sz = ftell64(f);
        seek64(f, 0);
        if (got_sz != m->lens[i]) {
            printf("part %u: SIZE MISMATCH (%llu != %llu)\n", i,
                   (unsigned long long)got_sz, (unsigned long long)m->lens[i]);
            fclose(f); bad = 1; free(pn); pn = NULL; break;
        }
        sha256_ctx pc;
        sha256_init(&pc);
        uint64_t rem = got_sz;
        while (rem > 0) {
            size_t want = (size_t)(rem < XSP_BUFSZ ? rem : XSP_BUFSZ);
            if (fread(buf, 1, want, f) != want) {
                printf("part %u: SHORT READ\n", i);
                bad = 1; break;
            }
            sha256_update(&pc, buf, want);
            sha256_update(&whole, buf, want);
            if (fo && fwrite(buf, 1, want, fo) != want) {
                printf("part %u: OUTPUT WRITE FAILED\n", i);
                bad = 1; break;
            }
            rem -= want;
        }
        fclose(f);
        if (bad) { free(pn); pn = NULL; break; }
        uint8_t h[32];
        sha256_final(&pc, h);
        if (memcmp(h, m->shas[i], 32) != 0) {
            printf("part %u: SHA-256 MISMATCH\n", i);
            bad = 1; free(pn); pn = NULL; break;
        }
        free(pn); pn = NULL;
    }
    free(buf);
    if (bad) return 1;
    uint8_t hw[32];
    sha256_final(&whole, hw);
    if (memcmp(hw, m->sha_whole, 32) != 0) {
        printf("whole-file SHA-256 MISMATCH\n");
        return 1;
    }
    return 0;
}

static int cmd_verify(int argc, char **argv) {
    if (argc != 3) die("usage: xeno_split verify <prefix>", NULL);
    Manifest m;
    load_manifest(argv[2], &m);
    double t0 = now_s();
    int bad = verify_parts(&m, argv[2], NULL);
    double t1 = now_s();
    if (bad) {
        printf("verify: FAILED in %.3f ms\n", (t1 - t0) * 1e3);
        manifest_free(&m);
        printf("VERIFY FAIL\n");
        return 1;
    }
    printf("verify: %u/%u parts match hashes and whole SHA-256 in %.3f ms\n",
           m.n_parts, m.n_parts, (t1 - t0) * 1e3);
    manifest_free(&m);
    printf("VERIFY PASS\n");
    return 0;
}

static int cmd_join(int argc, char **argv) {
    if (argc != 4) die("usage: xeno_split join <prefix> <out>", NULL);
    Manifest m;
    load_manifest(argv[2], &m);
    char *tmp = tmp_name(argv[3]);
    remove(tmp);
    FILE *fo = fopen(tmp, "wb");
    if (!fo) { free(tmp); manifest_free(&m); die("cannot create temp output", argv[3]); }
    double t0 = now_s();
    int bad = verify_parts(&m, argv[2], fo);
    if (fclose(fo) != 0) bad = 1;
    double t1 = now_s();
    if (bad) {
        remove(tmp); free(tmp); manifest_free(&m);
        printf("JOIN FAIL\n");
        return 1;
    }
    remove(argv[3]); /* Windows rename does not replace an existing file */
    if (rename(tmp, argv[3]) != 0) {
        remove(tmp); free(tmp); manifest_free(&m);
        die("rename failed", argv[3]);
    }
    printf("joined %u parts (%llu bytes) -> %s in %.3f ms | hashes OK\n",
           m.n_parts, (unsigned long long)m.orig_size, argv[3], (t1 - t0) * 1e3);
    printf("JOIN PASS\n");
    free(tmp); manifest_free(&m);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: xeno_split split|verify|join ...\n");
        return 1;
    }
    if (!strcmp(argv[1], "split")) return cmd_split(argc, argv);
    if (!strcmp(argv[1], "verify")) return cmd_verify(argc, argv);
    if (!strcmp(argv[1], "join")) return cmd_join(argc, argv);
    die("unknown command", argv[1]);
    return 1;
}
