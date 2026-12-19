// xeno_bundle - self-verifying multi-file archive with random access.
//
// One file holds N entries, each compressed with the XN27 auto-router (or
// stored raw when compression would grow it), with its own SHA-256 of the
// stored bytes and of the decoded bytes.  Extract reads only the selected
// entry's payload - through file mappings (archive read-only, output
// read-write), so the payload is never materialised in the heap; verify
// reports per entry which one is damaged.  The entry table is fully validated on open (bounds, quotas, monotone non-overlapping
// payloads) so hostile archives are rejected before any large allocation.
//
//   xeno_bundle pack   <archive> <file> [file...]
//   xeno_bundle list   <archive>
//   xeno_bundle verify <archive>
//   xeno_bundle extract <archive> <name|index> <out>
//
// Format (little-endian):
//   header 32 B : "XNB1" | u32 version=1 | u32 n_entries | u32 flags |
//                 u64 table_bytes | u64 reserved
//   entry (table_bytes total): u32 name_len | u32 mode (0 raw, 1 xn27) |
//                 u64 raw_size | u64 stored_off | u64 stored_size |
//                 u8 sha_raw[32] | u8 sha_stored[32] | name[name_len]
// Limits: <= 65536 entries, each raw entry <= 1 GiB, table <= 64 MiB,
// payloads strictly monotone after the table; pack holds the inputs in RAM.
#define _POSIX_C_SOURCE 200809L /* clock_gettime under -std=c11 on glibc */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#include "../core/xeno_core.h"
#include "../tests/sha256mini.h"

#define BND_MAGIC "XNB1"
#define BND_HDR 32
#define BND_FIXED 96
#define BND_MAX_ENTRIES 1024u
#define BND_MAX_NAME 255u
#define BND_MAX_TABLE (64ULL << 20)
#define BND_MAX_RAW (1ULL << 30)
#define BND_MAX_STORED (1ULL << 30)

typedef struct {
    char name[BND_MAX_NAME + 1];
    uint32_t name_len;
    uint32_t mode;
    uint64_t raw_size, stored_off, stored_size;
    uint8_t sha_raw[32], sha_stored[32];
} BndEnt;

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static void die(const char *msg, const char *arg) {
    if (arg) fprintf(stderr, "xeno_bundle: %s: %s\n", msg, arg);
    else fprintf(stderr, "xeno_bundle: %s\n", msg);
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
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) v |= (uint32_t)p[i] << (8 * i);
    return v;
}
static uint64_t get_u64(const uint8_t *p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; i++) v |= (uint64_t)p[i] << (8 * i);
    return v;
}
static uint64_t fsize_of(FILE *f) {
#ifdef _WIN32
    _fseeki64(f, 0, SEEK_END);
    return (uint64_t)_ftelli64(f);
#else
    fseeko(f, 0, SEEK_END);
    return (uint64_t)ftello(f);
#endif
}
static void fseek_to(FILE *f, uint64_t off) {
#ifdef _WIN32
    if (_fseeki64(f, (long long)off, SEEK_SET) != 0) die("seek failed", NULL);
#else
    if (fseeko(f, (off_t)off, SEEK_SET) != 0) die("seek failed", NULL);
#endif
}
static void sha256_buf(const uint8_t *p, size_t n, uint8_t out[32]) {
    sha256_ctx c;
    sha256_init(&c);
    if (n) sha256_update(&c, p, n);
    sha256_final(&c, out);
}
static const char *mode_name(uint32_t m) { return m == 1 ? "xn27" : "raw"; }

// Validate header + table + monotone payload bounds. Returns 0 on reject.
static int parse_archive(const char *path, BndEnt **ents, uint32_t *n_out,
                         uint64_t *arch_size) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    uint64_t fsz = fsize_of(f);
    if (fsz < BND_HDR) { fclose(f); return 0; }
    uint8_t h[BND_HDR];
    fseek_to(f, 0);
    if (fread(h, 1, BND_HDR, f) != BND_HDR) { fclose(f); return 0; }
    if (memcmp(h, BND_MAGIC, 4) != 0 || get_u32(h + 4) != 1) { fclose(f); return 0; }
    uint32_t n = get_u32(h + 8);
    uint32_t flags = get_u32(h + 12);
    uint64_t table_bytes = get_u64(h + 16);
    if (flags != 0 || n == 0 || n > BND_MAX_ENTRIES) { fclose(f); return 0; }
    if (table_bytes < (uint64_t)n * BND_FIXED) { fclose(f); return 0; }
    if (table_bytes > BND_MAX_TABLE || table_bytes > fsz - BND_HDR) { fclose(f); return 0; }
    uint8_t *tab = xmalloc((size_t)table_bytes);
    if (table_bytes && fread(tab, 1, (size_t)table_bytes, f) != (size_t)table_bytes) {
        free(tab); fclose(f); return 0;
    }
    fclose(f);
    uint64_t table_end = BND_HDR + table_bytes;
    if (table_end < BND_HDR) { free(tab); return 0; }
    BndEnt *e = calloc(n, sizeof *e);
    if (!e) die("out of memory", NULL);
    size_t pos = 0;
    uint64_t prev_end = table_end;
    int ok = 1;
    for (uint32_t i = 0; i < n && ok; i++) {
        if (table_bytes - pos < BND_FIXED) { ok = 0; break; }
        const uint8_t *r = tab + pos;
        uint32_t nl = get_u32(r);
        e[i].name_len = nl;
        e[i].mode = get_u32(r + 4);
        e[i].raw_size = get_u64(r + 8);
        e[i].stored_off = get_u64(r + 16);
        e[i].stored_size = get_u64(r + 24);
        memcpy(e[i].sha_raw, r + 32, 32);
        memcpy(e[i].sha_stored, r + 64, 32);
        pos += BND_FIXED;
        if (nl == 0 || nl > BND_MAX_NAME || nl > table_bytes - pos) { ok = 0; break; }
        memcpy(e[i].name, tab + pos, nl);
        e[i].name[nl] = 0;
        pos += nl;
        if (memchr(e[i].name, 0, nl) || memchr(e[i].name, '/', nl) || memchr(e[i].name, '\\', nl))
            ok = 0;
        if (i && strcmp(e[i].name, e[i - 1].name) == 0) { /* dup checked below */ }
        if (e[i].mode > 1) ok = 0;
        if (e[i].raw_size > BND_MAX_RAW || e[i].stored_size > BND_MAX_STORED) ok = 0;
        if (e[i].mode == 0 && e[i].stored_size != e[i].raw_size) ok = 0;
        if (e[i].mode == 1) {
            if (e[i].stored_size < 9 || e[i].raw_size == 0 ||
                e[i].stored_size > e[i].raw_size * 2 + 65536) ok = 0;
        }
        if (e[i].stored_off < prev_end || e[i].stored_off > fsz ||
            e[i].stored_size > fsz - e[i].stored_off) ok = 0;
        else prev_end = e[i].stored_off + e[i].stored_size;
    }
    if (ok && pos != table_bytes) ok = 0;
    if (ok) {
        for (uint32_t i = 0; i < n && ok; i++)
            for (uint32_t j = i + 1; j < n; j++)
                if (!strcmp(e[i].name, e[j].name)) { ok = 0; break; }
    }
    free(tab);
    if (!ok) { free(e); return 0; }
    *ents = e;
    *n_out = n;
    if (arch_size) *arch_size = fsz;
    return 1;
}

static uint8_t *read_region(FILE *f, uint64_t off, uint64_t len) {
    if (len > (uint64_t)SIZE_MAX) die("region too large", NULL);
    uint8_t *buf = xmalloc((size_t)len);
    fseek_to(f, off);
    if (len && fread(buf, 1, (size_t)len, f) != (size_t)len) die("short read", NULL);
    return buf;
}

// ---- file mapping: extraction never materialises an entry in the heap ----
typedef struct {
#ifdef _WIN32
    HANDLE fh, mh;
#else
    int fd;
#endif
    uint8_t *base;
    uint64_t size;
} FileMap;

// writable=0 maps an existing file read-only (size comes from the file);
// writable=1 creates/truncates it to `size` and maps it read-write.
static int filemap_open(const char *path, int writable, uint64_t size, FileMap *m) {
    m->base = NULL;
    m->size = 0;
#ifdef _WIN32
    m->fh = m->mh = INVALID_HANDLE_VALUE;
    HANDLE fh = CreateFileA(path, writable ? (GENERIC_READ | GENERIC_WRITE) : GENERIC_READ,
                            FILE_SHARE_READ, NULL, writable ? CREATE_ALWAYS : OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL, NULL);
    if (fh == INVALID_HANDLE_VALUE) return 0;
    if (!writable) {
        LARGE_INTEGER sz;
        if (!GetFileSizeEx(fh, &sz) || (uint64_t)sz.QuadPart > (uint64_t)SIZE_MAX) {
            CloseHandle(fh);
            return 0;
        }
        size = (uint64_t)sz.QuadPart;
    } else if (size) {
        LARGE_INTEGER p;
        p.QuadPart = (LONGLONG)size;
        if (!SetFilePointerEx(fh, p, NULL, FILE_BEGIN) || !SetEndOfFile(fh)) {
            CloseHandle(fh);
            return 0;
        }
    }
    if (size == 0) { m->fh = fh; return 1; } /* empty file: nothing to map */
    HANDLE mh = CreateFileMappingA(fh, NULL, writable ? PAGE_READWRITE : PAGE_READONLY, 0, 0, NULL);
    if (!mh) { CloseHandle(fh); return 0; }
    void *view = MapViewOfFile(mh, writable ? FILE_MAP_WRITE : FILE_MAP_READ, 0, 0, (SIZE_T)size);
    if (!view) { CloseHandle(mh); CloseHandle(fh); return 0; }
    m->fh = fh; m->mh = mh; m->base = (uint8_t *)view; m->size = size;
    return 1;
#else
    m->fd = -1;
    int fd = open(path, writable ? (O_RDWR | O_CREAT | O_TRUNC) : O_RDONLY, 0644);
    if (fd < 0) return 0;
    if (writable) {
        if (size && ftruncate(fd, (off_t)size) != 0) { close(fd); return 0; }
    } else {
        struct stat st;
        if (fstat(fd, &st) != 0 || (uint64_t)st.st_size > (uint64_t)SIZE_MAX) { close(fd); return 0; }
        size = (uint64_t)st.st_size;
    }
    if (size) {
        void *view = mmap(NULL, (size_t)size, writable ? (PROT_READ | PROT_WRITE) : PROT_READ,
                         writable ? MAP_SHARED : MAP_PRIVATE, fd, 0);
        if (view == MAP_FAILED) { close(fd); return 0; }
        m->base = (uint8_t *)view;
    }
    m->fd = fd;
    m->size = size;
    return 1;
#endif
}

static void filemap_close(FileMap *m, int writable) {
#ifdef _WIN32
    if (m->base) {
        if (writable) FlushViewOfFile(m->base, 0);
        UnmapViewOfFile(m->base);
    }
    if (m->mh != INVALID_HANDLE_VALUE) CloseHandle(m->mh);
    if (m->fh != INVALID_HANDLE_VALUE) CloseHandle(m->fh);
#else
    if (m->base) {
        if (writable && msync(m->base, (size_t)m->size, MS_SYNC) != 0) die("msync failed", NULL);
        munmap(m->base, (size_t)m->size);
    }
    if (m->fd >= 0) close(m->fd);
#endif
    m->base = NULL;
    m->size = 0;
}


// Decode one entry from the archive; returns malloc'd raw bytes (caller frees)
// or NULL with a printed reason. Sets *ok_raw, *ok_stored.
static uint8_t *load_entry(const char *archive, const BndEnt *e,
                           int *ok_stored, int *ok_raw) {
    *ok_stored = *ok_raw = 0;
    FILE *f = fopen(archive, "rb");
    if (!f) { fprintf(stderr, "xeno_bundle: cannot open archive\n"); return NULL; }
    uint8_t *stored = read_region(f, e->stored_off, e->stored_size);
    fclose(f);
    uint8_t hs[32];
    sha256_buf(stored, (size_t)e->stored_size, hs);
    *ok_stored = memcmp(hs, e->sha_stored, 32) == 0;
    if (!*ok_stored) { free(stored); return NULL; }
    uint8_t *raw = NULL;
    if (e->mode == 0) {
        raw = stored; /* transfer ownership */
    } else {
        if (e->raw_size > (uint64_t)SIZE_MAX) { free(stored); return NULL; }
        raw = xmalloc((size_t)e->raw_size);
        size_t got = xeno_decompress_auto(stored, (size_t)e->stored_size, raw);
        free(stored);
        if (got != (size_t)e->raw_size) { free(raw); return NULL; }
    }
    uint8_t hr[32];
    sha256_buf(raw, (size_t)e->raw_size, hr);
    *ok_raw = memcmp(hr, e->sha_raw, 32) == 0;
    if (!*ok_raw) { free(raw); return NULL; }
    return raw;
}

static int cmd_pack(int argc, char **argv) {
    if (argc < 4) die("usage: xeno_bundle pack <archive> <file> [file...]", NULL);
    const char *archive = argv[2];
    uint32_t n = (uint32_t)(argc - 3);
    if (n > BND_MAX_ENTRIES) die("too many entries", NULL);
    BndEnt *ents = calloc(n, sizeof *ents);
    uint8_t **stored = calloc(n, sizeof *stored);
    uint8_t **raws = calloc(n, sizeof *raws);
    if (!ents || !stored || !raws) die("out of memory", NULL);
    uint64_t table_bytes = 0;
    double t0 = now_s();
    for (uint32_t i = 0; i < n; i++) {
        const char *p = argv[3 + i];
        const char *base = p;
        for (const char *q = p; *q; q++)
            if (*q == '/' || *q == '\\') base = q + 1;
        size_t nl = strlen(base);
        if (nl == 0 || nl > BND_MAX_NAME || strchr(base, '/') || strchr(base, '\\'))
            die("bad entry name", p);
        for (uint32_t j = 0; j < i; j++)
            if (!strcmp(ents[j].name, base)) die("duplicate entry name", base);
        FILE *f = fopen(p, "rb");
        if (!f) die("cannot open", p);
        uint64_t fsz = fsize_of(f);
        if (fsz > BND_MAX_RAW) die("entry exceeds 1 GiB quota", p);
        uint8_t *in = xmalloc((size_t)fsz);
        fseek_to(f, 0);
        if (fsz && fread(in, 1, (size_t)fsz, f) != (size_t)fsz) die("read failed", p);
        fclose(f);
        BndEnt *e = &ents[i];
        memcpy(e->name, base, nl);
        e->name[nl] = 0;
        e->name_len = (uint32_t)nl;
        e->raw_size = fsz;
        raws[i] = in;
        sha256_buf(in, (size_t)fsz, e->sha_raw);
        if (fsz == 0) {
            e->mode = 0;
            e->stored_size = 0;
            stored[i] = xmalloc(1);
            memcpy(e->sha_stored, e->sha_raw, 32);
        } else {
            uint8_t *comp = xmalloc((size_t)fsz * 2 + 65536);
            uint8_t mode = 0;
            size_t cs = xeno_compress_auto(in, (size_t)fsz, comp, &mode);
            if (mode != 0 && cs < (size_t)fsz) {
                e->mode = 1;
                e->stored_size = cs;
                stored[i] = comp;
                sha256_buf(comp, cs, e->sha_stored);
            } else {
                e->mode = 0;
                e->stored_size = fsz;
                stored[i] = malloc((size_t)fsz);
                if (!stored[i]) die("out of memory", NULL);
                memcpy(stored[i], in, (size_t)fsz);
                memcpy(e->sha_stored, e->sha_raw, 32);
                free(comp);
            }
        }
        table_bytes += BND_FIXED + nl;
    }
    // Payloads start after header + table, monotone in table order.
    uint64_t off = BND_HDR + table_bytes;
    for (uint32_t i = 0; i < n; i++) {
        ents[i].stored_off = off;
        if (ents[i].stored_size > UINT64_MAX - off) die("archive too large", NULL);
        off += ents[i].stored_size;
    }
    FILE *f = fopen(archive, "wb");
    if (!f) die("cannot create", archive);
    uint8_t h[BND_HDR];
    memset(h, 0, BND_HDR);
    memcpy(h, BND_MAGIC, 4);
    put_u32(h + 4, 1);
    put_u32(h + 8, n);
    put_u64(h + 16, table_bytes);
    if (fwrite(h, 1, BND_HDR, f) != BND_HDR) die("write failed", archive);
    for (uint32_t i = 0; i < n; i++) {
        uint8_t r[BND_FIXED];
        put_u32(r, ents[i].name_len);
        put_u32(r + 4, ents[i].mode);
        put_u64(r + 8, ents[i].raw_size);
        put_u64(r + 16, ents[i].stored_off);
        put_u64(r + 24, ents[i].stored_size);
        memcpy(r + 32, ents[i].sha_raw, 32);
        memcpy(r + 64, ents[i].sha_stored, 32);
        if (fwrite(r, 1, BND_FIXED, f) != BND_FIXED ||
            fwrite(ents[i].name, 1, ents[i].name_len, f) != ents[i].name_len)
            die("write failed", archive);
    }
    uint64_t raw_total = 0, stored_total = 0;
    for (uint32_t i = 0; i < n; i++) {
        raw_total += ents[i].raw_size;
        stored_total += ents[i].stored_size;
        if (ents[i].stored_size &&
            fwrite(stored[i], 1, (size_t)ents[i].stored_size, f) != (size_t)ents[i].stored_size)
            die("write failed", archive);
        char hs[65];
        sha256_hex(ents[i].sha_stored, hs);
        printf("pack %s: raw=%llu stored=%llu (%.1f%%) mode=%s sha256_stored=%.16s...\n",
               ents[i].name, (unsigned long long)ents[i].raw_size,
               (unsigned long long)ents[i].stored_size,
               ents[i].raw_size ? 100.0 * (double)ents[i].stored_size / (double)ents[i].raw_size : 100.0,
               mode_name(ents[i].mode), hs);
    }
    if (fclose(f) != 0) die("close failed", archive);
    double t1 = now_s();
    printf("packed %u entries: raw=%llu stored=%llu (%.2f%%) table=%llu archive=%llu | %.3f ms\n",
           n, (unsigned long long)raw_total, (unsigned long long)stored_total,
           raw_total ? 100.0 * (double)stored_total / (double)raw_total : 0.0,
           (unsigned long long)table_bytes, (unsigned long long)off, (t1 - t0) * 1e3);
    for (uint32_t i = 0; i < n; i++) { free(stored[i]); free(raws[i]); }
    free(stored); free(raws); free(ents);
    printf("PACK PASS\n");
    return 0;
}

static int cmd_list(int argc, char **argv) {
    if (argc != 3) die("usage: xeno_bundle list <archive>", NULL);
    BndEnt *e = NULL;
    uint32_t n = 0;
    uint64_t fsz = 0;
    if (!parse_archive(argv[2], &e, &n, &fsz)) die("invalid archive", argv[2]);
    printf("archive %s: %u entries, size=%llu\n", argv[2], n, (unsigned long long)fsz);
    for (uint32_t i = 0; i < n; i++)
        printf("[%u] %s raw=%llu stored=%llu mode=%s off=%llu\n", i, e[i].name,
               (unsigned long long)e[i].raw_size, (unsigned long long)e[i].stored_size,
               mode_name(e[i].mode), (unsigned long long)e[i].stored_off);
    free(e);
    printf("LIST PASS\n");
    return 0;
}

static int cmd_verify(int argc, char **argv) {
    if (argc < 3 || argc > 4) die("usage: xeno_bundle verify <archive> [--stored-only]", NULL);
    int stored_only = (argc == 4 && !strcmp(argv[3], "--stored-only"));
    if (argc == 4 && !stored_only) die("unknown option", argv[3]);
    BndEnt *e = NULL;
    uint32_t n = 0;
    if (!parse_archive(argv[2], &e, &n, NULL)) die("invalid archive", argv[2]);
    uint32_t good = 0;
    for (uint32_t i = 0; i < n; i++) {
        int oks = 0, okr = 0;
        uint8_t *raw = NULL;
        if (stored_only) {
            FILE *f = fopen(argv[2], "rb");
            if (!f) die("cannot open", argv[2]);
            uint8_t *st = read_region(f, e[i].stored_off, e[i].stored_size);
            fclose(f);
            uint8_t hs[32];
            sha256_buf(st, (size_t)e[i].stored_size, hs);
            oks = memcmp(hs, e[i].sha_stored, 32) == 0;
            okr = oks;
            free(st);
        } else {
            raw = load_entry(argv[2], &e[i], &oks, &okr);
        }
        int all = oks && (stored_only ? 1 : okr);
        if (all) good++;
        printf("entry %u %s: mode=%s stored=%s%s%s%s\n", i, e[i].name, mode_name(e[i].mode),
               oks ? "OK" : "BAD",
               stored_only ? "" : (okr ? " raw=OK" : " raw=BAD"),
               all ? "" : " -> DAMAGED", all ? " -> VERIFIED" : "");
        free(raw);
    }
    printf("verify: %u/%u entries OK\n", good, n);
    free(e);
    if (good != n) { printf("VERIFY FAIL\n"); return 1; }
    printf("VERIFY PASS\n");
    return 0;
}

static int cmd_extract(int argc, char **argv) {
    if (argc != 5) die("usage: xeno_bundle extract <archive> <name|index> <out>", NULL);
    BndEnt *e = NULL;
    uint32_t n = 0;
    if (!parse_archive(argv[2], &e, &n, NULL)) die("invalid archive", argv[2]);
    int found = -1;
    for (uint32_t i = 0; i < n; i++)
        if (!strcmp(e[i].name, argv[3])) { found = (int)i; break; }
    if (found < 0) {
        char *end = NULL;
        unsigned long idx = strtoul(argv[3], &end, 10);
        if (end && *end == 0 && end != argv[3] && idx < n) found = (int)idx;
    }
    if (found < 0) { free(e); die("entry not found", argv[3]); }
    const BndEnt *ent = &e[found];
    double t0 = now_s();
    // Map the archive: the stored bytes are hashed and copied straight out of
    // the page cache, never into a heap buffer of stored_size.
    FileMap am;
    if (!filemap_open(argv[2], 0, 0, &am)) { free(e); die("cannot map archive", argv[2]); }
    if (ent->stored_off > am.size || ent->stored_size > am.size - ent->stored_off) {
        filemap_close(&am, 0);
        free(e);
        die("entry out of archive bounds", argv[3]);
    }
    const uint8_t *stored = am.base + ent->stored_off;
    uint8_t hs[32];
    sha256_buf(stored, (size_t)ent->stored_size, hs);
    if (memcmp(hs, ent->sha_stored, 32) != 0) {
        filemap_close(&am, 0);
        free(e);
        die("stored SHA-256 mismatch", argv[3]);
    }
    // Map the output too: a 1 GiB entry is decoded into the file, not the heap.
    FileMap om;
    if (!filemap_open(argv[4], 1, ent->raw_size, &om)) {
        filemap_close(&am, 0);
        free(e);
        die("cannot create", argv[4]);
    }
    int ok;
    if (ent->mode == 0) {
        // raw entry: stored == raw, a straight copy out of the mapping
        uint8_t hr[32];
        sha256_buf(stored, (size_t)ent->raw_size, hr);
        ok = memcmp(hr, ent->sha_raw, 32) == 0;
        if (ok && ent->raw_size) memcpy(om.base, stored, (size_t)ent->raw_size);
    } else {
        size_t got = xeno_decompress_auto(stored, (size_t)ent->stored_size, om.base);
        uint8_t hr[32];
        sha256_buf(om.base, (size_t)ent->raw_size, hr);
        ok = got == (size_t)ent->raw_size && memcmp(hr, ent->sha_raw, 32) == 0;
    }
    filemap_close(&am, 0);
    filemap_close(&om, 1);
    if (!ok) {
        remove(argv[4]);
        int compressed = ent->mode == 1;
        free(e);
        die(compressed ? "decoded SHA-256 mismatch" : "stored SHA-256 mismatch", argv[3]);
    }
    double t1 = now_s();
    printf("extracted %s (%llu bytes, mode=%s) -> %s | mmap, no payload heap buffer | %.3f ms\n",
           ent->name, (unsigned long long)ent->raw_size, mode_name(ent->mode), argv[4],
           (t1 - t0) * 1e3);
    free(e);
    printf("EXTRACT PASS\n");
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: xeno_bundle pack|list|verify|extract ...\n");
        return 1;
    }
    if (!strcmp(argv[1], "pack")) return cmd_pack(argc, argv);
    if (!strcmp(argv[1], "list")) return cmd_list(argc, argv);
    if (!strcmp(argv[1], "verify")) return cmd_verify(argc, argv);
    if (!strcmp(argv[1], "extract")) return cmd_extract(argc, argv);
    die("unknown command", argv[1]);
    return 1;
}
