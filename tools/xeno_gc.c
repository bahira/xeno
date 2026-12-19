// xeno_gc - garbage collector for xeno_cdc content stores (XCM1 manifests).
//
// xeno_cdc keeps every chunk ever added in a flat store; without collection a
// long-lived store grows without bound.  gc reads one or more XCM1 manifests,
// marks every chunk hash they reference, scans the store directory, and
// reports (dry-run default) or deletes (--delete) chunk files that no manifest
// references.  Entries whose names are not 64 lowercase hex chars and
// subdirectories are never touched.  If any manifest is invalid the command
// aborts before scanning or deleting anything.  The directory snapshot is
// taken serially (readdir is not thread-safe) and the stat + mark lookup runs
// in parallel with OpenMP when built with it; the result is identical either
// way.  There is deliberately no on-disk store index: a drifting index would
// let gc delete live chunks, while the directory itself is always truthful.
//
//   xeno_gc [--delete] <store_dir> <manifest> [<manifest>...]
//
// Limits match xeno_cdc: n_chunks <= 1048576, orig_size <= 1 TiB, manifest
// size == 60 + 32*n_chunks.
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <dirent.h>
#include <sys/stat.h>

#define GC_HDR 60
#define GC_MAX_CHUNKS (1u << 20)
#define GC_MAX_ORIG (1ULL << 40)
#define GC_MAX_CHUNK 65536u
#define GC_MAX_MANIFEST ((uint64_t)GC_HDR + (uint64_t)GC_MAX_CHUNKS * 32)

static void die(const char *msg, const char *arg) {
    if (arg) fprintf(stderr, "xeno_gc: %s: %s\n", msg, arg);
    else fprintf(stderr, "xeno_gc: %s\n", msg);
    exit(1);
}
static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) die("out of memory", NULL);
    return p;
}
static void *xrealloc(void *p, size_t n) {
    void *q = realloc(p, n ? n : 1);
    if (!q) die("out of memory", NULL);
    return q;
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
static void hex64(const uint8_t d[32], char out[65]) {
    static const char hx[] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) {
        out[i * 2] = hx[d[i] >> 4];
        out[i * 2 + 1] = hx[d[i] & 15];
    }
    out[64] = 0;
}

typedef struct { char (*v)[65]; size_t n, cap; } HashVec;
static void hv_push(HashVec *hv, const char *hex) {
    if (hv->n == hv->cap) {
        hv->cap = hv->cap ? hv->cap * 2 : 128;
        hv->v = xrealloc(hv->v, hv->cap * sizeof *hv->v);
    }
    memcpy(hv->v[hv->n], hex, 65);
    hv->n++;
}
static int cmp_hash(const void *a, const void *b) {
    return strcmp((const char *)a, (const char *)b);
}

static void load_manifest(const char *path, HashVec *hv) {
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open manifest", path);
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); die("seek failed", path); }
    long fl = ftell(f);
    if (fl < 0) { fclose(f); die("tell failed", path); }
    if ((uint64_t)fl < GC_HDR) { fclose(f); die("manifest too short", path); }
    if ((uint64_t)fl > GC_MAX_MANIFEST) { fclose(f); die("manifest exceeds size limit", path); }
    uint64_t fsz = (uint64_t)fl;
    rewind(f);
    uint8_t *buf = xmalloc((size_t)fsz);
    if (fread(buf, 1, (size_t)fsz, f) != (size_t)fsz) {
        fclose(f); free(buf); die("short read", path);
    }
    fclose(f);
    if (memcmp(buf, "XCM1", 4) != 0 || get_u32(buf + 4) != 1 ||
        get_u32(buf + 8) != 0 || get_u32(buf + 16) != 0) {
        free(buf); die("invalid manifest header", path);
    }
    uint32_t n = get_u32(buf + 12);
    uint64_t orig = get_u64(buf + 20);
    if (n > GC_MAX_CHUNKS || orig > GC_MAX_ORIG) {
        free(buf); die("manifest limits exceeded", path);
    }
    if (fsz != (uint64_t)GC_HDR + (uint64_t)n * 32) {
        free(buf); die("manifest size/count mismatch", path);
    }
    if ((orig == 0) != (n == 0)) {
        free(buf); die("manifest orig/chunk count inconsistent", path);
    }
    if (orig < (uint64_t)n || orig > (uint64_t)n * GC_MAX_CHUNK) {
        free(buf); die("manifest orig size out of chunk bounds", path);
    }
    for (uint32_t i = 0; i < n; i++) {
        char hex[65];
        hex64(buf + GC_HDR + (size_t)i * 32, hex);
        hv_push(hv, hex);
    }
    free(buf);
}

static int is_hex64(const char *s) {
    for (int i = 0; i < 64; i++) {
        char c = s[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return 0;
    }
    return s[64] == '\0';
}

typedef struct { char name[65]; uint64_t size; } Unref;
static int cmp_unref(const void *a, const void *b) {
    return strcmp(((const Unref *)a)->name, ((const Unref *)b)->name);
}

int main(int argc, char **argv) {
    int del = 0, npos = 0, json = 0;
    char **pos = xmalloc((size_t)argc * sizeof *pos);
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--delete")) { del = 1; continue; }
        if (!strcmp(argv[i], "--json")) { json = 1; continue; }
        if (!strncmp(argv[i], "--", 2)) die("unknown option", argv[i]);
        pos[npos++] = argv[i];
    }
    if (npos < 2) {
        fprintf(stderr, "usage: xeno_gc [--delete] [--json] <store_dir> <manifest> [<manifest>...]\n");
        return 1;
    }
    const char *store = pos[0];
    HashVec refs;
    memset(&refs, 0, sizeof refs);
    for (int i = 1; i < npos; i++) load_manifest(pos[i], &refs);
    if (refs.n > 1) qsort(refs.v, refs.n, sizeof *refs.v, cmp_hash);
    if (refs.n) {
        size_t w = 1;
        for (size_t i = 1; i < refs.n; i++)
            if (strcmp(refs.v[i], refs.v[w - 1]) != 0) {
                if (w != i) memcpy(refs.v[w], refs.v[i], 65);
                w++;
            }
        refs.n = w;
    }
    DIR *dp = opendir(store);
    if (!dp) die("cannot open store directory", store);
    struct dirent *de;
    size_t slen = strlen(store);
    /* readdir is not thread-safe: snapshot the names serially, then do the
       stat + mark lookup in parallel - the scan is the only heavy work. */
    char **names = NULL;
    size_t n_names = 0, cap_names = 0;
    while ((de = readdir(dp)) != NULL) {
        const char *name = de->d_name;
        if (!strcmp(name, ".") || !strcmp(name, "..")) continue;
        if (n_names == cap_names) {
            cap_names = cap_names ? cap_names * 2 : 256;
            names = xrealloc(names, cap_names * sizeof *names);
        }
        names[n_names] = xmalloc(strlen(name) + 1);
        strcpy(names[n_names], name);
        n_names++;
    }
    closedir(dp);
    uint64_t n_chunks = 0, bytes_chunks = 0, n_other = 0;
    Unref *un = NULL;
    size_t n_un = 0, cap_un = 0;
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        uint64_t l_chunks = 0, l_bytes = 0, l_other = 0;
        Unref *l_un = NULL;
        size_t l_n = 0, l_cap = 0;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 64)
#endif
        for (size_t i = 0; i < n_names; i++) {
            const char *name = names[i];
            char *path = xmalloc(slen + strlen(name) + 2);
            sprintf(path, "%s/%s", store, name);
            struct stat st;
            if (stat(path, &st) != 0) { free(path); die("stat failed on store entry", name); }
            free(path);
            if (S_ISDIR(st.st_mode) || !is_hex64(name)) { l_other++; continue; }
            l_chunks++;
            l_bytes += (uint64_t)st.st_size;
            if (!bsearch(name, refs.v, refs.n, sizeof *refs.v, cmp_hash)) {
                if (l_n == l_cap) {
                    l_cap = l_cap ? l_cap * 2 : 32;
                    l_un = xrealloc(l_un, l_cap * sizeof *l_un);
                }
                memcpy(l_un[l_n].name, name, 65);
                l_un[l_n].size = (uint64_t)st.st_size;
                l_n++;
            }
        }
#ifdef _OPENMP
#pragma omp critical
#endif
        {
            n_chunks += l_chunks;
            bytes_chunks += l_bytes;
            n_other += l_other;
            if (l_n) {
                while (n_un + l_n > cap_un) {
                    cap_un = cap_un ? cap_un * 2 : 32;
                    un = xrealloc(un, cap_un * sizeof *un);
                }
                memcpy(un + n_un, l_un, l_n * sizeof *l_un);
                n_un += l_n;
            }
        }
        free(l_un);
    }
    for (size_t i = 0; i < n_names; i++) free(names[i]);
    free(names);
    if (n_un > 1) qsort(un, n_un, sizeof *un, cmp_unref);
    uint64_t bytes_un = 0;
    for (size_t i = 0; i < n_un; i++) bytes_un += un[i].size;
    if (!del) {
        if (json) {
            printf("{\"tool\":\"gc\",\"delete\":false,\"referenced\":%zu,\"manifests\":%d,"
                   "\"chunks\":%llu,\"chunk_bytes\":%llu,\"other\":%llu,"
                   "\"unreferenced\":%zu,\"unreferenced_bytes\":%llu}\n",
                   refs.n, npos - 1, (unsigned long long)n_chunks,
                   (unsigned long long)bytes_chunks, (unsigned long long)n_other,
                   n_un, (unsigned long long)bytes_un);
        } else {
            printf("gc: %zu referenced hash(es) from %d manifest(s); store %llu chunks (%llu bytes), other entries %llu; unreferenced %zu (%llu bytes) [dry-run]\n",
                   refs.n, npos - 1, (unsigned long long)n_chunks,
                   (unsigned long long)bytes_chunks, (unsigned long long)n_other,
                   n_un, (unsigned long long)bytes_un);
            for (size_t i = 0; i < n_un && i < 8; i++)
                printf("  unreferenced %s (%llu bytes)\n", un[i].name,
                       (unsigned long long)un[i].size);
            if (n_un > 8) printf("  ... %zu more unreferenced\n", n_un - 8);
        }
        printf("GC PASS\n");
    } else {
        for (size_t i = 0; i < n_un; i++) {
            char *path = xmalloc(slen + 66);
            sprintf(path, "%s/%s", store, un[i].name);
            if (remove(path) != 0) { free(path); die("cannot remove chunk", un[i].name); }
            free(path);
        }
        if (json) {
            printf("{\"tool\":\"gc\",\"delete\":true,\"referenced\":%zu,\"manifests\":%d,"
                   "\"chunks\":%llu,\"chunk_bytes\":%llu,\"other\":%llu,"
                   "\"removed\":%zu,\"removed_bytes\":%llu}\n",
                   refs.n, npos - 1, (unsigned long long)n_chunks,
                   (unsigned long long)bytes_chunks, (unsigned long long)n_other,
                   n_un, (unsigned long long)bytes_un);
        } else {
            printf("gc: %zu referenced hash(es) from %d manifest(s); store %llu chunks (%llu bytes), other entries %llu; removed %zu unreferenced (%llu bytes)\n",
                   refs.n, npos - 1, (unsigned long long)n_chunks,
                   (unsigned long long)bytes_chunks, (unsigned long long)n_other,
                   n_un, (unsigned long long)bytes_un);
        }
        printf("DELETE PASS\n");
    }
    free(un); free(pos); free(refs.v);
    return 0;
}
