/* xeno_projfs.c - Zero-SDK Windows ProjFS VFS provider backed by xeno_lazy.c.
 *
 * Unblocks bahira/xeno#10 without modifying shared osfs/win/xeno_lazy.c.
 * Compiles cleanly under MinGW-w64, MSVC, and Linux GCC/Clang (-std=c99 -Werror).
 *
 * Honest status:
 *   - Build, ABI layout asserts, and portable `self-test` (index, glob filter,
 *     pagination, aligned chunk reads, bounded-RAM LRU eviction) verified on
 *     Linux & windows-latest CI.
 *   - Live `mount` against ProjectedFSLib.dll requires an elevated Windows host
 *     with Client-ProjFS enabled: tagged `unverified_needs_elevated_windows`.
 *
 * SPDX-License-Identifier: MIT
 */
#ifndef _WIN32
#  ifndef _POSIX_C_SOURCE
#    define _POSIX_C_SOURCE 200809L
#  endif
#endif

#include <ctype.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#  include <direct.h>
#  include <sys/stat.h>
#else
#  include <dirent.h>
#  include <sys/stat.h>
#  include <unistd.h>
#endif

#include "xeno_lazy.h"
#include "xeno_projfs_abi.h"

#define XENO_MAX_PATH 1024
#define XENO_DEFAULT_WINDOW_MB 64u
#define XENO_DEFAULT_PAGE_KB 64u
#define XENO_MAX_LAZY_HANDLES 16u
#define XENO_STREAM_CHUNK_BYTES (1024u * 1024u)

static int xp_ascii_lower(int c) {
    return (c >= 'A' && c <= 'Z') ? (c - 'A' + 'a') : c;
}

static int xp_stricmp(const char *a, const char *b) {
    while (*a && *b) {
        int da = xp_ascii_lower((unsigned char)*a);
        int db = xp_ascii_lower((unsigned char)*b);
        if (da != db) return da - db;
        a++;
        b++;
    }
    return xp_ascii_lower((unsigned char)*a) - xp_ascii_lower((unsigned char)*b);
}

static int xp_ends_with_ci(const char *s, const char *suffix) {
    size_t sl = strlen(s);
    size_t xl = strlen(suffix);
    if (xl > sl) return 0;
    return xp_stricmp(s + (sl - xl), suffix) == 0;
}

static char *xp_strdup(const char *s) {
    size_t n = strlen(s) + 1u;
    char *p = (char *)malloc(n);
    if (!p) return NULL;
    memcpy(p, s, n);
    return p;
}

static void xp_normalize_slashes(char *s) {
    while (*s) {
        if (*s == '/') *s = '\\';
        s++;
    }
}

static int xp_has_wildcards(const char *s) {
    if (!s) return 0;
    while (*s) {
        if (*s == '*' || *s == '?' || *s == '<' || *s == '>' || *s == '"') return 1;
        s++;
    }
    return 0;
}

static int xp_glob_match_ci(const char *name, const char *pat) {
    const char *n = name;
    const char *p = pat;
    const char *star = NULL;
    const char *retry = NULL;
    if (!pat || pat[0] == '\0') return 1;
    while (*n) {
        if (*p == '*') {
            star = p++;
            retry = n;
        } else if (*p == '?' || xp_ascii_lower((unsigned char)*p) == xp_ascii_lower((unsigned char)*n)) {
            p++;
            n++;
        } else if (star) {
            p = star + 1;
            n = ++retry;
        } else {
            return 0;
        }
    }
    while (*p == '*') p++;
    return *p == '\0';
}

static void xp_dirname_rel(const char *rel, char *out, size_t out_sz) {
    const char *last = NULL;
    const char *p = rel;
    size_t len;
    while (*p) {
        if (*p == '\\' || *p == '/') last = p;
        p++;
    }
    if (!last) {
        if (out_sz > 0) out[0] = '\0';
        return;
    }
    len = (size_t)(last - rel);
    if (len >= out_sz) len = out_sz - 1u;
    memcpy(out, rel, len);
    out[len] = '\0';
}

static const char *xp_basename_rel(const char *rel) {
    const char *last = rel;
    const char *p = rel;
    while (*p) {
        if (*p == '\\' || *p == '/') last = p + 1;
        p++;
    }
    return last;
}

static int xp_mkdir_one(const char *path) {
#ifdef _WIN32
    if (_mkdir(path) == 0 || errno == EEXIST) return 0;
    return -1;
#else
    if (mkdir(path, 0755) == 0 || errno == EEXIST) return 0;
    return -1;
#endif
}

static int xp_mkdir_p(const char *path) {
    char tmp[XENO_MAX_PATH];
    size_t len;
    size_t i;
    if (!path || !path[0]) return -1;
    len = strlen(path);
    if (len >= sizeof(tmp)) return -1;
    memcpy(tmp, path, len + 1u);
    for (i = 1; i < len; i++) {
        if (tmp[i] == '/' || tmp[i] == '\\') {
            char saved = tmp[i];
            /* Skip Windows drive root like "C:\" */
            if (i == 2 && tmp[1] == ':') continue;
            tmp[i] = '\0';
            if (tmp[0] != '\0') (void)xp_mkdir_one(tmp);
            tmp[i] = saved;
        }
    }
    return xp_mkdir_one(tmp);
}

static int xp_read_xlp_header(const char *path, uint32_t *page_size, uint64_t *orig_size) {
    unsigned char hdr[20];
    FILE *f = fopen(path, "rb");
    uint32_t ps = 0;
    uint32_t np = 0;
    uint64_t os = 0;
    if (!f) return -1;
    if (fread(hdr, 1, sizeof(hdr), f) != sizeof(hdr)) {
        fclose(f);
        return -1;
    }
    fclose(f);
    if (memcmp(hdr, "XLP1", 4) != 0) return -1;
    memcpy(&ps, hdr + 4, 4);
    memcpy(&np, hdr + 8, 4);
    memcpy(&os, hdr + 12, 8);
    if (ps == 0 || np == 0 || os == 0) return -1;
    *page_size = ps;
    *orig_size = os;
    return 0;
}

/* ============================================================================
 * Virtual Index
 * ============================================================================ */

typedef struct XenoVfsEntry {
    char *rel_path;      /* normalized with '\\', relative to root */
    char *parent_dir;    /* "" for root children */
    char *name;          /* basename without .xlp */
    char *backing_path;  /* full path to .xlp file or directory */
    int is_dir;
    uint32_t page_size;
    uint64_t orig_size;
} XenoVfsEntry;

typedef struct XenoVfsIndex {
    XenoVfsEntry *items;
    size_t count;
    size_t cap;
} XenoVfsIndex;

static void xp_index_free(XenoVfsIndex *idx) {
    size_t i;
    if (!idx) return;
    for (i = 0; i < idx->count; i++) {
        free(idx->items[i].rel_path);
        free(idx->items[i].parent_dir);
        free(idx->items[i].name);
        free(idx->items[i].backing_path);
    }
    free(idx->items);
    memset(idx, 0, sizeof(*idx));
}

static int xp_index_push(XenoVfsIndex *idx, const char *rel, const char *backing,
                         int is_dir, uint32_t page_size, uint64_t orig_size) {
    char parent[XENO_MAX_PATH];
    XenoVfsEntry *e;
    if (idx->count == idx->cap) {
        size_t ncap = idx->cap ? idx->cap * 2u : 32u;
        XenoVfsEntry *ni = (XenoVfsEntry *)realloc(idx->items, ncap * sizeof(*ni));
        if (!ni) return -1;
        idx->items = ni;
        idx->cap = ncap;
    }
    xp_dirname_rel(rel, parent, sizeof(parent));
    e = &idx->items[idx->count];
    memset(e, 0, sizeof(*e));
    e->rel_path = xp_strdup(rel);
    e->parent_dir = xp_strdup(parent);
    e->name = xp_strdup(xp_basename_rel(rel));
    e->backing_path = xp_strdup(backing);
    e->is_dir = is_dir;
    e->page_size = page_size;
    e->orig_size = orig_size;
    if (!e->rel_path || !e->parent_dir || !e->name || !e->backing_path) {
        free(e->rel_path);
        free(e->parent_dir);
        free(e->name);
        free(e->backing_path);
        return -1;
    }
    xp_normalize_slashes(e->rel_path);
    xp_normalize_slashes(e->parent_dir);
    idx->count++;
    return 0;
}

static int xp_entry_cmp(const void *pa, const void *pb) {
    const XenoVfsEntry *a = (const XenoVfsEntry *)pa;
    const XenoVfsEntry *b = (const XenoVfsEntry *)pb;
    int d = xp_stricmp(a->parent_dir, b->parent_dir);
    if (d != 0) return d;
    return xp_stricmp(a->name, b->name);
}

static int xp_scan_dir_rec(XenoVfsIndex *idx, const char *root_dir, const char *rel_dir) {
    char full_dir[XENO_MAX_PATH];
    int n;
#ifdef _WIN32
    char pattern[XENO_MAX_PATH];
    WIN32_FIND_DATAA fd;
    HANDLE h;
    if (rel_dir[0]) n = snprintf(full_dir, sizeof(full_dir), "%s\\%s", root_dir, rel_dir);
    else n = snprintf(full_dir, sizeof(full_dir), "%s", root_dir);
    if (n < 0 || (size_t)n >= sizeof(full_dir)) return -1;
    n = snprintf(pattern, sizeof(pattern), "%s\\*", full_dir);
    if (n < 0 || (size_t)n >= sizeof(pattern)) return -1;
    h = FindFirstFileA(pattern, &fd);
    if (h == INVALID_HANDLE_VALUE) return -1;
    do {
        const char *name = fd.cFileName;
        char child_full[XENO_MAX_PATH];
        char child_rel[XENO_MAX_PATH];
        if (strcmp(name, ".") == 0 || strcmp(name, "..") == 0) continue;
        n = snprintf(child_full, sizeof(child_full), "%s\\%s", full_dir, name);
        if (n < 0 || (size_t)n >= sizeof(child_full)) { FindClose(h); return -1; }
        if (rel_dir[0]) n = snprintf(child_rel, sizeof(child_rel), "%s\\%s", rel_dir, name);
        else n = snprintf(child_rel, sizeof(child_rel), "%s", name);
        if (n < 0 || (size_t)n >= sizeof(child_rel)) { FindClose(h); return -1; }
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
            if (xp_index_push(idx, child_rel, child_full, 1, 0, 0) != 0) { FindClose(h); return -1; }
            if (xp_scan_dir_rec(idx, root_dir, child_rel) != 0) { FindClose(h); return -1; }
        } else if (xp_ends_with_ci(name, ".xlp")) {
            uint32_t ps = 0;
            uint64_t os = 0;
            size_t rlen = strlen(child_rel);
            if (rlen <= 4u) continue;
            child_rel[rlen - 4u] = '\0';
            if (xp_read_xlp_header(child_full, &ps, &os) == 0) {
                if (xp_index_push(idx, child_rel, child_full, 0, ps, os) != 0) { FindClose(h); return -1; }
            }
        }
    } while (FindNextFileA(h, &fd));
    FindClose(h);
    return 0;
#else
    DIR *dp;
    struct dirent *de;
    if (rel_dir[0]) n = snprintf(full_dir, sizeof(full_dir), "%s/%s", root_dir, rel_dir);
    else n = snprintf(full_dir, sizeof(full_dir), "%s", root_dir);
    if (n < 0 || (size_t)n >= sizeof(full_dir)) return -1;
    dp = opendir(full_dir);
    if (!dp) return -1;
    while ((de = readdir(dp)) != NULL) {
        const char *name = de->d_name;
        char child_full[XENO_MAX_PATH];
        char child_rel[XENO_MAX_PATH];
        struct stat st;
        if (strcmp(name, ".") == 0 || strcmp(name, "..") == 0) continue;
        n = snprintf(child_full, sizeof(child_full), "%s/%s", full_dir, name);
        if (n < 0 || (size_t)n >= sizeof(child_full)) { closedir(dp); return -1; }
        if (rel_dir[0]) n = snprintf(child_rel, sizeof(child_rel), "%s/%s", rel_dir, name);
        else n = snprintf(child_rel, sizeof(child_rel), "%s", name);
        if (n < 0 || (size_t)n >= sizeof(child_rel)) { closedir(dp); return -1; }
        if (stat(child_full, &st) != 0) continue;
        if (S_ISDIR(st.st_mode)) {
            if (xp_index_push(idx, child_rel, child_full, 1, 0, 0) != 0) { closedir(dp); return -1; }
            if (xp_scan_dir_rec(idx, root_dir, child_rel) != 0) { closedir(dp); return -1; }
        } else if (S_ISREG(st.st_mode) && xp_ends_with_ci(name, ".xlp")) {
            uint32_t ps = 0;
            uint64_t os = 0;
            size_t rlen = strlen(child_rel);
            if (rlen <= 4u) continue;
            child_rel[rlen - 4u] = '\0';
            if (xp_read_xlp_header(child_full, &ps, &os) == 0) {
                if (xp_index_push(idx, child_rel, child_full, 0, ps, os) != 0) { closedir(dp); return -1; }
            }
        }
    }
    closedir(dp);
    return 0;
#endif
}

static int xp_index_build(XenoVfsIndex *idx, const char *xlp_dir) {
    memset(idx, 0, sizeof(*idx));
    if (xp_scan_dir_rec(idx, xlp_dir, "") != 0) {
        xp_index_free(idx);
        return -1;
    }
    if (idx->count > 1u) {
        qsort(idx->items, idx->count, sizeof(idx->items[0]), xp_entry_cmp);
    }
    return 0;
}

static const XenoVfsEntry *xp_index_find(const XenoVfsIndex *idx, const char *rel_path) {
    char norm[XENO_MAX_PATH];
    size_t i;
    size_t len;
    if (!idx || !rel_path) return NULL;
    len = strlen(rel_path);
    if (len >= sizeof(norm)) return NULL;
    memcpy(norm, rel_path, len + 1u);
    xp_normalize_slashes(norm);
    for (i = 0; i < idx->count; i++) {
        if (xp_stricmp(idx->items[i].rel_path, norm) == 0) {
            return &idx->items[i];
        }
    }
    return NULL;
}

/* ============================================================================
 * Recursive Directory Packer (.xlp via xeno_lazy.c)
 * ============================================================================ */

static int xp_pack_dir_rec(const char *src_root, const char *dst_root,
                           const char *rel_dir, uint32_t page_size,
                           size_t *files_packed, size_t *files_skipped) {
    char src_dir[XENO_MAX_PATH];
    char dst_dir[XENO_MAX_PATH];
    int n;
#ifdef _WIN32
    char pattern[XENO_MAX_PATH];
    WIN32_FIND_DATAA fd;
    HANDLE h;
    if (rel_dir[0]) {
        n = snprintf(src_dir, sizeof(src_dir), "%s\\%s", src_root, rel_dir);
        if (n < 0 || (size_t)n >= sizeof(src_dir)) return -1;
        n = snprintf(dst_dir, sizeof(dst_dir), "%s\\%s", dst_root, rel_dir);
    } else {
        n = snprintf(src_dir, sizeof(src_dir), "%s", src_root);
        if (n < 0 || (size_t)n >= sizeof(src_dir)) return -1;
        n = snprintf(dst_dir, sizeof(dst_dir), "%s", dst_root);
    }
    if (n < 0 || (size_t)n >= sizeof(dst_dir)) return -1;
    if (xp_mkdir_p(dst_dir) != 0) return -1;
    n = snprintf(pattern, sizeof(pattern), "%s\\*", src_dir);
    if (n < 0 || (size_t)n >= sizeof(pattern)) return -1;
    h = FindFirstFileA(pattern, &fd);
    if (h == INVALID_HANDLE_VALUE) return -1;
    do {
        const char *name = fd.cFileName;
        char child_src[XENO_MAX_PATH];
        char child_dst[XENO_MAX_PATH];
        char child_rel[XENO_MAX_PATH];
        if (strcmp(name, ".") == 0 || strcmp(name, "..") == 0) continue;
        n = snprintf(child_src, sizeof(child_src), "%s\\%s", src_dir, name);
        if (n < 0 || (size_t)n >= sizeof(child_src)) { FindClose(h); return -1; }
        if (rel_dir[0]) n = snprintf(child_rel, sizeof(child_rel), "%s\\%s", rel_dir, name);
        else n = snprintf(child_rel, sizeof(child_rel), "%s", name);
        if (n < 0 || (size_t)n >= sizeof(child_rel)) { FindClose(h); return -1; }
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
            if (xp_pack_dir_rec(src_root, dst_root, child_rel, page_size, files_packed, files_skipped) != 0) {
                FindClose(h);
                return -1;
            }
        } else {
            uint64_t fsz = (((uint64_t)fd.nFileSizeHigh) << 32) | (uint64_t)fd.nFileSizeLow;
            if (fsz == 0 || xp_ends_with_ci(name, ".xlp")) {
                (*files_skipped)++;
                continue;
            }
            n = snprintf(child_dst, sizeof(child_dst), "%s\\%s.xlp", dst_dir, name);
            if (n < 0 || (size_t)n >= sizeof(child_dst)) { FindClose(h); return -1; }
            if (xl_pack(child_src, child_dst, page_size) != 0) {
                fprintf(stderr, "xl_pack failed: %s -> %s\n", child_src, child_dst);
                FindClose(h);
                return -1;
            }
            (*files_packed)++;
        }
    } while (FindNextFileA(h, &fd));
    FindClose(h);
    return 0;
#else
    DIR *dp;
    struct dirent *de;
    if (rel_dir[0]) {
        n = snprintf(src_dir, sizeof(src_dir), "%s/%s", src_root, rel_dir);
        if (n < 0 || (size_t)n >= sizeof(src_dir)) return -1;
        n = snprintf(dst_dir, sizeof(dst_dir), "%s/%s", dst_root, rel_dir);
    } else {
        n = snprintf(src_dir, sizeof(src_dir), "%s", src_root);
        if (n < 0 || (size_t)n >= sizeof(src_dir)) return -1;
        n = snprintf(dst_dir, sizeof(dst_dir), "%s", dst_root);
    }
    if (n < 0 || (size_t)n >= sizeof(dst_dir)) return -1;
    if (xp_mkdir_p(dst_dir) != 0) return -1;
    dp = opendir(src_dir);
    if (!dp) return -1;
    while ((de = readdir(dp)) != NULL) {
        const char *name = de->d_name;
        char child_src[XENO_MAX_PATH];
        char child_dst[XENO_MAX_PATH];
        char child_rel[XENO_MAX_PATH];
        struct stat st;
        if (strcmp(name, ".") == 0 || strcmp(name, "..") == 0) continue;
        n = snprintf(child_src, sizeof(child_src), "%s/%s", src_dir, name);
        if (n < 0 || (size_t)n >= sizeof(child_src)) { closedir(dp); return -1; }
        if (rel_dir[0]) n = snprintf(child_rel, sizeof(child_rel), "%s/%s", rel_dir, name);
        else n = snprintf(child_rel, sizeof(child_rel), "%s", name);
        if (n < 0 || (size_t)n >= sizeof(child_rel)) { closedir(dp); return -1; }
        if (stat(child_src, &st) != 0) continue;
        if (S_ISDIR(st.st_mode)) {
            if (xp_pack_dir_rec(src_root, dst_root, child_rel, page_size, files_packed, files_skipped) != 0) {
                closedir(dp);
                return -1;
            }
        } else if (S_ISREG(st.st_mode)) {
            if (st.st_size == 0 || xp_ends_with_ci(name, ".xlp")) {
                (*files_skipped)++;
                continue;
            }
            n = snprintf(child_dst, sizeof(child_dst), "%s/%s.xlp", dst_dir, name);
            if (n < 0 || (size_t)n >= sizeof(child_dst)) { closedir(dp); return -1; }
            if (xl_pack(child_src, child_dst, page_size) != 0) {
                fprintf(stderr, "xl_pack failed: %s -> %s\n", child_src, child_dst);
                closedir(dp);
                return -1;
            }
            (*files_packed)++;
        }
    }
    closedir(dp);
    return 0;
#endif
}

static int xeno_projfs_pack_dir(const char *src_dir, const char *dst_dir, uint32_t page_size,
                                size_t *out_packed, size_t *out_skipped) {
    size_t packed = 0;
    size_t skipped = 0;
    int rc;
    if (!src_dir || !dst_dir || page_size == 0) return -1;
    rc = xp_pack_dir_rec(src_dir, dst_dir, "", page_size, &packed, &skipped);
    if (out_packed) *out_packed = packed;
    if (out_skipped) *out_skipped = skipped;
    return rc;
}

/* ============================================================================
 * Bounded-RAM LRU Handle Cache over XenoLazy
 * ============================================================================ */

typedef struct XenoLazySlot {
    char *backing_path;
    XenoLazy *handle;
    uint32_t page_size;
    uint64_t decoded_bytes;
    uint64_t last_tick;
} XenoLazySlot;

typedef struct XenoLazyCache {
    XenoLazySlot slots[XENO_MAX_LAZY_HANDLES];
    uint64_t window_bytes;
    uint64_t total_decoded_bytes;
    uint64_t tick;
    uint64_t evictions;
} XenoLazyCache;

static void xp_cache_init(XenoLazyCache *c, uint64_t window_bytes) {
    memset(c, 0, sizeof(*c));
    c->window_bytes = window_bytes ? window_bytes : ((uint64_t)XENO_DEFAULT_WINDOW_MB * 1024ULL * 1024ULL);
}

static void xp_cache_evict_slot(XenoLazyCache *c, size_t idx) {
    if (!c->slots[idx].handle) return;
    if (c->slots[idx].decoded_bytes <= c->total_decoded_bytes) {
        c->total_decoded_bytes -= c->slots[idx].decoded_bytes;
    } else {
        c->total_decoded_bytes = 0;
    }
    xl_close(c->slots[idx].handle);
    free(c->slots[idx].backing_path);
    memset(&c->slots[idx], 0, sizeof(c->slots[idx]));
    c->evictions++;
}

static void xp_cache_free(XenoLazyCache *c) {
    size_t i;
    if (!c) return;
    for (i = 0; i < XENO_MAX_LAZY_HANDLES; i++) {
        if (c->slots[i].handle) {
            xl_close(c->slots[i].handle);
            free(c->slots[i].backing_path);
            memset(&c->slots[i], 0, sizeof(c->slots[i]));
        }
    }
    c->total_decoded_bytes = 0;
}

static size_t xp_cache_find_lru(const XenoLazyCache *c, int skip_idx) {
    size_t i;
    size_t best = XENO_MAX_LAZY_HANDLES;
    uint64_t best_tick = UINT64_MAX;
    for (i = 0; i < XENO_MAX_LAZY_HANDLES; i++) {
        if ((int)i == skip_idx || !c->slots[i].handle) continue;
        if (c->slots[i].last_tick < best_tick) {
            best_tick = c->slots[i].last_tick;
            best = i;
        }
    }
    return best;
}

static void xp_cache_enforce_budget(XenoLazyCache *c, int protect_idx) {
    while (c->total_decoded_bytes > c->window_bytes) {
        size_t victim = xp_cache_find_lru(c, protect_idx);
        if (victim == XENO_MAX_LAZY_HANDLES) break;
        xp_cache_evict_slot(c, victim);
    }
}

static size_t xp_cache_read(XenoLazyCache *c, const XenoVfsEntry *entry,
                            void *buf, size_t len, uint64_t off) {
    size_t i;
    size_t slot = XENO_MAX_LAZY_HANDLES;
    uint64_t old_bytes;
    uint64_t new_bytes;
    size_t got;
    if (!c || !entry || entry->is_dir || !buf) return 0;
    for (i = 0; i < XENO_MAX_LAZY_HANDLES; i++) {
        if (c->slots[i].handle && xp_stricmp(c->slots[i].backing_path, entry->backing_path) == 0) {
            slot = i;
            break;
        }
    }
    if (slot == XENO_MAX_LAZY_HANDLES) {
        xp_cache_enforce_budget(c, -1);
        for (i = 0; i < XENO_MAX_LAZY_HANDLES; i++) {
            if (!c->slots[i].handle) {
                slot = i;
                break;
            }
        }
        if (slot == XENO_MAX_LAZY_HANDLES) {
            slot = xp_cache_find_lru(c, -1);
            if (slot == XENO_MAX_LAZY_HANDLES) return 0;
            xp_cache_evict_slot(c, slot);
        }
        c->slots[slot].handle = xl_open(entry->backing_path);
        if (!c->slots[slot].handle) return 0;
        c->slots[slot].backing_path = xp_strdup(entry->backing_path);
        if (!c->slots[slot].backing_path) {
            xl_close(c->slots[slot].handle);
            c->slots[slot].handle = NULL;
            return 0;
        }
        c->slots[slot].page_size = entry->page_size;
        c->slots[slot].decoded_bytes = 0;
    }

    c->slots[slot].last_tick = ++c->tick;
    old_bytes = c->slots[slot].decoded_bytes;
    got = xl_read(c->slots[slot].handle, buf, len, (long long)off);
    new_bytes = (uint64_t)xl_pages_decoded(c->slots[slot].handle) * (uint64_t)c->slots[slot].page_size;
    if (new_bytes >= old_bytes) c->total_decoded_bytes += (new_bytes - old_bytes);
    c->slots[slot].decoded_bytes = new_bytes;

    xp_cache_enforce_budget(c, (int)slot);
    if (c->slots[slot].decoded_bytes > c->window_bytes) {
        xp_cache_evict_slot(c, slot);
    }
    return got;
}

/* ============================================================================
 * Enumeration Cursor Logic (shared between ProjFS callbacks and self-test)
 * ============================================================================ */

typedef struct XenoEnumSession {
    int active;
    XENO_PRJ_GUID id;
    char dir_rel[XENO_MAX_PATH];
    char search_expr[XENO_MAX_PATH];
    int search_captured;
    int has_wildcards;
    size_t cursor;
} XenoEnumSession;

static int xp_enum_init_session(XenoEnumSession *s, const XENO_PRJ_GUID *id, const char *dir_rel) {
    size_t len;
    if (!s || !id || !dir_rel) return -1;
    memset(s, 0, sizeof(*s));
    s->active = 1;
    s->id = *id;
    len = strlen(dir_rel);
    if (len >= sizeof(s->dir_rel)) return -1;
    memcpy(s->dir_rel, dir_rel, len + 1u);
    xp_normalize_slashes(s->dir_rel);
    return 0;
}

static void xp_enum_prepare_step(XenoEnumSession *s, uint32_t flags, const char *expr) {
    int restart = ((flags & XENO_PRJ_CB_DATA_FLAG_ENUM_RESTART_SCAN) != 0) || !s->search_captured;
    if (restart) {
        s->cursor = 0;
        s->search_captured = 1;
        if (expr && expr[0]) {
            size_t len = strlen(expr);
            if (len >= sizeof(s->search_expr)) len = sizeof(s->search_expr) - 1u;
            memcpy(s->search_expr, expr, len);
            s->search_expr[len] = '\0';
        } else {
            s->search_expr[0] = '\0';
        }
        s->has_wildcards = xp_has_wildcards(s->search_expr);
    }
}

/* Portable step driver used by self-test (mirrors ProjFS callback return contract). */
typedef int (*xp_emit_entry_fn)(const XenoVfsEntry *entry, void *ctx);

static int xp_enum_step(const XenoVfsIndex *idx, XenoEnumSession *s,
                        uint32_t flags, const char *expr,
                        xp_emit_entry_fn emit, void *emit_ctx,
                        int *out_added) {
    int added = 0;
    int single = (flags & XENO_PRJ_CB_DATA_FLAG_ENUM_RETURN_SINGLE_ENTRY) != 0;
    xp_enum_prepare_step(s, flags, expr);
    while (s->cursor < idx->count) {
        const XenoVfsEntry *e = &idx->items[s->cursor];
        int match = 1;
        if (xp_stricmp(e->parent_dir, s->dir_rel) != 0) {
            s->cursor++;
            continue;
        }
        if (s->search_expr[0]) {
            if (s->has_wildcards) match = xp_glob_match_ci(e->name, s->search_expr);
            else match = (xp_stricmp(e->name, s->search_expr) == 0);
        }
        if (!match) {
            s->cursor++;
            continue;
        }
        if (emit(e, emit_ctx) != 0) {
            if (out_added) *out_added = added;
            return (added > 0) ? 0 : -2; /* -2 => ERROR_INSUFFICIENT_BUFFER */
        }
        added++;
        s->cursor++;
        if (single) break;
    }
    if (out_added) *out_added = added;
    return 0;
}

/* ============================================================================
 * Portable Self-Test
 * ============================================================================ */

typedef struct TestEmitState {
    char names[16][64];
    int count;
    int cap;
} TestEmitState;

static int test_emit_cb(const XenoVfsEntry *e, void *ctx) {
    TestEmitState *st = (TestEmitState *)ctx;
    if (st->count >= st->cap) return -1;
    snprintf(st->names[st->count], sizeof(st->names[0]), "%s", e->name);
    st->count++;
    return 0;
}

static int write_pattern_file(const char *path, size_t n, uint32_t seed) {
    FILE *f = fopen(path, "wb");
    unsigned char *buf = (unsigned char *)malloc(n);
    size_t i;
    if (!f || !buf) {
        if (f) fclose(f);
        free(buf);
        return -1;
    }
    for (i = 0; i < n; i++) {
        uint32_t v = (uint32_t)i * 1103515245u + seed;
        /* Mix compressible BF16-like runs with variation so multi-page XLP1 exercises codec. */
        if ((i & 3u) == 0) buf[i] = 0x3Fu;
        else if ((i & 3u) == 1u) buf[i] = (unsigned char)((i >> 8) & 0x0Fu);
        else buf[i] = (unsigned char)(v >> 24);
    }
    if (fwrite(buf, 1, n, f) != n) {
        fclose(f);
        free(buf);
        return -1;
    }
    free(buf);
    return fclose(f) == 0 ? 0 : -1;
}

static int verify_chunked_read(XenoLazyCache *cache, const XenoVfsEntry *entry,
                               const char *orig_path, size_t chunk_sz) {
    FILE *f = fopen(orig_path, "rb");
    unsigned char *got = (unsigned char *)malloc(chunk_sz);
    unsigned char *exp = (unsigned char *)malloc(chunk_sz);
    uint64_t off = 0;
    int ok = 1;
    if (!f || !got || !exp) {
        if (f) fclose(f);
        free(got);
        free(exp);
        return 0;
    }
    while (off < entry->orig_size) {
        size_t want = (size_t)((entry->orig_size - off < chunk_sz) ? (entry->orig_size - off) : chunk_sz);
        size_t rd_got = xp_cache_read(cache, entry, got, want, off);
        size_t rd_exp = fread(exp, 1, want, f);
        if (rd_got != want || rd_exp != want || memcmp(got, exp, want) != 0) {
            ok = 0;
            break;
        }
        off += want;
    }
    fclose(f);
    free(got);
    free(exp);
    return ok;
}

static int xp_join_sep(char *out, size_t out_sz, const char *a, const char *sep, const char *b) {
    size_t la = strlen(a), ls = strlen(sep), lb = strlen(b);
    if (la + ls + lb + 1u > out_sz) return -1;
    memcpy(out, a, la);
    memcpy(out + la, sep, ls);
    memcpy(out + la + ls, b, lb + 1u);
    return 0;
}

static int xp_self_test(void) {
    char base[XENO_MAX_PATH];
    char src_dir[XENO_MAX_PATH];
    char sub_dir[XENO_MAX_PATH];
    char xlp_dir[XENO_MAX_PATH];
    char f_root[XENO_MAX_PATH];
    char f_tensor[XENO_MAX_PATH];
    char f_meta[XENO_MAX_PATH];
    char sub_xlp[XENO_MAX_PATH];
    char root_xlp[XENO_MAX_PATH];
    char meta_xlp[XENO_MAX_PATH];
    char xlp_sub[XENO_MAX_PATH];
    XenoVfsIndex idx;
    XenoLazyCache cache;
    XenoEnumSession sess;
    XENO_PRJ_GUID gid;
    TestEmitState em;
    size_t packed = 0, skipped = 0;
    const XenoVfsEntry *e_tensor;
    const XenoVfsEntry *e_root;
    const XenoVfsEntry *e_meta;
    int added = 0;
    int rc = 0;
    int fails = 0;
    int checks = 0;
#ifdef _WIN32
    char tmp_env[XENO_MAX_PATH];
    char pid_tag[64];
    DWORD tl = GetTempPathA((DWORD)sizeof(tmp_env), tmp_env);
    if (tl == 0 || tl >= sizeof(tmp_env)) return 1;
    snprintf(pid_tag, sizeof(pid_tag), "xeno_projfs_st_%lu", (unsigned long)GetCurrentProcessId());
    if (xp_join_sep(base, sizeof(base), tmp_env, "", pid_tag) != 0) return 1;
    if (xp_mkdir_p(base) != 0) return 1;
    if (xp_join_sep(src_dir, sizeof(src_dir), base, "\\", "src") != 0 ||
        xp_join_sep(sub_dir, sizeof(sub_dir), src_dir, "\\", "sub") != 0 ||
        xp_join_sep(xlp_dir, sizeof(xlp_dir), base, "\\", "xlp") != 0 ||
        xp_join_sep(xlp_sub, sizeof(xlp_sub), xlp_dir, "\\", "sub") != 0 ||
        xp_join_sep(f_root, sizeof(f_root), src_dir, "\\", "weights.bf16") != 0 ||
        xp_join_sep(f_tensor, sizeof(f_tensor), sub_dir, "\\", "tensor.bf16") != 0 ||
        xp_join_sep(f_meta, sizeof(f_meta), sub_dir, "\\", "meta.txt") != 0 ||
        xp_join_sep(root_xlp, sizeof(root_xlp), xlp_dir, "\\", "weights.bf16.xlp") != 0 ||
        xp_join_sep(sub_xlp, sizeof(sub_xlp), xlp_sub, "\\", "tensor.bf16.xlp") != 0 ||
        xp_join_sep(meta_xlp, sizeof(meta_xlp), xlp_sub, "\\", "meta.txt.xlp") != 0) return 1;
#else
    char tmpl[] = "/tmp/xeno_projfs_st_XXXXXX";
    if (!mkdtemp(tmpl)) return 1;
    if (xp_join_sep(base, sizeof(base), tmpl, "", "") != 0 ||
        xp_join_sep(src_dir, sizeof(src_dir), base, "/", "src") != 0 ||
        xp_join_sep(sub_dir, sizeof(sub_dir), src_dir, "/", "sub") != 0 ||
        xp_join_sep(xlp_dir, sizeof(xlp_dir), base, "/", "xlp") != 0 ||
        xp_join_sep(xlp_sub, sizeof(xlp_sub), xlp_dir, "/", "sub") != 0 ||
        xp_join_sep(f_root, sizeof(f_root), src_dir, "/", "weights.bf16") != 0 ||
        xp_join_sep(f_tensor, sizeof(f_tensor), sub_dir, "/", "tensor.bf16") != 0 ||
        xp_join_sep(f_meta, sizeof(f_meta), sub_dir, "/", "meta.txt") != 0 ||
        xp_join_sep(root_xlp, sizeof(root_xlp), xlp_dir, "/", "weights.bf16.xlp") != 0 ||
        xp_join_sep(sub_xlp, sizeof(sub_xlp), xlp_sub, "/", "tensor.bf16.xlp") != 0 ||
        xp_join_sep(meta_xlp, sizeof(meta_xlp), xlp_sub, "/", "meta.txt.xlp") != 0) return 1;
#endif

    memset(&idx, 0, sizeof(idx));
    memset(&gid, 0, sizeof(gid));
    xp_cache_init(&cache, 65536ULL);

    if (xp_mkdir_p(sub_dir) != 0 ||
        write_pattern_file(f_root, 100000u, 11u) != 0 ||
        write_pattern_file(f_tensor, 140000u, 29u) != 0 ||
        write_pattern_file(f_meta, 5000u, 73u) != 0) {
        fprintf(stderr, "self-test: setup failed\n");
        fails++;
        goto cleanup;
    }

    checks++;
    if (xeno_projfs_pack_dir(src_dir, xlp_dir, 32768u, &packed, &skipped) != 0 || packed != 3u) {
        fprintf(stderr, "self-test FAIL: pack_dir packed=%lu\n", (unsigned long)packed);
        fails++;
        goto cleanup;
    }

    checks++;
    if (xp_index_build(&idx, xlp_dir) != 0 || idx.count != 4u) {
        fprintf(stderr, "self-test FAIL: index count=%lu (expected 4)\n", (unsigned long)idx.count);
        fails++;
        goto cleanup;
    }

    /* 1. Root enumeration: sub, weights.bf16 */
    checks++;
    memset(&em, 0, sizeof(em));
    em.cap = 16;
    xp_enum_init_session(&sess, &gid, "");
    rc = xp_enum_step(&idx, &sess, XENO_PRJ_CB_DATA_FLAG_ENUM_RESTART_SCAN, NULL, test_emit_cb, &em, &added);
    if (rc != 0 || added != 2 || xp_stricmp(em.names[0], "sub") != 0 || xp_stricmp(em.names[1], "weights.bf16") != 0) {
        fprintf(stderr, "self-test FAIL: root enum rc=%d added=%d\n", rc, added);
        fails++;
    }

    /* 2. Nested wildcard filtering (*.bf16) */
    checks++;
    memset(&em, 0, sizeof(em));
    em.cap = 16;
    xp_enum_init_session(&sess, &gid, "sub");
    rc = xp_enum_step(&idx, &sess, XENO_PRJ_CB_DATA_FLAG_ENUM_RESTART_SCAN, "*.BF16", test_emit_cb, &em, &added);
    if (rc != 0 || added != 1 || xp_stricmp(em.names[0], "tensor.bf16") != 0) {
        fprintf(stderr, "self-test FAIL: wildcard enum rc=%d added=%d\n", rc, added);
        fails++;
    }

    /* 3. Buffer-full pause/resume + RETURN_SINGLE_ENTRY + RESTART_SCAN */
    checks++;
    memset(&em, 0, sizeof(em));
    em.cap = 1;
    xp_enum_init_session(&sess, &gid, "sub");
    rc = xp_enum_step(&idx, &sess, XENO_PRJ_CB_DATA_FLAG_ENUM_RESTART_SCAN, NULL, test_emit_cb, &em, &added);
    if (rc != 0 || added != 1 || xp_stricmp(em.names[0], "meta.txt") != 0) {
        fprintf(stderr, "self-test FAIL: pause enum 1 rc=%d added=%d\n", rc, added);
        fails++;
    }
    checks++;
    rc = xp_enum_step(&idx, &sess, 0, NULL, test_emit_cb, &em, &added);
    if (rc != -2 || added != 0) {
        fprintf(stderr, "self-test FAIL: expected insufficient buffer rc=-2 got %d\n", rc);
        fails++;
    }
    checks++;
    em.count = 0;
    rc = xp_enum_step(&idx, &sess, 0, NULL, test_emit_cb, &em, &added);
    if (rc != 0 || added != 1 || xp_stricmp(em.names[0], "tensor.bf16") != 0) {
        fprintf(stderr, "self-test FAIL: resume enum rc=%d added=%d\n", rc, added);
        fails++;
    }
    checks++;
    em.count = 0;
    rc = xp_enum_step(&idx, &sess, XENO_PRJ_CB_DATA_FLAG_ENUM_RESTART_SCAN | XENO_PRJ_CB_DATA_FLAG_ENUM_RETURN_SINGLE_ENTRY,
                      NULL, test_emit_cb, &em, &added);
    if (rc != 0 || added != 1 || xp_stricmp(em.names[0], "meta.txt") != 0) {
        fprintf(stderr, "self-test FAIL: restart single enum rc=%d added=%d\n", rc, added);
        fails++;
    }

    /* 4. Case-insensitive lookup + missing file */
    checks++;
    e_root = xp_index_find(&idx, "WEIGHTS.BF16");
    e_tensor = xp_index_find(&idx, "SUB/TENSOR.BF16");
    e_meta = xp_index_find(&idx, "sub\\meta.txt");
    if (!e_root || !e_tensor || !e_meta || xp_index_find(&idx, "sub\\missing.bin") != NULL) {
        fprintf(stderr, "self-test FAIL: lookup mismatch\n");
        fails++;
        goto cleanup;
    }

    /* 5. Aligned 4096-byte chunked reads + bounded-RAM LRU eviction */
    checks++;
    if (!verify_chunked_read(&cache, e_root, f_root, 4096u) ||
        !verify_chunked_read(&cache, e_tensor, f_tensor, 4096u) ||
        !verify_chunked_read(&cache, e_meta, f_meta, 4096u) ||
        !verify_chunked_read(&cache, e_root, f_root, 8192u)) {
        fprintf(stderr, "self-test FAIL: chunked read mismatch\n");
        fails++;
    }

    checks++;
    if (cache.evictions == 0 || cache.total_decoded_bytes > cache.window_bytes) {
        fprintf(stderr, "self-test FAIL: evictions=%llu total=%llu window=%llu\n",
                (unsigned long long)cache.evictions,
                (unsigned long long)cache.total_decoded_bytes,
                (unsigned long long)cache.window_bytes);
        fails++;
    }

cleanup:
    xp_cache_free(&cache);
    xp_index_free(&idx);
    remove(f_root);
    remove(f_tensor);
    remove(f_meta);
    remove(root_xlp);
    remove(sub_xlp);
    remove(meta_xlp);
#ifdef _WIN32
    _rmdir(sub_dir);
    _rmdir(src_dir);
    _rmdir(xlp_sub);
    _rmdir(xlp_dir);
    _rmdir(base);
#else
    rmdir(sub_dir);
    rmdir(src_dir);
    rmdir(xlp_sub);
    rmdir(xlp_dir);
    rmdir(base);
#endif
    printf("[xeno_projfs self-test] checks=%d fails=%d evictions=%llu\n",
           checks, fails, (unsigned long long)cache.evictions);
    return fails == 0 ? 0 : 1;
}

/* ============================================================================
 * Windows ProjFS Runtime (zero SDK compile dependency)
 * ============================================================================ */
#ifdef _WIN32

#ifndef HRESULT_FROM_WIN32
#  define HRESULT_FROM_WIN32(x) ((HRESULT)(x) <= 0 ? ((HRESULT)(x)) : ((HRESULT)(((x) & 0x0000FFFF) | (7 << 16) | 0x80000000)))
#endif

typedef struct XenoProjFsRuntime {
    XenoPrjApi api;
    XenoVfsIndex index;
    XenoLazyCache cache;
    CRITICAL_SECTION lock;
    XenoEnumSession *sessions;
    size_t session_count;
    size_t session_cap;
    UINT32 write_alignment;
} XenoProjFsRuntime;

static HANDLE g_stop_event = NULL;

static BOOL WINAPI xp_console_ctrl(DWORD ctrl_type) {
    if (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT || ctrl_type == CTRL_CLOSE_EVENT) {
        if (g_stop_event) SetEvent(g_stop_event);
        return TRUE;
    }
    return FALSE;
}

static int xp_wide_to_utf8(PCWSTR ws, char *out, size_t out_sz) {
    int n;
    if (!ws) {
        if (out_sz > 0) out[0] = '\0';
        return 0;
    }
    n = WideCharToMultiByte(CP_UTF8, 0, ws, -1, out, (int)out_sz, NULL, NULL);
    return n > 0 ? 0 : -1;
}

static int xp_utf8_to_wide(const char *s, wchar_t *out, size_t out_chars) {
    int n = MultiByteToWideChar(CP_UTF8, 0, s, -1, out, (int)out_chars);
    return n > 0 ? 0 : -1;
}

static void xp_make_det_guid(const char *path, GUID *out) {
    uint64_t h1 = 0xcbf29ce484222325ULL;
    uint64_t h2 = 0x84222325cbf29ce4ULL;
    const unsigned char *p = (const unsigned char *)path;
    while (*p) {
        unsigned char c = (unsigned char)xp_ascii_lower(*p++);
        h1 = (h1 ^ c) * 0x100000001b3ULL;
        h2 = (h2 ^ (unsigned char)(c + 0x5Au)) * 0x100000001b3ULL;
    }
    memcpy(out, &h1, 8);
    memcpy(((unsigned char *)out) + 8, &h2, 8);
}

static int xp_guid_eq(const GUID *a, const GUID *b) {
    return memcmp(a, b, sizeof(GUID)) == 0;
}

static XenoEnumSession *xp_rt_find_session(XenoProjFsRuntime *rt, const GUID *id) {
    size_t i;
    for (i = 0; i < rt->session_count; i++) {
        if (rt->sessions[i].active && xp_guid_eq(&rt->sessions[i].id, id)) {
            return &rt->sessions[i];
        }
    }
    return NULL;
}

static HRESULT WINAPI cb_start_dir_enum(const XENO_PRJ_CALLBACK_DATA *cb, const GUID *enum_id) {
    XenoProjFsRuntime *rt = (XenoProjFsRuntime *)cb->InstanceContext;
    char dir_rel[XENO_MAX_PATH];
    size_t i;
    size_t slot = (size_t)-1;
    if (xp_wide_to_utf8(cb->FilePathName, dir_rel, sizeof(dir_rel)) != 0) {
        return HRESULT_FROM_WIN32(ERROR_INVALID_NAME);
    }
    EnterCriticalSection(&rt->lock);
    for (i = 0; i < rt->session_count; i++) {
        if (!rt->sessions[i].active) { slot = i; break; }
    }
    if (slot == (size_t)-1) {
        if (rt->session_count == rt->session_cap) {
            size_t ncap = rt->session_cap ? rt->session_cap * 2u : 16u;
            XenoEnumSession *ns = (XenoEnumSession *)realloc(rt->sessions, ncap * sizeof(*ns));
            if (!ns) { LeaveCriticalSection(&rt->lock); return E_OUTOFMEMORY; }
            rt->sessions = ns;
            rt->session_cap = ncap;
        }
        slot = rt->session_count++;
    }
    if (xp_enum_init_session(&rt->sessions[slot], enum_id, dir_rel) != 0) {
        LeaveCriticalSection(&rt->lock);
        return HRESULT_FROM_WIN32(ERROR_FILENAME_EXCED_RANGE);
    }
    LeaveCriticalSection(&rt->lock);
    return S_OK;
}

static HRESULT WINAPI cb_end_dir_enum(const XENO_PRJ_CALLBACK_DATA *cb, const GUID *enum_id) {
    XenoProjFsRuntime *rt = (XenoProjFsRuntime *)cb->InstanceContext;
    XenoEnumSession *s;
    EnterCriticalSection(&rt->lock);
    s = xp_rt_find_session(rt, enum_id);
    if (s) s->active = 0;
    LeaveCriticalSection(&rt->lock);
    return S_OK;
}

static HRESULT WINAPI cb_get_dir_enum(const XENO_PRJ_CALLBACK_DATA *cb,
                                      const GUID *enum_id,
                                      PCWSTR search_expr_w,
                                      XENO_PRJ_DIR_HANDLE dir_handle) {
    XenoProjFsRuntime *rt = (XenoProjFsRuntime *)cb->InstanceContext;
    char expr_u8[XENO_MAX_PATH];
    XenoEnumSession *s;
    int added = 0;
    int single = (cb->Flags & XENO_PRJ_CB_DATA_FLAG_ENUM_RETURN_SINGLE_ENTRY) != 0;
    HRESULT ret = S_OK;

    expr_u8[0] = '\0';
    if (search_expr_w && xp_wide_to_utf8(search_expr_w, expr_u8, sizeof(expr_u8)) != 0) {
        return HRESULT_FROM_WIN32(ERROR_INVALID_NAME);
    }

    EnterCriticalSection(&rt->lock);
    s = xp_rt_find_session(rt, enum_id);
    if (!s) {
        LeaveCriticalSection(&rt->lock);
        return HRESULT_FROM_WIN32(ERROR_INVALID_PARAMETER);
    }
    xp_enum_prepare_step(s, cb->Flags, expr_u8);
    while (s->cursor < rt->index.count) {
        const XenoVfsEntry *e = &rt->index.items[s->cursor];
        wchar_t name_w[XENO_MAX_PATH];
        wchar_t expr_w[XENO_MAX_PATH];
        XENO_PRJ_FILE_BASIC_INFO bi;
        HRESULT hr;
        if (xp_stricmp(e->parent_dir, s->dir_rel) != 0) {
            s->cursor++;
            continue;
        }
        if (xp_utf8_to_wide(e->name, name_w, XENO_MAX_PATH) != 0) {
            s->cursor++;
            continue;
        }
        if (s->search_expr[0]) {
            if (xp_utf8_to_wide(s->search_expr, expr_w, XENO_MAX_PATH) == 0) {
                if (rt->api.DoesNameContainWildCards(expr_w)) {
                    if (!rt->api.FileNameMatch(name_w, expr_w)) { s->cursor++; continue; }
                } else {
                    if (rt->api.FileNameCompare(name_w, expr_w) != 0) { s->cursor++; continue; }
                }
            }
        }
        memset(&bi, 0, sizeof(bi));
        bi.IsDirectory = e->is_dir ? TRUE : FALSE;
        bi.FileSize = e->is_dir ? 0 : (int64_t)e->orig_size;
        bi.FileAttributes = e->is_dir ? FILE_ATTRIBUTE_DIRECTORY : FILE_ATTRIBUTE_NORMAL;
        hr = rt->api.FillDirEntryBuffer(name_w, &bi, dir_handle);
        if (hr == HRESULT_FROM_WIN32(ERROR_INSUFFICIENT_BUFFER)) {
            ret = (added > 0) ? S_OK : hr;
            break;
        }
        if (FAILED(hr)) {
            ret = hr;
            break;
        }
        added++;
        s->cursor++;
        if (single) break;
    }
    LeaveCriticalSection(&rt->lock);
    return ret;
}

static HRESULT WINAPI cb_get_placeholder_info(const XENO_PRJ_CALLBACK_DATA *cb) {
    XenoProjFsRuntime *rt = (XenoProjFsRuntime *)cb->InstanceContext;
    char rel_u8[XENO_MAX_PATH];
    wchar_t dest_w[XENO_MAX_PATH];
    const XenoVfsEntry *e;
    XENO_PRJ_PLACEHOLDER_INFO pi;

    if (xp_wide_to_utf8(cb->FilePathName, rel_u8, sizeof(rel_u8)) != 0) {
        return HRESULT_FROM_WIN32(ERROR_INVALID_NAME);
    }
    e = xp_index_find(&rt->index, rel_u8);
    if (!e) return HRESULT_FROM_WIN32(ERROR_FILE_NOT_FOUND);
    if (xp_utf8_to_wide(e->rel_path, dest_w, XENO_MAX_PATH) != 0) {
        return HRESULT_FROM_WIN32(ERROR_INVALID_NAME);
    }
    memset(&pi, 0, sizeof(pi));
    pi.FileBasicInfo.IsDirectory = e->is_dir ? TRUE : FALSE;
    pi.FileBasicInfo.FileSize = e->is_dir ? 0 : (int64_t)e->orig_size;
    pi.FileBasicInfo.FileAttributes = e->is_dir ? FILE_ATTRIBUTE_DIRECTORY : FILE_ATTRIBUTE_NORMAL;
    return rt->api.WritePlaceholderInfo(cb->NamespaceVirtualizationContext, dest_w, &pi, (UINT32)sizeof(pi));
}

static HRESULT WINAPI cb_get_file_data(const XENO_PRJ_CALLBACK_DATA *cb, UINT64 byte_offset, UINT32 length) {
    XenoProjFsRuntime *rt = (XenoProjFsRuntime *)cb->InstanceContext;
    char rel_u8[XENO_MAX_PATH];
    const XenoVfsEntry *e;
    UINT64 cur = byte_offset;
    UINT64 end = byte_offset + (UINT64)length;
    UINT32 align = rt->write_alignment ? rt->write_alignment : 4096u;
    UINT32 buf_sz = XENO_STREAM_CHUNK_BYTES;
    void *aligned;
    HRESULT hr = S_OK;

    if (xp_wide_to_utf8(cb->FilePathName, rel_u8, sizeof(rel_u8)) != 0) {
        return HRESULT_FROM_WIN32(ERROR_INVALID_NAME);
    }
    e = xp_index_find(&rt->index, rel_u8);
    if (!e || e->is_dir) return HRESULT_FROM_WIN32(ERROR_FILE_NOT_FOUND);
    if (end > e->orig_size) end = e->orig_size;
    if (buf_sz > length && length > 0) {
        buf_sz = ((length + align - 1u) / align) * align;
    }
    aligned = rt->api.AllocateAlignedBuffer(cb->NamespaceVirtualizationContext, buf_sz);
    if (!aligned) return E_OUTOFMEMORY;

    while (cur < end) {
        UINT64 rem = end - cur;
        UINT32 chunk = (rem > (UINT64)buf_sz) ? buf_sz : (UINT32)rem;
        size_t got;
        EnterCriticalSection(&rt->lock);
        got = xp_cache_read(&rt->cache, e, aligned, chunk, cur);
        LeaveCriticalSection(&rt->lock);
        if (got != chunk) {
            hr = HRESULT_FROM_WIN32(ERROR_READ_FAULT);
            break;
        }
        hr = rt->api.WriteFileData(cb->NamespaceVirtualizationContext, &cb->DataStreamId, aligned, cur, chunk);
        if (FAILED(hr)) break;
        cur += chunk;
    }
    rt->api.FreeAlignedBuffer(aligned);
    return hr;
}

static int xp_cmd_check(void) {
    XenoPrjApi api;
    int rc = xeno_prj_load(&api);
    if (rc == 0) {
        printf("ProjectedFSLib.dll: OK (12/12 exports resolved)\n");
        xeno_prj_unload(&api);
        return 0;
    }
    printf("ProjectedFSLib.dll: MISSING (rc=%d)\n", rc);
    printf("Enable (elevated PowerShell): Enable-WindowsOptionalFeature -Online -FeatureName Client-ProjFS -NoRestart\n");
    return 1;
}

static int xp_cmd_mount(const char *xlp_dir, const char *mount_root, uint32_t window_mb) {
    XenoProjFsRuntime rt;
    XENO_PRJ_CALLBACKS cbs;
    XENO_PRJ_STARTVIRTUALIZING_OPTIONS opts;
    XENO_PRJ_VIRTUALIZATION_INSTANCE_INFO vinfo;
    XENO_PRJ_CTX ctx = NULL;
    wchar_t root_w[XENO_MAX_PATH];
    GUID inst_id;
    HRESULT hr;

    memset(&rt, 0, sizeof(rt));
    if (xeno_prj_load(&rt.api) != 0) {
        fprintf(stderr, "ProjectedFSLib.dll unavailable. Run as Admin:\n"
                        "  Enable-WindowsOptionalFeature -Online -FeatureName Client-ProjFS -NoRestart\n");
        return 1;
    }
    if (xp_index_build(&rt.index, xlp_dir) != 0) {
        fprintf(stderr, "Failed to scan XLP directory: %s\n", xlp_dir);
        xeno_prj_unload(&rt.api);
        return 1;
    }
    if (xp_mkdir_p(mount_root) != 0 || xp_utf8_to_wide(mount_root, root_w, XENO_MAX_PATH) != 0) {
        fprintf(stderr, "Invalid mount root: %s\n", mount_root);
        xp_index_free(&rt.index);
        xeno_prj_unload(&rt.api);
        return 1;
    }
    xp_cache_init(&rt.cache, (uint64_t)window_mb * 1024ULL * 1024ULL);
    InitializeCriticalSection(&rt.lock);
    xp_make_det_guid(mount_root, &inst_id);

    hr = rt.api.MarkDirectoryAsPlaceholder(root_w, NULL, NULL, &inst_id);
    if (FAILED(hr) && hr != HRESULT_FROM_WIN32(ERROR_REPARSE_POINT_ENCOUNTERED)) {
        fprintf(stderr, "PrjMarkDirectoryAsPlaceholder failed: 0x%08lX\n", (unsigned long)hr);
        DeleteCriticalSection(&rt.lock);
        xp_cache_free(&rt.cache);
        xp_index_free(&rt.index);
        xeno_prj_unload(&rt.api);
        return 1;
    }

    memset(&cbs, 0, sizeof(cbs));
    cbs.StartDirectoryEnumerationCallback = cb_start_dir_enum;
    cbs.EndDirectoryEnumerationCallback = cb_end_dir_enum;
    cbs.GetDirectoryEnumerationCallback = cb_get_dir_enum;
    cbs.GetPlaceholderInfoCallback = cb_get_placeholder_info;
    cbs.GetFileDataCallback = cb_get_file_data;

    memset(&opts, 0, sizeof(opts));
    opts.Flags = XENO_PRJ_FLAG_USE_NEGATIVE_PATH_CACHE;
    opts.PoolThreadCount = 4u;
    opts.ConcurrentThreadCount = 4u;

    hr = rt.api.StartVirtualizing(root_w, &cbs, &rt, &opts, &ctx);
    if (FAILED(hr)) {
        fprintf(stderr, "PrjStartVirtualizing failed: 0x%08lX\n", (unsigned long)hr);
        DeleteCriticalSection(&rt.lock);
        xp_cache_free(&rt.cache);
        xp_index_free(&rt.index);
        xeno_prj_unload(&rt.api);
        return 1;
    }

    memset(&vinfo, 0, sizeof(vinfo));
    if (SUCCEEDED(rt.api.GetVirtualizationInstanceInfo(ctx, &vinfo)) && vinfo.WriteAlignment > 0) {
        rt.write_alignment = vinfo.WriteAlignment;
    } else {
        rt.write_alignment = 4096u;
    }

    g_stop_event = CreateEventA(NULL, TRUE, FALSE, NULL);
    SetConsoleCtrlHandler(xp_console_ctrl, TRUE);
    printf("XENO ProjFS mounted: %s -> %s (%lu entries, window=%u MiB, align=%u B). Ctrl+C to unmount.\n",
           xlp_dir, mount_root, (unsigned long)rt.index.count, window_mb, (unsigned)rt.write_alignment);
    fflush(stdout);
    if (g_stop_event) WaitForSingleObject(g_stop_event, INFINITE);

    rt.api.StopVirtualizing(ctx);
    if (g_stop_event) CloseHandle(g_stop_event);
    g_stop_event = NULL;
    free(rt.sessions);
    DeleteCriticalSection(&rt.lock);
    xp_cache_free(&rt.cache);
    xp_index_free(&rt.index);
    xeno_prj_unload(&rt.api);
    printf("XENO ProjFS unmounted (evictions=%llu).\n", (unsigned long long)rt.cache.evictions);
    return 0;
}
#endif /* _WIN32 */

static void xp_usage(void) {
    printf("Usage:\n"
           "  xeno_projfs self-test\n"
           "  xeno_projfs check\n"
           "  xeno_projfs pack <src_dir> <xlp_dir> [page_kb]\n"
           "  xeno_projfs mount <xlp_dir> <mount_root> [--window-mb N]\n");
}

int main(int argc, char **argv) {
    if (argc < 2) {
        xp_usage();
        return 1;
    }
    if (strcmp(argv[1], "self-test") == 0) {
        return xp_self_test();
    }
    if (strcmp(argv[1], "pack") == 0) {
        uint32_t page_kb = XENO_DEFAULT_PAGE_KB;
        size_t packed = 0, skipped = 0;
        if (argc < 4) { xp_usage(); return 1; }
        if (argc >= 5) {
            long v = strtol(argv[4], NULL, 10);
            if (v > 0 && v <= 16384) page_kb = (uint32_t)v;
        }
        if (xeno_projfs_pack_dir(argv[2], argv[3], page_kb * 1024u, &packed, &skipped) != 0) {
            fprintf(stderr, "pack failed\n");
            return 1;
        }
        printf("Packed %lu file(s) (skipped %lu) into %s (page=%u KiB)\n",
               (unsigned long)packed, (unsigned long)skipped, argv[3], page_kb);
        return 0;
    }
    if (strcmp(argv[1], "check") == 0) {
#ifdef _WIN32
        return xp_cmd_check();
#else
        printf("ProjectedFSLib.dll: Windows-only (run `xeno_projfs check` on Windows)\n");
        return 1;
#endif
    }
    if (strcmp(argv[1], "mount") == 0) {
#ifdef _WIN32
        uint32_t window_mb = XENO_DEFAULT_WINDOW_MB;
        if (argc < 4) { xp_usage(); return 1; }
        if (argc >= 6 && strcmp(argv[4], "--window-mb") == 0) {
            long v = strtol(argv[5], NULL, 10);
            if (v >= 1 && v <= 65536) window_mb = (uint32_t)v;
        }
        return xp_cmd_mount(argv[2], argv[3], window_mb);
#else
        fprintf(stderr, "mount is Windows-only (unverified_needs_elevated_windows).\n");
        return 1;
#endif
    }
    xp_usage();
    return 1;
}
