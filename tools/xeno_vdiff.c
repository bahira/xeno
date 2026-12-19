// xeno_vdiff - exact diff / delta between two revisions in a dedup store (XCM1).
//
// Both revisions live in the same content-addressed store (xeno_cdc).  Equal
// chunk hashes mean equal bytes, so the changed regions are known from the two
// manifests alone: unchanged chunks are never read or decoded.  `diff` prints
// the changed ranges of B; `--patch` writes an XDF1 patch (copy ranges from A +
// the changed chunks) that `apply` turns back into B bit-exactly.
//
//   xeno_vdiff diff  <store_dir> <manifest_a> <manifest_b> [--patch <out>]
//   xeno_vdiff apply <store_dir> <manifest_a> <patch> <out_b>
//   xeno_vdiff merge <store_dir> <manifest_base> <manifest_ours> <manifest_theirs>
//                    <out_manifest> [--prefer ours|theirs]
//
// `merge` is a diff3 over chunk hashes: regions changed on one side only are
// applied, regions changed identically on both sides are kept once, and any
// other region is a conflict (reported with byte ranges; --prefer resolves it).
// CDC is deterministic on content, so equal bytes give equal chunk sequences
// and the chunk-level merge is exact for content equality.  The merged XCM1
// manifest re-reads every chunk once (existence + SHA-256) to store an honest
// whole-file hash.
//
// Patch (LE): 68-byte header "XDF1" | u32 version=1 | u32 flags=0 |
//   u32 n_ops | u32 reserved=0 | u64 a_size | u64 b_size | u8 sha_b[32];
//   then n_ops * 56-byte ops = u32 kind (0 copy, 1 data) | u32 reserved=0 |
//   u64 off_a | u64 len | u8 chunk_sha[32] (zeros for copy).  Ops cover B in
//   order.  Limits: n_ops <= 2^21, sizes <= 1 TiB.
// Every chunk read from the store is re-hashed and must match its name; apply
// also re-hashes the whole output against sha_b before renaming it into place.
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include "../tests/sha256mini.h"

#define CDC_HDR 60
#define CDC_MAX 65536u
#define CDC_MAX_CHUNKS (1u << 20)
#define CDC_MAX_ORIG (1ULL << 40)
#define XDF_HDR 68
#define XDF_OP 56
#define XDF_MAX_OPS (1u << 21)

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static void die(const char *msg, const char *arg) {
    if (arg) fprintf(stderr, "xeno_vdiff: %s: %s\n", msg, arg);
    else fprintf(stderr, "xeno_vdiff: %s\n", msg);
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
    if (n > CDC_MAX_CHUNKS || orig > CDC_MAX_ORIG) { fclose(f); die("manifest limits exceeded", path); }
    if (fsz != (uint64_t)CDC_HDR + (uint64_t)n * 32) { fclose(f); die("manifest size/count mismatch", path); }
    if ((orig == 0) != (n == 0)) { fclose(f); die("manifest orig/chunk count inconsistent", path); }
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

// Size of a chunk file in the store; a missing entry is fatal.
static uint32_t chunk_size(const char *store, const uint8_t hash[32]) {
    char hex[65];
    sha256_hex(hash, hex);
    char *cp = chunk_path(store, hex);
    FILE *f = fopen(cp, "rb");
    if (!f) { free(cp); die("missing chunk", hex); }
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); free(cp); die("seek failed on chunk", hex); }
    long cl = ftell(f);
    fclose(f);
    free(cp);
    if (cl <= 0 || (unsigned long)cl > CDC_MAX) die("chunk size out of bounds", hex);
    return (uint32_t)cl;
}

// Read a chunk, verify its SHA-256 against its name, return a malloc'd buffer.
static uint8_t *chunk_read(const char *store, const uint8_t hash[32], uint32_t *len_out) {
    char hex[65];
    sha256_hex(hash, hex);
    char *cp = chunk_path(store, hex);
    FILE *f = fopen(cp, "rb");
    if (!f) { free(cp); die("missing chunk", hex); }
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); free(cp); die("seek failed on chunk", hex); }
    long cl = ftell(f);
    rewind(f);
    if (cl <= 0 || (unsigned long)cl > CDC_MAX) { fclose(f); free(cp); die("chunk size out of bounds", hex); }
    uint8_t *buf = xmalloc((size_t)cl);
    if (fread(buf, 1, (size_t)cl, f) != (size_t)cl) { fclose(f); free(cp); free(buf); die("short read on chunk", hex); }
    fclose(f);
    free(cp);
    uint8_t got[32];
    sha_buf(buf, (size_t)cl, got);
    if (memcmp(got, hash, 32) != 0) { free(buf); die("chunk SHA-256 mismatch (corrupted store entry)", hex); }
    *len_out = (uint32_t)cl;
    return buf;
}

typedef struct { uint32_t kind; uint64_t off_a, len; uint8_t hash[32]; } Op;

typedef struct { Op *ops; uint32_t n, cap; } OpList;

static void op_push(OpList *l, uint32_t kind, uint64_t off_a, uint64_t len, const uint8_t hash[32]) {
    if (l->n == l->cap) {
        l->cap = l->cap ? l->cap * 2 : 64;
        l->ops = realloc(l->ops, (size_t)l->cap * sizeof *l->ops);
        if (!l->ops) die("out of memory", NULL);
    }
    Op *o = &l->ops[l->n++];
    o->kind = kind; o->off_a = off_a; o->len = len;
    if (hash) memcpy(o->hash, hash, 32); else memset(o->hash, 0, 32);
}

static int cmd_diff(int argc, char **argv) {
    if (argc != 5 && argc != 7)
        die("usage: xeno_vdiff diff <store_dir> <manifest_a> <manifest_b> [--patch <out>]", NULL);
    const char *store = argv[2];
    const char *patch_out = NULL;
    if (argc == 7) {
        if (strcmp(argv[5], "--patch") != 0) die("expected --patch", argv[5]);
        patch_out = argv[6];
    }
    uint32_t na = 0, nb = 0;
    uint64_t sa = 0, sb = 0;
    uint8_t *ma = load_manifest(argv[3], &na, &sa);
    uint8_t *mb = load_manifest(argv[4], &nb, &sb);
    const uint8_t *A = ma + CDC_HDR, *B = mb + CDC_HDR;
    uint32_t *alen = xmalloc((size_t)na * sizeof *alen);
    uint32_t *blen = xmalloc((size_t)(nb ? nb : 1) * sizeof *blen);
    for (uint32_t i = 0; i < na; i++) alen[i] = chunk_size(store, A + (size_t)i * 32);
    for (uint32_t i = 0; i < nb; i++) blen[i] = chunk_size(store, B + (size_t)i * 32);

    // Greedy chunk alignment: equal hashes are equal bytes, so a run of equal
    // chunks becomes one copy op; on a mismatch resync on the next anchor
    // within a bounded look-ahead, else emit B's chunk as data.
    OpList ops = {0};
    uint32_t i = 0, j = 0;
    uint64_t aoff = 0, boff = 0;
    double t0 = now_s();
    while (j < nb) {
        if (i < na && memcmp(A + (size_t)i * 32, B + (size_t)j * 32, 32) == 0) {
            uint64_t start_a = aoff, len = 0;
            while (i < na && j < nb && memcmp(A + (size_t)i * 32, B + (size_t)j * 32, 32) == 0) {
                len += blen[j]; aoff += alen[i]; boff += blen[j]; i++; j++;
            }
            op_push(&ops, 0, start_a, len, NULL);
            continue;
        }
        int skip_a = -1, skip_b = -1;
        if (i < na) {
            for (int k = 1; k <= 64 && i + (uint32_t)k < na; k++)
                if (memcmp(A + (size_t)(i + k) * 32, B + (size_t)j * 32, 32) == 0) { skip_a = k; break; }
            for (int k = 1; k <= 64 && j + (uint32_t)k < nb; k++)
                if (memcmp(A + (size_t)i * 32, B + (size_t)(j + k) * 32, 32) == 0) { skip_b = k; break; }
        }
        if (skip_b >= 0 && (skip_a < 0 || skip_b <= skip_a)) {
            for (int k = 0; k < skip_b; k++) {
                op_push(&ops, 1, 0, blen[j], B + (size_t)j * 32);
                boff += blen[j]; j++;
            }
        } else if (skip_a >= 0) {
            for (int k = 0; k < skip_a; k++) aoff += alen[i++];
        } else {
            op_push(&ops, 1, 0, blen[j], B + (size_t)j * 32);
            boff += blen[j]; j++;
        }
        if (ops.n > XDF_MAX_OPS) die("too many ops", NULL);
    }
    if (boff != sb) die("internal: ops do not cover B", NULL);
    double t1 = now_s();

    uint64_t copy_bytes = 0, data_bytes = 0, a_used = 0;
    uint32_t n_copy = 0, n_data = 0;
    for (uint32_t k = 0; k < ops.n; k++) {
        if (ops.ops[k].kind == 0) { copy_bytes += ops.ops[k].len; a_used += ops.ops[k].len; n_copy++; }
        else { data_bytes += ops.ops[k].len; n_data++; }
    }
    (void)a_used;
    printf("diff: A %u chunks (%llu B), B %u chunks (%llu B): %u copy ops (%llu B), %u data chunks (%llu B)\n",
           na, (unsigned long long)sa, nb, (unsigned long long)sb, n_copy,
           (unsigned long long)copy_bytes, n_data, (unsigned long long)data_bytes);
    // Changed ranges of B = maximal runs of data ops.
    uint64_t off = 0;
    uint32_t nr = 0;
    for (uint32_t k = 0; k < ops.n; k++) {
        if (ops.ops[k].kind == 1) {
            uint64_t start = off, len = 0;
            while (k < ops.n && ops.ops[k].kind == 1) { len += ops.ops[k].len; off += ops.ops[k].len; k++; }
            k--;
            printf("  B [%llu, %llu) %llu B\n", (unsigned long long)start,
                   (unsigned long long)(start + len), (unsigned long long)len);
            nr++;
        } else off += ops.ops[k].len;
    }
    printf("changed B ranges: %u | unchanged %.2f%% of B | %.3f ms\n", nr,
           sb ? 100.0 * (double)copy_bytes / (double)sb : 100.0, (t1 - t0) * 1e3);
    if (patch_out) {
        size_t psz = XDF_HDR + (size_t)ops.n * XDF_OP;
        uint8_t *blob = xmalloc(psz);
        memset(blob, 0, psz);
        memcpy(blob, "XDF1", 4);
        put_u32(blob + 4, 1);
        put_u32(blob + 12, ops.n);
        put_u64(blob + 20, sa);
        put_u64(blob + 28, sb);
        memcpy(blob + 36, mb + 28, 32);
        uint8_t *p = blob + XDF_HDR;
        for (uint32_t k = 0; k < ops.n; k++, p += XDF_OP) {
            put_u32(p, ops.ops[k].kind);
            put_u64(p + 8, ops.ops[k].off_a);
            put_u64(p + 16, ops.ops[k].len);
            memcpy(p + 24, ops.ops[k].hash, 32);
        }
        write_atomic(patch_out, blob, psz);
        printf("patch: %zu bytes (%u ops) vs full B (%llu B) = %.2f%%\n", psz, ops.n,
               (unsigned long long)sb, sb ? 100.0 * (double)psz / (double)sb : 0.0);
        free(blob);
    }
    printf("DIFF PASS\n");
    free(ops.ops); free(alen); free(blen); free(ma); free(mb);
    return 0;
}

static int cmd_apply(int argc, char **argv) {
    if (argc != 6) die("usage: xeno_vdiff apply <store_dir> <manifest_a> <patch> <out_b>", NULL);
    const char *store = argv[2];
    uint32_t na = 0;
    uint64_t sa = 0;
    uint8_t *ma = load_manifest(argv[3], &na, &sa);
    const uint8_t *A = ma + CDC_HDR;
    FILE *fp = fopen(argv[4], "rb");
    if (!fp) { free(ma); die("cannot open patch", argv[4]); }
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); free(ma); die("seek failed", argv[4]); }
    long pl = ftell(fp);
    if (pl < XDF_HDR) { fclose(fp); free(ma); die("patch too short", argv[4]); }
    rewind(fp);
    uint8_t *pb = xmalloc((size_t)pl);
    if (fread(pb, 1, (size_t)pl, fp) != (size_t)pl) { fclose(fp); free(pb); free(ma); die("short patch", argv[4]); }
    fclose(fp);
    if (memcmp(pb, "XDF1", 4) != 0 || get_u32(pb + 4) != 1 ||
        get_u32(pb + 8) != 0 || get_u32(pb + 16) != 0) {
        free(pb); free(ma); die("invalid patch header", argv[4]);
    }
    uint32_t nops = get_u32(pb + 12);
    uint64_t a_size = get_u64(pb + 20), b_size = get_u64(pb + 28);
    if (nops > XDF_MAX_OPS || a_size > CDC_MAX_ORIG || b_size > CDC_MAX_ORIG ||
        (uint64_t)pl != (uint64_t)XDF_HDR + (uint64_t)nops * XDF_OP) {
        free(pb); free(ma); die("patch limits/size mismatch", argv[4]);
    }
    if (a_size != sa) { free(pb); free(ma); die("patch does not match manifest A", argv[4]); }
    // A prefix offsets, for copy ops.
    uint64_t *aoff = xmalloc((size_t)(na ? na : 1) * sizeof *aoff);
    uint64_t acc = 0;
    for (uint32_t i = 0; i < na; i++) {
        aoff[i] = acc;
        acc += chunk_size(store, A + (size_t)i * 32);
    }
    if (acc != sa) { free(aoff); free(pb); free(ma); die("manifest A size mismatch", argv[3]); }
    const char *outp2 = argv[5];
    char *tmp = path_tmp(outp2);
    remove(tmp);
    FILE *fo = fopen(tmp, "wb");
    if (!fo) { free(tmp); free(aoff); free(pb); free(ma); die("cannot create temp output", outp2); }
    sha256_ctx whole;
    sha256_init(&whole);
    uint64_t total = 0;
    uint32_t ai = 0;
    double t0 = now_s();
    for (uint32_t k = 0; k < nops; k++) {
        const uint8_t *p = pb + XDF_HDR + (size_t)k * XDF_OP;
        uint32_t kind = get_u32(p);
        uint64_t oa = get_u64(p + 8), len = get_u64(p + 16);
        if (kind == 0) {
            uint64_t pos = oa, end = oa + len;
            if (end < oa || end > sa) { fclose(fo); remove(tmp); free(tmp); free(aoff); free(pb); free(ma); die("copy op out of range", NULL); }
            while (pos < end) {
                while (ai < na && aoff[ai] + chunk_size(store, A + (size_t)ai * 32) <= pos) ai++;
                if (ai >= na) { fclose(fo); remove(tmp); free(tmp); free(aoff); free(pb); free(ma); die("copy op past A", NULL); }
                uint32_t cl;
                uint8_t *cb = chunk_read(store, A + (size_t)ai * 32, &cl);
                uint64_t cs = aoff[ai], ce = cs + cl;
                uint64_t s = pos > cs ? pos : cs, e = end < ce ? end : ce;
                if (s < e && fwrite(cb + (s - cs), 1, (size_t)(e - s), fo) != (size_t)(e - s)) {
                    free(cb); fclose(fo); remove(tmp); free(tmp); free(aoff); free(pb); free(ma); die("write failed", outp2);
                }
                sha256_update(&whole, cb + (s - cs), (size_t)(e - s));
                total += e - s;
                pos = e;
                free(cb);
            }
        } else if (kind == 1) {
            uint32_t cl;
            uint8_t *cb = chunk_read(store, p + 24, &cl);
            if (cl != len || fwrite(cb, 1, cl, fo) != cl) {
                free(cb); fclose(fo); remove(tmp); free(tmp); free(aoff); free(pb); free(ma); die("data op write failed", outp2);
            }
            sha256_update(&whole, cb, cl);
            total += cl;
            free(cb);
        } else { fclose(fo); remove(tmp); free(tmp); free(aoff); free(pb); free(ma); die("unknown op kind", NULL); }
    }
    double t1 = now_s();
    if (total != b_size) { fclose(fo); remove(tmp); free(tmp); free(aoff); free(pb); free(ma); die("output size mismatch", outp2); }
    uint8_t got[32];
    sha256_final(&whole, got);
    if (memcmp(got, pb + 36, 32) != 0) {
        fclose(fo); remove(tmp); free(tmp); free(aoff); free(pb); free(ma);
        die("whole-file SHA-256 mismatch (patch or store corrupted)", outp2);
    }
    if (fclose(fo) != 0) { remove(tmp); free(tmp); free(aoff); free(pb); free(ma); die("close failed", outp2); }
    remove(outp2);
    if (rename(tmp, outp2) != 0) { remove(tmp); free(tmp); free(aoff); free(pb); free(ma); die("rename failed", outp2); }
    printf("applied %u ops (%llu B) -> %s in %.3f ms | whole sha256 OK\n", nops,
           (unsigned long long)total, outp2, (t1 - t0) * 1e3);
    printf("APPLY PASS\n");
    free(tmp); free(aoff); free(pb); free(ma);
    return 0;
}

// ---- three-way merge (diff3 over chunk hashes) ----
// CDC is deterministic on content, so equal bytes always produce equal chunk
// sequences: a chunk-level diff3 is exact for content equality.
static void align_matches(const uint8_t *A, uint32_t na, const uint8_t *B, uint32_t nb,
                          int32_t *match) {
    for (uint32_t i = 0; i < na; i++) match[i] = -1;
    uint32_t i = 0, j = 0;
    while (j < nb) {
        if (i < na && memcmp(A + (size_t)i * 32, B + (size_t)j * 32, 32) == 0) {
            match[i++] = (int32_t)j++;
            continue;
        }
        int skip_a = -1, skip_b = -1;
        if (i < na) {
            for (int k = 1; k <= 64 && i + (uint32_t)k < na; k++)
                if (memcmp(A + (size_t)(i + k) * 32, B + (size_t)j * 32, 32) == 0) { skip_a = k; break; }
            for (int k = 1; k <= 64 && j + (uint32_t)k < nb; k++)
                if (memcmp(A + (size_t)i * 32, B + (size_t)(j + k) * 32, 32) == 0) { skip_b = k; break; }
        }
        if (skip_b >= 0 && (skip_a < 0 || skip_b <= skip_a)) j += (uint32_t)skip_b;
        else if (skip_a >= 0) i += (uint32_t)skip_a;
        else j++;
    }
}

static int seq_eq(const uint8_t *a, uint32_t na, const uint8_t *b, uint32_t nb) {
    return na == nb && (na == 0 || memcmp(a, b, (size_t)na * 32) == 0);
}

typedef struct { uint8_t *h; uint32_t n, cap; } HashList;

static void hl_push(HashList *l, const uint8_t *h) {
    if (l->n == l->cap) {
        l->cap = l->cap ? l->cap * 2 : 64;
        l->h = realloc(l->h, (size_t)l->cap * 32);
        if (!l->h) die("out of memory", NULL);
    }
    memcpy(l->h + (size_t)l->n * 32, h, 32);
    l->n++;
}

static void hl_push_seq(HashList *l, const uint8_t *h, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) hl_push(l, h + (size_t)i * 32);
}

static uint64_t *prefix_offsets(uint32_t n, const uint32_t *len) {
    uint64_t *off = xmalloc((size_t)(n + 1) * sizeof *off);
    off[0] = 0;
    for (uint32_t i = 0; i < n; i++) off[i + 1] = off[i] + len[i];
    return off;
}

static uint32_t *manifest_chunk_sizes(const char *store, const uint8_t *h, uint32_t n) {
    uint32_t *len = xmalloc((size_t)(n ? n : 1) * sizeof *len);
    for (uint32_t i = 0; i < n; i++) len[i] = chunk_size(store, h + (size_t)i * 32);
    return len;
}

static int cmd_merge(int argc, char **argv) {
    int prefer = 0; // 0 = conflicts are fatal, 1 = take ours, 2 = take theirs
    if (argc == 9) {
        if (strcmp(argv[7], "--prefer") != 0) die("expected --prefer", argv[7]);
        if (!strcmp(argv[8], "ours")) prefer = 1;
        else if (!strcmp(argv[8], "theirs")) prefer = 2;
        else die("expected ours or theirs", argv[8]);
        argc = 7;
    }
    if (argc != 7)
        die("usage: xeno_vdiff merge <store_dir> <manifest_base> <manifest_ours> <manifest_theirs> <out_manifest> [--prefer ours|theirs]", NULL);
    const char *store = argv[2];
    uint32_t nb = 0, no = 0, nt = 0;
    uint64_t sb = 0, so = 0, st = 0;
    uint8_t *mb = load_manifest(argv[3], &nb, &sb);
    uint8_t *mo = load_manifest(argv[4], &no, &so);
    uint8_t *mt = load_manifest(argv[5], &nt, &st);
    const uint8_t *B = mb + CDC_HDR, *O = mo + CDC_HDR, *T = mt + CDC_HDR;
    uint32_t *blen = manifest_chunk_sizes(store, B, nb);
    uint32_t *olen = manifest_chunk_sizes(store, O, no);
    uint32_t *tlen = manifest_chunk_sizes(store, T, nt);
    uint64_t *boff = prefix_offsets(nb, blen);
    uint64_t *ooff = prefix_offsets(no, olen);
    uint64_t *toff = prefix_offsets(nt, tlen);
    if (boff[nb] != sb) die("manifest base size mismatch", argv[3]);
    if (ooff[no] != so) die("manifest ours size mismatch", argv[4]);
    if (toff[nt] != st) die("manifest theirs size mismatch", argv[5]);
    int32_t *mO = xmalloc((size_t)(nb ? nb : 1) * sizeof *mO);
    int32_t *mT = xmalloc((size_t)(nb ? nb : 1) * sizeof *mT);
    align_matches(B, nb, O, no, mO);
    align_matches(B, nb, T, nt, mT);

    HashList merged = {0};
    uint32_t nconf = 0;
    uint32_t i = 0, jo = 0, jt = 0;
    for (;;) {
        // Next base chunk unchanged on both sides is a stable anchor.
        uint32_t i2 = i;
        while (i2 < nb && !(mO[i2] >= 0 && mT[i2] >= 0)) i2++;
        uint32_t eo = i2 < nb ? (uint32_t)mO[i2] : no;
        uint32_t et = i2 < nb ? (uint32_t)mT[i2] : nt;
        const uint8_t *rb = B + (size_t)i * 32, *ro = O + (size_t)jo * 32, *rt = T + (size_t)jt * 32;
        uint32_t lb = i2 - i, lo = eo - jo, lt = et - jt;
        if (seq_eq(ro, lo, rt, lt)) hl_push_seq(&merged, ro, lo);
        else if (seq_eq(ro, lo, rb, lb)) hl_push_seq(&merged, rt, lt);
        else if (seq_eq(rt, lt, rb, lb)) hl_push_seq(&merged, ro, lo);
        else {
            nconf++;
            printf("  CONFLICT base [%llu, %llu) | ours [%llu, %llu) (%u chunks) | theirs [%llu, %llu) (%u chunks)\n",
                   (unsigned long long)boff[i], (unsigned long long)boff[i2],
                   (unsigned long long)ooff[jo], (unsigned long long)ooff[eo], lo,
                   (unsigned long long)toff[jt], (unsigned long long)toff[et], lt);
            if (prefer == 1) hl_push_seq(&merged, ro, lo);
            else if (prefer == 2) hl_push_seq(&merged, rt, lt);
        }
        if (i2 >= nb) break;
        hl_push(&merged, B + (size_t)i2 * 32);
        i = i2 + 1;
        jo = eo + 1;
        jt = et + 1;
    }
    if (nconf && !prefer) {
        printf("merge: base %u | ours %u | theirs %u chunks | %u conflict(s), nothing written\n",
               nb, no, nt, nconf);
        printf("MERGE CONFLICT\n");
        free(mb); free(mo); free(mt);
        free(blen); free(olen); free(tlen);
        free(boff); free(ooff); free(toff);
        free(mO); free(mT); free(merged.h);
        return 1;
    }
    // Re-read every merged chunk: proves each one exists in the store and
    // matches its SHA-256, and yields the honest whole-file hash XCM1 needs.
    sha256_ctx whole;
    sha256_init(&whole);
    uint64_t total = 0;
    for (uint32_t k = 0; k < merged.n; k++) {
        uint32_t cl;
        uint8_t *cb = chunk_read(store, merged.h + (size_t)k * 32, &cl);
        sha256_update(&whole, cb, cl);
        total += cl;
        free(cb);
    }
    uint8_t wh[32];
    sha256_final(&whole, wh);
    size_t msz = CDC_HDR + (size_t)merged.n * 32;
    uint8_t *blob = xmalloc(msz);
    memset(blob, 0, CDC_HDR);
    memcpy(blob, "XCM1", 4);
    put_u32(blob + 4, 1);
    put_u32(blob + 12, merged.n);
    put_u64(blob + 20, total);
    memcpy(blob + 28, wh, 32);
    if (merged.n) memcpy(blob + CDC_HDR, merged.h, (size_t)merged.n * 32);
    write_atomic(argv[6], blob, msz);
    printf("merge: base %u | ours %u | theirs %u chunks -> %u merged (%llu B), %u conflict(s)%s\n",
           nb, no, nt, merged.n, (unsigned long long)total, nconf,
           nconf ? (prefer == 1 ? " resolved to ours" : " resolved to theirs") : "");
    printf("MERGE PASS\n");
    free(mb); free(mo); free(mt);
    free(blen); free(olen); free(tlen);
    free(boff); free(ooff); free(toff);
    free(mO); free(mT); free(merged.h); free(blob);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: xeno_vdiff diff|apply|merge ...\n");
        return 1;
    }
    if (!strcmp(argv[1], "diff")) return cmd_diff(argc, argv);
    if (!strcmp(argv[1], "apply")) return cmd_apply(argc, argv);
    if (!strcmp(argv[1], "merge")) return cmd_merge(argc, argv);
    die("unknown command", argv[1]);
    return 1;
}
