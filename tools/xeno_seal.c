// xeno_seal - tamper-evident page Merkle seal for large files (weight shards).
//
// The manifest stores the chunk size, file size, the Merkle root and the
// SHA-256 leaf hash of every fixed-size chunk (domain-separated: leaf =
// SHA-256(0x00 || chunk), node = SHA-256(0x01 || left || right); an odd node
// is carried up unchanged).  The root over the leaf list lets any third party
// audit a single page/chunk by reading only that chunk plus the manifest, and
// localizes which chunk changed after corruption.
//
//   xeno_seal seal       <file> <manifest> [chunk_size]   (default 4096)
//   xeno_seal verify     <file> <manifest>                (all chunks)
//   xeno_seal verify     --stream <file> <manifest>       (O(log n) memory)
//   xeno_seal spot       <file> <manifest> <index>        (one chunk + proof)
//   xeno_seal proof      <manifest> <index>               (prints leaf + siblings)
//   xeno_seal check-proof <leaf_hex> <index> <leaves> <root_hex> [sibling_hex...]
//   xeno_seal selftest                                   (frontier == merkle_root)
//
// Manifest (LE): header 68 bytes = "XSL1" | u32 version=1 | u32 chunk_size |
//   u32 leaf_count | u32 flags=0 | u64 reserved=0 | u64 file_size |
//   u8 root[32]; then leaf_count * 32-byte leaf hashes.
// Limits: chunk_size 1024..1048576, leaf_count <= 1048576.  seal/spot write
// nothing unless their checks pass.
#define _POSIX_C_SOURCE 200809L /* clock_gettime under -std=c11 on glibc */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <errno.h>
#include <time.h>
#include "../tests/sha256mini.h"

#define XSL_HDR 68
#define XSL_MIN_CHUNK 1024u
#define XSL_MAX_CHUNK 1048576u
#define XSL_MAX_LEAVES (1u << 20)

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static void die(const char *msg, const char *arg) {
    if (arg) fprintf(stderr, "xeno_seal: %s: %s\n", msg, arg);
    else fprintf(stderr, "xeno_seal: %s\n", msg);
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
static uint64_t ftell64(FILE *f) {
#ifdef _WIN32
    return (uint64_t)_ftelli64(f);
#else
    return (uint64_t)ftello(f);
#endif
}
static void seek64(FILE *f, uint64_t off) {
#ifdef _WIN32
    if (_fseeki64(f, (long long)off, SEEK_SET) != 0) die("seek failed", NULL);
#else
    if (fseeko(f, (off_t)off, SEEK_SET) != 0) die("seek failed", NULL);
#endif
}
static uint64_t file_size(FILE *f) {
    seek64(f, 0);
#ifdef _WIN32
    if (_fseeki64(f, 0, SEEK_END) != 0) die("seek failed", NULL);
#else
    if (fseeko(f, 0, SEEK_END) != 0) die("seek failed", NULL);
#endif
    uint64_t n = ftell64(f);
    seek64(f, 0);
    return n;
}
static int hexval(int c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}
static int parse_hex32(const char *s, uint8_t out[32]) {
    if (strlen(s) != 64) return 0;
    for (int i = 0; i < 32; i++) {
        int hi = hexval((unsigned char)s[2 * i]), lo = hexval((unsigned char)s[2 * i + 1]);
        if (hi < 0 || lo < 0) return 0;
        out[i] = (uint8_t)((hi << 4) | lo);
    }
    return 1;
}
static void leaf_hash(const uint8_t *data, size_t len, uint8_t out[32]) {
    uint8_t z = 0;
    sha256_ctx c;
    sha256_init(&c);
    sha256_update(&c, &z, 1);
    if (len) sha256_update(&c, data, len);
    sha256_final(&c, out);
}
static void node_hash(const uint8_t left[32], const uint8_t right[32], uint8_t out[32]) {
    uint8_t tag = 1;
    sha256_ctx c;
    sha256_init(&c);
    sha256_update(&c, &tag, 1);
    sha256_update(&c, left, 32);
    sha256_update(&c, right, 32);
    sha256_final(&c, out);
}

// Compute root from leaves (n >= 1); uses two buffers owned by caller.
static void merkle_root(const uint8_t *leaves, uint32_t n, uint8_t out[32]) {
    if (n == 0) {
        sha256_ctx c;
        sha256_init(&c);
        sha256_final(&c, out);
        return;
    }
    uint8_t *cur = xmalloc((size_t)n * 32);
    uint8_t *nxt = xmalloc((size_t)n * 32);
    memcpy(cur, leaves, (size_t)n * 32);
    uint32_t sz = n;
    while (sz > 1) {
        uint32_t nsz = (sz + 1) / 2;
        for (uint32_t j = 0; j < nsz; j++) {
            uint32_t a = 2 * j;
            if (a + 1 < sz) node_hash(cur + (size_t)a * 32, cur + (size_t)(a + 1) * 32,
                                      nxt + (size_t)j * 32);
            else memcpy(nxt + (size_t)j * 32, cur + (size_t)a * 32, 32);
        }
        memcpy(cur, nxt, (size_t)nsz * 32);
        sz = nsz;
    }
    memcpy(out, cur, 32);
    free(cur); free(nxt);
}

typedef struct {
    uint32_t chunk_size, leaf_count, flags;
    uint64_t file_size;
    uint8_t root[32];
    uint8_t *leaves;
} SealManifest;

static void manifest_free(SealManifest *m) { free(m->leaves); m->leaves = NULL; }

static void load_manifest(const char *path, SealManifest *m) {
    memset(m, 0, sizeof *m);
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open manifest", path);
    uint64_t fsz = file_size(f);
    uint8_t h[XSL_HDR];
    if (fsz < XSL_HDR || fread(h, 1, XSL_HDR, f) != XSL_HDR) {
        fclose(f); die("manifest too short", path);
    }
    if (memcmp(h, "XSL1", 4) != 0 || get_u32(h + 4) != 1 ||
        get_u32(h + 16) != 0 || get_u64(h + 20) != 0) {
        fclose(f); die("invalid manifest header", path);
    }
    m->chunk_size = get_u32(h + 8);
    m->leaf_count = get_u32(h + 12);
    m->file_size = get_u64(h + 28);
    memcpy(m->root, h + 36, 32);
    if (m->chunk_size < XSL_MIN_CHUNK || m->chunk_size > XSL_MAX_CHUNK ||
        m->leaf_count > XSL_MAX_LEAVES) {
        fclose(f); die("manifest limits exceeded", path);
    }
    uint64_t expect_leaves = m->file_size == 0 ? 0
        : (m->file_size + m->chunk_size - 1) / m->chunk_size;
    if (expect_leaves != m->leaf_count ||
        fsz != (uint64_t)XSL_HDR + (uint64_t)m->leaf_count * 32) {
        fclose(f); die("manifest size/count mismatch", path);
    }
    m->leaves = xmalloc((size_t)m->leaf_count * 32);
    if (m->leaf_count && fread(m->leaves, 32, m->leaf_count, f) != m->leaf_count) {
        fclose(f); manifest_free(m); die("short leaf list", path);
    }
    fclose(f);
    uint8_t root[32];
    merkle_root(m->leaves, m->leaf_count, root);
    if (memcmp(root, m->root, 32) != 0) {
        manifest_free(m); die("manifest root does not match its leaf hashes", path);
    }
}

static void write_file_atomic(const char *path, const uint8_t *buf, size_t n) {
    size_t l = strlen(path);
    char *tmp = xmalloc(l + 5);
    memcpy(tmp, path, l);
    memcpy(tmp + l, ".tmp", 5);
    remove(tmp);
    FILE *f = fopen(tmp, "wb");
    if (!f) { free(tmp); die("cannot create temp", path); }
    if (n && fwrite(buf, 1, n, f) != n) { fclose(f); remove(tmp); free(tmp); die("write failed", path); }
    if (fclose(f) != 0) { remove(tmp); free(tmp); die("close failed", path); }
    remove(path); /* Windows rename does not replace an existing file */
    if (rename(tmp, path) != 0) { remove(tmp); free(tmp); die("rename failed", path); }
    free(tmp);
}

static int cmd_seal(int argc, char **argv) {
    if (argc != 4 && argc != 5)
        die("usage: xeno_seal seal <file> <manifest> [chunk_size]", NULL);
    const char *path = argv[2], *mpath = argv[3];
    uint32_t cs = argc == 5 ? (uint32_t)strtoul(argv[4], NULL, 10) : 4096u;
    if (cs < XSL_MIN_CHUNK || cs > XSL_MAX_CHUNK)
        die("chunk_size must be 1024..1048576", NULL);
    FILE *fi = fopen(path, "rb");
    if (!fi) die("cannot open input", path);
    uint64_t fsz = file_size(fi);
    uint64_t nl = fsz == 0 ? 0 : (fsz + cs - 1) / cs;
    if (nl > XSL_MAX_LEAVES) { fclose(fi); die("too many chunks (max 1048576)", NULL); }
    uint32_t n = (uint32_t)nl;
    uint8_t *leaves = xmalloc((size_t)n * 32);
    uint8_t *buf = xmalloc(cs);
    double t0 = now_s();
    for (uint32_t i = 0; i < n; i++) {
        uint64_t off = (uint64_t)i * cs;
        uint64_t rem = fsz - off;
        size_t rl = (size_t)(rem < cs ? rem : cs);
        if (fread(buf, 1, rl, fi) != rl) { fclose(fi); die("short input", path); }
        leaf_hash(buf, rl, leaves + (size_t)i * 32);
    }
    fclose(fi);
    uint8_t root[32];
    merkle_root(leaves, n, root);
    uint64_t msz = (uint64_t)XSL_HDR + (uint64_t)n * 32;
    uint8_t *man = xmalloc((size_t)msz);
    memset(man, 0, XSL_HDR);
    memcpy(man, "XSL1", 4);
    put_u32(man + 4, 1);
    put_u32(man + 8, cs);
    put_u32(man + 12, n);
    put_u64(man + 28, fsz);
    memcpy(man + 36, root, 32);
    if (n) memcpy(man + XSL_HDR, leaves, (size_t)n * 32);
    write_file_atomic(mpath, man, (size_t)msz);
    double t1 = now_s();
    char hex[65];
    sha256_hex(root, hex);
    printf("sealed %llu bytes into %u chunks of %u | manifest %llu bytes | root %s | %.3f ms\n",
           (unsigned long long)fsz, n, cs, (unsigned long long)msz, hex,
           (t1 - t0) * 1e3);
    printf("SEAL PASS\n");
    free(leaves); free(buf); free(man);
    return 0;
}

static void file_check_size(FILE *fi, uint64_t expect, const char *path) {
#ifdef _WIN32
    if (_fseeki64(fi, 0, SEEK_END) != 0) die("seek failed", path);
    uint64_t got = (uint64_t)_ftelli64(fi);
#else
    if (fseeko(fi, 0, SEEK_END) != 0) die("seek failed", path);
    uint64_t got = (uint64_t)ftello(fi);
#endif
    seek64(fi, 0);
    if (got != expect) die("file size differs from manifest", path);
}

// Streaming Merkle frontier: O(log n) memory instead of a full level copy.
// Invariant: after i leaves, present[level] holds the left-complete subtree
// covering the most recent 2^level leaves, for the levels of the binary
// decomposition of i (ascending).  finish() folds them right to left, which is
// exactly the level-by-level tree with odd nodes carried up (proved by the
// `selftest` command against merkle_root for n = 0..512).
typedef struct { uint8_t v[64][32]; uint8_t present[64]; } Frontier;

static void frontier_init(Frontier *fr) { memset(fr, 0, sizeof *fr); }

static void frontier_add(Frontier *fr, const uint8_t leaf[32]) {
    uint8_t cur[32], tmp[32];
    memcpy(cur, leaf, 32);
    int level = 0;
    while (fr->present[level]) {
        node_hash(fr->v[level], cur, tmp);   // earlier leaves are on the left
        memcpy(cur, tmp, 32);
        fr->present[level] = 0;
        level++;
    }
    memcpy(fr->v[level], cur, 32);
    fr->present[level] = 1;
}

static void frontier_root(Frontier *fr, uint32_t n, uint8_t out[32]) {
    if (n == 0) { merkle_root(NULL, 0, out); return; }
    uint8_t cur[32], tmp[32];
    int have = 0;
    for (int level = 0; level < 64; level++) {
        if (!fr->present[level]) continue;
        if (!have) { memcpy(cur, fr->v[level], 32); have = 1; }
        else { node_hash(fr->v[level], cur, tmp); memcpy(cur, tmp, 32); }
    }
    memcpy(out, cur, 32);
}

// Exhaustive proof that the streaming frontier equals the level-by-level root.
static int cmd_selftest(void) {
    for (uint32_t n = 0; n <= 512; n++) {
        uint8_t *leaves = xmalloc((size_t)(n ? n : 1) * 32);
        memset(leaves, 0, (size_t)(n ? n : 1) * 32);
        Frontier fr;
        frontier_init(&fr);
        uint64_t s = 0x1234567890ABCDEFULL;
        for (uint32_t i = 0; i < n; i++) {
            for (int b = 0; b < 32; b++) {
                s ^= s << 13; s ^= s >> 7; s ^= s << 17;
                leaves[(size_t)i * 32 + b] = (uint8_t)s;
            }
            frontier_add(&fr, leaves + (size_t)i * 32);
        }
        uint8_t a[32], b[32];
        merkle_root(leaves, n, a);
        frontier_root(&fr, n, b);
        free(leaves);
        if (memcmp(a, b, 32) != 0) {
            printf("selftest: frontier root differs at n=%u\n", n);
            printf("SELFTEST FAIL\n");
            return 1;
        }
    }
    printf("selftest: frontier == merkle_root for n = 0..512\n");
    printf("SELFTEST PASS\n");
    return 0;
}

static int cmd_verify_stream(int argc, char **argv) {
    if (argc != 4) die("usage: xeno_seal verify --stream <file> <manifest>", NULL);
    const char *path = argv[2], *mpath = argv[3];
    FILE *fm = fopen(mpath, "rb");
    if (!fm) die("cannot open manifest", mpath);
    uint64_t msz = file_size(fm);
    uint8_t h[XSL_HDR];
    if (msz < XSL_HDR || fread(h, 1, XSL_HDR, fm) != XSL_HDR) { fclose(fm); die("manifest too short", mpath); }
    if (memcmp(h, "XSL1", 4) != 0 || get_u32(h + 4) != 1 ||
        get_u32(h + 16) != 0 || get_u64(h + 20) != 0) { fclose(fm); die("invalid manifest header", mpath); }
    uint32_t cs = get_u32(h + 8), n = get_u32(h + 12);
    uint64_t fsz_man = get_u64(h + 28);
    uint8_t want_root[32];
    memcpy(want_root, h + 36, 32);
    if (cs < XSL_MIN_CHUNK || cs > XSL_MAX_CHUNK || n > XSL_MAX_LEAVES) { fclose(fm); die("manifest limits exceeded", mpath); }
    uint64_t expect_leaves = fsz_man == 0 ? 0 : (fsz_man + cs - 1) / cs;
    if (expect_leaves != n || msz != (uint64_t)XSL_HDR + (uint64_t)n * 32) { fclose(fm); die("manifest size/count mismatch", mpath); }
    FILE *fi = fopen(path, "rb");
    if (!fi) { fclose(fm); die("cannot open file", path); }
    file_check_size(fi, fsz_man, path);
    uint8_t *buf = xmalloc(cs), leaf[32], root[32];
    Frontier fr;
    frontier_init(&fr);
    uint32_t bad = 0, first_bad = 0;
    double t0 = now_s();
    for (uint32_t i = 0; i < n; i++) {
        uint64_t off = (uint64_t)i * cs;
        uint64_t rem = fsz_man - off;
        size_t rl = (size_t)(rem < cs ? rem : cs);
        if (fread(buf, 1, rl, fi) != rl) { fclose(fi); fclose(fm); free(buf); die("short read", path); }
        uint8_t stored[32];
        if (fread(stored, 1, 32, fm) != 32) { fclose(fi); fclose(fm); free(buf); die("short leaf list", mpath); }
        leaf_hash(buf, rl, leaf);
        if (memcmp(leaf, stored, 32) != 0) {
            if (!bad) first_bad = i;
            bad++;
            printf("chunk %u: SHA-256 MISMATCH\n", i);
        }
        frontier_add(&fr, stored);
    }
    fclose(fi);
    fclose(fm);
    double t1 = now_s();
    free(buf);
    frontier_root(&fr, n, root);
    if (bad) {
        printf("verify --stream: %u/%u chunks damaged, first at %u in %.3f ms\n",
               bad, n, first_bad, (t1 - t0) * 1e3);
        printf("VERIFY FAIL\n");
        return 1;
    }
    if (memcmp(root, want_root, 32) != 0) {
        char a[65], b[65];
        sha256_hex(want_root, a);
        sha256_hex(root, b);
        printf("verify --stream: root mismatch: manifest says %s, leaves give %s\n", a, b);
        printf("VERIFY FAIL\n");
        return 1;
    }
    printf("verify --stream: %u/%u chunks and the root match, O(log n) memory, in %.3f ms\n",
           n, n, (t1 - t0) * 1e3);
    printf("VERIFY PASS\n");
    return 0;
}

static int cmd_verify(int argc, char **argv) {
    if (argc == 5 && !strcmp(argv[2], "--stream")) {
        char *a[4] = { argv[0], (char *)"verify", argv[3], argv[4] };
        return cmd_verify_stream(4, a);
    }
    if (argc != 4) die("usage: xeno_seal verify [--stream] <file> <manifest>", NULL);
    SealManifest m;
    load_manifest(argv[3], &m);
    FILE *fi = fopen(argv[2], "rb");
    if (!fi) { manifest_free(&m); die("cannot open file", argv[2]); }
    file_check_size(fi, m.file_size, argv[2]);
    uint8_t *buf = xmalloc(m.chunk_size);
    uint32_t bad = 0, first_bad = 0;
    double t0 = now_s();
    for (uint32_t i = 0; i < m.leaf_count; i++) {
        uint64_t off = (uint64_t)i * m.chunk_size;
        uint64_t rem = m.file_size - off;
        size_t rl = (size_t)(rem < m.chunk_size ? rem : m.chunk_size);
        if (fread(buf, 1, rl, fi) != rl) {
            fclose(fi); manifest_free(&m); free(buf); die("short read", argv[2]);
        }
        uint8_t h[32];
        leaf_hash(buf, rl, h);
        if (memcmp(h, m.leaves + (size_t)i * 32, 32) != 0) {
            if (!bad) first_bad = i;
            bad++;
            printf("chunk %u: SHA-256 MISMATCH\n", i);
        }
    }
    fclose(fi);
    double t1 = now_s();
    free(buf);
    if (bad) {
        printf("verify: %u/%u chunks damaged, first at %u in %.3f ms\n",
               bad, m.leaf_count, first_bad, (t1 - t0) * 1e3);
        manifest_free(&m);
        printf("VERIFY FAIL\n");
        return 1;
    }
    printf("verify: %u/%u chunks match leaf hashes and root in %.3f ms\n",
           m.leaf_count, m.leaf_count, (t1 - t0) * 1e3);
    manifest_free(&m);
    printf("VERIFY PASS\n");
    return 0;
}

// Generic path function: out siblings (max 32) and count.
static uint32_t proof_path(const uint8_t *leaves, uint32_t n, uint32_t idx,
                           uint8_t sibs[32][32]) {
    uint32_t sz = n, cur_idx = idx, ns = 0;
    uint8_t *cur = xmalloc((size_t)n * 32);
    uint8_t *nxt = xmalloc((size_t)n * 32);
    memcpy(cur, leaves, (size_t)n * 32);
    while (sz > 1) {
        uint32_t sib = cur_idx ^ 1;
        if (sib < sz && ns < 32) {
            memcpy(sibs[ns++], cur + (size_t)sib * 32, 32);
        }
        uint32_t nsz = (sz + 1) / 2;
        for (uint32_t j = 0; j < nsz; j++) {
            uint32_t a = 2 * j;
            if (a + 1 < sz) node_hash(cur + (size_t)a * 32, cur + (size_t)(a + 1) * 32,
                                      nxt + (size_t)j * 32);
            else memcpy(nxt + (size_t)j * 32, cur + (size_t)a * 32, 32);
        }
        memcpy(cur, nxt, (size_t)nsz * 32);
        sz = nsz;
        cur_idx /= 2;
    }
    free(cur); free(nxt);
    return ns;
}

static int verify_path(const uint8_t leaf[32], uint32_t idx, uint32_t n,
                       const uint8_t root[32], const uint8_t sibs[][32], uint32_t ns) {
    if (n == 0 || idx >= n) return 0;
    uint8_t cur[32], tmp[32];
    memcpy(cur, leaf, 32);
    uint32_t sz = n, cur_idx = idx, si = 0;
    while (sz > 1) {
        uint32_t sib = cur_idx ^ 1;
        if (sib < sz) {
            if (si >= ns) return 0;
            if ((cur_idx & 1) == 0) node_hash(cur, sibs[si], tmp);
            else node_hash(sibs[si], cur, tmp);
            memcpy(cur, tmp, 32);
            si++;
        }
        sz = (sz + 1) / 2;
        cur_idx /= 2;
    }
    return si == ns && memcmp(cur, root, 32) == 0;
}

static int cmd_proof(int argc, char **argv) {
    if (argc != 4) die("usage: xeno_seal proof <manifest> <index>", NULL);
    SealManifest m;
    load_manifest(argv[2], &m);
    char *end = NULL;
    unsigned long idx = strtoul(argv[3], &end, 10);
    if (!end || *end || idx >= m.leaf_count) {
        manifest_free(&m); die("index out of range", argv[3]);
    }
    uint8_t sibs[32][32];
    uint32_t ns = proof_path(m.leaves, m.leaf_count, (uint32_t)idx, sibs);
    char roothex[65], leafhex[65];
    sha256_hex(m.root, roothex);
    sha256_hex(m.leaves + idx * 32, leafhex);
    printf("PROOF index=%lu leaves=%u root=%s leaf=%s\n",
           idx, m.leaf_count, roothex, leafhex);
    for (uint32_t i = 0; i < ns; i++) {
        char sibhex[65];
        sha256_hex(sibs[i], sibhex);
        printf("SIB %s\n", sibhex);
    }
    manifest_free(&m);
    printf("PROOF PASS\n");
    return 0;
}

static int cmd_check_proof(int argc, char **argv) {
    if (argc < 6)
        die("usage: xeno_seal check-proof <leaf_hex> <index> <leaves> <root_hex> [siblings...]", NULL);
    uint8_t leaf[32], root[32];
    if (!parse_hex32(argv[2], leaf) || !parse_hex32(argv[5], root))
        die("bad hex hash", NULL);
    char *e1 = NULL, *e2 = NULL;
    unsigned long idx = strtoul(argv[3], &e1, 10);
    unsigned long n = strtoul(argv[4], &e2, 10);
    if (!e1 || *e1 || !e2 || *e2 || n == 0 || n > XSL_MAX_LEAVES || idx >= n)
        die("bad index/leaves", NULL);
    uint32_t ns = (uint32_t)(argc - 6);
    if (ns > 32) die("too many siblings", NULL);
    uint8_t sibs[32][32];
    for (uint32_t i = 0; i < ns; i++)
        if (!parse_hex32(argv[6 + i], sibs[i])) die("bad sibling hex", NULL);
    if (!verify_path(leaf, (uint32_t)idx, (uint32_t)n, root, sibs, ns)) {
        printf("check-proof: path does NOT reach root\n");
        printf("CHECK FAIL\n");
        return 1;
    }
    printf("check-proof: leaf %lu/%lu reaches root with %u siblings\n", idx, n, ns);
    printf("CHECK PASS\n");
    return 0;
}

static int cmd_spot(int argc, char **argv) {
    if (argc != 5) die("usage: xeno_seal spot <file> <manifest> <index>", NULL);
    SealManifest m;
    load_manifest(argv[3], &m);
    char *end = NULL;
    unsigned long idx = strtoul(argv[4], &end, 10);
    if (!end || *end || idx >= m.leaf_count) {
        manifest_free(&m); die("index out of range", argv[4]);
    }
    FILE *fi = fopen(argv[2], "rb");
    if (!fi) { manifest_free(&m); die("cannot open file", argv[2]); }
    file_check_size(fi, m.file_size, argv[2]);
    uint64_t off = (uint64_t)idx * m.chunk_size;
    uint64_t rem = m.file_size - off;
    size_t rl = (size_t)(rem < m.chunk_size ? rem : m.chunk_size);
    uint8_t *buf = xmalloc(rl ? rl : 1);
    seek64(fi, off);
    if (rl && fread(buf, 1, rl, fi) != rl) {
        fclose(fi); manifest_free(&m); free(buf); die("short read", argv[2]);
    }
    fclose(fi);
    uint8_t h[32], sibs[32][32];
    leaf_hash(buf, rl, h);
    free(buf);
    if (memcmp(h, m.leaves + idx * 32, 32) != 0) {
        manifest_free(&m);
        printf("spot chunk %lu: leaf MISMATCH\n", idx);
        printf("SPOT FAIL\n");
        return 1;
    }
    uint32_t ns = proof_path(m.leaves, m.leaf_count, (uint32_t)idx, sibs);
    if (!verify_path(h, (uint32_t)idx, m.leaf_count, m.root, sibs, ns)) {
        manifest_free(&m);
        printf("spot chunk %lu: inclusion proof FAILED\n", idx);
        printf("SPOT FAIL\n");
        return 1;
    }
    printf("spot chunk %lu/%u: leaf OK, inclusion proof OK (%u siblings, read %zu bytes of %llu)\n",
           idx, m.leaf_count, ns, rl, (unsigned long long)m.file_size);
    manifest_free(&m);
    printf("SPOT PASS\n");
    return 0;
}

// --- multiproof: one proof for many leaves ---
//
// XMP1 (LE): "XMP1" | u32 ver=1 | u32 leaves | u32 n_idx | u32 n_nodes |
//   u32 flags=0 | u32 reserved=0 | root[32] | indices[n_idx] u32 |
//   nodes[n_nodes] = (u32 level, u32 pos, hash[32]), sorted by (level, pos).
// The nodes are the union of the inclusion paths, so verifying k leaves costs
// k leaves + the shared nodes instead of k separate sibling lists.
#define XMP_HDR 60
#define XMP_MAX_IDX 64
#define XMP_MAX_NODES 2048

typedef struct { uint32_t level, pos; uint8_t h[32]; } MpNode;

static uint32_t level_size(uint32_t n, uint32_t lv) {
    for (uint32_t i = 0; i < lv && n > 1; i++) n = (n + 1) / 2;
    return n;
}

static int mp_node_exists(const MpNode *a, uint32_t n, uint32_t lv, uint32_t pos) {
    for (uint32_t i = 0; i < n; i++) if (a[i].level == lv && a[i].pos == pos) return 1;
    return 0;
}

static int mp_node_find(const MpNode *a, uint32_t n, uint32_t lv, uint32_t pos) {
    for (uint32_t i = 0; i < n; i++) if (a[i].level == lv && a[i].pos == pos) return (int)i;
    return -1;
}

static int mp_cmp(const void *x, const void *y) {
    const MpNode *a = (const MpNode *)x, *b = (const MpNode *)y;
    if (a->level != b->level) return a->level < b->level ? -1 : 1;
    if (a->pos != b->pos) return a->pos < b->pos ? -1 : 1;
    return 0;
}

static uint32_t collect_multiproof(const uint8_t *leaves, uint32_t n,
                                   const uint32_t *idx, uint32_t ni,
                                   MpNode *out, uint32_t max_out) {
    uint8_t *cur = xmalloc((size_t)n * 32), *nxt = xmalloc((size_t)n * 32);
    memcpy(cur, leaves, (size_t)n * 32);
    uint32_t *ci = xmalloc((size_t)ni * sizeof *ci);
    for (uint32_t i = 0; i < ni; i++) ci[i] = idx[i];
    uint32_t sz = n, cnt = 0, lv = 0;
    while (sz > 1) {
        for (uint32_t i = 0; i < ni; i++) {
            uint32_t sib = ci[i] ^ 1;
            if (sib < sz && !mp_node_exists(out, cnt, lv, sib)) {
                if (cnt >= max_out) { free(cur); free(nxt); free(ci); return 0; }
                out[cnt].level = lv; out[cnt].pos = sib;
                memcpy(out[cnt].h, cur + (size_t)sib * 32, 32);
                cnt++;
            }
        }
        uint32_t nsz = (sz + 1) / 2;
        for (uint32_t j = 0; j < nsz; j++) {
            uint32_t a = 2 * j;
            if (a + 1 < sz) node_hash(cur + (size_t)a * 32, cur + (size_t)(a + 1) * 32,
                                      nxt + (size_t)j * 32);
            else memcpy(nxt + (size_t)j * 32, cur + (size_t)a * 32, 32);
        }
        memcpy(cur, nxt, (size_t)nsz * 32);
        for (uint32_t i = 0; i < ni; i++) ci[i] /= 2;
        sz = nsz; lv++;
    }
    free(cur); free(nxt); free(ci);
    qsort(out, cnt, sizeof *out, mp_cmp);
    return cnt;
}

static int cmd_multiproof(int argc, char **argv) {
    if (argc < 5) die("usage: xeno_seal multiproof <manifest> <out> <index...>", NULL);
    SealManifest m;
    load_manifest(argv[2], &m);
    uint32_t ni = (uint32_t)(argc - 4);
    if (ni > XMP_MAX_IDX) { manifest_free(&m); die("too many indices (max 64)", NULL); }
    uint32_t *idx = xmalloc((size_t)ni * sizeof *idx);
    for (uint32_t i = 0; i < ni; i++) {
        char *end = NULL;
        unsigned long v = strtoul(argv[4 + i], &end, 10);
        if (!end || *end || v >= m.leaf_count) {
            free(idx); manifest_free(&m); die("index out of range", argv[4 + i]);
        }
        for (uint32_t j = 0; j < i; j++) if (idx[j] == (uint32_t)v) {
            free(idx); manifest_free(&m); die("duplicate index", argv[4 + i]);
        }
        idx[i] = (uint32_t)v;
    }
    MpNode *nodes = xmalloc(XMP_MAX_NODES * sizeof *nodes);
    uint32_t nn = collect_multiproof(m.leaves, m.leaf_count, idx, ni, nodes, XMP_MAX_NODES);
    if (nn == 0 && m.leaf_count > 1) { free(nodes); free(idx); manifest_free(&m); die("node limit exceeded", NULL); }
    size_t sz = (size_t)XMP_HDR + 4 * (size_t)ni + 40 * (size_t)nn;
    uint8_t *blob = xmalloc(sz);
    memset(blob, 0, XMP_HDR);
    memcpy(blob, "XMP1", 4);
    put_u32(blob + 4, 1);
    put_u32(blob + 8, m.leaf_count);
    put_u32(blob + 12, ni);
    put_u32(blob + 16, nn);
    memcpy(blob + 28, m.root, 32);
    for (uint32_t i = 0; i < ni; i++) put_u32(blob + XMP_HDR + 4 * i, idx[i]);
    uint8_t *p = blob + XMP_HDR + 4 * (size_t)ni;
    for (uint32_t i = 0; i < nn; i++) {
        put_u32(p, nodes[i].level); put_u32(p + 4, nodes[i].pos);
        memcpy(p + 8, nodes[i].h, 32); p += 40;
    }
    write_file_atomic(argv[3], blob, sz);
    char hex[65];
    sha256_hex(m.root, hex);
    printf("multiproof leaves=%u indices=%u nodes=%u root=%s | %zu bytes\n",
           m.leaf_count, ni, nn, hex, sz);
    printf("MULTIPROOF PASS\n");
    free(blob); free(nodes); free(idx); manifest_free(&m);
    return 0;
}

static int verify_multiproof(uint32_t n, const uint32_t *idx, uint32_t ni,
                             const MpNode *nodes, uint32_t nn,
                             const uint32_t *lid, const uint8_t *lh, uint32_t nl,
                             const uint8_t root[32]) {
    if (n == 0 || ni == 0 || ni > XMP_MAX_IDX) return 0;
    for (uint32_t i = 0; i < ni; i++) {
        if (idx[i] >= n) return 0;
        for (uint32_t j = 0; j < i; j++) if (idx[i] == idx[j]) return 0;
    }
    if (nl != ni) return 0; /* every proven index needs its leaf */
    for (uint32_t i = 0; i < nl; i++) {
        if (lid[i] >= n) return 0;
        int found = 0;
        for (uint32_t j = 0; j < ni; j++) if (idx[j] == lid[i]) found = 1;
        if (!found) return 0;
        for (uint32_t j = 0; j < i; j++) if (lid[i] == lid[j]) return 0;
    }
    /* Trees of at most 2^20 leaves: at most 21 levels. */
    enum { MAXK = XMP_MAX_IDX + XMP_MAX_NODES + 32 };
    static MpNode K[MAXK]; /* static: keeps the stack small; process is single-shot */
    uint8_t used[XMP_MAX_NODES] = {0};
    uint32_t kn = 0;
    for (uint32_t i = 0; i < nl; i++) {
        K[kn].level = 0; K[kn].pos = lid[i]; memcpy(K[kn].h, lh + (size_t)i * 32, 32); kn++;
    }
    uint32_t sz = n, lv = 0;
    while (sz > 1) {
        uint32_t snap = kn;
        for (uint32_t i = 0; i < snap; i++) {
            if (K[i].level != lv) continue;
            uint32_t pos = K[i].pos, sib = pos ^ 1;
            uint8_t parent[32];
            if (sib < sz) {
                int k = -1;
                for (uint32_t j = 0; j < kn; j++) if (K[j].level == lv && K[j].pos == sib) { k = (int)j; break; }
                int pi = mp_node_find(nodes, nn, lv, sib);
                const uint8_t *sh;
                if (k >= 0) sh = K[k].h;
                else { if (pi < 0) return 0; sh = nodes[pi].h; }
                /* A proof node that another path already brought into K is
                 * still part of the proof: it must agree with K and be
                 * marked, so a tampered duplicate cannot slip through. */
                if (pi >= 0) {
                    if (k >= 0 && memcmp(K[k].h, nodes[pi].h, 32) != 0) return 0;
                    used[pi] = 1;
                }
                if ((pos & 1) == 0) node_hash(K[i].h, sh, parent); else node_hash(sh, K[i].h, parent);
            } else memcpy(parent, K[i].h, 32);
            uint32_t pp = pos / 2;
            int k = -1;
            for (uint32_t j = 0; j < kn; j++) if (K[j].level == lv + 1 && K[j].pos == pp) { k = (int)j; break; }
            if (k >= 0) { if (memcmp(K[k].h, parent, 32) != 0) return 0; }
            else {
                if (kn >= MAXK) return 0;
                K[kn].level = lv + 1; K[kn].pos = pp; memcpy(K[kn].h, parent, 32); kn++;
            }
        }
        sz = level_size(n, ++lv);
    }
    for (uint32_t i = 0; i < nn; i++) if (!used[i]) return 0; /* no extra nodes */
    for (uint32_t j = 0; j < kn; j++)
        if (K[j].level == lv && K[j].pos == 0) return memcmp(K[j].h, root, 32) == 0;
    return 0;
}

static int cmd_check_multiproof(int argc, char **argv) {
    if (argc < 4) die("usage: xeno_seal check-multiproof <proof> <index:leaf_hex>...", NULL);
    FILE *f = fopen(argv[2], "rb");
    if (!f) die("cannot open proof", argv[2]);
    uint64_t fsz = file_size(f);
    uint8_t h[XMP_HDR];
    if (fsz < XMP_HDR || fread(h, 1, XMP_HDR, f) != XMP_HDR) { fclose(f); die("proof too short", argv[2]); }
    if (memcmp(h, "XMP1", 4) != 0 || get_u32(h + 4) != 1 ||
        get_u32(h + 20) != 0 || get_u32(h + 24) != 0) { fclose(f); die("invalid proof header", argv[2]); }
    uint32_t n = get_u32(h + 8), ni = get_u32(h + 12), nn = get_u32(h + 16);
    uint8_t root[32]; memcpy(root, h + 28, 32);
    if (n == 0 || n > XSL_MAX_LEAVES || ni == 0 || ni > XMP_MAX_IDX || nn > XMP_MAX_NODES ||
        fsz != (uint64_t)XMP_HDR + 4ull * ni + 40ull * nn) { fclose(f); die("proof limits/size mismatch", argv[2]); }
    uint32_t *idx = xmalloc((size_t)ni * sizeof *idx);
    MpNode *nodes = xmalloc((size_t)nn * sizeof *nodes);
    uint8_t *raw = xmalloc(4 * (size_t)ni + 40 * (size_t)nn);
    if (fread(raw, 1, 4 * (size_t)ni + 40 * (size_t)nn, f) != 4 * (size_t)ni + 40 * (size_t)nn) {
        fclose(f); free(raw); free(idx); free(nodes); die("short proof body", argv[2]);
    }
    fclose(f);
    for (uint32_t i = 0; i < ni; i++) idx[i] = get_u32(raw + 4 * i);
    const uint8_t *p = raw + 4 * (size_t)ni;
    for (uint32_t i = 0; i < nn; i++, p += 40) {
        nodes[i].level = get_u32(p); nodes[i].pos = get_u32(p + 4);
        memcpy(nodes[i].h, p + 8, 32);
        if (nodes[i].pos >= level_size(n, nodes[i].level)) {
            free(raw); free(idx); free(nodes); die("node position out of range", argv[2]);
        }
    }
    free(raw);
    uint32_t nl = (uint32_t)(argc - 3);
    uint32_t *lid = xmalloc((size_t)nl * sizeof *lid);
    uint8_t *lh = xmalloc((size_t)nl * 32);
    for (uint32_t i = 0; i < nl; i++) {
        const char *a = argv[3 + i];
        const char *colon = strchr(a, ':');
        if (!colon) { free(lid); free(lh); free(idx); free(nodes); die("expected index:leaf_hex", a); }
        char num[32]; size_t l = (size_t)(colon - a);
        if (l == 0 || l >= sizeof num) { free(lid); free(lh); free(idx); free(nodes); die("bad index", a); }
        memcpy(num, a, l); num[l] = 0;
        char *end = NULL;
        unsigned long v = strtoul(num, &end, 10);
        if (!end || *end || v > 0xFFFFFFFFul || !parse_hex32(colon + 1, lh + (size_t)i * 32)) {
            free(lid); free(lh); free(idx); free(nodes); die("bad index:leaf_hex", a);
        }
        lid[i] = (uint32_t)v;
    }
    int ok = verify_multiproof(n, idx, ni, nodes, nn, lid, lh, nl, root);
    free(lid); free(lh); free(idx); free(nodes);
    if (!ok) {
        printf("check-multiproof: proof does NOT reach root\n");
        printf("CHECK FAIL\n");
        return 1;
    }
    printf("check-multiproof: %u leaves reach root (%u indices, %u shared nodes)\n", nl, ni, nn);
    printf("CHECK PASS\n");
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: xeno_seal seal|verify|spot|proof|check-proof|multiproof|check-multiproof ...\n");
        return 1;
    }
    if (!strcmp(argv[1], "seal")) return cmd_seal(argc, argv);
    if (!strcmp(argv[1], "verify")) return cmd_verify(argc, argv);
    if (!strcmp(argv[1], "spot")) return cmd_spot(argc, argv);
    if (!strcmp(argv[1], "proof")) return cmd_proof(argc, argv);
    if (!strcmp(argv[1], "check-proof")) return cmd_check_proof(argc, argv);
    if (!strcmp(argv[1], "multiproof")) return cmd_multiproof(argc, argv);
    if (!strcmp(argv[1], "check-multiproof")) return cmd_check_multiproof(argc, argv);
    if (!strcmp(argv[1], "selftest") && argc == 2) return cmd_selftest();
    die("unknown command", argv[1]);
    return 1;
}
