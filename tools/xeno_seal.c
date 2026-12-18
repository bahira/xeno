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
//   xeno_seal spot       <file> <manifest> <index>        (one chunk + proof)
//   xeno_seal proof      <manifest> <index>               (prints leaf + siblings)
//   xeno_seal check-proof <leaf_hex> <index> <leaves> <root_hex> [sibling_hex...]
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

static int cmd_verify(int argc, char **argv) {
    if (argc != 4) die("usage: xeno_seal verify <file> <manifest>", NULL);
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

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: xeno_seal seal|verify|spot|proof|check-proof ...\n");
        return 1;
    }
    if (!strcmp(argv[1], "seal")) return cmd_seal(argc, argv);
    if (!strcmp(argv[1], "verify")) return cmd_verify(argc, argv);
    if (!strcmp(argv[1], "spot")) return cmd_spot(argc, argv);
    if (!strcmp(argv[1], "proof")) return cmd_proof(argc, argv);
    if (!strcmp(argv[1], "check-proof")) return cmd_check_proof(argc, argv);
    die("unknown command", argv[1]);
    return 1;
}
