// xeno_stream - seekable block-framed compressed stream (.xbs, XBS1).
//
// A large file is cut into fixed-size blocks, each compressed independently with
// the XN27 auto-router.  Every block stores SHA-256 of its stored bytes and of
// its raw bytes, so decode/extract verify before use and a corrupted block is
// loud.  The index is written after the payloads; extraction reads only the
// index entries and payload blocks covering the requested byte range, in a
// fixed working set (one block), not the whole file.
//
//   xeno_stream encode <in> <out> [block_size]   (default 65536, 4096..1048576)
//   xeno_stream decode <in> <out>
//   xeno_stream extract <in> <out> <offset> <length>
//   xeno_stream info <in>
//
// Header (80 bytes LE): "XBS1" | u32 version=1 | u32 flags=0 | u32 block_size |
//   u32 n_blocks | u32 reserved=0 | u64 orig_size | u64 index_off |
//   u64 index_bytes | u8 sha256_original[32]
// Entry (80 bytes LE): u64 stored_off | u32 stored_len | u32 raw_len |
//   u8 sha256_stored[32] | u8 sha256_raw[32]
// Limits: <= 262144 blocks, block_size 4 KiB..1 MiB, stored_len <= 2*raw_len+65536,
// payloads contiguous from offset 80 to index_off.  Output is written through a
// temporary sibling and renamed only after all checks pass.
#define _POSIX_C_SOURCE 200809L /* clock_gettime under -std=c11 on glibc */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <errno.h>
#include <time.h>
#include "../core/xeno_core.h"
#include "../tests/sha256mini.h"

#define XBS_HDR 80
#define XBS_ENT 80
#define XBS_MAX_BLOCKS 262144u
#define XBS_MIN_BLK 4096u
#define XBS_MAX_BLK 1048576u
#define XBS_MAX_STORED_EXTRA 65536u

typedef struct {
    uint64_t stored_off;
    uint32_t stored_len;
    uint32_t raw_len;
    uint8_t sha_stored[32];
    uint8_t sha_raw[32];
} XbsEnt;

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static void die(const char *msg, const char *arg) {
    if (arg) fprintf(stderr, "xeno_stream: %s: %s\n", msg, arg);
    else fprintf(stderr, "xeno_stream: %s\n", msg);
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
static void sha_buf(const uint8_t *p, size_t n, uint8_t out[32]) {
    sha256_ctx c;
    sha256_init(&c);
    if (n) sha256_update(&c, p, n);
    sha256_final(&c, out);
}
static void read_exact(FILE *f, uint8_t *p, size_t n) {
    if (n && fread(p, 1, n, f) != n) die("short read", NULL);
}
static void write_exact(FILE *f, const uint8_t *p, size_t n) {
    if (n && fwrite(p, 1, n, f) != n) die("write failed", NULL);
}

typedef struct {
    uint8_t magic[4];
    uint32_t version, flags, block_size, n_blocks, reserved;
    uint64_t orig_size, index_off, index_bytes;
    uint8_t sha_orig[32];
} XbsHdr;

static void parse_header(const uint8_t h[XBS_HDR], XbsHdr *o) {
    memcpy(o->magic, h, 4);
    o->version = get_u32(h + 4);
    o->flags = get_u32(h + 8);
    o->block_size = get_u32(h + 12);
    o->n_blocks = get_u32(h + 16);
    o->reserved = get_u32(h + 20);
    o->orig_size = get_u64(h + 24);
    o->index_off = get_u64(h + 32);
    o->index_bytes = get_u64(h + 40);
    memcpy(o->sha_orig, h + 48, 32);
}
static int header_valid(const XbsHdr *h, uint64_t fsz) {
    if (memcmp(h->magic, "XBS1", 4) != 0 || h->version != 1 || h->flags != 0 ||
        h->reserved != 0) return 0;
    if (h->block_size < XBS_MIN_BLK || h->block_size > XBS_MAX_BLK) return 0;
    if (h->n_blocks > XBS_MAX_BLOCKS) return 0;
    if (h->orig_size > (uint64_t)h->n_blocks * h->block_size) return 0;
    if (h->n_blocks > 0 && h->orig_size <= (uint64_t)(h->n_blocks - 1) * h->block_size)
        return 0;
    if (h->orig_size == 0 && h->n_blocks != 0) return 0;
    if (h->orig_size > 0 && h->n_blocks == 0) return 0;
    if (h->index_bytes != (uint64_t)h->n_blocks * XBS_ENT) return 0;
    if (h->index_off < XBS_HDR || h->index_off > fsz) return 0;
    if (h->index_bytes > fsz - h->index_off) return 0;
    if (h->index_off + h->index_bytes != fsz) return 0;
    return 1;
}
static void entry_bytes(const XbsEnt *e, uint8_t b[XBS_ENT]) {
    put_u64(b, e->stored_off);
    put_u32(b + 8, e->stored_len);
    put_u32(b + 12, e->raw_len);
    memcpy(b + 16, e->sha_stored, 32);
    memcpy(b + 48, e->sha_raw, 32);
}
static void parse_entry(const uint8_t b[XBS_ENT], XbsEnt *e) {
    e->stored_off = get_u64(b);
    e->stored_len = get_u32(b + 8);
    e->raw_len = get_u32(b + 12);
    memcpy(e->sha_stored, b + 16, 32);
    memcpy(e->sha_raw, b + 48, 32);
}

static uint32_t expected_raw_len(const XbsHdr *h, uint32_t i) {
    if (i >= h->n_blocks) return 0;
    uint64_t start = (uint64_t)i * h->block_size;
    uint64_t rem = h->orig_size - start;
    return (uint32_t)(rem < h->block_size ? rem : h->block_size);
}

static char *tmp_name(const char *out) {
    size_t n = strlen(out);
    char *t = xmalloc(n + 5);
    memcpy(t, out, n);
    memcpy(t + n, ".tmp", 5);
    return t;
}

static int cmd_encode(int argc, char **argv) {
    if (argc != 4 && argc != 5)
        die("usage: xeno_stream encode <in> <out> [block_size]", NULL);
    const char *inp = argv[2], *outp = argv[3];
    uint32_t bs = argc == 5 ? (uint32_t)strtoul(argv[4], NULL, 10) : 65536u;
    if (bs < XBS_MIN_BLK || bs > XBS_MAX_BLK)
        die("block_size must be 4096..1048576", NULL);
    FILE *fi = fopen(inp, "rb");
    if (!fi) die("cannot open input", inp);
    uint64_t orig = file_size(fi);
    uint64_t nb64 = orig == 0 ? 0 : (orig + bs - 1) / bs;
    if (nb64 > XBS_MAX_BLOCKS) { fclose(fi); die("too many blocks (max 262144)", NULL); }
    uint32_t nb = (uint32_t)nb64;
    if (nb && orig > (uint64_t)nb * bs) { fclose(fi); die("size overflow", NULL); }
    XbsEnt *ents = calloc(nb ? nb : 1, sizeof *ents);
    if (!ents) die("out of memory", NULL);
    uint8_t *raw = xmalloc(bs);
    uint8_t *comp = xmalloc((size_t)bs * 2 + XBS_MAX_STORED_EXTRA);
    char *tmp = tmp_name(outp);
    remove(tmp);
    FILE *fo = fopen(tmp, "w+b");
    if (!fo) { free(tmp); fclose(fi); die("cannot create temp output", outp); }
    uint8_t zero[XBS_HDR];
    memset(zero, 0, sizeof zero);
    write_exact(fo, zero, XBS_HDR);
    sha256_ctx whole;
    sha256_init(&whole);
    uint64_t off = XBS_HDR;
    double t0 = now_s();
    for (uint32_t i = 0; i < nb; i++) {
        uint32_t rl = expected_raw_len(&(XbsHdr){.block_size = bs, .n_blocks = nb,
                                                   .orig_size = orig}, i);
        read_exact(fi, raw, rl);
        sha256_update(&whole, raw, rl);
        uint8_t mode = 0;
        size_t sl = xeno_compress_auto(raw, rl, comp, &mode);
        if (sl == 0 || sl > (size_t)rl * 2 + XBS_MAX_STORED_EXTRA)
            die("encoder produced invalid block size", NULL);
        if (off > UINT64_MAX - sl) die("stream too large", NULL);
        ents[i].stored_off = off;
        ents[i].stored_len = (uint32_t)sl;
        ents[i].raw_len = rl;
        sha_buf(comp, sl, ents[i].sha_stored);
        sha_buf(raw, rl, ents[i].sha_raw);
        write_exact(fo, comp, sl);
        off += sl;
    }
    uint64_t index_off = off;
    uint8_t eb[XBS_ENT];
    for (uint32_t i = 0; i < nb; i++) {
        entry_bytes(&ents[i], eb);
        write_exact(fo, eb, XBS_ENT);
    }
    uint64_t index_bytes = (uint64_t)nb * XBS_ENT;
    uint8_t sha_orig[32];
    sha256_final(&whole, sha_orig);
    uint8_t hdr[XBS_HDR];
    memset(hdr, 0, sizeof hdr);
    memcpy(hdr, "XBS1", 4);
    put_u32(hdr + 4, 1);
    put_u32(hdr + 8, 0);
    put_u32(hdr + 12, bs);
    put_u32(hdr + 16, nb);
    put_u64(hdr + 24, orig);
    put_u64(hdr + 32, index_off);
    put_u64(hdr + 40, index_bytes);
    memcpy(hdr + 48, sha_orig, 32);
    seek64(fo, 0);
    write_exact(fo, hdr, XBS_HDR);
    if (fclose(fo) != 0) die("close failed", NULL);
    fclose(fi);
    remove(outp); /* Windows rename does not replace an existing file */
    if (rename(tmp, outp) != 0) {
        remove(tmp);
        free(tmp); free(raw); free(comp); free(ents);
        die("rename failed", outp);
    }
    double t1 = now_s();
    char hex[65];
    sha256_hex(sha_orig, hex);
    uint64_t total = off + index_bytes;
    printf("encoded %llu bytes -> %llu bytes (%.2f%%) in %u blocks (block_size=%u) "
           "| sha256 %s | %.3f ms\n",
           (unsigned long long)orig, (unsigned long long)total,
           orig ? 100.0 * (double)total / (double)orig : 0.0, nb, bs, hex,
           (t1 - t0) * 1e3);
    printf("ENCODE PASS\n");
    free(tmp); free(raw); free(comp); free(ents);
    return 0;
}

static void read_header_file(FILE *f, uint64_t fsz, XbsHdr *h) {
    uint8_t b[XBS_HDR];
    seek64(f, 0);
    read_exact(f, b, XBS_HDR);
    parse_header(b, h);
    if (!header_valid(h, fsz)) die("invalid XBS1 header", NULL);
}

// Load stored payload of block i into buf (allocated by caller with >= 2*rawlen+65536),
// after checking bounds and SHA-256 of stored bytes.  On success fills *raw_len.
static void load_stored_block(FILE *f, const XbsHdr *h, uint64_t fsz,
                              const XbsEnt *e, uint32_t expect_raw,
                              uint8_t *buf, uint32_t *got_len) {
    if (e->raw_len != expect_raw) die("index raw_len mismatch", NULL);
    if (e->stored_len == 0 || e->stored_len > expect_raw * 2 + XBS_MAX_STORED_EXTRA)
        die("index stored_len out of bounds", NULL);
    if (e->stored_off < XBS_HDR || e->stored_off > h->index_off ||
        e->stored_len > h->index_off - e->stored_off)
        die("index payload range out of bounds", NULL);
    if (h->index_off + h->index_bytes > fsz) die("file truncated", NULL);
    seek64(f, e->stored_off);
    read_exact(f, buf, e->stored_len);
    uint8_t hs[32];
    sha_buf(buf, e->stored_len, hs);
    if (memcmp(hs, e->sha_stored, 32) != 0)
        die("stored block SHA-256 mismatch (corrupted payload)", NULL);
    *got_len = e->stored_len;
}

static void decode_block(const XbsEnt *e, const uint8_t *stored, uint32_t stored_len,
                         uint8_t *raw, uint32_t *raw_len) {
    size_t got = xeno_decompress_auto(stored, stored_len, raw);
    if (got != e->raw_len) die("decoded block size mismatch", NULL);
    uint8_t hr[32];
    sha_buf(raw, got, hr);
    if (memcmp(hr, e->sha_raw, 32) != 0)
        die("raw block SHA-256 mismatch", NULL);
    *raw_len = (uint32_t)got;
}

static int cmd_decode(int argc, char **argv) {
    if (argc != 4) die("usage: xeno_stream decode <in> <out>", NULL);
    FILE *fi = fopen(argv[2], "rb");
    if (!fi) die("cannot open input", argv[2]);
    uint64_t fsz = file_size(fi);
    if (fsz < XBS_HDR) { fclose(fi); die("file too short", argv[2]); }
    XbsHdr h;
    read_header_file(fi, fsz, &h);
    // Validate the whole index layout before writing anything.
    uint64_t expect_off = XBS_HDR;
    uint8_t eb[XBS_ENT];
    for (uint32_t i = 0; i < h.n_blocks; i++) {
        seek64(fi, h.index_off + (uint64_t)i * XBS_ENT);
        read_exact(fi, eb, XBS_ENT);
        XbsEnt e;
        parse_entry(eb, &e);
        uint32_t rl = expected_raw_len(&h, i);
        if (e.raw_len != rl || e.stored_off != expect_off || e.stored_len == 0 ||
            e.stored_len > rl * 2 + XBS_MAX_STORED_EXTRA)
            { fclose(fi); die("invalid index entry", NULL); }
        expect_off += e.stored_len;
    }
    if (expect_off != h.index_off)
        { fclose(fi); die("index layout does not meet index_off", NULL); }

    char *tmp = tmp_name(argv[3]);
    remove(tmp);
    FILE *fo = fopen(tmp, "wb");
    if (!fo) { free(tmp); fclose(fi); die("cannot create temp output", argv[3]); }
    uint8_t *stored = xmalloc((size_t)h.block_size * 2 + XBS_MAX_STORED_EXTRA);
    uint8_t *raw = xmalloc(h.block_size);
    sha256_ctx whole;
    sha256_init(&whole);
    double t0 = now_s();
    for (uint32_t i = 0; i < h.n_blocks; i++) {
        seek64(fi, h.index_off + (uint64_t)i * XBS_ENT);
        read_exact(fi, eb, XBS_ENT);
        XbsEnt e;
        parse_entry(eb, &e);
        uint32_t got = 0, rl = 0;
        load_stored_block(fi, &h, fsz, &e, e.raw_len, stored, &got);
        decode_block(&e, stored, got, raw, &rl);
        if (rl != e.raw_len) { fclose(fo); remove(tmp); die("raw size mismatch", NULL); }
        write_exact(fo, raw, rl);
        sha256_update(&whole, raw, rl);
    }
    double t1 = now_s();
    if (fclose(fo) != 0) { remove(tmp); die("close failed", NULL); }
    fclose(fi);
    uint8_t got_sha[32];
    sha256_final(&whole, got_sha);
    if (memcmp(got_sha, h.sha_orig, 32) != 0) {
        remove(tmp);
        free(tmp); free(stored); free(raw);
        die("whole-file SHA-256 mismatch", NULL);
    }
    remove(argv[3]); /* Windows rename does not replace an existing file */
    if (rename(tmp, argv[3]) != 0) {
        remove(tmp); free(tmp); free(stored); free(raw); die("rename failed", argv[3]);
    }
    printf("decoded %u blocks (%llu bytes) -> %s in %.3f ms | sha256 OK\n",
           h.n_blocks, (unsigned long long)h.orig_size, argv[3], (t1 - t0) * 1e3);
    printf("DECODE PASS\n");
    free(tmp); free(stored); free(raw);
    return 0;
}

static int cmd_extract(int argc, char **argv) {
    if (argc != 6)
        die("usage: xeno_stream extract <in> <out> <offset> <length>", NULL);
    unsigned long long aoff = strtoull(argv[4], NULL, 10);
    unsigned long long alen = strtoull(argv[5], NULL, 10);
    FILE *fi = fopen(argv[2], "rb");
    if (!fi) die("cannot open input", argv[2]);
    uint64_t fsz = file_size(fi);
    if (fsz < XBS_HDR) { fclose(fi); die("file too short", argv[2]); }
    XbsHdr h;
    read_header_file(fi, fsz, &h);
    if (aoff > h.orig_size || alen > h.orig_size - aoff)
        { fclose(fi); die("range outside original size", NULL); }
    char *tmp = tmp_name(argv[3]);
    remove(tmp);
    FILE *fo = fopen(tmp, "wb");
    if (!fo) { free(tmp); fclose(fi); die("cannot create temp output", argv[3]); }
    uint8_t *stored = xmalloc((size_t)h.block_size * 2 + XBS_MAX_STORED_EXTRA);
    uint8_t *raw = xmalloc(h.block_size);
    uint32_t blocks_read = 0;
    if (alen > 0) {
        uint64_t first = aoff / h.block_size;
        uint64_t last = (aoff + alen - 1) / h.block_size;
        if (last >= h.n_blocks) { fclose(fo); remove(tmp); die("range block out of bounds", NULL); }
        uint8_t eb[XBS_ENT];
        for (uint64_t i = first; i <= last; i++) {
            if (h.index_bytes != (uint64_t)h.n_blocks * XBS_ENT) {
                fclose(fo); remove(tmp); die("index size mismatch", NULL);
            }
            seek64(fi, h.index_off + i * XBS_ENT);
            read_exact(fi, eb, XBS_ENT);
            XbsEnt e;
            parse_entry(eb, &e);
            uint32_t got = 0, rl = 0;
            load_stored_block(fi, &h, fsz, &e, expected_raw_len(&h, (uint32_t)i), stored, &got);
            decode_block(&e, stored, got, raw, &rl);
            uint64_t bstart = i * h.block_size;
            uint64_t from = aoff > bstart ? aoff - bstart : 0;
            uint64_t to = (aoff + alen) < bstart + rl ? (aoff + alen) - bstart : rl;
            if (to > from) write_exact(fo, raw + from, (size_t)(to - from));
            blocks_read++;
        }
    }
    if (fclose(fo) != 0) { remove(tmp); die("close failed", NULL); }
    fclose(fi);
    remove(argv[3]); /* Windows rename does not replace an existing file */
    if (rename(tmp, argv[3]) != 0) {
        remove(tmp); free(tmp); free(stored); free(raw); die("rename failed", argv[3]);
    }
    printf("extract [%llu,+%llu) from %llu total: read %u blocks of %u -> %s\n",
           aoff, alen, (unsigned long long)h.orig_size, blocks_read, h.n_blocks, argv[3]);
    printf("EXTRACT PASS\n");
    free(tmp); free(stored); free(raw);
    return 0;
}

// Exact in-stream search: decodes one block at a time (bounded memory), keeps
// the last needle_len-1 bytes so matches spanning block boundaries are found,
// and verifies every block SHA before using it. With --count it scans the whole
// stream and checks the whole-file SHA; otherwise it stops at the first match.
static int cmd_search(int argc, char **argv) {
    int count_only = 0;
    if (argc == 5 && !strcmp(argv[4], "--count")) { count_only = 1; argc--; }
    if (argc != 4) die("usage: xeno_stream search <in> <needle> [--count]", NULL);
    const uint8_t *needle = (const uint8_t *)argv[3];
    size_t nl = strlen(argv[3]);
    if (nl == 0 || nl > 1024) die("needle must be 1..1024 bytes", NULL);
    FILE *fi = fopen(argv[2], "rb");
    if (!fi) die("cannot open input", argv[2]);
    uint64_t fsz = file_size(fi);
    if (fsz < XBS_HDR) { fclose(fi); die("file too short", argv[2]); }
    XbsHdr h;
    read_header_file(fi, fsz, &h);
    if (h.index_bytes != (uint64_t)h.n_blocks * XBS_ENT) { fclose(fi); die("index size mismatch", NULL); }
    uint8_t *stored = xmalloc((size_t)h.block_size * 2 + XBS_MAX_STORED_EXTRA);
    uint8_t *raw = xmalloc(h.block_size);
    size_t carry_n = 0;
    uint8_t *carry = xmalloc(nl); /* at most nl-1 bytes kept */
    uint8_t *win = xmalloc(nl - 1 + h.block_size);
    uint8_t eb[XBS_ENT];
    uint64_t matches = 0, first = 0;
    sha256_ctx whole;
    sha256_init(&whole);
    double t0 = now_s();
    uint32_t scanned = 0;
    for (uint32_t i = 0; i < h.n_blocks; i++) {
        seek64(fi, h.index_off + (uint64_t)i * XBS_ENT);
        read_exact(fi, eb, XBS_ENT);
        XbsEnt e;
        parse_entry(eb, &e);
        uint32_t got = 0, rl = 0;
        load_stored_block(fi, &h, fsz, &e, e.raw_len, stored, &got);
        decode_block(&e, stored, got, raw, &rl);
        if (rl != e.raw_len) { fclose(fi); die("raw size mismatch", NULL); }
        if (count_only) sha256_update(&whole, raw, rl);
        memcpy(win, carry, carry_n);
        memcpy(win + carry_n, raw, rl);
        size_t wn = carry_n + rl;
        uint64_t base = (uint64_t)i * h.block_size - carry_n;
        for (size_t p = 0; p + nl <= wn; p++) {
            if (memcmp(win + p, needle, nl) != 0) continue;
            /* Report only matches ending in this block: no duplicates. */
            if (p + nl <= carry_n) continue;
            matches++;
            if (!count_only) { first = base + p; break; }
        }
        if (matches && !count_only) { scanned = i + 1; break; }
        scanned = i + 1;
        carry_n = nl - 1 < wn ? nl - 1 : wn;
        memcpy(carry, win + wn - carry_n, carry_n);
    }
    double t1 = now_s();
    fclose(fi);
    if (count_only) {
        uint8_t got_sha[32];
        sha256_final(&whole, got_sha);
        if (memcmp(got_sha, h.sha_orig, 32) != 0) { die("whole-file SHA-256 mismatch", NULL); }
    }
    if (count_only) printf("search: %llu match(es) of %zu-byte needle in %llu bytes (whole sha256 OK) | %u/%u blocks in %.3f ms\n",
                           (unsigned long long)matches, nl, (unsigned long long)h.orig_size,
                           scanned, h.n_blocks, (t1 - t0) * 1e3);
    else if (matches) printf("search: first match at offset %llu (needle %zu B) after %u/%u blocks in %.3f ms\n",
                             (unsigned long long)first, nl, scanned, h.n_blocks, (t1 - t0) * 1e3);
    else printf("search: no match of %zu-byte needle in %llu bytes | %u/%u blocks in %.3f ms\n",
                nl, (unsigned long long)h.orig_size, scanned, h.n_blocks, (t1 - t0) * 1e3);
    printf("SEARCH PASS\n");
    free(win); free(carry); free(stored); free(raw);
    return 0;
}

static int cmd_info(int argc, char **argv) {
    if (argc != 3) die("usage: xeno_stream info <in>", NULL);
    FILE *fi = fopen(argv[2], "rb");
    if (!fi) die("cannot open input", argv[2]);
    uint64_t fsz = file_size(fi);
    if (fsz < XBS_HDR) { fclose(fi); die("file too short", argv[2]); }
    XbsHdr h;
    read_header_file(fi, fsz, &h);
    fclose(fi);
    char hex[65];
    sha256_hex(h.sha_orig, hex);
    printf("XBS1: orig=%llu blocks=%u block_size=%u index_off=%llu index_bytes=%llu "
           "file=%llu sha256=%s\n",
           (unsigned long long)h.orig_size, h.n_blocks, h.block_size,
           (unsigned long long)h.index_off, (unsigned long long)h.index_bytes,
           (unsigned long long)fsz, hex);
    printf("INFO PASS\n");
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: xeno_stream encode|decode|extract|search|info ...\n");
        return 1;
    }
    if (!strcmp(argv[1], "encode")) return cmd_encode(argc, argv);
    if (!strcmp(argv[1], "decode")) return cmd_decode(argc, argv);
    if (!strcmp(argv[1], "extract")) return cmd_extract(argc, argv);
    if (!strcmp(argv[1], "search")) return cmd_search(argc, argv);
    if (!strcmp(argv[1], "info")) return cmd_info(argc, argv);
    die("unknown command", argv[1]);
    return 1;
}
