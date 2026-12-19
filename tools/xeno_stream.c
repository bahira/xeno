// xeno_stream - seekable block-framed compressed stream (.xbs, XBS1).
//
// A large file is cut into fixed-size blocks, each compressed independently with
// the XN27 auto-router.  Every block stores SHA-256 of its stored bytes and of
// its raw bytes, so decode/extract verify before use and a corrupted block is
// loud.  The index is written after the payloads; extraction reads only the
// index entries and payload blocks covering the requested byte range, in a
// fixed working set (one block), not the whole file.
//
//   xeno_stream encode <in> <out> [block_size] [--resume] [--stop-after N]
//       (default 65536, 4096..1048576) - the .part + .part.idx journal makes
//       a crashed encode resumable without recompressing finished blocks
//   xeno_stream decode <in> <out>
//   xeno_stream extract <in> <out> <offset> <length>
//   xeno_stream append <in.xbs> <data> <out.xbs>  (no recompression of old blocks)
//   xeno_stream search <in> <needle> [--count] [--sketch <idx>] [--json]
//   xeno_stream search <in> --needles <file> [--json]  (Aho-Corasick, 1 pass)
//   xeno_stream sketch <in> <index.skt>          (bottom-k per-block index)
//   xeno_stream info <in>
//
// Header (80 bytes LE): "XBS1" | u32 version=1 | u32 flags=0 | u32 block_size |
//   u32 n_blocks | u32 reserved=0 | u64 orig_size | u64 index_off |
//   u64 index_bytes | u8 sha256_original[32]
// Entry (80 bytes LE): u64 stored_off | u32 stored_len | u32 raw_len |
//   u8 sha256_stored[32] | u8 sha256_raw[32]
// Sidecar index (SKT1, separate file, never changes the stream format):
//   60-byte header "SKT1" | u32 version=1 | u32 flags=0 | u32 k | u32 n_blocks |
//   u32 block_size | u32 reserved=0 | u8 sha256_original[32];
//   per block u32 n + k * u64 (bottom-k of the 8-byte window hashes, see
//   core/bottomk.h); trailer u8 sha256[32] over the header and all entries.
//   A block whose merged sketch (with the previous block)
//   does not contain the needle's sketch CANNOT contain the needle - a
//   provable zero-false-negative filter, so search decodes far fewer blocks
//   without ever missing a match.
// Limits: <= 262144 blocks, block_size 4 KiB..1 MiB, stored_len <= 2*raw_len+65536,
// payloads contiguous from offset 80 to index_off.  Output is written through a
// temporary sibling and renamed only after all checks pass.
#define _POSIX_C_SOURCE 200809L /* clock_gettime under -std=c11 on glibc */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <errno.h>
#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif
#include <time.h>
#include "../core/xeno_core.h"
#include "../core/bottomk.h"
#include "../tests/sha256mini.h"

#define XBS_HDR 80
#define XBS_ENT 80
#define XBS_MAX_BLOCKS 262144u
#define XBS_MIN_BLK 4096u
#define XBS_MAX_BLK 1048576u
#define XBS_MAX_STORED_EXTRA 65536u
#define XBI_HDR 24   // journal header: "XBI1" | u32 ver | u32 block | u64 orig
#define SKT_HDR 60
#define SKT_ENT (4u + BK_K * 8u)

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
static int truncate_file(const char *path, uint64_t len) {
    FILE *f = fopen(path, "r+b");
    if (!f) return -1;
#ifdef _WIN32
    int rc = _chsize_s(_fileno(f), (long long)len) == 0 ? 0 : -1;
#else
    int rc = ftruncate(fileno(f), (off_t)len) == 0 ? 0 : -1;
#endif
    fclose(f);
    return rc;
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
    int resume = 0, stop_after = -1;
    const char *inp = NULL, *outp = NULL;
    uint32_t bs = 65536u;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--resume")) resume = 1;
        else if (!strcmp(argv[i], "--stop-after")) {
            if (++i >= argc) die("--stop-after needs a count", NULL);
            stop_after = (int)strtol(argv[i], NULL, 10);
            if (stop_after < 0) die("--stop-after must be >= 0", NULL);
        } else if (!inp) inp = argv[i];
        else if (!outp) outp = argv[i];
        else bs = (uint32_t)strtoul(argv[i], NULL, 10);
    }
    if (!inp || !outp)
        die("usage: xeno_stream encode <in> <out> [block_size] [--resume] [--stop-after N]", NULL);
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
    size_t lp = strlen(outp);
    char *part = xmalloc(lp + 6), *jrn = xmalloc(lp + 10);
    sprintf(part, "%s.part", outp);
    sprintf(jrn, "%s.part.idx", outp);
    XbsHdr geo = {.block_size = bs, .n_blocks = nb, .orig_size = orig};

    // Journal: one 80-byte entry per completed block, appended and flushed
    // after the payload.  A crashed encode resumes from it without
    // recompressing anything; every reused entry is re-verified against both
    // the payload on disk and the input before it is trusted.
    sha256_ctx whole;
    sha256_init(&whole);
    uint32_t done = 0;
    uint64_t off = XBS_HDR;
    int resuming = 0;
    FILE *fj = resume ? fopen(jrn, "r+b") : NULL;
    if (fj) {
        uint8_t jh[XBI_HDR];
        seek64(fj, 0);
        read_exact(fj, jh, XBI_HDR);
        if (memcmp(jh, "XBI1", 4) != 0 || get_u32(jh + 4) != 1 ||
            get_u32(jh + 8) != bs || get_u64(jh + 12) != orig)
            die("partial encode does not match this input/block size", jrn);
        uint64_t jsz = file_size(fj);
        if (jsz < XBI_HDR) die("journal too short", jrn);
        uint32_t nent = (uint32_t)((jsz - XBI_HDR) / XBS_ENT);   // torn tail ignored
        if (nent > nb) nent = nb;
        FILE *fp = fopen(part, "rb");
        if (nent && !fp) die("journal exists but the .part payload is missing", part);
        for (uint32_t i = 0; i < nent; i++) {
            uint8_t eb[XBS_ENT];
            seek64(fj, XBI_HDR + (uint64_t)i * XBS_ENT);
            read_exact(fj, eb, XBS_ENT);
            XbsEnt e;
            parse_entry(eb, &e);
            uint32_t rl = expected_raw_len(&geo, i);
            if (e.raw_len != rl || e.stored_len == 0 || e.stored_off != off ||
                e.stored_len > rl * 2 + XBS_MAX_STORED_EXTRA)
                die("partial encode journal is corrupt", jrn);
            seek64(fp, e.stored_off);
            read_exact(fp, comp, e.stored_len);
            uint8_t hs[32];
            sha_buf(comp, e.stored_len, hs);
            if (memcmp(hs, e.sha_stored, 32) != 0)
                die("partial encode payload is corrupt (stored SHA mismatch)", part);
            read_exact(fi, raw, rl);
            uint8_t hr[32];
            sha_buf(raw, rl, hr);
            if (memcmp(hr, e.sha_raw, 32) != 0)
                die("partial encode does not match the input anymore", inp);
            sha256_update(&whole, raw, rl);   // restore the whole-file SHA state
            memcpy(&ents[i], &e, sizeof e);
            off += e.stored_len;
        }
        if (fp) fclose(fp);
        if (truncate_file(part, off) != 0) die("cannot truncate the partial payload", part);
        done = nent;
        resuming = 1;
        printf("resuming at block %u/%u (%llu bytes already encoded)\n",
               done, nb, (unsigned long long)(off - XBS_HDR));
    } else {
        remove(jrn);
        remove(part);
        fj = fopen(jrn, "w+b");
        if (!fj) die("cannot create journal", jrn);
        uint8_t jh[XBI_HDR];
        memset(jh, 0, sizeof jh);
        memcpy(jh, "XBI1", 4);
        put_u32(jh + 4, 1);
        put_u32(jh + 8, bs);
        put_u64(jh + 12, orig);
        write_exact(fj, jh, XBI_HDR);
        if (fflush(fj) != 0) die("journal write failed", NULL);
    }

    FILE *fo = fopen(part, resuming ? "r+b" : "w+b");
    if (!fo) { fclose(fj); fclose(fi); die("cannot create partial output", part); }
    if (!resuming) {
        uint8_t zero[XBS_HDR];
        memset(zero, 0, sizeof zero);
        write_exact(fo, zero, XBS_HDR);
    } else {
        seek64(fo, off);
    }
    double t0 = now_s();
    uint32_t i = done;
    for (; i < nb; i++) {
        if (stop_after >= 0 && i >= (uint32_t)stop_after) break;
        uint32_t rl = expected_raw_len(&geo, i);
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
        uint8_t eb[XBS_ENT];
        entry_bytes(&ents[i], eb);
        write_exact(fj, eb, XBS_ENT);   // payload first: a torn state is a longer payload
        if (fflush(fo) != 0 || fflush(fj) != 0) die("flush failed", NULL);
        off += sl;
    }
    if (i < nb) {
        fclose(fo);
        fclose(fj);
        fclose(fi);
        printf("encode stopped after %u/%u blocks (%llu bytes); resume with --resume\n",
               i, nb, (unsigned long long)(off - XBS_HDR));
        printf("ENCODE PARTIAL\n");
        free(part); free(jrn); free(raw); free(comp); free(ents);
        return 0;
    }
    uint64_t index_off = off;
    uint8_t eb[XBS_ENT];
    for (uint32_t j = 0; j < nb; j++) {
        entry_bytes(&ents[j], eb);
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
    fclose(fj);
    fclose(fi);
    remove(jrn);
    remove(outp); /* Windows rename does not replace an existing file */
    if (rename(part, outp) != 0) {
        remove(part);
        free(part); free(jrn); free(raw); free(comp); free(ents);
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
    free(part); free(jrn); free(raw); free(comp); free(ents);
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

// Decode block i (verifies stored and raw SHA-256); raw has block_size bytes.
static void get_block(FILE *fi, const XbsHdr *h, uint64_t fsz, uint32_t i,
                      uint8_t *stored, uint8_t *raw, uint32_t *rl) {
    uint8_t eb[XBS_ENT];
    seek64(fi, h->index_off + (uint64_t)i * XBS_ENT);
    read_exact(fi, eb, XBS_ENT);
    XbsEnt e;
    parse_entry(eb, &e);
    uint32_t got = 0;
    load_stored_block(fi, h, fsz, &e, e.raw_len, stored, &got);
    decode_block(&e, stored, got, raw, rl);
    if (*rl != e.raw_len) die("raw size mismatch", NULL);
}

// --- Bottom-k sidecar index (SKT1) -----------------------------------------
// Built from decoded blocks; search uses it only as a filter.  Every block's
// stored payload is verified before its sketch is trusted, and the sidecar is
// bound to one exact stream by sha_original + geometry.

static int cmd_sketch(int argc, char **argv) {
    if (argc != 4) die("usage: xeno_stream sketch <in> <index.skt>", NULL);
    FILE *fi = fopen(argv[2], "rb");
    if (!fi) die("cannot open input", argv[2]);
    uint64_t fsz = file_size(fi);
    if (fsz < XBS_HDR) { fclose(fi); die("file too short", argv[2]); }
    XbsHdr h;
    read_header_file(fi, fsz, &h);
    if (h.index_bytes != (uint64_t)h.n_blocks * XBS_ENT) { fclose(fi); die("index size mismatch", NULL); }
    char *tmp = tmp_name(argv[3]);
    remove(tmp);
    FILE *fo = fopen(tmp, "w+b");
    if (!fo) { free(tmp); fclose(fi); die("cannot create temp output", argv[3]); }
    uint8_t hb[SKT_HDR];
    memset(hb, 0, sizeof hb);
    memcpy(hb, "SKT1", 4);
    put_u32(hb + 4, 1);
    put_u32(hb + 12, BK_K);
    put_u32(hb + 16, h.n_blocks);
    put_u32(hb + 20, h.block_size);
    memcpy(hb + 28, h.sha_orig, 32);
    write_exact(fo, hb, SKT_HDR);
    sha256_ctx skc;
    sha256_init(&skc);
    sha256_update(&skc, hb, SKT_HDR);
    uint8_t *stored = xmalloc((size_t)h.block_size * 2 + XBS_MAX_STORED_EXTRA);
    uint8_t *cur = xmalloc(h.block_size), *nxt = xmalloc(h.block_size);
    uint8_t *pad = xmalloc((BK_W - 1) + h.block_size + (BK_W - 1));
    uint8_t prev_tail[BK_W - 1];
    size_t tail_n = 0;
    double t0 = now_s();
    uint32_t rl_cur = 0, rl_nxt = 0;
    if (h.n_blocks) get_block(fi, &h, fsz, 0, stored, cur, &rl_cur);
    for (uint32_t i = 0; i < h.n_blocks; i++) {
        // Padded with the 7 bytes before and after: every 8-byte window of a
        // needle lying in blocks i-1..i is a window of padded block i-1 or i,
        // which is what makes the merged containment test exact at boundaries.
        if (i + 1 < h.n_blocks) get_block(fi, &h, fsz, i + 1, stored, nxt, &rl_nxt);
        else rl_nxt = 0;
        memcpy(pad, prev_tail, tail_n);
        size_t off = tail_n;
        memcpy(pad + off, cur, rl_cur);
        off += rl_cur;
        size_t hn = rl_nxt < BK_W - 1 ? rl_nxt : BK_W - 1;
        memcpy(pad + off, nxt, hn);
        off += hn;
        BottomK s;
        bk_init(&s);
        bk_add_bytes(&s, pad, off);
        tail_n = rl_cur < BK_W - 1 ? rl_cur : BK_W - 1;
        memcpy(prev_tail, cur + rl_cur - tail_n, tail_n);
        uint8_t ent[SKT_ENT];
        put_u32(ent, s.n);
        for (uint32_t j = 0; j < BK_K; j++) put_u64(ent + 4 + (size_t)j * 8, j < s.n ? s.v[j] : 0);
        write_exact(fo, ent, SKT_ENT);
        sha256_update(&skc, ent, SKT_ENT);
        uint8_t *sw = cur; cur = nxt; nxt = sw;
        rl_cur = rl_nxt;
    }
    uint8_t sk_sha[32];
    sha256_final(&skc, sk_sha);
    write_exact(fo, sk_sha, 32);
    double t1 = now_s();
    if (fclose(fo) != 0) { remove(tmp); die("close failed", NULL); }
    fclose(fi);
    remove(argv[3]); /* Windows rename does not replace an existing file */
    if (rename(tmp, argv[3]) != 0) {
        remove(tmp); free(tmp); free(stored); free(cur); free(nxt); free(pad); die("rename failed", argv[3]);
    }
    printf("sketch: %u blocks, k=%d, %u bytes -> %s in %.3f ms\n",
           h.n_blocks, BK_K, h.n_blocks * SKT_ENT, argv[3], (t1 - t0) * 1e3);
    printf("SKETCH PASS\n");
    free(tmp); free(stored); free(cur); free(nxt); free(pad);
    return 0;
}

// Load and validate a sidecar against the stream header; dies on any mismatch.
static BottomK *load_sketch(const char *path, const XbsHdr *h) {
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open sketch index", path);
    uint8_t hb[SKT_HDR];
    read_exact(f, hb, SKT_HDR);
    if (memcmp(hb, "SKT1", 4) != 0 || get_u32(hb + 4) != 1 || get_u32(hb + 8) != 0 ||
        get_u32(hb + 24) != 0 || get_u32(hb + 12) != BK_K ||
        get_u32(hb + 16) != h->n_blocks || get_u32(hb + 20) != h->block_size ||
        memcmp(hb + 28, h->sha_orig, 32) != 0) {
        fclose(f); die("sketch index does not match this stream", path);
    }
    BottomK *sk = xmalloc((h->n_blocks ? h->n_blocks : 1) * sizeof *sk);
    sha256_ctx skc;
    sha256_init(&skc);
    sha256_update(&skc, hb, SKT_HDR);
    uint8_t ent[SKT_ENT];
    for (uint32_t i = 0; i < h->n_blocks; i++) {
        read_exact(f, ent, SKT_ENT);
        sha256_update(&skc, ent, SKT_ENT);
        uint32_t n = get_u32(ent);
        if (n > BK_K) { fclose(f); free(sk); die("invalid sketch entry", path); }
        sk[i].n = n;
        for (uint32_t j = 0; j < n; j++) sk[i].v[j] = get_u64(ent + 4 + (size_t)j * 8);
    }
    uint8_t want[32], got[32];
    read_exact(f, want, 32);
    sha256_final(&skc, got);
    if (memcmp(want, got, 32) != 0) { fclose(f); free(sk); die("sketch index SHA-256 mismatch (corrupted)", path); }
    if (fgetc(f) != EOF) { fclose(f); free(sk); die("sketch index has trailing bytes", path); }
    fclose(f);
    return sk;
}

// Extend an XBS1 stream with more data without recompressing the existing
// blocks: every existing block is re-verified, the whole-file SHA state is
// rebuilt by one decode pass, and a partially filled last block is
// recompressed together with the new bytes.
static int cmd_append(int argc, char **argv) {
    if (argc != 5) die("usage: xeno_stream append <in.xbs> <data> <out.xbs>", NULL);
    const char *inp = argv[2], *datap = argv[3], *outp = argv[4];
    if (!strcmp(inp, outp)) die("in and out must differ", NULL);
    FILE *fi = fopen(inp, "rb");
    if (!fi) die("cannot open input", inp);
    uint64_t fsz = file_size(fi);
    if (fsz < XBS_HDR) { fclose(fi); die("file too short", inp); }
    XbsHdr h;
    read_header_file(fi, fsz, &h);
    if (h.index_bytes != (uint64_t)h.n_blocks * XBS_ENT) { fclose(fi); die("index size mismatch", NULL); }
    FILE *fd = fopen(datap, "rb");
    if (!fd) { fclose(fi); die("cannot open data", datap); }
    uint64_t dsz = file_size(fd);
    uint64_t orig2 = h.orig_size + dsz;
    if (orig2 < h.orig_size) { fclose(fi); fclose(fd); die("size overflow", NULL); }
    uint64_t nb264 = orig2 == 0 ? 0 : (orig2 + h.block_size - 1) / h.block_size;
    if (nb264 > XBS_MAX_BLOCKS) { fclose(fi); fclose(fd); die("too many blocks (max 262144)", NULL); }
    uint32_t nb2 = (uint32_t)nb264, bs = h.block_size;
    XbsEnt *ents = calloc(nb2 ? nb2 : 1, sizeof *ents);
    uint8_t *stored = xmalloc((size_t)bs * 2 + XBS_MAX_STORED_EXTRA);
    uint8_t *raw = xmalloc(bs);
    uint8_t *raw2 = xmalloc(bs);
    uint8_t *comp = xmalloc((size_t)bs * 2 + XBS_MAX_STORED_EXTRA);
    if (!ents) die("out of memory", NULL);
    char *tmp = tmp_name(outp);
    remove(tmp);
    FILE *fo = fopen(tmp, "w+b");
    if (!fo) { fclose(fi); fclose(fd); die("cannot create temp output", outp); }
    uint8_t zero[XBS_HDR];
    memset(zero, 0, sizeof zero);
    write_exact(fo, zero, XBS_HDR);
    sha256_ctx whole;
    sha256_init(&whole);
    uint64_t off = XBS_HDR;
    uint32_t nfull = h.n_blocks, rem = 0;
    if (h.n_blocks && (h.orig_size % bs)) {
        nfull = h.n_blocks - 1;
        rem = (uint32_t)(h.orig_size % bs);
    }
    // 1) copy every complete existing block after re-verifying it.
    for (uint32_t i = 0; i < nfull; i++) {
        uint8_t eb[XBS_ENT];
        seek64(fi, h.index_off + (uint64_t)i * XBS_ENT);
        read_exact(fi, eb, XBS_ENT);
        XbsEnt e;
        parse_entry(eb, &e);
        uint32_t got = 0, rl = 0;
        load_stored_block(fi, &h, fsz, &e, expected_raw_len(&h, i), stored, &got);
        decode_block(&e, stored, got, raw, &rl);
        sha256_update(&whole, raw, rl);
        write_exact(fo, stored, got);
        memcpy(&ents[i], &e, sizeof e);
        off += got;
    }
    // 2) rebuild a partially filled last block with the head of the new data.
    uint64_t used = 0;
    if (rem) {
        uint8_t eb[XBS_ENT];
        seek64(fi, h.index_off + (uint64_t)(h.n_blocks - 1) * XBS_ENT);
        read_exact(fi, eb, XBS_ENT);
        XbsEnt e;
        parse_entry(eb, &e);
        uint32_t got = 0, rl = 0;
        load_stored_block(fi, &h, fsz, &e, rem, stored, &got);
        decode_block(&e, stored, got, raw, &rl);
        sha256_update(&whole, raw, rl);
        uint32_t need = bs - rem;
        if (need > dsz) need = (uint32_t)dsz;
        read_exact(fd, raw2, need);
        memcpy(raw + rem, raw2, need);
        uint32_t bn = rem + need;
        uint8_t mode = 0;
        size_t sl = xeno_compress_auto(raw, bn, comp, &mode);
        if (sl == 0 || sl > (size_t)bn * 2 + XBS_MAX_STORED_EXTRA)
            die("encoder produced invalid block size", NULL);
        XbsEnt *ne = &ents[h.n_blocks - 1];
        ne->stored_off = off;
        ne->stored_len = (uint32_t)sl;
        ne->raw_len = bn;
        sha_buf(comp, sl, ne->sha_stored);
        sha_buf(raw, bn, ne->sha_raw);
        sha256_update(&whole, raw2, need);
        write_exact(fo, comp, sl);
        off += sl;
        used = need;
    }
    // 3) compress the rest of the new data.
    uint32_t i2 = h.n_blocks;
    while (used < dsz) {
        size_t bn = dsz - used < bs ? (size_t)(dsz - used) : bs;
        read_exact(fd, raw, bn);
        sha256_update(&whole, raw, bn);
        uint8_t mode = 0;
        size_t sl = xeno_compress_auto(raw, bn, comp, &mode);
        if (sl == 0 || sl > bn * 2 + XBS_MAX_STORED_EXTRA || i2 >= nb2)
            die("encoder produced invalid block size", NULL);
        XbsEnt *ne = &ents[i2++];
        ne->stored_off = off;
        ne->stored_len = (uint32_t)sl;
        ne->raw_len = (uint32_t)bn;
        sha_buf(comp, sl, ne->sha_stored);
        sha_buf(raw, bn, ne->sha_raw);
        write_exact(fo, comp, sl);
        off += sl;
        used += bn;
    }
    if (i2 != nb2) die("internal block count mismatch", NULL);
    uint64_t index_off = off;
    uint8_t eb[XBS_ENT];
    for (uint32_t i = 0; i < nb2; i++) {
        entry_bytes(&ents[i], eb);
        write_exact(fo, eb, XBS_ENT);
    }
    uint64_t index_bytes = (uint64_t)nb2 * XBS_ENT;
    uint8_t sha_orig[32];
    sha256_final(&whole, sha_orig);
    uint8_t hdr[XBS_HDR];
    memset(hdr, 0, sizeof hdr);
    memcpy(hdr, "XBS1", 4);
    put_u32(hdr + 4, 1);
    put_u32(hdr + 12, bs);
    put_u32(hdr + 16, nb2);
    put_u64(hdr + 24, orig2);
    put_u64(hdr + 32, index_off);
    put_u64(hdr + 40, index_bytes);
    memcpy(hdr + 48, sha_orig, 32);
    seek64(fo, 0);
    write_exact(fo, hdr, XBS_HDR);
    if (fclose(fo) != 0) die("close failed", NULL);
    fclose(fd);
    fclose(fi);
    remove(outp);
    if (rename(tmp, outp) != 0) {
        remove(tmp);
        free(tmp); free(ents); free(stored); free(raw); free(raw2); free(comp);
        die("rename failed", outp);
    }
    char hex[65];
    sha256_hex(sha_orig, hex);
    printf("appended %llu bytes: %u -> %u blocks, %llu -> %llu bytes | sha256 %s\n",
           (unsigned long long)dsz, h.n_blocks, nb2,
           (unsigned long long)(fsz), (unsigned long long)(off + index_bytes), hex);
    printf("APPEND PASS\n");
    free(tmp); free(ents); free(stored); free(raw); free(raw2); free(comp);
    return 0;
}

// --- Multi-needle search (Aho-Corasick, compact edges) ---------------------
// One pass over the stream for up to AC_MAX_PAT needles, bounded memory: a
// trie with fail links, edges in linked lists (a full 256-way table per node
// would be 64 MiB for the worst case). Matches ending in a block are reported
// once, with the same carry rule as the single-needle search.
#define AC_MAX_PAT 64
#define AC_MAX_TOTAL (64u << 10)

typedef struct { uint32_t fail, out; int32_t ehead; int16_t pat; } AcNode;
typedef struct { uint32_t to; int32_t next; uint8_t ch; } AcEdge;
typedef struct {
    AcNode *nd; size_t n, cap;
    AcEdge *ed; size_t ne, cep;
    uint32_t *pat_node; size_t np;
} Ac;

static uint32_t ac_new_node(Ac *a) {
    if(a->n == a->cap){
        a->cap = a->cap ? a->cap * 2 : 256;
        a->nd = realloc(a->nd, a->cap * sizeof *a->nd);
        if(!a->nd){ fprintf(stderr, "OOM\n"); exit(1); }
    }
    AcNode *x = &a->nd[a->n];
    memset(x, 0, sizeof *x);
    x->ehead = -1;
    x->pat = -1;
    return (uint32_t)a->n++;
}
static uint32_t ac_child(const Ac *a, uint32_t node, uint8_t c) {
    for(int32_t e = a->nd[node].ehead; e >= 0; e = a->ed[e].next)
        if(a->ed[e].ch == c) return a->ed[e].to;
    return UINT32_MAX;
}
static void ac_add_edge(Ac *a, uint32_t from, uint8_t c, uint32_t to) {
    if(a->ne == a->cep){
        a->cep = a->cep ? a->cep * 2 : 256;
        a->ed = realloc(a->ed, a->cep * sizeof *a->ed);
        if(!a->ed){ fprintf(stderr, "OOM\n"); exit(1); }
    }
    a->ed[a->ne].ch = c;
    a->ed[a->ne].to = to;
    a->ed[a->ne].next = a->nd[from].ehead;
    a->nd[from].ehead = (int32_t)a->ne++;
}
static void ac_insert(Ac *a, const uint8_t *p, size_t n, size_t pat) {
    uint32_t cur = 0;
    for(size_t i = 0; i < n; i++){
        uint32_t nx = ac_child(a, cur, p[i]);
        if(nx == UINT32_MAX){ nx = ac_new_node(a); ac_add_edge(a, cur, p[i], nx); }
        cur = nx;
    }
    a->nd[cur].pat = (int16_t)pat;
    a->pat_node[pat] = cur;
}
static void ac_build(Ac *a) {
    uint32_t *q = xmalloc((a->n ? a->n : 1) * sizeof *q);
    size_t qh = 0, qt = 0;
    a->nd[0].fail = 0;
    a->nd[0].out = 0;
    for(int32_t e = a->nd[0].ehead; e >= 0; e = a->ed[e].next){
        uint32_t u = a->ed[e].to;
        a->nd[u].fail = 0;
        q[qt++] = u;
    }
    while(qh < qt){
        uint32_t u = q[qh++];
        a->nd[u].out = a->nd[u].pat >= 0 ? u : a->nd[a->nd[u].fail].out;
        for(int32_t e = a->nd[u].ehead; e >= 0; e = a->ed[e].next){
            uint8_t c = a->ed[e].ch;
            uint32_t to = a->ed[e].to, f = a->nd[u].fail;
            for(;;){
                uint32_t g = ac_child(a, f, c);
                if(g != UINT32_MAX){ a->nd[to].fail = g; break; }
                if(f == 0){ a->nd[to].fail = 0; break; }
                f = a->nd[f].fail;
            }
            q[qt++] = to;
        }
    }
    free(q);
}
static uint32_t ac_step(const Ac *a, uint32_t st, uint8_t c) {
    for(;;){
        uint32_t g = ac_child(a, st, c);
        if(g != UINT32_MAX) return g;
        if(st == 0) return 0;
        st = a->nd[st].fail;
    }
}
static void ac_free(Ac *a) { free(a->nd); free(a->ed); free(a->pat_node); }

// Read one needle per line (binary-safe except newline/NUL is not allowed).
static size_t read_needles(const char *path, uint8_t **out, size_t *lens, size_t max, uint8_t **owns) {
    FILE *f = fopen(path, "rb");
    if(!f) die("cannot open needle file", path);
    if(fseek(f, 0, SEEK_END) != 0) { fclose(f); die("seek failed", path); }
    long fl = ftell(f);
    rewind(f);
    if(fl < 0 || fl > (long)AC_MAX_TOTAL) { fclose(f); die("needle file too large (max 64 KiB)", path); }
    uint8_t *buf = xmalloc((size_t)fl + 1);
    if(fl && fread(buf, 1, (size_t)fl, f) != (size_t)fl) { fclose(f); free(buf); die("short read", path); }
    fclose(f);
    *owns = buf;   // the needle pointers point into this buffer
    size_t n = 0, start = 0;
    for(size_t i = 0; i <= (size_t)fl && n < max; i++){
        if(i == (size_t)fl || buf[i] == '\n'){
            size_t end = i;
            if(end > start && buf[end - 1] == '\r') end--;
            if(end > start){
                out[n] = buf + start;
                lens[n] = end - start;
                n++;
            }
            start = i + 1;
        }
    }
    return n;
}

// Scan the whole stream once for every needle; the whole-file SHA-256 is
// checked at the end (every block is decoded anyway).
static int cmd_msearch(const char *inp, const char *needles_path, int json) {
    uint8_t *pat[AC_MAX_PAT];
    size_t plen[AC_MAX_PAT];
    uint8_t *owns = NULL;
    size_t np = read_needles(needles_path, pat, plen, AC_MAX_PAT, &owns);
    if(np == 0) die("needle file has no needles", needles_path);
    size_t nlmax = 0, total = 0;
    for(size_t i = 0; i < np; i++){
        if(plen[i] > 1024) die("needle longer than 1024 bytes", NULL);
        if(plen[i] > nlmax) nlmax = plen[i];
        total += plen[i];
    }
    if(total > AC_MAX_TOTAL) die("needles exceed 64 KiB", NULL);
    Ac ac;
    memset(&ac, 0, sizeof ac);
    ac.pat_node = xmalloc(np * sizeof *ac.pat_node);
    ac_new_node(&ac);
    for(size_t i = 0; i < np; i++) ac_insert(&ac, pat[i], plen[i], i);
    ac_build(&ac);

    FILE *fi = fopen(inp, "rb");
    if(!fi) die("cannot open input", inp);
    uint64_t fsz = file_size(fi);
    if(fsz < XBS_HDR) { fclose(fi); die("file too short", inp); }
    XbsHdr h;
    read_header_file(fi, fsz, &h);
    if(h.index_bytes != (uint64_t)h.n_blocks * XBS_ENT) { fclose(fi); die("index size mismatch", NULL); }
    uint8_t *stored = xmalloc((size_t)h.block_size * 2 + XBS_MAX_STORED_EXTRA);
    uint8_t *raw = xmalloc(h.block_size);
    size_t carry_n = 0;
    uint8_t *carry = xmalloc(nlmax ? nlmax : 1);
    uint8_t *win = xmalloc((nlmax ? nlmax - 1 : 0) + h.block_size);
    uint64_t *first = xmalloc(np * sizeof *first), *cnt = calloc(np, sizeof *cnt);
    if(!first || !cnt){ fprintf(stderr, "OOM\n"); exit(1); }
    for(size_t i = 0; i < np; i++) first[i] = UINT64_MAX;
    sha256_ctx whole;
    sha256_init(&whole);
    double t0 = now_s();
    for(uint32_t i = 0; i < h.n_blocks; i++){
        uint32_t rl = 0;
        get_block(fi, &h, fsz, i, stored, raw, &rl);
        sha256_update(&whole, raw, rl);
        memcpy(win, carry, carry_n);
        memcpy(win + carry_n, raw, rl);
        size_t wn = carry_n + rl;
        uint64_t base = (uint64_t)i * h.block_size - carry_n;
        uint32_t st = 0;
        for(size_t p = 0; p < wn; p++){
            st = ac_step(&ac, st, win[p]);
            for(uint32_t u = ac.nd[st].out; u; u = ac.nd[ac.nd[u].fail].out){
                size_t pi = (size_t)ac.nd[u].pat;
                if(p < carry_n) continue;                 /* ended in the previous block: already reported */
                cnt[pi]++;
                if(first[pi] == UINT64_MAX) first[pi] = base + (p + 1 - plen[pi]);
            }
        }
        carry_n = (nlmax - 1) < wn ? nlmax - 1 : wn;
        memcpy(carry, win + wn - carry_n, carry_n);
    }
    double t1 = now_s();
    fclose(fi);
    uint8_t got_sha[32];
    sha256_final(&whole, got_sha);
    if(memcmp(got_sha, h.sha_orig, 32) != 0) die("whole-file SHA-256 mismatch", NULL);
    size_t found = 0;
    for(size_t i = 0; i < np; i++) if(cnt[i]) found++;
    if(json){
        printf("{\"tool\":\"stream_msearch\",\"needles\":%zu,\"found\":%zu,\"blocks\":%u,\"ms\":%.3f,\"patterns\":[",
               np, found, h.n_blocks, (t1 - t0) * 1e3);
        for(size_t i = 0; i < np; i++){
            printf("%s{\"first\":", i ? "," : "");
            if(first[i] == UINT64_MAX) printf("null");
            else printf("%llu", (unsigned long long)first[i]);
            printf(",\"count\":%llu}", (unsigned long long)cnt[i]);
        }
        printf("]}\n");
    } else {
        printf("msearch: %zu needle(s), %llu bytes (whole sha256 OK) | %u blocks in %.3f ms\n",
               np, (unsigned long long)h.orig_size, h.n_blocks, (t1 - t0) * 1e3);
        for(size_t i = 0; i < np; i++){
            if(cnt[i]) printf("  needle %zu (%zu B): first at %llu, %llu match(es)\n",
                              i, plen[i], (unsigned long long)first[i], (unsigned long long)cnt[i]);
            else printf("  needle %zu (%zu B): never\n", i, plen[i]);
        }
        printf("%zu/%zu needle(s) found\n", found, np);
    }
    printf("MSEARCH PASS\n");
    free(carry); free(win); free(first); free(cnt);
    free(stored); free(raw);
    ac_free(&ac);
    free(owns);
    return 0;
}

// Exact in-stream search: decodes one block at a time (bounded memory), keeps
// the last needle_len-1 bytes so matches spanning block boundaries are found,
// and verifies every block SHA before using it. With --count it scans the whole
// stream and checks the whole-file SHA; otherwise it stops at the first match.
// With --sketch, blocks whose merged bottom-k sketch (with the previous block)
// cannot contain the needle are skipped without decoding: provably zero false
// negatives (core/bottomk.h).  A skipped predecessor is decoded on demand when
// the next block passes, so the boundary carry is always real data.  The
// filter is off for --count, which must hash every block for the whole-file SHA.
static int cmd_search(int argc, char **argv) {
    int count_only = 0, json = 0;
    const char *sketch_path = NULL, *inp = NULL, *needle_s = NULL, *needles_path = NULL;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--count")) count_only = 1;
        else if (!strcmp(argv[i], "--json")) json = 1;
        else if (!strcmp(argv[i], "--sketch")) {
            if (++i >= argc) die("--sketch needs a file", NULL);
            sketch_path = argv[i];
        } else if (!strcmp(argv[i], "--needles")) {
            if (++i >= argc) die("--needles needs a file", NULL);
            needles_path = argv[i];
        } else if (!inp) inp = argv[i];
        else if (!needle_s) needle_s = argv[i];
        else die("unexpected argument", argv[i]);
    }
    if (needles_path) {
        if (!inp || needle_s) die("usage: xeno_stream search <in> --needles <file> [--json]", NULL);
        return cmd_msearch(inp, needles_path, json);
    }
    if (!inp || !needle_s)
        die("usage: xeno_stream search <in> <needle> [--count] [--sketch <idx>] [--json]", NULL);
    const uint8_t *needle = (const uint8_t *)needle_s;
    size_t nl = strlen(needle_s);
    if (nl == 0 || nl > 1024) die("needle must be 1..1024 bytes", NULL);
    FILE *fi = fopen(inp, "rb");
    if (!fi) die("cannot open input", inp);
    uint64_t fsz = file_size(fi);
    if (fsz < XBS_HDR) { fclose(fi); die("file too short", inp); }
    XbsHdr h;
    read_header_file(fi, fsz, &h);
    if (h.index_bytes != (uint64_t)h.n_blocks * XBS_ENT) { fclose(fi); die("index size mismatch", NULL); }
    BottomK *bsk = NULL, nsk;
    int use_filter = 0;
    if (sketch_path && count_only) {
        printf("note: --sketch ignored with --count (the whole-file SHA needs every block)\n");
    } else if (sketch_path) {
        bsk = load_sketch(sketch_path, &h);
        if (nl >= BK_W) {
            bk_init(&nsk);
            bk_add_bytes(&nsk, needle, nl);
            use_filter = 1;
        } else {
            printf("note: needle shorter than %d bytes: sketch filter disabled\n", BK_W);
        }
    }
    uint8_t *stored = xmalloc((size_t)h.block_size * 2 + XBS_MAX_STORED_EXTRA);
    uint8_t *raw = xmalloc(h.block_size);
    size_t carry_n = 0;
    uint8_t *carry = xmalloc(nl); /* at most nl-1 bytes kept */
    uint8_t *win = xmalloc(nl - 1 + h.block_size);
    uint64_t matches = 0, first = 0;
    sha256_ctx whole;
    sha256_init(&whole);
    double t0 = now_s();
    uint32_t scanned = 0, skipped = 0, decoded = 0, last_dec = UINT32_MAX;
    for (uint32_t i = 0; i < h.n_blocks; i++) {
        if (use_filter) {
            BottomK merged = bsk[i ? i - 1 : 0];
            if (i) bk_merge(&merged, &bsk[i]);
            if (!bk_contains(&nsk, &merged)) { skipped++; continue; }
            if (i > 0 && last_dec != i - 1) {
                // Rebuild the boundary carry from the real previous block.
                uint32_t prl = 0;
                get_block(fi, &h, fsz, i - 1, stored, raw, &prl);
                carry_n = nl - 1 < prl ? nl - 1 : prl;
                memcpy(carry, raw + prl - carry_n, carry_n);
                last_dec = i - 1;
                decoded++;
            }
        }
        uint32_t rl = 0;
        get_block(fi, &h, fsz, i, stored, raw, &rl);
        last_dec = i;
        decoded++;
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
    double ms = (t1 - t0) * 1e3;
    if (json) {
        printf("{\"tool\":\"stream_search\",\"needle\":%zu,\"orig\":%llu,\"blocks\":%u,"
               "\"matches\":%llu,\"first\":%llu,\"decoded\":%u,\"skipped\":%u,"
               "\"filtered\":%s,\"ms\":%.3f}\n",
               nl, (unsigned long long)h.orig_size, h.n_blocks,
               (unsigned long long)matches, (unsigned long long)first,
               decoded, skipped, use_filter ? "true" : "false", ms);
    } else {
        if (count_only) printf("search: %llu match(es) of %zu-byte needle in %llu bytes (whole sha256 OK) | %u/%u blocks in %.3f ms\n",
                               (unsigned long long)matches, nl, (unsigned long long)h.orig_size,
                               scanned, h.n_blocks, ms);
        else if (matches) printf("search: first match at offset %llu (needle %zu B) after %u/%u blocks in %.3f ms\n",
                                 (unsigned long long)first, nl, scanned, h.n_blocks, ms);
        else printf("search: no match of %zu-byte needle in %llu bytes | %u/%u blocks in %.3f ms\n",
                    nl, (unsigned long long)h.orig_size, scanned, h.n_blocks, ms);
        if (use_filter) printf("sketch filter: decoded %u block(s), skipped %u/%u\n",
                               decoded, skipped, h.n_blocks);
    }
    printf("SEARCH PASS\n");
    free(bsk); free(win); free(carry); free(stored); free(raw);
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
        fprintf(stderr, "usage: xeno_stream encode|decode|extract|append|search|sketch|info ...\n");
        return 1;
    }
    if (!strcmp(argv[1], "encode")) return cmd_encode(argc, argv);
    if (!strcmp(argv[1], "decode")) return cmd_decode(argc, argv);
    if (!strcmp(argv[1], "extract")) return cmd_extract(argc, argv);
    if (!strcmp(argv[1], "append")) return cmd_append(argc, argv);
    if (!strcmp(argv[1], "search")) return cmd_search(argc, argv);
    if (!strcmp(argv[1], "sketch")) return cmd_sketch(argc, argv);
    if (!strcmp(argv[1], "info")) return cmd_info(argc, argv);
    die("unknown command", argv[1]);
    return 1;
}
