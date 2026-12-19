// xeno_log - append-only, tamper-evident log (XLG1).
//
// Each entry is sealed into a hash chain: entry_sha = SHA-256(0x00 || payload)
// and head_i = SHA-256(0x01 || head_{i-1} || entry_sha). Appending writes the
// entry first and commits the header (count, end offset, head) last, so a crash
// leaves an uncommitted tail that the next append overwrites. verify re-hashes
// every entry and the chain; given a previously published head it also detects
// truncation or rollback, which an unanchored log cannot detect by design.
//
//   xeno_log append <log> <file>          (creates the log if missing)
//   xeno_log verify <log> [head_hex|anchor_file]  (trusted anchor)
//   xeno_log anchor <log> <anchor_file>   (publishable head anchor, XLA1)
//   xeno_log repair <log> [--apply]      (drop an uncommitted/corrupt tail)
//   xeno_log compact <log> <out> <keep...>  (subset + anchor record XLC1)
//   xeno_log get    <log> <index> <out>
//   xeno_log info   <log>
//
// Header (68 B LE): "XLG1" | u32 version=1 | u32 flags=0 | u64 n_entries |
//   u64 data_off | u8 head[32] | u64 reserved=0.
// Entry: u32 len | u32 reserved=0 | u8 entry_sha[32] | u8 head[32] | payload.
// Anchor (60 B LE): "XLA1" | u32 version=1 | u32 flags=0 | u64 n_entries |
//   u64 data_off | u8 head[32].  Publish it anywhere (release asset, git
//   commit, paper): verify against it detects truncation and rollback.
// Limits: entry <= 64 MiB, n_entries <= 2^32-1. Appending is in-place (no full
// rewrite), so the log stays O(1) per append.
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif
#include "../tests/sha256mini.h"

#define XLG_HDR 68
#define XLG_REC 72
#define XLG_MAX_ENTRY (64ull << 20)
#define XLA_ANCHOR 60

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static void die(const char *msg, const char *arg) {
    if (arg) fprintf(stderr, "xeno_log: %s: %s\n", msg, arg);
    else fprintf(stderr, "xeno_log: %s\n", msg);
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
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static uint64_t get_u64(const uint8_t *p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; i++) v |= (uint64_t)p[i] << (8 * i);
    return v;
}
static void seek64(FILE *f, uint64_t off) {
#ifdef _WIN32
    if (_fseeki64(f, (long long)off, SEEK_SET) != 0) die("seek failed", NULL);
#else
    if (fseeko(f, (off_t)off, SEEK_SET) != 0) die("seek failed", NULL);
#endif
}
static uint64_t ftell64(FILE *f) {
#ifdef _WIN32
    return (uint64_t)_ftelli64(f);
#else
    return (uint64_t)ftello(f);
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
static void entry_sha(const uint8_t *data, size_t n, uint8_t out[32]) {
    uint8_t tag = 0;
    sha256_ctx c;
    sha256_init(&c);
    sha256_update(&c, &tag, 1);
    if (n) sha256_update(&c, data, n);
    sha256_final(&c, out);
}
static void chain_head(const uint8_t prev[32], const uint8_t esha[32], uint8_t out[32]) {
    uint8_t tag = 1;
    sha256_ctx c;
    sha256_init(&c);
    sha256_update(&c, &tag, 1);
    sha256_update(&c, prev, 32);
    sha256_update(&c, esha, 32);
    sha256_final(&c, out);
}

typedef struct { uint64_t n, data_off; uint8_t head[32]; } LogHdr;

static void read_header(FILE *f, LogHdr *h) {
    seek64(f, 0);
    uint8_t b[XLG_HDR];
    if (fread(b, 1, XLG_HDR, f) != XLG_HDR) die("short header", NULL);
    if (memcmp(b, "XLG1", 4) != 0 || get_u32(b + 4) != 1 || get_u32(b + 8) != 0 ||
        get_u64(b + 60) != 0) die("invalid log header", NULL);
    h->n = get_u64(b + 12);
    h->data_off = get_u64(b + 20);
    memcpy(h->head, b + 28, 32);
    if (h->data_off < XLG_HDR) die("invalid log header", NULL);
}
static void write_commit(FILE *f, uint64_t n, uint64_t data_off, const uint8_t head[32]) {
    uint8_t b[48];
    put_u64(b, n);
    put_u64(b + 8, data_off);
    memcpy(b + 16, head, 32);
    seek64(f, 12);
    if (fwrite(b, 1, sizeof b, f) != sizeof b) die("header commit failed", NULL);
}

static int cmd_append(int argc, char **argv) {
    if (argc != 4) die("usage: xeno_log append <log> <file>", NULL);
    const char *logp = argv[2], *inp = argv[3];
    FILE *fi = fopen(inp, "rb");
    if (!fi) die("cannot open input", inp);
    if (fseek(fi, 0, SEEK_END) != 0) die("seek failed", inp);
    long fl = ftell(fi);
    rewind(fi);
    if (fl < 0 || (unsigned long long)fl > XLG_MAX_ENTRY) { fclose(fi); die("entry exceeds 64 MiB", inp); }
    size_t len = (size_t)fl;
    uint8_t *data = xmalloc(len);
    if (len && fread(data, 1, len, fi) != len) { fclose(fi); die("short read", inp); }
    fclose(fi);

    FILE *f = fopen(logp, "r+b");
    int created = 0;
    if (!f) {
        f = fopen(logp, "w+b");
        if (!f) die("cannot create log", logp);
        uint8_t h[XLG_HDR] = {0};
        memcpy(h, "XLG1", 4);
        put_u32(h + 4, 1);
        put_u64(h + 20, XLG_HDR);
        if (fwrite(h, 1, XLG_HDR, f) != XLG_HDR) die("header write failed", logp);
        created = 1;
    }
    LogHdr h;
    read_header(f, &h);
    uint8_t esha[32], nhead[32];
    entry_sha(data, len, esha);
    chain_head(h.head, esha, nhead);
    seek64(f, h.data_off);
    uint8_t rec[XLG_REC] = {0};
    put_u32(rec, (uint32_t)len);
    memcpy(rec + 8, esha, 32);
    memcpy(rec + 40, nhead, 32);
    if (fwrite(rec, 1, XLG_REC, f) != XLG_REC ||
        (len && fwrite(data, 1, len, f) != len))
        die("entry write failed", logp);
    if (fflush(f) != 0) die("flush failed", logp);
    write_commit(f, h.n + 1, h.data_off + XLG_REC + len, nhead);
    if (fflush(f) != 0) die("flush failed", logp);
    fclose(f);
    char hex[65];
    sha256_hex(nhead, hex);
    printf("appended entry %llu (%zu B)%s | head %s\n",
           (unsigned long long)(h.n + 1), len, created ? " (new log)" : "", hex);
    printf("APPEND PASS\n");
    free(data);
    return 0;
}

// Walk and verify every committed entry; returns the final head and the last
// valid prefix (n_good entries ending at pos_good).  The header is NOT checked
// here: callers compare the prefix against it (verify) or rebuild it (repair).
static void walk(FILE *f, const LogHdr *h, uint8_t final_head[32], int *bad,
                 int verbose, uint64_t *n_good, uint64_t *pos_good) {
    uint8_t prev[32] = {0};
    uint64_t pos = XLG_HDR, good = 0, good_pos = XLG_HDR;
    *bad = 0;
    uint8_t *buf = xmalloc(1u << 20);
    for (uint64_t i = 0; i < h->n; i++) {
        seek64(f, pos);
        uint8_t rec[XLG_REC];
        if (fread(rec, 1, XLG_REC, f) != XLG_REC) { if (verbose) printf("entry %llu: truncated\n", (unsigned long long)i); *bad = 1; break; }
        uint32_t len = get_u32(rec);
        if (get_u32(rec + 4) != 0 || len > XLG_MAX_ENTRY || pos + XLG_REC + len > h->data_off) {
            if (verbose) printf("entry %llu: invalid length\n", (unsigned long long)i);
            *bad = 1; break;
        }
        sha256_ctx c;
        uint8_t tag = 0;
        sha256_init(&c);
        sha256_update(&c, &tag, 1);
        uint32_t left = len;
        while (left) {
            size_t want = left < (1u << 20) ? left : (1u << 20);
            if (fread(buf, 1, want, f) != want) { *bad = 2; break; }
            sha256_update(&c, buf, want);
            left -= (uint32_t)want;
        }
        if (*bad) { if (verbose) printf("entry %llu: truncated payload\n", (unsigned long long)i); *bad = 1; break; }
        uint8_t esha[32], chk[32];
        sha256_final(&c, esha);
        chain_head(prev, esha, chk);
        if (memcmp(esha, rec + 8, 32) != 0 || memcmp(chk, rec + 40, 32) != 0) {
            if (verbose) printf("entry %llu: SHA-256/chain mismatch\n", (unsigned long long)i);
            *bad = 1; break;
        }
        memcpy(prev, chk, 32);
        pos += XLG_REC + len;
        good++;
        good_pos = pos;
    }
    free(buf);
    memcpy(final_head, prev, 32);
    *n_good = good;
    *pos_good = good_pos;
}

static int cmd_anchor(int argc, char **argv) {
    if (argc != 4) die("usage: xeno_log anchor <log> <anchor_file>", NULL);
    FILE *f = fopen(argv[2], "rb");
    if (!f) die("cannot open log", argv[2]);
    LogHdr h;
    read_header(f, &h);
    fclose(f);
    uint8_t a[XLA_ANCHOR] = {0};
    memcpy(a, "XLA1", 4);
    put_u32(a + 4, 1);
    put_u64(a + 12, h.n);
    put_u64(a + 20, h.data_off);
    memcpy(a + 28, h.head, 32);
    FILE *fo = fopen(argv[3], "wb");
    if (!fo) die("cannot create anchor", argv[3]);
    if (fwrite(a, 1, sizeof a, fo) != sizeof a || fclose(fo) != 0)
        die("anchor write failed", argv[3]);
    char hex[65];
    sha256_hex(h.head, hex);
    printf("anchored %llu entries at %llu bytes | head %s -> %s\n",
           (unsigned long long)h.n, (unsigned long long)h.data_off, hex, argv[3]);
    printf("ANCHOR PASS\n");
    return 0;
}

static int cmd_repair(int argc, char **argv) {
    int apply = 0;
    if (argc == 4 && !strcmp(argv[3], "--apply")) apply = 1;
    else if (argc != 3) die("usage: xeno_log repair <log> [--apply]", NULL);
    FILE *f = fopen(argv[2], "r+b");
    if (!f) die("cannot open log", argv[2]);
    uint64_t fsz = file_size(f);
    if (fsz < XLG_HDR) { fclose(f); die("file too short", argv[2]); }
    uint8_t hb[XLG_HDR];
    seek64(f, 0);
    if (fread(hb, 1, XLG_HDR, f) != XLG_HDR) { fclose(f); die("short header", argv[2]); }
    if (memcmp(hb, "XLG1", 4) != 0 || get_u32(hb + 4) != 1) { fclose(f); die("not an XLG1 log", argv[2]); }
    LogHdr h;
    h.n = get_u64(hb + 12);
    h.data_off = get_u64(hb + 20);
    memcpy(h.head, hb + 28, 32);
    // Walk the whole file, not just what the (possibly torn) header claims:
    // an entry is valid only if its payload SHA and the chain both match.
    LogHdr wh = { UINT64_MAX, fsz, {0} };
    uint8_t head[32];
    int bad;
    uint64_t ng = 0, pg = XLG_HDR;
    walk(f, &wh, head, &bad, 1, &ng, &pg);
    int hdr_ok = pg == h.data_off && memcmp(head, h.head, 32) == 0;
    char hex[65];
    sha256_hex(head, hex);
    if (hdr_ok && fsz == pg) {
        fclose(f);
        printf("repair: log is consistent (%llu entries, head %s); nothing to do\n",
               (unsigned long long)ng, hex);
        printf("REPAIR PASS\n");
        return 0;
    }
    if (ng == 0 && h.n > 0) {
        fclose(f);
        die("no valid entry prefix - refusing to erase the log (inspect it by hand)", argv[2]);
    }
    printf("repair: keep %llu entr%s (through byte %llu), drop %llu byte(s)%s\n",
           (unsigned long long)ng, ng == 1 ? "y" : "ies", (unsigned long long)pg,
           (unsigned long long)(fsz > pg ? fsz - pg : 0),
           hdr_ok ? "" : ", header commit is stale");
    if (!apply) {
        fclose(f);
        printf("repair: dry run, pass --apply to rewrite\n");
        printf("REPAIR PASS\n");
        return 0;
    }
    // Truncate first, then commit the rebuilt header: a crash in between leaves
    // a header pointing past EOF, which verify still rejects (fail loud).
#ifdef _WIN32
    if (_chsize_s(_fileno(f), (long long)pg) != 0) { fclose(f); die("truncate failed", argv[2]); }
#else
    if (ftruncate(fileno(f), (off_t)pg) != 0) { fclose(f); die("truncate failed", argv[2]); }
#endif
    write_commit(f, ng, pg, head);
    if (fflush(f) != 0) { fclose(f); die("flush failed", argv[2]); }
    if (fclose(f) != 0) die("close failed", argv[2]);
    printf("repair: %llu entries kept, head %s | verify against the anchor next\n",
           (unsigned long long)ng, hex);
    printf("REPAIR PASS\n");
    return 0;
}

static int cmd_compact(int argc, char **argv) {
    if (argc < 4) die("usage: xeno_log compact <log> <out> <keep_index...>", NULL);
    if (!strcmp(argv[2], argv[3])) die("in and out must differ", NULL);
    FILE *fi = fopen(argv[2], "rb");
    if (!fi) die("cannot open log", argv[2]);
    LogHdr h;
    read_header(fi, &h);
    // Never compact a log that is not internally consistent.
    uint8_t head[32];
    int bad;
    uint64_t ng = 0, pg = XLG_HDR;
    walk(fi, &h, head, &bad, 1, &ng, &pg);
    if (bad || pg != h.data_off || memcmp(head, h.head, 32) != 0)
        { fclose(fi); die("source log does not verify; refusing to compact", argv[2]); }
    uint32_t nkeep = (uint32_t)(argc - 4);
    uint32_t *keep = xmalloc((nkeep ? nkeep : 1) * sizeof *keep);
    for (uint32_t i = 0; i < nkeep; i++) {
        char *end = NULL;
        unsigned long long v = strtoull(argv[4 + i], &end, 10);
        if (!end || *end || v >= h.n) { fclose(fi); die("keep index out of range", argv[4 + i]); }
        if (i && v <= keep[i - 1]) { fclose(fi); die("keep indexes must be strictly increasing", NULL); }
        keep[i] = (uint32_t)v;
    }
    FILE *fo = fopen(argv[3], "w+b");
    if (!fo) { fclose(fi); die("cannot create output", argv[3]); }
    uint8_t zero_hdr[XLG_HDR];
    memset(zero_hdr, 0, sizeof zero_hdr);
    if (fwrite(zero_hdr, 1, XLG_HDR, fo) != XLG_HDR) die("header write failed", argv[3]);

    // Entry 0 of the compacted log is the anchor record: it commits the old
    // entry count and head, plus which indexes were kept.  It proves the
    // lineage to anyone holding the old head; it cannot prove the kept
    // payloads were in the old log without it (that would need the old log).
    size_t plen = 48 + (size_t)nkeep * 4;
    uint8_t *pl = xmalloc(plen);
    memcpy(pl, "XLC1", 4);
    put_u64(pl + 4, h.n);
    memcpy(pl + 12, h.head, 32);
    put_u32(pl + 44, nkeep);
    for (uint32_t i = 0; i < nkeep; i++) put_u32(pl + 48 + (size_t)i * 4, keep[i]);
    uint8_t hd[32] = {0}, esha[32], h2[32];
    entry_sha(pl, plen, esha);
    chain_head(hd, esha, h2);
    uint8_t rec[XLG_REC];
    memset(rec, 0, sizeof rec);
    put_u32(rec, (uint32_t)plen);
    memcpy(rec + 8, esha, 32);
    memcpy(rec + 40, h2, 32);
    if (fwrite(rec, 1, XLG_REC, fo) != XLG_REC || fwrite(pl, 1, plen, fo) != plen)
        die("write failed", argv[3]);
    memcpy(hd, h2, 32);
    uint64_t count = 1, pos_out = XLG_HDR + XLG_REC + plen;

    // Copy the kept payloads, re-chained in their new order.
    uint64_t pos_src = XLG_HDR;
    uint32_t ki = 0;
    for (uint64_t i = 0; i < h.n && ki < nkeep; i++) {
        seek64(fi, pos_src);
        uint8_t srec[XLG_REC];
        if (fread(srec, 1, XLG_REC, fi) != XLG_REC) die("truncated log", argv[2]);
        uint32_t len = get_u32(srec);
        if (i == keep[ki]) {
            uint8_t *data = xmalloc(len);
            if (len && fread(data, 1, len, fi) != len) { free(data); die("truncated entry", argv[2]); }
            chain_head(hd, srec + 8, h2);
            uint8_t orec[XLG_REC];
            memset(orec, 0, sizeof orec);
            put_u32(orec, len);
            memcpy(orec + 8, srec + 8, 32);
            memcpy(orec + 40, h2, 32);
            seek64(fo, pos_out);
            if (fwrite(orec, 1, XLG_REC, fo) != XLG_REC || (len && fwrite(data, 1, len, fo) != len))
                { free(data); die("write failed", argv[3]); }
            pos_out += XLG_REC + len;
            memcpy(hd, h2, 32);
            count++;
            ki++;
            free(data);
        }
        pos_src += XLG_REC + len;
    }
    if (ki != nkeep) { fclose(fi); fclose(fo); die("entry copy incomplete", argv[2]); }
    seek64(fo, 0);
    uint8_t hb[XLG_HDR];
    memset(hb, 0, sizeof hb);
    memcpy(hb, "XLG1", 4);
    put_u32(hb + 4, 1);
    put_u64(hb + 12, count);
    put_u64(hb + 20, pos_out);
    memcpy(hb + 28, hd, 32);
    if (fwrite(hb, 1, XLG_HDR, fo) != XLG_HDR || fflush(fo) != 0) die("header write failed", argv[3]);
    if (fclose(fo) != 0) die("close failed", argv[3]);
    fclose(fi);
    char hex[65];
    sha256_hex(hd, hex);
    printf("compacted %llu entries -> %llu entries (%u kept + 1 anchor record) | new head %s\n",
           (unsigned long long)h.n, (unsigned long long)count, nkeep, hex);
    printf("COMPACT PASS\n");
    free(keep); free(pl);
    return 0;
}

static int cmd_verify(int argc, char **argv) {
    if (argc != 3 && argc != 4) die("usage: xeno_log verify <log> [head_hex]", NULL);
    FILE *f = fopen(argv[2], "rb");
    if (!f) die("cannot open log", argv[2]);
    LogHdr h;
    read_header(f, &h);
    double t0 = now_s();
    uint8_t head[32];
    int bad;
    uint64_t ng = 0, pg = XLG_HDR;
    walk(f, &h, head, &bad, 1, &ng, &pg);
    if (!bad && (pg != h.data_off || memcmp(head, h.head, 32) != 0)) {
        printf("header does not match the entry chain\n");
        bad = 1;
    }
    uint64_t fsz = file_size(f);
    fclose(f);
    if (!bad && argc == 4) {
        uint8_t want[32];
        int from_file = 0;
        if (!parse_hex32(argv[3], want)) {
            FILE *af = fopen(argv[3], "rb");
            if (!af) die("bad head hex or unreadable anchor", argv[3]);
            uint8_t a[XLA_ANCHOR];
            if (fread(a, 1, sizeof a, af) != sizeof a || fgetc(af) != EOF) {
                fclose(af); die("bad anchor size", argv[3]);
            }
            fclose(af);
            if (memcmp(a, "XLA1", 4) != 0 || get_u32(a + 4) != 1 || get_u32(a + 8) != 0)
                die("invalid anchor", argv[3]);
            memcpy(want, a + 28, 32);
            from_file = 1;
        }
        if (memcmp(want, head, 32) != 0) {
            printf("verify: anchored head mismatch (log truncated, rolled back or rewritten)\n");
            bad = 1;
        } else {
            printf("verify: anchor %s matches\n", from_file ? "file" : "hex");
        }
    }
    char hex[65];
    sha256_hex(head, hex);
    if (bad) { printf("VERIFY FAIL\n"); return 1; }
    printf("verify: %llu entries, head %s, %llu bytes in %.3f ms%s\n",
           (unsigned long long)h.n, hex, (unsigned long long)fsz, (now_s() - t0) * 1e3,
           argc == 4 ? " (anchored)" : " (unanchored: truncation not detectable)");
    printf("VERIFY PASS\n");
    return 0;
}

static int cmd_get(int argc, char **argv) {
    if (argc != 5) die("usage: xeno_log get <log> <index> <out>", NULL);
    FILE *f = fopen(argv[2], "rb");
    if (!f) die("cannot open log", argv[2]);
    LogHdr h;
    read_header(f, &h);
    char *end = NULL;
    unsigned long long idx = strtoull(argv[3], &end, 10);
    if (!end || *end || idx >= h.n) { fclose(f); die("index out of range", argv[3]); }
    uint64_t pos = XLG_HDR;
    for (unsigned long long i = 0; i < idx; i++) {
        seek64(f, pos);
        uint8_t rec[XLG_REC];
        if (fread(rec, 1, XLG_REC, f) != XLG_REC) { fclose(f); die("truncated log", argv[2]); }
        pos += XLG_REC + get_u32(rec);
    }
    seek64(f, pos);
    uint8_t rec[XLG_REC];
    if (fread(rec, 1, XLG_REC, f) != XLG_REC) { fclose(f); die("truncated log", argv[2]); }
    uint32_t len = get_u32(rec);
    uint8_t *data = xmalloc(len);
    if (fread(data, 1, len, f) != len) { fclose(f); die("truncated entry", argv[2]); }
    fclose(f);
    uint8_t esha[32];
    entry_sha(data, len, esha);
    if (memcmp(esha, rec + 8, 32) != 0) { free(data); die("entry SHA-256 mismatch", argv[3]); }
    FILE *fo = fopen(argv[4], "wb");
    if (!fo) die("cannot create output", argv[4]);
    if (len && fwrite(data, 1, len, fo) != len) { fclose(fo); die("write failed", argv[4]); }
    fclose(fo);
    printf("got entry %llu (%u B) -> %s | entry sha256 OK\n", idx, len, argv[4]);
    printf("GET PASS\n");
    free(data);
    return 0;
}

static int cmd_info(int argc, char **argv) {
    if (argc != 3) die("usage: xeno_log info <log>", NULL);
    FILE *f = fopen(argv[2], "rb");
    if (!f) die("cannot open log", argv[2]);
    LogHdr h;
    read_header(f, &h);
    uint64_t fsz = file_size(f);
    fclose(f);
    char hex[65];
    sha256_hex(h.head, hex);
    printf("log: %llu entries, data %llu bytes, file %llu bytes, head %s\n",
           (unsigned long long)h.n, (unsigned long long)(h.data_off - XLG_HDR),
           (unsigned long long)fsz, hex);
    printf("INFO PASS\n");
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: xeno_log append|verify|anchor|repair|compact|get|info ...\n");
        return 1;
    }
    if (!strcmp(argv[1], "append")) return cmd_append(argc, argv);
    if (!strcmp(argv[1], "verify")) return cmd_verify(argc, argv);
    if (!strcmp(argv[1], "anchor")) return cmd_anchor(argc, argv);
    if (!strcmp(argv[1], "repair")) return cmd_repair(argc, argv);
    if (!strcmp(argv[1], "compact")) return cmd_compact(argc, argv);
    if (!strcmp(argv[1], "get")) return cmd_get(argc, argv);
    if (!strcmp(argv[1], "info")) return cmd_info(argc, argv);
    if (argc == 3) { /* xeno_log <log>: convenience, same as verify */
        char *a[3] = {argv[0], (char *)"verify", argv[2]};
        return cmd_verify(3, a);
    }
    die("unknown command", argv[1]);
    return 1;
}
