// xeno_mini - minimal, portable verifier for XENO artifacts.
//
// One C99 file, no SIMD, no OpenMP, no xeno_core.h: it only parses the metadata
// and re-hashes the STORED bytes with SHA-256, so a downloaded artifact can be
// checked anywhere (firmware, browser/WASM toolchain, any CPU).
//
//   xeno_mini <artifact>
//
// Auto-detected by magic:
//   XSL1 seal manifest      root == Merkle(leaves) (domain-separated, odd carried)
//   XNB1 bundle archive     every entry's stored bytes match sha_stored
//   XBS1 block stream       every block's stored bytes match sha256_stored
//   XSP1 split manifest     every part matches its sha_part, whole matches sha_whole
//   XCM1 dedup manifest     header/limits only (the chunks live in a store dir)
//
// What it cannot check without a decoder: the RAW side of bundle/stream entries
// (sha_raw, sha256_original) - that needs XN27. It still detects any corruption
// of the bytes on disk, which is what a download can suffer.
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include "../tests/sha256mini.h"

#define MBUF (1u << 20)

static void die(const char *msg, const char *arg) {
    if (arg) fprintf(stderr, "xeno_mini: %s: %s\n", msg, arg);
    else fprintf(stderr, "xeno_mini: %s\n", msg);
    exit(1);
}
static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) die("out of memory", NULL);
    return p;
}
static uint32_t get_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static uint64_t get_u64(const uint8_t *p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; i++) v |= (uint64_t)p[i] << (8 * i);
    return v;
}
static uint64_t fsize(FILE *f) {
    if (fseek(f, 0, SEEK_END) != 0) return UINT64_MAX;
    long n = ftell(f);
    if (fseek(f, 0, SEEK_SET) != 0) return UINT64_MAX;
    return n < 0 ? UINT64_MAX : (uint64_t)n;
}
// Hash [off, off+len) of f; f is left at off+len.
static int sha_range(FILE *f, uint64_t off, uint64_t len, uint8_t out[32]) {
    if (fseek(f, (long)off, SEEK_SET) != 0) return 0;
    sha256_ctx c;
    sha256_init(&c);
    uint8_t *buf = xmalloc(MBUF);
    while (len) {
        size_t want = (size_t)(len < MBUF ? len : MBUF);
        if (fread(buf, 1, want, f) != want) { free(buf); return 0; }
        sha256_update(&c, buf, want);
        len -= want;
    }
    free(buf);
    sha256_final(&c, out);
    return 1;
}
static void hex(const uint8_t h[32], char out[65]) { sha256_hex(h, out); }

// ---------------- XSL1 ----------------
static int check_xsl(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open", path);
    uint64_t fsz = fsize(f);
    uint8_t h[68];
    if (fsz < 68 || fread(h, 1, 68, f) != 68) { fclose(f); return 0; }
    if (memcmp(h, "XSL1", 4) != 0 || get_u32(h + 4) != 1 || get_u32(h + 16) != 0 ||
        get_u64(h + 20) != 0) { fclose(f); return 0; }
    uint32_t cs = get_u32(h + 8), n = get_u32(h + 12);
    uint64_t fsize_v = get_u64(h + 28);
    if (cs < 1024 || cs > 1048576u || n > (1u << 20)) { fclose(f); return 0; }
    uint64_t expect = fsize_v == 0 ? 0 : (fsize_v + cs - 1) / cs;
    if (expect != n || fsz != 68 + (uint64_t)n * 32) { fclose(f); return 0; }
    uint8_t *leaves = xmalloc((size_t)(n ? n : 1) * 32);
    if (n && fread(leaves, 32, n, f) != n) { fclose(f); free(leaves); return 0; }
    fclose(f);
    uint8_t *cur = xmalloc((size_t)(n ? n : 1) * 32), *nxt = xmalloc((size_t)(n ? n : 1) * 32);
    if (n) memcpy(cur, leaves, (size_t)n * 32);
    uint32_t sz = n;
    if (sz == 0) {
        sha256_ctx c;
        sha256_init(&c);
        sha256_final(&c, cur);
    }
    while (sz > 1) {
        uint32_t nsz = (sz + 1) / 2;
        for (uint32_t j = 0; j < nsz; j++) {
            uint32_t a = 2 * j;
            if (a + 1 < sz) {
                uint8_t tag = 1;
                sha256_ctx c;
                sha256_init(&c);
                sha256_update(&c, &tag, 1);
                sha256_update(&c, cur + (size_t)a * 32, 32);
                sha256_update(&c, cur + (size_t)(a + 1) * 32, 32);
                sha256_final(&c, nxt + (size_t)j * 32);
            } else memcpy(nxt + (size_t)j * 32, cur + (size_t)a * 32, 32);
        }
        memcpy(cur, nxt, (size_t)nsz * 32);
        sz = nsz;
    }
    int ok = memcmp(cur, h + 36, 32) == 0;
    if (!ok) {
        char e[65], g[65];
        hex(h + 36, e); hex(cur, g);
        fprintf(stderr, "xeno_mini: root mismatch: manifest %s recomputed %s\n", e, g);
    }
    free(cur); free(nxt); free(leaves);
    return ok;
}

// ---------------- XNB1 ----------------
static int check_xnb(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open", path);
    uint64_t fsz = fsize(f);
    uint8_t h[32];
    if (fsz < 32 || fread(h, 1, 32, f) != 32) { fclose(f); return 0; }
    if (memcmp(h, "XNB1", 4) != 0 || get_u32(h + 4) != 1 || get_u32(h + 12) != 0 ||
        get_u64(h + 24) != 0) { fclose(f); return 0; }
    uint32_t n = get_u32(h + 8);
    uint64_t tb = get_u64(h + 16);
    if (n == 0 || n > 1024 || tb > (64ull << 20) || tb > fsz - 32) { fclose(f); return 0; }
    uint8_t *tab = xmalloc((size_t)tb);
    if (fread(tab, 1, (size_t)tb, f) != tb) { fclose(f); free(tab); return 0; }
    uint64_t t_end = 32 + tb, prev_end = t_end, pos = 0;
    int ok = 1;
    for (uint32_t i = 0; i < n && ok; i++) {
        if (tb - pos < 96) { ok = 0; break; }
        const uint8_t *e = tab + pos;
        uint32_t nl = get_u32(e), mode = get_u32(e + 4);
        uint64_t raw = get_u64(e + 8), off = get_u64(e + 16), st = get_u64(e + 24);
        if (nl == 0 || nl > 255 || tb - pos - 96 < nl || mode > 1) { ok = 0; break; }
        if (raw > (1ull << 30) || st > (1ull << 30)) { ok = 0; break; }
        if (st && (off < prev_end || off > fsz || st > fsz - off)) { ok = 0; break; }
        if (st) prev_end = off + st;
        if (st) {
            uint8_t got[32];
            if (!sha_range(f, off, st, got) || memcmp(got, e + 64, 32) != 0) {
                char nm[256];
                memcpy(nm, e + 96, nl); nm[nl] = 0;
                fprintf(stderr, "xeno_mini: entry %u (%s): stored SHA-256 mismatch\n", i, nm);
                ok = 0; break;
            }
        }
        pos += 96 + nl;
    }
    fclose(f); free(tab);
    return ok;
}

// ---------------- XBS1 ----------------
static int check_xbs(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open", path);
    uint64_t fsz = fsize(f);
    uint8_t h[80];
    if (fsz < 80 || fread(h, 1, 80, f) != 80) { fclose(f); return 0; }
    if (memcmp(h, "XBS1", 4) != 0 || get_u32(h + 4) != 1 || get_u32(h + 8) != 0 ||
        get_u32(h + 20) != 0) { fclose(f); return 0; }
    uint32_t bs = get_u32(h + 12), nb = get_u32(h + 16);
    uint64_t orig = get_u64(h + 24), ioff = get_u64(h + 32), ib = get_u64(h + 40);
    if (bs < 4096 || bs > 1048576u || nb > 262144u) { fclose(f); return 0; }
    if (ioff < 80 || ioff > fsz || ib != (uint64_t)nb * 80 || ib > fsz - ioff) { fclose(f); return 0; }
    uint8_t *idx = xmalloc((size_t)(ib ? ib : 1));
    if (fseek(f, (long)ioff, SEEK_SET) != 0 || (ib && fread(idx, 1, (size_t)ib, f) != ib)) {
        fclose(f); free(idx); return 0;
    }
    uint64_t expect_off = 80, raw_sum = 0;
    int ok = 1;
    for (uint32_t i = 0; i < nb && ok; i++) {
        const uint8_t *e = idx + (size_t)i * 80;
        uint64_t off = get_u64(e);
        uint32_t sl = get_u32(e + 8), rl = get_u32(e + 12);
        if (off != expect_off || sl > 2ull * rl + 65536u || off > fsz || sl > fsz - off) { ok = 0; break; }
        if (rl > bs) { ok = 0; break; }
        uint8_t got[32];
        if (!sha_range(f, off, sl, got) || memcmp(got, e + 16, 32) != 0) {
            fprintf(stderr, "xeno_mini: block %u: stored SHA-256 mismatch\n", i);
            ok = 0; break;
        }
        expect_off = off + sl;
        raw_sum += rl;
    }
    if (ok && (expect_off != ioff || raw_sum != orig)) ok = 0;
    fclose(f); free(idx);
    return ok;
}

// ---------------- XSP1 ----------------
static int check_xsp(const char *path) {
    size_t pl = strlen(path);
    if (pl < 5 || strcmp(path + pl - 4, ".xsp") != 0) return 0;
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open", path);
    uint64_t fsz = fsize(f);
    uint8_t h[68];
    if (fsz < 68 || fread(h, 1, 68, f) != 68) { fclose(f); return 0; }
    if (memcmp(h, "XSP1", 4) != 0 || get_u32(h + 4) != 1 || get_u32(h + 8) != 0 ||
        get_u32(h + 16) != 0) { fclose(f); return 0; }
    uint32_t np = get_u32(h + 12);
    uint64_t psz = get_u64(h + 20), orig = get_u64(h + 28);
    if (psz < 1 || psz > (1ull << 40) || orig > (1ull << 42) || np > 100000u ||
        fsz != 68 + (uint64_t)np * 40) { fclose(f); return 0; }
    uint8_t *ents = xmalloc((size_t)(np ? np : 1) * 40);
    if (np && fread(ents, 40, np, f) != np) { fclose(f); free(ents); return 0; }
    fclose(f);
    char *prefix = xmalloc(pl);
    memcpy(prefix, path, pl - 4); prefix[pl - 4] = 0;
    sha256_ctx whole;
    sha256_init(&whole);
    uint64_t total = 0;
    int ok = 1;
    uint8_t *buf = xmalloc(MBUF);
    for (uint32_t i = 0; i < np && ok; i++) {
        uint64_t ln = get_u64(ents + (size_t)i * 40);
        char pn[1024];
        snprintf(pn, sizeof pn, "%s.%05u", prefix, i);
        FILE *pf = fopen(pn, "rb");
        if (!pf) { fprintf(stderr, "xeno_mini: missing part %u\n", i); ok = 0; break; }
        if (fsize(pf) != ln) { fclose(pf); fprintf(stderr, "xeno_mini: part %u size mismatch\n", i); ok = 0; break; }
        sha256_ctx pc;
        sha256_init(&pc);
        uint64_t left = ln;
        while (left) {
            size_t want = (size_t)(left < MBUF ? left : MBUF);
            if (fread(buf, 1, want, pf) != want) { ok = 0; break; }
            sha256_update(&pc, buf, want);
            sha256_update(&whole, buf, want);
            left -= want;
        }
        fclose(pf);
        uint8_t ph[32];
        sha256_final(&pc, ph);
        if (!ok || memcmp(ph, ents + (size_t)i * 40 + 8, 32) != 0) {
            fprintf(stderr, "xeno_mini: part %u: SHA-256 mismatch\n", i);
            ok = 0; break;
        }
        total += ln;
    }
    uint8_t wh[32];
    sha256_final(&whole, wh);
    if (ok && (total != orig || memcmp(wh, h + 36, 32) != 0)) {
        fprintf(stderr, "xeno_mini: whole SHA-256/size mismatch\n");
        ok = 0;
    }
    free(buf); free(prefix); free(ents);
    return ok;
}

// ---------------- XCM1 ----------------
static int check_xcm(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open", path);
    uint64_t fsz = fsize(f);
    uint8_t h[60];
    if (fsz < 60 || fread(h, 1, 60, f) != 60) { fclose(f); return 0; }
    fclose(f);
    if (memcmp(h, "XCM1", 4) != 0 || get_u32(h + 4) != 1 || get_u32(h + 8) != 0 ||
        get_u32(h + 16) != 0) return 0;
    uint32_t n = get_u32(h + 12);
    uint64_t orig = get_u64(h + 20);
    if (n > (1u << 20) || orig > (1ull << 40) || fsz != 60 + (uint64_t)n * 32) return 0;
    if ((orig == 0) != (n == 0) || orig < n || orig > (uint64_t)n * 65536) return 0;
    printf("xeno_mini: XCM1 structure OK (%u chunks); chunk files live in a store dir\n", n);
    return 1;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: xeno_mini <artifact>\n");
        return 1;
    }
    const char *p = argv[1];
    FILE *f = fopen(p, "rb");
    if (!f) die("cannot open", p);
    uint8_t magic[4] = {0};
    size_t got = fread(magic, 1, 4, f);
    fclose(f);
    if (got != 4) die("file shorter than 4 bytes", p);
    int ok;
    const char *kind;
    if (memcmp(magic, "XSL1", 4) == 0) { kind = "XSL1 seal manifest"; ok = check_xsl(p); }
    else if (memcmp(magic, "XNB1", 4) == 0) { kind = "XNB1 bundle"; ok = check_xnb(p); }
    else if (memcmp(magic, "XBS1", 4) == 0) { kind = "XBS1 stream"; ok = check_xbs(p); }
    else if (memcmp(magic, "XSP1", 4) == 0) { kind = "XSP1 split"; ok = check_xsp(p); }
    else if (memcmp(magic, "XCM1", 4) == 0) { kind = "XCM1 dedup manifest"; ok = check_xcm(p); }
    else die("unknown artifact magic", p);
    if (!ok) {
        printf("MINI FAIL: %s\n", kind);
        return 1;
    }
    printf("MINI PASS: %s\n", kind);
    return 0;
}
