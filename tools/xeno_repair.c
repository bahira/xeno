// xeno_repair: exact reconstruction of zeroed regions in a file.
//
// Given a damaged file with exactly 4 zeroed holes (fixed offsets and lengths),
// a candidate list per hole, and the CRC32 of the original file, recovers the
// original content by GF(2) algebra plus a 2-way meet-in-the-middle.
//
// Why it is exact: at fixed hole lengths CRC32 is affine over GF(2), so
//   crc(repaired) = crc(damaged) XOR d0(c0) XOR d1(c1) XOR d2(c2) XOR d3(c3)
// where di(ci) is the per-hole delta (independent of the other holes). The
// 4-way search therefore splits into two 2-way joins: build every d0^d1 in a
// hash table, then probe need^d2^d3 - 2 * 65536 work instead of 256^4.
//
// Inspired by alesha-pro/weird-silicon 04-lazarus-crc (MIT); this is an
// independent implementation over the standard CRC32 (reflected, poly
// 0xEDB88320, zlib-compatible).
//
// Usage:
//   xeno_repair damaged.bin out.bin
//     --hole off0 len0 --hole off1 len1 --hole off2 len2 --hole off3 len3
//     --cands c0.txt c1.txt c2.txt c3.txt --crc 0xTARGET
//
// Each candidates file holds one candidate per line, each exactly the hole
// length in bytes (trailing CR/LF stripped). Exit code 0 when a combination
// matching the CRC32 is found and written, 1 otherwise.
//
// Limits: CRC32 alone has a 2^-32 false-accept chance per checked hit, so the
// caller should also compare the output's SHA-256 with the surviving digest
// (`sha256sum out.bin`). By GF(2) linearity of CRC in (state, byte), a hole's
// delta is its candidate state propagated through ZERO bytes only; that map is
// precomputed per hole by matrix exponentiation in O(log n), so the cost per
// candidate is O(hole length + 32), not O(file size) - but the file itself is
// read once into memory.

#define _POSIX_C_SOURCE 200809L

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint32_t crc_tab[256];

static void crc_init(void) {
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = i;
        for (int k = 0; k < 8; k++) c = (c & 1) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        crc_tab[i] = c;
    }
}

static uint32_t crc_byte(uint32_t st, uint8_t b) { return crc_tab[(st ^ b) & 0xff] ^ (st >> 8); }

static uint32_t crc_buf(uint32_t st, const uint8_t *p, size_t n) {
    while (n--) st = crc_byte(st, *p++);
    return st;
}

static uint32_t crc32_full(const uint8_t *p, size_t n) { return crc_buf(0xFFFFFFFFu, p, n) ^ 0xFFFFFFFFu; }

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

static void die(const char *msg, const char *arg) {
    if (arg) fprintf(stderr, "xeno_repair: %s: %s\n", msg, arg);
    else fprintf(stderr, "xeno_repair: %s\n", msg);
    exit(2);
}

static uint8_t *read_file(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open", path);
    if (fseek(f, 0, SEEK_END) != 0) die("seek failed", path);
    long sz = ftell(f);
    if (sz < 0) die("tell failed", path);
    rewind(f);
    uint8_t *buf = malloc((size_t)sz + 1);
    if (!buf) die("out of memory", NULL);
    if (sz && fread(buf, 1, (size_t)sz, f) != (size_t)sz) die("short read", path);
    fclose(f);
    *n = (size_t)sz;
    return buf;
}

typedef struct {
    size_t off, len;
    uint8_t **cands;
    size_t ncand;
    uint32_t basis[32]; // images of the 32 basis bits after (n - hole end) zero steps
} Hole;

static void load_candidates(Hole *h, const char *path) {
    size_t n;
    uint8_t *raw = read_file(path, &n);
    size_t cap = 64, count = 0;
    uint8_t **cands = malloc(cap * sizeof(*cands));
    if (!cands) die("out of memory", NULL);
    size_t i = 0;
    while (i < n) {
        size_t j = i;
        while (j < n && raw[j] != '\n') j++;
        size_t len = j - i;
        if (len && raw[i + len - 1] == '\r') len--;
        if (len) {
            if (len != h->len) die("candidate length != hole length in", path);
            if (count == cap) {
                cap *= 2;
                cands = realloc(cands, cap * sizeof(*cands));
                if (!cands) die("out of memory", NULL);
            }
            cands[count] = malloc(len);
            if (!cands[count]) die("out of memory", NULL);
            memcpy(cands[count], raw + i, len);
            count++;
        }
        i = j + 1;
    }
    free(raw);
    if (count == 0) die("no candidates in", path);
    h->cands = cands;
    h->ncand = count;
}

static uint32_t zstep(uint32_t st) { return crc_tab[st & 0xff] ^ (st >> 8); }

// Compose two 32x32 GF(2) maps, each given as the images of the 32 basis bits.
static void map_mul(const uint32_t *a, const uint32_t *b, uint32_t *out) {
    for (int j = 0; j < 32; j++) {
        uint32_t v = b[j], r = 0;
        for (int i = 0; i < 32; i++)
            if ((v >> i) & 1u) r ^= a[i];
        out[j] = r;
    }
}

// basis = image of e_j under k applications of zstep (binary exponentiation).
static void zero_pow(size_t k, uint32_t *basis) {
    uint32_t base[32], tmp[32];
    for (int j = 0; j < 32; j++) {
        basis[j] = 1u << j;
        base[j] = zstep(1u << j);
    }
    while (k) {
        if (k & 1) {
            map_mul(base, basis, tmp);
            memcpy(basis, tmp, sizeof(tmp));
        }
        map_mul(base, base, tmp);
        memcpy(base, tmp, sizeof(tmp));
        k >>= 1;
    }
}

static uint32_t delta(const Hole *h, const uint8_t *c) {
    uint32_t st = crc_buf(0u, c, h->len); // linear part of the candidate state
    uint32_t d = 0;
    for (int j = 0; j < 32; j++)
        if ((st >> j) & 1u) d ^= h->basis[j];
    return d;
}

int main(int argc, char **argv) {
    if (argc < 4) die("usage: xeno_repair damaged.bin out.bin --hole off len (x4) --cands a b c d --crc 0x...", NULL);
    const char *dam_path = argv[1];
    const char *out_path = argv[2];
    Hole holes[4];
    memset(holes, 0, sizeof(holes));
    int nhole = 0, ncand_files = 0;
    const char *cand_paths[4] = {0};
    uint32_t target = 0;
    int have_crc = 0;

    for (int a = 3; a < argc; a++) {
        if (!strcmp(argv[a], "--hole") && a + 2 < argc) {
            if (nhole == 4) die("exactly 4 holes are supported", NULL);
            holes[nhole].off = (size_t)strtoull(argv[++a], NULL, 0);
            holes[nhole].len = (size_t)strtoull(argv[++a], NULL, 0);
            if (holes[nhole].len == 0) die("hole length must be > 0", NULL);
            nhole++;
        } else if (!strcmp(argv[a], "--cands")) {
            while (a + 1 < argc && strncmp(argv[a + 1], "--", 2)) {
                if (ncand_files == 4) die("exactly 4 candidate files are supported", NULL);
                cand_paths[ncand_files++] = argv[++a];
            }
        } else if (!strcmp(argv[a], "--crc") && a + 1 < argc) {
            target = (uint32_t)strtoul(argv[++a], NULL, 0);
            have_crc = 1;
        } else {
            die("unexpected argument", argv[a]);
        }
    }
    if (nhole != 4 || ncand_files != 4 || !have_crc) die("need 4 holes, 4 candidate files and --crc", NULL);

    crc_init();
    size_t n;
    uint8_t *dam = read_file(dam_path, &n);
    for (int i = 0; i < 4; i++) {
        if (holes[i].off + holes[i].len > n) die("hole outside the file", NULL);
        for (int k = 0; k < i; k++)
            if (holes[i].off < holes[k].off + holes[k].len && holes[k].off < holes[i].off + holes[i].len)
                die("overlapping holes", NULL);
        load_candidates(&holes[i], cand_paths[i]);
        zero_pow(n - (holes[i].off + holes[i].len), holes[i].basis);
    }

    const uint32_t need = target ^ crc32_full(dam, n);
    double t0 = now_ms();

    size_t n0 = holes[0].ncand, n1 = holes[1].ncand, n2 = holes[2].ncand, n3 = holes[3].ncand;
    uint32_t *d0 = malloc(n0 * 4), *d1 = malloc(n1 * 4), *d2 = malloc(n2 * 4), *d3 = malloc(n3 * 4);
    if (!d0 || !d1 || !d2 || !d3) die("out of memory", NULL);
    for (size_t i = 0; i < n0; i++) d0[i] = delta(&holes[0], holes[0].cands[i]);
    for (size_t i = 0; i < n1; i++) d1[i] = delta(&holes[1], holes[1].cands[i]);
    for (size_t i = 0; i < n2; i++) d2[i] = delta(&holes[2], holes[2].cands[i]);
    for (size_t i = 0; i < n3; i++) d3[i] = delta(&holes[3], holes[3].cands[i]);

    // Hash table of every left pair (d0 ^ d1), with chaining so no key is lost.
    size_t npairs = n0 * n1;
    size_t hsize = 1;
    while (hsize < npairs * 2) hsize <<= 1;
    const uint32_t EMPTY = 0xFFFFFFFFu;
    uint32_t *head = malloc(hsize * sizeof(*head));
    uint32_t *next = malloc(npairs * sizeof(*next));
    uint32_t *pair = malloc(npairs * sizeof(*pair));
    if (!head || !next || !pair) die("out of memory", NULL);
    memset(head, 0xFF, hsize * sizeof(*head));
    for (size_t i = 0; i < n0; i++) {
        for (size_t j = 0; j < n1; j++) {
            size_t idx = i * n1 + j;
            uint32_t key = d0[i] ^ d1[j];
            size_t b = (key * 0x9E3779B1u) & (hsize - 1);
            pair[idx] = (uint32_t)idx;
            next[idx] = head[b];
            head[b] = (uint32_t)idx;
        }
    }

    size_t hits = 0, checks = 0;
    int found = 0;
    size_t f0 = 0, f1 = 0, f2 = 0, f3 = 0;
    uint8_t *repaired = malloc(n);
    if (!repaired) die("out of memory", NULL);
    for (size_t i = 0; i < n2 && !found; i++) {
        for (size_t j = 0; j < n3 && !found; j++) {
            uint32_t key = need ^ d2[i] ^ d3[j];
            size_t b = (key * 0x9E3779B1u) & (hsize - 1);
            for (uint32_t e = head[b]; e != EMPTY; e = next[e]) {
                size_t l0 = e / n1, l1 = e % n1;
                if ((d0[l0] ^ d1[l1]) != key) continue; // hash collision, not a key match
                hits++;
                memcpy(repaired, dam, n);
                memcpy(repaired + holes[0].off, holes[0].cands[l0], holes[0].len);
                memcpy(repaired + holes[1].off, holes[1].cands[l1], holes[1].len);
                memcpy(repaired + holes[2].off, holes[2].cands[i], holes[2].len);
                memcpy(repaired + holes[3].off, holes[3].cands[j], holes[3].len);
                checks++;
                if (crc32_full(repaired, n) == target) {
                    found = 1;
                    f0 = l0;
                    f1 = l1;
                    f2 = i;
                    f3 = j;
                    break;
                }
            }
        }
    }
    double t1 = now_ms();

    printf("holes:");
    for (int i = 0; i < 4; i++) printf(" [%zu,+%zu) x %zu candidates", holes[i].off, holes[i].len, holes[i].ncand);
    printf("\njoint space: %.3g combinations\n", (double)n0 * (double)n1 * (double)n2 * (double)n3);
    printf("left pairs: %zu (hash %zu buckets) | right probes: %zu\n", npairs, hsize, n2 * n3);
    printf("key hits: %zu | full CRC checks: %zu | %.3f ms\n", hits, checks, t1 - t0);

    int rc = 1;
    if (found) {
        printf("FOUND c0=%zu c1=%zu c2=%zu c3=%zu\n", f0, f1, f2, f3);
        FILE *f = fopen(out_path, "wb");
        if (!f) die("cannot write", out_path);
        if (fwrite(repaired, 1, n, f) != n) die("short write", out_path);
        fclose(f);
        printf("wrote %s (%zu bytes), crc32 0x%08x\n", out_path, n, target);
        rc = 0;
    } else {
        printf("NO SOLUTION: no candidate combination matches crc32 0x%08x\n", target);
    }
    for (int i = 0; i < 4; i++) {
        for (size_t k = 0; k < holes[i].ncand; k++) free(holes[i].cands[k]);
        free(holes[i].cands);
    }
    free(d0);
    free(d1);
    free(d2);
    free(d3);
    free(head);
    free(next);
    free(pair);
    free(repaired);
    free(dam);
    return rc;
}
