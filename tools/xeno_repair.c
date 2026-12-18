// xeno_repair: exact reconstruction of zeroed regions in a file.
//
// Given a damaged file with exactly 4 zeroed holes (fixed offsets and lengths),
// a candidate list per hole, the CRC32 of the original file (and optionally its
// SHA-256), recovers the original content by GF(2) algebra plus a 2-way
// meet-in-the-middle.
//
// Why it is exact: at fixed hole lengths CRC32 is affine over GF(2), so
//   crc(repaired) = crc(damaged) XOR d0(c0) XOR d1(c1) XOR d2(c2) XOR d3(c3)
// where di(ci) is the per-hole delta (independent of the other holes). The
// 4-way search therefore splits into two 2-way joins: build every d0^d1 in a
// hash table, then probe need^d2^d3 - 2 * 65536 work instead of 256^4.
//
// CRC32 alone is ambiguous at this scale: 2^32 combinations against a 32-bit
// CRC have ~1 preimage per target in expectation, so ~63% of the time a second
// combination shares the original's CRC. Pass --sha256 to accept only a
// combination whose SHA-256 matches the surviving digest; a CRC match alone is
// a candidate, not a reconstruction.
//
// Inspired by alesha-pro/weird-silicon 04-lazarus-crc (MIT); this is an
// independent implementation over the standard CRC32 (reflected, poly
// 0xEDB88320, zlib-compatible).
//
// Usage:
//   xeno_repair damaged.bin out.bin
//     --hole off0 len0 --hole off1 len1 --hole off2 len2 --hole off3 len3
//     --cands c0.txt c1.txt c2.txt c3.txt --crc 0xTARGET [--sha256 HEX64]
//
// Each candidates file holds one candidate per line, each exactly the hole
// length in bytes (trailing CR/LF stripped; so 0x0A/0x0D cannot appear inside
// a candidate). Exit code 0 when a combination matching the CRC32 (and the
// SHA-256 when given) is found and written, 1 otherwise.
//
// Limits: without --sha256 a CRC match can be a false preimage (~1 expected
// at 256^4); compare the output's SHA-256 with the surviving digest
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

// SHA-256 (FIPS 180-4), self-contained so the tool stays stdlib-only.
static const uint32_t K256[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

static uint32_t rotr32(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

static void sha256_block(uint32_t h[8], const uint8_t *p) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++)
        w[i] = (uint32_t)p[4 * i] << 24 | (uint32_t)p[4 * i + 1] << 16 |
               (uint32_t)p[4 * i + 2] << 8 | (uint32_t)p[4 * i + 3];
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], k = h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t t1 = k + (rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25)) + ((e & f) ^ (~e & g)) + K256[i] + w[i];
        uint32_t t2 = (rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
        k = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += k;
}

static void sha256(const uint8_t *p, size_t n, uint8_t out[32]) {
    uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                     0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    size_t i = 0;
    for (; i + 64 <= n; i += 64) sha256_block(h, p + i);
    uint8_t tail[128];
    size_t rem = n - i;
    memcpy(tail, p + i, rem);
    tail[rem] = 0x80;
    size_t pad = (rem < 56) ? 64 : 128;
    memset(tail + rem + 1, 0, pad - rem - 1 - 8);
    uint64_t bits = (uint64_t)n << 3;
    for (int k = 0; k < 8; k++) tail[pad - 1 - k] = (uint8_t)(bits >> (8 * k));
    sha256_block(h, tail);
    if (pad == 128) sha256_block(h, tail + 64);
    for (int k = 0; k < 8; k++) {
        out[4 * k] = (uint8_t)(h[k] >> 24);
        out[4 * k + 1] = (uint8_t)(h[k] >> 16);
        out[4 * k + 2] = (uint8_t)(h[k] >> 8);
        out[4 * k + 3] = (uint8_t)h[k];
    }
}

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
    uint8_t want_sha[32];
    int have_sha = 0;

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
        } else if (!strcmp(argv[a], "--sha256") && a + 1 < argc) {
            const char *hex = argv[++a];
            if (strlen(hex) != 64) die("--sha256 needs 64 hex chars", NULL);
            for (int k = 0; k < 32; k++) {
                unsigned v;
                if (sscanf(hex + 2 * k, "%2x", &v) != 1) die("bad hex in --sha256", NULL);
                want_sha[k] = (uint8_t)v;
            }
            have_sha = 1;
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

    size_t hits = 0, checks = 0, crc_matches = 0, sha_checks = 0;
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
                    crc_matches++;
                    int ok = 1;
                    if (have_sha) {
                        uint8_t dig[32];
                        sha256(repaired, n, dig);
                        sha_checks++;
                        ok = memcmp(dig, want_sha, 32) == 0;
                    }
                    if (ok) {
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
    }
    double t1 = now_ms();

    printf("holes:");
    for (int i = 0; i < 4; i++) printf(" [%zu,+%zu) x %zu candidates", holes[i].off, holes[i].len, holes[i].ncand);
    printf("\njoint space: %.3g combinations\n", (double)n0 * (double)n1 * (double)n2 * (double)n3);
    printf("left pairs: %zu (hash %zu buckets) | right probes: %zu\n", npairs, hsize, n2 * n3);
    printf("key hits: %zu | full CRC checks: %zu | CRC matches: %zu", hits, checks, crc_matches);
    if (have_sha) printf(" | sha256 checks: %zu", sha_checks);
    printf(" | %.3f ms\n", t1 - t0);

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
        printf("NO SOLUTION: no candidate combination matches crc32 0x%08x%s\n", target,
               have_sha ? " with the given sha256" : "");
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
