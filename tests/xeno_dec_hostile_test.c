/* Hostile-input tests for xeno_decompress_auto (core/xeno_core.h).
 *
 * The declared XN27 sizes, image geometry, BWT size and tANS lane lengths all
 * come from the payload: each one is treated as untrusted here. The output
 * buffer is sized exactly as the header declares only for the sweep; crafted
 * headers are given a deliberately small output buffer so ASAN flags any
 * write that happens before a check. Build with ASAN+UBSAN in CI. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "xeno_core.h"

static int fails = 0;
#define CHECK(cond, name) do { \
    if (cond) printf("PASS %s\n", name); \
    else { printf("FAIL %s\n", name); fails++; } } while (0)

static size_t put_hdr(uint8_t *b, uint8_t mode, uint64_t on, int ext) {
    memcpy(b, "XN27", 4);
    b[4] = (uint8_t)(mode | (ext ? 0x80 : 0));
    if (ext) { memcpy(b + 5, &on, 8); return 13; }
    uint32_t o32 = (uint32_t)on; memcpy(b + 5, &o32, 4); return 9;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    uint8_t hdr[512], payload[256], small[64];

    /* Raw mode declares far more than the payload holds: must not over-read. */
    memset(payload, 0x5A, sizeof payload);
    size_t h = put_hdr(hdr, 0, 100000, 1);
    memcpy(hdr + h, payload, 16);
    CHECK(xeno_decompress_auto(hdr, h + 16, small) == 0, "raw mode: declared 100000 > 16-byte payload rejected");

    /* u64 max declared size: the workspace size must not wrap around. */
    h = put_hdr(hdr, 2, 0xFFFFFFFFFFFFFFFFULL, 1);
    CHECK(xeno_decompress_auto(hdr, h, small) == 0, "u64 max declared size rejected without overflow");

    /* Unknown mode: nothing is decoded, nothing is written. */
    h = put_hdr(hdr, 6, 16, 1);
    CHECK(xeno_decompress_auto(hdr, h, small) == 0, "unknown mode 6 rejected");

    /* Modes 2/5 need a multiple of 4 bytes: 6 is not. */
    h = put_hdr(hdr, 2, 6, 1);
    CHECK(xeno_decompress_auto(hdr, h, small) == 0, "mode 2: non-multiple-of-4 size rejected");

    /* Image mode: W*H*3 from the payload must fit the declared output. */
    h = put_hdr(hdr, 3, 300, 1);
    uint32_t wh[2] = {0xFFFFFFFFu, 0xFFFFFFFFu};
    memcpy(hdr + h, wh, 8);
    CHECK(xeno_decompress_auto(hdr, h + 8, small) == 0, "mode 3: overflowing W*H rejected");

    /* BWT mode: the payload's sn must not exceed the output size. */
    h = put_hdr(hdr, 4, 100, 1);
    size_t hp = h;
    hdr[hp++] = 0; /* ul */
    uint32_t sn = 0xFFFFFFFFu, pidx = 0;
    memcpy(hdr + hp, &sn, 4); hp += 4; memcpy(hdr + hp, &pidx, 4); hp += 4;
    memset(hdr + hp, 0, 8); hp += 8;
    CHECK(xeno_decompress_auto(hdr, hp, small) == 0, "mode 4: sn beyond output size rejected");

    /* BWT mode: pidx must index inside sn. */
    h = put_hdr(hdr, 4, 100, 1);
    hp = h; hdr[hp++] = 0;
    sn = 64; pidx = 1000;
    memcpy(hdr + hp, &sn, 4); hp += 4; memcpy(hdr + hp, &pidx, 4); hp += 4;
    memset(hdr + hp, 0, 8); hp += 8;
    CHECK(xeno_decompress_auto(hdr, hp, small) == 0, "mode 4: pidx outside sn rejected");

    /* tANS lanes declare more stream than the payload holds. */
    h = put_hdr(hdr, 2, 64, 1);
    memset(hdr + h, 0, sizeof(hdr) - h); /* all lane lengths 0 ... */
    for (int p = 0; p < 4; p++) { uint32_t sl = 1000; memcpy(hdr + h + 20 + 4 * p, &sl, 4); }
    uint8_t tail[8] = {0};
    memcpy(hdr + h + 36, tail, sizeof tail);
    CHECK(xeno_decompress_auto(hdr, h + 36 + sizeof tail, small) == 0, "mode 2: lane length past payload rejected");

    /* Roundtrip sanity, then a truncation + bit-flip sweep under ASAN. */
    enum { N = 16384 };
    size_t raw_n = N * sizeof(int32_t);
    int32_t *ramp = malloc(raw_n);
    for (int i = 0; i < N; i++) ramp[i] = i * 1000 - 7;
    uint8_t *comp = malloc(2 * raw_n + 4096);
    uint8_t mode = 0xFF;
    size_t clen = xeno_compress_auto((const uint8_t *)ramp, raw_n, comp, &mode);
    uint8_t *out = malloc(raw_n);
    size_t got = xeno_decompress_auto(comp, clen, out);
    CHECK(got == raw_n && memcmp(out, ramp, raw_n) == 0, "roundtrip bit-exact");

    int bad = 0;
    for (size_t l = 0; l <= clen; l++) bad += xeno_decompress_auto(comp, l, out) > raw_n;
    /* Flip payload bytes only: flipping the header would change the declared
     * size, and callers allocate the output from that size (xeno_guard first). */
    size_t hsz = (comp[4] & 0x80) ? 13 : 9;
    for (size_t i = hsz; i < clen; i++) {
        comp[i] ^= 0xA5;
        bad += xeno_decompress_auto(comp, clen, out) > raw_n;
        comp[i] ^= 0xA5;
    }
    printf("%s truncation (%zu) + payload flip (%zu) sweep, no ASAN report\n",
           bad ? "FAIL" : "PASS", clen + 1, clen - hsz);
    fails += bad != 0;

    free(ramp); free(comp); free(out);
    if (fails) { printf("HOSTILE DECODER FAIL\n"); return 1; }
    printf("ALL HOSTILE DECODER TESTS PASS\n");
    return 0;
}
