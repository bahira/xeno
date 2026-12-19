/* bench_t3.c - throughput of the XENO-T3 codec vs 5-trits-per-byte base-243 packing.
 * Built together with xeno_t3.c (compiled with -Dmain=t3_cli_main), so the timed
 * code is exactly the shipped codec. Median of 3 passes; absolute MB/s depend on
 * the runner, only the T3-vs-base-243 ratio is stable across machines. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

size_t xeno_t3_pack(const uint8_t *trits, size_t n, uint8_t *out);
int xeno_t3_unpack(const uint8_t *in, size_t in_len, uint8_t *trits, size_t n);
size_t xeno_t3_bound(size_t n);

static double now_s(void) { return (double)clock() / (double)CLOCKS_PER_SEC; }

static size_t b243_pack(const uint8_t *t, size_t n, uint8_t *out) {
    size_t o = 0;
    for (size_t i = 0; i + 5 <= n; i += 5)
        out[o++] = (uint8_t)(t[i] + 3u * (t[i + 1] + 3u * (t[i + 2] + 3u * (t[i + 3] + 3u * t[i + 4]))));
    return o;
}

static uint8_t dec_lut[243][5];
static void b243_init(void) {
    for (uint32_t v = 0; v < 243; v++) {
        uint32_t r = v;
        for (int k = 0; k < 5; k++) { dec_lut[v][k] = (uint8_t)(r % 3); r /= 3; }
    }
}

static size_t b243_unpack(const uint8_t *in, size_t in_len, uint8_t *out) {
    size_t o = 0;
    for (size_t i = 0; i < in_len; i++) { memcpy(out + o, dec_lut[in[i]], 5); o += 5; }
    return o;
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

int main(void) {
    size_t n = (size_t)64 << 20;
    uint8_t *t = malloc(n), *rt = malloc(n), *pk = malloc(xeno_t3_bound(n)), *tmp = malloc(n);
    uint32_t rng = 7;
    for (size_t i = 0; i < n; i++) {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        uint32_t u = rng % 1000;
        t[i] = (uint8_t)(u < 289 ? 0 : u < 711 ? 1 : 2);
    }
    b243_init();

    double tp[3], tu[3], bp[3], bu[3];
    size_t len = 0, blen = 0;
    int ok = 1;
    for (int pass = 0; pass < 3; pass++) {
        double a = now_s();
        len = xeno_t3_pack(t, n, pk);
        double b = now_s();
        ok &= xeno_t3_unpack(pk, len, rt, n) == 0 && !memcmp(t, rt, n);
        double c = now_s();
        blen = b243_pack(t, n, tmp);
        double d = now_s();
        ok &= b243_unpack(tmp, blen, rt) >= n - 4 && !memcmp(t, rt, n - 4);
        double e = now_s();
        tp[pass] = b - a; tu[pass] = c - b; bp[pass] = d - c; bu[pass] = e - d;
    }
    qsort(tp, 3, sizeof(double), cmp_double);
    qsort(tu, 3, sizeof(double), cmp_double);
    qsort(bp, 3, sizeof(double), cmp_double);
    qsort(bu, 3, sizeof(double), cmp_double);

    double mbs = n / 1e6;
    printf("n=%zu Mi trits | roundtrip=%s | median of 3\n", n >> 20, ok ? "OK" : "FAIL");
    printf("T3     pack: %7.1f MB/s (%.4f b/w)  unpack: %7.1f MB/s\n",
           mbs / tp[1], (double)len * 8 / n, mbs / tu[1]);
    printf("base243 pack: %7.1f MB/s (%.4f b/w)  unpack: %7.1f MB/s\n",
           mbs / bp[1], (double)blen * 8 / n, mbs / bu[1]);
    printf("base-243 is %5.1fx faster to pack, %5.1fx to unpack than T3 (stable across machines)\n",
           tp[1] / bp[1], tu[1] / bu[1]);
    return ok ? 0 : 1;
}
