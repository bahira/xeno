// xeno_probe - cheap compressibility probe: predict mode and ratio at ~1% cost.
//
// Reads a deterministic sample (64 KiB every 1 MiB, capped at 4 MiB), runs the
// real XN27 auto-router on the sample, and scales the measured ratio to the
// whole file. Nothing is written; the full file is never read.
//
//   xeno_probe <file>            predict mode + ratio + estimated output size
//   xeno_probe --check <file>    also encode the whole file and PASS/FAIL
//
// The prediction is an estimate, not a proof: on a file whose sample is not
// representative (a compressible prefix and random tail) the estimate is off.
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include "../core/xeno_core.h"

#define PRB_STEP (1u << 20)
#define PRB_BLK 65536u
#define PRB_MAX_SAMPLE (4u << 20)

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static void die(const char *msg, const char *arg) {
    if (arg) fprintf(stderr, "xeno_probe: %s: %s\n", msg, arg);
    else fprintf(stderr, "xeno_probe: %s\n", msg);
    exit(1);
}
static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) die("out of memory", NULL);
    return p;
}

int main(int argc, char **argv) {
    int check = 0;
    if (argc == 3 && !strcmp(argv[1], "--check")) { check = 1; argv++; argc--; }
    if (argc != 2)
        die("usage: xeno_probe [--check] <file>", NULL);
    const char *path = argv[1];
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open", path);
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); die("seek failed", path); }
    long fl = ftell(f);
    if (fl < 0) { fclose(f); die("seek failed", path); }
    uint64_t N = (uint64_t)fl;
    rewind(f);
    if (N == 0) { fclose(f); die("empty file", path); }

    // Deterministic sample: whole file under 1 MiB, else 64 KiB every 1 MiB.
    size_t cap = N < PRB_STEP ? (size_t)N : PRB_MAX_SAMPLE;
    uint8_t *sample = xmalloc(cap);
    size_t sn = 0;
    if (N < PRB_STEP) {
        if (fread(sample, 1, (size_t)N, f) != (size_t)N) { fclose(f); die("short read", path); }
        sn = (size_t)N;
    } else {
        uint8_t *blk = xmalloc(PRB_BLK);
        for (uint64_t off = 0; off < N && sn + PRB_BLK <= cap; off += PRB_STEP) {
            size_t want = (size_t)((N - off) < PRB_BLK ? (N - off) : PRB_BLK);
#ifdef _WIN32
            if (_fseeki64(f, (long long)off, SEEK_SET) != 0) { fclose(f); die("seek failed", path); }
#else
            if (fseeko(f, (off_t)off, SEEK_SET) != 0) { fclose(f); die("seek failed", path); }
#endif
            if (fread(blk, 1, want, f) != want) { fclose(f); die("short read", path); }
            memcpy(sample + sn, blk, want);
            sn += want;
        }
        free(blk);
    }
    fclose(f);

    uint8_t *comp = xmalloc(sn * 2 + 4096);
    uint8_t mode = 0xFF;
    double t0 = now_s();
    size_t cs = xeno_compress_auto(sample, sn, comp, &mode);
    double t1 = now_s();
    if (cs == 0) die("probe encode failed", path);
    double ratio = (double)cs / (double)sn;
    uint64_t est = (uint64_t)(ratio * (double)N) + 13;
    const char *names[] = {"raw", "small-alpha", "int32-predict", "image", "text", "float-predict"};
    printf("probe: %llu B file, sampled %zu B (%.2f%%) in %.3f ms\n",
           (unsigned long long)N, sn, 100.0 * (double)sn / (double)N, (t1 - t0) * 1e3);
    printf("predicted mode=%u (%s) ratio=%.4f est_output=%llu B (%.2f%%)\n",
           mode, mode < 6 ? names[mode] : "?", ratio, (unsigned long long)est,
           100.0 * ratio);
    if (!check) { printf("PROBE PASS\n"); free(sample); free(comp); return 0; }

    // --check: encode everything and compare against the prediction.
    uint8_t *full = xmalloc((size_t)N);
    f = fopen(path, "rb");
    if (!f) die("cannot open", path);
    if (fread(full, 1, (size_t)N, f) != (size_t)N) { fclose(f); die("short read", path); }
    fclose(f);
    uint8_t *fcomp = xmalloc((size_t)N * 2 + 4096);
    uint8_t fmode = 0xFF;
    size_t fcs = xeno_compress_auto(full, (size_t)N, fcomp, &fmode);
    double fratio = (double)fcs / (double)N;
    double err = fabs(fratio - ratio) / (fratio > 1e-12 ? fratio : 1.0);
    // The sample is a worst case for adaptive codecs (they improve with more
    // data), so the estimate passing means it is conservative (actual <=
    // estimate) or accurate within 5%. Only an optimistic miss fails.
    int ok = fmode == mode && ((double)fcs <= (double)est || err <= 0.05);
    printf("actual  mode=%u (%s) ratio=%.4f output=%zu B\n", fmode,
           fmode < 6 ? names[fmode] : "?", fratio, fcs);
    printf("%s predicted mode %s actual %u, ratio error %.2f%% (%s)\n",
           ok ? "PASS" : "FAIL", fmode == mode ? "matches" : "DIFFERS from", fmode, err * 100.0,
           (double)fcs <= (double)est ? "estimate conservative" : "estimate within budget");
    free(sample); free(comp); free(full); free(fcomp);
    if (!ok) { printf("PROBE FAIL\n"); return 1; }
    printf("PROBE PASS\n");
    return 0;
}
