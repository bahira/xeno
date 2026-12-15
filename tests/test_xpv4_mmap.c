/*
 * tests/test_xpv4_mmap.c — Correctness & adversarial validation tests for core/xeno_xpv4_mmap.h
 *
 * Exercises:
 *   1. Exact Top-K, O2 Softmax, Dinkelbach, and Active-Mask parity (in-RAM vs mmap)
 *      on non-aligned D=35 and non-block-multiple N=4099
 *   2. Persisted INT8 tier (XENO_XPV4_MMAP_FLAG_I8) and dynamic xeno_xpv4_mmap_build_i8
 *   3. Adversarial header/file corruption guards (missing, truncated, bad CRC, OOB offsets)
 */
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

#include "xeno_xpv4_mmap.h"

static uint64_t g_rng = 0x123456789ABCDEF0ULL;
static float rng_f32(void) {
    uint64_t z = (g_rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= (z >> 31);
    return (float)((double)(z >> 11) * (1.0 / 9007199254740992.0) * 2.0 - 1.0);
}

static void make_temp_path(char *buf, size_t cap, const char *tag) {
    const char *dir = getenv("TMPDIR");
    if (!dir || !*dir) dir = getenv("TEMP");
    if (!dir || !*dir) dir = getenv("TMP");
#if defined(_WIN32)
    int pid = _getpid();
    if (!dir || !*dir) dir = ".";
    snprintf(buf, cap, "%s\\xeno_%s_%d.xpv4", dir, tag, pid);
#else
    long pid = (long)getpid();
    if (!dir || !*dir) dir = "/tmp";
    snprintf(buf, cap, "%s/xeno_%s_%ld.xpv4", dir, tag, pid);
#endif
}

static int hits_match(const XenoXPv4Hit *a, const XenoXPv4Hit *b, int n, float tol) {
    for (int i = 0; i < n; i++) {
        if (a[i].idx != b[i].idx) return 0;
        if (fabsf(a[i].score - b[i].score) > tol) return 0;
    }
    return 1;
}

static int test_mmap_parity(int persist_i8) {
    const uint32_t N = 4099u, D = 35u;
    float *keys = (float *)malloc((size_t)N * D * sizeof(float));
    if (!keys) return 1;

    float centers[16][35];
    for (int c = 0; c < 16; c++) {
        for (uint32_t j = 0; j < D; j++) centers[c][j] = rng_f32();
    }
    for (uint32_t t = 0; t < N; t++) {
        int c = (int)((t * 16u) / N);
        for (uint32_t j = 0; j < D; j++) {
            keys[(size_t)t * D + j] = centers[c][j] + 0.08f * rng_f32();
        }
    }

    float query[35], q_b[35];
    for (uint32_t j = 0; j < D; j++) {
        query[j] = centers[5][j] + 0.02f * rng_f32();
        q_b[j]   = 0.1f * rng_f32();
    }

    XenoXPv4Index ram;
    if (xeno_xpv4_build(&ram, keys, N, D) != 0) {
        free(keys);
        return 1;
    }
    free(keys);

    if (persist_i8 && xeno_xpv4_build_i8(&ram) != 0) {
        xeno_xpv4_free(&ram);
        return 1;
    }

    char path[512];
    make_temp_path(path, sizeof(path), persist_i8 ? "mmap_i8" : "mmap_plain");
    if (xeno_xpv4_mmap_save(&ram, path) != 0) {
        xeno_xpv4_free(&ram);
        remove(path);
        return 1;
    }

    XenoXPv4Mmap mm;
    if (xeno_xpv4_mmap_open(&mm, path) != 0) {
        xeno_xpv4_free(&ram);
        remove(path);
        return 1;
    }

    int fail = 0;
    if (mm.view.n != N || mm.view.d != D || mm.view.use_i8 != persist_i8 || mm.owns_i8 != 0) {
        fprintf(stderr, "FAIL: mmap metadata mismatch (persist_i8=%d)\n", persist_i8);
        fail = 1;
    }

    for (int g = 0; g <= 1; g++) {
        XenoXPv4Hit h_ram[16], h_mm[16], h_i8[16];
        XenoXPv4Stats st;
        int n1 = xeno_xpv4_topk(&ram, query, 16, g, 0.0f, h_ram, NULL);
        int n2 = xeno_xpv4_mmap_topk(&mm, query, 16, g, 0.0f, h_mm, &st);
        if (n1 != 16 || n2 != 16 || !hits_match(h_ram, h_mm, 16, 1e-6f)) {
            fprintf(stderr, "FAIL: mmap topk parity gamma=%d\n", g);
            fail = 1;
        }

        if (!persist_i8 && g == 0) {
            if (xeno_xpv4_mmap_build_i8(&mm) != 0 || mm.owns_i8 != 1 || !mm.view.use_i8) {
                fprintf(stderr, "FAIL: mmap dynamic build_i8\n");
                fail = 1;
            }
        }
        int n3 = xeno_xpv4_mmap_topk_i8(&mm, query, 16, g, 0.0f, h_i8, &st);
        if (n3 != 16 || !hits_match(h_ram, h_i8, 16, 1e-4f)) {
            fprintf(stderr, "FAIL: mmap topk_i8 parity gamma=%d\n", g);
            fail = 1;
        }
    }

    /* Softmax O2 */
    {
        float ev1[35], ev2[35];
        XenoXPv4SoftmaxResult sr1, sr2;
        int rc1 = xeno_xpv4_softmax_o2(&ram, query, NULL, D, 20.0, 28.0, 0, 0.0f, ev1, &sr1, NULL);
        int rc2 = xeno_xpv4_mmap_softmax_o2(&mm, query, NULL, D, 20.0, 28.0, 0, 0.0f, ev2, &sr2, NULL);
        if (rc1 != 0 || rc2 != 0 || sr1.best_idx != sr2.best_idx || fabs(sr1.ln_z - sr2.ln_z) > 1e-9) {
            fprintf(stderr, "FAIL: mmap softmax_o2 parity\n");
            fail = 1;
        }
        for (uint32_t j = 0; j < D; j++) {
            if (fabsf(ev1[j] - ev2[j]) > 1e-6f) { fail = 1; break; }
        }
    }

    /* Dinkelbach & Masked Top-K */
    {
        XenoXPv4DinkelbachResult dr1, dr2;
        int rc1 = xeno_xpv4_dinkelbach(&ram, query, q_b, 12.0, 16, &dr1, NULL);
        int rc2 = xeno_xpv4_mmap_dinkelbach(&mm, query, q_b, 12.0, 16, &dr2, NULL);
        if (rc1 != 0 || rc2 != 0 || dr1.best_idx != dr2.best_idx ||
            fabs(dr1.best_ratio - dr2.best_ratio) > 1e-9) {
            fprintf(stderr, "FAIL: mmap dinkelbach parity\n");
            fail = 1;
        }

        uint64_t mask = 0x555555555ULL;
        XenoXPv4Hit m1[8], m2[8];
        int mn1 = xeno_xpv4_masked_topk(&ram, query, &mask, 8, 1, 0.0f, m1, NULL);
        int mn2 = xeno_xpv4_mmap_masked_topk(&mm, query, &mask, 8, 1, 0.0f, m2, NULL);
        if (mn1 != 8 || mn2 != 8 || !hits_match(m1, m2, 8, 1e-6f)) {
            fprintf(stderr, "FAIL: mmap masked_topk parity\n");
            fail = 1;
        }
    }

    xeno_xpv4_mmap_close(&mm);
    xeno_xpv4_free(&ram);
    remove(path);
    return fail;
}

static int test_mmap_corruption_guards(void) {
    char path[512];
    make_temp_path(path, sizeof(path), "mmap_bad");
    XenoXPv4Mmap mm;

    if (xeno_xpv4_mmap_open(&mm, path) >= 0) return 1;

    /* Valid small index to mutate headers on disk */
    float keys[64 * 16];
    for (int i = 0; i < 64 * 16; i++) keys[i] = 0.01f * (float)(i % 17);
    XenoXPv4Index idx;
    if (xeno_xpv4_build(&idx, keys, 64, 16) != 0) return 1;
    if (xeno_xpv4_mmap_save(&idx, path) != 0) { xeno_xpv4_free(&idx); return 1; }
    xeno_xpv4_free(&idx);

    FILE *fp = fopen(path, "rb");
    if (!fp) return 1;
    XenoXPv4FileHeader orig;
    if (fread(&orig, 1, sizeof(orig), fp) != sizeof(orig)) { fclose(fp); remove(path); return 1; }
    fclose(fp);

    int fail = 0;

    /* 1. Unknown flag bit with recomputed CRC must be rejected */
    {
        XenoXPv4FileHeader bad = orig;
        bad.flags = 2u;
        bad.header_crc = xeno_xpv4_mmap_fnv1a(&bad, offsetof(XenoXPv4FileHeader, header_crc));
        fp = fopen(path, "r+b");
        if (!fp || fwrite(&bad, 1, sizeof(bad), fp) != sizeof(bad)) fail = 1;
        if (fp) fclose(fp);
        if (xeno_xpv4_mmap_open(&mm, path) >= 0) {
            fprintf(stderr, "FAIL: unknown flags accepted\n");
            xeno_xpv4_mmap_close(&mm);
            fail = 1;
        }
    }

    /* 2. Out-of-bounds off_keys with recomputed CRC must be rejected */
    {
        XenoXPv4FileHeader bad = orig;
        bad.off_keys = bad.file_size;
        bad.header_crc = xeno_xpv4_mmap_fnv1a(&bad, offsetof(XenoXPv4FileHeader, header_crc));
        fp = fopen(path, "r+b");
        if (!fp || fwrite(&bad, 1, sizeof(bad), fp) != sizeof(bad)) fail = 1;
        if (fp) fclose(fp);
        if (xeno_xpv4_mmap_open(&mm, path) >= 0) {
            fprintf(stderr, "FAIL: OOB off_keys accepted\n");
            xeno_xpv4_mmap_close(&mm);
            fail = 1;
        }
    }

    /* 3. Bad d_pad with recomputed CRC must be rejected */
    {
        XenoXPv4FileHeader bad = orig;
        bad.d_pad = 16u;
        bad.header_crc = xeno_xpv4_mmap_fnv1a(&bad, offsetof(XenoXPv4FileHeader, header_crc));
        fp = fopen(path, "r+b");
        if (!fp || fwrite(&bad, 1, sizeof(bad), fp) != sizeof(bad)) fail = 1;
        if (fp) fclose(fp);
        if (xeno_xpv4_mmap_open(&mm, path) >= 0) {
            fprintf(stderr, "FAIL: mismatched d_pad accepted\n");
            xeno_xpv4_mmap_close(&mm);
            fail = 1;
        }
    }

    /* 4. Truncated file (< header) must be rejected */
    {
        fp = fopen(path, "wb");
        if (fp) { fwrite(&orig, 1, 16, fp); fclose(fp); }
        if (xeno_xpv4_mmap_open(&mm, path) >= 0) {
            fprintf(stderr, "FAIL: truncated header accepted\n");
            xeno_xpv4_mmap_close(&mm);
            fail = 1;
        }
    }

    remove(path);
    return fail;
}

int main(void) {
    int fails = 0;
    fails += test_mmap_parity(0);
    fails += test_mmap_parity(1);
    fails += test_mmap_corruption_guards();
    printf("test_xpv4_mmap: %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
