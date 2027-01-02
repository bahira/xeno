/*
 * tests/fuzz_xeno.c — C99 libFuzzer + standalone ASan/UBSan fuzz harness
 *
 * Targets:
 *   1. core/xeno_xpv4_mmap.h:
 *        - xeno_xpv4_mmap_validate_header (raw & CRC-recomputed header fuzzing)
 *        - xeno_xpv4_mmap_open / conditional xeno_xpv4_mmap_topk / xeno_xpv4_mmap_close
 *          on both pure random noise and mutated genuine .xpv4 files
 *   2. core/xeno_cross.h:
 *        - xeno_compress_bf16_best + xeno_decompress_bf16_best roundtrip parity
 *          (memcmp == 0) on fuzzed BF16 payloads and tricky tail lengths
 *          N in {0, 1, 7, 8, 15, 16383, 16384, 16385, 32769}.
 *
 * Security / API contract notes (verified against headers):
 *   - xeno_xpv4_mmap_open validates header (magic, version, FNV-1a header_crc,
 *     flags, alignment, overflow/OOB offsets, regular file size) AND body
 *     XenoXPv4BlockMeta (start/len bounds + finiteness) before returning 0, so
 *     xeno_xpv4_mmap_topk is called directly without harness guards.
 *   - xeno_decompress_bf16_best_checked (core/xeno_cross.h) validates NULL
 *     pointers, offsets_count, per-block lengths, mode in {0..3}, freqs sum ==
 *     4096, range invariants, and exception offsets/indices. Raw arbitrary and
 *     mutated bytes are passed directly into it without harness guards.
 *
 * Build modes:
 *   -DFUZZ_LIBFUZZER : exports LLVMFuzzerTestOneInput (no main)
 *   -DFUZZ_STANDALONE: exports LLVMFuzzerTestOneInput + deterministic main()
 */

#if !defined(FUZZ_LIBFUZZER) && !defined(FUZZ_STANDALONE)
#define FUZZ_STANDALONE 1
#endif

#if !defined(_WIN32)
#if !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#if !defined(_ISOC11_SOURCE)
#define _ISOC11_SOURCE 1
#endif
#endif

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

#if !defined(_OPENMP) && (defined(__GNUC__) || defined(__clang__))
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunknown-pragmas"
#endif
#include "xeno_cross.h"
#include "xeno_xpv4_mmap.h"
#if !defined(_OPENMP) && (defined(__GNUC__) || defined(__clang__))
#pragma GCC diagnostic pop
#endif

/* ============================================================================
 * Deterministic RNG & Temp Path Helpers
 * ============================================================================ */

static uint64_t fuzz_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static float fuzz_rng_f32(uint64_t *state) {
    uint64_t z = fuzz_splitmix64(state);
    return (float)((double)(z >> 11) * (1.0 / 9007199254740992.0) * 2.0 - 1.0);
}

static void fuzz_make_temp_path(char *buf, size_t cap, const char *tag) {
    const char *dir = getenv("TMPDIR");
    if (!dir || !*dir) dir = getenv("TEMP");
    if (!dir || !*dir) dir = getenv("TMP");
#if defined(_WIN32)
    int pid = _getpid();
    if (!dir || !*dir) dir = ".";
    snprintf(buf, cap, "%s\\xeno_fuzz_%s_%d.xpv4", dir, tag, pid);
#else
    long pid = (long)getpid();
    if (!dir || !*dir) dir = "/tmp";
    snprintf(buf, cap, "%s/xeno_fuzz_%s_%ld.xpv4", dir, tag, pid);
#endif
}

static int fuzz_write_file(const char *path, const uint8_t *data, size_t size) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    size_t off = 0;
    while (off < size) {
        size_t chunk = size - off;
        if (chunk > (1u << 20)) chunk = (1u << 20);
        if (fwrite(data + off, 1, chunk, fp) != chunk) {
            fclose(fp);
            return -1;
        }
        off += chunk;
    }
    if (fclose(fp) != 0) return -1;
    return 0;
}

/* ============================================================================
 * Genuine Small .xpv4 Seed (Lazy Init)
 * ============================================================================ */

static uint8_t *g_seed_xpv4 = NULL;
static size_t   g_seed_xpv4_size = 0;
static int      g_seed_init_attempted = 0;

static void fuzz_cleanup_seed(void) {
    free(g_seed_xpv4);
    g_seed_xpv4 = NULL;
    g_seed_xpv4_size = 0;
}

static void fuzz_ensure_seed(void) {
    if (g_seed_init_attempted) return;
    g_seed_init_attempted = 1;
    atexit(fuzz_cleanup_seed);

    /* N = 275 (> 1 super-page of 256, 18 chunks), D = 24 (non-32-aligned) */
    const uint32_t N = 275u;
    const uint32_t D = 24u;
    float *keys = (float *)malloc((size_t)N * D * sizeof(float));
    if (!keys) return;

    uint64_t rng = 0x58454E4F5F534545ULL;
    for (uint32_t i = 0; i < N * D; i++) {
        keys[i] = fuzz_rng_f32(&rng);
    }

    XenoXPv4Index idx;
    if (xeno_xpv4_build(&idx, keys, N, D) != 0) {
        free(keys);
        return;
    }
    free(keys);

    char seed_path[512];
    fuzz_make_temp_path(seed_path, sizeof(seed_path), "seed");
    if (xeno_xpv4_mmap_save(&idx, seed_path) != 0) {
        xeno_xpv4_free(&idx);
        remove(seed_path);
        return;
    }
    xeno_xpv4_free(&idx);

    FILE *fp = fopen(seed_path, "rb");
    if (!fp) {
        remove(seed_path);
        return;
    }
    if (fseek(fp, 0, SEEK_END) == 0) {
        long fsz = ftell(fp);
        if (fsz > 0 && fseek(fp, 0, SEEK_SET) == 0) {
            uint8_t *buf = (uint8_t *)malloc((size_t)fsz);
            if (buf && fread(buf, 1, (size_t)fsz, fp) == (size_t)fsz) {
                g_seed_xpv4 = buf;
                g_seed_xpv4_size = (size_t)fsz;
            } else {
                free(buf);
            }
        }
    }
    fclose(fp);
    remove(seed_path);
}

/* ============================================================================
 * Target 1a: xeno_xpv4_mmap_validate_header
 * ============================================================================ */

static void fuzz_validate_header_target(const uint8_t *data, size_t size) {
    uint64_t sz_pages = 0, off_kq8 = 0, off_ks8 = 0, off_ksa8 = 0;

    /* 1. Raw bytes directly interpreted as XenoXPv4FileHeader */
    XenoXPv4FileHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    size_t cpy = (size < sizeof(hdr)) ? size : sizeof(hdr);
    if (cpy > 0) memcpy(&hdr, data, cpy);
    (void)xeno_xpv4_mmap_validate_header(&hdr, &sz_pages, &off_kq8, &off_ks8, &off_ksa8);

    /* 2. Recompute header_crc so field/bounds/overflow checks are exercised */
    hdr.header_crc = xeno_xpv4_mmap_fnv1a(&hdr, offsetof(XenoXPv4FileHeader, header_crc));
    (void)xeno_xpv4_mmap_validate_header(&hdr, &sz_pages, &off_kq8, &off_ks8, &off_ksa8);

    /* 3. Seeded header mutation with recomputed CRC */
    if (g_seed_xpv4 && g_seed_xpv4_size >= sizeof(hdr) && size > 0) {
        memcpy(&hdr, g_seed_xpv4, sizeof(hdr));
        uint8_t *hb = (uint8_t *)&hdr;
        size_t lim = offsetof(XenoXPv4FileHeader, header_crc);
        for (size_t i = 0; i < size && i < 16; i++) {
            size_t pos = data[i] % lim;
            hb[pos] ^= data[(i + 1u) % size];
        }
        hdr.header_crc = xeno_xpv4_mmap_fnv1a(&hdr, lim);
        (void)xeno_xpv4_mmap_validate_header(&hdr, &sz_pages, &off_kq8, &off_ks8, &off_ksa8);
    }
}

/* ============================================================================
 * Target 1b: xeno_xpv4_mmap_open + direct topk + close (no harness body guard)
 * ============================================================================ */

static void fuzz_mmap_file_bytes(const uint8_t *data, size_t size, const char *path) {
    if (fuzz_write_file(path, data, size) != 0) return;

    XenoXPv4Mmap mm;
    int rc = xeno_xpv4_mmap_open(&mm, path);
    if (rc == 0) {
        float query[XENO_XPV4_MAX_D];
        for (uint32_t j = 0; j < mm.view.d; j++) {
            uint8_t b = (size > 0) ? data[j % size] : (uint8_t)j;
            query[j] = ((float)b - 127.5f) * 0.01f;
        }
        int k = (size > 0) ? (1 + (int)(data[0] & 15u)) : 4;
        XenoXPv4Hit hits[16];
        XenoXPv4Stats stats;
        (void)xeno_xpv4_mmap_topk(&mm, query, k, 0, 0.0f, hits, &stats);
        (void)xeno_xpv4_mmap_topk(&mm, query, k, 1, 0.0f, hits, &stats);
        xeno_xpv4_mmap_close(&mm);
    }
    remove(path);
}

/* ============================================================================
 * Target 2: xeno_compress_bf16_best + xeno_decompress_bf16_best_checked Roundtrip
 *           + Direct Raw Untrusted Stream Decoding
 * ============================================================================ */

static void fuzz_bf16_untrusted_bytes(const uint8_t *data, size_t size) {
    uint16_t dec[XENO_V7_BLK];
    size_t offs[2] = { 0u, (size > 8u) ? (size / 2u) : 0u };
    (void)xeno_decompress_bf16_best_checked(data, size, offs, 1u, XENO_V7_BLK, dec);
    if (size > 0) {
        size_t forged_off = ((size_t)data[0] << 8) | (size > 1 ? (size_t)data[1] : 0u);
        size_t bad_offs[1] = { forged_off };
        (void)xeno_decompress_bf16_best_checked(data, size, bad_offs, 1u, 17u, dec);
        /* Also test mode tags 0..4 directly with fuzzed payload */
        if (size >= 16u) {
            uint8_t *mut = (uint8_t *)malloc(size);
            if (mut) {
                memcpy(mut, data, size);
                uint32_t tot = (uint32_t)size;
                memcpy(mut + 4, &tot, 4);
                size_t zero_off[1] = { 0u };
                for (uint8_t mode = 0; mode <= 4; mode++) {
                    mut[0] = mode;
                    (void)xeno_decompress_bf16_best_checked(mut, size, zero_off, 1u, XENO_V7_BLK, dec);
                }
                free(mut);
            }
        }
    }
    /* Negative NULL/short-offsets checks */
    if (xeno_decompress_bf16_best_checked(NULL, 0u, NULL, 0u, 16u, dec) >= 0) abort();
    if (xeno_decompress_bf16_best_checked(data, size, offs, 0u, 16u, dec) >= 0) abort();
    if (xeno_decompress_bf16_best_checked(NULL, 0u, NULL, 0u, 0u, NULL) != 0) abort();
}

static void fuzz_bf16_roundtrip_check(const uint16_t *w, size_t n_weights) {
    size_t nblk = (n_weights + XENO_V7_BLK - 1u) / XENO_V7_BLK;
    size_t blk_cap = 8u + sizeof(XenoV7Hdr) + XENO_V7_BLK / 2u + XENO_V7_BLK * 4u;
    size_t estr_cap = 8u + sizeof(XenoV7E4Hdr) + XENO_V7_BLK * 6u;
    if (estr_cap > blk_cap) blk_cap = estr_cap;

    uint16_t dummy_w = 0;
    const uint16_t *w_ptr = (n_weights > 0) ? w : &dummy_w;

    size_t out_bytes = (nblk > 0) ? (nblk * blk_cap) : 64u;
    size_t off_count = (nblk > 0) ? nblk : 1u;
    size_t dec_bytes = (n_weights > 0) ? (n_weights * sizeof(uint16_t)) : sizeof(uint16_t);

    uint8_t  *comp = (uint8_t *)malloc(out_bytes);
    size_t   *offs = (size_t *)malloc(off_count * sizeof(size_t));
    uint16_t *dec  = (uint16_t *)malloc(dec_bytes);
    if (!comp || !offs || !dec) {
        free(comp);
        free(offs);
        free(dec);
        return;
    }
    memset(offs, 0, off_count * sizeof(size_t));
    memset(dec, 0xAA, dec_bytes);

    size_t written = xeno_compress_bf16_best(w_ptr, n_weights, comp, offs);
    if (written > out_bytes) {
        fprintf(stderr, "FATAL: xeno_compress_bf16_best overflowed capacity (%zu > %zu)\n",
                written, out_bytes);
        abort();
    }

    int drc = xeno_decompress_bf16_best_checked(comp, written, offs, off_count, n_weights, dec);
    if (drc != 0) {
        fprintf(stderr, "FATAL: xeno_decompress_bf16_best_checked failed rc=%d (n=%zu)\n",
                drc, n_weights);
        abort();
    }

    if (n_weights > 0 && memcmp(w_ptr, dec, n_weights * sizeof(uint16_t)) != 0) {
        for (size_t i = 0; i < n_weights; i++) {
            if (w_ptr[i] != dec[i]) {
                fprintf(stderr, "FATAL: BF16 roundtrip mismatch at n=%zu idx=%zu: 0x%04X != 0x%04X\n",
                        n_weights, i, (unsigned)w_ptr[i], (unsigned)dec[i]);
                break;
            }
        }
        abort();
    }

    /* Mutate compressed mode byte to 4 (invalid) and assert checked decoder rejects it. */
    if (n_weights > 0 && written >= 8u) {
        comp[0] = 4u;
        if (xeno_decompress_bf16_best_checked(comp, written, offs, off_count, n_weights, dec) >= 0) {
            fprintf(stderr, "FATAL: xeno_decompress_bf16_best_checked accepted invalid mode=4\n");
            abort();
        }
    }

    free(comp);
    free(offs);
    free(dec);
}

/* ============================================================================
 * libFuzzer Entry Point
 * ============================================================================ */

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (!data && size > 0) return 0;
    fuzz_ensure_seed();

    char path[512];
    fuzz_make_temp_path(path, sizeof(path), "inp");

    /* 1. Validate header directly on raw + CRC-fixed + seeded-mutated headers */
    fuzz_validate_header_target(data, size);

    /* 2. Open/topk/close on raw bytes as .xpv4 (no harness body guard) */
    fuzz_mmap_file_bytes(data, size, path);

    /* 3. Seeded .xpv4 mutation driven by fuzzer bytes */
    if (g_seed_xpv4 && g_seed_xpv4_size > 0 && size >= 4) {
        uint8_t *mut = (uint8_t *)malloc(g_seed_xpv4_size);
        if (mut) {
            memcpy(mut, g_seed_xpv4, g_seed_xpv4_size);
            size_t n_mut = 1u + (data[0] & 7u);
            for (size_t i = 0; i < n_mut && (i * 3u + 2u) < size; i++) {
                size_t hi = data[i * 3u];
                size_t lo = data[i * 3u + 1u];
                size_t pos = ((hi << 8) | lo) % g_seed_xpv4_size;
                mut[pos] ^= data[i * 3u + 2u] | 1u;
            }
            fuzz_mmap_file_bytes(mut, g_seed_xpv4_size, path);
            free(mut);
        }
    }

    /* 4. Direct raw untrusted bytes into xeno_decompress_bf16_best_checked */
    fuzz_bf16_untrusted_bytes(data, size);

    /* 5. BF16 best compress + checked decompress roundtrip on fuzz payload (<= 32768 u16) */
    {
        size_t n_w = size / 2u;
        if (n_w > 32768u) n_w = 32768u;
        if (n_w > 0) {
            uint16_t *w = (uint16_t *)malloc(n_w * sizeof(uint16_t));
            if (w) {
                memcpy(w, data, n_w * sizeof(uint16_t));
                fuzz_bf16_roundtrip_check(w, n_w);
                free(w);
            }
        } else {
            fuzz_bf16_roundtrip_check(NULL, 0u);
        }
    }

    return 0;
}

/* ============================================================================
 * Standalone Deterministic Fuzz / Mutation Runner
 * ============================================================================ */

#if defined(FUZZ_STANDALONE)

static void standalone_test_bf16_tail_lengths(void) {
    static const size_t lengths[] = {
        0u, 1u, 7u, 8u, 15u, 16383u, 16384u, 16385u, 32769u
    };
    static const uint16_t specials[8] = {
        0x0000u, 0x8000u, 0x3F80u, 0xBF80u, 0x7F80u, 0xFF80u, 0x7FC0u, 0x0001u
    };
    uint64_t rng = 0xDEADBEEFCAFEBABEULL;

    for (size_t li = 0; li < sizeof(lengths) / sizeof(lengths[0]); li++) {
        size_t N = lengths[li];
        if (N == 0u) {
            fuzz_bf16_roundtrip_check(NULL, 0u);
            continue;
        }
        uint16_t *w = (uint16_t *)malloc(N * sizeof(uint16_t));
        if (!w) abort();

        for (int prof = 0; prof < 5; prof++) {
            for (size_t i = 0; i < N; i++) {
                uint64_t r = fuzz_splitmix64(&rng);
                if (prof == 0) {
                    /* All zeros (highly compressible, mode 1/3) */
                    w[i] = 0x0000u;
                } else if (prof == 1) {
                    /* Clustered exponents + rare exceptions (v7 / v7e4) */
                    uint16_t e = ((r & 31u) == 0u) ? (uint16_t)(r >> 56) : (uint16_t)(0x7Cu + (r & 3u));
                    w[i] = (uint16_t)(((r & 1u) << 15) | ((e & 0xFFu) << 7) | ((r >> 8) & 0x7Fu));
                } else if (prof == 2) {
                    /* Pure uniform random 16-bit (incompressible, mode 2 raw) */
                    w[i] = (uint16_t)(r & 0xFFFFu);
                } else if (prof == 3) {
                    /* BF16 specials: +-0, +-1, +-inf, NaN, subnormal */
                    w[i] = specials[r & 7u];
                } else {
                    /* Mixed blocks: first block low-entropy, tail random */
                    w[i] = (i < XENO_V7_BLK) ? (uint16_t)(0x3F00u | (r & 0x00FFu))
                                             : (uint16_t)(r & 0xFFFFu);
                }
            }
            fuzz_bf16_roundtrip_check(w, N);
        }
        free(w);
    }
}

static void standalone_test_raw_and_mutated_buffers(void) {
    static const size_t edge_sizes[] = {
        0u, 1u, 7u, 8u, 15u, 64u, sizeof(XenoXPv4FileHeader), 4096u,
        16383u, 16384u, 16385u, 32769u, 65536u
    };
    uint64_t rng = 0x0123456789ABCDEFULL;

    /* 1. Edge sizes of pure random noise (0 .. 65536) */
    uint8_t *buf = (uint8_t *)malloc(65536u);
    if (!buf) abort();

    for (size_t ei = 0; ei < sizeof(edge_sizes) / sizeof(edge_sizes[0]); ei++) {
        size_t sz = edge_sizes[ei];
        for (size_t i = 0; i < sz; i++) {
            buf[i] = (uint8_t)(fuzz_splitmix64(&rng) & 0xFFu);
        }
        LLVMFuzzerTestOneInput(buf, sz);
    }

    /* 2. Random noise sizes across [0..65536] */
    for (int iter = 0; iter < 250; iter++) {
        size_t sz = (size_t)(fuzz_splitmix64(&rng) % 65537ULL);
        for (size_t i = 0; i < sz; i += 8u) {
            uint64_t r = fuzz_splitmix64(&rng);
            size_t rem = sz - i;
            memcpy(buf + i, &r, rem < 8u ? rem : 8u);
        }
        LLVMFuzzerTestOneInput(buf, sz);
    }

    /* 3. Seeded .xpv4 mutations across header, slabs, keys, and truncations */
    fuzz_ensure_seed();
    if (g_seed_xpv4 && g_seed_xpv4_size > 0) {
        uint8_t *mut = (uint8_t *)malloc(g_seed_xpv4_size);
        if (!mut) abort();
        char path[512];
        fuzz_make_temp_path(path, sizeof(path), "mut");

        for (int iter = 0; iter < 500; iter++) {
            memcpy(mut, g_seed_xpv4, g_seed_xpv4_size);
            uint32_t kind = (uint32_t)(fuzz_splitmix64(&rng) & 3u);
            size_t msz = g_seed_xpv4_size;

            if (kind == 0u) {
                /* Mutate header bytes directly */
                size_t pos = (size_t)(fuzz_splitmix64(&rng) % sizeof(XenoXPv4FileHeader));
                mut[pos] ^= (uint8_t)((fuzz_splitmix64(&rng) & 0xFEu) | 1u);
            } else if (kind == 1u) {
                /* Mutate header field + recompute CRC to probe validate_header bounds */
                XenoXPv4FileHeader *hdr = (XenoXPv4FileHeader *)mut;
                size_t lim = offsetof(XenoXPv4FileHeader, header_crc);
                size_t pos = (size_t)(fuzz_splitmix64(&rng) % lim);
                mut[pos] ^= (uint8_t)((fuzz_splitmix64(&rng) & 0xFEu) | 1u);
                hdr->header_crc = xeno_xpv4_mmap_fnv1a(hdr, lim);
            } else if (kind == 2u) {
                /* Mutate body offsets (page_slab, chunk_slab, knorm2, keys) */
                size_t body_off = sizeof(XenoXPv4FileHeader);
                size_t span = (g_seed_xpv4_size > body_off) ? (g_seed_xpv4_size - body_off) : 1u;
                int n_flips = 1 + (int)(fuzz_splitmix64(&rng) & 7u);
                for (int f = 0; f < n_flips; f++) {
                    size_t pos = body_off + (size_t)(fuzz_splitmix64(&rng) % span);
                    mut[pos] ^= (uint8_t)((fuzz_splitmix64(&rng) & 0xFEu) | 1u);
                }
            } else {
                /* Truncate .xpv4 file */
                msz = (size_t)(fuzz_splitmix64(&rng) % g_seed_xpv4_size);
            }
            fuzz_mmap_file_bytes(mut, msz, path);
        }
        free(mut);
    }

    free(buf);
}

int main(void) {
    printf("fuzz_xeno (standalone): running BF16 tail-length roundtrips...\n");
    standalone_test_bf16_tail_lengths();

    printf("fuzz_xeno (standalone): running raw + mutated .xpv4 & header fuzzing...\n");
    standalone_test_raw_and_mutated_buffers();

    printf("fuzz_xeno (standalone): ALL CHECKS PASSED\n");
    return 0;
}

#endif /* FUZZ_STANDALONE */
