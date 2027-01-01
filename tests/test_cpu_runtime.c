/*
 * tests/test_cpu_runtime.c — Unit & Parity Tests for core/xeno_cpu_runtime.h
 *
 * SPDX-License-Identifier: MIT
 *
 * Zero <assert.h> (100% active under -DNDEBUG). Uses explicit CHECK() macros.
 */

#include "xeno_cpu_runtime.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_checks = 0;
static int g_failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
            ++g_failures;                                                        \
            return 1;                                                            \
        }                                                                        \
    } while (0)

static int test_parsers_and_topology(void) {
    char pbuf[256];
    XenoCpuTopology topo;

    /* cgroup v2 cpu.max */
    CHECK(xeno_cpu_parse_cgroup_v2_max("400000 100000\n") == 4);
    CHECK(xeno_cpu_parse_cgroup_v2_max("4600000 100000") == 46);
    CHECK(xeno_cpu_parse_cgroup_v2_max("50000 100000") == 1);
    CHECK(xeno_cpu_parse_cgroup_v2_max("max 100000\n") == 0);
    CHECK(xeno_cpu_parse_cgroup_v2_max("0 100000") == 0);
    CHECK(xeno_cpu_parse_cgroup_v2_max("-1 100000") == 0);
    CHECK(xeno_cpu_parse_cgroup_v2_max("bad 100000") == 0);
    CHECK(xeno_cpu_parse_cgroup_v2_max("400000") == 0);
    CHECK(xeno_cpu_parse_cgroup_v2_max(NULL) == 0);

    /* cgroup v1 quota/period */
    CHECK(xeno_cpu_parse_cgroup_v1_quota("350000\n", "100000\n") == 3);
    CHECK(xeno_cpu_parse_cgroup_v1_quota("25000", "100000") == 1);
    CHECK(xeno_cpu_parse_cgroup_v1_quota("-1\n", "100000\n") == 0);
    CHECK(xeno_cpu_parse_cgroup_v1_quota("200000", "0") == 0);
    CHECK(xeno_cpu_parse_cgroup_v1_quota("200x", "100000") == 0);

    /* /proc/self/cgroup paths */
    CHECK(xeno_cpu_parse_proc_cgroup_v2_path("12:memory:/kubepods\n0::/kubepods/burstable\n", pbuf, sizeof(pbuf)) == 1);
    CHECK(strcmp(pbuf, "/kubepods/burstable") == 0);
    CHECK(xeno_cpu_parse_proc_cgroup_v2_path("0::relative/path\n", pbuf, sizeof(pbuf)) == 1);
    CHECK(strcmp(pbuf, "/relative/path") == 0);
    CHECK(xeno_cpu_parse_proc_cgroup_v2_path("1:cpuacct:/foo\n", pbuf, sizeof(pbuf)) == 0);

    CHECK(xeno_cpu_parse_proc_cgroup_v1_cpu_path(
              "5:cpuacct:/a\n4:cpu,cpuacct:/docker/abc\n0::/\n", pbuf, sizeof(pbuf)) == 1);
    CHECK(strcmp(pbuf, "/docker/abc") == 0);
    CHECK(xeno_cpu_parse_proc_cgroup_v1_cpu_path("5:cpuacct:/only_acct\n", pbuf, sizeof(pbuf)) == 0);

    /* Cpus_allowed_list */
    CHECK(xeno_cpu_parse_cpulist("0-3,8,10-11\n") == 7);
    CHECK(xeno_cpu_parse_cpulist("0") == 1);
    CHECK(xeno_cpu_parse_cpulist("2-5, 7") == 5);
    CHECK(xeno_cpu_parse_cpulist("5-2") == 0);
    CHECK(xeno_cpu_parse_cpulist("0-3,") == 0);
    CHECK(xeno_cpu_parse_cpulist("") == 0);
    CHECK(xeno_cpu_parse_cpulist("abc") == 0);

    /* /proc/cpuinfo unique physical pairs */
    {
        const char *cpuinfo =
            "processor\t: 0\nphysical id\t: 0\ncore id\t\t: 0\n\n"
            "processor\t: 1\nphysical id\t: 0\ncore id\t\t: 0\n\n"
            "processor\t: 2\nphysical id\t: 0\ncore id\t\t: 1\n\n"
            "processor\t: 3\nphysical id\t: 1\ncore id\t\t: 0\n";
        CHECK(xeno_cpu_parse_cpuinfo_physical(cpuinfo, 4) == 3);
        CHECK(xeno_cpu_parse_cpuinfo_physical(cpuinfo, 2) == 0);
        CHECK(xeno_cpu_parse_cpuinfo_physical("processor: 0\n", 1) == 0);
    }

    /* /proc/meminfo MemAvailable */
    CHECK(xeno_cpu_parse_memavailable_bytes("MemTotal: 16384 kB\nMemAvailable:   123456 kB\n") ==
          123456ULL * 1024ULL);
    CHECK(xeno_cpu_parse_memavailable_bytes("MemTotal: 16384 kB\n") == 0u);

    /* Live host detection */
    CHECK(xeno_cpu_detect_topology(&topo) == 0);
    CHECK(topo.logical_cores >= 1);
    CHECK(topo.effective_cores >= 1);
    CHECK(topo.effective_cores <= topo.logical_cores || topo.logical_cores == XENO_CPU_MAX_WORKERS);
    CHECK(xeno_cpu_is_pow2_size(topo.page_size));
    CHECK(topo.limit_source[0] != '\0');
    return 0;
}

static int test_autotuner(void) {
    XenoCpuThreadSample samples[3] = {
        {1, 20.0, 0.0, 0.0},
        {4, 80.0, 5.0, 0.0},
        {32, 82.0, 450.0, 0.0},
    };
    int best_idx = -1;
    int draft_k = 0;
    XenoCpuTuneOpts opts;
    XenoCpuTuneResult res;

    CHECK(xeno_cpu_select_best_sample(samples, 3, 4.0, 120.0, &best_idx, &draft_k) == 0);
    CHECK(best_idx == 1);
    CHECK(draft_k >= 2 && draft_k <= 8);

    CHECK(xeno_cpu_select_best_sample(NULL, 3, 4.0, 120.0, &best_idx, &draft_k) == -1);
    CHECK(xeno_cpu_select_best_sample(samples, 0, 4.0, 120.0, &best_idx, &draft_k) == -1);

    memset(&opts, 0, sizeof(opts));
    opts.probe_bytes = 2u * 1024u * 1024u;
    opts.max_total_ms = 200.0;
    opts.barrier_iters = 16;
    CHECK(xeno_cpu_autotune(&opts, &res) == 0);
    CHECK(res.n_samples >= 1);
    CHECK(res.selected_threads >= 1);
    CHECK(res.selected_threads <= res.topology.effective_cores);
    CHECK(res.recommended_draft_k >= 2 && res.recommended_draft_k <= 8);
    CHECK(res.peak_bw_gbps >= 0.0);
    return 0;
}

static int test_inward_page_and_numa_arena(void) {
    uintptr_t st = 0u;
    size_t len = 0u;
    uint8_t *src0 = NULL;
    uint8_t *src1 = NULL;
    const size_t n0 = 20000u;
    const size_t n1 = 777u;
    const uint8_t sentinel = 0x5Au;
    const uint8_t *dst0 = &sentinel;
    const uint8_t *dst1 = &sentinel;
    XenoNumaMatrixTask tasks[2];
    XenoNumaArena arena;
    size_t i;

    /* Inward page rounding: partial head & tail pages excluded */
    CHECK(xeno_inward_page_range(0x1001u, 0x2FFEu, 4096u, &st, &len) == 0);
    CHECK(st == 0x2000u && len == 0x1000u);
    CHECK(xeno_inward_page_range(0x1000u, 8192u, 4096u, &st, &len) == 0);
    CHECK(st == 0x1000u && len == 8192u);
    CHECK(xeno_inward_page_range(0x1010u, 2048u, 4096u, &st, &len) == 0);
    CHECK(len == 0u);
    CHECK(xeno_inward_page_range(0x1000u, 4096u, 3000u, &st, &len) == -1);
    CHECK(xeno_inward_page_range(0x1000u, 0u, 4096u, &st, &len) == 0 && len == 0u);

    src0 = (uint8_t *)malloc(n0);
    src1 = (uint8_t *)malloc(n1);
    CHECK(src0 != NULL && src1 != NULL);
    for (i = 0u; i < n0; ++i) {
        src0[i] = (uint8_t)((i * 37u + 11u) & 0xFFu);
    }
    for (i = 0u; i < n1; ++i) {
        src1[i] = (uint8_t)((i * 53u + 7u) & 0xFFu);
    }

    tasks[0].src = src0;
    tasks[0].bytes = n0;
    tasks[0].dst_out = &dst0;
    tasks[1].src = src1;
    tasks[1].bytes = n1;
    tasks[1].dst_out = &dst1;

    /* Low-memory refusal leaves dst_out completely untouched */
    CHECK(xeno_numa_arena_materialize(&arena, tasks, 2u, 2, 1024u, 0u, 0) == XENO_NUMA_SKIPPED_LOW_MEM);
    CHECK(dst0 == &sentinel && dst1 == &sentinel);
    CHECK(arena.base == NULL);

    /* Materialize with evict_src_pages=0 preserves source buffers verbatim */
    CHECK(xeno_numa_arena_materialize(&arena, tasks, 2u, 2, 0u, 0u, 0) == XENO_NUMA_OK);
    CHECK(arena.base != NULL);
    CHECK(((uintptr_t)dst0 % XENO_CPU_SLICE_ALIGN) == 0u);
    CHECK(((uintptr_t)dst1 % XENO_CPU_SLICE_ALIGN) == 0u);
    CHECK(memcmp(dst0, src0, n0) == 0);
    CHECK(memcmp(dst1, src1, n1) == 0);
    xeno_numa_arena_free(&arena);
    CHECK(arena.base == NULL);

    /* Materialize with evict_src_pages=1: copy happens before MADV_DONTNEED.
     * (Use separate ref0 since MADV_DONTNEED zeroes anonymous malloc interior pages on Linux.) */
    {
        uint8_t *ref0 = (uint8_t *)malloc(n0);
        CHECK(ref0 != NULL);
        memcpy(ref0, src0, n0);
        CHECK(xeno_numa_arena_materialize(&arena, tasks, 2u, 2, 0u, 0u, 1) == XENO_NUMA_OK);
        CHECK(arena.base != NULL);
        CHECK(memcmp(dst0, ref0, n0) == 0);
        CHECK(memcmp(dst1, src1, n1) == 0);
        xeno_numa_arena_free(&arena);
        CHECK(arena.base == NULL);
        free(ref0);
    }
    free(src0);
    free(src1);
    return 0;
}

static int test_active_vocab_shortlist(void) {
    const int32_t V = 240000;
    const int32_t high_punct_id = 236768;
    const uint8_t **tok_bytes;
    uint8_t *tok_lens;
    const int32_t specials[2] = {200000, 239999};
    const uint8_t bang[1] = {'!'};
    const uint8_t pair[2] = {':', ' '};
    const uint8_t utf8_hi[2] = {0xC3u, 0xA9u};
    XenoVocabShortlist sl;
    size_t i;
    int found_high = 0;
    int found_spec = 0;
    int found_p1 = 0;
    int found_p2 = 0;
    const int32_t prompt1[4] = {150000, -5, 150000, 240000};
    const int32_t prompt2[1] = {160000};

    CHECK(xeno_vocab_is_ascii_shortlist_tok(bang, 1u) == 1);
    CHECK(xeno_vocab_is_ascii_shortlist_tok(pair, 2u) == 1);
    CHECK(xeno_vocab_is_ascii_shortlist_tok(utf8_hi, 2u) == 0);
    CHECK(xeno_vocab_is_ascii_shortlist_tok((const uint8_t *)"abc", 3u) == 0);

    tok_bytes = (const uint8_t **)calloc((size_t)V, sizeof(uint8_t *));
    tok_lens = (uint8_t *)calloc((size_t)V, 1u);
    CHECK(tok_bytes != NULL && tok_lens != NULL);

    tok_bytes[high_punct_id] = pair;
    tok_lens[high_punct_id] = 2u;
    tok_bytes[210000] = utf8_hi;
    tok_lens[210000] = 2u;

    CHECK(xeno_vocab_shortlist_build(&sl, V, 1024, tok_bytes, tok_lens, specials, 2u) == 0);
    CHECK(sl.ascii_extra_count == 1u);
    CHECK(sl.special_extra_count == 2u);
    CHECK(sl.base_len == 1027u);

    for (i = 0u; i < sl.base_len; ++i) {
        if (i > 0u) {
            CHECK(sl.base_ids[i] > sl.base_ids[i - 1u]);
        }
        if (sl.base_ids[i] == high_punct_id) found_high = 1;
        if (sl.base_ids[i] == 239999) found_spec = 1;
    }
    CHECK(found_high == 1 && found_spec == 1);

    /* Prompt 1 adds 150000 only (drops out-of-range and duplicate) */
    CHECK(xeno_vocab_shortlist_merge_prompt(&sl, prompt1, 4u) == 0);
    CHECK(sl.active_len == 1028u);
    for (i = 0u; i < sl.active_len; ++i) {
        if (i > 0u) CHECK(sl.active_ids[i] > sl.active_ids[i - 1u]);
        if (sl.active_ids[i] == 150000) found_p1 = 1;
    }
    CHECK(found_p1 == 1);

    /* Prompt 2 replaces prompt 1 (150000 must NOT leak) */
    found_p1 = 0;
    CHECK(xeno_vocab_shortlist_merge_prompt(&sl, prompt2, 1u) == 0);
    CHECK(sl.active_len == 1028u);
    for (i = 0u; i < sl.active_len; ++i) {
        if (sl.active_ids[i] == 150000) found_p1 = 1;
        if (sl.active_ids[i] == 160000) found_p2 = 1;
    }
    CHECK(found_p1 == 0 && found_p2 == 1);

    xeno_vocab_shortlist_free(&sl);
    free(tok_bytes);
    free(tok_lens);

    /* GEMV & argmax parity on small vocab */
    {
        const int32_t Vs = 64;
        const uint32_t D = 33u;
        float W[64 * 33];
        float x[33];
        float logits[64];
        int32_t spec_small[1] = {59};
        int32_t best_id = -1;
        float best_val = -1e30f;
        int32_t ref_id = -1;
        float ref_val = -1e30f;
        uint32_t r, c;

        for (r = 0u; r < (uint32_t)Vs; ++r) {
            for (c = 0u; c < D; ++c) {
                W[r * D + c] = sinf((float)(r * 13u + c * 7u) * 0.1f);
            }
        }
        for (c = 0u; c < D; ++c) {
            x[c] = cosf((float)(c * 5u + 1u) * 0.17f);
        }
        CHECK(xeno_vocab_shortlist_build(&sl, Vs, 8, NULL, NULL, spec_small, 1u) == 0);
        CHECK(xeno_vocab_shortlist_gemv_f32(&sl, W, D, x, logits) == 0);
        CHECK(xeno_vocab_shortlist_argmax_f32(&sl, W, D, x, &best_id, &best_val) == 0);

        for (i = 0u; i < sl.active_len; ++i) {
            int32_t id = sl.active_ids[i];
            double acc = 0.0;
            for (c = 0u; c < D; ++c) {
                acc += (double)W[(size_t)id * D + c] * (double)x[c];
            }
            CHECK(fabs((double)logits[i] - acc) < 1e-4);
            if ((float)acc > ref_val) {
                ref_val = (float)acc;
                ref_id = id;
            }
        }
        CHECK(best_id == ref_id);
        CHECK(fabsf(best_val - ref_val) < 1e-4f);
        xeno_vocab_shortlist_free(&sl);
    }
    return 0;
}

static int test_gemv_4row_batch_parity(void) {
    static const uint32_t Ms[] = {1u, 3u, 4u, 13u, 37u};
    static const uint32_t Ks[] = {1u, 7u, 8u, 15u, 33u, 64u};
    static const uint32_t Bs[] = {1u, 2u, 3u, 4u, 6u};
    size_t im, ik, ib;

    for (im = 0u; im < sizeof(Ms) / sizeof(Ms[0]); ++im) {
        uint32_t M = Ms[im];
        for (ik = 0u; ik < sizeof(Ks) / sizeof(Ks[0]); ++ik) {
            uint32_t K = Ks[ik];
            float *W = (float *)malloc((size_t)M * K * sizeof(float));
            uint32_t m, k;
            CHECK(W != NULL);
            for (m = 0u; m < M; ++m) {
                for (k = 0u; k < K; ++k) {
                    W[(size_t)m * K + k] = sinf((float)(m * 19u + k * 11u + 3u) * 0.07f);
                }
            }
            for (ib = 0u; ib < sizeof(Bs) / sizeof(Bs[0]); ++ib) {
                uint32_t B = Bs[ib];
                float *X = (float *)malloc((size_t)B * K * sizeof(float));
                float *Y = (float *)malloc((size_t)B * M * sizeof(float));
                uint32_t b;
                double max_err = 0.0;
                CHECK(X != NULL && Y != NULL);
                for (b = 0u; b < B; ++b) {
                    for (k = 0u; k < K; ++k) {
                        X[(size_t)b * K + k] = cosf((float)(b * 23u + k * 3u + 1u) * 0.13f);
                    }
                }
                CHECK(xeno_gemv_f32_4row_batch(W, M, K, X, B, Y) == 0);
                for (b = 0u; b < B; ++b) {
                    for (m = 0u; m < M; ++m) {
                        double ref = 0.0;
                        double err;
                        for (k = 0u; k < K; ++k) {
                            ref += (double)W[(size_t)m * K + k] * (double)X[(size_t)b * K + k];
                        }
                        err = fabs((double)Y[(size_t)b * M + m] - ref);
                        if (err > max_err) max_err = err;
                    }
                }
                CHECK(max_err < 1e-5);
                free(X);
                free(Y);
            }
            free(W);
        }
    }
    CHECK(xeno_gemv_f32_4row_batch(NULL, 4u, 8u, NULL, 1u, NULL) == -1);
    return 0;
}

int main(void) {
    if (test_parsers_and_topology() != 0) return 1;
    if (test_autotuner() != 0) return 1;
    if (test_inward_page_and_numa_arena() != 0) return 1;
    if (test_active_vocab_shortlist() != 0) return 1;
    if (test_gemv_4row_batch_parity() != 0) return 1;
    printf("[PASS] test_cpu_runtime: checks=%d failures=%d avx2=%d\n",
           g_checks, g_failures, XENO_CR_USE_AVX2);
    return g_failures ? 1 : 0;
}
