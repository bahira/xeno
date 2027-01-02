/*
 * core/xeno_cpu_runtime.h — Clean-Room CPU Runtime Primitives for Sparse-MoE & Hybrid Inference
 *
 * SPDX-License-Identifier: MIT
 *
 * Self-contained, header-only, zero-dependency C99 runtime utilities providing:
 *   1. Container/affinity/cgroup-aware CPU topology detection & bounded startup auto-tuner.
 *   2. Inward-page-aligned MADV_DONTNEED eviction & single-VMA 4 KiB NUMA first-touch arena.
 *   3. Zero-RAM coalesced active-vocab shortlist (DRAFTER-ONLY; exact target head stays
 *      core/xeno_vocab_horizon.h) & weight-reuse 4-row blocked FP32 GEMV/mini-GEMM.
 *
 * Design invariants:
 *   - 100% clean-room MIT implementation.
 *   - Zero AVX-512 intrinsics or flags (AVX2/FMA guarded + portable scalar fallback).
 *   - Zero getenv()/setenv()/putenv() calls (all tunables passed via structs / DI).
 *   - Zero VLAs, zero external libraries, zero <sys/sysctl.h> or <sched.h>.
 *   - Strict C99, -Wall -Wextra -Werror, -ffp-contract=off, MSVC /W4 /WX clean.
 */

#ifndef XENO_CPU_RUNTIME_H
#define XENO_CPU_RUNTIME_H

#if defined(__linux__) && !defined(_DEFAULT_SOURCE)
#define _DEFAULT_SOURCE 1
#endif
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include <ctype.h>
#include <errno.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <malloc.h>
#include <windows.h>
#else
#include <unistd.h>
#if defined(__linux__) || defined(__APPLE__) || defined(__unix__)
#include <sys/mman.h>
#endif
#endif

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(__AVX2__) && !defined(XENO_FORCE_SCALAR)
#include <immintrin.h>
#define XENO_CR_USE_AVX2 1
#else
#define XENO_CR_USE_AVX2 0
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Constants & Platform Helpers
 * ========================================================================== */

#define XENO_CPU_MAX_WORKERS     256
#define XENO_CPU_MAX_SAMPLES     16
#define XENO_CPU_ARENA_ALIGN     4096u
#define XENO_CPU_SLICE_ALIGN     64u
#define XENO_CPU_SIMD_GUARD      64u

enum {
    XENO_NUMA_OK              = 0,
    XENO_NUMA_SKIPPED_LOW_MEM = 1,
    XENO_NUMA_ERR_ARG         = -1,
    XENO_NUMA_ERR_ALLOC       = -2
};

static inline double xeno_cpu_monotonic_ms(void) {
#if defined(_WIN32)
    static LARGE_INTEGER freq;
    LARGE_INTEGER now;
    if (freq.QuadPart == 0) {
        QueryPerformanceFrequency(&freq);
    }
    QueryPerformanceCounter(&now);
    if (freq.QuadPart <= 0) {
        return 0.0;
    }
    return ((double)now.QuadPart * 1000.0) / (double)freq.QuadPart;
#elif defined(CLOCK_MONOTONIC)
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0.0;
    }
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
#else
    return ((double)clock() * 1000.0) / (double)CLOCKS_PER_SEC;
#endif
}

static inline size_t xeno_cpu_get_page_size(void) {
#if defined(_WIN32)
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return (si.dwPageSize > 0) ? (size_t)si.dwPageSize : 4096u;
#elif defined(_SC_PAGESIZE)
    long ps = sysconf(_SC_PAGESIZE);
    return (ps > 0) ? (size_t)ps : 4096u;
#else
    return 4096u;
#endif
}

static inline int xeno_cpu_is_pow2_size(size_t x) {
    return (x > 0u) && ((x & (x - 1u)) == 0u);
}

static inline int xeno_cpu_checked_add(size_t a, size_t b, size_t *out) {
    if (b > SIZE_MAX - a) {
        return -1;
    }
    *out = a + b;
    return 0;
}

static inline int xeno_cpu_checked_mul(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > SIZE_MAX / a) {
        return -1;
    }
    *out = a * b;
    return 0;
}

static inline int xeno_cpu_align_up_checked(size_t val, size_t align, size_t *out) {
    size_t mask;
    size_t tmp;
    if (!xeno_cpu_is_pow2_size(align)) {
        return -1;
    }
    mask = align - 1u;
    if (xeno_cpu_checked_add(val, mask, &tmp) != 0) {
        return -1;
    }
    *out = tmp & ~mask;
    return 0;
}

static inline void *xeno_cpu_aligned_alloc(size_t size, size_t align) {
    size_t padded = 0u;
    if (size == 0u) {
        size = align;
    }
    if (align < sizeof(void *)) {
        align = sizeof(void *);
    }
    if (xeno_cpu_align_up_checked(size, align, &padded) != 0) {
        return NULL;
    }
#if defined(_WIN32)
    return _aligned_malloc(padded, align);
#elif defined(_POSIX_VERSION) && (_POSIX_VERSION >= 200112L)
    {
        void *ptr = NULL;
        if (posix_memalign(&ptr, align, padded) != 0) {
            return NULL;
        }
        return ptr;
    }
#else
    return malloc(padded);
#endif
}

static inline void xeno_cpu_aligned_free(void *ptr) {
    if (!ptr) {
        return;
    }
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

static inline const char *xeno_cpu_skip_ws(const char *s) {
    while (s && (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n')) {
        ++s;
    }
    return s;
}

static inline int xeno_cpu_parse_strict_i64(const char *s, int64_t *out) {
    char *endp = NULL;
    long long v;
    const char *p;
    if (!s || !out) {
        return 0;
    }
    p = xeno_cpu_skip_ws(s);
    if (*p == '\0') {
        return 0;
    }
    if (!((*p >= '0' && *p <= '9') || *p == '-' || *p == '+')) {
        return 0;
    }
    errno = 0;
    v = strtoll(p, &endp, 10);
    if (errno != 0 || !endp || endp == p) {
        return 0;
    }
    endp = (char *)xeno_cpu_skip_ws(endp);
    if (*endp != '\0') {
        return 0;
    }
    *out = (int64_t)v;
    return 1;
}

/* ============================================================================
 * 1. Pure Topology & cgroup Parsers + Live Detection + Bounded Auto-Tuner
 * ========================================================================== */

/*
 * Parse cgroup v2 `cpu.max` content ("<quota> <period>", e.g. "400000 100000" or "max 100000").
 * Returns effective core limit >= 1, or 0 if unlimited / invalid.
 */
static inline int xeno_cpu_parse_cgroup_v2_max(const char *content) {
    char qbuf[64];
    char pbuf[64];
    size_t qi = 0u;
    size_t pi = 0u;
    const char *p;
    int64_t quota = 0;
    int64_t period = 0;
    double cores;

    if (!content) {
        return 0;
    }
    p = xeno_cpu_skip_ws(content);
    while (*p != '\0' && !isspace((unsigned char)*p)) {
        if (qi + 1u >= sizeof(qbuf)) {
            return 0;
        }
        qbuf[qi++] = *p++;
    }
    qbuf[qi] = '\0';
    p = xeno_cpu_skip_ws(p);
    while (*p != '\0' && !isspace((unsigned char)*p)) {
        if (pi + 1u >= sizeof(pbuf)) {
            return 0;
        }
        pbuf[pi++] = *p++;
    }
    pbuf[pi] = '\0';
    if (qi == 0u || pi == 0u) {
        return 0;
    }
    if (strcmp(qbuf, "max") == 0) {
        return 0;
    }
    if (!xeno_cpu_parse_strict_i64(qbuf, &quota) ||
        !xeno_cpu_parse_strict_i64(pbuf, &period)) {
        return 0;
    }
    if (quota <= 0 || period <= 0) {
        return 0;
    }
    cores = (double)quota / (double)period;
    if (cores < 1.0) {
        return 1;
    }
    if (cores > (double)XENO_CPU_MAX_WORKERS) {
        return XENO_CPU_MAX_WORKERS;
    }
    return (int)floor(cores + 1e-9);
}

/*
 * Parse cgroup v1 `cpu.cfs_quota_us` and `cpu.cfs_period_us`.
 * Returns effective core limit >= 1, or 0 if unlimited (`-1`) / invalid.
 */
static inline int xeno_cpu_parse_cgroup_v1_quota(const char *quota_str, const char *period_str) {
    int64_t quota = 0;
    int64_t period = 0;
    double cores;

    if (!xeno_cpu_parse_strict_i64(quota_str, &quota) ||
        !xeno_cpu_parse_strict_i64(period_str, &period)) {
        return 0;
    }
    if (quota <= 0 || period <= 0) {
        return 0;
    }
    cores = (double)quota / (double)period;
    if (cores < 1.0) {
        return 1;
    }
    if (cores > (double)XENO_CPU_MAX_WORKERS) {
        return XENO_CPU_MAX_WORKERS;
    }
    return (int)floor(cores + 1e-9);
}

static inline int xeno_cpu_copy_norm_cg_path(const char *src, size_t len, char *out, size_t out_cap) {
    size_t pos = 0u;
    size_t need_slash = 0u;
    while (len > 0u && (src[len - 1u] == '\r' || src[len - 1u] == '\n' ||
                        src[len - 1u] == ' ' || src[len - 1u] == '\t')) {
        --len;
    }
    while (len > 0u && (*src == ' ' || *src == '\t')) {
        ++src;
        --len;
    }
    if (len == 0u || !out || out_cap < 2u) {
        return 0;
    }
    if (src[0] != '/') {
        need_slash = 1u;
    }
    if (need_slash + len + 1u > out_cap) {
        return 0;
    }
    if (need_slash) {
        out[pos++] = '/';
    }
    memcpy(out + pos, src, len);
    out[pos + len] = '\0';
    return 1;
}

/*
 * Extract cgroup v2 path from `/proc/self/cgroup` line starting with `0::`.
 * Returns 1 if found and copied to `out`, 0 otherwise.
 */
static inline int xeno_cpu_parse_proc_cgroup_v2_path(const char *content, char *out, size_t out_cap) {
    const char *p = content;
    if (!content || !out || out_cap < 2u) {
        return 0;
    }
    while (*p != '\0') {
        const char *eol = strchr(p, '\n');
        size_t line_len = eol ? (size_t)(eol - p) : strlen(p);
        const char *s = p;
        while (line_len > 0u && (*s == ' ' || *s == '\t')) {
            ++s;
            --line_len;
        }
        if (line_len >= 3u && s[0] == '0' && s[1] == ':' && s[2] == ':') {
            return xeno_cpu_copy_norm_cg_path(s + 3, line_len - 3u, out, out_cap);
        }
        if (!eol) {
            break;
        }
        p = eol + 1;
    }
    return 0;
}

/*
 * Extract cgroup v1 `cpu` controller path from `/proc/self/cgroup`.
 * Returns 1 if found and copied to `out`, 0 otherwise.
 */
static inline int xeno_cpu_parse_proc_cgroup_v1_cpu_path(const char *content, char *out, size_t out_cap) {
    const char *p = content;
    if (!content || !out || out_cap < 2u) {
        return 0;
    }
    while (*p != '\0') {
        const char *eol = strchr(p, '\n');
        size_t line_len = eol ? (size_t)(eol - p) : strlen(p);
        const char *s = p;
        const char *c1;
        const char *c2;
        const char *ctrls;
        size_t ctrls_len;
        int has_cpu = 0;

        c1 = (const char *)memchr(s, ':', line_len);
        if (c1) {
            size_t rem = line_len - (size_t)(c1 - s) - 1u;
            c2 = (const char *)memchr(c1 + 1, ':', rem);
            if (c2) {
                size_t pos = 0u;
                ctrls = c1 + 1;
                ctrls_len = (size_t)(c2 - ctrls);
                while (pos < ctrls_len) {
                    const char *comma = (const char *)memchr(ctrls + pos, ',', ctrls_len - pos);
                    size_t tok_len = comma ? (size_t)(comma - (ctrls + pos)) : (ctrls_len - pos);
                    if (tok_len == 3u && memcmp(ctrls + pos, "cpu", 3u) == 0) {
                        has_cpu = 1;
                        break;
                    }
                    if (!comma) {
                        break;
                    }
                    pos += tok_len + 1u;
                }
                if (has_cpu) {
                    size_t path_len = line_len - (size_t)(c2 - s) - 1u;
                    return xeno_cpu_copy_norm_cg_path(c2 + 1, path_len, out, out_cap);
                }
            }
        }
        if (!eol) {
            break;
        }
        p = eol + 1;
    }
    return 0;
}

/*
 * Parse Linux `Cpus_allowed_list` (e.g., "0-3,8,10-11" -> 7).
 * Rejects empty/malformed/reversed ranges and overflow; returns 0 on error.
 */
static inline int xeno_cpu_parse_cpulist(const char *cpulist) {
    uint64_t seen[1024];
    const char *p;
    int total = 0;
    if (!cpulist) {
        return 0;
    }
    memset(seen, 0, sizeof(seen));
    p = xeno_cpu_skip_ws(cpulist);
    if (*p == '\0') {
        return 0;
    }
    for (;;) {
        char *endp = NULL;
        long lo;
        long hi;
        long c;
        if (!(*p >= '0' && *p <= '9')) {
            return 0;
        }
        errno = 0;
        lo = strtol(p, &endp, 10);
        if (errno != 0 || !endp || endp == p || lo < 0 || lo > 65535) {
            return 0;
        }
        p = endp;
        hi = lo;
        if (*p == '-') {
            ++p;
            if (!(*p >= '0' && *p <= '9')) {
                return 0;
            }
            errno = 0;
            hi = strtol(p, &endp, 10);
            if (errno != 0 || !endp || endp == p || hi < lo || hi > 65535) {
                return 0;
            }
            p = endp;
        }
        for (c = lo; c <= hi; ++c) {
            uint64_t mask = (uint64_t)1u << (unsigned)(c & 63L);
            size_t word = (size_t)(c >> 6);
            if ((seen[word] & mask) == 0u) {
                seen[word] |= mask;
                ++total;
            }
        }
        p = xeno_cpu_skip_ws(p);
        if (*p == ',') {
            p = xeno_cpu_skip_ws(p + 1);
            if (*p == '\0') {
                return 0;
            }
            continue;
        }
        if (*p == '\0') {
            break;
        }
        return 0;
    }
    return total;
}

static inline int xeno_cpu_match_kv_int(const char *line, size_t line_len, const char *key, int *out) {
    size_t klen = strlen(key);
    const char *colon;
    const char *val;
    char vbuf[32];
    size_t vi = 0u;
    int64_t tmp = 0;
    if (line_len <= klen || memcmp(line, key, klen) != 0) {
        return 0;
    }
    colon = (const char *)memchr(line + klen, ':', line_len - klen);
    if (!colon) {
        return 0;
    }
    val = colon + 1;
    while (val < line + line_len && (*val == ' ' || *val == '\t')) {
        ++val;
    }
    while (val < line + line_len && !isspace((unsigned char)*val)) {
        if (vi + 1u >= sizeof(vbuf)) {
            return 0;
        }
        vbuf[vi++] = *val++;
    }
    vbuf[vi] = '\0';
    if (!xeno_cpu_parse_strict_i64(vbuf, &tmp) || tmp < 0 || tmp > INT_MAX) {
        return 0;
    }
    *out = (int)tmp;
    return 1;
}

typedef struct {
    int phys_ids[XENO_CPU_MAX_WORKERS];
    int core_ids[XENO_CPU_MAX_WORKERS];
    int n_unique;
    int cur_phys;
    int cur_core;
    int in_block;
    int overflowed;
} XenoCpuPhysTracker;

static inline void xeno_cpu_phys_init(XenoCpuPhysTracker *tr) {
    tr->n_unique = 0;
    tr->cur_phys = -1;
    tr->cur_core = -1;
    tr->in_block = 0;
    tr->overflowed = 0;
}

static inline void xeno_cpu_phys_flush(XenoCpuPhysTracker *tr) {
    if (tr->in_block && tr->cur_phys >= 0 && tr->cur_core >= 0) {
        int found = 0;
        int i;
        for (i = 0; i < tr->n_unique; ++i) {
            if (tr->phys_ids[i] == tr->cur_phys && tr->core_ids[i] == tr->cur_core) {
                found = 1;
                break;
            }
        }
        if (!found) {
            if (tr->n_unique < XENO_CPU_MAX_WORKERS) {
                tr->phys_ids[tr->n_unique] = tr->cur_phys;
                tr->core_ids[tr->n_unique] = tr->cur_core;
                ++tr->n_unique;
            } else {
                tr->overflowed = 1;
            }
        }
    }
    tr->cur_phys = -1;
    tr->cur_core = -1;
    tr->in_block = 0;
}

static inline void xeno_cpu_phys_feed_line(XenoCpuPhysTracker *tr, const char *p, size_t line_len) {
    size_t trim_len = line_len;
    while (trim_len > 0u && (p[trim_len - 1u] == '\r' || p[trim_len - 1u] == ' ' || p[trim_len - 1u] == '\t')) {
        --trim_len;
    }
    if (trim_len == 0u) {
        xeno_cpu_phys_flush(tr);
    } else {
        int val = 0;
        if (trim_len >= 9u && memcmp(p, "processor", 9u) == 0 && memchr(p, ':', trim_len) != NULL) {
            tr->in_block = 1;
        } else if (xeno_cpu_match_kv_int(p, trim_len, "physical id", &val)) {
            tr->cur_phys = val;
            tr->in_block = 1;
        } else if (xeno_cpu_match_kv_int(p, trim_len, "core id", &val)) {
            tr->cur_core = val;
            tr->in_block = 1;
        }
    }
}

static inline int xeno_cpu_phys_finish(XenoCpuPhysTracker *tr, int logical_hint) {
    xeno_cpu_phys_flush(tr);
    if (tr->overflowed || tr->n_unique <= 0) {
        return 0;
    }
    if (logical_hint > 0 && tr->n_unique > logical_hint) {
        return 0;
    }
    return tr->n_unique;
}

/*
 * Parse unique (physical id, core id) pairs from `/proc/cpuinfo`.
 * Uses a fixed stack array (zero VLAs). Returns 0 if incomplete or invalid.
 */
static inline int xeno_cpu_parse_cpuinfo_physical(const char *content, int logical_hint) {
    XenoCpuPhysTracker tr;
    const char *p = content;
    if (!content) {
        return 0;
    }
    xeno_cpu_phys_init(&tr);
    while (1) {
        const char *eol = strchr(p, '\n');
        size_t line_len = eol ? (size_t)(eol - p) : strlen(p);
        xeno_cpu_phys_feed_line(&tr, p, line_len);
        if (!eol) {
            break;
        }
        p = eol + 1;
    }
    return xeno_cpu_phys_finish(&tr, logical_hint);
}

/* Parse `MemAvailable: <N> kB` from Linux `/proc/meminfo` -> bytes, or 0 if absent or wrong unit. */
static inline uint64_t xeno_cpu_parse_memavailable_bytes(const char *meminfo_content) {
    const char *p = meminfo_content;
    if (!meminfo_content) {
        return 0u;
    }
    while (*p != '\0') {
        const char *eol = strchr(p, '\n');
        size_t line_len = eol ? (size_t)(eol - p) : strlen(p);
        if (line_len >= 13u && memcmp(p, "MemAvailable:", 13u) == 0) {
            const char *line_end = p + line_len;
            const char *val = p + 13;
            char *endp = NULL;
            unsigned long long kb;
            while (val < line_end && (*val == ' ' || *val == '\t')) {
                ++val;
            }
            if (val >= line_end || *val < '0' || *val > '9') {
                return 0u;
            }
            errno = 0;
            kb = strtoull(val, &endp, 10);
            if (errno != 0 || !endp || endp == val || endp > line_end) {
                return 0u;
            }
            while (endp < line_end && (*endp == ' ' || *endp == '\t')) {
                ++endp;
            }
            if ((size_t)(line_end - endp) < 2u || endp[0] != 'k' || endp[1] != 'B') {
                return 0u;
            }
            endp += 2;
            while (endp < line_end && (*endp == ' ' || *endp == '\t' || *endp == '\r')) {
                ++endp;
            }
            if (endp != line_end) {
                return 0u;
            }
            if (kb > (unsigned long long)(UINT64_MAX / 1024u)) {
                return 0u;
            }
            return (uint64_t)kb * 1024ULL;
        }
        if (!eol) {
            break;
        }
        p = eol + 1;
    }
    return 0u;
}

typedef struct {
    int      logical_cores;
    int      physical_cores;
    int      affinity_cores;
    int      cgroup_quota_cores;
    int      effective_cores;
    size_t   page_size;
    uint64_t mem_available_bytes;
    char     limit_source[32];
} XenoCpuTopology;

#if defined(__linux__)
static inline size_t xeno_cpu_read_file_text(const char *path, char *buf, size_t cap) {
    FILE *fp;
    size_t n;
    int err;
    if (!path || !buf || cap < 2u) {
        return 0u;
    }
    fp = fopen(path, "rb");
    if (!fp) {
        return 0u;
    }
    n = fread(buf, 1u, cap - 1u, fp);
    err = ferror(fp);
    fclose(fp);
    if (err != 0) {
        buf[0] = '\0';
        return 0u;
    }
    buf[n] = '\0';
    return n;
}

static inline int xeno_cpu_read_linux_cpuinfo_physical(const char *path, int logical_hint) {
    FILE *fp;
    char line[4096];
    XenoCpuPhysTracker tr;
    if (!path) {
        return 0;
    }
    fp = fopen(path, "rb");
    if (!fp) {
        return 0;
    }
    xeno_cpu_phys_init(&tr);
    while (fgets(line, (int)sizeof(line), fp) != NULL) {
        size_t len = strlen(line);
        if (len > 0u && line[len - 1u] == '\n') {
            xeno_cpu_phys_feed_line(&tr, line, len - 1u);
        } else {
            xeno_cpu_phys_feed_line(&tr, line, len);
            if (!feof(fp)) {
                int ch;
                while ((ch = fgetc(fp)) != EOF && ch != '\n') {
                }
            }
        }
    }
    if (ferror(fp)) {
        fclose(fp);
        return 0;
    }
    fclose(fp);
    return xeno_cpu_phys_finish(&tr, logical_hint);
}

static inline int xeno_cpu_read_linux_affinity(void) {
    char buf[8192];
    const char *p;
    if (xeno_cpu_read_file_text("/proc/self/status", buf, sizeof(buf)) == 0u) {
        return 0;
    }
    p = buf;
    while (*p != '\0') {
        const char *eol = strchr(p, '\n');
        size_t len = eol ? (size_t)(eol - p) : strlen(p);
        if (len > 18u && memcmp(p, "Cpus_allowed_list:", 18u) == 0) {
            char list_buf[1024];
            size_t llen = len - 18u;
            if (llen >= sizeof(list_buf)) {
                return 0;
            }
            memcpy(list_buf, p + 18, llen);
            list_buf[llen] = '\0';
            return xeno_cpu_parse_cpulist(list_buf);
        }
        if (!eol) {
            break;
        }
        p = eol + 1;
    }
    return 0;
}

static inline int xeno_cpu_read_cgroup_v2_hierarchy_quota(const char *cgroup_root, const char *rel_path) {
    char cur[512];
    char full_path[1024];
    char fbuf[128];
    int best = 0;
    size_t len;
    if (!cgroup_root || !rel_path) {
        return 0;
    }
    len = strlen(rel_path);
    if (len >= sizeof(cur)) {
        return 0;
    }
    memcpy(cur, rel_path, len + 1u);
    while (len > 1u && cur[len - 1u] == '/') {
        cur[--len] = '\0';
    }
    for (;;) {
        const char *sub = (len == 0u || (len == 1u && cur[0] == '/')) ? "" : cur;
        int n = snprintf(full_path, sizeof(full_path), "%s%s/cpu.max", cgroup_root, sub);
        if (n > 0 && (size_t)n < sizeof(full_path) &&
            xeno_cpu_read_file_text(full_path, fbuf, sizeof(fbuf)) > 0u) {
            int q = xeno_cpu_parse_cgroup_v2_max(fbuf);
            if (q > 0 && (best == 0 || q < best)) {
                best = q;
            }
        }
        if (sub[0] == '\0') {
            break;
        }
        {
            char *slash = strrchr(cur, '/');
            if (!slash || slash == cur) {
                cur[0] = '\0';
                len = 0u;
            } else {
                *slash = '\0';
                len = (size_t)(slash - cur);
            }
        }
    }
    return best;
}

static inline int xeno_cpu_read_linux_cgroup_quota(void) {
    char cg_buf[4096];
    char rel_path[512];
    char fbuf[128];
    char fbuf2[128];
    int best = 0;

    if (xeno_cpu_read_file_text("/proc/self/cgroup", cg_buf, sizeof(cg_buf)) == 0u) {
        return 0;
    }
    if (xeno_cpu_parse_proc_cgroup_v2_path(cg_buf, rel_path, sizeof(rel_path))) {
        int q = xeno_cpu_read_cgroup_v2_hierarchy_quota("/sys/fs/cgroup", rel_path);
        if (q > 0 && (best == 0 || q < best)) {
            best = q;
        }
    }
    if (xeno_cpu_parse_proc_cgroup_v1_cpu_path(cg_buf, rel_path, sizeof(rel_path))) {
        char p_q[1024];
        char p_p[1024];
        int nq = snprintf(p_q, sizeof(p_q), "/sys/fs/cgroup/cpu%s/cpu.cfs_quota_us", rel_path);
        int np = snprintf(p_p, sizeof(p_p), "/sys/fs/cgroup/cpu%s/cpu.cfs_period_us", rel_path);
        if (nq > 0 && np > 0 && (size_t)nq < sizeof(p_q) && (size_t)np < sizeof(p_p) &&
            xeno_cpu_read_file_text(p_q, fbuf, sizeof(fbuf)) > 0u &&
            xeno_cpu_read_file_text(p_p, fbuf2, sizeof(fbuf2)) > 0u) {
            int q = xeno_cpu_parse_cgroup_v1_quota(fbuf, fbuf2);
            if (q > 0 && (best == 0 || q < best)) {
                best = q;
            }
        }
    }
    return best;
}
#endif

static inline void xeno_cpu_set_source(XenoCpuTopology *out, const char *src) {
    size_t n = strlen(src);
    if (n >= sizeof(out->limit_source)) {
        n = sizeof(out->limit_source) - 1u;
    }
    memcpy(out->limit_source, src, n);
    out->limit_source[n] = '\0';
}

/* Detect live host/container CPU topology safely without sysctl/sched.h. */
static inline int xeno_cpu_detect_topology(XenoCpuTopology *out) {
    int eff;
    if (!out) {
        return -1;
    }
    memset(out, 0, sizeof(*out));
    out->page_size = xeno_cpu_get_page_size();
    out->logical_cores = 1;
#if defined(_WIN32)
    {
        SYSTEM_INFO si;
        MEMORYSTATUSEX ms;
        GetSystemInfo(&si);
        if (si.dwNumberOfProcessors > 0) {
            out->logical_cores = (int)si.dwNumberOfProcessors;
        }
        ms.dwLength = sizeof(ms);
        if (GlobalMemoryStatusEx(&ms)) {
            out->mem_available_bytes = (uint64_t)ms.ullAvailPhys;
        }
    }
#elif defined(_SC_NPROCESSORS_ONLN)
    {
        long n = sysconf(_SC_NPROCESSORS_ONLN);
        if (n > 0) {
            out->logical_cores = (n > (long)XENO_CPU_MAX_WORKERS) ? XENO_CPU_MAX_WORKERS : (int)n;
        }
    }
#endif

#if defined(__linux__)
    {
        char mem_buf[8192];
        out->affinity_cores = xeno_cpu_read_linux_affinity();
        out->cgroup_quota_cores = xeno_cpu_read_linux_cgroup_quota();
        out->physical_cores = xeno_cpu_read_linux_cpuinfo_physical("/proc/cpuinfo", out->logical_cores);
        if (xeno_cpu_read_file_text("/proc/meminfo", mem_buf, sizeof(mem_buf)) > 0u) {
            out->mem_available_bytes = xeno_cpu_parse_memavailable_bytes(mem_buf);
        }
    }
#endif

    eff = out->logical_cores;
    xeno_cpu_set_source(out, "logical");
    if (out->physical_cores > 0 && out->physical_cores < eff) {
        eff = out->physical_cores;
        xeno_cpu_set_source(out, "physical");
    }
    if (out->affinity_cores > 0 && out->affinity_cores < eff) {
        eff = out->affinity_cores;
        xeno_cpu_set_source(out, "affinity");
    }
    if (out->cgroup_quota_cores > 0 && out->cgroup_quota_cores < eff) {
        eff = out->cgroup_quota_cores;
        xeno_cpu_set_source(out, "cgroup");
    }
    if (eff < 1) {
        eff = 1;
    }
    if (eff > XENO_CPU_MAX_WORKERS) {
        eff = XENO_CPU_MAX_WORKERS;
    }
    out->effective_cores = eff;
    return 0;
}

typedef struct {
    int    threads;
    double bw_gbps;
    double barrier_us;
    double score_ms;
} XenoCpuThreadSample;

typedef struct {
    size_t probe_bytes;         /* 0 => default 16 MiB */
    double max_total_ms;        /* 0 => default 150.0 ms */
    double model_footprint_gb;  /* 0 => default 4.0 GB modeled active bytes/step */
    double barriers_per_step;   /* 0 => default 120.0 barriers/step */
    int    barrier_iters;       /* 0 => default 64 */
    int    max_threads_cap;     /* 0 => XENO_CPU_MAX_WORKERS */
} XenoCpuTuneOpts;

typedef struct {
    XenoCpuTopology     topology;
    XenoCpuThreadSample samples[XENO_CPU_MAX_SAMPLES];
    int                 n_samples;
    int                 peak_bw_threads;
    double              peak_bw_gbps;
    int                 selected_threads;
    int                 recommended_draft_k;
    double              elapsed_ms;
} XenoCpuTuneResult;

/*
 * Pure deterministic thread & speculative draft-k selector.
 * Lower modeled step latency `score_ms = (footprint_gb / bw_gbps)*1000 + barriers*(barrier_us/1000)` wins.
 */
static inline int xeno_cpu_select_best_sample(
    const XenoCpuThreadSample *samples,
    int n_samples,
    double model_footprint_gb,
    double barriers_per_step,
    int *out_best_idx,
    int *out_draft_k)
{
    int i;
    int best_idx = 0;
    double best_score = DBL_MAX;
    double best_bw = 0.0;
    int draft_k;

    if (!samples || n_samples <= 0 || !out_best_idx || !out_draft_k) {
        return -1;
    }
    if (model_footprint_gb <= 0.0) {
        model_footprint_gb = 4.0;
    }
    if (barriers_per_step < 0.0) {
        barriers_per_step = 0.0;
    }
    for (i = 0; i < n_samples; ++i) {
        double bw = (samples[i].bw_gbps > 1e-6) ? samples[i].bw_gbps : 1e-6;
        double bar_us = (samples[i].barrier_us >= 0.0) ? samples[i].barrier_us : 0.0;
        double score = (model_footprint_gb / bw) * 1000.0 + barriers_per_step * (bar_us / 1000.0);
        if (i == 0 || score < best_score) {
            best_score = score;
            best_idx = i;
            best_bw = bw;
        }
    }
    /* Roofline draft-k heuristic clamped to [2, 8]: higher BW tolerates smaller draft, lower BW rewards more reuse. */
    if (best_bw >= 200.0) {
        draft_k = 3;
    } else if (best_bw >= 100.0) {
        draft_k = 4;
    } else if (best_bw >= 50.0) {
        draft_k = 5;
    } else if (best_bw >= 25.0) {
        draft_k = 6;
    } else {
        draft_k = 7;
    }
    if (samples[best_idx].barrier_us > 40.0 && draft_k < 8) {
        draft_k += 1;
    }
    *out_best_idx = best_idx;
    *out_draft_k = draft_k;
    return 0;
}

static inline double xeno_cpu_probe_stream_bw(const uint64_t *buf, size_t n_u64, int n_threads) {
    double t0 = xeno_cpu_monotonic_ms();
    uint64_t sink = 0u;
    size_t i;
    double dt_s;
    (void)n_threads;

#if defined(_OPENMP)
    #pragma omp parallel for num_threads(n_threads) reduction(+:sink) schedule(static)
    for (i = 0u; i < n_u64; ++i) {
        sink += buf[i];
    }
#else
    for (i = 0u; i < n_u64; ++i) {
        sink += buf[i];
    }
#endif
    {
        volatile uint64_t keep = sink;
        (void)keep;
    }
    dt_s = (xeno_cpu_monotonic_ms() - t0) * 1e-3;
    if (dt_s <= 1e-9) {
        return 0.0;
    }
    return ((double)(n_u64 * sizeof(uint64_t)) / 1e9) / dt_s;
}

static inline double xeno_cpu_probe_barrier_us(int n_threads, int iters) {
#if defined(_OPENMP)
    double t0;
    double dt_ms;
    volatile int dummy = 0;
    if (n_threads <= 1 || iters <= 0) {
        return 0.0;
    }
    t0 = xeno_cpu_monotonic_ms();
    #pragma omp parallel num_threads(n_threads)
    {
        int k;
        for (k = 0; k < iters; ++k) {
            #pragma omp barrier
            if (omp_get_thread_num() == 0) {
                dummy = k;
            }
        }
    }
    (void)dummy;
    dt_ms = xeno_cpu_monotonic_ms() - t0;
    return (dt_ms * 1000.0) / (double)iters;
#else
    (void)n_threads;
    (void)iters;
    return 0.0;
#endif
}

/* Bounded startup memory-bandwidth & barrier micro-probe (zero heap leaks, strict time budget). */
static inline int xeno_cpu_autotune(const XenoCpuTuneOpts *opts, XenoCpuTuneResult *out) {
    static const int k_cands[] = {1, 2, 4, 8, 12, 16, 24, 32, 48, 64};
    size_t probe_bytes = 16u * 1024u * 1024u;
    double max_total_ms = 150.0;
    double footprint_gb = 4.0;
    double barriers_per_step = 120.0;
    int barrier_iters = 64;
    int max_cap = XENO_CPU_MAX_WORKERS;
    double t_start;
    uint64_t *buf;
    size_t n_u64;
    size_t i;
    int ci;
    int best_idx = 0;
    int peak_idx = 0;
    int eff_cap;

    if (!out) {
        return -1;
    }
    memset(out, 0, sizeof(*out));
    if (opts) {
        if (opts->probe_bytes > 0u) probe_bytes = opts->probe_bytes;
        if (opts->max_total_ms > 0.0) max_total_ms = opts->max_total_ms;
        if (opts->model_footprint_gb > 0.0) footprint_gb = opts->model_footprint_gb;
        if (opts->barriers_per_step >= 0.0) barriers_per_step = opts->barriers_per_step;
        if (opts->barrier_iters > 0) barrier_iters = opts->barrier_iters;
        if (opts->max_threads_cap > 0) max_cap = opts->max_threads_cap;
    }
    if (probe_bytes < 4096u) {
        probe_bytes = 4096u;
    }

    t_start = xeno_cpu_monotonic_ms();
    if (xeno_cpu_detect_topology(&out->topology) != 0) {
        return -1;
    }
    eff_cap = out->topology.effective_cores;
    if (eff_cap > max_cap) {
        eff_cap = max_cap;
    }
#if !defined(_OPENMP)
    eff_cap = 1;
#endif

    n_u64 = probe_bytes / sizeof(uint64_t);
    buf = (uint64_t *)xeno_cpu_aligned_alloc(n_u64 * sizeof(uint64_t), XENO_CPU_SLICE_ALIGN);
    if (!buf) {
        out->selected_threads = 1;
        out->recommended_draft_k = 5;
        out->elapsed_ms = xeno_cpu_monotonic_ms() - t_start;
        return -1;
    }
    for (i = 0u; i < n_u64; ++i) {
        buf[i] = (uint64_t)i * 0x9E3779B97F4A7C15ULL;
    }

    for (ci = 0; ci < (int)(sizeof(k_cands) / sizeof(k_cands[0])) && out->n_samples < XENO_CPU_MAX_SAMPLES; ++ci) {
        int nt = k_cands[ci];
        double bw;
        double bar_us;
        XenoCpuThreadSample *sp;
        if (nt > eff_cap) {
            break;
        }
        if (out->n_samples > 0 && (xeno_cpu_monotonic_ms() - t_start) >= max_total_ms) {
            break;
        }
        bw = xeno_cpu_probe_stream_bw(buf, n_u64, nt);
        bar_us = xeno_cpu_probe_barrier_us(nt, barrier_iters);
        sp = &out->samples[out->n_samples++];
        sp->threads = nt;
        sp->bw_gbps = bw;
        sp->barrier_us = bar_us;
        sp->score_ms = (footprint_gb / ((bw > 1e-6) ? bw : 1e-6)) * 1000.0 +
                       barriers_per_step * (bar_us / 1000.0);
        if (bw > out->samples[peak_idx].bw_gbps) {
            peak_idx = out->n_samples - 1;
        }
    }

    xeno_cpu_aligned_free(buf);
    if (out->n_samples == 0) {
        out->selected_threads = 1;
        out->recommended_draft_k = 5;
        out->elapsed_ms = xeno_cpu_monotonic_ms() - t_start;
        return -1;
    }
    xeno_cpu_select_best_sample(
        out->samples, out->n_samples, footprint_gb, barriers_per_step,
        &best_idx, &out->recommended_draft_k);
    out->peak_bw_threads = out->samples[peak_idx].threads;
    out->peak_bw_gbps = out->samples[peak_idx].bw_gbps;
    out->selected_threads = out->samples[best_idx].threads;
    out->elapsed_ms = xeno_cpu_monotonic_ms() - t_start;
    return 0;
}

/* ============================================================================
 * 2. Inward-Page-Aligned MADV_DONTNEED & Single-VMA 4 KiB NUMA First-Touch Arena
 * ========================================================================== */

/*
 * Compute maximal page-aligned range strictly contained inside [addr, addr + len).
 * Start rounds UP, end rounds DOWN so partial boundary pages are never evicted.
 * Returns 0 on success (`*out_len == 0` if no full page fits), -1 on bad arguments.
 */
static inline int xeno_inward_page_range(
    uintptr_t addr,
    size_t len,
    size_t page_size,
    uintptr_t *out_start,
    size_t *out_len)
{
    uintptr_t mask;
    uintptr_t end;
    uintptr_t aligned_start;
    uintptr_t aligned_end;

    if (!out_start || !out_len || !xeno_cpu_is_pow2_size(page_size)) {
        return -1;
    }
    *out_start = 0u;
    *out_len = 0u;
    if (len == 0u) {
        return 0;
    }
    if (len > UINTPTR_MAX - addr) {
        return -1;
    }
    mask = (uintptr_t)(page_size - 1u);
    end = addr + len;
    if (addr > UINTPTR_MAX - mask) {
        return 0;
    }
    aligned_start = (addr + mask) & ~mask;
    aligned_end = end & ~mask;
    if (aligned_end <= aligned_start) {
        return 0;
    }
    *out_start = aligned_start;
    *out_len = (size_t)(aligned_end - aligned_start);
    return 0;
}

/* Evict full interior pages of [ptr, ptr + len) via MADV_DONTNEED where supported. */
static inline size_t xeno_madv_dontneed_inward(const void *ptr, size_t len, size_t page_size) {
    uintptr_t start = 0u;
    size_t aligned_len = 0u;
    if (!ptr || len == 0u) {
        return 0u;
    }
    if (page_size == 0u) {
        page_size = xeno_cpu_get_page_size();
    }
    if (xeno_inward_page_range((uintptr_t)ptr, len, page_size, &start, &aligned_len) != 0 ||
        aligned_len == 0u) {
        return 0u;
    }
#if defined(__linux__) && defined(MADV_DONTNEED)
    (void)madvise((void *)start, aligned_len, MADV_DONTNEED);
#elif !defined(_WIN32) && defined(POSIX_MADV_DONTNEED)
    (void)posix_madvise((void *)start, aligned_len, POSIX_MADV_DONTNEED);
#endif
    return aligned_len;
}

typedef struct {
    const uint8_t  *src;
    size_t          bytes;
    const uint8_t **dst_out;
} XenoNumaMatrixTask;

typedef struct {
    uint8_t *base;
    size_t   total_bytes;
    size_t   payload_bytes;
    size_t   page_size;
    int      used_mmap;
} XenoNumaArena;

static inline void xeno_numa_arena_free(XenoNumaArena *arena) {
    if (!arena) {
        return;
    }
    if (arena->base) {
#if defined(__linux__) && defined(MAP_ANONYMOUS)
        if (arena->used_mmap) {
            (void)munmap(arena->base, arena->total_bytes);
        } else {
            xeno_cpu_aligned_free(arena->base);
        }
#else
        xeno_cpu_aligned_free(arena->base);
#endif
    }
    memset(arena, 0, sizeof(*arena));
}

/*
 * Two-pass plan-then-pack contiguous 4 KiB-aligned arena with optional source MADV_DONTNEED.
 * All `*dst_out` pointers remain unmodified if allocation fails or memory headroom is insufficient.
 * SAFETY: pass `evict_src_pages != 0` ONLY for clean file-backed mmap regions (on anonymous
 * heap memory, Linux MADV_DONTNEED discards and zero-fills interior pages).
 */
static inline int xeno_numa_arena_materialize(
    XenoNumaArena *arena,
    const XenoNumaMatrixTask *tasks,
    size_t n_tasks,
    int n_workers,
    uint64_t avail_mem_bytes,
    uint64_t safety_margin_bytes,
    int evict_src_pages)
{
    size_t page_size;
    size_t cursor = 0u;
    size_t total_bytes = 0u;
    size_t i;
    uint8_t *base = NULL;
    int used_mmap = 0;

    if (!arena || (!tasks && n_tasks > 0u)) {
        return XENO_NUMA_ERR_ARG;
    }
    memset(arena, 0, sizeof(*arena));
    if (n_tasks == 0u) {
        return XENO_NUMA_OK;
    }

    page_size = xeno_cpu_get_page_size();
    if (!xeno_cpu_is_pow2_size(page_size) || page_size < XENO_CPU_ARENA_ALIGN) {
        page_size = XENO_CPU_ARENA_ALIGN;
    }

    for (i = 0u; i < n_tasks; ++i) {
        size_t padded = 0u;
        if (!tasks[i].dst_out || (!tasks[i].src && tasks[i].bytes > 0u)) {
            return XENO_NUMA_ERR_ARG;
        }
        if (xeno_cpu_align_up_checked(tasks[i].bytes, XENO_CPU_SLICE_ALIGN, &padded) != 0) {
            return XENO_NUMA_ERR_ARG;
        }
        if (xeno_cpu_checked_add(cursor, padded, &cursor) != 0) {
            return XENO_NUMA_ERR_ARG;
        }
    }
    if (xeno_cpu_checked_add(cursor, XENO_CPU_SIMD_GUARD, &total_bytes) != 0 ||
        xeno_cpu_align_up_checked(total_bytes, page_size, &total_bytes) != 0 ||
        total_bytes > (size_t)PTRDIFF_MAX) {
        return XENO_NUMA_ERR_ARG;
    }

    if (avail_mem_bytes > 0u) {
        uint64_t req = (uint64_t)total_bytes;
        if (safety_margin_bytes > UINT64_MAX - req || (req + safety_margin_bytes) > avail_mem_bytes) {
            return XENO_NUMA_SKIPPED_LOW_MEM;
        }
    }

#if defined(__linux__) && defined(MAP_ANONYMOUS)
    {
        void *m = mmap(NULL, total_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (m != MAP_FAILED) {
#if defined(MADV_NOHUGEPAGE)
            (void)madvise(m, total_bytes, MADV_NOHUGEPAGE);
#endif
            base = (uint8_t *)m;
            used_mmap = 1;
        }
    }
#endif
    if (!base) {
        base = (uint8_t *)xeno_cpu_aligned_alloc(total_bytes, page_size);
        if (!base) {
            return XENO_NUMA_ERR_ALLOC;
        }
    }

    /* Commit offsets and perform first-touch copy across worker partitions. */
    cursor = 0u;
    for (i = 0u; i < n_tasks; ++i) {
        size_t padded = 0u;
        size_t nbytes = tasks[i].bytes;
        uint8_t *dst = base + cursor;
        if (xeno_cpu_align_up_checked(nbytes, XENO_CPU_SLICE_ALIGN, &padded) != 0 ||
            nbytes > (total_bytes - cursor)) {
            arena->base = base;
            arena->total_bytes = total_bytes;
            arena->used_mmap = used_mmap;
            xeno_numa_arena_free(arena);
            return XENO_NUMA_ERR_ARG;
        }

        if (nbytes > 0u && tasks[i].src != NULL) {
#if defined(_OPENMP)
            if (n_workers > 1 && nbytes >= 65536u) {
                int w = n_workers;
                int tid;
                #pragma omp parallel num_threads(w) private(tid)
                {
                    int nt = omp_get_num_threads();
                    size_t chunk;
                    size_t off;
                    size_t end;
                    tid = omp_get_thread_num();
                    chunk = (nbytes + (size_t)nt - 1u) / (size_t)nt;
                    chunk = (chunk + page_size - 1u) & ~(page_size - 1u);
                    off = (size_t)tid * chunk;
                    if (off < nbytes) {
                        end = off + chunk;
                        if (end > nbytes) {
                            end = nbytes;
                        }
                        memcpy(dst + off, tasks[i].src + off, end - off);
                    }
                }
            } else {
                memcpy(dst, tasks[i].src, nbytes);
            }
#else
            (void)n_workers;
            memcpy(dst, tasks[i].src, nbytes);
#endif
        }
        if (padded > nbytes && (padded - nbytes) <= (total_bytes - cursor - nbytes)) {
            memset(dst + nbytes, 0, padded - nbytes);
        }
        *tasks[i].dst_out = dst;
        if (evict_src_pages && nbytes > 0u) {
            (void)xeno_madv_dontneed_inward(tasks[i].src, nbytes, page_size);
        }
        cursor += padded;
    }
    if (total_bytes > cursor) {
        memset(base + cursor, 0, total_bytes - cursor);
    }

    arena->base = base;
    arena->total_bytes = total_bytes;
    arena->payload_bytes = cursor;
    arena->page_size = page_size;
    arena->used_mmap = used_mmap;
    return XENO_NUMA_OK;
}

/* ============================================================================
 * 3. Zero-RAM Active Vocab Shortlist (DRAFTER-ONLY) & 4-Row Blocked GEMV
 *
 * NOTE: ActiveVocabShortlist is strictly for fast speculative drafter LM-head
 * approximation. Exact target-model argmax/top-k MUST use core/xeno_vocab_horizon.h.
 * ========================================================================== */

static inline int xeno_vocab_is_ascii_shortlist_tok(const uint8_t *bytes, size_t len) {
    size_t i;
    if (!bytes || len == 0u || len > 2u) {
        return 0;
    }
    for (i = 0u; i < len; ++i) {
        unsigned char c = bytes[i];
        if (!((c >= 0x20u && c <= 0x7Eu) || c == '\n' || c == '\r' || c == '\t')) {
            return 0;
        }
    }
    return 1;
}

typedef struct {
    int32_t *base_ids;
    size_t   base_len;
    int32_t *active_ids;
    size_t   active_len;
    size_t   active_cap;
    int32_t *prompt_scratch;
    size_t   prompt_scratch_cap;
    int32_t  vocab_size;
    size_t   ascii_extra_count;
    size_t   special_extra_count;
} XenoVocabShortlist;

static inline int xeno_cr_cmp_i32(const void *a, const void *b) {
    int32_t va = *(const int32_t *)a;
    int32_t vb = *(const int32_t *)b;
    return (va > vb) - (va < vb);
}

static inline void xeno_vocab_shortlist_free(XenoVocabShortlist *sl) {
    if (!sl) {
        return;
    }
    free(sl->base_ids);
    free(sl->active_ids);
    free(sl->prompt_scratch);
    memset(sl, 0, sizeof(*sl));
}

/*
 * Build immutable base shortlist in strictly ascending deduplicated order:
 *   [0 .. min(base_n, vocab_size) - 1] U special_ids U all 1-2 byte ASCII tokens.
 */
static inline int xeno_vocab_shortlist_build(
    XenoVocabShortlist *sl,
    int32_t vocab_size,
    int32_t base_n,
    const uint8_t *const *tok_bytes,
    const uint8_t *tok_lens,
    const int32_t *special_ids,
    size_t n_special)
{
    uint8_t *seen;
    int32_t prefix_end;
    int32_t id;
    size_t i;
    size_t count = 0u;
    size_t pos = 0u;

    if (!sl || vocab_size <= 0) {
        return -1;
    }
    memset(sl, 0, sizeof(*sl));
    seen = (uint8_t *)calloc((size_t)vocab_size, 1u);
    if (!seen) {
        return -1;
    }

    prefix_end = (base_n < 0) ? 0 : ((base_n > vocab_size) ? vocab_size : base_n);
    for (id = 0; id < prefix_end; ++id) {
        seen[id] = 1u;
    }
    if (special_ids) {
        for (i = 0u; i < n_special; ++i) {
            int32_t sid = special_ids[i];
            if (sid >= 0 && sid < vocab_size && !seen[sid]) {
                seen[sid] = 1u;
                ++sl->special_extra_count;
            }
        }
    }
    if (tok_bytes && tok_lens) {
        for (id = prefix_end; id < vocab_size; ++id) {
            if (!seen[id] && xeno_vocab_is_ascii_shortlist_tok(tok_bytes[id], (size_t)tok_lens[id])) {
                seen[id] = 1u;
                ++sl->ascii_extra_count;
            }
        }
    }
    for (id = 0; id < vocab_size; ++id) {
        if (seen[id]) {
            ++count;
        }
    }
    sl->base_ids = (int32_t *)malloc((count > 0u ? count : 1u) * sizeof(int32_t));
    sl->active_ids = (int32_t *)malloc((count > 0u ? count : 1u) * sizeof(int32_t));
    if (!sl->base_ids || !sl->active_ids) {
        free(seen);
        xeno_vocab_shortlist_free(sl);
        return -1;
    }
    for (id = 0; id < vocab_size; ++id) {
        if (seen[id]) {
            sl->base_ids[pos++] = id;
        }
    }
    free(seen);
    sl->base_len = count;
    sl->active_cap = (count > 0u ? count : 1u);
    if (count > 0u) {
        memcpy(sl->active_ids, sl->base_ids, count * sizeof(int32_t));
    }
    sl->active_len = count;
    sl->vocab_size = vocab_size;
    return 0;
}

/* Merge in-range prompt token IDs with base_ids; completely replaces any prior request's prompt extras. */
static inline int xeno_vocab_shortlist_merge_prompt(
    XenoVocabShortlist *sl,
    const int32_t *prompt_ids,
    size_t n_prompt)
{
    size_t valid_n = 0u;
    size_t uniq_n = 0u;
    size_t need_cap;
    size_t i = 0u;
    size_t j = 0u;
    size_t out_n = 0u;

    if (!sl || !sl->base_ids) {
        return -1;
    }
    if (!prompt_ids || n_prompt == 0u) {
        if (sl->base_len > 0u) {
            memcpy(sl->active_ids, sl->base_ids, sl->base_len * sizeof(int32_t));
        }
        sl->active_len = sl->base_len;
        return 0;
    }
    if (n_prompt > sl->prompt_scratch_cap) {
        int32_t *ns = (int32_t *)realloc(sl->prompt_scratch, n_prompt * sizeof(int32_t));
        if (!ns) {
            return -1;
        }
        sl->prompt_scratch = ns;
        sl->prompt_scratch_cap = n_prompt;
    }
    for (i = 0u; i < n_prompt; ++i) {
        int32_t id = prompt_ids[i];
        if (id >= 0 && id < sl->vocab_size) {
            sl->prompt_scratch[valid_n++] = id;
        }
    }
    if (valid_n > 1u) {
        qsort(sl->prompt_scratch, valid_n, sizeof(int32_t), xeno_cr_cmp_i32);
    }
    for (i = 0u; i < valid_n; ++i) {
        if (uniq_n == 0u || sl->prompt_scratch[i] != sl->prompt_scratch[uniq_n - 1u]) {
            sl->prompt_scratch[uniq_n++] = sl->prompt_scratch[i];
        }
    }
    if (xeno_cpu_checked_add(sl->base_len, uniq_n, &need_cap) != 0) {
        return -1;
    }
    if (need_cap > sl->active_cap) {
        int32_t *na = (int32_t *)realloc(sl->active_ids, need_cap * sizeof(int32_t));
        if (!na) {
            return -1;
        }
        sl->active_ids = na;
        sl->active_cap = need_cap;
    }

    i = 0u;
    j = 0u;
    while (i < sl->base_len && j < uniq_n) {
        int32_t a = sl->base_ids[i];
        int32_t b = sl->prompt_scratch[j];
        if (a < b) {
            sl->active_ids[out_n++] = a;
            ++i;
        } else if (b < a) {
            sl->active_ids[out_n++] = b;
            ++j;
        } else {
            sl->active_ids[out_n++] = a;
            ++i;
            ++j;
        }
    }
    while (i < sl->base_len) {
        sl->active_ids[out_n++] = sl->base_ids[i++];
    }
    while (j < uniq_n) {
        sl->active_ids[out_n++] = sl->prompt_scratch[j++];
    }
    sl->active_len = out_n;
    return 0;
}

#if XENO_CR_USE_AVX2
static inline __m256 xeno_cr_fmadd_ps(__m256 a, __m256 b, __m256 c) {
#if defined(__FMA__)
    return _mm256_fmadd_ps(a, b, c);
#else
    return _mm256_add_ps(_mm256_mul_ps(a, b), c);
#endif
}

static inline float xeno_cr_hsum_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, sh);
    sh = _mm_movehl_ps(sh, s);
    s = _mm_add_ss(s, sh);
    return _mm_cvtss_f32(s);
}
#endif

static inline float xeno_cr_dot_f32(const float *a, const float *b, uint32_t K) {
    uint32_t k = 0u;
    float sum = 0.0f;
#if XENO_CR_USE_AVX2
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (; k + 16u <= K; k += 16u) {
        acc0 = xeno_cr_fmadd_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(b + k), acc0);
        acc1 = xeno_cr_fmadd_ps(_mm256_loadu_ps(a + k + 8u), _mm256_loadu_ps(b + k + 8u), acc1);
    }
    for (; k + 8u <= K; k += 8u) {
        acc0 = xeno_cr_fmadd_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(b + k), acc0);
    }
    sum = xeno_cr_hsum_ps(_mm256_add_ps(acc0, acc1));
#endif
    for (; k < K; ++k) {
        sum += a[k] * b[k];
    }
    return sum;
}

/* Drafter-only shortlist GEMV: computes logits[i] = dot(W[active_ids[i]], x) for i in [0, active_len). */
static inline int xeno_vocab_shortlist_gemv_f32(
    const XenoVocabShortlist *sl,
    const float *W,
    uint32_t D,
    const float *x,
    float *out_logits)
{
    size_t i;
    if (!sl || !sl->active_ids || !W || !x || !out_logits || D == 0u) {
        return -1;
    }
    for (i = 0u; i < sl->active_len; ++i) {
        int32_t id = sl->active_ids[i];
        out_logits[i] = xeno_cr_dot_f32(W + (size_t)id * D, x, D);
    }
    return 0;
}

/* Drafter-only shortlist argmax: returns best vocab token ID in `*out_tok_id`. */
static inline int xeno_vocab_shortlist_argmax_f32(
    const XenoVocabShortlist *sl,
    const float *W,
    uint32_t D,
    const float *x,
    int32_t *out_tok_id,
    float *out_logit)
{
    size_t i;
    int32_t best_id;
    float best_val;
    if (!sl || !sl->active_ids || sl->active_len == 0u || !W || !x || !out_tok_id) {
        return -1;
    }
    best_id = sl->active_ids[0];
    best_val = xeno_cr_dot_f32(W + (size_t)best_id * D, x, D);
    for (i = 1u; i < sl->active_len; ++i) {
        int32_t id = sl->active_ids[i];
        float v = xeno_cr_dot_f32(W + (size_t)id * D, x, D);
        if (v > best_val) {
            best_val = v;
            best_id = id;
        }
    }
    *out_tok_id = best_id;
    if (out_logit) {
        *out_logit = best_val;
    }
    return 0;
}

/*
 * Weight-reuse 4-row blocked FP32 GEMV / mini-GEMM:
 *   W: [M, K], X: [B, K], Y: [B, M]  (row-major).
 * Reads each weight row once per strip of up to 4 batched tokens (AVX2 + scalar fallback).
 */
static inline int xeno_gemv_f32_4row_batch(
    const float *W,
    uint32_t M,
    uint32_t K,
    const float *X,
    uint32_t B,
    float *Y)
{
    uint32_t b0;
    if (!W || !X || !Y || M == 0u || K == 0u || B == 0u) {
        return -1;
    }

    for (b0 = 0u; b0 < B; b0 += 4u) {
        uint32_t bs = (B - b0 < 4u) ? (B - b0) : 4u;
        uint32_t m0 = 0u;
        for (; m0 + 4u <= M; m0 += 4u) {
            const float *w0 = W + (size_t)(m0 + 0u) * K;
            const float *w1 = W + (size_t)(m0 + 1u) * K;
            const float *w2 = W + (size_t)(m0 + 2u) * K;
            const float *w3 = W + (size_t)(m0 + 3u) * K;
            uint32_t bi;
            for (bi = 0u; bi < bs; ++bi) {
                const float *x = X + (size_t)(b0 + bi) * K;
                float *y = Y + (size_t)(b0 + bi) * M + m0;
                uint32_t k = 0u;
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#if XENO_CR_USE_AVX2
                __m256 a0 = _mm256_setzero_ps();
                __m256 a1 = _mm256_setzero_ps();
                __m256 a2 = _mm256_setzero_ps();
                __m256 a3 = _mm256_setzero_ps();
                for (; k + 8u <= K; k += 8u) {
                    __m256 xv = _mm256_loadu_ps(x + k);
                    a0 = xeno_cr_fmadd_ps(_mm256_loadu_ps(w0 + k), xv, a0);
                    a1 = xeno_cr_fmadd_ps(_mm256_loadu_ps(w1 + k), xv, a1);
                    a2 = xeno_cr_fmadd_ps(_mm256_loadu_ps(w2 + k), xv, a2);
                    a3 = xeno_cr_fmadd_ps(_mm256_loadu_ps(w3 + k), xv, a3);
                }
                s0 = xeno_cr_hsum_ps(a0);
                s1 = xeno_cr_hsum_ps(a1);
                s2 = xeno_cr_hsum_ps(a2);
                s3 = xeno_cr_hsum_ps(a3);
#endif
                for (; k < K; ++k) {
                    float xv = x[k];
                    s0 += w0[k] * xv;
                    s1 += w1[k] * xv;
                    s2 += w2[k] * xv;
                    s3 += w3[k] * xv;
                }
                y[0] = s0;
                y[1] = s1;
                y[2] = s2;
                y[3] = s3;
            }
        }
        for (; m0 < M; ++m0) {
            const float *w = W + (size_t)m0 * K;
            uint32_t bi;
            for (bi = 0u; bi < bs; ++bi) {
                const float *x = X + (size_t)(b0 + bi) * K;
                Y[(size_t)(b0 + bi) * M + m0] = xeno_cr_dot_f32(w, x, K);
            }
        }
    }
    return 0;
}

#ifdef __cplusplus
}
#endif

#endif /* XENO_CPU_RUNTIME_H */
