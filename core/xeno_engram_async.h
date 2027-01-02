/*
 * core/xeno_engram_async.h — Priority-Queued Multi-Lane Async XNF8 Engram Reader
 *
 * SPDX-License-Identifier: MIT
 *
 * Clean-room header-only C99 implementation inspired by Mia Patch 0190:
 *   - Bounded immutable work queue (XENO_EA_MAX_QUEUE) with reserved urgent
 *     headroom (urgent_reserve) so speculative prefetch cannot starve urgent
 *     demand reads.
 *   - Linux opt-in io_uring (defined(__linux__) && defined(XENO_EA_USE_IO_URING)
 *     && XENO_EA_IO_URING_AVAILABLE): per-lane io_uring rings submitting batched
 *     io_uring_prep_read SQEs for raw compressed packet slices, reaping CQEs,
 *     decompressing via xnf8_decompress_group(), and falling back cleanly to
 *     portable pthread + xnf8_read_group() if io_uring_queue_init fails.
 *     NOTE: Zero mandatory -luring link dependency by default; when
 *     XENO_EA_USE_IO_URING is not defined, <liburing.h> is never included.
 *   - POSIX (!defined(_WIN32)): persistent parked pthread workers sleeping on
 *     pthread_cond_t (~0% idle CPU), executing urgent items strictly ahead of
 *     queued prefetch items via portable xnf8_read_group() pread calls.
 *   - Windows (_WIN32): deterministic priority-drained synchronous fallback
 *     (zero pthread dependency; urgent items execute strictly ahead of queued
 *     prefetch items during wait/destroy).
 *
 * Strict C99, zero VLAs, zero GNU extensions, -DNDEBUG-safe.
 */

#ifndef XENO_ENGRAM_ASYNC_H
#define XENO_ENGRAM_ASYNC_H

#if !defined(_WIN32)
  #if !defined(_POSIX_C_SOURCE) || _POSIX_C_SOURCE < 200809L
    #undef _POSIX_C_SOURCE
    #define _POSIX_C_SOURCE 200809L
  #endif
#endif

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if !defined(_WIN32)
  #include <errno.h>
  #include <pthread.h>
  #include <time.h>
#else
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #include <windows.h>
#endif

#include "xeno_fp8.h"

#ifdef __cplusplus
extern "C" {
#endif

#define XENO_EA_MAX_LANES       8u
#define XENO_EA_MAX_QUEUE       1024u
#define XENO_EA_MAX_BATCH_SLOTS 256u
#define XENO_EA_URING_BATCH     32u

#define XENO_EA_PRIO_PREFETCH   0
#define XENO_EA_PRIO_URGENT     1

#define XENO_EA_BACKEND_SYNC_WIN32     0
#define XENO_EA_BACKEND_POSIX_PTHREAD  1
#define XENO_EA_BACKEND_LINUX_IO_URING 2

#define XENO_EA_OK              0
#define XENO_EA_ERR_ARG        -1
#define XENO_EA_ERR_FULL       -2
#define XENO_EA_ERR_STOPPED    -3
#define XENO_EA_ERR_TIMEOUT    -4
#define XENO_EA_ERR_NOT_FOUND  -5
#define XENO_EA_ERR_SYS        -6
#define XENO_EA_ERR_IO         -7

#if defined(__linux__) && defined(__has_include)
  #if __has_include(<liburing.h>)
    #define XENO_EA_IO_URING_AVAILABLE 1
  #else
    #define XENO_EA_IO_URING_AVAILABLE 0
  #endif
#else
  #define XENO_EA_IO_URING_AVAILABLE 0
#endif

#if defined(__linux__) && defined(XENO_EA_USE_IO_URING) && XENO_EA_IO_URING_AVAILABLE
  #define XENO_EA_IO_URING_ACTIVE 1
  #include <fcntl.h>
  #include <liburing.h>
  #include <stdlib.h>
#else
  #define XENO_EA_IO_URING_ACTIVE 0
#endif

static inline int xeno_engram_async_backend_kind(void) {
#if XENO_EA_IO_URING_ACTIVE
    return XENO_EA_BACKEND_LINUX_IO_URING;
#elif !defined(_WIN32)
    return XENO_EA_BACKEND_POSIX_PTHREAD;
#else
    return XENO_EA_BACKEND_SYNC_WIN32;
#endif
}

static inline const char *xeno_engram_async_backend_name(int kind) {
    switch (kind) {
        case XENO_EA_BACKEND_SYNC_WIN32:
            return "sync_win32";
        case XENO_EA_BACKEND_POSIX_PTHREAD:
            return "posix_pthread";
        case XENO_EA_BACKEND_LINUX_IO_URING:
            return "linux_io_uring";
        default:
            return "unknown";
    }
}

typedef struct XenoEngramWorkItem {
    const xnf8_file_t *xf;
    uint64_t group_idx;
    uint8_t *dst_rows;
    size_t   dst_cap;
    uint64_t tag;
    int      priority; /* 0 = prefetch, 1 = urgent */
    int      status;
} XenoEngramWorkItem;

typedef struct XenoEngramAsyncStats {
    uint64_t urgent_batches;
    uint64_t pref_batches;
    uint64_t reads_completed;
    uint64_t reads_failed;
    uint64_t max_in_flight;
    uint64_t urgent_preemptions;
    uint32_t backend_kind;
} XenoEngramAsyncStats;

typedef struct XenoEngramQueueSlot {
    const xnf8_file_t *xf;
    uint64_t group_idx;
    uint8_t *dst_rows;
    size_t   dst_cap;
    uint64_t tag;
    uint64_t batch_id;
    int      priority;
    int      status;
} XenoEngramQueueSlot;

typedef struct XenoEngramBatchState {
    uint64_t batch_id;
    uint32_t remaining;
    int      first_err;
    int      in_use;
    int      done;
} XenoEngramBatchState;

struct XenoEngramAsyncPool;

#if XENO_EA_IO_URING_ACTIVE
typedef struct XenoEngramWorkerArg {
    struct XenoEngramAsyncPool *pool;
    uint32_t lane_idx;
} XenoEngramWorkerArg;
#endif

typedef struct XenoEngramAsyncPool {
    uint32_t lanes;
    uint32_t urgent_reserve;
    int      initialized;
    int      stopping;
    uint64_t next_batch_id;
    uint64_t in_flight;

    XenoEngramQueueSlot urgent_q[XENO_EA_MAX_QUEUE];
    uint32_t u_head;
    uint32_t u_tail;
    uint32_t u_count;

    XenoEngramQueueSlot pref_q[XENO_EA_MAX_QUEUE];
    uint32_t p_head;
    uint32_t p_tail;
    uint32_t p_count;

    XenoEngramBatchState batches[XENO_EA_MAX_BATCH_SLOTS];
    XenoEngramAsyncStats stats;

#if !defined(_WIN32)
    pthread_mutex_t mu;
    pthread_cond_t  cv_work;
    pthread_cond_t  cv_done;
    pthread_t       workers[XENO_EA_MAX_LANES];
    uint32_t        workers_started;
#endif

#if XENO_EA_IO_URING_ACTIVE
    int                 use_io_uring;
    struct io_uring     ring[XENO_EA_MAX_LANES];
    int                 ring_ready[XENO_EA_MAX_LANES];
    XenoEngramWorkerArg worker_args[XENO_EA_MAX_LANES];
#endif
} XenoEngramAsyncPool;

static inline XenoEngramBatchState *xeno_ea_find_batch_locked(
    XenoEngramAsyncPool *pool,
    uint64_t batch_id
) {
    uint32_t i;
    if (batch_id == 0u) return NULL;
    for (i = 0u; i < XENO_EA_MAX_BATCH_SLOTS; ++i) {
        if (pool->batches[i].in_use && pool->batches[i].batch_id == batch_id) {
            return &pool->batches[i];
        }
    }
    return NULL;
}

static inline XenoEngramBatchState *xeno_ea_alloc_batch_locked(
    XenoEngramAsyncPool *pool
) {
    uint32_t i;
    XenoEngramBatchState *oldest_done = NULL;
    for (i = 0u; i < XENO_EA_MAX_BATCH_SLOTS; ++i) {
        if (!pool->batches[i].in_use) {
            return &pool->batches[i];
        }
        if (pool->batches[i].done) {
            if (!oldest_done || pool->batches[i].batch_id < oldest_done->batch_id) {
                oldest_done = &pool->batches[i];
            }
        }
    }
    return oldest_done;
}

static inline int xeno_ea_pop_locked(
    XenoEngramAsyncPool *pool,
    XenoEngramQueueSlot *out
) {
    if (pool->u_count > 0u) {
        *out = pool->urgent_q[pool->u_head];
        pool->u_head = (pool->u_head + 1u) % XENO_EA_MAX_QUEUE;
        pool->u_count--;
        if (pool->p_count > 0u) {
            pool->stats.urgent_preemptions++;
        }
        return 1;
    }
    if (pool->p_count > 0u) {
        *out = pool->pref_q[pool->p_head];
        pool->p_head = (pool->p_head + 1u) % XENO_EA_MAX_QUEUE;
        pool->p_count--;
        return 1;
    }
    return 0;
}

static inline void xeno_ea_complete_locked(
    XenoEngramAsyncPool *pool,
    const XenoEngramQueueSlot *slot,
    int rc,
    int *out_batch_done
) {
    XenoEngramBatchState *bs;
    if (rc == XNF8_OK) {
        pool->stats.reads_completed++;
    } else {
        pool->stats.reads_failed++;
    }
    if (out_batch_done) *out_batch_done = 0;
    bs = xeno_ea_find_batch_locked(pool, slot->batch_id);
    if (!bs) return;
    if (rc != XNF8_OK && bs->first_err == XNF8_OK) {
        bs->first_err = rc;
    }
    if (bs->remaining > 0u) {
        bs->remaining--;
    }
    if (bs->remaining == 0u) {
        bs->done = 1;
        if (out_batch_done) *out_batch_done = 1;
    }
}

#if XENO_EA_IO_URING_ACTIVE
/*
 * Linux opt-in io_uring batch-read helper (compile-guarded; not verified on
 * Windows). Submits up to XENO_EA_URING_BATCH io_uring_prep_read SQEs for the
 * raw compressed packet slices, reaps CQEs, and decompresses each packet via
 * xnf8_decompress_group(). Direct-I/O handles and short/interrupted reads
 * fall back to xnf8_read_group(). On fatal ring submit/wait errors, the lane
 * ring is retired with io_uring_queue_exit() before freeing any packet buffer
 * so no kernel SQE can reference freed memory.
 */
static inline void xeno_ea_exec_uring_batch(
    XenoEngramAsyncPool *pool,
    uint32_t lane_idx,
    XenoEngramQueueSlot *items,
    uint32_t n_pop
) {
    struct io_uring *ring = &pool->ring[lane_idx];
    uint8_t *pkt[XENO_EA_URING_BATCH];
#ifdef POSIX_FADV_DONTNEED
    uint64_t pkt_off[XENO_EA_URING_BATCH];
#endif
    size_t   pkt_len[XENO_EA_URING_BATCH];
    uint32_t row_cnt[XENO_EA_URING_BATCH];
    int      rc[XENO_EA_URING_BATCH];
    int      cqe_res[XENO_EA_URING_BATCH];
    uint8_t  submitted_flag[XENO_EA_URING_BATCH];
    uint8_t  reaped_flag[XENO_EA_URING_BATCH];
    uint8_t  fallback_flag[XENO_EA_URING_BATCH];
    uint32_t k;
    uint32_t to_submit = 0u;
    uint32_t total_submitted = 0u;
    uint32_t reaped = 0u;
    int      ring_failed = 0;
    int      any_done = 0;

    memset(pkt, 0, sizeof(pkt));
#ifdef POSIX_FADV_DONTNEED
    memset(pkt_off, 0, sizeof(pkt_off));
#endif
    memset(pkt_len, 0, sizeof(pkt_len));
    memset(row_cnt, 0, sizeof(row_cnt));
    memset(rc, 0, sizeof(rc));
    memset(cqe_res, 0, sizeof(cqe_res));
    memset(submitted_flag, 0, sizeof(submitted_flag));
    memset(reaped_flag, 0, sizeof(reaped_flag));
    memset(fallback_flag, 0, sizeof(fallback_flag));

    for (k = 0u; k < n_pop; ++k) {
        const xnf8_file_t *xf = items[k].xf;
        uint64_t row0, nrows, s0, s1, off, len;
        uint32_t rows;
        size_t need;
        struct io_uring_sqe *sqe;

        if (!xf || xf->fd < 0 || !xf->sector_off || !items[k].dst_rows ||
            items[k].group_idx >= xf->hdr.num_groups) {
            rc[k] = XNF8_ERR_ARG;
            continue;
        }
        if (xf->is_direct || xf->hdr.group_rows == 0u || xf->hdr.sector_align == 0u ||
            xf->hdr.hi < xf->hdr.lo) {
            fallback_flag[k] = 1u;
            continue;
        }
        if (items[k].group_idx > UINT64_MAX / (uint64_t)xf->hdr.group_rows) {
            rc[k] = XNF8_ERR_BOUNDS;
            continue;
        }
        row0 = items[k].group_idx * (uint64_t)xf->hdr.group_rows;
        nrows = xf->hdr.hi - xf->hdr.lo;
        if (row0 >= nrows) {
            rc[k] = XNF8_ERR_BOUNDS;
            continue;
        }
        rows = (uint32_t)((nrows - row0 < (uint64_t)xf->hdr.group_rows)
                          ? (nrows - row0) : (uint64_t)xf->hdr.group_rows);
        need = (size_t)rows * XNF8_ROW_BYTES;
        if (items[k].dst_cap < need) {
            rc[k] = XNF8_ERR_BOUNDS;
            continue;
        }

        s0 = (uint64_t)xf->sector_off[items[k].group_idx];
        s1 = (uint64_t)xf->sector_off[items[k].group_idx + 1u];
        if (s1 <= s0) {
            rc[k] = XNF8_ERR_FMT;
            continue;
        }
        if (s0 > UINT64_MAX / xf->hdr.sector_align ||
            (s1 - s0) > UINT64_MAX / xf->hdr.sector_align) {
            rc[k] = XNF8_ERR_BOUNDS;
            continue;
        }
        off = xf->hdr.data_off + s0 * xf->hdr.sector_align;
        len = (s1 - s0) * xf->hdr.sector_align;
        if (off < xf->hdr.data_off || off > xf->file_size ||
            len == 0u || len > xf->file_size - off || len > 0x7FFFF000ULL) {
            rc[k] = XNF8_ERR_BOUNDS;
            continue;
        }

        pkt[k] = (uint8_t *)malloc((size_t)len);
        if (!pkt[k]) {
            rc[k] = XNF8_ERR_NOMEM;
            continue;
        }

        sqe = io_uring_get_sqe(ring);
        if (!sqe) {
            free(pkt[k]);
            pkt[k] = NULL;
            fallback_flag[k] = 1u;
            continue;
        }

#ifdef POSIX_FADV_DONTNEED
        pkt_off[k] = off;
#endif
        pkt_len[k] = (size_t)len;
        row_cnt[k] = rows;
        io_uring_prep_read(sqe, xf->fd, pkt[k], (unsigned)len, off);
        io_uring_sqe_set_data(sqe, (void *)(uintptr_t)k);
        submitted_flag[k] = 1u;
        to_submit++;
    }

    while (total_submitted < to_submit) {
        int sub = io_uring_submit(ring);
        if (sub == -EINTR) {
            continue;
        }
        if (sub <= 0) {
            ring_failed = 1;
            break;
        }
        total_submitted += (uint32_t)sub;
        if (total_submitted > to_submit) {
            total_submitted = to_submit;
        }
    }

    if (!ring_failed) {
        while (reaped < total_submitted) {
            struct io_uring_cqe *cqe = NULL;
            int wrc = io_uring_wait_cqe(ring, &cqe);
            if (wrc == -EINTR) {
                continue;
            }
            if (wrc < 0 || !cqe) {
                ring_failed = 1;
                break;
            }
            {
                uintptr_t idx = (uintptr_t)io_uring_cqe_get_data(cqe);
                int res = cqe->res;
                io_uring_cqe_seen(ring, cqe);
                if (idx < (uintptr_t)n_pop && submitted_flag[idx] && !reaped_flag[idx]) {
                    reaped_flag[idx] = 1u;
                    cqe_res[idx] = res;
                    reaped++;
                } else {
                    ring_failed = 1;
                    break;
                }
            }
        }
    }

    if (ring_failed && reaped < total_submitted) {
        while (reaped < total_submitted) {
            struct io_uring_cqe *cqe = NULL;
            int wrc = io_uring_wait_cqe(ring, &cqe);
            if (wrc == -EINTR) {
                continue;
            }
            if (wrc < 0 || !cqe) {
                break;
            }
            {
                uintptr_t idx = (uintptr_t)io_uring_cqe_get_data(cqe);
                int res = cqe->res;
                io_uring_cqe_seen(ring, cqe);
                if (idx < (uintptr_t)n_pop && submitted_flag[idx] && !reaped_flag[idx]) {
                    reaped_flag[idx] = 1u;
                    cqe_res[idx] = res;
                    reaped++;
                } else {
                    break;
                }
            }
        }
    }

    if (ring_failed) {
        io_uring_queue_exit(ring);
        pool->ring_ready[lane_idx] = 0;
    }

    for (k = 0u; k < n_pop; ++k) {
        if (submitted_flag[k]) {
            if (!reaped_flag[k]) {
                fallback_flag[k] = 1u;
            } else if (cqe_res[k] >= 0 && (size_t)cqe_res[k] == pkt_len[k]) {
#ifdef POSIX_FADV_DONTNEED
                if ((items[k].xf->open_flags & XNF8_OPEN_DONTNEED) != 0u) {
                    (void)posix_fadvise(
                        items[k].xf->fd,
                        (off_t)pkt_off[k],
                        (off_t)pkt_len[k],
                        POSIX_FADV_DONTNEED
                    );
                }
#endif
                rc[k] = xnf8_decompress_group(
                    pkt[k],
                    pkt_len[k],
                    row_cnt[k],
                    items[k].dst_rows,
                    items[k].dst_cap
                );
            } else if (cqe_res[k] == -EINTR ||
                       (cqe_res[k] >= 0 && (size_t)cqe_res[k] < pkt_len[k])) {
                fallback_flag[k] = 1u;
            } else {
                rc[k] = XNF8_ERR_IO;
            }
        }
        if (pkt[k]) {
            free(pkt[k]);
            pkt[k] = NULL;
        }
        if (fallback_flag[k]) {
            rc[k] = xnf8_read_group(
                items[k].xf,
                items[k].group_idx,
                items[k].dst_rows,
                items[k].dst_cap
            );
        }
        items[k].status = rc[k];
    }

    pthread_mutex_lock(&pool->mu);
    if (pool->in_flight >= (uint64_t)n_pop) {
        pool->in_flight -= (uint64_t)n_pop;
    } else {
        pool->in_flight = 0u;
    }
    for (k = 0u; k < n_pop; ++k) {
        int bdone = 0;
        xeno_ea_complete_locked(pool, &items[k], rc[k], &bdone);
        if (bdone) any_done = 1;
    }
    if (any_done) {
        pthread_cond_broadcast(&pool->cv_done);
    }
    pthread_mutex_unlock(&pool->mu);
}
#endif

#if !defined(_WIN32)
static inline void *xeno_ea_worker_main(void *arg) {
#if XENO_EA_IO_URING_ACTIVE
    XenoEngramWorkerArg *warg = (XenoEngramWorkerArg *)arg;
    XenoEngramAsyncPool *pool = warg->pool;
    uint32_t lane_idx = warg->lane_idx;
#else
    XenoEngramAsyncPool *pool = (XenoEngramAsyncPool *)arg;
#endif
    for (;;) {
        XenoEngramQueueSlot item;
        int rc;
        int batch_done = 0;

#if XENO_EA_IO_URING_ACTIVE
        XenoEngramQueueSlot batch_items[XENO_EA_URING_BATCH];
        uint32_t n_pop = 0u;
        int use_ring = 0;

        memset(batch_items, 0, sizeof(batch_items));
        pthread_mutex_lock(&pool->mu);
        while (pool->u_count == 0u && pool->p_count == 0u && !pool->stopping) {
            pthread_cond_wait(&pool->cv_work, &pool->mu);
        }
        if (pool->u_count == 0u && pool->p_count == 0u && pool->stopping) {
            pthread_mutex_unlock(&pool->mu);
            break;
        }
        use_ring = (pool->use_io_uring && pool->ring_ready[lane_idx]);
        if (use_ring) {
            while (n_pop < XENO_EA_URING_BATCH &&
                   xeno_ea_pop_locked(pool, &batch_items[n_pop])) {
                n_pop++;
            }
            if (n_pop == 0u) {
                pthread_mutex_unlock(&pool->mu);
                continue;
            }
            pool->in_flight += (uint64_t)n_pop;
            if (pool->in_flight > pool->stats.max_in_flight) {
                pool->stats.max_in_flight = pool->in_flight;
            }
            pthread_mutex_unlock(&pool->mu);
            xeno_ea_exec_uring_batch(pool, lane_idx, batch_items, n_pop);
            continue;
        }
        if (!xeno_ea_pop_locked(pool, &item)) {
            pthread_mutex_unlock(&pool->mu);
            continue;
        }
        pool->in_flight++;
        if (pool->in_flight > pool->stats.max_in_flight) {
            pool->stats.max_in_flight = pool->in_flight;
        }
        pthread_mutex_unlock(&pool->mu);
#else
        memset(&item, 0, sizeof(item));
        pthread_mutex_lock(&pool->mu);
        while (pool->u_count == 0u && pool->p_count == 0u && !pool->stopping) {
            pthread_cond_wait(&pool->cv_work, &pool->mu);
        }
        if (pool->u_count == 0u && pool->p_count == 0u && pool->stopping) {
            pthread_mutex_unlock(&pool->mu);
            break;
        }
        if (!xeno_ea_pop_locked(pool, &item)) {
            pthread_mutex_unlock(&pool->mu);
            continue;
        }
        pool->in_flight++;
        if (pool->in_flight > pool->stats.max_in_flight) {
            pool->stats.max_in_flight = pool->in_flight;
        }
        pthread_mutex_unlock(&pool->mu);
#endif

        rc = xnf8_read_group(item.xf, item.group_idx, item.dst_rows, item.dst_cap);
        item.status = rc;

        pthread_mutex_lock(&pool->mu);
        if (pool->in_flight > 0u) pool->in_flight--;
        xeno_ea_complete_locked(pool, &item, rc, &batch_done);
        if (batch_done) {
            pthread_cond_broadcast(&pool->cv_done);
        }
        pthread_mutex_unlock(&pool->mu);
    }
    return NULL;
}
#endif

static inline int xeno_engram_async_init(
    XenoEngramAsyncPool *pool,
    uint32_t lanes,
    uint32_t urgent_reserve
) {
    if (!pool) return XENO_EA_ERR_ARG;
    memset(pool, 0, sizeof(*pool));

    if (lanes == 0u) lanes = 1u;
    if (lanes > XENO_EA_MAX_LANES) lanes = XENO_EA_MAX_LANES;
    if (urgent_reserve >= XENO_EA_MAX_QUEUE) urgent_reserve = XENO_EA_MAX_QUEUE - 1u;

    pool->lanes = lanes;
    pool->urgent_reserve = urgent_reserve;
    pool->next_batch_id = 1u;
    pool->stats.backend_kind = (uint32_t)xeno_engram_async_backend_kind();

#if XENO_EA_IO_URING_ACTIVE
    {
        uint32_t i;
        int all_ok = 1;
        for (i = 0u; i < pool->lanes; ++i) {
            if (io_uring_queue_init(XENO_EA_URING_BATCH, &pool->ring[i], 0u) == 0) {
                pool->ring_ready[i] = 1;
            } else {
                all_ok = 0;
                break;
            }
        }
        if (all_ok) {
            pool->use_io_uring = 1;
            pool->stats.backend_kind = (uint32_t)XENO_EA_BACKEND_LINUX_IO_URING;
        } else {
            uint32_t j;
            for (j = 0u; j < i; ++j) {
                if (pool->ring_ready[j]) {
                    io_uring_queue_exit(&pool->ring[j]);
                    pool->ring_ready[j] = 0;
                }
            }
            pool->use_io_uring = 0;
            pool->stats.backend_kind = (uint32_t)XENO_EA_BACKEND_POSIX_PTHREAD;
        }
    }
#endif

#if !defined(_WIN32)
    if (pthread_mutex_init(&pool->mu, NULL) != 0) {
#if XENO_EA_IO_URING_ACTIVE
        uint32_t j;
        for (j = 0u; j < pool->lanes; ++j) {
            if (pool->ring_ready[j]) {
                io_uring_queue_exit(&pool->ring[j]);
                pool->ring_ready[j] = 0;
            }
        }
#endif
        memset(pool, 0, sizeof(*pool));
        return XENO_EA_ERR_SYS;
    }
    if (pthread_cond_init(&pool->cv_work, NULL) != 0) {
        pthread_mutex_destroy(&pool->mu);
#if XENO_EA_IO_URING_ACTIVE
        uint32_t j;
        for (j = 0u; j < pool->lanes; ++j) {
            if (pool->ring_ready[j]) {
                io_uring_queue_exit(&pool->ring[j]);
                pool->ring_ready[j] = 0;
            }
        }
#endif
        memset(pool, 0, sizeof(*pool));
        return XENO_EA_ERR_SYS;
    }
    if (pthread_cond_init(&pool->cv_done, NULL) != 0) {
        pthread_cond_destroy(&pool->cv_work);
        pthread_mutex_destroy(&pool->mu);
#if XENO_EA_IO_URING_ACTIVE
        uint32_t j;
        for (j = 0u; j < pool->lanes; ++j) {
            if (pool->ring_ready[j]) {
                io_uring_queue_exit(&pool->ring[j]);
                pool->ring_ready[j] = 0;
            }
        }
#endif
        memset(pool, 0, sizeof(*pool));
        return XENO_EA_ERR_SYS;
    }
    for (uint32_t i = 0u; i < pool->lanes; ++i) {
        void *warg = (void *)pool;
#if XENO_EA_IO_URING_ACTIVE
        pool->worker_args[i].pool = pool;
        pool->worker_args[i].lane_idx = i;
        warg = (void *)&pool->worker_args[i];
#endif
        if (pthread_create(&pool->workers[i], NULL, xeno_ea_worker_main, warg) != 0) {
            pthread_mutex_lock(&pool->mu);
            pool->stopping = 1;
            pthread_cond_broadcast(&pool->cv_work);
            pthread_mutex_unlock(&pool->mu);
            for (uint32_t j = 0u; j < i; ++j) {
                (void)pthread_join(pool->workers[j], NULL);
            }
#if XENO_EA_IO_URING_ACTIVE
            for (uint32_t j = 0u; j < pool->lanes; ++j) {
                if (pool->ring_ready[j]) {
                    io_uring_queue_exit(&pool->ring[j]);
                    pool->ring_ready[j] = 0;
                }
            }
#endif
            pthread_cond_destroy(&pool->cv_done);
            pthread_cond_destroy(&pool->cv_work);
            pthread_mutex_destroy(&pool->mu);
            memset(pool, 0, sizeof(*pool));
            return XENO_EA_ERR_SYS;
        }
        pool->workers_started++;
    }
#endif
    pool->initialized = 1;
    return XENO_EA_OK;
}

/*
 * Enqueue an immutable copy of items[0..count-1] under a fresh *out_batch_id.
 * Any batch containing prefetch items (priority == 0) cannot push total queued
 * depth above (XENO_EA_MAX_QUEUE - urgent_reserve), ensuring reserved headroom
 * remains available for urgent batches (priority == 1).
 */
static inline int xeno_engram_async_submit_batch(
    XenoEngramAsyncPool *pool,
    const XenoEngramWorkItem *items,
    uint32_t count,
    uint64_t *out_batch_id
) {
    uint32_t i;
    uint32_t n_urg = 0u;
    uint32_t n_pref = 0u;
    uint32_t total;
    uint32_t pref_limit;
    uint64_t bid;
    XenoEngramBatchState *bs;

    if (out_batch_id) *out_batch_id = 0u;
    if (!pool || !pool->initialized || !items || count == 0u || !out_batch_id) {
        return XENO_EA_ERR_ARG;
    }

    for (i = 0u; i < count; ++i) {
        if (!items[i].xf || !items[i].dst_rows) {
            return XENO_EA_ERR_ARG;
        }
        if (items[i].priority == XENO_EA_PRIO_URGENT) {
            n_urg++;
        } else if (items[i].priority == XENO_EA_PRIO_PREFETCH) {
            n_pref++;
        } else {
            return XENO_EA_ERR_ARG;
        }
    }

#if !defined(_WIN32)
    pthread_mutex_lock(&pool->mu);
#endif
    if (pool->stopping) {
#if !defined(_WIN32)
        pthread_mutex_unlock(&pool->mu);
#endif
        return XENO_EA_ERR_STOPPED;
    }

    total = pool->u_count + pool->p_count;
    if (count > XENO_EA_MAX_QUEUE || total > XENO_EA_MAX_QUEUE - count) {
#if !defined(_WIN32)
        pthread_mutex_unlock(&pool->mu);
#endif
        return XENO_EA_ERR_FULL;
    }

    pref_limit = XENO_EA_MAX_QUEUE - pool->urgent_reserve;
    if (n_pref > 0u && (total > pref_limit || count > pref_limit - total)) {
#if !defined(_WIN32)
        pthread_mutex_unlock(&pool->mu);
#endif
        return XENO_EA_ERR_FULL;
    }

    bs = xeno_ea_alloc_batch_locked(pool);
    if (!bs) {
#if !defined(_WIN32)
        pthread_mutex_unlock(&pool->mu);
#endif
        return XENO_EA_ERR_FULL;
    }

    bid = pool->next_batch_id++;
    if (pool->next_batch_id == 0u) pool->next_batch_id = 1u;
    bs->batch_id = bid;
    bs->remaining = count;
    bs->first_err = XNF8_OK;
    bs->in_use = 1;
    bs->done = 0;

    for (i = 0u; i < count; ++i) {
        XenoEngramQueueSlot slot;
        slot.xf = items[i].xf;
        slot.group_idx = items[i].group_idx;
        slot.dst_rows = items[i].dst_rows;
        slot.dst_cap = items[i].dst_cap;
        slot.tag = items[i].tag;
        slot.batch_id = bid;
        slot.priority = items[i].priority;
        slot.status = 0;

        if (slot.priority == XENO_EA_PRIO_URGENT) {
            pool->urgent_q[pool->u_tail] = slot;
            pool->u_tail = (pool->u_tail + 1u) % XENO_EA_MAX_QUEUE;
            pool->u_count++;
        } else {
            pool->pref_q[pool->p_tail] = slot;
            pool->p_tail = (pool->p_tail + 1u) % XENO_EA_MAX_QUEUE;
            pool->p_count++;
        }
    }

    if (n_urg > 0u) pool->stats.urgent_batches++;
    if (n_pref > 0u) pool->stats.pref_batches++;
    *out_batch_id = bid;

#if !defined(_WIN32)
    pthread_cond_broadcast(&pool->cv_work);
    pthread_mutex_unlock(&pool->mu);
#endif
    return XENO_EA_OK;
}

/*
 * Wait for batch_id to finish, up to timeout_ms milliseconds.
 * Returns XENO_EA_OK when the batch finishes (read failures are reported via
 * *out_first_err as negative XNF8_ERR_* values and counted in stats.reads_failed).
 * Returns XENO_EA_ERR_TIMEOUT on deadline expiry without discarding the batch.
 */
static inline int xeno_engram_async_wait_batch(
    XenoEngramAsyncPool *pool,
    uint64_t batch_id,
    uint32_t timeout_ms,
    int *out_first_err
) {
    XenoEngramBatchState *bs;
    if (out_first_err) *out_first_err = XNF8_OK;
    if (!pool || !pool->initialized) return XENO_EA_ERR_ARG;
    if (batch_id == 0u) return XENO_EA_ERR_NOT_FOUND;

#if !defined(_WIN32)
    pthread_mutex_lock(&pool->mu);
    bs = xeno_ea_find_batch_locked(pool, batch_id);
    if (!bs) {
        pthread_mutex_unlock(&pool->mu);
        return XENO_EA_ERR_NOT_FOUND;
    }

    if (!bs->done) {
        if (timeout_ms == 0u) {
            pthread_mutex_unlock(&pool->mu);
            return XENO_EA_ERR_TIMEOUT;
        }
        struct timespec ts;
        if (clock_gettime(CLOCK_REALTIME, &ts) != 0) {
            pthread_mutex_unlock(&pool->mu);
            return XENO_EA_ERR_SYS;
        }
        uint64_t add_ns = (uint64_t)timeout_ms * 1000000ULL;
        uint64_t total_ns = (uint64_t)ts.tv_nsec + (add_ns % 1000000000ULL);
        ts.tv_sec += (time_t)(add_ns / 1000000000ULL + total_ns / 1000000000ULL);
        ts.tv_nsec = (long)(total_ns % 1000000000ULL);

        while (!bs->done) {
            int wrc = pthread_cond_timedwait(&pool->cv_done, &pool->mu, &ts);
            if (wrc == ETIMEDOUT && !bs->done) {
                pthread_mutex_unlock(&pool->mu);
                return XENO_EA_ERR_TIMEOUT;
            }
            if (wrc != 0 && wrc != EINTR && !bs->done) {
                pthread_mutex_unlock(&pool->mu);
                return XENO_EA_ERR_SYS;
            }
        }
    }

    if (out_first_err) *out_first_err = bs->first_err;
    bs->in_use = 0;
    bs->done = 0;
    bs->batch_id = 0u;
    bs->remaining = 0u;
    bs->first_err = XNF8_OK;
    pthread_mutex_unlock(&pool->mu);
    return XENO_EA_OK;
#else
    (void)timeout_ms;
    bs = xeno_ea_find_batch_locked(pool, batch_id);
    if (!bs) return XENO_EA_ERR_NOT_FOUND;

    while (!bs->done) {
        XenoEngramQueueSlot item;
        int rc;
        if (!xeno_ea_pop_locked(pool, &item)) {
            break;
        }
        pool->in_flight = 1u;
        if (pool->stats.max_in_flight < 1u) {
            pool->stats.max_in_flight = 1u;
        }
        rc = xnf8_read_group(item.xf, item.group_idx, item.dst_rows, item.dst_cap);
        item.status = rc;
        pool->in_flight = 0u;
        xeno_ea_complete_locked(pool, &item, rc, NULL);
    }

    if (!bs->done) return XENO_EA_ERR_IO;
    if (out_first_err) *out_first_err = bs->first_err;
    bs->in_use = 0;
    bs->done = 0;
    bs->batch_id = 0u;
    bs->remaining = 0u;
    bs->first_err = XNF8_OK;
    return XENO_EA_OK;
#endif
}

static inline int xeno_engram_async_get_stats(
    XenoEngramAsyncPool *pool,
    XenoEngramAsyncStats *out_stats
) {
    if (!pool || !pool->initialized || !out_stats) return XENO_EA_ERR_ARG;
#if !defined(_WIN32)
    pthread_mutex_lock(&pool->mu);
    *out_stats = pool->stats;
    pthread_mutex_unlock(&pool->mu);
#else
    *out_stats = pool->stats;
#endif
    return XENO_EA_OK;
}

static inline void xeno_engram_async_destroy(XenoEngramAsyncPool *pool) {
    if (!pool || !pool->initialized) return;

#if !defined(_WIN32)
    uint32_t i;
    uint32_t n_workers = pool->workers_started;
    pthread_mutex_lock(&pool->mu);
    pool->stopping = 1;
    pthread_cond_broadcast(&pool->cv_work);
    pthread_mutex_unlock(&pool->mu);

    for (i = 0u; i < n_workers; ++i) {
        (void)pthread_join(pool->workers[i], NULL);
    }
#if XENO_EA_IO_URING_ACTIVE
    for (i = 0u; i < pool->lanes; ++i) {
        if (pool->ring_ready[i]) {
            io_uring_queue_exit(&pool->ring[i]);
            pool->ring_ready[i] = 0;
        }
    }
#endif
    pthread_cond_destroy(&pool->cv_done);
    pthread_cond_destroy(&pool->cv_work);
    pthread_mutex_destroy(&pool->mu);
#else
    {
        XenoEngramQueueSlot item;
        while (xeno_ea_pop_locked(pool, &item)) {
            int rc = xnf8_read_group(item.xf, item.group_idx, item.dst_rows, item.dst_cap);
            xeno_ea_complete_locked(pool, &item, rc, NULL);
        }
    }
#endif
    memset(pool, 0, sizeof(*pool));
}

/* ============================================================================
 * Off-Critical-Path Async Compressed-Length Completion Ring
 * (LoomKV §VII, arXiv:2611.32954v1, clean-room MIT)
 *
 * Records variable-length compressed tier-store completions off the load path
 * so urgent reads never stall waiting on compressed-length readback.
 * Fixed capacity, zero heap allocation, POSIX mutex / Win32 SRWLOCK.
 * ========================================================================== */

#define XENO_EA_LEN_RING_CAP 256u

typedef struct XenoAsyncLengthRecord {
    uint64_t record_id;
    uint64_t disk_offset;
    uint32_t raw_bytes;
    uint32_t compressed_bytes;
    uint32_t crc32c;
    int      status;
} XenoAsyncLengthRecord;

typedef struct XenoAsyncLengthRing {
    XenoAsyncLengthRecord slots[XENO_EA_LEN_RING_CAP];
    uint32_t head;
    uint32_t tail;
    uint32_t count;
    uint64_t total_pushed;
    uint64_t total_popped;
    uint64_t total_raw_bytes;
    uint64_t total_compressed_bytes;
    int      initialized;
#if !defined(_WIN32)
    pthread_mutex_t mu;
#else
    SRWLOCK mu;
#endif
} XenoAsyncLengthRing;

static inline int xeno_async_length_ring_init(XenoAsyncLengthRing *ring) {
    if (!ring) return XENO_EA_ERR_ARG;
    memset(ring, 0, sizeof(*ring));
#if !defined(_WIN32)
    if (pthread_mutex_init(&ring->mu, NULL) != 0) {
        return XENO_EA_ERR_SYS;
    }
#else
    InitializeSRWLock(&ring->mu);
#endif
    ring->initialized = 1;
    return XENO_EA_OK;
}

static inline void xeno_async_length_ring_destroy(XenoAsyncLengthRing *ring) {
    if (!ring || !ring->initialized) return;
#if !defined(_WIN32)
    pthread_mutex_destroy(&ring->mu);
#endif
    memset(ring, 0, sizeof(*ring));
}

static inline int xeno_async_length_ring_push(
    XenoAsyncLengthRing *ring,
    const XenoAsyncLengthRecord *rec
) {
    if (!ring || !ring->initialized || !rec) return XENO_EA_ERR_ARG;
#if !defined(_WIN32)
    pthread_mutex_lock(&ring->mu);
#else
    AcquireSRWLockExclusive(&ring->mu);
#endif
    if (ring->count >= XENO_EA_LEN_RING_CAP) {
#if !defined(_WIN32)
        pthread_mutex_unlock(&ring->mu);
#else
        ReleaseSRWLockExclusive(&ring->mu);
#endif
        return XENO_EA_ERR_FULL;
    }
    ring->slots[ring->tail] = *rec;
    ring->tail = (ring->tail + 1u) % XENO_EA_LEN_RING_CAP;
    ring->count++;
    ring->total_pushed++;
    ring->total_raw_bytes += (uint64_t)rec->raw_bytes;
    ring->total_compressed_bytes += (uint64_t)rec->compressed_bytes;
#if !defined(_WIN32)
    pthread_mutex_unlock(&ring->mu);
#else
    ReleaseSRWLockExclusive(&ring->mu);
#endif
    return XENO_EA_OK;
}

static inline int xeno_async_length_ring_pop(
    XenoAsyncLengthRing *ring,
    XenoAsyncLengthRecord *out
) {
    if (!ring || !ring->initialized || !out) return XENO_EA_ERR_ARG;
#if !defined(_WIN32)
    pthread_mutex_lock(&ring->mu);
#else
    AcquireSRWLockExclusive(&ring->mu);
#endif
    if (ring->count == 0u) {
#if !defined(_WIN32)
        pthread_mutex_unlock(&ring->mu);
#else
        ReleaseSRWLockExclusive(&ring->mu);
#endif
        return XENO_EA_ERR_NOT_FOUND;
    }
    *out = ring->slots[ring->head];
    ring->head = (ring->head + 1u) % XENO_EA_LEN_RING_CAP;
    ring->count--;
    ring->total_popped++;
#if !defined(_WIN32)
    pthread_mutex_unlock(&ring->mu);
#else
    ReleaseSRWLockExclusive(&ring->mu);
#endif
    return XENO_EA_OK;
}

#ifdef __cplusplus
}
#endif

#endif /* XENO_ENGRAM_ASYNC_H */
