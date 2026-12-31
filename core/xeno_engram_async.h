/*
 * core/xeno_engram_async.h — Priority-Queued Multi-Lane Async XNF8 Engram Reader
 *
 * SPDX-License-Identifier: MIT
 *
 * Clean-room header-only C99 implementation inspired by Mia Patch 0190:
 *   - Bounded immutable work queue (XENO_EA_MAX_QUEUE) with reserved urgent
 *     headroom (urgent_reserve) so speculative prefetch cannot starve urgent
 *     demand reads.
 *   - POSIX (!defined(_WIN32)): persistent parked pthread workers sleeping on
 *     pthread_cond_t (~0% idle CPU), executing urgent items strictly ahead of
 *     queued prefetch items via portable xnf8_read_group() pread calls (zero
 *     mandatory liburing link dependency).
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
#endif

#include "xeno_fp8.h"

#ifdef __cplusplus
extern "C" {
#endif

#define XENO_EA_MAX_LANES       8u
#define XENO_EA_MAX_QUEUE       1024u
#define XENO_EA_MAX_BATCH_SLOTS 256u

#define XENO_EA_PRIO_PREFETCH   0
#define XENO_EA_PRIO_URGENT     1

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

#if !defined(_WIN32)
static inline void *xeno_ea_worker_main(void *arg) {
    XenoEngramAsyncPool *pool = (XenoEngramAsyncPool *)arg;
    for (;;) {
        XenoEngramQueueSlot item;
        int rc;
        int batch_done = 0;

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

#if !defined(_WIN32)
    if (pthread_mutex_init(&pool->mu, NULL) != 0) {
        return XENO_EA_ERR_SYS;
    }
    if (pthread_cond_init(&pool->cv_work, NULL) != 0) {
        pthread_mutex_destroy(&pool->mu);
        return XENO_EA_ERR_SYS;
    }
    if (pthread_cond_init(&pool->cv_done, NULL) != 0) {
        pthread_cond_destroy(&pool->cv_work);
        pthread_mutex_destroy(&pool->mu);
        return XENO_EA_ERR_SYS;
    }
    for (uint32_t i = 0u; i < pool->lanes; ++i) {
        if (pthread_create(&pool->workers[i], NULL, xeno_ea_worker_main, pool) != 0) {
            pthread_mutex_lock(&pool->mu);
            pool->stopping = 1;
            pthread_cond_broadcast(&pool->cv_work);
            pthread_mutex_unlock(&pool->mu);
            for (uint32_t j = 0u; j < i; ++j) {
                (void)pthread_join(pool->workers[j], NULL);
            }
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

#ifdef __cplusplus
}
#endif

#endif /* XENO_ENGRAM_ASYNC_H */
