/* Counted allocator shim for the OOM-injection test.
 *
 * A tool is compiled with -Dmalloc=xeno_fail_malloc (and calloc/realloc) and
 * linked against this file, which is compiled WITHOUT those defines so it calls
 * the real allocator. XENO_FAIL_AT=N makes the N-th allocation return NULL and
 * print INJECT to stderr; with it unset nothing is injected. The test then
 * replays the tool once per allocation site and requires a clean failure
 * (no crash, no sanitizer report, no leak) instead of a NULL dereference.
 */
#include <stdio.h>
#include <stdlib.h>

static long g_at = -2;
static long g_n = 0;

static void init(void) {
    if (g_at != -2) return;
    const char *s = getenv("XENO_FAIL_AT");
    g_at = s ? atol(s) : -1;
}

static int inject(void) {
    init();
    g_n++;
    if (g_at > 0 && g_n == g_at) {
        fprintf(stderr, "INJECT #%ld\n", g_n);
        return 1;
    }
    return 0;
}

void *xeno_fail_malloc(size_t n) { return inject() ? NULL : malloc(n); }
void *xeno_fail_calloc(size_t a, size_t b) { return inject() ? NULL : calloc(a, b); }
void *xeno_fail_realloc(void *p, size_t n) { return inject() ? NULL : realloc(p, n); }
