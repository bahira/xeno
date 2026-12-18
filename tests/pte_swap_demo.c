// pte_swap_demo: page-granular adapters over a read-only shared file.
//
// Linux x86-64 only. The whole "adapter" is a set of 4-KiB page-table entries
// that point into a second file: mmap(MAP_FIXED) over a page of an existing
// read-only mapping swaps it with zero copies and zero bytes of the weight file
// modified. This is the mechanism behind alesha-pro/weird-silicon 02-pte-tuning
// (MIT), reduced here to its kernel-level core so it can run in CI without a
// model:
//
//   1. map a 4 MiB base file read-only (0444) shared;
//   2. remap 64 of its pages onto an adapter file (each page at a rotating
//      adapter offset), verify the visible bytes hybridize correctly;
//   3. show the backing file is byte-identical before and after;
//   4. time hot-switching one page adapter -> base -> adapter;
//   5. fork: both processes report the same Shared_Clean pages (the physical
//      pages are shared, only the PTE lists differ).
//
// Build: gcc -O2 -Wall -Wextra -std=c11 tests/pte_swap_demo.c -o pte_swap_demo
// Exit code 0 only if every check passes.

#define _GNU_SOURCE
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define PAGE 4096
#define NPAGES 1024        // 4 MiB base file
#define ADP_STRIDE 16      // adapter file = 16 pages
#define ADP_PAGES 64       // pages of the base remapped to the adapter

static int failures;

static void check(int cond, const char *what) {
    printf("%s %s\n", cond ? "PASS" : "FAIL", what);
    if (!cond) failures++;
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

static uint32_t xs(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return *s = x;
}

static void fill(uint8_t *p, size_t n, uint32_t seed) {
    for (size_t i = 0; i < n; i++) p[i] = (uint8_t)(xs(&seed) >> 24);
}

static uint32_t fnv(const uint8_t *p, size_t n) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; i++) h = (h ^ p[i]) * 16777619u;
    return h;
}

static long shared_clean_kb(void) {
    FILE *f = fopen("/proc/self/smaps_rollup", "r");
    if (!f) return -1;
    char line[256];
    long v = -1;
    while (fgets(line, sizeof(line), f))
        if (!strncmp(line, "Shared_Clean:", 13)) v = strtol(line + 13, NULL, 10);
    fclose(f);
    return v;
}

int main(void) {
    char base_path[] = "/tmp/pte_base_XXXXXX";
    char adp_path[] = "/tmp/pte_adp_XXXXXX";
    int fdb = mkstemp(base_path), fda = mkstemp(adp_path);
    if (fdb < 0 || fda < 0) { perror("mkstemp"); return 2; }

    const size_t bsize = (size_t)NPAGES * PAGE, asize = (size_t)ADP_STRIDE * PAGE;
    uint8_t *expect_base = malloc(bsize), *expect_adp = malloc(asize);
    fill(expect_base, bsize, 1);
    fill(expect_adp, asize, 2);
    if (write(fdb, expect_base, bsize) != (ssize_t)bsize) return 2;
    if (write(fda, expect_adp, asize) != (ssize_t)asize) return 2;
    fchmod(fdb, 0444); // the weight file is read-only: no byte can be modified

    uint8_t *disk_before = malloc(bsize);
    if (pread(fdb, disk_before, bsize, 0) != (ssize_t)bsize) return 2;
    uint32_t hash_before = fnv(disk_before, bsize);

    void *reserve = mmap(NULL, bsize, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (reserve == MAP_FAILED) { perror("mmap reserve"); return 2; }
    uint8_t *base = mmap(reserve, bsize, PROT_READ, MAP_SHARED | MAP_FIXED, fdb, 0);
    if (base != reserve) { perror("mmap base"); return 2; }

    // The adapter: remap ADP_PAGES pages of the base mapping onto the adapter file.
    int mapoff[ADP_PAGES];
    for (int k = 0; k < ADP_PAGES; k++) {
        int p = (k * 37) % NPAGES; // gcd(37, 1024) = 1 -> all distinct
        mapoff[k] = p;
        void *r = mmap(base + (size_t)p * PAGE, PAGE, PROT_READ, MAP_SHARED | MAP_FIXED, fda,
                       (off_t)(k % ADP_STRIDE) * PAGE);
        if (r == MAP_FAILED) { perror("mmap adapter"); return 2; }
    }
    printf("mapped: %zu MiB base (0444, shared) with %d adapter pages\n", bsize >> 20, ADP_PAGES);

    // Fault every page in, then verify the hybrid view.
    volatile uint64_t sink = 0;
    for (size_t p = 0; p < NPAGES; p++) sink += base[p * PAGE + ((size_t)p * 17) % PAGE];
    (void)sink;

    int ok = 1;
    for (size_t p = 0; p < NPAGES; p++) {
        const uint8_t *want = expect_base + p * PAGE;
        for (int k = 0; k < ADP_PAGES; k++)
            if ((size_t)mapoff[k] == p) { want = expect_adp + (size_t)(k % ADP_STRIDE) * PAGE; break; }
        if (memcmp(base + p * PAGE, want, PAGE) != 0) { ok = 0; printf("mismatch at page %zu\n", p); }
    }
    check(ok, "hybrid view: 64 adapter pages + 960 base pages are byte-exact");
    printf("Shared_Clean after mapping: %ld kB\n", shared_clean_kb());

    // Hot-switch: adapter -> base -> adapter on one page, timed.
    const int hp = mapoff[0];
    const int rounds = 1000;
    double t0 = now_ms();
    for (int i = 0; i < rounds; i++) {
        if (mmap(base + (size_t)hp * PAGE, PAGE, PROT_READ, MAP_SHARED | MAP_FIXED, fda, 0) == MAP_FAILED) return 2;
        if (mmap(base + (size_t)hp * PAGE, PAGE, PROT_READ, MAP_SHARED | MAP_FIXED, fdb, (off_t)hp * PAGE) == MAP_FAILED) return 2;
    }
    double t1 = now_ms();
    check(memcmp(base + (size_t)hp * PAGE, expect_base + (size_t)hp * PAGE, PAGE) == 0,
          "after hot-switching the page is back to the base content");
    printf("hot-switch: %.2f us per adapter->base->adapter cycle (%d rounds)\n",
           (t1 - t0) * 1e3 / rounds, rounds);

    // The backing file never changed.
    uint8_t *disk_after = malloc(bsize);
    if (pread(fdb, disk_after, bsize, 0) != (ssize_t)bsize) return 2;
    check(fnv(disk_after, bsize) == hash_before && memcmp(disk_after, disk_before, bsize) == 0,
          "the 0444 backing file is byte-identical before/after (0 weight bytes modified)");

    // Fork: the child sees the same shared physical pages.
    fflush(stdout);
    pid_t pid = fork();
    if (pid == 0) {
        printf("child  Shared_Clean: %ld kB\n", shared_clean_kb());
        fflush(stdout);
        _exit(0);
    }
    int status = 0;
    waitpid(pid, &status, 0);
    check(WIFEXITED(status) && WEXITSTATUS(status) == 0, "child process exits cleanly");
    printf("parent Shared_Clean: %ld kB\n", shared_clean_kb());

    munmap(base, bsize);
    close(fdb);
    close(fda);
    unlink(base_path);
    unlink(adp_path);
    printf("%s: %d failure(s)\n", failures ? "FAILED" : "ALL PASS", failures);
    return failures ? 1 : 0;
}
