/* xeno_win_trim.c - Native C99 Windows RAM Inspector & Safe Idle Trimmer.
 *
 * Dry-run by default. Refuses system/critical/WSL processes and protects the
 * foreground window PID plus its own PID. Trimmed pages are moved to Windows
 * Memory Compression / Standby / Pagefile (no physical RAM is fabricated).
 *
 * Build (MinGW): gcc -std=c99 -O2 -Wall -Wextra -Werror tools/win/xeno_win_trim.c -o xeno_win_trim.exe -lpsapi
 * Build (MSVC):  cl /O2 /W4 tools/win/xeno_win_trim.c psapi.lib user32.lib
 *
 * SPDX-License-Identifier: MIT
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#  include <psapi.h>
#  include <tlhelp32.h>
#endif

#define XWT_MAX_NAME 128
#define XWT_MAX_TARGETS 64

static const char *const kDenylist[] = {
    "System",
    "Registry",
    "smss.exe",
    "csrss.exe",
    "wininit.exe",
    "services.exe",
    "lsass.exe",
    "svchost.exe",
    "dwm.exe",
    "explorer.exe",
    "MsMpEng.exe",
    "SecurityHealthService.exe",
    "Memory Compression",
    "Vmmem",
    "VmmemWSL",
    "xeno_win_trim.exe",
    NULL
};

static const char *const kDefaultAllowlist[] = {
    "chrome.exe",
    "msedge.exe",
    "firefox.exe",
    "brave.exe",
    "Code.exe",
    "Cursor.exe",
    "Antigravity.exe",
    "Teams.exe",
    "ms-teams.exe",
    "Discord.exe",
    "Slack.exe",
    "Spotify.exe",
    "Notion.exe",
    "Obsidian.exe",
    "electron.exe",
    NULL
};

static int xwt_lower(int c) {
    return (c >= 'A' && c <= 'Z') ? (c - 'A' + 'a') : c;
}

static int xwt_stricmp(const char *a, const char *b) {
    while (*a && *b) {
        int da = xwt_lower((unsigned char)*a);
        int db = xwt_lower((unsigned char)*b);
        if (da != db) return da - db;
        a++;
        b++;
    }
    return xwt_lower((unsigned char)*a) - xwt_lower((unsigned char)*b);
}

static int xwt_in_list(const char *name, const char *const *list) {
    size_t i;
    if (!name || !list) return 0;
    for (i = 0; list[i] != NULL; i++) {
        if (xwt_stricmp(name, list[i]) == 0) return 1;
    }
    return 0;
}

static size_t xwt_parse_csv_targets(const char *csv, char out[XWT_MAX_TARGETS][XWT_MAX_NAME]) {
    size_t count = 0;
    const char *p = csv;
    if (!csv || !csv[0]) return 0;
    while (*p && count < XWT_MAX_TARGETS) {
        const char *start;
        const char *end;
        size_t len;
        while (*p == ' ' || *p == '\t' || *p == ',') p++;
        if (!*p) break;
        start = p;
        while (*p && *p != ',') p++;
        end = p;
        while (end > start && (end[-1] == ' ' || end[-1] == '\t')) end--;
        len = (size_t)(end - start);
        if (len > 0) {
            if (len >= XWT_MAX_NAME) len = XWT_MAX_NAME - 1u;
            memcpy(out[count], start, len);
            out[count][len] = '\0';
            count++;
        }
    }
    return count;
}

static int xwt_in_custom_targets(const char *name, const char targets[XWT_MAX_TARGETS][XWT_MAX_NAME], size_t n) {
    size_t i;
    for (i = 0; i < n; i++) {
        if (xwt_stricmp(name, targets[i]) == 0) return 1;
    }
    return 0;
}

static int xwt_should_trim(const char *name,
                           uint32_t pid,
                           uint32_t self_pid,
                           uint32_t fg_pid,
                           uint64_t ws_bytes,
                           uint64_t min_bytes,
                           const char custom[XWT_MAX_TARGETS][XWT_MAX_NAME],
                           size_t n_custom) {
    if (!name || !name[0]) return 0;
    if (pid == 0 || pid == 4 || pid == self_pid || pid == fg_pid) return 0;
    if (xwt_in_list(name, kDenylist)) return 0;
    if (ws_bytes < min_bytes) return 0;
    if (n_custom > 0) return xwt_in_custom_targets(name, custom, n_custom);
    return xwt_in_list(name, kDefaultAllowlist);
}

typedef struct XwtGroup {
    char name[XWT_MAX_NAME];
    uint64_t ws_bytes;
    uint64_t priv_bytes;
    uint32_t count;
} XwtGroup;

static int xwt_group_add(XwtGroup **groups, size_t *count, size_t *cap,
                         const char *name, uint64_t ws_bytes, uint64_t priv_bytes) {
    size_t i;
    for (i = 0; i < *count; i++) {
        if (xwt_stricmp((*groups)[i].name, name) == 0) {
            (*groups)[i].ws_bytes += ws_bytes;
            (*groups)[i].priv_bytes += priv_bytes;
            (*groups)[i].count++;
            return 0;
        }
    }
    if (*count == *cap) {
        size_t ncap = (*cap) ? (*cap) * 2u : 64u;
        XwtGroup *ng = (XwtGroup *)realloc(*groups, ncap * sizeof(*ng));
        if (!ng) return -1;
        *groups = ng;
        *cap = ncap;
    }
    snprintf((*groups)[*count].name, sizeof((*groups)[*count].name), "%s", name);
    (*groups)[*count].ws_bytes = ws_bytes;
    (*groups)[*count].priv_bytes = priv_bytes;
    (*groups)[*count].count = 1u;
    (*count)++;
    return 0;
}

static int xwt_group_cmp_desc(const void *pa, const void *pb) {
    const XwtGroup *a = (const XwtGroup *)pa;
    const XwtGroup *b = (const XwtGroup *)pb;
    if (b->ws_bytes > a->ws_bytes) return 1;
    if (b->ws_bytes < a->ws_bytes) return -1;
    return xwt_stricmp(a->name, b->name);
}

static int xwt_self_test(void) {
    char custom[XWT_MAX_TARGETS][XWT_MAX_NAME];
    size_t n_custom;
    XwtGroup *groups = NULL;
    size_t gcount = 0, gcap = 0;
    uint64_t mb = 1024ULL * 1024ULL;
    int checks = 0;
    int fails = 0;

    n_custom = xwt_parse_csv_targets("svchost.exe, chrome.exe , MyApp.exe", custom);
    checks++;
    if (n_custom != 3u) fails++;

    /* Denylist always overrides custom targets. */
    checks++;
    if (xwt_should_trim("svchost.exe", 500, 999, 100, 500 * mb, 150 * mb, custom, n_custom) != 0) fails++;
    checks++;
    if (xwt_should_trim("VmmemWSL", 501, 999, 100, 4096 * mb, 150 * mb, NULL, 0) != 0) fails++;
    checks++;
    if (xwt_should_trim("Memory Compression", 502, 999, 100, 2048 * mb, 150 * mb, NULL, 0) != 0) fails++;

    /* Foreground and self PIDs protected. */
    checks++;
    if (xwt_should_trim("CHROME.EXE", 1234, 999, 1234, 800 * mb, 150 * mb, NULL, 0) != 0) fails++;
    checks++;
    if (xwt_should_trim("chrome.exe", 999, 999, 1234, 800 * mb, 150 * mb, NULL, 0) != 0) fails++;

    /* Below threshold skipped. */
    checks++;
    if (xwt_should_trim("chrome.exe", 2000, 999, 1234, 149 * mb, 150 * mb, NULL, 0) != 0) fails++;

    /* Eligible allowlist and custom match (case-insensitive). */
    checks++;
    if (xwt_should_trim("CHROME.EXE", 2001, 999, 1234, 300 * mb, 150 * mb, NULL, 0) != 1) fails++;
    checks++;
    if (xwt_should_trim("myapp.exe", 2002, 999, 1234, 250 * mb, 150 * mb, custom, n_custom) != 1) fails++;
    checks++;
    if (xwt_should_trim("unknown.exe", 2003, 999, 1234, 900 * mb, 150 * mb, NULL, 0) != 0) fails++;

    /* Grouped aggregation & descending sort. */
    xwt_group_add(&groups, &gcount, &gcap, "chrome.exe", 300 * mb, 200 * mb);
    xwt_group_add(&groups, &gcount, &gcap, "CHROME.EXE", 500 * mb, 400 * mb);
    xwt_group_add(&groups, &gcount, &gcap, "Code.exe", 400 * mb, 350 * mb);
    if (gcount > 1u) qsort(groups, gcount, sizeof(groups[0]), xwt_group_cmp_desc);
    checks++;
    if (gcount != 2u || xwt_stricmp(groups[0].name, "chrome.exe") != 0 ||
        groups[0].count != 2u || groups[0].ws_bytes != 800 * mb) fails++;
    free(groups);

    printf("[xeno_win_trim self-test] checks=%d fails=%d\n", checks, fails);
    return fails == 0 ? 0 : 1;
}

#ifdef _WIN32
static void xwt_print_mem_status(void) {
    MEMORYSTATUSEX ms;
    memset(&ms, 0, sizeof(ms));
    ms.dwLength = sizeof(ms);
    if (!GlobalMemoryStatusEx(&ms)) return;
    printf("RAM:      %llu / %llu MiB used (%lu%% load) | avail %llu MiB\n",
           (unsigned long long)((ms.ullTotalPhys - ms.ullAvailPhys) / (1024ULL * 1024ULL)),
           (unsigned long long)(ms.ullTotalPhys / (1024ULL * 1024ULL)),
           (unsigned long)ms.dwMemoryLoad,
           (unsigned long long)(ms.ullAvailPhys / (1024ULL * 1024ULL)));
    printf("PageFile: %llu / %llu MiB commit | avail %llu MiB\n",
           (unsigned long long)((ms.ullTotalPageFile - ms.ullAvailPageFile) / (1024ULL * 1024ULL)),
           (unsigned long long)(ms.ullTotalPageFile / (1024ULL * 1024ULL)),
           (unsigned long long)(ms.ullAvailPageFile / (1024ULL * 1024ULL)));
}

static int xwt_cmd_list(void) {
    HANDLE snap;
    PROCESSENTRY32 pe;
    XwtGroup *groups = NULL;
    size_t gcount = 0, gcap = 0, i, limit;

    xwt_print_mem_status();
    snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (snap == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "CreateToolhelp32Snapshot failed\n");
        return 1;
    }
    memset(&pe, 0, sizeof(pe));
    pe.dwSize = sizeof(pe);
    if (Process32First(snap, &pe)) {
        do {
            HANDLE hp = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ, FALSE, pe.th32ProcessID);
            uint64_t ws = 0, priv = 0;
            if (hp) {
                PROCESS_MEMORY_COUNTERS pmc;
                memset(&pmc, 0, sizeof(pmc));
                pmc.cb = sizeof(pmc);
                if (GetProcessMemoryInfo(hp, &pmc, sizeof(pmc))) {
                    ws = (uint64_t)pmc.WorkingSetSize;
                    priv = (uint64_t)pmc.PagefileUsage;
                }
                CloseHandle(hp);
            }
            if (ws > 0) xwt_group_add(&groups, &gcount, &gcap, pe.szExeFile, ws, priv);
        } while (Process32Next(snap, &pe));
    }
    CloseHandle(snap);
    if (gcount > 1u) qsort(groups, gcount, sizeof(groups[0]), xwt_group_cmp_desc);

    printf("\n%-28s %6s %10s %10s\n", "Process", "Procs", "WS (MiB)", "Priv (MiB)");
    printf("----------------------------------------------------------\n");
    limit = gcount < 15u ? gcount : 15u;
    for (i = 0; i < limit; i++) {
        printf("%-28s %6u %10llu %10llu\n",
               groups[i].name,
               (unsigned)groups[i].count,
               (unsigned long long)(groups[i].ws_bytes / (1024ULL * 1024ULL)),
               (unsigned long long)(groups[i].priv_bytes / (1024ULL * 1024ULL)));
    }
    free(groups);
    return 0;
}

static int xwt_trim_once(int apply, uint64_t min_mb,
                         const char custom[XWT_MAX_TARGETS][XWT_MAX_NAME], size_t n_custom) {
    DWORD self_pid = GetCurrentProcessId();
    DWORD fg_pid = 0;
    HWND fg = GetForegroundWindow();
    HANDLE snap;
    PROCESSENTRY32 pe;
    uint64_t min_bytes = min_mb * 1024ULL * 1024ULL;
    uint64_t total_before = 0, total_after = 0;
    unsigned matched = 0, trimmed = 0;

    if (fg) GetWindowThreadProcessId(fg, &fg_pid);
    printf("[%s] min=%llu MiB | self_pid=%lu | fg_pid=%lu\n",
           apply ? "APPLY" : "DRY-RUN",
           (unsigned long long)min_mb,
           (unsigned long)self_pid,
           (unsigned long)fg_pid);

    snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (snap == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "CreateToolhelp32Snapshot failed\n");
        return 1;
    }
    memset(&pe, 0, sizeof(pe));
    pe.dwSize = sizeof(pe);
    if (Process32First(snap, &pe)) {
        do {
            DWORD access = PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ | (apply ? PROCESS_SET_QUOTA : 0);
            HANDLE hp = OpenProcess(access, FALSE, pe.th32ProcessID);
            PROCESS_MEMORY_COUNTERS pmc;
            uint64_t before = 0, after = 0;
            if (!hp) continue;
            memset(&pmc, 0, sizeof(pmc));
            pmc.cb = sizeof(pmc);
            if (GetProcessMemoryInfo(hp, &pmc, sizeof(pmc))) {
                before = (uint64_t)pmc.WorkingSetSize;
                if (xwt_should_trim(pe.szExeFile, pe.th32ProcessID, self_pid, fg_pid,
                                    before, min_bytes, custom, n_custom)) {
                    matched++;
                    total_before += before;
                    if (apply) {
                        if (SetProcessWorkingSetSizeEx(hp, (SIZE_T)-1, (SIZE_T)-1, 0)) {
                            memset(&pmc, 0, sizeof(pmc));
                            pmc.cb = sizeof(pmc);
                            if (GetProcessMemoryInfo(hp, &pmc, sizeof(pmc))) after = (uint64_t)pmc.WorkingSetSize;
                            else after = before;
                            trimmed++;
                            total_after += after;
                            printf("  TRIM %-24s pid=%-6lu %6llu -> %6llu MiB (delta %lld MiB)\n",
                                   pe.szExeFile, (unsigned long)pe.th32ProcessID,
                                   (unsigned long long)(before / (1024ULL * 1024ULL)),
                                   (unsigned long long)(after / (1024ULL * 1024ULL)),
                                   (long long)((int64_t)(after / (1024ULL * 1024ULL)) - (int64_t)(before / (1024ULL * 1024ULL))));
                        }
                    } else {
                        total_after += before;
                        printf("  CAND %-24s pid=%-6lu %6llu MiB\n",
                               pe.szExeFile, (unsigned long)pe.th32ProcessID,
                               (unsigned long long)(before / (1024ULL * 1024ULL)));
                    }
                }
            }
            CloseHandle(hp);
        } while (Process32Next(snap, &pe));
    }
    CloseHandle(snap);

    if (apply) {
        printf("Summary: trimmed %u/%u processes | WS %llu -> %llu MiB (delta %lld MiB)\n",
               trimmed, matched,
               (unsigned long long)(total_before / (1024ULL * 1024ULL)),
               (unsigned long long)(total_after / (1024ULL * 1024ULL)),
               (long long)((int64_t)(total_after / (1024ULL * 1024ULL)) - (int64_t)(total_before / (1024ULL * 1024ULL))));
    } else {
        printf("Summary: %u candidate processes (%llu MiB WS). Re-run with --apply to trim.\n",
               matched, (unsigned long long)(total_before / (1024ULL * 1024ULL)));
    }
    printf("Note: trimmed pages move to Windows Memory Compression / Standby / Pagefile.\n");
    return 0;
}
#endif /* _WIN32 */

static void xwt_usage(void) {
    printf("Usage:\n"
           "  xeno_win_trim --self-test\n"
           "  xeno_win_trim --list\n"
           "  xeno_win_trim --trim [--apply] [--min-mb N] [--targets csv] [--watch SEC]\n");
}

int main(int argc, char **argv) {
    int i;
    int do_list = 0;
    int do_trim = 0;
    int apply = 0;
    uint64_t min_mb = 150u;
    int watch_sec = 0;
    char custom[XWT_MAX_TARGETS][XWT_MAX_NAME];
    size_t n_custom = 0;

    if (argc < 2) {
        xwt_usage();
        return 1;
    }
    for (i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--self-test") == 0) {
            return xwt_self_test();
        } else if (strcmp(argv[i], "--list") == 0) {
            do_list = 1;
        } else if (strcmp(argv[i], "--trim") == 0) {
            do_trim = 1;
        } else if (strcmp(argv[i], "--apply") == 0) {
            apply = 1;
        } else if (strcmp(argv[i], "--min-mb") == 0 && i + 1 < argc) {
            long v = strtol(argv[++i], NULL, 10);
            if (v >= 16) min_mb = (uint64_t)v;
        } else if (strcmp(argv[i], "--targets") == 0 && i + 1 < argc) {
            n_custom = xwt_parse_csv_targets(argv[++i], custom);
        } else if (strcmp(argv[i], "--watch") == 0 && i + 1 < argc) {
            long v = strtol(argv[++i], NULL, 10);
            watch_sec = (v < 30) ? 30 : (int)v;
        } else {
            xwt_usage();
            return 1;
        }
    }

#ifdef _WIN32
    if (do_list) return xwt_cmd_list();
    if (do_trim) {
        if (watch_sec > 0) {
            for (;;) {
                xwt_trim_once(apply, min_mb, custom, n_custom);
                Sleep((DWORD)watch_sec * 1000u);
            }
        }
        return xwt_trim_once(apply, min_mb, custom, n_custom);
    }
#else
    if (do_list || do_trim) {
        (void)apply; (void)min_mb; (void)watch_sec; (void)n_custom; (void)custom;
        fprintf(stderr, "--list and --trim are Windows-only; use --self-test on Linux.\n");
        return 1;
    }
#endif
    xwt_usage();
    return 1;
}
