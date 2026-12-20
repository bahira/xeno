# M3 — XVM hot-set aging-LFU (GitHub #90)

## What changed

`osfs/libxenofs.c`, lazy VFS hot-set eviction:

- `entry_t` gains `uint64_t *luse` (last-use epoch per unit) and `uint64_t epoch`
  (entry access clock).
- `unit_make_resident` allocates `fcnt` and (for `XENO_OS_HOTSET=2`) `luse` on first
  use, refreshes `luse[u] = ++epoch` on every call (hits included), and still counts
  `fcnt[u]++` on misses only.
- `evict_excess` with `XENO_OS_HOTSET=2` picks the resident, unpinned unit with the
  smallest score and swaps it into the ring head before `unit_evict`, same as the
  LFU branch. `XENO_OS_HOTSET=1` is unchanged (plain LFU); if `luse` is missing it
  falls back to LFU, and with no counters at all to FIFO.
- `XENO_OS_HOT_GAMMA` is parsed once with `strtod`; values `<= 0` or `> 1` (NaN
  included) fall back to 0.85.

## Score

```
score(u) = fcnt[u] * gamma ^ (epoch - luse[u])
```

Evict the smallest score; ties keep the oldest ring slot. Old-but-hot units decay
out of the hot set instead of staying pinned forever, which is what broke plain LFU.

## Env knobs

| Variable | Values | Default |
|---|---|---|
| `XENO_OS_HOTSET` | 0 = FIFO, 1 = LFU, 2 = aging-LFU | 0 |
| `XENO_OS_HOT_GAMMA` | decay factor in `(0, 1]` | 0.85 |

## Baseline (window 8 MiB, same runner)

| Policy | Wall |
|---|---|
| FIFO | 30.53 s |
| LFU (`XENO_OS_HOTSET=1`) | 52.61 s (1.72x regression) |

Source: run 50637287835, recorded in `docs/SPEED_REPORT_2026-12-20.md` and PLAN.md.
LFU regressed because old hot units are never unpinned.

## Done criterion (PLAN M3)

One `xvm-b243.yml` run at window 8 MiB with `XENO_OS_HOTSET=2`:

- PPL identical to the FIFO run,
- wall <= FIFO baseline (30.53 s) and << LFU (52.61 s).

Otherwise the negative result is recorded and the lever is dropped.

## Status - verdict after rerun 50662925830 (same commit, dispatch)

Two paired sweeps on two runner instances, window 8 MiB, PPL identical
5162.3181 everywhere incl. HOTSET=2 (bit-identical, same file/order):

| Policy | run 50661402316 | run 50662925830 |
|---|---|---|
| FIFO window 8 | 16.81 s | 17.38 s |
| LFU `XENO_OS_HOTSET=1` | 31.90 s (1.90x) | 32.22 s (1.85x) |
| aging-LFU `XENO_OS_HOTSET=2` g=0.85 | 17.39 s (1.03x) | 17.49 s (1.006x) |
| drift band later in run (THP/blk) | 16.98 / 17.01 s | 17.21 / 17.16 s |

- aging-LFU removes the LFU regression: 0.55x / 0.54x of LFU wall in the two
  runs, at +3.4% / +0.6% over the same-run FIFO. PPL bit-identical both runs.
- Done criterion wall <= FIFO: NOT met strictly (+0.58 s / +0.11 s), but the
  second run puts aging inside the run's own drift band (later blocks 16.42-17.21
  s span more than the aging delta). Verdict: robustness win (hot-set eviction no
  longer catastrophic), no speed win; `XENO_OS_HOTSET=2` stays env-gated, default
  off, FIFO unchanged.
- LFU baseline itself reproduced (31.90 / 32.22 s) after the echo-line fix and
  `-lm` (commit 25d4554).

Raw logs: `docs/goal/M3-xvm-aging-lfu-run-50661402316.txt` (run 1),
`docs/goal/M3-xvm-aging-lfu-run-50662925830.txt` (rerun).

Note: the library leaves `pow` undefined for the dynamic linker; the build links
`-lm` so the preload always resolves.
