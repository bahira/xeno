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

## Status

**MEASURED - run 50661402316 (xvm-b243, same runner, window 8 MiB sweep, PPL
identical 5162.3181 everywhere)**

| Policy | Wall | vs FIFO |
|---|---|---|
| FIFO window 8 (sweep-8) | 16.81 s | 1.00x |
| LFU `XENO_OS_HOTSET=1` | 31.90 s | 1.90x (regression confirmed) |
| aging-LFU `XENO_OS_HOTSET=2` gamma 0.85 | 17.39 s | 1.03x |
| THP / blk neighbours (drift band) | 16.98 / 17.01 s | ~1.01x |

aging-LFU removes the LFU regression (0.55x of LFU) at +3.4% over FIFO on this
runner; PPL bit-identical. Done criterion was wall <= FIFO: not met strictly
(+0.58 s, inside/above the later drift band 16.98-17.01). A rerun
(workflow_dispatch, same commit) is in flight to separate the +3.4% from runner
drift before the verdict. Raw log: `docs/goal/M3-xvm-aging-lfu-run-50661402316.txt`.

Note: the library leaves `pow` undefined for the dynamic linker; the build now
links `-lm` (commit 25d4554) so the preload always resolves.
