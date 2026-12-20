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

**PENDING CI** — code compiles clean (`gcc -O2 -mavx2 -mbmi2 -mfma -fopenmp -shared
-fPIC osfs/libxenofs.c -ldl`, rc 0, no warnings). New sweep block
`sweep-hot2.txt` added to the window sweep step. Note: the library leaves `pow`
undefined for the dynamic linker (no `-lm` on the preload build line), which resolves
against the host's libm; `llama-perplexity` links libm, so the preload loads.
