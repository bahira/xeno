# Scale reserves closure - bitbucket 100M / giga buckets (CI run 50673392027)

Dispatch workflow `scale-reserves.yml` (commit 00a76d8, env overrides XPV4_BB_N /
XPV4_GIGA_NB on `--scale`), run **50673392027**, ubuntu-latest, DONE in 55.20 s,
failures=0, EXIT=0. Raw log artifact `scale-reserves-log`.

## Results (verbatim lines)

```
[1/4] XENO-100M-BITBUCKET (64-bit bipolar, 8 B/vec, N=100663296)...
      mem=972.00 MiB | build=5371.0 ms | query=6.03 ms vs BF=45603.3 ms (7564.1x)
      | ck=12288/6291456 (0.20%) | m_err=1.01e-06 | logZ_err=6.93e-07
[2/4] XENO-GIGA-1B (1-byte residual lattice, NB=65536, N=67108864)...
      code_bytes=64.00 MiB (1 B/vec) | query=6.558 ms vs BF=2054.8 ms (313.3x)
      | bkt=1/65536 | exp_saved=67108618 | m_err=0.00e+00 | logZ_err=0.00e+00
[3/4] 18Q E_min err 0.00e+00 logZ err 5.96e-07; 36Q pruned 99.9999% 106.0 ms
      logZ_err_bound 7.301e-01; PartC 24Q logZ err 4.26e-14 bound 0.0e+00 pairs all
```

## Verdict per reserve

- Bitbucket scale reserve (100.66M never re-run in repo): **CLOSED as feasible** -
  N=100 663 296 runs in CI, query 6.03 ms, 7564.1x vs the in-test scalar-C brute
  (baseline named: scalar C, machine/runner-dependent; the 3863x audit / 454.6x
  local / 7564x CI spread is baseline+runner, ratios not comparable across hosts).
  **Exactness caveat**: m_err 1.01e-06 / logZ_err 6.93e-07 at this config vs the
  paper's p.2 claim m_err=0.00 / logZ_err=1.42e-14 - within the test's CHECK
  tolerance (merr<1e-3, zerr<1e-4, failures=0) but NOT bit-reproducing the paper
  zero at 100M with this query config. Bundle brief must carry the measured
  numbers, not the paper's zeros, or re-run the paper's anchor config before
  claiming exactness at 100M.
- GIGA bucket-scale reserve: **CLOSED at NB=65536 (paper bucket count), N=67 108 864
  (repo BKT_SZ=1024, not the paper's 1.074B/16384-per-bucket)** - bit-exact:
  m_err 0.00e+00, logZ_err 0.00e+00, bkt=1/65536 opened, exp_saved=67 108 618 of
  N. The 1.074B paper scale itself remains un-re-run (memory 1 GiB codes fits a
  runner; generation/query cost extrapolates linearly, not verified).
- Ratio-honesty reserve (0.09x vs brute vectorized ~11x): still open - the
  in-test BF baseline is scalar C; a paired vectorized-AVX2 brute bench on the
  same runner is the remaining job before publishing any speed ratio.

Status: reserves partially closed; paper-exactness at 100M bitbucket NOT
reproduced at this config (within tolerance only) - upload brief to carry
measured numbers.
