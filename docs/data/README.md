# docs/data - the claims manifest

Every headline number in `README.md` / `CHANGELOG.md` must trace to a file in this
directory (SSS-D3, Top 25 #20). A `claims_*.json` file is a dated manifest:

```json
{
  "date": "2026-12-18",
  "machine": "Intel Core i7-7660U, 4 vCPU, Windows",
  "commit": "b8b062a",
  "entries": [
    {
      "metric": "cli_text_ratio_readme",
      "value": 2.37,
      "unit": "x",
      "command": "bin/xeno.exe t README.md",
      "output": "aller-retour : OK bit-exact | dec 3.9 MiB/s | ratio 2.37x",
      "expected_range": [2.0, 2.8]
    }
  ]
}
```

Rules:

- `command` + `output` are the raw evidence (paste the real line, never retype a number).
- `expected_range` is the regression tripwire, not a target: it must contain the
  measured value with room for machine noise. If a re-run leaves the range, either
  the machine changed or the codec regressed - decide which before widening it.
- `tests/test_bench_regression.py` checks every manifest (schema, range, unique
  metric names) and runs in CI.

Noisy micro-benchmarks (tok/s on a shared machine) get wide ranges on purpose; the
stable claims (bit-exact ratios, PPL factors) stay tight.
