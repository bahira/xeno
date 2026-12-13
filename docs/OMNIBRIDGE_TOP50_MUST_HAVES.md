# Omni-Bridge — Top 10 / Top 25 / Top 50 Precursor Must-Haves

## Machine & Platform Constraints
- Low-end client browser/PC: cap DOM updates, use ring buffers, avoid heavy layout thrash, keep 100dvh mobile drawers collapsed by default.
- Google Apps Script & Sheets: respect execution time limits, single doPost(e) entrypoint, stable /exec URL, silent batching ("silent": true) to avoid alert spam, backoff on 429/502/503, propagate BLOCKED on failed Depends_On parents.
- GitHub API & Actions: respect rate limits, use ETag/Last-Modified caching, handle 404/422 workflow dispatch errors cleanly.

## Top 10 Quick-Win Must-Haves (Priority 1)
1. Silent batch queuing ("silent": true) & sequential Job_ID guard
2. Upstream failure propagation (BLOCKED on failed Depends_On) & jittered retry on 429/502/503
3. Bridge_Outputs Drive artifact correlator (*_gh_api.json, *_output.log)
4. Compact text/JSON telemetry summary (low-memory, no heavy browser tabs)
5. Fast-path synchronous gh_api execution vs CI runner dispatch split
6. Unified doPost(e) webhook + Telegram command routing (/status, /audit, /retry, /run)
7. Automated weekly/periodic DONE row archiving to Archive tab
8. Normalized error classifier (404_NOT_FOUND, 422_DISPATCH, TIMEOUT_RUNNER, PARITY_FAIL)
9. Google Tasks triage sync for failed/blocked/high-priority bridge items
10. Zero internal ID leakage in user-facing responses

## Top 11-25 Innovative Must-Haves (Priority 2)
11-15: DAG critical-path estimator, dependency cycle detector, per-repo error rate budget, auto-triage router from KV_SUMMARY logs, Zenodo DOI readiness checker.
16-20: Smart polling cadence based on recent job velocity, stale PENDING watchdog, payload size/JSON syntax pre-validator, Telegram inline retry keyboard, multi-repo manifest sync.
21-25: Benchmark metric delta extractor (GB/s, ms, rel_err), flaky-test detector, cross-tab/localStorage pulse bridge, structured incident digest, priority lane tagging.

## Top 26-50 Precursor Must-Haves (Priority 3)
26-35: Predictive queue congestion forecasting, self-healing workflow dispatch fallback, adaptive concurrency governor, semantic log clustering, artifact retention budgeter.
36-45: Cross-repo release & milestone gatekeeper, automated parity regression bisector, deterministic replay receipts, zero-copy log streaming slices, multi-agent fan-out/fan-in budget cap.
46-50: Autonomous goal-to-DAG planner, hardware-aware runner routing hints, drift-immune schema evolution, continuous reliability SLA score, end-to-end closed-loop audit trail.
