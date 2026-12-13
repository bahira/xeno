# Omni-Bridge — Top 11 to 25 Must-Haves (Implementation & Readiness Plan)

## Scope (Top 11-25)
11. DAG critical-path estimator across Depends_On chains
12. Dependency cycle detector prior to dispatch
13. Per-repo error/timeout budget tracker
14. KV_SUMMARY log triage router
15. Zenodo DOI readiness checker (metadata & artifacts)
16. Adaptive polling cadence based on active job velocity
17. Stale PENDING / TRIGGERED watchdog detector
18. Inputs_JSON syntax & field pre-validator
19. Telegram inline retry action support
20. Multi-repo manifest consistency checker
21. Benchmark metric delta extractor (GB/s, ms, rel_err)
22. Flaky runner/timing detector
23. Local pulse bridge (localStorage / BroadcastChannel)
24. Structured incident digest formatter
25. Priority lane tagging (fast-lane vs batch)

## Execution & Low-Resource Guardrails
- Keep Queue rows append-only with empty J:O on PENDING jobs.
- Use "silent": true for batch operations to avoid notification noise.
- Preserve single doPost(e) entrypoint and stable Apps Script deployment URL.
- Never expose secrets or internal IDs in outputs.
