# Omni-Bridge — Top 26 to 50 Precursor Must-Haves (Implementation & Readiness Plan)

## Scope (Top 26-50)
26. Predictive queue congestion forecasting from rolling job velocity
27. Automatic workflow dispatch fallback on 404/422 errors
28. Adaptive concurrency governor tuned for low-resource clients & API limits
29. Semantic log error clustering across Bridge_Outputs
30. Artifact retention & rotation budgeter
31. Cross-repo release & milestone gatekeeper
32. Automated numerical parity regression bisector
33. Deterministic state transition receipts
34. Zero-copy tail log slicing for large runner outputs
35. Multi-agent fan-out / fan-in concurrency budget cap
36. Autonomous goal-to-DAG subgraph planner
37. Hardware-aware runner routing hints (CPU/AVX2 vs GPU)
38. Backward-compatible schema evolution for Queue & Backlog
39. Continuous reliability SLA score (success rate, median latency, recovery)
40. End-to-end closed-loop audit trail (intent -> Queue -> Bridge_Outputs -> Tasks)
41. Duration drift anomaly detector vs baseline
42. Burst event deduplication within short time windows
43. Lightweight pre-warming for high-frequency repo reads
44. Explicit offline / cached degraded-mode telemetry markers
45. Clean Markdown activity digest exporter
46. Commit-to-issue (#num) and milestone correlation
47. Session power-saving & idle throttling profile
48. Deferred local note/task sync queue
49. Startup schema, dependency & status integrity self-check
50. Bounded continuous improvement loop with per-step verification

## Execution Guardrails
- Append-only Queue rows with empty J:O on PENDING jobs.
- Use "silent": true for batch operations.
- Preserve single doPost(e) entrypoint and stable Apps Script /exec deployment URL.
- Never expose secrets or internal Workspace/Drive IDs in outputs.
