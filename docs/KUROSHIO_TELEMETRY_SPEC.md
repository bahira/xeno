# Kuroshio Telemetry — Bahira GitHub Observatory

## Identity & Architecture
- Name: Kuroshio Telemetry
- Target Account: bahira (public GitHub API: /users/bahira/events & /users/bahira/repos)
- Visual Direction: Japanese cyberpunk sentinel UI (cyan #00f5ff, magenta #ff2a85, amber #ffb800) with performance governor and 100dvh mobile layout
- Cache & Resilience: ETag / Last-Modified + localStorage + IndexedDB, normalized error codes, jittered backoff
- Interactive 3D & Telemetry: Three.js orbital constellation, event beams/beacons/shockwaves, time-scrubber, filters, self-tests
