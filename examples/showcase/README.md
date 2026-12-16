# XENO Real-World Showcase Demos (`examples/showcase/`)

Three self-contained, immediately runnable demos showcasing production use cases powered by XENO-2765 (pure NumPy + `xeno_py`, runs in < 1 s on any CPU — no GPU or multi-GB model download required):

| Demo | Real-World Problem Solved | Command |
|---|---|---|
| [**01 — Zero-Rebuild Private RAG**](01_zero_rebuild_private_rag.py) | Search an encrypted vector server without exposing raw queries (`FWHT`), rotate encryption keys (`seed_1 → seed_2 → seed_3`) with **0 disk rewrites**, and upgrade embedders (`64D → 128D`) with **0 index rebuild** (`.plato` Adjoint Plato's Key). | `python examples/showcase/01_zero_rebuild_private_rag.py` |
| [**02 — Tamper-Proof BF16 Vault**](02_tamperproof_checkpoint_vault.py) | Pack BF16 model shards into one **Dual-Tier `XENO-TFQ`** container (fast 4-bit progressive preview + lossless `memcmp == 0` restoration) guarded by a **Merkle SHA-256 + Freivalds `F_{2^61-1}`** ledger that rejects any 1-bit tamper. | `python examples/showcase/02_tamperproof_checkpoint_vault.py` |
| [**03 — Fixed-RAM MoE & KV Bridge**](03_fixed_ram_moe_and_kv_bridge.py) | Stream compressed BF16 MoE experts inside a strict fixed-RAM LRU budget with async prefetch (`memcmp == 0`), and hand off frozen KV caches across different model dimensions (`A → B`) with **0 re-prefill**. | `python examples/showcase/03_fixed_ram_moe_and_kv_bridge.py` |

For real-model Tesla T4 GPU & CI benchmarks backing these primitives, see [`docs/data/t4_v1_finalizer_2026-12-16.json`](../../docs/data/t4_v1_finalizer_2026-12-16.json) and [`docs/PLAN_FRONTIER_WAVE2.md`](../../docs/PLAN_FRONTIER_WAVE2.md).
