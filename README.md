# XENO × SuperSpear (v0.9.1)

Bit-exact lossless BF16 compression, in-register SIMD inference, and exact hierarchical pruning (`memcmp == 0`).

## Repository & Ecosystem
- Repository: https://github.com/bahira/xeno (renamed from `bahira/xeno-2765`)
- Language & Compiler: https://github.com/bahira/xeno-lang
- Symbolic Kernels & MCP: https://github.com/bahira/superspear
- Hugging Face Weights: https://huggingface.co/ichibanm/Qwen4-35B-A3B-XENO (33/33 shards)
- Sponsor & Services: https://ko-fi.com/bahira

## Core Capabilities
- **Lossless BF16 Storage & Streaming**: ~66.3%–66.4% storage footprint with `memcmp == 0` round-trip verification.
- **Zero-Materialization SIMD & GEMV**: Fused AVX2 / C99 / CUDA kernels avoiding full-buffer decompression materialization.
- **XPv4 Exact Pruning**: Dual-bound pruning across large token/vector sets.

## Quick Verification & Support
Run `bash bench_repro.sh` or inspect `.github/workflows/ci.yml` for reproducible checks.
For custom integration audits or open-source sponsorship, visit https://ko-fi.com/bahira.
