#!/usr/bin/env bash
set -euo pipefail

# DGX Spark (GB10 sm_121a) test runner for Mistral 5 Nano + XENO codecs.
# Enforces bounded cudaMalloc staging (never cudaHostRegisterMapped on GB10).

CMD="${1:-check}"
MODEL_DIR="${MODEL_DIR:-./models/NemoChonk-Nano-95B-A7B-Preview}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

case "${CMD}" in
  check)
    echo "=== Host / GPU ==="
    uname -m; nproc
    command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader || echo "no nvidia-smi"
    command -v nvcc >/dev/null && nvcc --version | tail -n 1 || echo "no nvcc"
    echo "=== XENO GB10 Rule ==="
    echo "Use bounded cudaMalloc staging (zero_copy=0); NEVER cudaHostRegisterMapped (0.16 GB/s on GB10)."
    ;;
  inspect)
    python3 "${SCRIPT_DIR}/inspect_mistral5.py" "${MODEL_DIR}" --out "${SCRIPT_DIR}/results/inspect.json"
    ;;
  bench-scales)
    gcc -O3 -std=c99 -shared -fPIC "${REPO_ROOT}/benchmarks/bench_ue8m0_scales.c" -o "${REPO_ROOT}/benchmarks/libbench_ue8m0_scales.so"
    echo "Built libbench_ue8m0_scales.so. Run against real Mistral 5 Nano shard UE8M0 scales once extracted."
    ;;
  *)
    echo "Usage: $0 {check|inspect|bench-scales}"
    exit 1
    ;;
esac
