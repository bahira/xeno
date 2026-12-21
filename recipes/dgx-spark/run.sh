#!/usr/bin/env bash
# DGX Spark recipe dispatcher. Usage: ./run.sh <check|inspect|serve|bench|charts> [args...]
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-python3}"

check() {
  echo "host      : $(uname -srm)"
  echo "python    : $($PY --version 2>&1)"
  case "$(uname -m)" in
    x86_64|amd64) echo "xnt decode: supported (x86_64 + AVX2)" ;;
    aarch64|arm64)
      echo "xnt decode: supported (aarch64 + NEON)" ;;
    *) echo "xnt decode: unknown arch $(uname -m)" ;;
  esac
  if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv,noheader
  else
    echo "nvidia-smi: not found"
  fi
  command -v vllm >/dev/null && echo "vllm      : $(vllm --version 2>/dev/null | head -1)" || echo "vllm      : not installed"
}

cmd="${1:-check}"
[ $# -gt 0 ] && shift
case "$cmd" in
  check)   check ;;
  inspect) exec "$PY" inspect_xnt.py "$@" ;;
  serve)   exec vllm serve "$@" ;;
  bench)   exec "$PY" bench_vllm.py "$@" ;;
  charts)  exec "$PY" charts.py "$@" ;;
  *) echo "usage: $0 <check|inspect|serve|bench|charts> [args...]" >&2; exit 2 ;;
esac
