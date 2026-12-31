#!/usr/bin/env bash
# Turnkey 1-command validation launcher for DGX Spark GB10 (sm_121 + Grace ARM64).
# SPDX-License-Identifier: MIT
#
# Honest Status:
#   - csa2_q2h8_cuda_sm75:  unverified_no_gpu
#   - csa2_q2h8_cuda_sm121: unverified_no_gpu
#   - zero_copy = 0 (bounded cudaMalloc ONLY; never cudaHostRegisterMapped)
#
# Usage:
#   ARCH=sm_121 bash recipes/dgx-spark/run_all_gb10_validations.sh
#   ARCH=sm_121 WORKER=spark2 bash recipes/dgx-spark/run_all_gb10_validations.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

ARCH="${ARCH:-sm_121}"
OUT_DIR="${OUT_DIR:-docs/data}"
DATE_TAG="${DATE_TAG:-$(date -u +%Y_%m_%d)}"
SKIP_HEALTH="${SKIP_HEALTH:-0}"

case "$ARCH" in
  sm_121) PREFIX="gb10" ;;
  sm_75)  PREFIX="t4" ;;
  *)      PREFIX="$ARCH" ;;
esac

mkdir -p "$OUT_DIR"
TMPDIR_ALL="$(mktemp -d)"
trap 'rm -rf "$TMPDIR_ALL"' EXIT

# v1.5.2 UMA hygiene exports (zero_copy=0 strict)
export MALLOC_ARENA_MAX=2
export MALLOC_MMAP_THRESHOLD_=131072
export MALLOC_TRIM_THRESHOLD_=131072
if [[ -n "${WORKER:-}" ]]; then
  export NCCL_MAX_NCHANNELS=4
  export NCCL_BUFFSIZE=2097152
  export NCCL_PROTO=Simple
fi

echo "=== Pre-Flight Info (zero_copy=0, ARCH=${ARCH}) ==="
uname -a
git rev-parse HEAD
free -m
nvidia-smi || true
nvcc --version || true

if [[ "$SKIP_HEALTH" != "1" ]]; then
  echo "=== Capturing Cluster Health Snapshot (Before) ==="
  if [[ -n "${WORKER:-}" ]]; then
    python3 recipes/fitq2-dgx-spark/gb10_health.py snapshot --worker "$WORKER" --out "$TMPDIR_ALL/health_before.json"
  else
    python3 recipes/fitq2-dgx-spark/gb10_health.py snapshot --out "$TMPDIR_ALL/health_before.json"
  fi
fi

echo "=== Step 1: P4 CSA2 Q2-H8 CUDA (ptxas + nm -u + 3-way SoA duel + receipt eval) ==="
ARCH="$ARCH" OUT_DIR="$OUT_DIR" DATE_TAG="$DATE_TAG" WORKER="${WORKER:-}" SKIP_HEALTH="$SKIP_HEALTH" \
  bash recipes/dgx-spark/run_p4_csa2_q2h8.sh

echo "=== Step 2: Grace ARM64 CPU C99 Checks (test_engram_async, test_kv_gauge, test_dyadic_kv, test_dflash_tree) ==="
gcc -std=c99 -O3 -DNDEBUG -Icore core/xeno_fp8.c tests/test_engram_async.c -pthread -lm -o "$TMPDIR_ALL/test_engram_async"
"$TMPDIR_ALL/test_engram_async"

gcc -std=c99 -O3 -DNDEBUG -Icore tests/test_kv_gauge.c -lm -o "$TMPDIR_ALL/test_kv_gauge"
"$TMPDIR_ALL/test_kv_gauge"

gcc -std=c99 -O3 -DNDEBUG -Icore tests/test_dyadic_kv.c -lm -o "$TMPDIR_ALL/test_dyadic_kv"
"$TMPDIR_ALL/test_dyadic_kv"

gcc -std=c99 -O3 -DNDEBUG -Icore tests/test_dflash_tree.c -lm -o "$TMPDIR_ALL/test_dflash_tree"
"$TMPDIR_ALL/test_dflash_tree"

if [[ "$SKIP_HEALTH" != "1" ]]; then
  echo "=== Step 3: Post-Flight Health Gate (delta pswpout == 0, delta Xid == 0) ==="
  if [[ -n "${WORKER:-}" ]]; then
    python3 recipes/fitq2-dgx-spark/gb10_health.py snapshot --worker "$WORKER" --out "$TMPDIR_ALL/health_after.json"
  else
    python3 recipes/fitq2-dgx-spark/gb10_health.py snapshot --out "$TMPDIR_ALL/health_after.json"
  fi
  python3 recipes/fitq2-dgx-spark/gb10_health.py check \
    --before "$TMPDIR_ALL/health_before.json" \
    --after "$TMPDIR_ALL/health_after.json"
else
  echo "WARNING: SKIP_HEALTH=1 requested; post-flight gb10_health.py gate skipped"
fi

echo "=== Validation Summary & Receipt SHA-256 ==="
RECEIPT_PATH="${OUT_DIR}/${PREFIX}_csa2_q2h8_receipt_${DATE_TAG}.json"
if [[ -f "$RECEIPT_PATH" ]]; then
  sha256sum "$RECEIPT_PATH"
fi
for f in "${OUT_DIR}/${PREFIX}_"*"_${DATE_TAG}.json"; do
  if [[ -f "$f" && "$f" != "$RECEIPT_PATH" ]]; then
    sha256sum "$f"
  fi
done
echo "PASS: run_all_gb10_validations.sh completed cleanly (ARCH=${ARCH}, zero_copy=0)"
