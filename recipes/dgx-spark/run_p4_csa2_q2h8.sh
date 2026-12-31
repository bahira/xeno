#!/usr/bin/env bash
# Chantier P4 validation runner for CSA2 (448+64) Q2-H8-HADAMARD + Identity A (256 B/tok).
# SPDX-License-Identifier: MIT
#
# Honest Status:
#   - csa2_q2h8_cuda_sm75:  unverified_no_gpu
#   - csa2_q2h8_cuda_sm121: unverified_no_gpu
#   - zero_copy = 0 (bounded cudaMalloc ONLY; never cudaHostRegisterMapped)
#
# Usage:
#   bash recipes/dgx-spark/run_p4_csa2_q2h8.sh            # DGX Spark GB10 (ARCH=sm_121)
#   ARCH=sm_75 bash recipes/dgx-spark/run_p4_csa2_q2h8.sh # Tesla T4 (ARCH=sm_75)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

ARCH="${ARCH:-sm_121}"
OUT_DIR="${OUT_DIR:-docs/data}"
DATE_TAG="${DATE_TAG:-$(date -u +%Y_%m_%d)}"

case "$ARCH" in
  sm_121) PREFIX="gb10" ;;
  sm_75)  PREFIX="t4" ;;
  *)      PREFIX="$ARCH" ;;
esac

mkdir -p "$OUT_DIR"
RECEIPT_OUT="${OUT_DIR}/${PREFIX}_csa2_q2h8_receipt_${DATE_TAG}.json"

TMPDIR_P4="$(mktemp -d)"
trap 'rm -rf "$TMPDIR_P4"' EXIT

echo "=== Host / Toolchain Environment ==="
nvidia-smi
nvcc --version
git rev-parse HEAD
free -m
uname -a

echo "=== Building CSA2 Q2-H8 & Baseline KV Binaries (ARCH=${ARCH}) ==="
make -C core/cuda ARCH="$ARCH" \
  libxeno_dsv41_csa2_q2h8_cuda.so \
  bench_dsv41_csa2_q2h8_cuda \
  bench_dsv41_csa2_kv_cuda

echo "=== Running ptxas Register / Spill Audit ==="
make -C core/cuda ARCH="$ARCH" ptxas-csa2-q2h8 2>&1 | tee "$TMPDIR_P4/p4_ptxas.log"

echo "=== Auditing Undefined Symbols in libxeno_dsv41_csa2_q2h8_cuda.so ==="
NM_OUT="$(nm -u core/cuda/libxeno_dsv41_csa2_q2h8_cuda.so)"
for forbidden in cudaMalloc cudaDeviceSynchronize cudaHostRegisterMapped; do
  if echo "$NM_OUT" | grep -Eq "(^|[[:space:]])${forbidden}(@|$|[[:space:]])"; then
    echo "FAIL: forbidden undefined symbol '${forbidden}' in libxeno_dsv41_csa2_q2h8_cuda.so" >&2
    exit 1
  fi
done
echo "PASS: nm -u audit clean (no cudaMalloc, cudaDeviceSynchronize, cudaHostRegisterMapped)"

echo "=== Running Baseline CSA2 KV Benchmark (FP8 584B / SplitZip 528B / Q4-SPEAR 368B) ==="
./core/cuda/bench_dsv41_csa2_kv_cuda > "$TMPDIR_P4/csa2_kv_ref.json"

echo "=== Running CSA2 Q2-H8 Benchmark (256 B/tok) -> ${RECEIPT_OUT} ==="
./core/cuda/bench_dsv41_csa2_q2h8_cuda > "$RECEIPT_OUT"

echo "=== Validating Receipt + Baseline Comparison + ptxas Audit ==="
python3 recipes/fitq2-dgx-spark/eval_csa2_q2h8_receipt.py \
  "$RECEIPT_OUT" \
  --ref-kv "$TMPDIR_P4/csa2_kv_ref.json" \
  --ptxas-log "$TMPDIR_P4/p4_ptxas.log"

echo "=== Receipt SHA-256 ==="
sha256sum "$RECEIPT_OUT"
