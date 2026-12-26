#!/usr/bin/env bash
set -euo pipefail

# Turnkey DGX Spark (GB10 sm_121, 128 GB unified, aarch64) test runner for FITQ 2.0.
# Enforces bounded cudaMalloc staging (zero_copy=0; NEVER cudaHostRegisterMapped on GB10).

CMD="${1:-check}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
RESULTS_DIR="${SCRIPT_DIR}/results"
VEC_DIR="${RESULTS_DIR}/vectors_v2"
PY="${PY:-python3}"

mkdir -p "${BUILD_DIR}" "${RESULTS_DIR}"

detect_cuda_arch() {
  if [ -n "${CUDA_ARCH:-}" ]; then
    echo "${CUDA_ARCH}"
    return
  fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    local cc
    cc="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d ' .' || true)"
    if [ -n "${cc}" ]; then
      echo "sm_${cc}"
      return
    fi
  fi
  echo "sm_121"
}

cpu_simd_flags() {
  case "$(uname -m)" in
    x86_64|amd64) echo "-mavx2 -mfma" ;;
    *) echo "-ffp-contract=off" ;;
  esac
}

case "${CMD}" in
  check)
    echo "=== FITQ 2.0 DGX Spark Check ==="
    echo "host       : $(uname -srm) ($(nproc) cores)"
    grep -E "MemTotal|MemAvailable" /proc/meminfo 2>/dev/null || true
    df -h /dev/shm 2>/dev/null | tail -n 1 || true
    if command -v nvidia-smi >/dev/null 2>&1; then
      nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv,noheader || true
    else
      echo "nvidia-smi : not found (CPU-only host)"
    fi
    if command -v nvcc >/dev/null 2>&1; then
      echo "nvcc       : $(nvcc --version | tail -n 1)"
      echo "cuda_arch  : $(detect_cuda_arch)"
    else
      echo "nvcc       : not found (CUDA build skipped)"
    fi
    echo "gb10_rule  : zero_copy=0 (bounded cudaMalloc staging; NEVER cudaHostRegisterMapped)"
    ;;

  build)
    SIMD_FLAGS="$(cpu_simd_flags)"
    echo "=== Building CPU FITQ 2.0 tests & shared lib (flags: ${SIMD_FLAGS}) ==="
    # shellcheck disable=SC2086
    gcc -O3 ${SIMD_FLAGS} -DNDEBUG -std=c99 -Wall -Wextra -Werror \
      -I"${REPO_ROOT}/core" "${REPO_ROOT}/tests/test_fitq2.c" -lm -o "${BUILD_DIR}/test_fitq2"
    # shellcheck disable=SC2086
    gcc -O3 ${SIMD_FLAGS} -DNDEBUG -std=c99 -Wall -Wextra -Werror \
      -I"${REPO_ROOT}/core" "${REPO_ROOT}/tests/test_fitq2_cuda_math.c" -lm -o "${BUILD_DIR}/test_fitq2_cuda_math"
    # shellcheck disable=SC2086
    gcc -O3 ${SIMD_FLAGS} -std=c99 -shared -fPIC -Wall -Wextra -Werror \
      -I"${REPO_ROOT}/core" "${REPO_ROOT}/benchmarks/xeno_fitq_dll.c" -lm -o "${BUILD_DIR}/libxeno_fitq.so"
    if [ "$(uname -m)" = "x86_64" ] || [ "$(uname -m)" = "amd64" ]; then
      gcc -O3 -mavx2 -mfma -std=c99 -Wall -Wextra -Werror \
        -I"${REPO_ROOT}/core" "${REPO_ROOT}/benchmarks/bench_fitq2_avx2.c" -lm -o "${BUILD_DIR}/bench_fitq2_avx2"
    fi

    if command -v nvcc >/dev/null 2>&1; then
      ARCH="$(detect_cuda_arch)"
      echo "=== Building CUDA FITQ 2.0 library & benchmark (-arch=${ARCH}) ==="
      nvcc -O3 -arch="${ARCH}" -Xcompiler -fPIC -shared \
        -I"${REPO_ROOT}/core" -I"${REPO_ROOT}/core/cuda" \
        "${REPO_ROOT}/core/cuda/xeno_fitq2_cuda.cu" -o "${BUILD_DIR}/libxeno_fitq2_cuda.so"
      nvcc -O3 -arch="${ARCH}" -DXENO_FITQ2_CUDA_MAIN \
        -I"${REPO_ROOT}/core" -I"${REPO_ROOT}/core/cuda" \
        "${REPO_ROOT}/core/cuda/xeno_fitq2_cuda.cu" -lm -o "${BUILD_DIR}/bench_fitq2_cuda"
      echo "Built ${BUILD_DIR}/libxeno_fitq2_cuda.so and ${BUILD_DIR}/bench_fitq2_cuda"
    else
      echo "nvcc not found; skipped CUDA build."
    fi
    ;;

  fetch-vectors)
    echo "=== Fetching Morrowmake/fitq vectors_v2 into ${VEC_DIR} ==="
    mkdir -p "${VEC_DIR}/single" "${VEC_DIR}/sharded" "${VEC_DIR}/e2e_256x512"
    BASE="https://raw.githubusercontent.com/Morrowmake/fitq/main/vectors_v2"
    for f in \
      EXPECTED.json \
      single/fitq_manifest.json \
      single/model.safetensors \
      single/model.safetensors.index.json \
      sharded/config.json \
      sharded/fitq_manifest.json \
      sharded/model-00001-of-00004.safetensors \
      sharded/model-00002-of-00004.safetensors \
      sharded/model-00003-of-00004.safetensors \
      sharded/model-00004-of-00004.safetensors \
      sharded/model.safetensors.index.json \
      sharded/tokenizer.json \
      e2e_256x512/e2e_expected.json \
      e2e_256x512/e2e_reference.npz \
      e2e_256x512/fitq_manifest.json \
      e2e_256x512/model.safetensors \
      e2e_256x512/model.safetensors.index.json; do
      curl -fsSL "${BASE}/${f}" -o "${VEC_DIR}/${f}"
    done
    echo "Fetched vectors_v2 OK."
    ;;

  test)
    "${BUILD_DIR}/test_fitq2"
    "${BUILD_DIR}/test_fitq2_cuda_math"
    PYTHONPATH="${REPO_ROOT}/xeno_py" "${PY}" -m pytest "${REPO_ROOT}/tests/test_fitq2.py" "${REPO_ROOT}/tests/test_pack_store.py" -v
    "${PY}" "${REPO_ROOT}/tools/check_xeno_spec.py"
    if "${PY}" "${REPO_ROOT}/tools/check_xeno_spec.py" --plant-fault all; then
      echo "ERROR: --plant-fault all must exit 1" >&2
      exit 1
    else
      rc=$?
      [ "${rc}" -eq 1 ] || exit 1
    fi
    if [ -x "${BUILD_DIR}/bench_fitq2_cuda" ]; then
      "${BUILD_DIR}/bench_fitq2_cuda" --info
      "${BUILD_DIR}/bench_fitq2_cuda" --self-test
    fi
    ARGS=(
      --build-dir "${BUILD_DIR}"
      --synthetic-roundtrip
      --headroom-mib "${HEADROOM_MIB:-128}"
      --max-vram-mib "${MAX_VRAM_MIB:-0}"
      --out "${RESULTS_DIR}/gb10_verify.json"
    )
    if [ -d "${VEC_DIR}/e2e_256x512" ]; then
      ARGS+=(--vectors-v2 "${VEC_DIR}")
    fi
    PYTHONPATH="${REPO_ROOT}/xeno_py" "${PY}" "${SCRIPT_DIR}/verify_gb10.py" "${ARGS[@]}"
    "${PY}" "${SCRIPT_DIR}/eval_gb10_receipt.py" "${RESULTS_DIR}/gb10_verify.json"
    ;;

  bench)
    if [ -x "${BUILD_DIR}/bench_fitq2_cuda" ]; then
      "${BUILD_DIR}/bench_fitq2_cuda" --bench --json "${RESULTS_DIR}/gb10_fitq2_bench.json"
    elif [ -x "${BUILD_DIR}/bench_fitq2_avx2" ]; then
      "${BUILD_DIR}/bench_fitq2_avx2"
    else
      echo "No benchmark binary built. Run: $0 build" >&2
      exit 1
    fi
    ;;

  bench-ckpt)
    : "${CHECKPOINT_DIR:?Set CHECKPOINT_DIR=/path/to/fitq2-model-dir}"
    PYTHONPATH="${REPO_ROOT}/xeno_py" "${PY}" "${SCRIPT_DIR}/verify_gb10.py" \
      --build-dir "${BUILD_DIR}" \
      --checkpoint "${CHECKPOINT_DIR}" \
      --staging-mib "${STAGING_MIB:-2048}" \
      --max-tensors "${MAX_TENSORS:-16}" \
      --M "${BATCH_M:-1}" \
      --out "${RESULTS_DIR}/gb10_ckpt_bench.json"
    ;;

  all)
    "$0" check
    "$0" build
    "$0" fetch-vectors
    "$0" test
    "$0" bench
    ;;

  *)
    echo "Usage: $0 {check|build|fetch-vectors|test|bench|bench-ckpt|all}" >&2
    exit 2
    ;;
esac
