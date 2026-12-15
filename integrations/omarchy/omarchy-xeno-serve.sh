#!/usr/bin/env bash
# omarchy-xeno-serve.sh — Manage the XENO-BF16 llama.cpp Podman runtime and Omarchy local.json registration.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"

IMAGE="${XENO_IMAGE:-localhost/xeno-llamacpp:latest}"
CONTAINER="${XENO_CONTAINER:-xeno-llamacpp}"
PORT="${XENO_PORT:-8080}"
NETWORK_NAME="${XENO_INTERNAL_NETWORK:-omarchy-xeno-internal}"
NETWORK_MODE="${XENO_NETWORK_MODE:-internal}" # internal (no egress + loopback :8080), none, or host
PROVIDER_ID="${XENO_PROVIDER_ID:-xeno-llamacpp}"
LOCAL_JSON="${XENO_OMARCHY_LOCAL_JSON:-${XDG_CONFIG_HOME:-${HOME}/.config}/omarchy/agents/local.json}"

XENO_GGML_BF16="${XENO_GGML_BF16:-1}"
XENO_GGML_VERIFY="${XENO_GGML_VERIFY:-0}"
XENO_OS_LAZY="${XENO_OS_LAZY:-1}"
XENO_OS_LAZY_MIN="${XENO_OS_LAZY_MIN:-96}"
XENO_OS_LAZY_WINDOW_MB="${XENO_OS_LAZY_WINDOW_MB:-64}"
XENO_USE_XENOFS="${XENO_USE_XENOFS:-auto}" # auto | 1 | 0

usage() {
  cat <<'EOF'
Usage: omarchy-xeno-serve.sh <command> [options]

Commands:
  build                      Build Containerfile.xeno-llamacpp from repo root
  start   --model <path>     Start offline llama-server on 127.0.0.1:8080 and register in local.json
  stop    [--unregister]     Stop and remove container (optionally remove from local.json)
  health                     Check container state, /health endpoint, and local.json registration
  register                   Add provider ID to ~/.config/omarchy/agents/local.json
  unregister                 Remove provider ID from ~/.config/omarchy/agents/local.json
  pack    <in.gguf> [out]    Pack a GGUF into <in.gguf>.xeno using xenofs_pack (--network=none)
  mcp-health                 Run xeno-xpv4-mcp --health inside container (--network=none)

Environment / Options:
  --model <path>             Path to .gguf (or virtual path whose <path>.xeno exists on disk)
  --port <port>              Loopback port (default: 8080)
  --lazy-window-mb <mb>      Set XENO_OS_LAZY_WINDOW_MB (default: 64)
  --network-mode <mode>      internal (default, no-egress + 127.0.0.1:8080) | none | host
  --xenofs                   Force LD_PRELOAD=/usr/local/lib/libxenofs.so
  --no-xenofs                Disable LD_PRELOAD=/usr/local/lib/libxenofs.so
  --verify                   Set XENO_GGML_VERIFY=1 (memcmp==0 audit on every BF16 weight)
  --no-register              Do not modify ~/.config/omarchy/agents/local.json on start
  --provider-id <id>         Provider ID for local.json (default: xeno-llamacpp)
EOF
}

log() { printf '[omarchy-xeno] %s\n' "$*"; }
err() { printf '[omarchy-xeno] ERROR: %s\n' "$*" >&2; }

require_cmd() {
  command -v "$1" >/dev/null 2>&1 || { err "Required command not found: $1"; exit 1; }
}

ensure_internal_network() {
  if ! podman network exists "${NETWORK_NAME}" >/dev/null 2>&1; then
    log "Creating internal no-egress Podman network: ${NETWORK_NAME}"
    podman network create --internal "${NETWORK_NAME}" >/dev/null
  fi
}

register_provider() {
  local pid="${1:-$PROVIDER_ID}"
  require_cmd python3
  mkdir -p "$(dirname -- "${LOCAL_JSON}")"
  python3 - "${LOCAL_JSON}" "${pid}" <<'PY'
import json, pathlib, sys
path = pathlib.Path(sys.argv[1])
pid = sys.argv[2]
data = {}
if path.exists():
    raw = path.read_text(encoding="utf-8").strip()
    if raw:
        data = json.loads(raw)
providers = data.get("providers")
if not isinstance(providers, list):
    providers = []
if pid not in providers:
    providers.append(pid)
data["providers"] = providers
path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
PY
  log "Registered '${pid}' in ${LOCAL_JSON}"
}

unregister_provider() {
  local pid="${1:-$PROVIDER_ID}"
  if [[ ! -f "${LOCAL_JSON}" ]]; then
    return 0
  fi
  require_cmd python3
  python3 - "${LOCAL_JSON}" "${pid}" <<'PY'
import json, pathlib, sys
path = pathlib.Path(sys.argv[1])
pid = sys.argv[2]
raw = path.read_text(encoding="utf-8").strip()
if not raw:
    sys.exit(0)
data = json.loads(raw)
providers = data.get("providers")
if isinstance(providers, list):
    data["providers"] = [p for p in providers if p != pid]
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
PY
  log "Unregistered '${pid}' from ${LOCAL_JSON}"
}

cmd_build() {
  require_cmd podman
  log "Building ${IMAGE} from ${SCRIPT_DIR}/Containerfile.xeno-llamacpp"
  podman build \
    -f "${SCRIPT_DIR}/Containerfile.xeno-llamacpp" \
    -t "${IMAGE}" \
    "${REPO_ROOT}"
}

cmd_start() {
  require_cmd podman
  local model_path=""
  local do_register="1"
  local extra_args=()

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --model|-m)
        model_path="${2:?--model requires a file path}"
        shift 2
        ;;
      --port|-p)
        PORT="${2:?--port requires a port number}"
        shift 2
        ;;
      --lazy-window-mb)
        XENO_OS_LAZY_WINDOW_MB="${2:?--lazy-window-mb requires MiB}"
        shift 2
        ;;
      --network-mode)
        NETWORK_MODE="${2:?--network-mode requires internal|none|host}"
        shift 2
        ;;
      --xenofs)
        XENO_USE_XENOFS="1"
        shift
        ;;
      --no-xenofs)
        XENO_USE_XENOFS="0"
        shift
        ;;
      --verify)
        XENO_GGML_VERIFY="1"
        shift
        ;;
      --no-register)
        do_register="0"
        shift
        ;;
      --provider-id)
        PROVIDER_ID="${2:?--provider-id requires an ID}"
        shift 2
        ;;
      --)
        shift
        extra_args+=("$@")
        break
        ;;
      *)
        extra_args+=("$1")
        shift
        ;;
    esac
  done

  if [[ -z "${model_path}" ]]; then
    err "Missing --model <path> (e.g. /path/to/model-bf16.gguf)"
    exit 2
  fi

  local abs_model
  if [[ -e "${model_path}" ]]; then
    abs_model="$(realpath "${model_path}")"
  elif [[ -e "${model_path}.xeno" ]]; then
    # Virtual path backed only by <model>.xeno on disk (XENO-OS v3 lazy mmap)
    local abs_xeno
    abs_xeno="$(realpath "${model_path}.xeno")"
    abs_model="${abs_xeno%.xeno}"
  else
    err "Neither ${model_path} nor ${model_path}.xeno exists"
    exit 1
  fi

  local model_dir model_name
  model_dir="$(dirname -- "${abs_model}")"
  model_name="$(basename -- "${abs_model}")"

  local use_xenofs="0"
  if [[ "${XENO_USE_XENOFS}" == "1" ]]; then
    use_xenofs="1"
  elif [[ "${XENO_USE_XENOFS}" == "auto" && -e "${abs_model}.xeno" && ! -e "${abs_model}" ]]; then
    use_xenofs="1"
  fi

  podman rm -f "${CONTAINER}" >/dev/null 2>&1 || true

  local podman_args=(
    run -d
    --name "${CONTAINER}"
    --cap-drop=ALL
    --security-opt=no-new-privileges
    --read-only
    --tmpfs /tmp:rw,noexec,nosuid,size=512m
    -v "${model_dir}:/models:ro"
    -e "XENO_GGML_BF16=${XENO_GGML_BF16}"
    -e "XENO_GGML_VERIFY=${XENO_GGML_VERIFY}"
    -e "XENO_OS_LAZY=${XENO_OS_LAZY}"
    -e "XENO_OS_LAZY_MIN=${XENO_OS_LAZY_MIN}"
    -e "XENO_OS_LAZY_WINDOW_MB=${XENO_OS_LAZY_WINDOW_MB}"
  )

  if [[ "${use_xenofs}" == "1" ]]; then
    podman_args+=(-e "LD_PRELOAD=/usr/local/lib/libxenofs.so")
  fi

  case "${NETWORK_MODE}" in
    internal)
      ensure_internal_network
      podman_args+=(--network="${NETWORK_NAME}" -p "127.0.0.1:${PORT}:8080")
      ;;
    none)
      # Pure --network=none (no TCP socket published; useful for isolated unix/exec runs)
      podman_args+=(--network=none)
      ;;
    host)
      podman_args+=(--network=host)
      ;;
    *)
      err "Invalid --network-mode '${NETWORK_MODE}' (expected internal|none|host)"
      exit 2
      ;;
  esac

  local server_args=(--model "/models/${model_name}")
  if [[ "${NETWORK_MODE}" == "host" ]]; then
    server_args+=(--host 127.0.0.1 --port "${PORT}")
  fi
  if [[ ${#extra_args[@]} -gt 0 ]]; then
    server_args+=("${extra_args[@]}")
  fi

  log "Starting ${CONTAINER} (network=${NETWORK_MODE}, port=${PORT}, xenofs=${use_xenofs}, lazy_window=${XENO_OS_LAZY_WINDOW_MB}MiB)"
  podman "${podman_args[@]}" "${IMAGE}" "${server_args[@]}" >/dev/null

  if [[ "${do_register}" == "1" ]]; then
    register_provider "${PROVIDER_ID}"
  fi

  if [[ "${NETWORK_MODE}" != "none" ]]; then
    cmd_health --wait
  fi
}

cmd_stop() {
  require_cmd podman
  local do_unregister="0"
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --unregister) do_unregister="1"; shift ;;
      --provider-id) PROVIDER_ID="${2:?--provider-id requires an ID}"; shift 2 ;;
      *) err "Unknown option for stop: $1"; exit 2 ;;
    esac
  done

  if podman container exists "${CONTAINER}" >/dev/null 2>&1; then
    podman rm -f "${CONTAINER}" >/dev/null
    log "Stopped and removed container ${CONTAINER}"
  else
    log "Container ${CONTAINER} is not running"
  fi

  if [[ "${do_unregister}" == "1" ]]; then
    unregister_provider "${PROVIDER_ID}"
  fi
}

cmd_health() {
  require_cmd podman
  require_cmd curl
  local wait_ready="0"
  local timeout_s=60
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --wait) wait_ready="1"; shift ;;
      --port|-p) PORT="${2:?--port requires a port}"; shift 2 ;;
      --timeout) timeout_s="${2:?--timeout requires seconds}"; shift 2 ;;
      *) err "Unknown option for health: $1"; exit 2 ;;
    esac
  done

  local state="missing"
  if podman container exists "${CONTAINER}" >/dev/null 2>&1; then
    state="$(podman inspect -f '{{.State.Status}}' "${CONTAINER}" 2>/dev/null || echo unknown)"
  fi
  log "Container ${CONTAINER}: ${state}"

  local url="http://127.0.0.1:${PORT}/health"
  if [[ "${wait_ready}" == "1" ]]; then
    local elapsed=0
    while (( elapsed < timeout_s )); do
      if curl -fsS --max-time 2 "${url}" >/dev/null 2>&1; then
        log "Endpoint healthy: ${url}"
        return 0
      fi
      sleep 1
      elapsed=$((elapsed + 1))
    done
    err "Timed out waiting for ${url} after ${timeout_s}s"
    return 1
  fi

  if curl -fsS --max-time 3 "${url}"; then
    printf '\n'
    log "Endpoint healthy: ${url}"
  else
    err "Endpoint unreachable: ${url}"
    return 1
  fi
}

cmd_pack() {
  require_cmd podman
  local in_file="${1:?Usage: pack <in.gguf> [out.gguf.xeno]}"
  local abs_in
  abs_in="$(realpath "${in_file}")"
  local in_dir in_base out_base
  in_dir="$(dirname -- "${abs_in}")"
  in_base="$(basename -- "${abs_in}")"
  if [[ $# -ge 2 ]]; then
    out_base="$(basename -- "$2")"
  else
    out_base="${in_base}.xeno"
  fi

  podman run --rm --network=none \
    --cap-drop=ALL --security-opt=no-new-privileges \
    -v "${in_dir}:/work:rw" \
    --entrypoint /usr/local/bin/xenofs_pack \
    "${IMAGE}" \
    "/work/${in_base}" "/work/${out_base}"
}

cmd_mcp_health() {
  require_cmd podman
  podman run --rm --network=none \
    --cap-drop=ALL --security-opt=no-new-privileges \
    --entrypoint /usr/local/bin/xeno-xpv4-mcp \
    "${IMAGE}" \
    --health
}

main() {
  local cmd="${1:-help}"
  shift || true
  case "${cmd}" in
    build)      cmd_build "$@" ;;
    start)      cmd_start "$@" ;;
    stop)       cmd_stop "$@" ;;
    health)     cmd_health "$@" ;;
    register)   register_provider "$@" ;;
    unregister) unregister_provider "$@" ;;
    pack)       cmd_pack "$@" ;;
    mcp-health) cmd_mcp_health "$@" ;;
    help|-h|--help) usage ;;
    *) err "Unknown command: ${cmd}"; usage; exit 2 ;;
  esac
}

main "$@"
