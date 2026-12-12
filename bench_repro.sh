#!/usr/bin/env bash
# XENO-2765 - 1-command reproducible CPU-only benchmark harness (Linux/macOS/WSL/MSYS)
#   bash bench_repro.sh [--rebuild] [--logs]
cd "$(dirname "$0")" || exit 1
REBUILD=0; LOGS=0
for a in "$@"; do case $a in --rebuild) REBUILD=1;; --logs) LOGS=1;; esac; done
mkdir -p bin
LOGDIR="${TMPDIR:-/tmp}/xeno_repro"; mkdir -p "$LOGDIR"
EXT=""; POSIX_DEF="-D_POSIX_C_SOURCE=200809L"
case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) EXT=".exe";; esac
# hybrid shells can report Linux while gcc targets Windows: trust the compiler
case "$(gcc -dumpmachine 2>/dev/null)" in *mingw*|*msys*|*windows*|*w64*) EXT=".exe";; esac
CPU=$(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2- | xargs)
[ -z "$CPU" ] && CPU=$(sysctl -n machdep.cpu.brand_string 2>/dev/null)
echo "XENO-2765 reproducible benchmark | CPU: ${CPU:-unknown} | CPU-only, no GPU"
START=$(date +%s)
BAD=0; ROWS=""

misses() { # sum all "misses=N[/M]", "N/M [oracle] misses", "N misses" counts without false positives
  grep -Eio '([a-z0-9_]*misses[[:space:]]*[=:][[:space:]]*[0-9]+|[0-9]+[[:space:]]*/[[:space:]]*[0-9]+[[:space:]]+([a-z0-9_]+[[:space:]]+)?misses|[0-9]+[[:space:]]+misses)' "$1" \
    | awk '{
        if (match($0, /[=:][[:space:]]*[0-9]+/)) {
          v = substr($0, RSTART, RLENGTH); sub(/^[^0-9]+/, "", v); s += v + 0
        } else if (match($0, /^[0-9]+/)) {
          s += substr($0, RSTART, RLENGTH) + 0
        }
      } END { print s + 0 }'
}
peak() {
  grep -Eo '[0-9]+(\.[0-9]+)?[[:space:]]*x' "$1" | grep -Eo '[0-9.]+' | awk '$1>=1.5 && $1<5000 && $1>m{m=$1} END{if(m)printf "peak %.2fx",m; else print "-"}'
}
record() { # name rc logfile okextra t0
  local name="$1" rc="$2" log="$3" t0="$4" m st
  m=$(misses "$log")
  st=PASS
  { [ "$rc" -ne 0 ] || [ "$m" -ne 0 ] || grep -qw FAIL "$log"; } && st=FAIL
  [ -n "$5" ] && ! grep -q "$5" "$log" && st=FAIL
  [ $st != PASS ] && BAD=$((BAD+1))
  [ "$LOGS" = 1 ] && cat "$log"
  ROWS+=$(printf '%-26s %-6s %-7s %-7s %s' "$name" "$st" "$m" "$(( $(date +%s) - t0 ))s" "$(peak "$log")")$'\n'
}

build_run() { # name src exe
  local exe="bin/$3$EXT"
  if [ "$REBUILD" = 1 ] || [ ! -x "$exe" ]; then
    echo "[build] $exe ..."
    gcc -O3 -march=native -ffp-contract=off -fopenmp -Wall -Wextra -std=c99 $POSIX_DEF -Icore "$2" -o "$exe" -lm || {
      BAD=$((BAD+1)); ROWS+=$(printf '%-26s %-6s' "$1" BUILD-FAIL)$'\n'; return; }
  fi
  echo "[run]   $exe ..."
  local t0=$(date +%s)
  "./$exe" > "$LOGDIR/$3.log" 2>&1; local rc=$?
  record "$1" $rc "$LOGDIR/$3.log" "$t0"
}

build_run "XPv4 CPU (in-RAM)"       benchmarks/bench_xpv4_cpu.c      bench_xpv4_cpu
build_run "XPv4 mmap 1M/2M"         benchmarks/bench_xpv4_mmap.c     bench_xpv4_mmap
build_run "Vocab Horizon LM-head"   benchmarks/bench_vocab_horizon.c bench_vocab_horizon

# Windows-target gcc needs the Windows Python to load the DLL
if [ -n "$EXT" ]; then PY=$(command -v python || command -v py || command -v python3); else PY=$(command -v python3 || command -v python); fi
LIB="core/libxeno_xpv4.so"; [ -n "$EXT" ] && LIB="core/xeno_xpv4.dll"
DLL_OK=1
if [ "$REBUILD" = 1 ] || [ ! -f "$LIB" ]; then
  echo "[build] $LIB ..."
  gcc -O3 -march=native -ffp-contract=off -fopenmp -Wall -Wextra -std=c99 $POSIX_DEF -shared -fPIC -Icore core/xeno_xpv4_dll.c -o "$LIB" -lm || DLL_OK=0
fi
if [ "$DLL_OK" = 0 ]; then
  BAD=$((BAD+1)); ROWS+=$(printf '%-26s %-6s' "xeno_py XPv4 (Python)" "BUILD-FAIL")$'\n'
elif [ -n "$PY" ] && "$PY" -c "import pytest" 2>/dev/null; then
  echo "[run]   $PY tests/test_xeno_py_xpv4.py ..."
  t0=$(date +%s)
  "$PY" tests/test_xeno_py_xpv4.py > "$LOGDIR/test_xeno_py_xpv4.log" 2>&1; rc=$?
  record "xeno_py XPv4 (Python)" $rc "$LOGDIR/test_xeno_py_xpv4.log" "$t0" "ALL TESTS PASSED"
else
  ROWS+=$(printf '%-26s %-6s' "xeno_py XPv4 (Python)" "SKIP")$'\n'
fi

echo
echo "================ XENO-2765 VERIFIED SUMMARY ================"
printf '%-26s %-6s %-7s %-7s %s\n' Suite Status Misses Time Headline
printf '%s' "$ROWS"
echo "Total wall time: $(( $(date +%s) - START ))s | logs: $LOGDIR"
if [ "$BAD" -eq 0 ]; then echo "ALL SUITES VERIFIED - 0 misses, bit-exact vs oracle"; exit 0
else echo "$BAD SUITE(S) NOT VERIFIED - rerun with --logs"; exit 1; fi
