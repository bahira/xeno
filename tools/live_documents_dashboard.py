#!/usr/bin/env python3
"""
Live Documents Observatory — Real-Time Filesystem & Telemetry Dashboard.

Pure Python 3 standard library web server (zero third-party dependencies) that
monitors a root directory (default: ~/Documents) and streams live
CREATED / MODIFIED / DELETED filesystem events plus machine, Git, and GitHub
Actions CI telemetry to a modern dark-mode web UI via SSE (/events) and REST
(/api/snapshot, /api/telemetry), with Full Dopamine visual FX & Web Audio
Oriental / RPG / Level-Up fanfares.

Usage:
    python tools/live_documents_dashboard.py --port 8765 --open
"""

from __future__ import annotations

import argparse
import collections
import ctypes
import datetime
import hashlib
import json
import os
import platform
import queue
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
import webbrowser
import zlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Deque, Dict, List, Optional, Sequence, Set, Tuple

# ---------------------------------------------------------------------------
# Graceful XL + XVM Core Import (native xl-c99 or pure-Python parity fallback)
# ---------------------------------------------------------------------------

_TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

try:
    from xvm_dashboard_core import (  # type: ignore[import-not-found]
        XVMEventArena,
        xl_backend_name,
        xl_heatmap_rank,
        xl_scope_dsp,
    )
except ImportError:
    try:
        from tools.xvm_dashboard_core import (  # type: ignore[import-not-found]
            XVMEventArena,
            xl_backend_name,
            xl_heatmap_rank,
            xl_scope_dsp,
        )
    except ImportError:
        def xl_backend_name() -> str:
            return "xl-py-parity"

        def xl_scope_dsp(samples: Sequence[float], alpha: float = 0.25) -> Tuple[List[float], float]:
            if not samples:
                return [], 0.0
            ema: List[float] = []
            prev = float(samples[0])
            peak_vel = 0.0
            for idx, val in enumerate(samples):
                v = float(val)
                if idx == 0:
                    cur = v
                else:
                    cur = alpha * v + (1.0 - alpha) * prev
                    vel = abs(v - float(samples[idx - 1]))
                    if vel > peak_vel:
                        peak_vel = vel
                ema.append(cur)
                prev = cur
            return ema, peak_vel

        def xl_heatmap_rank(
            counts: Sequence[float], bytes_kb: Optional[Sequence[float]] = None
        ) -> Tuple[List[float], List[bool]]:
            n = len(counts)
            if n == 0:
                return [], []
            kb = list(bytes_kb) if bytes_kb is not None and len(bytes_kb) == n else [0.0] * n
            raw_scores = [float(counts[i]) + 0.05 * float(kb[i]) for i in range(n)]
            max_s = max(raw_scores) if raw_scores else 0.0
            if max_s <= 0.0:
                return [0.0] * n, [False] * n
            weights = [round(s / max_s, 4) for s in raw_scores]
            mean_s = sum(raw_scores) / float(n)
            anomalies = [s > (mean_s * 1.85 + 1.0) for s in raw_scores]
            return weights, anomalies

        class XVMEventArena:  # type: ignore[no-redef]
            """Pure-stdlib parity fallback for strict 2 MiB XVM compressed event slab arena."""

            def __init__(self, budget_bytes: int = 2 * 1024 * 1024) -> None:
                self.budget_bytes = max(4096, int(budget_bytes))
                self._lock = threading.Lock()
                self._slabs: Dict[str, Dict[str, Any]] = {}
                self._order: Deque[str] = collections.deque()
                self._resident_bytes = 0
                self._raw_bytes = 0
                self._total_slabs_archived = 0
                self._evictions = 0
                self._sha256_verifications = 0
                self._tick = 0

            def _pick_victim(self) -> Optional[str]:
                if not self._slabs:
                    return None
                best_key: Optional[str] = None
                best_score = -1.0
                for key, rec in self._slabs.items():
                    age = max(1, self._tick - int(rec["born_tick"]))
                    raw_kb = max(0.001, float(rec["raw_len"]) / 1024.0)
                    hits = int(rec["hits"])
                    score = (age * raw_kb) / float(hits + 1)
                    if score > best_score:
                        best_score = score
                        best_key = key
                return best_key

            def put_slab(self, key: str, raw_payload: bytes) -> Dict[str, Any]:
                if not isinstance(raw_payload, (bytes, bytearray)):
                    raw_payload = bytes(raw_payload)
                digest = hashlib.sha256(raw_payload).hexdigest()
                comp = zlib.compress(raw_payload, level=6)
                with self._lock:
                    self._tick += 1
                    if key in self._slabs:
                        old = self._slabs.pop(key)
                        self._resident_bytes -= len(old["compressed"])
                        self._raw_bytes -= int(old["raw_len"])

                    while self._resident_bytes + len(comp) > self.budget_bytes and self._slabs:
                        victim = self._pick_victim()
                        if victim is None:
                            break
                        ev = self._slabs.pop(victim)
                        self._resident_bytes -= len(ev["compressed"])
                        self._raw_bytes -= int(ev["raw_len"])
                        self._evictions += 1

                    self._slabs[key] = {
                        "compressed": comp,
                        "raw_len": len(raw_payload),
                        "sha256": digest,
                        "born_tick": self._tick,
                        "hits": 0,
                    }
                    self._order.append(key)
                    self._resident_bytes += len(comp)
                    self._raw_bytes += len(raw_payload)
                    self._total_slabs_archived += 1
                    return {
                        "key": key,
                        "raw_bytes": len(raw_payload),
                        "compressed_bytes": len(comp),
                        "sha256": digest,
                    }

            def get_slab(self, key: str) -> Optional[bytes]:
                with self._lock:
                    rec = self._slabs.get(key)
                    if rec is None:
                        return None
                    comp = rec["compressed"]
                    expected_sha = rec["sha256"]
                    rec["hits"] = int(rec["hits"]) + 1
                raw = zlib.decompress(comp)
                actual_sha = hashlib.sha256(raw).hexdigest()
                if actual_sha != expected_sha:
                    raise ValueError(f"XVM SHA-256 verification failed for slab {key}")
                with self._lock:
                    self._sha256_verifications += 1
                return raw

            def stats(self) -> Dict[str, Any]:
                with self._lock:
                    ratio = (
                        round(self._raw_bytes / float(self._resident_bytes), 2)
                        if self._resident_bytes > 0
                        else 1.0
                    )
                    return {
                        "budget_bytes": self.budget_bytes,
                        "resident_bytes": self._resident_bytes,
                        "compressed_bytes": self._resident_bytes,
                        "raw_bytes": self._raw_bytes,
                        "slabs": len(self._slabs),
                        "total_slabs_archived": self._total_slabs_archived,
                        "evictions": self._evictions,
                        "sha256_verifications": self._sha256_verifications,
                        "compression_ratio": ratio,
                    }

DEFAULT_ROOT = os.path.join(os.path.expanduser("~"), "Documents")
DEFAULT_GIT_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_GH_REPO = "bahira/xeno"
DEFAULT_ECOSYSTEM_OWNER = "bahira"
ECOSYSTEM_CACHE_TTL = 60.0
DEFAULT_PORT = 8765
DEFAULT_HOST = "127.0.0.1"
DEFAULT_POLL_INTERVAL = 1.0
DEFAULT_TELEMETRY_INTERVAL = 12.0
MAX_EVENTS = 1000
MAX_CLIENT_QUEUE = 256

# Strict whitelist for POST /api/run-showcase — NO arbitrary commands allowed.
SHOWCASE_WHITELIST: Dict[str, Dict[str, str]] = {
    "01": {
        "name": "01",
        "label": "01 Private RAG",
        "rel_path": os.path.join("examples", "showcase", "01_zero_rebuild_private_rag.py"),
        "description": "Zero-rebuild private RAG + key rotation + cross-model upgrade",
    },
    "02": {
        "name": "02",
        "label": "02 TFQ+Freivalds Vault",
        "rel_path": os.path.join("examples", "showcase", "02_tamperproof_checkpoint_vault.py"),
        "description": "Bit-exact BF16 checkpoint vault + Freivalds tamper detection",
    },
    "03": {
        "name": "03",
        "label": "03 MoE Pager + KV Bridge",
        "rel_path": os.path.join("examples", "showcase", "03_fixed_ram_moe_and_kv_bridge.py"),
        "description": "Fixed-RAM XVM MoE pager (2 MiB window over 36 MiB .xnt) + KV bridge",
    },
}

XENO_CONSTELLATION_ORDER: Tuple[str, ...] = (
    "xeno",
    "xeno-osfs",
    "xeno-lang",
    "kernel-forge",
    "superspear",
    "SpearVM",
    "omega-inference",
    "xeno-u",
)

XENO_CONSTELLATION_META: Dict[str, Dict[str, str]] = {
    "xeno": {
        "synergy": "Core Engine · XPv4 + BF16 + CUDA",
        "role": "Flagship Hub",
        "accent": "#38bdf8",
    },
    "xeno-osfs": {
        "synergy": "Transparent VFS · Linux/Win32 + XL",
        "role": "OS Filesystem",
        "accent": "#34d399",
    },
    "xeno-lang": {
        "synergy": "XL Compiler · 4.91x vs C -O2",
        "role": "AI-Native Lang",
        "accent": "#a78bfa",
    },
    "kernel-forge": {
        "synergy": "Certified Minimax · Bytecode VM",
        "role": "Math Certs",
        "accent": "#fbbf24",
    },
    "superspear": {
        "synergy": "Symbolic Kernels · WASM/C99/Torch",
        "role": "Kernel Discovery",
        "accent": "#f472b6",
    },
    "SpearVM": {
        "synergy": "CPU SIMD · Zero-Dep Neural Math",
        "role": "SIMD Runtime",
        "accent": "#22d3ee",
    },
    "omega-inference": {
        "synergy": "Exact Decision Certs · Early Stop",
        "role": "Verified Inference",
        "accent": "#fb923c",
    },
    "xeno-u": {
        "synergy": "C99 Core · FOULEK + Freivalds",
        "role": "C99 Foundation",
        "accent": "#818cf8",
    },
}

STATIC_ECOSYSTEM_FALLBACK: List[Dict[str, Any]] = [
    {
        "name": "xeno",
        "description": "Bit-exact lossless BF16 compression, XPv4 out-of-core mmap retrieval, XENO-OS transparent VFS, CUDA sm_75 kernels & Lean 4 proofs.",
        "primaryLanguage": {"name": "C"},
        "updatedAt": "2026-12-15T14:51:35Z",
        "isPrivate": False,
    },
    {
        "name": "xeno-osfs",
        "description": "Transparent compressed VFS for Linux and Windows: any app reads, stats, and mmaps .xeno files unchanged.",
        "primaryLanguage": {"name": "C"},
        "updatedAt": "2026-12-15T14:51:17Z",
        "isPrivate": False,
    },
    {
        "name": "xeno-lang",
        "description": "XL — statically shaped, AI-native language compiling to C99 with SIMD/AVX2 + CUDA/WGSL codegen (4.91x faster than C -O2).",
        "primaryLanguage": {"name": "Python"},
        "updatedAt": "2026-12-15T17:16:28Z",
        "isPrivate": False,
    },
    {
        "name": "kernel-forge",
        "description": "Certified minimax kernels in a bytecode VM with Chebyshev proposals and exact Bernstein-hull certificates.",
        "primaryLanguage": {"name": "Python"},
        "updatedAt": "2026-12-15T21:49:27Z",
        "isPrivate": False,
    },
    {
        "name": "superspear",
        "description": "Symbolic regression engine discovering closed-form math kernels exported as WebAssembly, C99 and PyTorch.",
        "primaryLanguage": {"name": "TypeScript"},
        "updatedAt": "2026-12-15T22:15:31Z",
        "isPrivate": False,
    },
    {
        "name": "SpearVM",
        "description": "CPU SIMD math and neural-network kernels in C and Python. No GPU, no framework dependency.",
        "primaryLanguage": {"name": "C"},
        "updatedAt": "2026-12-13T18:16:53Z",
        "isPrivate": False,
    },
    {
        "name": "omega-inference",
        "description": "Exact integer decision certificates, bounded ensemble early stopping & adaptive categorical sampling.",
        "primaryLanguage": {"name": "Python"},
        "updatedAt": "2026-12-12T16:56:12Z",
        "isPrivate": False,
    },
    {
        "name": "xeno-u",
        "description": "XENO in C99: certified exact pruning, lossless BF16 codecs (FOULEK), Freivalds F(2^61-1) verification.",
        "primaryLanguage": {"name": "C"},
        "updatedAt": "2026-12-13T11:14:34Z",
        "isPrivate": False,
    },
]

IGNORED_DIR_NAMES: Set[str] = {
    "__pycache__",
    "node_modules",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".venv",
    "venv",
    "$RECYCLE.BIN",
    "System Volume Information",
}

# Subpaths inside .git to skip so git metadata stays fast while still ignoring
# heavy object packs and loose objects.
IGNORED_GIT_SUBDIRS: Set[str] = {
    "objects",
    "logs",
    "refs",
    "hooks",
}


def utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def local_now_str() -> str:
    return datetime.datetime.now().strftime("%H:%M:%S")


def format_bytes(num_bytes: int) -> str:
    if num_bytes < 0:
        return "0 B"
    units = ("B", "KB", "MB", "GB", "TB")
    val = float(num_bytes)
    for unit in units:
        if val < 1024.0 or unit == units[-1]:
            if unit == "B":
                return f"{int(val)} B"
            return f"{val:.1f} {unit}"
        val /= 1024.0
    return f"{num_bytes} B"


# ---------------------------------------------------------------------------
# System CPU / RAM Telemetry (Pure Stdlib: Win32 ctypes -> PowerShell -> POSIX)
# ---------------------------------------------------------------------------


class _FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", ctypes.c_uint32), ("dwHighDateTime", ctypes.c_uint32)]


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


class SystemMetricsCollector:
    """Collects CPU %, RAM usage, host info, and uptime using Python stdlib."""

    def __init__(self) -> None:
        self._prev_cpu: Optional[Tuple[int, int, int]] = None
        self._lock = threading.Lock()
        self._is_windows = os.name == "nt"
        if self._is_windows:
            # Prime baseline CPU counters for accurate delta calculation.
            self._prev_cpu = self._win32_cpu_times()

    @staticmethod
    def _ft_to_int(ft: _FILETIME) -> int:
        return (ft.dwHighDateTime << 32) | ft.dwLowDateTime

    def _win32_cpu_times(self) -> Optional[Tuple[int, int, int]]:
        try:
            idle = _FILETIME()
            kernel = _FILETIME()
            user = _FILETIME()
            ok = ctypes.windll.kernel32.GetSystemTimes(
                ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)
            )
            if not ok:
                return None
            return (self._ft_to_int(idle), self._ft_to_int(kernel), self._ft_to_int(user))
        except Exception:
            return None

    def _win32_cpu_percent(self) -> Optional[float]:
        with self._lock:
            now = self._win32_cpu_times()
            if now is None:
                return None
            prev = self._prev_cpu
            self._prev_cpu = now
            if prev is None:
                time.sleep(0.08)
                now2 = self._win32_cpu_times()
                if now2 is None:
                    return None
                prev = now
                self._prev_cpu = now2
                now = now2
            d_idle = now[0] - prev[0]
            d_kernel = now[1] - prev[1]
            d_user = now[2] - prev[2]
            total = d_kernel + d_user
            if total <= 0:
                return 0.0
            busy = max(0, total - d_idle)
            return round(min(100.0, max(0.0, (busy / total) * 100.0)), 1)

    @staticmethod
    def _win32_memory() -> Optional[Dict[str, Any]]:
        try:
            mem = _MEMORYSTATUSEX()
            mem.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            ok = ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem))
            if not ok:
                return None
            total = int(mem.ullTotalPhys)
            avail = int(mem.ullAvailPhys)
            used = max(0, total - avail)
            pct = round((used / total) * 100.0, 1) if total > 0 else float(mem.dwMemoryLoad)
            return {
                "total_bytes": total,
                "used_bytes": used,
                "available_bytes": avail,
                "percent": pct,
                "total_gb": round(total / (1024**3), 2),
                "used_gb": round(used / (1024**3), 2),
                "available_gb": round(avail / (1024**3), 2),
            }
        except Exception:
            return None

    @staticmethod
    def _win32_uptime_seconds() -> Optional[int]:
        try:
            ms = ctypes.windll.kernel32.GetTickCount64()
            return int(ms // 1000)
        except Exception:
            return None

    @staticmethod
    def _powershell_fallback() -> Dict[str, Any]:
        cmd = [
            "powershell",
            "-NoProfile",
            "-Command",
            (
                "$os = Get-CimInstance Win32_OperatingSystem; "
                "$cpu = (Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average; "
                "@{cpu=$cpu; total_kb=$os.TotalVisibleMemorySize; free_kb=$os.FreePhysicalMemory} | ConvertTo-Json -Compress"
            ),
        ]
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, timeout=6, check=False
            )
            if proc.returncode == 0 and proc.stdout.strip():
                data = json.loads(proc.stdout.strip())
                total = int(data.get("total_kb", 0)) * 1024
                free = int(data.get("free_kb", 0)) * 1024
                used = max(0, total - free)
                pct = round((used / total) * 100.0, 1) if total > 0 else 0.0
                return {
                    "cpu_percent": round(float(data.get("cpu") or 0.0), 1),
                    "memory": {
                        "total_bytes": total,
                        "used_bytes": used,
                        "available_bytes": free,
                        "percent": pct,
                        "total_gb": round(total / (1024**3), 2),
                        "used_gb": round(used / (1024**3), 2),
                        "available_gb": round(free / (1024**3), 2),
                    },
                    "source": "powershell-cim",
                }
        except Exception:
            pass
        return {}

    @staticmethod
    def _posix_memory() -> Optional[Dict[str, Any]]:
        meminfo = "/proc/meminfo"
        if not os.path.exists(meminfo):
            return None
        try:
            vals: Dict[str, int] = {}
            with open(meminfo, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 2:
                        vals[parts[0].rstrip(":")] = int(parts[1]) * 1024
            total = vals.get("MemTotal", 0)
            avail = vals.get("MemAvailable", vals.get("MemFree", 0))
            used = max(0, total - avail)
            pct = round((used / total) * 100.0, 1) if total > 0 else 0.0
            return {
                "total_bytes": total,
                "used_bytes": used,
                "available_bytes": avail,
                "percent": pct,
                "total_gb": round(total / (1024**3), 2),
                "used_gb": round(used / (1024**3), 2),
                "available_gb": round(avail / (1024**3), 2),
            }
        except Exception:
            return None

    def collect(self) -> Dict[str, Any]:
        cpu_pct: Optional[float] = None
        mem: Optional[Dict[str, Any]] = None
        uptime_sec: Optional[int] = None
        source = "stdlib"

        if self._is_windows:
            cpu_pct = self._win32_cpu_percent()
            mem = self._win32_memory()
            uptime_sec = self._win32_uptime_seconds()
            source = "win32-ctypes"
            if cpu_pct is None or mem is None:
                fb = self._powershell_fallback()
                if fb:
                    cpu_pct = fb.get("cpu_percent", cpu_pct)
                    mem = fb.get("memory", mem)
                    source = fb.get("source", source)
        else:
            mem = self._posix_memory()
            try:
                load1, _, _ = os.getloadavg()
                cores = os.cpu_count() or 1
                cpu_pct = round(min(100.0, (load1 / cores) * 100.0), 1)
                source = "posix-proc"
            except Exception:
                cpu_pct = 0.0

        return {
            "hostname": platform.node() or "localhost",
            "os": f"{platform.system()} {platform.release()}",
            "python": platform.python_version(),
            "cpu_cores": os.cpu_count() or 1,
            "cpu_percent": cpu_pct if cpu_pct is not None else 0.0,
            "memory": mem
            or {
                "total_bytes": 0,
                "used_bytes": 0,
                "available_bytes": 0,
                "percent": 0.0,
                "total_gb": 0.0,
                "used_gb": 0.0,
                "available_gb": 0.0,
            },
            "uptime_seconds": uptime_sec,
            "source": source,
        }


# ---------------------------------------------------------------------------
# SSE Fan-Out Broker
# ---------------------------------------------------------------------------


class EventBroker:
    """Thread-safe pub/sub fan-out for Server-Sent Events clients."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subscribers: Set[queue.Queue[Optional[Tuple[str, Dict[str, Any]]]]] = set()

    def subscribe(self) -> queue.Queue[Optional[Tuple[str, Dict[str, Any]]]]:
        q: queue.Queue[Optional[Tuple[str, Dict[str, Any]]]] = queue.Queue(
            maxsize=MAX_CLIENT_QUEUE
        )
        with self._lock:
            self._subscribers.add(q)
        return q

    def unsubscribe(self, q: queue.Queue[Optional[Tuple[str, Dict[str, Any]]]]) -> None:
        with self._lock:
            self._subscribers.discard(q)

    def publish(self, event_name: str, payload: Dict[str, Any]) -> None:
        with self._lock:
            subs = list(self._subscribers)
        for q in subs:
            try:
                q.put_nowait((event_name, payload))
            except queue.Full:
                # Drop oldest message so slow browsers never stall the watcher.
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    q.put_nowait((event_name, payload))
                except queue.Full:
                    pass

    def close_all(self) -> None:
        with self._lock:
            subs = list(self._subscribers)
        for q in subs:
            try:
                q.put_nowait(None)
            except queue.Full:
                pass

    def client_count(self) -> int:
        with self._lock:
            return len(self._subscribers)


# ---------------------------------------------------------------------------
# Live Documents Watcher & Telemetry State
# ---------------------------------------------------------------------------


class DashboardState:
    """Owns the live filesystem watcher, telemetry collector, and shared state."""

    def __init__(
        self,
        root_dir: str,
        git_repo: str = DEFAULT_GIT_REPO,
        gh_repo: str = DEFAULT_GH_REPO,
        poll_interval: float = DEFAULT_POLL_INTERVAL,
        telemetry_interval: float = DEFAULT_TELEMETRY_INTERVAL,
    ) -> None:
        self.root_dir = os.path.abspath(root_dir)
        self.git_repo = os.path.abspath(git_repo)
        self.gh_repo = gh_repo
        self.poll_interval = max(0.25, poll_interval)
        self.telemetry_interval = max(3.0, telemetry_interval)

        self.started_at = time.time()
        self.broker = EventBroker()
        self._sys_metrics = SystemMetricsCollector()

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._telemetry_wake = threading.Event()

        # Filesystem state
        self._events: Deque[Dict[str, Any]] = collections.deque(maxlen=MAX_EVENTS)
        self._event_seq = 0
        self._counts_by_type: Dict[str, int] = {"CREATED": 0, "MODIFIED": 0, "DELETED": 0}
        self._project_changes: Dict[str, int] = {}
        self._project_last_event: Dict[str, str] = {}
        self._project_file_counts: Dict[str, int] = {}
        self._watched_files = 0
        self._scan_count = 0
        self._last_scan_ms = 0.0
        self._scan_ready = False
        self._root_exists = os.path.isdir(self.root_dir)

        # Telemetry state
        self._telemetry: Dict[str, Any] = {
            "refreshed_at": None,
            "system": self._sys_metrics.collect(),
            "projects": [],
            "git": {
                "repo": self.git_repo,
                "branch": None,
                "dirty_count": 0,
                "commits": [],
                "available": False,
                "error": "Loading...",
            },
            "ci": {
                "repo": self.gh_repo,
                "runs": [],
                "available": False,
                "error": "Loading...",
            },
        }

        self._watcher_thread: Optional[threading.Thread] = None
        self._telemetry_thread: Optional[threading.Thread] = None

        # Ecosystem Constellation cache (60s TTL)
        self._ecosystem_lock = threading.Lock()
        self._ecosystem_cache: Optional[Dict[str, Any]] = None
        self._ecosystem_cached_at: float = 0.0

        # Live XL + XVM Runtime Arena (strict 2 MiB sliding window over 25-event slabs)
        self._xvm_arena = XVMEventArena(budget_bytes=2 * 1024 * 1024)
        self._xvm_pending_events: List[Dict[str, Any]] = []
        self._xvm_slab_seq = 0
        self._last_xl_us = 0.0

        # Lazy-initialized corpus cache for /api/lab/plato-rag
        self._plato_lock = threading.Lock()
        self._plato_cache: Optional[Dict[str, Any]] = None

    def start(self) -> None:
        self._watcher_thread = threading.Thread(
            target=self._watcher_loop, name="documents-watcher", daemon=True
        )
        self._telemetry_thread = threading.Thread(
            target=self._telemetry_loop, name="telemetry-poller", daemon=True
        )
        self._watcher_thread.start()
        self._telemetry_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._telemetry_wake.set()
        self.broker.close_all()
        if self._watcher_thread and self._watcher_thread.is_alive():
            self._watcher_thread.join(timeout=2.5)
        if self._telemetry_thread and self._telemetry_thread.is_alive():
            self._telemetry_thread.join(timeout=2.5)

    def trigger_telemetry_refresh(self) -> None:
        self._telemetry_wake.set()

    def clear_events(self) -> None:
        with self._lock:
            self._events.clear()
            self._counts_by_type = {"CREATED": 0, "MODIFIED": 0, "DELETED": 0}
            self._project_changes.clear()
            self._project_last_event.clear()

    # -- Fast os.scandir Recursive Scanner --

    def _scan_tree(self) -> Tuple[Dict[str, Tuple[int, int]], Dict[str, int]]:
        """
        Scan self.root_dir using os.scandir (fast on Windows because DirEntry.stat
        reads cached Win32 FindData without extra syscalls).

        Returns:
            files_map: {rel_path_posix: (mtime_ns, size_bytes)}
            project_file_counts: {top_level_folder: file_count}
        """
        files_map: Dict[str, Tuple[int, int]] = {}
        project_file_counts: Dict[str, int] = {}

        if not os.path.isdir(self.root_dir):
            return files_map, project_file_counts

        root_dir = self.root_dir
        stack: List[Tuple[str, str, str, bool]] = [(root_dir, "", "", False)]
        # Tuple: (abs_dir, rel_prefix, top_project, inside_dot_git)

        while stack and not self._stop_event.is_set():
            curr_dir, rel_prefix, top_proj, in_git = stack.pop()
            try:
                with os.scandir(curr_dir) as it:
                    for entry in it:
                        name = entry.name
                        try:
                            is_dir = entry.is_dir(follow_symlinks=False)
                        except OSError:
                            continue

                        if is_dir:
                            if name in IGNORED_DIR_NAMES:
                                continue
                            if in_git and name in IGNORED_GIT_SUBDIRS:
                                continue
                            next_in_git = in_git or (name == ".git")
                            next_rel = f"{rel_prefix}/{name}" if rel_prefix else name
                            next_proj = top_proj if top_proj else name
                            if not top_proj and name not in project_file_counts:
                                project_file_counts[name] = 0
                            stack.append((entry.path, next_rel, next_proj, next_in_git))
                        else:
                            try:
                                st = entry.stat(follow_symlinks=False)
                            except OSError:
                                continue
                            rel_path = f"{rel_prefix}/{name}" if rel_prefix else name
                            proj = top_proj if top_proj else "(root)"
                            files_map[rel_path] = (st.st_mtime_ns, st.st_size)
                            project_file_counts[proj] = project_file_counts.get(proj, 0) + 1
            except OSError:
                continue

        return files_map, project_file_counts

    def _watcher_loop(self) -> None:
        prev_files: Dict[str, Tuple[int, int]] = {}
        initialized = False

        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            self._root_exists = os.path.isdir(self.root_dir)
            curr_files, proj_counts = self._scan_tree()
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            if self._stop_event.is_set():
                break

            new_events: List[Dict[str, Any]] = []
            now_iso = utc_now_iso()
            now_local = local_now_str()
            now_ts = time.time()

            if initialized:
                # Detect CREATED & MODIFIED
                for rel_path, (mtime_ns, size) in curr_files.items():
                    old = prev_files.get(rel_path)
                    if old is None:
                        ev_type = "CREATED"
                    elif old[0] != mtime_ns or old[1] != size:
                        ev_type = "MODIFIED"
                    else:
                        continue
                    proj = rel_path.split("/", 1)[0] if "/" in rel_path else "(root)"
                    new_events.append(
                        {
                            "type": ev_type,
                            "path": rel_path,
                            "project": proj,
                            "size": size,
                            "size_human": format_bytes(size),
                            "timestamp": now_iso,
                            "time_local": now_local,
                            "ts": now_ts,
                        }
                    )

                # Detect DELETED
                for rel_path, (_, old_size) in prev_files.items():
                    if rel_path not in curr_files:
                        proj = rel_path.split("/", 1)[0] if "/" in rel_path else "(root)"
                        new_events.append(
                            {
                                "type": "DELETED",
                                "path": rel_path,
                                "project": proj,
                                "size": old_size,
                                "size_human": format_bytes(old_size),
                                "timestamp": now_iso,
                                "time_local": now_local,
                                "ts": now_ts,
                            }
                        )
            else:
                initialized = True

            prev_files = curr_files

            published_events: List[Dict[str, Any]] = []
            with self._lock:
                self._watched_files = len(curr_files)
                self._project_file_counts = proj_counts
                self._last_scan_ms = elapsed_ms
                self._scan_count += 1
                self._scan_ready = True

                for ev in new_events:
                    self._event_seq += 1
                    ev["id"] = self._event_seq
                    self._events.append(ev)
                    self._counts_by_type[ev["type"]] = (
                        self._counts_by_type.get(ev["type"], 0) + 1
                    )
                    proj = ev["project"]
                    self._project_changes[proj] = self._project_changes.get(proj, 0) + 1
                    self._project_last_event[proj] = ev["timestamp"]
                    published_events.append(ev)
                    self._xvm_pending_events.append(ev)

                batches_to_archive: List[Tuple[str, List[Dict[str, Any]]]] = []
                while len(self._xvm_pending_events) >= 25:
                    batch = self._xvm_pending_events[:25]
                    del self._xvm_pending_events[:25]
                    self._xvm_slab_seq += 1
                    batches_to_archive.append((f"fs-slab-{self._xvm_slab_seq:05d}", batch))

            for slab_key, batch in batches_to_archive:
                self._archive_xvm_slab(slab_key, batch)

            for ev in published_events:
                self.broker.publish("fs", ev)

            if published_events or self._scan_count == 1:
                self.broker.publish("stats", self._build_stats_summary())

            self._stop_event.wait(self.poll_interval)

    # -- Telemetry Collectors (Git, GitHub Actions, Active Projects, System) --

    def _collect_git_telemetry(self) -> Dict[str, Any]:
        repo = self.git_repo
        if not os.path.isdir(repo):
            return {
                "repo": repo,
                "branch": None,
                "dirty_count": 0,
                "commits": [],
                "available": False,
                "error": f"Repository directory not found: {repo}",
            }

        try:
            log_proc = subprocess.run(
                [
                    "git",
                    "-C",
                    repo,
                    "log",
                    "-n",
                    "5",
                    "--pretty=format:%h%x1f%an%x1f%ar%x1f%s",
                ],
                capture_output=True,
                text=True,
                timeout=6,
                check=False,
            )
            if log_proc.returncode != 0:
                return {
                    "repo": repo,
                    "branch": None,
                    "dirty_count": 0,
                    "commits": [],
                    "available": False,
                    "error": (log_proc.stderr or "git log failed").strip()[:180],
                }

            commits: List[Dict[str, str]] = []
            for line in log_proc.stdout.splitlines():
                parts = line.split("\x1f")
                if len(parts) == 4:
                    commits.append(
                        {
                            "hash": parts[0],
                            "author": parts[1],
                            "relative_time": parts[2],
                            "subject": parts[3],
                        }
                    )

            branch_proc = subprocess.run(
                ["git", "-C", repo, "rev-parse", "--abbrev-ref", "HEAD"],
                capture_output=True,
                text=True,
                timeout=4,
                check=False,
            )
            branch = branch_proc.stdout.strip() if branch_proc.returncode == 0 else "unknown"

            status_proc = subprocess.run(
                ["git", "-C", repo, "status", "--porcelain"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            dirty_count = (
                len([ln for ln in status_proc.stdout.splitlines() if ln.strip()])
                if status_proc.returncode == 0
                else 0
            )

            return {
                "repo": repo,
                "branch": branch,
                "dirty_count": dirty_count,
                "commits": commits,
                "available": True,
                "error": None,
            }
        except FileNotFoundError:
            return {
                "repo": repo,
                "branch": None,
                "dirty_count": 0,
                "commits": [],
                "available": False,
                "error": "git CLI not found in PATH",
            }
        except Exception as exc:
            return {
                "repo": repo,
                "branch": None,
                "dirty_count": 0,
                "commits": [],
                "available": False,
                "error": str(exc)[:180],
            }

    def _collect_ci_telemetry(self) -> Dict[str, Any]:
        fields = (
            "databaseId,name,displayTitle,status,conclusion,"
            "headBranch,event,createdAt,updatedAt,url"
        )
        try:
            proc = subprocess.run(
                [
                    "gh",
                    "run",
                    "list",
                    "--repo",
                    self.gh_repo,
                    "--limit",
                    "5",
                    "--json",
                    fields,
                ],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if proc.returncode != 0:
                err = (proc.stderr or proc.stdout or "gh run list failed").strip()
                return {
                    "repo": self.gh_repo,
                    "runs": [],
                    "available": False,
                    "error": err[:180],
                }
            runs = json.loads(proc.stdout or "[]")
            return {
                "repo": self.gh_repo,
                "runs": runs if isinstance(runs, list) else [],
                "available": True,
                "error": None,
            }
        except FileNotFoundError:
            return {
                "repo": self.gh_repo,
                "runs": [],
                "available": False,
                "error": "GitHub CLI (gh) not installed",
            }
        except subprocess.TimeoutExpired:
            return {
                "repo": self.gh_repo,
                "runs": [],
                "available": False,
                "error": "gh run list timed out",
            }
        except Exception as exc:
            return {
                "repo": self.gh_repo,
                "runs": [],
                "available": False,
                "error": str(exc)[:180],
            }

    def _archive_xvm_slab(self, slab_key: str, events_batch: List[Dict[str, Any]]) -> None:
        """Archive a batch of 25 live filesystem events into the 2 MiB XVM slab arena."""
        try:
            raw = json.dumps(events_batch, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            arena = self._xvm_arena
            if hasattr(arena, "put_slab"):
                arena.put_slab(slab_key, raw)
            elif hasattr(arena, "archive_slab"):
                arena.archive_slab(slab_key, raw)
            elif hasattr(arena, "put"):
                arena.put(slab_key, raw)
            elif hasattr(arena, "append"):
                arena.append(raw)
            # Verify round-trip SHA-256 bit-exact restore on archive
            if hasattr(arena, "get_slab"):
                arena.get_slab(slab_key)
            elif hasattr(arena, "restore_slab"):
                arena.restore_slab(slab_key)
            elif hasattr(arena, "get"):
                arena.get(slab_key)
        except Exception:
            pass

    def _build_xl_xvm_telemetry(self) -> Dict[str, Any]:
        """Collect normalized live XL backend + XVM arena stats."""
        try:
            backend = str(xl_backend_name())
        except Exception:
            backend = "xl-py-parity"

        raw_stats: Dict[str, Any] = {}
        try:
            st = self._xvm_arena.stats()
            if isinstance(st, dict):
                raw_stats = st
        except Exception:
            raw_stats = {}

        budget = int(raw_stats.get("budget_bytes", 2 * 1024 * 1024))
        resident = int(
            raw_stats.get("resident_bytes", raw_stats.get("compressed_bytes", 0))
        )
        slabs = int(
            raw_stats.get(
                "slabs",
                raw_stats.get("slab_count", raw_stats.get("resident_slabs", 0)),
            )
        )
        evictions = int(raw_stats.get("evictions", raw_stats.get("eviction_count", 0)))
        sha_checks = int(
            raw_stats.get(
                "sha256_verifications",
                raw_stats.get("verifications", raw_stats.get("sha256_checks", 0)),
            )
        )
        raw_bytes = int(raw_stats.get("raw_bytes", 0))
        ratio = float(
            raw_stats.get(
                "compression_ratio",
                round(raw_bytes / float(resident), 2) if resident > 0 else 1.0,
            )
        )

        normalized_arena = {
            "budget_bytes": budget,
            "resident_bytes": resident,
            "compressed_bytes": int(raw_stats.get("compressed_bytes", resident)),
            "raw_bytes": raw_bytes,
            "slabs": slabs,
            "total_slabs_archived": int(raw_stats.get("total_slabs_archived", self._xvm_slab_seq)),
            "pending_events": len(self._xvm_pending_events),
            "evictions": evictions,
            "sha256_verifications": sha_checks,
            "compression_ratio": ratio,
        }
        return {
            "backend": backend,
            "arena": normalized_arena,
            "xl_us": round(self._last_xl_us, 2),
        }

    def _build_projects_summary(self) -> List[Dict[str, Any]]:
        with self._lock:
            all_names = set(self._project_file_counts.keys()) | set(
                self._project_changes.keys()
            )
            items = []
            for name in all_names:
                items.append(
                    {
                        "name": name,
                        "changes": self._project_changes.get(name, 0),
                        "files": self._project_file_counts.get(name, 0),
                        "last_event": self._project_last_event.get(name),
                    }
                )
        items.sort(key=lambda x: (-x["changes"], -x["files"], x["name"].lower()))

        if items:
            counts_vec = [float(it["changes"] if it["changes"] > 0 else it["files"]) for it in items]
            kb_vec = [float(it["files"]) * 4.0 for it in items]
            t0 = time.perf_counter()
            try:
                res = xl_heatmap_rank(counts_vec, kb_vec)
                if isinstance(res, tuple) and len(res) >= 2:
                    weights, anomalies = res[0], res[1]
                elif isinstance(res, dict):
                    weights = res.get("weights", [])
                    anomalies = res.get("anomalies", [])
                else:
                    weights = list(res) if res is not None else []
                    anomalies = [False] * len(items)
            except Exception:
                weights = [0.0] * len(items)
                anomalies = [False] * len(items)
            self._last_xl_us = (time.perf_counter() - t0) * 1e6
            for i, it in enumerate(items):
                it["xl_weight"] = float(weights[i]) if i < len(weights) else 0.0
                it["xl_anomaly"] = bool(anomalies[i]) if i < len(anomalies) else False
        return items

    def _telemetry_loop(self) -> None:
        while not self._stop_event.is_set():
            self._telemetry_wake.clear()
            sys_info = self._sys_metrics.collect()
            git_info = self._collect_git_telemetry()
            ci_info = self._collect_ci_telemetry()
            projects = self._build_projects_summary()
            xl_xvm = self._build_xl_xvm_telemetry()

            payload = {
                "refreshed_at": utc_now_iso(),
                "refreshed_local": local_now_str(),
                "system": sys_info,
                "projects": projects,
                "git": git_info,
                "ci": ci_info,
                "xl_xvm": xl_xvm,
            }
            with self._lock:
                self._telemetry = payload

            self.broker.publish("telemetry", payload)
            self._telemetry_wake.wait(self.telemetry_interval)

    def _build_stats_summary(self) -> Dict[str, Any]:
        with self._lock:
            total_events = sum(self._counts_by_type.values())
            active_projects = sum(1 for v in self._project_changes.values() if v > 0)
            total_projects = len(
                set(self._project_file_counts.keys()) | set(self._project_changes.keys())
            )
            return {
                "total_events": total_events,
                "counts_by_type": dict(self._counts_by_type),
                "active_projects": active_projects,
                "total_projects": total_projects,
                "watched_files": self._watched_files,
                "scan_ready": self._scan_ready,
                "last_scan_ms": self._last_scan_ms,
                "scan_count": self._scan_count,
                "sse_clients": self.broker.client_count(),
            }

    def get_telemetry(self) -> Dict[str, Any]:
        with self._lock:
            snap = dict(self._telemetry)
        # Always include up-to-the-second project counters and XL+XVM runtime stats.
        snap["projects"] = self._build_projects_summary()
        snap["xl_xvm"] = self._build_xl_xvm_telemetry()
        return snap

    def _enrich_ecosystem_repos(
        self, raw_repos: List[Dict[str, Any]], owner: str
    ) -> List[Dict[str, Any]]:
        order_idx = {name: i for i, name in enumerate(XENO_CONSTELLATION_ORDER)}
        enriched: List[Dict[str, Any]] = []
        for repo in raw_repos:
            if not isinstance(repo, dict):
                continue
            if repo.get("isPrivate", False):
                continue
            name = str(repo.get("name") or "").strip()
            if not name:
                continue
            lang_obj = repo.get("primaryLanguage")
            lang = (
                lang_obj.get("name")
                if isinstance(lang_obj, dict) and lang_obj.get("name")
                else "Multi"
            )
            meta = XENO_CONSTELLATION_META.get(name)
            enriched.append(
                {
                    "name": name,
                    "owner": owner,
                    "url": f"https://github.com/{owner}/{name}",
                    "description": str(repo.get("description") or "").strip(),
                    "language": lang,
                    "updatedAt": str(repo.get("updatedAt") or ""),
                    "constellation": meta is not None,
                    "synergy": meta["synergy"] if meta else "Public Ecosystem Repo",
                    "role": meta["role"] if meta else "Companion",
                    "accent": meta["accent"] if meta else "#94a3b8",
                }
            )
        enriched.sort(
            key=lambda r: (
                0 if r["constellation"] else 1,
                order_idx.get(r["name"], 999),
                r["name"].lower(),
            )
        )
        return enriched

    def get_ecosystem(self, force_refresh: bool = False) -> Dict[str, Any]:
        now = time.monotonic()
        with self._ecosystem_lock:
            if (
                not force_refresh
                and self._ecosystem_cache is not None
                and (now - self._ecosystem_cached_at) < ECOSYSTEM_CACHE_TTL
            ):
                return dict(self._ecosystem_cache)

        owner = (
            self.gh_repo.split("/", 1)[0]
            if "/" in self.gh_repo
            else DEFAULT_ECOSYSTEM_OWNER
        )
        source = "gh-cli"
        error_msg: Optional[str] = None
        raw_repos: List[Dict[str, Any]] = []

        try:
            proc = subprocess.run(
                [
                    "gh",
                    "repo",
                    "list",
                    owner,
                    "--limit",
                    "15",
                    "--json",
                    "name,description,updatedAt,primaryLanguage,isPrivate",
                ],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                parsed = json.loads(proc.stdout)
                if isinstance(parsed, list) and parsed:
                    raw_repos = parsed
                else:
                    source = "static-fallback"
                    error_msg = "gh returned empty repository list"
            else:
                source = "static-fallback"
                error_msg = (proc.stderr or proc.stdout or "gh repo list failed").strip()[:180]
        except FileNotFoundError:
            source = "static-fallback"
            error_msg = "GitHub CLI (gh) not installed — showing curated XENO constellation"
        except subprocess.TimeoutExpired:
            source = "static-fallback"
            error_msg = "gh repo list timed out — showing curated XENO constellation"
        except Exception as exc:
            source = "static-fallback"
            error_msg = f"{str(exc)[:140]} — showing curated XENO constellation"

        if not raw_repos:
            raw_repos = list(STATIC_ECOSYSTEM_FALLBACK)

        repos = self._enrich_ecosystem_repos(raw_repos, owner)
        constellation_count = sum(1 for r in repos if r["constellation"])
        payload: Dict[str, Any] = {
            "owner": owner,
            "source": source,
            "error": error_msg,
            "cached_at": utc_now_iso(),
            "cached_local": local_now_str(),
            "ttl_seconds": int(ECOSYSTEM_CACHE_TTL),
            "constellation_count": constellation_count,
            "total_public": len(repos),
            "repos": repos,
        }

        with self._ecosystem_lock:
            self._ecosystem_cache = payload
            self._ecosystem_cached_at = time.monotonic()

        return dict(payload)

    def run_showcase(self, name: str) -> Tuple[int, Dict[str, Any]]:
        key = str(name or "").strip()
        spec = SHOWCASE_WHITELIST.get(key)
        if spec is None:
            return (
                int(HTTPStatus.BAD_REQUEST),
                {
                    "error": "Showcase not in whitelist",
                    "allowed": list(SHOWCASE_WHITELIST.keys()),
                    "rc": -1,
                },
            )

        script_path = os.path.abspath(os.path.join(self.git_repo, spec["rel_path"]))
        allowed_dir = os.path.abspath(os.path.join(self.git_repo, "examples", "showcase"))
        # Strict containment check — never allow path traversal outside examples/showcase
        if os.path.commonpath([allowed_dir, script_path]) != allowed_dir or not os.path.isfile(script_path):
            return (
                int(HTTPStatus.NOT_FOUND),
                {
                    "name": key,
                    "label": spec["label"],
                    "error": f"Showcase script not found: {spec['rel_path']}",
                    "rc": -1,
                },
            )

        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        existing_py = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            f"{self.git_repo}{os.pathsep}{existing_py}" if existing_py else self.git_repo
        )

        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                [sys.executable, script_path],
                cwd=self.git_repo,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=120,
                check=False,
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return (
                int(HTTPStatus.OK),
                {
                    "name": key,
                    "label": spec["label"],
                    "script": spec["rel_path"].replace("\\", "/"),
                    "rc": int(proc.returncode),
                    "elapsed_ms": elapsed_ms,
                    "stdout": proc.stdout or "",
                    "stderr": proc.stderr or "",
                    "timestamp": utc_now_iso(),
                },
            )
        except subprocess.TimeoutExpired:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return (
                int(HTTPStatus.OK),
                {
                    "name": key,
                    "label": spec["label"],
                    "script": spec["rel_path"].replace("\\", "/"),
                    "rc": -1,
                    "elapsed_ms": elapsed_ms,
                    "stdout": "",
                    "stderr": "Showcase execution timed out after 120s.",
                    "timestamp": utc_now_iso(),
                },
            )
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return (
                int(HTTPStatus.INTERNAL_SERVER_ERROR),
                {
                    "name": key,
                    "label": spec["label"],
                    "script": spec["rel_path"].replace("\\", "/"),
                    "rc": -1,
                    "elapsed_ms": elapsed_ms,
                    "stdout": "",
                    "stderr": str(exc)[:300],
                    "timestamp": utc_now_iso(),
                },
            )

    def _ensure_xeno_py_path(self) -> None:
        xeno_py_dir = os.path.join(self.git_repo, "xeno_py")
        if os.path.isdir(xeno_py_dir) and xeno_py_dir not in sys.path:
            sys.path.insert(0, xeno_py_dir)

    def run_lab_tfq_freivalds(self, size: int = 128) -> Tuple[int, Dict[str, Any]]:
        """Run live BF16 XENO-TFQ + Freivalds F_{2^61-1} Vault & 1-Bit Tamper Test."""
        if size not in (64, 128, 256):
            return (
                int(HTTPStatus.BAD_REQUEST),
                {"status": "ERROR", "error": "size must be one of 64, 128, 256"},
            )

        t0 = time.perf_counter()
        try:
            self._ensure_xeno_py_path()
            import numpy as np
            from xeno_py.tfq import encode_tfq, decode_tfq_tier1, decode_tfq_exact
            from xeno_py.proof_ledger import freivalds_certify_matmul, merkle_root_sha256

            # 1) BF16 XENO-TFQ dual-tier lossless pack & exact restore
            rng = np.random.default_rng(2765 + size)
            w_f32 = (rng.standard_normal((size, size)) * 0.025).astype(np.float32)
            w_u16 = (w_f32.view(np.uint32) >> 16).astype(np.uint16)

            t_tfq0 = time.perf_counter()
            blob = encode_tfq(w_u16, seed=2765)
            w_t1 = decode_tfq_tier1(blob).reshape((size, size))
            w_exact = decode_tfq_exact(blob)
            tfq_ms = round((time.perf_counter() - t_tfq0) * 1e3, 2)

            memcmp_zero = bool(np.array_equal(w_u16, w_exact))
            w_bf16_as_f32 = (w_u16.astype(np.uint32) << 16).view(np.float32)
            tier1_rmse = float(np.sqrt(np.mean((w_bf16_as_f32 - w_t1) ** 2)))
            raw_bytes = int(w_u16.nbytes)
            tfq_bytes = int(len(blob))
            ratio_pct = round(100.0 * tfq_bytes / float(raw_bytes), 2) if raw_bytes else 100.0

            # 2) Merkle SHA-256 root + 1-bit blob tamper detection
            root_clean = merkle_root_sha256([blob])
            tampered_blob = bytearray(blob)
            tampered_blob[len(tampered_blob) // 2] ^= 0x01
            root_tampered = merkle_root_sha256([bytes(tampered_blob)])
            merkle_tamper_rejected = bool(root_tampered != root_clean)

            # 3) Freivalds F_{2^61-1} matmul certificate (clean PASS + 1-bit flip REJECTED)
            t_fr0 = time.perf_counter()
            A = rng.integers(-64, 64, size=(size, size), dtype=np.int64)
            B = rng.integers(-64, 64, size=(size, size), dtype=np.int64)
            C_clean = A @ B
            res_clean = freivalds_certify_matmul(A, B, C_clean, rounds=4, seed=2765)

            C_tampered = C_clean.copy()
            mid = size // 2
            C_tampered[mid, mid] ^= 1
            res_tampered = freivalds_certify_matmul(A, B, C_tampered, rounds=4, seed=2765)
            freivalds_ms = round((time.perf_counter() - t_fr0) * 1e3, 2)

            clean_pass = bool(res_clean.get("verified") is True)
            tamper_rejected = bool(res_tampered.get("verified") is False)
            all_ok = memcmp_zero and clean_pass and tamper_rejected and merkle_tamper_rejected

            elapsed_ms = round((time.perf_counter() - t0) * 1e3, 2)
            return (
                int(HTTPStatus.OK),
                {
                    "status": "PASS" if all_ok else "FAIL",
                    "size": size,
                    "shape": [size, size],
                    "tfq": {
                        "raw_bytes": raw_bytes,
                        "tfq_bytes": tfq_bytes,
                        "ratio_pct": ratio_pct,
                        "savings_pct": round(100.0 - ratio_pct, 2),
                        "tier1_rmse": round(tier1_rmse, 6),
                        "memcmp_zero": memcmp_zero,
                        "elapsed_ms": tfq_ms,
                    },
                    "freivalds": {
                        "field": "F_{2^61-1}",
                        "rounds": 4,
                        "false_accept_bound": str(res_clean.get("false_accept_bound", "2^-244")),
                        "clean_verified": clean_pass,
                        "tamper_bit_pos": [mid, mid],
                        "tamper_verified": bool(res_tampered.get("verified")),
                        "tamper_rejected": tamper_rejected,
                        "elapsed_ms": freivalds_ms,
                    },
                    "merkle": {
                        "root_clean": root_clean,
                        "root_tampered": root_tampered,
                        "tamper_rejected": merkle_tamper_rejected,
                    },
                    "elapsed_ms": elapsed_ms,
                    "timestamp": utc_now_iso(),
                },
            )
        except Exception as exc:
            return (
                int(HTTPStatus.INTERNAL_SERVER_ERROR),
                {
                    "status": "ERROR",
                    "error": f"TFQ+Freivalds lab error: {str(exc)[:300]}",
                    "elapsed_ms": round((time.perf_counter() - t0) * 1e3, 2),
                    "timestamp": utc_now_iso(),
                },
            )

    def _get_plato_lab_corpus(self) -> Dict[str, Any]:
        with self._plato_lock:
            if self._plato_cache is not None:
                return self._plato_cache

        self._ensure_xeno_py_path()
        import numpy as np
        from xeno_py.plato_private import fwht_rotate
        from xeno_py.kv_bridge import fit_kv_bridge

        docs_meta = [
            ("RUNBOOK-01", "Database failover procedure: promote replica us-east-2b and drain PgBouncer."),
            ("SEC-POL-04", "Cryptographic key rotation: rotate tenant FWHT seeds every 30 days with 0 downtime."),
            ("API-SPEC-9", "Rate-limiting middleware: 1,200 req/min sliding window per API key with 429 Retry-After."),
            ("INC-2026-7", "Postmortem: T4 PCIe contention resolved via pinned double-buffered H2D streaming."),
            ("ARCH-LLM-2", "Lossless BF16 model vault: XENO-TFQ packs 4-bit preview + exact v7 XOR residual."),
            ("BILLING-12", "Invoice reconciliation: verify Stripe webhook HMAC-SHA256 signatures before ledger commit."),
            ("K8S-OPS-03", "Pod eviction guard: set PriorityClass system-cluster-critical on ingress controllers."),
            ("ML-EVAL-08", "Exact pruning gate: assert 0 false negatives and 0 argmax drift against dense oracle."),
        ]

        rng = np.random.default_rng(2765)
        n_docs, d_a, d_b = 2048, 64, 128
        seed_base = 1001
        docs_a = rng.standard_normal((n_docs, d_a)).astype(np.float32)
        docs_a /= np.linalg.norm(docs_a, axis=1, keepdims=True)

        server_index_enc = fwht_rotate(docs_a, seed=seed_base)
        server_sha256 = hashlib.sha256(server_index_enc.tobytes()).hexdigest()

        Q_true, _ = np.linalg.qr(rng.standard_normal((d_b, d_a)))
        docs_b_anchors = (docs_a[:256] @ Q_true.T).astype(np.float32)
        bridge = fit_kv_bridge(docs_a[:256], docs_b_anchors)

        cache = {
            "docs_meta": docs_meta,
            "docs_a": docs_a,
            "d_a": d_a,
            "d_b": d_b,
            "n_docs": n_docs,
            "seed_base": seed_base,
            "server_index_enc": server_index_enc,
            "server_sha256": server_sha256,
            "Q_true": Q_true.astype(np.float32),
            "bridge": bridge,
        }
        with self._plato_lock:
            self._plato_cache = cache
        return cache

    def run_lab_plato_rag(
        self,
        query: str = "",
        doc_idx: Optional[int] = None,
        ortho_seed: int = 2026,
    ) -> Tuple[int, Dict[str, Any]]:
        """Run live Private RAG + Adjoint Plato's Key Rotation + 64D->128D KV Bridge search."""
        t0 = time.perf_counter()
        try:
            self._ensure_xeno_py_path()
            import numpy as np
            from xeno_py.plato_private import fwht_rotate, rotate_query

            cache = self._get_plato_lab_corpus()
            docs_meta = cache["docs_meta"]
            docs_a = cache["docs_a"]
            d_a = cache["d_a"]
            d_b = cache["d_b"]
            seed_base = cache["seed_base"]
            server_index_enc = cache["server_index_enc"]
            Q_true = cache["Q_true"]
            bridge = cache["bridge"]

            seed_val = int(ortho_seed) if int(ortho_seed) > 0 else 2026
            query_clean = str(query or "").strip()

            # Match query text against the 8 enterprise docs if provided; otherwise use doc_idx
            target_idx = 1 if doc_idx is None else max(0, min(len(docs_meta) - 1, int(doc_idx)))
            matched_by = "doc_selector"
            if query_clean:
                q_tokens = [tok for tok in query_clean.lower().replace("-", " ").split() if len(tok) >= 2]
                best_score = 0
                best_i = target_idx
                for i, (did, dtext) in enumerate(docs_meta):
                    hay = f"{did} {dtext}".lower().replace("-", " ")
                    sc = sum(1 for tok in q_tokens if tok in hay)
                    if sc > best_score:
                        best_score = sc
                        best_i = i
                if best_score > 0:
                    target_idx = best_i
                    matched_by = "query_keywords"

            # Deterministic noisy query vector around target doc
            q_rng = np.random.default_rng(2765 + target_idx * 31 + seed_val)
            q_raw = (docs_a[target_idx] + 0.06 * q_rng.standard_normal(d_a)).astype(np.float32)
            q_raw /= np.linalg.norm(q_raw)

            # Plaintext reference scores
            plain_scores = docs_a @ q_raw
            plain_top1 = int(np.argmax(plain_scores))

            # Private rotated query (0 server index rewrites!)
            q_enc = fwht_rotate(q_raw, seed=seed_val)
            q_for_server = rotate_query(q_enc, seed_old=seed_base, seed_new=seed_val, orig_dim=d_a)
            rot_scores = server_index_enc @ q_for_server
            rot_top1 = int(np.argmax(rot_scores))
            rot_cosine = float(rot_scores[rot_top1])
            max_isometry_err = float(np.max(np.abs(plain_scores - rot_scores)))
            server_intact = hashlib.sha256(server_index_enc.tobytes()).hexdigest() == cache["server_sha256"]

            # Cross-model 64D -> 128D Adjoint Plato KV Bridge (0 vectors re-embedded)
            q_b = (docs_a[target_idx] @ Q_true.T + 0.05 * q_rng.standard_normal(d_b)).astype(np.float32)
            q_a_adj = bridge.adjoint_query(q_b)
            q_a_adj_norm = q_a_adj / (np.linalg.norm(q_a_adj) + 1e-12)
            q_b_priv = fwht_rotate(q_a_adj_norm, seed=seed_base)
            cross_scores = server_index_enc @ q_b_priv
            cross_top1 = int(np.argmax(cross_scores))
            cross_cosine = float(cross_scores[cross_top1])

            hit_private = (rot_top1 == plain_top1 == target_idx) and server_intact
            hit_cross = cross_top1 == target_idx
            all_ok = hit_private and hit_cross

            doc_id, doc_text = docs_meta[rot_top1] if rot_top1 < len(docs_meta) else (f"DOC-{rot_top1}", "")
            cross_id, cross_text = docs_meta[cross_top1] if cross_top1 < len(docs_meta) else (f"DOC-{cross_top1}", "")

            elapsed_ms = round((time.perf_counter() - t0) * 1e3, 2)
            return (
                int(HTTPStatus.OK),
                {
                    "status": "PASS" if all_ok else "FAIL",
                    "query": query_clean or doc_id,
                    "matched_by": matched_by,
                    "corpus_docs": cache["n_docs"],
                    "seed_server": seed_base,
                    "ortho_seed": seed_val,
                    "server_rewrites": 0,
                    "server_index_intact": server_intact,
                    "retrieved": {
                        "index": rot_top1,
                        "id": doc_id,
                        "text": doc_text,
                        "cosine": round(rot_cosine, 6),
                        "plaintext_top1": plain_top1,
                        "exact_hit": hit_private,
                    },
                    "isometry_error": float(f"{max_isometry_err:.3e}"),
                    "isometry_error_str": f"{max_isometry_err:.2e}",
                    "cross_model": {
                        "from_dim": d_a,
                        "to_dim": d_b,
                        "zero_rebuild": True,
                        "retrieved_index": cross_top1,
                        "id": cross_id,
                        "text": cross_text,
                        "cosine": round(cross_cosine, 6),
                        "exact_hit": hit_cross,
                    },
                    "elapsed_ms": elapsed_ms,
                    "timestamp": utc_now_iso(),
                },
            )
        except Exception as exc:
            return (
                int(HTTPStatus.INTERNAL_SERVER_ERROR),
                {
                    "status": "ERROR",
                    "error": f"Plato Private RAG lab error: {str(exc)[:300]}",
                    "elapsed_ms": round((time.perf_counter() - t0) * 1e3, 2),
                    "timestamp": utc_now_iso(),
                },
            )

    def get_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            events_list = list(self._events)
            telemetry_snap = dict(self._telemetry)
            counts_by_type = dict(self._counts_by_type)
            watched_files = self._watched_files
            scan_ready = self._scan_ready
            last_scan_ms = self._last_scan_ms
            scan_count = self._scan_count
            root_exists = self._root_exists
            active_projects = sum(1 for v in self._project_changes.values() if v > 0)
            total_projects = len(
                set(self._project_file_counts.keys()) | set(self._project_changes.keys())
            )

        projects = self._build_projects_summary()
        xl_xvm = self._build_xl_xvm_telemetry()
        telemetry_snap["projects"] = projects
        telemetry_snap["xl_xvm"] = xl_xvm

        return {
            "status": "ok",
            "server_time": utc_now_iso(),
            "uptime_seconds": int(time.time() - self.started_at),
            "root": self.root_dir,
            "root_exists": root_exists,
            "poll_interval": self.poll_interval,
            "telemetry_interval": self.telemetry_interval,
            "stats": {
                "total_events": sum(counts_by_type.values()),
                "counts_by_type": counts_by_type,
                "active_projects": active_projects,
                "total_projects": total_projects,
                "watched_files": watched_files,
                "scan_ready": scan_ready,
                "last_scan_ms": last_scan_ms,
                "scan_count": scan_count,
                "sse_clients": self.broker.client_count(),
            },
            "projects": projects,
            "events": events_list,
            "telemetry": telemetry_snap,
            "xl_xvm": xl_xvm,
        }


# ---------------------------------------------------------------------------
# HTTP Server & Request Handler
# ---------------------------------------------------------------------------


class DashboardHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: Tuple[str, int],
        state: DashboardState,
    ) -> None:
        self.state = state
        super().__init__(server_address, DashboardRequestHandler)

    def shutdown(self) -> None:
        self.state.broker.close_all()
        super().shutdown()


class DashboardRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        # Suppress noisy per-request stderr logs unless verbose debugging is enabled.
        return

    def _send_json(self, payload: Dict[str, Any], status: int = HTTPStatus.OK) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)
        self.close_connection = True

    def _send_html(self, html: str, status: int = HTTPStatus.OK) -> None:
        raw = html.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)
        self.close_connection = True

    def _handle_sse(self) -> None:
        state: DashboardState = self.server.state  # type: ignore[attr-defined]
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache, no-transform")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        q = state.broker.subscribe()
        try:
            # Send immediate initial snapshot over SSE.
            init_payload = json.dumps(state.get_snapshot(), ensure_ascii=False)
            self.wfile.write(f"event: snapshot\ndata: {init_payload}\n\n".encode("utf-8"))
            self.wfile.flush()

            last_keepalive = time.monotonic()
            while not state._stop_event.is_set():
                try:
                    item = q.get(timeout=1.0)
                except queue.Empty:
                    if time.monotonic() - last_keepalive >= 15.0:
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                        last_keepalive = time.monotonic()
                    continue

                if item is None:
                    break

                ev_name, payload = item
                data_str = json.dumps(payload, ensure_ascii=False)
                msg = f"event: {ev_name}\ndata: {data_str}\n\n".encode("utf-8")
                self.wfile.write(msg)
                self.wfile.flush()
                last_keepalive = time.monotonic()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass
        finally:
            state.broker.unsubscribe(q)
            self.close_connection = True

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        state: DashboardState = self.server.state  # type: ignore[attr-defined]

        if path == "/" or path == "/index.html":
            self._send_html(DASHBOARD_HTML)
        elif path == "/portal/xvm":
            self._send_html(PORTAL_XVM_HTML)
        elif path == "/portal/showcases":
            self._send_html(PORTAL_SHOWCASES_HTML)
        elif path == "/portal/ecosystem":
            self._send_html(PORTAL_ECOSYSTEM_HTML)
        elif path == "/portal/ci":
            self._send_html(PORTAL_CI_HTML)
        elif path == "/portal/lab":
            self._send_html(PORTAL_LAB_HTML)
        elif path == "/portal/plato":
            self._send_html(PORTAL_PLATO_HTML)
        elif path == "/assets/xeno_icons_sheet.png":
            asset_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "xeno_icons_sheet.png")
            if os.path.isfile(asset_path):
                with open(asset_path, "rb") as fh:
                    blob = fh.read()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(blob)))
                self.send_header("Cache-Control", "public, max-age=3600")
                self.end_headers()
                self.wfile.write(blob)
            else:
                self._send_json({"error": "Spritesheet not found"}, status=HTTPStatus.NOT_FOUND)
        elif path == "/api/snapshot":
            self._send_json(state.get_snapshot())
        elif path == "/api/telemetry":
            self._send_json(state.get_telemetry())
        elif path == "/api/ecosystem":
            qs = urllib.parse.parse_qs(parsed.query)
            force = qs.get("refresh", ["0"])[0] in ("1", "true", "yes")
            self._send_json(state.get_ecosystem(force_refresh=force))
        elif path == "/api/health":
            self._send_json({"status": "ok", "time": utc_now_iso()})
        elif path == "/events":
            self._handle_sse()
        else:
            self._send_json({"error": "Not found", "path": path}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        state: DashboardState = self.server.state  # type: ignore[attr-defined]

        # Read request body cleanly (capped at 64 KiB) for HTTP/1.1 compliance.
        length = int(self.headers.get("Content-Length", "0") or "0")
        raw_body = b""
        if length > 0:
            to_read = min(length, 65536)
            raw_body = self.rfile.read(to_read)
            if length > to_read:
                self.rfile.read(length - to_read)

        if path == "/api/telemetry/refresh":
            state.trigger_telemetry_refresh()
            self._send_json({"status": "refresh_triggered"})
        elif path == "/api/clear":
            state.clear_events()
            self._send_json({"status": "cleared"})
        elif path == "/api/run-showcase":
            name = ""
            if raw_body:
                ct = (self.headers.get("Content-Type") or "").lower()
                text_body = raw_body.decode("utf-8", errors="replace").strip()
                if "application/json" in ct or text_body.startswith("{"):
                    try:
                        data = json.loads(text_body)
                        if isinstance(data, dict):
                            name = str(data.get("name") or "")
                    except json.JSONDecodeError:
                        name = ""
                else:
                    form = urllib.parse.parse_qs(text_body)
                    name = form.get("name", [""])[0]
            if not name and parsed.query:
                qs = urllib.parse.parse_qs(parsed.query)
                name = qs.get("name", [""])[0]
            status, payload = state.run_showcase(name)
            self._send_json(payload, status=status)
        elif path == "/api/lab/tfq-freivalds":
            size = 128
            if raw_body:
                text_body = raw_body.decode("utf-8", errors="replace").strip()
                try:
                    data = json.loads(text_body)
                    if isinstance(data, dict) and data.get("size") is not None:
                        size = int(data["size"])
                except (ValueError, TypeError, json.JSONDecodeError):
                    pass
            elif parsed.query:
                qs = urllib.parse.parse_qs(parsed.query)
                if "size" in qs:
                    try:
                        size = int(qs["size"][0])
                    except ValueError:
                        pass
            status, payload = state.run_lab_tfq_freivalds(size=size)
            self._send_json(payload, status=status)
        elif path == "/api/lab/plato-rag":
            query_txt = ""
            doc_idx: Optional[int] = None
            ortho_seed = 2026
            if raw_body:
                text_body = raw_body.decode("utf-8", errors="replace").strip()
                try:
                    data = json.loads(text_body)
                    if isinstance(data, dict):
                        query_txt = str(data.get("query") or "")
                        if data.get("doc_idx") is not None:
                            doc_idx = int(data["doc_idx"])
                        if data.get("ortho_seed") is not None:
                            ortho_seed = int(data["ortho_seed"])
                except (ValueError, TypeError, json.JSONDecodeError):
                    pass
            status, payload = state.run_lab_plato_rag(
                query=query_txt, doc_idx=doc_idx, ortho_seed=ortho_seed
            )
            self._send_json(payload, status=status)
        else:
            self._send_json({"error": "Not found", "path": path}, status=HTTPStatus.NOT_FOUND)


# ---------------------------------------------------------------------------
# Inline Single-Page Dark-Mode Dashboard UI
# ---------------------------------------------------------------------------

DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>XENO-2765 // Obsidian Telemetry &amp; Dimension Portal</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700&family=Syne:wght@600;700;800&display=swap" rel="stylesheet">
<style>
  :root {
    --bg: #060a13;
    --bg-elev: rgba(15, 23, 42, 0.78);
    --bg-card: rgba(15, 23, 42, 0.88);
    --bg-soft: rgba(30, 41, 59, 0.55);
    --border: rgba(148, 163, 184, 0.14);
    --border-strong: rgba(148, 163, 184, 0.26);
    --text: #f1f5f9;
    --text-dim: #94a3b8;
    --text-muted: #64748b;
    --cyan: #38bdf8;
    --cyan-soft: rgba(56, 189, 248, 0.14);
    --emerald: #34d399;
    --emerald-soft: rgba(52, 211, 153, 0.14);
    --amber: #fbbf24;
    --amber-soft: rgba(251, 191, 36, 0.14);
    --rose: #fb7185;
    --rose-soft: rgba(251, 113, 133, 0.14);
    --violet: #a78bfa;
    --violet-soft: rgba(167, 139, 250, 0.14);
    --radius: 14px;
    --radius-sm: 9px;
    --mono: ui-monospace, "Cascadia Code", "JetBrains Mono", Consolas, Menlo, monospace;
    --sans: "Inter", "Segoe UI", system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
  }

  * { box-sizing: border-box; }

  html, body {
    margin: 0;
    padding: 0;
    background:
      radial-gradient(1200px 600px at 10% -10%, rgba(56, 189, 248, 0.11), transparent 60%),
      radial-gradient(900px 500px at 92% 0%, rgba(167, 139, 250, 0.10), transparent 55%),
      var(--bg);
    color: var(--text);
    font-family: var(--sans);
    font-size: 14px;
    line-height: 1.45;
    min-height: 100vh;
    -webkit-font-smoothing: antialiased;
  }

  .app {
    max-width: 1560px;
    margin: 0 auto;
    padding: 20px 22px 32px;
  }

  /* Header */
  .topbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    padding: 16px 20px;
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    backdrop-filter: blur(14px);
    margin-bottom: 18px;
  }

  .brand {
    display: flex;
    align-items: center;
    gap: 14px;
    min-width: 0;
  }

  .logo {
    width: 40px;
    height: 40px;
    border-radius: 11px;
    background: linear-gradient(135deg, rgba(56, 189, 248, 0.25), rgba(167, 139, 250, 0.28));
    border: 1px solid rgba(56, 189, 248, 0.35);
    display: grid;
    place-items: center;
    flex-shrink: 0;
    box-shadow: 0 0 24px rgba(56, 189, 248, 0.15);
  }

  .logo svg { width: 22px; height: 22px; color: var(--cyan); }

  .brand-text h1 {
    margin: 0;
    font-size: 17px;
    font-weight: 700;
    letter-spacing: -0.02em;
    display: flex;
    align-items: center;
    gap: 10px;
  }

  .root-pill {
    margin-top: 3px;
    font-family: var(--mono);
    font-size: 12px;
    color: var(--text-dim);
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }

  .root-pill code {
    color: #cbd5e1;
    background: rgba(15, 23, 42, 0.9);
    border: 1px solid var(--border);
    padding: 2px 8px;
    border-radius: 6px;
  }

  .status-pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    font-size: 11.5px;
    font-weight: 600;
    padding: 4px 10px;
    border-radius: 999px;
    border: 1px solid rgba(52, 211, 153, 0.32);
    background: var(--emerald-soft);
    color: var(--emerald);
    letter-spacing: 0.02em;
    text-transform: uppercase;
  }

  .status-pill.paused {
    border-color: rgba(251, 191, 36, 0.35);
    background: var(--amber-soft);
    color: var(--amber);
  }

  .status-pill.offline {
    border-color: rgba(251, 113, 133, 0.35);
    background: var(--rose-soft);
    color: var(--rose);
  }

  .pulse-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: currentColor;
    position: relative;
  }

  .status-pill.live .pulse-dot::after {
    content: "";
    position: absolute;
    inset: -4px;
    border-radius: 50%;
    border: 2px solid currentColor;
    opacity: 0.6;
    animation: pulse 1.8s ease-out infinite;
  }

  @keyframes pulse {
    0% { transform: scale(0.7); opacity: 0.85; }
    100% { transform: scale(1.9); opacity: 0; }
  }

  .actions {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }

  .btn {
    appearance: none;
    border: 1px solid var(--border-strong);
    background: rgba(30, 41, 59, 0.72);
    color: var(--text);
    font-family: var(--sans);
    font-size: 12.5px;
    font-weight: 600;
    padding: 7px 13px;
    border-radius: 9px;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 6px;
    transition: all 0.16s ease;
  }

  .btn:hover {
    background: rgba(51, 65, 85, 0.85);
    border-color: rgba(148, 163, 184, 0.45);
    transform: translateY(-1px);
  }

  .btn.primary {
    border-color: rgba(56, 189, 248, 0.45);
    background: rgba(56, 189, 248, 0.16);
    color: #bae6fd;
  }

  .btn.primary:hover {
    background: rgba(56, 189, 248, 0.25);
  }

  .btn.warn {
    border-color: rgba(251, 191, 36, 0.45);
    background: rgba(251, 191, 36, 0.16);
    color: #fde68a;
  }

  /* KPI Grid */
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 14px;
    margin-bottom: 18px;
  }

  .kpi-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 16px 18px;
    position: relative;
    overflow: hidden;
  }

  .kpi-card::before {
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 2px;
    background: linear-gradient(90deg, var(--accent, var(--cyan)), transparent 80%);
    opacity: 0.85;
  }

  .kpi-label {
    font-size: 11.5px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--text-dim);
    display: flex;
    align-items: center;
    justify-content: space-between;
  }

  .kpi-value {
    margin-top: 8px;
    font-size: 28px;
    font-weight: 700;
    letter-spacing: -0.03em;
    font-variant-numeric: tabular-nums;
  }

  .kpi-sub {
    margin-top: 6px;
    font-size: 12px;
    color: var(--text-dim);
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }

  .mini-pill {
    font-family: var(--mono);
    font-size: 11px;
    padding: 2px 6px;
    border-radius: 6px;
    font-weight: 600;
  }

  .mini-pill.created { background: var(--emerald-soft); color: var(--emerald); }
  .mini-pill.modified { background: var(--amber-soft); color: var(--amber); }
  .mini-pill.deleted { background: var(--rose-soft); color: var(--rose); }
  .mini-pill.info { background: var(--cyan-soft); color: var(--cyan); }

  /* Main 2-column layout */
  .main-grid {
    display: grid;
    grid-template-columns: minmax(0, 1.55fr) minmax(340px, 1fr);
    gap: 18px;
    align-items: start;
  }

  .stack {
    display: flex;
    flex-direction: column;
    gap: 18px;
    min-width: 0;
  }

  .panel {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    overflow: hidden;
  }

  .panel-header {
    padding: 14px 18px;
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
  }

  .panel-title {
    font-size: 14px;
    font-weight: 700;
    letter-spacing: -0.01em;
    display: flex;
    align-items: center;
    gap: 8px;
  }

  .panel-meta {
    font-size: 12px;
    color: var(--text-dim);
    font-family: var(--mono);
  }

  .panel-body {
    padding: 16px 18px;
  }

  /* Heatmap Bars */
  .heatmap-list {
    display: flex;
    flex-direction: column;
    gap: 10px;
  }

  .heatmap-row {
    display: grid;
    grid-template-columns: minmax(120px, 175px) 1fr auto;
    align-items: center;
    gap: 12px;
    padding: 7px 10px;
    border-radius: var(--radius-sm);
    background: rgba(15, 23, 42, 0.55);
    border: 1px solid transparent;
    cursor: pointer;
    transition: all 0.15s ease;
  }

  .heatmap-row:hover {
    background: rgba(30, 41, 59, 0.72);
    border-color: rgba(56, 189, 248, 0.35);
  }

  .heatmap-row.selected {
    background: rgba(56, 189, 248, 0.13);
    border-color: rgba(56, 189, 248, 0.55);
  }

  .hm-name {
    font-family: var(--mono);
    font-size: 12.5px;
    font-weight: 600;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    color: #e2e8f0;
  }

  .hm-track {
    height: 10px;
    background: rgba(30, 41, 59, 0.9);
    border-radius: 999px;
    overflow: hidden;
    position: relative;
  }

  .hm-bar {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #0ea5e9, #38bdf8, #a78bfa);
    transition: width 0.35s ease;
    min-width: 3px;
  }

  .hm-bar.hot {
    background: linear-gradient(90deg, #10b981, #38bdf8, #fbbf24);
  }

  .hm-stats {
    font-family: var(--mono);
    font-size: 11.5px;
    color: var(--text-dim);
    white-space: nowrap;
    text-align: right;
  }

  .hm-stats strong {
    color: var(--text);
  }

  /* Filter Toolbar */
  .toolbar {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
    padding: 12px 18px;
    border-bottom: 1px solid var(--border);
    background: rgba(9, 14, 26, 0.55);
  }

  .search-input {
    flex: 1 1 220px;
    background: rgba(15, 23, 42, 0.95);
    border: 1px solid var(--border-strong);
    color: var(--text);
    font-family: var(--mono);
    font-size: 12.5px;
    padding: 8px 12px;
    border-radius: 9px;
    outline: none;
  }

  .search-input:focus {
    border-color: var(--cyan);
    box-shadow: 0 0 0 3px rgba(56, 189, 248, 0.14);
  }

  .filter-group {
    display: inline-flex;
    background: rgba(15, 23, 42, 0.95);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 3px;
    gap: 3px;
  }

  .filter-btn {
    border: none;
    background: transparent;
    color: var(--text-dim);
    font-size: 11.5px;
    font-weight: 700;
    padding: 5px 10px;
    border-radius: 6px;
    cursor: pointer;
    transition: all 0.14s ease;
  }

  .filter-btn:hover { color: var(--text); }
  .filter-btn.active { background: rgba(56, 189, 248, 0.18); color: var(--cyan); }
  .filter-btn.active[data-type="CREATED"] { background: var(--emerald-soft); color: var(--emerald); }
  .filter-btn.active[data-type="MODIFIED"] { background: var(--amber-soft); color: var(--amber); }
  .filter-btn.active[data-type="DELETED"] { background: var(--rose-soft); color: var(--rose); }

  .project-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: var(--cyan-soft);
    border: 1px solid rgba(56, 189, 248, 0.4);
    color: #bae6fd;
    font-family: var(--mono);
    font-size: 11.5px;
    padding: 4px 10px;
    border-radius: 999px;
    cursor: pointer;
  }

  /* Event Stream */
  .stream-wrap {
    max-height: 540px;
    overflow-y: auto;
  }

  .stream-wrap::-webkit-scrollbar { width: 8px; height: 8px; }
  .stream-wrap::-webkit-scrollbar-track { background: transparent; }
  .stream-wrap::-webkit-scrollbar-thumb { background: rgba(148, 163, 184, 0.22); border-radius: 999px; }

  .event-row {
    display: grid;
    grid-template-columns: 88px 132px minmax(0, 1fr) 74px 74px;
    gap: 10px;
    align-items: center;
    padding: 9px 18px;
    border-bottom: 1px solid rgba(148, 163, 184, 0.08);
    font-size: 12.5px;
    transition: background 0.12s ease;
    animation: fadeIn 0.22s ease;
  }

  .event-row:hover {
    background: rgba(30, 41, 59, 0.42);
  }

  @keyframes fadeIn {
    from { opacity: 0; transform: translateY(-4px); }
    to { opacity: 1; transform: translateY(0); }
  }

  .badge {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-family: var(--mono);
    font-size: 10.5px;
    font-weight: 700;
    letter-spacing: 0.04em;
    padding: 3px 8px;
    border-radius: 6px;
    text-transform: uppercase;
  }

  .badge.CREATED { background: var(--emerald-soft); color: var(--emerald); border: 1px solid rgba(52, 211, 153, 0.28); }
  .badge.MODIFIED { background: var(--amber-soft); color: var(--amber); border: 1px solid rgba(251, 191, 36, 0.28); }
  .badge.DELETED { background: var(--rose-soft); color: var(--rose); border: 1px solid rgba(251, 113, 133, 0.28); }

  .ev-proj {
    font-family: var(--mono);
    font-size: 11.5px;
    color: var(--cyan);
    background: rgba(56, 189, 248, 0.09);
    border: 1px solid rgba(56, 189, 248, 0.2);
    padding: 2px 8px;
    border-radius: 6px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    cursor: pointer;
  }

  .ev-path {
    font-family: var(--mono);
    font-size: 12px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  .ev-path .dir { color: var(--text-muted); }
  .ev-path .file { color: #f8fafc; font-weight: 600; }

  .ev-size, .ev-time {
    font-family: var(--mono);
    font-size: 11.5px;
    color: var(--text-dim);
    text-align: right;
    white-space: nowrap;
  }

  .empty-state {
    padding: 40px 20px;
    text-align: center;
    color: var(--text-dim);
    font-size: 13px;
  }

  /* Machine Telemetry Gauges */
  .gauge-block {
    margin-bottom: 14px;
  }

  .gauge-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 6px;
    font-size: 12.5px;
  }

  .gauge-head strong { font-family: var(--mono); font-size: 13px; }

  .gauge-track {
    height: 10px;
    border-radius: 999px;
    background: rgba(30, 41, 59, 0.9);
    overflow: hidden;
  }

  .gauge-fill {
    height: 100%;
    border-radius: 999px;
    transition: width 0.4s ease;
  }

  .gauge-fill.cpu { background: linear-gradient(90deg, #0ea5e9, #38bdf8); }
  .gauge-fill.ram { background: linear-gradient(90deg, #8b5cf6, #c084fc); }
  .gauge-fill.high { background: linear-gradient(90deg, #f59e0b, #fb7185); }

  .sys-meta-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 8px;
    margin-top: 12px;
  }

  .sys-chip {
    background: rgba(15, 23, 42, 0.65);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
  }

  .sys-chip span {
    display: block;
    font-size: 10.5px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--text-muted);
  }

  .sys-chip strong {
    display: block;
    margin-top: 2px;
    font-family: var(--mono);
    font-size: 12px;
    color: #e2e8f0;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  /* Git & CI Lists */
  .feed-list {
    display: flex;
    flex-direction: column;
    gap: 9px;
  }

  .feed-item {
    padding: 10px 12px;
    border-radius: 10px;
    background: rgba(15, 23, 42, 0.62);
    border: 1px solid var(--border);
  }

  .feed-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 4px;
  }

  .commit-hash {
    font-family: var(--mono);
    font-size: 11.5px;
    font-weight: 700;
    color: var(--violet);
    background: var(--violet-soft);
    padding: 2px 7px;
    border-radius: 6px;
  }

  .feed-subject {
    font-size: 12.5px;
    font-weight: 600;
    color: #f1f5f9;
    line-height: 1.35;
    word-break: break-word;
  }

  .feed-sub {
    margin-top: 4px;
    font-size: 11.5px;
    color: var(--text-dim);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    flex-wrap: wrap;
  }

  .ci-badge {
    font-family: var(--mono);
    font-size: 10.5px;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 999px;
    text-transform: uppercase;
  }

  .ci-badge.success { background: var(--emerald-soft); color: var(--emerald); }
  .ci-badge.failure, .ci-badge.cancelled, .ci-badge.timed_out { background: var(--rose-soft); color: var(--rose); }
  .ci-badge.queued, .ci-badge.in_progress, .ci-badge.pending { background: var(--amber-soft); color: var(--amber); }
  .ci-badge.other { background: var(--cyan-soft); color: var(--cyan); }

  .ci-link {
    color: #f1f5f9;
    text-decoration: none;
  }

  .ci-link:hover { color: var(--cyan); text-decoration: underline; }

  .fallback-note {
    font-size: 12px;
    color: var(--text-dim);
    background: rgba(30, 41, 59, 0.45);
    border: 1px dashed var(--border-strong);
    border-radius: 9px;
    padding: 12px;
  }

  @media (max-width: 1160px) {
    .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .main-grid { grid-template-columns: 1fr; }
  }

  @media (max-width: 680px) {
    .kpi-grid { grid-template-columns: 1fr; }
    .event-row { grid-template-columns: 78px minmax(0, 1fr) 64px; }
    .ev-proj, .ev-size { display: none; }
  }
  /* === FULL DOPAMINE FX & SOUNDBOARD === */
  #fxCanvas {
    position: fixed;
    inset: 0;
    width: 100vw;
    height: 100vh;
    pointer-events: none;
    z-index: 999;
  }

  body::before {
    content: "";
    position: fixed;
    inset: -20%;
    background:
      radial-gradient(circle at 18% 20%, rgba(34, 211, 238, 0.14), transparent 38%),
      radial-gradient(circle at 82% 18%, rgba(168, 85, 247, 0.16), transparent 42%),
      radial-gradient(circle at 50% 88%, rgba(16, 185, 129, 0.12), transparent 40%);
    filter: blur(42px);
    animation: auroraFloat 14s ease-in-out infinite alternate;
    pointer-events: none;
    z-index: -1;
  }

  @keyframes auroraFloat {
    0%   { transform: translate3d(0, 0, 0) scale(1); }
    100% { transform: translate3d(2%, -2%, 0) scale(1.06); }
  }

  .dopamine-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 10px 16px;
    margin-bottom: 16px;
    border-radius: 14px;
    background: linear-gradient(135deg, rgba(15, 23, 42, 0.92), rgba(30, 27, 75, 0.78));
    border: 1px solid rgba(139, 92, 246, 0.38);
    box-shadow: 0 0 28px rgba(139, 92, 246, 0.16), inset 0 1px 0 rgba(255,255,255,0.08);
  }

  .xp-cluster {
    display: flex;
    align-items: center;
    gap: 12px;
    flex: 1 1 280px;
  }

  .lvl-badge {
    font-weight: 800;
    font-size: 12px;
    letter-spacing: 0.08em;
    padding: 4px 10px;
    border-radius: 999px;
    background: linear-gradient(90deg, #06b6d4, #8b5cf6, #ec4899);
    color: #fff;
    box-shadow: 0 0 14px rgba(139, 92, 246, 0.55);
    white-space: nowrap;
  }

  .xp-track {
    flex: 1;
    height: 10px;
    border-radius: 999px;
    background: rgba(15, 23, 42, 0.85);
    border: 1px solid rgba(148, 163, 184, 0.2);
    overflow: hidden;
  }

  .xp-fill {
    height: 100%;
    width: 12%;
    border-radius: 999px;
    background: linear-gradient(90deg, #22d3ee, #a855f7, #f472b6, #fbbf24);
    background-size: 200% 100%;
    animation: xpShimmer 3s linear infinite;
    transition: width 0.35s cubic-bezier(0.22, 1, 0.36, 1);
  }

  @keyframes xpShimmer {
    0% { background-position: 0% 50%; }
    100% { background-position: 200% 50%; }
  }

  .combo-pill {
    font-weight: 800;
    font-size: 12px;
    padding: 4px 10px;
    border-radius: 999px;
    background: rgba(245, 158, 11, 0.16);
    border: 1px solid rgba(251, 191, 36, 0.45);
    color: #fde68a;
    transition: transform 0.18s ease, box-shadow 0.18s ease;
    white-space: nowrap;
  }

  .combo-pill.pop {
    transform: scale(1.18);
    box-shadow: 0 0 18px rgba(251, 191, 36, 0.75);
  }

  .soundboard {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
  }

  .sbtn {
    border: 1px solid rgba(148, 163, 184, 0.25);
    background: rgba(15, 23, 42, 0.75);
    color: #e2e8f0;
    font-size: 12px;
    font-weight: 600;
    padding: 5px 10px;
    border-radius: 9px;
    cursor: pointer;
    transition: transform 0.12s ease, border-color 0.15s ease, box-shadow 0.15s ease;
  }

  .sbtn:hover {
    transform: translateY(-1px);
    border-color: #a855f7;
    box-shadow: 0 0 12px rgba(168, 85, 247, 0.45);
  }

  .sbtn.oriental {
    background: linear-gradient(135deg, rgba(245, 158, 11, 0.24), rgba(236, 72, 153, 0.24));
    border-color: rgba(251, 191, 36, 0.55);
    color: #fef08a;
  }

  .sbtn.active {
    background: rgba(16, 185, 129, 0.2);
    border-color: rgba(52, 211, 153, 0.55);
    color: #6ee7b7;
  }

  .kpi-card {
    transition: transform 0.18s ease, box-shadow 0.2s ease, border-color 0.2s ease;
  }

  .kpi-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.45), 0 0 22px rgba(34, 211, 238, 0.18);
  }

  .dopamine-toast {
    position: fixed;
    bottom: 22px;
    right: 22px;
    z-index: 1000;
    padding: 12px 18px;
    border-radius: 12px;
    font-weight: 700;
    font-size: 13px;
    color: #fff;
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.94), rgba(139, 92, 246, 0.94));
    border: 1px solid rgba(255, 255, 255, 0.28);
    box-shadow: 0 12px 36px rgba(0, 0, 0, 0.5), 0 0 24px rgba(168, 85, 247, 0.55);
    transform: translateY(20px);
    opacity: 0;
    transition: transform 0.28s cubic-bezier(0.22, 1, 0.36, 1), opacity 0.28s ease;
    pointer-events: none;
  }

  .dopamine-toast.show {
    transform: translateY(0);
    opacity: 1;
  }

  /* === XENO DIMENSION ACCESS PORTAL === */
  .portal-section {
    margin-bottom: 18px;
    padding: 16px 18px 18px;
    border-radius: 16px;
    background: linear-gradient(145deg, rgba(15, 23, 42, 0.86), rgba(17, 24, 52, 0.76));
    border: 1px solid rgba(56, 189, 248, 0.28);
    box-shadow: 0 12px 40px rgba(0, 0, 0, 0.36), inset 0 1px 0 rgba(255, 255, 255, 0.06);
    backdrop-filter: blur(16px);
  }

  .portal-section-head {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 14px;
  }

  .portal-section-title {
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 15px;
    font-weight: 800;
    letter-spacing: -0.01em;
    color: #f8fafc;
  }

  .portal-badge {
    font-family: var(--mono);
    font-size: 10.5px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    padding: 3px 9px;
    border-radius: 999px;
    background: linear-gradient(90deg, rgba(56, 189, 248, 0.22), rgba(167, 139, 250, 0.24));
    border: 1px solid rgba(56, 189, 248, 0.45);
    color: #bae6fd;
  }

  .portal-section-sub {
    font-size: 12px;
    color: var(--text-dim);
    font-family: var(--mono);
  }

  .portal-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 14px;
  }

  .portal-card {
    display: flex;
    flex-direction: column;
    border-radius: 14px;
    background: rgba(9, 14, 28, 0.84);
    border: 1px solid rgba(148, 163, 184, 0.18);
    overflow: hidden;
    position: relative;
    transition: transform 0.18s ease, border-color 0.2s ease, box-shadow 0.2s ease;
  }

  .portal-card::before {
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 2px;
    background: linear-gradient(90deg, var(--portal-accent, var(--cyan)), transparent 85%);
    opacity: 0.9;
  }

  .portal-card:hover {
    transform: translateY(-2px);
    border-color: rgba(56, 189, 248, 0.42);
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.42), 0 0 24px rgba(56, 189, 248, 0.12);
  }

  .portal-card-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 10px 13px;
    border-bottom: 1px solid rgba(148, 163, 184, 0.12);
    background: rgba(15, 23, 42, 0.72);
  }

  .portal-card-meta {
    min-width: 0;
  }

  .portal-card-title {
    font-size: 13px;
    font-weight: 700;
    color: #f8fafc;
    display: flex;
    align-items: center;
    gap: 7px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  .portal-card-route {
    font-family: var(--mono);
    font-size: 10.5px;
    color: var(--text-muted);
    margin-top: 1px;
  }

  .portal-controls {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-shrink: 0;
  }

  .portal-btn {
    appearance: none;
    text-decoration: none;
    border: 1px solid rgba(148, 163, 184, 0.24);
    background: rgba(30, 41, 59, 0.72);
    color: #cbd5e1;
    font-family: var(--mono);
    font-size: 11px;
    font-weight: 600;
    padding: 4px 9px;
    border-radius: 7px;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 4px;
    transition: all 0.15s ease;
  }

  .portal-btn:hover {
    color: #fff;
    border-color: rgba(56, 189, 248, 0.55);
    background: rgba(56, 189, 248, 0.18);
  }

  .portal-frame-wrap {
    position: relative;
    height: 365px;
    background: #050914;
  }

  .portal-iframe {
    width: 100%;
    height: 100%;
    border: 0;
    display: block;
    background: #050914;
  }

  @media (max-width: 1080px) {
    .portal-grid { grid-template-columns: 1fr; }
  }
  /* === NO-SLOP SWISS AEROSPACE x MACHINED OBSIDIAN & WARM BRASS THEME === */
  * {
    scrollbar-width: thin;
    scrollbar-color: #c89848 #07090e;
  }
  ::-webkit-scrollbar {
    width: 7px;
    height: 5px;
  }
  ::-webkit-scrollbar-track {
    background: #07090e;
    border-left: 1px solid rgba(224, 176, 92, 0.12);
  }
  ::-webkit-scrollbar-thumb {
    background: linear-gradient(180deg, #9c722c, #e0b05c);
    border-radius: 999px;
    border: 1px solid rgba(6, 7, 10, 0.7);
  }
  ::-webkit-scrollbar-thumb:hover {
    background: linear-gradient(180deg, #38bdf8, #e0b05c);
    box-shadow: 0 0 8px rgba(56, 189, 248, 0.55);
  }
  ::-webkit-scrollbar-corner {
    background: #07090e;
  }
  :root {
    --bg: #06070a;
    --panel: #0c0e13;
    --panel-2: #12151d;
    --text: #f3efe6;
    --muted: #8b93a7;
    --brass: #e0b05c;
    --brass-hi: #f2c97d;
    --cyan: #38bdf8;
    --emerald: #10b981;
    --amber: #e0b05c;
    --violet: #38bdf8;
    --rose: #f43f5e;
    --border: rgba(224, 176, 92, 0.16);
    --border-hi: rgba(224, 176, 92, 0.42);
  }

  body {
    background-color: var(--bg) !important;
    background-image:
      linear-gradient(rgba(224, 176, 92, 0.032) 1px, transparent 1px),
      linear-gradient(90deg, rgba(224, 176, 92, 0.032) 1px, transparent 1px) !important;
    background-size: 36px 36px !important;
    color: var(--text) !important;
    font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace !important;
  }

  body::before {
    content: "";
    position: fixed;
    inset: 0;
    background:
      radial-gradient(ellipse 65% 42% at 50% 0%, rgba(224, 176, 92, 0.09), transparent 70%),
      radial-gradient(ellipse 40% 35% at 92% 90%, rgba(56, 189, 248, 0.07), transparent 70%) !important;
    filter: none !important;
    animation: none !important;
    pointer-events: none;
    z-index: -1;
  }

  h1, .portal-section-title, .portal-card-title {
    font-family: "Syne", sans-serif !important;
    letter-spacing: -0.015em;
  }

  /* === SSS 4x2 SPRITESHEET ENGINE === */
  .x-sprite {
    display: inline-block;
    width: var(--sz, 28px);
    height: var(--sz, 28px);
    background-image: url("/assets/xeno_icons_sheet.png");
    background-size: 400% 200%;
    background-repeat: no-repeat;
    flex-shrink: 0;
    filter: drop-shadow(0 2px 6px rgba(0, 0, 0, 0.65));
    vertical-align: middle;
  }
  .x-sprite.i-reactor  { background-position: 0% 0%; }
  .x-sprite.i-xvm      { background-position: 33.333% 0%; }
  .x-sprite.i-vault    { background-position: 66.666% 0%; }
  .x-sprite.i-radar    { background-position: 100% 0%; }
  .x-sprite.i-ci       { background-position: 0% 100%; }
  .x-sprite.i-oriental { background-position: 33.333% 100%; }
  .x-sprite.i-pulse    { background-position: 66.666% 100%; }
  .x-sprite.i-prism    { background-position: 100% 100%; }

  .logo {
    background: #0a0c11 !important;
    border: 1px solid rgba(224, 176, 92, 0.45) !important;
    box-shadow: 0 0 22px rgba(224, 176, 92, 0.18), inset 0 1px 0 rgba(255,255,255,0.08) !important;
    width: 52px !important;
    height: 52px !important;
    border-radius: 12px !important;
    display: grid !important;
    place-items: center !important;
  }

  .dopamine-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    padding: 12px 16px;
    margin-bottom: 18px;
    border-radius: 10px;
    background: linear-gradient(180deg, #10131a, #0a0c10) !important;
    border: 1px solid rgba(224, 176, 92, 0.34) !important;
    box-shadow: 0 8px 28px rgba(0, 0, 0, 0.55), inset 0 1px 0 rgba(242, 201, 125, 0.14) !important;
  }

  .lvl-badge {
    font-family: "JetBrains Mono", monospace;
    font-weight: 700;
    font-size: 11px;
    letter-spacing: 0.1em;
    padding: 5px 11px;
    border-radius: 4px !important;
    background: #171a22 !important;
    border: 1px solid rgba(224, 176, 92, 0.65) !important;
    color: #f2c97d !important;
    box-shadow: inset 0 0 12px rgba(224, 176, 92, 0.12) !important;
    white-space: nowrap;
  }

  .xp-track {
    flex: 1;
    height: 8px;
    border-radius: 2px !important;
    background: #06070a !important;
    border: 1px solid rgba(224, 176, 92, 0.22) !important;
    overflow: hidden;
  }

  .xp-fill {
    height: 100%;
    width: 12%;
    border-radius: 2px !important;
    background: linear-gradient(90deg, #b88635, #e0b05c, #38bdf8) !important;
    transition: width 0.35s cubic-bezier(0.22, 1, 0.36, 1);
  }

  .combo-pill {
    font-family: "JetBrains Mono", monospace;
    font-weight: 700;
    font-size: 11px;
    letter-spacing: 0.08em;
    padding: 5px 10px;
    border-radius: 4px !important;
    background: rgba(56, 189, 248, 0.1) !important;
    border: 1px solid rgba(56, 189, 248, 0.42) !important;
    color: #7dd3fc !important;
  }

  /* Teenage Engineering-inspired tactile hardware switches */
  .sbtn {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    border-bottom: 2px solid rgba(0, 0, 0, 0.8) !important;
    background: linear-gradient(180deg, #1a1e28, #11141c) !important;
    color: #e6e1d6 !important;
    font-family: "JetBrains Mono", monospace;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    padding: 5px 11px;
    border-radius: 6px !important;
    cursor: pointer;
    transition: transform 0.1s ease, border-color 0.15s ease, box-shadow 0.15s ease;
  }

  .sbtn:hover {
    transform: translateY(-1px);
    border-color: rgba(224, 176, 92, 0.65) !important;
    box-shadow: 0 0 14px rgba(224, 176, 92, 0.22) !important;
  }

  .sbtn:active {
    transform: translateY(1px);
  }

  .sbtn.oriental {
    background: linear-gradient(180deg, #271f13, #17120b) !important;
    border-color: rgba(224, 176, 92, 0.68) !important;
    color: #f5d38e !important;
  }

  .sbtn.active {
    border-color: rgba(16, 185, 129, 0.55) !important;
    color: #6ee7b7 !important;
  }

  .kpi-card, .portal-card {
    background: linear-gradient(180deg, #0f1219, #0a0c10) !important;
    border: 1px solid rgba(224, 176, 92, 0.2) !important;
    border-radius: 10px !important;
    position: relative;
  }

  .kpi-card::after, .portal-card::after {
    content: "";
    position: absolute;
    top: -1px; right: -1px;
    width: 12px; height: 12px;
    border-top: 2px solid var(--brass);
    border-right: 2px solid var(--brass);
    border-top-right-radius: 10px;
    pointer-events: none;
    opacity: 0.72;
  }

  .kpi-value {
    font-variant-numeric: tabular-nums;
    font-family: "JetBrains Mono", monospace !important;
  }

  .portal-card-title {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    font-size: 15px !important;
    color: var(--text) !important;
  }

  .dopamine-toast {
    background: linear-gradient(135deg, #161922, #0d1016) !important;
    border: 1px solid rgba(224, 176, 92, 0.7) !important;
    color: #f5d38e !important;
    box-shadow: 0 14px 40px rgba(0,0,0,0.7), 0 0 24px rgba(224, 176, 92, 0.25) !important;
    font-family: "JetBrains Mono", monospace;
  }
  /* === VERIFIED PROOF DECK & 60FPS OSCILLOSCOPE === */
  .command-deck {
    display: grid;
    grid-template-columns: 1.35fr 1fr;
    gap: 16px;
    margin-bottom: 18px;
  }

  .deck-panel {
    background: linear-gradient(180deg, #0f1219, #090b10);
    border: 1px solid rgba(224, 176, 92, 0.24);
    border-radius: 10px;
    padding: 16px 18px;
    position: relative;
    overflow: hidden;
  }

  .deck-panel::before {
    content: "";
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, var(--brass), var(--cyan), var(--emerald));
  }

  .deck-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 12px;
  }

  .deck-title {
    font-family: "Syne", sans-serif;
    font-size: 14px;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: var(--brass-hi);
    display: flex;
    align-items: center;
    gap: 8px;
  }

  .deck-tag {
    font-size: 10px;
    letter-spacing: 0.08em;
    color: var(--cyan);
    background: rgba(56, 189, 248, 0.1);
    border: 1px solid rgba(56, 189, 248, 0.35);
    padding: 2px 8px;
    border-radius: 4px;
    text-transform: uppercase;
  }

  .proof-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 10px;
  }

  .proof-tile {
    background: rgba(6, 7, 10, 0.85);
    border: 1px solid rgba(224, 176, 92, 0.16);
    border-radius: 8px;
    padding: 10px 11px;
    transition: transform 0.15s ease, border-color 0.15s ease, box-shadow 0.15s ease;
    cursor: default;
  }

  .proof-tile:hover {
    transform: translateY(-2px);
    border-color: rgba(224, 176, 92, 0.58);
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.5), 0 0 14px rgba(224, 176, 92, 0.14);
  }

  .proof-val {
    font-family: "JetBrains Mono", monospace;
    font-size: 18px;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    line-height: 1.15;
    margin-bottom: 4px;
  }

  .proof-val.brass   { color: #f2c97d; }
  .proof-val.cyan    { color: #38bdf8; }
  .proof-val.emerald { color: #34d399; }

  .proof-lbl {
    font-size: 10px;
    color: #9aa3b8;
    line-height: 1.3;
  }

  .scope-wrap {
    position: relative;
    height: 118px;
    border-radius: 8px;
    background: #050609;
    border: 1px solid rgba(56, 189, 248, 0.24);
    overflow: hidden;
    margin-bottom: 12px;
  }

  #scopeCanvas {
    width: 100%;
    height: 100%;
    display: block;
  }

  .scope-hud {
    position: absolute;
    top: 7px; left: 10px; right: 10px;
    display: flex;
    justify-content: space-between;
    font-size: 10px;
    color: rgba(125, 211, 252, 0.85);
    pointer-events: none;
    letter-spacing: 0.06em;
  }

  .bench-bars {
    display: flex;
    flex-direction: column;
    gap: 7px;
  }

  .bbar-row {
    display: grid;
    grid-template-columns: 128px 1fr 74px;
    align-items: center;
    gap: 8px;
    font-size: 11px;
  }

  .bbar-name { color: #c7cbd6; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .bbar-track {
    height: 10px;
    background: #06070a;
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 3px;
    overflow: hidden;
  }
  .bbar-fill {
    height: 100%;
    border-radius: 2px;
    transition: width 0.8s cubic-bezier(0.22, 1, 0.36, 1);
  }
  .bbar-num {
    text-align: right;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
  }

  @media (max-width: 1180px) {
    .command-deck { grid-template-columns: 1fr; }
    .proof-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  }
</style>
</head>
<body>
<canvas id="fxCanvas"></canvas>
<div id="dopamineToast" class="dopamine-toast"></div>
<div class="app">
  <header class="topbar">
    <div class="brand">
      <div class="logo" aria-hidden="true">
        <span class="x-sprite i-reactor" style="--sz:42px;"></span>
      </div>
      <div class="brand-text">
        <h1>
          XENO-2765 // Telemetry Observatory
          <span id="connStatus" class="status-pill live"><span class="pulse-dot"></span><span id="connText">Connecting</span></span>
        </h1>
        <div class="root-pill">
          <span>Watching</span>
          <code id="rootPath">...</code>
          <span id="scanMeta">initializing...</span>
        </div>
      </div>
    </div>

    <div class="actions">
      <button id="pauseBtn" class="btn" title="Pause or resume incoming live events">Pause</button>
      <button id="clearBtn" class="btn" title="Clear visible event stream">Clear</button>
      <button id="exportBtn" class="btn primary" title="Download visible events as JSON">Export JSON</button>
      <button id="refreshTelBtn" class="btn" title="Refresh machine, git, and CI telemetry now">Refresh Telemetry</button>
    </div>
  </header>

  <section class="dopamine-bar" aria-label="Dopamine XP and Fanfare Soundboard">
    <div class="xp-cluster">
      <span id="lvlBadge" class="lvl-badge">LVL 1 &middot; 0 XP</span>
      <div class="xp-track"><div id="xpFill" class="xp-fill"></div></div>
      <span id="comboPill" class="combo-pill">COMBO x0</span>
    </div>
    <div class="soundboard">
      <button id="audioToggleBtn" class="sbtn active" title="Toggle live event sounds and fanfares">AUDIO: ON</button>
      <button id="btnOriental" class="sbtn oriental" title="Play Maqam Hijaz Ney + Darbouka victory fanfare"><span class="x-sprite i-oriental" style="--sz:20px;"></span> Oriental</button>
      <button id="btnRpg" class="sbtn" title="Play classic RPG brass fanfare"><span class="x-sprite i-vault" style="--sz:20px;"></span> RPG</button>
      <button id="btnLevelUp" class="sbtn" title="Play Level-Up arpeggio"><span class="x-sprite i-ci" style="--sz:20px;"></span> Level-Up</button>
      <button id="btnConfetti" class="sbtn" title="Launch confetti burst"><span class="x-sprite i-prism" style="--sz:20px;"></span> Burst</button>
    </div>
  </section>

  <!-- VERIFIED TELEMETRY PROOF DECK + 60FPS OSCILLOSCOPE -->
  <section class="command-deck" aria-label="XENO Verified Telemetry Proof Deck">
    <div class="deck-panel">
      <div class="deck-head">
        <div class="deck-title"><span class="x-sprite i-vault" style="--sz:22px;"></span> Verified Hardware &amp; CI Proof Matrix</div>
        <span class="deck-tag">memcmp == 0 · 0 DRIFT</span>
      </div>
      <div class="proof-grid">
        <div class="proof-tile" title="ichibanm/Qwen4-35B-A3B-XENO 33/33 HF shards">
          <div class="proof-val emerald">66.32%</div>
          <div class="proof-lbl">Qwen4-35B BF16 (33/33 HF)</div>
        </div>
        <div class="proof-tile" title="core/cuda/xeno_vocab_horizon.cu on Tesla T4 sm_75">
          <div class="proof-val brass">0.126 ms</div>
          <div class="proof-lbl">CUDA VocabHorizon (50.17&times;)</div>
        </div>
        <div class="proof-tile" title="docs/data/t4_v1_finalizer_2026-12-16.json T=8192">
          <div class="proof-val cyan">86.33%</div>
          <div class="proof-lbl">Post-RoPE KV Prune (0 FN)</div>
        </div>
        <div class="proof-tile" title="Qwen2.5-0.5B 128D -> Qwen2.5-1.5B 256D 0 re-prefill">
          <div class="proof-val brass">86.99%</div>
          <div class="proof-lbl">KV Bridge Top-10 (0 prefill)</div>
        </div>
        <div class="proof-tile" title="CI #49784930529 LiquidAI/LFM3-1.7B live forward">
          <div class="proof-val emerald">64 / 64</div>
          <div class="proof-lbl">LFM3 Frontier 8 (cos 1.0)</div>
        </div>
        <div class="proof-tile" title="24 real Qwen2.5-0.5B MLP slabs in 16.62 MB VRAM">
          <div class="proof-val cyan">11.15 GB/s</div>
          <div class="proof-lbl">Pinned H2D Pager (12&times; cut)</div>
        </div>
        <div class="proof-tile" title="core/xeno_xpv4_mmap.h 1M/2M out-of-core">
          <div class="proof-val brass">314&times;</div>
          <div class="proof-lbl">XPv4Mmap RAM Cut (0 miss)</div>
        </div>
        <div class="proof-tile" title="proofs/AegisV10.lean + docs/PLAN_FRONTIER_WAVE2.md">
          <div class="proof-val emerald">10 / 10</div>
          <div class="proof-lbl">Wave 2 + Lean 4 Proofs</div>
        </div>
      </div>
    </div>

    <div class="deck-panel">
      <div class="deck-head">
        <div class="deck-title"><span class="x-sprite i-pulse" style="--sz:22px;"></span> Live Telemetry Oscilloscope</div>
        <span class="deck-tag" id="scopeRate">60 FPS · LIVE</span>
      </div>
      <div class="scope-wrap">
        <canvas id="scopeCanvas"></canvas>
        <div class="scope-hud">
          <span>CH1: FS-PULSE (CYAN) · CH2: CPU-LOAD (BRASS)</span>
          <span id="scopePeak">PULSE 0.0 ev/s</span>
        </div>
      </div>
      <div class="bench-bars">
        <div class="bbar-row">
          <span class="bbar-name">XENO tANS-11</span>
          <div class="bbar-track"><div class="bbar-fill" style="width:66.3%;background:linear-gradient(90deg,#10b981,#34d399);"></div></div>
          <span class="bbar-num" style="color:#34d399;">66.32%</span>
        </div>
        <div class="bbar-row">
          <span class="bbar-name">lzma -9 (ref)</span>
          <div class="bbar-track"><div class="bbar-fill" style="width:70.8%;background:#38bdf8;"></div></div>
          <span class="bbar-num" style="color:#7dd3fc;">70.85%</span>
        </div>
        <div class="bbar-row">
          <span class="bbar-name">zstd -19 (ref)</span>
          <div class="bbar-track"><div class="bbar-fill" style="width:77.2%;background:#64748b;"></div></div>
          <span class="bbar-num" style="color:#94a3b8;">77.24%</span>
        </div>
        <div class="bbar-row">
          <span class="bbar-name">Raw BF16</span>
          <div class="bbar-track"><div class="bbar-fill" style="width:100%;background:#334155;"></div></div>
          <span class="bbar-num" style="color:#8b93a7;">100.0%</span>
        </div>
      </div>
    </div>
  </section>

  <section class="kpi-grid">
    <div class="kpi-card" style="--accent: var(--cyan);">
      <div class="kpi-label"><span>Total Events</span><span id="queuedNote" style="color:var(--amber);"></span></div>
      <div class="kpi-value" id="kpiTotalEvents">0</div>
      <div class="kpi-sub">
        <span class="mini-pill created" id="kpiCreated">+0</span>
        <span class="mini-pill modified" id="kpiModified">~0</span>
        <span class="mini-pill deleted" id="kpiDeleted">-0</span>
      </div>
    </div>

    <div class="kpi-card" style="--accent: var(--emerald);">
      <div class="kpi-label"><span>Active Projects</span><span>Folders</span></div>
      <div class="kpi-value" id="kpiActiveProjects">0</div>
      <div class="kpi-sub"><span id="kpiTotalProjects">0 top-level folders indexed</span></div>
    </div>

    <div class="kpi-card" style="--accent: var(--violet);">
      <div class="kpi-label"><span>Watched Files</span><span>os.scandir</span></div>
      <div class="kpi-value" id="kpiWatchedFiles">0</div>
      <div class="kpi-sub"><span id="kpiScanSpeed">Waiting for first scan...</span></div>
    </div>

    <div class="kpi-card" style="--accent: var(--amber);">
      <div class="kpi-label"><span>CI Status</span><span id="kpiCiRepo">bahira/xeno</span></div>
      <div class="kpi-value" id="kpiCiHeadline" style="font-size:22px; margin-top:11px;">Loading...</div>
      <div class="kpi-sub"><span id="kpiCiSub">Fetching latest GitHub Actions runs</span></div>
    </div>
  </section>

  <!-- XENO Dimension Access Portal -->
  <section class="portal-section" aria-label="XENO Dimension Access Portal">
    <div class="portal-section-head">
      <div class="portal-section-title" style="display:flex;align-items:center;gap:10px;">
        <span class="x-sprite i-xvm" style="--sz:28px;"></span>
        <span>Dimension Access Portal</span>
        <span class="portal-badge">6 LIVE MINI-PORTALS</span>
      </div>
      <div class="portal-section-sub" style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
        <span>Embedded XENO dimensions · postMessage fanfare bridge active</span>
        <a class="portal-btn" href="http://127.0.0.1:8780" target="_blank" rel="noopener" style="border-color:rgba(224,176,92,0.58);color:#f5d38e;" title="Open live XENO-Browser on port 8780">
          <span class="x-sprite i-reactor" style="--sz:15px;"></span> XENO-Browser :8780 ↗
        </a>
      </div>
    </div>

    <div class="portal-grid">
      <article class="portal-card" style="--portal-accent: var(--brass);">
        <div class="portal-card-head">
          <div class="portal-card-meta">
            <div class="portal-card-title"><span class="x-sprite i-xvm" style="--sz:26px;"></span> XVM Arena &amp; Compressed Pager</div>
            <div class="portal-card-route">/portal/xvm · live XL+XVM 2 MiB window ⇄ compressed slabs</div>
          </div>
          <div class="portal-controls">
            <button class="portal-btn" data-portal-refresh="portalXvm" title="Refresh XVM Portal">↻ Refresh</button>
            <a class="portal-btn" href="/portal/xvm" target="_blank" rel="noopener" title="Open XVM Portal in new tab">↗ Pop-out</a>
          </div>
        </div>
        <div class="portal-frame-wrap">
          <iframe id="portalXvm" class="portal-iframe" src="/portal/xvm" data-src="/portal/xvm" title="XVM Arena and Compressed Pager" loading="lazy"></iframe>
        </div>
      </article>

      <article class="portal-card" style="--portal-accent: var(--cyan);">
        <div class="portal-card-head">
          <div class="portal-card-meta">
            <div class="portal-card-title"><span class="x-sprite i-vault" style="--sz:26px;"></span> BF16 XENO-TFQ + Freivalds Vault Lab</div>
            <div class="portal-card-route">/portal/lab · live BF16 lossless pack + F_{2^61-1} 1-bit tamper</div>
          </div>
          <div class="portal-controls">
            <button class="portal-btn" data-portal-refresh="portalLab" title="Refresh TFQ+Freivalds Lab">↻ Refresh</button>
            <a class="portal-btn" href="/portal/lab" target="_blank" rel="noopener" title="Open TFQ+Freivalds Lab in new tab">↗ Pop-out</a>
          </div>
        </div>
        <div class="portal-frame-wrap">
          <iframe id="portalLab" class="portal-iframe" src="/portal/lab" data-src="/portal/lab" title="BF16 XENO-TFQ and Freivalds Vault Lab" loading="lazy"></iframe>
        </div>
      </article>

      <article class="portal-card" style="--portal-accent: var(--brass);">
        <div class="portal-card-head">
          <div class="portal-card-meta">
            <div class="portal-card-title"><span class="x-sprite i-prism" style="--sz:26px;"></span> Private RAG + Adjoint Plato's Key</div>
            <div class="portal-card-route">/portal/plato · live FWHT key rotation + 64D→128D KV bridge</div>
          </div>
          <div class="portal-controls">
            <button class="portal-btn" data-portal-refresh="portalPlato" title="Refresh Plato Private RAG Lab">↻ Refresh</button>
            <a class="portal-btn" href="/portal/plato" target="_blank" rel="noopener" title="Open Plato Private RAG Lab in new tab">↗ Pop-out</a>
          </div>
        </div>
        <div class="portal-frame-wrap">
          <iframe id="portalPlato" class="portal-iframe" src="/portal/plato" data-src="/portal/plato" title="Private RAG and Adjoint Plato's Key Live Search" loading="lazy"></iframe>
        </div>
      </article>

      <article class="portal-card" style="--portal-accent: var(--cyan);">
        <div class="portal-card-head">
          <div class="portal-card-meta">
            <div class="portal-card-title"><span class="x-sprite i-pulse" style="--sz:26px;"></span> Live Showcase Sandbox</div>
            <div class="portal-card-route">/portal/showcases · Whitelisted 01 / 02 / 03 runner</div>
          </div>
          <div class="portal-controls">
            <button class="portal-btn" data-portal-refresh="portalShowcases" title="Refresh Showcase Sandbox">↻ Refresh</button>
            <a class="portal-btn" href="/portal/showcases" target="_blank" rel="noopener" title="Open Showcase Sandbox in new tab">↗ Pop-out</a>
          </div>
        </div>
        <div class="portal-frame-wrap">
          <iframe id="portalShowcases" class="portal-iframe" src="/portal/showcases" data-src="/portal/showcases" title="Live Showcase Sandbox" loading="lazy"></iframe>
        </div>
      </article>

      <article class="portal-card" style="--portal-accent: var(--brass);">
        <div class="portal-card-head">
          <div class="portal-card-meta">
            <div class="portal-card-title"><span class="x-sprite i-radar" style="--sz:26px;"></span> Ecosystem Constellation Radar</div>
            <div class="portal-card-route">/portal/ecosystem · bahira public XENO constellation</div>
          </div>
          <div class="portal-controls">
            <button class="portal-btn" data-portal-refresh="portalEcosystem" title="Refresh Ecosystem Radar">↻ Refresh</button>
            <a class="portal-btn" href="/portal/ecosystem" target="_blank" rel="noopener" title="Open Ecosystem Radar in new tab">↗ Pop-out</a>
          </div>
        </div>
        <div class="portal-frame-wrap">
          <iframe id="portalEcosystem" class="portal-iframe" src="/portal/ecosystem" data-src="/portal/ecosystem" title="Ecosystem Constellation Radar" loading="lazy"></iframe>
        </div>
      </article>

      <article class="portal-card" style="--portal-accent: var(--cyan);">
        <div class="portal-card-head">
          <div class="portal-card-meta">
            <div class="portal-card-title"><span class="x-sprite i-ci" style="--sz:26px;"></span> GitHub CI &amp; PyPI Live Pulse</div>
            <div class="portal-card-route">/portal/ci · bahira/xeno workflow &amp; release pulse</div>
          </div>
          <div class="portal-controls">
            <button class="portal-btn" data-portal-refresh="portalCi" title="Refresh CI Pulse">↻ Refresh</button>
            <a class="portal-btn" href="/portal/ci" target="_blank" rel="noopener" title="Open CI Pulse in new tab">↗ Pop-out</a>
          </div>
        </div>
        <div class="portal-frame-wrap">
          <iframe id="portalCi" class="portal-iframe" src="/portal/ci" data-src="/portal/ci" title="GitHub CI and PyPI Live Pulse" loading="lazy"></iframe>
        </div>
      </article>
    </div>
  </section>

  <main class="main-grid">
    <div class="stack">
      <!-- Interactive Folder Heatmap -->
      <section class="panel">
        <div class="panel-header">
          <div class="panel-title">Interactive Folder Heatmap</div>
          <div class="panel-meta" id="heatmapMeta">Click any folder to filter stream</div>
        </div>
        <div class="panel-body">
          <div id="heatmapList" class="heatmap-list">
            <div class="empty-state">Indexing project folders...</div>
          </div>
        </div>
      </section>

      <!-- Live Event Stream -->
      <section class="panel">
        <div class="panel-header">
          <div class="panel-title">Live Filesystem Event Stream</div>
          <div class="panel-meta" id="streamMeta">0 visible</div>
        </div>
        <div class="toolbar">
          <input id="searchInput" class="search-input" type="search" placeholder="Search path, filename, or project..." autocomplete="off" />
          <div class="filter-group" role="group" aria-label="Filter by event type">
            <button class="filter-btn active" data-type="ALL">ALL</button>
            <button class="filter-btn" data-type="CREATED">CREATED</button>
            <button class="filter-btn" data-type="MODIFIED">MODIFIED</button>
            <button class="filter-btn" data-type="DELETED">DELETED</button>
          </div>
          <span id="projectFilterChip" class="project-chip" style="display:none;" title="Click to clear project filter"></span>
        </div>
        <div id="streamWrap" class="stream-wrap">
          <div class="empty-state">Listening for filesystem changes in real time...</div>
        </div>
      </section>
    </div>

    <div class="stack">
      <!-- Machine Telemetry -->
      <section class="panel">
        <div class="panel-header">
          <div class="panel-title">Machine Telemetry</div>
          <div class="panel-meta" id="telRefreshed">—</div>
        </div>
        <div class="panel-body">
          <div class="gauge-block">
            <div class="gauge-head">
              <span>CPU Utilization</span>
              <strong id="cpuVal">0.0%</strong>
            </div>
            <div class="gauge-track"><div id="cpuBar" class="gauge-fill cpu" style="width:0%"></div></div>
          </div>

          <div class="gauge-block" style="margin-bottom:0;">
            <div class="gauge-head">
              <span>Memory Usage</span>
              <strong id="ramVal">0.0 / 0.0 GB (0%)</strong>
            </div>
            <div class="gauge-track"><div id="ramBar" class="gauge-fill ram" style="width:0%"></div></div>
          </div>

          <div class="sys-meta-grid">
            <div class="sys-chip"><span>Host</span><strong id="sysHost">—</strong></div>
            <div class="sys-chip"><span>Cores / Python</span><strong id="sysCores">—</strong></div>
            <div class="sys-chip"><span>Platform</span><strong id="sysOs">—</strong></div>
            <div class="sys-chip"><span>System Uptime</span><strong id="sysUptime">—</strong></div>
          </div>
        </div>
      </section>

      <!-- Latest Git Commits -->
      <section class="panel">
        <div class="panel-header">
          <div class="panel-title">Latest Git Commits</div>
          <div class="panel-meta" id="gitBranchMeta">XENO-2765</div>
        </div>
        <div class="panel-body">
          <div id="gitCommits" class="feed-list">
            <div class="empty-state" style="padding:18px;">Loading commits...</div>
          </div>
        </div>
      </section>

      <!-- GitHub Actions CI Runs -->
      <section class="panel">
        <div class="panel-header">
          <div class="panel-title">GitHub Actions CI</div>
          <div class="panel-meta" id="ciRepoMeta">bahira/xeno</div>
        </div>
        <div class="panel-body">
          <div id="ciRuns" class="feed-list">
            <div class="empty-state" style="padding:18px;">Loading CI runs...</div>
          </div>
        </div>
      </section>
    </div>
  </main>
</div>

<script>
(() => {
  const state = {
    events: [],
    queuedEvents: [],
    projects: [],
    stats: {
      total_events: 0,
      counts_by_type: { CREATED: 0, MODIFIED: 0, DELETED: 0 },
      active_projects: 0,
      total_projects: 0,
      watched_files: 0,
      last_scan_ms: 0,
      scan_ready: false
    },
    telemetry: null,
    paused: false,
    filterType: "ALL",
    filterProject: null,
    searchQuery: "",
    connected: false
  };

  const MAX_UI_EVENTS = 1000;

  const $ = (id) => document.getElementById(id);

  function esc(str) {
    return String(str == null ? "" : str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtNum(n) {
    return Number(n || 0).toLocaleString();
  }

  function fmtUptime(sec) {
    if (sec == null || isNaN(sec)) return "—";
    const d = Math.floor(sec / 86400);
    const h = Math.floor((sec % 86400) / 3600);
    const m = Math.floor((sec % 3600) / 60);
    if (d > 0) return `${d}d ${h}h ${m}m`;
    if (h > 0) return `${h}h ${m}m`;
    return `${m}m`;
  }

  function updateConnectionUI() {
    const pill = $("connStatus");
    const txt = $("connText");
    pill.classList.remove("live", "paused", "offline");
    if (!state.connected) {
      pill.classList.add("offline");
      txt.textContent = "Reconnecting";
    } else if (state.paused) {
      pill.classList.add("paused");
      txt.textContent = "Paused";
    } else {
      pill.classList.add("live");
      txt.textContent = "Live";
    }
    $("queuedNote").textContent = state.queuedEvents.length > 0
      ? `+${state.queuedEvents.length} buffered`
      : "";
  }

  function renderStats() {
    const s = state.stats;
    const c = s.counts_by_type || {};
    $("kpiTotalEvents").textContent = fmtNum(s.total_events);
    $("kpiCreated").textContent = `+${fmtNum(c.CREATED || 0)}`;
    $("kpiModified").textContent = `~${fmtNum(c.MODIFIED || 0)}`;
    $("kpiDeleted").textContent = `-${fmtNum(c.DELETED || 0)}`;
    $("kpiActiveProjects").textContent = fmtNum(s.active_projects);
    $("kpiTotalProjects").textContent = `${fmtNum(s.total_projects)} top-level folders indexed`;
    $("kpiWatchedFiles").textContent = fmtNum(s.watched_files);
    $("kpiScanSpeed").textContent = s.scan_ready
      ? `Last scan ${s.last_scan_ms} ms (#${fmtNum(s.scan_count || 0)})`
      : "Initial directory scan running...";
    $("scanMeta").textContent = s.scan_ready
      ? `• ${s.last_scan_ms} ms scan`
      : "• scanning...";
  }

  function renderHeatmap() {
    const container = $("heatmapList");
    const items = (state.projects || []).slice(0, 10);
    if (!items.length) {
      container.innerHTML = `<div class="empty-state" style="padding:18px;">No project folders indexed yet.</div>`;
      return;
    }

    const maxChanges = Math.max(...items.map((p) => p.changes || 0), 0);
    const maxFiles = Math.max(...items.map((p) => p.files || 0), 1);
    const useChanges = maxChanges > 0;

    $("heatmapMeta").textContent = useChanges
      ? `Top ${items.length} by live activity (click to filter)`
      : `Top ${items.length} by file count (click to filter)`;

    container.innerHTML = items.map((p) => {
      const val = useChanges ? (p.changes || 0) : (p.files || 0);
      const denom = useChanges ? maxChanges : maxFiles;
      const pct = Math.max(3, Math.round((val / denom) * 100));
      const selected = state.filterProject === p.name ? "selected" : "";
      const hot = (p.changes || 0) > 0 ? "hot" : "";
      return `
        <div class="heatmap-row ${selected}" data-project="${esc(p.name)}">
          <div class="hm-name" title="${esc(p.name)}">${esc(p.name)}</div>
          <div class="hm-track"><div class="hm-bar ${hot}" style="width:${pct}%"></div></div>
          <div class="hm-stats"><strong>${fmtNum(p.changes || 0)}</strong> ev · ${fmtNum(p.files || 0)} f</div>
        </div>
      `;
    }).join("");

    container.querySelectorAll(".heatmap-row").forEach((row) => {
      row.addEventListener("click", () => {
        const proj = row.getAttribute("data-project");
        state.filterProject = state.filterProject === proj ? null : proj;
        renderProjectChip();
        renderHeatmap();
        renderEvents();
      });
    });
  }

  function renderProjectChip() {
    const chip = $("projectFilterChip");
    if (state.filterProject) {
      chip.style.display = "inline-flex";
      chip.textContent = `project: ${state.filterProject} ×`;
    } else {
      chip.style.display = "none";
    }
  }

  function getFilteredEvents() {
    const q = state.searchQuery.trim().toLowerCase();
    return state.events.filter((ev) => {
      if (state.filterType !== "ALL" && ev.type !== state.filterType) return false;
      if (state.filterProject && ev.project !== state.filterProject) return false;
      if (q) {
        const hay = `${ev.path} ${ev.project} ${ev.type}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }

  function splitPath(relPath) {
    const idx = relPath.lastIndexOf("/");
    if (idx === -1) return { dir: "", file: relPath };
    return { dir: relPath.slice(0, idx + 1), file: relPath.slice(idx + 1) };
  }

  function renderEvents() {
    const wrap = $("streamWrap");
    const filtered = getFilteredEvents();
    $("streamMeta").textContent = `${fmtNum(filtered.length)} visible / ${fmtNum(state.events.length)} captured`;

    if (!filtered.length) {
      wrap.innerHTML = `<div class="empty-state">${
        state.events.length === 0
          ? "Listening for live CREATED / MODIFIED / DELETED events..."
          : "No events match the current filter."
      }</div>`;
      return;
    }

    // Show newest first, cap DOM nodes at 250 for buttery scrolling.
    const slice = filtered.slice(-250).reverse();
    wrap.innerHTML = slice.map((ev) => {
      const parts = splitPath(ev.path || "");
      return `
        <div class="event-row">
          <div><span class="badge ${esc(ev.type)}">${esc(ev.type)}</span></div>
          <div class="ev-proj" data-project="${esc(ev.project)}" title="Filter by ${esc(ev.project)}">${esc(ev.project)}</div>
          <div class="ev-path" title="${esc(ev.path)}"><span class="dir">${esc(parts.dir)}</span><span class="file">${esc(parts.file)}</span></div>
          <div class="ev-size">${esc(ev.size_human || "")}</div>
          <div class="ev-time">${esc(ev.time_local || "")}</div>
        </div>
      `;
    }).join("");

    wrap.querySelectorAll(".ev-proj").forEach((el) => {
      el.addEventListener("click", () => {
        const proj = el.getAttribute("data-project");
        state.filterProject = state.filterProject === proj ? null : proj;
        renderProjectChip();
        renderHeatmap();
        renderEvents();
      });
    });
  }

  function renderTelemetry(tel) {
    if (!tel) return;
    state.telemetry = tel;
    if (tel.projects) {
      state.projects = tel.projects;
      renderHeatmap();
    }

    $("telRefreshed").textContent = tel.refreshed_local ? `Updated ${tel.refreshed_local}` : "Live";

    const sys = tel.system || {};
    const cpu = Number(sys.cpu_percent || 0);
    const mem = sys.memory || {};
    const ramPct = Number(mem.percent || 0);

    $("cpuVal").textContent = `${cpu.toFixed(1)}%`;
    $("cpuBar").style.width = `${Math.min(100, Math.max(0, cpu))}%`;
    $("cpuBar").classList.toggle("high", cpu >= 85);

    $("ramVal").textContent = `${mem.used_gb || 0} / ${mem.total_gb || 0} GB (${ramPct.toFixed(1)}%)`;
    $("ramBar").style.width = `${Math.min(100, Math.max(0, ramPct))}%`;
    $("ramBar").classList.toggle("high", ramPct >= 85);

    $("sysHost").textContent = sys.hostname || "—";
    $("sysCores").textContent = `${sys.cpu_cores || "?"} cores · Py ${sys.python || "?"}`;
    $("sysOs").textContent = sys.os || "—";
    $("sysUptime").textContent = fmtUptime(sys.uptime_seconds);

    // Git commits
    const git = tel.git || {};
    const branchTxt = git.branch
      ? `${git.branch}${git.dirty_count ? ` · ${git.dirty_count} dirty` : " · clean"}`
      : "unavailable";
    $("gitBranchMeta").textContent = branchTxt;

    const gitEl = $("gitCommits");
    if (!git.available) {
      gitEl.innerHTML = `<div class="fallback-note">${esc(git.error || "Git telemetry unavailable")}</div>`;
    } else if (!(git.commits || []).length) {
      gitEl.innerHTML = `<div class="fallback-note">No commits found.</div>`;
    } else {
      gitEl.innerHTML = git.commits.map((c) => `
        <div class="feed-item">
          <div class="feed-top">
            <span class="commit-hash">${esc(c.hash)}</span>
            <span style="font-size:11.5px; color:var(--text-dim);">${esc(c.relative_time)}</span>
          </div>
          <div class="feed-subject">${esc(c.subject)}</div>
          <div class="feed-sub"><span>by ${esc(c.author)}</span></div>
        </div>
      `).join("");
    }

    // GitHub Actions CI
    const ci = tel.ci || {};
    $("ciRepoMeta").textContent = ci.repo || "bahira/xeno";
    $("kpiCiRepo").textContent = ci.repo || "bahira/xeno";

    const ciEl = $("ciRuns");
    if (!ci.available) {
      ciEl.innerHTML = `<div class="fallback-note">${esc(ci.error || "GitHub CLI telemetry unavailable")}</div>`;
      $("kpiCiHeadline").textContent = "Unavailable";
      $("kpiCiHeadline").style.color = "var(--text-dim)";
      $("kpiCiSub").textContent = ci.error || "gh CLI not available";
    } else if (!(ci.runs || []).length) {
      ciEl.innerHTML = `<div class="fallback-note">No recent workflow runs found.</div>`;
      $("kpiCiHeadline").textContent = "No Runs";
      $("kpiCiSub").textContent = "0 recent workflow runs";
    } else {
      const runs = ci.runs;
      const latest = runs[0];
      const latestState = latest.conclusion || latest.status || "unknown";
      const okCount = runs.filter((r) => r.conclusion === "success").length;
      const activeCount = runs.filter((r) => r.status === "queued" || r.status === "in_progress").length;

      $("kpiCiHeadline").textContent = latestState.toUpperCase();
      $("kpiCiHeadline").style.color =
        latestState === "success" ? "var(--emerald)"
        : (latestState === "failure" ? "var(--rose)" : "var(--amber)");
      $("kpiCiSub").textContent = `${okCount}/${runs.length} passing${activeCount ? ` · ${activeCount} running/queued` : ""}`;

      ciEl.innerHTML = runs.map((r) => {
        const badgeState = (r.conclusion || r.status || "other").toLowerCase();
        const cls = ["success","failure","cancelled","timed_out","queued","in_progress","pending"].includes(badgeState)
          ? badgeState : "other";
        const title = r.displayTitle || r.name || "Workflow run";
        return `
          <div class="feed-item">
            <div class="feed-top">
              <span class="ci-badge ${cls}">${esc(badgeState)}</span>
              <span style="font-family:var(--mono); font-size:11px; color:var(--text-dim);">${esc(r.headBranch || "")} · ${esc(r.event || "")}</span>
            </div>
            <div class="feed-subject">
              ${r.url ? `<a class="ci-link" href="${esc(r.url)}" target="_blank" rel="noopener">${esc(r.name || title)}</a>` : esc(r.name || title)}
            </div>
            <div class="feed-sub">
              <span style="overflow:hidden; text-overflow:ellipsis; white-space:nowrap; max-width:100%;">${esc(title)}</span>
            </div>
          </div>
        `;
      }).join("");
    }
  }

  function applySnapshot(snap) {
    if (!snap) return;
    $("rootPath").textContent = snap.root || "—";
    state.stats = snap.stats || state.stats;
    state.projects = snap.projects || [];
    state.events = (snap.events || []).slice(-MAX_UI_EVENTS);
    renderStats();
    renderHeatmap();
    renderEvents();
    if (snap.telemetry) renderTelemetry(snap.telemetry);
  }

  function pushLiveEvent(ev) {
    if (state.paused) {
      state.queuedEvents.push(ev);
      if (state.queuedEvents.length > MAX_UI_EVENTS) state.queuedEvents.shift();
      updateConnectionUI();
      return;
    }
    state.events.push(ev);
    if (state.events.length > MAX_UI_EVENTS) state.events.shift();

    // Optimistically update local project counter so heatmap feels instant.
    const existing = state.projects.find((p) => p.name === ev.project);
    if (existing) {
      existing.changes = (existing.changes || 0) + 1;
      existing.last_event = ev.timestamp;
    } else {
      state.projects.push({ name: ev.project, changes: 1, files: 1, last_event: ev.timestamp });
    }
    state.projects.sort((a, b) => (b.changes - a.changes) || (b.files - a.files) || a.name.localeCompare(b.name));

    renderHeatmap();
    renderEvents();
  }

  // Controls
  $("searchInput").addEventListener("input", (e) => {
    state.searchQuery = e.target.value;
    renderEvents();
  });

  document.querySelectorAll(".filter-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".filter-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.filterType = btn.getAttribute("data-type") || "ALL";
      renderEvents();
    });
  });

  $("projectFilterChip").addEventListener("click", () => {
    state.filterProject = null;
    renderProjectChip();
    renderHeatmap();
    renderEvents();
  });

  $("pauseBtn").addEventListener("click", () => {
    state.paused = !state.paused;
    $("pauseBtn").textContent = state.paused ? "Resume" : "Pause";
    $("pauseBtn").classList.toggle("warn", state.paused);
    if (!state.paused && state.queuedEvents.length > 0) {
      state.events.push(...state.queuedEvents);
      if (state.events.length > MAX_UI_EVENTS) {
        state.events = state.events.slice(-MAX_UI_EVENTS);
      }
      state.queuedEvents = [];
      renderEvents();
    }
    updateConnectionUI();
  });

  $("clearBtn").addEventListener("click", () => {
    state.events = [];
    state.queuedEvents = [];
    renderEvents();
    updateConnectionUI();
  });

  $("exportBtn").addEventListener("click", () => {
    const payload = {
      exported_at: new Date().toISOString(),
      root: $("rootPath").textContent,
      filter: { type: state.filterType, project: state.filterProject, query: state.searchQuery },
      stats: state.stats,
      events: getFilteredEvents()
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `documents-events-${new Date().toISOString().replace(/[:.]/g, "-")}.json`;
    a.click();
    URL.revokeObjectURL(url);
  });

  $("refreshTelBtn").addEventListener("click", async () => {
    const btn = $("refreshTelBtn");
    btn.textContent = "Refreshing...";
    try {
      await fetch("/api/telemetry/refresh", { method: "POST" });
      setTimeout(async () => {
        const res = await fetch("/api/telemetry");
        if (res.ok) renderTelemetry(await res.json());
        btn.textContent = "Refresh Telemetry";
      }, 900);
    } catch {
      btn.textContent = "Refresh Telemetry";
    }
  });

  // SSE Connection
  function connectSSE() {
    const es = new EventSource("/events");

    es.onopen = () => {
      state.connected = true;
      updateConnectionUI();
    };

    es.onerror = () => {
      state.connected = false;
      updateConnectionUI();
    };

    es.addEventListener("snapshot", (e) => {
      state.connected = true;
      updateConnectionUI();
      try { applySnapshot(JSON.parse(e.data)); } catch {}
    });

    es.addEventListener("fs", (e) => {
      try {
        const ev = JSON.parse(e.data);
        pushLiveEvent(ev);
        if (window.__dopamineOnEvent) window.__dopamineOnEvent(ev);
      } catch {}
    });

    es.addEventListener("stats", (e) => {
      try {
        state.stats = JSON.parse(e.data);
        renderStats();
      } catch {}
    });

    es.addEventListener("telemetry", (e) => {
      try {
        const tel = JSON.parse(e.data);
        renderTelemetry(tel);
        if (window.__dopamineOnTelemetry) window.__dopamineOnTelemetry(tel);
      } catch {}
    });
  }

  // Initial fast REST bootstrap + live SSE stream
  fetch("/api/snapshot")
    .then((r) => r.ok ? r.json() : null)
    .then((snap) => { if (snap) applySnapshot(snap); })
    .catch(() => {})
    .finally(() => connectSSE());
})();

// =========================================================================
// FULL DOPAMINE ENGINE: Web Audio Oriental/RPG/LevelUp Synth + Confetti FX
// =========================================================================
(() => {
  const canvas = document.getElementById("fxCanvas");
  const ctx = canvas.getContext("2d");
  let particles = [];
  let animId = null;

  function resize() {
    canvas.width = window.innerWidth;
    canvas.height = window.innerHeight;
  }
  window.addEventListener("resize", resize);
  resize();

  const COLORS = ["#22d3ee", "#a855f7", "#ec4899", "#fbbf24", "#34d399", "#f97316"];

  function spawnConfetti(count = 75, originY = 0.25) {
    const cx = window.innerWidth * (0.25 + Math.random() * 0.5);
    const cy = window.innerHeight * originY;
    for (let i = 0; i < count; i++) {
      const ang = Math.random() * Math.PI * 2;
      const spd = 2.5 + Math.random() * 9.5;
      particles.push({
        x: cx, y: cy,
        vx: Math.cos(ang) * spd,
        vy: Math.sin(ang) * spd - 3.2,
        g: 0.16 + Math.random() * 0.08,
        size: 4 + Math.random() * 6,
        rot: Math.random() * 6.28,
        vrot: (Math.random() - 0.5) * 0.28,
        color: COLORS[i % COLORS.length],
        life: 1.0,
      });
    }
    if (!animId) tickFx();
  }

  function tickFx() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    particles = particles.filter((p) => p.life > 0.02 && p.y < canvas.height + 40);
    for (const p of particles) {
      p.x += p.vx;
      p.y += p.vy;
      p.vy += p.g;
      p.vx *= 0.99;
      p.rot += p.vrot;
      p.life *= 0.982;
      ctx.save();
      ctx.globalAlpha = p.life;
      ctx.translate(p.x, p.y);
      ctx.rotate(p.rot);
      ctx.fillStyle = p.color;
      ctx.fillRect(-p.size / 2, -p.size / 3, p.size, p.size * 0.6);
      ctx.restore();
    }
    if (particles.length > 0) {
      animId = requestAnimationFrame(tickFx);
    } else {
      animId = null;
    }
  }

  const toastEl = document.getElementById("dopamineToast");
  let toastTimer = null;
  function showToast(msg) {
    toastEl.textContent = msg;
    toastEl.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toastEl.classList.remove("show"), 3400);
  }

  // --- Web Audio API Synthesizer (zero external files) ---
  let audioEnabled = true;
  let audioCtx = null;
  let lastBlipTs = 0;

  function getAudio() {
    if (!audioEnabled) return null;
    if (!audioCtx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return null;
      audioCtx = new AC();
    }
    if (audioCtx.state === "suspended") audioCtx.resume().catch(() => {});
    return audioCtx;
  }

  function playTone(ac, freq, t0, dur, type = "triangle", gainVal = 0.14, vibrato = false) {
    const osc = ac.createOscillator();
    const g = ac.createGain();
    osc.type = type;
    osc.frequency.setValueAtTime(freq, t0);
    if (vibrato) {
      const lfo = ac.createOscillator();
      const lg = ac.createGain();
      lfo.frequency.value = 5.8;
      lg.gain.value = freq * 0.01;
      lfo.connect(lg).connect(osc.frequency);
      lfo.start(t0);
      lfo.stop(t0 + dur);
    }
    g.gain.setValueAtTime(0.0001, t0);
    g.gain.linearRampToValueAtTime(gainVal, t0 + 0.02);
    g.gain.exponentialRampToValueAtTime(0.0001, t0 + dur);
    osc.connect(g).connect(ac.destination);
    osc.start(t0);
    osc.stop(t0 + dur + 0.02);
  }

  function playDoum(ac, t0, vol = 0.32) {
    const osc = ac.createOscillator();
    const g = ac.createGain();
    osc.type = "sine";
    osc.frequency.setValueAtTime(175, t0);
    osc.frequency.exponentialRampToValueAtTime(84, t0 + 0.11);
    g.gain.setValueAtTime(vol, t0);
    g.gain.exponentialRampToValueAtTime(0.001, t0 + 0.24);
    osc.connect(g).connect(ac.destination);
    osc.start(t0);
    osc.stop(t0 + 0.25);
  }

  function playTek(ac, t0, vol = 0.15, bright = 1.0) {
    const osc = ac.createOscillator();
    const g = ac.createGain();
    osc.type = "triangle";
    osc.frequency.setValueAtTime(1550 * bright, t0);
    osc.frequency.exponentialRampToValueAtTime(620 * bright, t0 + 0.045);
    g.gain.setValueAtTime(vol, t0);
    g.gain.exponentialRampToValueAtTime(0.001, t0 + 0.06);
    osc.connect(g).connect(ac.destination);
    osc.start(t0);
    osc.stop(t0 + 0.07);
  }

  function playOrientalFanfare() {
    const ac = getAudio();
    if (!ac) return;
    const now = ac.currentTime + 0.02;
    // Maqam Hijaz on D: D5 Eb5 F#5 G5 A5 Bb5 C6 D6
    const melody = [
      [587.33, 0.00, 0.20], [622.25, 0.20, 0.14], [739.99, 0.34, 0.30],
      [783.99, 0.66, 0.15], [880.00, 0.81, 0.28], [932.33, 1.11, 0.14],
      [880.00, 1.25, 0.14], [739.99, 1.39, 0.22], [880.00, 1.63, 0.14],
      [932.33, 1.77, 0.14], [1046.5, 1.91, 0.15], [1174.66, 2.08, 0.88],
    ];
    for (const [f, s, d] of melody) {
      playTone(ac, f, now + s, d, "triangle", 0.16, true);
      playTone(ac, f * 2, now + s, d * 0.8, "sine", 0.045, false);
    }
    // Oud D3-A3 drone + final chord
    playTone(ac, 146.83, now, 1.1, "sawtooth", 0.05);
    playTone(ac, 220.00, now + 0.02, 1.1, "sawtooth", 0.04);
    playTone(ac, 146.83, now + 2.08, 0.95, "sawtooth", 0.065);
    playTone(ac, 369.99, now + 2.10, 0.92, "triangle", 0.06);
    playTone(ac, 587.33, now + 2.12, 0.90, "triangle", 0.06);
    // Baladi / Maqsum Darbouka groove + roll -> DOUM!
    const drums = [
      [0.00, "D"], [0.22, "D"], [0.55, "T"], [0.88, "D"], [1.21, "T"],
      [1.43, "D"], [1.65, "T"], [1.80, "K"], [1.86, "T"], [1.92, "K"], [1.98, "T"],
      [2.08, "D"],
    ];
    for (const [t, k] of drums) {
      if (k === "D") playDoum(ac, now + t, t >= 2.0 ? 0.42 : 0.28);
      else playTek(ac, now + t, 0.16, k === "K" ? 1.2 : 1.0);
    }
  }

  function playRpgFanfare() {
    const ac = getAudio();
    if (!ac) return;
    const now = ac.currentTime + 0.02;
    const notes = [
      [523.25, 0.00, 0.12], [523.25, 0.13, 0.12], [523.25, 0.26, 0.12],
      [523.25, 0.39, 0.28], [415.30, 0.70, 0.28], [466.16, 1.00, 0.28],
      [523.25, 1.30, 0.18], [466.16, 1.50, 0.13], [523.25, 1.65, 0.85],
      [659.25, 1.65, 0.85], [392.00, 1.65, 0.85],
    ];
    for (const [f, s, d] of notes) playTone(ac, f, now + s, d, "sawtooth", 0.09);
  }

  function playLevelUp() {
    const ac = getAudio();
    if (!ac) return;
    const now = ac.currentTime + 0.02;
    [523.25, 659.25, 783.99, 1046.5, 1318.5].forEach((f, i) => {
      playTone(ac, f, now + i * 0.075, 0.26, "triangle", 0.13);
    });
  }

  function playEventBlip(kind) {
    const nowMs = Date.now();
    if (nowMs - lastBlipTs < 240) return;
    lastBlipTs = nowMs;
    const ac = getAudio();
    if (!ac) return;
    const t = ac.currentTime + 0.01;
    if (kind === "CREATED") playTone(ac, 880, t, 0.11, "sine", 0.09);
    else if (kind === "DELETED") playTone(ac, 260, t, 0.14, "triangle", 0.08);
    else playTone(ac, 587.33, t, 0.07, "sine", 0.05);
  }

  // --- XP, Level & Combo State ---
  let xp = 0;
  let level = 1;
  let combo = 0;
  let comboTimer = null;
  let lastCommitSha = null;
  let lastSuccessRunId = null;

  const lvlBadge = document.getElementById("lvlBadge");
  const xpFill = document.getElementById("xpFill");
  const comboPill = document.getElementById("comboPill");

  function addXp(amount, reason) {
    xp += amount;
    const needed = level * 100;
    if (xp >= needed) {
      xp -= needed;
      level += 1;
      playLevelUp();
      spawnConfetti(65, 0.3);
      showToast(`⚡ LEVEL UP! LVL ${level} (${reason})`);
    }
    const pct = Math.min(100, Math.round((xp / (level * 100)) * 100));
    lvlBadge.textContent = `LVL ${level} · ${xp} XP`;
    xpFill.style.width = `${Math.max(8, pct)}%`;
  }

  window.__dopamineOnEvent = (ev) => {
    combo += 1;
    clearTimeout(comboTimer);
    comboTimer = setTimeout(() => { combo = 0; comboPill.textContent = "COMBO x0"; }, 4500);
    comboPill.textContent = combo >= 5 ? `COMBO x${combo} 🔥` : `COMBO x${combo}`;
    comboPill.classList.add("pop");
    setTimeout(() => comboPill.classList.remove("pop"), 170);

    playEventBlip(ev.event);
    addXp(ev.event === "CREATED" ? 15 : 8, ev.project || "workspace");
    if (combo === 10 || combo === 25 || (combo > 25 && combo % 25 === 0)) {
      playLevelUp();
      spawnConfetti(55, 0.35);
      showToast(`🔥 COMBO x${combo} on ${ev.project || "Documents"}!`);
    }
  };

  window.__dopamineOnTelemetry = (tel) => {
    const commits = tel && tel.git && tel.git.commits ? tel.git.commits : [];
    if (commits.length > 0) {
      const sha = commits[0].sha;
      if (lastCommitSha && sha && sha !== lastCommitSha) {
        playOrientalFanfare();
        spawnConfetti(110, 0.22);
        addXp(60, "git commit");
        showToast(`🎶 NEW COMMIT ${sha}: ${(commits[0].subject || "").slice(0, 48)}`);
      }
      lastCommitSha = sha;
    }
    const runs = tel && tel.ci && tel.ci.runs ? tel.ci.runs : [];
    const topSuccess = runs.find((r) => r.conclusion === "success");
    if (topSuccess) {
      const rid = topSuccess.id || topSuccess.databaseId || topSuccess.name;
      if (lastSuccessRunId && rid !== lastSuccessRunId) {
        playOrientalFanfare();
        spawnConfetti(120, 0.2);
        addXp(80, "CI green");
        showToast(`✅ CI GREEN: ${topSuccess.name || "workflow"}!`);
      }
      lastSuccessRunId = rid;
    }
  };

  // Soundboard bindings
  const audioBtn = document.getElementById("audioToggleBtn");
  audioBtn.addEventListener("click", () => {
    audioEnabled = !audioEnabled;
    audioBtn.textContent = audioEnabled ? "🔊 Audio: ON" : "🔇 Audio: OFF";
    audioBtn.classList.toggle("active", audioEnabled);
  });
  document.getElementById("btnOriental").addEventListener("click", () => {
    playOrientalFanfare(); spawnConfetti(100, 0.25); showToast("🎶 Maqam Hijaz Oriental Fanfare!");
  });
  document.getElementById("btnRpg").addEventListener("click", () => {
    playRpgFanfare(); spawnConfetti(85, 0.25); showToast("🎺 Classic RPG Victory Fanfare!");
  });
  document.getElementById("btnLevelUp").addEventListener("click", () => {
    playLevelUp(); spawnConfetti(60, 0.3); showToast("⚡ Level-Up Arpeggio!");
  });
  document.getElementById("btnConfetti").addEventListener("click", () => {
    spawnConfetti(120, 0.28); showToast("🎉 Full Dopamine Burst!");
  });

  // --- 60FPS Live Telemetry Oscilloscope (CH1 FS-Pulse Cyan, CH2 CPU Brass) ---
  const sc = document.getElementById("scopeCanvas");
  if (sc) {
    const sctx = sc.getContext("2d");
    const N_PTS = 120;
    const ch1 = new Float32Array(N_PTS);
    const ch2 = new Float32Array(N_PTS);
    let spike = 0.0;
    let cpuLevel = 0.22;
    let phase = 0;
    const origOnEv = window.__dopamineOnEvent;
    window.__dopamineOnEvent = (ev) => {
      spike = Math.min(1.0, spike + 0.55);
      if (origOnEv) origOnEv(ev);
    };
    const origOnTel = window.__dopamineOnTelemetry;
    window.__dopamineOnTelemetry = (tel) => {
      const cpu = tel && tel.machine && typeof tel.machine.cpu_percent === "number" ? tel.machine.cpu_percent : 22;
      cpuLevel = Math.max(0.08, Math.min(0.95, cpu / 100));
      if (origOnTel) origOnTel(tel);
    };
    const peakEl = document.getElementById("scopePeak");
    function drawScope() {
      const w = sc.width = sc.clientWidth * (window.devicePixelRatio || 1);
      const h = sc.height = sc.clientHeight * (window.devicePixelRatio || 1);
      phase += 0.14;
      spike *= 0.90;
      ch1.copyWithin(0, 1);
      ch2.copyWithin(0, 1);
      ch1[N_PTS - 1] = Math.min(0.95, 0.12 + spike * 0.78 + Math.sin(phase) * 0.04);
      ch2[N_PTS - 1] = Math.min(0.92, cpuLevel * 0.72 + Math.cos(phase * 0.6) * 0.03);
      if (peakEl) peakEl.textContent = `PULSE ${(spike * 12).toFixed(1)} ev/s · CPU ${Math.round(cpuLevel * 100)}%`;

      sctx.clearRect(0, 0, w, h);
      sctx.strokeStyle = "rgba(56, 189, 248, 0.09)";
      sctx.lineWidth = 1;
      for (let gx = 1; gx < 8; gx++) {
        const x = (w / 8) * gx;
        sctx.beginPath(); sctx.moveTo(x, 0); sctx.lineTo(x, h); sctx.stroke();
      }
      for (let gy = 1; gy < 4; gy++) {
        const y = (h / 4) * gy;
        sctx.beginPath(); sctx.moveTo(0, y); sctx.lineTo(w, y); sctx.stroke();
      }

      function trace(arr, color, glow) {
        sctx.save();
        sctx.strokeStyle = color;
        sctx.lineWidth = 2 * (window.devicePixelRatio || 1);
        sctx.shadowColor = glow;
        sctx.shadowBlur = 8;
        sctx.beginPath();
        for (let i = 0; i < N_PTS; i++) {
          const x = (i / (N_PTS - 1)) * w;
          const y = h - arr[i] * (h * 0.78) - h * 0.1;
          if (i === 0) sctx.moveTo(x, y);
          else sctx.lineTo(x, y);
        }
        sctx.stroke();
        sctx.restore();
      }
      trace(ch2, "#e0b05c", "rgba(224,176,92,0.55)");
      trace(ch1, "#38bdf8", "rgba(56,189,248,0.75)");
      requestAnimationFrame(drawScope);
    }
    requestAnimationFrame(drawScope);
  }

  // Dimension Access Portal iframe refresh buttons
  document.querySelectorAll("[data-portal-refresh]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const id = btn.getAttribute("data-portal-refresh");
      const frame = document.getElementById(id);
      if (frame) {
        const base = frame.getAttribute("data-src") || frame.src.split("?")[0];
        frame.src = `${base}?t=${Date.now()}`;
      }
    });
  });

  // Listen for cross-iframe Dimension Portal fanfare events (e.g. Showcase rc == 0)
  window.addEventListener("message", (event) => {
    if (event.origin && event.origin !== window.location.origin) return;
    const data = event.data;
    if (!data || data.type !== "xeno-fanfare") return;
    const style = String(data.style || "oriental").toLowerCase();
    const label = String(data.label || "Dimension Portal").slice(0, 80);
    if (style === "rpg") {
      playRpgFanfare();
    } else if (style === "levelup") {
      playLevelUp();
    } else {
      playOrientalFanfare();
    }
    spawnConfetti(110, 0.24);
    addXp(50, label);
    showToast(`🎶 ${label} PASSED! +50 XP`);
  });
})();
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# XENO Dimension Access Portal Mini-Pages (/portal/*)
# ---------------------------------------------------------------------------

PORTAL_XVM_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>XVM Arena &amp; Compressed Pager — XENO Dimension Portal</title>
<style>
  :root {
    --bg: #050914;
    --card: rgba(15, 23, 42, 0.86);
    --border: rgba(148, 163, 184, 0.16);
    --text: #f1f5f9;
    --dim: #94a3b8;
    --cyan: #38bdf8;
    --emerald: #34d399;
    --violet: #a78bfa;
    --amber: #fbbf24;
    --rose: #fb7185;
    --mono: ui-monospace, "Cascadia Code", "JetBrains Mono", Consolas, monospace;
    --sans: "Inter", "Segoe UI", system-ui, sans-serif;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; min-height: 100%;
    background: radial-gradient(600px 300px at 15% 0%, rgba(56,189,248,0.12), transparent 60%), var(--bg);
    color: var(--text); font-family: var(--sans); font-size: 12.5px;
  }
  .wrap { padding: 12px 14px 14px; display: flex; flex-direction: column; gap: 10px; }
  .top-row { display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; }
  .pill {
    font-family: var(--mono); font-size: 10.5px; font-weight: 700;
    padding: 3px 8px; border-radius: 999px;
    background: rgba(56,189,248,0.14); border: 1px solid rgba(56,189,248,0.38); color: #bae6fd;
  }
  .pill.em { background: rgba(52,211,153,0.14); border-color: rgba(52,211,153,0.4); color: var(--emerald); }
  .arena-box {
    background: var(--card); border: 1px solid var(--border); border-radius: 11px; padding: 10px 12px;
  }
  .arena-head {
    display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 8px;
    font-size: 11.5px; color: var(--dim); font-family: var(--mono);
  }
  .arena-head strong { color: var(--text); }
  .pages-grid {
    display: grid; grid-template-columns: repeat(12, minmax(0, 1fr)); gap: 4px;
  }
  .page-cell {
    height: 22px; border-radius: 5px; display: grid; place-items: center;
    font-family: var(--mono); font-size: 9.5px; font-weight: 700;
    background: rgba(30, 41, 59, 0.72); border: 1px solid rgba(148,163,184,0.12); color: #64748b;
    transition: all 0.22s ease;
  }
  .page-cell.active {
    background: linear-gradient(135deg, rgba(56,189,248,0.42), rgba(167,139,250,0.46));
    border-color: #38bdf8; color: #fff;
    box-shadow: 0 0 12px rgba(56,189,248,0.55); transform: scale(1.06);
  }
  .page-cell.prefetch {
    background: rgba(52,211,153,0.18); border-color: rgba(52,211,153,0.45); color: #6ee7b7;
  }
  .page-cell.evicted {
    background: rgba(251,191,36,0.14); border-color: rgba(251,191,36,0.35); color: #fde68a;
  }
  .gauges { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .gcard {
    background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 8px 10px;
  }
  .ghead { display: flex; justify-content: space-between; font-size: 11px; color: var(--dim); margin-bottom: 5px; }
  .ghead strong { font-family: var(--mono); color: var(--text); }
  .gtrack { height: 7px; border-radius: 999px; background: rgba(30,41,59,0.9); overflow: hidden; }
  .gfill { height: 100%; border-radius: 999px; transition: width 0.4s ease; }
  .gfill.cpu { background: linear-gradient(90deg, #0ea5e9, #38bdf8); }
  .gfill.ram { background: linear-gradient(90deg, #8b5cf6, #c084fc); }
  .run-row { display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; }
  .run-btn {
    border: 1px solid rgba(56,189,248,0.5);
    background: linear-gradient(135deg, rgba(14,165,233,0.28), rgba(139,92,246,0.28));
    color: #e0f2fe; font-family: var(--sans); font-size: 12px; font-weight: 700;
    padding: 7px 12px; border-radius: 9px; cursor: pointer; transition: all 0.16s ease;
  }
  .run-btn:hover:not(:disabled) { transform: translateY(-1px); box-shadow: 0 0 16px rgba(56,189,248,0.35); }
  .run-btn:disabled { opacity: 0.6; cursor: wait; }
  .meta-txt { font-family: var(--mono); font-size: 11px; color: var(--dim); }
  pre.out {
    margin: 0; padding: 8px 10px; border-radius: 9px;
    background: rgba(2, 6, 23, 0.92); border: 1px solid rgba(148,163,184,0.16);
    font-family: var(--mono); font-size: 10.5px; line-height: 1.4; color: #cbd5e1;
    max-height: 98px; overflow: auto; white-space: pre-wrap; word-break: break-word;
  }
  /* === NO-SLOP SWISS AEROSPACE x MACHINED OBSIDIAN & WARM BRASS THEME === */
  * {
    scrollbar-width: thin;
    scrollbar-color: #c89848 #07090e;
  }
  ::-webkit-scrollbar {
    width: 7px;
    height: 5px;
  }
  ::-webkit-scrollbar-track {
    background: #07090e;
    border-left: 1px solid rgba(224, 176, 92, 0.12);
  }
  ::-webkit-scrollbar-thumb {
    background: linear-gradient(180deg, #9c722c, #e0b05c);
    border-radius: 999px;
    border: 1px solid rgba(6, 7, 10, 0.7);
  }
  ::-webkit-scrollbar-thumb:hover {
    background: linear-gradient(180deg, #38bdf8, #e0b05c);
    box-shadow: 0 0 8px rgba(56, 189, 248, 0.55);
  }
  ::-webkit-scrollbar-corner {
    background: #07090e;
  }
  :root {
    --bg: #06070a;
    --panel: #0c0e13;
    --panel-2: #12151d;
    --text: #f3efe6;
    --muted: #8b93a7;
    --brass: #e0b05c;
    --brass-hi: #f2c97d;
    --cyan: #38bdf8;
    --emerald: #10b981;
    --amber: #e0b05c;
    --violet: #38bdf8;
    --rose: #f43f5e;
    --border: rgba(224, 176, 92, 0.16);
    --border-hi: rgba(224, 176, 92, 0.42);
  }

  body {
    background-color: var(--bg) !important;
    background-image:
      linear-gradient(rgba(224, 176, 92, 0.032) 1px, transparent 1px),
      linear-gradient(90deg, rgba(224, 176, 92, 0.032) 1px, transparent 1px) !important;
    background-size: 36px 36px !important;
    color: var(--text) !important;
    font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace !important;
  }

  body::before {
    content: "";
    position: fixed;
    inset: 0;
    background:
      radial-gradient(ellipse 65% 42% at 50% 0%, rgba(224, 176, 92, 0.09), transparent 70%),
      radial-gradient(ellipse 40% 35% at 92% 90%, rgba(56, 189, 248, 0.07), transparent 70%) !important;
    filter: none !important;
    animation: none !important;
    pointer-events: none;
    z-index: -1;
  }

  h1, .portal-section-title, .portal-card-title {
    font-family: "Syne", sans-serif !important;
    letter-spacing: -0.015em;
  }

  /* === SSS 4x2 SPRITESHEET ENGINE === */
  .x-sprite {
    display: inline-block;
    width: var(--sz, 28px);
    height: var(--sz, 28px);
    background-image: url("/assets/xeno_icons_sheet.png");
    background-size: 400% 200%;
    background-repeat: no-repeat;
    flex-shrink: 0;
    filter: drop-shadow(0 2px 6px rgba(0, 0, 0, 0.65));
    vertical-align: middle;
  }
  .x-sprite.i-reactor  { background-position: 0% 0%; }
  .x-sprite.i-xvm      { background-position: 33.333% 0%; }
  .x-sprite.i-vault    { background-position: 66.666% 0%; }
  .x-sprite.i-radar    { background-position: 100% 0%; }
  .x-sprite.i-ci       { background-position: 0% 100%; }
  .x-sprite.i-oriental { background-position: 33.333% 100%; }
  .x-sprite.i-pulse    { background-position: 66.666% 100%; }
  .x-sprite.i-prism    { background-position: 100% 100%; }

  .logo {
    background: #0a0c11 !important;
    border: 1px solid rgba(224, 176, 92, 0.45) !important;
    box-shadow: 0 0 22px rgba(224, 176, 92, 0.18), inset 0 1px 0 rgba(255,255,255,0.08) !important;
    width: 52px !important;
    height: 52px !important;
    border-radius: 12px !important;
    display: grid !important;
    place-items: center !important;
  }

  .dopamine-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    padding: 12px 16px;
    margin-bottom: 18px;
    border-radius: 10px;
    background: linear-gradient(180deg, #10131a, #0a0c10) !important;
    border: 1px solid rgba(224, 176, 92, 0.34) !important;
    box-shadow: 0 8px 28px rgba(0, 0, 0, 0.55), inset 0 1px 0 rgba(242, 201, 125, 0.14) !important;
  }

  .lvl-badge {
    font-family: "JetBrains Mono", monospace;
    font-weight: 700;
    font-size: 11px;
    letter-spacing: 0.1em;
    padding: 5px 11px;
    border-radius: 4px !important;
    background: #171a22 !important;
    border: 1px solid rgba(224, 176, 92, 0.65) !important;
    color: #f2c97d !important;
    box-shadow: inset 0 0 12px rgba(224, 176, 92, 0.12) !important;
    white-space: nowrap;
  }

  .xp-track {
    flex: 1;
    height: 8px;
    border-radius: 2px !important;
    background: #06070a !important;
    border: 1px solid rgba(224, 176, 92, 0.22) !important;
    overflow: hidden;
  }

  .xp-fill {
    height: 100%;
    width: 12%;
    border-radius: 2px !important;
    background: linear-gradient(90deg, #b88635, #e0b05c, #38bdf8) !important;
    transition: width 0.35s cubic-bezier(0.22, 1, 0.36, 1);
  }

  .combo-pill {
    font-family: "JetBrains Mono", monospace;
    font-weight: 700;
    font-size: 11px;
    letter-spacing: 0.08em;
    padding: 5px 10px;
    border-radius: 4px !important;
    background: rgba(56, 189, 248, 0.1) !important;
    border: 1px solid rgba(56, 189, 248, 0.42) !important;
    color: #7dd3fc !important;
  }

  /* Teenage Engineering-inspired tactile hardware switches */
  .sbtn {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    border-bottom: 2px solid rgba(0, 0, 0, 0.8) !important;
    background: linear-gradient(180deg, #1a1e28, #11141c) !important;
    color: #e6e1d6 !important;
    font-family: "JetBrains Mono", monospace;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    padding: 5px 11px;
    border-radius: 6px !important;
    cursor: pointer;
    transition: transform 0.1s ease, border-color 0.15s ease, box-shadow 0.15s ease;
  }

  .sbtn:hover {
    transform: translateY(-1px);
    border-color: rgba(224, 176, 92, 0.65) !important;
    box-shadow: 0 0 14px rgba(224, 176, 92, 0.22) !important;
  }

  .sbtn:active {
    transform: translateY(1px);
  }

  .sbtn.oriental {
    background: linear-gradient(180deg, #271f13, #17120b) !important;
    border-color: rgba(224, 176, 92, 0.68) !important;
    color: #f5d38e !important;
  }

  .sbtn.active {
    border-color: rgba(16, 185, 129, 0.55) !important;
    color: #6ee7b7 !important;
  }

  .kpi-card, .portal-card {
    background: linear-gradient(180deg, #0f1219, #0a0c10) !important;
    border: 1px solid rgba(224, 176, 92, 0.2) !important;
    border-radius: 10px !important;
    position: relative;
  }

  .kpi-card::after, .portal-card::after {
    content: "";
    position: absolute;
    top: -1px; right: -1px;
    width: 12px; height: 12px;
    border-top: 2px solid var(--brass);
    border-right: 2px solid var(--brass);
    border-top-right-radius: 10px;
    pointer-events: none;
    opacity: 0.72;
  }

  .kpi-value {
    font-variant-numeric: tabular-nums;
    font-family: "JetBrains Mono", monospace !important;
  }

  .portal-card-title {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    font-size: 15px !important;
    color: var(--text) !important;
  }

  .dopamine-toast {
    background: linear-gradient(135deg, #161922, #0d1016) !important;
    border: 1px solid rgba(224, 176, 92, 0.7) !important;
    color: #f5d38e !important;
    box-shadow: 0 14px 40px rgba(0,0,0,0.7), 0 0 24px rgba(224, 176, 92, 0.25) !important;
    font-family: "JetBrains Mono", monospace;
  }
</style>
</head>
<body>
<div class="wrap">
  <div class="top-row">
    <span class="pill" id="xlBackendPill">XL BACKEND: SYNCING...</span>
    <span class="pill em" id="pageStat">RESIDENT: 0.0 / 2048 KB</span>
  </div>

  <div class="gauges" style="grid-template-columns: repeat(4, minmax(0, 1fr));">
    <div class="gcard">
      <div class="ghead"><span>Resident / Budget</span></div>
      <strong id="xvmResKb" style="font-family:var(--mono);font-size:12px;color:#f2c97d;">0.0 / 2048 KB</strong>
    </div>
    <div class="gcard">
      <div class="ghead"><span>Compressed Slabs</span></div>
      <strong id="xvmSlabs" style="font-family:var(--mono);font-size:12px;color:#38bdf8;">0 slabs</strong>
    </div>
    <div class="gcard">
      <div class="ghead"><span>Evictions</span></div>
      <strong id="xvmEvictions" style="font-family:var(--mono);font-size:12px;color:#e0b05c;">0</strong>
    </div>
    <div class="gcard">
      <div class="ghead"><span>SHA-256 Verified</span></div>
      <strong id="xvmSha" style="font-family:var(--mono);font-size:12px;color:#34d399;">0 checks</strong>
    </div>
  </div>

  <div class="arena-box">
    <div class="arena-head">
      <span>Compressed Arena (36 × 1 MiB pages · <span id="xlUsTxt">xl_us: —</span>)</span>
      <strong id="xvmOps">faults: 0 · hits: 0</strong>
    </div>
    <div id="pagesGrid" class="pages-grid"></div>
  </div>

  <div class="gauges">
    <div class="gcard">
      <div class="ghead"><span>Host CPU</span><strong id="cpuTxt">—</strong></div>
      <div class="gtrack"><div id="cpuFill" class="gfill cpu" style="width:0%"></div></div>
    </div>
    <div class="gcard">
      <div class="ghead"><span>Host RAM</span><strong id="ramTxt">—</strong></div>
      <div class="gtrack"><div id="ramFill" class="gfill ram" style="width:0%"></div></div>
    </div>
  </div>

  <div class="run-row">
    <button id="runMoeBtn" class="run-btn">▶ Run Showcase 03 MoE Pager Live</button>
    <span id="runMeta" class="meta-txt">Ready · strict whitelist (03)</span>
  </div>
  <pre id="runOut" class="out">Click "Run Showcase 03 MoE Pager Live" to execute fixed-RAM MoE paging + KV bridge...</pre>
</div>
<script>
(() => {
  const TOTAL_PAGES = 36;
  const grid = document.getElementById("pagesGrid");
  const cells = [];
  for (let i = 0; i < TOTAL_PAGES; i++) {
    const el = document.createElement("div");
    el.className = "page-cell";
    el.textContent = String(i).padStart(2, "0");
    grid.appendChild(el);
    cells.push(el);
  }

  let winStart = 0;
  let faults = 0;
  let hits = 0;

  function stepWindow() {
    const prev = (winStart - 1 + TOTAL_PAGES) % TOTAL_PAGES;
    const p1 = winStart % TOTAL_PAGES;
    const p2 = (winStart + 1) % TOTAL_PAGES;
    const pref = (winStart + 2) % TOTAL_PAGES;
    cells.forEach((c, idx) => {
      c.classList.remove("active", "prefetch", "evicted");
      if (idx === p1 || idx === p2) c.classList.add("active");
      else if (idx === pref) c.classList.add("prefetch");
      else if (idx === prev) c.classList.add("evicted");
    });
    faults += 1;
    hits += 7;
    document.getElementById("xvmOps").textContent = `PAGE ${String(p1).padStart(2,"0")}–${String(p2).padStart(2,"0")} · faults: ${faults} · hits: ${hits}`;
    winStart = (winStart + 1) % TOTAL_PAGES;
  }
  stepWindow();
  setInterval(stepWindow, 850);

  async function pollTelemetry() {
    try {
      const res = await fetch("/api/telemetry");
      if (!res.ok) return;
      const tel = await res.json();
      const sys = tel.system || {};
      const cpu = Number(sys.cpu_percent || 0);
      const mem = sys.memory || {};
      const ramPct = Number(mem.percent || 0);
      document.getElementById("cpuTxt").textContent = `${cpu.toFixed(1)}%`;
      document.getElementById("cpuFill").style.width = `${Math.min(100, Math.max(0, cpu))}%`;
      document.getElementById("ramTxt").textContent = `${mem.used_gb || 0}/${mem.total_gb || 0} GB (${ramPct.toFixed(0)}%)`;
      document.getElementById("ramFill").style.width = `${Math.min(100, Math.max(0, ramPct))}%`;

      const xl = tel.xl_xvm || {};
      const arena = xl.arena || {};
      const backend = xl.backend || "xl-py-parity";
      const resKb = (Number(arena.resident_bytes || 0) / 1024.0).toFixed(1);
      const budKb = Math.round(Number(arena.budget_bytes || 2097152) / 1024.0);
      const slabs = Number(arena.slabs || 0);
      const evictions = Number(arena.evictions || 0);
      const sha = Number(arena.sha256_verifications || 0);
      const xlUs = Number(xl.xl_us || 0).toFixed(1);

      const bp = document.getElementById("xlBackendPill");
      bp.textContent = `XL BACKEND: ${backend}`;
      const isNative = String(backend).includes("c99");
      bp.style.borderColor = isNative ? "rgba(16,185,129,0.55)" : "rgba(224,176,92,0.55)";
      bp.style.color = isNative ? "#6ee7b7" : "#f2c97d";

      document.getElementById("pageStat").textContent = `RESIDENT: ${resKb} / ${budKb} KB`;
      document.getElementById("xvmResKb").textContent = `${resKb} / ${budKb} KB`;
      document.getElementById("xvmSlabs").textContent = `${slabs} slabs`;
      document.getElementById("xvmEvictions").textContent = `${evictions}`;
      document.getElementById("xvmSha").textContent = `${sha} verified`;
      document.getElementById("xlUsTxt").textContent = `xl_rank: ${xlUs} µs`;
    } catch {}
  }
  pollTelemetry();
  setInterval(pollTelemetry, 3500);

  const btn = document.getElementById("runMoeBtn");
  const out = document.getElementById("runOut");
  const meta = document.getElementById("runMeta");
  btn.addEventListener("click", async () => {
    btn.disabled = true;
    btn.textContent = "⏳ Running Showcase 03...";
    meta.textContent = "Executing examples/showcase/03_fixed_ram_moe_and_kv_bridge.py...";
    out.textContent = "Paging compressed .xnt MoE arena...";
    try {
      const res = await fetch("/api/run-showcase", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: "03" }),
      });
      const data = await res.json();
      const combined = [data.stdout || "", data.stderr ? `\n[stderr]\n${data.stderr}` : ""].join("").trim();
      out.textContent = combined || "(no output)";
      meta.textContent = `rc=${data.rc} · ${data.elapsed_ms || 0} ms`;
      meta.style.color = data.rc === 0 ? "#34d399" : "#fb7185";
      if (data.rc === 0 && window.parent && window.parent !== window) {
        window.parent.postMessage(
          { type: "xeno-fanfare", style: "oriental", label: "03 MoE Pager + KV Bridge" },
          "*"
        );
      }
    } catch (err) {
      out.textContent = `Request failed: ${err}`;
      meta.textContent = "Error";
      meta.style.color = "#fb7185";
    } finally {
      btn.disabled = false;
      btn.textContent = "▶ Run Showcase 03 MoE Pager Live";
    }
  });
})();
</script>
</body>
</html>
"""

PORTAL_SHOWCASES_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Live Showcase Sandbox — XENO Dimension Portal</title>
<style>
  :root {
    --bg: #050914;
    --card: rgba(15, 23, 42, 0.88);
    --border: rgba(148, 163, 184, 0.16);
    --text: #f1f5f9;
    --dim: #94a3b8;
    --cyan: #38bdf8;
    --emerald: #34d399;
    --amber: #fbbf24;
    --rose: #fb7185;
    --violet: #a78bfa;
    --mono: ui-monospace, "Cascadia Code", "JetBrains Mono", Consolas, monospace;
    --sans: "Inter", "Segoe UI", system-ui, sans-serif;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; min-height: 100%;
    background: radial-gradient(600px 300px at 85% 0%, rgba(52,211,153,0.11), transparent 60%), var(--bg);
    color: var(--text); font-family: var(--sans); font-size: 12.5px;
  }
  .wrap { padding: 12px 14px 14px; display: flex; flex-direction: column; gap: 10px; height: 100vh; }
  .btn-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px; }
  .sc-btn {
    border: 1px solid rgba(148,163,184,0.26);
    background: rgba(15, 23, 42, 0.84);
    color: #f8fafc; padding: 9px 10px; border-radius: 10px;
    cursor: pointer; text-align: left; transition: all 0.16s ease;
    display: flex; flex-direction: column; gap: 3px;
  }
  .sc-btn:hover:not(:disabled) {
    transform: translateY(-2px); border-color: rgba(52,211,153,0.6);
    background: rgba(16, 185, 129, 0.14); box-shadow: 0 6px 20px rgba(16,185,129,0.16);
  }
  .sc-btn:disabled { opacity: 0.55; cursor: wait; }
  .sc-btn .tag { font-family: var(--mono); font-size: 10px; color: var(--emerald); font-weight: 700; }
  .sc-btn .lbl { font-size: 12px; font-weight: 700; line-height: 1.25; }
  .status-bar {
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
    padding: 7px 11px; border-radius: 9px;
    background: var(--card); border: 1px solid var(--border);
    font-family: var(--mono); font-size: 11px; color: var(--dim);
  }
  .rc-pill {
    padding: 2px 8px; border-radius: 999px; font-weight: 700; font-size: 10.5px;
    background: rgba(148,163,184,0.14); color: #cbd5e1;
  }
  .rc-pill.ok { background: rgba(52,211,153,0.18); color: var(--emerald); }
  .rc-pill.err { background: rgba(251,113,133,0.18); color: var(--rose); }
  .rc-pill.run { background: rgba(251,191,36,0.18); color: var(--amber); }
  pre.term {
    flex: 1 1 auto; margin: 0; padding: 10px 12px; border-radius: 10px;
    background: rgba(2, 6, 23, 0.94); border: 1px solid rgba(56,189,248,0.18);
    font-family: var(--mono); font-size: 11px; line-height: 1.45; color: #e2e8f0;
    overflow: auto; white-space: pre-wrap; word-break: break-word; min-height: 185px;
  }
  @media (max-width: 520px) { .btn-grid { grid-template-columns: 1fr; } }
  /* === NO-SLOP SWISS AEROSPACE x MACHINED OBSIDIAN & WARM BRASS THEME === */
  * {
    scrollbar-width: thin;
    scrollbar-color: #c89848 #07090e;
  }
  ::-webkit-scrollbar {
    width: 7px;
    height: 5px;
  }
  ::-webkit-scrollbar-track {
    background: #07090e;
    border-left: 1px solid rgba(224, 176, 92, 0.12);
  }
  ::-webkit-scrollbar-thumb {
    background: linear-gradient(180deg, #9c722c, #e0b05c);
    border-radius: 999px;
    border: 1px solid rgba(6, 7, 10, 0.7);
  }
  ::-webkit-scrollbar-thumb:hover {
    background: linear-gradient(180deg, #38bdf8, #e0b05c);
    box-shadow: 0 0 8px rgba(56, 189, 248, 0.55);
  }
  ::-webkit-scrollbar-corner {
    background: #07090e;
  }
  :root {
    --bg: #06070a;
    --panel: #0c0e13;
    --panel-2: #12151d;
    --text: #f3efe6;
    --muted: #8b93a7;
    --brass: #e0b05c;
    --brass-hi: #f2c97d;
    --cyan: #38bdf8;
    --emerald: #10b981;
    --amber: #e0b05c;
    --violet: #38bdf8;
    --rose: #f43f5e;
    --border: rgba(224, 176, 92, 0.16);
    --border-hi: rgba(224, 176, 92, 0.42);
  }

  body {
    background-color: var(--bg) !important;
    background-image:
      linear-gradient(rgba(224, 176, 92, 0.032) 1px, transparent 1px),
      linear-gradient(90deg, rgba(224, 176, 92, 0.032) 1px, transparent 1px) !important;
    background-size: 36px 36px !important;
    color: var(--text) !important;
    font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace !important;
  }

  body::before {
    content: "";
    position: fixed;
    inset: 0;
    background:
      radial-gradient(ellipse 65% 42% at 50% 0%, rgba(224, 176, 92, 0.09), transparent 70%),
      radial-gradient(ellipse 40% 35% at 92% 90%, rgba(56, 189, 248, 0.07), transparent 70%) !important;
    filter: none !important;
    animation: none !important;
    pointer-events: none;
    z-index: -1;
  }

  h1, .portal-section-title, .portal-card-title {
    font-family: "Syne", sans-serif !important;
    letter-spacing: -0.015em;
  }

  /* === SSS 4x2 SPRITESHEET ENGINE === */
  .x-sprite {
    display: inline-block;
    width: var(--sz, 28px);
    height: var(--sz, 28px);
    background-image: url("/assets/xeno_icons_sheet.png");
    background-size: 400% 200%;
    background-repeat: no-repeat;
    flex-shrink: 0;
    filter: drop-shadow(0 2px 6px rgba(0, 0, 0, 0.65));
    vertical-align: middle;
  }
  .x-sprite.i-reactor  { background-position: 0% 0%; }
  .x-sprite.i-xvm      { background-position: 33.333% 0%; }
  .x-sprite.i-vault    { background-position: 66.666% 0%; }
  .x-sprite.i-radar    { background-position: 100% 0%; }
  .x-sprite.i-ci       { background-position: 0% 100%; }
  .x-sprite.i-oriental { background-position: 33.333% 100%; }
  .x-sprite.i-pulse    { background-position: 66.666% 100%; }
  .x-sprite.i-prism    { background-position: 100% 100%; }

  .logo {
    background: #0a0c11 !important;
    border: 1px solid rgba(224, 176, 92, 0.45) !important;
    box-shadow: 0 0 22px rgba(224, 176, 92, 0.18), inset 0 1px 0 rgba(255,255,255,0.08) !important;
    width: 52px !important;
    height: 52px !important;
    border-radius: 12px !important;
    display: grid !important;
    place-items: center !important;
  }

  .dopamine-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    padding: 12px 16px;
    margin-bottom: 18px;
    border-radius: 10px;
    background: linear-gradient(180deg, #10131a, #0a0c10) !important;
    border: 1px solid rgba(224, 176, 92, 0.34) !important;
    box-shadow: 0 8px 28px rgba(0, 0, 0, 0.55), inset 0 1px 0 rgba(242, 201, 125, 0.14) !important;
  }

  .lvl-badge {
    font-family: "JetBrains Mono", monospace;
    font-weight: 700;
    font-size: 11px;
    letter-spacing: 0.1em;
    padding: 5px 11px;
    border-radius: 4px !important;
    background: #171a22 !important;
    border: 1px solid rgba(224, 176, 92, 0.65) !important;
    color: #f2c97d !important;
    box-shadow: inset 0 0 12px rgba(224, 176, 92, 0.12) !important;
    white-space: nowrap;
  }

  .xp-track {
    flex: 1;
    height: 8px;
    border-radius: 2px !important;
    background: #06070a !important;
    border: 1px solid rgba(224, 176, 92, 0.22) !important;
    overflow: hidden;
  }

  .xp-fill {
    height: 100%;
    width: 12%;
    border-radius: 2px !important;
    background: linear-gradient(90deg, #b88635, #e0b05c, #38bdf8) !important;
    transition: width 0.35s cubic-bezier(0.22, 1, 0.36, 1);
  }

  .combo-pill {
    font-family: "JetBrains Mono", monospace;
    font-weight: 700;
    font-size: 11px;
    letter-spacing: 0.08em;
    padding: 5px 10px;
    border-radius: 4px !important;
    background: rgba(56, 189, 248, 0.1) !important;
    border: 1px solid rgba(56, 189, 248, 0.42) !important;
    color: #7dd3fc !important;
  }

  /* Teenage Engineering-inspired tactile hardware switches */
  .sbtn {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    border-bottom: 2px solid rgba(0, 0, 0, 0.8) !important;
    background: linear-gradient(180deg, #1a1e28, #11141c) !important;
    color: #e6e1d6 !important;
    font-family: "JetBrains Mono", monospace;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    padding: 5px 11px;
    border-radius: 6px !important;
    cursor: pointer;
    transition: transform 0.1s ease, border-color 0.15s ease, box-shadow 0.15s ease;
  }

  .sbtn:hover {
    transform: translateY(-1px);
    border-color: rgba(224, 176, 92, 0.65) !important;
    box-shadow: 0 0 14px rgba(224, 176, 92, 0.22) !important;
  }

  .sbtn:active {
    transform: translateY(1px);
  }

  .sbtn.oriental {
    background: linear-gradient(180deg, #271f13, #17120b) !important;
    border-color: rgba(224, 176, 92, 0.68) !important;
    color: #f5d38e !important;
  }

  .sbtn.active {
    border-color: rgba(16, 185, 129, 0.55) !important;
    color: #6ee7b7 !important;
  }

  .kpi-card, .portal-card {
    background: linear-gradient(180deg, #0f1219, #0a0c10) !important;
    border: 1px solid rgba(224, 176, 92, 0.2) !important;
    border-radius: 10px !important;
    position: relative;
  }

  .kpi-card::after, .portal-card::after {
    content: "";
    position: absolute;
    top: -1px; right: -1px;
    width: 12px; height: 12px;
    border-top: 2px solid var(--brass);
    border-right: 2px solid var(--brass);
    border-top-right-radius: 10px;
    pointer-events: none;
    opacity: 0.72;
  }

  .kpi-value {
    font-variant-numeric: tabular-nums;
    font-family: "JetBrains Mono", monospace !important;
  }

  .portal-card-title {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    font-size: 15px !important;
    color: var(--text) !important;
  }

  .dopamine-toast {
    background: linear-gradient(135deg, #161922, #0d1016) !important;
    border: 1px solid rgba(224, 176, 92, 0.7) !important;
    color: #f5d38e !important;
    box-shadow: 0 14px 40px rgba(0,0,0,0.7), 0 0 24px rgba(224, 176, 92, 0.25) !important;
    font-family: "JetBrains Mono", monospace;
  }
</style>
</head>
<body>
<div class="wrap">
  <div class="btn-grid">
    <button class="sc-btn" data-id="01" data-label="01 Private RAG">
      <span class="tag">SHOWCASE 01</span>
      <span class="lbl">01 Private RAG</span>
    </button>
    <button class="sc-btn" data-id="02" data-label="02 TFQ+Freivalds Vault">
      <span class="tag">SHOWCASE 02</span>
      <span class="lbl">02 TFQ+Freivalds Vault</span>
    </button>
    <button class="sc-btn" data-id="03" data-label="03 MoE Pager + KV Bridge">
      <span class="tag">SHOWCASE 03</span>
      <span class="lbl">03 MoE Pager + KV Bridge</span>
    </button>
  </div>

  <div class="status-bar">
    <span id="scScript">Whitelist sandbox · POST /api/run-showcase</span>
    <span style="display:flex;align-items:center;gap:8px;">
      <span id="scElapsed">— ms</span>
      <span id="scRc" class="rc-pill">IDLE</span>
    </span>
  </div>

  <pre id="scOut" class="term">Select any XENO Showcase above to run it live.
Passing runs (rc == 0) trigger Oriental Fanfare + Confetti + +50 XP on the main observatory!</pre>
</div>
<script>
(() => {
  const buttons = Array.from(document.querySelectorAll(".sc-btn"));
  const outEl = document.getElementById("scOut");
  const scriptEl = document.getElementById("scScript");
  const elapsedEl = document.getElementById("scElapsed");
  const rcEl = document.getElementById("scRc");

  async function runShowcase(id, label) {
    buttons.forEach((b) => { b.disabled = true; });
    rcEl.className = "rc-pill run";
    rcEl.textContent = "RUNNING";
    elapsedEl.textContent = "...";
    scriptEl.textContent = `Running ${label}...`;
    outEl.textContent = `$ python examples/showcase/${id}_*.py\nRunning...`;

    try {
      const res = await fetch("/api/run-showcase", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: id }),
      });
      const data = await res.json();
      scriptEl.textContent = data.script || label;
      elapsedEl.textContent = `${data.elapsed_ms != null ? data.elapsed_ms : 0} ms`;
      const ok = data.rc === 0;
      rcEl.className = `rc-pill ${ok ? "ok" : "err"}`;
      rcEl.textContent = ok ? "RC 0 · PASS" : `RC ${data.rc}`;
      const body = [data.stdout || "", data.stderr ? `\n--- stderr ---\n${data.stderr}` : ""].join("").trim();
      outEl.textContent = body || data.error || "(empty output)";

      if (ok && window.parent && window.parent !== window) {
        window.parent.postMessage(
          { type: "xeno-fanfare", style: "oriental", label: label },
          "*"
        );
      }
    } catch (err) {
      rcEl.className = "rc-pill err";
      rcEl.textContent = "ERROR";
      outEl.textContent = `Failed to reach /api/run-showcase: ${err}`;
    } finally {
      buttons.forEach((b) => { b.disabled = false; });
    }
  }

  buttons.forEach((btn) => {
    btn.addEventListener("click", () => {
      runShowcase(btn.getAttribute("data-id"), btn.getAttribute("data-label"));
    });
  });
})();
</script>
</body>
</html>
"""

PORTAL_ECOSYSTEM_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Ecosystem Constellation Radar — XENO Dimension Portal</title>
<style>
  :root {
    --bg: #050914;
    --card: rgba(15, 23, 42, 0.86);
    --border: rgba(148, 163, 184, 0.16);
    --text: #f1f5f9;
    --dim: #94a3b8;
    --violet: #a78bfa;
    --cyan: #38bdf8;
    --emerald: #34d399;
    --mono: ui-monospace, "Cascadia Code", "JetBrains Mono", Consolas, monospace;
    --sans: "Inter", "Segoe UI", system-ui, sans-serif;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; min-height: 100%;
    background: radial-gradient(560px 280px at 20% 0%, rgba(167,139,250,0.14), transparent 60%), var(--bg);
    color: var(--text); font-family: var(--sans); font-size: 12px;
  }
  .wrap { padding: 12px 14px 14px; display: flex; flex-direction: column; gap: 10px; }
  .head {
    display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap;
  }
  .radar-pill {
    display: inline-flex; align-items: center; gap: 7px;
    font-family: var(--mono); font-size: 10.5px; font-weight: 700;
    padding: 3px 9px; border-radius: 999px;
    background: rgba(167,139,250,0.16); border: 1px solid rgba(167,139,250,0.42); color: #ddd6fe;
  }
  .dot {
    width: 7px; height: 7px; border-radius: 50%; background: var(--emerald);
    box-shadow: 0 0 10px var(--emerald); animation: blink 1.6s ease-in-out infinite;
  }
  @keyframes blink { 0%,100% { opacity: 1; } 50% { opacity: 0.35; } }
  .rbtn {
    border: 1px solid rgba(148,163,184,0.26); background: rgba(30,41,59,0.72);
    color: #cbd5e1; font-family: var(--mono); font-size: 10.5px; font-weight: 600;
    padding: 4px 9px; border-radius: 7px; cursor: pointer;
  }
  .rbtn:hover { border-color: var(--violet); color: #fff; }
  .grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
  .repo {
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 9px 10px; display: flex; flex-direction: column; gap: 5px;
    border-left: 3px solid var(--acc, var(--violet));
    transition: transform 0.15s ease, border-color 0.15s ease;
  }
  .repo:hover { transform: translateY(-1px); border-color: rgba(167,139,250,0.5); }
  .repo-top { display: flex; align-items: center; justify-content: space-between; gap: 6px; }
  .repo-name {
    font-family: var(--mono); font-size: 12px; font-weight: 700;
    color: #f8fafc; text-decoration: none; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }
  .repo-name:hover { color: var(--cyan); text-decoration: underline; }
  .lang {
    font-family: var(--mono); font-size: 10px; font-weight: 700;
    padding: 2px 6px; border-radius: 6px; background: rgba(30,41,59,0.9); color: #cbd5e1; flex-shrink: 0;
  }
  .syn {
    font-family: var(--mono); font-size: 10px; font-weight: 700;
    padding: 2px 7px; border-radius: 6px; align-self: flex-start;
    background: rgba(56,189,248,0.12); border: 1px solid rgba(56,189,248,0.28); color: #bae6fd;
  }
  .desc {
    color: var(--dim); font-size: 11px; line-height: 1.35;
    display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden;
  }
  .foot { font-family: var(--mono); font-size: 10px; color: #64748b; display: flex; justify-content: space-between; }
  @media (max-width: 520px) { .grid { grid-template-columns: 1fr; } }
  /* === NO-SLOP SWISS AEROSPACE x MACHINED OBSIDIAN & WARM BRASS THEME === */
  * {
    scrollbar-width: thin;
    scrollbar-color: #c89848 #07090e;
  }
  ::-webkit-scrollbar {
    width: 7px;
    height: 5px;
  }
  ::-webkit-scrollbar-track {
    background: #07090e;
    border-left: 1px solid rgba(224, 176, 92, 0.12);
  }
  ::-webkit-scrollbar-thumb {
    background: linear-gradient(180deg, #9c722c, #e0b05c);
    border-radius: 999px;
    border: 1px solid rgba(6, 7, 10, 0.7);
  }
  ::-webkit-scrollbar-thumb:hover {
    background: linear-gradient(180deg, #38bdf8, #e0b05c);
    box-shadow: 0 0 8px rgba(56, 189, 248, 0.55);
  }
  ::-webkit-scrollbar-corner {
    background: #07090e;
  }
  :root {
    --bg: #06070a;
    --panel: #0c0e13;
    --panel-2: #12151d;
    --text: #f3efe6;
    --muted: #8b93a7;
    --brass: #e0b05c;
    --brass-hi: #f2c97d;
    --cyan: #38bdf8;
    --emerald: #10b981;
    --amber: #e0b05c;
    --violet: #38bdf8;
    --rose: #f43f5e;
    --border: rgba(224, 176, 92, 0.16);
    --border-hi: rgba(224, 176, 92, 0.42);
  }

  body {
    background-color: var(--bg) !important;
    background-image:
      linear-gradient(rgba(224, 176, 92, 0.032) 1px, transparent 1px),
      linear-gradient(90deg, rgba(224, 176, 92, 0.032) 1px, transparent 1px) !important;
    background-size: 36px 36px !important;
    color: var(--text) !important;
    font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace !important;
  }

  body::before {
    content: "";
    position: fixed;
    inset: 0;
    background:
      radial-gradient(ellipse 65% 42% at 50% 0%, rgba(224, 176, 92, 0.09), transparent 70%),
      radial-gradient(ellipse 40% 35% at 92% 90%, rgba(56, 189, 248, 0.07), transparent 70%) !important;
    filter: none !important;
    animation: none !important;
    pointer-events: none;
    z-index: -1;
  }

  h1, .portal-section-title, .portal-card-title {
    font-family: "Syne", sans-serif !important;
    letter-spacing: -0.015em;
  }

  /* === SSS 4x2 SPRITESHEET ENGINE === */
  .x-sprite {
    display: inline-block;
    width: var(--sz, 28px);
    height: var(--sz, 28px);
    background-image: url("/assets/xeno_icons_sheet.png");
    background-size: 400% 200%;
    background-repeat: no-repeat;
    flex-shrink: 0;
    filter: drop-shadow(0 2px 6px rgba(0, 0, 0, 0.65));
    vertical-align: middle;
  }
  .x-sprite.i-reactor  { background-position: 0% 0%; }
  .x-sprite.i-xvm      { background-position: 33.333% 0%; }
  .x-sprite.i-vault    { background-position: 66.666% 0%; }
  .x-sprite.i-radar    { background-position: 100% 0%; }
  .x-sprite.i-ci       { background-position: 0% 100%; }
  .x-sprite.i-oriental { background-position: 33.333% 100%; }
  .x-sprite.i-pulse    { background-position: 66.666% 100%; }
  .x-sprite.i-prism    { background-position: 100% 100%; }

  .logo {
    background: #0a0c11 !important;
    border: 1px solid rgba(224, 176, 92, 0.45) !important;
    box-shadow: 0 0 22px rgba(224, 176, 92, 0.18), inset 0 1px 0 rgba(255,255,255,0.08) !important;
    width: 52px !important;
    height: 52px !important;
    border-radius: 12px !important;
    display: grid !important;
    place-items: center !important;
  }

  .dopamine-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    padding: 12px 16px;
    margin-bottom: 18px;
    border-radius: 10px;
    background: linear-gradient(180deg, #10131a, #0a0c10) !important;
    border: 1px solid rgba(224, 176, 92, 0.34) !important;
    box-shadow: 0 8px 28px rgba(0, 0, 0, 0.55), inset 0 1px 0 rgba(242, 201, 125, 0.14) !important;
  }

  .lvl-badge {
    font-family: "JetBrains Mono", monospace;
    font-weight: 700;
    font-size: 11px;
    letter-spacing: 0.1em;
    padding: 5px 11px;
    border-radius: 4px !important;
    background: #171a22 !important;
    border: 1px solid rgba(224, 176, 92, 0.65) !important;
    color: #f2c97d !important;
    box-shadow: inset 0 0 12px rgba(224, 176, 92, 0.12) !important;
    white-space: nowrap;
  }

  .xp-track {
    flex: 1;
    height: 8px;
    border-radius: 2px !important;
    background: #06070a !important;
    border: 1px solid rgba(224, 176, 92, 0.22) !important;
    overflow: hidden;
  }

  .xp-fill {
    height: 100%;
    width: 12%;
    border-radius: 2px !important;
    background: linear-gradient(90deg, #b88635, #e0b05c, #38bdf8) !important;
    transition: width 0.35s cubic-bezier(0.22, 1, 0.36, 1);
  }

  .combo-pill {
    font-family: "JetBrains Mono", monospace;
    font-weight: 700;
    font-size: 11px;
    letter-spacing: 0.08em;
    padding: 5px 10px;
    border-radius: 4px !important;
    background: rgba(56, 189, 248, 0.1) !important;
    border: 1px solid rgba(56, 189, 248, 0.42) !important;
    color: #7dd3fc !important;
  }

  /* Teenage Engineering-inspired tactile hardware switches */
  .sbtn {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    border-bottom: 2px solid rgba(0, 0, 0, 0.8) !important;
    background: linear-gradient(180deg, #1a1e28, #11141c) !important;
    color: #e6e1d6 !important;
    font-family: "JetBrains Mono", monospace;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    padding: 5px 11px;
    border-radius: 6px !important;
    cursor: pointer;
    transition: transform 0.1s ease, border-color 0.15s ease, box-shadow 0.15s ease;
  }

  .sbtn:hover {
    transform: translateY(-1px);
    border-color: rgba(224, 176, 92, 0.65) !important;
    box-shadow: 0 0 14px rgba(224, 176, 92, 0.22) !important;
  }

  .sbtn:active {
    transform: translateY(1px);
  }

  .sbtn.oriental {
    background: linear-gradient(180deg, #271f13, #17120b) !important;
    border-color: rgba(224, 176, 92, 0.68) !important;
    color: #f5d38e !important;
  }

  .sbtn.active {
    border-color: rgba(16, 185, 129, 0.55) !important;
    color: #6ee7b7 !important;
  }

  .kpi-card, .portal-card {
    background: linear-gradient(180deg, #0f1219, #0a0c10) !important;
    border: 1px solid rgba(224, 176, 92, 0.2) !important;
    border-radius: 10px !important;
    position: relative;
  }

  .kpi-card::after, .portal-card::after {
    content: "";
    position: absolute;
    top: -1px; right: -1px;
    width: 12px; height: 12px;
    border-top: 2px solid var(--brass);
    border-right: 2px solid var(--brass);
    border-top-right-radius: 10px;
    pointer-events: none;
    opacity: 0.72;
  }

  .kpi-value {
    font-variant-numeric: tabular-nums;
    font-family: "JetBrains Mono", monospace !important;
  }

  .portal-card-title {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    font-size: 15px !important;
    color: var(--text) !important;
  }

  .dopamine-toast {
    background: linear-gradient(135deg, #161922, #0d1016) !important;
    border: 1px solid rgba(224, 176, 92, 0.7) !important;
    color: #f5d38e !important;
    box-shadow: 0 14px 40px rgba(0,0,0,0.7), 0 0 24px rgba(224, 176, 92, 0.25) !important;
    font-family: "JetBrains Mono", monospace;
  }
</style>
</head>
<body>
<div class="wrap">
  <div class="head">
    <span class="radar-pill"><span class="dot"></span><span id="ecoMeta">Scanning bahira constellation...</span></span>
    <button id="refreshBtn" class="rbtn">↻ Refresh</button>
  </div>
  <div id="ecoGrid" class="grid"></div>
</div>
<script>
(() => {
  function esc(s) {
    return String(s == null ? "" : s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
  }
  function shortDate(iso) {
    if (!iso) return "";
    return String(iso).slice(0, 10);
  }
  async function load(force = false) {
    const meta = document.getElementById("ecoMeta");
    const grid = document.getElementById("ecoGrid");
    try {
      const res = await fetch(force ? "/api/ecosystem?refresh=1" : "/api/ecosystem");
      const data = await res.json();
      const repos = (data.repos || []).filter((r) => r.constellation).concat(
        (data.repos || []).filter((r) => !r.constellation).slice(0, 4)
      );
      meta.textContent = `${data.owner || "bahira"} · ${data.constellation_count || 0} core stars · ${data.source || "live"}`;
      grid.innerHTML = repos.map((r) => `
        <div class="repo" style="--acc:${esc(r.accent || "#a78bfa")}">
          <div class="repo-top">
            <a class="repo-name" href="${esc(r.url)}" target="_blank" rel="noopener">${esc(r.name)}</a>
            <span class="lang">${esc(r.language || "Multi")}</span>
          </div>
          <span class="syn">${esc(r.synergy || r.role || "Constellation")}</span>
          <div class="desc" title="${esc(r.description)}">${esc(r.description || "Public XENO ecosystem repository.")}</div>
          <div class="foot"><span>${esc(r.role || "Repo")}</span><span>upd ${esc(shortDate(r.updatedAt))}</span></div>
        </div>
      `).join("");
    } catch (err) {
      meta.textContent = "Failed to load /api/ecosystem";
      grid.innerHTML = `<div style="color:#fb7185;font-family:var(--mono);">${esc(err)}</div>`;
    }
  }
  document.getElementById("refreshBtn").addEventListener("click", () => load(true));
  load(false);
})();
</script>
</body>
</html>
"""

PORTAL_CI_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>GitHub CI &amp; PyPI Live Pulse — XENO Dimension Portal</title>
<style>
  :root {
    --bg: #050914;
    --card: rgba(15, 23, 42, 0.86);
    --border: rgba(148, 163, 184, 0.16);
    --text: #f1f5f9;
    --dim: #94a3b8;
    --cyan: #38bdf8;
    --emerald: #34d399;
    --amber: #fbbf24;
    --rose: #fb7185;
    --mono: ui-monospace, "Cascadia Code", "JetBrains Mono", Consolas, monospace;
    --sans: "Inter", "Segoe UI", system-ui, sans-serif;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; min-height: 100%;
    background: radial-gradient(560px 260px at 80% 0%, rgba(251,191,36,0.11), transparent 60%), var(--bg);
    color: var(--text); font-family: var(--sans); font-size: 12px;
  }
  .wrap { padding: 12px 14px 14px; display: flex; flex-direction: column; gap: 10px; }
  .pulse-bar {
    display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap;
    padding: 9px 12px; border-radius: 10px;
    background: var(--card); border: 1px solid var(--border);
  }
  .pulse-left { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .badge {
    font-family: var(--mono); font-size: 10px; font-weight: 800; text-transform: uppercase;
    padding: 3px 8px; border-radius: 999px;
  }
  .badge.success { background: rgba(52,211,153,0.18); color: var(--emerald); }
  .badge.failure, .badge.cancelled, .badge.timed_out { background: rgba(251,113,133,0.18); color: var(--rose); }
  .badge.queued, .badge.in_progress, .badge.pending { background: rgba(251,191,36,0.18); color: var(--amber); }
  .badge.other { background: rgba(56,189,248,0.16); color: var(--cyan); }
  .pypi-chip {
    font-family: var(--mono); font-size: 10px; font-weight: 700;
    padding: 2px 8px; border-radius: 6px; text-decoration: none;
    background: rgba(56,189,248,0.12); border: 1px solid rgba(56,189,248,0.3); color: #bae6fd;
  }
  .pypi-chip:hover { background: rgba(56,189,248,0.22); }
  .meter-track { height: 6px; border-radius: 999px; background: rgba(30,41,59,0.9); overflow: hidden; }
  .meter-fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #10b981, #38bdf8); transition: width 0.4s ease; }
  .runs { display: flex; flex-direction: column; gap: 7px; }
  .run {
    background: var(--card); border: 1px solid var(--border); border-radius: 9px;
    padding: 8px 10px; display: flex; flex-direction: column; gap: 4px;
  }
  .run-top { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
  .run-title { font-size: 12px; font-weight: 700; color: #f8fafc; text-decoration: none; }
  .run-title:hover { color: var(--cyan); text-decoration: underline; }
  .run-meta { font-family: var(--mono); font-size: 10.5px; color: var(--dim); display: flex; justify-content: space-between; gap: 8px; }
  .note {
    padding: 12px; border-radius: 9px; border: 1px dashed rgba(148,163,184,0.28);
    color: var(--dim); font-family: var(--mono); font-size: 11px;
  }
  /* === NO-SLOP SWISS AEROSPACE x MACHINED OBSIDIAN & WARM BRASS THEME === */
  * {
    scrollbar-width: thin;
    scrollbar-color: #c89848 #07090e;
  }
  ::-webkit-scrollbar {
    width: 7px;
    height: 5px;
  }
  ::-webkit-scrollbar-track {
    background: #07090e;
    border-left: 1px solid rgba(224, 176, 92, 0.12);
  }
  ::-webkit-scrollbar-thumb {
    background: linear-gradient(180deg, #9c722c, #e0b05c);
    border-radius: 999px;
    border: 1px solid rgba(6, 7, 10, 0.7);
  }
  ::-webkit-scrollbar-thumb:hover {
    background: linear-gradient(180deg, #38bdf8, #e0b05c);
    box-shadow: 0 0 8px rgba(56, 189, 248, 0.55);
  }
  ::-webkit-scrollbar-corner {
    background: #07090e;
  }
  :root {
    --bg: #06070a;
    --panel: #0c0e13;
    --panel-2: #12151d;
    --text: #f3efe6;
    --muted: #8b93a7;
    --brass: #e0b05c;
    --brass-hi: #f2c97d;
    --cyan: #38bdf8;
    --emerald: #10b981;
    --amber: #e0b05c;
    --violet: #38bdf8;
    --rose: #f43f5e;
    --border: rgba(224, 176, 92, 0.16);
    --border-hi: rgba(224, 176, 92, 0.42);
  }

  body {
    background-color: var(--bg) !important;
    background-image:
      linear-gradient(rgba(224, 176, 92, 0.032) 1px, transparent 1px),
      linear-gradient(90deg, rgba(224, 176, 92, 0.032) 1px, transparent 1px) !important;
    background-size: 36px 36px !important;
    color: var(--text) !important;
    font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace !important;
  }

  body::before {
    content: "";
    position: fixed;
    inset: 0;
    background:
      radial-gradient(ellipse 65% 42% at 50% 0%, rgba(224, 176, 92, 0.09), transparent 70%),
      radial-gradient(ellipse 40% 35% at 92% 90%, rgba(56, 189, 248, 0.07), transparent 70%) !important;
    filter: none !important;
    animation: none !important;
    pointer-events: none;
    z-index: -1;
  }

  h1, .portal-section-title, .portal-card-title {
    font-family: "Syne", sans-serif !important;
    letter-spacing: -0.015em;
  }

  /* === SSS 4x2 SPRITESHEET ENGINE === */
  .x-sprite {
    display: inline-block;
    width: var(--sz, 28px);
    height: var(--sz, 28px);
    background-image: url("/assets/xeno_icons_sheet.png");
    background-size: 400% 200%;
    background-repeat: no-repeat;
    flex-shrink: 0;
    filter: drop-shadow(0 2px 6px rgba(0, 0, 0, 0.65));
    vertical-align: middle;
  }
  .x-sprite.i-reactor  { background-position: 0% 0%; }
  .x-sprite.i-xvm      { background-position: 33.333% 0%; }
  .x-sprite.i-vault    { background-position: 66.666% 0%; }
  .x-sprite.i-radar    { background-position: 100% 0%; }
  .x-sprite.i-ci       { background-position: 0% 100%; }
  .x-sprite.i-oriental { background-position: 33.333% 100%; }
  .x-sprite.i-pulse    { background-position: 66.666% 100%; }
  .x-sprite.i-prism    { background-position: 100% 100%; }

  .logo {
    background: #0a0c11 !important;
    border: 1px solid rgba(224, 176, 92, 0.45) !important;
    box-shadow: 0 0 22px rgba(224, 176, 92, 0.18), inset 0 1px 0 rgba(255,255,255,0.08) !important;
    width: 52px !important;
    height: 52px !important;
    border-radius: 12px !important;
    display: grid !important;
    place-items: center !important;
  }

  .dopamine-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    padding: 12px 16px;
    margin-bottom: 18px;
    border-radius: 10px;
    background: linear-gradient(180deg, #10131a, #0a0c10) !important;
    border: 1px solid rgba(224, 176, 92, 0.34) !important;
    box-shadow: 0 8px 28px rgba(0, 0, 0, 0.55), inset 0 1px 0 rgba(242, 201, 125, 0.14) !important;
  }

  .lvl-badge {
    font-family: "JetBrains Mono", monospace;
    font-weight: 700;
    font-size: 11px;
    letter-spacing: 0.1em;
    padding: 5px 11px;
    border-radius: 4px !important;
    background: #171a22 !important;
    border: 1px solid rgba(224, 176, 92, 0.65) !important;
    color: #f2c97d !important;
    box-shadow: inset 0 0 12px rgba(224, 176, 92, 0.12) !important;
    white-space: nowrap;
  }

  .xp-track {
    flex: 1;
    height: 8px;
    border-radius: 2px !important;
    background: #06070a !important;
    border: 1px solid rgba(224, 176, 92, 0.22) !important;
    overflow: hidden;
  }

  .xp-fill {
    height: 100%;
    width: 12%;
    border-radius: 2px !important;
    background: linear-gradient(90deg, #b88635, #e0b05c, #38bdf8) !important;
    transition: width 0.35s cubic-bezier(0.22, 1, 0.36, 1);
  }

  .combo-pill {
    font-family: "JetBrains Mono", monospace;
    font-weight: 700;
    font-size: 11px;
    letter-spacing: 0.08em;
    padding: 5px 10px;
    border-radius: 4px !important;
    background: rgba(56, 189, 248, 0.1) !important;
    border: 1px solid rgba(56, 189, 248, 0.42) !important;
    color: #7dd3fc !important;
  }

  /* Teenage Engineering-inspired tactile hardware switches */
  .sbtn {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    border-bottom: 2px solid rgba(0, 0, 0, 0.8) !important;
    background: linear-gradient(180deg, #1a1e28, #11141c) !important;
    color: #e6e1d6 !important;
    font-family: "JetBrains Mono", monospace;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    padding: 5px 11px;
    border-radius: 6px !important;
    cursor: pointer;
    transition: transform 0.1s ease, border-color 0.15s ease, box-shadow 0.15s ease;
  }

  .sbtn:hover {
    transform: translateY(-1px);
    border-color: rgba(224, 176, 92, 0.65) !important;
    box-shadow: 0 0 14px rgba(224, 176, 92, 0.22) !important;
  }

  .sbtn:active {
    transform: translateY(1px);
  }

  .sbtn.oriental {
    background: linear-gradient(180deg, #271f13, #17120b) !important;
    border-color: rgba(224, 176, 92, 0.68) !important;
    color: #f5d38e !important;
  }

  .sbtn.active {
    border-color: rgba(16, 185, 129, 0.55) !important;
    color: #6ee7b7 !important;
  }

  .kpi-card, .portal-card {
    background: linear-gradient(180deg, #0f1219, #0a0c10) !important;
    border: 1px solid rgba(224, 176, 92, 0.2) !important;
    border-radius: 10px !important;
    position: relative;
  }

  .kpi-card::after, .portal-card::after {
    content: "";
    position: absolute;
    top: -1px; right: -1px;
    width: 12px; height: 12px;
    border-top: 2px solid var(--brass);
    border-right: 2px solid var(--brass);
    border-top-right-radius: 10px;
    pointer-events: none;
    opacity: 0.72;
  }

  .kpi-value {
    font-variant-numeric: tabular-nums;
    font-family: "JetBrains Mono", monospace !important;
  }

  .portal-card-title {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    font-size: 15px !important;
    color: var(--text) !important;
  }

  .dopamine-toast {
    background: linear-gradient(135deg, #161922, #0d1016) !important;
    border: 1px solid rgba(224, 176, 92, 0.7) !important;
    color: #f5d38e !important;
    box-shadow: 0 14px 40px rgba(0,0,0,0.7), 0 0 24px rgba(224, 176, 92, 0.25) !important;
    font-family: "JetBrains Mono", monospace;
  }
</style>
</head>
<body>
<div class="wrap">
  <div class="pulse-bar">
    <div class="pulse-left">
      <span id="ciStatusBadge" class="badge other">SYNCING</span>
      <strong id="ciRepo" style="font-family:var(--mono);font-size:11.5px;">bahira/xeno</strong>
      <span id="ciRate" style="font-family:var(--mono);font-size:10.5px;color:var(--dim);">—</span>
    </div>
    <div style="display:flex;align-items:center;gap:6px;">
      <a class="pypi-chip" href="https://pypi.org/project/xl-lang/" target="_blank" rel="noopener">PyPI: xl-lang</a>
      <span id="ciTime" style="font-family:var(--mono);font-size:10px;color:#64748b;">auto 10s</span>
    </div>
  </div>
  <div class="meter-track"><div id="ciMeter" class="meter-fill" style="width:0%"></div></div>
  <div id="ciList" class="runs"><div class="note">Loading GitHub Actions workflow runs...</div></div>
</div>
<script>
(() => {
  function esc(s) {
    return String(s == null ? "" : s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
  }
  async function poll() {
    try {
      const res = await fetch("/api/telemetry");
      if (!res.ok) return;
      const tel = await res.json();
      const ci = tel.ci || {};
      document.getElementById("ciRepo").textContent = ci.repo || "bahira/xeno";
      document.getElementById("ciTime").textContent = tel.refreshed_local ? `@ ${tel.refreshed_local}` : "live";
      const list = document.getElementById("ciList");
      const badge = document.getElementById("ciStatusBadge");
      const meter = document.getElementById("ciMeter");
      const rateEl = document.getElementById("ciRate");

      if (!ci.available) {
        badge.className = "badge other";
        badge.textContent = "OFFLINE";
        rateEl.textContent = "gh unavailable";
        meter.style.width = "0%";
        list.innerHTML = `<div class="note">${esc(ci.error || "GitHub CLI telemetry unavailable")}</div>`;
        return;
      }
      const runs = ci.runs || [];
      if (!runs.length) {
        badge.className = "badge other";
        badge.textContent = "NO RUNS";
        rateEl.textContent = "0 recent";
        meter.style.width = "0%";
        list.innerHTML = `<div class="note">No recent workflow runs found.</div>`;
        return;
      }
      const latest = runs[0];
      const st = String(latest.conclusion || latest.status || "other").toLowerCase();
      const cls = ["success","failure","cancelled","timed_out","queued","in_progress","pending"].includes(st) ? st : "other";
      badge.className = `badge ${cls}`;
      badge.textContent = st.toUpperCase();
      const okCount = runs.filter((r) => r.conclusion === "success").length;
      const pct = Math.round((okCount / runs.length) * 100);
      rateEl.textContent = `${okCount}/${runs.length} green (${pct}%)`;
      meter.style.width = `${pct}%`;

      list.innerHTML = runs.map((r) => {
        const bst = String(r.conclusion || r.status || "other").toLowerCase();
        const bcls = ["success","failure","cancelled","timed_out","queued","in_progress","pending"].includes(bst) ? bst : "other";
        const title = r.displayTitle || r.name || "Workflow run";
        return `
          <div class="run">
            <div class="run-top">
              <span class="badge ${bcls}">${esc(bst)}</span>
              <span style="font-family:var(--mono);font-size:10px;color:var(--dim);">${esc(r.headBranch || "")} · ${esc(r.event || "")}</span>
            </div>
            ${r.url ? `<a class="run-title" href="${esc(r.url)}" target="_blank" rel="noopener">${esc(r.name || title)}</a>` : `<div class="run-title">${esc(r.name || title)}</div>`}
            <div class="run-meta">
              <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${esc(title)}</span>
            </div>
          </div>
        `;
      }).join("");
    } catch {}
  }
  poll();
  setInterval(poll, 10000);
})();
</script>
</body>
</html>
"""

PORTAL_LAB_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>BF16 XENO-TFQ + Freivalds Vault Lab — XENO Dimension Portal</title>
<style>
  :root {
    --bg: #06070a;
    --panel: #0c0e13;
    --panel-2: #12151d;
    --text: #f3efe6;
    --dim: #8b93a7;
    --brass: #e0b05c;
    --brass-hi: #f2c97d;
    --cyan: #38bdf8;
    --emerald: #10b981;
    --rose: #f43f5e;
    --border: rgba(224, 176, 92, 0.22);
    --mono: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; min-height: 100%;
    background-color: var(--bg);
    background-image:
      linear-gradient(rgba(224, 176, 92, 0.032) 1px, transparent 1px),
      linear-gradient(90deg, rgba(224, 176, 92, 0.032) 1px, transparent 1px);
    background-size: 36px 36px;
    color: var(--text); font-family: var(--mono); font-size: 12px;
  }
  .x-sprite {
    display: inline-block; width: var(--sz, 22px); height: var(--sz, 22px);
    background-image: url("/assets/xeno_icons_sheet.png");
    background-size: 400% 200%; background-repeat: no-repeat; vertical-align: middle;
  }
  .x-sprite.i-vault { background-position: 66.666% 0%; }
  .wrap { padding: 12px 14px 14px; display: flex; flex-direction: column; gap: 10px; }
  .ctrl-row {
    display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap;
    padding: 9px 11px; border-radius: 10px;
    background: linear-gradient(180deg, #10131a, #0a0c10);
    border: 1px solid var(--border);
  }
  .size-group { display: inline-flex; align-items: center; gap: 6px; }
  .sz-btn {
    border: 1px solid rgba(255,255,255,0.14); background: #141822; color: #cbd5e1;
    font-family: var(--mono); font-size: 11px; font-weight: 700;
    padding: 5px 10px; border-radius: 6px; cursor: pointer;
  }
  .sz-btn.active {
    border-color: var(--brass); background: rgba(224,176,92,0.18); color: var(--brass-hi);
  }
  .run-btn {
    display: inline-flex; align-items: center; gap: 7px;
    border: 1px solid rgba(224,176,92,0.7);
    background: linear-gradient(180deg, #271f13, #17120b);
    color: #f5d38e; font-family: var(--mono); font-size: 11.5px; font-weight: 700;
    padding: 7px 12px; border-radius: 7px; cursor: pointer;
    transition: transform 0.12s ease, box-shadow 0.15s ease;
  }
  .run-btn:hover:not(:disabled) { transform: translateY(-1px); box-shadow: 0 0 16px rgba(224,176,92,0.28); }
  .run-btn:disabled { opacity: 0.6; cursor: wait; }
  .grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px; }
  .tile {
    background: linear-gradient(180deg, #0f1219, #090b10);
    border: 1px solid rgba(224,176,92,0.18); border-radius: 9px; padding: 8px 10px;
  }
  .tile .lbl { font-size: 10px; color: var(--dim); text-transform: uppercase; letter-spacing: 0.05em; }
  .tile .val { font-size: 14px; font-weight: 700; margin-top: 3px; color: var(--brass-hi); }
  .tile .val.ok { color: #34d399; }
  .tile .val.cyan { color: var(--cyan); }
  .tile .val.err { color: var(--rose); }
  .tile .sub { font-size: 10px; color: #94a3b8; margin-top: 2px; }
  pre.log {
    margin: 0; padding: 9px 11px; border-radius: 9px;
    background: #04060a; border: 1px solid rgba(56,189,248,0.2);
    color: #cbd5e1; font-size: 10.5px; line-height: 1.45;
    max-height: 112px; overflow: auto; white-space: pre-wrap; word-break: break-word;
  }
  @media (max-width: 520px) { .grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
</style>
</head>
<body>
<div class="wrap">
  <div class="ctrl-row">
    <div class="size-group">
      <span style="color:var(--dim);font-size:10.5px;">MATRIX:</span>
      <button class="sz-btn" data-size="64">64×64</button>
      <button class="sz-btn active" data-size="128">128×128</button>
      <button class="sz-btn" data-size="256">256×256</button>
    </div>
    <button id="runVaultBtn" class="run-btn">
      <span class="x-sprite i-vault" style="--sz:18px;"></span>
      Run Real Vault + 1-Bit Tamper Test
    </button>
  </div>

  <div class="grid">
    <div class="tile">
      <div class="lbl">XENO-TFQ Size</div>
      <div id="mRatio" class="val cyan">—</div>
      <div id="mBytes" class="sub">raw → compressed</div>
    </div>
    <div class="tile">
      <div class="lbl">Tier-2 Exact</div>
      <div id="mMemcmp" class="val ok">—</div>
      <div id="mRmse" class="sub">Tier-1 4-bit RMSE</div>
    </div>
    <div class="tile">
      <div class="lbl">Freivalds Clean</div>
      <div id="mClean" class="val ok">—</div>
      <div id="mBound" class="sub">F_{2^61-1} · 4 rounds</div>
    </div>
    <div class="tile">
      <div class="lbl">1-Bit Matmul Flip</div>
      <div id="mTamper" class="val">—</div>
      <div id="mPos" class="sub">adversarial LSB xor</div>
    </div>
    <div class="tile">
      <div class="lbl">Merkle 1-Bit Flip</div>
      <div id="mMerkle" class="val">—</div>
      <div id="mRoot" class="sub">SHA-256 vault root</div>
    </div>
    <div class="tile">
      <div class="lbl">Total Latency</div>
      <div id="mTime" class="val">—</div>
      <div id="mStatus" class="sub">IDLE</div>
    </div>
  </div>

  <pre id="labLog" class="log">Select matrix size (64 / 128 / 256) and click "Run Real Vault + 1-Bit Tamper Test" to execute live xeno_py.tfq + xeno_py.proof_ledger.freivalds_certify_matmul.</pre>
</div>
<script>
(() => {
  let selectedSize = 128;
  const szBtns = Array.from(document.querySelectorAll(".sz-btn"));
  szBtns.forEach((b) => {
    b.addEventListener("click", () => {
      selectedSize = Number(b.getAttribute("data-size") || 128);
      szBtns.forEach((x) => x.classList.toggle("active", x === b));
    });
  });

  const runBtn = document.getElementById("runVaultBtn");
  const logEl = document.getElementById("labLog");

  async function runLab() {
    runBtn.disabled = true;
    document.getElementById("mStatus").textContent = "RUNNING...";
    logEl.textContent = `Running live BF16 XENO-TFQ (${selectedSize}x${selectedSize}) + Freivalds F_{2^61-1} 1-bit tamper test...`;
    try {
      const res = await fetch("/api/lab/tfq-freivalds", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ size: selectedSize }),
      });
      const d = await res.json();
      if (!res.ok || d.status !== "PASS") {
        document.getElementById("mStatus").textContent = d.status || "ERROR";
        logEl.textContent = JSON.stringify(d, null, 2);
        return;
      }
      const tfq = d.tfq || {};
      const fr = d.freivalds || {};
      const mk = d.merkle || {};

      document.getElementById("mRatio").textContent = `${tfq.ratio_pct}%`;
      document.getElementById("mBytes").textContent = `${(tfq.raw_bytes/1024).toFixed(1)} → ${(tfq.tfq_bytes/1024).toFixed(1)} KiB`;
      document.getElementById("mMemcmp").textContent = tfq.memcmp_zero ? "memcmp == 0" : "MISMATCH";
      document.getElementById("mRmse").textContent = `T1 RMSE ${tfq.tier1_rmse}`;
      document.getElementById("mClean").textContent = fr.clean_verified ? "PASS" : "FAIL";
      document.getElementById("mBound").textContent = `bound <= ${fr.false_accept_bound}`;
      document.getElementById("mTamper").textContent = fr.tamper_rejected ? "REJECTED" : "MISSED";
      document.getElementById("mTamper").className = `val ${fr.tamper_rejected ? "ok" : "err"}`;
      document.getElementById("mPos").textContent = `C[${(fr.tamper_bit_pos||[]).join(",")}] ^= 1`;
      document.getElementById("mMerkle").textContent = mk.tamper_rejected ? "REJECTED" : "MISSED";
      document.getElementById("mMerkle").className = `val ${mk.tamper_rejected ? "ok" : "err"}`;
      document.getElementById("mRoot").textContent = `${String(mk.root_clean || "").slice(0, 14)}…`;
      document.getElementById("mTime").textContent = `${d.elapsed_ms} ms`;
      document.getElementById("mStatus").textContent = `PASS (${d.size}×${d.size})`;

      logEl.textContent = [
        `[PASS] BF16 XENO-TFQ (${d.size}x${d.size}): ${tfq.ratio_pct}% of raw (${tfq.savings_pct}% saved) | Tier-1 RMSE=${tfq.tier1_rmse} | Tier-2 memcmp==0 (${tfq.elapsed_ms} ms)`,
        `[PASS] Freivalds ${fr.field} (4 rounds): clean=PASS | 1-bit flip at C[${(fr.tamper_bit_pos||[]).join(",")}] -> REJECTED (false_accept <= ${fr.false_accept_bound}, ${fr.elapsed_ms} ms)`,
        `[PASS] Merkle SHA-256: clean=${String(mk.root_clean||"").slice(0,24)}... != tampered=${String(mk.root_tampered||"").slice(0,24)}...`,
      ].join("\n");

      if (window.parent && window.parent !== window) {
        window.parent.postMessage(
          { type: "xeno-fanfare", style: "oriental", label: `TFQ + Freivalds ${d.size}x${d.size} PASS` },
          "*"
        );
      }
    } catch (err) {
      logEl.textContent = `Request failed: ${err}`;
    } finally {
      runBtn.disabled = false;
    }
  }

  runBtn.addEventListener("click", runLab);
})();
</script>
</body>
</html>
"""

PORTAL_PLATO_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Private RAG + Adjoint Plato's Key — XENO Dimension Portal</title>
<style>
  :root {
    --bg: #06070a;
    --panel: #0c0e13;
    --text: #f3efe6;
    --dim: #8b93a7;
    --brass: #e0b05c;
    --brass-hi: #f2c97d;
    --cyan: #38bdf8;
    --emerald: #10b981;
    --rose: #f43f5e;
    --border: rgba(224, 176, 92, 0.22);
    --mono: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; min-height: 100%;
    background-color: var(--bg);
    background-image:
      linear-gradient(rgba(224, 176, 92, 0.032) 1px, transparent 1px),
      linear-gradient(90deg, rgba(224, 176, 92, 0.032) 1px, transparent 1px);
    background-size: 36px 36px;
    color: var(--text); font-family: var(--mono); font-size: 12px;
  }
  .x-sprite {
    display: inline-block; width: var(--sz, 20px); height: var(--sz, 20px);
    background-image: url("/assets/xeno_icons_sheet.png");
    background-size: 400% 200%; background-repeat: no-repeat; vertical-align: middle;
  }
  .x-sprite.i-prism { background-position: 100% 100%; }
  .wrap { padding: 12px 14px 14px; display: flex; flex-direction: column; gap: 9px; }
  .row {
    display: flex; align-items: center; gap: 7px; flex-wrap: wrap;
    padding: 8px 10px; border-radius: 9px;
    background: linear-gradient(180deg, #10131a, #0a0c10);
    border: 1px solid var(--border);
  }
  .qinput {
    flex: 1 1 160px; background: #05070b; color: var(--text);
    border: 1px solid rgba(56,189,248,0.3); border-radius: 6px;
    padding: 6px 9px; font-family: var(--mono); font-size: 11.5px;
  }
  .qinput:focus { outline: none; border-color: var(--brass); }
  .sel {
    background: #141822; color: var(--text);
    border: 1px solid rgba(224,176,92,0.35); border-radius: 6px;
    padding: 5px 8px; font-family: var(--mono); font-size: 11px;
  }
  .seed-btn {
    border: 1px solid rgba(255,255,255,0.14); background: #141822; color: #cbd5e1;
    font-family: var(--mono); font-size: 11px; font-weight: 700;
    padding: 5px 9px; border-radius: 6px; cursor: pointer;
  }
  .seed-btn.active { border-color: var(--cyan); background: rgba(56,189,248,0.16); color: #bae6fd; }
  .run-btn {
    display: inline-flex; align-items: center; gap: 6px;
    border: 1px solid rgba(224,176,92,0.7);
    background: linear-gradient(180deg, #271f13, #17120b);
    color: #f5d38e; font-family: var(--mono); font-size: 11px; font-weight: 700;
    padding: 6px 11px; border-radius: 7px; cursor: pointer;
  }
  .run-btn:hover:not(:disabled) { transform: translateY(-1px); box-shadow: 0 0 14px rgba(224,176,92,0.26); }
  .run-btn:disabled { opacity: 0.6; cursor: wait; }
  .metrics { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 7px; }
  .card {
    background: linear-gradient(180deg, #0f1219, #090b10);
    border: 1px solid rgba(224,176,92,0.18); border-radius: 8px; padding: 7px 9px;
  }
  .card .lbl { font-size: 9.5px; color: var(--dim); text-transform: uppercase; }
  .card .val { font-size: 13px; font-weight: 700; margin-top: 2px; color: var(--brass-hi); }
  .card .val.ok { color: #34d399; }
  .card .val.cyan { color: var(--cyan); }
  .doc-box {
    background: #04060a; border: 1px solid rgba(56,189,248,0.22); border-radius: 9px;
    padding: 9px 11px; font-size: 11px; line-height: 1.45; color: #e2e8f0;
  }
  .doc-id { color: var(--brass-hi); font-weight: 700; }
  @media (max-width: 540px) { .metrics { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
</style>
</head>
<body>
<div class="wrap">
  <div class="row">
    <input id="qInput" class="qinput" type="text" placeholder="Query (e.g. key rotation, BF16 vault, failover)..." value="key rotation FWHT" />
    <select id="docSelect" class="sel" title="Target enterprise document">
      <option value="0">RUNBOOK-01 (Failover)</option>
      <option value="1" selected>SEC-POL-04 (Key Rotation)</option>
      <option value="2">API-SPEC-9 (Rate Limit)</option>
      <option value="3">INC-2026-7 (T4 PCIe)</option>
      <option value="4">ARCH-LLM-2 (BF16 Vault)</option>
      <option value="5">BILLING-12 (HMAC-SHA256)</option>
      <option value="6">K8S-OPS-03 (Pod Guard)</option>
      <option value="7">ML-EVAL-08 (Pruning Gate)</option>
    </select>
  </div>

  <div class="row" style="justify-content:space-between;">
    <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
      <span style="color:var(--dim);font-size:10.5px;">ORTHO_SEED:</span>
      <button class="seed-btn" data-seed="1001">1001</button>
      <button class="seed-btn active" data-seed="2026">2026</button>
      <button class="seed-btn" data-seed="9999">9999</button>
    </div>
    <button id="runPlatoBtn" class="run-btn">
      <span class="x-sprite i-prism" style="--sz:16px;"></span>
      Search + Rotate Key
    </button>
  </div>

  <div class="metrics">
    <div class="card">
      <div class="lbl">Private Cosine</div>
      <div id="pCos" class="val ok">—</div>
    </div>
    <div class="card">
      <div class="lbl">Isometry Err</div>
      <div id="pErr" class="val cyan">—</div>
    </div>
    <div class="card">
      <div class="lbl">Server Rewrites</div>
      <div id="pRewrites" class="val ok">0 B</div>
    </div>
    <div class="card">
      <div class="lbl">64D→128D Bridge</div>
      <div id="pBridge" class="val">—</div>
    </div>
  </div>

  <div id="pResult" class="doc-box">
    Pick a doc or enter a query, rotate <code>ortho_seed</code> (1001 → 2026 → 9999), and run live FWHT private search + 64D→128D Adjoint Plato KV Bridge with 0 server rewrites.
  </div>
</div>
<script>
(() => {
  let seed = 2026;
  const seedBtns = Array.from(document.querySelectorAll(".seed-btn"));
  seedBtns.forEach((b) => {
    b.addEventListener("click", () => {
      seed = Number(b.getAttribute("data-seed") || 2026);
      seedBtns.forEach((x) => x.classList.toggle("active", x === b));
    });
  });

  const qInput = document.getElementById("qInput");
  const docSel = document.getElementById("docSelect");
  const runBtn = document.getElementById("runPlatoBtn");
  const resBox = document.getElementById("pResult");

  docSel.addEventListener("change", () => {
    qInput.value = "";
  });

  async function runSearch() {
    runBtn.disabled = true;
    resBox.textContent = `Running live FWHT rotation (server=1001 → client=${seed}) + 64D→128D KV Bridge...`;
    try {
      const res = await fetch("/api/lab/plato-rag", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: qInput.value.trim(),
          doc_idx: Number(docSel.value),
          ortho_seed: seed,
        }),
      });
      const d = await res.json();
      if (!res.ok || d.status !== "PASS") {
        resBox.textContent = JSON.stringify(d, null, 2);
        return;
      }
      const r = d.retrieved || {};
      const cm = d.cross_model || {};
      document.getElementById("pCos").textContent = Number(r.cosine || 0).toFixed(4);
      document.getElementById("pErr").textContent = d.isometry_error_str || String(d.isometry_error);
      document.getElementById("pRewrites").textContent = `${d.server_rewrites} B`;
      document.getElementById("pBridge").textContent = cm.exact_hit ? `HIT (${Number(cm.cosine||0).toFixed(3)})` : "MISS";
      document.getElementById("pBridge").className = `val ${cm.exact_hit ? "ok" : ""}`;

      resBox.innerHTML =
        `<div><span class="doc-id">[${r.id}]</span> ${r.text}</div>` +
        `<div style="margin-top:6px;color:#8b93a7;font-size:10.5px;">` +
        `seed 1001 → ${d.ortho_seed} · corpus=${d.corpus_docs} docs · 0 server rewrites · ` +
        `64D→128D Adjoint Bridge: [${cm.id}] (${d.elapsed_ms} ms)` +
        `</div>`;

      if (r.exact_hit && window.parent && window.parent !== window) {
        window.parent.postMessage(
          { type: "xeno-fanfare", style: "oriental", label: `Plato RAG [${r.id}] seed=${d.ortho_seed}` },
          "*"
        );
      }
    } catch (err) {
      resBox.textContent = `Request failed: ${err}`;
    } finally {
      runBtn.disabled = false;
    }
  }

  runBtn.addEventListener("click", runSearch);
})();
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Live Documents Observatory — real-time filesystem & telemetry web dashboard."
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"TCP port to listen on (default: {DEFAULT_PORT}, use 0 for ephemeral port)",
    )
    parser.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help=f"Bind address (default: {DEFAULT_HOST})",
    )
    parser.add_argument(
        "--root",
        default=DEFAULT_ROOT,
        help=f"Root directory to watch (default: {DEFAULT_ROOT})",
    )
    parser.add_argument(
        "--git-repo",
        default=DEFAULT_GIT_REPO,
        help=f"Git repository for recent commits panel (default: {DEFAULT_GIT_REPO})",
    )
    parser.add_argument(
        "--gh-repo",
        default=DEFAULT_GH_REPO,
        help=f"GitHub owner/repo for Actions CI panel (default: {DEFAULT_GH_REPO})",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=DEFAULT_POLL_INTERVAL,
        help=f"Filesystem poll interval in seconds (default: {DEFAULT_POLL_INTERVAL})",
    )
    parser.add_argument(
        "--telemetry-interval",
        type=float,
        default=DEFAULT_TELEMETRY_INTERVAL,
        help=f"Telemetry refresh interval in seconds (default: {DEFAULT_TELEMETRY_INTERVAL})",
    )
    parser.add_argument(
        "--open",
        dest="open_browser",
        action="store_true",
        help="Automatically open the dashboard in your default web browser",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    state = DashboardState(
        root_dir=args.root,
        git_repo=args.git_repo,
        gh_repo=args.gh_repo,
        poll_interval=args.interval,
        telemetry_interval=args.telemetry_interval,
    )
    state.start()

    server = DashboardHTTPServer((args.host, args.port), state)
    actual_port = server.server_address[1]
    url = f"http://{args.host}:{actual_port}/"

    print(f"[live_documents_dashboard] Serving on {url}", flush=True)
    print(f"[live_documents_dashboard] Watching: {state.root_dir}", flush=True)
    print(
        f"[live_documents_dashboard] Telemetry: git={state.git_repo} | ci={state.gh_repo}",
        flush=True,
    )

    if args.open_browser:
        threading.Timer(0.35, lambda: webbrowser.open(url)).start()

    def _shutdown_handler(signum: int, _frame: Any) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _shutdown_handler)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _shutdown_handler)

    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        state.stop()
        print("[live_documents_dashboard] Shut down cleanly.", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
