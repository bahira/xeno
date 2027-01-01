"""Zero-PyTorch CPU runtime utilities mirroring core/xeno_cpu_runtime.h.

SPDX-License-Identifier: MIT

Pure Python + NumPy (no PyTorch dependency):
  - Container/affinity/cgroup-aware CPU topology detection & bounded auto-tuner.
  - Inward-page-aligned byte range calculator for safe MADV_DONTNEED eviction.
  - Zero-RAM active-vocab shortlist (DRAFTER-ONLY; exact target head remains
    ``xeno_py.VocabHorizon``).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import time
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "CpuTopology",
    "ThreadProbeSample",
    "AutoTuneResult",
    "ActiveVocabShortlist",
    "parse_cgroup_v2_max",
    "parse_cgroup_v1_quota",
    "parse_proc_cgroup_v2_path",
    "parse_proc_cgroup_v1_cpu_path",
    "parse_cpulist",
    "parse_cpuinfo_physical",
    "parse_memavailable_bytes",
    "detect_cpu_topology",
    "select_best_thread_sample",
    "autotune_cpu",
    "inward_page_range",
    "is_ascii_shortlist_token",
]

_MAX_WORKERS = 256


@dataclass(frozen=True)
class CpuTopology:
    logical_cores: int
    physical_cores: int
    affinity_cores: int
    cgroup_quota_cores: int
    effective_cores: int
    page_size: int
    mem_available_bytes: int
    limit_source: str


@dataclass(frozen=True)
class ThreadProbeSample:
    threads: int
    bw_gbps: float
    barrier_us: float
    score_ms: float


@dataclass(frozen=True)
class AutoTuneResult:
    topology: CpuTopology
    samples: Tuple[ThreadProbeSample, ...]
    peak_bw_threads: int
    peak_bw_gbps: float
    selected_threads: int
    recommended_draft_k: int
    elapsed_ms: float


def _parse_strict_int(token: str) -> Optional[int]:
    s = token.strip()
    if not s:
        return None
    if s[0] in ("+", "-"):
        if len(s) == 1 or not s[1:].isdigit():
            return None
    elif not s.isdigit():
        return None
    return int(s, 10)


def parse_cgroup_v2_max(content: str) -> int:
    """Parse cgroup v2 ``cpu.max`` ('<quota> <period>' or 'max <period>'). Returns 0 if unlimited/invalid."""
    parts = content.strip().split()
    if len(parts) < 2 or parts[0] == "max":
        return 0
    quota = _parse_strict_int(parts[0])
    period = _parse_strict_int(parts[1])
    if quota is None or period is None or quota <= 0 or period <= 0:
        return 0
    cores = quota / period
    if cores < 1.0:
        return 1
    return min(_MAX_WORKERS, int(math.floor(cores + 1e-9)))


def parse_cgroup_v1_quota(quota_str: str, period_str: str) -> int:
    """Parse cgroup v1 ``cpu.cfs_quota_us`` and ``cpu.cfs_period_us``. Returns 0 if unlimited/invalid."""
    quota = _parse_strict_int(quota_str)
    period = _parse_strict_int(period_str)
    if quota is None or period is None or quota <= 0 or period <= 0:
        return 0
    cores = quota / period
    if cores < 1.0:
        return 1
    return min(_MAX_WORKERS, int(math.floor(cores + 1e-9)))


def _norm_cg_path(raw: str) -> str:
    p = raw.strip()
    if not p:
        return ""
    return p if p.startswith("/") else "/" + p


def parse_proc_cgroup_v2_path(content: str) -> str:
    """Extract cgroup v2 relative path (line starting with '0::')."""
    for line in content.splitlines():
        s = line.strip()
        if s.startswith("0::"):
            return _norm_cg_path(s[3:])
    return ""


def parse_proc_cgroup_v1_cpu_path(content: str) -> str:
    """Extract cgroup v1 ``cpu`` controller path from ``/proc/self/cgroup``."""
    for line in content.splitlines():
        parts = line.strip().split(":", 2)
        if len(parts) != 3:
            continue
        ctrls = [c.strip() for c in parts[1].split(",") if c.strip()]
        if "cpu" in ctrls:
            return _norm_cg_path(parts[2])
    return ""


def parse_cpulist(cpulist: str) -> int:
    """Parse Linux ``Cpus_allowed_list`` (e.g. '0-3,8,10-11' -> 7). Returns 0 on invalid syntax."""
    s = cpulist.strip()
    if not s:
        return 0
    total = 0
    for chunk in s.split(","):
        tok = chunk.strip()
        if not tok:
            return 0
        if "-" in tok:
            bounds = tok.split("-")
            if len(bounds) != 2:
                return 0
            lo = _parse_strict_int(bounds[0])
            hi = _parse_strict_int(bounds[1])
            if lo is None or hi is None or lo < 0 or hi < lo or hi > 65535:
                return 0
            total += hi - lo + 1
        else:
            val = _parse_strict_int(tok)
            if val is None or val < 0 or val > 65535:
                return 0
            total += 1
    return total


def parse_cpuinfo_physical(content: str, logical_hint: int = 0) -> int:
    """Count unique (physical id, core id) pairs from ``/proc/cpuinfo``."""
    pairs = set()
    cur_phys: Optional[int] = None
    cur_core: Optional[int] = None
    in_block = False

    def flush() -> None:
        nonlocal cur_phys, cur_core, in_block
        if in_block and cur_phys is not None and cur_core is not None:
            pairs.add((cur_phys, cur_core))
        cur_phys = None
        cur_core = None
        in_block = False

    for raw in content.splitlines():
        line = raw.strip()
        if not line:
            flush()
            continue
        if ":" not in line:
            continue
        key, val = (p.strip() for p in line.split(":", 1))
        if key == "processor":
            in_block = True
        elif key == "physical id":
            cur_phys = _parse_strict_int(val)
            in_block = True
        elif key == "core id":
            cur_core = _parse_strict_int(val)
            in_block = True
    flush()
    n = len(pairs)
    if n <= 0 or (logical_hint > 0 and n > logical_hint):
        return 0
    return n


def parse_memavailable_bytes(meminfo_content: str) -> int:
    """Parse ``MemAvailable: <N> kB`` from ``/proc/meminfo`` into bytes."""
    for line in meminfo_content.splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split(":", 1)[1].strip().split()
            if parts:
                kb = _parse_strict_int(parts[0])
                if kb is not None and kb >= 0:
                    return kb * 1024
            return 0
    return 0


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""


def detect_cpu_topology(
    *,
    logical_override: Optional[int] = None,
    proc_status_path: str | Path = "/proc/self/status",
    proc_cgroup_path: str | Path = "/proc/self/cgroup",
    proc_cpuinfo_path: str | Path = "/proc/cpuinfo",
    proc_meminfo_path: str | Path = "/proc/meminfo",
    cgroup_root: str | Path = "/sys/fs/cgroup",
) -> CpuTopology:
    """Detect effective CPU core budget respecting affinity, physical cores, and cgroup v2/v1 quotas."""
    if logical_override is not None:
        logical = max(1, min(_MAX_WORKERS, int(logical_override)))
    else:
        logical = max(1, min(_MAX_WORKERS, os.cpu_count() or 1))

    page_size = 4096
    if hasattr(os, "sysconf"):
        try:
            ps = int(os.sysconf("SC_PAGESIZE"))
            if ps > 0:
                page_size = ps
        except (ValueError, OSError):
            pass

    affinity = 0
    status_txt = _read_text(Path(proc_status_path))
    for line in status_txt.splitlines():
        if line.startswith("Cpus_allowed_list:"):
            affinity = parse_cpulist(line.split(":", 1)[1])
            break

    cg_root = Path(cgroup_root)
    cg_quota = 0
    cg_txt = _read_text(Path(proc_cgroup_path))
    if cg_txt:
        v2_rel = parse_proc_cgroup_v2_path(cg_txt)
        if v2_rel:
            p = cg_root / v2_rel.lstrip("/") / "cpu.max"
            q = parse_cgroup_v2_max(_read_text(p)) if p.is_file() else 0
            if q == 0:
                q = parse_cgroup_v2_max(_read_text(cg_root / "cpu.max"))
            if q > 0 and (cg_quota == 0 or q < cg_quota):
                cg_quota = q
        v1_rel = parse_proc_cgroup_v1_cpu_path(cg_txt)
        if v1_rel:
            base = cg_root / "cpu" / v1_rel.lstrip("/")
            q = parse_cgroup_v1_quota(
                _read_text(base / "cpu.cfs_quota_us"),
                _read_text(base / "cpu.cfs_period_us"),
            )
            if q > 0 and (cg_quota == 0 or q < cg_quota):
                cg_quota = q

    physical = parse_cpuinfo_physical(_read_text(Path(proc_cpuinfo_path)), logical_hint=logical)
    mem_avail = parse_memavailable_bytes(_read_text(Path(proc_meminfo_path)))

    eff = logical
    src = "logical"
    if 0 < physical < eff:
        eff, src = physical, "physical"
    if 0 < affinity < eff:
        eff, src = affinity, "affinity"
    if 0 < cg_quota < eff:
        eff, src = cg_quota, "cgroup"
    return CpuTopology(
        logical_cores=logical,
        physical_cores=physical,
        affinity_cores=affinity,
        cgroup_quota_cores=cg_quota,
        effective_cores=max(1, min(_MAX_WORKERS, eff)),
        page_size=page_size,
        mem_available_bytes=mem_avail,
        limit_source=src,
    )


def select_best_thread_sample(
    samples: Sequence[ThreadProbeSample],
    model_footprint_gb: float = 4.0,
    barriers_per_step: float = 120.0,
) -> Tuple[int, int]:
    """Return ``(best_idx, recommended_draft_k)`` minimizing modeled decode step latency."""
    if not samples:
        raise ValueError("samples must be non-empty")
    fp = model_footprint_gb if model_footprint_gb > 0.0 else 4.0
    bps = max(0.0, barriers_per_step)
    best_idx = 0
    best_score = math.inf
    best_bw = 0.0
    for idx, sp in enumerate(samples):
        bw = sp.bw_gbps if sp.bw_gbps > 1e-6 else 1e-6
        bar = max(0.0, sp.barrier_us)
        score = (fp / bw) * 1000.0 + bps * (bar / 1000.0)
        if score < best_score:
            best_score = score
            best_idx = idx
            best_bw = bw

    if best_bw >= 200.0:
        draft_k = 3
    elif best_bw >= 100.0:
        draft_k = 4
    elif best_bw >= 50.0:
        draft_k = 5
    elif best_bw >= 25.0:
        draft_k = 6
    else:
        draft_k = 7
    if samples[best_idx].barrier_us > 40.0 and draft_k < 8:
        draft_k += 1
    return best_idx, draft_k


def autotune_cpu(
    *,
    probe_bytes: int = 8 * 1024 * 1024,
    max_total_ms: float = 150.0,
    model_footprint_gb: float = 4.0,
    barriers_per_step: float = 120.0,
    topology: Optional[CpuTopology] = None,
) -> AutoTuneResult:
    """Bounded NumPy streaming-read probe (pure Python mirror of ``xeno_cpu_autotune``)."""
    t0 = time.monotonic()
    topo = topology if topology is not None else detect_cpu_topology()
    n_u64 = max(512, int(probe_bytes) // 8)
    arr = np.arange(n_u64, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)

    p0 = time.monotonic()
    _ = int(arr.sum(dtype=np.uint64))
    dt_s = max(1e-9, time.monotonic() - p0)
    bw = (n_u64 * 8 / 1e9) / dt_s
    score = (model_footprint_gb / max(bw, 1e-6)) * 1000.0
    sample = ThreadProbeSample(threads=1, bw_gbps=bw, barrier_us=0.0, score_ms=score)
    samples = (sample,)
    best_idx, draft_k = select_best_thread_sample(samples, model_footprint_gb, barriers_per_step)
    _ = max_total_ms
    return AutoTuneResult(
        topology=topo,
        samples=samples,
        peak_bw_threads=samples[best_idx].threads,
        peak_bw_gbps=samples[best_idx].bw_gbps,
        selected_threads=samples[best_idx].threads,
        recommended_draft_k=draft_k,
        elapsed_ms=(time.monotonic() - t0) * 1000.0,
    )


def inward_page_range(addr: int, length: int, page_size: int = 4096) -> Tuple[int, int]:
    """Compute maximal page-aligned ``(start, aligned_len)`` strictly inside ``[addr, addr + length)``."""
    if page_size <= 0 or (page_size & (page_size - 1)) != 0:
        raise ValueError(f"page_size must be a positive power of 2, got {page_size}")
    if addr < 0 or length < 0:
        raise ValueError("addr and length must be non-negative")
    if length == 0:
        return 0, 0
    mask = page_size - 1
    aligned_start = (addr + mask) & ~mask
    aligned_end = (addr + length) & ~mask
    if aligned_end <= aligned_start:
        return 0, 0
    return aligned_start, aligned_end - aligned_start


def is_ascii_shortlist_token(token: bytes | str) -> bool:
    """True iff token encodes to 1-2 printable ASCII / whitespace bytes."""
    raw = token.encode("utf-8") if isinstance(token, str) else bytes(token)
    if not raw or len(raw) > 2:
        return False
    return all((0x20 <= b <= 0x7E) or b in (0x0A, 0x0D, 0x09) for b in raw)


class ActiveVocabShortlist:
    """Zero-RAM coalesced active vocabulary shortlist (DRAFTER-ONLY).

    NOTE: Exact target-model argmax / top-k MUST use ``xeno_py.VocabHorizon``.
    """

    def __init__(self, vocab_size: int, base_ids: np.ndarray, ascii_extra_count: int = 0, special_extra_count: int = 0):
        self.vocab_size = int(vocab_size)
        self.base_ids = np.asarray(base_ids, dtype=np.int32)
        self.active_ids = self.base_ids.copy()
        self.ascii_extra_count = int(ascii_extra_count)
        self.special_extra_count = int(special_extra_count)

    @classmethod
    def build(
        cls,
        vocab_size: int,
        *,
        base_n: int = 16384,
        token_bytes: Optional[Mapping[int, bytes | str] | Sequence[bytes | str]] = None,
        special_ids: Optional[Iterable[int]] = None,
    ) -> "ActiveVocabShortlist":
        """Build strictly ascending deduplicated base shortlist with zero extra weight RAM."""
        if vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {vocab_size}")
        prefix_end = max(0, min(int(base_n), int(vocab_size)))
        seen = np.zeros(vocab_size, dtype=bool)
        if prefix_end > 0:
            seen[:prefix_end] = True

        spec_extra = 0
        if special_ids is not None:
            for sid in special_ids:
                i = int(sid)
                if 0 <= i < vocab_size and not seen[i]:
                    seen[i] = True
                    spec_extra += 1

        ascii_extra = 0
        if token_bytes is not None:
            if isinstance(token_bytes, Mapping):
                items = token_bytes.items()
            else:
                items = enumerate(token_bytes)
            for idx, tok in items:
                i = int(idx)
                if prefix_end <= i < vocab_size and not seen[i] and is_ascii_shortlist_token(tok):
                    seen[i] = True
                    ascii_extra += 1

        base_ids = np.flatnonzero(seen).astype(np.int32)
        return cls(
            vocab_size=vocab_size,
            base_ids=base_ids,
            ascii_extra_count=ascii_extra,
            special_extra_count=spec_extra,
        )

    def merge_prompt(self, prompt_ids: Sequence[int] | np.ndarray) -> np.ndarray:
        """Replace active prompt extras cleanly with in-range IDs from ``prompt_ids``."""
        arr = np.asarray(prompt_ids, dtype=np.int64).ravel()
        valid = arr[(arr >= 0) & (arr < self.vocab_size)].astype(np.int32)
        if valid.size == 0:
            self.active_ids = self.base_ids.copy()
        else:
            self.active_ids = np.union1d(self.base_ids, np.unique(valid)).astype(np.int32)
        return self.active_ids

    def project_drafter_logits(self, weight: np.ndarray, hidden: np.ndarray) -> np.ndarray:
        """Compute ``W[active_ids] @ x`` (drafter-only approximation)."""
        w = np.asarray(weight, dtype=np.float32)
        x = np.asarray(hidden, dtype=np.float32)
        return w[self.active_ids] @ x

    def argmax_drafter(self, weight: np.ndarray, hidden: np.ndarray) -> Tuple[int, float]:
        """Return ``(token_id, logit)`` over ``active_ids`` (drafter-only approximation)."""
        logits = self.project_drafter_logits(weight, hidden)
        if logits.size == 0:
            raise ValueError("active shortlist is empty")
        idx = int(np.argmax(logits))
        return int(self.active_ids[idx]), float(logits[idx])
