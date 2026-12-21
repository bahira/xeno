#!/usr/bin/env python3
"""
Native XL + XVM Core Engine for the Live Documents Observatory Dashboard.

Loads the compiled native C99 mirror of ``tools/kernels/dashboard_xl.xl``
(``dashboard_xl.dll`` / ``libdashboard_xl.so`` / ``libdashboard_xl.dylib``)
via ``ctypes``, optionally auto-building it if ``gcc`` or ``cc`` is on PATH,
and provides a 100% IEEE-754 bit-exact Python parity fallback.

Also provides ``XVMEventArena``, a strict 2 MiB (configurable) fixed-RAM
sliding-window event store backed by ``zlib``-compressed slabs, ``SHA-256``
bit-exact verification on every restore, and ``xl_xvm_pick_victim`` eviction.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import platform
import shutil
import subprocess
import tempfile
import threading
import zlib
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

XL_SCOPE_LEN = 128
XL_HEATMAP_KB_WEIGHT = 0.125
DEFAULT_XVM_BUDGET_BYTES = 2 * 1024 * 1024  # 2 MiB

_KERNELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
_RUNTIME_C_PATH = os.path.join(_KERNELS_DIR, "dashboard_xl_runtime.c")
_XL_SOURCE_PATH = os.path.join(_KERNELS_DIR, "dashboard_xl.xl")

_LIB_LOCK = threading.Lock()
_NATIVE_LIB: Optional[ctypes.CDLL] = None
_NATIVE_LOAD_ATTEMPTED = False
_NATIVE_LIB_PATH: Optional[str] = None


def _f32(x: float) -> float:
    """Round a Python float to exact IEEE-754 binary32 (C99 ``float``)."""
    return ctypes.c_float(x).value


def _shared_lib_filename() -> str:
    sys_name = platform.system()
    if sys_name == "Windows":
        return "dashboard_xl.dll"
    if sys_name == "Darwin":
        return "libdashboard_xl.dylib"
    return "libdashboard_xl.so"


def _shared_lib_path() -> str:
    return os.path.join(_KERNELS_DIR, _shared_lib_filename())


def _try_autobuild_native(lib_path: str) -> bool:
    """Attempt to compile dashboard_xl_runtime.c if gcc/cc is available on PATH."""
    if not os.path.isfile(_RUNTIME_C_PATH):
        return False
    compiler = shutil.which("gcc") or shutil.which("cc")
    if not compiler:
        return False

    os.makedirs(_KERNELS_DIR, exist_ok=True)
    suffix = os.path.splitext(lib_path)[1]
    fd, tmp_path = tempfile.mkstemp(prefix=".dashboard_xl_", suffix=suffix, dir=_KERNELS_DIR)
    os.close(fd)
    try:
        cmd = [compiler, "-O3", "-Wall", "-Wextra", "-Werror", "-shared"]
        if platform.system() != "Windows":
            cmd.append("-fPIC")
        cmd.extend([_RUNTIME_C_PATH, "-o", tmp_path])
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=30,
            check=False,
        )
        if proc.returncode != 0 or not os.path.isfile(tmp_path):
            return False
        os.replace(tmp_path, lib_path)
        return True
    except Exception:
        return False
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _configure_ctypes_signatures(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.xl_scope_dsp.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.xl_scope_dsp.restype = ctypes.c_float

    lib.xl_heatmap_rank.argtypes = [
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.xl_heatmap_rank.restype = ctypes.c_uint32

    lib.xl_layout_cull.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.xl_layout_cull.restype = ctypes.c_uint32

    lib.xl_xvm_pick_victim.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.xl_xvm_pick_victim.restype = ctypes.c_int32
    return lib


def _load_native_lib(auto_build: bool = True) -> Optional[ctypes.CDLL]:
    global _NATIVE_LIB, _NATIVE_LOAD_ATTEMPTED, _NATIVE_LIB_PATH
    if _NATIVE_LOAD_ATTEMPTED:
        return _NATIVE_LIB
    with _LIB_LOCK:
        if _NATIVE_LOAD_ATTEMPTED:
            return _NATIVE_LIB
        _NATIVE_LOAD_ATTEMPTED = True
        lib_path = _shared_lib_path()
        if not os.path.isfile(lib_path) and auto_build:
            _try_autobuild_native(lib_path)
        if os.path.isfile(lib_path):
            try:
                lib = ctypes.CDLL(lib_path)
                _configure_ctypes_signatures(lib)
                _NATIVE_LIB = lib
                _NATIVE_LIB_PATH = lib_path
            except OSError:
                _NATIVE_LIB = None
                _NATIVE_LIB_PATH = None
        return _NATIVE_LIB


def xl_backend_name() -> str:
    """Return active XL kernel backend identifier."""
    lib = _load_native_lib()
    return "xl-native-c99" if lib is not None else "xl-python-parity"


# ---------------------------------------------------------------------------
# Bit-exact Python parity implementations (IEEE-754 binary32)
# ---------------------------------------------------------------------------


def _py_xl_scope_dsp(samples: Sequence[float], alpha: float) -> Tuple[List[float], List[float], float]:
    n = len(samples)
    if n == 0:
        return [], [], _f32(0.0)

    a = _f32(alpha)
    one_minus = _f32(_f32(1.0) - a)
    s0 = _f32(samples[0])
    prev_ema = s0
    prev_s = s0
    peak_vel = _f32(0.0)

    ema_out: List[float] = [prev_ema]
    vel_out: List[float] = [_f32(0.0)]

    for i in range(1, n):
        s = _f32(samples[i])
        term_a = _f32(a * s)
        term_b = _f32(one_minus * prev_ema)
        ema = _f32(term_a + term_b)
        dv = _f32(s - prev_s)
        abs_dv = _f32(-dv) if dv < 0.0 else dv
        ema_out.append(ema)
        vel_out.append(dv)
        if abs_dv > peak_vel:
            peak_vel = abs_dv
        prev_ema = ema
        prev_s = s

    return ema_out, vel_out, peak_vel


def _py_xl_heatmap_rank(
    counts: Sequence[int],
    bytes_kb: Sequence[float],
    anomaly_sigma: float,
) -> Tuple[List[float], List[float], List[bool], int]:
    n = len(counts)
    if n == 0:
        return [], [], [], 0

    kb_w = _f32(XL_HEATMAP_KB_WEIGHT)
    scores: List[float] = []
    max_score = _f32(0.0)
    sum_score = _f32(0.0)

    for i in range(n):
        c_u32 = int(counts[i]) & 0xFFFFFFFF
        kb_term = _f32(_f32(bytes_kb[i]) * kb_w)
        s = _f32(_f32(float(c_u32)) + kb_term)
        scores.append(s)
        if s > max_score:
            max_score = s
        sum_score = _f32(sum_score + s)

    fn = _f32(float(n))
    mean = _f32(sum_score / fn)
    weights: List[float] = []
    var_sum = _f32(0.0)

    for i in range(n):
        s = scores[i]
        weights.append(_f32(s / max_score) if max_score > 0.0 else _f32(0.0))
        diff = _f32(s - mean)
        sq = _f32(diff * diff)
        var_sum = _f32(var_sum + sq)

    variance = _f32(var_sum / fn)
    sig = _f32(anomaly_sigma)
    sigma_sq = _f32(sig * sig)
    thresh_sq = _f32(sigma_sq * variance)

    anomalies: List[bool] = []
    anomaly_count = 0
    for i in range(n):
        diff = _f32(scores[i] - mean)
        diff_sq = _f32(diff * diff)
        is_anom = variance > 0.0 and diff > 0.0 and diff_sq > thresh_sq
        anomalies.append(is_anom)
        if is_anom:
            anomaly_count += 1

    return scores, weights, anomalies, anomaly_count


def _py_xl_layout_cull(
    item_starts: Sequence[float],
    item_ends: Sequence[float],
    view_start: float,
    view_end: float,
) -> Tuple[List[bool], List[int], int]:
    n = len(item_starts)
    if n == 0:
        return [], [], 0

    vlo = _f32(view_start)
    vhi = _f32(view_end)
    if vhi < vlo:
        vlo, vhi = vhi, vlo

    visible_mask: List[bool] = []
    visible_indices: List[int] = []
    for i in range(n):
        lo = _f32(item_starts[i])
        hi = _f32(item_ends[i])
        if hi < lo:
            lo, hi = hi, lo
        if hi >= vlo and lo <= vhi:
            visible_mask.append(True)
            visible_indices.append(i)
        else:
            visible_mask.append(False)
    return visible_mask, visible_indices, len(visible_indices)


def _py_xl_xvm_pick_victim(
    ages: Sequence[float],
    raw_kb: Sequence[float],
    hits: Sequence[int],
    pinned: Optional[Sequence[bool]] = None,
) -> Tuple[int, List[float]]:
    n = len(ages)
    if n == 0:
        return -1, []

    best_idx = -1
    best_score = _f32(-1.0)
    scores: List[float] = []

    for i in range(n):
        h_plus_1 = (int(hits[i]) + 1) & 0xFFFFFFFF
        denom = _f32(float(h_plus_1))
        numer = _f32(_f32(ages[i]) * _f32(raw_kb[i]))
        score = _f32(numer / denom)
        scores.append(score)
        is_pinned = bool(pinned[i]) if pinned is not None else False
        if not is_pinned:
            if best_idx < 0 or score > best_score:
                best_score = score
                best_idx = i

    return best_idx, scores


# ---------------------------------------------------------------------------
# Public XL kernel APIs (native C99 ctypes with bit-exact Python fallback)
# ---------------------------------------------------------------------------


def xl_scope_dsp(
    samples: Sequence[float],
    alpha: float = 0.25,
    *,
    force_python: bool = False,
) -> Dict[str, Any]:
    """Compute rolling EMA and velocity + peak |velocity| over oscilloscope samples."""
    n = len(samples)
    lib = None if force_python else _load_native_lib()
    if lib is not None and n > 0:
        arr_in = (ctypes.c_float * n)(*(float(x) for x in samples))
        ema_out = (ctypes.c_float * n)()
        vel_out = (ctypes.c_float * n)()
        peak_vel = float(lib.xl_scope_dsp(arr_in, n, ctypes.c_float(alpha), ema_out, vel_out))
        return {
            "ema": [float(ema_out[i]) for i in range(n)],
            "velocity": [float(vel_out[i]) for i in range(n)],
            "peak_velocity": peak_vel,
            "backend": "xl-native-c99",
        }

    ema_list, vel_list, peak_vel = _py_xl_scope_dsp(samples, alpha)
    return {
        "ema": ema_list,
        "velocity": vel_list,
        "peak_velocity": peak_vel,
        "backend": "xl-python-parity",
    }


def xl_heatmap_rank(
    counts: Sequence[int],
    bytes_kb: Sequence[float],
    anomaly_sigma: float = 1.5,
    *,
    force_python: bool = False,
) -> Dict[str, Any]:
    """Score & normalize top-level folder activity into [0, 1] weights + anomaly flags."""
    if len(counts) != len(bytes_kb):
        raise ValueError("counts and bytes_kb must have the same length")
    n = len(counts)
    lib = None if force_python else _load_native_lib()
    if lib is not None and n > 0:
        c_arr = (ctypes.c_uint32 * n)(*(int(x) & 0xFFFFFFFF for x in counts))
        kb_arr = (ctypes.c_float * n)(*(float(x) for x in bytes_kb))
        scores_out = (ctypes.c_float * n)()
        weights_out = (ctypes.c_float * n)()
        flags_out = (ctypes.c_uint8 * n)()
        anom_count = int(
            lib.xl_heatmap_rank(
                c_arr,
                kb_arr,
                n,
                ctypes.c_float(anomaly_sigma),
                scores_out,
                weights_out,
                flags_out,
            )
        )
        return {
            "scores": [float(scores_out[i]) for i in range(n)],
            "weights": [float(weights_out[i]) for i in range(n)],
            "anomalies": [bool(flags_out[i]) for i in range(n)],
            "anomaly_count": anom_count,
            "backend": "xl-native-c99",
        }

    scores, weights, anomalies, anom_count = _py_xl_heatmap_rank(counts, bytes_kb, anomaly_sigma)
    return {
        "scores": scores,
        "weights": weights,
        "anomalies": anomalies,
        "anomaly_count": anom_count,
        "backend": "xl-python-parity",
    }


def xl_layout_cull(
    item_starts: Sequence[float],
    item_ends: Sequence[float],
    view_start: float,
    view_end: float,
    *,
    force_python: bool = False,
) -> Dict[str, Any]:
    """Exact 1D AABB viewport culling with strictly 0 false negatives."""
    if len(item_starts) != len(item_ends):
        raise ValueError("item_starts and item_ends must have the same length")
    n = len(item_starts)
    lib = None if force_python else _load_native_lib()
    if lib is not None and n > 0:
        starts_arr = (ctypes.c_float * n)(*(float(x) for x in item_starts))
        ends_arr = (ctypes.c_float * n)(*(float(x) for x in item_ends))
        vis_out = (ctypes.c_uint8 * n)()
        idx_out = (ctypes.c_uint32 * n)()
        vis_count = int(
            lib.xl_layout_cull(
                starts_arr,
                ends_arr,
                n,
                ctypes.c_float(view_start),
                ctypes.c_float(view_end),
                vis_out,
                idx_out,
            )
        )
        return {
            "visible_mask": [bool(vis_out[i]) for i in range(n)],
            "visible_indices": [int(idx_out[i]) for i in range(vis_count)],
            "visible_count": vis_count,
            "backend": "xl-native-c99",
        }

    vis_mask, vis_indices, vis_count = _py_xl_layout_cull(
        item_starts, item_ends, view_start, view_end
    )
    return {
        "visible_mask": vis_mask,
        "visible_indices": vis_indices,
        "visible_count": vis_count,
        "backend": "xl-python-parity",
    }


def xl_xvm_pick_victim(
    ages: Sequence[float],
    raw_kb: Sequence[float],
    hits: Sequence[int],
    pinned: Optional[Sequence[bool]] = None,
    *,
    force_python: bool = False,
) -> Tuple[int, List[float]]:
    """Score resident XVM pages via ``(age * raw_kb) / (hits + 1)`` and pick victim index."""
    n = len(ages)
    if len(raw_kb) != n or len(hits) != n:
        raise ValueError("ages, raw_kb, and hits must have the same length")
    if pinned is not None and len(pinned) != n:
        raise ValueError("pinned must have the same length as ages")
    if n == 0:
        return -1, []

    lib = None if force_python else _load_native_lib()
    if lib is not None:
        ages_arr = (ctypes.c_float * n)(*(float(x) for x in ages))
        kb_arr = (ctypes.c_float * n)(*(float(x) for x in raw_kb))
        hits_arr = (ctypes.c_uint32 * n)(*(int(x) & 0xFFFFFFFF for x in hits))
        pin_arr = (ctypes.c_uint8 * n)(
            *((1 if pinned[i] else 0) for i in range(n)) if pinned is not None else (0,) * n
        )
        scores_out = (ctypes.c_float * n)()
        victim = int(lib.xl_xvm_pick_victim(ages_arr, kb_arr, hits_arr, pin_arr, n, scores_out))
        return victim, [float(scores_out[i]) for i in range(n)]

    return _py_xl_xvm_pick_victim(ages, raw_kb, hits, pinned)


# ---------------------------------------------------------------------------
# XVMEventArena — Strict Fixed-RAM Sliding Window over zlib Slabs + SHA-256
# ---------------------------------------------------------------------------


@dataclass
class _XVMSlab:
    slab_id: int
    raw_size: int
    compressed_bytes: bytes
    compressed_size: int
    sha256: str
    event_count: int
    created_tick: int
    last_access_tick: int
    hits: int = 0
    pinned: bool = False
    raw_bytes: Optional[bytes] = None

    @property
    def is_resident(self) -> bool:
        return self.raw_bytes is not None


class XVMEventArena:
    """
    Strict fixed-RAM sliding window (default ``2 MiB``) over ``zlib``-compressed
    event slabs with ``SHA-256`` bit-exact verification on every restore and
    ``xl_xvm_pick_victim`` page eviction.

    Invariant: ``self.resident_bytes <= self.budget_bytes`` holds at all times.
    """

    def __init__(
        self,
        budget_bytes: int = DEFAULT_XVM_BUDGET_BYTES,
        *,
        slab_max_events: int = 64,
        slab_max_bytes: Optional[int] = None,
        compression_level: int = 6,
        max_backing_bytes: Optional[int] = None,
    ) -> None:
        if budget_bytes <= 0:
            raise ValueError("budget_bytes must be > 0")
        if slab_max_events <= 0:
            raise ValueError("slab_max_events must be > 0")
        if max_backing_bytes is not None and max_backing_bytes <= 0:
            raise ValueError("max_backing_bytes must be > 0")

        self.budget_bytes = int(budget_bytes)
        self.slab_max_events = int(slab_max_events)
        default_slab_cap = max(256, min(64 * 1024, self.budget_bytes // 4 or self.budget_bytes))
        self.slab_max_bytes = (
            min(int(slab_max_bytes), self.budget_bytes)
            if slab_max_bytes is not None
            else default_slab_cap
        )
        self.compression_level = int(compression_level)
        self.max_backing_bytes = int(max_backing_bytes) if max_backing_bytes is not None else None

        self._lock = threading.RLock()
        self._slabs: Dict[int, _XVMSlab] = {}
        self._slab_order: List[int] = []
        self._next_slab_id = 0
        self._tick = 0

        self._pending_events: List[Any] = []
        self._pending_est_bytes = 2  # JSON "[]"

        self._resident_bytes = 0
        self._compressed_total_bytes = 0
        self._raw_total_bytes = 0
        self._evictions = 0
        self._backing_evictions = 0
        self._restores = 0
        self._sha256_verified = 0

    @property
    def resident_bytes(self) -> int:
        with self._lock:
            return self._resident_bytes

    def _evict_until_fits(self, needed_bytes: int) -> None:
        """Evict resident slabs via ``xl_xvm_pick_victim`` until ``needed_bytes`` fits."""
        if needed_bytes > self.budget_bytes:
            raise ValueError(
                f"Slab size ({needed_bytes} B) exceeds XVM arena budget ({self.budget_bytes} B)"
            )
        while self._resident_bytes + needed_bytes > self.budget_bytes:
            resident_slabs = [
                self._slabs[sid] for sid in self._slab_order if self._slabs[sid].is_resident
            ]
            if not resident_slabs:
                raise MemoryError("XVM arena cannot satisfy budget: no resident slabs to evict")

            ages = [float(max(1, self._tick - s.last_access_tick + 1)) for s in resident_slabs]
            raw_kb = [s.raw_size / 1024.0 for s in resident_slabs]
            hits = [s.hits for s in resident_slabs]
            pinned = [s.pinned for s in resident_slabs]

            victim_idx, _ = xl_xvm_pick_victim(ages, raw_kb, hits, pinned)
            if victim_idx < 0:
                raise MemoryError("XVM arena budget exhausted: all resident slabs are pinned")

            victim = resident_slabs[victim_idx]
            victim.raw_bytes = None
            self._resident_bytes -= victim.raw_size
            self._evictions += 1

    def _evict_backing_until_fits(self, needed_compressed: int) -> None:
        """Drop oldest unpinned slabs (cold first) when ``max_backing_bytes`` is configured."""
        if self.max_backing_bytes is None:
            return
        if needed_compressed > self.max_backing_bytes:
            raise ValueError(
                f"Compressed slab size ({needed_compressed} B) exceeds "
                f"max_backing_bytes ({self.max_backing_bytes} B)"
            )
        while self._compressed_total_bytes + needed_compressed > self.max_backing_bytes:
            candidates = [
                self._slabs[sid] for sid in self._slab_order if not self._slabs[sid].pinned
            ]
            if not candidates:
                raise MemoryError("XVM backing cap exhausted: all slabs are pinned")
            # Drop already-evicted cold slabs first, then least-recently-used.
            victim = min(candidates, key=lambda s: (1 if s.is_resident else 0, s.last_access_tick))
            if victim.is_resident:
                self._resident_bytes -= victim.raw_size
                victim.raw_bytes = None
            self._compressed_total_bytes -= victim.compressed_size
            self._raw_total_bytes -= victim.raw_size
            self._slabs.pop(victim.slab_id)
            self._slab_order.remove(victim.slab_id)
            self._backing_evictions += 1

    def put_slab(
        self,
        payload: Union[bytes, bytearray, Sequence[Any]],
        *,
        event_count: Optional[int] = None,
        pinned: bool = False,
    ) -> int:
        """
        Compress, hash (SHA-256), and admit a slab into the fixed-RAM window.
        Evicts cold slabs via ``xl_xvm_pick_victim`` if needed to honor ``budget_bytes``,
        and drops oldest unpinned slabs if ``max_backing_bytes`` is configured.
        """
        if isinstance(payload, (bytes, bytearray)):
            raw = bytes(payload)
            count = 1 if event_count is None else int(event_count)
        else:
            events_list = list(payload)
            raw = json.dumps(events_list, separators=(",", ":"), sort_keys=True).encode("utf-8")
            count = len(events_list) if event_count is None else int(event_count)

        raw_size = len(raw)
        if raw_size > self.budget_bytes:
            raise ValueError(
                f"Slab size ({raw_size} B) exceeds XVM arena budget ({self.budget_bytes} B)"
            )

        digest = hashlib.sha256(raw).hexdigest()
        compressed = zlib.compress(raw, level=self.compression_level)

        with self._lock:
            self._tick += 1
            self._evict_backing_until_fits(len(compressed))
            self._evict_until_fits(raw_size)

            slab_id = self._next_slab_id
            self._next_slab_id += 1
            slab = _XVMSlab(
                slab_id=slab_id,
                raw_size=raw_size,
                compressed_bytes=compressed,
                compressed_size=len(compressed),
                sha256=digest,
                event_count=count,
                created_tick=self._tick,
                last_access_tick=self._tick,
                hits=0,
                pinned=pinned,
                raw_bytes=raw,
            )
            self._slabs[slab_id] = slab
            self._slab_order.append(slab_id)
            self._resident_bytes += raw_size
            self._compressed_total_bytes += slab.compressed_size
            self._raw_total_bytes += raw_size
            assert self._resident_bytes <= self.budget_bytes
            if self.max_backing_bytes is not None:
                assert self._compressed_total_bytes <= self.max_backing_bytes
            return slab_id

    def append_event(self, event: Any) -> Optional[int]:
        """
        Append an event to the active staging buffer; auto-seals into a compressed
        XVM slab when ``slab_max_events`` or ``slab_max_bytes`` is reached.
        Returns the newly sealed ``slab_id`` if a seal occurred, else ``None``.
        """
        encoded_len = len(json.dumps(event, separators=(",", ":"), sort_keys=True).encode("utf-8")) + 1
        with self._lock:
            sealed_id: Optional[int] = None
            if self._pending_events and (
                len(self._pending_events) >= self.slab_max_events
                or self._pending_est_bytes + encoded_len > self.slab_max_bytes
            ):
                sealed_id = self.flush()
            self._pending_events.append(event)
            self._pending_est_bytes += encoded_len
            if len(self._pending_events) >= self.slab_max_events:
                sealed_id = self.flush()
            return sealed_id

    def flush(self) -> Optional[int]:
        """Seal any pending buffered events into a compressed XVM slab."""
        with self._lock:
            if not self._pending_events:
                return None
            batch = self._pending_events
            self._pending_events = []
            self._pending_est_bytes = 2
            return self.put_slab(batch, event_count=len(batch))

    def restore_slab(self, slab_id: int) -> bytes:
        """
        Return the raw bytes for ``slab_id``, transparently paging it back from
        ``zlib`` cold storage if evicted, verifying exact ``SHA-256`` integrity
        on every restore, and honoring ``budget_bytes``.
        """
        with self._lock:
            if slab_id not in self._slabs:
                raise KeyError(f"Unknown XVM slab_id: {slab_id}")
            slab = self._slabs[slab_id]
            self._tick += 1

            if slab.is_resident:
                assert slab.raw_bytes is not None
                actual = hashlib.sha256(slab.raw_bytes).hexdigest()
                if actual != slab.sha256:
                    raise RuntimeError(
                        f"XVM SHA-256 mismatch on resident slab {slab_id}: "
                        f"expected {slab.sha256}, got {actual}"
                    )
                slab.hits += 1
                slab.last_access_tick = self._tick
                self._sha256_verified += 1
                return slab.raw_bytes

            raw = zlib.decompress(slab.compressed_bytes)
            actual = hashlib.sha256(raw).hexdigest()
            if actual != slab.sha256:
                raise RuntimeError(
                    f"XVM SHA-256 corruption detected on slab {slab_id}: "
                    f"expected {slab.sha256}, got {actual}"
                )

            self._evict_until_fits(slab.raw_size)
            slab.raw_bytes = raw
            slab.hits += 1
            slab.last_access_tick = self._tick
            self._resident_bytes += slab.raw_size
            self._restores += 1
            self._sha256_verified += 1
            assert self._resident_bytes <= self.budget_bytes
            return raw

    def get_events(self, slab_id: int) -> List[Any]:
        """Restore ``slab_id`` with SHA-256 verification and decode its JSON events."""
        raw = self.restore_slab(slab_id)
        data = json.loads(raw.decode("utf-8"))
        return data if isinstance(data, list) else [data]

    def pin_slab(self, slab_id: int, pinned: bool = True) -> None:
        """Pin or unpin a slab to control eviction eligibility."""
        with self._lock:
            if slab_id not in self._slabs:
                raise KeyError(f"Unknown XVM slab_id: {slab_id}")
            self._slabs[slab_id].pinned = bool(pinned)

    def is_resident(self, slab_id: int) -> bool:
        with self._lock:
            if slab_id not in self._slabs:
                raise KeyError(f"Unknown XVM slab_id: {slab_id}")
            return self._slabs[slab_id].is_resident

    def slab_ids(self) -> List[int]:
        with self._lock:
            return list(self._slab_order)

    def stats(self) -> Dict[str, Any]:
        """Return live telemetry snapshot of the XVM 2 MiB sliding window."""
        with self._lock:
            resident_count = sum(1 for s in self._slabs.values() if s.is_resident)
            total_slabs = len(self._slabs)
            ratio = (
                self._raw_total_bytes / self._compressed_total_bytes
                if self._compressed_total_bytes > 0
                else 1.0
            )
            return {
                "budget_bytes": self.budget_bytes,
                "max_backing_bytes": self.max_backing_bytes,
                "resident_bytes": self._resident_bytes,
                "utilization": self._resident_bytes / self.budget_bytes,
                "raw_total_bytes": self._raw_total_bytes,
                "compressed_total_bytes": self._compressed_total_bytes,
                "compression_ratio": ratio,
                "slab_count": total_slabs,
                "resident_slab_count": resident_count,
                "evicted_slab_count": total_slabs - resident_count,
                "pending_events": len(self._pending_events),
                "evictions": self._evictions,
                "backing_evictions": self._backing_evictions,
                "restores": self._restores,
                "sha256_verified": self._sha256_verified,
                "backend": xl_backend_name(),
            }
