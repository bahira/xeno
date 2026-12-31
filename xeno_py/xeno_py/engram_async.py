"""Pure-stdlib priority-queued async Engram scheduler and optional ctypes loader.

Mirrors the queue bounds, urgent headroom reservation, and urgent-over-prefetch
preemption semantics of ``core/xeno_engram_async.h`` with ZERO PyTorch or NumPy
imports (stdlib + ``ctypes`` only).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import ctypes
import ctypes.util
import math
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable, Deque, Dict, Iterable, List, Optional, Sequence, Tuple, Union

XENO_EA_MAX_LANES = 8
XENO_EA_MAX_QUEUE = 1024
XENO_EA_MAX_BATCH_SLOTS = 256

XENO_EA_PRIO_PREFETCH = 0
XENO_EA_PRIO_URGENT = 1

XENO_EA_BACKEND_SYNC_WIN32 = 0
XENO_EA_BACKEND_POSIX_PTHREAD = 1
XENO_EA_BACKEND_LINUX_IO_URING = 2

__all__ = [
    "XENO_EA_MAX_LANES",
    "XENO_EA_MAX_QUEUE",
    "XENO_EA_MAX_BATCH_SLOTS",
    "XENO_EA_PRIO_PREFETCH",
    "XENO_EA_PRIO_URGENT",
    "XENO_EA_BACKEND_SYNC_WIN32",
    "XENO_EA_BACKEND_POSIX_PTHREAD",
    "XENO_EA_BACKEND_LINUX_IO_URING",
    "EngramAsyncError",
    "EngramQueueFullError",
    "EngramPoolClosedError",
    "EngramBatchTimeoutError",
    "EngramBatchNotFoundError",
    "EngramWorkItem",
    "EngramAsyncStats",
    "EngramBatchResult",
    "EngramPriorityScheduler",
    "load_xeno_fp8_lib",
]


class EngramAsyncError(RuntimeError):
    """Base error for :class:`EngramPriorityScheduler`."""


class EngramQueueFullError(EngramAsyncError):
    """Raised when queue depth, urgent_reserve, or batch slot capacity is full."""


class EngramPoolClosedError(EngramAsyncError):
    """Raised when submitting to a closed scheduler."""


class EngramBatchTimeoutError(EngramAsyncError, TimeoutError):
    """Raised when waiting on a batch exceeds the deadline."""


class EngramBatchNotFoundError(EngramAsyncError, KeyError):
    """Raised when waiting on an unknown or already-retired batch id."""


@dataclass(frozen=True)
class EngramWorkItem:
    """One scheduled unit of work."""

    fn: Callable[[], Any]
    priority: int = XENO_EA_PRIO_PREFETCH
    tag: int = 0


@dataclass(frozen=True)
class EngramAsyncStats:
    """Point-in-time scheduler counters matching ``XenoEngramAsyncStats``."""

    urgent_batches: int
    pref_batches: int
    reads_completed: int
    reads_failed: int
    max_in_flight: int
    urgent_preemptions: int
    backend: str


@dataclass(frozen=True)
class EngramBatchResult:
    """Completed batch outcome preserving item submission order."""

    batch_id: int
    results: Tuple[Any, ...]
    errors: Tuple[Optional[Exception], ...]
    first_error: Optional[Exception]


@dataclass
class _QueueSlot:
    fn: Callable[[], Any]
    priority: int
    tag: int
    batch_id: int
    index: int


@dataclass
class _BatchState:
    batch_id: int
    size: int
    remaining: int
    results: List[Any]
    errors: List[Optional[Exception]]
    first_error: Optional[Exception] = None
    done: bool = False


class EngramPriorityScheduler:
    """Bounded priority-queued scheduler with reserved urgent headroom.

    Parameters
    ----------
    lanes:
        Worker thread count when ``autostart=True`` (clamped to
        ``1..XENO_EA_MAX_LANES``).
    urgent_reserve:
        Number of queue slots kept exclusively for ``XENO_EA_PRIO_URGENT``
        work so speculative prefetch cannot fill the entire queue.
    max_queue:
        Total bounded queue capacity across urgent and prefetch queues.
    max_batch_slots:
        Maximum number of active (unwaited) batches tracked concurrently.
    autostart:
        When ``True`` (default), persistent parked daemon threads execute
        queued work with strict ``urgent > prefetch`` dequeue order.
        When ``False``, queued work stays buffered until ``wait_batch()`` or
        ``close()`` drains it deterministically in strict urgent-first order.
    """

    def __init__(
        self,
        lanes: int = 2,
        urgent_reserve: int = 64,
        max_queue: int = XENO_EA_MAX_QUEUE,
        *,
        max_batch_slots: int = XENO_EA_MAX_BATCH_SLOTS,
        autostart: bool = True,
    ) -> None:
        if isinstance(lanes, bool) or not isinstance(lanes, int) or lanes < 1:
            raise ValueError(f"lanes must be an integer >= 1, got {lanes!r}")
        if isinstance(max_queue, bool) or not isinstance(max_queue, int) or max_queue < 1:
            raise ValueError(f"max_queue must be an integer >= 1, got {max_queue!r}")
        if (
            isinstance(urgent_reserve, bool)
            or not isinstance(urgent_reserve, int)
            or urgent_reserve < 0
            or urgent_reserve >= max_queue
        ):
            raise ValueError(
                f"urgent_reserve must satisfy 0 <= urgent_reserve < max_queue ({max_queue}), "
                f"got {urgent_reserve!r}"
            )
        if (
            isinstance(max_batch_slots, bool)
            or not isinstance(max_batch_slots, int)
            or max_batch_slots < 1
        ):
            raise ValueError(
                f"max_batch_slots must be an integer >= 1, got {max_batch_slots!r}"
            )

        self.lanes = min(lanes, XENO_EA_MAX_LANES)
        self.urgent_reserve = urgent_reserve
        self.max_queue = max_queue
        self.max_batch_slots = max_batch_slots
        self._autostart = bool(autostart)
        self._backend = "python_threads" if self._autostart else "python_sync_priority"

        self._lock = threading.Lock()
        self._cv_work = threading.Condition(self._lock)
        self._cv_done = threading.Condition(self._lock)

        self._urgent_q: Deque[_QueueSlot] = deque()
        self._pref_q: Deque[_QueueSlot] = deque()
        self._batches: Dict[int, _BatchState] = {}
        self._next_batch_id = 1
        self._in_flight = 0
        self._stopping = False
        self._closed = False

        self._urgent_batches = 0
        self._pref_batches = 0
        self._reads_completed = 0
        self._reads_failed = 0
        self._max_in_flight = 0
        self._urgent_preemptions = 0

        self._workers: List[threading.Thread] = []
        if self._autostart:
            for idx in range(self.lanes):
                th = threading.Thread(
                    target=self._worker_main,
                    name=f"xeno-engram-lane-{idx}",
                    daemon=True,
                )
                self._workers.append(th)
                th.start()

    def _pop_locked(self) -> Optional[_QueueSlot]:
        if self._urgent_q:
            slot = self._urgent_q.popleft()
            if self._pref_q:
                self._urgent_preemptions += 1
            return slot
        if self._pref_q:
            return self._pref_q.popleft()
        return None

    def _complete_locked(
        self,
        slot: _QueueSlot,
        value: Any,
        err: Optional[Exception],
    ) -> bool:
        if err is None:
            self._reads_completed += 1
        else:
            self._reads_failed += 1
        bs = self._batches.get(slot.batch_id)
        if bs is None:
            return False
        bs.results[slot.index] = value
        bs.errors[slot.index] = err
        if err is not None and bs.first_error is None:
            bs.first_error = err
        if bs.remaining > 0:
            bs.remaining -= 1
        if bs.remaining == 0:
            bs.done = True
            return True
        return False

    def _execute_slot(self, slot: _QueueSlot) -> Tuple[Any, Optional[Exception]]:
        try:
            return slot.fn(), None
        except Exception as exc:  # noqa: BLE01 — propagate task errors cleanly
            return None, exc

    def _worker_main(self) -> None:
        while True:
            with self._lock:
                while not self._urgent_q and not self._pref_q and not self._stopping:
                    self._cv_work.wait()
                if not self._urgent_q and not self._pref_q and self._stopping:
                    return
                slot = self._pop_locked()
                if slot is None:
                    continue
                self._in_flight += 1
                if self._in_flight > self._max_in_flight:
                    self._max_in_flight = self._in_flight

            value, err = self._execute_slot(slot)

            with self._lock:
                if self._in_flight > 0:
                    self._in_flight -= 1
                if self._complete_locked(slot, value, err):
                    self._cv_done.notify_all()

    def submit_batch(self, items: Sequence[EngramWorkItem]) -> int:
        """Enqueue an immutable snapshot of ``items`` and return its ``batch_id``."""
        snapshot = list(items)
        if not snapshot:
            raise ValueError("items must be non-empty")

        n_urg = 0
        n_pref = 0
        for item in snapshot:
            if not isinstance(item, EngramWorkItem):
                raise ValueError(f"expected EngramWorkItem, got {type(item).__name__}")
            if not callable(item.fn):
                raise ValueError("EngramWorkItem.fn must be callable")
            if isinstance(item.priority, bool) or item.priority not in (
                XENO_EA_PRIO_PREFETCH,
                XENO_EA_PRIO_URGENT,
            ):
                raise ValueError(f"invalid priority {item.priority!r}")
            if item.priority == XENO_EA_PRIO_URGENT:
                n_urg += 1
            else:
                n_pref += 1

        count = len(snapshot)
        with self._lock:
            if self._stopping or self._closed:
                raise EngramPoolClosedError("scheduler is closed")

            total = len(self._urgent_q) + len(self._pref_q)
            if total + count > self.max_queue:
                raise EngramQueueFullError(
                    f"queue full: queued={total} count={count} max_queue={self.max_queue}"
                )

            pref_limit = self.max_queue - self.urgent_reserve
            if n_pref > 0 and total + count > pref_limit:
                raise EngramQueueFullError(
                    f"prefetch blocked by urgent_reserve: queued={total} count={count} "
                    f"pref_limit={pref_limit}"
                )

            if len(self._batches) >= self.max_batch_slots:
                raise EngramQueueFullError(
                    f"batch table full: active={len(self._batches)} "
                    f"max_batch_slots={self.max_batch_slots}"
                )

            bid = self._next_batch_id
            self._next_batch_id += 1
            self._batches[bid] = _BatchState(
                batch_id=bid,
                size=count,
                remaining=count,
                results=[None] * count,
                errors=[None] * count,
            )

            for idx, item in enumerate(snapshot):
                slot = _QueueSlot(
                    fn=item.fn,
                    priority=item.priority,
                    tag=int(item.tag),
                    batch_id=bid,
                    index=idx,
                )
                if slot.priority == XENO_EA_PRIO_URGENT:
                    self._urgent_q.append(slot)
                else:
                    self._pref_q.append(slot)

            if n_urg > 0:
                self._urgent_batches += 1
            if n_pref > 0:
                self._pref_batches += 1

            if self._autostart:
                self._cv_work.notify_all()
            return bid

    def wait_batch(
        self,
        batch_id: int,
        timeout_s: Optional[float] = 5.0,
        *,
        raise_on_error: bool = False,
    ) -> EngramBatchResult:
        """Wait for ``batch_id`` to complete without discarding it on timeout."""
        if timeout_s is not None:
            if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)):
                raise ValueError(f"timeout_s must be float or None, got {timeout_s!r}")
            if math.isnan(timeout_s) or timeout_s < 0.0:
                raise ValueError(f"timeout_s must be non-negative, got {timeout_s!r}")

        if batch_id <= 0:
            raise EngramBatchNotFoundError(f"unknown batch_id={batch_id}")

        if self._autostart:
            deadline = None if timeout_s is None else (time.monotonic() + float(timeout_s))
            with self._lock:
                bs = self._batches.get(batch_id)
                if bs is None:
                    raise EngramBatchNotFoundError(f"unknown batch_id={batch_id}")
                while not bs.done:
                    if deadline is None:
                        self._cv_done.wait()
                    else:
                        rem = deadline - time.monotonic()
                        if rem <= 0.0:
                            raise EngramBatchTimeoutError(
                                f"batch_id={batch_id} timed out after {timeout_s}s"
                            )
                        self._cv_done.wait(timeout=rem)
                self._batches.pop(batch_id, None)
                out = EngramBatchResult(
                    batch_id=batch_id,
                    results=tuple(bs.results),
                    errors=tuple(bs.errors),
                    first_error=bs.first_error,
                )
        else:
            while True:
                with self._lock:
                    bs = self._batches.get(batch_id)
                    if bs is None:
                        raise EngramBatchNotFoundError(f"unknown batch_id={batch_id}")
                    if bs.done:
                        self._batches.pop(batch_id, None)
                        out = EngramBatchResult(
                            batch_id=batch_id,
                            results=tuple(bs.results),
                            errors=tuple(bs.errors),
                            first_error=bs.first_error,
                        )
                        break
                    slot = self._pop_locked()
                    if slot is None:
                        raise EngramAsyncError(
                            f"batch_id={batch_id} incomplete with empty queue"
                        )
                    self._in_flight += 1
                    if self._in_flight > self._max_in_flight:
                        self._max_in_flight = self._in_flight

                value, err = self._execute_slot(slot)

                with self._lock:
                    if self._in_flight > 0:
                        self._in_flight -= 1
                    self._complete_locked(slot, value, err)

        if raise_on_error and out.first_error is not None:
            raise out.first_error
        return out

    def get_stats(self) -> EngramAsyncStats:
        """Return a snapshot of scheduler statistics."""
        with self._lock:
            return EngramAsyncStats(
                urgent_batches=self._urgent_batches,
                pref_batches=self._pref_batches,
                reads_completed=self._reads_completed,
                reads_failed=self._reads_failed,
                max_in_flight=self._max_in_flight,
                urgent_preemptions=self._urgent_preemptions,
                backend=self._backend,
            )

    def close(self) -> None:
        """Idempotently stop workers (or drain remaining sync queue)."""
        with self._lock:
            if self._closed:
                return
            self._stopping = True
            self._closed = True
            workers = list(self._workers)
            if self._autostart:
                self._cv_work.notify_all()

        if self._autostart:
            for th in workers:
                th.join()
            return

        while True:
            with self._lock:
                slot = self._pop_locked()
                if slot is None:
                    return
                self._in_flight += 1
                if self._in_flight > self._max_in_flight:
                    self._max_in_flight = self._in_flight
            value, err = self._execute_slot(slot)
            with self._lock:
                if self._in_flight > 0:
                    self._in_flight -= 1
                self._complete_locked(slot, value, err)

    def __enter__(self) -> "EngramPriorityScheduler":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _default_lib_names() -> Tuple[str, ...]:
    if sys.platform == "win32":
        return ("libxeno_fp8.dll", "xeno_fp8.dll")
    if sys.platform == "darwin":
        return ("libxeno_fp8.dylib",)
    return ("libxeno_fp8.so",)


def _bind_optional_fp8_symbols(lib: ctypes.CDLL) -> None:
    if hasattr(lib, "xnf8_max_compressed_size"):
        lib.xnf8_max_compressed_size.argtypes = [ctypes.c_uint32]
        lib.xnf8_max_compressed_size.restype = ctypes.c_size_t
    if hasattr(lib, "xnf8_crc32c"):
        lib.xnf8_crc32c.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.xnf8_crc32c.restype = ctypes.c_uint32


def _iter_candidate_paths(
    search_paths: Optional[Iterable[Union[str, os.PathLike[str]]]],
) -> List[Path]:
    names = _default_lib_names()
    candidates: List[Path] = []

    if search_paths is not None:
        for entry in search_paths:
            p = Path(entry)
            if p.is_file():
                candidates.append(p)
            else:
                for name in names:
                    candidates.append(p / name)
        return candidates

    env_path = os.environ.get("XENO_FP8_LIB")
    if env_path:
        p = Path(env_path)
        if p.is_file():
            candidates.append(p)
        else:
            for name in names:
                candidates.append(p / name)

    here = Path(__file__).resolve().parent
    repo_root = here.parent.parent
    for base in (here, repo_root / "build", repo_root / "core", repo_root):
        for name in names:
            candidates.append(base / name)

    return candidates


def load_xeno_fp8_lib(
    search_paths: Optional[Iterable[Union[str, os.PathLike[str]]]] = None,
    *,
    required: bool = False,
) -> Optional[ctypes.CDLL]:
    """Attempt to load optional ``libxeno_fp8.{so,dylib,dll}`` via ``ctypes``.

    When ``search_paths`` is provided, only those locations are probed.
    Otherwise probes ``$XENO_FP8_LIB``, package/repo directories, and the
    system loader (``ctypes.util.find_library("xeno_fp8")``).
    Returns ``None`` if absent and ``required=False``.
    """
    last_err: Optional[OSError] = None
    for cand in _iter_candidate_paths(search_paths):
        if not cand.is_file():
            continue
        try:
            lib = ctypes.CDLL(str(cand))
        except OSError as exc:
            last_err = exc
            continue
        _bind_optional_fp8_symbols(lib)
        return lib

    if search_paths is None:
        found = ctypes.util.find_library("xeno_fp8")
        if found:
            try:
                lib = ctypes.CDLL(found)
            except OSError as exc:
                last_err = exc
            else:
                _bind_optional_fp8_symbols(lib)
                return lib

    if required:
        detail = f" (last error: {last_err})" if last_err is not None else ""
        raise FileNotFoundError(f"libxeno_fp8 shared library not found{detail}")
    return None
