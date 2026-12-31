"""Unit tests for pure-stdlib xeno_py.engram_async (zero PyTorch/NumPy)."""

from __future__ import annotations

import ctypes
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from xeno_py.engram_async import (
    XENO_EA_PRIO_PREFETCH,
    XENO_EA_PRIO_URGENT,
    EngramBatchNotFoundError,
    EngramBatchTimeoutError,
    EngramPoolClosedError,
    EngramPriorityScheduler,
    EngramQueueFullError,
    EngramWorkItem,
    load_xeno_fp8_lib,
)

REPO = Path(__file__).resolve().parent.parent


def test_zero_torch_and_zero_numpy_import() -> None:
    # Package import must never pull in PyTorch (xeno_py/__init__.py eagerly imports numpy
    # for unrelated array modules, which this test file must not alter).
    pkg_code = (
        "import sys, xeno_py.engram_async; "
        "assert 'torch' not in sys.modules, 'torch must not be imported'"
    )
    proc_pkg = subprocess.run(
        [sys.executable, "-c", pkg_code],
        cwd=str(REPO / "xeno_py"),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_pkg.returncode == 0, f"stdout={proc_pkg.stdout!r} stderr={proc_pkg.stderr!r}"

    # Direct module load proves engram_async.py itself imports neither torch nor numpy.
    mod_path = REPO / "xeno_py" / "xeno_py" / "engram_async.py"
    solo_code = (
        "import importlib.util, sys; "
        f"spec = importlib.util.spec_from_file_location('engram_async_solo', {str(mod_path)!r}); "
        "mod = importlib.util.module_from_spec(spec); "
        "sys.modules['engram_async_solo'] = mod; "
        "spec.loader.exec_module(mod); "
        "assert 'torch' not in sys.modules, 'torch must not be imported'; "
        "assert 'numpy' not in sys.modules, 'numpy must not be imported'"
    )
    proc_solo = subprocess.run(
        [sys.executable, "-c", solo_code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_solo.returncode == 0, f"stdout={proc_solo.stdout!r} stderr={proc_solo.stderr!r}"


def test_urgent_preempts_prefetch_deterministic() -> None:
    order = []

    def make_fn(label):
        def _run():
            order.append(label)
            return label

        return _run

    with EngramPriorityScheduler(lanes=2, urgent_reserve=8, max_queue=32, autostart=False) as sched:
        pref_items = [
            EngramWorkItem(fn=make_fn(f"p{i}"), priority=XENO_EA_PRIO_PREFETCH, tag=i)
            for i in range(6)
        ]
        urg_items = [
            EngramWorkItem(fn=make_fn(f"u{i}"), priority=XENO_EA_PRIO_URGENT, tag=100 + i)
            for i in range(4)
        ]
        bid_pref = sched.submit_batch(pref_items)
        bid_urg = sched.submit_batch(urg_items)

        urg_res = sched.wait_batch(bid_urg)
        assert urg_res.first_error is None
        assert urg_res.results == ("u0", "u1", "u2", "u3")
        assert order == ["u0", "u1", "u2", "u3"]

        stats_mid = sched.get_stats()
        assert stats_mid.urgent_preemptions == 4
        assert stats_mid.reads_completed == 4
        assert stats_mid.reads_failed == 0

        pref_res = sched.wait_batch(bid_pref)
        assert pref_res.first_error is None
        assert pref_res.results == ("p0", "p1", "p2", "p3", "p4", "p5")
        assert order == ["u0", "u1", "u2", "u3", "p0", "p1", "p2", "p3", "p4", "p5"]

        stats = sched.get_stats()
        assert stats.urgent_batches == 1
        assert stats.pref_batches == 1
        assert stats.reads_completed == 10
        assert stats.reads_failed == 0
        assert stats.max_in_flight == 1
        assert stats.backend == "python_sync_priority"


def test_urgent_reserve_blocks_prefetch_allows_urgent() -> None:
    with EngramPriorityScheduler(lanes=2, urgent_reserve=8, max_queue=32, autostart=False) as sched:
        pref_25 = [EngramWorkItem(fn=lambda i=i: i, priority=XENO_EA_PRIO_PREFETCH) for i in range(25)]
        with pytest.raises(EngramQueueFullError):
            sched.submit_batch(pref_25)

        bid_pref = sched.submit_batch(pref_25[:24])
        with pytest.raises(EngramQueueFullError):
            sched.submit_batch([EngramWorkItem(fn=lambda: 99, priority=XENO_EA_PRIO_PREFETCH)])

        urg_8 = [EngramWorkItem(fn=lambda i=i: 100 + i, priority=XENO_EA_PRIO_URGENT) for i in range(8)]
        bid_urg = sched.submit_batch(urg_8)

        with pytest.raises(EngramQueueFullError):
            sched.submit_batch([EngramWorkItem(fn=lambda: 999, priority=XENO_EA_PRIO_URGENT)])

        urg_res = sched.wait_batch(bid_urg)
        pref_res = sched.wait_batch(bid_pref)
        assert urg_res.results == tuple(100 + i for i in range(8))
        assert pref_res.results == tuple(range(24))

        stats = sched.get_stats()
        assert stats.urgent_preemptions == 8
        assert stats.reads_completed == 32
        assert stats.reads_failed == 0


def test_threaded_pool_execution_and_timeout() -> None:
    gate = threading.Event()

    def slow_item(val: int) -> int:
        gate.wait(timeout=2.0)
        return val * 2

    with EngramPriorityScheduler(lanes=4, urgent_reserve=4, max_queue=64, autostart=True) as sched:
        bid_slow = sched.submit_batch(
            [EngramWorkItem(fn=lambda i=i: slow_item(i), priority=XENO_EA_PRIO_PREFETCH) for i in range(4)]
        )
        with pytest.raises(EngramBatchTimeoutError):
            sched.wait_batch(bid_slow, timeout_s=0.0)

        # Batch must remain tracked after timeout.
        gate.set()
        res_slow = sched.wait_batch(bid_slow, timeout_s=5.0)
        assert res_slow.first_error is None
        assert res_slow.results == (0, 2, 4, 6)

        bid_mix = sched.submit_batch(
            [
                EngramWorkItem(
                    fn=lambda i=i: i + 10,
                    priority=XENO_EA_PRIO_URGENT if (i & 1) else XENO_EA_PRIO_PREFETCH,
                )
                for i in range(16)
            ]
        )
        res_mix = sched.wait_batch(bid_mix, timeout_s=5.0)
        assert res_mix.results == tuple(range(10, 26))

        stats = sched.get_stats()
        assert stats.reads_completed == 20
        assert stats.reads_failed == 0
        assert 1 <= stats.max_in_flight <= 4
        assert stats.backend == "python_threads"

    # Double close is idempotent.
    sched.close()
    sched.close()


def test_error_propagation_and_worker_survival() -> None:
    def boom() -> int:
        raise RuntimeError("boom")

    with EngramPriorityScheduler(lanes=2, urgent_reserve=4, max_queue=32, autostart=True) as sched:
        bid = sched.submit_batch(
            [
                EngramWorkItem(fn=lambda: 1, priority=XENO_EA_PRIO_URGENT),
                EngramWorkItem(fn=boom, priority=XENO_EA_PRIO_URGENT),
                EngramWorkItem(fn=lambda: 3, priority=XENO_EA_PRIO_PREFETCH),
            ]
        )
        res = sched.wait_batch(bid, timeout_s=5.0)
        assert res.results[0] == 1
        assert res.results[1] is None
        assert res.results[2] == 3
        assert isinstance(res.errors[1], RuntimeError)
        assert isinstance(res.first_error, RuntimeError)
        assert str(res.first_error) == "boom"

        # Worker threads remain healthy after exception.
        bid_ok = sched.submit_batch([EngramWorkItem(fn=boom, priority=XENO_EA_PRIO_URGENT)])
        with pytest.raises(RuntimeError, match="boom"):
            sched.wait_batch(bid_ok, timeout_s=5.0, raise_on_error=True)

        stats = sched.get_stats()
        assert stats.reads_completed == 2
        assert stats.reads_failed == 2


def test_invalid_args_closed_and_batch_limits() -> None:
    with pytest.raises(ValueError):
        EngramPriorityScheduler(lanes=0)
    with pytest.raises(ValueError):
        EngramPriorityScheduler(max_queue=0)
    with pytest.raises(ValueError):
        EngramPriorityScheduler(urgent_reserve=-1, max_queue=16)
    with pytest.raises(ValueError):
        EngramPriorityScheduler(urgent_reserve=16, max_queue=16)
    with pytest.raises(ValueError):
        EngramPriorityScheduler(max_batch_slots=0)

    sched = EngramPriorityScheduler(lanes=1, urgent_reserve=2, max_queue=16, max_batch_slots=2, autostart=False)
    with pytest.raises(ValueError):
        sched.submit_batch([])
    with pytest.raises(ValueError):
        sched.submit_batch([EngramWorkItem(fn=lambda: 1, priority=7)])
    with pytest.raises(ValueError):
        sched.submit_batch([EngramWorkItem(fn="not-callable", priority=XENO_EA_PRIO_URGENT)])  # type: ignore[arg-type]
    with pytest.raises(EngramBatchNotFoundError):
        sched.wait_batch(0)
    with pytest.raises(EngramBatchNotFoundError):
        sched.wait_batch(999999)
    with pytest.raises(ValueError):
        sched.wait_batch(1, timeout_s=-0.1)

    b1 = sched.submit_batch([EngramWorkItem(fn=lambda: 1, priority=XENO_EA_PRIO_URGENT)])
    b2 = sched.submit_batch([EngramWorkItem(fn=lambda: 2, priority=XENO_EA_PRIO_URGENT)])
    with pytest.raises(EngramQueueFullError):
        sched.submit_batch([EngramWorkItem(fn=lambda: 3, priority=XENO_EA_PRIO_URGENT)])
    assert sched.wait_batch(b1).results == (1,)
    assert sched.wait_batch(b2).results == (2,)

    sched.close()
    with pytest.raises(EngramPoolClosedError):
        sched.submit_batch([EngramWorkItem(fn=lambda: 4, priority=XENO_EA_PRIO_URGENT)])


def test_load_xeno_fp8_lib_graceful(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    empty_dir = tmp_path / "no_lib_here"
    empty_dir.mkdir()
    assert load_xeno_fp8_lib(search_paths=[empty_dir], required=False) is None
    with pytest.raises(FileNotFoundError):
        load_xeno_fp8_lib(search_paths=[empty_dir], required=True)

    monkeypatch.setenv("XENO_FP8_LIB", str(empty_dir / "missing_libxeno_fp8.dll"))
    lib = load_xeno_fp8_lib(required=False)
    assert lib is None or isinstance(lib, ctypes.CDLL)


def test_owned_c_files_are_strict_lf() -> None:
    for rel in (
        "core/xeno_engram_async.h",
        "cli/xeno_xnf8.c",
        "tests/test_engram_async.c",
        "xeno_py/xeno_py/engram_async.py",
        "tests/test_engram_async_py.py",
    ):
        assert b"\r" not in (REPO / rel).read_bytes(), f"{rel} must use strict LF line endings"
