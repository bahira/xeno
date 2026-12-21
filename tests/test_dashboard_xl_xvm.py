"""Tests for native XL kernels (dashboard_xl.xl / C99 runtime) and XVMEventArena."""

from __future__ import annotations

import hashlib
import math
import os
import random
import struct
import sys
import zlib

import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TOOLS_DIR = os.path.join(REPO_ROOT, "tools")
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

import xvm_dashboard_core as core  # noqa: E402


def _f32_bits(val: float) -> bytes:
    return struct.pack("<f", val)


def test_xl_source_has_four_exports() -> None:
    xl_path = os.path.join(TOOLS_DIR, "kernels", "dashboard_xl.xl")
    c_path = os.path.join(TOOLS_DIR, "kernels", "dashboard_xl_runtime.c")
    assert os.path.isfile(xl_path)
    assert os.path.isfile(c_path)
    src = open(xl_path, "r", encoding="utf-8").read()
    for fn_name in (
        "fn xl_scope_dsp(",
        "fn xl_heatmap_rank(",
        "fn xl_layout_cull(",
        "fn xl_xvm_pick_victim(",
    ):
        assert fn_name in src
    assert src.count("@export") == 4


def test_backend_name_valid() -> None:
    backend = core.xl_backend_name()
    assert backend in ("xl-native-c99", "xl-python-parity")
    # If native DLL/SO is present on disk, native C99 backend must be active.
    if os.path.isfile(core._shared_lib_path()):
        assert backend == "xl-native-c99"


def test_xl_scope_dsp_128_and_bit_exact_parity() -> None:
    samples = [math.sin(i * 0.17) * 50.0 + (25.0 if i == 64 else 0.0) for i in range(128)]
    alpha = 0.25

    nat = core.xl_scope_dsp(samples, alpha=alpha, force_python=False)
    py = core.xl_scope_dsp(samples, alpha=alpha, force_python=True)

    assert len(nat["ema"]) == 128
    assert len(nat["velocity"]) == 128
    assert _f32_bits(nat["peak_velocity"]) == _f32_bits(py["peak_velocity"])
    assert nat["peak_velocity"] >= 20.0  # step spike at i=64
    for a, b in zip(nat["ema"], py["ema"]):
        assert _f32_bits(a) == _f32_bits(b)
    for a, b in zip(nat["velocity"], py["velocity"]):
        assert _f32_bits(a) == _f32_bits(b)

    # Empty input edge case
    empty = core.xl_scope_dsp([], alpha=0.3)
    assert empty["ema"] == []
    assert empty["velocity"] == []
    assert empty["peak_velocity"] == 0.0


def test_xl_heatmap_rank_normalization_anomaly_and_parity() -> None:
    counts = [4, 5, 3, 6, 4, 120, 5, 4]
    bytes_kb = [12.0, 16.0, 8.0, 20.0, 10.0, 1024.0, 14.0, 12.0]

    nat = core.xl_heatmap_rank(counts, bytes_kb, anomaly_sigma=1.5, force_python=False)
    py = core.xl_heatmap_rank(counts, bytes_kb, anomaly_sigma=1.5, force_python=True)

    assert nat["anomaly_count"] == 1
    assert nat["anomalies"][5] is True
    assert sum(1 for flag in nat["anomalies"] if flag) == 1
    assert max(nat["weights"]) == pytest.approx(1.0, abs=1e-6)
    assert all(0.0 <= w <= 1.0 for w in nat["weights"])

    # Bit-exact parity between C99 and Python fallback
    assert nat["anomaly_count"] == py["anomaly_count"]
    assert nat["anomalies"] == py["anomalies"]
    for a, b in zip(nat["scores"], py["scores"]):
        assert _f32_bits(a) == _f32_bits(b)
    for a, b in zip(nat["weights"], py["weights"]):
        assert _f32_bits(a) == _f32_bits(b)

    # Uniform activity -> 0 anomalies, all weights 1.0
    unif = core.xl_heatmap_rank([10, 10, 10], [8.0, 8.0, 8.0])
    assert unif["anomaly_count"] == 0
    assert all(w == pytest.approx(1.0) for w in unif["weights"])

    # All-zero activity -> 0 anomalies, all weights 0.0
    zeros = core.xl_heatmap_rank([0, 0, 0], [0.0, 0.0, 0.0])
    assert zeros["anomaly_count"] == 0
    assert zeros["weights"] == [0.0, 0.0, 0.0]


def test_xl_layout_cull_zero_false_negatives_and_parity() -> None:
    # Deterministic edge cases: strictly left, touching left, partial left, inside,
    # spanning, partial right, touching right, strictly right, inverted interval.
    starts = [-20.0, 0.0, 5.0, 15.0, -5.0, 45.0, 50.0, 50.01, 35.0]
    ends = [-1.0, 10.0, 12.0, 25.0, 60.0, 55.0, 60.0, 70.0, 20.0]
    view_start, view_end = 10.0, 50.0

    nat = core.xl_layout_cull(starts, ends, view_start, view_end, force_python=False)
    py = core.xl_layout_cull(starts, ends, view_start, view_end, force_python=True)

    expected_mask = [False, True, True, True, True, True, True, False, True]
    assert nat["visible_mask"] == expected_mask
    assert nat["visible_indices"] == [1, 2, 3, 4, 5, 6, 8]
    assert nat["visible_count"] == 7
    assert nat["visible_mask"] == py["visible_mask"]
    assert nat["visible_indices"] == py["visible_indices"]

    # Randomized stress test: strictly 0 false negatives against brute force
    rng = random.Random(42)
    n = 512
    r_starts = [rng.uniform(-500.0, 500.0) for _ in range(n)]
    r_ends = [s + rng.uniform(-20.0, 80.0) for s in r_starts]
    v0, v1 = -40.0, 120.0
    res = core.xl_layout_cull(r_starts, r_ends, v0, v1)
    for i in range(n):
        lo = min(core._f32(r_starts[i]), core._f32(r_ends[i]))
        hi = max(core._f32(r_starts[i]), core._f32(r_ends[i]))
        truly_overlaps = hi >= core._f32(v0) and lo <= core._f32(v1)
        if truly_overlaps:
            assert res["visible_mask"][i] is True, f"False negative at index {i}"
        assert res["visible_mask"][i] is truly_overlaps


def test_xl_xvm_pick_victim_formula_pinning_and_parity() -> None:
    ages = [10.0, 20.0, 15.0, 40.0]
    raw_kb = [64.0, 32.0, 128.0, 64.0]
    hits = [3, 0, 1, 0]
    # Scores:
    # 0: (10*64)/4 = 160.0
    # 1: (20*32)/1 = 640.0
    # 2: (15*128)/2 = 960.0
    # 3: (40*64)/1 = 2560.0 (highest, but pin it in second check!)

    nat_idx, nat_scores = core.xl_xvm_pick_victim(ages, raw_kb, hits, force_python=False)
    py_idx, py_scores = core.xl_xvm_pick_victim(ages, raw_kb, hits, force_python=True)
    assert nat_idx == 3
    assert nat_idx == py_idx
    for a, b in zip(nat_scores, py_scores):
        assert _f32_bits(a) == _f32_bits(b)
    assert nat_scores[0] == pytest.approx(160.0)
    assert nat_scores[1] == pytest.approx(640.0)
    assert nat_scores[2] == pytest.approx(960.0)
    assert nat_scores[3] == pytest.approx(2560.0)

    # Pin index 3 -> victim must be index 2
    idx_pinned, _ = core.xl_xvm_pick_victim(
        ages, raw_kb, hits, pinned=[False, False, False, True]
    )
    assert idx_pinned == 2

    # All pinned -> -1
    idx_all_pinned, _ = core.xl_xvm_pick_victim(
        ages, raw_kb, hits, pinned=[True, True, True, True]
    )
    assert idx_all_pinned == -1


def test_xvm_arena_strict_2mib_budget_and_sha256_restore() -> None:
    budget = 2 * 1024 * 1024  # 2 MiB
    arena = core.XVMEventArena(budget_bytes=budget)

    # Ingest 16 slabs of 256 KiB each = 4 MiB total raw (> 2x budget)
    slab_size = 256 * 1024
    originals = {}
    for i in range(16):
        header = f"slab-{i:03d}:".encode("ascii")
        # Repetitive + unique content so zlib compresses well while each slab is distinct
        chunk = header + bytes([(i * 37 + j) & 0xFF for j in range(64)])
        body = chunk * ((slab_size // len(chunk)) + 1)
        payload = body[:slab_size]
        assert len(payload) == slab_size
        sid = arena.put_slab(payload)
        originals[sid] = (payload, hashlib.sha256(payload).hexdigest())
        assert arena.resident_bytes <= budget

    st = arena.stats()
    assert st["budget_bytes"] == budget
    assert st["resident_bytes"] <= budget
    assert st["raw_total_bytes"] == 16 * slab_size
    assert st["evictions"] >= 8
    assert st["evicted_slab_count"] >= 8
    assert st["compression_ratio"] > 1.0

    # Restore EVERY slab (including evicted cold slabs) and verify exact SHA-256 & bytes
    for sid, (expected_bytes, expected_sha) in originals.items():
        restored = arena.restore_slab(sid)
        assert arena.resident_bytes <= budget
        assert restored == expected_bytes
        assert hashlib.sha256(restored).hexdigest() == expected_sha

    st_after = arena.stats()
    assert st_after["restores"] >= 8
    assert st_after["sha256_verified"] >= 16
    assert st_after["resident_bytes"] <= budget


def test_xvm_arena_4kib_stress_events_and_tamper_detection() -> None:
    budget = 4 * 1024  # 4 KiB stress window
    arena = core.XVMEventArena(budget_bytes=budget, slab_max_events=8, slab_max_bytes=1024)

    all_events = []
    for i in range(200):
        ev = {
            "seq": i,
            "kind": ("CREATED", "MODIFIED", "DELETED")[i % 3],
            "path": f"docs/project_{i % 7}/file_{i:04d}.md",
            "bytes": (i + 1) * 128,
        }
        all_events.append(ev)
        arena.append_event(ev)
        assert arena.resident_bytes <= budget
    arena.flush()
    assert arena.resident_bytes <= budget

    st = arena.stats()
    assert st["slab_count"] >= 10
    assert st["evictions"] > 0
    assert st["resident_bytes"] <= budget

    # Reconstruct full event stream from XVM slabs -> must match 100% bit-for-bit
    reconstructed = []
    for sid in arena.slab_ids():
        reconstructed.extend(arena.get_events(sid))
        assert arena.resident_bytes <= budget
    assert reconstructed == all_events

    # Tamper test: corrupt a cold (evicted) slab's compressed payload -> must raise loudly
    evicted_sids = [sid for sid in arena.slab_ids() if not arena.is_resident(sid)]
    assert evicted_sids, "Expected at least one evicted slab in 4 KiB stress test"
    target_sid = evicted_sids[0]
    arena._slabs[target_sid].compressed_bytes = zlib.compress(b'[{"tampered":true}]')
    with pytest.raises(RuntimeError, match="SHA-256"):
        arena.restore_slab(target_sid)


def test_xvm_arena_guards_pinning_and_oversized_slab() -> None:
    arena = core.XVMEventArena(budget_bytes=1024)
    with pytest.raises(ValueError, match="exceeds XVM arena budget"):
        arena.put_slab(b"x" * 1025)

    s0 = arena.put_slab(b"a" * 512, pinned=True)
    s1 = arena.put_slab(b"b" * 512, pinned=False)
    assert arena.resident_bytes == 1024

    # Adding s2 must evict s1 (unpinned), keeping pinned s0 resident
    s2 = arena.put_slab(b"c" * 512, pinned=True)
    assert arena.is_resident(s0) is True
    assert arena.is_resident(s1) is False
    assert arena.is_resident(s2) is True
    assert arena.resident_bytes == 1024

    # Both resident slabs are now pinned -> inserting another must raise MemoryError
    with pytest.raises(MemoryError, match="pinned"):
        arena.put_slab(b"d" * 512)


def test_xvm_arena_max_backing_bytes() -> None:
    rng = random.Random(12345)
    arena = core.XVMEventArena(budget_bytes=8192, max_backing_bytes=6000)
    sids = []
    for _ in range(12):
        # Incompressible payload so compressed_size ~= raw_size (~2048 B)
        payload = bytes(rng.randrange(256) for _ in range(2048))
        sids.append(arena.put_slab(payload))
        st = arena.stats()
        assert st["resident_bytes"] <= 8192
        assert st["compressed_total_bytes"] <= 6000
    st = arena.stats()
    assert st["max_backing_bytes"] == 6000
    assert st["backing_evictions"] > 0
    assert sids[0] not in arena.slab_ids()
    assert sids[-1] in arena.slab_ids()
    with pytest.raises(ValueError, match="max_backing_bytes"):
        arena.put_slab(bytes(rng.randrange(256) for _ in range(7000)))
    with pytest.raises(ValueError, match="max_backing_bytes"):
        core.XVMEventArena(budget_bytes=4096, max_backing_bytes=0)
