"""Tests for zero-PyTorch xeno_py.cpu_runtime (clean-room MIT mirror of core/xeno_cpu_runtime.h)."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from xeno_py.cpu_runtime import (
    ActiveVocabShortlist,
    ThreadProbeSample,
    autotune_cpu,
    detect_cpu_topology,
    inward_page_range,
    is_ascii_shortlist_token,
    parse_cgroup_v1_quota,
    parse_cgroup_v2_max,
    parse_cpulist,
    parse_cpuinfo_physical,
    parse_memavailable_bytes,
    parse_proc_cgroup_v1_cpu_path,
    parse_proc_cgroup_v2_path,
    select_best_thread_sample,
)


def test_parsers():
    assert parse_cgroup_v2_max("400000 100000\n") == 4
    assert parse_cgroup_v2_max("50000 100000") == 1
    assert parse_cgroup_v2_max("max 100000") == 0
    assert parse_cgroup_v2_max("bad 100000") == 0

    assert parse_cgroup_v1_quota("350000\n", "100000\n") == 3
    assert parse_cgroup_v1_quota("-1", "100000") == 0
    assert parse_cgroup_v1_quota("200000", "0") == 0

    assert parse_proc_cgroup_v2_path("1:memory:/a\n0::/kubepods/p0\n") == "/kubepods/p0"
    assert parse_proc_cgroup_v2_path("0::rel/sub\n") == "/rel/sub"
    assert parse_proc_cgroup_v1_cpu_path("4:cpu,cpuacct:/docker/xyz\n") == "/docker/xyz"
    assert parse_proc_cgroup_v1_cpu_path("4:cpuacct:/only\n") == ""

    assert parse_cpulist("0-3,8,10-11\n") == 7
    assert parse_cpulist("5-2") == 0
    assert parse_cpulist("0-3,") == 0

    info = (
        "processor : 0\nphysical id : 0\ncore id : 0\n\n"
        "processor : 1\nphysical id : 0\ncore id : 0\n\n"
        "processor : 2\nphysical id : 1\ncore id : 0\n"
    )
    assert parse_cpuinfo_physical(info, logical_hint=3) == 2
    assert parse_cpuinfo_physical(info, logical_hint=1) == 0
    assert parse_memavailable_bytes("MemTotal: 1024 kB\nMemAvailable: 8192 kB\n") == 8192 * 1024


def test_synthetic_topology_and_autotuner(tmp_path: Path):
    status = tmp_path / "status"
    status.write_text("Name:\tpy\nCpus_allowed_list:\t0-5\n", encoding="utf-8")
    cg = tmp_path / "cgroup"
    cg.write_text("0::/slice/app\n", encoding="utf-8")
    cg_root = tmp_path / "cgroot"
    (cg_root / "slice" / "app").mkdir(parents=True)
    (cg_root / "slice" / "app" / "cpu.max").write_text("300000 100000\n", encoding="utf-8")
    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text(
        "processor : 0\nphysical id : 0\ncore id : 0\n\n"
        "processor : 1\nphysical id : 0\ncore id : 1\n\n"
        "processor : 2\nphysical id : 0\ncore id : 2\n\n"
        "processor : 3\nphysical id : 0\ncore id : 3\n",
        encoding="utf-8",
    )
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemAvailable: 2048 kB\n", encoding="utf-8")

    topo = detect_cpu_topology(
        logical_override=8,
        proc_status_path=status,
        proc_cgroup_path=cg,
        proc_cpuinfo_path=cpuinfo,
        proc_meminfo_path=meminfo,
        cgroup_root=cg_root,
    )
    assert topo.logical_cores == 8
    assert topo.physical_cores == 4
    assert topo.affinity_cores == 6
    assert topo.cgroup_quota_cores == 3
    assert topo.effective_cores == 3
    assert topo.limit_source == "cgroup"
    assert topo.mem_available_bytes == 2048 * 1024

    samples = [
        ThreadProbeSample(1, 20.0, 0.0, 0.0),
        ThreadProbeSample(4, 80.0, 5.0, 0.0),
        ThreadProbeSample(32, 82.0, 450.0, 0.0),
    ]
    idx, k = select_best_thread_sample(samples, model_footprint_gb=4.0, barriers_per_step=120.0)
    assert idx == 1
    assert 2 <= k <= 8

    res = autotune_cpu(probe_bytes=1024 * 1024, topology=topo)
    assert res.selected_threads >= 1
    assert 2 <= res.recommended_draft_k <= 8
    assert res.peak_bw_gbps > 0.0


def test_inward_page_range():
    assert inward_page_range(0x1001, 0x2FFE, 4096) == (0x2000, 0x1000)
    assert inward_page_range(0x1000, 8192, 4096) == (0x1000, 8192)
    assert inward_page_range(0x1010, 2048, 4096) == (0, 0)
    with pytest.raises(ValueError):
        inward_page_range(0x1000, 4096, 3000)


def test_active_vocab_shortlist_and_parity():
    assert is_ascii_shortlist_token("!")
    assert is_ascii_shortlist_token(b": ")
    assert not is_ascii_shortlist_token("é")
    assert not is_ascii_shortlist_token("abc")

    sl = ActiveVocabShortlist.build(
        240000,
        base_n=1024,
        token_bytes={236768: ": ", 210000: "é"},
        special_ids=[200000, 239999],
    )
    assert sl.ascii_extra_count == 1
    assert sl.special_extra_count == 2
    assert 236768 in sl.base_ids
    assert 210000 not in sl.base_ids
    assert np.all(sl.base_ids[:-1] < sl.base_ids[1:])

    act1 = sl.merge_prompt([150000, -1, 150000, 240000])
    assert 150000 in act1
    assert act1.size == sl.base_ids.size + 1
    act2 = sl.merge_prompt([160000])
    assert 150000 not in act2
    assert 160000 in act2
    assert np.all(act2[:-1] < act2[1:])

    rng = np.random.default_rng(7)
    w = rng.standard_normal((128, 33), dtype=np.float32)
    x = rng.standard_normal(33, dtype=np.float32)
    sl_small = ActiveVocabShortlist.build(128, base_n=16, special_ids=[120])
    sl_small.merge_prompt([99])
    logits = sl_small.project_drafter_logits(w, x)
    ref = w[sl_small.active_ids] @ x
    assert np.allclose(logits, ref, atol=1e-5, rtol=1e-5)
    tok_id, tok_val = sl_small.argmax_drafter(w, x)
    exp_idx = int(np.argmax(ref))
    assert tok_id == int(sl_small.active_ids[exp_idx])
    assert abs(tok_val - float(ref[exp_idx])) < 1e-5


def test_zero_pytorch_import():
    pkg_root = str(Path(__file__).resolve().parent.parent / "xeno_py")
    code = (
        f"import sys; sys.path.insert(0, {pkg_root!r}); sys.modules['torch'] = None; "
        "import xeno_py; import xeno_py.cpu_runtime; "
        "assert 'torch' not in sys.modules or sys.modules['torch'] is None; "
        "print(hasattr(xeno_py, 'ActiveVocabShortlist'))"
    )
    out = subprocess.check_output([sys.executable, "-c", code], text=True).strip()
    assert out == "True"
