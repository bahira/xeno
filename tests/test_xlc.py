"""
End-to-end tests for tools/xlc.py:
  .xl -> strict C99 (-std=c99 -O3 -Wall -Wextra -Werror)
      -> native shared library (.dll / .so / .dylib)
      -> auto-generated typed Python ctypes wrapper (<name>_xl.py)
      -> live native execution & numerical verification.
"""

from __future__ import annotations

import ctypes
import importlib.util
import json
import math
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
XLC_SCRIPT = REPO_ROOT / "tools" / "xlc.py"
DASHBOARD_XL = REPO_ROOT / "tools" / "kernels" / "dashboard_xl.xl"
BF16_XL = REPO_ROOT / "osfs" / "xl_bridge" / "xl_bf16_kernel.xl"


def _run_xlc(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(XLC_SCRIPT), *args],
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )


def _load_generated_module(module_path: Path, unique_name: str) -> Any:
    spec = importlib.util.spec_from_file_location(unique_name, str(module_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_inspect_dashboard_xl() -> None:
    proc = _run_xlc("inspect", str(DASHBOARD_XL), "--json")
    assert proc.returncode == 0, proc.stderr

    info = json.loads(proc.stdout)
    const_names = [c["name"] for c in info["constants"]]
    assert "XL_SCOPE_LEN" in const_names
    assert "XL_HEATMAP_KB_WEIGHT" in const_names

    funcs = {f["name"]: f for f in info["functions"]}
    assert set(funcs.keys()) == {
        "xl_scope_dsp",
        "xl_heatmap_rank",
        "xl_layout_cull",
        "xl_xvm_pick_victim",
    }
    for fn in funcs.values():
        assert fn["exported"] is True
        assert fn["has_body"] is True

    # Verify automatic const vs mut inference on xl_scope_dsp parameters
    scope_params = {p["name"]: p for p in funcs["xl_scope_dsp"]["params"]}
    assert scope_params["samples"]["is_mut"] is False
    assert scope_params["ema_out"]["is_mut"] is True
    assert scope_params["vel_out"]["is_mut"] is True
    assert funcs["xl_scope_dsp"]["return_type"] == "f32"

    # Also verify human-readable inspect output
    proc_text = _run_xlc("inspect", str(DASHBOARD_XL))
    assert proc_text.returncode == 0, proc_text.stderr
    assert "xl_scope_dsp" in proc_text.stdout
    assert "xl_xvm_pick_victim" in proc_text.stdout


def test_build_and_execute_dashboard_xl_native(tmp_path: Path) -> None:
    out_dir = tmp_path / "dash_build"
    proc = _run_xlc("build", str(DASHBOARD_XL), "--out", str(out_dir), "--json")
    assert proc.returncode == 0, f"xlc build failed:\n{proc.stderr}"

    report = json.loads(proc.stdout)
    c_path = Path(report["c_path"])
    lib_path = Path(report["lib_path"])
    wrapper_path = Path(report["wrapper_path"])

    assert report["used_external_c"] is False
    assert c_path.is_file()
    assert lib_path.is_file()
    assert wrapper_path.is_file()
    assert wrapper_path.name == "dashboard_xl.py"

    mod = _load_generated_module(wrapper_path, "test_gen_dashboard_xl")
    assert set(mod.KERNELS) == {
        "xl_scope_dsp",
        "xl_heatmap_rank",
        "xl_layout_cull",
        "xl_xvm_pick_victim",
    }
    assert mod.XL_SCOPE_LEN == 128
    assert math.isclose(mod.XL_HEATMAP_KB_WEIGHT, 0.125, rel_tol=1e-6)

    # 1. xl_scope_dsp with plain Python lists (verifies write-back)
    samples = [1.0, 3.0, 2.0, 6.0]
    ema_out = [0.0] * 4
    vel_out = [0.0] * 4
    peak_vel = mod.xl_scope_dsp(samples, 4, 0.5, ema_out, vel_out)
    assert math.isclose(peak_vel, 4.0, rel_tol=1e-6)
    assert math.isclose(ema_out[0], 1.0, rel_tol=1e-6)
    assert math.isclose(ema_out[1], 2.0, rel_tol=1e-6)
    assert math.isclose(ema_out[2], 2.0, rel_tol=1e-6)
    assert math.isclose(ema_out[3], 4.0, rel_tol=1e-6)
    assert [round(v, 5) for v in vel_out] == [0.0, 2.0, -1.0, 4.0]

    # 1b. xl_scope_dsp with zero-copy ctypes arrays
    c_samples = (ctypes.c_float * 3)(10.0, 10.0, 15.0)
    c_ema = (ctypes.c_float * 3)()
    c_vel = (ctypes.c_float * 3)()
    peak2 = mod.xl_scope_dsp(c_samples, 3, 0.5, c_ema, c_vel)
    assert math.isclose(peak2, 5.0, rel_tol=1e-6)
    assert math.isclose(c_ema[2], 12.5, rel_tol=1e-6)

    # 2. xl_heatmap_rank
    counts = [1, 1, 1, 1, 1, 100]
    bytes_kb = [0.0, 0.0, 0.0, 0.0, 0.0, 80.0]
    scores = [0.0] * 6
    weights = [0.0] * 6
    flags = [0] * 6
    anom_count = mod.xl_heatmap_rank(counts, bytes_kb, 6, 1.5, scores, weights, flags)
    assert anom_count == 1
    assert flags == [0, 0, 0, 0, 0, 1]
    assert math.isclose(scores[5], 110.0, rel_tol=1e-5)
    assert math.isclose(weights[5], 1.0, rel_tol=1e-5)

    # 3. xl_layout_cull (including inverted item interval and exact boundary touch)
    starts = [0.0, 10.0, 25.0, 50.0, 35.0]
    ends = [5.0, 20.0, 30.0, 60.0, 15.0]  # item 4 is inverted [15, 35]
    vis_flags = [0] * 5
    vis_indices = [0] * 5
    vis_count = mod.xl_layout_cull(starts, ends, 5, 20.0, 40.0, vis_flags, vis_indices)
    assert vis_count == 3
    assert vis_flags == [0, 1, 1, 0, 1]
    assert vis_indices[:vis_count] == [1, 2, 4]

    # 4. xl_xvm_pick_victim
    ages = [10.0, 20.0, 5.0]
    raw_kb = [100.0, 100.0, 100.0]
    hits = [0, 0, 0]
    pinned = [0, 1, 0]  # page 1 has highest score but is pinned
    v_scores = [0.0] * 3
    victim = mod.xl_xvm_pick_victim(ages, raw_kb, hits, pinned, 3, v_scores)
    assert victim == 0
    assert math.isclose(v_scores[1], 2000.0, rel_tol=1e-5)
    assert mod.xl_xvm_pick_victim(ages, raw_kb, hits, [1, 1, 1], 3, v_scores) == -1


def test_synthetic_kernel_syntax_and_inline_c(tmp_path: Path) -> None:
    xl_file = tmp_path / "vec_ops.xl"
    xl_file.write_text(
        """
// Synthetic .xl kernel using `kernel` keyword, `const`/`mut` qualifiers,
// native XL body AND an inline C99 kernel.

kernel saxpy_count(a: const f32[N], b: mut f32[N], alpha: f32, n: i32) -> i32 {
  let pos_count: i32 = 0
  for i in 0..n {
    let v: f32 = alpha * a[i] + b[i]
    b[i] = v
    if v > 0.0 {
      pos_count += 1
    }
  }
  return pos_count
}

kernel xor_checksum(data: const u8[N], n: usize) -> u32 c_inline {
  uint32_t acc = 0u;
  for (size_t i = 0; i < n; ++i) {
    acc = (acc * 33u) ^ (uint32_t)data[i];
  }
  return acc;
}
""".strip()
        + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "vec_ops_out"
    proc = _run_xlc("build", str(xl_file), "--out", str(out_dir), "--json")
    assert proc.returncode == 0, f"xlc build failed:\n{proc.stderr}"

    report = json.loads(proc.stdout)
    wrapper_path = Path(report["wrapper_path"])
    assert wrapper_path.name == "vec_ops_xl.py"
    assert Path(report["lib_path"]).is_file()

    mod = _load_generated_module(wrapper_path, "test_gen_vec_ops_xl")
    assert mod.KERNELS == ["saxpy_count", "xor_checksum"]

    a = [1.0, -4.0, 2.5, 0.0]
    b = [0.5, 2.0, -1.0, -0.1]
    pos = mod.saxpy_count(a, b, 2.0, 4)
    # b becomes [2.5, -6.0, 4.0, -0.1] -> 2 positive entries
    assert pos == 2
    assert [round(x, 5) for x in b] == [2.5, -6.0, 4.0, -0.1]

    payload = [10, 20, 30, 40]
    expected_ck = 0
    for byte in payload:
        expected_ck = ((expected_ck * 33) ^ byte) & 0xFFFFFFFF
    assert mod.xor_checksum(payload, len(payload)) == expected_ck


def test_bodyless_kernel_links_matching_c_lowering(tmp_path: Path) -> None:
    xl_file = tmp_path / "extern_add.xl"
    c_file = tmp_path / "extern_add.c"

    xl_file.write_text(
        "kernel vec_add_i32(a: const i32[N], b: const i32[N], out: mut i32[N], n: i32) -> i32;\n",
        encoding="utf-8",
    )
    c_file.write_text(
        """
#include <stdint.h>

#if defined(_WIN32)
#define XL_API __declspec(dllexport)
#else
#define XL_API __attribute__((visibility("default")))
#endif

XL_API int32_t vec_add_i32(const int32_t *a, const int32_t *b, int32_t *out, int32_t n) {
    int32_t total = 0;
    for (int32_t i = 0; i < n; ++i) {
        out[i] = a[i] + b[i];
        total += out[i];
    }
    return total;
}
""".strip()
        + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "extern_out"
    proc = _run_xlc("build", str(xl_file), "--out", str(out_dir), "--json")
    assert proc.returncode == 0, f"xlc build failed:\n{proc.stderr}"

    report = json.loads(proc.stdout)
    assert report["used_external_c"] is True
    wrapper_path = Path(report["wrapper_path"])
    assert wrapper_path.name == "extern_add_xl.py"

    mod = _load_generated_module(wrapper_path, "test_gen_extern_add_xl")
    out = [0, 0, 0, 0]
    total = mod.vec_add_i32([1, 2, 3, 4], [10, 20, 30, 40], out, 4)
    assert out == [11, 22, 33, 44]
    assert total == 110


def test_build_and_execute_bf16_kernel_xl(tmp_path: Path) -> None:
    out_dir = tmp_path / "bf16_out"
    proc = _run_xlc("build", str(BF16_XL), "--out", str(out_dir), "--json")
    assert proc.returncode == 0, f"xlc build failed:\n{proc.stderr}"

    report = json.loads(proc.stdout)
    wrapper_path = Path(report["wrapper_path"])
    assert wrapper_path.name == "xl_bf16_kernel_xl.py"

    mod = _load_generated_module(wrapper_path, "test_gen_bf16_xl")
    assert mod.KERNELS == ["bf16_tile_gemv"]
    assert mod.XL_ROWS == 256
    assert mod.XL_COLS == 1024
    assert mod.XL_TILE == 256 * 1024

    # BF16 representation of 1.0f is upper 16 bits of IEEE-754 0x3F800000 -> 0x3F80
    bf16_one = struct.unpack("<I", struct.pack("<f", 1.0))[0] >> 16
    w_bf16 = (ctypes.c_uint16 * mod.XL_TILE)(*([bf16_one] * mod.XL_TILE))
    x = (ctypes.c_float * mod.XL_COLS)(*([0.5] * mod.XL_COLS))
    out = (ctypes.c_float * mod.XL_ROWS)()

    checksum = mod.bf16_tile_gemv(out, w_bf16, x)
    # Each row dot product = 1024 * (1.0 * 0.5) = 512.0
    assert math.isclose(out[0], 512.0, rel_tol=1e-6)
    assert math.isclose(out[255], 512.0, rel_tol=1e-6)
    # check = sum_{r=0..255} 512.0 * (r + 1) = 512.0 * (256 * 257 / 2)
    expected_check = 512.0 * (256 * 257 / 2)
    assert math.isclose(checksum, expected_check, rel_tol=1e-9)


def test_error_handling(tmp_path: Path) -> None:
    bad_xl = tmp_path / "broken.xl"
    bad_xl.write_text("kernel broken(a: unknown_t[4]) -> i32 { return 0 }\n", encoding="utf-8")
    proc = _run_xlc("build", str(bad_xl), "--out", str(tmp_path / "out_bad"))
    assert proc.returncode != 0
    assert "Unknown parameter type" in proc.stderr

    missing_c_xl = tmp_path / "no_c.xl"
    missing_c_xl.write_text("kernel orphan(x: const f32[4]) -> f32;\n", encoding="utf-8")
    proc2 = _run_xlc("build", str(missing_c_xl), "--out", str(tmp_path / "out_orphan"))
    assert proc2.returncode != 0
    assert "no matching .c lowering" in proc2.stderr
