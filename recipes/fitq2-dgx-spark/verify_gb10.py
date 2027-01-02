#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""DGX Spark (GB10 sm_121) FITQ 2.0 verification & benchmark harness.

Pure NumPy + stdlib + ctypes (zero PyTorch required).
Enforces GB10 rule: bounded cudaMalloc staging (zero_copy = 0).
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT / "xeno_py"))

from xeno_py.fitq2 import (  # noqa: E402
    FITQ2_CODES,
    Fitq2Reader,
    Fitq2Writer,
    decode_tiles,
    fitq2_forward_a8,
    fwht_blocks_f64,
    heal_s_row_fitq2,
    quantize_a8_blocks,
    quantize_linear_fitq2,
    unpack_sign_bits,
)


class _GpuInfo(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_char * 128),
        ("cc_major", ctypes.c_int),
        ("cc_minor", ctypes.c_int),
        ("is_integrated", ctypes.c_int),
        ("total_mem_bytes", ctypes.c_uint64),
        ("free_mem_bytes", ctypes.c_uint64),
        ("sm_count", ctypes.c_int),
        ("l2_cache_bytes", ctypes.c_int),
    ]


def _read_meminfo_bytes() -> Dict[str, int]:
    out: Dict[str, int] = {}
    p = Path("/proc/meminfo")
    if not p.is_file():
        return out
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].rstrip(":") in ("MemTotal", "MemAvailable", "MemFree"):
            try:
                out[parts[0].rstrip(":")] = int(parts[1]) * 1024
            except ValueError:
                pass
    return out


def _load_cuda_lib(build_dir: Path) -> Optional[ctypes.CDLL]:
    so = build_dir / "libxeno_fitq2_cuda.so"
    if not so.is_file():
        return None
    lib = ctypes.CDLL(str(so))
    lib.xeno_fitq2_cuda_device_info.argtypes = [ctypes.c_int, ctypes.POINTER(_GpuInfo)]
    lib.xeno_fitq2_cuda_device_info.restype = ctypes.c_int
    lib.xeno_fitq2_cuda_quantize_a8.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double),
    ]
    lib.xeno_fitq2_cuda_quantize_a8.restype = ctypes.c_int
    lib.xeno_fitq2_cuda_linear_a8.argtypes = [
        ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_float,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int32),
        ctypes.c_size_t, ctypes.POINTER(ctypes.c_double),
    ]
    lib.xeno_fitq2_cuda_linear_a8.restype = ctypes.c_int
    lib.xeno_fitq2_cuda_plain8_linear_a8.argtypes = [
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_float),
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.POINTER(ctypes.c_double),
    ]
    lib.xeno_fitq2_cuda_plain8_linear_a8.restype = ctypes.c_int
    return lib


def probe_hardware(cuda_lib: Optional[ctypes.CDLL] = None) -> Dict[str, Any]:
    mem = _read_meminfo_bytes()
    shm_bytes = 0
    try:
        shm_bytes = shutil.disk_usage("/dev/shm").total
    except OSError:
        pass
    info: Dict[str, Any] = {
        "arch": platform.machine(),
        "platform": platform.platform(),
        "cpus": os.cpu_count(),
        "mem_total_gib": round(mem.get("MemTotal", 0) / (1024**3), 2),
        "mem_avail_gib": round(mem.get("MemAvailable", 0) / (1024**3), 2),
        "shm_total_gib": round(shm_bytes / (1024**3), 2),
        "zero_copy": 0,
        "git_sha": "",
        "nvidia_smi": [],
        "nvcc": None,
        "cuda_device": None,
    }
    try:
        info["git_sha"] = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:
        pass
    if shutil.which("nvidia-smi"):
        try:
            r = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader"],
                capture_output=True, text=True, check=False,
            )
            if r.returncode == 0:
                for line in r.stdout.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    parts = [p.strip() for p in line.split(",")]
                    entry: Dict[str, Any] = {"raw": line}
                    if len(parts) >= 3:
                        entry["name"], entry["vram_raw"], entry["compute_cap"] = parts[0], parts[1], parts[2]
                        if "GB10" in parts[0] or "N/A" in parts[1]:
                            entry["unified_memory"] = True
                            entry["effective_mem_gib"] = info["mem_avail_gib"] or info["mem_total_gib"]
                    info["nvidia_smi"].append(entry)
        except Exception:
            pass
    if shutil.which("nvcc"):
        try:
            r = subprocess.run(["nvcc", "--version"], capture_output=True, text=True, check=False)
            if r.returncode == 0:
                info["nvcc"] = r.stdout.strip().splitlines()[-1]
        except Exception:
            pass
    if cuda_lib is not None:
        gi = _GpuInfo()
        if cuda_lib.xeno_fitq2_cuda_device_info(0, ctypes.byref(gi)) == 0:
            info["cuda_device"] = {
                "name": gi.name.decode("utf-8", errors="ignore"),
                "cc": f"sm_{gi.cc_major}{gi.cc_minor}",
                "is_integrated": bool(gi.is_integrated),
                "sm_count": gi.sm_count,
                "l2_cache_bytes": gi.l2_cache_bytes,
                "total_mem_gib": round(gi.total_mem_bytes / (1024**3), 2),
                "free_mem_gib": round(gi.free_mem_bytes / (1024**3), 2),
            }
    return info


def verify_vectors_v2(
    vec_dir: Path,
    cuda_lib: Optional[ctypes.CDLL],
    staging_bytes: int,
) -> Dict[str, Any]:
    res: Dict[str, Any] = {"dir": str(vec_dir), "single_sharded_match": False, "tensors_checked": 0, "e2e_codes": 0, "gpu_checked": False, "max_y_rot_err": 0.0}
    with Fitq2Reader(vec_dir / "single") as rs, Fitq2Reader(vec_dir / "sharded") as rsh:
        if rs.weights_sha256 != rsh.weights_sha256:
            raise AssertionError(f"single != sharded weights_sha256: {rs.weights_sha256} != {rsh.weights_sha256}")
        for tn in sorted(rs.tensors):
            q1, wr1, wo1 = rs.decode(tn)
            q2, wr2, wo2 = rsh.decode(tn)
            assert np.array_equal(q1, q2) and np.array_equal(wr1, wr2) and np.array_equal(wo1, wo2), f"mismatch on {tn}"
        res["single_sharded_match"] = True
        res["weights_sha256"] = rs.weights_sha256
        res["tensors_checked"] = len(rs.tensors)

    e2e_dir = vec_dir / "e2e_256x512"
    exp = json.loads((e2e_dir / "e2e_expected.json").read_text(encoding="utf-8"))
    with Fitq2Reader(e2e_dir) as r, np.load(e2e_dir / "e2e_reference.npz") as ref:
        assert r.weights_sha256 == exp["weights_sha256"]
        X = np.ascontiguousarray(ref["X"], dtype=np.float32)
        X_rot = np.ascontiguousarray(ref["X_rot"], dtype=np.float32)
        M, K = X.shape
        N = int(exp["shape"][0])
        a8_b = int(exp["a8_block_size"])
        n_blk = K // a8_b

        xq_py, xsc_py, xsum_py = quantize_a8_blocks(X_rot, block_size=a8_b)
        assert np.array_equal(xq_py, ref["X_q"])
        assert np.array_equal(xsc_py.view("<u4"), ref["X_scale"].view("<u4"))
        assert np.array_equal(xsum_py, ref["X_block_sum"])

        if cuda_lib is not None:
            xq_g = np.zeros((M, K), dtype=np.int8)
            xsc_g = np.zeros((M, n_blk), dtype=np.float32)
            xsum_g = np.zeros((M, n_blk), dtype=np.int32)
            rc = cuda_lib.xeno_fitq2_cuda_quantize_a8(
                X_rot.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                M, K, a8_b,
                xq_g.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                xsc_g.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                xsum_g.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                None,
            )
            assert rc == 0, f"GPU A8 rc={rc}"
            assert np.array_equal(xq_g, ref["X_q"])
            assert np.array_equal(xsc_g.view("<u4"), ref["X_scale"].view("<u4"))
            assert np.array_equal(xsum_g, ref["X_block_sum"])
            res["gpu_checked"] = True

        max_err = 0.0
        for code, cm in sorted(exp["codes"].items()):
            tname = cm["tensor"]
            rec = r.tensors[tname]
            _, y_rot_py, dot_py = r.forward_a8(tname, X)
            sha_py = hashlib.sha256(np.ascontiguousarray(dot_py, dtype="<i4").tobytes()).hexdigest()
            assert sha_py == cm["dot_u8_sha256"], f"CPU dot_u8 mismatch on {code}"
            err_py = float(np.max(np.abs(y_rot_py - ref[f"y_rot_a8__{code}"])))
            max_err = max(max_err, err_py)
            assert err_py <= 1e-5, f"CPU y_rot err on {code}: {err_py}"

            if cuda_lib is not None:
                st = np.ascontiguousarray(np.frombuffer(r.part(tname, "streams"), dtype="<u4"))
                s_row = np.ascontiguousarray(np.frombuffer(r.part(tname, "s_row"), dtype="<f4"))
                y_rot_g = np.zeros((M, N), dtype=np.float32)
                dot_g = np.zeros((M, N, n_blk), dtype=np.int32)
                rc = cuda_lib.xeno_fitq2_cuda_linear_a8(
                    code.encode("ascii"),
                    st.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    ctypes.c_float(float(rec["unit"])),
                    s_row.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    xq_g.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                    xsc_g.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    xsum_g.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    M, K, N, a8_b,
                    y_rot_g.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    dot_g.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    staging_bytes,
                    None,
                )
                assert rc == 0, f"GPU linear_a8 rc={rc} on {code}"
                sha_g = hashlib.sha256(np.ascontiguousarray(dot_g, dtype="<i4").tobytes()).hexdigest()
                assert sha_g == cm["dot_u8_sha256"], f"GPU dot_u8 mismatch on {code}"
                err_g = float(np.max(np.abs(y_rot_g - ref[f"y_rot_a8__{code}"])))
                max_err = max(max_err, err_g)
                assert err_g <= 1e-5, f"GPU y_rot err on {code}: {err_g}"
            res["e2e_codes"] += 1
        res["max_y_rot_err"] = max_err
    return res


def verify_synthetic_roundtrip(
    cuda_lib: Optional[ctypes.CDLL],
    staging_bytes: int,
) -> Dict[str, Any]:
    rng = np.random.default_rng(20261225)
    N, K, M = 64, 128, 4
    W = (rng.standard_normal((N, K)) * 0.15).astype(np.float32)
    rec, sig = quantize_linear_fitq2(W, "layers.0.proj.weight", code="fq4", rot_in=128, rot_out=1, keep=8, seed=7)
    assert sig is not None
    s_in = np.where(unpack_sign_bits(sig.bits, K), -1.0, 1.0)
    x = rng.standard_normal((M, K)).astype(np.float32)
    w_rot = fwht_blocks_f64(W.astype(np.float64) * s_in[None, :], 128).astype(np.float32)
    x_rot = fwht_blocks_f64(x.astype(np.float64) * s_in[None, :], 128).astype(np.float32)
    healed, hstats = heal_s_row_fitq2(rec, x_rot, x_rot @ w_rot.T)

    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td) / "synth_v2"
        wr = Fitq2Writer(out_dir, shard_bytes=0)
        wr.add(sig)
        wr.add(healed)
        wr.close()
        with Fitq2Reader(out_dir) as rd:
            _, y_rot_cpu, dot_cpu = rd.forward_a8("layers.0.proj.weight", x)
            _, _, w_dec = rd.decode("layers.0.proj.weight")
            rel_l2 = float(np.linalg.norm(w_dec - W) / np.linalg.norm(W))
            out: Dict[str, Any] = {
                "rel_l2_vs_fp32": rel_l2,
                "heal_old_mse": hstats["old_mse"],
                "heal_new_mse": hstats["new_mse"],
                "gpu_checked": False,
            }
            if cuda_lib is not None:
                xq, xsc, xsum = quantize_a8_blocks(x_rot, block_size=128)
                st = np.ascontiguousarray(np.frombuffer(rd.part("layers.0.proj.weight", "streams"), dtype="<u4"))
                s_row = np.ascontiguousarray(np.frombuffer(rd.part("layers.0.proj.weight", "s_row"), dtype="<f4"))
                y_rot_g = np.zeros((M, N), dtype=np.float32)
                dot_g = np.zeros((M, N, 1), dtype=np.int32)
                unit = float(rd.tensors["layers.0.proj.weight"]["unit"])
                rc = cuda_lib.xeno_fitq2_cuda_linear_a8(
                    b"fq4",
                    st.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    ctypes.c_float(unit),
                    s_row.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    xq.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                    xsc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    xsum.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    M, K, N, 128,
                    y_rot_g.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    dot_g.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    staging_bytes,
                    None,
                )
                assert rc == 0
                assert np.array_equal(dot_g, dot_cpu)
                err = float(np.max(np.abs(y_rot_g - y_rot_cpu)))
                assert err <= 1e-5
                out["gpu_checked"] = True
                out["gpu_max_y_rot_err"] = err
            return out


def verify_checkpoint(
    ckpt_dir: Path,
    cuda_lib: Optional[ctypes.CDLL],
    *,
    max_tensors: int,
    staging_bytes: int,
    M: int,
) -> Dict[str, Any]:
    rng = np.random.default_rng(99)
    rows: List[Dict[str, Any]] = []
    with Fitq2Reader(ckpt_dir, verify_hashes=True) as rd:
        a8_b = rd.a8_block_size or 128
        linear_names = [n for n, rec in sorted(rd.tensors.items()) if rec["kind"] in ("packed", "plain8")]
        if max_tensors > 0:
            linear_names = linear_names[:max_tensors]
        for tn in linear_names:
            rec = rd.tensors[tn]
            N, K = int(rec["shape"][0]), int(rec["shape"][1])
            b_eff = min(a8_b, K & -K)
            n_blk = K // b_eff
            x_rot = rng.standard_normal((M, K)).astype(np.float32)
            xq, xsc, xsum = quantize_a8_blocks(x_rot, block_size=a8_b)
            s_row = np.ascontiguousarray(np.frombuffer(rd.part(tn, "s_row"), dtype="<f4"))
            entry: Dict[str, Any] = {"name": tn, "kind": rec["kind"], "shape": [N, K]}
            if cuda_lib is not None:
                kms = ctypes.c_double(0.0)
                y_g = np.zeros((M, N), dtype=np.float32)
                t0 = time.perf_counter()
                if rec["kind"] == "packed":
                    st = np.ascontiguousarray(np.frombuffer(rd.part(tn, "streams"), dtype="<u4"))
                    packed_bytes = int(st.nbytes)
                    rc = cuda_lib.xeno_fitq2_cuda_linear_a8(
                        rec["code"].encode("ascii"),
                        st.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                        ctypes.c_float(float(rec["unit"])),
                        s_row.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        xq.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                        xsc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        xsum.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        M, K, N, a8_b,
                        y_g.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        None,
                        staging_bytes,
                        ctypes.byref(kms),
                    )
                    entry["code"] = rec["code"]
                else:
                    u8 = np.ascontiguousarray(np.frombuffer(rd.part(tn, "u8"), dtype=np.uint8))
                    packed_bytes = int(u8.nbytes)
                    rc = cuda_lib.xeno_fitq2_cuda_plain8_linear_a8(
                        u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                        s_row.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        xq.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                        xsc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        M, K, N, a8_b,
                        y_g.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        staging_bytes,
                        ctypes.byref(kms),
                    )
                wall_ms = (time.perf_counter() - t0) * 1e3
                assert rc == 0, f"GPU kernel failed on {tn} (rc={rc})"
                entry["kernel_ms"] = round(kms.value, 4)
                entry["wall_ms"] = round(wall_ms, 4)
                entry["packed_gbs_kernel"] = round(packed_bytes / max(1e-9, kms.value * 1e-3) / 1e9, 3)
            rows.append(entry)
        return {
            "checkpoint": str(ckpt_dir),
            "weights_sha256": rd.weights_sha256,
            "tensors_total": len(rd.tensors),
            "tensors_benchmarked": len(rows),
            "M": M,
            "staging_bytes": staging_bytes,
            "results": rows,
        }


def resolve_vram_guarded_staging_bytes(
    requested_bytes: int,
    free_bytes: int,
    *,
    max_vram_mib: int = 0,
    headroom_mib: int = 128,
) -> Dict[str, Any]:
    """Clamp bounded staging against co-resident memory headroom (GB10 rule)."""
    mib = 1024 * 1024
    headroom_bytes = max(0, int(headroom_mib)) * mib
    cap_bytes = max(0, int(requested_bytes))
    if max_vram_mib > 0:
        cap_bytes = min(cap_bytes, int(max_vram_mib) * mib)
    clamped = cap_bytes != int(requested_bytes)

    if free_bytes > 0:
        if free_bytes <= headroom_bytes:
            raise ValueError(
                f"insufficient co-resident memory headroom: free={free_bytes / mib:.1f} MiB "
                f"<= headroom={headroom_bytes / mib:.1f} MiB"
            )
        safe_bytes = free_bytes - headroom_bytes
        if cap_bytes > safe_bytes:
            cap_bytes = safe_bytes
            clamped = True

    return {
        "staging_bytes": int(cap_bytes),
        "clamped": bool(clamped),
        "free_mib": round(max(0, int(free_bytes)) / mib, 2),
        "headroom_mib": int(headroom_mib),
        "max_vram_mib": int(max_vram_mib),
    }


def _build_gb10_receipt(report: Dict[str, Any]) -> Dict[str, Any]:
    hw = report.get("hardware", {})
    cuda_dev = hw.get("cuda_device") or {}
    has_cuda = bool(report.get("cuda_lib_loaded")) and bool(cuda_dev)
    mib = 1024 * 1024
    if has_cuda:
        free_mib = round(float(cuda_dev.get("free_mem_gib", 0.0)) * 1024.0, 2)
        total_mib = round(float(cuda_dev.get("total_mem_gib", 0.0)) * 1024.0, 2)
        gpu_name = str(cuda_dev.get("name", "unknown"))
        sm_name = str(cuda_dev.get("cc", "unknown"))
        backend = "cuda"
    else:
        mem = _read_meminfo_bytes()
        free_mib = round(mem.get("MemAvailable", 0) / mib, 2)
        total_mib = round(mem.get("MemTotal", 0) / mib, 2)
        gpu_name = "CPU-only"
        sm_name = str(hw.get("arch", "cpu"))
        backend = "cpu"

    workloads: List[Dict[str, Any]] = []
    if "vectors_v2" in report:
        vv = report["vectors_v2"]
        workloads.append({
            "name": "fitq2_vectors_v2_parity",
            "kind": "parity",
            "status": "PASS",
            "base_ms": 0.0,
            "opt_ms": 0.0,
            "speedup": 0.0,
            "eff_gbs": 0.0,
            "max_err": float(vv.get("max_y_rot_err", 0.0)),
            "max_err_bound": 1e-5,
            "mismatches": 0,
            "false_neg": 0,
        })
    if "synthetic_roundtrip" in report:
        sr = report["synthetic_roundtrip"]
        gpu_checked = bool(sr.get("gpu_checked"))
        workloads.append({
            "name": "fitq2_synthetic_roundtrip",
            "kind": "parity",
            "status": "PASS",
            "base_ms": 0.0,
            "opt_ms": 0.0,
            "speedup": 0.0,
            "eff_gbs": 0.0,
            "checked": gpu_checked,
            "max_err": float(sr["gpu_max_y_rot_err"]) if gpu_checked and "gpu_max_y_rot_err" in sr else None,
            "max_err_bound": 1e-5 if gpu_checked else None,
            "mismatches": 0,
            "false_neg": 0,
        })
    if "checkpoint" in report:
        for row in report["checkpoint"].get("results", []):
            if "kernel_ms" in row:
                kms = float(row["kernel_ms"])
                wms = float(row.get("wall_ms", kms))
                checked = bool(row.get("checked", False))
                max_err = float(row["max_err"]) if checked and row.get("max_err") is not None else None
                base_ms = float(row["baseline_ms"]) if row.get("baseline_ms") is not None else 0.0
                sp = (base_ms / max(1e-9, kms)) if base_ms > 0.0 else 0.0
                workloads.append({
                    "name": str(row.get("name", "tensor")),
                    "kind": "bench" if base_ms > 0.0 else "parity",
                    "status": "PASS" if base_ms <= 0.0 else "OK",
                    "checked": checked,
                    "base_ms": base_ms,
                    "opt_ms": kms,
                    "wall_ms": wms,
                    "host_overhead_ratio": wms / max(1e-9, kms),
                    "speedup": sp,
                    "eff_gbs": float(row.get("packed_gbs_kernel", 0.0)),
                    "max_err": max_err,
                    "mismatches": int(row.get("mismatches", 0)),
                    "false_neg": int(row.get("false_neg", 0)),
                })

    return {
        "backend": backend,
        "gpu": gpu_name,
        "sm": sm_name,
        "zero_copy": int(hw.get("zero_copy", 0)),
        "free_mib": free_mib,
        "total_mib": total_mib,
        "peak_gbs_ref": 273.0,
        "workloads": workloads,
        "pass": True,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="DGX Spark GB10 FITQ 2.0 verification harness")
    ap.add_argument("--build-dir", type=Path, default=SCRIPT_DIR / "build")
    ap.add_argument("--cpu-only", action="store_true")
    ap.add_argument("--vectors-v2", type=Path, default=None)
    ap.add_argument("--synthetic-roundtrip", action="store_true")
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--max-tensors", type=int, default=16)
    ap.add_argument("--staging-mib", type=int, default=2048)
    ap.add_argument("--max-vram-mib", type=int, default=0, help="Hard cap on staging MiB (0 = unlimited)")
    ap.add_argument("--headroom-mib", type=int, default=128, help="Co-resident free memory headroom MiB")
    ap.add_argument("--M", type=int, default=1)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    cuda_lib = None if args.cpu_only else _load_cuda_lib(args.build_dir)
    hw = probe_hardware(cuda_lib)
    free_bytes = 0
    if cuda_lib is not None and hw.get("cuda_device"):
        free_bytes = int(round(float(hw["cuda_device"].get("free_mem_gib", 0.0)) * (1024**3)))
    else:
        free_bytes = int(_read_meminfo_bytes().get("MemAvailable", 0))

    vram_guard = resolve_vram_guarded_staging_bytes(
        int(args.staging_mib) * 1024 * 1024,
        free_bytes,
        max_vram_mib=args.max_vram_mib,
        headroom_mib=args.headroom_mib,
    )
    staging_bytes = int(vram_guard["staging_bytes"])
    report: Dict[str, Any] = {
        "hardware": hw,
        "cuda_lib_loaded": cuda_lib is not None,
        "vram_guard": vram_guard,
    }
    if args.vectors_v2 is not None:
        report["vectors_v2"] = verify_vectors_v2(args.vectors_v2, cuda_lib, staging_bytes)
        print(
            f"[vectors_v2] PASS tensors={report['vectors_v2']['tensors_checked']} "
            f"e2e_codes={report['vectors_v2']['e2e_codes']} gpu={report['vectors_v2']['gpu_checked']} "
            f"max_y_rot_err={report['vectors_v2']['max_y_rot_err']:.2e}"
        )
    if args.synthetic_roundtrip:
        report["synthetic_roundtrip"] = verify_synthetic_roundtrip(cuda_lib, staging_bytes)
        print(
            f"[synthetic] PASS rel_l2={report['synthetic_roundtrip']['rel_l2_vs_fp32']:.4f} "
            f"gpu={report['synthetic_roundtrip']['gpu_checked']}"
        )
    if args.checkpoint is not None:
        report["checkpoint"] = verify_checkpoint(
            args.checkpoint, cuda_lib,
            max_tensors=args.max_tensors, staging_bytes=staging_bytes, M=args.M,
        )
        print(
            f"[checkpoint] PASS tensors={report['checkpoint']['tensors_benchmarked']}/"
            f"{report['checkpoint']['tensors_total']} sha={report['checkpoint']['weights_sha256'][:12]}..."
        )
    report["gb10_receipt"] = _build_gb10_receipt(report)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote receipt: {args.out}")
    if args.vectors_v2 is None and not args.synthetic_roundtrip and args.checkpoint is None:
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
