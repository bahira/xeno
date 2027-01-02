"""Stdlib-safe runtime hardware, CUDA, memory, and precision detection for XENO-FRONTIER.

Never fabricates GPU capabilities: when no CUDA device is present at runtime,
reports ``status="cpu_only"`` and ``cuda_benchmarks_status="unverified_no_gpu"``.
"""
from __future__ import annotations

import importlib.metadata
import os
import platform
import resource
import shutil
import sys
from pathlib import Path
from typing import Any

from . import __version__ as _frontier_version


def _read_cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        try:
            for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name") and ":" in line:
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine() or "unknown"


def _read_total_ram_mb() -> float:
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    kb = float(line.split()[1])
                    return round(kb / 1024.0, 2)
        except (OSError, ValueError, IndexError):
            pass
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return round((pages * page_size) / (1024.0 * 1024.0), 2)
    except (AttributeError, ValueError, OSError):
        pass
    return 0.0


def _pkg_version(dist_name: str) -> str | None:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None
    except Exception:
        return None


def collect_software_versions() -> dict[str, str | None]:
    """Return installed versions of key runtime dependencies without importing heavy libs."""
    return {
        "python": platform.python_version(),
        "xeno_frontier": _frontier_version,
        "torch": _pkg_version("torch"),
        "transformers": _pkg_version("transformers"),
        "peft": _pkg_version("peft"),
        "datasets": _pkg_version("datasets"),
        "accelerate": _pkg_version("accelerate"),
        "safetensors": _pkg_version("safetensors"),
        "numpy": _pkg_version("numpy"),
        "cryptography": _pkg_version("cryptography"),
        "pyyaml": _pkg_version("PyYAML"),
    }


def detect_cuda_runtime() -> dict[str, Any]:
    """Probe CUDA availability honestly via torch, nvcc, and nvidia-smi."""
    nvcc_path = shutil.which("nvcc")
    nvidia_smi_path = shutil.which("nvidia-smi")

    torch_installed = False
    cuda_available = False
    torch_cuda_version: str | None = None
    device_count = 0
    device_name: str | None = None
    compute_capability: str | None = None
    sm_arch: str | None = None
    total_vram_mb = 0.0
    bf16_supported = False
    fp16_supported = False

    try:
        import torch

        torch_installed = True
        torch_cuda_version = getattr(torch.version, "cuda", None)
        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            device_count = int(torch.cuda.device_count())
            props = torch.cuda.get_device_properties(0)
            device_name = str(props.name)
            major, minor = int(props.major), int(props.minor)
            compute_capability = f"{major}.{minor}"
            sm_arch = f"sm_{major}{minor}"
            total_vram_mb = round(float(props.total_memory) / (1024.0 * 1024.0), 2)
            bf16_fn = getattr(torch.cuda, "is_bf16_supported", None)
            bf16_supported = bool(bf16_fn()) if callable(bf16_fn) else False
            fp16_supported = (major, minor) >= (7, 0)
    except ImportError:
        pass

    if cuda_available:
        status = "cuda_ready"
        bench_status = "cuda_available"
    else:
        status = "cpu_only"
        bench_status = "unverified_no_gpu"

    return {
        "status": status,
        "cuda_available": cuda_available,
        "cuda_benchmarks_status": bench_status,
        "torch_installed": torch_installed,
        "torch_cuda_version": torch_cuda_version,
        "nvcc_available": nvcc_path is not None,
        "nvcc_path": nvcc_path,
        "nvidia_smi_available": nvidia_smi_path is not None,
        "device_count": device_count,
        "device_name": device_name,
        "compute_capability": compute_capability,
        "sm_arch": sm_arch,
        "total_vram_mb": total_vram_mb,
        "bf16_supported": bf16_supported,
        "fp16_supported": fp16_supported,
    }


def detect_hardware() -> dict[str, Any]:
    """Return full host hardware summary including runtime CUDA probe."""
    return {
        "os": platform.system(),
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "cpu_model": _read_cpu_model(),
        "cpu_count": os.cpu_count() or 1,
        "total_ram_mb": _read_total_ram_mb(),
        "cuda": detect_cuda_runtime(),
    }


def measure_memory_mb() -> dict[str, float]:
    """Measure live process RSS RAM and (if CUDA is active) GPU VRAM in MiB."""
    rss_mb = 0.0
    status_path = Path("/proc/self/status")
    if status_path.is_file():
        try:
            for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("VmRSS:"):
                    rss_mb = round(float(line.split()[1]) / 1024.0, 2)
                    break
        except (OSError, ValueError, IndexError):
            rss_mb = 0.0
    if rss_mb == 0.0:
        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux reports KiB, macOS reports bytes.
        divisor = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
        rss_mb = round(float(usage) / divisor, 2)

    vram_alloc_mb = 0.0
    vram_peak_mb = 0.0
    try:
        import torch

        if torch.cuda.is_available():
            vram_alloc_mb = round(float(torch.cuda.memory_allocated()) / (1024.0 * 1024.0), 2)
            vram_peak_mb = round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)
    except ImportError:
        pass

    return {
        "ram_rss_mb": rss_mb,
        "vram_allocated_mb": vram_alloc_mb,
        "vram_peak_mb": vram_peak_mb,
    }


def select_precision(
    precision: str = "auto",
    *,
    bf16_flag: bool = True,
    fp16_flag: bool = False,
    has_cuda: bool = False,
    bf16_supported: bool = False,
    fp16_supported: bool = False,
) -> dict[str, Any]:
    """Resolve effective training/eval precision safely across CPU, T4 (sm_75), and Ampere+."""
    mode = (precision or "auto").lower().strip()
    if mode not in {"auto", "bf16", "fp16", "fp32"}:
        raise ValueError(f"unsupported precision mode: {precision!r}")

    if mode == "fp32":
        return {"mode": "fp32", "bf16": False, "fp16": False, "torch_dtype_name": "float32"}

    if mode == "bf16":
        if has_cuda and not bf16_supported:
            raise ValueError("bf16 requested on CUDA device that does not report BF16 support")
        return {"mode": "bf16", "bf16": has_cuda, "fp16": False, "torch_dtype_name": "bfloat16"}

    if mode == "fp16":
        if not has_cuda:
            return {
                "mode": "fp32",
                "bf16": False,
                "fp16": False,
                "torch_dtype_name": "float32",
                "fallback_reason": "fp16 AMP training requires CUDA; fell back to fp32 on CPU",
            }
        return {"mode": "fp16", "bf16": False, "fp16": True, "torch_dtype_name": "float16"}

    # Auto mode
    if not has_cuda:
        return {"mode": "fp32", "bf16": False, "fp16": False, "torch_dtype_name": "float32"}
    if bf16_flag and bf16_supported:
        return {"mode": "bf16", "bf16": True, "fp16": False, "torch_dtype_name": "bfloat16"}
    if fp16_flag or fp16_supported or not bf16_supported:
        # Tesla T4 (sm_75) hits this branch cleanly.
        return {"mode": "fp16", "bf16": False, "fp16": True, "torch_dtype_name": "float16"}
    return {"mode": "fp32", "bf16": False, "fp16": False, "torch_dtype_name": "float32"}
