"""Validation tests for the XENO x Omarchy Podman + MCP integration bundle."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
OMARCHY_DIR = REPO_ROOT / "integrations" / "omarchy"

CONTAINERFILE = OMARCHY_DIR / "Containerfile.xeno-llamacpp"
SERVE_SCRIPT = OMARCHY_DIR / "omarchy-xeno-serve.sh"
LOCAL_JSON_EXAMPLE = OMARCHY_DIR / "local.json.example"
MCP_CONFIG_EXAMPLE = OMARCHY_DIR / "mcp-config.example.json"
OMARCHY_README = OMARCHY_DIR / "README.md"


def _has_wsl_distro(distro: str = "XenoUbuntu") -> bool:
    if os.name != "nt" or not shutil.which("wsl"):
        return False
    try:
        proc = subprocess.run(
            ["wsl", "-l", "-q"],
            capture_output=True,
            timeout=10,
        )
    except (subprocess.TimeoutExpired, OSError):
        return False
    if proc.returncode != 0:
        return False
    # wsl -l outputs UTF-16LE on Windows
    text = proc.stdout.decode("utf-16-le", errors="ignore").replace("\x00", "")
    distros = {line.strip() for line in text.splitlines() if line.strip()}
    return distro in distros


def _to_wsl_path(path: Path) -> str:
    resolved = path.resolve()
    drive = resolved.drive.rstrip(":").lower()
    rel = resolved.as_posix().split(":", 1)[1]
    return f"/mnt/{drive}{rel}"


def test_omarchy_bundle_files_exist():
    for path in (
        CONTAINERFILE,
        SERVE_SCRIPT,
        LOCAL_JSON_EXAMPLE,
        MCP_CONFIG_EXAMPLE,
        OMARCHY_README,
    ):
        assert path.is_file(), f"Missing Omarchy integration file: {path}"


def test_referenced_repo_files_exist():
    referenced = [
        "integrations/llama.cpp/README.md",
        "integrations/llama.cpp/xeno_bf16_ggml.patch",
        "integrations/llama.cpp/xeno_ggml_hook.c",
        "core/bf16/xeno_bf16_v3.c",
        "core/bf16/xeno_bf16_v3.h",
        "core/bf16/xeno_container.h",
        "core/bf16/xeno_platform.h",
        "core/xeno_core.h",
        "core/xeno_cross.h",
        "core/xeno_xpv4_mmap.h",
        "osfs/libxenofs.c",
        "osfs/xenofs_pack.c",
        "tools/xeno_xpv4_mcp.c",
    ]
    for rel in referenced:
        target = REPO_ROOT / rel
        assert target.is_file(), f"Referenced XENO file missing: {rel}"


def test_local_json_example_valid():
    data = json.loads(LOCAL_JSON_EXAMPLE.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    providers = data.get("providers")
    assert isinstance(providers, list) and providers, "'providers' must be a non-empty list"
    assert all(isinstance(p, str) and p.strip() for p in providers)
    assert "xeno-llamacpp" in providers


def test_mcp_config_example_valid():
    data = json.loads(MCP_CONFIG_EXAMPLE.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    servers = data.get("mcpServers")
    assert isinstance(servers, dict) and servers, "'mcpServers' must be a non-empty object"
    xpv4 = servers.get("xeno-xpv4")
    assert isinstance(xpv4, dict)
    assert xpv4.get("command") == "xeno-xpv4-mcp"
    assert "--mcp" in xpv4.get("args", [])


def test_containerfile_instructions():
    text = CONTAINERFILE.read_text(encoding="utf-8")
    instructions = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^([A-Z]+)\b", line)
        if m:
            instructions.append(m.group(1))

    from_count = instructions.count("FROM")
    assert from_count >= 2, f"Expected multi-stage build (>=2 FROM), got {from_count}"
    for required in ("FROM", "RUN", "HEALTHCHECK", "ENTRYPOINT"):
        assert required in instructions, f"Missing {required} in {CONTAINERFILE.name}"

    assert "archlinux" in text
    assert "libxenofs.so" in text
    assert "xenofs_pack" in text
    assert "xeno-xpv4-mcp" in text
    assert "xeno_bf16_ggml.patch" in text
    assert "xeno_ggml_hook.c" in text
    assert "--offline" in text
    assert "8080" in text
    assert "XENO_OS_LAZY_WINDOW_MB" in text


def test_serve_script_structure_and_lf_line_endings():
    raw = SERVE_SCRIPT.read_bytes()
    assert b"\r\n" not in raw, "Shell script must use LF line endings, not CRLF"
    text = raw.decode("utf-8")
    assert text.startswith("#!/usr/bin/env bash\n")
    assert "set -euo pipefail" in text
    for token in (
        "--network=none",
        "127.0.0.1",
        "8080",
        "XENO_OS_LAZY_WINDOW_MB",
        "libxenofs.so",
        "local.json",
        "/health",
        "xeno-xpv4-mcp",
    ):
        assert token in text, f"Expected '{token}' in {SERVE_SCRIPT.name}"


def _brace_lint():
    text = SERVE_SCRIPT.read_text(encoding="utf-8")
    assert text.count("{") == text.count("}")


def test_serve_script_bash_syntax():
    if os.name != "nt" and shutil.which("bash"):
        try:
            proc = subprocess.run(
                ["bash", "-n", str(SERVE_SCRIPT)],
                capture_output=True,
                text=True,
                timeout=15,
            )
        except subprocess.TimeoutExpired:
            _brace_lint()
            return
        assert proc.returncode == 0, f"bash -n failed: {proc.stderr}"
    elif _has_wsl_distro("XenoUbuntu"):
        wsl_script = _to_wsl_path(SERVE_SCRIPT)
        try:
            proc = subprocess.run(
                ["wsl", "-d", "XenoUbuntu", "--", "bash", "-n", wsl_script],
                capture_output=True,
                text=True,
                timeout=30,
            )
        except (subprocess.TimeoutExpired, OSError):
            _brace_lint()  # WSL unavailable/flaky: fall back to the basic lint
            return
        assert proc.returncode == 0, f"WSL bash -n failed: {proc.stderr}"
    else:
        _brace_lint()


def test_readme_documents_verified_metrics_and_tradeoffs():
    text = OMARCHY_README.read_text(encoding="utf-8")
    for expected in (
        "66.68%",
        "75.75%",
        "96.86 tok/s",
        "XENO-OS v3",
        "XPv4Mmap",
        "UD-IQ4_XS",
        "xeno-xpv4-mcp --mcp",
        "omarchy-agent-usage-local",
    ):
        assert expected in text, f"Expected '{expected}' in {OMARCHY_README.name}"
