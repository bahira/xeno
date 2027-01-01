#!/usr/bin/env python3
"""DGX Spark GB10 host & cluster health gate (delta pswpout == 0, delta Xid == 0).

SPDX-License-Identifier: MIT
Clean-room stdlib-only health collector & fail-closed gate inspired by
WARMIND / Mia gb10_health.py.

Checks enforced strictly between `before` and `after` snapshots:
  - exact role set & host identity match
  - non-empty matching kernel boot_id
  - delta_pswpout == 0 (fails on missing, negative/reset, or > 0)
  - delta_xid == 0 (fails on unavailable Xid source, source switch, or any
    new Xid line appearing in `after`; tolerant to log rotation where older
    lines disappear from `after` without new Xids)

CLI:
  python3 recipes/fitq2-dgx-spark/gb10_health.py snapshot [--worker HOST] [--out FILE]
  python3 recipes/fitq2-dgx-spark/gb10_health.py check --before A.json --after B.json
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import socket
import subprocess
import sys
from typing import Any, Dict, List, Optional

_RE_XID = re.compile(r"NVRM:.*Xid\s*\((?:PCI:)?[^)]*\):\s*(\d+)")

_REMOTE_PROBE_PY = r"""
from datetime import datetime, timezone
import json, re, socket, subprocess
from pathlib import Path

re_xid = re.compile(r"NVRM:.*Xid\s*\((?:PCI:)?[^)]*\):\s*(\d+)")

def parse_kv_int(text, strip_colon=False):
    out = {}
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) < 2:
            continue
        k = parts[0][:-1] if (strip_colon and parts[0].endswith(":")) else parts[0]
        try:
            out[k] = int(parts[1])
        except ValueError:
            continue
    return out

def read_text(path):
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None

def collect_xid():
    for name, cmd in (("dmesg", ["dmesg"]), ("journalctl", ["journalctl", "-k", "--no-pager", "-b"])):
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
        except (OSError, subprocess.SubprocessError):
            continue
        if p.returncode == 0:
            lines = [ln.strip() for ln in p.stdout.splitlines() if re_xid.search(ln)]
            return name, lines
    kt = read_text("/var/log/kern.log")
    if kt is not None:
        lines = [ln.strip() for ln in kt.splitlines() if re_xid.search(ln)]
        return "kern.log", lines
    return "unavailable", []

vm_text = read_text("/proc/vmstat") or ""
mem_text = read_text("/proc/meminfo") or ""
boot_id = (read_text("/proc/sys/kernel/random/boot_id") or "").strip()
vmstat = parse_kv_int(vm_text, strip_colon=False)
meminfo = parse_kv_int(mem_text, strip_colon=True)
xid_source, xid_lines = collect_xid()
snap = {
    "role": "worker",
    "host": socket.gethostname(),
    "boot_id": boot_id,
    "pswpout": vmstat.get("pswpout"),
    "vmstat": {k: vmstat[k] for k in ("pswpin", "pswpout") if k in vmstat},
    "meminfo": {k: meminfo[k] for k in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree", "Shmem") if k in meminfo},
    "xid_source": xid_source,
    "xid_lines": xid_lines,
    "xid_count": len(xid_lines),
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
}
print(json.dumps(snap))
"""


def _is_strict_int(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, int)


def parse_vmstat(text: str) -> Dict[str, int]:
    """Parse /proc/vmstat text into {counter_name: int_value}."""
    out: Dict[str, int] = {}
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) < 2:
            continue
        try:
            out[parts[0]] = int(parts[1])
        except ValueError:
            continue
    return out


def parse_meminfo(text: str) -> Dict[str, int]:
    """Parse /proc/meminfo text into {field_name: int_kib_value}."""
    out: Dict[str, int] = {}
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) < 2:
            continue
        key = parts[0][:-1] if parts[0].endswith(":") else parts[0]
        try:
            out[key] = int(parts[1])
        except ValueError:
            continue
    return out


def parse_xid_lines(text: str) -> List[str]:
    """Return stripped lines matching NVIDIA NVRM Xid messages."""
    return [line.strip() for line in text.splitlines() if _RE_XID.search(line)]


def gb10_uma_hygiene_env() -> Dict[str, str]:
    """Return DGX Spark GB10 UMA allocator & conservative NCCL hygiene env vars."""
    return {
        "MALLOC_ARENA_MAX": "2",
        "MALLOC_MMAP_THRESHOLD_": "131072",
        "MALLOC_TRIM_THRESHOLD_": "131072",
        "NCCL_MAX_NCHANNELS": "4",
        "NCCL_BUFFSIZE": "2097152",
        "NCCL_PROTO": "Simple",
    }


def _read_optional_text(path: str) -> Optional[str]:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _collect_local_xid() -> tuple[str, List[str]]:
    for source, cmd in (
        ("dmesg", ["dmesg"]),
        ("journalctl", ["journalctl", "-k", "--no-pager", "-b"]),
    ):
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if proc.returncode == 0:
            return source, parse_xid_lines(proc.stdout)

    kern_text = _read_optional_text("/var/log/kern.log")
    if kern_text is not None:
        return "kern.log", parse_xid_lines(kern_text)

    return "unavailable", []


def capture_local_snapshot(role: str = "head") -> Dict[str, Any]:
    """Capture a health snapshot for the local node."""
    vm_text = _read_optional_text("/proc/vmstat") or ""
    mem_text = _read_optional_text("/proc/meminfo") or ""
    boot_id = (_read_optional_text("/proc/sys/kernel/random/boot_id") or "").strip()

    vmstat = parse_vmstat(vm_text)
    meminfo = parse_meminfo(mem_text)
    xid_source, xid_lines = _collect_local_xid()

    return {
        "role": role,
        "host": socket.gethostname(),
        "boot_id": boot_id,
        "pswpout": vmstat.get("pswpout"),
        "vmstat": {k: vmstat[k] for k in ("pswpin", "pswpout") if k in vmstat},
        "meminfo": {
            k: meminfo[k]
            for k in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree", "Shmem")
            if k in meminfo
        },
        "xid_source": xid_source,
        "xid_lines": xid_lines,
        "xid_count": len(xid_lines),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def _capture_remote_worker_snapshot(worker: str) -> Dict[str, Any]:
    if not worker or worker.startswith("-") or any(ch.isspace() for ch in worker):
        raise ValueError(f"invalid worker host specification: {worker!r}")
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", worker, "python3", "-"],
        input=_REMOTE_PROBE_PY,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}"
        raise RuntimeError(f"ssh health probe failed for worker {worker!r}: {detail}")
    try:
        snap = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"invalid JSON from worker {worker!r}: {exc}") from exc
    if not isinstance(snap, dict):
        raise RuntimeError(f"worker {worker!r} health probe did not return a JSON object")
    snap["role"] = "worker"
    return snap


def capture_cluster_snapshot(worker: Optional[str] = None) -> Dict[str, Any]:
    """Capture a health snapshot for head and optional SSH worker node."""
    roles: Dict[str, Dict[str, Any]] = {
        "head": capture_local_snapshot(role="head"),
    }
    if worker:
        roles["worker"] = _capture_remote_worker_snapshot(worker)
    return {
        "schema_version": 1,
        "roles": roles,
    }


def _extract_pswpout(snap: Dict[str, Any]) -> Optional[int]:
    if "pswpout" in snap and snap["pswpout"] is not None:
        val = snap["pswpout"]
        return int(val) if _is_strict_int(val) and val >= 0 else None
    vm = snap.get("vmstat")
    if isinstance(vm, dict) and "pswpout" in vm:
        val = vm["pswpout"]
        return int(val) if _is_strict_int(val) and val >= 0 else None
    return None


def _evaluate_role(role: str, b_snap: Any, a_snap: Any) -> Dict[str, Any]:
    role_errors: List[str] = []
    if not isinstance(b_snap, dict) or not isinstance(a_snap, dict):
        msg = f"{role}: snapshot entry must be a JSON object in both before and after"
        return {
            "ok": False,
            "host": None,
            "boot_id_match": False,
            "pswpout_before": None,
            "pswpout_after": None,
            "delta_pswpout": None,
            "xid_source": None,
            "xid_before_count": None,
            "xid_after_count": None,
            "delta_xid": None,
            "new_xid_lines": [],
            "errors": [msg],
        }

    b_host = b_snap.get("host")
    a_host = a_snap.get("host")
    if not isinstance(b_host, str) or not b_host or not isinstance(a_host, str) or not a_host:
        role_errors.append(f"{role}: missing or empty host identity")
    elif b_host != a_host:
        role_errors.append(f"{role}: host mismatch before={b_host!r} vs after={a_host!r}")

    b_boot = b_snap.get("boot_id")
    a_boot = a_snap.get("boot_id")
    boot_match = False
    if not isinstance(b_boot, str) or not b_boot or not isinstance(a_boot, str) or not a_boot:
        role_errors.append(f"{role}: missing or empty boot_id")
    elif b_boot != a_boot:
        role_errors.append(f"{role}: boot_id changed before={b_boot!r} vs after={a_boot!r}")
    else:
        boot_match = True

    p_before = _extract_pswpout(b_snap)
    p_after = _extract_pswpout(a_snap)
    delta_pswpout: Optional[int] = None
    if p_before is None or p_after is None:
        role_errors.append(f"{role}: missing or invalid pswpout counter")
    else:
        delta_pswpout = p_after - p_before
        if delta_pswpout < 0:
            role_errors.append(
                f"{role}: pswpout counter reset/negative delta ({p_before} -> {p_after}, delta={delta_pswpout})"
            )
        elif delta_pswpout > 0:
            role_errors.append(
                f"{role}: swap activity detected delta_pswpout={delta_pswpout} ({p_before} -> {p_after})"
            )

    b_src = b_snap.get("xid_source")
    a_src = a_snap.get("xid_source")
    b_lines = b_snap.get("xid_lines")
    a_lines = a_snap.get("xid_lines")
    delta_xid: Optional[int] = None
    new_xid_lines: List[str] = []
    xid_source_report: Optional[str] = a_src if isinstance(a_src, str) else None

    if not isinstance(b_src, str) or not b_src or not isinstance(a_src, str) or not a_src:
        role_errors.append(f"{role}: missing or invalid xid_source")
    elif b_src == "unavailable" or a_src == "unavailable":
        role_errors.append(
            f"{role}: xid log source unavailable (before={b_src!r}, after={a_src!r})"
        )
    elif b_src != a_src:
        role_errors.append(
            f"{role}: xid_source switched during run (before={b_src!r}, after={a_src!r})"
        )
    elif (
        not isinstance(b_lines, list)
        or not all(isinstance(ln, str) for ln in b_lines)
        or not isinstance(a_lines, list)
        or not all(isinstance(ln, str) for ln in a_lines)
    ):
        role_errors.append(f"{role}: invalid xid_lines (must be list of strings)")
    else:
        b_counts = Counter(b_lines)
        a_counts = Counter(a_lines)
        # Multiset difference tolerates log rotation (older lines dropping out)
        # while catching any new Xid line or increased repeat count.
        diff_counts = a_counts - b_counts
        new_xid_lines = list(diff_counts.elements())
        delta_xid = len(new_xid_lines)
        if delta_xid > 0:
            codes = []
            for ln in new_xid_lines:
                m = _RE_XID.search(ln)
                if m:
                    codes.append(m.group(1))
            code_info = f" codes={codes}" if codes else ""
            role_errors.append(f"{role}: new NVIDIA Xid line(s) detected delta_xid={delta_xid}{code_info}")

    return {
        "ok": len(role_errors) == 0,
        "host": a_host if isinstance(a_host, str) else b_host,
        "boot_id_match": boot_match,
        "pswpout_before": p_before,
        "pswpout_after": p_after,
        "delta_pswpout": delta_pswpout,
        "xid_source": xid_source_report,
        "xid_before_count": len(b_lines) if isinstance(b_lines, list) else None,
        "xid_after_count": len(a_lines) if isinstance(a_lines, list) else None,
        "delta_xid": delta_xid,
        "new_xid_lines": new_xid_lines,
        "errors": role_errors,
    }


def evaluate_gb10_health(before: Dict[str, Any], after: Dict[str, Any]) -> Dict[str, Any]:
    """Fail-closed comparison of before/after cluster health snapshots."""
    errors: List[str] = []
    checks: Dict[str, Dict[str, Any]] = {}

    if not isinstance(before, dict) or not isinstance(after, dict):
        return {
            "ok": False,
            "roles": [],
            "checks": checks,
            "errors": ["before and after snapshots must be JSON objects"],
        }

    b_roles = before.get("roles")
    a_roles = after.get("roles")
    if not isinstance(b_roles, dict) or not b_roles or not isinstance(a_roles, dict) or not a_roles:
        return {
            "ok": False,
            "roles": [],
            "checks": checks,
            "errors": ["before and after snapshots must contain non-empty 'roles' mappings"],
        }

    b_keys = set(b_roles.keys())
    a_keys = set(a_roles.keys())
    all_roles = sorted(b_keys | a_keys)
    if b_keys != a_keys:
        errors.append(
            f"role set mismatch: before={sorted(b_keys)} vs after={sorted(a_keys)}"
        )

    for role in sorted(b_keys & a_keys):
        res = _evaluate_role(role, b_roles[role], a_roles[role])
        checks[role] = res
        errors.extend(res["errors"])

    return {
        "ok": len(errors) == 0,
        "roles": all_roles,
        "checks": checks,
        "errors": errors,
    }


def _cmd_snapshot(args: argparse.Namespace) -> int:
    try:
        snap = capture_cluster_snapshot(worker=args.worker)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    payload = json.dumps(snap, indent=2) + "\n"
    if args.out is not None:
        try:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(payload, encoding="utf-8", newline="\n")
        except OSError as exc:
            print(f"FAIL: unable to write {args.out}: {exc}", file=sys.stderr)
            return 1
    else:
        sys.stdout.write(payload)
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    try:
        before = json.loads(args.before.read_text(encoding="utf-8"))
        after = json.loads(args.after.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    report = evaluate_gb10_health(before, after)
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    if not report["ok"]:
        for err in report["errors"]:
            print(f"FAIL: {err}", file=sys.stderr)
        return 1
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="DGX Spark GB10 host/cluster health snapshot & fail-closed gate."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_snap = sub.add_parser("snapshot", help="Capture local (and optional SSH worker) health snapshot.")
    p_snap.add_argument("--worker", type=str, default=None, help="Optional SSH worker hostname")
    p_snap.add_argument("--out", type=Path, default=None, help="Optional output JSON path")
    p_snap.set_defaults(func=_cmd_snapshot)

    p_chk = sub.add_parser("check", help="Validate before/after health snapshots (exit 0 PASS, 1 FAIL).")
    p_chk.add_argument("--before", type=Path, required=True, help="Before snapshot JSON path")
    p_chk.add_argument("--after", type=Path, required=True, help="After snapshot JSON path")
    p_chk.set_defaults(func=_cmd_check)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
