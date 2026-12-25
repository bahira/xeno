"""Content-addressed shard deduplication, sealed pack verification, PID guard, and smoke gate.

Stdlib-only module (no NumPy/PyTorch/network dependencies).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import errno
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

__all__ = [
    "DEFAULT_EXCLUDED_FILES",
    "DEFAULT_LEAKED_MARKERS",
    "PackVerificationError",
    "UnvalidatedPackError",
    "DrafterTargetRef",
    "compute_config_sha256",
    "compute_weights_sha256",
    "compute_weights_sha256_v2",
    "verify_drafter_pair",
    "SealedPackManifest",
    "deduplicate_shared_shards",
    "PackProcessGuard",
    "SmokeCheckResult",
    "evaluate_smoke_gate",
]

DEFAULT_EXCLUDED_FILES: frozenset[str] = frozenset({"README.md", ".gitattributes"})

DEFAULT_LEAKED_MARKERS: Tuple[str, ...] = (
    "<｜begin▁of▁sentence｜>",
    "<｜end▁of▁sentence｜>",
    "<｜User｜>",
    "<｜Assistant｜>",
    "<｜DSML｜>",
    "<think>",
    "</think>",
    "<|im_start|>",
    "<|im_end|>",
    "<|eos|>",
)


class PackVerificationError(ValueError):
    """Raised when a pack manifest or payload fails integrity verification."""


class UnvalidatedPackError(PackVerificationError):
    """Raised when loading an unsealed pack without explicit opt-in."""


def _is_lower_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    )


def compute_config_sha256(config_bytes_or_obj: bytes | str | Dict[str, Any]) -> str:
    """Compute canonical SHA-256 identity for a model ``config.json``."""
    if isinstance(config_bytes_or_obj, bytes):
        data = config_bytes_or_obj
    elif isinstance(config_bytes_or_obj, str):
        data = config_bytes_or_obj.encode("utf-8")
    else:
        data = json.dumps(config_bytes_or_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def compute_weights_sha256(tensor_records: Dict[str, Any], payload_sha256: Optional[str] = None) -> str:
    """Compute weight identity decoupled from mutable header metadata (FITQ §4.2.1 style).

    Header-only edits (descriptions, stats, tags) do NOT change ``weights_sha256``;
    any change to a tensor record or payload digest changes it.
    """
    body: Dict[str, Any] = {"tensors": tensor_records}
    if payload_sha256 is not None:
        if not _is_lower_sha256(payload_sha256):
            raise PackVerificationError(f"Malformed payload_sha256: {payload_sha256!r}")
        body["payload_sha256"] = payload_sha256
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def compute_weights_sha256_v2(
    tensor_sha256: Dict[str, str],
    tensors: Dict[str, Dict[str, Any]],
) -> str:
    """Compute layout-invariant, float-free FITQ 2.0 ``weights_sha256`` (FORMAT.md §1.2).

    Omits physical layout keys (``parts``, ``shard``) and encodes numeric ``unit`` fields
    as 8-character lowercase big-endian IEEE-754 binary32 hex strings before canonical
    ASCII JSON serialization and SHA-256 hashing. Stdlib-only (zero NumPy dependency).
    """
    import math
    import struct

    logical: Dict[str, Dict[str, Any]] = {}
    for name, rec in tensors.items():
        ent: Dict[str, Any] = {}
        for k, v in rec.items():
            if k in ("parts", "shard"):
                continue
            if k == "unit" and type(v) in (int, float):
                fv = float(v)
                if not math.isfinite(fv):
                    raise PackVerificationError(f"Non-finite unit for {name!r}: {v!r}")
                ent[k] = struct.pack(">f", fv).hex()
            else:
                ent[k] = v
        logical[name] = ent
    canonical = json.dumps(
        {"tensor_sha256": tensor_sha256, "tensors": logical},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")
    return hashlib.sha256(canonical).hexdigest()


@dataclass(frozen=True)
class DrafterTargetRef:
    """FITQ §4.2.4 ``drafter.target`` binding for speculative drafter/target compatibility."""

    model_type: str
    config_sha256: str
    weights_sha256: Optional[str] = None

    def to_dict(self) -> Dict[str, str]:
        out = {
            "model_type": self.model_type,
            "config_sha256": self.config_sha256,
        }
        if self.weights_sha256 is not None:
            out["weights_sha256"] = self.weights_sha256
        return out

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DrafterTargetRef":
        if not isinstance(data, dict):
            raise PackVerificationError("drafter.target must be a mapping")
        model_type = data.get("model_type")
        cfg_sha = data.get("config_sha256")
        w_sha = data.get("weights_sha256")
        if not isinstance(model_type, str) or not model_type.strip():
            raise PackVerificationError("drafter.target.model_type must be a non-empty string")
        if not _is_lower_sha256(cfg_sha):
            raise PackVerificationError(
                f"drafter.target.config_sha256 must be 64 lowercase hex digits, got {cfg_sha!r}"
            )
        if w_sha is not None and not _is_lower_sha256(w_sha):
            raise PackVerificationError(
                f"drafter.target.weights_sha256 must be 64 lowercase hex digits, got {w_sha!r}"
            )
        return cls(model_type=model_type, config_sha256=cfg_sha, weights_sha256=w_sha)


def verify_drafter_pair(
    drafter_target: DrafterTargetRef | Dict[str, Any],
    *,
    target_model_type: str,
    target_config_sha256: str,
    target_weights_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Validate a speculative drafter against its target model (FITQ §4.2.4 rules).

    - Always requires exact ``model_type`` and lowercase 64-hex ``config_sha256`` match.
    - If ``drafter_target.weights_sha256`` is present, requires exact match against
      ``target_weights_sha256`` (pinned pair); otherwise accepts any quantization sharing
      ``(model_type, config_sha256)`` (generic pair).
    """
    ref = (
        drafter_target
        if isinstance(drafter_target, DrafterTargetRef)
        else DrafterTargetRef.from_dict(drafter_target)
    )
    if not isinstance(target_model_type, str) or not target_model_type.strip():
        raise PackVerificationError("target model_type must be a non-empty string")
    if not _is_lower_sha256(target_config_sha256):
        raise PackVerificationError(
            f"target config_sha256 must be 64 lowercase hex digits, got {target_config_sha256!r}"
        )
    # Re-validate even if constructed directly via DrafterTargetRef(...)
    DrafterTargetRef.from_dict(ref.to_dict())

    if ref.model_type != target_model_type:
        raise PackVerificationError(
            f"drafter model_type mismatch: want={ref.model_type!r} have={target_model_type!r}"
        )
    if ref.config_sha256 != target_config_sha256:
        raise PackVerificationError(
            f"drafter config_sha256 mismatch: want={ref.config_sha256[:12]} have={target_config_sha256[:12]}"
        )
    pinned = ref.weights_sha256 is not None
    if pinned:
        if not _is_lower_sha256(target_weights_sha256):
            raise PackVerificationError(
                "drafter is pinned with weights_sha256, but target weights_sha256 is missing or malformed"
            )
        if ref.weights_sha256 != target_weights_sha256:
            raise PackVerificationError(
                f"drafter weights_sha256 mismatch: want={ref.weights_sha256[:12]} have={target_weights_sha256[:12]}"
            )
    return {
        "ok": True,
        "pinned": pinned,
        "model_type": ref.model_type,
        "config_sha256": ref.config_sha256,
        "weights_sha256": ref.weights_sha256,
    }


def _sha256_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _validate_rel_posix(rel: str) -> str:
    norm = rel.replace("\\", "/")
    if not norm or norm.startswith("/"):
        raise PackVerificationError(f"Unsafe absolute or empty pack path: {rel!r}")
    pure = PurePosixPath(norm)
    if any(part in ("..", "") for part in pure.parts):
        raise PackVerificationError(f"Unsafe traversal path in pack manifest: {rel!r}")
    return pure.as_posix()


def _safe_join(root: Path, rel_posix: str) -> Path:
    root_res = root.resolve()
    cand = (root_res / rel_posix).resolve()
    try:
        cand.relative_to(root_res)
    except ValueError as exc:
        raise PackVerificationError(
            f"Path {rel_posix!r} escapes pack directory {str(root_res)!r}"
        ) from exc
    return cand


@dataclass
class SealedPackManifest:
    """Immutable SHA-256 manifest for model/Engram packs with seal gating."""

    pack_id: str
    revision: str = ""
    sealed: bool = False
    files: Dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_directory(
        cls,
        pack_dir: str | Path,
        *,
        pack_id: str,
        revision: str = "",
        sealed: bool = True,
        exclude: Iterable[str] = DEFAULT_EXCLUDED_FILES,
    ) -> "SealedPackManifest":
        root = Path(pack_dir)
        excl: Set[str] = {str(x) for x in exclude}
        files: Dict[str, str] = {}
        for p in sorted(root.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(root).as_posix()
            if "/.cache/" in f"/{rel}" or p.name in excl or rel in excl:
                continue
            files[_validate_rel_posix(rel)] = _sha256_file(p)
        return cls(pack_id=pack_id, revision=revision, sealed=sealed, files=files)

    def to_sha256sums(self, prefix: str = "") -> str:
        pre = f"{_validate_rel_posix(prefix)}/" if prefix else ""
        lines = []
        for rel in sorted(self.files):
            clean = _validate_rel_posix(rel)
            lines.append(f"{self.files[clean].lower()}  {pre}{clean}")
        return ("\n".join(lines) + "\n") if lines else ""

    @classmethod
    def from_sha256sums(
        cls,
        text: str,
        *,
        pack_id: str,
        revision: str = "",
        sealed: bool = False,
        strip_prefix: str = "",
    ) -> "SealedPackManifest":
        pre = f"{_validate_rel_posix(strip_prefix)}/" if strip_prefix else ""
        files: Dict[str, str] = {}
        for lineno, raw in enumerate(text.splitlines(), start=1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if "  " in line:
                digest, rel = line.split("  ", 1)
            else:
                parts = line.split(None, 1)
                if len(parts) != 2:
                    raise PackVerificationError(f"Malformed SHA256SUMS line {lineno}: {raw!r}")
                digest, rel = parts
            digest = digest.strip().lower()
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise PackVerificationError(f"Invalid SHA-256 digest on line {lineno}: {digest!r}")
            rel = rel.replace("\\", "/")
            if "/.cache/" in f"/{rel}":
                continue
            if pre:
                if not rel.startswith(pre):
                    continue
                rel = rel[len(pre):]
            clean = _validate_rel_posix(rel)
            files[clean] = digest
        return cls(pack_id=pack_id, revision=revision, sealed=sealed, files=files)

    def verify_pack(
        self,
        pack_dir: str | Path,
        *,
        allow_unvalidated_pack: bool = False,
    ) -> Dict[str, Any]:
        if not self.sealed and not allow_unvalidated_pack:
            raise UnvalidatedPackError(
                f"Pack {self.pack_id!r} is unsealed; pass allow_unvalidated_pack=True to override"
            )
        root = Path(pack_dir)
        missing: List[str] = []
        mismatched: List[str] = []
        checked = 0
        total_bytes = 0
        for rel in sorted(self.files):
            want = self.files[rel].lower()
            path = _safe_join(root, _validate_rel_posix(rel))
            if not path.is_file():
                missing.append(rel)
                continue
            have = _sha256_file(path)
            checked += 1
            total_bytes += path.stat().st_size
            if have != want:
                mismatched.append(f"{rel} (want={want[:12]} have={have[:12]})")
        if missing or mismatched:
            details: List[str] = []
            if missing:
                details.append(f"missing={missing}")
            if mismatched:
                details.append(f"mismatched={mismatched}")
            raise PackVerificationError(
                f"Pack {self.pack_id!r} verification failed: " + "; ".join(details)
            )
        return {
            "pack_id": self.pack_id,
            "revision": self.revision,
            "sealed": self.sealed,
            "files_verified": checked,
            "total_bytes": total_bytes,
        }


def deduplicate_shared_shards(
    target_dir: str | Path,
    sibling_dirs: Sequence[str | Path],
    manifest: SealedPackManifest,
    *,
    dry_run: bool = False,
    relink_existing: bool = True,
) -> Dict[str, Any]:
    """Hardlink SHA-256-identical shards from sibling pack directories into ``target_dir``."""
    target_root = Path(target_dir)
    sib_roots = [Path(s) for s in sibling_dirs]
    linked: List[str] = []
    skipped_cross_device: List[str] = []
    bytes_saved = 0

    for rel, want_raw in sorted(manifest.files.items()):
        clean = _validate_rel_posix(rel)
        want = want_raw.lower()
        dst = _safe_join(target_root, clean) if target_root.exists() else (target_root / clean)
        dst_exists = dst.is_file()
        if dst_exists and not relink_existing:
            continue

        dst_stat = dst.stat() if dst_exists else None
        dst_sha_cache: Optional[str] = None

        matched_src: Optional[Path] = None
        matched_stat: Optional[os.stat_result] = None
        for sib in sib_roots:
            if sib.resolve() == target_root.resolve():
                continue
            cand = sib / clean
            if not cand.is_file():
                cand = sib / PurePosixPath(clean).name
            if not cand.is_file():
                continue
            cstat = cand.stat()
            if dst_stat is not None and (cstat.st_dev == dst_stat.st_dev and cstat.st_ino == dst_stat.st_ino):
                matched_src = None
                break
            if dst_stat is not None and cstat.st_size != dst_stat.st_size:
                continue
            if _sha256_file(cand) != want:
                continue
            matched_src = cand
            matched_stat = cstat
            break

        if matched_src is None or matched_stat is None:
            continue

        if dst_exists:
            if dst_sha_cache is None:
                dst_sha_cache = _sha256_file(dst)
            if dst_sha_cache != want:
                continue

        if dry_run:
            linked.append(clean)
            bytes_saved += int(matched_stat.st_size)
            continue

        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            if dst_exists:
                tmp = dst.with_name(f".{dst.name}.xeno_link_{os.getpid()}")
                if tmp.exists():
                    tmp.unlink()
                os.link(matched_src, tmp)
                os.replace(tmp, dst)
            else:
                os.link(matched_src, dst)
            linked.append(clean)
            bytes_saved += int(matched_stat.st_size)
        except OSError as exc:
            if exc.errno == errno.EXDEV:
                skipped_cross_device.append(clean)
            else:
                raise

    return {
        "linked": linked,
        "bytes_saved": bytes_saved,
        "skipped_cross_device": skipped_cross_device,
        "dry_run": bool(dry_run),
    }


class PackProcessGuard:
    """PID/cmdline ownership guard preventing accidental signals to unrelated processes."""

    def __init__(self, run_dir: str | Path) -> None:
        self.run_dir = Path(run_dir)
        self.pid_file = self.run_dir / "server.pid"
        self.model_file = self.run_dir / "served_model"
        self.model_dir_file = self.run_dir / "served_model_dir"

    def record_process(self, pid: int, model_id: str, model_dir: str | Path) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.pid_file.write_text(f"{int(pid)}\n", encoding="utf-8")
        self.model_file.write_text(f"{model_id}\n", encoding="utf-8")
        self.model_dir_file.write_text(f"{str(Path(model_dir))}\n", encoding="utf-8")

    def read_pid(self) -> Optional[int]:
        if not self.pid_file.is_file():
            return None
        txt = self.pid_file.read_text(encoding="utf-8").strip()
        return int(txt) if txt.isdigit() else None

    def verify_owner(
        self,
        cmdline_provider: Optional[Callable[[int], Optional[str]]] = None,
    ) -> Tuple[bool, str]:
        pid = self.read_pid()
        if pid is None:
            return False, "missing or invalid server.pid"
        if not self.model_dir_file.is_file():
            return False, "missing served_model_dir"
        expected_dir = self.model_dir_file.read_text(encoding="utf-8").strip()
        if not expected_dir:
            return False, "empty served_model_dir"

        if cmdline_provider is not None:
            cmdline = cmdline_provider(pid)
        else:
            proc_cmd = Path(f"/proc/{pid}/cmdline")
            if not proc_cmd.exists():
                return False, f"pid {pid} is not running"
            try:
                raw = proc_cmd.read_bytes()
            except OSError:
                return False, f"pid {pid} cmdline unreadable"
            cmdline = raw.replace(b"\x00", b" ").decode("utf-8", "replace").strip()

        if cmdline is None or not cmdline:
            return False, f"pid {pid} is not running"
        if expected_dir not in cmdline:
            return False, f"pid {pid} cmdline does not match expected model dir {expected_dir!r}"
        return True, f"pid {pid} verified for {expected_dir}"


@dataclass(frozen=True)
class SmokeCheckResult:
    passed: bool
    failures: Tuple[str, ...]
    accepted_per_round: Optional[float]
    tokens_per_round: Optional[float]


def evaluate_smoke_gate(
    *,
    content: str,
    reasoning: str = "",
    leaked_markers: Optional[Sequence[str]] = None,
    require_reasoning_split: bool = False,
    spec_accepted: Optional[float] = None,
    spec_rounds: Optional[float] = None,
    min_accepted_per_round: float = 1.0,
) -> SmokeCheckResult:
    """Evaluate serving smoke checks and report all failures exhaustively."""
    markers = DEFAULT_LEAKED_MARKERS if leaked_markers is None else tuple(leaked_markers)
    failures: List[str] = []

    leaked = [m for m in markers if m in content or m in reasoning]
    if leaked:
        failures.append(f"leaked control markers: {leaked}")

    if require_reasoning_split:
        if not reasoning.strip():
            failures.append("reasoning channel is empty")
        if not content.strip():
            failures.append("content channel is empty")

    acc_per_round: Optional[float] = None
    tok_per_round: Optional[float] = None
    if spec_accepted is not None or spec_rounds is not None:
        rounds_f = float(spec_rounds or 0.0)
        acc_f = float(spec_accepted or 0.0)
        if rounds_f <= 0.0:
            failures.append("speculative rounds counter is <= 0")
        else:
            acc_per_round = acc_f / rounds_f
            tok_per_round = 1.0 + acc_per_round
            if acc_per_round <= float(min_accepted_per_round):
                failures.append(
                    f"accepted_per_round {acc_per_round:.2f} <= {float(min_accepted_per_round):.2f}"
                )

    return SmokeCheckResult(
        passed=(len(failures) == 0),
        failures=tuple(failures),
        accepted_per_round=acc_per_round,
        tokens_per_round=tok_per_round,
    )
