"""Domain-separated Ed25519 receipt signing & verification for XENO-FRONTIER.

Uses raw 32-byte base64-encoded Ed25519 keys (no PEM headers) to keep envelopes
compact and avoid triggering private-key PEM scanners in CI.

Supports both:
- ``xeno-frontier-receipt-envelope/v1`` (v0.2 backward-compatible arbitrary payload)
- ``xeno-frontier-receipt-envelope/v2`` (v0.3 structured experiment receipt with
  mandatory provenance, metrics, export hashes, benchmarks, and secret-leak guard)
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Mapping

SCHEMA_VERSION = "xeno-frontier-receipt-envelope/v1"
SCHEMA_VERSION_V03 = "xeno-frontier-receipt-envelope/v2"
SUPPORTED_SCHEMAS = frozenset({SCHEMA_VERSION, SCHEMA_VERSION_V03})
ALGORITHM = "Ed25519"
DOMAIN_SEPARATOR = "xeno-frontier-receipt/v1"
DOMAIN_SEPARATOR_V03 = "xeno-frontier-receipt/v2"
_RAW_KEY_BYTES = 32

REQUIRED_V03_PAYLOAD_FIELDS = (
    "schema",
    "model_id",
    "revision",
    "dataset_hashes",
    "training_config",
    "seed",
    "software_versions",
    "hardware",
    "baseline_metrics",
    "final_metrics",
    "export_hashes",
    "benchmark_results",
)

_FORBIDDEN_KEY_SUBSTRINGS = (
    "private_key",
    "secret_key",
    "hf_token",
    "api_key",
    "access_token",
    "password",
)

_FORBIDDEN_VALUE_SUBSTRINGS = (
    "-----BEGIN ",
    "PRIVATE KEY-----",
    "ghp_",
    "github_pat_",
)

_HF_TOKEN_RE = re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")


class ReceiptVerificationError(ValueError):
    """Raised when a signed receipt envelope fails integrity, schema, or signature checks."""


def _load_ed25519():
    try:
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric import ed25519
    except ImportError as exc:
        raise RuntimeError(
            "Install cryptography for Ed25519 receipts: pip install cryptography"
        ) from exc
    return ed25519, serialization, InvalidSignature


def _assert_no_secrets(obj: Any, *, path: str = "payload") -> None:
    """Recursively reject private keys, PEM blocks, or token secrets in receipt payloads."""
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            ks = str(k).lower()
            for marker in _FORBIDDEN_KEY_SUBSTRINGS:
                if marker in ks:
                    raise ReceiptVerificationError(
                        f"forbidden secret-like key {k!r} at {path}.{k}"
                    )
            _assert_no_secrets(v, path=f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            _assert_no_secrets(item, path=f"{path}[{i}]")
    elif isinstance(obj, str):
        for marker in _FORBIDDEN_VALUE_SUBSTRINGS:
            if marker in obj:
                raise ReceiptVerificationError(
                    f"forbidden secret/PEM marker detected in receipt value at {path}"
                )
        if _HF_TOKEN_RE.search(obj):
            raise ReceiptVerificationError(
                f"forbidden HF token pattern detected in receipt value at {path}"
            )


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _signing_message(payload_sha256: str, domain: str = DOMAIN_SEPARATOR) -> bytes:
    return f"{domain}\n{payload_sha256}".encode("utf-8")


def validate_v03_payload(payload: Mapping[str, Any]) -> None:
    """Validate mandatory XENO-FRONTIER v0.3 experiment receipt fields and secret hygiene."""
    missing = [k for k in REQUIRED_V03_PAYLOAD_FIELDS if k not in payload]
    if missing:
        raise ReceiptVerificationError(f"v0.3 receipt payload missing required fields: {missing}")
    if not isinstance(payload.get("model_id"), str) or not payload["model_id"].strip():
        raise ReceiptVerificationError("v0.3 receipt model_id must be a non-empty string")
    if not isinstance(payload.get("dataset_hashes"), Mapping):
        raise ReceiptVerificationError("v0.3 receipt dataset_hashes must be a mapping")
    if not isinstance(payload.get("training_config"), Mapping):
        raise ReceiptVerificationError("v0.3 receipt training_config must be a mapping")
    if isinstance(payload.get("seed"), bool) or not isinstance(payload.get("seed"), int):
        raise ReceiptVerificationError("v0.3 receipt seed must be an integer (not bool)")
    if not isinstance(payload.get("software_versions"), Mapping):
        raise ReceiptVerificationError("v0.3 receipt software_versions must be a mapping")
    if not isinstance(payload.get("hardware"), Mapping):
        raise ReceiptVerificationError("v0.3 receipt hardware must be a mapping")
    if not isinstance(payload.get("export_hashes"), Mapping):
        raise ReceiptVerificationError("v0.3 receipt export_hashes must be a mapping")
    if not isinstance(payload.get("benchmark_results"), Mapping):
        raise ReceiptVerificationError("v0.3 receipt benchmark_results must be a mapping")
    _assert_no_secrets(payload)


def generate_ed25519_keypair() -> tuple[str, str]:
    """Return (private_key_b64, public_key_b64) using raw 32-byte Ed25519 material."""
    ed25519, serialization, _ = _load_ed25519()
    priv = ed25519.Ed25519PrivateKey.generate()
    pub = priv.public_key()
    priv_raw = priv.private_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PrivateFormat.Raw,
        encryption_algorithm=serialization.NoEncryption(),
    )
    pub_raw = pub.public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    return (
        base64.b64encode(priv_raw).decode("ascii"),
        base64.b64encode(pub_raw).decode("ascii"),
    )


def public_key_fingerprint(public_key_b64: str) -> str:
    """Return SHA-256 hex fingerprint of a raw 32-byte base64 Ed25519 public key."""
    pub_raw = _decode_raw_key(public_key_b64, label="public_key_b64")
    return _sha256_hex(pub_raw)


def _decode_raw_key(key_b64: str, *, label: str) -> bytes:
    if not isinstance(key_b64, str) or not key_b64.strip():
        raise ReceiptVerificationError(f"{label} must be a non-empty base64 string")
    try:
        raw = base64.b64decode(key_b64.encode("ascii"), validate=True)
    except Exception as exc:
        raise ReceiptVerificationError(f"{label} is not valid base64") from exc
    if len(raw) != _RAW_KEY_BYTES:
        raise ReceiptVerificationError(
            f"{label} must decode to {_RAW_KEY_BYTES} raw bytes, got {len(raw)}"
        )
    return raw


def sign_receipt(
    payload: Mapping[str, Any],
    private_key_b64: str | None = None,
    *,
    schema_version: str = SCHEMA_VERSION,
) -> dict[str, Any]:
    """Sign a JSON-serializable receipt payload into a domain-separated Ed25519 envelope."""
    if schema_version not in SUPPORTED_SCHEMAS:
        raise ReceiptVerificationError(f"unsupported receipt schema: {schema_version!r}")
    _assert_no_secrets(payload)
    if schema_version == SCHEMA_VERSION_V03:
        validate_v03_payload(payload)

    domain = DOMAIN_SEPARATOR_V03 if schema_version == SCHEMA_VERSION_V03 else DOMAIN_SEPARATOR
    ed25519, serialization, _ = _load_ed25519()
    if private_key_b64 is None:
        priv = ed25519.Ed25519PrivateKey.generate()
        ephemeral = True
    else:
        priv_raw = _decode_raw_key(private_key_b64, label="private_key_b64")
        priv = ed25519.Ed25519PrivateKey.from_private_bytes(priv_raw)
        ephemeral = False

    pub_raw = priv.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    pub_b64 = base64.b64encode(pub_raw).decode("ascii")
    payload_bytes = canonical_json_bytes(dict(payload))
    payload_sha = _sha256_hex(payload_bytes)
    sig = priv.sign(_signing_message(payload_sha, domain=domain))

    return {
        "schema": schema_version,
        "algorithm": ALGORITHM,
        "domain": domain,
        "ephemeral_key": ephemeral,
        "public_key_b64": pub_b64,
        "key_fingerprint_sha256": _sha256_hex(pub_raw),
        "payload_sha256": payload_sha,
        "signature_b64": base64.b64encode(sig).decode("ascii"),
        "payload": json.loads(payload_bytes.decode("utf-8")),
    }


def verify_receipt(
    envelope: Mapping[str, Any],
    *,
    expected_public_key_b64: str | None = None,
    expected_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Verify receipt envelope schema, payload digest, key pin, secret hygiene, and Ed25519 sig."""
    ed25519, _, InvalidSignature = _load_ed25519()
    schema = envelope.get("schema")
    if schema not in SUPPORTED_SCHEMAS:
        raise ReceiptVerificationError(f"unsupported receipt schema: {schema!r}")
    if envelope.get("algorithm") != ALGORITHM:
        raise ReceiptVerificationError(f"unsupported algorithm: {envelope.get('algorithm')!r}")
    expected_domain = DOMAIN_SEPARATOR_V03 if schema == SCHEMA_VERSION_V03 else DOMAIN_SEPARATOR
    if envelope.get("domain") != expected_domain:
        raise ReceiptVerificationError(f"invalid domain separator: {envelope.get('domain')!r}")

    payload = envelope.get("payload")
    if not isinstance(payload, Mapping):
        raise ReceiptVerificationError("receipt payload must be a JSON object")

    if schema == SCHEMA_VERSION_V03:
        validate_v03_payload(payload)
    else:
        _assert_no_secrets(payload)

    recomputed_sha = _sha256_hex(canonical_json_bytes(dict(payload)))
    declared_sha = envelope.get("payload_sha256")
    if declared_sha != recomputed_sha:
        raise ReceiptVerificationError("payload_sha256 mismatch")

    pub_b64 = envelope.get("public_key_b64")
    pub_raw = _decode_raw_key(pub_b64, label="public_key_b64")
    fp = _sha256_hex(pub_raw)
    if envelope.get("key_fingerprint_sha256") != fp:
        raise ReceiptVerificationError("key_fingerprint_sha256 mismatch")

    if expected_public_key_b64 is not None:
        exp_raw = _decode_raw_key(expected_public_key_b64, label="expected_public_key_b64")
        if pub_raw != exp_raw:
            raise ReceiptVerificationError("public key does not match pinned key")
    if expected_fingerprint is not None and fp != expected_fingerprint:
        raise ReceiptVerificationError("key fingerprint does not match pinned fingerprint")

    sig_b64 = envelope.get("signature_b64")
    if not isinstance(sig_b64, str) or not sig_b64.strip():
        raise ReceiptVerificationError("signature_b64 must be a non-empty base64 string")
    try:
        sig = base64.b64decode(sig_b64.encode("ascii"), validate=True)
    except Exception as exc:
        raise ReceiptVerificationError("signature_b64 is not valid base64") from exc

    pub = ed25519.Ed25519PublicKey.from_public_bytes(pub_raw)
    try:
        pub.verify(sig, _signing_message(recomputed_sha, domain=expected_domain))
    except InvalidSignature as exc:
        raise ReceiptVerificationError("invalid Ed25519 signature") from exc

    return {
        "valid": True,
        "signature_verification_status": "verified",
        "schema": schema,
        "key_fingerprint_sha256": fp,
        "payload_sha256": recomputed_sha,
        "ephemeral_key": bool(envelope.get("ephemeral_key", False)),
    }


def build_v03_experiment_receipt(
    *,
    model_id: str,
    revision: str | None,
    dataset_hashes: Mapping[str, Any],
    training_config: Mapping[str, Any],
    seed: int,
    software_versions: Mapping[str, Any],
    hardware: Mapping[str, Any],
    baseline_metrics: Mapping[str, Any] | None,
    final_metrics: Mapping[str, Any] | None,
    export_hashes: Mapping[str, str],
    benchmark_results: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
    private_key_b64: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build, sign, and self-verify a XENO-FRONTIER v0.3 experiment receipt envelope."""
    payload: dict[str, Any] = {
        "schema": "xeno-frontier-run/v0.3",
        "model_id": model_id,
        "revision": revision,
        "dataset_hashes": dict(dataset_hashes),
        "training_config": dict(training_config),
        "seed": int(seed),
        "software_versions": dict(software_versions),
        "hardware": dict(hardware),
        "baseline_metrics": dict(baseline_metrics) if baseline_metrics is not None else None,
        "final_metrics": dict(final_metrics) if final_metrics is not None else None,
        "export_hashes": dict(export_hashes),
        "benchmark_results": dict(benchmark_results) if benchmark_results is not None else {},
    }
    if extra:
        for k, v in extra.items():
            if k not in payload:
                payload[k] = v

    envelope = sign_receipt(
        payload,
        private_key_b64=private_key_b64,
        schema_version=SCHEMA_VERSION_V03,
    )
    verification = verify_receipt(envelope)
    envelope["signature_verification_status"] = verification["signature_verification_status"]
    return envelope, verification


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify XENO-FRONTIER Ed25519 receipt envelopes.")
    sub = parser.add_subparsers(dest="command", required=True)
    p_verify = sub.add_parser("verify", help="Verify a receipt JSON file")
    p_verify.add_argument("path", help="Path to receipt JSON file")
    p_verify.add_argument("--expected-fingerprint", default=None)
    p_verify.add_argument("--expected-public-key", default=None)
    args = parser.parse_args(argv)

    envelope = json.loads(Path(args.path).read_text(encoding="utf-8"))
    result = verify_receipt(
        envelope,
        expected_public_key_b64=args.expected_public_key,
        expected_fingerprint=args.expected_fingerprint,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
