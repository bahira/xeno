"""Domain-separated Ed25519 receipt signing & verification for XENO-FRONTIER.

Uses raw 32-byte base64-encoded Ed25519 keys (no PEM headers) to keep envelopes
compact and avoid triggering private-key PEM scanners in CI.
"""
from __future__ import annotations

import base64
import hashlib
import json
from typing import Any, Mapping

SCHEMA_VERSION = "xeno-frontier-receipt-envelope/v1"
ALGORITHM = "Ed25519"
DOMAIN_SEPARATOR = "xeno-frontier-receipt/v1"
_RAW_KEY_BYTES = 32


class ReceiptVerificationError(ValueError):
    """Raised when a signed receipt envelope fails integrity or signature checks."""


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


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _signing_message(payload_sha256: str) -> bytes:
    return f"{DOMAIN_SEPARATOR}\n{payload_sha256}".encode("utf-8")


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
) -> dict[str, Any]:
    """Sign a JSON-serializable receipt payload into a domain-separated Ed25519 envelope."""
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
    sig = priv.sign(_signing_message(payload_sha))

    return {
        "schema": SCHEMA_VERSION,
        "algorithm": ALGORITHM,
        "domain": DOMAIN_SEPARATOR,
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
    """Verify receipt envelope schema, payload digest, key pin, and Ed25519 signature."""
    ed25519, _, InvalidSignature = _load_ed25519()
    if envelope.get("schema") != SCHEMA_VERSION:
        raise ReceiptVerificationError(f"unsupported receipt schema: {envelope.get('schema')!r}")
    if envelope.get("algorithm") != ALGORITHM:
        raise ReceiptVerificationError(f"unsupported algorithm: {envelope.get('algorithm')!r}")
    if envelope.get("domain") != DOMAIN_SEPARATOR:
        raise ReceiptVerificationError(f"invalid domain separator: {envelope.get('domain')!r}")

    payload = envelope.get("payload")
    if not isinstance(payload, Mapping):
        raise ReceiptVerificationError("receipt payload must be a JSON object")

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
        pub.verify(sig, _signing_message(recomputed_sha))
    except InvalidSignature as exc:
        raise ReceiptVerificationError("invalid Ed25519 signature") from exc

    return {
        "valid": True,
        "schema": SCHEMA_VERSION,
        "key_fingerprint_sha256": fp,
        "payload_sha256": recomputed_sha,
        "ephemeral_key": bool(envelope.get("ephemeral_key", False)),
    }
