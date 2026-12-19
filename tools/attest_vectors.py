"""Attest the golden XN27 vectors with sigstore (keyless, OIDC in CI).

The published hashes of the golden vectors prove their value; a sigstore
bundle proves their provenance (who produced them, in which workflow).

    python tools/attest_vectors.py manifest [--out PATH]
        Write the deterministic manifest (sorted path, size, sha256) of
        tests/vectors/** and tests/xeno_golden_vectors.json.

    python tools/attest_vectors.py verify --bundle PATH --manifest PATH \
        --identity ID --issuer ISS
        Verify a sigstore bundle against the manifest bytes and the expected
        signing identity (certificate SAN) and OIDC issuer.

Signing itself runs in CI only (it needs an OIDC identity token):

    python -m sigstore sign --bundle out.sigstore.json \
        --identity-token "$OIDC_TOKEN" manifest.sha256
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VECTOR_DIR = ROOT / "tests" / "vectors"
GOLDEN = ROOT / "tests" / "xeno_golden_vectors.json"


def vector_files():
    files = sorted(p for p in VECTOR_DIR.rglob("*") if p.is_file())
    if GOLDEN.exists():
        files.append(GOLDEN)
    return files


def build_manifest() -> bytes:
    lines = []
    for p in vector_files():
        data = p.read_bytes()
        rel = p.relative_to(ROOT).as_posix()
        lines.append(f"{hashlib.sha256(data).hexdigest()}  {len(data):>12}  {rel}\n")
    text = "".join(lines)
    # The manifest is line-based text: pin it to LF so Windows and Linux
    # produce the exact same bytes that get signed.
    return text.encode()


def cmd_manifest(args) -> int:
    blob = build_manifest()
    if args.out:
        Path(args.out).write_bytes(blob)
        print(f"manifest: {len(blob.splitlines())} files, {len(blob)} bytes -> {args.out}")
    else:
        sys.stdout.buffer.write(blob)
    digest = hashlib.sha256(blob).hexdigest()
    print(f"manifest sha256: {digest}", file=sys.stderr)
    return 0


def cmd_verify(args) -> int:
    manifest = Path(args.manifest).read_bytes()
    try:
        from sigstore.models import Bundle
        from sigstore.verify import Verifier, policy
    except ImportError:
        print("verify: the sigstore package is required (pip install sigstore)", file=sys.stderr)
        return 2
    try:
        bundle = Bundle.from_json(Path(args.bundle).read_text())
        verifier = Verifier.production()
        verifier.verify_artifact(
            manifest, bundle,
            policy.Identity(identity=args.identity, issuer=args.issuer))
    except Exception as exc:  # noqa: BLE001 - any failure is a failed verification
        print(f"ATTEST FAIL: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(f"ATTEST PASS: bundle signed by {args.identity} ({args.issuer}) over {len(manifest)} manifest bytes")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("manifest")
    m.add_argument("--out")
    m.set_defaults(fn=cmd_manifest)
    v = sub.add_parser("verify")
    v.add_argument("--bundle", required=True)
    v.add_argument("--manifest", required=True)
    v.add_argument("--identity", required=True)
    v.add_argument("--issuer", required=True)
    v.set_defaults(fn=cmd_verify)
    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
