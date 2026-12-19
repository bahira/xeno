#!/usr/bin/env python3
"""
XENO-VAULT CLI - Tamperproof AI Checkpoint & Tensor Vault.
Combines SHA-256 cryptographic hashing + Freivalds F_{2^61-1} modular linear-algebra
verification to detect silent bit-flips or model weight poisoning.

Usage:
  python tools/xeno_vault_cli.py demo
  python tools/xeno_vault_cli.py sign <file> --out <file>.xvault.json
  python tools/xeno_vault_cli.py verify <file> <file>.xvault.json

Confidentiality envelope (VLT1, AES-256-GCM via the `cryptography` package, i.e.
OpenSSL - no hand-rolled crypto).  The content key is wrapped by a key-encryption
key (KEK) and stored in the manifest; destroying it is a crypto-shred - the
ciphertext chunks in the store become unrecoverable, which is provable erasure:

  python tools/xeno_vault_cli.py keygen <kek.bin>
  python tools/xeno_vault_cli.py seal <store_dir> <file> <manifest.vlt> <kek.bin>
  python tools/xeno_vault_cli.py open <store_dir> <manifest.vlt> <kek.bin> <out>
  python tools/xeno_vault_cli.py check <store_dir> <manifest.vlt> <kek.bin>
  python tools/xeno_vault_cli.py shred <manifest.vlt>

VLT1 manifest (little-endian):
  0   "VLT1" | 4 u32 version=1 | 8 u32 flags (bit0: shredded) |
  12  u32 chunk_size | 16 u32 n_chunks | 20 u64 orig_size |
  28  sha256(plaintext)[32] | 60 nonce_prefix[8] | 68 wrap_nonce[12] |
  80  u32 wrapped_len | 84 wrapped_key (AES-GCM(KEK, aad=bytes[0:84])) |
  84+wrapped_len  sha256(bytes[0:84+wrapped_len])[32] |
  then n_chunks * 32: sha256(ciphertext chunk) = name in the store.
Each chunk is AES-GCM(content_key, nonce=prefix||index, aad="VLT1"|index|length).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import struct
import sys
import tempfile
from typing import Any, Dict

MERSENNE61 = (1 << 61) - 1

VLT_MAGIC = b"VLT1"
VLT_VER = 1
VLT_FLAG_SHREDDED = 1
VLT_CHUNK = 1 << 20
VLT_HDR = 84
VLT_MAX_CHUNKS = 1 << 20


def _freivalds_fingerprint_f61(data: bytes, seed: int = 2765) -> int:
    """
    Deterministic polynomial rolling hash over F_{2^61-1} (Horner's rule, exact modular arithmetic).
    Any single-bit weight tamper changes the fingerprint with probability >= 1 - N / 2^61.
    """
    rng = random.Random(seed)
    alpha = rng.randrange(2, MERSENNE61 - 1)
    acc = 0
    # Process 8-byte chunks for high speed in pure Python
    rem = len(data) % 8
    padded = data + (b"\x00" * (8 - rem) if rem else b"")
    for (word,) in struct.iter_unpack("<Q", padded):
        acc = (acc * alpha + (word % MERSENNE61)) % MERSENNE61
    return acc


def sign_file(path: str, seed: int = 2765) -> Dict[str, Any]:
    with open(path, "rb") as fh:
        raw = fh.read()
    return {
        "schema": "xeno-vault/v1",
        "file": os.path.basename(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "freivalds_f61_seed": seed,
        "freivalds_f61_mac": hex(_freivalds_fingerprint_f61(raw, seed=seed)),
    }


def verify_file(path: str, manifest: Dict[str, Any]) -> Dict[str, Any]:
    with open(path, "rb") as fh:
        raw = fh.read()
    sha_ok = hashlib.sha256(raw).hexdigest() == manifest["sha256"]
    f61_ok = hex(_freivalds_fingerprint_f61(raw, seed=int(manifest["freivalds_f61_seed"]))) == manifest["freivalds_f61_mac"]
    return {
        "valid": bool(sha_ok and f61_ok),
        "sha256_ok": sha_ok,
        "freivalds_f61_ok": f61_ok,
        "bytes": len(raw),
    }


def _read_kek(path: str) -> bytes:
    kek = open(path, "rb").read()
    if len(kek) != 32:
        raise SystemExit(f"vault: {path} is not a 32-byte KEK")
    return kek


def _write_atomic(path: str, data: bytes) -> None:
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)


def _vlt_chunk_aad(i: int, n: int) -> bytes:
    return b"VLT1" + struct.pack("<II", i, n)


def _vlt_enc_chunk(aes, prefix: bytes, i: int, pt: bytes) -> bytes:
    return aes.encrypt(prefix + struct.pack("<I", i), pt, _vlt_chunk_aad(i, len(pt)))


def _vlt_dec_chunk(aes, prefix: bytes, i: int, ct: bytes, n: int) -> bytes:
    return aes.decrypt(prefix + struct.pack("<I", i), ct, _vlt_chunk_aad(i, n))


def _vlt_open(aesgcm, store: str, manifest: str, kek_path: str) -> bytes:
    """Decrypt a VLT1 manifest; raises ValueError with the reason on any failure."""
    blob = open(manifest, "rb").read()
    if len(blob) < VLT_HDR + 32 or blob[:4] != VLT_MAGIC:
        raise ValueError("not a VLT1 manifest")
    ver, flags, csize = struct.unpack_from("<III", blob, 4)
    n_ch, orig = struct.unpack_from("<IQ", blob, 16)
    if ver != VLT_VER or csize == 0 or csize > VLT_CHUNK or n_ch > VLT_MAX_CHUNKS:
        raise ValueError("manifest header invalid")
    if len(blob) != VLT_HDR + struct.unpack_from("<I", blob, 80)[0] + 32 + 32 * n_ch:
        raise ValueError("manifest size mismatch")
    if flags & VLT_FLAG_SHREDDED:
        raise ValueError("manifest was shredded: the content key is destroyed")
    sha_plain = blob[28:60]
    prefix = blob[60:68]
    wrap_nonce = blob[68:80]
    wl = struct.unpack_from("<I", blob, 80)[0]
    tail = VLT_HDR + wl
    if hashlib.sha256(blob[:tail]).digest() != blob[tail:tail + 32]:
        raise ValueError("manifest header checksum mismatch (corrupted)")
    kek = _read_kek(kek_path)
    try:
        ckey = aesgcm(kek).decrypt(wrap_nonce, blob[VLT_HDR:tail], blob[:VLT_HDR])
    except Exception:
        raise ValueError("cannot unwrap the content key (wrong KEK or corrupted manifest)")
    aes = aesgcm(ckey)
    out = bytearray()
    for i in range(n_ch):
        h = blob[tail + 32 + 32 * i:tail + 64 + 32 * i]
        p = os.path.join(store, h.hex())
        if not os.path.exists(p):
            raise ValueError(f"missing chunk {i} ({h.hex()[:16]}...)")
        ct = open(p, "rb").read()
        if hashlib.sha256(ct).digest() != h:
            raise ValueError(f"chunk {i} does not match its name")
        want = min(csize, orig - i * csize)
        try:
            out += _vlt_dec_chunk(aes, prefix, i, ct, want)
        except Exception:
            raise ValueError(f"chunk {i} failed AEAD authentication")
    if len(out) != orig or hashlib.sha256(out).digest() != sha_plain:
        raise ValueError("whole-file sha256 mismatch")
    return bytes(out)


def main() -> int:
    ap = argparse.ArgumentParser(description="XENO-Vault Tamperproof Checkpoint CLI (SHA-256 + Freivalds F_{2^61-1})")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo", help="Run self-verifying sign + 1-bit tamper detection test")
    p_sign = sub.add_parser("sign")
    p_sign.add_argument("file")
    p_sign.add_argument("--out", default=None)
    p_ver = sub.add_parser("verify")
    p_ver.add_argument("file")
    p_ver.add_argument("manifest")
    p_key = sub.add_parser("keygen", help="write a fresh 256-bit KEK")
    p_key.add_argument("kek")
    p_seal = sub.add_parser("seal", help="encrypt a file into a store + VLT1 manifest")
    p_seal.add_argument("store")
    p_seal.add_argument("file")
    p_seal.add_argument("manifest")
    p_seal.add_argument("kek")
    p_open = sub.add_parser("open", help="decrypt a VLT1 manifest back to a file")
    p_open.add_argument("store")
    p_open.add_argument("manifest")
    p_open.add_argument("kek")
    p_open.add_argument("out")
    p_chk = sub.add_parser("check", help="verify the whole envelope without writing")
    p_chk.add_argument("store")
    p_chk.add_argument("manifest")
    p_chk.add_argument("kek")
    p_shred = sub.add_parser("shred", help="destroy the wrapped key (crypto-shred)")
    p_shred.add_argument("manifest")
    args = ap.parse_args()

    if args.cmd == "demo":
        with tempfile.TemporaryDirectory(prefix="xeno_vault_demo_") as td:
            f = os.path.join(td, "weights.bin")
            payload = bytearray(os.urandom(256 * 1024))
            with open(f, "wb") as fh:
                fh.write(payload)
            man = sign_file(f)
            ok = verify_file(f, man)
            assert ok["valid"] is True
            # Flip 1 single bit -> must be caught by BOTH SHA-256 and Freivalds F_{2^61-1}!
            payload[12345] ^= 0x01
            with open(f, "wb") as fh:
                fh.write(payload)
            tampered = verify_file(f, man)
            assert tampered["valid"] is False and not tampered["freivalds_f61_ok"]
            print(json.dumps({"manifest": man, "clean_verify": ok, "one_bit_tamper_verify": tampered}, indent=2))
        return 0

    if args.cmd == "sign":
        man = sign_file(args.file)
        out_p = args.out or (args.file + ".xvault.json")
        with open(out_p, "w", encoding="utf-8") as fh:
            json.dump(man, fh, indent=2)
        print(json.dumps(man, indent=2))
        return 0

    if args.cmd == "verify":
        with open(args.manifest, "r", encoding="utf-8") as fh:
            man = json.load(fh)
        res = verify_file(args.file, man)
        print(json.dumps(res, indent=2))
        return 0 if res["valid"] else 2

    if args.cmd == "keygen":
        if os.path.exists(args.kek):
            print(f"keygen: refusing to overwrite {args.kek}", file=sys.stderr)
            return 2
        with open(args.kek, "wb") as fh:
            fh.write(os.urandom(32))
        print(f"keygen: 256-bit KEK -> {args.kek}")
        return 0

    if args.cmd == "seal":
        try:
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        except ImportError:
            print("seal: the cryptography package is required", file=sys.stderr)
            return 2
        raw = open(args.file, "rb").read()
        kek = _read_kek(args.kek)
        ckey = os.urandom(32)
        n_ch = (len(raw) + VLT_CHUNK - 1) // VLT_CHUNK
        if n_ch > VLT_MAX_CHUNKS:
            print("seal: file too large", file=sys.stderr)
            return 2
        prefix = os.urandom(8)
        os.makedirs(args.store, exist_ok=True)
        hashes = []
        for i in range(n_ch):
            pt = raw[i * VLT_CHUNK:(i + 1) * VLT_CHUNK]
            ct = _vlt_enc_chunk(AESGCM(ckey), prefix, i, pt)
            h = hashlib.sha256(ct).digest()
            p = os.path.join(args.store, h.hex())
            if not os.path.exists(p):
                with open(p, "wb") as fh:
                    fh.write(ct)
            hashes.append(h)
        hdr = struct.pack("<4sIII", VLT_MAGIC, VLT_VER, 0, VLT_CHUNK) + struct.pack("<IQ", n_ch, len(raw))
        hdr += hashlib.sha256(raw).digest() + prefix
        wrap_nonce = os.urandom(12)
        # The wrap AAD is the full 84-byte pre-key header (same bytes `open`
        # authenticates), so build it completely before encrypting.
        wl = 32 + 16
        hdr84 = hdr + wrap_nonce + struct.pack("<I", wl)
        wrapped = AESGCM(kek).encrypt(wrap_nonce, ckey, hdr84)
        assert len(wrapped) == wl
        hdr = hdr84 + wrapped
        hdr += hashlib.sha256(hdr).digest()
        _write_atomic(args.manifest, hdr + b"".join(hashes))
        print(f"seal: {len(raw)} B -> {n_ch} chunks, manifest {len(hdr) + 32 * n_ch} B -> {args.manifest}")
        return 0

    if args.cmd in ("open", "check"):
        try:
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        except ImportError:
            print(f"{args.cmd}: the cryptography package is required", file=sys.stderr)
            return 2
        try:
            out = _vlt_open(AESGCM, args.store, args.manifest, args.kek)
        except ValueError as exc:
            print(f"{args.cmd}: FAIL: {exc}", file=sys.stderr)
            return 1
        if args.cmd == "check":
            print(f"check: PASS ({len(out)} B decrypted, whole sha256 OK)")
            return 0
        _write_atomic(args.out, out)
        print(f"open: {len(out)} B -> {args.out}")
        return 0

    if args.cmd == "shred":
        blob = bytearray(open(args.manifest, "rb").read())
        if blob[:4] != VLT_MAGIC or len(blob) < VLT_HDR + 32:
            print("shred: not a VLT1 manifest", file=sys.stderr)
            return 2
        flags = struct.unpack_from("<I", blob, 8)[0]
        if flags & VLT_FLAG_SHREDDED:
            print("shred: already shredded")
            return 0
        struct.pack_into("<I", blob, 8, flags | VLT_FLAG_SHREDDED)
        wl = struct.unpack_from("<I", blob, 80)[0]
        blob[VLT_HDR:VLT_HDR + wl] = b"\x00" * wl  # destroy the wrapped content key
        _write_atomic(args.manifest, bytes(blob))
        print(f"shred: wrapped key ({wl} B) destroyed in {args.manifest} - the chunks are now unrecoverable")
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
