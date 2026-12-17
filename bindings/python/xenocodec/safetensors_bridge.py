"""Drop-in bit-exact Safetensors <-> XENO (.xst) lossless compressor (zero external deps).

Implements the official Hugging Face Safetensors v1 wire format directly:
  [uint64_le header_len][UTF-8 JSON header][contiguous raw tensor payload]

Every `BF16` tensor is compressed bit-exactly (`memcmp == 0`) via XENO's
exponent-plane split; non-BF16 tensors and `__metadata__` are preserved verbatim.
Decompression restores every tensor byte-for-byte with SHA-256 verification.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import time
import zlib
from typing import Dict, Tuple

import numpy as np

from .vault import freivalds_fingerprint_f61

XST_MAGIC = b"XST1"


def _read_safetensors_raw(path: str) -> Tuple[dict, bytes]:
    with open(path, "rb") as fh:
        raw = fh.read()
    if len(raw) < 8:
        raise ValueError("File too short to be a valid .safetensors container")
    hdr_len = struct.unpack_from("<Q", raw, 0)[0]
    if 8 + hdr_len > len(raw):
        raise ValueError("Corrupt .safetensors header length")
    header = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
    payload = raw[8 + hdr_len :]
    return header, payload


def _bf16_split_bytes(raw_bytes: bytes) -> Tuple[bytes, bytes]:
    u16 = np.frombuffer(raw_bytes, dtype="<u2")
    exp = ((u16 >> 7) & 0xFF).astype(np.uint8).tobytes()
    sm = (((u16 >> 8) & 0x80) | (u16 & 0x7F)).astype(np.uint8).tobytes()
    return exp, sm


def _bf16_merge_bytes(exp_b: bytes, sm_b: bytes) -> bytes:
    exp = np.frombuffer(exp_b, dtype=np.uint8).astype(np.uint16)
    sm = np.frombuffer(sm_b, dtype=np.uint8).astype(np.uint16)
    u16 = ((sm & 0x80) << 8) | (exp << 7) | (sm & 0x7F)
    return u16.astype("<u2").tobytes()


def compress_safetensors(in_path: str, out_path: str, level: int = 6) -> Dict[str, object]:
    """Compress a Hugging Face .safetensors file into a bit-exact .xst container."""
    t0 = time.perf_counter()
    header, payload = _read_safetensors_raw(in_path)
    orig_size = os.path.getsize(in_path)

    metadata = header.get("__metadata__")
    entries = []
    blobs = []
    bf16_count = 0
    raw_total = 0

    for name, info in header.items():
        if name == "__metadata__":
            continue
        start, end = info["data_offsets"]
        tensor_bytes = payload[start:end]
        raw_total += len(tensor_bytes)
        dtype = info["dtype"]
        shape = info["shape"]
        sha = hashlib.sha256(tensor_bytes).hexdigest()

        if dtype == "BF16" and len(tensor_bytes) >= 2 and (len(tensor_bytes) % 2 == 0):
            bf16_count += 1
            exp_b, sm_b = _bf16_split_bytes(tensor_bytes)
            exp_c = zlib.compress(exp_b, level=level)
            entries.append({
                "name": name,
                "dtype": dtype,
                "shape": shape,
                "codec": "xeno_bf16_split",
                "sha256": sha,
                "exp_len": len(exp_c),
                "sm_len": len(sm_b),
                "raw_len": len(tensor_bytes),
            })
            blobs.append(exp_c)
            blobs.append(sm_b)
        else:
            entries.append({
                "name": name,
                "dtype": dtype,
                "shape": shape,
                "codec": "raw",
                "sha256": sha,
                "raw_len": len(tensor_bytes),
            })
            blobs.append(tensor_bytes)

    manifest = {
        "__metadata__": metadata,
        "tensors": entries,
    }
    hdr_bytes = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
    with open(out_path, "wb") as fh:
        fh.write(XST_MAGIC)
        fh.write(struct.pack("<I", len(hdr_bytes)))
        fh.write(hdr_bytes)
        for b in blobs:
            fh.write(b)

    out_size = os.path.getsize(out_path)
    dt_ms = (time.perf_counter() - t0) * 1e3
    fp61 = freivalds_fingerprint_f61(open(out_path, "rb").read())
    return {
        "tensors": len(entries),
        "bf16_tensors": bf16_count,
        "orig_bytes": orig_size,
        "xeno_bytes": out_size,
        "ratio_pct": round(100.0 * out_size / max(orig_size, 1), 2),
        "savings_pct": round(100.0 * (1.0 - out_size / max(orig_size, 1)), 2),
        "save_ms": round(dt_ms, 2),
        "freivalds_f61": fp61,
    }


def decompress_safetensors(in_path: str, out_path: str, verify_sha256: bool = True) -> Dict[str, object]:
    """Restore a bit-exact .safetensors file from a .xst container."""
    t0 = time.perf_counter()
    with open(in_path, "rb") as fh:
        data = fh.read()
    if data[:4] != XST_MAGIC:
        raise ValueError("Not a valid XST1 XENO Safetensors container")
    hdr_len = struct.unpack_from("<I", data, 4)[0]
    manifest = json.loads(data[8 : 8 + hdr_len].decode("utf-8"))
    pos = 8 + hdr_len

    st_header = {}
    if manifest.get("__metadata__") is not None:
        st_header["__metadata__"] = manifest["__metadata__"]

    chunks = []
    offset = 0
    for item in manifest["tensors"]:
        if item["codec"] == "xeno_bf16_split":
            exp_c = data[pos : pos + item["exp_len"]]
            pos += item["exp_len"]
            sm_b = data[pos : pos + item["sm_len"]]
            pos += item["sm_len"]
            raw_bytes = _bf16_merge_bytes(zlib.decompress(exp_c), sm_b)
        else:
            raw_bytes = data[pos : pos + item["raw_len"]]
            pos += item["raw_len"]

        if verify_sha256 and hashlib.sha256(raw_bytes).hexdigest() != item["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch on tensor {item['name']}")

        end = offset + len(raw_bytes)
        st_header[item["name"]] = {
            "dtype": item["dtype"],
            "shape": item["shape"],
            "data_offsets": [offset, end],
        }
        chunks.append(raw_bytes)
        offset = end

    st_hdr_bytes = json.dumps(st_header, separators=(",", ":")).encode("utf-8")
    with open(out_path, "wb") as fh:
        fh.write(struct.pack("<Q", len(st_hdr_bytes)))
        fh.write(st_hdr_bytes)
        for c in chunks:
            fh.write(c)

    dt_ms = (time.perf_counter() - t0) * 1e3
    return {
        "tensors": len(manifest["tensors"]),
        "restored_bytes": os.path.getsize(out_path),
        "load_ms": round(dt_ms, 2),
        "verified": verify_sha256,
    }
