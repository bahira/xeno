"""Content-addressed, v7-compressed Radix prefix KV cache for multi-agent serving.

Motivated by the serving economics of 1M-context Pro-orchestrator + Flash-subagent
workloads (shared system/repo prefixes reused across many divergent subagents),
this module provides:

- Deterministic chained SHA-256 block hashing (``block_hash``) so a 1-token
  mutation invalidates all downstream blocks with zero false prefix collisions.
- Lossless BF16 block compression via ``xeno_py.v7`` (flattening via ``ravel()``
  and falling back to ``"raw"`` when a block is smaller than the codec's
  16,384-element block size or incompressible, guaranteeing ``stored <= raw``).
- Optional per-block hybrid state checkpoints (e.g. LFM3 short-conv ring state)
  stored alongside K/V blocks so hybrid architectures also get prefix hits.
- Leaf-first prefix-aware LRU eviction under ``max_compressed_bytes`` (never
  orphans a live child block).
- Self-contained disk vault persistence (``save`` / ``load``) with SHA-256
  payload integrity verification (1-bit corruption raises ``ValueError``).
- Honest telemetry and cost-savings estimates against configurable input vs
  cached-input rates.

Pure Python + NumPy + ``xeno_py.v7`` (no PyTorch or network required).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import struct
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from . import v7 as _v7
except Exception:  # pragma: no cover - graceful fallback when native codec unavailable
    _v7 = None

_VAULT_MAGIC = b"XPKV"
_VAULT_VERSION = 1
_ROOT_HASH = b"\x00" * 32


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    """Convert float32 array to BF16 uint16 bit-patterns (round-to-nearest-even)."""
    arr = np.ascontiguousarray(x, dtype=np.float32)
    u32 = arr.view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    # Preserve NaN payloads without wrapping into Inf on overflow.
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounded = np.where(is_nan, u32 | np.uint32(0x00400000), u32 + rounding_bias)
    return (rounded >> np.uint32(16)).astype(np.uint16)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    """Convert BF16 uint16 bit-patterns back to float32."""
    arr = np.ascontiguousarray(u16, dtype=np.uint16)
    return (arr.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _as_bf16_u16(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr)
    if a.dtype == np.uint16:
        return np.ascontiguousarray(a)
    if a.dtype in (np.float32, np.float64, np.float16):
        return f32_to_bf16_u16(a.astype(np.float32, copy=False))
    raise TypeError(f"Expected uint16 (BF16) or float array, got dtype={a.dtype}")


def _sha256_bytes(*parts: bytes) -> bytes:
    h = hashlib.sha256()
    for p in parts:
        h.update(p)
    return h.digest()


def block_hash(
    parent_hash: Optional[bytes],
    token_block: Sequence[int] | np.ndarray,
    salt: bytes = b"",
) -> str:
    """Compute chained SHA-256 hex digest for a fixed-size token block."""
    if parent_hash is None:
        parent = _ROOT_HASH
    elif isinstance(parent_hash, str):
        parent = bytes.fromhex(parent_hash)
    else:
        parent = bytes(parent_hash)
    if len(parent) != 32:
        raise ValueError(f"parent_hash must be 32 bytes, got {len(parent)}")
    toks = np.ascontiguousarray(token_block, dtype=np.int64).tobytes()
    salt_b = bytes(salt)
    return _sha256_bytes(
        parent,
        struct.pack("<Q", len(salt_b)),
        salt_b,
        struct.pack("<Q", len(toks)),
        toks,
    ).hex()


def _encode_u16_payload(
    u16_flat: np.ndarray, *, compress: bool
) -> Tuple[str, bytes, bytes]:
    """Encode a contiguous 1D uint16 array losslessly.

    Always flattens before calling ``xeno_py.v7`` (avoiding multi-dim ``np.pad``
    expansion in ``v7._compress``) and falls back to ``"raw"`` if the encoded
    size does not strictly improve over raw bytes.
    """
    flat = np.ascontiguousarray(u16_flat, dtype=np.uint16).ravel()
    raw = flat.tobytes()
    if compress and _v7 is not None and flat.size > 0:
        try:
            comp_arr, off_bytes = _v7.compress_bf16(flat)
            comp_bytes = np.ascontiguousarray(comp_arr, dtype=np.uint8).tobytes()
            if len(comp_bytes) + len(off_bytes) < len(raw):
                return "v7", comp_bytes, off_bytes
        except Exception:
            pass
    return "raw", raw, b""


def _decode_u16_payload(
    codec: str,
    payload: bytes,
    offsets: bytes,
    n_elems: int,
    shape: Tuple[int, ...],
) -> np.ndarray:
    if codec == "v7":
        if _v7 is None:
            raise RuntimeError("xeno_py.v7 is required to decode a v7-compressed block")
        buf = np.frombuffer(payload, dtype=np.uint8)
        out = _v7.decompress_bf16(buf, offsets, n_elems)
        return np.asarray(out, dtype=np.uint16).reshape(shape).copy()
    if codec == "raw":
        out = np.frombuffer(payload, dtype=np.uint16, count=n_elems)
        return out.reshape(shape).copy()
    raise ValueError(f"Unknown block codec: {codec!r}")


@dataclass
class PrefixKVBlock:
    """Single content-addressed Radix KV block."""

    digest: str
    parent: Optional[str]
    kv_codec: str
    k_shape: Tuple[int, ...]
    v_shape: Tuple[int, ...]
    kv_payload: bytes
    kv_offsets: bytes
    kv_sha256: str
    raw_bytes: int
    n_tokens: int
    conv_codec: Optional[str] = None
    conv_shape: Optional[Tuple[int, ...]] = None
    conv_payload: bytes = b""
    conv_offsets: bytes = b""
    conv_sha256: Optional[str] = None
    last_access: int = 0
    children: set[str] = field(default_factory=set)

    @property
    def stored_bytes(self) -> int:
        return (
            len(self.kv_payload)
            + len(self.kv_offsets)
            + len(self.conv_payload)
            + len(self.conv_offsets)
        )

    def verify_integrity(self) -> None:
        got_kv = _sha256_bytes(self.kv_payload, self.kv_offsets).hex()
        if got_kv != self.kv_sha256:
            raise ValueError(
                f"KV block {self.digest[:12]} integrity check failed: "
                f"expected {self.kv_sha256[:12]}, got {got_kv[:12]}"
            )
        if self.conv_sha256 is not None:
            got_conv = _sha256_bytes(self.conv_payload, self.conv_offsets).hex()
            if got_conv != self.conv_sha256:
                raise ValueError(
                    f"Conv checkpoint {self.digest[:12]} integrity check failed: "
                    f"expected {self.conv_sha256[:12]}, got {got_conv[:12]}"
                )


class XenoPrefixKVCache:
    """Compressed content-addressed Radix prefix KV cache."""

    def __init__(
        self,
        block_tokens: int = 16,
        max_compressed_bytes: Optional[int] = None,
        compress: bool = True,
        tomography_active_groups: Optional[Sequence[bool]] = None,
    ) -> None:
        if block_tokens <= 0:
            raise ValueError(f"block_tokens must be > 0, got {block_tokens}")
        if max_compressed_bytes is not None and max_compressed_bytes < 0:
            raise ValueError("max_compressed_bytes must be >= 0 or None")
        self.block_tokens = int(block_tokens)
        self.max_compressed_bytes = (
            None if max_compressed_bytes is None else int(max_compressed_bytes)
        )
        self.compress = bool(compress)
        self.tomography_active_groups: Optional[Tuple[bool, ...]] = (
            None
            if tomography_active_groups is None
            else tuple(bool(x) for x in tomography_active_groups)
        )

        self.blocks: Dict[str, PrefixKVBlock] = {}
        self.roots: set[str] = set()
        self._tick: int = 0
        self._stored_bytes: int = 0
        self._raw_bytes: int = 0
        self._evictions: int = 0

        self._total_queries: int = 0
        self._total_prompt_tokens: int = 0
        self._total_cached_tokens: int = 0

    def should_cache_group(self, group_idx: int) -> bool:
        """Return False when tomography marks a local group as bypassed."""
        if self.tomography_active_groups is None:
            return True
        if group_idx < 0 or group_idx >= len(self.tomography_active_groups):
            raise IndexError(f"group_idx {group_idx} out of range")
        return self.tomography_active_groups[group_idx]

    def _next_tick(self) -> int:
        self._tick += 1
        return self._tick

    def _full_block_hashes(
        self, token_ids: Sequence[int] | np.ndarray, salt: bytes
    ) -> List[str]:
        toks = np.asarray(token_ids, dtype=np.int64).ravel()
        n_full = int(toks.size // self.block_tokens)
        hashes: List[str] = []
        parent: Optional[str] = None
        for i in range(n_full):
            start = i * self.block_tokens
            h = block_hash(parent, toks[start : start + self.block_tokens], salt=salt)
            hashes.append(h)
            parent = h
        return hashes

    def _evict_if_needed(self, protected: Optional[set[str]] = None) -> int:
        if self.max_compressed_bytes is None:
            return 0
        prot = protected or set()
        evicted = 0
        while self._stored_bytes > self.max_compressed_bytes and self.blocks:
            # Always evict LRU leaf blocks first so live children are never orphaned.
            leaves = [
                blk
                for d, blk in self.blocks.items()
                if not blk.children and d not in prot
            ]
            if not leaves:
                leaves = [blk for blk in self.blocks.values() if not blk.children]
            if not leaves:
                break
            victim = min(leaves, key=lambda b: (b.last_access, b.digest))
            self._remove_leaf(victim.digest)
            evicted += 1
        return evicted

    def _remove_leaf(self, digest: str) -> None:
        blk = self.blocks.pop(digest)
        self._stored_bytes -= blk.stored_bytes
        self._raw_bytes -= blk.raw_bytes
        self._evictions += 1
        if blk.parent is None:
            self.roots.discard(digest)
        else:
            parent_blk = self.blocks.get(blk.parent)
            if parent_blk is not None:
                parent_blk.children.discard(digest)

    def insert_prefix(
        self,
        token_ids: Sequence[int] | np.ndarray,
        k_blocks: Sequence[np.ndarray],
        v_blocks: Sequence[np.ndarray],
        conv_states: Optional[Sequence[Optional[np.ndarray]]] = None,
        salt: bytes = b"",
    ) -> Dict[str, Any]:
        """Insert full prefix blocks into the Radix cache.

        Already-cached blocks are reused without re-encoding.
        """
        hashes = self._full_block_hashes(token_ids, salt=salt)
        if len(k_blocks) != len(hashes) or len(v_blocks) != len(hashes):
            raise ValueError(
                f"Expected {len(hashes)} K/V blocks for {len(token_ids)} tokens "
                f"(block_tokens={self.block_tokens}), got k={len(k_blocks)}, v={len(v_blocks)}"
            )
        if conv_states is not None and len(conv_states) != len(hashes):
            raise ValueError(
                f"conv_states length {len(conv_states)} != {len(hashes)} blocks"
            )

        inserted = 0
        reused = 0
        parent: Optional[str] = None
        path_hashes: set[str] = set()
        now = self._next_tick()

        for i, digest in enumerate(hashes):
            path_hashes.add(digest)
            existing = self.blocks.get(digest)
            if existing is not None:
                existing.last_access = now
                reused += 1
                parent = digest
                continue

            k_u16 = _as_bf16_u16(k_blocks[i])
            v_u16 = _as_bf16_u16(v_blocks[i])
            kv_flat = np.concatenate([k_u16.ravel(), v_u16.ravel()])
            kv_codec, kv_payload, kv_offsets = _encode_u16_payload(
                kv_flat, compress=self.compress
            )
            kv_sha = _sha256_bytes(kv_payload, kv_offsets).hex()
            raw_bytes = k_u16.nbytes + v_u16.nbytes

            conv_codec: Optional[str] = None
            conv_shape: Optional[Tuple[int, ...]] = None
            conv_payload = b""
            conv_offsets = b""
            conv_sha: Optional[str] = None
            if conv_states is not None and conv_states[i] is not None:
                c_u16 = _as_bf16_u16(conv_states[i])  # type: ignore[arg-type]
                conv_shape = tuple(c_u16.shape)
                conv_codec, conv_payload, conv_offsets = _encode_u16_payload(
                    c_u16.ravel(), compress=self.compress
                )
                conv_sha = _sha256_bytes(conv_payload, conv_offsets).hex()
                raw_bytes += c_u16.nbytes

            blk = PrefixKVBlock(
                digest=digest,
                parent=parent,
                kv_codec=kv_codec,
                k_shape=tuple(k_u16.shape),
                v_shape=tuple(v_u16.shape),
                kv_payload=kv_payload,
                kv_offsets=kv_offsets,
                kv_sha256=kv_sha,
                raw_bytes=raw_bytes,
                n_tokens=self.block_tokens,
                conv_codec=conv_codec,
                conv_shape=conv_shape,
                conv_payload=conv_payload,
                conv_offsets=conv_offsets,
                conv_sha256=conv_sha,
                last_access=now,
            )
            self.blocks[digest] = blk
            self._stored_bytes += blk.stored_bytes
            self._raw_bytes += blk.raw_bytes
            if parent is None:
                self.roots.add(digest)
            else:
                self.blocks[parent].children.add(digest)
            inserted += 1
            parent = digest

        evicted = self._evict_if_needed(protected=path_hashes)
        return {
            "inserted_blocks": inserted,
            "reused_blocks": reused,
            "evicted_blocks": evicted,
            "compressed_bytes": self._stored_bytes,
            "raw_bytes": self._raw_bytes,
            "ratio": (self._stored_bytes / self._raw_bytes) if self._raw_bytes else 1.0,
        }

    def match_prefix(
        self,
        token_ids: Sequence[int] | np.ndarray,
        salt: bytes = b"",
    ) -> Dict[str, Any]:
        """Find longest contiguous cached prefix and update LRU timestamps."""
        toks = np.asarray(token_ids, dtype=np.int64).ravel()
        hashes = self._full_block_hashes(toks, salt=salt)
        matched: List[str] = []
        now = self._next_tick()
        for h in hashes:
            blk = self.blocks.get(h)
            if blk is None:
                break
            blk.last_access = now
            matched.append(h)

        matched_tokens = len(matched) * self.block_tokens
        prompt_tokens = int(toks.size)
        self._total_queries += 1
        self._total_prompt_tokens += prompt_tokens
        self._total_cached_tokens += matched_tokens
        return {
            "matched_tokens": matched_tokens,
            "matched_blocks": len(matched),
            "block_hashes": matched,
            "hit_ratio": (matched_tokens / prompt_tokens) if prompt_tokens else 0.0,
        }

    def fetch_prefix(
        self,
        token_ids: Sequence[int] | np.ndarray,
        salt: bytes = b"",
        verify_hash: bool = True,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Dict[str, Any]]:
        """Decompress longest cached prefix bit-identically and verify integrity."""
        info = self.match_prefix(token_ids, salt=salt)
        if info["matched_blocks"] == 0:
            return None, None, None, info

        k_list: List[np.ndarray] = []
        v_list: List[np.ndarray] = []
        last_conv: Optional[np.ndarray] = None

        for idx, h in enumerate(info["block_hashes"]):
            blk = self.blocks[h]
            if verify_hash:
                blk.verify_integrity()
            k_n = int(np.prod(blk.k_shape))
            v_n = int(np.prod(blk.v_shape))
            flat = _decode_u16_payload(
                blk.kv_codec, blk.kv_payload, blk.kv_offsets, k_n + v_n, (k_n + v_n,)
            )
            k_list.append(flat[:k_n].reshape(blk.k_shape))
            v_list.append(flat[k_n:].reshape(blk.v_shape))
            if idx == info["matched_blocks"] - 1 and blk.conv_codec is not None:
                assert blk.conv_shape is not None
                c_n = int(np.prod(blk.conv_shape))
                last_conv = _decode_u16_payload(
                    blk.conv_codec,
                    blk.conv_payload,
                    blk.conv_offsets,
                    c_n,
                    blk.conv_shape,
                )

        k_cat = np.concatenate(k_list, axis=0)
        v_cat = np.concatenate(v_list, axis=0)
        return k_cat, v_cat, last_conv, info

    def stats(self) -> Dict[str, Any]:
        token_hit_rate = (
            self._total_cached_tokens / self._total_prompt_tokens
            if self._total_prompt_tokens
            else 0.0
        )
        return {
            "blocks": len(self.blocks),
            "roots": len(self.roots),
            "block_tokens": self.block_tokens,
            "compressed_bytes": self._stored_bytes,
            "raw_bytes": self._raw_bytes,
            "compression_ratio": (
                self._stored_bytes / self._raw_bytes if self._raw_bytes else 1.0
            ),
            "evictions": self._evictions,
            "total_queries": self._total_queries,
            "total_prompt_tokens": self._total_prompt_tokens,
            "total_cached_tokens": self._total_cached_tokens,
            "token_hit_rate": token_hit_rate,
        }

    def estimate_cost_savings(
        self,
        input_price_per_m: float = 0.30,
        cached_price_per_m: float = 0.006,
    ) -> Dict[str, float]:
        """Estimate input-token cost savings from observed cache hit rate."""
        total = float(self._total_prompt_tokens)
        cached = float(self._total_cached_tokens)
        uncached = max(0.0, total - cached)
        baseline = (total / 1e6) * input_price_per_m
        actual = (uncached / 1e6) * input_price_per_m + (cached / 1e6) * cached_price_per_m
        savings_abs = baseline - actual
        savings_ratio = (savings_abs / baseline) if baseline > 0 else 0.0
        return {
            "baseline_cost": baseline,
            "cached_cost": actual,
            "savings_abs": savings_abs,
            "savings_ratio": savings_ratio,
        }

    def save(self, path: str | Path, *, dontneed: bool = False) -> Path:
        """Persist the entire compressed Radix cache into a self-contained vault file."""
        out_path = Path(path)
        manifest_blocks: List[Dict[str, Any]] = []
        blob_parts: List[bytes] = []
        offset = 0

        for digest, blk in sorted(self.blocks.items()):
            kv_p_off = offset
            blob_parts.append(blk.kv_payload)
            offset += len(blk.kv_payload)

            kv_o_off = offset
            blob_parts.append(blk.kv_offsets)
            offset += len(blk.kv_offsets)

            c_p_off = offset
            blob_parts.append(blk.conv_payload)
            offset += len(blk.conv_payload)

            c_o_off = offset
            blob_parts.append(blk.conv_offsets)
            offset += len(blk.conv_offsets)

            manifest_blocks.append(
                {
                    "digest": digest,
                    "parent": blk.parent,
                    "kv_codec": blk.kv_codec,
                    "k_shape": list(blk.k_shape),
                    "v_shape": list(blk.v_shape),
                    "kv_p": [kv_p_off, len(blk.kv_payload)],
                    "kv_o": [kv_o_off, len(blk.kv_offsets)],
                    "kv_sha256": blk.kv_sha256,
                    "raw_bytes": blk.raw_bytes,
                    "n_tokens": blk.n_tokens,
                    "conv_codec": blk.conv_codec,
                    "conv_shape": list(blk.conv_shape) if blk.conv_shape is not None else None,
                    "conv_p": [c_p_off, len(blk.conv_payload)],
                    "conv_o": [c_o_off, len(blk.conv_offsets)],
                    "conv_sha256": blk.conv_sha256,
                    "last_access": blk.last_access,
                }
            )

        manifest = {
            "version": _VAULT_VERSION,
            "block_tokens": self.block_tokens,
            "max_compressed_bytes": self.max_compressed_bytes,
            "compress": self.compress,
            "tick": self._tick,
            "evictions": self._evictions,
            "total_queries": self._total_queries,
            "total_prompt_tokens": self._total_prompt_tokens,
            "total_cached_tokens": self._total_cached_tokens,
            "blocks": manifest_blocks,
        }
        manifest_bytes = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
        blob = b"".join(blob_parts)
        vault_sha = _sha256_bytes(manifest_bytes, blob)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("wb") as f:
            f.write(_VAULT_MAGIC)
            f.write(struct.pack("<IQ", _VAULT_VERSION, len(manifest_bytes)))
            f.write(vault_sha)
            f.write(manifest_bytes)
            f.write(blob)
            if dontneed and hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                try:
                    f.flush()
                    os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass
        return out_path

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        verify_hash: bool = True,
        dontneed: bool = False,
    ) -> "XenoPrefixKVCache":
        """Load and integrity-verify a persisted Radix cache vault."""
        in_path = Path(path)
        with in_path.open("rb") as f:
            data = f.read()
            if dontneed and hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                try:
                    os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass
        header_len = 4 + 4 + 8 + 32
        if len(data) < header_len or data[:4] != _VAULT_MAGIC:
            raise ValueError("Invalid XenoPrefixKVCache vault header")
        version, manifest_len = struct.unpack("<IQ", data[4:16])
        if version != _VAULT_VERSION:
            raise ValueError(f"Unsupported vault version: {version}")
        expected_sha = data[16:48]
        m_end = header_len + manifest_len
        if m_end > len(data):
            raise ValueError("Truncated XenoPrefixKVCache vault manifest")
        manifest_bytes = data[header_len:m_end]
        blob = data[m_end:]
        if verify_hash and _sha256_bytes(manifest_bytes, blob) != expected_sha:
            raise ValueError("Vault SHA-256 integrity check failed")

        manifest = json.loads(manifest_bytes.decode("utf-8"))
        cache = cls(
            block_tokens=manifest["block_tokens"],
            max_compressed_bytes=manifest["max_compressed_bytes"],
            compress=manifest["compress"],
        )
        cache._tick = int(manifest.get("tick", 0))
        cache._evictions = int(manifest.get("evictions", 0))
        cache._total_queries = int(manifest.get("total_queries", 0))
        cache._total_prompt_tokens = int(manifest.get("total_prompt_tokens", 0))
        cache._total_cached_tokens = int(manifest.get("total_cached_tokens", 0))

        for entry in manifest["blocks"]:
            kp_off, kp_len = entry["kv_p"]
            ko_off, ko_len = entry["kv_o"]
            cp_off, cp_len = entry["conv_p"]
            co_off, co_len = entry["conv_o"]
            blk = PrefixKVBlock(
                digest=entry["digest"],
                parent=entry["parent"],
                kv_codec=entry["kv_codec"],
                k_shape=tuple(entry["k_shape"]),
                v_shape=tuple(entry["v_shape"]),
                kv_payload=blob[kp_off : kp_off + kp_len],
                kv_offsets=blob[ko_off : ko_off + ko_len],
                kv_sha256=entry["kv_sha256"],
                raw_bytes=int(entry["raw_bytes"]),
                n_tokens=int(entry["n_tokens"]),
                conv_codec=entry["conv_codec"],
                conv_shape=(
                    tuple(entry["conv_shape"]) if entry["conv_shape"] is not None else None
                ),
                conv_payload=blob[cp_off : cp_off + cp_len],
                conv_offsets=blob[co_off : co_off + co_len],
                conv_sha256=entry["conv_sha256"],
                last_access=int(entry["last_access"]),
            )
            if verify_hash:
                blk.verify_integrity()
            cache.blocks[blk.digest] = blk
            cache._stored_bytes += blk.stored_bytes
            cache._raw_bytes += blk.raw_bytes

        # Rebuild parent->child Radix links.
        for digest, blk in cache.blocks.items():
            if blk.parent is None:
                cache.roots.add(digest)
            else:
                parent_blk = cache.blocks.get(blk.parent)
                if parent_blk is not None:
                    parent_blk.children.add(digest)
                else:
                    raise ValueError(f"Orphaned block {digest[:12]} in vault")
        return cache

    def begin_tx(self) -> int:
        """Start a transactional insert session so cancelled runs roll back cleanly."""
        if not hasattr(self, "_tx_next"):
            self._tx_next = 1
            self._tx_logs: Dict[int, List[str]] = {}
        tx_id = self._tx_next
        self._tx_next += 1
        self._tx_logs[tx_id] = []
        return tx_id

    def insert_prefix_tx(
        self,
        tx_id: int,
        token_ids: Sequence[int] | np.ndarray,
        k_blocks: Sequence[np.ndarray],
        v_blocks: Sequence[np.ndarray],
        conv_states: Optional[Sequence[Optional[np.ndarray]]] = None,
        salt: bytes = b"",
    ) -> Dict[str, Any]:
        """Insert prefix blocks associated with an open transaction."""
        if not hasattr(self, "_tx_logs") or tx_id not in self._tx_logs:
            raise KeyError(f"Unknown or closed transaction id: {tx_id}")
        before = set(self.blocks.keys())
        res = self.insert_prefix(
            token_ids, k_blocks, v_blocks, conv_states=conv_states, salt=salt
        )
        added = [d for d in self.blocks.keys() if d not in before]
        self._tx_logs[tx_id].extend(added)
        return res

    def commit_tx(self, tx_id: int) -> int:
        """Commit a transaction, keeping all inserted blocks resident."""
        if not hasattr(self, "_tx_logs") or tx_id not in self._tx_logs:
            raise KeyError(f"Unknown or closed transaction id: {tx_id}")
        count = len(self._tx_logs.pop(tx_id))
        return count

    def rollback_tx(self, tx_id: int) -> int:
        """Roll back ONLY newly inserted blocks from an uncommitted transaction.

        Shared previously-committed prefix blocks are never disturbed.
        """
        if not hasattr(self, "_tx_logs") or tx_id not in self._tx_logs:
            raise KeyError(f"Unknown or closed transaction id: {tx_id}")
        pending = set(self._tx_logs.pop(tx_id))
        removed = 0
        # Repeatedly peel uncommitted leaf blocks so child-to-parent ordering is exact.
        while pending:
            progressed = False
            for d in list(pending):
                blk = self.blocks.get(d)
                if blk is None:
                    pending.discard(d)
                    progressed = True
                    continue
                if not blk.children:
                    self._remove_leaf(d)
                    pending.discard(d)
                    removed += 1
                    progressed = True
            if not progressed:
                # Remaining uncommitted nodes still have committed children; keep safe.
                break
        return removed


class ReasoningHistoryRestorer:
    """Restores client-stripped reasoning tokens to preserve Radix KV prefix hits.

    Many chat clients strip ``<think>...</think>`` / ``reasoning_content`` from
    assistant history on follow-up turns, which invalidates chained prefix hashes.
    Recording the mapping from stripped history hash to full token IDs recovers
    100% prefix reuse without changing user-visible messages.
    """

    def __init__(self, max_entries: int = 1024) -> None:
        self.max_entries = max(1, int(max_entries))
        self._store: Dict[str, List[int]] = {}
        self.restored_hits: int = 0
        self.passthroughs: int = 0

    @staticmethod
    def _history_key(turns: Sequence[Sequence[int] | np.ndarray]) -> str:
        h = hashlib.sha256()
        for t in turns:
            b = np.ascontiguousarray(t, dtype=np.int64).ravel().tobytes()
            h.update(struct.pack("<Q", len(b)))
            h.update(b)
        return h.hexdigest()

    def record(
        self,
        stripped_turns: Sequence[Sequence[int] | np.ndarray],
        full_token_ids: Sequence[int] | np.ndarray,
    ) -> str:
        """Record the full token sequence corresponding to stripped client turns."""
        key = self._history_key(stripped_turns)
        if len(self._store) >= self.max_entries and key not in self._store:
            oldest = next(iter(self._store))
            self._store.pop(oldest, None)
        self._store[key] = [int(x) for x in full_token_ids]
        return key

    def restore_or_passthrough(
        self,
        client_turns: Sequence[Sequence[int] | np.ndarray],
    ) -> Tuple[List[int], bool]:
        """Return ``(restored_full_token_ids, was_restored)``."""
        key = self._history_key(client_turns)
        hit = self._store.get(key)
        if hit is not None:
            self.restored_hits += 1
            return list(hit), True
        self.passthroughs += 1
        flat: List[int] = []
        for t in client_turns:
            flat.extend(int(x) for x in t)
        return flat, False


def _read_int_file(path: Path) -> Optional[int]:
    try:
        raw = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not raw or raw == "max":
        return None
    try:
        val = int(raw.splitlines()[0].strip())
    except ValueError:
        return None
    # Treat cgroup v1 sentinel (>= 2^60) as unlimited.
    if val <= 0 or val >= (1 << 60):
        return None
    return val


def detect_host_kv_budget_bytes(
    fraction: float = 0.25,
    headroom_bytes: int = 512 * 1024 * 1024,
    *,
    cgroup_v2_max_path: str | Path = "/sys/fs/cgroup/memory.max",
    cgroup_v2_cur_path: str | Path = "/sys/fs/cgroup/memory.current",
    cgroup_v1_max_path: str | Path = "/sys/fs/cgroup/memory/memory.limit_in_bytes",
    cgroup_v1_cur_path: str | Path = "/sys/fs/cgroup/memory/memory.usage_in_bytes",
    meminfo_path: str | Path = "/proc/meminfo",
) -> int:
    """Compute a safe host KV-cache byte budget respecting cgroup v2/v1 & MemAvailable."""
    candidates: List[int] = []

    cg2_max = _read_int_file(Path(cgroup_v2_max_path))
    if cg2_max is not None:
        cg2_cur = _read_int_file(Path(cgroup_v2_cur_path)) or 0
        candidates.append(max(0, cg2_max - cg2_cur))

    cg1_max = _read_int_file(Path(cgroup_v1_max_path))
    if cg1_max is not None:
        cg1_cur = _read_int_file(Path(cgroup_v1_cur_path)) or 0
        candidates.append(max(0, cg1_max - cg1_cur))

    try:
        for line in Path(meminfo_path).read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                parts = line.split()
                if len(parts) >= 2:
                    candidates.append(int(parts[1]) * 1024)
                break
    except (OSError, ValueError):
        pass

    if not candidates:
        return 0
    avail = min(candidates)
    usable = max(0, avail - int(headroom_bytes))
    return max(0, int(usable * float(fraction)))
