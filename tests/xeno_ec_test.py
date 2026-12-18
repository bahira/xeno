"""Erasure-coded shard recovery tests for tools/xeno_ec.c.

Real byte-loss scenarios: encode a file into K data + M Cauchy parity shards,
then reconstruct from any K surviving shards (including parity shards) and
verify memcmp-exact recovery; dropping below K shards or using corrupted
payloads must fail and write nothing.
"""
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def run(exe, *args):
    cmd = [str(exe)] + [str(a) for a in args]
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(r.stdout, end="")
    if r.stderr:
        print(r.stderr, end="")
    return r


def encode_decode_case(exe, tmp, name, size, K, M, drop, seed):
    rng = random.Random(seed)
    original = rng.randbytes(size)
    src = tmp / f"{name}.bin"
    src.write_bytes(original)
    prefix = tmp / f"{name}_shard"
    r = run(exe, "encode", src, K, M, prefix)
    assert r.returncode == 0, r.returncode
    shards = [Path(f"{prefix}.{i}") for i in range(K + M)]
    assert all(p.exists() for p in shards)

    survivors = [p for i, p in enumerate(shards) if i not in drop]
    assert len(survivors) == K, len(survivors)
    out = tmp / f"{name}_out.bin"
    r = run(exe, "decode", out, *survivors)
    assert r.returncode == 0, (r.returncode, r.stderr)
    assert out.read_bytes() == original, "rebuilt file differs from original"
    print(f"PASS {name}: {size} bytes rebuilt byte-exact from {K}/{K + M} shards "
          f"(lost shards {sorted(drop)}, stored total {sum(p.stat().st_size for p in shards)} bytes)")

    # Below K shards: must fail and write nothing.
    out_short = tmp / f"{name}_short.bin"
    r = run(exe, "decode", out_short, *survivors[:-1])
    assert r.returncode != 0
    assert not out_short.exists()
    print(f"PASS {name}: {len(survivors) - 1} shards (< K) rejected, nothing written")

    # Corrupted payload used in reconstruction: SHA-256 check must reject it.
    bad = tmp / f"{name}_bad"
    corrupted = tmp / f"{name}_corrupt.bin"
    data = bytearray(survivors[0].read_bytes())
    data[-7] ^= 0x40
    corrupted.write_bytes(bytes(data))
    out_bad = tmp / f"{name}_bad_out.bin"
    r = run(exe, "decode", out_bad, corrupted, *survivors[1:])
    assert r.returncode != 0, r.returncode
    assert "MISMATCH" in r.stdout
    assert not out_bad.exists()
    print(f"PASS {name}: corrupted surviving shard rejected by SHA-256, nothing written")


def hostile_header_case(exe, tmp):
    # A crafted 56-byte header claiming a 2^40-byte shard must be rejected
    # before any allocation, and nothing may be written.
    h = bytearray(56)
    h[:4] = b"XEC1"
    h[4], h[5], h[6] = 4, 2, 0
    struct.pack_into("<QQ", h, 8, 1 << 40, 1 << 40)
    p = tmp / "hostile.0"
    p.write_bytes(bytes(h) + b"\x00" * 16)
    out = tmp / "hostile_out.bin"
    r = run(exe, "decode", out, p)
    assert r.returncode != 0, r.returncode
    assert "bad header" in r.stderr or "no valid shard" in r.stderr
    assert not out.exists()
    print("PASS hostile header (declared 2^40-byte shards) rejected before allocation")


def main():
    exe = sys.argv[1]
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        encode_decode_case(exe, tmp, "ec4x2", 1_000_000, 4, 2, {1, 4}, 20261218)
        encode_decode_case(exe, tmp, "ec6x3", 600_001, 6, 3, {2, 4, 7}, 20261219)
        hostile_header_case(exe, tmp)
    print("ALL ERASURE-CODING TESTS PASS")


if __name__ == "__main__":
    main()
