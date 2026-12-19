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


def heal_case(exe, tmp):
    # 6 data + 3 parity shards, two payloads corrupted: plain decode takes the
    # first K shards and fails, heal tries K-subsets until SHA-256 matches.
    rng = random.Random(20261220)
    original = rng.randbytes(300000)
    src = tmp / "heal.bin"
    src.write_bytes(original)
    prefix = tmp / "heal_shard"
    assert run(exe, "encode", src, 6, 3, prefix).returncode == 0
    shards = [Path(f"{prefix}.{i}") for i in range(9)]
    for i in (1, 4):
        d = bytearray(shards[i].read_bytes())
        d[-3] ^= 0x80
        shards[i].write_bytes(bytes(d))
    out = tmp / "heal_out.bin"
    r = run(exe, "decode", out, *shards)
    assert r.returncode != 0 and not out.exists()
    r = run(exe, "heal", out, *shards)
    assert r.returncode == 0, (r.returncode, r.stderr)
    assert out.read_bytes() == original, "healed file differs"
    print("PASS heal: 2 corrupted shards of 9 -> byte-exact after trying K-subsets")

    # A missing shard file is skipped by header validation: heal still works.
    out2 = tmp / "heal_out2.bin"
    r = run(exe, "heal", out2, *[p for i, p in enumerate(shards) if i != 0])
    assert r.returncode == 0
    assert out2.read_bytes() == original
    print("PASS heal: one shard missing (8 given) -> byte-exact")

    # Too much loss (4 corrupted of 9, K=6): no K-subset is fully valid.
    for i in (2, 5, 6, 8):
        d = bytearray(shards[i].read_bytes())
        d[-5] ^= 0x11
        shards[i].write_bytes(bytes(d))
    out3 = tmp / "heal_out3.bin"
    r = run(exe, "heal", out3, *shards)
    assert r.returncode != 0
    assert not out3.exists()
    print("PASS heal: 4 corrupted shards (only 5 valid, K=6) -> refused, nothing written")


def regen_case(exe, tmp):
    # Regenerate ONE shard from any K others, bit-identical to the original.
    rng = random.Random(20261221)
    original = rng.randbytes(120000)
    src = tmp / "regen.bin"
    src.write_bytes(original)
    prefix = tmp / "regen_shard"
    assert run(exe, "encode", src, 4, 2, prefix).returncode == 0
    shards = [Path(f"{prefix}.{i}") for i in range(6)]
    saved = {i: shards[i].read_bytes() for i in range(6)}
    for target in (0, 3, 5):  # data shard, data shard, parity shard
        others = [p for i, p in enumerate(shards) if i != target]
        out = tmp / f"regen_{target}.shard"
        r = run(exe, "regen", out, target, *others)
        assert r.returncode == 0, (target, r.returncode, r.stderr)
        assert out.read_bytes() == saved[target], f"regenerated shard {target} differs"
    print("PASS regen: shards 0 (data), 3 (data), 5 (parity) rebuilt bit-identically from the other 5")
    # Out-of-range target and too few shards rejected.
    r = run(exe, "regen", tmp / "x.shard", 6, *shards)
    assert r.returncode != 0
    r = run(exe, "regen", tmp / "y.shard", 0, *shards[:3])
    assert r.returncode != 0
    print("PASS regen: out-of-range target and < K shards rejected")


def main():
    exe = sys.argv[1]
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        encode_decode_case(exe, tmp, "ec4x2", 1_000_000, 4, 2, {1, 4}, 20261218)
        encode_decode_case(exe, tmp, "ec6x3", 600_001, 6, 3, {2, 4, 7}, 20261219)
        hostile_header_case(exe, tmp)
        heal_case(exe, tmp)
        regen_case(exe, tmp)
        r = run(exe, "selfcheck")
        assert r.returncode == 0 and "GMUL PASS" in r.stdout
        print("PASS selfcheck: AVX2 GF(256) multiply-accumulate equals the scalar table")
    print("ALL ERASURE-CODING TESTS PASS")


if __name__ == "__main__":
    main()
