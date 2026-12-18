"""Merkle page seal tests for tools/xeno_seal.c.

Independent Python reference of the domain-separated tree (leaf = SHA256(00||chunk),
node = SHA256(01||left||right), odd node carried up), manifest layout checks,
inclusion proof verification via check-proof, tamper localization, hostile manifests.
"""
import hashlib
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def run(exe, *args):
    r = subprocess.run([str(exe)] + [str(a) for a in args],
                       capture_output=True, text=True)
    print(r.stdout, end="")
    if r.stderr:
        print(r.stderr, end="")
    return r


def leaf(data: bytes) -> bytes:
    return hashlib.sha256(b"\x00" + data).digest()


def node(l: bytes, r: bytes) -> bytes:
    return hashlib.sha256(b"\x01" + l + r).digest()


def ref_root(leaves):
    if not leaves:
        return hashlib.sha256(b"").digest()
    cur = list(leaves)
    while len(cur) > 1:
        nxt = []
        for i in range(0, len(cur), 2):
            nxt.append(node(cur[i], cur[i + 1]) if i + 1 < len(cur) else cur[i])
        cur = nxt
    return cur[0]


def ref_siblings(leaves, idx):
    cur = list(leaves)
    ci = idx
    out = []
    while len(cur) > 1:
        sib = ci ^ 1
        if sib < len(cur):
            out.append(cur[sib])
        nxt = []
        for i in range(0, len(cur), 2):
            nxt.append(node(cur[i], cur[i + 1]) if i + 1 < len(cur) else cur[i])
        cur = nxt
        ci //= 2
    return out


def parse_manifest(data: bytes):
    assert data[:4] == b"XSL1"
    ver, cs, n, flags = struct.unpack_from("<4I", data, 4)
    res, fsz = struct.unpack_from("<QQ", data, 20)
    root = data[36:68]
    assert ver == 1 and flags == 0 and res == 0
    assert len(data) == 68 + 32 * n
    leaves = [data[68 + 32 * i:100 + 32 * i] for i in range(n)]
    return dict(cs=cs, n=n, fsz=fsz, root=root, leaves=leaves)


def main():
    exe = sys.argv[1]
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        rng = random.Random(20261218)
        # Mixed compressible + random payload, 100003 bytes -> 25 chunks @4096
        payload = (b"xeno merkle seal" * 3000 + rng.randbytes(30000)
                   + bytes(range(256)) * 180)[:100003]
        src = tmp / "weights.bin"
        src.write_bytes(payload)
        man = tmp / "weights.xsl"
        cs = 4096
        n = (len(payload) + cs - 1) // cs

        r = run(exe, "seal", src, man, cs)
        assert r.returncode == 0 and "SEAL PASS" in r.stdout, (r.returncode, r.stderr)
        mdata = man.read_bytes()
        m = parse_manifest(mdata)
        exp_leaves = [leaf(payload[i * cs:(i + 1) * cs]) for i in range(n)]
        assert m["n"] == n and m["cs"] == cs and m["fsz"] == len(payload)
        assert m["leaves"] == exp_leaves, "leaf hashes differ from Python reference"
        exp_root = ref_root(exp_leaves)
        assert m["root"] == exp_root, "root differs from Python reference"
        print(f"parsed XSL1: {n} leaves, chunk_size={cs}, manifest={len(mdata)} bytes, "
              f"root matches Python reference {exp_root.hex()[:16]}...")

        r = run(exe, "verify", src, man)
        assert r.returncode == 0 and "VERIFY PASS" in r.stdout
        assert f"{n}/{n} chunks match" in r.stdout
        print(f"PASS verify all {n}/{n} chunks match")

        # spot + inclusion proof for first, middle, last
        for idx in (0, n // 2, n - 1):
            r = run(exe, "spot", src, man, idx)
            assert r.returncode == 0 and "SPOT PASS" in r.stdout, (idx, r.returncode)
            r = run(exe, "proof", man, idx)
            assert r.returncode == 0 and "PROOF PASS" in r.stdout
            lines = r.stdout.splitlines()
            hdr = lines[0]
            kv = dict(p.split("=", 1) for p in hdr.split()[1:])
            sibs = [ln.split()[1] for ln in lines if ln.startswith("SIB ")]
            assert kv["root"] == exp_root.hex()
            assert kv["leaf"] == exp_leaves[idx].hex()
            assert sibs == [s.hex() for s in ref_siblings(exp_leaves, idx)]
            r = run(exe, "check-proof", kv["leaf"], idx, n, kv["root"], *sibs)
            assert r.returncode == 0 and "CHECK PASS" in r.stdout, (idx, r.stdout)
            # Wrong leaf must fail.
            badleaf = bytes([exp_leaves[idx][0] ^ 1]) + exp_leaves[idx][1:]
            r = run(exe, "check-proof", badleaf.hex(), idx, n, kv["root"], *sibs)
            assert r.returncode != 0 and "CHECK FAIL" in r.stdout
            print(f"PASS spot/proof/check-proof chunk {idx} ({len(sibs)} siblings)")

        # Tamper chunk 7 and chunk 19 -> verify localizes both, spot fails on 7 only.
        tampered = bytearray(payload)
        tampered[7 * cs + 100] ^= 0xFF
        tampered[19 * cs + 1] ^= 0x01
        badf = tmp / "tampered.bin"
        badf.write_bytes(bytes(tampered))
        r = run(exe, "verify", badf, man)
        assert r.returncode != 0 and "VERIFY FAIL" in r.stdout
        assert "2/" in r.stdout and str(n) in r.stdout
        mis = [ln for ln in r.stdout.splitlines() if "MISMATCH" in ln]
        assert len(mis) == 2 and "chunk 7" in mis[0] and "chunk 19" in mis[1], mis
        r = run(exe, "spot", badf, man, 7)
        assert r.returncode != 0 and "SPOT FAIL" in r.stdout
        r = run(exe, "spot", badf, man, 8)
        assert r.returncode == 0 and "SPOT PASS" in r.stdout
        print("PASS tampered chunks 7+19 localized; spot 7 fails, spot 8 passes")

        # Wrong file size rejected.
        small = tmp / "small.bin"
        small.write_bytes(payload[:-10])
        r = run(exe, "verify", small, man)
        assert r.returncode != 0 and "size" in (r.stdout + r.stderr).lower()
        r = run(exe, "spot", small, man, 0)
        assert r.returncode != 0
        print("PASS wrong file size rejected by verify/spot")

        # Empty file.
        empty = tmp / "empty.bin"
        empty.write_bytes(b"")
        eman = tmp / "empty.xsl"
        r = run(exe, "seal", empty, eman)
        assert r.returncode == 0 and "SEAL PASS" in r.stdout
        em = parse_manifest(eman.read_bytes())
        assert em["n"] == 0 and em["fsz"] == 0 and em["root"] == hashlib.sha256(b"").digest()
        r = run(exe, "verify", empty, eman)
        assert r.returncode == 0 and "VERIFY PASS" in r.stdout
        r = run(exe, "spot", empty, eman, 0)
        assert r.returncode != 0
        print("PASS empty file: 0 leaves, empty-hash root, verify PASS, spot rejected")

        # Hostile manifests.
        hostile = []
        h = bytearray(mdata)
        h[36] ^= 0x01
        hostile.append(("root byte flipped", bytes(h)))
        h = bytearray(mdata)
        struct.pack_into("<I", h, 12, n + 1)
        hostile.append(("leaf count inflated", bytes(h)))
        h = bytearray(mdata)
        struct.pack_into("<I", h, 8, 0)
        hostile.append(("chunk_size 0", bytes(h)))
        h = bytearray(mdata)
        struct.pack_into("<I", h, 12, 0xFFFFFFFF)
        hostile.append(("huge leaf count", bytes(h)))
        hostile.append(("manifest truncated", mdata[:-5]))
        h = bytearray(mdata)
        struct.pack_into("<Q", h, 28, len(payload) + 1)
        hostile.append(("file_size mismatch", bytes(h)))
        badm = tmp / "hostile.xsl"
        for label, blob in hostile:
            badm.write_bytes(blob)
            r = run(exe, "verify", src, badm)
            assert r.returncode != 0, label
            print(f"PASS hostile manifest rejected: {label}")
    print("ALL SEAL TESTS PASS")


if __name__ == "__main__":
    main()
