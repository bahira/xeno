"""AEAD vault envelope tests for tools/xeno_vault_cli.py (VLT1).

Round-trip bit-exactness across several chunks, then every reject path:
tampered chunk ciphertext, wrong KEK, reordered chunk list, corrupted
wrapped key, shredded manifest - each must fail with nothing written.
"""
import hashlib
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

CLI = Path(__file__).resolve().parent.parent / "tools" / "xeno_vault_cli.py"


def run(*args):
    r = subprocess.run([sys.executable, str(CLI)] + [str(a) for a in args],
                       capture_output=True, text=True)
    if r.stdout:
        print(r.stdout, end="")
    if r.stderr:
        print(r.stderr, end="")
    return r


def main():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        store = tmp / "store"
        kek, kek2 = tmp / "kek.bin", tmp / "kek2.bin"
        assert run("keygen", kek).returncode == 0
        assert run("keygen", kek2).returncode == 0
        assert len(kek.read_bytes()) == 32
        assert run("keygen", kek).returncode != 0, "keygen must not overwrite"

        payload = tmp / "weights.bin"
        data = (b"xeno vault: a chunk is either authentic or refused. " * 40000
                + os.urandom(50000))[:2 * (1 << 20) + 12345]
        payload.write_bytes(data)
        man = tmp / "w.vlt"
        r = run("seal", store, payload, man, kek)
        assert r.returncode == 0, r.stderr
        blob = man.read_bytes()
        assert blob[:4] == b"VLT1"
        n_chunks = struct.unpack_from("<I", blob, 16)[0]
        assert n_chunks == 3, n_chunks
        chunks = sorted(p.name for p in store.iterdir())
        assert len(chunks) == n_chunks, chunks
        # chunk names are sha256 of their ciphertext, and nothing is plaintext
        for name in chunks:
            ct = (store / name).read_bytes()
            assert hashlib.sha256(ct).hexdigest() == name
            assert data[:1 << 20] not in ct

        out = tmp / "out.bin"
        r = run("open", store, man, kek, out)
        assert r.returncode == 0 and out.read_bytes() == data
        print("PASS seal/open round-trip bit-exact across 3 chunks")
        r = run("check", store, man, kek)
        assert r.returncode == 0 and "PASS" in r.stdout

        def must_fail(label, *args):
            o = tmp / f"fail_{label}.out"
            if o.exists():
                o.unlink()
            r = run(*args)
            assert r.returncode != 0, (label, r.stdout)
            if len(args) == 4 and args[1] == "open":
                assert not Path(args[4]).exists(), label
            print(f"PASS rejected: {label}")

        # tampered chunk ciphertext
        victim = store / chunks[1]
        saved = victim.read_bytes()
        victim.write_bytes(bytes([saved[0] ^ 0xFF]) + saved[1:])
        must_fail("tampered-chunk", "open", store, man, kek, tmp / "fail_tampered-chunk.out")
        victim.write_bytes(saved)
        # wrong KEK
        must_fail("wrong-kek", "open", store, man, kek2, tmp / "fail_wrong-kek.out")
        # reordered chunk list
        bad = bytearray(blob)
        tail = 84 + struct.unpack_from("<I", blob, 80)[0] + 32
        bad[tail:tail + 32], bad[tail + 32:tail + 64] = blob[tail + 32:tail + 64], blob[tail:tail + 32]
        badman = tmp / "reorder.vlt"
        badman.write_bytes(bytes(bad))
        must_fail("reordered-chunks", "open", store, badman, kek, tmp / "fail_reordered-chunks.out")
        # corrupted wrapped key (header checksum refreshed so only the key is bad)
        bad = bytearray(blob)
        wl = struct.unpack_from("<I", blob, 80)[0]
        bad[84] ^= 0x01
        bad[84 + wl:84 + wl + 32] = hashlib.sha256(bad[:84 + wl]).digest()
        badman.write_bytes(bytes(bad))
        must_fail("corrupted-wrapped-key", "open", store, badman, kek, tmp / "fail_corrupted-wrapped-key.out")

        # crypto-shred: the key is destroyed, the ciphertext stays
        r = run("shred", man)
        assert r.returncode == 0 and struct.unpack_from("<I", man.read_bytes(), 8)[0] & 1
        must_fail("shredded-manifest", "open", store, man, kek, tmp / "fail_shredded-manifest.out")
        r = run("check", store, man, kek)
        assert r.returncode != 0
        assert len(list(store.iterdir())) == n_chunks, "shred must not delete the chunks"
        print("PASS shred: key destroyed, ciphertext chunks untouched and now useless")
    print("ALL VAULT TESTS PASS")


if __name__ == "__main__":
    main()
