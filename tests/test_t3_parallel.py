"""T3 stream can be unpacked in parallel: each 64 Ki block is an independent rANS
stream, so N processes must reproduce the serial decode bit-exactly.
Same split as notebooks/T3_T4_SPEED.ipynb. Runs the real CLI, no deps."""
import concurrent.futures
import os
import random
import shutil
import struct
import subprocess
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def split_blocks(path, nchunks):
    d = open(path, "rb").read()
    assert d[:4] == b"XT3\x01", "magic"
    o, blocks = 8, []
    while o < len(d):
        plen = struct.unpack_from("<I", d, o + 16)[0]
        blocks.append(d[o:o + 20 + plen])
        o += 20 + plen
    assert o == len(d), "trailing bytes"
    parts = []
    for i in range(nchunks):
        chunk = blocks[i * len(blocks) // nchunks:(i + 1) * len(blocks) // nchunks]
        if not chunk:
            continue
        total = sum(struct.unpack_from("<I", c, 0)[0] for c in chunk)
        p = f"{path}.part{i}"
        open(p, "wb").write(b"XT3\x01" + struct.pack("<I", total) + b"".join(chunk))
        parts.append(p)
    return parts


def main():
    tmp = tempfile.mkdtemp(prefix="t3par-")
    exe = os.path.join(tmp, "xeno_t3")
    cc = shutil.which("gcc") or "cc"
    subprocess.run([cc, "-O3", "-std=c99", os.path.join(REPO, "xeno_t3.c"), "-o", exe], check=True)

    n = (4 << 20) + 123                       # 65 blocks + a short tail block
    data = bytes(random.Random(7).choices((0, 1, 2), weights=(0.289, 0.422, 0.289), k=n))
    src = os.path.join(tmp, "trits.bin")
    open(src, "wb").write(data)
    t3 = os.path.join(tmp, "trits.t3")
    subprocess.run([exe, "pack", src, t3], check=True, capture_output=True)

    for nchunks in (1, 2, 4):
        parts = split_blocks(t3, nchunks)
        with concurrent.futures.ThreadPoolExecutor(nchunks) as ex:
            list(ex.map(lambda p: subprocess.run([exe, "unpack", p, p + ".out"], check=True,
                                                capture_output=True), parts))
        got = b"".join(open(p + ".out", "rb").read() for p in parts)
        assert got == data, f"nchunks={nchunks}: decode differs"
        print(f"unpack x{nchunks} procs: {len(got)} trits, bit-exact")

    bad = bytearray(open(t3, "rb").read())
    bad[len(bad) // 2] ^= 0x10
    badp = os.path.join(tmp, "bad.t3")
    open(badp, "wb").write(bad)
    r = subprocess.run([exe, "unpack", badp, os.path.join(tmp, "bad.out")], capture_output=True)
    assert r.returncode != 0, "corruption accepted"
    print(f"corruption rejected (exit {r.returncode})")
    shutil.rmtree(tmp)
    print("T3 PARALLEL TEST PASS")


if __name__ == "__main__":
    main()
