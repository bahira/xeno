"""CRC-32C tests for tools/xeno_crc32c.c (core/crc32c.h).

The check is the proof: the SSE4.2 path must agree with the table path on the
known vector, every byte value, every initial CRC, every length and offset, and
every split point (chaining). The benchmark only asserts the hardware path is
not slower than the software one - absolute MB/s is runner-dependent and is
printed, never asserted.
"""
import re
import subprocess
import sys


def run(exe, *args):
    r = subprocess.run([str(exe)] + [str(a) for a in args],
                       capture_output=True, text=True)
    print(r.stdout, end="")
    if r.stderr:
        print(r.stderr, end="")
    return r


def main():
    exe = sys.argv[1]
    r = run(exe, "check")
    assert r.returncode == 0 and "CRC32C CHECK PASS" in r.stdout
    print("PASS exhaustive hw == sw agreement and chaining")

    r = run(exe, "bench", 8)
    assert r.returncode == 0 and "BENCH PASS" in r.stdout
    speeds = dict(re.findall(r"crc32c (sw|hw): \d+ MiB in [\d.]+ ms \(([\d.]+) MB/s\)",
                             r.stdout))
    assert "sw" in speeds
    if "hw" in speeds:
        assert float(speeds["hw"]) >= float(speeds["sw"]), speeds
        print(f"PASS hw path not slower than sw ({speeds['hw']} vs {speeds['sw']} MB/s)")
    else:
        print("SKIP hw speed comparison (no SSE4.2 on this CPU)")
    print("ALL CRC32C TESTS PASS")


if __name__ == "__main__":
    main()
