"""Base-243 pack/unpack in torch (the GPU path of notebooks/T3_T4_SPEED.ipynb).
Correctness only: the notebook measures the T4 throughput. Skips if torch is absent."""
import sys

try:
    import torch
except ImportError:
    print("SKIP: torch not installed")
    sys.exit(0)

W = torch.tensor([1, 3, 9, 27, 81], dtype=torch.int32)


def b243_pack(t):
    t = t[: t.numel() // 5 * 5]
    return (t.view(-1, 5).to(torch.int32) * W).sum(1).to(torch.uint8)


def b243_lut():
    v = torch.arange(243, dtype=torch.int64)
    out = torch.empty(243, 5, dtype=torch.uint8)
    for k in range(5):
        out[:, k] = (v % 3).to(torch.uint8)
        v //= 3
    return out


def b243_unpack(q):
    return b243_lut()[q.long()].flatten()


def reference(t):
    t = t.tolist()
    out = bytearray()
    for i in range(0, len(t) // 5 * 5, 5):
        out.append(t[i] + 3 * (t[i + 1] + 3 * (t[i + 2] + 3 * (t[i + 3] + 3 * t[i + 4]))))
    return bytes(out)


def main():
    torch.manual_seed(7)
    t = torch.randint(0, 3, (200_000,), dtype=torch.uint8)
    q = b243_pack(t)
    ref = torch.tensor(list(reference(t)), dtype=torch.uint8)
    assert torch.equal(q, ref), "pack differs from the base-243 reference"
    assert torch.equal(b243_unpack(q), t[: q.numel() * 5]), "unpack does not roundtrip"
    print(f"torch base-243: pack matches reference, unpack roundtrips {q.numel() * 5} trits")
    print("TORCH B243 TEST PASS")


if __name__ == "__main__":
    main()
