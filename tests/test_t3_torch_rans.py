"""Batched multi-stream rANS in torch (the GPU-parallel T3 of notebooks/T3_T4_SPEED.ipynb).
Correctness only: S independent streams encode/decode in lockstep with tensor ops,
so the same code runs on CPU here and on a T4 in the notebook."""
import sys

try:
    import torch
except ImportError:
    print("SKIP: torch not installed")
    sys.exit(0)

K = 11
L = 1 << K
MASK = L - 1


def normalize(counts, n):
    freq = [max((c * L + n // 2) // n, 1) for c in counts]
    big = freq.index(max(freq))
    freq[big] += L - sum(freq)
    return freq


def encode(syms, freq, cum):
    S, m = syms.shape
    f_t, c_t = torch.as_tensor(freq), torch.as_tensor(cum)
    cap = m * 2 + 8
    out = torch.zeros(S, cap + 1, dtype=torch.uint8)  # +1 guard: pos may sit at cap
    pos = torch.full((S,), cap, dtype=torch.int64)
    x = torch.full((S,), L, dtype=torch.int64)
    rows = torch.arange(S)
    for k in range(m - 1, -1, -1):
        s = syms[:, k]
        f, c = f_t[s], c_t[s]
        for _ in range(2):  # <= 2 bytes per symbol (x < 256*L invariant)
            mask = x >= (f << 8)
            pos = pos - mask.long()
            out[rows, pos] = torch.where(mask, (x & 0xFF).to(torch.uint8), out[rows, pos])
            x = torch.where(mask, x >> 8, x)
        q = x // f
        x = q * L + (x - q * f) + c
    return out, pos, x


def decode(out, pos, states, freq, cum, m):
    S = out.shape[0]
    f_t, c_t = torch.as_tensor(freq), torch.as_tensor(cum)
    tab = torch.repeat_interleave(torch.arange(len(freq)), torch.as_tensor(freq))
    x, ptr = states.clone(), pos.clone()
    rows = torch.arange(S)
    res = torch.empty(S, m, dtype=torch.uint8)
    for k in range(m):
        slot = x & MASK
        s = tab[slot]
        x = f_t[s] * (x >> K) + slot - c_t[s]
        for _ in range(2):
            mask = x < L
            byte = out[rows, ptr.clamp(max=out.shape[1] - 1)].long()
            x = torch.where(mask, (x << 8) | byte, x)
            ptr = ptr + mask.long()
        res[:, k] = s.to(torch.uint8)
    return res, x


def main():
    torch.manual_seed(7)
    S, m = 256, 200
    p = torch.tensor([0.289, 0.422, 0.289])
    syms = torch.multinomial(p, S * m, replacement=True).view(S, m)
    counts = torch.bincount(syms.flatten(), minlength=3).tolist()
    freq = normalize(counts, S * m)
    assert sum(freq) == L
    cum, acc = [], 0
    for f in freq:
        cum.append(acc)
        acc += f
    out, pos, states = encode(syms, freq, cum)
    res, final = decode(out, pos, states, freq, cum, m)
    assert torch.equal(res, syms.to(torch.uint8)), "roundtrip differs"
    assert bool((final == L).all()), "final state is not L"
    payload = int((out.shape[1] - 1 - pos).sum())
    print(f"torch rANS: {S} streams x {m} syms roundtrip bit-exact, "
          f"{payload * 8 / (S * m):.4f} b/w")
    print("TORCH RANS TEST PASS")


if __name__ == "__main__":
    main()
