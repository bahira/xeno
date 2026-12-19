"""`XenoInfLinear` (compressed-RAM weights) vs `F.linear` bf16: RAM and speed.

Answers one question with numbers: *does keeping the weights XENO-packed in RAM
cost decode speed on CPU?*

    python benchmarks/bench_xeno_inf_linear.py            # default shapes
    python benchmarks/bench_xeno_inf_linear.py --threads 4

For each shape and batch size it reports:
  - live RAM ratio (packed bytes / dense BF16 bytes) and the memcmp==0 proof
  - ms per forward and GFLOP/s for  F.linear(bf16)  and  XenoInfLinear
  - numerical agreement: max |diff| and the number of differing values
    (the kernels accumulate in fp32 in a different order, so logits are
    equivalent, not bit-identical — except the weights, which are bit-exact)
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

import xnt as q  # noqa: E402
XenoInfLinear, load_spear_lib = q._pkg().XenoInfLinear, q._pkg().xeno_inf.load_spear_lib  # noqa: E402

DEFAULT = [
    # (rows, cols, label) — Qwen4-35B-A3B-like: attention + MoE experts + dense MLP
    (4096, 4096, "attn q/o 4096x4096"),
    (512, 4096, "attn k/v 512x4096"),
    (16384, 4096, "dense MLP 16384x4096"),
    (32768, 4096, "fused experts 32768x4096"),
]


def _bf16_weight(rows, cols, seed=0):
    import numpy as np
    g = np.random.default_rng(seed)
    x = (g.standard_normal((rows, cols), dtype=np.float32) * 0.02)
    u = x.view(np.uint32)
    return torch.from_numpy((((u + 0x7FFF + ((u >> 16) & 1)) >> 16)
                             .astype(np.uint16).view(np.int16))).view(torch.bfloat16)


def _time(fn, reps):
    fn()
    best = 1e9
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def bench_shape(rows, cols, label, *, batch, threads, reps):
    torch.set_num_threads(threads)
    w = _bf16_weight(rows, cols)
    dense = torch.nn.Linear(cols, rows, bias=False, dtype=torch.bfloat16)
    dense.weight.data.copy_(w)
    packed = XenoInfLinear.from_bf16(w, verify=True, lib=_LIB)
    x = torch.randn(batch, cols, dtype=torch.bfloat16)

    with torch.inference_mode():
        dt_pt = _time(lambda: torch.nn.functional.linear(x, dense.weight), reps)
        dt_xn = _time(lambda: packed(x), reps)
        y_pt = torch.nn.functional.linear(x, dense.weight)
        y_xn = packed(x)

    diff = (y_xn.float() - y_pt.float()).abs()
    ulp = (y_xn.view(torch.uint16).to(torch.int32) - y_pt.view(torch.uint16).to(torch.int32)).abs()
    flops = 2.0 * rows * cols * batch
    print(f"\n{label}  (batch={batch}, threads={threads})")
    print(f"  RAM    : {w.numel() * 2 / 1e6:8.1f} -> {packed.compressed_bytes / 1e6:8.1f} MB "
          f"({100 * packed.ratio:.2f}% of dense BF16, memcmp==0 on rehydrate: "
          f"{torch.equal(packed.rehydrate().view(torch.uint16), w.view(torch.uint16))})")
    print(f"  F.linear bf16 : {dt_pt * 1e3:7.3f} ms  {flops / dt_pt / 1e9:6.2f} GFLOP/s")
    print(f"  XenoInfLinear : {dt_xn * 1e3:7.3f} ms  {flops / dt_xn / 1e9:6.2f} GFLOP/s"
          f"   ({dt_pt / dt_xn:.2f}x vs PyTorch)")
    print(f"  agreement     : max|diff| {diff.max().item():.3e}  "
          f"({100.0 * (ulp > 0).float().mean():.3f}% des valeurs, <= {int(ulp.max())} ULP)")
    return {"rows": rows, "cols": cols, "batch": batch, "pt_ms": dt_pt * 1e3,
            "xn_ms": dt_xn * 1e3, "ratio": packed.ratio,
            "speedup": dt_pt / dt_xn, "max_ulp": int(ulp.max())}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=torch.get_num_threads() or 2)
    ap.add_argument("--batch", type=int, nargs="+", default=[1])
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--shape", type=int, nargs=2, action="append",
                    help="rows cols (repeatable, overrides the defaults)")
    a = ap.parse_args(argv)

    global _LIB
    _LIB = load_spear_lib()
    shapes = [(r, c, f"{r}x{c}") for r, c in a.shape] if a.shape else DEFAULT
    print(f"xeno_spear_v3: {_LIB._name}")
    print(f"torch {torch.__version__}, torch threads {a.threads}")
    rows = []
    for r, c, label in shapes:
        for b in a.batch:
            rows.append(bench_shape(r, c, label, batch=b, threads=a.threads, reps=a.reps))

    ratio = sum(x["ratio"] for x in rows) / len(rows)
    sp1 = [x["speedup"] for x in rows if x["batch"] == 1]
    print(f"\nRESUME: live RAM {100 * ratio:.2f}% des poids denses | "
          f"batch=1 : x{min(sp1):.2f}..x{max(sp1):.2f} vs F.linear bf16 | "
          f"max {max(x['max_ulp'] for x in rows)} ULP d'ecart")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
