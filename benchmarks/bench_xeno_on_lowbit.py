"""Does XENO still help on low-bit-quantized weights, or is it redundant?

Loads Qwen2.5-0.5B-Instruct (float32, CPU, local files only), walks every
nn.Linear weight matrix and builds four representations per matrix:

  (a) original BF16                       -> XENO ratio vs raw BF16
  (b) 4-bit symmetric per-row, dequantized -> XENO ratio vs raw BF16
  (c) 2-bit symmetric per-row, dequantized -> XENO ratio vs raw BF16
  (d) the raw quantized codes (int8)       -> XENO size vs plain bit-packing
      plus (d') the bit-packed codes reinterpreted as uint16, to test fairly
      whether XENO can beat packing at all.

Quantizer definitions (exact, so the numbers are reproducible):
  4-bit: s = absmax_row / 8 ; q = clip(rint(w/s), -8, 7) ; dequant = q*s
         code stream = q + 8  (values 0..15, one int8 per weight)
  2-bit: levels L = [-1.5, -0.5, 0.5, 1.5] ; s = absmax_row / 1.5
         code = argmin_k |w/s - L[k]| (values 0..3) ; dequant = L[code]*s

XENO size is len(packed) + len(offsets): the offsets are required to decode, so
they are real stored bytes. Plain bit-packing baselines are n*4/8 (4-bit) and
n*2/8 (2-bit) bytes.

This measures COMPRESSION ONLY. It makes no accuracy / perplexity claim.
"""
import time

import numpy as np
import xeno_py.xeno_py as xp

MID = "Qwen/Qwen2.5-0.5B-Instruct"

L2 = np.array([-1.5, -0.5, 0.5, 1.5], dtype=np.float32)


def to_bf16(w):
    """2-D float32 numpy weight -> flat uint16 BF16 array (codec needs 1-D input)."""
    a = np.ascontiguousarray(w, dtype=np.float32).ravel()
    return xp.bf16.f32_to_bf16(a)


def xeno_bytes(u16):
    """Compress a uint16 BF16 array, return (stored_bytes, payload, offsets)."""
    p, o = xp.compress_bf16(u16)
    return len(p) + len(o), p, o


def quant4(w):
    """Per-row symmetric 4-bit. Returns (dequant_f32, codes_uint8 0..15)."""
    absmax = np.abs(w).max(axis=1, keepdims=True)
    s = np.where(absmax > 0, absmax / 8.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(w / s), -8, 7).astype(np.int8)
    deq = q.astype(np.float32) * (absmax / 8.0)  # true scale: zero rows -> 0
    return deq, (q + 8).astype(np.uint8)


def quant2(w):
    """Per-row symmetric 2-bit with levels [-1.5,-0.5,0.5,1.5]. Returns (dequant_f32, codes_uint8 0..3)."""
    absmax = np.abs(w).max(axis=1, keepdims=True)
    s = np.where(absmax > 0, absmax / 1.5, 1.0).astype(np.float32)
    # exact nearest level (argmin over the 4 levels): ties go to the lower level
    idx = np.argmin(np.abs((w / s)[..., None] - L2), axis=-1).astype(np.uint8)
    deq = L2[idx] * (absmax / 1.5)  # true scale: zero rows -> 0
    return deq, idx


def pack_codes(c, bits):
    """Bit-pack a uint8 code array (values 0..2**bits-1) MSB-first into bytes,
    pad to an even length, and reinterpret as uint16 (the codec's input unit)."""
    c = c.ravel()
    if bits == 4:
        if c.size % 2:
            c = np.append(c, 0)
        packed = ((c[0::2] << 4) | c[1::2]).astype(np.uint8)
    else:  # 2-bit
        if c.size % 4:
            c = np.append(c, np.zeros(4 - c.size % 4, dtype=c.dtype))
        packed = ((c[0::4] << 6) | (c[1::4] << 4) | (c[2::4] << 2) | c[3::4]).astype(np.uint8)
    if packed.size % 2:
        packed = np.append(packed, 0)
    return packed.view(np.uint16), packed.size


def main():
    import torch
    from transformers import AutoModelForCausalLM

    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        MID, dtype=torch.float32, local_files_only=True
    ).eval()
    print(f"loaded {MID} in {time.perf_counter() - t0:.1f}s")

    linears = [m for m in model.modules() if isinstance(m, torch.nn.Linear)]
    print(f"{len(linears)} Linear weight matrices")

    # accumulator: element counts and stored bytes
    acc = dict(
        n=0,
        raw_bf16=0,          # n * 2  (raw BF16 bytes for a/b/c)
        xeno_a=0, xeno_b=0, xeno_c=0,
        code4_xeno=0, code4_u16=0, code4_theory=0, code4_packed=0, code4_packed_bytes=0,
        code2_xeno=0, code2_u16=0, code2_theory=0, code2_packed=0, code2_packed_bytes=0,
    )
    checked = False

    for i, lin in enumerate(linears):
        w = lin.weight
        if w.numel() == 0:
            continue
        w32 = w.detach().to(torch.float32).numpy()

        a = to_bf16(w32)
        d4, c4 = quant4(w32)
        d2, c2 = quant2(w32)
        b = to_bf16(d4)
        c = to_bf16(d2)

        c4u, c2u = c4.astype(np.uint16).ravel(), c2.astype(np.uint16).ravel()
        sb, pb, ob = xeno_bytes(a)
        s4w, p4w, o4w = xeno_bytes(b)
        s2w, p2w, o2w = xeno_bytes(c)
        # code streams fed to the BF16 codec as uint16 (values 0..15 / 0..3)
        s4c, p4c, o4c = xeno_bytes(c4u)
        s2c, p2c, o2c = xeno_bytes(c2u)
        # fairer test: bit-packed codes reinterpreted as uint16 (can XENO beat packing?)
        pk4, nb4 = pack_codes(c4, 4)
        pk2, nb2 = pack_codes(c2, 2)
        s4p, _, _ = xeno_bytes(pk4)
        s2p, _, _ = xeno_bytes(pk2)

        n = a.size
        acc["n"] += n
        acc["raw_bf16"] += a.nbytes
        acc["xeno_a"] += sb
        acc["xeno_b"] += s4w
        acc["xeno_c"] += s2w
        acc["code4_xeno"] += s4c
        acc["code4_u16"] += c4.size * 2
        acc["code4_theory"] += c4.size // 2
        acc["code4_packed"] += s4p
        acc["code4_packed_bytes"] += nb4
        acc["code2_xeno"] += s2c
        acc["code2_u16"] += c2.size * 2
        acc["code2_theory"] += c2.size // 4
        acc["code2_packed"] += s2p
        acc["code2_packed_bytes"] += nb2

        if not checked:
            # one-time honesty check: every representation must round-trip losslessly
            for name, u16, p, o in [
                ("a", a, pb, ob), ("b", b, p4w, o4w), ("c", c, p2w, o2w),
                ("d4", c4u, p4c, o4c), ("d2", c2u, p2c, o2c),
            ]:
                back = xp.decompress_bf16(p, o, u16.size)
                assert np.array_equal(back, u16.ravel()), f"roundtrip failed: {name}"
            print("  roundtrip check (first matrix, a/b/c/d4/d2): OK")
            checked = True

        if (i + 1) % 24 == 0:
            print(f"  [{i+1}/{len(linears)}] {acc['n']/1e6:.1f}M weights")

    MIB = 1024 * 1024
    n = acc["n"]
    raw = acc["raw_bf16"]
    print(f"\ntotal Linear weights: {n/1e6:.3f}M")

    def row(label, stored, base, base_label):
        print(f"{label:<34} {stored/MIB:9.2f} MiB  vs {base_label:<18} {base/MIB:9.2f} MiB  ratio {stored/base:6.3f}")

    print("\n== XENO on BF16 weight tensors (stored = packed+offsets) ==")
    row("(a) original BF16", acc["xeno_a"], raw, "raw BF16")
    row("(b) 4-bit dequant -> BF16", acc["xeno_b"], raw, "raw BF16")
    row("(c) 2-bit dequant -> BF16", acc["xeno_c"], raw, "raw BF16")
    print(f"    (c) vs (b): {acc['xeno_c']/acc['xeno_b']:.3f}  (2-bit dequant / 4-bit dequant, XENO size)")

    print("\n== XENO on raw code streams vs plain bit-packing ==")
    row("(d) 4-bit codes (int8 0..15)", acc["code4_xeno"], acc["code4_theory"], "4-bit bit-pack")
    print(f"    {'':<34} {acc['code4_xeno']/MIB:9.2f} MiB  vs uint16 code stream {acc['code4_u16']/MIB:9.2f} MiB  ratio {acc['code4_xeno']/acc['code4_u16']:6.3f}")
    row("(d) 2-bit codes (int8 0..3)", acc["code2_xeno"], acc["code2_theory"], "2-bit bit-pack")
    print(f"    {'':<34} {acc['code2_xeno']/MIB:9.2f} MiB  vs uint16 code stream {acc['code2_u16']/MIB:9.2f} MiB  ratio {acc['code2_xeno']/acc['code2_u16']:6.3f}")

    print("\n== XENO on ALREADY bit-packed codes (fair 'can it beat packing' test) ==")
    row("(d') 4-bit packed -> XENO", acc["code4_packed"], acc["code4_packed_bytes"], "packed 4-bit")
    row("(d') 2-bit packed -> XENO", acc["code2_packed"], acc["code2_packed_bytes"], "packed 2-bit")


if __name__ == "__main__":
    main()
