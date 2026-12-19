"""One command: pack a HF causal LM to a single .xnt file, reload it, generate.

    python scripts/pack_and_run.py --model Qwen/Qwen2.5-0.5B-Instruct --local-only

Steps: load the model, write every tensor into one XNT1 shard (bf16 tensors
through the lossless codec, falling back to raw when the codec is bigger),
build a fresh model from the same config, stream the .xnt back into it, check
the weights round-trip bit-exactly, then generate the same tokens greedily with
both models.
"""
import argparse
import os
import sys
import tempfile
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

if os.name == "nt":
    for d in (r"C:\ProgramData\mingw64\mingw64\bin",):
        if os.path.isdir(d):
            os.add_dll_directory(d)

import torch  # noqa: E402

import xnt as qx  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--local-only", action="store_true")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--new-tokens", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(tempfile.gettempdir(), "xnt_pack_and_run"))
    cfg = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_grad_enabled(False)
    kw = dict(local_files_only=cfg.local_only)
    tok = AutoTokenizer.from_pretrained(cfg.model, **kw)
    model = AutoModelForCausalLM.from_pretrained(cfg.model, dtype=torch.bfloat16, **kw).eval()

    # 1. pack
    os.makedirs(cfg.out, exist_ok=True)
    xnt = os.path.join(cfg.out, "model.xnt")
    t0 = time.perf_counter()
    writer = qx.XntShardWriter(xnt, shard="model")
    raw = stored = 0
    for name, t in model.state_dict().items():
        t = t.contiguous()
        raw += t.numel() * t.element_size()
        if t.dtype == torch.bfloat16:
            mark = writer.mark()
            e = writer.add_bf16(name, t)
            if e["stored_len"] > e["raw_len"]:  # incompressible: keep it raw
                writer.rollback(mark)
                e = writer.add_raw(name, t)
        else:
            e = writer.add_raw(name, t)
        stored += e["stored_len"]
    writer.close()
    pack_s = time.perf_counter() - t0
    print(f"packed   : {raw/1e6:.1f} -> {stored/1e6:.1f} MB ({100*stored/raw:.1f} %) "
          f"in {pack_s:.1f} s -> {xnt}")

    # 2. reload into a fresh model
    t0 = time.perf_counter()
    fresh = AutoModelForCausalLM.from_config(model.config).to(torch.bfloat16).eval()
    qx.load_xnt_into_model(fresh, xnt)
    fresh.generation_config = model.generation_config  # same sampling/penalty settings
    load_s = time.perf_counter() - t0
    a, b = model.state_dict(), fresh.state_dict()
    bad = [n for n in a if n in b and not torch.equal(a[n].float(), b[n].float())]
    missing = [n for n in a if n not in b]
    print(f"reloaded : {len(b)} tensors in {load_s:.1f} s | mismatched {len(bad)} "
          f"| missing {len(missing)}")

    # 3. generate with both
    ids = tok(cfg.prompt, return_tensors="pt").input_ids

    def gen(m):
        t0 = time.perf_counter()
        out = m.generate(ids, max_new_tokens=cfg.new_tokens, do_sample=False)
        return out, time.perf_counter() - t0

    ref, t_ref = gen(model)
    got, t_xnt = gen(fresh)
    same = torch.equal(ref, got)
    print(f"generate : dense {t_ref:.2f} s | from .xnt {t_xnt:.2f} s | same tokens: {same}")
    print("text     :", tok.decode(got[0], skip_special_tokens=True).strip())


if __name__ == "__main__":
    main()
