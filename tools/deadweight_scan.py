"""Dead-weight scan and exact MLP-neuron pruning for HF causal LMs.

What it measures, per model (everything printed is measured, nothing assumed):

  exact zeros   per tensor, counted with IEEE equality - which catches BOTH
                +0.0 and -0.0 - and with the bit pattern (only +0.0), so the
                -0.0 share is visible instead of silently missed.
  MLP neurons   a neuron i of  down(siLU(gate(x)) * up(x))  is exactly dead
                iff gate[i] == 0 or up[i] == 0 or down[:, i] == 0.  Counted
                per layer (ragged) and as the uniform count (min over layers)
                that a single config.intermediate_size can represent.
  dead blocks   fraction of 32-neuron blocks that are entirely dead, using
                the per-neuron dead mask: does block-granular skipping save
                anything, or is the deadness ragged?
  heads         per-head input norm of o_proj / out_proj (exact-zero heads).
  rank          per 2D weight, the effective rank at 99 / 99.9 / 99.99 % of
                the Frobenius energy (SVD): the compressible ceiling.

Then it verifies the prune: slice the dead MLP neurons in place (ragged, per
layer), and compare the original and pruned model on the same fixed text -
max |delta logit|, logit cosine, perplexity before/after - plus a timed
forward (median of N runs) before/after.

usage: python tools/deadweight_scan.py --model Qwen/Qwen2.5-0.5B --model LiquidAI/LFM2-350M
"""
import argparse
import hashlib
import json
import sys
import time

import numpy as np
import torch

MLP_TRIPLES = (
    # (gate, up, down) suffixes, tried in order, within one layer prefix
    (".gate_proj.weight", ".up_proj.weight", ".down_proj.weight"),   # Qwen/Llama/Mistral
    (".w1.weight", ".w3.weight", ".w2.weight"),                      # LFM2 feed_forward
)
O_SUFFIXES = (".o_proj.weight", ".out_proj.weight", ".wo.weight", ".attention.wo.weight")


def f32(t):
    return t.detach().cpu().float().numpy()


def scan_zeros(sd):
    """Exact zeros per tensor, IEEE vs bit pattern (the -0.0 lesson)."""
    rows = []
    for name, t in sd.items():
        if not t.is_floating_point():
            continue
        a = f32(t)
        z_ieee = int((a == 0).sum())          # +0.0 and -0.0
        z_bits = int((a.view(np.uint32) == 0).sum())  # +0.0 only
        if z_ieee:
            rows.append({"tensor": name, "n": int(a.size), "zeros": z_ieee,
                         "neg_zero": z_ieee - z_bits})
    return rows


def find_mlp_units(sd):
    """(prefix, gate_key, up_key, down_key, two_matrix) for every MLP block."""
    units = []
    for k in list(sd):
        if not k.endswith(".weight") or sd[k].dim() != 2:
            continue
        for gs, us, ds in MLP_TRIPLES:
            if k.endswith(ds):
                pre = k[: -len(ds)]
                g, u = pre + gs, pre + us
                if g in sd and u in sd:
                    units.append((pre, g, u, k))
                break
        else:
            if k.endswith(".fc2.weight"):   # 2-matrix MLP: fc1 rows -> fc2 columns
                pre = k[: -len(".fc2.weight")]
                if pre + ".fc1.weight" in sd:
                    units.append((pre, pre + ".fc1.weight", None, k))
    return units


def mlp_dead_mask(g, u, d):
    """Exactly-dead neurons: any of the three factors identically zero."""
    dead = np.zeros(d.shape[1], bool)
    if g is not None:
        dead |= (g == 0).all(1)
    if u is not None:
        dead |= (u == 0).all(1)
    dead |= (d == 0).all(0)
    return dead


def block_stats(dead, block=32):
    nb = len(dead) // block
    if nb == 0:
        return None
    blocks = dead[: nb * block].reshape(nb, block)
    return {"block": block, "n_blocks": int(nb),
            "all_dead": int(blocks.all(1).sum()),
            "frac_dead_neurons": float(dead.mean())}


def scan_heads(sd, cfg):
    nh = getattr(cfg, "num_attention_heads", None)
    out = []
    for name, t in sd.items():
        if t.dim() != 2 or not name.endswith(O_SUFFIXES):
            continue
        a = f32(t)                     # [hidden_out, n_heads * head_dim]
        if nh is None or a.shape[1] % nh:
            continue
        norms = np.linalg.norm(a.reshape(a.shape[0], nh, -1), axis=(0, 2))
        out.append({"tensor": name, "n_heads": int(nh),
                    "exact_zero_heads": int((norms == 0).sum()),
                    "min_norm": float(norms.min()),
                    "median_norm": float(np.median(norms))})
    return out


def scan_rank(sd, max_elems=1 << 26):
    out = []
    for name, t in sd.items():
        if t.dim() != 2 or min(t.shape) < 32 or t.numel() > max_elems:
            continue
        s = np.linalg.svd(f32(t), compute_uv=False)
        e = np.cumsum((s.astype(np.float64) ** 2))
        if e[-1] == 0:
            out.append({"tensor": name, "rank": int(t.shape[0]), "rank99": 0,
                        "rank999": 0, "rank9999": 0, "zero_matrix": True})
            continue
        e /= e[-1]
        out.append({"tensor": name, "shape": list(t.shape),
                    "rank99": int(np.searchsorted(e, 0.99) + 1),
                    "rank999": int(np.searchsorted(e, 0.999) + 1),
                    "rank9999": int(np.searchsorted(e, 0.9999) + 1)})
    return out


def duplicates(sd):
    seen = {}
    for name, t in sd.items():
        h = hashlib.sha256(t.detach().cpu().float().numpy().tobytes()).hexdigest()[:16]
        seen.setdefault((h, tuple(t.shape)), []).append(name)
    return [v for v in seen.values() if len(v) > 1]


def text_ids(tok, path, n_tokens):
    try:
        txt = open(path, encoding="utf-8", errors="ignore").read()
    except OSError:
        txt = "The quick brown fox jumps over the lazy dog. " * 64
    ids = tok(txt, return_tensors="pt").input_ids
    return ids[:, :n_tokens]


def eval_model(model, ids):
    import torch.nn.functional as F
    with torch.inference_mode():
        logits = model(ids).logits.float()
    ppl = float(F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]),
                               ids[:, 1:].reshape(-1)).exp())
    return logits, ppl


def timed_forward(model, ids, n=5):
    ts = []
    with torch.inference_mode():
        for _ in range(n):
            t0 = time.perf_counter()
            model(ids)
            ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def run_model(mid, args):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"\n## {mid}\n")
    tok = AutoTokenizer.from_pretrained(mid)
    model = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.float32)
    model.eval()
    sd = dict(model.state_dict())
    rep = {"model": mid,
           "n_params": int(sum(t.numel() for t in sd.values())),
           "zeros": scan_zeros(sd)}

    units = find_mlp_units(sd)
    dead = {}
    for pre, g, u, d in units:
        gg = f32(sd[g]) if g else None
        uu = f32(sd[u]) if u else None
        dead[pre] = mlp_dead_mask(gg, uu, f32(sd[d]))
    per_layer = {p: int(m.sum()) for p, m in dead.items()}
    widths = {p: int(m.size) for p, m in dead.items()}
    uniform = int(min((w - m for w, m in zip(widths.values(), per_layer.values())), default=0))
    rep["mlp"] = {
        "n_units": len(units),
        "per_layer_dead": per_layer,
        "per_layer_width": widths,
        "ragged_total_dead": int(sum(per_layer.values())),
        "uniform_prunable": uniform,   # one config.intermediate_size for all layers
        "blocks": [block_stats(m) for m in dead.values()][:1],
    }
    print(f"MLP units: {len(units)}  ragged dead neurons: {sum(per_layer.values())} "
          f"(of {sum(widths.values())})  uniform config-representable: {uniform}")
    for p, m in list(dead.items())[:6]:
        print(f"  {p:<45s} dead {int(m.sum()):5d} / {m.size}")
    if len(dead) > 6:
        print(f"  ... {len(dead) - 6} more layers")

    rep["heads"] = scan_heads(sd, model.config)
    zheads = sum(h["exact_zero_heads"] for h in rep["heads"])
    print(f"heads: {len(rep['heads'])} o/out matrices scanned, exact-zero heads: {zheads}")

    rank = scan_rank(sd)
    rep["rank"] = rank
    if rank:
        r99 = np.array([r["rank99"] for r in rank])
        dim = np.array([min(r["shape"]) for r in rank if "shape" in r])
        print(f"rank: {len(rank)} matrices, 99% energy at rank <= {int(r99.max())} "
              f"(median {int(np.median(r99))})")

    rep["duplicates"] = duplicates(sd)
    if rep["duplicates"]:
        print(f"duplicate tensors: {len(rep['duplicates'])} groups")

    # ---- exact prune + verification (ragged, in place) ----
    ids = text_ids(tok, args.text, args.tokens)
    logits0, ppl0 = eval_model(model, ids)
    t0 = timed_forward(model, ids, args.repeats)
    for pre, m in dead.items():
        if m.all() or not m.any():
            continue
        keep = ~m
        for sub in ("gate_proj", "up_proj", "w1", "w3", "fc1"):
            mod = model.get_submodule(pre + "." + sub) if hasattr(model, "get_submodule") else None
            if mod is not None and mod.weight.shape[0] == m.size:
                mod.weight = torch.nn.Parameter(mod.weight.data[keep].contiguous())
        for sub in ("down_proj", "w2", "fc2"):
            mod = model.get_submodule(pre + "." + sub) if hasattr(model, "get_submodule") else None
            if mod is not None and mod.weight.shape[1] == m.size:
                mod.weight = torch.nn.Parameter(mod.weight.data[:, keep].contiguous())
    logits1, ppl1 = eval_model(model, ids)
    t1 = timed_forward(model, ids, args.repeats)
    a, b = logits0.reshape(-1).double(), logits1.reshape(-1).double()
    cos = float(torch.dot(a, b) / (a.norm() * b.norm()))
    rep["verify"] = {
        "tokens": int(ids.shape[1]),
        "max_abs_logit_delta": float((logits1 - logits0).abs().max()),
        "logit_cosine": cos,
        "ppl_before": ppl0, "ppl_after": ppl1,
        "ms_before": 1000 * t0, "ms_after": 1000 * t1,
    }
    v = rep["verify"]
    print(f"verify on {v['tokens']} tokens: max|dlogit| {v['max_abs_logit_delta']:.3e}  "
          f"cos {v['logit_cosine']:.9f}  PPL {v['ppl_before']:.4f} -> {v['ppl_after']:.4f}  "
          f"forward {v['ms_before']:.0f} -> {v['ms_after']:.0f} ms")

    # ---- self-test: the prune path on known-dead neurons ----
    # Real models may have nothing dead (then the prune above was a no-op and
    # proves nothing). Inject k zero gate rows per unit: the scan must find
    # exactly those, and pruning them must reproduce the original logits.
    if args.self_test and units:
        k = args.self_test
        rng = np.random.default_rng(0)
        inj = 0
        for pre, g, u, d in units:
            w = model.get_submodule(g[: -len(".weight")]).weight
            idx = rng.choice(w.shape[0], k, replace=False)
            with torch.no_grad():
                w[idx] = 0
            inj += k
        sd2 = dict(model.state_dict())
        dead2 = {}
        for pre, g, u, d in units:
            dead2[pre] = mlp_dead_mask(f32(sd2[g]), f32(sd2[u]) if u else None, f32(sd2[d]))
        found = int(sum(m.sum() for m in dead2.values()))
        logits_inj, _ = eval_model(model, ids)   # baseline: injected, not yet pruned
        for pre, m in dead2.items():
            keep = ~m
            for sub in ("gate_proj", "up_proj", "w1", "w3", "fc1"):
                try:
                    mod = model.get_submodule(pre + "." + sub)
                except AttributeError:
                    continue
                if mod.weight.shape[0] == m.size:
                    mod.weight = torch.nn.Parameter(mod.weight.data[keep].contiguous())
            for sub in ("down_proj", "w2", "fc2"):
                try:
                    mod = model.get_submodule(pre + "." + sub)
                except AttributeError:
                    continue
                if mod.weight.shape[1] == m.size:
                    mod.weight = torch.nn.Parameter(mod.weight.data[:, keep].contiguous())
        logits2, _ = eval_model(model, ids)
        a2, b2 = logits_inj.reshape(-1).double(), logits2.reshape(-1).double()
        cos2 = float(torch.dot(a2, b2) / (a2.norm() * b2.norm()))
        dmax = float((logits2 - logits_inj).abs().max())
        rep["self_test"] = {"injected": inj, "found": found,
                            "cos": cos2, "max_abs_logit_delta": dmax}
        ok = found == inj and cos2 > 1 - 1e-6
        print(f"self-test: injected {inj}, found {found}, cos {cos2:.9f}, "
              f"max|dlogit| {dmax:.3e}  {'PASS' if ok else 'FAIL'}")
        if not ok:
            sys.exit(1)
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--text", default="README.md")
    ap.add_argument("--self-test", type=int, default=0, metavar="K",
                    help="inject K dead neurons per MLP unit, then check the scan "
                         "finds exactly them and the prune reproduces the logits")
    ap.add_argument("--out", default="deadweight_report.json")
    args = ap.parse_args()
    import os
    torch.set_num_threads(int(os.environ.get("XENO_THREADS", "4")))
    reps = [run_model(m, args) for m in args.model]
    with open(args.out, "w") as f:
        json.dump(reps, f, indent=1)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
