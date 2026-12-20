"""Weak-weight detection and adjoint boosting for HF causal LMs.

Parameter groups are MLP neurons (gate row i, up row i, down column i). For
each group, from one backward pass of the calibration CE:

  mag    ||theta_g||              how big the group is
  score  <g, theta>_g             first-order predicted dCE if it is zeroed
                                  (negative: zeroing increases the loss)
  fish   sum(g_g^2)               diagonal Fisher

--validate samples groups across the score ranking, zeroes each one for real
and measures the CE change on held-out text: the Spearman correlation between
predicted -<g, theta> and measured dCE is the honesty check of the detector
(the plan requires >= 0.5 before any boosting). Caveat: the prediction is
first-order; for large groups the second-order term can dominate, which
lowers the correlation without making the ranking useless.

--boost updates the top-k groups among the WEAK ones (magnitude below the
median) with theta_g -= eta * g_g, re-ranking-free fixed selection, --steps
times. Controls run FIRST on the pristine model: random k groups, same eta
and steps, over --seeds seeds. The only claim is held-out CE before vs after.

usage: python tools/weakweight_boost.py --model LiquidAI/LFM2.5-350M \
           --tokens 128 --validate 12 --boost
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from deadweight_scan import find_mlp_units  # noqa: E402


def load(mid):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(mid)
    model = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.float32)
    model.eval()
    return tok, model


def ce(model, ids):
    out = model(ids).logits.float()
    return torch.nn.functional.cross_entropy(
        out[:, :-1].reshape(-1, out.shape[-1]), ids[:, 1:].reshape(-1))


def grads_now(model):
    return {k: p.grad.detach() for k, p in model.named_parameters() if p.grad is not None}


def weight_of(model, key):
    return model.get_submodule(key[: -len(".weight")]).weight.data


def unit_stats(model, units, grads):
    """Per-unit vectors (length n_neurons): mag, score (signed), fish."""
    stats = {}
    for pre, g, u, d in units:
        n = weight_of(model, d).shape[1]
        mag, sc, fi = torch.zeros(n), torch.zeros(n), torch.zeros(n)
        for key, is_row in ((g, True), (u, True), (d, False)):
            if key is None:
                continue
            w = weight_of(model, key)
            gr = grads[key]
            if not is_row:          # down: neuron i is column i
                w, gr = w.t(), gr.t()
            mag += (w * w).sum(1)
            sc += (gr * w).sum(1)
            fi += (gr * gr).sum(1)
        stats[pre] = {"mag": torch.sqrt(mag), "score": sc, "fish": fi}
    return stats


def flatten(stats):
    groups = [(pre, i) for pre, v in stats.items() for i in range(v["mag"].numel())]
    cat = {f: torch.cat([v[f] for v in stats.values()]) for f in ("mag", "score", "fish")}
    return groups, cat


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    return float((ra @ rb) / (np.linalg.norm(ra) * np.linalg.norm(rb)))


def zero_group(model, pre, i, keys):
    saved = []
    with torch.no_grad():
        for key, is_row in ((keys[pre]["g"], True), (keys[pre]["u"], True), (keys[pre]["d"], False)):
            if key is None:
                continue
            w = weight_of(model, key)
            if is_row:
                saved.append((w, i, True, w[i].clone()))
                w[i] = 0
            else:
                saved.append((w, i, False, w[:, i].clone()))
                w[:, i] = 0
    return saved


def restore(saved):
    with torch.no_grad():
        for w, i, row, old in saved:
            if row:
                w[i] = old
            else:
                w[:, i] = old


def update(model, sel, eta, grads, groups, keys):
    saved = []
    with torch.no_grad():
        for gi in sel:
            pre, i = groups[int(gi)]
            for key, is_row in ((keys[pre]["g"], True), (keys[pre]["u"], True), (keys[pre]["d"], False)):
                if key is None:
                    continue
                w = weight_of(model, key)
                gr = grads[key]
                if is_row:
                    saved.append((w, i, True, w[i].clone()))
                    w[i].add_(eta * gr[i])
                else:
                    saved.append((w, i, False, w[:, i].clone()))
                    w[:, i].add_(eta * gr[:, i])
    return saved


def run(mid, args):
    tok, model = load(mid)
    units = find_mlp_units(dict(model.state_dict()))
    keys = {pre: {"g": g, "u": u, "d": d} for pre, g, u, d in units}
    text = open(args.text, encoding="utf-8", errors="ignore").read() if os.path.exists(args.text) else "x " * 500
    ids = tok(text, return_tensors="pt").input_ids
    cal, held = ids[:, : args.tokens], ids[:, args.tokens: 2 * args.tokens]
    rep = {"model": mid, "n_units": len(units)}

    model.zero_grad(set_to_none=True)
    loss = ce(model, cal)
    loss.backward()
    grads = grads_now(model)
    stats = unit_stats(model, units, grads)
    groups, cat = flatten(stats)
    rep["n_neurons"] = len(groups)
    rep["ce_cal"] = float(loss.detach())
    with torch.no_grad():
        rep["ce_held"] = float(ce(model, held))
    rep["mag_median"] = float(cat["mag"].median())
    rep["score_quantiles"] = {str(q): float(np.quantile(cat["score"].abs().numpy(), q))
                              for q in (0.5, 0.9, 0.99)}

    if args.validate:
        order = torch.argsort(cat["score"].abs(), descending=True)
        n = len(order)
        pick = [int(order[int(q * (n - 1))]) for q in np.linspace(0, 1, args.validate)]
        pred, meas, pred2 = [], [], []
        with torch.no_grad():
            ce0 = float(ce(model, held))
            for gi in pick:
                pre, i = groups[gi]
                saved = zero_group(model, pre, i, keys)
                meas.append(float(ce(model, held)) - ce0)
                restore(saved)
                s = float(cat["score"][gi])
                pred.append(-s)
                pred2.append(-s + 0.5 * float(cat["fish"][gi]) * float(cat["mag"][gi]) ** 2)
        rep["validate"] = {"n": len(pick), "spearman": spearman(np.array(pred), np.array(meas)),
                           "spearman_2nd_order": spearman(np.array(pred2), np.array(meas)),
                           "pred": pred, "measured": meas}
        print(f"validate: {len(pick)} ablations, Spearman(pred, measured dCE) = {rep['validate']['spearman']:.3f}"
              f"  (with Fisher 2nd order: {rep['validate']['spearman_2nd_order']:.3f})")

    if args.boost:
        weak = cat["mag"] < cat["mag"].median()
        cand = torch.nonzero(weak).flatten()
        order = cand[torch.argsort(cat["score"][cand].abs(), descending=True)]
        k = max(1, int(len(order) * args.topk_frac))
        sel = order[:k]
        controls = []
        for seed in range(args.seeds):
            rng = np.random.default_rng(seed)
            ctrl = rng.choice(len(groups), len(sel), replace=False)
            saved = []
            for _ in range(args.steps):
                model.zero_grad(set_to_none=True)
                ce(model, cal).backward()
                saved += update(model, ctrl, args.eta, grads_now(model), groups, keys)
            with torch.no_grad():
                controls.append(float(ce(model, held)))
            restore(saved)
        t0 = time.perf_counter()
        for _ in range(args.steps):
            model.zero_grad(set_to_none=True)
            ce(model, cal).backward()
            update(model, sel, args.eta, grads_now(model), groups, keys)
        with torch.no_grad():
            ce_h1 = float(ce(model, held))
        c = np.array(controls)
        rep["boost"] = {"k": int(k), "steps": args.steps, "eta": args.eta,
                        "heldout_before": rep["ce_held"], "heldout_after": ce_h1,
                        "control_mean": float(c.mean()), "control_std": float(c.std()),
                        "secs": time.perf_counter() - t0}
        print(f"boost: k={k} x {args.steps} steps  held-out CE {rep['ce_held']:.4f} -> {ce_h1:.4f}   "
              f"control {c.mean():.4f} +- {c.std():.4f}")
    model.zero_grad(set_to_none=True)
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--text", default="README.md")
    ap.add_argument("--validate", type=int, default=0)
    ap.add_argument("--boost", action="store_true")
    ap.add_argument("--eta", type=float, default=1e-3)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--topk-frac", type=float, default=0.01)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default="weakweight_report.json")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("XENO_THREADS", "4")))
    reps = []
    for m in args.model:            # dump after each model: one failure keeps the others
        reps.append(run(m, args))
        with open(args.out, "w") as f:
            json.dump(reps, f, indent=1)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
