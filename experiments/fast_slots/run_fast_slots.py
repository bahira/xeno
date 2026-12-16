"""Fast-slot discovery on Qwen: with ONE backward pass, rank the (layer, head)
slots whose attention-output edit most moves a "dumb" model toward a "smart" one,
then verify the ranking with real patched forwards.

Method
  A = Qwen2.5-0.5B (dumb), B = Qwen2.5-0.5B-Instruct (smart), same architecture.
  calibration tokens:
    - forward both models, capture each attention's o_proj input (per-head space);
    - one backward of A's CE loss: gradient g of the loss w.r.t. every head output.
  per slot s = (layer, head):
    spear  u_s = -mean_t g[t, s]          (direction that reduces the loss)
    delta  d_s = mean_t (B - A)[t, s]     (the measured dumb->smart displacement)
    discovered formula   p_s = <u_s, d_s>   (first-order predicted loss drop)
  verify on HELD-OUT text: patch o_proj inputs with alpha * d_s on the top-k slots
  and measure CE. Controls: random slots, alpha sweep, instruct CE (ceiling).

Reported: base/instruct/patched CE, fraction of the gap closed, rank concentration
of the deltas (participation ratio), Spearman correlation between p_s and the
measured single-slot drops for a small verified subset.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import Qwen2Attention

DUMB = "Qwen/Qwen2.5-0.5B"
SMART = "Qwen/Qwen2.5-0.5B-Instruct"


def load_text():
    import pyarrow.parquet as pq

    pat = os.path.expanduser(
        "~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/"
        "wikitext-2-raw-v1/validation-00000-of-00001.parquet"
    )
    files = glob.glob(pat)
    if files:
        return "".join(pq.read_table(files[0], columns=["text"]).column("text").to_pylist())
    from datasets import load_dataset  # CI fallback

    return "\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1",
                                 split="validation")["text"])


def ce_loss_ppl(logits, ids):
    lg = np.asarray(logits.detach().cpu(), dtype=np.float64)[:-1]
    tgt = ids[0, 1:].numpy()
    lg = lg - lg.max(axis=-1, keepdims=True)
    logp = lg - np.log(np.exp(lg).sum(axis=-1, keepdims=True))
    nll = -logp[np.arange(tgt.shape[0]), tgt]
    return float(nll.mean()), float(np.exp(nll.mean()))


def attn_modules(model):
    for m in model.modules():
        if isinstance(m, Qwen2Attention):
            yield m


def capture(model, ids, need_grad=False):
    """Forward; capture o_proj inputs per layer. With need_grad, retains grads."""
    store, handles = {}, []
    for m in attn_modules(model):
        layer = m.layer_idx

        def pre(mod, args, layer=layer):
            t = args[0]
            if t.requires_grad:
                t.retain_grad()
            store[layer] = t

        handles.append(m.o_proj.register_forward_pre_hook(pre))
    with torch.set_grad_enabled(need_grad):
        logits = model(ids).logits[0].float()
    for h in handles:
        h.remove()
    return logits, store


def patched_logits(model, ids, patches, alpha, cond=None):
    """Forward where each slot (layer, head) gets +alpha*delta on its o_proj input.

    With `cond`, the delta is the discovered linear function
    delta_t = (x_t - mu) @ W instead of the constant mean displacement.
    """
    handles = []
    for m in attn_modules(model):
        layer = m.layer_idx
        slots = [(h, v) for (l, h), v in patches.items() if l == layer]
        if not slots:
            continue

        def pre(mod, args, slots=slots, layer=layer):
            t = args[0].clone()
            for h, v in slots:
                sl = slice(h * HD, (h + 1) * HD)
                if cond is not None:
                    mu, W = cond[(layer, h)]
                    x = t[0, :, sl].numpy() - mu
                    t[0, :, sl] += alpha * torch.from_numpy(x @ W)
                else:
                    t[0, :, sl] += alpha * torch.from_numpy(v)
            return (t,)

        handles.append(m.o_proj.register_forward_pre_hook(pre))
    with torch.no_grad():
        logits = model(ids).logits[0].float()
    for h in handles:
        h.remove()
    return logits


def spearman(x, y):
    def rank(v):
        order = np.argsort(v)
        r = np.empty_like(order, dtype=np.float64)
        r[order] = np.arange(len(v))
        return r
    rx, ry = rank(np.asarray(x)), rank(np.asarray(y))
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    return float(rx @ ry / max(np.linalg.norm(rx) * np.linalg.norm(ry), 1e-12))


def kl_nats(logits_p, logits_q):
    """KL(P || Q) in nats, averaged over positions (P = reference distribution)."""
    lp = np.asarray(logits_p.detach().cpu(), dtype=np.float64)
    lq = np.asarray(logits_q.detach().cpu(), dtype=np.float64)
    lp = lp - lp.max(-1, keepdims=True)
    lq = lq - lq.max(-1, keepdims=True)
    logp = lp - np.log(np.exp(lp).sum(-1, keepdims=True))
    logq = lq - np.log(np.exp(lq).sum(-1, keepdims=True))
    return float((np.exp(logp) * (logp - logq)).sum(-1).mean())


HD = 64  # head_dim, set from the config in main


def main():
    global HD
    ap = argparse.ArgumentParser()
    ap.add_argument("--dumb", default=DUMB)
    ap.add_argument("--smart", default=SMART)
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", default="fast_slots_report.json")
    ap.add_argument("--verify-single", type=int, default=6)
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    tok = AutoTokenizer.from_pretrained(args.dumb)
    text = load_text()
    cal_ids = tok(text[:8192], return_tensors="pt").input_ids[:, : args.tokens]
    eval_ids = tok(text[8192:16384], return_tensors="pt").input_ids[:, : args.tokens]

    def load(name):
        return AutoModelForCausalLM.from_pretrained(
            name, dtype=torch.float32, attn_implementation="sdpa")

    dumb = load(args.dumb)
    smart = load(args.smart)
    dumb.eval()
    smart.eval()
    cfg = dumb.config
    n_heads = cfg.num_attention_heads
    HD = getattr(cfg, "head_dim", None) or cfg.hidden_size // n_heads
    n_layers = cfg.num_hidden_layers
    print(f"layers={n_layers} heads={n_heads} head_dim={HD}", flush=True)

    # --- one forward (both models) + one backward (dumb) on calibration ----------
    logits_a, store_a = capture(dumb, cal_ids, need_grad=True)
    loss = torch.nn.functional.cross_entropy(logits_a[:-1], cal_ids[0, 1:])
    loss.backward()
    grads = {l: store_a[l].grad[0].float().numpy() for l in store_a}
    dumb.zero_grad(set_to_none=True)
    del loss

    with torch.no_grad():
        _, store_b = capture(smart, cal_ids, need_grad=False)

    # --- per-slot spear, delta, predicted gain, conditional map -------------------
    slots, deltas, preds, cond = [], [], [], {}
    for layer in range(n_layers):
        A_out = store_a[layer][0].float().detach().numpy()   # [T, hidden]
        B_out = store_b[layer][0].float().numpy()
        g = grads[layer].mean(axis=0)                        # [hidden]
        d_all = (B_out - A_out).mean(axis=0)
        for h in range(n_heads):
            sl = slice(h * HD, (h + 1) * HD)
            slots.append((layer, h))
            deltas.append(d_all[sl])
            preds.append(float(-(g[sl] @ d_all[sl])))        # predicted loss drop
            X = A_out[:, sl]
            D = B_out[:, sl] - X
            mu = X.mean(axis=0)
            Xc = X - mu
            lam = 1e-2 * max(np.trace(Xc.T @ Xc) / HD, 1e-9)
            W = np.linalg.solve(Xc.T @ Xc + lam * np.eye(HD), Xc.T @ (D - D.mean(axis=0)))
            cond[(layer, h)] = (mu.astype(np.float32), W.astype(np.float32))
    order = np.argsort(preds)[::-1]
    patches_all = {slots[i]: deltas[i].astype(np.float32) for i in order}

    # rank concentration of the discovered deltas
    D = np.stack(deltas).astype(np.float64)            # [n_slots, HD]
    sv = np.linalg.svd(D, compute_uv=False) ** 2
    participation = float(sv.sum() ** 2 / max((sv ** 2).sum(), 1e-12))

    # --- verify on held-out text ---------------------------------------------------
    with torch.no_grad():
        base_l = dumb(eval_ids).logits[0].float()
        smart_l = smart(eval_ids).logits[0].float()
    base_ce, base_ppl = ce_loss_ppl(base_l, eval_ids)
    smart_ce, smart_ppl = ce_loss_ppl(smart_l, eval_ids)

    rng = np.random.default_rng(0)
    rand_slots = {slots[i]: deltas[i].astype(np.float32)
                  for i in rng.choice(len(slots), size=10, replace=False)}

    def run(patches, alpha, cond_map=None):
        lg = patched_logits(dumb, eval_ids, patches, alpha, cond=cond_map)
        ce, ppl = ce_loss_ppl(lg, eval_ids)
        agree = float((lg.argmax(-1) == smart_l.argmax(-1)).float().mean())
        return ce, ppl, agree, kl_nats(smart_l, lg)

    kl_base = kl_nats(smart_l, base_l)

    results = {}
    for k in (1, 3, 10, 30):
        top = dict(list(patches_all.items())[:k])
        results[f"top{k}_a1.0"] = run(top, 1.0)
    top10 = dict(list(patches_all.items())[:10])
    for alpha in (0.5, 1.5):
        results[f"top10_a{alpha}"] = run(top10, alpha)
    results["top10_cond_a1.0"] = run(top10, 1.0, cond)   # discovered linear function
    results["random10_a1.0"] = run(rand_slots, 1.0)

    # measured single-slot drops for a verified subset (top + random)
    single = {}
    for i in list(order[: args.verify_single]) + list(rng.choice(len(slots), size=3, replace=False)):
        ce, _, _, _ = run({slots[i]: deltas[i].astype(np.float32)}, 1.0)
        single[f"L{slots[i][0]}H{slots[i][1]}"] = (float(preds[i]), float(ce))
    rho = spearman([v[0] for v in single.values()], [v[1] for v in single.values()])

    def frac_closed(ce):
        denom = base_ce - smart_ce
        if denom <= 1e-9:  # the "smart" model is not better on this CE: gap undefined
            return None
        return float((base_ce - ce) / denom)

    report = {
        "dumb": args.dumb, "smart": args.smart, "tokens": int(eval_ids.shape[1]),
        "n_slots": len(slots),
        "base_ce": base_ce, "base_ppl": base_ppl,
        "smart_ce": smart_ce, "smart_ppl": smart_ppl,
        "kl_smart_to_base_nats": kl_base,
        "delta_svd_participation_ratio": participation,
        "patched": {k: {"ce": v[0], "ppl": v[1], "argmax_agree_smart": v[2],
                        "kl_smart_to_patched_nats": v[3],
                        "kl_reduction_pct": 100.0 * (kl_base - v[3]) / kl_base,
                        "gap_closed": frac_closed(v[0])}
                    for k, v in results.items()},
        "single_slot": {k: {"predicted_drop": v[0], "measured_ce": v[1]}
                        for k, v in single.items()},
        "spearman_pred_vs_measured": rho,
        "top10_slots": [f"L{l}H{h}" for (l, h) in list(patches_all)[:10]],
        "not_measured": [
            "generation quality / any behavioral trait: only teacher-forced CE was measured",
            "commonsense or reasoning accuracy: no benchmark was run",
        ],
    }
    print(json.dumps(report, indent=2), flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    md = f"""# Fast-slot discovery on Qwen ({args.dumb} -> {args.smart})

| Quantity | Value |
|---|---|
| Slots (layer x head) | {len(slots)} |
| Base CE / ppl | {base_ce:.4f} / {base_ppl:.2f} |
| Instruct CE / ppl (reference) | {smart_ce:.4f} / {smart_ppl:.2f} |
| KL(instruct || base) | {kl_base:.4f} nats |
| Delta SVD participation ratio | {participation:.2f} |
| Spearman(predicted, measured) | {rho:.3f} |

Patched (alpha=1 unless noted):
""" + "\n".join(
        f"- {k}: CE {v[0]:.4f}, ppl {v[1]:.2f}, argmax agree {v[2] * 100:.1f}%, "
        f"KL {v[3]:.4f} ({100.0 * (kl_base - v[3]) / kl_base:.1f}% reduction), "
        f"gap closed " + ("n/a" if frac_closed(v[0]) is None else f"{frac_closed(v[0]) * 100:.1f}%")
        for k, v in results.items()) + "\n"
    with open(args.out.replace(".json", ".md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(f"wrote {args.out} and {args.out.replace('.json', '.md')}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
