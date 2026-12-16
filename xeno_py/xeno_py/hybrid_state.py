"""Per-layer-type decode-state audit for hybrid conv + attention models (e.g. LFM3).

Derives, from a Hugging Face config alone, which layers carry a growing KV cache,
which carry a fixed window cache, and which carry a fixed conv state, plus the
resulting state bytes versus an all-full-attention stack of the same depth.

This is a config-derived accounting, not a forward-pass measurement: it says
nothing about output drift. Exact Holder/thermal-window pruning is only listed as
applicable to full-attention layers (sliding windows of a few hundred tokens leave
little to prune, and conv layers have no KV cache).
"""
import argparse
import json

__all__ = ["classify_layers", "state_footprint", "audit_config"]


def classify_layers(cfg):
    kinds = list(cfg["layer_types"])
    return {
        "n_layers": len(kinds),
        "conv": [i for i, k in enumerate(kinds) if k == "conv"],
        "full_attention": [i for i, k in enumerate(kinds) if k == "full_attention"],
        "sliding_attention": [i for i, k in enumerate(kinds) if k == "sliding_attention"],
    }


def state_footprint(cfg, ctx_tokens, dtype_bytes=2):
    """State bytes at `ctx_tokens` of context.

    conv state is counted as hidden_size * conv_L_cache elements per conv layer
    (an upper bound: an implementation may keep conv_L_cache - 1 columns).
    """
    lay = classify_layers(cfg)
    kv_per_tok = 2 * int(cfg["num_key_value_heads"]) * int(cfg["head_dim"]) * dtype_bytes
    window = int(cfg.get("sliding_window", ctx_tokens))
    n_full = len(lay["full_attention"])
    n_slide = len(lay["sliding_attention"])
    n_conv = len(lay["conv"])
    full_b = n_full * kv_per_tok * ctx_tokens
    slide_b = n_slide * kv_per_tok * min(ctx_tokens, window)
    conv_b = n_conv * int(cfg["hidden_size"]) * int(cfg["conv_L_cache"]) * dtype_bytes
    total = full_b + slide_b + conv_b
    baseline = lay["n_layers"] * kv_per_tok * ctx_tokens
    return {
        "ctx_tokens": int(ctx_tokens),
        "kv_bytes_per_token_per_layer": kv_per_tok,
        "full_attention_bytes": full_b,
        "sliding_attention_bytes": slide_b,
        "conv_state_bytes": conv_b,
        "hybrid_total_bytes": total,
        "all_full_attention_baseline_bytes": baseline,
        "reduction_vs_all_full_attention_x": baseline / total,
    }


def audit_config(cfg, ctx_list=(4096, 32768, 262144), dtype_bytes=2):
    lay = classify_layers(cfg)
    return {
        "layers": {k: (len(v) if isinstance(v, list) else v) for k, v in lay.items()},
        "exact_kv_pruning_applicable_layers": lay["full_attention"],
        "exact_kv_pruning_not_applicable": {
            "conv": "no KV cache (fixed conv state)",
            "sliding_attention": f"window {cfg.get('sliding_window')} tokens leaves little to prune",
        },
        "assumptions": {
            "dtype_bytes": dtype_bytes,
            "conv_state_elements": "hidden_size * conv_L_cache (upper bound)",
        },
        "footprints": [state_footprint(cfg, c, dtype_bytes) for c in ctx_list],
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    with open(args.config, encoding="utf-8") as f:
        report = audit_config(json.load(f))
    txt = json.dumps(report, indent=2)
    print(txt)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(txt + "\n")
