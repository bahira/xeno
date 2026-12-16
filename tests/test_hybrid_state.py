import glob
import json
import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "xeno_py"))

from xeno_py.hybrid_state import audit_config, classify_layers, state_footprint

SYNTH = {
    "layer_types": ["conv", "full_attention", "sliding_attention", "conv"],
    "hidden_size": 8,
    "num_key_value_heads": 2,
    "head_dim": 4,
    "conv_L_cache": 3,
    "sliding_window": 5,
}


def test_state_footprint_hand_checked_arithmetic():
    lay = classify_layers(SYNTH)
    assert lay["conv"] == [0, 3] and lay["full_attention"] == [1] and lay["sliding_attention"] == [2]
    f = state_footprint(SYNTH, ctx_tokens=10, dtype_bytes=2)
    # kv/token/layer = 2*2*4*2 = 32 ; full = 32*10 ; sliding = 32*min(10,5) ; conv = 2*8*3*2
    assert f["kv_bytes_per_token_per_layer"] == 32
    assert f["full_attention_bytes"] == 320
    assert f["sliding_attention_bytes"] == 160
    assert f["conv_state_bytes"] == 96
    assert f["hybrid_total_bytes"] == 576
    assert f["all_full_attention_baseline_bytes"] == 1280
    assert abs(f["reduction_vs_all_full_attention_x"] - 1280 / 576) < 1e-12


def test_sliding_window_caps_and_pruning_scope():
    short = state_footprint(SYNTH, ctx_tokens=3)
    assert short["sliding_attention_bytes"] == 32 * 3  # context shorter than window
    rep = audit_config(SYNTH, ctx_list=(10,))
    assert rep["exact_kv_pruning_applicable_layers"] == [1]
    assert set(rep["exact_kv_pruning_not_applicable"]) == {"conv", "sliding_attention"}


def test_real_lfm3_config_layer_mix_if_cached():
    hits = glob.glob(os.path.expanduser(
        "~/.cache/huggingface/hub/models--LiquidAI--LFM3-1.7B/snapshots/*/config.json"))
    if not hits:
        pytest.skip("LiquidAI/LFM3-1.7B not in the local Hugging Face cache")
    with open(hits[0], encoding="utf-8") as f:
        cfg = json.load(f)
    lay = classify_layers(cfg)
    assert lay["n_layers"] == cfg["num_hidden_layers"]
    assert len(lay["conv"]) + len(lay["full_attention"]) + len(lay["sliding_attention"]) == lay["n_layers"]
    f = state_footprint(cfg, ctx_tokens=32768)
    assert f["hybrid_total_bytes"] < f["all_full_attention_baseline_bytes"]
