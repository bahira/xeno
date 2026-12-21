"""Generic (non-Qwen4) shard handling for xnt.py.

The shard names and count must come from a model's own
``model.safetensors.index.json`` instead of the hardcoded Qwen4 values, and a
pack/unpack round-trip must stay bit-exact. Runs offline on tiny shards.
"""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

import xnt as q  # noqa: E402


def test_index_drives_names_and_roundtrip(tmp_path, monkeypatch):
    from safetensors.torch import load_file, save_file

    d = tmp_path / "model"
    d.mkdir()
    shards = {
        "custom-00001-of-00002.safetensors": {
            "a.weight": torch.randn(8, 16, dtype=torch.bfloat16).contiguous(),
        },
        "custom-00002-of-00002.safetensors": {
            "b.weight": torch.randn(16, dtype=torch.bfloat16).contiguous(),
            "b.bias": torch.randn(16),
        },
    }
    for name, tensors in shards.items():
        save_file(tensors, str(d / name))
    index = {"weight_map": {k: name for name, ts in shards.items() for k in ts},
             "metadata": {"total_size": 123}}
    (d / "model.safetensors.index.json").write_text(json.dumps(index))

    monkeypatch.setattr(q, "WORK", d)
    monkeypatch.setattr(q, "SHARD_NAMES", [])
    monkeypatch.setattr(q, "TOTAL_SHARDS", 33)
    q.use_index(d / "model.safetensors.index.json")

    assert q.TOTAL_SHARDS == 2
    assert q.shard_name(2) == "custom-00002-of-00002.safetensors"

    rt = tmp_path / "roundtrip"
    for n in (1, 2):
        q.pack_shard(n)
        out = q.unpack_shard(n, out_dir=rt)
        assert out.name == q.shard_name(n)

    for name in shards:
        got = load_file(str(rt / name))
        exp = load_file(str(d / name))
        assert got.keys() == exp.keys()
        for k in exp:
            assert torch.equal(got[k], exp[k]), f"{name}:{k} is not bit-exact"
