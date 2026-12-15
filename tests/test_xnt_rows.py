"""Row-range decode from a .xnt shard (qwen4_xnt.iter_xnt_rows).

The codec decodes whole 16 384-element blocks; a row range must therefore be
widened to whole blocks and sliced back. This checks the widening and slicing
against the full-tensor decode, bit for bit, for row counts that do and do not
align with the block size.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

import qwen4_xnt as q  # noqa: E402


@pytest.fixture()
def shard(tmp_path):
    g = torch.Generator().manual_seed(0)
    tensors = {
        # 8192 elements per row: exactly half a codec block per row
        "a.weight": torch.randn(300, 8192, generator=g, dtype=torch.bfloat16).contiguous(),
        # odd row length: rows straddle block boundaries
        "b.weight": torch.randn(77, 1000, generator=g, dtype=torch.bfloat16).contiguous(),
        "c.bias": torch.randn(64, generator=g),
    }
    path = tmp_path / "model-00001-of-00001.xnt"
    w = q.XntShardWriter(path, shard="test")
    for name, t in tensors.items():
        if t.dtype == torch.bfloat16:
            w.add_bf16(name, t)
        else:
            w.add_raw(name, t)
    w.close()
    return path, tensors


@pytest.mark.parametrize("name", ["a.weight", "b.weight"])
def test_row_ranges_are_bit_exact(shard, name):
    path, tensors = shard
    ref = tensors[name]
    rows = ref.shape[0]
    for start, end in [(0, 1), (0, rows), (1, 2), (5, 17), (rows - 1, rows), (rows // 2, rows)]:
        got = q.iter_xnt_rows(path, name, start, end)
        assert got.shape == (end - start, ref.shape[1]), (start, end)
        assert torch.equal(got, ref[start:end]), f"{name}[{start}:{end}] is not bit-exact"


def test_default_range_is_the_whole_tensor(shard):
    path, tensors = shard
    assert torch.equal(q.iter_xnt_rows(path, "b.weight"), tensors["b.weight"])


def test_non_bf16_falls_back_to_full_decode(shard):
    path, tensors = shard
    assert torch.equal(q.iter_xnt_rows(path, "c.bias", 3, 9), tensors["c.bias"][3:9])


def test_unknown_name_and_empty_range(shard):
    path, _ = shard
    with pytest.raises(KeyError):
        q.iter_xnt_rows(path, "nope.weight")
    with pytest.raises(ValueError):
        q.iter_xnt_rows(path, "a.weight", 10, 10)
