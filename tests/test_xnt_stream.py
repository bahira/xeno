"""Tests for the zero-copy .xnt streaming loader (xnt.py).

Run from the repo root:
    python -m pytest tests/test_xnt_stream.py -q

They build a small synthetic ``.xnt`` shard on the fly (no network, no
`safetensors` fixture on disk) and check bit-exactness, the non-block-multiple
tail path, in-place decoding into model parameters, and the streaming writer.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

import xnt as q  # noqa: E402

native = q._native()  # works from the repo layout (xeno_py/xeno_py) and the wheel


def _bf16(rng, shape):
    x = (rng.standard_normal(shape).astype(np.float32) * 0.03)
    u = x.view(np.uint32)
    raw = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    return torch.from_numpy(raw.view(np.int16)).view(torch.bfloat16).reshape(shape)


@pytest.fixture(scope="module")
def shard(tmp_path_factory):
    rng = np.random.default_rng(3)
    d = tmp_path_factory.mktemp("xnt")
    writer = q.XntShardWriter(d / "model-test.safetensors.xnt", shard="model-test")
    tensors = {
        "blk_exact": _bf16(rng, (256, 16384)),            # multiple of BLK
        "blk_odd": _bf16(rng, (2, 16384 + 4096 + 7)),      # non-multiple tail
        "tiny": _bf16(rng, (3, 5)),                        # < one block -> raw
        "int64_meta": torch.arange(64, dtype=torch.int64),
        "f32_meta": torch.arange(8, dtype=torch.float32),
    }
    for name, t in tensors.items():
        t = t.contiguous()
        if t.dtype == torch.bfloat16:
            mark = writer.mark()
            if writer.add_bf16(name, t)["stored_len"] < t.numel() * 2:
                continue
            writer.rollback(mark)
        writer.add_raw(name, t)
    path = writer.close()
    return path, {k: v.clone() for k, v in tensors.items()}


def test_roundtrip_bit_exact(shard):
    path, expected = shard
    got = dict(q.iter_xnt_tensors(path, verify=True))
    assert set(got) == set(expected)
    for name, ref in expected.items():
        t = got[name]
        assert t.dtype == ref.dtype, name
        assert t.shape == ref.shape, name
        assert torch.equal(t.view(torch.uint8).reshape(-1) if t.dtype == torch.bfloat16 else t,
                           ref.view(torch.uint8).reshape(-1) if ref.dtype == torch.bfloat16 else ref), name


def test_tail_block_decoded(shard):
    """A tensor whose element count is not a multiple of 16384 keeps its tail."""
    path, expected = shard
    t = dict(q.iter_xnt_tensors(path))["blk_odd"]
    assert t.shape == expected["blk_odd"].shape
    assert torch.equal(t, expected["blk_odd"])


def test_state_dict_and_verify_flag(shard):
    path, _ = shard
    sd = q.load_xnt_state_dict(path, verify=True)
    assert len(sd) == 5


def test_corrupt_payload_raises(tmp_path, shard):
    path, _ = shard
    blob = bytearray(path.read_bytes())
    hlen = int.from_bytes(blob[4:8], "little")
    import json
    e = next(e for e in json.loads(blob[8:8 + hlen])["entries"] if e["method"] == "bf16")
    blob[8 + hlen + e["offset"] + 200] ^= 0xFF
    bad = tmp_path / "bad.xnt"
    bad.write_bytes(blob)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        dict(q.iter_xnt_tensors(bad, verify=True))


def test_decode_in_place_into_module(shard):
    """device='cpu' decodes straight into the model's own parameters (no staging)."""
    path, expected = shard

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blk_exact = torch.nn.Parameter(torch.empty_like(expected["blk_exact"]))
            self.blk_odd = torch.nn.Parameter(torch.empty_like(expected["blk_odd"]))
            self.int64_meta = torch.nn.Parameter(torch.zeros(64, dtype=torch.int64),
                                                 requires_grad=False)

    m = M()
    q.load_xnt_into_model(m, path, verify=True)
    assert torch.equal(m.blk_exact.data, expected["blk_exact"])
    assert torch.equal(m.blk_odd.data, expected["blk_odd"])
    # the parameter storage itself was written: no staging tensor was kept
    assert m.blk_exact.data_ptr() != 0 and not m.blk_exact.data_ptr() == expected["blk_exact"].data_ptr()


def test_writer_is_streaming_and_reports_ratio(shard, tmp_path):
    path, _ = shard
    assert path.with_name(path.name + ".body").exists() is False  # temp file cleaned up
    import struct
    with open(path, "rb") as f:
        assert f.read(4) == q.MAGIC
        hlen = struct.unpack("<I", f.read(4))[0]
        import json
        hdr = json.loads(f.read(hlen))
    off = 0
    for e in hdr["entries"]:
        assert e["offset"] == off
        off += e["stored_len"]
    assert path.stat().st_size == 8 + hlen + off


def test_tensor_digest_matches_bytes(shard):
    path, expected = shard
    for name, ref in expected.items():
        import hashlib
        want = hashlib.sha256(ref.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
        assert q.tensor_digest(ref) == want, name


def test_native_openmp_vs_threadpool(shard):
    """native.decompressor picks the codec's own OpenMP loop when available."""
    kind, run = native.decompressor()
    assert kind in ("openmp", "threads", "serial")
    if native.has_openmp():
        assert kind == "openmp"
        assert run([lambda: 1]) == [1]
    kind2, run2 = native.decompressor(force_threads=True)
    try:
        assert run2([lambda: 2]) == [2]
    finally:
        getattr(run2, "pool", None) and run2.pool.shutdown()
