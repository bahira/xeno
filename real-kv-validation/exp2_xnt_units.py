"""Experiment 2, local pre-check: per-tensor units of a .xnt tile the body exactly.

If body_off + entry.offset for every entry is a contiguous, sorted partition of
[body_off, filesize), then serving the .xnt through the VFS with one unit per
tensor needs no re-packing: every unit is exactly one tensor's stored blob, and
the consumer (a loader reading tensor by tensor) never pays the outer .xeno
decode for data it does not read.

Also measures the cheap half of the double-decode question: how many bytes the
outer container would have to decode for one requested tensor (whole container
vs the tensor's stored_len).
"""
import sys
import torch

sys.path.insert(0, ".")
from xnt import XntShardWriter, _open_shard, iter_xnt_tensors  # noqa: E402

out = "xnt_units_check.xnt"
torch.manual_seed(0)
ts = {
    "a.w": torch.randn(64, 32).to(torch.bfloat16),
    "b.w": torch.randn(32, 16).to(torch.bfloat16),
    "c.bias": torch.randn(128).to(torch.bfloat16),
}
w = XntShardWriter(out, shard="synthetic")
for name, t in ts.items():
    w.add_bf16(name, t)
w.close()

fp, mm, mv, entries, body_off = _open_shard(out)
size = len(mv)

# tiling: each unit is [body_off+offset, +stored_len), contiguous and sorted
spans = sorted((body_off + e["offset"], body_off + e["offset"] + e["stored_len"]) for e in entries)
cur = body_off
ok = True
for lo, hi in spans:
    if lo != cur:
        ok = False
        print(f"GAP/OVERLAP: expected {cur}, got {lo}")
    cur = hi
ok = ok and cur == size
print(f"units: {len(entries)} | body_off {body_off} | file {size} B | tiling exact: {ok}")

# every unit decodes to its tensor, bit-exact
back = dict(iter_xnt_tensors(out, device="cpu", verify=False))
for name, t in ts.items():
    same = torch.equal(back[name].to(torch.bfloat16), t)
    print(f"  {name}: shape {tuple(back[name].shape)} bit-exact {same}")

# double-decode cost for one tensor: whole container vs the unit alone
one = min(e["stored_len"] for e in entries)
print(f"one-tensor read: unit {one} B vs whole container {size - body_off} B "
      f"({(size - body_off) / one:.1f}x less to decode per access)")
fp.close()
del back, entries, mv
mm.close()
