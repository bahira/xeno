"""Pack, stream-load, or unpack Qwen4 safetensors shards tensor by tensor with XENO BF16.

BF16 tensors go through xeno_py.compress_bf16 (lossless on the BF16 payload);
every other dtype is stored raw. Each shard becomes one .xnt container:

    b"XNT1" | u32 header_len (LE) | JSON header | concatenated blobs

The JSON header lists, per tensor: name, dtype, shape, method, n, lengths,
offset and the sha256 of the original bytes, so both streaming load and unpack
can verify every tensor bit-for-bit.

Direct PyTorch / Transformers loading (ZERO .safetensors disk unpacking):
  from xnt import load_xnt_into_model
  load_xnt_into_model(model, shard_dir="./qwen4-xeno", device="cuda")

CLI Usage:
  python xnt.py pack    --shards 33
  python xnt.py unpack  --shards 33            # optional safetensors rebuild
  # any HF-style model: shard names/count come from its index, not from Qwen4
  python xnt.py pack --work ./my-model --index ./my-model/model.safetensors.index.json --shards 1-4
  python xnt.py pack    --shards 33 --publish  # pack then upload
  python benchmarks/bench_xnt_load.py --file model-00001-of-00033.safetensors.xnt

HF_TOKEN must be set for --publish. Source repo: Qwen/Qwen4-35B-A3B (Apache-2.0).

Fast path (v0.9.1.2)
------------------
Loading a .xnt shard used to cost three full-size copies per BF16 tensor
(mmap slice -> np.uint16 -> ``.copy()`` -> torch tensor) plus a fourth
temporary for the optional SHA-256 check. The loader now decodes **in place**
into the destination ``torch.bfloat16`` storage straight from ``memoryview``
slices of the mmap, hashes a ``memoryview`` of the tensor (no
``ctypes.string_at`` copy) and lets the codec's own OpenMP loop own every core
(a Python thread pool only oversubscribed it). ``benchmarks/bench_xnt_load.py``
measures the result in GB/s and verifies ``0`` SHA-256 mismatches.
"""
import argparse
import hashlib
import json
import mmap
import os
import struct
import sys
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Sequence, Tuple, Union

import numpy as np
import torch

SRC_REPO = "Qwen/Qwen4-35B-A3B"
TOTAL_SHARDS = 33
WORK = Path(__file__).resolve().parent / "qwen4-work"
MAGIC = b"XNT1"
# Filled by use_index(); empty means "reconstruct model-NNNNN-of-MMMMM names".
SHARD_NAMES: List[str] = []


def _np_dtypes():
    import numpy as np
    return {"bfloat16": np.uint16, "float32": np.float32, "float16": np.float16,
            "float64": np.float64, "int8": np.int8, "uint8": np.uint8,
            "int16": np.int16, "uint16": np.uint16, "int32": np.int32,
            "uint32": np.uint32, "int64": np.int64, "uint64": np.uint64,
            "bool": np.bool_}


_NP_DTYPES = _np_dtypes()


def _pkg():
    """The ``xeno_py`` package, whether run from the repo or pip-installed."""
    try:
        import xeno_py.xeno_py as pkg   # repo layout: xeno_py/xeno_py/
    except ImportError:
        import xeno_py as pkg           # installed wheel: xeno_py/
    return pkg


def _xp():
    return _pkg()


def _native():
    return _pkg().native


def shard_name(i: int) -> str:
    if SHARD_NAMES:
        return SHARD_NAMES[i - 1]
    return f"model-{i:05d}-of-{TOTAL_SHARDS:05d}.safetensors"


def use_index(path: Union[str, Path]) -> None:
    """Take shard names and count from a ``model.safetensors.index.json``.

    This is what makes the tool model-agnostic: nothing is hardcoded to Qwen4
    once an index is provided.
    """
    global TOTAL_SHARDS, SHARD_NAMES
    index = json.loads(Path(path).read_text(encoding="utf-8"))
    SHARD_NAMES = sorted(set(index["weight_map"].values()))
    TOTAL_SHARDS = len(SHARD_NAMES)


def sha256(b) -> str:
    return hashlib.sha256(b).hexdigest()


def tensor_digest(t: torch.Tensor) -> str:
    """SHA-256 of a tensor's bytes, without duplicating it in RAM.

    Hashes a ``memoryview`` over the tensor storage instead of materialising a
    full-size ``bytes`` object (the previous ``ctypes.string_at(ptr, nbytes)``
    path allocated a second copy of every tensor it verified).
    """
    tc = t.detach()
    if tc.device.type != "cpu":
        tc = tc.cpu()
    if not tc.is_contiguous():
        tc = tc.contiguous()
    return hashlib.sha256(memoryview(tc.view(torch.uint8).numpy())).hexdigest()


def _decode_into(
    payload,
    offsets,
    entry: dict,
    *,
    into: torch.Tensor = None,
    native=None,
    fn=None,
) -> torch.Tensor:
    """XENO-decode one ``method == "bf16"`` entry into a BF16 destination tensor.

    ``payload`` / ``offsets`` are ``memoryview`` slices of the shard mmap, so the
    compressed bytes are never copied. The codec works on whole 16 384-element
    blocks; a non-multiple tail is decoded into one small scratch block and only
    its useful prefix is copied out.
    """
    native = native or _native()
    shape = tuple(int(d) for d in entry["shape"])
    n = int(entry["n"])
    blk = native.BLK
    whole = n - (n % blk)

    dst = into if into is not None else torch.empty(shape, dtype=torch.bfloat16)
    flat = dst.view(torch.uint16).reshape(-1)
    if whole:
        native.decompress_to_uint16(payload, offsets, whole, flat[:whole], fn=fn)
    if whole < n:
        scratch = native.decompress_to_uint16(payload, offsets, native.padded_n(n), fn=fn)
        flat[whole:n] = torch.from_numpy(scratch[whole:n])
    return dst.view(shape)


def _open_shard(path: Union[str, Path]):
    """mmap a .xnt shard and parse its header -> ``(fp, mm, mv, entries, body_off)``."""
    fp = open(path, "rb")
    try:
        mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
    except Exception:
        fp.close()
        raise
    if mm[:4] != MAGIC:
        mm.close()
        fp.close()
        raise ValueError(f"{path}: invalid magic {mm[:4]!r} (expected {MAGIC!r})")
    hlen = struct.unpack("<I", mm[4:8])[0]
    entries = json.loads(mm[8:8 + hlen].decode("utf-8"))["entries"]
    return fp, mm, memoryview(mm), entries, 8 + hlen


def _readonly_view(buf, dtype) -> torch.Tensor:
    """Zero-copy torch view of a read-only mmap slice, without the numpy warning."""
    import warnings
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
        return torch.from_numpy(np.frombuffer(buf, dtype=dtype))


def _close_mmap(mv, mm, fp) -> None:
    """Release a shard mmap, tolerating views still alive (e.g. in a traceback)."""
    try:
        mv.release()
        mm.close()
    except BufferError:
        pass
    finally:
        fp.close()


def iter_xnt_rows(
    path: Union[str, Path],
    name: str,
    row_start: int = 0,
    row_end: int | None = None,
):
    """Decode rows ``[row_start, row_end)`` of one BF16 tensor from the shard mmap.

    No header change is needed: the codec stores one 64-bit offset per 16 384-element
    block right after the payload, so a row range maps to a block range by arithmetic
    alone. The requested rows are widened to the blocks that cover them, those blocks
    are decoded, and the exact rows are sliced out and returned as a BF16 tensor.

    Limits: ``sha256`` verification is per whole tensor, not per chunk, so a chunk is
    checked by the caller (e.g. against a full decode). Rows are addressed in the
    tensor's own 2D shape; other dtypes fall back to a full decode.
    """
    fp, mm, mv, entries, body_off = _open_shard(path)
    try:
        entry = next((e for e in entries if e["name"] == name), None)
        if entry is None:
            raise KeyError(f"{name!r} not in {path}")
        shape = tuple(int(d) for d in entry["shape"])
        if entry["method"] != "bf16" or len(shape) != 2:
            t = next(t for n, t in iter_xnt_tensors(path) if n == name)
            rows = t[row_start:row_end]
            return rows
        rows, cols = shape
        row_end = rows if row_end is None else min(int(row_end), rows)
        row_start = max(0, int(row_start))
        if not row_start < row_end:
            raise ValueError(f"empty row range [{row_start}, {row_end}) for shape {shape}")

        blk = _native().BLK
        lo = body_off + entry["offset"]
        payload = memoryview(mv)[lo:lo + entry["payload_len"]]
        offsets = np.frombuffer(mv[lo + entry["payload_len"]:lo + entry["stored_len"]], dtype=np.uint64)
        first, last = row_start * cols, row_end * cols
        b0, b1 = first // blk, min((last + blk - 1) // blk, len(offsets))
        po = int(offsets[b0])
        pend = int(offsets[b1]) if b1 < len(offsets) else entry["payload_len"]
        # Rebased and owned: the codec reads the offset table with aligned loads.
        sub = np.array([int(o) - po for o in offsets[b0:b1]] + [pend - po], dtype=np.uint64)

        flat = _native().decompress_to_uint16(payload[po:pend], sub.tobytes(), (b1 - b0) * blk)
        a, b = first - b0 * blk, last - b0 * blk
        out = torch.from_numpy(flat[a:b].copy().view(np.uint16)).view(torch.bfloat16)
        return out.view(row_end - row_start, cols)
    finally:
        _close_mmap(mv, mm, fp)


def iter_xnt_tensors(
    path: Union[str, Path],
    *,
    device: str = "cpu",
    verify: bool = False,
    into: Dict[str, torch.Tensor] = None,
    pin_memory: bool = False,
    skip_names: Iterable[str] = None,
) -> Iterator[Tuple[str, torch.Tensor]]:
    """Stream tensors directly from a .xnt shard via mmap (zero disk unpacking).

    Decompresses each BF16 tensor on the fly via XENO SIMD and yields
    ``(name, tensor)`` straight into RAM or VRAM without writing unpacked
    ``.safetensors`` files to disk.

    Zero-copy path: every compressed blob is decoded **in place** into a fresh
    ``torch.bfloat16`` tensor (one pass, no NumPy staging copy); ``verify=True``
    hashes a ``memoryview`` of that tensor, so verification no longer allocates
    a second copy per tensor.

    ``into`` (optional) maps names to pre-allocated destination tensors (e.g.
    the model's own parameters) so the decode lands directly in live weights.
    ``pin_memory=True`` page-locks the CPU staging tensors so a
    ``device="cuda"`` copy can overlap with the next decode.
    ``skip_names`` (optional) omits tensor names already handled elsewhere.
    """
    fp, mm, mv, entries, body_off = _open_shard(path)
    native = _native()
    into = into or {}
    skip_set = set(skip_names) if skip_names else None
    try:
        for e in entries:
            if skip_set and e["name"] in skip_set:
                continue
            lo = body_off + e["offset"]
            hi = lo + e["stored_len"]
            if e["method"] == "bf16":
                t = _decode_into(mv[lo:lo + e["payload_len"]], mv[lo + e["payload_len"]:hi],
                                 e, into=into.get(e["name"]), native=native)
            else:
                # Read-only mmap view -> tensor, then one copy into a writable
                # allocation. Non-BF16 tensors are a tiny fraction of a shard.
                # np.frombuffer shares the mmap (no copy, and unlike
                # torch.frombuffer it stays quiet on a read-only buffer).
                dt = getattr(torch, e["dtype"])
                src = _readonly_view(mv[lo:hi], _NP_DTYPES[e["dtype"]])
                t = into.get(e["name"])
                if t is None:
                    t = torch.empty(tuple(e["shape"]), dtype=dt,
                                    pin_memory=pin_memory and device != "cpu")
                t.view(torch.uint8).reshape(-1).copy_(src.reshape(-1).view(torch.uint8))
                t = t.view(tuple(e["shape"]))
            if verify and tensor_digest(t) != e["sha256"]:
                raise ValueError(f"SHA-256 mismatch on {e['name']} in {path}")
            yield e["name"], (t.to(device, non_blocking=True) if device != "cpu" else t)
    finally:
        _close_mmap(mv, mm, fp)


def load_xnt_state_dict(
    paths: Union[str, Path, Iterable[Union[str, Path]]],
    *,
    device: str = "cpu",
    verify: bool = False,
) -> Dict[str, torch.Tensor]:
    """Load one or more .xnt shards (or a directory of shards) directly into a state_dict."""
    if isinstance(paths, (str, Path)):
        p = Path(paths)
        shard_paths = sorted(p.glob("*.xnt")) if p.is_dir() else [p]
    else:
        shard_paths = [Path(p) for p in paths]
    state: Dict[str, torch.Tensor] = {}
    for sp in shard_paths:
        for name, tensor in iter_xnt_tensors(sp, device=device, verify=verify):
            state[name] = tensor
    return state


def load_xnt_into_model(
    model: torch.nn.Module,
    shard_dir: Union[str, Path],
    *,
    device: str = "cpu",
    verify: bool = False,
    strict: bool = False,
) -> None:
    """Stream .xnt shards directly into a PyTorch / HF Transformers model, shard by shard.

    Peak disk overhead is 0 bytes (no unpacked .safetensors written) and peak
    host staging RAM is bounded to a single shard at a time. With
    ``device="cpu"`` the BF16 weights are decoded **in place into the model's
    own parameters** (``into=``), so no full-size staging tensor is allocated.
    """
    p = Path(shard_dir)
    shard_paths = sorted(p.glob("*.xnt")) if p.is_dir() else [p]
    if not shard_paths:
        raise FileNotFoundError(f"No .xnt shards found in {shard_dir}")
    targets: Dict[str, torch.Tensor] = {}
    if device == "cpu":
        for name, buf in list(model.named_parameters()) + list(model.named_buffers()):
            if buf.dtype == torch.bfloat16 and buf.is_contiguous():
                targets[name] = buf.detach()
    for sp in shard_paths:
        shard_sd = dict(iter_xnt_tensors(sp, device=device, verify=verify, into=targets))
        model.load_state_dict(shard_sd, strict=strict, assign=(device != "cpu"))
        del shard_sd


def _attach_one_shard(
    model: torch.nn.Module,
    shard: Union[str, Path],
    *,
    device: str = "cpu",
    verify: bool = False,
    min_features: int = 512,
    skip: Sequence[str] = ("lm_head",),
    hot_modules: Sequence[str] = (),
    lib=None,
    exact_check: bool = False,
    row_chunk: int = 1024,
    pending_biases: Dict[str, object] = None,
) -> Tuple[int, int, int, int]:
    """Attach one `.xnt` shard into `model`, swapping eligible Linears to `XenoInfLinear`."""
    native = _native()
    pkg = _pkg()
    XenoInfLinear, load_spear_lib = pkg.XenoInfLinear, pkg.xeno_inf.load_spear_lib
    lib = lib or load_spear_lib()

    fp, mm, mv, entries, body_off = _open_shard(shard)
    by_name = {e["name"]: e for e in entries}
    exclude = tuple(skip) + tuple(hot_modules)
    packed_names = set()
    stats = [0, 0, 0, 0]
    dev_obj = torch.device(device)
    try:
        for name, module in list(model.named_modules()):
            if not name:
                continue
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            e = by_name.get(name + ".weight")
            if e is None:
                continue
            if torch.nn.modules.linear.Linear in type(module).__mro__ and e["method"] == "bf16" \
                    and len(e["shape"]) == 2 and int(e["shape"][1]) >= min_features \
                    and not any(s in name for s in exclude):
                lo = body_off + e["offset"]
                payload = mv[lo:lo + e["payload_len"]]
                offsets = mv[lo + e["payload_len"]:lo + e["stored_len"]]
                n = int(e["n"])
                dense = torch.empty(tuple(e["shape"]), dtype=torch.bfloat16)
                flat = dense.view(torch.uint16).reshape(-1)
                whole = n - n % native.BLK
                if whole:
                    native.decompress_to_uint16(payload, offsets, whole, flat[:whole])
                if whole < n:
                    scratch = native.decompress_to_uint16(payload, offsets, native.padded_n(n))
                    flat[whole:n] = torch.from_numpy(scratch[whole:n])
                if verify and tensor_digest(dense) != e["sha256"]:
                    raise ValueError(f"SHA-256 mismatch on {e['name']} in {shard}")
                bias = None
                eb = by_name.get(name + ".bias")
                if eb is not None:
                    lb = body_off + eb["offset"]
                    bias = _readonly_view(mv[lb:lb + eb["stored_len"]], _NP_DTYPES[eb["dtype"]])
                    if verify and tensor_digest(bias) != eb["sha256"]:
                        raise ValueError(f"SHA-256 mismatch on {eb['name']} in {shard}")
                    packed_names.add(name + ".bias")
                elif getattr(module, "bias", None) is not None and pending_biases is not None:
                    pending_biases[name + ".bias"] = (parent, attr)

                packed = XenoInfLinear.from_bf16(dense, bias=bias, lib=lib, verify=True)
                packed.row_chunk = int(row_chunk)
                if dev_obj.type != "cpu" and packed.bias is not None:
                    packed.to(dev_obj)
                if exact_check and not torch.equal(packed.rehydrate().view(torch.uint16).reshape(-1),
                                                   flat.view(-1)):
                    raise RuntimeError(f"packed layer {name} is not bit-exact")
                setattr(parent, attr, packed)
                del dense
                packed_names.add(name + ".weight")
                stats[0] += 1
                stats[1] += packed.raw_bytes
                stats[2] += packed.compressed_bytes

        if pending_biases:
            for bname in list(pending_biases):
                eb = by_name.get(bname)
                if eb is None:
                    continue
                parent, attr = pending_biases.pop(bname)
                lb = body_off + eb["offset"]
                bias_t = _readonly_view(mv[lb:lb + eb["stored_len"]], _NP_DTYPES[eb["dtype"]])
                if verify and tensor_digest(bias_t) != eb["sha256"]:
                    raise ValueError(f"SHA-256 mismatch on {eb['name']} in {shard}")
                mod = getattr(parent, attr)
                if "bias" not in mod._buffers and hasattr(mod, "bias"):
                    delattr(mod, "bias")
                mod.register_buffer("bias", bias_t.detach().float().clone().to(dev_obj))
                packed_names.add(bname)

        targets = {}
        if dev_obj.type == "cpu":
            for name, buf in list(model.named_parameters()) + list(model.named_buffers()):
                if name not in packed_names and isinstance(buf, torch.Tensor) \
                        and buf.dtype == torch.bfloat16 and buf.is_contiguous():
                    targets[name] = buf.detach()
        rest = dict(iter_xnt_tensors(shard, device=device, verify=verify, into=targets,
                                     skip_names=packed_names))
        if rest:
            for t in rest.values():
                stats[3] += int(t.numel() * t.element_size())
            model.load_state_dict(rest, strict=False, assign=(dev_obj.type != "cpu"))
        del rest
    finally:
        _close_mmap(mv, mm, fp)
    return tuple(stats)


def attach_xnt_shard(
    model: torch.nn.Module,
    shard: Union[str, Path],
    *,
    device: str = "cpu",
    verify: bool = False,
    min_features: int = 512,
    skip: Sequence[str] = ("lm_head",),
    lib=None,
    exact_check: bool = False,
) -> Tuple[int, int, int]:
    """Load a ``.xnt`` shard straight into ``XenoInfLinear`` layers (still packed).

    Every ``nn.Linear`` of ``model`` whose ``name`` matches a ``method == "bf16"``
    entry of the shard is replaced by a :class:`xeno_py.xeno_inf.XenoInfLinear`
    holding the weights **XENO-packed in RAM** (never the dense matrix), and the
    shard's other tensors (embeddings, norms, raw entries) go through the normal
    in-place path. Peak memory is one tensor + one scratch row.

    Returns ``(n_layers, raw_bytes, packed_bytes)``; the packed/raw ratio is the
    live-RAM ratio of the model's linear weights. CPU only (the C kernel reads
    host memory).

    ``exact_check=True`` additionally rehydrates every packed layer and compares
    it with the directly-decoded tensor (bit-exactness proof for the weights).
    """
    if device != "cpu":
        raise ValueError("attach_xnt_shard keeps weights in compressed host RAM; "
                         "use attach_xnt_model(device=...) or load_xnt_into_model(device=...) for GPU loading")
    n, raw, packed, _ = _attach_one_shard(
        model, shard, device="cpu", verify=verify, min_features=min_features,
        skip=skip, lib=lib, exact_check=exact_check,
    )
    return (n, raw, packed)


def attach_xnt_model(
    model: torch.nn.Module,
    shard_dir: Union[str, Path],
    *,
    device: str = "cpu",
    min_features: int = 512,
    skip: Sequence[str] = ("lm_head",),
    hot_modules: Sequence[str] = (),
    lib=None,
    verify: bool = True,
    exact_check: bool = False,
    row_chunk: int = 1024,
) -> Dict[str, int]:
    """Stream an entire directory of `.xnt` shards into `model` layer by layer.

    Eligible `nn.Linear` layers are swapped for `XenoInfLinear` (weights stay
    XENO-compressed in host RAM and stream in bounded `row_chunk` slices when
    running on CUDA), while `skip` / `hot_modules` (e.g. `lm_head` or hot MoE
    experts) and non-linear weights (embeddings, norms) load onto `device`.
    """
    p = Path(shard_dir)
    shard_paths = sorted(p.glob("*.xnt")) if p.is_dir() else [p]
    if not shard_paths:
        raise FileNotFoundError(f"No .xnt shards found in {shard_dir}")
    pkg = _pkg()
    lib = lib or pkg.xeno_inf.load_spear_lib()
    pending_biases: Dict[str, object] = {}
    totals = {"shards": len(shard_paths), "packed_layers": 0,
              "raw_linear_bytes": 0, "packed_linear_bytes": 0, "streamed_bytes": 0}
    for sp in shard_paths:
        n, raw, packed, streamed = _attach_one_shard(
            model, sp, device=device, verify=verify, min_features=min_features,
            skip=skip, hot_modules=hot_modules, lib=lib,
            exact_check=exact_check, row_chunk=row_chunk,
            pending_biases=pending_biases,
        )
        totals["packed_layers"] += n
        totals["raw_linear_bytes"] += raw
        totals["packed_linear_bytes"] += packed
        totals["streamed_bytes"] += streamed
    return totals


class XntShardWriter:
    """Incremental ``XNT1`` writer that never holds a whole shard in RAM.

    ``pack_shard`` used to accumulate every compressed blob in a list and join
    them at the end, which doubles the resident size of the shard being packed.
    Entries are now streamed to a side file and only the header is prepended at
    the end, so peak memory stays at a single tensor.
    """

    def __init__(self, out: Union[str, Path], *, shard: str = ""):
        self.out = Path(out)
        self.shard = shard
        self.entries: List[dict] = []
        self._body = 0
        self._tmp = self.out.with_name(self.out.name + ".body")
        self._fp = open(self._tmp, "wb")

    # -- rollback support (a bf16 entry may turn out bigger than raw) -------
    def mark(self):
        return (len(self.entries), self._body, self._fp.tell())

    def rollback(self, mark) -> None:
        n_entries, body, pos = mark
        del self.entries[n_entries:]
        self._body = body
        self._fp.seek(pos)
        self._fp.truncate()

    # -- entries -----------------------------------------------------------
    def add_bf16(self, name: str, t: torch.Tensor, *, mode3: bool = False) -> dict:
        xp = _xp()
        arr = t.view(torch.uint16).reshape(-1).numpy()
        if mode3 and hasattr(xp, "v7") and hasattr(xp.v7, "compress_bf16_v7e4"):
            payload, off = xp.v7.compress_bf16_v7e4(arr)
        else:
            payload, off = xp.compress_bf16(arr)
        return self._append(name, t, [memoryview(payload), off],
                            method="bf16", n=int(t.numel()),
                            payload_len=len(payload), off_len=len(off))

    def add_raw(self, name: str, t: torch.Tensor) -> dict:
        raw = memoryview(t.view(torch.uint8).reshape(-1).numpy())
        return self._append(name, t, [raw], method="raw", data_len=len(raw))

    def _append(self, name, t, buffers, *, method, **extra) -> dict:
        e = {
            "name": name,
            "dtype": str(t.dtype).replace("torch.", ""),
            "shape": [int(d) for d in t.shape],
            "raw_len": int(t.numel() * t.element_size()),
            "sha256": tensor_digest(t),
            "method": method,
        }
        e.update(extra)
        e["offset"] = self._body
        e["stored_len"] = sum(len(b) for b in buffers)
        self._body += e["stored_len"]
        for b in buffers:
            self._fp.write(b)
        self.entries.append(e)
        return e

    # -- finalisation ------------------------------------------------------
    def close(self) -> Path:
        self._fp.close()
        header = json.dumps({"shard": self.shard, "entries": self.entries}).encode()
        with open(self.out, "wb") as f, open(self._tmp, "rb") as body:
            f.write(MAGIC + struct.pack("<I", len(header)) + header)
            while True:
                chunk = body.read(1 << 22)
                if not chunk:
                    break
                f.write(chunk)
        self._tmp.unlink(missing_ok=True)
        return self.out


def pack_shard(n: int, *, mode3: bool = False) -> Path:
    from safetensors import safe_open
    raw = WORK / shard_name(n)
    if not raw.exists():
        from huggingface_hub import hf_hub_download
        hf_hub_download(SRC_REPO, raw.name, local_dir=WORK)
    out = WORK / (raw.name + ".xnt")

    writer = XntShardWriter(out, shard=raw.name)
    try:
        with safe_open(str(raw), "pt") as f:
            for name in f.keys():
                t = f.get_tensor(name).contiguous()
                if t.dtype == torch.bfloat16:
                    mark = writer.mark()
                    e = writer.add_bf16(name, t, mode3=mode3)
                    if e["stored_len"] < e["raw_len"]:
                        continue
                    writer.rollback(mark)  # tiny tensor: padding can expand
                writer.add_raw(name, t)
    finally:
        writer.close()

    raw_bytes = raw.stat().st_size
    print(f"  packed {out.name}: {out.stat().st_size / 1e9:.2f} GB "
          f"({100 * out.stat().st_size / raw_bytes:.2f}%)", flush=True)
    return out


def unpack_shard(n: int, *, out_dir: Union[str, Path, None] = None, prefix: str = "") -> Path:
    from safetensors.torch import save_file
    src = WORK / (shard_name(n) + ".xnt")
    tensors = {}
    for name, t in iter_xnt_tensors(src, device="cpu", verify=True):
        tensors[name] = t
    target_dir = Path(out_dir) if out_dir is not None else WORK
    target_dir.mkdir(parents=True, exist_ok=True)
    out = target_dir / (prefix + shard_name(n))
    save_file(tensors, str(out))
    print(f"  unpacked {len(tensors)} tensors, 0 mismatches (sha256 verified) -> {out.name}", flush=True)
    return out


def bench_file(path: Path, sample: int = 0) -> None:
    """Compression ratio and speed per tensor, versus zstd-19 and zlib-9."""
    import time
    import zlib
    import numpy as np
    import zstandard
    from safetensors import safe_open
    xp = _xp()
    zc = zstandard.ZstdCompressor(level=19)
    rows = []
    with safe_open(str(path), "pt") as f:
        keys = [k for k in f.keys()]
        if sample:
            keys = sorted(keys, key=lambda k: -f.get_slice(k).get_shape().numel())[:sample]
        for name in keys:
            t = f.get_tensor(name).contiguous()
            if t.dtype != torch.bfloat16 or t.numel() < 4096:
                continue
            w = t.view(torch.uint16).flatten().numpy()
            buf = w.tobytes()
            t0 = time.perf_counter()
            payload, off = xp.compress_bf16(w)
            tc = time.perf_counter() - t0
            t0 = time.perf_counter()
            back = xp.decompress_bf16(payload, off, w.size)
            td = time.perf_counter() - t0
            if not np.array_equal(back, w):
                print(f"  ROUNDTRIP MISMATCH {name}")
                continue
            rows.append((t.numel() * 2, len(payload) + len(off), len(zc.compress(buf)),
                         len(zlib.compress(buf, 9)), tc, td, name))
    raw = sum(r[0] for r in rows)
    xsz = sum(r[1] for r in rows)
    zsz = sum(r[2] for r in rows)
    dsz = sum(r[3] for r in rows)
    tc = sum(r[4] for r in rows)
    td = sum(r[5] for r in rows)
    print(f"tensors: {len(rows)}  raw: {raw / 1e9:.3f} GB")
    print(f"xeno  : {xsz / 1e9:.3f} GB ({100 * xsz / raw:.2f}%)  zstd-19: {100 * zsz / raw:.2f}%  zlib-9: {100 * dsz / raw:.2f}%")
    print(f"speed : compress {raw / 1e6 / tc:.1f} MB/s   decompress {raw / 1e6 / td:.1f} MB/s   (this machine, shared CPU)")
    for r in sorted(rows, key=lambda r: -r[0])[:5]:
        print(f"  {r[6][:60]:60s} {r[0] / 1e6:7.1f} MB -> {100 * r[1] / r[0]:.2f}%")


def publish(path: Path, repo: str, token: str) -> None:
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    api.create_repo(repo, repo_type="model", exist_ok=True)
    api.upload_file(path_or_fileobj=str(path), path_in_repo=path.name, repo_id=repo, token=token)
    print(f"  uploaded {path.name}", flush=True)


def parse_shards(spec: str):
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return [i for i in out if 1 <= i <= TOTAL_SHARDS]


def main():
    global WORK, SRC_REPO
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pack", "unpack", "export", "bench"])
    ap.add_argument("--shards", default="", help="shard range (pack/unpack)")
    ap.add_argument("--work", help="directory holding the safetensors shards and .xnt outputs")
    ap.add_argument("--out-dir", help="optional output directory for unpack/export")
    ap.add_argument("--index", help="model.safetensors.index.json (shard names and count)")
    ap.add_argument("--repo", help="HF repo id to download missing shards from")
    ap.add_argument("--file", help="safetensors file to bench")
    ap.add_argument("--sample", type=int, default=0, help="bench only the N largest tensors")
    ap.add_argument("--repo-id", default="ichibanm/Qwen4-35B-A3B-XENO")
    ap.add_argument("--publish", action="store_true")
    ap.add_argument("--mode3", action="store_true",
                    help="fast direct mode-3 (v7e4 4-stream range coder) pack with mode-2 raw fallback")
    ap.add_argument("--verify", action="store_true",
                    help="re-read each packed shard and check every tensor sha256 before publishing")
    ap.add_argument("--cleanup", action="store_true",
                    help="delete the raw shard and its .xnt after a successful publish (one shard on disk at a time)")
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN")
    if args.publish and not token:
        sys.exit("HF_TOKEN is not set")
    if args.work:
        WORK = Path(args.work)
    if args.repo:
        SRC_REPO = args.repo
    if args.index:
        use_index(args.index)
    WORK.mkdir(exist_ok=True)
    if args.cmd == "bench":
        if not args.file:
            sys.exit("--file is required for bench")
        bench_file(Path(args.file), args.sample)
        return
    if not args.shards:
        sys.exit("--shards is required for pack/unpack")
    for n in parse_shards(args.shards):
        print(f"[{n}/{TOTAL_SHARDS}] {shard_name(n)}", flush=True)
        if args.cmd == "pack":
            p = pack_shard(n, mode3=args.mode3)
            if args.verify:
                cnt = sum(1 for _ in iter_xnt_tensors(p, verify=True))
                print(f"  verified {cnt} tensors, sha256 OK", flush=True)
            if args.publish:
                publish(p, args.repo_id, token)
                if args.cleanup:
                    for f in (WORK / shard_name(n), p):
                        f.unlink(missing_ok=True)
                    print(f"  cleaned {shard_name(n)} + {p.name}", flush=True)
                (WORK / shard_name(n)).unlink(missing_ok=True)
                p.unlink(missing_ok=True)
        else:  # unpack / export: rebuild plain safetensors
            unpack_shard(n, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
