"""``XenoInfLinear``: a ``nn.Linear`` replacement that *stays compressed in RAM*.

Bit-exact ``Mode 0x07`` (`core/bf16/xeno_bf16_v3.c`): the BF16 weight matrix is
packed row by row and the dense copy is dropped, so the layer holds ~63-72 % of
its original bytes. ``forward`` calls ``xeno_v3_linear_fwd``, which decodes each
row in registers and fuses it into the dot product, so the raw BF16 matrix is
never materialised (``batch == 1`` = the decode path). On a CUDA tensor,
``forward`` takes the chunked path instead: rows are decoded in bounded chunks
on the host (C AVX2) and the matmul runs on the device. The decode can also run
on the device (``_forward_chunked(..., device_decode=True)``,
``xeno_inf_gpu``, bit-exact torch port), but on a T4 it is much slower than the
C decode at these sizes, so it is opt-in. The full dense matrix never exists on
either side.

    from xeno_py.xeno_inf import XenoInfLinear, replace_linear_with_xeno
    replace_linear_with_xeno(model, min_features=512)   # every nn.Linear
    # or from a .xnt shard, without ever holding the dense weight:
    from qwen4_xnt import attach_xnt_shard
    attach_xnt_shard(model, "model-00001-of-00033.safetensors.xnt")

Bit-exactness: packing verifies ``memcmp`` on the round-trip by default
(``verify=True``) and ``forward`` is checked against ``F.linear`` in
``tests/test_xeno_inf.py``.
"""
import ctypes
import os
import subprocess
import sys
import tempfile

import torch

from ._dll import load_cdll

__all__ = ["XenoInfLinear", "load_spear_lib", "replace_linear_with_xeno",
           "packed_row_stride"]

_HERE = os.path.dirname(os.path.abspath(__file__))
# Shared pinned staging buffers for the GPU path, keyed by (rows, cols, pinned).
_STAGE = {}
_REPO = os.path.dirname(os.path.dirname(_HERE))
_LIBNAME = "xeno_spear_v3.dll" if sys.platform == "win32" else "libxeno_spear_v3.so"


def _candidates():
    for d in (os.path.join(_HERE, "_build"), _HERE,
              os.path.join(_REPO, "build", "lib"),
              os.path.join(_REPO, "bindings", "python", "xenocodec")):
        p = os.path.join(d, _LIBNAME)
        if os.path.exists(p):
            yield p


def _build():
    """Fallback: compile xeno_spear_v3 from ``core/bf16`` on first use."""
    cf = os.path.join(_REPO, "core", "bf16")
    if not os.path.isdir(cf):
        raise FileNotFoundError("xeno_spear_v3 not found and core/bf16 is not bundled")
    cc = os.environ.get("CC", "gcc")
    for d in (os.path.join(_HERE, "_build"), os.path.join(tempfile.gettempdir(), "xeno_py_v3")):
        try:
            os.makedirs(d, exist_ok=True)
            out = os.path.join(d, _LIBNAME)
            subprocess.check_call(
                [cc, "-O3", "-mavx2", "-mfma", "-fopenmp", "-shared", "-fPIC",
                 "-I", cf,
                 os.path.join(cf, "xeno_bf16_v3.c"),
                 os.path.join(cf, "xeno_tans11_storage.c"),
                 os.path.join(cf, "xeno_loopkv_v2.c"),
                 "-o", out, "-lm"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return out
        except (OSError, subprocess.CalledProcessError):
            continue
    raise RuntimeError("no writable build directory for xeno_spear_v3")


def load_spear_lib():
    """Return the ``xeno_spear_v3`` shared library with its ctypes signatures."""
    from .v7 import lib as _bf16_lib  # noqa: F401  (keeps xeno_py loadable if v3 is missing)
    path = next(iter(_candidates()), None) or _build()
    lib = load_cdll(path)
    vp, sz = ctypes.c_void_p, ctypes.c_size_t
    lib.xeno_v3_pack_bf16.argtypes = [vp, sz, sz, vp, vp, vp]
    lib.xeno_v3_pack_bf16.restype = sz
    lib.xeno_v3_unpack_bf16.argtypes = [vp, vp, sz, sz, vp]
    lib.xeno_v3_unpack_bf16.restype = None
    lib.xeno_v3_linear_fwd.argtypes = [vp, vp, vp, vp, sz, sz, sz]
    lib.xeno_v3_linear_fwd.restype = None
    return lib


def packed_row_stride(cols: int) -> int:
    """Worst-case packed bytes for one row (same bound as ``validate_issue13``)."""
    return (cols // 256) * 513 + (cols % 256) * 2 + 64


def _ptr(t) -> int:
    return t.data_ptr()


class XenoInfLinear(torch.nn.Module):
    """``nn.Linear`` drop-in whose weights stay XENO-packed in RAM (bit-exact).

    It is a real ``nn.Module`` (buffers ``w_cmp`` / ``row_offsets`` / ``row_sizes``
    plus an optional f32 ``bias`` parameter), so it can be swapped into a model
    in place and appears in ``state_dict`` like the layer it replaces.
    """

    # -- construction ------------------------------------------------------
    @classmethod
    def from_linear(cls, lin, lib=None, *, verify=True):
        import torch

        w = lin.weight.detach().to(torch.bfloat16).cpu().contiguous()
        return cls.from_bf16(w, bias=lin.bias, lib=lib, verify=verify)

    @classmethod
    def from_bf16(cls, w, *, bias=None, lib=None, verify=True):
        import torch

        # The C packer dereferences w as host memory: a CUDA weight would segfault.
        w = w.detach().to(torch.bfloat16).cpu().contiguous()
        if w.dim() != 2:
            raise ValueError("XenoInfLinear expects a 2-D [out_features, in_features] weight")
        self = cls.__new__(cls)
        torch.nn.Module.__init__(self)
        self.lib = lib or load_spear_lib()
        self.out_features, self.in_features = int(w.shape[0]), int(w.shape[1])
        self.raw_bytes = self.out_features * self.in_features * 2
        tmp = torch.empty(self.out_features * packed_row_stride(self.in_features), dtype=torch.uint8)
        row_off = torch.empty(self.out_features + 1, dtype=torch.int64)
        row_sz = torch.empty(self.out_features, dtype=torch.int64)
        n = int(self.lib.xeno_v3_pack_bf16(_ptr(w), self.out_features, self.in_features,
                                           _ptr(tmp), _ptr(row_off), _ptr(row_sz)))
        if verify:
            back = torch.empty_like(w)
            self.lib.xeno_v3_unpack_bf16(_ptr(tmp), _ptr(row_off),
                                         self.out_features, self.in_features, _ptr(back))
            if not torch.equal(w.view(torch.uint16), back.view(torch.uint16)):
                raise RuntimeError("XENO Mode 0x07 pack/unpack is not bit-exact for this matrix")
        # the only weight storage kept in RAM
        self.register_buffer("w_cmp", tmp[:n].clone().contiguous())
        self.register_buffer("row_offsets", row_off.contiguous())
        self.register_buffer("row_sizes", row_sz.contiguous())
        self.compressed_bytes = int(n)
        if bias is not None:
            self.register_buffer("bias", bias.detach().float().clone())
        else:
            self.register_buffer("bias", None)
        return self

    # -- module protocol ---------------------------------------------------
    _HOST_BUFFERS = ("w_cmp", "row_offsets", "row_sizes")
    # Opt-in: decode on the device too (bit-exact torch port). Correct but,
    # measured on a T4, much slower than the C AVX2 host decode at model sizes.
    device_decode = False
    # Rows decoded per staging chunk on the GPU path (tuned by the sweep).
    row_chunk = 1024

    def _apply(self, fn, *args, **kwargs):
        """Keep the packed weights in host RAM when the module moves to CUDA.

        ``w_cmp`` is the compressed stream the decoder reads chunk by chunk;
        keeping it off the device is the point of the layer. ``bias`` follows
        the module normally.
        """
        keep = {n: self._buffers.get(n) for n in self._HOST_BUFFERS}
        for n in keep:
            self._buffers[n] = None
        super()._apply(fn, *args, **kwargs)
        self._buffers.update(keep)
        return self

    def _decode_rows(self, r0, nrows, out_u16):
        """Decode rows [r0, r0+nrows) into a caller-owned uint16 buffer (host).

        ``row_offsets`` are absolute from the start of ``w_cmp``, so the source
        pointer stays at the base and only the offsets array is sliced.
        """
        self.lib.xeno_v3_unpack_bf16(
            self.w_cmp.data_ptr(),
            self.row_offsets[r0:].data_ptr(),
            nrows, self.in_features, out_u16.data_ptr())

    def _decode_rows_torch(self, r0, nrows, device):
        """Decode rows [r0, r0+nrows) on ``device`` with the torch v3 decoder.

        Same bit-exact result as ``_decode_rows`` for ``in_features % 256 == 0``;
        the block parse stays on the host, the per-element work runs on the
        device (CUDA when available).
        """
        from .xeno_inf_gpu import decode_rows

        wc = self.w_cmp if self.w_cmp.device.type == "cpu" else self.w_cmp.cpu()
        ro = self.row_offsets if self.row_offsets.device.type == "cpu" else self.row_offsets.cpu()
        return decode_rows(wc, ro, r0, nrows, self.in_features, device)

    def _stage(self, nrows, dev):
        """Shared pinned staging buffer (one per shape, not per layer).

        Pinned memory is a scarce resource: a per-module cache times 84 layers
        times a large row_chunk reserved gigabytes and crashed the T4 run.
        Layers run sequentially, so one buffer per shape is enough.
        """
        pinned = dev.type == "cuda" and nrows * self.in_features * 2 <= (64 << 20)
        key = (nrows, self.in_features, pinned)
        buf = _STAGE.get(key)
        if buf is None:
            try:
                buf = torch.empty((nrows, self.in_features), dtype=torch.bfloat16,
                                  pin_memory=pinned)
            except RuntimeError:  # pinned allocation unavailable
                buf = torch.empty((nrows, self.in_features), dtype=torch.bfloat16)
            _STAGE[key] = buf
        return buf

    def _forward_chunked(self, x, row_chunk=1024, device_decode=False):
        """GPU path: bounded decode + matmul on the tensor's device.

        By default rows are decoded by the C AVX2 codec on the host into a
        pinned staging buffer (measured faster than any torch decode) and the
        matmul runs on the device. ``device_decode=True`` moves the decode to
        the device too when ``in_features % 256 == 0`` (``xeno_inf_gpu``,
        bit-exact torch port); on a T4 it is correct but much slower than the
        C decode at these sizes, so it is opt-in. Rows are processed in chunks
        so the full dense matrix never exists (host or device).
        """
        orig = x.shape[:-1]
        x2 = x.detach().contiguous().view(-1, self.in_features)
        dev = x.device
        y = torch.zeros((x2.shape[0], self.out_features), dtype=torch.float32, device=dev)
        gpu_decode = device_decode and self.in_features % 256 == 0
        stage = None if gpu_decode else self._stage(row_chunk, dev)
        prev_ev = None  # copy of the previous chunk must finish before the stage is reused
        for r0 in range(0, self.out_features, row_chunk):
            nrows = min(row_chunk, self.out_features - r0)
            if gpu_decode:
                w = self._decode_rows_torch(r0, nrows, dev)
            else:
                if prev_ev is not None:
                    prev_ev.synchronize()
                self._decode_rows(r0, nrows, stage[:nrows].view(torch.uint16))
                w = stage[:nrows].to(dev, non_blocking=True)
                if dev.type == "cuda":
                    prev_ev = torch.cuda.Event()
                    prev_ev.record()
            # Same dtype on both sides: a bf16 model gets bf16 tensor cores,
            # an fp32 input keeps an fp32 matmul (weights are bf16 either way).
            y[:, r0:r0 + nrows] = x2 @ w.to(x2.dtype).T
        if self.bias is not None:
            y = y + self.bias.to(dev)
        return y.view(*orig, self.out_features).to(x.dtype)

    def forward(self, x):
        import torch
        import torch.nn.functional as F

        if x.is_cuda:
            return self._forward_chunked(x, row_chunk=self.row_chunk,
                                         device_decode=self.device_decode)
        orig = x.shape[:-1]
        x2 = x.detach().float().contiguous().view(-1, self.in_features)
        y = torch.empty((x2.shape[0], self.out_features), dtype=torch.float32)
        self.lib.xeno_v3_linear_fwd(_ptr(self.w_cmp), _ptr(self.row_offsets), _ptr(x2), _ptr(y),
                                    x2.shape[0], self.out_features, self.in_features)
        if self.bias is not None:
            y = y + self.bias
        return y.view(*orig, self.out_features).to(x.dtype)

    # -- introspection -----------------------------------------------------
    @property
    def ratio(self) -> float:
        return self.compressed_bytes / self.raw_bytes

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, out_features={self.out_features}, "
                f"xeno={100 * self.ratio:.2f}% ({self.compressed_bytes} B, bit-exact)")

    def rehydrate(self):
        """Decode back to a dense ``torch.bfloat16`` tensor (for tests / export)."""
        import torch

        w = torch.empty((self.out_features, self.in_features), dtype=torch.bfloat16)
        self.lib.xeno_v3_unpack_bf16(_ptr(self.w_cmp), _ptr(self.row_offsets),
                                     self.out_features, self.in_features,
                                     _ptr(w.view(torch.uint16)))
        return w


def replace_linear_with_xeno(model, *, min_features=512, lib=None, verify=True, skip=()):
    """Swap every ``nn.Linear`` with ``in_features >= min_features`` for a packed one.

    Returns ``(n_replaced, raw_bytes, packed_bytes)``. Modules whose name contains
    one of ``skip`` are left untouched (e.g. ``("lm_head",)`` on large vocabularies).
    """
    import torch.nn as nn

    lib = lib or load_spear_lib()
    stats = [0, 0, 0]

    def walk(module, prefix=""):
        for name, child in list(module.named_children()):
            full = f"{prefix}{name}"
            if isinstance(child, nn.Linear) and child.in_features >= min_features \
                    and not any(s in full for s in skip):
                packed = XenoInfLinear.from_linear(child, lib=lib, verify=verify)
                setattr(module, name, packed)
                stats[0] += 1
                stats[1] += packed.raw_bytes
                stats[2] += packed.compressed_bytes
                # keep the parameter name visible to load_state_dict-style tooling
                try:
                    module._modules[name] = packed
                except Exception:
                    pass
            else:
                walk(child, full + ".")

    walk(model)
    return tuple(stats)
