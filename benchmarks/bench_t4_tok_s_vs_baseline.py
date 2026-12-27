#!/usr/bin/env python3
"""Apples-to-apples Tesla T4 (sm_75) Full-Stack XENO GPU benchmark:
  1. Direct GQA decode attention latency (us/layer):
     PyTorch FP16 SDPA baseline vs XENO ZipKV CUDA v3:
       - Shared-Hkv vectorized GQA Split-K (loads K/V ONCE across G=Hq/Hkv)
       - Certified GPU Page-Box Holder pruning (PAGE=16)
     Includes uniform Gaussian KV + clustered long-context KV.
  2. Real-model autoregressive decode throughput (tok/s) & KV/peak VRAM:
     Qwen/Qwen2.5-0.5B-Instruct FP16 SDPA eager baseline vs:
       - XENO Full-Stack Eager (Shared-GQA + Holder-KV + Vocab-Horizon 152K)
       - XENO Full-Stack CUDA Graph (same stack captured into torch.cuda.CUDAGraph)
     Prompts up to 4096 tokens, 100% exact greedy match tracked.

Compiles benchmarks/xeno_zipkv_cuda_bridge.cu -> /tmp/libxeno_zipkv_cuda.so via nvcc.
MIT-only; zero cudaHostRegisterMapped; zero PyTorch C++ extension build overhead.
STATUS: Full-Stack v3 additions are unverified_no_gpu until run on Colab T4.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import subprocess
import types
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
BRIDGE_SRC = REPO / "benchmarks" / "xeno_zipkv_cuda_bridge.cu"
BRIDGE_SO = Path("/tmp/libxeno_zipkv_cuda.so")
OUT_JSON = Path("/tmp/t4_tok_s_vs_baseline.json")

PAGE_SIZE = 16
VH_TILE = 64
HOLDER_CUTOFF_DEFAULT = 20.0


def _cur_stream_ptr() -> int:
    return int(torch.cuda.current_stream().cuda_stream)


def build_and_load_bridge() -> ctypes.CDLL:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required to run bench_t4_tok_s_vs_baseline.py")
    cc_major, cc_minor = torch.cuda.get_device_capability(0)
    arch = f"sm_{cc_major}{cc_minor}"
    cmd = [
        "nvcc", "-O3", "-std=c++17", f"-arch={arch}", "--shared", "-Xcompiler", "-fPIC",
        "-I", str(REPO / "core" / "cuda"),
        str(BRIDGE_SRC), "-o", str(BRIDGE_SO),
    ]
    print(f"[build] {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(BRIDGE_SO))
    vp = ctypes.c_void_p
    u32 = ctypes.c_uint32
    f32 = ctypes.c_float

    lib.xeno_cuda_append_bf16_heads.argtypes = [
        vp, u32, u32, u32, u32, u32, vp, vp, vp, vp, vp, vp, u32,
    ]
    lib.xeno_cuda_append_bf16_heads.restype = ctypes.c_int

    lib.xeno_cuda_attend_gqa_splitk_f16.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
        u32, u32, u32, u32, u32, u32, u32, u32, f32,
        vp, vp, vp, vp,
    ]
    lib.xeno_cuda_attend_gqa_splitk_f16.restype = ctypes.c_int

    lib.xeno_cuda_append_bf16_heads_v2.argtypes = [
        vp, u32, u32, u32, vp, u32, u32, vp, vp, vp, vp, vp, vp, u32,
        vp, vp, u32, vp,
    ]
    lib.xeno_cuda_append_bf16_heads_v2.restype = ctypes.c_int

    lib.xeno_cuda_attend_gqa_shared_splitk_f16.argtypes = [
        vp,
        vp, vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp,
        vp, vp,
        u32, u32, u32, u32, vp, u32, u32, u32, u32, u32,
        f32, f32,
        vp, vp,
        vp, vp, vp, vp,
        vp,
    ]
    lib.xeno_cuda_attend_gqa_shared_splitk_f16.restype = ctypes.c_int

    lib.xeno_cuda_attend_gqa_splitk_vec_f16.argtypes = [
        vp,
        vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp,
        vp, vp,
        u32, u32, u32, u32, vp, u32, u32, u32, u32, f32,
        vp, vp, vp, vp, vp,
    ]
    lib.xeno_cuda_attend_gqa_splitk_vec_f16.restype = ctypes.c_int

    lib.xeno_cuda_vocab_horizon_argmax_f16.argtypes = [
        vp, vp, vp, vp, vp,
        u32, u32, u32, u32,
        vp, vp, vp, vp, vp, vp, vp, vp, vp,
        vp,
    ]
    lib.xeno_cuda_vocab_horizon_argmax_f16.restype = ctypes.c_int
    return lib


def calibrate_bf16_gpu(x_bf16: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Calibrate top-15 BF16 exponent codebook on GPU (returns e2c[256], c2e[16] uint8)."""
    raw = x_bf16.contiguous().view(torch.int16).reshape(-1).to(torch.int32)
    exps = ((raw >> 7) & 0xFF).to(torch.int64)
    hist = torch.bincount(exps, minlength=256)
    top15 = torch.topk(hist, k=15).indices.to(torch.uint8)
    e2c = torch.full((256,), 15, dtype=torch.uint8, device=x_bf16.device)
    c2e = torch.zeros((16,), dtype=torch.uint8, device=x_bf16.device)
    codes = torch.arange(15, dtype=torch.uint8, device=x_bf16.device)
    e2c.scatter_(0, top15.to(torch.int64), codes)
    c2e[:15] = top15
    return e2c.contiguous(), c2e.contiguous()


class ZipKvGpuLayerSlab:
    """Lossless SplitZip-12b GPU KV slab + optional FP32 Holder page boxes (PAGE=16) for one layer."""

    def __init__(
        self,
        lib: ctypes.CDLL,
        B: int,
        Hq: int,
        Hkv: int,
        max_seq: int,
        head_dim: int,
        device: torch.device,
        num_splits: int = 32,
        esc_frac: int = 16,
        with_boxes: bool = True,
    ) -> None:
        self.lib = lib
        self.B = B
        self.Hq = Hq
        self.Hkv = Hkv
        self.BHkv = B * Hkv
        self.max_seq = max_seq
        self.with_boxes = with_boxes
        self.max_pages = ((max_seq + PAGE_SIZE - 1) // PAGE_SIZE) if with_boxes else 0
        self.D = head_dim
        self.device = device
        self.num_splits = num_splits
        self.esc_cap = max(256, (max_seq * head_dim) // esc_frac)
        self.cur_seq = 0

        self.k_codes = torch.empty((self.BHkv, max_seq, head_dim // 2), dtype=torch.uint8, device=device)
        self.k_sm = torch.empty((self.BHkv, max_seq, head_dim), dtype=torch.uint8, device=device)
        self.k_ep = torch.empty((self.BHkv, self.esc_cap), dtype=torch.int32, device=device)
        self.k_ee = torch.empty((self.BHkv, self.esc_cap), dtype=torch.uint8, device=device)
        self.k_ec = torch.zeros((self.BHkv,), dtype=torch.int32, device=device)

        if with_boxes:
            self.k_lo: Optional[torch.Tensor] = torch.full((self.BHkv, self.max_pages, head_dim), 1e30, dtype=torch.float32, device=device)
            self.k_hi: Optional[torch.Tensor] = torch.full((self.BHkv, self.max_pages, head_dim), -1e30, dtype=torch.float32, device=device)
        else:
            self.k_lo = None
            self.k_hi = None

        self.v_codes = torch.empty((self.BHkv, max_seq, head_dim // 2), dtype=torch.uint8, device=device)
        self.v_sm = torch.empty((self.BHkv, max_seq, head_dim), dtype=torch.uint8, device=device)
        self.v_ep = torch.empty((self.BHkv, self.esc_cap), dtype=torch.int32, device=device)
        self.v_ee = torch.empty((self.BHkv, self.esc_cap), dtype=torch.uint8, device=device)
        self.v_ec = torch.zeros((self.BHkv,), dtype=torch.int32, device=device)

        self.k_e2c = torch.empty((256,), dtype=torch.uint8, device=device)
        self.k_c2e = torch.empty((16,), dtype=torch.uint8, device=device)
        self.v_e2c = torch.empty((256,), dtype=torch.uint8, device=device)
        self.v_c2e = torch.empty((16,), dtype=torch.uint8, device=device)

        self.pm = torch.empty((B * Hq, num_splits), dtype=torch.float32, device=device)
        self.pl = torch.empty((B * Hq, num_splits), dtype=torch.float32, device=device)
        self.po = torch.empty((B * Hq, num_splits, head_dim), dtype=torch.float32, device=device)
        self.out_buf = torch.empty((B, Hq, 1, head_dim), dtype=torch.float16, device=device)

    def reset_and_prefill(self, k_f16: torch.Tensor, v_f16: torch.Tensor) -> None:
        """k_f16, v_f16: [B, Hkv, T, D]. Calibrates & packs SplitZip-12b slabs (+ page boxes if enabled)."""
        k_bf16 = k_f16.to(torch.bfloat16).contiguous()
        v_bf16 = v_f16.to(torch.bfloat16).contiguous()
        self.k_e2c, self.k_c2e = calibrate_bf16_gpu(k_bf16)
        self.v_e2c, self.v_c2e = calibrate_bf16_gpu(v_bf16)
        self.k_ec.zero_()
        self.v_ec.zero_()
        if self.k_lo is not None and self.k_hi is not None:
            self.k_lo.fill_(1e30)
            self.k_hi.fill_(-1e30)
        self.cur_seq = 0
        self.append_v2(k_bf16, v_bf16)

    def append_v2(
        self,
        k_bf16: torch.Tensor,
        v_bf16: torch.Tensor,
        cur_seq_dev: Optional[torch.Tensor] = None,
        stream_ptr: Optional[int] = None,
    ) -> None:
        n_new = int(k_bf16.shape[2])
        k_c = k_bf16.contiguous()
        v_c = v_bf16.contiguous()
        sp = _cur_stream_ptr() if stream_ptr is None else stream_ptr
        cs_ptr = int(cur_seq_dev.data_ptr()) if cur_seq_dev is not None else 0
        lo_ptr = int(self.k_lo.data_ptr()) if self.k_lo is not None else 0
        hi_ptr = int(self.k_hi.data_ptr()) if self.k_hi is not None else 0
        rc1 = self.lib.xeno_cuda_append_bf16_heads_v2(
            k_c.data_ptr(), self.BHkv, n_new, self.cur_seq, cs_ptr, self.max_seq, self.D,
            self.k_e2c.data_ptr(), self.k_codes.data_ptr(), self.k_sm.data_ptr(),
            self.k_ep.data_ptr(), self.k_ee.data_ptr(), self.k_ec.data_ptr(), self.esc_cap,
            lo_ptr, hi_ptr, self.max_pages, sp,
        )
        rc2 = self.lib.xeno_cuda_append_bf16_heads_v2(
            v_c.data_ptr(), self.BHkv, n_new, self.cur_seq, cs_ptr, self.max_seq, self.D,
            self.v_e2c.data_ptr(), self.v_codes.data_ptr(), self.v_sm.data_ptr(),
            self.v_ep.data_ptr(), self.v_ee.data_ptr(), self.v_ec.data_ptr(), self.esc_cap,
            0, 0, 0, sp,
        )
        if rc1 != 0 or rc2 != 0:
            raise RuntimeError(f"xeno_cuda_append_bf16_heads_v2 failed: rc1={rc1}, rc2={rc2}")
        if cur_seq_dev is None:
            self.cur_seq += n_new

    def attend_shared(
        self,
        q_f16: torch.Tensor,
        scale: float,
        cur_seq_dev: Optional[torch.Tensor] = None,
        holder_cutoff: float = HOLDER_CUTOFF_DEFAULT,
        pruned_cnt: Optional[torch.Tensor] = None,
        total_cnt: Optional[torch.Tensor] = None,
        stream_ptr: Optional[int] = None,
    ) -> torch.Tensor:
        qc = q_f16.contiguous()
        sp = _cur_stream_ptr() if stream_ptr is None else stream_ptr
        cs_ptr = int(cur_seq_dev.data_ptr()) if cur_seq_dev is not None else 0
        lo_ptr = int(self.k_lo.data_ptr()) if self.k_lo is not None else 0
        hi_ptr = int(self.k_hi.data_ptr()) if self.k_hi is not None else 0
        pr_ptr = int(pruned_cnt.data_ptr()) if pruned_cnt is not None else 0
        tot_ptr = int(total_cnt.data_ptr()) if total_cnt is not None else 0
        rc = self.lib.xeno_cuda_attend_gqa_shared_splitk_f16(
            qc.data_ptr(),
            self.k_codes.data_ptr(), self.k_sm.data_ptr(),
            self.k_ep.data_ptr(), self.k_ee.data_ptr(), self.k_ec.data_ptr(),
            lo_ptr, hi_ptr,
            self.v_codes.data_ptr(), self.v_sm.data_ptr(),
            self.v_ep.data_ptr(), self.v_ee.data_ptr(), self.v_ec.data_ptr(),
            self.k_c2e.data_ptr(), self.v_c2e.data_ptr(),
            self.B, self.Hq, self.Hkv, self.cur_seq, cs_ptr,
            self.max_seq, self.max_pages, self.D,
            self.esc_cap, self.num_splits, float(scale), float(holder_cutoff),
            pr_ptr, tot_ptr,
            self.pm.data_ptr(), self.pl.data_ptr(), self.po.data_ptr(), self.out_buf.data_ptr(),
            sp,
        )
        if rc != 0:
            raise RuntimeError(f"xeno_cuda_attend_gqa_shared_splitk_f16 failed: rc={rc}")
        return self.out_buf

    def attend_vec_per_hq(
        self,
        q_f16: torch.Tensor,
        scale: float,
        cur_seq_dev: Optional[torch.Tensor] = None,
        stream_ptr: Optional[int] = None,
    ) -> torch.Tensor:
        qc = q_f16.contiguous()
        sp = _cur_stream_ptr() if stream_ptr is None else stream_ptr
        cs_ptr = int(cur_seq_dev.data_ptr()) if cur_seq_dev is not None else 0
        rc = self.lib.xeno_cuda_attend_gqa_splitk_vec_f16(
            qc.data_ptr(),
            self.k_codes.data_ptr(), self.k_sm.data_ptr(),
            self.k_ep.data_ptr(), self.k_ee.data_ptr(), self.k_ec.data_ptr(),
            self.v_codes.data_ptr(), self.v_sm.data_ptr(),
            self.v_ep.data_ptr(), self.v_ee.data_ptr(), self.v_ec.data_ptr(),
            self.k_c2e.data_ptr(), self.v_c2e.data_ptr(),
            self.B, self.Hq, self.Hkv, self.cur_seq, cs_ptr,
            self.max_seq, self.D, self.esc_cap, self.num_splits, float(scale),
            self.pm.data_ptr(), self.pl.data_ptr(), self.po.data_ptr(), self.out_buf.data_ptr(),
            sp,
        )
        if rc != 0:
            raise RuntimeError(f"xeno_cuda_attend_gqa_splitk_vec_f16 failed: rc={rc}")
        return self.out_buf

    def attend_auto(
        self,
        q_f16: torch.Tensor,
        scale: float,
        cur_seq_dev: Optional[torch.Tensor] = None,
        stream_ptr: Optional[int] = None,
    ) -> torch.Tensor:
        if (self.Hq // self.Hkv) > 4 or self.D == 64:
            return self.attend_vec_per_hq(q_f16, scale, cur_seq_dev=cur_seq_dev, stream_ptr=stream_ptr)
        return self.attend_shared(q_f16, scale, cur_seq_dev=cur_seq_dev, holder_cutoff=0.0, stream_ptr=stream_ptr)

    def used_kv_bytes(self, seq_len: Optional[int] = None) -> int:
        n_tok = self.cur_seq if seq_len is None else seq_len
        k_esc = int(self.k_ec.to(torch.int64).sum().item())
        v_esc = int(self.v_ec.to(torch.int64).sum().item())
        dense_per_seq = self.BHkv * n_tok * (self.D + self.D // 2) * 2
        return dense_per_seq + (k_esc + v_esc) * 5

    def box_bytes(self, seq_len: Optional[int] = None) -> int:
        if not self.with_boxes:
            return 0
        n_tok = self.cur_seq if seq_len is None else seq_len
        n_pages = (n_tok + PAGE_SIZE - 1) // PAGE_SIZE
        return self.BHkv * n_pages * self.D * 4 * 2


class VocabHorizonGpu:
    """Exact 2-stage L2-ball super-page (TILE=64) pruning for FP16 LM heads."""

    def __init__(self, lib: ctypes.CDLL, weight_f16: torch.Tensor, max_batch: int = 8) -> None:
        self.lib = lib
        self.device = weight_f16.device
        self.V = int(weight_f16.shape[0])
        self.D = int(weight_f16.shape[1])
        if (self.D & 7) != 0:
            raise ValueError(f"VocabHorizonGpu requires D multiple of 8, got {self.D}")
        self.n_pages = (self.V + VH_TILE - 1) // VH_TILE
        self.V_pad = self.n_pages * VH_TILE
        self.max_batch = max_batch

        # Build 4-iter GPU spherical k-means clustering for tight L2-ball radii.
        with torch.no_grad():
            w_f32 = weight_f16.detach().float()
            norms = w_f32.norm(dim=1, keepdim=True).clamp_min(1e-8)
            w_norm = w_f32 / norms
            K = min(512, max(16, self.V // 256))
            gen = torch.Generator(device=self.device).manual_seed(42)
            init_idx = torch.randperm(self.V, generator=gen, device=self.device)[:K]
            centroids = w_norm[init_idx].clone()

            assign = torch.empty((self.V,), dtype=torch.int64, device=self.device)
            max_sim = torch.empty((self.V,), dtype=torch.float32, device=self.device)
            chunk = 16384
            for _ in range(4):
                for s in range(0, self.V, chunk):
                    e = min(self.V, s + chunk)
                    sims = w_norm[s:e] @ centroids.T
                    ms, idx = sims.max(dim=1)
                    max_sim[s:e] = ms
                    assign[s:e] = idx
                new_c = torch.zeros_like(centroids)
                counts = torch.zeros((K,), dtype=torch.float32, device=self.device)
                new_c.index_add_(0, assign, w_norm)
                counts.index_add_(0, assign, torch.ones((self.V,), dtype=torch.float32, device=self.device))
                non_empty = counts > 0
                centroids[non_empty] = new_c[non_empty] / new_c[non_empty].norm(dim=1, keepdim=True).clamp_min(1e-8)

            # Sort rows by (cluster_id, -dot_with_centroid) into non-overlapping buckets.
            sort_key = assign.to(torch.float64) * 4.0 + (1.0 - max_sim.to(torch.float64))
            order = torch.argsort(sort_key)

            perm_i32 = torch.zeros((self.V_pad,), dtype=torch.int32, device=self.device)
            perm_i32[: self.V] = order.to(torch.int32)
            self.perm = perm_i32.contiguous()

            w_perm_f16 = torch.empty((self.V_pad, self.D), dtype=torch.float16, device=self.device)
            w_perm_f16[: self.V] = weight_f16.detach()[order]
            if self.V_pad > self.V:
                w_perm_f16[self.V :] = weight_f16.detach()[0]
            self.w_perm_f16 = w_perm_f16.contiguous()

            w_perm_f32 = w_f32[order]
            full_pages = self.V // VH_TILE
            centers = torch.empty((self.n_pages, self.D), dtype=torch.float32, device=self.device)
            radii = torch.empty((self.n_pages,), dtype=torch.float32, device=self.device)
            if full_pages > 0:
                wp_view = w_perm_f32[: full_pages * VH_TILE].view(full_pages, VH_TILE, self.D)
                c_full = wp_view.mean(dim=1)
                centers[:full_pages] = c_full
                radii[:full_pages] = (wp_view - c_full.unsqueeze(1)).norm(dim=2).max(dim=1).values
            if self.n_pages > full_pages:
                tail = w_perm_f32[full_pages * VH_TILE :]
                c_tail = tail.mean(dim=0)
                centers[full_pages] = c_tail
                radii[full_pages] = (tail - c_tail.unsqueeze(0)).norm(dim=1).max()
            self.centers = centers.contiguous()
            self.radii = radii.contiguous()

            del w_f32, norms, w_norm, centroids, assign, max_sim, order, w_perm_f32
            torch.cuda.empty_cache()

        # Reusable CUDA-Graph-safe workspace buffers.
        self.q_f32 = torch.empty((max_batch, self.D), dtype=torch.float32, device=self.device)
        self.q_norm = torch.empty((max_batch,), dtype=torch.float32, device=self.device)
        self.ub = torch.empty((max_batch, self.n_pages), dtype=torch.float32, device=self.device)
        self.tau_ord = torch.empty((max_batch,), dtype=torch.int32, device=self.device)
        self.best_ub_pack = torch.empty((max_batch,), dtype=torch.int64, device=self.device)
        self.best_pack = torch.empty((max_batch,), dtype=torch.int64, device=self.device)
        self.active_pages = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.total_pages = torch.zeros((1,), dtype=torch.int32, device=self.device)

    def reset_stats(self) -> None:
        self.active_pages.zero_()
        self.total_pages.zero_()

    def pruned_pct(self) -> float:
        tot = int(self.total_pages.item())
        act = int(self.active_pages.item())
        if tot <= 0:
            return 0.0
        return round(100.0 * (1.0 - act / tot), 2)

    def perm_mb(self) -> float:
        return round((self.w_perm_f16.numel() * 2 + self.centers.numel() * 4 + self.radii.numel() * 4) / 1048576.0, 2)

    def argmax_into(self, h_f16: torch.Tensor, out_ids_i64: torch.Tensor, stream_ptr: Optional[int] = None) -> None:
        B = int(h_f16.shape[0])
        if B > self.max_batch:
            raise ValueError(f"Batch {B} exceeds VocabHorizonGpu max_batch={self.max_batch}")
        hc = h_f16.contiguous()
        sp = _cur_stream_ptr() if stream_ptr is None else stream_ptr
        rc = self.lib.xeno_cuda_vocab_horizon_argmax_f16(
            hc.data_ptr(),
            self.w_perm_f16.data_ptr(),
            self.perm.data_ptr(),
            self.centers.data_ptr(),
            self.radii.data_ptr(),
            B, self.V, self.n_pages, self.D,
            self.q_f32.data_ptr(),
            self.q_norm.data_ptr(),
            self.ub.data_ptr(),
            self.tau_ord.data_ptr(),
            self.best_ub_pack.data_ptr(),
            self.best_pack.data_ptr(),
            self.active_pages.data_ptr(),
            self.total_pages.data_ptr(),
            out_ids_i64.data_ptr(),
            sp,
        )
        if rc != 0:
            raise RuntimeError(f"xeno_cuda_vocab_horizon_argmax_f16 failed: rc={rc}")


def _probe_sdpa_enable_gqa(device: torch.device) -> bool:
    """Probe whether F.scaled_dot_product_attention accepts enable_gqa (no inspect.signature for Py3.13 builtins)."""
    try:
        q = torch.zeros((1, 2, 1, 8), dtype=torch.float16, device=device)
        k = torch.zeros((1, 1, 2, 8), dtype=torch.float16, device=device)
        v = torch.zeros((1, 1, 2, 8), dtype=torch.float16, device=device)
        _ = F.scaled_dot_product_attention(q, k, v, scale=0.25, enable_gqa=True)
        return True
    except TypeError:
        return False


def _sdpa_gqa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float, enable_gqa: bool) -> torch.Tensor:
    if k.shape[1] != q.shape[1]:
        if enable_gqa:
            return F.scaled_dot_product_attention(q, k, v, scale=scale, enable_gqa=True)
        g = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(g, dim=1)
        v = v.repeat_interleave(g, dim=1)
    return F.scaled_dot_product_attention(q, k, v, scale=scale)


def bench_attention_micro(lib: ctypes.CDLL) -> List[Dict]:
    device = torch.device("cuda")
    sdpa_has_gqa = _probe_sdpa_enable_gqa(device)
    configs = [
        ("Qwen2.5-0.5B", 1, 14, 2, 64, 512, 16, False),
        ("Qwen2.5-0.5B", 1, 14, 2, 64, 4096, 32, False),
        ("Qwen2.5-0.5B", 8, 14, 2, 64, 2048, 16, False),
        ("Llama-8B-GQA", 1, 32, 8, 128, 4096, 32, False),
        ("Llama-8B-GQA", 1, 32, 8, 128, 8192, 32, False),
        ("Llama-8B-GQA", 4, 32, 8, 128, 4096, 16, False),
        ("Llama-8B-GQA-clustered", 1, 32, 8, 128, 4096, 32, True),
    ]
    results = []
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    pruned_cnt = torch.zeros((1,), dtype=torch.int32, device=device)
    total_cnt = torch.zeros((1,), dtype=torch.int32, device=device)
    warm, iters = 15, 80

    for label, B, Hq, Hkv, D, T, splits, clustered in configs:
        torch.manual_seed(42)
        q = torch.randn((B, Hq, 1, D), dtype=torch.float16, device=device)
        k = torch.randn((B, Hkv, T, D), dtype=torch.float16, device=device)
        v = torch.randn((B, Hkv, T, D), dtype=torch.float16, device=device)
        if clustered:
            n_pages = T // PAGE_SIZE
            k_p = k.view(B, Hkv, n_pages, PAGE_SIZE, D)
            k_p *= 0.1
            hot_pages = torch.arange(0, n_pages, 10, device=device)
            k_p[:, :, hot_pages, :, :] = torch.randn(
                (B, Hkv, len(hot_pages), PAGE_SIZE, D), dtype=torch.float16, device=device
            ) * 1.5
            k = k_p.view(B, Hkv, T, D).contiguous()
        scale = 1.0 / math.sqrt(float(D))

        slab = ZipKvGpuLayerSlab(lib, B, Hq, Hkv, T, D, device, num_splits=splits, with_boxes=True)
        slab.reset_and_prefill(k, v)
        torch.cuda.synchronize()

        # Verify GPU page-box soundness (k_lo <= K_bf16 <= k_hi) and zero escape overflow.
        k_bf16_f = k.to(torch.bfloat16).float().view(B * Hkv, T // PAGE_SIZE, PAGE_SIZE, D)
        k_min_ref = k_bf16_f.min(dim=2).values
        k_max_ref = k_bf16_f.max(dim=2).values
        lo_viol = int((slab.k_lo[:, : T // PAGE_SIZE, :] > k_min_ref).sum().item())
        hi_viol = int((slab.k_hi[:, : T // PAGE_SIZE, :] < k_max_ref).sum().item())
        box_viol = lo_viol + hi_viol
        esc_overflow = bool(
            int(slab.k_ec.max().item()) >= slab.esc_cap
            or int(slab.v_ec.max().item()) >= slab.esc_cap
        )

        ref = _sdpa_gqa(q, k.to(torch.bfloat16).to(torch.float16), v.to(torch.bfloat16).to(torch.float16), scale, sdpa_has_gqa)
        got_phq = slab.attend_vec_per_hq(q, scale).clone()
        got_full = slab.attend_shared(q, scale, holder_cutoff=0.0).clone()
        pruned_cnt.zero_()
        total_cnt.zero_()
        got_hold = slab.attend_shared(q, scale, holder_cutoff=HOLDER_CUTOFF_DEFAULT, pruned_cnt=pruned_cnt, total_cnt=total_cnt).clone()
        torch.cuda.synchronize()
        err_phq = float((got_phq - ref).abs().max().item())
        err_full = float((got_full - ref).abs().max().item())
        err_hold = float((got_hold - ref).abs().max().item())
        tot_p = int(total_cnt.item())
        prn_p = int(pruned_cnt.item())
        pruned_pct = round(100.0 * prn_p / tot_p, 2) if tot_p > 0 else 0.0

        for _ in range(warm):
            _ = _sdpa_gqa(q, k, v, scale, sdpa_has_gqa)
        torch.cuda.synchronize()
        ev0.record()
        for _ in range(iters):
            _ = _sdpa_gqa(q, k, v, scale, sdpa_has_gqa)
        ev1.record()
        torch.cuda.synchronize()
        sdpa_us = ev0.elapsed_time(ev1) * 1e3 / iters

        for _ in range(warm):
            _ = slab.attend_vec_per_hq(q, scale)
        torch.cuda.synchronize()
        ev0.record()
        for _ in range(iters):
            _ = slab.attend_vec_per_hq(q, scale)
        ev1.record()
        torch.cuda.synchronize()
        phq_us = ev0.elapsed_time(ev1) * 1e3 / iters

        for _ in range(warm):
            _ = slab.attend_shared(q, scale, holder_cutoff=0.0)
        torch.cuda.synchronize()
        ev0.record()
        for _ in range(iters):
            _ = slab.attend_shared(q, scale, holder_cutoff=0.0)
        ev1.record()
        torch.cuda.synchronize()
        shared_us = ev0.elapsed_time(ev1) * 1e3 / iters

        for _ in range(warm):
            _ = slab.attend_shared(q, scale, holder_cutoff=HOLDER_CUTOFF_DEFAULT)
        torch.cuda.synchronize()
        ev0.record()
        for _ in range(iters):
            _ = slab.attend_shared(q, scale, holder_cutoff=HOLDER_CUTOFF_DEFAULT)
        ev1.record()
        torch.cuda.synchronize()
        holder_us = ev0.elapsed_time(ev1) * 1e3 / iters

        best_us = min(phq_us, shared_us, holder_us)
        raw_bytes = k.numel() * 2 + v.numel() * 2
        used_bytes = slab.used_kv_bytes()
        row = {
            "geom": label, "B": B, "Hq": Hq, "Hkv": Hkv, "D": D, "T": T, "splits": splits,
            "clustered": clustered,
            "sdpa_has_enable_gqa": sdpa_has_gqa,
            "sdpa_us": round(sdpa_us, 2),
            "zipkv_per_hq_vec_us": round(phq_us, 2),
            "zipkv_shared_us": round(shared_us, 2),
            "zipkv_holder_us": round(holder_us, 2),
            "best_zipkv_us": round(best_us, 2),
            "per_hq_vec_speedup_vs_sdpa_x": round(sdpa_us / phq_us, 3),
            "shared_speedup_vs_sdpa_x": round(sdpa_us / shared_us, 3),
            "holder_speedup_vs_sdpa_x": round(sdpa_us / holder_us, 3),
            "best_speedup_vs_sdpa_x": round(sdpa_us / best_us, 3),
            "holder_pruned_pct": pruned_pct,
            "box_violations": box_viol,
            "esc_overflow": esc_overflow,
            "kv_ratio": round(used_bytes / raw_bytes, 4),
            "max_abs_err_per_hq": round(err_phq, 6),
            "max_abs_err_shared": round(err_full, 6),
            "max_abs_err_holder": round(err_hold, 6),
        }
        results.append(row)
        print(
            f"[attn] {label:22s} B={B} T={T:4d} D={D:3d} | "
            f"SDPA={sdpa_us:7.2f} us | PerHqV={phq_us:7.2f} ({sdpa_us/phq_us:.2f}x) | "
            f"Shared={shared_us:7.2f} ({sdpa_us/shared_us:.2f}x) | "
            f"Holder={holder_us:7.2f} ({sdpa_us/holder_us:.2f}x, prn={pruned_pct:5.1f}%) | "
            f"box_v={box_viol} ovf={esc_overflow} err={err_phq:.2e}"
        )
        del slab, q, k, v, ref, got_phq, got_full, got_hold, k_bf16_f, k_min_ref, k_max_ref
        torch.cuda.empty_cache()
    return results


def bench_vocab_horizon_micro(
    vh: VocabHorizonGpu,
    model,
    real_hidden: torch.Tensor,
) -> List[Dict]:
    """Benchmark XENO-VOCAB-HORIZON (TILE=64) vs dense FP16 lm_head on real hidden states."""
    device = real_hidden.device
    n_tot = int(real_hidden.shape[0])
    results: List[Dict] = []
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    warm, iters = 15, 80

    with torch.no_grad():
        # Exactness sweep across all collected real hidden states (in chunks of <= vh.max_batch).
        matched = 0
        out_id = torch.empty((vh.max_batch,), dtype=torch.int64, device=device)
        for s in range(0, n_tot, vh.max_batch):
            hc = real_hidden[s : s + vh.max_batch].contiguous()
            b = int(hc.shape[0])
            ref_id = torch.argmax(model.lm_head(hc), dim=-1)
            vh.argmax_into(hc, out_id[:b])
            torch.cuda.synchronize()
            matched += int((ref_id == out_id[:b]).sum().item())

        for B in (1, 8):
            if B > n_tot or B > vh.max_batch:
                continue
            hb = real_hidden[:B].contiguous()
            out_b = torch.empty((B,), dtype=torch.int64, device=device)

            ref_b = torch.argmax(model.lm_head(hb), dim=-1)
            vh.reset_stats()
            vh.argmax_into(hb, out_b)
            torch.cuda.synchronize()
            exact_b = int((ref_b == out_b).sum().item())
            pruned_pct = vh.pruned_pct()

            for _ in range(warm):
                _ = model.lm_head(hb).argmax(dim=-1)
            torch.cuda.synchronize()
            ev0.record()
            for _ in range(iters):
                _ = model.lm_head(hb).argmax(dim=-1)
            ev1.record()
            torch.cuda.synchronize()
            dense_us = ev0.elapsed_time(ev1) * 1e3 / iters

            for _ in range(warm):
                vh.argmax_into(hb, out_b)
            torch.cuda.synchronize()
            ev0.record()
            for _ in range(iters):
                vh.argmax_into(hb, out_b)
            ev1.record()
            torch.cuda.synchronize()
            vh_us = ev0.elapsed_time(ev1) * 1e3 / iters

            row = {
                "B": B,
                "vocab": vh.V,
                "dim": vh.D,
                "dense_lmhead_us": round(dense_us, 2),
                "vh_argmax_us": round(vh_us, 2),
                "speedup_x": round(dense_us / vh_us, 3),
                "vh_pruned_pct": pruned_pct,
                "exact_match": f"{exact_b}/{B}",
                "sweep_exact_match": f"{matched}/{n_tot}",
            }
            results.append(row)
            print(
                f"[vh-micro] B={B} V={vh.V} D={vh.D} | "
                f"Dense={dense_us:7.2f} us | VH={vh_us:7.2f} us ({dense_us/vh_us:.2f}x) | "
                f"prn={pruned_pct:5.1f}% | exact={exact_b}/{B} sweep={matched}/{n_tot}"
            )
    return results


def bench_e2e_qwen_tok_s(lib: ctypes.CDLL) -> Tuple[List[Dict], List[Dict]]:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

    model_id = "Qwen/Qwen2.5-0.5B-Instruct"
    model_path = os.environ.get("XENO_MODEL_PATH", model_id)
    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(model_path)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float16).to(device)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float16).to(device)
    model.eval()

    use_vh = (model.lm_head.bias is None) and ((model.lm_head.weight.shape[1] & 7) == 0)
    vh = VocabHorizonGpu(lib, model.lm_head.weight, max_batch=8) if use_vh else None
    if vh is not None:
        with torch.no_grad():
            h_chk = torch.randn((2, vh.D), dtype=torch.float16, device=device)
            ref_id = torch.argmax(h_chk @ model.lm_head.weight.T, dim=-1)
            got_id = torch.empty((2,), dtype=torch.int64, device=device)
            vh.reset_stats()
            vh.argmax_into(h_chk, got_id)
            torch.cuda.synchronize()
            ok = bool((ref_id == got_id).all().item())
            print(f"[vh] Built TILE=64 super-pages={vh.n_pages} ({vh.perm_mb()} MB) | self-check exact={ok} | pruned={vh.pruned_pct()}%")
            if not ok:
                raise RuntimeError(f"VocabHorizonGpu self-check mismatch: ref={ref_id.tolist()} got={got_id.tolist()}")

    prompt_txt = (
        "Explain how lossless BF16 KV cache compression with FlashDecoding Split-K, "
        "certified Holder page-box pruning, exact vocabulary horizon argmax, and CUDA "
        "Graphs reduce GPU memory bandwidth pressure and launch overhead during "
        "long-context autoregressive LLM decoding on Tesla T4 GPUs. "
    ) * 200
    vh_micro: List[Dict] = []
    vh_active_by_b: Dict[int, bool] = {}
    vh_micro_pruned_by_b: Dict[int, float] = {}
    vh_perm_mb = vh.perm_mb() if vh is not None else 0.0
    if vh is not None:
        with torch.no_grad():
            ids_vh = tok(prompt_txt, return_tensors="pt", truncation=True, max_length=64).input_ids.to(device)
            h_real = model.model(input_ids=ids_vh, use_cache=False).last_hidden_state[0, -32:, :].contiguous()
            vh_micro = bench_vocab_horizon_micro(vh, model, h_real)
            del ids_vh, h_real
            torch.cuda.empty_cache()
        for r in vh_micro:
            rb = int(r["B"])
            sw_a, sw_b = r["sweep_exact_match"].split("/", 1)
            ex_a, ex_b = r["exact_match"].split("/", 1)
            exact_ok = (sw_a == sw_b and int(sw_b) > 0 and ex_a == ex_b and int(ex_b) > 0)
            vh_active_by_b[rb] = bool(exact_ok and float(r["speedup_x"]) > 1.05)
            vh_micro_pruned_by_b[rb] = float(r["vh_pruned_pct"])
        if not any(vh_active_by_b.values()):
            print(
                f"[vh-gate] DISABLED for E2E (no batch > 1.05x vs cuBLAS FP16 lm_head); "
                f"freeing W_perm ({vh_perm_mb:.2f} MB)."
            )
            del vh
            vh = None
            vh_perm_mb = 0.0
            torch.cuda.empty_cache()
        else:
            print(f"[vh-gate] active_by_B={vh_active_by_b}")

    results = []
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)

    for B, T_prompt, n_gen in [(1, 512, 64), (1, 2048, 64), (1, 4096, 64), (8, 512, 48)]:
        ids_1 = tok(prompt_txt, return_tensors="pt", truncation=True, max_length=T_prompt).input_ids
        input_ids = ids_1.repeat(B, 1).to(device)
        actual_prompt = int(input_ids.shape[1])
        max_seq = actual_prompt + n_gen + 8
        use_vh_b = bool(vh is not None and vh_active_by_b.get(B, False))

        # --- Path 1: Baseline HF FP16 SDPA greedy decode ---
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            out_p = model(input_ids=input_ids, use_cache=True)
            past = out_p.past_key_values
            next_tok = out_p.logits[:, -1:, :].argmax(dim=-1)
            base_tokens = [next_tok]
            torch.cuda.synchronize()
            ev0.record()
            for _ in range(n_gen - 1):
                out_d = model(input_ids=next_tok, past_key_values=past, use_cache=True)
                past = out_d.past_key_values
                next_tok = out_d.logits[:, -1:, :].argmax(dim=-1)
                base_tokens.append(next_tok)
            ev1.record()
            torch.cuda.synchronize()
        base_ms = ev0.elapsed_time(ev1)
        base_tok_s = (B * (n_gen - 1)) / (base_ms * 1e-3)
        base_vram_mb = torch.cuda.max_memory_allocated() / 1048576.0
        base_seq = torch.cat(base_tokens, dim=1)
        del out_p, past
        torch.cuda.empty_cache()

        layers = model.model.layers
        slabs: Dict[int, ZipKvGpuLayerSlab] = {}
        orig_fwds: Dict[int, object] = {}
        num_splits = 32 if B == 1 else 16
        cur_seq_dev_ref: List[Optional[torch.Tensor]] = [None]
        hq_cfg = model.config.num_attention_heads
        hkv_cfg = model.config.num_key_value_heads
        d_cfg = model.config.hidden_size // hq_cfg
        attn_dispatch = "per_hq_vec" if ((hq_cfg // hkv_cfg) > 4 or d_cfg == 64) else "shared_hkv_vec"

        def _make_patched(layer_idx: int):
            def _fwd(
                self_attn,
                hidden_states,
                position_embeddings,
                attention_mask,
                cache=None,
                **kwargs,
            ):
                bsz, q_len, _ = hidden_states.shape
                hshape = (bsz, q_len, -1, self_attn.head_dim)
                q = self_attn.q_proj(hidden_states).view(hshape).transpose(1, 2)
                k = self_attn.k_proj(hidden_states).view(hshape).transpose(1, 2)
                v = self_attn.v_proj(hidden_states).view(hshape).transpose(1, 2)
                cos, sin = position_embeddings
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
                scale = getattr(self_attn, "scaling", self_attn.head_dim ** -0.5)

                if q_len != 1:
                    slab = ZipKvGpuLayerSlab(
                        lib, bsz, q.shape[1], k.shape[1], max_seq, self_attn.head_dim,
                        hidden_states.device, num_splits=num_splits, with_boxes=False,
                    )
                    slab.reset_and_prefill(k, v)
                    slabs[layer_idx] = slab
                    k_exp = k.repeat_interleave(q.shape[1] // k.shape[1], dim=1)
                    v_exp = v.repeat_interleave(q.shape[1] // v.shape[1], dim=1)
                    ao = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True, scale=scale)
                    ao = ao.transpose(1, 2).reshape(bsz, q_len, -1).contiguous()
                    return self_attn.o_proj(ao), None

                slab = slabs[layer_idx]
                sp = _cur_stream_ptr()
                slab.append_v2(k.to(torch.bfloat16), v.to(torch.bfloat16), cur_seq_dev=cur_seq_dev_ref[0], stream_ptr=sp)
                ao = slab.attend_auto(q, scale, cur_seq_dev=cur_seq_dev_ref[0], stream_ptr=sp)
                ao = ao.transpose(1, 2).reshape(bsz, 1, -1).contiguous()
                return self_attn.o_proj(ao), None

            return types.MethodType(_fwd, layers[layer_idx].self_attn)

        def _decode_one_step_direct(tok_ids: torch.Tensor, pos_ids: torch.Tensor) -> torch.Tensor:
            h = model.model.embed_tokens(tok_ids)
            pos_emb = model.model.rotary_emb(h, pos_ids)
            for layer in model.model.layers:
                h = layer(h, position_embeddings=pos_emb, attention_mask=None)
                if isinstance(h, tuple):
                    h = h[0]
            return model.model.norm(h)[:, -1, :].contiguous()

        for li, layer in enumerate(layers):
            orig_fwds[li] = layer.self_attn.forward
            layer.self_attn.forward = _make_patched(li)

        try:
            # --- Path 2: XENO v4 Eager (auto GQA vec + auto-gated Vocab-Horizon / cuBLAS) ---
            if use_vh_b and vh is not None:
                vh.reset_stats()
            cur_seq_dev_ref[0] = None
            torch.cuda.reset_peak_memory_stats()
            with torch.no_grad():
                pos_p = torch.arange(actual_prompt, device=device).unsqueeze(0).expand(B, -1)
                h_p = model.model(input_ids=input_ids, position_ids=pos_p, use_cache=False).last_hidden_state[:, -1, :].contiguous()
                out_id = torch.empty((B,), dtype=torch.int64, device=device)
                if use_vh_b and vh is not None:
                    vh.argmax_into(h_p, out_id)
                    next_tok = out_id.unsqueeze(1).clone()
                else:
                    next_tok = model.lm_head(h_p).argmax(dim=-1, keepdim=True)
                eager_tokens = [next_tok]
                torch.cuda.synchronize()
                ev0.record()
                for step in range(n_gen - 1):
                    pos_d = torch.full((B, 1), actual_prompt + step, dtype=torch.long, device=device)
                    h_d = _decode_one_step_direct(next_tok, pos_d)
                    if use_vh_b and vh is not None:
                        vh.argmax_into(h_d, out_id)
                        next_tok = out_id.unsqueeze(1).clone()
                    else:
                        next_tok = model.lm_head(h_d).argmax(dim=-1, keepdim=True)
                    eager_tokens.append(next_tok)
                ev1.record()
                torch.cuda.synchronize()
            eager_ms = ev0.elapsed_time(ev1)
            eager_tok_s = (B * (n_gen - 1)) / (eager_ms * 1e-3)
            eager_vram_mb = torch.cuda.max_memory_allocated() / 1048576.0
            eager_seq = torch.cat(eager_tokens, dim=1)
            eager_matched = int((eager_seq == base_seq).sum().item())
            total_gen = int(base_seq.numel())
            eager_vh_pruned_pct = vh.pruned_pct() if (use_vh_b and vh is not None) else vh_micro_pruned_by_b.get(B, 0.0)

            # --- Path 3: XENO v4 CUDA Graph ---
            graph_tok_s = None
            graph_speedup_x = None
            graph_exact_match = None
            graph_vram_mb = None
            graph_vh_pruned_pct = None
            graph_error = None
            used_kv_bytes = sum(s.used_kv_bytes() for s in slabs.values())
            box_kv_bytes = sum(s.box_bytes() for s in slabs.values())

            try:
                slabs.clear()
                torch.cuda.empty_cache()
                with torch.no_grad():
                    pos_p = torch.arange(actual_prompt, device=device).unsqueeze(0).expand(B, -1)
                    h_pg = model.model(input_ids=input_ids, position_ids=pos_p, use_cache=False).last_hidden_state[:, -1, :].contiguous()
                    out_id_pg = torch.empty((B,), dtype=torch.int64, device=device)
                    if use_vh_b and vh is not None:
                        vh.argmax_into(h_pg, out_id_pg)
                        first_tok_xeno = out_id_pg.unsqueeze(1).clone()
                    else:
                        first_tok_xeno = model.lm_head(h_pg).argmax(dim=-1, keepdim=True)
                torch.cuda.synchronize()

                # Snapshot exact post-prefill escape counts (and partial page boxes if enabled).
                page_snap = actual_prompt // PAGE_SIZE
                snap_kec = {li: s.k_ec.clone() for li, s in slabs.items()}
                snap_vec = {li: s.v_ec.clone() for li, s in slabs.items()}
                snap_klo = {li: s.k_lo[:, page_snap:, :].clone() for li, s in slabs.items() if s.k_lo is not None}
                snap_khi = {li: s.k_hi[:, page_snap:, :].clone() for li, s in slabs.items() if s.k_hi is not None}

                static_tok = first_tok_xeno.clone()
                static_pos = torch.full((B, 1), actual_prompt, dtype=torch.long, device=device)
                static_cur_seq = torch.full((1,), actual_prompt, dtype=torch.int32, device=device)
                static_out_id = torch.empty((B,), dtype=torch.int64, device=device)

                def _restore_post_prefill() -> None:
                    for li, s in slabs.items():
                        s.k_ec.copy_(snap_kec[li])
                        s.v_ec.copy_(snap_vec[li])
                        if s.k_lo is not None and li in snap_klo:
                            s.k_lo[:, page_snap:, :].copy_(snap_klo[li])
                        if s.k_hi is not None and li in snap_khi:
                            s.k_hi[:, page_snap:, :].copy_(snap_khi[li])
                    static_tok.copy_(first_tok_xeno)
                    static_pos.fill_(actual_prompt)
                    static_cur_seq.fill_(actual_prompt)

                cur_seq_dev_ref[0] = static_cur_seq

                def _graph_step() -> None:
                    h_d = _decode_one_step_direct(static_tok, static_pos)
                    if use_vh_b and vh is not None:
                        vh.argmax_into(h_d, static_out_id, stream_ptr=_cur_stream_ptr())
                    else:
                        static_out_id.copy_(model.lm_head(h_d).argmax(dim=-1))

                # Warmup on side stream (required by PyTorch CUDA Graph capture).
                s_cap = torch.cuda.Stream()
                s_cap.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s_cap), torch.no_grad():
                    for _ in range(3):
                        _graph_step()
                        static_pos.add_(1)
                        static_cur_seq.add_(1)
                torch.cuda.current_stream().wait_stream(s_cap)
                _restore_post_prefill()
                torch.cuda.synchronize()

                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g), torch.no_grad():
                    _graph_step()

                _restore_post_prefill()
                if use_vh_b and vh is not None:
                    vh.reset_stats()
                graph_tokens = torch.empty((B, n_gen), dtype=torch.long, device=device)
                graph_tokens[:, 0:1].copy_(first_tok_xeno)
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                ev0.record()
                for step in range(n_gen - 1):
                    g.replay()
                    graph_tokens[:, step + 1] = static_out_id
                    static_tok.copy_(static_out_id.unsqueeze(1))
                    static_pos.add_(1)
                    static_cur_seq.add_(1)
                ev1.record()
                torch.cuda.synchronize()
                graph_ms = ev0.elapsed_time(ev1)
                graph_tok_s = round((B * (n_gen - 1)) / (graph_ms * 1e-3), 2)
                graph_speedup_x = round(graph_tok_s / base_tok_s, 3)
                g_matched = int((graph_tokens == base_seq).sum().item())
                graph_exact_match = f"{g_matched}/{total_gen}"
                graph_vram_mb = round(torch.cuda.max_memory_allocated() / 1048576.0, 1)
                graph_vh_pruned_pct = vh.pruned_pct() if (use_vh_b and vh is not None) else vh_micro_pruned_by_b.get(B, 0.0)
                total_seq_len = actual_prompt + n_gen - 1
                used_kv_bytes = sum(s.used_kv_bytes(seq_len=total_seq_len) for s in slabs.values())
                box_kv_bytes = sum(s.box_bytes(seq_len=total_seq_len) for s in slabs.values())
                del g, snap_kec, snap_vec, snap_klo, snap_khi
            except Exception as e:
                graph_error = f"{type(e).__name__}: {e}"
                print(f"[graph-warn] B={B} P={actual_prompt}: {graph_error}")

            total_seq_len = actual_prompt + n_gen - 1
            raw_kv_bytes = (
                len(layers) * 2 * B * model.config.num_key_value_heads
                * total_seq_len * (model.config.hidden_size // model.config.num_attention_heads) * 2
            )
        finally:
            for li, fn in orig_fwds.items():
                layers[li].self_attn.forward = fn
            slabs.clear()
            torch.cuda.empty_cache()

        vh_pruned_b = graph_vh_pruned_pct if graph_vh_pruned_pct is not None else eager_vh_pruned_pct
        row = {
            "model_id": model_id,
            "B": B,
            "prompt_tokens": actual_prompt,
            "gen_tokens": n_gen - 1,
            "attn_dispatch": attn_dispatch,
            "holder_active": False,
            "vh_active": use_vh_b,
            "sdpa_tok_s": round(base_tok_s, 2),
            "zipkv_eager_tok_s": round(eager_tok_s, 2),
            "eager_speedup_vs_sdpa_x": round(eager_tok_s / base_tok_s, 3),
            "eager_exact_match": f"{eager_matched}/{total_gen}",
            "zipkv_graph_tok_s": graph_tok_s,
            "graph_speedup_vs_sdpa_x": graph_speedup_x,
            "graph_exact_match": graph_exact_match,
            "graph_error": graph_error,
            "holder_pruned_pct": 0.0,
            "vh_pruned_pct": vh_pruned_b,
            "vh_perm_mb": vh_perm_mb,
            "raw_fp16_kv_mb": round(raw_kv_bytes / 1048576.0, 2),
            "zipkv_used_kv_mb": round(used_kv_bytes / 1048576.0, 2),
            "zipkv_box_mb": round(box_kv_bytes / 1048576.0, 2),
            "kv_ratio": round(used_kv_bytes / raw_kv_bytes, 4),
            "sdpa_peak_vram_mb": round(base_vram_mb, 1),
            "zipkv_eager_peak_vram_mb": round(eager_vram_mb, 1),
            "zipkv_graph_peak_vram_mb": graph_vram_mb,
        }
        results.append(row)
        print(
            f"[e2e] B={B} P={actual_prompt:4d} +{n_gen-1} [{attn_dispatch}, vh={use_vh_b}] | "
            f"SDPA={base_tok_s:6.2f} | Eager={eager_tok_s:6.2f} ({eager_tok_s/base_tok_s:.2f}x, {eager_matched}/{total_gen}) | "
            f"Graph={graph_tok_s} ({graph_speedup_x}x, {graph_exact_match}) | "
            f"KV={used_kv_bytes/1048576:.2f}/{raw_kv_bytes/1048576:.2f} MB ({used_kv_bytes/raw_kv_bytes:.3f})"
        )
    if vh is not None:
        del vh
        torch.cuda.empty_cache()
    return results, vh_micro


def main() -> None:
    lib = build_and_load_bridge()
    attn = bench_attention_micro(lib)
    e2e, vh_micro = bench_e2e_qwen_tok_s(lib)
    out = {
        "gpu": torch.cuda.get_device_name(0),
        "compute_cap": ".".join(str(x) for x in torch.cuda.get_device_capability(0)),
        "torch": torch.__version__,
        "stack": "auto_gqa_vec (per_hq/shared) + auto_gated_vh + cuda_graph",
        "attention_micro_vs_sdpa": attn,
        "vocab_horizon_micro_vs_dense": vh_micro,
        "e2e_qwen25_05b_tok_s_vs_sdpa": e2e,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved {OUT_JSON}")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
