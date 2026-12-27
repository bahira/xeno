#!/usr/bin/env python3
"""Opt-in ULTRA-SPEED E2E GPU benchmark (full focus on decode speed).

Profiles on Qwen/Qwen2.5-0.5B-Instruct (B=1 bandwidth-bound regime):
  1. ultra_q4_full    : fused RMSNorm+Q4 QKV + GQA Q4 KV (full) + Q4 O +
                        fused RMSNorm+Q4 SwiGLU + Q4 down + fused RMSNorm+Q4 lm_head + CUDAGraph
  2. ultra_q4_win576  : ultra_q4_full + O(1) Sink+Recent window (sink=64, recent=512)
  3. ultra_q2_ceiling : fused RMSNorm+Q2 QKV + GQA Q4 KV (win576) + Q2 O +
                        fused RMSNorm+Q2 SwiGLU + Q2 down + fused RMSNorm+Q2 lm_head + CUDAGraph

Reports tok/s, peak VRAM saved, weight/KV compression ratios, AND honest quality
metrics (first_step_logit_cosine, greedy_token_agreement_pct).
Does NOT touch lossless defaults or bench_t4_maxspeed_e2e.py.
"""

from __future__ import annotations

import ctypes
import gc
import json
import os
import subprocess
import sys
import types
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

REPO = Path(__file__).resolve().parent.parent
MAXSPEED_SRC = REPO / "core" / "cuda" / "xeno_maxspeed_cuda.cu"
MAXSPEED_SO = Path("/tmp/libxeno_maxspeed_cuda.so")
OUT_JSON = Path("/tmp/t4_ultraspeed_e2e.json")

C1 = 0.5
C3 = 0.5
Q2_THR = 0.98176
GROUP_SIZE = 64


def _cur_stream_ptr() -> int:
    return int(torch.cuda.current_stream().cuda_stream)


def build_and_load_ultraspeed() -> ctypes.CDLL:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required to run bench_t4_ultraspeed_e2e.py")
    cc_major, cc_minor = torch.cuda.get_device_capability(0)
    arch = f"sm_{cc_major}{cc_minor}"
    cmd = [
        "nvcc", "-O3", "-std=c++17", f"-arch={arch}", "--shared", "-Xcompiler", "-fPIC",
        "-I", str(REPO / "core"),
        str(MAXSPEED_SRC), "-o", str(MAXSPEED_SO),
    ]
    print(f"[build] {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(MAXSPEED_SO))
    vp = ctypes.c_void_p
    u32 = ctypes.c_uint32
    f32 = ctypes.c_float
    i32 = ctypes.c_int

    lib.xeno_cuda_rmsnorm_q4_spear_gemv_f16.argtypes = [vp, vp, f32, vp, vp, vp, vp, u32, u32, u32, vp]
    lib.xeno_cuda_rmsnorm_q4_spear_gemv_f16.restype = i32

    lib.xeno_cuda_rmsnorm_q4_spear_qkv_f16.argtypes = [
        vp, vp, f32, vp, vp, vp, vp, vp, vp, u32, u32, u32, u32, u32, vp,
    ]
    lib.xeno_cuda_rmsnorm_q4_spear_qkv_f16.restype = i32

    lib.xeno_cuda_rmsnorm_q4_spear_swiglu_gemv_f16.argtypes = [
        vp, vp, f32, vp, vp, vp, vp, vp, u32, u32, u32, i32, vp,
    ]
    lib.xeno_cuda_rmsnorm_q4_spear_swiglu_gemv_f16.restype = i32

    lib.xeno_cuda_q2_spear_gemv_f16.argtypes = [vp, vp, f32, vp, vp, vp, vp, u32, u32, u32, vp]
    lib.xeno_cuda_q2_spear_gemv_f16.restype = i32

    lib.xeno_cuda_rmsnorm_q2_spear_qkv_f16.argtypes = [
        vp, vp, f32, vp, vp, vp, vp, vp, vp, u32, u32, u32, u32, u32, vp,
    ]
    lib.xeno_cuda_rmsnorm_q2_spear_qkv_f16.restype = i32

    lib.xeno_cuda_rmsnorm_q2_spear_swiglu_gemv_f16.argtypes = [
        vp, vp, f32, vp, vp, vp, vp, vp, u32, u32, u32, i32, vp,
    ]
    lib.xeno_cuda_rmsnorm_q2_spear_swiglu_gemv_f16.restype = i32

    lib.xeno_cuda_gqa_q4_spear_append.argtypes = [
        vp, vp, u32, vp, u32, i32, u32, vp, vp, vp, vp, u32, u32, u32, vp,
    ]
    lib.xeno_cuda_gqa_q4_spear_append.restype = i32

    lib.xeno_cuda_gqa_q4_spear_attend_splitk_f16.argtypes = [
        vp, vp, vp, vp, vp, vp, u32, u32, u32, vp, u32, u32,
        u32, u32, u32, u32, u32, f32, vp, vp, vp, vp, vp,
    ]
    lib.xeno_cuda_gqa_q4_spear_attend_splitk_f16.restype = i32

    lib.xeno_cuda_rmsnorm_f16.argtypes = [vp, vp, f32, vp, u32, u32, vp]
    lib.xeno_cuda_rmsnorm_f16.restype = i32

    lib.xeno_cuda_rope_qk_f16.argtypes = [vp, vp, vp, vp, u32, u32, u32, u32, vp]
    lib.xeno_cuda_rope_qk_f16.restype = i32

    lib.xeno_cuda_q4_spear_gemv_res_f16.argtypes = [vp, vp, vp, vp, vp, u32, u32, u32, vp]
    lib.xeno_cuda_q4_spear_gemv_res_f16.restype = i32

    lib.xeno_cuda_q2_spear_gemv_res_f16.argtypes = [vp, vp, vp, vp, vp, u32, u32, u32, vp]
    lib.xeno_cuda_q2_spear_gemv_res_f16.restype = i32
    return lib


def quantize_linear_spear_q4(w_f16: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Vectorized exact-level SuperSpear cubic 4-bit packing (G=64, 4.25 bits/w)."""
    m, k = w_f16.shape
    assert k % GROUP_SIZE == 0, f"K={k} must be multiple of {GROUP_SIZE}"
    dev = w_f16.device
    u_grid = torch.arange(16, device=dev, dtype=torch.float32) * (2.0 / 15.0) - 1.0
    levels = u_grid * (C1 + C3 * (u_grid * u_grid))
    mids = 0.5 * (levels[:-1] + levels[1:])  # [15]

    q_idx = torch.empty((m, k // 8), dtype=torch.int32, device=dev)
    scales = torch.empty((m, k // GROUP_SIZE), dtype=torch.float16, device=dev)
    shifts = torch.arange(8, device=dev, dtype=torch.int32) * 4
    row_chunk = 4096
    for r0 in range(0, m, row_chunk):
        r1 = min(r0 + row_chunk, m)
        wg = w_f16[r0:r1].float().view(r1 - r0, k // GROUP_SIZE, GROUP_SIZE)
        sc = wg.abs().amax(dim=-1)
        inv = torch.where(sc > 1e-12, 1.0 / sc.clamp(min=1e-12), torch.zeros_like(sc))
        wn = (wg * inv.unsqueeze(-1)).clamp(-1.0, 1.0)
        nib = torch.bucketize(wn, mids).to(torch.int32).view(r1 - r0, k // 8, 8)
        q_idx[r0:r1] = (nib << shifts).sum(dim=-1, dtype=torch.int32)
        scales[r0:r1] = sc.to(torch.float16)
    return q_idx.contiguous(), scales.contiguous()


def quantize_linear_spear_q2(w_f16: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Vectorized SuperSpear RMS-Lloyd-Max 2-bit packing (G=64, 2.25 bits/w, int16 bit-exact)."""
    m, k = w_f16.shape
    assert k % GROUP_SIZE == 0, f"K={k} must be multiple of {GROUP_SIZE}"
    dev = w_f16.device
    thr = torch.tensor([-Q2_THR, 0.0, Q2_THR], device=dev, dtype=torch.float32)

    q_idx = torch.empty((m, k // 8), dtype=torch.int16, device=dev)
    scales = torch.empty((m, k // GROUP_SIZE), dtype=torch.float16, device=dev)
    shifts = torch.arange(8, device=dev, dtype=torch.int32) * 2
    row_chunk = 8192
    for r0 in range(0, m, row_chunk):
        r1 = min(r0 + row_chunk, m)
        wg = w_f16[r0:r1].float().view(r1 - r0, k // GROUP_SIZE, GROUP_SIZE)
        rms = torch.sqrt((wg * wg).mean(dim=-1) + 1e-12)
        wn = wg / rms.unsqueeze(-1)
        code = torch.bucketize(wn, thr).to(torch.int32).view(r1 - r0, k // 8, 8)
        packed_i32 = (code << shifts).sum(dim=-1, dtype=torch.int32)
        q_idx[r0:r1] = ((packed_i32 + 32768) % 65536 - 32768).to(torch.int16)
        scales[r0:r1] = rms.to(torch.float16)
    return q_idx.contiguous(), scales.contiguous()


def _cat_optional_biases(mods: Tuple[torch.nn.Module, ...], device: torch.device) -> Optional[torch.Tensor]:
    if all(m.bias is None for m in mods):
        return None
    parts = [
        m.bias.data.to(device=device, dtype=torch.float16).contiguous()
        if m.bias is not None
        else torch.zeros((m.out_features,), dtype=torch.float16, device=device)
        for m in mods
    ]
    return torch.cat(parts, dim=0).contiguous()


class GqaQ4KvSlab:
    """Bounded cudaMalloc-backed GQA Q4-SPEAR KV cache (0.265625x FP16)."""

    def __init__(
        self,
        lib: ctypes.CDLL,
        B: int,
        Hq: int,
        Hkv: int,
        max_seq: int,
        D: int,
        device: torch.device,
        num_splits: int = 32,
    ) -> None:
        assert D in (64, 128)
        self.lib = lib
        self.B = B
        self.Hq = Hq
        self.Hkv = Hkv
        self.max_seq = max_seq
        self.D = D
        self.num_splits = num_splits
        self.device = device
        self.k_q4 = torch.zeros((B, Hkv, max_seq, D // 2), dtype=torch.uint8, device=device)
        self.v_q4 = torch.zeros((B, Hkv, max_seq, D // 2), dtype=torch.uint8, device=device)
        self.k_sc = torch.zeros((B, Hkv, max_seq, D // 64), dtype=torch.float16, device=device)
        self.v_sc = torch.zeros((B, Hkv, max_seq, D // 64), dtype=torch.float16, device=device)
        self.part_o = torch.empty((B, Hq, num_splits, D), dtype=torch.float32, device=device)
        self.part_m = torch.empty((B, Hq, num_splits), dtype=torch.float32, device=device)
        self.part_l = torch.empty((B, Hq, num_splits), dtype=torch.float32, device=device)
        self.out_buf = torch.empty((B, Hq, D), dtype=torch.float16, device=device)

    def reset_and_prefill_q4(self, k_f16: torch.Tensor, v_f16: torch.Tensor) -> None:
        kc = k_f16.to(torch.float16).contiguous()
        vc = v_f16.to(torch.float16).contiguous()
        n_new = int(kc.shape[2])
        rc = self.lib.xeno_cuda_gqa_q4_spear_append(
            kc.data_ptr(), vc.data_ptr(), n_new, None, 0, 0, self.max_seq,
            self.k_q4.data_ptr(), self.k_sc.data_ptr(),
            self.v_q4.data_ptr(), self.v_sc.data_ptr(),
            self.B, self.Hkv, self.D, _cur_stream_ptr(),
        )
        if rc != 0:
            raise RuntimeError(f"xeno_cuda_gqa_q4_spear_append prefill rc={rc}")

    def append_one(self, k_f16: torch.Tensor, v_f16: torch.Tensor, cur_seq_dev: torch.Tensor, sp: int) -> None:
        rc = self.lib.xeno_cuda_gqa_q4_spear_append(
            k_f16.data_ptr(), v_f16.data_ptr(), 1, cur_seq_dev.data_ptr(), 0, 0, self.max_seq,
            self.k_q4.data_ptr(), self.k_sc.data_ptr(),
            self.v_q4.data_ptr(), self.v_sc.data_ptr(),
            self.B, self.Hkv, self.D, sp,
        )
        if rc != 0:
            raise RuntimeError(f"xeno_cuda_gqa_q4_spear_append step rc={rc}")

    def attend(
        self,
        q_f16: torch.Tensor,
        scale: float,
        seq_len_dev: torch.Tensor,
        window_sink: int,
        window_recent: int,
        sp: int,
    ) -> torch.Tensor:
        rc = self.lib.xeno_cuda_gqa_q4_spear_attend_splitk_f16(
            q_f16.data_ptr(),
            self.k_q4.data_ptr(), self.k_sc.data_ptr(),
            self.v_q4.data_ptr(), self.v_sc.data_ptr(),
            None, 0, window_sink, window_recent,
            seq_len_dev.data_ptr(), 0, self.max_seq,
            self.B, self.Hq, self.Hkv, self.D, self.num_splits, float(scale),
            self.part_o.data_ptr(), self.part_m.data_ptr(), self.part_l.data_ptr(),
            self.out_buf.data_ptr(), sp,
        )
        if rc != 0:
            raise RuntimeError(f"xeno_cuda_gqa_q4_spear_attend_splitk_f16 rc={rc}")
        return self.out_buf


def _pack_model_weights(
    model: torch.nn.Module,
    attn_bits: int,
    mlp_bits: int,
    lm_bits: int,
    device: torch.device,
) -> Tuple[List[Dict], Dict, float]:
    attn_q = quantize_linear_spear_q4 if attn_bits == 4 else quantize_linear_spear_q2
    mlp_q = quantize_linear_spear_q4 if mlp_bits == 4 else quantize_linear_spear_q2
    lm_q_fn = quantize_linear_spear_q4 if lm_bits == 4 else quantize_linear_spear_q2
    attn_eb = 4 if attn_bits == 4 else 2
    mlp_eb = 4 if mlp_bits == 4 else 2
    lm_eb = 4 if lm_bits == 4 else 2

    q_layers: List[Dict] = []
    raw_w_bytes = 0
    q_w_bytes = 0

    for layer in model.model.layers:
        attn = layer.self_attn
        mlp = layer.mlp
        qkv_w = torch.cat([attn.q_proj.weight.data, attn.k_proj.weight.data, attn.v_proj.weight.data], dim=0)
        qkv_q, qkv_sc = attn_q(qkv_w)
        qkv_b = _cat_optional_biases((attn.q_proj, attn.k_proj, attn.v_proj), device)
        o_q, o_sc = attn_q(attn.o_proj.weight.data)
        o_b = attn.o_proj.bias.data.to(device=device, dtype=torch.float16).contiguous() if attn.o_proj.bias is not None else None
        g_q, g_sc = mlp_q(mlp.gate_proj.weight.data)
        u_q, u_sc = mlp_q(mlp.up_proj.weight.data)
        d_q, d_sc = mlp_q(mlp.down_proj.weight.data)
        d_b = mlp.down_proj.bias.data.to(device=device, dtype=torch.float16).contiguous() if mlp.down_proj.bias is not None else None

        in_nw = layer.input_layernorm.weight.data.to(device=device, dtype=torch.float16).contiguous()
        post_nw = layer.post_attention_layernorm.weight.data.to(device=device, dtype=torch.float16).contiguous()

        q_layers.append({
            "in_nw": in_nw,
            "post_nw": post_nw,
            "qkv": (qkv_q, qkv_sc, qkv_b, attn.q_proj.out_features, attn.k_proj.out_features, attn.v_proj.out_features, attn.q_proj.in_features),
            "o_proj": (o_q, o_sc, o_b, attn.o_proj.out_features, attn.o_proj.in_features),
            "swiglu": (g_q, g_sc, u_q, u_sc, mlp.gate_proj.out_features, mlp.gate_proj.in_features),
            "down_proj": (d_q, d_sc, d_b, mlp.down_proj.out_features, mlp.down_proj.in_features),
            "head_dim": attn.head_dim,
            "scale": float(getattr(attn, "scaling", attn.head_dim ** -0.5)),
            "hq": attn.q_proj.out_features // attn.head_dim,
            "hkv": attn.k_proj.out_features // attn.head_dim,
        })
        raw_w_bytes += (qkv_w.numel() + attn.o_proj.weight.numel() + mlp.gate_proj.weight.numel() + mlp.up_proj.weight.numel() + mlp.down_proj.weight.numel()) * 2
        q_w_bytes += (
            (qkv_q.numel() + o_q.numel()) * attn_eb
            + (g_q.numel() + u_q.numel() + d_q.numel()) * mlp_eb
            + (qkv_sc.numel() + o_sc.numel() + g_sc.numel() + u_sc.numel() + d_sc.numel()) * 2
        )

    lm_q, lm_sc = lm_q_fn(model.lm_head.weight.data)
    lm_b = model.lm_head.bias.data.to(device=device, dtype=torch.float16).contiguous() if model.lm_head.bias is not None else None
    norm_w = model.model.norm.weight.data.to(device=device, dtype=torch.float16).contiguous()
    raw_w_bytes += model.lm_head.weight.numel() * 2
    q_w_bytes += lm_q.numel() * lm_eb + lm_sc.numel() * 2

    lm_pack = {
        "norm_w": norm_w,
        "q": lm_q,
        "sc": lm_sc,
        "bias": lm_b,
        "m": model.lm_head.out_features,
        "k": model.lm_head.in_features,
    }
    return q_layers, lm_pack, round(q_w_bytes / max(raw_w_bytes, 1), 4)


def _run_profile_config(
    lib: ctypes.CDLL,
    model: torch.nn.Module,
    model_id: str,
    profile: str,
    attn_bits: int,
    mlp_bits: int,
    lm_bits: int,
    window_sink: int,
    window_recent: int,
    q_layers: List[Dict],
    lm_pack: Dict,
    weight_ratio: float,
    B: int,
    actual_p: int,
    n_gen: int,
    input_ids: torch.Tensor,
    base_tok_s: float,
    base_vram_mb: float,
    base_logits0: torch.Tensor,
    base_seq: torch.Tensor,
    device: torch.device,
) -> Dict:
    assert B == 1, "ULTRA-SPEED v2 Turbo direct decode path requires B==1 contiguous [1, 1, H*D] == [1, H, 1, D]"
    eps = float(getattr(model.config, "rms_norm_eps", 1e-6))
    max_seq = actual_p + n_gen + 16
    num_splits = 32
    layers = model.model.layers
    slabs: Dict[int, GqaQ4KvSlab] = {}
    orig_attn = {li: layers[li].self_attn.forward for li in range(len(layers))}

    qkv_fn = lib.xeno_cuda_rmsnorm_q4_spear_qkv_f16 if attn_bits == 4 else lib.xeno_cuda_rmsnorm_q2_spear_qkv_f16
    o_res_fn = lib.xeno_cuda_q4_spear_gemv_res_f16 if attn_bits == 4 else lib.xeno_cuda_q2_spear_gemv_res_f16
    swiglu_fn = lib.xeno_cuda_rmsnorm_q4_spear_swiglu_gemv_f16 if mlp_bits == 4 else lib.xeno_cuda_rmsnorm_q2_spear_swiglu_gemv_f16
    down_res_fn = lib.xeno_cuda_q4_spear_gemv_res_f16 if mlp_bits == 4 else lib.xeno_cuda_q2_spear_gemv_res_f16
    lm_gemv_fn = lib.xeno_cuda_rmsnorm_q4_spear_gemv_f16 if lm_bits == 4 else lib.xeno_cuda_q2_spear_gemv_f16
    rmsnorm_fn = lib.xeno_cuda_rmsnorm_f16
    rope_fn = lib.xeno_cuda_rope_qk_f16

    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    graph_tok_s = None
    graph_err = None
    graph_vram_mb = None
    cos_l0 = None
    agree_pct = None
    kv_ratio = 0.265625

    try:
        # Capture post-RoPE K/V during FP16 prefill into GQA Q4-SPEAR KV slabs.
        def _make_prefill_hook(li: int):
            def _fwd(self_attn, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
                bsz, q_len, _ = hidden_states.shape
                hshape = (bsz, q_len, -1, self_attn.head_dim)
                q = self_attn.q_proj(hidden_states).view(hshape).transpose(1, 2)
                k = self_attn.k_proj(hidden_states).view(hshape).transpose(1, 2)
                v = self_attn.v_proj(hidden_states).view(hshape).transpose(1, 2)
                cos, sin = position_embeddings
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
                scale = getattr(self_attn, "scaling", self_attn.head_dim ** -0.5)
                slab = GqaQ4KvSlab(lib, bsz, q.shape[1], k.shape[1], max_seq, self_attn.head_dim, device, num_splits=num_splits)
                slab.reset_and_prefill_q4(k, v)
                slabs[li] = slab
                k_exp = k.repeat_interleave(q.shape[1] // k.shape[1], dim=1)
                v_exp = v.repeat_interleave(q.shape[1] // v.shape[1], dim=1)
                ao = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True, scale=scale)
                return self_attn.o_proj(ao.transpose(1, 2).reshape(bsz, q_len, -1).contiguous()), None
            return types.MethodType(_fwd, layers[li].self_attn)

        for li in range(len(layers)):
            layers[li].self_attn.forward = _make_prefill_hook(li)

        with torch.no_grad():
            pos_p = torch.arange(actual_p, device=device).unsqueeze(0).expand(B, -1)
            h_p = model.model(input_ids=input_ids, position_ids=pos_p, use_cache=False).last_hidden_state[:, -1, :].contiguous()
            first_logits = model.lm_head(h_p).float()
            first_tok = first_logits.argmax(dim=-1, keepdim=True)
        for li in range(len(layers)):
            layers[li].self_attn.forward = orig_attn[li]
        torch.cuda.synchronize()

        snap_kq4 = {li: s.k_q4.clone() for li, s in slabs.items()}
        snap_vq4 = {li: s.v_q4.clone() for li, s in slabs.items()}
        snap_ksc = {li: s.k_sc.clone() for li, s in slabs.items()}
        snap_vsc = {li: s.v_sc.clone() for li, s in slabs.items()}

        hq0 = q_layers[0]["hq"]
        hkv0 = q_layers[0]["hkv"]
        hd0 = q_layers[0]["head_dim"]
        inter_m = q_layers[0]["swiglu"][4]
        hidden_k = q_layers[0]["qkv"][6]

        # Pre-allocate static decode buffers (zero allocator work inside CUDA Graph).
        buf_h = torch.empty((B, 1, hidden_k), dtype=torch.float16, device=device)
        buf_norm = torch.empty((B, 1, hidden_k), dtype=torch.float16, device=device)
        buf_q = torch.empty((B, 1, hq0 * hd0), dtype=torch.float16, device=device)
        buf_k = torch.empty((B, 1, hkv0 * hd0), dtype=torch.float16, device=device)
        buf_v = torch.empty((B, 1, hkv0 * hd0), dtype=torch.float16, device=device)
        buf_inter = torch.empty((B, 1, inter_m), dtype=torch.float16, device=device)

        static_tok = first_tok.clone()
        static_pos = torch.full((B, 1), actual_p, dtype=torch.long, device=device)
        static_cur_seq = torch.full((1,), actual_p, dtype=torch.int32, device=device)
        static_seq_len = torch.full((1,), actual_p + 1, dtype=torch.int32, device=device)
        static_out_id = torch.empty((B,), dtype=torch.int64, device=device)
        static_logits = torch.empty((B, model.config.vocab_size), dtype=torch.float16, device=device)

        def _restore() -> None:
            for li, s in slabs.items():
                s.k_q4.copy_(snap_kq4[li])
                s.v_q4.copy_(snap_vq4[li])
                s.k_sc.copy_(snap_ksc[li])
                s.v_sc.copy_(snap_vsc[li])
            static_tok.copy_(first_tok)
            static_pos.fill_(actual_p)
            static_cur_seq.fill_(actual_p)
            static_seq_len.fill_(actual_p + 1)

        def _decode_direct_ultra(tok_ids: torch.Tensor, pos_ids: torch.Tensor) -> None:
            sp = _cur_stream_ptr()
            buf_h.copy_(model.model.embed_tokens(tok_ids))
            cos, sin = model.model.rotary_emb(buf_h, pos_ids)
            cos_h = cos.to(torch.float16).contiguous()
            sin_h = sin.to(torch.float16).contiguous()
            for li, ql in enumerate(q_layers):
                qkv_q, qkv_sc, qkv_b, mq, mk, mv, k_dim = ql["qkv"]
                hd = ql["head_dim"]
                rc = rmsnorm_fn(buf_h.data_ptr(), ql["in_nw"].data_ptr(), eps, buf_norm.data_ptr(), B, hidden_k, sp)
                if rc != 0:
                    raise RuntimeError(f"{profile} in_norm rc={rc}")
                rc = qkv_fn(
                    buf_norm.data_ptr(), None, eps,
                    qkv_q.data_ptr(), qkv_sc.data_ptr(), qkv_b.data_ptr() if qkv_b is not None else None,
                    buf_q.data_ptr(), buf_k.data_ptr(), buf_v.data_ptr(),
                    B, mq, mk, mv, k_dim, sp,
                )
                if rc != 0:
                    raise RuntimeError(f"{profile} qkv rc={rc}")
                rc = rope_fn(
                    buf_q.data_ptr(), buf_k.data_ptr(), cos_h.data_ptr(), sin_h.data_ptr(),
                    B, ql["hq"], ql["hkv"], hd, sp,
                )
                if rc != 0:
                    raise RuntimeError(f"{profile} rope rc={rc}")
                slab = slabs[li]
                slab.append_one(buf_k, buf_v, static_cur_seq, sp)
                ao = slab.attend(buf_q, ql["scale"], static_seq_len, window_sink, window_recent, sp)
                oq, osc, ob, om, ok = ql["o_proj"]
                rc = o_res_fn(
                    ao.data_ptr(), oq.data_ptr(), osc.data_ptr(),
                    ob.data_ptr() if ob is not None else None, buf_h.data_ptr(), B, om, ok, sp,
                )
                if rc != 0:
                    raise RuntimeError(f"{profile} o_proj_res rc={rc}")

                rc = rmsnorm_fn(buf_h.data_ptr(), ql["post_nw"].data_ptr(), eps, buf_norm.data_ptr(), B, hidden_k, sp)
                if rc != 0:
                    raise RuntimeError(f"{profile} post_norm rc={rc}")
                gq, gsc, uq, usc, im, ik = ql["swiglu"]
                rc = swiglu_fn(
                    buf_norm.data_ptr(), None, eps,
                    gq.data_ptr(), gsc.data_ptr(), uq.data_ptr(), usc.data_ptr(),
                    buf_inter.data_ptr(), B, im, ik, 1, sp,
                )
                if rc != 0:
                    raise RuntimeError(f"{profile} swiglu rc={rc}")
                dq, dsc, db, dm, dk = ql["down_proj"]
                rc = down_res_fn(
                    buf_inter.data_ptr(), dq.data_ptr(), dsc.data_ptr(),
                    db.data_ptr() if db is not None else None, buf_h.data_ptr(), B, dm, dk, sp,
                )
                if rc != 0:
                    raise RuntimeError(f"{profile} down_proj_res rc={rc}")

            rc = rmsnorm_fn(buf_h.data_ptr(), lm_pack["norm_w"].data_ptr(), eps, buf_norm.data_ptr(), B, lm_pack["k"], sp)
            if rc != 0:
                raise RuntimeError(f"{profile} final_norm rc={rc}")
            rc = lm_gemv_fn(
                buf_norm.data_ptr(), None, eps,
                lm_pack["q"].data_ptr(), lm_pack["sc"].data_ptr(),
                lm_pack["bias"].data_ptr() if lm_pack["bias"] is not None else None,
                static_logits.data_ptr(), B, lm_pack["m"], lm_pack["k"], sp,
            )
            if rc != 0:
                raise RuntimeError(f"{profile} lm_head rc={rc}")
            static_out_id.copy_(static_logits.argmax(dim=-1))

        s_cap = torch.cuda.Stream()
        s_cap.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s_cap), torch.no_grad():
            for _ in range(3):
                _decode_direct_ultra(static_tok, static_pos)
                static_pos.add_(1)
                static_cur_seq.add_(1)
                static_seq_len.add_(1)
        torch.cuda.current_stream().wait_stream(s_cap)
        _restore()
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g), torch.no_grad():
            _decode_direct_ultra(static_tok, static_pos)

        _restore()
        torch.cuda.reset_peak_memory_stats()
        gen_toks = [first_tok]
        logits_step0 = None
        torch.cuda.synchronize()
        ev0.record()
        for step in range(n_gen - 1):
            g.replay()
            if step == 0:
                logits_step0 = static_logits.float().clone()
            nxt = static_out_id.unsqueeze(1).clone()
            gen_toks.append(nxt)
            static_tok.copy_(nxt)
            static_pos.add_(1)
            static_cur_seq.add_(1)
            static_seq_len.add_(1)
        ev1.record()
        torch.cuda.synchronize()
        g_ms = ev0.elapsed_time(ev1)
        graph_tok_s = (B * (n_gen - 1)) / (g_ms * 1e-3)
        graph_vram_mb = torch.cuda.max_memory_allocated() / 1048576.0
        gen_seq = torch.cat(gen_toks, dim=1)
        agree_pct = round(100.0 * float((gen_seq == base_seq).float().mean().item()), 2)
        cos_l0 = round(float(F.cosine_similarity(base_logits0, logits_step0, dim=-1).mean().item()), 6)
    except Exception as exc:
        graph_err = f"{type(exc).__name__}: {exc}"
    finally:
        for li in range(len(layers)):
            layers[li].self_attn.forward = orig_attn[li]
        slabs.clear()
        torch.cuda.empty_cache()

    return {
        "model_id": model_id,
        "profile": profile,
        "B": B,
        "prompt_tokens": actual_p,
        "gen_tokens": n_gen - 1,
        "weight_ratio": weight_ratio,
        "kv_ratio": kv_ratio,
        "window_sink": window_sink,
        "window_recent": window_recent,
        "sdpa_tok_s": round(base_tok_s, 2),
        "ultra_graph_tok_s": round(graph_tok_s, 2) if graph_tok_s is not None else None,
        "speedup_vs_sdpa_x": round(graph_tok_s / base_tok_s, 3) if graph_tok_s else None,
        "sdpa_peak_vram_mb": round(base_vram_mb, 1),
        "ultra_peak_vram_mb": round(graph_vram_mb, 1) if graph_vram_mb is not None else None,
        "vram_saved_mb": round(base_vram_mb - graph_vram_mb, 1) if graph_vram_mb is not None else None,
        "first_step_logit_cosine": cos_l0,
        "greedy_token_agreement_pct": agree_pct,
        "graph_error": graph_err,
    }


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    lib = build_and_load_ultraspeed()

    model_id = "Qwen/Qwen2.5-0.5B-Instruct"
    model_path = os.environ.get("XENO_MODEL_PATH", model_id)
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float16).to(device).eval()

    prompt_text = (
        "Explain lossless KV cache compression, outward-rounded interval arithmetic, "
        "branch-and-bound pruning for attention, and speculative decoding with linear attention. "
    ) * 160
    prompt_ids_full = tok(prompt_text, return_tensors="pt").input_ids.to(device)

    configs = [(1, 512, 64), (1, 2048, 64), (1, 4096, 64)]
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    # Capture FP16 SDPA baselines once per config.
    baselines: Dict[Tuple[int, int, int], Tuple] = {}
    for B, P, n_gen in configs:
        actual_p = min(P, prompt_ids_full.shape[1])
        input_ids = prompt_ids_full[:, :actual_p].expand(B, -1).contiguous()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            out_p = model(input_ids=input_ids, use_cache=True)
            past = out_p.past_key_values
            tok0 = out_p.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            base_logits0 = None
            base_toks = [tok0]
            torch.cuda.synchronize()
            ev0.record()
            cur = tok0
            for d_step in range(n_gen - 1):
                o = model(input_ids=cur, past_key_values=past, use_cache=True)
                past = o.past_key_values
                if d_step == 0:
                    base_logits0 = o.logits[:, -1, :].float().clone()
                cur = o.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                base_toks.append(cur)
            ev1.record()
            torch.cuda.synchronize()
        base_ms = ev0.elapsed_time(ev1)
        base_tok_s = (B * (n_gen - 1)) / (base_ms * 1e-3)
        base_vram_mb = torch.cuda.max_memory_allocated() / 1048576.0
        base_seq = torch.cat(base_toks, dim=1)
        baselines[(B, P, n_gen)] = (actual_p, input_ids, base_tok_s, base_vram_mb, base_logits0, base_seq)
        del out_p, past
        torch.cuda.empty_cache()

    results: List[Dict] = []

    # Profiles 1 & 2: Q4-SPEAR (full KV, then O(1) sink=64/recent=512 window)
    q4_layers, q4_lm, q4_ratio = _pack_model_weights(model, 4, 4, 4, device)
    print(f"[q4] packed all layers + lm_head: weight_ratio={q4_ratio}")
    for profile, sink, recent in (("ultra_q4_full", 0, 0), ("ultra_q4_win576", 64, 512)):
        for cfg in configs:
            B, _, n_gen = cfg
            actual_p, input_ids, base_tok_s, base_vram_mb, base_logits0, base_seq = baselines[cfg]
            row = _run_profile_config(
                lib, model, model_id, profile, 4, 4, 4, sink, recent, q4_layers, q4_lm, q4_ratio,
                B, actual_p, n_gen, input_ids, base_tok_s, base_vram_mb, base_logits0, base_seq, device,
            )
            print(json.dumps(row))
            results.append(row)

    # Free Q4 weights cleanly before packing mixed/Q2 weights.
    del q4_layers, q4_lm
    gc.collect()
    torch.cuda.empty_cache()

    # Profile 3: Mixed-precision sweet spot (Q4 attn + Q4 lm_head + Q2 MLP, full KV)
    mix_layers, mix_lm, mix_ratio = _pack_model_weights(model, 4, 2, 4, device)
    print(f"[mix] packed Q4 attn/lm_head + Q2 MLP: weight_ratio={mix_ratio}")
    for cfg in configs:
        B, _, n_gen = cfg
        actual_p, input_ids, base_tok_s, base_vram_mb, base_logits0, base_seq = baselines[cfg]
        row = _run_profile_config(
            lib, model, model_id, "ultra_mix_q4attn_q2mlp", 4, 2, 4, 0, 0, mix_layers, mix_lm, mix_ratio,
            B, actual_p, n_gen, input_ids, base_tok_s, base_vram_mb, base_logits0, base_seq, device,
        )
        print(json.dumps(row))
        results.append(row)

    del mix_layers, mix_lm
    gc.collect()
    torch.cuda.empty_cache()

    # Profile 4: Q2-SPEAR speed ceiling (all weights Q2 + GQA Q4 KV win576)
    q2_layers, q2_lm, q2_ratio = _pack_model_weights(model, 2, 2, 2, device)
    print(f"[q2] packed all layers + lm_head: weight_ratio={q2_ratio}")
    for cfg in configs:
        B, _, n_gen = cfg
        actual_p, input_ids, base_tok_s, base_vram_mb, base_logits0, base_seq = baselines[cfg]
        row = _run_profile_config(
            lib, model, model_id, "ultra_q2_ceiling", 2, 2, 2, 64, 512, q2_layers, q2_lm, q2_ratio,
            B, actual_p, n_gen, input_ids, base_tok_s, base_vram_mb, base_logits0, base_seq, device,
        )
        print(json.dumps(row))
        results.append(row)

    payload = {
        "gpu": props.name,
        "compute_cap": f"{props.major}.{props.minor}",
        "torch": torch.__version__,
        "mode": "opt_in_ultraspeed_v2_turbo_0smem_shfl_lut_rope_resadd_single_norm_lmhead",
        "model_fp16_resident": True,
        "weight_ratio_q4": q4_ratio,
        "weight_ratio_mix_q4attn_q2mlp": mix_ratio,
        "weight_ratio_q2": q2_ratio,
        "e2e_results": results,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved: {OUT_JSON}")


if __name__ == "__main__":
    main()
