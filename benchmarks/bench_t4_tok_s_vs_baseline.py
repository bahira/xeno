#!/usr/bin/env python3
"""Apples-to-apples Tesla T4 (sm_75) GPU benchmark:
  1. Direct GQA decode attention latency (us/layer):
     PyTorch FP16 SDPA baseline vs XENO ZipKV CUDA v2 (Split-K on compressed 12-bit KV).
  2. Real-model autoregressive decode throughput (tok/s) & KV VRAM:
     Qwen/Qwen2.5-0.5B-Instruct FP16 SDPA baseline vs XENO ZipKV CUDA v2 live cache.

Compiles benchmarks/xeno_zipkv_cuda_bridge.cu -> /tmp/libxeno_zipkv_cuda.so via nvcc.
Zero PyTorch C++ extension build overhead; runs directly on GPU tensor data_ptr().
"""

from __future__ import annotations

import ctypes
import inspect
import json
import math
import subprocess
import sys
import types
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
BRIDGE_SRC = REPO / "benchmarks" / "xeno_zipkv_cuda_bridge.cu"
BRIDGE_SO = Path("/tmp/libxeno_zipkv_cuda.so")
OUT_JSON = Path("/tmp/t4_tok_s_vs_baseline.json")


def build_and_load_bridge() -> ctypes.CDLL:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required to run bench_t4_tok_s_vs_baseline.py")
    cc_major, cc_minor = torch.cuda.get_device_capability(0)
    arch = f"sm_{cc_major}{cc_minor}"
    cmd = [
        "nvcc", "-O3", f"-arch={arch}", "--shared", "-Xcompiler", "-fPIC",
        "-I", str(REPO / "core" / "cuda"),
        str(BRIDGE_SRC), "-o", str(BRIDGE_SO),
    ]
    print(f"[build] {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(BRIDGE_SO))
    vp = ctypes.c_void_p
    u32 = ctypes.c_uint32
    lib.xeno_cuda_append_bf16_heads.argtypes = [
        vp, u32, u32, u32, u32, u32, vp, vp, vp, vp, vp, vp, u32,
    ]
    lib.xeno_cuda_append_bf16_heads.restype = ctypes.c_int
    lib.xeno_cuda_attend_gqa_splitk_f16.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
        u32, u32, u32, u32, u32, u32, u32, u32, ctypes.c_float,
        vp, vp, vp, vp,
    ]
    lib.xeno_cuda_attend_gqa_splitk_f16.restype = ctypes.c_int
    return lib


def calibrate_bf16_gpu(x_bf16: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Calibrate top-15 BF16 exponent codebook on GPU (returns e2c[256], c2e[16] uint8)."""
    u16 = x_bf16.contiguous().view(torch.uint16).reshape(-1)
    exps = ((u16 >> 7) & 0xFF).to(torch.int64)
    hist = torch.bincount(exps, minlength=256)
    top15 = torch.topk(hist, k=15).indices.to(torch.uint8)
    e2c = torch.full((256,), 15, dtype=torch.uint8, device=x_bf16.device)
    c2e = torch.zeros((16,), dtype=torch.uint8, device=x_bf16.device)
    codes = torch.arange(15, dtype=torch.uint8, device=x_bf16.device)
    e2c.scatter_(0, top15.to(torch.int64), codes)
    c2e[:15] = top15
    return e2c.contiguous(), c2e.contiguous()


class ZipKvGpuLayerSlab:
    """Lossless SplitZip-12b GPU KV slab for one transformer layer (B, Hkv, max_seq, D)."""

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
    ) -> None:
        self.lib = lib
        self.B = B
        self.Hq = Hq
        self.Hkv = Hkv
        self.BHkv = B * Hkv
        self.max_seq = max_seq
        self.D = head_dim
        self.device = device
        self.num_splits = num_splits
        self.esc_cap = max(256, (max_seq * head_dim) // esc_frac)
        self.cur_seq = 0

        self.k_codes = torch.empty((self.BHkv, max_seq, head_dim // 2), dtype=torch.uint8, device=device)
        self.k_sm = torch.empty((self.BHkv, max_seq, head_dim), dtype=torch.uint8, device=device)
        self.k_ep = torch.empty((self.BHkv, self.esc_cap), dtype=torch.uint32, device=device)
        self.k_ee = torch.empty((self.BHkv, self.esc_cap), dtype=torch.uint8, device=device)
        self.k_ec = torch.zeros((self.BHkv,), dtype=torch.uint32, device=device)

        self.v_codes = torch.empty((self.BHkv, max_seq, head_dim // 2), dtype=torch.uint8, device=device)
        self.v_sm = torch.empty((self.BHkv, max_seq, head_dim), dtype=torch.uint8, device=device)
        self.v_ep = torch.empty((self.BHkv, self.esc_cap), dtype=torch.uint32, device=device)
        self.v_ee = torch.empty((self.BHkv, self.esc_cap), dtype=torch.uint8, device=device)
        self.v_ec = torch.zeros((self.BHkv,), dtype=torch.uint32, device=device)

        self.k_e2c = torch.empty((256,), dtype=torch.uint8, device=device)
        self.k_c2e = torch.empty((16,), dtype=torch.uint8, device=device)
        self.v_e2c = torch.empty((256,), dtype=torch.uint8, device=device)
        self.v_c2e = torch.empty((16,), dtype=torch.uint8, device=device)

        # Shared small Split-K scratch buffers (reusable across layers).
        self.pm = torch.empty((B * Hq, num_splits), dtype=torch.float32, device=device)
        self.pl = torch.empty((B * Hq, num_splits), dtype=torch.float32, device=device)
        self.po = torch.empty((B * Hq, num_splits, head_dim), dtype=torch.float32, device=device)
        self.out_buf = torch.empty((B, Hq, 1, head_dim), dtype=torch.float16, device=device)

    def reset_and_prefill(self, k_f16: torch.Tensor, v_f16: torch.Tensor) -> None:
        """k_f16, v_f16: [B, Hkv, T, D]. Calibrates & packs into SplitZip-12b slabs."""
        k_bf16 = k_f16.to(torch.bfloat16).contiguous()
        v_bf16 = v_f16.to(torch.bfloat16).contiguous()
        self.k_e2c, self.k_c2e = calibrate_bf16_gpu(k_bf16)
        self.v_e2c, self.v_c2e = calibrate_bf16_gpu(v_bf16)
        self.k_ec.zero_()
        self.v_ec.zero_()
        self.cur_seq = 0
        self.append(k_bf16, v_bf16)

    def append(self, k_bf16: torch.Tensor, v_bf16: torch.Tensor) -> None:
        n_new = int(k_bf16.shape[2])
        k_u16 = k_bf16.contiguous().view(torch.uint16)
        v_u16 = v_bf16.contiguous().view(torch.uint16)
        rc1 = self.lib.xeno_cuda_append_bf16_heads(
            k_u16.data_ptr(), self.BHkv, n_new, self.cur_seq, self.max_seq, self.D,
            self.k_e2c.data_ptr(), self.k_codes.data_ptr(), self.k_sm.data_ptr(),
            self.k_ep.data_ptr(), self.k_ee.data_ptr(), self.k_ec.data_ptr(), self.esc_cap,
        )
        rc2 = self.lib.xeno_cuda_append_bf16_heads(
            v_u16.data_ptr(), self.BHkv, n_new, self.cur_seq, self.max_seq, self.D,
            self.v_e2c.data_ptr(), self.v_codes.data_ptr(), self.v_sm.data_ptr(),
            self.v_ep.data_ptr(), self.v_ee.data_ptr(), self.v_ec.data_ptr(), self.esc_cap,
        )
        if rc1 != 0 or rc2 != 0:
            raise RuntimeError(f"xeno_cuda_append_bf16_heads failed: rc1={rc1}, rc2={rc2}")
        self.cur_seq += n_new

    def attend_one(self, q_f16: torch.Tensor, scale: float) -> torch.Tensor:
        qc = q_f16.contiguous()
        rc = self.lib.xeno_cuda_attend_gqa_splitk_f16(
            qc.data_ptr(),
            self.k_codes.data_ptr(), self.k_sm.data_ptr(), self.k_ep.data_ptr(), self.k_ee.data_ptr(), self.k_ec.data_ptr(),
            self.v_codes.data_ptr(), self.v_sm.data_ptr(), self.v_ep.data_ptr(), self.v_ee.data_ptr(), self.v_ec.data_ptr(),
            self.k_c2e.data_ptr(), self.v_c2e.data_ptr(),
            self.B, self.Hq, self.Hkv, self.cur_seq, self.max_seq, self.D,
            self.esc_cap, self.num_splits, float(scale),
            self.pm.data_ptr(), self.pl.data_ptr(), self.po.data_ptr(), self.out_buf.data_ptr(),
        )
        if rc != 0:
            raise RuntimeError(f"xeno_cuda_attend_gqa_splitk_f16 failed: rc={rc}")
        return self.out_buf

    def used_kv_bytes(self) -> int:
        k_esc = int(self.k_ec.sum().item())
        v_esc = int(self.v_ec.sum().item())
        dense_per_seq = self.BHkv * self.cur_seq * (self.D + self.D // 2) * 2
        return dense_per_seq + (k_esc + v_esc) * 5


def _sdpa_gqa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    if k.shape[1] != q.shape[1]:
        g = q.shape[1] // k.shape[1]
        if "enable_gqa" in inspect.signature(F.scaled_dot_product_attention).parameters:
            return F.scaled_dot_product_attention(q, k, v, scale=scale, enable_gqa=True)
        k = k.repeat_interleave(g, dim=1)
        v = v.repeat_interleave(g, dim=1)
    return F.scaled_dot_product_attention(q, k, v, scale=scale)


def bench_attention_micro(lib: ctypes.CDLL) -> List[Dict]:
    device = torch.device("cuda")
    sdpa_has_gqa = "enable_gqa" in inspect.signature(F.scaled_dot_product_attention).parameters
    configs = [
        ("Qwen2.5-0.5B", 1, 14, 2, 64, 512, 16),
        ("Qwen2.5-0.5B", 1, 14, 2, 64, 4096, 32),
        ("Qwen2.5-0.5B", 8, 14, 2, 64, 2048, 16),
        ("Llama-8B-GQA", 1, 32, 8, 128, 4096, 32),
        ("Llama-8B-GQA", 1, 32, 8, 128, 8192, 32),
        ("Llama-8B-GQA", 4, 32, 8, 128, 4096, 16),
    ]
    results = []
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    warm, iters = 15, 80

    for label, B, Hq, Hkv, D, T, splits in configs:
        torch.manual_seed(42)
        q = torch.randn((B, Hq, 1, D), dtype=torch.float16, device=device)
        k = torch.randn((B, Hkv, T, D), dtype=torch.float16, device=device)
        v = torch.randn((B, Hkv, T, D), dtype=torch.float16, device=device)
        scale = 1.0 / math.sqrt(float(D))

        slab = ZipKvGpuLayerSlab(lib, B, Hq, Hkv, T, D, device, num_splits=splits)
        slab.reset_and_prefill(k, v)
        torch.cuda.synchronize()

        ref = _sdpa_gqa(q, k.to(torch.bfloat16).to(torch.float16), v.to(torch.bfloat16).to(torch.float16), scale)
        got = slab.attend_one(q, scale)
        torch.cuda.synchronize()
        max_err = float((got - ref).abs().max().item())

        for _ in range(warm):
            _ = _sdpa_gqa(q, k, v, scale)
        torch.cuda.synchronize()
        ev0.record()
        for _ in range(iters):
            _ = _sdpa_gqa(q, k, v, scale)
        ev1.record()
        torch.cuda.synchronize()
        sdpa_us = ev0.elapsed_time(ev1) * 1e3 / iters

        for _ in range(warm):
            _ = slab.attend_one(q, scale)
        torch.cuda.synchronize()
        ev0.record()
        for _ in range(iters):
            _ = slab.attend_one(q, scale)
        ev1.record()
        torch.cuda.synchronize()
        zipkv_us = ev0.elapsed_time(ev1) * 1e3 / iters

        raw_bytes = k.numel() * 2 + v.numel() * 2
        used_bytes = slab.used_kv_bytes()
        row = {
            "geom": label, "B": B, "Hq": Hq, "Hkv": Hkv, "D": D, "T": T, "splits": splits,
            "sdpa_has_enable_gqa": sdpa_has_gqa,
            "sdpa_us": round(sdpa_us, 2),
            "zipkv_splitk_us": round(zipkv_us, 2),
            "speedup_vs_sdpa_x": round(sdpa_us / zipkv_us, 3),
            "kv_ratio": round(used_bytes / raw_bytes, 4),
            "max_abs_err": round(max_err, 6),
        }
        results.append(row)
        print(
            f"[attn] {label:12s} B={B} T={T:4d} D={D:3d} | "
            f"SDPA={sdpa_us:7.2f} us | ZipKV={zipkv_us:7.2f} us | "
            f"x={sdpa_us/zipkv_us:.2f} | ratio={used_bytes/raw_bytes:.4f} | err={max_err:.2e}"
        )
        del slab, q, k, v, ref, got
        torch.cuda.empty_cache()
    return results


def bench_e2e_qwen_tok_s(lib: ctypes.CDLL) -> List[Dict]:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

    model_id = "Qwen/Qwen2.5-0.5B-Instruct"
    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16).to(device)
    model.eval()

    prompt_txt = (
        "Explain how lossless BF16 KV cache compression with FlashDecoding Split-K "
        "reduces GPU memory bandwidth pressure during long-context LLM decoding. "
    ) * 40
    results = []
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)

    for B, T_prompt, n_gen in [(1, 512, 64), (1, 2048, 64), (8, 512, 48)]:
        ids_1 = tok(prompt_txt, return_tensors="pt", truncation=True, max_length=T_prompt).input_ids
        input_ids = ids_1.repeat(B, 1).to(device)
        actual_prompt = int(input_ids.shape[1])
        max_seq = actual_prompt + n_gen + 8

        # --- Baseline: standard HF FP16 SDPA greedy decode ---
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            out_p = model(input_ids=input_ids, use_cache=True)
            past = out_p.past_key_values
            next_tok = out_p.logits[:, -1:, :].argmax(dim=-1)
            base_tokens = [next_tok]
            torch.cuda.synchronize()
            ev0.record()
            for step in range(n_gen - 1):
                out_d = model(input_ids=next_tok, past_key_values=past, use_cache=True)
                past = out_d.past_key_values
                next_tok = out_d.logits[:, -1:, :].argmax(dim=-1)
                base_tokens.append(next_tok)
            ev1.record()
            torch.cuda.synchronize()
        base_ms = ev0.elapsed_time(ev1)
        base_tok_s = (B * (n_gen - 1)) / (base_ms * 1e-3)
        base_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        base_seq = torch.cat(base_tokens, dim=1)
        del out_p, past
        torch.cuda.empty_cache()

        # --- XENO ZipKV CUDA v2 live decode path ---
        layers = model.model.layers
        slabs: Dict[int, ZipKvGpuLayerSlab] = {}
        orig_fwds: Dict[int, object] = {}
        num_splits = 32 if B == 1 else 16

        def _make_patched(layer_idx: int, orig_fn):
            def _fwd(
                self_attn,
                hidden_states,
                position_embeddings,
                attention_mask,
                cache=None,
                **kwargs,
            ):
                bsz, q_len, _ = hidden_states.shape
                if q_len != 1:
                    # Prefill: run standard attention, capture K/V directly into ZipKV slab.
                    hshape = (bsz, q_len, -1, self_attn.head_dim)
                    q = self_attn.q_proj(hidden_states).view(hshape).transpose(1, 2)
                    k = self_attn.k_proj(hidden_states).view(hshape).transpose(1, 2)
                    v = self_attn.v_proj(hidden_states).view(hshape).transpose(1, 2)
                    cos, sin = position_embeddings
                    q, k = apply_rotary_pos_emb(q, k, cos, sin)
                    slab = ZipKvGpuLayerSlab(
                        lib, bsz, q.shape[1], k.shape[1], max_seq, self_attn.head_dim,
                        hidden_states.device, num_splits=num_splits,
                    )
                    slab.reset_and_prefill(k, v)
                    slabs[layer_idx] = slab
                    k_exp = k.repeat_interleave(q.shape[1] // k.shape[1], dim=1)
                    v_exp = v.repeat_interleave(q.shape[1] // v.shape[1], dim=1)
                    ao = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True, scale=self_attn.scaling)
                    ao = ao.transpose(1, 2).reshape(bsz, q_len, -1).contiguous()
                    return self_attn.o_proj(ao), None

                # Decode step (q_len == 1): append token directly on GPU + Split-K on compressed KV!
                hshape = (bsz, 1, -1, self_attn.head_dim)
                q = self_attn.q_proj(hidden_states).view(hshape).transpose(1, 2)
                k = self_attn.k_proj(hidden_states).view(hshape).transpose(1, 2)
                v = self_attn.v_proj(hidden_states).view(hshape).transpose(1, 2)
                cos, sin = position_embeddings
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
                slab = slabs[layer_idx]
                slab.append(k.to(torch.bfloat16), v.to(torch.bfloat16))
                ao = slab.attend_one(q, self_attn.scaling)
                ao = ao.transpose(1, 2).reshape(bsz, 1, -1).contiguous()
                return self_attn.o_proj(ao), None

            return types.MethodType(_fwd, layers[layer_idx].self_attn)

        for li, layer in enumerate(layers):
            orig_fwds[li] = layer.self_attn.forward
            layer.self_attn.forward = _make_patched(li, orig_fwds[li])

        try:
            torch.cuda.reset_peak_memory_stats()
            with torch.no_grad():
                pos_p = torch.arange(actual_prompt, device=device).unsqueeze(0).expand(B, -1)
                out_p = model(input_ids=input_ids, position_ids=pos_p, use_cache=False)
                next_tok = out_p.logits[:, -1:, :].argmax(dim=-1)
                zip_tokens = [next_tok]
                torch.cuda.synchronize()
                ev0.record()
                for step in range(n_gen - 1):
                    pos_d = torch.full((B, 1), actual_prompt + step, dtype=torch.long, device=device)
                    out_d = model(input_ids=next_tok, position_ids=pos_d, use_cache=False)
                    next_tok = out_d.logits[:, -1:, :].argmax(dim=-1)
                    zip_tokens.append(next_tok)
                ev1.record()
                torch.cuda.synchronize()
            zip_ms = ev0.elapsed_time(ev1)
            zip_tok_s = (B * (n_gen - 1)) / (zip_ms * 1e-3)
            zip_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
            zip_seq = torch.cat(zip_tokens, dim=1)
            matched = int((zip_seq == base_seq).sum().item())
            total_gen = int(base_seq.numel())
            total_seq_len = actual_prompt + n_gen - 1
            raw_kv_bytes = len(layers) * 2 * B * model.config.num_key_value_heads * total_seq_len * (model.config.hidden_size // model.config.num_attention_heads) * 2
            used_kv_bytes = sum(s.used_kv_bytes() for s in slabs.values())
        finally:
            for li, fn in orig_fwds.items():
                layers[li].self_attn.forward = fn
            slabs.clear()
            torch.cuda.empty_cache()

        row = {
            "model_id": model_id,
            "B": B,
            "prompt_tokens": actual_prompt,
            "gen_tokens": n_gen - 1,
            "sdpa_tok_s": round(base_tok_s, 2),
            "zipkv_tok_s": round(zip_tok_s, 2),
            "speedup_vs_sdpa_x": round(zip_tok_s / base_tok_s, 3),
            "greedy_exact_match": f"{matched}/{total_gen}",
            "raw_fp16_kv_mb": round(raw_kv_bytes / (1024.0 * 1024.0), 2),
            "zipkv_used_kv_mb": round(used_kv_bytes / (1024.0 * 1024.0), 2),
            "kv_ratio": round(used_kv_bytes / raw_kv_bytes, 4),
            "sdpa_peak_vram_mb": round(base_vram_mb, 1),
            "zipkv_peak_vram_mb": round(zip_vram_mb, 1),
        }
        results.append(row)
        print(
            f"[e2e] {model_id} B={B} P={actual_prompt:4d} +{n_gen-1} | "
            f"SDPA={base_tok_s:6.2f} tok/s | ZipKV={zip_tok_s:6.2f} tok/s | "
            f"x={zip_tok_s/base_tok_s:.2f} | match={matched}/{total_gen} | "
            f"KV={used_kv_bytes/1048576:.2f}/{raw_kv_bytes/1048576:.2f} MB ({used_kv_bytes/raw_kv_bytes:.3f})"
        )
    return results


def main() -> None:
    lib = build_and_load_bridge()
    attn = bench_attention_micro(lib)
    e2e = bench_e2e_qwen_tok_s(lib)
    out = {
        "gpu": torch.cuda.get_device_name(0),
        "compute_cap": ".".join(str(x) for x in torch.cuda.get_device_capability(0)),
        "torch": torch.__version__,
        "attention_micro_vs_sdpa": attn,
        "e2e_qwen25_05b_tok_s_vs_sdpa": e2e,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved {OUT_JSON}")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
