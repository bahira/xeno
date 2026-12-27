#!/usr/bin/env python3
"""Opt-in MAX-SPEED E2E GPU benchmark: Qwen2.5-0.5B-Instruct (SuperSpear W4A16 +
fused SwiGLU + lossless ZipKV per_hq_vec + CUDA Graph) vs FP16 SDPA baseline.

Reports tok/s, peak VRAM saved, weight compression ratio, AND honest quality
metrics (first_step_logit_cosine, greedy_token_agreement_pct).
Does NOT touch the lossless default benchmark (bench_t4_tok_s_vs_baseline.py).
"""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import types
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "benchmarks"))

from bench_t4_tok_s_vs_baseline import (  # noqa: E402
    ZipKvGpuLayerSlab,
    _cur_stream_ptr,
    build_and_load_bridge,
)

MAXSPEED_SRC = REPO / "core" / "cuda" / "xeno_maxspeed_cuda.cu"
MAXSPEED_SO = Path("/tmp/libxeno_maxspeed_cuda.so")
OUT_JSON = Path("/tmp/t4_maxspeed_e2e.json")

C1 = 0.5
C3 = 0.5
GROUP_SIZE = 64


def build_and_load_maxspeed() -> ctypes.CDLL:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required to run bench_t4_maxspeed_e2e.py")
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
    lib.xeno_cuda_q4_spear_gemv_f16.argtypes = [vp, vp, vp, vp, vp, u32, u32, u32, vp]
    lib.xeno_cuda_q4_spear_gemv_f16.restype = ctypes.c_int
    lib.xeno_cuda_q4_spear_swiglu_gemv_f16.argtypes = [
        vp, vp, vp, vp, vp, vp, u32, u32, u32, ctypes.c_int, vp,
    ]
    lib.xeno_cuda_q4_spear_swiglu_gemv_f16.restype = ctypes.c_int
    return lib


def quantize_linear_spear_q4(w_f16: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Vectorized exact-level SuperSpear cubic 4-bit packing (G=64)."""
    m, k = w_f16.shape
    assert k % GROUP_SIZE == 0, f"K={k} must be multiple of {GROUP_SIZE}"
    dev = w_f16.device
    u_grid = torch.arange(16, device=dev, dtype=torch.float32) * (2.0 / 15.0) - 1.0
    levels = u_grid * (C1 + C3 * (u_grid * u_grid))  # [16]

    wg = w_f16.float().view(m, k // GROUP_SIZE, GROUP_SIZE)
    scales = wg.abs().amax(dim=-1)  # [m, G]
    inv = torch.where(scales > 1e-12, 1.0 / scales.clamp(min=1e-12), torch.zeros_like(scales))
    wn = (wg * inv.unsqueeze(-1)).clamp(-1.0, 1.0)
    # Process in row chunks to keep temporary VRAM bounded on T4/GB10.
    q_idx = torch.empty((m, k // 8), dtype=torch.int32, device=dev)
    shifts = torch.arange(8, device=dev, dtype=torch.int32) * 4
    row_chunk = 1024
    for r0 in range(0, m, row_chunk):
        r1 = min(r0 + row_chunk, m)
        sub = wn[r0:r1].reshape(r1 - r0, k)
        d = (sub.unsqueeze(-1) - levels).abs()
        nib = d.argmin(dim=-1).to(torch.int32).view(r1 - r0, k // 8, 8)
        q_idx[r0:r1] = (nib << shifts).sum(dim=-1, dtype=torch.int32)
    return q_idx.contiguous(), scales.to(torch.float16).contiguous()


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    lib_kv = build_and_load_bridge()
    lib_ms = build_and_load_maxspeed()

    model_id = "Qwen/Qwen2.5-0.5B-Instruct"
    model_path = os.environ.get("XENO_MODEL_PATH", model_id)
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float16).to(device).eval()

    prompt_text = (
        "Explain lossless KV cache compression, outward-rounded interval arithmetic, "
        "branch-and-bound pruning for attention, and speculative decoding with linear attention. "
    ) * 160
    prompt_ids_full = tok(prompt_text, return_tensors="pt").input_ids.to(device)

    # Quantize attention + MLP weights once to SuperSpear W4A16 (4.25 bits/w).
    q_layers: List[Dict[str, Tuple[torch.Tensor, ...]]] = []
    raw_w_bytes = 0
    q4_w_bytes = 0
    for layer in model.model.layers:
        d: Dict[str, Tuple[torch.Tensor, ...]] = {}
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mod = getattr(layer.self_attn, name)
            q4, sc = quantize_linear_spear_q4(mod.weight.data)
            bias = mod.bias.data.contiguous() if mod.bias is not None else None
            d[name] = (q4, sc, bias, mod.out_features, mod.in_features)
            raw_w_bytes += mod.weight.numel() * 2
            q4_w_bytes += q4.numel() * 4 + sc.numel() * 2
        g_mod, u_mod, dn_mod = layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj
        gq4, gsc = quantize_linear_spear_q4(g_mod.weight.data)
        uq4, usc = quantize_linear_spear_q4(u_mod.weight.data)
        dq4, dsc = quantize_linear_spear_q4(dn_mod.weight.data)
        d["swiglu"] = (gq4, gsc, uq4, usc, g_mod.out_features, g_mod.in_features)
        d["down_proj"] = (dq4, dsc, None, dn_mod.out_features, dn_mod.in_features)
        raw_w_bytes += (g_mod.weight.numel() + u_mod.weight.numel() + dn_mod.weight.numel()) * 2
        q4_w_bytes += (gq4.numel() + uq4.numel() + dq4.numel()) * 4 + (gsc.numel() + usc.numel() + dsc.numel()) * 2
        q_layers.append(d)

    weight_ratio = round(q4_w_bytes / max(raw_w_bytes, 1), 4)
    print(f"[q4] quantized {len(q_layers)} layers: {q4_w_bytes / 1e6:.2f} MB vs {raw_w_bytes / 1e6:.2f} MB ({weight_ratio}x)")

    def _run_q4_linear(x: torch.Tensor, spec: Tuple, stream_ptr: int) -> torch.Tensor:
        q4, sc, bias, m, k = spec
        bsz = x.shape[0]
        y = torch.empty((bsz, 1, m), dtype=torch.float16, device=x.device)
        rc = lib_ms.xeno_cuda_q4_spear_gemv_f16(
            x.contiguous().data_ptr(), q4.data_ptr(), sc.data_ptr(),
            bias.data_ptr() if bias is not None else None,
            y.data_ptr(), bsz, m, k, stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"xeno_cuda_q4_spear_gemv_f16 rc={rc}")
        return y

    configs = [(1, 512, 64), (1, 2048, 64), (1, 4096, 64), (8, 512, 48)]
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    results = []

    for B, P, n_gen in configs:
        actual_p = min(P, prompt_ids_full.shape[1])
        input_ids = prompt_ids_full[:, :actual_p].expand(B, -1).contiguous()
        max_seq = actual_p + n_gen + 16

        # Baseline FP16 SDPA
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
        del out_p, past
        torch.cuda.empty_cache()

        # Patch attention (ZipKV per_hq_vec + Q4 QKV/O) and MLP (fused Q4 SwiGLU + Q4 down)
        layers = model.model.layers
        slabs: Dict[int, ZipKvGpuLayerSlab] = {}
        orig_attn = {li: layers[li].self_attn.forward for li in range(len(layers))}
        orig_mlp = {li: layers[li].mlp.forward for li in range(len(layers))}
        cur_seq_dev_ref: List[torch.Tensor | None] = [None]
        num_splits = 32 if B == 1 else 16

        def _make_attn(li: int):
            ql = q_layers[li]
            def _fwd(self_attn, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
                bsz, q_len, _ = hidden_states.shape
                hshape = (bsz, q_len, -1, self_attn.head_dim)
                sp = _cur_stream_ptr()
                if q_len != 1:
                    q = self_attn.q_proj(hidden_states).view(hshape).transpose(1, 2)
                    k = self_attn.k_proj(hidden_states).view(hshape).transpose(1, 2)
                    v = self_attn.v_proj(hidden_states).view(hshape).transpose(1, 2)
                    cos, sin = position_embeddings
                    q, k = apply_rotary_pos_emb(q, k, cos, sin)
                    scale = getattr(self_attn, "scaling", self_attn.head_dim ** -0.5)
                    slab = ZipKvGpuLayerSlab(
                        lib_kv, bsz, q.shape[1], k.shape[1], max_seq, self_attn.head_dim,
                        hidden_states.device, num_splits=num_splits, with_boxes=False,
                    )
                    slab.reset_and_prefill(k, v)
                    slabs[li] = slab
                    k_exp = k.repeat_interleave(q.shape[1] // k.shape[1], dim=1)
                    v_exp = v.repeat_interleave(q.shape[1] // v.shape[1], dim=1)
                    ao = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True, scale=scale)
                    return self_attn.o_proj(ao.transpose(1, 2).reshape(bsz, q_len, -1).contiguous()), None
                q = _run_q4_linear(hidden_states, ql["q_proj"], sp).view(hshape).transpose(1, 2)
                k = _run_q4_linear(hidden_states, ql["k_proj"], sp).view(hshape).transpose(1, 2)
                v = _run_q4_linear(hidden_states, ql["v_proj"], sp).view(hshape).transpose(1, 2)
                cos, sin = position_embeddings
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
                scale = getattr(self_attn, "scaling", self_attn.head_dim ** -0.5)
                slab = slabs[li]
                slab.append_v2(k.to(torch.bfloat16), v.to(torch.bfloat16), cur_seq_dev=cur_seq_dev_ref[0], stream_ptr=sp)
                ao = slab.attend_auto(q, scale, cur_seq_dev=cur_seq_dev_ref[0], stream_ptr=sp)
                return _run_q4_linear(ao.transpose(1, 2).reshape(bsz, 1, -1), ql["o_proj"], sp), None
            return types.MethodType(_fwd, layers[li].self_attn)

        def _make_mlp(li: int):
            ql = q_layers[li]
            def _fwd(self_mlp, x):
                bsz, q_len, _ = x.shape
                if q_len != 1:
                    return orig_mlp[li](x)
                sp = _cur_stream_ptr()
                gq4, gsc, uq4, usc, m, k = ql["swiglu"]
                inter = torch.empty((bsz, 1, m), dtype=torch.float16, device=x.device)
                rc = lib_ms.xeno_cuda_q4_spear_swiglu_gemv_f16(
                    x.contiguous().data_ptr(), gq4.data_ptr(), gsc.data_ptr(),
                    uq4.data_ptr(), usc.data_ptr(), inter.data_ptr(), bsz, m, k, 1, sp,
                )
                if rc != 0:
                    raise RuntimeError(f"xeno_cuda_q4_spear_swiglu_gemv_f16 rc={rc}")
                return _run_q4_linear(inter, ql["down_proj"], sp)
            return types.MethodType(_fwd, layers[li].mlp)

        def _decode_direct(tok_ids: torch.Tensor, pos_ids: torch.Tensor) -> torch.Tensor:
            h = model.model.embed_tokens(tok_ids)
            pos_emb = model.model.rotary_emb(h, pos_ids)
            for layer in model.model.layers:
                h = layer(h, position_embeddings=pos_emb, attention_mask=None)
                if isinstance(h, tuple):
                    h = h[0]
            return model.model.norm(h)[:, -1, :].contiguous()

        for li in range(len(layers)):
            layers[li].self_attn.forward = _make_attn(li)
            layers[li].mlp.forward = _make_mlp(li)

        graph_tok_s = None
        graph_err = None
        graph_vram_mb = None
        cos_l0 = None
        agree_pct = None
        try:
            with torch.no_grad():
                pos_p = torch.arange(actual_p, device=device).unsqueeze(0).expand(B, -1)
                h_p = model.model(input_ids=input_ids, position_ids=pos_p, use_cache=False).last_hidden_state[:, -1, :].contiguous()
                first_logits = model.lm_head(h_p).float()
                first_tok = first_logits.argmax(dim=-1, keepdim=True)
            torch.cuda.synchronize()
            snap_kec = {li: s.k_ec.clone() for li, s in slabs.items()}
            snap_vec = {li: s.v_ec.clone() for li, s in slabs.items()}
            static_tok = first_tok.clone()
            static_pos = torch.full((B, 1), actual_p, dtype=torch.long, device=device)
            static_cur_seq = torch.full((1,), actual_p, dtype=torch.int32, device=device)
            static_out_id = torch.empty((B,), dtype=torch.int64, device=device)
            static_logits = torch.empty((B, model.config.vocab_size), dtype=torch.float16, device=device)
            cur_seq_dev_ref[0] = static_cur_seq

            def _restore():
                for li, s in slabs.items():
                    s.k_ec.copy_(snap_kec[li])
                    s.v_ec.copy_(snap_vec[li])
                static_tok.copy_(first_tok)
                static_pos.fill_(actual_p)
                static_cur_seq.fill_(actual_p)

            def _gstep():
                h_d = _decode_direct(static_tok, static_pos)
                static_logits.copy_(model.lm_head(h_d))
                static_out_id.copy_(static_logits.argmax(dim=-1))

            s_cap = torch.cuda.Stream()
            s_cap.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s_cap), torch.no_grad():
                for _ in range(3):
                    _gstep()
                    static_pos.add_(1)
                    static_cur_seq.add_(1)
            torch.cuda.current_stream().wait_stream(s_cap)
            _restore()
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g), torch.no_grad():
                _gstep()

            _restore()
            torch.cuda.reset_peak_memory_stats()
            gen_toks = [first_tok]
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
                layers[li].mlp.forward = orig_mlp[li]
            slabs.clear()
            torch.cuda.empty_cache()

        row = {
            "model_id": model_id,
            "B": B,
            "prompt_tokens": actual_p,
            "gen_tokens": n_gen - 1,
            "weight_ratio": weight_ratio,
            "sdpa_tok_s": round(base_tok_s, 2),
            "maxspeed_graph_tok_s": round(graph_tok_s, 2) if graph_tok_s is not None else None,
            "speedup_vs_sdpa_x": round(graph_tok_s / base_tok_s, 3) if graph_tok_s else None,
            "sdpa_peak_vram_mb": round(base_vram_mb, 1),
            "maxspeed_peak_vram_mb": round(graph_vram_mb, 1) if graph_vram_mb is not None else None,
            "vram_saved_mb": round(base_vram_mb - graph_vram_mb, 1) if graph_vram_mb is not None else None,
            "first_step_logit_cosine": cos_l0,
            "greedy_token_agreement_pct": agree_pct,
            "graph_error": graph_err,
        }
        print(json.dumps(row))
        results.append(row)

    payload = {
        "gpu": props.name,
        "compute_cap": f"{props.major}.{props.minor}",
        "torch": torch.__version__,
        "mode": "opt_in_maxspeed_w4a16_fused_swiglu_zipkv_graph",
        "weight_ratio": weight_ratio,
        "e2e_results": results,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved: {OUT_JSON}")


if __name__ == "__main__":
    main()
