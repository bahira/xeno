#!/usr/bin/env python3
"""
Real-Model PyTorch CPU Validation of TOP10 E9+E1 Synergy:
  Per-Head KV Spectral Rank Profiling (xeno_kv_profile_head_rank)
  + Adaptive INT4/INT8 Causal XPv4 Attention (xpv4_query_causal)
  on Qwen/Qwen2.5-0.5B-Instruct.

Measures across 4 causal KV regimes (same real prompt & 24 layers x 2 KV heads = 48 heads):
  1. Exact PyTorch FP32/BF16 attention baseline (PPL reference)
  2. Uniform XPv4 INT8 causal KV (native C99 libxeno_xpv4_codex)
  3. Adaptive XPv4 INT4/INT8 routed per head by xeno_kv_profile_head_rank
  4. Uniform XPv4 INT4 causal KV

Outputs: effective rank distribution, INT4/INT8 head split, theoretical 32K KV RAM,
         attention-output cosine, exact next-token PPL, Delta-PPL, and top-1 agreement.
"""
import argparse
import ctypes
import math
import os
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv


class Xpv4Thermo(ctypes.Structure):
    _fields_ = [
        ("argmax", ctypes.c_int),
        ("max_score", ctypes.c_float),
        ("log_z", ctypes.c_double),
        ("free_energy", ctypes.c_double),
        ("mean_energy", ctypes.c_double),
        ("entropy", ctypes.c_double),
        ("chunks_opened", ctypes.c_int),
        ("superpages_opened", ctypes.c_int),
        ("superpages_skipped", ctypes.c_int),
    ]


class XenoKvRankInfo(ctypes.Structure):
    _fields_ = [
        ("effective_rank", ctypes.c_double),
        ("entropy_bits", ctypes.c_double),
        ("recommended_bits", ctypes.c_int),
    ]


def load_xpv4_codex(repo_root: Path) -> ctypes.CDLL:
    candidates = [
        repo_root / "build" / "lib" / "libxeno_xpv4_codex.so",
        repo_root / "build" / "lib" / "xeno_xpv4_codex.dll",
    ]
    lib_path = next((p for p in candidates if p.exists()), None)
    if lib_path is None:
        raise FileNotFoundError("libxeno_xpv4_codex.so not found in build/lib/")
    lib = ctypes.CDLL(str(lib_path))
    vp = ctypes.c_void_p
    fp = ctypes.POINTER(ctypes.c_float)
    ci = ctypes.c_int
    cf = ctypes.c_float
    cd = ctypes.c_double

    lib.xpv4_create.argtypes = [fp, fp, ci, ci, ci]
    lib.xpv4_create.restype = vp
    lib.xpv4_destroy.argtypes = [vp]
    lib.xpv4_destroy.restype = None
    lib.xpv4_memory_bytes.argtypes = [vp]
    lib.xpv4_memory_bytes.restype = ctypes.c_size_t
    lib.xpv4_query_causal.argtypes = [
        vp, fp, ci, cf, ci, cf, fp, fp, fp, ctypes.POINTER(Xpv4Thermo)
    ]
    lib.xpv4_query_causal.restype = None

    lib.xeno_kv_profile_head_rank.argtypes = [
        fp, ci, ci, cd, ctypes.POINTER(XenoKvRankInfo)
    ]
    lib.xeno_kv_profile_head_rank.restype = ci
    return lib


EVAL_TEXT = (
    "In statistical mechanics, the partition function encodes how probabilities distribute across "
    "high-dimensional energy landscapes. When an autoregressive language model processes long "
    "documents, the key-value cache stores thousands of contextual representations per attention "
    "head. Empirical spectral analysis shows that different attention heads inhabit manifolds of "
    "sharply different intrinsic dimensionality: some heads act as low-rank positional or syntactic "
    "routers whose keys concentrate in a narrow subspace, whereas other heads track diverse semantic "
    "entities and require higher precision. By profiling each key head with single-pass Jacobi SVD "
    "covariance eigenvalues and computing Gaussian rate-distortion bit budgets, XENO routes low-rank "
    "heads to compact 4-bit causal storage while preserving 8-bit dynamic range for high-rank heads. "
    "Historical archives from the nineteenth century illustrate how telegraph operators compressed "
    "commercial dispatches using statistical codebooks long before Shannon formalized channel entropy "
    "in 1948. Modern hardware continues this tradition: SIMD instructions compute exact dual bounds "
    "over quantized vector chunks without decompressing unvisited memory regions, preserving causal "
    "attention semantics across every layer."
)


def compute_ppl(logits: torch.Tensor, input_ids: torch.Tensor, start_pos: int = 16) -> float:
    shift_logits = logits[0, start_pos:-1, :].float()
    shift_labels = input_ids[0, start_pos + 1 :].long()
    loss = F.cross_entropy(shift_logits, shift_labels)
    return float(torch.exp(loss).item())


def run_xpv4_mode(
    model,
    input_ids: torch.Tensor,
    lib: ctypes.CDLL,
    mode: str,
    head_bits_map: dict,
    ref_attn_outputs: dict,
    beta: float = 1.0,
    delta_cut: float = 16.0,
):
    """Run full-model forward replacing every Qwen2Attention with native C99 xpv4_query_causal."""
    n_layers = len(model.model.layers)
    n_q_heads = model.config.num_attention_heads
    n_kv_heads = model.config.num_key_value_heads
    n_rep = n_q_heads // n_kv_heads
    head_dim = model.config.hidden_size // n_q_heads

    orig_fwds = [layer.self_attn.forward for layer in model.model.layers]
    cos_sims = []
    total_index_bytes = 0
    chunks_opened = 0
    queries_done = 0

    def make_xpv4_fwd(layer_idx: int):
        def xpv4_fwd(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
            bsz, seq_len, _ = hidden_states.shape
            assert bsz == 1
            hidden_shape = (bsz, seq_len, -1, head_dim)
            q_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            k_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            v_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            cos, sin = position_embeddings
            q_states, k_states = apply_rotary_pos_emb(q_states, k_states, cos, sin)

            out_q = np.empty((n_q_heads, seq_len, head_dim), dtype=np.float32)
            q_np = np.ascontiguousarray(q_states[0].float().cpu().numpy(), dtype=np.float32)
            k_np = np.ascontiguousarray(k_states[0].float().cpu().numpy(), dtype=np.float32)
            v_np = np.ascontiguousarray(v_states[0].float().cpu().numpy(), dtype=np.float32)

            fp = ctypes.POINTER(ctypes.c_float)
            nonlocal total_index_bytes, chunks_opened, queries_done
            th = Xpv4Thermo()
            out_vec = np.empty(head_dim, dtype=np.float32)
            out_ptr = out_vec.ctypes.data_as(fp)

            for kvh in range(n_kv_heads):
                bits = 8 if mode == "int8" else (4 if mode == "int4" else head_bits_map[(layer_idx, kvh)])
                use_int4 = 1 if bits == 4 else 0
                K_h = np.ascontiguousarray(k_np[kvh])
                V_h = np.ascontiguousarray(v_np[kvh])
                idx = lib.xpv4_create(K_h.ctypes.data_as(fp), V_h.ctypes.data_as(fp), seq_len, head_dim, use_int4)
                total_index_bytes += int(lib.xpv4_memory_bytes(idx))

                for g in range(n_rep):
                    qh = kvh * n_rep + g
                    for t in range(seq_len):
                        q_ptr = q_np[qh, t].ctypes.data_as(fp)
                        lib.xpv4_query_causal(
                            idx, q_ptr, t, ctypes.c_float(beta), 1, ctypes.c_float(delta_cut),
                            K_h.ctypes.data_as(fp), V_h.ctypes.data_as(fp), out_ptr, ctypes.byref(th),
                        )
                        out_q[qh, t] = out_vec
                        chunks_opened += int(th.chunks_opened)
                        queries_done += 1

                lib.xpv4_destroy(idx)

            attn_tensor = torch.from_numpy(out_q).transpose(0, 1).contiguous().view(bsz, seq_len, -1)
            if layer_idx in ref_attn_outputs:
                ref = ref_attn_outputs[layer_idx].float().reshape(-1)
                cur = attn_tensor.float().reshape(-1)
                cos_sims.append(float(F.cosine_similarity(ref.unsqueeze(0), cur.unsqueeze(0)).item()))

            attn_tensor = attn_tensor.to(hidden_states.dtype)
            return self.o_proj(attn_tensor), None

        return xpv4_fwd

    try:
        for i, layer in enumerate(model.model.layers):
            layer.self_attn.forward = types.MethodType(make_xpv4_fwd(i), layer.self_attn)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model(input_ids, use_cache=False)
        elapsed = time.perf_counter() - t0
    finally:
        for layer, orig in zip(model.model.layers, orig_fwds):
            layer.self_attn.forward = orig

    return {
        "logits": out.logits.float(),
        "elapsed_s": elapsed,
        "mean_attn_cos": float(np.mean(cos_sims)),
        "min_attn_cos": float(np.min(cos_sims)),
        "index_bytes": total_index_bytes,
        "avg_chunks": chunks_opened / max(1, queries_done),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--seq-len", type=int, default=192)
    ap.add_argument("--target-mse", type=float, default=0.008)
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    lib = load_xpv4_codex(repo_root)

    print(f"Loading {args.model} (BF16 CPU)...")
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True
    ).eval()

    ids = tok(EVAL_TEXT, return_tensors="pt").input_ids[:, : args.seq_len]
    T = int(ids.shape[1])
    n_layers = len(model.model.layers)
    n_kv = model.config.num_key_value_heads
    n_q = model.config.num_attention_heads
    d = model.config.hidden_size // n_q
    print(f"Sequence T={T} tokens | layers={n_layers}, kv_heads={n_kv}, q_heads={n_q}, head_dim={d}")

    # 1. Exact baseline + capture post-RoPE K and baseline pre-o_proj attention outputs
    ref_attn = {}
    hooks = []

    def cap_pre_oproj(li):
        def h(mod, inp, out):
            ref_attn[li] = inp[0].detach().clone()
        return h

    for i, layer in enumerate(model.model.layers):
        hooks.append(layer.self_attn.o_proj.register_forward_hook(cap_pre_oproj(i)))

    t0 = time.perf_counter()
    with torch.no_grad():
        base_out = model(ids, use_cache=True)
    base_s = time.perf_counter() - t0
    for h in hooks:
        h.remove()

    base_logits = base_out.logits.float()
    base_ppl = compute_ppl(base_logits, ids)
    base_top1 = base_logits[0, 16:-1].argmax(dim=-1)

    # 2. Profile all 48 KV heads (Joint K & V via native C99 xeno_kv_profile_head_rank + Layer-0 sink guard)
    pkv = base_out.past_key_values
    head_bits_map = {}
    eff_ranks_k, eff_ranks_v = [], []
    rd_bits_k, rd_bits_v = [], []
    n_int4 = 0
    n_int8 = 0
    t_prof0 = time.perf_counter()
    fp = ctypes.POINTER(ctypes.c_float)
    for l in range(n_layers):
        k_l = pkv.layers[l].keys[0] if hasattr(pkv, "layers") else pkv[l][0][0]
        v_l = pkv.layers[l].values[0] if hasattr(pkv, "layers") else pkv[l][1][0]
        for kvh in range(n_kv):
            kh = np.ascontiguousarray(k_l[kvh].float().cpu().numpy(), dtype=np.float32)
            vh = np.ascontiguousarray(v_l[kvh].float().cpu().numpy(), dtype=np.float32)
            ik, iv = XenoKvRankInfo(), XenoKvRankInfo()
            assert lib.xeno_kv_profile_head_rank(kh.ctypes.data_as(fp), T, d, args.target_mse, ctypes.byref(ik)) == 0
            assert lib.xeno_kv_profile_head_rank(vh.ctypes.data_as(fp), T, d, args.target_mse, ctypes.byref(iv)) == 0
            # Both K and V must fit INT4 RD budget; protect Layer 0 (extreme sink anisotropy)
            rec = 8 if (l == 0 or ik.recommended_bits == 8 or iv.recommended_bits == 8) else 4
            head_bits_map[(l, kvh)] = rec
            eff_ranks_k.append(ik.effective_rank)
            eff_ranks_v.append(iv.effective_rank)
            rd_bits_k.append(ik.entropy_bits)
            rd_bits_v.append(iv.entropy_bits)
            if rec == 4:
                n_int4 += 1
            else:
                n_int8 += 1
    prof_ms = (time.perf_counter() - t_prof0) * 1e3

    n_heads_tot = n_layers * n_kv
    print(
        f"\n[Profiler] Joint K+V xeno_kv_profile_head_rank (target_mse={args.target_mse}) in {prof_ms:.2f} ms:"
        f"\n  K eff_rank min/mean/max = {min(eff_ranks_k):.2f} / {np.mean(eff_ranks_k):.2f} / {max(eff_ranks_k):.2f} (of {d})"
        f"\n  V eff_rank min/mean/max = {min(eff_ranks_v):.2f} / {np.mean(eff_ranks_v):.2f} / {max(eff_ranks_v):.2f} (of {d})"
        f"\n  K/V RD_bits mean        = {np.mean(rd_bits_k):.1f} / {np.mean(rd_bits_v):.1f}"
        f"\n  Split (Joint K&V + L0 guard): INT4={n_int4}/{n_heads_tot} ({100.0*n_int4/n_heads_tot:.1f}%) | INT8={n_int8}/{n_heads_tot}"
    )

    # Theoretical Tier-0 K+V payload bytes per token per layer (BF16 = 16b, INT8 = 8b, INT4 = 4b)
    bf16_32k_mib = (n_layers * n_kv * 2 * d * 2 * 32768) / (1024 * 1024)
    avg_bits_adapt = (n_int4 * 4.0 + n_int8 * 8.0) / n_heads_tot

    print(f"\nExact BF16 baseline: PPL={base_ppl:.4f} | 32K KV={bf16_32k_mib:.1f} MiB | time={base_s:.2f}s")
    print("-" * 104)
    print(f"{'Mode':<22} {'Tier0 32K MiB':>14} {'VS BF16':>8} {'PPL':>9} {'DeltaPPL':>10} {'LogitCos':>9} {'AttnCos':>9} {'Top1Agree':>10} {'Time(s)':>8}")
    print("-" * 104)

    results = {}
    for mode, label, bits_eff in [
        ("int8", "XPv4 Uniform INT8", 8.0),
        ("adaptive", "XPv4 Adaptive INT4/8", avg_bits_adapt),
        ("int4", "XPv4 Uniform INT4", 4.0),
    ]:
        r = run_xpv4_mode(model, ids, lib, mode, head_bits_map, ref_attn)
        ppl = compute_ppl(r["logits"], ids)
        dppl = ppl - base_ppl
        lcos = float(
            F.cosine_similarity(
                base_logits[0, 16:-1].reshape(1, -1), r["logits"][0, 16:-1].reshape(1, -1)
            ).item()
        )
        top1 = float((r["logits"][0, 16:-1].argmax(dim=-1) == base_top1).float().mean().item()) * 100.0
        kv_32k = bf16_32k_mib * (bits_eff / 16.0)
        print(
            f"{label:<22} {kv_32k:11.1f} MiB {100.0*bits_eff/16.0:6.1f}% {ppl:9.4f} {dppl:+10.4f} "
            f"{lcos:9.6f} {r['mean_attn_cos']:9.6f} {top1:9.2f}% {r['elapsed_s']:8.2f}"
        )
        results[mode] = (ppl, dppl, lcos, r["mean_attn_cos"], top1, kv_32k)

    # Sanity assertions
    assert results["int8"][2] > 0.995, "INT8 logit cosine regression"
    assert results["adaptive"][2] >= results["int4"][2] - 1e-4, "Adaptive should match or beat uniform INT4"
    print("\nPASS: Real Qwen2.5-0.5B-Instruct KV-Rank + Causal XPv4 routing verified.")


if __name__ == "__main__":
    main()
