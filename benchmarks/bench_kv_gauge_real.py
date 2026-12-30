#!/usr/bin/env python3
"""Real-model validation & receipt generator for core/xeno_kv_gauge.h (MIT).

Compiles core/xeno_kv_gauge.h into a temporary shared library and validates
Pre-RoPE Gauge Unwind + Identity-A Value Centering + Block-64 FWHT across
strictly disjoint calibration and test splits on locally cached open models:
  - Qwen/Qwen2.5-0.5B-Instruct (24L, full RoPE, no QK-Norm, k_proj.bias=True)
  - LiquidAI/LFM2-350M (16L hybrid conv + 6 full-attn, QK-Norm=True)

Also runs an explicit negative-control check against BITBUCKET sign-free bits
(confirming centering degrades BITBUCKET) and writes a canonical JSON receipt
in docs/data/kv_gauge_receipt_2026_12_30.json.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = Path(__file__).resolve().parent.parent
OUT_JSON = REPO / "docs" / "data" / "kv_gauge_receipt_2026_12_30.json"

if os.name == "nt" and os.path.isdir(r"C:\ProgramData\mingw64\mingw64\bin"):
    os.add_dll_directory(r"C:\ProgramData\mingw64\mingw64\bin")

sys.path.insert(0, str(REPO))
from xeno_frontier.kv_cluster_loss import measure_sign_free_bits  # noqa: E402

C_WRAPPER = r"""
#include "xeno_kv_gauge.h"
#ifdef _WIN32
#define KVG_EXPORT __declspec(dllexport)
#else
#define KVG_EXPORT
#endif

KVG_EXPORT int kvg_roundtrip(
    const float *in, const float *mu, float *out,
    uint32_t n_rows, uint32_t head_dim, int codec_id,
    uint32_t rot_block, uint64_t rot_seed, int restore_mu
) {
    return xeno_kv_gauge_quant_dequant_f32(
        in, mu, out, n_rows, head_dim, codec_id, rot_block, rot_seed, restore_mu
    );
}
"""

CODECS = {
    "fp16": 0,
    "q4_spear": 1,
    "q3_gauss": 2,
    "q2_spear": 3,
    "q2_spear_lsq": 4,
    "q2_h8": 5,
}

CALIB_TEXT = (
    "During the early twentieth century, maritime engineers redesigned transatlantic hull plates "
    "to balance tensile stiffness against riveted shear fatigue across variable sea swells. "
    "Archive ledgers from Southampton and Cherbourg record barometric pressure readings, boiler "
    "coal consumption per nautical mile, and steering servo corrections logged every four hours. "
    "def compute_moving_average(samples, window):\n"
    "    acc = 0.0\n"
    "    out = []\n"
    "    for i, x in enumerate(samples):\n"
    "        acc += x\n"
    "        if i >= window:\n"
    "            acc -= samples[i - window]\n"
    "        if i >= window - 1:\n"
    "            out.append(acc / window)\n"
    "    return out\n"
    '{"station": "north-buoy-14", "wind_kt": 22.4, "wave_m": 3.1, "salinity_psu": 34.8, "ok": true}\n'
    "In agricultural economics, crop rotation schedules interact with soil nitrogen replenishment "
    "and seasonal rainfall variance. Comparing municipal grain reserves over thirty-year windows "
    "shows how canal networks dampened local price spikes after delayed spring harvests. "
    "Botanists cataloging alpine meadows observed shifts in flowering phenology linked to snowpack "
    "melt dates, insect pollinator arrivals, and nocturnal radiative cooling at high elevation. "
    "class RingBuffer:\n"
    "    def __init__(self, cap):\n"
    "        self.buf = [None] * cap\n"
    "        self.head = 0\n"
    "    def push(self, val):\n"
    "        self.buf[self.head % len(self.buf)] = val\n"
    "        self.head += 1\n"
    "Acoustic surveys inside limestone caverns demonstrate how reverberation decay times vary "
    "sharply between wet stalactite galleries and dry sandstone chambers at frequencies above 2 kHz. "
)

TEST_TEXT = (
    "In statistical mechanics, the partition function encodes how probabilities distribute across "
    "high-dimensional energy landscapes at thermal equilibrium. An autoregressive transformer caches "
    "key and value tensors for every previously processed token, so long-context serving becomes "
    "dominated by memory footprint and DRAM bandwidth rather than raw arithmetic throughput. "
    "Empirical studies reveal that attention heads exhibit sharply different geometric roles: some "
    "heads behave as positional routers driven by rotary phase offsets, while others aggregate "
    "semantic entities across hundreds of tokens. Exact pruning methods maintain certified upper and "
    "lower bounds on every page of cached vectors, skipping regions that cannot alter softmax mass "
    "beyond a tolerance threshold. Meanwhile, lossy low-bit codecs rely on orthogonal Walsh-Hadamard "
    "rotations to disperse coordinate outliers into nearly isotropic Gaussian distributions before "
    "projecting onto scalar Lloyd-Max levels or high-dimensional spherical lattices such as E8.\n"
    "def dijkstra_shortest_path(adj, src):\n"
    "    import heapq\n"
    "    dist = {src: 0.0}\n"
    "    pq = [(0.0, src)]\n"
    "    while pq:\n"
    "        d, u = heapq.heappop(pq)\n"
    "        if d > dist.get(u, float('inf')):\n"
    "            continue\n"
    "        for v, w in adj.get(u, []):\n"
    "            nd = d + w\n"
    "            if nd < dist.get(v, float('inf')):\n"
    "                dist[v] = nd\n"
    "                heapq.heappush(pq, (nd, v))\n"
    "    return dist\n"
    '{"audit_id": "XENO-9402", "checks": 3953, "failures": 0, "codec": "Q2-H8", "bpe": 2.25}\n'
    "Historical telegraph networks compressed commercial dispatches using compact frequency tables "
    "decades before Shannon formalized source coding entropy in 1948. When evaluating any compression "
    "claim on real neural networks, independent held-out perplexity, verbatim retrieval accuracy, and "
    "exact arithmetic sensitivity must be reported alongside memory reductions and negative controls. "
    "A single misleading cosine similarity metric can mask catastrophic compounding error across "
    "twenty-four sequential transformer blocks.\n"
)

NEEDLES = [
    ("REACTOR_VALVE_CODE", "73914"),
    ("BACKUP_PORT_NUM", "41827"),
    ("GLACIER_CORE_ID", "85206"),
    ("OPTICAL_CALIB_KEY", "29463"),
    ("SATCOM_BEACON_PIN", "60751"),
]


def _build_lib(tmp_dir: Path) -> ctypes.CDLL:
    src = tmp_dir / "kvg_wrap.c"
    ext = ".dll" if os.name == "nt" else ".so"
    lib_path = tmp_dir / f"libkvg_wrap{ext}"
    src.write_text(C_WRAPPER, encoding="utf-8")
    cmd = [
        "gcc", "-O3", "-march=native", "-ffp-contract=off",
        "-shared", "-Wall", "-Wextra", "-Werror", "-std=c99", "-DNDEBUG",
        f"-I{REPO / 'core'}", str(src), "-o", str(lib_path), "-lm",
    ]
    if os.name != "nt":
        cmd.insert(1, "-fPIC")
    subprocess.check_call(cmd)
    lib = ctypes.CDLL(str(lib_path))
    lib.kvg_roundtrip.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int,
        ctypes.c_uint32, ctypes.c_uint64, ctypes.c_int,
    ]
    lib.kvg_roundtrip.restype = ctypes.c_int
    return lib


def _rt(lib, arr: np.ndarray, mu: np.ndarray | None, cid: int, rot_b: int, seed: int, restore_mu: int) -> np.ndarray:
    a = np.ascontiguousarray(arr, dtype=np.float32)
    out = np.empty_like(a)
    mu_ptr = None
    if mu is not None:
        mc = np.ascontiguousarray(mu, dtype=np.float32)
        mu_ptr = mc.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    rc = lib.kvg_roundtrip(
        a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        mu_ptr,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        a.shape[0], a.shape[1], cid, rot_b, seed, restore_mu,
    )
    if rc != 0:
        raise RuntimeError(f"kvg_roundtrip failed rc={rc}")
    return out


def _sqnr(ref: np.ndarray, rec: np.ndarray) -> float:
    r = ref.astype(np.float64)
    e = r - rec.astype(np.float64)
    return float(10.0 * math.log10(np.sum(r * r) / max(np.sum(e * e), 1e-30)))


def _rot_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return (x * cos) + (_rot_half(x) * sin)


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    b, h, t, d = x.shape
    return x[:, :, None, :, :].expand(b, h, n_rep, t, d).reshape(b, h * n_rep, t, d)


def _qk_norm(mod, q, k):
    qn = getattr(mod, "q_norm", None) or getattr(mod, "q_layernorm", None)
    kn = getattr(mod, "k_norm", None) or getattr(mod, "k_layernorm", None)
    if qn is not None:
        q = qn(q)
    if kn is not None:
        k = kn(k)
    return q, k


def _attn_list(model):
    return [
        (i, layer.self_attn)
        for i, layer in enumerate(model.model.layers)
        if getattr(layer, "self_attn", None) is not None
        and all(hasattr(layer.self_attn, a) for a in ("q_proj", "k_proj", "v_proj"))
    ]


def _rope_cs(model, seq_len: int):
    pos = torch.arange(seq_len).unsqueeze(0)
    dummy = torch.zeros((1, seq_len, model.config.hidden_size), dtype=torch.float32)
    cos, sin = model.model.rotary_emb(dummy, pos)
    return cos.float(), sin.float()


def _capture(model, attns, ids):
    cos, sin = _rope_cs(model, ids.shape[1])
    cos_b, sin_b = cos.unsqueeze(1), sin.unsqueeze(1)
    cap = {}
    hs = []
    for li, mod in attns:
        def make_h(layer_i):
            def hook(m, args, kwargs):
                h = kwargs.get("hidden_states", args[0] if args else None).detach().float()
                b, t, _ = h.shape
                nq, nkv = m.config.num_attention_heads, m.config.num_key_value_heads
                q, k, v = m.q_proj(h), m.k_proj(h), m.v_proj(h)
                hd = q.shape[-1] // nq
                q = q.view(b, t, nq, hd).transpose(1, 2)
                k = k.view(b, t, nkv, hd).transpose(1, 2)
                v = v.view(b, t, nkv, hd).transpose(1, 2)
                q, k = _qk_norm(m, q, k)
                cap[layer_i] = {
                    "k_pre": k[0].numpy(),
                    "k_post": _apply_rope(k, cos_b[:, :, :t, :], sin_b[:, :, :t, :])[0].numpy(),
                    "v": v[0].numpy(),
                }
            return hook
        hs.append(mod.register_forward_pre_hook(make_h(li), with_kwargs=True))
    with torch.no_grad():
        _ = model(ids, use_cache=False)
    for hh in hs:
        hh.remove()
    return cap, cos[0].numpy(), sin[0].numpy()


def _eval_model(lib, model_id: str) -> dict:
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, local_files_only=True, dtype=torch.float32)
    model.eval()
    attns = _attn_list(model)

    calib_ids = tok(CALIB_TEXT, return_tensors="pt")["input_ids"]
    test_ids = tok(TEST_TEXT, return_tensors="pt")["input_ids"]

    filler = (
        "Telemetry status nominal across cooling loops, optical relays, and pressure transducers. "
        "Scheduled checksum verification completed with zero framing errors reported on bus channel. "
    )
    prefix = "Read the following system log carefully and memorize every RECORD entry.\n"
    for i, (k, v) in enumerate(NEEDLES):
        prefix += (filler * 3) + f"\n[RECORD #{i + 1}] {k} = {v}\n"
    prefix += (filler * 2) + "\nAnswer with the exact numeric value for each key:\n"
    target = "".join(f"{k} = {v}\n" for k, v in NEEDLES)
    pref_len = tok(prefix, return_tensors="pt")["input_ids"].shape[1]
    ndl_ids = tok(prefix + target, return_tensors="pt")["input_ids"]

    cap_cal, _, _ = _capture(model, attns, calib_ids)
    cap_tst, cos_t, sin_t = _capture(model, attns, test_ids)
    cos_n, sin_n = _rope_cs(model, ndl_ids.shape[1])
    cos_n, sin_n = cos_n[0].numpy(), sin_n[0].numpy()

    means = {
        li: {
            "mu_kp": d["k_pre"].mean(axis=1).astype(np.float32),
            "mu_kpo": d["k_post"].mean(axis=1).astype(np.float32),
            "mu_v": d["v"].mean(axis=1).astype(np.float32),
        }
        for li, d in cap_cal.items()
    }

    sfb_raw, sfb_ctr = [], []
    for li, d in cap_tst.items():
        for kv in range(d["k_post"].shape[0]):
            sfb_raw.append(measure_sign_free_bits(d["k_post"][kv])["avg_free_bits_chunk"])
            sfb_ctr.append(measure_sign_free_bits(d["k_pre"][kv] - means[li]["mu_kp"][kv])["avg_free_bits_chunk"])

    with torch.no_grad():
        ref_logits = model(test_ids, use_cache=False).logits.float()
        ref_nll = F.cross_entropy(ref_logits[:, :-1].reshape(-1, ref_logits.size(-1)), test_ids[:, 1:].reshape(-1)).item()
        ndl_ref_l = model(ndl_ids, use_cache=False).logits.float()[0]
    t_ids = ndl_ids[0, pref_len:]
    is_dig = torch.tensor([any(ch.isdigit() for ch in tok.decode([int(x)])) for x in t_ids], dtype=torch.bool)
    ref_dig_acc = float((ndl_ref_l[pref_len - 1 : -1].argmax(-1)[is_dig] == t_ids[is_dig]).float().mean().item() * 100.0)
    ref_ndl_nll = float(F.cross_entropy(ndl_ref_l[pref_len - 1 : -1], t_ids).item())

    seed = 0x58454E4F
    cfgs = [
        ("q4_spear_post_raw",       "q4_spear",     False, False, False),
        ("q4_spear_pre_mu_fw64",    "q4_spear",     True,  True,  True),
        ("q3_gauss_pre_mu_fw64",    "q3_gauss",     True,  True,  True),
        ("q2_h8_post_raw",          "q2_h8",        False, False, False),
        ("q2_h8_post_fw64_nomu",    "q2_h8",        False, False, True),
        ("q2_h8_pre_mu_fw64",       "q2_h8",        True,  True,  True),
        ("q2_spear_lsq_pre_mu_fw64","q2_spear_lsq", True,  True,  True),
    ]

    results = []
    for name, cname, use_pre, use_mu, use_fw in cfgs:
        cid = CODECS[cname]
        k_snrs, v_snrs = [], []
        for li, d in cap_tst.items():
            for kv in range(d["k_pre"].shape[0]):
                ks = d["k_pre"][kv] if use_pre else d["k_post"][kv]
                mk = (means[li]["mu_kp"][kv] if use_pre else means[li]["mu_kpo"][kv]) if use_mu else None
                mv = means[li]["mu_v"][kv] if use_mu else None
                hd = ks.shape[-1]
                kr = _rt(lib, ks, mk, cid, hd if use_fw else 0, seed, 1)
                vr = _rt(lib, d["v"][kv], mv, cid, hd if use_fw else 0, seed, 1)
                k_snrs.append(_sqnr(ks, kr))
                v_snrs.append(_sqnr(d["v"][kv], vr))

        def run_with_patch(ids, cos_np, sin_np):
            origs = {}
            for li, mod in attns:
                origs[li] = mod.forward
                def make_f(layer_i, m):
                    def fwd(hidden_states, position_embeddings=None, **kwargs):
                        b, t, _ = hidden_states.shape
                        nq, nkv = m.config.num_attention_heads, m.config.num_key_value_heads
                        q, k, v = m.q_proj(hidden_states), m.k_proj(hidden_states), m.v_proj(hidden_states)
                        hd = q.shape[-1] // nq
                        q = q.view(b, t, nq, hd).transpose(1, 2)
                        k = k.view(b, t, nkv, hd).transpose(1, 2)
                        v = v.view(b, t, nkv, hd).transpose(1, 2)
                        q, k = _qk_norm(m, q, k)
                        if position_embeddings is not None:
                            ct, st = position_embeddings[0].unsqueeze(1).float(), position_embeddings[1].unsqueeze(1).float()
                        else:
                            ct = torch.from_numpy(cos_np[:t]).float()[None, None]
                            st = torch.from_numpy(sin_np[:t]).float()[None, None]
                        qf, kf, vf = q.float(), k.float(), v.float()
                        qr = _apply_rope(qf, ct, st)
                        kpo = _apply_rope(kf, ct, st)
                        rb = hd if use_fw else 0
                        kl, vl = [], []
                        for kv_i in range(nkv):
                            if use_pre:
                                mk = means[layer_i]["mu_kp"][kv_i] if use_mu else None
                                kr = _rt(lib, kf[0, kv_i].numpy(), mk, cid, rb, seed, 1)
                                kl.append(_apply_rope(torch.from_numpy(kr)[None, None], ct, st)[0, 0])
                            else:
                                mk = means[layer_i]["mu_kpo"][kv_i] if use_mu else None
                                kr = _rt(lib, kpo[0, kv_i].numpy(), mk, cid, rb, seed, 1)
                                kl.append(torch.from_numpy(kr))
                            mv = means[layer_i]["mu_v"][kv_i] if use_mu else None
                            vr = _rt(lib, vf[0, kv_i].numpy(), mv, cid, rb, seed, 0)
                            vl.append(torch.from_numpy(vr))
                        k_rep = _repeat_kv(torch.stack(kl, 0).unsqueeze(0), nq // nkv)
                        v_rep = _repeat_kv(torch.stack(vl, 0).unsqueeze(0), nq // nkv)
                        sc = torch.matmul(qr, k_rep.transpose(-2, -1)) * (1.0 / math.sqrt(hd))
                        mask = torch.triu(torch.ones((t, t), dtype=torch.bool), diagonal=1)
                        out = torch.matmul(F.softmax(sc.masked_fill(mask[None, None], float("-inf")), -1), v_rep)
                        if use_mu:
                            mv_t = torch.from_numpy(means[layer_i]["mu_v"]).unsqueeze(0).unsqueeze(2)
                            out = out + _repeat_kv(mv_t, nq // nkv)
                        out = out.transpose(1, 2).contiguous().view(b, t, nq * hd).to(hidden_states.dtype)
                        proj = m.o_proj if hasattr(m, "o_proj") else m.out_proj
                        return proj(out), None
                    return fwd
                mod.forward = make_f(li, mod)
            try:
                with torch.no_grad():
                    return model(ids, use_cache=False).logits.float()
            finally:
                for li, mod in attns:
                    mod.forward = origs[li]

        lg = run_with_patch(test_ids, cos_t, sin_t)
        nll = F.cross_entropy(lg[:, :-1].reshape(-1, lg.size(-1)), test_ids[:, 1:].reshape(-1)).item()
        top1 = float((ref_logits[:, :-1].argmax(-1) == lg[:, :-1].argmax(-1)).float().mean().item() * 100.0)
        nlg = run_with_patch(ndl_ids, cos_n, sin_n)[0]
        ndl_nll = float(F.cross_entropy(nlg[pref_len - 1 : -1], t_ids).item())
        dig_acc = float((nlg[pref_len - 1 : -1].argmax(-1)[is_dig] == t_ids[is_dig]).float().mean().item() * 100.0)

        results.append({
            "config": name,
            "k_sqnr_db": round(float(np.mean(k_snrs)), 3),
            "v_sqnr_db": round(float(np.mean(v_snrs)), 3),
            "ppl": round(math.exp(nll), 3),
            "top1_pct": round(top1, 2),
            "needle_nll": round(ndl_nll, 3),
            "needle_digit_acc_pct": round(dig_acc, 2),
        })

    m0 = attns[0][1]
    return {
        "model_id": model_id,
        "full_attn_layers": len(attns),
        "qk_norm": any(getattr(m0, a, None) is not None for a in ("q_norm", "q_layernorm")),
        "k_proj_bias": getattr(m0.k_proj, "bias", None) is not None,
        "tokens": {"calib": int(calib_ids.shape[1]), "test": int(test_ids.shape[1]), "needle": int(ndl_ids.shape[1]), "needle_digits": int(is_dig.sum().item())},
        "fp32_oracle": {"ppl": round(math.exp(ref_nll), 3), "needle_nll": round(ref_ndl_nll, 3), "needle_digit_acc_pct": round(ref_dig_acc, 2)},
        "bitbucket_negative_control_free_bits": {"raw": round(float(np.mean(sfb_raw)), 2), "pre_res_centered": round(float(np.mean(sfb_ctr)), 2)},
        "results": results,
    }


def main() -> None:
    t0 = time.perf_counter()
    td = Path(tempfile.mkdtemp(prefix="xeno_kvg_"))
    try:
        lib = _build_lib(td)
        models = [
            _eval_model(lib, "Qwen/Qwen2.5-0.5B-Instruct"),
            _eval_model(lib, "LiquidAI/LFM2-350M"),
        ]
    finally:
        # Windows keeps loaded DLLs locked until process exit; ignore cleanup errors.
        import shutil
        shutil.rmtree(td, ignore_errors=True)
    git_sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, text=True).strip()
    receipt = {
        "schema": "xeno.kv_gauge.v1",
        "date": "2026-12-30",
        "header": "core/xeno_kv_gauge.h",
        "git_base_sha": git_sha,
        "platform": platform.platform(),
        "wall_s": round(time.perf_counter() - t0, 2),
        "models": models,
    }
    raw = json.dumps(receipt, indent=2) + "\n"
    OUT_JSON.write_text(raw, encoding="utf-8")
    sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    print(f"Wrote {OUT_JSON} | sha256={sha}")
    for m in models:
        print(f"\n[{m['model_id']}] oracle PPL={m['fp32_oracle']['ppl']} | BITBUCKET raw={m['bitbucket_negative_control_free_bits']['raw']} -> ctr={m['bitbucket_negative_control_free_bits']['pre_res_centered']}")
        for r in m["results"]:
            print(f"  {r['config']:26s} | K={r['k_sqnr_db']:5.2f} V={r['v_sqnr_db']:5.2f} | PPL={r['ppl']:9.3f} Top1={r['top1_pct']:5.1f}% | Ndl={r['needle_nll']:5.3f} ({r['needle_digit_acc_pct']:5.1f}%)")


if __name__ == "__main__":
    main()
