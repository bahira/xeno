"""CPU bit-exact reference & static CUDA invariant checks for Qwen4 / DeepSeek-V4.1 kernels.

Pure Python + NumPy + xeno_py.zipkv (ZERO PyTorch dependency).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from xeno_py.zipkv import SplitZipBf16Codec

REPO_ROOT = Path(__file__).resolve().parent.parent
DN_CUDA = REPO_ROOT / "core" / "cuda" / "xeno_deltanet_cuda.cu"
MLA_CUDA = REPO_ROOT / "core" / "cuda" / "xeno_mla_zipkv_cuda.cu"


def _f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u32 = np.asarray(x, dtype=np.float32).view(np.uint32)
    return (u32 >> np.uint32(16)).astype(np.uint16)


def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    u32 = np.asarray(u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def _absorbed_mla_attention_ref(
    q_nope: np.ndarray,  # [Hq, d_c]
    q_pe: np.ndarray,    # [Hq, d_rope]
    c_kv: np.ndarray,    # [T, d_c]
    k_pe: np.ndarray,    # [T, d_rope]
    scale: float,
) -> np.ndarray:
    scores = (q_nope @ c_kv.T + q_pe @ k_pe.T) * scale
    scores = scores - np.max(scores, axis=1, keepdims=True)
    w = np.exp(scores)
    w = w / np.sum(w, axis=1, keepdims=True)
    return w @ c_kv


def _shared_latent_tiled_mla(
    q_nope: np.ndarray,
    q_pe: np.ndarray,
    c_kv: np.ndarray,
    k_pe: np.ndarray,
    scale: float,
    g_tile: int = 8,
    box_lo: np.ndarray | None = None,
    box_hi: np.ndarray | None = None,
    holder_cutoff: float = 0.0,
    page: int = 16,
) -> tuple[np.ndarray, int]:
    hq, d_c = q_nope.shape
    seq_len = c_kv.shape[0]
    out = np.zeros((hq, d_c), dtype=np.float32)
    pages_pruned = 0
    has_boxes = holder_cutoff > 0.0 and box_lo is not None and box_hi is not None

    for h0 in range(0, hq, g_tile):
        h1 = min(h0 + g_tile, hq)
        g = h1 - h0
        qn_t = q_nope[h0:h1]
        qp_t = q_pe[h0:h1]
        m_run = np.full(g, -1e30, dtype=np.float32)
        l_run = np.zeros(g, dtype=np.float32)
        o_acc = np.zeros((g, d_c), dtype=np.float32)

        for p_start in range(0, seq_len, page):
            p_end = min(p_start + page, seq_len)
            p_idx = p_start // page

            if has_boxes and (p_end - p_start == page) and np.all(l_run > 0.0):
                blo = box_lo[p_idx]
                bhi = box_hi[p_idx]
                blo_ck, bhi_ck = blo[:d_c], bhi[:d_c]
                blo_kp, bhi_kp = blo[d_c:], bhi[d_c:]
                ub_ck = np.sum(np.where(qn_t >= 0.0, bhi_ck, blo_ck) * qn_t, axis=1)
                ub_kp = np.sum(np.where(qp_t >= 0.0, bhi_kp, blo_kp) * qp_t, axis=1)
                ub = (ub_ck + ub_kp) * scale
                slack = np.abs(ub) * 1e-4 + 1e-5
                if np.all(ub + slack < m_run - holder_cutoff):
                    pages_pruned += 1
                    continue

            for t in range(p_start, p_end):
                ck = c_kv[t]
                kp = k_pe[t]
                sc = (qn_t @ ck + qp_t @ kp) * scale
                m_new = np.maximum(m_run, sc)
                alpha = np.where(l_run == 0.0, 0.0, np.exp(m_run - m_new))
                beta = np.exp(sc - m_new)
                l_run = l_run * alpha + beta
                o_acc = o_acc * alpha[:, None] + beta[:, None] * ck[None, :]
                m_run = m_new

        out[h0:h1] = o_acc / l_run[:, None]
    return out, pages_pruned


def test_mla_ckv_splitzip_bitexact_and_ratio() -> None:
    rng = np.random.default_rng(20261226)
    t_len, d_c, d_rope = 256, 512, 64
    ckv_f32 = rng.normal(0.0, 0.25, size=(t_len, d_c)).astype(np.float32)
    # Inject rare heavy-tail outliers matching real absorbed MLA latent activations.
    outlier_idx = rng.choice(t_len * d_c, size=24, replace=False)
    ckv_f32.reshape(-1)[outlier_idx] *= 64.0
    kpe_f32 = rng.normal(0.0, 0.25, size=(t_len, d_rope)).astype(np.float32)

    ckv_u16 = _f32_to_bf16_u16(ckv_f32)
    kpe_u16 = _f32_to_bf16_u16(kpe_f32)

    codec = SplitZipBf16Codec(ckv_u16)
    pkt = codec.encode(ckv_u16)
    dec_u16 = codec.decode(pkt)

    assert np.array_equal(dec_u16, ckv_u16)
    ckv_ratio = pkt.nbytes / ckv_u16.nbytes
    comb_ratio = (pkt.nbytes + kpe_u16.nbytes) / (ckv_u16.nbytes + kpe_u16.nbytes)
    assert ckv_ratio < 0.77, f"Unexpected c_KV ratio: {ckv_ratio:.5f}"
    assert comb_ratio < 0.80, f"Unexpected combined ratio: {comb_ratio:.5f}"


def test_mla_absorbed_attention_equivalence() -> None:
    rng = np.random.default_rng(42)
    hq, t_len, d_c, d_rope = 16, 256, 512, 64
    scale = float(1.0 / np.sqrt(d_c + d_rope))

    ckv_u16 = _f32_to_bf16_u16(rng.normal(0.0, 0.25, size=(t_len, d_c)).astype(np.float32))
    kpe_u16 = _f32_to_bf16_u16(rng.normal(0.0, 0.25, size=(t_len, d_rope)).astype(np.float32))
    codec = SplitZipBf16Codec(ckv_u16)
    ckv_dec = _bf16_u16_to_f32(codec.decode(codec.encode(ckv_u16)))
    ckv_ref = _bf16_u16_to_f32(ckv_u16)
    kpe_ref = _bf16_u16_to_f32(kpe_u16)

    q_nope = rng.normal(0.0, 1.0, size=(hq, d_c)).astype(np.float32)
    q_pe = rng.normal(0.0, 1.0, size=(hq, d_rope)).astype(np.float32)

    ref = _absorbed_mla_attention_ref(q_nope, q_pe, ckv_ref, kpe_ref, scale)
    ref_dec = _absorbed_mla_attention_ref(q_nope, q_pe, ckv_dec, kpe_ref, scale)
    assert float(np.max(np.abs(ref_dec - ref))) == 0.0

    tiled, pruned = _shared_latent_tiled_mla(q_nope, q_pe, ckv_dec, kpe_ref, scale, g_tile=8)
    assert pruned == 0
    assert float(np.max(np.abs(tiled - ref))) <= 1e-6


def test_mla_combined_page_box_soundness() -> None:
    rng = np.random.default_rng(7)
    n_q, t_len, d_c, d_rope, page = 64, 256, 512, 64, 16
    scale = float(1.0 / np.sqrt(d_c + d_rope))

    ckv = _bf16_u16_to_f32(_f32_to_bf16_u16(rng.normal(0.0, 0.3, size=(t_len, d_c)).astype(np.float32)))
    kpe = _bf16_u16_to_f32(_f32_to_bf16_u16(rng.normal(0.0, 0.3, size=(t_len, d_rope)).astype(np.float32)))
    # Inject strong positive/negative outliers across pages.
    ckv[0, :32] = 6.0
    ckv[35, 100:132] = -5.5
    kpe[120, :16] = 4.5

    comb = np.concatenate([ckv, kpe], axis=1)  # [T, 576]
    n_pages = t_len // page
    box_lo = comb.reshape(n_pages, page, d_c + d_rope).min(axis=1)
    box_hi = comb.reshape(n_pages, page, d_c + d_rope).max(axis=1)

    q_nope = rng.normal(0.0, 1.0, size=(n_q, d_c)).astype(np.float32)
    q_pe = rng.normal(0.0, 1.0, size=(n_q, d_rope)).astype(np.float32)
    q_comb = np.concatenate([q_nope, q_pe], axis=1)

    violations = 0
    for p in range(n_pages):
        ub_all = np.sum(np.where(q_comb >= 0.0, box_hi[p], box_lo[p]) * q_comb, axis=1)
        for t in range(p * page, (p + 1) * page):
            dots = q_comb.astype(np.float64) @ comb[t].astype(np.float64)
            violations += int(np.sum(dots > ub_all.astype(np.float64) + 1e-4))
    assert violations == 0

    ref = _absorbed_mla_attention_ref(q_nope, q_pe, ckv, kpe, scale)
    pruned_out, _ = _shared_latent_tiled_mla(
        q_nope, q_pe, ckv, kpe, scale, g_tile=8, box_lo=box_lo, box_hi=box_hi, holder_cutoff=14.0, page=page
    )
    assert float(np.max(np.abs(pruned_out - ref))) <= 1e-4


def test_new_cuda_kernels_invariants() -> None:
    expected = {
        DN_CUDA: [
            "xeno_cuda_deltanet_rmsnorm_1pw_f32",
            "xeno_cuda_deltanet_verify_chunk_f32",
            "xeno_cuda_deltanet_state_xor_u32",
            "xeno_cuda_deltanet_state_edit_f32",
        ],
        MLA_CUDA: [
            "xeno_cuda_mla_append_ckv_bf16",
            "xeno_cuda_mla_decode_ckv_bf16",
            "xeno_cuda_mla_attend_splitk_f32",
        ],
    }
    for path, entrypoints in expected.items():
        text = path.read_text(encoding="utf-8")
        assert "SPDX-License-Identifier: MIT" in text, f"Missing MIT SPDX in {path}"
        assert "verified_gb10_sm121" in text or "unverified_no_gpu" in text, f"Missing honest status tag in {path}"
        # Ban actual calls to cudaHostRegisterMapped (allow prohibition comment).
        code_lines = [
            ln for ln in text.splitlines()
            if not ln.lstrip().startswith(("*", "/*", "//"))
        ]
        assert not any("cudaHostRegisterMapped" in ln for ln in code_lines), (
            f"Forbidden cudaHostRegisterMapped usage in {path}"
        )
        assert "stream_ptr" in text, f"Missing explicit stream_ptr in {path}"
        assert text.count("{") == text.count("}"), f"Unbalanced braces in {path}"
        assert text.count("(") == text.count(")"), f"Unbalanced parens in {path}"
        for sym in entrypoints:
            assert f'extern "C" int {sym}(' in text, f"Missing entrypoint {sym} in {path}"
