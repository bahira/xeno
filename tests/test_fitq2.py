# SPDX-License-Identifier: Apache-2.0
"""Comprehensive FITQ 2.0 test suite (zero PyTorch required)."""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "xeno_py"))

from xeno_py import fitq2  # noqa: E402
from xeno_py.fitq2 import (  # noqa: E402
    ALIGN_V2,
    FITQ2_CODE_ORDER,
    FITQ2_CODES,
    SHARD_ALIGN_V2,
    ExactRecord,
    Fitq2FormatError,
    Fitq2Reader,
    Fitq2Writer,
    Int8RowRecord,
    PackedRecord,
    PackedRowRecord,
    Plain8Record,
    SignRecord,
    check_ring_pad_bits,
    decode_rings,
    decode_tiles,
    fitq2_forward_a8,
    heal_s_row_fitq2,
    inject_quantization_config,
    logical_weights_sha256_v2,
    matrix_to_input_major,
    pack_sign_bits,
    quantize_a8_blocks,
    quantize_linear_fitq2,
    quantize_row_table_fitq2,
    ring_word_counts,
    HotColdVocabPlan,
    compute_cauchy_schwarz_scales,
    block_ldlq_hessian_quantize,
    refit_svh_hessian,
    split_hot_cold_vocab,
    eval_hot_cold_vocab,
)
from xeno_py.pack_store import compute_weights_sha256_v2  # noqa: E402

SHORT_RINGS = (
    ("fq0p5", 64),
    ("fq0p75", 192),
    ("fq1", 160),
    ("fq5p5", 128),
)


def _deterministic_words(code_name: str, ring_vals: int) -> np.ndarray:
    ct = FITQ2_CODES[code_name]
    ns = ring_vals // ct.V
    wc, wf = ring_word_counts(ns, ct)
    words = []
    for i in range(wc + wf):
        h = hashlib.sha256(f"fitq20-golden:{code_name}:{ring_vals}:{i}".encode()).digest()
        words.append(int.from_bytes(h[:4], "little"))
    cpad = 32 * wc - ns * ct.kS_c
    if cpad > 0:
        words[wc - 1] &= (~((1 << cpad) - 1)) & 0xFFFFFFFF
    if ct.f_bits == 1 and (ns % 8) == 4:
        words[wc + wf - 1] &= 0x0F0F0F0F
    elif ct.f_bits == 3 and (ns % 8) == 4:
        words[wc + wf - 2] &= 0x3F3F3F3F
        words[wc + wf - 1] &= 0x3F3F3F3F
    return np.asarray(words, dtype=np.uint32)


def _compile_dll(tmp_path: Path) -> ctypes.CDLL:
    ext = ".dll" if sys.platform == "win32" else ".so"
    so = tmp_path / f"libxeno_fitq{ext}"
    cmd = [
        "gcc", "-O3", "-std=c99", "-shared",
        "-Wall", "-Wextra", "-Werror", "-ffp-contract=off",
        f"-I{ROOT / 'core'}",
        str(ROOT / "benchmarks" / "xeno_fitq_dll.c"),
        "-lm", "-o", str(so),
    ]
    if sys.platform != "win32":
        cmd.insert(5, "-fPIC")
    import platform
    if platform.machine().lower() in ("x86_64", "amd64"):
        cmd.insert(2, "-mavx2")
    subprocess.check_call(cmd)
    return ctypes.CDLL(str(so))


def test_zero_pytorch_import():
    code = (
        "import sys; "
        "sys.modules['torch'] = None; "
        f"sys.path.insert(0, {str(ROOT / 'xeno_py')!r}); "
        "import xeno_py, xeno_py.fitq2; "
        "assert sys.modules['torch'] is None, 'torch leaked on import'"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr or res.stdout


def test_normative_weights_sha256_v2_vector():
    unit_f32 = struct.unpack(">f", bytes.fromhex("3f40bff2"))[0]
    tsha = {
        "L0.in.q": "11" * 32,
        "model.layers.0.self_attn.q_proj.weight": "22" * 32,
    }
    single_tensors = {
        "L0.in.q": {
            "block": 16, "kind": "signs", "layer": 0, "n": 16,
            "parts": {"bits": "L0.in.q.signs"}, "role": "signs", "shape": [16], "shard": 0,
        },
        "model.layers.0.self_attn.q_proj.weight": {
            "code": "fq0p5", "effort": "1x", "kind": "packed", "layer": 0,
            "parts": {
                "s_row": "model.layers.0.self_attn.q_proj.weight.s_row",
                "streams": "model.layers.0.self_attn.q_proj.weight.streams",
            },
            "role": "attn", "rot_in": 16, "rot_out": 1, "shape": [16, 16],
            "sign_in": "L0.in.q", "tile_order": "input_major", "unit": unit_f32, "shard": 0,
        },
    }
    sharded_tensors = {k: dict(v, shard=idx) for idx, (k, v) in enumerate(sorted(single_tensors.items()))}
    want = "a8b63ca070f293f2b25ca6b06b44407eb517d11efd519e218ae1449a9db55f57"
    assert logical_weights_sha256_v2(tsha, single_tensors) == want
    assert logical_weights_sha256_v2(tsha, sharded_tensors) == want
    assert compute_weights_sha256_v2(tsha, single_tensors) == want
    assert compute_weights_sha256_v2(tsha, sharded_tensors) == want


def test_python_vs_c99_19_vectors_and_signed_i8(tmp_path: Path):
    lib = _compile_dll(tmp_path)
    lib.xeno_fitq2_decode_ring_ref.argtypes = [
        ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_int, ctypes.POINTER(ctypes.c_uint8)
    ]
    lib.xeno_fitq2_decode_ring_ref.restype = ctypes.c_int
    lib.xeno_fitq2_decode_tiles_avx2.argtypes = [
        ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_int, ctypes.POINTER(ctypes.c_uint8)
    ]
    lib.xeno_fitq2_decode_tiles_avx2.restype = ctypes.c_int

    cases = [(c, 256) for c in FITQ2_CODE_ORDER] + list(SHORT_RINGS)
    for cname, rvals in cases:
        words = _deterministic_words(cname, rvals)
        ct = FITQ2_CODES[cname]
        assert check_ring_pad_bits(words, rvals, ct)
        q_py = decode_rings(words[None, :], rvals, ct)[0]
        q_c = np.zeros(rvals, dtype=np.uint8)
        rc = lib.xeno_fitq2_decode_ring_ref(
            cname.encode("ascii"),
            words.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            rvals,
            q_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        assert rc == 0
        assert np.array_equal(q_py, q_c), f"mismatch on {cname}/{rvals}"

        if rvals == 256:
            q_avx = np.zeros(256, dtype=np.uint8)
            rc2 = lib.xeno_fitq2_decode_tiles_avx2(
                cname.encode("ascii"),
                words.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                1,
                q_avx.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            )
            assert rc2 == 0
            assert np.array_equal(q_py, q_avx), f"avx2 mismatch on {cname}"

        # Signed-i8 XOR equivalence check
        a = np.array([((i * 7 - 31) % 61) or 1 for i in range(rvals)], dtype=np.int32)
        dot_u = int(q_py.astype(np.int32) @ a)
        sum_a = int(a.sum())
        exact_u = float(dot_u) - ct.centre * float(sum_a)
        if ct.needs_signed_xor:
            qs8 = (q_py ^ np.uint8(0x80)).view(np.int8).astype(np.int32)
            dot_s = int(qs8 @ a)
            exact_s = float(dot_s) - (ct.centre - 128.0) * float(sum_a)
            assert abs(exact_u - exact_s) < 1e-9


def test_container_v2_all_6_kinds_single_and_sharded(tmp_path: Path):
    rng = np.random.default_rng(2026)
    # Non-square 32x16 packed matrix (row-major 2x1 -> input_major 1x2)
    w0 = _deterministic_words("fq0p5", 256)
    w1 = _deterministic_words("fq0p5", 256) ^ np.uint32(0xA5A55A5A)
    st_rm = np.stack([w0, w1], axis=0).reshape(2, 1, 4)
    st_im = matrix_to_input_major(st_rm, 32, 16)
    assert st_im.shape == (1, 2, 4)

    sig_in = SignRecord(name="L0.in.k", layer=0, n=16, block=16, bits=pack_sign_bits(np.zeros(16, dtype=np.uint8)))
    rec_pk = PackedRecord(
        name="model.layers.0.k_proj.weight", layer=0, shape=(32, 16), code="fq0p5",
        streams_in_major=st_im, s_row=np.linspace(0.05, 0.25, 32, dtype=np.float32),
        role="attn", rot_in=16, rot_out=1, sign_in="L0.in.k",
    )
    # Rotated out_signs test (fq4)
    w_fq4 = _deterministic_words("fq4", 256).reshape(1, 1, 32)
    rec_pk4 = PackedRecord(
        name="model.layers.0.o_proj.weight", layer=0, shape=(16, 16), code="fq4",
        streams_in_major=w_fq4, s_row=np.linspace(0.1, 0.2, 16, dtype=np.float32),
        role="attn", rot_in=16, rot_out=16, sign_in="L0.in.k",
        out_signs=pack_sign_bits(rng.integers(0, 2, size=16, dtype=np.uint8)),
    )
    rec_p8 = Plain8Record(
        name="model.layers.0.q_proj.weight", layer=0, shape=(32, 32),
        u8=rng.integers(0, 256, size=(32, 32), dtype=np.uint8),
        s_row=np.linspace(0.02, 0.2, 32, dtype=np.float32), role="attn",
    )
    rec_i8r = Int8RowRecord(
        name="model.embed_i8.weight", layer=-1, shape=(8, 32),
        u8=rng.integers(0, 256, size=(8, 32), dtype=np.uint8),
        scale=np.linspace(0.01, 0.05, 8, dtype=np.float16), role="embed",
    )
    # packedrow with tail ring: d = 320 = 256 + 64 on fq0p5
    pr_rows = []
    for r in range(4):
        pr_rows.append(np.concatenate([_deterministic_words("fq0p5", 256), _deterministic_words("fq0p5", 64)]))
    rec_pr = PackedRowRecord(
        name="model.embed_pr.weight", layer=-1, shape=(4, 320), code="fq0p5",
        streams=np.stack(pr_rows, axis=0), scale=np.full(4, 0.1, dtype=np.float16), role="embed",
    )
    rec_bf16 = ExactRecord(name="model.layers.0.norm.weight", layer=0, dtype="BF16", data=np.full(32, 0x3F80, dtype="<u2"))
    rec_e4m3 = ExactRecord(name="model.layers.0.fp8_e4.weight", layer=0, dtype="F8_E4M3", data=np.full(16, 0x38, dtype=np.uint8))
    rec_e5m2 = ExactRecord(name="model.layers.0.fp8_e5.weight", layer=0, dtype="F8_E5M2", data=np.full(16, 0x3C, dtype=np.uint8))
    rec_bool = ExactRecord(name="model.layers.0.mask", layer=0, dtype="BOOL", data=np.array([0, 1, 0, 1], dtype=np.uint8))
    hot_vocab = ExactRecord(
        name="hot_vocab", layer=-1, dtype="U32",
        data=np.arange(128, dtype="<u4"), role="drafter",
    )
    all_recs = [sig_in, rec_pk, rec_pk4, rec_p8, rec_i8r, rec_pr, rec_bf16, rec_e4m3, rec_e5m2, rec_bool, hot_vocab]

    cfg_sha = hashlib.sha256(b'{"model_type":"demo"}').hexdigest()
    meta_extra = {"drafter": {"target": {"model_type": "demo", "config_sha256": cfg_sha}}}

    d_single = tmp_path / "single"
    d_sh = tmp_path / "sharded"
    ws = Fitq2Writer(d_single, shard_bytes=0)
    wsh = Fitq2Writer(d_sh, shard_bytes=512)
    for rec in all_recs:
        ws.add(rec)
        wsh.add(rec)
    res_s = ws.close(meta_extra)
    res_sh = wsh.close(meta_extra)

    assert len(res_sh["shards"]) > 1
    assert res_s["weights_sha256"] == res_sh["weights_sha256"]
    for sm in res_s["shards"] + res_sh["shards"]:
        assert (sm["data_offset"] % ALIGN_V2) == 0
        assert (sm["bytes"] % SHARD_ALIGN_V2) == 0

    # Verify config.json injection
    cfg_p = d_single / "config.json"
    cfg_p.write_text('{"model_type":"demo"}\n', encoding="utf-8")
    inject_quantization_config(cfg_p)
    qc = json.loads(cfg_p.read_text(encoding="utf-8"))["quantization_config"]
    assert qc == {"quant_method": "fitq", "version": "2.0", "tile_order": "input_major", "manifest": "fitq_manifest.json"}

    # Verify raw safetensors header shape is input_major (1, 2, 4)
    st_bytes = (d_single / "model.safetensors").read_bytes()
    (hlen,) = struct.unpack_from("<Q", st_bytes, 0)
    st_hdr = json.loads(st_bytes[8 : 8 + hlen].decode("utf-8"))
    assert st_hdr[f"{rec_pk.name}.streams"]["shape"] == [1, 2, 4]

    with Fitq2Reader(d_single) as r_s, Fitq2Reader(d_sh) as r_sh:
        assert r_s.weights_sha256 == r_sh.weights_sha256
        q_s, wr_s, wo_s = r_s.decode(rec_pk.name)
        q_sh, wr_sh, wo_sh = r_sh.decode(rec_pk.name)
        assert np.array_equal(q_s, q_sh)
        assert np.array_equal(wr_s, wr_sh)
        assert np.array_equal(wo_s, wo_sh)
        assert r_s.verify_drafter(target_model_type="demo", target_config_sha256=cfg_sha)["mode"] == "generic"
        with pytest.raises(Fitq2FormatError):
            r_s.verify_drafter(target_model_type="other", target_config_sha256=cfg_sha)
        # Verify exact F8_E4M3 / F8_E5M2 == 1.0f
        _, w_e4, _ = r_sh.decode(rec_e4m3.name)
        _, w_e5, _ = r_sh.decode(rec_e5m2.name)
        assert np.all(w_e4 == 1.0) and np.all(w_e5 == 1.0)

    # Crash-safe overwrite guard
    w_dup = Fitq2Writer(d_sh, shard_bytes=512)
    w_dup.add(rec_bf16)
    with pytest.raises(Fitq2FormatError):
        w_dup.close()


def test_adversarial_refusals(tmp_path: Path):
    # Legacy .fitq file refused
    legacy_dir = tmp_path / "legacy"
    legacy_dir.mkdir()
    (legacy_dir / "model.fitq").write_bytes(b"FITQ")
    with pytest.raises(Fitq2FormatError):
        Fitq2Reader(legacy_dir)

    # Build valid checkpoint then tamper
    valid = tmp_path / "valid"
    w = Fitq2Writer(valid)
    w.add(ExactRecord(name="t0", layer=0, dtype="F32", data=np.ones(64, dtype=np.float32)))
    w.close()

    # Tamper manifest byte (signature catch)
    man_p = valid / "fitq_manifest.json"
    orig_man = man_p.read_bytes()
    tampered_man = orig_man.replace(b'"layer":0', b'"layer":1', 1)
    man_p.write_bytes(tampered_man)
    with pytest.raises(Fitq2FormatError):
        Fitq2Reader(valid)
    man_p.write_bytes(orig_man)

    # Tamper shard payload byte (SHA-256 catch)
    st_p = valid / "model.safetensors"
    raw = bytearray(st_p.read_bytes())
    (hlen,) = struct.unpack_from("<Q", raw, 0)
    raw[8 + hlen] ^= 0x01
    st_p.write_bytes(raw)
    with pytest.raises(Fitq2FormatError):
        Fitq2Reader(valid)

    # Legacy code t4 and retired kind refused by writer/helper
    with pytest.raises(Fitq2FormatError):
        fitq2.decode_rings(np.zeros((1, 32), dtype=np.uint32), 256, "t4")
    bad_dir = tmp_path / "bad_meta"
    w2 = Fitq2Writer(bad_dir)
    w2.add(ExactRecord(name="x", layer=0, dtype="F32", data=np.ones(8, dtype=np.float32)))
    with pytest.raises(Fitq2FormatError):
        w2.close({"sizes": {}})


def test_e2e_rotated_a8_python_vs_c99_avx2(tmp_path: Path):
    lib = _compile_dll(tmp_path)
    lib.xeno_fitq2_linear_e2e_f32.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.xeno_fitq2_linear_e2e_f32.restype = ctypes.c_int

    rng = np.random.default_rng(77)
    N, K, M = 64, 128, 4
    rot_in, rot_out = 64, 64
    sig_in_b = rng.integers(0, 2, size=K, dtype=np.uint8)
    sig_out_b = rng.integers(0, 2, size=N, dtype=np.uint8)
    sig_in_w = pack_sign_bits(sig_in_b)
    sig_out_w = pack_sign_bits(sig_out_b)
    s_row = np.linspace(0.05, 0.15, N, dtype=np.float32)
    X = rng.standard_normal((M, K)).astype(np.float32)

    for cname in ("fq0p5", "fq2", "fq4", "fq5", "fq6"):
        ct = FITQ2_CODES[cname]
        n_tiles = (N // 16) * (K // 16)
        st = np.stack([_deterministic_words(cname, 256) ^ np.uint32(t * 2654435761 & 0xFFFFFFFF) for t in range(n_tiles)])
        # Clear any accidental pad bits
        st = st.reshape(K // 16, N // 16, ct.W)
        if ct.f_bits == 1 or ct.f_bits == 3 or (16 * ct.kS_c) % 32:
            cpad = 32 * ring_word_counts(256 // ct.V, ct)[0] - (256 // ct.V) * ct.kS_c
            if cpad:
                wc = ring_word_counts(256 // ct.V, ct)[0]
                st[..., wc - 1] &= np.uint32((~((1 << cpad) - 1)) & 0xFFFFFFFF)
        st = np.ascontiguousarray(st, dtype=np.uint32)
        q_u8 = decode_tiles(st, ct, N, K)
        y_py, _, _ = fitq2_forward_a8(
            q_u8, ct, ct.unit_f32, s_row, X,
            sig_in=sig_in_b, rot_in=rot_in, sig_out=sig_out_b, rot_out=rot_out, a8_block_size=128,
        )
        y_c = np.zeros((M, N), dtype=np.float32)
        rc = lib.xeno_fitq2_linear_e2e_f32(
            cname.encode("ascii"),
            st.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            ctypes.c_float(ct.unit_f32),
            s_row.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            sig_in_w.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            rot_in,
            sig_out_w.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            rot_out,
            X.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            M, K, N, 128,
            y_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        assert rc == 0
        max_abs = float(np.max(np.abs(y_py - y_c)))
        assert max_abs <= 1e-5, f"E2E parity failed for {cname}: max_abs={max_abs}"


def test_quantize_heal_and_container_roundtrip(tmp_path: Path):
    rng = np.random.default_rng(123)
    W = (rng.standard_normal((32, 64)) * 0.2).astype(np.float32)
    rec, sig = quantize_linear_fitq2(W, "layers.0.fc.weight", code="fq4", rot_in=64, rot_out=1, keep=8, seed=1)
    assert isinstance(rec, PackedRecord) and sig is not None

    x_cal = rng.standard_normal((16, 64)).astype(np.float32)
    s_in = np.where(fitq2.unpack_sign_bits(sig.bits, 64), -1.0, 1.0)
    w_rot = fitq2.fwht_blocks_f64(W.astype(np.float64) * s_in[None, :], 64).astype(np.float32)
    x_rot = fitq2.fwht_blocks_f64(x_cal.astype(np.float64) * s_in[None, :], 64).astype(np.float32)
    y_t = x_rot @ w_rot.T
    healed, stats = heal_s_row_fitq2(rec, x_rot, y_t)
    assert stats["new_mse"] <= stats["old_mse"]

    # Also test packedrow quantizer round-trip with tail ring d=320
    emb = (rng.standard_normal((2, 320)) * 0.1).astype(np.float32)
    pr = quantize_row_table_fitq2(emb, "embed.weight", code="fq0p5", keep=4)
    out = tmp_path / "quant"
    wr = Fitq2Writer(out)
    wr.add(sig)
    wr.add(healed)
    wr.add(pr)
    wr.close()
    with Fitq2Reader(out) as rd:
        _, _, w_dec = rd.decode("layers.0.fc.weight")
        rel = float(np.linalg.norm(w_dec - W) / np.linalg.norm(W))
        assert math.isfinite(rel) and rel < 0.25
        _, emb_dec, _ = rd.decode("embed.weight")
        assert emb_dec.shape == (2, 320)


# ---------------------------------------------------------------------------
# Clean-room Hessian-aware quantizers & Hot/Cold vocab split tests
# ---------------------------------------------------------------------------

def _uniform_row_q4(w_blk: np.ndarray) -> np.ndarray:
    amax = np.maximum(np.max(np.abs(w_blk), axis=1, keepdims=True), 1e-12)
    step = amax / 7.0
    return (np.clip(np.rint(w_blk / step), -7.0, 7.0) * step).astype(np.float32)


def _uniform_step_q(step: float):
    def _q(w_blk: np.ndarray) -> np.ndarray:
        return (np.rint(w_blk / step) * step).astype(np.float32)
    return _q


def test_cauchy_schwarz_scales_outlier_channel_and_guards():
    rng = np.random.default_rng(701)
    N, K = 32, 64
    W = rng.standard_normal((N, K)).astype(np.float32)
    # Inverse outlier correlation: small weight cols paired with huge activation channels
    outlier_cols = [0, 7, 19]
    x_scale = np.ones(K, dtype=np.float32)
    for c in outlier_cols:
        W[:, c] *= np.float32(0.05)
        x_scale[c] = np.float32(40.0)
    X = rng.standard_normal((256, K)).astype(np.float32) * x_scale[None, :]
    h_diag = np.mean(X.astype(np.float64) ** 2, axis=0)
    H = (X.astype(np.float64).T @ X.astype(np.float64)) / X.shape[0]
    signs = np.where(np.arange(K) % 2 == 0, 1.0, -1.0).astype(np.float32)

    suh, inv_suh = compute_cauchy_schwarz_scales(W, h_diag, alpha=0.5, signs=signs)
    assert suh.shape == (K,) and inv_suh.shape == (K,)
    assert suh.dtype == np.float32 and inv_suh.dtype == np.float32
    assert float(np.max(np.abs(suh * inv_suh - 1.0))) < 1e-5
    assert np.array_equal(np.sign(suh), signs)

    # Exact algebraic equivalence: (W * suh) @ (x * inv_suh) == W @ x
    W_eff = W * suh[None, :]
    X_eff = X * inv_suh[None, :]
    y_ref = X.astype(np.float64) @ W.astype(np.float64).T
    y_eff = X_eff.astype(np.float64) @ W_eff.astype(np.float64).T
    assert float(np.max(np.abs(y_ref - y_eff)) / np.max(np.abs(y_ref))) < 1e-5

    # Energy equalization: outlier col RMS ratio shrinks dramatically
    w_rms_raw = np.sqrt(np.mean(W ** 2, axis=0))
    x_rms_raw = np.sqrt(np.mean(X ** 2, axis=0))
    w_rms_eff = np.sqrt(np.mean(W_eff ** 2, axis=0))
    x_rms_eff = np.sqrt(np.mean(X_eff ** 2, axis=0))
    assert float(np.max(x_rms_eff) / np.median(x_rms_eff)) < 0.25 * float(np.max(x_rms_raw) / np.median(x_rms_raw))
    assert float(np.max(np.abs(w_rms_eff[outlier_cols] - x_rms_eff[outlier_cols]))) < 1e-3

    # Lower H-weighted quantization MSE vs unscaled per-row quantization
    q_raw = _uniform_row_q4(W)
    q_eff = _uniform_row_q4(W_eff)
    err_raw = (W - q_raw).astype(np.float64)
    err_eff = (W - (q_eff * inv_suh[None, :])).astype(np.float64)
    mse_raw = float(np.sum((err_raw @ H) * err_raw) / (N * K))
    mse_eff = float(np.sum((err_eff @ H) * err_eff) / (N * K))
    assert mse_eff < 0.25 * mse_raw

    # Default h_diag=None works cleanly; invalid args rejected
    s_def, i_def = compute_cauchy_schwarz_scales(W)
    assert float(np.max(np.abs(s_def * i_def - 1.0))) < 1e-5
    with pytest.raises(Fitq2FormatError):
        compute_cauchy_schwarz_scales(W, h_diag, alpha=1.5)
    with pytest.raises(Fitq2FormatError):
        compute_cauchy_schwarz_scales(W, h_diag, signs=np.zeros(K, dtype=np.float32))
    with pytest.raises(Fitq2FormatError):
        compute_cauchy_schwarz_scales(W, np.full(K, np.nan))


def test_block_ldlq_and_refit_svh_hessian():
    rng = np.random.default_rng(702)
    N, K = 24, 64
    # Strongly correlated heavy-tailed activation matrix
    base = rng.standard_normal((256, K))
    mix = np.triu(rng.standard_normal((K, K)) * 0.35) + np.eye(K)
    X = base @ mix
    X[:, 0] *= 8.0
    X[:, 1] *= 6.0
    H = (X.T @ X) / X.shape[0]
    W = rng.standard_normal((N, K)).astype(np.float32) * np.float32(0.5)

    w_q, stats = block_ldlq_hessian_quantize(W, H, _uniform_step_q(0.25), block=16, damp=1e-4)
    assert w_q.shape == (N, K) and w_q.dtype == np.float32
    assert stats["improved"] == 1.0
    assert stats["ldlq_h_mse"] < 0.85 * stats["raw_h_mse"]

    # Singular / rank-deficient Hessian fallback stays finite and does not crash
    X_sing = rng.standard_normal((8, K))
    H_sing = (X_sing.T @ X_sing) / 8.0
    w_qs, stats_s = block_ldlq_hessian_quantize(W, H_sing, _uniform_step_q(0.25), block=16, damp=0.0)
    assert bool(np.all(np.isfinite(w_qs)))
    assert math.isfinite(stats_s["raw_h_mse"]) and math.isfinite(stats_s["ldlq_h_mse"])

    # refit_svh_hessian fixes deliberate scale bias and strictly improves H-MSE
    w_scaled_bad = (w_q * np.float32(0.72)).astype(np.float32)
    w_fit, svh, rstats = refit_svh_hessian(W, w_scaled_bad, H, ridge=1e-6)
    assert svh.shape == (N,) and svh.dtype == np.float32
    assert rstats["improved"] == 1.0
    assert rstats["new_h_mse"] < 0.8 * rstats["old_h_mse"]
    assert float(np.median(svh)) > 1.15
    assert np.allclose(w_fit, w_scaled_bad * svh[:, None], atol=1e-6)

    # Revert test: already-optimal refit does not worsen H-MSE
    _, svh2, rstats2 = refit_svh_hessian(W, w_fit, H, ridge=1e-6)
    assert rstats2["new_h_mse"] <= rstats2["old_h_mse"]
    assert bool(np.all(np.isfinite(svh2)))

    # Adversarial zero/inverted w_q reverts cleanly to 1.0
    w_neg = (-W).astype(np.float32)
    w_rev, svh_rev, rstats_rev = refit_svh_hessian(W, w_neg, H, ridge=1e-6)
    assert rstats_rev["improved"] == 0.0
    assert np.array_equal(svh_rev, np.ones(N, dtype=np.float32))
    assert np.array_equal(w_rev, w_neg)


def test_hot_cold_vocab_bijection_and_exact_cs_gating():
    rng = np.random.default_rng(703)
    V, K, hot_sz = 96, 64, 24
    W = rng.standard_normal((V, K)).astype(np.float32) * np.float32(0.4)
    freq = np.arange(V, dtype=np.float32) + rng.uniform(0.0, 0.1, size=V).astype(np.float32)
    # Cold rows scaled slightly smaller so exact CS skip triggers reliably on strong hot tokens
    cold_mask = np.argsort(-freq)[hot_sz:]
    W[cold_mask] *= np.float32(0.2)

    plan = split_hot_cold_vocab(
        W,
        freq,
        hot_sz,
        hot_quant_fn=_uniform_row_q4,
        cold_quant_fn=_uniform_step_q(0.25),
    )
    assert isinstance(plan, HotColdVocabPlan)
    assert plan.hot_size == hot_sz and plan.cold_size == V - hot_sz
    assert plan.w_hot.shape == (hot_sz, K)
    assert plan.w_cold.shape == (V - hot_sz, K)
    assert plan.cold_row_norms.shape == (V - hot_sz,)

    # Exact bijection checks
    all_ids = np.concatenate([plan.hot_to_orig, plan.cold_to_orig])
    assert np.array_equal(np.sort(all_ids), np.arange(V, dtype=np.int64))
    for i, orig in enumerate(plan.hot_to_orig):
        assert plan.orig_to_hot[orig] == i
    for orig in plan.cold_to_orig:
        assert plan.orig_to_hot[orig] == -1

    # Reconstruct full quantized matrix for ground-truth argmax comparison
    W_full = np.empty((V, K), dtype=np.float32)
    W_full[plan.hot_to_orig] = plan.w_hot
    W_full[plan.cold_to_orig] = plan.w_cold

    # Mix queries: half strongly aligned with hot rows (triggers exact CS skip), half random/cold
    M = 64
    X = rng.standard_normal((M, K)).astype(np.float32)
    for m in range(M // 2):
        X[m] = plan.w_hot[m % hot_sz] * np.float32(3.0)
    for m in range(M // 2, M // 2 + 8):
        X[m] = plan.w_cold[m % plan.cold_size] * np.float32(4.0)

    logits_cs, tel_cs = eval_hot_cold_vocab(plan, X, cold_gate_margin=None)
    ref_logits = (X.astype(np.float64) @ W_full.astype(np.float64).T).astype(np.float32)
    ref_top1 = np.argmax(ref_logits, axis=1).astype(np.int64)
    assert logits_cs.shape == (M, V)
    assert isinstance(tel_cs["top1_orig"], np.ndarray)
    assert np.array_equal(tel_cs["top1_orig"], ref_top1)
    assert np.array_equal(np.argmax(logits_cs, axis=1), ref_top1)
    assert tel_cs["cold_skipped"] > 0
    assert tel_cs["cold_evaluated"] > 0
    assert tel_cs["cold_skipped"] + tel_cs["cold_evaluated"] == M
    assert abs(tel_cs["cold_skip_frac"] - tel_cs["cold_skipped"] / M) < 1e-12

    # 1D input convenience and margin-gated mode
    logits_1d, tel_1d = eval_hot_cold_vocab(plan, X[0], cold_gate_margin=None)
    assert logits_1d.shape == (V,)
    assert tel_1d["top1_orig"].shape == (1,)
    assert int(tel_1d["top1_orig"][0]) == int(ref_top1[0])

    logits_mg, tel_mg = eval_hot_cold_vocab(plan, X, cold_gate_margin=0.5)
    assert logits_mg.shape == (M, V)
    assert tel_mg["cold_skipped"] >= tel_cs["cold_skipped"]

    # Boundary validations
    with pytest.raises(Fitq2FormatError):
        split_hot_cold_vocab(W, freq, V + 1)
    with pytest.raises(Fitq2FormatError):
        eval_hot_cold_vocab(plan, X, cold_gate_margin=-0.1)


def test_fitq2_new_exports_zero_torch():
    needed = (
        "HotColdVocabPlan",
        "compute_cauchy_schwarz_scales",
        "block_ldlq_hessian_quantize",
        "refit_svh_hessian",
        "split_hot_cold_vocab",
        "eval_hot_cold_vocab",
    )
    for sym in needed:
        assert sym in fitq2.__all__
    import subprocess
    from pathlib import Path

    xeno_py_dir = Path(__file__).resolve().parents[1] / "xeno_py"
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(xeno_py_dir)!r}); "
        "import xeno_py.fitq2; "
        "assert 'torch' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
