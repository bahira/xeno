"""Unit tests for xeno_frontier.lora_purify and KV-invariant LoRA contracts."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from xeno_frontier.lora_purify import (
    load_lora_npz,
    merge_orthogonal_loras,
    orthonormalize_columns,
    qr_svd_purify_lora,
    save_lora_npz,
)
from xeno_frontier.spec import (
    KV_INVARIANT_DEFAULT_MODULES,
    AdapterSpec,
    from_mapping,
    is_kv_invariant_module,
)


class LoRAPurifyTests(unittest.TestCase):
    def test_kv_invariant_spec_accepts_safe_and_rejects_qkv(self) -> None:
        ok = AdapterSpec(target_modules=KV_INVARIANT_DEFAULT_MODULES, kv_invariant=True)
        self.assertTrue(ok.kv_invariant)
        self.assertTrue(is_kv_invariant_module("layers.3.mlp.down_proj"))
        self.assertTrue(is_kv_invariant_module("layers.3.self_attn.o_proj"))

        for bad in ("q_proj", "k_proj", "v_proj", "qkv_proj", "blk.10.attn_q", "blk.10.attn_k", "blk.10.attn_v", "attn_qkv", "indexer"):
            self.assertFalse(is_kv_invariant_module(bad))
            with self.assertRaises(ValueError):
                AdapterSpec(target_modules=("o_proj", bad), kv_invariant=True)

        spec = from_mapping(
            {
                "backbone": {"model_id": "org/model"},
                "adapter": {"kv_invariant": True},
            }
        )
        self.assertEqual(spec.adapter.target_modules, KV_INVARIANT_DEFAULT_MODULES)

    def test_qr_svd_matches_dense_svd_and_compresses_low_rank_plus_noise(self) -> None:
        rng = np.random.default_rng(7)
        d_out, d_in, r_in = 128, 96, 32
        # True rank-4 signal + small tail noise across remaining 28 modes
        u_true = rng.standard_normal((d_out, 4))
        v_true = rng.standard_normal((4, d_in))
        s_true = np.array([10.0, 7.0, 4.0, 2.0])
        b_full = np.zeros((d_out, r_in), dtype=np.float64)
        a_full = np.zeros((r_in, d_in), dtype=np.float64)
        b_full[:, :4] = u_true * np.sqrt(s_true)[None, :]
        a_full[:4, :] = v_true * np.sqrt(s_true)[:, None]
        b_full[:, 4:] = rng.standard_normal((d_out, r_in - 4)) * 0.02
        a_full[4:, :] = rng.standard_normal((r_in - 4, d_in)) * 0.02

        a_qr, b_qr, stats = qr_svd_purify_lora(a_full, b_full, target_rank=8)
        self.assertEqual(a_qr.shape, (8, d_in))
        self.assertEqual(b_qr.shape, (d_out, 8))
        self.assertEqual(stats["rank_in"], 32)
        self.assertEqual(stats["rank_out"], 8)
        self.assertGreater(stats["energy_retained_pct"], 99.0)
        self.assertAlmostEqual(stats["compression_ratio"], 4.0, places=4)

        # Compare QR-SVD reconstruction against exact dense SVD truncation
        dense = b_full @ a_full
        u_d, s_d, vt_d = np.linalg.svd(dense, full_matrices=False)
        ref = (u_d[:, :8] * s_d[:8][None, :]) @ vt_d[:8, :]
        got = b_qr.astype(np.float64) @ a_qr.astype(np.float64)
        max_abs = float(np.max(np.abs(got - ref)))
        self.assertLess(max_abs, 1e-4)

    def test_soft_shrink_and_layer_damp(self) -> None:
        rng = np.random.default_rng(11)
        a = rng.standard_normal((16, 48)).astype(np.float32)
        b = rng.standard_normal((64, 16)).astype(np.float32)
        a_raw, b_raw, _ = qr_svd_purify_lora(a, b, target_rank=8, soft_shrink_frac=0.0, layer_damp=1.0)
        a_sh, b_sh, st = qr_svd_purify_lora(a, b, target_rank=8, soft_shrink_frac=0.5, gain=0.8, layer_damp=0.35)
        norm_raw = float(np.linalg.norm(b_raw @ a_raw))
        norm_sh = float(np.linalg.norm(b_sh @ a_sh))
        self.assertLess(norm_sh, norm_raw)
        self.assertEqual(st["gain"], 0.8)
        self.assertEqual(st["layer_damp"], 0.35)

    def test_protected_subspace_leak_near_zero(self) -> None:
        rng = np.random.default_rng(19)
        d_out, d_in, r = 96, 64, 24
        q_prot = orthonormalize_columns(rng.standard_normal((d_out, 5)))
        a = rng.standard_normal((r, d_in))
        b = rng.standard_normal((d_out, r))
        _, b_out, st = qr_svd_purify_lora(a, b, target_rank=12, protected_basis=q_prot)
        self.assertLess(st["max_protected_leak_fp64"], 1e-14)
        self.assertLess(st["max_protected_leak_fp32"], 1e-6)
        leak_check = float(np.linalg.norm(q_prot.T @ b_out.astype(np.float64))) / float(
            np.linalg.norm(b_out.astype(np.float64))
        )
        self.assertLess(leak_check, 1e-6)

    def test_orthogonal_merge_and_woodbury_fisher(self) -> None:
        rng = np.random.default_rng(23)
        d_out, d_in, r = 80, 64, 6
        mod = "layers.5.mlp.down_proj"
        q_prot = orthonormalize_columns(rng.standard_normal((d_out, 3)))
        b1 = rng.standard_normal((d_out, r))
        a1 = rng.standard_normal((r, d_in))
        # Deliberately overlap adapter 2's output space with adapter 1
        b2 = b1 @ rng.standard_normal((r, r)) + 0.3 * rng.standard_normal((d_out, r))
        a2 = rng.standard_normal((r, d_in))

        v_h = orthonormalize_columns(rng.standard_normal((d_in, 8)))
        eigvals = np.linspace(10.0, 1.0, 8)
        fisher = {mod: (v_h, eigvals, float(np.sum(eigvals)))}

        merged, rep = merge_orthogonal_loras(
            [{mod: (a1, b1)}, {mod: (a2, b2)}],
            weights=[1.0, 0.7],
            protected_bases={mod: q_prot},
            fisher_lowrank=fisher,
            rho=1.5,
            kv_invariant_only=True,
        )
        self.assertEqual(rep["modules_merged"], 1)
        self.assertGreater(rep["mean_crosstalk_removed"], 0.5)
        self.assertLess(rep["max_protected_leak"], 1e-6)
        a_m, b_m = merged[mod]
        self.assertEqual(a_m.shape, (2 * r, d_in))
        self.assertEqual(b_m.shape, (d_out, 2 * r))
        # Verify the two output blocks are orthogonal to each other and to q_prot
        q1 = orthonormalize_columns(b_m[:, :r].astype(np.float64))
        q2 = orthonormalize_columns(b_m[:, r:].astype(np.float64))
        self.assertLess(float(np.max(np.abs(q1.T @ q2))), 1e-5)

        # Forbidden Q/K/V modules skipped in kv_invariant_only, rejected in strict mode
        ad_bad = {"layers.0.self_attn.q_proj": (a1, b1), mod: (a1, b1)}
        merged_skip, rep_skip = merge_orthogonal_loras([ad_bad], kv_invariant_only=True)
        self.assertEqual(list(merged_skip.keys()), [mod])
        self.assertEqual(rep_skip["skipped_forbidden_modules"], ["layers.0.self_attn.q_proj"])
        with self.assertRaises(ValueError):
            merge_orthogonal_loras([ad_bad], strict_kv_invariant=True)

    def test_cli_purify_and_merge_npz_roundtrip(self) -> None:
        rng = np.random.default_rng(31)
        mod = "layers.2.mlp.up_proj"
        ad1 = {mod: (rng.standard_normal((12, 32)).astype(np.float32), rng.standard_normal((40, 12)).astype(np.float32))}
        ad2 = {mod: (rng.standard_normal((12, 32)).astype(np.float32), rng.standard_normal((40, 12)).astype(np.float32))}
        with tempfile.TemporaryDirectory() as tmp:
            p1, p2 = Path(tmp) / "a1.npz", Path(tmp) / "a2.npz"
            pp, pm = Path(tmp) / "pur.npz", Path(tmp) / "mrg.npz"
            save_lora_npz(p1, ad1)
            save_lora_npz(p2, ad2)

            r_pur = subprocess.run(
                [sys.executable, "-m", "xeno_frontier.lora_purify", "purify", str(p1), "--out", str(pp), "--rank", "6", "--json"],
                check=True,
                capture_output=True,
                text=True,
            )
            j_pur = json.loads(r_pur.stdout)
            self.assertEqual(j_pur["modules_purified"], 1)
            loaded_p = load_lora_npz(pp)
            self.assertEqual(loaded_p[mod][0].shape, (6, 32))
            self.assertEqual(loaded_p[mod][1].shape, (40, 6))

            r_mrg = subprocess.run(
                [sys.executable, "-m", "xeno_frontier.lora_purify", "merge", str(p1), str(p2), "--out", str(pm), "--rank", "8", "--kv-invariant-only", "--json"],
                check=True,
                capture_output=True,
                text=True,
            )
            j_mrg = json.loads(r_mrg.stdout)
            self.assertEqual(j_mrg["modules_merged"], 1)
            loaded_m = load_lora_npz(pm)
            self.assertEqual(loaded_m[mod][0].shape, (8, 32))
            self.assertEqual(loaded_m[mod][1].shape, (40, 8))

    def test_gguf_v3_lora_roundtrip_damp_and_ed25519_receipt(self) -> None:
        import os
        from xeno_frontier.lora_purify import load_lora_gguf, save_lora_gguf

        rng = np.random.default_rng(77)
        m1 = "blk.3.ffn_down.weight"
        m2 = "blk.35.attn_output.weight"
        adapter = {
            m1: (rng.standard_normal((24, 32)).astype(np.float32), rng.standard_normal((48, 24)).astype(np.float32)),
            m2: (rng.standard_normal((24, 32)).astype(np.float32), rng.standard_normal((48, 24)).astype(np.float32)),
        }
        with tempfile.TemporaryDirectory() as tmp:
            g_in = Path(tmp) / "raw.lora.gguf"
            g_out = Path(tmp) / "pur.lora.gguf"
            g_mrg = Path(tmp) / "mrg.lora.gguf"
            info_in = save_lora_gguf(g_in, adapter, architecture="qwen4", lora_alpha=16.0, kv_invariant=True)
            self.assertEqual(info_in["tensors_written"], 4)
            loaded, meta = load_lora_gguf(g_in)
            self.assertEqual(meta["architecture"], "qwen4")
            self.assertAlmostEqual(meta["lora_alpha"], 16.0, places=5)
            np.testing.assert_allclose(loaded[m1][0], adapter[m1][0], rtol=0.0, atol=0.0)
            np.testing.assert_allclose(loaded[m2][1], adapter[m2][1], rtol=0.0, atol=0.0)

            env = os.environ.copy()
            signed = False
            try:
                from xeno_frontier.receipts import generate_ed25519_keypair, verify_receipt

                priv_b64, pub_b64 = generate_ed25519_keypair()
                env["XENO_TEST_PURIFY_KEY"] = priv_b64
                signed = True
            except RuntimeError:
                pub_b64 = ""

            cmd = [
                sys.executable,
                "-m",
                "xeno_frontier.lora_purify",
                "purify",
                str(g_in),
                "--out",
                str(g_out),
                "--rank",
                "8",
                "--damp-layers",
                "35:0.35",
                "--kv-invariant-only",
                "--json",
            ]
            if signed:
                cmd.extend(["--sign-key-env", "XENO_TEST_PURIFY_KEY"])
            r_pur = subprocess.run(cmd, check=True, capture_output=True, text=True, env=env)
            data = json.loads(r_pur.stdout)
            if signed:
                vr = verify_receipt(data, expected_public_key_b64=pub_b64)
                self.assertTrue(vr["valid"])
                payload = data["payload"]
            else:
                payload = data
            self.assertEqual(payload["modules_purified"], 2)
            self.assertEqual(payload["per_module"][m2]["layer_damp"], 0.35)
            pur_loaded, _ = load_lora_gguf(g_out)
            self.assertEqual(pur_loaded[m1][0].shape, (8, 32))
            self.assertEqual(pur_loaded[m2][1].shape, (48, 8))

            r_mrg = subprocess.run(
                [sys.executable, "-m", "xeno_frontier.lora_purify", "merge", str(g_in), str(g_out), "--out", str(g_mrg), "--rank", "6", "--json"],
                check=True,
                capture_output=True,
                text=True,
            )
            jm = json.loads(r_mrg.stdout)
            self.assertEqual(jm["modules_merged"], 2)
            ml, _ = load_lora_gguf(g_mrg)
            self.assertEqual(ml[m1][0].shape, (6, 32))


if __name__ == "__main__":
    unittest.main()
