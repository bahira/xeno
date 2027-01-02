"""Comprehensive pytest/unittest suite for xeno_frontier.wsp and MoE spec presets."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from xeno_frontier.lora_purify import load_lora_gguf, save_lora_gguf
from xeno_frontier.spec import (
    ADAPTER_PRESETS,
    DS41_WO_B_MODULES,
    KV_INVARIANT_DEFAULT_MODULES,
    MOE_FORBIDDEN_MODULE_SUBSTRINGS,
    MOE_SHARED_DOWN_MODULES,
    AdapterSpec,
    adapter_preset,
    from_mapping,
    is_moe_routing_invariant_module,
)
from xeno_frontier.wsp import (
    SURVIVAL_ERASED,
    SURVIVAL_MARGINAL,
    SURVIVAL_SURVIVES,
    delta_frobenius_norm,
    delta_singular_values,
    export_wsp_bundle,
    fit_wsp_rank_k,
    generate_orthogonal_placebo,
    quantization_survival_audit,
)


class WSPSynthesisAndGuardsTests(unittest.TestCase):
    def test_nullspace_zero_perturbation_input_and_output(self) -> None:
        rng = np.random.default_rng(101)
        d_in, d_out = 128, 96
        # Protected states: early_think, answer, tool_dsml (10 vectors total)
        prot_in = rng.standard_normal((10, d_in))
        prot_out = rng.standard_normal((6, d_out))
        # Target inputs deliberately 95% aligned with protected subspace + 5% orthogonal
        tgt_in = 0.95 * (rng.standard_normal((4, 10)) @ prot_in) + 0.05 * rng.standard_normal((4, d_in))
        tgt_dir = rng.standard_normal((4, d_out))

        a_f32, b_f32, diag = fit_wsp_rank_k(
            tgt_in,
            tgt_dir,
            protected_inputs=prot_in,
            rank=2,
            alpha=1.5,
            ridge=1e-4,
            protected_outputs=prot_out,
        )
        self.assertEqual(a_f32.dtype, np.float32)
        self.assertEqual(b_f32.dtype, np.float32)
        self.assertEqual(a_f32.shape, (2, d_in))
        self.assertEqual(b_f32.shape, (d_out, 2))

        # Exact FP64 null-space zero-perturbation (< 1e-11)
        self.assertLess(diag["input_leak_frob"], 1e-11)
        self.assertLess(diag["input_leak_max"], 1e-11)
        self.assertLess(diag["output_leak_max"], 1e-11)
        self.assertLess(diag["output_leak_frob"], 1e-11)
        # Post-FP32 cast leak stays bounded near float32 epsilon
        self.assertLess(diag["input_leak_frob_fp32"], 1e-5)
        self.assertLess(diag["output_leak_max_fp32"], 1e-5)
        self.assertGreater(diag["delta_frob"], 0.0)
        self.assertGreaterEqual(diag["effective_rank"], 1.0)
        self.assertLessEqual(diag["effective_rank"], 2.0001)

    def test_exact_rank1_and_rank2_recovery_and_output_norm(self) -> None:
        rng = np.random.default_rng(202)
        d_in, d_out = 96, 80
        prot_in = rng.standard_normal((5, d_in))

        # Rank-1 recovery (also exercises 1D input promotion and zero-padding for rank=2)
        x1 = rng.standard_normal((d_in,))
        y1 = rng.standard_normal((d_out,))
        a1, b1, d1 = fit_wsp_rank_k(x1, y1, protected_inputs=prot_in, rank=1, alpha=2.0, ridge=1e-10)
        self.assertEqual(a1.shape, (1, d_in))
        self.assertEqual(b1.shape, (d_out, 1))
        self.assertGreater(d1["target_cosine"], 0.999999)
        self.assertLess(d1["target_relative_error"], 1e-6)
        self.assertLess(d1["input_leak_frob"], 1e-11)
        self.assertLess(d1["input_leak_max"], 1e-11)
        self.assertAlmostEqual(d1["effective_rank"], 1.0, places=5)
        self.assertEqual(d1["numerical_rank"], 1)

        # Rank-1 input with rank=2 requested -> exact shape (2, d_in), (d_out, 2) with effective_rank == 1
        a1_pad, b1_pad, d1_pad = fit_wsp_rank_k(x1, y1, rank=2, alpha=1.0, ridge=1e-10)
        self.assertEqual(a1_pad.shape, (2, d_in))
        self.assertEqual(b1_pad.shape, (d_out, 2))
        self.assertAlmostEqual(d1_pad["effective_rank"], 1.0, places=5)

        # Rank-2 exact recovery + exact output_norm rescaling
        x2 = rng.standard_normal((2, d_in))
        y2 = rng.standard_normal((2, d_out))
        a2, b2, d2 = fit_wsp_rank_k(x2, y2, protected_inputs=prot_in, rank=2, alpha=1.5, ridge=1e-10)
        self.assertGreater(d2["target_cosine"], 0.999999)
        self.assertLess(d2["target_relative_error"], 1e-6)
        self.assertLess(d2["input_leak_frob"], 1e-11)
        self.assertEqual(d2["numerical_rank"], 2)

        a2n, b2n, d2n = fit_wsp_rank_k(
            x2, y2, protected_inputs=prot_in, rank=2, alpha=1.5, ridge=1e-4, output_norm=0.1234
        )
        self.assertAlmostEqual(d2n["delta_frob"], 0.1234, places=11)
        self.assertAlmostEqual(delta_frobenius_norm(a2n, b2n), 0.1234, places=5)

    def test_gram_frobenius_and_singular_values_match_dense(self) -> None:
        rng = np.random.default_rng(303)
        a = rng.standard_normal((4, 128))
        b = rng.standard_normal((96, 4))
        dense = b @ a
        dense_frob = float(np.linalg.norm(dense, ord="fro"))
        gram_frob = delta_frobenius_norm(a, b)
        self.assertLess(abs(gram_frob - dense_frob) / dense_frob, 1e-12)

        dense_s = np.linalg.svd(dense, compute_uv=False)[:4]
        qr_s = delta_singular_values(a, b)
        np.testing.assert_allclose(qr_s, dense_s, rtol=1e-12, atol=1e-12)

    def test_orthogonal_placebo_norm_and_orthogonality_and_protected(self) -> None:
        rng = np.random.default_rng(404)
        mod1 = "blk.20.attn_output_b.weight"
        mod2 = "blk.22.attn_output_b.weight"
        prot1 = rng.standard_normal((8, 128))
        prot2 = rng.standard_normal((6, 128))

        a1, b1, _ = fit_wsp_rank_k(
            rng.standard_normal((4, 128)),
            rng.standard_normal((4, 96)),
            protected_inputs=prot1,
            rank=2,
        )
        a2, b2, _ = fit_wsp_rank_k(
            rng.standard_normal((4, 128)),
            rng.standard_normal((4, 96)),
            protected_inputs=prot2,
            rank=2,
        )
        adapter = {mod1: (a1, b1), mod2: (a2, b2)}
        prot_map = {mod1: prot1, mod2: prot2}

        placebo, stats = generate_orthogonal_placebo(adapter, seed=7, protected_inputs=prot_map)
        self.assertEqual(stats["modules_generated"], 2)
        self.assertLess(stats["max_rel_norm_diff"], 1e-11)
        self.assertLess(stats["max_col_inner"], 1e-11)
        self.assertLess(stats["max_row_inner"], 1e-11)
        self.assertLess(stats["max_frobenius_inner"], 1e-11)
        self.assertLess(stats["max_protected_leak_frob"], 1e-11)

        # Verify directly on the returned placebo arrays too
        for mod, (a_orig, b_orig) in adapter.items():
            a_p, b_p = placebo[mod]
            a64, b64 = a_orig.astype(np.float64), b_orig.astype(np.float64)
            f_orig = delta_frobenius_norm(a64, b64)
            f_plac = delta_frobenius_norm(a_p, b_p)
            self.assertLess(abs(f_plac - f_orig) / f_orig, 1e-11)
            self.assertLess(float(np.max(np.abs(b_p.T @ b64))), 1e-11)
            self.assertLess(float(np.max(np.abs(a_p @ a64.T))), 1e-11)
            inner_prod = abs(float(np.trace((b_p.T @ b64) @ (a64 @ a_p.T))))
            self.assertLess(inner_prod, 1e-11)
            self.assertLess(float(np.linalg.norm(a_p @ prot_map[mod].T, ord="fro")), 1e-11)

        # Determinism by seed vs distinctness across seeds
        placebo_same, _ = generate_orthogonal_placebo(adapter, seed=7, protected_inputs=prot_map)
        placebo_diff, _ = generate_orthogonal_placebo(adapter, seed=8, protected_inputs=prot_map)
        np.testing.assert_allclose(placebo[mod1][0], placebo_same[mod1][0], rtol=0.0, atol=0.0)
        self.assertGreater(float(np.linalg.norm(placebo[mod1][0] - placebo_diff[mod1][0])), 1e-3)

        # Reject impossible complement dimension
        tiny = {"m": (rng.standard_normal((3, 4)), rng.standard_normal((4, 3)))}
        with self.assertRaises(ValueError):
            generate_orthogonal_placebo(tiny, seed=0)

    def test_quantization_survival_bf16_vs_fp8_q8_q4_iq4_and_pin_emission(self) -> None:
        rng = np.random.default_rng(505)
        d_in, d_out = 8192, 5120
        base_rms = 0.02
        base_frob = base_rms * math.sqrt(d_in * d_out)
        target_frob = 0.0025 * base_frob  # 0.25% micro-norm WSP edit

        a_f32, b_f32, _ = fit_wsp_rank_k(
            rng.standard_normal((4, d_in)),
            rng.standard_normal((4, d_out)),
            rank=2,
            output_norm=target_frob,
        )
        adapter = {
            "blk.20.attn_output_b.weight": (a_f32, b_f32),
            "model.layers.35.mlp.shared_expert.down_proj": (a_f32, b_f32),
        }
        audit = quantization_survival_audit(
            adapter,
            base_weight_rms=base_rms,
            formats=("bf16", "fp8_e4m3", "q8_0", "q4_0", "iq4_xs"),
            simulate_dense_dims=(256, 256),
            seed=42,
        )
        fmts = audit["summary"]["formats"]

        # Micro-norm (0.25%) edit: BF16 survives, Q8_0 marginal, FP8/IQ4_XS/Q4_0 erased
        self.assertEqual(fmts["bf16"]["worst_verdict"], SURVIVAL_SURVIVES)
        self.assertEqual(fmts["q8_0"]["worst_verdict"], SURVIVAL_MARGINAL)
        self.assertEqual(fmts["fp8_e4m3"]["worst_verdict"], SURVIVAL_ERASED)
        self.assertEqual(fmts["iq4_xs"]["worst_verdict"], SURVIVAL_ERASED)
        self.assertEqual(fmts["q4_0"]["worst_verdict"], SURVIVAL_ERASED)

        # Simulated cosine retention confirms BF16 >> Q4_0 / IQ4_XS
        self.assertGreater(fmts["bf16"]["mean_delta_cosine"], 0.70)
        self.assertGreater(fmts["bf16"]["mean_action_cosine"], 0.98)
        self.assertLess(fmts["q4_0"]["mean_delta_cosine"], 0.25)
        self.assertLess(fmts["iq4_xs"]["mean_delta_cosine"], 0.25)
        self.assertGreater(fmts["bf16"]["mean_snr"], fmts["q8_0"]["mean_snr"])
        self.assertGreater(fmts["q8_0"]["mean_snr"], fmts["fp8_e4m3"]["mean_snr"])
        self.assertGreater(fmts["fp8_e4m3"]["mean_snr"], fmts["iq4_xs"]["mean_snr"])
        self.assertGreaterEqual(fmts["iq4_xs"]["mean_snr"], fmts["q4_0"]["mean_snr"])

        # Ready-to-use ignored_layers and llama-quantize --tensor-type flags
        ign = audit["quantization_config"]["ignored_layers"]
        self.assertIn("layers.20.self_attn.wo_b", ign)
        self.assertIn("model.layers.20.self_attn.wo_b", ign)
        self.assertIn("layers.35.mlp.shared_expert.down_proj", ign)
        self.assertIn("model.layers.35.mlp.shared_expert.down_proj", ign)

        tts = audit["llama_quantize_tensor_types"]
        self.assertIn("blk.20.attn_output_b=bf16", tts)
        self.assertIn("blk.35.ffn_down_shexp=bf16", tts)
        self.assertIn("--tensor-type blk.20.attn_output_b=bf16", audit["llama_quantize_cli_str"])
        self.assertTrue(audit["recommendation"]["prefer_external_f32_lora_gguf"])
        self.assertTrue(audit["recommendation"]["require_bf16_pin_if_merged"])
        self.assertTrue(audit["summary"]["kv_invariant_all"])
        self.assertTrue(audit["summary"]["moe_invariant_all"])

    def test_export_bundle_gguf_roundtrip_and_ed25519_receipt(self) -> None:
        from xeno_frontier.receipts import (
            ReceiptVerificationError,
            generate_ed25519_keypair,
            verify_receipt,
        )

        rng = np.random.default_rng(606)
        mod = "blk.28.attn_output_b.weight"
        a_f32, b_f32, _ = fit_wsp_rank_k(
            rng.standard_normal((3, 64)),
            rng.standard_normal((3, 48)),
            rank=2,
            alpha=2.0,
        )
        adapter = {mod: (a_f32, b_f32)}

        priv_b64, pub_b64 = generate_ed25519_keypair()
        env_key = "XENO_TEST_WSP_ED25519_KEY"
        old_val = os.environ.get(env_key)
        os.environ[env_key] = priv_b64
        try:
            with tempfile.TemporaryDirectory() as tmp:
                res = export_wsp_bundle(
                    adapter,
                    tmp,
                    architecture="deepseek2",
                    lora_alpha=2.0,
                    kv_invariant=True,
                    moe_invariant=True,
                    sign_key_env=env_key,
                    metadata={"experiment": "unit-test"},
                )
                out_dir = Path(tmp)
                self.assertTrue((out_dir / "wsp_adapter.lora.gguf").is_file())
                self.assertTrue((out_dir / "adapter_config.json").is_file())
                self.assertTrue((out_dir / "ignored_layers.json").is_file())
                self.assertTrue((out_dir / "wsp_quant_survival.json").is_file())
                self.assertTrue((out_dir / "wsp_receipt.json").is_file())

                # Bit-exact GGUF v3 roundtrip
                loaded, info = load_lora_gguf(out_dir / "wsp_adapter.lora.gguf")
                self.assertEqual(info["gguf_version"], 3)
                self.assertEqual(info["architecture"], "deepseek2")
                self.assertAlmostEqual(info["lora_alpha"], 2.0, places=6)
                np.testing.assert_array_equal(loaded[mod][0], a_f32)
                np.testing.assert_array_equal(loaded[mod][1], b_f32)

                # Verify Ed25519 receipt and tamper detection
                rec = json.loads((out_dir / "wsp_receipt.json").read_text(encoding="utf-8"))
                vr = verify_receipt(rec, expected_public_key_b64=pub_b64)
                self.assertTrue(vr["valid"])
                self.assertEqual(rec["payload"]["files"]["wsp_adapter.lora.gguf"]["sha256"], res["gguf"]["sha256"])

                rec_tampered = json.loads(json.dumps(rec))
                rec_tampered["payload"]["lora_alpha"] = 999.0
                with self.assertRaises(ReceiptVerificationError):
                    verify_receipt(rec_tampered, expected_public_key_b64=pub_b64)

                # Invariant guards reject forbidden modules
                with self.assertRaises(ValueError):
                    export_wsp_bundle({"blk.0.attn_k.weight": (a_f32, b_f32)}, out_dir / "bad_kv", kv_invariant=True)
                with self.assertRaises(ValueError):
                    export_wsp_bundle({"blk.0.ffn_gate_inp.weight": (a_f32, b_f32)}, out_dir / "bad_moe", moe_invariant=True)
                with self.assertRaises(ValueError):
                    export_wsp_bundle(adapter, out_dir / "missing_key", sign_key_env="XENO_UNSET_WSP_KEY_XYZ")
        finally:
            if old_val is None:
                os.environ.pop(env_key, None)
            else:
                os.environ[env_key] = old_val

    def test_invalid_nan_empty_and_collapsed_subspace_rejections(self) -> None:
        rng = np.random.default_rng(707)
        x = rng.standard_normal((4, 16))
        y = rng.standard_normal((4, 12))

        # NaN / Inf in target inputs, target directions, protected inputs/outputs
        x_nan = x.copy()
        x_nan[0, 0] = np.nan
        with self.assertRaises(ValueError):
            fit_wsp_rank_k(x_nan, y, rank=2)

        y_inf = y.copy()
        y_inf[1, 1] = np.inf
        with self.assertRaises(ValueError):
            fit_wsp_rank_k(x, y_inf, rank=2)

        p_nan = rng.standard_normal((2, 16))
        p_nan[0, 3] = np.nan
        with self.assertRaises(ValueError):
            fit_wsp_rank_k(x, y, protected_inputs=p_nan, rank=2)

        # Empty or zero-norm target inputs / directions
        with self.assertRaises(ValueError):
            fit_wsp_rank_k(np.zeros((0, 16)), np.zeros((0, 12)), rank=2)
        with self.assertRaises(ValueError):
            fit_wsp_rank_k(np.zeros((4, 16)), y, rank=2)
        with self.assertRaises(ValueError):
            fit_wsp_rank_k(x, np.zeros((4, 12)), rank=2)

        # Collapsed target into protected input subspace
        prot = rng.standard_normal((3, 16))
        x_collapsed = rng.standard_normal((4, 3)) @ prot
        with self.assertRaises(ValueError):
            fit_wsp_rank_k(x_collapsed, y, protected_inputs=prot, rank=2)

        # Full-rank protected input subspace
        prot_full = np.eye(16)
        with self.assertRaises(ValueError):
            fit_wsp_rank_k(x, y, protected_inputs=prot_full, rank=2)

        # Collapsed target directions into protected outputs
        prot_out = rng.standard_normal((2, 12))
        y_collapsed = rng.standard_normal((4, 2)) @ prot_out
        with self.assertRaises(ValueError):
            fit_wsp_rank_k(x, y_collapsed, protected_outputs=prot_out, rank=2)

        # Invalid hyperparameters / shape mismatches
        with self.assertRaises(ValueError):
            fit_wsp_rank_k(x, y, rank=0)
        with self.assertRaises(ValueError):
            fit_wsp_rank_k(x, y, rank=20)
        with self.assertRaises(ValueError):
            fit_wsp_rank_k(x, y, ridge=-1e-4)
        with self.assertRaises(ValueError):
            fit_wsp_rank_k(x, y, output_norm=0.0)
        with self.assertRaises(ValueError):
            fit_wsp_rank_k(x, rng.standard_normal((3, 12)), rank=2)

    def test_spec_moe_invariance_and_presets(self) -> None:
        self.assertEqual(DS41_WO_B_MODULES, ("wo_b",))
        self.assertEqual(MOE_SHARED_DOWN_MODULES, ("shared_expert.down_proj",))
        self.assertGreater(len(MOE_FORBIDDEN_MODULE_SUBSTRINGS), 5)

        # Allowed routing-invariant modules (including dense gate_proj and shared experts!)
        for ok_mod in (
            "wo_b",
            "model.layers.20.self_attn.wo_b",
            "blk.20.attn_output_b.weight",
            "o_proj",
            "layers.3.mlp.gate_proj",
            "layers.3.mlp.down_proj",
            "shared_expert.down_proj",
            "layers.5.mlp.shared_expert.down_proj",
            "layers.5.mlp.shared_experts.down_proj",
            "blk.5.ffn_down_shexp.weight",
        ):
            self.assertTrue(is_moe_routing_invariant_module(ok_mod), f"should allow {ok_mod}")

        # Forbidden MoE router / gate / routed-expert modules
        for bad_mod in (
            "router",
            "layers.3.mlp.router.weight",
            "moe_gate",
            "layers.3.mlp.gate",
            "layers.3.mlp.gate.weight",
            "blk.3.ffn_gate_inp.weight",
            "blk.3.exp_probs_b",
            "blk.3.ffn_down_exps.weight",
            "blk.3.ffn_up_exps.weight",
            "blk.3.ffn_gate_exps.weight",
            "layers.3.mlp.experts.0.down_proj",
            "experts.7.up_proj",
            "routed_expert.down_proj",
        ):
            self.assertFalse(is_moe_routing_invariant_module(bad_mod), f"should forbid {bad_mod}")
            with self.assertRaises(ValueError):
                AdapterSpec(target_modules=("wo_b", bad_mod), moe_invariant=True)

        # Presets via AdapterSpec.from_preset, adapter_preset, and from_mapping
        self.assertEqual(set(ADAPTER_PRESETS.keys()), {"kv_invariant", "ds41_wo_b", "moe_shared_down"})

        p_kv = AdapterSpec.from_preset("kv_invariant")
        self.assertTrue(p_kv.kv_invariant)
        self.assertEqual(p_kv.target_modules, KV_INVARIANT_DEFAULT_MODULES)

        p_ds = adapter_preset("ds41_wo_b")
        self.assertEqual(p_ds.rank, 2)
        self.assertEqual(p_ds.alpha, 2)
        self.assertEqual(p_ds.target_modules, DS41_WO_B_MODULES)
        self.assertTrue(p_ds.kv_invariant)
        self.assertTrue(p_ds.moe_invariant)

        p_sh = AdapterSpec.from_preset("moe_shared_down", rank=8, alpha=16)
        self.assertEqual(p_sh.rank, 8)
        self.assertEqual(p_sh.alpha, 16)
        self.assertEqual(p_sh.target_modules, MOE_SHARED_DOWN_MODULES)
        self.assertTrue(p_sh.kv_invariant)
        self.assertTrue(p_sh.moe_invariant)

        spec = from_mapping(
            {
                "backbone": {"model_id": "org/ds41"},
                "adapter": {"preset": "ds41_wo_b", "rank": 4, "alpha": 4},
            }
        )
        self.assertEqual(spec.adapter.target_modules, ("wo_b",))
        self.assertEqual(spec.adapter.rank, 4)
        self.assertTrue(spec.adapter.moe_invariant)

        with self.assertRaises(ValueError):
            adapter_preset("nonexistent_preset")

    def test_cli_help_demo_and_inspect_gguf(self) -> None:
        r_help = subprocess.run(
            [sys.executable, "-m", "xeno_frontier.wsp", "--help"],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertIn("--inspect-gguf", r_help.stdout)
        self.assertIn("--quant-audit", r_help.stdout)
        self.assertIn("--emit-ignored-layers", r_help.stdout)
        self.assertIn("--demo-experiment", r_help.stdout)

        r_demo = subprocess.run(
            [sys.executable, "-m", "xeno_frontier.wsp", "--demo-experiment", "--emit-ignored-layers", "--json"],
            check=True,
            capture_output=True,
            text=True,
        )
        j_demo = json.loads(r_demo.stdout)
        self.assertLess(j_demo["demo_experiment"]["fit_diagnostics"]["input_leak_frob"], 1e-11)
        self.assertLess(j_demo["demo_experiment"]["placebo_stats"]["max_rel_norm_diff"], 1e-11)
        self.assertEqual(
            j_demo["demo_experiment"]["quant_audit"]["summary"]["formats"]["bf16"]["worst_verdict"],
            SURVIVAL_SURVIVES,
        )
        self.assertEqual(
            j_demo["demo_experiment"]["quant_audit"]["summary"]["formats"]["q4_0"]["worst_verdict"],
            SURVIVAL_ERASED,
        )

        # CLI --inspect-gguf + --quant-audit + --emit-ignored-layers on a temporary GGUF
        rng = np.random.default_rng(808)
        a_m, b_m, _ = fit_wsp_rank_k(rng.standard_normal((3, 64)), rng.standard_normal((3, 48)), rank=2)
        with tempfile.TemporaryDirectory() as tmp:
            gpath = Path(tmp) / "test_wsp.lora.gguf"
            save_lora_gguf(gpath, {"blk.20.attn_output_b.weight": (a_m, b_m)}, architecture="deepseek2", lora_alpha=2.0)
            r_ins = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "xeno_frontier.wsp",
                    "--inspect-gguf",
                    str(gpath),
                    "--quant-audit",
                    "--emit-ignored-layers",
                    "--json",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            j_ins = json.loads(r_ins.stdout)
            self.assertEqual(j_ins["gguf_inspection"]["architecture"], "deepseek2")
            self.assertEqual(j_ins["gguf_inspection"]["num_modules"], 1)
            self.assertIn("blk.20.attn_output_b=bf16", j_ins["ignored_layers"]["llama_quantize_tensor_types"])


if __name__ == "__main__":
    unittest.main()
