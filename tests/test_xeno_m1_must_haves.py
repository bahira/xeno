"""Fast deterministic unit tests for XENO-M1 must-haves (#1, #2, #6, #7)."""
from __future__ import annotations

import gc
import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
nn = torch.nn
F = torch.nn.functional
yaml = pytest.importorskip("yaml")
transformers = pytest.importorskip("transformers")
AutoModelForCausalLM = transformers.AutoModelForCausalLM
Qwen2Config = transformers.Qwen2Config
Qwen2ForCausalLM = transformers.Qwen2ForCausalLM

from xeno_frontier.export_standalone import export_tier1_standalone
from xeno_frontier.kv_cluster_loss import KVClusterabilityLoss, measure_sign_free_bits
from xeno_frontier.omega_decode import certified_envelope_sample, certify_logits_topk
from xeno_frontier.receipts import generate_ed25519_keypair, verify_receipt
from xeno_frontier.skydive_bridges import (
    AudioLatentBridge,
    VideoLatentBridge,
    VisionLatentBridge,
    fit_procrustes_warm_start,
)
from xeno_frontier.spec import BackboneSpec, TrainingSpec, XenoFrontierSpec, from_mapping

REPO_ROOT = Path(__file__).resolve().parent.parent


def _mini_qwen2(hidden_size: int = 128) -> Qwen2ForCausalLM:
    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    return Qwen2ForCausalLM(cfg).eval()


class SpecAndConfigTests(unittest.TestCase):
    def test_kv_cluster_weight_default_and_validation(self) -> None:
        ts = TrainingSpec()
        self.assertEqual(ts.kv_cluster_weight, 0.0)
        ts_pos = TrainingSpec(kv_cluster_weight=0.05)
        self.assertAlmostEqual(ts_pos.kv_cluster_weight, 0.05)
        with self.assertRaises(ValueError):
            TrainingSpec(kv_cluster_weight=-0.01)
        with self.assertRaises(ValueError):
            TrainingSpec(kv_cluster_weight=float("nan"))
        with self.assertRaises(ValueError):
            TrainingSpec(kv_cluster_weight=float("inf"))

    def test_m1_yaml_config_valid(self) -> None:
        cfg_path = REPO_ROOT / "configs" / "xeno_m1_qwen25_05b.yaml"
        self.assertTrue(cfg_path.is_file())
        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        spec = from_mapping(data)
        self.assertEqual(spec.backbone.model_id, "Qwen/Qwen2.5-0.5B-Instruct")
        self.assertEqual(len(spec.backbone.revision or ""), 40)
        self.assertFalse(spec.backbone.trust_remote_code)
        self.assertFalse(spec.xeno_features["custom_attention"])
        self.assertGreater(spec.training.kv_cluster_weight, 0.0)

    def test_backwards_compat_without_kv_cluster_weight(self) -> None:
        spec = XenoFrontierSpec("demo", "general-v0.2", BackboneSpec("org/model"))
        self.assertEqual(spec.training.kv_cluster_weight, 0.0)

    def test_multi_backbone_stock_configs_valid(self) -> None:
        expected = {
            "xeno_m1_qwen3_06b.yaml": ("Qwen/Qwen3-0.6B", ("ForCausalLM",), "o_proj"),
            "xeno_m1_qwen35_08b.yaml": (
                "Qwen/Qwen3.5-0.8B",
                ("ForConditionalGeneration",),
                "o_proj",
            ),
            "xeno_m1_qwen35_2b.yaml": (
                "Qwen/Qwen3.5-2B",
                ("ForConditionalGeneration",),
                "o_proj",
            ),
            "xeno_m1_lfm2_350m.yaml": ("LiquidAI/LFM2-350M", ("ForCausalLM",), "out_proj"),
        }
        for fname, (model_id, archs, out_mod) in expected.items():
            cfg_path = REPO_ROOT / "configs" / fname
            self.assertTrue(cfg_path.is_file(), fname)
            spec = from_mapping(yaml.safe_load(cfg_path.read_text(encoding="utf-8")))
            self.assertEqual(spec.backbone.model_id, model_id)
            self.assertEqual(spec.backbone.expected_architectures, archs)
            self.assertIn(out_mod, spec.adapter.target_modules)
            self.assertFalse(spec.backbone.trust_remote_code)
            self.assertFalse(spec.xeno_features["custom_attention"])
            self.assertGreater(spec.training.kv_cluster_weight, 0.0)


class KVClusterLossTests(unittest.TestCase):
    def test_measure_sign_free_bits_uniform_vs_clustered(self) -> None:
        rng = np.random.default_rng(7)
        unif = rng.standard_normal((512, 64)).astype(np.float32)
        m_unif = measure_sign_free_bits(unif, chunk_size=16)
        self.assertEqual(m_unif["n_chunks"], 32)
        self.assertAlmostEqual(m_unif["uniform_floor"], 64.0 - math.log2(32.0))
        self.assertAlmostEqual(
            m_unif["deficit_bits"], m_unif["uniform_floor"] - m_unif["avg_free_bits_chunk"]
        )
        self.assertLess(m_unif["deficit_bits"], 3.0)
        self.assertFalse(m_unif["recommend_bb"])

        protos = rng.choice([-1.0, 1.0], size=(8, 64)).astype(np.float32)
        clustered = np.repeat(protos, 64, axis=0) + 0.05 * rng.standard_normal((512, 64)).astype(
            np.float32
        )
        m_cl = measure_sign_free_bits(clustered, chunk_size=16)
        self.assertGreater(m_cl["deficit_bits"], 10.0)
        self.assertTrue(m_cl["recommend_bb"])

    def test_loss_gradients_and_ema_vs_eval(self) -> None:
        torch.manual_seed(1)
        keys = torch.randn(32, 64, requires_grad=True)
        loss_fn = KVClusterabilityLoss(dim=64, n_clusters=16, ema_decay=0.8)
        loss_fn.train()
        loss = loss_fn(keys)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(keys.grad)
        self.assertGreater(float(keys.grad.abs().sum().item()), 0.0)

        c_before = loss_fn.centroids.clone()
        loss_fn.eval()
        _ = loss_fn(torch.randn(32, 64))
        self.assertTrue(torch.equal(c_before, loss_fn.centroids))

        # Learnable centroids mode.
        l_learn = KVClusterabilityLoss(dim=64, n_clusters=8, learnable_centroids=True)
        self.assertIsInstance(l_learn.centroids, nn.Parameter)
        l_val = l_learn(torch.randn(16, 64))
        l_val.backward()
        self.assertIsNotNone(l_learn.centroids.grad)


class SkydiveBridgesTests(unittest.TestCase):
    def test_audio_and_vision_zero_drift_at_init(self) -> None:
        torch.manual_seed(3)
        audio_b = AudioLatentBridge(in_mels=80, hidden_size=896, n_tokens=16)
        vision_b = VisionLatentBridge(in_dim=768, hidden_size=896)
        self.assertEqual(float(audio_b.alpha.item()), 0.0)
        self.assertEqual(float(vision_b.alpha.item()), 0.0)

        text_h = torch.randn(2, 24, 896)
        mel_bct = torch.randn(2, 80, 100)
        mel_btc = mel_bct.transpose(1, 2)
        vis_patch = torch.randn(2, 16, 768)
        vis_pool = torch.randn(2, 768)

        self.assertEqual(float((audio_b(mel_bct, text_h) - text_h).abs().max().item()), 0.0)
        self.assertEqual(float((audio_b(mel_btc, text_h) - text_h).abs().max().item()), 0.0)
        self.assertEqual(float((vision_b(vis_patch, text_h) - text_h).abs().max().item()), 0.0)
        self.assertEqual(float((vision_b(vis_pool, text_h) - text_h).abs().max().item()), 0.0)

        # Gradients flow into alpha so bridges train immediately once un-frozen.
        audio_out = audio_b(mel_bct, text_h)
        audio_out.sum().backward()
        self.assertGreater(float(audio_b.alpha.grad.abs().sum().item()), 0.0)

        vision_out = vision_b(vis_patch, text_h)
        vision_out.sum().backward()
        self.assertGreater(float(vision_b.alpha.grad.abs().sum().item()), 0.0)

    def test_procrustes_warm_start_exact_and_dim_match(self) -> None:
        rng = np.random.default_rng(11)
        # Same-dim exact orthogonal + scale recovery.
        X = rng.standard_normal((128, 64))
        Q, _ = np.linalg.qr(rng.standard_normal((64, 64)))
        Y = 2.5 * (X @ Q)
        W, scale, stats = fit_procrustes_warm_start(X, Y)
        self.assertEqual(W.shape, (64, 64))
        self.assertAlmostEqual(scale, 2.5, places=4)
        self.assertGreater(stats["cosine_after"], 0.9999)
        self.assertLess(stats["orthogonal_err"], 1e-10)
        self.assertLess(stats["elapsed_ms"], 1000.0)

        # Cross-dim PCA + Procrustes (80 -> 896 and 768 -> 896).
        src_v = rng.standard_normal((64, 768))
        true_proj = rng.standard_normal((768, 896)) / math.sqrt(768)
        dst_v = src_v @ true_proj
        W_v, _, stats_v = fit_procrustes_warm_start(src_v, dst_v)
        self.assertEqual(W_v.shape, (768, 896))
        self.assertGreater(stats_v["cosine_gain"], 0.5)
        self.assertGreater(stats_v["cosine_after"], 0.95)
        self.assertLess(stats_v["elapsed_ms"], 1000.0)

    def test_video_bridge_zero_drift_and_warm_start(self) -> None:
        torch.manual_seed(5)
        vid_b = VideoLatentBridge(in_dim=768, hidden_size=1024, temporal_kernel=3)
        self.assertEqual(float(vid_b.alpha.item()), 0.0)
        text_h = torch.randn(2, 16, 1024)
        vid_f = torch.randn(2, 8, 768)
        self.assertEqual(float((vid_b(vid_f, text_h) - text_h).abs().max().item()), 0.0)
        vid_b(vid_f, text_h).sum().backward()
        self.assertGreater(float(vid_b.alpha.grad.abs().sum().item()), 0.0)

        rng = np.random.default_rng(19)
        src = rng.standard_normal((64, 768))
        proj = rng.standard_normal((768, 1024)) / math.sqrt(768)
        dst = src @ proj
        W, _, stats = fit_procrustes_warm_start(src, dst)
        self.assertEqual(W.shape, (768, 1024))
        self.assertGreater(stats["cosine_after"], 0.95)


class OmegaDecodeTests(unittest.TestCase):
    def test_certify_logits_topk_exact_and_slack(self) -> None:
        rng = np.random.default_rng(23)
        logits = rng.standard_normal(512)
        logits[137] += 6.0
        cert = certify_logits_topk(logits, k=1, scale_bits=16, slack_bits=0)
        self.assertTrue(cert["verified"])
        self.assertEqual(cert["argmax_cert"], 137)
        self.assertEqual(cert["evals_used"], 0)

        cert5 = certify_logits_topk(logits, k=5, scale_bits=16, slack_bits=4)
        self.assertTrue(cert5["verified"])
        self.assertTrue(cert5["top_k_covered"])
        self.assertIn(137, cert5["support"])

    def test_certified_envelope_sample_exact_law(self) -> None:
        import random

        exact = [1, 3, 6, 10]
        lo = [0, 2, 4, 8]
        hi = [3, 5, 8, 12]
        rng = random.Random(42)
        counts = [0, 0, 0, 0]
        n_draws = 4000
        for _ in range(n_draws):
            idx, seen = certified_envelope_sample(lo, hi, exact, rng=rng)
            self.assertIn(idx, (0, 1, 2, 3))
            self.assertGreaterEqual(seen, 0)
            counts[idx] += 1
        # Expected: [200, 600, 1200, 2000]
        for c, exp in zip(counts, [200, 600, 1200, 2000]):
            self.assertLess(abs(c - exp), 140)


class ExportStandaloneTests(unittest.TestCase):
    def test_export_standalone_and_peft_merge(self) -> None:
        class _PeftLikeWrapper:
            def __init__(self, inner: Qwen2ForCausalLM) -> None:
                self._inner = inner
                self.merged = False

            def merge_and_unload(self) -> Qwen2ForCausalLM:
                self.merged = True
                return self._inner

        priv_b64, pub_b64 = generate_ed25519_keypair()
        base = _mini_qwen2(hidden_size=128)
        wrapped = _PeftLikeWrapper(base)

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "standalone"
            res = export_tier1_standalone(
                wrapped,
                tokenizer=None,
                out_dir=out_dir,
                archive_v7=True,
                signing_key_b64=priv_b64,
            )
            self.assertTrue(wrapped.merged)
            self.assertTrue(res["merged_lora"])
            self.assertTrue((out_dir / "model.safetensors").is_file())
            self.assertTrue((out_dir / "config.json").is_file())
            self.assertTrue((out_dir / "model_v7.xeno").is_file())
            self.assertEqual((out_dir / "model_v7.xeno").read_bytes()[:4], b"XV7A")
            self.assertTrue(res["v7_archive"]["v7_bit_exact"])
            self.assertTrue(res["receipt_verification"]["valid"])

            # Verify SHA256SUMS entries match disk.
            for line in (out_dir / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
                digest, fname = line.split("  ", 1)
                actual = hashlib.sha256((out_dir / fname).read_bytes()).hexdigest()
                self.assertEqual(digest, actual)

            # Verify signed receipt with pinned public key.
            env = json.loads((out_dir / "xeno_release_receipt.json").read_text(encoding="utf-8"))
            self.assertTrue(verify_receipt(env, expected_public_key_b64=pub_b64)["valid"])

            # Stock transformers reload works with zero custom code.
            reloaded = AutoModelForCausalLM.from_pretrained(str(out_dir), trust_remote_code=False)
            self.assertEqual(reloaded.config.hidden_size, 128)
            del reloaded
            gc.collect()

    def test_export_streaming_bf16_save_dtype(self) -> None:
        base = _mini_qwen2(hidden_size=128)
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "bf16_export"
            res = export_tier1_standalone(
                base,
                tokenizer=None,
                out_dir=out_dir,
                archive_v7=True,
                save_dtype=torch.bfloat16,
            )
            self.assertTrue((out_dir / "model_v7.xeno").is_file())
            self.assertEqual((out_dir / "model_v7.xeno").read_bytes()[:4], b"XV7A")
            self.assertTrue(res["v7_archive"]["v7_bit_exact"])
            self.assertEqual(
                hashlib.sha256((out_dir / "model_v7.xeno").read_bytes()).hexdigest(),
                res["v7_archive"]["archive_sha256"],
            )


if __name__ == "__main__":
    unittest.main()
