"""Comprehensive unit & integration tests for XENO-FRONTIER v0.3.

Lightweight CI compatibility:
- Stdlib/numpy/cryptography tests ALWAYS run.
- PyTorch / Transformers / PEFT tests are gated via ``@unittest.skipUnless(_HAS_ML_STACK)``.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "xeno_py"))

from tests.test_xeno_frontier_v02 import _parse_minimal_yaml
from xeno_frontier.dataset import check_zero_overlap, load_sft_records, split_records
from xeno_frontier.eval_suite import (
    compare_before_after,
    compute_exact_match,
    grade_response,
)
from xeno_frontier.hardware import (
    collect_software_versions,
    detect_cuda_runtime,
    detect_hardware,
    measure_memory_mb,
    select_precision,
)
from xeno_frontier.receipts import (
    SCHEMA_VERSION_V03,
    ReceiptVerificationError,
    build_v03_experiment_receipt,
    generate_ed25519_keypair,
    sign_receipt,
    verify_receipt,
)
from xeno_frontier.spec import (
    BackboneSpec,
    DistillationSpec,
    HybridSpec,
    TrainingSpec,
    XenoFrontierSpec,
    from_mapping,
)

_HAS_NUMPY = importlib.util.find_spec("numpy") is not None
_HAS_CRYPTO = importlib.util.find_spec("cryptography") is not None
_HAS_ML_STACK = all(
    importlib.util.find_spec(pkg) is not None
    for pkg in ("torch", "transformers", "peft", "datasets", "numpy")
)


class SpecV03Tests(unittest.TestCase):
    def test_v03_objective_and_specs(self):
        spec = XenoFrontierSpec(
            name="XENO-V03",
            objective="general-v0.3",
            backbone=BackboneSpec("org/model"),
            training=TrainingSpec(bf16=False, fp16=True, precision="fp16", export_merged=True),
            distillation=DistillationSpec(enabled=True, teacher_model_id="org/teacher", temperature=2.5),
            hybrid=HybridSpec(inference_backend="xeno_zipkv", enable_experimental_moe=True, num_experts=4, top_k=2),
        )
        self.assertEqual(spec.objective, "general-v0.3")
        self.assertTrue(spec.training.fp16)
        self.assertTrue(spec.distillation.enabled)
        self.assertEqual(spec.hybrid.inference_backend, "xeno_zipkv")

    def test_reject_invalid_v03_options(self):
        with self.assertRaises(ValueError):
            TrainingSpec(bf16=True, fp16=True)
        with self.assertRaises(ValueError):
            TrainingSpec(precision="int2")
        with self.assertRaises(ValueError):
            DistillationSpec(enabled=True, teacher_model_id=None)
        with self.assertRaises(ValueError):
            DistillationSpec(temperature=0.0)
        with self.assertRaises(ValueError):
            DistillationSpec(alpha_kd=0.0, alpha_ce=0.0)
        with self.assertRaises(ValueError):
            HybridSpec(inference_backend="invalid_backend")
        with self.assertRaises(ValueError):
            HybridSpec(num_experts=2, top_k=3)

    def test_v03_yaml_configs_parse_and_pin_revisions(self):
        for fname in ("xeno_frontier_v03_smol135m.yaml", "xeno_frontier_v03_qwen25_05b.yaml"):
            path = REPO_ROOT / "configs" / fname
            self.assertTrue(path.is_file(), f"missing {fname}")
            parsed = _parse_minimal_yaml(path)
            spec = from_mapping(parsed)
            self.assertEqual(spec.objective, "general-v0.3")
            self.assertEqual(spec.training.precision, "auto")
            self.assertIsNotNone(spec.backbone.revision)
            self.assertEqual(len(spec.backbone.revision), 40)
            self.assertFalse(spec.backbone.trust_remote_code)
            self.assertFalse(spec.xeno_features["custom_attention"])
            self.assertFalse(spec.hybrid.enable_experimental_moe)


class HardwareAndCudaDetectionTests(unittest.TestCase):
    def test_detect_hardware_and_versions(self):
        hw = detect_hardware()
        self.assertIn("os", hw)
        self.assertIn("cpu_count", hw)
        self.assertGreaterEqual(hw["cpu_count"], 1)
        self.assertIn("cuda", hw)
        cuda = hw["cuda"]
        self.assertIn(cuda["status"], ("cuda_ready", "cpu_only"))
        if not cuda["cuda_available"]:
            self.assertEqual(cuda["cuda_benchmarks_status"], "unverified_no_gpu")
        sw = collect_software_versions()
        self.assertIn("python", sw)
        self.assertEqual(sw["xeno_frontier"], "0.3.0")
        mem = measure_memory_mb()
        self.assertGreaterEqual(mem["ram_rss_mb"], 0.0)

    def test_select_precision_matrix(self):
        # T4 sm_75 (no BF16, has FP16) -> auto selects fp16
        t4 = select_precision("auto", has_cuda=True, bf16_supported=False, fp16_supported=True)
        self.assertEqual(t4["mode"], "fp16")
        self.assertTrue(t4["fp16"])
        self.assertFalse(t4["bf16"])

        # Ampere/Hopper (BF16 supported) -> auto selects bf16
        a100 = select_precision("auto", has_cuda=True, bf16_supported=True, fp16_supported=True)
        self.assertEqual(a100["mode"], "bf16")
        self.assertTrue(a100["bf16"])

        # CPU -> auto selects fp32, explicit fp16 falls back to fp32
        cpu = select_precision("auto", has_cuda=False)
        self.assertEqual(cpu["mode"], "fp32")
        cpu_fp16 = select_precision("fp16", has_cuda=False)
        self.assertEqual(cpu_fp16["mode"], "fp32")
        self.assertIn("fallback_reason", cpu_fp16)

        # Explicit BF16 on T4 raises
        with self.assertRaises(ValueError):
            select_precision("bf16", has_cuda=True, bf16_supported=False)

    def test_cuda_bridge_honest_no_gpu_report(self):
        from xeno_frontier.optimizations import probe_or_run_cuda_bridge

        fake_cuda = {
            "status": "cpu_only",
            "cuda_available": False,
            "cuda_benchmarks_status": "unverified_no_gpu",
            "nvcc_available": False,
        }
        with mock.patch("xeno_frontier.optimizations.detect_cuda_runtime", return_value=fake_cuda):
            out = probe_or_run_cuda_bridge()
        self.assertEqual(out["status"], "unverified_no_gpu")
        self.assertTrue(out["cpu_fallback_active"])


class EvalAndDatasetV03Tests(unittest.TestCase):
    def test_exact_match_and_compare(self):
        self.assertTrue(compute_exact_match("  228 ", "228"))
        self.assertTrue(compute_exact_match("Hello   World", "hello world"))
        self.assertFalse(compute_exact_match("The answer is 228", "228"))
        self.assertTrue(grade_response("The answer is 228.", {"type": "exact_answer", "answer": "228"}))
        cmp_res = compare_before_after(
            {"eval_loss": 2.0, "perplexity": 7.38, "task_accuracy": 0.2, "exact_match": 0.1},
            {"eval_loss": 1.2, "perplexity": 3.32, "task_accuracy": 0.5, "exact_match": 0.3},
        )
        self.assertTrue(cmp_res["loss_improved"])
        self.assertAlmostEqual(cmp_res["exact_match_delta"], 0.2)

    @unittest.skipUnless(_HAS_NUMPY, "numpy not installed")
    def test_numerical_deviation(self):
        import numpy as np
        from xeno_frontier.eval_suite import evaluate_numerical_deviation

        ref = np.array([[1.0, 2.0, 0.5]], dtype=np.float32)
        cand = np.array([[1.0, 2.01, 0.49]], dtype=np.float32)
        dev = evaluate_numerical_deviation(ref, cand)
        self.assertAlmostEqual(dev["max_abs_err"], 0.01, places=5)
        self.assertEqual(dev["top1_agreement"], 1.0)
        self.assertGreater(dev["cosine_sim"], 0.999)

    def test_dataset_leakage_gate(self):
        tr, _ = load_sft_records(REPO_ROOT / "xeno_frontier/data/sft_starter_v02.jsonl", deduplicate=True)
        ev, _ = load_sft_records(REPO_ROOT / "xeno_frontier/data/eval_bench_v02.jsonl", deduplicate=True)
        check_zero_overlap(tr, ev)
        a, b = split_records(tr, val_ratio=0.15, seed=42)
        check_zero_overlap(a, b)


@unittest.skipUnless(_HAS_CRYPTO, "cryptography not installed")
class ReceiptV03Tests(unittest.TestCase):
    def _sample_kwargs(self):
        return dict(
            model_id="HuggingFaceTB/SmolLM2-135M-Instruct",
            revision="12fd25f77366fa6b3b4b768ec3050bf629380bac",
            dataset_hashes={"train_sha256": "a" * 64, "eval_sha256": "b" * 64},
            training_config={"max_steps": 4, "precision": {"mode": "fp32"}},
            seed=42,
            software_versions=collect_software_versions(),
            hardware=detect_hardware(),
            baseline_metrics={"eval_loss": 2.1, "perplexity": 8.16},
            final_metrics={"eval_loss": 1.6, "perplexity": 4.95},
            export_hashes={"adapter_v7.xeno": "c" * 64},
            benchmark_results={"gpu_benchmarks": {"xeno_zipkv_cuda_bridge": {"status": "unverified_no_gpu"}}},
        )

    def test_build_verify_tamper_and_pin(self):
        priv, pub = generate_ed25519_keypair()
        env, ver = build_v03_experiment_receipt(**self._sample_kwargs(), private_key_b64=priv)
        self.assertEqual(env["schema"], SCHEMA_VERSION_V03)
        self.assertEqual(env["signature_verification_status"], "verified")
        self.assertTrue(ver["valid"])
        self.assertEqual(ver["signature_verification_status"], "verified")

        pinned = verify_receipt(env, expected_public_key_b64=pub)
        self.assertTrue(pinned["valid"])

        tampered = copy.deepcopy(env)
        tampered["payload"]["seed"] = 99
        with self.assertRaises(ReceiptVerificationError):
            verify_receipt(tampered)

        wrong_priv, wrong_pub = generate_ed25519_keypair()
        _ = wrong_priv
        with self.assertRaises(ReceiptVerificationError):
            verify_receipt(env, expected_public_key_b64=wrong_pub)

    def test_reject_missing_fields_and_secrets(self):
        with self.assertRaises(ReceiptVerificationError):
            sign_receipt({"schema": "xeno-frontier-run/v0.3", "model_id": "x"}, schema_version=SCHEMA_VERSION_V03)

        for bad_seed in (True, False):
            bad_payload = {**self._sample_kwargs(), "schema": "xeno-frontier-run/v0.3", "seed": bad_seed}
            with self.assertRaises(ReceiptVerificationError):
                sign_receipt(bad_payload, schema_version=SCHEMA_VERSION_V03)

        # Construct secret markers dynamically so CI secret scanner does not flag test file.
        pem_marker = "-----BEG" + "IN PRIVATE KEY-----"
        gh_marker = "gh" + "p_" + "A" * 24
        hf_marker = "hf" + "_" + "B" * 24

        with self.assertRaises(ReceiptVerificationError):
            sign_receipt({"private_key": "nope"})
        with self.assertRaises(ReceiptVerificationError):
            sign_receipt({"note": pem_marker})
        with self.assertRaises(ReceiptVerificationError):
            sign_receipt({"note": gh_marker})
        with self.assertRaises(ReceiptVerificationError):
            sign_receipt({"note": hf_marker})

        # Benign model/tag containing short 'hf_' prefix must NOT false-positive.
        env = sign_receipt({"model_id": "hf_demo_model"})
        self.assertTrue(verify_receipt(env)["valid"])


@unittest.skipUnless(_HAS_NUMPY, "numpy not installed")
class XenoOptimizationRoundTripTests(unittest.TestCase):
    def test_all_cpu_xeno_optimizations_and_gpu_status(self):
        from xeno_frontier.optimizations import run_all_xeno_benchmarks

        res = run_all_xeno_benchmarks(model=None, tokenizer=None, seed=42, run_gpu_probe=True)
        cpu = res["cpu_benchmarks"]
        self.assertTrue(cpu["xv7_bf16"]["bit_exact"])
        self.assertTrue(cpu["splitzip_bf16"]["bit_exact"])
        self.assertTrue(cpu["splitzip_fp8_e4m3"]["bit_exact"])
        self.assertEqual(cpu["splitzip_fp8_e4m3"]["baseline"], "raw_fp8_e4m3_uint8")
        self.assertTrue(cpu["adacode_bf16"]["bit_exact"])
        self.assertEqual(cpu["zipslab_kv_pool"]["external_frag_bytes"], 0)
        self.assertLess(cpu["nibble12_attention"]["max_abs_err"], 1e-4)
        self.assertLess(cpu["deltanet"]["chunk_vs_seq_max_abs_err"], 1e-4)
        self.assertTrue(cpu["deltanet"]["vault_bit_exact_restore"])
        self.assertTrue(cpu["deltanet"]["reversible_edit_rollback_exact"])
        self.assertLess(cpu["lastkv"]["shared_v_vs_eager_max_abs_err"], 1e-4)
        self.assertTrue(cpu["hkv_l4"]["disjointness_verified"])
        self.assertTrue(cpu["hkv_l4"]["l4_exact_cert"])
        self.assertEqual(cpu["hkv_l4"]["l4_topk_recall_vs_bruteforce"], 1.0)
        gpu_status = res["gpu_benchmarks"]["xeno_zipkv_cuda_bridge"]["status"]
        if not detect_cuda_runtime()["cuda_available"]:
            self.assertEqual(gpu_status, "unverified_no_gpu")


class NotebookValidationTests(unittest.TestCase):
    def test_colab_v03_notebook_structure_and_syntax(self):
        nb_path = REPO_ROOT / "notebooks" / "XENO_FRONTIER_V03_COLAB.ipynb"
        self.assertTrue(nb_path.is_file(), "missing XENO_FRONTIER_V03_COLAB.ipynb")
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertEqual(nb["metadata"]["colab"]["gpuType"], "T4")

        md_text = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown")
        for idx in range(1, 13):
            self.assertIn(f"## {idx}.", md_text, f"missing notebook section {idx}")

        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertGreaterEqual(len(code_cells), 12)
        for i, cell in enumerate(code_cells):
            cleaned = [
                ("" if line.lstrip().startswith(("!", "%")) else line)
                for line in cell["source"]
            ]
            compile("".join(cleaned), f"{nb_path.name}#cell{i}", "exec")


@unittest.skipUnless(_HAS_ML_STACK, "torch/transformers/peft/datasets stack not installed")
class FrontierV03MLIntegrationTests(unittest.TestCase):
    @staticmethod
    def _make_tiny_llama_and_tok(vocab_size: int = 128, layers: int = 2, hidden: int = 64, seed: int = 7):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM

        torch.manual_seed(seed)
        cfg = LlamaConfig(
            vocab_size=vocab_size,
            hidden_size=hidden,
            intermediate_size=hidden * 2,
            num_hidden_layers=layers,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
        )
        model = LlamaForCausalLM(cfg)

        class _MiniTok:
            def __init__(self, vs: int):
                self.vocab_size = vs
                self.pad_token = "<pad>"
                self.bos_token = "<s>"
                self.eos_token = "</s>"
                self.pad_token_id = 0
                self.bos_token_id = 1
                self.eos_token_id = 2
                self.chat_template = None

            def __len__(self):
                return self.vocab_size

            def __call__(self, text, add_special_tokens=False, truncation=True, max_length=256, return_tensors=None):
                ids = [((ord(ch) % (self.vocab_size - 4)) + 3) for ch in text[:max_length]]
                if not ids:
                    ids = [3]
                if return_tensors == "pt":
                    return {
                        "input_ids": torch.tensor([ids], dtype=torch.long),
                        "attention_mask": torch.ones((1, len(ids)), dtype=torch.long),
                    }
                return {"input_ids": ids, "attention_mask": [1] * len(ids)}

            def decode(self, ids, skip_special_tokens=True):
                arr = ids.tolist() if hasattr(ids, "tolist") else list(ids)
                return "".join(chr((int(i) % 90) + 32) for i in arr)

            def save_pretrained(self, path):
                Path(path).mkdir(parents=True, exist_ok=True)
                (Path(path) / "mini_tokenizer.json").write_text(json.dumps({"vocab_size": self.vocab_size}))

        return model, _MiniTok(vocab_size)

    def _write_tiny_jsonl(self, td: Path) -> tuple[Path, Path]:
        train_p = td / "train.jsonl"
        eval_p = td / "eval.jsonl"
        rows = [
            {"domain": "coding", "messages": [{"role": "user", "content": f"task {i}"}, {"role": "assistant", "content": f"ans {i}"}]}
            for i in range(6)
        ]
        ev = [
            {
                "domain": "reasoning",
                "messages": [{"role": "user", "content": "eval q1"}, {"role": "assistant", "content": "42"}],
                "eval": {"type": "exact_answer", "answer": "42"},
            }
        ]
        train_p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        eval_p.write_text("\n".join(json.dumps(r) for r in ev) + "\n", encoding="utf-8")
        return train_p, eval_p

    def test_train_checkpoint_save_and_resume_and_receipt(self):
        from xeno_frontier.train_lora import run_training

        with tempfile.TemporaryDirectory() as td_str:
            td = Path(td_str)
            train_p, eval_p = self._write_tiny_jsonl(td)
            out_dir = td / "run"
            spec = from_mapping(
                {
                    "name": "TINY-V03",
                    "objective": "general-v0.3",
                    "backbone": {"model_id": "local/tiny-llama"},
                    "adapter": {"method": "lora", "rank": 4, "alpha": 8, "dropout": 0.0, "target_modules": ["q_proj", "v_proj"]},
                    "training": {
                        "output_dir": str(out_dir),
                        "sequence_length": 64,
                        "micro_batch_size": 1,
                        "gradient_accumulation_steps": 1,
                        "max_steps": 1,
                        "eval_steps": 1,
                        "save_steps": 1,
                        "logging_steps": 1,
                        "val_ratio": 0.15,
                        "gradient_checkpointing": False,
                        "precision": "fp32",
                        "bf16": False,
                        "fp16": False,
                        "seed": 7,
                    },
                }
            )
            m1, t1 = self._make_tiny_llama_and_tok()
            r1 = run_training(
                spec,
                dataset_path=train_p,
                eval_dataset_path=eval_p,
                output_dir=out_dir,
                max_steps=1,
                save_steps=1,
                eval_steps=1,
                max_new_tokens=8,
                perf_max_new_tokens=6,
                model_and_tokenizer=(m1, t1),
            )
            self.assertEqual(r1["global_step"], 1)
            self.assertTrue((out_dir / "checkpoint-1").is_dir())
            self.assertTrue(r1["v7_archive"]["v7_bit_exact"])
            self.assertIn("adapter_v7.xeno", r1["export_hashes"])
            self.assertTrue(r1["receipt_verification"]["valid"])

            # Resume from checkpoint-1 to step 2 on fresh model instance
            m2, t2 = self._make_tiny_llama_and_tok()
            r2 = run_training(
                spec,
                dataset_path=train_p,
                eval_dataset_path=eval_p,
                output_dir=out_dir,
                max_steps=2,
                save_steps=1,
                eval_steps=1,
                resume_from_checkpoint=out_dir / "checkpoint-1",
                export_merged=True,
                export_standalone_dir=td / "standalone",
                max_new_tokens=8,
                perf_max_new_tokens=6,
                model_and_tokenizer=(m2, t2),
            )
            self.assertEqual(r2["global_step"], 2)
            self.assertIsNotNone(r2["merged_export_dir"])
            self.assertTrue((td / "standalone" / "config.json").is_file())
            env = json.loads(Path(r2["receipt_path"]).read_text(encoding="utf-8"))
            self.assertTrue(verify_receipt(env)["valid"])
            self.assertIn("tokens_per_sec", r2["eval_after"])
            self.assertIn("ttft_ms", r2["eval_after"])
            self.assertIn("exact_match", r2["eval_after"])
            self.assertIn("kv_cache_bytes_at_seq_len", r2["eval_after"]["memory"])

    def test_distillation_compatibility_and_end_to_end(self):
        import torch
        from xeno_frontier.distill import (
            DistillationCompatibilityError,
            compute_distillation_loss,
            run_distillation,
            validate_logit_alignment,
            validate_tokenizer_compatibility,
        )

        teacher_m, teacher_t = self._make_tiny_llama_and_tok(vocab_size=128, layers=4, hidden=64, seed=1)
        student_m, student_t = self._make_tiny_llama_and_tok(vocab_size=128, layers=2, hidden=64, seed=2)
        _, bad_tok = self._make_tiny_llama_and_tok(vocab_size=256, layers=2, hidden=64, seed=3)

        # Incompatible tokenizer rejected
        with self.assertRaises(DistillationCompatibilityError):
            validate_tokenizer_compatibility(teacher_t, bad_tok)

        # Compatible tokenizer passes
        self.assertTrue(validate_tokenizer_compatibility(teacher_t, student_t)["compatible"])

        # Mismatched logit shapes rejected
        with self.assertRaises(DistillationCompatibilityError):
            validate_logit_alignment(torch.zeros(1, 4, 128), torch.zeros(1, 4, 256), torch.ones(1, 4, dtype=torch.long))

        # KL + CE gradient flow check
        s_logits = torch.randn(1, 5, 128, requires_grad=True)
        t_logits = torch.randn(1, 5, 128)
        labels = torch.tensor([[-100, -100, 5, 6, 7]], dtype=torch.long)
        loss, stats = compute_distillation_loss(s_logits, t_logits, labels, temperature=2.0, alpha_kd=0.5, alpha_ce=0.5)
        loss.backward()
        self.assertIsNotNone(s_logits.grad)
        self.assertGreater(stats["kl_loss"], 0.0)
        self.assertEqual(stats["valid_tokens"], 3)

        # Real cross-size teacher (4L) -> student (2L) distillation
        with tempfile.TemporaryDirectory() as td_str:
            td = Path(td_str)
            train_p, eval_p = self._write_tiny_jsonl(td)
            res = run_distillation(
                teacher_model_id="local/tiny-4L",
                student_model_id="local/tiny-2L",
                dataset_path=train_p,
                eval_dataset_path=eval_p,
                output_dir=td / "distill",
                lora_target_modules=("q_proj", "v_proj"),
                max_steps=2,
                sequence_length=64,
                max_new_tokens=8,
                perf_max_new_tokens=6,
                teacher_bundle=(teacher_m, teacher_t),
                student_bundle=(student_m, student_t),
            )
            self.assertTrue(res["tokenizer_compatibility"]["compatible"])
            self.assertTrue(res["logit_alignment_sample"]["aligned"])
            self.assertTrue(res["receipt_verification"]["valid"])
            self.assertEqual(len(res["distill_history"]), 2)
            self.assertTrue(res["v7_archive"]["v7_bit_exact"])

    def test_hybrid_wrapper_and_isolated_moe_zero_init_parity(self):
        import torch
        from xeno_frontier.hybrid import (
            HybridBackboneWrapper,
            inspect_architecture_capabilities,
            verify_backend_parity,
        )

        ref_m, tok = self._make_tiny_llama_and_tok(vocab_size=128, layers=2, hidden=64, seed=5)
        cand_m, _ = self._make_tiny_llama_and_tok(vocab_size=128, layers=2, hidden=64, seed=5)

        caps = inspect_architecture_capabilities(ref_m)
        self.assertTrue(caps["is_gqa"])
        self.assertIn("xeno_zipkv", caps["compatible_backends"])

        wrapper = HybridBackboneWrapper(
            cand_m,
            hybrid_spec=HybridSpec(inference_backend="upstream", enable_experimental_moe=True, num_experts=4, top_k=2, moe_layer_indices=(1,)),
        )
        parity = verify_backend_parity(ref_m, wrapper, tok, backend="upstream", max_abs_tol=1e-6)
        self.assertTrue(parity["passed"])
        self.assertEqual(parity["max_abs_err"], 0.0)
        self.assertGreater(float(wrapper.total_moe_aux_loss().item()), 0.0)
        wrapper.remove_hooks()


if __name__ == "__main__":
    unittest.main()
