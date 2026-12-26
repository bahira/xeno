import tempfile
import unittest
from pathlib import Path

from xeno_frontier.dataset import validate_jsonl
from xeno_frontier.spec import (
    AdapterSpec,
    BackboneSpec,
    TrainingSpec,
    XenoFrontierSpec,
    from_mapping,
    inspect_hf_config,
)


class SpecTests(unittest.TestCase):
    def test_defaults(self):
        spec = XenoFrontierSpec("XENO-FRONTIER", "general", BackboneSpec("org/model"))
        self.assertEqual(spec.adapter.method, "lora")
        self.assertFalse(spec.xeno_features["custom_attention"])
        self.assertTrue(spec.training.assistant_only_loss)
        self.assertEqual(spec.training.eval_steps, 50)

    def test_objective_v02_allowed(self):
        spec = XenoFrontierSpec("XENO-FRONTIER", "general-v0.2", BackboneSpec("org/model"))
        self.assertEqual(spec.objective, "general-v0.2")

    def test_reject_unknown_objective(self):
        with self.assertRaises(ValueError):
            XenoFrontierSpec("x", "unsupported", BackboneSpec("org/model"))

    def test_reject_remote_code(self):
        with self.assertRaises(ValueError):
            BackboneSpec("org/model", trust_remote_code=True)

    def test_reject_custom_attention(self):
        with self.assertRaises(ValueError):
            XenoFrontierSpec(
                "x",
                "general",
                BackboneSpec("org/model"),
                xeno_features={"custom_attention": True},
            )

    def test_reject_invalid_training(self):
        with self.assertRaises(ValueError):
            TrainingSpec(sequence_length=0)
        with self.assertRaises(ValueError):
            TrainingSpec(eval_steps=0)
        with self.assertRaises(ValueError):
            TrainingSpec(logging_steps=0)
        with self.assertRaises(ValueError):
            TrainingSpec(save_steps=0)
        with self.assertRaises(ValueError):
            TrainingSpec(val_ratio=0.5)
        with self.assertRaises(ValueError):
            TrainingSpec(val_ratio=-0.01)

    def test_inspect_causal_config(self):
        r = inspect_hf_config(
            {
                "architectures": ["DemoForCausalLM"],
                "hidden_size": 1024,
                "num_hidden_layers": 12,
                "vocab_size": 32000,
            }
        )
        self.assertEqual(r["hidden_size"], 1024)
        self.assertEqual(r["config_source"], "root")
        self.assertFalse(r["is_hybrid_attention"])
        self.assertFalse(r["xeno_custom_attention_enabled"])

    def test_inspect_nested_conditional_generation_hybrid_config(self):
        r = inspect_hf_config(
            {
                "architectures": ["Qwen3_5MoeForConditionalGeneration"],
                "model_type": "qwen3_5_moe",
                "text_config": {
                    "hidden_size": 2048,
                    "num_hidden_layers": 40,
                    "vocab_size": 248320,
                    "max_position_embeddings": 262144,
                    "layer_types": ["linear_attention"] * 30 + ["full_attention"] * 10,
                },
            }
        )
        self.assertEqual(r["config_source"], "text_config")
        self.assertEqual(r["hidden_size"], 2048)
        self.assertEqual(r["num_hidden_layers"], 40)
        self.assertTrue(r["is_hybrid_attention"])
        self.assertEqual(
            r["layer_types_summary"], {"full_attention": 10, "linear_attention": 30}
        )
        self.assertFalse(r["xeno_custom_attention_enabled"])

    def test_reject_non_causal(self):
        with self.assertRaises(ValueError):
            inspect_hf_config({"architectures": ["CLIPModel"]})

    def test_reject_missing_nested_dims(self):
        with self.assertRaises(ValueError):
            inspect_hf_config({"architectures": ["FooForConditionalGeneration"], "text_config": {}})

    def test_mapping_converts_lists_to_tuples(self):
        s = from_mapping(
            {
                "objective": "general-v0.2",
                "backbone": {
                    "model_id": "org/model",
                    "expected_architectures": ["ForCausalLM", "ForConditionalGeneration"],
                },
                "adapter": {"target_modules": ["q_proj", "v_proj"]},
                "training": {"eval_steps": 8, "val_ratio": 0.15, "assistant_only_loss": True},
            }
        )
        self.assertEqual(s.adapter.target_modules, ("q_proj", "v_proj"))
        self.assertEqual(
            s.backbone.expected_architectures, ("ForCausalLM", "ForConditionalGeneration")
        )
        self.assertEqual(s.training.eval_steps, 8)
        self.assertAlmostEqual(s.training.val_ratio, 0.15)

    def test_reject_missing_backbone(self):
        with self.assertRaises(ValueError):
            from_mapping({"name": "bad"})

    def test_dataset_digest(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "data.jsonl"
            p.write_text('{"text":"hello world"}\n', encoding="utf-8")
            report = validate_jsonl(p)
            self.assertEqual(report.rows, 1)
            self.assertEqual(report.characters, 11)
            self.assertEqual(len(report.sha256), 64)

    def test_bad_jsonl(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bad.jsonl"
            p.write_text("{bad}\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_jsonl(p)

    def test_empty_dataset(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "empty.jsonl"
            p.write_text('{"text":"  "}\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_jsonl(p)


if __name__ == "__main__":
    unittest.main()
