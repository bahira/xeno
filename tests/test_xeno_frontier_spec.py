import tempfile
import unittest
from pathlib import Path
from xeno_frontier.spec import AdapterSpec, BackboneSpec, TrainingSpec, XenoFrontierSpec, from_mapping, inspect_hf_config
from xeno_frontier.dataset import validate_jsonl

class SpecTests(unittest.TestCase):
    def test_defaults(self):
        spec = XenoFrontierSpec("XENO-FRONTIER", "general", BackboneSpec("org/model"))
        self.assertEqual(spec.adapter.method, "lora")
        self.assertFalse(spec.xeno_features["custom_attention"])
    def test_reject_remote_code(self):
        with self.assertRaises(ValueError): BackboneSpec("org/model", trust_remote_code=True)
    def test_reject_custom_attention(self):
        with self.assertRaises(ValueError):
            XenoFrontierSpec("x", "general", BackboneSpec("org/model"), xeno_features={"custom_attention": True})
    def test_reject_invalid_training(self):
        with self.assertRaises(ValueError): TrainingSpec(sequence_length=0)
    def test_inspect_causal_config(self):
        r = inspect_hf_config({"architectures":["DemoForCausalLM"],"hidden_size":1024,"num_hidden_layers":12,"vocab_size":32000})
        self.assertEqual(r["hidden_size"], 1024)
        self.assertFalse(r["xeno_custom_attention_enabled"])
    def test_reject_non_causal(self):
        with self.assertRaises(ValueError): inspect_hf_config({"architectures":["CLIPModel"]})
    def test_mapping(self):
        s = from_mapping({"backbone":{"model_id":"org/model"},"adapter":{"target_modules":["q_proj","v_proj"]}})
        self.assertEqual(s.adapter.target_modules, ("q_proj","v_proj"))
    def test_dataset_digest(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"data.jsonl"; p.write_text('{"text":"hello world"}\n', encoding="utf-8")
            report=validate_jsonl(p)
            self.assertEqual(report.rows,1); self.assertEqual(report.characters,11); self.assertEqual(len(report.sha256),64)
    def test_bad_jsonl(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"bad.jsonl"; p.write_text("{bad}\n", encoding="utf-8")
            with self.assertRaises(ValueError): validate_jsonl(p)
    def test_empty_dataset(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"empty.jsonl"; p.write_text('{"text":"  "}\n', encoding="utf-8")
            with self.assertRaises(ValueError): validate_jsonl(p)

if __name__ == "__main__": unittest.main()
