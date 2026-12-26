"""Stdlib-only unit tests for XENO-FRONTIER v0.2 datasets, grading, configs, and inspector."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from xeno_frontier.dataset import (
    check_zero_overlap,
    load_sft_records,
    render_chat_example,
    split_records,
    tokenize_sft_record,
)
from xeno_frontier.eval_suite import compare_before_after, grade_response
from xeno_frontier.inspect_checkpoint import inspect_remote_checkpoint
from xeno_frontier.spec import from_mapping

REPO_ROOT = Path(__file__).resolve().parent.parent


def _parse_minimal_yaml(path: Path) -> dict:
    root: dict = {}
    stack: list[tuple[int, dict]] = [(-1, root)]
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip() or ":" not in line:
            continue
        indent = len(line) - len(line.lstrip(" "))
        key, val = line.strip().split(":", 1)
        key, val = key.strip(), val.strip()
        while stack and indent <= stack[-1][0]:
            stack.pop()
        if not val:
            node: dict = {}
            stack[-1][1][key] = node
            stack.append((indent, node))
        elif val.startswith("[") and val.endswith("]"):
            items = [x.strip().strip("\"'") for x in val[1:-1].split(",") if x.strip()]
            stack[-1][1][key] = items
        elif val.lower() == "null":
            stack[-1][1][key] = None
        elif val.lower() in ("true", "false"):
            stack[-1][1][key] = val.lower() == "true"
        elif val.startswith(("\"", "'")) and val.endswith(("\"", "'")):
            stack[-1][1][key] = val[1:-1]
        else:
            try:
                stack[-1][1][key] = int(val)
            except ValueError:
                try:
                    stack[-1][1][key] = float(val)
                except ValueError:
                    stack[-1][1][key] = val
    return root


class _FakeTokenizer:
    """Minimal word-level tokenizer for testing assistant-only masking without HF deps."""

    chat_template = None

    def __call__(self, text: str, add_special_tokens: bool = False, truncation: bool = True, max_length: int = 512):
        toks = [abs(hash(w)) % 10000 + 1 for w in text.split()][:max_length]
        return {"input_ids": toks, "attention_mask": [1] * len(toks)}


class FrontierV02Tests(unittest.TestCase):
    def test_starter_and_eval_datasets_valid_and_disjoint(self):
        train_path = REPO_ROOT / "xeno_frontier" / "data" / "sft_starter_v02.jsonl"
        eval_path = REPO_ROOT / "xeno_frontier" / "data" / "eval_bench_v02.jsonl"
        train_recs, train_rep = load_sft_records(train_path, deduplicate=True)
        eval_recs, eval_rep = load_sft_records(eval_path, deduplicate=True)

        self.assertEqual(train_rep.rows, 48)
        self.assertEqual(train_rep.duplicates_removed, 0)
        self.assertEqual(train_rep.domains, {"coding": 16, "language": 16, "reasoning": 16})

        self.assertEqual(eval_rep.rows, 15)
        self.assertEqual(eval_rep.duplicates_removed, 0)
        self.assertEqual(eval_rep.domains, {"coding": 5, "language": 5, "reasoning": 5})
        self.assertTrue(all(isinstance(r.get("eval"), dict) for r in eval_recs))

        check_zero_overlap(train_recs, eval_recs)

    def test_dedup_and_overlap_rejection(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "dup.jsonl"
            row = {
                "domain": "reasoning",
                "messages": [
                    {"role": "user", "content": "What is 2+2?"},
                    {"role": "assistant", "content": "4"},
                ],
            }
            dup = {
                "domain": "reasoning",
                "messages": [
                    {"role": "user", "content": "  what is 2+2?  "},
                    {"role": "assistant", "content": "4 "},
                ],
            }
            p.write_text(json.dumps(row) + "\n" + json.dumps(dup) + "\n", encoding="utf-8")
            recs, rep = load_sft_records(p, deduplicate=True)
            self.assertEqual(rep.rows, 1)
            self.assertEqual(rep.duplicates_removed, 1)
            with self.assertRaises(ValueError):
                check_zero_overlap(recs, recs)

    def test_deterministic_split_zero_overlap(self):
        train_path = REPO_ROOT / "xeno_frontier" / "data" / "sft_starter_v02.jsonl"
        recs, _ = load_sft_records(train_path, deduplicate=True)
        tr1, va1 = split_records(recs, val_ratio=0.15, seed=42)
        tr2, va2 = split_records(recs, val_ratio=0.15, seed=42)
        self.assertEqual([r["id"] for r in tr1], [r["id"] for r in tr2])
        self.assertEqual([r["id"] for r in va1], [r["id"] for r in va2])
        self.assertGreater(len(va1), 0)
        check_zero_overlap(tr1, va1)

    def test_assistant_only_label_masking(self):
        tok = _FakeTokenizer()
        rec = {
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "ask question"},
                {"role": "assistant", "content": "short answer"},
            ]
        }
        enc = tokenize_sft_record(rec, tok, max_length=64, assistant_only_loss=True)
        prompt_text = render_chat_example(rec["messages"][:-1], tok, add_generation_prompt=True)
        prompt_len = len(tok(prompt_text)["input_ids"])
        self.assertEqual(enc["labels"][:prompt_len], [-100] * prompt_len)
        self.assertEqual(enc["labels"][prompt_len:], enc["input_ids"][prompt_len:])

    def test_grade_response_modes_and_comparison(self):
        self.assertTrue(grade_response("The answer is 228.", {"type": "exact_answer", "answer": "228"}))
        self.assertFalse(grade_response("The answer is 2280.", {"type": "exact_answer", "answer": "228"}))
        self.assertTrue(
            grade_response("def double(n):\n    return 2*n", {"type": "must_contain_all", "substrings": ["def double", "return"]})
        )
        self.assertFalse(
            grade_response("def double(n): pass", {"type": "must_contain_all", "substrings": ["def double", "return"]})
        )
        self.assertTrue(
            grade_response("```json\n{\"ok\": true, \"count\": 7}\n```", {"type": "json_fields", "fields": {"ok": True, "count": 7}})
        )
        self.assertFalse(
            grade_response("{\"ok\": false, \"count\": 7}", {"type": "json_fields", "fields": {"ok": True, "count": 7}})
        )

        cmp_res = compare_before_after(
            {"eval_loss": 1.5, "perplexity": 4.48, "task_accuracy": 0.4},
            {"eval_loss": 0.9, "perplexity": 2.46, "task_accuracy": 0.6},
        )
        self.assertTrue(cmp_res["loss_improved"])
        self.assertAlmostEqual(cmp_res["eval_loss_delta"], -0.6)
        self.assertAlmostEqual(cmp_res["task_accuracy_delta"], 0.2)

    def test_all_configs_parse_and_pin_revisions(self):
        expected_configs = (
            "xeno_frontier_smol135m.yaml",
            "xeno_frontier_qwen25_05b.yaml",
            "xeno_frontier_hybrid.yaml",
        )
        for name in expected_configs:
            path = REPO_ROOT / "configs" / name
            self.assertTrue(path.is_file(), f"missing config {name}")
            spec = from_mapping(_parse_minimal_yaml(path))
            self.assertFalse(spec.backbone.trust_remote_code)
            self.assertFalse(spec.xeno_features["custom_attention"])
            self.assertIsNotNone(spec.backbone.revision)
            self.assertEqual(len(spec.backbone.revision), 40)

    def test_inspect_remote_checkpoint_mocked(self):
        def fake_fetch(url: str, timeout: float = 20.0, token: str | None = None):
            if "/api/models/" in url:
                return {
                    "sha": "a" * 40,
                    "gated": False,
                    "cardData": {"license": "apache-2.0"},
                }
            if url.endswith("/config.json"):
                return {
                    "architectures": ["Qwen3_5MoeForConditionalGeneration"],
                    "model_type": "qwen3_5_moe",
                    "text_config": {
                        "hidden_size": 2048,
                        "num_hidden_layers": 40,
                        "vocab_size": 248320,
                        "layer_types": ["linear_attention"] * 30 + ["full_attention"] * 10,
                    },
                }
            if url.endswith("/tokenizer_config.json"):
                return {"chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}"}
            raise AssertionError(f"unexpected url: {url}")

        with mock.patch("xeno_frontier.inspect_checkpoint._fetch_json", side_effect=fake_fetch):
            out = inspect_remote_checkpoint("Qwen/Qwen3.5-35B-A3B-Base")
        self.assertEqual(out["revision"], "a" * 40)
        self.assertEqual(out["license"], "apache-2.0")
        self.assertTrue(out["has_chat_template"])
        self.assertTrue(out["is_hybrid_attention"])
        self.assertEqual(out["config_source"], "text_config")


if __name__ == "__main__":
    unittest.main()
