"""Unit tests for offline top-K distillation, exact speculative decoding & grounded loop."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
Qwen2Config = transformers.Qwen2Config
Qwen2ForCausalLM = transformers.Qwen2ForCausalLM

from xeno_frontier.distill_topk import (
    TeacherTopKCache,
    TopKDistillationLoss,
    extract_teacher_topk,
)
from xeno_frontier.hf_sft_loader import build_clean_sft_jsonl, normalize_hf_chat_row
from xeno_frontier.self_improve_loop import (
    EpisodicChunkPatch,
    GroundedSelfImproveLoop,
    OmegaConfidenceRouter,
    mcnemar_acceptance_gate,
)
from xeno_frontier.speculative_decode import (
    EarlyExitSelfSpeculator,
    PairSpeculativeDecoder,
    speculative_verify_step,
)


def _mini_qwen2(layers: int = 2, hidden: int = 64, vocab: int = 128, seed: int = 0) -> Qwen2ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=vocab,
        hidden_size=hidden,
        intermediate_size=hidden * 2,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    return Qwen2ForCausalLM(cfg).eval()


class DistillTopKTests(unittest.TestCase):
    def test_cache_roundtrip_and_loss_decreases(self) -> None:
        torch.manual_seed(7)
        teacher = _mini_qwen2(layers=3, seed=1)
        student = _mini_qwen2(layers=2, seed=2)
        ids = torch.randint(0, 128, (2, 8))
        with torch.no_grad():
            t_logits = teacher(input_ids=ids).logits
        t_idx, t_val = extract_teacher_topk(t_logits, k=16)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "teacher_topk.npz"
            cache = TeacherTopKCache(ids.numpy(), t_idx, t_val, teacher_model_id="mini-3L")
            meta = cache.save(p)
            self.assertEqual(meta["k"], 16)
            loaded = TeacherTopKCache.load(p, verify_digest=True)
            self.assertTrue(np.array_equal(loaded.topk_indices, t_idx))
            self.assertEqual(loaded.teacher_model_id, "mini-3L")

            # Fail closed when sha256_digest is absent and verify_digest=True.
            p_nodig = Path(td) / "no_digest.npz"
            np.savez_compressed(str(p_nodig), input_ids=ids.numpy(), topk_indices=t_idx, topk_logits=t_val)
            with self.assertRaises(ValueError):
                TeacherTopKCache.load(p_nodig, verify_digest=True)

        loss_fn = TopKDistillationLoss(temperature=2.0, alpha_kd=0.7)
        student.train()
        opt = torch.optim.Adam(student.parameters(), lr=1e-2)
        losses = []
        t_idx_t = torch.from_numpy(t_idx)
        t_val_t = torch.from_numpy(t_val)
        for _ in range(10):
            opt.zero_grad()
            s_logits = student(input_ids=ids).logits
            loss = loss_fn(s_logits, t_idx_t, t_val_t, labels=ids)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        self.assertLess(losses[-1], losses[0])


class SpeculativeDecodeTests(unittest.TestCase):
    def test_verify_step_greedy_and_rejection(self) -> None:
        # Target prefers tokens [10, 20, 30, 40].
        t_logits = np.full((4, 64), -5.0)
        for r, tok in enumerate([10, 20, 30, 40]):
            t_logits[r, tok] = 8.0

        res = speculative_verify_step(0, [10, 20, 99], [0.9, 0.9, 0.9], t_logits, mode="greedy")
        self.assertEqual(res["emitted_tokens"], [10, 20, 30])
        self.assertEqual(res["accepted_count"], 2)
        self.assertTrue(res["omega_cert"]["verified"])

        rng = np.random.default_rng(123)
        res_rej = speculative_verify_step(
            0, [10, 20, 30], [0.99, 0.99, 0.99], t_logits, mode="rejection", rng=rng
        )
        self.assertGreaterEqual(len(res_rej["emitted_tokens"]), 1)

    def test_early_exit_exact_match_mini_qwen2(self) -> None:
        model = _mini_qwen2(layers=4, hidden=64, vocab=128, seed=9)
        prompt = torch.tensor([[1, 5, 12, 7, 3]], dtype=torch.long)

        # Standard full-depth greedy baseline.
        seq = prompt.clone()
        baseline = []
        with torch.no_grad():
            for _ in range(10):
                tok = int(torch.argmax(model(input_ids=seq, use_cache=False).logits[0, -1]).item())
                baseline.append(tok)
                seq = torch.cat([seq, torch.tensor([[tok]])], dim=1)

        spec = EarlyExitSelfSpeculator(model, draft_layers=2)
        out = spec.generate_exact(prompt, max_new_tokens=10, draft_k=3, omega_certify=True)
        self.assertEqual(out["generated_ids"], baseline)
        self.assertEqual(out["omega_certs_verified"], out["omega_certs_total"])

    def test_pair_speculative_exact_match(self) -> None:
        draft = _mini_qwen2(layers=2, hidden=64, vocab=128, seed=3)
        target = _mini_qwen2(layers=3, hidden=64, vocab=128, seed=4)
        prompt = torch.tensor([[2, 4, 6, 8]], dtype=torch.long)
        seq = prompt.clone()
        baseline = []
        with torch.no_grad():
            for _ in range(8):
                tok = int(torch.argmax(target(input_ids=seq, use_cache=False).logits[0, -1]).item())
                baseline.append(tok)
                seq = torch.cat([seq, torch.tensor([[tok]])], dim=1)
        out = PairSpeculativeDecoder(draft, target).generate_exact(prompt, max_new_tokens=8, draft_k=3)
        self.assertEqual(out["generated_ids"], baseline)
        self.assertEqual(out["omega_certs_verified"], out["omega_certs_total"])
        self.assertEqual(out["omega_certs_total"], out["target_forward_passes"])


class GroundedSelfImproveTests(unittest.TestCase):
    def test_escalation_episodic_patch_mirror_guard_and_leak_block(self) -> None:
        rng = np.random.default_rng(1)
        k_weak = rng.standard_normal(32)
        k_clean = rng.standard_normal(32)
        eval_spec = {"type": "exact_answer", "answer": "42"}

        frozen_eval = [
            {
                "id": "frozen1",
                "messages": [
                    {"role": "user", "content": "Secret eval prompt"},
                    {"role": "assistant", "content": "42"},
                ],
            }
        ]
        loop = GroundedSelfImproveLoop(
            OmegaConfidenceRouter(margin_threshold=0.5, conf_threshold=0.65),
            EpisodicChunkPatch(dim=32, sim_threshold=0.88),
            frozen_eval_records=frozen_eval,
        )

        flat_logits = np.zeros(32)
        # 1. Weak teacher answer rejected by external grounder (anti-Mirror-Loop!).
        r_bad = loop.step(
            record_id="t1",
            prompt="What is 6*7?",
            key_vec=k_weak,
            student_answer="41",
            student_logits=flat_logits,
            teacher_fn=lambda: "43",
            eval_spec=eval_spec,
        )
        self.assertEqual(r_bad["source"], "teacher_rejected_ungrounded")
        self.assertEqual(len(loop.memory), 0)

        # 2. Grounded teacher answer accepted, patched live, added to replay.
        r_ok = loop.step(
            record_id="t1",
            prompt="What is 6*7?",
            key_vec=k_weak,
            student_answer="41",
            student_logits=flat_logits,
            teacher_fn=lambda: "42",
            eval_spec=eval_spec,
        )
        self.assertEqual(r_ok["source"], "teacher_verified_patched")
        self.assertTrue(r_ok["patched"])
        self.assertTrue(r_ok["replayed"])

        # 3. Repeated query hits 1-chunk episodic memory immediately (0 escalation).
        r_mem = loop.step(
            record_id="t1b",
            prompt="What is 6*7?",
            key_vec=k_weak + 0.01 * rng.standard_normal(32),
            student_answer="WRONG",
            student_logits=flat_logits,
            teacher_fn=lambda: (_ for _ in ()).throw(AssertionError("should not escalate")),
            eval_spec=eval_spec,
        )
        self.assertEqual(r_mem["source"], "episodic_patch")
        self.assertTrue(r_mem["passed"])

        # 3b. Vector collision with a different eval_spec falls through instead of returning wrong answer.
        r_col = loop.step(
            record_id="t1c",
            prompt="What is 6*8?",
            key_vec=k_weak,
            student_answer="WRONG",
            student_logits=flat_logits,
            teacher_fn=lambda: "48",
            eval_spec={"type": "exact_answer", "answer": "48"},
        )
        self.assertEqual(r_col["source"], "teacher_verified_patched")
        self.assertEqual(r_col["answer"], "48")
        self.assertTrue(r_col["passed"])

        # 4. Frozen eval prompt blocked from replay buffer.
        r_leak = loop.step(
            record_id="leak1",
            prompt="Secret eval prompt",
            key_vec=k_clean,
            student_answer="0",
            student_logits=flat_logits,
            teacher_fn=lambda: "42",
            eval_spec=eval_spec,
        )
        self.assertFalse(r_leak["replayed"])
        self.assertEqual(loop.stats["eval_leak_blocked"], 1)

    def test_mcnemar_gate_decisions(self) -> None:
        acc = mcnemar_acceptance_gate([False] * 12 + [True] * 8, [True] * 11 + [False] * 1 + [True] * 8)
        self.assertEqual(acc["decision"], "ACCEPT")
        self.assertLess(acc["p_value"], 0.05)

        rej = mcnemar_acceptance_gate([True] * 12 + [False] * 8, [False] * 11 + [True] * 1 + [False] * 8)
        self.assertEqual(rej["decision"], "REJECT")

        abst = mcnemar_acceptance_gate([False, False, True, True], [True, False, True, True])
        self.assertEqual(abst["decision"], "ABSTAIN_UNDERPOWERED")

        # Non-significant positive gain (+4, p=0.21875) must abstain, not reject.
        ns_pos = mcnemar_acceptance_gate([False] * 5 + [True] * 1, [True] * 5 + [False] * 1)
        self.assertEqual(ns_pos["decision"], "ABSTAIN_UNDERPOWERED")
        self.assertGreaterEqual(ns_pos["p_value"], 0.05)

    def test_omega_decode_overflow_guard(self) -> None:
        from xeno_frontier.omega_decode import certify_logits_topk

        with self.assertRaises(ValueError):
            certify_logits_topk(np.array([0.0, 1e16]), k=1, scale_bits=16)


class HFSFTLoaderTests(unittest.TestCase):
    def test_normalize_and_zero_overlap_filter(self) -> None:
        r1 = normalize_hf_chat_row(
            {"conversations": [{"from": "human", "value": "Hi"}, {"from": "gpt", "value": "Hello"}]},
            idx=0,
            domain="general",
            license_tag="apache-2.0",
        )
        self.assertIsNotNone(r1)
        assert r1 is not None
        self.assertEqual(r1["messages"][-1]["role"], "assistant")

        with tempfile.TemporaryDirectory() as td:
            frozen_p = Path(td) / "frozen.jsonl"
            frozen_p.write_text(
                '{"id":"f1","domain":"reasoning","license":"MIT","messages":[{"role":"system","content":"s"},{"role":"user","content":"Secret eval prompt"},{"role":"assistant","content":"42"}]}\n',
                encoding="utf-8",
            )
            out_p = Path(td) / "clean.jsonl"
            rows = [
                {"instruction": "Secret eval prompt", "output": "42"},
                {"instruction": "Unique prompt 1", "output": "Answer 1"},
                {"instruction": "unique   prompt 1", "output": "Duplicate"},
                {"instruction": "", "output": "Invalid"},
                {"instruction": "Unique prompt 2", "output": "Answer 2"},
            ]
            stats = build_clean_sft_jsonl(rows, out_p, frozen_eval_path=frozen_p, max_samples=10)
            self.assertEqual(stats["kept"], 2)
            self.assertEqual(stats["dropped_eval_overlap"], 1)
            self.assertEqual(stats["dropped_dups"], 1)
            self.assertEqual(stats["dropped_invalid"], 1)

            with self.assertRaises(FileNotFoundError):
                build_clean_sft_jsonl(rows, out_p, frozen_eval_path=Path(td) / "missing.jsonl", max_samples=10)


if __name__ == "__main__":
    unittest.main()
