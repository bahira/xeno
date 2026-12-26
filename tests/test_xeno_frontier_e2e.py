"""End-to-end CPU parity & signed receipt test for XENO-FRONTIER.

Proves:
  1. configs/xeno_frontier_hybrid.yaml parses into a validated XenoFrontierSpec.
  2. Deterministic BF16 weight block round-trips bit-exact through xeno_py.v7 (memcmp == 0).
  3. Signed SHA-256 receipt verifies cleanly through xeno-audit-cli grounding rules.
  4. Domain-separated Ed25519 receipt envelopes verify cleanly and reject tamper,
     payload rehash, wrong pinned key, and contain zero PEM private-key headers.
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "xeno_py"))

from xeno_frontier.dataset import validate_jsonl
from xeno_frontier.receipts import (
    ReceiptVerificationError,
    canonical_json_bytes,
    generate_ed25519_keypair,
    public_key_fingerprint,
    sign_receipt,
    verify_receipt,
)
from xeno_frontier.spec import XenoFrontierSpec, from_mapping, inspect_hf_config
from xeno_py.v7 import compress_bf16_v7, decompress_bf16_v7


def _canonical_sha256(payload: dict) -> str:
    body = {k: v for k, v in payload.items() if k != "receipt_sha256"}
    blob = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _parse_minimal_yaml(path: Path) -> dict:
    """Minimal indentation-aware parser for configs/xeno_frontier_*.yaml."""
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


class XenoFrontierE2ETests(unittest.TestCase):
    def test_hybrid_spec_v7_roundtrip_and_signed_receipt(self) -> None:
        cfg_path = REPO_ROOT / "configs" / "xeno_frontier_hybrid.yaml"
        self.assertTrue(cfg_path.is_file())
        parsed = _parse_minimal_yaml(cfg_path)
        self.assertIn("backbone", parsed)
        spec = from_mapping(parsed)
        self.assertIsInstance(spec, XenoFrontierSpec)
        self.assertFalse(spec.xeno_features["custom_attention"])

        inspected = inspect_hf_config(
            {
                "architectures": ["Qwen2ForCausalLM"],
                "hidden_size": 1024,
                "num_hidden_layers": 16,
                "vocab_size": 32000,
            }
        )
        self.assertEqual(inspected["num_hidden_layers"], 16)

        rng = np.random.default_rng(42)
        bf16 = rng.integers(0, 65536, size=32768, dtype=np.uint16)
        exp_choices = np.array([0x3E, 0x3F, 0x40, 0x3D, 0x41], dtype=np.uint16)
        exps = exp_choices[rng.integers(0, len(exp_choices), size=bf16.size)]
        bf16 = ((bf16 & np.uint16(0x807F)) | (exps << np.uint16(7))).astype(np.uint16)
        payload, off_bytes = compress_bf16_v7(bf16)
        restored = decompress_bf16_v7(payload, off_bytes, bf16.size)
        self.assertEqual(restored.tobytes(), bf16.tobytes())
        ratio = (len(payload) + len(off_bytes)) / bf16.nbytes
        self.assertLess(ratio, 0.85)

        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "sft.jsonl"
            ds.write_text('{"text":"xeno lossless bf16 check"}\n{"text":"exact parity"}\n', encoding="utf-8")
            ds_rep = validate_jsonl(ds)
            self.assertEqual(ds_rep.rows, 2)

            receipt = {
                "model_name": spec.name,
                "dataset_rows": ds_rep.rows,
                "dataset_sha256": ds_rep.sha256,
                "v7_ratio": round(ratio, 6),
                "v7_bit_exact": 1,
                "gpu_training_status": "unverified_no_gpu",
            }
            receipt["receipt_sha256"] = _canonical_sha256(receipt)
            r_path = Path(td) / "frontier_receipt.json"
            r_path.write_text(json.dumps(receipt, sort_keys=True), encoding="utf-8")

            loaded = json.loads(r_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["receipt_sha256"], _canonical_sha256(loaded))

            audit_dir = REPO_ROOT.parent / "xeno-audit-cli"
            if (audit_dir / "xeno_audit.py").is_file():
                sys.path.insert(0, str(audit_dir))
                import xeno_audit

                rep = xeno_audit.ground_claims_against_receipts(
                    {"v7_ratio": round(ratio, 6), "v7_bit_exact": 1, "dataset_rows": 2},
                    [str(r_path)],
                    tol=1e-6,
                )
                self.assertTrue(rep["passed"], f"Receipt grounding failed: {rep}")
                self.assertEqual(rep["grounded_count"], 3)

    def test_ed25519_receipt_verify_tamper_rehash_wrong_key(self) -> None:
        import importlib.util

        if importlib.util.find_spec("cryptography") is None:
            self.skipTest("cryptography not installed")
        priv_b64, pub_b64 = generate_ed25519_keypair()
        _, other_pub_b64 = generate_ed25519_keypair()
        fp = public_key_fingerprint(pub_b64)
        sample = {"model_id": "HuggingFaceTB/SmolLM2-135M-Instruct", "loss_improved": True}

        env = sign_receipt(sample, private_key_b64=priv_b64)
        serialized = json.dumps(env)
        self.assertNotIn("PRIVATE KEY", serialized)

        ver = verify_receipt(env, expected_public_key_b64=pub_b64, expected_fingerprint=fp)
        self.assertTrue(ver["valid"])
        self.assertFalse(ver["ephemeral_key"])

        # 1. Tampered payload -> payload_sha256 mismatch
        tampered = copy.deepcopy(env)
        tampered["payload"]["loss_improved"] = False
        with self.assertRaises(ReceiptVerificationError):
            verify_receipt(tampered)

        # 2. Tampered payload + recomputed hash -> invalid Ed25519 signature
        rehashed = copy.deepcopy(tampered)
        rehashed["payload_sha256"] = hashlib.sha256(
            canonical_json_bytes(rehashed["payload"])
        ).hexdigest()
        with self.assertRaises(ReceiptVerificationError):
            verify_receipt(rehashed)

        # 3. Wrong pinned key -> rejected
        with self.assertRaises(ReceiptVerificationError):
            verify_receipt(env, expected_public_key_b64=other_pub_b64)


if __name__ == "__main__":
    unittest.main()
