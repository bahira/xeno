"""Stdlib unit tests for GB10 VRAM headroom guard and strict GO/NO-GO receipt gate."""
from __future__ import annotations

import copy
import math
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RECIPE_DIR = REPO_ROOT / "recipes" / "fitq2-dgx-spark"
if str(RECIPE_DIR) not in sys.path:
    sys.path.insert(0, str(RECIPE_DIR))

from eval_gb10_receipt import evaluate_receipt  # noqa: E402


def _sample_receipt() -> dict:
    return {
        "backend": "cuda",
        "gpu": "NVIDIA GB10",
        "sm": "sm_121",
        "zero_copy": 0,
        "free_mib": 12000.0,
        "total_mib": 128000.0,
        "peak_gbs_ref": 273.0,
        "pass": True,
        "workloads": [
            {
                "name": "fitq2_decode_4bit",
                "status": "OK",
                "base_ms": 1.20,
                "opt_ms": 0.60,
                "speedup": 2.00,
                "eff_gbs": 180.0,
                "max_err": 1.2e-6,
                "max_err_bound": 1e-5,
                "mismatches": 0,
                "false_neg": 0,
            },
            {
                "name": "small_overhead_op",
                "status": "OK",
                "base_ms": 0.50,
                "opt_ms": 0.49,
                "speedup": 1.02,
                "eff_gbs": 42.0,
                "max_err": 0.0,
                "mismatches": 0,
                "false_neg": 0,
            },
        ],
    }


class Gb10ReceiptGateTests(unittest.TestCase):
    def test_valid_go_and_nogo_receipt_passes(self) -> None:
        res = evaluate_receipt(_sample_receipt(), print_table=False)
        self.assertTrue(res["ok"])
        self.assertEqual(res["go"], 1)
        self.assertEqual(res["nogo"], 1)
        self.assertEqual(res["fail"], 0)
        self.assertEqual(res["verdicts"][0]["verdict"], "GO")
        self.assertEqual(res["verdicts"][1]["verdict"], "NO-GO")

    def test_nested_gb10_receipt_wrapper(self) -> None:
        wrapped = {"cuda_lib_loaded": False, "gb10_receipt": _sample_receipt()}
        res = evaluate_receipt(wrapped, print_table=False)
        self.assertTrue(res["ok"])
        self.assertEqual(res["go"], 1)

    def test_hard_fails_on_mismatch_false_neg_nan_zero_copy_missing_and_bound(self) -> None:
        r_mm = copy.deepcopy(_sample_receipt())
        r_mm["workloads"][0]["mismatches"] = 1
        self.assertFalse(evaluate_receipt(r_mm, print_table=False)["ok"])

        r_fn = copy.deepcopy(_sample_receipt())
        r_fn["workloads"][0]["false_neg"] = 1
        self.assertFalse(evaluate_receipt(r_fn, print_table=False)["ok"])

        r_nan = copy.deepcopy(_sample_receipt())
        r_nan["workloads"][0]["max_err"] = math.nan
        self.assertFalse(evaluate_receipt(r_nan, print_table=False)["ok"])

        r_zc = copy.deepcopy(_sample_receipt())
        r_zc["zero_copy"] = 1
        self.assertFalse(evaluate_receipt(r_zc, print_table=False)["ok"])

        r_miss = copy.deepcopy(_sample_receipt())
        del r_miss["sm"]
        self.assertFalse(evaluate_receipt(r_miss, print_table=False)["ok"])

        r_bnd = copy.deepcopy(_sample_receipt())
        r_bnd["workloads"][0]["max_err"] = 2e-5
        self.assertFalse(evaluate_receipt(r_bnd, print_table=False)["ok"])

    def test_vram_guard_cap_clamp_and_reject(self) -> None:
        try:
            from verify_gb10 import resolve_vram_guarded_staging_bytes
        except ModuleNotFoundError as exc:
            if exc.name == "numpy":
                self.skipTest("numpy not installed in stdlib runner")
            raise

        mib = 1024 * 1024
        # Capped by max_vram_mib
        g1 = resolve_vram_guarded_staging_bytes(
            2048 * mib, 10000 * mib, max_vram_mib=256, headroom_mib=128
        )
        self.assertEqual(g1["staging_bytes"], 256 * mib)
        self.assertTrue(g1["clamped"])

        # Clamped by free - headroom
        g2 = resolve_vram_guarded_staging_bytes(
            2048 * mib, 512 * mib, max_vram_mib=0, headroom_mib=128
        )
        self.assertEqual(g2["staging_bytes"], 384 * mib)
        self.assertTrue(g2["clamped"])

        # Rejected when free <= headroom
        with self.assertRaises(ValueError):
            resolve_vram_guarded_staging_bytes(
                512 * mib, 128 * mib, max_vram_mib=0, headroom_mib=128
            )


if __name__ == "__main__":
    unittest.main()
