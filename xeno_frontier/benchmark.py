"""CLI benchmark runner for XENO-FRONTIER v0.3 optimizations (CPU vs GPU separated)."""
from __future__ import annotations

import argparse
import inspect
import json
import os
from pathlib import Path
from typing import Any

from .optimizations import run_all_xeno_benchmarks
from .receipts import build_v03_experiment_receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default=None, help="Optional HF model ID for real weight/KV extraction")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default=None, help="Path to write JSON benchmark report")
    parser.add_argument("--sign-receipt", action="store_true", help="Also emit signed v2 Ed25519 receipt")
    parser.add_argument("--signing-key-env", default=None)
    args = parser.parse_args(argv)

    model = None
    tok = None
    device: Any = None
    if args.model_id:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.model_id, revision=args.revision, trust_remote_code=False)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        from .hardware import detect_cuda_runtime, select_precision

        cuda_info = detect_cuda_runtime()
        has_cuda = bool(cuda_info["cuda_available"])
        prec = select_precision(
            "auto",
            bf16_flag=True,
            fp16_flag=False,
            has_cuda=has_cuda,
            bf16_supported=bool(cuda_info["bf16_supported"]),
            fp16_supported=bool(cuda_info["fp16_supported"]),
        )
        device = torch.device("cuda" if has_cuda else "cpu")
        kwargs: dict[str, Any] = {"revision": args.revision, "trust_remote_code": False}
        params = inspect.signature(AutoModelForCausalLM.from_pretrained).parameters
        dtype_val = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }[prec["torch_dtype_name"]]
        if "dtype" in params:
            kwargs["dtype"] = dtype_val
        else:
            kwargs["torch_dtype"] = dtype_val
        model = AutoModelForCausalLM.from_pretrained(args.model_id, **kwargs).to(device)

    results = run_all_xeno_benchmarks(model=model, tokenizer=tok, device=device, seed=args.seed)
    results["model_id"] = args.model_id or "synthetic-llm-like-bf16"
    results["revision"] = args.revision

    if args.sign_receipt:
        env, ver = build_v03_experiment_receipt(
            model_id=results["model_id"],
            revision=args.revision,
            dataset_hashes={},
            training_config={"mode": "benchmark_only"},
            seed=args.seed,
            software_versions=results["software_versions"],
            hardware=results["hardware"],
            baseline_metrics=None,
            final_metrics=None,
            export_hashes={},
            benchmark_results={
                "cpu_benchmarks": results["cpu_benchmarks"],
                "gpu_benchmarks": results["gpu_benchmarks"],
            },
            private_key_b64=os.environ.get(args.signing_key_env) if args.signing_key_env else None,
        )
        results["receipt_verification"] = ver
        if args.output:
            rcpt_path = Path(args.output).with_suffix(".receipt.json")
            rcpt_path.parent.mkdir(parents=True, exist_ok=True)
            rcpt_path.write_text(json.dumps(env, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    text = json.dumps(results, indent=2, sort_keys=True)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
