"""Inspect HF config without downloading model weights."""
import argparse, json

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_id")
    parser.add_argument("--revision", default=None)
    args = parser.parse_args()
    try:
        from transformers import AutoConfig
    except ImportError as exc:
        raise SystemExit("Install transformers: pip install transformers") from exc
    from .spec import inspect_hf_config
    config = AutoConfig.from_pretrained(args.model_id, revision=args.revision, trust_remote_code=False)
    result = inspect_hf_config(config.to_dict())
    result.update(model_id=args.model_id, revision=args.revision)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
