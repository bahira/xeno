#!/usr/bin/env python3
"""Load benchmark for an OpenAI-compatible server (vLLM on DGX Spark).

Measures per concurrency level: TTFT, TPOT, output tok/s, request/s, GPU memory.
No third-party client: plain urllib + SSE parsing. Writes results/bench.json.
"""
import argparse
import json
import platform
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROMPT_SEED = (
    "You are a careful assistant. Explain, step by step, how lossless compression "
    "of BF16 model weights differs from quantization, and why the distinction "
    "matters when serving a large mixture-of-experts model on a memory-limited GPU. "
)


def gpu_info() -> dict:
    try:
        q = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        if q.returncode == 0 and q.stdout.strip():
            name, total, used = [x.strip() for x in q.stdout.strip().splitlines()[0].split(",")]
            return {"name": name, "mem_total_mib": int(total), "mem_used_mib": int(used)}
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return {}


def stream_completion(url: str, api_key: str, payload: dict, timeout: float) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    t0 = time.perf_counter()
    t_first = None
    chunks = 0
    usage_tokens = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for line in resp:
            line = line.strip()
            if not line.startswith(b"data: "):
                continue
            data = line[6:]
            if data == b"[DONE]":
                break
            j = json.loads(data)
            if j.get("usage"):
                usage_tokens = j["usage"].get("completion_tokens")
            for ch in j.get("choices", []):
                text = ch.get("text") or (ch.get("delta") or {}).get("content") or ""
                if text:
                    chunks += 1
                    if t_first is None:
                        t_first = time.perf_counter()
    t_end = time.perf_counter()
    tokens = usage_tokens or chunks
    ttft = (t_first - t0) if t_first else (t_end - t0)
    decode = (t_end - t_first) if t_first else 0.0
    return {"tokens": tokens, "ttft_s": ttft, "decode_s": decode, "total_s": t_end - t0}


def pct(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, int(round(p / 100 * (len(xs) - 1)))))]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", required=True, help="served model name")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--requests-per-level", type=int, default=0, help="default: 2 x concurrency")
    ap.add_argument("--prompt-chars", type=int, default=4000)
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--api-key", default="x")
    ap.add_argument("--chat", action="store_true", help="use /v1/chat/completions instead of /v1/completions")
    ap.add_argument("--out", default="results/bench.json")
    args = ap.parse_args()

    endpoint = "/chat/completions" if args.chat else "/completions"
    url = args.base_url.rstrip("/") + endpoint
    prompt = (PROMPT_SEED * (args.prompt_chars // len(PROMPT_SEED) + 1))[: args.prompt_chars]
    if args.chat:
        payload = {"model": args.model, "messages": [{"role": "user", "content": prompt}],
                   "max_tokens": args.max_tokens, "temperature": 0.0, "stream": True,
                   "stream_options": {"include_usage": True}}
    else:
        payload = {"model": args.model, "prompt": prompt, "max_tokens": args.max_tokens,
                   "temperature": 0.0, "stream": True, "stream_options": {"include_usage": True}}
    lock = threading.Lock()

    def one():
        return stream_completion(url, args.api_key, payload, args.timeout)

    try:  # fail fast with a clear message, and warm up
        one()
    except (urllib.error.URLError, ConnectionError) as exc:
        print(f"cannot reach {url}: {exc}\nIs the server running? ./run.sh serve ...", file=sys.stderr)
        return 1

    levels = []
    for conc in args.concurrency:
        n = args.requests_per_level or 2 * conc
        mem_before = gpu_info().get("mem_used_mib")
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=conc) as pool:
            results = list(pool.map(lambda _: one(), range(n)))
        wall = time.perf_counter() - t0
        mem_after = gpu_info().get("mem_used_mib")
        toks = sum(r["tokens"] for r in results)
        level = {
            "concurrency": conc,
            "requests": n,
            "wall_s": wall,
            "output_tokens": toks,
            "output_tok_s": toks / wall,
            "request_s": n / wall,
            "ttft_ms": {"median": 1000 * statistics.median(r["ttft_s"] for r in results),
                        "p90": 1000 * (pct([r["ttft_s"] for r in results], 90) or 0)},
            "tpot_ms": {"median": 1000 * statistics.median(
                r["decode_s"] / max(1, r["tokens"] - 1) for r in results)},
            "gpu_mem_before_mib": mem_before,
            "gpu_mem_after_mib": mem_after,
        }
        levels.append(level)
        print(f"concurrency {conc:2d} · {n:3d} req · {level['output_tok_s']:7.2f} tok/s · "
              f"TTFT {level['ttft_ms']['median']:8.1f} ms · TPOT {level['tpot_ms']['median']:6.2f} ms · "
              f"{level['request_s']:.2f} req/s", flush=True)

    doc = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "host": {"platform": platform.platform(), "machine": platform.machine(),
                 "python": platform.python_version()},
        "gpu": gpu_info(),
        "server": {"base_url": args.base_url, "model": args.model, "endpoint": endpoint},
        "config": {"max_tokens": args.max_tokens, "prompt_chars": args.prompt_chars, "chat": bool(args.chat)},
        "levels": levels,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
