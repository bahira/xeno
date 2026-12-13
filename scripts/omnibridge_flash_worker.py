#!/usr/bin/env python3
"""
OmniBridge Flash-Loan Worker & Multi-Key Gemini Free-Tier Rate-Limit Saturator.
- Rotates across GEMINI_API_KEYS (comma-separated) + model cascade (gemini-2.5-flash, gemini-2.5-flash-lite)
  to sustain maximum free-tier RPM/TPM throughput without 429 stalls.
- Executes tasks in 1 pass, writes full structured JSON/Markdown artifacts to disk/Drive,
  and emits a compact (<500 chars) callback summary so Google Sheets stays ultra-light.
"""
import base64
import concurrent.futures
import itertools
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request

MODELS_CASCADE = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
]


def load_api_keys():
    raw = os.environ.get("GEMINI_API_KEYS", "") or os.environ.get("GEMINI_API_KEY", "")
    keys = [k.strip() for k in raw.split(",") if k.strip()]
    if not keys:
        raise RuntimeError("Missing GEMINI_API_KEYS or GEMINI_API_KEY")
    return keys


def call_gemini_flash(prompt: str, key_cycle, max_retries: int = 6) -> dict:
    body = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 4096},
    }).encode("utf-8")

    for attempt in range(max_retries):
        api_key = next(key_cycle)
        model = MODELS_CASCADE[attempt % len(MODELS_CASCADE)]
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                text = data["candidates"][0]["content"]["parts"][0]["text"]
                return {"ok": True, "model": model, "text": text}
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503):
                time.sleep(min(20.0, (1.5 ** attempt) + random.uniform(0.1, 0.9)))
                continue
            return {"ok": False, "error": f"HTTP {e.code}: {e.read().decode('utf-8', 'ignore')[:200]}"}
        except Exception as exc:
            time.sleep(1.0 + random.uniform(0.1, 0.5))
            if attempt == max_retries - 1:
                return {"ok": False, "error": str(exc)[:200]}
    return {"ok": False, "error": "Rate limit exhausted across key pool"}


def run_batch_flash(tasks: list[str], max_workers: int = 8) -> list[dict]:
    keys = load_api_keys()
    key_cycle = itertools.cycle(keys)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(call_gemini_flash, t, key_cycle) for t in tasks]
        return [f.result() for f in futures]


def post_bridge_callback(job_id: str, status: str, run_url: str, full_payload: dict, artifact_name: str):
    bridge_url = os.environ.get("GEMINI_BRIDGE_URL", "")
    bridge_secret = os.environ.get("GEMINI_BRIDGE_SECRET", "")
    if not bridge_url or not bridge_secret:
        return
    raw_bytes = json.dumps(full_payload, ensure_ascii=False, indent=2).encode("utf-8")
    compact_log = f"STATUS={status} | items={len(full_payload.get('results', []))} | bytes={len(raw_bytes)}"
    cb = json.dumps({
        "secret": bridge_secret,
        "job_id": job_id,
        "status": status,
        "run_url": run_url,
        "log": compact_log[:480],
        "file_name": artifact_name,
        "file_mime": "application/json",
        "file_b64": base64.b64encode(raw_bytes).decode("ascii"),
    }).encode("utf-8")
    req = urllib.request.Request(bridge_url, data=cb, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=30) as resp:
        print(resp.read().decode("utf-8")[:300])


if __name__ == "__main__":
    job_id = os.environ.get("JOB_ID", "FLASH-LOCAL")
    prompts = sys.argv[1:] or ["Ping OmniBridge Flash-Loan worker: reply OK with timestamp."]
    results = run_batch_flash(prompts)
    out = {"job_id": job_id, "count": len(results), "results": results}
    with open("flash_result.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    post_bridge_callback(
        job_id=job_id,
        status="DONE" if all(r.get("ok") for r in results) else "ERROR",
        run_url=os.environ.get("RUN_URL", ""),
        full_payload=out,
        artifact_name=f"{job_id}_flash_result.json",
    )
