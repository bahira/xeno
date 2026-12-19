"""Verify every .xnt shard of a HF repo, one at a time, deleting each after.

    python scripts/verify_all_shards.py --repo ichibanm/Qwen4-35B-A3B-XENO

Uses the per-tensor SHA-256 recorded at pack time (``iter_xnt_tensors`` with
``verify=True``, which aborts on the first mismatch) and keeps peak disk at one
shard. Needs ``HF_TOKEN`` for gated/private repos and network access.
"""
import argparse
import os
import shutil
import sys
import tempfile
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import xnt as qx  # noqa: E402
from huggingface_hub import HfApi, hf_hub_download  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="ichibanm/Qwen4-35B-A3B-XENO")
    ap.add_argument("--work", default=os.path.join(tempfile.gettempdir(), "xnt_verify"))
    ap.add_argument("--start", type=int, default=1, help="first shard number (1-based)")
    ap.add_argument("--end", type=int, default=0, help="last shard number (0 = all)")
    cfg = ap.parse_args()

    info = HfApi().model_info(cfg.repo, files_metadata=True)
    files = sorted(s.rfilename for s in info.siblings if s.rfilename.endswith(".xnt"))
    files = [f for f in files[cfg.start - 1:(cfg.end or len(files))]]
    print(f"{cfg.repo}: verifying {len(files)} shards, one at a time, in {cfg.work}", flush=True)

    os.makedirs(cfg.work, exist_ok=True)
    total = failed = 0
    for i, f in enumerate(files, 1):
        t0 = time.perf_counter()
        path = hf_hub_download(cfg.repo, f, local_dir=cfg.work)
        try:
            n = 0
            for _name, _t in qx.iter_xnt_tensors(path, verify=True):
                n += 1
            total += n
            print(f"[{i}/{len(files)}] {f}: {n} tensors OK ({time.perf_counter() - t0:.0f} s)", flush=True)
        except Exception as exc:  # a sha256 mismatch aborts the iterator
            failed += 1
            print(f"[{i}/{len(files)}] {f}: FAIL {exc}", flush=True)
        finally:
            os.remove(path)  # keep peak disk at one shard
    shutil.rmtree(cfg.work, ignore_errors=True)
    print(f"done: {len(files)} shards, {total} tensors verified, {failed} failed", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
