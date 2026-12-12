"""Write a SHA256SUMS.txt manifest for the .xnt shards of a HF repo (read-only).

    python scripts/publish_sha256_manifest.py --repo ichibanm/Qwen4-35B-A3B-XENO
    python scripts/publish_sha256_manifest.py --dry-run
    python scripts/publish_sha256_manifest.py --all --output SHA256SUMS.all.txt

One ``<sha256>  <filename>`` line per file, the format ``sha256sum -c`` expects,
so a user can verify a download from the Hub with::

    sha256sum -c SHA256SUMS.txt

This script never uploads anything. After reviewing the file, upload it
yourself, e.g.::

    hf upload ichibanm/Qwen4-35B-A3B-XENO SHA256SUMS.txt SHA256SUMS.txt

Limitation: the Hub API only exposes a stored SHA-256 for LFS files
(``sibling.lfs.sha256``). Small non-LFS files (configs, README, tokenizer...)
carry no digest there; they are skipped, and hashing them would require
downloading them first.
"""
import argparse
import sys

from huggingface_hub import HfApi


def collect(repo, include_all):
    """Return ([(sha256, filename)], [skipped]) from the Hub file metadata."""
    info = HfApi().model_info(repo, files_metadata=True)
    rows, skipped = [], []
    for s in info.siblings:
        if not include_all and not s.rfilename.endswith(".xnt"):
            continue
        digest = s.lfs.sha256 if s.lfs else None
        if digest:
            rows.append((digest, s.rfilename))
        else:
            skipped.append(s.rfilename)
    return sorted(rows, key=lambda r: r[1]), skipped


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", default="ichibanm/Qwen4-35B-A3B-XENO")
    ap.add_argument("--output", default="SHA256SUMS.txt", help="manifest path to write")
    ap.add_argument("--all", action="store_true",
                    help="include every file with a Hub-side sha256, not only .xnt")
    ap.add_argument("--dry-run", action="store_true", help="print the manifest, write nothing")
    cfg = ap.parse_args()

    rows, skipped = collect(cfg.repo, cfg.all)
    if not rows:
        sys.exit(f"{cfg.repo}: no files expose a sha256 on the Hub")
    text = "".join(f"{digest}  {name}\n" for digest, name in rows)

    if cfg.dry_run:
        print(text, end="")
        print(f"# dry run: {len(rows)} files, nothing written", file=sys.stderr)
    else:
        # newline="\n": sha256sum wants LF even when generated on Windows
        with open(cfg.output, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        print(f"wrote {cfg.output}: {len(rows)} files", flush=True)

    if skipped:
        print(f"skipped {len(skipped)} file(s) without a Hub-side sha256 (non-LFS): "
              + ", ".join(skipped), file=sys.stderr)


if __name__ == "__main__":
    main()
