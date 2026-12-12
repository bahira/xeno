# M4 - SHA-256 manifest

**Deliverable:** `scripts/publish_sha256_manifest.py` (new, read-only).

## What it does

Queries `HfApi().model_info(repo, files_metadata=True)`, and writes a
`SHA256SUMS.txt` with one `<sha256>  <filename>` line per file, the format
`sha256sum -c SHA256SUMS.txt` consumes. By default only `.xnt` shards are
listed; `--all` also includes any other file that exposes a digest.
`--dry-run` prints the manifest and writes nothing; `--output PATH` chooses the
destination. It never uploads: the docstring shows how a user would upload the
reviewed file with `hf upload`.

## Verified (run on this machine, Windows, Python 3.10)

- `python -m py_compile scripts/publish_sha256_manifest.py` - clean.
- `--help` - prints usage with `--repo`, `--output`, `--all`, `--dry-run`.
- Network was available, so no offline fixture was needed:
  - `--dry-run` on `ichibanm/Qwen4-35B-A3B-XENO` -> 33 lines, exit 0.
    Shard 1 line: `43afaf0a...e25dd  model-00001-of-00033.safetensors.xnt`,
    matching the Hub's `sibling.lfs.sha256`.
  - `--all --dry-run` -> 34 lines (33 shards + `tiktoken.model`), plus a
    "skipped 16 file(s) without a Hub-side sha256 (non-LFS)" note on stderr.
  - Write path to a temp path (`--output $env:TEMP/...`): 33 lines, exit 0.

## NOT verified

- No real upload was performed (read-only by design; also out of scope).
- No end-to-end `sha256sum -c` against an actually downloaded 2.5 GB shard
  (would need a full download). The Hub value is the LFS content digest, which
  is what the downloaded bytes hash to.

## Limitation found

The Hub API exposes a stored SHA-256 only for LFS files
(`sibling.lfs.sha256`). The 16 small non-LFS files (README, configs, tokenizer
code, ...) have no digest in `model_info`, so they are skipped; hashing them
would require downloading them first. All 33 `.xnt` shards and
`tiktoken.model` are LFS and therefore covered.

## Residual risk

The manifest is only as trustworthy as the Hub-side LFS metadata; it is a
convenience for download verification, not an independent attestation of the
shards' contents. Per-tensor verification remains
`scripts/verify_all_shards.py`.
