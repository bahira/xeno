# `.xnt` container format and compatibility policy

Verified against `qwen4_xnt.py` on 2026-12-13 (magic, header layout and parse code).

## Layout (XNT1)

```
offset 0   : magic "XNT1"            (4 bytes, ASCII)
offset 4   : header length           (u32, little-endian)
offset 8   : JSON header             (UTF-8, `header_len` bytes)
offset 8+len: concatenated blobs     (per-tensor XENO-compressed payloads)
```

The JSON header carries `shard` and `entries`. Each entry describes one tensor
(`name`, `dtype`, `shape`, `method`, `n`, `lengths`, plus what `verify=True`
checks - see `qwen4_xnt.py`). The reader mmaps the file and decodes tensors on
the fly, so no unpacked `.safetensors` is ever written to disk.

## Compatibility policy

- **Additive header fields are compatible.** Readers must ignore unknown JSON
  keys (the current reader extracts only `entries`), so new metadata can be
  added without a format bump.
- **Any layout change requires a new magic** (`XNT2`). Readers reject unknown
  magics with an explicit error rather than misparsing: the `XNT1` check at
  `qwen4_xnt.py` raises `ValueError` on a bad magic.
- **A reader should accept every magic it knows** and refuse the rest by name,
  never by best effort.
- Blob payloads are versioned independently by the codec (`method` per entry),
  so a new compression method does not require a container bump: old readers
  can skip or reject an unknown `method`, new readers keep reading old shards.

## What is NOT specified here

Endianness beyond the header length (blob payloads follow the codec), the exact
hash field used by `verify=True`, and forward compatibility guarantees for
unknown `method` values - they depend on the codec in `xeno_py`.
