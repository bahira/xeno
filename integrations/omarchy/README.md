<div align="center">

# XENO × Omarchy (`Podman` + `omarchy-local-ai` + `xeno-xpv4-mcp`)

**Lossless `BF16` Verification, `XENO-OS v3` Lazy `mmap`, and Out-of-Core `XPv4Mmap` Retrieval for Omarchy Agents**

[![XENO-BF16 Hook](../llama.cpp/README.md)](../llama.cpp/README.md)
[![XENO-OS v3](../../docs/XENO_OS_lazy.md)](../../docs/XENO_OS_lazy.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](../../LICENSE)

</div>

This bundle integrates **XENO** (`XENO-BF16 v4`, `XENO-OS v3`, and `xeno-xpv4-mcp`) into **Omarchy**'s rootless Podman workflow and local usage collector (`omarchy-agent-usage-local`).

---

## Components

| File | Purpose |
| :--- | :--- |
| [`Containerfile.xeno-llamacpp`](Containerfile.xeno-llamacpp) | Multi-stage Arch Linux Podman/OCI image compiling `libxenofs.so`, `xenofs_pack`, `xeno-xpv4-mcp`, and `llama-server` patched with [`xeno_bf16_ggml.patch`](../llama.cpp/xeno_bf16_ggml.patch). |
| [`omarchy-xeno-serve.sh`](omarchy-xeno-serve.sh) | Helper to build, start/stop/health-check the offline Podman server on `127.0.0.1:8080`, configure `XENO_OS_LAZY_WINDOW_MB`, and register/unregister `"xeno-llamacpp"` in `~/.config/omarchy/agents/local.json`. |
| [`local.json.example`](local.json.example) | Ready-to-copy `~/.config/omarchy/agents/local.json` snippet compatible with `omarchy-agent-usage-local`. |
| [`mcp-config.example.json`](mcp-config.example.json) | Stdio MCP configuration pointing Omarchy agents (`Claude Code`, `Codex`, `OpenCode`, `pi`) to `xeno-xpv4-mcp --mcp`. |

---

## When to Use XENO vs Omarchy's Built-In `UD-IQ4_XS` Recipes

Omarchy's [`omarchy-local-ai`](https://github.com/omacom/omarchy-local-ai) catalog ships tuned `UD-IQ4_XS` / `UD-IQ3_S` 4-bit GGUF recipes (`Qwen4-35B-A3B-UD-IQ4_XS` + `mmproj`) for daily interactive coding. **Do not replace `UD-IQ4_XS` for routine chat where VRAM budget and single-token `tg` speed are the priority.**

Use this XENO bundle when you specifically need:

1. **Bit-exact `BF16` audit & zero quantization drift (including `mmproj-BF16.gguf` vision projectors):**
   - **GGUF lossless sidecar** (`bahira/xeno-llamacpp` `xeno_gguf.py` on `Qwen2.5-0.5B-Instruct` BF16 GGUF): **`66.68%`** size (`662,913,024 B` vs `994,156,608 B`), rebuilt file `sha256`-identical (`fde39737...`), preserving exact `fp16`/`bf16` perplexity (`14.4849 ± 0.419` vs `q4_k_m` `14.9989`).
   - **`ggml-cpu` runtime hook** (`XENO_GGML_BF16=1`, optional `XENO_GGML_VERIFY=1`): **`75.75%`** weight RAM (`713.66 MiB` vs `942.16 MiB` raw, `169/169` tensors `memcmp == 0`) with **`96.86 tok/s`** `pp512` prefill (`0.97×` parity vs `99.97 tok/s`). *Honest limit:* single-token `tg128` CPU decode is `5.27 tok/s` (`0.41×` vs `12.86 tok/s`) on 2 CPU cores.
2. **Models larger than RAM via `XENO-OS v3` lazy `mmap` (`LD_PRELOAD=/usr/local/lib/libxenofs.so`):**
   - [`osfs/libxenofs.c`](../../osfs/libxenofs.c) intercepts `open`/`pread`/`mmap` with `PROT_NONE` + `SIGSEGV` demand paging and FIFO hole-punching bounded by `XENO_OS_LAZY_WINDOW_MB` (default `64` MiB per file, `XENO_OS_LAZY_MIN=96` MiB). Pack `.gguf` once with `xenofs_pack`, delete the raw `.gguf`, and run `llama-server` over the `.gguf.xeno` container without modifying `llama.cpp` file I/O.
3. **Compressed multi-million exact retrieval for coding agents (`XPv4Mmap` via MCP):**
   - [`tools/xeno_xpv4_mcp.c`](../../tools/xeno_xpv4_mcp.c) exposes `xpv4_build_mmap`, `xpv4_search_mmap`, and `xeno_compress_check` over stdio JSON-RPC 2.0 (`xeno-xpv4-mcp --mcp`), delivering exact dual-bound Top-K retrieval with `INT8` pre-filtering (`0` recall misses vs brute force, `314×` lower resident RAM at 1M/2M vectors).

| Axis | Omarchy `UD-IQ4_XS` (4-bit) | XENO (`BF16 v4` + `XENO-OS v3` + `XPv4Mmap`) |
| :--- | :--- | :--- |
| **Precision / Audit** | Lossy 4-bit dynamic quant | **Bit-exact `BF16` (`memcmp == 0`, `0` PPL drift)** |
| **Storage Footprint** | ~25–30% of BF16 (lossy) | **`66.68%`** lossless GGUF sidecar / **`75.75%`** live `ggml-cpu` RAM |
| **Prefill / Decode** | Fast GPU/Vulkan `tg` & `pp` | **`96.86 tok/s` `pp512`** (`0.97×`); `tg128` `5.27 tok/s` (`0.41×`) on 2 CPU threads |
| **>RAM Streaming** | `--lazy-mode on` (raw Engram/GGUF) | **`XENO-OS v3` FIFO `PROT_NONE`/`SIGSEGV` (`XENO_OS_LAZY_WINDOW_MB`)** |
| **Agent Vector RAG** | External / app-specific | **Built-in `xeno-xpv4-mcp --mcp` (`XPv4Mmap`, `0` misses)** |

---

## Quickstart

### 1. Build the Podman image (from `XENO-2765` repo root)

```bash
bash integrations/omarchy/omarchy-xeno-serve.sh build
```

### 2. Serve a BF16 GGUF offline on `127.0.0.1:8080`

```bash
# Direct BF16 GGUF with XENO-BF16 v4 ggml-cpu hook (75.75% weight RAM) + memcmp==0 verify
bash integrations/omarchy/omarchy-xeno-serve.sh start \
  --model /models/qwen2.5-0.5b-instruct-bf16.gguf \
  --verify

# Or pack to .gguf.xeno, remove the raw .gguf, and stream via XENO-OS v3 lazy mmap
bash integrations/omarchy/omarchy-xeno-serve.sh pack /models/model-bf16.gguf
rm /models/model-bf16.gguf
bash integrations/omarchy/omarchy-xeno-serve.sh start \
  --model /models/model-bf16.gguf \
  --xenofs \
  --lazy-window-mb 64
```

Check container health and stop:

```bash
bash integrations/omarchy/omarchy-xeno-serve.sh health
bash integrations/omarchy/omarchy-xeno-serve.sh stop --unregister
```

> **Networking note:** `omarchy-xeno-serve.sh` defaults to an internal no-egress Podman network (`--internal` + `-p 127.0.0.1:8080:8080`) alongside `--offline --no-webui --cap-drop=ALL --read-only`, matching `omarchy-local-ai`'s zero-egress boundary while allowing loopback HTTP on `:8080`. Pass `--network-mode none` for strict `--network=none` isolation (`pack` and `mcp-health` always run with `--network=none`).

### 3. Register with Omarchy's Local Usage Panel

Copy [`local.json.example`](local.json.example) to `~/.config/omarchy/agents/local.json` (or let `omarchy-xeno-serve.sh start` manage it automatically):

```bash
mkdir -p ~/.config/omarchy/agents
cp integrations/omarchy/local.json.example ~/.config/omarchy/agents/local.json
```

`omarchy-agent-usage-local` reads `"providers": ["xeno-llamacpp"]` so turns routed to `xeno-llamacpp` appear under the **Local** tab in the agents panel.

### 4. Wire `xeno-xpv4-mcp --mcp` into Omarchy Agents

Copy [`mcp-config.example.json`](mcp-config.example.json) into your agent's MCP configuration (`~/.claude.json` / `.mcp.json` for Claude Code, or equivalent `mcpServers` block for OpenCode / pi / Codex):

- **Host binary** (installed from `tools/xeno_xpv4_mcp.c`):
  ```bash
  gcc -O2 -mavx2 -mbmi2 -mfma -ffp-contract=off -std=c99 -Wall -Wextra -Icore \
    tools/xeno_xpv4_mcp.c -o /usr/local/bin/xeno-xpv4-mcp -lm
  xeno-xpv4-mcp --health
  ```
- **Containerized stdio MCP** (`--network=none`):
  Replace `"command": "xeno-xpv4-mcp", "args": ["--mcp"]` with:
  ```json
  {
    "command": "podman",
    "args": [
      "run", "--rm", "-i", "--network=none",
      "--cap-drop=ALL", "--security-opt=no-new-privileges",
      "-v", "/path/to/indexes:/data:rw",
      "--entrypoint", "/usr/local/bin/xeno-xpv4-mcp",
      "localhost/xeno-llamacpp:latest", "--mcp"
    ]
  }
  ```
