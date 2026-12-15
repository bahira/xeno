# `xeno-xpv4-mcp` — Exact RAG & Lossless BF16 Verification MCP Server

`xeno-xpv4-mcp` (`tools/xeno_xpv4_mcp.c`) is a **pure C99, zero-dependency** stdio MCP server (`protocolVersion: "2024-11-05"`) providing exact Top-K vector retrieval with **`314×` less RAM** via `XPv4Mmap`, optional **private FWHT orthogonal rotation (`ortho_seed`)**, and bit-exact lossless `BF16` round-trip verification (`memcmp == 0`).

---

## 5-Line JSON Quickstart (Claude Code, Cursor, Claude Desktop)

Add this 5-line block to `.mcp.json` (Claude Code), `.cursor/mcp.json` (Cursor), or `claude_desktop_config.json`:

```json
{ "mcpServers": {
    "xeno-xpv4": {
      "command": "xeno-xpv4-mcp", "args": ["--mcp"]
    }
} }
```

### One-Line CLI / Docker Variants

* **Claude Code CLI:**
  ```bash
  claude mcp add xeno-xpv4 -- xeno-xpv4-mcp --mcp
  ```
* **Docker (zero local build):**
  ```json
  { "mcpServers": {
      "xeno-xpv4": {
        "command": "docker", "args": ["run", "-i", "--rm", "ghcr.io/bahira/xeno-xpv4-mcp"]
      }
  } }
  ```
* **Build from source in 1 command:**
  ```bash
  gcc -O2 -std=c99 -Wall -Wextra -Icore tools/xeno_xpv4_mcp.c -o xeno-xpv4-mcp -lm
  ```

---

## Exposed MCP Tools

| Tool | Key Arguments | Purpose |
| :--- | :--- | :--- |
| **`xpv4_build_mmap`** | `input_path`, `output_path`, `rows`, `dim`, optional `pages`, `i8`, `ortho_seed` | Build a 4 KiB-paged `.xpv4` out-of-core exact retrieval index from a raw `float32` binary file (`314×` RAM reduction at 1M/2M vectors, optional private FWHT `ortho_seed`). |
| **`xpv4_search_mmap`** | `index_path`, `query`, `k`, optional `prefilter`, `gamma`, `score_scale`, `ortho_seed` | Open `.xpv4` via `XPv4Mmap` and run exact Top-K (`INT8` pre-filter, `0` recall misses). Pass `ortho_seed` for Secret Orthogonal Walsh-Hadamard private rotation. |
| **`xeno_compress_check`** | `input_path`, optional `mode` (`"auto"`, `"best"`, `"v7"`) | Compress & round-trip verify a `uint16` `BF16` binary with `core/xeno_cross.h` (`memcmp == 0`). |

CLI flags: `--health` (prints JSON SIMD & feature readiness), `--version`, `--mcp` (default).

---

## Directory Submission Checklist & Copy-Paste Entries

This repository ships [`smithery.yaml`](../smithery.yaml), [`glama.json`](../glama.json), and [`Dockerfile.mcp`](../Dockerfile.mcp) at the repo root so external MCP catalogs can inspect and build `bahira/xeno` directly:

1. **Smithery** (`smithery.yaml` + `Dockerfile.mcp` ready):
   * Open <https://smithery.ai/new> (sign in via GitHub), select `bahira/xeno`, and deploy.
2. **Glama** (`glama.json` with `"maintainers": ["bahira"]` ready):
   * Open <https://glama.ai/mcp/servers>, submit/claim `https://github.com/bahira/xeno` via GitHub OAuth.
3. **Awesome-MCP (`punkpeye/awesome-mcp-servers`)**:
   * Ready-to-paste Markdown line for PR under **Search** / **Developer Tools**:
     ```markdown
     - [bahira/xeno (`xeno-xpv4-mcp`)](https://github.com/bahira/xeno/blob/main/docs/MCP_DIRECTORY.md) - Pure C99 zero-dependency stdio MCP server for exact Top-K RAG (`314x` RAM cut via `XPv4Mmap`), private FWHT (`ortho_seed`) search, and lossless `BF16` verification (`memcmp == 0`).
     ```
4. **Official Registry (`modelcontextprotocol/servers`)**:
   * Same one-line description referencing `https://github.com/bahira/xeno/blob/main/tools/xeno_xpv4_mcp.c` and [`docs/MCP_DIRECTORY.md`](MCP_DIRECTORY.md).
