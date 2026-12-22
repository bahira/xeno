"""Pytest suite for the standalone C99 stdio MCP server & CLI (tools/xeno_xpv4_mcp.c).

Compiles tools/xeno_xpv4_mcp.c into a pytest tmp_path executable and verifies:
  1. --version and --health CLI flags
  2. MCP JSON-RPC 2.0 initialize, notifications/initialized, and tools/list
  3. xpv4_build_mmap + xpv4_search_mmap exact Top-K vs NumPy float32 brute force (0 misses)
  4. xeno_compress_check lossless bit-exact round-trip (memcmp == 0) and <100% ratio on BF16
  5. JSON-RPC error codes on malformed JSON, unknown methods, bad arguments, and missing files
  6. Scalar fallback build (-DXENO_FORCE_SCALAR) compilation and runtime parity
"""

import json
import os
import platform
import shutil
import subprocess
import sys

import numpy as np
import pytest

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_REPO, "tools", "xeno_xpv4_mcp.c")
_CORE = os.path.join(_REPO, "core")


def _find_gcc():
    if sys.platform == "win32":
        mingw = r"C:\ProgramData\mingw64\mingw64\bin\gcc.exe"
        if os.path.exists(mingw):
            return mingw
    gcc = shutil.which("gcc") or shutil.which("cc")
    if not gcc:
        pytest.skip("No C compiler (gcc/cc) found")
    return gcc


def _compile_mcp(out_exe, extra_flags=None):
    gcc = _find_gcc()
    cmd = [
        gcc,
        "-O2",
        "-ffp-contract=off",
        "-std=c99",
        "-Wall",
        "-Wextra",
        "-Wno-unknown-pragmas",
    ]
    if extra_flags:
        cmd.extend(extra_flags)
    else:
        if platform.machine().lower() not in ("x86_64", "amd64", "i386", "i686"):
            pytest.skip("Default AVX2 flags require an x86 host")
        cmd.extend(["-mavx2", "-mbmi2", "-mfma"])
    cmd.extend([f"-I{_CORE}", _SRC, "-o", str(out_exe), "-lm"])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, (
        f"Compilation failed ({' '.join(cmd)}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    return str(out_exe)


@pytest.fixture(scope="module")
def mcp_bin(tmp_path_factory):
    bdir = tmp_path_factory.mktemp("xpv4_mcp_bin")
    exe_name = "xeno_xpv4_mcp.exe" if sys.platform == "win32" else "xeno_xpv4_mcp"
    return _compile_mcp(bdir / exe_name)


class _McpSession:
    def __init__(self, exe_path):
        self.proc = subprocess.Popen(
            [exe_path, "--mcp"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        self._next_id = 1

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def close(self):
        if self.proc.poll() is None:
            try:
                self.proc.stdin.close()
            except OSError:
                pass
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)

    def send_raw(self, line_text):
        self.proc.stdin.write(line_text + "\n")
        self.proc.stdin.flush()

    def recv_json(self):
        line = self.proc.stdout.readline()
        assert line, f"EOF from MCP server; stderr={self.proc.stderr.read()}"
        return json.loads(line)

    def request(self, method, params=None):
        req_id = self._next_id
        self._next_id += 1
        payload = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            payload["params"] = params
        self.send_raw(json.dumps(payload))
        resp = self.recv_json()
        assert resp.get("jsonrpc") == "2.0"
        assert resp.get("id") == req_id
        return resp

    def notify(self, method, params=None):
        payload = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        self.send_raw(json.dumps(payload))

    def call_tool(self, name, arguments):
        resp = self.request("tools/call", {"name": name, "arguments": arguments})
        assert "error" not in resp, f"Unexpected JSON-RPC error: {resp.get('error')}"
        result = resp["result"]
        assert result.get("isError") is False
        content = result["content"]
        assert len(content) == 1 and content[0]["type"] == "text"
        return json.loads(content[0]["text"])


def _make_clustered_vectors(rows, dim, n_clusters=16, seed=42):
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((n_clusters, dim)).astype(np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    assign = np.repeat(np.arange(n_clusters), (rows + n_clusters - 1) // n_clusters)[:rows]
    noise = rng.standard_normal((rows, dim)).astype(np.float32) * 0.06
    scales = rng.uniform(0.7, 1.4, size=(rows, 1)).astype(np.float32)
    keys = np.ascontiguousarray((centers[assign] + noise) * scales, dtype=np.float32)
    return keys, centers


def _numpy_topk_bruteforce(keys, query, k, gamma=0, score_scale=1.0):
    k_f32 = keys.astype(np.float32)
    q_f32 = query.astype(np.float32)
    dots = k_f32.astype(np.float64) @ q_f32.astype(np.float64)
    if gamma == 1:
        kn2 = np.sum(k_f32.astype(np.float64) ** 2, axis=1)
        scores = (dots - 0.5 * kn2) * float(score_scale)
    else:
        scores = dots * float(score_scale)
    order = np.argsort(-scores, kind="stable")[:k]
    return order.astype(np.uint32), scores[order].astype(np.float32)


def test_cli_version_and_health(mcp_bin):
    ver = subprocess.run([mcp_bin, "--version"], capture_output=True, text=True, check=True)
    assert "xeno-xpv4" in ver.stdout
    assert "1.0.0" in ver.stdout

    hl = subprocess.run([mcp_bin, "--health"], capture_output=True, text=True, check=True)
    data = json.loads(hl.stdout)
    assert data["status"] == "ok"
    assert data["server"] == "xeno-xpv4"
    assert data["version"] == "1.0.0"
    assert isinstance(data["simd"]["avx2"], bool)
    assert isinstance(data["simd"]["avx512"], bool)
    assert isinstance(data["simd"]["bmi2"], bool)
    assert isinstance(data["simd"]["fma"], bool)
    assert isinstance(data["simd"]["neon"], bool)
    assert isinstance(data["simd"]["xeno_have_neon"], int)
    assert data["simd"]["force_scalar"] is False
    assert data["limits"]["max_dim"] == 512
    assert data["limits"]["mmap_page_bytes"] == 4096


def test_mcp_initialize_and_tools_list(mcp_bin):
    with _McpSession(mcp_bin) as sess:
        init_resp = sess.request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "pytest", "version": "1.0"},
            },
        )
        res = init_resp["result"]
        assert res["protocolVersion"] == "2024-11-05"
        assert res["capabilities"] == {"tools": {}}
        assert res["serverInfo"] == {"name": "xeno-xpv4", "version": "1.0.0"}

        # Notification must produce zero output; next request must align 1:1
        sess.notify("notifications/initialized")

        tools_resp = sess.request("tools/list")
        tools = tools_resp["result"]["tools"]
        names = [t["name"] for t in tools]
        assert names == [
            "xpv4_build_mmap",
            "xpv4_search_mmap",
            "xpv4_plato_search_mmap",
            "xeno_compress_check",
        ]
        for t in tools:
            assert "description" in t and t["description"]
            assert t["inputSchema"]["type"] == "object"
        tools_by_name = {t["name"]: t for t in tools}
        assert "ortho_seed" in tools_by_name["xpv4_build_mmap"]["inputSchema"]["properties"]
        assert "ortho_seed" in tools_by_name["xpv4_search_mmap"]["inputSchema"]["properties"]


def test_mcp_xpv4_build_and_search_mmap_exact(mcp_bin, tmp_path):
    rows, dim = 1025, 67  # non-block-multiple rows and non-32-aligned dim
    keys, centers = _make_clustered_vectors(rows, dim, n_clusters=16, seed=7)
    vec_path = tmp_path / "vectors.f32"
    idx_path = tmp_path / "vectors.xpv4"
    keys.tofile(vec_path)

    with _McpSession(mcp_bin) as sess:
        sess.request("initialize")
        sess.notify("notifications/initialized")

        build_res = sess.call_tool(
            "xpv4_build_mmap",
            {
                "input_path": str(vec_path),
                "output_path": str(idx_path),
                "rows": rows,
                "dim": dim,
                "pages": 5,
            },
        )
        assert build_res["status"] == "ok"
        assert build_res["rows"] == rows
        assert build_res["dim"] == dim
        assert build_res["d_pad"] == 96
        assert build_res["n_pages"] == 5
        assert build_res["page_bytes"] == 4096
        assert build_res["has_i8"] is True
        assert idx_path.exists()
        assert idx_path.stat().st_size % 4096 == 0

        rng = np.random.default_rng(123)
        for gamma in (0, 1):
            for prefilter in ("i8", "off", "auto"):
                q = (centers[gamma * 3 + 2] + 0.02 * rng.standard_normal(dim)).astype(np.float32)
                k = 10
                search_res = sess.call_tool(
                    "xpv4_search_mmap",
                    {
                        "index_path": str(idx_path),
                        "query": q.tolist(),
                        "k": k,
                        "prefilter": prefilter,
                        "gamma": gamma,
                    },
                )
                got_ids = np.array(search_res["ids"], dtype=np.uint32)
                got_scores = np.array(search_res["scores"], dtype=np.float32)
                ref_ids, ref_scores = _numpy_topk_bruteforce(keys, q, k, gamma=gamma, score_scale=1.0)

                assert len(got_ids) == k
                misses = len(set(ref_ids.tolist()) - set(got_ids.tolist()))
                assert misses == 0, f"gamma={gamma} prefilter={prefilter}: {misses} misses"
                max_diff = float(np.max(np.abs(got_scores.astype(np.float64) - ref_scores.astype(np.float64))))
                assert max_diff < 1e-4, f"gamma={gamma} prefilter={prefilter}: max_diff={max_diff}"
                assert np.array_equal(got_ids, ref_ids) or max_diff < 1e-4

                if prefilter == "i8":
                    assert search_res["prefilter_used"] is True
                elif prefilter == "off":
                    assert search_res["prefilter_used"] is False


def _f32_to_bf16_u16(arr):
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    return ((u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(
        np.uint16
    )


def test_mcp_xeno_compress_check_bf16(mcp_bin, tmp_path):
    # Realistic LLM-like BF16 weight distribution (Gaussian -> exponent concentration).
    # 1. Block-aligned tensor (4 * XENO_V7_BLK): assert lossless round-trip AND <100% ratio.
    n_weights = 4 * 16384
    rng = np.random.default_rng(2026)
    bf16_u16 = _f32_to_bf16_u16(rng.standard_normal(n_weights) * 0.02)
    bf16_path = tmp_path / "weights.bf16"
    bf16_u16.tofile(bf16_path)

    # 2. Non-block-multiple tensor: verify partial-block padding/unpadding is still bit-exact.
    n_tail = 16384 + 123
    bf16_tail = _f32_to_bf16_u16(rng.standard_normal(n_tail) * 0.02)
    tail_path = tmp_path / "weights_tail.bf16"
    bf16_tail.tofile(tail_path)

    with _McpSession(mcp_bin) as sess:
        sess.request("initialize")
        sess.notify("notifications/initialized")

        for mode in ("auto", "v7"):
            res = sess.call_tool(
                "xeno_compress_check",
                {"input_path": str(bf16_path), "mode": mode},
            )
            assert res["raw_bytes"] == n_weights * 2
            assert res["n_weights"] == n_weights
            assert res["bit_exact"] is True
            assert res["compressed_bytes"] < res["raw_bytes"]
            assert 0.0 < res["ratio"] < 1.0
            assert res["ratio_pct"] < 100.0

            tail_res = sess.call_tool(
                "xeno_compress_check",
                {"input_path": str(tail_path), "mode": mode},
            )
            assert tail_res["raw_bytes"] == n_tail * 2
            assert tail_res["n_weights"] == n_tail
            assert tail_res["bit_exact"] is True


def test_mcp_error_handling(mcp_bin, tmp_path):
    with _McpSession(mcp_bin) as sess:
        # Malformed JSON -> -32700
        sess.send_raw("{bad json")
        r = sess.recv_json()
        assert r["error"]["code"] == -32700

        # Unknown method -> -32601
        r = sess.request("nonexistent/method")
        assert r["error"]["code"] == -32601

        # Unknown tool -> -32602
        r = sess.request("tools/call", {"name": "no_such_tool", "arguments": {}})
        assert r["error"]["code"] == -32602

        # Bad args for xpv4_build_mmap -> -32602
        r = sess.request(
            "tools/call",
            {
                "name": "xpv4_build_mmap",
                "arguments": {"input_path": "a", "output_path": "b", "rows": 0, "dim": 16},
            },
        )
        assert r["error"]["code"] == -32602

        # Bad args for xeno_compress_check (bad mode) -> -32602
        r = sess.request(
            "tools/call",
            {
                "name": "xeno_compress_check",
                "arguments": {"input_path": str(tmp_path / "missing.bf16"), "mode": "bogus"},
            },
        )
        assert r["error"]["code"] == -32602

        # Missing index file -> -32000
        r = sess.request(
            "tools/call",
            {
                "name": "xpv4_search_mmap",
                "arguments": {"index_path": str(tmp_path / "missing.xpv4"), "query": [1.0, 2.0], "k": 1},
            },
        )
        assert r["error"]["code"] == -32000


def test_scalar_fallback_build(tmp_path):
    exe_name = "xeno_xpv4_mcp_scalar.exe" if sys.platform == "win32" else "xeno_xpv4_mcp_scalar"
    scalar_exe = _compile_mcp(tmp_path / exe_name, extra_flags=["-DXENO_FORCE_SCALAR"])

    hl = subprocess.run([scalar_exe, "--health"], capture_output=True, text=True, check=True)
    data = json.loads(hl.stdout)
    assert data["simd"]["force_scalar"] is True
    assert data["simd"]["xeno_have_avx2"] == 0

    # Quick end-to-end check on scalar binary
    rng = np.random.default_rng(99)
    bf16 = _f32_to_bf16_u16(rng.standard_normal(2 * 16384) * 0.02)
    bf16_path = tmp_path / "scalar.bf16"
    bf16.tofile(bf16_path)

    with _McpSession(scalar_exe) as sess:
        sess.request("initialize")
        res = sess.call_tool("xeno_compress_check", {"input_path": str(bf16_path), "mode": "auto"})
        assert res["bit_exact"] is True
        assert res["compressed_bytes"] < res["raw_bytes"]


@pytest.mark.parametrize("dim,expected_ortho_dim", [(48, 64), (64, 64)])
def test_mcp_xpv4_ortho_wh_private_exact_search(mcp_bin, tmp_path, dim, expected_ortho_dim):
    rows = 1025
    keys, centers = _make_clustered_vectors(rows, dim, n_clusters=16, seed=70 + dim)
    vec_path = tmp_path / f"vectors_d{dim}.f32"
    idx_path = tmp_path / f"vectors_d{dim}_ortho.xpv4"
    keys.tofile(vec_path)

    ortho_seed = 1337
    wrong_seed = 9999
    k = 10

    with _McpSession(mcp_bin) as sess:
        sess.request("initialize")
        sess.notify("notifications/initialized")

        build_res = sess.call_tool(
            "xpv4_build_mmap",
            {
                "input_path": str(vec_path),
                "output_path": str(idx_path),
                "rows": rows,
                "dim": dim,
                "ortho_seed": ortho_seed,
            },
        )
        assert build_res["status"] == "ok"
        assert build_res["rows"] == rows
        assert build_res["dim"] == expected_ortho_dim
        assert build_res["ortho_seed"] == ortho_seed
        assert build_res["ortho_dim"] == expected_ortho_dim
        assert build_res["has_i8"] is True

        rng = np.random.default_rng(2025 + dim)
        for gamma in (0, 1):
            q = (centers[gamma * 5 + 1] + 0.02 * rng.standard_normal(dim)).astype(np.float32)
            ref_ids, ref_scores = _numpy_topk_bruteforce(keys, q, k, gamma=gamma, score_scale=1.0)
            ref_set = set(ref_ids.tolist())

            for prefilter in ("i8", "off"):
                search_res = sess.call_tool(
                    "xpv4_search_mmap",
                    {
                        "index_path": str(idx_path),
                        "query": q.tolist(),
                        "k": k,
                        "prefilter": prefilter,
                        "gamma": gamma,
                        "ortho_seed": ortho_seed,
                    },
                )
                assert search_res["ortho_seed"] == ortho_seed
                assert search_res["d"] == expected_ortho_dim
                got_ids = np.array(search_res["ids"], dtype=np.uint32)
                got_scores = np.array(search_res["scores"], dtype=np.float32)

                assert len(got_ids) == k
                misses = len(ref_set - set(got_ids.tolist()))
                assert misses == 0, f"dim={dim} gamma={gamma} prefilter={prefilter}: {misses} misses"
                max_diff = float(np.max(np.abs(got_scores.astype(np.float64) - ref_scores.astype(np.float64))))
                assert max_diff < 1e-3, f"dim={dim} gamma={gamma} prefilter={prefilter}: max_diff={max_diff}"

            # Privacy decorrelation check: wrong seed (9999) must not match true top-K
            wrong_seed_res = sess.call_tool(
                "xpv4_search_mmap",
                {
                    "index_path": str(idx_path),
                    "query": q.tolist(),
                    "k": k,
                    "prefilter": "off",
                    "gamma": gamma,
                    "ortho_seed": wrong_seed,
                },
            )
            wrong_seed_set = set(wrong_seed_res["ids"])
            assert wrong_seed_set != ref_set
            assert len(wrong_seed_set & ref_set) < k // 2

            # Privacy decorrelation check: unrotated query (ortho_seed=0)
            if dim != expected_ortho_dim:
                # Raw dim query with ortho_seed=0 fails dimension check (-32602)
                err_resp = sess.request(
                    "tools/call",
                    {
                        "name": "xpv4_search_mmap",
                        "arguments": {
                            "index_path": str(idx_path),
                            "query": q.tolist(),
                            "k": k,
                            "gamma": gamma,
                            "ortho_seed": 0,
                        },
                    },
                )
                assert err_resp["error"]["code"] == -32602
                q_unrotated = np.pad(q, (0, expected_ortho_dim - dim)).tolist()
            else:
                q_unrotated = q.tolist()

            zero_seed_res = sess.call_tool(
                "xpv4_search_mmap",
                {
                    "index_path": str(idx_path),
                    "query": q_unrotated,
                    "k": k,
                    "prefilter": "off",
                    "gamma": gamma,
                    "ortho_seed": 0,
                },
            )
            assert "ortho_seed" not in zero_seed_res
            zero_seed_set = set(zero_seed_res["ids"])
            assert zero_seed_set != ref_set
            assert len(zero_seed_set & ref_set) < k // 2

        # Negative ortho_seed rejected cleanly (-32602)
        bad_seed_resp = sess.request(
            "tools/call",
            {
                "name": "xpv4_build_mmap",
                "arguments": {
                    "input_path": str(vec_path),
                    "output_path": str(idx_path),
                    "rows": rows,
                    "dim": dim,
                    "ortho_seed": -1,
                },
            },
        )
        assert bad_seed_resp["error"]["code"] == -32602
