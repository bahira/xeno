import json
import os
import shutil
import struct
import subprocess
import tempfile
import unittest

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestXpv4PlatoMcp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        gcc = shutil.which("gcc") or shutil.which("cc")
        if gcc is None:
            raise unittest.SkipTest("No C compiler (gcc/cc) found")
        cls.tmpdir = tempfile.TemporaryDirectory()
        cls.exe = os.path.join(
            cls.tmpdir.name, "xeno_xpv4_mcp.exe" if os.name == "nt" else "xeno_xpv4_mcp"
        )
        cmd = [
            gcc, "-O2", "-std=c99", "-Wall", "-Wextra",
            "-I", os.path.join(REPO, "core"),
            os.path.join(REPO, "tools", "xeno_xpv4_mcp.c"),
            "-o", cls.exe, "-lm",
        ]
        subprocess.check_call(cmd, cwd=REPO)

    @classmethod
    def tearDownClass(cls):
        cls.tmpdir.cleanup()

    def run_mcp(self, requests):
        payload = "\n".join(json.dumps(r) for r in requests) + "\n"
        proc = subprocess.run(
            [self.exe, "--mcp"],
            input=payload,
            text=True,
            capture_output=True,
            check=True,
            timeout=30,
        )
        return [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]

    def test_plato_cross_dim_zero_rebuild_mcp(self):
        rng = np.random.default_rng(123)
        n_vecs, d_a, d_b = 512, 64, 128
        bank_a = rng.standard_normal((n_vecs, d_a)).astype(np.float32)

        # True orthonormal rectangular lifting R: d_B x d_A (R^T R = I_{d_A})
        q_qr, _ = np.linalg.qr(rng.standard_normal((d_b, d_a)), mode="reduced")
        R = q_qr.astype(np.float32)
        muA = (rng.standard_normal(d_a) * 0.5).astype(np.float32)  # non-zero mean: exercises mu_A handling
        muB = rng.standard_normal(d_b).astype(np.float32) * 0.25
        s_scale = 1.85

        vec_path = os.path.join(self.tmpdir.name, "bank_a.f32")
        idx_path = os.path.join(self.tmpdir.name, "bank_a.xpv4")
        plato_path = os.path.join(self.tmpdir.name, "a_to_b.plato")
        bank_a.tofile(vec_path)

        with open(plato_path, "wb") as f:
            f.write(b"PLTO")
            f.write(struct.pack("<IIf", d_a, d_b, s_scale))
            f.write(muA.tobytes())
            f.write(muB.tobytes())
            f.write(R.tobytes())

        target_id = 317
        q_a = bank_a[target_id] * 2.0
        # Forward model B ~= muB + s * (A - muA) R^T, so the adjoint must recover q_a exactly
        q_b = muB + s_scale * (R @ (q_a - muA))

        resps = self.run_mcp([
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "xpv4_build_mmap",
                    "arguments": {
                        "input_path": vec_path,
                        "output_path": idx_path,
                        "rows": n_vecs,
                        "dim": d_a,
                    },
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "xpv4_plato_search_mmap",
                    "arguments": {
                        "index_path": idx_path,
                        "plato_key_path": plato_path,
                        "query": [float(v) for v in q_b],
                        "k": 5,
                    },
                },
            },
        ])
        tools = [t["name"] for t in resps[0]["result"]["tools"]]
        self.assertEqual(len(tools), 4)
        self.assertIn("xpv4_plato_search_mmap", tools)

        search_json = json.loads(resps[2]["result"]["content"][0]["text"])
        self.assertEqual(search_json["d"], d_a)
        self.assertEqual(search_json["ids"][0], target_id)


if __name__ == "__main__":
    unittest.main()
