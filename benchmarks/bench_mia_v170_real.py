#!/usr/bin/env python3
"""Real-model CPU FP32 falsification benchmark for Mia v1.7.0 / PR #126 pillars (MIT).

Zero-leakage, offline-only (`local_files_only=True`, `seed=20261231`) benchmark on:
  - Qwen/Qwen2.5-0.5B-Instruct (24L full-attn, no QK-Norm, k_proj.bias=True, V=151936)
  - LiquidAI/LFM2-350M         (16L hybrid 6 full-attn + 10 conv, QK-Norm=True, V=65536)

Measures 3 concrete pillars on REAL weights, REAL activations, and REAL tokenizers:
  1. FP4_E2M1_G16 (4.50 bpe, 9 B/16) in zero-reprefill KV cartridges:
     - Compiles core/xeno_kv_gauge.h into a temp shared lib (cleaned up in finally)
       and checks C99/Python byte-exact parity against xeno_py.kv_gauge on real K/V tensors.
     - Compares fresh_prefill_oracle, gauge_shift_rot_fp4 (uncentered negative control),
       pre_mu_shifted_fp4, pre_mu_shifted_q4, and pre_mu_shifted_q3 on DOC_A + DOC_B + Q.
     - Verifies XGC1 pack/unpack/compose roundtrip bytes, SHA-256 digests, and tamper checks.
  2. fitq2.py Hessian quantization & HotColdVocabPlan on REAL lm_head (+ mid-layer down_proj/w2):
     - Disjoint calibration hidden states X_calib -> H_calib = X^T X / N + lambda I,
       held-out eval hidden states X_eval (zero leakage).
     - Compares raw symmetric INT4-G16, raw FP4-E2M1-G16 / Q4-SPEAR, Cauchy-Schwarz scales,
       block-LDLQ Hessian error feedback, SVH Hessian row-scale refit, and combined CS+LDLQ+SVH.
     - Builds HotColdVocabPlan on the FULL real lm_head (V=151936 / V=65536) and checks exact
       Cauchy-Schwarz cold skip % and top-1/top-5 miss counts vs full FP32 reference.
  3. dflash_tree.py on REAL model outputs & tokenizers:
     - JsonShadowSuffixDrafter vs raw SuffixAutomatonDrafter on real JSON-escaped code/tool-call
       strings tokenized by the real Qwen2.5 and LFM2 tokenizers.
     - SurvivalStopModel + q_age_relax + regime_draft_temp calibrated and evaluated on real
       entropy/margin/accept traces produced by FP32 target vs Q2-SPEAR-LSQ quantized lm_head
       drafts over disjoint calibration and evaluation prompts.

Writes LF-only JSON receipt to docs/data/mia_v170_real_receipt_2026_12_31.json.
No git commands are invoked; reproducibility uses SHA-256 hashes of source files and payload.
"""
from __future__ import annotations

import ctypes
import datetime as dt
import gc
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

REPO = Path(__file__).resolve().parent.parent
if str(REPO / "xeno_py") not in sys.path:
    sys.path.insert(0, str(REPO / "xeno_py"))

from xeno_py import dflash_tree as dft  # noqa: E402
from xeno_py import fitq2  # noqa: E402
from xeno_py import kv_gauge as kvg_py  # noqa: E402

OUT_JSON = REPO / "docs" / "data" / "mia_v170_real_receipt_2026_12_31.json"

if os.name == "nt" and os.path.isdir(r"C:\ProgramData\mingw64\mingw64\bin"):
    os.add_dll_directory(r"C:\ProgramData\mingw64\mingw64\bin")

SEED = 20261231
ROT_SEED = 0x58454E4F
ROT_BLOCK = 64

CODEC_IDS = {
    "fp16": int(kvg_py.KvCodecId.FP16),
    "q4": int(kvg_py.KvCodecId.Q4_SPEAR),
    "q3": int(kvg_py.KvCodecId.Q3_GAUSS),
    "q2_lsq": int(kvg_py.KvCodecId.Q2_SPEAR_LSQ),
    "fp4": int(kvg_py.KvCodecId.FP4_E2M1_G16),
}

MODEL_IDS = [
    "Qwen/Qwen2.5-0.5B-Instruct",
    "LiquidAI/LFM2-350M",
]

# ---------------------------------------------------------------------------
# Pillar 1 disjoint documents & queries (exact match to bench_cartridge_and_dyadic_real.py)
# ---------------------------------------------------------------------------
DOC_A = (
    "MEMORANDUM: MARITIME HARBOUR OPERATIONS DOSSIER (SECTION ALPHA).\n"
    "During the autumn refit cycle at Port Esbjerg, marine surveyors inspected the diesel-electric "
    "research vessel MV Skagerrak prior to her North Sea acoustic bathymetry campaign. Hull plate "
    "thickness measurements along frames 42 through 88 stayed within nominal tolerance, averaging "
    "14.6 millimeters after ultrasonic descaling. Ballast pump valve manifolds were pressure-tested "
    "to 420 kPa with zero weeping detected across the bronze flanges, and the starboard azimuth "
    "thruster received fresh synthetic gear oil after spectrographic wear analysis confirmed low "
    "copper particulate counts.\n"
    "Dockside telemetry archived for this deployment specifies the following verified registry:\n"
    "VESSEL_CALLSIGN_ALPHA = 48291\n"
    "ASSIGNED_BERTH_ALPHA = Berth 14-West\n"
    "CHIEF_ENGINEER_ALPHA = Helena Lindqvist\n"
    "COOLANT_PRESSURE_ALPHA = 312 kPa\n"
    "Bridge navigation checks verified dual-band radar alignment, gyrocompass drift below 0.04 "
    "degrees per hour, and emergency diesel generator auto-transfer within 11 seconds of shore "
    "power isolation. Weather routing bulletins anticipate moderate westerly swells of 2.4 meters "
    "near Dogger Bank with surface wind gusts declining after midnight UTC.\n"
)

DOC_B = (
    "FIELD REPORT: ALPINE HYDROLOGY OBSERVATORY (SECTION BETA).\n"
    "High-altitude technicians serviced the automated meteorological mast above the Lauterbrunnen "
    "catchment following three consecutive weeks of freeze-thaw cycling. Rimed anemometer cups "
    "were swapped for heated titanium assemblies, and the solar charge controller firmware was "
    "updated to mitigate battery impedance rise below minus eighteen degrees Celsius. Differential "
    "snow-pillow transducers recorded stable accumulation gradients across the north-facing cirque, "
    "while dye-tracer conductivity probes downstream measured delayed meltwater breakthrough peaks "
    "relative to the prior decade baseline.\n"
    "Observatory dispatch metadata recorded for this winter season is listed below:\n"
    "STATION_BEACON_BETA = 73504\n"
    "RIDGE_ELEVATION_BETA = 2840 m\n"
    "LEAD_OBSERVER_BETA = Kenji Takahashi\n"
    "SNOWPACK_DEPTH_BETA = 164 cm\n"
    "Optical turbidity sensors inside the glacial outflow flume remained calibrated against formazin "
    "reference standards within 1.8 percent full scale. Acoustic telemetry uplinks transmitted clean "
    "CRC-verified hourly packets through the valley repeater even during heavy sleet attenuation.\n"
)

Q_CONTINUATION_PREFIX = (
    "\n\nSUMMARY NOTE:\n"
    "Reviewing both field documents together, the engineering teams confirmed that "
)
Q_CONTINUATION_TARGET = (
    "all sensor calibrations, mechanical tolerances, and telemetry links remained nominal "
    "prior to winter deployment across the coastal and alpine sites."
)

Q_NEEDLE_A_PREFIX = (
    "\n\nQUESTION: From Section Alpha above, what is the exact numeric value of VESSEL_CALLSIGN_ALPHA?\n"
    "ANSWER: VESSEL_CALLSIGN_ALPHA ="
)
Q_NEEDLE_A_TARGET = " 48291"

Q_NEEDLE_B_PREFIX = (
    "\n\nQUESTION: From Section Beta above, what is the exact numeric value of STATION_BEACON_BETA?\n"
    "ANSWER: STATION_BEACON_BETA ="
)
Q_NEEDLE_B_TARGET = " 73504"

Q_NEEDLE_BOTH_PREFIX = (
    "\n\nQUESTION: List both exact registry codes from Section Alpha and Section Beta.\n"
    "ANSWER: VESSEL_CALLSIGN_ALPHA ="
)
Q_NEEDLE_BOTH_TARGET = " 48291, STATION_BEACON_BETA = 73504"

# ---------------------------------------------------------------------------
# Pillar 2 disjoint calibration & evaluation corpora (zero overlap with Pillar 1)
# ---------------------------------------------------------------------------
FITQ_CALIB_TEXTS = [
    (
        "Operating systems schedule runnable threads across NUMA domains to minimize remote DRAM "
        "traffic while preserving L1 and L2 instruction cache locality. Modern virtual memory "
        "subsystems map anonymous pages lazily on first write fault, coalescing contiguous physical "
        "frames into transparent huge pages only when background compaction pressure stays low. "
        "Interrupt coalescing trades tail latency for higher network throughput under saturated "
        "100 GbE links, and io_uring submission rings eliminate repeated syscall transitions when "
        "batching NVMe page reads from striped NVMe arrays.\n"
    ),
    (
        "def compute_running_stats(samples):\n"
        "    count = 0\n"
        "    mean = 0.0\n"
        "    m2 = 0.0\n"
        "    for x in samples:\n"
        "        count += 1\n"
        "        delta = x - mean\n"
        "        mean += delta / count\n"
        "        m2 += delta * (x - mean)\n"
        "    var = (m2 / (count - 1)) if count > 1 else 0.0\n"
        "    return {'count': count, 'mean': mean, 'variance': var}\n"
    ),
    (
        "In numerical linear algebra, Cholesky factorization decomposes a symmetric positive-definite "
        "Hessian matrix H = U^T U in O(K^3 / 3) floating-point operations. Adding a small diagonal "
        "damping term proportional to the average eigenvalue prevents pivot breakdown when activation "
        "covariances exhibit rank deficiency across collinear hidden channels. Error feedback along "
        "the triangular factor transfers quantization rounding residuals into unquantized columns.\n"
    ),
    (
        '{"service": "router", "endpoint": "/v2/dispatch", "retries": 3, '
        '"headers": {"Content-Type": "application/json", "X-Trace-Id": "a91f-44c0"}, '
        '"payload": {"model": "local-fp32", "max_tokens": 128, "temperature": 0.0}}\n'
    ),
    (
        "Regional power grids balance fluctuating solar and wind generation against spinning turbine "
        "inertia and utility-scale lithium iron phosphate battery banks. Grid-forming inverters "
        "synthesize virtual synchronous reactance so frequency excursions stay inside tight 50 Hz "
        "deadbands during feeder faults, while HVDC interconnectors move surplus offshore wind "
        "southward with resistive losses under three percent per thousand kilometers.\n"
    ),
]

FITQ_EVAL_TEXTS = [
    (
        "Compiler register allocators model live value intervals as interference graphs and apply "
        "greedy spill-cost coloring when pressure exceeds physical vector lanes. Software pipelining "
        "overlaps memory loads from iteration k+2 with fused multiply-add instructions for iteration "
        "k, hiding DRAM bank conflicts without exceeding instruction-cache capacity.\n"
    ),
    (
        "def binary_search_left(items, target):\n"
        "    lo, hi = 0, len(items)\n"
        "    while lo < hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if items[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid\n"
        "    return lo\n"
    ),
    (
        '{"action": "read_log", "path": "C:\\\\var\\\\log\\\\worker.log", "lines": 200, '
        '"filter": "status=ok\\tlatency_ms<12"}\n'
    ),
]

# ---------------------------------------------------------------------------
# Pillar 3 JSON-escaped code/tool-call corpus & SurvivalStopModel prompts
# ---------------------------------------------------------------------------
JSON_SHADOW_RAW_DOC = (
    '"""Service configuration loader for Windows and POSIX nodes."""\n'
    "import json\n"
    "import re\n\n"
    'DEFAULT_PATH = "C:\\Users\\engineer\\workspace\\configs\\cluster.json"\n'
    'LINE_PATTERN = r"^(\\d{4}-\\d{2}-\\d{2})\\t\\[INFO\\]\\s+\\\"([^\\\"]+)\\\"\\s*->\\s*(\\d+)$"\n\n'
    "def format_report(host: str, latency_ms: float, status: str) -> str:\n"
    '    header = "host\\tstatus\\tlatency_ms\\n"\n'
    '    row = f"{host}\\t{status}\\t{latency_ms:.2f}\\n"\n'
    '    note = "Verified path \\"C:\\\\opt\\\\xeno\\\\bin\\\\runner\\" with zero warnings.\\n"\n'
    "    return header + row + note\n\n"
    "def load_thresholds(raw_text: str) -> dict:\n"
    '    """Parse key=value\\n entries while skipping # comments."""\n'
    "    table = {}\n"
    '    for line in raw_text.split("\\n"):\n'
    "        stripped = line.strip()\n"
    '        if not stripped or stripped.startswith("#"):\n'
    "            continue\n"
    '        key, value = stripped.split("=", 1)\n'
    "        table[key.strip()] = float(value.strip())\n"
    "    return table\n"
)

SURVIVAL_CALIB_PROMPTS = [
    (
        "The International Astronomical Union classifies minor planets according to orbital "
        "eccentricity, semi-major axis, and inclination relative to the ecliptic plane. "
        "Resonant trans-Neptunian objects remain locked in integer mean-motion ratios with "
        "Neptune, preventing close encounters over gigayear timescales. Spectroscopy in the "
        "near infrared reveals crystalline water ice, methane frost, and tholin-rich reddish "
        "crusts darkened by cosmic ray bombardment.\n\n"
        "def dijkstra(adj, source):\n"
        "    import heapq\n"
        "    dist = {source: 0.0}\n"
        "    pq = [(0.0, source)]\n"
        "    while pq:\n"
        "        d, u = heapq.heappop(pq)\n"
        "        if d > dist[u]:\n"
        "            continue\n"
        "        for v, w in adj.get(u, ()):\n"
        "            nd = d + w\n"
        "            if nd < dist.get(v, float('inf')):\n"
        "                dist[v] = nd\n"
        "                heapq.heappush(pq, (nd, v))\n"
        "    return dist\n"
    ),
    (
        '{"tool": "execute_patch", "target": "src/scheduler/queue.py", '
        '"changes": [{"line": 42, "op": "replace", "text": "if depth >= limit:\\n    return False\\n"}, '
        '{"line": 88, "op": "insert", "text": "metrics[\\"retries\\"] += 1\\n"}], '
        '"dry_run": false, "timeout_s": 30}\n\n'
        "Question: Why does a ring buffer avoid heap allocations during steady-state logging?\n"
        "Answer: A ring buffer preallocates a fixed contiguous array once at startup and advances "
        "read and write cursors modulo capacity, eliminating per-message malloc overhead and "
        "keeping producer and consumer memory accesses cache-friendly with bounded latency.\n"
    ),
]

SURVIVAL_EVAL_PROMPTS = [
    (
        "Subsea fiber-optic cables carry transoceanic internet traffic inside polyethylene-insulated "
        "copper power conductors feeding erbium-doped optical amplifiers every sixty kilometers. "
        "Dense wavelength-division multiplexing packs dozens of independent laser channels onto "
        "each glass pair, while coherent digital signal processors compensate chromatic dispersion "
        "and polarization-mode drift in real time.\n\n"
        "def transpose_matrix(mat):\n"
        "    if not mat:\n"
        "        return []\n"
        "    rows, cols = len(mat), len(mat[0])\n"
        "    return [[mat[r][c] for r in range(rows)] for c in range(cols)]\n"
    ),
    (
        '{"tool": "search_files", "directory": "docs/notes", "pattern": "TODO|FIXME", '
        '"include_ext": [".md", ".py", ".h"], "case_sensitive": false, "max_results": 25}\n\n'
        "Question: What is the main difference between symmetric and asymmetric quantization?\n"
        "Answer: Symmetric quantization maps zero directly to code zero using a single scale factor "
        "around the origin, which avoids zero-point correction terms in dot products. Asymmetric "
        "quantization shifts the range with an offset to fit skewed distributions more tightly.\n"
    ),
]

# ---------------------------------------------------------------------------
# C99 wrapper for core/xeno_kv_gauge.h (compiled into temp dir, deleted in finally)
# ---------------------------------------------------------------------------
KVG_C_WRAPPER = r"""
#include "xeno_kv_gauge.h"
#ifdef _WIN32
#define XEXP __declspec(dllexport)
#else
#define XEXP
#endif

XEXP int kvg_shift_rope_prefix(
    const float *rows_in, uint32_t n_rows, uint32_t head_dim, uint32_t rot_dim,
    uint32_t rope_dim_full, double freq_base, int64_t delta_pos, float *rows_out
) {
    return xeno_kv_shift_rope_prefix_f32(
        rows_in, n_rows, head_dim, rot_dim, rope_dim_full, freq_base, delta_pos, rows_out
    );
}

XEXP int kvg_shift_rope_prefix_rot(
    const float *rows_in, uint32_t n_rows, uint32_t head_dim, uint32_t rot_dim,
    uint32_t rope_dim_full, double freq_base, int64_t delta_pos,
    uint32_t rot_block, uint64_t rot_seed, float *rows_out
) {
    return xeno_kv_shift_rope_prefix_rot_f32(
        rows_in, n_rows, head_dim, rot_dim, rope_dim_full, freq_base, delta_pos,
        rot_block, rot_seed, rows_out
    );
}

XEXP int kvg_block_rot_fwd(float *buf, uint32_t n_rows, uint32_t head_dim, uint32_t block_size, uint64_t seed) {
    return xeno_kv_block_rot_fwd_f32(buf, n_rows, head_dim, block_size, seed);
}

XEXP int kvg_block_rot_inv(float *buf, uint32_t n_rows, uint32_t head_dim, uint32_t block_size, uint64_t seed) {
    return xeno_kv_block_rot_inv_f32(buf, n_rows, head_dim, block_size, seed);
}

XEXP int kvg_roundtrip(
    const float *in, const float *mu, float *out,
    uint32_t n_rows, uint32_t head_dim, int codec_id,
    uint32_t rot_block, uint64_t rot_seed, int restore_mu
) {
    return xeno_kv_gauge_quant_dequant_f32(
        in, mu, out, n_rows, head_dim, codec_id, rot_block, rot_seed, restore_mu
    );
}

XEXP void kvg_fp4_g16_pack_buf(const float *in, uint32_t n_blocks, uint8_t *out_bytes) {
    for (uint32_t i = 0u; i < n_blocks; ++i) {
        XenoKvFp4G16Block blk;
        xeno_kv_fp4_g16_pack_block_f32(in + (size_t)i * 16u, &blk);
        out_bytes[(size_t)i * 9u] = blk.scale_e4m3;
        memcpy(out_bytes + (size_t)i * 9u + 1u, blk.nibbles, 8u);
    }
}

XEXP void kvg_fp4_g16_unpack_buf(const uint8_t *in_bytes, uint32_t n_blocks, float *out) {
    for (uint32_t i = 0u; i < n_blocks; ++i) {
        XenoKvFp4G16Block blk;
        blk.scale_e4m3 = in_bytes[(size_t)i * 9u];
        memcpy(blk.nibbles, in_bytes + (size_t)i * 9u + 1u, 8u);
        xeno_kv_fp4_g16_unpack_block_f32(&blk, out + (size_t)i * 16u);
    }
}

XEXP void kvg_q3_pack_buf(const float *in, uint32_t n_blocks, uint8_t *out_bytes) {
    for (uint32_t i = 0u; i < n_blocks; ++i) {
        XenoKvQ3Block blk;
        xeno_kv_q3_pack_block_f32(in + (size_t)i * 64u, &blk);
        out_bytes[(size_t)i * 26u + 0u] = (uint8_t)(blk.d_f16 & 0xFFu);
        out_bytes[(size_t)i * 26u + 1u] = (uint8_t)((blk.d_f16 >> 8) & 0xFFu);
        memcpy(out_bytes + (size_t)i * 26u + 2u, blk.ql, 16u);
        memcpy(out_bytes + (size_t)i * 26u + 18u, blk.qh, 8u);
    }
}

XEXP void kvg_q3_unpack_buf(const uint8_t *in_bytes, uint32_t n_blocks, float *out) {
    for (uint32_t i = 0u; i < n_blocks; ++i) {
        XenoKvQ3Block blk;
        blk.d_f16 = (uint16_t)in_bytes[(size_t)i * 26u + 0u]
                  | (uint16_t)((uint16_t)in_bytes[(size_t)i * 26u + 1u] << 8);
        memcpy(blk.ql, in_bytes + (size_t)i * 26u + 2u, 16u);
        memcpy(blk.qh, in_bytes + (size_t)i * 26u + 18u, 8u);
        xeno_kv_q3_unpack_block_f32(&blk, out + (size_t)i * 64u);
    }
}

XEXP double kvg_codec_bpe(int codec_id) {
    return xeno_kv_codec_bpe(codec_id);
}

XEXP uint32_t kvg_fp4_g16_sizeof(void) {
    return (uint32_t)sizeof(XenoKvFp4G16Block);
}

XEXP uint32_t kvg_q3_block_sizeof(void) {
    return (uint32_t)sizeof(XenoKvQ3Block);
}
"""


def _compile_kvg_lib(tmp_dir: Path) -> ctypes.CDLL:
    ext = ".dll" if os.name == "nt" else ".so"
    flags = [
        "gcc", "-O3", "-march=native", "-ffp-contract=off",
        "-shared", "-Wall", "-Wextra", "-Werror", "-std=c99", "-DNDEBUG",
        f"-I{REPO / 'core'}",
    ]
    if os.name != "nt":
        flags.insert(1, "-fPIC")
    src = tmp_dir / "kvg_mia_wrap.c"
    lib_path = tmp_dir / f"libkvg_mia_wrap{ext}"
    src.write_text(KVG_C_WRAPPER, encoding="utf-8", newline="\n")
    subprocess.check_call(flags + [str(src), "-o", str(lib_path), "-lm"])
    lib = ctypes.CDLL(str(lib_path))

    f32_p = ctypes.POINTER(ctypes.c_float)
    u8_p = ctypes.POINTER(ctypes.c_uint8)
    lib.kvg_shift_rope_prefix.argtypes = [
        f32_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_double, ctypes.c_int64, f32_p,
    ]
    lib.kvg_shift_rope_prefix.restype = ctypes.c_int
    lib.kvg_shift_rope_prefix_rot.argtypes = [
        f32_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_double, ctypes.c_int64,
        ctypes.c_uint32, ctypes.c_uint64, f32_p,
    ]
    lib.kvg_shift_rope_prefix_rot.restype = ctypes.c_int
    lib.kvg_block_rot_fwd.argtypes = [f32_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64]
    lib.kvg_block_rot_fwd.restype = ctypes.c_int
    lib.kvg_block_rot_inv.argtypes = [f32_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64]
    lib.kvg_block_rot_inv.restype = ctypes.c_int
    lib.kvg_roundtrip.argtypes = [
        f32_p, f32_p, f32_p, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_int, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_int,
    ]
    lib.kvg_roundtrip.restype = ctypes.c_int
    lib.kvg_fp4_g16_pack_buf.argtypes = [f32_p, ctypes.c_uint32, u8_p]
    lib.kvg_fp4_g16_pack_buf.restype = None
    lib.kvg_fp4_g16_unpack_buf.argtypes = [u8_p, ctypes.c_uint32, f32_p]
    lib.kvg_fp4_g16_unpack_buf.restype = None
    lib.kvg_q3_pack_buf.argtypes = [f32_p, ctypes.c_uint32, u8_p]
    lib.kvg_q3_pack_buf.restype = None
    lib.kvg_q3_unpack_buf.argtypes = [u8_p, ctypes.c_uint32, f32_p]
    lib.kvg_q3_unpack_buf.restype = None
    lib.kvg_codec_bpe.argtypes = [ctypes.c_int]
    lib.kvg_codec_bpe.restype = ctypes.c_double
    lib.kvg_fp4_g16_sizeof.argtypes = []
    lib.kvg_fp4_g16_sizeof.restype = ctypes.c_uint32
    lib.kvg_q3_block_sizeof.argtypes = []
    lib.kvg_q3_block_sizeof.restype = ctypes.c_uint32
    return lib


def _unload_cdll(lib: ctypes.CDLL) -> None:
    if os.name == "nt":
        try:
            import _ctypes  # type: ignore

            _ctypes.FreeLibrary(lib._handle)
        except Exception:
            pass


def _c_f32(arr: np.ndarray) -> tuple[np.ndarray, Any]:
    a = np.ascontiguousarray(arr, dtype=np.float32)
    return a, a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def kvg_shift_rows(kvg: ctypes.CDLL, rows: np.ndarray, rope_base: float, delta_pos: int) -> np.ndarray:
    a, ap = _c_f32(rows)
    out = np.empty_like(a)
    n, hd = a.shape
    rc = kvg.kvg_shift_rope_prefix(
        ap, n, hd, hd, 0, float(rope_base), int(delta_pos),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    if rc != 0:
        raise RuntimeError(f"kvg_shift_rope_prefix rc={rc}")
    return out


def kvg_shift_rows_rot(
    kvg: ctypes.CDLL, rows: np.ndarray, rope_base: float, delta_pos: int, rot_block: int, rot_seed: int
) -> np.ndarray:
    a, ap = _c_f32(rows)
    out = np.empty_like(a)
    n, hd = a.shape
    rc = kvg.kvg_shift_rope_prefix_rot(
        ap, n, hd, hd, 0, float(rope_base), int(delta_pos),
        int(rot_block), int(rot_seed),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    if rc != 0:
        raise RuntimeError(f"kvg_shift_rope_prefix_rot rc={rc}")
    return out


def kvg_rot_fwd(kvg: ctypes.CDLL, rows: np.ndarray, rot_block: int, rot_seed: int) -> np.ndarray:
    a = np.ascontiguousarray(rows, dtype=np.float32).copy()
    rc = kvg.kvg_block_rot_fwd(
        a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        a.shape[0], a.shape[1], int(rot_block), int(rot_seed),
    )
    if rc != 0:
        raise RuntimeError(f"kvg_block_rot_fwd rc={rc}")
    return a


def kvg_rot_inv(kvg: ctypes.CDLL, rows: np.ndarray, rot_block: int, rot_seed: int) -> np.ndarray:
    a = np.ascontiguousarray(rows, dtype=np.float32).copy()
    rc = kvg.kvg_block_rot_inv(
        a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        a.shape[0], a.shape[1], int(rot_block), int(rot_seed),
    )
    if rc != 0:
        raise RuntimeError(f"kvg_block_rot_inv rc={rc}")
    return a


def kvg_rt(
    kvg: ctypes.CDLL,
    arr: np.ndarray,
    mu: np.ndarray | None,
    codec_id: int,
    rot_block: int,
    rot_seed: int,
    restore_mu: int,
) -> np.ndarray:
    a, ap = _c_f32(arr)
    out = np.empty_like(a)
    mu_ptr = None
    if mu is not None:
        _, mu_ptr = _c_f32(mu)
    rc = kvg.kvg_roundtrip(
        ap, mu_ptr, out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        a.shape[0], a.shape[1], int(codec_id), int(rot_block), int(rot_seed), int(restore_mu),
    )
    if rc != 0:
        raise RuntimeError(f"kvg_roundtrip rc={rc}")
    return out


# ---------------------------------------------------------------------------
# Model & Cache Helpers (matching bench_cartridge_and_dyadic_real.py)
# ---------------------------------------------------------------------------
def get_rope_theta(cfg: Any) -> float:
    rp = getattr(cfg, "rope_parameters", None)
    if isinstance(rp, dict) and rp.get("rope_theta") is not None:
        return float(rp["rope_theta"])
    return float(getattr(cfg, "rope_theta", 10000.0))


def get_attn_indices(model: Any) -> list[int]:
    return [
        i for i, ly in enumerate(model.model.layers)
        if getattr(ly, "self_attn", None) is not None
        and all(hasattr(ly.self_attn, a) for a in ("q_proj", "k_proj", "v_proj"))
    ]


def get_conv_indices(model: Any) -> list[int]:
    return [
        i for i, ly in enumerate(model.model.layers)
        if getattr(ly, "conv", None) is not None
    ]


def _clone_linear_layer(src_ly: Any, dst_ly: Any) -> None:
    dst_ly.conv_states = {k: (v.clone() if v is not None else None) for k, v in src_ly.conv_states.items()}
    if hasattr(src_ly, "recurrent_states"):
        dst_ly.recurrent_states = {
            k: (v.clone() if v is not None else None) for k, v in src_ly.recurrent_states.items()
        }
    for attr in (
        "is_conv_states_initialized",
        "is_recurrent_states_initialized",
        "has_previous_state",
        "conv_kernel_size",
    ):
        if hasattr(src_ly, attr):
            setattr(dst_ly, attr, dict(getattr(src_ly, attr)))
    for attr in ("device", "dtype", "record_past"):
        if hasattr(src_ly, attr):
            setattr(dst_ly, attr, getattr(src_ly, attr))


def clone_cache(model: Any, pkv: DynamicCache) -> DynamicCache:
    out = DynamicCache(config=model.config)
    for i, ly in enumerate(pkv.layers):
        if hasattr(ly, "conv_states"):
            _clone_linear_layer(ly, out.layers[i])
        elif hasattr(ly, "keys") and ly.keys is not None:
            out.update(ly.keys.clone(), ly.values.clone(), i)
    return out


def build_composed_cache(
    model: Any,
    attn_idxs: list[int],
    conv_idxs: list[int],
    k_map: dict[int, torch.Tensor],
    v_map: dict[int, torch.Tensor],
    conv_src: DynamicCache | None,
) -> DynamicCache:
    out = DynamicCache(config=model.config)
    for i in attn_idxs:
        out.update(k_map[i].clone(), v_map[i].clone(), i)
    if conv_src is not None:
        for i in conv_idxs:
            _clone_linear_layer(conv_src.layers[i], out.layers[i])
    return out


def _row_cos_mean(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).reshape(-1, a.shape[-1])
    bf = b.astype(np.float64).reshape(-1, b.shape[-1])
    na = np.linalg.norm(af, axis=-1)
    nb = np.linalg.norm(bf, axis=-1)
    denom = np.maximum(na * nb, 1e-24)
    return float(np.mean(np.sum(af * bf, axis=-1) / denom))


def _row_rel_l2_mean(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).reshape(-1, a.shape[-1])
    bf = b.astype(np.float64).reshape(-1, b.shape[-1])
    num = np.linalg.norm(af - bf, axis=-1)
    den = np.maximum(np.linalg.norm(bf, axis=-1), 1e-12)
    return float(np.mean(num / den))


def run_query_with_cache(
    model: Any,
    attn_idxs: list[int],
    pkv: DynamicCache,
    q_ids: torch.Tensor,
    capture_attn_out: bool = False,
) -> tuple[torch.Tensor, dict[int, np.ndarray]]:
    captured: dict[int, np.ndarray] = {}
    hooks = []
    if capture_attn_out:
        for li in attn_idxs:
            mod = model.model.layers[li].self_attn

            def make_hook(layer_i: int):
                def hook(_m: Any, _args: Any, output: Any) -> None:
                    t = output[0] if isinstance(output, tuple) else output
                    captured[layer_i] = t[0].detach().float().cpu().numpy()
                return hook

            hooks.append(mod.register_forward_hook(make_hook(li)))
    try:
        with torch.no_grad():
            out = model(input_ids=q_ids, past_key_values=pkv, use_cache=True)
        return out.logits.float(), captured
    finally:
        for hh in hooks:
            hh.remove()


def evaluate_query_set(
    ref_logits_map: dict[str, torch.Tensor],
    cand_logits_map: dict[str, torch.Tensor],
    q_specs: list[tuple[str, torch.Tensor, int, bool]],
    tok: Any,
) -> dict[str, Any]:
    per_q: dict[str, Any] = {}
    all_top1: list[float] = []
    all_nll_delta: list[float] = []
    all_mae: list[float] = []
    for name, full_q_ids, p_len, has_digits in q_specs:
        ref_l = ref_logits_map[name][0]
        cnd_l = cand_logits_map[name][0]
        tgt_ids = full_q_ids[0, p_len:]
        r_slice = ref_l[p_len - 1 : -1]
        c_slice = cnd_l[p_len - 1 : -1]

        ref_nll = float(F.cross_entropy(r_slice, tgt_ids).item())
        cnd_nll = float(F.cross_entropy(c_slice, tgt_ids).item())
        ref_ppl = math.exp(min(ref_nll, 80.0))
        cnd_ppl = math.exp(min(cnd_nll, 80.0))
        top1_all = float((ref_l.argmax(-1) == cnd_l.argmax(-1)).float().mean().item() * 100.0)
        top1_tgt = float((r_slice.argmax(-1) == c_slice.argmax(-1)).float().mean().item() * 100.0)
        mae = float((cnd_l - ref_l).abs().mean().item())
        exact_tgt_match = bool(torch.equal(c_slice.argmax(-1), tgt_ids))
        ref_exact_tgt_match = bool(torch.equal(r_slice.argmax(-1), tgt_ids))

        entry: dict[str, Any] = {
            "ref_nll": round(ref_nll, 4),
            "nll": round(cnd_nll, 4),
            "delta_nll": round(cnd_nll - ref_nll, 4),
            "ref_ppl": round(ref_ppl, 3),
            "ppl": round(cnd_ppl, 3),
            "top1_all_pct": round(top1_all, 2),
            "top1_tgt_pct": round(top1_tgt, 2),
            "logit_mae": round(mae, 5),
            "exact_target_recall": exact_tgt_match,
            "ref_exact_target_recall": ref_exact_tgt_match,
            "decoded_target": tok.decode(tgt_ids.tolist()),
            "decoded_pred": tok.decode(c_slice.argmax(-1).tolist()),
        }
        if has_digits:
            is_dig = torch.tensor(
                [any(ch.isdigit() for ch in tok.decode([int(x)])) for x in tgt_ids],
                dtype=torch.bool,
            )
            if int(is_dig.sum().item()) > 0:
                ref_dig = float((r_slice.argmax(-1)[is_dig] == tgt_ids[is_dig]).float().mean().item() * 100.0)
                cnd_dig = float((c_slice.argmax(-1)[is_dig] == tgt_ids[is_dig]).float().mean().item() * 100.0)
                entry["n_digits"] = int(is_dig.sum().item())
                entry["ref_digit_acc_pct"] = round(ref_dig, 2)
                entry["digit_acc_pct"] = round(cnd_dig, 2)
                entry["exact_digit_recall"] = bool(cnd_dig == 100.0)
        per_q[name] = entry
        all_top1.append(top1_all)
        all_nll_delta.append(cnd_nll - ref_nll)
        all_mae.append(mae)

    return {
        "macro_delta_nll": round(float(np.mean(all_nll_delta)), 4),
        "macro_top1_all_pct": round(float(np.mean(all_top1)), 2),
        "macro_logit_mae": round(float(np.mean(all_mae)), 5),
        "needle_a_exact_recall": bool(per_q["q_needle_a"]["exact_digit_recall"]),
        "needle_b_exact_recall": bool(per_q["q_needle_b"]["exact_digit_recall"]),
        "needle_both_exact_recall": bool(per_q["q_needle_both"]["exact_digit_recall"]),
        "queries": per_q,
    }


# ---------------------------------------------------------------------------
# Pillar 1: FP4_E2M1_G16 parity + KV cartridge compose + XGC1 roundtrip
# ---------------------------------------------------------------------------
def _check_c99_python_parity(
    kvg: ctypes.CDLL, real_k_pre: np.ndarray, real_v: np.ndarray, rope_theta: float
) -> dict[str, Any]:
    """Verify byte-exact C99 vs Python xeno_py.kv_gauge parity on REAL K/V tensors."""
    k2d = np.ascontiguousarray(real_k_pre.reshape(-1, real_k_pre.shape[-1]), dtype=np.float32)
    v2d = np.ascontiguousarray(real_v.reshape(-1, real_v.shape[-1]), dtype=np.float32)
    n_rows, hd = k2d.shape
    mu_k = k2d.mean(axis=0).astype(np.float32)
    k_centered = (k2d - mu_k[None, :]).astype(np.float32)

    # 1. block_rot_fwd / block_rot_inv byte-exact parity
    k_rot_c = kvg_rot_fwd(kvg, k_centered, ROT_BLOCK, ROT_SEED)
    k_rot_py = kvg_py.block_rot_fwd(k_centered, ROT_BLOCK, ROT_SEED)
    rot_fwd_byte_exact = bool(k_rot_c.tobytes() == k_rot_py.tobytes())
    rot_fwd_max_err = float(np.max(np.abs(k_rot_c - k_rot_py)))

    k_inv_c = kvg_rot_inv(kvg, k_rot_c, ROT_BLOCK, ROT_SEED)
    k_inv_py = kvg_py.block_rot_inv(k_rot_py, ROT_BLOCK, ROT_SEED)
    rot_inv_byte_exact = bool(k_inv_c.tobytes() == k_inv_py.tobytes())

    # 2. FP4_E2M1_G16 pack/unpack byte-exact parity on BOTH centered+FWHT64 K and raw V
    def check_fp4(arr: np.ndarray) -> dict[str, Any]:
        a, ap = _c_f32(arr)
        n_blk = a.size // 16
        c_buf = np.empty(n_blk * 9, dtype=np.uint8)
        kvg.kvg_fp4_g16_pack_buf(ap, n_blk, c_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))
        c_bytes = c_buf.tobytes()
        py_bytes = kvg_py.e2m1_g16_pack(a)
        pack_exact = bool(c_bytes == py_bytes)

        c_out = np.empty_like(a)
        kvg.kvg_fp4_g16_unpack_buf(
            c_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            n_blk,
            c_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        py_out = kvg_py.e2m1_g16_unpack(py_bytes, shape=a.shape)
        unpack_exact = bool(c_out.tobytes() == py_out.tobytes())
        return {
            "n_blocks": n_blk,
            "pack_byte_exact": pack_exact,
            "unpack_byte_exact": unpack_exact,
            "pack_bytes": len(c_bytes),
            "first_diff_byte": next((i for i, (x, y) in enumerate(zip(c_bytes, py_bytes)) if x != y), -1),
            "unpack_max_abs_err": float(np.max(np.abs(c_out - py_out))),
        }

    fp4_k_rot = check_fp4(k_rot_c)
    fp4_v_raw = check_fp4(v2d)

    # 3. Full gauge roundtrip (mu + FWHT64 + FP4_E2M1_G16 + inv FWHT64 + restore mu) C99 vs Python
    rt_c = kvg_rt(kvg, k2d, mu_k, CODEC_IDS["fp4"], ROT_BLOCK, ROT_SEED, 1)
    py_work = kvg_py.block_rot_fwd((k2d - mu_k[None, :]).astype(np.float32), ROT_BLOCK, ROT_SEED)
    py_dec = kvg_py.e2m1_g16_unpack(kvg_py.e2m1_g16_pack(py_work), shape=py_work.shape)
    rt_py = (kvg_py.block_rot_inv(py_dec, ROT_BLOCK, ROT_SEED) + mu_k[None, :]).astype(np.float32)
    rt_byte_exact = bool(rt_c.tobytes() == rt_py.tobytes())
    rt_max_err = float(np.max(np.abs(rt_c - rt_py)))

    # 4. Q3_GAUSS pack/unpack byte-exact parity on real K centered+FWHT64
    n_q3 = k_rot_c.size // 64
    c_q3 = np.empty(n_q3 * 26, dtype=np.uint8)
    kr, krp = _c_f32(k_rot_c)
    kvg.kvg_q3_pack_buf(krp, n_q3, c_q3.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))
    py_q3 = kvg_py.q3_gauss_pack(kr)
    q3_pack_exact = bool(c_q3.tobytes() == py_q3)
    c_q3_out = np.empty_like(kr)
    kvg.kvg_q3_unpack_buf(
        c_q3.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        n_q3,
        c_q3_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    py_q3_out = kvg_py.q3_gauss_unpack(py_q3, shape=kr.shape)
    q3_unpack_exact = bool(c_q3_out.tobytes() == py_q3_out.tobytes())

    # 5. shift_rope_prefix parity (check exact byte match or libm trig tolerance)
    sh_c = kvg_shift_rows(kvg, k2d, rope_theta, 173)
    sh_py = kvg_py.shift_rope_prefix(k2d, hd, 0, rope_theta, 173)
    sh_byte_exact = bool(sh_c.tobytes() == sh_py.tobytes())
    sh_max_err = float(np.max(np.abs(sh_c - sh_py)))

    all_codec_byte_exact = bool(
        rot_fwd_byte_exact
        and rot_inv_byte_exact
        and fp4_k_rot["pack_byte_exact"]
        and fp4_k_rot["unpack_byte_exact"]
        and fp4_v_raw["pack_byte_exact"]
        and fp4_v_raw["unpack_byte_exact"]
        and rt_byte_exact
        and q3_pack_exact
        and q3_unpack_exact
    )

    return {
        "fp4_g16_sizeof_bytes": int(kvg.kvg_fp4_g16_sizeof()),
        "q3_block_sizeof_bytes": int(kvg.kvg_q3_block_sizeof()),
        "fp4_g16_bpe_c99": float(kvg.kvg_codec_bpe(CODEC_IDS["fp4"])),
        "fp4_g16_bpe_py": float(kvg_py.codec_bpe(CODEC_IDS["fp4"])),
        "rows_checked": n_rows,
        "head_dim": hd,
        "rot_fwd_byte_exact": rot_fwd_byte_exact,
        "rot_fwd_max_abs_err": rot_fwd_max_err,
        "rot_inv_byte_exact": rot_inv_byte_exact,
        "fp4_k_centered_rot": fp4_k_rot,
        "fp4_v_raw": fp4_v_raw,
        "fp4_full_roundtrip_byte_exact": rt_byte_exact,
        "fp4_full_roundtrip_max_abs_err": rt_max_err,
        "q3_pack_byte_exact": q3_pack_exact,
        "q3_unpack_byte_exact": q3_unpack_exact,
        "shift_rope_prefix_byte_exact": sh_byte_exact,
        "shift_rope_prefix_max_abs_err": sh_max_err,
        "all_codec_and_rot_byte_exact": all_codec_byte_exact,
    }


def _xgc1_roundtrip_check(
    model_id: str,
    attn_idxs: list[int],
    n_kv: int,
    hd: int,
    rope_base: float,
    k_a_pre: dict[int, np.ndarray],
    v_a_raw: dict[int, np.ndarray],
    k_b_pre: dict[int, np.ndarray],
    v_b_raw: dict[int, np.ndarray],
    has_bos: bool,
    skip_b: int,
    swa_window: int,
    swa_policy: str,
) -> dict[str, Any]:
    """Pack/unpack/compose real A and B cartridges via XGC1 for FP4_E2M1_G16, Q4_SPEAR, Q3_GAUSS."""
    len_a = int(v_a_raw[attn_idxs[0]].shape[1])
    len_b = int(v_b_raw[attn_idxs[0]].shape[1])
    raw_fp32_bytes_a = len(attn_idxs) * 2 * n_kv * len_a * hd * 4
    raw_fp32_bytes_b = len(attn_idxs) * 2 * n_kv * len_b * hd * 4
    out: dict[str, Any] = {
        "raw_fp32_bytes_a": raw_fp32_bytes_a,
        "raw_fp32_bytes_b": raw_fp32_bytes_b,
        "raw_fp16_bytes_a": raw_fp32_bytes_a // 2,
        "raw_fp16_bytes_b": raw_fp32_bytes_b // 2,
        "codecs": {},
    }
    layers_a = [kvg_py.CartridgeLayer(layer_id=li, k_pre=k_a_pre[li], v=v_a_raw[li]) for li in attn_idxs]
    layers_b = [kvg_py.CartridgeLayer(layer_id=li, k_pre=k_b_pre[li], v=v_b_raw[li]) for li in attn_idxs]

    for cname, enum_id in (
        ("fp4_e2m1_g16", kvg_py.KvCodecId.FP4_E2M1_G16),
        ("q4_spear", kvg_py.KvCodecId.Q4_SPEAR),
        ("q3_gauss", kvg_py.KvCodecId.Q3_GAUSS),
    ):
        meta_a = kvg_py.CartridgeMeta(
            model_id=model_id, n_layers=len(attn_idxs), n_kv=n_kv, head_dim=hd,
            rot_dim=hd, rope_dim_full=hd, rope_base=rope_base,
            rot_block=ROT_BLOCK, rot_seed=ROT_SEED, codec=enum_id,
            has_bos=has_bos, n_tokens=len_a, layer_ids=tuple(attn_idxs),
            center_mu=True, swa_window=swa_window,
        )
        meta_b = kvg_py.CartridgeMeta(
            model_id=model_id, n_layers=len(attn_idxs), n_kv=n_kv, head_dim=hd,
            rot_dim=hd, rope_dim_full=hd, rope_base=rope_base,
            rot_block=ROT_BLOCK, rot_seed=ROT_SEED, codec=enum_id,
            has_bos=False, n_tokens=len_b, layer_ids=tuple(attn_idxs),
            center_mu=True, swa_window=swa_window,
        )
        blob_a = kvg_py.pack_cartridge(meta_a, layers_a)
        blob_b = kvg_py.pack_cartridge(meta_b, layers_b)
        sha_a = hashlib.sha256(blob_a).hexdigest()
        sha_b = hashlib.sha256(blob_b).hexdigest()

        # Verify unpack succeeds and is deterministic on re-pack
        um_a, ul_a = kvg_py.unpack_cartridge(blob_a)
        repack_a = kvg_py.pack_cartridge(um_a, [
            kvg_py.CartridgeLayer(
                layer_id=l.layer_id, k_pre=k_a_pre[l.layer_id], v=v_a_raw[l.layer_id],
                mu_k_pre=l.mu_k_pre, mu_v=l.mu_v,
            )
            for l in ul_a
        ])
        repack_exact = bool(repack_a == blob_a)

        # Tamper rejection check
        tampered = bytearray(blob_a)
        tampered[-1] ^= 0x01
        tamper_rejected = False
        try:
            kvg_py.unpack_cartridge(bytes(tampered))
        except ValueError:
            tamper_rejected = True

        # Compose roundtrip check (bytes -> post-RoPE contiguous KV)
        # Note k_b_pre was already sliced at skip_b, so compose skip_b_prefix=0
        composed = kvg_py.compose_cartridges(
            blob_a, blob_b,
            skip_b_prefix=0,
            swa_policy=swa_policy,
            swa_b={"placeholder": True} if swa_policy == "keep_b_tail" else None,
        )
        k_rt_cos = float(np.mean([
            _row_cos_mean(k_a_pre[l.layer_id], l.k_pre) for l in ul_a
        ]))
        v_rt_cos = float(np.mean([
            _row_cos_mean(v_a_raw[l.layer_id], l.v) for l in ul_a
        ]))
        out["codecs"][cname] = {
            "bpe_nominal": float(kvg_py.codec_bpe(enum_id)),
            "bytes_a": len(blob_a),
            "bytes_b": len(blob_b),
            "total_bytes": len(blob_a) + len(blob_b),
            "compression_vs_fp16_a": round(raw_fp32_bytes_a / 2.0 / len(blob_a), 3),
            "compression_vs_fp32_a": round(raw_fp32_bytes_a / len(blob_a), 3),
            "effective_bpe_with_hdr_mu_a": round(8.0 * len(blob_a) / (len(attn_idxs) * 2 * n_kv * len_a * hd), 3),
            "sha256_a": sha_a,
            "sha256_b": sha_b,
            "repack_byte_exact": repack_exact,
            "tamper_1bit_rejected": tamper_rejected,
            "composed_n_tokens": int(composed.meta.n_tokens),
            "expected_composed_n_tokens": len_a + len_b,
            "skip_b_pre_sliced": skip_b,
            "unpack_k_pre_cos_a": round(k_rt_cos, 6),
            "unpack_v_cos_a": round(v_rt_cos, 6),
        }
    return out


def eval_pillar1_model(kvg: ctypes.CDLL, model: Any, tok: Any, model_id: str) -> dict[str, Any]:
    cfg = model.config
    rope_theta = get_rope_theta(cfg)
    attn_idxs = get_attn_indices(model)
    conv_idxs = get_conv_indices(model)
    n_kv = int(cfg.num_key_value_heads)
    n_q = int(cfg.num_attention_heads)
    hd = int(model.model.layers[attn_idxs[0]].self_attn.head_dim)
    qk_norm = any(
        getattr(model.model.layers[attn_idxs[0]].self_attn, a, None) is not None
        for a in ("q_layernorm", "q_norm")
    )
    k_bias = getattr(model.model.layers[attn_idxs[0]].self_attn.k_proj, "bias", None) is not None

    ids_a = tok(DOC_A, return_tensors="pt", add_special_tokens=True)["input_ids"]
    ids_b_raw = tok(DOC_B, return_tensors="pt", add_special_tokens=True)["input_ids"]
    auto_bos = (tok.bos_token_id is not None and int(ids_a[0, 0].item()) == int(tok.bos_token_id))
    skip_b = 1 if (auto_bos and int(ids_b_raw[0, 0].item()) == int(tok.bos_token_id)) else 0
    ids_b_body = ids_b_raw[:, skip_b:]
    ids_ab = torch.cat([ids_a, ids_b_body], dim=1)
    len_a = int(ids_a.shape[1])
    len_b_raw = int(ids_b_raw.shape[1])
    len_b = int(ids_b_body.shape[1])
    delta_pos = len_a - skip_b

    q_raw = [
        ("q_cont", Q_CONTINUATION_PREFIX, Q_CONTINUATION_TARGET, False),
        ("q_needle_a", Q_NEEDLE_A_PREFIX, Q_NEEDLE_A_TARGET, True),
        ("q_needle_b", Q_NEEDLE_B_PREFIX, Q_NEEDLE_B_TARGET, True),
        ("q_needle_both", Q_NEEDLE_BOTH_PREFIX, Q_NEEDLE_BOTH_TARGET, True),
    ]
    q_specs: list[tuple[str, torch.Tensor, int, bool]] = []
    for qname, pref, tgt, has_dig in q_raw:
        p_ids = tok(pref, return_tensors="pt", add_special_tokens=False)["input_ids"]
        t_ids = tok(tgt, return_tensors="pt", add_special_tokens=False)["input_ids"]
        q_specs.append((qname, torch.cat([p_ids, t_ids], dim=1), int(p_ids.shape[1]), has_dig))

    with torch.no_grad():
        pkv_oracle = model(ids_ab, use_cache=True).past_key_values
        pkv_a = model(ids_a, use_cache=True).past_key_values
        pkv_b = model(ids_b_raw, use_cache=True).past_key_values

    ref_logits_map: dict[str, torch.Tensor] = {}
    ref_attn_out: dict[int, np.ndarray] = {}
    for qname, q_ids, _, _ in q_specs:
        lg, cap = run_query_with_cache(
            model, attn_idxs, clone_cache(model, pkv_oracle), q_ids,
            capture_attn_out=(qname == "q_cont"),
        )
        ref_logits_map[qname] = lg
        if qname == "q_cont":
            ref_attn_out = cap

    k_a_raw = {li: pkv_a.layers[li].keys[0].detach().float().cpu().numpy() for li in attn_idxs}
    v_a_raw = {li: pkv_a.layers[li].values[0].detach().float().cpu().numpy() for li in attn_idxs}
    k_b_raw = {li: pkv_b.layers[li].keys[0, :, skip_b:, :].detach().float().cpu().numpy() for li in attn_idxs}
    v_b_raw = {li: pkv_b.layers[li].values[0, :, skip_b:, :].detach().float().cpu().numpy() for li in attn_idxs}
    k_b_ora_np = {li: pkv_oracle.layers[li].keys[0, :, len_a:, :].detach().float().cpu().numpy() for li in attn_idxs}
    v_b_ora_np = {li: pkv_oracle.layers[li].values[0, :, len_a:, :].detach().float().cpu().numpy() for li in attn_idxs}

    # Unwind A and B once to pre-RoPE (used for both parity checks, pre_mu_shifted_*, and XGC1)
    k_a_pre: dict[int, np.ndarray] = {}
    k_b_pre: dict[int, np.ndarray] = {}
    for li in attn_idxs:
        k_a_pre[li] = np.stack([
            np.vstack([kvg_shift_rows(kvg, k_a_raw[li][kv, j : j + 1], rope_theta, -j) for j in range(len_a)])
            for kv in range(n_kv)
        ], axis=0)
        k_b_pre[li] = np.stack([
            np.vstack([kvg_shift_rows(kvg, k_b_raw[li][kv, j : j + 1], rope_theta, -(skip_b + j)) for j in range(len_b)])
            for kv in range(n_kv)
        ], axis=0)

    mid_li = attn_idxs[len(attn_idxs) // 2]
    parity = _check_c99_python_parity(kvg, k_a_pre[mid_li], v_a_raw[mid_li], rope_theta)

    # XGC1 roundtrip on real A and B pre-RoPE cartridges
    xgc1 = _xgc1_roundtrip_check(
        model_id, attn_idxs, n_kv, hd, rope_theta,
        k_a_pre, v_a_raw, k_b_pre, v_b_raw,
        has_bos=auto_bos, skip_b=skip_b, swa_window=0,
        swa_policy="clear" if not conv_idxs else "keep_b_tail",
    )

    conv_b = pkv_b if conv_idxs else None

    def score_composed(
        cond_name: str,
        k_map: dict[int, torch.Tensor],
        v_map: dict[int, torch.Tensor],
        kb_np: dict[int, np.ndarray],
        vb_np: dict[int, np.ndarray],
        conv_src: DynamicCache | None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        cnd_logits: dict[str, torch.Tensor] = {}
        cnd_attn_out: dict[int, np.ndarray] = {}
        for qname, q_ids, _, _ in q_specs:
            pkv_c = build_composed_cache(model, attn_idxs, conv_idxs, k_map, v_map, conv_src)
            lg, cap = run_query_with_cache(
                model, attn_idxs, pkv_c, q_ids, capture_attn_out=(qname == "q_cont")
            )
            cnd_logits[qname] = lg
            if qname == "q_cont":
                cnd_attn_out = cap
        ev = evaluate_query_set(ref_logits_map, cnd_logits, q_specs, tok)
        kb_cos = float(np.mean([_row_cos_mean(kb_np[li], k_b_ora_np[li]) for li in attn_idxs]))
        vb_cos = float(np.mean([_row_cos_mean(vb_np[li], v_b_ora_np[li]) for li in attn_idxs]))
        ao_cos = float(np.mean([_row_cos_mean(cnd_attn_out[li], ref_attn_out[li]) for li in attn_idxs]))
        row: dict[str, Any] = {
            "condition": cond_name,
            "k_b_cos_vs_oracle": round(kb_cos, 5),
            "v_b_cos_vs_oracle": round(vb_cos, 5),
            "attn_out_cos_vs_oracle": round(ao_cos, 5),
            **ev,
        }
        if extra:
            row.update(extra)
        return row

    results: list[dict[str, Any]] = []

    # 1. fresh_prefill_oracle
    results.append(score_composed(
        "fresh_prefill_oracle",
        {li: pkv_oracle.layers[li].keys for li in attn_idxs},
        {li: pkv_oracle.layers[li].values for li in attn_idxs},
        k_b_ora_np, v_b_ora_np,
        pkv_oracle if conv_idxs else None,
        {"bpe": 32.0, "mu_centered": False},
    ))

    # 2. gauge_shift_rot_fp4 (uncentered negative control — expected collapse on non-QK-Norm Qwen2.5)
    cid_fp4 = CODEC_IDS["fp4"]
    k_map, v_map, kb_np, vb_np = {}, {}, {}, {}
    for li in attn_idxs:
        ka_l, kb_l, va_l, vb_l = [], [], [], []
        for kv in range(n_kv):
            kar = kvg_rot_fwd(kvg, k_a_raw[li][kv], ROT_BLOCK, ROT_SEED)
            kar_q = kvg_rt(kvg, kar, None, cid_fp4, 0, ROT_SEED, 0)
            ka_l.append(kvg_rot_inv(kvg, kar_q, ROT_BLOCK, ROT_SEED))

            kbr = kvg_rot_fwd(kvg, k_b_raw[li][kv], ROT_BLOCK, ROT_SEED)
            kbr_q = kvg_rt(kvg, kbr, None, cid_fp4, 0, ROT_SEED, 0)
            kbr_sh = kvg_shift_rows_rot(kvg, kbr_q, rope_theta, delta_pos, ROT_BLOCK, ROT_SEED)
            kb_l.append(kvg_rot_inv(kvg, kbr_sh, ROT_BLOCK, ROT_SEED))

            va_l.append(kvg_rt(kvg, v_a_raw[li][kv], None, cid_fp4, ROT_BLOCK, ROT_SEED, 0))
            vb_l.append(kvg_rt(kvg, v_b_raw[li][kv], None, cid_fp4, ROT_BLOCK, ROT_SEED, 0))
        ka_arr = np.stack(ka_l, axis=0)
        kb_arr = np.stack(kb_l, axis=0)
        va_arr = np.stack(va_l, axis=0)
        vb_arr = np.stack(vb_l, axis=0)
        kb_np[li] = kb_arr
        vb_np[li] = vb_arr
        k_map[li] = torch.from_numpy(np.concatenate([ka_arr, kb_arr], axis=1)).unsqueeze(0)
        v_map[li] = torch.from_numpy(np.concatenate([va_arr, vb_arr], axis=1)).unsqueeze(0)
    results.append(score_composed(
        "gauge_shift_rot_fp4", k_map, v_map, kb_np, vb_np, conv_b,
        {
            "bpe": float(kvg.kvg_codec_bpe(cid_fp4)),
            "mu_centered": False,
            "rot_block": ROT_BLOCK,
            "rot_seed": hex(ROT_SEED),
        },
    ))

    # 3-5. pre_mu_shifted_{fp4,q4,q3}
    for cname in ("fp4", "q4", "q3"):
        cid = CODEC_IDS[cname]
        bpe = float(kvg.kvg_codec_bpe(cid))
        k_map, v_map, kb_np, vb_np = {}, {}, {}, {}
        for li in attn_idxs:
            ka_l, kb_l, va_l, vb_l = [], [], [], []
            for kv in range(n_kv):
                mu_ka = k_a_pre[li][kv].mean(axis=0).astype(np.float32)
                ka_pre_q = kvg_rt(kvg, k_a_pre[li][kv], mu_ka, cid, ROT_BLOCK, ROT_SEED, 1)
                ka_re = np.vstack([
                    kvg_shift_rows(kvg, ka_pre_q[j : j + 1], rope_theta, j) for j in range(len_a)
                ])
                ka_l.append(ka_re)

                mu_kb = k_b_pre[li][kv].mean(axis=0).astype(np.float32)
                kb_pre_q = kvg_rt(kvg, k_b_pre[li][kv], mu_kb, cid, ROT_BLOCK, ROT_SEED, 1)
                kb_re = np.vstack([
                    kvg_shift_rows(kvg, kb_pre_q[j : j + 1], rope_theta, len_a + j) for j in range(len_b)
                ])
                kb_l.append(kb_re)

                mu_va = v_a_raw[li][kv].mean(axis=0).astype(np.float32)
                mu_vb = v_b_raw[li][kv].mean(axis=0).astype(np.float32)
                va_l.append(kvg_rt(kvg, v_a_raw[li][kv], mu_va, cid, ROT_BLOCK, ROT_SEED, 1))
                vb_l.append(kvg_rt(kvg, v_b_raw[li][kv], mu_vb, cid, ROT_BLOCK, ROT_SEED, 1))
            ka_arr = np.stack(ka_l, axis=0)
            kb_arr = np.stack(kb_l, axis=0)
            va_arr = np.stack(va_l, axis=0)
            vb_arr = np.stack(vb_l, axis=0)
            kb_np[li] = kb_arr
            vb_np[li] = vb_arr
            k_map[li] = torch.from_numpy(np.concatenate([ka_arr, kb_arr], axis=1)).unsqueeze(0)
            v_map[li] = torch.from_numpy(np.concatenate([va_arr, vb_arr], axis=1)).unsqueeze(0)
        results.append(score_composed(
            f"pre_mu_shifted_{cname}", k_map, v_map, kb_np, vb_np, conv_b,
            {
                "bpe": bpe,
                "mu_centered": True,
                "mu_source": "cartridge_local_pre_rope_zero_leakage",
                "rot_block": ROT_BLOCK,
                "rot_seed": hex(ROT_SEED),
            },
        ))

    return {
        "model_id": model_id,
        "arch": {
            "n_attn_layers": len(attn_idxs),
            "n_conv_layers": len(conv_idxs),
            "n_q": n_q,
            "n_kv": n_kv,
            "head_dim": hd,
            "rope_theta": rope_theta,
            "qk_norm": qk_norm,
            "k_proj_bias": k_bias,
            "skip_b_prefix": skip_b,
        },
        "tokens": {
            "doc_a": len_a,
            "doc_b_raw": len_b_raw,
            "doc_b_composed": len_b,
            "delta_pos": delta_pos,
        },
        "c99_python_parity": parity,
        "xgc1_roundtrip": xgc1,
        "results": results,
    }


# ---------------------------------------------------------------------------
# Pillar 2: fitq2.py Hessian quantization & FULL HotColdVocabPlan
# ---------------------------------------------------------------------------
def _sym_int4_g16_quant(w: np.ndarray) -> np.ndarray:
    """Symmetric signed INT4 group-16 (absmax/7 rounded to [-7, 7])."""
    arr = np.ascontiguousarray(w, dtype=np.float32)
    n, k = arr.shape
    if (k % 16) != 0:
        raise ValueError(f"k={k} must be a multiple of 16")
    blk = arr.reshape(n, k // 16, 16)
    amax = np.max(np.abs(blk), axis=-1, keepdims=True)
    sc = np.where(amax > 1e-12, amax / np.float32(7.0), np.float32(1.0))
    q = np.clip(np.rint(blk / sc), -7.0, 7.0)
    return (q * np.where(amax > 1e-12, sc, np.float32(0.0))).reshape(n, k).astype(np.float32)


def _e2m1_g16_quant(w: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(w, dtype=np.float32)
    return kvg_py.e2m1_g16_unpack(kvg_py.e2m1_g16_pack(arr), shape=arr.shape)


def _q4_spear_quant(w: np.ndarray) -> np.ndarray:
    return kvg_py.q4_spear_quant_dequant(np.ascontiguousarray(w, dtype=np.float32))


def _collect_lm_head_hidden(
    model: Any, tok: Any, texts: list[str]
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Collect real penultimate hidden states X (exact input to lm_head) + token probs."""
    xs: list[np.ndarray] = []
    token_ids_all: list[np.ndarray] = []
    sum_probs = np.zeros(int(model.config.vocab_size), dtype=np.float64)

    captured: list[torch.Tensor] = []

    def hook(_m: Any, args: Any) -> None:
        captured.append(args[0].detach().float().cpu())

    hh = model.lm_head.register_forward_pre_hook(hook)
    try:
        for txt in texts:
            captured.clear()
            ids = tok(txt, return_tensors="pt", add_special_tokens=True)["input_ids"]
            with torch.no_grad():
                logits = model(input_ids=ids, use_cache=False).logits[0].float()
            h = captured[0][0].numpy()  # [T, K]
            probs = F.softmax(logits, dim=-1).numpy().astype(np.float64)
            sum_probs += probs.sum(axis=0)
            xs.append(h)
            token_ids_all.append(ids[0].numpy())
    finally:
        hh.remove()

    x_mat = np.concatenate(xs, axis=0).astype(np.float32)
    freq_scores = (sum_probs / max(float(x_mat.shape[0]), 1.0)).astype(np.float64)
    return x_mat, freq_scores, token_ids_all


def _find_down_proj(model: Any) -> tuple[str, Any]:
    mid = len(model.model.layers) // 2
    ly = model.model.layers[mid]
    if hasattr(ly, "mlp") and hasattr(ly.mlp, "down_proj"):
        return f"model.layers[{mid}].mlp.down_proj", ly.mlp.down_proj
    if hasattr(ly, "feed_forward") and hasattr(ly.feed_forward, "w2"):
        return f"model.layers[{mid}].feed_forward.w2", ly.feed_forward.w2
    raise RuntimeError(f"Could not locate down_proj/w2 on layer {mid}")


def _collect_linear_inputs(model: Any, mod: Any, tok: Any, texts: list[str]) -> np.ndarray:
    xs: list[np.ndarray] = []

    def hook(_m: Any, args: Any) -> None:
        xs.append(args[0][0].detach().float().cpu().numpy())

    hh = mod.register_forward_pre_hook(hook)
    try:
        for txt in texts:
            ids = tok(txt, return_tensors="pt", add_special_tokens=True)["input_ids"]
            with torch.no_grad():
                _ = model(input_ids=ids, use_cache=False)
    finally:
        hh.remove()
    return np.concatenate(xs, axis=0).astype(np.float32)


def _eval_hessian_suite(
    name: str,
    w_slice: np.ndarray,
    x_calib: np.ndarray,
    x_eval: np.ndarray,
    damp: float = 1e-4,
) -> dict[str, Any]:
    """Compare raw vs CS vs LDLQ vs SVH vs CS+LDLQ+SVH on a real weight slice."""
    n, k = w_slice.shape
    w64 = w_slice.astype(np.float64)
    xc64 = x_calib.astype(np.float64)
    xe64 = x_eval.astype(np.float64)

    h_calib = (xc64.T @ xc64) / float(xc64.shape[0])
    lam = damp * max(float(np.mean(np.diag(h_calib))), 1e-12)
    h_calib_d = h_calib + lam * np.eye(k, dtype=np.float64)
    h_eval = (xe64.T @ xe64) / float(xe64.shape[0])

    y_eval_ref = (xe64 @ w64.T).astype(np.float64)
    ref_top1 = np.argmax(y_eval_ref, axis=1)

    def metrics(label: str, w_q: np.ndarray, ref_calib_mse: float, ref_eval_mse: float, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        e = w64 - w_q.astype(np.float64)
        c_mse = float(np.sum((e @ h_calib_d) * e) / float(n * k))
        e_mse = float(np.sum((e @ h_eval) * e) / float(n * k))
        y_q = xe64 @ w_q.astype(np.float64).T
        cos_m = _row_cos_mean(y_q, y_eval_ref)
        rel_l2 = _row_rel_l2_mean(y_q, y_eval_ref)
        top1_acc = float(np.mean(np.argmax(y_q, axis=1) == ref_top1) * 100.0)
        row: dict[str, Any] = {
            "method": label,
            "calib_h_mse": c_mse,
            "calib_h_mse_red_pct": round(100.0 * (1.0 - c_mse / max(ref_calib_mse, 1e-30)), 2),
            "eval_h_mse": e_mse,
            "eval_h_mse_red_pct": round(100.0 * (1.0 - e_mse / max(ref_eval_mse, 1e-30)), 2),
            "eval_logit_cos": round(cos_m, 6),
            "eval_logit_rel_l2": round(rel_l2, 5),
            "eval_top1_agree_pct": round(top1_acc, 2),
        }
        if extra:
            row.update(extra)
        return row

    rows: list[dict[str, Any]] = []
    families: list[tuple[str, Callable[[np.ndarray], np.ndarray], int]] = [
        ("sym_int4_g16", _sym_int4_g16_quant, 16),
        ("e2m1_g16", _e2m1_g16_quant, 16),
        ("q4_spear", _q4_spear_quant, 64),
    ]
    base_c_mse = 0.0
    base_e_mse = 0.0
    suh, inv_suh = fitq2.compute_cauchy_schwarz_scales(w_slice, np.diag(h_calib_d), alpha=0.5)
    w_eq = (w_slice.astype(np.float64) * suh.astype(np.float64)[None, :]).astype(np.float32)
    h_eq = h_calib_d * (inv_suh.astype(np.float64)[:, None] * inv_suh.astype(np.float64)[None, :])

    for fname, qfn, blk in families:
        q_raw = qfn(w_slice)
        e_raw = w64 - q_raw.astype(np.float64)
        c_raw = float(np.sum((e_raw @ h_calib_d) * e_raw) / float(n * k))
        e_raw_m = float(np.sum((e_raw @ h_eval) * e_raw) / float(n * k))
        if fname == "sym_int4_g16":
            base_c_mse, base_e_mse = c_raw, e_raw_m
        rows.append(metrics(f"raw_{fname}", q_raw, base_c_mse, base_e_mse, {"block": blk}))

        # Cauchy-Schwarz equalization alone
        q_cs_eq = qfn(w_eq)
        q_cs = (q_cs_eq.astype(np.float64) * inv_suh.astype(np.float64)[None, :]).astype(np.float32)
        rows.append(metrics(f"cs_{fname}", q_cs, base_c_mse, base_e_mse, {"block": blk, "cs_alpha": 0.5}))

        # Block-LDLQ Hessian quantization
        q_ldlq, ldlq_info = fitq2.block_ldlq_hessian_quantize(w_slice, h_calib_d, qfn, block=blk, damp=damp)
        rows.append(metrics(
            f"ldlq_{fname}", q_ldlq, base_c_mse, base_e_mse,
            {"block": blk, "ldlq_improved": bool(ldlq_info["improved"] > 0.5)},
        ))

        # LDLQ + SVH refit
        q_ldlq_svh, _svh, svh_info = fitq2.refit_svh_hessian(w_slice, q_ldlq, h_calib_d, ridge=1e-6)
        rows.append(metrics(
            f"ldlq_svh_{fname}", q_ldlq_svh, base_c_mse, base_e_mse,
            {"block": blk, "svh_improved": bool(svh_info["improved"] > 0.5)},
        ))

        # Combined CS + LDLQ (in equalized Hessian) + SVH refit
        q_csl_eq, csl_info = fitq2.block_ldlq_hessian_quantize(w_eq, h_eq, qfn, block=blk, damp=damp)
        q_csl = (q_csl_eq.astype(np.float64) * inv_suh.astype(np.float64)[None, :]).astype(np.float32)
        q_csl_svh, _svh2, svh2_info = fitq2.refit_svh_hessian(w_slice, q_csl, h_calib_d, ridge=1e-6)
        rows.append(metrics(
            f"cs_ldlq_svh_{fname}", q_csl_svh, base_c_mse, base_e_mse,
            {
                "block": blk,
                "ldlq_improved": bool(csl_info["improved"] > 0.5),
                "svh_improved": bool(svh2_info["improved"] > 0.5),
            },
        ))

    return {
        "matrix": name,
        "slice_shape": [n, k],
        "n_calib_tokens": int(x_calib.shape[0]),
        "n_eval_tokens": int(x_eval.shape[0]),
        "damp": damp,
        "lambda_ridge": lam,
        "baseline_raw_sym_int4_g16_calib_h_mse": base_c_mse,
        "baseline_raw_sym_int4_g16_eval_h_mse": base_e_mse,
        "results": rows,
    }


def _eval_hot_cold_full(
    w_lm: np.ndarray, freq_scores: np.ndarray, x_eval: np.ndarray
) -> dict[str, Any]:
    """Evaluate HotColdVocabPlan on FULL real lm_head (zero misses required under CS gate)."""
    v_size, k_dim = w_lm.shape
    xe64 = x_eval.astype(np.float64)
    # Reference full FP32-cast logits matching eval_hot_cold_vocab arithmetic (F64 matmul -> F32)
    ref_logits = (xe64 @ w_lm.astype(np.float64).T).astype(np.float32)
    ref_top1 = np.argmax(ref_logits, axis=1)
    ref_top5 = np.argsort(-ref_logits, axis=1)[:, :5]
    x_norms = np.linalg.norm(xe64, axis=1)

    configs_out: list[dict[str, Any]] = []
    for hot_size in (4096, 16384):
        if hot_size >= v_size:
            continue
        plan = fitq2.split_hot_cold_vocab(w_lm, freq_scores, hot_size)
        logits_cs, stats_cs = fitq2.eval_hot_cold_vocab(plan, x_eval, cold_gate_margin=None)
        top1_cs = stats_cs["top1_orig"]
        top1_misses_cs = int(np.sum(top1_cs != ref_top1))

        # Check top-5 misses under the top-1 CS gate (honest diagnostic!)
        cand_top5 = np.argsort(-logits_cs, axis=1)[:, :5]
        top5_misses_under_top1_gate = int(
            sum(1 for m in range(x_eval.shape[0]) if not set(ref_top5[m].tolist()).issubset(set(cand_top5[m].tolist())))
        )

        # Also measure exact top-5 CS gate: hot_top5 > ||x|| * max_cold_norm * (1 + 1e-5)
        hot_logits = logits_cs[:, plan.hot_to_orig].astype(np.float64)
        hot_top1 = np.max(hot_logits, axis=1)
        hot_top5_5th = np.partition(hot_logits, -5, axis=1)[:, -5]
        cs_ub = x_norms * plan.max_cold_norm * (1.0 + 1e-5)
        top5_skip_mask = hot_top5_5th > cs_ub
        top5_cs_misses = 0
        for m in range(x_eval.shape[0]):
            if top5_skip_mask[m]:
                ht5 = set(plan.hot_to_orig[np.argsort(-hot_logits[m])[:5]].tolist())
                if not set(ref_top5[m].tolist()).issubset(ht5):
                    top5_cs_misses += 1

        # Also check heuristic margin mode (cold_gate_margin=4.0) honestly
        logits_mg, stats_mg = fitq2.eval_hot_cold_vocab(plan, x_eval, cold_gate_margin=4.0)
        top1_misses_mg = int(np.sum(stats_mg["top1_orig"] != ref_top1))
        cand_top5_mg = np.argsort(-logits_mg, axis=1)[:, :5]
        top5_misses_mg = int(
            sum(1 for m in range(x_eval.shape[0]) if not set(ref_top5[m].tolist()).issubset(set(cand_top5_mg[m].tolist())))
        )

        configs_out.append({
            "hot_size": hot_size,
            "cold_size": int(plan.cold_size),
            "vocab_size": int(v_size),
            "max_cold_norm": round(float(plan.max_cold_norm), 5),
            "median_x_norm": round(float(np.median(x_norms)), 4),
            "median_hot_top1": round(float(np.median(hot_top1)), 4),
            "median_cs_ub": round(float(np.median(cs_ub)), 4),
            "median_hot_top1_over_cs_ub": round(float(np.median(hot_top1 / np.maximum(cs_ub, 1e-12))), 4),
            "cs_top1_cold_skip_pct": round(float(stats_cs["cold_skip_frac"] * 100.0), 2),
            "cs_top1_cold_skipped": int(stats_cs["cold_skipped"]),
            "cs_top1_misses": top1_misses_cs,
            "cs_top1_gate_top5_misses": top5_misses_under_top1_gate,
            "cs_top5_exact_cold_skip_pct": round(float(np.mean(top5_skip_mask) * 100.0), 2),
            "cs_top5_exact_misses": top5_cs_misses,
            "margin4_cold_skip_pct": round(float(stats_mg["cold_skip_frac"] * 100.0), 2),
            "margin4_top1_misses": top1_misses_mg,
            "margin4_top5_misses": top5_misses_mg,
        })

    return {
        "full_vocab_size": int(v_size),
        "hidden_dim": int(k_dim),
        "n_eval_tokens": int(x_eval.shape[0]),
        "freq_source": "mean_calib_softmax_probs_zero_leakage",
        "plans": configs_out,
    }


def eval_pillar2_model(model: Any, tok: Any, model_id: str) -> dict[str, Any]:
    x_calib, freq_scores, calib_ids_list = _collect_lm_head_hidden(model, tok, FITQ_CALIB_TEXTS)
    x_eval, _, _ = _collect_lm_head_hidden(model, tok, FITQ_EVAL_TEXTS)
    w_lm = model.lm_head.weight.detach().float().cpu().numpy()
    v_size, k_dim = w_lm.shape

    # Select deterministic representative slice of N=256 lm_head rows:
    # top-128 highest calibration probability tokens + 128 evenly spaced across remainder.
    top_order = np.argsort(-freq_scores, kind="stable")
    chosen: list[int] = [int(i) for i in top_order[:128]]
    chosen_set = set(chosen)
    stride = max(1, (v_size - 1) // 160)
    for idx in range(0, v_size, stride):
        if idx not in chosen_set:
            chosen.append(idx)
            chosen_set.add(idx)
        if len(chosen) >= 256:
            break
    slice_idx = np.asarray(chosen[:256], dtype=np.int64)
    w_lm_slice = np.ascontiguousarray(w_lm[slice_idx], dtype=np.float32)

    lm_hessian = _eval_hessian_suite("lm_head_slice256", w_lm_slice, x_calib, x_eval, damp=1e-4)
    lm_hessian["slice_selection"] = "top128_calib_freq_plus_128_uniform_stride"
    print(f"  [{model_id}] P2 lm_head Hessian done (shape={list(w_lm_slice.shape)})", flush=True)

    # Mid-layer down_proj / w2 Hessian quant check (cap K_sub=512 so unmodified fitq2.block_ldlq dense solve stays fast on CPU)
    dp_name, dp_mod = _find_down_proj(model)
    w_dp = dp_mod.weight.detach().float().cpu().numpy()
    dp_rows = np.linspace(0, w_dp.shape[0] - 1, num=min(256, w_dp.shape[0]), dtype=np.int64)
    k_sub = min(512, (w_dp.shape[1] // 64) * 64)
    w_dp_slice = np.ascontiguousarray(w_dp[dp_rows, :k_sub], dtype=np.float32)
    x_dp_calib = _collect_linear_inputs(model, dp_mod, tok, FITQ_CALIB_TEXTS)[:, :k_sub]
    x_dp_eval = _collect_linear_inputs(model, dp_mod, tok, FITQ_EVAL_TEXTS)[:, :k_sub]
    dp_hessian = _eval_hessian_suite(dp_name, w_dp_slice, x_dp_calib, x_dp_eval, damp=1e-4)
    dp_hessian["full_shape"] = [int(w_dp.shape[0]), int(w_dp.shape[1])]
    dp_hessian["k_sub_note"] = (
        f"Sub-block [256, {k_sub}] of full {list(w_dp.shape)} used because fitq2.block_ldlq_hessian_quantize "
        "calls dense np.linalg.solve per block (prohibitively slow at K>=4096 on CPU)."
    )
    print(f"  [{model_id}] P2 down_proj Hessian done (slice={list(w_dp_slice.shape)} of {list(w_dp.shape)})", flush=True)

    # Full real lm_head HotColdVocabPlan
    hot_cold = _eval_hot_cold_full(w_lm, freq_scores, x_eval)
    print(f"  [{model_id}] P2 FULL HotColdVocabPlan done (V={v_size})", flush=True)

    return {
        "model_id": model_id,
        "vocab_size": int(v_size),
        "hidden_dim": int(k_dim),
        "n_calib_tokens_total": int(sum(len(a) for a in calib_ids_list)),
        "lm_head_hessian": lm_hessian,
        "down_proj_hessian": dp_hessian,
        "hot_cold_vocab_full": hot_cold,
        "_x_calib_len": int(x_calib.shape[0]),
    }


# ---------------------------------------------------------------------------
# Pillar 3: dflash_tree.py on REAL tokenizers & model entropy/margin traces
# ---------------------------------------------------------------------------
def _eval_json_shadow_drafter(tok: Any) -> dict[str, Any]:
    """Compare JsonShadowSuffixDrafter vs raw SuffixAutomatonDrafter on real tokenizer outputs."""
    def enc_fn(s: str) -> list[int]:
        return [int(t) for t in tok.encode(s, add_special_tokens=False)]

    def dec_fn(ts: Any) -> str:
        return tok.decode([int(t) for t in ts], skip_special_tokens=False)

    # Raw doc indexed directly into both raw SAM and JsonShadowSuffixDrafter
    raw_doc_toks = enc_fn(JSON_SHADOW_RAW_DOC)
    raw_sam = dft.SuffixAutomatonDrafter(max_branches=3, max_depth=8)
    raw_sam.extend_many(raw_doc_toks)

    shadow_drafter = dft.JsonShadowSuffixDrafter(
        max_branches=3, max_depth=8, encode_fn=enc_fn, decode_fn=dec_fn
    )
    shadow_drafter.extend_text(JSON_SHADOW_RAW_DOC)
    lazy_initially_false = not shadow_drafter.has_shadow_built

    # Realistic JSON-escaped tool-call payload wrapping the indexed source doc
    tool_json = json.dumps(
        {"tool": "write_file", "path": r"C:\Users\engineer\workspace\loader.py", "content": JSON_SHADOW_RAW_DOC},
        ensure_ascii=False,
    )
    tool_toks = enc_fn(tool_json)
    # Query positions strictly inside the JSON-escaped "content" field
    prefix_hdr = tool_json[: tool_json.index('"content": "') + len('"content": "')]
    start_pos = max(16, len(enc_fn(prefix_hdr)))
    end_pos = max(start_pos + 1, len(tool_toks) - 4)
    # Sample up to 120 deterministic evenly spaced positions
    n_q = min(120, end_pos - start_pos)
    q_positions = np.linspace(start_pos, end_pos - 1, num=n_q, dtype=np.int64).tolist()

    def eval_mode(name: str, fn: Callable[[list[int]], tuple[dict[int, float], dft.DraftTree]]) -> dict[str, Any]:
        hits = 0
        top1_ok = 0
        match_lens: list[int] = []
        for pos in q_positions:
            ctx = tool_toks[max(0, pos - 24) : pos]
            target_next = tool_toks[pos]
            scores, tree = fn(ctx)
            if scores:
                hits += 1
                best_tok = max(scores.items(), key=lambda kv: (kv[1], -kv[0]))[0]
                if int(best_tok) == int(target_next):
                    top1_ok += 1
            # Greedy spine length match inside draft_tree (root index 0 is ctx[-1])
            children = tree.children_map() if len(tree) > 0 else []
            matched = 0
            cur = 0
            step = 0
            while len(tree) > 1 and cur < len(children) and children[cur] and (pos + step) < len(tool_toks):
                best_c = max(children[cur], key=lambda ci: (float(tree.draft_probs[ci]), -int(tree.token_ids[ci])))
                if int(tree.token_ids[best_c]) == int(tool_toks[pos + step]):
                    matched += 1
                    cur = best_c
                    step += 1
                else:
                    break
            match_lens.append(matched)
        return {
            "mode": name,
            "n_queries": len(q_positions),
            "hit_rate_pct": round(100.0 * hits / max(1, len(q_positions)), 2),
            "top1_exact_match_recovery_pct": round(100.0 * top1_ok / max(1, len(q_positions)), 2),
            "mean_greedy_draft_match_toks": round(float(np.mean(match_lens)), 3),
            "max_greedy_draft_match_toks": int(np.max(match_lens)) if match_lens else 0,
        }

    # Check raw mode first (must NOT lazily build shadow on shadow_drafter)
    raw_res = eval_mode(
        "raw_sam",
        lambda ctx: (raw_sam.continuation_scores(ctx), raw_sam.draft_tree(ctx, k=8)),
    )
    shadow_no_json = eval_mode(
        "shadow_drafter_json_false",
        lambda ctx: (
            shadow_drafter.continuation_scores(ctx, json_mode=False),
            shadow_drafter.draft_tree(ctx, k=8, json_mode=False),
        ),
    )
    lazy_still_false_after_false = not shadow_drafter.has_shadow_built
    auto_res = eval_mode(
        "json_shadow_auto",
        lambda ctx: (
            shadow_drafter.continuation_scores(ctx, json_mode="auto"),
            shadow_drafter.draft_tree(ctx, k=8, json_mode="auto"),
        ),
    )
    lazy_built_after_auto = bool(shadow_drafter.has_shadow_built)
    forced_res = eval_mode(
        "json_shadow_true",
        lambda ctx: (
            shadow_drafter.continuation_scores(ctx, json_mode=True),
            shadow_drafter.draft_tree(ctx, k=8, json_mode=True),
        ),
    )

    return {
        "raw_doc_tokens": len(raw_doc_toks),
        "json_tool_call_tokens": len(tool_toks),
        "shadow_lazy_initially_false": lazy_initially_false,
        "shadow_lazy_still_false_when_json_false": lazy_still_false_after_false,
        "shadow_built_after_json_auto": lazy_built_after_auto,
        "results": [raw_res, shadow_no_json, auto_res, forced_res],
    }


def _collect_draft_vs_target_traces(
    model: Any,
    tok: Any,
    w_draft_t: torch.Tensor,
    prompts: list[str],
) -> list[dict[str, np.ndarray]]:
    """Run FP32 target forward + real Q2-SPEAR-LSQ lm_head draft to get real entropy/margin/accept traces."""
    traces: list[dict[str, np.ndarray]] = []
    captured: list[torch.Tensor] = []

    def hook(_m: Any, args: Any) -> None:
        captured.append(args[0].detach().float().cpu())

    hh = model.lm_head.register_forward_pre_hook(hook)
    try:
        for pr in prompts:
            captured.clear()
            ids = tok(pr, return_tensors="pt", add_special_tokens=True)["input_ids"]
            with torch.no_grad():
                tgt_logits = model(input_ids=ids, use_cache=False).logits[0].float()
                h = captured[0][0]
                dft_logits = h @ w_draft_t.T

            # Causal draft confidence, margin, entropy + exact greedy verification match
            d_probs = F.softmax(dft_logits, dim=-1)
            top2_v, top2_i = torch.topk(d_probs, 2, dim=-1)
            conf = top2_v[:, 0].numpy().astype(np.float64)
            margin = (top2_v[:, 0] - top2_v[:, 1]).numpy().astype(np.float64)
            entropy = (-torch.sum(d_probs * torch.log(d_probs.clamp_min(1e-12)), dim=-1)).numpy().astype(np.float64)
            t_top1 = tgt_logits.argmax(dim=-1).numpy()
            d_top1 = top2_i[:, 0].numpy()
            accept = (t_top1 == d_top1).astype(np.float64)

            t_probs = F.softmax(tgt_logits, dim=-1)
            t_ent = (-torch.sum(t_probs * torch.log(t_probs.clamp_min(1e-12)), dim=-1)).numpy().astype(np.float64)
            traces.append({
                "conf": conf,
                "margin": margin,
                "entropy": entropy,
                "target_entropy": t_ent,
                "accept": accept,
            })
    finally:
        hh.remove()
    return traces


def _stop_features(
    pos: int, conf_seq: np.ndarray, margin_seq: np.ndarray, j: int, q_ema: float, q_base: float,
    temp: float = 0.0, top_k: int = 0, top_p: float = 1.0,
) -> np.ndarray:
    c_j = float(np.clip(conf_seq[j], 0.0, 1.0))
    m_j = max(0.0, float(margin_seq[j]))
    prev_logit = 0.0 if j == 0 else dft._stop_logit_clamped(float(conf_seq[j - 1]))
    pref = np.clip(conf_seq[: j + 1], 0.0, 1.0)
    return np.array([
        dft._stop_logit_clamped(c_j),
        c_j,
        m_j,
        prev_logit,
        float(np.min(pref)),
        float(np.mean(pref)),
        dft._stop_logit_clamped(q_ema),
        dft._stop_logit_clamped(q_base),
        max(0.0, min(5.0, float(temp))),
        math.log1p(float(max(0, int(top_k)))),
        float(np.clip(top_p, 0.0, 1.0)),
        float(pos) / float(dft.STOP_MAX_POS - 1),
    ], dtype=np.float64)


def _fit_logistic_l2(x: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 25) -> tuple[np.ndarray, float]:
    """Deterministic pure-NumPy L2-regularized Newton/IRLS logistic regression."""
    d = x.shape[1]
    if x.shape[0] < 4 or np.all(y == y[0]):
        p = float(np.clip(np.mean(y), 1e-3, 1.0 - 1e-3)) if x.shape[0] > 0 else 0.5
        return np.zeros(d, dtype=np.float64), math.log(p / (1.0 - p))
    w = np.zeros(d, dtype=np.float64)
    b = 0.0
    reg = np.eye(d + 1, dtype=np.float64) * l2
    reg[d, d] = 1e-6  # unpenalized intercept
    xb = np.concatenate([x, np.ones((x.shape[0], 1), dtype=np.float64)], axis=1)
    theta = np.zeros(d + 1, dtype=np.float64)
    for _ in range(iters):
        z = np.clip(xb @ theta, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        wt = np.maximum(p * (1.0 - p), 1e-6)
        grad = xb.T @ (p - y) + reg @ theta
        hess = (xb * wt[:, None]).T @ xb + reg
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            break
        theta -= step
        if float(np.max(np.abs(step))) < 1e-6:
            break
    w = theta[:d]
    b = float(theta[d])
    return w, b


def _eval_survival_stop(model: Any, tok: Any) -> dict[str, Any]:
    """Calibrate & evaluate SurvivalStopModel, q_age_relax, and regime_draft_temp on real traces."""
    w_lm = model.lm_head.weight.detach().float().cpu().numpy()
    # Realistic degraded draft head: Q2-SPEAR-LSQ (2.25 bpe) -> genuine accept/reject mix
    w_lm_q2 = kvg_py.q2_spear_quant_dequant(w_lm, lsq=True)
    w_draft_t = torch.from_numpy(w_lm_q2)

    calib_traces = _collect_draft_vs_target_traces(model, tok, w_draft_t, SURVIVAL_CALIB_PROMPTS)
    eval_traces = _collect_draft_vs_target_traces(model, tok, w_draft_t, SURVIVAL_EVAL_PROMPTS)

    q_base_calib = float(np.mean(np.concatenate([tr["accept"] for tr in calib_traces])))
    eval_acc_all = np.concatenate([tr["accept"] for tr in eval_traces])
    eval_conf_all = np.concatenate([tr["conf"] for tr in eval_traces])
    eval_marg_all = np.concatenate([tr["margin"] for tr in eval_traces])
    eval_ent_all = np.concatenate([tr["entropy"] for tr in eval_traces])
    eval_tent_all = np.concatenate([tr["target_entropy"] for tr in eval_traces])

    # Build sliding 5-step conditional survival examples on calib and eval traces
    n_steps = dft.STOP_MAX_POS

    def build_windows(traces: list[dict[str, np.ndarray]]) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        wins: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for tr in traces:
            tlen = tr["accept"].shape[0]
            for s in range(0, tlen - n_steps + 1):
                wins.append((tr["conf"][s : s + n_steps], tr["margin"][s : s + n_steps], tr["accept"][s : s + n_steps]))
        return wins

    calib_wins = build_windows(calib_traces)
    eval_wins = build_windows(eval_traces)

    xs_by_pos: list[list[np.ndarray]] = [[] for _ in range(n_steps)]
    ys_by_pos: list[list[float]] = [[] for _ in range(n_steps)]
    for c_seq, m_seq, a_seq in calib_wins:
        for j in range(n_steps):
            if j > 0 and not bool(np.all(a_seq[:j] > 0.5)):
                break
            xs_by_pos[j].append(_stop_features(j, c_seq, m_seq, j, q_base_calib, q_base_calib))
            ys_by_pos[j].append(float(a_seq[j]))

    weights: list[list[float]] = []
    biases: list[float] = []
    for j in range(n_steps):
        if xs_by_pos[j]:
            xj = np.stack(xs_by_pos[j], axis=0)
            yj = np.asarray(ys_by_pos[j], dtype=np.float64)
            wj, bj = _fit_logistic_l2(xj, yj, l2=2.0)
        else:
            wj = np.zeros(dft.STOP_N_FEAT, dtype=np.float64)
            bj = 0.0
        weights.append([float(v) for v in wj])
        biases.append(float(bj))

    cal_model = dft.SurvivalStopModel(
        weights=weights,
        bias=biases,
        blend=1.0,
        q_prior=q_base_calib,
        q_decay_tau=16.0,
        temp_floor=0.70,
        top_k_scale=1.0,
    )
    half_blend_model = dft.SurvivalStopModel(
        weights=weights,
        bias=biases,
        blend=0.5,
        q_prior=q_base_calib,
        q_decay_tau=16.0,
        temp_floor=0.70,
        top_k_scale=1.0,
    )
    default_model = dft.SurvivalStopModel.default()

    # JSON roundtrip parity check
    rt_model = dft.SurvivalStopModel.from_json(cal_model.to_json())
    json_rt_exact = bool(rt_model.to_json() == cal_model.to_json())

    # Evaluate conditional survival Brier & log-loss on held-out eval_wins
    def eval_stop_model(label: str, mdl: dft.SurvivalStopModel, base_us: float = 100.0, step_us: float = 18.0) -> dict[str, Any]:
        preds: list[float] = []
        labels: list[float] = []
        tok_per_cost: list[float] = []
        depths: list[int] = []
        real_accepted: list[float] = []
        for c_seq, m_seq, a_seq in eval_wins:
            for j in range(n_steps):
                if j > 0 and not bool(np.all(a_seq[:j] > 0.5)):
                    break
                p = dft.survival_predict(mdl, j, c_seq, m_seq, n_steps, q_base_calib, q_base_calib, 0.0, 0, 1.0)
                preds.append(p)
                labels.append(float(a_seq[j]))
            k_opt, _ = dft.survival_choose_depth(
                mdl, c_seq, m_seq, n_steps, q_base_calib, q_base_calib, 0.0, 0, 1.0, base_us, step_us
            )
            acc_k = 0
            for j in range(k_opt):
                if a_seq[j] > 0.5:
                    acc_k += 1
                else:
                    break
            depths.append(k_opt)
            real_accepted.append(float(acc_k))
            tok_per_cost.append((1.0 + float(acc_k)) / (base_us + float(k_opt) * step_us))

        pa = np.clip(np.asarray(preds, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        la = np.asarray(labels, dtype=np.float64)
        brier = float(np.mean((pa - la) ** 2))
        logloss = float(-np.mean(la * np.log(pa) + (1.0 - la) * np.log(1.0 - pa)))
        return {
            "model": label,
            "n_cond_steps": int(len(labels)),
            "brier": round(brier, 5),
            "log_loss": round(logloss, 5),
            "mean_chosen_depth": round(float(np.mean(depths)), 3),
            "mean_real_accepted": round(float(np.mean(real_accepted)), 3),
            "real_tok_per_ms": round(float(np.mean(tok_per_cost) * 1000.0), 4),
        }

    # Fixed depth baselines for honest comparison
    base_us, step_us = 100.0, 18.0
    fixed_depths: dict[str, Any] = {}
    for k_fix in range(0, n_steps + 1):
        vals = []
        for _c, _m, a_seq in eval_wins:
            acc_k = 0
            for j in range(k_fix):
                if a_seq[j] > 0.5:
                    acc_k += 1
                else:
                    break
            vals.append((1.0 + float(acc_k)) / (base_us + float(k_fix) * step_us))
        fixed_depths[f"k_{k_fix}"] = round(float(np.mean(vals) * 1000.0), 4)

    # q_age_relax trace from prompt-0 accept rate back to q_base_calib
    q_shifted = float(np.mean(eval_traces[0]["accept"]))
    relax_trace = {
        str(rs): round(dft.q_age_relax(q_shifted, q_base_calib, rs, cal_model.q_decay_tau), 6)
        for rs in (0, 4, 8, 16, 32, 64)
    }

    # regime_draft_temp grid check (greedy preserved at 0.0)
    temp_grid = [
        {"req_temp": rt, "top_k": tk, "eff_temp": round(dft.regime_draft_temp(rt, tk, 0.70, 0.90), 4)}
        for rt, tk in ((0.0, 0), (0.0, 40), (0.3, 0), (0.3, 40), (0.8, 0), (0.8, 40), (1.2, 40))
    ]

    return {
        "draft_head": "q2_spear_lsq_lm_head_2.25bpe",
        "q_base_calib_accept_rate": round(q_base_calib, 4),
        "eval_accept_rate": round(float(np.mean(eval_acc_all)), 4),
        "eval_mean_draft_conf": round(float(np.mean(eval_conf_all)), 4),
        "eval_mean_draft_margin": round(float(np.mean(eval_marg_all)), 4),
        "eval_mean_draft_entropy": round(float(np.mean(eval_ent_all)), 4),
        "eval_mean_target_entropy": round(float(np.mean(eval_tent_all)), 4),
        "n_calib_windows": len(calib_wins),
        "n_eval_windows": len(eval_wins),
        "cost_model_us": {"base_us": base_us, "step_us": step_us},
        "json_roundtrip_exact": json_rt_exact,
        "survival_eval": [
            eval_stop_model("default_uncalibrated", default_model, base_us, step_us),
            eval_stop_model("calibrated_blend_0.5", half_blend_model, base_us, step_us),
            eval_stop_model("calibrated_blend_1.0", cal_model, base_us, step_us),
        ],
        "fixed_depth_real_tok_per_ms": fixed_depths,
        "q_age_relax_from_eval_prompt0": {
            "q_shifted": round(q_shifted, 6),
            "q_prior": round(q_base_calib, 6),
            "tau": cal_model.q_decay_tau,
            "by_rounds_stale": relax_trace,
        },
        "regime_draft_temp_grid": temp_grid,
    }


def eval_pillar3_model(model: Any, tok: Any, model_id: str) -> dict[str, Any]:
    return {
        "model_id": model_id,
        "json_shadow_suffix": _eval_json_shadow_drafter(tok),
        "survival_stop": _eval_survival_stop(model, tok),
    }


def main() -> None:
    t0 = time.perf_counter()
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    gcc_ver = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0]

    tmp_dir = Path(tempfile.mkdtemp(prefix="xeno_mia_v170_"))
    kvg: ctypes.CDLL | None = None
    pillar1_models: list[dict[str, Any]] = []
    pillar2_models: list[dict[str, Any]] = []
    pillar3_models: list[dict[str, Any]] = []
    try:
        kvg = _compile_kvg_lib(tmp_dir)
        for model_id in MODEL_IDS:
            tm = time.perf_counter()
            print(f"\n[{model_id}] Loading local FP32 CPU model...", flush=True)
            tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
            model = AutoModelForCausalLM.from_pretrained(
                model_id, local_files_only=True, dtype=torch.float32
            )
            model.eval()

            t1 = time.perf_counter()
            print(f"[{model_id}] Pillar 1: FP4_E2M1_G16 KV cartridge + C99/Python parity...", flush=True)
            p1 = eval_pillar1_model(kvg, model, tok, model_id)
            pillar1_models.append(p1)
            print(f"[{model_id}] Pillar 1 done in {time.perf_counter() - t1:.2f}s", flush=True)

            t2 = time.perf_counter()
            print(f"[{model_id}] Pillar 2: fitq2 Hessian quant + FULL HotColdVocabPlan...", flush=True)
            p2 = eval_pillar2_model(model, tok, model_id)
            p2.pop("_x_calib_len", None)
            pillar2_models.append(p2)
            print(f"[{model_id}] Pillar 2 done in {time.perf_counter() - t2:.2f}s", flush=True)

            t3 = time.perf_counter()
            print(f"[{model_id}] Pillar 3: dflash_tree JsonShadowSuffix + SurvivalStopModel...", flush=True)
            p3 = eval_pillar3_model(model, tok, model_id)
            pillar3_models.append(p3)
            print(f"[{model_id}] Pillar 3 done in {time.perf_counter() - t3:.2f}s (model total {time.perf_counter() - tm:.2f}s)", flush=True)

            del model, tok
            gc.collect()
    finally:
        if kvg is not None:
            _unload_cdll(kvg)
        shutil.rmtree(tmp_dir, ignore_errors=True)

    wall_s = round(time.perf_counter() - t0, 2)

    source_files = [
        "benchmarks/bench_mia_v170_real.py",
        "core/xeno_kv_gauge.h",
        "xeno_py/xeno_py/kv_gauge.py",
        "xeno_py/xeno_py/fitq2.py",
        "xeno_py/xeno_py/dflash_tree.py",
    ]
    source_sha256 = {p: hashlib.sha256((REPO / p).read_bytes()).hexdigest() for p in source_files}

    all_c99_py_byte_exact = all(m["c99_python_parity"]["all_codec_and_rot_byte_exact"] for m in pillar1_models)
    all_xgc1_ok = all(
        c["repack_byte_exact"] and c["tamper_1bit_rejected"] and c["composed_n_tokens"] == c["expected_composed_n_tokens"]
        for m in pillar1_models
        for c in m["xgc1_roundtrip"]["codecs"].values()
    )
    hot_cold_top1_misses_total = sum(
        p["cs_top1_misses"] for m in pillar2_models for p in m["hot_cold_vocab_full"]["plans"]
    )
    hot_cold_top5_exact_misses_total = sum(
        p["cs_top5_exact_misses"] for m in pillar2_models for p in m["hot_cold_vocab_full"]["plans"]
    )
    hot_cold_top1_gate_top5_misses_total = sum(
        p["cs_top1_gate_top5_misses"] for m in pillar2_models for p in m["hot_cold_vocab_full"]["plans"]
    )
    survival_improves_brier_all = all(
        m["survival_stop"]["survival_eval"][2]["brier"] < m["survival_stop"]["survival_eval"][0]["brier"]
        for m in pillar3_models
    )

    body: dict[str, Any] = {
        "schema": "xeno.mia_v170_real.v1",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "script_path": "benchmarks/bench_mia_v170_real.py",
        "source_sha256": source_sha256,
        "model_ids": MODEL_IDS,
        "seed": SEED,
        "rot_block": ROT_BLOCK,
        "rot_seed": hex(ROT_SEED),
        "wall_s": wall_s,
        "environment": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": sys.modules["transformers"].__version__,
            "numpy": np.__version__,
            "gcc": gcc_ver,
            "device": "cpu_fp32",
            "local_files_only": True,
            "gpu_present": False,
        },
        "pillar1_fp4_kv_cartridge": pillar1_models,
        "pillar2_fitq2_hessian_and_hot_cold": pillar2_models,
        "pillar3_dflash_tree_real": pillar3_models,
        "summary": {
            "all_c99_python_codec_and_rot_byte_exact": all_c99_py_byte_exact,
            "all_xgc1_roundtrip_and_tamper_passed": all_xgc1_ok,
            "hot_cold_cs_top1_misses_total": hot_cold_top1_misses_total,
            "hot_cold_cs_top5_exact_misses_total": hot_cold_top5_exact_misses_total,
            "hot_cold_cs_top1_gate_top5_misses_total": hot_cold_top1_gate_top5_misses_total,
            "survival_calibrated_improves_brier_all_models": survival_improves_brier_all,
            "caveats": [
                "CPU FP32 only (no GPU/CUDA kernels measured); throughput reflects accuracy/structure, not GPU tok/s.",
                "Two small open models (Qwen2.5-0.5B-Instruct and LFM2-350M) do not substitute for 7B+ or FP8/BF16 serving runs.",
                "Pillar 2 dense Hessian comparison uses representative 256-row slices; HotColdVocabPlan uses the FULL lm_head (V=151936 and V=65536).",
                "Pillar 2 HotColdVocabPlan cold_gate_margin=None certifies top-1 exactness (hot_top1 > ||x|| * max_cold_norm * (1+1e-5)), NOT top-5 exactness; both top-5 misses under the top-1 gate and a separate exact top-5 CS gate are reported.",
                "Pillar 3 SurvivalStopModel traces use a real Q2-SPEAR-LSQ quantized lm_head draft against the FP32 target on disjoint prompts (not a separate neural draft model checkpoint).",
                "No git commands were invoked; reproducibility is anchored via source_sha256 and receipt_payload_sha256.",
            ],
        },
    }

    canon_payload = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    payload_sha = hashlib.sha256(canon_payload).hexdigest()
    receipt = {**body, "receipt_payload_sha256": payload_sha}

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(receipt, indent=2) + "\n")
    raw_bytes = OUT_JSON.read_bytes()
    assert b"\r" not in raw_bytes, "Receipt must be LF-only (CR=0)"
    file_sha = hashlib.sha256(raw_bytes).hexdigest()

    print("\n============================================================")
    print(f"Wrote {OUT_JSON} ({len(raw_bytes)} bytes, CR=0)")
    print(f"receipt_file_sha256={file_sha}")
    print(f"receipt_payload_sha256={payload_sha}")
    print(f"wall_s={wall_s}")
    print("============================================================")

    for m in pillar1_models:
        p = m["c99_python_parity"]
        print(
            f"\n[P1] {m['model_id']} | parity_byte_exact={p['all_codec_and_rot_byte_exact']} "
            f"(shift_exact={p['shift_rope_prefix_byte_exact']}, shift_max_err={p['shift_rope_prefix_max_abs_err']:.2e})"
        )
        for r in m["results"]:
            qc = r["queries"]["q_cont"]
            print(
                f"  {r['condition']:22s} | bpe={r['bpe']:4.2f} dNLL={r['macro_delta_nll']:+7.3f} "
                f"Top1={r['macro_top1_all_pct']:5.1f}% ContPPL={qc['ppl']:7.2f} "
                f"NA={r['needle_a_exact_recall']} NB={r['needle_b_exact_recall']} Both={r['needle_both_exact_recall']}"
            )
        for cn, cd in m["xgc1_roundtrip"]["codecs"].items():
            print(f"  XGC1 {cn:13s} | bytesA={cd['bytes_a']} eff_bpe={cd['effective_bpe_with_hdr_mu_a']} shaA={cd['sha256_a'][:12]} repack={cd['repack_byte_exact']} tamper_rej={cd['tamper_1bit_rejected']}")

    for m in pillar2_models:
        print(f"\n[P2] {m['model_id']} | lm_head={m['lm_head_hessian']['slice_shape']} | dp={m['down_proj_hessian']['matrix']}")
        for r in m["lm_head_hessian"]["results"]:
            if r["method"] in ("raw_sym_int4_g16", "raw_e2m1_g16", "cs_e2m1_g16", "ldlq_e2m1_g16", "ldlq_svh_e2m1_g16", "cs_ldlq_svh_e2m1_g16", "raw_q4_spear", "cs_ldlq_svh_q4_spear"):
                print(
                    f"  lm {r['method']:22s} | evalH_red={r['eval_h_mse_red_pct']:+6.2f}% "
                    f"cos={r['eval_logit_cos']:.5f} top1={r['eval_top1_agree_pct']:5.1f}%"
                )
        for pl in m["hot_cold_vocab_full"]["plans"]:
            print(
                f"  HC hot={pl['hot_size']:5d}/{pl['vocab_size']} | "
                f"cs1_skip={pl['cs_top1_cold_skip_pct']:5.1f}% misses={pl['cs_top1_misses']} (t5={pl['cs_top1_gate_top5_misses']}) | "
                f"cs5_skip={pl['cs_top5_exact_cold_skip_pct']:5.1f}% misses={pl['cs_top5_exact_misses']} | "
                f"m4_skip={pl['margin4_cold_skip_pct']:5.1f}% t1m={pl['margin4_top1_misses']}"
            )

    for m in pillar3_models:
        print(f"\n[P3] {m['model_id']}")
        js = m["json_shadow_suffix"]
        print(f"  lazy: init_false={js['shadow_lazy_initially_false']} after_false={js['shadow_lazy_still_false_when_json_false']} after_auto={js['shadow_built_after_json_auto']}")
        for r in js["results"]:
            print(f"  JSON {r['mode']:26s} | hit={r['hit_rate_pct']:5.1f}% top1={r['top1_exact_match_recovery_pct']:5.1f}% mean_match={r['mean_greedy_draft_match_toks']:.3f}")
        ss = m["survival_stop"]
        print(f"  SURV q_base={ss['q_base_calib_accept_rate']:.3f} eval_acc={ss['eval_accept_rate']:.3f} json_rt={ss['json_roundtrip_exact']}")
        for r in ss["survival_eval"]:
            print(f"  SURV {r['model']:22s} | brier={r['brier']:.4f} ll={r['log_loss']:.4f} depth={r['mean_chosen_depth']:.2f} tok/ms={r['real_tok_per_ms']:.3f}")
        print(f"  SURV fixed={ss['fixed_depth_real_tok_per_ms']}")


if __name__ == "__main__":
    main()
