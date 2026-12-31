#!/usr/bin/env python3
"""Real-model falsification benchmark for Cartridge Compose & Dyadic-KV (MIT).

Compiles core/xeno_kv_gauge.h and core/xeno_dyadic_kv.h into temporary shared
libraries (cleaned up in finally) and runs two zero-leakage FP32 CPU experiments
on locally cached open models (local_files_only=True, no network access):

  - Qwen/Qwen2.5-0.5B-Instruct:
      24 full-attn layers, n_q=14, n_kv=2, hd=64, rope_theta=1e6,
      QK-Norm=False, k_proj.bias=True, no auto-BOS (skip_b_prefix=0).
  - LiquidAI/LFM2-350M:
      16 hybrid layers (6 full-attn [2,5,8,10,12,14] + 10 conv L_cache=3),
      n_q=16, n_kv=8, hd=64, rope_theta=1e6, QK-Norm=True, k_proj.bias=False,
      auto-BOS=1 (skip_b_prefix=1, conv_states_B propagated into Q).

Part (a): Zero-reprefill Cartridge Compose (A + B + Q vs fresh_prefill_oracle)
  Compares fresh_prefill_oracle, gauge_shift_primal,
  gauge_shift_rot_{q4,q3,q2h8}, pre_mu_shifted_{q4,q3,q2h8},
  dual_origin_parallel (3-stream exact LSE merge), and raw_concat_no_shift,
  plus directly measured diagnostics (sink/dup-BOS, clear_swa,
  kv_invariant_lora, SHA-256 cartridge header integrity).

Part (b): Real-KV core/xeno_dyadic_kv.h vs clean-room multipole baselines
  Evaluates all 48 KV heads on BOTH models over a 512-token held-out sequence
  after exact split-half <-> interleaved RoPE orthogonal permutation and
  cfg.rope_base=1e6. Enforces mandatory pre-eviction parity < 1e-5 vs
  PyTorch F.scaled_dot_product_attention. Compares certified / rem_certified /
  gate_off / gate_always with use_quant={0,1} against clean-room faithful
  reimplementations of naive_1m, thermo_2m, fe_2m_buggy (drops 2nd-moment
  variance in rem_blks), and fe_2m_fixed (keeps 2nd-moment variance in
  rem_blks), records bucket_ub_aabb_vs_so2_median_ratio (tightened AABB-arc
  UB_b vs naive SO(2) disk UB_b), and runs a REM freezing stress sweep across
  tau_c = sqrt(2 * ln(|B|)) = 2.3548 for |B|=16.

Writes LF-only JSON receipt to docs/data/cartridge_dyadic_real_receipt_2026_12_31.json.
"""
from __future__ import annotations

import ctypes
import datetime as dt
import hashlib
import json
import math
import os
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

REPO = Path(__file__).resolve().parent.parent
OUT_JSON = REPO / "docs" / "data" / "cartridge_dyadic_real_receipt_2026_12_31.json"

if os.name == "nt" and os.path.isdir(r"C:\ProgramData\mingw64\mingw64\bin"):
    os.add_dll_directory(r"C:\ProgramData\mingw64\mingw64\bin")

SEED = 20261231
ROT_SEED = 0x58454E4F
ROT_BLOCK = 64
PRE_EVICTION_GATE_TOL = 1e-5

CODEC_IDS = {
    "fp16": 0,
    "q4": 1,     # XENO_KV_CODEC_Q4_SPEAR (4.25 bpe, G=64, absmax f16 scale)
    "q3": 2,     # XENO_KV_CODEC_Q3_GAUSS (3.25 bpe, G=64, 8-level Lloyd-Max, 26 B)
    "q2h8": 5,   # XENO_KV_CODEC_Q2_H8    (2.25 bpe, G=64, H8 8-dim lattice via xeno_e8_codec.h)
}

GATE_MODES = {
    "gate_off": 0,       # XENO_DKV_GATE_OFF
    "gate_always": 1,    # XENO_DKV_GATE_ALWAYS
    "certified": 2,      # XENO_DKV_GATE_CERTIFIED
    "rem_certified": 3,  # XENO_DKV_GATE_REM_CERTIFIED
}

MODEL_IDS = [
    "Qwen/Qwen2.5-0.5B-Instruct",
    "LiquidAI/LFM2-350M",
]

# ---------------------------------------------------------------------------
# Realistic disjoint documents & queries (zero overlap with Part b prompt)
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

PART_B_TEXT = (
    "Distributed consensus protocols rely on quorum intersections to preserve safety across "
    "asynchronous network partitions while bounding state machine divergence during leader failover. "
    "In replicated log engines, append entries carry monotonically increasing term numbers and commit "
    "indices so lagging followers can truncate uncommitted suffixes before replaying durable snapshots. "
    "Disk write-ahead logs amortize fsync latency through group commit batching, yet tail latency spikes "
    "persist whenever background compaction saturates NVMe command queues or memory allocators stall "
    "on transparent huge-page defragmentation.\n\n"
    "In spectral signal processing, discrete Fourier transforms map temporal convolutions to pointwise "
    "products while rotary positional embeddings rotate two-dimensional frequency pairs along a unit "
    "circle in SO(2). Low-frequency channels drift slowly across block spans of sixteen or thirty-two "
    "tokens, retaining tight angular coherence around the block midpoint, whereas high-frequency channels "
    "wrap rapidly past pi over two and behave nearly isotropically under bounded-norm projections. "
    "Exact upper bounds on inner products inside a block therefore split naturally into an angular-arc "
    "bound on coherent low-frequency coordinates and a rotation-invariant disk norm bound on wrapped "
    "high-frequency pairs. Dropping the carrier sinusoid mean term breaks soundness whenever queries "
    "align with the static bias direction introduced by projection offsets or residual stream norms.\n\n"
    "def merge_sorted_runs(runs):\n"
    "    import heapq\n"
    "    heap = []\n"
    "    for run_id, values in enumerate(runs):\n"
    "        if values:\n"
    "            heapq.heappush(heap, (values[0], run_id, 0))\n"
    "    merged = []\n"
    "    while heap:\n"
    "        val, rid, idx = heapq.heappop(heap)\n"
    "        merged.append(val)\n"
    "        nxt = idx + 1\n"
    "        if nxt < len(runs[rid]):\n"
    "            heapq.heappush(heap, (runs[rid][nxt], rid, nxt))\n"
    "    return merged\n\n"
    "Statistical mechanics provides a precise caution for second-moment cumulant approximations inside "
    "softmax attention. Under the Random Energy Model with block cardinality B, the annealed free "
    "energy adds half the logit variance to the mean score. That estimate tracks the true log-partition "
    "function reliably in the high-temperature phase below the critical inverse temperature "
    "tau_c = sqrt(2 * ln(B)), roughly 2.355 for blocks of sixteen tokens. Past freezing, however, "
    "the quadratic variance term overtakes the linear growth of the quenched maximum logit, producing "
    "unbounded overshoot unless constrained by a certified upper bound on the bucket energies.\n\n"
    "Hardware telemetry collected across multi-socket CPU servers highlights how cache line contention "
    "dominates small-batch inference. Keeping hot attention sinks and the sliding local window resident "
    "in L1 and L2 SRAM preserves exact relative geometry for recent tokens, while cold archival blocks "
    "are fetched selectively by GQA max-pool scores and summarized through dyadic binary-carry trees. "
    "Strict offline verification harnesses must report both successful bounds and explicit falsification "
    "cases: negative controls without rotary shifting, buggy remainder pooling that drops variance, and "
    "quantization regimes lacking pre-RoPE mean centering. Independent checksum headers using SHA-256 "
    "further ensure that cached state payloads cannot be silently spliced across incompatible model "
    "revisions, rotary base frequencies, or block rotation seeds.\n\n"
    "Archive calibration note: when transforming HuggingFace split-half rotary vectors into interleaved "
    "pair coordinates for external C99 kernels, the permutation is strictly orthogonal and preserves "
    "every Euclidean inner product, pair norm, and two-dimensional rotation angle up to floating-point "
    "rounding below 1e-6. Verifying pre-eviction parity against scaled_dot_product_attention before "
    "enabling any eviction or quantization flag rules out silent layout or rope_base mismatches.\n"
)

# ---------------------------------------------------------------------------
# C99 wrapper sources (compiled into temp dir, deleted in finally)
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

XEXP double kvg_codec_bpe(int codec_id) {
    return xeno_kv_codec_bpe(codec_id);
}

XEXP uint32_t kvg_q3_block_sizeof(void) {
    return (uint32_t)sizeof(XenoKvQ3Block);
}
"""

DKV_C_WRAPPER = r"""
#include "xeno_dyadic_kv.h"
#ifdef _WIN32
#define DEXP __declspec(dllexport)
#else
#define DEXP
#endif

typedef struct {
    double   sum_rel_l2;
    double   max_rel_l2;
    double   sum_cos;
    double   min_cos;
    double   max_abs_err;
    double   sum_discrete_frac;
    double   sum_total_entries_frac;
    double   max_delta_b;
    double   sum_sigma_s;
    uint64_t n_head_queries;
    uint64_t n_res_head_pairs;
    uint64_t n_sigma_gt_tau_c;
    uint64_t gates_active;
    uint64_t gates_blocked;
    uint64_t block_ub_checks;
    uint64_t block_ub_viol;
    uint64_t bucket_ub_checks;
    uint64_t bucket_ub_viol;
    uint64_t false_cert_vs_ub;
    uint64_t mgf_over_ub;
    uint64_t mgf_over_true_max;
    uint64_t mgf_over_true_lse;
    uint64_t nonfinite_count;
} DkvEvalAccum;

DEXP int dkv_pre_eviction_check(
    const float *k_post,     /* [T_pre, d] interleaved */
    const float *v_in,       /* [T_pre, d] */
    const float *q_post,     /* [T_pre, gqa, d] interleaved */
    uint32_t     T_pre,
    uint32_t     gqa,
    uint32_t     d,
    uint32_t     S,
    uint32_t     B,
    uint32_t     W_B,
    uint32_t     k_blk,
    double       rope_base,
    float       *out_y       /* [T_pre, gqa, d] interleaved */
) {
    XenoDkvConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.d = d;
    cfg.S = S;
    cfg.B = B;
    cfg.W_B = W_B;
    cfg.k = k_blk;
    cfg.rope_base = rope_base;
    cfg.use_quant = 0;
    cfg.use_retrieval = 1;
    cfg.use_memory = 1;
    cfg.gate_mode = XENO_DKV_GATE_CERTIFIED;
    cfg.subtract_quantized_mu = 0;
    cfg.quant_bits_kv = 3u;
    cfg.quant_bits_desc = 4u;

    XenoDkvCache cache;
    int rc = xeno_dkv_init(&cache, &cfg);
    if (rc != XENO_DKV_OK) return rc;

    for (uint32_t t = 0u; t < T_pre; ++t) {
        rc = xeno_dkv_step(
            &cache,
            q_post + (size_t)t * gqa * d,
            gqa,
            k_post + (size_t)t * d,
            v_in   + (size_t)t * d,
            out_y  + (size_t)t * gqa * d,
            NULL
        );
        if (rc != XENO_DKV_OK) {
            xeno_dkv_free(&cache);
            return rc;
        }
    }
    xeno_dkv_free(&cache);
    return 0;
}

/* Legacy naive SO(2)-invariant bucket bound for AABB tightness comparison. */
static inline double dkv_bucket_ub_so2_naive(
    const XenoDkvCache  *cache,
    const XenoDkvBucket *bucket,
    const double        *q0_t,
    uint32_t             t
) {
    const uint32_t n_pairs = cache->n_pairs;
    const double inv_sqrt_d = 1.0 / sqrt((double)cache->cfg.d);
    double sum = 0.0;
    for (uint32_t m = 0u; m < n_pairs; ++m) {
        const uint32_t i = 2u * m;
        const double r_q = sqrt(q0_t[i] * q0_t[i] + q0_t[i + 1u] * q0_t[i + 1u]);
        const double r_k = bucket->r_pair_max[m];
        const double th_abs = fabs(cache->theta[m]);
        const double slack = (1e-11 + 1e-14 * ((double)t * th_abs + 1.0)) * r_q * (r_k + 1.0) + 1e-12;
        sum += r_q * r_k + slack;
    }
    const double ub = sum * inv_sqrt_d;
    return ub + fabs(ub) * 1e-12 + 1e-12;
}

/* Exact residual-bucket diagnostics matching xeno_dyadic_kv.h formulas across ALL gqa heads. */
static void audit_residuals_all_heads(
    const XenoDkvCache *cache,
    const float        *k_post,
    const float        *q_scaled,
    uint32_t            gqa,
    uint32_t            t,
    const uint32_t     *sel_blocks,
    uint32_t            n_sel,
    double              tau_c,
    DkvEvalAccum       *acc,
    double             *ub_ratios_out,
    uint64_t            ub_ratios_cap,
    uint64_t           *ub_ratios_n
) {
    const uint32_t d = cache->cfg.d;
    const uint32_t np = cache->n_pairs;
    const double inv_sqrt_d = 1.0 / sqrt((double)d);

    double *q0 = (double *)malloc((size_t)d * sizeof(double));
    double *tmp = (double *)malloc((size_t)d * sizeof(double));
    double *q_rot = (double *)malloc((size_t)d * sizeof(double));
    double *sk = (double *)malloc((size_t)d * sizeof(double));
    double *sk2 = (double *)malloc((size_t)d * sizeof(double));
    double *kb = (double *)malloc((size_t)d * sizeof(double));
    double *vp = (double *)malloc((size_t)d * sizeof(double));
    uint8_t *is_sel = (uint8_t *)calloc((size_t)(t + 1u), 1u);
    if (!q0 || !tmp || !q_rot || !sk || !sk2 || !kb || !vp || !is_sel) {
        free(q0); free(tmp); free(q_rot); free(sk); free(sk2); free(kb); free(vp); free(is_sel);
        return;
    }

    for (uint32_t r = 0u; r < n_sel; ++r) {
        const XenoDkvBlock *blk = &cache->blocks[sel_blocks[r]];
        for (uint32_t j = blk->start; j < blk->end && j <= t; ++j) is_sel[j] = 1u;
    }

    for (uint32_t h = 0u; h < gqa; ++h) {
        const float *qh = q_scaled + (size_t)h * d;
        for (uint32_t i = 0u; i < d; ++i) tmp[i] = (double)qh[i];
        xeno_dkv_apply_rope_f64(tmp, -(double)t, cache->theta, np, q0);

        /* Precompute exact logits s_j = <qh, k_j> / sqrt(d) ONCE for this (h, t, alpha). */
        double *s_all = (double *)malloc((size_t)(t + 1u) * sizeof(double));
        if (!s_all) continue;
        for (uint32_t j = 0u; j <= t; ++j) {
            double s = 0.0;
            const float *kj = k_post + (size_t)j * d;
            for (uint32_t i = 0u; i < d; ++i) s += (double)qh[i] * (double)kj[i];
            s_all[j] = s * inv_sqrt_d;
        }

        /* Block UB soundness check across all cold blocks */
        for (uint32_t bi = 0u; bi < cache->n_blocks; ++bi) {
            const XenoDkvBlock *blk = &cache->blocks[bi];
            const double ub = xeno_dkv_block_ub(cache, blk, q0, t);
            double ex_max = -DBL_MAX;
            for (uint32_t j = blk->start; j < blk->end; ++j) {
                if (s_all[j] > ex_max) ex_max = s_all[j];
            }
            acc->block_ub_checks++;
            if (ub < ex_max) acc->block_ub_viol++;
        }

        /* Residual bucket audit matching xeno_dyadic_kv.h inclusion-exclusion */
        for (uint32_t fi = 0u; fi < cache->forest_len; ++fi) {
            const XenoDkvBucket *b = &cache->forest[fi];
            uint64_t m_res = b->m;
            double sum_p = b->sum_p;
            memcpy(sk, b->sum_k, (size_t)d * sizeof(double));
            memcpy(sk2, b->sum_k2, (size_t)d * sizeof(double));
            for (uint32_t r = 0u; r < n_sel; ++r) {
                const XenoDkvBlock *blk = &cache->blocks[sel_blocks[r]];
                if (blk->end <= b->start) continue;
                if (blk->start >= b->end) break;
                const uint32_t ov_s = (b->start > blk->start) ? b->start : blk->start;
                const uint32_t ov_e = (b->end < blk->end) ? b->end : blk->end;
                for (uint32_t j = ov_s; j < ov_e; ++j) {
                    if (m_res == 0u) break;
                    m_res -= 1u;
                    sum_p -= (double)j;
                    const double *k0 = cache->k0_exact + (size_t)j * d;
                    for (uint32_t i = 0u; i < d; ++i) {
                        sk[i] -= k0[i];
                        sk2[i] -= k0[i] * k0[i];
                    }
                }
            }
            if (m_res == 0u) continue;

            const double inv_m = 1.0 / (double)m_res;
            for (uint32_t i = 0u; i < d; ++i) {
                kb[i] = sk[i] * inv_m;
                const double rv = sk2[i] * inv_m - kb[i] * kb[i];
                vp[i] = (rv > 0.0) ? rv : 0.0;
            }
            const double pbar = sum_p * inv_m;
            xeno_dkv_apply_rope_f64(q0, (double)t - pbar, cache->theta, np, q_rot);
            const double mean_logit = xeno_dkv_dot_f64(q_rot, kb, d) * inv_sqrt_d;
            const double ub_b = xeno_dkv_bucket_ub(cache, b, q0, t);
            if (ub_ratios_out && ub_ratios_n) {
                const double so2_ub = dkv_bucket_ub_so2_naive(cache, b, q0, t);
                if (so2_ub > 0.0 && *ub_ratios_n < ub_ratios_cap) {
                    ub_ratios_out[(*ub_ratios_n)++] = ub_b / so2_ub;
                }
            }

            double delta_cand = 0.0;
            for (uint32_t i = 0u; i < d; ++i) delta_cand += q_rot[i] * q_rot[i] * vp[i];
            delta_cand *= (0.5 / (double)d);

            int gate = 0;
            if (cache->cfg.gate_mode == XENO_DKV_GATE_ALWAYS) gate = 1;
            else if (cache->cfg.gate_mode == XENO_DKV_GATE_CERTIFIED) {
                if (isfinite(delta_cand) && isfinite(mean_logit) && (mean_logit + delta_cand <= ub_b)) {
                    gate = 1;
                }
            } else if (cache->cfg.gate_mode == XENO_DKV_GATE_REM_CERTIFIED) {
                const double rem_cap = (m_res > 1u) ? log((double)m_res) : 0.0;
                if (isfinite(delta_cand) && isfinite(mean_logit) &&
                    (delta_cand <= rem_cap) && (mean_logit + delta_cand <= ub_b)) {
                    gate = 1;
                }
            }
            const double delta_b = gate ? delta_cand : 0.0;
            const double est_no_m = mean_logit + delta_b;
            const double est_lse = log((double)m_res) + est_no_m;

            /* True max and true LSE over unretrieved tokens in [b->start, b->end) */
            double true_max = -DBL_MAX;
            for (uint32_t j = b->start; j < b->end && j <= t; ++j) {
                if (is_sel[j]) continue;
                if (s_all[j] > true_max) true_max = s_all[j];
            }
            double z_true = 0.0;
            for (uint32_t j = b->start; j < b->end && j <= t; ++j) {
                if (is_sel[j]) continue;
                z_true += exp(s_all[j] - true_max);
            }
            const double true_lse = true_max + log(z_true > 0.0 ? z_true : 1e-300);

            const double sigma_s = sqrt(delta_cand > 0.0 ? 2.0 * delta_cand : 0.0);
            acc->n_res_head_pairs++;
            acc->sum_sigma_s += sigma_s;
            if (sigma_s > tau_c) acc->n_sigma_gt_tau_c++;

            acc->bucket_ub_checks++;
            if (ub_b < true_max) acc->bucket_ub_viol++;

            if ((cache->cfg.gate_mode == XENO_DKV_GATE_CERTIFIED ||
                 cache->cfg.gate_mode == XENO_DKV_GATE_REM_CERTIFIED) &&
                gate && (est_no_m > ub_b + 1e-12)) {
                acc->false_cert_vs_ub++;
            }
            if (est_no_m > ub_b + 1e-12) acc->mgf_over_ub++;
            if (est_no_m > true_max + 1e-9) acc->mgf_over_true_max++;
            if (est_lse > true_lse + 1e-9) acc->mgf_over_true_lse++;
        }
        free(s_all);
    }

    free(q0); free(tmp); free(q_rot); free(sk); free(sk2); free(kb); free(vp); free(is_sel);
}

DEXP int dkv_eval_head(
    const float  *k_post,       /* [T, d] interleaved */
    const float  *v_in,         /* [T, d] */
    const float  *q_post,       /* [T, gqa, d] interleaved */
    uint32_t      T,
    uint32_t      gqa,
    uint32_t      d,
    uint32_t      S,
    uint32_t      B,
    uint32_t      W_B,
    uint32_t      k_blk,
    double        rope_base,
    int           use_quant,
    int           gate_mode,
    uint32_t      quant_bits_kv,
    uint32_t      quant_bits_desc,
    const uint32_t *q_times,    /* [n_eval] strictly sorted asc, < T */
    uint32_t      n_eval,
    const double *alphas,       /* [n_alpha] */
    uint32_t      n_alpha,
    double        tau_c,
    DkvEvalAccum *acc_out,      /* [n_alpha] */
    double       *per_q_rel_l2, /* optional [n_alpha * n_eval * gqa] or NULL */
    uint32_t      ratio_alpha_idx,
    double       *ub_ratios_out,
    uint64_t      ub_ratios_cap,
    uint64_t     *ub_ratios_n
) {
    memset(acc_out, 0, (size_t)n_alpha * sizeof(DkvEvalAccum));
    for (uint32_t ai = 0u; ai < n_alpha; ++ai) acc_out[ai].min_cos = 1.0;

    XenoDkvConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.d = d;
    cfg.S = S;
    cfg.B = B;
    cfg.W_B = W_B;
    cfg.k = k_blk;
    cfg.rope_base = rope_base;
    cfg.use_quant = use_quant;
    cfg.use_retrieval = 1;
    cfg.use_memory = 1;
    cfg.gate_mode = gate_mode;
    cfg.subtract_quantized_mu = 0;
    cfg.quant_bits_kv = quant_bits_kv;
    cfg.quant_bits_desc = quant_bits_desc;

    XenoDkvCache cache;
    int rc = xeno_dkv_init(&cache, &cfg);
    if (rc != XENO_DKV_OK) return rc;

    const double inv_sqrt_d = 1.0 / sqrt((double)d);
    float *q_scaled = (float *)malloc((size_t)gqa * d * sizeof(float));
    float *y_approx = (float *)malloc((size_t)gqa * d * sizeof(float));
    double *y_exact = (double *)malloc((size_t)gqa * d * sizeof(double));
    double *scores  = (double *)malloc((size_t)T * sizeof(double));
    uint32_t *sel_buf = (uint32_t *)malloc((size_t)(k_blk + 1u) * sizeof(uint32_t));
    if (!q_scaled || !y_approx || !y_exact || !scores || !sel_buf) {
        free(q_scaled); free(y_approx); free(y_exact); free(scores); free(sel_buf);
        xeno_dkv_free(&cache);
        return XENO_DKV_ERR_OOM;
    }

    uint32_t ei = 0u;
    for (uint32_t t = 0u; t < T; ++t) {
        rc = xeno_dkv_push(&cache, k_post + (size_t)t * d, v_in + (size_t)t * d, NULL);
        if (rc != XENO_DKV_OK) {
            free(q_scaled); free(y_approx); free(y_exact); free(scores); free(sel_buf);
            xeno_dkv_free(&cache);
            return rc;
        }
        while (ei < n_eval && q_times[ei] == t) {
            for (uint32_t ai = 0u; ai < n_alpha; ++ai) {
                const double alpha = alphas[ai];
                const float *q_base = q_post + (size_t)t * gqa * d;
                for (uint32_t i = 0u; i < gqa * d; ++i) q_scaled[i] = (float)((double)q_base[i] * alpha);

                XenoDkvStepStats stats;
                memset(&stats, 0, sizeof(stats));
                stats.selected_blocks = sel_buf;
                rc = xeno_dkv_query(&cache, q_scaled, gqa, (int64_t)t, y_approx, &stats);
                if (rc != XENO_DKV_OK) {
                    free(q_scaled); free(y_approx); free(y_exact); free(scores); free(sel_buf);
                    xeno_dkv_free(&cache);
                    return rc;
                }

                DkvEvalAccum *acc = &acc_out[ai];
                acc->gates_active += stats.gates_active;
                acc->gates_blocked += stats.gates_blocked;
                if (stats.max_delta_b > acc->max_delta_b) acc->max_delta_b = stats.max_delta_b;

                const double disc_toks = (double)(stats.attended_entries - stats.n_residuals);
                const double dfrac = disc_toks / (double)(t + 1u);
                const double tfrac = (double)stats.attended_entries / (double)(t + 1u);

                /* Exact FP64 causal attention oracle on interleaved K_post, V */
                for (uint32_t h = 0u; h < gqa; ++h) {
                    const float *qh = q_scaled + (size_t)h * d;
                    double m = -DBL_MAX;
                    for (uint32_t j = 0u; j <= t; ++j) {
                        const float *kj = k_post + (size_t)j * d;
                        double s = 0.0;
                        for (uint32_t i = 0u; i < d; ++i) s += (double)qh[i] * (double)kj[i];
                        s *= inv_sqrt_d;
                        scores[j] = s;
                        if (s > m) m = s;
                    }
                    double z = 0.0;
                    double *ye = y_exact + (size_t)h * d;
                    memset(ye, 0, (size_t)d * sizeof(double));
                    for (uint32_t j = 0u; j <= t; ++j) {
                        const double w = exp(scores[j] - m);
                        z += w;
                        const float *vj = v_in + (size_t)j * d;
                        for (uint32_t i = 0u; i < d; ++i) ye[i] += w * (double)vj[i];
                    }
                    const double inv_z = 1.0 / z;
                    const float *ya = y_approx + (size_t)h * d;
                    double err2 = 0.0, ref2 = 0.0, app2 = 0.0, dot = 0.0;
                    int bad = 0;
                    for (uint32_t i = 0u; i < d; ++i) {
                        ye[i] *= inv_z;
                        const double av = (double)ya[i];
                        if (!isfinite(av)) { bad = 1; continue; }
                        const double df = av - ye[i];
                        const double ad = fabs(df);
                        if (ad > acc->max_abs_err) acc->max_abs_err = ad;
                        err2 += df * df;
                        ref2 += ye[i] * ye[i];
                        app2 += av * av;
                        dot  += av * ye[i];
                    }
                    acc->n_head_queries++;
                    acc->sum_discrete_frac += dfrac;
                    acc->sum_total_entries_frac += tfrac;
                    if (bad) {
                        acc->nonfinite_count++;
                        if (per_q_rel_l2) per_q_rel_l2[(size_t)(ai * n_eval + ei) * gqa + h] = NAN;
                    } else {
                        const double rl2 = sqrt(err2) / (sqrt(ref2) > 1e-12 ? sqrt(ref2) : 1e-12);
                        const double cs = dot / ((sqrt(ref2) * sqrt(app2)) > 1e-24 ? (sqrt(ref2) * sqrt(app2)) : 1e-24);
                        acc->sum_rel_l2 += rl2;
                        if (rl2 > acc->max_rel_l2) acc->max_rel_l2 = rl2;
                        acc->sum_cos += cs;
                        if (cs < acc->min_cos) acc->min_cos = cs;
                        if (per_q_rel_l2) per_q_rel_l2[(size_t)(ai * n_eval + ei) * gqa + h] = rl2;
                    }
                }

                audit_residuals_all_heads(
                    &cache, k_post, q_scaled, gqa, t, sel_buf, stats.n_selected, tau_c, acc,
                    (ub_ratios_out && ai == ratio_alpha_idx) ? ub_ratios_out : NULL,
                    ub_ratios_cap,
                    ub_ratios_n
                );
            }
            ei++;
        }
    }

    free(q_scaled); free(y_approx); free(y_exact); free(scores); free(sel_buf);
    xeno_dkv_free(&cache);
    return 0;
}

DEXP uint32_t dkv_sizeof_accum(void) {
    return (uint32_t)sizeof(DkvEvalAccum);
}
"""


class DkvEvalAccum(ctypes.Structure):
    _fields_ = [
        ("sum_rel_l2", ctypes.c_double),
        ("max_rel_l2", ctypes.c_double),
        ("sum_cos", ctypes.c_double),
        ("min_cos", ctypes.c_double),
        ("max_abs_err", ctypes.c_double),
        ("sum_discrete_frac", ctypes.c_double),
        ("sum_total_entries_frac", ctypes.c_double),
        ("max_delta_b", ctypes.c_double),
        ("sum_sigma_s", ctypes.c_double),
        ("n_head_queries", ctypes.c_uint64),
        ("n_res_head_pairs", ctypes.c_uint64),
        ("n_sigma_gt_tau_c", ctypes.c_uint64),
        ("gates_active", ctypes.c_uint64),
        ("gates_blocked", ctypes.c_uint64),
        ("block_ub_checks", ctypes.c_uint64),
        ("block_ub_viol", ctypes.c_uint64),
        ("bucket_ub_checks", ctypes.c_uint64),
        ("bucket_ub_viol", ctypes.c_uint64),
        ("false_cert_vs_ub", ctypes.c_uint64),
        ("mgf_over_ub", ctypes.c_uint64),
        ("mgf_over_true_max", ctypes.c_uint64),
        ("mgf_over_true_lse", ctypes.c_uint64),
        ("nonfinite_count", ctypes.c_uint64),
    ]


def compile_c_libs(tmp_dir: Path) -> tuple[ctypes.CDLL, ctypes.CDLL]:
    ext = ".dll" if os.name == "nt" else ".so"
    base_flags = [
        "gcc", "-O3", "-march=native", "-ffp-contract=off",
        "-shared", "-Wall", "-Wextra", "-Werror", "-std=c99", "-DNDEBUG",
        f"-I{REPO / 'core'}",
    ]
    if os.name != "nt":
        base_flags.insert(1, "-fPIC")

    kvg_src = tmp_dir / "kvg_wrap.c"
    kvg_lib = tmp_dir / f"libkvg_wrap{ext}"
    kvg_src.write_text(KVG_C_WRAPPER, encoding="utf-8", newline="\n")
    subprocess.check_call(base_flags + [str(kvg_src), "-o", str(kvg_lib), "-lm"])
    kvg = ctypes.CDLL(str(kvg_lib))

    kvg.kvg_shift_rope_prefix.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_double, ctypes.c_int64,
        ctypes.POINTER(ctypes.c_float),
    ]
    kvg.kvg_shift_rope_prefix.restype = ctypes.c_int
    kvg.kvg_shift_rope_prefix_rot.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_double, ctypes.c_int64,
        ctypes.c_uint32, ctypes.c_uint64, ctypes.POINTER(ctypes.c_float),
    ]
    kvg.kvg_shift_rope_prefix_rot.restype = ctypes.c_int
    kvg.kvg_block_rot_fwd.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint64,
    ]
    kvg.kvg_block_rot_fwd.restype = ctypes.c_int
    kvg.kvg_block_rot_inv.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint64,
    ]
    kvg.kvg_block_rot_inv.restype = ctypes.c_int
    kvg.kvg_roundtrip.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_int, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_int,
    ]
    kvg.kvg_roundtrip.restype = ctypes.c_int
    kvg.kvg_codec_bpe.argtypes = [ctypes.c_int]
    kvg.kvg_codec_bpe.restype = ctypes.c_double
    kvg.kvg_q3_block_sizeof.argtypes = []
    kvg.kvg_q3_block_sizeof.restype = ctypes.c_uint32

    dkv_src = tmp_dir / "dkv_wrap.c"
    dkv_lib = tmp_dir / f"libdkv_wrap{ext}"
    dkv_src.write_text(DKV_C_WRAPPER, encoding="utf-8", newline="\n")
    subprocess.check_call(base_flags + [str(dkv_src), "-o", str(dkv_lib), "-lm"])
    dkv = ctypes.CDLL(str(dkv_lib))

    dkv.dkv_sizeof_accum.argtypes = []
    dkv.dkv_sizeof_accum.restype = ctypes.c_uint32
    assert dkv.dkv_sizeof_accum() == ctypes.sizeof(DkvEvalAccum), (
        f"ABI mismatch: C={dkv.dkv_sizeof_accum()} vs Py={ctypes.sizeof(DkvEvalAccum)}"
    )

    dkv.dkv_pre_eviction_check.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_double, ctypes.POINTER(ctypes.c_float),
    ]
    dkv.dkv_pre_eviction_check.restype = ctypes.c_int

    dkv.dkv_eval_head.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_double, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_double), ctypes.c_uint32,
        ctypes.c_double,
        ctypes.POINTER(DkvEvalAccum),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    dkv.dkv_eval_head.restype = ctypes.c_int
    return kvg, dkv


# ---------------------------------------------------------------------------
# C99 helper wrappers
# ---------------------------------------------------------------------------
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
    kvg: ctypes.CDLL, arr: np.ndarray, mu: np.ndarray | None,
    codec_id: int, rot_block: int, rot_seed: int, restore_mu: int,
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
# Model & Cache Helpers (transformers 5.15.0 DynamicCache .layers API)
# ---------------------------------------------------------------------------
def get_rope_theta(cfg) -> float:
    rp = getattr(cfg, "rope_parameters", None)
    if isinstance(rp, dict) and rp.get("rope_theta") is not None:
        return float(rp["rope_theta"])
    return float(getattr(cfg, "rope_theta", 10000.0))


def get_attn_indices(model) -> list[int]:
    return [
        i for i, ly in enumerate(model.model.layers)
        if getattr(ly, "self_attn", None) is not None
        and all(hasattr(ly.self_attn, a) for a in ("q_proj", "k_proj", "v_proj"))
    ]


def get_conv_indices(model) -> list[int]:
    return [
        i for i, ly in enumerate(model.model.layers)
        if getattr(ly, "conv", None) is not None
    ]


def _clone_linear_layer(src_ly, dst_ly) -> None:
    """Copy all LinearAttentionLayer state fields (transformers 5.15.0)."""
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


def clone_cache(model, pkv: DynamicCache) -> DynamicCache:
    """Deep-clone a transformers 5.15.0 DynamicCache (handles DynamicLayer + LinearAttentionLayer)."""
    out = DynamicCache(config=model.config)
    for i, ly in enumerate(pkv.layers):
        if hasattr(ly, "conv_states"):
            _clone_linear_layer(ly, out.layers[i])
        elif hasattr(ly, "keys") and ly.keys is not None:
            out.update(ly.keys.clone(), ly.values.clone(), i)
    return out


def build_composed_cache(
    model,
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


def _rot_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def _apply_rope_split_half(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return (x * cos) + (_rot_half(x) * sin)


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    b, h, t, d = x.shape
    return x[:, :, None, :, :].expand(b, h, n_rep, t, d).reshape(b, h * n_rep, t, d)


def _split_half_to_interleaved(x: np.ndarray) -> np.ndarray:
    hd = x.shape[-1]
    half = hd // 2
    out = np.empty_like(x)
    out[..., 0::2] = x[..., :half]
    out[..., 1::2] = x[..., half:]
    return out


def _interleaved_to_split_half(y: np.ndarray) -> np.ndarray:
    hd = y.shape[-1]
    half = hd // 2
    out = np.empty_like(y)
    out[..., :half] = y[..., 0::2]
    out[..., half:] = y[..., 1::2]
    return out


def _rope_cos_sin_positions(inv_freq: np.ndarray, positions: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = np.outer(positions.astype(np.float64), inv_freq.astype(np.float64))
    emb = np.concatenate([freqs, freqs], axis=-1)
    cos = torch.from_numpy(np.cos(emb).astype(np.float32))[None, None, :, :]
    sin = torch.from_numpy(np.sin(emb).astype(np.float32))[None, None, :, :]
    return cos, sin


def _qk_norm_mod(mod, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    qn = getattr(mod, "q_layernorm", None) or getattr(mod, "q_norm", None)
    kn = getattr(mod, "k_layernorm", None) or getattr(mod, "k_norm", None)
    if qn is not None:
        q = qn(q)
    if kn is not None:
        k = kn(k)
    return q, k


def _out_proj(mod, x: torch.Tensor) -> torch.Tensor:
    proj = mod.o_proj if hasattr(mod, "o_proj") else mod.out_proj
    return proj(x)


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom < 1e-24:
        return 1.0 if np.linalg.norm(af - bf) < 1e-12 else 0.0
    return float(np.dot(af, bf) / denom)


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = max(float(np.linalg.norm(bf)), 1e-12)
    return float(np.linalg.norm(af - bf) / denom)


def _row_cos_mean(a: np.ndarray, b: np.ndarray) -> float:
    """Mean cosine similarity over final dimension rows."""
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


# ---------------------------------------------------------------------------
# Part (a): Zero-reprefill Cartridge Compose
# ---------------------------------------------------------------------------
def run_query_with_cache(
    model,
    attn_idxs: list[int],
    pkv: DynamicCache,
    q_ids: torch.Tensor,
    capture_attn_out: bool = False,
) -> tuple[torch.Tensor, dict[int, np.ndarray]]:
    """Run query tokens q_ids against a cloned DynamicCache and optionally capture attn outputs."""
    captured: dict[int, np.ndarray] = {}
    hooks = []
    if capture_attn_out:
        for li in attn_idxs:
            mod = model.model.layers[li].self_attn
            def make_hook(layer_i):
                def hook(_m, _args, output):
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


def _stream_lse_components(
    q: torch.Tensor, k_rep: torch.Tensor, v_rep: torch.Tensor,
    scaling: float, causal: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute (weighted_value_sum_normalized, lse) in FP32 with optional causal mask."""
    logits = torch.matmul(q, k_rep.transpose(-2, -1)) * scaling
    if causal:
        tq = q.shape[2]
        tk = k_rep.shape[2]
        mask = torch.triu(torch.ones((tq, tk), dtype=torch.bool, device=q.device), diagonal=1)
        logits = logits.masked_fill(mask[None, None], float("-inf"))
    lse = torch.logsumexp(logits, dim=-1, keepdim=True)  # [1, Hq, Tq, 1]
    w = torch.exp(logits - lse)
    out = torch.matmul(w, v_rep)  # [1, Hq, Tq, Hd]
    return out, lse


def run_dual_origin_parallel(
    model,
    attn_idxs: list[int],
    conv_idxs: list[int],
    conv_src: DynamicCache | None,
    k_a: dict[int, torch.Tensor],
    v_a: dict[int, torch.Tensor],
    k_b_unshifted: dict[int, torch.Tensor],
    v_b: dict[int, torch.Tensor],
    inv_freq: np.ndarray,
    q_ids: torch.Tensor,
    len_a: int,
    len_b_raw: int,
    skip_b_prefix: int,
    pos_mode: str = "dual_origin",
    capture_attn_out: bool = False,
) -> tuple[torch.Tensor, dict[int, np.ndarray]]:
    """Run 3-stream exact LSE-merged attention (A at origin 0, B at origin 0, causal Q).

    pos_mode == "dual_origin":
      Stream A: q_A = R(L_A + t_q) q_0 attends to K_A at [0..L_A-1]  (relative dist off by -L_B)
      Stream B: q_B = R(L_B_raw + t_q) q_0 attends to K_B at [skip..L_B_raw-1] (EXACT rel dist!)
      Stream Q: q_Q = R(t_q) q_0 attends causally to K_Q at [0..t_q] (EXACT rel dist!)
    pos_mode == "oracle_parity_check":
      Uses pos_A = pos_B = pos_Q = L_A + L_B + t_q (for exact parity test against oracle).
    """
    len_b = len_b_raw - skip_b_prefix
    len_q = int(q_ids.shape[1])
    t_q = np.arange(len_q, dtype=np.int64)
    if pos_mode == "dual_origin":
        cos_a, sin_a = _rope_cos_sin_positions(inv_freq, len_a + t_q)
        cos_b, sin_b = _rope_cos_sin_positions(inv_freq, len_b_raw + t_q)
        cos_q, sin_q = _rope_cos_sin_positions(inv_freq, t_q)
    elif pos_mode == "oracle_parity_check":
        cos_a, sin_a = _rope_cos_sin_positions(inv_freq, len_a + len_b + t_q)
        cos_b, sin_b = cos_a, sin_a
        cos_q, sin_q = cos_a, sin_a
    else:
        raise ValueError(pos_mode)

    # Dummy cache holds L_A+L_B placeholder KV length so transformers builds right cache_position
    # AND holds conv_states_B on LFM2 LinearAttentionLayers.
    dummy_k = {li: torch.zeros_like(torch.cat([k_a[li], k_b_unshifted[li]], dim=2)) for li in attn_idxs}
    dummy_v = {li: torch.zeros_like(torch.cat([v_a[li], v_b[li]], dim=2)) for li in attn_idxs}
    pkv = build_composed_cache(model, attn_idxs, conv_idxs, dummy_k, dummy_v, conv_src)

    captured: dict[int, np.ndarray] = {}
    origs: dict[int, Any] = {}
    for li in attn_idxs:
        mod = model.model.layers[li].self_attn
        origs[li] = mod.forward

        def make_fwd(layer_i: int, m):
            def fwd(hidden_states, position_embeddings=None, attention_mask=None, past_key_values=None, **kwargs):
                bsz, tlen, _ = hidden_states.shape
                nq = m.config.num_attention_heads
                nkv = m.config.num_key_value_heads
                hd = m.head_dim
                gqa = nq // nkv

                q_pre = m.q_proj(hidden_states).view(bsz, tlen, nq, hd)
                k_pre = m.k_proj(hidden_states).view(bsz, tlen, nkv, hd)
                v_q = m.v_proj(hidden_states).view(bsz, tlen, nkv, hd).transpose(1, 2).float()
                qn = getattr(m, "q_layernorm", None) or getattr(m, "q_norm", None)
                kn = getattr(m, "k_layernorm", None) or getattr(m, "k_norm", None)
                if qn is not None:
                    q_pre = qn(q_pre)
                if kn is not None:
                    k_pre = kn(k_pre)
                q_pre = q_pre.transpose(1, 2).float()
                k_pre = k_pre.transpose(1, 2).float()

                q_a = _apply_rope_split_half(q_pre, cos_a[:, :, :tlen, :], sin_a[:, :, :tlen, :])
                q_b = _apply_rope_split_half(q_pre, cos_b[:, :, :tlen, :], sin_b[:, :, :tlen, :])
                q_qq = _apply_rope_split_half(q_pre, cos_q[:, :, :tlen, :], sin_q[:, :, :tlen, :])
                k_qq = _apply_rope_split_half(k_pre, cos_q[:, :, :tlen, :], sin_q[:, :, :tlen, :])

                ka_r = _repeat_kv(k_a[layer_i].float(), gqa)
                va_r = _repeat_kv(v_a[layer_i].float(), gqa)
                kb_r = _repeat_kv(k_b_unshifted[layer_i].float(), gqa)
                vb_r = _repeat_kv(v_b[layer_i].float(), gqa)
                kq_r = _repeat_kv(k_qq, gqa)
                vq_r = _repeat_kv(v_q, gqa)

                sc = float(m.scaling)
                oa, lsea = _stream_lse_components(q_a, ka_r, va_r, sc, causal=False)
                ob, lseb = _stream_lse_components(q_b, kb_r, vb_r, sc, causal=False)
                oq, lseq = _stream_lse_components(q_qq, kq_r, vq_r, sc, causal=True)

                lse_max = torch.maximum(torch.maximum(lsea, lseb), lseq)
                wa = torch.exp(lsea - lse_max)
                wb = torch.exp(lseb - lse_max)
                wq = torch.exp(lseq - lse_max)
                out = (wa * oa + wb * ob + wq * oq) / (wa + wb + wq)

                out = out.transpose(1, 2).reshape(bsz, tlen, nq * hd).contiguous().to(hidden_states.dtype)
                out = _out_proj(m, out)
                if capture_attn_out:
                    captured[layer_i] = out[0].detach().float().cpu().numpy()
                return out, None
            return fwd
        mod.forward = make_fwd(li, mod)

    try:
        with torch.no_grad():
            cache_pos = torch.arange(len_a + len_b, len_a + len_b + len_q, dtype=torch.long)
            logits = model(
                input_ids=q_ids,
                past_key_values=pkv,
                cache_position=cache_pos,
                use_cache=True,
            ).logits.float()
        return logits, captured
    finally:
        for li in attn_idxs:
            model.model.layers[li].self_attn.forward = origs[li]


def evaluate_query_set(
    ref_logits_map: dict[str, torch.Tensor],
    cand_logits_map: dict[str, torch.Tensor],
    q_specs: list[tuple[str, torch.Tensor, int, bool]],
    tok,
) -> dict[str, Any]:
    """Compare candidate logits vs fresh_prefill_oracle across all queries."""
    per_q = {}
    all_top1 = []
    all_mae = []
    all_max_ae = []
    all_nll_delta = []
    for name, full_q_ids, p_len, has_digits in q_specs:
        ref_l = ref_logits_map[name][0]   # [L_q, V]
        cnd_l = cand_logits_map[name][0]  # [L_q, V]
        # Target prediction slice: logits[p_len - 1 : -1] predict full_q_ids[0, p_len:]
        tgt_ids = full_q_ids[0, p_len:]
        r_slice = ref_l[p_len - 1 : -1]
        c_slice = cnd_l[p_len - 1 : -1]

        ref_nll = float(F.cross_entropy(r_slice, tgt_ids).item())
        cnd_nll = float(F.cross_entropy(c_slice, tgt_ids).item())
        ref_ppl = math.exp(min(ref_nll, 80.0))
        cnd_ppl = math.exp(min(cnd_nll, 80.0))

        # Full query-sequence top-1 agreement & logit MAE
        top1_all = float((ref_l.argmax(-1) == cnd_l.argmax(-1)).float().mean().item() * 100.0)
        top1_tgt = float((r_slice.argmax(-1) == c_slice.argmax(-1)).float().mean().item() * 100.0)
        diff = (cnd_l - ref_l).abs()
        mae = float(diff.mean().item())
        max_ae = float(diff.max().item())
        diff_tgt = (c_slice - r_slice).abs()
        mae_tgt = float(diff_tgt.mean().item())
        max_ae_tgt = float(diff_tgt.max().item())

        entry = {
            "ref_nll": round(ref_nll, 4),
            "nll": round(cnd_nll, 4),
            "delta_nll": round(cnd_nll - ref_nll, 4),
            "ref_ppl": round(ref_ppl, 3),
            "ppl": round(cnd_ppl, 3),
            "delta_ppl": round(cnd_ppl - ref_ppl, 3),
            "top1_all_pct": round(top1_all, 2),
            "top1_tgt_pct": round(top1_tgt, 2),
            "logit_mae": round(mae, 5),
            "logit_max_abs_err": round(max_ae, 5),
            "tgt_logit_mae": round(mae_tgt, 5),
            "tgt_logit_max_abs_err": round(max_ae_tgt, 5),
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
        per_q[name] = entry
        all_top1.append(top1_all)
        all_mae.append(mae)
        all_max_ae.append(max_ae)
        all_nll_delta.append(cnd_nll - ref_nll)

    return {
        "macro_delta_nll": round(float(np.mean(all_nll_delta)), 4),
        "macro_top1_all_pct": round(float(np.mean(all_top1)), 2),
        "macro_logit_mae": round(float(np.mean(all_mae)), 5),
        "max_logit_abs_err": round(float(np.max(all_max_ae)), 5),
        "queries": per_q,
    }


def _sha256_cartridge_integrity_probe(model_id: str, k_sample: np.ndarray, rope_theta: float, rot_seed: int) -> dict[str, Any]:
    """Serialize a cartridge header + payload with SHA-256 and test tamper rejection."""
    def pack_cartridge(hdr: dict[str, Any], payload: bytes) -> bytes:
        hdr_bytes = json.dumps(hdr, sort_keys=True, separators=(",", ":")).encode("utf-8")
        digest = hashlib.sha256(hdr_bytes + b"\x00" + payload).digest()
        return b"XCTG" + struct.pack("<I", len(hdr_bytes)) + digest + hdr_bytes + payload

    def verify_cartridge(blob: bytes, expect_model: str, expect_theta: float, expect_seed: int) -> tuple[bool, str]:
        if len(blob) < 40 or blob[:4] != b"XCTG":
            return False, "bad_magic_or_truncated"
        hlen = struct.unpack("<I", blob[4:8])[0]
        if 8 + 32 + hlen > len(blob):
            return False, "bad_header_len"
        digest = blob[8:40]
        hdr_bytes = blob[40 : 40 + hlen]
        payload = blob[40 + hlen :]
        got = hashlib.sha256(hdr_bytes + b"\x00" + payload).digest()
        if got != digest:
            return False, "sha256_mismatch"
        hdr = json.loads(hdr_bytes.decode("utf-8"))
        if hdr["model_id"] != expect_model:
            return False, "model_id_mismatch"
        if float(hdr["rope_theta"]) != float(expect_theta):
            return False, "rope_theta_mismatch"
        if int(hdr["rot_seed"]) != int(expect_seed):
            return False, "rot_seed_mismatch"
        return True, "ok"

    payload = np.ascontiguousarray(k_sample, dtype=np.float32).tobytes()
    hdr = {
        "model_id": model_id,
        "rope_theta": rope_theta,
        "rot_seed": rot_seed,
        "shape": list(k_sample.shape),
        "dtype": "float32",
    }
    blob = pack_cartridge(hdr, payload)
    ok_valid, reason_valid = verify_cartridge(blob, model_id, rope_theta, rot_seed)

    bad_bit = bytearray(blob)
    bad_bit[-1] ^= 0x01
    ok_bit, reason_bit = verify_cartridge(bytes(bad_bit), model_id, rope_theta, rot_seed)

    ok_model, reason_model = verify_cartridge(blob, "other/wrong-model", rope_theta, rot_seed)
    ok_seed, reason_seed = verify_cartridge(blob, model_id, rope_theta, rot_seed ^ 1)

    return {
        "blob_bytes": len(blob),
        "valid_accepted": ok_valid,
        "valid_reason": reason_valid,
        "payload_1bit_flip_rejected": not ok_bit,
        "payload_1bit_flip_reason": reason_bit,
        "wrong_model_id_rejected": not ok_model,
        "wrong_model_id_reason": reason_model,
        "wrong_rot_seed_rejected": not ok_seed,
        "wrong_rot_seed_reason": reason_seed,
    }


def _kv_invariant_lora_diagnostic(
    model, attn_idxs: list[int], ids_a: torch.Tensor
) -> dict[str, Any]:
    """Directly measure K/V invariance across layer 0 vs deeper layers under a synthetic q_proj LoRA delta."""
    with torch.no_grad():
        base_pkv = model(ids_a, use_cache=True).past_key_values
        l0 = attn_idxs[0]
        l_next = attn_idxs[1] if len(attn_idxs) > 1 else attn_idxs[0]
        mod0 = model.model.layers[l0].self_attn
        orig_w = mod0.q_proj.weight.data.clone()
        # Deterministic rank-1 perturbation mimicking an attached q_proj LoRA adapter (norm ~1e-2)
        g = torch.Generator().manual_seed(SEED)
        u = torch.randn(orig_w.shape[0], 1, generator=g)
        v = torch.randn(1, orig_w.shape[1], generator=g)
        delta = (u @ v) * (0.01 / max(float((u @ v).norm().item()), 1e-12))
        try:
            mod0.q_proj.weight.data.add_(delta)
            pert_pkv = model(ids_a, use_cache=True).past_key_values
        finally:
            mod0.q_proj.weight.data.copy_(orig_w)

        k0_err = float((pert_pkv.layers[l0].keys - base_pkv.layers[l0].keys).abs().max().item())
        v0_err = float((pert_pkv.layers[l0].values - base_pkv.layers[l0].values).abs().max().item())
        kn_err = float((pert_pkv.layers[l_next].keys - base_pkv.layers[l_next].keys).abs().max().item())
        vn_err = float((pert_pkv.layers[l_next].values - base_pkv.layers[l_next].values).abs().max().item())

    return {
        "perturbation": "rank-1 q_proj delta (frobenius=0.01) on first attn layer only",
        "no_adapter_attached_in_checkpoint": True,
        "first_attn_layer_idx": l0,
        "next_attn_layer_idx": l_next,
        "first_layer_k_max_abs_err": k0_err,
        "first_layer_v_max_abs_err": v0_err,
        "next_layer_k_max_abs_err": kn_err,
        "next_layer_v_max_abs_err": vn_err,
        "is_kv_invariant_multi_layer": bool(kn_err < 1e-6 and vn_err < 1e-6),
        "finding": (
            "q_proj LoRA leaves layer-0 K/V bit-identical (0.0), but breaks K/V invariance "
            "at subsequent layers via residual stream coupling; full multi-layer KV reuse requires "
            "a strictly KV-invariant adapter or re-prefill."
        ),
    }


def _sink_mask_diagnostic(
    model,
    attn_idxs: list[int],
    conv_idxs: list[int],
    pkv_oracle: DynamicCache,
    q_ids: torch.Tensor,
    p_len: int,
    ref_logits: torch.Tensor,
) -> dict[str, Any]:
    """Measure effect of zeroing token 0 (attention sink) K/V in oracle cache."""
    k_zero = {}
    v_zero = {}
    for li in attn_idxs:
        km = pkv_oracle.layers[li].keys.clone()
        vm = pkv_oracle.layers[li].values.clone()
        km[:, :, 0, :] = 0.0
        vm[:, :, 0, :] = 0.0
        k_zero[li] = km
        v_zero[li] = vm
    pkv_z = build_composed_cache(model, attn_idxs, conv_idxs, k_zero, v_zero, pkv_oracle if conv_idxs else None)
    lg_z, _ = run_query_with_cache(model, attn_idxs, pkv_z, q_ids)
    tgt = q_ids[0, p_len:]
    ref_nll = float(F.cross_entropy(ref_logits[0, p_len - 1 : -1], tgt).item())
    z_nll = float(F.cross_entropy(lg_z[0, p_len - 1 : -1], tgt).item())
    top1 = float((ref_logits[0].argmax(-1) == lg_z[0].argmax(-1)).float().mean().item() * 100.0)
    mae = float((lg_z[0] - ref_logits[0]).abs().mean().item())
    return {
        "method": "zero K[:,:,0,:] and V[:,:,0,:] across all full-attn layers on q_cont",
        "oracle_nll": round(ref_nll, 4),
        "sink_zeroed_nll": round(z_nll, 4),
        "delta_nll": round(z_nll - ref_nll, 4),
        "top1_all_pct": round(top1, 2),
        "logit_mae": round(mae, 5),
    }


def eval_part_a_model(kvg: ctypes.CDLL, model, tok, model_id: str) -> dict[str, Any]:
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
    sliding_win = getattr(cfg, "sliding_window", None)
    inv_freq = model.model.rotary_emb.inv_freq.detach().float().cpu().numpy()

    ids_a = tok(DOC_A, return_tensors="pt", add_special_tokens=True)["input_ids"]
    ids_b_raw = tok(DOC_B, return_tensors="pt", add_special_tokens=True)["input_ids"]
    auto_bos = (tok.bos_token_id is not None and int(ids_a[0, 0].item()) == int(tok.bos_token_id))
    skip_b = 1 if (auto_bos and int(ids_b_raw[0, 0].item()) == int(tok.bos_token_id)) else 0
    ids_b_body = ids_b_raw[:, skip_b:]
    ids_ab = torch.cat([ids_a, ids_b_body], dim=1)
    len_a = int(ids_a.shape[1])
    len_b_raw = int(ids_b_raw.shape[1])
    len_b = int(ids_b_body.shape[1])
    delta_pos = len_a - skip_b  # B[skip_b + j] was at skip_b + j, moves to len_a + j

    # Queries tokenized with add_special_tokens=False (appended directly after B)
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

    # Prefills (strictly separate A and B vs true concatenated oracle [A, B])
    with torch.no_grad():
        pkv_oracle = model(ids_ab, use_cache=True).past_key_values
        pkv_a = model(ids_a, use_cache=True).past_key_values
        pkv_b = model(ids_b_raw, use_cache=True).past_key_values

    # Sanity check 1: oracle cache continuation == single full forward [A, B, q_cont]
    q_cont_ids = q_specs[0][1]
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

    with torch.no_grad():
        full_abq_logits = model(torch.cat([ids_ab, q_cont_ids], dim=1), use_cache=False).logits.float()
    cache_cont_parity_err = float(
        (full_abq_logits[:, ids_ab.shape[1] :, :] - ref_logits_map["q_cont"]).abs().max().item()
    )

    # Sanity check 2: RoPE shift exactness via core/xeno_kv_gauge.h on true oracle slice
    shift_primal_max_err = 0.0
    shift_rot_max_err = 0.0
    for li in attn_idxs:
        ko_b = pkv_oracle.layers[li].keys[0, :, len_a:, :].detach().float().cpu().numpy()  # [n_kv, len_b, hd]
        for kv in range(n_kv):
            orig = ko_b[kv]
            unw = kvg_shift_rows(kvg, orig, rope_theta, -delta_pos)
            res = kvg_shift_rows(kvg, unw, rope_theta, delta_pos)
            e1 = float(np.max(np.abs(res - orig)))
            if e1 > shift_primal_max_err:
                shift_primal_max_err = e1
            unw_rot = kvg_rot_fwd(kvg, unw, ROT_BLOCK, ROT_SEED)
            res_rot = kvg_shift_rows_rot(kvg, unw_rot, rope_theta, delta_pos, ROT_BLOCK, ROT_SEED)
            res_back = kvg_rot_inv(kvg, res_rot, ROT_BLOCK, ROT_SEED)
            e2 = float(np.max(np.abs(res_back - orig)))
            if e2 > shift_rot_max_err:
                shift_rot_max_err = e2

    # Sanity check 3: dual_origin 3-stream LSE math matches oracle to <1e-5 when fed oracle positions & KV
    ka_ora = {li: pkv_oracle.layers[li].keys[:, :, :len_a, :] for li in attn_idxs}
    va_ora = {li: pkv_oracle.layers[li].values[:, :, :len_a, :] for li in attn_idxs}
    kb_ora = {li: pkv_oracle.layers[li].keys[:, :, len_a:, :] for li in attn_idxs}
    vb_ora = {li: pkv_oracle.layers[li].values[:, :, len_a:, :] for li in attn_idxs}
    lse_par_lg, _ = run_dual_origin_parallel(
        model, attn_idxs, conv_idxs, pkv_oracle if conv_idxs else None,
        ka_ora, va_ora, kb_ora, vb_ora, inv_freq, q_cont_ids,
        len_a, len_b_raw, skip_b, pos_mode="oracle_parity_check",
    )
    lse_3stream_parity_err = float((lse_par_lg - ref_logits_map["q_cont"]).abs().max().item())

    # LFM2 conv_states boundary drift: conv_states_B vs conv_states_oracle
    conv_drift = None
    if conv_idxs:
        errs = []
        coss = []
        for ci in conv_idxs:
            sb = pkv_b.layers[ci].conv_states[0].detach().float().cpu().numpy()
            so = pkv_oracle.layers[ci].conv_states[0].detach().float().cpu().numpy()
            errs.append(_rel_l2(sb, so))
            coss.append(_cos_sim(sb, so))
        conv_drift = {
            "n_conv_layers": len(conv_idxs),
            "conv_L_cache": int(getattr(cfg, "conv_L_cache", 3)),
            "mean_rel_l2": round(float(np.mean(errs)), 5),
            "max_rel_l2": round(float(np.max(errs)), 5),
            "mean_cos": round(float(np.mean(coss)), 5),
        }

    # Extract standalone cartridge tensors (post-RoPE K, V)
    k_a_raw = {li: pkv_a.layers[li].keys[0].detach().float().cpu().numpy() for li in attn_idxs}
    v_a_raw = {li: pkv_a.layers[li].values[0].detach().float().cpu().numpy() for li in attn_idxs}
    k_b_raw = {li: pkv_b.layers[li].keys[0, :, skip_b:, :].detach().float().cpu().numpy() for li in attn_idxs}
    v_b_raw = {li: pkv_b.layers[li].values[0, :, skip_b:, :].detach().float().cpu().numpy() for li in attn_idxs}
    k_b_ora_np = {li: pkv_oracle.layers[li].keys[0, :, len_a:, :].detach().float().cpu().numpy() for li in attn_idxs}
    v_b_ora_np = {li: pkv_oracle.layers[li].values[0, :, len_a:, :].detach().float().cpu().numpy() for li in attn_idxs}

    # Verify per-row unwind matches hook-captured pre-RoPE K on layer 0 of A
    l0 = attn_idxs[0]
    hook_kpre: dict[str, np.ndarray] = {}
    def _cap_kpre(m, args, kwargs):
        h = kwargs.get("hidden_states", args[0] if args else None).detach().float()
        bsz, tlen, _ = h.shape
        kk = m.k_proj(h).view(bsz, tlen, n_kv, hd).transpose(1, 2)
        kn = getattr(m, "k_layernorm", None) or getattr(m, "k_norm", None)
        if kn is not None:
            kk = kn(kk)
        hook_kpre["a"] = kk[0].cpu().numpy()
    hh = model.model.layers[l0].self_attn.register_forward_pre_hook(_cap_kpre, with_kwargs=True)
    with torch.no_grad():
        _ = model(ids_a, use_cache=False)
    hh.remove()
    unwind_err = 0.0
    for kv in range(n_kv):
        for j in range(len_a):
            unw_row = kvg_shift_rows(kvg, k_a_raw[l0][kv, j : j + 1], rope_theta, -j)
            e = float(np.max(np.abs(unw_row[0] - hook_kpre["a"][kv, j])))
            if e > unwind_err:
                unwind_err = e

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
        kb_rel = float(np.mean([_row_rel_l2_mean(kb_np[li], k_b_ora_np[li]) for li in attn_idxs]))
        kb_max = float(np.max([np.max(np.abs(kb_np[li] - k_b_ora_np[li])) for li in attn_idxs]))
        vb_cos = float(np.mean([_row_cos_mean(vb_np[li], v_b_ora_np[li]) for li in attn_idxs]))
        vb_rel = float(np.mean([_row_rel_l2_mean(vb_np[li], v_b_ora_np[li]) for li in attn_idxs]))
        ao_cos = float(np.mean([_row_cos_mean(cnd_attn_out[li], ref_attn_out[li]) for li in attn_idxs]))
        ao_max = float(np.max([np.max(np.abs(cnd_attn_out[li] - ref_attn_out[li])) for li in attn_idxs]))
        row = {
            "condition": cond_name,
            "k_b_cos_vs_oracle": round(kb_cos, 5),
            "k_b_rel_l2_vs_oracle": round(kb_rel, 5),
            "k_b_max_abs_err": round(kb_max, 5),
            "v_b_cos_vs_oracle": round(vb_cos, 5),
            "v_b_rel_l2_vs_oracle": round(vb_rel, 5),
            "attn_out_cos_vs_oracle": round(ao_cos, 5),
            "attn_out_max_abs_err": round(ao_max, 5),
            **ev,
        }
        if extra:
            row.update(extra)
        return row

    conv_b = pkv_b if conv_idxs else None
    results = []

    # 1. fresh_prefill_oracle
    ka_o = {li: pkv_oracle.layers[li].keys[:, :, :len_a, :] for li in attn_idxs}
    va_o = {li: pkv_oracle.layers[li].values[:, :, :len_a, :] for li in attn_idxs}
    kb_o = {li: pkv_oracle.layers[li].keys[:, :, len_a:, :] for li in attn_idxs}
    vb_o = {li: pkv_oracle.layers[li].values[:, :, len_a:, :] for li in attn_idxs}
    results.append(score_composed(
        "fresh_prefill_oracle",
        {li: pkv_oracle.layers[li].keys for li in attn_idxs},
        {li: pkv_oracle.layers[li].values for li in attn_idxs},
        k_b_ora_np, v_b_ora_np,
        pkv_oracle if conv_idxs else None,
        {"bpe": 32.0, "uses_conv_states": "oracle" if conv_idxs else "none"},
    ))

    # 2. gauge_shift_primal (unquantized U(1) RoPE prefix shift via core/xeno_kv_gauge.h)
    k_sh_map, v_pr_map, kb_sh_np = {}, {}, {}
    for li in attn_idxs:
        kb_s = np.stack([kvg_shift_rows(kvg, k_b_raw[li][kv], rope_theta, delta_pos) for kv in range(n_kv)], axis=0)
        kb_sh_np[li] = kb_s
        k_sh_map[li] = torch.from_numpy(np.concatenate([k_a_raw[li], kb_s], axis=1)).unsqueeze(0)
        v_pr_map[li] = torch.from_numpy(np.concatenate([v_a_raw[li], v_b_raw[li]], axis=1)).unsqueeze(0)
    results.append(score_composed(
        "gauge_shift_primal", k_sh_map, v_pr_map, kb_sh_np, v_b_raw, conv_b,
        {"bpe": 32.0, "delta_pos": delta_pos, "uses_conv_states": "conv_states_B" if conv_idxs else "none"},
    ))

    # 3. gauge_shift_rot_{q4,q3,q2h8}: rotated post-RoPE (NO mu), quantized in rotated domain,
    #    shifted in rotated domain via xeno_kv_shift_rope_prefix_rot_f32, inverse rotated.
    for cname in ("q4", "q3", "q2h8"):
        cid = CODEC_IDS[cname]
        bpe = float(kvg.kvg_codec_bpe(cid))
        k_map, v_map, kb_np, vb_np = {}, {}, {}, {}
        for li in attn_idxs:
            ka_l, kb_l, va_l, vb_l = [], [], [], []
            for kv in range(n_kv):
                # Rotate post-RoPE K -> quantize in rotated domain (rot_block=0) -> shift B in rotated domain -> inv rot
                kar = kvg_rot_fwd(kvg, k_a_raw[li][kv], ROT_BLOCK, ROT_SEED)
                kar_q = kvg_rt(kvg, kar, None, cid, 0, ROT_SEED, 0)
                ka_l.append(kvg_rot_inv(kvg, kar_q, ROT_BLOCK, ROT_SEED))

                kbr = kvg_rot_fwd(kvg, k_b_raw[li][kv], ROT_BLOCK, ROT_SEED)
                kbr_q = kvg_rt(kvg, kbr, None, cid, 0, ROT_SEED, 0)
                kbr_sh = kvg_shift_rows_rot(kvg, kbr_q, rope_theta, delta_pos, ROT_BLOCK, ROT_SEED)
                kb_l.append(kvg_rot_inv(kvg, kbr_sh, ROT_BLOCK, ROT_SEED))

                # V quantized with Block-64 Rademacher+FWHT, no mu
                va_l.append(kvg_rt(kvg, v_a_raw[li][kv], None, cid, ROT_BLOCK, ROT_SEED, 0))
                vb_l.append(kvg_rt(kvg, v_b_raw[li][kv], None, cid, ROT_BLOCK, ROT_SEED, 0))
            ka_arr = np.stack(ka_l, axis=0)
            kb_arr = np.stack(kb_l, axis=0)
            va_arr = np.stack(va_l, axis=0)
            vb_arr = np.stack(vb_l, axis=0)
            kb_np[li] = kb_arr
            vb_np[li] = vb_arr
            k_map[li] = torch.from_numpy(np.concatenate([ka_arr, kb_arr], axis=1)).unsqueeze(0)
            v_map[li] = torch.from_numpy(np.concatenate([va_arr, vb_arr], axis=1)).unsqueeze(0)
        results.append(score_composed(
            f"gauge_shift_rot_{cname}", k_map, v_map, kb_np, vb_np, conv_b,
            {
                "bpe": bpe,
                "mu_centered": False,
                "rot_block": ROT_BLOCK,
                "rot_seed": hex(ROT_SEED),
                "shift_domain": "rotated_post_rope_xeno_kv_shift_rope_prefix_rot_f32",
            },
        ))

    # 4. pre_mu_shifted_{q4,q3,q2h8}: unwind to pre-RoPE -> subtract cartridge-local mu_K_pre
    #    (gauge-invariant under any delta_pos!) -> Block-64 Rademacher+FWHT -> quant -> restore mu -> RoPE to target pos.
    #    V centered with cartridge-local mu_V -> Block-64 Rademacher+FWHT -> quant -> restore mu.
    meta_bytes_per_cartridge = len(attn_idxs) * 2 * n_kv * hd * 4  # FP32 mu_K_pre + mu_V
    for cname in ("q4", "q3", "q2h8"):
        cid = CODEC_IDS[cname]
        bpe = float(kvg.kvg_codec_bpe(cid))
        k_map, v_map, kb_np, vb_np = {}, {}, {}, {}
        for li in attn_idxs:
            ka_l, kb_l, va_l, vb_l = [], [], [], []
            for kv in range(n_kv):
                # Unwind A (positions 0..len_a-1) to pre-RoPE
                ka_pre = np.vstack([
                    kvg_shift_rows(kvg, k_a_raw[li][kv, j : j + 1], rope_theta, -j)
                    for j in range(len_a)
                ])
                mu_ka = ka_pre.mean(axis=0).astype(np.float32)
                ka_pre_q = kvg_rt(kvg, ka_pre, mu_ka, cid, ROT_BLOCK, ROT_SEED, 1)
                ka_re = np.vstack([
                    kvg_shift_rows(kvg, ka_pre_q[j : j + 1], rope_theta, j)
                    for j in range(len_a)
                ])
                ka_l.append(ka_re)

                # Unwind B (original positions skip_b..len_b_raw-1) to pre-RoPE
                kb_pre = np.vstack([
                    kvg_shift_rows(kvg, k_b_raw[li][kv, j : j + 1], rope_theta, -(skip_b + j))
                    for j in range(len_b)
                ])
                mu_kb = kb_pre.mean(axis=0).astype(np.float32)
                kb_pre_q = kvg_rt(kvg, kb_pre, mu_kb, cid, ROT_BLOCK, ROT_SEED, 1)
                # Shift directly to composed target positions len_a + j
                kb_re = np.vstack([
                    kvg_shift_rows(kvg, kb_pre_q[j : j + 1], rope_theta, len_a + j)
                    for j in range(len_b)
                ])
                kb_l.append(kb_re)

                # Cartridge-local mu_V centering (restored per cartridge because mu_V_A != mu_V_B)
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
                "mu_meta_bytes_per_cartridge_f32": meta_bytes_per_cartridge,
                "rot_block": ROT_BLOCK,
                "rot_seed": hex(ROT_SEED),
                "shift_domain": "unwind_pre_rope_mu_fwht64_quant_restore_mu_rope_target_pos",
            },
        ))

    # 5. dual_origin_parallel (no shift on B; 3-stream exact LSE merge)
    ka_t = {li: torch.from_numpy(k_a_raw[li]).unsqueeze(0) for li in attn_idxs}
    va_t = {li: torch.from_numpy(v_a_raw[li]).unsqueeze(0) for li in attn_idxs}
    kb_unsh_t = {li: torch.from_numpy(k_b_raw[li]).unsqueeze(0) for li in attn_idxs}
    vb_t = {li: torch.from_numpy(v_b_raw[li]).unsqueeze(0) for li in attn_idxs}
    dp_logits = {}
    dp_attn_out = {}
    for qname, q_ids, _, _ in q_specs:
        lg, cap = run_dual_origin_parallel(
            model, attn_idxs, conv_idxs, conv_b, ka_t, va_t, kb_unsh_t, vb_t,
            inv_freq, q_ids, len_a, len_b_raw, skip_b,
            pos_mode="dual_origin", capture_attn_out=(qname == "q_cont"),
        )
        dp_logits[qname] = lg
        if qname == "q_cont":
            dp_attn_out = cap
    dp_ev = evaluate_query_set(ref_logits_map, dp_logits, q_specs, tok)
    results.append({
        "condition": "dual_origin_parallel",
        "bpe": 32.0,
        "k_b_cos_vs_oracle": round(float(np.mean([_row_cos_mean(k_b_raw[li], k_b_ora_np[li]) for li in attn_idxs])), 5),
        "k_b_rel_l2_vs_oracle": round(float(np.mean([_row_rel_l2_mean(k_b_raw[li], k_b_ora_np[li]) for li in attn_idxs])), 5),
        "k_b_max_abs_err": round(float(np.max([np.max(np.abs(k_b_raw[li] - k_b_ora_np[li])) for li in attn_idxs])), 5),
        "v_b_cos_vs_oracle": round(float(np.mean([_row_cos_mean(v_b_raw[li], v_b_ora_np[li]) for li in attn_idxs])), 5),
        "v_b_rel_l2_vs_oracle": round(float(np.mean([_row_rel_l2_mean(v_b_raw[li], v_b_ora_np[li]) for li in attn_idxs])), 5),
        "attn_out_cos_vs_oracle": round(float(np.mean([_row_cos_mean(dp_attn_out[li], ref_attn_out[li]) for li in attn_idxs])), 5),
        "attn_out_max_abs_err": round(float(np.max([np.max(np.abs(dp_attn_out[li] - ref_attn_out[li])) for li in attn_idxs])), 5),
        "relative_position_note": (
            f"Stream B rel dist = L_B + t_q - j (EXACT vs oracle); "
            f"Stream Q rel dist = t_q - s_q (EXACT vs oracle); "
            f"Stream A rel dist = L_A + t_q - i (SHORT by L_B={len_b} vs oracle)."
        ),
        **dp_ev,
    })

    # 6. raw_concat_no_shift (negative control: B unshifted -> position collision)
    k_raw_map = {li: torch.from_numpy(np.concatenate([k_a_raw[li], k_b_raw[li]], axis=1)).unsqueeze(0) for li in attn_idxs}
    v_raw_map = {li: torch.from_numpy(np.concatenate([v_a_raw[li], v_b_raw[li]], axis=1)).unsqueeze(0) for li in attn_idxs}
    results.append(score_composed(
        "raw_concat_no_shift", k_raw_map, v_raw_map, k_b_raw, v_b_raw, conv_b,
        {"bpe": 32.0, "negative_control": "position_collision_no_rope_shift_on_B"},
    ))

    # Directly measured controlled diagnostics
    dup_bos_diag = None
    if skip_b > 0:
        # LFM2 negative control: do NOT skip B's duplicate BOS token (keep at len_a)
        k_dup, v_dup = {}, {}
        for li in attn_idxs:
            kb_all = pkv_b.layers[li].keys[0].detach().float().cpu().numpy()
            vb_all = pkv_b.layers[li].values[0].detach().float().cpu().numpy()
            kb_s = np.stack([kvg_shift_rows(kvg, kb_all[kv], rope_theta, len_a) for kv in range(n_kv)], axis=0)
            k_dup[li] = torch.from_numpy(np.concatenate([k_a_raw[li], kb_s], axis=1)).unsqueeze(0)
            v_dup[li] = torch.from_numpy(np.concatenate([v_a_raw[li], vb_all], axis=1)).unsqueeze(0)
        pkv_d = build_composed_cache(model, attn_idxs, conv_idxs, k_dup, v_dup, conv_b)
        lg_d, _ = run_query_with_cache(model, attn_idxs, pkv_d, q_cont_ids)
        p_len_c = q_specs[0][2]
        tgt_c = q_cont_ids[0, p_len_c:]
        dup_nll = float(F.cross_entropy(lg_d[0, p_len_c - 1 : -1], tgt_c).item())
        ref_nll_c = float(F.cross_entropy(ref_logits_map["q_cont"][0, p_len_c - 1 : -1], tgt_c).item())
        dup_bos_diag = {
            "skip_b_prefix_used_in_main": skip_b,
            "duplicate_bos_q_cont_nll": round(dup_nll, 4),
            "oracle_q_cont_nll": round(ref_nll_c, 4),
            "delta_nll_vs_oracle": round(dup_nll - ref_nll_c, 4),
            "top1_all_pct": round(float((ref_logits_map["q_cont"][0].argmax(-1) == lg_d[0].argmax(-1)).float().mean().item() * 100.0), 2),
        }

    diagnostics = {
        "sink_zeroed_oracle_q_cont": _sink_mask_diagnostic(
            model, attn_idxs, conv_idxs, pkv_oracle, q_cont_ids, q_specs[0][2], ref_logits_map["q_cont"]
        ),
        "duplicate_bos_b_control": dup_bos_diag if dup_bos_diag is not None else {
            "status": "not_applicable_no_auto_bos",
            "skip_b_prefix": skip_b,
        },
        "clear_swa": {
            "sliding_window": sliding_win,
            "status": "not_applicable_full_attention_only" if sliding_win is None else "present",
        },
        "kv_invariant_lora": _kv_invariant_lora_diagnostic(model, attn_idxs, ids_a),
        "sha256_header_integrity": _sha256_cartridge_integrity_probe(
            model_id, k_a_raw[attn_idxs[0]], rope_theta, ROT_SEED
        ),
    }

    return {
        "model_id": model_id,
        "arch": {
            "total_layers": int(cfg.num_hidden_layers),
            "full_attn_layers": len(attn_idxs),
            "full_attn_idxs": attn_idxs,
            "conv_layers": len(conv_idxs),
            "conv_L_cache": int(getattr(cfg, "conv_L_cache", 0)) if conv_idxs else 0,
            "n_q": n_q,
            "n_kv": n_kv,
            "head_dim": hd,
            "rope_theta": rope_theta,
            "qk_norm": qk_norm,
            "k_proj_bias": k_bias,
            "auto_bos": auto_bos,
            "bos_token_id": tok.bos_token_id,
            "skip_b_prefix": skip_b,
            "sliding_window": sliding_win,
        },
        "tokens": {
            "doc_a": len_a,
            "doc_b_raw": len_b_raw,
            "doc_b_composed": len_b,
            "delta_pos": delta_pos,
            "queries": {qname: int(q_ids.shape[1]) for qname, q_ids, _, _ in q_specs},
        },
        "parity_gates": {
            "oracle_cache_vs_single_fwd_max_abs_err": cache_cont_parity_err,
            "shift_primal_roundtrip_max_abs_err": shift_primal_max_err,
            "shift_rot_roundtrip_max_abs_err": shift_rot_max_err,
            "dual_origin_3stream_oracle_parity_max_abs_err": lse_3stream_parity_err,
            "pre_rope_unwind_vs_hook_max_abs_err": unwind_err,
        },
        "conv_states_b_vs_oracle": conv_drift,
        "results": results,
        "diagnostics": diagnostics,
    }


# ---------------------------------------------------------------------------
# Part (b): Clean-Room Faithful Multipole Baselines + Real-KV Dyadic-KV
# ---------------------------------------------------------------------------
@dataclass
class CleanMultipoleArchive:
    block_size: int
    n_tokens: int
    k_mean: np.ndarray        # [n_blk, D]
    v_mean: np.ndarray        # [n_blk, D]
    k_radius: np.ndarray      # [n_blk] max ||k_j - k_mean||_2
    k_var: np.ndarray         # [n_blk] mean(||k_j - k_mean||_2^2) / D
    block_counts: np.ndarray  # [n_blk]


def build_clean_multipole_single_head(k: np.ndarray, v: np.ndarray, block_size: int) -> CleanMultipoleArchive:
    T, D = k.shape
    n_blk = (T + block_size - 1) // block_size
    k_mean = np.zeros((n_blk, D), dtype=np.float32)
    v_mean = np.zeros((n_blk, D), dtype=np.float32)
    k_radius = np.zeros((n_blk,), dtype=np.float32)
    k_var = np.zeros((n_blk,), dtype=np.float32)
    counts = np.zeros((n_blk,), dtype=np.int32)
    for bi in range(n_blk):
        s = bi * block_size
        e = min(T, s + block_size)
        counts[bi] = e - s
        kb = k[s:e].astype(np.float32)
        vb = v[s:e].astype(np.float32)
        mu_k = np.mean(kb, axis=0)
        mu_v = np.mean(vb, axis=0)
        diff = kb - mu_k[None, :]
        dist2 = np.sum(diff * diff, axis=-1)
        k_mean[bi] = mu_k
        v_mean[bi] = mu_v
        k_radius[bi] = float(np.sqrt(np.max(dist2)))
        k_var[bi] = float(np.mean(dist2) / float(D))
    return CleanMultipoleArchive(block_size, T, k_mean, v_mean, k_radius, k_var, counts)


def run_clean_multipole_mode(
    q_heads: np.ndarray,        # [gqa, D]
    k_avail: np.ndarray,        # [T_avail, D] float64
    v_avail: np.ndarray,        # [T_avail, D] float64
    arch: CleanMultipoleArchive,
    scale: float,
    top_blocks: int,
    recent_exact_blocks: int,
    mode: str,
    logits_full: np.ndarray,    # [gqa, T_avail] precomputed (qa @ k_av.T) * scale
    blk_true_max: np.ndarray,   # [gqa, n_blk]
    blk_true_lse: np.ndarray,   # [gqa, n_blk]
) -> tuple[np.ndarray, float, float, int, int, int]:
    """Faithful clean-room multipole routing & remainder LSE merge for one KV head group.

    Modes:
      - naive_1m:      score = mean_dots; rem = ln|B| + mean_dots
      - thermo_2m:     score = mean_dots + scale*||q||*r_B; rem = ln|B| + mean_dots + 0.5*scale^2*||q||^2*k_var
      - fe_2m_buggy:   score = mean_dots + 0.5*scale^2*||q||^2*k_var; rem = ln|B| + mean_dots (DROPS k_var!)
      - fe_2m_fixed:   score = mean_dots + 0.5*scale^2*||q||^2*k_var; rem = ln|B| + mean_dots + 0.5*scale^2*||q||^2*k_var
    """
    gqa, D = q_heads.shape
    T_avail = k_avail.shape[0]
    n_blk = arch.k_mean.shape[0]
    k_sel = min(n_blk, max(1, top_blocks))
    ln_cnt = np.log(arch.block_counts.astype(np.float64))
    out = np.zeros((gqa, D), dtype=np.float64)
    forced = set(range(max(0, n_blk - recent_exact_blocks), n_blk))
    forced_list = sorted(forced)
    k_mean64 = arch.k_mean.astype(np.float64)
    v_mean64 = arch.v_mean.astype(np.float64)
    k_rad64 = arch.k_radius.astype(np.float64)
    k_var64 = arch.k_var.astype(np.float64)
    q_norms = np.linalg.norm(q_heads, axis=-1)
    mean_dots_all = (q_heads @ k_mean64.T) * scale  # [gqa, n_blk]
    bs = arch.block_size
    sum_disc_frac = 0.0
    sum_tot_frac = 0.0
    rem_over_max = 0
    rem_over_lse = 0
    rem_checks = 0

    for h in range(gqa):
        q_norm = float(q_norms[h])
        mean_dots = mean_dots_all[h]

        if mode == "naive_1m":
            scores = mean_dots
        elif mode == "thermo_2m":
            scores = mean_dots + (scale * q_norm) * k_rad64
        elif mode in ("fe_2m_buggy", "fe_2m_fixed"):
            scores = mean_dots + 0.5 * (scale * scale) * (q_norm * q_norm) * k_var64
        else:
            raise ValueError(mode)

        order = np.argsort(-scores, kind="mergesort")
        chosen = list(forced_list)
        chosen_set = set(forced_list)
        for bi in order.tolist():
            if len(chosen) >= k_sel:
                break
            if bi not in chosen_set:
                chosen.append(bi)
                chosen_set.add(bi)

        tok_slices = []
        for bi in sorted(chosen_set):
            s = bi * bs
            e = min(T_avail, s + bs)
            tok_slices.append(np.arange(s, e, dtype=np.int64))
        idx_arr = np.concatenate(tok_slices)
        logits_ex = logits_full[h, idx_arr]
        m_ex = float(np.max(logits_ex))
        w_ex = np.exp(logits_ex - m_ex)
        z_ex = float(np.sum(w_ex))
        lse_ex = m_ex + math.log(max(1e-300, z_ex))
        o_ex = (w_ex @ v_avail[idx_arr]) / max(1e-300, z_ex)

        rem_blks = [bi for bi in range(n_blk) if bi not in chosen_set]
        sum_disc_frac += len(idx_arr) / float(T_avail)
        sum_tot_frac += (len(idx_arr) + len(rem_blks)) / float(T_avail)

        if rem_blks:
            rb = np.asarray(rem_blks, dtype=np.int64)
            if mode in ("thermo_2m", "fe_2m_fixed"):
                f_rem_no_ln = mean_dots[rb] + 0.5 * (scale * scale) * (q_norm * q_norm) * k_var64[rb]
            else:
                # naive_1m and fe_2m_buggy both drop 2nd-moment variance in rem_blks
                f_rem_no_ln = mean_dots[rb]
            f_rem = ln_cnt[rb] + f_rem_no_ln

            rem_checks += len(rem_blks)
            rem_over_max += int(np.sum(f_rem_no_ln > blk_true_max[h, rb] + 1e-9))
            rem_over_lse += int(np.sum(f_rem > blk_true_lse[h, rb] + 1e-9))

            m_r = float(np.max(f_rem))
            w_r = np.exp(f_rem - m_r)
            z_r = float(np.sum(w_r))
            lse_r = m_r + math.log(max(1e-300, z_r))
            o_r = (w_r @ v_mean64[rb]) / max(1e-300, z_r)

            m_tot = max(lse_ex, lse_r)
            ae = math.exp(lse_ex - m_tot)
            ar = math.exp(lse_r - m_tot)
            out[h] = (ae * o_ex + ar * o_r) / (ae + ar)
        else:
            out[h] = o_ex

    return out, sum_disc_frac / gqa, sum_tot_frac / gqa, rem_checks, rem_over_max, rem_over_lse


def _capture_full_qkv(model, attn_idxs: list[int], ids: torch.Tensor) -> dict[int, dict[str, np.ndarray]]:
    """Capture exact post-RoPE Q, K and V for every full-attn layer."""
    t_len = int(ids.shape[1])
    pos = torch.arange(t_len).unsqueeze(0)
    dummy = torch.zeros((1, t_len, model.config.hidden_size), dtype=torch.float32)
    cos, sin = model.model.rotary_emb(dummy, pos)
    cos_b = cos.float().unsqueeze(1)
    sin_b = sin.float().unsqueeze(1)

    cap: dict[int, dict[str, np.ndarray]] = {}
    hooks = []
    for li in attn_idxs:
        mod = model.model.layers[li].self_attn
        def make_h(layer_i: int):
            def hook(m, args, kwargs):
                h = kwargs.get("hidden_states", args[0] if args else None).detach().float()
                bsz, tlen, _ = h.shape
                nq = int(m.config.num_attention_heads)
                nkv = int(m.config.num_key_value_heads)
                hd = int(m.head_dim)
                q = m.q_proj(h).view(bsz, tlen, nq, hd).transpose(1, 2)
                k = m.k_proj(h).view(bsz, tlen, nkv, hd).transpose(1, 2)
                v = m.v_proj(h).view(bsz, tlen, nkv, hd).transpose(1, 2)
                q, k = _qk_norm_mod(m, q, k)
                qr = _apply_rope_split_half(q, cos_b[:, :, :tlen, :], sin_b[:, :, :tlen, :])
                kr = _apply_rope_split_half(k, cos_b[:, :, :tlen, :], sin_b[:, :, :tlen, :])
                cap[layer_i] = {
                    "q_post": qr[0].cpu().numpy(),  # [n_q, T, hd]
                    "k_post": kr[0].cpu().numpy(),  # [n_kv, T, hd]
                    "v": v[0].cpu().numpy(),        # [n_kv, T, hd]
                }
            return hook
        hooks.append(mod.register_forward_pre_hook(make_h(li), with_kwargs=True))
    with torch.no_grad():
        _ = model(ids, use_cache=False)
    for hh in hooks:
        hh.remove()
    return cap


def _merge_dkv_accum(dst: dict[str, Any], a: DkvEvalAccum) -> None:
    for field in (
        "sum_rel_l2", "sum_cos", "sum_discrete_frac", "sum_total_entries_frac",
        "sum_sigma_s", "n_head_queries", "n_res_head_pairs", "n_sigma_gt_tau_c",
        "gates_active", "gates_blocked", "block_ub_checks", "block_ub_viol",
        "bucket_ub_checks", "bucket_ub_viol", "false_cert_vs_ub", "mgf_over_ub",
        "mgf_over_true_max", "mgf_over_true_lse", "nonfinite_count",
    ):
        dst[field] += getattr(a, field)
    dst["max_rel_l2"] = max(dst["max_rel_l2"], a.max_rel_l2)
    dst["min_cos"] = min(dst["min_cos"], a.min_cos)
    dst["max_abs_err"] = max(dst["max_abs_err"], a.max_abs_err)
    dst["max_delta_b"] = max(dst["max_delta_b"], a.max_delta_b)


def _new_dkv_dict() -> dict[str, Any]:
    return {
        "sum_rel_l2": 0.0, "max_rel_l2": 0.0, "sum_cos": 0.0, "min_cos": 1.0,
        "max_abs_err": 0.0, "sum_discrete_frac": 0.0, "sum_total_entries_frac": 0.0,
        "max_delta_b": 0.0, "sum_sigma_s": 0.0, "n_head_queries": 0,
        "n_res_head_pairs": 0, "n_sigma_gt_tau_c": 0, "gates_active": 0,
        "gates_blocked": 0, "block_ub_checks": 0, "block_ub_viol": 0,
        "bucket_ub_checks": 0, "bucket_ub_viol": 0, "false_cert_vs_ub": 0,
        "mgf_over_ub": 0, "mgf_over_true_max": 0, "mgf_over_true_lse": 0,
        "nonfinite_count": 0,
    }


def _finalize_dkv_dict(label: str, d: dict[str, Any], rl2_list: list[float]) -> dict[str, Any]:
    nq = max(1, int(d["n_head_queries"]))
    ng = int(d["gates_active"] + d["gates_blocked"])
    nr = max(1, int(d["n_res_head_pairs"]))
    finite_rl2 = [x for x in rl2_list if math.isfinite(x)]
    p95 = float(np.percentile(finite_rl2, 95)) if finite_rl2 else float("nan")
    return {
        "method": label,
        "n_head_queries": int(d["n_head_queries"]),
        "mean_rel_l2": round(d["sum_rel_l2"] / nq, 6),
        "p95_rel_l2": round(p95, 6),
        "max_rel_l2": round(d["max_rel_l2"], 6),
        "mean_cos": round(d["sum_cos"] / nq, 6),
        "min_cos": round(d["min_cos"], 6),
        "max_abs_err": round(d["max_abs_err"], 6),
        "discrete_retention_ratio": round(d["sum_discrete_frac"] / nq, 5),
        "total_entries_ratio": round(d["sum_total_entries_frac"] / nq, 5),
        "gates_active": int(d["gates_active"]),
        "gates_blocked": int(d["gates_blocked"]),
        "certified_frac": round(d["gates_active"] / ng, 5) if ng > 0 else None,
        "mean_sigma_s_res": round(d["sum_sigma_s"] / nr, 5),
        "frac_sigma_s_gt_tau_c": round(d["n_sigma_gt_tau_c"] / nr, 5),
        "max_delta_b": round(d["max_delta_b"], 5),
        "block_ub_checks": int(d["block_ub_checks"]),
        "block_ub_viol": int(d["block_ub_viol"]),
        "bucket_ub_checks": int(d["bucket_ub_checks"]),
        "bucket_ub_viol": int(d["bucket_ub_viol"]),
        "false_cert_vs_ub": int(d["false_cert_vs_ub"]),
        "mgf_over_ub": int(d["mgf_over_ub"]),
        "mgf_over_true_max": int(d["mgf_over_true_max"]),
        "mgf_over_true_lse": int(d["mgf_over_true_lse"]),
        "nonfinite_count": int(d["nonfinite_count"]),
    }


def eval_part_b_model(dkv: ctypes.CDLL, model, tok, model_id: str) -> dict[str, Any]:
    cfg = model.config
    rope_theta = get_rope_theta(cfg)
    attn_idxs = get_attn_indices(model)
    n_q = int(cfg.num_attention_heads)
    n_kv = int(cfg.num_key_value_heads)
    gqa = n_q // n_kv
    hd = int(model.model.layers[attn_idxs[0]].self_attn.head_dim)
    scale = 1.0 / math.sqrt(float(hd))

    S = 4
    B = 16
    W_B = 4
    k_blk = 4
    target_len = 512
    tau_c = math.sqrt(2.0 * math.log(float(B)))

    ids = tok(PART_B_TEXT, return_tensors="pt")["input_ids"]
    if ids.shape[1] < target_len:
        # Repeat cleanly to reach target_len without network access
        reps = (target_len // int(ids.shape[1])) + 2
        ids = ids.repeat(1, reps)
    ids = ids[:, :target_len]
    T = int(ids.shape[1])

    # Check rope_theta formula vs model rotary_emb.inv_freq
    inv_freq = model.model.rotary_emb.inv_freq.detach().double().cpu().numpy()
    expected_inv = np.power(rope_theta, -2.0 * np.arange(hd // 2, dtype=np.float64) / float(hd))
    inv_freq_max_diff = float(np.max(np.abs(inv_freq - expected_inv)))

    # Capture real post-RoPE Q, K, V across ALL full-attn layers
    cap = _capture_full_qkv(model, attn_idxs, ids)

    # Mandatory pre-eviction gate: t < S + W_B * B => b_t == 0 (zero eviction!)
    # Record BOTH exact FP64 SDPA parity (strict < 1e-5 gate) and FP32 SDPA parity
    # (reporting PyTorch FP32 SDPA vs FP64 dot-product rounding explicitly).
    T_pre = min(T, S + W_B * B)
    pre_max_err_fp32 = 0.0
    pre_max_err_fp64 = 0.0
    pre_sdpa_fp32_vs_fp64 = 0.0
    pre_checks = 0
    for li in attn_idxs:
        d_ly = cap[li]
        for kv in range(n_kv):
            k_sh = d_ly["k_post"][kv, :T_pre]              # [T_pre, hd] split-half
            v_h = d_ly["v"][kv, :T_pre]                    # [T_pre, hd]
            q_sh = d_ly["q_post"][kv * gqa : (kv + 1) * gqa, :T_pre].transpose(1, 0, 2)  # [T_pre, gqa, hd]

            k_il, k_ptr = _c_f32(_split_half_to_interleaved(k_sh))
            v_c, v_ptr = _c_f32(v_h)
            q_il, q_ptr = _c_f32(_split_half_to_interleaved(q_sh))
            out_il = np.empty_like(q_il)

            rc = dkv.dkv_pre_eviction_check(
                k_ptr, v_ptr, q_ptr, T_pre, gqa, hd, S, B, W_B, k_blk,
                float(rope_theta), out_il.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            if rc != 0:
                raise RuntimeError(f"dkv_pre_eviction_check failed rc={rc}")
            # RoPE acts only on Q and K; V stays in original layout so out_y is already in original V order.
            out_sh = out_il.transpose(1, 0, 2)  # [gqa, T_pre, hd]

            qt = torch.from_numpy(d_ly["q_post"][kv * gqa : (kv + 1) * gqa, :T_pre]).unsqueeze(0)
            kt = torch.from_numpy(k_sh[None, None]).expand(1, gqa, T_pre, hd)
            vt = torch.from_numpy(v_h[None, None]).expand(1, gqa, T_pre, hd)
            ref_sdpa32 = F.scaled_dot_product_attention(qt, kt, vt, is_causal=True, scale=scale)[0].numpy()
            ref_sdpa64 = F.scaled_dot_product_attention(
                qt.double(), kt.double(), vt.double(), is_causal=True, scale=scale
            )[0].numpy()

            e32 = float(np.max(np.abs(out_sh - ref_sdpa32)))
            e64 = float(np.max(np.abs(out_sh - ref_sdpa64)))
            esdpa = float(np.max(np.abs(ref_sdpa32 - ref_sdpa64)))
            if e32 > pre_max_err_fp32:
                pre_max_err_fp32 = e32
            if e64 > pre_max_err_fp64:
                pre_max_err_fp64 = e64
            if esdpa > pre_sdpa_fp32_vs_fp64:
                pre_sdpa_fp32_vs_fp64 = esdpa
            pre_checks += 1

    if pre_max_err_fp64 >= PRE_EVICTION_GATE_TOL or pre_max_err_fp32 >= 1e-4:
        raise RuntimeError(
            f"MANDATORY PRE-EVICTION GATE FAILED on {model_id}: "
            f"c_vs_fp64={pre_max_err_fp64} c_vs_fp32={pre_max_err_fp32} "
            f"fp32_vs_fp64={pre_sdpa_fp32_vs_fp64}"
        )

    # Evaluation query timesteps (tail, well past eviction boundary S+W_B*B=68)
    q_times = np.linspace(384, T - 1, 16, dtype=np.uint32)
    n_eval = int(len(q_times))
    q_times_c = (ctypes.c_uint32 * n_eval)(*q_times.tolist())
    alphas = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
    n_alpha = len(alphas)
    alphas_c = (ctypes.c_double * n_alpha)(*alphas)

    # Measure isotropic query norm tau = ||q|| / sqrt(d) across all real eval queries
    iso_taus = []
    for li in attn_idxs:
        qp = cap[li]["q_post"][:, q_times, :]  # [n_q, n_eval, hd]
        iso_taus.append(np.linalg.norm(qp.astype(np.float64), axis=-1) / math.sqrt(float(hd)))
    iso_tau_arr = np.concatenate([x.ravel() for x in iso_taus])

    # Run all 8 core/xeno_dyadic_kv.h conditions across ALL 48 KV heads & all alphas in one C pass per config
    dkv_cfgs = [
        ("dkv_certified_q0",   2, 0),
        ("dkv_rem_cert_q0",    3, 0),
        ("dkv_gate_off_q0",    0, 0),
        ("dkv_gate_always_q0", 1, 0),
        ("dkv_certified_q1",   2, 1),
        ("dkv_rem_cert_q1",    3, 1),
        ("dkv_gate_off_q1",    0, 1),
        ("dkv_gate_always_q1", 1, 1),
    ]
    dkv_main_acc = {lbl: _new_dkv_dict() for lbl, _, _ in dkv_cfgs}
    dkv_main_rl2: dict[str, list[float]] = {lbl: [] for lbl, _, _ in dkv_cfgs}
    dkv_sweep_acc = {
        lbl: [_new_dkv_dict() for _ in range(n_alpha)]
        for lbl, _, uq in dkv_cfgs if uq == 0
    }
    dkv_sweep_rl2: dict[str, list[list[float]]] = {
        lbl: [[] for _ in range(n_alpha)]
        for lbl, _, uq in dkv_cfgs if uq == 0
    }

    alpha1_idx = alphas.index(1.0)
    per_q_buf = np.empty((n_alpha * n_eval * gqa,), dtype=np.float64)
    acc_arr = (DkvEvalAccum * n_alpha)()
    ratio_cap = len(attn_idxs) * n_kv * n_eval * gqa * 16
    ratio_buf = np.empty((ratio_cap,), dtype=np.float64)
    ratio_ptr = ratio_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    ub_ratios_n = ctypes.c_uint64(0)

    t_c0 = time.perf_counter()
    for li in attn_idxs:
        d_ly = cap[li]
        for kv in range(n_kv):
            k_il, k_ptr = _c_f32(_split_half_to_interleaved(d_ly["k_post"][kv]))
            v_c, v_ptr = _c_f32(d_ly["v"][kv])
            q_sh = d_ly["q_post"][kv * gqa : (kv + 1) * gqa].transpose(1, 0, 2)  # [T, gqa, hd]
            q_il, q_ptr = _c_f32(_split_half_to_interleaved(q_sh))

            for lbl, gmode, uq in dkv_cfgs:
                use_rb = (lbl == "dkv_certified_q0")
                rc = dkv.dkv_eval_head(
                    k_ptr, v_ptr, q_ptr, T, gqa, hd, S, B, W_B, k_blk,
                    float(rope_theta), uq, gmode, 3, 4,
                    q_times_c, n_eval, alphas_c, n_alpha, float(tau_c),
                    acc_arr,
                    per_q_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    alpha1_idx,
                    ratio_ptr if use_rb else None,
                    ratio_cap if use_rb else 0,
                    ctypes.byref(ub_ratios_n) if use_rb else None,
                )
                if rc != 0:
                    raise RuntimeError(f"dkv_eval_head failed rc={rc} ({lbl})")
                _merge_dkv_accum(dkv_main_acc[lbl], acc_arr[alpha1_idx])
                s0 = alpha1_idx * n_eval * gqa
                dkv_main_rl2[lbl].extend(per_q_buf[s0 : s0 + n_eval * gqa].tolist())
                if uq == 0:
                    for ai in range(n_alpha):
                        _merge_dkv_accum(dkv_sweep_acc[lbl][ai], acc_arr[ai])
                        sa = ai * n_eval * gqa
                        dkv_sweep_rl2[lbl][ai].extend(per_q_buf[sa : sa + n_eval * gqa].tolist())
    assert int(ub_ratios_n.value) < ratio_cap, f"ub_ratios buffer saturated ({ub_ratios_n.value}/{ratio_cap})"
    ratios_arr = ratio_buf[: int(ub_ratios_n.value)]
    assert len(ratios_arr) > 0, "no residual bucket ratios collected"
    ub_ratio_median = float(np.median(ratios_arr))
    print(
        f"  [{model_id}] C99 xeno_dyadic_kv pass: {time.perf_counter() - t_c0:.2f}s "
        f"| bucket_ub_aabb_vs_so2_median_ratio={ub_ratio_median:.6f} (n={len(ratios_arr)})",
        flush=True,
    )

    # Clean-room faithful multipole baselines across ALL 48 KV heads (same q_times, same alphas)
    t_mp0 = time.perf_counter()
    mp_modes = ["naive_1m", "thermo_2m", "fe_2m_buggy", "fe_2m_fixed"]
    def _new_mp():
        return {
            "rl2": [], "cos": [], "max_ae": 0.0, "disc_frac": 0.0, "tot_frac": 0.0,
            "n_hq": 0, "rem_checks": 0, "rem_over_max": 0, "rem_over_lse": 0, "nonfinite": 0,
        }
    mp_main = {m: _new_mp() for m in mp_modes}
    mp_sweep = {m: [_new_mp() for _ in range(n_alpha)] for m in mp_modes}
    mp_top_blocks = W_B + k_blk  # Matches expanded block count (8 blocks * 16 = 128 toks vs dkv 4+64+64=132)

    for li in attn_idxs:
        d_ly = cap[li]
        for kv in range(n_kv):
            k_full = d_ly["k_post"][kv]
            v_full = d_ly["v"][kv]
            k_full64 = k_full.astype(np.float64)
            v_full64 = v_full.astype(np.float64)
            q_grp = d_ly["q_post"][kv * gqa : (kv + 1) * gqa]  # [gqa, T, hd]
            for t_u32 in q_times:
                t = int(t_u32)
                t1 = t + 1
                k_av64 = k_full64[:t1]
                v_av64 = v_full64[:t1]
                arch = build_clean_multipole_single_head(k_full[:t1], v_full[:t1], B)
                n_blk = arch.k_mean.shape[0]
                q_t = q_grp[:, t, :].astype(np.float64)
                base_logits = (q_t @ k_av64.T) * scale  # [gqa, t1]
                for ai, alpha in enumerate(alphas):
                    qa = q_t * alpha
                    logits = base_logits * alpha
                    lm = np.max(logits, axis=-1, keepdims=True)
                    ww = np.exp(logits - lm)
                    y_ex = (ww / np.sum(ww, axis=-1, keepdims=True)) @ v_av64
                    ref_norms = np.maximum(np.linalg.norm(y_ex, axis=-1), 1e-12)

                    blk_true_max = np.empty((gqa, n_blk), dtype=np.float64)
                    blk_true_lse = np.empty((gqa, n_blk), dtype=np.float64)
                    for bi in range(n_blk):
                        s = bi * B
                        e = min(t1, s + B)
                        lg_b = logits[:, s:e]
                        bm = np.max(lg_b, axis=-1)
                        blk_true_max[:, bi] = bm
                        blk_true_lse[:, bi] = bm + np.log(np.sum(np.exp(lg_b - bm[:, None]), axis=-1))

                    for m in mp_modes:
                        y_mp, df, tf, rc_n, ro_m, ro_l = run_clean_multipole_mode(
                            qa, k_av64, v_av64, arch, scale,
                            top_blocks=mp_top_blocks, recent_exact_blocks=W_B, mode=m,
                            logits_full=logits, blk_true_max=blk_true_max, blk_true_lse=blk_true_lse,
                        )
                        st_list = [mp_sweep[m][ai]]
                        if ai == alpha1_idx:
                            st_list.append(mp_main[m])
                        for st in st_list:
                            st["rem_checks"] += rc_n
                            st["rem_over_max"] += ro_m
                            st["rem_over_lse"] += ro_l
                            st["disc_frac"] += df * gqa
                            st["tot_frac"] += tf * gqa
                            st["n_hq"] += gqa
                            for h in range(gqa):
                                if not np.all(np.isfinite(y_mp[h])):
                                    st["nonfinite"] += 1
                                    continue
                                diff = y_mp[h] - y_ex[h]
                                err = float(np.linalg.norm(diff))
                                st["rl2"].append(err / float(ref_norms[h]))
                                st["cos"].append(_cos_sim(y_mp[h], y_ex[h]))
                                mae_h = float(np.max(np.abs(diff)))
                                if mae_h > st["max_ae"]:
                                    st["max_ae"] = mae_h
    print(f"  [{model_id}] clean-room multipole pass: {time.perf_counter() - t_mp0:.2f}s", flush=True)

    def _fin_mp(label: str, st: dict[str, Any]) -> dict[str, Any]:
        nq = max(1, st["n_hq"])
        rl2 = st["rl2"]
        cs = st["cos"]
        return {
            "method": label,
            "n_head_queries": st["n_hq"],
            "mean_rel_l2": round(float(np.mean(rl2)), 6) if rl2 else None,
            "p95_rel_l2": round(float(np.percentile(rl2, 95)), 6) if rl2 else None,
            "max_rel_l2": round(float(np.max(rl2)), 6) if rl2 else None,
            "mean_cos": round(float(np.mean(cs)), 6) if cs else None,
            "min_cos": round(float(np.min(cs)), 6) if cs else None,
            "max_abs_err": round(st["max_ae"], 6),
            "discrete_retention_ratio": round(st["disc_frac"] / nq, 5),
            "total_entries_ratio": round(st["tot_frac"] / nq, 5),
            "rem_block_checks": st["rem_checks"],
            "rem_over_true_max": st["rem_over_max"],
            "rem_over_true_lse": st["rem_over_lse"],
            "nonfinite_count": st["nonfinite"],
        }

    main_table = [_finalize_dkv_dict(lbl, dkv_main_acc[lbl], dkv_main_rl2[lbl]) for lbl, _, _ in dkv_cfgs]
    main_table.extend([_fin_mp(f"mp_{m}", mp_main[m]) for m in mp_modes])

    rem_sweep = []
    for ai, alpha in enumerate(alphas):
        row: dict[str, Any] = {
            "q_alpha": alpha,
            "mean_iso_tau_q": round(float(np.mean(iso_tau_arr * alpha)), 4),
            "p95_iso_tau_q": round(float(np.percentile(iso_tau_arr * alpha, 95)), 4),
            "frac_iso_tau_gt_tau_c": round(float(np.mean((iso_tau_arr * alpha) > tau_c)), 5),
            "methods": {},
        }
        for lbl in ("dkv_certified_q0", "dkv_rem_cert_q0", "dkv_gate_off_q0", "dkv_gate_always_q0"):
            fin = _finalize_dkv_dict(lbl, dkv_sweep_acc[lbl][ai], dkv_sweep_rl2[lbl][ai])
            row["methods"][lbl] = {
                "mean_rel_l2": fin["mean_rel_l2"],
                "max_rel_l2": fin["max_rel_l2"],
                "mean_cos": fin["mean_cos"],
                "certified_frac": fin["certified_frac"],
                "gates_blocked": fin["gates_blocked"],
                "mean_sigma_s_res": fin["mean_sigma_s_res"],
                "frac_sigma_s_gt_tau_c": fin["frac_sigma_s_gt_tau_c"],
                "false_cert_vs_ub": fin["false_cert_vs_ub"],
                "mgf_over_ub": fin["mgf_over_ub"],
                "mgf_over_true_lse": fin["mgf_over_true_lse"],
                "nonfinite_count": fin["nonfinite_count"],
            }
        for m in ("thermo_2m", "fe_2m_buggy", "fe_2m_fixed"):
            fin = _fin_mp(f"mp_{m}", mp_sweep[m][ai])
            row["methods"][f"mp_{m}"] = {
                "mean_rel_l2": fin["mean_rel_l2"],
                "max_rel_l2": fin["max_rel_l2"],
                "mean_cos": fin["mean_cos"],
                "rem_over_true_max": fin["rem_over_true_max"],
                "rem_over_true_lse": fin["rem_over_true_lse"],
                "nonfinite_count": fin["nonfinite_count"],
            }
        rem_sweep.append(row)

    return {
        "model_id": model_id,
        "config": {
            "seq_len": T,
            "n_full_attn_layers": len(attn_idxs),
            "n_kv_heads_per_layer": n_kv,
            "total_kv_heads_eval": len(attn_idxs) * n_kv,
            "gqa_ratio": gqa,
            "head_dim": hd,
            "rope_theta": rope_theta,
            "inv_freq_max_diff_vs_formula": inv_freq_max_diff,
            "S": S,
            "B": B,
            "W_B": W_B,
            "k_blocks": k_blk,
            "quant_bits_kv": 3,
            "quant_bits_desc": 4,
            "multipole_top_blocks": mp_top_blocks,
            "multipole_recent_exact_blocks": W_B,
            "multipole_sink_tokens": 0,
            "n_eval_timesteps": n_eval,
            "eval_t_range": [int(q_times[0]), int(q_times[-1])],
            "tau_c_rem_B16": round(tau_c, 6),
        },
        "pre_eviction_gate": {
            "T_pre": T_pre,
            "checks": pre_checks,
            "tol_fp64": PRE_EVICTION_GATE_TOL,
            "tol_fp32_sanity": 1e-4,
            "max_abs_err_vs_fp64_sdpa": pre_max_err_fp64,
            "max_abs_err_vs_fp32_sdpa": pre_max_err_fp32,
            "fp32_sdpa_vs_fp64_sdpa_max_abs_err": pre_sdpa_fp32_vs_fp64,
            "passed_vs_fp64_1e5": bool(pre_max_err_fp64 < PRE_EVICTION_GATE_TOL),
            "passed_vs_fp32_1e5": bool(pre_max_err_fp32 < PRE_EVICTION_GATE_TOL),
            "passed": bool(pre_max_err_fp64 < PRE_EVICTION_GATE_TOL and pre_max_err_fp32 < 1e-4),
            "note": (
                "xeno_dyadic_kv.h computes attention in FP64 internally and casts output to FP32; "
                "any >1e-5 delta vs FP32 SDPA tracks PyTorch FP32 SDPA vs FP64 dot-product rounding."
            ),
        },
        "real_query_tau_stats": {
            "iso_tau_mean": round(float(np.mean(iso_tau_arr)), 5),
            "iso_tau_p95": round(float(np.percentile(iso_tau_arr, 95)), 5),
            "iso_tau_max": round(float(np.max(iso_tau_arr)), 5),
            "frac_iso_tau_gt_tau_c": round(float(np.mean(iso_tau_arr > tau_c)), 5),
        },
        "bucket_ub_aabb_vs_so2_median_ratio": round(ub_ratio_median, 6),
        "bucket_ub_aabb_vs_so2_stats": {
            "n_residual_bucket_checks": int(len(ratios_arr)),
            "median_ratio": round(ub_ratio_median, 6),
            "mean_ratio": round(float(np.mean(ratios_arr)), 6),
            "p10_ratio": round(float(np.percentile(ratios_arr, 10)), 6),
            "p90_ratio": round(float(np.percentile(ratios_arr, 90)), 6),
            "min_ratio": round(float(np.min(ratios_arr)), 6),
            "max_ratio": round(float(np.max(ratios_arr)), 6),
            "frac_strictly_tighter_1e6": round(float(np.mean(ratios_arr < (1.0 - 1e-6))), 6),
        },
        "results": main_table,
        "rem_stress_sweep": rem_sweep,
    }


def main() -> None:
    t0 = time.perf_counter()
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    import numpy as _np
    import torch as _torch
    import transformers as _tf

    gcc_ver = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0].strip()
    git_sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, text=True).strip()

    td = Path(tempfile.mkdtemp(prefix="xeno_cart_dkv_"))
    part_a_models = []
    part_b_models = []
    try:
        kvg, dkv = compile_c_libs(td)
        q3_sizeof = int(kvg.kvg_q3_block_sizeof())

        for model_id in MODEL_IDS:
            tm = time.perf_counter()
            print(f"\n=== Loading {model_id} (local_files_only=True, FP32 CPU) ===", flush=True)
            tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
            model = AutoModelForCausalLM.from_pretrained(
                model_id, local_files_only=True, dtype=torch.float32
            )
            model.eval()

            ta = time.perf_counter()
            print(f"[{model_id}] Running Part (a): Cartridge Compose...", flush=True)
            pa = eval_part_a_model(kvg, model, tok, model_id)
            part_a_models.append(pa)
            print(f"[{model_id}] Part (a) done in {time.perf_counter() - ta:.2f}s", flush=True)

            tb = time.perf_counter()
            print(f"[{model_id}] Running Part (b): Real-KV Dyadic-KV vs Multipole...", flush=True)
            pb = eval_part_b_model(dkv, model, tok, model_id)
            part_b_models.append(pb)
            print(f"[{model_id}] Part (b) done in {time.perf_counter() - tb:.2f}s (total {time.perf_counter() - tm:.2f}s)", flush=True)

            del model
    finally:
        # On Windows, loaded DLLs remain locked until exit; ignore cleanup errors.
        shutil.rmtree(td, ignore_errors=True)

    wall_s = round(time.perf_counter() - t0, 2)
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    # Honest data-driven verdict & caveats
    pre_all_pass = all(m["pre_eviction_gate"]["passed"] for m in part_b_models)
    blk_viol = sum(r["block_ub_viol"] for m in part_b_models for r in m["results"] if "block_ub_viol" in r)
    bkt_viol = sum(r["bucket_ub_viol"] for m in part_b_models for r in m["results"] if "bucket_ub_viol" in r)
    false_cert = sum(
        r["false_cert_vs_ub"]
        for m in part_b_models
        for r in m["results"]
        if r["method"].startswith("dkv_certified") or r["method"].startswith("dkv_rem_cert")
    )
    false_cert_sweep = sum(
        sw["methods"][lbl]["false_cert_vs_ub"]
        for m in part_b_models
        for sw in m["rem_stress_sweep"]
        for lbl in ("dkv_certified_q0", "dkv_rem_cert_q0")
    )
    rem_cert_false_cert = sum(
        r["false_cert_vs_ub"]
        for m in part_b_models
        for r in m["results"]
        if r["method"].startswith("dkv_rem_cert")
    )
    rem_cert_false_cert_sweep = sum(
        sw["methods"]["dkv_rem_cert_q0"]["false_cert_vs_ub"]
        for m in part_b_models
        for sw in m["rem_stress_sweep"]
    )
    ratio_by_model = {
        m["model_id"]: m["bucket_ub_aabb_vs_so2_median_ratio"]
        for m in part_b_models
    }
    # Check honestly whether dkv_gate_off still achieves lowest mean_rel_l2 on each model (q0)
    gate_off_leads_mean_rel_l2_q0 = {}
    for m in part_b_models:
        by_m = {r["method"]: r for r in m["results"]}
        gate_off_leads_mean_rel_l2_q0[m["model_id"]] = bool(
            by_m["dkv_gate_off_q0"]["mean_rel_l2"] <= by_m["dkv_rem_cert_q0"]["mean_rel_l2"]
            and by_m["dkv_gate_off_q0"]["mean_rel_l2"] <= by_m["dkv_certified_q0"]["mean_rel_l2"]
        )
    mp_bug_over_total = sum(
        r["rem_over_true_lse"] for m in part_b_models for r in m["results"] if r["method"] == "mp_fe_2m_buggy"
    )
    mp_fix_over_total = sum(
        r["rem_over_true_lse"] for m in part_b_models for r in m["results"] if r["method"] == "mp_fe_2m_fixed"
    )

    receipt = {
        "schema": "xeno.cartridge_dyadic_real.v1",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_base_sha": git_sha,
        "script_path": "benchmarks/bench_cartridge_and_dyadic_real.py",
        "script_sha256": script_sha,
        "headers": ["core/xeno_kv_gauge.h", "core/xeno_dyadic_kv.h"],
        "q3_gauss_block_sizeof_bytes": q3_sizeof,
        "environment": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "torch": _torch.__version__,
            "transformers": _tf.__version__,
            "numpy": _np.__version__,
            "gcc": gcc_ver,
            "device": "cpu_fp32",
            "local_files_only": True,
        },
        "seed": SEED,
        "rot_block": ROT_BLOCK,
        "rot_seed": hex(ROT_SEED),
        "wall_s": wall_s,
        "methodology_notes": {
            "part_a_quantizers": {
                "q4": "XENO_KV_CODEC_Q4_SPEAR (4.25 bpe, G=64, absmax FP16 scale)",
                "q3": "XENO_KV_CODEC_Q3_GAUSS (3.25 bpe, G=64, 26 B XenoKvQ3Block, 8-level Lloyd-Max)",
                "q2h8": "XENO_KV_CODEC_Q2_H8 (2.25 bpe, G=64, H8 8-dim lattice via xeno_e8_codec.h)",
            },
            "part_a_conditions": {
                "gauge_shift_rot_*": (
                    "Post-RoPE Block-64 Rademacher+FWHT (NO mu centering) -> quantize in rotated domain "
                    "-> shift B in rotated domain via xeno_kv_shift_rope_prefix_rot_f32 -> inverse rotate."
                ),
                "pre_mu_shifted_*": (
                    "Unwind to pre-RoPE -> subtract cartridge-local mu_K_pre (gauge-invariant across delta_pos) "
                    "-> Block-64 Rademacher+FWHT -> quantize -> restore mu_K_pre -> apply RoPE to target positions. "
                    "V uses cartridge-local mu_V restored per cartridge (zero leakage)."
                ),
                "dual_origin_parallel": (
                    "No RoPE shift on B's keys; 3-stream exact LSE merge with q_A=R(L_A+t_q)q_0 on A, "
                    "q_B=R(L_B_raw+t_q)q_0 on B (exact rel dist), q_Q=R(t_q)q_0 causal on Q (exact rel dist). "
                    "Stream A rel dist is short by L_B relative to fresh_prefill_oracle."
                ),
            },
            "part_b_rope_and_baselines": {
                "rope_layout_permutation": (
                    "Exact orthogonal split-half (NeoX) <-> interleaved (GPT-J) permutation with cfg.rope_base=1e6."
                ),
                "dyadic_kv_vs_multipole_structural_diff": (
                    "xeno_dyadic_kv.h operates in pre-RoPE derotated space with S=4 pinned sinks, compacted "
                    "positions p_tilde_t, Pi_B AABB+SO(2) block bounds, and anisotropic variance + certified "
                    "cumulant gate. Clean-room multipole baselines operate in post-RoPE space with sink=0, "
                    "top_blocks=W_B+k=8, recent_exact_blocks=W_B=4, and isotropic block variance k_var. "
                    "fe_2m_buggy reproduces the exact multipole.py defect dropping k_var inside rem_blks."
                ),
            },
        },
        "part_a_cartridge_compose": part_a_models,
        "part_b_dyadic_vs_multipole": part_b_models,
        "verdict": {
            "pre_eviction_parity_passed_all_models": pre_all_pass,
            "dyadic_block_ub_violations_total": blk_viol,
            "dyadic_bucket_ub_violations_total": bkt_viol,
            "dyadic_false_cert_vs_ub_main": false_cert,
            "dyadic_false_cert_vs_ub_rem_sweep": false_cert_sweep,
            "dyadic_rem_cert_false_cert_vs_ub_main": rem_cert_false_cert,
            "dyadic_rem_cert_false_cert_vs_ub_rem_sweep": rem_cert_false_cert_sweep,
            "bucket_ub_aabb_vs_so2_median_ratio_by_model": ratio_by_model,
            "dkv_gate_off_leads_mean_rel_l2_q0_by_model": gate_off_leads_mean_rel_l2_q0,
            "mp_fe_2m_buggy_rem_over_true_lse_main": mp_bug_over_total,
            "mp_fe_2m_fixed_rem_over_true_lse_main": mp_fix_over_total,
            "caveats": [
                "Evaluated strictly on CPU FP32 with two small open models (0.5B and 350M); results do not substitute for multi-billion-parameter or CUDA kernel benchmarks.",
                "Zero-reprefill cartridge compose omits cross-document attention from B back to A (and conv boundary coupling on LFM2), creating an irreducible floor between gauge_shift_primal and fresh_prefill_oracle.",
                "pre_mu_shifted_* stores cartridge-local FP32 (mu_K_pre, mu_V) metadata (zero leakage), adding small per-cartridge overhead amortized over document length.",
                "xeno_dyadic_kv.h uses compacted positions p_tilde_t (shifting cold-to-query and sink-to-query RoPE distances) and GQA max-pool selection; this introduces retrieval approximation error distinct from bound soundness.",
                "XENO_DKV_GATE_REM_CERTIFIED (mode 3) caps cumulant variance delta_cand <= log(m) in addition to mean_logit + delta_cand <= UB_b, curbing tail max_rel_l2 and MGF overshoots relative to XENO_DKV_GATE_CERTIFIED (mode 2); however, dkv_gate_off can still lead on attention output mean_rel_l2 because v_bar omits K-V covariance inside the residual bucket.",
                "Clean-room multipole baselines use sink=0 while xeno_dyadic_kv.h uses S=4 pinned sinks; both discrete_retention_ratio and total_entries_ratio are reported explicitly.",
            ],
        },
    }

    raw = json.dumps(receipt, indent=2) + "\n"
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8", newline="\n") as f:
        f.write(raw)
    receipt_sha = hashlib.sha256(OUT_JSON.read_bytes()).hexdigest()

    # Concise stdout summary
    print(f"\n============================================================")
    print(f"Wrote {OUT_JSON}")
    print(f"receipt_sha256={receipt_sha}")
    print(f"script_sha256={script_sha}")
    print(f"wall_s={wall_s}")
    print(f"============================================================")

    for m in part_a_models:
        print(f"\n[PART A] {m['model_id']} (skip_b={m['arch']['skip_b_prefix']}, qk_norm={m['arch']['qk_norm']}, k_bias={m['arch']['k_proj_bias']})")
        print(f"  tokens: A={m['tokens']['doc_a']} B_raw={m['tokens']['doc_b_raw']} B_comp={m['tokens']['doc_b_composed']} delta={m['tokens']['delta_pos']}")
        print(f"  parity: {m['parity_gates']}")
        for r in m["results"]:
            qa = r["queries"]["q_needle_a"]
            qb = r["queries"]["q_needle_b"]
            qc = r["queries"]["q_cont"]
            print(
                f"  {r['condition']:24s} | dNLL={r['macro_delta_nll']:+7.3f} Top1={r['macro_top1_all_pct']:5.1f}% "
                f"MAE={r['macro_logit_mae']:7.4f} | Kcos={r['k_b_cos_vs_oracle']:.4f} AOcos={r['attn_out_cos_vs_oracle']:.4f} | "
                f"Cont={qc['ppl']:7.2f} NA={qa.get('digit_acc_pct', -1):5.1f}% NB={qb.get('digit_acc_pct', -1):5.1f}%"
            )

    for m in part_b_models:
        pg = m["pre_eviction_gate"]
        print(
            f"\n[PART B] {m['model_id']} | pre_evict c_vs_fp64={pg['max_abs_err_vs_fp64_sdpa']:.3e} "
            f"c_vs_fp32={pg['max_abs_err_vs_fp32_sdpa']:.3e} fp32_vs_fp64={pg['fp32_sdpa_vs_fp64_sdpa_max_abs_err']:.3e} "
            f"(pass={pg['passed']}) | ub_aabb_so2_med={m['bucket_ub_aabb_vs_so2_median_ratio']:.6f}"
        )
        for r in m["results"]:
            cert_s = f"cert={r.get('certified_frac')}" if "certified_frac" in r else "rem_over=" + str(r.get("rem_over_true_lse"))
            print(
                f"  {r['method']:20s} | relL2={r['mean_rel_l2']:.4f} (p95={r['p95_rel_l2']:.4f} max={r['max_rel_l2']:.4f}) "
                f"cos={r['mean_cos']:.5f} | disc={r['discrete_retention_ratio']:.3f} tot={r['total_entries_ratio']:.3f} | {cert_s}"
            )


if __name__ == "__main__":
    main()
