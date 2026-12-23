"""Tests for content-addressed shard dedup, sealed pack verification, PID guard, and smoke gate."""

from __future__ import annotations

import os
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "xeno_py"))

from xeno_py.pack_store import (  # noqa: E402
    DrafterTargetRef,
    PackProcessGuard,
    PackVerificationError,
    SealedPackManifest,
    UnvalidatedPackError,
    compute_config_sha256,
    compute_weights_sha256,
    deduplicate_shared_shards,
    evaluate_smoke_gate,
    verify_drafter_pair,
)


def test_sha256sums_roundtrip_cache_skip_and_traversal_reject(tmp_path: Path):
    pack = tmp_path / "base"
    (pack / ".cache").mkdir(parents=True)
    (pack / "README.md").write_text("model card\n", encoding="utf-8")
    (pack / "config.json").write_text('{"arch":"demo"}\n', encoding="utf-8")
    (pack / "model-00016-of-00017.safetensors").write_bytes(b"ENGRAM16" * 1024)
    (pack / ".cache" / "tmp").write_bytes(b"ignored")

    m = SealedPackManifest.from_directory(pack, pack_id="demo-base", revision="abc123", sealed=True)
    assert sorted(m.files) == ["config.json", "model-00016-of-00017.safetensors"]

    sums_text = m.to_sha256sums(prefix="demo-base")
    sums_text += ("0" * 64) + "  demo-base/.cache/junk\n"
    parsed = SealedPackManifest.from_sha256sums(
        sums_text,
        pack_id="demo-base",
        revision="abc123",
        sealed=True,
        strip_prefix="demo-base",
    )
    assert parsed.files == m.files

    with pytest.raises(PackVerificationError):
        SealedPackManifest.from_sha256sums(
            ("a" * 64) + "  ../escape.bin\n",
            pack_id="bad",
        )
    with pytest.raises(PackVerificationError):
        SealedPackManifest.from_sha256sums(
            ("a" * 64) + "  /etc/passwd\n",
            pack_id="bad-abs",
        )


def test_sealed_gate_and_exhaustive_tamper_detection(tmp_path: Path):
    pack = tmp_path / "pack1214"
    pack.mkdir()
    (pack / "a.bin").write_bytes(b"A" * 2048)
    (pack / "b.bin").write_bytes(b"B" * 2048)
    (pack / "c.bin").write_bytes(b"C" * 2048)

    unsealed = SealedPackManifest.from_directory(pack, pack_id="p1214", sealed=False)
    with pytest.raises(UnvalidatedPackError):
        unsealed.verify_pack(pack)
    res = unsealed.verify_pack(pack, allow_unvalidated_pack=True)
    assert res["files_verified"] == 3 and res["sealed"] is False

    # Flip 1 bit in a.bin and delete c.bin: verify_pack must report BOTH failures.
    (pack / "a.bin").write_bytes(bytes([ord("A") ^ 1]) + b"A" * 2047)
    (pack / "c.bin").unlink()
    with pytest.raises(PackVerificationError) as exc_info:
        unsealed.verify_pack(pack, allow_unvalidated_pack=True)
    msg = str(exc_info.value)
    assert "a.bin" in msg and "c.bin" in msg


def test_cross_variant_hardlink_deduplication(tmp_path: Path):
    base = tmp_path / "base"
    defused = tmp_path / "defused"
    base.mkdir()
    defused.mkdir()

    engram_bytes = b"BF16_ENGRAM_SHARD_" * 4096
    (base / "config.json").write_text('{"variant":"base"}\n', encoding="utf-8")
    (base / "model-00016-of-00017.safetensors").write_bytes(engram_bytes)
    (defused / "config.json").write_text('{"variant":"defused"}\n', encoding="utf-8")

    manifest = SealedPackManifest.from_directory(base, pack_id="defused", sealed=True)
    # Override config.json hash to match defused so only the shared shard hardlinks.
    defused_cfg_m = SealedPackManifest.from_directory(defused, pack_id="defused", sealed=True)
    manifest.files["config.json"] = defused_cfg_m.files["config.json"]

    dry = deduplicate_shared_shards(defused, [base], manifest, dry_run=True)
    assert dry["linked"] == ["model-00016-of-00017.safetensors"]
    assert dry["bytes_saved"] == len(engram_bytes)
    assert not (defused / "model-00016-of-00017.safetensors").exists()

    real = deduplicate_shared_shards(defused, [base], manifest, dry_run=False)
    assert real["linked"] == ["model-00016-of-00017.safetensors"]
    assert real["bytes_saved"] == len(engram_bytes)
    s_base = os.stat(base / "model-00016-of-00017.safetensors")
    s_def = os.stat(defused / "model-00016-of-00017.safetensors")
    assert s_base.st_ino == s_def.st_ino and s_def.st_nlink == 2

    # Relink existing duplicate copy into shared inode.
    dup = tmp_path / "dup"
    dup.mkdir()
    (dup / "config.json").write_text('{"variant":"defused"}\n', encoding="utf-8")
    (dup / "model-00016-of-00017.safetensors").write_bytes(engram_bytes)
    assert os.stat(dup / "model-00016-of-00017.safetensors").st_ino != s_base.st_ino
    relink = deduplicate_shared_shards(dup, [base], manifest, relink_existing=True)
    assert relink["linked"] == ["model-00016-of-00017.safetensors"]
    assert os.stat(dup / "model-00016-of-00017.safetensors").st_ino == s_base.st_ino
    assert os.stat(base / "model-00016-of-00017.safetensors").st_nlink == 3


def test_pack_process_guard_owner_check(tmp_path: Path):
    guard = PackProcessGuard(tmp_path / "run")
    model_dir = tmp_path / "models" / "DSV4.1-Flash-1214"
    guard.record_process(4242, "DSV4.1-Flash-1214", model_dir)

    ok, msg = guard.verify_owner(cmdline_provider=lambda pid: f"rexl3-serve --model {model_dir}")
    assert ok and "4242" in msg

    ok_reuse, msg_reuse = guard.verify_owner(cmdline_provider=lambda pid: "/usr/bin/python3 other_app.py")
    assert not ok_reuse and "does not match" in msg_reuse

    ok_dead, msg_dead = guard.verify_owner(cmdline_provider=lambda pid: None)
    assert not ok_dead and "not running" in msg_dead


def test_evaluate_smoke_gate_reports_all_failures():
    good = evaluate_smoke_gate(
        content="391",
        reasoning="17 * 23 = 391",
        require_reasoning_split=True,
        spec_accepted=350.0,
        spec_rounds=100.0,
        min_accepted_per_round=1.0,
    )
    assert good.passed and good.failures == ()
    assert good.accepted_per_round == pytest.approx(3.5)
    assert good.tokens_per_round == pytest.approx(4.5)

    bad = evaluate_smoke_gate(
        content="Paris <｜end▁of▁sentence｜>",
        reasoning="",
        require_reasoning_split=True,
        spec_accepted=80.0,
        spec_rounds=100.0,
        min_accepted_per_round=1.0,
    )
    assert not bad.passed
    assert len(bad.failures) == 3
    joined = " | ".join(bad.failures)
    assert "leaked control markers" in joined
    assert "reasoning channel is empty" in joined
    assert "accepted_per_round" in joined


def test_drafter_target_generic_pinned_and_planted_faults():
    cfg_sha = compute_config_sha256({"model_type": "qwen4_moe", "hidden_size": 2048})
    tensors = {"layers.0.mlp.w1": {"kind": "packed", "code": "t4", "shape": [256, 256]}}
    w_sha = compute_weights_sha256(tensors, payload_sha256="a" * 64)

    # Header-only metadata change does NOT alter weights_sha256.
    assert compute_weights_sha256(tensors, payload_sha256="a" * 64) == w_sha
    # Changing a record or payload byte DOES alter weights_sha256.
    changed_tensors = {"layers.0.mlp.w1": {"kind": "packed", "code": "t3", "shape": [256, 256]}}
    assert compute_weights_sha256(changed_tensors, payload_sha256="a" * 64) != w_sha
    assert compute_weights_sha256(tensors, payload_sha256=("b" + "a" * 63)) != w_sha

    # Generic unpinned drafter accepts any matching (model_type, config_sha256).
    generic = DrafterTargetRef(model_type="qwen4_moe", config_sha256=cfg_sha)
    res_gen = verify_drafter_pair(
        generic,
        target_model_type="qwen4_moe",
        target_config_sha256=cfg_sha,
        target_weights_sha256="f" * 64,
    )
    assert res_gen["ok"] and not res_gen["pinned"]

    # Pinned drafter accepts matching weights_sha256 and rejects 1-nibble fault.
    pinned = DrafterTargetRef.from_dict(
        {"model_type": "qwen4_moe", "config_sha256": cfg_sha, "weights_sha256": w_sha}
    )
    res_pin = verify_drafter_pair(
        pinned,
        target_model_type="qwen4_moe",
        target_config_sha256=cfg_sha,
        target_weights_sha256=w_sha,
    )
    assert res_pin["ok"] and res_pin["pinned"]

    bad_w_sha = ("0" if w_sha[0] != "0" else "1") + w_sha[1:]
    with pytest.raises(PackVerificationError, match="weights_sha256 mismatch"):
        verify_drafter_pair(
            pinned,
            target_model_type="qwen4_moe",
            target_config_sha256=cfg_sha,
            target_weights_sha256=bad_w_sha,
        )

    with pytest.raises(PackVerificationError, match="model_type mismatch"):
        verify_drafter_pair(
            generic,
            target_model_type="llama",
            target_config_sha256=cfg_sha,
        )

    with pytest.raises(PackVerificationError, match="config_sha256 mismatch"):
        verify_drafter_pair(
            generic,
            target_model_type="qwen4_moe",
            target_config_sha256="c" * 64,
        )

    with pytest.raises(PackVerificationError, match="64 lowercase hex"):
        DrafterTargetRef.from_dict(
            {"model_type": "qwen4_moe", "config_sha256": cfg_sha.upper()}
        )

    with pytest.raises(PackVerificationError, match="missing or malformed"):
        verify_drafter_pair(
            pinned,
            target_model_type="qwen4_moe",
            target_config_sha256=cfg_sha,
            target_weights_sha256=None,
        )
