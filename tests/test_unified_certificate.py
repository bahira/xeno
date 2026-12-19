"""Tests for the unified decision + Freivalds certificate envelope (SSS #8)."""
import copy
import hashlib
import json

import numpy as np
import pytest

pytest.importorskip("omega_inference")

from tools.unified_certificate import (  # noqa: E402
    build_unified_certificate,
    verify_unified_certificate,
)


def _cert():
    rng = np.random.default_rng(0)
    A = rng.integers(0, 1000, size=(8, 16)).astype(np.int64)
    B = rng.integers(0, 1000, size=(16, 4)).astype(np.int64)
    C = A @ B
    cert = build_unified_certificate([5, 7, 6], [3, 3, 3], 1, A, B, C,
                                     ["ab" * 32, "cd" * 32], "tiny")
    return cert


def test_valid_certificate_verifies():
    cert = _cert()
    ok, reasons = verify_unified_certificate(cert)
    assert ok, reasons
    assert cert["decision"]["winner"] == "A"


def test_tampered_winner_is_rejected():
    bad = copy.deepcopy(_cert())
    bad["decision"]["winner"] = "B"
    ok, reasons = verify_unified_certificate(bad)
    assert not ok
    assert any("digest" in r for r in reasons)


def test_tampered_freivalds_is_rejected():
    bad = copy.deepcopy(_cert())
    bad["freivalds"]["verified"] = False
    ok, reasons = verify_unified_certificate(bad)
    assert not ok
    assert any("freivalds" in r for r in reasons)


def test_wrong_matmul_is_caught():
    rng = np.random.default_rng(1)
    A = rng.integers(0, 10, size=(4, 4)).astype(np.int64)
    B = rng.integers(0, 10, size=(4, 4)).astype(np.int64)
    C = A @ B + 1
    cert = build_unified_certificate([5], [3], 1, A, B, C, ["ab" * 32], "tiny")
    assert cert["freivalds"]["verified"] is False
    ok, _ = verify_unified_certificate(cert)
    assert not ok


def test_noise_is_never_certified():
    eye = np.eye(2, dtype=np.int64)
    cert = build_unified_certificate([2, 2, 2], [2, 2, 2], 5, eye, eye, eye,
                                     ["ab" * 32], "tiny")
    assert cert["decision"]["winner"] is None
    ok, reasons = verify_unified_certificate(cert)
    assert ok, reasons


def test_redigested_lie_is_still_rejected():
    """An attacker who recomputes the digest still fails the worst-case check."""
    bad = copy.deepcopy(_cert())
    bad["decision"]["lower"] = [-10 ** 6] * len(bad["decision"]["lower"])
    body = {k: v for k, v in bad.items() if k != "certificate_sha256"}
    bad["certificate_sha256"] = hashlib.sha256(
        json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()
    ok, reasons = verify_unified_certificate(bad)
    assert not ok
    assert any("worst case" in r for r in reasons)
