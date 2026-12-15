"""Regression-budget comparison for the archived benchmark runs (scripts/bench_regression.py)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.bench_regression import compare, main, parse_metrics, parse_model  # noqa: E402

LOG_A = """\
--- [Clustered | N=1000000, D=64 | build=12.3 ms | total=7.20 MiB, L3-pages=0.33 MiB] ---
  Top-8 int8: XPv4=  0.400 ms | BruteSIMD=  2.000 ms | Speedup=  5.00x | Pruned= 80.00% | PASS
  O2 Softmax: XPv4=  0.900 ms | BruteFP64= 12.000 ms | Speedup= 13.33x | Pruned= 98.00% | err=1.0e-06
  Model name: Intel Core i7-7660U
"""

LOG_B = """\
--- [Clustered | N=1000000, D=64 | build=12.1 ms | total=7.20 MiB, L3-pages=0.33 MiB] ---
  Top-8 int8: XPv4=  0.560 ms | BruteSIMD=  2.000 ms | Speedup=  3.57x | Pruned= 80.00% | PASS
  O2 Softmax: XPv4=  0.880 ms | BruteFP64= 12.000 ms | Speedup= 13.64x | Pruned= 98.00% | err=1.0e-06
  Model name: Intel Core i7-7660U
"""

LOG_OTHER_CPU = LOG_B.replace("Intel Core i7-7660U", "AMD EPYC 7763")


def test_parse_metrics_keys_are_stable_across_runs():
    a, b = parse_metrics(LOG_A), parse_metrics(LOG_B)
    assert set(a) == set(b)
    assert "Top-8 int8" in a
    assert a["Top-8 int8"] == {"ms": 0.4, "speedup": 5.0}


def test_parse_model_from_machine_fingerprint():
    assert parse_model(LOG_A) == "Intel Core i7-7660U"
    assert parse_model("no fingerprint here") is None


def test_compare_flags_a_real_regression():
    rows = {(k, m): (r, s) for k, m, _, _, r, s in compare(parse_metrics(LOG_B), parse_metrics(LOG_A), 0.25)}
    assert rows[("Top-8 int8", "ms")][1] == "REGRESSION"       # 0.40 -> 0.56 = 40% slower
    assert rows[("Top-8 int8", "speedup")][1] == "REGRESSION"  # 5.00x -> 3.57x
    assert rows[("O2 Softmax", "ms")][1] == "OK"               # 0.90 -> 0.88


def test_compare_within_budget_is_ok():
    rows = compare(parse_metrics(LOG_B), parse_metrics(LOG_A), budget=0.5)
    assert all(s != "REGRESSION" for _, _, _, _, _, s in rows)


def test_main_exits_nonzero_on_regression(tmp_path):
    (tmp_path / "cur").mkdir()
    (tmp_path / "prev").mkdir()
    (tmp_path / "cur" / "a.txt").write_text(LOG_B, encoding="utf-8")
    (tmp_path / "prev" / "a.txt").write_text(LOG_A, encoding="utf-8")
    assert main(["--current", str(tmp_path / "cur"), "--previous", str(tmp_path / "prev")]) == 1
    assert main(["--current", str(tmp_path / "cur"), "--previous", str(tmp_path / "prev"),
                 "--budget", "0.5"]) == 0


def test_main_skips_across_cpus(tmp_path):
    (tmp_path / "cur").mkdir()
    (tmp_path / "prev").mkdir()
    (tmp_path / "cur" / "a.txt").write_text(LOG_OTHER_CPU, encoding="utf-8")
    (tmp_path / "prev" / "a.txt").write_text(LOG_A, encoding="utf-8")
    assert main(["--current", str(tmp_path / "cur"), "--previous", str(tmp_path / "prev")]) == 0
