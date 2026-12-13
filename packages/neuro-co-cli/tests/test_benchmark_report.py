"""Reporting on ordered, paired routing outcomes, including failed attempts."""

import csv
import json

import pytest

from neuro_co.cli import benchmark_report as report


def _row(case, method, cost, **extra):
    return {
        "instance": case,
        "instance_sha256": case + "-hash",
        "problem": "cvrp",
        "distance_convention": "euclidean",
        "size": 20,
        "capacity": 30,
        "method": method,
        "seed": 1,
        "status": "feasible",
        "feasible": True,
        "objective": cost,
        "bks": 10,
        "gap_bks_pct": None if cost is None else 10 * (cost - 10),
        "runtime_s": 0.1,
        "peak_rss_mb": 10.0,
        "first_call": False,
        "error": None,
        **extra,
    }


def test_reporting_preserves_failures_but_pairs_only_checked_costs(tmp_path):
    rows = [
        _row("a", "m1", 10, first_call=True, runtime_s=0.9),
        _row("b", "m1", 15),
        _row("c", "m1", 10),
        _row("d", "m1", None, status="unknown", feasible=None),
        _row("e", "m1", None, status="error", feasible=None, peak_rss_mb=None),
        _row("f", "m1", 100, status="invalid", feasible=False),
        _row("g", "m1", None, status="infeasible", feasible=False),
        _row("f", "m2", 7),
        _row("d", "m2", 10),
        _row("b", "m2", 10, status="optimal"),
        _row("a", "m2", 20),
        _row("c", "m2", 10),
    ]
    summary = report.write_report(tmp_path, rows, parquet=False)
    assert json.loads((tmp_path / "summary.json").read_text()) == summary
    assert summary["n_instances"] == 7
    assert summary["n_rows"] == 12
    first, second = summary["methods"]
    assert first["method"] == "m1"
    assert first["feasible_rate"] == pytest.approx(3 / 7)
    assert first["mean_objective"] == pytest.approx(35 / 3)
    assert first["n_bks"] == 3
    assert first["mean_gap_bks_pct"] == pytest.approx(50 / 3)
    assert first["mean_runtime_s"] == pytest.approx(1.5 / 7)
    assert first["mean_first_runtime_s"] == 0.9
    assert first["mean_subsequent_runtime_s"] == pytest.approx(0.1)
    assert first["mean_peak_rss_mb"] == 10.0
    assert first["status_counts"] == {
        "optimal": 0,
        "feasible": 3,
        "infeasible": 1,
        "unknown": 1,
        "invalid": 1,
        "error": 1,
    }
    assert second["status_counts"]["optimal"] == 1
    (comparison,) = summary["comparisons"]
    assert comparison["n"] == 3
    assert comparison["wins"] == comparison["losses"] == comparison["draws"] == 1
    assert comparison["mean_delta"] == pytest.approx(-5 / 3)
    assert comparison["ci95"] == [-10, 5]
    assert summary["comparisons_pct"][0]["mean_delta"] == 0
    assert summary == report.write_report(tmp_path, rows[::-1], parquet=False)
    assert not (tmp_path / "results.parquet").exists()


def test_size_capacity_units_and_seed_mismatches(tmp_path):
    rows = [
        _row("a", "m1", 9),
        _row("a", "m2", 10),
        _row("b", "m1", 100, size=30),
        _row("b", "m2", 100, size=30),
        _row("c", "m1", 0, capacity=40),
        _row("c", "m2", 0, capacity=40),
        _row("d", "m1", 50, distance_convention="euc_2d"),
        _row("d", "m2", 70, distance_convention="euc_2d", seed=2),
    ]
    summary = report.write_report(tmp_path, rows, parquet=False)
    assert len(summary["methods"]) == 8
    assert len(summary["comparisons"]) == 4
    assert all(c["ci95"] is None for c in summary["comparisons"])
    pct = {r["distance_convention"]: r for r in summary["comparisons_pct"]}
    assert pct["euclidean"]["n"] == 2
    assert pct["euclidean"]["mean_delta"] == -5
    assert pct["euc_2d"]["n"] == 0
    assert pct["euc_2d"]["mean_delta"] is None


@pytest.mark.parametrize(
    "change",
    [
        {"method": "a"},
        {"instance_sha256": "other"},
        {"capacity": 99},
        {"bks": 20},
        {"status": "unsupported"},
    ],
)
def test_bad_pairing_rejected_before_writing(tmp_path, change):
    a = _row("x", "a", 9)
    b = {**_row("x", "b", 9), **change}
    with pytest.raises(ValueError):
        report.write_report(tmp_path, [a, b], parquet=False)
    assert not list(tmp_path.iterdir())


def test_no_incumbents_html_escaping_and_csv_round_trip(tmp_path):
    err = '<script>alert("a")</script>, with "quotes"\nand a newline'
    row = _row(
        "x&<y>",
        "m1",
        None,
        feasible=None,
        bks=None,
        status="error",
        runtime_s=None,
        peak_rss_mb=None,
        error=err,
        model='<a href="x">',
    )
    summary = report.write_report(tmp_path, [row], parquet=False)
    (stats,) = summary["methods"]
    assert stats["mean_gap_bks_pct"] is None
    assert stats["mean_objective"] is None
    assert stats["mean_runtime_s"] is None
    assert stats["mean_peak_rss_mb"] is None
    html = (tmp_path / "report.html").read_text()
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert "x&amp;&lt;y&gt;" in html and "&lt;a href=&quot;x&quot;&gt;" in html
    assert "results.parquet" not in html
    with (tmp_path / "results.csv").open(newline="") as stream:
        (read,) = csv.DictReader(stream)
    assert read["error"] == err
    assert read["objective"] == ""


def test_parquet_preserves_nulls_and_extra_fields(tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    rows = [
        _row("x", "a", 10, metadata=None),
        _row("x", "b", None, feasible=None, status="unknown", metadata="optional"),
    ]
    report.write_report(tmp_path, rows, parquet=True)
    assert pq.read_table(tmp_path / "results.parquet").to_pylist() == rows
    assert "results.parquet" in (tmp_path / "report.html").read_text()


def test_failed_render_leaves_previous_files_intact(tmp_path, monkeypatch):
    report.write_report(tmp_path, [_row("x", "a", 2)], parquet=False)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}

    def broken(*args):
        raise OSError("report unavailable")

    monkeypatch.setattr(report, "_html", broken)
    with pytest.raises(OSError):
        report.write_report(tmp_path, [_row("y", "a", 1)], parquet=False)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_continuous_cost_ties_before_relative_difference(tmp_path):
    rows = [
        _row("a", "m1", 1e6 + 1e-7),
        _row("a", "m2", 1e6),
        _row("b", "m1", 2e-13),
        _row("b", "m2", 1e-13),
        _row("c", "m1", 1e13, distance_convention="euc_2d"),
        _row("c", "m2", 1e13 + 1, distance_convention="euc_2d"),
    ]
    summary = report.write_report(tmp_path, rows, parquet=False)
    for key in ["comparisons", "comparisons_pct"]:
        pct = {r["distance_convention"]: r for r in summary[key]}
        assert pct["euclidean"]["draws"] == 2
        assert pct["euclidean"]["mean_delta"] == 0
        assert pct["euc_2d"]["wins"] == 1
