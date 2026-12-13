"""Integration and crash recovery for supplied-instance benchmark campaigns."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import asdict, replace
from typing import Any

import numpy as np
import pytest
import torch

from neuro_co.cli import benchmark, models
from neuro_co.cli.main import main
from neuro_co.cli.solve import main_cli as solve_cli
from neuro_co.core.factory import make_env, make_model


def _cases(tmp_path):
    path = tmp_path / "batch.npz"
    coords = np.array([[[0, 0], [1, 0], [1, 1], [0, 1]], [[0, 0], [2, 0], [2, 2], [0, 2]]])
    np.savez(path, coords=coords, problem="tsp")
    return [str(path), "--out-dir", str(tmp_path / "out"), "--no-parquet"]


def _checkpoint(tmp_path, problem="tsp"):
    arch: dict[str, Any] = dict(backbone="am", hidden_dim=8, num_layers=1, num_heads=2)
    with torch.random.fork_rng():
        torch.manual_seed(7)
        model = make_model(make_env(problem, size=4), **arch)
    ckpt = tmp_path / "test.pt"
    torch.save({"model": model.state_dict(), "arch": arch}, ckpt)
    return ckpt


def _read(path):
    return json.loads(path.read_text())


def _rows(out):
    with (out / "results.csv").open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def test_benchmark_command_and_verified_reuse(tmp_path, capsys, monkeypatch):
    weights = _checkpoint(tmp_path)
    bks = tmp_path / "bks.json"
    bks.write_text('{"batch.npz#0":4.0, "batch.npz#1":8}')
    args = [*_cases(tmp_path), "--ckpt", str(weights), "--bks", str(bks), "--methods", "neural,nn"]
    with pytest.raises(SystemExit) as result:
        main(["benchmark", *args])
    assert result.value.code == 0
    out = tmp_path / "out"
    summary = _read(out / "summary.json")
    assert summary["n_rows"] == 4 and summary["n_instances"] == 2
    assert summary["comparisons"][0]["n"] == 2
    assert summary["comparisons"][0]["ci95"] is not None
    assert json.loads(capsys.readouterr().out) == {"out_dir": str(out), **summary}
    assert (out / "report.html").is_file() and not (out / "results.parquet").exists()
    rows = _rows(out)
    assert [r["first_call"] for r in rows] == ["True", "True", "False", "False"]
    assert rows[0]["max_runtime_s"] == "" and rows[1]["max_runtime_s"] == "5.0"
    assert rows[0]["instance_sha256"] == rows[1]["instance_sha256"]
    assert rows[0]["instance_sha256"] != rows[2]["instance_sha256"]
    for row in rows:
        path = out / row["solution_path"]
        data = _read(path)
        assert data["validation"]["feasible"]
        assert data["objective"] == float(row["objective"])
        assert data["metadata"]["instance_sha256"] == row["instance_sha256"]
        assert data["runtime_s"] >= 0 and data["metadata"]["peak_rss_mb"] > 0
        if row["method"] == "nearest_neighbour":
            assert float(row["gap_bks_pct"]) == 0
        assert data["gap"] is None
    before = (out / "results.csv").read_bytes()
    monkeypatch.setattr(benchmark, "_attempt", lambda *a: pytest.fail("unnecessary solve"))
    (out / "report.html").unlink()
    assert benchmark.main_cli([*args, "--resume"]) == 0
    assert (out / "report.html").is_file() and (out / "results.csv").read_bytes() == before
    manifest = (out / "manifest.json").read_bytes()
    weights.write_bytes(b"other checkpoint")
    with pytest.raises(SystemExit):
        benchmark.main_cli([*args, "--resume"])
    assert (out / "manifest.json").read_bytes() == manifest


@pytest.mark.parametrize(
    "change", ["solution", "metrics", "reference", "run_id", "input", "options", "missing"]
)
def test_corrupt_or_different_plan_rejected_before_writes(tmp_path, change):
    args = _cases(tmp_path)
    assert benchmark.main_cli(args) == 0
    out = tmp_path / "out"
    before = (out / "manifest.json").read_bytes()
    first, second = sorted(out.rglob("run.json"))
    record = _read(second)
    if change == "input":
        np.savez(args[0], problem="tsp", coords=np.zeros((2, 4, 2)))
    elif change == "options":
        args += ["--seed", "1"]
    elif change == "missing":
        second.unlink()
    elif change == "solution":
        (second.parent / "solution.json").write_text("{}")
    else:
        if change == "metrics":
            record["metrics"]["objective"] = 0
        elif change == "reference":
            record["artifacts"]["solution"] = "elsewhere.json"
        else:
            record["run_id"] = _read(first)["run_id"]
        second.write_text(json.dumps(record))
    with pytest.raises(SystemExit) as error:
        benchmark.main_cli([*args, "--resume"])
    assert error.value.code == 2
    assert (out / "manifest.json").read_bytes() == before


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_resume_retries_only_unfinished_or_error_cases(tmp_path, monkeypatch, error):
    args = _cases(tmp_path)
    out = tmp_path / "out"
    solve = benchmark.solve
    visits = []

    def interrupted(instance, **kwargs):
        visits.append(instance.fingerprint())
        if len(visits) == 2:
            raise error("simulated interruption")
        return solve(instance, **kwargs)

    monkeypatch.setattr(benchmark, "solve", interrupted)
    if error is KeyboardInterrupt:
        with pytest.raises(KeyboardInterrupt):
            benchmark.main_cli(args)
        assert _read(out / "manifest.json")["status"] == "running"
    else:
        assert benchmark.main_cli(args) == 1
        assert _read(out / "manifest.json")["status"] == "failed"
        row = _rows(out)[1]
        assert row["status"] == "error" and "simulated" in row["error"] and row["objective"] == ""
    first = out / "runs/000000/nearest_neighbour/run.json"
    before = first.read_bytes()
    assert benchmark.main_cli([*args, "--resume"]) == 0
    assert len(visits) == 3 and visits[0] != visits[1] == visits[2]
    assert first.read_bytes() == before
    assert _read(out / "manifest.json")["status"] == "complete"
    assert _read(out / "summary.json")["status_counts"]["feasible"] == 2


def test_unknown_and_proof_are_preserved_on_resume(tmp_path, monkeypatch):
    root = tmp_path / "inputs"
    root.mkdir()
    for demand in [1, 3]:
        (root / f"{demand}.json").write_text(
            json.dumps(
                {
                    "problem": "cvrptw",
                    "coords": [[0, 0], [10, 0]],
                    "demand": [0, demand],
                    "capacity": 2,
                    "time_windows": [[0, 2], [0, 1]],
                }
            )
        )
    out = tmp_path / "out"
    args = [str(root), "--out-dir", str(out)]
    assert benchmark.main_cli(args) == 0
    rows = _rows(out)
    assert [row["status"] for row in rows] == ["unknown", "infeasible"]
    assert [row["feasible"] for row in rows] == ["", "False"]
    assert all(not row["objective"] for row in rows)
    monkeypatch.setattr(benchmark, "solve", lambda *a, **k: pytest.fail("outcome must be reused"))
    assert benchmark.main_cli([*args, "--resume"]) == 0


@pytest.mark.parametrize(
    "options",
    [
        ["--methods", "nn,nearest_neighbour"],
        ["--methods", "pyvrp"],
        ["--methods", "neural"],
        ["--methods", "nn", "--model", "tsp20"],
        ["--methods", "neural", "--ckpt", "missing.pt"],
        ["--seed", "-1"],
        ["--max-runtime", "nan"],
        ["--model", "cvrp20"],
        ["--model", "tsp20-jax", "--backend", "torch"],
        ["--model", "s1-q30-seed1"],
        ["--model", "tsp20", "--ckpt", "test.pt"],
        ["--cache-dir", "unused"],
    ],
)
def test_invalid_options_no_campaign_or_download(tmp_path, options, monkeypatch):
    monkeypatch.setattr(models, "_fetch", lambda *a: pytest.fail("network"))
    with pytest.raises(SystemExit) as exc:
        benchmark.main_cli([*_cases(tmp_path), *options])
    assert exc.value.code == 2 and not (tmp_path / "out").exists()


def test_preserve_other_outputs_and_corpus(tmp_path):
    args = _cases(tmp_path)
    with pytest.raises(SystemExit):
        benchmark.main_cli([*args, "--resume"])
    with pytest.raises(SystemExit):
        benchmark.main_cli([str(tmp_path), "--out-dir", str(tmp_path / "nested")])
    assert not (tmp_path / "nested").exists()
    out = tmp_path / "out"
    out.mkdir()
    (out / "user.json").write_text("keep")
    with pytest.raises(SystemExit):
        benchmark.main_cli(args)
    assert (out / "user.json").read_text() == "keep"


def test_catalogue_selection_capacity_check_and_explicit_override(tmp_path, monkeypatch, capsys):
    case = tmp_path / "cvrp.json"
    case.write_text(
        json.dumps(
            {
                "problem": "cvrp",
                "coords": [[0, 0], [1, 0], [0, 1]],
                "capacity": 50,
                "demand": [0, 25, 25],
            }
        )
    )
    ckpt = _checkpoint(tmp_path, "cvrp")
    info = replace(
        models.model_info("cvrp50-aet"), sha256=hashlib.sha256(ckpt.read_bytes()).hexdigest()
    )
    calls = []

    def install(name, **kwargs):
        calls.append(name)
        return models.ResolvedModel(**asdict(info), checkpoint=ckpt)

    monkeypatch.setattr(models, "resolve_model", install)
    args = [str(case), "--model", "cvrp50-aet"]
    out = tmp_path / "campaign"
    for cmd, extra in [(solve_cli, []), (benchmark.main_cli, ["--out-dir", str(out)])]:
        with pytest.raises(SystemExit):
            cmd([*args, *extra])
        assert "capacity 40" in capsys.readouterr().err
    assert calls == [] and not out.exists()
    args.append("--allow-capacity-mismatch")
    assert solve_cli(args) == 0
    meta = json.loads(capsys.readouterr().out)["metadata"]
    assert meta["model"] == info.name and meta["training_capacity"] == 40 and meta["capacity"] == 50
    assert benchmark.main_cli([*args, "--out-dir", str(out)]) == 0
    assert calls == [info.name, info.name]
    row = _rows(out)[1]
    assert row["model"] == info.name and row["checkpoint_sha256"] == info.sha256
    assert float(row["capacity"]) == 50 and row["status"] == "feasible"


def test_benchmark_parquet_and_collector(tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    pytest.importorskip("pandas")
    from neuro_co.cli.results import collect

    args = _cases(tmp_path)
    assert benchmark.main_cli([*args[:-1], "--parquet"]) == 0
    out = tmp_path / "out"
    records = pq.read_table(out / "results.parquet").to_pylist()
    assert [item["objective"] for item in records] == [4.0, 8.0]
    table = collect(out)
    assert set(table["kind"]) == {"benchmark"}
    assert sorted(table.loc[table["metric"] == "objective", "value"]) == [4, 8]


def test_benchmark_four_real_methods(tmp_path):
    pytest.importorskip("pyvrp")
    pytest.importorskip("ortools")
    path = tmp_path / "tiny.vrp"
    path.write_text(
        "NAME: tiny\nTYPE: CVRP\nDIMENSION: 4\nCAPACITY: 4\nEDGE_WEIGHT_TYPE: EUC_2D\n"
        "NODE_COORD_SECTION\n1 0 0\n2 1 0\n3 1 1\n4 0 1\nDEMAND_SECTION\n1 0\n2 1\n3 1\n4 1\n"
        "DEPOT_SECTION\n1\n-1\nEOF\n"
    )
    path.with_suffix(".sol").write_text("Route #1: 1 2 3\nCost 4\n")
    out = tmp_path / "bench"
    assert (
        benchmark.main_cli(
            [
                str(path),
                "--ckpt",
                str(_checkpoint(tmp_path, "cvrp")),
                "--methods",
                "neural,nearest_neighbour,pyvrp,ortools",
                "--max-runtime",
                "0.2",
                "--out-dir",
                str(out),
            ]
        )
        == 0
    )
    rows = _rows(out)
    assert len(rows) == 4 and len({row["instance_sha256"] for row in rows}) == 1
    assert all(r["status"] in {"feasible", "optimal"} and float(r["bks"]) == 4 for r in rows)
    assert len(_read(out / "summary.json")["comparisons"]) == 6


def test_real_cvrptw_methods_share_a_seed_and_convention(tmp_path):
    pytest.importorskip("pyvrp")
    pytest.importorskip("ortools")
    path = tmp_path / "tw.json"
    path.write_text(
        json.dumps(
            {
                "problem": "cvrptw",
                "coords": [[0, 0], [1.5, 0], [4, 0]],
                "demand": [0, 1, 1],
                "capacity": 2,
                "time_windows": [[0, 20], [0, 20], [0, 20]],
                "distance_convention": "euc_2d",
            }
        )
    )
    out = tmp_path / "benchmark"
    assert (
        benchmark.main_cli(
            [
                str(path),
                "--methods",
                "nn,cpsat,pyvrp",
                "--seed",
                "12",
                "--max-runtime",
                "0.2",
                "--out-dir",
                str(out),
                "--no-parquet",
            ]
        )
        == 0
    )
    rows = _rows(out)
    assert len(rows) == 3 and {row["seed"] for row in rows} == {"12"}
    assert all(
        row["status"] in {"feasible", "optimal"} and float(row["objective"]) == 9 for row in rows
    )
