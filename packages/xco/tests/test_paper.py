"""Offline checks for the paper protocol, including complete synthetic replay."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

import xco
from packages.xco.paper import confirmation, panels, study
from packages.xco.paper.__main__ import main
from packages.xco.paper.controls import CONTROLS
from packages.xco.paper.report import _estimates, _seed_summary, paired, score
from xco.tree import BUDGET, SMOKE_BUDGET, arms


def test_frozen_panels_and_arms():
    with panels.REFERENCES.open() as stream:
        refs = list(csv.DictReader(stream))
    assert len({r["name"] for r in refs}) == 196
    assert Counter(r["panel"] for r in refs) == {
        "tsplib": 20,
        "cvrplib-a": 27,
        "cvrplib-b": 23,
        "cvrplib-x": 10,
        "solomon": 56,
        "homberger": 60,
    }
    for problem in panels.PANELS:
        jobs = study.jobs(problem, False, 4)
        assert tuple(j.name for j in jobs if j.seed is None) == CONTROLS[problem]
        assert len({j.name for j in jobs}) == len(jobs) == 160 + len(CONTROLS[problem])
        trained = [j for j in jobs if j.seed is not None]
        assert {j.parameters["budget"] for j in trained} == {512000}
        assert {(j.parameters["arm"], j.parameters["optimizer"], j.seed) for j in trained} == {
            (arm, opt, s)
            for arm in arms(problem)
            for opt in ("paired-dfo", "cma-es")
            for s in range(6, 16)
        }
        assert Counter(c.panel for c in panels.synthetic(problem, 2)) == {
            "synthetic-20": 2,
            "synthetic-50": 2,
        }


def test_download_checks_offline_and_corrupt_data(tmp_path):
    args = (
        tmp_path,
        "example",
        "https://invalid.invalid",
        hashlib.sha256(b"correct").hexdigest(),
        True,
    )
    with pytest.raises(FileNotFoundError):
        panels._get(*args)
    (tmp_path / "example").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Checksum"):
        panels._get(*args)


def test_read_rounded_euc_2d_and_distinguish_fixed_fleet():
    data = b"""TYPE: CVRP
DIMENSION: 3
EDGE_WEIGHT_TYPE: EUC_2D
CAPACITY: 2
NODE_COORD_SECTION
1 0 0
2 2.5 0
3 0 4
DEMAND_SECTION
1 0
2 1
3 1
DEPOT_SECTION
1
-1
EOF"""
    inst = panels._euclidean(data, "cvrp")
    assert inst.D[0, 1] == 3  # round half up, not ties to even
    raw = dict(routes=[[1], [2]], distance=14, ms=1)
    fixed = score(panels.Case("cvrplib-a", "a", inst, 12, 1), raw)
    free = score(panels.Case("cvrplib-x", "x", inst, 12), raw)
    assert not fixed["valid"] and fixed["gap_pct"] is None
    assert free["valid"] and free["gap_pct"] == pytest.approx(100 * (14 / 12 - 1))
    with pytest.raises(ValueError, match="EUC_2D"):
        panels._euclidean(data.replace(b"EUC_2D", b"GEO"), "cvrp")


def test_time_windows_preserve_precision_and_compare_distance_on_equal_fleets():
    data = b"""TEST

VEHICLE
NUMBER CAPACITY
2 5

CUSTOMER
STOP X Y DEMAND OPEN CLOSE SERVICE

0 0 0 0 0 50 0
1 1 1 1 0 45 3
2 2 2 1 0 45 2"""
    inst, limit = panels._windows(data, 2)
    assert inst.D[0, 1] == pytest.approx(2**0.5)

    def evaluate(routes, cap):
        return score(
            panels.Case("solomon", "x", inst, 5.66, 1, cap),
            dict(routes=routes, distance=xco.validate_routes(inst, routes), ms=1),
        )

    one = evaluate([[1, 2]], limit)
    two = evaluate([[1], [2]], limit)
    assert one["gap_pct"] is not None and two["gap_pct"] is None and two["valid"]
    invalid = evaluate([[1], [2]], 1)
    assert not invalid["valid"]
    assert _seed_summary([one, two])["total_vehicles"] == 3
    assert _seed_summary([one, invalid])["total_vehicles"] is None
    comparison = paired([one], [two], True)
    assert comparison["vehicles_delta"] == -1 and comparison["distance_pairs"] == 0
    assert comparison["distance_delta_pct"] is None


def test_seed_intervals_are_not_case_intervals():
    rows: list[dict] = [dict(panel="test", method="full", value=v) for v in (1, 3)]
    row = _estimates(rows, ("value",))[0]
    assert row["mean"] == 2 and row["lo95"] == pytest.approx(-10.7062, abs=1e-4)
    rows[0]["value"] = None
    incomplete = _estimates(rows, ("value",))[0]
    assert incomplete["hi95"] is None and incomplete["mean"] is None


def test_end_to_end_and_changed_inputs(tmp_path, monkeypatch):
    pytest.importorskip("_xco_native")
    pytest.importorskip("cma")
    args = ["smoke", "--problems", "tsp", "--synthetic-only", "--out", str(tmp_path)]
    main(args)
    root = tmp_path / "tsp"
    assert len((root / "cases.csv").read_text().splitlines()) == 73
    contrasts = (root / "comparisons.csv").read_text()
    assert "paired-dfo.full_vs_cma-es.full" in contrasts
    assert "paired-dfo.full_vs_paired-dfo.no_regret" in contrasts
    assert "cma-es.full_vs_cma-es.linear" in contrasts
    assert "paired-dfo.full_vs_cma-es.fixed2" not in contrasts
    assert (tmp_path / "RESULTS.md").exists()
    assert len((tmp_path / "training.csv").read_text().splitlines()) == 17
    monkeypatch.setattr(xco, "train_tree", lambda *a, **kw: pytest.fail("must not refit"))
    monkeypatch.setattr(xco, "solve", lambda *a, **kw: pytest.fail("must not re-solve"))
    main(args)
    with pytest.raises(SystemExit):
        main(["paper", *args[1:], "--stage", "train"])
    with pytest.raises(SystemExit):
        main([*args, "--optimizer", "cma-es"])
    plan = json.loads((root / "manifest.json").read_text())["plan"]
    assert plan["training_starts"] == 1 and plan["optimizer"] == "both"
    assert plan["protocol"] == "residual-v2" and plan["training_size"] == 50
    assert plan["initialization"].startswith("geometric")
    prediction = root / "predictions/paired-dfo.full-6.jsonl"
    records = [json.loads(line) for line in prediction.read_text().splitlines()]
    records[0]["distance"] += 1
    prediction.write_text("".join(json.dumps(r) + "\n" for r in records))
    with pytest.raises(SystemExit):
        main([*args, "--stage", "report"])
    rule = root / "rules/paired-dfo.full-6.json"
    rule.write_text("{}")
    with pytest.raises(SystemExit):
        main([*args, "--stage", "train"])


@pytest.mark.parametrize("smoke", [False, True])
def test_match_optimizer_evaluation_budgets(smoke):
    for problem in panels.PANELS:
        paired = [j for j in study.jobs(problem, smoke, 5, "paired-dfo") if j.seed is not None]
        cma = [j for j in study.jobs(problem, smoke, 5, "cma-es") if j.seed is not None]
        for left, right in zip(paired, cma, strict=True):
            assert left.seed == right.seed
            assert left.parameters["budget"] == (SMOKE_BUDGET if smoke else BUDGET)
            assert left.parameters == dict(right.parameters, optimizer="paired-dfo")


def test_interpret_reports_both_rules_and_rejects_even_cost_preserving_changes(
    tmp_path, monkeypatch
):
    pytest.importorskip("_xco_native")
    pytest.importorskip("cma")
    args = ["smoke", "--problems", "tsp", "--synthetic-only", "--out", str(tmp_path)]
    main(args)
    root = tmp_path / "tsp"
    plan = json.loads((root / "manifest.json").read_text())["plan"]
    assert plan["inference_starts"] == 1
    with (root / "interpretability_by_seed.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 32 and {r["method"] for r in rows} == {
        f"{o}.{a}" for o in ("paired-dfo", "cma-es") for a in arms("tsp")
    }
    assert {int(r["decisions"]) for r in rows} == {36, 96}
    assert "MSX concepts" in (root / "interpretability.md").read_text()
    with (root / "concept_usage.csv").open() as f:
        usage = list(csv.DictReader(f))
    assert len(usage) == 2 * 2 * (7 * 12 + 11)
    for r in rows:
        terms = sum(
            int(c["supporting"]) + int(c["opposing"])
            for c in usage
            if (c["panel"], c["method"]) == (r["panel"], r["method"])
        )
        assert terms == pytest.approx(int(r["msx"]) * float(r["mean_msx_concepts"]))
    stage = [*args, "--stage", "interpret"]
    with monkeypatch.context() as m:
        m.setattr(xco, "interpret", lambda *_: pytest.fail("unchanged predictions are cached"))
        main(stage)
    path = root / "predictions/paired-dfo.full-6.jsonl"
    records = list(map(json.loads, path.read_text().splitlines()))
    records[0]["routes"][0].reverse()
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    with pytest.raises(SystemExit):
        main(stage)


@pytest.mark.parametrize(
    "problem,method,cost,fleet",
    [
        ("cvrp", "cw", 10.545842239255027, 6),
        ("cvrp", "generalized", 10.564754960927873, 6),
        ("vrptw", "regret3", 15.909178278318118, 9),
    ],
)
def test_extra_controls(problem, method, cost, fleet):
    case = panels.synthetic(problem, 1)[-1]
    sol = study.baseline(method, case)
    assert len(sol.routes) == fleet
    assert xco.validate_routes(case.instance, sol.routes) == pytest.approx(cost)


def test_replication_matches_json_and_distinct_panels():
    pytest.importorskip("_xco_native")
    examples = Path(__file__).parents[1] / "examples"
    rule = xco.load_rule(examples / "cvrp50-21-seed6.json")
    instance = xco.load_instance(examples / "cvrp50.json")
    solution = xco.solve(instance, rule)
    costs, encoded = confirmation._panel(confirmation.STREAMS["replication"], 1, [rule], 1)
    assert costs[:, 0] == pytest.approx([13.16373024, 12.76059078, solution.objective])
    expected = [n for trip in solution.routes for n in [*trip, 0]]
    assert encoded[2, 0, : len(expected)].tolist() == expected
    assert len(set(confirmation.STREAMS.values()) | set(confirmation.SMOKE_STREAMS.values())) == 4
    assert confirmation._interval(np.full((3, 8), -2)) == (-2.0, -2.0)
    assert confirmation._interval(np.ones((1, 10))) == (None, None)


def test_confirm_checks_budget_and_cache(tmp_path, monkeypatch):
    pytest.importorskip("_xco_native")
    confirmed = tmp_path / "confirmation"
    folder = tmp_path / "rules"
    folder.mkdir()
    model = Path(__file__).parents[1] / "examples/cvrp50-21-seed6.json"
    job = next(j for j in study.jobs("cvrp", True, 1, "paired-dfo") if j.seed is not None)
    rule = folder / f"{job.name}.json"
    rule.write_bytes(model.read_bytes())
    meta = rule.with_suffix(".meta.json")
    history = [
        dict(fitting=SMOKE_BUDGET // 2, screening=0),
        dict(
            fitting=SMOKE_BUDGET // 2,
            screening=1,
            scored=SMOKE_BUDGET + 1,
            discovery=[dict(screening=1)],
        ),
    ]
    meta.write_text(json.dumps(dict(sha256=study.digest(rule), history=history)))
    confirmation.confirm(tmp_path, [job], True, 1)
    assert len((confirmed / "comparisons.csv").read_text().splitlines()) == 5
    monkeypatch.setattr(confirmation, "_panel", lambda *_: pytest.fail("re-solved confirmation"))
    confirmation.confirm(tmp_path, [job], True, 1)
    (confirmed / "holdout.npz").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Changed confirmation"):
        confirmation.confirm(tmp_path, [job], True, 1)
    history[-1]["screening"] = 0
    meta.write_text(json.dumps(dict(sha256=study.digest(rule), history=history)))
    with pytest.raises(ValueError, match="budget"):
        study.check_model(job, folder)
