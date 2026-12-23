"""Independent checks of the opt-in TSP impact score and its training path."""

import numpy as np
import pytest

import xco
from xco.insertion import _pack
from xco.routing import TSPImpact, TSPInstance
from xco.routing.geometry import distance_scale
from xco.tree import SMOKE_BUDGET, _start, arms
from xco.tree_data import TASKS, TSP_IMPACT


def _cheapest(distance, tour, city):
    return min(
        distance[u, city] + distance[city, v] - distance[u, v]
        for u, v in zip(tour, tour[1:] + tour[:1], strict=True)
    )


@pytest.mark.parametrize("rounded", [False, True])
def test_impact_matches_complete_edge_enumeration(rounded):
    # Duplicates exercise zero-length legs, ties and the final one-city action.
    coords = np.random.default_rng(42).integers(0, 10, (11, 2))
    coords[6] = coords[0]
    case = xco.make_instance(
        "tsp", coords, distance_convention="euc_2d" if rounded else "euclidean"
    )
    assert isinstance(case, TSPInstance)
    problem = TSPImpact(len(coords))
    D = case.D
    scale = distance_scale(D)
    tour = problem.initial(case)
    positive = False
    while len(tour) < len(coords):
        moves = problem.actions(case, tour)
        X = problem.concepts(case, tour, moves)
        assert np.isfinite(X).all()
        for (k, e), (sharpness, damage) in zip(moves, X[:, -2:], strict=True):
            child = problem.step(case, tour, (k, e))
            delta = [
                _cheapest(D, child, j) - _cheapest(D, tour, j)
                for j in range(len(coords))
                if j not in child
            ]
            expected = max([0.0, *delta]) / scale
            assert damage == pytest.approx(expected, abs=1e-12)
            positive |= bool(expected > 0)
            a, b = tour[e], tour[(e + 1) % len(tour)]
            short = min(D[a, k], D[k, b])
            assert sharpness == pytest.approx((D[a, k] + D[k, b] - D[a, b]) / short if short else 0)
        tour = problem.step(case, tour, moves[-1])
    assert positive
    assert problem.concepts(case, tour, problem.actions(case, tour)).shape == (0, 14)


def test_frozen_protocol_is_separate():
    assert "impact" not in arms("tsp")
    assert len(TASKS["tsp"].names) == 12
    assert "regret" not in TASKS["tsp"].base_names
    assert "regret" in TSP_IMPACT.base_names
    for problem in ("cvrp", "vrptw"):
        with pytest.raises(ValueError, match="Unknown problem"):
            xco.train_tree(problem, arm="impact", seed=6, budget=SMOKE_BUDGET)


@pytest.mark.parametrize("optimizer", ["paired-dfo", "cma-es"])
def test_impact_train_export_replay(tmp_path, optimizer):
    cpp = pytest.importorskip("_xco_native")
    if optimizer == "cma-es":
        pytest.importorskip("cma")
    trace = []
    rule = xco.train_tree(
        "tsp", arm="impact", optimizer=optimizer, seed=7, budget=SMOKE_BUDGET, trace=trace
    )
    assert [r["leaves"] for r in trace] == [2, 7]
    assert sum(r["fitting"] for r in trace) == SMOKE_BUDGET
    assert rule.names == list(TSP_IMPACT.names)
    assert rule.construction == "tsp_impact"
    path = tmp_path / "model.json"
    xco.save_rule(path, rule.construction, rule)
    initial = _start(TSP_IMPACT, "impact")
    rng = np.random.default_rng(194)
    for n in (3, 10, 32):
        case = xco.make_instance("tsp", rng.integers(0, 10, (n, 2)), distance_convention="euc_2d")
        assert isinstance(case, TSPInstance)
        for model in (initial, xco.load_rule(path)):
            ref = xco.solve(case, model, explain=True)
            assert xco.solve(case, model, backend="native", explain=True) == ref
            cost, tour = cpp.evaluate_tsp(
                case.D[None], case.xy[None], case.hull[None], _pack(model)[None], 1
            )
            assert cost.item() == ref.objective
            assert tour[0, 0].tolist() == [0, *ref.routes[0]]


def test_mixed_geometry_is_the_only_training_change():
    from dataclasses import replace

    from xco.tree_data import TSP_EXPERIMENTS

    mixed = TSP_EXPERIMENTS["impact_mixed"]
    assert replace(mixed, mixed_tsp=False) == TSP_IMPACT
    assert "impact_mixed" not in arms("tsp")
    assert xco.rule.rule_json("tsp_impact", _start(mixed, "impact_mixed")) == xco.rule.rule_json(
        "tsp_impact", _start(TSP_IMPACT, "impact")
    )
    key = [43, 15, 12]
    plain = TSP_IMPACT.sample(key, 64)
    batch = mixed.sample(key, 64)
    for a, b, again in zip(plain, batch, mixed.sample(key, 64), strict=True):
        np.testing.assert_array_equal(b[::3], a[::3])
        np.testing.assert_array_equal(b, again)
    distance, xy, _ = batch
    assert not np.array_equal(xy[1::3], plain[1][1::3])
    assert not np.array_equal(xy[2::3], plain[1][2::3])
    np.testing.assert_allclose(
        distance, np.linalg.norm(xy[:, :, None, :] - xy[:, None, :, :], axis=-1)
    )


def test_impact_study_smoke_and_archive(tmp_path):
    import csv
    import json

    from packages.xco.paper import tsp_impact as study

    pytest.importorskip("_xco_native")
    run = tmp_path / "run"
    args = ["smoke", "--synthetic-only", "--offline", "--out"]
    study.main([*args, str(run)])
    rows = list(csv.DictReader((run / "summary.csv").open()))
    assert len(rows) == 11 and all(int(row["cases"]) == 2 for row in rows)
    assert len(study.TRANSFER) == 19 and "linhp318" not in study.TRANSFER
    with np.load(run / "fresh-clustered50.npz") as data:
        assert data["costs"].shape == (6, 2)
        assert data["routes"].shape == (6, 2, 49)
        assert data["methods"].tolist() == [
            "farthest",
            "regret",
            "initial",
            "paired-dfo.full-6",
            "paired-dfo.impact-6",
            "paired-dfo.impact_mixed-6",
        ]
    with pytest.raises(SystemExit):
        study.main([*args, str(run)])
    archive = run / "rules"
    replay = tmp_path / "replayed"
    study.main([*args, str(replay), "--rules", str(archive)])
    assert not json.loads((replay / "manifest.json").read_text())["trained_here"]
    for file in ("seeds.csv", "summary.csv", "comparisons.csv"):
        assert (replay / file).read_bytes() == (run / file).read_bytes()
    model = archive / "paired-dfo.impact_mixed-6.json"
    model.write_text("{}")
    with pytest.raises(ValueError, match="Modified rule"):
        study.main([*args, str(tmp_path / "changed"), "--rules", str(archive)])
    model.with_suffix(".meta.json").unlink()
    with pytest.raises(ValueError, match=r"Train paired-dfo\.impact_mixed"):
        study.main([*args, str(tmp_path / "missing"), "--rules", str(archive)])


def test_impact_study_averages_per_case_gaps_and_keeps_all_seeds():
    from packages.xco.paper import tsp_impact as study

    rows = []
    paired = []
    by_seed = []
    ref = np.array([100.0, 1000.0])
    values = np.array(
        [
            [110, 1050],
            [110, 1050],
            [101, 1060],
            [105, 1080],
            [107, 1070],
            [100, 1000],
            [130, 1100],
            [101, 1000],
            [107, 1040],
        ]
    )
    study._summarize("tsplib", ref, values, list(range(9)), rows, paired, by_seed)
    assert rows[0]["regret"] == pytest.approx(7.5)
    assert rows[0]["impact"] == pytest.approx(10)
    diff = next(r for r in paired if r["method"] == "impact" and r["control"] == "regret")
    assert diff["seeds_better"] == 1 and diff["delta"] == pytest.approx(2.5)
    assert diff["units"] == "gap_pp" and diff["relative_pct"] is None
