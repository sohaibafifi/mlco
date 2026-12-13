"""Corpus loading, shared routing conventions and best-known references."""

from __future__ import annotations

import json
from typing import Any, cast

import numpy as np
import pytest

from neuro_co.cli.benchmark_data import load_cases
from neuro_co.cli.training import TrainingConfig, batch
from neuro_co.problems import load_instance, solve


def test_recursive_names_and_partial_bks(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub/same.json").write_text(
        json.dumps({"problem": "tsp", "coords": [[0, 0], [1, 0]]})
    )
    (tmp_path / "same.json").write_text(json.dumps({"problem": "tsp", "coords": [[0, 0], [2, 0]]}))
    (tmp_path / "a.tsp").write_text("""TYPE: TSP
DIMENSION: 2
EDGE_WEIGHT_TYPE: EUC_2D
NODE_COORD_SECTION
1 0 0
2 0.5 0
EOF
""")
    bks = tmp_path / "bks.json"
    bks.write_text('{"sub/same.json": 2, "a.tsp": 2}')
    cases = load_cases(tmp_path, bks=bks)
    assert [case.name for case in cases] == ["a.tsp", "same.json", "sub/same.json"]
    assert [case.bks for case in cases] == [2.0, None, 2.0]
    assert len({case.sha256 for case in cases}) == 3
    result = solve(cases[0].instance, method="nearest_neighbour")
    assert result.objective == 2.0
    assert result.metadata["instance_sha256"] == cases[0].sha256


def test_cvrplib_cost_and_routes(tmp_path):
    path = tmp_path / "C.vrp"
    path.write_text("""TYPE: CVRP
DIMENSION: 3
CAPACITY: 5
NODE_COORD_SECTION
1 0 0
2 0 3
3 4 0
DEMAND_SECTION
1 0
2 2
3 3
DEPOT_SECTION
1
-1
EOF
""")
    solution = path.with_suffix(".sol")
    solution.write_text("Route #1: 1 2\nCost 12\n")
    (case,) = load_cases(path)
    assert case.name == "C.vrp"
    assert case.instance.node_ids == (1, 2, 3)
    assert case.bks == 12
    bks = tmp_path / "bks.json"
    bks.write_text('{"C.vrp": 13}')
    with pytest.raises(ValueError, match="conflicts"):
        load_cases(tmp_path, bks=bks)
    for invalid in (
        "Route #1: 1 2\nCost 13",
        "Route #1: 1\nCost 12",
        "Cost 12\nCost 13",
        "Cost NaN",
        "Route #1: 1 2",
    ):
        solution.write_text(invalid)
        with pytest.raises(ValueError, match=r"C\.vrp"):
            load_cases(path)
    solution.write_text("Cost: 12")
    assert load_cases(path)[0].bks == 12


@pytest.mark.parametrize("problem", ["tsp", "cvrp"])
def test_real_experiment_npz(tmp_path, problem):
    config = TrainingConfig(problem=problem, seed=2, size=6, eval_batch_size=3)
    arrays = batch(config, "test")
    path = tmp_path / "test.npz"
    np.savez(path, **cast(Any, arrays))
    capacity = config.capacity if problem == "cvrp" else None
    if problem == "cvrp":
        with pytest.raises(ValueError, match="--capacity"):
            load_cases(path, problem=problem)
    with pytest.raises(ValueError, match="problem"):
        load_cases(path, capacity=capacity)
    bks = tmp_path / "bks.json"
    bks.write_text('{"test.npz#1": 123.5}')
    cases = load_cases(path, problem=problem, capacity=capacity, bks=bks)
    assert [case.name for case in cases] == ["test.npz#0", "test.npz#1", "test.npz#2"]
    assert [case.bks for case in cases] == [None, 123.5, None]
    for i, case in enumerate(cases):
        assert np.array_equal(case.instance.coords, arrays["coords"][i])
        assert case.instance.capacity == capacity
        if problem == "cvrp":
            assert case.instance.demand is not None
            assert np.array_equal(case.instance.demand, arrays["demand"][i])
    # Storage metadata, path and BKS must have no effect on a data fingerprint.
    single = tmp_path / "case.npz"
    data: dict[str, Any] = {"problem": problem, **{key: x[1] for key, x in arrays.items()}}
    if capacity is not None:
        data["capacity"] = capacity
    np.savez(single, **data)
    assert load_cases(single)[0].sha256 == cases[1].sha256 == load_instance(single).fingerprint()


def test_batched_windows_capacity_and_cost_matrices(tmp_path):
    path = tmp_path / "windows.npz"
    np.savez(
        path,
        problem="vrptw",
        capacity=[1, 2],
        coords=np.zeros((2, 2, 2)),
        node_ids=[12, 14],
        demand=[[0, 1], [0, 2]],
        time_windows=[[[0, 10], [0, 7]]] * 2,
        distance_convention="explicit",
        cost_matrix=[[[0, 1], [3, 0]], [[0, 2], [4, 0]]],
    )
    cases = load_cases(path)
    assert [case.instance.capacity for case in cases] == [1, 2]
    assert all(case.instance.node_ids == (12, 14) for case in cases)
    assert [solve(c.instance, method="nearest_neighbour").objective for c in cases] == [4.0, 6.0]
    with pytest.raises(ValueError, match="differs"):
        load_cases(path, capacity=1)
    with pytest.raises(ValueError, match="differs"):
        load_cases(path, problem="tsp")


def test_capacity_only_fills_omissions(tmp_path):
    path = tmp_path / "case.json"
    data = {"problem": "cvrp", "coords": [[0, 0], [1, 0]], "demand": [0, 1]}
    path.write_text(json.dumps(data))
    assert load_cases(path, capacity=4)[0].instance.capacity == 4
    path.write_text(json.dumps({**data, "capacity": 3}))
    with pytest.raises(ValueError, match="differs"):
        load_cases(path, capacity=4)
    for invalid in (0, -1, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="finite positive"):
            load_cases(path, capacity=invalid)


@pytest.mark.parametrize(
    "payload",
    [
        "[]",
        '{"a.npz":1,"a.npz":2}',
        '{"a.npz":true}',
        '{"a.npz":0}',
        '{"a.npz":NaN}',
        '{"a.npz":"1"}',
        '{"unknown":12}',
    ],
)
def test_bad_bks_rejected(tmp_path, payload):
    np.savez(tmp_path / "a.npz", problem="tsp", coords=[[0, 0], [1, 0]])
    bks = tmp_path / "costs.json"
    bks.write_text(payload)
    with pytest.raises(ValueError, match="BKS"):
        load_cases(tmp_path, bks=bks)


def test_invalid_and_empty_corpora(tmp_path):
    with pytest.raises(ValueError, match="No routing"):
        load_cases(tmp_path)
    path = tmp_path / "bad.npz"
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match=r"bad\.npz"):
        load_cases(path)
    cases: list[dict[str, Any]] = [
        {"coords": np.zeros((0, 2, 2))},
        {"coords": np.array([object()], dtype=object)},
        {"coords": np.zeros((1, 2, 2)), "demand": np.zeros((2, 2))},
        {"coords": np.zeros((2, 2, 2)), "capacity": [4]},
        {"coords": np.zeros((2, 2, 2)), "unrecognized": [1, 2]},
    ]
    for data in cases:
        np.savez(path, **data)
        with pytest.raises(ValueError, match=r"bad\.npz"):
            load_cases(path, problem="tsp")
