"""Training, search and supplied-instance solving through the XCO API."""

import numpy as np
import pytest

from xco import (
    CVRP,
    Linear,
    ModelTree,
    TSPInsertion,
    XCOPolicy,
    dataset,
    load_rule,
    make_instance,
    routing_policy,
    save_rule,
    solve,
    top1,
    train,
    validate_routes,
)


def test_imitation_and_greedy_fitting(tmp_path):
    pytest.importorskip("sklearn")
    problem = TSPInsertion(8)
    rng = np.random.default_rng(0)
    instances = [problem.sample(rng) for _ in range(10)]
    solutions = [problem.baseline(inst) for inst in instances]
    X, y, groups = dataset(problem, instances, solutions, lambda Z: rng.random(len(Z)))
    assert np.unique(groups).size == 60
    assert np.all(np.bincount(groups, weights=y) > 0)
    names = ["regret", "edge_len", "delta"]
    idx = [problem.concept_names.index(n) for n in names]
    Z = X[:, idx]
    model = Linear(names).fit(Z, y)
    policy = XCOPolicy(problem, model)
    np.testing.assert_array_equal(policy.raw(X), model.score(Z))
    assert 0.0 <= top1(policy.score, X, y, groups) <= 1.0

    fitted = train(
        "tsp",
        kind="mtree_linear",
        size=8,
        concepts=[*names, "progress"],
        seed=2000,
        instances=2,
        iters=2,
        batch=2,
    )
    assert isinstance(fitted, ModelTree) and len(fitted.leaves) == 2
    trained = XCOPolicy(problem, fitted)
    test = problem.sample(rng)
    path = tmp_path / "rule.json"
    save_rule(path, "tsp", fitted)
    inst = test
    restored = routing_policy(inst, load_rule(path))
    state, records = restored.explain(inst)
    assert len(records) == 6 and state == trained.solve(test)
    assert restored.solve(inst, starts=None) == trained.solve(test, starts=None)
    with pytest.raises(ValueError, match="positive"):
        restored.solve(inst, starts=0)
    with pytest.raises(ValueError):
        dataset(problem, instances, solutions[:-1])


@pytest.mark.parametrize(
    ("construction", "concept"),
    [
        ("tsp", "delta"),
        ("tsp_append", "dist"),
        ("cvrp", "delta"),
        ("cvrp_merge", "saving"),
        ("cvrptw", "delta"),
    ],
)
def test_validated_cpu_solve(tmp_path, construction, concept):
    problem = construction.split("_")[0]
    kw = {} if problem == "tsp" else {"demand": [0, 0.25, 0.4, 0.35], "capacity": 0.7}
    if problem == "cvrptw":
        kw.update(time_windows=[[3, 8], [5, 6], [5, 6], [5, 6]], service_time=[1, 0, 0, 0])
    instance = make_instance(
        problem,
        np.array([[0, 0], [0.9, 0], [1, 1], [0, 1.1]]),
        distance_convention="euc_2d",
        **kw,
    )
    path = tmp_path / "rule.json"
    save_rule(
        path,
        construction,
        Linear.from_weights([concept], [1 if concept == "saving" else -1], 0, [0], [1]),
    )
    result = solve(instance, path, explain=True)
    assert result.objective == validate_routes(instance, result.routes)
    assert solve(instance, load_rule(path)).routes == result.routes
    assert result.explanations is not None
    assert sorted(node for route in result.routes for node in route) == [1, 2, 3]


def test_wrong_rule_or_infeasible_demand(tmp_path):
    data = {"problem": "cvrp", "coords": [[0, 0], [1, 1]], "capacity": 1, "demand": [0, 1]}
    path = tmp_path / "rule.json"
    model = Linear.from_weights(["delta"], [-1], 0, [0], [1])
    save_rule(path, "tsp", model)
    with pytest.raises(ValueError, match="does not match"):
        solve(data, path)
    save_rule(path, "cvrp", model)
    with pytest.raises(ValueError, match="exceeds"):
        solve({**data, "demand": [0, 2]}, path)
    with pytest.raises(ValueError, match="Unknown XCO concepts"):
        XCOPolicy(CVRP(), Linear(["absent"]))
