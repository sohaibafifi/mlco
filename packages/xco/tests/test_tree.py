"""The public paper path must use the same fitting loop and portable inference."""

import numpy as np
import pytest

import xco
from xco.insertion import _pack, _split
from xco.tree import FIXED, SMOKE_BUDGET, _extend, _fixed_cuts, _ResidualLayout, _start, arms
from xco.tree_data import TASKS, Evaluator


@pytest.mark.parametrize("problem", TASKS)
def test_geometric_parent_and_explicit_zero_ablation(problem):
    task = TASKS[problem]
    for arm in arms(problem):
        rule = _start(task, arm)
        assert len(rule.leaves) == (1 if arm == "linear" else 2)
        assert rule.scorer_kind == ("linear" if arm == "linear" else "mtree_linear")
        assert rule.names == task.base_names
        rows = np.stack([np.r_[leaf.weights, leaf.bias] for leaf in rule.leaves])
        if arm == "zero":
            assert not rows.any()
        else:
            assert rows[0, rule.names.index("delta")] == -2
            if problem != "tsp" and len(rows) == 2:
                assert rows[1, rule.names.index("depot_dist")] == 1
        extended = _extend(rule, list(task.names), rows)
        features = np.random.default_rng(42).normal(size=(50, len(task.names)))
        np.testing.assert_allclose(
            extended.score(features),
            rule.score(features[:, [task.names.index(n) for n in rule.names]]),
        )


@pytest.mark.parametrize("problem", TASKS)
def test_residuals_shared_by_root_branch_only(problem):
    task = TASKS[problem]
    rule = _start(task, "full")
    child = _split(rule, _fixed_cuts(rule, 4)[0])
    layout = _ResidualLayout(task, child, False)
    params = np.zeros((5, len(child.names) + 1))
    params[0, -1] = 1
    delta = (layout.coefficients(params) - layout.base)[:, -1]
    assert delta[0] == delta[1] > 0 and delta[2] == 0
    independent = _ResidualLayout(task, child, True)
    np.testing.assert_array_equal(independent.coefficients(params), layout.base)
    params[3, -1] = 2
    assert (layout.coefficients(params) - layout.base)[1, -1] > delta[1]


@pytest.mark.parametrize("problem", TASKS)
@pytest.mark.parametrize("optimizer", ["paired-dfo", "cma-es"])
def test_training_costs_and_exported_scores(tmp_path, problem, optimizer):
    pytest.importorskip("_xco_native")
    if optimizer == "cma-es":
        pytest.importorskip("cma")
    task = TASKS[problem]
    for arm in ("full", task.ablation, "fixed7"):
        history = []
        rule = xco.train_tree(
            problem, arm=arm, optimizer=optimizer, seed=6, budget=SMOKE_BUDGET, trace=history
        )
        assert sum(r["fitting"] for r in history) == SMOKE_BUDGET
        assert history[-1]["scored"] == sum(r["screening"] + r["fitting"] for r in history)
        assert history[0]["screening"] == 0
        assert history[-1]["growth_steps"] == [1, 2, 3, 4, 5]
        discover = history[-1]["discovery"]
        assert len(discover) == (0 if arm in FIXED else 5)
        assert history[-1]["screening"] == sum(
            2 + 2 * d["candidates"][0] + 3 * d["candidates"][1] for d in discover
        )
        assert len(rule.leaves) == history[-1]["leaves"] == 7
        assert set(task.names) - set(rule.names) == (
            set(task.omit) if arm == task.ablation else set()
        )
        path = tmp_path / "model.json"
        xco.save_rule(path, rule.construction, rule)
        loaded = xco.load_rule(path)
        np.testing.assert_array_equal(_pack(rule), _pack(loaded))
        evaluator = Evaluator(task, rule.names, 1)
        key = [1234, 88]
        native = evaluator.score(key, 3, _pack(loaded)[None])[0]
        cases = task.probes(key, 3)
        for (fleet, cost), case in zip(native, cases, strict=True):
            solution = xco.solve(case, loaded)
            assert cost == pytest.approx(solution.objective, abs=1e-10)
            if problem == "vrptw":
                assert fleet == len(solution.routes)
    again = xco.train_tree(
        problem, arm="fixed7", optimizer=optimizer, seed=6, workers=2, budget=SMOKE_BUDGET
    )
    np.testing.assert_array_equal(_pack(rule), _pack(again))


def test_native_tsp_moves_and_validation():
    native = pytest.importorskip("_xco_native")
    rng = np.random.default_rng(42)
    cases = [xco.TSPInsertion(50).sample(rng) for _ in range(5)]
    task = TASKS["tsp"]
    parent = _start(task, "fixed7")
    rule = _extend(parent, list(task.names), np.zeros((2, len(parent.names) + 1)))
    for cut in _fixed_cuts(rule, 7):
        rule = _split(rule, cut)
    for leaf in rule.leaves:
        leaf.weights[:] = rng.standard_normal(len(rule.names))
    arrays = [np.stack([getattr(case, attr) for case in cases]) for attr in ("D", "xy", "hull")]
    trees = _pack(rule)[None]
    _, tours = native.evaluate_tsp(*arrays, trees, 2)
    for case, tour in zip(cases, tours[0], strict=True):
        assert tour[1:].tolist() == xco.solve(case, rule).routes[0]
    trees[0, 0, 2] = 0
    with pytest.raises(ValueError, match="child"):
        native.evaluate_tsp(*arrays, trees, 2)
    with pytest.raises(ValueError, match="TSP batch"):
        native.evaluate_tsp(arrays[0], arrays[1], arrays[2][:, :-1], trees, 1)
