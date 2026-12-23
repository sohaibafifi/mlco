"""The public paper path must use the same fitting loop and portable inference."""

import numpy as np
import pytest

import xco
from xco.insertion import _pack
from xco.tree import FIXED, SMOKE_BUDGET, _start, arms
from xco.tree_data import TASKS, Evaluator


@pytest.mark.parametrize("problem", TASKS)
def test_context_and_fixed_controls_are_zero_initialized(problem):
    task = TASKS[problem]
    for arm in arms(problem):
        rule = _start(task, arm)
        assert len(rule.leaves) == FIXED.get(arm, 2)
        assert rule.scorer_kind == ("linear" if arm == "linear" else "mtree_linear")
        assert all(not leaf.weights.any() and leaf.bias == 0 for leaf in rule.leaves)
        assert set(task.names) - set(rule.names) == (
            set(task.omit) if arm == task.ablation else set()
        )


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
        assert history[-1]["scored"] == sum(r["screening"] + r["fitting"] for r in history) == 384
        assert history[0]["screening"] == (0 if arm in FIXED else 128)
        assert len(rule.leaves) == history[-1]["leaves"]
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
    rule = _start(TASKS["tsp"], "fixed7")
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
